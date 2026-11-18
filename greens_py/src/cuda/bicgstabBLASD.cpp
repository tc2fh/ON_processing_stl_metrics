/**************************************************************************
bicgstabBLASD.cpp - double precision BiCGSTAB on the GPU, for the greens Python package.
Replaces the three upstream files bicgstabBLASD.cpp, bicgstabBLASDinit.cpp and bicgstabBLASDend.cpp
(same function names and signatures, same algorithm and operation order as upstream; algorithm 12 of
Weiss, "Parameter-free iterative linear solver", 1996, system a(i,j)*x(j) = b(i)).

Deviations from upstream, each with its reason:
1. Sizes are size_t and element counts int64. Upstream stored the byte size of the n x n matrix in an int
   (nnv*nnv*sizeof(double)), which wraps around above about 16000 vessel points: cudaMalloc then returned a buffer
   that was too small and the copies and matrix-vector products wrote outside it (wrong results or "illegal
   memory access"). Its dvector(0, nnv*nnv-1) overflowed above 46340 points.
2. The legacy cuBLAS API (cublas.h: cublasInit, cublasDgemv('T', ...), ...) is replaced by the handle based
   cublas_v2 API with its 64-bit entry points (cublasDgemv_64 ...), whose element counts and leading
   dimension are int64. The operations and their order are the same, scalars stay on the host.
3. Every CUDA and cuBLAS call is checked; a failure prints the call and the reason (captured in the run's log)
   and aborts the run through exit(), which the shim turns into an exception. Upstream ignored all return values,
   so an out-of-memory error silently gave wrong numbers.
4. The matrix is copied to the GPU row by row straight from the caller's rows instead of through the host
   staging copy h_a (n*n doubles of host memory, 17 GB at 46000 points). The bytes on the device are the same.
   h_a is therefore never allocated, and d_res (an unused scalar) is not allocated either.
5. The cuBLAS library state is a private handle created in init and destroyed in end. Upstream's end called
   cublasShutdown() and cudaThreadExit() (a device reset, no longer declared by the CUDA runtime).
6. init reports a CUDA error left behind by the preceding upstream routine tissueGPUinit (see there).
7. The convergence test uses std::fabs(err) where upstream wrote abs(err): with only C headers included that is the
   integer abs on MSVC, which would turn err into 0 for any err below 1 (the shim includes <cmath> for these files,
   which makes the call ambiguous, so the double version is what the text means).
8. Each iteration calls greens_rt::poll(), so that Ctrl-C stops a long solve (the check costs nothing measurable).
   The text of every other message printed through greens_rt::print, including the "BICGSTB" spelling of the
   non-convergence warning, is upstream's.
**************************************************************************/
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "runtime_api.h"

namespace {

cublasHandle_t g_handle = nullptr;

// Stops the run if a CUDA call failed. Args: status - the call's result; what - the call, for the message.
// Returns: nothing; does not return on failure (greens_rt::fatal raises an exception).
void check(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return;
    greens_rt::file_print(stderr, "GPU error in %s: %s\n", what, cudaGetErrorString(status));
    greens_rt::fatal(1);
}

// Stops the run if a cuBLAS call failed. Args and returns: as above, for cublasStatus_t.
void check(cublasStatus_t status, const char* what) {
    if (status == CUBLAS_STATUS_SUCCESS) return;
    greens_rt::file_print(stderr, "GPU error in %s: cuBLAS status %d\n", what, static_cast<int>(status));
    greens_rt::fatal(1);
}

}  // namespace

// Allocates the host vectors and the device buffers of the solver.
// Args: nnv - the largest system size the solver will see (upstream passes nnvGPU). Returns: nothing.
void bicgstabBLASDinit(int nnv) {
    extern int useGPU;
    extern double *h_x, *h_b, *h_a, *h_rs;
    extern double *d_a, *d_res, *d_x, *d_b;
    extern double *d_r, *d_rs, *d_v, *d_s, *d_t, *d_p, *d_er;
    const std::size_t n = static_cast<std::size_t>(nnv);

    h_a = nullptr;
    d_res = nullptr;
    h_x = static_cast<double*>(greens_rt::alloc(n * sizeof(double)));
    h_b = static_cast<double*>(greens_rt::alloc(n * sizeof(double)));
    h_rs = static_cast<double*>(greens_rt::alloc(n * sizeof(double)));
    if (!h_x || !h_b || !h_rs) {
        greens_rt::file_print(stderr, "allocation failure in bicgstabBLASDinit\n");
        greens_rt::fatal(1);
    }

    // Upstream's tissueGPUinit, which greens() calls just before this routine when it enlarges the buffers, ignores
    // the result of its cudaMalloc calls; a failure there is still pending as the last error.
    check(cudaGetLastError(), "cudaMalloc in tissueGPUinit");
    check(cudaSetDevice(useGPU - 1), "cudaSetDevice");
    check(cublasCreate(&g_handle), "cublasCreate");
    double** vectors[] = {&d_r, &d_rs, &d_v, &d_s, &d_t, &d_p, &d_er, &d_x, &d_b};
    check(cudaMalloc(reinterpret_cast<void**>(&d_a), n * n * sizeof(double)), "cudaMalloc of the system matrix");
    for (double** vector : vectors)
        check(cudaMalloc(reinterpret_cast<void**>(vector), n * sizeof(double)), "cudaMalloc");
}

// Solves a*x = b by BiCGSTAB with the matrix-vector work on the GPU.
// Args: a - 1-based n x n matrix; b - right side, x - start vector on entry and solution on return (both 1-based);
// n - system size; eps - tolerance on the largest change of x; itmax - iteration limit.
// Returns: the last largest change of x (err); a warning is printed if it exceeds eps.
double bicgstabBLASD(double** a, double* b, double* x, int n, double eps, int itmax) {
    extern int useGPU;
    extern double *h_x, *h_b, *h_rs;
    extern double *d_a, *d_x, *d_b;
    extern double *d_r, *d_rs, *d_v, *d_s, *d_t, *d_p, *d_er;
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::int64_t n64 = n;
    const double one = 1., zero = 0.;
    double lu, lunew, beta, delta, gamma1, t1, t2, err, alpha;
    std::int64_t ierr;
    int kk;

    for (int j = 0; j < n; j++) {
        h_x[j] = x[j + 1];
        h_b[j] = b[j + 1];
        h_rs[j] = 1.;
    }

    check(cudaSetDevice(useGPU - 1), "cudaSetDevice");
    for (int i = 0; i < n; i++)  // copy variables to GPU, the matrix row by row
        check(cudaMemcpy(d_a + static_cast<std::size_t>(i) * nn, &a[i + 1][1], nn * sizeof(double),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy of the system matrix");
    check(cudaMemcpy(d_x, h_x, nn * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy");
    check(cudaMemcpy(d_b, h_b, nn * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy");
    check(cudaMemcpy(d_rs, h_rs, nn * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy");

    //	r[i] += a[i][j]*x[j];
    check(cublasDgemv_64(g_handle, CUBLAS_OP_T, n64, n64, &one, d_a, n64, d_x, 1, &zero, d_r, 1), "cublasDgemv");
    //	r[i] -= b[i];
    alpha = -1.;
    check(cublasDaxpy_64(g_handle, n64, &alpha, d_b, 1, d_r, 1), "cublasDaxpy");
    //	p[i] = r[i];
    check(cublasDcopy_64(g_handle, n64, d_r, 1, d_p, 1), "cublasDcopy");
    //	lu += r[i]*rs[i];
    check(cublasDdot_64(g_handle, n64, d_r, 1, d_rs, 1, &lu), "cublasDdot");

    kk = 1;
    do {
        greens_rt::poll();
        //		v[i] += a[i][j]*p[j];
        check(cublasDgemv_64(g_handle, CUBLAS_OP_T, n64, n64, &one, d_a, n64, d_p, 1, &zero, d_v, 1), "cublasDgemv");
        //		t1 += v[i]*rs[i];
        check(cublasDdot_64(g_handle, n64, d_v, 1, d_rs, 1, &t1), "cublasDdot");
        if (t1 == 0) {
            greens_rt::print("t1 = 0, reset to 1e-12\n");
            t1 = 1.e-12;  // added January 2012
        }
        delta = -lu / t1;

        //		s[i] = r[i] + delta*v[i];
        check(cublasDcopy_64(g_handle, n64, d_r, 1, d_s, 1), "cublasDcopy");
        check(cublasDaxpy_64(g_handle, n64, &delta, d_v, 1, d_s, 1), "cublasDaxpy");

        //		t[i] += a[i][j]*s[j];
        check(cublasDgemv_64(g_handle, CUBLAS_OP_T, n64, n64, &one, d_a, n64, d_s, 1, &zero, d_t, 1), "cublasDgemv");

        //		t1 += s[i]*t[i];
        check(cublasDdot_64(g_handle, n64, d_t, 1, d_s, 1, &t1), "cublasDdot");
        //		t2 += t[i]*t[i];
        check(cublasDdot_64(g_handle, n64, d_t, 1, d_t, 1, &t2), "cublasDdot");
        if (t2 == 0) {
            greens_rt::print("t2 = 0, reset to 1e-12\n");
            t2 = 1.e-12;  // added January 2012
        }
        gamma1 = -t1 / t2;

        //		r[i] = s[i] + gamma1*t[i];
        check(cublasDcopy_64(g_handle, n64, d_s, 1, d_r, 1), "cublasDcopy");
        check(cublasDaxpy_64(g_handle, n64, &gamma1, d_t, 1, d_r, 1), "cublasDaxpy");

        //		er[i] = delta*p[i] + gamma1*s[i];
        check(cublasDcopy_64(g_handle, n64, d_s, 1, d_er, 1), "cublasDcopy");
        check(cublasDscal_64(g_handle, n64, &gamma1, d_er, 1), "cublasDscal");
        check(cublasDaxpy_64(g_handle, n64, &delta, d_p, 1, d_er, 1), "cublasDaxpy");

        //		x[i] += er[i];
        check(cublasDaxpy_64(g_handle, n64, &one, d_er, 1, d_x, 1), "cublasDaxpy");

        //		lunew += r[i]*rs[i];
        check(cublasDdot_64(g_handle, n64, d_r, 1, d_rs, 1, &lunew), "cublasDdot");
        if (lunew == 0) {
            greens_rt::print("lunew = 0, reset to 1e-12\n");
            lunew = 1.e-12;  // added January 2012
        }
        if (gamma1 == 0) {
            greens_rt::print("gamma1 = 0, reset to 1e-12\n");
            gamma1 = 1.e-12;  // added January 2012
        }
        beta = lunew * delta / (lu * gamma1);
        lu = lunew;

        //		p[i] = r[i] + beta*(p[i]+gamma1*v[i]);
        check(cublasDaxpy_64(g_handle, n64, &gamma1, d_v, 1, d_p, 1), "cublasDaxpy");
        check(cublasDscal_64(g_handle, n64, &beta, d_p, 1), "cublasDscal");
        check(cublasDaxpy_64(g_handle, n64, &one, d_r, 1, d_p, 1), "cublasDaxpy");

        check(cublasIdamax_64(g_handle, n64, d_er, 1, &ierr), "cublasIdamax");  // find the maximum value in the array
        check(cudaMemcpy(&err, d_er + ierr - 1, sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy");
        kk++;
    } while (kk < itmax && std::fabs(err) > eps);

    check(cudaMemcpy(h_x, d_x, nn * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy");  // bring back x
    for (int i = 0; i < n; i++) x[i + 1] = h_x[i];

    if (std::fabs(err) > eps)
        greens_rt::print("*** Warning: linear solution using BICGSTB not converged, err = %e\n", err);
    return err;
}

// Releases what bicgstabBLASDinit allocated; safe to call after a failed init. Args: nnv - unused (kept for the
// upstream signature). Returns: nothing.
void bicgstabBLASDend(int) {
    extern double *h_x, *h_b, *h_rs;
    extern double *d_a, *d_x, *d_b;
    extern double *d_r, *d_rs, *d_v, *d_s, *d_t, *d_p, *d_er;
    double** buffers[] = {&d_b, &d_x, &d_er, &d_p, &d_t, &d_s, &d_v, &d_rs, &d_r, &d_a};
    for (double** buffer : buffers) {
        cudaFree(*buffer);
        *buffer = nullptr;
    }
    if (g_handle) cublasDestroy(g_handle);
    g_handle = nullptr;
    greens_rt::release(h_rs);
    greens_rt::release(h_b);
    greens_rt::release(h_x);
    h_rs = h_b = h_x = nullptr;
}
