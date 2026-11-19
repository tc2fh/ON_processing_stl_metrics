// pybind11 bindings for GreensV4_GPU (module greens._greens).
//
// One bound call, run(), executes the upstream pipeline on the files of a directory: the same sequence of
// routines as upstream main(), minus what main() needs only for its console program role. It adds what the
// original never needed: a comparison of what upstream's input() read with what the Python readers validated,
// checks of the memory a run needs, captured console output that can be interrupted with Ctrl-C, releasable
// memory and a guard against two computations at once. The numerics are untouched. Upstream keeps all state in
// globals, so every bound function runs under one try-lock (see `locked`).
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef GREENS_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include "globals.h"
#include "runtime.h"

#ifdef GREENS_HAS_CUDA
cudaError_t greens_probe_kernel();  // src/cuda/probe.cu
#endif

namespace py = pybind11;
namespace rt = greens_rt;
namespace fs = std::filesystem;

// --- upstream routines (declared like upstream main.cpp does) --------------------
void input(void);
void analyzenet(void);
void picturenetwork(float* nodvar, float* segvar, const char fname[]);
void greens(void);
void contour(const char fname[]);
void histogram(const char fname[]);
void setuparrays0();
void setuparrays1(int nseg, int nnod);
void setuparrays2(int nnv, int nnt);
void cmgui(float* segvar);
void postgreens(void);
void bicgstabBLASDinit(int nnvGPU);
void bicgstabBLASDend(int nnvGPU);
void bicgstabBLASStinit(int nntGPU);
void bicgstabBLASStend(int nntGPU);
void tissueGPUinit(int nntGPU, int nnvGPU);
void tissueGPUend(int nntGPU, int nnvGPU);

namespace {

// What the Python readers validated, copied out of the Python dict before the GIL is released (see check_read).
struct Expected {
    std::map<std::string, long long> ints;  // upstream variable name -> value
    std::vector<int> vary_ints;             // kind, solute or tissue index, solute index per varied parameter
    std::vector<double> vary_values;        // run-major values of the varied parameters
};

// Raised when a computation is requested while another one is running.
struct BusyError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

constexpr int POLL_INTERVAL_MS = 50;  // how often the long upstream loops look for Ctrl-C

std::mutex g_mutex;
std::atomic<std::thread::id> g_owner{};  // thread currently inside a bound call (the default id when none)
bool g_gpu_ready = false;                // the GPU buffers of main() may exist and must be released
int g_caller_device = -1;                // CUDA device that was current when a GPU run began (-1 if none)

// ---------------------------------------------------------------------------
// GPU access
// ---------------------------------------------------------------------------
// Args: none. Returns: the number of CUDA devices (0 without CUDA support or without a device).
int gpu_count() {
#ifdef GREENS_HAS_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return count;
#else
    return 0;
#endif
}

// Upstream ignores every CUDA return value, so a failed allocation or launch would silently give wrong numbers.
// Args: where - description of the step just finished. Returns: nothing; throws RuntimeError on a CUDA error.
void check_cuda([[maybe_unused]] const char* where) {
#ifdef GREENS_HAS_CUDA
    cudaError_t error = cudaDeviceSynchronize();
    if (error == cudaSuccess) error = cudaGetLastError();
    if (error != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("CUDA error after ") + where + ": " + cudaGetErrorString(error));
    }
#endif
}

// Launches one empty kernel on the device upstream selected, so that a build whose device code cannot run there
// (for example because it was compiled for other architectures) fails here, before the run, with a clear message.
// Args: none. Returns: nothing; throws RuntimeError if the kernel cannot run.
void check_kernels() {
#ifdef GREENS_HAS_CUDA
    const cudaError_t error = greens_probe_kernel();
    if (error != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("the GPU code of this build cannot run on CUDA device ") +
                                 std::to_string(useGPU - 1) + " (" + cudaGetErrorString(error) +
                                 "); rebuild greens with a CUDA toolkit that supports this GPU's architecture");
    }
#endif
}

// Args: system_wide - receives true if the figure is known to count the memory other processes use. Returns: the
// free memory in bytes of the device upstream will select, 0 if the query failed (the amount is then unknown).
// The smaller of the CUDA runtime's figure (on Windows that is the budget of this process only) and the driver's
// system-wide figure from NVML, if the driver has NVML.
std::uint64_t gpu_free_bytes(bool& system_wide) {
    system_wide = false;
#ifdef GREENS_HAS_CUDA
    std::size_t free_bytes = 0, total = 0;
    if (cudaSetDevice(useGPU - 1) != cudaSuccess || cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    cudaDeviceProp properties;
    if (cudaGetDeviceProperties(&properties, useGPU - 1) == cudaSuccess) {
        const std::uint64_t nvml = rt::nvml_free_bytes(reinterpret_cast<const unsigned char*>(properties.uuid.bytes));
        if (nvml > 0) {
            system_wide = true;
            free_bytes = std::min<std::uint64_t>(free_bytes, nvml);
        }
    }
    cudaGetLastError();
    return free_bytes;
#else
    return 0;
#endif
}

// Converts text the upstream code printed to a Python string. Upstream reads and writes its files as bytes and the
// package writes them as latin-1, so a title with a character such as "\xb5" comes back as that byte: decoding it
// as UTF-8, which pybind11 does for std::string, would fail after the whole run.
// Args: text - captured output. Returns: the string.
py::str from_latin1(const std::string& text) {
    PyObject* decoded = PyUnicode_DecodeLatin1(text.data(), static_cast<Py_ssize_t>(text.size()), nullptr);
    if (decoded == nullptr) throw py::error_already_set();
    return py::reinterpret_steal<py::str>(decoded);
}

// Checks that the device upstream will select exists. Args: none (reads useGPU). Returns: nothing; throws
// RuntimeError if useGPU asks for a device this build or machine does not have.
void check_device() {
    if (useGPU < 0) throw py::value_error("useGPU must not be negative");
    if (useGPU == 0) return;
#ifdef GREENS_HAS_CUDA
    if (useGPU > gpu_count())
        throw std::runtime_error("GPU device " + std::to_string(useGPU - 1) + " is not available (" +
                                 std::to_string(gpu_count()) + " found)");
    const std::string missing = rt::missing_gpu_library();
    if (!missing.empty())
        throw std::runtime_error("cannot load " + missing + ", which the GPU path needs; set CUDA_PATH to the CUDA " +
                                 "toolkit folder (it holds bin\\x64\\" + missing + ") before importing greens");
#else
    throw std::runtime_error("this build of greens has no CUDA support; rebuild it with the CUDA toolkit installed");
#endif
}

// Remembers the CUDA device the calling thread uses, before upstream selects its own, and clears a stale CUDA
// error so that the first one checked later is ours. Args: none. Returns: nothing.
void gpu_begin() {
#ifdef GREENS_HAS_CUDA
    if (cudaGetDevice(&g_caller_device) != cudaSuccess) g_caller_device = -1;
    cudaGetLastError();
#endif
}

// Releases the GPU buffers main() creates and makes the caller's CUDA device current again. Safe after a failed or
// partial allocation: cudaFree ignores null pointers and the runtime frees only blocks it allocated. Upstream's
// bicgstabBLASStend also calls cublasShutdown(), which ends the legacy cuBLAS context (the cublas.h API, used only
// by the St solver of this program); cublas_v2 handles and CUDA contexts of other libraries stay valid, and the
// device reset that upstream follows it with is replaced by a device synchronization (see compat/cutil_inline.h).
// Args: none. Returns: nothing; never throws.
void release_gpu() {
    if (g_gpu_ready) {
        g_gpu_ready = false;
        try {
            tissueGPUend(nntGPU, nnvGPU);
            bicgstabBLASDend(nnvGPU);
            bicgstabBLASStend(nntGPU);
        } catch (...) {
        }
    }
#ifdef GREENS_HAS_CUDA
    if (g_caller_device >= 0) cudaSetDevice(g_caller_device);
#endif
    g_caller_device = -1;
}

// ---------------------------------------------------------------------------
// Checks of what upstream input() read, before anything is sized from it
// ---------------------------------------------------------------------------
// Compares what upstream's input() read with what the Python readers validated from the same files. The readers
// tokenize like scanf for the accepted subset of the formats; if upstream nevertheless read something else, the
// numbers that size arrays and bound loops would be wrong and the run must not continue.
// Args: expected - the validated values (see Expected). Returns: nothing; throws ValueError naming the first
// difference.
void check_read(const Expected& expected) {
    const std::map<std::string, long long> read = {
        {"nsp", nsp},
        {"ntissparams", ntissparams},
        {"mxx", mxx},
        {"myy", myy},
        {"mzz", mzz},
        {"nseg", nseg},
        {"nnod", nnod},
        {"nnodbc", nnodbc},
        {"nodsegm", nodsegm},
        {"nmaxvessel", nmaxvessel},
        {"nmaxtissue", nmaxtissue},
        {"nmax", nmax},
        {"g0method", g0method},
        {"linmethod", linmethod},
        {"useGPU", useGPU},
        {"nsl1", nsl1},
        {"nsl2", nsl2},
        {"slsegdiv", slsegdiv},
        {"nlevels", nl[1]},
        {"nresis", nresis[1]},
        {"permsolute", permsolute[1]},
        {"diffsolute", diffsolute[1]},
        {"oxygen", oxygen[1]},
        {"nvaryparams", nvaryparams},
        {"nruns", nruns},
        {"npostgreensout", npostgreensout},
        {"npostgreensparams", npostgreensparams},
    };
    const auto differs = [](const std::string& what, double got, double wanted) {
        char numbers[80];
        std::snprintf(numbers, sizeof numbers, "%.9g but the input files say %.9g", got, wanted);
        return py::value_error("upstream read " + what + " = " + numbers +
                               "; the files are laid out in a way upstream reads differently");
    };
    for (const auto& [name, wanted] : expected.ints) {
        const auto found = read.find(name);
        if (found == read.end()) throw std::logic_error("check_read: unknown name " + name);
        if (found->second != wanted) throw differs(name, found->second, wanted);
    }
    if (expected.vary_ints.size() != 3 * static_cast<std::size_t>(nvaryparams) ||
        expected.vary_values.size() != static_cast<std::size_t>(nruns) * nvaryparams)
        throw py::value_error(
            "expected: vary_ints and vary_values do not match the number of varied parameters and runs");
    for (int j = 1; j <= nvaryparams; j++)
        for (int k = 1; k <= 3; k++)
            if (ivaryparams[j][k] != expected.vary_ints[3 * (j - 1) + k - 1])
                throw differs("the kind or index " + std::to_string(k) + " of varied parameter " + std::to_string(j),
                              ivaryparams[j][k], expected.vary_ints[3 * (j - 1) + k - 1]);
    for (int run = 1; run <= nruns; run++)
        for (int j = 1; j <= nvaryparams; j++) {
            const double wanted = expected.vary_values[static_cast<std::size_t>(run - 1) * nvaryparams + j - 1];
            // The reader rounds decimal text to double, upstream directly to float: allow the difference.
            if (std::fabs(paramvalue[run][j] - wanted) > 1e-6 * std::fabs(wanted))
                throw differs("the value of varied parameter " + std::to_string(j) + " in run " + std::to_string(run),
                              paramvalue[run][j], wanted);
        }
}

// Checks the sizes analyzenet() derived against the memory this run still has to allocate. The dominant arrays
// are the three (nnv+1) x (nnv+1) matrices gvv and al (float) and mat (double) on the host and, on the GPU path,
// the double system matrix of the solver on the device (the solver keeps no host copy of it), plus per-grid-point
// arrays. Sizes are estimates. A memory figure the system could not report (0) is unknown, and that check is
// skipped. The GPU figure is system-wide only when NVML is available (see gpu_free_bytes); otherwise memory other
// processes hold is not subtracted on Windows and the message says so.
// Args: none. Returns: nothing; throws ValueError for an empty tissue domain or fewer than two vessel points and,
// with the numbers in the message, if the host RAM or GPU memory that is free now cannot hold the run.
void check_sizes() {
    if (nnt < 1) throw py::value_error("no tissue point lies inside the tissue domain; check the box, the grid and lb");
    if (nnv < 2)
        throw py::value_error("the network has fewer than two vessel points; use a smaller maxl or longer segments");
    const double n = static_cast<double>(nnv) + 1, grid = static_cast<double>(mxx) * myy * mzz;
    // setuparrays0/2: bytes per vessel, tissue, grid point
    double host = 16 * n * n + 200.0 * nnv + 64.0 * nnt + 8 * grid;
    double device = 0;
    if (useGPU > 0) {
        const double padded = static_cast<double>(nnv) + 100;  // greens() enlarges the GPU buffers by 100 points
        host += 44 * grid;
        device = 8 * padded * padded + 72.0 * nnv + 76 * grid;
    }
    const double host_free = static_cast<double>(rt::free_host_memory());
    bool system_wide = false;
    const double device_free = useGPU > 0 ? static_cast<double>(gpu_free_bytes(system_wide)) : 0;
    if ((host_free > 0 && host > host_free) || (device_free > 0 && device > device_free)) {
        const auto gib = [](double bytes) {
            char text[32];
            std::snprintf(text, sizeof text, "%.1f GiB", bytes / 1073741824.0);
            return std::string(text);
        };
        std::string message = "this run (" + std::to_string(nnv) + " vessel points, " + std::to_string(nnt) +
                              " tissue points) needs an estimated " + gib(host) + " of host RAM";
        if (useGPU > 0) message += " and " + gib(device) + " of GPU memory";
        message += " but only " + gib(host_free) + (useGPU > 0 ? " and " + gib(device_free) : "") + " are free";
        if (useGPU > 0 && !system_wide)
            message += " (the GPU figure is the CUDA runtime's, which on Windows counts only this process: memory held "
                       "by other programs is not subtracted, so a run that passes this check can still be very slow)";
        throw py::value_error(message);
    }
}

// ---------------------------------------------------------------------------
// The pipeline
// ---------------------------------------------------------------------------
// Copies the input files to Current/ like upstream main() does; files that do not exist are skipped, as
// CopyFile does there. Args: none (works in the runtime working directory). Returns: nothing.
void copy_inputs() {
    const fs::path base = fs::u8path(rt::workdir());
    fs::create_directories(base / "Current");
    for (const char* name : {"SoluteParams.dat", "IntravascRes.dat", "ContourParams.dat", "VaryParams.dat",
                             "Network.dat", "tissrate.cpp.dat"}) {
        std::error_code ec;
        fs::copy_file(base / name, base / "Current" / name, fs::copy_options::overwrite_existing, ec);
    }
}

// Runs the upstream pipeline on the files of the working directory.
// Args: full - true reproduces everything main() does, including the picture, histogram and CMGUI files;
// false stops at what the numbers need (greens() and the outputs it writes itself); use_gpu - the useGPU value to
// use instead of the one in SoluteParams.dat, or -1 to keep the file's; expected - see check_read.
// Returns: nothing.
void run_pipeline(bool full, int use_gpu, const Expected& expected) {
    char fname[80];
    int iseg, inod, j, isp;
    FILE* ofp;

    if (full) copy_inputs();
    input();
    check_read(expected);
    if (use_gpu >= 0) useGPU = use_gpu;
    check_device();
    if (useGPU) gpu_begin();
    is2d = mzz == 1 ? 1 : 0;
    setuparrays0();
    setuparrays1(nseg, nnod);
    analyzenet();
    check_sizes();
    setuparrays2(nnv, nnt);

    if (useGPU) {
        nntGPU = mxx * myy * mzz;  // the maximum possible number of tissue points
        nnvGPU = 2000;             // greens() enlarges this when the network needs it
        g_gpu_ready = true;        // from here on release_gpu() has something to do, also after a partial failure
        bicgstabBLASDinit(nnvGPU);
        bicgstabBLASStinit(nntGPU);
        tissueGPUinit(nntGPU, nnvGPU);
        check_cuda("allocating the GPU buffers");
        check_kernels();
    }

    if (full) {
        for (iseg = 1; iseg <= nseg; iseg++) segvar[iseg] = segname[iseg];
        for (inod = 1; inod <= nnod; inod++) nodvar[inod] = nodname[inod];
        picturenetwork(nodvar, segvar, "Current/NetNodesSegs.ps");
        for (iseg = 1; iseg <= nseg; iseg++) {
            if (segtyp[iseg] == 4 || segtyp[iseg] == 5)
                segvar[iseg] = log(fabs(qdata[iseg]));
            else
                segvar[iseg] = 0.;
        }
        cmgui(segvar);

        ofp = rt::open_file("Current/summary.out", "w");
        std::fprintf(ofp, "imain kmain ");
        for (j = 1; j <= nvaryparams; j++) {
            switch (ivaryparams[j][1]) {
                case 1:
                    std::fprintf(ofp, "   q0fac    ");
                    break;
                case 2:
                    std::fprintf(ofp, " solutefac[%i]", ivaryparams[j][2]);
                    break;
                case 3:
                    std::fprintf(ofp, " diff[%i]     ", ivaryparams[j][2]);
                    break;
                case 4:
                    std::fprintf(ofp, " intravascfac[%i]", ivaryparams[j][2]);
                    break;
                case 5:
                    std::fprintf(ofp, " tissparam[%i][%i]", ivaryparams[j][2], ivaryparams[j][3]);
                    break;
                case 6:
                    std::fprintf(ofp, "   p50     ");
                    break;
            }
        }
        for (isp = 1; isp <= nsp; isp++) std::fprintf(ofp, "  pmean[%i]  ", isp);
        for (j = 1; j <= npostgreensout; j++) std::fprintf(ofp, " postgreens[%i]", j);
        std::fprintf(ofp, "\n");
        rt::close_file(ofp);
    }

    // The loop over runs with different parameter values.
    for (imain = 1; imain <= nruns; imain++) {
        for (j = 1; j <= nvaryparams; j++) {
            switch (ivaryparams[j][1]) {
                case 1:
                    q0fac = paramvalue[imain][j];
                    break;
                case 2:
                    solutefac[ivaryparams[j][2]] = paramvalue[imain][j];
                    break;
                case 3:
                    diff[ivaryparams[j][2]] = paramvalue[imain][j];
                    break;
                case 4:
                    intravascfac[ivaryparams[j][2]] = paramvalue[imain][j];
                    break;
                case 5:
                    tissparam[ivaryparams[j][2]][ivaryparams[j][3]] = paramvalue[imain][j];
                    break;
                case 6:
                    p50 = paramvalue[imain][j];
                    break;
            }
        }
        greens();
        if (useGPU) check_cuda("the iteration");
        if (!full) continue;

        ofp = rt::open_file("Current/summary.out", "a");
        std::fprintf(ofp, "%4i  %4i  ", imain, kmain);
        for (j = 1; j <= nvaryparams; j++) std::fprintf(ofp, "%12f ", paramvalue[imain][j]);
        for (isp = 1; isp <= nsp; isp++) std::fprintf(ofp, "%12f ", pmeant[isp]);
        if (npostgreensparams) postgreens();
        if (npostgreensout)
            for (j = 1; j <= npostgreensout; j++) std::fprintf(ofp, "%12f ", postgreensout[j]);
        std::fprintf(ofp, "\n");
        rt::close_file(ofp);

        for (iseg = 1; iseg <= nseg; iseg++) segvar[iseg] = pvseg[iseg][1];
        for (inod = 1; inod <= nnod; inod++) nodvar[inod] = nodname[inod];
        std::snprintf(fname, sizeof fname, "Current/NetNodesOxygen%03i.ps", imain);
        picturenetwork(nodvar, segvar, fname);
        cmgui(segvar);
        std::snprintf(fname, sizeof fname, "Current/Contour%03i.ps", imain);
        contour(fname);
        std::snprintf(fname, sizeof fname, "Current/Histogram%03i.out", imain);
        histogram(fname);
    }
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------
using Array = py::array_t<double>;

// Copies a 1-based vector into a new 0-based array. Args: v - the vector; n - its length. Returns: the array.
template <class T>
Array to_array(const T* v, int n) {
    Array out(n);
    auto view = out.mutable_unchecked<1>();
    for (int i = 0; i < n; i++) view(i) = v[i + 1];
    return out;
}

// Collects the results of the last run from the upstream globals.
// Args: none. Returns: a dict of arrays and scalars named after the upstream variables; indices are 0-based and
// per-segment values of segments that are not flowing (segtyp other than 4 or 5) are NaN.
py::dict collect() {
    py::dict out;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto per_segment = [&](auto value) {
        Array a(nseg);
        auto view = a.mutable_unchecked<1>();
        for (int i = 1; i <= nseg; i++) view(i - 1) = (segtyp[i] == 4 || segtyp[i] == 5) ? double(value(i)) : nan;
        return a;
    };
    py::array_t<std::int64_t> points({static_cast<py::ssize_t>(nnt), static_cast<py::ssize_t>(3)});
    py::array_t<std::int32_t> mainseg_out(nnv),
        nbou_out({static_cast<py::ssize_t>(mxx), static_cast<py::ssize_t>(myy), static_cast<py::ssize_t>(mzz)});
    Array vessel_xyz({static_cast<py::ssize_t>(nnv), static_cast<py::ssize_t>(3)});
    Array pt_out(nnt), qt_out(nnt), dtmin_out(nnt), pv_out(nnv), pev_out(nnv), qv_out(nnv), cv_out(nnv);
    {
        auto p3 = points.mutable_unchecked<2>();
        auto xyz = vessel_xyz.mutable_unchecked<2>();
        auto ms = mainseg_out.mutable_unchecked<1>();
        auto nb = nbou_out.mutable_unchecked<3>();
        auto a = pt_out.mutable_unchecked<1>(), b = qt_out.mutable_unchecked<1>(),
             c1 = dtmin_out.mutable_unchecked<1>();
        auto d = pv_out.mutable_unchecked<1>(), e = pev_out.mutable_unchecked<1>(), f = qv_out.mutable_unchecked<1>(),
             g = cv_out.mutable_unchecked<1>();
        for (int i = 1; i <= nnt; i++) {
            for (int k = 1; k <= 3; k++) p3(i - 1, k - 1) = tisspoints[k][i] - 1;
            a(i - 1) = pt[i][1];
            b(i - 1) = qt[i][1];
            c1(i - 1) = dtmin[i];
        }
        for (int i = 1; i <= nnv; i++) {
            ms(i - 1) = mainseg[i] - 1;
            for (int k = 1; k <= 3; k++) xyz(i - 1, k - 1) = ax[k][i];
            d(i - 1) = pv[i][1];
            e(i - 1) = pev[i][1];
            f(i - 1) = qv[i][1];
            g(i - 1) = cv[i][1];
        }
        for (int i = 1; i <= mxx; i++)
            for (int j = 1; j <= myy; j++)
                for (int k = 1; k <= mzz; k++) nb(i - 1, j - 1, k - 1) = nbou[i][j][k] - 1;
    }
    out["tisspoints"] = points;
    out["nbou"] = nbou_out;
    out["axt"] = to_array(axt, mxx);
    out["ayt"] = to_array(ayt, myy);
    out["azt"] = to_array(azt, mzz);
    out["pt"] = pt_out;
    out["qt"] = qt_out;
    out["dtmin"] = dtmin_out;
    out["mainseg"] = mainseg_out;
    out["ax"] = vessel_xyz;
    out["pv"] = pv_out;
    out["pev"] = pev_out;
    out["qv"] = qv_out;
    out["cv"] = cv_out;
    out["lseg"] = per_segment([](int i) { return lseg[i]; });
    out["gamma1"] = per_segment([](int i) { return gamma1[i][1]; });
    out["pvseg"] = per_segment([](int i) { return pvseg[i][1]; });
    out["pevseg"] = per_segment([](int i) { return pevseg[i][1]; });
    out["qvseg"] = per_segment([](int i) { return qvseg[i][1]; });
    out["lowflow"] = per_segment([](int i) { return lowflow[i]; });
    out["g0"] = g0[1];
    out["qtsum"] = qtsum[1];
    out["qvsum"] = qvsum[1];
    out["pmeant"] = pmeant[1];
    out["pmeanv"] = pmeanv[1];
    out["vol"] = vol;
    out["kmain"] = kmain;
    out["nmax"] = nmax;
    return out;
}

// ---------------------------------------------------------------------------
// Bound functions
// ---------------------------------------------------------------------------
// Wraps a function so it runs under the global try-lock; this is the single place that serializes access to
// the upstream globals. Args: fn - the function to expose. Returns: a callable with fn's signature that throws
// BusyError if another thread is inside Greens or if the calling thread already is (a std::mutex must not be
// locked twice by one thread, which happens when the echo callback or a signal handler calls Greens again).
template <class R, class... A>
auto locked(R (*fn)(A...)) {
    return [fn](A... args) -> R {
        if (g_owner.load() == std::this_thread::get_id())
            throw BusyError(
                "a Greens computation is already running in this thread (a call from the echo callback or a signal "
                "handler cannot be nested)");
        std::unique_lock<std::mutex> lock(g_mutex, std::try_to_lock);
        if (!lock.owns_lock())
            throw BusyError(
                "a Greens computation is already running in another thread; it holds global state and "
                "cannot run two at once");
        g_owner.store(std::this_thread::get_id());
        struct ClearOwner {
            ~ClearOwner() { g_owner.store(std::thread::id()); }
        } clear_owner;
        return fn(std::forward<A>(args)...);
    };
}

// Runs the pipeline on a directory and returns the results; whatever happens, the upstream state is released
// and reset afterwards, so the next call starts from scratch. Console output is captured; every piece of it is
// also the point at which a pending Ctrl-C (KeyboardInterrupt) stops the run.
// Args: workdir - directory with SoluteParams.dat, IntravascRes.dat, Network.dat, ContourParams.dat and optionally
// VaryParams.dat and PostGreensParams.dat; full - reproduce all of main() (see run_pipeline); use_gpu - the
// useGPU value to use instead of the one in SoluteParams.dat, or -1 to keep it; echo - forward the console output
// to Python's stdout while it is produced; expected - what the Python readers validated (see check_read); log - a
// list that receives the console output as one string, also when the run fails.
// Returns: a dict with the results (see collect). Throws ValueError for input that upstream cannot handle, OSError
// for a missing file and RuntimeError for an aborted run or a CUDA error.
py::dict run(const std::string& workdir, bool full, int use_gpu, bool echo, const py::dict& expected_dict,
             py::list log) {
    Expected expected;
    for (const auto& item : expected_dict) {
        const std::string name = item.first.cast<std::string>();
        if (name == "vary_ints")
            expected.vary_ints = item.second.cast<std::vector<int>>();
        else if (name == "vary_values")
            expected.vary_values = item.second.cast<std::vector<double>>();
        else
            expected.ints[name] = item.second.cast<long long>();
    }
    rt::set_workdir(workdir);
    rt::take_output();  // forget what an earlier run left
    rt::set_sink([echo](const std::string& text) {
        py::gil_scoped_acquire acquire;
        if (echo) py::print(from_latin1(text), py::arg("end") = "", py::arg("flush") = true);
        if (PyErr_CheckSignals() != 0) throw py::error_already_set();
    });
    // The loops that print nothing for minutes poll through this (see runtime_api.h); the watchdog asks every 50 ms.
    rt::set_poll(
        [] {
            py::gil_scoped_acquire acquire;
            if (PyErr_CheckSignals() != 0) throw py::error_already_set();
        },
        POLL_INTERVAL_MS);
    py::dict result;
    std::exception_ptr error;
    {
        py::gil_scoped_release release;
        try {
            reset_globals();
            run_pipeline(full, use_gpu, expected);
            rt::set_poll({});
            py::gil_scoped_acquire acquire;
            result = collect();
        } catch (...) {
            error = std::current_exception();
        }
        rt::set_poll({});
        release_gpu();
        rt::close_open_files();
        rt::free_all();
        reset_globals();
        rt::set_sink({});
        rt::set_workdir("");
    }
    log.append(from_latin1(rt::take_output()));
    if (error) std::rethrow_exception(error);
    return result;
}

}  // namespace

PYBIND11_MODULE(_greens, m) {
    m.doc() = "Bindings for GreensV4_GPU (Secomb): oxygen transport from microvascular networks to tissue.";

    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const rt::FileError& e) {
            PyErr_SetString(PyExc_OSError, e.what());
        } catch (const BusyError& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
        }
    });

    m.def("run", locked(&run), py::arg("workdir"), py::arg("full"), py::arg("use_gpu"), py::arg("echo"),
          py::arg("expected"), py::arg("log"),
          "Run the Greens pipeline on the data files in workdir and return the results as a dict.");
    m.def("gpu_count", &gpu_count, "Number of CUDA devices usable by this build (0 if built without CUDA).");
    m.attr("compiler") =
#ifdef _MSC_VER
        "msvc";
#else
        "gnu";
#endif
    m.attr("has_cuda") =
#ifdef GREENS_HAS_CUDA
        true;
#else
        false;
#endif
}
