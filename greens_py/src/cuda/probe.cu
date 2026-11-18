// A kernel launch that does nothing, to find out right after the GPU buffers are allocated whether the device
// code of this build can run on the selected device. Without it a build whose architectures do not include the
// device (PTX is not embedded for newer ones, and the driver cannot always JIT it) fails only when upstream's
// first kernel launches, after the setup of the whole run.
#include <cuda_runtime.h>

namespace {
__global__ void empty_kernel() {}
}  // namespace

// Launches empty_kernel on the current device and waits for it.
// Args: none. Returns: cudaSuccess, or the error that stopped the launch or the kernel.
cudaError_t greens_probe_kernel() {
    empty_kernel<<<1, 1>>>();
    const cudaError_t launched = cudaGetLastError();
    return launched != cudaSuccess ? launched : cudaDeviceSynchronize();
}
