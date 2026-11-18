// Stand-in for cutil_inline.h of the CUDA SDK samples (circa 2012), which the upstream GPU sources include.
// They use none of its checking macros, only the CUDA runtime it pulled in, plus cudaThreadExit(), which the
// runtime no longer declares. That call was an alias of cudaDeviceReset(); here it only waits for the device to
// finish, because resetting the device from inside a Python process would destroy the CUDA context of every
// other library in it. The upstream *end routines free all their buffers explicitly before calling it.
#ifndef GREENS_COMPAT_CUTIL_INLINE_H
#define GREENS_COMPAT_CUTIL_INLINE_H

#include <cuda_runtime.h>

inline cudaError_t cudaThreadExit() { return cudaDeviceSynchronize(); }

#endif
