// Force-included into every upstream GreensV4_GPU source file (never into the binding code). It reroutes the C
// runtime calls that make the original program unsafe to host inside a long-lived Python process:
//
//   fopen/fclose  - paths resolve against a configurable working directory, output folders are created on
//                   demand, and a missing file raises an exception instead of dereferencing NULL
//   printf/fprintf to stderr - output is captured so Python can display and inspect it
//   malloc/free   - allocations are tracked so the global state can be released between runs
//   exit          - raises an exception instead of killing the interpreter
//   sqrt/fabs/abs - only in greens.cpp, bicgstab.cpp, gaussj.cpp and ludcmp.cpp: the same results, with a check
//                   for Ctrl-C in front (see runtime_api.h)
//
// The upstream files this is included into are compiled as they are; four files are replaced by our own versions
// (nrutil.cpp and the three bicgstabBLASD*.cpp, see src/cpp/nrutil.cpp and src/cuda/bicgstabBLASD.cpp).
#ifndef GREENS_SHIM_H
#define GREENS_SHIM_H

// The CUDA headers are pulled in first for the GPU sources: they mention some of the names redefined below.
// <cmath> is needed there because the upstream bicgstabBLAS*.cpp call abs() on a double and include only
// C headers, which makes the call ambiguous (MSVC) or truncates it to int; the C++ overload is what they mean.
#ifdef GREENS_GPU_SOURCE
#include <cmath>
#include <cublas.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#endif

// Every standard header the upstream sources include is pulled in *before* the macros are defined, so the real
// declarations are never rewritten (libstdc++'s <string>, which input.cpp includes, breaks at run time if it is
// parsed after them). <cmath> is deliberately left out: it adds float overloads of pow, sqrt and others that
// the upstream files do not see, which changes their rounding (see runtime_api.h).
#ifndef __APPLE__
#include <malloc.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>

#include "runtime_api.h"

#define fopen greens_rt::open_file
#define fclose greens_rt::close_file
#define printf greens_rt::print
#define fprintf greens_rt::file_print
#define malloc greens_rt::alloc
#define free greens_rt::release
#define exit greens_rt::fatal

// The files whose loops run for minutes without printing or allocating (CMake defines GREENS_POLL for them) poll
// for Ctrl-C from the math functions their inner loops call: sqrt (interaction matrices), fabs (solvers) and the
// integer abs (tissue sweep).
#ifdef GREENS_POLL
#define sqrt greens_rt::checked_sqrt
#define fabs greens_rt::checked_fabs
#define abs greens_rt::checked_abs
#endif

#endif
