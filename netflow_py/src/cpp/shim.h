// Force-included into every upstream NetFlowV2 source file (never into the
// binding code). It reroutes the C runtime calls that make the original
// program unsafe to host inside a long-lived Python process:
//
//   fopen/fclose  - paths resolve against a configurable working directory,
//                   output folders are created on demand, and a missing file
//                   raises an exception instead of dereferencing NULL
//   printf        - output is captured so Python can display and inspect it
//   malloc/free   - allocations are tracked so the global state can be
//                   released and rebuilt between runs
//   exit          - raises an exception instead of killing the interpreter
//
// The upstream sources themselves stay untouched.
#ifndef NETFLOW_SHIM_H
#define NETFLOW_SHIM_H

// Pull in every standard header the upstream sources use *before* defining
// the macros, so the real declarations are never rewritten.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "runtime.h"

#define fopen netflow_rt::open_file
#define fclose netflow_rt::close_file
#define printf netflow_rt::print
#define malloc netflow_rt::alloc
#define free netflow_rt::release
#define exit netflow_rt::fatal

#endif
