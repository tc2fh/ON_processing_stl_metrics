// Definitions of the upstream GreensV4_GPU global state and its reset.
//
// Upstream defines these variables in main.cpp, which is not compiled into the Python module (it holds the
// command line entry point). globals.def lists the same declarations, so every other upstream translation unit
// links unchanged, and reset_globals() can return them all to their start-up values between runs.
#include <math.h>

#include "globals.h"

#define GREENS_NUM(type, name) type name;
#define GREENS_INIT(type, name, value) type name = value;
#define GREENS_PTR(type, name) type name;
#include "globals.def"
#undef GREENS_NUM
#undef GREENS_INIT
#undef GREENS_PTR

// Sets every global to the value it has at program start. Args: none. Returns: nothing.
void reset_globals() {
#define GREENS_NUM(type, name) name = 0;
#define GREENS_INIT(type, name, value) name = value;
#define GREENS_PTR(type, name) name = nullptr;
#include "globals.def"
#undef GREENS_NUM
#undef GREENS_INIT
#undef GREENS_PTR
}
