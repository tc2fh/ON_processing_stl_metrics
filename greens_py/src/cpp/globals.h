// Extern declarations of the upstream GreensV4_GPU global state (listed in globals.def) and the routine that
// resets all of it. Included by the bindings; the upstream sources declare what they use themselves.
#ifndef GREENS_GLOBALS_H
#define GREENS_GLOBALS_H

#define GREENS_NUM(type, name) extern type name;
#define GREENS_INIT(type, name, value) extern type name;
#define GREENS_PTR(type, name) extern type name;
#include "globals.def"
#undef GREENS_NUM
#undef GREENS_INIT
#undef GREENS_PTR

// Sets every global to the value it has at program start. Args: none. Returns: nothing. The memory the
// pointers referred to is not freed here (see greens_rt::free_all).
void reset_globals();

#endif
