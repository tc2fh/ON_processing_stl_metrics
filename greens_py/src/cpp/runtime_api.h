// The functions of greens_rt that replace C runtime calls inside the upstream sources, declared with C headers
// only. shim.h includes this instead of runtime.h: runtime.h pulls in <functional>, <filesystem> and more, which
// would change which overloads (float or double math functions, for instance) the upstream code resolves to, and
// with that its rounding.
#ifndef GREENS_RUNTIME_API_H
#define GREENS_RUNTIME_API_H

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#include <atomic>

namespace greens_rt {

// Set a few times per second by a watchdog thread while a run is going on (see set_poll in runtime.h); the long
// loops of the upstream sources test it through poll() so that Ctrl-C reaches them within a bounded time.
extern std::atomic<bool> poll_due;
// Runs the poll callback of the bindings (which may throw to stop the run) and clears poll_due.
void poll_slow();
// Cheap check for the hot loops. Args: none. Returns: nothing; throws if the run must stop.
inline void poll() {
    if (poll_due.load(std::memory_order_relaxed)) poll_slow();
}
// Math functions of the C library with a poll() in front, defined in place of sqrt, fabs and abs in the upstream
// files with long silent loops (shim.h, GREENS_POLL); the results are those of the library functions.
inline double checked_sqrt(double x) {
    poll();
    return ::sqrt(x);
}
inline double checked_fabs(double x) {
    poll();
    return ::fabs(x);
}
inline int checked_abs(int x) {
    poll();
    return ::abs(x);
}

// fopen replacement. Args: path, mode - as for fopen. Returns: the open file; throws FileError on failure.
FILE* open_file(const char* path, const char* mode);
// fclose replacement. Args: fp - open file. Returns: fclose's result.
int close_file(FILE* fp);
// printf replacement that captures output. Args: format and arguments as for printf. Returns: characters formatted.
int print(const char* format, ...);
// fprintf replacement: text for stderr is captured like printf output, any other stream is written as usual.
// Args: stream, format and arguments as for fprintf. Returns: characters formatted.
int file_print(FILE* stream, const char* format, ...);
// malloc replacement with tracking. Args: size - bytes. Returns: a zero-filled block, nullptr on failure.
void* alloc(size_t size);
// free replacement. Args: ptr - block from alloc or nullptr. Returns: nothing.
void release(void* ptr);
// exit replacement. Args: code - exit code. Returns: never; throws FatalError carrying the last stderr text.
[[noreturn]] void fatal(int code);

}  // namespace greens_rt

#endif
