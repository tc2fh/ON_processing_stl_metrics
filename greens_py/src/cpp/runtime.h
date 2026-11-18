// Runtime services that replace raw C runtime calls inside the upstream GreensV4_GPU sources (see shim.h).
// Deliberately free of any Python dependency.
#ifndef GREENS_RUNTIME_H
#define GREENS_RUNTIME_H

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

#include "runtime_api.h"

namespace greens_rt {

// Raised when a data file cannot be opened.
struct FileError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Most captured console output kept per run, in bytes: the first and the last half of it when more is printed.
inline constexpr std::size_t MAX_OUTPUT = 8u << 20;

// Raised when upstream code asks to terminate the process.
struct FatalError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// --- control surface used by the bindings ----------------------------------
// Sets the directory for relative file names. Args: dir - directory, empty for the process cwd. Returns: nothing.
void set_workdir(const std::string& dir);
// Args: none. Returns: the current working directory as UTF-8, empty if unset.
std::string workdir();
// Sets where captured output is forwarded as it is produced. Args: sink - called with each piece of text,
// or an empty function for none. Returns: nothing.
void set_sink(std::function<void(const std::string&)> sink);
// Args: none. Returns: the text printed since the last call (the buffer is emptied, and so is the text remembered
// for the next fatal()). If more than MAX_OUTPUT bytes were printed the middle is left out and says so.
std::string take_output();
// Starts or stops the Ctrl-C polling of the long upstream loops: a watchdog thread sets poll_due (runtime_api.h)
// every `interval_ms` and the loops that find it set call `callback`, which may throw to stop the run.
// Args: callback - the function to call, or an empty function to stop polling; interval_ms - time between
// the watchdog's wake-ups. Returns: nothing.
void set_poll(std::function<void()> callback, int interval_ms = 0);
// Args: none. Returns: the physical memory in bytes that is free for new allocations now (0 if unknown).
std::uint64_t free_host_memory();
// Asks the driver for the memory that is free on a GPU system-wide, which counts other processes too (the CUDA
// runtime's own query only does on Linux; on Windows it reports this process's budget).
// Args: uuid - the 16 byte UUID of the CUDA device. Returns: free bytes, 0 if the NVML library of the driver is
// missing or does not know the device.
std::uint64_t nvml_free_bytes(const unsigned char uuid[16]);
// Args: none. Returns: the name of a delay-loaded GPU library that cannot be loaded, empty if all can.
std::string missing_gpu_library();
// Frees all tracked blocks. Args: none. Returns: nothing.
void free_all();
// Closes files an aborted upstream call left open. Args: none. Returns: nothing.
void close_open_files();

}  // namespace greens_rt

#endif
