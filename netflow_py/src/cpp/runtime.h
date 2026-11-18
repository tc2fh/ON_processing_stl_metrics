// Runtime services that replace raw C runtime calls inside the upstream
// NetFlowV2 sources (see shim.h). Deliberately free of any Python dependency.
#ifndef NETFLOW_RUNTIME_H
#define NETFLOW_RUNTIME_H

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace netflow_rt {

// Raised when a data file cannot be opened.
struct FileError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Raised when upstream code asks to terminate the process.
struct FatalError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Allocation groups let one stage of the pipeline be released on its own.
enum Group : int { GROUP_STATE = 0, GROUP_ARRAYS = 1 };

// --- replacements used by the upstream sources -----------------------------
// fopen replacement. Args: path, mode - as for fopen. Returns: the open file; throws FileError on failure.
std::FILE *open_file(const char *path, const char *mode);
// fclose replacement. Args: fp - open file. Returns: fclose's result.
int close_file(std::FILE *fp);
// printf replacement that captures output. Args: format and arguments as for printf. Returns: characters formatted.
int print(const char *format, ...);
// malloc replacement with tracking. Args: size - bytes. Returns: a zero-filled block.
void *alloc(std::size_t size);
// free replacement. Args: ptr - block from alloc or nullptr. Returns: nothing.
void release(void *ptr);
// exit replacement. Args: code - exit code. Returns: never; throws FatalError.
[[noreturn]] void fatal(int code);

// --- control surface used by the bindings ----------------------------------
// Sets the directory for relative file names. Args: dir - directory, empty for the process cwd. Returns: nothing.
void set_workdir(const std::string &dir);
// Args: none. Returns: the current working directory as UTF-8, empty if unset.
std::string workdir();

// Selects the group later allocations belong to. Args: group. Returns: nothing.
void set_group(Group group);
// Frees all blocks of a group. Args: group. Returns: nothing.
void free_group(Group group);
// Frees all tracked blocks. Args: none. Returns: nothing.
void free_all();
// Args: none. Returns: the number of live tracked blocks.
std::size_t live_allocations();

// Closes files an aborted upstream call left open. Args: none. Returns: nothing.
void close_open_files();

// Args: none. Returns: the text printed since the last call (the buffer is emptied).
std::string take_output();

}  // namespace netflow_rt

#endif
