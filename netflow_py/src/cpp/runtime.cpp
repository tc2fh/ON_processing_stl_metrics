// Implementation of the runtime services declared in runtime.h: working directory aware file opening,
// captured console output, tracked allocation by group, and exception based exit.
#include "runtime.h"

#include <cerrno>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace netflow_rt {

namespace {

fs::path g_workdir;
std::string g_output;
Group g_group = GROUP_STATE;
std::unordered_map<void *, Group> g_allocations;
std::unordered_set<std::FILE *> g_open_files;

}  // namespace

// Sets the directory against which relative file names resolve.
// Args: dir - directory, or empty for the process working directory. Returns: nothing.
void set_workdir(const std::string &dir) {
    g_workdir = dir.empty() ? fs::path() : fs::absolute(fs::u8path(dir));
}

// Args: none. Returns: the current working directory as UTF-8, empty if unset.
std::string workdir() { return g_workdir.u8string(); }

// fopen replacement: resolves the path against the working directory, creates parent directories when
// writing and tracks the handle. Args: path, mode - as for fopen. Returns: the open file; throws FileError
// if it cannot be opened.
std::FILE *open_file(const char *path, const char *mode) {
    fs::path full = fs::u8path(path);
    if (!full.is_absolute() && !g_workdir.empty()) full = g_workdir / full;
    const bool writing = std::strpbrk(mode, "wa+") != nullptr;
    if (writing && full.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(full.parent_path(), ec);
    }
#ifdef _WIN32
    const std::wstring wide_mode(mode, mode + std::strlen(mode));
    std::FILE *fp = _wfopen(full.wstring().c_str(), wide_mode.c_str());
#else
    std::FILE *fp = std::fopen(full.string().c_str(), mode);
#endif
    if (fp == nullptr) {
        throw FileError(std::string("cannot open '") + full.u8string() + "' (mode '" + mode +
                        "'): " + std::strerror(errno));
    }
    g_open_files.insert(fp);
    return fp;
}

// fclose replacement that stops tracking the handle. Args: fp - open file. Returns: fclose's result.
int close_file(std::FILE *fp) {
    g_open_files.erase(fp);
    return std::fclose(fp);
}

// Closes every file an aborted upstream call left open. Args: none. Returns: nothing.
void close_open_files() {
    for (std::FILE *fp : g_open_files) std::fclose(fp);
    g_open_files.clear();
}

// printf replacement: appends the formatted text to the captured output.
// Args: format - printf format; ... - its arguments. Returns: the number of characters formatted.
int print(const char *format, ...) {
    va_list args;
    va_start(args, format);
    va_list measure;
    va_copy(measure, args);
    const int needed = std::vsnprintf(nullptr, 0, format, measure);
    va_end(measure);
    if (needed > 0) {
        std::vector<char> buffer(static_cast<std::size_t>(needed) + 1);
        std::vsnprintf(buffer.data(), buffer.size(), format, args);
        g_output.append(buffer.data(), static_cast<std::size_t>(needed));
    }
    va_end(args);
    return needed;
}

// Args: none. Returns: the text captured since the last call; the buffer is emptied.
std::string take_output() {
    std::string out;
    out.swap(g_output);
    return out;
}

// malloc replacement: zero-filled, tracked allocation in the current group.
// Args: size - bytes. Returns: the block (nullptr if allocation fails).
void *alloc(std::size_t size) {
    // Zero-filled so that slots upstream never writes (unused adjacency
    // entries, the Numerical Recipes offset slot) hold a defined value.
    void *ptr = std::calloc(size == 0 ? 1 : size, 1);
    if (ptr != nullptr) g_allocations.emplace(ptr, g_group);
    return ptr;
}

// free replacement that stops tracking the block. Args: ptr - block from alloc, or nullptr. Returns: nothing.
void release(void *ptr) {
    if (ptr == nullptr) return;
    g_allocations.erase(ptr);
    std::free(ptr);
}

// Selects the group that later allocations belong to. Args: group - allocation group. Returns: nothing.
void set_group(Group group) { g_group = group; }

// Frees every tracked block of one group. Args: group - allocation group. Returns: nothing.
void free_group(Group group) {
    for (auto it = g_allocations.begin(); it != g_allocations.end();) {
        if (it->second == group) {
            std::free(it->first);
            it = g_allocations.erase(it);
        } else {
            ++it;
        }
    }
}

// Frees every tracked block. Args: none. Returns: nothing.
void free_all() {
    for (auto &entry : g_allocations) std::free(entry.first);
    g_allocations.clear();
}

// Args: none. Returns: the number of tracked blocks that are still allocated.
std::size_t live_allocations() { return g_allocations.size(); }

// exit replacement: turns a process exit into an exception. Args: code - the exit code upstream asked for.
// Returns: never returns; throws FatalError.
void fatal(int code) {
    throw FatalError("NetFlow aborted with exit code " + std::to_string(code) +
                     " (Numerical Recipes run-time error, typically an allocation failure)");
}

}  // namespace netflow_rt
