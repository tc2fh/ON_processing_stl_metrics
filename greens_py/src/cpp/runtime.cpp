// Implementation of the runtime services declared in runtime.h: working directory aware file opening,
// captured console output, tracked allocation and exception based exit.
#include "runtime.h"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace greens_rt {

namespace {

fs::path g_workdir;
std::string g_output;  // the first half of the captured output
std::string g_tail;    // the end of the output after that, trimmed when it grows too long
bool g_dropped = false;
std::string g_error_text;
std::function<void(const std::string&)> g_sink;
std::function<void()> g_poll;
std::mutex g_watchdog_mutex;
std::condition_variable g_watchdog_wake;
bool g_watchdog_stop = false;
std::thread g_watchdog;
std::unordered_set<void*> g_allocations;
std::unordered_set<std::FILE*> g_open_files;

// Formats printf style arguments. Args: format, args. Returns: the formatted text.
std::string format(const char* format, va_list args) {
    va_list measure;
    va_copy(measure, args);
    const int needed = std::vsnprintf(nullptr, 0, format, measure);
    va_end(measure);
    if (needed <= 0) return {};
    std::vector<char> buffer(static_cast<std::size_t>(needed) + 1);
    std::vsnprintf(buffer.data(), buffer.size(), format, args);
    return std::string(buffer.data(), static_cast<std::size_t>(needed));
}

// Appends text to the captured output and forwards it to the sink. Args: text. Returns: nothing.
void emit(const std::string& text) {
    const std::size_t half = MAX_OUTPUT / 2;
    const std::size_t room = g_output.size() < half ? half - g_output.size() : 0;
    g_output.append(text, 0, room);
    if (room < text.size()) {
        g_tail.append(text, room, std::string::npos);
        if (g_tail.size() > half) {
            g_tail.erase(0, g_tail.size() - half / 2);
            g_dropped = true;
        }
    }
    if (g_sink && !text.empty()) g_sink(text);
}

}  // namespace

std::atomic<bool> poll_due{false};

// Runs the poll callback; see runtime_api.h. Args: none. Returns: nothing; throws what the callback throws.
void poll_slow() {
    poll_due.store(false, std::memory_order_relaxed);
    if (g_poll) g_poll();
}

void set_poll(std::function<void()> callback, int interval_ms) {
    {
        std::lock_guard<std::mutex> lock(g_watchdog_mutex);
        g_watchdog_stop = true;
    }
    g_watchdog_wake.notify_all();
    if (g_watchdog.joinable()) g_watchdog.join();
    poll_due.store(false);
    g_poll = std::move(callback);
    if (!g_poll) return;
    g_watchdog_stop = false;
    g_watchdog = std::thread([interval_ms] {
        std::unique_lock<std::mutex> lock(g_watchdog_mutex);
        while (!g_watchdog_wake.wait_for(lock, std::chrono::milliseconds(interval_ms), [] { return g_watchdog_stop; }))
            poll_due.store(true, std::memory_order_relaxed);
    });
}

// Sets the directory against which relative file names resolve.
// Args: dir - directory, or empty for the process working directory. Returns: nothing.
void set_workdir(const std::string& dir) { g_workdir = dir.empty() ? fs::path() : fs::absolute(fs::u8path(dir)); }

// Args: none. Returns: the current working directory as UTF-8, empty if unset.
std::string workdir() { return g_workdir.u8string(); }

// Sets where captured output is forwarded as it is produced. Args: sink - receives each piece of text, or an
// empty function for none. Returns: nothing.
void set_sink(std::function<void(const std::string&)> sink) { g_sink = std::move(sink); }

// fopen replacement: resolves the path against the working directory, creates parent directories when writing
// and tracks the handle. Args: path, mode - as for fopen. Returns: the open file; throws FileError if it
// cannot be opened, except for the optional VaryParams.dat and PostGreensParams.dat, which give nullptr.
std::FILE* open_file(const char* path, const char* mode) {
    fs::path full = fs::u8path(path);
    if (!full.is_absolute() && !g_workdir.empty()) full = g_workdir / full;
    if (std::strpbrk(mode, "wa+") != nullptr && full.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(full.parent_path(), ec);
    }
#ifdef _WIN32
    const std::wstring wide_mode(mode, mode + std::strlen(mode));
    std::FILE* fp = _wfopen(full.wstring().c_str(), wide_mode.c_str());
#else
    std::FILE* fp = std::fopen(full.string().c_str(), mode);
#endif
    // Upstream tests these two files for existence by opening them, so a missing one is not an error.
    const std::string name = full.filename().string();
    if (fp == nullptr && (name == "VaryParams.dat" || name == "PostGreensParams.dat")) return nullptr;
    if (fp == nullptr)
        throw FileError(std::string("cannot open '") + full.u8string() + "' (mode '" + mode +
                        "'): " + std::strerror(errno));
    g_open_files.insert(fp);
    return fp;
}

// fclose replacement that stops tracking the handle. Args: fp - open file. Returns: fclose's result.
int close_file(std::FILE* fp) {
    g_open_files.erase(fp);
    return std::fclose(fp);
}

// Closes every file an aborted upstream call left open. Args: none. Returns: nothing.
void close_open_files() {
    for (std::FILE* fp : g_open_files) std::fclose(fp);
    g_open_files.clear();
}

// printf replacement: appends the formatted text to the captured output.
// Args: format - printf format; ... - its arguments. Returns: the number of characters formatted.
int print(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    const std::string text = format(fmt, args);
    va_end(args);
    emit(text);
    return static_cast<int>(text.size());
}

// fprintf replacement: text for stderr is captured (and remembered for the next fatal()), other streams are
// written as usual. Args: stream, fmt and its arguments. Returns: the number of characters formatted.
int file_print(std::FILE* stream, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    int written;
    if (stream == stderr) {
        const std::string text = format(fmt, args);
        g_error_text += text;
        emit(text);
        written = static_cast<int>(text.size());
    } else {
        written = std::vfprintf(stream, fmt, args);
    }
    va_end(args);
    return written;
}

// Args: none. Returns: the text captured since the last call; the buffer is emptied.
std::string take_output() {
    std::string out;
    out.swap(g_output);
    if (g_dropped) out += "\n[... output left out here: more than " + std::to_string(MAX_OUTPUT >> 20) + " MiB ...]\n";
    out += g_tail;
    g_tail.clear();
    g_dropped = false;
    g_error_text.clear();
    return out;
}

// malloc replacement: zero-filled, tracked allocation. Args: size - bytes. Returns: the block (nullptr if
// allocation fails).
void* alloc(std::size_t size) {
    // Zero-filled so that slots upstream never writes hold a defined value.
    void* ptr = std::calloc(size == 0 ? 1 : size, 1);
    if (ptr != nullptr) g_allocations.insert(ptr);
    return ptr;
}

// free replacement that frees only blocks it handed out. A pointer that is not tracked (null, already freed, or the
// result of arithmetic on a null pointer, which upstream's NR free routines produce for a buffer that was never
// allocated) is ignored, so cleanup after an aborted allocation sequence cannot corrupt the heap.
// Args: ptr - block from alloc. Returns: nothing.
void release(void* ptr) {
    if (g_allocations.erase(ptr) != 0) std::free(ptr);
}

// Args: none. Returns: the physical memory in bytes that is free for new allocations now (0 if unknown).
std::uint64_t free_host_memory() {
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof status;
    return GlobalMemoryStatusEx(&status) ? status.ullAvailPhys : 0;
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES), size = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && size > 0 ? static_cast<std::uint64_t>(pages) * size : 0;
#endif
}

std::uint64_t nvml_free_bytes(const unsigned char uuid[16]) {
    struct Memory {  // nvmlMemory_t
        unsigned long long total, free, used;
    };
    char name[48];
    std::snprintf(name, sizeof name, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  uuid[0], uuid[1], uuid[2], uuid[3], uuid[4], uuid[5], uuid[6], uuid[7], uuid[8], uuid[9], uuid[10],
                  uuid[11], uuid[12], uuid[13], uuid[14], uuid[15]);
#ifdef _WIN32
    HMODULE lib = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    const auto symbol = [&](const char* function) {
        return lib ? reinterpret_cast<void*>(GetProcAddress(lib, function)) : nullptr;
    };
#else
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    const auto symbol = [&](const char* function) { return lib ? dlsym(lib, function) : nullptr; };
#endif
    auto init = reinterpret_cast<int (*)()>(symbol("nvmlInit_v2"));
    auto shutdown = reinterpret_cast<int (*)()>(symbol("nvmlShutdown"));
    auto by_uuid = reinterpret_cast<int (*)(const char*, void**)>(symbol("nvmlDeviceGetHandleByUUID"));
    auto memory = reinterpret_cast<int (*)(void*, Memory*)>(symbol("nvmlDeviceGetMemoryInfo"));
    std::uint64_t free_bytes = 0;
    if (init && shutdown && by_uuid && memory && init() == 0) {
        void* device = nullptr;
        Memory info{};
        if (by_uuid(name, &device) == 0 && memory(device, &info) == 0) free_bytes = info.free;
        shutdown();
    }
#ifdef _WIN32
    if (lib) FreeLibrary(lib);
#else
    if (lib) dlclose(lib);
#endif
    return free_bytes;
}

// Loads the cuBLAS DLL, which the extension delay-loads so that CPU-only use never maps it. The delay-load helper
// searches with the classic DLL search order, which does not include the folders Python registered with
// os.add_dll_directory; loading the DLL here first, with the flags that do, makes the helper find it again by
// name. Without this check a missing DLL would stop the process with an exception at the first cuBLAS call.
// Args: none. Returns: the name of the DLL that cannot be loaded, empty if it can (or if none is delay-loaded).
std::string missing_gpu_library() {
#if defined(_WIN32) && defined(GREENS_CUBLAS_DLL)
    if (LoadLibraryExW(L"" GREENS_CUBLAS_DLL, nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) == nullptr)
        return GREENS_CUBLAS_DLL;
#endif
    return {};
}

// Frees every tracked block. Args: none. Returns: nothing.
void free_all() {
    for (void* ptr : g_allocations) std::free(ptr);
    g_allocations.clear();
}

// exit replacement: turns a process exit into an exception. Args: code - the exit code upstream asked for.
// Returns: never returns; throws FatalError.
void fatal(int code) {
    std::string message = "GreensV4 aborted with exit code " + std::to_string(code);
    std::string reason;
    g_error_text.swap(reason);
    if (!reason.empty()) message += ": " + reason;
    throw FatalError(message);
}

}  // namespace greens_rt
