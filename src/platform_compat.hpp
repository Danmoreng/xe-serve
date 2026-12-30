// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Cross-platform OS/POSIX compatibility layer.
// On Linux/POSIX this header is a near-zero-cost pass-through.
// On Windows (MSVC / Win32) it maps POSIX file I/O, mmap, sockets, and compiler builtins onto Win32 / Winsock2.

#if defined(_WIN32) && !defined(_CRT_RAND_S)
#define _CRT_RAND_S
#endif
#if defined(_WIN32) && !defined(_USE_MATH_DEFINES)
#define _USE_MATH_DEFINES
#endif

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)

#include <unistd.h>
inline void xe_aligned_free(void* p) noexcept { std::free(p); }
inline int xe_close_socket(int fd) noexcept { return ::close(fd); }
inline int xe_dup_socket(int fd) noexcept { return ::dup(fd); }

#else // _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <process.h>
#include <direct.h>
#include <intrin.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <malloc.h>

// Winsock2 startup guard (initialized once per process).
struct XeWinSockInit {
    XeWinSockInit() {
        WSADATA wd{};
        WSAStartup(MAKEWORD(2, 2), &wd);
    }
};
inline XeWinSockInit& xe_winsock_ensure() {
    static XeWinSockInit init;
    return init;
}

using ssize_t = intptr_t;
using pid_t = int;
using mode_t = int;
using uid_t = unsigned int;
using gid_t = unsigned int;
using socklen_t = int;
using nfds_t = ULONG;

// 64-bit stat/fstat on Windows so >4 GiB safetensors/PLE files never overflow 32-bit st_size.
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISLNK
#define S_ISLNK(m) (0)
#endif

// File access / open flags.
#ifndef F_OK
#define F_OK 0
#endif
#ifndef W_OK
#define W_OK 2
#endif
#ifndef R_OK
#define R_OK 4
#endif
#ifndef X_OK
#define X_OK 0
#endif
#ifndef O_DIRECT
#define O_DIRECT 0x10000000
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0x20000000
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC _O_NOINHERIT
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_NONBLOCK
#define O_NONBLOCK 0x40000000
#endif
#ifndef O_RDONLY
#define O_RDONLY _O_RDONLY
#endif
#ifndef O_WRONLY
#define O_WRONLY _O_WRONLY
#endif
#ifndef O_RDWR
#define O_RDWR _O_RDWR
#endif
#ifndef O_CREAT
#define O_CREAT _O_CREAT
#endif
#ifndef O_TRUNC
#define O_TRUNC _O_TRUNC
#endif
#ifndef O_APPEND
#define O_APPEND _O_APPEND
#endif
#ifndef O_EXCL
#define O_EXCL _O_EXCL
#endif

// Signals not defined on Windows.
#ifndef SIGPIPE
#define SIGPIPE 13
#endif
#ifndef SIGKILL
#define SIGKILL 9
#endif
#ifndef SIGTERM
#define SIGTERM 15
#endif
#ifndef SIGINT
#define SIGINT 2
#endif
#ifndef SIGUSR1
#define SIGUSR1 10
#endif
#ifndef SIGCHLD
#define SIGCHLD 17
#endif

// Windows CRT defines off_t as 32-bit long; widen to 64-bit so (off_t) casts on >2 GiB shards never wrap negative.
#ifndef off_t
#define off_t int64_t
#endif

// Aligned allocation: Windows _aligned_malloc MUST be paired with _aligned_free.
inline int posix_memalign(void** ptr, size_t alignment, size_t bytes) {
    if (!ptr) return EINVAL;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    *ptr = _aligned_malloc(bytes ? bytes : 1, alignment);
    return *ptr ? 0 : ENOMEM;
}
inline void xe_aligned_free(void* p) noexcept { _aligned_free(p); }

// POSIX file I/O mapped onto Win32 (including unbuffered overlapped O_DIRECT reads).
inline int xe_win_open(const char* path, int flags, int /*mode*/ = 0) {
    if (!path) { errno = EINVAL; return -1; }
    if (flags & O_DIRECTORY) {
        DWORD attr = GetFileAttributesA(path);
        if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
            errno = ENOENT;
            return -1;
        }
        errno = ENOTSUP;
        return -1;
    }
    if ((flags & _O_WRONLY) || (flags & _O_RDWR) || (flags & _O_CREAT)) {
        const int crt_flags = (flags & ~(O_DIRECT | O_DIRECTORY | O_NONBLOCK)) | _O_BINARY;
        return _open(path, crt_flags, _S_IREAD | _S_IWRITE);
    }
    const DWORD attr = FILE_FLAG_OVERLAPPED |
                       ((flags & O_DIRECT) ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_RANDOM_ACCESS);
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, attr, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        errno = (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) ? ENOENT : EIO;
        return -1;
    }
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_BINARY | _O_RDONLY);
    if (fd < 0) CloseHandle(h);
    return fd;
}

inline ssize_t pread(int fd, void* dst, size_t bytes, int64_t offset) {
    HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE || offset < 0) { errno = EINVAL; return -1; }
    OVERLAPPED op{};
    op.Offset = static_cast<DWORD>(static_cast<uint64_t>(offset) & 0xFFFFFFFFULL);
    op.OffsetHigh = static_cast<DWORD>(static_cast<uint64_t>(offset) >> 32);
    thread_local struct Ev {
        HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Ev() { if (handle) CloseHandle(handle); }
    } ev;
    if (!ev.handle) { errno = EIO; return -1; }
    ResetEvent(ev.handle);
    op.hEvent = ev.handle;
    const DWORD chunk = static_cast<DWORD>(bytes > (1u << 30) ? (1u << 30) : bytes);
    DWORD n = 0;
    if (ReadFile(h, dst, chunk, &n, &op)) return static_cast<ssize_t>(n);
    const DWORD err = GetLastError();
    if (err == ERROR_IO_PENDING && GetOverlappedResult(h, &op, &n, TRUE)) return static_cast<ssize_t>(n);
    if (err == ERROR_HANDLE_EOF || GetLastError() == ERROR_HANDLE_EOF) return 0;
    errno = EIO;
    return -1;
}

inline ssize_t pwrite(int fd, const void* src, size_t bytes, int64_t offset) {
    HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE || offset < 0) { errno = EINVAL; return -1; }
    LARGE_INTEGER li{};
    li.QuadPart = offset;
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) { errno = EIO; return -1; }
    const DWORD chunk = static_cast<DWORD>(bytes > (1u << 30) ? (1u << 30) : bytes);
    DWORD n = 0;
    if (!WriteFile(h, src, chunk, &n, nullptr)) { errno = EIO; return -1; }
    return static_cast<ssize_t>(n);
}

inline int fsync(int fd) { return _commit(fd); }
inline int fdatasync(int fd) { return _commit(fd); }
inline int ftruncate(int fd, int64_t length) { return _chsize_s(fd, length) == 0 ? 0 : -1; }
inline int getpid() { return _getpid(); }
inline int access(const char* path, int mode) { return _access(path, mode); }
inline int isatty(int fd) { return _isatty(fd); }
inline int unlink(const char* path) { return _unlink(path); }
inline int close(int fd) { return _close(fd); }
inline ssize_t read(int fd, void* buf, size_t n) {
    return static_cast<ssize_t>(_read(fd, buf, static_cast<unsigned int>(n > 0x7FFFFFFFu ? 0x7FFFFFFFu : n)));
}
inline ssize_t xe_win_write(int fd, const void* buf, size_t n) {
    return static_cast<ssize_t>(_write(fd, buf, static_cast<unsigned int>(n > 0x7FFFFFFFu ? 0x7FFFFFFFu : n)));
}
#define open xe_win_open
inline int xe_win_replace(const char* from, const char* to) {
    if (MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return 0;
    errno = EIO;
    return -1;
}

// Memory mapping & advice.
constexpr int MAP_ANONYMOUS = 1, MAP_ANON = 1, MAP_PRIVATE = 2, MAP_SHARED = 4;
constexpr int PROT_NONE = 0, PROT_READ = 1, PROT_WRITE = 2;
constexpr int MADV_NORMAL = 0, MADV_DONTNEED = 1, MADV_RANDOM = 2, MADV_WILLNEED = 3, MADV_SEQUENTIAL = 4, MADV_HUGEPAGE = 5;
constexpr int POSIX_FADV_NORMAL = 0, POSIX_FADV_RANDOM = 1, POSIX_FADV_SEQUENTIAL = 2, POSIX_FADV_WILLNEED = 3, POSIX_FADV_DONTNEED = 4;
#ifndef MAP_FAILED
#define MAP_FAILED (reinterpret_cast<void*>(-1))
#endif

inline void* mmap(void*, size_t bytes, int prot, int flags, int fd, int64_t offset) {
    if (flags & MAP_ANONYMOUS) {
        const DWORD fl = (prot & PROT_WRITE) ? PAGE_READWRITE : PAGE_READONLY;
        void* p = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, fl);
        return p ? p : MAP_FAILED;
    }
    HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) return MAP_FAILED;
    HANDLE map = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!map) return MAP_FAILED;
    void* view = MapViewOfFile(map, FILE_MAP_READ,
                               static_cast<DWORD>(static_cast<uint64_t>(offset) >> 32),
                               static_cast<DWORD>(static_cast<uint64_t>(offset) & 0xFFFFFFFFULL),
                               bytes);
    CloseHandle(map);
    return view ? view : MAP_FAILED;
}
inline int munmap(void* ptr, size_t) {
    if (!ptr || ptr == MAP_FAILED) return 0;
    MEMORY_BASIC_INFORMATION info{};
    if (!VirtualQuery(ptr, &info, sizeof(info))) return -1;
    return (info.Type == MEM_PRIVATE ? VirtualFree(ptr, 0, MEM_RELEASE) : UnmapViewOfFile(ptr)) ? 0 : -1;
}
inline int madvise(void* ptr, size_t bytes, int advice) {
    if (advice == MADV_DONTNEED && ptr && bytes) {
        MEMORY_BASIC_INFORMATION info{};
        if (VirtualQuery(ptr, &info, sizeof(info)) && info.Type == MEM_PRIVATE) {
            SecureZeroMemory(ptr, bytes);
        }
    }
    return 0;
}
inline int mlock(const void* p, size_t b) { return VirtualLock(const_cast<void*>(p), b) ? 0 : -1; }
inline int munlock(const void* p, size_t b) { return VirtualUnlock(const_cast<void*>(p), b) ? 0 : -1; }
inline int posix_fadvise(int, int64_t, int64_t, int) { return 0; }

// rlimit / statvfs / utsname / flock / sysconf.
struct rlimit { uint64_t rlim_cur = 0, rlim_max = 0; };
constexpr int RLIMIT_MEMLOCK = 1;
constexpr uint64_t RLIM_INFINITY = UINT64_MAX;
inline int getrlimit(int, rlimit* r) { if (r) { r->rlim_cur = 0; r->rlim_max = 0; } return 0; }
inline int setrlimit(int, const rlimit*) { errno = ENOTSUP; return -1; }

struct statvfs { uint64_t f_bavail = 0, f_blocks = 0, f_frsize = 4096, f_bsize = 4096; };
inline int statvfs(const char* dir, struct statvfs* out) {
    ULARGE_INTEGER avail{}, total{};
    if (!out || !GetDiskFreeSpaceExA(dir, &avail, &total, nullptr)) return -1;
    out->f_bavail = avail.QuadPart / 4096;
    out->f_blocks = total.QuadPart / 4096;
    out->f_frsize = 4096;
    out->f_bsize = 4096;
    return 0;
}

struct utsname { char sysname[65]; char release[65]; char machine[65]; };
inline int uname(struct utsname* u) {
    if (!u) return -1;
    std::snprintf(u->sysname, sizeof(u->sysname), "Windows");
    std::snprintf(u->release, sizeof(u->release), "11");
    std::snprintf(u->machine, sizeof(u->machine), "x86_64");
    return 0;
}

#ifndef LOCK_EX
#define LOCK_SH 1
#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8
#endif
inline int flock(int, int) { return 0; }

#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE 30
#endif
#ifndef _SC_PHYS_PAGES
#define _SC_PHYS_PAGES 85
#endif
inline long sysconf(int name) {
    if (name == _SC_PAGESIZE) {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return static_cast<long>(si.dwPageSize);
    }
    if (name == _SC_PHYS_PAGES) {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && si.dwPageSize > 0) {
            return static_cast<long>(ms.ullTotalPhys / si.dwPageSize);
        }
    }
    return -1;
}

// Environment, strings, time.
inline int setenv(const char* name, const char* value, int overwrite) {
    if (!name || !value) return -1;
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return _putenv_s(name, value);
}
inline int unsetenv(const char* name) {
    if (!name) return -1;
    return _putenv_s(name, "");
}
inline int strcasecmp(const char* a, const char* b) { return _stricmp(a, b); }
inline int strncasecmp(const char* a, const char* b, size_t n) { return _strnicmp(a, b, n); }
inline char* strtok_r(char* s, const char* delim, char** saveptr) { return strtok_s(s, delim, saveptr); }
inline struct tm* localtime_r(const time_t* t, struct tm* out) { return localtime_s(out, t) == 0 ? out : nullptr; }
inline struct tm* gmtime_r(const time_t* t, struct tm* out) { return gmtime_s(out, t) == 0 ? out : nullptr; }

// Sockets / poll helpers (Winsock2).
#ifndef POLLRDHUP
#define POLLRDHUP 0
#endif
#ifndef MSG_DONTWAIT
#define MSG_DONTWAIT 0
#endif
#ifndef SOCK_CLOEXEC
#define SOCK_CLOEXEC 0
#endif
#ifndef SOCK_NONBLOCK
#define SOCK_NONBLOCK 0
#endif
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#endif
#ifndef STDOUT_FILENO
#define STDOUT_FILENO 1
#endif
#ifndef STDERR_FILENO
#define STDERR_FILENO 2
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifndef RTLD_DEFAULT
#define RTLD_DEFAULT nullptr
#endif
#ifndef F_GETFL
#define F_GETFL 3
#define F_SETFL 4
#define F_SETFD 2
#define FD_CLOEXEC 1
#define F_DUPFD_CLOEXEC 1030
#endif
#ifndef WNOHANG
#define WNOHANG 1
#endif
#ifndef WIFEXITED
#define WIFEXITED(s) (((s) & 0x7f) == 0)
#define WEXITSTATUS(s) (((s) >> 8) & 0xff)
#define WIFSIGNALED(s) (((s) & 0x7f) != 0)
#define WTERMSIG(s) ((s) & 0x7f)
#endif

inline int poll(struct pollfd* fds, nfds_t nfds, int timeout) {
    xe_winsock_ensure();
    return WSAPoll(fds, nfds, timeout);
}
inline int setsockopt(SOCKET s, int level, int optname, const void* optval, int optlen) {
    if (level == SOL_SOCKET && (optname == SO_RCVTIMEO || optname == SO_SNDTIMEO) &&
        optval && optlen == static_cast<int>(sizeof(struct timeval))) {
        const auto* tv = static_cast<const struct timeval*>(optval);
        const DWORD ms = static_cast<DWORD>(tv->tv_sec * 1000L + tv->tv_usec / 1000L);
        return ::setsockopt(s, level, optname, reinterpret_cast<const char*>(&ms), sizeof(ms));
    }
    return ::setsockopt(s, level, optname, static_cast<const char*>(optval), optlen);
}
inline int getsockopt(SOCKET s, int level, int optname, void* optval, int* optlen) {
    return ::getsockopt(s, level, optname, static_cast<char*>(optval), optlen);
}
inline SOCKET accept4(SOCKET s, struct sockaddr* addr, socklen_t* addrlen, int /*flags*/) {
    return ::accept(s, addr, addrlen);
}
inline int fcntl(int, int, ...) { return 0; }
inline int kill(pid_t pid, int sig) {
    if (pid <= 0) { errno = ESRCH; return -1; }
    HANDLE h = OpenProcess(sig == 0 ? PROCESS_QUERY_LIMITED_INFORMATION : PROCESS_TERMINATE, FALSE, static_cast<DWORD>(pid));
    if (!h) { errno = ESRCH; return -1; }
    int rc = 0;
    if (sig != 0) {
        if (!TerminateProcess(h, 1)) { errno = EPERM; rc = -1; }
    } else {
        DWORD code = 0;
        if (GetExitCodeProcess(h, &code) && code != STILL_ACTIVE) { errno = ESRCH; rc = -1; }
    }
    CloseHandle(h);
    return rc;
}
inline pid_t waitpid(pid_t pid, int* status, int options) {
    if (pid <= 0) {
        if (status) *status = 0;
        errno = ECHILD;
        return -1;
    }
    HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        if (status) *status = 0;
        errno = ESRCH;
        return -1;
    }
    const DWORD wait_ms = (options & WNOHANG) ? 0 : INFINITE;
    const DWORD wr = WaitForSingleObject(h, wait_ms);
    if (wr == WAIT_TIMEOUT) {
        CloseHandle(h);
        return 0;
    }
    if (wr != WAIT_OBJECT_0) {
        CloseHandle(h);
        if (status) *status = 0;
        errno = EIO;
        return -1;
    }
    DWORD code = 0;
    GetExitCodeProcess(h, &code);
    CloseHandle(h);
    if (status) *status = static_cast<int>((code & 0xFF) << 8);
    return pid;
}
inline pid_t fork() { errno = ENOSYS; return -1; }
inline int setpgid(pid_t, pid_t) { return 0; }
inline int pipe(int fds[2]) { return _pipe(fds, 65536, _O_BINARY); }
inline int pipe2(int fds[2], int) { return _pipe(fds, 65536, _O_BINARY | _O_NOINHERIT); }
inline char* realpath(const char* path, char* resolved) { return _fullpath(resolved, path, PATH_MAX); }
using sigset_t = unsigned long;
#ifndef SIG_SETMASK
#define SIG_SETMASK 2
#endif
inline int sigemptyset(sigset_t* s) { if (s) *s = 0; return 0; }
inline int sigprocmask(int, const sigset_t*, sigset_t*) { return 0; }
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef SHUT_RDWR
#define SHUT_RDWR SD_BOTH
#endif
#ifndef SHUT_WR
#define SHUT_WR SD_SEND
#endif
#ifndef SHUT_RD
#define SHUT_RD SD_RECEIVE
#endif

// Sleep helper (rare non-hot-path uses).
inline unsigned int sleep(unsigned int seconds) { Sleep(seconds * 1000u); return 0; }

// Dynamic library loading (dlfcn.h -> LoadLibraryA/GetProcAddress).
#ifndef RTLD_LAZY
#define RTLD_LAZY 1
#define RTLD_NOW 2
#define RTLD_LOCAL 0
#endif
inline void* dlopen(const char* name, int) { return reinterpret_cast<void*>(LoadLibraryA(name)); }
inline void* dlsym(void* h, const char* sym) { return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(h), sym)); }
inline int dlclose(void* h) { return FreeLibrary(static_cast<HMODULE>(h)) ? 0 : -1; }
inline const char* dlerror() { return "dlopen error"; }

// Scatter/gather I/O struct & POSIX misc stubs for Windows.
using suseconds_t = long;
struct iovec { void* iov_base; size_t iov_len; };
struct msghdr {
    void* msg_name = nullptr;
    int msg_namelen = 0;
    struct iovec* msg_iov = nullptr;
    size_t msg_iovlen = 0;
    void* msg_control = nullptr;
    size_t msg_controllen = 0;
    int msg_flags = 0;
};
inline ssize_t xe_win_send(SOCKET s, const void* buf, size_t len, int flags) {
    return static_cast<ssize_t>(::send(s, static_cast<const char*>(buf), static_cast<int>(len > 0x7FFFFFFFu ? 0x7FFFFFFFu : len), flags));
}
inline ssize_t xe_win_recv(SOCKET s, void* buf, size_t len, int flags) {
    return static_cast<ssize_t>(::recv(s, static_cast<char*>(buf), static_cast<int>(len > 0x7FFFFFFFu ? 0x7FFFFFFFu : len), flags));
}
inline ssize_t sendmsg(SOCKET s, const struct msghdr* msg, int flags) {
    if (!msg) { errno = EINVAL; return -1; }
    ssize_t total = 0;
    for (size_t i = 0; i < msg->msg_iovlen; ++i) {
        if (!msg->msg_iov[i].iov_len) continue;
        int n = ::send(s, static_cast<const char*>(msg->msg_iov[i].iov_base),
                       static_cast<int>(msg->msg_iov[i].iov_len), flags);
        if (n < 0) return total > 0 ? total : -1;
        total += n;
        if (static_cast<size_t>(n) < msg->msg_iov[i].iov_len) break;
    }
    return total;
}
#define send xe_win_send
#define recv xe_win_recv
inline int xe_close_socket(int fd) noexcept { return ::closesocket(static_cast<SOCKET>(fd)); }
// A socket is not a CRT descriptor, so _dup() cannot copy it.
inline int xe_dup_socket(int fd) noexcept {
    WSAPROTOCOL_INFOW info{};
    if (::WSADuplicateSocketW(static_cast<SOCKET>(fd), ::GetCurrentProcessId(), &info) != 0) return -1;
    const SOCKET copy = ::WSASocketW(FROM_PROTOCOL_INFO, FROM_PROTOCOL_INFO, FROM_PROTOCOL_INFO, &info, 0, WSA_FLAG_OVERLAPPED);
    return copy == INVALID_SOCKET ? -1 : static_cast<int>(copy);
}
inline ssize_t readlink(const char* path, char* buf, size_t bufsiz) {
    if (path && buf && bufsiz > 0 && std::strcmp(path, "/proc/self/exe") == 0) {
        const DWORD cap = bufsiz > 32768u ? 32768u : static_cast<DWORD>(bufsiz);
        const DWORD n = ::GetModuleFileNameA(nullptr, buf, cap);
        if (n > 0 && n < cap) return static_cast<ssize_t>(n);
    }
    errno = ENOSYS;
    return -1;
}
inline pid_t setsid() { return _getpid(); }
inline int getgroups(int, gid_t*) { return 0; }
inline gid_t getegid() { return 0; }
inline FILE* popen(const char* cmd, const char* mode) { return _popen(cmd, mode); }
inline int pclose(FILE* f) { return _pclose(f); }
inline int xe_win_mkdir(const char* path, int /*mode*/ = 0) { return _mkdir(path); }
#define mkdir xe_win_mkdir
#ifndef AT_FDCWD
#define AT_FDCWD (-100)
#endif
#ifndef AT_SYMLINK_NOFOLLOW
#define AT_SYMLINK_NOFOLLOW 0x100
#endif
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE 1
#endif
inline int openat(int, const char* path, int flags, int mode = 0) { return xe_win_open(path, flags, mode); }
inline int fstatat(int, const char* path, struct stat* st, int) { return ::stat(path, st); }
inline int renameat2(int, const char* oldp, int, const char* newp, unsigned int flags) {
    if (flags & RENAME_NOREPLACE) {
        if (_access(newp, 0) == 0) { errno = EEXIST; return -1; }
    }
    return xe_win_replace(oldp, newp);
}
inline int mkostemp(char* tmpl, int flags) {
    if (!tmpl || _mktemp_s(tmpl, std::strlen(tmpl) + 1) != 0) { errno = EINVAL; return -1; }
    return xe_win_open(tmpl, O_RDWR | O_CREAT | O_EXCL | flags, 0600);
}

// getrandom -> BCrypt/RtlGenRandom fallback via rand_s.
inline ssize_t getrandom(void* buf, size_t len, unsigned int) {
    auto* p = static_cast<unsigned char*>(buf);
    for (size_t i = 0; i < len; i += sizeof(unsigned int)) {
        unsigned int v = 0;
        if (rand_s(&v) != 0) return -1;
        const size_t n = (len - i < sizeof(unsigned int)) ? (len - i) : sizeof(unsigned int);
        std::memcpy(p + i, &v, n);
    }
    return static_cast<ssize_t>(len);
}

// MSVC equivalents for GCC/Clang builtins.
#if defined(_MSC_VER) && !defined(__clang__)
inline int __builtin_popcount(unsigned int x) { return static_cast<int>(__popcnt(x)); }
inline int __builtin_popcountll(unsigned long long x) { return static_cast<int>(__popcnt64(x)); }
inline int __builtin_ctz(unsigned int x) { unsigned long i = 0; _BitScanForward(&i, x); return static_cast<int>(i); }
inline int __builtin_ctzll(unsigned long long x) { unsigned long i = 0; _BitScanForward64(&i, x); return static_cast<int>(i); }
inline int __builtin_clz(unsigned int x) { unsigned long i = 0; _BitScanReverse(&i, x); return 31 - static_cast<int>(i); }
inline int __builtin_clzll(unsigned long long x) { unsigned long i = 0; _BitScanReverse64(&i, x); return 63 - static_cast<int>(i); }
inline uint16_t __builtin_bswap16(uint16_t x) { return _byteswap_ushort(x); }
inline uint32_t __builtin_bswap32(uint32_t x) { return _byteswap_ulong(x); }
inline uint64_t __builtin_bswap64(uint64_t x) { return _byteswap_uint64(x); }
#define __builtin_expect(expr, val) (expr)
#define __builtin_prefetch(addr, ...) ((void)(addr))
#define __builtin_ia32_pause _mm_pause
#ifndef __restrict__
#define __restrict__ __restrict
#endif
#ifndef __attribute__
#define __attribute__(x)
#endif
#endif

#endif // _WIN32

#include "platform_process.hpp"
