// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Single owner for persistent host caches, runtime scratch directories, and POSIX shared memory.
//
// Large caches must live on disk. tmpfs, ramfs, /dev/shm, and /run keep pages allocated after the
// process exits and show up as `shared` in `free`. Scratch shared memory is unlinked as soon as
// every participant has mapped it, and stale objects whose creator pid is dead are reaped on start.

#include "env_num.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#if !defined(_WIN32)
#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

namespace xe2 {

inline bool xe_path_is_ram_backed(const std::string& path) {
#if defined(_WIN32)
    (void)path;
    return false;
#else
    if (path.empty()) return false;
    std::error_code ec;
    std::filesystem::path probe = path;
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        const auto parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
    }
    if (probe.empty()) probe = ".";
    struct statfs st {};
    if (::statfs(probe.c_str(), &st) != 0) return false;
    constexpr unsigned long kTmpfsMagic = 0x01021994UL;
    constexpr unsigned long kRamfsMagic = 0x858458f6UL;
    if (static_cast<unsigned long>(st.f_type) == kTmpfsMagic ||
        static_cast<unsigned long>(st.f_type) == kRamfsMagic) {
        return true;
    }
    const std::string canon = std::filesystem::weakly_canonical(probe, ec).string();
    const std::string& p = ec ? probe.string() : canon;
    return p == "/dev/shm" || p.rfind("/dev/shm/", 0) == 0 || p == "/run" || p.rfind("/run/", 0) == 0;
#endif
}

inline void xe_require_disk_dir(const std::string& dir, const char* what) {
    if (dir.empty()) throw std::runtime_error(std::string("Fail-closed: ") + what + " path is empty");
    if (xe_path_is_ram_backed(dir)) {
        throw std::runtime_error(std::string("Fail-closed: ") + what + " '" + dir +
                                 "' is on tmpfs/ramfs; large caches must live on disk");
    }
}

// Optional caches must not abort serve. Returns true when the caller should skip the cache.
inline bool xe_warn_disable_ram_cache(const std::string& path, const char* what) {
    if (path.empty() || !xe_path_is_ram_backed(path)) return false;
    std::fprintf(stderr,
                 "[cache] warning: %s '%s' is on tmpfs/ramfs; disabling this cache and continuing\n",
                 what, path.c_str());
    return true;
}

inline std::string xe_home_dir() {
    if (const char* home = env_str("HOME")) return home;
#if defined(_WIN32)
    if (const char* home = env_str("USERPROFILE")) return home;
#endif
    return {};
}

// Preferred persistent cache root. Empty when no disk location is available.
// Historical NemoChonk pack-cache directory, including when that path is tmpfs, so a later
// load can delete records left by older builds.
inline std::string xe_legacy_nc_pack_dir() {
    const std::string home = xe_home_dir();
    if (!home.empty()) return home + "/.cache/xe-serve/exl3-packed";
    return "exl3-packed";
}

inline std::string xe_user_cache_root() {
    const std::string xdg = env_string("XDG_CACHE_HOME");
    if (!xdg.empty() && std::filesystem::path(xdg).is_absolute() && !xe_path_is_ram_backed(xdg)) {
        return (std::filesystem::path(xdg) / "xe-serve").string();
    }
    const std::string home = xe_home_dir();
    if (!home.empty()) {
        const std::string cache = (std::filesystem::path(home) / ".cache").string();
        if (!xe_path_is_ram_backed(cache) && !xe_path_is_ram_backed(home)) {
            return (std::filesystem::path(cache) / "xe-serve").string();
        }
    }
    return {};
}

inline std::string xe_user_data_root() {
    const std::string xdg = env_string("XDG_DATA_HOME");
    if (!xdg.empty() && std::filesystem::path(xdg).is_absolute() && !xe_path_is_ram_backed(xdg)) {
        return (std::filesystem::path(xdg) / "xe-serve").string();
    }
    const std::string home = xe_home_dir();
    if (home.empty()) return {};
    return (std::filesystem::path(home) / ".local" / "share" / "xe-serve").string();
}

// Runtime pid/log directory. XDG_RUNTIME_DIR is tmpfs by design; only small pid files belong there.
inline std::string xe_runtime_dir() {
    const std::string xdg = env_string("XDG_RUNTIME_DIR");
    if (!xdg.empty()) return xdg;
#if defined(_WIN32)
    const std::string temp = env_string("TEMP");
    if (!temp.empty()) return temp;
    const std::string tmp = env_string("TMP");
    if (!tmp.empty()) return tmp;
    return ".";
#else
    const std::string tmpdir = env_string("TMPDIR");
    if (!tmpdir.empty()) return tmpdir;
    return "/tmp";
#endif
}

inline bool xe_ensure_disk_dir(const std::string& dir) {
    if (dir.empty() || xe_path_is_ram_backed(dir)) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return !ec && !xe_path_is_ram_backed(dir);
}

inline uint64_t xe_dir_bytes(const std::string& dir) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::exists(dir, ec)) return 0;
    uint64_t total = 0;
    for (const auto& ent : std::filesystem::recursive_directory_iterator(dir, ec)) {
        if (ec) break;
        if (ent.is_regular_file(ec)) total += static_cast<uint64_t>(ent.file_size(ec));
    }
    return total;
}

inline void xe_enforce_dir_cap(const std::string& root, uint64_t cap_bytes) {
    if (root.empty() || cap_bytes == 0) return;
    std::error_code ec;
    if (!std::filesystem::is_directory(root, ec)) return;
    struct File {
        std::filesystem::path path;
        uint64_t bytes = 0;
        std::filesystem::file_time_type mtime{};
    };
    std::vector<File> files;
    uint64_t total = 0;
    for (const auto& ent : std::filesystem::recursive_directory_iterator(root, ec)) {
        if (ec) break;
        if (!ent.is_regular_file(ec)) continue;
        File f;
        f.path = ent.path();
        f.bytes = static_cast<uint64_t>(ent.file_size(ec));
        f.mtime = ent.last_write_time(ec);
        total += f.bytes;
        files.push_back(std::move(f));
    }
    if (total <= cap_bytes) return;
    std::sort(files.begin(), files.end(), [](const File& a, const File& b) { return a.mtime < b.mtime; });
    for (const File& f : files) {
        if (total <= cap_bytes) break;
        if (std::filesystem::remove(f.path, ec)) total -= f.bytes;
    }
}

// Pick the first existing-or-creatable disk directory. Ram-backed candidates are skipped.
inline std::string xe_pick_disk_dir(const std::vector<std::string>& candidates) {
    for (const std::string& dir : candidates) {
        if (dir.empty() || xe_path_is_ram_backed(dir)) continue;
        if (xe_ensure_disk_dir(dir)) return dir;
    }
    return {};
}

#if defined(_WIN32)
inline int xe_scratch_fd(const std::string& dir, std::string& err) {
    (void)dir;
    err = "scratch files are POSIX-only";
    return -1;
}
#else
struct XeShmMapping {
    std::string name;
    uint8_t* ptr = nullptr;
    size_t len = 0;
    XeShmMapping() = default;
    XeShmMapping(const XeShmMapping&) = delete;
    XeShmMapping& operator=(const XeShmMapping&) = delete;
    ~XeShmMapping() { reset(); }
    void reset() {
        if (ptr && ptr != MAP_FAILED) ::munmap(ptr, len);
        ptr = nullptr;
        len = 0;
        name.clear();
    }
};

inline bool xe_shm_create_map(const std::string& name, size_t len, XeShmMapping& out, std::string& err) {
    const int fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        err = std::string("shm_open failed: ") + std::strerror(errno);
        return false;
    }
    const size_t alloc_len = std::max<size_t>(len, 1);
    if (::ftruncate(fd, (off_t)alloc_len) != 0) {
        err = std::string("shm ftruncate failed: ") + std::strerror(errno);
        ::close(fd);
        ::shm_unlink(name.c_str());
        return false;
    }
    void* p = ::mmap(nullptr, alloc_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        err = std::string("shm mmap failed: ") + std::strerror(errno);
        ::shm_unlink(name.c_str());
        return false;
    }
    out.reset();
    out.name = name;
    out.ptr = static_cast<uint8_t*>(p);
    out.len = alloc_len;
    return true;
}

inline bool xe_shm_open_map(const std::string& name, size_t len, XeShmMapping& out, std::string& err) {
    const int fd = ::shm_open(name.c_str(), O_RDWR, 0600);
    if (fd < 0) {
        err = std::string("shm_open(existing) failed: ") + std::strerror(errno);
        return false;
    }
    const size_t alloc_len = std::max<size_t>(len, 1);
    void* p = ::mmap(nullptr, alloc_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        err = std::string("shm mmap(existing) failed: ") + std::strerror(errno);
        return false;
    }
    out.reset();
    out.name = name;
    out.ptr = static_cast<uint8_t*>(p);
    out.len = alloc_len;
    return true;
}

inline void xe_shm_unlink(const std::string& name) {
    if (!name.empty()) ::shm_unlink(name.c_str());
}

// Names are "<prefix><pid>-...". Unlink objects whose creator pid is gone.
inline int xe_shm_reap_dead(const char* prefix) {
    if (prefix == nullptr || prefix[0] == '\0') return 0;
    DIR* dir = ::opendir("/dev/shm");
    if (!dir) return 0;
    int n = 0;
    const std::string want = prefix[0] == '/' ? std::string(prefix + 1) : std::string(prefix);
    while (dirent* ent = ::readdir(dir)) {
        const std::string fn = ent->d_name;
        if (fn.rfind(want, 0) != 0) continue;
        const std::string rest = fn.substr(want.size());
        char* end = nullptr;
        const long pid = std::strtol(rest.c_str(), &end, 10);
        if (end == rest.c_str() || pid <= 0) continue;
        if (::kill((pid_t)pid, 0) == 0 || errno == EPERM) continue;
        const std::string shm_name = std::string("/") + fn;
        if (::shm_unlink(shm_name.c_str()) == 0) ++n;
    }
    ::closedir(dir);
    return n;
}

// Scratch file: create, unlink the directory entry, return the open fd. The kernel frees it on close/exit.
inline int xe_scratch_fd(const std::string& dir, std::string& err) {
    std::string tmpl = (dir.empty() ? std::string(".") : dir) + "/xe-scratch-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = ::mkstemp(buf.data());
    if (fd < 0) {
        err = std::string("mkstemp failed: ") + std::strerror(errno);
        return -1;
    }
    ::unlink(buf.data());
    return fd;
}
#endif

}  // namespace xe2
