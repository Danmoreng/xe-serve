// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_token.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <linux/openat2.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace xe2::m5 {

// Descriptor-confined repository access. Client-controlled paths are opened exactly once
// beneath a pinned root directory fd with Linux openat2(RESOLVE_BENEATH|RESOLVE_NO_SYMLINKS)
// when available. The fallback opens every path component with openat()+O_NOFOLLOW; because
// each already-open directory fd pins its inode, later rename/symlink swaps cannot redirect it.
// Bytes and metadata are validated with fstat() on that same open file descriptor, never by
// re-statting the attacker-controlled pathname.

enum class RepoRejectReason : uint8_t {
    None = 0,
    EmptyPath,
    NullByte,
    DotDotTraversal,
    CanonicalizationFailed,
    OutsideRoot,
    ForbiddenComponent,
    SecretFile,
    NotRegularFile,
    FileTooLarge,
    ReadError,
    StaleDuringRead,
    BinaryOrNonUtf8,
};

inline const char* repo_reject_reason_name(RepoRejectReason r) noexcept {
    switch (r) {
        case RepoRejectReason::None: return "none";
        case RepoRejectReason::EmptyPath: return "empty_path";
        case RepoRejectReason::NullByte: return "nul_byte";
        case RepoRejectReason::DotDotTraversal: return "dotdot_traversal";
        case RepoRejectReason::CanonicalizationFailed: return "canonicalization_failed";
        case RepoRejectReason::OutsideRoot: return "outside_root";
        case RepoRejectReason::ForbiddenComponent: return "forbidden_component";
        case RepoRejectReason::SecretFile: return "secret_file";
        case RepoRejectReason::NotRegularFile: return "not_regular_file";
        case RepoRejectReason::FileTooLarge: return "file_too_large";
        case RepoRejectReason::ReadError: return "read_error";
        case RepoRejectReason::StaleDuringRead: return "stale_during_read";
        case RepoRejectReason::BinaryOrNonUtf8: return "binary_or_non_utf8";
    }
    return "unknown";
}

struct RepoFileMetadata {
    uint64_t size = 0;
    int64_t mtime_ns = 0;
    uint64_t inode = 0;
    uint64_t device = 0;
    bool operator==(const RepoFileMetadata&) const = default;
};

struct SecurePathResolution {
    bool ok = false;
    RepoRejectReason reason = RepoRejectReason::None;
    std::string detail;
    std::string canonical_path;
    std::string relative_path;
    RepoFileMetadata meta;
};

struct SecureFileRead {
    bool ok = false;
    RepoRejectReason reason = RepoRejectReason::None;
    std::string detail;
    std::string canonical_path;
    std::string relative_path;
    RepoFileMetadata meta;
    std::string bytes;
};

inline std::string lower_ascii(std::string_view in) {
    std::string out(in);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline bool forbidden_repo_component_or_secret(const std::filesystem::path& rel_or_name,
                                               bool filename_only_secret) noexcept {
    for (const auto& part : rel_or_name) {
        if (part == ".git") return true;
    }
    const std::string fn = lower_ascii(rel_or_name.filename().string());
    if (fn == ".env" || fn.rfind(".env.", 0) == 0) return true;
    if (fn.size() >= 4 && fn.compare(fn.size() - 4, 4, ".pem") == 0) return true;
    if (fn.size() >= 4 && fn.compare(fn.size() - 4, 4, ".key") == 0) return true;
    if (fn.rfind("id_rsa", 0) == 0) return true;
    (void)filename_only_secret;
    return false;
}

inline bool valid_utf8_text_file(std::string_view bytes) noexcept {
    uint8_t rem = 0, lead = 0;
    for (unsigned char b : bytes) {
        if (b == 0) return false;
        if (!utf8_step(b, rem, lead)) return false;
    }
    return rem == 0;
}

namespace detail {

inline bool close_fd(int& fd) noexcept {
    if (fd < 0) return true;
    const int old = fd;
    fd = -1;
    return ::close(old) == 0;
}

struct FdGuard {
    int fd = -1;
    FdGuard() = default;
    explicit FdGuard(int f) : fd(f) {}
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
    FdGuard(FdGuard&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
    FdGuard& operator=(FdGuard&& other) noexcept {
        if (this != &other) {
            close_fd(fd);
            fd = std::exchange(other.fd, -1);
        }
        return *this;
    }
    ~FdGuard() { close_fd(fd); }
    int release() noexcept { return std::exchange(fd, -1); }
};

inline std::string join_rel_components(const std::vector<std::string>& components) {
    std::string out;
    for (const auto& c : components) {
        if (!out.empty()) out.push_back('/');
        out += c;
    }
    return out;
}

} // namespace detail

class RepoGroundingRoot {
public:
    // Test-only deterministic selector for the component-wise fallback. It does not
    // weaken security: both paths enforce beneath-root/no-symlink traversal on pinned fds.
    static void set_force_openat_fallback_for_test(bool enabled) noexcept {
        force_openat_fallback_for_test_.store(enabled, std::memory_order_relaxed);
    }

    explicit RepoGroundingRoot(const std::filesystem::path& root) {
        if (root.empty()) throw std::runtime_error("repo grounding root is empty");
#if defined(_WIN32)
        std::error_code ec;
        root_ = std::filesystem::canonical(root, ec);
        if (ec || !std::filesystem::is_directory(root_, ec)) {
            throw std::runtime_error("repo grounding root cannot be opened: " + ec.message());
        }
        root_fd_ = -1;
#else
        const int fd = ::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error("repo grounding root cannot be opened: " + std::string(std::strerror(errno)));
        }
        root_fd_ = fd;
        struct stat st {};
        if (::fstat(root_fd_, &st) != 0 || !S_ISDIR(st.st_mode)) {
            detail::close_fd(root_fd_);
            throw std::runtime_error("repo grounding root is not a directory");
        }
        char linkbuf[64];
        std::snprintf(linkbuf, sizeof(linkbuf), "/proc/self/fd/%d", root_fd_);
        std::vector<char> target(256);
        for (;;) {
            const ssize_t n = ::readlink(linkbuf, target.data(), target.size() - 1);
            if (n < 0) {
                detail::close_fd(root_fd_);
                throw std::runtime_error("repo grounding root fd canonicalization failed");
            }
            if (static_cast<size_t>(n) < target.size() - 1) {
                target[static_cast<size_t>(n)] = '\0';
                root_ = std::filesystem::path(std::string(target.data(), static_cast<size_t>(n)));
                break;
            }
            target.resize(target.size() * 2);
        }
        if (!root_.is_absolute()) {
            detail::close_fd(root_fd_);
            throw std::runtime_error("repo grounding root is not absolute");
        }
#endif
    }

    RepoGroundingRoot(const RepoGroundingRoot& other) : root_(other.root_) {
        root_fd_ = ::fcntl(other.root_fd_, F_DUPFD_CLOEXEC, 0);
        if (root_fd_ < 0) throw std::runtime_error("repo grounding root fd duplication failed");
    }
    RepoGroundingRoot& operator=(const RepoGroundingRoot& other) {
        if (this == &other) return *this;
        const int copy = ::fcntl(other.root_fd_, F_DUPFD_CLOEXEC, 0);
        if (copy < 0) throw std::runtime_error("repo grounding root fd duplication failed");
        detail::close_fd(root_fd_);
        root_fd_ = copy;
        root_ = other.root_;
        return *this;
    }
    RepoGroundingRoot(RepoGroundingRoot&& other) noexcept
        : root_(std::move(other.root_)), root_fd_(std::exchange(other.root_fd_, -1)) {}
    RepoGroundingRoot& operator=(RepoGroundingRoot&& other) noexcept {
        if (this != &other) {
            detail::close_fd(root_fd_);
            root_ = std::move(other.root_);
            root_fd_ = std::exchange(other.root_fd_, -1);
        }
        return *this;
    }
    ~RepoGroundingRoot() { detail::close_fd(root_fd_); }

    const std::filesystem::path& root() const noexcept { return root_; }

    static RepoFileMetadata metadata_from_stat(const struct stat& st) noexcept {
        RepoFileMetadata m;
        m.size = static_cast<uint64_t>(st.st_size);
#if defined(__linux__)
        m.mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000ll + st.st_mtim.tv_nsec;
#else
        m.mtime_ns = static_cast<int64_t>(st.st_mtime) * 1000000000ll;
#endif
        m.inode = static_cast<uint64_t>(st.st_ino);
        m.device = static_cast<uint64_t>(st.st_dev);
        return m;
    }

    SecurePathResolution resolve_file(std::string_view user_path) const noexcept {
        SecurePathResolution out;
        auto reject = [&](RepoRejectReason r, std::string detail) {
            out.ok = false;
            out.reason = r;
            out.detail = std::move(detail);
            return out;
        };
        try {
            std::vector<std::string> components;
            std::string rel;
            if (!normalize_user_path(user_path, components, rel, out.reason, out.detail)) return out;
            detail::FdGuard fd(open_secure_file(rel));
            if (fd.fd < 0) {
                return reject(errno == ELOOP ? RepoRejectReason::OutsideRoot : RepoRejectReason::NotRegularFile,
                              "secure beneath/no-symlink open failed: " + std::string(std::strerror(errno)));
            }
            struct stat st {};
            if (::fstat(fd.fd, &st) != 0) return reject(RepoRejectReason::ReadError, "fstat on open fd failed");
            if (!S_ISREG(st.st_mode)) return reject(RepoRejectReason::NotRegularFile, "not a regular file");
            out.ok = true;
            out.reason = RepoRejectReason::None;
            out.canonical_path = canonical_for_relative(rel);
            out.relative_path = rel;
            out.meta = metadata_from_stat(st);
            return out;
        } catch (const std::exception& e) {
            return reject(RepoRejectReason::CanonicalizationFailed, e.what());
        }
    }

    SecureFileRead read_file(std::string_view user_path, uint64_t max_file_bytes) const noexcept {
        SecureFileRead out;
        auto reject = [&](RepoRejectReason r, std::string detail) {
            out.ok = false;
            out.reason = r;
            out.detail = std::move(detail);
            out.bytes.clear();
            return out;
        };
        try {
            std::vector<std::string> components;
            std::string rel;
            if (!normalize_user_path(user_path, components, rel, out.reason, out.detail)) return out;
            out.canonical_path = canonical_for_relative(rel);
            out.relative_path = rel;
            detail::FdGuard fd(open_secure_file(rel));
            if (fd.fd < 0) {
                return reject(errno == ELOOP ? RepoRejectReason::OutsideRoot : RepoRejectReason::NotRegularFile,
                              "secure beneath/no-symlink open failed: " + std::string(std::strerror(errno)));
            }
            struct stat before {};
            if (::fstat(fd.fd, &before) != 0) return reject(RepoRejectReason::ReadError, "fstat on open fd failed");
            if (!S_ISREG(before.st_mode)) return reject(RepoRejectReason::NotRegularFile, "not a regular file");
            const RepoFileMetadata meta = metadata_from_stat(before);
            out.meta = meta;
            if (meta.size > max_file_bytes) {
                return reject(RepoRejectReason::FileTooLarge, "file exceeds maximum indexable size");
            }
            out.bytes.reserve(static_cast<size_t>(meta.size));
            char buf[16384];
            for (;;) {
                const ssize_t n = ::read(fd.fd, buf, sizeof(buf));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return reject(RepoRejectReason::ReadError, "read failed: " + std::string(std::strerror(errno)));
                }
                if (n == 0) break;
                if (out.bytes.size() + static_cast<size_t>(n) > max_file_bytes) {
                    return reject(RepoRejectReason::FileTooLarge, "file grew beyond maximum indexable size");
                }
                out.bytes.append(buf, static_cast<size_t>(n));
            }
            struct stat after {};
            if (::fstat(fd.fd, &after) != 0) {
                return reject(RepoRejectReason::StaleDuringRead, "fstat-after-read failed on open fd");
            }
            if (metadata_from_stat(after) != meta || out.bytes.size() != meta.size) {
                return reject(RepoRejectReason::StaleDuringRead, "file changed during fd-bound read");
            }
            if (!valid_utf8_text_file(out.bytes)) {
                return reject(RepoRejectReason::BinaryOrNonUtf8, "binary or invalid UTF-8 payload");
            }
            out.ok = true;
            out.reason = RepoRejectReason::None;
            return out;
        } catch (const std::exception& e) {
            return reject(RepoRejectReason::CanonicalizationFailed, e.what());
        }
    }

private:
    std::filesystem::path root_;
    int root_fd_ = -1;
    static inline std::atomic<bool> force_openat_fallback_for_test_{false};

    std::string canonical_for_relative(const std::string& rel) const {
        const std::string r = root_.generic_string();
        if (r == "/") return r + rel;
        return r + "/" + rel;
    }

    bool normalize_user_path(std::string_view user_path, std::vector<std::string>& components, std::string& rel,
                             RepoRejectReason& reason, std::string& detail) const {
        const auto reject = [&](RepoRejectReason r, std::string d) {
            reason = r;
            detail = std::move(d);
            return false;
        };
        reason = RepoRejectReason::None;
        detail.clear();
        components.clear();
        rel.clear();
        if (user_path.empty()) return reject(RepoRejectReason::EmptyPath, "empty path");
        if (user_path.find('\0') != std::string_view::npos) return reject(RepoRejectReason::NullByte, "NUL byte in path");
        std::string input(user_path);
        if (!input.empty() && input.front() == '/') {
            const std::string rs = root_.generic_string();
            const bool root_slash = rs == "/";
            const bool beneath = root_slash ? true : input == rs || input.rfind(rs + "/", 0) == 0;
            if (!beneath) return reject(RepoRejectReason::OutsideRoot, "absolute path is outside grounding root");
            input = input.substr(root_slash ? 1 : rs.size());
            while (!input.empty() && input.front() == '/') input.erase(input.begin());
        }
        size_t pos = 0;
        while (pos <= input.size()) {
            const size_t slash = input.find('/', pos);
            const size_t end = slash == std::string::npos ? input.size() : slash;
            const std::string part = input.substr(pos, end - pos);
            if (!part.empty() && part != ".") {
                if (part == "..") return reject(RepoRejectReason::DotDotTraversal, "dot-dot traversal component");
                if (part == ".git") return reject(RepoRejectReason::ForbiddenComponent, ".git component");
                components.push_back(part);
            }
            if (slash == std::string::npos) break;
            pos = slash + 1;
        }
        if (components.empty()) return reject(RepoRejectReason::NotRegularFile, "root is not a regular file");
        rel = detail::join_rel_components(components);
        const std::filesystem::path relpath(rel);
        if (forbidden_repo_component_or_secret(relpath, false)) {
            const std::string fn = lower_ascii(relpath.filename().string());
            const bool secret = fn == ".env" || fn.rfind(".env.", 0) == 0 ||
                                (fn.size() >= 4 && (fn.compare(fn.size() - 4, 4, ".pem") == 0 ||
                                                    fn.compare(fn.size() - 4, 4, ".key") == 0)) ||
                                fn.rfind("id_rsa", 0) == 0;
            return reject(secret ? RepoRejectReason::SecretFile : RepoRejectReason::ForbiddenComponent,
                          secret ? "secret/key filename denied" : "forbidden repository component");
        }
        return true;
    }

    int open_secure_file(const std::string& rel) const noexcept {
#ifdef SYS_openat2
        if (!force_openat_fallback_for_test_.load(std::memory_order_relaxed)) {
        struct open_how how {};
        how.flags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW;
        how.resolve = RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS;
        const int direct = static_cast<int>(::syscall(SYS_openat2, root_fd_, rel.c_str(), &how, sizeof(how)));
        if (direct >= 0) return direct;
        const int direct_errno = errno;
        if (direct_errno != ENOSYS && direct_errno != EINVAL && direct_errno != EPERM) {
            errno = direct_errno;
            return -1;
        }
        }
#endif
        detail::FdGuard dir(::fcntl(root_fd_, F_DUPFD_CLOEXEC, 0));
        if (dir.fd < 0) return -1;
        size_t pos = 0;
        std::vector<std::string> parts;
        while (pos <= rel.size()) {
            const size_t slash = rel.find('/', pos);
            parts.push_back(rel.substr(pos, slash == std::string::npos ? std::string::npos : slash - pos));
            if (slash == std::string::npos) break;
            pos = slash + 1;
        }
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            const int next = ::openat(dir.fd, parts[i].c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
            if (next < 0) return -1;
            dir = detail::FdGuard(next);
        }
        return ::openat(dir.fd, parts.back().c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    }
};

} // namespace xe2::m5
