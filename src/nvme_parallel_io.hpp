// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Shared NVMe helpers: 4 KiB-aligned buffers, O_DIRECT with buffered fallback, parallel
// pread of large payloads, and a length-aware quota victim picker. Used by XEP3 and the
// host-snapshot blob store. CRC is computed while bytes are copied once into the destination.

#include "crc32c.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace xe2 {
namespace nvme_io {

inline constexpr size_t kAlign = 4096;
inline constexpr size_t kChunk = 4ULL << 20;
inline constexpr uint64_t kParallelMinBytes = 8ULL << 20;
inline constexpr int kMaxIoThreads = 4;

inline uint64_t align_up(uint64_t n) {
    return (n + (kAlign - 1)) & ~static_cast<uint64_t>(kAlign - 1);
}

struct AlignedBuf {
    static constexpr size_t kMmapThreshold = 256ULL << 10;
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    bool mapped = false;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) { alloc(n); }
    ~AlignedBuf() { reset(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), cap(o.cap), mapped(o.mapped) {
        o.ptr = nullptr;
        o.cap = 0;
        o.mapped = false;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            cap = o.cap;
            mapped = o.mapped;
            o.ptr = nullptr;
            o.cap = 0;
            o.mapped = false;
        }
        return *this;
    }
    void reset() noexcept {
        if (ptr) {
#if !defined(_WIN32)
            if (mapped) ::munmap(ptr, cap);
            else std::free(ptr);
#else
            ::_aligned_free(ptr);
#endif
        }
        ptr = nullptr;
        cap = 0;
        mapped = false;
    }
    void alloc(size_t n) {
        reset();
        const size_t bytes = static_cast<size_t>(align_up(n == 0 ? kAlign : n));
#if !defined(_WIN32)
        if (bytes >= kMmapThreshold) {
            void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) throw std::bad_alloc();
            ptr = static_cast<uint8_t*>(p);
            cap = bytes;
            mapped = true;
            return;
        }
        void* p = std::aligned_alloc(kAlign, bytes);
#else
        void* p = ::_aligned_malloc(bytes, kAlign);
#endif
        if (!p) throw std::bad_alloc();
        ptr = static_cast<uint8_t*>(p);
        cap = bytes;
        mapped = false;
    }
};

inline bool is_direct_unsupported(int err) {
    return err == EINVAL || err == EOPNOTSUPP || err == EPERM;
}

inline bool write_all(int fd, const uint8_t* buf, size_t n, int& err_out) {
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::write(fd, buf + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            err_out = errno;
            return false;
        }
        if (w == 0) {
            err_out = EIO;
            return false;
        }
        off += static_cast<size_t>(w);
    }
    return true;
}

inline bool pread_all(int fd, uint8_t* buf, size_t n, uint64_t off, int& err_out) {
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, buf + done, n - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            err_out = errno;
            return false;
        }
        if (r == 0) {
            err_out = 0;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

inline bool pwrite_all(int fd, const uint8_t* buf, size_t n, uint64_t off, int& err_out) {
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, buf + done, n - done, static_cast<off_t>(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            err_out = errno;
            return false;
        }
        if (w == 0) {
            err_out = EIO;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

inline int open_read(const std::string& path, bool& used_direct) {
    const int dfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (dfd >= 0) {
        used_direct = true;
        return dfd;
    }
    if (!is_direct_unsupported(errno)) {
        used_direct = false;
        return -1;
    }
    used_direct = false;
    return ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
}

inline int open_write_excl(const std::string& path, bool& used_direct) {
    const int dfd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0600);
    if (dfd >= 0) {
        used_direct = true;
        return dfd;
    }
    if (!is_direct_unsupported(errno)) {
        used_direct = false;
        return -1;
    }
    used_direct = false;
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
}

// Read `disk_bytes` starting at `file_off` into `dst` (capacity >= align_up(disk_bytes)).
// Large ranges split across up to kMaxIoThreads pread workers. Each worker opens its own fd
// so O_DIRECT offsets stay independent.
inline bool parallel_pread_file(const std::string& path, uint64_t file_off, uint64_t disk_bytes,
                                uint8_t* dst, bool prefer_direct, int& err_out) {
    if (disk_bytes == 0) return true;
    if ((file_off % kAlign) != 0 || (disk_bytes % kAlign) != 0) {
        err_out = EINVAL;
        return false;
    }
    const int nthreads = (disk_bytes >= kParallelMinBytes)
                             ? std::min(kMaxIoThreads, static_cast<int>(disk_bytes / kChunk) + 1)
                             : 1;
    if (nthreads <= 1) {
        bool used_direct = false;
        int fd = prefer_direct ? open_read(path, used_direct) : ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            err_out = errno;
            return false;
        }
        const bool ok = pread_all(fd, dst, static_cast<size_t>(disk_bytes), file_off, err_out);
        ::close(fd);
        return ok;
    }

    std::atomic<int> fail_err{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nthreads));
    const uint64_t stripe = align_up((disk_bytes + static_cast<uint64_t>(nthreads) - 1) /
                                     static_cast<uint64_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        const uint64_t begin = static_cast<uint64_t>(t) * stripe;
        if (begin >= disk_bytes) break;
        const uint64_t n = std::min(stripe, disk_bytes - begin);
        workers.emplace_back([&, begin, n] {
            bool used_direct = false;
            int fd = prefer_direct ? open_read(path, used_direct)
                                   : ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                fail_err.store(errno, std::memory_order_relaxed);
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            int err = 0;
            if (!pread_all(fd, dst + begin, static_cast<size_t>(n), file_off + begin, err)) {
                fail_err.store(err ? err : EIO, std::memory_order_relaxed);
                failed.store(true, std::memory_order_relaxed);
            }
            ::close(fd);
        });
    }
    for (auto& w : workers) w.join();
    if (failed.load(std::memory_order_relaxed)) {
        err_out = fail_err.load(std::memory_order_relaxed);
        return false;
    }
    return true;
}

// Write an already-aligned buffer. Large ranges split across pwrite workers on one fd.
inline bool parallel_pwrite_fd(int fd, const uint8_t* src, uint64_t disk_bytes, uint64_t file_off,
                               int& err_out) {
    if (disk_bytes == 0) return true;
    if ((file_off % kAlign) != 0 || (disk_bytes % kAlign) != 0) {
        err_out = EINVAL;
        return false;
    }
    const int nthreads = (disk_bytes >= kParallelMinBytes)
                             ? std::min(kMaxIoThreads, static_cast<int>(disk_bytes / kChunk) + 1)
                             : 1;
    if (nthreads <= 1) return pwrite_all(fd, src, static_cast<size_t>(disk_bytes), file_off, err_out);

    std::atomic<int> fail_err{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nthreads));
    const uint64_t stripe = align_up((disk_bytes + static_cast<uint64_t>(nthreads) - 1) /
                                     static_cast<uint64_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        const uint64_t begin = static_cast<uint64_t>(t) * stripe;
        if (begin >= disk_bytes) break;
        const uint64_t n = std::min(stripe, disk_bytes - begin);
        workers.emplace_back([&, begin, n] {
            int err = 0;
            if (!pwrite_all(fd, src + begin, static_cast<size_t>(n), file_off + begin, err)) {
                fail_err.store(err ? err : EIO, std::memory_order_relaxed);
                failed.store(true, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) w.join();
    if (failed.load(std::memory_order_relaxed)) {
        err_out = fail_err.load(std::memory_order_relaxed);
        return false;
    }
    return true;
}

inline uint32_t crc32c_buf(const uint8_t* p, size_t n, uint32_t init = 0) {
    return xe_crc32c(p, n, init);
}

// Pick a quota victim: never drop a strictly longer snapshot to admit a shorter one.
// Among eligible entries (token_count <= incoming, or incoming==0 for startup), pick the
// lowest LRU tick, then the shorter token_count.
struct QuotaCandidate {
    size_t index = 0;
    uint32_t token_count = 0;
    uint64_t lru_tick = 0;
    uint64_t disk_bytes = 0;
};

inline int pick_quota_victim(const std::vector<QuotaCandidate>& cands, uint32_t incoming_tokens) {
    int best = -1;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (incoming_tokens > 0 && cands[i].token_count > incoming_tokens) continue;
        if (best < 0) {
            best = static_cast<int>(i);
            continue;
        }
        const auto& a = cands[static_cast<size_t>(best)];
        const auto& b = cands[i];
        if (b.lru_tick < a.lru_tick ||
            (b.lru_tick == a.lru_tick && b.token_count < a.token_count)) {
            best = static_cast<int>(i);
        }
    }
    return best;
}

inline double persist_score(uint32_t tokens, uint64_t bytes) {
    const double gb = static_cast<double>(std::max(bytes, uint64_t{1})) / (1024.0 * 1024.0 * 1024.0);
    return static_cast<double>(tokens) / gb;
}

// Geometric ancestor-subsumption rule for flat NVMe blobs: a shorter strict prefix whose length
// is at least half the longer descendant (e.g. consecutive multi-turn snapshots or 2-token
// prompt/boundary pairs) is superseded by the longer leaf, while short shared system prompts
// (< descendant / 2) remain eligible so new conversations still get cold-restart hits.
inline bool is_superseded_nvme_ancestor(const std::vector<int32_t>& shorter,
                                        const std::vector<int32_t>& longer) {
    if (shorter.empty() || shorter.size() >= longer.size()) return false;
    if (shorter.size() * 2 < longer.size()) return false;
    return std::memcmp(shorter.data(), longer.data(), shorter.size() * sizeof(int32_t)) == 0;
}

// Returns true when `cand` is superseded by any already-kept longer snapshot on NVMe
// (matches NvmeHostBlobStore::prune_superseded_ancestors so idle passes never ping-pong).
inline bool is_superseded_by_kept(const std::vector<int32_t>& cand,
                                  const std::vector<std::vector<int32_t>>& kept) {
    for (const auto& longer : kept) {
        if (is_superseded_nvme_ancestor(cand, longer)) return true;
    }
    return false;
}

} // namespace nvme_io
} // namespace xe2
