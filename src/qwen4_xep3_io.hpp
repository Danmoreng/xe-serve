// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// XEP3 aligned bounce buffers and the double-buffered payload reader.
// Kept out of qwen4_nvme_prefix_cache.hpp so that header stays inside its G6 ceiling.
#include "platform_compat.hpp"
#include "crc32c.hpp"
#include "qwen4_prefix_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#include <unistd.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace xe2 {

inline constexpr size_t kXep3Align = 4096;
inline constexpr size_t kXep3IoChunk = 16ULL << 20;  // 16 MiB aligned bounce; reader double-buffers the next chunk
inline constexpr uint64_t xep3_align_up(uint64_t n) {
    return (n + (kXep3Align - 1)) & ~static_cast<uint64_t>(kXep3Align - 1);
}

namespace nvme_prefix_detail {

inline bool all_zero(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != 0) return false;
    }
    return true;
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t bytes) { alloc(bytes); }
    ~AlignedBuf() { reset(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) { o.ptr = nullptr; o.cap = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) { reset(); ptr = o.ptr; cap = o.cap; o.ptr = nullptr; o.cap = 0; }
        return *this;
    }

    void reset() noexcept {
        if (ptr) xe_aligned_free(ptr);
        ptr = nullptr;
        cap = 0;
    }

    void alloc(size_t bytes) {
        reset();
        const size_t aligned = static_cast<size_t>(xep3_align_up(std::max<size_t>(bytes, kXep3Align)));
        void* raw = nullptr;
        const size_t align = (aligned >= kXeHugePage && xe_thp_madvise_enabled()) ? kXeHugePage : kXep3Align;
        const size_t map_bytes = xe_hugepage_map_bytes(aligned);
        const int rc = ::posix_memalign(&raw, align, map_bytes);
        if (rc != 0 || !raw) {
            throw std::bad_alloc();
        }
        ptr = static_cast<uint8_t*>(raw);
        cap = map_bytes;
        xe_advise_hugepage(ptr, cap);
    }
};

inline bool xep3_prefetch_enabled() {
    const char* v = std::getenv("XE_XEP3_PREFETCH");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

inline bool pread_exact_fd(int fd, uint8_t* buf, size_t n, uint64_t off, int& err_out) {
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, buf + got, n - got, static_cast<off_t>(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            err_out = errno;
            return false;
        }
        if (r == 0) {
            err_out = 0;
            return false;
        }
        got += static_cast<size_t>(r);
    }
    err_out = 0;
    return true;
}

// Streaming 4096-aligned reader with incremental CRC32C and strict bounds checking.
// Double-buffers the next O_DIRECT chunk so NVMe refill overlaps CRC32C + host copy.
class AlignedPayloadReader {
    struct Prefetch {
        bool ok = false;
        int err = 0;
        size_t got = 0;
    };

    int fd_ = -1;
    uint64_t payload_total_ = 0;
    uint64_t payload_consumed_ = 0;
    uint64_t disk_remaining_ = 0;
    uint64_t disk_total_ = 0;
    uint64_t file_off_ = 0;
    const uint8_t* preload_ = nullptr;
    uint32_t crc_ = 0;
    bool skip_crc_ = false;
    AlignedBuf buf_[2];
    int cur_ = 0;
    size_t pos_ = 0;
    size_t avail_ = 0;
    bool io_failed_ = false;
    bool corrupt_ = false;
    bool prefetch_on_ = false;
    bool pref_active_ = false;
    std::thread worker_;
    std::mutex pref_mu_;
    std::condition_variable pref_cv_;
    bool pref_stop_ = false;
    bool pref_req_ = false;
    bool pref_done_ = false;
    int pref_slot_ = 0;
    uint64_t pref_off_ = 0;
    size_t pref_want_ = 0;
    Prefetch pref_result_{};

    uint8_t* cur_ptr() const { return buf_[cur_].ptr; }

    Prefetch read_chunk(int slot, uint64_t off, size_t want) const {
        Prefetch r;
        r.got = want;
        r.ok = pread_exact_fd(fd_, buf_[slot].ptr, want, off, r.err);
        return r;
    }

    void worker_loop() {
        for (;;) {
            std::unique_lock<std::mutex> lk(pref_mu_);
            pref_cv_.wait(lk, [this] { return pref_stop_ || pref_req_; });
            if (pref_stop_) return;
            const int slot = pref_slot_;
            const uint64_t off = pref_off_;
            const size_t want = pref_want_;
            pref_req_ = false;
            lk.unlock();
            Prefetch r = read_chunk(slot, off, want);
            lk.lock();
            pref_result_ = r;
            pref_done_ = true;
            pref_cv_.notify_all();
        }
    }

    void stop_worker() noexcept {
        if (!worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(pref_mu_);
            pref_stop_ = true;
        }
        pref_cv_.notify_all();
        try { worker_.join(); } catch (...) {}
    }

    void kick_prefetch() {
        if (!prefetch_on_ || !worker_.joinable() || pref_active_ || disk_remaining_ == 0) return;
        const size_t want = static_cast<size_t>(std::min<uint64_t>(disk_remaining_, buf_[cur_ ^ 1].cap));
        {
            std::lock_guard<std::mutex> lk(pref_mu_);
            pref_slot_ = cur_ ^ 1;
            pref_off_ = file_off_;
            pref_want_ = want;
            pref_done_ = false;
            pref_req_ = true;
            pref_active_ = true;
        }
        pref_cv_.notify_all();
    }

    bool refill() {
        if (disk_remaining_ == 0) {
            corrupt_ = true;
            return false;
        }
        Prefetch got;
        if (pref_active_) {
            std::unique_lock<std::mutex> lk(pref_mu_);
            pref_cv_.wait(lk, [this] { return pref_done_ || pref_stop_; });
            got = pref_result_;
            pref_active_ = false;
            cur_ ^= 1;
        } else {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(disk_remaining_, buf_[cur_].cap));
            got = read_chunk(cur_, file_off_, want);
        }
        if (!got.ok) {
            if (got.err != 0) io_failed_ = true;
            else corrupt_ = true;
            return false;
        }
        disk_remaining_ -= got.got;
        file_off_ += got.got;
        pos_ = 0;
        avail_ = got.got;
        kick_prefetch();
        return true;
    }

public:
    AlignedPayloadReader(int fd, uint64_t payload_bytes, uint64_t disk_payload_bytes,
                         bool will_preload = false)
        : fd_(fd), payload_total_(payload_bytes), disk_remaining_(disk_payload_bytes),
          disk_total_(disk_payload_bytes) {
        if (will_preload) return;
        const off_t cur = ::lseek(fd, 0, SEEK_CUR);
        file_off_ = cur >= 0 ? static_cast<uint64_t>(cur) : kXep3Align;
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(
            std::max<uint64_t>(disk_payload_bytes, kXep3Align), kXep3IoChunk));
        buf_[0].alloc(chunk);
        prefetch_on_ = xep3_prefetch_enabled() && disk_payload_bytes > kXep3IoChunk;
        if (prefetch_on_) {
            buf_[1].alloc(chunk);
            try {
                worker_ = std::thread([this] { worker_loop(); });
            } catch (...) {
                prefetch_on_ = false;
            }
        }
    }
    ~AlignedPayloadReader() { stop_worker(); }
    AlignedPayloadReader(const AlignedPayloadReader&) = delete;
    AlignedPayloadReader& operator=(const AlignedPayloadReader&) = delete;
    void set_preload(const uint8_t* p) {
        stop_worker();
        prefetch_on_ = false;
        preload_ = p;
    }
    void set_crc(uint32_t crc) { crc_ = crc; skip_crc_ = true; }

    uint64_t remaining_payload() const { return payload_total_ - payload_consumed_; }
    uint64_t consumed_payload() const { return payload_consumed_; }
    bool io_failed() const { return io_failed_; }
    bool corrupt() const { return corrupt_; }
    uint32_t crc32c() const { return crc_; }

    bool read_bytes(uint8_t* dst, size_t n) {
        if (n > remaining_payload()) {
            corrupt_ = true;
            return false;
        }
        if (preload_) {
            const uint8_t* src = preload_ + payload_consumed_;
            if (!skip_crc_) crc_ = xe_crc32c(src, n, crc_);
            if (dst) std::memcpy(dst, src, n);
            payload_consumed_ += n;
            return true;
        }
        size_t off = 0;
        while (off < n) {
            if (pos_ == avail_) {
                if (!refill()) return false;
            }
            const size_t take = std::min(n - off, avail_ - pos_);
            const uint8_t* src = cur_ptr() + pos_;
            if (!skip_crc_) crc_ = xe_crc32c(src, take, crc_);
            if (dst) std::memcpy(dst + off, src, take);
            pos_ += take;
            off += take;
            payload_consumed_ += take;
        }
        return true;
    }

    bool read_u8(uint8_t& v) { return read_bytes(&v, 1); }
    bool read_u16(uint16_t& v) { return read_bytes(reinterpret_cast<uint8_t*>(&v), 2); }
    bool read_u32(uint32_t& v) { return read_bytes(reinterpret_cast<uint8_t*>(&v), 4); }
    bool read_i32(int32_t& v) { return read_bytes(reinterpret_cast<uint8_t*>(&v), 4); }
    bool read_u64(uint64_t& v) { return read_bytes(reinterpret_cast<uint8_t*>(&v), 8); }

    bool read_vec(std::vector<uint8_t>& out) {
        uint64_t sz = 0;
        if (!read_u64(sz) || sz > remaining_payload()) {
            corrupt_ = true;
            return false;
        }
        out.resize(static_cast<size_t>(sz));
        return sz == 0 || read_bytes(out.data(), static_cast<size_t>(sz));
    }

    bool read_vec_of_vecs(std::vector<std::vector<uint8_t>>& out, size_t max_count = 1024) {
        uint32_t cnt = 0;
        if (!read_u32(cnt) || cnt > max_count) {
            corrupt_ = true;
            return false;
        }
        out.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!read_vec(out[i])) return false;
        }
        return true;
    }

    bool read_cow(Q4CowBuf& out) {
        uint64_t blk_bytes = 0;
        uint64_t tot_bytes = 0;
        if (!read_u64(blk_bytes) || !read_u64(tot_bytes) || tot_bytes > remaining_payload()) {
            corrupt_ = true;
            return false;
        }
        out.clear();
        out.block_bytes = static_cast<size_t>(blk_bytes);
        out.total_bytes = static_cast<size_t>(tot_bytes);
        if (tot_bytes == 0) return true;
        const size_t step = (blk_bytes > 0) ? static_cast<size_t>(blk_bytes) : static_cast<size_t>(tot_bytes);
        const size_t n_blocks = static_cast<size_t>((tot_bytes + step - 1) / step);
        if (n_blocks > 65536u) {
            corrupt_ = true;
            return false;
        }
        out.blocks.reserve(n_blocks);
        size_t left = static_cast<size_t>(tot_bytes);
        while (left > 0) {
            const size_t len = std::min(step, left);
            auto blk = std::make_shared<Q4PageBytes>(len);
            if (!read_bytes(blk->data(), len)) return false;
            out.blocks.push_back(std::move(blk));
            left -= len;
        }
        return true;
    }

    bool read_vec_of_cow(std::vector<Q4CowBuf>& out, size_t max_count = 1024) {
        uint32_t cnt = 0;
        if (!read_u32(cnt) || cnt > max_count) {
            corrupt_ = true;
            return false;
        }
        out.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!read_cow(out[i])) return false;
        }
        return true;
    }

    // Verify all trailing alignment padding bytes after payload_total_ are zero.
    bool verify_zero_tail() {
        if (payload_consumed_ != payload_total_) {
            corrupt_ = true;
            return false;
        }
        if (preload_) {
            for (uint64_t i = payload_total_; i < disk_total_; ++i) {
                if (preload_[i] != 0) {
                    corrupt_ = true;
                    return false;
                }
            }
            return true;
        }
        while (pos_ < avail_) {
            if (cur_ptr()[pos_++] != 0) {
                corrupt_ = true;
                return false;
            }
        }
        while (disk_remaining_ > 0) {
            if (!refill()) return false;
            if (!all_zero(cur_ptr(), avail_)) {
                corrupt_ = true;
                return false;
            }
            pos_ = avail_;
        }
        return true;
    }
};

}  // namespace nvme_prefix_detail
}  // namespace xe2
