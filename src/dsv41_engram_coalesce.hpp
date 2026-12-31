// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "platform_compat.hpp"
// DeepSeek-V4.1 Engram coalesced row I/O (CPU-only, header-only) + the shared aligned pread/io_uring backend.
//
// An Engram fetch hashes every token into many row ids (49K tokens x 2 layers x ~24 hashes ~= 2.36M rows). Reading
// each 264 B FP8 row (+ its 8 B scale) with its own O_DIRECT pread turns that into millions of 4 KiB I/Os. The
// coalescer here deduplicates row ids, sorts them by file offset, merges nearby rows into contiguous extents (gap <=
// max_merge_gap, aligned span <= max_span_bytes), reads each extent with one parallel pread (or io_uring when the
// kernel exposes it) and scatters the bytes back into the caller's exact row order (bit-exact, ndiff = 0). The
// payload and scale extents of a split table go out in the same read batches, so the scale file is read while the
// payload file is, not after it.
//
// Layouts:
//   split_scale = true   FP8: payload rows at file_offset + r * row_bytes (fd 0) and scale rows at
//                        scale_file_offset + r * scale_bytes (fd 1).
//   split_scale = false  LM4: one stream, row r at file_offset + r * row_stride with payload at +0 and scale at
//                        +row_bytes (row_stride defaults to row_bytes + scale_bytes).
//
// The low-level I/O types (Dsv41AlignedBuffer, Dsv41ReadTask, Dsv41WorkerPool, Dsv41IoExecutor) are also used by
// dsv41_async_expert_prefetch.hpp, so both headers stay zero-dependency C++20 on Linux.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__linux__) && defined(__has_include)
#  if __has_include(<linux/io_uring.h>)
#    include <linux/io_uring.h>
#    include <sys/mman.h>
#    include <sys/syscall.h>
#    if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#      define DSV41_HAVE_LINUX_IO_URING 1
#    endif
#  endif
#endif

namespace xe2 {

// Coalescer is used from 16 rows up so a one-token decode (24 hashes on DeepSeek-V4.1) goes through io_uring rather than blocking per-row pread.
inline constexpr size_t dsv41_engram_coalesce_min_rows = 16;
inline bool dsv41_is_pow2(uint64_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }
inline uint64_t dsv41_align_down_u64(uint64_t v, uint64_t a) noexcept { return v & ~(a - 1); }
inline uint64_t dsv41_align_up_u64(uint64_t v, uint64_t a) noexcept { return (v + a - 1) & ~(a - 1); }

// Page-aligned host buffer (posix_memalign) for O_DIRECT destinations and worker bounces.
class Dsv41AlignedBuffer {
public:
    Dsv41AlignedBuffer() = default;
    ~Dsv41AlignedBuffer() { reset(); }
    Dsv41AlignedBuffer(const Dsv41AlignedBuffer&) = delete;
    Dsv41AlignedBuffer& operator=(const Dsv41AlignedBuffer&) = delete;
    Dsv41AlignedBuffer(Dsv41AlignedBuffer&& o) noexcept : ptr_(o.ptr_), size_(o.size_) {
        o.ptr_ = nullptr;
        o.size_ = 0;
    }
    Dsv41AlignedBuffer& operator=(Dsv41AlignedBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_;
            size_ = o.size_;
            o.ptr_ = nullptr;
            o.size_ = 0;
        }
        return *this;
    }
    void reset(size_t bytes, size_t align) {
        reset();
        if (bytes == 0) return;
        if (!dsv41_is_pow2(align) || align < sizeof(void*))
            throw std::invalid_argument("Dsv41AlignedBuffer: alignment must be a power of two >= sizeof(void*)");
        void* p = nullptr;
        if (::posix_memalign(&p, align, bytes) != 0) throw std::bad_alloc();
        ptr_ = static_cast<uint8_t*>(p);
        size_ = bytes;
    }
    void reset() noexcept {
        if (ptr_ != nullptr) xe_aligned_free(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }
    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
};

// One aligned read request. For direct reads `off`, `len` and `dst` are aligned to `align`; `need` bytes starting at
// `off` are required (<= len; the aligned tail past `need` may cross EOF and is not required). For buffered reads
// `off` may be unaligned and `need` bytes are read into `dst`. EINVAL/EFAULT on a direct fd falls back to `fd_buf`.
struct Dsv41ReadTask {
    int fd = -1;
    int fd_buf = -1;
    bool direct = false;
    uint32_t align = 4096;
    uint64_t off = 0;
    size_t len = 0;
    size_t need = 0;
    uint8_t* dst = nullptr;
    bool drop_cache = false;
};

inline void dsv41_read_task(const Dsv41ReadTask& task) {
    if (task.need == 0) return;
    if (task.dst == nullptr) throw std::invalid_argument("Dsv41ReadTask: null destination");
    if (task.need > task.len) throw std::invalid_argument("Dsv41ReadTask: need exceeds len");
    if (task.fd < 0) throw std::invalid_argument("Dsv41ReadTask: invalid fd");
    if (task.direct &&
        (!dsv41_is_pow2(task.align) || (task.off % task.align) != 0 || (task.len % task.align) != 0 ||
         (reinterpret_cast<uintptr_t>(task.dst) % task.align) != 0)) {
        if (task.fd_buf < 0)
            throw std::invalid_argument("Dsv41ReadTask: unaligned direct read without buffered fallback");
        Dsv41ReadTask b = task;
        b.fd = task.fd_buf;
        b.direct = false;
        b.len = task.need;
        dsv41_read_task(b);
        return;
    }
    size_t got = 0;
    bool fallback = false;
    while (got < task.need) {
        const size_t want = task.len - got;
        const ssize_t n = ::pread(task.fd, task.dst + got, want, (off_t)(task.off + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (task.direct && (errno == EINVAL || errno == EFAULT) && task.fd_buf >= 0) {
                fallback = true;
                break;
            }
            throw std::runtime_error("Dsv41 pread failed: " + std::string(std::strerror(errno)) +
                                     " (fd=" + std::to_string(task.fd) + ", off=" + std::to_string(task.off + got) +
                                     ", len=" + std::to_string(want) + ")");
        }
        if (n == 0) break;
        got += (size_t)n;
        if (task.direct && got < task.need && (got % task.align) != 0) {
            if (task.fd_buf >= 0) {
                fallback = true;
                break;
            }
        }
    }
    if (fallback || got < task.need) {
        if (task.fd_buf < 0) {
            throw std::runtime_error("Dsv41 short pread: got " + std::to_string(got) + " of " +
                                     std::to_string(task.need) + " (fd=" + std::to_string(task.fd) +
                                     ", off=" + std::to_string(task.off) + ")");
        }
        while (got < task.need) {
            const ssize_t n = ::pread(task.fd_buf, task.dst + got, task.need - got, (off_t)(task.off + got));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("Dsv41 buffered pread failed: " + std::string(std::strerror(errno)) +
                                         " (fd=" + std::to_string(task.fd_buf) + ", off=" +
                                         std::to_string(task.off + got) + ")");
            }
            if (n == 0) break;
            got += (size_t)n;
        }
        if (got < task.need) {
            throw std::runtime_error("Dsv41 short buffered pread: got " + std::to_string(got) + " of " +
                                     std::to_string(task.need) + " (fd=" + std::to_string(task.fd_buf) +
                                     ", off=" + std::to_string(task.off) + ")");
        }
        if (task.drop_cache)
            ::posix_fadvise(task.fd_buf, (off_t)task.off, (off_t)task.need, POSIX_FADV_DONTNEED);
        return;
    }
    if (task.drop_cache && !task.direct)
        ::posix_fadvise(task.fd, (off_t)task.off, (off_t)task.need, POSIX_FADV_DONTNEED);
}

// Persistent worker pool for parallel_for batches. One batch at a time; the first exception is rethrown to the caller
// after in-flight tasks finish. `cancel` (optional) stops dispatching further indices.
class Dsv41WorkerPool {
    struct BatchSlot {
        const std::function<void(size_t)>* fn = nullptr;
        size_t n = 0;
        const std::atomic<bool>* cancel = nullptr;
        std::atomic<size_t> next{0}, remaining{0};
        std::atomic<bool> abort{false}, done_waiter{false};
        std::atomic<int> refs{0};
        std::mutex done_mu, err_mu;
        std::condition_variable done_cv;
        std::exception_ptr err;
    };
public:
    explicit Dsv41WorkerPool(int threads) {
        const int n = std::max(1, threads);
        slots_.reserve((size_t)n + 1);
        for (int i = 0; i <= n; ++i) slots_.push_back(std::make_unique<BatchSlot>());
        workers_.reserve((size_t)n);
        for (int i = 0; i < n; ++i) workers_.emplace_back([this] { worker_loop(); });
    }
    ~Dsv41WorkerPool() {
        { std::lock_guard<std::mutex> g(m_); stop_ = true; cur_ = nullptr; }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }
    Dsv41WorkerPool(const Dsv41WorkerPool&) = delete;
    Dsv41WorkerPool& operator=(const Dsv41WorkerPool&) = delete;
    int threads() const noexcept { return (int)workers_.size(); }

    void parallel_for(size_t n, const std::function<void(size_t)>& fn, const std::atomic<bool>* cancel = nullptr) {
        if (n == 0) return;
        if (n == 1 || workers_.empty()) {
            for (size_t i = 0; i < n; ++i) { if (cancel && cancel->load(std::memory_order_relaxed)) break; fn(i); }
            return;
        }
        BatchSlot* slot = nullptr;
        while (!slot) {
            for (size_t k = 0; k < slots_.size(); ++k) {
                BatchSlot* cand = slots_[(slot_cursor_ + k) % slots_.size()].get();
                if (cand->refs.load(std::memory_order_acquire) == 0) {
                    slot_cursor_ = (slot_cursor_ + k + 1) % slots_.size(); slot = cand; break;
                }
            }
            if (!slot) std::this_thread::yield();
        }
        slot->fn = &fn; slot->n = n; slot->cancel = cancel; slot->err = nullptr;
        slot->abort.store(false, std::memory_order_relaxed); slot->next.store(0, std::memory_order_relaxed);
        slot->remaining.store(n, std::memory_order_relaxed); slot->done_waiter.store(false, std::memory_order_relaxed);
        slot->refs.store(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> g(m_);
            if (busy_) { slot->refs.store(0, std::memory_order_release); throw std::logic_error("Dsv41WorkerPool: concurrent parallel_for"); }
            cur_ = slot; busy_ = true; ++gen_;
        }
        if (n < workers_.size()) { for (size_t w = 0; w < n; ++w) cv_.notify_one(); } else { cv_.notify_all(); }
        bool done_fast = false;
        for (int s = 0; s < 256; ++s) {
            if (slot->remaining.load(std::memory_order_acquire) == 0) { done_fast = true; break; }
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
        if (!done_fast) {
            std::unique_lock<std::mutex> dlk(slot->done_mu);
            slot->done_waiter.store(true, std::memory_order_seq_cst);
            slot->done_cv.wait(dlk, [slot] { return slot->remaining.load(std::memory_order_seq_cst) == 0; });
            slot->done_waiter.store(false, std::memory_order_relaxed);
        }
        std::exception_ptr err;
        { std::lock_guard<std::mutex> g(m_); if (cur_ == slot) cur_ = nullptr; busy_ = false; }
        { std::lock_guard<std::mutex> eg(slot->err_mu); err = std::move(slot->err); }
        slot->refs.fetch_sub(1, std::memory_order_acq_rel);
        if (err) std::rethrow_exception(err);
    }

private:
    void worker_loop() {
        uint64_t seen_gen = 0;
        for (;;) {
            BatchSlot* slot = nullptr;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [this, seen_gen] { return stop_ || (cur_ != nullptr && gen_ != seen_gen); });
                if (stop_) return;
                seen_gen = gen_; slot = cur_; slot->refs.fetch_add(1, std::memory_order_relaxed);
            }
            for (;;) {
                const size_t i = slot->next.fetch_add(1, std::memory_order_relaxed);
                if (i >= slot->n) break;
                const bool stop_now = slot->abort.load(std::memory_order_acquire) ||
                                      (slot->cancel && slot->cancel->load(std::memory_order_relaxed));
                if (!stop_now) {
                    try { (*slot->fn)(i); } catch (...) {
                        { std::lock_guard<std::mutex> eg(slot->err_mu); if (!slot->err) slot->err = std::current_exception(); }
                        slot->abort.store(true, std::memory_order_release);
                    }
                } else { slot->abort.store(true, std::memory_order_release); }
                if (slot->remaining.fetch_sub(1, std::memory_order_seq_cst) == 1 &&
                    slot->done_waiter.load(std::memory_order_seq_cst)) {
                    { std::lock_guard<std::mutex> dg(slot->done_mu); }
                    slot->done_cv.notify_one();
                }
            }
            slot->refs.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    std::vector<std::unique_ptr<BatchSlot>> slots_;
    size_t slot_cursor_ = 0;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_;
    BatchSlot* cur_ = nullptr;
    uint64_t gen_ = 0;
    bool busy_ = false, stop_ = false;
};

#ifdef DSV41_HAVE_LINUX_IO_URING
// Minimal raw io_uring reader (no liburing link dependency). Reads in waves of up to `entries` SQEs, reaping each
// completion in arrival order so the caller can publish ready experts progressively.
class Dsv41IoUring {
public:
    explicit Dsv41IoUring(unsigned entries = 64) {
        struct io_uring_params p {};
        fd_ = (int)::syscall(__NR_io_uring_setup, entries, &p);
        if (fd_ < 0) return;
        params_ = p;
        entries_ = p.sq_entries;
        cq_entries_ = p.cq_entries;
        sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_ring_sz_ > sq_ring_sz_) sq_ring_sz_ = cq_ring_sz_;
            cq_ring_sz_ = sq_ring_sz_;
        }
        sq_ring_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_,
                          IORING_OFF_SQ_RING);
        if (sq_ring_ == MAP_FAILED) {
            sq_ring_ = nullptr;
            cleanup();
            return;
        }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ring_ = sq_ring_;
        } else {
            cq_ring_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_,
                              IORING_OFF_CQ_RING);
            if (cq_ring_ == MAP_FAILED) {
                cq_ring_ = nullptr;
                cleanup();
                return;
            }
        }
        sqes_ = ::mmap(nullptr, p.sq_entries * sizeof(struct io_uring_sqe), PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES);
        if (sqes_ == MAP_FAILED) {
            sqes_ = nullptr;
            cleanup();
            return;
        }
        sq_head_ = reinterpret_cast<unsigned*>(static_cast<uint8_t*>(sq_ring_) + p.sq_off.head);
        sq_tail_ = reinterpret_cast<unsigned*>(static_cast<uint8_t*>(sq_ring_) + p.sq_off.tail);
        sq_mask_ = reinterpret_cast<unsigned*>(static_cast<uint8_t*>(sq_ring_) + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<unsigned*>(static_cast<uint8_t*>(sq_ring_) + p.sq_off.array);
        cq_head_ = reinterpret_cast<unsigned*>(static_cast<uint8_t*>(cq_ring_) + p.cq_off.head);
        cq_tail_ = reinterpret_cast<unsigned*>(static_cast<uint8_t*>(cq_ring_) + p.cq_off.tail);
        cq_mask_ = reinterpret_cast<unsigned*>(static_cast<uint8_t*>(cq_ring_) + p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<struct io_uring_cqe*>(static_cast<uint8_t*>(cq_ring_) + p.cq_off.cqes);
        valid_ = true;
    }
    ~Dsv41IoUring() { cleanup(); }
    Dsv41IoUring(const Dsv41IoUring&) = delete;
    Dsv41IoUring& operator=(const Dsv41IoUring&) = delete;

    bool valid() const noexcept { return valid_; }
    unsigned entries() const noexcept { return entries_; }

    // Split non-blocking submit + progressive wait state for overlapping O_DIRECT NVMe reads with GPU work.
    struct AsyncBatch {
        std::vector<Dsv41ReadTask> tasks;
        size_t next = 0;
        size_t done = 0;
        size_t outstanding = 0;
        size_t peak_outstanding = 0;
        unsigned max_inflight = 0;
        bool active = false;
        bool any_submitted = false;
        bool any_done = false;
        std::string err;

        void reset() {
            tasks.clear();
            next = done = outstanding = peak_outstanding = 0;
            max_inflight = 0;
            active = any_submitted = any_done = false;
            err.clear();
        }
    };

    // Submits up to max_inflight SQEs without blocking for completions. Returns false only when the ring is
    // unusable before any task was accepted (caller can fall back to pread).
    bool submit_async(AsyncBatch& b) {
        if (!valid_) return false;
        b.next = b.done = b.outstanding = b.peak_outstanding = 0;
        b.any_submitted = b.any_done = false;
        b.err.clear();
        if (b.tasks.empty()) {
            b.active = false;
            return true;
        }
        const unsigned cq_cap = cq_entries_ ? cq_entries_ : entries_;
        b.max_inflight = std::max<unsigned>(1u, std::min<unsigned>(entries_, std::min<unsigned>(cq_cap, 128u)));
        const int sr = submit_more(b);
        if (sr == 1) return false;
        b.active = true;
        return true;
    }

    // Reaps all remaining completions of an active AsyncBatch, rolling in further SQEs as slots open and firing
    // `on_done(task_index)` in completion arrival order.
    void wait_async(AsyncBatch& b, const std::function<void(size_t)>& on_done,
                    const std::atomic<bool>* cancel, std::string& err) {
        if (!b.active) return;
        if (!b.err.empty() && err.empty()) err = b.err;
        const size_t n = b.tasks.size();
        auto stopped = [&] {
            return !err.empty() || !b.err.empty() || (cancel != nullptr && cancel->load(std::memory_order_relaxed));
        };
        while (b.done < n) {
            if (!stopped() && b.next < n) {
                (void)submit_more(b);
                if (!b.err.empty() && err.empty()) err = b.err;
            }
            unsigned ch = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
            unsigned ct = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (ch == ct) {
                if (b.outstanding == 0) {
                    if (stopped() || b.next >= n) break;
                    continue;
                }
                const long ret = ::syscall(__NR_io_uring_enter, fd_, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
                if (ret < 0 && errno != EINTR) {
                    if (err.empty()) err = std::string("Dsv41 io_uring wait failed: ") + std::strerror(errno);
                    break;
                }
                continue;
            }
            unsigned cur = ch;
            while (cur != ct) {
                const struct io_uring_cqe* cqe = &cqes_[cur & *cq_mask_];
                const size_t ti = (size_t)cqe->user_data;
                const int res = cqe->res;
                ++cur;
                if (b.outstanding > 0) --b.outstanding;
                ++b.done;
                if (ti >= n) continue;
                const Dsv41ReadTask& t = b.tasks[ti];
                bool ok = true;
                if (res < 0) {
                    const int e = -res;
                    if ((e == EINVAL || e == EFAULT) && t.fd_buf >= 0) {
                        if (t.direct) direct_broken_ = true;
                        try {
                            Dsv41ReadTask fb = t;
                            fb.fd = t.fd_buf;
                            fb.direct = false;
                            fb.len = t.need;
                            dsv41_read_task(fb);
                        } catch (const std::exception& ex) {
                            if (err.empty()) err = ex.what();
                            ok = false;
                        }
                    } else {
                        if (err.empty())
                            err = std::string("Dsv41 io_uring read failed: ") + std::strerror(e) + " (fd=" +
                                  std::to_string(t.fd) + ", off=" + std::to_string(t.off) + ")";
                        ok = false;
                    }
                } else if ((size_t)res < t.need) {
                    ok = false;
                    if (t.fd_buf >= 0) {
                        try {
                            size_t got = (size_t)res;
                            while (got < t.need) {
                                const ssize_t nb = ::pread(t.fd_buf, t.dst + got, t.need - got, (off_t)(t.off + got));
                                if (nb < 0) {
                                    if (errno == EINTR) continue;
                                    throw std::runtime_error(std::string("Dsv41 io_uring fallback pread: ") +
                                                             std::strerror(errno));
                                }
                                if (nb == 0) break;
                                got += (size_t)nb;
                            }
                            ok = (got >= t.need);
                        } catch (const std::exception& ex) {
                            if (err.empty()) err = ex.what();
                        }
                    }
                    if (!ok && err.empty())
                        err = "Dsv41 io_uring short read: got " + std::to_string(res) + " of " +
                              std::to_string(t.need);
                }
                if (ok && on_done) {
                    try {
                        on_done(ti);
                    } catch (const std::exception& ex) {
                        if (err.empty()) err = ex.what();
                    }
                }
            }
            __atomic_store_n(cq_head_, cur, __ATOMIC_RELEASE);
            b.any_done = true;
        }
        peak_inflight_ = std::max(peak_inflight_, b.peak_outstanding);
        b.active = false;
    }

    // Exception-safe drain so in-flight kernel DMA always finishes before staging buffers can be reused/freed.
    void drain_async_noexcept(AsyncBatch& b) noexcept {
        if (!b.active) return;
        try {
            while (b.outstanding > 0) {
                unsigned ch = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
                unsigned ct = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                if (ch == ct) {
                    const long ret = ::syscall(__NR_io_uring_enter, fd_, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
                    if (ret < 0 && errno != EINTR) break;
                    continue;
                }
                unsigned cur = ch;
                while (cur != ct) {
                    ++cur;
                    if (b.outstanding > 0) --b.outstanding;
                    ++b.done;
                }
                __atomic_store_n(cq_head_, cur, __ATOMIC_RELEASE);
            }
        } catch (...) {}
        b.active = false;
    }

    // Returns false only when the ring is unusable before any task ran (caller can fall back to pread). On a real
    // I/O error, drains every submitted request and returns true with `err` set. Submissions roll: as soon as one
    // completion is reaped the next SQE is filled while the rest of the queue stays in flight (QD = entries).
    bool run(const std::vector<Dsv41ReadTask>& tasks, const std::function<void(size_t)>& on_done,
             const std::atomic<bool>* cancel, std::string& err) {
        if (!valid_) return false;
        if (tasks.empty()) return true;
        const size_t n = tasks.size();
        const unsigned cq_cap = cq_entries_ ? cq_entries_ : entries_;
        const unsigned max_inflight =
            std::max<unsigned>(1u, std::min<unsigned>(entries_, std::min<unsigned>(cq_cap, 128u)));
        size_t next = 0, done = 0, outstanding = 0;
        size_t peak_outstanding = 0;
        bool any_done = false, any_submitted = false;
        auto submit_batch = [&](unsigned m, unsigned& accepted, bool want_wait) -> int {
            accepted = 0;
            while (accepted < m) {
                const unsigned rem = m - accepted;
                const bool do_wait = want_wait &&
                    (__atomic_load_n(cq_head_, __ATOMIC_RELAXED) == __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE));
                const unsigned min_c = do_wait ? 1u : 0u;
                const unsigned flags = do_wait ? IORING_ENTER_GETEVENTS : 0u;
                const long ret = ::syscall(__NR_io_uring_enter, fd_, rem, min_c, flags, nullptr, 0);
                if (ret < 0) {
                    if (errno == EINTR) continue;
                    if (!any_submitted && !any_done && accepted == 0 &&
                        (errno == ENOSYS || errno == EOPNOTSUPP || errno == EPERM))
                        return 1;
                    err = std::string("Dsv41 io_uring submit failed: ") + std::strerror(errno);
                    return -1;
                }
                if (ret == 0) {
                    if (!any_submitted && !any_done && accepted == 0) return 1;
                    err = "Dsv41 io_uring submit returned 0";
                    return -1;
                }
                accepted += (unsigned)ret;
            }
            any_submitted = true;
            return 0;
        };
        auto stopped = [&] {
            return !err.empty() || (cancel != nullptr && cancel->load(std::memory_order_relaxed));
        };
        while (done < n) {
            if (!stopped()) {
                const unsigned tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
                const unsigned head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
                const unsigned sq_free = entries_ > (tail - head) ? entries_ - (tail - head) : 0u;
                const unsigned room = max_inflight > outstanding ? (unsigned)(max_inflight - outstanding) : 0u;
                const unsigned m = (unsigned)std::min<size_t>({n - next, (size_t)sq_free, (size_t)room});
                if (m > 0) {
                    for (unsigned i = 0; i < m; ++i) {
                        const size_t ti = next + i;
                        const Dsv41ReadTask& t = tasks[ti];
                        const bool use_buf = direct_broken_ && t.direct && t.fd_buf >= 0;
                        const unsigned idx = tail + i;
                        const unsigned slot = idx & *sq_mask_;
                        struct io_uring_sqe* sqe = &reinterpret_cast<struct io_uring_sqe*>(sqes_)[slot];
                        std::memset(sqe, 0, sizeof(*sqe));
                        sqe->opcode = IORING_OP_READ;
                        sqe->fd = use_buf ? t.fd_buf : t.fd;
                        sqe->off = t.off;
                        sqe->addr = (uint64_t)(uintptr_t)t.dst;
                        sqe->len = (uint32_t)(use_buf ? t.need : t.len);
                        sqe->user_data = (uint64_t)ti;
                        sq_array_[slot] = slot;
                    }
                    __atomic_store_n(sq_tail_, tail + m, __ATOMIC_RELEASE);
                    unsigned accepted = 0;
                    const bool want_wait = (next + m == n) || (outstanding + m == max_inflight);
                    const int sr = submit_batch(m, accepted, want_wait);
                    if (sr == 1) return false;
                    next += accepted;
                    outstanding += accepted;
                    if (outstanding > peak_outstanding) peak_outstanding = outstanding;
                    if (sr < 0) {
                        // Fall through: drain any requests already accepted by the kernel before returning.
                    }
                }
            }
            unsigned ch = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
            unsigned ct = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (ch == ct) {
                if (outstanding == 0) {
                    if (stopped() || next >= n) break;
                    continue;
                }
                const long ret = ::syscall(__NR_io_uring_enter, fd_, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
                if (ret < 0 && errno != EINTR) {
                    err = std::string("Dsv41 io_uring wait failed: ") + std::strerror(errno);
                    return true;
                }
                continue;
            }
            unsigned cur = ch;
            while (cur != ct) {
                const struct io_uring_cqe* cqe = &cqes_[cur & *cq_mask_];
                const size_t ti = (size_t)cqe->user_data;
                const int res = cqe->res;
                ++cur;
                if (outstanding > 0) --outstanding;
                ++done;
                if (ti >= n) continue;
                const Dsv41ReadTask& t = tasks[ti];
                bool ok = true;
                if (res < 0) {
                    const int e = -res;
                    if ((e == EINVAL || e == EFAULT) && t.fd_buf >= 0) {
                        if (t.direct) direct_broken_ = true;
                        try {
                            Dsv41ReadTask b = t;
                            b.fd = t.fd_buf;
                            b.direct = false;
                            b.len = t.need;
                            dsv41_read_task(b);
                        } catch (const std::exception& ex) {
                            if (err.empty()) err = ex.what();
                            ok = false;
                        }
                    } else {
                        if (err.empty())
                            err = std::string("Dsv41 io_uring read failed: ") + std::strerror(e) + " (fd=" +
                                  std::to_string(t.fd) + ", off=" + std::to_string(t.off) + ")";
                        ok = false;
                    }
                } else if ((size_t)res < t.need) {
                    ok = false;
                    if (t.fd_buf >= 0) {
                        try {
                            size_t got = (size_t)res;
                            while (got < t.need) {
                                const ssize_t nb = ::pread(t.fd_buf, t.dst + got, t.need - got,
                                                           (off_t)(t.off + got));
                                if (nb < 0) {
                                    if (errno == EINTR) continue;
                                    throw std::runtime_error(std::string("Dsv41 io_uring fallback pread: ") +
                                                             std::strerror(errno));
                                }
                                if (nb == 0) break;
                                got += (size_t)nb;
                            }
                            ok = (got >= t.need);
                        } catch (const std::exception& ex) {
                            if (err.empty()) err = ex.what();
                        }
                    }
                    if (!ok && err.empty())
                        err = "Dsv41 io_uring short read: got " + std::to_string(res) + " of " +
                              std::to_string(t.need);
                }
                if (ok && on_done) {
                    try {
                        on_done(ti);
                    } catch (const std::exception& ex) {
                        if (err.empty()) err = ex.what();
                    }
                }
            }
            __atomic_store_n(cq_head_, cur, __ATOMIC_RELEASE);
            any_done = true;
        }
        peak_inflight_ = std::max(peak_inflight_, peak_outstanding);
        return true;
    }

    size_t peak_inflight() const noexcept { return peak_inflight_; }

private:
    // Enqueues up to max_inflight SQEs from b.tasks[b.next..] and kicks io_uring_enter(min_complete=0).
    // Returns 0 on success, 1 when ring is unusable before any submit (caller may fall back), -1 on real error.
    int submit_more(AsyncBatch& b) {
        const size_t n = b.tasks.size();
        if (b.next >= n) return 0;
        const unsigned tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
        const unsigned head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        const unsigned sq_free = entries_ > (tail - head) ? entries_ - (tail - head) : 0u;
        const unsigned room = b.max_inflight > b.outstanding ? (unsigned)(b.max_inflight - b.outstanding) : 0u;
        const unsigned m = (unsigned)std::min<size_t>({n - b.next, (size_t)sq_free, (size_t)room});
        if (m == 0) return 0;
        for (unsigned i = 0; i < m; ++i) {
            const size_t ti = b.next + i;
            const Dsv41ReadTask& t = b.tasks[ti];
            const bool use_buf = direct_broken_ && t.direct && t.fd_buf >= 0;
            const unsigned idx = tail + i;
            const unsigned slot = idx & *sq_mask_;
            struct io_uring_sqe* sqe = &reinterpret_cast<struct io_uring_sqe*>(sqes_)[slot];
            std::memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_READ;
            sqe->fd = use_buf ? t.fd_buf : t.fd;
            sqe->off = t.off;
            sqe->addr = (uint64_t)(uintptr_t)t.dst;
            sqe->len = (uint32_t)(use_buf ? t.need : t.len);
            sqe->user_data = (uint64_t)ti;
            sq_array_[slot] = slot;
        }
        __atomic_store_n(sq_tail_, tail + m, __ATOMIC_RELEASE);
        unsigned accepted = 0;
        while (accepted < m) {
            const long ret = ::syscall(__NR_io_uring_enter, fd_, (unsigned)(m - accepted), 0, 0, nullptr, 0);
            if (ret < 0) {
                if (errno == EINTR) continue;
                if (!b.any_submitted && !b.any_done && accepted == 0 &&
                    (errno == ENOSYS || errno == EOPNOTSUPP || errno == EPERM))
                    return 1;
                b.err = std::string("Dsv41 io_uring submit failed: ") + std::strerror(errno);
                b.next += accepted;
                b.outstanding += accepted;
                if (b.outstanding > b.peak_outstanding) b.peak_outstanding = b.outstanding;
                return -1;
            }
            if (ret == 0) {
                if (!b.any_submitted && !b.any_done && accepted == 0) return 1;
                b.err = "Dsv41 io_uring submit returned 0";
                b.next += accepted;
                b.outstanding += accepted;
                if (b.outstanding > b.peak_outstanding) b.peak_outstanding = b.outstanding;
                return -1;
            }
            accepted += (unsigned)ret;
        }
        b.any_submitted = true;
        b.next += accepted;
        b.outstanding += accepted;
        if (b.outstanding > b.peak_outstanding) b.peak_outstanding = b.outstanding;
        return 0;
    }

    void cleanup() noexcept {
        if (cq_ring_ != nullptr && cq_ring_ != sq_ring_) ::munmap(cq_ring_, cq_ring_sz_);
        if (sq_ring_ != nullptr) ::munmap(sq_ring_, sq_ring_sz_);
        if (sqes_ != nullptr) ::munmap(sqes_, (size_t)params_.sq_entries * sizeof(struct io_uring_sqe));
        cq_ring_ = nullptr;
        sq_ring_ = nullptr;
        sqes_ = nullptr;
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        valid_ = false;
    }

    int fd_ = -1;
    bool valid_ = false;
    bool direct_broken_ = false;
    unsigned entries_ = 0;
    size_t peak_inflight_ = 0;
    unsigned cq_entries_ = 0;
    struct io_uring_params params_ {};
    void* sq_ring_ = nullptr;
    void* cq_ring_ = nullptr;
    void* sqes_ = nullptr;
    size_t sq_ring_sz_ = 0, cq_ring_sz_ = 0;
    unsigned* sq_head_ = nullptr;
    unsigned* sq_tail_ = nullptr;
    unsigned* sq_mask_ = nullptr;
    unsigned* sq_array_ = nullptr;
    unsigned* cq_head_ = nullptr;
    unsigned* cq_tail_ = nullptr;
    unsigned* cq_mask_ = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
};
#endif

// Runs aligned read tasks with io_uring when available (and enabled), else the parallel pread worker pool.
class Dsv41IoExecutor {
public:
    explicit Dsv41IoExecutor(int threads = 8, bool use_io_uring = true) : pool_(threads) {
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (use_io_uring) {
            uring_ = std::make_unique<Dsv41IoUring>(128);
            if (!uring_->valid()) uring_.reset();
        }
#else
        (void)use_io_uring;
#endif
    }
    ~Dsv41IoExecutor() = default;
    Dsv41IoExecutor(const Dsv41IoExecutor&) = delete;
    Dsv41IoExecutor& operator=(const Dsv41IoExecutor&) = delete;

    bool io_uring_active() const noexcept {
#ifdef DSV41_HAVE_LINUX_IO_URING
        return uring_ != nullptr && uring_->valid();
#else
        return false;
#endif
    }
    int threads() const noexcept { return pool_.threads(); }
    size_t last_peak_inflight() const noexcept { return last_peak_inflight_; }

    void run(const std::vector<Dsv41ReadTask>& tasks, const std::function<void(size_t)>& on_task_done = {},
             const std::atomic<bool>* cancel = nullptr) {
        if (tasks.empty()) return;
        std::vector<Dsv41ReadTask> local = tasks;
        for (auto& t : local) {
            if (t.need > t.len)
                throw std::invalid_argument("Dsv41IoExecutor: task need exceeds len");
            if (t.fd < 0) throw std::invalid_argument("Dsv41IoExecutor: task has no fd");
            if (t.dst == nullptr) throw std::invalid_argument("Dsv41IoExecutor: task has no destination");
            if (t.direct && t.fd_buf >= 0 &&
                (!dsv41_is_pow2(t.align) || (t.off % t.align) != 0 || (t.len % t.align) != 0 ||
                 (reinterpret_cast<uintptr_t>(t.dst) % t.align) != 0)) {
                t.fd = t.fd_buf;
                t.direct = false;
                t.len = t.need;
            }
        }
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (uring_ != nullptr && uring_->valid()) {
            std::string uerr;
            const bool ok = uring_->run(local, on_task_done, cancel, uerr);
            last_peak_inflight_ = uring_->peak_inflight();
            if (ok) {
                if (!uerr.empty()) {
                    uring_.reset();
                    throw std::runtime_error(uerr);
                }
                return;
            }
            uring_.reset();
        }
#endif
        pool_.parallel_for(
            local.size(),
            [&](size_t i) {
                dsv41_read_task(local[i]);
                if (on_task_done) on_task_done(i);
            },
            cancel);
    }

    void parallel_for(size_t n, const std::function<void(size_t)>& fn, const std::atomic<bool>* cancel = nullptr) {
        pool_.parallel_for(n, fn, cancel);
    }

private:
    Dsv41WorkerPool pool_;
    size_t last_peak_inflight_ = 0;
#ifdef DSV41_HAVE_LINUX_IO_URING
    std::unique_ptr<Dsv41IoUring> uring_;
#endif
};

// ------------------------------------------------------------------------------------------------------------------
// Engram row coalescing
// ------------------------------------------------------------------------------------------------------------------

struct Dsv41EngramGeometry {
    uint64_t file_offset = 0;        // payload table base offset in the payload file
    uint32_t row_bytes = 256;        // payload bytes per row (FP8: 256, LM4: 128)
    uint32_t scale_bytes = 8;        // scale bytes per row (0 = none)
    bool split_scale = false;        // true: separate payload and scale streams; false: combined row [payload|scale]
    uint64_t scale_file_offset = 0;  // split_scale: scale table base offset in the scale file
    uint32_t row_stride = 0;         // combined: row stride; 0 => row_bytes + scale_bytes
    uint32_t align_bytes = 4096;     // I/O alignment (4096, or 512 where the device supports it)
    uint64_t max_merge_gap = 32ull << 10;
    uint64_t max_span_bytes = 1024ull << 10;   // aligned span cap of one merged read (0 = unlimited)
    uint64_t num_rows = 0;           // 0 = no row range check
    bool drop_cache = true;          // buffered fallback: posix_fadvise(DONTNEED) after each read
};

inline void dsv41_validate_engram_geometry(const Dsv41EngramGeometry& g) {
    if (g.row_bytes == 0) throw std::invalid_argument("Dsv41EngramGeometry: row_bytes must be > 0");
    if (!dsv41_is_pow2(g.align_bytes) || g.align_bytes < 512)
        throw std::invalid_argument("Dsv41EngramGeometry: align_bytes must be a power of two >= 512");
    if (!g.split_scale) {
        const uint64_t stride = g.row_stride ? g.row_stride : (uint64_t)g.row_bytes + g.scale_bytes;
        if (stride < (uint64_t)g.row_bytes + g.scale_bytes)
            throw std::invalid_argument("Dsv41EngramGeometry: combined row_stride must cover payload + scale");
    }
}

struct Dsv41EngramIoStats {
    uint64_t raw_rows = 0;             // requested row ids (with duplicates)
    uint64_t unique_rows = 0;          // distinct row ids
    uint64_t merged_reads = 0;         // extents actually issued across both streams
    uint64_t raw_io_ops = 0;           // naive per-row read count: raw_rows * streams (1 or 2)
    uint64_t raw_bytes_at_4k = 0;      // naive per-row 4 KiB-aligned read bytes (duplicates included)
    uint64_t actual_bytes_read = 0;    // aligned bytes of the merged extents (the bytes submitted to the device)
    uint64_t useful_bytes = 0;         // bytes the caller needs: unique_rows * (row_bytes + scale_bytes)
    uint64_t read_batches = 0;         // executor submissions (payload and scale extents share a batch)
    double iops_reduction_x = 1.0;     // raw_io_ops / merged_reads
    double byte_reduction_x = 1.0;     // raw_bytes_at_4k / actual_bytes_read
    double amplification_x = 1.0;      // actual_bytes_read / useful_bytes
    double read_ms = 0.0;
    double scatter_ms = 0.0;
    double fetch_ms = 0.0;
    bool io_uring = false;             // backend that ran the reads: io_uring, else the parallel pread pool
};

struct Dsv41EngramPlan {
    struct Extent {
        uint64_t start = 0;        // exact byte start of the first row in this extent
        uint64_t end = 0;          // exact byte end of the last row in this extent
        uint64_t io_start = 0;     // aligned read start
        uint64_t io_len = 0;       // aligned read length
        uint32_t first_unique = 0; // first unique row index in this extent
        uint32_t count = 0;        // unique rows in this extent
    };
    struct Stream {
        std::vector<Extent> extents;
        uint64_t actual_bytes = 0;
    };
    std::vector<int64_t> unique_rows;       // ascending row ids
    std::vector<uint32_t> unique_index;     // [raw_rows] -> unique index
    std::vector<uint32_t> occurrence_begin; // [unique_rows + 1]
    std::vector<uint32_t> occurrence_pos;   // [raw_rows] caller positions grouped by unique row
    Stream payload;
    Stream scale;
    bool split_scale = false;
    bool combined = false;
    uint64_t raw_rows = 0;
    uint64_t raw_io_ops = 0;
    uint64_t raw_bytes_at_4k = 0;
    uint64_t actual_bytes = 0;
    uint64_t merged_reads = 0;
};

namespace detail {

inline uint64_t engram_span_4k(uint64_t start, uint64_t len) noexcept {
    if (len == 0) return 0;
    return dsv41_align_up_u64(start + len, 4096) - dsv41_align_down_u64(start, 4096);
}

inline void engram_build_extents(const Dsv41EngramGeometry& g, const std::vector<int64_t>& unique_rows,
                                 uint64_t base_off, uint64_t stride, uint64_t field_off, uint64_t field_len,
                                 Dsv41EngramPlan::Stream& out) {
    out.extents.clear();
    out.actual_bytes = 0;
    if (unique_rows.empty() || field_len == 0) return;
    const uint64_t align = g.align_bytes;
    bool have = false;
    uint64_t cur_start = 0, cur_end = 0;
    uint32_t cur_first = 0, cur_count = 0;
    auto flush = [&]() {
        if (!have) return;
        Dsv41EngramPlan::Extent e;
        e.start = cur_start;
        e.end = cur_end;
        e.io_start = dsv41_align_down_u64(cur_start, align);
        e.io_len = dsv41_align_up_u64(cur_end, align) - e.io_start;
        e.first_unique = cur_first;
        e.count = cur_count;
        out.actual_bytes += e.io_len;
        out.extents.push_back(e);
        have = false;
    };
    for (size_t u = 0; u < unique_rows.size(); ++u) {
        const uint64_t start = base_off + (uint64_t)unique_rows[u] * stride + field_off;
        const uint64_t end = start + field_len;
        if (!have) {
            have = true;
            cur_start = start;
            cur_end = end;
            cur_first = (uint32_t)u;
            cur_count = 1;
            continue;
        }
        const uint64_t gap = start > cur_end ? start - cur_end : 0;
        const uint64_t aligned_span = dsv41_align_up_u64(end, align) - dsv41_align_down_u64(cur_start, align);
        const bool merge = gap <= g.max_merge_gap &&
                           (g.max_span_bytes == 0 || aligned_span <= g.max_span_bytes);
        if (merge) {
            cur_end = end;
            ++cur_count;
        } else {
            flush();
            have = true;
            cur_start = start;
            cur_end = end;
            cur_first = (uint32_t)u;
            cur_count = 1;
        }
    }
    flush();
}

}  // namespace detail

inline Dsv41EngramPlan dsv41_plan_engram_fetch(const Dsv41EngramGeometry& g, const int64_t* rows, size_t n) {
    dsv41_validate_engram_geometry(g);
    Dsv41EngramPlan plan;
    plan.raw_rows = (uint64_t)n;
    plan.split_scale = g.split_scale;
    plan.combined = !g.split_scale;
    if (n == 0) {
        plan.occurrence_begin.assign(1, 0);
        return plan;
    }
    if (rows == nullptr) throw std::invalid_argument("Dsv41EngramPlan: null rows");

    struct Ref {
        int64_t row;
        uint32_t pos;
    };
    std::vector<Ref> refs(n);
    for (size_t i = 0; i < n; ++i) {
        const int64_t r = rows[i];
        if (r < 0 || (g.num_rows != 0 && (uint64_t)r >= g.num_rows))
            throw std::runtime_error("Fail-closed: Engram row id " + std::to_string(r) + " out of range [0," +
                                     std::to_string(g.num_rows) + ")");
        refs[i] = {r, (uint32_t)i};
    }
    std::sort(refs.begin(), refs.end(), [](const Ref& a, const Ref& b) {
        return a.row != b.row ? a.row < b.row : a.pos < b.pos;
    });
    plan.unique_index.resize(n);
    plan.occurrence_pos.resize(n);
    plan.unique_rows.reserve(n);
    plan.occurrence_begin.reserve(n + 1);
    int64_t last = -1;
    bool have = false;
    uint32_t uid = 0;
    for (size_t i = 0; i < n; ++i) {
        const Ref& r = refs[i];
        if (!have || r.row != last) {
            have = true;
            last = r.row;
            uid = (uint32_t)plan.unique_rows.size();
            plan.unique_rows.push_back(r.row);
            plan.occurrence_begin.push_back((uint32_t)plan.occurrence_pos.size());
        }
        plan.unique_index[r.pos] = uid;
        plan.occurrence_pos.push_back(r.pos);
    }
    plan.occurrence_begin.push_back((uint32_t)plan.occurrence_pos.size());

    const uint64_t combined_stride = g.row_stride ? g.row_stride : (uint64_t)g.row_bytes + g.scale_bytes;
    if (!g.split_scale) {
        detail::engram_build_extents(g, plan.unique_rows, g.file_offset, combined_stride, 0,
                                     (uint64_t)g.row_bytes + g.scale_bytes, plan.payload);
        const uint64_t streams = 1;
        plan.raw_io_ops = (uint64_t)n * streams;
        for (size_t u = 0; u < plan.unique_rows.size(); ++u) {
            const uint64_t occ = (uint64_t)(plan.occurrence_begin[u + 1] - plan.occurrence_begin[u]);
            const uint64_t row_start = g.file_offset + (uint64_t)plan.unique_rows[u] * combined_stride;
            plan.raw_bytes_at_4k += detail::engram_span_4k(row_start, (uint64_t)g.row_bytes + g.scale_bytes) * occ;
        }
    } else {
        detail::engram_build_extents(g, plan.unique_rows, g.file_offset, g.row_bytes, 0, g.row_bytes, plan.payload);
        detail::engram_build_extents(g, plan.unique_rows, g.scale_file_offset, g.scale_bytes, 0, g.scale_bytes,
                                     plan.scale);
        const uint64_t streams = 1 + (g.scale_bytes > 0 ? 1 : 0);
        plan.raw_io_ops = (uint64_t)n * streams;
        for (size_t u = 0; u < plan.unique_rows.size(); ++u) {
            const uint64_t occ = (uint64_t)(plan.occurrence_begin[u + 1] - plan.occurrence_begin[u]);
            const uint64_t pstart = g.file_offset + (uint64_t)plan.unique_rows[u] * g.row_bytes;
            uint64_t bytes = detail::engram_span_4k(pstart, g.row_bytes);
            if (g.scale_bytes > 0) {
                const uint64_t sstart = g.scale_file_offset + (uint64_t)plan.unique_rows[u] * g.scale_bytes;
                bytes += detail::engram_span_4k(sstart, g.scale_bytes);
            }
            plan.raw_bytes_at_4k += bytes * occ;
        }
    }
    plan.actual_bytes = plan.payload.actual_bytes + plan.scale.actual_bytes;
    plan.merged_reads = (uint64_t)plan.payload.extents.size() + (uint64_t)plan.scale.extents.size();
    return plan;
}

// Unsigned row-id overload: Engram row ids are non-negative; values beyond INT64_MAX fail closed.
inline Dsv41EngramPlan dsv41_plan_engram_fetch(const Dsv41EngramGeometry& g, const uint64_t* rows, size_t n) {
    if (n == 0) return dsv41_plan_engram_fetch(g, static_cast<const int64_t*>(nullptr), 0);
    if (rows == nullptr) throw std::invalid_argument("Dsv41EngramPlan: null rows");
    std::vector<int64_t> tmp(n);
    for (size_t i = 0; i < n; ++i) {
        if (rows[i] > (uint64_t)INT64_MAX)
            throw std::runtime_error("Fail-closed: Engram row id exceeds int64 range");
        tmp[i] = (int64_t)rows[i];
    }
    return dsv41_plan_engram_fetch(g, tmp.data(), n);
}

class Dsv41EngramCoalescer {
public:
    explicit Dsv41EngramCoalescer(Dsv41EngramGeometry geom, int threads = 8, bool use_io_uring = true)
        : geom_(geom), executor_(std::max(1, threads), use_io_uring) {
        dsv41_validate_engram_geometry(geom_);
    }
    Dsv41EngramCoalescer(const Dsv41EngramCoalescer&) = delete;
    Dsv41EngramCoalescer& operator=(const Dsv41EngramCoalescer&) = delete;

    const Dsv41EngramGeometry& geometry() const noexcept { return geom_; }
    bool io_uring_active() const noexcept { return executor_.io_uring_active(); }
    size_t slab_bytes() const noexcept { return slab_.size(); }
    const uint8_t* slab_data() const noexcept { return slab_.data(); }
    size_t last_peak_inflight() const noexcept { return executor_.last_peak_inflight(); }

    Dsv41EngramPlan plan(const int64_t* rows, size_t n) const { return dsv41_plan_engram_fetch(geom_, rows, n); }
    Dsv41EngramPlan plan(const uint64_t* rows, size_t n) const { return dsv41_plan_engram_fetch(geom_, rows, n); }

    // Split FP8: payload_fd/scale_fd. Combined LM4: payload_fd is the single table file and scale_fd is ignored.
    // `*_direct` selects the O_DIRECT descriptor; `*_fd_buf` is the buffered fallback (-1 if none).
    Dsv41EngramIoStats fetch(const int64_t* rows, size_t n,
                             int payload_fd, int payload_fd_buf, bool payload_direct,
                             int scale_fd, int scale_fd_buf, bool scale_direct,
                             uint8_t* codes, uint8_t* scales) {
        if (n > 0) {
            if (codes == nullptr && geom_.row_bytes > 0)
                throw std::invalid_argument("Dsv41EngramCoalescer: null codes output");
            if (scales == nullptr && geom_.scale_bytes > 0)
                throw std::invalid_argument("Dsv41EngramCoalescer: null scales output");
        }
        const auto t_all0 = std::chrono::steady_clock::now();
        const Dsv41EngramPlan p = dsv41_plan_engram_fetch(geom_, rows, n);
        Dsv41EngramIoStats st;
        st.raw_rows = p.raw_rows;
        st.unique_rows = (uint64_t)p.unique_rows.size();
        st.merged_reads = p.merged_reads;
        st.raw_io_ops = p.raw_io_ops;
        st.raw_bytes_at_4k = p.raw_bytes_at_4k;
        st.actual_bytes_read = p.actual_bytes;
        st.useful_bytes = (uint64_t)p.unique_rows.size() * ((uint64_t)geom_.row_bytes + geom_.scale_bytes);
        st.io_uring = executor_.io_uring_active();
        if (p.merged_reads > 0)
            st.iops_reduction_x = (double)p.raw_io_ops / (double)p.merged_reads;
        if (p.actual_bytes > 0)
            st.byte_reduction_x = (double)p.raw_bytes_at_4k / (double)p.actual_bytes;
        if (st.useful_bytes > 0)
            st.amplification_x = (double)p.actual_bytes / (double)st.useful_bytes;
        if (n == 0) {
            st.fetch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
            return st;
        }

        const uint64_t combined_stride = geom_.row_stride ? geom_.row_stride : (uint64_t)geom_.row_bytes + geom_.scale_bytes;
        const uint64_t row_bytes = geom_.row_bytes;
        const uint64_t scale_bytes = geom_.scale_bytes;
        const uint64_t align = geom_.align_bytes;

        // One job list for both streams, ordered by first row: the payload and scale extents of the same rows land in
        // the same batch, so both files are read at once.
        struct Job {
            const Dsv41EngramPlan::Extent* e = nullptr;
            bool is_scale = false;
        };
        std::vector<Job> jobs;
        jobs.reserve(p.payload.extents.size() + p.scale.extents.size());
        {
            size_t ip = 0, is = 0;
            const auto& pe = p.payload.extents;
            const auto& se = p.scale.extents;
            while (ip < pe.size() || is < se.size()) {
                const bool take_scale = ip == pe.size() || (is < se.size() && se[is].first_unique < pe[ip].first_unique);
                if (take_scale) jobs.push_back({&se[is++], true});
                else jobs.push_back({&pe[ip++], false});
            }
        }
        constexpr size_t kMaxBatchTasks = 1024;
        constexpr size_t kMaxBatchBytes = 16ull << 20;
        // One reusable aligned slab per coalescer/fetch: the extents of every batch are sliced out of it at
        // alignment multiples instead of posix_memalign/free per extent on every batch.
        uint64_t total_io = 0, max_io = 0;
        for (const Job& job : jobs) {
            const uint64_t io_len = job.e->io_len;
            total_io += io_len;
            if (io_len > max_io) max_io = io_len;
        }
        const uint64_t slab_cap64 = std::min<uint64_t>(total_io, std::max<uint64_t>(kMaxBatchBytes, max_io));
        if (slab_cap64 > 0 && slab_.size() < (size_t)slab_cap64) slab_.reset((size_t)slab_cap64, align);
        std::vector<const uint8_t*> buf_ptrs;
        std::vector<Dsv41ReadTask> tasks;
        for (size_t j0 = 0; j0 < jobs.size();) {
            size_t j1 = j0, batch_bytes = 0;
            while (j1 < jobs.size()) {
                const size_t io_len = (size_t)jobs[j1].e->io_len;
                if (j1 > j0 && (j1 - j0 >= kMaxBatchTasks || batch_bytes + io_len > kMaxBatchBytes)) break;
                batch_bytes += io_len;
                ++j1;
            }
            const size_t nb = j1 - j0;
            buf_ptrs.resize(nb);
            tasks.assign(nb, Dsv41ReadTask{});
            size_t slab_off = 0;
            for (size_t j = 0; j < nb; ++j) {
                const Job& job = jobs[j0 + j];
                uint8_t* dst = slab_.data() + slab_off;
                buf_ptrs[j] = dst;
                slab_off += (size_t)job.e->io_len;
                Dsv41ReadTask& t = tasks[j];
                t.fd = job.is_scale ? scale_fd : payload_fd;
                t.fd_buf = job.is_scale ? scale_fd_buf : payload_fd_buf;
                t.direct = job.is_scale ? scale_direct : payload_direct;
                t.align = (uint32_t)align;
                t.off = job.e->io_start;
                t.len = (size_t)job.e->io_len;
                t.need = (size_t)(job.e->end - job.e->io_start);
                t.dst = dst;
                t.drop_cache = geom_.drop_cache;
            }
            const auto t_r0 = std::chrono::steady_clock::now();
            executor_.run(tasks);
            ++st.read_batches;
            st.read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
            const auto t_s0 = std::chrono::steady_clock::now();
            executor_.parallel_for(nb, [&](size_t j) {
                const Job& job = jobs[j0 + j];
                const Dsv41EngramPlan::Extent& e = *job.e;
                const uint64_t base_off = job.is_scale ? geom_.scale_file_offset : geom_.file_offset;
                const uint64_t stride = job.is_scale ? scale_bytes : (geom_.split_scale ? row_bytes : combined_stride);
                const uint8_t* buf = buf_ptrs[j];
                for (uint32_t u = e.first_unique; u < e.first_unique + e.count; ++u) {
                    const uint64_t row_start = base_off + (uint64_t)p.unique_rows[u] * stride;
                    const uint8_t* src = buf + (row_start - e.io_start);
                    const uint32_t ob = p.occurrence_begin[u];
                    const uint32_t oe = p.occurrence_begin[u + 1];
                    for (uint32_t k = ob; k < oe; ++k) {
                        const uint32_t pos = p.occurrence_pos[k];
                        if (job.is_scale) {
                            std::memcpy(scales + (size_t)pos * scale_bytes, src, (size_t)scale_bytes);
                        } else {
                            std::memcpy(codes + (size_t)pos * row_bytes, src, (size_t)row_bytes);
                            if (!geom_.split_scale && scale_bytes > 0)
                                std::memcpy(scales + (size_t)pos * scale_bytes, src + row_bytes, (size_t)scale_bytes);
                        }
                    }
                }
            });
            st.scatter_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s0).count();
            j0 = j1;
        }
        st.io_uring = executor_.io_uring_active();
        st.fetch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
        return st;
    }

    Dsv41EngramIoStats fetch(const uint64_t* rows, size_t n,
                             int payload_fd, int payload_fd_buf, bool payload_direct,
                             int scale_fd, int scale_fd_buf, bool scale_direct,
                             uint8_t* codes, uint8_t* scales) {
        if (n == 0)
            return fetch(static_cast<const int64_t*>(nullptr), 0, payload_fd, payload_fd_buf, payload_direct,
                         scale_fd, scale_fd_buf, scale_direct, codes, scales);
        if (rows == nullptr) throw std::invalid_argument("Dsv41EngramCoalescer: null rows");
        std::vector<int64_t> tmp(n);
        for (size_t i = 0; i < n; ++i) {
            if (rows[i] > (uint64_t)INT64_MAX)
                throw std::runtime_error("Fail-closed: Engram row id exceeds int64 range");
            tmp[i] = (int64_t)rows[i];
        }
        return fetch(tmp.data(), n, payload_fd, payload_fd_buf, payload_direct, scale_fd, scale_fd_buf,
                     scale_direct, codes, scales);
    }

    // Combined (LM4) convenience: one file, row_bytes payload + scale_bytes scale per row.
    Dsv41EngramIoStats fetch_combined(const int64_t* rows, size_t n, int fd, int fd_buf, bool direct,
                                      uint8_t* codes, uint8_t* scales) {
        if (geom_.split_scale)
            throw std::invalid_argument("Dsv41EngramCoalescer: fetch_combined requires split_scale = false");
        return fetch(rows, n, fd, fd_buf, direct, -1, -1, false, codes, scales);
    }
    Dsv41EngramIoStats fetch_combined(const uint64_t* rows, size_t n, int fd, int fd_buf, bool direct,
                                      uint8_t* codes, uint8_t* scales) {
        if (geom_.split_scale)
            throw std::invalid_argument("Dsv41EngramCoalescer: fetch_combined requires split_scale = false");
        return fetch(rows, n, fd, fd_buf, direct, -1, -1, false, codes, scales);
    }

private:
    Dsv41EngramGeometry geom_;
    Dsv41IoExecutor executor_;
    Dsv41AlignedBuffer slab_;
};

}  // namespace xe2
