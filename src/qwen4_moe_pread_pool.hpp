// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "platform_compat.hpp"
// Blocking pread worker pool of the routed-expert tiers (fallback of the io_uring backend). Pure host code.
#include "qwen4_moe_iouring_policy.hpp"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace xe2 {

constexpr size_t kMoeIoAlign = 4096;
inline size_t moe_align_up(size_t v, size_t a = kMoeIoAlign) { return (v + a - 1) / a * a; }

// A fixed set of worker threads that run preads (and the bounce memcpy). Workers never touch Level Zero.
class MoePreadPool {
public:
    using Job = MoeReadJobDesc;
    explicit MoePreadPool(int threads) {
        for (int i = 0; i < threads; ++i) {
            try { workers_.emplace_back([this] { loop(); }); } catch (...) {
                { std::lock_guard<std::mutex> g(m_); stop_ = true; }
                cv_.notify_all();
                for (auto& t : workers_) if (t.joinable()) t.join();
                throw;
            }
        }
    }
    ~MoePreadPool() {
        drain_noexcept();
        { std::lock_guard<std::mutex> g(m_); stop_ = true; }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    MoePreadPool(const MoePreadPool&) = delete;
    MoePreadPool& operator=(const MoePreadPool&) = delete;

    // Starts a batch and returns immediately. `jobs` must stay valid until wait() or drain_noexcept().
    void start(const Job* jobs, size_t n_jobs) {
        if (n_jobs == 0) return;
        if (jobs == nullptr) throw std::invalid_argument("MoePreadPool::start: null jobs");
        {
            std::lock_guard<std::mutex> g(m_);
            if (active_) throw std::logic_error("MoePreadPool::start: previous batch still active");
            jobs_ = jobs;
            n_jobs_ = n_jobs;
            next_ = 0;
            pending_ = n_jobs;
            active_ = true;
            error_.clear();
        }
        cv_.notify_all();
    }
    void wait() {
        std::string err;
        {
            std::unique_lock<std::mutex> lk(m_);
            if (!active_) return;
            done_cv_.wait(lk, [this] { return pending_ == 0; });
            jobs_ = nullptr;
            n_jobs_ = 0;
            active_ = false;
            err = std::move(error_);
            error_.clear();
        }
        if (!err.empty()) throw std::runtime_error(err);
    }
    void drain_noexcept() noexcept {
        std::unique_lock<std::mutex> lk(m_);
        if (!active_) return;
        done_cv_.wait(lk, [this] { return pending_ == 0; });
        jobs_ = nullptr;
        n_jobs_ = 0;
        active_ = false;
        error_.clear();
    }
    void run(const Job* jobs, size_t n_jobs) {
        start(jobs, n_jobs);
        wait();
    }
    void run(const std::vector<Job>& jobs) { run(jobs.data(), jobs.size()); }

    struct Bounce {
        void* p = nullptr; size_t cap = 0;
        ~Bounce() { xe_aligned_free(p); }
        uint8_t* get(size_t n) {
            if (n > cap) { xe_aligned_free(p); p = nullptr; if (posix_memalign(&p, kMoeIoAlign, n) != 0) throw std::runtime_error("posix_memalign failed"); cap = n; }
            return static_cast<uint8_t*>(p);
        }
    };
    static void do_job(const Job& j, Bounce& b) {
        if (j.need == 0) return;
        uint8_t* target = j.dst ? j.dst : b.get(j.len);
        const size_t min_bytes = j.skew + j.need;
        size_t got = 0;
        bool fallback_buf = false;
        // Stop as soon as the requested expert bytes are present. The aligned tail beyond them may end in the
        // final partial file block; a second O_DIRECT pread of that unaligned remainder fails with EINVAL.
        while (got < min_bytes) {
            if (j.direct && got > 0 && ((got % kMoeIoAlign) != 0 || ((j.len - got) % kMoeIoAlign) != 0)) {
                if (j.fd_buf >= 0) fallback_buf = true;
                break;
            }
            const ssize_t n = ::pread(j.fd, target + got, j.len - got, (off_t)(j.off + got));
            if (n < 0) {
                if (errno == EINTR) continue;
                // EFAULT: the kernel could not pin this driver memory for O_DIRECT. A buffered read copies instead.
                if (j.direct && (errno == EINVAL || errno == EFAULT) && j.fd_buf >= 0) { fallback_buf = true; break; }
                throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
            }
            if (n == 0) break;   // EOF: the aligned superset may run past the end of the last tensor
            got += (size_t)n;
        }
        if (fallback_buf) {
            const size_t start = std::max(got, j.skew);
            size_t pos = start;
            while (pos < min_bytes) {
                const ssize_t n = ::pread(j.fd_buf, target + pos, min_bytes - pos, (off_t)(j.off + pos));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
                }
                if (n == 0) break;
                pos += (size_t)n;
            }
            if (pos > start) ::posix_fadvise(j.fd_buf, (off_t)(j.off + start), (off_t)(pos - start), POSIX_FADV_DONTNEED);
            got = pos;
        }
        if (got < min_bytes) throw std::runtime_error("short pread: got " + std::to_string(got) + " of " + std::to_string(min_bytes) + " bytes");
        if (!j.dst) std::memcpy(j.land_aligned ? j.copy_to : j.copy_to + j.skew, target + j.skew, j.need);
        if (j.drop_cache) ::posix_fadvise(j.fd, (off_t)j.off, (off_t)j.len, POSIX_FADV_DONTNEED);
    }

private:
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    const Job* jobs_ = nullptr;
    size_t n_jobs_ = 0;
    size_t next_ = 0, pending_ = 0;
    bool active_ = false;
    bool stop_ = false;
    std::string error_;

    void loop() {
        Bounce bounce;
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [this] { return stop_ || (active_ && jobs_ != nullptr && next_ < n_jobs_); });
            if (stop_) return;
            const Job j = jobs_[next_++];   // by value: wait() may release the batch while this job still runs
            lk.unlock();
            std::string err;
            try { do_job(j, bounce); } catch (const std::exception& ex) { err = ex.what(); }
            lk.lock();
            if (!err.empty() && error_.empty()) error_ = err;
            if (--pending_ == 0) done_cv_.notify_all();
        }
    }
};

}  // namespace xe2
