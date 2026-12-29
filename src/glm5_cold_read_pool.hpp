// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace xe2 {

// Fixed worker threads for NVMe cold reads. Created once per engine; run() hands out indices 0..n-1 to the
// workers and blocks until every task finished (or one threw: the rest are skipped and the first error is
// rethrown). Workers never touch Level Zero. One caller at a time.
class ColdReadPool {
public:
    explicit ColdReadPool(size_t threads) {
        workers_.reserve(threads);
        for (size_t i = 0; i < threads; ++i) workers_.emplace_back([this] { loop(); });
    }
    ~ColdReadPool() {
        {
            std::lock_guard<std::mutex> g(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    ColdReadPool(const ColdReadPool&) = delete;
    ColdReadPool& operator=(const ColdReadPool&) = delete;

    void run(size_t n, const std::function<void(size_t)>& fn) {
        if (n == 0) return;
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(m_);
            fn_ = &fn;
            n_ = n;
            next_ = 0;
            pending_ = n;
            error_ = nullptr;
            cv_.notify_all();
            done_cv_.wait(lk, [this] { return pending_ == 0; });
            fn_ = nullptr;
            n_ = 0;
            err = std::exchange(error_, nullptr);
        }
        if (err) std::rethrow_exception(err);
    }

private:
    void loop() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [this] { return stop_ || next_ < n_; });
            if (stop_) return;
            const size_t i = next_++;
            const std::function<void(size_t)>* fn = fn_;
            lk.unlock();
            std::exception_ptr err;
            try {
                (*fn)(i);
            } catch (...) {
                err = std::current_exception();
            }
            lk.lock();
            if (err) {
                if (!error_) error_ = err;
                pending_ -= (n_ - next_);  // tasks that will never start
                next_ = n_;
            }
            if (--pending_ == 0) done_cv_.notify_all();
        }
    }

    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(size_t)>* fn_ = nullptr;
    size_t n_ = 0, next_ = 0, pending_ = 0;
    std::exception_ptr error_;
    bool stop_ = false;
};

// RAII O_DIRECT shard-fd table for 4 KiB zero-pad XeFITQ v4.1 cold expert reads (eliminates the
// buffered page-cache roof on NVMe slabs while falling back cleanly if the filesystem rejects O_DIRECT).
class Glm5DirectSlabReader {
public:
    static constexpr uint64_t kAlign = 4096ULL;

    Glm5DirectSlabReader() = default;
    ~Glm5DirectSlabReader() { close_all(); }
    Glm5DirectSlabReader(const Glm5DirectSlabReader&) = delete;
    Glm5DirectSlabReader& operator=(const Glm5DirectSlabReader&) = delete;

    void open_shards(const std::vector<std::string>& paths) {
        close_all();
        fds_.reserve(paths.size());
        direct_ok_.reserve(paths.size());
        for (const auto& p : paths) {
#ifdef O_DIRECT
            int fd = ::open(p.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (fd >= 0) {
                fds_.push_back(fd);
                direct_ok_.push_back(true);
                continue;
            }
#endif
            int fd_buf = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd_buf < 0) {
                close_all();
                throw std::runtime_error("Glm5DirectSlabReader: cannot open shard " + p);
            }
            fds_.push_back(fd_buf);
            direct_ok_.push_back(false);
        }
    }

    void close_all() noexcept {
        for (int fd : fds_) {
            if (fd >= 0) ::close(fd);
        }
        fds_.clear();
        direct_ok_.clear();
    }

    bool empty() const noexcept { return fds_.empty(); }
    int fd_for(uint32_t file_idx) const noexcept {
        return (file_idx < fds_.size()) ? fds_[file_idx] : -1;
    }
    bool is_direct(uint32_t file_idx) const noexcept {
        return (file_idx < direct_ok_.size()) && direct_ok_[file_idx];
    }
    bool can_read_direct(uint32_t file_idx, uint64_t file_off, const void* dst, uint64_t bytes) const noexcept {
        if (!is_direct(file_idx) || bytes == 0) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
        return (file_off % kAlign) == 0 && (addr % kAlign) == 0 && (bytes % kAlign) == 0;
    }

    // Blocking aligned pread for ColdReadPool worker threads; throws on short read or I/O error.
    void pread_exact(uint32_t file_idx, uint64_t file_off, uint8_t* dst, uint64_t bytes) const {
        const int fd = fd_for(file_idx);
        if (fd < 0) throw std::runtime_error("Glm5DirectSlabReader: invalid shard index");
        uint64_t done = 0;
        while (done < bytes) {
            const ssize_t r = ::pread(fd, dst + done, static_cast<size_t>(bytes - done),
                                      static_cast<off_t>(file_off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("Glm5DirectSlabReader: pread failed (errno=" + std::to_string(errno) + ")");
            }
            if (r == 0) throw std::runtime_error("Glm5DirectSlabReader: unexpected EOF during cold expert read");
            done += static_cast<uint64_t>(r);
        }
    }

private:
    std::vector<int> fds_;
    std::vector<bool> direct_ok_;
};

} // namespace xe2
