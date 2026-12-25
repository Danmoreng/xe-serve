// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "adaptive_wait.hpp"
#include "platform_compat.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <stdexcept>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <cerrno>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace xe2 {

inline std::atomic<int> serve_stop{0};
static_assert(std::atomic<int>::is_always_lock_free);
inline std::atomic<int> serve_wake_eventfd{-1};
static_assert(std::atomic<int>::is_always_lock_free);
// Process-lifetime eventfd: never closed while signal handlers are installed, avoiding close/write races.
inline int serve_wake_fd() noexcept {
    int fd = serve_wake_eventfd.load(std::memory_order_acquire);
    if (fd >= 0) return fd;
    static WakeEventFd s_wake;
    fd = s_wake.fd();
    if (fd >= 0) serve_wake_eventfd.store(fd, std::memory_order_release);
    return fd;
}
inline void serve_wake_drain() noexcept {
    const int fd = serve_wake_eventfd.load(std::memory_order_relaxed);
    if (fd < 0) return;
    uint64_t v = 0;
    while (::read(fd, &v, sizeof(v)) == static_cast<ssize_t>(sizeof(v))) {}
}
inline bool serve_stop_requested() noexcept {
    return serve_stop.load(std::memory_order_relaxed) != 0;
}
inline void serve_signal(int sig) noexcept {
    // First signal requests graceful cancellation of all in-flight generations (#266);
    // a second signal restores the default disposition and exits immediately.
    if (serve_stop.exchange(1, std::memory_order_relaxed) != 0) {
        ::signal(sig, SIG_DFL);
        ::raise(sig);
        return;
    }
    signal_eventfd_async_safe(serve_wake_eventfd.load(std::memory_order_relaxed));
}
inline void install_serve_signals() {
    (void)serve_wake_fd();
    if (::signal(SIGINT, serve_signal) == SIG_ERR || ::signal(SIGTERM, serve_signal) == SIG_ERR)
        throw std::runtime_error("failed to install serve signal handlers");
}

inline bool peer_disconnected(int fd) {
    constexpr short gone = POLLRDHUP | POLLHUP | POLLERR | POLLNVAL;
    pollfd pfd{fd, gone, 0};
    return ::poll(&pfd, 1, 0) > 0 && (pfd.revents & gone);
}

template <class Stop>
bool wait_keepalive(int fd, const Stop& stop, double idle_seconds = 15.0) {
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + duration_cast<steady_clock::duration>(duration<double>(idle_seconds));
    while (!stop() && steady_clock::now() < deadline) {
        pollfd pfd{fd, POLLIN | POLLRDHUP, 0};
        const int ready = ::poll(&pfd, 1, 200);
        if (ready > 0) return (pfd.revents & POLLIN) != 0;
        if (ready < 0 && errno != EINTR) return false;
    }
    return false;
}

// Target of the GET request waiting on fd, without its query string and without consuming a byte. Empty when the
// peer has not sent "GET <target> " within wait_seconds, sent something else, or left.
template <class Stop>
std::string peek_get_target(int fd, const Stop& stop, double wait_seconds = 0.25) {
    using namespace std::chrono;
    constexpr std::string_view get = "GET ";
    const auto deadline = steady_clock::now() + duration_cast<steady_clock::duration>(duration<double>(wait_seconds));
    char buf[256];
    ssize_t seen = 0;
    for (;;) {
        // Poll before every read: Windows has no MSG_DONTWAIT, so a read on an empty socket would block there.
        pollfd pfd{fd, POLLIN | POLLRDHUP, 0};
        const int ready = ::poll(&pfd, 1, 50);
        if (ready < 0 && errno != EINTR) return {};
        if (ready > 0) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), MSG_PEEK | MSG_DONTWAIT);
            if (n == 0) return {};
            if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return {};
            if (n > 0) {
                const std::string_view head(buf, static_cast<size_t>(n));
                if (head.substr(0, get.size()) != get.substr(0, head.size())) return {};
                if (head.size() > get.size()) {
                    const size_t end = head.find_first_of(" \r\n", get.size());
                    if (end != std::string_view::npos) {
                        if (head[end] != ' ') return {};
                        const std::string_view target = head.substr(get.size(), end - get.size());
                        return std::string(target.substr(0, target.find('?')));
                    }
                    if (head.size() == sizeof(buf)) return {};
                }
            }
            // A partial line is readable all the time: wait for the rest on the hang-up event alone, without spinning.
            if (n <= 0 || n == seen) {
                pollfd gone{fd, POLLRDHUP, 0};
                if (::poll(&gone, 1, 5) > 0) return {};
            }
            if (n > 0) seen = n;
        }
        if (stop() || steady_clock::now() >= deadline) return {};
    }
}

class HttpWorkerPool {
    using Handle = std::function<void(int)>;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<int> pending_;
    std::set<int> active_;
    std::vector<std::thread> threads_;
    Handle handle_;
    size_t max_pending_;
    bool stopping_ = false;

    void run() {
        for (;;) {
            int fd;
            {
                std::unique_lock lock(mu_);
                cv_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
                if (stopping_) return;
                fd = pending_.front();
                pending_.pop_front();
                active_.insert(fd);
            }
            try { handle_(fd); } catch (...) {}
            {
                std::lock_guard lock(mu_);
                active_.erase(fd);
                xe_close_socket(fd);
            }
        }
    }

public:
    HttpWorkerPool(size_t workers, size_t max_pending, Handle handle)
        : handle_(std::move(handle)), max_pending_(max_pending) {
        try {
            threads_.reserve(workers);
            for (size_t i = 0; i < workers; ++i) threads_.emplace_back([this] { run(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    HttpWorkerPool(const HttpWorkerPool&) = delete;
    HttpWorkerPool& operator=(const HttpWorkerPool&) = delete;
    ~HttpWorkerPool() { stop(); }

    // Ownership transfers to the pool on success only. Capacity is workers + max_pending connections in total, so a
    // descriptor that a free worker has not dequeued yet (thread not scheduled) does not count against the queue.
    bool enqueue(int fd) {
        {
            std::lock_guard lock(mu_);
            if (stopping_ || pending_.size() + active_.size() >= threads_.size() + max_pending_) return false;
            pending_.push_back(fd);
        }
        cv_.notify_one();
        return true;
    }

    // No worker is free for a new connection: it would wait in the queue.
    bool saturated() {
        std::lock_guard lock(mu_);
        return pending_.size() + active_.size() >= threads_.size();
    }

    void stop() {
        {
            std::lock_guard lock(mu_);
            stopping_ = true;
            for (int fd : pending_) xe_close_socket(fd);
            pending_.clear();
            for (int fd : active_) ::shutdown(fd, SHUT_RDWR);
        }
        cv_.notify_all();
        for (auto& worker : threads_) if (worker.joinable()) worker.join();
    }
};

class GpuRequestGate {
    struct Waiter {
        std::condition_variable cv;
        bool granted = false;
        bool abandoned = false;
    };

    mutable std::mutex mu_;
    std::deque<Waiter*> waiters_;
    bool active_ = false;
    bool stopped_ = false;

    void grant_next_locked() {
        if (active_ || stopped_) return;
        while (!waiters_.empty()) {
            Waiter* waiter = waiters_.front();
            waiters_.pop_front();
            if (waiter->abandoned) continue;
            waiter->granted = true;
            active_ = true;
            waiter->cv.notify_one();
            return;
        }
    }

    void erase_waiter_locked(Waiter* waiter) {
        for (auto it = waiters_.begin(); it != waiters_.end(); ++it) {
            if (*it == waiter) {
                waiter->abandoned = true;
                waiters_.erase(it);
                return;
            }
        }
    }

public:
    class Lease {
        GpuRequestGate* owner_ = nullptr;
    public:
        template <class Stop>
        Lease(GpuRequestGate& gate, bool serialize, int fd, const Stop& stop) {
            if (!serialize) {
                std::lock_guard lock(gate.mu_);
                allowed = !gate.stopped_ && !stop() && !peer_disconnected(fd);
                return;
            }
            std::unique_lock lock(gate.mu_);
            if (gate.stopped_ || stop() || peer_disconnected(fd)) return;
            if (!gate.active_ && gate.waiters_.empty()) {
                gate.active_ = true;
                owner_ = &gate;
                allowed = true;
                return;
            }
            Waiter waiter;
            gate.waiters_.push_back(&waiter);
            for (;;) {
                if (gate.stopped_) {
                    gate.erase_waiter_locked(&waiter);
                    return;
                }
                if (waiter.granted) {
                    if (!stop() && !peer_disconnected(fd)) {
                        owner_ = &gate;
                        allowed = true;
                    } else {
                        // A disconnected or cancelled request never occupies the GPU slot; hand the turn on immediately.
                        gate.active_ = false;
                        gate.grant_next_locked();
                    }
                    return;
                }
                // Poll while queued so a disconnected streaming client is dropped from the FIFO without waiting
                // for the active request to finish.
                waiter.cv.wait_for(lock, std::chrono::milliseconds(20));
                if (waiter.granted || gate.stopped_) continue;
                if (stop() || peer_disconnected(fd)) {
                    gate.erase_waiter_locked(&waiter);
                    return;
                }
            }
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() {
            if (!owner_) return;
            std::lock_guard lock(owner_->mu_);
            owner_->active_ = false;
            owner_->grant_next_locked();
        }
        bool allowed = false;
    };

    void shutdown() {
        std::lock_guard lock(mu_);
        stopped_ = true;
        for (Waiter* waiter : waiters_) {
            waiter->abandoned = true;
            waiter->cv.notify_one();
        }
        waiters_.clear();
    }

    size_t waiting() const {
        std::lock_guard lock(mu_);
        return waiters_.size();
    }
};

} // namespace xe2
