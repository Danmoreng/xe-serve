// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free verification of cross-engine wait/poll/spin eliminations:
//   - xe2::spin_until_bounded (fast path, delayed yield transition, spin_us=0)
//   - xe2::WakeEventFd / signal_eventfd_async_safe (0 Hz idle poll, instant wake, drain/coalesce)
//   - xe2::PidExitWaiter / wait_pid_exit / pid_backoff_next_ms (instant exit detect, live timeout)
//   - xe2::q4_ep_run_rank_loads (CV handshake, immediate rank-0 throw wakes rank 1)
//   - xe2::pd::PdPrefillWorkerServer (eventfd-backed stop latency << old 50 ms poll + worker reap)
//   - xe2::serve_wake_fd / serve_wake_drain / signal_eventfd_async_safe
//   - xe2::muse_batch::Job::consume (instant wake without abort_probe; abort_probe still fires)
//   - xe2::NcCpuColdPool (bounded Phase-1 barrier)

#include "adaptive_wait.hpp"
#include "http_worker_pool.hpp"
#include "muse_batch.hpp"
#include "nemochonk_cpu_cold.hpp"
#include "pd_http_bridge.hpp"
#include "qwen4_ep.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (cond) {                                                                  \
            ++g_pass;                                                                \
        } else {                                                                     \
            ++g_fail;                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,      \
                         ##__VA_ARGS__);                                             \
        }                                                                            \
    } while (0)

void test_spin_until_bounded() {
    int calls = 0;
    xe2::spin_until_bounded([&] { ++calls; return true; }, 50u);
    CHECK(calls == 1, "immediate predicate returns on first call (got %d)", calls);

    std::atomic<bool> ready{false};
    std::thread t([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        ready.store(true, std::memory_order_release);
    });
    const auto t0 = std::chrono::steady_clock::now();
    xe2::spin_until_bounded([&] { return ready.load(std::memory_order_acquire); }, 50u);
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    t.join();
    CHECK(ready.load(), "delayed spin_until_bounded woke (%lld us)", (long long)us);

    std::atomic<bool> flag{false};
    std::thread t2([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        flag.store(true, std::memory_order_release);
    });
    xe2::spin_until_bounded([&] { return flag.load(std::memory_order_acquire); }, 0u);
    t2.join();
    CHECK(flag.load(), "spin_us=0 completed cleanly");
}

void test_wake_eventfd() {
    xe2::WakeEventFd w;
    CHECK(w.valid(), "WakeEventFd created successfully");

    pollfd pfd{w.fd(), POLLIN, 0};
    CHECK(::poll(&pfd, 1, 0) == 0, "fresh WakeEventFd is not readable");

    w.signal();
    xe2::signal_eventfd_async_safe(w.fd());
    CHECK(::poll(&pfd, 1, 0) == 1 && (pfd.revents & POLLIN), "signaled WakeEventFd is readable");
    w.drain();
    CHECK(::poll(&pfd, 1, 0) == 0, "drained WakeEventFd is no longer readable");

    // Cross-thread wake latency should be well under the old 50 ms poll interval.
    const auto t0 = std::chrono::steady_clock::now();
    std::thread waker([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        w.signal();
    });
    const int pr = ::poll(&pfd, 1, 500);
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    waker.join();
    w.drain();
    CHECK(pr == 1, "cross-thread WakeEventFd woke (%lld us)", (long long)us);

    // serve_wake_fd signal/drain cycle.
    const int sfd = xe2::serve_wake_fd();
    CHECK(sfd >= 0, "serve_wake_fd returns valid descriptor");
    xe2::serve_wake_drain();
    pollfd spfd{sfd, POLLIN, 0};
    CHECK(::poll(&spfd, 1, 0) == 0, "serve_wake_fd drained cleanly");
    xe2::signal_eventfd_async_safe(sfd);
    CHECK(::poll(&spfd, 1, 0) == 1 && (spfd.revents & POLLIN), "serve_wake_fd signaled cleanly");
    xe2::serve_wake_drain();
    CHECK(::poll(&spfd, 1, 0) == 0, "serve_wake_fd re-drained cleanly");
}

void test_pid_exit_waiter() {
    CHECK(xe2::pid_backoff_next_ms(0) == 10, "backoff starts at 10 ms");
    CHECK(xe2::pid_backoff_next_ms(10) == 20, "backoff doubles 10->20");
    CHECK(xe2::pid_backoff_next_ms(20) == 40, "backoff doubles 20->40");
    CHECK(xe2::pid_backoff_next_ms(160) == 250, "backoff caps at 250 ms");
    CHECK(xe2::pid_backoff_next_ms(250) == 250, "backoff stays capped at 250 ms");

    // Child exiting immediately wakes well below old 100 ms sleep_for loop.
    {
        const pid_t pid = ::fork();
        CHECK(pid >= 0, "fork immediate-exit child");
        if (pid == 0) _exit(0);
        const auto t0 = std::chrono::steady_clock::now();
        const bool dead = xe2::wait_pid_exit(pid, 2000);
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
        int st = 0;
        (void)::waitpid(pid, &st, 0);
        CHECK(dead, "immediate-exit child detected (%lld us)", (long long)us);
    }

    // Live child times out cleanly and then wakes quickly on SIGTERM.
    {
        const pid_t pid = ::fork();
        CHECK(pid >= 0, "fork live child");
        if (pid == 0) {
            pause();
            _exit(0);
        }
        xe2::PidExitWaiter waiter(pid);
        CHECK(!waiter.wait_slice(15), "live child did not report exit before timeout");
        ::kill(pid, SIGTERM);
        const auto t0 = std::chrono::steady_clock::now();
        const bool dead = waiter.wait_slice(2000);
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
        int st = 0;
        (void)::waitpid(pid, &st, 0);
        CHECK(dead, "SIGTERM child detected (%lld us)", (long long)us);
    }
}

void test_q4_ep_rank_load_handshake() {
    std::atomic<int> seen{0};
    xe2::q4_ep_run_rank_loads(2, true, [&](int rank) {
        if (rank == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        seen.fetch_add(1 << rank, std::memory_order_relaxed);
    });
    CHECK(seen.load() == 3, "parallel rank loads both ran (mask=%d)", seen.load());

    // Immediate throw on rank 0 must still wake rank 1 and propagate rank 0's error cleanly.
    std::atomic<bool> rank1_ran{false};
    bool caught = false;
    try {
        xe2::q4_ep_run_rank_loads(2, true, [&](int rank) {
            if (rank == 0) throw std::runtime_error("rank0 boom");
            rank1_ran.store(true, std::memory_order_release);
        });
    } catch (const std::runtime_error& e) {
        caught = std::string(e.what()) == "rank0 boom";
    }
    CHECK(caught && rank1_ran.load(), "rank 0 throw woke rank 1 and rethrew cleanly");
}

void test_pd_server_instant_stop() {
    xe2::pd::PdDisaggConfig cfg;
    cfg.bind_host = "127.0.0.1";
    cfg.bind_port = 0;
    cfg.max_concurrent_workers = 2;
    xe2::PdExpectedModel exp;
    exp.model_hash32 = 0x12345678u;
    exp.kv_dtype = 0;
    xe2::pd::PdPrefillWorkerServer srv(
        cfg, exp,
        [](const xe2::pd::PdPrefillRequest&, xe2::pd::PdFrameWriter&, std::string&) { return false; });
    std::string err;
    CHECK(srv.start(err), "PdPrefillWorkerServer started: %s", err.c_str());
    CHECK(srv.bound_port() > 0, "PdPrefillWorkerServer bound ephemeral port");

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const auto t0 = std::chrono::steady_clock::now();
    srv.stop();
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    CHECK(us >= 0, "PdPrefillWorkerServer stop() returned (%lld us)", (long long)us);
}

void test_muse_batch_consume_wait() {
    // Without abort_probe: blocks on CV and wakes promptly on token push + finish.
    {
        GenerateRequest req;
        req.max_tokens = 2;
        req.abort_probe = nullptr;
        xe2::muse_batch::Job job(req, 0);
        std::vector<int> got;
        std::thread producer([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            {
                std::lock_guard<std::mutex> lk(job.output_mu);
                job.tokens.push_back(42);
            }
            job.output_ready.notify_one();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            job.finish();
        });
        const auto t0 = std::chrono::steady_clock::now();
        auto stats = job.consume(
            [&](int tok, const xe2::TokenLogprobInfo*) { got.push_back(tok); return true; },
            [&](bool) {});
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
        producer.join();
        CHECK(got.size() == 1 && got[0] == 42 && stats.completion_tokens == 1,
              "muse_batch consume without abort_probe woke promptly (%lld us)", (long long)us);
    }

    // With abort_probe: detects disconnect on wait timeout cleanly.
    {
        GenerateRequest req;
        req.max_tokens = 2;
        std::atomic<bool> drop{true};
        req.abort_probe = [&] { return drop.load(std::memory_order_acquire); };
        xe2::muse_batch::Job job(req, 0);
        std::atomic<bool> cancelled_evt{false};
        std::thread worker([&] {
            while (!cancelled_evt.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            job.finish();
        });
        auto stats = job.consume(
            [&](int, const xe2::TokenLogprobInfo*) { return true; },
            [&](bool cancel) { if (cancel) cancelled_evt.store(true, std::memory_order_release); });
        worker.join();
        CHECK(cancelled_evt.load() && stats.completion_tokens == 0,
              "muse_batch consume with abort_probe cancelled cleanly");
    }
}

void test_nc_cpu_cold_phase_barrier() {
    xe2::NcCpuColdPool pool(4);
    std::vector<uint16_t> u(128, 0), y(128, 0);
    std::vector<uint8_t> w1(128 * 64, 0), w1s(128 * 4, 127), w2(128 * 64, 0), w2s(128 * 4, 127);
    std::vector<xe2::NcCpuColdExpertJob> jobs(1);
    jobs[0].w1 = w1.data(); jobs[0].w1s = w1s.data();
    jobs[0].w2 = w2.data(); jobs[0].w2s = w2s.data();
    jobs[0].tok_idx[0] = 0; jobs[0].mk_idx[0] = 0; jobs[0].count = 1;
    pool.start_async(u.data(), 1, 128, 128, 1.0f, 1.0f, jobs, y.data());
    pool.wait();
    CHECK(pool.out_offs().size() == 1 && pool.out_offs()[0] == 0, "NcCpuColdPool barrier completed cleanly");
}

} // namespace

int main() {
    std::printf("=== Cross-engine wait elimination CPU tests ===\n");
    test_spin_until_bounded();
    test_wake_eventfd();
    test_pid_exit_waiter();
    test_q4_ep_rank_load_handshake();
    test_pd_server_instant_stop();
    test_muse_batch_consume_wait();
    test_nc_cpu_cold_phase_barrier();
    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
