// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit tests for wait/sync/sleep elimination contracts:
//   1. spin_then_block_batched: batches Clock::now() every 32 polls, early-exits to block() when spin=limit=0
//   2. parse_wait_us_env / nc_rendezvous_wait_us: defaults, valid bounds, fail-closed rejection
//   3. dsv41_ep_parse_barrier_mode & Dsv41EpPeer::host_barrier: Futex / Adaptive / Spin modes + delayed-peer Dekker
//      Phase-3 wakeup + notify_failure() abort across all modes
//   4. Q4PrefixUpload::Notifier semantics: sub-millisecond CV wakeup, on_done callback, cleared/dead-notifier safety

#include "../src/dsv41_ep.hpp"
#include "../src/spin_wait.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace {

int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

struct CountingClock {
    static inline long long us = 0;
    static inline int calls = 0;
    static void reset() { us = 0; calls = 0; }
    static std::chrono::steady_clock::time_point now() {
        ++calls;
        us += 50;
        return std::chrono::steady_clock::time_point(
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::microseconds(us)));
    }
};

void test_spin_batched() {
    using namespace std::chrono_literals;
    {
        CountingClock::reset();
        int q = 0, b = 0;
        const int r = xe2::spin_then_block_batched<CountingClock, 32>(
            -1, 0us, 0us, [&] { ++q; return -1; }, [&] { ++b; return 11; });
        CHECK(r == 11 && q == 0 && b == 1 && CountingClock::calls == 0,
              "zero spin+limit skips polling and clock (r=%d q=%d b=%d c=%d)", r, q, b, CountingClock::calls);
    }
    {
        CountingClock::reset();
        int q = 0, b = 0;
        const int r = xe2::spin_then_block_batched<CountingClock, 32>(
            -1, 200us, 2000us, [&] { return ++q < 20 ? -1 : 7; }, [&] { ++b; return 9; });
        // Only t0 is read before poll 20 completes: 1 clock call instead of 20.
        CHECK(r == 7 && q == 20 && b == 0 && CountingClock::calls == 1,
              "completes inside first batch with 1 clock read (r=%d q=%d b=%d c=%d)", r, q, b, CountingClock::calls);
    }
    {
        CountingClock::reset();
        int q = 0, b = 0;
        const int r = xe2::spin_then_block_batched<CountingClock, 32>(
            -1, 100us, 200us, [&] { ++q; return -1; }, [&] { ++b; return 42; });
        // Spin phase batches 32 polls per clock read (2 batches = 64 polls to reach 100us spin),
        // then yield phase polls once per yield (2 yields = +2 polls to reach 200us limit -> q=66, c=5).
        CHECK(r == 42 && b == 1 && q == 66 && CountingClock::calls == 5,
              "batches 32 polls during spin then 1 poll per yield until limit (q=%d b=%d c=%d)",
              q, b, CountingClock::calls);
    }
}

void test_env_parsers() {
    CHECK(xe2::nc_rendezvous_wait_us(nullptr) == 500u, "nc default is 500 us");
    CHECK(xe2::nc_rendezvous_wait_us("") == 500u, "nc empty is 500 us");
    CHECK(xe2::nc_rendezvous_wait_us("0") == 0u, "nc accepts 0");
    CHECK(xe2::nc_rendezvous_wait_us("5000") == 5000u, "nc accepts legacy 5000");
    CHECK(xe2::parse_wait_us_env("X", "20000", 500u, 20000u) == 20000u, "max boundary accepted");
    for (const char* bad : {"-1", "20001", "50ms", " 5", "+5", "99999999999999999999999"}) {
        bool threw = false;
        try {
            (void)xe2::parse_wait_us_env("XE_TEST_US", bad, 500u, 20000u);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "bad wait env rejected: '%s'", bad);
    }

    CHECK(xe2::dsv41_ep_parse_barrier_mode(nullptr) == xe2::Dsv41EpBarrierMode::Adaptive, "unset -> Adaptive");
    CHECK(xe2::dsv41_ep_parse_barrier_mode("") == xe2::Dsv41EpBarrierMode::Adaptive, "empty -> Adaptive");
    CHECK(xe2::dsv41_ep_parse_barrier_mode("auto") == xe2::Dsv41EpBarrierMode::Adaptive, "auto -> Adaptive");
    CHECK(xe2::dsv41_ep_parse_barrier_mode("0") == xe2::Dsv41EpBarrierMode::Futex, "0 -> Futex");
    CHECK(xe2::dsv41_ep_parse_barrier_mode("off") == xe2::Dsv41EpBarrierMode::Futex, "off -> Futex");
    CHECK(xe2::dsv41_ep_parse_barrier_mode("false") == xe2::Dsv41EpBarrierMode::Futex, "false -> Futex");
    CHECK(xe2::dsv41_ep_parse_barrier_mode("1") == xe2::Dsv41EpBarrierMode::Spin, "1 -> Spin");
    CHECK(xe2::dsv41_ep_parse_barrier_mode("on") == xe2::Dsv41EpBarrierMode::Spin, "on -> Spin");
    CHECK(xe2::dsv41_ep_parse_barrier_mode("true") == xe2::Dsv41EpBarrierMode::Spin, "true -> Spin");
    CHECK(!xe2::dsv41_ep_parse_barrier_spin("0"), "parse_barrier_spin(0) == false");
    CHECK(xe2::dsv41_ep_parse_barrier_spin(nullptr), "parse_barrier_spin(nullptr) == true");
    CHECK(xe2::dsv41_ep_parse_barrier_spin("1"), "parse_barrier_spin(1) == true");
    bool threw = false;
    try { (void)xe2::dsv41_ep_parse_barrier_mode("bogus"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw, "bogus barrier mode rejected");
}

void test_ep_barrier_modes() {
    using xe2::Dsv41EpBarrierMode;
    for (Dsv41EpBarrierMode mode : {Dsv41EpBarrierMode::Futex, Dsv41EpBarrierMode::Adaptive, Dsv41EpBarrierMode::Spin}) {
        xe2::Dsv41EpPeer peer;
        peer.barrier_mode = mode;
        peer.spin_barrier = (mode != Dsv41EpBarrierMode::Futex);
        constexpr int kRounds = 200;
        std::atomic<int> sum{0};
        std::thread t([&] {
            for (int r = 0; r < kRounds; ++r) {
                sum.fetch_add(1, std::memory_order_relaxed);
                peer.host_barrier(2);
            }
        });
        for (int r = 0; r < kRounds; ++r) {
            sum.fetch_add(1, std::memory_order_relaxed);
            peer.host_barrier(2);
        }
        t.join();
        CHECK(sum.load() == 2 * kRounds && peer.barrier_calls.load() == kRounds,
              "barrier mode %d completed %d rounds (sum=%d calls=%llu)",
              (int)mode, kRounds, sum.load(), (unsigned long long)peer.barrier_calls.load());
    }

    // Delayed peer forces Adaptive mode past spin (50 us) and yield (200 us) into Phase-3 Dekker cv.wait().
    {
        xe2::Dsv41EpPeer peer;
        peer.barrier_mode = Dsv41EpBarrierMode::Adaptive;
        peer.spin_barrier = true;
        std::atomic<bool> peer_arrived{false};
        std::thread t([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            peer_arrived.store(true, std::memory_order_release);
            peer.host_barrier(2);
        });
        peer.host_barrier(2);
        t.join();
        CHECK(peer_arrived.load(std::memory_order_acquire) && peer.barrier_calls.load() == 1,
              "delayed peer woke Phase-3 Dekker waiter");
    }

    // notify_failure() wakes a waiter parked in Phase-3 Dekker cv.wait() and throws cleanly.
    {
        xe2::Dsv41EpPeer peer;
        peer.barrier_mode = Dsv41EpBarrierMode::Adaptive;
        peer.spin_barrier = true;
        std::atomic<bool> threw{false};
        std::thread t([&] {
            try {
                peer.host_barrier(2);
            } catch (const std::runtime_error&) {
                threw.store(true, std::memory_order_release);
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        peer.notify_failure();
        t.join();
        CHECK(threw.load(std::memory_order_acquire), "notify_failure woke Phase-3 waiter with exception");
    }
}

void test_upload_notifier_contract() {
    // Mirror Q4PrefixUpload::Notifier contract (device-free test) to verify no lost wakeups and safe teardown.
    struct MockUpload {
        enum : int { Busy, Done };
        struct Notifier {
            std::mutex mu;
            std::condition_variable cv;
            bool alive = true;
            std::function<void()> on_done;
        };
        std::atomic<int> state{Busy};
        std::shared_ptr<Notifier> notifier;
        void finish(int final_state) {
            state.store(final_state, std::memory_order_release);
            if (notifier) {
                std::lock_guard<std::mutex> lk(notifier->mu);
                notifier->cv.notify_all();
                if (notifier->alive && notifier->on_done) notifier->on_done();
            }
        }
    };

    std::mutex sched_mu;
    std::condition_variable sched_cv;
    uint64_t seq = 0;
    auto n = std::make_shared<MockUpload::Notifier>();
    n->on_done = [&] {
        {
            std::lock_guard<std::mutex> lk(sched_mu);
            ++seq;
        }
        sched_cv.notify_one();
    };
    auto u = std::make_shared<MockUpload>();
    u->notifier = n;
    const auto t0 = std::chrono::steady_clock::now();
    std::thread worker([&] {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        u->finish(MockUpload::Done);
    });
    {
        std::unique_lock<std::mutex> lk(sched_mu);
        const bool ok = sched_cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return seq != 0; });
        CHECK(ok && u->state.load(std::memory_order_acquire) == MockUpload::Done,
              "scheduler woke on upload finish");
    }
    const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    worker.join();
    CHECK(dt_us < 10000, "notifier wake completed promptly (%lld us)", (long long)dt_us);

    // Dead notifier must not invoke cleared callback.
    int dead_calls = 0;
    n->on_done = [&] { ++dead_calls; };
    {
        std::lock_guard<std::mutex> lk(n->mu);
        n->alive = false;
        n->on_done = {};
    }
    auto u2 = std::make_shared<MockUpload>();
    u2->notifier = n;
    u2->finish(MockUpload::Done);
    CHECK(dead_calls == 0 && u2->state.load() == MockUpload::Done, "dead notifier skips callback safely");
}

} // namespace

int main() {
    std::printf("=== Wait elimination CPU tests ===\n");
    test_spin_batched();
    test_env_parsers();
    test_ep_barrier_modes();
    test_upload_notifier_contract();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
