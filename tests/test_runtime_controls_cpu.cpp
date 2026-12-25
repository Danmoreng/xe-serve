// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests for the process pinned-host budget and the strict FIFO GPU request gate.
#include "../src/host_pin_budget.hpp"
#include "../src/http_worker_pool.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {

int test_fd() {
    const int fd = ::open("/dev/null", O_RDWR);
    assert(fd >= 0);
    return fd;
}

void wait_waiting(const xe2::GpuRequestGate& gate, size_t want) {
    for (int i = 0; i < 1000; ++i) {
        if (gate.waiting() == want) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    assert(gate.waiting() == want);
}

void test_pin_budget() {
    constexpr uint64_t gib = 1ULL << 30;
    xe2::HostPinBudget budget(8 * gib);
    assert(budget.remaining() == 4 * gib);
    assert(budget.try_acquire(2 * gib, 8 * gib));
    assert(budget.used() == 2 * gib);
    assert(!budget.try_acquire(2 * gib + 1, 8 * gib));
    assert(budget.used() == 2 * gib); // refused acquisition leaves no partial charge to roll back

    // The current MemAvailable sample is a second incremental limit; zero means the sample is unknown.
    assert(!budget.try_acquire(1 * gib, xe2::HostPinBudget::headroom + (512ULL << 20)));
    assert(budget.try_acquire(1 * gib, 0));
    budget.release(3 * gib);
    assert(budget.used() == 0);

    std::atomic<bool> bad{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < 200; ++i) {
                if (!budget.try_acquire(4ULL << 20, 0)) {
                    bad.store(true, std::memory_order_relaxed);
                    continue;
                }
                if (budget.used() > 4 * gib) bad.store(true, std::memory_order_relaxed);
                budget.release(4ULL << 20);
            }
        });
    }
    for (auto& th : threads) th.join();
    assert(!bad.load(std::memory_order_relaxed));
    assert(budget.used() == 0);
}

void test_pin_budget_headroom_override() {
    constexpr uint64_t mib = 1ULL << 20;
    constexpr uint64_t gib = 1ULL << 30;
    constexpr uint64_t def = xe2::HostPinBudget::headroom;
    static_assert(def == 4ULL << 30, "default headroom stays 4 GiB");

    // Default / empty / valid string parsing.
    assert(xe2::parse_host_pin_headroom_bytes(nullptr) == def);
    assert(xe2::parse_host_pin_headroom_bytes("") == def);
    assert(xe2::parse_host_pin_headroom_bytes("0") == 0);
    assert(xe2::parse_host_pin_headroom_bytes("1024") == 1024 * mib);
    assert(xe2::parse_host_pin_headroom_bytes("4096") == 4096 * mib);
    assert(xe2::parse_host_pin_headroom_bytes("65536") == 65536 * mib);

    // Invalid / negative / out-of-range values fail closed to 4096 MiB default.
    assert(xe2::parse_host_pin_headroom_bytes("-1") == def);
    assert(xe2::parse_host_pin_headroom_bytes("-4096") == def);
    assert(xe2::parse_host_pin_headroom_bytes("+1024") == def);
    assert(xe2::parse_host_pin_headroom_bytes("65537") == def);
    assert(xe2::parse_host_pin_headroom_bytes("99999999999999999999999999") == def);
    assert(xe2::parse_host_pin_headroom_bytes("abc") == def);
    assert(xe2::parse_host_pin_headroom_bytes("1024mb") == def);
    assert(xe2::parse_host_pin_headroom_bytes(" 1024") == def);
    assert(xe2::parse_host_pin_headroom_bytes("1024 ") == def);
    assert(xe2::parse_host_pin_headroom_bytes("0x400") == def);

    // Custom headroom enforced for both total and current MemAvailable bounds.
    xe2::HostPinBudget lowered(8 * gib, 1 * gib);
    assert(lowered.headroom_bytes() == 1 * gib);
    assert(lowered.remaining() == 7 * gib);
    assert(lowered.try_acquire(6 * gib, 8 * gib));
    assert(lowered.remaining() == 1 * gib);
    assert(!lowered.try_acquire(1 * gib + 1, 8 * gib));
    assert(!lowered.try_acquire(1 * gib, 1 * gib + 512 * mib));
    assert(lowered.try_acquire(512 * mib, 1 * gib + 512 * mib));
    lowered.release(6 * gib + 512 * mib);
    assert(lowered.used() == 0);

    // Zero headroom allows pinning up to full MemAvailable.
    xe2::HostPinBudget zero_floor(4 * gib, 0);
    assert(zero_floor.headroom_bytes() == 0);
    assert(zero_floor.remaining() == 4 * gib);
    assert(zero_floor.try_acquire(4 * gib, 4 * gib));
    assert(!zero_floor.try_acquire(1, 4 * gib));
    zero_floor.release(4 * gib);

    // Env variable integration + process() singleton override.
    const char* prev_env = std::getenv("XE_HOST_PIN_HEADROOM_MB");
    const std::string saved_env = prev_env ? std::string(prev_env) : std::string();
    const bool had_env = prev_env != nullptr;

    assert(::unsetenv("XE_HOST_PIN_HEADROOM_MB") == 0);
    assert(xe2::parse_host_pin_headroom_bytes() == def);
    assert(::setenv("XE_HOST_PIN_HEADROOM_MB", "bad", 1) == 0);
    assert(xe2::parse_host_pin_headroom_bytes() == def);
    assert(::setenv("XE_HOST_PIN_HEADROOM_MB", "1536", 1) == 0);
    assert(xe2::parse_host_pin_headroom_bytes() == 1536 * mib);
    assert(xe2::HostPinBudget::process().headroom_bytes() == 1536 * mib);

    if (had_env) {
        assert(::setenv("XE_HOST_PIN_HEADROOM_MB", saved_env.c_str(), 1) == 0);
    } else {
        assert(::unsetenv("XE_HOST_PIN_HEADROOM_MB") == 0);
    }
}

void test_pin_budget_uma_default() {
    constexpr uint64_t mib = 1ULL << 20;
    constexpr uint64_t gib = 1ULL << 30;
    static_assert(xe2::HostPinBudget::uma_headroom == 1024 * mib, "UMA default headroom is 1024 MiB");

    assert(!xe2::is_host_pin_headroom_env_set(nullptr));
    assert(!xe2::is_host_pin_headroom_env_set(""));
    assert(xe2::is_host_pin_headroom_env_set("4096"));
    assert(xe2::is_host_pin_headroom_env_set("0"));
    assert(xe2::is_host_pin_headroom_env_set("bad"));

    // Simulate a UMA laptop: 20 GiB MemAvailable at startup, then GPU weights reduce it to 3.5 GiB.
    xe2::HostPinBudget uma(20 * gib, xe2::HostPinBudget::headroom, /*explicit_headroom=*/false);
    const uint64_t tiny_alloc = (1536ULL << 10); // 1.5 MiB
    const uint64_t avail_after_weights = 3 * gib + 512 * mib;
    assert(!uma.try_acquire(tiny_alloc, avail_after_weights));
    assert(uma.used() == 0);

    // Lowering the unconfigured default headroom for UMA unblocks the 1.5 MiB alloc while keeping a 1 GiB floor.
    assert(uma.apply_uma_default());
    assert(!uma.apply_uma_default()); // idempotent
    assert(uma.headroom_bytes() == xe2::HostPinBudget::uma_headroom);
    assert(uma.remaining() == 19 * gib);
    assert(uma.try_acquire(tiny_alloc, avail_after_weights));
    assert(uma.used() == tiny_alloc);
    assert(!uma.try_acquire(3 * gib, avail_after_weights));
    uma.release(tiny_alloc);
    assert(uma.used() == 0);

    // An explicit XE_HOST_PIN_HEADROOM_MB override (even 4096 or 512 MiB) is never overwritten by UMA mode.
    xe2::HostPinBudget explicit_high(20 * gib, 4 * gib, /*explicit_headroom=*/true);
    assert(!explicit_high.apply_uma_default());
    assert(explicit_high.headroom_bytes() == 4 * gib);
    assert(!explicit_high.try_acquire(tiny_alloc, avail_after_weights));

    xe2::HostPinBudget explicit_low(20 * gib, 512 * mib, /*explicit_headroom=*/true);
    assert(!explicit_low.apply_uma_default());
    assert(explicit_low.headroom_bytes() == 512 * mib);
}

void test_gate_strict_fifo() {
    xe2::GpuRequestGate gate;
    const int fd = test_fd();
    auto never_stop = [] { return false; };
    std::vector<int> order;
    std::mutex order_mu;
    {
        auto first = std::make_unique<xe2::GpuRequestGate::Lease>(gate, true, fd, never_stop);
        assert(first->allowed);

        // A non-serialized request bypasses the FIFO even while the serialized slot is occupied.
        {
            xe2::GpuRequestGate::Lease bypass(gate, false, fd, never_stop);
            assert(bypass.allowed);
        }

        std::vector<std::thread> waiters;
        for (int id = 1; id <= 3; ++id) {
            waiters.emplace_back([&, id] {
                xe2::GpuRequestGate::Lease lease(gate, true, fd, never_stop);
                if (!lease.allowed) return;
                std::lock_guard lk(order_mu);
                order.push_back(id);
            });
            wait_waiting(gate, static_cast<size_t>(id));
        }
        first.reset();
        for (auto& th : waiters) th.join();
    }
    assert((order == std::vector<int>{1, 2, 3}));
    assert(gate.waiting() == 0);
    ::close(fd);
}

void test_gate_aborted_waiter_advances() {
    xe2::GpuRequestGate gate;
    const int fd = test_fd();
    auto never_stop = [] { return false; };
    std::atomic<bool> cancel{false};
    std::atomic<int> acquired{0};
    {
        auto first = std::make_unique<xe2::GpuRequestGate::Lease>(gate, true, fd, never_stop);
        assert(first->allowed);
        std::thread aborted([&] {
            auto stop = [&] { return cancel.load(std::memory_order_relaxed); };
            xe2::GpuRequestGate::Lease lease(gate, true, fd, stop);
            assert(!lease.allowed);
        });
        wait_waiting(gate, 1);
        std::thread normal([&] {
            xe2::GpuRequestGate::Lease lease(gate, true, fd, never_stop);
            if (lease.allowed) acquired.fetch_add(1, std::memory_order_relaxed);
        });
        wait_waiting(gate, 2);
        cancel.store(true, std::memory_order_relaxed);
        // Releasing the active lease gives the cancelled ticket its turn; it must yield immediately to the next.
        first.reset();
        aborted.join();
        normal.join();
    }
    assert(acquired.load(std::memory_order_relaxed) == 1);
    assert(gate.waiting() == 0);
    ::close(fd);
}

void test_gate_disconnected_queued_waiter_drops() {
    xe2::GpuRequestGate gate;
    const int active_fd = test_fd();
    auto never_stop = [] { return false; };
    auto active = std::make_unique<xe2::GpuRequestGate::Lease>(gate, true, active_fd, never_stop);
    assert(active->allowed);

    int peers[2] = {-1, -1};
    assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, peers) == 0);
    std::atomic<bool> dropped_thread_done{false};
    std::thread abandoned([&] {
        xe2::GpuRequestGate::Lease lease(gate, true, peers[0], never_stop);
        assert(!lease.allowed);
        dropped_thread_done.store(true, std::memory_order_relaxed);
    });
    // Wait until the waiter is queued, then close its peer while the active slot is still held.
    for (int i = 0; i < 1000 && gate.waiting() != 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(gate.waiting() == 1);
    ::close(peers[1]);
    for (int i = 0; i < 1000 && gate.waiting() != 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(gate.waiting() == 0); // dropped without waiting for the active request to finish
    abandoned.join();
    assert(dropped_thread_done.load(std::memory_order_relaxed));
    ::close(peers[0]);

    // A later waiter is still served cleanly when the active slot is released.
    int ok_peers[2] = {-1, -1};
    assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, ok_peers) == 0);
    std::atomic<int> acquired{0};
    std::thread next([&] {
        xe2::GpuRequestGate::Lease lease(gate, true, ok_peers[0], never_stop);
        if (lease.allowed) acquired.fetch_add(1, std::memory_order_relaxed);
    });
    for (int i = 0; i < 1000 && gate.waiting() != 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(gate.waiting() == 1);
    active.reset();
    next.join();
    assert(acquired.load(std::memory_order_relaxed) == 1);
    assert(gate.waiting() == 0);
    ::close(ok_peers[0]);
    ::close(ok_peers[1]);
    ::close(active_fd);
}

void test_gate_shutdown() {
    xe2::GpuRequestGate gate;
    const int fd = test_fd();
    auto never_stop = [] { return false; };
    std::atomic<bool> waiter_done{false};
    {
        xe2::GpuRequestGate::Lease active(gate, true, fd, never_stop);
        assert(active.allowed);
        std::thread waiter([&] {
            xe2::GpuRequestGate::Lease lease(gate, true, fd, never_stop);
            assert(!lease.allowed);
            waiter_done.store(true, std::memory_order_relaxed);
        });
        wait_waiting(gate, 1);
        gate.shutdown();
        waiter.join();
        assert(waiter_done.load(std::memory_order_relaxed));
    }
    assert(gate.waiting() == 0);
    xe2::GpuRequestGate::Lease serialized(gate, true, fd, never_stop);
    assert(!serialized.allowed);
    xe2::GpuRequestGate::Lease bypass(gate, false, fd, never_stop);
    assert(!bypass.allowed);
    ::close(fd);
}


void test_serve_signal_lifecycle() {
    xe2::serve_stop.store(0, std::memory_order_relaxed);
    xe2::install_serve_signals();
    std::raise(SIGINT);
    assert(xe2::serve_stop.load(std::memory_order_relaxed) != 0);
    xe2::serve_stop.store(0, std::memory_order_relaxed);
    xe2::install_serve_signals();
    std::raise(SIGTERM);
    assert(xe2::serve_stop.load(std::memory_order_relaxed) != 0);
    xe2::serve_stop.store(0, std::memory_order_relaxed);
}

} // namespace

int main() {
    test_serve_signal_lifecycle();
    std::puts("PASS: SIGINT and SIGTERM set and reset the shared serve stop flag");
    test_pin_budget();
    std::puts("PASS: host pin budget enforces total/current headroom, concurrency, and refusal rollback");
    test_pin_budget_headroom_override();
    std::puts("PASS: host pin budget XE_HOST_PIN_HEADROOM_MB override parses fail-closed and enforces custom headroom");
    test_pin_budget_uma_default();
    std::puts("PASS: host pin budget lowers unconfigured headroom to 1024 MiB on UMA and preserves explicit overrides");
    test_gate_strict_fifo();
    std::puts("PASS: GPU request gate is strict FIFO and non-serialized requests bypass it");
    test_gate_aborted_waiter_advances();
    std::puts("PASS: aborted FIFO waiter advances the next ticket without dangling state");
    test_gate_disconnected_queued_waiter_drops();
    std::puts("PASS: disconnected queued request drops from the FIFO and does not wedge later waiters");
    test_gate_shutdown();
    std::puts("PASS: GPU request gate shutdown wakes waiters and refuses new leases");
    return 0;
}
