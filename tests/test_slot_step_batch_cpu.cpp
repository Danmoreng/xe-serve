// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "slot_step_batch.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

namespace {

struct Req {
    std::exception_ptr error;
    bool done = false;
    int value = 0;
};

struct Fixture {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<Req*> pending;
    bool engine_busy = false;
    bool stepping = false;
};

void run_two_waiters(bool throw_before_forward) {
    Fixture f;
    Req a, b;
    std::vector<std::thread> waiters;
    for (Req* r : {&a, &b}) {
        waiters.emplace_back([&, r] {
            std::unique_lock lk(f.mu);
            const bool woke = f.cv.wait_for(lk, std::chrono::seconds(3), [&, r] { return r->done; });
            assert(woke);
        });
    }
    bool forward_called = false;
    bool execute_saw_unlocked = false;
    {
        std::unique_lock lk(f.mu);
        f.pending.push_back(&a);
        f.pending.push_back(&b);
        xe2::run_slot_step_batch(f.pending, lk, f.engine_busy, f.stepping, f.cv, [&](const std::vector<Req*>& reqs) {
            assert(reqs.size() == 2);
            execute_saw_unlocked = !lk.owns_lock();
            if (throw_before_forward) throw std::bad_alloc();
            forward_called = true;
            if (!throw_before_forward) throw std::bad_alloc();
            for (auto* r : reqs) r->value = 7;
        });
        assert(lk.owns_lock());
        assert(f.pending.empty());
        assert(!f.engine_busy && !f.stepping);
        assert(a.done && b.done);
        assert(a.error && b.error);
    }
    for (auto& th : waiters) th.join();
    assert(execute_saw_unlocked);
    assert(forward_called != throw_before_forward);
    bool bad_alloc_seen = false;
    try {
        std::rethrow_exception(a.error);
    } catch (const std::bad_alloc&) {
        bad_alloc_seen = true;
    }
    assert(bad_alloc_seen);

    // The step leaves the queue reusable after either failure point.
    Req c;
    {
        std::unique_lock lk(f.mu);
        f.pending.push_back(&c);
        xe2::run_slot_step_batch(f.pending, lk, f.engine_busy, f.stepping, f.cv, [&](const std::vector<Req*>& reqs) {
            assert(reqs.size() == 1);
            reqs[0]->value = 42;
        });
        assert(lk.owns_lock());
    }
    assert(c.done && !c.error && c.value == 42);
}

} // namespace

int main() {
    run_two_waiters(true);
    run_two_waiters(false);
    std::printf("[ALL PASS] test_slot_step_batch_cpu\n");
    return 0;
}
