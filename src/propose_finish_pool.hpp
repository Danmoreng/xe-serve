// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "adaptive_wait.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace xe2 {

// Persistent CPU worker pool for parallel multi-slot speculative propose_finish().
// Uses a pre-allocated ring of nw+1 refcounted JobSlots so each round does zero heap
// allocation and zero mutex/cv construction while delayed workers from earlier generations
// can never race with a subsequent round's counters or callable.
class ProposeFinishPool {
public:
    explicit ProposeFinishPool(int num_workers = 0) {
        int nw = num_workers;
        if (nw <= 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            nw = std::clamp(hw > 1 ? static_cast<int>(hw) - 1 : 1, 1, 7);
        }
        slots_.reserve(static_cast<size_t>(nw) + 1u);
        for (int s = 0; s <= nw; ++s) {
            slots_.push_back(std::make_unique<JobSlot>());
        }
        workers_.reserve(static_cast<size_t>(nw));
        for (int w = 0; w < nw; ++w) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    ProposeFinishPool(const ProposeFinishPool&) = delete;
    ProposeFinishPool& operator=(const ProposeFinishPool&) = delete;

    ~ProposeFinishPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            current_slot_ = nullptr;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int num_workers() const noexcept { return static_cast<int>(workers_.size()); }

    template <class Fn>
    void run(int n, Fn&& fn) {
        if (n <= 0) return;
        if (n == 1) {
            fn(0);
            return;
        }
        using FnRef = std::remove_reference_t<Fn>;
        JobSlot* slot = acquire_free_slot();
        slot->trampoline = [](void* ctx, int idx) { (*static_cast<FnRef*>(ctx))(idx); };
        slot->fn_ctx = static_cast<void*>(&fn);
        slot->total_items = n;
        slot->next_item.store(0, std::memory_order_relaxed);
        slot->done_items.store(0, std::memory_order_relaxed);
        slot->done_waiter.store(false, std::memory_order_relaxed);
        slot->has_error.store(false, std::memory_order_relaxed);
        slot->first_error = nullptr;
        slot->refs.store(1, std::memory_order_release);

        const int nw = static_cast<int>(workers_.size());
        const int wake = std::min(n - 1, nw);
        {
            std::lock_guard<std::mutex> lk(mu_);
            current_slot_ = slot;
            ++gen_;
        }
        if (wake >= nw) {
            cv_work_.notify_all();
        } else {
            for (int i = 0; i < wake; ++i) cv_work_.notify_one();
        }

        // Caller participates immediately to avoid wake latency on item 0.
        execute_slot(*slot);

        if (slot->done_items.load(std::memory_order_acquire) < n) {
            (void)spin_then_block_batched<std::chrono::steady_clock, 32, bool>(
                false, std::chrono::microseconds(50), std::chrono::microseconds(100),
                [slot, n] { return slot->done_items.load(std::memory_order_acquire) >= n; },
                [slot, n] {
                    std::unique_lock<std::mutex> lk(slot->done_mu);
                    slot->done_waiter.store(true, std::memory_order_seq_cst);
                    slot->cv_done.wait(lk, [slot, n] {
                        return slot->done_items.load(std::memory_order_seq_cst) >= n;
                    });
                    slot->done_waiter.store(false, std::memory_order_relaxed);
                    return true;
                });
        }

        // Unpublish slot before releasing caller's ref so no new worker can acquire it once refs hits 0.
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (current_slot_ == slot) current_slot_ = nullptr;
        }

        std::exception_ptr err;
        if (slot->has_error.load(std::memory_order_acquire)) [[unlikely]] {
            std::lock_guard<std::mutex> lk(slot->err_mu);
            err = std::move(slot->first_error);
        }
        slot->refs.fetch_sub(1, std::memory_order_acq_rel);
        if (err) std::rethrow_exception(err);
    }

private:
    struct JobSlot {
        void (*trampoline)(void*, int) = nullptr;
        void* fn_ctx = nullptr;
        int total_items = 0;
        std::atomic<int> next_item{0};
        std::atomic<int> done_items{0};
        std::atomic<int> refs{0};
        std::atomic<bool> done_waiter{false};
        std::atomic<bool> has_error{false};
        std::mutex done_mu;
        std::condition_variable cv_done;
        std::mutex err_mu;
        std::exception_ptr first_error;
    };

    JobSlot* acquire_free_slot() noexcept {
        // Pigeonhole invariant: slots_.size() == nw + 1 and at most nw workers exist, so at least one
        // slot is always unreferenced (refs == 0).
        const size_t nslots = slots_.size();
        for (size_t i = 0; i < nslots; ++i) {
            const size_t idx = (slot_cursor_ + i) % nslots;
            if (slots_[idx]->refs.load(std::memory_order_acquire) == 0) {
                slot_cursor_ = (idx + 1u) % nslots;
                return slots_[idx].get();
            }
        }
        // Defensive fallback (should be unreachable): wait briefly for a worker to release its slot.
        for (;;) {
            for (auto& s : slots_) {
                if (s->refs.load(std::memory_order_acquire) == 0) return s.get();
            }
            cpu_pause_hint();
        }
    }

    static void execute_slot(JobSlot& slot) noexcept {
        const int n = slot.total_items;
        while (true) {
            const int idx = slot.next_item.fetch_add(1, std::memory_order_acq_rel);
            if (idx >= n) break;
            try {
                slot.trampoline(slot.fn_ctx, idx);
            } catch (...) {
                std::lock_guard<std::mutex> lk(slot.err_mu);
                if (!slot.first_error) slot.first_error = std::current_exception();
                slot.has_error.store(true, std::memory_order_release);
            }
            if (slot.done_items.fetch_add(1, std::memory_order_seq_cst) + 1 == n) {
                if (slot.done_waiter.load(std::memory_order_seq_cst)) {
                    { std::lock_guard<std::mutex> lk(slot.done_mu); }
                    slot.cv_done.notify_one();
                }
            }
        }
    }

    void worker_loop() {
        uint64_t my_gen = 0;
        while (true) {
            JobSlot* slot = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&] { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                slot = current_slot_;
                if (slot) slot->refs.fetch_add(1, std::memory_order_acq_rel);
            }
            if (slot) {
                execute_slot(*slot);
                slot->refs.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    std::vector<std::unique_ptr<JobSlot>> slots_;
    size_t slot_cursor_ = 0;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    JobSlot* current_slot_ = nullptr;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

} // namespace xe2
