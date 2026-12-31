// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <condition_variable>
#include <exception>
#include <mutex>
#include <vector>

namespace xe2 {

// Run one selected batch outside the caller's mutex, then publish completion while holding it.
// `execute` must perform every fallible allocation and row assignment. Req must expose
// `std::exception_ptr error` and `bool done`.
template <class Req, class Execute>
inline void run_slot_step_batch(std::vector<Req*>& pending,
                                std::unique_lock<std::mutex>& lk,
                                bool& engine_busy,
                                bool& stepping,
                                std::condition_variable& cv,
                                Execute&& execute) {
    stepping = engine_busy = true;
    std::vector<Req*> reqs;
    reqs.reserve(pending.size());
    reqs.assign(pending.begin(), pending.end());
    pending.clear();
    lk.unlock();
    std::exception_ptr error;
    try {
        execute(reqs);
    } catch (...) {
        error = std::current_exception();
    }
    lk.lock();
    for (auto* r : reqs) {
        r->error = error;
        r->done = true;
    }
    stepping = engine_busy = false;
    lk.unlock();
    cv.notify_all();
    lk.lock();
}

} // namespace xe2
