// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Bounded user-space polling wait (XE_L0_SPIN_SYNC=1).
#include <chrono>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace xe2 {

// Waits until query() stops returning `busy`: polls with a CPU pause for `spin`, then yields between polls until
// `limit`, then calls block(). Returns what query() or block() returned.
template <class Clock = std::chrono::steady_clock, class R, class Query, class Block>
R spin_then_block(R busy, std::chrono::microseconds spin, std::chrono::microseconds limit, Query&& query,
                  Block&& block) {
    const auto t0 = Clock::now();
    for (;;) {
        const R r = query();
        if (r != busy) return r;
        const auto waited = Clock::now() - t0;
        if (waited >= limit) return block();
        if (waited >= spin) {
            std::this_thread::yield();
            continue;
        }
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
}

} // namespace xe2
