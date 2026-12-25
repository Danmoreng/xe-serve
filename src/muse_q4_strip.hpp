// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace xe2 {

// Strip width for the INT4 prefill GEMM (mg_*_strip_dequant_i8 + mg_dp_gemm_i8). The strip is a schedule only: every
// width gives the same bytes. One work-group covers 128 rows x 128 columns, and two per Xe-core run at full speed, so
// a launch costs ceil(groups / (2 * xe_cores)) rounds of K. A width that needs 1.1 rounds pays for 2; before this, the
// width followed an L2 budget alone and mlp_down (K = 19968) landed on such widths at most prompt lengths.
inline int64_t muse_q4_strip_cost(int M, int N, int K, int xe_cores, int strip_n) {
    constexpr int64_t kLaunchCost = 1000; // dequant + launch overhead of one strip, in units of K (B70, B580: ~10 us)
    const int64_t per_round = 2 * (int64_t)std::max(1, xe_cores);
    const int64_t rows = (M + 127) / 128;
    auto rounds = [&](int columns) { return (rows * ((columns + 127) / 128) + per_round - 1) / per_round; };
    const int64_t full = N / strip_n;
    const int rest = N % strip_n;
    return (full + (rest ? 1 : 0)) * kLaunchCost + (full * rounds(strip_n) + (rest ? rounds(rest) : 0)) * K;
}

// Widest strip wins a tie; `cap_bytes` is the size of the INT8 strip buffer.
inline int muse_q4_strip_columns(int M, int N, int K, int xe_cores, size_t cap_bytes) {
    const int widest = std::max(128, (int)std::min<size_t>(cap_bytes / (size_t)K / 128 * 128, (size_t)(N + 127) / 128 * 128));
    int best = widest;
    int64_t best_cost = muse_q4_strip_cost(M, N, K, xe_cores, widest);
    for (int n = widest - 128; n >= 128; n -= 128) {
        const int64_t cost = muse_q4_strip_cost(M, N, K, xe_cores, n);
        if (cost < best_cost) {
            best = n;
            best_cost = cost;
        }
    }
    return best;
}

// 64-row groups (mg_dp_gemm_i8_sm) spread a strip that would leave half of the Xe-cores idle.
inline bool muse_q4_strip_small_groups(int M, int columns, int xe_cores) {
    return ((M + 127) / 128) * ((columns + 127) / 128) <= xe_cores;
}

} // namespace xe2
