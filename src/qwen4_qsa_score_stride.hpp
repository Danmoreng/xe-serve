// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>

namespace xe2 {

// A negative hint selects a bucket-stable stride for a reusable command list.
// A nonnegative hint is valid only for a submission specific to that position.
constexpr int qwen4_qsa_score_stride(int bucket, int max_seq, int compress_ratio,
                                    int pos_max_hint = -1) {
    const int max_g = (max_seq + compress_ratio - 1) / compress_ratio;
    if (pos_max_hint >= 0) {
        const int exact_g = (pos_max_hint + 1) >> 2;
        return std::min(max_g, std::max(64, (exact_g + 63) & ~63));
    }
    constexpr int caps[] = {512, 512, 2048, 8192, 16384, 262144};
    return std::max(1, std::min(caps[bucket], max_g));
}

}  // namespace xe2
