// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>

namespace xe2 {

// Bucket-stable indexer score stride for a list that serves any position of the depth bucket (decode, verify,
// multi-slot). A prefill chunk uses its own exact or replay stride instead: see qwen4_step_graph.hpp.
constexpr int qwen4_qsa_score_stride(int bucket, int max_seq, int compress_ratio) {
    const int max_g = (max_seq + compress_ratio - 1) / compress_ratio;
    // The deepest bucket spans every remaining position, so its width is the whole index, never a constant:
    // a fixed cap silently dropped candidates past 4 * cap tokens when --max-seq exceeded one million.
    const int caps[] = {512, 512, 2048, 8192, 16384, max_g};
    return std::max(1, std::min(caps[bucket], max_g));
}

}  // namespace xe2
