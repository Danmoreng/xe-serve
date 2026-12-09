#pragma once

#include <algorithm>

namespace xe2 {

// A negative hint selects a bucket-stable stride for a reusable command list.
// A nonnegative hint is valid only for a submission specific to that position.
constexpr int qwen4_qsa_score_stride(int bucket, int max_seq, int compress_ratio,
                                    int pos_max_hint = -1) {
    const int max_g = (max_seq + compress_ratio - 1) / compress_ratio;
    if (pos_max_hint >= 0) {
        const int exact_g = (pos_max_hint + 1) / compress_ratio;
        return std::min(max_g, std::max(64, (exact_g + 63) & ~63));
    }
    // The deepest bucket spans every remaining position, so its width is the whole index, never a constant:
    // a fixed cap silently dropped candidates past 4 * cap tokens when --max-seq exceeded one million.
    const int caps[] = {512, 512, 2048, 8192, 16384, max_g};
    return std::max(1, std::min(caps[bucket], max_g));
}

}  // namespace xe2
