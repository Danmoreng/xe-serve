// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <cstddef>
#include <vector>

namespace xe2 {

// One TP rank's LM-head shard: [rows, 64] top-64 lists and the first token id of the shard. Each row's list is
// sorted by value descending, then id ascending (the qwen4_topk64_s2 contract), which is what lets the host
// merge the lists instead of sorting their union.
struct Topk64Shard {
    const float* val;
    const int* idx;
    int id_offset;
};

// Global top-64 per row, in the same order. out_next (optional) gets each row's argmax.
inline void merge_topk64(const std::vector<Topk64Shard>& shards, int rows, float* out_val, int* out_idx, int* out_next) {
    std::vector<int> head(shards.size());
    for (int m = 0; m < rows; ++m) {
        const size_t row = (size_t)m * 64;
        head.assign(shards.size(), 0);
        for (int k = 0; k < 64; ++k) {
            size_t best = 0;
            float bv = shards[0].val[row + head[0]];
            int bi = shards[0].idx[row + head[0]] + shards[0].id_offset;
            for (size_t r = 1; r < shards.size(); ++r) {
                const float v = shards[r].val[row + head[r]];
                const int i = shards[r].idx[row + head[r]] + shards[r].id_offset;
                if (v > bv || (v == bv && i < bi)) { best = r; bv = v; bi = i; }
            }
            ++head[best];
            out_val[row + k] = bv;
            out_idx[row + k] = bi;
        }
        if (out_next) out_next[m] = out_idx[row];
    }
}

} // namespace xe2
