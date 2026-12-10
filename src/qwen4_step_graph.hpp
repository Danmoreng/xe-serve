// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// What a recorded Qwen4 step command list depends on. A command list keeps the kernel scalar arguments and grid
// sizes it was recorded with, so every host value the step body reads has to be part of its cache key.
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace xe2 {

// The two values the QSA prefill dispatch derives from the chunk's position (first sparse position: 2051).
struct Q4QsaChunkShape {
    int m_dense = 0;      // leading rows of a chunk straddling position 2051 that run dense attention
    int score_stride = 0; // indexer score row stride in groups; 0 = the depth bucket's default
    bool operator==(const Q4QsaChunkShape&) const = default;
};

// Exact shape of one chunk of M rows ending at pos_max. A decode step (M <= max_decode_batch) has the default shape.
inline Q4QsaChunkShape q4_qsa_chunk_shape(int M, int max_decode_batch, int pos_max, int max_groups) {
    Q4QsaChunkShape s;
    if (M <= max_decode_batch || pos_max < 0) return s;
    const int pos0 = pos_max - M + 1;
    if (pos0 >= 0 && pos0 < 2051 && pos_max >= 2051) s.m_dense = std::min(M, (2051 - pos0) & ~7);
    s.score_stride = std::min(max_groups, std::max(64, (((pos_max + 1) >> 2) + 63) & ~63));
    return s;
}

// Shape to record into a list that will be replayed. The stride widens to a power of two so one list serves a range
// of chunk positions: the score kernel stops at each query's own position, so a wider stride changes where a score
// is stored, not its value. Buckets 0 and 1 are dense and read neither value.
inline Q4QsaChunkShape q4_qsa_replay_shape(Q4QsaChunkShape s, int bucket, int max_groups) {
    if (bucket < 2) return {};
    if (s.score_stride > 0) s.score_stride = std::min(max_groups, (int)std::bit_ceil((unsigned)s.score_stride));
    return s;
}

// Key of a recorded single-slot step on --tp ranks (prefill chunks and the sizes without a dedicated decode graph).
struct Q4StepGraphKey {
    int M = 0;
    int slot = 0; // the list holds this slot's KV and state pointers
    int bucket = 0;
    bool lm_head = false;
    bool verify = false;
    Q4QsaChunkShape qsa;
    int stage_bank = 0;          // host prefill staging bank (0 or 1 when double-buffered)
    uint8_t gdn_state_dtype = 0; // GdnStateDtype (0 = F32, 1 = BF16); separates FP32 vs BF16 S_state graphs
    bool operator==(const Q4StepGraphKey&) const = default;
};

struct Q4StepGraphKeyHash {
    size_t operator()(const Q4StepGraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int v : {k.M, k.slot, k.bucket, (k.lm_head ? 2 : 0) | (k.verify ? 1 : 0), k.qsa.m_dense,
                      k.qsa.score_stride, k.stage_bank, (int)k.gdn_state_dtype}) {
            h = (h ^ (uint64_t)(uint32_t)v) * 1099511628211ULL;
        }
        return (size_t)h;
    }
};

} // namespace xe2
