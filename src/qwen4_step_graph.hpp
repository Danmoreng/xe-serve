// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// What a recorded Qwen4 step command list depends on. A command list keeps the kernel scalar arguments and grid
// sizes it was recorded with, so every host value the step body reads has to be part of its cache key.
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "qwen4_qsa_score_stride.hpp"

namespace xe2 {

// The two values the QSA prefill dispatch derives from the chunk's position.
struct Q4QsaChunkShape {
    int m_dense = 0;      // leading rows of a chunk straddling the first sparse position that run dense attention
    int score_stride = 0; // indexer score row stride in groups; 0 = the depth bucket's default
    bool operator==(const Q4QsaChunkShape&) const = default;
};

// Exact shape of one chunk of M rows ending at pos_max. A decode step (M <= max_decode_batch) has the default shape.
// `idx` is the checkpoint's indexer geometry (Q4Config::qsa_index()): the dense/sparse boundary and the group count
// of a position both follow its compress ratio. A geometry outside its domain fails closed.
inline Q4QsaChunkShape q4_qsa_chunk_shape(int M, int max_decode_batch, int pos_max, int max_groups, Q4QsaIndexGeometry idx) {
    if (!idx.valid()) {
        throw std::invalid_argument("Fail-closed: q4_qsa_chunk_shape needs indexer compress ratio >= 1 and budget >= ratio (got ratio " +
                                    std::to_string(idx.compress_ratio) + ", budget " + std::to_string(idx.budget) + ")");
    }
    Q4QsaChunkShape s;
    if (M <= max_decode_batch || pos_max < 0) return s;
    const int pos0 = pos_max - M + 1;
    const int sparse0 = idx.first_sparse_pos();
    if (pos0 >= 0 && pos0 < sparse0 && pos_max >= sparse0) s.m_dense = std::min(M, (sparse0 - pos0) & ~7);
    s.score_stride = std::min(max_groups, std::max(64, (idx.groups_at(pos_max) + 63) & ~63));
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
    uint8_t cert_tau_k = 0;      // certified lm_head K threshold (0 = full BF16 / not certified)
    bool operator==(const Q4StepGraphKey&) const = default;
};

struct Q4StepGraphKeyHash {
    size_t operator()(const Q4StepGraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int v : {k.M, k.slot, k.bucket, (k.lm_head ? 2 : 0) | (k.verify ? 1 : 0), k.qsa.m_dense,
                      k.qsa.score_stride, k.stage_bank, (int)k.gdn_state_dtype, (int)k.cert_tau_k}) {
            h = (h ^ (uint64_t)(uint32_t)v) * 1099511628211ULL;
        }
        return (size_t)h;
    }
};

} // namespace xe2
