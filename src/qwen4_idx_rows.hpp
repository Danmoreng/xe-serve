// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Query rows per prefill QSA indexer launch (qwen4_qsa_indexer_score_xmx_bf16 + qwen4_qsa_topk512_select) and the size
// of the FP32 score buffer they share. Pure host logic, so a CPU test covers it (tests/test_qwen4_idx_rows_cpu.cpp).
#include <algorithm>
#include <cstddef>

namespace xe2 {

// [rows, score_stride] FP32 scores stay within this many bytes, so topk512 reads them from B70's 24 MiB L2.
inline constexpr size_t kIdxScoreL2Bytes = 12u << 20;

// Floats in d_idx_scores_ for max_batch rows of max_groups compressed groups: min(max_batch, 128) rows as before, and
// for max_batch > 128 at least kIdxScoreL2Bytes, never more than max_batch rows.
inline size_t qwen4_idx_scores_floats(int max_batch, size_t max_groups) {
    return std::min((size_t)max_batch * max_groups, std::max((size_t)128 * max_groups, kIdxScoreL2Bytes / sizeof(float)));
}

// Rows per launch. Decode keeps 128. Prefill keeps the old fixed tile (128, 64 above stride 24576, 32 above 49152) as a
// floor and takes up to M rows that fit kIdxScoreL2Bytes: 1536 at score_stride 2048 (an 8K context). With M <= max_batch
// and score_stride <= max_groups, min(q_tile, M) rows always fit qwen4_idx_scores_floats(max_batch, max_groups).
inline int qwen4_idx_q_tile(int M, bool prefill, int score_stride) {
    int q_tile = 128;
    if (prefill) {
        if (score_stride > 49152) q_tile = 32;
        else if (score_stride > 24576) q_tile = 64;
        q_tile = std::max(q_tile, (int)std::min(kIdxScoreL2Bytes / sizeof(float) / (size_t)score_stride, (size_t)M));
    }
    return q_tile;
}

} // namespace xe2
