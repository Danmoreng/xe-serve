// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include <algorithm>
#include <cstdint>

namespace xe2 {

// Depth bucket and split count for Qwen4 QSA attention. Must stay identical to
// Qwen4Engine::depth_bucket / bucket_splits and the kernel row_splits ladder.
inline int q4_depth_bucket(int pos_max) {
    if (pos_max < 128)   return 0;
    if (pos_max < 2051)  return 1;
    if (pos_max < 8192)  return 2;
    if (pos_max < 32768) return 3;
    if (pos_max < 65536) return 4;
    return 5;
}

inline int q4_bucket_splits(int bucket) {
    return (bucket == 0) ? 4 : ((bucket == 1) ? 16 : 32);
}

// Per-row split count inside attn_gqa_bf16_d256_pf, attn_gqa_xmx_d256,
// qwen4_ms_attn_gqa_bf16_d256_s1, and qwen4_ms_attn_gqa_xmx_d256_s1 (sliding_window == 0).
inline int q4_bf16_row_splits(int pos, int num_splits) {
    const int rs = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                   ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
    return std::min(rs, num_splits);
}

enum class Q4MsAttnMode : uint8_t {
    FallbackPerSpan = 0, // Use per-span loop (mixed dense+sparse, or XMX required but ms XMX kernel absent)
    DenseInt8       = 1, // qwen4_ms_attn_gqa_i8_d256_s1
    DenseBf16Xmx    = 2, // qwen4_ms_attn_gqa_xmx_d256_s1 (bit-exact with attn_gqa_xmx_d256 across b=0, b=1, mixed b=0+1)
    DenseBf16Scalar = 3, // qwen4_ms_attn_gqa_bf16_d256_s1 (bit-exact with attn_gqa_bf16_d256_pf when attn_xmx=false or gqa!=8)
    Sparse          = 4, // qwen4_ms_idx_score_f32 + topk512 + qwen4_ms_qsa_sparse_s1[_i8]
};

struct Q4MsAttnPlan {
    Q4MsAttnMode mode = Q4MsAttnMode::FallbackPerSpan;
    int num_splits = 1;
};

// M3 XMX BF16 decode attention (attn_gqa_xmx_d256 / qwen4_ms_attn_gqa_xmx_d256_s1) processes up to
// 8 GQA query heads per work-group across n_hg = ceil(gqa / 8) work-groups per KV head. Supports
// both Qwen4-35B-A3B (gqa = 8 -> n_hg = 1) and Qwen3.8-Flash-Next (gqa = 12 -> n_hg = 2).
inline constexpr bool q4_xmx_attn_gqa_supported(int gqa, int D) {
    return D == 256 && gqa >= 8 && gqa <= 16;
}

inline constexpr uint32_t q4_xmx_attn_grid_y(int Hkv, int gqa) {
    return static_cast<uint32_t>(Hkv * ((gqa + 7) / 8));
}

// Choose the multi-slot QSA attention path so every row executes the exact same arithmetic as
// single-slot launch_qsa (and the per-span loop). Because q4_bucket_splits(0) == 4 (> 1),
// single-slot BF16 GQA in [8..16] D=256 runs attn_gqa_xmx_d256 for BOTH bucket 0 (pos < 128) and
// bucket 1 (128 <= pos < 2051) whenever attn_xmx is enabled. Multi-slot therefore selects
// qwen4_ms_attn_gqa_xmx_d256_s1 across bucket 0, bucket 1, and mixed bucket 0+1 (where
// pos < 128 rows run row_splits=1 and idle splits are skipped by stage 2 identically to
// num_splits=4). If attn_xmx is enabled but the loaded kernel pack lacks
// qwen4_ms_attn_gqa_xmx_d256_s1, fail safe to FallbackPerSpan rather than silently running
// scalar BF16 against single-slot XMX.
inline Q4MsAttnPlan q4_plan_ms_attn(bool ms_rows, bool kv_int8, bool attn_xmx, bool has_ms_xmx,
                                    int ms_min_b, int ms_max_b, int M, int max_sparse_rows,
                                    int gqa, int D) {
    if (!ms_rows) return {Q4MsAttnMode::FallbackPerSpan, 1};
    if (ms_max_b < 2) {
        const int num_splits = q4_bucket_splits(ms_max_b);
        if (kv_int8) return {Q4MsAttnMode::DenseInt8, num_splits};
        const bool want_xmx = attn_xmx && num_splits > 1 && q4_xmx_attn_gqa_supported(gqa, D);
        if (want_xmx) {
            if (!has_ms_xmx) return {Q4MsAttnMode::FallbackPerSpan, 1};
            return {Q4MsAttnMode::DenseBf16Xmx, num_splits};
        }
        return {Q4MsAttnMode::DenseBf16Scalar, num_splits};
    }
    if (ms_min_b >= 2 && M <= max_sparse_rows) {
        return {Q4MsAttnMode::Sparse, std::min(q4_bucket_splits(ms_max_b), 64)};
    }
    return {Q4MsAttnMode::FallbackPerSpan, 1};
}

} // namespace xe2
