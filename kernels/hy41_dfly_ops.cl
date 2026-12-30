// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// @parity-family: hy41_decode_prefill_verify

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#include "dg2_block_io.h"

// ============================================================================================================
// Hy4.1-flash DFly2.1 5-layer speculative drafter Xe2 OpenCL kernels.
// Target: bmg_g21 / bmg_g31 / portable SPIR-V, 0 B register spill, zero FP64, SG=16 everywhere.
// Implements:
//   1. hy41_dfly_embed_block_bf16      - single-stream block token embedding lookup [B, H]
//   2. hy41_dfly_fuse012_prep_bf16     - fused RMSNorm + concat(enorm(embed[0]), hnorm(target_hidden)) -> [2*H]
//   3. hy41_dfly_fuse012_apply_bf16    - gated residual fusion into slots 0, 1, 2 (fuse012)
//   4. hy41_dfly_lc_prep_bf16          - fused RMSNorm + concat(hidden_norm(h[s]), embed_norm(emb[prev])) -> [2*H]
//   5. hy41_dfly_lc_gate_up_swiglu_bf16- INT4 g128 symmetric gate_proj + up_proj + plain SwiGLU
//   6. hy41_dfly_lc_down_bf16          - INT4 g128 symmetric down_proj (3072 -> rank=128)
//   7. hy41_dfly_lc_out_add_f32        - INT4 g128 symmetric out_proj (128 -> vocab) * slot_scale + base_logits
//   8. hy41_dfly_fp8_lm_head_f32          - FP8 E4M3 128x128 block-scaled DFly lm_head -> FP32 logits [M, V]
//   9. hy41_dfly_fp8_linear_mr_bf16       - multi-row (M<=16) weight-reusing FP8 128x128 linear -> BF16 [M, N]
//  10. hy41_dfly_fp8_lm_head_mr_f32       - multi-row (M<=16) weight-reusing FP8 128x128 lm_head -> FP32 [M, V]
//  11. hy41_dfly_argmax_val_s2_f32        - batched finite-safe stage-2 argmax outputting (val, global_id)
//  12. hy41_dfly_verify_from_argmax       - 1-WG GPU greedy verifier (64 B D2H instead of 4.35 MB logits!)
//  13. hy41_dfly_build_idx_table          - GPU sparse-index table builder for DFly (zero host sync)
//  14. hy41_dfly_rope_meta_bf16           - position-indirect interleaved RoPE reading start_pos = step_meta[0]
//  15. hy41_dfly_kv_store_meta_bf16       - position-indirect KV latent + RoPE store reading start_pos = step_meta[0]
//  16. hy41_dfly_mla_attn_g8_split_meta_bf16 - position-indirect 8-head shared-KV split-KV absorbed MLA attention
// ============================================================================================================

#define SG 16

inline float dfly_bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort dfly_f2bf(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float dfly_bfr(float f) { return dfly_bf2f(dfly_f2bf(f)); }
inline float dfly_e4m3_to_f(uint c) {
    ushort h = (ushort)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
    return convert_float(as_half(h)) * 256.0f;
}
inline float dfly_silu_f(float g) { return g / (1.0f + exp(-g)); }

// ------------------------------------------------------------------------------------------------------------
// 1. Single-stream block embedding lookup: out[b, j] = embed[block_ids[b], j]
//    Grid: (ceil(B * H / 128), 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_embed_block_bf16(const global int* block_ids,
                                       const global ushort* embed,
                                       global ushort* out,
                                       const int H, const int B) {
    const int gid = get_global_id(0);
    const int total = B * H;
    if (gid >= total) return;
    const int b = gid / H;
    const int j = gid % H;
    const int tok = block_ids[b];
    out[(size_t)b * (size_t)H + (size_t)j] = embed[(size_t)tok * (size_t)H + (size_t)j];
}

// ------------------------------------------------------------------------------------------------------------
// 2. fuse012 prep: 2 WGs of 128 WI produce cat_out [2 * H] in one launch:
//    WG 0 -> RMSNorm(embed0, enorm, eps) into cat_out[0 .. H-1]
//    WG 1 -> RMSNorm(target_hidden, hnorm, eps) into cat_out[H .. 2*H-1]
//    Matches HYV4FlashRMSNorm cast-before-weight-mul order.
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_fuse012_prep_bf16(const global ushort* embed0,
                                        const global ushort* target_hidden,
                                        const global ushort* enorm,
                                        const global ushort* hnorm,
                                        global ushort* cat_out,
                                        const int H, const float eps) {
    const int which = get_group_id(0);
    const int lid = get_local_id(0);
    const global ushort* x = (which == 0) ? embed0 : target_hidden;
    const global ushort* w = (which == 0) ? enorm : hnorm;
    global ushort* y = cat_out + (size_t)which * (size_t)H;

    local float part[8];
    float sq = 0.0f;
    for (int i = lid; i < H; i += 128) {
        float v = dfly_bf2f(x[i]);
        sq = fma(v, v, sq);
    }
    sq = sub_group_reduce_add(sq);
    if (get_sub_group_local_id() == 0) part[get_sub_group_id()] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = rsqrt(tot / (float)H + eps);
    for (int i = lid; i < H; i += 128) {
        float normed = dfly_bfr(dfly_bf2f(x[i]) * r);
        y[i] = dfly_f2bf(dfly_bf2f(w[i]) * normed);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 3. fuse012 apply: add gated eh_proj output `fused [H]` into block rows 0, 1, 2 of `hidden [B, H]`.
//    Grid: (ceil(H / 128), 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_fuse012_apply_bf16(global ushort* hidden,
                                         const global ushort* fused,
                                         const global ushort* gate0,
                                         const global ushort* gate1,
                                         const global ushort* gate2,
                                         const int H, const int B, const int use_fuse012) {
    const int j = get_global_id(0);
    if (j >= H) return;
    const float fv = dfly_bf2f(fused[j]);
    hidden[j] = dfly_f2bf(fma(dfly_bf2f(gate0[j]), fv, dfly_bf2f(hidden[j])));
    if (use_fuse012) {
        if (B > 1) {
            const size_t idx1 = (size_t)H + (size_t)j;
            hidden[idx1] = dfly_f2bf(fma(dfly_bf2f(gate1[j]), fv, dfly_bf2f(hidden[idx1])));
        }
        if (B > 2) {
            const size_t idx2 = (size_t)(2 * H) + (size_t)j;
            hidden[idx2] = dfly_f2bf(fma(dfly_bf2f(gate2[j]), fv, dfly_bf2f(hidden[idx2])));
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 4. Logit-correction prep: 2 WGs of 128 WI produce cat_out [2 * H] with zero host sync:
//    WG 0 -> RMSNorm(hidden_row, hidden_norm, eps) into cat_out[0 .. H-1]
//    WG 1 -> RMSNorm(embed_tokens[prev_tok_ptr[0]], embed_norm, eps) into cat_out[H .. 2*H-1]
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_lc_prep_bf16(const global ushort* hidden_row,
                                   const global int* prev_tok_ptr,
                                   const global ushort* embed_tokens,
                                   const global ushort* hidden_norm,
                                   const global ushort* embed_norm,
                                   global ushort* cat_out,
                                   const int H, const float eps) {
    const int which = get_group_id(0);
    const int lid = get_local_id(0);
    const global ushort* x = (which == 0)
        ? hidden_row
        : (embed_tokens + (size_t)prev_tok_ptr[0] * (size_t)H);
    const global ushort* w = (which == 0) ? hidden_norm : embed_norm;
    global ushort* y = cat_out + (size_t)which * (size_t)H;

    local float part[8];
    if ((H & 7) == 0 && H <= 4096) {
        const int n_vec = H >> 3;
        const global uint4* x4 = (const global uint4*)x;
        const global uint4* w4 = (const global uint4*)w;
        global uint4* y4 = (global uint4*)y;
        uint4 x_buf[4];
        float sq = 0.0f;
        int n_iters = 0;
        for (int v = lid; v < n_vec; v += 128) {
            const uint4 u = x4[v];
            x_buf[n_iters++] = u;
            const float f0 = as_float(u.s0 << 16);
            const float f1 = as_float(u.s0 & 0xFFFF0000u);
            const float f2 = as_float(u.s1 << 16);
            const float f3 = as_float(u.s1 & 0xFFFF0000u);
            const float f4 = as_float(u.s2 << 16);
            const float f5 = as_float(u.s2 & 0xFFFF0000u);
            const float f6 = as_float(u.s3 << 16);
            const float f7 = as_float(u.s3 & 0xFFFF0000u);
            sq = fma(f0, f0, sq); sq = fma(f1, f1, sq);
            sq = fma(f2, f2, sq); sq = fma(f3, f3, sq);
            sq = fma(f4, f4, sq); sq = fma(f5, f5, sq);
            sq = fma(f6, f6, sq); sq = fma(f7, f7, sq);
        }
        sq = sub_group_reduce_add(sq);
        if (get_sub_group_local_id() == 0) part[get_sub_group_id()] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += part[i];
        const float r = rsqrt(tot / (float)H + eps);
        for (int c = 0; c < n_iters; ++c) {
            const int v = lid + c * 128;
            const uint4 u = x_buf[c];
            const uint4 wu = w4[v];
            const ushort o0 = dfly_f2bf(as_float(wu.s0 << 16)         * dfly_bfr(as_float(u.s0 << 16)         * r));
            const ushort o1 = dfly_f2bf(as_float(wu.s0 & 0xFFFF0000u) * dfly_bfr(as_float(u.s0 & 0xFFFF0000u) * r));
            const ushort o2 = dfly_f2bf(as_float(wu.s1 << 16)         * dfly_bfr(as_float(u.s1 << 16)         * r));
            const ushort o3 = dfly_f2bf(as_float(wu.s1 & 0xFFFF0000u) * dfly_bfr(as_float(u.s1 & 0xFFFF0000u) * r));
            const ushort o4 = dfly_f2bf(as_float(wu.s2 << 16)         * dfly_bfr(as_float(u.s2 << 16)         * r));
            const ushort o5 = dfly_f2bf(as_float(wu.s2 & 0xFFFF0000u) * dfly_bfr(as_float(u.s2 & 0xFFFF0000u) * r));
            const ushort o6 = dfly_f2bf(as_float(wu.s3 << 16)         * dfly_bfr(as_float(u.s3 << 16)         * r));
            const ushort o7 = dfly_f2bf(as_float(wu.s3 & 0xFFFF0000u) * dfly_bfr(as_float(u.s3 & 0xFFFF0000u) * r));
            y4[v] = (uint4)((uint)o0 | ((uint)o1 << 16),
                            (uint)o2 | ((uint)o3 << 16),
                            (uint)o4 | ((uint)o5 << 16),
                            (uint)o6 | ((uint)o7 << 16));
        }
        return;
    }

    float sq = 0.0f;
    for (int i = lid; i < H; i += 128) {
        float v = dfly_bf2f(x[i]);
        sq = fma(v, v, sq);
    }
    sq = sub_group_reduce_add(sq);
    if (get_sub_group_local_id() == 0) part[get_sub_group_id()] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = rsqrt(tot / (float)H + eps);
    for (int i = lid; i < H; i += 128) {
        float normed = dfly_bfr(dfly_bf2f(x[i]) * r);
        y[i] = dfly_f2bf(dfly_bf2f(w[i]) * normed);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 5. Logit-correction INT4 g128 symmetric gate_proj + up_proj + fused plain SwiGLU (M = 1).
//    x: BF16 [K=6144], gate/up_packed: uint32 [N=3072, K/8], gate/up_scale: BF16 [N=3072, K/128].
//    1 SG (16 lanes) computes 2 output rows (n0, n1) sharing uint4 x4 loads + 16-lane coalesced scale preload
//    (eliminates 15/16 redundant scale loads & halves x4 traffic, 2x weight latency hiding!).
//    Grid: (ceil(N / 8), 1, 1), Local: (64, 1, 1) (4 SGs x 2 rows = 8 rows/WG).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_lc_gate_up_swiglu_bf16(const global ushort* x,
                                             const global uint* gate_packed,
                                             const global ushort* gate_scale,
                                             const global uint* up_packed,
                                             const global ushort* up_scale,
                                             global ushort* out,
                                             const int N, const int K) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0 = (int)get_group_id(0) * 8 + sg * 2;
    if (n0 >= N) return;
    const int n1 = n0 + 1;
    const bool has_n1 = (n1 < N);
    const int n1_safe = has_n1 ? n1 : n0;

    const int k_words = K >> 3;
    const int k_groups = K >> 7;
    const global uint* gp0 = gate_packed + (size_t)n0 * (size_t)k_words;
    const global uint* up0 = up_packed + (size_t)n0 * (size_t)k_words;
    const global ushort* gs0 = gate_scale + (size_t)n0 * (size_t)k_groups;
    const global ushort* us0 = up_scale + (size_t)n0 * (size_t)k_groups;

    const global uint* gp1 = gate_packed + (size_t)n1_safe * (size_t)k_words;
    const global uint* up1 = up_packed + (size_t)n1_safe * (size_t)k_words;
    const global ushort* gs1 = gate_scale + (size_t)n1_safe * (size_t)k_groups;
    const global ushort* us1 = up_scale + (size_t)n1_safe * (size_t)k_groups;
    const global uint4* x4 = (const global uint4*)x;

    float g_acc0 = 0.0f, u_acc0 = 0.0f;
    float g_acc1 = 0.0f, u_acc1 = 0.0f;
    for (int gb = 0; gb < k_groups; gb += 16) {
        const int g_idx = gb + lane;
        const float gs0_l = (g_idx < k_groups) ? dfly_bf2f(gs0[g_idx]) : 0.0f;
        const float us0_l = (g_idx < k_groups) ? dfly_bf2f(us0[g_idx]) : 0.0f;
        const float gs1_l = (g_idx < k_groups) ? dfly_bf2f(gs1[g_idx]) : 0.0f;
        const float us1_l = (g_idx < k_groups) ? dfly_bf2f(us1[g_idx]) : 0.0f;
        const int g_end = min(gb + 16, k_groups);
        for (int g = gb; g < g_end; ++g) {
            const int widx = (g << 4) + lane;
            const uint4 xv = x4[widx];
            const uint gw0 = gp0[widx];
            const uint uw0 = up0[widx];
            const uint gw1 = gp1[widx];
            const uint uw1 = up1[widx];

            const float x0 = dfly_bf2f((ushort)(xv.s0 & 0xFFFFu));
            const float x1 = dfly_bf2f((ushort)(xv.s0 >> 16));
            const float x2 = dfly_bf2f((ushort)(xv.s1 & 0xFFFFu));
            const float x3 = dfly_bf2f((ushort)(xv.s1 >> 16));
            const float x4f = dfly_bf2f((ushort)(xv.s2 & 0xFFFFu));
            const float x5 = dfly_bf2f((ushort)(xv.s2 >> 16));
            const float x6 = dfly_bf2f((ushort)(xv.s3 & 0xFFFFu));
            const float x7 = dfly_bf2f((ushort)(xv.s3 >> 16));

            float gb0 = 0.0f, ub0 = 0.0f;
            float gb1 = 0.0f, ub1 = 0.0f;
            gb0 = fma(x0,  (float)((int)(gw0 & 0xFu) - 8),         gb0);
            ub0 = fma(x0,  (float)((int)(uw0 & 0xFu) - 8),         ub0);
            gb1 = fma(x0,  (float)((int)(gw1 & 0xFu) - 8),         gb1);
            ub1 = fma(x0,  (float)((int)(uw1 & 0xFu) - 8),         ub1);

            gb0 = fma(x1,  (float)((int)((gw0 >> 4) & 0xFu) - 8),  gb0);
            ub0 = fma(x1,  (float)((int)((uw0 >> 4) & 0xFu) - 8),  ub0);
            gb1 = fma(x1,  (float)((int)((gw1 >> 4) & 0xFu) - 8),  gb1);
            ub1 = fma(x1,  (float)((int)((uw1 >> 4) & 0xFu) - 8),  ub1);

            gb0 = fma(x2,  (float)((int)((gw0 >> 8) & 0xFu) - 8),  gb0);
            ub0 = fma(x2,  (float)((int)((uw0 >> 8) & 0xFu) - 8),  ub0);
            gb1 = fma(x2,  (float)((int)((gw1 >> 8) & 0xFu) - 8),  gb1);
            ub1 = fma(x2,  (float)((int)((uw1 >> 8) & 0xFu) - 8),  ub1);

            gb0 = fma(x3,  (float)((int)((gw0 >> 12) & 0xFu) - 8), gb0);
            ub0 = fma(x3,  (float)((int)((uw0 >> 12) & 0xFu) - 8), ub0);
            gb1 = fma(x3,  (float)((int)((gw1 >> 12) & 0xFu) - 8), gb1);
            ub1 = fma(x3,  (float)((int)((uw1 >> 12) & 0xFu) - 8), ub1);

            gb0 = fma(x4f, (float)((int)((gw0 >> 16) & 0xFu) - 8), gb0);
            ub0 = fma(x4f, (float)((int)((uw0 >> 16) & 0xFu) - 8), ub0);
            gb1 = fma(x4f, (float)((int)((gw1 >> 16) & 0xFu) - 8), gb1);
            ub1 = fma(x4f, (float)((int)((uw1 >> 16) & 0xFu) - 8), ub1);

            gb0 = fma(x5,  (float)((int)((gw0 >> 20) & 0xFu) - 8), gb0);
            ub0 = fma(x5,  (float)((int)((uw0 >> 20) & 0xFu) - 8), ub0);
            gb1 = fma(x5,  (float)((int)((gw1 >> 20) & 0xFu) - 8), gb1);
            ub1 = fma(x5,  (float)((int)((uw1 >> 20) & 0xFu) - 8), ub1);

            gb0 = fma(x6,  (float)((int)((gw0 >> 24) & 0xFu) - 8), gb0);
            ub0 = fma(x6,  (float)((int)((uw0 >> 24) & 0xFu) - 8), ub0);
            gb1 = fma(x6,  (float)((int)((gw1 >> 24) & 0xFu) - 8), gb1);
            ub1 = fma(x6,  (float)((int)((uw1 >> 24) & 0xFu) - 8), ub1);

            gb0 = fma(x7,  (float)((int)((gw0 >> 28) & 0xFu) - 8), gb0);
            ub0 = fma(x7,  (float)((int)((uw0 >> 28) & 0xFu) - 8), ub0);
            gb1 = fma(x7,  (float)((int)((gw1 >> 28) & 0xFu) - 8), gb1);
            ub1 = fma(x7,  (float)((int)((uw1 >> 28) & 0xFu) - 8), ub1);

            const uint gl = (uint)(g - gb);
            g_acc0 = fma(gb0, sub_group_broadcast(gs0_l, gl), g_acc0);
            u_acc0 = fma(ub0, sub_group_broadcast(us0_l, gl), u_acc0);
            g_acc1 = fma(gb1, sub_group_broadcast(gs1_l, gl), g_acc1);
            u_acc1 = fma(ub1, sub_group_broadcast(us1_l, gl), u_acc1);
        }
    }
    g_acc0 = sub_group_reduce_add(g_acc0);
    u_acc0 = sub_group_reduce_add(u_acc0);
    g_acc1 = sub_group_reduce_add(g_acc1);
    u_acc1 = sub_group_reduce_add(u_acc1);
    if (lane == 0) {
        out[n0] = dfly_f2bf(dfly_silu_f(g_acc0) * u_acc0);
        if (has_n1) out[n1] = dfly_f2bf(dfly_silu_f(g_acc1) * u_acc1);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 6. Logit-correction INT4 g128 symmetric down_proj (M = 1): [K=3072] -> [N=128] BF16.
//    Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_lc_down_bf16(const global ushort* x,
                                   const global uint* w_packed,
                                   const global ushort* w_scale,
                                   global ushort* out,
                                   const int N, const int K) {
    const int n = get_global_id(0) / SG;
    const int lane = get_sub_group_local_id();
    if (n >= N) return;
    const int k_words = K >> 3;
    const int k_groups = K >> 7;
    const global uint* wp = w_packed + (size_t)n * (size_t)k_words;
    const global ushort* ws = w_scale + (size_t)n * (size_t)k_groups;
    const global uint4* x4 = (const global uint4*)x;

    float acc = 0.0f;
    for (int g = 0; g < k_groups; ++g) {
        const int widx = (g << 4) + lane;
        const uint4 xv = x4[widx];
        const uint wv = wp[widx];
        float blk = 0.0f;
        blk = fma(dfly_bf2f((ushort)(xv.s0 & 0xFFFFu)), (float)((int)(wv & 0xFu) - 8),         blk);
        blk = fma(dfly_bf2f((ushort)(xv.s0 >> 16)),     (float)((int)((wv >> 4) & 0xFu) - 8),  blk);
        blk = fma(dfly_bf2f((ushort)(xv.s1 & 0xFFFFu)), (float)((int)((wv >> 8) & 0xFu) - 8),  blk);
        blk = fma(dfly_bf2f((ushort)(xv.s1 >> 16)),     (float)((int)((wv >> 12) & 0xFu) - 8), blk);
        blk = fma(dfly_bf2f((ushort)(xv.s2 & 0xFFFFu)), (float)((int)((wv >> 16) & 0xFu) - 8), blk);
        blk = fma(dfly_bf2f((ushort)(xv.s2 >> 16)),     (float)((int)((wv >> 20) & 0xFu) - 8), blk);
        blk = fma(dfly_bf2f((ushort)(xv.s3 & 0xFFFFu)), (float)((int)((wv >> 24) & 0xFu) - 8), blk);
        blk = fma(dfly_bf2f((ushort)(xv.s3 >> 16)),     (float)((int)((wv >> 28) & 0xFu) - 8), blk);
        acc = fma(blk, dfly_bf2f(ws[g]), acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) out[n] = dfly_f2bf(acc);
}

// ------------------------------------------------------------------------------------------------------------
// 7. Logit-correction INT4 g128 out_proj (rank=128 -> vocab=120832) * slot_scale[slot] + base_logits -> FP32.
//    Fast single-group path when K == 128 (standard DFly2.1 rank=128): 1 uint4 + 1 uint load per lane.
//    Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_lc_out_add_f32(const global ushort* low_rank,
                                     const global uint* w_packed,
                                     const global ushort* w_scale,
                                     const global ushort* slot_scale,
                                     const global float* base_logits,
                                     global float* out_logits,
                                     const int slot, const int N, const int K) {
    const int n = get_global_id(0) / SG;
    const int lane = get_sub_group_local_id();
    if (n >= N) return;
    const int k_words = K >> 3;
    const int k_groups = K >> 7;
    const global uint* wp = w_packed + (size_t)n * (size_t)k_words;
    const global ushort* ws = w_scale + (size_t)n * (size_t)k_groups;
    const global uint4* x4 = (const global uint4*)low_rank;

    float acc = 0.0f;
    for (int g = 0; g < k_groups; ++g) {
        const int widx = (g << 4) + lane;
        const uint4 xv = x4[widx];
        const uint wv = wp[widx];
        float blk = 0.0f;
        blk = fma(dfly_bf2f((ushort)(xv.s0 & 0xFFFFu)), (float)((int)(wv & 0xFu) - 8),         blk);
        blk = fma(dfly_bf2f((ushort)(xv.s0 >> 16)),     (float)((int)((wv >> 4) & 0xFu) - 8),  blk);
        blk = fma(dfly_bf2f((ushort)(xv.s1 & 0xFFFFu)), (float)((int)((wv >> 8) & 0xFu) - 8),  blk);
        blk = fma(dfly_bf2f((ushort)(xv.s1 >> 16)),     (float)((int)((wv >> 12) & 0xFu) - 8), blk);
        blk = fma(dfly_bf2f((ushort)(xv.s2 & 0xFFFFu)), (float)((int)((wv >> 16) & 0xFu) - 8), blk);
        blk = fma(dfly_bf2f((ushort)(xv.s2 >> 16)),     (float)((int)((wv >> 20) & 0xFu) - 8), blk);
        blk = fma(dfly_bf2f((ushort)(xv.s3 & 0xFFFFu)), (float)((int)((wv >> 24) & 0xFu) - 8), blk);
        blk = fma(dfly_bf2f((ushort)(xv.s3 >> 16)),     (float)((int)((wv >> 28) & 0xFu) - 8), blk);
        acc = fma(blk, dfly_bf2f(ws[g]), acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) {
        const float ss = dfly_bf2f(slot_scale[slot]);
        out_logits[n] = fma(acc, ss, base_logits[n]);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 8. FP8 E4M3 128x128 block-scaled DFly lm_head -> FP32 logits [M, N].
//    Vectorized uint4 (8xBF16) + uint2 (8xFP8) burst loads for >= 90% MBU at M=1..3 (M>=4 uses XMX out_f32=1).
//    Grid: (ceil(N / 8), M, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_fp8_lm_head_f32(const global ushort* x,
                                      const global uchar* w,
                                      const global ushort* w_scale,
                                      global float* logits,
                                      const int M, const int N, const int K) {
    const int n = get_global_id(0) / SG;
    const int m = get_global_id(1);
    const int lane = get_sub_group_local_id();
    if (n >= N || m >= M) return;
    const int k_blocks = (K + 127) >> 7;
    const int nb = n >> 7;
    const global ushort* xr = x + (size_t)m * (size_t)K;
    const global uchar* wr = w + (size_t)n * (size_t)K;
    const global ushort* sr = w_scale + (size_t)nb * (size_t)k_blocks;

    float acc = 0.0f;
    if ((K & 127) == 0) {
        const global uint4* x4 = (const global uint4*)xr;
        const global uint2* w2 = (const global uint2*)wr;
        for (int kb = 0; kb < k_blocks; ++kb) {
            const float sc = dfly_bf2f(sr[kb]);
            const int idx = (kb << 4) + lane;
            const uint4 xv = x4[idx];
            const uint2 wv = w2[idx];
            float blk = 0.0f;
            blk = fma(dfly_bf2f((ushort)(xv.s0 & 0xFFFFu)), dfly_e4m3_to_f(wv.s0 & 0xFFu),         blk);
            blk = fma(dfly_bf2f((ushort)(xv.s0 >> 16)),     dfly_e4m3_to_f((wv.s0 >> 8) & 0xFFu),  blk);
            blk = fma(dfly_bf2f((ushort)(xv.s1 & 0xFFFFu)), dfly_e4m3_to_f((wv.s0 >> 16) & 0xFFu), blk);
            blk = fma(dfly_bf2f((ushort)(xv.s1 >> 16)),     dfly_e4m3_to_f((wv.s0 >> 24) & 0xFFu), blk);
            blk = fma(dfly_bf2f((ushort)(xv.s2 & 0xFFFFu)), dfly_e4m3_to_f(wv.s1 & 0xFFu),         blk);
            blk = fma(dfly_bf2f((ushort)(xv.s2 >> 16)),     dfly_e4m3_to_f((wv.s1 >> 8) & 0xFFu),  blk);
            blk = fma(dfly_bf2f((ushort)(xv.s3 & 0xFFFFu)), dfly_e4m3_to_f((wv.s1 >> 16) & 0xFFu), blk);
            blk = fma(dfly_bf2f((ushort)(xv.s3 >> 16)),     dfly_e4m3_to_f((wv.s1 >> 24) & 0xFFu), blk);
            acc = fma(blk, sc, acc);
        }
    } else {
        for (int kb = 0; kb < k_blocks; ++kb) {
            const float sc = dfly_bf2f(sr[kb]);
            const int k0 = kb << 7;
            const int kend = min(k0 + 128, K);
            float blk = 0.0f;
            for (int k = k0 + lane; k < kend; k += SG) {
                blk = fma(dfly_bf2f(xr[k]), dfly_e4m3_to_f((uint)wr[k]), blk);
            }
            acc = fma(blk, sc, acc);
        }
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) logits[(size_t)m * (size_t)N + (size_t)n] = acc;
}

// ------------------------------------------------------------------------------------------------------------
// Helper for multi-row FP8 E4M3 128x128 weight-reusing dot product (one 128-element K-block across 1 row).
// Exact same FMA order as hy41_fp8_b128_linear_bf16 / hy41_dfly_fp8_lm_head_f32 (ndiff=0).
// ------------------------------------------------------------------------------------------------------------
inline float dfly_fp8_blk8_dot(const uint4 xv,
                               const float w0, const float w1, const float w2, const float w3,
                               const float w4, const float w5, const float w6, const float w7) {
    float blk = 0.0f;
    blk = fma(dfly_bf2f((ushort)(xv.s0 & 0xFFFFu)), w0, blk);
    blk = fma(dfly_bf2f((ushort)(xv.s0 >> 16)),     w1, blk);
    blk = fma(dfly_bf2f((ushort)(xv.s1 & 0xFFFFu)), w2, blk);
    blk = fma(dfly_bf2f((ushort)(xv.s1 >> 16)),     w3, blk);
    blk = fma(dfly_bf2f((ushort)(xv.s2 & 0xFFFFu)), w4, blk);
    blk = fma(dfly_bf2f((ushort)(xv.s2 >> 16)),     w5, blk);
    blk = fma(dfly_bf2f((ushort)(xv.s3 & 0xFFFFu)), w6, blk);
    blk = fma(dfly_bf2f((ushort)(xv.s3 >> 16)),     w7, blk);
    return blk;
}

// ------------------------------------------------------------------------------------------------------------
// 9. Multi-row (M <= 16) weight-reusing FP8 E4M3 128x128 block-scaled linear -> BF16 [M, N].
//    Reads each weight row W[n, :] ONCE per 8-row tile (cuts DFly HBM traffic ~8x vs gy=M!).
//    Grid: (ceil(N / 8), ceil(M / 8), 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_fp8_linear_mr_bf16(const global ushort* x,
                                         const global uchar* w,
                                         const global ushort* w_scale,
                                         global ushort* y,
                                         const int M, const int N, const int K) {
    const int n = get_global_id(0) / SG;
    const int m0 = (int)get_group_id(1) * 8;
    const int lane = get_sub_group_local_id();
    if (n >= N || m0 >= M) return;

    const int m_cnt = min(8, M - m0);
    const int k_blocks = (K + 127) >> 7;
    const int nb = n >> 7;
    const global uchar* wr = w + (size_t)n * (size_t)K;
    const global ushort* sr = w_scale + (size_t)nb * (size_t)k_blocks;

    const int r0 = m0;
    const int r1 = (m_cnt > 1) ? (m0 + 1) : m0;
    const int r2 = (m_cnt > 2) ? (m0 + 2) : m0;
    const int r3 = (m_cnt > 3) ? (m0 + 3) : m0;
    const int r4 = (m_cnt > 4) ? (m0 + 4) : m0;
    const int r5 = (m_cnt > 5) ? (m0 + 5) : m0;
    const int r6 = (m_cnt > 6) ? (m0 + 6) : m0;
    const int r7 = (m_cnt > 7) ? (m0 + 7) : m0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if ((K & 127) == 0) {
        const size_t k_vec = (size_t)(K >> 3);
        const global uint4* x4 = (const global uint4*)x;
        const global uint2* w2 = (const global uint2*)wr;
        for (int kb = 0; kb < k_blocks; ++kb) {
            const float sc = dfly_bf2f(sr[kb]);
            const int idx = (kb << 4) + lane;
            const uint2 wv = w2[idx];
            const float w0 = dfly_e4m3_to_f(wv.s0 & 0xFFu);
            const float w1 = dfly_e4m3_to_f((wv.s0 >> 8) & 0xFFu);
            const float w2f = dfly_e4m3_to_f((wv.s0 >> 16) & 0xFFu);
            const float w3 = dfly_e4m3_to_f((wv.s0 >> 24) & 0xFFu);
            const float w4 = dfly_e4m3_to_f(wv.s1 & 0xFFu);
            const float w5 = dfly_e4m3_to_f((wv.s1 >> 8) & 0xFFu);
            const float w6 = dfly_e4m3_to_f((wv.s1 >> 16) & 0xFFu);
            const float w7 = dfly_e4m3_to_f((wv.s1 >> 24) & 0xFFu);

            a0 = fma(dfly_fp8_blk8_dot(x4[(size_t)r0 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a0);
            if (m_cnt > 1) {
                a1 = fma(dfly_fp8_blk8_dot(x4[(size_t)r1 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a1);
                if (m_cnt > 2) a2 = fma(dfly_fp8_blk8_dot(x4[(size_t)r2 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a2);
                if (m_cnt > 3) a3 = fma(dfly_fp8_blk8_dot(x4[(size_t)r3 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a3);
                if (m_cnt > 4) a4 = fma(dfly_fp8_blk8_dot(x4[(size_t)r4 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a4);
                if (m_cnt > 5) a5 = fma(dfly_fp8_blk8_dot(x4[(size_t)r5 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a5);
                if (m_cnt > 6) a6 = fma(dfly_fp8_blk8_dot(x4[(size_t)r6 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a6);
                if (m_cnt > 7) a7 = fma(dfly_fp8_blk8_dot(x4[(size_t)r7 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a7);
            }
        }
    } else {
        for (int kb = 0; kb < k_blocks; ++kb) {
            const float sc = dfly_bf2f(sr[kb]);
            const int k0 = kb << 7;
            const int kend = min(k0 + 128, K);
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
            for (int k = k0 + lane; k < kend; k += SG) {
                const float wf = dfly_e4m3_to_f((uint)wr[k]);
                b0 = fma(dfly_bf2f(x[(size_t)r0 * (size_t)K + (size_t)k]), wf, b0);
                if (m_cnt > 1) b1 = fma(dfly_bf2f(x[(size_t)r1 * (size_t)K + (size_t)k]), wf, b1);
                if (m_cnt > 2) b2 = fma(dfly_bf2f(x[(size_t)r2 * (size_t)K + (size_t)k]), wf, b2);
                if (m_cnt > 3) b3 = fma(dfly_bf2f(x[(size_t)r3 * (size_t)K + (size_t)k]), wf, b3);
                if (m_cnt > 4) b4 = fma(dfly_bf2f(x[(size_t)r4 * (size_t)K + (size_t)k]), wf, b4);
                if (m_cnt > 5) b5 = fma(dfly_bf2f(x[(size_t)r5 * (size_t)K + (size_t)k]), wf, b5);
                if (m_cnt > 6) b6 = fma(dfly_bf2f(x[(size_t)r6 * (size_t)K + (size_t)k]), wf, b6);
                if (m_cnt > 7) b7 = fma(dfly_bf2f(x[(size_t)r7 * (size_t)K + (size_t)k]), wf, b7);
            }
            a0 = fma(b0, sc, a0);
            if (m_cnt > 1) a1 = fma(b1, sc, a1);
            if (m_cnt > 2) a2 = fma(b2, sc, a2);
            if (m_cnt > 3) a3 = fma(b3, sc, a3);
            if (m_cnt > 4) a4 = fma(b4, sc, a4);
            if (m_cnt > 5) a5 = fma(b5, sc, a5);
            if (m_cnt > 6) a6 = fma(b6, sc, a6);
            if (m_cnt > 7) a7 = fma(b7, sc, a7);
        }
    }

    a0 = sub_group_reduce_add(a0);
    if (lane == 0) y[(size_t)r0 * (size_t)N + (size_t)n] = dfly_f2bf(a0);
    if (m_cnt > 1) {
        a1 = sub_group_reduce_add(a1);
        if (lane == 0) y[(size_t)r1 * (size_t)N + (size_t)n] = dfly_f2bf(a1);
    }
    if (m_cnt > 2) {
        a2 = sub_group_reduce_add(a2);
        if (lane == 0) y[(size_t)r2 * (size_t)N + (size_t)n] = dfly_f2bf(a2);
    }
    if (m_cnt > 3) {
        a3 = sub_group_reduce_add(a3);
        if (lane == 0) y[(size_t)r3 * (size_t)N + (size_t)n] = dfly_f2bf(a3);
    }
    if (m_cnt > 4) {
        a4 = sub_group_reduce_add(a4);
        if (lane == 0) y[(size_t)r4 * (size_t)N + (size_t)n] = dfly_f2bf(a4);
    }
    if (m_cnt > 5) {
        a5 = sub_group_reduce_add(a5);
        if (lane == 0) y[(size_t)r5 * (size_t)N + (size_t)n] = dfly_f2bf(a5);
    }
    if (m_cnt > 6) {
        a6 = sub_group_reduce_add(a6);
        if (lane == 0) y[(size_t)r6 * (size_t)N + (size_t)n] = dfly_f2bf(a6);
    }
    if (m_cnt > 7) {
        a7 = sub_group_reduce_add(a7);
        if (lane == 0) y[(size_t)r7 * (size_t)N + (size_t)n] = dfly_f2bf(a7);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 10. Multi-row (M <= 16) weight-reusing FP8 E4M3 128x128 DFly lm_head -> FP32 logits [M, N].
//     Reads the 354 MiB FP8 lm_head ONCE across all 7 draft slots instead of 7x!
//     Grid: (ceil(N / 8), ceil(M / 8), 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_fp8_lm_head_mr_f32(const global ushort* x,
                                         const global uchar* w,
                                         const global ushort* w_scale,
                                         global float* logits,
                                         const int M, const int N, const int K) {
    const int n = get_global_id(0) / SG;
    const int m0 = (int)get_group_id(1) * 8;
    const int lane = get_sub_group_local_id();
    if (n >= N || m0 >= M) return;

    const int m_cnt = min(8, M - m0);
    const int k_blocks = (K + 127) >> 7;
    const int nb = n >> 7;
    const global uchar* wr = w + (size_t)n * (size_t)K;
    const global ushort* sr = w_scale + (size_t)nb * (size_t)k_blocks;

    const int r0 = m0;
    const int r1 = (m_cnt > 1) ? (m0 + 1) : m0;
    const int r2 = (m_cnt > 2) ? (m0 + 2) : m0;
    const int r3 = (m_cnt > 3) ? (m0 + 3) : m0;
    const int r4 = (m_cnt > 4) ? (m0 + 4) : m0;
    const int r5 = (m_cnt > 5) ? (m0 + 5) : m0;
    const int r6 = (m_cnt > 6) ? (m0 + 6) : m0;
    const int r7 = (m_cnt > 7) ? (m0 + 7) : m0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if ((K & 127) == 0) {
        const size_t k_vec = (size_t)(K >> 3);
        const global uint4* x4 = (const global uint4*)x;
        const global uint2* w2 = (const global uint2*)wr;
        for (int kb = 0; kb < k_blocks; ++kb) {
            const float sc = dfly_bf2f(sr[kb]);
            const int idx = (kb << 4) + lane;
            const uint2 wv = w2[idx];
            const float w0 = dfly_e4m3_to_f(wv.s0 & 0xFFu);
            const float w1 = dfly_e4m3_to_f((wv.s0 >> 8) & 0xFFu);
            const float w2f = dfly_e4m3_to_f((wv.s0 >> 16) & 0xFFu);
            const float w3 = dfly_e4m3_to_f((wv.s0 >> 24) & 0xFFu);
            const float w4 = dfly_e4m3_to_f(wv.s1 & 0xFFu);
            const float w5 = dfly_e4m3_to_f((wv.s1 >> 8) & 0xFFu);
            const float w6 = dfly_e4m3_to_f((wv.s1 >> 16) & 0xFFu);
            const float w7 = dfly_e4m3_to_f((wv.s1 >> 24) & 0xFFu);

            a0 = fma(dfly_fp8_blk8_dot(x4[(size_t)r0 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a0);
            if (m_cnt > 1) {
                a1 = fma(dfly_fp8_blk8_dot(x4[(size_t)r1 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a1);
                if (m_cnt > 2) a2 = fma(dfly_fp8_blk8_dot(x4[(size_t)r2 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a2);
                if (m_cnt > 3) a3 = fma(dfly_fp8_blk8_dot(x4[(size_t)r3 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a3);
                if (m_cnt > 4) a4 = fma(dfly_fp8_blk8_dot(x4[(size_t)r4 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a4);
                if (m_cnt > 5) a5 = fma(dfly_fp8_blk8_dot(x4[(size_t)r5 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a5);
                if (m_cnt > 6) a6 = fma(dfly_fp8_blk8_dot(x4[(size_t)r6 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a6);
                if (m_cnt > 7) a7 = fma(dfly_fp8_blk8_dot(x4[(size_t)r7 * k_vec + (size_t)idx], w0, w1, w2f, w3, w4, w5, w6, w7), sc, a7);
            }
        }
    } else {
        for (int kb = 0; kb < k_blocks; ++kb) {
            const float sc = dfly_bf2f(sr[kb]);
            const int k0 = kb << 7;
            const int kend = min(k0 + 128, K);
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
            for (int k = k0 + lane; k < kend; k += SG) {
                const float wf = dfly_e4m3_to_f((uint)wr[k]);
                b0 = fma(dfly_bf2f(x[(size_t)r0 * (size_t)K + (size_t)k]), wf, b0);
                if (m_cnt > 1) b1 = fma(dfly_bf2f(x[(size_t)r1 * (size_t)K + (size_t)k]), wf, b1);
                if (m_cnt > 2) b2 = fma(dfly_bf2f(x[(size_t)r2 * (size_t)K + (size_t)k]), wf, b2);
                if (m_cnt > 3) b3 = fma(dfly_bf2f(x[(size_t)r3 * (size_t)K + (size_t)k]), wf, b3);
                if (m_cnt > 4) b4 = fma(dfly_bf2f(x[(size_t)r4 * (size_t)K + (size_t)k]), wf, b4);
                if (m_cnt > 5) b5 = fma(dfly_bf2f(x[(size_t)r5 * (size_t)K + (size_t)k]), wf, b5);
                if (m_cnt > 6) b6 = fma(dfly_bf2f(x[(size_t)r6 * (size_t)K + (size_t)k]), wf, b6);
                if (m_cnt > 7) b7 = fma(dfly_bf2f(x[(size_t)r7 * (size_t)K + (size_t)k]), wf, b7);
            }
            a0 = fma(b0, sc, a0);
            if (m_cnt > 1) a1 = fma(b1, sc, a1);
            if (m_cnt > 2) a2 = fma(b2, sc, a2);
            if (m_cnt > 3) a3 = fma(b3, sc, a3);
            if (m_cnt > 4) a4 = fma(b4, sc, a4);
            if (m_cnt > 5) a5 = fma(b5, sc, a5);
            if (m_cnt > 6) a6 = fma(b6, sc, a6);
            if (m_cnt > 7) a7 = fma(b7, sc, a7);
        }
    }

    a0 = sub_group_reduce_add(a0);
    if (lane == 0) logits[(size_t)r0 * (size_t)N + (size_t)n] = a0;
    if (m_cnt > 1) {
        a1 = sub_group_reduce_add(a1);
        if (lane == 0) logits[(size_t)r1 * (size_t)N + (size_t)n] = a1;
    }
    if (m_cnt > 2) {
        a2 = sub_group_reduce_add(a2);
        if (lane == 0) logits[(size_t)r2 * (size_t)N + (size_t)n] = a2;
    }
    if (m_cnt > 3) {
        a3 = sub_group_reduce_add(a3);
        if (lane == 0) logits[(size_t)r3 * (size_t)N + (size_t)n] = a3;
    }
    if (m_cnt > 4) {
        a4 = sub_group_reduce_add(a4);
        if (lane == 0) logits[(size_t)r4 * (size_t)N + (size_t)n] = a4;
    }
    if (m_cnt > 5) {
        a5 = sub_group_reduce_add(a5);
        if (lane == 0) logits[(size_t)r5 * (size_t)N + (size_t)n] = a5;
    }
    if (m_cnt > 6) {
        a6 = sub_group_reduce_add(a6);
        if (lane == 0) logits[(size_t)r6 * (size_t)N + (size_t)n] = a6;
    }
    if (m_cnt > 7) {
        a7 = sub_group_reduce_add(a7);
        if (lane == 0) logits[(size_t)r7 * (size_t)N + (size_t)n] = a7;
    }
}

// ------------------------------------------------------------------------------------------------------------
// 11. Batched finite-safe Stage-2 argmax outputting both (max_val, global_id) for TP=1 and TP=2 verify.
//     100% bit-identical tie-breaking (lowest index, strictly finite) to CPU argmax_f32_finite.
//     Grid: (M, 1, 1), Local: (256, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_argmax_val_s2_f32(const global float* wg_val,
                                        const global int* wg_idx,
                                        global float* out_val,
                                        global int* out_idx,
                                        const int num_wg,
                                        const int vocab_offset) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    local float s_val[16];
    local int s_idx[16];

    const global float* vp = wg_val + (size_t)m * (size_t)num_wg;
    const global int* ip = wg_idx + (size_t)m * (size_t)num_wg;

    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    for (int i = lid; i < num_wg; i += 256) {
        const float v = vp[i];
        const int idx = ip[i];
        if (isfinite(v) && (v > bv || (v == bv && idx < bi))) {
            bv = v;
            bi = idx;
        }
    }
    const float sg_max = sub_group_reduce_max(bv);
    const int sg_cand = (bv == sg_max && isfinite(bv)) ? bi : 0x7FFFFFFF;
    const int sg_win = sub_group_reduce_min(sg_cand);
    if (lane == 0) {
        s_val[sg] = sg_max;
        s_idx[sg] = sg_win;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float v = s_val[lane];
        const int idx = s_idx[lane];
        const float gmax = sub_group_reduce_max(v);
        const int gi = sub_group_reduce_min((v == gmax && isfinite(v)) ? idx : 0x7FFFFFFF);
        if (lane == 0) {
            out_val[m] = gmax;
            out_idx[m] = (isfinite(gmax) && gi < 0x7FFFFFFF) ? (gi + vocab_offset) : vocab_offset;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 12. 1-WG GPU greedy verifier from batched argmax predictions:
//     Reads pred_tokens[0..n_drafts] and drafts[0..n_drafts-1], writes:
//       out_meta[0] = accepted (0 .. n_drafts)
//       out_meta[1] = bonus    (pred_tokens[accepted])
//       out_meta[2 .. 2 + n_drafts] = pred_tokens[0 .. n_drafts]
//     Enables 64-byte D2H verify instead of 4.35 MB logits D2H (ndiff=0 vs verify_hy41_dfly_block!).
//     Grid: (1, 1, 1), Local: (16, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_verify_from_argmax(const global int* pred_tokens,
                                         const global int* drafts,
                                         global int* out_meta,
                                         const int n_drafts) {
    if (get_local_id(0) != 0) return;
    const int nd = (n_drafts > 0) ? n_drafts : 0;
    int acc = 0;
    int bonus = pred_tokens[0];
    int rejected = 0;
    for (int i = 0; i < nd; ++i) {
        const int p = pred_tokens[i];
        if (p == drafts[i]) {
            ++acc;
        } else {
            bonus = p;
            rejected = 1;
            break;
        }
    }
    if (!rejected) {
        bonus = pred_tokens[nd];
    }
    out_meta[0] = acc;
    out_meta[1] = bonus;
    for (int i = 0; i <= nd; ++i) {
        out_meta[2 + i] = pred_tokens[i];
    }
}

// ------------------------------------------------------------------------------------------------------------
// 13. GPU-side sparse index table builder for DFly2.1 (eliminates host memcpy + 5 mid-step syncs).
//     Reads pos = step_meta[0], raw_len = src_len_ptr[0], copies base_len = min(raw_len, topk_w - B)
//     indices from src_row and appends causal block tokens [pos .. pos + r] for each row r in [0..B).
//     Grid: (B, 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_build_idx_table(const global int* src_row,
                                      const global int* src_len_ptr,
                                      const global int* step_meta,
                                      global int* dst_table,
                                      global int* dst_lens,
                                      const int B, const int topk_w) {
    const int r = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (r >= B) return;

    const int pos = step_meta[0];
    const int raw_len = src_len_ptr[0];
    const int cap = (topk_w > B) ? (topk_w - B) : 0;
    const int base_len = (raw_len <= 0) ? 0 : ((raw_len < cap) ? raw_len : cap);
    global int* dst = dst_table + (size_t)r * (size_t)topk_w;

    for (int i = lid; i < base_len; i += 128) {
        dst[i] = src_row[i];
    }
    const int rem = topk_w - base_len;
    const int add_n = ((r + 1) < rem) ? (r + 1) : rem;
    if (lid < add_n) {
        dst[base_len + lid] = pos + lid;
    }
    if (lid == 0) {
        dst_lens[r] = base_len + add_n;
    }
}

// ------------------------------------------------------------------------------------------------------------
// 14. Position-indirect interleaved RoPE reading start_pos = step_meta[0] (enables graph replay).
//     Grid: (ceil(M * n_heads * (rope_dim / 2) / 128), 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_rope_meta_bf16(global ushort* x,
                                     const global float* inv_freq,
                                     const global int* step_meta,
                                     const int M, const int n_heads,
                                     const int head_dim, const int nope_dim, const int rope_dim) {
    const int half_r = rope_dim >> 1;
    const int gid = (int)get_global_id(0);
    const int total = M * n_heads * half_r;
    if (gid >= total) return;
    const int start_pos = step_meta[0];
    const int pair = gid % half_r;
    const int tmp = gid / half_r;
    const int h = tmp % n_heads;
    const int row = tmp / n_heads;
    const float ang = (float)(start_pos + row) * inv_freq[pair];
    const float c = cos(ang);
    const float s = sin(ang);
    const size_t base = ((size_t)row * (size_t)n_heads + (size_t)h) * (size_t)head_dim + (size_t)nope_dim + (size_t)(pair * 2);
    const float e = dfly_bf2f(x[base]);
    const float o = dfly_bf2f(x[base + 1]);
    x[base]     = dfly_f2bf(e * c - o * s);
    x[base + 1] = dfly_f2bf(o * c + e * s);
}

// ------------------------------------------------------------------------------------------------------------
// 15. Position-indirect latent KV + RoPE store reading start_pos = step_meta[0] (enables graph replay).
//     Grid: (ceil(M * (kv_lora + rope_dim) / 128), 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_kv_store_meta_bf16(const global ushort* kv_latent_normed,
                                         const global ushort* kv_a_raw,
                                         const global float* inv_freq,
                                         global ushort* kv_cache,
                                         const global int* step_meta,
                                         const int M, const int kv_lora, const int rope_dim, const int ring_cap) {
    const int kv_dim = kv_lora + rope_dim;
    const int gid = (int)get_global_id(0);
    const int total = M * kv_dim;
    if (gid >= total) return;
    const int start_pos = step_meta[0];
    const int row = gid / kv_dim;
    const int col = gid % kv_dim;
    const int pos = start_pos + row;
    const int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
    global ushort* dst = kv_cache + (size_t)slot * (size_t)kv_dim;
    if (col < kv_lora) {
        dst[col] = kv_latent_normed[(size_t)row * (size_t)kv_lora + (size_t)col];
    } else {
        const int r = col - kv_lora;
        const int pair = r >> 1;
        const float ang = (float)pos * inv_freq[pair];
        const float c = cos(ang);
        const float s = sin(ang);
        const size_t src_base = (size_t)row * (size_t)kv_dim + (size_t)kv_lora + (size_t)(pair * 2);
        const float e = dfly_bf2f(kv_a_raw[src_base]);
        const float o = dfly_bf2f(kv_a_raw[src_base + 1]);
        dst[col] = dfly_f2bf((r & 1) ? (o * c + e * s) : (e * c - o * s));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 16. Position-indirect 8-Head Shared-KV Split-KV Absorbed MLA Attention (kv_lora=512, rope=64 -> kv_dim=576).
//     Reads start_pos = step_meta[0] for position-invariant L0 recorded graph replay!
//     Grid: (n_heads / 8, n_splits, M), Local: (128, 1, 1) -> 8 subgroups of 16 lanes, 0 B spill at 128 GRF.
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_mla_attn_g8_split_meta_bf16(const global ushort* q_full,
                                                  const global ushort* kv_cache,
                                                  const global int* idx_table,
                                                  const global int* idx_lens,
                                                  global float* split_meta,
                                                  global float* split_acc,
                                                  const global int* step_meta,
                                                  const int M, const int n_heads,
                                                  const int ring_cap, const int window,
                                                  const int use_indices, const int idx_width,
                                                  const int n_splits, const float scale) {
    const int g_head = (int)get_group_id(0);
    const int split  = (int)get_group_id(1);
    const int row    = (int)get_group_id(2);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int h      = g_head * 8 + sg;
    const int mh     = row * n_heads + h;
    const int pos    = step_meta[0] + row;

    int n_keys = 0;
    int key_start = 0;
    if (use_indices) {
        n_keys = idx_lens[row];
    } else if (ring_cap > 0) {
        key_start = (pos + 1 > window) ? (pos + 1 - window) : 0;
        n_keys = pos - key_start + 1;
    } else {
        key_start = 0;
        n_keys = pos + 1;
    }

    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int k_beg = split * chunk;
    const int k_end = (k_beg + chunk < n_keys) ? (k_beg + chunk) : n_keys;

    const size_t ms_idx = (size_t)mh * (size_t)n_splits + (size_t)split;
    if (k_beg >= k_end) {
        if (lane == 0) {
            split_meta[ms_idx * 2 + 0] = -1e30f;
            split_meta[ms_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    const global uint* qr = (const global uint*)(q_full + (size_t)mh * (size_t)576);
    const uint8 qb0 = intel_sub_group_block_read8(qr);
    const uint8 qb1 = intel_sub_group_block_read8(qr + 128);
    const uint2 qb2 = intel_sub_group_block_read2(qr + 256);
    uint q_u[18];
    q_u[0]  = qb0.s0; q_u[1]  = qb0.s1; q_u[2]  = qb0.s2; q_u[3]  = qb0.s3;
    q_u[4]  = qb0.s4; q_u[5]  = qb0.s5; q_u[6]  = qb0.s6; q_u[7]  = qb0.s7;
    q_u[8]  = qb1.s0; q_u[9]  = qb1.s1; q_u[10] = qb1.s2; q_u[11] = qb1.s3;
    q_u[12] = qb1.s4; q_u[13] = qb1.s5; q_u[14] = qb1.s6; q_u[15] = qb1.s7;
    q_u[16] = qb2.s0; q_u[17] = qb2.s1;

    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float max_l = -1e30f;
    float sum_e = 0.0f;

    local uint kv_sh[8 * 288];
    local int valid_sh[8];
    const global int* row_idx = use_indices ? (idx_table + (size_t)row * (size_t)idx_width) : 0;

    for (int k0 = k_beg; k0 < k_end; k0 += 8) {
        const int t_cnt = (k_end - k0 < 8) ? (k_end - k0) : 8;
        if (sg < t_cnt) {
            const int k = k0 + sg;
            int slot;
            if (use_indices) {
                slot = row_idx[k];
            } else if (ring_cap > 0) {
                slot = (key_start + k) % ring_cap;
            } else {
                slot = key_start + k;
            }
            if (lane == 0) valid_sh[sg] = (slot >= 0) ? 1 : 0;
            local uint* dst = kv_sh + sg * 288 + lane;
            if (slot >= 0) {
                const global uint* kr = (const global uint*)(kv_cache + (size_t)slot * (size_t)576);
                const uint8 b0 = intel_sub_group_block_read8(kr);
                const uint8 b1 = intel_sub_group_block_read8(kr + 128);
                const uint2 b2 = intel_sub_group_block_read2(kr + 256);
                dst[0  * 16] = b0.s0; dst[1  * 16] = b0.s1; dst[2  * 16] = b0.s2; dst[3  * 16] = b0.s3;
                dst[4  * 16] = b0.s4; dst[5  * 16] = b0.s5; dst[6  * 16] = b0.s6; dst[7  * 16] = b0.s7;
                dst[8  * 16] = b1.s0; dst[9  * 16] = b1.s1; dst[10 * 16] = b1.s2; dst[11 * 16] = b1.s3;
                dst[12 * 16] = b1.s4; dst[13 * 16] = b1.s5; dst[14 * 16] = b1.s6; dst[15 * 16] = b1.s7;
                dst[16 * 16] = b2.s0; dst[17 * 16] = b2.s1;
            } else {
                #pragma unroll
                for (int j = 0; j < 18; ++j) dst[j * 16] = 0u;
            }
        } else if (lane == 0) {
            valid_sh[sg] = 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (t_cnt == 8) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
            #pragma unroll 2
            for (int j = 0; j < 18; ++j) {
                const uint qu = q_u[j];
                const float q0 = as_float(qu << 16);
                const float q1 = as_float(qu & 0xFFFF0000u);
                const int off = j * 16 + lane;
                uint kv;
                kv = kv_sh[0 * 288 + off]; d0 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d0));
                kv = kv_sh[1 * 288 + off]; d1 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d1));
                kv = kv_sh[2 * 288 + off]; d2 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d2));
                kv = kv_sh[3 * 288 + off]; d3 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d3));
                kv = kv_sh[4 * 288 + off]; d4 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d4));
                kv = kv_sh[5 * 288 + off]; d5 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d5));
                kv = kv_sh[6 * 288 + off]; d6 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d6));
                kv = kv_sh[7 * 288 + off]; d7 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d7));
            }
            float sc[8];
            sc[0] = sub_group_reduce_add(d0) * scale;
            sc[1] = sub_group_reduce_add(d1) * scale;
            sc[2] = sub_group_reduce_add(d2) * scale;
            sc[3] = sub_group_reduce_add(d3) * scale;
            sc[4] = sub_group_reduce_add(d4) * scale;
            sc[5] = sub_group_reduce_add(d5) * scale;
            sc[6] = sub_group_reduce_add(d6) * scale;
            sc[7] = sub_group_reduce_add(d7) * scale;

            float tile_max = -1e30f;
            int any_valid = 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (valid_sh[t]) {
                    tile_max = fmax(tile_max, sc[t]);
                    any_valid = 1;
                }
            }
            if (any_valid) {
                const float new_max = fmax(max_l, tile_max);
                const float alpha = (sum_e > 0.0f) ? exp(max_l - new_max) : 0.0f;
                float w0 = valid_sh[0] ? exp(sc[0] - new_max) : 0.0f;
                float w1 = valid_sh[1] ? exp(sc[1] - new_max) : 0.0f;
                float w2 = valid_sh[2] ? exp(sc[2] - new_max) : 0.0f;
                float w3 = valid_sh[3] ? exp(sc[3] - new_max) : 0.0f;
                float w4 = valid_sh[4] ? exp(sc[4] - new_max) : 0.0f;
                float w5 = valid_sh[5] ? exp(sc[5] - new_max) : 0.0f;
                float w6 = valid_sh[6] ? exp(sc[6] - new_max) : 0.0f;
                float w7 = valid_sh[7] ? exp(sc[7] - new_max) : 0.0f;
                sum_e = sum_e * alpha + ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7));
                max_l = new_max;
                #pragma unroll 2
                for (int j = 0; j < 16; ++j) {
                    float a0 = acc[2 * j] * alpha;
                    float a1 = acc[2 * j + 1] * alpha;
                    const int off = j * 16 + lane;
                    uint kv;
                    kv = kv_sh[0 * 288 + off]; a0 = fma(w0, as_float(kv << 16), a0); a1 = fma(w0, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[1 * 288 + off]; a0 = fma(w1, as_float(kv << 16), a0); a1 = fma(w1, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[2 * 288 + off]; a0 = fma(w2, as_float(kv << 16), a0); a1 = fma(w2, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[3 * 288 + off]; a0 = fma(w3, as_float(kv << 16), a0); a1 = fma(w3, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[4 * 288 + off]; a0 = fma(w4, as_float(kv << 16), a0); a1 = fma(w4, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[5 * 288 + off]; a0 = fma(w5, as_float(kv << 16), a0); a1 = fma(w5, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[6 * 288 + off]; a0 = fma(w6, as_float(kv << 16), a0); a1 = fma(w6, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[7 * 288 + off]; a0 = fma(w7, as_float(kv << 16), a0); a1 = fma(w7, as_float(kv & 0xFFFF0000u), a1);
                    acc[2 * j]     = a0;
                    acc[2 * j + 1] = a1;
                }
            }
        } else {
            for (int t = 0; t < t_cnt; ++t) {
                if (!valid_sh[t]) continue;
                const local uint* kr_sh = kv_sh + t * 288 + lane;
                float dot = 0.0f;
                #pragma unroll 2
                for (int j = 0; j < 18; ++j) {
                    const uint qu = q_u[j];
                    const uint kv = kr_sh[j * 16];
                    dot = fma(as_float(qu << 16), as_float(kv << 16), dot);
                    dot = fma(as_float(qu & 0xFFFF0000u), as_float(kv & 0xFFFF0000u), dot);
                }
                const float l = sub_group_reduce_add(dot) * scale;
                const float new_max = fmax(max_l, l);
                const float alpha = (sum_e > 0.0f) ? exp(max_l - new_max) : 0.0f;
                const float w = exp(l - new_max);
                sum_e = sum_e * alpha + w;
                max_l = new_max;
                #pragma unroll 2
                for (int j = 0; j < 16; ++j) {
                    const uint kv = kr_sh[j * 16];
                    acc[2 * j]     = fma(w, as_float(kv << 16), acc[2 * j] * alpha);
                    acc[2 * j + 1] = fma(w, as_float(kv & 0xFFFF0000u), acc[2 * j + 1] * alpha);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0) {
        split_meta[ms_idx * 2 + 0] = max_l;
        split_meta[ms_idx * 2 + 1] = sum_e;
    }
    if (sum_e > 0.0f) {
        global float2* dst2 = (global float2*)(split_acc + ms_idx * (size_t)512);
        #pragma unroll 4
        for (int j = 0; j < 16; ++j) {
            dst2[j * 16 + lane] = (float2)(acc[2 * j], acc[2 * j + 1]);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 17. 1-WG TP=2 Stage-2 finite-safe argmax + 8-byte P2P peer exchange (graph-recordable, zero host sync!).
//     Eliminates all 7 host syncs + 14 CPU barriers during TP=2 DFly2.1 logit_correction propose().
//     Exact deterministic tie-break: (v0 > v1) || (v0 == v1 && id0 <= id1), bit-identical to gather_argmax.
//     Grid: (1, 1, 1), Local: (256, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_tp2_argmax_p2p_f32(const global float* wg_val,
                                         const global int*   wg_idx,
                                         global const ulong* restrict peer_bufs,
                                         global const ulong* restrict peer_flags,
                                         global uint*        restrict sync,
                                         global int*         dst_tok,
                                         const int num_wg,
                                         const int vocab_offset,
                                         const int rank,
                                         const int slot_stride_elems) {
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    local float s_val[16];
    local int s_idx[16];

    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    for (int i = lid; i < num_wg; i += 256) {
        const float v = wg_val[i];
        const int idx = wg_idx[i];
        if (isfinite(v) && (v > bv || (v == bv && idx < bi))) {
            bv = v;
            bi = idx;
        }
    }
    const float sg_max = sub_group_reduce_max(bv);
    const int sg_cand = (bv == sg_max && isfinite(bv)) ? bi : 0x7FFFFFFF;
    const int sg_win = sub_group_reduce_min(sg_cand);
    if (lane == 0) {
        s_val[sg] = sg_max;
        s_idx[sg] = sg_win;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        const float v = s_val[lane];
        const int idx = s_idx[lane];
        const float gmax = sub_group_reduce_max(v);
        const int gi = sub_group_reduce_min((v == gmax && isfinite(v)) ? idx : 0x7FFFFFFF);
        if (lane == 0) {
            const float my_val = gmax;
            const int my_id = (isfinite(gmax) && gi < 0x7FFFFFFF) ? (gi + vocab_offset) : vocab_offset;
            const int peer = 1 - rank;
            const uint ep = sync[0] + 1u;
            const uint slot = ep & 1u;
            const long slot_off = (long)slot * (long)slot_stride_elems;

            volatile global atomic_uint* pdst =
                (volatile global atomic_uint*)(((global ushort*)(uintptr_t)peer_bufs[peer]) + slot_off);
            atomic_store_explicit(&pdst[0], as_uint(my_val), memory_order_relaxed, memory_scope_all_svm_devices);
            atomic_store_explicit(&pdst[1], (uint)my_id, memory_order_relaxed, memory_scope_all_svm_devices);

            sync[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);

            volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
            int bail = 0;
            uint spins = 0u;
            while ((int)(atomic_load_explicit(&mf[peer], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
                if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; bail = 1; break; }
            }
            if (bail) {
                dst_tok[0] = my_id;
                return;
            }
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
            volatile global atomic_uint* precv =
                (volatile global atomic_uint*)(((global ushort*)(uintptr_t)peer_bufs[rank]) + slot_off);
            const float peer_val = as_float(atomic_load_explicit(&precv[0], memory_order_acquire, memory_scope_all_svm_devices));
            const int peer_id = (int)atomic_load_explicit(&precv[1], memory_order_acquire, memory_scope_all_svm_devices);

            const float v0 = (rank == 0) ? my_val : peer_val;
            const int id0 = (rank == 0) ? my_id : peer_id;
            const float v1 = (rank == 0) ? peer_val : my_val;
            const int id1 = (rank == 0) ? peer_id : my_id;
            const int pick0 = (v0 > v1) || (v0 == v1 && id0 <= id1);
            dst_tok[0] = pick0 ? id0 : id1;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 18. Fused Logit-Correction out_proj + slot_scale add + Stage-1 Argmax (eliminates d_step_logits write+read
//     and 7 kernel barriers per DFly block; caches low_rank[128] in 8 FP32 regs across 32 contiguous rows/SG,
//     coalesced 16-lane base_logits + w_scale preload + 2-row interleaved w_packed ILP).
//     Grid: (ceil(N / 256), 1, 1), Local: (128, 1, 1) — 236 WGs on TP=2 (7.4 WGs/XeCore), exact wg_val/wg_idx!
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_lc_out_add_argmax_s1_f32(const global ushort* low_rank,
                                               const global uint* w_packed,
                                               const global ushort* w_scale,
                                               const global ushort* slot_scale,
                                               const global float* base_logits,
                                               global float* wg_val,
                                               global int* wg_idx,
                                               const int slot, const int N, const int K) {
    const int wg   = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    const int n_base = wg * 256;
    const int n_end  = min(n_base + 256, N);
    const float ss   = dfly_bf2f(slot_scale[slot]);
    const global uint4* x4 = (const global uint4*)low_rank;

    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;

    if (K == 128) {
        const uint4 xv = x4[lane];
        const float x0 = dfly_bf2f((ushort)(xv.s0 & 0xFFFFu));
        const float x1 = dfly_bf2f((ushort)(xv.s0 >> 16));
        const float x2 = dfly_bf2f((ushort)(xv.s1 & 0xFFFFu));
        const float x3 = dfly_bf2f((ushort)(xv.s1 >> 16));
        const float x4f = dfly_bf2f((ushort)(xv.s2 & 0xFFFFu));
        const float x5 = dfly_bf2f((ushort)(xv.s2 >> 16));
        const float x6 = dfly_bf2f((ushort)(xv.s3 & 0xFFFFu));
        const float x7 = dfly_bf2f((ushort)(xv.s3 >> 16));

        const int sg_base = n_base + sg * 32;
        for (int b = 0; b < 2; ++b) {
            const int r_base = sg_base + b * 16;
            if (r_base >= n_end) break;
            const int r_cnt = min(16, n_end - r_base);
            const int r_lane = r_base + lane;
            const float ws_lane = (r_lane < n_end) ? dfly_bf2f(w_scale[r_lane]) : 0.0f;
            const float bl_lane = (r_lane < n_end) ? base_logits[r_lane] : -INFINITY;

            int r = 0;
            for (; r + 1 < r_cnt; r += 2) {
                const int n0 = r_base + r;
                const int n1 = n0 + 1;
                const uint wv0 = w_packed[(size_t)n0 * 16u + (size_t)lane];
                const uint wv1 = w_packed[(size_t)n1 * 16u + (size_t)lane];

                float blk0 = 0.0f, blk1 = 0.0f;
                blk0 = fma(x0,  (float)((int)(wv0 & 0xFu) - 8),         blk0);
                blk1 = fma(x0,  (float)((int)(wv1 & 0xFu) - 8),         blk1);
                blk0 = fma(x1,  (float)((int)((wv0 >> 4) & 0xFu) - 8),  blk0);
                blk1 = fma(x1,  (float)((int)((wv1 >> 4) & 0xFu) - 8),  blk1);
                blk0 = fma(x2,  (float)((int)((wv0 >> 8) & 0xFu) - 8),  blk0);
                blk1 = fma(x2,  (float)((int)((wv1 >> 8) & 0xFu) - 8),  blk1);
                blk0 = fma(x3,  (float)((int)((wv0 >> 12) & 0xFu) - 8), blk0);
                blk1 = fma(x3,  (float)((int)((wv1 >> 12) & 0xFu) - 8), blk1);
                blk0 = fma(x4f, (float)((int)((wv0 >> 16) & 0xFu) - 8), blk0);
                blk1 = fma(x4f, (float)((int)((wv1 >> 16) & 0xFu) - 8), blk1);
                blk0 = fma(x5,  (float)((int)((wv0 >> 20) & 0xFu) - 8), blk0);
                blk1 = fma(x5,  (float)((int)((wv1 >> 20) & 0xFu) - 8), blk1);
                blk0 = fma(x6,  (float)((int)((wv0 >> 24) & 0xFu) - 8), blk0);
                blk1 = fma(x6,  (float)((int)((wv1 >> 24) & 0xFu) - 8), blk1);
                blk0 = fma(x7,  (float)((int)((wv0 >> 28) & 0xFu) - 8), blk0);
                blk1 = fma(x7,  (float)((int)((wv1 >> 28) & 0xFu) - 8), blk1);

                const float acc0 = sub_group_reduce_add(fma(blk0, sub_group_broadcast(ws_lane, (uint)r), 0.0f));
                const float acc1 = sub_group_reduce_add(fma(blk1, sub_group_broadcast(ws_lane, (uint)(r + 1)), 0.0f));
                const float bl0 = sub_group_broadcast(bl_lane, (uint)r);
                const float bl1 = sub_group_broadcast(bl_lane, (uint)(r + 1));
                if (lane == 0) {
                    const float v0 = fma(acc0, ss, bl0);
                    if (isfinite(v0) && (v0 > bv || (v0 == bv && n0 < bi))) {
                        bv = v0;
                        bi = n0;
                    }
                    const float v1 = fma(acc1, ss, bl1);
                    if (isfinite(v1) && (v1 > bv || (v1 == bv && n1 < bi))) {
                        bv = v1;
                        bi = n1;
                    }
                }
            }
            if (r < r_cnt) {
                const int n0 = r_base + r;
                const uint wv0 = w_packed[(size_t)n0 * 16u + (size_t)lane];
                float blk0 = 0.0f;
                blk0 = fma(x0,  (float)((int)(wv0 & 0xFu) - 8),         blk0);
                blk0 = fma(x1,  (float)((int)((wv0 >> 4) & 0xFu) - 8),  blk0);
                blk0 = fma(x2,  (float)((int)((wv0 >> 8) & 0xFu) - 8),  blk0);
                blk0 = fma(x3,  (float)((int)((wv0 >> 12) & 0xFu) - 8), blk0);
                blk0 = fma(x4f, (float)((int)((wv0 >> 16) & 0xFu) - 8), blk0);
                blk0 = fma(x5,  (float)((int)((wv0 >> 20) & 0xFu) - 8), blk0);
                blk0 = fma(x6,  (float)((int)((wv0 >> 24) & 0xFu) - 8), blk0);
                blk0 = fma(x7,  (float)((int)((wv0 >> 28) & 0xFu) - 8), blk0);
                const float acc0 = sub_group_reduce_add(fma(blk0, sub_group_broadcast(ws_lane, (uint)r), 0.0f));
                const float bl0 = sub_group_broadcast(bl_lane, (uint)r);
                if (lane == 0) {
                    const float v0 = fma(acc0, ss, bl0);
                    if (isfinite(v0) && (v0 > bv || (v0 == bv && n0 < bi))) {
                        bv = v0;
                        bi = n0;
                    }
                }
            }
        }
    } else {
        const int k_words = K >> 3;
        const int k_groups = K >> 7;
        for (int n = n_base + sg; n < n_end; n += 8) {
            const global uint* wp = w_packed + (size_t)n * (size_t)k_words;
            const global ushort* ws = w_scale + (size_t)n * (size_t)k_groups;
            float acc = 0.0f;
            for (int g = 0; g < k_groups; ++g) {
                const int widx = (g << 4) + lane;
                const uint4 xv = x4[widx];
                const uint wv = wp[widx];
                float blk = 0.0f;
                blk = fma(dfly_bf2f((ushort)(xv.s0 & 0xFFFFu)), (float)((int)(wv & 0xFu) - 8),         blk);
                blk = fma(dfly_bf2f((ushort)(xv.s0 >> 16)),     (float)((int)((wv >> 4) & 0xFu) - 8),  blk);
                blk = fma(dfly_bf2f((ushort)(xv.s1 & 0xFFFFu)), (float)((int)((wv >> 8) & 0xFu) - 8),  blk);
                blk = fma(dfly_bf2f((ushort)(xv.s1 >> 16)),     (float)((int)((wv >> 12) & 0xFu) - 8), blk);
                blk = fma(dfly_bf2f((ushort)(xv.s2 & 0xFFFFu)), (float)((int)((wv >> 16) & 0xFu) - 8), blk);
                blk = fma(dfly_bf2f((ushort)(xv.s2 >> 16)),     (float)((int)((wv >> 20) & 0xFu) - 8), blk);
                blk = fma(dfly_bf2f((ushort)(xv.s3 & 0xFFFFu)), (float)((int)((wv >> 24) & 0xFu) - 8), blk);
                blk = fma(dfly_bf2f((ushort)(xv.s3 >> 16)),     (float)((int)((wv >> 28) & 0xFu) - 8), blk);
                acc = fma(blk, dfly_bf2f(ws[g]), acc);
            }
            acc = sub_group_reduce_add(acc);
            if (lane == 0) {
                const float v = fma(acc, ss, base_logits[n]);
                if (isfinite(v) && (v > bv || (v == bv && n < bi))) {
                    bv = v;
                    bi = n;
                }
            }
        }
    }

    local float s_val[8];
    local int s_idx[8];
    if (lane == 0) {
        s_val[sg] = bv;
        s_idx[sg] = bi;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        const float v = (lane < 8) ? s_val[lane] : -INFINITY;
        const int idx = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
        const float gmax = sub_group_reduce_max(v);
        const int gi = sub_group_reduce_min((v == gmax && isfinite(v)) ? idx : 0x7FFFFFFF);
        if (lane == 0) {
            wg_val[wg] = gmax;
            wg_idx[wg] = (isfinite(gmax) && gi < 0x7FFFFFFF) ? gi : 0;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 19. Zero-SLM 128-GRF Xe2 XMX DPAS FP8 E4M3 [128,128] GEMM tailored for M <= 8 (DFly2.1 B=7/8 backbone & lm_head).
//     Zero SLM, zero barriers, 100% active lanes, 32-byte/lane full cache-line-paired FP8 loads + 8x L1-hot
//     intel_sub_group_block_read_us2 activation loads -> hardware BF16 DPAS (8M x 16N x 16K).
//     Exact 0-ULP E4M3->BF16/256 unpack with *256.0f folded into the uniform per-128x128 FP32 block scale.
//     Supports out_f32==0 (BF16 output) and out_f32!=0 (FP32 logits output).
//     Grid: (ceil(N / 64), ceil(M / 8), 1), Local: (64, 1, 1) (4 SGs x 16 cols = 64 cols/WG).
// ------------------------------------------------------------------------------------------------------------
inline uint dfly_e4m3_raw_bf16(uint c) {
    const ushort h = (ushort)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
    return as_uint(convert_float(as_half(h))) >> 16;
}

inline int8 dfly_unpack16_e4m3_to_bf16_b(uint4 wv) {
    const uchar16 c = as_uchar16(wv);
    return (int8)(
        (int)(dfly_e4m3_raw_bf16((uint)c.s0) | (dfly_e4m3_raw_bf16((uint)c.s1) << 16)),
        (int)(dfly_e4m3_raw_bf16((uint)c.s2) | (dfly_e4m3_raw_bf16((uint)c.s3) << 16)),
        (int)(dfly_e4m3_raw_bf16((uint)c.s4) | (dfly_e4m3_raw_bf16((uint)c.s5) << 16)),
        (int)(dfly_e4m3_raw_bf16((uint)c.s6) | (dfly_e4m3_raw_bf16((uint)c.s7) << 16)),
        (int)(dfly_e4m3_raw_bf16((uint)c.s8) | (dfly_e4m3_raw_bf16((uint)c.s9) << 16)),
        (int)(dfly_e4m3_raw_bf16((uint)c.sa) | (dfly_e4m3_raw_bf16((uint)c.sb) << 16)),
        (int)(dfly_e4m3_raw_bf16((uint)c.sc) | (dfly_e4m3_raw_bf16((uint)c.sd) << 16)),
        (int)(dfly_e4m3_raw_bf16((uint)c.se) | (dfly_e4m3_raw_bf16((uint)c.sf) << 16)));
}

__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_fp8_xmx_m8_bf16(
    const global ushort* restrict x,       // [M, K] BF16
    const global uchar*  restrict w,       // [N, K] FP8 E4M3
    const global float*  restrict scales,  // [ceil(N/128), ceil(K/128)] FP32 scale_inv
    global ushort*       restrict y,       // [M, N] BF16 (or FP32 when out_f32 != 0)
    const int M, const int N, const int K, const int out_f32
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_base = (int)get_group_id(0) << 6;
    const int m0   = (int)get_group_id(1) << 3;
    const int col  = n_base + (sg << 4) + lane;
    if (n_base >= N || m0 >= M) return;

    const int wcol = min(col, N - 1);
    const int ksb  = (K + 127) >> 7;
    const global uchar* wrow = w + (size_t)wcol * (size_t)K;
    const global float* sc_row = scales + (size_t)(n_base >> 7) * (size_t)ksb;

    const global ushort* x0 = x + (size_t)min(m0 + 0, M - 1) * (size_t)K;
    const global ushort* x1 = x + (size_t)min(m0 + 1, M - 1) * (size_t)K;
    const global ushort* x2 = x + (size_t)min(m0 + 2, M - 1) * (size_t)K;
    const global ushort* x3 = x + (size_t)min(m0 + 3, M - 1) * (size_t)K;
    const global ushort* x4 = x + (size_t)min(m0 + 4, M - 1) * (size_t)K;
    const global ushort* x5 = x + (size_t)min(m0 + 5, M - 1) * (size_t)K;
    const global ushort* x6 = x + (size_t)min(m0 + 6, M - 1) * (size_t)K;
    const global ushort* x7 = x + (size_t)min(m0 + 7, M - 1) * (size_t)K;

    float8 acc = (float8)(0.0f);

    if ((K & 127) == 0) {
        const global uint4* w4 = (const global uint4*)wrow;
        for (int kb = 0; kb < ksb; ++kb) {
            const float sc = sc_row[kb] * 256.0f;
            float8 blk = (float8)(0.0f);
            const int k_base = kb << 7;
            const int w_base = kb << 3;
            #pragma unroll 4
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = k_base + (ks << 5);
                const uint4 wv0 = w4[w_base + (ks << 1) + 0];
                const uint4 wv1 = w4[w_base + (ks << 1) + 1];

                const ushort2 r0 = intel_sub_group_block_read_us2(x0 + k0);
                const ushort2 r1 = intel_sub_group_block_read_us2(x1 + k0);
                const ushort2 r2 = intel_sub_group_block_read_us2(x2 + k0);
                const ushort2 r3 = intel_sub_group_block_read_us2(x3 + k0);
                const ushort2 r4 = intel_sub_group_block_read_us2(x4 + k0);
                const ushort2 r5 = intel_sub_group_block_read_us2(x5 + k0);
                const ushort2 r6 = intel_sub_group_block_read_us2(x6 + k0);
                const ushort2 r7 = intel_sub_group_block_read_us2(x7 + k0);

                const short8 a0 = (short8)((short)r0.s0, (short)r1.s0, (short)r2.s0, (short)r3.s0,
                                           (short)r4.s0, (short)r5.s0, (short)r6.s0, (short)r7.s0);
                const int8 b0 = dfly_unpack16_e4m3_to_bf16_b(wv0);
                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, blk);

                const short8 a1 = (short8)((short)r0.s1, (short)r1.s1, (short)r2.s1, (short)r3.s1,
                                           (short)r4.s1, (short)r5.s1, (short)r6.s1, (short)r7.s1);
                const int8 b1 = dfly_unpack16_e4m3_to_bf16_b(wv1);
                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, blk);
            }
            acc = fma(blk, (float8)(sc), acc);
        }
    } else {
        for (int kb = 0; kb < ksb; ++kb) {
            const float sc = sc_row[kb] * 256.0f;
            float8 blk = (float8)(0.0f);
            const int k_base = kb << 7;
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = k_base + (ks << 4);
                if (k0 >= K) break;
                const int kl = k0 + lane;
                const short8 a = (kl < K)
                    ? (short8)((short)x0[kl], (short)x1[kl], (short)x2[kl], (short)x3[kl],
                               (short)x4[kl], (short)x5[kl], (short)x6[kl], (short)x7[kl])
                    : (short8)(0);
                uint bp[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int kk = k0 + (p << 1);
                    const uint lo = (kk < K) ? dfly_e4m3_raw_bf16((uint)wrow[kk]) : 0u;
                    const uint hi = (kk + 1 < K) ? dfly_e4m3_raw_bf16((uint)wrow[kk + 1]) : 0u;
                    bp[p] = lo | (hi << 16);
                }
                const int8 b = (int8)((int)bp[0], (int)bp[1], (int)bp[2], (int)bp[3],
                                      (int)bp[4], (int)bp[5], (int)bp[6], (int)bp[7]);
                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, blk);
            }
            acc = fma(blk, (float8)(sc), acc);
        }
    }

    if (col < N) {
        const float av[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        if (out_f32) {
            global float* yf = (global float*)y;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0 + r < M) yf[(size_t)(m0 + r) * (size_t)N + (size_t)col] = av[r];
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0 + r < M) y[(size_t)(m0 + r) * (size_t)N + (size_t)col] = dfly_f2bf(av[r]);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 20. Zero-SLM 128-GRF Native FP16-DPAS FP8 E4M3 [128,128] GEMM tailored for M <= 8 (DFly2.1 B=7/8).
//     Uses pure integer bit-shift E4M3 -> FP16 (exact E4M3 * 2^-8 for all 256 byte values incl. subnormals
//     and zeros!) feeding hardware FP16 DPAS (`intel_sub_group_f16_f16_matrix_mad_k16`), eliminating all
//     128 FP16->FP32 weight conversions per K=128 block. Only 16 BF16->FP16 activation conversions per K=32.
//     Supports out_f32==0 (BF16 output) and out_f32!=0 (FP32 logits output).
//     Grid: (ceil(N / 64), ceil(M / 8), 1), Local: (64, 1, 1).
// ------------------------------------------------------------------------------------------------------------
inline uint dfly_e4m3x2_to_f16x2(uint two_bytes) {
    return ((two_bytes & 0x007Fu) << 7) | ((two_bytes & 0x0080u) << 8)
         | ((two_bytes & 0x7F00u) << 15) | ((two_bytes & 0x8000u) << 16);
}

inline int8 dfly_unpack16_e4m3_to_f16_b(uint4 wv) {
    return (int8)(
        (int)dfly_e4m3x2_to_f16x2(wv.s0),
        (int)dfly_e4m3x2_to_f16x2(wv.s0 >> 16),
        (int)dfly_e4m3x2_to_f16x2(wv.s1),
        (int)dfly_e4m3x2_to_f16x2(wv.s1 >> 16),
        (int)dfly_e4m3x2_to_f16x2(wv.s2),
        (int)dfly_e4m3x2_to_f16x2(wv.s2 >> 16),
        (int)dfly_e4m3x2_to_f16x2(wv.s3),
        (int)dfly_e4m3x2_to_f16x2(wv.s3 >> 16));
}

inline short dfly_bf16_to_f16_bits(ushort b) {
    return as_short(convert_half(as_float(((uint)b) << 16)));
}

__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_fp8_xmx_f16_m8_bf16(
    const global ushort* restrict x,       // [M, K] BF16
    const global uchar*  restrict w,       // [N, K] FP8 E4M3
    const global float*  restrict scales,  // [ceil(N/128), ceil(K/128)] FP32 scale_inv
    global ushort*       restrict y,       // [M, N] BF16 (or FP32 when out_f32 != 0)
    const int M, const int N, const int K, const int out_f32
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int n_base = (int)get_group_id(0) << 6;
    const int m0     = (int)get_group_id(1) << 3;
    const int n0     = n_base + (sg << 4);
    const int col    = n0 + lane;
    if (n_base >= N || m0 >= M) return;

    const int ksb = (K + 127) >> 7;
    const global float* sc_row = scales + (size_t)(n_base >> 7) * (size_t)ksb;

    float8 acc = (float8)(0.0f);

    if ((K & 127) == 0 && (((ulong)x | (ulong)w) & 63ul) == 0ul) {
        const int x_pitch = K << 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int kb = 0; kb < ksb; ++kb) {
            const float sc = sc_row[kb] * 256.0f;
            float8 blk = (float8)(0.0f);
            const int k_base = kb << 7;
            #pragma unroll 4
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = k_base + (ks << 5);
                ushort ab[16];
                uint   wb[8];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(k0, m0), ab);
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w, K, N, K, (int2)(k0 >> 2, n0), wb);

                const short8 a0 = (short8)(
                    dfly_bf16_to_f16_bits(ab[0]), dfly_bf16_to_f16_bits(ab[1]),
                    dfly_bf16_to_f16_bits(ab[2]), dfly_bf16_to_f16_bits(ab[3]),
                    dfly_bf16_to_f16_bits(ab[4]), dfly_bf16_to_f16_bits(ab[5]),
                    dfly_bf16_to_f16_bits(ab[6]), dfly_bf16_to_f16_bits(ab[7]));
                const int8 b0 = dfly_unpack16_e4m3_to_f16_b((uint4)(wb[0], wb[1], wb[2], wb[3]));
                blk = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, blk);

                const short8 a1 = (short8)(
                    dfly_bf16_to_f16_bits(ab[8]),  dfly_bf16_to_f16_bits(ab[9]),
                    dfly_bf16_to_f16_bits(ab[10]), dfly_bf16_to_f16_bits(ab[11]),
                    dfly_bf16_to_f16_bits(ab[12]), dfly_bf16_to_f16_bits(ab[13]),
                    dfly_bf16_to_f16_bits(ab[14]), dfly_bf16_to_f16_bits(ab[15]));
                const int8 b1 = dfly_unpack16_e4m3_to_f16_b((uint4)(wb[4], wb[5], wb[6], wb[7]));
                blk = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, blk);
            }
            acc = fma(blk, (float8)(sc), acc);
        }
    } else {
        const int wcol = min(col, N - 1);
        const global uchar* wrow = w + (size_t)wcol * (size_t)K;
        const global ushort* x0 = x + (size_t)min(m0 + 0, M - 1) * (size_t)K;
        const global ushort* x1 = x + (size_t)min(m0 + 1, M - 1) * (size_t)K;
        const global ushort* x2 = x + (size_t)min(m0 + 2, M - 1) * (size_t)K;
        const global ushort* x3 = x + (size_t)min(m0 + 3, M - 1) * (size_t)K;
        const global ushort* x4 = x + (size_t)min(m0 + 4, M - 1) * (size_t)K;
        const global ushort* x5 = x + (size_t)min(m0 + 5, M - 1) * (size_t)K;
        const global ushort* x6 = x + (size_t)min(m0 + 6, M - 1) * (size_t)K;
        const global ushort* x7 = x + (size_t)min(m0 + 7, M - 1) * (size_t)K;
        for (int kb = 0; kb < ksb; ++kb) {
            const float sc = sc_row[kb] * 256.0f;
            float8 blk = (float8)(0.0f);
            const int k_base = kb << 7;
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = k_base + (ks << 4);
                if (k0 >= K) break;
                const int kl = k0 + lane;
                const short8 a = (kl < K)
                    ? (short8)(dfly_bf16_to_f16_bits(x0[kl]), dfly_bf16_to_f16_bits(x1[kl]),
                               dfly_bf16_to_f16_bits(x2[kl]), dfly_bf16_to_f16_bits(x3[kl]),
                               dfly_bf16_to_f16_bits(x4[kl]), dfly_bf16_to_f16_bits(x5[kl]),
                               dfly_bf16_to_f16_bits(x6[kl]), dfly_bf16_to_f16_bits(x7[kl]))
                    : (short8)(0);
                uint bp[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int kk = k0 + (p << 1);
                    const uint b0 = (kk < K) ? (uint)wrow[kk] : 0u;
                    const uint b1 = (kk + 1 < K) ? (uint)wrow[kk + 1] : 0u;
                    bp[p] = dfly_e4m3x2_to_f16x2(b0 | (b1 << 8));
                }
                const int8 b = (int8)((int)bp[0], (int)bp[1], (int)bp[2], (int)bp[3],
                                      (int)bp[4], (int)bp[5], (int)bp[6], (int)bp[7]);
                blk = intel_sub_group_f16_f16_matrix_mad_k16(a, b, blk);
            }
            acc = fma(blk, (float8)(sc), acc);
        }
    }

    if (col < N) {
        const float av[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        if (out_f32) {
            global float* yf = (global float*)y;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0 + r < M) yf[(size_t)(m0 + r) * (size_t)N + (size_t)col] = av[r];
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0 + r < M) y[(size_t)(m0 + r) * (size_t)N + (size_t)col] = dfly_f2bf(av[r]);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 21. Fused Native FP16-DPAS FP8 E4M3 [128,128] gate_proj + up_proj + plain SwiGLU for M <= 8 (DFly2.1 MLP).
//     Hardware 2D LSC block reads for x, w_gate, w_up; converts x to FP16 once per K=32, runs FP16 DPAS for
//     both gate & up, applies silu(gate) * up in registers, and writes BF16 y directly (zero d_mlp_g/u traffic
//     and eliminates 10 kernel launches per DFly propose!). Requires (K & 127) == 0 and 64B-aligned pointers.
//     Grid: (ceil(N / 64), ceil(M / 8), 1), Local: (64, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_fp8_gu_swiglu_xmx_f16_m8_bf16(
    const global ushort* restrict x,          // [M, K] BF16
    const global uchar*  restrict w_gate,     // [N, K] FP8 E4M3
    const global float*  restrict sc_gate,    // [ceil(N/128), K/128] FP32 scale_inv
    const global uchar*  restrict w_up,       // [N, K] FP8 E4M3
    const global float*  restrict sc_up,      // [ceil(N/128), K/128] FP32 scale_inv
    global ushort*       restrict y,          // [M, N] BF16 = silu(x @ w_gate^T) * (x @ w_up^T)
    const int M, const int N, const int K
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int n_base = (int)get_group_id(0) << 6;
    const int m0     = (int)get_group_id(1) << 3;
    const int n0     = n_base + (sg << 4);
    const int col    = n0 + lane;
    if (n_base >= N || m0 >= M) return;

    const int ksb     = K >> 7;
    const int x_pitch = K << 1;
    const global float* scg_r = sc_gate + (size_t)(n_base >> 7) * (size_t)ksb;
    const global float* scu_r = sc_up   + (size_t)(n_base >> 7) * (size_t)ksb;

    float8 acc_g = (float8)(0.0f);
    float8 acc_u = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (int kb = 0; kb < ksb; ++kb) {
        const float scg = scg_r[kb] * 256.0f;
        const float scu = scu_r[kb] * 256.0f;
        float8 blk_g = (float8)(0.0f);
        float8 blk_u = (float8)(0.0f);
        const int k_base = kb << 7;
        #pragma unroll 4
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = k_base + (ks << 5);
            ushort ab[16];
            uint   wg[8];
            uint   wu[8];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(k0, m0), ab);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w_gate, K, N, K, (int2)(k0 >> 2, n0), wg);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w_up,   K, N, K, (int2)(k0 >> 2, n0), wu);

            const short8 a0 = (short8)(
                dfly_bf16_to_f16_bits(ab[0]), dfly_bf16_to_f16_bits(ab[1]),
                dfly_bf16_to_f16_bits(ab[2]), dfly_bf16_to_f16_bits(ab[3]),
                dfly_bf16_to_f16_bits(ab[4]), dfly_bf16_to_f16_bits(ab[5]),
                dfly_bf16_to_f16_bits(ab[6]), dfly_bf16_to_f16_bits(ab[7]));
            blk_g = intel_sub_group_f16_f16_matrix_mad_k16(a0, dfly_unpack16_e4m3_to_f16_b((uint4)(wg[0], wg[1], wg[2], wg[3])), blk_g);
            blk_u = intel_sub_group_f16_f16_matrix_mad_k16(a0, dfly_unpack16_e4m3_to_f16_b((uint4)(wu[0], wu[1], wu[2], wu[3])), blk_u);

            const short8 a1 = (short8)(
                dfly_bf16_to_f16_bits(ab[8]),  dfly_bf16_to_f16_bits(ab[9]),
                dfly_bf16_to_f16_bits(ab[10]), dfly_bf16_to_f16_bits(ab[11]),
                dfly_bf16_to_f16_bits(ab[12]), dfly_bf16_to_f16_bits(ab[13]),
                dfly_bf16_to_f16_bits(ab[14]), dfly_bf16_to_f16_bits(ab[15]));
            blk_g = intel_sub_group_f16_f16_matrix_mad_k16(a1, dfly_unpack16_e4m3_to_f16_b((uint4)(wg[4], wg[5], wg[6], wg[7])), blk_g);
            blk_u = intel_sub_group_f16_f16_matrix_mad_k16(a1, dfly_unpack16_e4m3_to_f16_b((uint4)(wu[4], wu[5], wu[6], wu[7])), blk_u);
        }
        acc_g = fma(blk_g, (float8)(scg), acc_g);
        acc_u = fma(blk_u, (float8)(scu), acc_u);
    }

    if (col < N) {
        const float gv[8] = {acc_g.s0, acc_g.s1, acc_g.s2, acc_g.s3, acc_g.s4, acc_g.s5, acc_g.s6, acc_g.s7};
        const float uv[8] = {acc_u.s0, acc_u.s1, acc_u.s2, acc_u.s3, acc_u.s4, acc_u.s5, acc_u.s6, acc_u.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r < M) {
                y[(size_t)(m0 + r) * (size_t)N + (size_t)col] = dfly_f2bf(dfly_silu_f(gv[r]) * uv[r]);
            }
        }
    }
}

