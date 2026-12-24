// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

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
//   8. hy41_dfly_fp8_lm_head_f32       - FP8 E4M3 128x128 block-scaled DFly lm_head -> FP32 logits [M, V]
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
//    1 SG (16 lanes) per output row n; vectorized uint4 (8xBF16) + uint (8xINT4) -> 128 elements/iter.
//    Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_dfly_lc_gate_up_swiglu_bf16(const global ushort* x,
                                             const global uint* gate_packed,
                                             const global ushort* gate_scale,
                                             const global uint* up_packed,
                                             const global ushort* up_scale,
                                             global ushort* out,
                                             const int N, const int K) {
    const int n = get_global_id(0) / SG;
    const int lane = get_sub_group_local_id();
    if (n >= N) return;
    const int k_words = K >> 3;
    const int k_groups = K >> 7;
    const global uint* gp = gate_packed + (size_t)n * (size_t)k_words;
    const global uint* up = up_packed + (size_t)n * (size_t)k_words;
    const global ushort* gs = gate_scale + (size_t)n * (size_t)k_groups;
    const global ushort* us = up_scale + (size_t)n * (size_t)k_groups;
    const global uint4* x4 = (const global uint4*)x;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int g = 0; g < k_groups; ++g) {
        const int widx = (g << 4) + lane;
        const uint4 xv = x4[widx];
        const uint gw = gp[widx];
        const uint uw = up[widx];
        const float x0 = dfly_bf2f((ushort)(xv.s0 & 0xFFFFu));
        const float x1 = dfly_bf2f((ushort)(xv.s0 >> 16));
        const float x2 = dfly_bf2f((ushort)(xv.s1 & 0xFFFFu));
        const float x3 = dfly_bf2f((ushort)(xv.s1 >> 16));
        const float x4f = dfly_bf2f((ushort)(xv.s2 & 0xFFFFu));
        const float x5 = dfly_bf2f((ushort)(xv.s2 >> 16));
        const float x6 = dfly_bf2f((ushort)(xv.s3 & 0xFFFFu));
        const float x7 = dfly_bf2f((ushort)(xv.s3 >> 16));

        float g_blk = 0.0f;
        float u_blk = 0.0f;
        g_blk = fma(x0,  (float)((int)(gw & 0xFu) - 8),         g_blk);
        u_blk = fma(x0,  (float)((int)(uw & 0xFu) - 8),         u_blk);
        g_blk = fma(x1,  (float)((int)((gw >> 4) & 0xFu) - 8),  g_blk);
        u_blk = fma(x1,  (float)((int)((uw >> 4) & 0xFu) - 8),  u_blk);
        g_blk = fma(x2,  (float)((int)((gw >> 8) & 0xFu) - 8),  g_blk);
        u_blk = fma(x2,  (float)((int)((uw >> 8) & 0xFu) - 8),  u_blk);
        g_blk = fma(x3,  (float)((int)((gw >> 12) & 0xFu) - 8), g_blk);
        u_blk = fma(x3,  (float)((int)((uw >> 12) & 0xFu) - 8), u_blk);
        g_blk = fma(x4f, (float)((int)((gw >> 16) & 0xFu) - 8), g_blk);
        u_blk = fma(x4f, (float)((int)((uw >> 16) & 0xFu) - 8), u_blk);
        g_blk = fma(x5,  (float)((int)((gw >> 20) & 0xFu) - 8), g_blk);
        u_blk = fma(x5,  (float)((int)((uw >> 20) & 0xFu) - 8), u_blk);
        g_blk = fma(x6,  (float)((int)((gw >> 24) & 0xFu) - 8), g_blk);
        u_blk = fma(x6,  (float)((int)((uw >> 24) & 0xFu) - 8), u_blk);
        g_blk = fma(x7,  (float)((int)((gw >> 28) & 0xFu) - 8), g_blk);
        u_blk = fma(x7,  (float)((int)((uw >> 28) & 0xFu) - 8), u_blk);
        g_acc = fma(g_blk, dfly_bf2f(gs[g]), g_acc);
        u_acc = fma(u_blk, dfly_bf2f(us[g]), u_acc);
    }
    g_acc = sub_group_reduce_add(g_acc);
    u_acc = sub_group_reduce_add(u_acc);
    if (lane == 0) {
        out[n] = dfly_f2bf(dfly_silu_f(g_acc) * u_acc);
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
