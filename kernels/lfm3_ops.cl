// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// LiquidAI LFM3 hybrid short-conv, GQA4 XMX FlashAttention (full + sliding),
// 0-SLM sandwich RMSNorm, vectorized gate mul, and batched Zipf lm_head kernels
// (0-spill verified on bmg_g21 & bmg_g31, 0 FP64).

inline float lfm_bf16_to_f32(ushort h) {
    return as_float(((uint)h) << 16);
}

inline ushort lfm_f32_to_bf16(float x) {
    uint u = as_uint(x);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

inline float lfm_gated_x(global const ushort* bcx, int row, int c, int H) {
    const float b = lfm_bf16_to_f32(bcx[(long)row * (3 * H) + c]);
    const float x = lfm_bf16_to_f32(bcx[(long)row * (3 * H) + 2 * H + c]);
    return lfm_bf16_to_f32(lfm_f32_to_bf16(b * x));
}

inline ushort lfm_gated_x_bf16(global const ushort* bcx, int row, int c, int H) {
    const float b = lfm_bf16_to_f32(bcx[(long)row * (3 * H) + c]);
    const float x = lfm_bf16_to_f32(bcx[(long)row * (3 * H) + 2 * H + c]);
    return lfm_f32_to_bf16(b * x);
}

inline uint lfm_pack_bf16_pair(float lo, float hi) {
    return (uint)lfm_f32_to_bf16(lo) | ((uint)lfm_f32_to_bf16(hi) << 16);
}

// Causal depthwise short convolution with the LFM3 input/output gates fused (generic fallback).
// bcx is [M, 3H] = [B | C | x]; the convolution input is round-to-nearest-BF16(B*x).
// state is a rollback-safe position ring [32, H].
// Grid: (ceil(H/256), M), local (256).
kernel void lfm_conv_prefill_bf16(
    global const ushort* restrict bcx,
    global const ushort* restrict conv_w,  // [H, L], row-major after squeezing [H,1,L]
    global const ushort* restrict state,   // [32, H] position ring
    global const int*    restrict positions,
    global ushort*       restrict out,     // [M, H]
    const int M,
    const int H,
    const int L,
    const int state_len
) {
    const int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int m = (int)get_group_id(1);
    if (c >= H || m >= M) return;
    const int pos = positions[m];
    const int pos0 = positions[0];
    float acc = 0.0f;
    for (int k = 0; k < L; ++k) {
        const int tp = pos - (L - 1) + k;
        float xv = 0.0f;
        if (tp >= pos0) {
            const int row = tp - pos0;
            if (row <= m) xv = lfm_gated_x(bcx, row, c, H);
        } else if (tp >= 0) {
            xv = lfm_bf16_to_f32(state[(long)(tp & 31) * H + c]);
        }
        const float w = lfm_bf16_to_f32(conv_w[(long)c * L + k]);
        acc = fma(xv, w, acc);
    }
    const float cg = lfm_bf16_to_f32(bcx[(long)m * (3 * H) + H + c]);
    out[(long)m * H + c] = lfm_f32_to_bf16(cg * lfm_bf16_to_f32(lfm_f32_to_bf16(acc)));
    (void)state_len;
}

// Commits only the trailing min(32,M) rows of the current contiguous chunk into the
// position ring.
// Grid: (ceil(H/256)), local (256).
kernel void lfm_conv_state_update_bf16(
    global const ushort* restrict bcx,
    global ushort*       restrict state,
    global const int*    restrict positions,
    const int M,
    const int H,
    const int L,
    const int state_len
) {
    const int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    if (c >= H) return;
    const int r0 = max(0, M - 32);
    for (int r = r0; r < M; ++r) {
        const int pos = positions[r];
        state[(long)(pos & 31) * H + c] = lfm_gated_x_bf16(bcx, r, c, H);
    }
    (void)L;
    (void)state_len;
}

// Fused L=7 causal depthwise short-conv + ring-state commit for small chunks (M <= 25).
// Uses coalesced [7, H] conv_w_lh, computes bf16(B*x) ONCE per row, and keeps exact k=0..6 FMA order
// (bit-exact with lfm_conv_prefill_bf16 + lfm_conv_state_update_bf16).
// Safe against ring aliasing because M <= 25 and L == 7 => span <= 30 < 32.
// Grid: (ceil(H/64), 1, 1), local (64, 1, 1) -> 32 WGs for H=2048 (100% B70 occupancy).
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void lfm_conv_fused_small_l7_bf16(
    global const ushort* restrict bcx,       // [M, 3H]
    global const ushort* restrict conv_w_lh, // [7, H] coalesced
    global ushort*       restrict state,     // [32, H] ring (read history, commit new rows)
    global const int*    restrict positions, // [M] contiguous
    global ushort*       restrict out,       // [M, H]
    const int M,
    const int H
) {
    const int c = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    if (c >= H) return;
    const float w0 = lfm_bf16_to_f32(conv_w_lh[(long)0 * H + c]);
    const float w1 = lfm_bf16_to_f32(conv_w_lh[(long)1 * H + c]);
    const float w2 = lfm_bf16_to_f32(conv_w_lh[(long)2 * H + c]);
    const float w3 = lfm_bf16_to_f32(conv_w_lh[(long)3 * H + c]);
    const float w4 = lfm_bf16_to_f32(conv_w_lh[(long)4 * H + c]);
    const float w5 = lfm_bf16_to_f32(conv_w_lh[(long)5 * H + c]);
    const float w6 = lfm_bf16_to_f32(conv_w_lh[(long)6 * H + c]);

    const int pos0 = positions[0];
    float h0 = (pos0 - 6 >= 0) ? lfm_bf16_to_f32(state[(long)((pos0 - 6) & 31) * H + c]) : 0.0f;
    float h1 = (pos0 - 5 >= 0) ? lfm_bf16_to_f32(state[(long)((pos0 - 5) & 31) * H + c]) : 0.0f;
    float h2 = (pos0 - 4 >= 0) ? lfm_bf16_to_f32(state[(long)((pos0 - 4) & 31) * H + c]) : 0.0f;
    float h3 = (pos0 - 3 >= 0) ? lfm_bf16_to_f32(state[(long)((pos0 - 3) & 31) * H + c]) : 0.0f;
    float h4 = (pos0 - 2 >= 0) ? lfm_bf16_to_f32(state[(long)((pos0 - 2) & 31) * H + c]) : 0.0f;
    float h5 = (pos0 - 1 >= 0) ? lfm_bf16_to_f32(state[(long)((pos0 - 1) & 31) * H + c]) : 0.0f;

    for (int m = 0; m < M; ++m) {
        const long base = (long)m * (3 * H) + c;
        const float b = lfm_bf16_to_f32(bcx[base]);
        const float cg = lfm_bf16_to_f32(bcx[base + H]);
        const float x = lfm_bf16_to_f32(bcx[base + 2 * H]);
        const ushort gx_u = lfm_f32_to_bf16(b * x);
        const float gx = lfm_bf16_to_f32(gx_u);

        float acc = fma(h0, w0, 0.0f);
        acc = fma(h1, w1, acc);
        acc = fma(h2, w2, acc);
        acc = fma(h3, w3, acc);
        acc = fma(h4, w4, acc);
        acc = fma(h5, w5, acc);
        acc = fma(gx, w6, acc);

        out[(long)m * H + c] = lfm_f32_to_bf16(cg * lfm_bf16_to_f32(lfm_f32_to_bf16(acc)));
        state[(long)((pos0 + m) & 31) * H + c] = gx_u;

        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = gx;
    }
}

// Tiled L=7 causal depthwise short-conv prefill (32 rows/WG in register shift-register).
// Coalesced [7, H] weights loaded ONCE per 32 rows; bf16(B*x) computed ONCE per row (7x fewer reads).
// Exact k=0..6 FMA order (bit-exact with lfm_conv_prefill_bf16).
// Grid: (ceil(H/64), ceil(M/32), 1), local (64, 1, 1).
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void lfm_conv_prefill_tiled_l7_bf16(
    global const ushort* restrict bcx,       // [M, 3H]
    global const ushort* restrict conv_w_lh, // [7, H] coalesced
    global const ushort* restrict state,     // [32, H] ring (read-only)
    global const int*    restrict positions, // [M] contiguous
    global ushort*       restrict out,       // [M, H]
    const int M,
    const int H
) {
    const int c = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    const int m0 = (int)get_group_id(1) * 32;
    if (c >= H || m0 >= M) return;
    const int m1 = min(m0 + 32, M);
    const int pos0 = positions[0];
    const int p0 = pos0 + m0;

    const float w0 = lfm_bf16_to_f32(conv_w_lh[(long)0 * H + c]);
    const float w1 = lfm_bf16_to_f32(conv_w_lh[(long)1 * H + c]);
    const float w2 = lfm_bf16_to_f32(conv_w_lh[(long)2 * H + c]);
    const float w3 = lfm_bf16_to_f32(conv_w_lh[(long)3 * H + c]);
    const float w4 = lfm_bf16_to_f32(conv_w_lh[(long)4 * H + c]);
    const float w5 = lfm_bf16_to_f32(conv_w_lh[(long)5 * H + c]);
    const float w6 = lfm_bf16_to_f32(conv_w_lh[(long)6 * H + c]);

    #define LFM_PRIME_H(OFF) \
        (((p0 - (OFF)) >= pos0) \
            ? lfm_gated_x(bcx, m0 - (OFF), c, H) \
            : (((p0 - (OFF)) >= 0) ? lfm_bf16_to_f32(state[(long)((p0 - (OFF)) & 31) * H + c]) : 0.0f))

    float h0 = LFM_PRIME_H(6);
    float h1 = LFM_PRIME_H(5);
    float h2 = LFM_PRIME_H(4);
    float h3 = LFM_PRIME_H(3);
    float h4 = LFM_PRIME_H(2);
    float h5 = LFM_PRIME_H(1);
    #undef LFM_PRIME_H

    for (int m = m0; m < m1; ++m) {
        const long base = (long)m * (3 * H) + c;
        const float b = lfm_bf16_to_f32(bcx[base]);
        const float cg = lfm_bf16_to_f32(bcx[base + H]);
        const float x = lfm_bf16_to_f32(bcx[base + 2 * H]);
        const float gx = lfm_bf16_to_f32(lfm_f32_to_bf16(b * x));

        float acc = fma(h0, w0, 0.0f);
        acc = fma(h1, w1, acc);
        acc = fma(h2, w2, acc);
        acc = fma(h3, w3, acc);
        acc = fma(h4, w4, acc);
        acc = fma(h5, w5, acc);
        acc = fma(gx, w6, acc);

        out[(long)m * H + c] = lfm_f32_to_bf16(cg * lfm_bf16_to_f32(lfm_f32_to_bf16(acc)));
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = gx;
    }
}

// Fused sandwich RMSNorm + residual update + next RMSNorm for one row.
// Semantics: dn = bf16(rmsnorm(delta, w_delta)); hidden = bf16(hidden + dn);
//            out = bf16(rmsnorm(hidden, w_next))
// H == 2048 fast path: 0 KiB row SLM (only 128 B reduction scratch), coalesced 128-bit uint4
// loads AND coalesced 128-bit uint4 stores (1 fewer barrier, 2x WG residency).
// Grid: (M), local (256). H <= 2048.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void lfm_rmsnorm_residual_rmsnorm_bf16(
    global const ushort* restrict delta,   // [M, H] raw operator/FFN output
    global const ushort* restrict w_delta, // [H] post-operator/post-FFN norm weight
    global ushort*       restrict hidden,  // [M, H] updated in place
    global const ushort* restrict w_next,  // [H] next input norm weight
    global ushort*       restrict out,     // [M, H] next normalized input
    const int H,
    const float eps
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    if (H > 2048) return;

    local float sg_sums[16];
    local float sg_sums2[16];
    global const ushort* dr = delta + (long)m * H;
    global ushort* hr = hidden + (long)m * H;
    global ushort* orow = out + (long)m * H;

    if (H == 2048) {
        const uint4 d_pk  = ((global const uint4*)dr)[lid];
        const uint4 wd_pk = ((global const uint4*)w_delta)[lid];
        const uint4 h_pk  = ((global const uint4*)hr)[lid];
        const uint4 wn_pk = ((global const uint4*)w_next)[lid];

        const float d0 = as_float((d_pk.x & 0xFFFFu) << 16);
        const float d1 = as_float(d_pk.x & 0xFFFF0000u);
        const float d2 = as_float((d_pk.y & 0xFFFFu) << 16);
        const float d3 = as_float(d_pk.y & 0xFFFF0000u);
        const float d4 = as_float((d_pk.z & 0xFFFFu) << 16);
        const float d5 = as_float(d_pk.z & 0xFFFF0000u);
        const float d6 = as_float((d_pk.w & 0xFFFFu) << 16);
        const float d7 = as_float(d_pk.w & 0xFFFF0000u);

        float sum_sq = fma(d0, d0, 0.0f);
        sum_sq = fma(d1, d1, sum_sq);
        sum_sq = fma(d2, d2, sum_sq);
        sum_sq = fma(d3, d3, sum_sq);
        sum_sq = fma(d4, d4, sum_sq);
        sum_sq = fma(d5, d5, sum_sq);
        sum_sq = fma(d6, d6, sum_sq);
        sum_sq = fma(d7, d7, sum_sq);
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / 2048.0f + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_delta = sg_sums[0];

        const ushort h0b = lfm_f32_to_bf16(as_float((h_pk.x & 0xFFFFu) << 16) + lfm_bf16_to_f32(lfm_f32_to_bf16(d0 * inv_delta * as_float((wd_pk.x & 0xFFFFu) << 16))));
        const ushort h1b = lfm_f32_to_bf16(as_float(h_pk.x & 0xFFFF0000u)      + lfm_bf16_to_f32(lfm_f32_to_bf16(d1 * inv_delta * as_float(wd_pk.x & 0xFFFF0000u))));
        const ushort h2b = lfm_f32_to_bf16(as_float((h_pk.y & 0xFFFFu) << 16) + lfm_bf16_to_f32(lfm_f32_to_bf16(d2 * inv_delta * as_float((wd_pk.y & 0xFFFFu) << 16))));
        const ushort h3b = lfm_f32_to_bf16(as_float(h_pk.y & 0xFFFF0000u)      + lfm_bf16_to_f32(lfm_f32_to_bf16(d3 * inv_delta * as_float(wd_pk.y & 0xFFFF0000u))));
        const ushort h4b = lfm_f32_to_bf16(as_float((h_pk.z & 0xFFFFu) << 16) + lfm_bf16_to_f32(lfm_f32_to_bf16(d4 * inv_delta * as_float((wd_pk.z & 0xFFFFu) << 16))));
        const ushort h5b = lfm_f32_to_bf16(as_float(h_pk.z & 0xFFFF0000u)      + lfm_bf16_to_f32(lfm_f32_to_bf16(d5 * inv_delta * as_float(wd_pk.z & 0xFFFF0000u))));
        const ushort h6b = lfm_f32_to_bf16(as_float((h_pk.w & 0xFFFFu) << 16) + lfm_bf16_to_f32(lfm_f32_to_bf16(d6 * inv_delta * as_float((wd_pk.w & 0xFFFFu) << 16))));
        const ushort h7b = lfm_f32_to_bf16(as_float(h_pk.w & 0xFFFF0000u)      + lfm_bf16_to_f32(lfm_f32_to_bf16(d7 * inv_delta * as_float(wd_pk.w & 0xFFFF0000u))));

        ((global uint4*)hr)[lid] = (uint4)(
            (uint)h0b | ((uint)h1b << 16),
            (uint)h2b | ((uint)h3b << 16),
            (uint)h4b | ((uint)h5b << 16),
            (uint)h6b | ((uint)h7b << 16));

        const float hf0 = lfm_bf16_to_f32(h0b);
        const float hf1 = lfm_bf16_to_f32(h1b);
        const float hf2 = lfm_bf16_to_f32(h2b);
        const float hf3 = lfm_bf16_to_f32(h3b);
        const float hf4 = lfm_bf16_to_f32(h4b);
        const float hf5 = lfm_bf16_to_f32(h5b);
        const float hf6 = lfm_bf16_to_f32(h6b);
        const float hf7 = lfm_bf16_to_f32(h7b);

        sum_sq = fma(hf0, hf0, 0.0f);
        sum_sq = fma(hf1, hf1, sum_sq);
        sum_sq = fma(hf2, hf2, sum_sq);
        sum_sq = fma(hf3, hf3, sum_sq);
        sum_sq = fma(hf4, hf4, sum_sq);
        sum_sq = fma(hf5, hf5, sum_sq);
        sum_sq = fma(hf6, hf6, sum_sq);
        sum_sq = fma(hf7, hf7, sum_sq);
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums2[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float t = sub_group_reduce_add(sg_sums2[lane]);
            if (lane == 0) sg_sums2[0] = rsqrt(t / 2048.0f + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_next = sg_sums2[0];

        ((global uint4*)orow)[lid] = (uint4)(
            lfm_pack_bf16_pair(hf0 * inv_next * as_float((wn_pk.x & 0xFFFFu) << 16),
                               hf1 * inv_next * as_float(wn_pk.x & 0xFFFF0000u)),
            lfm_pack_bf16_pair(hf2 * inv_next * as_float((wn_pk.y & 0xFFFFu) << 16),
                               hf3 * inv_next * as_float(wn_pk.y & 0xFFFF0000u)),
            lfm_pack_bf16_pair(hf4 * inv_next * as_float((wn_pk.z & 0xFFFFu) << 16),
                               hf5 * inv_next * as_float(wn_pk.z & 0xFFFF0000u)),
            lfm_pack_bf16_pair(hf6 * inv_next * as_float((wn_pk.w & 0xFFFFu) << 16),
                               hf7 * inv_next * as_float(wn_pk.w & 0xFFFF0000u)));
        return;
    }

    float xv[8], wd[8], hv[8], wn[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = lid + k * 256;
        const bool ok = i < H;
        xv[k] = ok ? lfm_bf16_to_f32(dr[i]) : 0.0f;
        wd[k] = ok ? lfm_bf16_to_f32(w_delta[i]) : 0.0f;
        hv[k] = ok ? lfm_bf16_to_f32(hr[i]) : 0.0f;
        wn[k] = ok ? lfm_bf16_to_f32(w_next[i]) : 0.0f;
    }

    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (lid + k * 256 < H) sum_sq = fma(xv[k], xv[k], sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_delta = sg_sums[0];

    sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = lid + k * 256;
        const bool ok = i < H;
        const ushort dn = lfm_f32_to_bf16(xv[k] * inv_delta * wd[k]);
        const ushort hb = lfm_f32_to_bf16(hv[k] + lfm_bf16_to_f32(dn));
        if (ok) hr[i] = hb;
        hv[k] = lfm_bf16_to_f32(hb);
        if (ok) sum_sq = fma(hv[k], hv[k], sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums2[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums2[lane]);
        if (lane == 0) sg_sums2[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_next = sg_sums2[0];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = lid + k * 256;
        if (i < H) orow[i] = lfm_f32_to_bf16(hv[k] * inv_next * wn[k]);
    }
}

// Copies one post-FFN residual tap layer into the packed [M, num_taps * H] DFlash2 tap plane.
// Grid: (ceil(H/256), M), local (256).
kernel void lfm3_copy_taps_bf16(
    global const ushort* restrict hidden, // [M, H]
    global ushort*       restrict taps,   // [M, num_taps * H]
    const int H,
    const int tap_idx,
    const int num_taps
) {
    const int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int m = (int)get_group_id(1);
    if (c >= H) return;
    taps[(long)m * num_taps * H + (long)tap_idx * H + c] = hidden[(long)m * H + c];
}

// Applies the per-head sigmoid output gate produced by self_attn.gate_proj (generic fallback).
// Grid: (ceil(Hq*D/256), M), local (256).
kernel void lfm_attn_gate_mul_bf16(
    global const ushort* attn, // [M, Hq*D]; may alias out
    global const ushort* restrict gate, // [M, 32]
    global ushort*       out,  // [M, Hq*D]
    const int Hq,
    const int D
) {
    const int i = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int m = (int)get_group_id(1);
    const int n = Hq * D;
    if (i >= n) return;
    const int h = i / D;
    const float g = lfm_bf16_to_f32(gate[(long)m * 32 + h]);
    const float sig = lfm_bf16_to_f32(lfm_f32_to_bf16(1.0f / (1.0f + native_exp(-g))));
    const float a = lfm_bf16_to_f32(attn[(long)m * n + i]);
    out[(long)m * n + i] = lfm_f32_to_bf16(a * sig);
}

// Vectorized per-head sigmoid output gate for Hq == 16, D == 128 (1 SG per head, uint4 coalesced I/O).
// Computes 1 native_exp per head (128x fewer exp ops) and saturates VRAM bandwidth. Bit-exact!
// Grid: (M, 1, 1), local (256, 1, 1).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void lfm_attn_gate_mul_vec_bf16(
    global const ushort* attn,          // [M, 16*128]; may alias out
    global const ushort* restrict gate, // [M, 32]
    global ushort*       out            // [M, 16*128]
) {
    const int m = (int)get_group_id(0);
    const int h = (int)get_sub_group_id();       // 0..15 = head
    const int lane = (int)get_sub_group_local_id(); // 0..15 -> 8 BF16s/lane = 128 dims
    const float g = lfm_bf16_to_f32(gate[(long)m * 32 + h]);
    const float sig = lfm_bf16_to_f32(lfm_f32_to_bf16(1.0f / (1.0f + native_exp(-g))));
    const long row_off = ((long)m * 16 + h) * 16 + lane; // in uint4 units (16 uint4s = 128 ushorts)
    const uint4 pk = ((global const uint4*)attn)[row_off];
    ((global uint4*)out)[row_off] = (uint4)(
        lfm_pack_bf16_pair(as_float((pk.x & 0xFFFFu) << 16) * sig, as_float(pk.x & 0xFFFF0000u) * sig),
        lfm_pack_bf16_pair(as_float((pk.y & 0xFFFFu) << 16) * sig, as_float(pk.y & 0xFFFF0000u) * sig),
        lfm_pack_bf16_pair(as_float((pk.z & 0xFFFFu) << 16) * sig, as_float(pk.z & 0xFFFF0000u) * sig),
        lfm_pack_bf16_pair(as_float((pk.w & 0xFFFFu) << 16) * sig, as_float(pk.w & 0xFFFF0000u) * sig));
}

// =========================================================================
// LFM3 100%-Active-SG XMX FlashAttention Prefill (D=128, GQA=4: Hq=16, Hkv=4).
// Supports BOTH full causal (sliding_window == 0) AND sliding window (sliding_window > 0)!
// 16 SGs = 4 Q-tiles (32 Q rows/WG) x 4 GQA heads -> 4x more active SGs than generic
// attn_prefill_gqa_xmx_d128 and ~10x faster than scalar sliding attention!
// 0 B SLM, 0 B spill on bmg_g21 & bmg_g31.
// Grid: (ceil(M / 32), Hkv, 1), Local: (256, 1, 1).
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void lfm_attn_prefill_gqa4_xmx_d128(
    global const ushort* restrict q_in,       // [M, Hq, 128] BF16
    global const ushort* restrict k_cache,    // [max_seq, Hkv, 128] BF16
    global const ushort* restrict v_cache,    // [max_seq, Hkv, 128] BF16
    global const int*    restrict positions,  // [M], contiguous ascending
    global ushort*       restrict out_direct, // [M, Hq, 128] BF16
    const int M,
    const int Hq,
    const int Hkv,
    const int sliding_window,
    const float scale
) {
    const int wg_q  = (int)get_num_groups(0) - 1 - (int)get_group_id(0);
    const int hk    = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();        // 0..15
    const int lane  = (int)get_sub_group_local_id();  // 0..15
    const int sg_q  = sg >> 2;                        // 0..3 -> 8 Q rows each (32 rows/WG)
    const int sg_h  = sg & 3;                         // 0..3 -> 4 GQA heads
    const int hq    = hk * 4 + sg_h;

    const int wg_m0 = wg_q * 32;
    const int wg_m1 = min(M - 1, wg_m0 + 31);
    const int wg_pos_min = positions[wg_m0];
    const int wg_pos_max = positions[wg_m1];

    const int m0    = wg_m0 + sg_q * 8;
    const int q_cnt = clamp(M - m0, 0, 8);
    const int kv_pitch = Hkv * 256; // bytes per token row
    const float qk_scale = scale * 1.4426950408889634f;

    const int pos_l = (q_cnt > 0 && lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last = (q_cnt > 0) ? sub_group_broadcast(pos_l, q_cnt - 1) : -1;
    const int pos_min  = (q_cnt > 0) ? sub_group_broadcast(pos_l, 0) : 0;
    const uint inv_rows = (q_cnt < 8) ? ((0xFFu << q_cnt) & 0xFFu) : 0u;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (q_cnt > 0) {
        #define LFM_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 128); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        LFM_LOAD_Q_ROW(0) LFM_LOAD_Q_ROW(1) LFM_LOAD_Q_ROW(2) LFM_LOAD_Q_ROW(3)
        LFM_LOAD_Q_ROW(4) LFM_LOAD_Q_ROW(5) LFM_LOAD_Q_ROW(6) LFM_LOAD_Q_ROW(7)
        #undef LFM_LOAD_Q_ROW
    }

    const int k_begin  = (sliding_window > 0) ? max(0, wg_pos_min - sliding_window + 1) : 0;
    const int k_end    = wg_pos_max + 1;
    const int j_start  = k_begin >> 4;
    const int j_end    = (k_end + 15) >> 4;
    const int kcol     = hk * 64;
    const int vcol     = hk * 128;
    const int pf_is_v  = (sg >> 2) & 1;
    const int pf_c     = (sg & 3) * 32;
    const int pf_t_off = (sg >> 3) ? 32 : 16;

    const int sg_k_min = (sliding_window > 0) ? max(0, pos_min - sliding_window + 1) : 0;

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    for (int j = j_start; j < j_end; ++j) {
        const int r0 = j * 16;
        if (r0 + pf_t_off < k_end) {
            global void* pf_ptr = pf_is_v ? (global void*)v_cache : (global void*)k_cache;
            intel_sub_group_2d_block_prefetch_16b_16r16x2c(
                pf_ptr, kv_pitch, k_end, kv_pitch, (int2)(vcol + pf_c, r0 + pf_t_off));
        }
        if (q_cnt > 0 && r0 <= pos_last && r0 + 15 >= sg_k_min) {
            float8 sc = (float8)(0.0f);
            uint _b0[8], _b1[8], _b2[8], _b3[8];
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(kcol +  0, r0), _b0);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(kcol +  8, r0), _b1);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(kcol + 16, r0), _b2);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(kcol + 24, r0), _b3);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(vload8(0, _b0)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(vload8(0, _b1)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(vload8(0, _b2)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(vload8(0, _b3)), sc);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(kcol + 32, r0), _b0);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(kcol + 40, r0), _b1);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(kcol + 48, r0), _b2);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(kcol + 56, r0), _b3);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(vload8(0, _b0)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(vload8(0, _b1)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(vload8(0, _b2)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(vload8(0, _b3)), sc);
            sc *= qk_scale;

            const bool need_mask = (r0 + 15 > pos_min) ||
                                   (sliding_window > 0 && r0 < pos_last - sliding_window + 1) ||
                                   (inv_rows != 0u);
            if (need_mask) {
                const int tok = r0 + lane;
                uint am = 0u;
                if (tok < k_end) {
                    if (sliding_window > 0) {
                        am = ((uint)(tok <= pr.s0 && tok >= pr.s0 - sliding_window + 1) << 0) |
                             ((uint)(tok <= pr.s1 && tok >= pr.s1 - sliding_window + 1) << 1) |
                             ((uint)(tok <= pr.s2 && tok >= pr.s2 - sliding_window + 1) << 2) |
                             ((uint)(tok <= pr.s3 && tok >= pr.s3 - sliding_window + 1) << 3) |
                             ((uint)(tok <= pr.s4 && tok >= pr.s4 - sliding_window + 1) << 4) |
                             ((uint)(tok <= pr.s5 && tok >= pr.s5 - sliding_window + 1) << 5) |
                             ((uint)(tok <= pr.s6 && tok >= pr.s6 - sliding_window + 1) << 6) |
                             ((uint)(tok <= pr.s7 && tok >= pr.s7 - sliding_window + 1) << 7);
                    } else {
                        am = ((uint)(tok <= pr.s0) << 0) | ((uint)(tok <= pr.s1) << 1) |
                             ((uint)(tok <= pr.s2) << 2) | ((uint)(tok <= pr.s3) << 3) |
                             ((uint)(tok <= pr.s4) << 4) | ((uint)(tok <= pr.s5) << 5) |
                             ((uint)(tok <= pr.s6) << 6) | ((uint)(tok <= pr.s7) << 7);
                    }
                }
                #define LFM_MASK_ROW(R) sc.s##R = ((am >> (R)) & 1u) ? sc.s##R : -1e30f;
                LFM_MASK_ROW(0) LFM_MASK_ROW(1) LFM_MASK_ROW(2) LFM_MASK_ROW(3)
                LFM_MASK_ROW(4) LFM_MASK_ROW(5) LFM_MASK_ROW(6) LFM_MASK_ROW(7)
                #undef LFM_MASK_ROW
            }

            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p = native_exp2(sc - m_max);
            lp += p;
            const ushort8 ph = intel_convert_bfloat168_as_ushort8(p);
            const short8 pb = as_short8(ph);
            const short8 pl = as_short8(intel_convert_bfloat168_as_ushort8(p - as_float8(convert_uint8(ph) << 16)));
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(vcol +   0, r0), _b0);
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(vcol +  16, r0), _b1);
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(vcol +  32, r0), _b2);
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(vcol +  48, r0), _b3);
            int8 v0 = as_int8(vload8(0, _b0)), v1 = as_int8(vload8(0, _b1));
            int8 v2 = as_int8(vload8(0, _b2)), v3 = as_int8(vload8(0, _b3));
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, v0, o0); o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, v0, o0);
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, v1, o1); o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, v1, o1);
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, v2, o2); o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, v2, o2);
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, v3, o3); o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, v3, o3);
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(vcol +  64, r0), _b0);
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(vcol +  80, r0), _b1);
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(vcol +  96, r0), _b2);
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(vcol + 112, r0), _b3);
            v0 = as_int8(vload8(0, _b0)); v1 = as_int8(vload8(0, _b1));
            v2 = as_int8(vload8(0, _b2)); v3 = as_int8(vload8(0, _b3));
            o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, v0, o4); o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, v0, o4);
            o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, v1, o5); o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, v1, o5);
            o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, v2, o6); o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, v2, o6);
            o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, v3, o7); o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, v3, o7);
        }
        if (((j - j_start) & 15) == 0) barrier(CLK_GLOBAL_MEM_FENCE);
    }

    if (q_cnt > 0) {
        #define LFM_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const float _ni = (_nl > 0.0f) ? (1.0f / _nl) : 0.0f; \
            intel_sub_group_block_write_us8(out_direct + ((long)(m0 + (R)) * Hq + hq) * 128, (ushort8)( \
                lfm_f32_to_bf16(o0.s##R * _ni), lfm_f32_to_bf16(o1.s##R * _ni), lfm_f32_to_bf16(o2.s##R * _ni), lfm_f32_to_bf16(o3.s##R * _ni), \
                lfm_f32_to_bf16(o4.s##R * _ni), lfm_f32_to_bf16(o5.s##R * _ni), lfm_f32_to_bf16(o6.s##R * _ni), lfm_f32_to_bf16(o7.s##R * _ni))); \
        }
        LFM_STORE_ROW(0) LFM_STORE_ROW(1) LFM_STORE_ROW(2) LFM_STORE_ROW(3)
        LFM_STORE_ROW(4) LFM_STORE_ROW(5) LFM_STORE_ROW(6) LFM_STORE_ROW(7)
        #undef LFM_STORE_ROW
    }
}

// =========================================================================
// Batched M=2..16 KroQ Zipf-MCKP Tied lm_head XMX BF16 GEMM (k4, k3p5, k6).
// Swapped-DPAS (C^T = W @ X^T): reads each tier payload ONCE across M <= 16
// rows, transposes 8 vocab rows x 256 K in per-SG SLM (0 cross-SG barrier!),
// and executes 16 XMX BF16 DPAS ops per 256-K tile (~10x faster at M=16!).
// SLM: slm_x[16][262] (8.2 KiB) + slm_w[4][8][288] (18.0 KiB) = 26.2 KiB,
// 0 bank conflicts, 0 B spill on g21 + g31.
// Grid: (ceil(tier_rows / 32), 1, 1), Local: (64, 1, 1).
// =========================================================================
#define LFM_EXL3_MUL1_MULT       0x83DCD12Du
#define LFM_EXL3_C_MUL1_F32      0.00676727294921875f
#define LFM_INV_SQRT16           0.25f
#define LFM_INV_SQRT128          0.08838834764831845f
#define LFM_ZIPF_FLAG_BIT1_SUH   (1u << 4)
#define LFM_ZIPF_FLAG_USE_H16    (1u << 6)
#define LFM_WRAP_U32(IDX, D, N)  (((IDX) + (D) >= (uint)(N)) ? ((IDX) + (D) - (uint)(N)) : ((IDX) + (D)))

inline uint lfm_shfl_prev_u32(const uint cur, const uint wrap15, const int lane) {
    const uint up = sub_group_shuffle_up(cur, 1u);
    return select(up, wrap15, lane == 0);
}

inline ushort lfm_extract_k4_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 20u) ? (ushort)((cur_be >> r) | (prev_be << (32u - r))) : (ushort)(cur_be >> r);
}

inline ushort lfm_ext_64_to_16(const uint hi, const uint lo, const uint sh) {
    if (sh >= 32u) return (ushort)(hi >> (sh - 32u));
    if (sh <= 16u) return (ushort)(lo >> sh);
    return (ushort)((hi << (32u - sh)) | (lo >> sh));
}

inline float lfm_cubic02_f32(const ushort s) {
    const uint b = dot_acc_sat(as_uchar4((uint)s * LFM_EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x4B000000u);
    const float t = fma(as_float(b), LFM_EXL3_C_MUL1_F32, -56771.453125f);
    return t * fma(0.0189361572265625f, t * t, 0.94775390625f);
}

inline float lfm_fwht16_lane(float x, const int lane) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x;
}

inline void lfm_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) { const float o = sub_group_shuffle_xor(v[j], 1); v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; ++j) { const float o = sub_group_shuffle_xor(v[j], 2); v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; ++j) { const float o = sub_group_shuffle_xor(v[j], 4); v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; ++j) { const float o = sub_group_shuffle_xor(v[j], 8); v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) { const float a = v[j], b = v[j + 1]; v[j] = a + b; v[j + 1] = a - b; }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0; v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = (a + b) * LFM_INV_SQRT128;
        v[j + 4] = (a - b) * LFM_INV_SQRT128;
    }
}

// 4 SGs cooperate to transform M <= 16 rows for 256-elem tile ti into BF16 slm_x[16][262] (stride 131 dwords = 0 bank conflicts).
inline void lfm_zipf_fill_slm_x_bf16(
    global const ushort* restrict X_bf16,
    global const uchar*  restrict Suh_bit1,
    local ushort slm_x[16][262],
    const int ti,
    const int M,
    const int K_in,
    const uint z_flags,
    const int sg,
    const int lane
) {
    const bool use_h16 = ((z_flags & LFM_ZIPF_FLAG_USE_H16) != 0u);
    const bool use_suh = ((z_flags & LFM_ZIPF_FLAG_BIT1_SUH) != 0u) && (Suh_bit1 != 0);
    for (int m = sg; m < M; m += 4) {
        global const ushort* xrow = X_bf16 + (long)m * K_in;
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int k_base = (ti << 8) + (half_i << 7);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k_idx = k_base + (j << 4) + lane;
                float xv = (k_idx < K_in) ? lfm_bf16_to_f32(xrow[k_idx]) : 0.0f;
                if (use_suh && k_idx < K_in) {
                    const uint bit = (uint)((Suh_bit1[k_idx >> 3] >> (k_idx & 7)) & 1u);
                    xv = select(xv, -xv, bit != 0u);
                }
                v[j] = xv;
            }
            if (use_h16) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = lfm_fwht16_lane(v[j], lane) * LFM_INV_SQRT16;
            } else {
                lfm_fwht128_sg16(v, lane);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                slm_x[m][(half_i * 8 + j) * 16 + lane] = lfm_f32_to_bf16(v[j]);
            }
        }
    }
}

inline uint lfm_zipf_pack_bf16_pair(const ushort s0, const ushort s1) {
    return (uint)lfm_f32_to_bf16(lfm_cubic02_f32(s0)) | ((uint)lfm_f32_to_bf16(lfm_cubic02_f32(s1)) << 16);
}

inline float8 lfm_zipf_dpas_tile(
    local ushort slm_x[16][262],
    local ushort slm_w_sg[8][288],
    float8 acc,
    const int M,
    const int lane
) {
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    const bool valid_m = (lane < M);
    __attribute__((opencl_unroll_hint(4)))
    for (int kc = 0; kc < 16; ++kc) {
        const int8 xb = valid_m ? as_int8(vload8(0, (const local uint*)(&slm_x[lane][kc * 16]))) : (int8)(0);
        ushort wa[8];
        const int woff = kc * 18 + lane;
        #pragma unroll
        for (int r = 0; r < 8; ++r) wa[r] = slm_w_sg[r][woff];
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, wa)), xb, acc);
    }
    return acc;
}

inline void lfm_zipf_store_xmx_m16(
    const float8 acc,
    const int sg_row0,
    const int tier_rows,
    const uint tier_row_off,
    global const uint* restrict Inv_perm,
    global const half* restrict Row_scale,
    global float* restrict Logits,
    const int M,
    const int V,
    const int lane
) {
    if (lane < M) {
        global float* lrow_out = Logits + (long)lane * V;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lrow = sg_row0 + r;
            if (lrow < tier_rows) {
                const uint orig = Inv_perm[tier_row_off + (uint)lrow];
                lrow_out[orig] = acc[r] * (float)Row_scale[orig];
            }
        }
    }
}

// Batched Zipf lm_head XMX: K=4.0 (n16=64), M in 2..16. 32 rows/WG (8 rows/SG x 4 SGs).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
kernel void lfm_zipf_lmhead_k4_m16(
    global const ushort* restrict X_bf16,
    global const uint*   restrict Tier_payload,
    global const half*   restrict Row_scale,
    global const uchar*  restrict Suh_bit1,
    global const uint*   restrict Inv_perm,
    global float*        restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int M,
    const int V,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    local ushort slm_x[16][262];
    local ushort slm_w[4][8][288];
    const int wg_row0 = (int)get_group_id(0) * 32;
    if (wg_row0 >= tier_rows) return;
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 32u;
    const int sg_row0 = wg_row0 + sg * 8;

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int ti = 0; ti < n_tiles; ++ti) {
        lfm_zipf_fill_slm_x_bf16(X_bf16, Suh_bit1, slm_x, ti, M, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lrow = sg_row0 + r;
            local uint* wp = (local uint*)(&slm_w[sg][r][lane * 18]);
            if (lrow < tier_rows) {
                global const uint* tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 32u;
                const uint2 p2 = vload2((size_t)lane, tw);
                const uint w0 = rotate(p2.x, 16u), w1 = rotate(p2.y, 16u);
                const uint p0 = lfm_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane);
                uint4 q0, q1;
                q0.x = lfm_zipf_pack_bf16_pair(lfm_extract_k4_b16(w0, p0, 28u), lfm_extract_k4_b16(w0, p0, 24u));
                q0.y = lfm_zipf_pack_bf16_pair(lfm_extract_k4_b16(w0, p0, 20u), lfm_extract_k4_b16(w0, p0, 16u));
                q0.z = lfm_zipf_pack_bf16_pair(lfm_extract_k4_b16(w0, p0, 12u), lfm_extract_k4_b16(w0, p0,  8u));
                q0.w = lfm_zipf_pack_bf16_pair(lfm_extract_k4_b16(w0, p0,  4u), lfm_extract_k4_b16(w0, p0,  0u));
                q1.x = lfm_zipf_pack_bf16_pair(lfm_extract_k4_b16(w1, w0, 28u), lfm_extract_k4_b16(w1, w0, 24u));
                q1.y = lfm_zipf_pack_bf16_pair(lfm_extract_k4_b16(w1, w0, 20u), lfm_extract_k4_b16(w1, w0, 16u));
                q1.z = lfm_zipf_pack_bf16_pair(lfm_extract_k4_b16(w1, w0, 12u), lfm_extract_k4_b16(w1, w0,  8u));
                q1.w = lfm_zipf_pack_bf16_pair(lfm_extract_k4_b16(w1, w0,  4u), lfm_extract_k4_b16(w1, w0,  0u));
                vstore4(q0, 0, wp);
                vstore4(q1, 1, wp);
            } else {
                vstore4((uint4)(0u), 0, wp);
                vstore4((uint4)(0u), 1, wp);
            }
        }
        acc = lfm_zipf_dpas_tile(slm_x, slm_w[sg], acc, M, lane);
        if (ti + 1 < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    lfm_zipf_store_xmx_m16(acc, sg_row0, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
}

// Batched Zipf lm_head XMX: K=3.5 (n16=56), M in 2..16. 32 rows/WG (8 rows/SG x 4 SGs).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
kernel void lfm_zipf_lmhead_k3p5_m16(
    global const ushort* restrict X_bf16,
    global const uint*   restrict Tier_payload,
    global const half*   restrict Row_scale,
    global const uchar*  restrict Suh_bit1,
    global const uint*   restrict Inv_perm,
    global float*        restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int M,
    const int V,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    local ushort slm_x[16][262];
    local ushort slm_w[4][8][288];
    const int wg_row0 = (int)get_group_id(0) * 32;
    if (wg_row0 >= tier_rows) return;
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 28u;
    const uint sb      = (lane == 0) ? (56u * 16u - 16u) : ((uint)lane * 56u - 16u);
    const uint u0_i    = sb >> 5;
    const uint u1_i    = LFM_WRAP_U32(u0_i, 1u, 28u);
    const uint u2_i    = LFM_WRAP_U32(u0_i, 2u, 28u);
    const uint u3_i    = LFM_WRAP_U32(u0_i, 3u, 28u);
    const uint boff    = sb & 31u;
    const uint rsh     = (32u - boff) & 31u;
    const uint nz_mask = (uint)(-(int)(boff != 0u));
    const int sg_row0  = wg_row0 + sg * 8;

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int ti = 0; ti < n_tiles; ++ti) {
        lfm_zipf_fill_slm_x_bf16(X_bf16, Suh_bit1, slm_x, ti, M, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lrow = sg_row0 + r;
            local uint* wp = (local uint*)(&slm_w[sg][r][lane * 18]);
            if (lrow < tier_rows) {
                global const uint* tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 28u;
                const uint w0 = rotate(tw[u0_i], 16u), w1 = rotate(tw[u1_i], 16u);
                const uint w2 = rotate(tw[u2_i], 16u), w3 = rotate(tw[u3_i], 16u);
                const uint hi  = (w0 << boff) | ((w1 >> rsh) & nz_mask);
                const uint mid = (w1 << boff) | ((w2 >> rsh) & nz_mask);
                const uint lo  = (w2 << boff) | ((w3 >> rsh) & nz_mask);
                uint4 q0, q1;
                q0.x = lfm_zipf_pack_bf16_pair(lfm_ext_64_to_16(hi,  mid, 45u), lfm_ext_64_to_16(hi,  mid, 41u));
                q0.y = lfm_zipf_pack_bf16_pair(lfm_ext_64_to_16(hi,  mid, 38u), lfm_ext_64_to_16(hi,  mid, 34u));
                q0.z = lfm_zipf_pack_bf16_pair(lfm_ext_64_to_16(hi,  mid, 31u), lfm_ext_64_to_16(hi,  mid, 27u));
                q0.w = lfm_zipf_pack_bf16_pair(lfm_ext_64_to_16(hi,  mid, 24u), lfm_ext_64_to_16(hi,  mid, 20u));
                q1.x = lfm_zipf_pack_bf16_pair(lfm_ext_64_to_16(hi,  mid, 17u), lfm_ext_64_to_16(hi,  mid, 13u));
                q1.y = lfm_zipf_pack_bf16_pair(lfm_ext_64_to_16(hi,  mid, 10u), lfm_ext_64_to_16(hi,  mid,  6u));
                q1.z = lfm_zipf_pack_bf16_pair(lfm_ext_64_to_16(hi,  mid,  3u), lfm_ext_64_to_16(mid, lo,  31u));
                q1.w = lfm_zipf_pack_bf16_pair(lfm_ext_64_to_16(mid, lo,  28u), lfm_ext_64_to_16(mid, lo,  24u));
                vstore4(q0, 0, wp);
                vstore4(q1, 1, wp);
            } else {
                vstore4((uint4)(0u), 0, wp);
                vstore4((uint4)(0u), 1, wp);
            }
        }
        acc = lfm_zipf_dpas_tile(slm_x, slm_w[sg], acc, M, lane);
        if (ti + 1 < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    lfm_zipf_store_xmx_m16(acc, sg_row0, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
}

// Batched Zipf lm_head XMX: K=6.0 (n16=96), M in 2..16. 32 rows/WG (8 rows/SG x 4 SGs).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
kernel void lfm_zipf_lmhead_k6_m16(
    global const ushort* restrict X_bf16,
    global const uint*   restrict Tier_payload,
    global const half*   restrict Row_scale,
    global const uchar*  restrict Suh_bit1,
    global const uint*   restrict Inv_perm,
    global float*        restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int M,
    const int V,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    local ushort slm_x[16][262];
    local ushort slm_w[4][8][288];
    const int wg_row0 = (int)get_group_id(0) * 32;
    if (wg_row0 >= tier_rows) return;
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 48u;
    const int sg_row0 = wg_row0 + sg * 8;

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int ti = 0; ti < n_tiles; ++ti) {
        lfm_zipf_fill_slm_x_bf16(X_bf16, Suh_bit1, slm_x, ti, M, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lrow = sg_row0 + r;
            local uint* wp = (local uint*)(&slm_w[sg][r][lane * 18]);
            if (lrow < tier_rows) {
                global const uint* tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 48u;
                const uint w0 = rotate(tw[lane * 3 + 0], 16u);
                const uint w1 = rotate(tw[lane * 3 + 1], 16u);
                const uint w2 = rotate(tw[lane * 3 + 2], 16u);
                const uint p0 = lfm_shfl_prev_u32(w2, sub_group_broadcast(w2, 15u), lane);
                uint4 q0, q1;
                q0.x = lfm_zipf_pack_bf16_pair((ushort)((p0 <<  6) | (w0 >> 26)), (ushort)((p0 << 12) | (w0 >> 20)));
                q0.y = lfm_zipf_pack_bf16_pair((ushort)(w0 >> 14),                (ushort)(w0 >>  8));
                q0.z = lfm_zipf_pack_bf16_pair((ushort)(w0 >>  2),                (ushort)((w0 <<  4) | (w1 >> 28)));
                q0.w = lfm_zipf_pack_bf16_pair((ushort)((w0 << 10) | (w1 >> 22)), (ushort)(w1 >> 16));
                q1.x = lfm_zipf_pack_bf16_pair((ushort)(w1 >> 10),                (ushort)(w1 >>  4));
                q1.y = lfm_zipf_pack_bf16_pair((ushort)((w1 <<  2) | (w2 >> 30)), (ushort)((w1 <<  8) | (w2 >> 24)));
                q1.z = lfm_zipf_pack_bf16_pair((ushort)((w1 << 14) | (w2 >> 18)), (ushort)(w2 >> 12));
                q1.w = lfm_zipf_pack_bf16_pair((ushort)(w2 >>  6),                (ushort)(w2 >>  0));
                vstore4(q0, 0, wp);
                vstore4(q1, 1, wp);
            } else {
                vstore4((uint4)(0u), 0, wp);
                vstore4((uint4)(0u), 1, wp);
            }
        }
        acc = lfm_zipf_dpas_tile(slm_x, slm_w[sg], acc, M, lane);
        if (ti + 1 < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    lfm_zipf_store_xmx_m16(acc, sg_row0, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
}

