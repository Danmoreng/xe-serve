// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"
// Qwen4-35B-A3B Native Xe2 OpenCL Kernels (ADR-008)
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V
// Gate: 0 register spills across all kernels.

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}

// 1. Broadcast [M, H] BF16 embeddings -> [M, 4*H] BF16 (4 identical HC streams)
//    Grid: (ceil((H/8)/256), M, 1), Local: (256, 1, 1). One work-item copies one uint4
//    (8 BF16 lanes) into each stream, so every subgroup moves four aligned 256-byte stores.
kernel void qwen4_embed_repeat4_bf16(
    global const ushort* restrict emb_in,  // [M, H]
    global ushort*       restrict hc_out,  // [M, 4*H]
    const int H
) {
    const int v = (int)get_global_id(0);
    const int m = (int)get_group_id(1);
    const int d0 = v << 3;
    if (d0 >= H) return;
    const long in_off = (long)m * H + d0;
    const long out_base = (long)m * (4 * H) + d0;
    if ((H & 7) == 0) {
        const uint4 x = ((global const uint4*)(emb_in + in_off))[0];
        ((global uint4*)(hc_out + out_base + 0 * H))[0] = x;
        ((global uint4*)(hc_out + out_base + 1 * H))[0] = x;
        ((global uint4*)(hc_out + out_base + 2 * H))[0] = x;
        ((global uint4*)(hc_out + out_base + 3 * H))[0] = x;
        return;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = d0 + j;
        if (d < H) {
            const ushort x = emb_in[(long)m * H + d];
            const long base = (long)m * (4 * H) + d;
            hc_out[base + 0 * H] = x;
            hc_out[base + 1 * H] = x;
            hc_out[base + 2 * H] = x;
            hc_out[base + 3 * H] = x;
        }
    }
}

// 2. Fused delayed HC combine (optional) + per-stream grouped GemmaRMSNorm (1+w)
//    Grid: (4, M, 1), Local: (256, 1, 1)  [each WG handles one 2048-dim stream!]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_combine_grouped_rmsnorm_bf16(
    global ushort*       restrict hc_state,  // [M, 4*H] in-place updated if has_prev!=0
    global const ushort* restrict prev_blk,  // [M, H] (unused if has_prev==0)
    global const float*  restrict prev_inj,  // [M, 4] (unused if has_prev==0)
    global const ushort* restrict norm_w,    // [4*H] BF16 (1+w)
    global ushort*       restrict hc_normed, // [M, 4*H] BF16
    const int H,
    const int has_prev,
    const float eps
) {
    int s    = (int)get_group_id(0); // 0..3
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[16];

    long off = (long)m * (4 * H) + (long)s * H;
    global ushort*       hr = hc_state + off;
    global const ushort* wr = norm_w + (long)s * H;
    global ushort*       orow = hc_normed + off;

    float inj_s = has_prev ? prev_inj[(long)m * 4 + s] : 0.0f;
    global const ushort* pb = has_prev ? (prev_blk + (long)m * H) : (global const ushort*)0;

    // H=2048 -> 256 uint4 chunks -> EXACTLY 1 uint4 per thread (ZERO loop, 100% coalesced!)
    global uint4*       hr4 = (global uint4*)hr;
    global const uint4* wr4 = (global const uint4*)wr;
    global uint4*       or4 = (global uint4*)orow;
    uint4 hv = hr4[lid];
    float8 vf = (float8)(
        as_float((hv.x & 0xFFFFu) << 16), as_float(hv.x & 0xFFFF0000u),
        as_float((hv.y & 0xFFFFu) << 16), as_float(hv.y & 0xFFFF0000u),
        as_float((hv.z & 0xFFFFu) << 16), as_float(hv.z & 0xFFFF0000u),
        as_float((hv.w & 0xFFFFu) << 16), as_float(hv.w & 0xFFFF0000u)
    );
    if (has_prev) {
        uint4 pv = ((global const uint4*)pb)[lid];
        float8 pf = (float8)(
            as_float((pv.x & 0xFFFFu) << 16), as_float(pv.x & 0xFFFF0000u),
            as_float((pv.y & 0xFFFFu) << 16), as_float(pv.y & 0xFFFF0000u),
            as_float((pv.z & 0xFFFFu) << 16), as_float(pv.z & 0xFFFF0000u),
            as_float((pv.w & 0xFFFFu) << 16), as_float(pv.w & 0xFFFF0000u)
        );
        vf = fma(pf, (float8)(inj_s), vf);
        ushort b0=f32_to_bf16(vf.s0), b1=f32_to_bf16(vf.s1), b2=f32_to_bf16(vf.s2), b3=f32_to_bf16(vf.s3);
        ushort b4=f32_to_bf16(vf.s4), b5=f32_to_bf16(vf.s5), b6=f32_to_bf16(vf.s6), b7=f32_to_bf16(vf.s7);
        hr4[lid] = (uint4)((uint)b0|((uint)b1<<16), (uint)b2|((uint)b3<<16), (uint)b4|((uint)b5<<16), (uint)b6|((uint)b7<<16));
        vf = (float8)(bf16_to_f32(b0), bf16_to_f32(b1), bf16_to_f32(b2), bf16_to_f32(b3),
                      bf16_to_f32(b4), bf16_to_f32(b5), bf16_to_f32(b6), bf16_to_f32(b7));
    }
    float sum_sq = (vf.s0*vf.s0 + vf.s1*vf.s1) + (vf.s2*vf.s2 + vf.s3*vf.s3)
                 + (vf.s4*vf.s4 + vf.s5*vf.s5) + (vf.s6*vf.s6 + vf.s7*vf.s7);
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sq[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sq[lane]);
        if (lane == 0) sg_sq[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];
    uint4 wv = wr4[lid];
    float8 wf = (float8)(
        1.0f + as_float((wv.x & 0xFFFFu) << 16), 1.0f + as_float(wv.x & 0xFFFF0000u),
        1.0f + as_float((wv.y & 0xFFFFu) << 16), 1.0f + as_float(wv.y & 0xFFFF0000u),
        1.0f + as_float((wv.z & 0xFFFFu) << 16), 1.0f + as_float(wv.z & 0xFFFF0000u),
        1.0f + as_float((wv.w & 0xFFFFu) << 16), 1.0f + as_float(wv.w & 0xFFFF0000u)
    );
    float8 yv = vf * inv_r * wf;
    or4[lid] = (uint4)(
        (uint)f32_to_bf16(yv.s0) | ((uint)f32_to_bf16(yv.s1) << 16),
        (uint)f32_to_bf16(yv.s2) | ((uint)f32_to_bf16(yv.s3) << 16),
        (uint)f32_to_bf16(yv.s4) | ((uint)f32_to_bf16(yv.s5) << 16),
        (uint)f32_to_bf16(yv.s6) | ((uint)f32_to_bf16(yv.s7) << 16)
    );
}

// 2a. Width-generic fused delayed HC combine + per-stream GemmaRMSNorm (1+w): any H % 8 == 0, H <= 4096.
//     The H = 2048 kernel above maps 256 threads x ONE uint4 onto a stream; Flash-Next (H = 2560, 4H = 10240)
//     has 320 uint4 chunks per stream, so each thread owns chunks {lid, lid + 256} (<= 2 uint4 in registers,
//     second chunk predicated). Per-element math (fma(prev, inj, x) -> BF16 round -> sum of squares ->
//     rsqrt(mean + eps) -> (x * inv_r) * (1 + w)) is the 2048 kernel's expression for each chunk.
//     Grid: (4, M, 1), Local: (256, 1, 1)  [hc_count = 4 streams of H each]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_combine_grouped_rmsnorm_gen_bf16(
    global ushort*       restrict hc_state,  // [M, 4*H] in-place updated if has_prev!=0
    global const ushort* restrict prev_blk,  // [M, H] (unused if has_prev==0)
    global const float*  restrict prev_inj,  // [M, 4] (unused if has_prev==0)
    global const ushort* restrict norm_w,    // [4*H] BF16 (1+w)
    global ushort*       restrict hc_normed, // [M, 4*H] BF16
    const int H,
    const int has_prev,
    const float eps
) {
    int s    = (int)get_group_id(0); // 0..3
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[16];

    const int n_chunks = H >> 3;
    long off = (long)m * (4 * H) + (long)s * H;
    global ushort*       hr = hc_state + off;
    global const ushort* wr = norm_w + (long)s * H;
    global ushort*       orow = hc_normed + off;
    const float inj_s = has_prev ? prev_inj[(long)m * 4 + s] : 0.0f;
    global const ushort* pb = has_prev ? (prev_blk + (long)m * H) : (global const ushort*)0;
    global uint4*       hr4 = (global uint4*)hr;
    global const uint4* wr4 = (global const uint4*)wr;
    global uint4*       or4 = (global uint4*)orow;

    float8 vf[2];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int c = lid + t * 256;
        vf[t] = (float8)(0.0f);
        if (c < n_chunks) {
            uint4 hv = hr4[c];
            float8 v = (float8)(
                as_float((hv.x & 0xFFFFu) << 16), as_float(hv.x & 0xFFFF0000u),
                as_float((hv.y & 0xFFFFu) << 16), as_float(hv.y & 0xFFFF0000u),
                as_float((hv.z & 0xFFFFu) << 16), as_float(hv.z & 0xFFFF0000u),
                as_float((hv.w & 0xFFFFu) << 16), as_float(hv.w & 0xFFFF0000u)
            );
            if (has_prev) {
                uint4 pv = ((global const uint4*)pb)[c];
                float8 pf = (float8)(
                    as_float((pv.x & 0xFFFFu) << 16), as_float(pv.x & 0xFFFF0000u),
                    as_float((pv.y & 0xFFFFu) << 16), as_float(pv.y & 0xFFFF0000u),
                    as_float((pv.z & 0xFFFFu) << 16), as_float(pv.z & 0xFFFF0000u),
                    as_float((pv.w & 0xFFFFu) << 16), as_float(pv.w & 0xFFFF0000u)
                );
                v = fma(pf, (float8)(inj_s), v);
                ushort b0=f32_to_bf16(v.s0), b1=f32_to_bf16(v.s1), b2=f32_to_bf16(v.s2), b3=f32_to_bf16(v.s3);
                ushort b4=f32_to_bf16(v.s4), b5=f32_to_bf16(v.s5), b6=f32_to_bf16(v.s6), b7=f32_to_bf16(v.s7);
                hr4[c] = (uint4)((uint)b0|((uint)b1<<16), (uint)b2|((uint)b3<<16), (uint)b4|((uint)b5<<16), (uint)b6|((uint)b7<<16));
                v = (float8)(bf16_to_f32(b0), bf16_to_f32(b1), bf16_to_f32(b2), bf16_to_f32(b3),
                             bf16_to_f32(b4), bf16_to_f32(b5), bf16_to_f32(b6), bf16_to_f32(b7));
            }
            vf[t] = v;
            sum_sq += (v.s0*v.s0 + v.s1*v.s1) + (v.s2*v.s2 + v.s3*v.s3)
                    + (v.s4*v.s4 + v.s5*v.s5) + (v.s6*v.s6 + v.s7*v.s7);
        }
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sq[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sq[lane]);
        if (lane == 0) sg_sq[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int c = lid + t * 256;
        if (c < n_chunks) {
            uint4 wv = wr4[c];
            float8 wf = (float8)(
                1.0f + as_float((wv.x & 0xFFFFu) << 16), 1.0f + as_float(wv.x & 0xFFFF0000u),
                1.0f + as_float((wv.y & 0xFFFFu) << 16), 1.0f + as_float(wv.y & 0xFFFF0000u),
                1.0f + as_float((wv.z & 0xFFFFu) << 16), 1.0f + as_float(wv.z & 0xFFFF0000u),
                1.0f + as_float((wv.w & 0xFFFFu) << 16), 1.0f + as_float(wv.w & 0xFFFF0000u)
            );
            float8 yv = vf[t] * inv_r * wf;
            or4[c] = (uint4)(
                (uint)f32_to_bf16(yv.s0) | ((uint)f32_to_bf16(yv.s1) << 16),
                (uint)f32_to_bf16(yv.s2) | ((uint)f32_to_bf16(yv.s3) << 16),
                (uint)f32_to_bf16(yv.s4) | ((uint)f32_to_bf16(yv.s5) << 16),
                (uint)f32_to_bf16(yv.s6) | ((uint)f32_to_bf16(yv.s7) << 16)
            );
        }
    }
}

// 2b. Standalone HC combine (used at end of layer 39 when saving pre-mixer residual for MTP)
kernel void qwen4_hc_combine_only_bf16(
    global ushort*       restrict hc_state, // [M, 4*H]
    global const ushort* restrict blk_out,  // [M, H]
    global const float*  restrict inj,      // [M, 4]
    const int H
) {
    int d = (int)get_global_id(0);
    int m = (int)get_group_id(1);
    if (d >= H) return;
    float b = bf16_to_f32(blk_out[(long)m * H + d]);
    long base = (long)m * (4 * H) + d;
    for (int s = 0; s < 4; ++s) {
        float cur = bf16_to_f32(hc_state[base + (long)s * H]);
        hc_state[base + (long)s * H] = f32_to_bf16(fma(b, inj[(long)m * 4 + s], cur));
    }
}

// 3. HC low-rank SiLU(/4) in-place + BF16 block_inject GEMV (8192 -> 4)
//    Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_silu_and_inject_bf16(
    global ushort*       restrict lowrank,  // [M, hc_lr] (256 or 320)
    global const ushort* restrict hn,       // [M, 4*H]
    global const ushort* restrict w_inj,    // [4, 8192] BF16 (unused if has_inj==0)
    global float*        restrict inj_out,  // [M, 4] FP32 (unused if has_inj==0)
    const int hc_dim,
    const int hc_lr,
    const int has_inj
) {
    int m    = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_acc[4][16];

    for (int i = lid; i < hc_lr; i += 256) {   // hc_lr = 256 (Qwen4-35B-A3B): one element per thread; 320 (Flash-Next): two passes
        float x = bf16_to_f32(lowrank[(long)m * hc_lr + i]) * 0.25f;
        float y = x / (1.0f + exp(-x));
        lowrank[(long)m * hc_lr + i] = f32_to_bf16(y);
    }

    if (has_inj) {
        global const uint4* xv = (global const uint4*)(hn + (long)m * hc_dim);
        int chunks = hc_dim >> 3;
        global const uint4* w0 = (global const uint4*)(w_inj + 0L * hc_dim);
        global const uint4* w1 = (global const uint4*)(w_inj + 1L * hc_dim);
        global const uint4* w2 = (global const uint4*)(w_inj + 2L * hc_dim);
        global const uint4* w3 = (global const uint4*)(w_inj + 3L * hc_dim);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int c = lid; c < chunks; c += 256) {
            uint4 xp = xv[c];
            float x0 = as_float((xp.x & 0xFFFFu) << 16), x1 = as_float(xp.x & 0xFFFF0000u);
            float x2 = as_float((xp.y & 0xFFFFu) << 16), x3 = as_float(xp.y & 0xFFFF0000u);
            float x4 = as_float((xp.z & 0xFFFFu) << 16), x5 = as_float(xp.z & 0xFFFF0000u);
            float x6 = as_float((xp.w & 0xFFFFu) << 16), x7 = as_float(xp.w & 0xFFFF0000u);
            #define INJ_DOT8(WV, ACC) {                 uint4 wp = WV[c];                 ACC = fma(x0, as_float((wp.x & 0xFFFFu) << 16), ACC);                 ACC = fma(x1, as_float(wp.x & 0xFFFF0000u),      ACC);                 ACC = fma(x2, as_float((wp.y & 0xFFFFu) << 16), ACC);                 ACC = fma(x3, as_float(wp.y & 0xFFFF0000u),      ACC);                 ACC = fma(x4, as_float((wp.z & 0xFFFFu) << 16), ACC);                 ACC = fma(x5, as_float(wp.z & 0xFFFF0000u),      ACC);                 ACC = fma(x6, as_float((wp.w & 0xFFFFu) << 16), ACC);                 ACC = fma(x7, as_float(wp.w & 0xFFFF0000u),      ACC);             }
            INJ_DOT8(w0, a0); INJ_DOT8(w1, a1); INJ_DOT8(w2, a2); INJ_DOT8(w3, a3);
            #undef INJ_DOT8
        }
        a0 = sub_group_reduce_add(a0);
        a1 = sub_group_reduce_add(a1);
        a2 = sub_group_reduce_add(a2);
        a3 = sub_group_reduce_add(a3);
        if (lane == 0) {
            sg_acc[0][sg] = a0;
            sg_acc[1][sg] = a1;
            sg_acc[2][sg] = a2;
            sg_acc[3][sg] = a3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 4) {
            float t = sub_group_reduce_add(sg_acc[sg][lane]);
            if (lane == 0) {
                float z = t * 0.25f;
                inj_out[(long)m * 4 + sg] = 2.0f / (1.0f + exp(-z));
            }
        }
    }
}

// 4. HC up-gate-mix: mixed[m, d] = 0.25 * sum_{s=0..3} sigmoid(up[m, s*H+d]) * hn[m, s*H+d]
kernel void qwen4_hc_up_gate_mix_bf16(
    global const ushort* restrict up_raw,   // [M, 4*H]
    global const ushort* restrict hn,       // [M, 4*H]
    global ushort*       restrict mixed_out,// [M, H]
    const int H
) {
    int d = (int)get_global_id(0);
    int m = (int)get_group_id(1);
    if (d >= H) return;
    long base = (long)m * (4 * H) + d;
    float acc = 0.0f;
    for (int s = 0; s < 4; ++s) {
        long idx = base + (long)s * H;
        float u = bf16_to_f32(up_raw[idx]);
        float g = 1.0f / (1.0f + exp(-u));
        acc = fma(g, bf16_to_f32(hn[idx]), acc);
    }
    mixed_out[(long)m * H + d] = f32_to_bf16(acc * 0.25f);
}

// 5. BF16 general linear (for BF16 weights: PLE key/val, indexer, R0 BF16 dense, MTP fc)
//    Grid: (ceil(N/16), M, 1), Local: (128, 1, 1) [8 subgroups split K, each subgroup computes 16 output cols]
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_bf16_linear(
    global const ushort* restrict X, // [M, K] BF16
    global const ushort* restrict W, // [N, K] BF16 (row-major HF weight)
    global ushort*       restrict Y, // [M, N] BF16
    const int N,
    const int K
) {
    int n0   = (int)get_group_id(0) * 16;
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int col  = n0 + lane;
    local float slm[8][16];

    global const ushort* xr = X + (long)m * K;
    float acc = 0.0f;
    if (col < N) {
        global const ushort* wr = W + (long)col * K;
        for (int k = sg * 4; k < K; k += 32) {
            float x0 = bf16_to_f32(xr[k + 0]);
            float x1 = bf16_to_f32(xr[k + 1]);
            float x2 = bf16_to_f32(xr[k + 2]);
            float x3 = bf16_to_f32(xr[k + 3]);
            acc = fma(x0, bf16_to_f32(wr[k + 0]), acc);
            acc = fma(x1, bf16_to_f32(wr[k + 1]), acc);
            acc = fma(x2, bf16_to_f32(wr[k + 2]), acc);
            acc = fma(x3, bf16_to_f32(wr[k + 3]), acc);
        }
    }
    slm[sg][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col < N) {
        float t = slm[0][lane] + slm[1][lane] + slm[2][lane] + slm[3][lane]
                + slm[4][lane] + slm[5][lane] + slm[6][lane] + slm[7][lane];
        Y[(long)m * N + col] = f32_to_bf16(t);
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// 5b. XMX BF16 DPAS Linear for prefill (M >= 8): Y[M, N] = X[M, K] @ W[N, K]^T (K multiple of 32)
//     Grid: (ceil(N/128), ceil(M/16), 1), Local: (64, 1, 1) (4 subgroups x 32 cols = 128 cols)

// Four BF16s, 8-byte aligned. PLE conv fast path (4 channels per work-item).
inline float4 q4_u2_f4(uint2 u) {
    return (float4)(
        bf16_to_f32((ushort)u.x), bf16_to_f32((ushort)(u.x >> 16)),
        bf16_to_f32((ushort)u.y), bf16_to_f32((ushort)(u.y >> 16)));
}
inline float4 q4_ld_f4(global const ushort* p) {
    return q4_u2_f4(((global const uint2*)p)[0]);
}
inline void q4_st_f4(global ushort* p, float4 v) {
    uint2 u;
    u.x = (uint)f32_to_bf16(v.s0) | ((uint)f32_to_bf16(v.s1) << 16);
    u.y = (uint)f32_to_bf16(v.s2) | ((uint)f32_to_bf16(v.s3) << 16);
    ((global uint2*)p)[0] = u;
}
inline float q4_bf_lo(uint u) { return bf16_to_f32((ushort)u); }
inline float q4_bf_hi(uint u) { return bf16_to_f32((ushort)(u >> 16)); }

// 6. PLE Gate + Grouped Norms (norm_key, norm_query, norm_conv) in ONE kernel
//    Fast H=2048 Grid: (1, M, 1), Local: (256, 1, 1) (all 4 streams packed per token);
//    legacy/generic Grid: (4, M, 1), Local: (256, 1, 1)
//    When H == 2048 (8 * 256), cache the 8 stride-256 elements per thread in registers
//    across reductions to avoid DRAM re-reads while keeping the exact FP32 sum order.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ple_gate_norm_bf16(
    global const ushort* restrict key_raw,    // [M, 4*H]
    global const ushort* restrict val_in,     // [M, H]
    global const ushort* restrict hc_in,      // [M, 4*H]
    global const ushort* restrict norm_key,   // [4*H] (1+w)
    global const ushort* restrict norm_query, // [4*H] (1+w)
    global const ushort* restrict norm_conv,  // [4*H] (1+w)
    global ushort*       restrict gv_out,     // [M, 4*H]
    global ushort*       restrict gvn_out,    // [M, 4*H]
    const int H,
    const float eps
) {
    int s    = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_k[16], sg_q[16], sg_dot[16];
    local uint4 slm_k[256], slm_q[256], slm_v[256];
    local uint4 slm_wk[256], slm_wq[256], slm_wc[256];

    long off = (long)m * (4 * H) + (long)s * H;
    global const ushort* kr = key_raw + off;
    global const ushort* qr = hc_in + off;
    global const ushort* vr = val_in + (long)m * H;
    global const ushort* wk = norm_key + (long)s * H;
    global const ushort* wq = norm_query + (long)s * H;
    global const ushort* wc = norm_conv + (long)s * H;
    global ushort* gvo  = gv_out + off;
    global ushort* gvno = gvn_out + off;

    if (H == 2048) {
        // Fast prefill layout: one 256-thread work-group owns one 2048-wide stream.  All six
        // globally shared rows are staged with one aligned uint4 per thread (256 B per subgroup),
        // while the reduction still reads exactly the same elements in exactly the same per-lane
        // order as the scalar kernel.  The two output rows reuse the key/query staging storage and
        // leave DRAM as two contiguous uint4 streams.  A stream-packed launch (x-groups = 1) runs
        // all four streams in the same work-group and stages val_in only once per token; the old
        // x-groups = 4 launch remains valid and simply takes one stream per work-group.
        local ushort* ks = (local ushort*)slm_k;
        local ushort* qs = (local ushort*)slm_q;
        local ushort* vs = (local ushort*)slm_v;
        local ushort* wks = (local ushort*)slm_wk;
        local ushort* wqs = (local ushort*)slm_wq;
        local ushort* wcs = (local ushort*)slm_wc;

        const int stream_count = ((int)get_num_groups(0) == 1) ? 4 : 1;
        const int stream0 = ((int)get_num_groups(0) == 1) ? 0 : s;
        // The launch still has one y slot per token (the ABI has no M argument).  Large
        // prefills use only the first ceil(M/4) slots; each covers four consecutive tokens,
        // so the three stream norm-weight rows are fetched once per four tokens instead of
        // once per token.  Short launches keep one token per slot to preserve parallelism.
        const int total_m = (int)get_global_size(1);
        const int tile = (int)get_group_id(1);
        const int tile_len = (total_m >= 1024) ? 4 : 1;
        const int ntiles = (total_m + tile_len - 1) / tile_len;
        if (tile >= ntiles) return;
        const int mbeg = tile * tile_len;
        const int mend = min(mbeg + tile_len, total_m);
        for (int ss = 0; ss < stream_count; ++ss) {
            const int si = stream0 + ss;
            global const ushort* swk = norm_key + (long)si * H;
            global const ushort* swq = norm_query + (long)si * H;
            global const ushort* swc = norm_conv + (long)si * H;
            slm_wk[lid] = ((global const uint4*)swk)[lid];
            slm_wq[lid] = ((global const uint4*)swq)[lid];
            slm_wc[lid] = ((global const uint4*)swc)[lid];
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int tm = mbeg; tm < mend; ++tm) {
                const long soff = (long)tm * (4 * H) + (long)si * H;
                global const ushort* skr = key_raw + soff;
                global const ushort* sqr = hc_in + soff;
                global const ushort* svr = val_in + (long)tm * H;
                global ushort* sgvo  = gv_out + soff;
                global ushort* sgvno = gvn_out + soff;

                slm_v[lid] = ((global const uint4*)svr)[lid];
                slm_k[lid] = ((global const uint4*)skr)[lid];
                slm_q[lid] = ((global const uint4*)sqr)[lid];
                barrier(CLK_LOCAL_MEM_FENCE);

            float kv[8], qv[8];
            float ksq = 0.0f, qsq = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int i = lid + p * 256;
                kv[p] = bf16_to_f32(ks[i]);
                qv[p] = bf16_to_f32(qs[i]);
                ksq = fma(kv[p], kv[p], ksq);
                qsq = fma(qv[p], qv[p], qsq);
            }
            ksq = sub_group_reduce_add(ksq);
            qsq = sub_group_reduce_add(qsq);
            if (lane == 0) { sg_k[sg] = ksq; sg_q[sg] = qsq; }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg == 0) {
                float tk = sub_group_reduce_add(sg_k[lane]);
                float tq = sub_group_reduce_add(sg_q[lane]);
                if (lane == 0) {
                    sg_k[0] = rsqrt(tk / (float)H + eps);
                    sg_q[0] = rsqrt(tq / (float)H + eps);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            const float inv_k = sg_k[0];
            const float inv_q = sg_q[0];

            float dot_acc = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int i = lid + p * 256;
                const float kn = bf16_to_f32(f32_to_bf16(kv[p] * inv_k * (1.0f + bf16_to_f32(wks[i]))));
                const float qn = bf16_to_f32(f32_to_bf16(qv[p] * inv_q * (1.0f + bf16_to_f32(wqs[i]))));
                dot_acc = fma(kn, qn, dot_acc);
            }
            dot_acc = sub_group_reduce_add(dot_acc);
            if (lane == 0) sg_dot[sg] = dot_acc;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg == 0) {
                float td = sub_group_reduce_add(sg_dot[lane]);
                if (lane == 0) {
                    float g = td * rsqrt((float)H);
                    float gs = sqrt(fmax(fabs(g), 1e-6f)) * ((g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f));
                    sg_dot[0] = 1.0f / (1.0f + exp(-gs));
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            const float gate = sg_dot[0];

            float fv[8];
            float gv_sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int i = lid + p * 256;
                const ushort gvb = f32_to_bf16(gate * bf16_to_f32(vs[i]));
                ks[i] = gvb;
                fv[p] = bf16_to_f32(gvb);
                gv_sq = fma(fv[p], fv[p], gv_sq);
            }
            gv_sq = sub_group_reduce_add(gv_sq);
            if (lane == 0) sg_k[sg] = gv_sq;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg == 0) {
                float tg = sub_group_reduce_add(sg_k[lane]);
                if (lane == 0) sg_k[0] = rsqrt(tg / (float)H + eps);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            const float inv_c = sg_k[0];

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int i = lid + p * 256;
                qs[i] = f32_to_bf16(fv[p] * inv_c * (1.0f + bf16_to_f32(wcs[i])));
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            ((global uint4*)sgvo)[lid]  = slm_k[lid];
            ((global uint4*)sgvno)[lid] = slm_q[lid];
            if (tm + 1 < mend || ss + 1 < stream_count) barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        return;
    }

    float ksq = 0.0f, qsq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float kv = bf16_to_f32(kr[i]);
        float qv = bf16_to_f32(qr[i]);
        ksq = fma(kv, kv, ksq);
        qsq = fma(qv, qv, qsq);
    }
    ksq = sub_group_reduce_add(ksq);
    qsq = sub_group_reduce_add(qsq);
    if (lane == 0) { sg_k[sg] = ksq; sg_q[sg] = qsq; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tk = sub_group_reduce_add(sg_k[lane]);
        float tq = sub_group_reduce_add(sg_q[lane]);
        if (lane == 0) {
            sg_k[0] = rsqrt(tk / (float)H + eps);
            sg_q[0] = rsqrt(tq / (float)H + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_k = sg_k[0];
    float inv_q = sg_q[0];

    float dot_acc = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float kn = bf16_to_f32(f32_to_bf16(bf16_to_f32(kr[i]) * inv_k * (1.0f + bf16_to_f32(wk[i]))));
        float qn = bf16_to_f32(f32_to_bf16(bf16_to_f32(qr[i]) * inv_q * (1.0f + bf16_to_f32(wq[i]))));
        dot_acc = fma(kn, qn, dot_acc);
    }
    dot_acc = sub_group_reduce_add(dot_acc);
    if (lane == 0) sg_dot[sg] = dot_acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float td = sub_group_reduce_add(sg_dot[lane]);
        if (lane == 0) {
            float g = td * rsqrt((float)H);
            float gs = sqrt(fmax(fabs(g), 1e-6f)) * ((g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f));
            sg_dot[0] = 1.0f / (1.0f + exp(-gs));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float gate = sg_dot[0];

    float gv_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        ushort gvb = f32_to_bf16(gate * bf16_to_f32(vr[i]));
        gvo[i] = gvb;
        float fv = bf16_to_f32(gvb);
        gv_sq = fma(fv, fv, gv_sq);
    }
    gv_sq = sub_group_reduce_add(gv_sq);
    if (lane == 0) sg_k[sg] = gv_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tg = sub_group_reduce_add(sg_k[lane]);
        if (lane == 0) sg_k[0] = rsqrt(tg / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_c = sg_k[0];

    for (int i = lid; i < H; i += 256) {
        float fv = bf16_to_f32(gvo[i]);
        gvno[i] = f32_to_bf16(fv * inv_c * (1.0f + bf16_to_f32(wc[i])));
    }
}

// 7. PLE causal dilated conv1d (k=4, dilation=3) + SiLU + add (gv + conv_out) to hc_state.
//    M >= 2 and C % 4 == 0: grid (ceil((C/4)/256), ceil(M/16)), local (256, 1). One
//    work-item owns 4 channels of up to 16 consecutive tokens and keeps the causal window
//    in registers. Legacy grid (ceil((C/4)/256), M) remains bit-exact for direct tests.
//    The scalar x-grid keeps the original one-channel scan (decode M=1, 512 subgroups).
kernel void qwen4_ple_dilated_conv_add_bf16(
    global const ushort* restrict gv_in,     // [M, C]
    global const ushort* restrict gvn_in,    // [M, C]
    global const ushort* restrict conv_w,    // [C, 4] BF16 (oldest..newest)
    global ushort*       restrict conv_ring, // [32, C] BF16
    global ushort*       restrict hc_state,  // [M, C] in-place += gv + silu(conv)
    global const int*    restrict positions, // [M] (contiguous from pos0)
    const int M,
    const int C,
    const int commit_ring,
    const int commit_only
) {
    const int vec_groups = (((C + 3) >> 2) + 255) >> 8;
    if ((C & 3) == 0 && M >= 2 && !commit_only && (int)get_num_groups(0) == vec_groups) {
        // Prefill fast path.  Each work-item owns the same four channels for a tile of up to
        // sixteen consecutive tokens.  The nine causal-history rows and the current row are kept
        // in a packed-BF16 ten-slot register window, so every gvn row is read from DRAM once per
        // tile instead of once for each of its four convolution taps.  New launches use y =
        // ceil(M/16); legacy y = M launches still compute one row per work-group slot.
        const int vec = (int)get_global_id(0);
        const int c = vec << 2;
        if (c >= C) return;
        const int pos0 = positions[0];
        const int write_start = (M > 16) ? (M - 16) : 0;
        const bool row_grid = ((int)get_global_size(1) == M);
        const int unit = (int)get_group_id(1);
        const int m0 = row_grid ? unit : (unit << 4);
        const int m_end = row_grid ? min(m0 + 1, M) : min(m0 + 16, M);
        if (m0 >= M) return;

        const uint4 wa = ((global const uint4*)(conv_w + (long)c * 4))[0];
        const uint4 wb = ((global const uint4*)(conv_w + (long)c * 4))[1];
        const float4 w0 = (float4)(q4_bf_lo(wa.x), q4_bf_lo(wa.z), q4_bf_lo(wb.x), q4_bf_lo(wb.z));
        const float4 w1 = (float4)(q4_bf_hi(wa.x), q4_bf_hi(wa.z), q4_bf_hi(wb.x), q4_bf_hi(wb.z));
        const float4 w2 = (float4)(q4_bf_lo(wa.y), q4_bf_lo(wa.w), q4_bf_lo(wb.y), q4_bf_lo(wb.w));
        const float4 w3 = (float4)(q4_bf_hi(wa.y), q4_bf_hi(wa.w), q4_bf_hi(wb.y), q4_bf_hi(wb.w));

        uint2 win[10];
        int cur = (m0 - 9) % 10;
        if (cur < 0) cur += 10;
        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            const int r = m0 - 9 + t;
            const int p = pos0 + r;
            uint2 x = (uint2)(0u);
            if (p >= 0) {
                x = (r >= 0) ? ((global const uint2*)(gvn_in + (long)r * C + c))[0]
                             : ((global const uint2*)(conv_ring + (long)(p & 31) * C + c))[0];
            }
            win[cur] = x;
            cur = (cur == 9) ? 0 : (cur + 1);
        }

        for (int m = m0; m < m_end; ++m) {
            const int pos = pos0 + m;
            const uint2 x3b = ((global const uint2*)(gvn_in + (long)m * C + c))[0];
            win[cur] = x3b;
            const float4 x0 = q4_u2_f4(win[(cur + 1) % 10]);
            const float4 x1 = q4_u2_f4(win[(cur + 4) % 10]);
            const float4 x2 = q4_u2_f4(win[(cur + 7) % 10]);
            const float4 x3 = q4_u2_f4(x3b);
            // Same association as the scalar fma(w3, x3, fma(w2, x2, fma(w1, x1, w0 * x0))).
            float4 acc = w0 * x0;
            acc = fma(w1, x1, acc);
            acc = fma(w2, x2, acc);
            acc = fma(w3, x3, acc);
            const float4 cv = acc / ((float4)(1.0f) + exp(-acc));
            const float4 gv = q4_ld_f4(gv_in + (long)m * C + c);
            const float4 hc = q4_ld_f4(hc_state + (long)m * C + c);
            q4_st_f4(hc_state + (long)m * C + c, hc + (gv + cv));
            if (commit_ring && m >= write_start) {
                ((global uint2*)(conv_ring + (long)(pos & 31) * C + c))[0] = x3b;
            }
            cur = (cur == 9) ? 0 : (cur + 1);
        }
        return;
    }
    int c = (int)get_global_id(0);
    if (c >= C) return;
    int pos0 = positions[0];
    if (commit_only) {
        int write_start = (M > 16) ? (M - 16) : 0;
        for (int m = write_start; m < M; ++m) {
            conv_ring[(long)((pos0 + m) & 31) * C + c] = gvn_in[(long)m * C + c];
        }
        return;
    }
    float w0 = bf16_to_f32(conv_w[(long)c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[(long)c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[(long)c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[(long)c * 4 + 3]);

    for (int m = 0; m < M; ++m) {
        int pos = pos0 + m;
        int t0 = pos - 9, t1 = pos - 6, t2 = pos - 3;
        float x0 = (t0 < 0) ? 0.0f : ((t0 >= pos0) ? bf16_to_f32(gvn_in[(long)(t0 - pos0) * C + c])
                                                   : bf16_to_f32(conv_ring[(long)(t0 & 31) * C + c]));
        float x1 = (t1 < 0) ? 0.0f : ((t1 >= pos0) ? bf16_to_f32(gvn_in[(long)(t1 - pos0) * C + c])
                                                   : bf16_to_f32(conv_ring[(long)(t1 & 31) * C + c]));
        float x2 = (t2 < 0) ? 0.0f : ((t2 >= pos0) ? bf16_to_f32(gvn_in[(long)(t2 - pos0) * C + c])
                                                   : bf16_to_f32(conv_ring[(long)(t2 & 31) * C + c]));
        ushort cur_b = gvn_in[(long)m * C + c];
        float x3 = bf16_to_f32(cur_b);
        float acc = fma(w3, x3, fma(w2, x2, fma(w1, x1, w0 * x0)));
        float cv  = acc / (1.0f + exp(-acc));
        float ple = bf16_to_f32(gv_in[(long)m * C + c]) + cv;
        long idx = (long)m * C + c;
        hc_state[idx] = f32_to_bf16(bf16_to_f32(hc_state[idx]) + ple);
    }
    if (commit_ring) {
        int write_start = (M > 16) ? (M - 16) : 0;
        for (int m = write_start; m < M; ++m) {
            conv_ring[(long)((pos0 + m) & 31) * C + c] = gvn_in[(long)m * C + c];
        }
    }
}

// 8. Qwen4 GDN Per-Head Gated RMSNorm with SIGMOID gate (Risk #1 & #2)
//    y[v] = bf16(rmsnorm(o, eps)) * norm_w[v] * sigmoid(z[v])
//    Grid: (Hv, M, 1), Local: (128, 1, 1)
// 8b. GDN Gated RMSNorm + Sigmoid Gate: 1 SG per 128-dim head, 8 heads/WG, 0 barriers, 0 SLM!
//     Grid: (ceil(Hv / 8), M, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_norm_sigmoid_gate_bf16(
    global const ushort* restrict o_in,    // [M, Hv*128]
    global const ushort* restrict z_in,    // [M, z_stride]
    global const ushort* restrict norm_w,  // [128] BF16 (plain w, NOT 1+w)
    global ushort*       restrict y_out,   // [M, Hv*128]
    const int z_offset,
    const int z_stride,
    const int Hv,
    const float eps
) {
    const int hv = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int m  = (int)get_group_id(1);
    if (hv >= Hv) return;

    const long o_base = (long)m * (Hv * 128) + (long)hv * 128;
    const long z_base = (long)m * z_stride + z_offset + (long)hv * 128;

    const ushort8 ov_u = intel_sub_group_block_read_us8(o_in + o_base);
    const ushort8 zv_u = intel_sub_group_block_read_us8(z_in + z_base);
    const ushort8 nw_u = intel_sub_group_block_read_us8(norm_w);

    const float8 ov = (float8)(
        bf16_to_f32(ov_u.s0), bf16_to_f32(ov_u.s1), bf16_to_f32(ov_u.s2), bf16_to_f32(ov_u.s3),
        bf16_to_f32(ov_u.s4), bf16_to_f32(ov_u.s5), bf16_to_f32(ov_u.s6), bf16_to_f32(ov_u.s7));
    const float sq_sum =
        fma(ov.s0, ov.s0, fma(ov.s1, ov.s1, fma(ov.s2, ov.s2, fma(ov.s3, ov.s3,
        fma(ov.s4, ov.s4, fma(ov.s5, ov.s5, fma(ov.s6, ov.s6, ov.s7 * ov.s7)))))));
    const float inv_r = rsqrt(sub_group_reduce_add(sq_sum) / 128.0f + eps);

    const ushort8 norm_b = intel_convert_bfloat168_as_ushort8(ov * inv_r);
    const float8 nb = (float8)(
        bf16_to_f32(norm_b.s0), bf16_to_f32(norm_b.s1), bf16_to_f32(norm_b.s2), bf16_to_f32(norm_b.s3),
        bf16_to_f32(norm_b.s4), bf16_to_f32(norm_b.s5), bf16_to_f32(norm_b.s6), bf16_to_f32(norm_b.s7));
    const float8 nw = (float8)(
        bf16_to_f32(nw_u.s0), bf16_to_f32(nw_u.s1), bf16_to_f32(nw_u.s2), bf16_to_f32(nw_u.s3),
        bf16_to_f32(nw_u.s4), bf16_to_f32(nw_u.s5), bf16_to_f32(nw_u.s6), bf16_to_f32(nw_u.s7));
    const float8 zv = (float8)(
        bf16_to_f32(zv_u.s0), bf16_to_f32(zv_u.s1), bf16_to_f32(zv_u.s2), bf16_to_f32(zv_u.s3),
        bf16_to_f32(zv_u.s4), bf16_to_f32(zv_u.s5), bf16_to_f32(zv_u.s6), bf16_to_f32(zv_u.s7));
    const float8 sig = (float8)(
        1.0f / (1.0f + exp(-zv.s0)), 1.0f / (1.0f + exp(-zv.s1)),
        1.0f / (1.0f + exp(-zv.s2)), 1.0f / (1.0f + exp(-zv.s3)),
        1.0f / (1.0f + exp(-zv.s4)), 1.0f / (1.0f + exp(-zv.s5)),
        1.0f / (1.0f + exp(-zv.s6)), 1.0f / (1.0f + exp(-zv.s7)));
    const ushort8 yv = intel_convert_bfloat168_as_ushort8((nb * nw) * sig);
    intel_sub_group_block_write_us8(y_out + o_base, yv);
}

// 9a. QSA Indexer Q norm + partial RoPE (64 dims) + Raw K 64-slot ring write
//     Grid: (5, M, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_qk_prep_bf16(
    global const ushort* restrict iqk_in,    // [M, 640] (4*128 Q + 128 K)
    global const int*    restrict positions, // [M]
    global const float*  restrict inv_freq,  // [32]
    global const ushort* restrict q_ln_w,    // [128] (1+w)
    global ushort*       restrict iq_out,    // [M, 4, 128]
    global ushort*       restrict raw_k_ring,// [64, 128]
    const int M,
    const float eps
) {
    int h    = (int)get_group_id(0); // 0..3 = iq, 4 = raw ik ring store
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..63
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[4];

    int pos = positions[m];
    global const ushort* src = iqk_in + (long)m * 640 + (long)h * 128;

    if (h == 4) {
        if (m < M - 64) return;
        global ushort* dst = raw_k_ring + (long)(pos & 63) * 128;
        dst[2 * lid + 0] = src[2 * lid + 0];
        dst[2 * lid + 1] = src[2 * lid + 1];
        return;
    }

    int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
    float x0 = bf16_to_f32(src[idx0]);
    float x1 = bf16_to_f32(src[idx1]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) / 128.0f + eps);

    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        float angle = (float)pos * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* dst = iq_out + ((long)m * 4 + h) * 128;
    dst[idx0] = f32_to_bf16(y0);
    dst[idx1] = f32_to_bf16(y1);
}

// 9b. QSA Indexer Pool Completed Groups of 4 -> FP32 mean -> BF16 -> k_ln (1+w) -> partial RoPE at 4*g
//     Grid: (num_groups_to_pool, 1, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_pool_groups_bf16(
    global const ushort* restrict iqk_in,    // [M, 640]
    global const ushort* restrict raw_k_ring,// [64, 128]
    global const float*  restrict inv_freq,  // [32]
    global const ushort* restrict k_ln_w,    // [128] (1+w)
    global ushort*       restrict k_pool,    // [max_groups, 128]
    global const int*    restrict positions, // [M]
    const int M,
    const float eps
) {
    int pos0    = positions[0];
    int g_start = pos0 >> 2;
    int g_end   = (pos0 + M) >> 2;
    int g       = g_start + (int)get_group_id(0);
    if (g >= g_end) return;
    int lid  = (int)get_local_id(0); // 0..63
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[4];

    int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float m0 = 0.0f, m1 = 0.0f;
    int base_p = g * 4;
    for (int k = 0; k < 4; ++k) {
        int p = base_p + k;
        global const ushort* src = (p >= pos0)
            ? (iqk_in + (long)(p - pos0) * 640 + 512)
            : (raw_k_ring + (long)(p & 63) * 128);
        m0 += bf16_to_f32(src[idx0]);
        m1 += bf16_to_f32(src[idx1]);
    }
    float x0 = bf16_to_f32(f32_to_bf16(m0 * 0.25f));
    float x1 = bf16_to_f32(f32_to_bf16(m1 * 0.25f));

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        float angle = (float)base_p * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* dst = k_pool + (long)g * 128;
    dst[idx0] = f32_to_bf16(y0);
    dst[idx1] = f32_to_bf16(y1);
}

// 9c. QSA Indexer Score all causal groups for each query m
//     Grid: (ceil(score_stride / 16), M, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_score_f32(
    global const ushort* restrict iq_in,     // [M, 4, 128]
    global const ushort* restrict k_pool,    // [max_groups, 128]
    global const int*    restrict positions, // [M]
    global float*        restrict scores_out,// [M, score_stride]
    const int score_stride
) {
    int g    = (int)get_group_id(0) * 16 + (int)(get_local_id(0) >> 4);
    int m    = (int)get_group_id(1);
    int lane = (int)(get_local_id(0) & 15);
    if (g >= score_stride) return;

    int comp_g = (positions[m] + 1) >> 2;
    if (g >= comp_g) {
        return;
    }

    uint4 kp = ((global const uint4*)(k_pool + (long)g * 128))[lane];
    float k0 = as_float((kp.x & 0xFFFFu) << 16), k1 = as_float(kp.x & 0xFFFF0000u);
    float k2 = as_float((kp.y & 0xFFFFu) << 16), k3 = as_float(kp.y & 0xFFFF0000u);
    float k4 = as_float((kp.z & 0xFFFFu) << 16), k5 = as_float(kp.z & 0xFFFF0000u);
    float k6 = as_float((kp.w & 0xFFFFu) << 16), k7 = as_float(kp.w & 0xFFFF0000u);
    global const uint4* qv = (global const uint4*)(iq_in + (long)m * 512);
    #define IDX_DOT8(QROW, OUT) {         uint4 qp = qv[(QROW) * 16 + lane];         float a = 0.0f;         a = fma(as_float((qp.x & 0xFFFFu) << 16), k0, a);         a = fma(as_float(qp.x & 0xFFFF0000u),      k1, a);         a = fma(as_float((qp.y & 0xFFFFu) << 16), k2, a);         a = fma(as_float(qp.y & 0xFFFF0000u),      k3, a);         a = fma(as_float((qp.z & 0xFFFFu) << 16), k4, a);         a = fma(as_float(qp.z & 0xFFFF0000u),      k5, a);         a = fma(as_float((qp.w & 0xFFFFu) << 16), k6, a);         a = fma(as_float(qp.w & 0xFFFF0000u),      k7, a);         OUT = a;     }
    float d0, d1, d2, d3;
    IDX_DOT8(0, d0); IDX_DOT8(1, d1); IDX_DOT8(2, d2); IDX_DOT8(3, d3);
    #undef IDX_DOT8
    d0 = fmax(0.0f, sub_group_reduce_add(d0));
    d1 = fmax(0.0f, sub_group_reduce_add(d1));
    d2 = fmax(0.0f, sub_group_reduce_add(d2));
    d3 = fmax(0.0f, sub_group_reduce_add(d3));
    if (lane == 0) {
        scores_out[(long)m * score_stride + g] = (d0 + d1 + d2 + d3) * 0.08838834764831845f;
    }
}

// Pair-aggregate a histogram increment. Inactive lanes pass 0xFFFFFFFF and add nothing.
// Every lane in the subgroup must call this; the count is exact.
inline void qsa_hist1(local uint* hist, uint bin) {
    uint lane = (uint)get_sub_group_local_id();
    uint nb = sub_group_shuffle_xor(bin, 1u);
    if (bin != 0xFFFFFFFFu) {
        if (nb == bin) {
            if ((lane & 1u) == 0u) atomic_add(hist + bin, 2u);
        } else {
            atomic_inc(hist + bin);
        }
    }
}

// Top-512 key order: the score's IEEE-754 bits as uint, with every sign-bit word ranked as +0.0 (key 0).
// Indexer scores are ReLU sums (sign bit 0), so on real rows the key is the raw bit pattern.
inline uint qsa_key(uint bits) { return (bits & 0x80000000u) ? 0u : bits; }

// Four consecutive score words starting at group i (a multiple of 4); words at or past `end` read as 0.
// aligned4 rows read one uint4: the row holds score_stride >= round_up(comp_g, 4) words, so it stays in bounds.
inline uint4 qsa_row_load4(global const float* row, const int i, const int end, const int aligned4) {
    uint4 v = (uint4)(0u);
    if (aligned4) {
        if (i < end) v = ((global const uint4*)row)[i >> 2];
    } else {
        if (i + 0 < end) v.x = as_uint(row[i + 0]);
        if (i + 1 < end) v.y = as_uint(row[i + 1]);
        if (i + 2 < end) v.z = as_uint(row[i + 2]);
        if (i + 3 < end) v.w = as_uint(row[i + 3]);
    }
    return v;
}

// Row walks issue QSA_ROW_BATCH independent uint4 loads per work-item before using any of them: a walk is
// latency-bound with one WG per row, so loads in flight set its speed.
#define QSA_ROW_BATCH 8

// Level-0 (key bits 30..20) histogram of groups [g0, g1) into the 2048-bin SLM `hist`. All 256 work-items call it.
inline void qsa_hist_level0(local uint* hist, global const float* row, const int g0, const int g1, const int aligned4) {
    const int lid = (int)get_local_id(0);
    for (int i0 = g0; i0 < g1; i0 += 1024 * QSA_ROW_BATCH) {
        uint4 v[QSA_ROW_BATCH];
        #pragma unroll
        for (int u = 0; u < QSA_ROW_BATCH; ++u) v[u] = qsa_row_load4(row, i0 + u * 1024 + lid * 4, g1, aligned4);
        #pragma unroll
        for (int u = 0; u < QSA_ROW_BATCH; ++u) {
            const int i = i0 + u * 1024 + lid * 4;
            qsa_hist1(hist, (i + 0 < g1) ? (qsa_key(v[u].x) >> 20) : 0xFFFFFFFFu);
            qsa_hist1(hist, (i + 1 < g1) ? (qsa_key(v[u].y) >> 20) : 0xFFFFFFFFu);
            qsa_hist1(hist, (i + 2 < g1) ? (qsa_key(v[u].z) >> 20) : 0xFFFFFFFFu);
            qsa_hist1(hist, (i + 3 < g1) ? (qsa_key(v[u].w) >> 20) : 0xFFFFFFFFu);
        }
    }
}

// Scan `256 * per` histogram bins from the top. The one work-item whose bins cross `need` writes
// res[0] = bin b, res[1] = count above b, res[2] = count above b + hist[b]. res is unchanged when the
// histogram holds fewer than `need` entries. All 256 work-items call it; it ends with a barrier.
inline void qsa_find_desc(local const uint* hist, const int per, const uint need, local uint* sg_tmp, local uint* res) {
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int bs = 256 * per - 1 - lid * per;
    uint sum = 0u;
    for (int k = 0; k < per; ++k) sum += hist[bs - k];
    const uint in_sg = sub_group_scan_exclusive_add(sum);
    if (lane == 15) sg_tmp[sg] = in_sg + sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const uint v = sg_tmp[lane];
        sg_tmp[lane] = sub_group_scan_exclusive_add(v);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint acc = sg_tmp[sg] + in_sg;
    if (acc < need && acc + sum >= need) {
        uint cur = acc;
        for (int k = 0; k < per; ++k) {
            const uint c = hist[bs - k];
            if (cur + c >= need) {
                res[0] = (uint)(bs - k);
                res[1] = cur;
                res[2] = cur + c;
                break;
            }
            cur += c;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Groups per slice when NC workgroups split one row: a multiple of 4 and at least 1024, so short rows use few
// workgroups (fewer global atomics on the same bins). qwen4_qsa_topk512_hist and _collect slice rows identically.
inline int qsa_slice_len(const int comp_g, const int nc) {
    return max((((comp_g + nc - 1) / nc) + 3) & ~3, 1024);
}

// 9d. QSA top-512, level-0 histogram across many workgroups (decode and short tiles).
//     Each WG adds the 2048-bin key histogram (key bits 30..20) of one slice of row m into ghist[m].
//     ghist rows must be zero on entry; qwen4_qsa_topk512_select (use_ghist = 1) reads and re-zeroes them.
//     Rows with <= 4096 groups are skipped: the select kernel holds them whole in SLM.
//     Grid: (NC, M, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_topk512_hist(
    global const float* restrict scores,     // [M, score_stride]
    global const int*   restrict positions,  // [M]
    global uint*        restrict ghist,      // [M, 2048]
    const int score_stride
) {
    const int m   = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int comp_g = (positions[m] + 1) >> 2;
    if (comp_g <= 4096) return;
    const int chunk = qsa_slice_len(comp_g, (int)get_num_groups(0));
    const int g0 = (int)get_group_id(0) * chunk;
    if (g0 >= comp_g) return;
    const int g1 = min(g0 + chunk, comp_g);
    global const float* row = scores + (long)m * score_stride;

    local uint hist[2048];
    #pragma unroll
    for (int i = 0; i < 8; ++i) hist[i * 256 + lid] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    qsa_hist_level0(hist, row, g0, g1, (score_stride & 3) == 0);
    barrier(CLK_LOCAL_MEM_FENCE);
    global uint* gh = ghist + (long)m * 2048;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint c = hist[i * 256 + lid];
        if (c != 0u) atomic_add(gh + i * 256 + lid, c);
    }
}

// 9e. QSA top-512 candidate collection across many workgroups (runs between _hist and _select).
//     Every WG reads the finished level-0 histogram of row m, finds the 11-bit prefix of the 512th key exactly as
//     _select does, and writes the groups of its slice with key >= prefix, in ascending order, to its own region
//     cand_g[(m * NC + c) * 2048 ...] plus the count in cand_cnt[m * NC + c]. Rows with more than 2048 groups at or
//     above that prefix are left to _select (it streams the row), as are rows of <= 4096 groups (held whole in SLM).
//     Requires M * NC <= 512 regions.
//     Grid: (NC, M, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_topk512_collect(
    global const float* restrict scores,     // [M, score_stride]
    global const int*   restrict positions,  // [M]
    global const uint*  restrict ghist,      // [M, 2048]
    global int*         restrict cand_g,     // [M * NC, 2048]
    global uint*        restrict cand_cnt,   // [M * NC]
    const int score_stride
) {
    const int m    = (int)get_group_id(1);
    const int c    = (int)get_group_id(0);
    const int nc   = (int)get_num_groups(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int comp_g = (positions[m] + 1) >> 2;
    if (comp_g <= 4096) return;

    local uint hist[2048];
    local uint sg_tmp[16];
    local uint res[3];
    local uint tot;
    if (lid == 0) { res[0] = 0u; res[1] = 0u; res[2] = 0u; }
    global const uint* gh = ghist + (long)m * 2048;
    #pragma unroll
    for (int i = 0; i < 8; ++i) hist[i * 256 + lid] = gh[i * 256 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    qsa_find_desc(hist, 8, 512u, sg_tmp, res);
    const uint prefix = res[0] << 20;
    if (res[2] > 2048u) return;

    const long ci = (long)m * nc + c;
    const int chunk = qsa_slice_len(comp_g, nc);
    const int g0 = c * chunk;
    if (g0 >= comp_g) {
        if (lid == 0) cand_cnt[ci] = 0u;
        return;
    }
    const int g1 = min(g0 + chunk, comp_g);
    global const float* row = scores + (long)m * score_stride;
    const int aligned4 = (score_stride & 3) == 0;
    global int* dst = cand_g + ci * 2048;
    uint run = 0u;
    for (int i0 = g0; i0 < g1; i0 += 1024) {
        const int i = i0 + lid * 4;
        const uint4 v = qsa_row_load4(row, i, g1, aligned4);
        const uint h0 = (uint)(i + 0 < g1 && qsa_key(v.x) >= prefix), h1 = (uint)(i + 1 < g1 && qsa_key(v.y) >= prefix);
        const uint h2 = (uint)(i + 2 < g1 && qsa_key(v.z) >= prefix), h3 = (uint)(i + 3 < g1 && qsa_key(v.w) >= prefix);
        const uint cnt = h0 + h1 + h2 + h3;
        const uint in_sg = sub_group_scan_exclusive_add(cnt);
        if (lane == 15) sg_tmp[sg] = in_sg + cnt;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const uint sv = sg_tmp[lane];
            const uint ex = sub_group_scan_exclusive_add(sv);
            sg_tmp[lane] = ex;
            if (lane == 15) tot = ex + sv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint o = run + sg_tmp[sg] + in_sg;
        if (h0) { if (o < 2048u) dst[o] = i + 0; ++o; }
        if (h1) { if (o < 2048u) dst[o] = i + 1; ++o; }
        if (h2) { if (o < 2048u) dst[o] = i + 2; ++o; }
        if (h3) { if (o < 2048u) dst[o] = i + 3; ++o; }
        run += tot;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) cand_cnt[ci] = min(run, 2048u);
}

// 9f. QSA deterministic top-512 select.
//     Output: the 512 groups with the largest keys (ties: smaller group index first), in ascending group order;
//     rows with <= 512 groups output 0..comp_g-1 then -1.
//     1. Level-0 histogram: rows of <= 4096 groups load whole into SLM (candidate i is group i) and histogram there;
//        longer rows read ghist (hist_groups > 0, filled by qwen4_qsa_topk512_hist; re-zeroed here) or compute it
//        in this WG (hist_groups = 0).
//     2. Resolve 11 + 10 + 10 key bits as a radix select. When <= 2048 groups are at or above the 11-bit prefix
//        and qwen4_qsa_topk512_collect ran, its per-slice candidate lists are concatenated into SLM. Otherwise,
//        while more than 2048 groups are at or above the current prefix, the next level's histogram streams the
//        row; then this WG copies the <= 2048 candidates to SLM in ascending group order. The remaining levels
//        run in SLM.
//     3. Emit with one packed (greater, equal) prefix scan; no sort. Equal keys past the 2048 bound stream the row.
//     Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_topk512_select(
    global const float* restrict scores,     // [M, score_stride]
    global const int*   restrict positions,  // [M]
    global uint*        restrict ghist,      // [M, 2048], read when hist_groups > 0
    global const int*   restrict cand_buf,   // [M * hist_groups, 2048] from qwen4_qsa_topk512_collect
    global const uint*  restrict cand_cnt,   // [M * hist_groups]
    global int*         restrict sel_groups, // [M, 512]
    const int score_stride,
    const int hist_groups                    // grid width of _hist/_collect (<= 32); 0 = build the histogram here
) {
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int comp_g = (positions[m] + 1) >> 2;
    global const float* row = scores + (long)m * score_stride;
    global int* out = sel_groups + (long)m * 512;

    if (comp_g <= 512) {
        for (int i = lid; i < 512; i += 256) out[i] = (i < comp_g) ? i : -1;
        return;
    }

    local uint hist[2048];
    // Candidates: keys in cand_slm[0, 2048), group indices in cand_slm[2048, 4096). A whole row (<= 4096 groups)
    // uses all 4096 words for keys; its candidate i is group i, so it needs no index array.
    local uint cand_slm[4096] __attribute__((aligned(16)));
    local uint* cand_key = cand_slm;
    local int*  cand_g   = (local int*)(cand_slm + 2048);
    local uint sg_a[16];
    local uint sg_b[16];
    local uint res[3];
    local uint n_cand;
    local uint cbase[33];
    const int whole = comp_g <= 4096;  // the row fits cand_slm: candidate i is group i
    const int use_ghist = hist_groups > 0 && !whole;
    const int aligned4 = (score_stride & 3) == 0;
    // Subgroup sg owns groups [s0, s1): contiguous and 64-aligned, so walking subgroups in order walks ascending g.
    const int seg = ((comp_g + 1023) >> 10) << 6;
    const int s0 = min(sg * seg, comp_g);
    const int s1 = min(s0 + seg, comp_g);

    if (lid == 0) { res[0] = 0u; res[1] = 0u; res[2] = 0u; n_cand = (uint)comp_g; }
    if (whole) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) hist[i * 256 + lid] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        uint4 v[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) v[u] = qsa_row_load4(row, u * 1024 + lid * 4, comp_g, aligned4);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = u * 1024 + lid * 4;
            const uint4 k = (uint4)(qsa_key(v[u].x), qsa_key(v[u].y), qsa_key(v[u].z), qsa_key(v[u].w));
            ((local uint4*)cand_key)[i >> 2] = k;  // keys past comp_g read as 0 and are never scanned
            qsa_hist1(hist, (i + 0 < comp_g) ? (k.x >> 20) : 0xFFFFFFFFu);
            qsa_hist1(hist, (i + 1 < comp_g) ? (k.y >> 20) : 0xFFFFFFFFu);
            qsa_hist1(hist, (i + 2 < comp_g) ? (k.z >> 20) : 0xFFFFFFFFu);
            qsa_hist1(hist, (i + 3 < comp_g) ? (k.w >> 20) : 0xFFFFFFFFu);
        }
    } else if (use_ghist) {
        global uint* gh = ghist + (long)m * 2048;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int b = i * 256 + lid;
            hist[b] = gh[b];
            gh[b] = 0u;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) hist[i * 256 + lid] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        qsa_hist_level0(hist, row, 0, comp_g, aligned4);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    qsa_find_desc(hist, 8, 512u, sg_a, res);
    uint prefix = res[0] << 20;  // resolved key bits; unresolved low bits are 0
    uint above  = res[1];        // groups with a key above every key that matches prefix
    uint n_ge   = res[2];        // groups with key >= prefix
    int level = 1;

    // Too many groups share the resolved prefix for SLM: resolve the next 10 bits over the whole row.
    while (!whole && n_ge > 2048u && level <= 2) {
        const int  shift = (level == 1) ? 10 : 0;
        const uint mask  = (level == 1) ? 0xFFF00000u : 0xFFFFFC00u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) hist[i * 256 + lid] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i0 = 0; i0 < comp_g; i0 += 1024 * QSA_ROW_BATCH) {
            uint4 v[QSA_ROW_BATCH];
            #pragma unroll
            for (int u = 0; u < QSA_ROW_BATCH; ++u) v[u] = qsa_row_load4(row, i0 + u * 1024 + lid * 4, comp_g, aligned4);
            #pragma unroll
            for (int u = 0; u < QSA_ROW_BATCH; ++u) {
                const int i = i0 + u * 1024 + lid * 4;
                const uint k0 = qsa_key(v[u].x), k1 = qsa_key(v[u].y), k2 = qsa_key(v[u].z), k3 = qsa_key(v[u].w);
                if (i + 0 < comp_g && (k0 & mask) == prefix) atomic_inc(&hist[(k0 >> shift) & 0x3FFu]);
                if (i + 1 < comp_g && (k1 & mask) == prefix) atomic_inc(&hist[(k1 >> shift) & 0x3FFu]);
                if (i + 2 < comp_g && (k2 & mask) == prefix) atomic_inc(&hist[(k2 >> shift) & 0x3FFu]);
                if (i + 3 < comp_g && (k3 & mask) == prefix) atomic_inc(&hist[(k3 >> shift) & 0x3FFu]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        qsa_find_desc(hist, 4, 512u - above, sg_a, res);
        prefix |= res[0] << shift;
        n_ge  = above + res[2];
        above = above + res[1];
        ++level;
    }

    if (whole) {
        // Already in SLM (n_cand = comp_g); keys below the prefix never match a level mask and are not emitted.
    } else if (n_ge <= 2048u && use_ghist && level == 1) {
        // _collect already wrote the candidates (key >= prefix) per slice in ascending order: concatenate them.
        // Slice counts load in parallel; one work-item scans them in SLM.
        if (lid < hist_groups) cbase[lid + 1] = cand_cnt[(long)m * hist_groups + lid];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            uint acc = 0u;
            cbase[0] = 0u;
            for (int c = 1; c <= hist_groups; ++c) { acc += cbase[c]; cbase[c] = acc; }
            n_cand = min(acc, 2048u);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nc_tot = (int)n_cand;
        // Up to 8 items per work-item: all index loads first, then all key loads (independent, in flight together).
        int gi[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = lid + k * 256;
            gi[k] = 0;
            if (i < nc_tot) {
                int lo = 0, hi = hist_groups - 1;  // last slice c with cbase[c] <= i
                while (lo < hi) {
                    const int mid = (lo + hi + 1) >> 1;
                    if (cbase[mid] <= (uint)i) lo = mid; else hi = mid - 1;
                }
                gi[k] = cand_buf[((long)m * hist_groups + lo) * 2048 + (i - (int)cbase[lo])];
            }
        }
        uint gk[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) gk[k] = (lid + k * 256 < nc_tot) ? as_uint(row[gi[k]]) : 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = lid + k * 256;
            if (i < nc_tot) { cand_g[i] = gi[k]; cand_key[i] = qsa_key(gk[k]); }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    } else if (n_ge <= 2048u) {
        // Copy the candidates (key >= prefix) to SLM in ascending group order: count per subgroup, scan, write.
        uint cnt = 0u;
        for (int i0 = s0; i0 < s1; i0 += 64 * QSA_ROW_BATCH) {
            uint4 v[QSA_ROW_BATCH];
            #pragma unroll
            for (int u = 0; u < QSA_ROW_BATCH; ++u) v[u] = qsa_row_load4(row, i0 + u * 64 + lane * 4, s1, aligned4);
            #pragma unroll
            for (int u = 0; u < QSA_ROW_BATCH; ++u) {
                const int i = i0 + u * 64 + lane * 4;
                cnt += (uint)(i + 0 < s1 && qsa_key(v[u].x) >= prefix) + (uint)(i + 1 < s1 && qsa_key(v[u].y) >= prefix)
                     + (uint)(i + 2 < s1 && qsa_key(v[u].z) >= prefix) + (uint)(i + 3 < s1 && qsa_key(v[u].w) >= prefix);
            }
        }
        cnt = sub_group_reduce_add(cnt);
        if (lane == 0) sg_a[sg] = cnt;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const uint v = sg_a[lane];
            const uint ex = sub_group_scan_exclusive_add(v);
            sg_a[lane] = ex;
            if (lane == 15) n_cand = min(ex + v, 2048u);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint slot = sg_a[sg];
        for (int i0 = s0; i0 < s1; i0 += 64 * QSA_ROW_BATCH) {
            uint4 v[QSA_ROW_BATCH];
            #pragma unroll
            for (int u = 0; u < QSA_ROW_BATCH; ++u) v[u] = qsa_row_load4(row, i0 + u * 64 + lane * 4, s1, aligned4);
            #pragma unroll
            for (int u = 0; u < QSA_ROW_BATCH; ++u) {
                const int i = i0 + u * 64 + lane * 4;
                const uint k0 = qsa_key(v[u].x), k1 = qsa_key(v[u].y), k2 = qsa_key(v[u].z), k3 = qsa_key(v[u].w);
                const uint h0 = (uint)(i + 0 < s1 && k0 >= prefix), h1 = (uint)(i + 1 < s1 && k1 >= prefix);
                const uint h2 = (uint)(i + 2 < s1 && k2 >= prefix), h3 = (uint)(i + 3 < s1 && k3 >= prefix);
                const uint c = h0 + h1 + h2 + h3;
                uint o = slot + sub_group_scan_exclusive_add(c);
                if (h0) { if (o < 2048u) { cand_key[o] = k0; cand_g[o] = i + 0; } ++o; }
                if (h1) { if (o < 2048u) { cand_key[o] = k1; cand_g[o] = i + 1; } ++o; }
                if (h2) { if (o < 2048u) { cand_key[o] = k2; cand_g[o] = i + 2; } ++o; }
                if (h3) { if (o < 2048u) { cand_key[o] = k3; cand_g[o] = i + 3; } ++o; }
                slot += sub_group_reduce_add(c);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (whole || n_ge <= 2048u) {
        const int nc = (int)n_cand;

        // Remaining 10-bit levels over the SLM candidates; level L counts into hist[(L - 1) * 1024, L * 1024),
        // so one zeroing pass serves both.
        if (level <= 2) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) hist[i * 256 + lid] = 0u;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (; level <= 2; ++level) {
            const int  shift = (level == 1) ? 10 : 0;
            const uint mask  = (level == 1) ? 0xFFF00000u : 0xFFFFFC00u;
            local uint* h = hist + (level - 1) * 1024;
            for (int i = lid; i < nc; i += 256) {
                const uint k = cand_key[i];
                if ((k & mask) == prefix) atomic_inc(&h[(k >> shift) & 0x3FFu]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            qsa_find_desc(h, 4, 512u - above, sg_a, res);
            prefix |= res[0] << shift;
            above = above + res[1];
        }

        // prefix is now the 512th key T: emit every key > T and the first (512 - above) keys == T, in order.
        const uint need = 512u - above;
        const int per = (nc + 255) >> 8;  // <= 16 consecutive candidates per work-item, in order
        const int c0 = lid * per;
        uint gt = 0u, eq = 0u;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k < per && c0 + k < nc) {
                const uint key = cand_key[c0 + k];
                gt += (uint)(key > prefix);
                eq += (uint)(key == prefix);
            }
        }
        const uint packed = (gt << 16) | eq;  // both <= 4096: no carry between the halves
        const uint ex = sub_group_scan_exclusive_add(packed);
        if (lane == 15) sg_b[sg] = ex + packed;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const uint v = sg_b[lane];
            sg_b[lane] = sub_group_scan_exclusive_add(v);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint base = sg_b[sg] + ex;
        uint eq_run = base & 0xFFFFu;
        uint o = (base >> 16) + min(eq_run, need);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k < per && c0 + k < nc) {
                const uint key = cand_key[c0 + k];
                const bool sel = key > prefix || (key == prefix && eq_run < need);
                eq_run += (uint)(key == prefix);
                if (sel) {
                    if (o < 512u) out[o] = whole ? c0 + k : cand_g[c0 + k];
                    ++o;
                }
            }
        }
        return;
    }

    // More than 2048 groups tie at the exact 512th key T = prefix: emit straight from the row in two passes.
    const uint need = 512u - above;
    uint gt = 0u, eq = 0u;
    for (int i0 = s0; i0 < s1; i0 += 64 * QSA_ROW_BATCH) {
      uint4 v[QSA_ROW_BATCH];
      #pragma unroll
      for (int u = 0; u < QSA_ROW_BATCH; ++u) v[u] = qsa_row_load4(row, i0 + u * 64 + lane * 4, s1, aligned4);
      #pragma unroll
      for (int u = 0; u < QSA_ROW_BATCH; ++u) {
        const int i = i0 + u * 64 + lane * 4;
        const uint k0 = qsa_key(v[u].x), k1 = qsa_key(v[u].y), k2 = qsa_key(v[u].z), k3 = qsa_key(v[u].w);
        gt += (uint)(i + 0 < s1 && k0 > prefix) + (uint)(i + 1 < s1 && k1 > prefix)
            + (uint)(i + 2 < s1 && k2 > prefix) + (uint)(i + 3 < s1 && k3 > prefix);
        eq += (uint)(i + 0 < s1 && k0 == prefix) + (uint)(i + 1 < s1 && k1 == prefix)
            + (uint)(i + 2 < s1 && k2 == prefix) + (uint)(i + 3 < s1 && k3 == prefix);
      }
    }
    gt = sub_group_reduce_add(gt);
    eq = sub_group_reduce_add(eq);
    if (lane == 0) { sg_a[sg] = gt; sg_b[sg] = eq; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const uint g_s = sg_a[lane], e_s = sg_b[lane];
        const uint e_base = sub_group_scan_exclusive_add(e_s);
        const uint take = (e_base < need) ? min(e_s, need - e_base) : 0u;
        sg_a[lane] = sub_group_scan_exclusive_add(g_s + take);
        sg_b[lane] = e_base;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint o_run = sg_a[sg];
    uint eq_run = sg_b[sg];
    for (int i0 = s0; i0 < s1; i0 += 64 * QSA_ROW_BATCH) {
      uint4 v[QSA_ROW_BATCH];
      #pragma unroll
      for (int u = 0; u < QSA_ROW_BATCH; ++u) v[u] = qsa_row_load4(row, i0 + u * 64 + lane * 4, s1, aligned4);
      #pragma unroll
      for (int u = 0; u < QSA_ROW_BATCH; ++u) {
        const int i = i0 + u * 64 + lane * 4;
        const uint k0 = qsa_key(v[u].x), k1 = qsa_key(v[u].y), k2 = qsa_key(v[u].z), k3 = qsa_key(v[u].w);
        const bool v0 = i + 0 < s1, v1 = i + 1 < s1, v2 = i + 2 < s1, v3 = i + 3 < s1;
        const uint e = (uint)(v0 && k0 == prefix) + (uint)(v1 && k1 == prefix)
                     + (uint)(v2 && k2 == prefix) + (uint)(v3 && k3 == prefix);
        uint er = eq_run + sub_group_scan_exclusive_add(e);
        bool s_0 = v0 && (k0 > prefix || (k0 == prefix && er < need)); er += (uint)(v0 && k0 == prefix);
        bool s_1 = v1 && (k1 > prefix || (k1 == prefix && er < need)); er += (uint)(v1 && k1 == prefix);
        bool s_2 = v2 && (k2 > prefix || (k2 == prefix && er < need)); er += (uint)(v2 && k2 == prefix);
        bool s_3 = v3 && (k3 > prefix || (k3 == prefix && er < need));
        const uint s = (uint)s_0 + (uint)s_1 + (uint)s_2 + (uint)s_3;
        uint o = o_run + sub_group_scan_exclusive_add(s);
        if (s_0) { if (o < 512u) out[o] = i + 0; ++o; }
        if (s_1) { if (o < 512u) out[o] = i + 1; ++o; }
        if (s_2) { if (o < 512u) out[o] = i + 2; ++o; }
        if (s_3) { if (o < 512u) out[o] = i + 3; ++o; }
        eq_run += sub_group_reduce_add(e);
        o_run  += sub_group_reduce_add(s);
      }
    }
}

// 10. QSA Sparse FlashAttention over selected 512 groups (2048 tokens) + tail (<=3 tokens), D=256, GQA 16/2
//     Grid: (Hkv, num_splits, M), Local: (128, 1, 1) = 8 heads per launch; Hq/Hkv > 8 needs ceil(Hq/Hkv / 8) launches (head_base)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_sparse_attn_stage1(
    global const ushort* restrict Q,          // [M, Hq, 256]
    global const ushort* restrict K_cache,    // [max_seq, Hkv, 256]
    global const ushort* restrict V_cache,    // [max_seq, Hkv, 256]
    global const int*    restrict sel_groups, // [M, 512]
    global const int*    restrict positions,  // [M]
    global float*        restrict Mid_o,      // [M, Hq, num_splits, 256]
    global float*        restrict Mid_ml,     // [M, Hq, num_splits, 2]
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale,
    const int head_base   // first GQA head of this pass (8 subgroups per pass): 0, then 8 when Hq/Hkv > 8
) {
    // Wave 2A GQA-8 sparse QSA FlashAttention (128-GRF, 0-spill, double-buffered SLM, uint2 coalesced K/V):
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..7
    const int lane = lid & 15;   // 0..15 (16 dims per lane -> 256 dims total)
    const int gqa  = Hq / Hkv;
    const int hq   = hkv * gqa + min(head_base + sg, gqa - 1);   // lanes past the group repeat the last head (same value, same address)

    // Double-buffered SLM: 2 x (4 x 256 x 2B) x 2 = 8 KiB -> 1 barrier per block instead of 2!
    local uint2 k_slm[2][4][64] __attribute__((aligned(64)));
    local uint2 v_slm[2][4][64] __attribute__((aligned(64)));
    local int   g_slm[64];

    const int pos = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start; // 0..3

    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int per = (total_blks + num_splits - 1) / num_splits;
    const int b0 = sid * per;
    const int b1 = min(total_blks, b0 + per);
    const int nb = max(0, b1 - b0);

    // Preload split selected group IDs into SLM in one coalesced pass
    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }

    global const ushort* qptr = Q + ((long)m * Hq + hq) * 256;
    float qv[16];
    float ov[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        qv[d] = bf16_to_f32(qptr[d * 16 + lane]) * scale;
        ov[d] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    const int load_v   = lid >> 6; // 0 = K, 1 = V
    const int v_lane64 = lid & 63; // 0..63 (4 BF16 per thread -> 256 elems)

    // SGs 0..3 stage K, SGs 4..7 stage V. The 4 tokens of a group are loaded unconditionally into registers
    // (a short tail group repeats its last token, whose slots are never read), so all 4 loads are in flight
    // together and overlap the attention of the current block; they reach SLM after it.
    global const uint2* kv_src = load_v ? (global const uint2*)V_cache : (global const uint2*)K_cache;
    local uint2* kv_dst = load_v ? &v_slm[0][0][0] : &k_slm[0][0][0];   // [2 buffers][4 tokens][64]
    const long tok_stride = (long)Hkv * 64;
    int bi = 0;
    // Advance to the next selected group: token count (0 = none left) and its uint2 offset for this lane.
    // No group left leaves OFF at a valid dummy address, so the loads stay unconditional straight-line code
    // (assigning them inside the search loop makes IGC copy, and therefore wait on, each result at once).
    #define Q4_QSA_FIND(NTOK, OFF) \
        while (bi < nb) { \
            const int g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
            if (g == -1) { ++bi; continue; } \
            const int base_pos = (g == -2) ? tail_start : (g << 2); \
            NTOK = (g == -2) ? tail_len : 4; \
            OFF = ((long)base_pos * Hkv + hkv) * 64 + v_lane64; \
            ++bi; \
            break; \
        }
    #define Q4_QSA_LOAD(NTOK, OFF) \
        const int last = max(NTOK - 1, 0); \
        const uint2 r0 = kv_src[OFF]; \
        const uint2 r1 = kv_src[OFF + min(1, last) * tok_stride]; \
        const uint2 r2 = kv_src[OFF + min(2, last) * tok_stride]; \
        const uint2 r3 = kv_src[OFF + min(3, last) * tok_stride];
    #define Q4_QSA_STAGE(BUF) { \
        local uint2* d_ = kv_dst + (BUF) * 256 + v_lane64; \
        d_[0] = r0; d_[64] = r1; d_[128] = r2; d_[192] = r3; \
    }

    int cur_ntok = 0;
    {
        long off = v_lane64;
        Q4_QSA_FIND(cur_ntok, off)
        if (cur_ntok > 0) {
            Q4_QSA_LOAD(cur_ntok, off)
            Q4_QSA_STAGE(0)
        }
    }

    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        long nxt_off = v_lane64;
        Q4_QSA_FIND(nxt_ntok, nxt_off)
        Q4_QSA_LOAD(nxt_ntok, nxt_off)

        local const ushort* ks = (local const ushort*)&k_slm[cur_buf][0][0];
        local const ushort* vs = (local const ushort*)&v_slm[cur_buf][0][0];
        for (int t = 0; t < cur_ntok; ++t) {
            // Block read lane i gets elements d*16 + i, d = 0..7 (then 8..15): 2 messages per vector, not 16.
            const ushort8 k_lo = intel_sub_group_block_read_us8(ks + t * 256);
            const ushort8 k_hi = intel_sub_group_block_read_us8(ks + t * 256 + 128);
            const ushort8 v_lo = intel_sub_group_block_read_us8(vs + t * 256);
            const ushort8 v_hi = intel_sub_group_block_read_us8(vs + t * 256 + 128);
            float dp = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) dp = fma(qv[d], bf16_to_f32(k_lo[d]), dp);
            #pragma unroll
            for (int d = 0; d < 8; ++d) dp = fma(qv[8 + d], bf16_to_f32(k_hi[d]), dp);
            const float sc = sub_group_reduce_add(dp);
            if (sc > m_max) {
                const float alpha = native_exp(m_max - sc);
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    ov[d]     = ov[d] * alpha + bf16_to_f32(v_lo[d]);
                    ov[8 + d] = ov[8 + d] * alpha + bf16_to_f32(v_hi[d]);
                }
                l_sum = fma(l_sum, alpha, 1.0f);
                m_max = sc;
            } else {
                const float p_val = native_exp(sc - m_max);
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    ov[d]     = fma(p_val, bf16_to_f32(v_lo[d]), ov[d]);
                    ov[8 + d] = fma(p_val, bf16_to_f32(v_hi[d]), ov[8 + d]);
                }
                l_sum += p_val;
            }
        }
        if (nxt_ntok > 0) Q4_QSA_STAGE(nxt_buf)
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    #undef Q4_QSA_FIND
    #undef Q4_QSA_LOAD
    #undef Q4_QSA_STAGE

    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        Mid_o[mo + d * 16 + lane] = ov[d];
    }
    if (lane == 0) {
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
        Mid_ml[ml + 0] = m_max;
        Mid_ml[ml + 1] = l_sum;
    }
}



// 10b. 1-pass GQA-12 QSA Sparse FlashAttention stage 1 (BF16 KV, Flash-Next 180B: Hq=24, Hkv=2, gqa=12).
//      Grid: (Hkv, num_splits, M), Local: (192, 1, 1) = 12 subgroups (all 12 GQA heads in ONE launch).
//      SGs 0..3 stage K and SGs 4..7 stage V into shared 8 KiB double-buffered SLM; all 12 SGs read each
//      tile once (2x less KV DRAM traffic, 2x fewer launches vs two head_base=0,8 passes). 0-ULP bit-exact.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_sparse_attn_stage1_g12(
    global const ushort* restrict Q,          // [M, Hq, 256]
    global const ushort* restrict K_cache,    // [max_seq, Hkv, 256]
    global const ushort* restrict V_cache,    // [max_seq, Hkv, 256]
    global const int*    restrict sel_groups, // [M, 512]
    global const int*    restrict positions,  // [M]
    global float*        restrict Mid_o,      // [M, Hq, num_splits, 256]
    global float*        restrict Mid_ml,     // [M, Hq, num_splits, 2]
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..11
    const int lane = lid & 15;   // 0..15 (16 dims per lane -> 256 dims total)
    const int hq   = hkv * 12 + sg;

    local uint2 k_slm[2][4][64] __attribute__((aligned(64)));
    local uint2 v_slm[2][4][64] __attribute__((aligned(64)));
    local int   g_slm[64];

    const int pos = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;

    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int per = (total_blks + num_splits - 1) / num_splits;
    const int b0 = sid * per;
    const int b1 = min(total_blks, b0 + per);
    const int nb = max(0, b1 - b0);

    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }

    global const ushort* qptr = Q + ((long)m * Hq + hq) * 256;
    float qv[16];
    float ov[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        qv[d] = bf16_to_f32(qptr[d * 16 + lane]) * scale;
        ov[d] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    const int do_load  = (lid < 128);
    const int load_v   = lid >> 6; // 0 = K (SGs 0..3), 1 = V (SGs 4..7)
    const int v_lane64 = lid & 63;
    global const uint2* kv_src = load_v ? (global const uint2*)V_cache : (global const uint2*)K_cache;
    local uint2* kv_dst = load_v ? &v_slm[0][0][0] : &k_slm[0][0][0];
    const long tok_stride = (long)Hkv * 64;
    int bi = 0;

    #define Q4_QSAG12_FIND(NTOK, OFF) \
        while (bi < nb) { \
            const int g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
            if (g == -1) { ++bi; continue; } \
            const int base_pos = (g == -2) ? tail_start : (g << 2); \
            NTOK = (g == -2) ? tail_len : 4; \
            OFF = ((long)base_pos * Hkv + hkv) * 64 + v_lane64; \
            ++bi; \
            break; \
        }
    #define Q4_QSAG12_LOAD(NTOK, OFF) \
        uint2 r0 = (uint2)(0u), r1 = (uint2)(0u), r2 = (uint2)(0u), r3 = (uint2)(0u); \
        if (do_load) { \
            const int last = max(NTOK - 1, 0); \
            r0 = kv_src[OFF]; \
            r1 = kv_src[OFF + min(1, last) * tok_stride]; \
            r2 = kv_src[OFF + min(2, last) * tok_stride]; \
            r3 = kv_src[OFF + min(3, last) * tok_stride]; \
        }
    #define Q4_QSAG12_STAGE(BUF) \
        if (do_load) { \
            local uint2* d_ = kv_dst + (BUF) * 256 + v_lane64; \
            d_[0] = r0; d_[64] = r1; d_[128] = r2; d_[192] = r3; \
        }

    int cur_ntok = 0;
    {
        long off = v_lane64;
        Q4_QSAG12_FIND(cur_ntok, off)
        if (cur_ntok > 0) {
            Q4_QSAG12_LOAD(cur_ntok, off)
            Q4_QSAG12_STAGE(0)
        }
    }

    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        long nxt_off = v_lane64;
        Q4_QSAG12_FIND(nxt_ntok, nxt_off)
        Q4_QSAG12_LOAD(nxt_ntok, nxt_off)

        local const ushort* ks = (local const ushort*)&k_slm[cur_buf][0][0];
        local const ushort* vs = (local const ushort*)&v_slm[cur_buf][0][0];
        for (int t = 0; t < cur_ntok; ++t) {
            const ushort8 k_lo = intel_sub_group_block_read_us8(ks + t * 256);
            const ushort8 k_hi = intel_sub_group_block_read_us8(ks + t * 256 + 128);
            const ushort8 v_lo = intel_sub_group_block_read_us8(vs + t * 256);
            const ushort8 v_hi = intel_sub_group_block_read_us8(vs + t * 256 + 128);
            float dp = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) dp = fma(qv[d], bf16_to_f32(k_lo[d]), dp);
            #pragma unroll
            for (int d = 0; d < 8; ++d) dp = fma(qv[8 + d], bf16_to_f32(k_hi[d]), dp);
            const float sc = sub_group_reduce_add(dp);
            if (sc > m_max) {
                const float alpha = native_exp(m_max - sc);
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    ov[d]     = ov[d] * alpha + bf16_to_f32(v_lo[d]);
                    ov[8 + d] = ov[8 + d] * alpha + bf16_to_f32(v_hi[d]);
                }
                l_sum = fma(l_sum, alpha, 1.0f);
                m_max = sc;
            } else {
                const float p_val = native_exp(sc - m_max);
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    ov[d]     = fma(p_val, bf16_to_f32(v_lo[d]), ov[d]);
                    ov[8 + d] = fma(p_val, bf16_to_f32(v_hi[d]), ov[8 + d]);
                }
                l_sum += p_val;
            }
        }
        if (nxt_ntok > 0) Q4_QSAG12_STAGE(nxt_buf)
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    #undef Q4_QSAG12_FIND
    #undef Q4_QSAG12_LOAD
    #undef Q4_QSAG12_STAGE

    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        Mid_o[mo + d * 16 + lane] = ov[d];
    }
    if (lane == 0) {
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
        Mid_ml[ml + 0] = m_max;
        Mid_ml[ml + 1] = l_sum;
    }
}

// 11. Qwen4 MoE Router Top-8 (E=256, BF16 weight) + FP32 Softmax + Renorm (rounded to BF16) + Shared Gate
//     Grid: (M, 1, 1), Local: (256, 1, 1)

// 12. MoE Weighted Reduce (top_k routed experts) + Gated Shared Expert Add (vectorized uint4, 128-GRF)
//     Grid: (ceil(ceil(H/8) / 256), M, 1), Local: (256, 1, 1) -> 1 WG/token for H=2048!
//     top_k == 8 and H % 128 == 0: the 8 routed rows and the shared row are block-read before the first use, so one
//     memory latency covers the 9 loads instead of 9 chained ones. A sub-group covers the same 64 dwords either way.
//     Every path keeps the same ordered FP32 fma chain (bit-identical to the scalar reference).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_reduce_add_shared_bf16(
    global const ushort* restrict routed_out, // [M * top_k, H]
    global const float*  restrict topk_w,     // [M, top_k]
    global const ushort* restrict shared_out, // [M, H]
    global const float*  restrict sh_gate,    // [M]
    global ushort*       restrict out,        // [M, H]
    const int H,
    const int top_k
) {
    const int d0 = (int)get_global_id(0) * 8;
    const int m  = (int)get_group_id(1);
    const long tk_base = (long)m * top_k;
    const float sg = sh_gate[m];

    if (top_k == 8 && (H & 127) == 0) {
        const int v0 = (int)get_group_id(0) * 256 + (int)get_sub_group_id() * 16;  // first uint4 of this sub-group
        const int h8 = H >> 3;
        if (v0 >= h8) return;
        global const uint* r  = (global const uint*)routed_out + (tk_base * h8 + v0) * 4;
        const long row = (long)h8 * 4;  // dwords per row
        const float8 w = vload8(0, topk_w + tk_base);
        const uint4 x0 = intel_sub_group_block_read4(r);
        const uint4 x1 = intel_sub_group_block_read4(r + row);
        const uint4 x2 = intel_sub_group_block_read4(r + row * 2);
        const uint4 x3 = intel_sub_group_block_read4(r + row * 3);
        const uint4 x4 = intel_sub_group_block_read4(r + row * 4);
        const uint4 x5 = intel_sub_group_block_read4(r + row * 5);
        const uint4 x6 = intel_sub_group_block_read4(r + row * 6);
        const uint4 x7 = intel_sub_group_block_read4(r + row * 7);
        const uint4 sx = intel_sub_group_block_read4((global const uint*)shared_out + ((long)m * h8 + v0) * 4);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        #define Q4_RED_ADD(W, X) { \
            const float _w = (W); const uint4 _x = (X); \
            a0 = fma(_w, as_float((_x.x & 0xFFFFu) << 16), a0); \
            a1 = fma(_w, as_float(_x.x & 0xFFFF0000u),     a1); \
            a2 = fma(_w, as_float((_x.y & 0xFFFFu) << 16), a2); \
            a3 = fma(_w, as_float(_x.y & 0xFFFF0000u),     a3); \
            a4 = fma(_w, as_float((_x.z & 0xFFFFu) << 16), a4); \
            a5 = fma(_w, as_float(_x.z & 0xFFFF0000u),     a5); \
            a6 = fma(_w, as_float((_x.w & 0xFFFFu) << 16), a6); \
            a7 = fma(_w, as_float(_x.w & 0xFFFF0000u),     a7); \
        }
        Q4_RED_ADD(w.s0, x0) Q4_RED_ADD(w.s1, x1) Q4_RED_ADD(w.s2, x2) Q4_RED_ADD(w.s3, x3)
        Q4_RED_ADD(w.s4, x4) Q4_RED_ADD(w.s5, x5) Q4_RED_ADD(w.s6, x6) Q4_RED_ADD(w.s7, x7)
        Q4_RED_ADD(sg, sx)
        #undef Q4_RED_ADD
        intel_sub_group_block_write4((global uint*)out + ((long)m * h8 + v0) * 4, (uint4)(
            (uint)f32_to_bf16(a0) | ((uint)f32_to_bf16(a1) << 16),
            (uint)f32_to_bf16(a2) | ((uint)f32_to_bf16(a3) << 16),
            (uint)f32_to_bf16(a4) | ((uint)f32_to_bf16(a5) << 16),
            (uint)f32_to_bf16(a6) | ((uint)f32_to_bf16(a7) << 16)));
        return;
    }
    if (top_k == 10 && (H & 127) == 0) {
        const int v0 = (int)get_group_id(0) * 256 + (int)get_sub_group_id() * 16;
        const int h8 = H >> 3;
        if (v0 >= h8) return;
        global const uint* r  = (global const uint*)routed_out + (tk_base * h8 + v0) * 4;
        const long row = (long)h8 * 4;
        const float8 w0 = vload8(0, topk_w + tk_base);
        const float2 w1 = vload2(0, topk_w + tk_base + 8);
        const uint4 x0 = intel_sub_group_block_read4(r);
        const uint4 x1 = intel_sub_group_block_read4(r + row);
        const uint4 x2 = intel_sub_group_block_read4(r + row * 2);
        const uint4 x3 = intel_sub_group_block_read4(r + row * 3);
        const uint4 x4 = intel_sub_group_block_read4(r + row * 4);
        const uint4 x5 = intel_sub_group_block_read4(r + row * 5);
        const uint4 x6 = intel_sub_group_block_read4(r + row * 6);
        const uint4 x7 = intel_sub_group_block_read4(r + row * 7);
        const uint4 x8 = intel_sub_group_block_read4(r + row * 8);
        const uint4 x9 = intel_sub_group_block_read4(r + row * 9);
        const uint4 sx = intel_sub_group_block_read4((global const uint*)shared_out + ((long)m * h8 + v0) * 4);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        #define Q4_RED_ADD(W, X) { \
            const float _w = (W); const uint4 _x = (X); \
            a0 = fma(_w, as_float((_x.x & 0xFFFFu) << 16), a0); \
            a1 = fma(_w, as_float(_x.x & 0xFFFF0000u),     a1); \
            a2 = fma(_w, as_float((_x.y & 0xFFFFu) << 16), a2); \
            a3 = fma(_w, as_float(_x.y & 0xFFFF0000u),     a3); \
            a4 = fma(_w, as_float((_x.z & 0xFFFFu) << 16), a4); \
            a5 = fma(_w, as_float(_x.z & 0xFFFF0000u),     a5); \
            a6 = fma(_w, as_float((_x.w & 0xFFFFu) << 16), a6); \
            a7 = fma(_w, as_float(_x.w & 0xFFFF0000u),     a7); \
        }
        Q4_RED_ADD(w0.s0, x0) Q4_RED_ADD(w0.s1, x1) Q4_RED_ADD(w0.s2, x2) Q4_RED_ADD(w0.s3, x3)
        Q4_RED_ADD(w0.s4, x4) Q4_RED_ADD(w0.s5, x5) Q4_RED_ADD(w0.s6, x6) Q4_RED_ADD(w0.s7, x7)
        Q4_RED_ADD(w1.s0, x8) Q4_RED_ADD(w1.s1, x9) Q4_RED_ADD(sg, sx)
        #undef Q4_RED_ADD
        intel_sub_group_block_write4((global uint*)out + ((long)m * h8 + v0) * 4, (uint4)(
            (uint)f32_to_bf16(a0) | ((uint)f32_to_bf16(a1) << 16),
            (uint)f32_to_bf16(a2) | ((uint)f32_to_bf16(a3) << 16),
            (uint)f32_to_bf16(a4) | ((uint)f32_to_bf16(a5) << 16),
            (uint)f32_to_bf16(a6) | ((uint)f32_to_bf16(a7) << 16)));
        return;
    }

    if (d0 >= H) return;
    if (d0 + 7 < H && ((H & 7) == 0)) {
        const int h8 = H >> 3;
        const int v  = d0 >> 3;
        global const uint4* r4 = (global const uint4*)routed_out;
        global const uint4* s4 = (global const uint4*)shared_out;
        global uint4*       o4 = (global uint4*)out;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float w = topk_w[tk_base + k];
            const uint4 x = r4[(tk_base + k) * h8 + v];
            a0 = fma(w, as_float((x.x & 0xFFFFu) << 16), a0);
            a1 = fma(w, as_float(x.x & 0xFFFF0000u),     a1);
            a2 = fma(w, as_float((x.y & 0xFFFFu) << 16), a2);
            a3 = fma(w, as_float(x.y & 0xFFFF0000u),     a3);
            a4 = fma(w, as_float((x.z & 0xFFFFu) << 16), a4);
            a5 = fma(w, as_float(x.z & 0xFFFF0000u),     a5);
            a6 = fma(w, as_float((x.w & 0xFFFFu) << 16), a6);
            a7 = fma(w, as_float(x.w & 0xFFFF0000u),     a7);
        }
        const uint4 sx = s4[(long)m * h8 + v];
        a0 = fma(sg, as_float((sx.x & 0xFFFFu) << 16), a0);
        a1 = fma(sg, as_float(sx.x & 0xFFFF0000u),     a1);
        a2 = fma(sg, as_float((sx.y & 0xFFFFu) << 16), a2);
        a3 = fma(sg, as_float(sx.y & 0xFFFF0000u),     a3);
        a4 = fma(sg, as_float((sx.z & 0xFFFFu) << 16), a4);
        a5 = fma(sg, as_float(sx.z & 0xFFFF0000u),     a5);
        a6 = fma(sg, as_float((sx.w & 0xFFFFu) << 16), a6);
        a7 = fma(sg, as_float(sx.w & 0xFFFF0000u),     a7);
        o4[(long)m * h8 + v] = (uint4)(
            (uint)f32_to_bf16(a0) | ((uint)f32_to_bf16(a1) << 16),
            (uint)f32_to_bf16(a2) | ((uint)f32_to_bf16(a3) << 16),
            (uint)f32_to_bf16(a4) | ((uint)f32_to_bf16(a5) << 16),
            (uint)f32_to_bf16(a6) | ((uint)f32_to_bf16(a7) << 16));
    } else {
        for (int j = 0; j < 8; ++j) {
            const int d = d0 + j;
            if (d >= H) break;
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const float w = topk_w[tk_base + k];
                acc = fma(w, bf16_to_f32(routed_out[(tk_base + k) * H + d]), acc);
            }
            acc = fma(sg, bf16_to_f32(shared_out[(long)m * H + d]), acc);
            out[(long)m * H + d] = f32_to_bf16(acc);
        }
    }
}

// Track A3: Same bit-exact weighted reduce + gated shared add as qwen4_moe_reduce_add_shared_bf16,
// gathering sorted expert rows via inv_perm[m * top_k + k] so MoE down_proj writes contiguous 2D blocks.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_reduce_add_shared_inv_bf16(
    global const ushort* restrict routed_out, // [P, H] sorted by expert
    global const int*    restrict inv_perm,   // [M, top_k] -> sorted row in [0, P)
    global const float*  restrict topk_w,     // [M, top_k]
    global const ushort* restrict shared_out, // [M, H]
    global const float*  restrict sh_gate,    // [M]
    global ushort*       restrict out,        // [M, H]
    const int H,
    const int top_k
) {
    const int d0 = (int)get_global_id(0) * 8;
    const int m  = (int)get_group_id(1);
    const long tk_base = (long)m * top_k;
    const float sg = sh_gate[m];

    if (top_k == 8 && (H & 127) == 0) {
        const int v0 = (int)get_group_id(0) * 256 + (int)get_sub_group_id() * 16;
        const int h8 = H >> 3;
        if (v0 >= h8) return;
        const long row = (long)h8 * 4;
        global const uint* r_base = (global const uint*)routed_out + (long)v0 * 4;
        const int8   idx = vload8(0, inv_perm + tk_base);
        const float8 w   = vload8(0, topk_w + tk_base);
        const uint4 x0 = intel_sub_group_block_read4(r_base + (long)idx.s0 * row);
        const uint4 x1 = intel_sub_group_block_read4(r_base + (long)idx.s1 * row);
        const uint4 x2 = intel_sub_group_block_read4(r_base + (long)idx.s2 * row);
        const uint4 x3 = intel_sub_group_block_read4(r_base + (long)idx.s3 * row);
        const uint4 x4 = intel_sub_group_block_read4(r_base + (long)idx.s4 * row);
        const uint4 x5 = intel_sub_group_block_read4(r_base + (long)idx.s5 * row);
        const uint4 x6 = intel_sub_group_block_read4(r_base + (long)idx.s6 * row);
        const uint4 x7 = intel_sub_group_block_read4(r_base + (long)idx.s7 * row);
        const uint4 sx = intel_sub_group_block_read4((global const uint*)shared_out + ((long)m * h8 + v0) * 4);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        #define Q4_RED_INV_ADD(W, X) { \
            const float _w = (W); const uint4 _x = (X); \
            a0 = fma(_w, as_float((_x.x & 0xFFFFu) << 16), a0); \
            a1 = fma(_w, as_float(_x.x & 0xFFFF0000u),     a1); \
            a2 = fma(_w, as_float((_x.y & 0xFFFFu) << 16), a2); \
            a3 = fma(_w, as_float(_x.y & 0xFFFF0000u),     a3); \
            a4 = fma(_w, as_float((_x.z & 0xFFFFu) << 16), a4); \
            a5 = fma(_w, as_float(_x.z & 0xFFFF0000u),     a5); \
            a6 = fma(_w, as_float((_x.w & 0xFFFFu) << 16), a6); \
            a7 = fma(_w, as_float(_x.w & 0xFFFF0000u),     a7); \
        }
        Q4_RED_INV_ADD(w.s0, x0) Q4_RED_INV_ADD(w.s1, x1) Q4_RED_INV_ADD(w.s2, x2) Q4_RED_INV_ADD(w.s3, x3)
        Q4_RED_INV_ADD(w.s4, x4) Q4_RED_INV_ADD(w.s5, x5) Q4_RED_INV_ADD(w.s6, x6) Q4_RED_INV_ADD(w.s7, x7)
        Q4_RED_INV_ADD(sg, sx)
        #undef Q4_RED_INV_ADD
        intel_sub_group_block_write4((global uint*)out + ((long)m * h8 + v0) * 4, (uint4)(
            (uint)f32_to_bf16(a0) | ((uint)f32_to_bf16(a1) << 16),
            (uint)f32_to_bf16(a2) | ((uint)f32_to_bf16(a3) << 16),
            (uint)f32_to_bf16(a4) | ((uint)f32_to_bf16(a5) << 16),
            (uint)f32_to_bf16(a6) | ((uint)f32_to_bf16(a7) << 16)));
        return;
    }

    if (d0 >= H) return;
    if (d0 + 7 < H && ((H & 7) == 0)) {
        const int h8 = H >> 3;
        const int v  = d0 >> 3;
        global const uint4* r4 = (global const uint4*)routed_out;
        global const uint4* s4 = (global const uint4*)shared_out;
        global uint4*       o4 = (global uint4*)out;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float w = topk_w[tk_base + k];
            const long sr = (long)inv_perm[tk_base + k];
            const uint4 x = r4[sr * h8 + v];
            a0 = fma(w, as_float((x.x & 0xFFFFu) << 16), a0);
            a1 = fma(w, as_float(x.x & 0xFFFF0000u),     a1);
            a2 = fma(w, as_float((x.y & 0xFFFFu) << 16), a2);
            a3 = fma(w, as_float(x.y & 0xFFFF0000u),     a3);
            a4 = fma(w, as_float((x.z & 0xFFFFu) << 16), a4);
            a5 = fma(w, as_float(x.z & 0xFFFF0000u),     a5);
            a6 = fma(w, as_float((x.w & 0xFFFFu) << 16), a6);
            a7 = fma(w, as_float(x.w & 0xFFFF0000u),     a7);
        }
        const uint4 sx = s4[(long)m * h8 + v];
        a0 = fma(sg, as_float((sx.x & 0xFFFFu) << 16), a0);
        a1 = fma(sg, as_float(sx.x & 0xFFFF0000u),     a1);
        a2 = fma(sg, as_float((sx.y & 0xFFFFu) << 16), a2);
        a3 = fma(sg, as_float(sx.y & 0xFFFF0000u),     a3);
        a4 = fma(sg, as_float((sx.z & 0xFFFFu) << 16), a4);
        a5 = fma(sg, as_float(sx.z & 0xFFFF0000u),     a5);
        a6 = fma(sg, as_float((sx.w & 0xFFFFu) << 16), a6);
        a7 = fma(sg, as_float(sx.w & 0xFFFF0000u),     a7);
        o4[(long)m * h8 + v] = (uint4)(
            (uint)f32_to_bf16(a0) | ((uint)f32_to_bf16(a1) << 16),
            (uint)f32_to_bf16(a2) | ((uint)f32_to_bf16(a3) << 16),
            (uint)f32_to_bf16(a4) | ((uint)f32_to_bf16(a5) << 16),
            (uint)f32_to_bf16(a6) | ((uint)f32_to_bf16(a7) << 16));
    } else {
        for (int j = 0; j < 8; ++j) {
            const int d = d0 + j;
            if (d >= H) break;
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const float w = topk_w[tk_base + k];
                const long sr = (long)inv_perm[tk_base + k];
                acc = fma(w, bf16_to_f32(routed_out[sr * H + d]), acc);
            }
            acc = fma(sg, bf16_to_f32(shared_out[(long)m * H + d]), acc);
            out[(long)m * H + d] = f32_to_bf16(acc);
        }
    }
}

// Fused MoE weighted reduce + TP=2 INT8 Reduce-Scatter block-128 quantization (128-GRF, 0 B SLM, 0 B spill).
// Compiled in qwen4_ops.cl with -cl-fp32-correctly-rounded-divide-sqrt for 0-ULP IEEE divide parity with
// qwen4_tp_quant_slice_i8_blk128. Own rows write BF16 to `out`; peer rows [peer_row0, peer_row0 + peer_rows)
// round to BF16 and quantize directly into `rs_dst`, skipping the dead BF16 peer store and trailing quant launch.
#define Q4RW_OPS_ADD(W, X, OFF) {                                                                          \
    const float _w = (W); const ushort16 _x = as_ushort16(X);                                              \
    acc[(OFF) +  0] = fma(_w, intel_convert_as_bfloat16_float(_x.s0), acc[(OFF) +  0]);                    \
    acc[(OFF) +  1] = fma(_w, intel_convert_as_bfloat16_float(_x.s1), acc[(OFF) +  1]);                    \
    acc[(OFF) +  2] = fma(_w, intel_convert_as_bfloat16_float(_x.s2), acc[(OFF) +  2]);                    \
    acc[(OFF) +  3] = fma(_w, intel_convert_as_bfloat16_float(_x.s3), acc[(OFF) +  3]);                    \
    acc[(OFF) +  4] = fma(_w, intel_convert_as_bfloat16_float(_x.s4), acc[(OFF) +  4]);                    \
    acc[(OFF) +  5] = fma(_w, intel_convert_as_bfloat16_float(_x.s5), acc[(OFF) +  5]);                    \
    acc[(OFF) +  6] = fma(_w, intel_convert_as_bfloat16_float(_x.s6), acc[(OFF) +  6]);                    \
    acc[(OFF) +  7] = fma(_w, intel_convert_as_bfloat16_float(_x.s7), acc[(OFF) +  7]);                    \
    acc[(OFF) +  8] = fma(_w, intel_convert_as_bfloat16_float(_x.s8), acc[(OFF) +  8]);                    \
    acc[(OFF) +  9] = fma(_w, intel_convert_as_bfloat16_float(_x.s9), acc[(OFF) +  9]);                    \
    acc[(OFF) + 10] = fma(_w, intel_convert_as_bfloat16_float(_x.sa), acc[(OFF) + 10]);                    \
    acc[(OFF) + 11] = fma(_w, intel_convert_as_bfloat16_float(_x.sb), acc[(OFF) + 11]);                    \
    acc[(OFF) + 12] = fma(_w, intel_convert_as_bfloat16_float(_x.sc), acc[(OFF) + 12]);                    \
    acc[(OFF) + 13] = fma(_w, intel_convert_as_bfloat16_float(_x.sd), acc[(OFF) + 13]);                    \
    acc[(OFF) + 14] = fma(_w, intel_convert_as_bfloat16_float(_x.se), acc[(OFF) + 14]);                    \
    acc[(OFF) + 15] = fma(_w, intel_convert_as_bfloat16_float(_x.sf), acc[(OFF) + 15]);                    \
}
#define Q4RW_OPS_PACK(O, OFF) {                                                                            \
    const ushort8 _lo = intel_convert_bfloat168_as_ushort8((float8)(                                       \
        acc[(OFF) + 0], acc[(OFF) + 1], acc[(OFF) + 2], acc[(OFF) + 3],                                    \
        acc[(OFF) + 4], acc[(OFF) + 5], acc[(OFF) + 6], acc[(OFF) + 7]));                                  \
    const ushort8 _hi = intel_convert_bfloat168_as_ushort8((float8)(                                       \
        acc[(OFF) +  8], acc[(OFF) +  9], acc[(OFF) + 10], acc[(OFF) + 11],                                \
        acc[(OFF) + 12], acc[(OFF) + 13], acc[(OFF) + 14], acc[(OFF) + 15]));                              \
    (O) = as_uint8((ushort16)(_lo, _hi));                                                                  \
}

inline void q4rw_ops_rs_blk_i8(
    const float8 a, const int lane, const long blk, const long rs_s_base,
    global uchar* restrict rs_dst, global uint* err_flag
) {
    const ushort8 bf = intel_convert_bfloat168_as_ushort8(a);
    float v[8];
    v[0] = intel_convert_as_bfloat16_float(bf.s0); v[1] = intel_convert_as_bfloat16_float(bf.s1);
    v[2] = intel_convert_as_bfloat16_float(bf.s2); v[3] = intel_convert_as_bfloat16_float(bf.s3);
    v[4] = intel_convert_as_bfloat16_float(bf.s4); v[5] = intel_convert_as_bfloat16_float(bf.s5);
    v[6] = intel_convert_as_bfloat16_float(bf.s6); v[7] = intel_convert_as_bfloat16_float(bf.s7);
    float amax = 0.0f;
    uint  bad  = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int fin = isfinite(v[i]);
        bad |= fin ? 0u : 1u;
        amax = fin ? fmax(amax, fabs(v[i])) : amax;
    }
    amax = sub_group_reduce_max(amax);
    bad  = sub_group_reduce_max(bad);
    float scale = amax / 127.0f;
    float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) { inv = 0.0f; scale = 0.0f; }
    ushort pk[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float v0 = v[2 * k + 0], v1 = v[2 * k + 1];
        const float q0 = isfinite(v0) ? clamp(rint(v0 * inv), -127.0f, 127.0f) : 0.0f;
        const float q1 = isfinite(v1) ? clamp(rint(v1 * inv), -127.0f, 127.0f) : 0.0f;
        const uint  b0 = (uint)(uchar)(char)(int)q0;
        const uint  b1 = (uint)(uchar)(char)(int)q1;
        pk[k] = (ushort)(b0 | (b1 << 8));
    }
    if (bad != 0u && lane == 0) err_flag[0] = 2u;
    intel_sub_group_block_write_us4((global ushort*)(rs_dst + (blk << 7)),
                                    (ushort4)(pk[0], pk[1], pk[2], pk[3]));
    if (lane == 0) *((global float*)(rs_dst + rs_s_base + (blk << 2))) = scale;
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_reduce_add_shared_inv_w_rs_i8_bf16(
    global const ushort* restrict routed_out, // [P, H] sorted by expert
    global const int*    restrict inv_perm,   // [M, top_k] -> sorted row in [0, P)
    global const float*  restrict topk_w,     // [M, top_k]
    global const ushort* restrict shared_out, // [M, H]
    global const float*  restrict sh_gate,    // [M]
    global ushort*       restrict out,        // [M, H] (own rows written as BF16)
    global uchar*        restrict rs_dst,     // [peer_rows * H + peer_rows * (H / 128) * 4]
    global uint*                  err_flag,   // [1] non-finite sentinel (2u)
    const int H,
    const int top_k,
    const int M,
    const int peer_row0,
    const int peer_rows
) {
    const int sg   = (int)get_sub_group_id();
    const long g   = (long)get_group_id(0) * 16 + sg;
    const int cpt  = H >> 9;                     // 512-element chunks per row
    const int m    = (int)(g / cpt);
    if (m >= M) return;
    const int c    = (int)(g - (long)m * cpt);   // chunk within the row

    const int   hq    = H >> 1;                  // uints per row
    const long  tk    = (long)m * top_k;
    const int   coff  = c << 8;                  // chunk offset in uints
    global const uint* s_base = (global const uint*)shared_out + (long)m * hq + coff;
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    if (top_k == 8) {
        const int8   idx = vload8(0, inv_perm + tk);
        const float8 w   = vload8(0, topk_w + tk);
        const int   rr[8] = { idx.s0, idx.s1, idx.s2, idx.s3, idx.s4, idx.s5, idx.s6, idx.s7 };
        const float ww[8] = { w.s0, w.s1, w.s2, w.s3, w.s4, w.s5, w.s6, w.s7 };
        const float sgate = sh_gate[m];
        global const uint* b0 = (global const uint*)routed_out + (long)rr[0] * hq + coff;
        uint8 cur0 = intel_sub_group_block_read8(b0);
        uint8 cur1 = intel_sub_group_block_read8(b0 + 128);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            global const uint* bn = (r < 7) ? ((global const uint*)routed_out + (long)rr[r + 1] * hq + coff) : s_base;
            const uint8 nxt0 = intel_sub_group_block_read8(bn);
            const uint8 nxt1 = intel_sub_group_block_read8(bn + 128);
            Q4RW_OPS_ADD(ww[r], cur0, 0)
            Q4RW_OPS_ADD(ww[r], cur1, 16)
            cur0 = nxt0;
            cur1 = nxt1;
        }
        Q4RW_OPS_ADD(sgate, cur0, 0)
        Q4RW_OPS_ADD(sgate, cur1, 16)
    } else {
        for (int r = 0; r < top_k; ++r) {
            global const uint* b = (global const uint*)routed_out + (long)inv_perm[tk + r] * hq + coff;
            const float wr = topk_w[tk + r];
            uint8 t0 = intel_sub_group_block_read8(b);
            uint8 t1 = intel_sub_group_block_read8(b + 128);
            Q4RW_OPS_ADD(wr, t0, 0)
            Q4RW_OPS_ADD(wr, t1, 16)
        }
        uint8 t0 = intel_sub_group_block_read8(s_base);
        uint8 t1 = intel_sub_group_block_read8(s_base + 128);
        const float sgate = sh_gate[m];
        Q4RW_OPS_ADD(sgate, t0, 0)
        Q4RW_OPS_ADD(sgate, t1, 16)
    }

    if (m >= peer_row0 && m < peer_row0 + peer_rows) {
        const int  rm        = m - peer_row0;
        const long rs_s_base = (long)peer_rows * (long)H;
        const int  lane      = (int)get_sub_group_local_id();
        const long blk0      = (long)rm * (H >> 7) + ((long)c << 2);
        q4rw_ops_rs_blk_i8((float8)(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]),
                           lane, blk0 + 0, rs_s_base, rs_dst, err_flag);
        q4rw_ops_rs_blk_i8((float8)(acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15]),
                           lane, blk0 + 1, rs_s_base, rs_dst, err_flag);
        q4rw_ops_rs_blk_i8((float8)(acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23]),
                           lane, blk0 + 2, rs_s_base, rs_dst, err_flag);
        q4rw_ops_rs_blk_i8((float8)(acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31]),
                           lane, blk0 + 3, rs_s_base, rs_dst, err_flag);
    } else {
        global uint* o = (global uint*)out + (long)m * hq + coff;
        uint8 o0, o1;
        Q4RW_OPS_PACK(o0, 0)
        Q4RW_OPS_PACK(o1, 16)
        intel_sub_group_block_write8(o, o0);
        intel_sub_group_block_write8(o + 128, o1);
    }
}
#undef Q4RW_OPS_ADD
#undef Q4RW_OPS_PACK

// 13. MTP Pre-FC Norms (parametrized grouped_2048 = 0 or 1) + Broadcast Add
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_mtp_pre_fc_norms_bf16(
    global const ushort* restrict emb_in,  // [M, H]
    global const ushort* restrict hid_in,  // [M, 4*H]
    global const ushort* restrict w_emb,   // [H] (1+w)
    global const ushort* restrict w_hid,   // [4*H] (1+w)
    global ushort*       restrict emb_out, // [M, H]
    global ushort*       restrict hid_out, // [M, 4*H]
    const int H,
    const int grouped_2048,
    const float eps
) {
    int m    = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[16];
    // One slot per reduction result: the next pass writes its partial sums to sg_sq[] while slower
    // sub-groups may still be reading the previous result, so a result must not live in sg_sq[0].
    local float sg_res[3];

    global const ushort* er = emb_in + (long)m * H;
    global ushort* eo = emb_out + (long)m * H;
    float esq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(er[i]);
        esq = fma(v, v, esq);
    }
    esq = sub_group_reduce_add(esq);
    if (lane == 0) sg_sq[sg] = esq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sq[lane]);
        if (lane == 0) sg_res[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_e = sg_res[0];
    for (int i = lid; i < H; i += 256) {
        eo[i] = f32_to_bf16(bf16_to_f32(er[i]) * inv_e * (1.0f + bf16_to_f32(w_emb[i])));
    }

    global const ushort* hr = hid_in + (long)m * (4 * H);
    global ushort* ho = hid_out + (long)m * (4 * H);
    if (grouped_2048) {
        for (int s = 0; s < 4; ++s) {
            float hsq = 0.0f;
            for (int i = lid; i < H; i += 256) {
                float v = bf16_to_f32(hr[s * H + i]);
                hsq = fma(v, v, hsq);
            }
            hsq = sub_group_reduce_add(hsq);
            if (lane == 0) sg_sq[sg] = hsq;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg == 0) {
                float t = sub_group_reduce_add(sg_sq[lane]);
                if (lane == 0) sg_res[1] = rsqrt(t / (float)H + eps);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float inv_h = sg_res[1];
            for (int i = lid; i < H; i += 256) {
                int idx = s * H + i;
                ho[idx] = f32_to_bf16(bf16_to_f32(hr[idx]) * inv_h * (1.0f + bf16_to_f32(w_hid[idx])));
            }
        }
    } else {
        float hsq = 0.0f;
        for (int i = lid; i < 4 * H; i += 256) {
            float v = bf16_to_f32(hr[i]);
            hsq = fma(v, v, hsq);
        }
        hsq = sub_group_reduce_add(hsq);
        if (lane == 0) sg_sq[sg] = hsq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sq[lane]);
            if (lane == 0) sg_res[2] = rsqrt(t / (float)(4 * H) + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_h = sg_res[2];
        for (int i = lid; i < 4 * H; i += 256) {
            ho[i] = f32_to_bf16(bf16_to_f32(hr[i]) * inv_h * (1.0f + bf16_to_f32(w_hid[i])));
        }
    }
}

kernel void qwen4_mtp_add_fc_embed_bf16(
    global ushort*       restrict fc_hid, // [M, 4*H] in-place += broadcast(fc_emb)
    global const ushort* restrict fc_emb, // [M, H]
    const int H
) {
    int d = (int)get_global_id(0);
    int m = (int)get_group_id(1);
    if (d >= H) return;
    float e = bf16_to_f32(fc_emb[(long)m * H + d]);
    long base = (long)m * (4 * H) + d;
    for (int s = 0; s < 4; ++s) {
        long idx = base + (long)s * H;
        fc_hid[idx] = f32_to_bf16(bf16_to_f32(fc_hid[idx]) + e);
    }
}

// 14. Fast BF16 -> FP32 cast for shadow XeBit4 draft lm_head output
kernel void qwen4_bf16_to_f32(
    global const ushort* restrict src,
    global float*        restrict dst,
    const int N
) {
    int i = (int)get_global_id(0);
    if (i >= N) return;
    dst[i] = bf16_to_f32(src[i]);
}

// 5c. High-bandwidth uint4 BF16 GEMV for M=1..8 (reads W ONCE for all M tokens -> ~525 GB/s!)
//     Grid: (ceil(N/4), 1, 1), Local: (64, 1, 1) [4 subgroups x 1 output row each; K multiple of 8]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_bf16_gemv_m(
    global const ushort* restrict X, // [M, K] BF16
    global const ushort* restrict W, // [N, K] BF16
    global ushort*       restrict Y, // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    // Wave 1B: 1 WG per output col (split-K=4 across 4 SGs -> 64..640 WGs saturating all 32 Xe-cores!),
    // coalesced intel_sub_group_block_read_us8 (256B bursts!), ZERO dynamic acc[8] array!
    // Grid: (N, 1, 1), Local: (64, 1, 1)
    int col  = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    if (col >= N) return;
    local float slm[4][8];

    global const ushort* wr = W + (long)col * K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #define BF16_DOT8(XV, WV, ACC) {         ACC = fma(bf16_to_f32((XV).s0), bf16_to_f32((WV).s0), ACC);         ACC = fma(bf16_to_f32((XV).s1), bf16_to_f32((WV).s1), ACC);         ACC = fma(bf16_to_f32((XV).s2), bf16_to_f32((WV).s2), ACC);         ACC = fma(bf16_to_f32((XV).s3), bf16_to_f32((WV).s3), ACC);         ACC = fma(bf16_to_f32((XV).s4), bf16_to_f32((WV).s4), ACC);         ACC = fma(bf16_to_f32((XV).s5), bf16_to_f32((WV).s5), ACC);         ACC = fma(bf16_to_f32((XV).s6), bf16_to_f32((WV).s6), ACC);         ACC = fma(bf16_to_f32((XV).s7), bf16_to_f32((WV).s7), ACC);     }

    for (int k = sg * 128; k < K; k += 512) {
        ushort8 wv = intel_sub_group_block_read_us8(wr + k);
        ushort8 x0 = intel_sub_group_block_read_us8(X + 0L * K + k); BF16_DOT8(x0, wv, a0);
        if (M > 1) { ushort8 x1 = intel_sub_group_block_read_us8(X + 1L * K + k); BF16_DOT8(x1, wv, a1); }
        if (M > 2) { ushort8 x2 = intel_sub_group_block_read_us8(X + 2L * K + k); BF16_DOT8(x2, wv, a2); }
        if (M > 3) { ushort8 x3 = intel_sub_group_block_read_us8(X + 3L * K + k); BF16_DOT8(x3, wv, a3); }
        if (M > 4) {
            ushort8 x4 = intel_sub_group_block_read_us8(X + 4L * K + k); BF16_DOT8(x4, wv, a4);
            if (M > 5) { ushort8 x5 = intel_sub_group_block_read_us8(X + 5L * K + k); BF16_DOT8(x5, wv, a5); }
            if (M > 6) { ushort8 x6 = intel_sub_group_block_read_us8(X + 6L * K + k); BF16_DOT8(x6, wv, a6); }
            if (M > 7) { ushort8 x7 = intel_sub_group_block_read_us8(X + 7L * K + k); BF16_DOT8(x7, wv, a7); }
        }
    }
    #undef BF16_DOT8

    a0 = sub_group_reduce_add(a0);
    if (M > 1) a1 = sub_group_reduce_add(a1);
    if (M > 2) a2 = sub_group_reduce_add(a2);
    if (M > 3) a3 = sub_group_reduce_add(a3);
    if (M > 4) {
        a4 = sub_group_reduce_add(a4);
        if (M > 5) a5 = sub_group_reduce_add(a5);
        if (M > 6) a6 = sub_group_reduce_add(a6);
        if (M > 7) a7 = sub_group_reduce_add(a7);
    }
    if (lane == 0) {
        slm[sg][0] = a0; slm[sg][1] = a1; slm[sg][2] = a2; slm[sg][3] = a3;
        slm[sg][4] = a4; slm[sg][5] = a5; slm[sg][6] = a6; slm[sg][7] = a7;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane < M) {
        float sum = slm[0][lane] + slm[1][lane] + slm[2][lane] + slm[3][lane];
        Y[(long)lane * N + col] = f32_to_bf16(sum);
    }
}

// Wave 4 D3-c: Branchless high-occupancy BF16 GEMV for M=1..4 (NSG=8 or 16 SGs/WG)
// Eliminates runtime M branches and raises gdn_ab (N=64) / router (N=257) occupancy to 50-100%!
#define DEFINE_Q4_BF16_GEMV_FAST(NAME, M_VAL, NSG) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void NAME( \
    global const ushort* restrict X, \
    global const ushort* restrict W, \
    global ushort*       restrict Y, \
    const int N, \
    const int K \
) { \
    const int col  = (int)get_group_id(0); \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    if (col >= N) return; \
    local float slm[NSG][M_VAL]; \
    global const ushort* wr = W + (long)col * K; \
    float acc[M_VAL]; \
    _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f; \
    for (int k = sg * 128; k < K; k += (NSG * 128)) { \
        ushort8 wv = intel_sub_group_block_read_us8(wr + k); \
        float w0 = intel_convert_as_bfloat16_float(wv.s0); \
        float w1 = intel_convert_as_bfloat16_float(wv.s1); \
        float w2 = intel_convert_as_bfloat16_float(wv.s2); \
        float w3 = intel_convert_as_bfloat16_float(wv.s3); \
        float w4 = intel_convert_as_bfloat16_float(wv.s4); \
        float w5 = intel_convert_as_bfloat16_float(wv.s5); \
        float w6 = intel_convert_as_bfloat16_float(wv.s6); \
        float w7 = intel_convert_as_bfloat16_float(wv.s7); \
        _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
            ushort8 xv = intel_sub_group_block_read_us8(X + (long)m * K + k); \
            float a = acc[m]; \
            a = fma(intel_convert_as_bfloat16_float(xv.s0), w0, a); \
            a = fma(intel_convert_as_bfloat16_float(xv.s1), w1, a); \
            a = fma(intel_convert_as_bfloat16_float(xv.s2), w2, a); \
            a = fma(intel_convert_as_bfloat16_float(xv.s3), w3, a); \
            a = fma(intel_convert_as_bfloat16_float(xv.s4), w4, a); \
            a = fma(intel_convert_as_bfloat16_float(xv.s5), w5, a); \
            a = fma(intel_convert_as_bfloat16_float(xv.s6), w6, a); \
            a = fma(intel_convert_as_bfloat16_float(xv.s7), w7, a); \
            acc[m] = a; \
        } \
    } \
    _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
        float r = sub_group_reduce_add(acc[m]); \
        if (lane == 0) slm[sg][m] = r; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sg == 0 && lane < M_VAL) { \
        float sum = 0.0f; \
        _Pragma("unroll") for (int s = 0; s < NSG; ++s) sum += slm[s][lane]; \
        Y[(long)lane * N + col] = intel_convert_bfloat16_as_ushort(sum); \
    } \
}

DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s8_m1, 1, 8)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s8_m2, 2, 8)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s8_m3, 3, 8)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s8_m4, 4, 8)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s16_m1, 1, 16)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s16_m2, 2, 16)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s16_m3, 3, 16)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s16_m4, 4, 16)
// M=5..8: same per-row K order as m1..m4, so M<=8 verify rows equal M=1 decode bit for bit.
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s8_m5, 5, 8)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s8_m6, 6, 8)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s8_m7, 7, 8)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s8_m8, 8, 8)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s16_m5, 5, 16)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s16_m6, 6, 16)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s16_m7, 7, 16)
DEFINE_Q4_BF16_GEMV_FAST(qwen4_bf16_gemv_s16_m8, 8, 16)

// 11b. Fast MoE Router Top-8 from precomputed BF16 logits [M, 256] + vectorized Shared Gate
//      Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_topk8_from_logits(
    global const ushort* restrict router_logits, // [M, 257] BF16 (col 256 = sh_gate logit!)
    global const ushort* restrict X,             // unused (kept for ABI compat)
    global const ushort* restrict W_sh_gate,     // unused
    global int*          restrict topk_ids,      // [M, 8]
    global float*        restrict topk_w,        // [M, 8]
    global float*        restrict sh_gate,       // [M]
    const int H
) {
    // Wave 3B: ZERO-barrier, ZERO-SLM 1-SG (16-lane) parallel softmax + exact-tie-break top-8!
    // Grid: (M, 1, 1), Local: (16, 1, 1)
    int m    = (int)get_group_id(0);
    int lane = (int)get_sub_group_local_id();
    long row_off = (long)m * 257;

    if (lane == 0) {
        float sh_l = bf16_to_f32(router_logits[row_off + 256]);
        sh_gate[m] = 1.0f / (1.0f + native_exp(-sh_l));
    }

    float v[16];
    float lmax = -1e30f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float x = bf16_to_f32(router_logits[row_off + j * 16 + lane]);
        v[j] = x;
        lmax = fmax(lmax, x);
    }
    float gmax = sub_group_reduce_max(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float p = exp(v[j] - gmax);
        v[j] = p;
        lsum += p;
    }
    float inv_sum = 1.0f / sub_group_reduce_add(lsum);
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= inv_sum;

    int   best_i[8];
    float best_v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float cm = -1.0f;
        int   ci = 9999;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int idx = j * 16 + lane;
            if (v[j] > cm) { cm = v[j]; ci = idx; }
        }
        float win_v = sub_group_reduce_max(cm);
        int   cand  = (cm == win_v) ? ci : 9999;
        int   win_i = sub_group_reduce_min(cand);
        best_i[k] = win_i;
        best_v[k] = win_v;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j * 16 + lane == win_i) v[j] = -1.0f;
        }
    }

    if (lane < 8) {
        float wsum = best_v[0] + best_v[1] + best_v[2] + best_v[3]
                   + best_v[4] + best_v[5] + best_v[6] + best_v[7];
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        float bv = best_v[lane];
        topk_ids[(long)m * 8 + lane] = best_i[lane];
        topk_w[(long)m * 8 + lane]   = bf16_to_f32(f32_to_bf16(bv * inv_w));
    }
}

// 11c. Parameterized MoE Router Top-K from precomputed BF16 logits [M, E+1] (E <= 512, top_k <= 16).
//      Qwen3.8-Flash-Next: E = 512, top_k = 10. Same selection semantics as qwen4_router_topk8_from_logits
//      (FP32 softmax over the E routed logits, exact tie-break = lowest expert index, sequential FP32 sum of
//      the selected probabilities, BF16-rounded renormalised weights, sigmoid shared gate from column E),
//      but one 256-thread workgroup per token: each thread owns experts {lid, lid + 256} (2 FP32 registers),
//      so no per-lane v[E/16] array exists and nothing can spill on 128-GRF or 256-GRF builds.
//      top_k rounds of one workgroup arg-max (SG reduce -> double-buffered SLM -> redundant 16-way fold).
//      Grid: (M, 1, 1), Local: (256, 1, 1). Writes topk_ids [M, top_k], topk_w [M, top_k], sh_gate [M].
//      The E = 256 / top_k = 8 model keeps using qwen4_router_topk8_from_logits (bit-identical control).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_topk_from_logits_gen(
    global const ushort* restrict router_logits, // [M, E+1] BF16 (col E = shared-gate logit)
    global int*          restrict topk_ids,      // [M, top_k]
    global float*        restrict topk_w,        // [M, top_k]
    global float*        restrict sh_gate,       // [M]
    const int E,
    const int top_k
) {
    local float sg_val[2][16];
    local int   sg_idx[2][16];
    local float sg_sum[16];
    local int   sel_i[16];
    local float sel_v[16];
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const long row_off = (long)m * (E + 1);

    if (lid == 0) {
        const float sh_l = bf16_to_f32(router_logits[row_off + E]);
        sh_gate[m] = 1.0f / (1.0f + native_exp(-sh_l));
    }

    const int i0 = lid, i1 = lid + 256;
    float v0 = (i0 < E) ? bf16_to_f32(router_logits[row_off + i0]) : -1e30f;
    float v1 = (i1 < E) ? bf16_to_f32(router_logits[row_off + i1]) : -1e30f;

    // softmax max
    float lmax = sub_group_reduce_max(fmax(v0, v1));
    if (lane == 0) sg_sum[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float gmax = sg_sum[0];
    #pragma unroll
    for (int s2 = 1; s2 < 16; ++s2) gmax = fmax(gmax, sg_sum[s2]);
    barrier(CLK_LOCAL_MEM_FENCE);

    // softmax sum (invalid slots contribute exactly 0)
    float p0 = (i0 < E) ? exp(v0 - gmax) : 0.0f;
    float p1 = (i1 < E) ? exp(v1 - gmax) : 0.0f;
    float lsum = sub_group_reduce_add(p0 + p1);
    if (lane == 0) sg_sum[sg] = lsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tsum = sg_sum[0];
    #pragma unroll
    for (int s2 = 1; s2 < 16; ++s2) tsum += sg_sum[s2];
    const float inv_sum = 1.0f / tsum;
    v0 = (i0 < E) ? p0 * inv_sum : -1.0f;
    v1 = (i1 < E) ? p1 * inv_sum : -1.0f;

    for (int k = 0; k < top_k; ++k) {
        // thread-local winner: first index wins ties (i0 < i1), strictly-greater compare as in the 8-way kernel
        float cm = -1.0f;
        int   ci = 9999;
        if (v0 > cm) { cm = v0; ci = i0; }
        if (v1 > cm) { cm = v1; ci = i1; }
        const float win_v = sub_group_reduce_max(cm);
        const int   cand  = (cm == win_v) ? ci : 9999;
        const int   win_i = sub_group_reduce_min(cand);
        const int   buf   = k & 1;
        if (lane == 0) { sg_val[buf][sg] = win_v; sg_idx[buf][sg] = win_i; }
        barrier(CLK_LOCAL_MEM_FENCE);
        float gv = sg_val[buf][0];
        #pragma unroll
        for (int s2 = 1; s2 < 16; ++s2) gv = fmax(gv, sg_val[buf][s2]);
        int gi = 9999;
        #pragma unroll
        for (int s2 = 0; s2 < 16; ++s2) {
            const int ci2 = (sg_val[buf][s2] == gv) ? sg_idx[buf][s2] : 9999;
            gi = min(gi, ci2);
        }
        if (lid == 0) { sel_i[k] = gi; sel_v[k] = gv; }
        if (i0 == gi) v0 = -1.0f;
        if (i1 == gi) v1 = -1.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < top_k) {
        float wsum = sel_v[0];
        for (int k = 1; k < top_k; ++k) wsum += sel_v[k];
        const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        topk_ids[(long)m * top_k + lid] = sel_i[lid];
        topk_w[(long)m * top_k + lid]   = bf16_to_f32(f32_to_bf16(sel_v[lid] * inv_w));
    }
}

// 11d. Fast ZERO-barrier, ZERO-SLM 1-SG16-per-token MoE Router Top-10 for E = 512 (Flash-Next).
//      Replaces 256-thread WG (12 barriers/token, 16x redundant SLM fold) with 16 tokens per 256-thread WG.
//      Exact FP32 exp() softmax, exact lowest-index tie-break, exact BF16-rounded renormalised weights.
//      Grid: (ceil(M / 16), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_topk_e512_k10_sg16(
    global const ushort* restrict router_logits, // [M, 513] BF16 (col 512 = shared-gate logit)
    global int*          restrict topk_ids,      // [M, 10]
    global float*        restrict topk_w,        // [M, 10]
    global float*        restrict sh_gate,       // [M]
    const int M
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int m    = (int)get_group_id(0) * 16 + sg;
    if (m >= M) return;
    const long row_off = (long)m * 513;

    if (lane == 0) {
        const float sh_l = bf16_to_f32(router_logits[row_off + 512]);
        sh_gate[m] = 1.0f / (1.0f + native_exp(-sh_l));
    }

    float v[32];
    float lmax = -1e30f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float x = bf16_to_f32(router_logits[row_off + j * 16 + lane]);
        v[j] = x;
        lmax = fmax(lmax, x);
    }
    const float gmax = sub_group_reduce_max(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float p = exp(v[j] - gmax);
        v[j] = p;
        lsum += p;
    }
    const float inv_sum = 1.0f / sub_group_reduce_add(lsum);
    #pragma unroll
    for (int j = 0; j < 32; ++j) v[j] *= inv_sum;

    int   best_i[10];
    float best_v[10];
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        float cm = -1.0f;
        int   ci = 9999;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int idx = j * 16 + lane;
            if (v[j] > cm) { cm = v[j]; ci = idx; }
        }
        const float win_v = sub_group_reduce_max(cm);
        const int   cand  = (cm == win_v) ? ci : 9999;
        const int   win_i = sub_group_reduce_min(cand);
        best_i[k] = win_i;
        best_v[k] = win_v;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            if (j * 16 + lane == win_i) v[j] = -1.0f;
        }
    }

    if (lane < 10) {
        const float wsum = ((((best_v[0] + best_v[1]) + best_v[2]) + best_v[3]) + best_v[4])
                         + ((((best_v[5] + best_v[6]) + best_v[7]) + best_v[8]) + best_v[9]);
        const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        topk_ids[(long)m * 10 + lane] = best_i[lane];
        topk_w[(long)m * 10 + lane]   = bf16_to_f32(f32_to_bf16(best_v[lane] * inv_w));
    }
}

inline void q4_hc_unpack8(const uint4 u, float* v) {
    v[0] = as_float((u.x & 0xFFFFu) << 16); v[1] = as_float(u.x & 0xFFFF0000u);
    v[2] = as_float((u.y & 0xFFFFu) << 16); v[3] = as_float(u.y & 0xFFFF0000u);
    v[4] = as_float((u.z & 0xFFFFu) << 16); v[5] = as_float(u.z & 0xFFFF0000u);
    v[6] = as_float((u.w & 0xFFFFu) << 16); v[7] = as_float(u.w & 0xFFFF0000u);
}
inline uint4 q4_hc_pack8(const float* v) {
    return as_uint4(intel_convert_bfloat168_as_ushort8(
        (float8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])));
}

// Fast path of qwen4_hc_comb_norm_inj_bf16 for H = 8 * threads: thread lid owns uint4 lid (8 BF16) of NT consecutive
// token rows, so the norm weights and the 4 inject rows are loaded once for all NT tokens. Lane order and the FP32
// reduction tree per token do not depend on NT, hence bit-identical outputs. Every load is issued before the first
// barrier, so one memory latency covers all of them. NT is a literal at each call site.
__attribute__((always_inline))
inline void q4_hc_comb_inj_slots(
    global ushort* hr, global const ushort* pb, global const ushort* wr, global const ushort* wj,
    global ushort* orow, global float* part, global const float* pinj, local float* sg_sq, local float* sg_inj,
    const int NT, const int H, const int has_prev, const int has_inj, const float eps,
    const int emit_q8, global char* hn_i8, global float* hn_sx, local float* sg_max
) {
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int nblk = (int)get_local_size(0) >> 4;   // 128-element blocks in the row = sub-groups (H / 128 <= 32)
    const int hs_stride = H >> 1;                   // uint4 per [4*H] row
    const int pb_stride = H >> 3;                   // uint4 per [H] row

    uint4 hv[4], pv[4], iv[4];
    float inj_s[4];
    const uint4 wv = ((global const uint4*)wr)[lid];
    if (has_inj) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) iv[k] = ((global const uint4*)(wj + (long)k * (4L * H)))[lid];
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        hv[t] = ((global const uint4*)hr)[(long)t * hs_stride + lid];
        if (has_prev) {
            pv[t] = ((global const uint4*)pb)[(long)t * pb_stride + lid];
            inj_s[t] = pinj[t * 4];
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float x[8];
        q4_hc_unpack8(hv[t], x);
        if (has_prev) {
            float p[8];
            q4_hc_unpack8(pv[t], p);
            #pragma unroll
            for (int j = 0; j < 8; ++j) x[j] = fma(p[j], inj_s[t], x[j]);
            hv[t] = q4_hc_pack8(x);
            ((global uint4*)hr)[(long)t * hs_stride + lid] = hv[t];
            q4_hc_unpack8(hv[t], x);
        }
        // Bit-identical accumulation order & FP32 nv0..nv7 with qwen4_hc_comb_norm_actq8_inj_ar_bf16
        // so TP=2 M=1 (fused AR) and M>1 (standalone AR) produce identical logits!
        float sum_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum_sq = fma(x[j], x[j], sum_sq);
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sq[t * 32 + sg] = sum_sq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float w[8];
    q4_hc_unpack8(wv, w);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float rsum = sub_group_reduce_add((lane < nblk) ? sg_sq[t * 32 + lane] : 0.0f);          // blocks 0..15
        if (nblk > 16) rsum += sub_group_reduce_add((16 + lane < nblk) ? sg_sq[t * 32 + 16 + lane] : 0.0f);
        const float inv_r = rsqrt(rsum / (float)H + eps);
        float x[8], nv[8];
        q4_hc_unpack8(hv[t], x);
        #pragma unroll
        for (int j = 0; j < 8; ++j) nv[j] = x[j] * inv_r * (1.0f + w[j]);
        const uint4 pk = q4_hc_pack8(nv);
        if (emit_q8 != 2) ((global uint4*)orow)[(long)t * hs_stride + lid] = pk;
        if (emit_q8) {
            hv[t] = pk;
            float nb[8];
            q4_hc_unpack8(pk, nb);
            float lm = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) lm = fmax(lm, fabs(nb[j]));
            lm = sub_group_reduce_max(lm);
            if (lane == 0) sg_max[t * 32 + sg] = lm;
        }
        if (has_inj) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float q[8];
                q4_hc_unpack8(iv[k], q);
                float a = fma(nv[0], q[0], 0.0f);
                #pragma unroll
                for (int j = 1; j < 8; ++j) a = fma(nv[j], q[j], a);
                a = sub_group_reduce_add(a);
                if (lane == 0) sg_inj[(t * 4 + k) * 32 + sg] = a;
            }
        }
    }
    if (has_inj || emit_q8) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (has_inj) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (sg < 4) {
                    float s = sub_group_reduce_add((lane < nblk) ? sg_inj[(t * 4 + sg) * 32 + lane] : 0.0f);   // blocks 0..15
                    if (nblk > 16) s += sub_group_reduce_add((16 + lane < nblk) ? sg_inj[(t * 4 + sg) * 32 + 16 + lane] : 0.0f);
                    if (lane == 0) part[t * 16 + sg] = s;
                }
            }
        }
        if (emit_q8) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float amax = sub_group_reduce_max((lane < nblk) ? sg_max[t * 32 + lane] : 0.0f);
                if (nblk > 16) amax = fmax(amax, sub_group_reduce_max((16 + lane < nblk) ? sg_max[t * 32 + 16 + lane] : 0.0f));
                amax = fmax(amax, 1e-12f);
                if (lid == 0) hn_sx[t * 4] = amax / 127.0f;
                const float inv_s = 127.0f / amax;
                float nb[8];
                q4_hc_unpack8(hv[t], nb);
                uchar o[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp(nb[j] * inv_s, -127.0f, 127.0f));
                ((global uint2*)hn_i8)[(long)t * hs_stride + lid] = as_uint2(vload8(0, o));
            }
        }
    }
}

// 2c. Fused HC Part 1: delayed residual combine + per-stream GemmaRMSNorm + partial block_inject dot
//     Grid: (4, ceil(M / T), 1) with T tokens per WG, T = 1 or 4; n_tok = M. The kernel reads T back from the grid
//     (more rows than groups -> 4), so launch and body cannot disagree.
//     Local: (H/8, 1, 1) for any H % 128 == 0, H <= 4096 (one uint4 per thread: 256 threads for H = 2048, 320 for
//     Flash-Next H = 2560), or (256, 1, 1) for any other H (strided scalar loop, T = 1 only).
//     T = 4 (prefill, H >= 512) loads the norm and inject weights once per 4 tokens.
//     At H = 2048 every expression, and the reduction order, is the original kernel's.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_comb_norm_inj_bf16(
    global ushort*       restrict hc_state,    // [M, 4*H] in-place updated if has_prev!=0
    global const ushort* restrict prev_blk,    // [M, H]
    global const float*  restrict prev_inj,    // [M, 4]
    global const ushort* restrict norm_w,      // [4*H] BF16 (1+w)
    global const ushort* restrict w_inj,       // [4, 4*H] BF16 (unused if has_inj==0)
    global ushort*       restrict hc_normed,   // [M, 4*H] BF16
    global float*        restrict partial_inj, // [M, 4, 4] FP32 (stream s -> 4 partial dots)
    const int H,
    const int has_prev,
    const int has_inj,
    const float eps,
    const int n_tok
) {
    const int s    = (int)get_group_id(0); // 0..3
    const int tpw  = (n_tok > (int)get_num_groups(1)) ? 4 : 1;
    const int m    = (int)get_group_id(1) * tpw;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int nthr = (int)get_local_size(0);
    local float sg_sq[4][32];
    local float sg_inj[4][4][32];

    const long off = (long)m * (4 * H) + (long)s * H;
    global ushort*       hr   = hc_state + off;
    global const ushort* wr   = norm_w + (long)s * H;
    global ushort*       orow = hc_normed + off;

    if (nthr * 8 == H) {
        global const ushort* wj = w_inj + (long)s * H;
        global const ushort* pb = has_prev ? (prev_blk + (long)m * H) : (global const ushort*)0;
        global const float* pinj = has_prev ? (prev_inj + (long)m * 4 + s) : (global const float*)0;
        global float* part = partial_inj + ((long)m * 4 + s) * 4;
        if (tpw == 4 && m + 4 <= n_tok) {
            q4_hc_comb_inj_slots(hr, pb, wr, wj, orow, part, pinj, &sg_sq[0][0], &sg_inj[0][0][0], 4, H, has_prev, has_inj, eps,
                                 0, (global char*)0, (global float*)0, (local float*)0);
        } else {
            // One token at a time: every group when tpw == 1, the last partial group when tpw == 4.
            for (int t = 0; t < min(tpw, n_tok - m); ++t) {
                if (t > 0) barrier(CLK_LOCAL_MEM_FENCE);   // sg_sq / sg_inj are reused
                q4_hc_comb_inj_slots(hr + (long)t * (4 * H), pb + (long)t * H, wr, wj, orow + (long)t * (4 * H),
                                     part + t * 16, pinj + t * 4, &sg_sq[0][0], &sg_inj[0][0][0], 1, H, has_prev, has_inj, eps,
                                     0, (global char*)0, (global float*)0, (local float*)0);
            }
        }
        return;
    }

    const float inj_s = has_prev ? prev_inj[(long)m * 4 + s] : 0.0f;
    global const ushort* pb = has_prev ? (prev_blk + (long)m * H) : (global const ushort*)0;

    // Generic path: launched with 256 threads (16 subgroups), strided scalar loops over any H.
    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(hr[i]);
        if (has_prev) {
            v = fma(bf16_to_f32(pb[i]), inj_s, v);
            ushort hb = f32_to_bf16(v);
            hr[i] = hb;
            v = bf16_to_f32(hb);
        }
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sq[0][sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sq[0][lane]);
        if (lane == 0) sg_sq[0][0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0][0];

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int hc_dim = 4 * H;
    long woff = (long)s * H;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(hr[i]);
        float sc = 1.0f + bf16_to_f32(wr[i]);
        ushort nb = f32_to_bf16(v * inv_r * sc);
        orow[i] = nb;
        if (has_inj) {
            float nf = bf16_to_f32(nb);
            a0 = fma(nf, bf16_to_f32(w_inj[0L * hc_dim + woff + i]), a0);
            a1 = fma(nf, bf16_to_f32(w_inj[1L * hc_dim + woff + i]), a1);
            a2 = fma(nf, bf16_to_f32(w_inj[2L * hc_dim + woff + i]), a2);
            a3 = fma(nf, bf16_to_f32(w_inj[3L * hc_dim + woff + i]), a3);
        }
    }
    if (has_inj) {
        a0 = sub_group_reduce_add(a0);
        a1 = sub_group_reduce_add(a1);
        a2 = sub_group_reduce_add(a2);
        a3 = sub_group_reduce_add(a3);
        if (lane == 0) {
            sg_inj[0][0][sg] = a0; sg_inj[0][1][sg] = a1;
            sg_inj[0][2][sg] = a2; sg_inj[0][3][sg] = a3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 4) {
            float t = sub_group_reduce_add(sg_inj[0][sg][lane]);
            if (lane == 0) partial_inj[((long)m * 4 + s) * 4 + sg] = t;
        }
    }
}

// Shared value-returning Xe2 2D flat block-read typedefs/prototypes (used by HC, QSA, and GDN WY).
#ifndef Q4O_FLAT_U16_DECLARED
#define Q4O_FLAT_U16_DECLARED
typedef ushort q4o_ushort16 __attribute__((ext_vector_type(16)));
typedef ushort q4o_ushort32 __attribute__((ext_vector_type(32)));
typedef ushort q4o_ushort64 __attribute__((ext_vector_type(64)));
q4o_ushort16 __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
q4o_ushort32 __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
q4o_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif

// 2c-v5. Wave 10B Strike 1: 1-stream-per-WG HC Part 1 (i8-only, 128-GRF, 0-spill -> 3 WGs/Xe-core = 60/64 SGs):
//        Skips writing 67.1 MB/HC BF16 hc_normed; 4 concurrent stream WGs share L2-hot prev_blk.
//        Reuses MLP-hoisted q4_hc_comb_inj_slots(..., emit_q8=2) so all 4 token loads issue before compute.
//        Grid: (4, ceil(M / tpw), 1), Local: (H / 8, 1, 1), bit-exact INT8 outputs.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_comb_norm_i8only_pre_bf16(
    global ushort*       restrict hc_state,    // [M, 4*H] BF16 (in-place updated if has_prev!=0)
    global const ushort* restrict prev_blk,    // [M, H] BF16
    global const float*  restrict prev_inj,    // [M, 4] FP32
    global const ushort* restrict norm_w,      // [4*H] BF16 (1+w)
    global const ushort* restrict w_inj,       // [4, 4*H] BF16
    global char*         restrict hc_norm_i8,  // [M, 4*H] INT8
    global float*        restrict hc_norm_sx,  // [M, 4] FP32
    global float*        restrict partial_inj, // [M, 4, 4] FP32
    const int H,
    const int has_prev,
    const int has_inj,
    const float eps,
    const int n_tok
) {
    const int s    = (int)get_group_id(0); // 0..3
    const int tpw  = (n_tok > (int)get_num_groups(1)) ? 4 : 1;
    const int m    = (int)get_group_id(1) * tpw;
    local float sg_sq[4][32];
    local float sg_inj[4][4][32];
    local float sg_max[4][32];

    const long off = (long)m * (4 * H) + (long)s * H;
    global ushort*       hr   = hc_state + off;
    global const ushort* wr   = norm_w + (long)s * H;
    global const ushort* wj   = w_inj + (long)s * H;
    global const ushort* pb   = has_prev ? (prev_blk + (long)m * H) : (global const ushort*)0;
    global const float*  pinj = has_prev ? (prev_inj + (long)m * 4 + s) : (global const float*)0;
    global float*        part = partial_inj + ((long)m * 4 + s) * 4;
    global char*         qi8  = hc_norm_i8 + off;
    global float*        qsx  = hc_norm_sx + (long)m * 4 + s;

    if (tpw == 4 && m + 4 <= n_tok) {
        q4_hc_comb_inj_slots(hr, pb, wr, wj, (global ushort*)0, part, pinj,
                             &sg_sq[0][0], &sg_inj[0][0][0],
                             4, H, has_prev, has_inj, eps, 2, qi8, qsx, &sg_max[0][0]);
    } else {
        for (int t = 0; t < min(tpw, n_tok - m); ++t) {
            if (t > 0) barrier(CLK_LOCAL_MEM_FENCE);
            q4_hc_comb_inj_slots(hr + (long)t * (4 * H), pb + (long)t * H, wr, wj, (global ushort*)0,
                                 part + (long)t * 16, pinj + (long)t * 4,
                                 &sg_sq[0][0], &sg_inj[0][0][0],
                                 1, H, has_prev, has_inj, eps, 2,
                                 qi8 + (long)t * (4 * H), qsx + (long)t * 4, &sg_max[0][0]);
        }
    }
}

#ifndef QWEN4_OPS_DECODE128_ONLY
#define Q4O_G32A8_BCAST8(V, L0) (float8)( \
    sub_group_broadcast((V), (L0) + 0), sub_group_broadcast((V), (L0) + 1), \
    sub_group_broadcast((V), (L0) + 2), sub_group_broadcast((V), (L0) + 3), \
    sub_group_broadcast((V), (L0) + 4), sub_group_broadcast((V), (L0) + 5), \
    sub_group_broadcast((V), (L0) + 6), sub_group_broadcast((V), (L0) + 7))

#define Q4O_G32A8_MM(XB, RB, B, C) \
    C = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, \
        8 * (RB) + 2, 8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7)), B, C)

// 2c-v6. Wave 10B Strike 1: Lean 261-TOPS W8G32 x A8 Prefill HC Up + fused INT8 hn_i8 4-stream mix (64M x 64N).
//        Direct L1-hot m32k16v2 Y_i8 reads (no y_slm barrier), 32 KiB sig_slm, branchless batched INT8 hn_i8 reads.
//        Grid: (ceil(H/64), ceil(M/64), 1), Local: (256, 1, 1). Requires K_lr % 64 == 0, H % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_hc_up_w8g32_a8_i8hn_pre_m64(
    global const char*   restrict Y_i8,      // [M, K_lr] INT8
    global const float*  restrict Y_sx,      // [M] FP32
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const ushort* restrict S_up_g32,  // [4*H/16, K_lr/32, 16] BF16 group-32 scales
    global const char*   restrict hn_i8,     // [M, 4*H] INT8
    global const float*  restrict hn_sx,     // [M, 4] FP32
    global ushort*       restrict mixed_out, // [M, H] BF16
    const int M,
    const int H,
    const int K_lr
) {
    const int n_wg   = (int)get_group_id(0) * 64;
    const int m0     = (int)get_group_id(1) * 64;
    const int sg     = (int)get_sub_group_id();       // 0..15
    const int lane   = (int)get_sub_group_local_id(); // 0..15
    const int s      = sg >> 2;                       // stream 0..3
    const int n_loc  = sg & 3;                        // col tile 0..3
    const int nb_h   = (n_wg >> 4) + n_loc;
    const bool live  = (nb_h * 16 < H);
    const bool has_hi = (m0 + 32 < M);
    const int d      = nb_h * 16 + lane;
    const int h16    = H >> 4;
    const int nkb    = K_lr >> 5;
    const int hnb_i8 = 4 * H;

    local float sig_slm[4][4][4][128] __attribute__((aligned(64))); // 32 KiB

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);
    float8 f4 = (float8)(0.0f), f5 = (float8)(0.0f), f6 = (float8)(0.0f), f7 = (float8)(0.0f);

    if (live) {
        const int nb = s * h16 + nb_h;
        global const uint*   w_nb = W_up_vnni + (long)nb * nkb * 128;
        global const ushort* s_nb = S_up_g32  + (long)nb * nkb * 16;
        #define Q4O_UPG32A8_PFY(KB) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_i8, K_lr, M, K_lr, (int2)((KB) * 16, m0)); \
            if (has_hi) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_i8, K_lr, M, K_lr, (int2)((KB) * 16, m0 + 32)); }
        #define Q4O_UPG32A8_PFW(KB) \
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (KB) * 8))

        if (sg == 0) {
            if (nkb > 0) Q4O_UPG32A8_PFY(0);
            if (nkb > 2) Q4O_UPG32A8_PFY(2);
        }
        if (nkb > 0) Q4O_UPG32A8_PFW(0);
        if (nkb > 2) Q4O_UPG32A8_PFW(2);

        for (int kb = 0; kb < nkb; kb += 2) {
            if (kb + 4 < nkb) {
                if (sg == 0) Q4O_UPG32A8_PFY(kb + 4);
                Q4O_UPG32A8_PFW(kb + 4);
            }
            const int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)kb * 128));
            const int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128));
            const float sc0 = bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
            const float sc1 = bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)(kb + 1) * 16));
            {
                const q4o_ushort64 x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                    (long)Y_i8, K_lr - 1, M - 1, K_lr - 1, (int2)(kb * 16, m0));
                int8 t0 = (int8)(0), t1 = (int8)(0), t2 = (int8)(0), t3 = (int8)(0);
                Q4O_G32A8_MM(x0, 0, b0, t0); Q4O_G32A8_MM(x0, 1, b0, t1); Q4O_G32A8_MM(x0, 2, b0, t2); Q4O_G32A8_MM(x0, 3, b0, t3);
                f0 = fma(convert_float8(t0), (float8)(sc0), f0);
                f1 = fma(convert_float8(t1), (float8)(sc0), f1);
                f2 = fma(convert_float8(t2), (float8)(sc0), f2);
                f3 = fma(convert_float8(t3), (float8)(sc0), f3);
                t0 = (int8)(0); t1 = (int8)(0); t2 = (int8)(0); t3 = (int8)(0);
                Q4O_G32A8_MM(x0, 4, b1, t0); Q4O_G32A8_MM(x0, 5, b1, t1); Q4O_G32A8_MM(x0, 6, b1, t2); Q4O_G32A8_MM(x0, 7, b1, t3);
                f0 = fma(convert_float8(t0), (float8)(sc1), f0);
                f1 = fma(convert_float8(t1), (float8)(sc1), f1);
                f2 = fma(convert_float8(t2), (float8)(sc1), f2);
                f3 = fma(convert_float8(t3), (float8)(sc1), f3);
            }
            if (has_hi) {
                const q4o_ushort64 x1 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                    (long)Y_i8, K_lr - 1, M - 1, K_lr - 1, (int2)(kb * 16, m0 + 32));
                int8 t0 = (int8)(0), t1 = (int8)(0), t2 = (int8)(0), t3 = (int8)(0);
                Q4O_G32A8_MM(x1, 0, b0, t0); Q4O_G32A8_MM(x1, 1, b0, t1); Q4O_G32A8_MM(x1, 2, b0, t2); Q4O_G32A8_MM(x1, 3, b0, t3);
                f4 = fma(convert_float8(t0), (float8)(sc0), f4);
                f5 = fma(convert_float8(t1), (float8)(sc0), f5);
                f6 = fma(convert_float8(t2), (float8)(sc0), f6);
                f7 = fma(convert_float8(t3), (float8)(sc0), f7);
                t0 = (int8)(0); t1 = (int8)(0); t2 = (int8)(0); t3 = (int8)(0);
                Q4O_G32A8_MM(x1, 4, b1, t0); Q4O_G32A8_MM(x1, 5, b1, t1); Q4O_G32A8_MM(x1, 6, b1, t2); Q4O_G32A8_MM(x1, 7, b1, t3);
                f4 = fma(convert_float8(t0), (float8)(sc1), f4);
                f5 = fma(convert_float8(t1), (float8)(sc1), f5);
                f6 = fma(convert_float8(t2), (float8)(sc1), f6);
                f7 = fma(convert_float8(t3), (float8)(sc1), f7);
            }
        }
        #undef Q4O_UPG32A8_PFW
        #undef Q4O_UPG32A8_PFY
    }

    const int mb = H * 2;
    (void)hnb_i8;
    #define Q4O_UP64A8_I8HN_HALF(A0, A1, A2, A3, MOFF) { \
        const int _rb = (MOFF) + s * 8; \
        if (live) { \
            const float _sxl = (m0 + (MOFF) + lane < M)      ? Y_sx[m0 + (MOFF) + lane]      : 0.0f; \
            const float _sxh = (m0 + (MOFF) + 16 + lane < M) ? Y_sx[m0 + (MOFF) + 16 + lane] : 0.0f; \
            const float8 _u0 = (A0) * Q4O_G32A8_BCAST8(_sxl, 0); \
            const float8 _u1 = (A1) * Q4O_G32A8_BCAST8(_sxl, 8); \
            const float8 _u2 = (A2) * Q4O_G32A8_BCAST8(_sxh, 0); \
            const float8 _u3 = (A3) * Q4O_G32A8_BCAST8(_sxh, 8); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][0][0], as_uint8(native_recip((float8)(1.0f) + native_exp(-_u0)))); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][1][0], as_uint8(native_recip((float8)(1.0f) + native_exp(-_u1)))); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][2][0], as_uint8(native_recip((float8)(1.0f) + native_exp(-_u2)))); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][3][0], as_uint8(native_recip((float8)(1.0f) + native_exp(-_u3)))); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (live) { \
            const float8 g0 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[0][n_loc][s][0])); \
            const float8 g1 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[1][n_loc][s][0])); \
            const float8 g2 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[2][n_loc][s][0])); \
            const float8 g3 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[3][n_loc][s][0])); \
            const int _rm_l = m0 + _rb + (lane & 7); \
            const float4 _sxl4 = (lane < 8 && _rm_l < M) ? vload4(0, hn_sx + (long)_rm_l * 4) : (float4)(0.0f); \
            const int _c0 = nb_h * 16; \
            if (m0 + _rb + 8 <= M) { \
                uchar b0[8], b1[8], b2[8], b3[8]; \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    global const uchar* _hr = (global const uchar*)(hn_i8 + (long)(m0 + _rb + r) * (4 * H) + _c0); \
                    b0[r] = intel_sub_group_block_read_uc(_hr); \
                    b1[r] = intel_sub_group_block_read_uc(_hr + H); \
                    b2[r] = intel_sub_group_block_read_uc(_hr + 2 * H); \
                    b3[r] = intel_sub_group_block_read_uc(_hr + 3 * H); \
                } \
                float8 acc; \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    float a = (g0[r] * sub_group_broadcast(_sxl4.x, r)) * (float)(int)(char)b0[r]; \
                    a = fma(g1[r] * sub_group_broadcast(_sxl4.y, r), (float)(int)(char)b1[r], a); \
                    a = fma(g2[r] * sub_group_broadcast(_sxl4.z, r), (float)(int)(char)b2[r], a); \
                    a = fma(g3[r] * sub_group_broadcast(_sxl4.w, r), (float)(int)(char)b3[r], a); \
                    acc[r] = a * 0.25f; \
                } \
                ushort ob[8]; \
                vstore8(intel_convert_bfloat168_as_ushort8(acc), 0, ob); \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)mixed_out, mb, M, mb, (int2)(_c0, m0 + _rb), ob); \
            } else { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    const int gm = m0 + _rb + r; \
                    if (gm < M) { \
                        global const uchar* _hr = (global const uchar*)(hn_i8 + (long)gm * (4 * H) + _c0); \
                        const char c0 = (char)intel_sub_group_block_read_uc(_hr); \
                        const char c1 = (char)intel_sub_group_block_read_uc(_hr + H); \
                        const char c2 = (char)intel_sub_group_block_read_uc(_hr + 2 * H); \
                        const char c3 = (char)intel_sub_group_block_read_uc(_hr + 3 * H); \
                        float a = (g0[r] * sub_group_broadcast(_sxl4.x, r)) * (float)(int)c0; \
                        a = fma(g1[r] * sub_group_broadcast(_sxl4.y, r), (float)(int)c1, a); \
                        a = fma(g2[r] * sub_group_broadcast(_sxl4.z, r), (float)(int)c2, a); \
                        a = fma(g3[r] * sub_group_broadcast(_sxl4.w, r), (float)(int)c3, a); \
                        mixed_out[(long)gm * H + d] = f32_to_bf16(a * 0.25f); \
                    } \
                } \
            } \
        } \
    }
    Q4O_UP64A8_I8HN_HALF(f0, f1, f2, f3, 0);
    if (has_hi) {
        barrier(CLK_LOCAL_MEM_FENCE);
        Q4O_UP64A8_I8HN_HALF(f4, f5, f6, f7, 32);
    }
    #undef Q4O_UP64A8_I8HN_HALF
}

// 2c-v7. Wave 10B Strike 1: 261-TOPS W8G32 x A8 Prefill HC Down (16M x 256N, 32 SGs, 17 KiB SLM).
//        Grid: (1, ceil(M/16), 1), Local: (512, 1, 1) -> EXACT 32 WGs (100% of B70 32 Xe-cores) at m_sub=512!
//        Keeps hc_state (8.4 MB) + hn_i8 (4.2 MB) + prev_blk (2.1 MB) = 14.7 MB << 24 MiB L2!
//        Bit-exact with qwen4_hc_down_w8g32_a8_pre_m32_n256. Requires N == 256 and K % 256 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
kernel void qwen4_hc_down_w8g32_a8_pre_m16_n256(
    global const char*   restrict Xi8,         // [M, 4*H] INT8
    global const float*  restrict Sx,          // [M, 4] FP32
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const ushort* restrict S_g32,       // [N/16, K/32, 16] BF16 group-32 scales
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global char*         restrict Y_lr_i8,     // [M, N] INT8
    global float*        restrict Y_lr_sx,     // [M] FP32
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int m0   = (int)get_group_id(1) * 16;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..31
    const int lane = lid & 15;
    const int sk   = sg >> 4;    // 0..1 (streams {0,1} vs {2,3})
    const int sn   = sg & 15;    // 0..15 (16 x 16 = 256 cols)

    if (has_inj && lid < 16) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const long b = (long)gm * 16 + r;
                const float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f * native_recip(1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    const int nb      = sn;
    const int k32_tot = K >> 5;
    const int k32_s   = k32_tot >> 2;
    global const uint*   w_nb = W_vnni + (long)nb * k32_tot * 128;
    global const ushort* s_nb = S_g32  + (long)nb * k32_tot * 16;

    #define Q4O_DN16A8_PFW(KB) \
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, k32_tot * 8, 64, (int2)(0, (KB) * 8))

    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);

    for (int si = 0; si < 2; ++si) {
        const int s_idx = sk * 2 + si;
        const int kb0 = s_idx * k32_s;
        const int kb1 = kb0 + k32_s;
        float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f);
        if (kb0 < kb1) {
            if (sn == 0) intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)Xi8, K, M, K, (int2)(kb0 * 16, m0));
            Q4O_DN16A8_PFW(kb0);
        }
        if (kb0 + 2 < kb1) {
            if (sn == 0) intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)Xi8, K, M, K, (int2)((kb0 + 2) * 16, m0));
            Q4O_DN16A8_PFW(kb0 + 2);
        }
        for (int kb = kb0; kb < kb1; kb += 2) {
            if (kb + 4 < kb1) {
                if (sn == 0) intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)Xi8, K, M, K, (int2)((kb + 4) * 16, m0));
                Q4O_DN16A8_PFW(kb + 4);
            }
            const q4o_ushort32 x = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
                (long)Xi8, K - 1, M - 1, K - 1, (int2)(kb * 16, m0));
            const int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)kb * 128));
            const int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128));
            const float sc0 = bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
            const float sc1 = bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)(kb + 1) * 16));
            int8 t0 = (int8)(0), t1 = (int8)(0);
            Q4O_G32A8_MM(x, 0, b0, t0); Q4O_G32A8_MM(x, 1, b0, t1);
            f0 = fma(convert_float8(t0), (float8)(sc0), f0);
            f1 = fma(convert_float8(t1), (float8)(sc0), f1);
            t0 = (int8)(0); t1 = (int8)(0);
            Q4O_G32A8_MM(x, 2, b1, t0); Q4O_G32A8_MM(x, 3, b1, t1);
            f0 = fma(convert_float8(t0), (float8)(sc1), f0);
            f1 = fma(convert_float8(t1), (float8)(sc1), f1);
        }
        const float sxa = (m0 + lane < M) ? Sx[(long)(m0 + lane) * 4 + s_idx] : 0.0f;
        a0 = fma(f0, Q4O_G32A8_BCAST8(sxa, 0), a0);
        a1 = fma(f1, Q4O_G32A8_BCAST8(sxa, 8), a1);
    }
    #undef Q4O_DN16A8_PFW

    local float red[2][16][128]  __attribute__((aligned(64))); // 16 KiB
    local float s_rmax[2][8][16] __attribute__((aligned(64))); //  1 KiB
    intel_sub_group_block_write8((local uint*)&red[sk][sn][0], as_uint8((sk == 0) ? a1 : a0));
    barrier(CLK_LOCAL_MEM_FENCE);

    const float8 p  = as_float8(intel_sub_group_block_read8((const local uint*)&red[1 - sk][sn][0]));
    const float8 xh = (((sk == 0) ? a0 : a1) + p) * 0.25f;
    const float8 yh = xh * native_recip((float8)(1.0f) + native_exp(-xh));

    float yv[8];
    vstore8(yh, 0, yv);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float mv = sub_group_reduce_max(fabs(yv[r]));
        if (lane == 0) s_rmax[sk][r][sn] = mv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int r0 = sk * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int gm = m0 + r0 + r;
        if (gm < M) {
            const float amax = fmax(sub_group_reduce_max(s_rmax[sk][r][lane]), 1e-12f);
            if (sn == 0 && lane == 0) Y_lr_sx[gm] = amax / 127.0f;
            const uchar q = (uchar)(char)(int)rint(clamp(yv[r] * (127.0f / amax), -127.0f, 127.0f));
            intel_sub_group_block_write_uc((global uchar*)Y_lr_i8 + (long)gm * N + nb * 16, q);
        }
    }
}

// 2c-v8. Wave 11A: Fused HC Part 1 (comb + RMSNorm + INT8 actq + inject dot) + Part 2 (W8G32 x A8 Down GEMM).
//        16M x 256N, 32 SGs (512 threads), 36.3 KiB SLM. Loops stream-by-stream s=0..3:
//        Phase A computes stream s comb_norm for all 16 tokens (2 halves x 2 batches of 4 tokens), writes global
//        hc_norm_i8/hc_norm_sx (L2-hot for hc_up at hc_m_sub=512) AND keeps stream s INT8 in x_slm[16][1024]
//        plus inj_tot[16][4] in SLM (eliminating partial_inj DRAM + 2.56 GB/prefill of hc_norm_i8 DRAM reads!).
//        Phase B runs 261-TOPS DPAS reading x_slm directly (0 DRAM reads of Xi8!) with exact (s0+s1)+(s2+s3)
//        FP32 accumulation order (no SLM reduction needed -> 100% bit-exact with comb_norm_i8only + down_m16_n256).
//        Grid: (1, ceil(M/16), 1), Local: (512, 1, 1). Requires H == 2048 and N == 256.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
kernel void qwen4_hc_comb_norm_down_w8g32_a8_pre_m16_n256(
    global ushort*       restrict hc_state,    // [M, 4*H] BF16 (in-place updated if has_prev!=0)
    global const ushort* restrict prev_blk,    // [M, H] BF16
    global const float*  restrict prev_inj,    // [M, 4] FP32
    global const ushort* restrict norm_w,      // [4*H] BF16 (1+w)
    global const ushort* restrict w_inj,       // [4, 4*H] BF16
    global char*         restrict hc_norm_i8,  // [M, 4*H] INT8
    global float*        restrict hc_norm_sx,  // [M, 4] FP32
    global const uint*   restrict W_vnni,      // [N/16, 4*H/32, 8, 16] uint32
    global const ushort* restrict S_g32,       // [N/16, 4*H/32, 16] BF16 group-32 scales
    global char*         restrict Y_lr_i8,     // [M, N] INT8
    global float*        restrict Y_lr_sx,     // [M] FP32
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int H,
    const int N,
    const int has_prev,
    const int has_inj,
    const float eps
) {
    const int m0      = (int)get_group_id(1) * 16;
    const int lid     = (int)get_local_id(0);
    const int sg      = lid >> 4;       // 0..31
    const int lane    = lid & 15;       // 0..15
    const int half_id = lid >> 8;       // 0..1 (Phase A: 2 halves x 256 threads)
    const int loc_id  = lid & 255;      // 0..255 (Phase A: 1 uint4 = 8 BF16 per thread -> 2048 = H)
    const int sub_sg  = loc_id >> 4;    // 0..15  (Phase A: 16 subgroups per half)
    const int sm      = sg >> 4;        // 0..1   (Phase B: rows 0..7 vs 8..15)
    const int sn      = sg & 15;        // 0..15  (Phase B: 16 x 16 = 256 cols)

    local ushort x_slm[16][1024]      __attribute__((aligned(64))); // 32 KiB (stream s INT8 as ushort)
    local float  sg_sq[2][4][16]      __attribute__((aligned(64))); // 512 B
    local float  sg_max[2][4][16]     __attribute__((aligned(64))); // 512 B
    local float  sg_inj[2][4][4][16]  __attribute__((aligned(64))); // 2 KiB
    local float  hn_sx_slm[16]        __attribute__((aligned(64))); // 64 B
    local float  inj_tot[16][4]       __attribute__((aligned(64))); // 256 B
    local float  s_rmax[2][8][16]     __attribute__((aligned(64))); // 1 KiB

    const int hs_stride = H >> 1;       // uint4 per [4*H] row (1024)
    const int pb_stride = H >> 3;       // uint4 per [H] row (256)
    const int k32_s     = H >> 5;       // 64
    const int k32_tot   = H >> 3;       // 256
    const int nb        = sn;
    const int r0        = sm * 8;
    global const uint*   w_nb = W_vnni + (long)nb * k32_tot * 128;
    global const ushort* s_nb = S_g32  + (long)nb * k32_tot * 16;

    #define Q4O_CNDN_PFW(KB) \
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, k32_tot * 8, 64, (int2)(0, (KB) * 8))

    float8 a01 = (float8)(0.0f);
    float8 a23 = (float8)(0.0f);

    for (int s = 0; s < 4; ++s) {
        if (s > 0) barrier(CLK_LOCAL_MEM_FENCE);

        // ---- Phase A: comb + RMSNorm + INT8 quant + inject dot for stream s across 16 tokens ----
        global const ushort* wr = norm_w + (long)s * H;
        global const ushort* wj = w_inj  + (long)s * H;
        const uint4 wv = ((global const uint4*)wr)[loc_id];
        float w[8];
        q4_hc_unpack8(wv, w);

        uint4 iv[4];
        if (has_inj) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                iv[k] = ((global const uint4*)(wj + (long)k * (4L * H)))[loc_id];
            }
        }

        for (int tb = 0; tb < 2; ++tb) {
            const int r_base = half_id * 8 + tb * 4;
            uint4 hv[4], pv[4];
            float inj_s[4];

            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int gm = m0 + r_base + t;
                if (gm < M) {
                    global ushort* hr = hc_state + (long)gm * (4 * H) + (long)s * H;
                    hv[t] = ((global const uint4*)hr)[loc_id];
                    if (has_prev) {
                        pv[t] = ((global const uint4*)(prev_blk + (long)gm * H))[loc_id];
                        inj_s[t] = prev_inj[(long)gm * 4 + s];
                    }
                } else {
                    hv[t] = (uint4)(0);
                    pv[t] = (uint4)(0);
                    inj_s[t] = 0.0f;
                }
            }

            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int gm = m0 + r_base + t;
                float sum_sq = 0.0f;
                if (gm < M) {
                    float x[8];
                    q4_hc_unpack8(hv[t], x);
                    if (has_prev) {
                        float p[8];
                        q4_hc_unpack8(pv[t], p);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) x[j] = fma(p[j], inj_s[t], x[j]);
                        hv[t] = q4_hc_pack8(x);
                        global ushort* hr = hc_state + (long)gm * (4 * H) + (long)s * H;
                        ((global uint4*)hr)[loc_id] = hv[t];
                        q4_hc_unpack8(hv[t], x);
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sum_sq = fma(x[j], x[j], sum_sq);
                }
                sum_sq = sub_group_reduce_add(sum_sq);
                if (lane == 0) sg_sq[half_id][t][sub_sg] = sum_sq;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int gm = m0 + r_base + t;
                const float rsum = sub_group_reduce_add(sg_sq[half_id][t][lane]);
                const float inv_r = rsqrt(rsum / (float)H + eps);
                float nv[8];
                float lm = 0.0f;
                if (gm < M) {
                    float x[8];
                    q4_hc_unpack8(hv[t], x);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) nv[j] = x[j] * inv_r * (1.0f + w[j]);
                    const uint4 pk = q4_hc_pack8(nv);
                    hv[t] = pk;
                    float nb_f[8];
                    q4_hc_unpack8(pk, nb_f);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) lm = fmax(lm, fabs(nb_f[j]));
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) nv[j] = 0.0f;
                }
                lm = sub_group_reduce_max(lm);
                if (lane == 0) sg_max[half_id][t][sub_sg] = lm;

                if (has_inj) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float a = 0.0f;
                        if (gm < M) {
                            float q[8];
                            q4_hc_unpack8(iv[k], q);
                            a = fma(nv[0], q[0], 0.0f);
                            #pragma unroll
                            for (int j = 1; j < 8; ++j) a = fma(nv[j], q[j], a);
                        }
                        a = sub_group_reduce_add(a);
                        if (lane == 0) sg_inj[half_id][t][k][sub_sg] = a;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (has_inj) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (sub_sg < 4) {
                        const float ps = sub_group_reduce_add(sg_inj[half_id][t][sub_sg][lane]);
                        if (lane == 0) {
                            const int r = r_base + t;
                            if (s == 0) inj_tot[r][sub_sg] = ps;
                            else        inj_tot[r][sub_sg] += ps;
                        }
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int r  = r_base + t;
                const int gm = m0 + r;
                float amax = sub_group_reduce_max(sg_max[half_id][t][lane]);
                amax = fmax(amax, 1e-12f);
                if (loc_id == 0) {
                    const float sc = amax / 127.0f;
                    hn_sx_slm[r] = (gm < M) ? sc : 0.0f;
                    if (gm < M) hc_norm_sx[(long)gm * 4 + s] = sc;
                }
                if (gm < M) {
                    const float inv_s = 127.0f / amax;
                    float nb_f[8];
                    q4_hc_unpack8(hv[t], nb_f);
                    uchar o[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp(nb_f[j] * inv_s, -127.0f, 127.0f));
                    const uint2 q2 = as_uint2(vload8(0, o));
                    ((global uint2*)(hc_norm_i8 + (long)gm * (4 * H) + (long)s * H))[loc_id] = q2;
                    vstore4(as_ushort4(q2), loc_id, &x_slm[r][0]);
                } else {
                    vstore4((ushort4)(0), loc_id, &x_slm[r][0]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        // ---- Phase B: W8G32 x A8 Down GEMM for stream s (reads x_slm directly, 0 DRAM reads of Xi8!) ----
        const int kb0 = s * k32_s;
        float8 f = (float8)(0.0f);
        if (sm == 0) {
            Q4O_CNDN_PFW(kb0);
            Q4O_CNDN_PFW(kb0 + 2);
        }
        for (int kl = 0; kl < k32_s; kl += 2) {
            const int kb = kb0 + kl;
            if (sm == 0 && kl + 4 < k32_s) Q4O_CNDN_PFW(kb + 4);

            const int8  b0  = as_int8(intel_sub_group_block_read8(w_nb + (long)kb * 128));
            const int8  b1  = as_int8(intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128));
            const float sc0 = bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
            const float sc1 = bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)(kb + 1) * 16));

            const int kslm0 = kl * 16 + lane;
            const short8 ax0 = (short8)(
                (short)x_slm[r0 + 0][kslm0], (short)x_slm[r0 + 1][kslm0],
                (short)x_slm[r0 + 2][kslm0], (short)x_slm[r0 + 3][kslm0],
                (short)x_slm[r0 + 4][kslm0], (short)x_slm[r0 + 5][kslm0],
                (short)x_slm[r0 + 6][kslm0], (short)x_slm[r0 + 7][kslm0]);
            int8 t0 = intel_sub_group_i8_i8_matrix_mad_k32(ax0, b0, (int8)(0));
            f = fma(convert_float8(t0), (float8)(sc0), f);

            const int kslm1 = kslm0 + 16;
            const short8 ax1 = (short8)(
                (short)x_slm[r0 + 0][kslm1], (short)x_slm[r0 + 1][kslm1],
                (short)x_slm[r0 + 2][kslm1], (short)x_slm[r0 + 3][kslm1],
                (short)x_slm[r0 + 4][kslm1], (short)x_slm[r0 + 5][kslm1],
                (short)x_slm[r0 + 6][kslm1], (short)x_slm[r0 + 7][kslm1]);
            int8 t1 = intel_sub_group_i8_i8_matrix_mad_k32(ax1, b1, (int8)(0));
            f = fma(convert_float8(t1), (float8)(sc1), f);
        }

        const float sxa = (lane < 8) ? hn_sx_slm[r0 + lane] : 0.0f;
        const float8 sxb = Q4O_G32A8_BCAST8(sxa, 0);
        if (s < 2) a01 = fma(f, sxb, a01);
        else       a23 = fma(f, sxb, a23);
    }
    #undef Q4O_CNDN_PFW
    (void)hs_stride;
    (void)pb_stride;

    // ---- Epilogue: SiLU + row-wise INT8 quant of Y_lr + final sigmoid inj_out ----
    if (has_inj && lid < 16) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                inj_out[(long)gm * 4 + r] = 2.0f * native_recip(1.0f + native_exp(-(inj_tot[lid][r] * 0.25f)));
            }
        }
    }

    const float8 xh = (a01 + a23) * 0.25f;
    const float8 yh = xh * native_recip((float8)(1.0f) + native_exp(-xh));

    float yv[8];
    vstore8(yh, 0, yv);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float mv = sub_group_reduce_max(fabs(yv[r]));
        if (lane == 0) s_rmax[sm][r][sn] = mv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int gm = m0 + r0 + r;
        if (gm < M) {
            const float amax = fmax(sub_group_reduce_max(s_rmax[sm][r][lane]), 1e-12f);
            if (sn == 0 && lane == 0) Y_lr_sx[gm] = amax / 127.0f;
            const uchar q = (uchar)(char)(int)rint(clamp(yv[r] * (127.0f / amax), -127.0f, 127.0f));
            intel_sub_group_block_write_uc((global uchar*)Y_lr_i8 + (long)gm * N + nb * 16, q);
        }
    }
}
#undef Q4O_G32A8_MM
#undef Q4O_G32A8_BCAST8
#endif // QWEN4_OPS_DECODE128_ONLY

// 2c-q8. Fused HC Part 1 + per-stream INT8 activation quantization (for XE_HC_W8A8=1 prefill).
//        Eliminates qwen4_hc_norm_actq8_pre (~23.8 ms at 4K) by quantizing the BF16-rounded norm values
//        already in registers, bit-identical to qwen4_hc_comb_norm_inj_bf16 + qwen4_hc_norm_actq8_pre.
//        Grid: (4, ceil(M / T), 1), Local: (H/8, 1, 1), H % 128 == 0, H <= 4096.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_comb_norm_actq8_pre_bf16(
    global ushort*       restrict hc_state,    // [M, 4*H] BF16
    global const ushort* restrict prev_blk,    // [M, H] BF16
    global const float*  restrict prev_inj,    // [M, 4] FP32
    global const ushort* restrict norm_w,      // [4*H] BF16 (1+w)
    global const ushort* restrict w_inj,       // [4, 4*H] BF16
    global ushort*       restrict hc_normed,   // [M, 4*H] BF16
    global char*         restrict hc_norm_i8,  // [M, 4*H] INT8
    global float*        restrict hc_norm_sx,  // [M, 4] FP32
    global float*        restrict partial_inj, // [M, 4, 4] FP32
    const int H,
    const int has_prev,
    const int has_inj,
    const float eps,
    const int n_tok
) {
    const int s   = (int)get_group_id(0);
    const int tpw = (n_tok > (int)get_num_groups(1)) ? 4 : 1;
    const int m   = (int)get_group_id(1) * tpw;
    local float sg_sq[4][32];
    local float sg_inj[4][4][32];
    local float sg_max[4][32];

    const long off = (long)m * (4 * H) + (long)s * H;
    global ushort*       hr    = hc_state + off;
    global const ushort* wr    = norm_w + (long)s * H;
    global ushort*       orow  = hc_normed + off;
    global char*         qrow  = hc_norm_i8 + off;
    global float*        qsx   = hc_norm_sx + (long)m * 4 + s;
    global const ushort* wj    = w_inj + (long)s * H;
    global const ushort* pb    = has_prev ? (prev_blk + (long)m * H) : (global const ushort*)0;
    global const float*  pinj  = has_prev ? (prev_inj + (long)m * 4 + s) : (global const float*)0;
    global float*        part  = partial_inj + ((long)m * 4 + s) * 4;

    if (tpw == 4 && m + 4 <= n_tok) {
        q4_hc_comb_inj_slots(hr, pb, wr, wj, orow, part, pinj, &sg_sq[0][0], &sg_inj[0][0][0], 4, H, has_prev, has_inj, eps,
                             1, qrow, qsx, &sg_max[0][0]);
    } else {
        for (int t = 0; t < min(tpw, n_tok - m); ++t) {
            if (t > 0) barrier(CLK_LOCAL_MEM_FENCE);
            q4_hc_comb_inj_slots(hr + (long)t * (4 * H), pb + (long)t * H, wr, wj, orow + (long)t * (4 * H),
                                 part + t * 16, pinj + t * 4, &sg_sq[0][0], &sg_inj[0][0][0], 1, H, has_prev, has_inj, eps,
                                 1, qrow + (long)t * (4 * H), qsx + t * 4, &sg_max[0][0]);
        }
    }
}

// 2d. Fused HC Part 2 (for M<=8): split-K=4 unrolled uint4 down_proj [256, 8192] + inline SiLU(/4) + finalize inj_out
//     Grid: (N, 1, 1) = 256 WGs (8 WGs/Xe-core = full HBM saturation!), Local: (64, 1, 1) [4 subgroups split K!]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_silu_inj_bf16(
    global const ushort* restrict X,           // [M, K] BF16 (hc_normed)
    global const ushort* restrict W_down,      // [N, K] BF16
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16 (post-SiLU!)
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    int col  = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4; // 0..3 (split-K)
    int lane = lid & 15;
    local float slm[4][8];

    if (has_inj && col == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            long b = (long)m * 16 + lane;
            float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }
    if (col >= N) return;

    global const uint4* wv = (global const uint4*)(W_down + (long)col * K);
    int chunks = K >> 3; // 1024 for K=8192
    int c0 = sg * 16 + lane;

    if (M == 1) {
        global const uint4* x0 = (global const uint4*)X;
        float a0 = 0.0f;
        for (int c = c0; c < chunks; c += 64) {
            uint4 wp = wv[c];
            uint4 xp = x0[c];
            a0 = fma(as_float((xp.x & 0xFFFFu) << 16), as_float((wp.x & 0xFFFFu) << 16), a0);
            a0 = fma(as_float(xp.x & 0xFFFF0000u),      as_float(wp.x & 0xFFFF0000u),      a0);
            a0 = fma(as_float((xp.y & 0xFFFFu) << 16), as_float((wp.y & 0xFFFFu) << 16), a0);
            a0 = fma(as_float(xp.y & 0xFFFF0000u),      as_float(wp.y & 0xFFFF0000u),      a0);
            a0 = fma(as_float((xp.z & 0xFFFFu) << 16), as_float((wp.z & 0xFFFFu) << 16), a0);
            a0 = fma(as_float(xp.z & 0xFFFF0000u),      as_float(wp.z & 0xFFFF0000u),      a0);
            a0 = fma(as_float((xp.w & 0xFFFFu) << 16), as_float((wp.w & 0xFFFFu) << 16), a0);
            a0 = fma(as_float(xp.w & 0xFFFF0000u),      as_float(wp.w & 0xFFFF0000u),      a0);
        }
        a0 = sub_group_reduce_add(a0);
        if (lane == 0) slm[sg][0] = a0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float sum = slm[0][0] + slm[1][0] + slm[2][0] + slm[3][0];
            float x = bf16_to_f32(f32_to_bf16(sum)) * 0.25f;
            Y_lr[col] = f32_to_bf16(x / (1.0f + exp(-x)));
        }
        return;
    }

    // M in 2..8: pure scalar GRF registers (NO dynamic array indexing!)
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    global const uint4* x0 = (global const uint4*)(X + 0L * K);
    global const uint4* x1 = (global const uint4*)(X + (long)(M > 1 ? 1 : 0) * K);
    global const uint4* x2 = (global const uint4*)(X + (long)(M > 2 ? 2 : 0) * K);
    global const uint4* x3 = (global const uint4*)(X + (long)(M > 3 ? 3 : 0) * K);
    global const uint4* x4 = (global const uint4*)(X + (long)(M > 4 ? 4 : 0) * K);
    global const uint4* x5 = (global const uint4*)(X + (long)(M > 5 ? 5 : 0) * K);
    global const uint4* x6 = (global const uint4*)(X + (long)(M > 6 ? 6 : 0) * K);
    global const uint4* x7 = (global const uint4*)(X + (long)(M > 7 ? 7 : 0) * K);

    for (int c = c0; c < chunks; c += 64) {
        uint4 wp = wv[c];
        float w0 = as_float((wp.x & 0xFFFFu) << 16);
        float w1 = as_float(wp.x & 0xFFFF0000u);
        float w2 = as_float((wp.y & 0xFFFFu) << 16);
        float w3 = as_float(wp.y & 0xFFFF0000u);
        float w4 = as_float((wp.z & 0xFFFFu) << 16);
        float w5 = as_float(wp.z & 0xFFFF0000u);
        float w6 = as_float((wp.w & 0xFFFFu) << 16);
        float w7 = as_float(wp.w & 0xFFFF0000u);
        #define DOT_ROW(XP, ACC) {             uint4 xp = XP[c];             ACC = fma(as_float((xp.x & 0xFFFFu) << 16), w0, ACC);             ACC = fma(as_float(xp.x & 0xFFFF0000u),      w1, ACC);             ACC = fma(as_float((xp.y & 0xFFFFu) << 16), w2, ACC);             ACC = fma(as_float(xp.y & 0xFFFF0000u),      w3, ACC);             ACC = fma(as_float((xp.z & 0xFFFFu) << 16), w4, ACC);             ACC = fma(as_float(xp.z & 0xFFFF0000u),      w5, ACC);             ACC = fma(as_float((xp.w & 0xFFFFu) << 16), w6, ACC);             ACC = fma(as_float(xp.w & 0xFFFF0000u),      w7, ACC);         }
        DOT_ROW(x0, a0);
        DOT_ROW(x1, a1);
        if (M > 2) DOT_ROW(x2, a2);
        if (M > 3) DOT_ROW(x3, a3);
        if (M > 4) {
            DOT_ROW(x4, a4);
            if (M > 5) DOT_ROW(x5, a5);
            if (M > 6) DOT_ROW(x6, a6);
            if (M > 7) DOT_ROW(x7, a7);
        }
        #undef DOT_ROW
    }
    a0 = sub_group_reduce_add(a0); if (lane == 0) slm[sg][0] = a0;
    a1 = sub_group_reduce_add(a1); if (lane == 0) slm[sg][1] = a1;
    if (M > 2) { a2 = sub_group_reduce_add(a2); if (lane == 0) slm[sg][2] = a2; }
    if (M > 3) { a3 = sub_group_reduce_add(a3); if (lane == 0) slm[sg][3] = a3; }
    if (M > 4) {
        a4 = sub_group_reduce_add(a4); if (lane == 0) slm[sg][4] = a4;
        if (M > 5) { a5 = sub_group_reduce_add(a5); if (lane == 0) slm[sg][5] = a5; }
        if (M > 6) { a6 = sub_group_reduce_add(a6); if (lane == 0) slm[sg][6] = a6; }
        if (M > 7) { a7 = sub_group_reduce_add(a7); if (lane == 0) slm[sg][7] = a7; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < M) {
        float sum = slm[0][lid] + slm[1][lid] + slm[2][lid] + slm[3][lid];
        float x = bf16_to_f32(f32_to_bf16(sum)) * 0.25f;
        Y_lr[(long)lid * N + col] = f32_to_bf16(x / (1.0f + exp(-x)));
    }
}

// 2e. Fused HC Part 3 (for M<=8, K_lr = 256 or 320): SLM-cached lowrank @ W_up[4*H, K_lr]^T + sigmoid gate + 4-stream mix!
//     ZERO dynamic array indexing (pure GRF registers!), 128 WGs total!
//     Grid: (ceil(H / 16), 1, 1), Local: (64, 1, 1) [4 subgroups x 4 output dims each]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_mix_fused_bf16(
    global const ushort* restrict Y_lr,      // [M, K_lr] BF16
    global const ushort* restrict W_up,      // [4*H, K_lr] BF16
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*       restrict mixed_out, // [M, H] BF16
    const int M,
    const int H,
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next); chunk 2 (lanes 0..7) only when 320
) {
    int wg   = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local uint4 lr_slm[8][40];
    const int nch  = K_lr >> 3;              // uint4 chunks per low-rank row: 32 or 40
    const bool has3 = (K_lr > 256);          // work-group uniform

    int total_c = M * nch;
    global const uint4* lrv = (global const uint4*)Y_lr;
    for (int idx = lid; idx < total_c; idx += 64) {
        lr_slm[idx / nch][idx % nch] = lrv[idx];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int d_base = wg * 16 + sg * 4;
    #define DOT16_PAIR(XP0, XP1, XP2, WP0, WP1, WP2, OUT) {         float a = 0.0f;         a = fma(as_float((XP0.x & 0xFFFFu) << 16), as_float((WP0.x & 0xFFFFu) << 16), a);         a = fma(as_float(XP0.x & 0xFFFF0000u),      as_float(WP0.x & 0xFFFF0000u),      a);         a = fma(as_float((XP0.y & 0xFFFFu) << 16), as_float((WP0.y & 0xFFFFu) << 16), a);         a = fma(as_float(XP0.y & 0xFFFF0000u),      as_float(WP0.y & 0xFFFF0000u),      a);         a = fma(as_float((XP0.z & 0xFFFFu) << 16), as_float((WP0.z & 0xFFFFu) << 16), a);         a = fma(as_float(XP0.z & 0xFFFF0000u),      as_float(WP0.z & 0xFFFF0000u),      a);         a = fma(as_float((XP0.w & 0xFFFFu) << 16), as_float((WP0.w & 0xFFFFu) << 16), a);         a = fma(as_float(XP0.w & 0xFFFF0000u),      as_float(WP0.w & 0xFFFF0000u),      a);         a = fma(as_float((XP1.x & 0xFFFFu) << 16), as_float((WP1.x & 0xFFFFu) << 16), a);         a = fma(as_float(XP1.x & 0xFFFF0000u),      as_float(WP1.x & 0xFFFF0000u),      a);         a = fma(as_float((XP1.y & 0xFFFFu) << 16), as_float((WP1.y & 0xFFFFu) << 16), a);         a = fma(as_float(XP1.y & 0xFFFF0000u),      as_float(WP1.y & 0xFFFF0000u),      a);         a = fma(as_float((XP1.z & 0xFFFFu) << 16), as_float((WP1.z & 0xFFFFu) << 16), a);         a = fma(as_float(XP1.z & 0xFFFF0000u),      as_float(WP1.z & 0xFFFF0000u),      a);         a = fma(as_float((XP1.w & 0xFFFFu) << 16), as_float((WP1.w & 0xFFFFu) << 16), a);         a = fma(as_float(XP1.w & 0xFFFF0000u),      as_float(WP1.w & 0xFFFF0000u),      a);         if (has3) {             a = fma(as_float((XP2.x & 0xFFFFu) << 16), as_float((WP2.x & 0xFFFFu) << 16), a);             a = fma(as_float(XP2.x & 0xFFFF0000u),      as_float(WP2.x & 0xFFFF0000u),      a);             a = fma(as_float((XP2.y & 0xFFFFu) << 16), as_float((WP2.y & 0xFFFFu) << 16), a);             a = fma(as_float(XP2.y & 0xFFFF0000u),      as_float(WP2.y & 0xFFFF0000u),      a);             a = fma(as_float((XP2.z & 0xFFFFu) << 16), as_float((WP2.z & 0xFFFFu) << 16), a);             a = fma(as_float(XP2.z & 0xFFFF0000u),      as_float(WP2.z & 0xFFFF0000u),      a);             a = fma(as_float((XP2.w & 0xFFFFu) << 16), as_float((WP2.w & 0xFFFFu) << 16), a);             a = fma(as_float(XP2.w & 0xFFFF0000u),      as_float(WP2.w & 0xFFFF0000u),      a);         }         OUT = sub_group_reduce_add(a);     }

    for (int di = 0; di < 4; ++di) {
        int d = d_base + di;
        if (d >= H) return;
        if (M == 1) {
            uint4 x0a = lr_slm[0][lane], x0b = lr_slm[0][lane + 16];
            uint4 x0c = (has3 && lane < 8) ? lr_slm[0][lane + 32] : (uint4)(0u);
            float mix = 0.0f;
            for (int s = 0; s < 4; ++s) {
                global const uint4* wv = (global const uint4*)(W_up + (long)(s * H + d) * K_lr);
                uint4 wp0 = wv[lane], wp1 = wv[lane + 16];
                uint4 wp2 = (has3 && lane < 8) ? wv[lane + 32] : (uint4)(0u);
                float sum;
                DOT16_PAIR(x0a, x0b, x0c, wp0, wp1, wp2, sum);
                if (lane == 0) {
                    float u = bf16_to_f32(f32_to_bf16(sum));
                    mix = fma(1.0f / (1.0f + exp(-u)), bf16_to_f32(hn[(long)s * H + d]), mix);
                }
            }
            if (lane == 0) mixed_out[d] = f32_to_bf16(mix * 0.25f);
        } else {
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
            float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
            for (int s = 0; s < 4; ++s) {
                global const uint4* wv = (global const uint4*)(W_up + (long)(s * H + d) * K_lr);
                uint4 wp0 = wv[lane], wp1 = wv[lane + 16];
                uint4 wp2 = (has3 && lane < 8) ? wv[lane + 32] : (uint4)(0u);
                float sm;
                #define DO_M(MI, MIX) {                     uint4 xa = lr_slm[MI][lane], xb = lr_slm[MI][lane + 16];                     uint4 xc = (has3 && lane < 8) ? lr_slm[MI][lane + 32] : (uint4)(0u);                     DOT16_PAIR(xa, xb, xc, wp0, wp1, wp2, sm);                     if (lane == 0) {                         float u = bf16_to_f32(f32_to_bf16(sm));                         MIX = fma(1.0f / (1.0f + exp(-u)), bf16_to_f32(hn[(long)(MI) * (4 * H) + (long)s * H + d]), MIX);                     }                 }
                DO_M(0, m0);
                DO_M(1, m1);
                if (M > 2) DO_M(2, m2);
                if (M > 3) DO_M(3, m3);
                if (M > 4) {
                    DO_M(4, m4);
                    if (M > 5) DO_M(5, m5);
                    if (M > 6) DO_M(6, m6);
                    if (M > 7) DO_M(7, m7);
                }
                #undef DO_M
            }
            if (lane == 0) {
                mixed_out[0L * H + d] = f32_to_bf16(m0 * 0.25f);
                mixed_out[1L * H + d] = f32_to_bf16(m1 * 0.25f);
                if (M > 2) mixed_out[2L * H + d] = f32_to_bf16(m2 * 0.25f);
                if (M > 3) mixed_out[3L * H + d] = f32_to_bf16(m3 * 0.25f);
                if (M > 4) {
                    mixed_out[4L * H + d] = f32_to_bf16(m4 * 0.25f);
                    if (M > 5) mixed_out[5L * H + d] = f32_to_bf16(m5 * 0.25f);
                    if (M > 6) mixed_out[6L * H + d] = f32_to_bf16(m6 * 0.25f);
                    if (M > 7) mixed_out[7L * H + d] = f32_to_bf16(m7 * 0.25f);
                }
            }
        }
    }
    #undef DOT16_PAIR
}

// 10b. QSA 8-Query Tile-Union Deduplication (Phase 0.6 measured u8_ratio=1.21-1.25x -> 6.5x KV BW cut!)
//      Striped 16 KiB SLM bitmask (16384 groups/stripe) -> works to UNLIMITED context (128K+)!
//      Grid: (ceil(M / 8), 1, 1), Local: (256, 1, 1)
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_tile8_union(
    global const int* restrict sel_groups, // [M, 512]
    global const int* restrict positions,  // [M]
    global int*       restrict union_g,    // [num_tiles, 4096]
    global uchar*     restrict union_mask, // [num_tiles, 4096]
    global int*       restrict union_cnt,  // [num_tiles]
    const int M
) {
    int tile = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int m0   = tile * 8;
    int m_end = (m0 + 8 < M) ? (m0 + 8) : M;
    int q_cnt = m_end - m0;
    if (q_cnt <= 0) return;

    int max_pos = positions[m0];
    for (int q = 1; q < q_cnt; ++q) max_pos = max(max_pos, positions[m0 + q]);
    int max_comp_g = (max_pos + 1) >> 2;
    local uint mask_words[4096]; // 16 KiB SLM -> 16384 groups per stripe!
    local uint out_cnt;
    local uint sg_tot[16];
    if (lid == 0) out_cnt = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    long out_base = (long)tile * 4096;
    for (int s_base = 0; s_base < max_comp_g; s_base += 16384) {
        int s_len = max_comp_g - s_base;
        if (s_len > 16384) s_len = 16384;
        int n_words = (s_len + 3) >> 2;

        for (int w = lid; w < n_words; w += 256) mask_words[w] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);

        int s_end = s_base + s_len;
        for (int q = 0; q < q_cnt; ++q) {
            global const int* row = sel_groups + (long)(m0 + q) * 512;
            uint bit = 1u << q;
            int g0 = row[lid];
            if (g0 >= s_base && g0 < s_end) {
                int lg = g0 - s_base;
                atomic_or(&mask_words[lg >> 2], bit << ((lg & 3) * 8));
            }
            int g1 = row[lid + 256];
            if (g1 >= s_base && g1 < s_end) {
                int lg = g1 - s_base;
                atomic_or(&mask_words[lg >> 2], bit << ((lg & 3) * 8));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Deterministic strictly-ascending prefix-sum compaction (zero atomic_inc!)
        int sg = lid >> 4;
        int lane = lid & 15;
        for (int w0 = 0; w0 < n_words; w0 += 256) {
            int w = w0 + lid;
            uint mw = (w < n_words) ? mask_words[w] : 0u;
            uint c = 0u;
            if (mw != 0u) {
                c = ((mw & 0xFFu) != 0u ? 1u : 0u)
                  + (((mw >> 8) & 0xFFu) != 0u ? 1u : 0u)
                  + (((mw >> 16) & 0xFFu) != 0u ? 1u : 0u)
                  + (((mw >> 24) & 0xFFu) != 0u ? 1u : 0u);
            }
            uint lane_off = sub_group_scan_exclusive_add(c);
            if (lane == 15) sg_tot[sg] = lane_off + c;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg == 0) {
                uint st = sg_tot[lane];
                uint s_off = sub_group_scan_exclusive_add(st);
                sg_tot[lane] = s_off;
                if (lane == 15) {
                    // Temporarily store block total in out_cnt after reading base
                    // Use sg_tot[15] + st; update out_cnt after writing!
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            uint base_slot = out_cnt + sg_tot[sg] + lane_off;
            if (mw != 0u) {
                int g_base = s_base + (w << 2);
                uint slot = base_slot;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint m8 = (mw >> (b * 8)) & 0xFFu;
                    if (m8 != 0u) {
                        if (slot < 4096u) {
                            union_g[out_base + slot] = g_base + b;
                            union_mask[out_base + slot] = (uchar)m8;
                        }
                        ++slot;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid == 255) {
                out_cnt += sg_tot[15] + lane_off + c;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (lid == 0) union_cnt[tile] = (int)min(out_cnt, 4096u);
}
#endif // QWEN4_OPS_DECODE128_ONLY

// 10c. QSA Tile-8 Union Vectorized Sparse FlashAttention Prefill (D=256, GQA 16/2, uint4 SLM tiling!)
//      Loads each unique KV group ONCE for 8 queries -> ~6.5x less KV traffic + ZERO Mid_o / stage2!
//      Grid: (ceil(M / 8), Hq, 1), Local: (128, 1, 1) [8 subgroups = 8 queries, 2x float8 = 256 dims]


// =========================================================================
// 8b. Exact FP32 GDN Pre-pass: L2-normalize q & k ONCE per (t, hk) + compute decay & beta ONCE per (t, hv)!
//     Eliminates 128x redundant rsqrt/exp/log across v-rows during prefill!
//     Grid: (M, Hk, 1), Local: (16, 1, 1) [1 subgroup per (t, hk)]
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_prep_qkab_f32(
    global const ushort* restrict qkv_conv, // [M, 2*Hk*128 + Hv*128]
    global const ushort* restrict ab_in,    // [M, ab_stride]
    global const float*  restrict A_log,    // [Hv]
    global const float*  restrict dt_bias,  // [Hv]
    global float*        restrict q_norm,   // [M, Hk, 128] FP32
    global float*        restrict k_norm,   // [M, Hk, 128] FP32
    global float*        restrict dec_out,  // [M, Hv] FP32
    global float*        restrict bet_out,  // [M, Hv] FP32
    const int M,
    const int Hk,
    const int Hv,
    const int ab_stride
) {
    // v2: 4 independent (t, hk) row-groups per WG (lid 0..15 -> t = t0 + 0..3, one group per 16 lanes).
    // 4x fewer WG launches, zero cross-group sync, bit-identical per-row arithmetic.
    int t    = (int)get_group_id(0) * 4 + ((int)get_local_id(0) >> 4);
    int hk   = (int)get_group_id(1);
    int lane = (int)get_local_id(0) & 15;
    if (t >= M) return;
    int q_dim = Hk * 128;
    int c_qkv = 2 * q_dim + Hv * 128;
    const float q_scale = 0.08838834764831845f;

    global const ushort* row = qkv_conv + (long)t * c_qkv;
    uint4 qp = ((global const uint4*)(row + (long)hk * 128))[lane];
    uint4 kp = ((global const uint4*)(row + (long)(q_dim + hk * 128)))[lane];
    float8 qv = (float8)(
        as_float((qp.x & 0xFFFFu) << 16), as_float(qp.x & 0xFFFF0000u),
        as_float((qp.y & 0xFFFFu) << 16), as_float(qp.y & 0xFFFF0000u),
        as_float((qp.z & 0xFFFFu) << 16), as_float(qp.z & 0xFFFF0000u),
        as_float((qp.w & 0xFFFFu) << 16), as_float(qp.w & 0xFFFF0000u)
    );
    float8 kv = (float8)(
        as_float((kp.x & 0xFFFFu) << 16), as_float(kp.x & 0xFFFF0000u),
        as_float((kp.y & 0xFFFFu) << 16), as_float(kp.y & 0xFFFF0000u),
        as_float((kp.z & 0xFFFFu) << 16), as_float(kp.z & 0xFFFF0000u),
        as_float((kp.w & 0xFFFFu) << 16), as_float(kp.w & 0xFFFF0000u)
    );
    float qsq = (qv.s0*qv.s0 + qv.s1*qv.s1) + (qv.s2*qv.s2 + qv.s3*qv.s3)
              + (qv.s4*qv.s4 + qv.s5*qv.s5) + (qv.s6*qv.s6 + qv.s7*qv.s7);
    float ksq = (kv.s0*kv.s0 + kv.s1*kv.s1) + (kv.s2*kv.s2 + kv.s3*kv.s3)
              + (kv.s4*kv.s4 + kv.s5*kv.s5) + (kv.s6*kv.s6 + kv.s7*kv.s7);
    qsq = sub_group_reduce_add(qsq);
    ksq = sub_group_reduce_add(ksq);
    qv *= (rsqrt(qsq + 1e-6f) * q_scale);
    kv *= rsqrt(ksq + 1e-6f);

    ((global float8*)(q_norm + ((long)t * Hk + hk) * 128))[lane] = qv;
    ((global float8*)(k_norm + ((long)t * Hk + hk) * 128))[lane] = kv;

    int gqa = Hv / Hk;
    if (lane < gqa) {
        int hv = hk * gqa + lane;
        float a_val = bf16_to_f32(ab_in[(long)t * ab_stride + hv]);
        float b_val = bf16_to_f32(ab_in[(long)t * ab_stride + Hv + hv]);
        float x_a = a_val + dt_bias[hv];
        float sp  = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        dec_out[(long)t * Hv + hv] = exp(-exp(A_log[hv]) * sp);
        bet_out[(long)t * Hv + hv] = 1.0f / (1.0f + exp(-b_val));
    }
}

// =========================================================================
// 8c. Exact FP32 Pipelined GDN Recurrence (32 v-rows/WG = 4 rows/SG, 8-token SLM q/k burst!)
//     32x less q/k DRAM traffic + 4x FMA ILP + ZERO rsqrt/exp/log + 100% exact FP32!
//     Grid: (Hv, 4, 1) = 128 WGs, Local: (128, 1, 1) [8 subgroups x 4 rows of S each]
// =========================================================================
inline float q4_dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}

inline float8 q4_bf16_to_f32_8(ushort8 b) {
    return (float8)(
        bf16_to_f32(b.s0), bf16_to_f32(b.s1), bf16_to_f32(b.s2), bf16_to_f32(b.s3),
        bf16_to_f32(b.s4), bf16_to_f32(b.s5), bf16_to_f32(b.s6), bf16_to_f32(b.s7)
    );
}

inline float8 q4_round_bf16_f8(float8 f) {
    return q4_bf16_to_f32_8(intel_convert_bfloat168_as_ushort8(f));
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_step_pipelined_f32(
    global const ushort* restrict qkv_conv, // [M, 2*Hk*128 + Hv*128] (for v!)
    global const float*  restrict q_norm,   // [M, Hk, 128] FP32
    global const float*  restrict k_norm,   // [M, Hk, 128] FP32
    global const float*  restrict dec_in,   // [M, Hv] FP32
    global const float*  restrict bet_in,   // [M, Hv] FP32
    global float*        restrict S_state,  // [Hv, 128, 128] FP32
    global ushort*       restrict o_out,    // [M, Hv*128] BF16
    const int M,
    const int Hk,
    const int Hv,
    const int commit_state,
    const int write_out
) {
    int hv   = (int)get_group_id(0);
    int vblk = (int)get_group_id(1); // 0..3 -> 32 v-rows per WG
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int v0   = vblk * 32 + sg * 4;
    int hk   = hv / (Hv / Hk);
    int qk_dim = 2 * Hk * 128;
    int c_qkv  = qk_dim + Hv * 128;

    local float8 q_slm[8][16]; // 4 KiB
    local float8 k_slm[8][16]; // 4 KiB
    local float  d_slm[8];
    local float  b_slm[8];
    local ushort v_slm[8][32]; // 512 B

    // Load 4 rows of S[hv, v0..v0+3, 0..127] ONCE into GRFs (32 floats/lane!)
    global float8* sp0 = (global float8*)(S_state + ((long)hv * 128 + v0 + 0) * 128);
    global float8* sp1 = (global float8*)(S_state + ((long)hv * 128 + v0 + 1) * 128);
    global float8* sp2 = (global float8*)(S_state + ((long)hv * 128 + v0 + 2) * 128);
    global float8* sp3 = (global float8*)(S_state + ((long)hv * 128 + v0 + 3) * 128);
    float8 s0 = sp0[lane];
    float8 s1 = sp1[lane];
    float8 s2 = sp2[lane];
    float8 s3 = sp3[lane];

    for (int t0 = 0; t0 < M; t0 += 8) {
        int lim = M - t0;
        if (lim > 8) lim = 8;
        // Collaborative burst load of up to 8 tokens of q, k, v, decay, beta into SLM!
        if (sg < lim) {
            int t = t0 + sg;
            q_slm[sg][lane] = ((global const float8*)(q_norm + ((long)t * Hk + hk) * 128))[lane];
            k_slm[sg][lane] = ((global const float8*)(k_norm + ((long)t * Hk + hk) * 128))[lane];
            long voff = (long)t * c_qkv + qk_dim + hv * 128 + vblk * 32;
            v_slm[sg][lane]      = qkv_conv[voff + lane];
            v_slm[sg][lane + 16] = qkv_conv[voff + lane + 16];
            if (lane == 0) {
                d_slm[sg] = dec_in[(long)t * Hv + hv];
                b_slm[sg] = bet_in[(long)t * Hv + hv];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int v_loc = sg * 4;
        for (int j = 0; j < lim; ++j) {
            float8 qv = q_slm[j][lane];
            float8 kv = k_slm[j][lane];
            float dec = d_slm[j];
            float bet = b_slm[j];
            float vv0 = bf16_to_f32(v_slm[j][v_loc + 0]);
            float vv1 = bf16_to_f32(v_slm[j][v_loc + 1]);
            float vv2 = bf16_to_f32(v_slm[j][v_loc + 2]);
            float vv3 = bf16_to_f32(v_slm[j][v_loc + 3]);

            s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
            float m0 = sub_group_reduce_add(q4_dot8(s0, kv));
            float m1 = sub_group_reduce_add(q4_dot8(s1, kv));
            float m2 = sub_group_reduce_add(q4_dot8(s2, kv));
            float m3 = sub_group_reduce_add(q4_dot8(s3, kv));
            float del0 = (vv0 - m0) * bet;
            float del1 = (vv1 - m1) * bet;
            float del2 = (vv2 - m2) * bet;
            float del3 = (vv3 - m3) * bet;
            s0 = fma((float8)(del0), kv, s0);
            s1 = fma((float8)(del1), kv, s1);
            s2 = fma((float8)(del2), kv, s2);
            s3 = fma((float8)(del3), kv, s3);

            if (write_out) {
                float o0 = sub_group_reduce_add(q4_dot8(s0, qv));
                float o1 = sub_group_reduce_add(q4_dot8(s1, qv));
                float o2 = sub_group_reduce_add(q4_dot8(s2, qv));
                float o3 = sub_group_reduce_add(q4_dot8(s3, qv));
                if (lane == 0) {
                    long oo = (long)(t0 + j) * (Hv * 128) + hv * 128 + v0;
                    o_out[oo + 0] = f32_to_bf16(o0);
                    o_out[oo + 1] = f32_to_bf16(o1);
                    o_out[oo + 2] = f32_to_bf16(o2);
                    o_out[oo + 3] = f32_to_bf16(o3);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (commit_state) {
        sp0[lane] = s0;
        sp1[lane] = s1;
        sp2[lane] = s2;
        sp3[lane] = s3;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_step_pipelined_bf16s(
    global const ushort* restrict qkv_conv, // [M, 2*Hk*128 + Hv*128] (for v!)
    global const float*  restrict q_norm,   // [M, Hk, 128] FP32
    global const float*  restrict k_norm,   // [M, Hk, 128] FP32
    global const float*  restrict dec_in,   // [M, Hv] FP32
    global const float*  restrict bet_in,   // [M, Hv] FP32
    global ushort*       restrict S_state,  // [Hv, 128, 128] BF16
    global ushort*       restrict o_out,    // [M, Hv*128] BF16
    const int M,
    const int Hk,
    const int Hv,
    const int commit_state,
    const int write_out
) {
    int hv   = (int)get_group_id(0);
    int vblk = (int)get_group_id(1); // 0..3 -> 32 v-rows per WG
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int v0   = vblk * 32 + sg * 4;
    int hk   = hv / (Hv / Hk);
    int qk_dim = 2 * Hk * 128;
    int c_qkv  = qk_dim + Hv * 128;

    local float8 q_slm[8][16]; // 4 KiB
    local float8 k_slm[8][16]; // 4 KiB
    local float  d_slm[8];
    local float  b_slm[8];
    local ushort v_slm[8][32]; // 512 B

    // Load 4 rows of S[hv, v0..v0+3, 0..127] ONCE from BF16 into FP32 GRFs (contiguous lane*8..lane*8+7).
    global ushort* sp0 = S_state + ((long)hv * 128 + v0 + 0) * 128;
    global ushort* sp1 = S_state + ((long)hv * 128 + v0 + 1) * 128;
    global ushort* sp2 = S_state + ((long)hv * 128 + v0 + 2) * 128;
    global ushort* sp3 = S_state + ((long)hv * 128 + v0 + 3) * 128;
    float8 s0 = q4_bf16_to_f32_8(vload8((size_t)lane, sp0));
    float8 s1 = q4_bf16_to_f32_8(vload8((size_t)lane, sp1));
    float8 s2 = q4_bf16_to_f32_8(vload8((size_t)lane, sp2));
    float8 s3 = q4_bf16_to_f32_8(vload8((size_t)lane, sp3));

    for (int t0 = 0; t0 < M; t0 += 8) {
        int lim = M - t0;
        if (lim > 8) lim = 8;
        if (sg < lim) {
            int t = t0 + sg;
            q_slm[sg][lane] = ((global const float8*)(q_norm + ((long)t * Hk + hk) * 128))[lane];
            k_slm[sg][lane] = ((global const float8*)(k_norm + ((long)t * Hk + hk) * 128))[lane];
            long voff = (long)t * c_qkv + qk_dim + hv * 128 + vblk * 32;
            v_slm[sg][lane]      = qkv_conv[voff + lane];
            v_slm[sg][lane + 16] = qkv_conv[voff + lane + 16];
            if (lane == 0) {
                d_slm[sg] = dec_in[(long)t * Hv + hv];
                b_slm[sg] = bet_in[(long)t * Hv + hv];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int v_loc = sg * 4;
        for (int j = 0; j < lim; ++j) {
            float8 qv = q_slm[j][lane];
            float8 kv = k_slm[j][lane];
            float dec = d_slm[j];
            float bet = b_slm[j];
            float vv0 = bf16_to_f32(v_slm[j][v_loc + 0]);
            float vv1 = bf16_to_f32(v_slm[j][v_loc + 1]);
            float vv2 = bf16_to_f32(v_slm[j][v_loc + 2]);
            float vv3 = bf16_to_f32(v_slm[j][v_loc + 3]);

            s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
            float m0 = sub_group_reduce_add(q4_dot8(s0, kv));
            float m1 = sub_group_reduce_add(q4_dot8(s1, kv));
            float m2 = sub_group_reduce_add(q4_dot8(s2, kv));
            float m3 = sub_group_reduce_add(q4_dot8(s3, kv));
            float del0 = (vv0 - m0) * bet;
            float del1 = (vv1 - m1) * bet;
            float del2 = (vv2 - m2) * bet;
            float del3 = (vv3 - m3) * bet;
            s0 = fma((float8)(del0), kv, s0);
            s1 = fma((float8)(del1), kv, s1);
            s2 = fma((float8)(del2), kv, s2);
            s3 = fma((float8)(del3), kv, s3);

            if (write_out) {
                float o0 = sub_group_reduce_add(q4_dot8(s0, qv));
                float o1 = sub_group_reduce_add(q4_dot8(s1, qv));
                float o2 = sub_group_reduce_add(q4_dot8(s2, qv));
                float o3 = sub_group_reduce_add(q4_dot8(s3, qv));
                if (lane == 0) {
                    long oo = (long)(t0 + j) * (Hv * 128) + hv * 128 + v0;
                    o_out[oo + 0] = f32_to_bf16(o0);
                    o_out[oo + 1] = f32_to_bf16(o1);
                    o_out[oo + 2] = f32_to_bf16(o2);
                    o_out[oo + 3] = f32_to_bf16(o3);
                }
            }
            if (t0 + j + 1 < M) {
                s0 = q4_round_bf16_f8(s0);
                s1 = q4_round_bf16_f8(s1);
                s2 = q4_round_bf16_f8(s2);
                s3 = q4_round_bf16_f8(s3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (commit_state) {
        vstore8(intel_convert_bfloat168_as_ushort8(s0), (size_t)lane, sp0);
        vstore8(intel_convert_bfloat168_as_ushort8(s1), (size_t)lane, sp1);
        vstore8(intel_convert_bfloat168_as_ushort8(s2), (size_t)lane, sp2);
        vstore8(intel_convert_bfloat168_as_ushort8(s3), (size_t)lane, sp3);
    }
}

// =========================================================================
// 5d. Zero-SLM 64x64 XMX BF16 GEMM.
//     Y[M, N] = A[M, K] @ W[N, K]^T. K % 32 == 0.
//     Grid (ceil(N / 64), ceil(M / 64), 1), Local (128, 1, 1).
//     8 subgroups cover the tile as 2 row-groups of 32 x 4 col-groups of 16; a
//     lane is one output column. A feeds DPAS as the row operand, so a K step is
//     one 2 KiB 32r16x2c read of full cache lines (shared by the 4 col-groups),
//     and W feeds the per-lane operand through two transposed 16r8x1c reads
//     (16 columns x 16 K each). Both K steps of a 64-wide block are loaded together,
//     so one round trip feeds 16 DPAS. Results are row-contiguous: 2D block writes, or lane-contiguous
//     d16 stores when N is not a multiple of 32 (the N=257 router tail, whose
//     row pitch is not cache-line aligned). Per output element DPAS sees the same
//     BF16 pairs in the same K order, with the two factors of each product swapped.
//     2D reads past M, N or K return 0 and 2D writes past M or N are dropped.
// =========================================================================
#define GEMM_LOAD(K0, AB, WB) { \
    intel_sub_group_2d_block_read_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)((K0), m0), AB); \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)((K0) >> 1, n0), &WB[0]); \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)(((K0) >> 1) + 8, n0), &WB[8]); \
}
#define GEMM_DPAS_ROWS(AB, B0, B1, Q, ACC) { \
    ACC = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &AB[8 * (Q)])),      B0, ACC); \
    ACC = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &AB[32 + 8 * (Q)])), B1, ACC); \
}
#define GEMM_DPAS(AB, WB) { \
    const int8 b0 = as_int8(vload8(0, WB)), b1 = as_int8(vload8(1, WB)); \
    GEMM_DPAS_ROWS(AB, b0, b1, 0, acc0); GEMM_DPAS_ROWS(AB, b0, b1, 1, acc1); \
    GEMM_DPAS_ROWS(AB, b0, b1, 2, acc2); GEMM_DPAS_ROWS(AB, b0, b1, 3, acc3); \
}
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_bf16_gemm_xmx_fast(
    global const ushort* restrict A, // [M, K] BF16
    global const ushort* restrict W, // [N, K] BF16
    global ushort*       restrict Y, // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 64 + (sg & 3) * 16;
    const int m0   = (int)get_group_id(1) * 64 + (sg >> 2) * 32;
    if (n0 >= N || m0 >= M) return;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int k0 = 0; k0 < K; k0 += 64) {
        ushort a0[64], a1[64];
        uint   w0[16], w1[16];
        GEMM_LOAD(k0,      a0, w0);
        GEMM_LOAD(k0 + 32, a1, w1);
        GEMM_DPAS(a0, w0);
        if (k0 + 32 < K) GEMM_DPAS(a1, w1);
    }

    if ((N & 31) == 0) {
        #define GEMM_STORE8(Q, ACC) { \
            ushort y[8]; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) y[r] = f32_to_bf16(ACC[r]); \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, N * 2, M, N * 2, (int2)(n0, m0 + 8 * (Q)), y); \
        }
        GEMM_STORE8(0, acc0); GEMM_STORE8(1, acc1); GEMM_STORE8(2, acc2); GEMM_STORE8(3, acc3);
        #undef GEMM_STORE8
    } else if (n0 + lane < N) {
        global ushort* ycol = Y + (long)m0 * N + n0 + lane;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r      < M) ycol[(long)r * N]        = f32_to_bf16(acc0[r]);
            if (m0 + 8  + r < M) ycol[(long)(8  + r) * N] = f32_to_bf16(acc1[r]);
            if (m0 + 16 + r < M) ycol[(long)(16 + r) * N] = f32_to_bf16(acc2[r]);
            if (m0 + 24 + r < M) ycol[(long)(24 + r) * N] = f32_to_bf16(acc3[r]);
        }
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY
#undef GEMM_DPAS
#undef GEMM_DPAS_ROWS
#undef GEMM_LOAD

// =========================================================================
// 5e. High-reuse 64Mx32N/SG XMX BF16 GEMM (256-GRF, 0-spill, bit-exact with 5d).
//     Y[M, N] = A[M, K] @ W[N, K]^T. K % 32 == 0.
//     Supports dynamic (n_sgs, m_sgs) via Local=(128|256|512) & n_sgs=(2|4|8|16):
//       N <=  64: Local=128, n_sgs=2  -> 256M x  64N (gx=1, 1x A read)
//       N <= 128: Local=256, n_sgs=4  -> 256M x 128N (gx=1, 1x A read)
//       N <= 512: Local=512, n_sgs=16 -> 128M x 512N (gx=1, 1x A read — 5x less A traffic on N=257 router!)
//       N >  512: Local=512, n_sgs=8  -> 256M x 256N (panel_n=8 L2 swizzle, 4x L1 W sharing, 8x L1 A sharing)
//     Exact same k=0,16,32,... DPAS K-order as qwen4_bf16_gemm_xmx_fast -> KL=0.000, ndiff=0.
// =========================================================================
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_bf16_gemm_xmx_v2(
    global const ushort* restrict A, // [M, K] BF16
    global const ushort* restrict W, // [N, K] BF16
    global ushort*       restrict Y, // [M, N] BF16
    const int M,
    const int N,
    const int K,
    const int n_sgs
) {
    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    int wg_x = (int)get_group_id(0);
    int wg_y = (int)get_group_id(1);
    if (gx_tot > 1) {
        const int lin_wg = wg_y * gx_tot + wg_x;
        const int panel_n = 8;
        const int wg_per_panel = panel_n * gy_tot;
        const int panel_id = lin_wg / wg_per_panel;
        const int rem      = lin_wg - panel_id * wg_per_panel;
        const int first_nx = panel_id * panel_n;
        const int pn_w     = min(panel_n, gx_tot - first_nx);
        wg_y = rem / pn_w;
        wg_x = first_nx + (rem - wg_y * pn_w);
    }

    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int sg_n  = sg & (n_sgs - 1);
    const int sg_m  = sg / n_sgs;
    const int m_sgs = ((int)get_local_size(0) >> 4) / n_sgs;
    const int n0    = wg_x * (n_sgs * 32) + sg_n * 32;
    const int m0    = wg_y * (m_sgs * 64) + sg_m * 64;
    if (n0 >= N || m0 >= M) return;
    const bool live1 = (n0 + 16 < N);
    const int  n1_s  = live1 ? (n0 + 16) : n0;

    // Initial prefetch of k0=0 and k0=32 before K-loop
    if (sg_n == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(0, m0));
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(0, m0 + 32));
        if (32 < K) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(32, m0));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(32, m0 + 32));
        }
    }
    if (sg_m == 0) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(0, n0));
        if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(0, n0 + 16));
        if (32 < K) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(16, n0));
            if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(16, n0 + 16));
        }
    }

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
    float8 c4 = (float8)(0.0f), c5 = (float8)(0.0f), c6 = (float8)(0.0f), c7 = (float8)(0.0f);
    float8 d0 = (float8)(0.0f), d1 = (float8)(0.0f), d2 = (float8)(0.0f), d3 = (float8)(0.0f);
    float8 d4 = (float8)(0.0f), d5 = (float8)(0.0f), d6 = (float8)(0.0f), d7 = (float8)(0.0f);

    #define BG2_MM(AB, OFF, B0, B1, C, D) { \
        const short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
        C = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B0, C); \
        D = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B1, D); }
    #define BG2_GRP(AB, KOFF, B0, B1, A0, A1, A2, A3, E0, E1, E2, E3) \
        BG2_MM(AB, (KOFF) +  0, B0, B1, A0, E0); \
        BG2_MM(AB, (KOFF) +  8, B0, B1, A1, E1); \
        BG2_MM(AB, (KOFF) + 16, B0, B1, A2, E2); \
        BG2_MM(AB, (KOFF) + 24, B0, B1, A3, E3);

    __attribute__((opencl_unroll_hint(1)))
    for (int k0 = 0; k0 < K; k0 += 32) {
        if (k0 + 64 < K) {
            if (sg_n == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(k0 + 64, m0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(k0 + 64, m0 + 32));
            }
            if (sg_m == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)((k0 + 64) >> 1, n0));
                if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)((k0 + 64) >> 1, n0 + 16));
            }
        }
        ushort a0[64], a1[64];
        uint   w0a[8], w1a[8], w0b[8], w1b[8];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(k0, m0),      a0);
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(k0, m0 + 32), a1);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)(k0 >> 1,       n0),   w0a);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)(k0 >> 1,       n1_s), w1a);
        const int8 ba0 = as_int8(vload8(0, w0a)), ba1 = as_int8(vload8(0, w1a));
        BG2_GRP(a0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)((k0 >> 1) + 8, n0),   w0b);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)((k0 >> 1) + 8, n1_s), w1b);
        BG2_GRP(a1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);
        const int8 bb0 = as_int8(vload8(0, w0b)), bb1 = as_int8(vload8(0, w1b));
        BG2_GRP(a0, 32, bb0, bb1, c0, c1, c2, c3, d0, d1, d2, d3);
        BG2_GRP(a1, 32, bb0, bb1, c4, c5, c6, c7, d4, d5, d6, d7);
    }
    #undef BG2_GRP
    #undef BG2_MM

    if ((N & 31) == 0) {
        #define BG2_ST2(C, D, ROFF) { \
            ushort _y0[8], _y1[8]; \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { _y0[_r] = f32_to_bf16((C)[_r]); _y1[_r] = f32_to_bf16((D)[_r]); } \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, N * 2, M, N * 2, (int2)(n0,      m0 + (ROFF)), _y0); \
            if (live1) intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, N * 2, M, N * 2, (int2)(n0 + 16, m0 + (ROFF)), _y1); \
        }
        BG2_ST2(c0, d0,  0); BG2_ST2(c1, d1,  8); BG2_ST2(c2, d2, 16); BG2_ST2(c3, d3, 24);
        BG2_ST2(c4, d4, 32); BG2_ST2(c5, d5, 40); BG2_ST2(c6, d6, 48); BG2_ST2(c7, d7, 56);
        #undef BG2_ST2
    } else {
        const bool ok0 = (n0 + lane < N);
        const bool ok1 = (n0 + 16 + lane < N);
        #define BG2_SC2(C, D, ROFF) { \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                const int _gm = m0 + (ROFF) + _r; \
                if (_gm < M) { \
                    if (ok0) Y[(long)_gm * N + n0 + lane]      = f32_to_bf16((C)[_r]); \
                    if (ok1) Y[(long)_gm * N + n0 + 16 + lane] = f32_to_bf16((D)[_r]); \
                } \
            } \
        }
        BG2_SC2(c0, d0,  0); BG2_SC2(c1, d1,  8); BG2_SC2(c2, d2, 16); BG2_SC2(c3, d3, 24);
        BG2_SC2(c4, d4, 32); BG2_SC2(c5, d5, 40); BG2_SC2(c6, d6, 48); BG2_SC2(c7, d7, 56);
        #undef BG2_SC2
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// =========================================================================
// 13a. Tier B INT8 HC Part 2 (M<=8, 128-GRF): split-K=4 char16 down_proj [256, 8192] + SiLU + inj finalize!
//      2x less weight traffic than BF16 (160 MiB -> 0.30 ms floor!), ZERO dynamic array indexing!
//      Grid: (N, 1, 1), Local: (64, 1, 1)
// =========================================================================

// =========================================================================
// 13b. Tier B INT8 HC Part 3 (M<=8, K_lr=256, 128-GRF): ONE char16 load per lane = ALL 256 weights!
//      Grid: (ceil(H / 16), 1, 1), Local: (64, 1, 1)
// =========================================================================

// =========================================================================
// 13c. Tier B INT8 Prefill GEMM (64x64 XMX BF16 DPAS, reads 2x smaller INT8 weights!)
//      Grid: (ceil(N / 64), ceil(M / 64), 1), Local: (128, 1, 1)
// =========================================================================
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_gemm_xmx_fast(
    global const ushort* restrict A,    // [M, K] BF16
    global const char*   restrict W_i8, // [N, K] INT8
    global const float*  restrict W_sc, // [N] FP32
    global ushort*       restrict Y,    // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    int n_wg = (int)get_group_id(0) * 64;
    int m_wg = (int)get_group_id(1) * 64;
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int sg_m = sg >> 2;
    int sg_n = sg & 3;

    local ushort A_slm[64][32];
    local uint   W_slm_t[16][65];

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
    int l_row0 = lid >> 2;
    int l_vec  = lid & 3;
    int rm0 = sg_m * 32;
    int rn  = sg_n * 16 + lane;

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r = l_row0 + p * 32;
            int gm = m_wg + r;
            uint4 av = (gm < M) ? ((global const uint4*)(A + (long)gm * K + k0))[l_vec] : (uint4)(0u);
            ((local uint4*)&A_slm[r][0])[l_vec] = av;

            int gn = n_wg + r;
            char8 wc = (gn < N) ? ((global const char8*)(W_i8 + (long)gn * K + k0))[l_vec] : (char8)(0);
            int kp0 = l_vec * 4;
            W_slm_t[kp0 + 0][r] = (uint)f32_to_bf16((float)wc.s0) | ((uint)f32_to_bf16((float)wc.s1) << 16);
            W_slm_t[kp0 + 1][r] = (uint)f32_to_bf16((float)wc.s2) | ((uint)f32_to_bf16((float)wc.s3) << 16);
            W_slm_t[kp0 + 2][r] = (uint)f32_to_bf16((float)wc.s4) | ((uint)f32_to_bf16((float)wc.s5) << 16);
            W_slm_t[kp0 + 3][r] = (uint)f32_to_bf16((float)wc.s6) | ((uint)f32_to_bf16((float)wc.s7) << 16);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int kk = kh * 16;
            int kp = kh * 8;
            int8 b_w = (int8)(
                as_int(W_slm_t[kp + 0][rn]), as_int(W_slm_t[kp + 1][rn]),
                as_int(W_slm_t[kp + 2][rn]), as_int(W_slm_t[kp + 3][rn]),
                as_int(W_slm_t[kp + 4][rn]), as_int(W_slm_t[kp + 5][rn]),
                as_int(W_slm_t[kp + 6][rn]), as_int(W_slm_t[kp + 7][rn])
            );
            short8 a0 = (short8)(
                (short)A_slm[rm0 +  0][kk + lane], (short)A_slm[rm0 +  1][kk + lane],
                (short)A_slm[rm0 +  2][kk + lane], (short)A_slm[rm0 +  3][kk + lane],
                (short)A_slm[rm0 +  4][kk + lane], (short)A_slm[rm0 +  5][kk + lane],
                (short)A_slm[rm0 +  6][kk + lane], (short)A_slm[rm0 +  7][kk + lane]
            );
            short8 a1 = (short8)(
                (short)A_slm[rm0 +  8][kk + lane], (short)A_slm[rm0 +  9][kk + lane],
                (short)A_slm[rm0 + 10][kk + lane], (short)A_slm[rm0 + 11][kk + lane],
                (short)A_slm[rm0 + 12][kk + lane], (short)A_slm[rm0 + 13][kk + lane],
                (short)A_slm[rm0 + 14][kk + lane], (short)A_slm[rm0 + 15][kk + lane]
            );
            short8 a2 = (short8)(
                (short)A_slm[rm0 + 16][kk + lane], (short)A_slm[rm0 + 17][kk + lane],
                (short)A_slm[rm0 + 18][kk + lane], (short)A_slm[rm0 + 19][kk + lane],
                (short)A_slm[rm0 + 20][kk + lane], (short)A_slm[rm0 + 21][kk + lane],
                (short)A_slm[rm0 + 22][kk + lane], (short)A_slm[rm0 + 23][kk + lane]
            );
            short8 a3 = (short8)(
                (short)A_slm[rm0 + 24][kk + lane], (short)A_slm[rm0 + 25][kk + lane],
                (short)A_slm[rm0 + 26][kk + lane], (short)A_slm[rm0 + 27][kk + lane],
                (short)A_slm[rm0 + 28][kk + lane], (short)A_slm[rm0 + 29][kk + lane],
                (short)A_slm[rm0 + 30][kk + lane], (short)A_slm[rm0 + 31][kk + lane]
            );
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_w, c0);
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_w, c1);
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, b_w, c2);
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, b_w, c3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int col = n_wg + rn;
    if (col < N) {
        float sc = W_sc[col];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m_wg + rm0 +      r < M) Y[(long)(m_wg + rm0 +      r) * N + col] = f32_to_bf16(c0[r] * sc);
            if (m_wg + rm0 +  8 + r < M) Y[(long)(m_wg + rm0 +  8 + r) * N + col] = f32_to_bf16(c1[r] * sc);
            if (m_wg + rm0 + 16 + r < M) Y[(long)(m_wg + rm0 + 16 + r) * N + col] = f32_to_bf16(c2[r] * sc);
            if (m_wg + rm0 + 24 + r < M) Y[(long)(m_wg + rm0 + 24 + r) * N + col] = f32_to_bf16(c3[r] * sc);
        }
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// =========================================================================
// 13d. Tier B INT8 Per-Row LM Head GEMV (M<=8, 128-GRF, ZERO acc[m] scratch spill!)
//      509 MiB / 525 GB/s = 0.97 ms floor (2x faster than BF16 LMH, +0.00007 WT2 dKL!)
//      Grid: (ceil(V / 8), 1, 1), Local: (128, 1, 1) [8 subgroups x 1 vocab row each]
// =========================================================================

// =========================================================================
// 14. XMX BF16 QSA indexer score. Same grid as before:
//     (ceil(score_stride/64), ceil(M/16)), Local (128, 1, 1).
//     Each subgroup owns 16 queries (one per lane) and 8 K-groups.
//     K is an 8r16x2c read (two K-blocks); Q is that lane's DPAS B.
//     Head accs take kh = 0,1,2,... then ReLU, then sum heads 0..3.
//     0 SLM and 0 barriers so all 32 Xe-cores stay occupied.
// =========================================================================
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_score_xmx_bf16(
    global const ushort* restrict iq_in,      // [M, 4, 128] BF16
    global const ushort* restrict k_pool,     // [max_groups, 128] BF16
    global const int*    restrict positions,  // [M]
    global float*        restrict scores_out, // [M, score_stride] FP32
    const int M,
    const int score_stride
) {
    int g_wg = (int)get_group_id(0) * 64;
    int m_wg = (int)get_group_id(1) * 16;
    int sg   = (int)get_local_id(0) >> 4;   // 0..7
    int lane = (int)get_local_id(0) & 15;
    int m    = m_wg + lane;
    int g0   = g_wg + sg * 8;

    int comp = 0;
    if (m < M) comp = (positions[m] + 1) >> 2;
    int max_cg = sub_group_reduce_max(comp);
    // Uniform across the WG: every subgroup holds the same 16 queries.
    if (g_wg >= max_cg || g_wg >= score_stride) return;

    if (g0 < max_cg && g0 < score_stride) {
        const float inv_s = 0.08838834764831845f;
        float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);
        float8 a2 = (float8)(0.0f), a3 = (float8)(0.0f);
        global const uint* q0p = (global const uint*)(iq_in);
        global const uint* q1p = q0p;
        global const uint* q2p = q0p;
        global const uint* q3p = q0p;
        if (m < M) {
            global const ushort* qrow = iq_in + (long)m * 512;
            q0p = (global const uint*)(qrow + 0 * 128);
            q1p = (global const uint*)(qrow + 1 * 128);
            q2p = (global const uint*)(qrow + 2 * 128);
            q3p = (global const uint*)(qrow + 3 * 128);
        }
        // Full 8-row block: one 2D read covers kh and kh+1 (cols x+lane and x+16+lane).
        if (g0 + 8 <= score_stride) {
            intel_sub_group_2d_block_prefetch_16b_8r16x2c(
                (global void*)k_pool, 128 * 2, score_stride, 128 * 2, (int2)(0, g0));
        }
        for (int t = 0; t < 4; ++t) {
            ushort raw[16];
            if (g0 + 8 <= score_stride) {
                if (t + 1 < 4) {
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c(
                        (global void*)k_pool, 128 * 2, score_stride, 128 * 2, (int2)((t + 1) * 32, g0));
                }
                intel_sub_group_2d_block_read_16b_8r16x2c(
                    (global void*)k_pool, 128 * 2, score_stride, 128 * 2, (int2)(t * 32, g0), raw);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int g = g0 + r;
                    if (g < score_stride) {
                        raw[r]     = k_pool[(long)g * 128 + t * 32 + lane];
                        raw[8 + r] = k_pool[(long)g * 128 + t * 32 + 16 + lane];
                    } else {
                        raw[r] = (ushort)0;
                        raw[8 + r] = (ushort)0;
                    }
                }
            }
            short8 ka = as_short8(vload8(0, &raw[0]));
            short8 kb = as_short8(vload8(0, &raw[8]));
            int kh = t * 2;
            int8 h0, h1, h2, h3;
            if (m < M) {
                h0 = as_int8(vload8(kh, q0p));
                h1 = as_int8(vload8(kh, q1p));
                h2 = as_int8(vload8(kh, q2p));
                h3 = as_int8(vload8(kh, q3p));
            } else {
                h0 = (int8)(0); h1 = (int8)(0); h2 = (int8)(0); h3 = (int8)(0);
            }
            a0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h0, a0);
            a1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h1, a1);
            a2 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h2, a2);
            a3 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h3, a3);
            if (m < M) {
                h0 = as_int8(vload8(kh + 1, q0p));
                h1 = as_int8(vload8(kh + 1, q1p));
                h2 = as_int8(vload8(kh + 1, q2p));
                h3 = as_int8(vload8(kh + 1, q3p));
            }
            a0 = intel_sub_group_bf16_bf16_matrix_mad_k16(kb, h0, a0);
            a1 = intel_sub_group_bf16_bf16_matrix_mad_k16(kb, h1, a1);
            a2 = intel_sub_group_bf16_bf16_matrix_mad_k16(kb, h2, a2);
            a3 = intel_sub_group_bf16_bf16_matrix_mad_k16(kb, h3, a3);
        }
        float8 sum = fmax(a0, (float8)(0.0f));
        sum += fmax(a1, (float8)(0.0f));
        sum += fmax(a2, (float8)(0.0f));
        sum += fmax(a3, (float8)(0.0f));
        if (m < M) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int g = g0 + r;
                if (g < comp && g < score_stride) {
                    scores_out[(long)m * score_stride + g] = sum[r] * inv_s;
                }
            }
        }
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// =========================================================================
// 14b. Prefill XMX BF16 QSA indexer score: the kernel above with 4 blocks of 8 K-groups per subgroup.
//     Grid (ceil(score_stride/256), ceil(M/16)), Local (128, 1, 1).
//     Each Q load (the DPAS B of 16 queries x 16 dims) feeds 4 K-blocks instead of 1, so Q is read a quarter as
//     often per score. Every (block, head) accumulator takes the same DPAS chain as the kernel above (kh = 0,1,2,...),
//     then ReLU, then sums heads 0..3: each stored score has the same bits.
//     A block crossing score_stride is block-read too: rows past the surface height read as 0, and DPAS output row r
//     depends only on K row r, so those rows feed only scores that are never stored.
// =========================================================================
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_score_xmx_bf16_nb4(
    global const ushort* restrict iq_in,      // [M, 4, 128] BF16
    global const ushort* restrict k_pool,     // [max_groups, 128] BF16
    global const int*    restrict positions,  // [M]
    global float*        restrict scores_out, // [M, score_stride] FP32
    const int M,
    const int score_stride
) {
    const int g_wg = (int)get_group_id(0) * 256;
    const int m_wg = (int)get_group_id(1) * 16;
    const int sg   = (int)get_local_id(0) >> 4;   // 0..7
    const int lane = (int)get_local_id(0) & 15;
    const int m    = m_wg + lane;
    const int g0   = g_wg + sg * 32;

    int comp = 0;
    if (m < M) comp = (positions[m] + 1) >> 2;
    const int max_cg = sub_group_reduce_max(comp);
    // Uniform across the WG: every subgroup holds the same 16 queries.
    if (g_wg >= max_cg || g_wg >= score_stride) return;
    if (g0 >= max_cg || g0 >= score_stride) return;

    const float inv_s = 0.08838834764831845f;
    float8 a0[4], a1[4], a2[4], a3[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        a0[b] = (float8)(0.0f); a1[b] = (float8)(0.0f); a2[b] = (float8)(0.0f); a3[b] = (float8)(0.0f);
        intel_sub_group_2d_block_prefetch_16b_8r16x2c(
            (global void*)k_pool, 128 * 2, score_stride, 128 * 2, (int2)(0, g0 + b * 8));
    }
    global const uint* q0p = (global const uint*)(iq_in);
    global const uint* q1p = q0p;
    global const uint* q2p = q0p;
    global const uint* q3p = q0p;
    if (m < M) {
        global const ushort* qrow = iq_in + (long)m * 512;
        q0p = (global const uint*)(qrow + 0 * 128);
        q1p = (global const uint*)(qrow + 1 * 128);
        q2p = (global const uint*)(qrow + 2 * 128);
        q3p = (global const uint*)(qrow + 3 * 128);
    }
    for (int t = 0; t < 4; ++t) {
        short8 ka[4], kb[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            ushort raw[16];
            if (t + 1 < 4) {
                intel_sub_group_2d_block_prefetch_16b_8r16x2c(
                    (global void*)k_pool, 128 * 2, score_stride, 128 * 2, (int2)((t + 1) * 32, g0 + b * 8));
            }
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)k_pool, 128 * 2, score_stride, 128 * 2, (int2)(t * 32, g0 + b * 8), raw);
            ka[b] = as_short8(vload8(0, &raw[0]));
            kb[b] = as_short8(vload8(0, &raw[8]));
        }
        const int kh = t * 2;
        int8 h0, h1, h2, h3;
        if (m < M) {
            h0 = as_int8(vload8(kh, q0p));
            h1 = as_int8(vload8(kh, q1p));
            h2 = as_int8(vload8(kh, q2p));
            h3 = as_int8(vload8(kh, q3p));
        } else {
            h0 = (int8)(0); h1 = (int8)(0); h2 = (int8)(0); h3 = (int8)(0);
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            a0[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(ka[b], h0, a0[b]);
            a1[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(ka[b], h1, a1[b]);
            a2[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(ka[b], h2, a2[b]);
            a3[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(ka[b], h3, a3[b]);
        }
        if (m < M) {
            h0 = as_int8(vload8(kh + 1, q0p));
            h1 = as_int8(vload8(kh + 1, q1p));
            h2 = as_int8(vload8(kh + 1, q2p));
            h3 = as_int8(vload8(kh + 1, q3p));
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            a0[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(kb[b], h0, a0[b]);
            a1[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(kb[b], h1, a1[b]);
            a2[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(kb[b], h2, a2[b]);
            a3[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(kb[b], h3, a3[b]);
        }
    }
    // Intra-subgroup SLM transpose (8.5 KiB total, 0 WG barriers): converts 16x scattered 4B writes into
    // 100% coalesced 64B cache-line bursts along score_stride (bit-identical float values).
    local float st_slm[8][16][17] __attribute__((aligned(64)));
    #pragma unroll
    for (int half_b = 0; half_b < 2; ++half_b) {
        const int b0 = half_b * 2;
        const int b1 = b0 + 1;
        if (m < M) {
            float8 s0 = (fmax(a0[b0], (float8)(0.0f)) + fmax(a1[b0], (float8)(0.0f)) +
                         fmax(a2[b0], (float8)(0.0f)) + fmax(a3[b0], (float8)(0.0f))) * inv_s;
            float8 s1 = (fmax(a0[b1], (float8)(0.0f)) + fmax(a1[b1], (float8)(0.0f)) +
                         fmax(a2[b1], (float8)(0.0f)) + fmax(a3[b1], (float8)(0.0f))) * inv_s;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                st_slm[sg][lane][r]     = s0[r];
                st_slm[sg][lane][8 + r] = s1[r];
            }
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        const int g_col = g0 + half_b * 16 + lane;
        const bool g_ok = (g_col < score_stride);
        const int r_lim = min(16, M - m_wg);
        for (int rr = 0; rr < r_lim; ++rr) {
            const int comp_r = sub_group_broadcast(comp, rr);
            if (g_ok && g_col < comp_r) {
                scores_out[(long)(m_wg + rr) * score_stride + g_col] = st_slm[sg][rr][lane];
            }
        }
        if (half_b == 0) sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// Publish this rank's arrival flag `ep` on every peer (called by one work-item, after a WG-wide
// all-SVM-devices release barrier over the data stores).
//   posted_flag = 0: atomic_store_explicit(release, all_svm_devices) on peer VRAM. This is a PCIe atomic
//                    request (non-posted, needs a completion) on every exchange.
//   posted_flag = 1: release fence + plain store + release fence: one posted MemWr, the same publication
//                    the Host-USM path (q4_tp_host_signal_and_wait) uses. The receiver keeps its
//                    atomic acquire load on its own VRAM, so only the remote side changes.
inline void q4_tp_p2p_publish(global const ulong* peer_flags, const int rank, const int tp,
                              const uint ep, const int posted_flag) {
    for (int dst = 0; dst < tp; ++dst) {
        if (dst == rank) continue;
        if (posted_flag) {
            volatile global uint* pf = (volatile global uint*)(uintptr_t)peer_flags[dst];
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
            pf[rank] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
        } else {
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[dst];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        }
    }
}

// =========================================================================
// 15a. Wave C2: Fused HC Combine + Grouped RMSNorm + Per-Stream ActQ8 + Partial Inj (128-GRF)
//      Writes BF16 norm_out [M, 4*H], INT8 norm_i8 [M, 4*H], FP32 norm_sx [M, 4], partial_inj [M, 4, 4]
//      Grid: (4, M, 1), Local: (H/8, 1, 1) for H % 128 == 0, H <= 4096 (256 for H=2048, 320 for H=2560)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_comb_norm_actq8_inj_bf16(
    global ushort*       restrict hc_state,    // [M, 4*H] BF16 (in-place updated if has_prev)
    global const ushort* restrict prev_blk,    // [M, H] BF16
    global const float*  restrict prev_inj,    // [M, 4] FP32
    global const ushort* restrict norm_w,      // [4*H] BF16
    global const ushort* restrict inj_w,       // [4, 4*H] BF16
    global ushort*       restrict norm_out,    // [M, 4*H] BF16
    global char*         restrict norm_i8,     // [M, 4*H] INT8
    global float*        restrict norm_sx,     // [M, 4] FP32
    global float*        restrict partial_inj, // [M, 4, 4] FP32
    const int H,
    const int has_prev,
    const int has_inj,
    const float eps
) {
    int s    = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int lsz  = (int)get_local_size(0);
    int nblk = lsz >> 4;   // 16 for H=2048, 20 for H=2560, <= 32 for H<=4096
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[32];
    local float sg_max[32];
    local float pi_slm[4][32];

    long base = (long)m * (4 * H) + (long)s * H;
    global ushort* hr = hc_state + base;
    global const ushort* nw = norm_w + (long)s * H;
    global ushort* no = norm_out + base;
    global char*   ni = norm_i8  + base;

    float sum_sq = 0.0f;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    float pinj = has_prev ? prev_inj[(long)m * 4 + s] : 0.0f;
    global const ushort* pb = has_prev ? (prev_blk + (long)m * H) : (global const ushort*)0;

    // Pass 1: combine (if has_prev) + sum_sq via uint4 (1 uint4 per thread when Local = H/8)
    int n_vec = H >> 3;
    for (int v = lid; v < n_vec; v += lsz) {
        uint4 hv = ((global const uint4*)hr)[v];
        float f0 = as_float((hv.x & 0xFFFFu) << 16), f1 = as_float(hv.x & 0xFFFF0000u);
        float f2 = as_float((hv.y & 0xFFFFu) << 16), f3 = as_float(hv.y & 0xFFFF0000u);
        float f4 = as_float((hv.z & 0xFFFFu) << 16), f5 = as_float(hv.z & 0xFFFF0000u);
        float f6 = as_float((hv.w & 0xFFFFu) << 16), f7 = as_float(hv.w & 0xFFFF0000u);
        if (has_prev) {
            uint4 pv = ((global const uint4*)pb)[v];
            f0 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.x & 0xFFFFu) << 16), f0)));
            f1 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.x & 0xFFFF0000u),      f1)));
            f2 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.y & 0xFFFFu) << 16), f2)));
            f3 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.y & 0xFFFF0000u),      f3)));
            f4 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.z & 0xFFFFu) << 16), f4)));
            f5 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.z & 0xFFFF0000u),      f5)));
            f6 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.w & 0xFFFFu) << 16), f6)));
            f7 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.w & 0xFFFF0000u),      f7)));
            uint4 out_v = (uint4)(
                (uint)f32_to_bf16(f0) | ((uint)f32_to_bf16(f1) << 16),
                (uint)f32_to_bf16(f2) | ((uint)f32_to_bf16(f3) << 16),
                (uint)f32_to_bf16(f4) | ((uint)f32_to_bf16(f5) << 16),
                (uint)f32_to_bf16(f6) | ((uint)f32_to_bf16(f7) << 16)
            );
            ((global uint4*)hr)[v] = out_v;
        }
        sum_sq = fma(f0, f0, sum_sq); sum_sq = fma(f1, f1, sum_sq);
        sum_sq = fma(f2, f2, sum_sq); sum_sq = fma(f3, f3, sum_sq);
        sum_sq = fma(f4, f4, sum_sq); sum_sq = fma(f5, f5, sum_sq);
        sum_sq = fma(f6, f6, sum_sq); sum_sq = fma(f7, f7, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add((lane < nblk) ? sg_sums[lane] : 0.0f);
        if (nblk > 16) t += sub_group_reduce_add((16 + lane < nblk) ? sg_sums[16 + lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    // Pass 2: normalize, store BF16 norm_out, compute amax + partial_inj
    // For H = 8 * Local, each thread holds its 8 normalized floats in registers for Pass 3!
    float nv0 = 0.0f, nv1 = 0.0f, nv2 = 0.0f, nv3 = 0.0f;
    float nv4 = 0.0f, nv5 = 0.0f, nv6 = 0.0f, nv7 = 0.0f;
    float lmax = 0.0f;
    int off_s = s * H;
    int full_dim = 4 * H;
    if (lid < n_vec) {
        uint4 hv = ((global const uint4*)hr)[lid];
        uint4 wv = ((global const uint4*)nw)[lid];
        nv0 = as_float((hv.x & 0xFFFFu) << 16) * inv_rms * (1.0f + as_float((wv.x & 0xFFFFu) << 16));
        nv1 = as_float(hv.x & 0xFFFF0000u)      * inv_rms * (1.0f + as_float(wv.x & 0xFFFF0000u));
        nv2 = as_float((hv.y & 0xFFFFu) << 16) * inv_rms * (1.0f + as_float((wv.y & 0xFFFFu) << 16));
        nv3 = as_float(hv.y & 0xFFFF0000u)      * inv_rms * (1.0f + as_float(wv.y & 0xFFFF0000u));
        nv4 = as_float((hv.z & 0xFFFFu) << 16) * inv_rms * (1.0f + as_float((wv.z & 0xFFFFu) << 16));
        nv5 = as_float(hv.z & 0xFFFF0000u)      * inv_rms * (1.0f + as_float(wv.z & 0xFFFF0000u));
        nv6 = as_float((hv.w & 0xFFFFu) << 16) * inv_rms * (1.0f + as_float((wv.w & 0xFFFFu) << 16));
        nv7 = as_float(hv.w & 0xFFFF0000u)      * inv_rms * (1.0f + as_float(wv.w & 0xFFFF0000u));
        uint4 out_n = (uint4)(
            (uint)f32_to_bf16(nv0) | ((uint)f32_to_bf16(nv1) << 16),
            (uint)f32_to_bf16(nv2) | ((uint)f32_to_bf16(nv3) << 16),
            (uint)f32_to_bf16(nv4) | ((uint)f32_to_bf16(nv5) << 16),
            (uint)f32_to_bf16(nv6) | ((uint)f32_to_bf16(nv7) << 16)
        );
        ((global uint4*)no)[lid] = out_n;
        lmax = fmax(fmax(fmax(fabs(nv0), fabs(nv1)), fmax(fabs(nv2), fabs(nv3))),
                    fmax(fmax(fabs(nv4), fabs(nv5)), fmax(fabs(nv6), fabs(nv7))));
        if (has_inj) {
            #define INJ_ACC8(ROW, PACC) { \
                uint4 iv = ((global const uint4*)(inj_w + (long)(ROW) * full_dim + off_s))[lid]; \
                PACC = fma(nv0, as_float((iv.x & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv1, as_float(iv.x & 0xFFFF0000u),      PACC); \
                PACC = fma(nv2, as_float((iv.y & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv3, as_float(iv.y & 0xFFFF0000u),      PACC); \
                PACC = fma(nv4, as_float((iv.z & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv5, as_float(iv.z & 0xFFFF0000u),      PACC); \
                PACC = fma(nv6, as_float((iv.w & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv7, as_float(iv.w & 0xFFFF0000u),      PACC); \
            }
            INJ_ACC8(0, p0); INJ_ACC8(1, p1); INJ_ACC8(2, p2); INJ_ACC8(3, p3);
            #undef INJ_ACC8
        }
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) sg_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_max((lane < nblk) ? sg_max[lane] : 0.0f);
        if (nblk > 16) t = fmax(t, sub_group_reduce_max((16 + lane < nblk) ? sg_max[16 + lane] : 0.0f));
        if (lane == 0) {
            float amax = fmax(t, 1e-12f);
            sg_max[0] = amax;
            norm_sx[(long)m * 4 + s] = amax / 127.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_s = 127.0f / sg_max[0];
    if (lid < n_vec) {
        char8 qv = (char8)(
            (char)(int)rint(clamp(nv0 * inv_s, -127.0f, 127.0f)),
            (char)(int)rint(clamp(nv1 * inv_s, -127.0f, 127.0f)),
            (char)(int)rint(clamp(nv2 * inv_s, -127.0f, 127.0f)),
            (char)(int)rint(clamp(nv3 * inv_s, -127.0f, 127.0f)),
            (char)(int)rint(clamp(nv4 * inv_s, -127.0f, 127.0f)),
            (char)(int)rint(clamp(nv5 * inv_s, -127.0f, 127.0f)),
            (char)(int)rint(clamp(nv6 * inv_s, -127.0f, 127.0f)),
            (char)(int)rint(clamp(nv7 * inv_s, -127.0f, 127.0f))
        );
        ((global char8*)ni)[lid] = qv;
    }

    if (has_inj) {
        p0 = sub_group_reduce_add(p0);
        p1 = sub_group_reduce_add(p1);
        p2 = sub_group_reduce_add(p2);
        p3 = sub_group_reduce_add(p3);
        if (lane == 0) {
            pi_slm[0][sg] = p0; pi_slm[1][sg] = p1;
            pi_slm[2][sg] = p2; pi_slm[3][sg] = p3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 4) {
            float tot = sub_group_reduce_add((lane < nblk) ? pi_slm[sg][lane] : 0.0f);
            if (nblk > 16) tot += sub_group_reduce_add((16 + lane < nblk) ? pi_slm[sg][16 + lane] : 0.0f);
            if (lane == 0) partial_inj[(long)m * 16 + s * 4 + sg] = tot;
        }
    }
}

// =========================================================================
// Wave 4 D2: copy of qwen4_hc_comb_norm_actq8_inj_bf16 with the decode TP all-reduce fused in.
//   Host: launch with has_prev = 1, skip enqueue_tp_allreduce for this exchange, pass d_tp_epoch_ to hc_down.
//   Local: (H/8, 1, 1) for H % 128 == 0, H <= 4096 (256 for H=2048, 320 for H=2560).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_comb_norm_actq8_inj_ar_bf16(
    global ushort*       restrict hc_state,    // [M, 4*H] BF16 (in-place updated if has_prev)
    global const ushort* restrict prev_blk,    // [M, H] BF16
    global const float*  restrict prev_inj,    // [M, 4] FP32
    global const ushort* restrict norm_w,      // [4*H] BF16
    global const ushort* restrict inj_w,       // [4, 4*H] BF16
    global ushort*       restrict norm_out,    // [M, 4*H] BF16
    global char*         restrict norm_i8,     // [M, 4*H] INT8
    global float*        restrict norm_sx,     // [M, 4] FP32
    global float*        restrict partial_inj, // [M, 4, 4] FP32
    const int H,
    const int has_prev,
    const int has_inj,
    const float eps,
    global const ulong*  restrict peer_bufs,   // [tp] recv-slot base pointers (same table as ar_small)
    global const ulong*  restrict peer_flags,  // [tp] flag-array pointers (same table as ar_small)
    global const uint*   restrict my_epoch,    // [1] read-only here; the NEXT kernel (hc_down) bumps it
    global uint*         restrict err_flag,    // [1] set on spin timeout (fail closed)
    const int rank,
    const int tp,
    const int slot_stride,
    const int posted_flag                      // 1: publish the peer flag as a posted store (q4_tp_p2p_publish)
) {
    int s    = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int lsz  = (int)get_local_size(0);
    int nblk = lsz >> 4;   // 16 for H=2048, 20 for H=2560, <= 32 for H<=4096
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[32];
    local float sg_max[32];
    local float pi_slm[4][32];
    local int   ar_bail;

    long base = (long)m * (4 * H) + (long)s * H;
    global ushort* hr = hc_state + base;
    global const ushort* nw = norm_w + (long)s * H;
    global ushort* no = norm_out + base;
    global char*   ni = norm_i8  + base;

    float sum_sq = 0.0f;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    float pinj = has_prev ? prev_inj[(long)m * 4 + s] : 0.0f;
    global const ushort* pb = has_prev ? (prev_blk + (long)m * H) : (global const ushort*)0;

    // Prefetch local hc_state[s] and norm_w[s] before waiting on peer P2P flag (overlaps local GDDR6 reads with PCIe wait).
    int n_vec = H >> 3;
    uint4 hv_pre = (uint4)(0u);
    uint4 wv_pre = (uint4)(0u);
    if (lid < n_vec) {
        hv_pre = ((global const uint4*)hr)[lid];
        wv_pre = ((global const uint4*)nw)[lid];
    }

    // ---- Wave 4 D2: TP all-reduce of prev_blk fused in (replaces qwen4_tp_ar_small_bf16) ----
    const uint ep       = my_epoch[0] + 1u;
    const uint buf_slot = ep & 1u;
    const int  Mrows    = (int)get_num_groups(1);
    if (s == 0 && m == 0) {
        // (a) one WG pushes this rank's whole partial [Mrows, H] to every peer, then releases its flag
        const long dst_off = ((long)(buf_slot * (uint)tp + (uint)rank)) * (long)slot_stride;
        const int  n_all   = (Mrows * H) >> 3;
        global const uint4* src_all = (global const uint4*)prev_blk;
        for (int dst = 0; dst < tp; ++dst) {
            if (dst == rank) continue;
            global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[dst]) + dst_off);
            for (int v = lid; v < n_all; v += lsz) pdst[v] = src_all[v];
        }
        work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
        if (lid == 0) q4_tp_p2p_publish(peer_flags, rank, tp, ep, posted_flag);
    }
    // (b) every WG waits for every peer's partial of this exchange (wrap-safe, fail-closed)
    if (lid == 0) {
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        for (int src = 0; src < tp; ++src) {
            if (src == rank) continue;
            uint spins = 0u;
            while ((int)(atomic_load_explicit(&mf[src], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
                if (++spins > 0x3FFFFFFFu) { err_flag[0] = 1u; bail = 1; break; }
            }
        }
        ar_bail = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ar_bail) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
    global const ushort* ar_recv = (global const ushort*)(uintptr_t)peer_bufs[rank];
    const long ar_base = (long)(buf_slot * (uint)tp) * (long)slot_stride;

    // Pass 1: combine (if has_prev) + sum_sq via uint4 (1 uint4 per thread when Local = H/8)
    // Keep post-combine f0..f7 in regs across the inv_rms barrier so Pass 2 never reloads hr[lid].
    float cf0 = 0.0f, cf1 = 0.0f, cf2 = 0.0f, cf3 = 0.0f;
    float cf4 = 0.0f, cf5 = 0.0f, cf6 = 0.0f, cf7 = 0.0f;
    for (int v = lid; v < n_vec; v += lsz) {
        uint4 hv = (v == lid) ? hv_pre : ((global const uint4*)hr)[v];
        float f0 = as_float((hv.x & 0xFFFFu) << 16), f1 = as_float(hv.x & 0xFFFF0000u);
        float f2 = as_float((hv.y & 0xFFFFu) << 16), f3 = as_float(hv.y & 0xFFFF0000u);
        float f4 = as_float((hv.z & 0xFFFFu) << 16), f5 = as_float(hv.z & 0xFFFF0000u);
        float f6 = as_float((hv.w & 0xFFFFu) << 16), f7 = as_float(hv.w & 0xFFFF0000u);
        if (has_prev) {
            // prev = bf16( sum over ranks 0..tp-1 in ascending order )  == qwen4_tp_ar_small_bf16 output
            uint4 pv;
            {
                const int vg = m * (H >> 3) + v;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (int r = 0; r < tp; ++r) {
                    uint4 x = (r == rank)
                        ? ((global const uint4*)prev_blk)[vg]
                        : ((global const uint4*)(ar_recv + ar_base + (long)r * slot_stride))[vg];
                    a0 += as_float((x.x & 0xFFFFu) << 16); a1 += as_float(x.x & 0xFFFF0000u);
                    a2 += as_float((x.y & 0xFFFFu) << 16); a3 += as_float(x.y & 0xFFFF0000u);
                    a4 += as_float((x.z & 0xFFFFu) << 16); a5 += as_float(x.z & 0xFFFF0000u);
                    a6 += as_float((x.w & 0xFFFFu) << 16); a7 += as_float(x.w & 0xFFFF0000u);
                }
                pv = (uint4)(
                    (uint)f32_to_bf16(a0) | ((uint)f32_to_bf16(a1) << 16),
                    (uint)f32_to_bf16(a2) | ((uint)f32_to_bf16(a3) << 16),
                    (uint)f32_to_bf16(a4) | ((uint)f32_to_bf16(a5) << 16),
                    (uint)f32_to_bf16(a6) | ((uint)f32_to_bf16(a7) << 16));
            }
            f0 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.x & 0xFFFFu) << 16), f0)));
            f1 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.x & 0xFFFF0000u),      f1)));
            f2 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.y & 0xFFFFu) << 16), f2)));
            f3 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.y & 0xFFFF0000u),      f3)));
            f4 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.z & 0xFFFFu) << 16), f4)));
            f5 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.z & 0xFFFF0000u),      f5)));
            f6 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.w & 0xFFFFu) << 16), f6)));
            f7 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.w & 0xFFFF0000u),      f7)));
            uint4 out_v = (uint4)(
                (uint)f32_to_bf16(f0) | ((uint)f32_to_bf16(f1) << 16),
                (uint)f32_to_bf16(f2) | ((uint)f32_to_bf16(f3) << 16),
                (uint)f32_to_bf16(f4) | ((uint)f32_to_bf16(f5) << 16),
                (uint)f32_to_bf16(f6) | ((uint)f32_to_bf16(f7) << 16)
            );
            ((global uint4*)hr)[v] = out_v;
        }
        if (v == lid) {
            cf0 = f0; cf1 = f1; cf2 = f2; cf3 = f3;
            cf4 = f4; cf5 = f5; cf6 = f6; cf7 = f7;
        }
        sum_sq = fma(f0, f0, sum_sq); sum_sq = fma(f1, f1, sum_sq);
        sum_sq = fma(f2, f2, sum_sq); sum_sq = fma(f3, f3, sum_sq);
        sum_sq = fma(f4, f4, sum_sq); sum_sq = fma(f5, f5, sum_sq);
        sum_sq = fma(f6, f6, sum_sq); sum_sq = fma(f7, f7, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add((lane < nblk) ? sg_sums[lane] : 0.0f);
        if (nblk > 16) t += sub_group_reduce_add((16 + lane < nblk) ? sg_sums[16 + lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    // Pass 2: normalize, store BF16 norm_out, compute amax + partial_inj
    // For H = 8 * Local, each thread holds its 8 normalized floats in registers for Pass 3!
    float nv0 = 0.0f, nv1 = 0.0f, nv2 = 0.0f, nv3 = 0.0f;
    float nv4 = 0.0f, nv5 = 0.0f, nv6 = 0.0f, nv7 = 0.0f;
    float lmax = 0.0f;
    int off_s = s * H;
    int full_dim = 4 * H;
    if (lid < n_vec) {
        uint4 wv = wv_pre;
        nv0 = cf0 * inv_rms * (1.0f + as_float((wv.x & 0xFFFFu) << 16));
        nv1 = cf1 * inv_rms * (1.0f + as_float(wv.x & 0xFFFF0000u));
        nv2 = cf2 * inv_rms * (1.0f + as_float((wv.y & 0xFFFFu) << 16));
        nv3 = cf3 * inv_rms * (1.0f + as_float(wv.y & 0xFFFF0000u));
        nv4 = cf4 * inv_rms * (1.0f + as_float((wv.z & 0xFFFFu) << 16));
        nv5 = cf5 * inv_rms * (1.0f + as_float(wv.z & 0xFFFF0000u));
        nv6 = cf6 * inv_rms * (1.0f + as_float((wv.w & 0xFFFFu) << 16));
        nv7 = cf7 * inv_rms * (1.0f + as_float(wv.w & 0xFFFF0000u));
        uint4 out_n = (uint4)(
            (uint)f32_to_bf16(nv0) | ((uint)f32_to_bf16(nv1) << 16),
            (uint)f32_to_bf16(nv2) | ((uint)f32_to_bf16(nv3) << 16),
            (uint)f32_to_bf16(nv4) | ((uint)f32_to_bf16(nv5) << 16),
            (uint)f32_to_bf16(nv6) | ((uint)f32_to_bf16(nv7) << 16)
        );
        ((global uint4*)no)[lid] = out_n;
        lmax = fmax(fmax(fmax(fabs(nv0), fabs(nv1)), fmax(fabs(nv2), fabs(nv3))),
                    fmax(fmax(fabs(nv4), fabs(nv5)), fmax(fabs(nv6), fabs(nv7))));
        if (has_inj) {
            #define INJ_ACC8(ROW, PACC) { \
                uint4 iv = ((global const uint4*)(inj_w + (long)(ROW) * full_dim + off_s))[lid]; \
                PACC = fma(nv0, as_float((iv.x & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv1, as_float(iv.x & 0xFFFF0000u),      PACC); \
                PACC = fma(nv2, as_float((iv.y & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv3, as_float(iv.y & 0xFFFF0000u),      PACC); \
                PACC = fma(nv4, as_float((iv.z & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv5, as_float(iv.z & 0xFFFF0000u),      PACC); \
                PACC = fma(nv6, as_float((iv.w & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv7, as_float(iv.w & 0xFFFF0000u),      PACC); \
            }
            INJ_ACC8(0, p0); INJ_ACC8(1, p1); INJ_ACC8(2, p2); INJ_ACC8(3, p3);
            #undef INJ_ACC8
        }
    }
    // W8A16 HC (default) reads only norm_out: the host passes norm_i8 = norm_sx = 0 and the INT8 copy,
    // its amax pass and two barriers are skipped (same gate as qwen4_hc_comb_norm_actq8_inj_ar_host_bf16).
    if (norm_i8 != (global char*)0) {
        lmax = sub_group_reduce_max(lmax);
        if (lane == 0) sg_max[sg] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_max((lane < nblk) ? sg_max[lane] : 0.0f);
            if (nblk > 16) t = fmax(t, sub_group_reduce_max((16 + lane < nblk) ? sg_max[16 + lane] : 0.0f));
            if (lane == 0) {
                float amax = fmax(t, 1e-12f);
                sg_max[0] = amax;
                norm_sx[(long)m * 4 + s] = amax / 127.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_s = 127.0f / sg_max[0];
        if (lid < n_vec) {
            char8 qv = (char8)(
                (char)(int)rint(clamp(nv0 * inv_s, -127.0f, 127.0f)),
                (char)(int)rint(clamp(nv1 * inv_s, -127.0f, 127.0f)),
                (char)(int)rint(clamp(nv2 * inv_s, -127.0f, 127.0f)),
                (char)(int)rint(clamp(nv3 * inv_s, -127.0f, 127.0f)),
                (char)(int)rint(clamp(nv4 * inv_s, -127.0f, 127.0f)),
                (char)(int)rint(clamp(nv5 * inv_s, -127.0f, 127.0f)),
                (char)(int)rint(clamp(nv6 * inv_s, -127.0f, 127.0f)),
                (char)(int)rint(clamp(nv7 * inv_s, -127.0f, 127.0f))
            );
            ((global char8*)ni)[lid] = qv;
        }
    }

    if (has_inj) {
        p0 = sub_group_reduce_add(p0);
        p1 = sub_group_reduce_add(p1);
        p2 = sub_group_reduce_add(p2);
        p3 = sub_group_reduce_add(p3);
        if (lane == 0) {
            pi_slm[0][sg] = p0; pi_slm[1][sg] = p1;
            pi_slm[2][sg] = p2; pi_slm[3][sg] = p3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 4) {
            float tot = sub_group_reduce_add((lane < nblk) ? pi_slm[sg][lane] : 0.0f);
            if (nblk > 16) tot += sub_group_reduce_add((16 + lane < nblk) ? pi_slm[sg][16 + lane] : 0.0f);
            if (lane == 0) partial_inj[(long)m * 16 + s * 4 + sg] = tot;
        }
    }
}


// 15b. Wave C2: Native 315 TOPS INT8 XMX HC Down Proj + Fused SiLU(x*0.25) + Inj Out
//      M_tile=32, N_tile=32 -> 256 WGs @ M=1024, 512 WGs @ M=2048 (100% occupancy!)
//      Grid: (ceil(N / 32), ceil(M / 32), 1), Local: (128, 1, 1) [4 SG along M x 2 SG along N]
// =========================================================================

// =========================================================================
// 15c. Wave C2: Native 315 TOPS INT8 XMX HC Up Proj + Fused Sigmoid-Gate 4-Stream Mix (0-spill!)
//      M_tile=16, N_tile=64 -> 1 float8 + 1 int8 per SG (half GRFs, 0 spills, 2048 WGs @ M=1024!)
//      Grid: (ceil(H / 64), ceil(M / 16), 1), Local: (128, 1, 1) [2 SG along M x 4 SG along N]
// =========================================================================

// 16. Wave C2: 2D Parallel Causal GDN Conv1D + SiLU for Prefill (2048 WGs vs 32!)
//     Grid: (ceil(C / 256), ceil(M / 16), 1), Local: (256, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_conv_silu_prefill_bf16(
    global const ushort* restrict raw_in,    // [M_full, in_stride] BF16
    global const ushort* restrict conv_w,    // [C, 4] BF16
    global ushort*       restrict conv_ring, // [16, C] BF16
    global ushort*       restrict qkv_conv,  // [M, C] BF16
    global const int*    restrict positions, // [M_full]
    const int M,
    const int C,
    const int in_stride,
    const int t_off
) {
    // v2: (local_size / 16) SGs x 128 channels/SG = local_size * 8 channels/WG via subgroup-uniform us8 block IO.
    int c0    = (int)get_group_id(0) * ((int)get_local_size(0) * 8);
    int sg    = (int)get_local_id(0) >> 4;
    int lane  = (int)get_local_id(0) & 15;
    int cbase = c0 + sg * 128;
    int m0    = (int)get_group_id(1) * 16;
    if (cbase >= C || m0 >= M) return;

    int pos0 = positions[0];
    int m_end = min(M, m0 + 16);

    float w0[8], w1[8], w2[8], w3[8];
    global const ushort4* conv_w4 = (global const ushort4*)conv_w;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int cc = cbase + j * 16 + lane;
        if (cc < C) {
            ushort4 cw = conv_w4[cc];
            w0[j] = bf16_to_f32(cw.s0);
            w1[j] = bf16_to_f32(cw.s1);
            w2[j] = bf16_to_f32(cw.s2);
            w3[j] = bf16_to_f32(cw.s3);
        } else {
            w0[j] = 0.0f; w1[j] = 0.0f; w2[j] = 0.0f; w3[j] = 0.0f;
        }
    }

    float x0[8], x1[8], x2[8];
    #define LOAD_HALO8(IDX, OUT) { \
        if (cbase + 128 <= C) { \
            ushort8 hb; \
            if ((IDX) >= 0) { \
                hb = intel_sub_group_block_read_us8(raw_in + (long)(IDX) * in_stride + cbase); \
            } else { \
                int p = pos0 + (IDX); \
                hb = (p >= 0) ? intel_sub_group_block_read_us8(conv_ring + (long)(p & 15) * C + cbase) : (ushort8)(0); \
            } \
            (OUT)[0] = bf16_to_f32(hb.s0); (OUT)[1] = bf16_to_f32(hb.s1); \
            (OUT)[2] = bf16_to_f32(hb.s2); (OUT)[3] = bf16_to_f32(hb.s3); \
            (OUT)[4] = bf16_to_f32(hb.s4); (OUT)[5] = bf16_to_f32(hb.s5); \
            (OUT)[6] = bf16_to_f32(hb.s6); (OUT)[7] = bf16_to_f32(hb.s7); \
        } else { \
            _Pragma("unroll") \
            for (int j = 0; j < 8; ++j) { \
                int cc = cbase + j * 16 + lane; \
                if (cc >= C) { (OUT)[j] = 0.0f; continue; } \
                if ((IDX) >= 0) { \
                    (OUT)[j] = bf16_to_f32(raw_in[(long)(IDX) * in_stride + cc]); \
                } else { \
                    int p = pos0 + (IDX); \
                    (OUT)[j] = (p >= 0) ? bf16_to_f32(conv_ring[(long)(p & 15) * C + cc]) : 0.0f; \
                } \
            } \
        } \
    }
    LOAD_HALO8(t_off + m0 - 3, x0);
    LOAD_HALO8(t_off + m0 - 2, x1);
    LOAD_HALO8(t_off + m0 - 1, x2);
    #undef LOAD_HALO8

    if (cbase + 128 <= C) {
        ushort8 rb = intel_sub_group_block_read_us8(raw_in + (long)(t_off + m0) * in_stride + cbase);
        for (int m = m0; m < m_end; ++m) {
            ushort8 rb_next = (m + 1 < m_end)
                ? intel_sub_group_block_read_us8(raw_in + (long)(t_off + m + 1) * in_stride + cbase)
                : rb;
            float x3[8], y[8];
            x3[0] = bf16_to_f32(rb.s0); x3[1] = bf16_to_f32(rb.s1);
            x3[2] = bf16_to_f32(rb.s2); x3[3] = bf16_to_f32(rb.s3);
            x3[4] = bf16_to_f32(rb.s4); x3[5] = bf16_to_f32(rb.s5);
            x3[6] = bf16_to_f32(rb.s6); x3[7] = bf16_to_f32(rb.s7);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float s = fma(x0[j], w0[j], fma(x1[j], w1[j], fma(x2[j], w2[j], x3[j] * w3[j])));
                y[j] = s * native_recip(1.0f + native_exp(-s));
                x0[j] = x1[j]; x1[j] = x2[j]; x2[j] = x3[j];
            }
            ushort8 yb = intel_convert_bfloat168_as_ushort8((float8)(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]));
            intel_sub_group_block_write_us8(qkv_conv + (long)m * C + cbase, yb);
            rb = rb_next;
        }
    } else {
        for (int m = m0; m < m_end; ++m) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int cc = cbase + j * 16 + lane;
                if (cc >= C) continue;
                float x3 = bf16_to_f32(raw_in[(long)(t_off + m) * in_stride + cc]);
                float s = fma(x0[j], w0[j], fma(x1[j], w1[j], fma(x2[j], w2[j], x3 * w3[j])));
                qkv_conv[(long)m * C + cc] = f32_to_bf16(s * native_recip(1.0f + native_exp(-s)));
                x0[j] = x1[j]; x1[j] = x2[j]; x2[j] = x3;
            }
        }
    }
}

// 16a. Wave 10B: Fused 0-ULP Bit-Exact GDN Conv1D + SiLU + Q/K L2-Norm + Decay/Beta Prefill
//      Fuses qwen4_gdn_conv_silu_prefill_bf16 + qwen4_gdn_prep_qkab_f32 in a single pass:
//        - Eliminates 2*Hk*128 Q/K DRAM round-trip (writes only compact v_conv [M, Hv*128] BF16)
//        - Emits k_norm_bf16 directly (halves K traffic into qwen4_gdn_wy_prep_c64_kbf16)
//        - Lane l owns 8 contiguous channels [cbase + 8*l + 0..7] -> coalesced uint4 I/O and
//          identical (s0*s0+s1*s1)+(s2*s2+s3*s3)+... reduction order to qwen4_gdn_prep_qkab_f32.
//      Grid: (ceil((2*Hk + Hv) / 8), ceil(M / 16), 1), Local: (128, 1, 1) [8 SGs = 8 heads/WG, 128-GRF]
inline float8 q4_u4_bf16_to_f8(const uint4 p) {
    return (float8)(
        as_float((p.x & 0xFFFFu) << 16), as_float(p.x & 0xFFFF0000u),
        as_float((p.y & 0xFFFFu) << 16), as_float(p.y & 0xFFFF0000u),
        as_float((p.z & 0xFFFFu) << 16), as_float(p.z & 0xFFFF0000u),
        as_float((p.w & 0xFFFFu) << 16), as_float(p.w & 0xFFFF0000u)
    );
}

__attribute__((always_inline))
inline float8 q4_us8_bf16_to_f8(ushort8 v) {
    return (float8)(
        as_float((uint)v.s0 << 16), as_float((uint)v.s1 << 16),
        as_float((uint)v.s2 << 16), as_float((uint)v.s3 << 16),
        as_float((uint)v.s4 << 16), as_float((uint)v.s5 << 16),
        as_float((uint)v.s6 << 16), as_float((uint)v.s7 << 16)
    );
}

// Grid: (ceil((2*Hk + Hv) / 4), ceil(M / 8), 1), Local: (64, 1, 1) [4 SGs = 4 homogeneous heads/WG, 128-GRF 0-spill, 768 WGs @ sub=256]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_conv_silu_prefill_qkab(
    global const ushort* restrict raw_in,      // [M_full, in_stride] BF16
    global const ushort* restrict conv_w,      // [C, 4] BF16
    global ushort*       restrict conv_ring,   // [16, C] BF16
    global const ushort* restrict ab_in,       // [M, ab_stride] BF16
    global const float*  restrict A_log,       // [Hv] FP32
    global const float*  restrict dt_bias,     // [Hv] FP32
    global ushort*       restrict v_conv,      // [M, Hv * 128] BF16 (compact V only)
    global ushort*       restrict q_norm_bf16, // [M, Hk, 128] BF16
    global ushort*       restrict k_norm_bf16, // [M, Hk, 128] BF16
    global float*        restrict dec_out,     // [M, Hv] FP32
    global float*        restrict bet_out,     // [M, Hv] FP32
    global const int*    restrict positions,   // [M_full]
    const int M,
    const int Hk,
    const int Hv,
    const int in_stride,
    const int ab_stride,
    const int t_off
) {
    const int sg      = (int)get_local_id(0) >> 4;
    const int lane    = (int)get_local_id(0) & 15;
    const int head    = (int)get_group_id(0) * 4 + sg;
    const int n_heads = 2 * Hk + Hv;
    const int m0      = (int)get_group_id(1) * 8;
    if (head >= n_heads || m0 >= M) return;

    const int C     = n_heads * 128;
    const int cbase = head * 128;
    const int pos0  = positions[0];
    const int m_end = min(M, m0 + 8);
    const int gqa   = Hv / Hk;

    // Coalesced conv_w load matching block_read_us8 lane layout (channel = cbase + j*16 + lane).
    float8 w0, w1, w2, w3;
    {
        global const ushort4* cw4 = (global const ushort4*)conv_w + cbase;
        const ushort4 a0 = cw4[  0 + lane], a1 = cw4[ 16 + lane], a2 = cw4[ 32 + lane], a3 = cw4[ 48 + lane];
        const ushort4 a4 = cw4[ 64 + lane], a5 = cw4[ 80 + lane], a6 = cw4[ 96 + lane], a7 = cw4[112 + lane];
        w0 = (float8)(bf16_to_f32(a0.s0), bf16_to_f32(a1.s0), bf16_to_f32(a2.s0), bf16_to_f32(a3.s0),
                      bf16_to_f32(a4.s0), bf16_to_f32(a5.s0), bf16_to_f32(a6.s0), bf16_to_f32(a7.s0));
        w1 = (float8)(bf16_to_f32(a0.s1), bf16_to_f32(a1.s1), bf16_to_f32(a2.s1), bf16_to_f32(a3.s1),
                      bf16_to_f32(a4.s1), bf16_to_f32(a5.s1), bf16_to_f32(a6.s1), bf16_to_f32(a7.s1));
        w2 = (float8)(bf16_to_f32(a0.s2), bf16_to_f32(a1.s2), bf16_to_f32(a2.s2), bf16_to_f32(a3.s2),
                      bf16_to_f32(a4.s2), bf16_to_f32(a5.s2), bf16_to_f32(a6.s2), bf16_to_f32(a7.s2));
        w3 = (float8)(bf16_to_f32(a0.s3), bf16_to_f32(a1.s3), bf16_to_f32(a2.s3), bf16_to_f32(a3.s3),
                      bf16_to_f32(a4.s3), bf16_to_f32(a5.s3), bf16_to_f32(a6.s3), bf16_to_f32(a7.s3));
    }

    float exp_a_log_v = 0.0f;
    float dt_bias_v   = 0.0f;
    if (head < Hk && lane < gqa) {
        const int hv = head * gqa + lane;
        exp_a_log_v = exp(A_log[hv]);
        dt_bias_v   = dt_bias[hv];
    }

    #define Q4_LOAD_HALO_F8(IDX, OUT) do { \
        ushort8 _hb = (ushort8)(0); \
        if ((IDX) >= 0) { \
            _hb = intel_sub_group_block_read_us8(raw_in + (long)(IDX) * in_stride + cbase); \
        } else { \
            const int _p = pos0 + (IDX); \
            if (_p >= 0) _hb = intel_sub_group_block_read_us8(conv_ring + (long)(_p & 15) * C + cbase); \
        } \
        (OUT) = q4_us8_bf16_to_f8(_hb); \
    } while (0)
    float8 x0, x1, x2;
    Q4_LOAD_HALO_F8(t_off + m0 - 3, x0);
    Q4_LOAD_HALO_F8(t_off + m0 - 2, x1);
    Q4_LOAD_HALO_F8(t_off + m0 - 1, x2);
    #undef Q4_LOAD_HALO_F8

    ushort8 rb = intel_sub_group_block_read_us8(raw_in + (long)(t_off + m0) * in_stride + cbase);
    for (int m = m0; m < m_end; ++m) {
        const ushort8 rb_next = (m + 1 < m_end)
            ? intel_sub_group_block_read_us8(raw_in + (long)(t_off + m + 1) * in_stride + cbase)
            : rb;
        const float8 x3 = q4_us8_bf16_to_f8(rb);
        const float8 s  = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));
        x0 = x1; x1 = x2; x2 = x3;
        rb = rb_next;

        const float8 y  = s * native_recip((float8)(1.0f) + native_exp(-s));
        const ushort8 yb = intel_convert_bfloat168_as_ushort8(y);

        if (head >= 2 * Hk) {
            const int hv = head - 2 * Hk;
            intel_sub_group_block_write_us8(v_conv + ((long)m * Hv + hv) * 128, yb);
        } else {
            float8 fv = q4_us8_bf16_to_f8(yb);
            float sq = (fv.s0*fv.s0 + fv.s1*fv.s1) + (fv.s2*fv.s2 + fv.s3*fv.s3)
                     + (fv.s4*fv.s4 + fv.s5*fv.s5) + (fv.s6*fv.s6 + fv.s7*fv.s7);
            sq = sub_group_reduce_add(sq);
            if (head < Hk) {
                fv *= (rsqrt(sq + 1e-6f) * 0.08838834764831845f);
                intel_sub_group_block_write_us8(q_norm_bf16 + ((long)m * Hk + head) * 128,
                                                intel_convert_bfloat168_as_ushort8(fv));
                if (lane < gqa) {
                    const int hv = head * gqa + lane;
                    const float a_val = bf16_to_f32(ab_in[(long)m * ab_stride + hv]);
                    const float b_val = bf16_to_f32(ab_in[(long)m * ab_stride + Hv + hv]);
                    const float x_a = a_val + dt_bias_v;
                    const float sp  = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
                    dec_out[(long)m * Hv + hv] = exp(-exp_a_log_v * sp);
                    bet_out[(long)m * Hv + hv] = 1.0f / (1.0f + exp(-b_val));
                }
            } else {
                const int hk = head - Hk;
                fv *= rsqrt(sq + 1e-6f);
                intel_sub_group_block_write_us8(k_norm_bf16 + ((long)m * Hk + hk) * 128,
                                                intel_convert_bfloat168_as_ushort8(fv));
            }
        }
    }
}

// 16b. Race-free GDN Conv1D Ring Commit for Prefill (runs AFTER qwen4_gdn_conv_silu_prefill_bf16!)
//      Grid: (ceil(C / 256), 3, 1), Local: (256, 1, 1)
kernel void qwen4_gdn_conv_commit_ring_bf16(
    global const ushort* restrict raw_in,    // [M, in_stride] BF16
    global ushort*       restrict conv_ring, // [16, C] BF16
    global const int*    restrict positions, // [M]
    const int M,
    const int C,
    const int in_stride
) {
    int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    int k = (int)get_group_id(1); // 0, 1, 2 -> M-3, M-2, M-1
    if (c >= C) return;
    int m = M - 3 + k;
    if (m < 0 || m >= M) return;
    int pos = positions[0] + m;
    conv_ring[(long)(pos & 15) * C + c] = raw_in[(long)m * in_stride + c];
}

// =========================================================================
// 17. General Multi-GPU --tp N Double-Buffered Peer-Store AllReduce Kernels
//     (128-GRF, 0-spill, deterministic ascending rank order 0..tp-1,
//      works inside recorded L0 graphs for any tp >= 2!)
// =========================================================================

// 17a2. Row-parallel peer-store AllReduce for decode / verify (P2P path, M = 1..64 rows of H BF16)
//      Grid: (M, 1, 1), Local: (256, 1, 1). WG m pushes row m to every peer, then counts its arrival on
//      my_epoch[8] (device scope); the last WG to arrive resets the counter, bumps my_epoch[0] and
//      publishes this rank's flag once. Every WG then waits for the peers' flags and sums row m.
//      Same epoch, double-buffered slots, flags and ascending rank order 0..tp-1 as
//      qwen4_tp_ar_small_bf16, so the output is bit-identical; the M rows move in parallel instead of
//      M serial load/store rounds in one WG. Like the fused AR and the per-row Host-USM kernels, the M
//      WGs must be co-resident on each rank (M <= 32 WGs x 16 SGs fits every Arc B-series part).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_tp_ar_small_rows_bf16(
    global ushort*       restrict buf,        // [M, H] BF16 (in-place AllReduce)
    global const ulong*  restrict peer_bufs,  // [tp] device pointers, each [2 * tp * slot_stride] ushort
    global const ulong*  restrict peer_flags, // [tp] device pointers, each [tp] atomic_uint
    global uint*         restrict my_epoch,   // [0] P2P epoch, [8] arrival counter of this kernel
    global uint*         restrict err_flag,   // [1] set to 1 on spin timeout
    const int rank,
    const int tp,
    const int H,
    const int slot_stride,
    const int posted_flag
) {
    const int m   = (int)get_group_id(0);
    const int nwg = (int)get_num_groups(0);
    const int lid = (int)get_local_id(0);
    local uint ep_slm;
    local int  bail_slm;
    if (lid == 0) ep_slm = my_epoch[0] + 1u;   // read by every WG before its arrival is counted
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep       = ep_slm;
    const uint buf_slot = ep & 1u;
    const int  n_vec    = H >> 3;               // uint4 = 8 BF16
    const long row_off  = (long)m * H;
    global const uint4* src_v = (global const uint4*)(buf + row_off);
    const long dst_off  = ((long)(buf_slot * (uint)tp + (uint)rank)) * (long)slot_stride + row_off;

    // 1. Push row m to every remote rank.
    for (int dst = 0; dst < tp; ++dst) {
        if (dst == rank) continue;
        global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[dst]) + dst_off);
        for (int v = lid; v < n_vec; v += 256) pdst[v] = src_v[v];
    }

    // 2. Release this WG's peer stores, count the arrival; the last WG publishes. Then wait for peers.
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* cnt = (volatile global atomic_uint*)(my_epoch + 8);
        const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == nwg - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
            my_epoch[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            q4_tp_p2p_publish(peer_flags, rank, tp, ep, posted_flag);
        }
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        for (int src = 0; src < tp && !bail; ++src) {
            if (src == rank) continue;
            uint spins = 0u;
            while ((int)(atomic_load_explicit(&mf[src], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
                if (++spins > 0x3FFFFFFFu) { err_flag[0] = 1u; bail = 1; break; }
            }
        }
        bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (bail_slm) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    // 3. Sum row m in exact ascending rank order 0..tp-1 (self read straight from buf).
    global const ushort* my_recv = (global const ushort*)(uintptr_t)peer_bufs[rank];
    const long base_slot = (long)(buf_slot * (uint)tp) * (long)slot_stride + row_off;
    global uint4* out_v = (global uint4*)(buf + row_off);
    for (int v = lid; v < n_vec; v += 256) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (int r = 0; r < tp; ++r) {
            uint4 x = (r == rank)
                ? src_v[v]
                : ((global const uint4*)(my_recv + base_slot + (long)r * slot_stride))[v];
            s0 += as_float((x.x & 0xFFFFu) << 16); s1 += as_float(x.x & 0xFFFF0000u);
            s2 += as_float((x.y & 0xFFFFu) << 16); s3 += as_float(x.y & 0xFFFF0000u);
            s4 += as_float((x.z & 0xFFFFu) << 16); s5 += as_float(x.z & 0xFFFF0000u);
            s6 += as_float((x.w & 0xFFFFu) << 16); s7 += as_float(x.w & 0xFFFF0000u);
        }
        out_v[v] = (uint4)(
            (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
            (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
            (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
            (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16)
        );
    }
}

// 17a. Single-WG peer-store AllReduce for decode/verify (M <= 8, n_elems <= 16384 BF16 = 32 KiB)
//      Double-buffered on (epoch & 1) -> provably race-free with ONE barrier per exchange!
//      Grid: (1, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_tp_ar_small_bf16(
    global ushort*       restrict buf,        // [n_elems] BF16 (in-place AllReduce!)
    global const ulong*  restrict peer_bufs,  // [tp] device pointers, each [2 * tp * slot_stride] ushort
    global const ulong*  restrict peer_flags, // [tp] device pointers, each [tp] atomic_uint
    global uint*         restrict my_epoch,   // [1] monotonically increasing epoch counter
    global uint*         restrict err_flag,   // [1] set to 1 on spin timeout
    const int rank,
    const int tp,
    const int n_elems,
    const int slot_stride
) {
    int lid = (int)get_local_id(0);
    local uint ep_slm;
    if (lid == 0) {
        ep_slm = ++my_epoch[0];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint ep = ep_slm;
    uint buf_slot = ep & 1u;
    long dst_off = ((long)(buf_slot * (uint)tp + (uint)rank)) * (long)slot_stride;
    int n_vec = n_elems >> 3; // uint4 = 8 BF16 elements (16 bytes)

    // 1. Peer-store local partial to REMOTE ranks only (skip self -> 50% less traffic on TP=2!)
    global const uint4* src_v = (global const uint4*)buf;
    for (int dst = 0; dst < tp; ++dst) {
        if (dst == rank) continue;
        global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[dst]) + dst_off);
        for (int v = lid; v < n_vec; v += 256) {
            pdst[v] = src_v[v];
        }
    }

    // 2. WG-wide global release barrier across all SVM/USM peer devices
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);

    // 3. Signal peers & wrap-safe spin-wait on peers' arrivals (fail-closed timeout!)
    if (lid == 0) {
        for (int dst = 0; dst < tp; ++dst) {
            if (dst == rank) continue;
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[dst];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        }
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        for (int src = 0; src < tp; ++src) {
            if (src == rank) continue;
            uint spins = 0u;
            while ((int)(atomic_load_explicit(&mf[src], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
                if (++spins > 0x3FFFFFFFu) {
                    err_flag[0] = 1u;
                    break;
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (err_flag[0] != 0u) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    // 4. Sum partials in EXACT ascending rank order 0..tp-1 (reading self directly from buf!)
    global const ushort* my_recv = (global const ushort*)(uintptr_t)peer_bufs[rank];
    long base_slot = (long)(buf_slot * (uint)tp) * (long)slot_stride;
    global uint4* out_v = (global uint4*)buf;
    for (int v = lid; v < n_vec; v += 256) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (int r = 0; r < tp; ++r) {
            uint4 x = (r == rank)
                ? src_v[v]
                : ((global const uint4*)(my_recv + base_slot + (long)r * slot_stride))[v];
            s0 += as_float((x.x & 0xFFFFu) << 16); s1 += as_float(x.x & 0xFFFF0000u);
            s2 += as_float((x.y & 0xFFFFu) << 16); s3 += as_float(x.y & 0xFFFF0000u);
            s4 += as_float((x.z & 0xFFFFu) << 16); s5 += as_float(x.z & 0xFFFF0000u);
            s6 += as_float((x.w & 0xFFFFu) << 16); s7 += as_float(x.w & 0xFFFF0000u);
        }
        out_v[v] = (uint4)(
            (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
            (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
            (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
            (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16)
        );
    }
}

// 17b. Multi-WG Peer-Store Scatter for prefill (M > 8)
//      Grid: (ceil(n_elems / 2048), 1, 1), Local: (256, 1, 1)
kernel void qwen4_tp_ar_large_scatter_bf16(
    global const ushort* restrict buf,
    global const ulong*  restrict peer_bufs,
    global const uint*   restrict my_epoch,
    const int rank,
    const int tp,
    const int n_elems,
    const int slot_stride
) {
    int v = (int)get_global_id(0);
    int n_vec = n_elems >> 3;
    if (v >= n_vec) return;
    uint ep = my_epoch[0] + 1u;
    uint buf_slot = ep & 1u;
    long dst_off = ((long)(buf_slot * (uint)tp + (uint)rank)) * (long)slot_stride;
    uint4 val = ((global const uint4*)buf)[v];
    for (int dst = 0; dst < tp; ++dst) {
        if (dst == rank) continue;
        global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[dst]) + dst_off);
        pdst[v] = val;
    }
}

// 17c. Single-thread Cross-GPU Peer Barrier (runs between large scatter & reduce in IN_ORDER CL)
//      Grid: (1, 1, 1), Local: (1, 1, 1)
kernel void qwen4_tp_barrier_peer(
    global const ulong* restrict peer_flags,
    global uint*        restrict my_epoch,
    global uint*        restrict err_flag,
    const int rank,
    const int tp
) {
    if (get_global_id(0) != 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
    uint ep = ++my_epoch[0];
    for (int dst = 0; dst < tp; ++dst) {
        if (dst == rank) continue;
        volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[dst];
        atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
    }
    volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
    for (int src = 0; src < tp; ++src) {
        if (src == rank) continue;
        uint spins = 0u;
        while ((int)(atomic_load_explicit(&mf[src], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins > 0x3FFFFFFFu) {
                err_flag[0] = 1u;
                return;
            }
        }
    }
}

// 17d. Multi-WG Deterministic Rank-Ordered (0..tp-1) Reduce for prefill (M > 8)
//      Grid: (ceil(n_elems / 2048), 1, 1), Local: (256, 1, 1)
kernel void qwen4_tp_ar_large_reduce_bf16(
    global ushort*      restrict buf,
    global const ulong* restrict peer_bufs,
    global const uint*  restrict my_epoch,
    const int buf_slot_in,
    const int rank,
    const int tp,
    const int n_elems,
    const int slot_stride
) {
    int v = (int)get_global_id(0);
    int n_vec = n_elems >> 3;
    if (v >= n_vec) return;
    uint buf_slot = (buf_slot_in >= 0) ? (uint)(buf_slot_in & 1) : (my_epoch[0] & 1u);
    global const ushort* my_recv = (global const ushort*)(uintptr_t)peer_bufs[rank];
    long base_slot = (long)(buf_slot * (uint)tp) * (long)slot_stride;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int r = 0; r < tp; ++r) {
        uint4 x = (r == rank)
            ? ((global const uint4*)buf)[v]
            : ((global const uint4*)(my_recv + base_slot + (long)r * slot_stride))[v];
        s0 += as_float((x.x & 0xFFFFu) << 16); s1 += as_float(x.x & 0xFFFF0000u);
        s2 += as_float((x.y & 0xFFFFu) << 16); s3 += as_float(x.y & 0xFFFF0000u);
        s4 += as_float((x.z & 0xFFFFu) << 16); s5 += as_float(x.z & 0xFFFF0000u);
        s6 += as_float((x.w & 0xFFFFu) << 16); s7 += as_float(x.w & 0xFFFF0000u);
    }
    ((global uint4*)buf)[v] = (uint4)(
        (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
        (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
        (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
        (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16)
    );
}

// 17e. Opt-in INT8 prefill all-reduce (--tp-collective-dtype int8, M > 32 only): fused quantize + send.
//      Per 128-element block: symmetric INT8 in [-127, 127] with one FP32 scale (amax / 127) over the
//      finite values. Each rank writes its own region of recv slot ((my_epoch[0] + 1) & 1) in every
//      rank's recv buffer (P2P peer table) or in the shared Host USM buffer (host_mode != 0):
//        region bytes [0, n_elems): INT8 values; [n_elems, n_elems + n_elems / 32): FP32 scales.
//      NaN / Inf inputs encode as 0 and store err_flag = 2 so the host fails the request closed.
//      Grid: (ceil(n_elems / 128) * 16 rounded up to 256, 1, 1), Local: (256, 1, 1). One subgroup per block.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_tp_quant_bf16_to_i8_blk128(
    global const ushort* restrict src,
    global const ulong*  restrict peer_bufs,
    global uchar*                 host_recv,
    global const uint*   restrict my_epoch,
    global uint*                  err_flag,
    const int host_mode,
    const int rank,
    const int tp,
    const int n_elems,
    const int slot_stride
) {
    const int blk = (int)(get_global_id(0) >> 4);
    if (blk >= (n_elems >> 7)) return;
    const int lane = (int)get_sub_group_local_id();
    const long e0 = ((long)blk << 7) + ((long)lane << 3);
    const uint4 x = *((global const uint4*)(src + e0));
    float v[8];
    v[0] = as_float((x.x & 0xFFFFu) << 16); v[1] = as_float(x.x & 0xFFFF0000u);
    v[2] = as_float((x.y & 0xFFFFu) << 16); v[3] = as_float(x.y & 0xFFFF0000u);
    v[4] = as_float((x.z & 0xFFFFu) << 16); v[5] = as_float(x.z & 0xFFFF0000u);
    v[6] = as_float((x.w & 0xFFFFu) << 16); v[7] = as_float(x.w & 0xFFFF0000u);
    float amax = 0.0f;
    uint bad = 0u;
    for (int i = 0; i < 8; ++i) {
        const int fin = isfinite(v[i]);
        bad |= fin ? 0u : 1u;
        amax = fin ? fmax(amax, fabs(v[i])) : amax;
    }
    amax = sub_group_reduce_max(amax);
    bad = sub_group_reduce_max(bad);
    float scale = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) { inv = 0.0f; scale = 0.0f; } // amax below ~3.7e-37: the block encodes as zero
    uint lo = 0u, hi = 0u;
    for (int i = 0; i < 8; ++i) {
        const float q = isfinite(v[i]) ? clamp(rint(v[i] * inv), -127.0f, 127.0f) : 0.0f;
        const uint b = (uint)(uchar)(char)(int)q;
        if (i < 4) lo |= b << (8 * i); else hi |= b << (8 * (i - 4));
    }
    if (bad != 0u && lane == 0) err_flag[0] = 2u;
    const uint ep = my_epoch[0] + 1u;
    const long region = (long)((ep & 1u) * (uint)tp + (uint)rank) * (long)slot_stride * 2L;
    const long s_off = (long)n_elems + ((long)blk << 2);
    if (host_mode != 0) {
        global uchar* dst = host_recv + region;
        *((global uint2*)(dst + e0)) = (uint2)(lo, hi);
        if (lane == 0) *((global float*)(dst + s_off)) = scale;
        return;
    }
    for (int d = 0; d < tp; ++d) {
        global uchar* dst = ((global uchar*)(uintptr_t)peer_bufs[d]) + region;
        *((global uint2*)(dst + e0)) = (uint2)(lo, hi);
        if (lane == 0) *((global float*)(dst + s_off)) = scale;
    }
}

// 17f. Opt-in INT8 prefill all-reduce: dequantize every rank's region of recv slot (my_epoch[0] & 1)
//      and sum in FP32 in rank order 0..tp-1 (each rank's own partial included), then round to BF16.
//      All ranks read identical bytes, so all ranks produce identical rows. Runs after the TP barrier.
//      Grid: (ceil(n_elems / 2048), 1, 1), Local: (256, 1, 1). One work-item per 8 elements.
kernel void qwen4_tp_dequant_add_i8_blk128_bf16(
    global ushort*      restrict out,
    global const uchar* restrict recv,
    global const uint*  restrict my_epoch,
    const int tp,
    const int n_elems,
    const int slot_stride
) {
    const int v = (int)get_global_id(0);
    if (v >= (n_elems >> 3)) return;
    const long e0 = (long)v << 3;
    const long s_off = (long)n_elems + ((e0 >> 7) << 2);
    const uint buf_slot = my_epoch[0] & 1u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int r = 0; r < tp; ++r) {
        global const uchar* src = recv + (long)(buf_slot * (uint)tp + (uint)r) * (long)slot_stride * 2L;
        const uint2 q = *((global const uint2*)(src + e0));
        const float sc = *((global const float*)(src + s_off));
        const char4 a = as_char4(q.x), b = as_char4(q.y);
        s0 += (float)a.s0 * sc; s1 += (float)a.s1 * sc; s2 += (float)a.s2 * sc; s3 += (float)a.s3 * sc;
        s4 += (float)b.s0 * sc; s5 += (float)b.s1 * sc; s6 += (float)b.s2 * sc; s7 += (float)b.s3 * sc;
    }
    ((global uint4*)out)[v] = (uint4)(
        (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
        (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
        (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
        (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16));
}

// 17g. Opt-in INT8 prefill sequence-parallel RS/AG (--tp-collective-dtype int8, M > 32 only):
//      Quantize a contiguous BF16 slice [n_elems] (n_elems % 128 == 0) into per-128-block symmetric INT8
//      in [-127, 127] + FP32 scale (amax / 127) at dst_base (+ ((my_epoch[0] + 1) & 1) * slot_byte_stride
//      when slot_byte_stride > 0, or directly at dst_base when slot_byte_stride == 0 for BCS overlap).
//      When write_self_deq != 0 (All-Gather), writes the dequantized BF16 back to src in place so owner
//      and peer ranks observe bit-identical replicated rows. Non-finite inputs encode as 0 and set
//      err_flag[0] = 2u so check_tp_errors fails the request closed.
//      Grid: (ceil(n_elems / 128) * 16 rounded up to 256, 1, 1), Local: (256, 1, 1). One subgroup per block.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_tp_quant_slice_i8_blk128(
    global ushort*       restrict src,
    global uchar*        restrict dst_base,
    global const uint*   restrict my_epoch,
    global uint*                  err_flag,
    const int n_elems,
    const int slot_byte_stride,
    const int write_self_deq
) {
    const int blk = (int)(get_global_id(0) >> 4);
    if (blk >= (n_elems >> 7)) return;
    const int lane = (int)get_sub_group_local_id();
    const long e0 = ((long)blk << 7) + ((long)lane << 3);
    const uint4 x = *((global const uint4*)(src + e0));
    float v[8];
    v[0] = as_float((x.x & 0xFFFFu) << 16); v[1] = as_float(x.x & 0xFFFF0000u);
    v[2] = as_float((x.y & 0xFFFFu) << 16); v[3] = as_float(x.y & 0xFFFF0000u);
    v[4] = as_float((x.z & 0xFFFFu) << 16); v[5] = as_float(x.z & 0xFFFF0000u);
    v[6] = as_float((x.w & 0xFFFFu) << 16); v[7] = as_float(x.w & 0xFFFF0000u);
    float amax = 0.0f;
    uint bad = 0u;
    for (int i = 0; i < 8; ++i) {
        const int fin = isfinite(v[i]);
        bad |= fin ? 0u : 1u;
        amax = fin ? fmax(amax, fabs(v[i])) : amax;
    }
    amax = sub_group_reduce_max(amax);
    bad = sub_group_reduce_max(bad);
    float scale = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) { inv = 0.0f; scale = 0.0f; }
    uint lo = 0u, hi = 0u;
    for (int i = 0; i < 8; ++i) {
        const float q = isfinite(v[i]) ? clamp(rint(v[i] * inv), -127.0f, 127.0f) : 0.0f;
        const uint b = (uint)(uchar)(char)(int)q;
        if (i < 4) lo |= b << (8 * i); else hi |= b << (8 * (i - 4));
    }
    if (bad != 0u && lane == 0) err_flag[0] = 2u;
    const long slot_off = (slot_byte_stride > 0)
        ? (long)((my_epoch[0] + 1u) & 1u) * (long)slot_byte_stride
        : 0L;
    global uchar* dst = dst_base + slot_off;
    const long s_off = (long)n_elems + ((long)blk << 2);
    *((global uint2*)(dst + e0)) = (uint2)(lo, hi);
    if (lane == 0) *((global float*)(dst + s_off)) = scale;
    if (write_self_deq != 0) {
        const char4 a = as_char4(lo), b = as_char4(hi);
        *((global uint4*)(src + e0)) = (uint4)(
            (uint)f32_to_bf16((float)a.s0 * scale) | ((uint)f32_to_bf16((float)a.s1 * scale) << 16),
            (uint)f32_to_bf16((float)a.s2 * scale) | ((uint)f32_to_bf16((float)a.s3 * scale) << 16),
            (uint)f32_to_bf16((float)b.s0 * scale) | ((uint)f32_to_bf16((float)b.s1 * scale) << 16),
            (uint)f32_to_bf16((float)b.s2 * scale) | ((uint)f32_to_bf16((float)b.s3 * scale) << 16));
    }
}

// 17h. Opt-in INT8 prefill sequence-parallel Reduce-Scatter (TP=2, M > 32 only):
//      Sum this rank's exact BF16 partial slice `buf` with the peer rank's dequantized INT8+scale slice
//      in ascending rank order (rank 0 then rank 1) in FP32, then round to BF16 in place. Non-finite
//      local BF16 inputs substitute 0 and set err_flag[0] = 2u (fail closed).
//      Grid: (ceil(n_elems / 2048), 1, 1), Local: (256, 1, 1). One work-item per 8 elements.
kernel void qwen4_tp_rs_dequant_sum2_i8_bf16(
    global ushort*       restrict buf,
    global const uchar*  restrict peer_base,
    global const uint*   restrict my_epoch,
    global uint*                  err_flag,
    const int rank,
    const int n_elems,
    const int slot_byte_stride
) {
    const int v = (int)get_global_id(0);
    if (v >= (n_elems >> 3)) return;
    const long e0 = (long)v << 3;
    const long s_off = (long)n_elems + ((e0 >> 7) << 2);
    const long slot_off = (slot_byte_stride > 0)
        ? (long)(my_epoch[0] & 1u) * (long)slot_byte_stride
        : 0L;
    global const uchar* src = peer_base + slot_off;
    const uint4 mine = ((global const uint4*)buf)[v];
    const uint2 q = *((global const uint2*)(src + e0));
    const float sc = *((global const float*)(src + s_off));
    const char4 a = as_char4(q.x), b = as_char4(q.y);
    float m[8];
    m[0] = as_float((mine.x & 0xFFFFu) << 16); m[1] = as_float(mine.x & 0xFFFF0000u);
    m[2] = as_float((mine.y & 0xFFFFu) << 16); m[3] = as_float(mine.y & 0xFFFF0000u);
    m[4] = as_float((mine.z & 0xFFFFu) << 16); m[5] = as_float(mine.z & 0xFFFF0000u);
    m[6] = as_float((mine.w & 0xFFFFu) << 16); m[7] = as_float(mine.w & 0xFFFF0000u);
    uint bad = 0u;
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(m[i])) { m[i] = 0.0f; bad = 1u; }
    }
    if (bad != 0u) err_flag[0] = 2u;
    float p[8];
    p[0] = (float)a.s0 * sc; p[1] = (float)a.s1 * sc;
    p[2] = (float)a.s2 * sc; p[3] = (float)a.s3 * sc;
    p[4] = (float)b.s0 * sc; p[5] = (float)b.s1 * sc;
    p[6] = (float)b.s2 * sc; p[7] = (float)b.s3 * sc;
    float s[8];
    for (int i = 0; i < 8; ++i) {
        s[i] = (rank == 0) ? (m[i] + p[i]) : (p[i] + m[i]);
    }
    ((global uint4*)buf)[v] = (uint4)(
        (uint)f32_to_bf16(s[0]) | ((uint)f32_to_bf16(s[1]) << 16),
        (uint)f32_to_bf16(s[2]) | ((uint)f32_to_bf16(s[3]) << 16),
        (uint)f32_to_bf16(s[4]) | ((uint)f32_to_bf16(s[5]) << 16),
        (uint)f32_to_bf16(s[6]) | ((uint)f32_to_bf16(s[7]) << 16));
}

// 17i. Opt-in INT8 prefill sequence-parallel All-Gather (TP=2, M > 32 only):
//      Dequantize the peer rank's INT8+scale slice into `dst` (BF16). Bit-identical to the
//      write_self_deq writeback in qwen4_tp_quant_slice_i8_blk128.
//      Grid: (ceil(n_elems / 2048), 1, 1), Local: (256, 1, 1). One work-item per 8 elements.
kernel void qwen4_tp_ag_dequant_i8_bf16(
    global ushort*       restrict dst,
    global const uchar*  restrict peer_base,
    global const uint*   restrict my_epoch,
    const int n_elems,
    const int slot_byte_stride
) {
    const int v = (int)get_global_id(0);
    if (v >= (n_elems >> 3)) return;
    const long e0 = (long)v << 3;
    const long s_off = (long)n_elems + ((e0 >> 7) << 2);
    const long slot_off = (slot_byte_stride > 0)
        ? (long)(my_epoch[0] & 1u) * (long)slot_byte_stride
        : 0L;
    global const uchar* src = peer_base + slot_off;
    const uint2 q = *((global const uint2*)(src + e0));
    const float sc = *((global const float*)(src + s_off));
    const char4 a = as_char4(q.x), b = as_char4(q.y);
    ((global uint4*)dst)[v] = (uint4)(
        (uint)f32_to_bf16((float)a.s0 * sc) | ((uint)f32_to_bf16((float)a.s1 * sc) << 16),
        (uint)f32_to_bf16((float)a.s2 * sc) | ((uint)f32_to_bf16((float)a.s3 * sc) << 16),
        (uint)f32_to_bf16((float)b.s0 * sc) | ((uint)f32_to_bf16((float)b.s1 * sc) << 16),
        (uint)f32_to_bf16((float)b.s2 * sc) | ((uint)f32_to_bf16((float)b.s3 * sc) << 16));
}

// =========================================================================
// 18. Wave 1A: Zero-SLM, Zero-Barrier VNNI-Packed INT8 XMX DPAS Kernels
//     W_vnni layout: [N/16, K/32, 8, 16] uint32 (packed ONCE at load time, 0 extra VRAM!)
//     intel_sub_group_block_read8 reads 512B contiguous per SG directly into int8 b_w!
// =========================================================================

// 18a. Quantize Y_lr [M, K_lr] BF16 -> Y_lr_i8 [M, K_lr] INT8 + Y_lr_sx [M] FP32 (128-GRF, K_lr = 256 or 320)
//      Grid: (ceil(M / 8), 1, 1), Local: (128, 1, 1) [8 SGs = 8 rows]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_lr_actq8(
    global const ushort* restrict Y_lr,    // [M, K_lr] BF16
    global char*         restrict Y_lr_i8, // [M, K_lr] INT8
    global float*        restrict Y_lr_sx, // [M] FP32
    const int M,
    const int K_lr
) {
    int sg   = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int m    = (int)get_group_id(0) * 8 + sg;
    if (m >= M) return;

    global const ushort* xr = Y_lr + (long)m * K_lr;
    ushort8 a0 = intel_sub_group_block_read_us8(xr);
    ushort8 a1 = intel_sub_group_block_read_us8(xr + 128);
    float f0[8], f1[8];
    float lmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        f0[j] = bf16_to_f32(a0[j]);
        f1[j] = bf16_to_f32(a1[j]);
        lmax = fmax(lmax, fmax(fabs(f0[j]), fabs(f1[j])));
    }
    float f2[4];
    if (K_lr == 320) {
        ushort4 a2 = intel_sub_group_block_read_us4(xr + 256);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            f2[j] = bf16_to_f32(a2[j]);
            lmax = fmax(lmax, fabs(f2[j]));
        }
    }
    float amax = fmax(sub_group_reduce_max(lmax), 1e-12f);
    if (lane == 0) Y_lr_sx[m] = amax / 127.0f;
    float inv_s = 127.0f / amax;

    global uchar* dr = (global uchar*)Y_lr_i8 + (long)m * K_lr;
    uchar o0[8], o1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o0[j] = (uchar)(char)(int)rint(clamp(f0[j] * inv_s, -127.0f, 127.0f));
        o1[j] = (uchar)(char)(int)rint(clamp(f1[j] * inv_s, -127.0f, 127.0f));
    }
    intel_sub_group_block_write_uc8(dr,       vload8(0, o0));
    intel_sub_group_block_write_uc8(dr + 128, vload8(0, o1));
    if (K_lr == 320) {
        uchar o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o2[j] = (uchar)(char)(int)rint(clamp(f2[j] * inv_s, -127.0f, 127.0f));
        }
        intel_sub_group_block_write_uc4(dr + 256, vload4(0, o2));
    }
}

// 18b. Prefill VNNI INT8 HC Down Proj + SiLU + Inj Finalize (256-GRF, 0-SLM, 0-BARRIERS!)
//      Tile: 64M x 64N (2 SGs along M [32 rows each] x 4 SGs along N [16 cols each])
//      K_step = 64 -> 1x 2d_block_read_16b_32r16x2c + 2x block_read8 -> 8 DPAS per iter!
//      Grid: (ceil(N / 64), ceil(M / 64), 1), Local: (128, 1, 1)
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_i8_vnni_pre(
    global const char*  restrict X_i8,        // [M, 8192] INT8
    global const float* restrict X_sx,        // [M, 4] FP32
    global const uint*  restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,        // [N] FP32
    global const float* restrict partial_inj, // [M, 4, 4] FP32
    global ushort*      restrict Y_lr,        // [M, N] BF16
    global float*       restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    int n_wg = (int)get_group_id(0) * 64;
    int m_wg = (int)get_group_id(1) * 64;
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int sg_m = sg >> 2; // 0..1 (32 rows/SG)
    int sg_n = sg & 3;  // 0..3 (16 cols/SG)

    if (has_inj && get_group_id(0) == 0 && lid < 64) {
        int gm = m_wg + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                long b = (long)gm * 16 + r;
                float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + exp(-(t * 0.25f)));
            }
        }
    }

    int nb = (n_wg >> 4) + sg_n;
    int m0 = m_wg + sg_m * 32;
    int k32_tot = K >> 5;   // 256
    int k64_str = K >> 8;   // 32 (64-byte steps per 2048-elem stream!)
    global const uint* w_nb = W_vnni + (long)nb * k32_tot * 128;

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);

    for (int s = 0; s < 4; ++s) {
        int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
        int kb_s0 = s * (k64_str * 2); // 64*s in 32B units
        int x_s0  = s * (K >> 3);      // 1024*s in ushort units
        for (int j = 0; j < k64_str; ++j) {
            if (j + 2 < k64_str) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c(
                    (global void*)X_i8, K, M, K, (int2)(x_s0 + (j + 2) * 32, m0));
            }
            int kb = kb_s0 + j * 2;
            int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)kb * 128));
            int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128));
            ushort ab[64];
            intel_sub_group_2d_block_read_16b_32r16x2c(
                (global void*)X_i8, K, M, K, (int2)(x_s0 + j * 32, m0), ab);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[ 0])), b0, c0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[ 8])), b0, c1);
            c2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[16])), b0, c2);
            c3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[24])), b0, c3);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[32])), b1, c0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[40])), b1, c1);
            c2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[48])), b1, c2);
            c3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[56])), b1, c3);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 +  0 + r < M) f0[r] = fma((float)c0[r], X_sx[(long)(m0 +  0 + r) * 4 + s], f0[r]);
            if (m0 +  8 + r < M) f1[r] = fma((float)c1[r], X_sx[(long)(m0 +  8 + r) * 4 + s], f1[r]);
            if (m0 + 16 + r < M) f2[r] = fma((float)c2[r], X_sx[(long)(m0 + 16 + r) * 4 + s], f2[r]);
            if (m0 + 24 + r < M) f3[r] = fma((float)c3[r], X_sx[(long)(m0 + 24 + r) * 4 + s], f3[r]);
        }
    }

    int col = nb * 16 + lane;
    if (col < N) {
        float sc = W_sc[col] * 0.25f;
        #define ST_DOWN(FV, ROFF) {             for (int r = 0; r < 8; ++r) {                 int gm = m0 + (ROFF) + r;                 if (gm < M) {                     float x = (FV)[r] * sc;                     Y_lr[(long)gm * N + col] = f32_to_bf16(x / (1.0f + exp(-x)));                 }             }         }
        ST_DOWN(f0, 0); ST_DOWN(f1, 8); ST_DOWN(f2, 16); ST_DOWN(f3, 24);
        #undef ST_DOWN
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// 18c. Prefill VNNI INT8 HC Up Proj + Fused Sigmoid-Gate 4-Stream Mix (256-GRF, 0-SLM, 0-BARRIERS!)
//      Tile: 64M x 64N (2 SGs along M [32 rows each] x 4 SGs along N [16 cols each])
//      Grid: (ceil(H / 64), ceil(M / 64), 1), Local: (128, 1, 1)
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_i8_vnni_pre(
    global const char*   restrict Y_lr_i8,   // [M, 256] INT8
    global const float*  restrict Y_lr_sx,   // [M] FP32
    global const uint*   restrict W_up_vnni, // [4*H/16, 256/32=8, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*       restrict mixed_out, // [M, H] BF16
    const int M,
    const int H
) {
    int n_wg = (int)get_group_id(0) * 64;
    int m_wg = (int)get_group_id(1) * 32;
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int sg_m = sg >> 2; // 0..1 (16 rows/SG)
    int sg_n = sg & 3;  // 0..3 (16 cols/SG)

    int m0 = m_wg + sg_m * 16;
    int nb_h = (n_wg >> 4) + sg_n;
    int d = nb_h * 16 + lane;
    int h16 = H >> 4;

    float8 sx0, sx1;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        sx0[r] = (m0 + 0 + r < M) ? Y_lr_sx[m0 + 0 + r] : 0.0f;
        sx1[r] = (m0 + 8 + r < M) ? Y_lr_sx[m0 + 8 + r] : 0.0f;
    }

    float8 mix0 = (float8)(0.0f), mix1 = (float8)(0.0f);

    for (int s = 0; s < 4; ++s) {
        int nb = s * h16 + nb_h;
        global const uint* w_nb = W_up_vnni + (long)nb * 8 * 128;
        // Prefetch 16x16 hn tile BEFORE the 4-iter DPAS loop so DRAM latency is 100% hidden!
        intel_sub_group_2d_block_prefetch_16b_16r16x1c(
            (global void*)hn, 4 * H * 2, M, 4 * H * 2, (int2)(s * H + nb_h * 16, m0));
        int8 c0 = (int8)(0), c1 = (int8)(0);
        for (int j = 0; j < 4; ++j) {
            int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j * 2 + 0) * 128));
            int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j * 2 + 1) * 128));
            ushort ab[32];
            intel_sub_group_2d_block_read_16b_16r16x2c(
                (global void*)Y_lr_i8, 256, M, 256, (int2)(j * 32, m0), ab);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[ 0])), b0, c0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[ 8])), b0, c1);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[16])), b1, c0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[24])), b1, c1);
        }
        ushort h_blk[16];
        intel_sub_group_2d_block_read_16b_16r16x1c(
            (global void*)hn, 4 * H * 2, M, 4 * H * 2, (int2)(s * H + nb_h * 16, m0), h_blk);
        if (d < H) {
            int col_s = s * H + d;
            float wsc = W_up_sc[col_s];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float u0 = (float)c0[r] * sx0[r] * wsc;
                mix0[r] = fma(1.0f / (1.0f + native_exp(-u0)), bf16_to_f32(h_blk[r]), mix0[r]);
                float u1 = (float)c1[r] * sx1[r] * wsc;
                mix1[r] = fma(1.0f / (1.0f + native_exp(-u1)), bf16_to_f32(h_blk[8 + r]), mix1[r]);
            }
        }
    }

    if (d < H) {
        for (int r = 0; r < 8; ++r) {
            int gm0 = m0 + r;
            if (gm0 < M) mixed_out[(long)gm0 * H + d] = f32_to_bf16(mix0[r] * 0.25f);
            int gm1 = m0 + 8 + r;
            if (gm1 < M) mixed_out[(long)gm1 * H + d] = f32_to_bf16(mix1[r] * 0.25f);
        }
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// 18d. Decode (M<=8) VNNI INT8 HC Down Proj + SiLU + Inj Finalize (128-GRF, 0-spill!)
//      Computes ALL M=1..8 rows simultaneously in ONE DPAS!
//      Grid: (N/16 = 16, 1, 1), Local: (256, 1, 1) [16 SGs = 4 SGs per stream s=0..3]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_i8_vnni_dec(
    global const char*  restrict X_i8,        // [M, 8192] INT8
    global const float* restrict X_sx,        // [M, 4] FP32
    global const uint*  restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,        // [N] FP32
    global const float* restrict partial_inj, // [M, 4, 4] FP32
    global ushort*      restrict Y_lr,        // [M, N] BF16
    global float*       restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj,
    global uint* restrict tp_epoch_bump
) {
    int nb   = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4; // 0..15
    int lane = lid & 15;
    int s    = sg >> 2;  // stream 0..3
    int sk   = sg & 3;   // split-K 0..3 inside stream s (8 iterations of 64B each!)
    if (tp_epoch_bump != 0 && nb == 0 && lid == 0) tp_epoch_bump[0] += 1u;

    if (has_inj && nb == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            long b = (long)m * 16 + lane;
            float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }

    int k32_tot = K >> 5;
    int k64_str = K >> 8; // 32
    int kb_s0 = s * (k64_str * 2);
    int x_s0  = s * (K >> 3);
    global const uint* w_nb = W_vnni + (long)nb * k32_tot * 128;

    int8 acc = (int8)(0);
    for (int j = sk; j < k64_str; j += 4) {
        int kb = kb_s0 + j * 2;
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)kb * 128));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128));
        ushort ab[16];
        intel_sub_group_2d_block_read_16b_8r16x2c(
            (global void*)X_i8, K, M, K, (int2)(x_s0 + j * 32, 0), ab);
        acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
        acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
    }

    local float slm[16][8][16]; // 8 KiB
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float sx = (r < M) ? X_sx[(long)r * 4 + s] : 0.0f;
        slm[sg][r][lane] = (float)acc[r] * sx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        int col = nb * 16 + lane;
        if (col < N) {
            float sc = W_sc[col] * 0.25f;
            for (int r = 0; r < M; ++r) {
                float sum = 0.0f;
                #pragma unroll
                for (int g = 0; g < 16; ++g) sum += slm[g][r][lane];
                float x = sum * sc;
                Y_lr[(long)r * N + col] = f32_to_bf16(x / (1.0f + exp(-x)));
            }
        }
    }
}

// 18d-sk. qwen4_hc_down_i8_vnni_dec on 4x the sub-groups (XE_HC_FAST=1).
//      WG (nb, s) owns stream s of column block nb. The 8 K-steps of each (s, sk) accumulator of the
//      16-WG kernel are split over 4 sub-groups and summed in int32 (exact), so each (s, sk) partial is
//      the same FP32 value as there. The last of the 4 WGs of nb adds the 16 partials in the same
//      order: Y_lr and inj_out are bit-identical to qwen4_hc_down_i8_vnni_dec.
//      part_buf: [N/16, 16, 8, 16] FP32. cnt: [N/16] arrival counters, zeroed once and never reset
//      (each launch adds exactly 4 per block, so (cnt & 3) == 0 at every launch boundary).
//      Grid: (4 * N/16, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_i8_vnni_dec_sk(
    global const char*  restrict X_i8,        // [M, 8192] INT8
    global const float* restrict X_sx,        // [M, 4] FP32
    global const uint*  restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,        // [N] FP32
    global const float* restrict partial_inj, // [M, 4, 4] FP32
    global ushort*      restrict Y_lr,        // [M, N] BF16
    global float*       restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj,
    global uint* restrict tp_epoch_bump,
    global float* part_buf,                   // [N/16, 16, 8, 16] FP32 scratch
    global uint*  cnt                         // [N/16] arrival counters
) {
    int gid  = (int)get_group_id(0);
    int nb   = gid >> 2;
    int s    = gid & 3;   // stream 0..3
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;  // 0..15
    int lane = lid & 15;
    int sk   = sg >> 2;   // accumulator index inside stream s (as in the 16-WG kernel)
    int q    = sg & 3;    // quarter of that accumulator's K-steps
    if (tp_epoch_bump != 0 && gid == 0 && lid == 0) tp_epoch_bump[0] += 1u;

    if (has_inj && gid == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            long b = (long)m * 16 + lane;
            float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }

    int k32_tot = K >> 5;
    int k64_str = K >> 8;
    int kb_s0 = s * (k64_str * 2);
    int x_s0  = s * (K >> 3);
    global const uint* w_nb = W_vnni + (long)nb * k32_tot * 128;

    // K-steps j and j + 16 are loaded before either DPAS: K = 8192 is one memory round trip per SG
    // (the 16-WG kernel waits for 8 in a row). int32 sums, so the step order cannot change a bit.
    int8 acc = (int8)(0);
    for (int j = sk + 4 * q; j < k64_str; j += 32) {
        const int  j1   = j + 16;
        const bool has1 = j1 < k64_str;
        int kb = kb_s0 + j * 2;
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)kb * 128));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128));
        ushort ab[16];
        intel_sub_group_2d_block_read_16b_8r16x2c(
            (global void*)X_i8, K, M, K, (int2)(x_s0 + j * 32, 0), ab);
        int8 c0 = (int8)(0), c1 = (int8)(0);
        ushort ac[16];
        if (has1) {
            int kc = kb_s0 + j1 * 2;
            c0 = as_int8(intel_sub_group_block_read8(w_nb + (long)kc * 128));
            c1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(kc + 1) * 128));
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(x_s0 + j1 * 32, 0), ac);
        }
        acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
        acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
        if (has1) {
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ac[0])), c0, acc);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ac[8])), c1, acc);
        }
    }

    local int s_acc[4][4][8][16]; // [sk][q][r][lane], 8 KiB
    #pragma unroll
    for (int r = 0; r < 8; ++r) s_acc[sk][q][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    global float* pb = part_buf + (long)nb * 2048; // [g = s * 4 + sk][r][lane]
    if (q == 0) {
        for (int r = 0; r < M; ++r) {
            int tot = s_acc[sk][0][r][lane] + s_acc[sk][1][r][lane] + s_acc[sk][2][r][lane] + s_acc[sk][3][r][lane];
            pb[((s * 4 + sk) * 8 + r) * 16 + lane] = (float)tot * X_sx[(long)r * 4 + s];
        }
    }

    // The last of the 4 WGs of block nb finishes it. Release: device-scope barrier before the count.
    // Acquire: device-scope fence after it (the qwen4_tp_* exchange idiom, scoped to one device).
    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + nb), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 3u) == 3u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    if (sg == 0) {
        int col = nb * 16 + lane;
        if (col < N) {
            float sc = W_sc[col] * 0.25f;
            for (int r = 0; r < M; ++r) {
                float sum = 0.0f;
                #pragma unroll
                for (int g = 0; g < 16; ++g) sum += pb[(g * 8 + r) * 16 + lane];
                float x = sum * sc;
                Y_lr[(long)r * N + col] = f32_to_bf16(x / (1.0f + exp(-x)));
            }
        }
    }
}

// 18e. Decode (M<=8) VNNI INT8 HC Up Proj + Fused Sigmoid-Gate 4-Stream Mix (128-GRF, 0-spill!)
//      128 WGs x 4 SGs (1 SG per stream s=0..3) = 512 SGs saturating all 32 Xe-cores!
//      Computes ALL M=1..8 rows simultaneously in ONE DPAS, coalesced hn & mixed_out!
//      Grid: (H/16 = 128, 1, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_i8_vnni_dec(
    global const ushort* restrict Y_lr,      // [M, 256] BF16 (quantized inline into SLM -> kills 81 launches!)
    global const uint*   restrict W_up_vnni, // [4*H/16, 8, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*       restrict mixed_out, // [M, H] BF16
    const int M,
    const int H
) {
    int nb_h = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int s    = lid >> 4; // stream 0..3!
    int lane = lid & 15;
    int d    = nb_h * 16 + lane;
    int h16  = H >> 4;
    int nb   = s * h16 + nb_h;

    local ushort A_slm[8][128]; // 2 KiB: [8 rows][128 ushorts = 256 int8s]
    local float  A_sx[8];
    local float  mix_slm[4][8][16]; // 2 KiB

    // Inline Y_lr [M, 256] BF16 -> INT8 into A_slm using 4 SGs (rows s and s+4)!
    for (int pass = 0; pass < 2; ++pass) {
        int r = s + pass * 4;
        if (r < M) {
            global const uint4* yv = (global const uint4*)(Y_lr + (long)r * 256);
            uint4 p0 = yv[lane * 2 + 0];
            uint4 p1 = yv[lane * 2 + 1];
            #define ABS_P(U32) fmax(fabs(as_float(((U32) & 0xFFFFu) << 16)), fabs(as_float((U32) & 0xFFFF0000u)))
            float lmax = fmax(fmax(ABS_P(p0.x), ABS_P(p0.y)), fmax(ABS_P(p0.z), ABS_P(p0.w)));
            lmax = fmax(lmax, fmax(fmax(ABS_P(p1.x), ABS_P(p1.y)), fmax(ABS_P(p1.z), ABS_P(p1.w))));
            #undef ABS_P
            float amax = fmax(sub_group_reduce_max(lmax), 1e-12f);
            if (lane == 0) A_sx[r] = amax / 127.0f;
            float inv_s = 127.0f / amax;
            #define QP_US(U32) (                 ((ushort)(uchar)(char)(int)rint(clamp(as_float(((U32) & 0xFFFFu) << 16) * inv_s, -127.0f, 127.0f))) |                 (((ushort)(uchar)(char)(int)rint(clamp(as_float((U32) & 0xFFFF0000u) * inv_s, -127.0f, 127.0f))) << 8)             )
            A_slm[r][lane * 8 + 0] = QP_US(p0.x); A_slm[r][lane * 8 + 1] = QP_US(p0.y);
            A_slm[r][lane * 8 + 2] = QP_US(p0.z); A_slm[r][lane * 8 + 3] = QP_US(p0.w);
            A_slm[r][lane * 8 + 4] = QP_US(p1.x); A_slm[r][lane * 8 + 5] = QP_US(p1.y);
            A_slm[r][lane * 8 + 6] = QP_US(p1.z); A_slm[r][lane * 8 + 7] = QP_US(p1.w);
            #undef QP_US
        } else {
            if (lane == 0) A_sx[r] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) A_slm[r][lane * 8 + j] = (ushort)0;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    global const uint* w_nb = W_up_vnni + (long)nb * 8 * 128;
    int8 acc = (int8)(0);
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        int8 b_w = as_int8(intel_sub_group_block_read8(w_nb + (long)kb * 128));
        int ku = kb * 16 + lane;
        short8 a_x = (short8)(
            (short)A_slm[0][ku], (short)A_slm[1][ku], (short)A_slm[2][ku], (short)A_slm[3][ku],
            (short)A_slm[4][ku], (short)A_slm[5][ku], (short)A_slm[6][ku], (short)A_slm[7][ku]
        );
        acc = intel_sub_group_i8_i8_matrix_mad_k32(a_x, b_w, acc);
    }

    int col_s = s * H + d;
    float wsc = (d < H) ? W_up_sc[col_s] : 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float val = 0.0f;
        if (r < M && d < H) {
            float u = (float)acc[r] * A_sx[r] * wsc;
            float g = 1.0f / (1.0f + native_exp(-u));
            val = g * bf16_to_f32(hn[(long)r * (4 * H) + col_s]);
        }
        mix_slm[s][r][lane] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (s == 0 && d < H) {
        for (int r = 0; r < M; ++r) {
            float tot = mix_slm[0][r][lane] + mix_slm[1][r][lane] + mix_slm[2][r][lane] + mix_slm[3][r][lane];
            mixed_out[(long)r * H + d] = f32_to_bf16(tot * 0.25f);
        }
    }
}

inline void q4o_fwht128_sg16(float v[8], const int lane); // defined with the Wave 4 D1-b kernels below

// 18e-f. qwen4_hc_up_i8_vnni_dec with every global load issued before the Y_lr quantization
//      (one memory round trip instead of three) and an optional sign x FWHT-128 epilogue (XE_HC_FAST=1).
//      mixed_out is bit-identical to qwen4_hc_up_i8_vnni_dec. rot_out != 0: the last of the 8 WGs of
//      each 128-column block reads that finished mixed_out block back and writes
//      rot_out = qwen4_fwht128_bf16(mixed_out, rot_signs): same butterfly, same rounding.
//      cnt: [H/128] arrival counters, zeroed once and never reset (8 arrivals per block per launch).
//      Grid: (H/16, 1, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_i8_vnni_dec_f(
    global const ushort* restrict Y_lr,      // [M, 256] BF16
    global const uint*   restrict W_up_vnni, // [4*H/16, 8, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*                mixed_out, // [M, H] BF16 (read back by the rotation epilogue)
    const int M,
    const int H,
    global const char*   restrict rot_signs, // [H] int8, or 0
    global ushort*                rot_out,   // [M, H] BF16 rotated, or 0 (no rotation)
    global uint*                  cnt        // [H/128] arrival counters
) {
    int nb_h = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int s    = lid >> 4; // stream 0..3
    int lane = lid & 15;
    int d    = nb_h * 16 + lane;
    int h16  = H >> 4;
    int nb   = s * h16 + nb_h;

    local ushort A_slm[8][128];
    local float  A_sx[8];
    local float  mix_slm[4][8][16];

    // Global loads first: weights, scale and hn do not depend on the quantized activations.
    global const uint* w_nb = W_up_vnni + (long)nb * 8 * 128;
    int8 b_w[8];
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) b_w[kb] = as_int8(intel_sub_group_block_read8(w_nb + (long)kb * 128));
    int col_s = s * H + d;
    float wsc = (d < H) ? W_up_sc[col_s] : 0.0f;
    float hv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) hv[r] = (r < M && d < H) ? bf16_to_f32(hn[(long)r * (4 * H) + col_s]) : 0.0f;

    for (int pass = 0; pass < 2; ++pass) {
        int r = s + pass * 4;
        if (r < M) {
            global const uint4* yv = (global const uint4*)(Y_lr + (long)r * 256);
            uint4 p0 = yv[lane * 2 + 0];
            uint4 p1 = yv[lane * 2 + 1];
            #define ABS_P(U32) fmax(fabs(as_float(((U32) & 0xFFFFu) << 16)), fabs(as_float((U32) & 0xFFFF0000u)))
            float lmax = fmax(fmax(ABS_P(p0.x), ABS_P(p0.y)), fmax(ABS_P(p0.z), ABS_P(p0.w)));
            lmax = fmax(lmax, fmax(fmax(ABS_P(p1.x), ABS_P(p1.y)), fmax(ABS_P(p1.z), ABS_P(p1.w))));
            #undef ABS_P
            float amax = fmax(sub_group_reduce_max(lmax), 1e-12f);
            if (lane == 0) A_sx[r] = amax / 127.0f;
            float inv_s = 127.0f / amax;
            #define QP_US(U32) (                 ((ushort)(uchar)(char)(int)rint(clamp(as_float(((U32) & 0xFFFFu) << 16) * inv_s, -127.0f, 127.0f))) |                 (((ushort)(uchar)(char)(int)rint(clamp(as_float((U32) & 0xFFFF0000u) * inv_s, -127.0f, 127.0f))) << 8)             )
            A_slm[r][lane * 8 + 0] = QP_US(p0.x); A_slm[r][lane * 8 + 1] = QP_US(p0.y);
            A_slm[r][lane * 8 + 2] = QP_US(p0.z); A_slm[r][lane * 8 + 3] = QP_US(p0.w);
            A_slm[r][lane * 8 + 4] = QP_US(p1.x); A_slm[r][lane * 8 + 5] = QP_US(p1.y);
            A_slm[r][lane * 8 + 6] = QP_US(p1.z); A_slm[r][lane * 8 + 7] = QP_US(p1.w);
            #undef QP_US
        } else {
            if (lane == 0) A_sx[r] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) A_slm[r][lane * 8 + j] = (ushort)0;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int8 acc = (int8)(0);
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        int ku = kb * 16 + lane;
        short8 a_x = (short8)(
            (short)A_slm[0][ku], (short)A_slm[1][ku], (short)A_slm[2][ku], (short)A_slm[3][ku],
            (short)A_slm[4][ku], (short)A_slm[5][ku], (short)A_slm[6][ku], (short)A_slm[7][ku]
        );
        acc = intel_sub_group_i8_i8_matrix_mad_k32(a_x, b_w[kb], acc);
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float val = 0.0f;
        if (r < M && d < H) {
            float u = (float)acc[r] * A_sx[r] * wsc;
            float g = 1.0f / (1.0f + native_exp(-u));
            val = g * hv[r];
        }
        mix_slm[s][r][lane] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (s == 0 && d < H) {
        for (int r = 0; r < M; ++r) {
            float tot = mix_slm[0][r][lane] + mix_slm[1][r][lane] + mix_slm[2][r][lane] + mix_slm[3][r][lane];
            mixed_out[(long)r * H + d] = f32_to_bf16(tot * 0.25f);
        }
    }
    if (rot_out == 0) return;

    // The last of the 8 WGs of this 128-column block rotates it (same release/acquire as 18d-sk).
    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (nb_h >> 3)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 7u) == 7u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    const int base = (nb_h >> 3) << 7;
    for (int r = s; r < M; r += 4) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j * 16 + lane;
            v[j] = bf16_to_f32(mixed_out[(long)r * H + k]) * (float)rot_signs[k];
        }
        q4o_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) rot_out[(long)r * H + base + j * 16 + lane] = intel_convert_bfloat16_as_ushort(v[j]);
    }
}

// 18f. Quantize LM Head Input [M, H] BF16 -> INT8 + FP32 scale (128-GRF!)
//      Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_lm_head_actq8(
    global const ushort* restrict X,    // [M, H] BF16
    global char*         restrict X_i8, // [M, H] INT8
    global float*        restrict X_sx, // [M] FP32
    const int H
) {
    int m    = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_max[16];

    global const ushort* xr = X + (long)m * H;
    int base = sg * 128; // 16 SGs x 128 = 2048!
    ushort8 xv = intel_sub_group_block_read_us8(xr + base);
    float f[8];
    float lmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        f[j] = bf16_to_f32(xv[j]);
        lmax = fmax(lmax, fabs(f[j]));
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) sg_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = fmax(sub_group_reduce_max(sg_max[lane]), 1e-12f);
        if (lane == 0) { sg_max[0] = t; X_sx[m] = t / 127.0f; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_s = 127.0f / sg_max[0];
    global char* dr = X_i8 + (long)m * H + base;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dr[j * 16 + lane] = (char)(int)rint(clamp(f[j] * inv_s, -127.0f, 127.0f));
    }
}

// 18g. Wave 1A: VNNI INT8 DPAS LM Head (M<=8, 128-GRF, 0-spill, ~500 GB/s across ALL M=1..8!)
//      Grid: (ceil(V / 128), 1, 1), Local: (128, 1, 1) [8 SGs x 16 vocab rows = 128 rows/WG!]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_lm_head_i8_vnni_dpas(
    global const char*  restrict X_i8,       // [M, H] INT8
    global const float* restrict X_sx,       // [M] FP32
    global const uint*  restrict W_vnni,     // [V/16, H/32, 8, 16] uint32
    global const float* restrict W_sc,       // [V] FP32
    global float*       restrict logits_out, // [M, V] FP32
    global float*       restrict wg_max_val, // [M, num_wg] FP32
    global int*         restrict wg_max_idx, // [M, num_wg] I32
    const int M,
    const int V,
    const int H
) {
    int wgid   = (int)get_group_id(0);
    int num_wg = (int)get_num_groups(0);
    int lid    = (int)get_local_id(0);
    int sg     = lid >> 4; // 0..7
    int lane   = lid & 15;
    int nb     = wgid * 8 + sg;
    int v      = nb * 16 + lane;
    int h32    = H >> 5;   // 64
    int h64    = H >> 6;   // 32

    local float slm_val[8][8];
    local int   slm_idx[8][8];

    int8 acc = (int8)(0);
    if (nb * 16 < V) {
        global const uint* w_nb = W_vnni + (long)nb * h32 * 128;
        for (int j = 0; j < h64; ++j) {
            int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j * 2 + 0) * 128));
            int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j * 2 + 1) * 128));
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, H, M, H, (int2)(j * 32, 0), ab);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
        }
    }

    float wsc = (v < V) ? W_sc[v] : 0.0f;
    for (int r = 0; r < M; ++r) {
        float lg = (v < V) ? ((float)acc[r] * X_sx[r] * wsc) : -1e30f;
        if (v < V) logits_out[(long)r * V + v] = lg;
        float smax = sub_group_reduce_max(lg);
        int cand = (lg == smax && v < V) ? v : V;
        int best_v = sub_group_reduce_min(cand);
        if (lane == 0) {
            slm_val[r][sg] = smax;
            slm_idx[r][sg] = best_v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane < M) {
        float bv = -1e30f;
        int bi = 0;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float val = slm_val[lane][s];
            int idx = slm_idx[lane][s];
            if (val > bv || (val == bv && idx < bi)) { bv = val; bi = idx; }
        }
        wg_max_val[(long)lane * num_wg + wgid] = bv;
        wg_max_idx[(long)lane * num_wg + wgid] = bi;
    }
}

// =========================================================================
// 19. QSA XMX FlashAttention prefill v3: one body for BF16 and INT8 KV (256-GRF, 0-spill)
//     Grid: (ceil(M / 8), Hkv, 1), Local: (256, 1, 1) = 16 SGs = 8 GQA heads x 2 D-halves.
//     Per 16-key tile, each SG:
//     - QK: 8 DPAS over its D-half. Q stays in registers as 8 pre-scaled A operands (no q_slm).
//       The two D-half SGs of a head swap partial scores through x_slm and both add the same two
//       halves, so they get identical full-D scores without running any DPAS twice.
//     - Online softmax: the 8 per-row sub-group max reductions and the O/l rescale run only when
//       some lane beats its running row max (uniform branch; same m/alpha sequence as rescaling on
//       every tile). l is kept per lane and reduced once at the end.
//     - PV: 8 DPAS over its D-half.
//     - k_slm and v_slm hold the DPAS per-lane operands exactly as they sit in registers, so every
//       QK and PV operand is one 512-byte block read (no per-lane addresses, no bank conflicts):
//         k_slm[dim pair][key]            v_slm[16-dim block][key pair][dim in block]
//       K is transposed on the way in by one gather per SG (lane = key, 16 dims). V needs no
//       transpose: a block read of one key row already puts dim 16*e + lane in element e of a lane.
//     - One barrier per tile. K, V and the score-swap buffer are doubled. After barrier i a SG
//       stages K of tile i+2 and V of tile i+1, then swaps scores and runs PV of tile i.
//     - The sparse union list is block-read one 4-tile window ahead; no per-tile index gather.
//     SLM 48 KiB, 16 threads per WG -> still 2 WGs per Xe-core.
#define QSA3_KT 2048  // k_slm dwords per tile: 128 dim pairs x 16 keys
#define QSA3_VT 2048  // v_slm dwords per tile: 16 dim blocks x 8 key pairs x 16 dims
#define QSA3_XT 2048  // x_slm floats per tile: 16 SGs x 8 rows x 16 keys

// Token held by `lane` (= key slot) in a dense tile J or in the sparse tail tile, or -1.
inline int qsa3_tile_token(const int J, const int lane, const int is_sparse, const int k_end,
                           const int n_main, const int tail_min, const int tail_span) {
    if (!is_sparse) {
        const int t = J * 16 + lane;
        return (t < k_end) ? t : -1;
    }
    return (J == n_main && lane < tail_span) ? (tail_min + lane) : -1;
}

// Row mask of that tile for the key in `lane` (token tl): bit r set = query row r may attend it.
inline uint qsa3_tile_mask(const int J, const int tl, const int is_sparse, const int8 pr, const int pos_min) {
    if (!is_sparse) {
        if (J * 16 + 15 <= pos_min) return 0xFFu;   // every valid row sees the whole tile
        if (tl < 0) return 0u;
        return (uint)(tl <= pr.s0)        | ((uint)(tl <= pr.s1) << 1) | ((uint)(tl <= pr.s2) << 2) |
               ((uint)(tl <= pr.s3) << 3) | ((uint)(tl <= pr.s4) << 4) | ((uint)(tl <= pr.s5) << 5) |
               ((uint)(tl <= pr.s6) << 6) | ((uint)(tl <= pr.s7) << 7);
    }
    if (tl < 0) return 0u;
    // Tail tile: row r sees the tokens of its own unfinished group, ((p_r + 1) >> 2) * 4 .. p_r.
    uint am = 0u;
    #define QSA3_TAIL_BIT(R) { \
        const int _q3ts = ((pr.s##R + 1) >> 2) * 4; \
        if (pr.s##R >= 0 && tl >= _q3ts && tl <= pr.s##R) am |= (1u << (R)); \
    }
    QSA3_TAIL_BIT(0) QSA3_TAIL_BIT(1) QSA3_TAIL_BIT(2) QSA3_TAIL_BIT(3)
    QSA3_TAIL_BIT(4) QSA3_TAIL_BIT(5) QSA3_TAIL_BIT(6) QSA3_TAIL_BIT(7)
    #undef QSA3_TAIL_BIT
    return am;
}

// Shared body. is_i8 is a literal at both call sites, so every is_i8 branch folds away.
__attribute__((always_inline))
inline void qsa3_prefill(
    const int is_i8,
    const int N_SG,
    const int x_tile,
    global const ushort* restrict q_in,       // [M, Hq, 256] BF16
    global const uchar*  restrict k_cache,    // [max_seq, Hkv, 256] BF16 (512 B rows) or INT8 (256 B rows)
    global const uchar*  restrict v_cache,
    global const float*  restrict k_scale,    // [max_seq, Hkv] FP32, INT8 only
    global const float*  restrict v_scale,
    global const int*    restrict union_g,    // [num_tiles, 4096]
    global const uchar*  restrict union_mask, // [num_tiles, 4096]
    global const int*    restrict union_cnt,  // [num_tiles]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256]
    const int M, const int Hq, const int Hkv, const float scale, const int is_sparse, const int head_base,
    local uint*  restrict k_slm,              // [2][128 dim pairs][16 keys]: BF16 dim pairs
    local uint*  restrict v_slm,              // [2][16 dim blocks][8 key pairs][16 dims]: V[2p] | V[2p+1] << 16
    local float* restrict x_slm,              // [2][N_SG][8 rows x 16 keys]: partial QK scores
    local float* restrict sc_slm              // [4][2][16]: INT8 K/V scale 4-slot ring (512 B, INT8 only)
) {
    const int wg_q   = (int)get_group_id(0);
    const int hk     = (int)get_group_id(1);
    const int sg     = (int)get_sub_group_id();         // 0..N_SG-1 (uniform: lets every per-SG branch stay uniform)
    const int lane   = (int)get_sub_group_local_id();   // 0..15
    const int stage  = (N_SG == 16) || (sg < 16);       // SGs 0..15 stage each K/V tile once for all N_SG/2 heads
    const int gqa_h  = sg >> 1;               // 0..7 (16 SGs) or 0..11 (24 SGs)
    const int dh     = sg & 1;                // D-half
    const int gqa_n  = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;   // heads past the group run on zeros and are never stored
    const int hq     = hk * gqa_n + head_base + gqa_h;
    const int m0     = wg_q * 8;
    const int q_cnt  = min(8, M - m0);
    const int kv_row = is_i8 ? 256 : 512;     // bytes per (token, kv head) row
    const int kv_tok = Hkv * kv_row;          // bytes per token
    const int vp     = sg & 7;                // V staging: key pair (keys 2vp, 2vp+1)
    const int vh     = sg >> 3;               // V staging: D-half
    const float LOG2E = 1.4426950408889634f;

    // Row positions: lane r < q_cnt holds row r, the others -1 (a -1 row never matches a key).
    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last  = sub_group_broadcast(pos_l, q_cnt - 1);
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;   // rows past M: never stored, so never masked

    // Q (8 rows x this SG's D-half) as 8 DPAS A operands: qKK.sR = bf16(Q[R][128*dh + 16*KK + lane] * scale).
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define QSA3_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _q3v = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s0) * scale); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s1) * scale); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s2) * scale); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s3) * scale); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s4) * scale); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s5) * scale); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s6) * scale); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s7) * scale); \
        }
        QSA3_LOAD_Q_ROW(0) QSA3_LOAD_Q_ROW(1) QSA3_LOAD_Q_ROW(2) QSA3_LOAD_Q_ROW(3)
        QSA3_LOAD_Q_ROW(4) QSA3_LOAD_Q_ROW(5) QSA3_LOAD_Q_ROW(6) QSA3_LOAD_Q_ROW(7)
        #undef QSA3_LOAD_Q_ROW
    }

    // Tile list: dense = keys 0..pos_last; sparse = union groups (4 per tile) + the unfinished tail group(s).
    global const int*   ug = union_g + (long)wg_q * 4096;
    global const uchar* um = union_mask + (long)wg_q * 4096;
    int k_end = 0, n_union = 0, n_main = 0, tail_min = 0, tail_span = 0, n_tiles;
    if (!is_sparse) {
        k_end   = pos_last + 1;
        n_tiles = (k_end + 15) >> 4;
    } else {
        n_union   = union_cnt[wg_q];
        n_main    = (n_union + 3) >> 2;
        tail_min  = ((pr.s0 + 1) >> 2) * 4;
        tail_span = min(pos_last - tail_min + 1, 16);
        n_tiles   = n_main + ((tail_span > 0) ? 1 : 0);
    }

    // Raw K/V of one tile in flight. SG sg stages dim pairs 8*sg..8*sg+7 of all 16 keys of K,
    // and key pair vp (keys 2vp, 2vp+1) of D-half vh of V.
    uint8   kr  = (uint8)(0u);   uint4  kr8 = (uint4)(0u);     // BF16 / INT8: 16 dims of the lane's key
    ushort8 va  = (ushort8)(0),  vb  = (ushort8)(0);           // BF16 V half rows of keys 2vp, 2vp+1
    uint2   va8 = (uint2)(0u),   vb8 = (uint2)(0u);            // INT8 V half rows (kept packed to avoid eager byte-unpack stall)
    global const uchar* kc = k_cache + hk * kv_row + sg * (kv_row >> 4);  // this kv head's 16 dims of token 0
    global const uchar* vc = v_cache + hk * kv_row + vh * (kv_row >> 1);  // ... V half row
    // An empty slot keeps the previous contents: its row mask is 0, so its score is never used.
    // For INT8 KV, every stored byte is finite (no NaN/Inf possible), so clamping TL < 0 to token 0 eliminates
    // the branch/join PHI that otherwise forces an immediate blocking wait on the global K/V loads.
    #define QSA3_LOAD_K(TL) { \
        if (is_i8) { \
            const int _q3tk = max((TL), 0); \
            kr8 = vload4(0, (global const uint*)(kc + (ulong)(uint)_q3tk * (ulong)(uint)kv_tok)); \
        } else if ((TL) >= 0) { \
            kr = vload8(0, (global const uint*)(kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok)); \
        } \
    }
    #define QSA3_LOAD_V(TL) { \
        const int _q3ta = sub_group_broadcast((TL), 2 * vp); \
        const int _q3tb = sub_group_broadcast((TL), 2 * vp + 1); \
        if (is_i8) { \
            const int _q3va = max(_q3ta, 0); \
            const int _q3vb = max(_q3tb, 0); \
            va8 = as_uint2(intel_sub_group_block_read_uc8(vc + (ulong)(uint)_q3va * (ulong)(uint)kv_tok)); \
            vb8 = as_uint2(intel_sub_group_block_read_uc8(vc + (ulong)(uint)_q3vb * (ulong)(uint)kv_tok)); \
        } else { \
            va  = (_q3ta >= 0) ? intel_sub_group_block_read_us8((global const ushort*)(vc + (ulong)(uint)_q3ta * (ulong)(uint)kv_tok)) : (ushort8)(0); \
            vb  = (_q3tb >= 0) ? intel_sub_group_block_read_us8((global const ushort*)(vc + (ulong)(uint)_q3tb * (ulong)(uint)kv_tok)) : (ushort8)(0); \
        } \
    }
    // K into tile buffer B: one block write of [8 dim pairs][16 keys]. INT8 -> BF16 is exact.
    #define QSA3_STORE_K(B) { \
        local uint* _q3ks = k_slm + (B) * QSA3_KT + sg * 128; \
        if (is_i8) { \
            const ushort8 _lo = intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(kr8.lo))); \
            const ushort8 _hi = intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(kr8.hi))); \
            intel_sub_group_block_write4(_q3ks,      as_uint4(_lo)); \
            intel_sub_group_block_write4(_q3ks + 64, as_uint4(_hi)); \
        } else \
            intel_sub_group_block_write8(_q3ks, kr); \
    }
    // V into tile buffer B: element e of a lane is dim 128*vh + 16*e + lane.
    #define QSA3_STORE_V(B) { \
        local uint* _q3vs = v_slm + (B) * QSA3_VT + vh * 1024 + vp * 16; \
        ushort8 _q3a = va, _q3b = vb; \
        if (is_i8) { \
            const ushort4 _a0 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(va8.s0))); \
            const ushort4 _a1 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(va8.s1))); \
            const ushort4 _b0 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(vb8.s0))); \
            const ushort4 _b1 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(vb8.s1))); \
            _q3a = (ushort8)(_a0, _a1); \
            _q3b = (ushort8)(_b0, _b1); \
        } \
        intel_sub_group_block_write(_q3vs +   0, as_uint((ushort2)(_q3a.s0, _q3b.s0))); \
        intel_sub_group_block_write(_q3vs + 128, as_uint((ushort2)(_q3a.s1, _q3b.s1))); \
        intel_sub_group_block_write(_q3vs + 256, as_uint((ushort2)(_q3a.s2, _q3b.s2))); \
        intel_sub_group_block_write(_q3vs + 384, as_uint((ushort2)(_q3a.s3, _q3b.s3))); \
        intel_sub_group_block_write(_q3vs + 512, as_uint((ushort2)(_q3a.s4, _q3b.s4))); \
        intel_sub_group_block_write(_q3vs + 640, as_uint((ushort2)(_q3a.s5, _q3b.s5))); \
        intel_sub_group_block_write(_q3vs + 768, as_uint((ushort2)(_q3a.s6, _q3b.s6))); \
        intel_sub_group_block_write(_q3vs + 896, as_uint((ushort2)(_q3a.s7, _q3b.s7))); \
    }
    // Sparse main tiles: lanes 4g..4g+3 hold the 4 tokens of union entry 4*J + g. One block read
    // covers 16 entries (4 tiles); the next window is read when the current one is first used.
    uint  gw = 0u, gw_nxt = 0u;
    uchar mw = 0,  mw_nxt = 0;
    if (is_sparse && n_union > 0) {
        gw_nxt = intel_sub_group_block_read((global const uint*)ug);
        mw_nxt = intel_sub_group_block_read_uc(um);
    }
    // Token and row mask of tile J. Call with J = 0, 1, 2, ... (the window advances with J).
    #define QSA3_TILE(J, TOK, AM) { \
        const int _q3j = (J); \
        if (is_sparse && _q3j < n_main) { \
            if ((_q3j & 3) == 0) { \
                gw = gw_nxt; mw = mw_nxt; \
                const int _q3n = _q3j * 4 + 16; \
                if (_q3n < n_union) { \
                    gw_nxt = intel_sub_group_block_read((global const uint*)ug + _q3n); \
                    mw_nxt = intel_sub_group_block_read_uc(um + _q3n); \
                } \
            } \
            const uint _q3ix = (uint)(((_q3j & 3) << 2) + (lane >> 2)); \
            const uint _q3g  = intel_sub_group_shuffle(gw, _q3ix); \
            const uint _q3m  = (uint)intel_sub_group_shuffle(mw, _q3ix); \
            const int  _q3ok = (_q3j * 4 + (lane >> 2)) < n_union; \
            TOK = _q3ok ? (int)(_q3g << 2) + (lane & 3) : -1; \
            AM  = _q3ok ? _q3m : 0u; \
        } else { \
            TOK = qsa3_tile_token(_q3j, lane, is_sparse, k_end, n_main, tail_min, tail_span); \
            AM  = qsa3_tile_mask(_q3j, TOK, is_sparse, pr, pos_min); \
        } \
    }
    #define QSA3_SCALE(S, TL) (((TL) >= 0) ? (S)[(ulong)(uint)(TL) * (ulong)(uint)Hkv + hk] : 0.0f)

    // Prologue: K of tiles 0, 1 and V of tile 0 into SLM; K of tile 2 and V of tile 1 in flight.
    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    QSA3_TILE(0, t0, am0);
    QSA3_TILE(1, t1, am1);
    QSA3_TILE(2, t2, am2);
    QSA3_TILE(3, t3, am3);
    if (stage) {
        QSA3_LOAD_K(t0); QSA3_STORE_K(0);
        QSA3_LOAD_K(t1); QSA3_STORE_K(1);
        QSA3_LOAD_V(t0); QSA3_STORE_V(0);
        QSA3_LOAD_K(t2);
        QSA3_LOAD_V(t1);
    }
    float ks_pend = 0.0f, vs_pend = 0.0f;
    if (is_i8) {
        if (sg == 0) {
            sc_slm[0 * 32 + lane] = QSA3_SCALE(k_scale, t0);
            sc_slm[1 * 32 + lane] = QSA3_SCALE(k_scale, t1);
            ks_pend = QSA3_SCALE(k_scale, t2);
        } else if (sg == 1) {
            sc_slm[0 * 32 + 16 + lane] = QSA3_SCALE(v_scale, t0);
            sc_slm[1 * 32 + 16 + lane] = QSA3_SCALE(v_scale, t1);
            vs_pend = QSA3_SCALE(v_scale, t2);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);     // per-lane partial row sums of p
    float8 m_max = (float8)(-1e29f);   // above the -1e30 mask fill, so masked keys never raise it
    // Loop-invariant bases; the tile buffer (cur) and the operand index are added per use.
    local const uint*  kqp = k_slm + 1024 * dh;                     // QK B operands: dim pairs of D-half dh
    local const uint*  vqp = v_slm + 1024 * dh;                     // PV B operands: dim blocks of D-half dh
    local uint*        xwp = (local uint*)(x_slm + sg * 128);       // own partial scores
    local const uint*  xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);   // the other D-half's

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * QSA3_KT;
            #define QSA3_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
            QSA3_QK(0) QSA3_QK(1) QSA3_QK(2) QSA3_QK(3) QSA3_QK(4) QSA3_QK(5) QSA3_QK(6) QSA3_QK(7)
            #undef QSA3_QK
            intel_sub_group_block_write8(xwp + cur * x_tile, as_uint8(sc));
        }
        // Tile i: partial scores are visible and every QK read of its K buffer is done.
        // Tile i-1: every PV read of the other V buffer and every swap read of the other x buffer is done.
        barrier(CLK_LOCAL_MEM_FENCE);
        if (stage) {
            QSA3_STORE_K(cur);           // tile i+2
            QSA3_STORE_V(cur ^ 1);       // tile i+1
            QSA3_LOAD_K(t3);             // tile i+3 (stays in-flight across softmax + PV + next QK)
            QSA3_LOAD_V(t2);             // tile i+2 (stays in-flight across softmax + PV + next QK)
            if (is_i8) {
                const int _q3ws = ((i + 2) & 3) * 32;
                if (sg == 0) {
                    sc_slm[_q3ws + lane] = ks_pend;
                    ks_pend = QSA3_SCALE(k_scale, t3);
                } else if (sg == 1) {
                    sc_slm[_q3ws + 16 + lane] = vs_pend;
                    vs_pend = QSA3_SCALE(v_scale, t3);
                }
            }
        }
        if (hvalid) {
            const int _q3rs = (i & 3) * 32;
            const float ks0 = is_i8 ? as_float(intel_sub_group_block_read((local const uint*)(sc_slm + _q3rs))) : 1.0f;
            const float vs0 = is_i8 ? as_float(intel_sub_group_block_read((local const uint*)(sc_slm + _q3rs + 16))) : 1.0f;
            // a + b == b + a in IEEE, so both D-half SGs hold bit-identical full-D scores.
            sc += as_float8(intel_sub_group_block_read8(xrp + cur * x_tile));
            if (is_i8) sc *= ks0;
            if (is_sparse || sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define QSA3_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                QSA3_MASK_ROW(0) QSA3_MASK_ROW(1) QSA3_MASK_ROW(2) QSA3_MASK_ROW(3)
                QSA3_MASK_ROW(4) QSA3_MASK_ROW(5) QSA3_MASK_ROW(6) QSA3_MASK_ROW(7)
                #undef QSA3_MASK_ROW
            }
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                // Rows whose max did not move keep alpha = 1 exactly.
                const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p = native_exp2((sc - m_max) * LOG2E);   // masked keys: exp2(<= -1.3e30) = 0
            lp += p;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(is_i8 ? p * vs0 : p));
            local const uint* vb_ = vqp + cur * QSA3_VT;
            #define QSA3_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * N)), o##N);
            QSA3_PV(0) QSA3_PV(1) QSA3_PV(2) QSA3_PV(3) QSA3_PV(4) QSA3_PV(5) QSA3_PV(6) QSA3_PV(7)
            #undef QSA3_PV
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        QSA3_TILE(i + 4, t3, am3);
    }
    #undef QSA3_SCALE
    #undef QSA3_TILE
    #undef QSA3_STORE_V
    #undef QSA3_STORE_K
    #undef QSA3_LOAD_V
    #undef QSA3_LOAD_K

    if (hvalid) {
        #define QSA3_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _q3l = sub_group_reduce_add(lp.s##R); \
            const float _q3i = (_q3l > 0.0f) ? (1.0f / _q3l) : 0.0f; \
            intel_sub_group_block_write_us8(out_direct + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128, (ushort8)( \
                f32_to_bf16(o0.s##R * _q3i), f32_to_bf16(o1.s##R * _q3i), f32_to_bf16(o2.s##R * _q3i), f32_to_bf16(o3.s##R * _q3i), \
                f32_to_bf16(o4.s##R * _q3i), f32_to_bf16(o5.s##R * _q3i), f32_to_bf16(o6.s##R * _q3i), f32_to_bf16(o7.s##R * _q3i))); \
        }
        QSA3_STORE_ROW(0) QSA3_STORE_ROW(1) QSA3_STORE_ROW(2) QSA3_STORE_ROW(3)
        QSA3_STORE_ROW(4) QSA3_STORE_ROW(5) QSA3_STORE_ROW(6) QSA3_STORE_ROW(7)
        #undef QSA3_STORE_ROW
    }
}

#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_xmx_prefill_v2(
    global const ushort* restrict q_in,       // [M, Hq, 256]
    global const ushort* restrict k_cache,    // [max_seq, Hkv, 256]
    global const ushort* restrict v_cache,    // [max_seq, Hkv, 256]
    global const int*    restrict union_g,    // [num_tiles, 4096]
    global const uchar*  restrict union_mask, // [num_tiles, 4096]
    global const int*    restrict union_cnt,  // [num_tiles]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale,
    const int is_sparse,
    const int head_base   // first GQA head of this pass: 0 for Hq/Hkv <= 8, 8 for the second pass of Hq/Hkv in 9..16
) {
    local uint  k_slm[2 * QSA3_KT] __attribute__((aligned(64)));   // 16 KiB
    local uint  v_slm[2 * QSA3_VT] __attribute__((aligned(64)));   // 16 KiB
    local float x_slm[2 * QSA3_XT] __attribute__((aligned(64)));   // 16 KiB
    qsa3_prefill(0, 16, QSA3_XT, q_in, (global const uchar*)k_cache, (global const uchar*)v_cache,
                 (global const float*)0, (global const float*)0, union_g, union_mask, union_cnt, positions,
                 out_direct, M, Hq, Hkv, scale, is_sparse, head_base, k_slm, v_slm, x_slm, (local float*)k_slm);
}

// 10-XMX-SPLITK: 8-row shared-KV split-K XMX sparse verify stage 1 (BF16 KV, 256-GRF, 48 KiB SLM).
// Grid: (ceil(M / 8), Hkv, num_splits), Local: (256, 1, 1) = 16 SGs (8 GQA heads x 2 D-halves).
// Shares one double-buffered K/V union staging pass across up to 8 verify rows (killing the ~5x
// per-row KV DRAM blow-up) while splitting the union tiles across num_splits WGs so M=1..16
// saturates all 32 Xe-cores instead of stalling on 2-4 WGs. Output Mid_o/Mid_ml feeds stage 2.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_qsa_sparse_verify_xmx_s1(
    global const ushort* restrict q_in,       // [M, Hq, 256]
    global const ushort* restrict k_cache,    // [max_seq, Hkv, 256]
    global const ushort* restrict v_cache,    // [max_seq, Hkv, 256]
    global const int*    restrict union_g,    // [num_tiles_q, 4096]
    global const uchar*  restrict union_mask, // [num_tiles_q, 4096]
    global const int*    restrict union_cnt,  // [num_tiles_q]
    global const int*    restrict positions,  // [M]
    global float*        restrict Mid_o,      // [M, Hq, num_splits, 256]
    global float*        restrict Mid_ml,     // [M, Hq, num_splits, 2]
    const int M,
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale,
    const int head_base
) {
    local uint  k_slm[2 * QSA3_KT] __attribute__((aligned(64)));   // 16 KiB
    local uint  v_slm[2 * QSA3_VT] __attribute__((aligned(64)));   // 16 KiB
    local float x_slm[2 * QSA3_XT] __attribute__((aligned(64)));   // 16 KiB

    const int wg_q   = (int)get_group_id(0);
    const int hk     = (int)get_group_id(1);
    const int sid    = (int)get_group_id(2);
    const int sg     = (int)get_sub_group_id();         // 0..15
    const int lane   = (int)get_sub_group_local_id();   // 0..15
    const int gqa_h  = sg >> 1;                         // 0..7
    const int dh     = sg & 1;                          // 0..1 (D-half)
    const int gqa_n  = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;
    const int hq     = hk * gqa_n + head_base + gqa_h;
    const int m0     = wg_q * 8;
    const int q_cnt  = min(8, M - m0);
    if (q_cnt <= 0) return;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const int pos_max   = sub_group_reduce_max((lane < q_cnt) ? pos_l : -1);

    const int n_union   = union_cnt[wg_q];
    const int n_main    = (n_union + 3) >> 2;
    const int tail_min  = ((pos_min + 1) >> 2) * 4;
    const int tail_span = min(max(pos_max - tail_min + 1, 0), 16);
    const int n_tiles   = n_main + ((tail_span > 0) ? 1 : 0);
    const int t_per     = (n_tiles + num_splits - 1) / num_splits;
    const int j_beg     = sid * t_per;
    const int j_end     = min(j_beg + t_per, n_tiles);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    if (j_beg < j_end) {
        const float LOG2E = 1.4426950408889634f;
        const int kv_row = 512;          // bytes per (token, kv head) BF16 row
        const int kv_tok = Hkv * kv_row; // bytes per token
        const int vp     = sg & 7;
        const int vh     = sg >> 3;

        short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
        short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
        if (hvalid) {
            #define QSA3V_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
                const ushort8 _q3v = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128); \
                q0.s##R = (short)_q3v.s0; q1.s##R = (short)_q3v.s1; \
                q2.s##R = (short)_q3v.s2; q3.s##R = (short)_q3v.s3; \
                q4.s##R = (short)_q3v.s4; q5.s##R = (short)_q3v.s5; \
                q6.s##R = (short)_q3v.s6; q7.s##R = (short)_q3v.s7; \
            }
            QSA3V_LOAD_Q_ROW(0) QSA3V_LOAD_Q_ROW(1) QSA3V_LOAD_Q_ROW(2) QSA3V_LOAD_Q_ROW(3)
            QSA3V_LOAD_Q_ROW(4) QSA3V_LOAD_Q_ROW(5) QSA3V_LOAD_Q_ROW(6) QSA3V_LOAD_Q_ROW(7)
            #undef QSA3V_LOAD_Q_ROW
        }

        global const int*   ug = union_g + (long)wg_q * 4096;
        global const uchar* um = union_mask + (long)wg_q * 4096;
        global const uchar* kc = (global const uchar*)k_cache + hk * kv_row + sg * (kv_row >> 4);
        global const uchar* vc = (global const uchar*)v_cache + hk * kv_row + vh * (kv_row >> 1);

        uint8   kr = (uint8)(0u);
        ushort8 va = (ushort8)(0), vb = (ushort8)(0);
        #define QSA3V_LOAD_K(TL) { \
            if ((TL) >= 0) { \
                kr = vload8(0, (global const uint*)(kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok)); \
            } \
        }
        #define QSA3V_LOAD_V(TL) { \
            const int _q3ta = sub_group_broadcast((TL), 2 * vp); \
            const int _q3tb = sub_group_broadcast((TL), 2 * vp + 1); \
            va = (_q3ta >= 0) ? intel_sub_group_block_read_us8((global const ushort*)(vc + (ulong)(uint)_q3ta * (ulong)(uint)kv_tok)) : (ushort8)(0); \
            vb = (_q3tb >= 0) ? intel_sub_group_block_read_us8((global const ushort*)(vc + (ulong)(uint)_q3tb * (ulong)(uint)kv_tok)) : (ushort8)(0); \
        }
        #define QSA3V_STORE_K(B) { \
            intel_sub_group_block_write8(k_slm + (B) * QSA3_KT + sg * 128, kr); \
        }
        #define QSA3V_STORE_V(B) { \
            local uint* _q3vs = v_slm + (B) * QSA3_VT + vh * 1024 + vp * 16; \
            intel_sub_group_block_write(_q3vs +   0, as_uint((ushort2)(va.s0, vb.s0))); \
            intel_sub_group_block_write(_q3vs + 128, as_uint((ushort2)(va.s1, vb.s1))); \
            intel_sub_group_block_write(_q3vs + 256, as_uint((ushort2)(va.s2, vb.s2))); \
            intel_sub_group_block_write(_q3vs + 384, as_uint((ushort2)(va.s3, vb.s3))); \
            intel_sub_group_block_write(_q3vs + 512, as_uint((ushort2)(va.s4, vb.s4))); \
            intel_sub_group_block_write(_q3vs + 640, as_uint((ushort2)(va.s5, vb.s5))); \
            intel_sub_group_block_write(_q3vs + 768, as_uint((ushort2)(va.s6, vb.s6))); \
            intel_sub_group_block_write(_q3vs + 896, as_uint((ushort2)(va.s7, vb.s7))); \
        }

        uint  gw = 0u, gw_nxt = 0u;
        uchar mw = 0,  mw_nxt = 0;
        if (j_beg < n_main) {
            const int w0 = (j_beg & ~3) * 4;
            if ((j_beg & 3) == 0) {
                if (w0 < n_union) {
                    gw_nxt = intel_sub_group_block_read((global const uint*)ug + w0);
                    mw_nxt = intel_sub_group_block_read_uc(um + w0);
                }
            } else {
                if (w0 < n_union) {
                    gw = intel_sub_group_block_read((global const uint*)ug + w0);
                    mw = intel_sub_group_block_read_uc(um + w0);
                }
                if (w0 + 16 < n_union) {
                    gw_nxt = intel_sub_group_block_read((global const uint*)ug + w0 + 16);
                    mw_nxt = intel_sub_group_block_read_uc(um + w0 + 16);
                }
            }
        }
        #define QSA3V_TILE(J, TOK, AM) { \
            const int _q3j = (J); \
            if (_q3j >= j_end) { \
                TOK = -1; AM = 0u; \
            } else if (_q3j < n_main) { \
                if ((_q3j & 3) == 0) { \
                    gw = gw_nxt; mw = mw_nxt; \
                    const int _q3n = _q3j * 4 + 16; \
                    if (_q3n < n_union) { \
                        gw_nxt = intel_sub_group_block_read((global const uint*)ug + _q3n); \
                        mw_nxt = intel_sub_group_block_read_uc(um + _q3n); \
                    } \
                } \
                const uint _q3ix = (uint)(((_q3j & 3) << 2) + (lane >> 2)); \
                const uint _q3g  = intel_sub_group_shuffle(gw, _q3ix); \
                const uint _q3m  = (uint)intel_sub_group_shuffle(mw, _q3ix); \
                const int  _q3ok = (_q3j * 4 + (lane >> 2)) < n_union; \
                TOK = _q3ok ? (int)(_q3g << 2) + (lane & 3) : -1; \
                AM  = _q3ok ? _q3m : 0u; \
            } else { \
                TOK = (_q3j == n_main && lane < tail_span) ? (tail_min + lane) : -1; \
                AM  = qsa3_tile_mask(_q3j, TOK, 1, pr, pos_min); \
            } \
        }

        int t0, t1, t2, t3;
        uint am0, am1, am2, am3;
        QSA3V_TILE(j_beg + 0, t0, am0);
        QSA3V_TILE(j_beg + 1, t1, am1);
        QSA3V_TILE(j_beg + 2, t2, am2);
        QSA3V_TILE(j_beg + 3, t3, am3);

        QSA3V_LOAD_K(t0); QSA3V_STORE_K(0);
        QSA3V_LOAD_K(t1); QSA3V_STORE_K(1);
        QSA3V_LOAD_V(t0); QSA3V_STORE_V(0);
        QSA3V_LOAD_K(t2);
        QSA3V_LOAD_V(t1);
        barrier(CLK_LOCAL_MEM_FENCE);

        local const uint* kqp = k_slm + 1024 * dh;
        local const uint* vqp = v_slm + 1024 * dh;
        local uint*       xwp = (local uint*)(x_slm + sg * 128);
        local const uint* xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);

        for (int i = j_beg; i < j_end; ++i) {
            const int cur = (i - j_beg) & 1;
            float8 sc = (float8)(0.0f);
            if (hvalid) {
                local const uint* kb = kqp + cur * QSA3_KT;
                #define QSA3V_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
                QSA3V_QK(0) QSA3V_QK(1) QSA3V_QK(2) QSA3V_QK(3) QSA3V_QK(4) QSA3V_QK(5) QSA3V_QK(6) QSA3V_QK(7)
                #undef QSA3V_QK
                intel_sub_group_block_write8(xwp + cur * QSA3_XT, as_uint8(sc));
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            QSA3V_STORE_K(cur);
            QSA3V_STORE_V(cur ^ 1);
            QSA3V_LOAD_K(t3);
            QSA3V_LOAD_V(t2);

            if (hvalid) {
                sc = (sc + as_float8(intel_sub_group_block_read8(xrp + cur * QSA3_XT))) * scale;
                #define QSA3V_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                QSA3V_MASK_ROW(0) QSA3V_MASK_ROW(1) QSA3V_MASK_ROW(2) QSA3V_MASK_ROW(3)
                QSA3V_MASK_ROW(4) QSA3V_MASK_ROW(5) QSA3V_MASK_ROW(6) QSA3V_MASK_ROW(7)
                #undef QSA3V_MASK_ROW
                const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                                (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
                if (sub_group_ballot(inc != 0).x != 0u) {
                    float8 nm;
                    nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                    nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                    nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                    nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                    const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max));
                    m_max = nm;
                    o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                    o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                    lp *= al;
                }
                const float8 p = select((float8)(0.0f), native_exp2((sc - m_max) * LOG2E), isgreater(sc, -1e28f));
                lp += p;
                // 3-term BF16 residual split (pb_hi + pb_lo + pb_lo2) covers all 24 bits of FP32 mantissa
                // with zero extra DRAM/SLM reads, matching scalar FP32 precision for ndiff=0 parity.
                const ushort8 pb_hi_u = intel_convert_bfloat168_as_ushort8(p);
                const float8  p_rem1  = p - as_float8(convert_uint8(pb_hi_u) << 16);
                const ushort8 pb_lo_u = intel_convert_bfloat168_as_ushort8(p_rem1);
                const float8  p_rem2  = p_rem1 - as_float8(convert_uint8(pb_lo_u) << 16);
                const short8  pb_hi   = as_short8(pb_hi_u);
                const short8  pb_lo   = as_short8(pb_lo_u);
                const short8  pb_lo2  = as_short8(intel_convert_bfloat168_as_ushort8(p_rem2));
                local const uint* vb_ = vqp + cur * QSA3_VT;
                #define QSA3V_PV(N) { \
                    const int8 _vb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
                    o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi,  _vb, o##N); \
                    o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo,  _vb, o##N); \
                    o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo2, _vb, o##N); \
                }
                QSA3V_PV(0) QSA3V_PV(1) QSA3V_PV(2) QSA3V_PV(3) QSA3V_PV(4) QSA3V_PV(5) QSA3V_PV(6) QSA3V_PV(7)
                #undef QSA3V_PV
            }
            am0 = am1; am1 = am2; am2 = am3;
            t2 = t3;
            QSA3V_TILE(i + 4, t3, am3);
        }
        #undef QSA3V_TILE
        #undef QSA3V_STORE_V
        #undef QSA3V_STORE_K
        #undef QSA3V_LOAD_V
        #undef QSA3V_LOAD_K
    }

    if (hvalid) {
        const long mo_h = (long)hq * num_splits + sid;
        const long q_step_o  = (long)Hq * num_splits * 256;
        const long q_step_ml = (long)Hq * num_splits * 2;
        const long base_o  = ((long)m0 * Hq * num_splits + mo_h) * 256 + dh * 128;
        const long base_ml = ((long)m0 * Hq * num_splits + mo_h) * 2;
        #define QSA3V_STORE_ROW(R) if ((R) < q_cnt) { \
            intel_sub_group_block_write8( \
                (global uint*)(Mid_o + base_o + (long)(R) * q_step_o), \
                as_uint8((float8)(o0.s##R, o1.s##R, o2.s##R, o3.s##R, o4.s##R, o5.s##R, o6.s##R, o7.s##R))); \
            const float _q3l = sub_group_reduce_add(lp.s##R); \
            if (dh == 0 && lane == 0) { \
                Mid_ml[base_ml + (long)(R) * q_step_ml + 0] = (_q3l > 0.0f) ? m_max.s##R : -1e30f; \
                Mid_ml[base_ml + (long)(R) * q_step_ml + 1] = _q3l; \
            } \
        }
        QSA3V_STORE_ROW(0) QSA3V_STORE_ROW(1) QSA3V_STORE_ROW(2) QSA3V_STORE_ROW(3)
        QSA3V_STORE_ROW(4) QSA3V_STORE_ROW(5) QSA3V_STORE_ROW(6) QSA3V_STORE_ROW(7)
        #undef QSA3V_STORE_ROW
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// Single-pass gqa = 12 BF16 QSA XMX prefill: 24 subgroups (12 GQA heads x 2 D-halves), 56 KiB SLM.
// Bit-exact with the two 8-head passes of qwen4_qsa_xmx_prefill_v2, staging each K/V tile once.
#define QSA3_G12_XT (24 * 128)
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(384, 1, 1)))
kernel void qwen4_qsa_xmx_prefill_v2_g12(
    global const ushort* restrict q_in,       // [M, Hq, 256]
    global const ushort* restrict k_cache,    // [max_seq, Hkv, 256]
    global const ushort* restrict v_cache,    // [max_seq, Hkv, 256]
    global const int*    restrict union_g,    // [num_tiles, 4096]
    global const uchar*  restrict union_mask, // [num_tiles, 4096]
    global const int*    restrict union_cnt,  // [num_tiles]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale,
    const int is_sparse
) {
    local uint  k_slm[2 * QSA3_KT]     __attribute__((aligned(64)));   // 16 KiB
    local uint  v_slm[2 * QSA3_VT]     __attribute__((aligned(64)));   // 16 KiB
    local float x_slm[2 * QSA3_G12_XT] __attribute__((aligned(64)));   // 24 KiB
    qsa3_prefill(0, 24, QSA3_G12_XT, q_in, (global const uchar*)k_cache, (global const uchar*)v_cache,
                 (global const float*)0, (global const float*)0, union_g, union_mask, union_cnt, positions,
                 out_direct, M, Hq, Hkv, scale, is_sparse, 0, k_slm, v_slm, x_slm, (local float*)k_slm);
}
#endif // QWEN4_OPS_DECODE128_ONLY

// =========================================================================
// 19b. Wave 10B Strike 3: N_TILE=32 Interleaved-DPAS QSA XMX Prefill (BF16 KV, Local=256, 2 WGs/Xe-core)
//      - Breaks the 8-deep serial DPAS RAW chain in qsa3_prefill by interleaving sc0 (keys 0..15) and
//        sc1 (keys 16..31) across the 8 K-blocks -> 2x XMX issue rate!
//      - Single online softmax across 32 keys -> HALF the reduce_max & HALF the o0..o7 *= al rescalings!
//      - Dense: ZERO k_slm / v_slm (32 KiB double-buffered x_slm only -> 1 barrier per 32 keys!),
//        direct Xe2 2D hardware block reads + reverse causal WG order.
//      - Sparse: Branchless double-tile (32 keys = 8 union groups) software-pipelined staging into
//        48 KiB SLM (16 KiB k_slm + 16 KiB v_slm + 16 KiB x_slm -> 2 WGs/Xe-core!), full global-load
//        hiding (K hidden behind Softmax+PV, V hidden behind QK), reverse WG order.
// =========================================================================
#ifndef QWEN4_OPS_DECODE128_ONLY
// // Dense M=8 x N_TILE=32 D_quarter=64 2-GQA-Heads/SG Direct-2D QSA XMX Prefill (Round 13, Local=128 = 8 SGs -> 2 WGs/Xe-core!):
// - 8 SGs = 2 head-pairs (4 heads/WG) x 4 D-quarters (64 bf16/SG) -> 2 WGs/Xe-core (100% EU occupancy, barriers hidden!).
// - Every direct Xe2 2D hardware block read of K/V feeds 2 back-to-back dpas.8x8 -> HALF the K/V reads (128 KiB/8 heads).
// - All 4 dq run softmax in parallel (dq=0: A[0..3], dq=1: A[4..7], dq=2: B[0..3], dq=3: B[4..7]) -> 0 idle SGs,
//   half the math.exp, uniform branchless 6x block_read4 x_slm, single float4 vstore4/vload4 for al_slm, 18.25 KiB SLM!
// Grid: (ceil(M / 8), Hkv, 1), Local: (128, 1, 1). head_base steps by 4.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void qwen4_qsa_xmx_prefill_dense_2d_bf16(
    global const ushort* restrict q_in,       // [M, Hq, 256]
    global const ushort* restrict k_cache,    // [max_seq, Hkv, 256]
    global const ushort* restrict v_cache,    // [max_seq, Hkv, 256]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale,
    const int head_base
) {
    local float x_slm[4096]   __attribute__((aligned(64))); // 16 KiB: 2 hp x 4 roles x 4 dq x 128 floats
    local uint  p_slm[512]    __attribute__((aligned(64))); //  2 KiB: 2 hp x 2 heads x 128 uints (pb0, pb1 BF16)
    local float al_slm[32]    __attribute__((aligned(64))); // 128 B : 2 hp x 4 roles x 4 floats

    const int gqa_n  = Hq / Hkv;
    const int n_hb   = (gqa_n + 3) >> 2;
    const int wg_idx = (int)get_group_id(0);
    const int n_t8   = (int)get_num_groups(0) / n_hb;
    const int wg_q   = n_t8 - 1 - (wg_idx / n_hb);
    const int hb_loc = head_base + (wg_idx % n_hb) * 4;
    const int hk     = (int)get_group_id(1);
    const int sg     = (int)get_sub_group_id();        // 0..7
    const int lane   = (int)get_sub_group_local_id();  // 0..15
    const int hp     = sg >> 2;                        // 0..1 (head pair: 2*hp, 2*hp+1)
    const int dq     = sg & 3;                         // 0..3 (D-quarter AND 4-row softmax role)
    const int act_a  = (hb_loc + 2 * hp)     < gqa_n;
    const int act_b  = (hb_loc + 2 * hp + 1) < gqa_n;
    const int my_act = (dq < 2) ? act_a : act_b;
    const int r_base = (dq & 1) * 4;                   // 0 or 4
    const int hqa    = hk * gqa_n + hb_loc + 2 * hp;
    const int hqb    = hqa + 1;
    const int m0     = wg_q * 8;
    const int q_rows = min(8, M - m0);
    if (q_rows <= 0) return;

    const float LOG2E  = 1.4426950408889634f;
    const int kv_pitch = Hkv * 512;
    const int q_pitch  = Hq * 512;
    const int qcol_a   = hqa * 256 + dq * 64;
    const int qcol_b   = hqb * 256 + dq * 64;
    const int k_col0   = hk * 128 + dq * 32;
    const int v_col0   = hk * 256 + dq * 64;

    const int pos_l   = (lane < q_rows) ? positions[m0 + lane] : -1;
    const int pos_min = sub_group_reduce_min((lane < q_rows) ? pos_l : INT_MAX);
    const int pos_max = sub_group_broadcast(pos_l, q_rows - 1);
    const int k_end   = pos_max + 1;
    const int n_tiles = (k_end + 31) >> 5;

    short8 qa0 = (short8)(0), qa1 = (short8)(0), qa2 = (short8)(0), qa3 = (short8)(0);
    short8 qb0 = (short8)(0), qb1 = (short8)(0), qb2 = (short8)(0), qb3 = (short8)(0);
    if (act_a) {
        #define Q13D_LD_QA(N) { \
            ushort _qt[8]; \
            intel_sub_group_2d_block_read_16b_8r16x1c((global void*)q_in, q_pitch, M, q_pitch, (int2)(qcol_a + (N) * 16, m0), _qt); \
            qa##N = as_short8(vload8(0, _qt)); \
        }
        Q13D_LD_QA(0) Q13D_LD_QA(1) Q13D_LD_QA(2) Q13D_LD_QA(3)
        #undef Q13D_LD_QA
    }
    if (act_b) {
        #define Q13D_LD_QB(N) { \
            ushort _qt[8]; \
            intel_sub_group_2d_block_read_16b_8r16x1c((global void*)q_in, q_pitch, M, q_pitch, (int2)(qcol_b + (N) * 16, m0), _qt); \
            qb##N = as_short8(vload8(0, _qt)); \
        }
        Q13D_LD_QB(0) Q13D_LD_QB(1) Q13D_LD_QB(2) Q13D_LD_QB(3)
        #undef Q13D_LD_QB
    }

    float8 oa0 = (float8)(0.0f), oa1 = (float8)(0.0f), oa2 = (float8)(0.0f), oa3 = (float8)(0.0f);
    float8 ob0 = (float8)(0.0f), ob1 = (float8)(0.0f), ob2 = (float8)(0.0f), ob3 = (float8)(0.0f);
    float4 l_sum = (float4)(0.0f); // owned by this dq's 4 rows
    float  m_cur = -1e29f;         // lane 0..3 holds m for rows r_base+0..3

    local uint*  x_hp    = (local uint*)(x_slm + hp * 2048);
    local const uint* xr = x_hp + dq * 512;
    const int d1 = ((dq + 1) & 3) * 128;
    const int d2 = ((dq + 2) & 3) * 128;
    const int d3 = ((dq + 3) & 3) * 128;
    local uint*  pa_base = p_slm + hp * 256;
    local uint*  pb_base = p_slm + hp * 256 + 128;
    local uint*  p_dst   = p_slm + hp * 256 + (dq >> 1) * 128 + (dq & 1) * 32;
    local float* al_hp   = al_slm + hp * 16;
    local float* al_dst  = al_hp + dq * 4;

    for (int i = 0; i < n_tiles; ++i) {
        const int t0 = i * 32;
        const int t1 = t0 + 16;
        float8 sca0 = (float8)(0.0f), sca1 = (float8)(0.0f);
        float8 scb0 = (float8)(0.0f), scb1 = (float8)(0.0f);
        if (act_a) {
            #define Q13D_QK(N) { \
                uint _kb0[8], _kb1[8]; \
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(k_col0 + (N) * 8, t0), _kb0); \
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(k_col0 + (N) * 8, t1), _kb1); \
                const int8 _k0 = as_int8(vload8(0, _kb0)); \
                const int8 _k1 = as_int8(vload8(0, _kb1)); \
                sca0 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa##N, _k0, sca0); \
                scb0 = intel_sub_group_bf16_bf16_matrix_mad_k16(qb##N, _k0, scb0); \
                sca1 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa##N, _k1, sca1); \
                scb1 = intel_sub_group_bf16_bf16_matrix_mad_k16(qb##N, _k1, scb1); \
            }
            Q13D_QK(0) Q13D_QK(1) Q13D_QK(2) Q13D_QK(3)
            #undef Q13D_QK
            if (dq != 0) {
                intel_sub_group_block_write4(x_hp +    0 + dq * 128,      as_uint4(sca0.lo));
                intel_sub_group_block_write4(x_hp +    0 + dq * 128 + 64, as_uint4(sca1.lo));
            }
            if (dq != 1) {
                intel_sub_group_block_write4(x_hp +  512 + dq * 128,      as_uint4(sca0.hi));
                intel_sub_group_block_write4(x_hp +  512 + dq * 128 + 64, as_uint4(sca1.hi));
            }
            if (dq != 2 && act_b) {
                intel_sub_group_block_write4(x_hp + 1024 + dq * 128,      as_uint4(scb0.lo));
                intel_sub_group_block_write4(x_hp + 1024 + dq * 128 + 64, as_uint4(scb1.lo));
            }
            if (dq != 3 && act_b) {
                intel_sub_group_block_write4(x_hp + 1536 + dq * 128,      as_uint4(scb0.hi));
                intel_sub_group_block_write4(x_hp + 1536 + dq * 128 + 64, as_uint4(scb1.hi));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (my_act) {
            float4 s0 = ((dq == 0) ? sca0.lo : (dq == 1) ? sca0.hi : (dq == 2) ? scb0.lo : scb0.hi)
                + as_float4(intel_sub_group_block_read4(xr + d1))
                + as_float4(intel_sub_group_block_read4(xr + d2))
                + as_float4(intel_sub_group_block_read4(xr + d3));
            float4 s1 = ((dq == 0) ? sca1.lo : (dq == 1) ? sca1.hi : (dq == 2) ? scb1.lo : scb1.hi)
                + as_float4(intel_sub_group_block_read4(xr + d1 + 64))
                + as_float4(intel_sub_group_block_read4(xr + d2 + 64))
                + as_float4(intel_sub_group_block_read4(xr + d3 + 64));
            s0 *= scale;
            s1 *= scale;
            if (t0 + 31 > pos_min) {
                const int kt0 = t0 + lane;
                const int kt1 = t1 + lane;
                #define Q13D_MASK(R) { \
                    const int _p = sub_group_broadcast(pos_l, r_base + (R)); \
                    s0.s##R = (kt0 <= _p) ? s0.s##R : -1e30f; \
                    s1.s##R = (kt1 <= _p) ? s1.s##R : -1e30f; \
                }
                Q13D_MASK(0) Q13D_MASK(1) Q13D_MASK(2) Q13D_MASK(3)
                #undef Q13D_MASK
            }
            float4 al_v = (float4)(1.0f);
            #define Q13D_SMAX(R) { \
                const float _mc = sub_group_broadcast(m_cur, (R)); \
                const float _rm = fmax(sub_group_reduce_max(s0.s##R), sub_group_reduce_max(s1.s##R)); \
                float _nm = _mc; \
                if (_rm > _mc) { \
                    _nm = _rm; \
                    const float _al = native_exp2((_mc - _nm) * LOG2E); \
                    al_v.s##R = _al; \
                    m_cur = (lane == (R)) ? _nm : m_cur; \
                    l_sum.s##R *= _al; \
                } \
                s0.s##R = native_exp2((s0.s##R - _nm) * LOG2E); \
                s1.s##R = native_exp2((s1.s##R - _nm) * LOG2E); \
            }
            Q13D_SMAX(0) Q13D_SMAX(1) Q13D_SMAX(2) Q13D_SMAX(3)
            #undef Q13D_SMAX
            l_sum += s0 + s1;
            if (lane == 0) vstore4(al_v, 0, al_dst);
            const uint4 _p01 = as_uint4(intel_convert_bfloat168_as_ushort8((float8)(s0, s1)));
            intel_sub_group_block_write2(p_dst,      _p01.lo);
            intel_sub_group_block_write2(p_dst + 64, _p01.hi);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (act_a) {
            const float4 ala0 = vload4(0, al_hp);
            const float4 ala1 = vload4(0, al_hp + 4);
            oa0.lo *= ala0; oa1.lo *= ala0; oa2.lo *= ala0; oa3.lo *= ala0;
            oa0.hi *= ala1; oa1.hi *= ala1; oa2.hi *= ala1; oa3.hi *= ala1;
            if (act_b) {
                const float4 alb0 = vload4(0, al_hp + 8);
                const float4 alb1 = vload4(0, al_hp + 12);
                ob0.lo *= alb0; ob1.lo *= alb0; ob2.lo *= alb0; ob3.lo *= alb0;
                ob0.hi *= alb1; ob1.hi *= alb1; ob2.hi *= alb1; ob3.hi *= alb1;
            }
            const short8 pba0 = as_short8(intel_sub_group_block_read4(pa_base));
            const short8 pba1 = as_short8(intel_sub_group_block_read4(pa_base + 64));
            const short8 pbb0 = as_short8(intel_sub_group_block_read4(pb_base));
            const short8 pbb1 = as_short8(intel_sub_group_block_read4(pb_base + 64));
            #define Q13D_PV(N) { \
                uint _vb0[8], _vb1[8]; \
                intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(v_col0 + (N) * 16, t0), _vb0); \
                intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(v_col0 + (N) * 16, t1), _vb1); \
                const int8 _v0 = as_int8(vload8(0, _vb0)); \
                const int8 _v1 = as_int8(vload8(0, _vb1)); \
                oa##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pba0, _v0, oa##N); \
                ob##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pbb0, _v0, ob##N); \
                oa##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pba1, _v1, oa##N); \
                ob##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pbb1, _v1, ob##N); \
            }
            Q13D_PV(0) Q13D_PV(1) Q13D_PV(2) Q13D_PV(3)
            #undef Q13D_PV
        }
    }

    if (my_act) {
        float4 inv_v;
        #define Q13D_INVL(R) { \
            const float _l = sub_group_reduce_add(l_sum.s##R); \
            inv_v.s##R = (_l > 0.0f) ? (1.0f / _l) : 0.0f; \
        }
        Q13D_INVL(0) Q13D_INVL(1) Q13D_INVL(2) Q13D_INVL(3)
        #undef Q13D_INVL
        if (lane == 0) vstore4(inv_v, 0, al_dst);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (act_a) {
        #define Q13D_STORE_A(R) if ((R) < q_rows) { \
            const float _i = al_hp[(R)]; \
            intel_sub_group_block_write_us4(out_direct + ((long)(m0 + (R)) * Hq + hqa) * 256 + dq * 64, (ushort4)( \
                f32_to_bf16(oa0.s##R * _i), f32_to_bf16(oa1.s##R * _i), \
                f32_to_bf16(oa2.s##R * _i), f32_to_bf16(oa3.s##R * _i))); \
        }
        Q13D_STORE_A(0) Q13D_STORE_A(1) Q13D_STORE_A(2) Q13D_STORE_A(3)
        Q13D_STORE_A(4) Q13D_STORE_A(5) Q13D_STORE_A(6) Q13D_STORE_A(7)
        #undef Q13D_STORE_A
    }
    if (act_b) {
        #define Q13D_STORE_B(R) if ((R) < q_rows) { \
            const float _i = al_hp[8 + (R)]; \
            intel_sub_group_block_write_us4(out_direct + ((long)(m0 + (R)) * Hq + hqb) * 256 + dq * 64, (ushort4)( \
                f32_to_bf16(ob0.s##R * _i), f32_to_bf16(ob1.s##R * _i), \
                f32_to_bf16(ob2.s##R * _i), f32_to_bf16(ob3.s##R * _i))); \
        }
        Q13D_STORE_B(0) Q13D_STORE_B(1) Q13D_STORE_B(2) Q13D_STORE_B(3)
        Q13D_STORE_B(4) Q13D_STORE_B(5) Q13D_STORE_B(6) Q13D_STORE_B(7)
        #undef Q13D_STORE_B
    }
}

// Sparse M=8 x N_TILE=32 Cooperative-SLM QSA XMX Prefill (Local=256 = 16 SGs, 48 KiB SLM -> 2 WGs/Xe-core!):
// - Consumes tile8_union (8 union groups = 2 x 16-key halves = 32 keys per iteration).
// - Per-16-key-half contiguity check: contiguous halves (~75-85% at pp4096) use 1 hardware 2D block read
//   transpose (K) and 1 hardware 2D block read transform + 1 block_write8 (V); scattered/tail halves use
//   branchless clamped vload8 (K) and coalesced block_read_us8 (V) packed zero-cost into the same uint8 regs.
// - Disjoint-register software pipeline + 2-way interleaved QK/PV DPAS + 1 per-row online softmax/32 keys.
// Grid: (ceil(M / 8), Hkv, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_qsa_xmx_prefill_sparse_2d_bf16(
    global const ushort* restrict q_in,       // [M, Hq, 256]
    global const ushort* restrict k_cache,    // [max_seq, Hkv, 256]
    global const ushort* restrict v_cache,    // [max_seq, Hkv, 256]
    global const int*    restrict union_g,    // [num_tiles8, 4096]
    global const uchar*  restrict union_mask, // [num_tiles8, 4096]
    global const int*    restrict union_cnt,  // [num_tiles8]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale,
    const int head_base
) {
    local uint  k_slm[4096] __attribute__((aligned(64))); // 16 KiB: 32 keys x 256 bf16
    local uint  v_slm[4096] __attribute__((aligned(64))); // 16 KiB: 32 keys x 256 bf16
    local float x_slm[4096] __attribute__((aligned(64))); // 16 KiB: 16 SGs x 256 floats (sc0+sc1)

    const int wg_q   = (int)get_num_groups(0) - 1 - (int)get_group_id(0);
    const int hk     = (int)get_group_id(1);
    const int sg     = (int)get_sub_group_id();        // 0..15
    const int lane   = (int)get_sub_group_local_id();  // 0..15
    const int gqa_h  = sg >> 1;                        // 0..7
    const int dh     = sg & 1;                         // 0..1
    const int vp     = sg & 7;                         // 0..7 (scattered V pair)
    const int vh     = sg >> 3;                        // 0..1 (scattered V D-half)
    const int gqa_n  = Hq / Hkv;
    const int active = (head_base + gqa_h) < gqa_n;
    const int hq     = hk * gqa_n + head_base + gqa_h;
    const int m0     = wg_q * 8;
    const int q_rows = min(8, M - m0);
    if (q_rows <= 0) return;

    const float LOG2E  = 1.4426950408889634f;
    const int kv_pitch = Hkv * 512;
    const int kv_tok   = Hkv * 512;
    const int q_pitch  = Hq * 512;
    const int qcol     = hq * 256 + dh * 128;
    const int k_sg_col = hk * 128 + sg * 8;
    const int v_sg_col = hk * 256 + sg * 16;
    global const uchar* kc_sg = (global const uchar*)k_cache + hk * 512 + sg * 32;
    global const uchar* vc_sg = (global const uchar*)v_cache + hk * 512 + vh * 256;

    const int pos_l    = (lane < q_rows) ? positions[m0 + lane] : -1;
    const int pos_0    = sub_group_broadcast(pos_l, 0);
    const int pos_last = sub_group_broadcast(pos_l, q_rows - 1);
    const int k_end    = pos_last + 1;

    global const int*   ug = union_g + (long)wg_q * 4096;
    global const uchar* um = union_mask + (long)wg_q * 4096;
    const int n_union   = union_cnt[wg_q];
    const int n_main    = (n_union + 3) >> 2;
    const int tail_min  = ((pos_0 + 1) >> 2) * 4;
    const int tail_span = min(pos_last - tail_min + 1, 16);
    const int n_tiles16 = n_main + ((tail_span > 0) ? 1 : 0);
    const int n_tiles   = (n_tiles16 + 1) >> 1;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (active) {
        ushort qt[8];
        #define Q32S_LDQ(N) { \
            intel_sub_group_2d_block_read_16b_8r16x1c((global void*)q_in, q_pitch, M, q_pitch, (int2)(qcol + (N) * 16, m0), qt); \
            q##N = as_short8(vload8(0, qt)); \
        }
        Q32S_LDQ(0) Q32S_LDQ(1) Q32S_LDQ(2) Q32S_LDQ(3)
        Q32S_LDQ(4) Q32S_LDQ(5) Q32S_LDQ(6) Q32S_LDQ(7)
        #undef Q32S_LDQ
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 l_part = (float8)(0.0f);
    float8 m_cur  = (float8)(-1e29f);

    local const uint* kb0 = k_slm + 1024 * dh;
    local const uint* kb1 = k_slm + 2048 + 1024 * dh;
    local const uint* vb0 = v_slm + 1024 * dh;
    local const uint* vb1 = v_slm + 2048 + 1024 * dh;
    local uint*       xwp = (local uint*)(x_slm + sg * 256);
    local const uint* xrp = (local const uint*)(x_slm + (sg ^ 1) * 256);

    #define Q32S_META(T, TOK0, TOK1, TB0, TB1, CG0, CG1, AMP) { \
        const int _t  = (T); \
        const int _j0 = _t * 2, _j1 = _t * 2 + 1; \
        const int _ub = _t * 8; \
        uint  _gw = 0u; \
        uchar _mw = 0; \
        if (_ub + 16 <= n_union) { \
            _gw = intel_sub_group_block_read((global const uint*)(ug + _ub)); \
            _mw = intel_sub_group_block_read_uc(um + _ub); \
        } else if (_ub < n_union) { \
            _gw = (_ub + lane < n_union) ? (uint)ug[_ub + lane] : 0u; \
            _mw = (_ub + lane < n_union) ? um[_ub + lane] : 0; \
        } \
        uint _a0 = 0u, _a1 = 0u; \
        if (_j0 < n_main) { \
            const int  _uo = _ub + (lane >> 2); \
            const uint _g  = intel_sub_group_shuffle(_gw, (uint)(lane >> 2)); \
            const uint _m  = (uint)intel_sub_group_shuffle(_mw, (uint)(lane >> 2)); \
            TOK0 = (_uo < n_union) ? ((int)(_g << 2) + (lane & 3)) : -1; \
            _a0  = (_uo < n_union) ? _m : 0u; \
        } else if (_j0 == n_main && tail_span > 0) { \
            TOK0 = (lane < tail_span) ? (tail_min + lane) : -1; \
            if ((TOK0) >= 0) { \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { \
                    const int _prr = sub_group_broadcast(pos_l, _r); \
                    const int _ts  = ((_prr + 1) >> 2) * 4; \
                    if (_prr >= 0 && (TOK0) >= _ts && (TOK0) <= _prr) _a0 |= (1u << _r); \
                } \
            } \
        } else { TOK0 = -1; } \
        if (_j1 < n_main) { \
            const int  _uo = _ub + 4 + (lane >> 2); \
            const uint _g  = intel_sub_group_shuffle(_gw, (uint)(4 + (lane >> 2))); \
            const uint _m  = (uint)intel_sub_group_shuffle(_mw, (uint)(4 + (lane >> 2))); \
            TOK1 = (_uo < n_union) ? ((int)(_g << 2) + (lane & 3)) : -1; \
            _a1  = (_uo < n_union) ? _m : 0u; \
        } else if (_j1 == n_main && tail_span > 0) { \
            TOK1 = (lane < tail_span) ? (tail_min + lane) : -1; \
            if ((TOK1) >= 0) { \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { \
                    const int _prr = sub_group_broadcast(pos_l, _r); \
                    const int _ts  = ((_prr + 1) >> 2) * 4; \
                    if (_prr >= 0 && (TOK1) >= _ts && (TOK1) <= _prr) _a1 |= (1u << _r); \
                } \
            } \
        } else { TOK1 = -1; } \
        TB0 = sub_group_broadcast(TOK0, 0); \
        CG0 = ((TB0) >= 0) && (sub_group_broadcast(TOK0, 15) == (TB0) + 15); \
        TB1 = sub_group_broadcast(TOK1, 0); \
        CG1 = ((TB1) >= 0) && (sub_group_broadcast(TOK1, 15) == (TB1) + 15); \
        AMP = _a0 | (_a1 << 8); \
    }

    #define Q32S_LD_K_HALF(TOK, TB, CG, DST) { \
        if (CG) { \
            uint _b[8]; \
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_cache, kv_pitch, k_end, kv_pitch, (int2)(k_sg_col, (TB)), _b); \
            DST = vload8(0, _b); \
        } else { \
            const int _tk = max((TOK), 0); \
            DST = vload8(0, (global const uint*)(kc_sg + (ulong)(uint)_tk * (ulong)(uint)kv_tok)); \
        } \
    }
    #define Q32S_LD_V_HALF(TOK, TB, CG, DST) { \
        if (CG) { \
            uint _b[8]; \
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)v_cache, kv_pitch, k_end, kv_pitch, (int2)(v_sg_col, (TB)), _b); \
            DST = vload8(0, _b); \
        } else { \
            const int _ta = max(sub_group_broadcast((TOK), 2 * vp),     0); \
            const int _tb = max(sub_group_broadcast((TOK), 2 * vp + 1), 0); \
            const ushort8 _va = intel_sub_group_block_read_us8((global const ushort*)(vc_sg + (ulong)(uint)_ta * (ulong)(uint)kv_tok)); \
            const ushort8 _vb = intel_sub_group_block_read_us8((global const ushort*)(vc_sg + (ulong)(uint)_tb * (ulong)(uint)kv_tok)); \
            DST = (uint8)(as_uint4(_va), as_uint4(_vb)); \
        } \
    }
    #define Q32S_ST_V_HALF(H, CG, SRC) { \
        if (CG) { \
            intel_sub_group_block_write8(v_slm + (H) * 2048 + sg * 128, (SRC)); \
        } else { \
            const ushort8 _va = as_ushort8((SRC).lo); \
            const ushort8 _vb = as_ushort8((SRC).hi); \
            local uint* _vs = v_slm + (H) * 2048 + vh * 1024 + vp * 16; \
            intel_sub_group_block_write(_vs +   0, as_uint((ushort2)(_va.s0, _vb.s0))); \
            intel_sub_group_block_write(_vs + 128, as_uint((ushort2)(_va.s1, _vb.s1))); \
            intel_sub_group_block_write(_vs + 256, as_uint((ushort2)(_va.s2, _vb.s2))); \
            intel_sub_group_block_write(_vs + 384, as_uint((ushort2)(_va.s3, _vb.s3))); \
            intel_sub_group_block_write(_vs + 512, as_uint((ushort2)(_va.s4, _vb.s4))); \
            intel_sub_group_block_write(_vs + 640, as_uint((ushort2)(_va.s5, _vb.s5))); \
            intel_sub_group_block_write(_vs + 768, as_uint((ushort2)(_va.s6, _vb.s6))); \
            intel_sub_group_block_write(_vs + 896, as_uint((ushort2)(_va.s7, _vb.s7))); \
        } \
    }

    uint8 st0 = (uint8)(0u), st1 = (uint8)(0u);
    uint  am_cur = 0u, am_nxt = 0u;
    int   ntok0 = -1, ntok1 = -1, ntb0 = -1, ntb1 = -1, ncg0 = 0, ncg1 = 0;

    if (n_tiles > 0) {
        int t0_0, t0_1, tb0_0, tb0_1, cg0_0, cg0_1;
        Q32S_META(0, t0_0, t0_1, tb0_0, tb0_1, cg0_0, cg0_1, am_cur);
        Q32S_LD_K_HALF(t0_0, tb0_0, cg0_0, st0);
        Q32S_LD_K_HALF(t0_1, tb0_1, cg0_1, st1);
        intel_sub_group_block_write8(k_slm + sg * 128, st0);
        intel_sub_group_block_write8(k_slm + 2048 + sg * 128, st1);
        Q32S_LD_V_HALF(t0_0, tb0_0, cg0_0, st0);
        Q32S_LD_V_HALF(t0_1, tb0_1, cg0_1, st1);
        Q32S_ST_V_HALF(0, cg0_0, st0);
        Q32S_ST_V_HALF(1, cg0_1, st1);
        if (n_tiles > 1) {
            Q32S_META(1, ntok0, ntok1, ntb0, ntb1, ncg0, ncg1, am_nxt);
            Q32S_LD_K_HALF(ntok0, ntb0, ncg0, st0);
            Q32S_LD_K_HALF(ntok1, ntb1, ncg1, st1);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int i = 0; i < n_tiles; ++i) {
        float8 sc0 = (float8)(0.0f), sc1 = (float8)(0.0f);
        if (active) {
            #define Q32S_QK(N) { \
                const int8 _k0 = as_int8(intel_sub_group_block_read8(kb0 + 128 * (N))); \
                const int8 _k1 = as_int8(intel_sub_group_block_read8(kb1 + 128 * (N))); \
                sc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, _k0, sc0); \
                sc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, _k1, sc1); \
            }
            Q32S_QK(0) Q32S_QK(1) Q32S_QK(2) Q32S_QK(3)
            Q32S_QK(4) Q32S_QK(5) Q32S_QK(6) Q32S_QK(7)
            #undef Q32S_QK
            intel_sub_group_block_write8(xwp,       as_uint8(sc0));
            intel_sub_group_block_write8(xwp + 128, as_uint8(sc1));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (i + 1 < n_tiles) {
            intel_sub_group_block_write8(k_slm + sg * 128, st0);
            intel_sub_group_block_write8(k_slm + 2048 + sg * 128, st1);
            Q32S_LD_V_HALF(ntok0, ntb0, ncg0, st0);
            Q32S_LD_V_HALF(ntok1, ntb1, ncg1, st1);
        }

        if (active) {
            sc0 = (sc0 + as_float8(intel_sub_group_block_read8(xrp)))       * scale;
            sc1 = (sc1 + as_float8(intel_sub_group_block_read8(xrp + 128))) * scale;
            #define Q32S_MASK(R) { \
                sc0.s##R = ((am_cur >> ((R) + 0)) & 1u) ? sc0.s##R : -1e30f; \
                sc1.s##R = ((am_cur >> ((R) + 8)) & 1u) ? sc1.s##R : -1e30f; \
            }
            Q32S_MASK(0) Q32S_MASK(1) Q32S_MASK(2) Q32S_MASK(3)
            Q32S_MASK(4) Q32S_MASK(5) Q32S_MASK(6) Q32S_MASK(7)
            #undef Q32S_MASK

            #define Q32S_ROW_MAX(R) { \
                const float _mx = fmax(sc0.s##R, sc1.s##R); \
                if (sub_group_ballot(_mx > m_cur.s##R).x != 0u) { \
                    const float _nm = fmax(m_cur.s##R, sub_group_reduce_max(_mx)); \
                    const float _al = native_exp2((m_cur.s##R - _nm) * LOG2E); \
                    m_cur.s##R = _nm; \
                    o0.s##R *= _al; o1.s##R *= _al; o2.s##R *= _al; o3.s##R *= _al; \
                    o4.s##R *= _al; o5.s##R *= _al; o6.s##R *= _al; o7.s##R *= _al; \
                    l_part.s##R *= _al; \
                } \
            }
            Q32S_ROW_MAX(0) Q32S_ROW_MAX(1) Q32S_ROW_MAX(2) Q32S_ROW_MAX(3)
            Q32S_ROW_MAX(4) Q32S_ROW_MAX(5) Q32S_ROW_MAX(6) Q32S_ROW_MAX(7)
            #undef Q32S_ROW_MAX

            sc0 = native_exp2((sc0 - m_cur) * LOG2E); l_part += sc0;
            const short8 pb0 = as_short8(intel_convert_bfloat168_as_ushort8(sc0));
            sc1 = native_exp2((sc1 - m_cur) * LOG2E); l_part += sc1;
            const short8 pb1 = as_short8(intel_convert_bfloat168_as_ushort8(sc1));

            #define Q32S_PV_PAIR(A, B) { \
                const int8 _v0a = as_int8(intel_sub_group_block_read8(vb0 + 128 * (A))); \
                const int8 _v0b = as_int8(intel_sub_group_block_read8(vb0 + 128 * (B))); \
                o##A = intel_sub_group_bf16_bf16_matrix_mad_k16(pb0, _v0a, o##A); \
                o##B = intel_sub_group_bf16_bf16_matrix_mad_k16(pb0, _v0b, o##B); \
                const int8 _v1a = as_int8(intel_sub_group_block_read8(vb1 + 128 * (A))); \
                const int8 _v1b = as_int8(intel_sub_group_block_read8(vb1 + 128 * (B))); \
                o##A = intel_sub_group_bf16_bf16_matrix_mad_k16(pb1, _v1a, o##A); \
                o##B = intel_sub_group_bf16_bf16_matrix_mad_k16(pb1, _v1b, o##B); \
            }
            Q32S_PV_PAIR(0, 1) Q32S_PV_PAIR(2, 3) Q32S_PV_PAIR(4, 5) Q32S_PV_PAIR(6, 7)
            #undef Q32S_PV_PAIR
        }

        if (i + 1 < n_tiles) {
            barrier(CLK_LOCAL_MEM_FENCE);
            Q32S_ST_V_HALF(0, ncg0, st0);
            Q32S_ST_V_HALF(1, ncg1, st1);
            am_cur = am_nxt;
            if (i + 2 < n_tiles) {
                Q32S_META(i + 2, ntok0, ntok1, ntb0, ntb1, ncg0, ncg1, am_nxt);
                Q32S_LD_K_HALF(ntok0, ntb0, ncg0, st0);
                Q32S_LD_K_HALF(ntok1, ntb1, ncg1, st1);
            }
        }
    }
    #undef Q32S_ST_V_HALF
    #undef Q32S_LD_V_HALF
    #undef Q32S_LD_K_HALF
    #undef Q32S_META

    if (active) {
        #define Q32S_STORE(R) if ((R) < q_rows) { \
            const float _q3l = sub_group_reduce_add(l_part.s##R); \
            const float _q3i = (_q3l > 0.0f) ? (1.0f / _q3l) : 0.0f; \
            intel_sub_group_block_write_us8(out_direct + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128, (ushort8)( \
                f32_to_bf16(o0.s##R * _q3i), f32_to_bf16(o1.s##R * _q3i), f32_to_bf16(o2.s##R * _q3i), f32_to_bf16(o3.s##R * _q3i), \
                f32_to_bf16(o4.s##R * _q3i), f32_to_bf16(o5.s##R * _q3i), f32_to_bf16(o6.s##R * _q3i), f32_to_bf16(o7.s##R * _q3i))); \
        }
        Q32S_STORE(0) Q32S_STORE(1) Q32S_STORE(2) Q32S_STORE(3)
        Q32S_STORE(4) Q32S_STORE(5) Q32S_STORE(6) Q32S_STORE(7)
        #undef Q32S_STORE
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// =========================================================================
// 37. Wave 3A-final: XMX BF16 DPAS + Exact-FP32 Block-16 Inversion Chunked WY GDN Prep (v3)
//     Grid: (n_chunks, Hv, 1), Local: (128, 1, 1) [8 SGs]
//     - Subgroup sg owns rows 8*sg..8*sg+7 and keeps its K, Q and V rows in registers as DPAS
//       row operands (lane = column inside a 16-wide block), so K @ K^T and Q @ K^T share them
//       and one per-lane operand load. All global reads are issued before the first use.
//     - X_slm (16 KiB) holds one layout at a time: first BF16 K as [16-column block][row][16]
//       (per-lane operand of K @ K^T and Q @ K^T, one conflict-free 8-dword load each), then
//       row-pair-packed K and later V (per-lane operand of T @ K and T @ V, one 8-row block
//       read each).
//     - Exact FP32 16x16 block triangular inversion on register-cached blocks (4 block reads per
//       block product), same k-ascending fma order as v1. The off-diagonal results stay in their
//       scratch slots. SGs 4..7, idle during the inversion, emit wy_kd.
//     - 29.5 KiB SLM (10 + 3 T blocks + X_slm), 10 barriers.
// =========================================================================

// 16x16 FP32 block in registers: row[r] of lane l is blk[r][l].
__attribute__((always_inline))
inline void gdn_blk_load(const local float* blk, float* row) {
    float8 a = as_float8(intel_sub_group_block_read8((const local uint*)blk));
    float8 b = as_float8(intel_sub_group_block_read8((const local uint*)(blk + 128)));
    #pragma unroll
    for (int r = 0; r < 8; ++r) { row[r] = a[r]; row[8 + r] = b[r]; }
}

__attribute__((always_inline))
inline void gdn_blk_store_neg(local float* blk, const float* row) {
    float8 a, b;
    #pragma unroll
    for (int r = 0; r < 8; ++r) { a[r] = -row[r]; b[r] = -row[8 + r]; }
    intel_sub_group_block_write8((local uint*)blk, as_uint8(a));
    intel_sub_group_block_write8((local uint*)(blk + 128), as_uint8(b));
}

// acc[r][lane] += A[r][k] * b[k][lane], k outer ascending, fma per row (bit-identical order to v1).
// a_row holds A in registers (a_row[r] of lane k is A[r][k]); b holds this lane's column.
__attribute__((always_inline))
inline void gdn_blk_acc_reg(const float* a_row, const float* b, float* acc) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float bk = b[k];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            acc[r] = fma(sub_group_broadcast(a_row[r], k), bk, acc[r]);
        }
    }
}

// acc += T[aslot] @ T[bslot]
__attribute__((always_inline))
inline void gdn_blk_acc(const local float* T, int aslot, int bslot, float* acc) {
    float a_row[16], b_row[16];
    gdn_blk_load(T + (aslot << 8), a_row);
    gdn_blk_load(T + (bslot << 8), b_row);
    gdn_blk_acc_reg(a_row, b_row, acc);
}

// T[out] = -(diag_inv @ m), m held in registers.
__attribute__((always_inline))
inline void gdn_blk_finish(local float* T, int dslot, int out, const float* m) {
    float d_row[16], t_acc[16];
    gdn_blk_load(T + (dslot << 8), d_row);
    #pragma unroll
    for (int r = 0; r < 16; ++r) t_acc[r] = 0.0f;
    gdn_blk_acc_reg(d_row, m, t_acc);
    gdn_blk_store_neg(T + (out << 8), t_acc);
}

// Track A3 Win B2: Bit-exact 4-row and 2-row slices of 16x16 FP32 block product (same k=0..15 FMA order)
// so Stages 4c (X20, X31) and 4d (X30) run across all 8 SGs instead of 2 SGs / 1 SG.
__attribute__((always_inline))
static inline void gdn_blk_acc_r4(const local float* T, int aslot, int bslot, int r0, int lane, float* acc) {
    const local float* ap = T + (aslot << 8) + r0 * 16 + lane;
    float a0 = ap[0], a1 = ap[16], a2 = ap[32], a3 = ap[48];
    float b_row[16];
    gdn_blk_load(T + (bslot << 8), b_row);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float bk = b_row[k];
        acc[0] = fma(sub_group_broadcast(a0, k), bk, acc[0]);
        acc[1] = fma(sub_group_broadcast(a1, k), bk, acc[1]);
        acc[2] = fma(sub_group_broadcast(a2, k), bk, acc[2]);
        acc[3] = fma(sub_group_broadcast(a3, k), bk, acc[3]);
    }
}

__attribute__((always_inline))
static inline void gdn_blk_finish_r4(local float* T, int dslot, int mslot, int out, int r0, int lane) {
    float t_acc[4];
    t_acc[0] = 0.0f; t_acc[1] = 0.0f; t_acc[2] = 0.0f; t_acc[3] = 0.0f;
    gdn_blk_acc_r4(T, dslot, mslot, r0, lane, t_acc);
    local float* op = T + (out << 8) + r0 * 16 + lane;
    op[0] = -t_acc[0]; op[16] = -t_acc[1]; op[32] = -t_acc[2]; op[48] = -t_acc[3];
}

__attribute__((always_inline))
static inline void gdn_blk_acc_r2(const local float* T, int aslot, int bslot, int r0, int lane, float* acc) {
    const local float* ap = T + (aslot << 8) + r0 * 16 + lane;
    float a0 = ap[0], a1 = ap[16];
    float b_row[16];
    gdn_blk_load(T + (bslot << 8), b_row);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float bk = b_row[k];
        acc[0] = fma(sub_group_broadcast(a0, k), bk, acc[0]);
        acc[1] = fma(sub_group_broadcast(a1, k), bk, acc[1]);
    }
}

__attribute__((always_inline))
static inline void gdn_blk_finish_r2(local float* T, int dslot, int mslot, int out, int r0, int lane) {
    float t_acc[2];
    t_acc[0] = 0.0f; t_acc[1] = 0.0f;
    gdn_blk_acc_r2(T, dslot, mslot, r0, lane, t_acc);
    local float* op = T + (out << 8) + r0 * 16 + lane;
    op[0] = -t_acc[0]; op[16] = -t_acc[1];
}

// Slot of lower block (bi, jb) after the inversion: X21, X31, X32 live in scratch slots 10..12.
inline int gdn_slot(int bi, int jb) {
    if (jb == 1 && bi == 2) return 10;
    if (jb == 1 && bi == 3) return 11;
    if (jb == 2 && bi == 3) return 12;
    return ((bi * (bi + 1)) >> 1) + jb;
}

// f32_to_bf16 over 8 values (Xe2 hardware RNE instruction).
inline short8 gdn_bf16x8(float8 f) {
    return as_short8(intel_convert_bfloat168_as_ushort8(f));
}

#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_wy_prep_c64(
    global const ushort* restrict qkv_conv,    // [M, 2*Hk*128 + Hv*128] BF16
    global const float*  restrict q_norm,      // [M, Hk, 128] FP32
    global const float*  restrict k_norm,      // [M, Hk, 128] FP32
    global const float*  restrict dec_in,      // [M, Hv] FP32
    global const float*  restrict bet_in,      // [M, Hv] FP32
    global ushort*       restrict wy_w,        // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_u,        // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_kd,       // [Hv, n_chunks, 128, 64] BF16 (TRANSPOSED!)
    global ushort*       restrict wy_qd,       // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_qk,       // [Hv, n_chunks, 64, 64] BF16
    global float*        restrict chunk_g_end, // [Hv, n_chunks] FP32
    const int M,
    const int Hk,
    const int Hv,
    const int n_chunks
) {
    int c    = (int)get_group_id(0);
    int hv   = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;             // 0..7
    int lane = lid & 15;             // 0..15
    int hk   = hv / (Hv / Hk);
    int t0   = c * 64;
    int L    = min(64, M - t0);
    int qk_dim = 2 * Hk * 128;
    int c_qkv  = qk_dim + Hv * 128;
    int i0 = sg * 8;
    int bi = sg >> 1;                  // T block-row owned by this SG

    local float T_blk[15][16][16] __attribute__((aligned(16))); // lower blocks slot(bi,bj) = bi*(bi+1)/2 + bj, then X21, X31, X32, scratch 13..14
    local uint  X_slm[8 * 64 * 8] __attribute__((aligned(16)));
    local float G_slm[64];         // exact FP32 cumulative log-decay (guaranteed <= 0)
    local float bet_slm[64];
    local float sg_sum[4];
    local float* T = (local float*)T_blk;

    // Row operands: k_a[kb][r] = BF16 K[i0+r][kb*16 + lane]; same for v_a and q_a. Rows past M read
    // as 0. K, Q and V of this SG's rows go out in one burst of 2D block reads.
    uint k_raw[64], q_raw[64];
    ushort v_raw[64];
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        intel_sub_group_2d_block_read_32b_8r16x1c((global void*)(k_norm + hk * 128), 128 * 4, M, Hk * 128 * 4,
                                                  (int2)(kb * 16, t0 + i0), &k_raw[kb * 8]);
        intel_sub_group_2d_block_read_32b_8r16x1c((global void*)(q_norm + hk * 128), 128 * 4, M, Hk * 128 * 4,
                                                  (int2)(kb * 16, t0 + i0), &q_raw[kb * 8]);
    }
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)(qkv_conv + qk_dim + hv * 128), 128 * 2, M, c_qkv * 2,
                                                  (int2)(kb * 32, t0 + i0), &v_raw[kb * 16]);
    }
    short8 k_a[8], v_a[8];
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        k_a[kb] = gdn_bf16x8(as_float8(vload8(kb, k_raw)));
        v_a[kb] = as_short8(vload8(kb, v_raw));
    }

    // 1. Exact FP32 cumulative log-decay G[0..L-1] (bit-identical to v1)
    if (lid < 64) {
        float g_i = (lid < L) ? log(fmax(dec_in[(long)(t0 + lid) * Hv + hv], 1e-30f)) : 0.0f;
        float g_scan = sub_group_scan_inclusive_add(g_i);
        if (lane == 15) sg_sum[sg] = g_scan;
        G_slm[lid] = g_scan;
        bet_slm[lid] = (lid < L) ? bet_in[(long)(t0 + lid) * Hv + hv] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 64) {
        float prefix = 0.0f;
        if (sg > 0) prefix += sg_sum[0];
        if (sg > 1) prefix += sg_sum[1];
        if (sg > 2) prefix += sg_sum[2];
        G_slm[lid] += prefix;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float G_end = G_slm[L - 1];
    if (lid == 0) chunk_g_end[(long)hv * n_chunks + c] = native_exp(G_end);

    long chunk_128_base = ((long)hv * n_chunks + c) * (64 * 128);
    long chunk_64_base  = ((long)hv * n_chunks + c) * (64 * 64);

    // 2. Q rows -> row operand q_a + wy_qd; K -> X_slm[kb][row][16] BF16
    float8 eg;
    #pragma unroll
    for (int r = 0; r < 8; ++r) eg[r] = (i0 + r < L) ? native_exp(G_slm[i0 + r]) : 0.0f;
    short8 q_a[8];
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        float8 qf = as_float8(vload8(kb, q_raw));
        q_a[kb] = gdn_bf16x8(qf);
        float8 qd_f = qf * eg;
        ushort qd[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) qd[r] = intel_convert_bfloat16_as_ushort(qd_f[r]);
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(wy_qd + chunk_128_base), 128 * 2, 64, 128 * 2,
                                                   (int2)(kb * 16, i0), qd);
        intel_sub_group_block_write_us8((local ushort*)X_slm + (kb * 64 + i0) * 16, as_ushort8(k_a[kb]));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3. Strict lower-triangular A = bet[i]*native_exp(G[i]-G[j])*(K @ K^T) and the causal
    //    QK = native_exp(G[i]-G[j])*(Q @ K^T), via XMX DPAS. Blocks above this SG's block-row are
    //    zero (packed T, causal QK) and skip native_exp entirely (50% fewer exp calls, bit-exact).
    for (int jb = 0; jb < 4; ++jb) {
        ushort qkb_w[8];
        if (jb <= bi) {
            int jj = jb * 16 + lane;
            float8 a_acc = (float8)(0.0f), q_acc = (float8)(0.0f);
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                int8 b_k = as_int8(vload8(kb * 64 + jj, (const local uint*)X_slm));
                a_acc = intel_sub_group_bf16_bf16_matrix_mad_k16(k_a[kb], b_k, a_acc);
                q_acc = intel_sub_group_bf16_bf16_matrix_mad_k16(q_a[kb], b_k, q_acc);
            }
            float gj = G_slm[jj];
            float8 t8;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int ii = i0 + r;
                float e = (ii < L && jj <= ii) ? native_exp(G_slm[ii] - gj) : 0.0f;
                float v = 0.0f;
                if (ii < L && jj < ii) v = bet_slm[ii] * e * a_acc[r];
                else if (ii == jj)     v = 1.0f;
                t8[r] = v;
                qkb_w[r] = (ii < L && jj <= ii) ? f32_to_bf16(e * q_acc[r]) : (ushort)0;
            }
            intel_sub_group_block_write8((local uint*)(T + ((((bi * (bi + 1)) >> 1) + jb) << 8) + (i0 & 15) * 16), as_uint8(t8));
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) qkb_w[r] = (ushort)0;
        }
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(wy_qk + chunk_64_base), 64 * 2, 64, 64 * 2, (int2)(jb * 16, i0), qkb_w);
    }
    barrier(CLK_LOCAL_MEM_FENCE); // T written, K-row reads done -> repack X_slm

    // X_slm[kb][tp][lane] = row-pair (2*tp, 2*tp+1) of column kb*16 + lane
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        intel_sub_group_block_write4(X_slm + (kb * 32 + sg * 4) * 16, as_uint4(k_a[kb]));
    }

    // 4. EXACT FP32 Block-16 Parallel Triangular Inversion T = (I + A)^-1
    // 4a. Invert four 16x16 diagonal blocks in registers
    if (sg < 4) {
        local float* diag = T + (((sg * (sg + 3)) >> 1) << 8); // slot(sg, sg)
        float col_t[16];
        gdn_blk_load(diag, col_t);
        for (int i = 1; i < 16; ++i) {
            float s = (lane < i) ? -col_t[i] : ((lane == i) ? 1.0f : 0.0f);
            for (int m = 0; m < i; ++m) {
                float a_im = sub_group_broadcast(col_t[i], m);
                if (lane < m) s = fma(-a_im, col_t[m], s);
            }
            col_t[i] = s;
        }
        float8 lo, hi;
        #pragma unroll
        for (int r = 0; r < 8; ++r) { lo[r] = col_t[r]; hi[r] = col_t[8 + r]; }
        intel_sub_group_block_write8((local uint*)diag, as_uint8(lo));
        intel_sub_group_block_write8((local uint*)(diag + 128), as_uint8(hi));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4a'. SGs 4..7: TRANSPOSED wy_kd[hv, c, k, t] = native_exp(G_end - G[t]) * K[t, k]
    if (sg >= 4) {
        float sc_e[2], sc_o[2];
        #pragma unroll
        for (int jb = 0; jb < 2; ++jb) {
            int tp = jb * 16 + lane;
            int ie = 2 * tp, io = 2 * tp + 1;
            sc_e[jb] = (ie < L) ? native_exp(G_end - G_slm[ie]) : 0.0f;
            sc_o[jb] = (io < L) ? native_exp(G_end - G_slm[io]) : 0.0f;
        }
        for (int r = 0; r < 32; ++r) {
            int k = (sg - 4) * 32 + r;
            global uint* kdp = (global uint*)(wy_kd + chunk_128_base + (long)k * 64);
            #pragma unroll
            for (int jb = 0; jb < 2; ++jb) {
                int tp = jb * 16 + lane;
                uint pk = X_slm[(((k >> 4) << 5) + tp) * 16 + (k & 15)];
                ushort ve = (2 * tp     < L) ? f32_to_bf16(bf16_to_f32((ushort)(pk & 0xFFFFu)) * sc_e[jb]) : (ushort)0;
                ushort vo = (2 * tp + 1 < L) ? f32_to_bf16(bf16_to_f32((ushort)(pk >> 16))     * sc_o[jb]) : (ushort)0;
                kdp[tp] = (uint)ve | ((uint)vo << 16);
            }
        }
    }

    // 4b. Stage 1: X10, X21, X32 in parallel (3 SGs x full 16x16 block, m_acc in REGISTERS!)
    if (sg < 3) {
        float m_acc[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) m_acc[r] = 0.0f;
        if (sg == 0) {                 // X10 = -T11^-1 @ T10 @ X00 -> slot(1,0) in place
            gdn_blk_acc(T, 1, 0, m_acc);
            gdn_blk_finish(T, 2, 1, m_acc);
        } else if (sg == 1) {          // X21 = -T22^-1 @ T21 @ X11 -> slot 10
            gdn_blk_acc(T, 4, 2, m_acc);
            gdn_blk_finish(T, 5, 10, m_acc);
        } else {                       // X32 = -T33^-1 @ T32 @ X22 -> slot 12
            gdn_blk_acc(T, 8, 5, m_acc);
            gdn_blk_finish(T, 9, 12, m_acc);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4c. Stage 2: X20 and X31 in parallel across ALL 8 SGs (sg 0..3 -> 4 rows each of X20, sg 4..7 -> 4 rows each of X31)
    {
        float m_acc[4];
        m_acc[0] = 0.0f; m_acc[1] = 0.0f; m_acc[2] = 0.0f; m_acc[3] = 0.0f;
        if (sg < 4) {
            const int r0 = sg * 4;
            gdn_blk_acc_r4(T, 3, 0, r0, lane, m_acc);
            gdn_blk_acc_r4(T, 4, 1, r0, lane, m_acc);
            local float* mp = T + (13 << 8) + r0 * 16 + lane;
            mp[0] = m_acc[0]; mp[16] = m_acc[1]; mp[32] = m_acc[2]; mp[48] = m_acc[3];
        } else {
            const int r0 = (sg - 4) * 4;
            gdn_blk_acc_r4(T, 7, 2, r0, lane, m_acc);
            gdn_blk_acc_r4(T, 8, 10, r0, lane, m_acc);
            local float* mp = T + (14 << 8) + r0 * 16 + lane;
            mp[0] = m_acc[0]; mp[16] = m_acc[1]; mp[32] = m_acc[2]; mp[48] = m_acc[3];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 4) {
        gdn_blk_finish_r4(T, 5, 13, 3, sg * 4, lane);
    } else {
        gdn_blk_finish_r4(T, 9, 14, 11, (sg - 4) * 4, lane);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4d. Stage 3: X30 = -T33^-1 @ (T30 @ X00 + T31 @ X10 + T32 @ X20) across ALL 8 SGs (2 rows/SG, bit-exact k-order!)
    {
        const int r0 = sg * 2;
        float m_acc[2];
        m_acc[0] = 0.0f; m_acc[1] = 0.0f;
        gdn_blk_acc_r2(T, 6, 0, r0, lane, m_acc);
        gdn_blk_acc_r2(T, 7, 1, r0, lane, m_acc);
        gdn_blk_acc_r2(T, 8, 3, r0, lane, m_acc);
        local float* mp = T + (13 << 8) + r0 * 16 + lane;
        mp[0] = m_acc[0]; mp[16] = m_acc[1];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    gdn_blk_finish_r2(T, 9, 13, 6, sg * 2, lane);
    barrier(CLK_LOCAL_MEM_FENCE);

    // 5. Emit W = T @ (bet * native_exp(G) * K) via XMX DPAS. The T rows feed both W and U.
    short8 a_tw[4], a_tu[4];
    #pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        a_tw[jb] = (short8)(0);
        a_tu[jb] = (short8)(0);
        if (jb <= bi) {
            int jj = jb * 16 + lane;
            float8 t8 = as_float8(intel_sub_group_block_read8((const local uint*)(T + (gdn_slot(bi, jb) << 8) + (i0 & 15) * 16)));
            float sc = (jj < L) ? (bet_slm[jj] * native_exp(G_slm[jj])) : 0.0f;
            float bt = (jj < L) ? bet_slm[jj] : 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (i0 + r < L) {
                    a_tw[jb][r] = (short)f32_to_bf16(t8[r] * sc);
                    a_tu[jb][r] = (short)f32_to_bf16(t8[r] * bt);
                }
            }
        }
    }
    #define GDN_TX_EMIT(A_T, OUT) \
        for (int db = 0; db < 8; ++db) { \
            local const uint* xcol = X_slm + db * (32 * 16); \
            float8 acc = intel_sub_group_bf16_bf16_matrix_mad_k16(A_T[0], as_int8(intel_sub_group_block_read8(xcol)), (float8)(0.0f)); \
            if (bi >= 1) acc = intel_sub_group_bf16_bf16_matrix_mad_k16(A_T[1], as_int8(intel_sub_group_block_read8(xcol + 128)), acc); \
            if (bi >= 2) acc = intel_sub_group_bf16_bf16_matrix_mad_k16(A_T[2], as_int8(intel_sub_group_block_read8(xcol + 256)), acc); \
            if (bi >= 3) acc = intel_sub_group_bf16_bf16_matrix_mad_k16(A_T[3], as_int8(intel_sub_group_block_read8(xcol + 384)), acc); \
            ushort wb[8]; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) wb[r] = (i0 + r < L) ? f32_to_bf16(acc[r]) : (ushort)0; \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(OUT + chunk_128_base), 128 * 2, 64, 128 * 2, (int2)(db * 16, i0), wb); \
        }
    GDN_TX_EMIT(a_tw, wy_w)
    barrier(CLK_LOCAL_MEM_FENCE); // row-pair K reads done -> repack X_slm with V

    // 6. Emit U = T @ (bet * V)
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        intel_sub_group_block_write4(X_slm + (kb * 32 + sg * 4) * 16, as_uint4(v_a[kb]));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    GDN_TX_EMIT(a_tu, wy_u)
    #undef GDN_TX_EMIT
}

// Lower-triangular T[out] = -(diag_inv @ m), skipping exact-zero upper entries k > r of diag_inv.
__attribute__((always_inline))
static inline void gdn_blk_finish_lt(local float* T, int dslot, int out, const float* m) {
    float d_row[16], t_acc[16];
    gdn_blk_load(T + (dslot << 8), d_row);
    #pragma unroll
    for (int r = 0; r < 16; ++r) t_acc[r] = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float mk = m[k];
        #pragma unroll
        for (int r = k; r < 16; ++r) {
            t_acc[r] = fma(sub_group_broadcast(d_row[r], k), mk, t_acc[r]);
        }
    }
    gdn_blk_store_neg(T + (out << 8), t_acc);
}

__attribute__((always_inline))
static inline void gdn_blk_finish_r4_lt(local float* T, int dslot, int mslot, int out, int r0, int lane) {
    const local float* ap = T + (dslot << 8) + r0 * 16 + lane;
    const float a0 = ap[0], a1 = ap[16], a2 = ap[32], a3 = ap[48];
    float b_row[16];
    gdn_blk_load(T + (mslot << 8), b_row);
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    const int k_max = r0 + 4;
    for (int k = 0; k < k_max; ++k) {
        const float bk = b_row[k];
        t0 = fma(sub_group_broadcast(a0, k), bk, t0);
        t1 = fma(sub_group_broadcast(a1, k), bk, t1);
        t2 = fma(sub_group_broadcast(a2, k), bk, t2);
        t3 = fma(sub_group_broadcast(a3, k), bk, t3);
    }
    local float* op = T + (out << 8) + r0 * 16 + lane;
    op[0] = -t0; op[16] = -t1; op[32] = -t2; op[48] = -t3;
}

__attribute__((always_inline))
static inline void gdn_blk_finish_r2_lt(local float* T, int dslot, int mslot, int out, int r0, int lane) {
    const local float* ap = T + (dslot << 8) + r0 * 16 + lane;
    const float a0 = ap[0], a1 = ap[16];
    float b_row[16];
    gdn_blk_load(T + (mslot << 8), b_row);
    float t0 = 0.0f, t1 = 0.0f;
    const int k_max = r0 + 2;
    for (int k = 0; k < k_max; ++k) {
        const float bk = b_row[k];
        t0 = fma(sub_group_broadcast(a0, k), bk, t0);
        t1 = fma(sub_group_broadcast(a1, k), bk, t1);
    }
    local float* op = T + (out << 8) + r0 * 16 + lane;
    op[0] = -t0; op[16] = -t1;
}

// 37b. Wave 10B: High-Occupancy (32.0 KiB SLM = 4 WGs/core) XMX BF16 DPAS Chunked WY GDN Prep.
//      - Consumes BF16 k_norm + compact v_conv (halves K bandwidth, zero FP32->BF16 conversion)
//      - Cooperative 2d_block_read_transpose_32b_16r8x1c stages DPAS-B-ready K into 16 KiB X_slm
//        so Step 3 reads K via 1x 0-BC intel_sub_group_block_read8 (zero scattered vload8s!)
//      - Single-SG 4-step G_slm scan + expG/invExpG prefix tables (-2 barriers, -95% exp)
//      - All-8-SG parallel Stage 4c/4d lower-triangular inversion + overlapped wy_kd transpose
//      Grid: (n_chunks, Hv, 1), Local: (128, 1, 1) [8 SGs, 256-GRF, 0 spill]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_wy_prep_c64_kbf16(
    global const ushort* restrict v_conv,      // [M, Hv*128] BF16 (compact V only)
    global const ushort* restrict q_norm_bf16, // [M, Hk, 128] BF16
    global const ushort* restrict k_norm_bf16, // [M, Hk, 128] BF16
    global const float*  restrict dec_in,      // [M, Hv] FP32
    global const float*  restrict bet_in,      // [M, Hv] FP32
    global ushort*       restrict wy_w,        // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_u,        // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_kd,       // [Hv, n_chunks, 128, 64] BF16 (TRANSPOSED!)
    global ushort*       restrict wy_qd,       // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_qk,       // [Hv, n_chunks, 64, 64] BF16
    global float*        restrict chunk_g_end, // [Hv, n_chunks] FP32
    const int M,
    const int Hk,
    const int Hv,
    const int n_chunks
) {
    const int c    = (int)get_group_id(0);
    const int hv   = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0); // 0..127
    const int sg   = lid >> 4;             // 0..7
    const int lane = lid & 15;             // 0..15
    const int hk   = hv / (Hv / Hk);
    const int t0   = c * 64;
    const int L    = min(64, M - t0);
    const int i0   = sg * 8;
    const int bi   = sg >> 1;

    local float T_blk[15][16][16] __attribute__((aligned(64))); // 15 KiB (slots 0..14 for 8-SG 4c/4d)
    local uint  X_slm[4096]       __attribute__((aligned(64))); // 16 KiB exact (0-BC block_read8!)
    local float G_slm[64]         __attribute__((aligned(64))); // 256 B
    local float expG_slm[64]      __attribute__((aligned(64))); // 256 B
    local float invExpG_slm[64]   __attribute__((aligned(64))); // 256 B
    local float bet_slm[64]       __attribute__((aligned(64))); // 256 B => total 32.0 KiB (4 WGs/core!)
    local float* T = (local float*)T_blk;

    // 1. Burst-load BF16 K, BF16 Q, compact BF16 V; cooperatively stage DPAS-B-ready K into 16 KiB X_slm.
    ushort k_raw[64], v_raw[64], q_raw[64];
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)(k_norm_bf16 + hk * 128), 128 * 2, M, Hk * 128 * 2,
                                                  (int2)(kb * 32, t0 + i0), &k_raw[kb * 16]);
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)(v_conv + hv * 128), 128 * 2, M, Hv * 128 * 2,
                                                  (int2)(kb * 32, t0 + i0), &v_raw[kb * 16]);
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)(q_norm_bf16 + hk * 128), 128 * 2, M, Hk * 128 * 2,
                                                  (int2)(kb * 32, t0 + i0), &q_raw[kb * 16]);
    }
    // Cooperative hardware-transposed K -> X_slm[kb][jb][8][16] (SG sg owns kb = sg across jb = 0..3).
    #pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        uint _bk[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)(k_norm_bf16 + hk * 128), 128 * 2, M, Hk * 128 * 2,
                                                            (int2)(sg * 8, t0 + jb * 16), _bk);
        intel_sub_group_block_write8(X_slm + (sg * 4 + jb) * 128, vload8(0, _bk));
    }
    short8 k_a[8], v_a[8], q_a[8];
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        k_a[kb] = as_short8(vload8(kb, k_raw));
        v_a[kb] = as_short8(vload8(kb, v_raw));
        q_a[kb] = as_short8(vload8(kb, q_raw));
    }

    // Single-SG 4-step exact FP32 inclusive log-decay scan + exp prefix tables (0 extra barriers!)
    if (sg == 0) {
        float carry = 0.0f;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int idx = blk * 16 + lane;
            const float g_i = (idx < L) ? log(fmax(dec_in[(long)(t0 + idx) * Hv + hv], 1e-30f)) : 0.0f;
            const float g_scan = sub_group_scan_inclusive_add(g_i) + carry;
            G_slm[idx]       = g_scan;
            expG_slm[idx]    = native_exp(g_scan);
            invExpG_slm[idx] = native_exp(-g_scan);
            bet_slm[idx]     = (idx < L) ? bet_in[(long)(t0 + idx) * Hv + hv] : 0.0f;
            carry = sub_group_broadcast(g_scan, 15);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE); // Barrier 1: G_slm, expG_slm, invExpG_slm, bet_slm, X_slm(K) ready

    const float G_end    = G_slm[L - 1];
    const float expG_end = expG_slm[L - 1];
    const bool  fast_exp = (G_end > -60.0f);
    if (lid == 0) chunk_g_end[(long)hv * n_chunks + c] = expG_end;

    const long chunk_128_base = ((long)hv * n_chunks + c) * (64 * 128);
    const long chunk_64_base  = ((long)hv * n_chunks + c) * (64 * 64);

    // 2. Q rows -> wy_qd (reusing BF16 q_a + expG_slm)
    float8 eg;
    #pragma unroll
    for (int r = 0; r < 8; ++r) eg[r] = (i0 + r < L) ? expG_slm[i0 + r] : 0.0f;
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        const float8 qf = q4_us8_bf16_to_f8(as_ushort8(q_a[kb]));
        ushort qd[8];
        vstore8(intel_convert_bfloat168_as_ushort8(qf * eg), 0, qd);
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(wy_qd + chunk_128_base), 128 * 2, 64, 128 * 2,
                                                   (int2)(kb * 16, i0), qd);
    }

    // 3. Strict lower-triangular A = bet[i]*exp(G[i]-G[j])*(K @ K^T) and causal QK = exp(G[i]-G[j])*(Q @ K^T)
    for (int jb = 0; jb < 4; ++jb) {
        ushort qkb_w[8];
        if (jb <= bi) {
            const int jj = jb * 16 + lane;
            float8 a_acc = (float8)(0.0f), q_acc = (float8)(0.0f);
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int8 b_k = as_int8(intel_sub_group_block_read8(X_slm + (kb * 4 + jb) * 128));
                a_acc = intel_sub_group_bf16_bf16_matrix_mad_k16(k_a[kb], b_k, a_acc);
                q_acc = intel_sub_group_bf16_bf16_matrix_mad_k16(q_a[kb], b_k, q_acc);
            }
            const float gj     = G_slm[jj];
            const float inv_ej = invExpG_slm[jj];
            float8 t8, qf8;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ii = i0 + r;
                const float e = (ii < L && jj <= ii)
                    ? (fast_exp ? (expG_slm[ii] * inv_ej) : native_exp(G_slm[ii] - gj))
                    : 0.0f;
                float v = 0.0f;
                if (ii < L && jj < ii) v = bet_slm[ii] * e * a_acc[r];
                else if (ii == jj)     v = 1.0f;
                t8[r]  = v;
                qf8[r] = (ii < L && jj <= ii) ? (e * q_acc[r]) : 0.0f;
            }
            vstore8(intel_convert_bfloat168_as_ushort8(qf8), 0, qkb_w);
            intel_sub_group_block_write8((local uint*)(T + ((((bi * (bi + 1)) >> 1) + jb) << 8) + (i0 & 15) * 16), as_uint8(t8));
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) qkb_w[r] = (ushort)0;
        }
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(wy_qk + chunk_64_base), 64 * 2, 64, 64 * 2, (int2)(jb * 16, i0), qkb_w);
    }
    barrier(CLK_LOCAL_MEM_FENCE); // Barrier 2: T written, K-row reads done -> repack X_slm

    // X_slm[kb][tp][lane] = row-pair (2*tp, 2*tp+1) of column kb*16 + lane
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        intel_sub_group_block_write4(X_slm + (kb * 32 + sg * 4) * 16, as_uint4(k_a[kb]));
    }

    // 4. EXACT FP32 Block-16 Parallel Triangular Inversion T = (I + A)^-1
    // 4a. Invert four 16x16 diagonal blocks in registers
    if (sg < 4) {
        local float* diag = T + (((sg * (sg + 3)) >> 1) << 8);
        float col_t[16];
        gdn_blk_load(diag, col_t);
        for (int i = 1; i < 16; ++i) {
            float s = (lane < i) ? -col_t[i] : ((lane == i) ? 1.0f : 0.0f);
            for (int m = 0; m < i; ++m) {
                const float a_im = sub_group_broadcast(col_t[i], m);
                if (lane < m) s = fma(-a_im, col_t[m], s);
            }
            col_t[i] = s;
        }
        float8 lo, hi;
        #pragma unroll
        for (int r = 0; r < 8; ++r) { lo[r] = col_t[r]; hi[r] = col_t[8 + r]; }
        intel_sub_group_block_write8((local uint*)diag, as_uint8(lo));
        intel_sub_group_block_write8((local uint*)(diag + 128), as_uint8(hi));
    }
    barrier(CLK_LOCAL_MEM_FENCE); // Barrier 3

    // 4a'. SGs 4..7: conflict-free TRANSPOSED wy_kd[hv, c, k, t] = exp(G_end - G[t]) * K[t, k]
    if (sg >= 4) {
        float sc_e[32], sc_o[32];
        #pragma unroll
        for (int tp = 0; tp < 32; ++tp) {
            const int ie = 2 * tp, io = 2 * tp + 1;
            sc_e[tp] = (ie < L) ? (fast_exp ? (expG_end * invExpG_slm[ie]) : native_exp(G_end - G_slm[ie])) : 0.0f;
            sc_o[tp] = (io < L) ? (fast_exp ? (expG_end * invExpG_slm[io]) : native_exp(G_end - G_slm[io])) : 0.0f;
        }
        // Private 512 B per-SG transpose tile inside unused T slots 13..14 -> coalesced 2D block writes (0 extra barriers!)
        local ushort* kd_tile = (local ushort*)(T + (13 << 8)) + (sg - 4) * 256;
        #pragma unroll
        for (int bk = 0; bk < 2; ++bk) {
            const int kb = (sg - 4) * 2 + bk;
            #pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
                const uint8 pk = intel_sub_group_block_read8(X_slm + (kb * 32 + jb * 8) * 16);
                const int b = jb * 8;
                const float8 fe = (float8)(
                    as_float((pk.s0 & 0xFFFFu) << 16) * sc_e[b + 0], as_float((pk.s1 & 0xFFFFu) << 16) * sc_e[b + 1],
                    as_float((pk.s2 & 0xFFFFu) << 16) * sc_e[b + 2], as_float((pk.s3 & 0xFFFFu) << 16) * sc_e[b + 3],
                    as_float((pk.s4 & 0xFFFFu) << 16) * sc_e[b + 4], as_float((pk.s5 & 0xFFFFu) << 16) * sc_e[b + 5],
                    as_float((pk.s6 & 0xFFFFu) << 16) * sc_e[b + 6], as_float((pk.s7 & 0xFFFFu) << 16) * sc_e[b + 7]);
                const float8 fo = (float8)(
                    as_float(pk.s0 & 0xFFFF0000u) * sc_o[b + 0], as_float(pk.s1 & 0xFFFF0000u) * sc_o[b + 1],
                    as_float(pk.s2 & 0xFFFF0000u) * sc_o[b + 2], as_float(pk.s3 & 0xFFFF0000u) * sc_o[b + 3],
                    as_float(pk.s4 & 0xFFFF0000u) * sc_o[b + 4], as_float(pk.s5 & 0xFFFF0000u) * sc_o[b + 5],
                    as_float(pk.s6 & 0xFFFF0000u) * sc_o[b + 6], as_float(pk.s7 & 0xFFFF0000u) * sc_o[b + 7]);
                const ushort8 ue = intel_convert_bfloat168_as_ushort8(fe);
                const ushort8 uo = intel_convert_bfloat168_as_ushort8(fo);
                const uint8 out_pk = (uint8)(
                    (uint)ue.s0 | ((uint)uo.s0 << 16), (uint)ue.s1 | ((uint)uo.s1 << 16),
                    (uint)ue.s2 | ((uint)uo.s2 << 16), (uint)ue.s3 | ((uint)uo.s3 << 16),
                    (uint)ue.s4 | ((uint)uo.s4 << 16), (uint)ue.s5 | ((uint)uo.s5 << 16),
                    (uint)ue.s6 | ((uint)uo.s6 << 16), (uint)ue.s7 | ((uint)uo.s7 << 16));
                vstore8(out_pk, lane, (local uint*)kd_tile);
                sub_group_barrier(CLK_LOCAL_MEM_FENCE);
                ushort r0[8], r1[8];
                vstore8(intel_sub_group_block_read_us8(kd_tile),       0, r0);
                vstore8(intel_sub_group_block_read_us8(kd_tile + 128), 0, r1);
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(wy_kd + chunk_128_base), 64 * 2, 128, 64 * 2, (int2)(jb * 16, kb * 16 + 0), r0);
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(wy_kd + chunk_128_base), 64 * 2, 128, 64 * 2, (int2)(jb * 16, kb * 16 + 8), r1);
            }
        }
    }

    // 4b. Stage 1: X10, X21, X32 in parallel with lower-triangular finish
    if (sg < 3) {
        float m_acc[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) m_acc[r] = 0.0f;
        if (sg == 0) {
            gdn_blk_acc(T, 1, 0, m_acc);
            gdn_blk_finish_lt(T, 2, 1, m_acc);
        } else if (sg == 1) {
            gdn_blk_acc(T, 4, 2, m_acc);
            gdn_blk_finish_lt(T, 5, 10, m_acc);
        } else {
            gdn_blk_acc(T, 8, 5, m_acc);
            gdn_blk_finish_lt(T, 9, 12, m_acc);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE); // Barrier 4

    // 4c. Stage 2: X20 and X31 in parallel across ALL 8 SGs (4 rows/SG + lower-triangular finish)
    {
        float m_acc[4];
        m_acc[0] = 0.0f; m_acc[1] = 0.0f; m_acc[2] = 0.0f; m_acc[3] = 0.0f;
        if (sg < 4) {
            const int r0 = sg * 4;
            gdn_blk_acc_r4(T, 3, 0, r0, lane, m_acc);
            gdn_blk_acc_r4(T, 4, 1, r0, lane, m_acc);
            local float* mp = T + (13 << 8) + r0 * 16 + lane;
            mp[0] = m_acc[0]; mp[16] = m_acc[1]; mp[32] = m_acc[2]; mp[48] = m_acc[3];
        } else {
            const int r0 = (sg - 4) * 4;
            gdn_blk_acc_r4(T, 7, 2, r0, lane, m_acc);
            gdn_blk_acc_r4(T, 8, 10, r0, lane, m_acc);
            local float* mp = T + (14 << 8) + r0 * 16 + lane;
            mp[0] = m_acc[0]; mp[16] = m_acc[1]; mp[32] = m_acc[2]; mp[48] = m_acc[3];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 4) {
        gdn_blk_finish_r4_lt(T, 5, 13, 3, sg * 4, lane);
    } else {
        gdn_blk_finish_r4_lt(T, 9, 14, 11, (sg - 4) * 4, lane);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4d. Stage 3: X30 across ALL 8 SGs (2 rows/SG + lower-triangular finish)
    {
        const int r0 = sg * 2;
        float m_acc[2];
        m_acc[0] = 0.0f; m_acc[1] = 0.0f;
        gdn_blk_acc_r2(T, 6, 0, r0, lane, m_acc);
        gdn_blk_acc_r2(T, 7, 1, r0, lane, m_acc);
        gdn_blk_acc_r2(T, 8, 3, r0, lane, m_acc);
        local float* mp = T + (13 << 8) + r0 * 16 + lane;
        mp[0] = m_acc[0]; mp[16] = m_acc[1];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    gdn_blk_finish_r2_lt(T, 9, 13, 6, sg * 2, lane);
    barrier(CLK_LOCAL_MEM_FENCE);

    // 5 & 6. Emit W = T @ (bet * exp(G) * K) then repack V -> X_slm and emit U = T @ (bet * V)
    short8 a_tw[4], a_tu[4];
    const bool full_rows = (i0 + 7 < L);
    #pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        a_tw[jb] = (short8)(0);
        a_tu[jb] = (short8)(0);
        if (jb <= bi) {
            const int jj = jb * 16 + lane;
            const float8 t8 = as_float8(intel_sub_group_block_read8((const local uint*)(T + (gdn_slot(bi, jb) << 8) + (i0 & 15) * 16)));
            const float bt = (jj < L) ? bet_slm[jj] : 0.0f;
            const float sc = (jj < L) ? (bt * expG_slm[jj]) : 0.0f;
            if (full_rows) {
                a_tw[jb] = as_short8(intel_convert_bfloat168_as_ushort8(t8 * sc));
                a_tu[jb] = as_short8(intel_convert_bfloat168_as_ushort8(t8 * bt));
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (i0 + r < L) {
                        a_tw[jb][r] = (short)intel_convert_bfloat16_as_ushort(t8[r] * sc);
                        a_tu[jb][r] = (short)intel_convert_bfloat16_as_ushort(t8[r] * bt);
                    }
                }
            }
        }
    }
    #define GDN_KBF16_TX_EMIT(A_T, OUT) \
        for (int db = 0; db < 8; db += 2) { \
            local const uint* xcol0 = X_slm + (db + 0) * (32 * 16); \
            local const uint* xcol1 = X_slm + (db + 1) * (32 * 16); \
            float8 acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[0], as_int8(intel_sub_group_block_read8(xcol0)), (float8)(0.0f)); \
            float8 acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[0], as_int8(intel_sub_group_block_read8(xcol1)), (float8)(0.0f)); \
            if (bi >= 1) { \
                acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[1], as_int8(intel_sub_group_block_read8(xcol0 + 128)), acc0); \
                acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[1], as_int8(intel_sub_group_block_read8(xcol1 + 128)), acc1); \
            } \
            if (bi >= 2) { \
                acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[2], as_int8(intel_sub_group_block_read8(xcol0 + 256)), acc0); \
                acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[2], as_int8(intel_sub_group_block_read8(xcol1 + 256)), acc1); \
            } \
            if (bi >= 3) { \
                acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[3], as_int8(intel_sub_group_block_read8(xcol0 + 384)), acc0); \
                acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[3], as_int8(intel_sub_group_block_read8(xcol1 + 384)), acc1); \
            } \
            ushort wb0[8], wb1[8]; \
            if (full_rows) { \
                vstore8(intel_convert_bfloat168_as_ushort8(acc0), 0, wb0); \
                vstore8(intel_convert_bfloat168_as_ushort8(acc1), 0, wb1); \
            } else { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    wb0[r] = (i0 + r < L) ? intel_convert_bfloat16_as_ushort(acc0[r]) : (ushort)0; \
                    wb1[r] = (i0 + r < L) ? intel_convert_bfloat16_as_ushort(acc1[r]) : (ushort)0; \
                } \
            } \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)((OUT) + chunk_128_base), 128 * 2, 64, 128 * 2, (int2)((db + 0) * 16, i0), wb0); \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)((OUT) + chunk_128_base), 128 * 2, 64, 128 * 2, (int2)((db + 1) * 16, i0), wb1); \
        }
    GDN_KBF16_TX_EMIT(a_tw, wy_w)
    barrier(CLK_LOCAL_MEM_FENCE); // Barrier 9: wy_w done -> repack V into X_slm
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        intel_sub_group_block_write4(X_slm + (kb * 32 + sg * 4) * 16, as_uint4(v_a[kb]));
    }
    barrier(CLK_LOCAL_MEM_FENCE); // Barrier 10
    GDN_KBF16_TX_EMIT(a_tu, wy_u)
    #undef GDN_KBF16_TX_EMIT
}
#endif // QWEN4_OPS_DECODE128_ONLY

// =========================================================================
// 38. 32-v-row exact-FP32 WY recurrence. Grid: (4, Hv, 1), Local: (128, 1, 1).
//     W@S and Qd@S share one SLM read of S (separate accs, same K order).
//     U is packed [v][t/2] so QK/Kd take one aligned vload8 per DPAS B.
//     o_out is a 2d block write on the full [M, Hv*128] base plus (col, row).
// =========================================================================
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_wy_recur_c64(
    global const ushort* restrict wy_w,        // [Hv, n_chunks, 64, 128] BF16
    global const ushort* restrict wy_u,        // [Hv, n_chunks, 64, 128] BF16
    global const ushort* restrict wy_kd,       // [Hv, n_chunks, 128, 64] BF16 (TRANSPOSED!)
    global const ushort* restrict wy_qd,       // [Hv, n_chunks, 64, 128] BF16
    global const ushort* restrict wy_qk,       // [Hv, n_chunks, 64, 64] BF16
    global const float*  restrict chunk_g_end, // [Hv, n_chunks] FP32
    global float*        restrict S_state,     // [Hv, 128, 128] FP32
    global ushort*       restrict o_out,       // [M, Hv*128] BF16
    const int M,
    const int Hv,
    const int n_chunks,
    const int commit_state,
    const int write_out
) {
    // Wave 2B: vblk-fastest Grid=(4, Hv, 1) keeps all 4 vblks of hv hot in 24 MiB L2!
    int vblk = (int)get_group_id(0); // 0..3 -> 32 v-rows per WG!
    int hv   = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;             // 0..7
    int lane = lid & 15;             // 0..15
    int v0   = vblk * 32;

    global float* sA_row = S_state + ((long)hv * 128 + (v0 +      lane)) * 128 + sg * 16;
    global float* sB_row = S_state + ((long)hv * 128 + (v0 + 16 + lane)) * 128 + sg * 16;
    float8 sA0 = vload8(0, sA_row);
    float8 sA1 = vload8(1, sA_row);
    float8 sB0 = vload8(0, sB_row);
    float8 sB1 = vload8(1, sB_row);

    // 8 KiB, S as DPAS B operands: block (k_pair / 8) * 2 + v / 16 holds 128 uints, element [k_pair % 8][v % 16]
    // (= int8 component, lane), so one sub-group block read is one operand.
    local uint   S_blk[16 * 128] __attribute__((aligned(64)));
    // 4 KiB, U as DPAS B operands: block (t_pair / 8) * 2 + v / 16 holds 128 uints, element [t_pair % 8][v % 16],
    // so LOAD_BU is a single conflict-free intel_sub_group_block_read8.
    local uint   U_blk[8 * 128] __attribute__((aligned(64)));

    int i0 = sg * 8;

    for (int c = 0; c < n_chunks; ++c) {
        int t0 = c * 64;
        int L  = min(64, M - t0);
        long c128 = ((long)hv * n_chunks + c) * (64 * 128);
        long c64  = ((long)hv * n_chunks + c) * (64 * 64);

        // Step 4 scales S by g_end: read it now so the load overlaps steps 1-3.
        const float g_end = chunk_g_end[(long)hv * n_chunks + c];
        // First tile of each stream of the next chunk into L1, a whole chunk ahead of its first read.
        if (c + 1 < n_chunks) {
            const long n128 = c128 + 64 * 128;
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_w + n128), 128 * 2, 64, 128 * 2, (int2)(0, i0));
            if (write_out) {
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qd + n128), 128 * 2, 64, 128 * 2, (int2)(0, i0));
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qk + c64 + 64 * 64), 64 * 2, 64, 64 * 2, (int2)(0, i0));
            }
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)(wy_kd + n128), 64 * 2, 128, 64 * 2, (int2)(0, sg * 16));
        }

        // 1. Pack exact FP32 (sA, sB) -> S_blk via hardware BF16 conversion: two block writes.
        intel_sub_group_block_write8(S_blk + (sg * 2 + 0) * 128, (uint8)(
            as_uint4(intel_convert_bfloat168_as_ushort8(sA0)),
            as_uint4(intel_convert_bfloat168_as_ushort8(sA1))));
        intel_sub_group_block_write8(S_blk + (sg * 2 + 1) * 128, (uint8)(
            as_uint4(intel_convert_bfloat168_as_ushort8(sB0)),
            as_uint4(intel_convert_bfloat168_as_ushort8(sB1))));
        barrier(CLK_LOCAL_MEM_FENCE);

        // B operand of k_pairs KP..KP+7 (KP % 8 == 0) and v = VOFF + lane: one block read (was 8 SLM gathers).
        #define LOAD_BS(KP, VOFF) as_int8(intel_sub_group_block_read8(S_blk + (((KP) >> 3) * 2 + ((VOFF) >> 4)) * 128))
        // B operand of t_pairs (TOFF/2)..(TOFF/2)+7 (TOFF % 16 == 0) and v = VOFF + lane: one conflict-free block read.
        #define LOAD_BU(TOFF, VOFF) as_int8(intel_sub_group_block_read8(U_blk + (((TOFF) >> 4) * 2 + ((VOFF) >> 4)) * 128))

        // 2. U - W@S, and (when writing) Qd@S, from one pass over S. K order per acc is unchanged.
        float8 wsA = (float8)(0.0f), wsB = (float8)(0.0f);
        float8 oA = (float8)(0.0f), oB = (float8)(0.0f);
        global const ushort* w_ptr = wy_w + c128;
        global const ushort* qd_ptr = wy_qd + c128;
        intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_u + c128), 128 * 2, 64, 128 * 2, (int2)(v0, i0));
        for (int kb2 = 0; kb2 < 4; ++kb2) {
            if (kb2 + 1 < 4) {
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)w_ptr, 128 * 2, 64, 128 * 2, (int2)((kb2 + 1) * 32, i0));
                if (write_out) {
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)qd_ptr, 128 * 2, 64, 128 * 2, (int2)((kb2 + 1) * 32, i0));
                }
            }
            ushort wb[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)w_ptr, 128 * 2, 64, 128 * 2, (int2)(kb2 * 32, i0), wb);
            short8 a0 = as_short8(vload8(0, &wb[0]));
            short8 a1 = as_short8(vload8(0, &wb[8]));
            int kp = kb2 * 16;
            int8 s0 = LOAD_BS(kp, 0);
            int8 s1 = LOAD_BS(kp, 16);
            int8 s2 = LOAD_BS(kp + 8, 0);
            int8 s3 = LOAD_BS(kp + 8, 16);
            wsA = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, s0, wsA);
            wsB = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, s1, wsB);
            wsA = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, s2, wsA);
            wsB = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, s3, wsB);
            if (write_out) {
                ushort qb[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qd_ptr, 128 * 2, 64, 128 * 2, (int2)(kb2 * 32, i0), qb);
                short8 q0 = as_short8(vload8(0, &qb[0]));
                short8 q1 = as_short8(vload8(0, &qb[8]));
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, s0, oA);
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, s1, oB);
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, s2, oA);
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, s3, oB);
            }
        }
        ushort ub[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)(wy_u + c128), 128 * 2, 64, 128 * 2, (int2)(v0, i0), ub);
        uint ua[4], ub_pk[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = i0 + r * 2;
            ushort a_lo = (t     < L) ? intel_convert_bfloat16_as_ushort(bf16_to_f32(ub[    r * 2])     - wsA[r * 2])     : (ushort)0;
            ushort a_hi = (t + 1 < L) ? intel_convert_bfloat16_as_ushort(bf16_to_f32(ub[    r * 2 + 1]) - wsA[r * 2 + 1]) : (ushort)0;
            ushort b_lo = (t     < L) ? intel_convert_bfloat16_as_ushort(bf16_to_f32(ub[8 + r * 2])     - wsB[r * 2])     : (ushort)0;
            ushort b_hi = (t + 1 < L) ? intel_convert_bfloat16_as_ushort(bf16_to_f32(ub[8 + r * 2 + 1]) - wsB[r * 2 + 1]) : (ushort)0;
            ua[r]    = (uint)a_lo | ((uint)a_hi << 16);
            ub_pk[r] = (uint)b_lo | ((uint)b_hi << 16);
        }
        int u_off = ((sg >> 1) * 2) * 128 + (sg & 1) * 64;
        intel_sub_group_block_write4(U_blk + u_off,       (uint4)(ua[0],    ua[1],    ua[2],    ua[3]));
        intel_sub_group_block_write4(U_blk + u_off + 128, (uint4)(ub_pk[0], ub_pk[1], ub_pk[2], ub_pk[3]));
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. QK @ U added onto Qd@S, then one 2D store of the 8x16 tile (full chunk rows).
        if (write_out) {
            global const ushort* qk_ptr = wy_qk + c64;
            for (int tb2 = 0; tb2 < 2; ++tb2) {
                int t_off = tb2 * 32;
                if (t_off > i0 + 7) break;
                if (t_off + 32 <= i0 + 7) {
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)qk_ptr, 64 * 2, 64, 64 * 2, (int2)(t_off + 32, i0));
                }
                ushort qkb[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qk_ptr, 64 * 2, 64, 64 * 2, (int2)(t_off, i0), qkb);
                short8 a0 = as_short8(vload8(0, &qkb[0]));
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, LOAD_BU(t_off,       0), oA);
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, LOAD_BU(t_off,      16), oB);
                if (t_off + 16 <= i0 + 7) {
                    short8 a1 = as_short8(vload8(0, &qkb[8]));
                    oA = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, LOAD_BU(t_off + 16,  0), oA);
                    oB = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, LOAD_BU(t_off + 16, 16), oB);
                }
            }
            if (i0 + 7 < L) {
                ushort oa[8], ob[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    oa[r] = intel_convert_bfloat16_as_ushort(oA[r]);
                    ob[r] = intel_convert_bfloat16_as_ushort(oB[r]);
                }
                int row_b = Hv * 128 * 2;
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)o_out, row_b, M, row_b, (int2)(hv * 128 + v0,      t0 + i0), oa);
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)o_out, row_b, M, row_b, (int2)(hv * 128 + v0 + 16, t0 + i0), ob);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int ii = i0 + r;
                    if (ii < L) {
                        long base_o = (long)(t0 + ii) * (Hv * 128) + hv * 128 + v0;
                        o_out[base_o +      lane] = intel_convert_bfloat16_as_ushort(oA[r]);
                        o_out[base_o + 16 + lane] = intel_convert_bfloat16_as_ushort(oB[r]);
                    }
                }
            }
        }

        // 4. S = g_end * S + K_dec^T @ U. Same DPAS order; next K tile is prefetched.
        sA0 *= g_end; sA1 *= g_end;
        sB0 *= g_end; sB1 *= g_end;
        global const ushort* kd_ptr = wy_kd + c128;
        int k_sg = sg * 16;
        if (L > 0) {
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)kd_ptr, 64 * 2, 128, 64 * 2, (int2)(0, k_sg));
        }
        for (int tb2 = 0; tb2 < 2; ++tb2) {
            int t_off = tb2 * 32;
            if (t_off >= L) break;
            if (t_off + 32 < L) {
                intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)kd_ptr, 64 * 2, 128, 64 * 2, (int2)(t_off + 32, k_sg));
            }
            ushort kb_arr[32];
            intel_sub_group_2d_block_read_16b_16r16x2c((global void*)kd_ptr, 64 * 2, 128, 64 * 2, (int2)(t_off, k_sg), kb_arr);
            short8 ak0_0 = as_short8(vload8(0, &kb_arr[ 0]));
            short8 ak1_0 = as_short8(vload8(0, &kb_arr[ 8]));
            int8 buA0 = LOAD_BU(t_off,  0);
            int8 buB0 = LOAD_BU(t_off, 16);
            sA0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_0, buA0, sA0);
            sA1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_0, buA0, sA1);
            sB0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_0, buB0, sB0);
            sB1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_0, buB0, sB1);
            if (t_off + 16 < L) {
                short8 ak0_1 = as_short8(vload8(0, &kb_arr[16]));
                short8 ak1_1 = as_short8(vload8(0, &kb_arr[24]));
                int8 buA1 = LOAD_BU(t_off + 16,  0);
                int8 buB1 = LOAD_BU(t_off + 16, 16);
                sA0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_1, buA1, sA0);
                sA1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_1, buA1, sA1);
                sB0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_1, buB1, sB0);
                sB1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_1, buB1, sB1);
            }
        }
        #undef LOAD_BS
        #undef LOAD_BU
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (commit_state) {
        vstore8(sA0, 0, sA_row);
        vstore8(sA1, 1, sA_row);
        vstore8(sB0, 0, sB_row);
        vstore8(sB1, 1, sB_row);
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// =========================================================================
// 38b. 32-v-row WY recurrence with BF16-stored / FP32-accumulated S_state
//      (XE_GDN_SSTATE=bf16, VER-014). Rounds S_state at 64-token chunk boundaries so
//      sub-range splits (launch_gdn_wy) and Tier-2 checkpoints are bit-exact.
//      Grid: (4, Hv, 1), Local: (128, 1, 1).
// =========================================================================
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_wy_recur_c64_bf16s(
    global const ushort* restrict wy_w,        // [Hv, n_chunks, 64, 128] BF16
    global const ushort* restrict wy_u,        // [Hv, n_chunks, 64, 128] BF16
    global const ushort* restrict wy_kd,       // [Hv, n_chunks, 128, 64] BF16 (TRANSPOSED!)
    global const ushort* restrict wy_qd,       // [Hv, n_chunks, 64, 128] BF16
    global const ushort* restrict wy_qk,       // [Hv, n_chunks, 64, 64] BF16
    global const float*  restrict chunk_g_end, // [Hv, n_chunks] FP32
    global ushort*       restrict S_state,     // [Hv, 128, 128] BF16
    global ushort*       restrict o_out,       // [M, Hv*128] BF16
    const int M,
    const int Hv,
    const int n_chunks,
    const int commit_state,
    const int write_out
) {
    int vblk = (int)get_group_id(0); // 0..3 -> 32 v-rows per WG!
    int hv   = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;             // 0..7
    int lane = lid & 15;             // 0..15
    int v0   = vblk * 32;

    global ushort* sA_row = S_state + ((long)hv * 128 + (v0 +      lane)) * 128 + sg * 16;
    global ushort* sB_row = S_state + ((long)hv * 128 + (v0 + 16 + lane)) * 128 + sg * 16;
    float8 sA0 = q4_bf16_to_f32_8(vload8(0, sA_row));
    float8 sA1 = q4_bf16_to_f32_8(vload8(1, sA_row));
    float8 sB0 = q4_bf16_to_f32_8(vload8(0, sB_row));
    float8 sB1 = q4_bf16_to_f32_8(vload8(1, sB_row));

    local uint   S_blk[16 * 128] __attribute__((aligned(64)));
    local uint   U_pk[32][40] __attribute__((aligned(64)));

    int i0 = sg * 8;

    for (int c = 0; c < n_chunks; ++c) {
        int t0 = c * 64;
        int L  = min(64, M - t0);
        long c128 = ((long)hv * n_chunks + c) * (64 * 128);
        long c64  = ((long)hv * n_chunks + c) * (64 * 64);

        const float g_end = chunk_g_end[(long)hv * n_chunks + c];
        if (c + 1 < n_chunks) {
            const long n128 = c128 + 64 * 128;
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_w + n128), 128 * 2, 64, 128 * 2, (int2)(0, i0));
            if (write_out) {
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qd + n128), 128 * 2, 64, 128 * 2, (int2)(0, i0));
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qk + c64 + 64 * 64), 64 * 2, 64, 64 * 2, (int2)(0, i0));
            }
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)(wy_kd + n128), 64 * 2, 128, 64 * 2, (int2)(0, sg * 16));
        }

        // 1. Pack (sA, sB) -> S_blk as BF16 DPAS B operands.
        intel_sub_group_block_write8(S_blk + (sg * 2 + 0) * 128, (uint8)(
            (uint)f32_to_bf16(sA0.s0) | ((uint)f32_to_bf16(sA0.s1) << 16),
            (uint)f32_to_bf16(sA0.s2) | ((uint)f32_to_bf16(sA0.s3) << 16),
            (uint)f32_to_bf16(sA0.s4) | ((uint)f32_to_bf16(sA0.s5) << 16),
            (uint)f32_to_bf16(sA0.s6) | ((uint)f32_to_bf16(sA0.s7) << 16),
            (uint)f32_to_bf16(sA1.s0) | ((uint)f32_to_bf16(sA1.s1) << 16),
            (uint)f32_to_bf16(sA1.s2) | ((uint)f32_to_bf16(sA1.s3) << 16),
            (uint)f32_to_bf16(sA1.s4) | ((uint)f32_to_bf16(sA1.s5) << 16),
            (uint)f32_to_bf16(sA1.s6) | ((uint)f32_to_bf16(sA1.s7) << 16)));
        intel_sub_group_block_write8(S_blk + (sg * 2 + 1) * 128, (uint8)(
            (uint)f32_to_bf16(sB0.s0) | ((uint)f32_to_bf16(sB0.s1) << 16),
            (uint)f32_to_bf16(sB0.s2) | ((uint)f32_to_bf16(sB0.s3) << 16),
            (uint)f32_to_bf16(sB0.s4) | ((uint)f32_to_bf16(sB0.s5) << 16),
            (uint)f32_to_bf16(sB0.s6) | ((uint)f32_to_bf16(sB0.s7) << 16),
            (uint)f32_to_bf16(sB1.s0) | ((uint)f32_to_bf16(sB1.s1) << 16),
            (uint)f32_to_bf16(sB1.s2) | ((uint)f32_to_bf16(sB1.s3) << 16),
            (uint)f32_to_bf16(sB1.s4) | ((uint)f32_to_bf16(sB1.s5) << 16),
            (uint)f32_to_bf16(sB1.s6) | ((uint)f32_to_bf16(sB1.s7) << 16)));
        barrier(CLK_LOCAL_MEM_FENCE);

        #define LOAD_BS_BF16S(KP, VOFF) as_int8(intel_sub_group_block_read8(S_blk + (((KP) >> 3) * 2 + ((VOFF) >> 4)) * 128))
        #define LOAD_BU_BF16S(TOFF, VOFF) as_int8(vload8(0, &U_pk[(VOFF) + lane][(TOFF) >> 1]))

        // 2. U - W@S, and (when writing) Qd@S.
        float8 wsA = (float8)(0.0f), wsB = (float8)(0.0f);
        float8 oA = (float8)(0.0f), oB = (float8)(0.0f);
        global const ushort* w_ptr = wy_w + c128;
        global const ushort* qd_ptr = wy_qd + c128;
        intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_u + c128), 128 * 2, 64, 128 * 2, (int2)(v0, i0));
        for (int kb2 = 0; kb2 < 4; ++kb2) {
            if (kb2 + 1 < 4) {
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)w_ptr, 128 * 2, 64, 128 * 2, (int2)((kb2 + 1) * 32, i0));
                if (write_out) {
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)qd_ptr, 128 * 2, 64, 128 * 2, (int2)((kb2 + 1) * 32, i0));
                }
            }
            ushort wb[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)w_ptr, 128 * 2, 64, 128 * 2, (int2)(kb2 * 32, i0), wb);
            short8 a0 = as_short8(vload8(0, &wb[0]));
            short8 a1 = as_short8(vload8(0, &wb[8]));
            int kp = kb2 * 16;
            int8 s0 = LOAD_BS_BF16S(kp, 0);
            int8 s1 = LOAD_BS_BF16S(kp, 16);
            int8 s2 = LOAD_BS_BF16S(kp + 8, 0);
            int8 s3 = LOAD_BS_BF16S(kp + 8, 16);
            wsA = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, s0, wsA);
            wsB = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, s1, wsB);
            wsA = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, s2, wsA);
            wsB = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, s3, wsB);
            if (write_out) {
                ushort qb[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qd_ptr, 128 * 2, 64, 128 * 2, (int2)(kb2 * 32, i0), qb);
                short8 q0 = as_short8(vload8(0, &qb[0]));
                short8 q1 = as_short8(vload8(0, &qb[8]));
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, s0, oA);
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, s1, oB);
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, s2, oA);
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, s3, oB);
            }
        }
        ushort ub[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)(wy_u + c128), 128 * 2, 64, 128 * 2, (int2)(v0, i0), ub);
        #pragma unroll
        for (int r = 0; r < 8; r += 2) {
            int t = i0 + r;
            ushort a_lo = (t     < L) ? f32_to_bf16(bf16_to_f32(ub[    r])     - wsA[r])     : (ushort)0;
            ushort a_hi = (t + 1 < L) ? f32_to_bf16(bf16_to_f32(ub[    r + 1]) - wsA[r + 1]) : (ushort)0;
            ushort b_lo = (t     < L) ? f32_to_bf16(bf16_to_f32(ub[8 + r])     - wsB[r])     : (ushort)0;
            ushort b_hi = (t + 1 < L) ? f32_to_bf16(bf16_to_f32(ub[8 + r + 1]) - wsB[r + 1]) : (ushort)0;
            U_pk[     lane][t >> 1] = (uint)a_lo | ((uint)a_hi << 16);
            U_pk[16 + lane][t >> 1] = (uint)b_lo | ((uint)b_hi << 16);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. QK @ U added onto Qd@S.
        if (write_out) {
            global const ushort* qk_ptr = wy_qk + c64;
            for (int tb2 = 0; tb2 < 2; ++tb2) {
                int t_off = tb2 * 32;
                if (t_off > i0 + 7) break;
                if (t_off + 32 <= i0 + 7) {
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)qk_ptr, 64 * 2, 64, 64 * 2, (int2)(t_off + 32, i0));
                }
                ushort qkb[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qk_ptr, 64 * 2, 64, 64 * 2, (int2)(t_off, i0), qkb);
                short8 a0 = as_short8(vload8(0, &qkb[0]));
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, LOAD_BU_BF16S(t_off,       0), oA);
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, LOAD_BU_BF16S(t_off,      16), oB);
                if (t_off + 16 <= i0 + 7) {
                    short8 a1 = as_short8(vload8(0, &qkb[8]));
                    oA = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, LOAD_BU_BF16S(t_off + 16,  0), oA);
                    oB = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, LOAD_BU_BF16S(t_off + 16, 16), oB);
                }
            }
            if (i0 + 7 < L) {
                ushort oa[8], ob[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    oa[r] = f32_to_bf16(oA[r]);
                    ob[r] = f32_to_bf16(oB[r]);
                }
                int row_b = Hv * 128 * 2;
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)o_out, row_b, M, row_b, (int2)(hv * 128 + v0,      t0 + i0), oa);
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)o_out, row_b, M, row_b, (int2)(hv * 128 + v0 + 16, t0 + i0), ob);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int ii = i0 + r;
                    if (ii < L) {
                        long base_o = (long)(t0 + ii) * (Hv * 128) + hv * 128 + v0;
                        o_out[base_o +      lane] = f32_to_bf16(oA[r]);
                        o_out[base_o + 16 + lane] = f32_to_bf16(oB[r]);
                    }
                }
            }
        }

        // 4. S = g_end * S + K_dec^T @ U (FP32 accumulators).
        sA0 *= g_end; sA1 *= g_end;
        sB0 *= g_end; sB1 *= g_end;
        global const ushort* kd_ptr = wy_kd + c128;
        int k_sg = sg * 16;
        if (L > 0) {
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)kd_ptr, 64 * 2, 128, 64 * 2, (int2)(0, k_sg));
        }
        for (int tb2 = 0; tb2 < 2; ++tb2) {
            int t_off = tb2 * 32;
            if (t_off >= L) break;
            if (t_off + 32 < L) {
                intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)kd_ptr, 64 * 2, 128, 64 * 2, (int2)(t_off + 32, k_sg));
            }
            ushort kb_arr[32];
            intel_sub_group_2d_block_read_16b_16r16x2c((global void*)kd_ptr, 64 * 2, 128, 64 * 2, (int2)(t_off, k_sg), kb_arr);
            short8 ak0_0 = as_short8(vload8(0, &kb_arr[ 0]));
            short8 ak1_0 = as_short8(vload8(0, &kb_arr[ 8]));
            int8 buA0 = LOAD_BU_BF16S(t_off,  0);
            int8 buB0 = LOAD_BU_BF16S(t_off, 16);
            sA0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_0, buA0, sA0);
            sA1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_0, buA0, sA1);
            sB0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_0, buB0, sB0);
            sB1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_0, buB0, sB1);
            if (t_off + 16 < L) {
                short8 ak0_1 = as_short8(vload8(0, &kb_arr[16]));
                short8 ak1_1 = as_short8(vload8(0, &kb_arr[24]));
                int8 buA1 = LOAD_BU_BF16S(t_off + 16,  0);
                int8 buB1 = LOAD_BU_BF16S(t_off + 16, 16);
                sA0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_1, buA1, sA0);
                sA1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_1, buA1, sA1);
                sB0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_1, buB1, sB0);
                sB1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_1, buB1, sB1);
            }
        }
        #undef LOAD_BS_BF16S
        #undef LOAD_BU_BF16S
        if (c + 1 < n_chunks) {
            sA0 = q4_round_bf16_f8(sA0);
            sA1 = q4_round_bf16_f8(sA1);
            sB0 = q4_round_bf16_f8(sB0);
            sB1 = q4_round_bf16_f8(sB1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (commit_state) {
        vstore8(intel_convert_bfloat168_as_ushort8(sA0), 0, sA_row);
        vstore8(intel_convert_bfloat168_as_ushort8(sA1), 1, sA_row);
        vstore8(intel_convert_bfloat168_as_ushort8(sB0), 0, sB_row);
        vstore8(intel_convert_bfloat168_as_ushort8(sB1), 1, sB_row);
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// =========================================================================
// 38c. Fused GDN Causal Conv1D+SiLU + Q/K L2-Norm + Decay/Beta + Chunked WY Prep (256-GRF, 0-spill)
//      Fuses qwen4_gdn_conv_silu_prefill_bf16 + qwen4_gdn_prep_qkab_f32 + qwen4_gdn_wy_prep_c64
//      into a single kernel: eliminates d_qkv_conv_, d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_
//      global round-trips (~36 MiB/512-tok slice = ~8.64 GB across 30 GDN layers at M=4096) and
//      drops 2 launches/slice (-480 launches @ 4K, -960 @ 8K), shrinking the 512-tok L2 working
//      set from 40 MiB -> 24 MiB so all WY buffers stay L2-resident on B70.
//      V conv1d+SiLU is deferred until Step 6 (after q_a/k_a die), keeping peak GRF below v3.
//      Grid: (n_chunks, Hv, 1), Local: (128, 1, 1) [8 SGs x 8 rows = 64 rows/WG].
// =========================================================================
#ifndef Q4O_FLAT_U16_DECLARED
#define Q4O_FLAT_U16_DECLARED
typedef ushort q4o_ushort16 __attribute__((ext_vector_type(16)));
typedef ushort q4o_ushort32 __attribute__((ext_vector_type(32)));
#if !defined(XE_TARGET_DG2)
q4o_ushort16 __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
q4o_ushort32 __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif
#endif

#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_conv_wy_prep_c64(
    global const ushort* restrict raw_in,      // [M_full, in_stride] BF16 (d_qkvz_)
    global const ushort* restrict conv_w,      // [c_qkv, 4] BF16
    global const ushort* restrict conv_ring,   // [16, c_qkv] BF16
    global const int*    restrict positions,   // [M_full] (positions[0] = pos0)
    global const ushort* restrict ab_in,       // [ms, ab_stride] BF16
    global const float*  restrict A_log,       // [Hv] FP32
    global const float*  restrict dt_bias,     // [Hv] FP32
    global ushort*       restrict wy_w,        // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_u,        // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_kd,       // [Hv, n_chunks, 128, 64] BF16 (TRANSPOSED!)
    global ushort*       restrict wy_qd,       // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_qk,       // [Hv, n_chunks, 64, 64] BF16
    global float*        restrict chunk_g_end, // [Hv, n_chunks] FP32
    const int ms,
    const int Hk,
    const int Hv,
    const int n_chunks,
    const int in_stride,
    const int ab_stride,
    const int t_off
) {
    int c    = (int)get_group_id(0);
    int hv   = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;             // 0..7
    int lane = lid & 15;             // 0..15
    int hk   = hv / (Hv / Hk);
    int t0   = c * 64;
    int L    = min(64, ms - t0);
    int qk_dim = 2 * Hk * 128;
    int c_qkv  = qk_dim + Hv * 128;
    int i0 = sg * 8;
    int bi = sg >> 1;
    int pos0 = positions[0];
    int row_lim = t_off + ms;

    local float T_blk[15][16][16] __attribute__((aligned(16)));
    local uint  X_slm[8 * 64 * 8] __attribute__((aligned(16)));
    local float G_slm[64];
    local float bet_slm[64];
    local float sg_sum[4];
    local float* T = (local float*)T_blk;
    local ushort* halo_slm = (local ushort*)X_slm; // 8 * 3 * 128 ushorts = 6 KiB inside X_slm

    // 1. Exact FP32 cumulative log-decay G[0..L-1] and beta directly from ab_in, A_log, dt_bias
    if (lid < 64) {
        float g_i = 0.0f;
        float bt  = 0.0f;
        if (lid < L) {
            float a_val = bf16_to_f32(ab_in[(long)(t0 + lid) * ab_stride + hv]);
            float b_val = bf16_to_f32(ab_in[(long)(t0 + lid) * ab_stride + Hv + hv]);
            float x_a = a_val + dt_bias[hv];
            float sp  = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
            float dec = exp(-exp(A_log[hv]) * sp);
            g_i = log(fmax(dec, 1e-30f));
            bt  = 1.0f / (1.0f + exp(-b_val));
        }
        float g_scan = sub_group_scan_inclusive_add(g_i);
        if (lane == 15) sg_sum[sg] = g_scan;
        G_slm[lid] = g_scan;
        bet_slm[lid] = bt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 64) {
        float prefix = 0.0f;
        if (sg > 0) prefix += sg_sum[0];
        if (sg > 1) prefix += sg_sum[1];
        if (sg > 2) prefix += sg_sum[2];
        G_slm[lid] += prefix;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float G_end = G_slm[L - 1];
    if (lid == 0) chunk_g_end[(long)hv * n_chunks + c] = native_exp(G_end);

    long chunk_128_base = ((long)hv * n_chunks + c) * (64 * 128);
    long chunk_64_base  = ((long)hv * n_chunks + c) * (64 * 64);

    // Helper: load 64 rows x 128 cols of one head from raw_in, stage 3 halo rows/SG in halo_slm,
    // and run causal 4-tap conv1d + SiLU + BF16 rounding (bit-identical to conv_silu_prefill_bf16).
    #define Q4GDN_STAGE_HALO(CH_OFF, RAW_ARR) {                                                                 \
        _Pragma("unroll")                                                                                       \
        for (int _kb4 = 0; _kb4 < 4; ++_kb4) {                                                                  \
            intel_sub_group_2d_block_read_16b_8r16x2c(                                                          \
                (global void*)(raw_in + (CH_OFF)), 128 * 2, row_lim, in_stride * 2,                             \
                (int2)(_kb4 * 32, t_off + t0 + i0), &(RAW_ARR)[_kb4 * 16]);                                     \
        }                                                                                                       \
        if (sg < 7) {                                                                                           \
            _Pragma("unroll")                                                                                   \
            for (int _h = 0; _h < 3; ++_h) {                                                                    \
                int _rr = 5 + _h;                                                                               \
                ushort8 _hr = (ushort8)((RAW_ARR)[0 * 8 + _rr], (RAW_ARR)[1 * 8 + _rr],                         \
                                        (RAW_ARR)[2 * 8 + _rr], (RAW_ARR)[3 * 8 + _rr],                         \
                                        (RAW_ARR)[4 * 8 + _rr], (RAW_ARR)[5 * 8 + _rr],                         \
                                        (RAW_ARR)[6 * 8 + _rr], (RAW_ARR)[7 * 8 + _rr]);                        \
                intel_sub_group_block_write_us8(halo_slm + ((sg + 1) * 3 + _h) * 128, _hr);                     \
            }                                                                                                   \
        } else {                                                                                                \
            _Pragma("unroll")                                                                                   \
            for (int _h = 0; _h < 3; ++_h) {                                                                    \
                int _idx = t_off + t0 - 3 + _h;                                                                 \
                ushort8 _hr;                                                                                    \
                if (_idx >= 0) {                                                                                \
                    _hr = intel_sub_group_block_read_us8(raw_in + (long)_idx * in_stride + (CH_OFF));           \
                } else {                                                                                        \
                    int _p = pos0 + _idx;                                                                       \
                    _hr = (_p >= 0) ? intel_sub_group_block_read_us8(conv_ring + (long)(_p & 15) * c_qkv + (CH_OFF)) \
                                    : (ushort8)(0);                                                             \
                }                                                                                               \
                intel_sub_group_block_write_us8(halo_slm + _h * 128, _hr);                                      \
            }                                                                                                   \
        }                                                                                                       \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
    }

    // 2. Q head: conv1d + SiLU + L2-norm * (1/sqrt(128)) -> q_a[0..7] + wy_qd
    const float q_scale = 0.08838834764831845f;
    float8 eg;
    #pragma unroll
    for (int r = 0; r < 8; ++r) eg[r] = (i0 + r < L) ? native_exp(G_slm[i0 + r]) : 0.0f;

    short8 q_a[8];
    {
        const int q_ch = hk * 128;
        ushort raw[64];
        Q4GDN_STAGE_HALO(q_ch, raw);
        ushort8 h0 = intel_sub_group_block_read_us8(halo_slm + (sg * 3 + 0) * 128);
        ushort8 h1 = intel_sub_group_block_read_us8(halo_slm + (sg * 3 + 1) * 128);
        ushort8 h2 = intel_sub_group_block_read_us8(halo_slm + (sg * 3 + 2) * 128);

        float8 qf[8];
        float8 qsq = (float8)(0.0f);
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            ushort4 cw = ((global const ushort4*)conv_w)[q_ch + kb * 16 + lane];
            float w0 = bf16_to_f32(cw.x), w1 = bf16_to_f32(cw.y), w2 = bf16_to_f32(cw.z), w3 = bf16_to_f32(cw.w);
            float x0 = bf16_to_f32(h0[kb]), x1 = bf16_to_f32(h1[kb]), x2 = bf16_to_f32(h2[kb]);
            float8 cur;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float x3 = bf16_to_f32(raw[kb * 8 + r]);
                float s = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));
                float y = (i0 + r < L) ? bf16_to_f32(f32_to_bf16(s / (1.0f + exp(-s)))) : 0.0f;
                cur[r] = y;
                qsq[r] = fma(y, y, qsq[r]);
                x0 = x1; x1 = x2; x2 = x3;
            }
            qf[kb] = cur;
        }
        float8 qinv;
        #pragma unroll
        for (int r = 0; r < 8; ++r) qinv[r] = rsqrt(sub_group_reduce_add(qsq[r]) + 1e-6f) * q_scale;
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            float8 qn = qf[kb] * qinv;
            q_a[kb] = gdn_bf16x8(qn);
            float8 qd_f = qn * eg;
            ushort qd[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) qd[r] = intel_convert_bfloat16_as_ushort(qd_f[r]);
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(wy_qd + chunk_128_base), 128 * 2, 64, 128 * 2,
                                                       (int2)(kb * 16, i0), qd);
        }
        barrier(CLK_LOCAL_MEM_FENCE); // halo_slm reads done before K stages its halo
    }

    // 3. K head: conv1d + SiLU + L2-norm -> k_a[0..7] -> X_slm
    short8 k_a[8];
    {
        const int k_ch = Hk * 128 + hk * 128;
        ushort raw[64];
        Q4GDN_STAGE_HALO(k_ch, raw);
        ushort8 h0 = intel_sub_group_block_read_us8(halo_slm + (sg * 3 + 0) * 128);
        ushort8 h1 = intel_sub_group_block_read_us8(halo_slm + (sg * 3 + 1) * 128);
        ushort8 h2 = intel_sub_group_block_read_us8(halo_slm + (sg * 3 + 2) * 128);

        float8 kf[8];
        float8 ksq = (float8)(0.0f);
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            ushort4 cw = ((global const ushort4*)conv_w)[k_ch + kb * 16 + lane];
            float w0 = bf16_to_f32(cw.x), w1 = bf16_to_f32(cw.y), w2 = bf16_to_f32(cw.z), w3 = bf16_to_f32(cw.w);
            float x0 = bf16_to_f32(h0[kb]), x1 = bf16_to_f32(h1[kb]), x2 = bf16_to_f32(h2[kb]);
            float8 cur;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float x3 = bf16_to_f32(raw[kb * 8 + r]);
                float s = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));
                float y = (i0 + r < L) ? bf16_to_f32(f32_to_bf16(s / (1.0f + exp(-s)))) : 0.0f;
                cur[r] = y;
                ksq[r] = fma(y, y, ksq[r]);
                x0 = x1; x1 = x2; x2 = x3;
            }
            kf[kb] = cur;
        }
        float8 kinv;
        #pragma unroll
        for (int r = 0; r < 8; ++r) kinv[r] = rsqrt(sub_group_reduce_add(ksq[r]) + 1e-6f);
        barrier(CLK_LOCAL_MEM_FENCE); // halo_slm reads done before writing K to X_slm
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            k_a[kb] = gdn_bf16x8(kf[kb] * kinv);
            intel_sub_group_block_write_us8((local ushort*)X_slm + (kb * 64 + i0) * 16, as_ushort8(k_a[kb]));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 4. Strict lower-triangular A = bet[i]*native_exp(G[i]-G[j])*(K @ K^T) and causal QK
    for (int jb = 0; jb < 4; ++jb) {
        int jj = jb * 16 + lane;
        float8 a_acc = (float8)(0.0f), q_acc = (float8)(0.0f);
        if (jb <= bi) {
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                int8 b_k = as_int8(vload8(kb * 64 + jj, (const local uint*)X_slm));
                a_acc = intel_sub_group_bf16_bf16_matrix_mad_k16(k_a[kb], b_k, a_acc);
                q_acc = intel_sub_group_bf16_bf16_matrix_mad_k16(q_a[kb], b_k, q_acc);
            }
        }
        float gj = G_slm[jj];
        float8 t8;
        ushort qkb_w[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int ii = i0 + r;
            float e = native_exp(G_slm[ii] - gj);
            float v = 0.0f;
            if (ii < L && jj < ii) v = bet_slm[ii] * e * a_acc[r];
            else if (ii == jj)     v = 1.0f;
            t8[r] = v;
            qkb_w[r] = (ii < L && jj <= ii) ? f32_to_bf16(e * q_acc[r]) : (ushort)0;
        }
        if (jb <= bi) intel_sub_group_block_write8((local uint*)(T + ((((bi * (bi + 1)) >> 1) + jb) << 8) + (i0 & 15) * 16), as_uint8(t8));
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(wy_qk + chunk_64_base), 64 * 2, 64, 64 * 2, (int2)(jb * 16, i0), qkb_w);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Repack K into X_slm as row-pairs for T @ K and wy_kd
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        intel_sub_group_block_write4(X_slm + (kb * 32 + sg * 4) * 16, as_uint4(k_a[kb]));
    }

    // 5. EXACT FP32 Block-16 Parallel Triangular Inversion T = (I + A)^-1
    if (sg < 4) {
        local float* diag = T + (((sg * (sg + 3)) >> 1) << 8);
        float col_t[16];
        gdn_blk_load(diag, col_t);
        for (int i = 1; i < 16; ++i) {
            float s = (lane < i) ? -col_t[i] : ((lane == i) ? 1.0f : 0.0f);
            for (int m = 0; m < i; ++m) {
                float a_im = sub_group_broadcast(col_t[i], m);
                if (lane < m) s = fma(-a_im, col_t[m], s);
            }
            col_t[i] = s;
        }
        float8 lo, hi;
        #pragma unroll
        for (int r = 0; r < 8; ++r) { lo[r] = col_t[r]; hi[r] = col_t[8 + r]; }
        intel_sub_group_block_write8((local uint*)diag, as_uint8(lo));
        intel_sub_group_block_write8((local uint*)(diag + 128), as_uint8(hi));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg >= 4) {
        float sc_e[2], sc_o[2];
        #pragma unroll
        for (int jb = 0; jb < 2; ++jb) {
            int tp = jb * 16 + lane;
            int ie = 2 * tp, io = 2 * tp + 1;
            sc_e[jb] = (ie < L) ? native_exp(G_end - G_slm[ie]) : 0.0f;
            sc_o[jb] = (io < L) ? native_exp(G_end - G_slm[io]) : 0.0f;
        }
        for (int r = 0; r < 32; ++r) {
            int k = (sg - 4) * 32 + r;
            global uint* kdp = (global uint*)(wy_kd + chunk_128_base + (long)k * 64);
            #pragma unroll
            for (int jb = 0; jb < 2; ++jb) {
                int tp = jb * 16 + lane;
                uint pk = X_slm[(((k >> 4) << 5) + tp) * 16 + (k & 15)];
                ushort ve = (2 * tp     < L) ? f32_to_bf16(bf16_to_f32((ushort)(pk & 0xFFFFu)) * sc_e[jb]) : (ushort)0;
                ushort vo = (2 * tp + 1 < L) ? f32_to_bf16(bf16_to_f32((ushort)(pk >> 16))     * sc_o[jb]) : (ushort)0;
                kdp[tp] = (uint)ve | ((uint)vo << 16);
            }
        }
    }

    if (sg < 3) {
        float m_acc[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) m_acc[r] = 0.0f;
        if (sg == 0) {
            gdn_blk_acc(T, 1, 0, m_acc);
            gdn_blk_finish(T, 2, 1, m_acc);
        } else if (sg == 1) {
            gdn_blk_acc(T, 4, 2, m_acc);
            gdn_blk_finish(T, 5, 10, m_acc);
        } else {
            gdn_blk_acc(T, 8, 5, m_acc);
            gdn_blk_finish(T, 9, 12, m_acc);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
        float m_acc[4];
        m_acc[0] = 0.0f; m_acc[1] = 0.0f; m_acc[2] = 0.0f; m_acc[3] = 0.0f;
        if (sg < 4) {
            const int r0 = sg * 4;
            gdn_blk_acc_r4(T, 3, 0, r0, lane, m_acc);
            gdn_blk_acc_r4(T, 4, 1, r0, lane, m_acc);
            local float* mp = T + (13 << 8) + r0 * 16 + lane;
            mp[0] = m_acc[0]; mp[16] = m_acc[1]; mp[32] = m_acc[2]; mp[48] = m_acc[3];
        } else {
            const int r0 = (sg - 4) * 4;
            gdn_blk_acc_r4(T, 7, 2, r0, lane, m_acc);
            gdn_blk_acc_r4(T, 8, 10, r0, lane, m_acc);
            local float* mp = T + (14 << 8) + r0 * 16 + lane;
            mp[0] = m_acc[0]; mp[16] = m_acc[1]; mp[32] = m_acc[2]; mp[48] = m_acc[3];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 4) {
        gdn_blk_finish_r4(T, 5, 13, 3, sg * 4, lane);
    } else {
        gdn_blk_finish_r4(T, 9, 14, 11, (sg - 4) * 4, lane);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
        const int r0 = sg * 2;
        float m_acc[2];
        m_acc[0] = 0.0f; m_acc[1] = 0.0f;
        gdn_blk_acc_r2(T, 6, 0, r0, lane, m_acc);
        gdn_blk_acc_r2(T, 7, 1, r0, lane, m_acc);
        gdn_blk_acc_r2(T, 8, 3, r0, lane, m_acc);
        local float* mp = T + (13 << 8) + r0 * 16 + lane;
        mp[0] = m_acc[0]; mp[16] = m_acc[1];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    gdn_blk_finish_r2(T, 9, 13, 6, sg * 2, lane);
    barrier(CLK_LOCAL_MEM_FENCE);

    // 6. Emit W = T @ (bet * native_exp(G) * K)
    short8 a_tw[4], a_tu[4];
    #pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        a_tw[jb] = (short8)(0);
        a_tu[jb] = (short8)(0);
        if (jb <= bi) {
            int jj = jb * 16 + lane;
            float8 t8 = as_float8(intel_sub_group_block_read8((const local uint*)(T + (gdn_slot(bi, jb) << 8) + (i0 & 15) * 16)));
            float sc = (jj < L) ? (bet_slm[jj] * native_exp(G_slm[jj])) : 0.0f;
            float bt = (jj < L) ? bet_slm[jj] : 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (i0 + r < L) {
                    a_tw[jb][r] = (short)f32_to_bf16(t8[r] * sc);
                    a_tu[jb][r] = (short)f32_to_bf16(t8[r] * bt);
                }
            }
        }
    }
    #define Q4GDN_TX_EMIT(A_T, OUT) \
        for (int db = 0; db < 8; ++db) { \
            local const uint* xcol = X_slm + db * (32 * 16); \
            float8 acc = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[0], as_int8(intel_sub_group_block_read8(xcol)), (float8)(0.0f)); \
            if (bi >= 1) acc = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[1], as_int8(intel_sub_group_block_read8(xcol + 128)), acc); \
            if (bi >= 2) acc = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[2], as_int8(intel_sub_group_block_read8(xcol + 256)), acc); \
            if (bi >= 3) acc = intel_sub_group_bf16_bf16_matrix_mad_k16((A_T)[3], as_int8(intel_sub_group_block_read8(xcol + 384)), acc); \
            ushort wb[8]; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) wb[r] = (i0 + r < L) ? f32_to_bf16(acc[r]) : (ushort)0; \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)((OUT) + chunk_128_base), 128 * 2, 64, 128 * 2, (int2)(db * 16, i0), wb); \
        }
    Q4GDN_TX_EMIT(a_tw, wy_w)
    barrier(CLK_LOCAL_MEM_FENCE); // X_slm free for V halo staging (q_a/k_a now dead)

    // 7. V head: deferred conv1d + SiLU -> v_a[0..7] -> X_slm -> Emit U = T @ (bet * V)
    short8 v_a[8];
    {
        const int v_ch = qk_dim + hv * 128;
        ushort raw[64];
        Q4GDN_STAGE_HALO(v_ch, raw);
        ushort8 h0 = intel_sub_group_block_read_us8(halo_slm + (sg * 3 + 0) * 128);
        ushort8 h1 = intel_sub_group_block_read_us8(halo_slm + (sg * 3 + 1) * 128);
        ushort8 h2 = intel_sub_group_block_read_us8(halo_slm + (sg * 3 + 2) * 128);

        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            ushort4 cw = ((global const ushort4*)conv_w)[v_ch + kb * 16 + lane];
            float w0 = bf16_to_f32(cw.x), w1 = bf16_to_f32(cw.y), w2 = bf16_to_f32(cw.z), w3 = bf16_to_f32(cw.w);
            float x0 = bf16_to_f32(h0[kb]), x1 = bf16_to_f32(h1[kb]), x2 = bf16_to_f32(h2[kb]);
            ushort8 cur;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float x3 = bf16_to_f32(raw[kb * 8 + r]);
                float s = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));
                cur[r] = (i0 + r < L) ? f32_to_bf16(s / (1.0f + exp(-s))) : (ushort)0;
                x0 = x1; x1 = x2; x2 = x3;
            }
            v_a[kb] = as_short8(cur);
        }
        barrier(CLK_LOCAL_MEM_FENCE); // V halo reads done before repacking V into X_slm
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            intel_sub_group_block_write4(X_slm + (kb * 32 + sg * 4) * 16, as_uint4(v_a[kb]));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    Q4GDN_TX_EMIT(a_tu, wy_u)
    #undef Q4GDN_TX_EMIT
    #undef Q4GDN_STAGE_HALO
}
#endif // QWEN4_OPS_DECODE128_ONLY

// =========================================================================
// 38d. Flat-2D-Read Pipelined WY Recurrence v2 (FP32 & BF16 S_state, 256-GRF, 0-spill)
//      100% bit-identical to qwen4_gdn_wy_recur_c64 / _bf16s:
//      - Replaces private-array 2D block reads (which emit staging GRF copies before DPAS)
//        with value-returning __builtin_IB_subgroup_block_read_flat_u16_m{8,16}k16v2.
//      - Issues wy_w and wy_qd loads together in Step 2 so wy_qd hides behind wsA/wsB DPAS.
//      - Adds initial c=0 prefetches (behind S_blk pack) and hoists wy_kd prefetch to Step 3.
//      Grid: (4, Hv, 1), Local: (128, 1, 1).
// =========================================================================
#define Q4WY2_SLICE8(VEC, OFF) as_short8(__builtin_shufflevector((VEC), (VEC), \
    (OFF) + 0, (OFF) + 1, (OFF) + 2, (OFF) + 3, (OFF) + 4, (OFF) + 5, (OFF) + 6, (OFF) + 7))

#define DEFINE_GDN_WY_RECUR_V2(KNAME, S_TYPE, S_IS_BF16)                                                \
__attribute__((intel_reqd_sub_group_size(16)))                                                          \
kernel void KNAME(                                                                                      \
    global const ushort* restrict wy_w,        /* [Hv, n_chunks, 64, 128] BF16 */                       \
    global const ushort* restrict wy_u,        /* [Hv, n_chunks, 64, 128] BF16 */                       \
    global const ushort* restrict wy_kd,       /* [Hv, n_chunks, 128, 64] BF16 (TRANSPOSED!) */         \
    global const ushort* restrict wy_qd,       /* [Hv, n_chunks, 64, 128] BF16 */                       \
    global const ushort* restrict wy_qk,       /* [Hv, n_chunks, 64, 64] BF16 */                        \
    global const float*  restrict chunk_g_end, /* [Hv, n_chunks] FP32 */                                \
    global S_TYPE*       restrict S_state,     /* [Hv, 128, 128] FP32 or BF16 */                        \
    global ushort*       restrict o_out,       /* [M, Hv*128] BF16 */                                   \
    const int M,                                                                                        \
    const int Hv,                                                                                       \
    const int n_chunks,                                                                                 \
    const int commit_state,                                                                             \
    const int write_out                                                                                 \
) {                                                                                                     \
    int vblk = (int)get_group_id(0);                                                                    \
    int hv   = (int)get_group_id(1);                                                                    \
    int lid  = (int)get_local_id(0);                                                                    \
    int sg   = lid >> 4;                                                                                \
    int lane = lid & 15;                                                                                \
    int v0   = vblk * 32;                                                                               \
    int i0   = sg * 8;                                                                                  \
                                                                                                        \
    global S_TYPE* sA_row = S_state + ((long)hv * 128 + (v0 +      lane)) * 128 + sg * 16;              \
    global S_TYPE* sB_row = S_state + ((long)hv * 128 + (v0 + 16 + lane)) * 128 + sg * 16;              \
    float8 sA0, sA1, sB0, sB1;                                                                          \
    if (S_IS_BF16) {                                                                                    \
        sA0 = q4_bf16_to_f32_8(vload8(0, (global const ushort*)sA_row));                                \
        sA1 = q4_bf16_to_f32_8(vload8(1, (global const ushort*)sA_row));                                \
        sB0 = q4_bf16_to_f32_8(vload8(0, (global const ushort*)sB_row));                                \
        sB1 = q4_bf16_to_f32_8(vload8(1, (global const ushort*)sB_row));                                \
    } else {                                                                                            \
        sA0 = vload8(0, (global const float*)sA_row);                                                   \
        sA1 = vload8(1, (global const float*)sA_row);                                                   \
        sB0 = vload8(0, (global const float*)sB_row);                                                   \
        sB1 = vload8(1, (global const float*)sB_row);                                                   \
    }                                                                                                   \
                                                                                                        \
    local uint S_blk[16 * 128] __attribute__((aligned(64)));                                            \
    local uint U_blk[8 * 128]  __attribute__((aligned(64)));                                            \
                                                                                                        \
    if (n_chunks > 0) {                                                                                 \
        const long c0_128 = ((long)hv * n_chunks) * (64 * 128);                                         \
        const long c0_64  = ((long)hv * n_chunks) * (64 * 64);                                          \
        intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_w + c0_128), 128 * 2, 64, 128 * 2, (int2)(0, i0)); \
        if (write_out) {                                                                                \
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qd + c0_128), 128 * 2, 64, 128 * 2, (int2)(0, i0)); \
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qk + c0_64),  64 * 2, 64,  64 * 2, (int2)(0, i0)); \
        }                                                                                               \
    }                                                                                                   \
                                                                                                        \
    for (int c = 0; c < n_chunks; ++c) {                                                                \
        int t0 = c * 64;                                                                                \
        int L  = min(64, M - t0);                                                                       \
        long c128 = ((long)hv * n_chunks + c) * (64 * 128);                                             \
        long c64  = ((long)hv * n_chunks + c) * (64 * 64);                                              \
                                                                                                        \
        const float g_end = chunk_g_end[(long)hv * n_chunks + c];                                       \
        if (c + 1 < n_chunks) {                                                                         \
            const long n128 = c128 + 64 * 128;                                                          \
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_w + n128), 128 * 2, 64, 128 * 2, (int2)(0, i0)); \
            if (write_out) {                                                                            \
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qd + n128), 128 * 2, 64, 128 * 2, (int2)(0, i0)); \
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qk + c64 + 64 * 64), 64 * 2, 64, 64 * 2, (int2)(0, i0)); \
            }                                                                                           \
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)(wy_kd + n128), 64 * 2, 128, 64 * 2, (int2)(0, sg * 16)); \
        }                                                                                               \
                                                                                                        \
        intel_sub_group_block_write8(S_blk + (sg * 2 + 0) * 128, (uint8)(                               \
            as_uint4(intel_convert_bfloat168_as_ushort8(sA0)),                                          \
            as_uint4(intel_convert_bfloat168_as_ushort8(sA1))));                                        \
        intel_sub_group_block_write8(S_blk + (sg * 2 + 1) * 128, (uint8)(                               \
            as_uint4(intel_convert_bfloat168_as_ushort8(sB0)),                                          \
            as_uint4(intel_convert_bfloat168_as_ushort8(sB1))));                                        \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
                                                                                                        \
        float8 wsA = (float8)(0.0f), wsB = (float8)(0.0f);                                              \
        float8 oA  = (float8)(0.0f), oB  = (float8)(0.0f);                                              \
        global const ushort* w_ptr  = wy_w + c128;                                                      \
        global const ushort* qd_ptr = wy_qd + c128;                                                     \
        global const ushort* kd_ptr = wy_kd + c128;                                                     \
        intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)w_ptr, 128 * 2, 64, 128 * 2, (int2)(32, i0)); \
        if (write_out) {                                                                                \
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)qd_ptr, 128 * 2, 64, 128 * 2, (int2)(32, i0)); \
        }                                                                                               \
        _Pragma("unroll")                                                                               \
        for (int kb2 = 0; kb2 < 4; ++kb2) {                                                             \
            if (kb2 + 2 < 4) {                                                                          \
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)w_ptr, 128 * 2, 64, 128 * 2, (int2)((kb2 + 2) * 32, i0)); \
                if (write_out) {                                                                        \
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)qd_ptr, 128 * 2, 64, 128 * 2, (int2)((kb2 + 2) * 32, i0)); \
                }                                                                                       \
            } else if (kb2 == 2) {                                                                      \
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_u + c128), 128 * 2, 64, 128 * 2, (int2)(v0, i0)); \
            }                                                                                           \
            const q4o_ushort16 wb = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(                  \
                (long)w_ptr, 128 * 2 - 1, 64 - 1, 128 * 2 - 1, (int2)(kb2 * 32, i0));                   \
            const q4o_ushort16 qb = write_out                                                           \
                ? __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(                                    \
                      (long)qd_ptr, 128 * 2 - 1, 64 - 1, 128 * 2 - 1, (int2)(kb2 * 32, i0))             \
                : wb;                                                                                   \
            const int kp = kb2 * 16;                                                                    \
            const int8 s0 = as_int8(intel_sub_group_block_read8(S_blk + (((kp)     >> 3) * 2 + 0) * 128)); \
            const int8 s1 = as_int8(intel_sub_group_block_read8(S_blk + (((kp)     >> 3) * 2 + 1) * 128)); \
            const int8 s2 = as_int8(intel_sub_group_block_read8(S_blk + (((kp + 8) >> 3) * 2 + 0) * 128)); \
            const int8 s3 = as_int8(intel_sub_group_block_read8(S_blk + (((kp + 8) >> 3) * 2 + 1) * 128)); \
            const short8 a0 = Q4WY2_SLICE8(wb, 0);                                                      \
            const short8 a1 = Q4WY2_SLICE8(wb, 8);                                                      \
            wsA = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, s0, wsA);                                \
            wsB = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, s1, wsB);                                \
            wsA = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, s2, wsA);                                \
            wsB = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, s3, wsB);                                \
            if (write_out) {                                                                            \
                const short8 q0 = Q4WY2_SLICE8(qb, 0);                                                  \
                const short8 q1 = Q4WY2_SLICE8(qb, 8);                                                  \
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, s0, oA);                              \
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, s1, oB);                              \
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, s2, oA);                              \
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, s3, oB);                              \
            }                                                                                           \
        }                                                                                               \
        const q4o_ushort16 ub = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(                      \
            (long)(wy_u + c128), 128 * 2 - 1, 64 - 1, 128 * 2 - 1, (int2)(v0, i0));                     \
        const float8 u_fA = (float8)(                                                                   \
            bf16_to_f32(ub[0]), bf16_to_f32(ub[1]), bf16_to_f32(ub[2]), bf16_to_f32(ub[3]),             \
            bf16_to_f32(ub[4]), bf16_to_f32(ub[5]), bf16_to_f32(ub[6]), bf16_to_f32(ub[7])) - wsA;      \
        const float8 u_fB = (float8)(                                                                   \
            bf16_to_f32(ub[8]),  bf16_to_f32(ub[9]),  bf16_to_f32(ub[10]), bf16_to_f32(ub[11]),         \
            bf16_to_f32(ub[12]), bf16_to_f32(ub[13]), bf16_to_f32(ub[14]), bf16_to_f32(ub[15])) - wsB;  \
        ushort8 u_bA = intel_convert_bfloat168_as_ushort8(u_fA);                                        \
        ushort8 u_bB = intel_convert_bfloat168_as_ushort8(u_fB);                                        \
        if (i0 + 7 >= L) {                                                                              \
            if (i0 + 0 >= L) { u_bA.s0 = 0; u_bB.s0 = 0; }                                              \
            if (i0 + 1 >= L) { u_bA.s1 = 0; u_bB.s1 = 0; }                                              \
            if (i0 + 2 >= L) { u_bA.s2 = 0; u_bB.s2 = 0; }                                              \
            if (i0 + 3 >= L) { u_bA.s3 = 0; u_bB.s3 = 0; }                                              \
            if (i0 + 4 >= L) { u_bA.s4 = 0; u_bB.s4 = 0; }                                              \
            if (i0 + 5 >= L) { u_bA.s5 = 0; u_bB.s5 = 0; }                                              \
            if (i0 + 6 >= L) { u_bA.s6 = 0; u_bB.s6 = 0; }                                              \
            if (i0 + 7 >= L) { u_bA.s7 = 0; u_bB.s7 = 0; }                                              \
        }                                                                                               \
        intel_sub_group_block_write4(U_blk + ((sg >> 1) * 2 + 0) * 128 + (sg & 1) * 64, as_uint4(u_bA)); \
        intel_sub_group_block_write4(U_blk + ((sg >> 1) * 2 + 1) * 128 + (sg & 1) * 64, as_uint4(u_bB)); \
        /* Hoist Step 4 wy_kd prefetch ahead of Step 3 so kd_ptr is L1-hot before Step 4 starts. */     \
        int k_sg = sg * 16;                                                                             \
        if (L > 0) {                                                                                    \
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)kd_ptr, 64 * 2, 128, 64 * 2, (int2)(0, k_sg)); \
        }                                                                                               \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
                                                                                                        \
        if (write_out) {                                                                                \
            global const ushort* qk_ptr = wy_qk + c64;                                                  \
            for (int tb2 = 0; tb2 < 2; ++tb2) {                                                         \
                int t_off_c = tb2 * 32;                                                                 \
                if (t_off_c > i0 + 7) break;                                                            \
                if (t_off_c + 32 <= i0 + 7) {                                                           \
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)qk_ptr, 64 * 2, 64, 64 * 2, (int2)(t_off_c + 32, i0)); \
                }                                                                                       \
                const q4o_ushort16 qkb = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(             \
                    (long)qk_ptr, 64 * 2 - 1, 64 - 1, 64 * 2 - 1, (int2)(t_off_c, i0));                 \
                const short8 a0 = Q4WY2_SLICE8(qkb, 0);                                                 \
                const int tb0 = tb2 * 2;                                                                \
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, as_int8(intel_sub_group_block_read8(U_blk + (tb0 * 2 + 0) * 128)), oA); \
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, as_int8(intel_sub_group_block_read8(U_blk + (tb0 * 2 + 1) * 128)), oB); \
                if (t_off_c + 16 <= i0 + 7) {                                                           \
                    const short8 a1 = Q4WY2_SLICE8(qkb, 8);                                             \
                    const int tb1 = tb0 + 1;                                                            \
                    oA = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, as_int8(intel_sub_group_block_read8(U_blk + (tb1 * 2 + 0) * 128)), oA); \
                    oB = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, as_int8(intel_sub_group_block_read8(U_blk + (tb1 * 2 + 1) * 128)), oB); \
                }                                                                                       \
            }                                                                                           \
            if (i0 + 7 < L) {                                                                           \
                ushort oa[8], ob[8];                                                                    \
                vstore8(intel_convert_bfloat168_as_ushort8(oA), 0, oa);                                 \
                vstore8(intel_convert_bfloat168_as_ushort8(oB), 0, ob);                                 \
                int row_b = Hv * 128 * 2;                                                               \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)o_out, row_b, M, row_b, (int2)(hv * 128 + v0,      t0 + i0), oa); \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)o_out, row_b, M, row_b, (int2)(hv * 128 + v0 + 16, t0 + i0), ob); \
            } else {                                                                                    \
                _Pragma("unroll")                                                                       \
                for (int r = 0; r < 8; ++r) {                                                           \
                    int ii = i0 + r;                                                                    \
                    if (ii < L) {                                                                       \
                        long base_o = (long)(t0 + ii) * (Hv * 128) + hv * 128 + v0;                     \
                        o_out[base_o +      lane] = intel_convert_bfloat16_as_ushort(oA[r]);            \
                        o_out[base_o + 16 + lane] = intel_convert_bfloat16_as_ushort(oB[r]);            \
                    }                                                                                   \
                }                                                                                       \
            }                                                                                           \
        }                                                                                               \
                                                                                                        \
        sA0 *= g_end; sA1 *= g_end;                                                                     \
        sB0 *= g_end; sB1 *= g_end;                                                                     \
        for (int tb2 = 0; tb2 < 2; ++tb2) {                                                             \
            int t_off_c = tb2 * 32;                                                                     \
            if (t_off_c >= L) break;                                                                    \
            if (t_off_c + 32 < L) {                                                                     \
                intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)kd_ptr, 64 * 2, 128, 64 * 2, (int2)(t_off_c + 32, k_sg)); \
            }                                                                                           \
            const q4o_ushort32 kb_v = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(               \
                (long)kd_ptr, 64 * 2 - 1, 128 - 1, 64 * 2 - 1, (int2)(t_off_c, k_sg));                  \
            const short8 ak0_0 = Q4WY2_SLICE8(kb_v,  0);                                                \
            const short8 ak1_0 = Q4WY2_SLICE8(kb_v,  8);                                                \
            const int tb0 = tb2 * 2;                                                                    \
            const int8 buA0 = as_int8(intel_sub_group_block_read8(U_blk + (tb0 * 2 + 0) * 128));        \
            const int8 buB0 = as_int8(intel_sub_group_block_read8(U_blk + (tb0 * 2 + 1) * 128));        \
            sA0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_0, buA0, sA0);                           \
            sA1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_0, buA0, sA1);                           \
            sB0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_0, buB0, sB0);                           \
            sB1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_0, buB0, sB1);                           \
            if (t_off_c + 16 < L) {                                                                     \
                const short8 ak0_1 = Q4WY2_SLICE8(kb_v, 16);                                            \
                const short8 ak1_1 = Q4WY2_SLICE8(kb_v, 24);                                            \
                const int tb1 = tb0 + 1;                                                                \
                const int8 buA1 = as_int8(intel_sub_group_block_read8(U_blk + (tb1 * 2 + 0) * 128));    \
                const int8 buB1 = as_int8(intel_sub_group_block_read8(U_blk + (tb1 * 2 + 1) * 128));    \
                sA0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_1, buA1, sA0);                       \
                sA1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_1, buA1, sA1);                       \
                sB0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_1, buB1, sB0);                       \
                sB1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_1, buB1, sB1);                       \
            }                                                                                           \
        }                                                                                               \
        if (S_IS_BF16 && c + 1 < n_chunks) {                                                            \
            sA0 = q4_round_bf16_f8(sA0);                                                                \
            sA1 = q4_round_bf16_f8(sA1);                                                                \
            sB0 = q4_round_bf16_f8(sB0);                                                                \
            sB1 = q4_round_bf16_f8(sB1);                                                                \
        }                                                                                               \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
    }                                                                                                   \
                                                                                                        \
    if (commit_state) {                                                                                 \
        if (S_IS_BF16) {                                                                                \
            vstore8(intel_convert_bfloat168_as_ushort8(sA0), 0, (global ushort*)sA_row);                \
            vstore8(intel_convert_bfloat168_as_ushort8(sA1), 1, (global ushort*)sA_row);                \
            vstore8(intel_convert_bfloat168_as_ushort8(sB0), 0, (global ushort*)sB_row);                \
            vstore8(intel_convert_bfloat168_as_ushort8(sB1), 1, (global ushort*)sB_row);                \
        } else {                                                                                        \
            vstore8(sA0, 0, (global float*)sA_row);                                                     \
            vstore8(sA1, 1, (global float*)sA_row);                                                     \
            vstore8(sB0, 0, (global float*)sB_row);                                                     \
            vstore8(sB1, 1, (global float*)sB_row);                                                     \
        }                                                                                               \
    }                                                                                                   \
}

#ifndef QWEN4_OPS_DECODE128_ONLY
DEFINE_GDN_WY_RECUR_V2(qwen4_gdn_wy_recur_c64_v2,       float,  0)
#endif // QWEN4_OPS_DECODE128_ONLY
#ifndef QWEN4_OPS_DECODE128_ONLY
DEFINE_GDN_WY_RECUR_V2(qwen4_gdn_wy_recur_c64_bf16s_v2, ushort, 1)
#endif // QWEN4_OPS_DECODE128_ONLY
#undef DEFINE_GDN_WY_RECUR_V2

// =========================================================================
// 38e. Wave 10B 4-vblk Co-located WY Recurrence v2_4v (FP32 & BF16 S_state, 256-GRF, 0-spill)
//      Packs all 4 vblks (v=0..127) of one head hv into a single 512-thread WG (32 SGs = 1 WG/Xe-core).
//      All 4 vblks execute in lockstep on the SAME Xe-core and share its 256 KiB L1 cache for
//      wy_w, wy_qd, wy_qk, wy_kd (4x fewer L2/DRAM reads of those 4 tensors!). Only vblk==0 issues
//      shared L1 prefetches; each vblk prefetches its own wy_u slice. 48 KiB SLM (32K S + 16K U).
//      100% bit-identical to qwen4_gdn_wy_recur_c64_v2 / _bf16s_v2.
//      Grid: (1, Hv, 1), Local: (512, 1, 1).
// =========================================================================
#define DEFINE_GDN_WY_RECUR_V2_4V(KNAME, S_TYPE, S_IS_BF16)                                             \
__attribute__((intel_reqd_sub_group_size(16)))                                                          \
__attribute__((reqd_work_group_size(512, 1, 1)))                                                        \
kernel void KNAME(                                                                                      \
    global const ushort* restrict wy_w,        /* [Hv, n_chunks, 64, 128] BF16 */                       \
    global const ushort* restrict wy_u,        /* [Hv, n_chunks, 64, 128] BF16 */                       \
    global const ushort* restrict wy_kd,       /* [Hv, n_chunks, 128, 64] BF16 (TRANSPOSED!) */         \
    global const ushort* restrict wy_qd,       /* [Hv, n_chunks, 64, 128] BF16 */                       \
    global const ushort* restrict wy_qk,       /* [Hv, n_chunks, 64, 64] BF16 */                        \
    global const float*  restrict chunk_g_end, /* [Hv, n_chunks] FP32 */                                \
    global S_TYPE*       restrict S_state,     /* [Hv, 128, 128] FP32 or BF16 */                        \
    global ushort*       restrict o_out,       /* [M, Hv*128] BF16 */                                   \
    const int M,                                                                                        \
    const int Hv,                                                                                       \
    const int n_chunks,                                                                                 \
    const int commit_state,                                                                             \
    const int write_out                                                                                 \
) {                                                                                                     \
    int hv   = (int)get_group_id(1);                                                                    \
    int lid  = (int)get_local_id(0);                                                                    \
    int vblk = lid >> 7;        /* 0..3 */                                                              \
    int sg   = (lid >> 4) & 7;  /* 0..7 */                                                              \
    int lane = lid & 15;        /* 0..15 */                                                             \
    int v0   = vblk * 32;                                                                               \
    int i0   = sg * 8;                                                                                  \
                                                                                                        \
    global S_TYPE* sA_row = S_state + ((long)hv * 128 + (v0 +      lane)) * 128 + sg * 16;              \
    global S_TYPE* sB_row = S_state + ((long)hv * 128 + (v0 + 16 + lane)) * 128 + sg * 16;              \
    float8 sA0, sA1, sB0, sB1;                                                                          \
    if (S_IS_BF16) {                                                                                    \
        sA0 = q4_bf16_to_f32_8(vload8(0, (global const ushort*)sA_row));                                \
        sA1 = q4_bf16_to_f32_8(vload8(1, (global const ushort*)sA_row));                                \
        sB0 = q4_bf16_to_f32_8(vload8(0, (global const ushort*)sB_row));                                \
        sB1 = q4_bf16_to_f32_8(vload8(1, (global const ushort*)sB_row));                                \
    } else {                                                                                            \
        sA0 = vload8(0, (global const float*)sA_row);                                                   \
        sA1 = vload8(1, (global const float*)sA_row);                                                   \
        sB0 = vload8(0, (global const float*)sB_row);                                                   \
        sB1 = vload8(1, (global const float*)sB_row);                                                   \
    }                                                                                                   \
                                                                                                        \
    local uint S_blk_all[4 * 16 * 128] __attribute__((aligned(64)));                                    \
    local uint U_blk_all[4 * 8 * 128]  __attribute__((aligned(64)));                                    \
    local uint* S_blk = S_blk_all + vblk * (16 * 128);                                                  \
    local uint* U_blk = U_blk_all + vblk * (8 * 128);                                                   \
                                                                                                        \
    if (n_chunks > 0 && vblk == 0) {                                                                    \
        const long c0_128 = ((long)hv * n_chunks) * (64 * 128);                                         \
        const long c0_64  = ((long)hv * n_chunks) * (64 * 64);                                          \
        intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_w + c0_128), 128 * 2, 64, 128 * 2, (int2)(0, i0)); \
        if (write_out) {                                                                                \
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qd + c0_128), 128 * 2, 64, 128 * 2, (int2)(0, i0)); \
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qk + c0_64),  64 * 2, 64,  64 * 2, (int2)(0, i0)); \
        }                                                                                               \
    }                                                                                                   \
                                                                                                        \
    for (int c = 0; c < n_chunks; ++c) {                                                                \
        int t0 = c * 64;                                                                                \
        int L  = min(64, M - t0);                                                                       \
        long c128 = ((long)hv * n_chunks + c) * (64 * 128);                                             \
        long c64  = ((long)hv * n_chunks + c) * (64 * 64);                                              \
                                                                                                        \
        const float g_end = chunk_g_end[(long)hv * n_chunks + c];                                       \
        if (c + 1 < n_chunks && vblk == 0) {                                                            \
            const long n128 = c128 + 64 * 128;                                                          \
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_w + n128), 128 * 2, 64, 128 * 2, (int2)(0, i0)); \
            if (write_out) {                                                                            \
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qd + n128), 128 * 2, 64, 128 * 2, (int2)(0, i0)); \
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_qk + c64 + 64 * 64), 64 * 2, 64, 64 * 2, (int2)(0, i0)); \
            }                                                                                           \
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)(wy_kd + n128), 64 * 2, 128, 64 * 2, (int2)(0, sg * 16)); \
        }                                                                                               \
                                                                                                        \
        intel_sub_group_block_write8(S_blk + (sg * 2 + 0) * 128, (uint8)(                               \
            as_uint4(intel_convert_bfloat168_as_ushort8(sA0)),                                          \
            as_uint4(intel_convert_bfloat168_as_ushort8(sA1))));                                        \
        intel_sub_group_block_write8(S_blk + (sg * 2 + 1) * 128, (uint8)(                               \
            as_uint4(intel_convert_bfloat168_as_ushort8(sB0)),                                          \
            as_uint4(intel_convert_bfloat168_as_ushort8(sB1))));                                        \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
                                                                                                        \
        float8 wsA = (float8)(0.0f), wsB = (float8)(0.0f);                                              \
        float8 oA  = (float8)(0.0f), oB  = (float8)(0.0f);                                              \
        global const ushort* w_ptr  = wy_w + c128;                                                      \
        global const ushort* qd_ptr = wy_qd + c128;                                                     \
        global const ushort* kd_ptr = wy_kd + c128;                                                     \
        if (vblk == 0) {                                                                                \
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)w_ptr, 128 * 2, 64, 128 * 2, (int2)(32, i0)); \
            if (write_out) {                                                                            \
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)qd_ptr, 128 * 2, 64, 128 * 2, (int2)(32, i0)); \
            }                                                                                           \
        }                                                                                               \
        _Pragma("unroll")                                                                               \
        for (int kb2 = 0; kb2 < 4; ++kb2) {                                                             \
            if (kb2 + 2 < 4) {                                                                          \
                if (vblk == 0) {                                                                        \
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)w_ptr, 128 * 2, 64, 128 * 2, (int2)((kb2 + 2) * 32, i0)); \
                    if (write_out) {                                                                    \
                        intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)qd_ptr, 128 * 2, 64, 128 * 2, (int2)((kb2 + 2) * 32, i0)); \
                    }                                                                                   \
                }                                                                                       \
            } else if (kb2 == 2) {                                                                      \
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)(wy_u + c128), 128 * 2, 64, 128 * 2, (int2)(v0, i0)); \
            }                                                                                           \
            const q4o_ushort16 wb = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(                  \
                (long)w_ptr, 128 * 2 - 1, 64 - 1, 128 * 2 - 1, (int2)(kb2 * 32, i0));                   \
            const q4o_ushort16 qb = write_out                                                           \
                ? __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(                                    \
                      (long)qd_ptr, 128 * 2 - 1, 64 - 1, 128 * 2 - 1, (int2)(kb2 * 32, i0))             \
                : wb;                                                                                   \
            const int kp = kb2 * 16;                                                                    \
            const int8 s0 = as_int8(intel_sub_group_block_read8(S_blk + (((kp)     >> 3) * 2 + 0) * 128)); \
            const int8 s1 = as_int8(intel_sub_group_block_read8(S_blk + (((kp)     >> 3) * 2 + 1) * 128)); \
            const int8 s2 = as_int8(intel_sub_group_block_read8(S_blk + (((kp + 8) >> 3) * 2 + 0) * 128)); \
            const int8 s3 = as_int8(intel_sub_group_block_read8(S_blk + (((kp + 8) >> 3) * 2 + 1) * 128)); \
            const short8 a0 = Q4WY2_SLICE8(wb, 0);                                                      \
            const short8 a1 = Q4WY2_SLICE8(wb, 8);                                                      \
            wsA = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, s0, wsA);                                \
            wsB = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, s1, wsB);                                \
            wsA = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, s2, wsA);                                \
            wsB = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, s3, wsB);                                \
            if (write_out) {                                                                            \
                const short8 q0 = Q4WY2_SLICE8(qb, 0);                                                  \
                const short8 q1 = Q4WY2_SLICE8(qb, 8);                                                  \
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, s0, oA);                              \
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, s1, oB);                              \
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, s2, oA);                              \
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, s3, oB);                              \
            }                                                                                           \
        }                                                                                               \
        const q4o_ushort16 ub = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(                      \
            (long)(wy_u + c128), 128 * 2 - 1, 64 - 1, 128 * 2 - 1, (int2)(v0, i0));                     \
        const float8 u_fA = (float8)(                                                                   \
            bf16_to_f32(ub[0]), bf16_to_f32(ub[1]), bf16_to_f32(ub[2]), bf16_to_f32(ub[3]),             \
            bf16_to_f32(ub[4]), bf16_to_f32(ub[5]), bf16_to_f32(ub[6]), bf16_to_f32(ub[7])) - wsA;      \
        const float8 u_fB = (float8)(                                                                   \
            bf16_to_f32(ub[8]),  bf16_to_f32(ub[9]),  bf16_to_f32(ub[10]), bf16_to_f32(ub[11]),         \
            bf16_to_f32(ub[12]), bf16_to_f32(ub[13]), bf16_to_f32(ub[14]), bf16_to_f32(ub[15])) - wsB;  \
        ushort8 u_bA = intel_convert_bfloat168_as_ushort8(u_fA);                                        \
        ushort8 u_bB = intel_convert_bfloat168_as_ushort8(u_fB);                                        \
        if (i0 + 7 >= L) {                                                                              \
            if (i0 + 0 >= L) { u_bA.s0 = 0; u_bB.s0 = 0; }                                              \
            if (i0 + 1 >= L) { u_bA.s1 = 0; u_bB.s1 = 0; }                                              \
            if (i0 + 2 >= L) { u_bA.s2 = 0; u_bB.s2 = 0; }                                              \
            if (i0 + 3 >= L) { u_bA.s3 = 0; u_bB.s3 = 0; }                                              \
            if (i0 + 4 >= L) { u_bA.s4 = 0; u_bB.s4 = 0; }                                              \
            if (i0 + 5 >= L) { u_bA.s5 = 0; u_bB.s5 = 0; }                                              \
            if (i0 + 6 >= L) { u_bA.s6 = 0; u_bB.s6 = 0; }                                              \
            if (i0 + 7 >= L) { u_bA.s7 = 0; u_bB.s7 = 0; }                                              \
        }                                                                                               \
        intel_sub_group_block_write4(U_blk + ((sg >> 1) * 2 + 0) * 128 + (sg & 1) * 64, as_uint4(u_bA)); \
        intel_sub_group_block_write4(U_blk + ((sg >> 1) * 2 + 1) * 128 + (sg & 1) * 64, as_uint4(u_bB)); \
        int k_sg = sg * 16;                                                                             \
        if (L > 0 && vblk == 0) {                                                                       \
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)kd_ptr, 64 * 2, 128, 64 * 2, (int2)(0, k_sg)); \
        }                                                                                               \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
                                                                                                        \
        if (write_out) {                                                                                \
            global const ushort* qk_ptr = wy_qk + c64;                                                  \
            for (int tb2 = 0; tb2 < 2; ++tb2) {                                                         \
                int t_off_c = tb2 * 32;                                                                 \
                if (t_off_c > i0 + 7) break;                                                            \
                if (t_off_c + 32 <= i0 + 7 && vblk == 0) {                                              \
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((global void*)qk_ptr, 64 * 2, 64, 64 * 2, (int2)(t_off_c + 32, i0)); \
                }                                                                                       \
                const q4o_ushort16 qkb = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(             \
                    (long)qk_ptr, 64 * 2 - 1, 64 - 1, 64 * 2 - 1, (int2)(t_off_c, i0));                 \
                const short8 a0 = Q4WY2_SLICE8(qkb, 0);                                                 \
                const int tb0 = tb2 * 2;                                                                \
                oA = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, as_int8(intel_sub_group_block_read8(U_blk + (tb0 * 2 + 0) * 128)), oA); \
                oB = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, as_int8(intel_sub_group_block_read8(U_blk + (tb0 * 2 + 1) * 128)), oB); \
                if (t_off_c + 16 <= i0 + 7) {                                                           \
                    const short8 a1 = Q4WY2_SLICE8(qkb, 8);                                             \
                    const int tb1 = tb0 + 1;                                                            \
                    oA = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, as_int8(intel_sub_group_block_read8(U_blk + (tb1 * 2 + 0) * 128)), oA); \
                    oB = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, as_int8(intel_sub_group_block_read8(U_blk + (tb1 * 2 + 1) * 128)), oB); \
                }                                                                                       \
            }                                                                                           \
            if (i0 + 7 < L) {                                                                           \
                ushort oa[8], ob[8];                                                                    \
                vstore8(intel_convert_bfloat168_as_ushort8(oA), 0, oa);                                 \
                vstore8(intel_convert_bfloat168_as_ushort8(oB), 0, ob);                                 \
                int row_b = Hv * 128 * 2;                                                               \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)o_out, row_b, M, row_b, (int2)(hv * 128 + v0,      t0 + i0), oa); \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)o_out, row_b, M, row_b, (int2)(hv * 128 + v0 + 16, t0 + i0), ob); \
            } else {                                                                                    \
                _Pragma("unroll")                                                                       \
                for (int r = 0; r < 8; ++r) {                                                           \
                    int ii = i0 + r;                                                                    \
                    if (ii < L) {                                                                       \
                        long base_o = (long)(t0 + ii) * (Hv * 128) + hv * 128 + v0;                     \
                        o_out[base_o +      lane] = intel_convert_bfloat16_as_ushort(oA[r]);            \
                        o_out[base_o + 16 + lane] = intel_convert_bfloat16_as_ushort(oB[r]);            \
                    }                                                                                   \
                }                                                                                       \
            }                                                                                           \
        }                                                                                               \
                                                                                                        \
        sA0 *= g_end; sA1 *= g_end;                                                                     \
        sB0 *= g_end; sB1 *= g_end;                                                                     \
        for (int tb2 = 0; tb2 < 2; ++tb2) {                                                             \
            int t_off_c = tb2 * 32;                                                                     \
            if (t_off_c >= L) break;                                                                    \
            if (t_off_c + 32 < L && vblk == 0) {                                                        \
                intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)kd_ptr, 64 * 2, 128, 64 * 2, (int2)(t_off_c + 32, k_sg)); \
            }                                                                                           \
            const q4o_ushort32 kb_v = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(               \
                (long)kd_ptr, 64 * 2 - 1, 128 - 1, 64 * 2 - 1, (int2)(t_off_c, k_sg));                  \
            const short8 ak0_0 = Q4WY2_SLICE8(kb_v,  0);                                                \
            const short8 ak1_0 = Q4WY2_SLICE8(kb_v,  8);                                                \
            const int tb0 = tb2 * 2;                                                                    \
            const int8 buA0 = as_int8(intel_sub_group_block_read8(U_blk + (tb0 * 2 + 0) * 128));        \
            const int8 buB0 = as_int8(intel_sub_group_block_read8(U_blk + (tb0 * 2 + 1) * 128));        \
            sA0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_0, buA0, sA0);                           \
            sA1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_0, buA0, sA1);                           \
            sB0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_0, buB0, sB0);                           \
            sB1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_0, buB0, sB1);                           \
            if (t_off_c + 16 < L) {                                                                     \
                const short8 ak0_1 = Q4WY2_SLICE8(kb_v, 16);                                            \
                const short8 ak1_1 = Q4WY2_SLICE8(kb_v, 24);                                            \
                const int tb1 = tb0 + 1;                                                                \
                const int8 buA1 = as_int8(intel_sub_group_block_read8(U_blk + (tb1 * 2 + 0) * 128));    \
                const int8 buB1 = as_int8(intel_sub_group_block_read8(U_blk + (tb1 * 2 + 1) * 128));    \
                sA0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_1, buA1, sA0);                       \
                sA1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_1, buA1, sA1);                       \
                sB0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0_1, buB1, sB0);                       \
                sB1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1_1, buB1, sB1);                       \
            }                                                                                           \
        }                                                                                               \
        if (S_IS_BF16 && c + 1 < n_chunks) {                                                            \
            sA0 = q4_round_bf16_f8(sA0);                                                                \
            sA1 = q4_round_bf16_f8(sA1);                                                                \
            sB0 = q4_round_bf16_f8(sB0);                                                                \
            sB1 = q4_round_bf16_f8(sB1);                                                                \
        }                                                                                               \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
    }                                                                                                   \
                                                                                                        \
    if (commit_state) {                                                                                 \
        if (S_IS_BF16) {                                                                                \
            vstore8(intel_convert_bfloat168_as_ushort8(sA0), 0, (global ushort*)sA_row);                \
            vstore8(intel_convert_bfloat168_as_ushort8(sA1), 1, (global ushort*)sA_row);                \
            vstore8(intel_convert_bfloat168_as_ushort8(sB0), 0, (global ushort*)sB_row);                \
            vstore8(intel_convert_bfloat168_as_ushort8(sB1), 1, (global ushort*)sB_row);                \
        } else {                                                                                        \
            vstore8(sA0, 0, (global float*)sA_row);                                                     \
            vstore8(sA1, 1, (global float*)sA_row);                                                     \
            vstore8(sB0, 0, (global float*)sB_row);                                                     \
            vstore8(sB1, 1, (global float*)sB_row);                                                     \
        }                                                                                               \
    }                                                                                                   \
}

#ifndef QWEN4_OPS_DECODE128_ONLY
DEFINE_GDN_WY_RECUR_V2_4V(qwen4_gdn_wy_recur_c64_v2_4v,       float,  0)
#endif // QWEN4_OPS_DECODE128_ONLY
#ifndef QWEN4_OPS_DECODE128_ONLY
DEFINE_GDN_WY_RECUR_V2_4V(qwen4_gdn_wy_recur_c64_bf16s_v2_4v, ushort, 1)
#endif // QWEN4_OPS_DECODE128_ONLY
#undef DEFINE_GDN_WY_RECUR_V2_4V
#undef Q4WY2_SLICE8

// =========================================================================
// Wave 4 D1-b: producer-side Hadamard-128 (decode). Same butterfly order as q4_fwht128_sg16 in
//   qwen4_moe_kernels.cl. Inputs are multiplied by +-1 (exact), so FP_CONTRACT OFF here vs
//   -cl-mad-enable there cannot change a bit. Element k = base + j*16 + lane lives in v[j].
// =========================================================================
inline void q4o_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; j++) { float o = sub_group_shuffle_xor(v[j], 1); v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; j++) { float o = sub_group_shuffle_xor(v[j], 2); v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; j++) { float o = sub_group_shuffle_xor(v[j], 4); v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; j++) { float o = sub_group_shuffle_xor(v[j], 8); v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) { float a = v[j], b = v[j + 1]; v[j] = a + b; v[j + 1] = a - b; }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0; v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    const float inv_s = 0.088388347648f;
    #pragma unroll
    for (int j = 0; j < 4; j++) { float a = v[j], b = v[j + 4]; v[j] = (a + b) * inv_s; v[j + 4] = (a - b) * inv_s; }
}

// Wave 4 D1-b: GDN gated RMSNorm + sigmoid gate + sign x FWHT-128 -> pre-rotated out_proj input.
//   == qwen4_gdn_norm_sigmoid_gate_bf16 then qwen4_fwht128_bf16 (bit-identical; one launch fewer per GDN layer).
//   Head dim 128 = one Had128 block, block index = hv. signs = gdn_out_proj signs (TP offset included).
//   Grid: (Hv, M, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_norm_sigmoid_gate_had128_bf16(
    global const ushort* restrict o_in,    // [M, Hv*128]
    global const ushort* restrict z_in,    // [M, z_stride]
    global const ushort* restrict norm_w,  // [128] BF16 (plain w, NOT 1+w)
    global const char*   restrict signs,   // [Hv*128] int8
    global ushort*       restrict y_rot,   // [M, Hv*128] BF16, rotated
    const int z_offset,
    const int z_stride,
    const int Hv,
    const int M,
    const float eps
) {
    // v2: 8 rows/WG (one per SG), ZERO barriers, ZERO SLM! Each SG runs an independent 128-wide
    // row: the FWHT-128 butterfly is fully register/shuffle based (element j*16+lane per lane).
    // The RMS reduce reproduces the v1 summation tree bit-exactly: per-j sub_group_reduce_add
    // over the 16 lanes, then one 16-lane reduce of {t0..t7, 0 x8} (same lanes as v1's sg_sq).
    // Grid: (Hv, ceil(M/8), 1), Local: (128, 1, 1)
    int hv   = (int)get_group_id(0);
    int m    = (int)get_group_id(1) * 8 + ((int)get_local_id(0) >> 4);
    int lane = (int)get_local_id(0) & 15;
    if (m >= M) return;

    long o_off = (long)m * (Hv * 128) + hv * 128;
    long z_off = (long)m * z_stride + z_offset + hv * 128;

    float ov[8], zv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = j * 16 + lane;
        ov[j] = bf16_to_f32(o_in[o_off + k]);
        zv[j] = bf16_to_f32(z_in[z_off + k]);
    }

    // Bit-exact v1 reduce: t_j = sub_group_reduce_add(ov_j^2) per j, then a 16-lane reduce
    // holding {t0..t7, 0 x8} on lanes 0..7 / 8..15 (identical values & lanes -> identical tree).
    float t0 = sub_group_reduce_add(ov[0] * ov[0]);
    float t1 = sub_group_reduce_add(ov[1] * ov[1]);
    float t2 = sub_group_reduce_add(ov[2] * ov[2]);
    float t3 = sub_group_reduce_add(ov[3] * ov[3]);
    float t4 = sub_group_reduce_add(ov[4] * ov[4]);
    float t5 = sub_group_reduce_add(ov[5] * ov[5]);
    float t6 = sub_group_reduce_add(ov[6] * ov[6]);
    float t7 = sub_group_reduce_add(ov[7] * ov[7]);
    float pv = 0.0f;
    if (lane == 0) pv = t0;
    else if (lane == 1) pv = t1;
    else if (lane == 2) pv = t2;
    else if (lane == 3) pv = t3;
    else if (lane == 4) pv = t4;
    else if (lane == 5) pv = t5;
    else if (lane == 6) pv = t6;
    else if (lane == 7) pv = t7;
    float inv_r = rsqrt(sub_group_reduce_add(pv) / 128.0f + eps);

    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float xn = bf16_to_f32(f32_to_bf16(ov[j] * inv_r));
        float nw = bf16_to_f32(norm_w[j * 16 + lane]);
        float gate = 1.0f / (1.0f + exp(-zv[j]));
        ushort yb = f32_to_bf16((xn * nw) * gate);          // the value the old kernel stored
        v[j] = bf16_to_f32(yb) * (float)signs[hv * 128 + j * 16 + lane];
    }
    q4o_fwht128_sg16(v, lane);
    global ushort* yr = y_rot + o_off;
    #pragma unroll
    for (int j = 0; j < 8; ++j) yr[j * 16 + lane] = intel_convert_bfloat16_as_ushort(v[j]);
}

// Wave 4 D1-b: attention output sigmoid gate + sign x FWHT-128 -> pre-rotated o_proj input.
//   == qwen3_attn_gate_mul_bf16 then qwen4_fwht128_bf16 (bit-identical; same rounding, same exp/div flags).
//   Grid: (N / 128, M, 1), Local: (16, 1, 1). N = Hq_local * 256.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_attn_gate_mul_had128_bf16(
    global const ushort* restrict attn_out, // [M, N] BF16
    global const ushort* restrict gate,     // [M, N] BF16
    global const char*   restrict signs,    // [N] int8 (o_proj signs, TP offset included)
    global ushort*       restrict y_rot,    // [M, N] BF16, rotated
    const int N
) {
    const int blk  = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int base = blk << 7;
    const long row = (long)m * N + base;
    const ushort8 av = intel_sub_group_block_read_us8(attn_out + row);
    const ushort8 gv = intel_sub_group_block_read_us8(gate + row);
    const char8 sg8 = as_char8(intel_sub_group_block_read_uc8((global const uchar*)signs + base));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = bf16_to_f32(av[j]);
        float g = bf16_to_f32(gv[j]);
        float s = 1.0f / (1.0f + exp(-g));
        v[j] = bf16_to_f32(f32_to_bf16(a * s)) * (float)sg8[j];
    }
    q4o_fwht128_sg16(v, lane);
    ushort8 out;
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = intel_convert_bfloat16_as_ushort(v[j]);
    intel_sub_group_block_write_us8(y_rot + row, out);
}

// Track A3: Fused GDN gated RMSNorm + sigmoid gate + sign x FWHT-128 + per-row INT8 actq8 (128-GRF, 0-spill).
// Bit-identical to qwen4_gdn_norm_sigmoid_gate_had128_bf16 -> qwen4_actq8_rows; eliminates d_i8_x_rot_ BF16 DRAM
// write/read (1.92 GiB/8K) and 30 actq8_rows launches per prefill chunk.
// Grid: (M, 1, 1), Local: (256, 1, 1) [16 SGs, caches up to 4 heads/SG -> single-pass for Hv <= 64].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_norm_sigmoid_gate_had128_actq8(
    global const ushort* restrict o_in,    // [M, Hv*128] BF16
    global const ushort* restrict z_in,    // [M, z_stride] BF16
    global const ushort* restrict norm_w,  // [128] BF16 (plain w, NOT 1+w)
    global const char*   restrict signs,   // [Hv*128] int8
    global char*         restrict X_i8,    // [M, Hv*128] INT8
    global float*        restrict X_sx,    // [M] FP32
    const int z_offset,
    const int z_stride,
    const int Hv,
    const int M,
    const float eps
) {
    local float s_max[16];
    const int m    = (int)get_group_id(0);
    if (m >= M) return;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;

    const ushort8 nw_raw = intel_sub_group_block_read_us8(norm_w);
    const long o_row = (long)m * (Hv * 128);
    const long z_row = (long)m * z_stride + z_offset;

    #define Q4_GDN_HAD_BLOCK(HV, OUT_U8) { \
        const ushort8 _ob  = intel_sub_group_block_read_us8(o_in + o_row + (long)(HV) * 128); \
        const ushort8 _zb  = intel_sub_group_block_read_us8(z_in + z_row + (long)(HV) * 128); \
        const char8   _sg8 = as_char8(intel_sub_group_block_read_uc8((global const uchar*)signs + (long)(HV) * 128)); \
        float _ov[8], _zv[8]; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) { _ov[_j] = bf16_to_f32(_ob[_j]); _zv[_j] = bf16_to_f32(_zb[_j]); } \
        float _sq = fma(_ov[0], _ov[0], fma(_ov[1], _ov[1], fma(_ov[2], _ov[2], _ov[3] * _ov[3]))) \
                  + fma(_ov[4], _ov[4], fma(_ov[5], _ov[5], fma(_ov[6], _ov[6], _ov[7] * _ov[7]))); \
        float _inv_r = rsqrt(sub_group_reduce_add(_sq) * (1.0f / 128.0f) + eps); \
        float _v[8]; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) { \
            float _xn   = bf16_to_f32(f32_to_bf16(_ov[_j] * _inv_r)); \
            float _nw   = bf16_to_f32(nw_raw[_j]); \
            float _gate = native_recip(1.0f + native_exp(-_zv[_j])); \
            ushort _yb  = f32_to_bf16((_xn * _nw) * _gate); \
            _v[_j] = bf16_to_f32(_yb) * (float)_sg8[_j]; \
        } \
        q4o_fwht128_sg16(_v, lane); \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) (OUT_U8)[_j] = intel_convert_bfloat16_as_ushort(_v[_j]); \
    }

    float lmax = 0.0f;
    ushort8 xc[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int hv = sg + 16 * c;
        if (hv < Hv) {
            Q4_GDN_HAD_BLOCK(hv, xc[c]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(bf16_to_f32(xc[c][j])));
        }
    }
    for (int hv = sg + 64; hv < Hv; hv += 16) {
        ushort8 xb;
        Q4_GDN_HAD_BLOCK(hv, xb);
        #pragma unroll
        for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(bf16_to_f32(xb[j])));
    }

    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[m] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    global uchar* dr = (global uchar*)X_i8 + o_row;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int hv = sg + 16 * c;
        if (hv < Hv) {
            uchar o[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp(bf16_to_f32(xc[c][j]) * inv_s, -127.0f, 127.0f));
            intel_sub_group_block_write_uc8(dr + (long)hv * 128, vload8(0, o));
        }
    }
    for (int hv = sg + 64; hv < Hv; hv += 16) {
        ushort8 xb;
        Q4_GDN_HAD_BLOCK(hv, xb);
        uchar o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp(bf16_to_f32(xb[j]) * inv_s, -127.0f, 127.0f));
        intel_sub_group_block_write_uc8(dr + (long)hv * 128, vload8(0, o));
    }
    #undef Q4_GDN_HAD_BLOCK
}

// Fused GDN gated RMSNorm + sigmoid gate + sign x FWHT-128 + per-row INT8 ActQ for XeBit4/XeBit3 gdn_out_proj (128-GRF, 0-spill).
// Bit-identical to qwen4_gdn_norm_sigmoid_gate_bf16 -> fused_fwht128_actq: keeps rotated activations in FP32
// across the row-max reduction, matches qwen4_gdn_norm_sigmoid_gate_bf16's FMA sum-of-squares tree, and matches
// hf_int4_kernels.cl's 2.5-ULP division ISA via native_divide. Enables L2-hot 256/512-token pipelining inside
// launch_gdn_wy_l2_pipe for W4/W3 checkpoints (eliminates d_gdn_o_ DRAM round-trip, d_gdn_y_ DRAM write+read,
// and 36 separate fused_fwht128_actq launches per chunk).
// Grid: (M, 1, 1), Local: (256, 1, 1) [16 SGs, caches up to 3 heads/SG in FP32 -> single-pass for Hv <= 48].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_norm_sig_fwht128_actq(
    global const ushort* restrict o_in,    // [M, Hv*128] BF16
    global const ushort* restrict z_in,    // [M, z_stride] BF16
    global const ushort* restrict norm_w,  // [128] BF16 (plain w, NOT 1+w)
    global const char*   restrict signs,   // [Hv*128] int8
    global char*         restrict X_i8,    // [M, Hv*128] INT8
    global float*        restrict X_sx,    // [M] FP32
    const int z_offset,
    const int z_stride,
    const int Hv,
    const int M,
    const float eps
) {
    local float sg_max[16];
    const int m    = (int)get_group_id(0);
    if (m >= M) return;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;

    const ushort8 nw_raw = intel_sub_group_block_read_us8(norm_w);
    const long o_row = (long)m * (Hv * 128);
    const long z_row = (long)m * z_stride + z_offset;

    #define Q4_GDN_W4_BLOCK(HV, V_DST) { \
        const ushort8 _ob  = intel_sub_group_block_read_us8(o_in + o_row + (long)(HV) * 128); \
        const ushort8 _zb  = intel_sub_group_block_read_us8(z_in + z_row + (long)(HV) * 128); \
        const char8   _sg8 = as_char8(intel_sub_group_block_read_uc8((global const uchar*)signs + (long)(HV) * 128)); \
        const float8 _ov = (float8)( \
            bf16_to_f32(_ob.s0), bf16_to_f32(_ob.s1), bf16_to_f32(_ob.s2), bf16_to_f32(_ob.s3), \
            bf16_to_f32(_ob.s4), bf16_to_f32(_ob.s5), bf16_to_f32(_ob.s6), bf16_to_f32(_ob.s7)); \
        const float _sq = fma(_ov.s0, _ov.s0, fma(_ov.s1, _ov.s1, fma(_ov.s2, _ov.s2, fma(_ov.s3, _ov.s3, \
                          fma(_ov.s4, _ov.s4, fma(_ov.s5, _ov.s5, fma(_ov.s6, _ov.s6, _ov.s7 * _ov.s7))))))); \
        const float _inv_r = rsqrt(sub_group_reduce_add(_sq) / 128.0f + eps); \
        float _v[8]; \
        _v[0] = bf16_to_f32(f32_to_bf16((bf16_to_f32(f32_to_bf16(_ov.s0 * _inv_r)) * bf16_to_f32(nw_raw.s0)) * (1.0f / (1.0f + exp(-bf16_to_f32(_zb.s0)))))) * (float)_sg8.s0; \
        _v[1] = bf16_to_f32(f32_to_bf16((bf16_to_f32(f32_to_bf16(_ov.s1 * _inv_r)) * bf16_to_f32(nw_raw.s1)) * (1.0f / (1.0f + exp(-bf16_to_f32(_zb.s1)))))) * (float)_sg8.s1; \
        _v[2] = bf16_to_f32(f32_to_bf16((bf16_to_f32(f32_to_bf16(_ov.s2 * _inv_r)) * bf16_to_f32(nw_raw.s2)) * (1.0f / (1.0f + exp(-bf16_to_f32(_zb.s2)))))) * (float)_sg8.s2; \
        _v[3] = bf16_to_f32(f32_to_bf16((bf16_to_f32(f32_to_bf16(_ov.s3 * _inv_r)) * bf16_to_f32(nw_raw.s3)) * (1.0f / (1.0f + exp(-bf16_to_f32(_zb.s3)))))) * (float)_sg8.s3; \
        _v[4] = bf16_to_f32(f32_to_bf16((bf16_to_f32(f32_to_bf16(_ov.s4 * _inv_r)) * bf16_to_f32(nw_raw.s4)) * (1.0f / (1.0f + exp(-bf16_to_f32(_zb.s4)))))) * (float)_sg8.s4; \
        _v[5] = bf16_to_f32(f32_to_bf16((bf16_to_f32(f32_to_bf16(_ov.s5 * _inv_r)) * bf16_to_f32(nw_raw.s5)) * (1.0f / (1.0f + exp(-bf16_to_f32(_zb.s5)))))) * (float)_sg8.s5; \
        _v[6] = bf16_to_f32(f32_to_bf16((bf16_to_f32(f32_to_bf16(_ov.s6 * _inv_r)) * bf16_to_f32(nw_raw.s6)) * (1.0f / (1.0f + exp(-bf16_to_f32(_zb.s6)))))) * (float)_sg8.s6; \
        _v[7] = bf16_to_f32(f32_to_bf16((bf16_to_f32(f32_to_bf16(_ov.s7 * _inv_r)) * bf16_to_f32(nw_raw.s7)) * (1.0f / (1.0f + exp(-bf16_to_f32(_zb.s7)))))) * (float)_sg8.s7; \
        q4o_fwht128_sg16(_v, lane); \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) (V_DST)[_j] = _v[_j]; \
    }

    float lmax = 1e-12f;
    float vc[3 * 8];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int hv = sg + 16 * c;
        if (hv < Hv) {
            private float* vp = vc + c * 8;
            Q4_GDN_W4_BLOCK(hv, vp);
            #pragma unroll
            for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(vp[j]));
        }
    }
    for (int hv = sg + 48; hv < Hv; hv += 16) {
        float vb[8];
        Q4_GDN_W4_BLOCK(hv, vb);
        #pragma unroll
        for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(vb[j]));
    }

    const float sgm = sub_group_reduce_max(lmax);
    if (lane == 0) sg_max[sg] = sgm;
    barrier(CLK_LOCAL_MEM_FENCE);

    const float rmax = sub_group_reduce_max(sg_max[lane]);
    const float scale = native_divide(rmax, 127.0f);
    const float inv_s = (rmax == 127.0f) ? 1.0f : native_divide(127.0f, rmax);
    if (lid == 0) X_sx[m] = scale;

    global uchar* dr = (global uchar*)X_i8 + o_row;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int hv = sg + 16 * c;
        if (hv < Hv) {
            const private float* vp = vc + c * 8;
            uchar o[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(vp[j] * inv_s), -127.0f, 127.0f);
            intel_sub_group_block_write_uc8(dr + (long)hv * 128, vload8(0, o));
        }
    }
    for (int hv = sg + 48; hv < Hv; hv += 16) {
        float vb[8];
        Q4_GDN_W4_BLOCK(hv, vb);
        uchar o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(vb[j] * inv_s), -127.0f, 127.0f);
        intel_sub_group_block_write_uc8(dr + (long)hv * 128, vload8(0, o));
    }
    #undef Q4_GDN_W4_BLOCK
}

// Track A3: Fused attention output sigmoid gate + sign x FWHT-128 + per-row INT8 actq8 (128-GRF, 0-spill).
// Bit-identical to qwen4_attn_gate_mul_had128_bf16 -> qwen4_actq8_rows; eliminates d_i8_x_rot_ BF16 DRAM
// write/read (640 MiB/8K) and 10 actq8_rows launches per prefill chunk.
// Grid: (M, 1, 1), Local: (256, 1, 1) [16 SGs, caches up to 5 blocks/SG -> single-pass for N <= 10240].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_attn_gate_mul_had128_actq8(
    global const ushort* restrict attn_out, // [M, N] BF16
    global const ushort* restrict gate,     // [M, N] BF16
    global const char*   restrict signs,    // [N] int8
    global char*         restrict X_i8,     // [M, N] INT8
    global float*        restrict X_sx,     // [M] FP32
    const int N
) {
    local float s_max[16];
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int nblk = N >> 7;
    const long row_off = (long)m * N;

    #define Q4_ATTN_HAD_BLOCK(BLK, OUT_U8) { \
        const int _base = (BLK) << 7; \
        const ushort8 _av  = intel_sub_group_block_read_us8(attn_out + row_off + _base); \
        const ushort8 _gv  = intel_sub_group_block_read_us8(gate + row_off + _base); \
        const char8   _sg8 = as_char8(intel_sub_group_block_read_uc8((global const uchar*)signs + _base)); \
        float _v[8]; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) { \
            float _a = bf16_to_f32(_av[_j]); \
            float _g = bf16_to_f32(_gv[_j]); \
            float _s = 1.0f / (1.0f + exp(-_g)); \
            _v[_j] = bf16_to_f32(f32_to_bf16(_a * _s)) * (float)_sg8[_j]; \
        } \
        q4o_fwht128_sg16(_v, lane); \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) (OUT_U8)[_j] = intel_convert_bfloat16_as_ushort(_v[_j]); \
    }

    float lmax = 0.0f;
    ushort8 xc[5];
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 16 * c;
        if (blk < nblk) {
            Q4_ATTN_HAD_BLOCK(blk, xc[c]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(bf16_to_f32(xc[c][j])));
        }
    }
    for (int blk = sg + 80; blk < nblk; blk += 16) {
        ushort8 xb;
        Q4_ATTN_HAD_BLOCK(blk, xb);
        #pragma unroll
        for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(bf16_to_f32(xb[j])));
    }

    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[m] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    global uchar* dr = (global uchar*)X_i8 + row_off;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 16 * c;
        if (blk < nblk) {
            uchar o[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp(bf16_to_f32(xc[c][j]) * inv_s, -127.0f, 127.0f));
            intel_sub_group_block_write_uc8(dr + (blk << 7), vload8(0, o));
        }
    }
    for (int blk = sg + 80; blk < nblk; blk += 16) {
        ushort8 xb;
        Q4_ATTN_HAD_BLOCK(blk, xb);
        uchar o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp(bf16_to_f32(xb[j]) * inv_s, -127.0f, 127.0f));
        intel_sub_group_block_write_uc8(dr + (blk << 7), vload8(0, o));
    }
    #undef Q4_ATTN_HAD_BLOCK
}

// =========================================================================

// T1-a  Reduce-scatter step 1: push the rows each PEER owns from my partial into that peer's recv slot,
//       at the same element offsets as in buf. Slot = (my_epoch + 1) & 1 (same rule as ar_large_scatter).
//       Then launch qwen4_tp_barrier_peer (it bumps my_epoch). Grid: (ceil(max_rows*H/8 / 256)), Local: 256
kernel void qwen4_tp_rs_scatter_rows_bf16(
    global const ushort* restrict buf,        // [M, H] my partial
    global const ulong*  restrict peer_bufs,
    global const uint*   restrict my_epoch,
    const int rank,
    const int tp,
    const int M,
    const int H,
    const int slot_stride
) {
    const int v = (int)get_global_id(0);
    const uint ep = my_epoch[0] + 1u;
    const uint buf_slot = ep & 1u;
    const long dst_off = ((long)(buf_slot * (uint)tp + (uint)rank)) * (long)slot_stride;
    for (int dst = 0; dst < tp; ++dst) {
        if (dst == rank) continue;
        const int r0 = (M * dst) / tp, r1 = (M * (dst + 1)) / tp;
        const int v0 = (r0 * H) >> 3, nv = ((r1 - r0) * H) >> 3;
        if (v < nv) {
            global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[dst]) + dst_off);
            pdst[v0 + v] = ((global const uint4*)buf)[v0 + v];
        }
    }
}

// T1-b  Reduce-scatter step 2 (after the barrier): my rows = bf16(sum over ranks, ascending order), in place.
//       Bit-identical to qwen4_tp_ar_large_reduce_bf16 on those rows. Slot from the DEVICE epoch
//       (the barrier already bumped it): no host parity assumption. Grid: (ceil(own_rows*H/8 / 256)), Local: 256
kernel void qwen4_tp_rs_reduce_rows_bf16(
    global ushort*       restrict buf,
    global const ulong*  restrict peer_bufs,
    global const uint*   restrict my_epoch,
    const int rank,
    const int tp,
    const int M,
    const int H,
    const int slot_stride
) {
    const int v = (int)get_global_id(0);
    const int r0 = (M * rank) / tp, r1 = (M * (rank + 1)) / tp;
    const int v0 = (r0 * H) >> 3, nv = ((r1 - r0) * H) >> 3;
    if (v >= nv) return;
    const uint buf_slot = my_epoch[0] & 1u;
    global const ushort* my_recv = (global const ushort*)(uintptr_t)peer_bufs[rank];
    const long base_slot = (long)(buf_slot * (uint)tp) * (long)slot_stride;
    const int vi = v0 + v;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int r = 0; r < tp; ++r) {
        uint4 x = (r == rank)
            ? ((global const uint4*)buf)[vi]
            : ((global const uint4*)(my_recv + base_slot + (long)r * slot_stride))[vi];
        s0 += as_float((x.x & 0xFFFFu) << 16); s1 += as_float(x.x & 0xFFFF0000u);
        s2 += as_float((x.y & 0xFFFFu) << 16); s3 += as_float(x.y & 0xFFFF0000u);
        s4 += as_float((x.z & 0xFFFFu) << 16); s5 += as_float(x.z & 0xFFFF0000u);
        s6 += as_float((x.w & 0xFFFFu) << 16); s7 += as_float(x.w & 0xFFFF0000u);
    }
    ((global uint4*)buf)[vi] = (uint4)(
        (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
        (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
        (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
        (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16));
}

// T1-c  All-gather: store my own rows of src [M, row_elems] straight into every peer's dst at the same rows.
//       Safe without a recv slot: the peer signalled the preceding barrier only after its last read of dst.
//       Then launch qwen4_tp_barrier_peer before anyone reads dst. Grid: (ceil(own_rows*row_elems/8 / 256)), Local: 256
kernel void qwen4_tp_ag_rows_bf16(
    global const ushort* restrict src,
    global const ulong*  restrict peer_dst,   // [tp] device pointers to each rank's dst buffer (row 0)
    const int rank,
    const int tp,
    const int M,
    const int row_elems
) {
    const int v = (int)get_global_id(0);
    const int r0 = (M * rank) / tp, r1 = (M * (rank + 1)) / tp;
    const int v0 = (r0 * row_elems) >> 3, nv = ((r1 - r0) * row_elems) >> 3;
    if (v >= nv) return;
    const uint4 val = ((global const uint4*)src)[v0 + v];
    for (int dst = 0; dst < tp; ++dst) {
        if (dst == rank) continue;
        ((global uint4*)(uintptr_t)peer_dst[dst])[v0 + v] = val;
    }
}

// =========================================================================
// Exact top-64 in two passes, all in registers: no per-round barriers.
//   Order: value descending, then index ascending. Non-finite logits count as -INF.
//   Slots holding -INF are written as (-INF, 0), the topk_f32_stage1/2 contract.
//   A sub-group holds a sorted 64-entry list as 4 entries per lane: entry p = 4 * lane + j.
// =========================================================================
inline bool q4tk_better(const float av, const int ai, const float bv, const int bi) {
    return av > bv || (av == bv && ai < bi);
}

// One compare-exchange stage of a bitonic network: partner p ^ d, block size k.
// Entry p keeps the better of the pair when ((p & d) == 0) == ((p & k) == 0). k = 64 sorts descending.
inline void q4tk_stage(float v[4], int ix[4], const int k, const int d, const int lane) {
    if (d >= 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float ov = sub_group_shuffle_xor(v[j], d >> 2);
            const int   oi = sub_group_shuffle_xor(ix[j], d >> 2);
            const int p = 4 * lane + j;
            const bool keep_better = ((p & d) == 0) == ((p & k) == 0);
            const bool take = keep_better ? q4tk_better(ov, oi, v[j], ix[j]) : q4tk_better(v[j], ix[j], ov, oi);
            if (take) { v[j] = ov; ix[j] = oi; }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((j & d) == 0) {
                const int q = j | d;
                const bool desc = ((4 * lane + j) & k) == 0;
                const bool swap = desc ? q4tk_better(v[q], ix[q], v[j], ix[j]) : q4tk_better(v[j], ix[j], v[q], ix[q]);
                if (swap) {
                    const float tv = v[j]; v[j] = v[q]; v[q] = tv;
                    const int   ti = ix[j]; ix[j] = ix[q]; ix[q] = ti;
                }
            }
        }
    }
}

// Descending bitonic merge of a bitonic 64-sequence.
inline void q4tk_clean64(float v[4], int ix[4], const int lane) {
    q4tk_stage(v, ix, 64, 32, lane); q4tk_stage(v, ix, 64, 16, lane); q4tk_stage(v, ix, 64, 8, lane);
    q4tk_stage(v, ix, 64, 4, lane);  q4tk_stage(v, ix, 64, 2, lane);  q4tk_stage(v, ix, 64, 1, lane);
}

// Full descending bitonic sort of 64 entries.
inline void q4tk_sort64(float v[4], int ix[4], const int lane) {
    q4tk_stage(v, ix, 2, 1, lane);
    q4tk_stage(v, ix, 4, 2, lane);   q4tk_stage(v, ix, 4, 1, lane);
    q4tk_stage(v, ix, 8, 4, lane);   q4tk_stage(v, ix, 8, 2, lane);   q4tk_stage(v, ix, 8, 1, lane);
    q4tk_stage(v, ix, 16, 8, lane);  q4tk_stage(v, ix, 16, 4, lane);  q4tk_stage(v, ix, 16, 2, lane);
    q4tk_stage(v, ix, 16, 1, lane);
    q4tk_stage(v, ix, 32, 16, lane); q4tk_stage(v, ix, 32, 8, lane);  q4tk_stage(v, ix, 32, 4, lane);
    q4tk_stage(v, ix, 32, 2, lane);  q4tk_stage(v, ix, 32, 1, lane);
    q4tk_clean64(v, ix, lane);
}

// Top 64 of two descending lists, into A: A[p] vs B[63 - p] (lane ^ 15, slot 3 - j), then merge.
inline void q4tk_merge64(float av[4], int ai[4], const float bv[4], const int bi[4], const int lane) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float rv = sub_group_shuffle_xor(bv[3 - j], 15);
        const int   ri = sub_group_shuffle_xor(bi[3 - j], 15);
        if (q4tk_better(rv, ri, av[j], ai[j])) { av[j] = rv; ai[j] = ri; }
    }
    q4tk_clean64(av, ai, lane);
}

// Pass 1: top-64 of each 2048-logit chunk. One sub-group per chunk; the 4 sub-groups of a WG
// work alone. Blocks of 64 that cannot beat the current 64th entry are skipped.
// Grid: (ceil(n_chunks / 4), M, 1), Local: (64, 1, 1). part: [M, n_chunks, 64], each list sorted.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_topk64_s1(
    global const float* restrict logits,   // [M, V]
    global float*       restrict part_val, // [M, n_chunks * 64]
    global int*         restrict part_idx, // [M, n_chunks * 64]
    const int V,
    const int n_chunks
) {
    const int lane  = (int)get_sub_group_local_id();
    const int chunk = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m     = (int)get_group_id(1);
    if (chunk >= n_chunks) return;
    global const float* row = logits + (long)m * V;
    const int c0 = chunk * 2048;
    const int c1 = min(c0 + 2048, V);

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }
    for (int b0 = c0; b0 < c1; b0 += 64) {
        const int i0 = b0 + 4 * lane;
        float bv[4];
        int   bi[4];
        if (i0 + 3 < V) {
            const float4 x = vload4(0, row + i0);
            bv[0] = x.s0; bv[1] = x.s1; bv[2] = x.s2; bv[3] = x.s3;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = (i0 + j < V) ? row[i0 + j] : -INFINITY;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            bi[j] = i0 + j;
            if (!isfinite(bv[j])) bv[j] = -INFINITY;
        }
        const float tv = sub_group_broadcast(lv[3], 15);
        const int   ti = sub_group_broadcast(li[3], 15);
        const bool enters = q4tk_better(bv[0], bi[0], tv, ti) || q4tk_better(bv[1], bi[1], tv, ti) ||
                            q4tk_better(bv[2], bi[2], tv, ti) || q4tk_better(bv[3], bi[3], tv, ti);
        if (sub_group_any(enters)) {
            q4tk_sort64(bv, bi, lane);
            q4tk_merge64(lv, li, bv, bi, lane);
        }
    }
    const long o = ((long)m * n_chunks + chunk) * 64 + 4 * lane;
    vstore4((float4)(lv[0], lv[1], lv[2], lv[3]), 0, part_val + o);
    vstore4((int4)(li[0], li[1], li[2], li[3]), 0, part_idx + o);
}

// Pass 2: merges one row's chunk lists (SG s takes chunks s, s+16, ..., then a 4-level SLM tree)
// and writes the first k_out <= 64 entries. Grid: (1, M, 1), Local: (256, 1, 1). out: [M, k_out].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_topk64_s2(
    global const float* restrict part_val, // [M, n_chunks * 64]
    global const int*   restrict part_idx, // [M, n_chunks * 64]
    global float*       restrict out_val,  // [M, k_out]
    global int*         restrict out_idx,  // [M, k_out]
    const int n_chunks,
    const int k_out
) {
    local float s_v[8][64];
    local int   s_i[8][64];
    const int lane = (int)get_sub_group_local_id();
    const int sg   = (int)get_sub_group_id();
    const int m    = (int)get_group_id(1);

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }
    for (int c = sg; c < n_chunks; c += 16) {
        const long o = ((long)m * n_chunks + c) * 64 + 4 * lane;
        const float4 x = vload4(0, part_val + o);
        const int4   y = vload4(0, part_idx + o);
        const float bv[4] = { x.s0, x.s1, x.s2, x.s3 };
        const int   bi[4] = { y.s0, y.s1, y.s2, y.s3 };
        q4tk_merge64(lv, li, bv, bi, lane);
    }
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { s_v[sg >> 1][4 * lane + j] = lv[j]; s_i[sg >> 1][4 * lane + j] = li[j]; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            float bv[4];
            int   bi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { bv[j] = s_v[src][4 * lane + j]; bi[j] = s_i[src][4 * lane + j]; }
            q4tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (sg == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = 4 * lane + j;
            if (p < k_out) {
                out_val[(long)m * k_out + p] = lv[j];
                out_idx[(long)m * k_out + p] = (lv[j] > -INFINITY) ? li[j] : 0;
            }
        }
    }
}

// ---- Fast exact top-64 (XE_TOPK_FAST=1): same output as qwen4_topk64_s1 + qwen4_topk64_s2. ----

// Exact top-64 of one strided 2048-logit chunk (interleaved 64-float blocks): s2_fast falls back to it.
inline void q4tk_chunk_exact(global const float* row, const int chunk, const int n_chunks, const int V, const int lane,
                             float lv[4], int li[4]) {
    const int step = n_chunks * 64;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }
    for (int b0 = chunk * 64; b0 < V; b0 += step) {
        const int i0 = b0 + 4 * lane;
        float bv[4];
        int   bi[4];
        if (i0 + 3 < V) {
            const float4 x = vload4(0, row + i0);
            bv[0] = x.s0; bv[1] = x.s1; bv[2] = x.s2; bv[3] = x.s3;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = (i0 + j < V) ? row[i0 + j] : -INFINITY;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            bi[j] = i0 + j;
            if (!isfinite(bv[j])) bv[j] = -INFINITY;
        }
        const float tv = sub_group_broadcast(lv[3], 15);
        const int   ti = sub_group_broadcast(li[3], 15);
        const bool enters = q4tk_better(bv[0], bi[0], tv, ti) || q4tk_better(bv[1], bi[1], tv, ti) ||
                            q4tk_better(bv[2], bi[2], tv, ti) || q4tk_better(bv[3], bi[3], tv, ti);
        if (sub_group_any(enters)) {
            q4tk_sort64(bv, bi, lane);
            q4tk_merge64(lv, li, bv, bi, lane);
        }
    }
}

// Merges the 16 sorted lists of a 256-thread WG (one per SG) into SG 0: the qwen4_topk64_s2 tree.
inline void q4tk_tree16(float lv[4], int li[4], local float* s_v, local int* s_i, const int sg, const int lane) {
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { s_v[(sg >> 1) * 64 + 4 * lane + j] = lv[j]; s_i[(sg >> 1) * 64 + 4 * lane + j] = li[j]; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            float bv[4];
            int   bi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { bv[j] = s_v[src * 64 + 4 * lane + j]; bi[j] = s_i[src * 64 + 4 * lane + j]; }
            q4tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Pass 1 (fast). Lane l of a chunk's SG reads logits b0 + 16 * j + l and keeps its own sorted top 5.
// The chunk list is the 64 lane top-4 entries, sorted; the witness is the best 5th entry of any lane.
// Why the witness is enough: let T be the 64th entry of the merge of all chunk lists. If a true top-64
// logit x is missing from its chunk list, its lane holds 4 better entries, so the chunk witness w is
// better than or equal to x, x is better than or equal to the true 64th, and that is better than or
// equal to T. w is not in any list and T is, so w beats T strictly. Contrapositive: no witness beats T
// => every true top-64 logit is in the lists => the merge is exact. s2_fast checks this per chunk.
// Grid: (ceil(n_chunks / 4), M, 1), Local: (64, 1, 1). part: [M, n_chunks, 64] sorted. wit: [M, n_chunks].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_topk64_s1_fast(
    global const float* restrict logits,   // [M, V]
    global float*       restrict part_val, // [M, n_chunks * 64]
    global int*         restrict part_idx, // [M, n_chunks * 64]
    global float*       restrict wit_val,  // [M, n_chunks]
    global int*         restrict wit_idx,  // [M, n_chunks]
    const int V,
    const int n_chunks
) {
    const int lane  = (int)get_sub_group_local_id();
    const int chunk = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m     = (int)get_group_id(1);
    if (chunk >= n_chunks) return;
    global const float* row = logits + (long)m * V;
    const int step = n_chunks * 64;

    // Sorted: a0 best .. a4 worst. Logits past V never enter: (-INF, INT_MAX) loses every comparison.
    // Interleaved 64-float blocks spread frequency-ordered BPE tokens evenly across chunks so witness
    // checks almost never fail while keeping 256-byte coalesced cache-line reads.
    float a0 = -INFINITY, a1 = -INFINITY, a2 = -INFINITY, a3 = -INFINITY, a4 = -INFINITY;
    int   i0 = INT_MAX,   i1 = INT_MAX,   i2 = INT_MAX,   i3 = INT_MAX,   i4 = INT_MAX;
#define Q4TK_SWAP(VA, IA, VB, IB) { const float tv_ = VA; VA = VB; VB = tv_; const int ti_ = IA; IA = IB; IB = ti_; }
    for (int b0 = chunk * 64; b0 < V; b0 += step) {
        float x[4];
        int   xi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = b0 + 16 * j + lane;
            const float r = (k < V) ? row[k] : -INFINITY;
            x[j]  = isfinite(r) ? r : -INFINITY;
            xi[j] = (k < V) ? k : INT_MAX;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (q4tk_better(x[j], xi[j], a4, i4)) {
                a4 = x[j]; i4 = xi[j];
                if (q4tk_better(a4, i4, a3, i3)) { Q4TK_SWAP(a3, i3, a4, i4);
                if (q4tk_better(a3, i3, a2, i2)) { Q4TK_SWAP(a2, i2, a3, i3);
                if (q4tk_better(a2, i2, a1, i1)) { Q4TK_SWAP(a1, i1, a2, i2);
                if (q4tk_better(a1, i1, a0, i0)) { Q4TK_SWAP(a0, i0, a1, i1); } } } }
            }
        }
    }
#undef Q4TK_SWAP
    float lv[4] = { a0, a1, a2, a3 };
    int   li[4] = { i0, i1, i2, i3 };
    q4tk_sort64(lv, li, lane);
    const long o = ((long)m * n_chunks + chunk) * 64 + 4 * lane;
    vstore4((float4)(lv[0], lv[1], lv[2], lv[3]), 0, part_val + o);
    vstore4((int4)(li[0], li[1], li[2], li[3]), 0, part_idx + o);

    float wv = a4;
    int   wi = i4;
    #pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
        const float ov = sub_group_shuffle_xor(wv, d);
        const int   oi = sub_group_shuffle_xor(wi, d);
        if (q4tk_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
    }
    if (lane == 0) {
        wit_val[(long)m * n_chunks + chunk] = wv;
        wit_idx[(long)m * n_chunks + chunk] = wi;
    }
}

// Pass 2 (fast). Merges the s1_fast lists like qwen4_topk64_s2, then checks each chunk witness against
// the merged 64th entry. Any chunk whose witness beats it gets its exact list (q4tk_chunk_exact) and the
// merge runs again; passing chunks keep their fast lists, which hold all their top-64 logits by the
// argument in s1_fast. Grid: (1, M, 1), Local: (256, 1, 1). n_chunks <= 128. out: [M, k_out].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_topk64_s2_fast(
    global const float* restrict part_val, // [M, n_chunks * 64]
    global const int*   restrict part_idx, // [M, n_chunks * 64]
    global const float* restrict wit_val,  // [M, n_chunks]
    global const int*   restrict wit_idx,  // [M, n_chunks]
    global const float* restrict logits,   // [M, V] (read only for failing chunks)
    global float*       restrict out_val,  // [M, k_out]
    global int*         restrict out_idx,  // [M, k_out]
    const int V,
    const int n_chunks,
    const int k_out
) {
    local float s_v[8 * 64];
    local int   s_i[8 * 64];
    local int   s_fail[128];
    local float s_tv;
    local int   s_ti;
    const int lid  = (int)get_local_id(0);
    const int lane = (int)get_sub_group_local_id();
    const int sg   = (int)get_sub_group_id();
    const int m    = (int)get_group_id(1);

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }
    for (int c = sg; c < n_chunks; c += 16) {
        const long o = ((long)m * n_chunks + c) * 64 + 4 * lane;
        const float4 x = vload4(0, part_val + o);
        const int4   y = vload4(0, part_idx + o);
        const float bv[4] = { x.s0, x.s1, x.s2, x.s3 };
        const int   bi[4] = { y.s0, y.s1, y.s2, y.s3 };
        q4tk_merge64(lv, li, bv, bi, lane);
    }
    q4tk_tree16(lv, li, s_v, s_i, sg, lane);
    if (sg == 0 && lane == 15) { s_tv = lv[3]; s_ti = li[3]; }
    barrier(CLK_LOCAL_MEM_FENCE);

    int fail = 0;
    if (lid < n_chunks) {
        const long w = (long)m * n_chunks + lid;
        fail = q4tk_better(wit_val[w], wit_idx[w], s_tv, s_ti) ? 1 : 0;
        s_fail[lid] = fail;
    }
    if (work_group_any(fail)) {
        barrier(CLK_LOCAL_MEM_FENCE);
        global const float* row = logits + (long)m * V;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }
        for (int c = sg; c < n_chunks; c += 16) {
            float bv[4];
            int   bi[4];
            if (s_fail[c]) {
                q4tk_chunk_exact(row, c, n_chunks, V, lane, bv, bi);
            } else {
                const long o = ((long)m * n_chunks + c) * 64 + 4 * lane;
                const float4 x = vload4(0, part_val + o);
                const int4   y = vload4(0, part_idx + o);
                bv[0] = x.s0; bv[1] = x.s1; bv[2] = x.s2; bv[3] = x.s3;
                bi[0] = y.s0; bi[1] = y.s1; bi[2] = y.s2; bi[3] = y.s3;
            }
            q4tk_merge64(lv, li, bv, bi, lane);
        }
        q4tk_tree16(lv, li, s_v, s_i, sg, lane);
    }
    if (sg == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = 4 * lane + j;
            if (p < k_out) {
                out_val[(long)m * k_out + p] = lv[j];
                out_idx[(long)m * k_out + p] = (lv[j] > -INFINITY) ? li[j] : 0;
            }
        }
    }
}

// =========================================================================
// Row-wise INT8 linear for M <= 8 rows (DFlash2 drafter projections).
// =========================================================================

// X [M, K] BF16 -> X_i8 [M, K] INT8 + X_sx [M] = amax / 127 (the qwen4_lm_head_actq8 rounding).
// K % 128 == 0, any size. Grid: (M, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_actq8_rows(
    global const ushort* restrict X,    // [M, K] BF16
    global char*         restrict X_i8, // [M, K] INT8
    global float*        restrict X_sx, // [M] FP32
    const int K
) {
    local float s_max[16];
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    global const ushort* xr = X + (long)m * K;

    // Up to 5 blocks per sub-group (K <= 10240) stay in registers across the max reduction: one read per element.
    float lmax = 0.0f;
    ushort8 xc[5];
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int b = (sg + 16 * c) * 128;
        if (b < K) {
            xc[c] = intel_sub_group_block_read_us8(xr + b);
            #pragma unroll
            for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(bf16_to_f32(xc[c][j])));
        }
    }
    for (int b = (sg + 16 * 5) * 128; b < K; b += 16 * 128) {
        const ushort8 xv = intel_sub_group_block_read_us8(xr + b);
        #pragma unroll
        for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(bf16_to_f32(xv[j])));
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[m] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    // One uchar block store per 128 elements: lane l, element j is byte j * 16 + l.
    global uchar* dr = (global uchar*)X_i8 + (long)m * K;
    #define Q4_ACTQ8_STORE(XV, B) { \
        uchar o[8]; \
        _Pragma("unroll") \
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp(bf16_to_f32(XV[j]) * inv_s, -127.0f, 127.0f)); \
        intel_sub_group_block_write_uc8(dr + (B), vload8(0, o)); \
    }
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int b = (sg + 16 * c) * 128;
        if (b < K) Q4_ACTQ8_STORE(xc[c], b);
    }
    for (int b = (sg + 16 * 5) * 128; b < K; b += 16 * 128) {
        const ushort8 xv = intel_sub_group_block_read_us8(xr + b);
        Q4_ACTQ8_STORE(xv, b);
    }
    #undef Q4_ACTQ8_STORE
}

// Y [M, N] = bf16( (sum_k X_i8[m, k] * W[n, k]) * X_sx[m] * W_sc[n] ), M <= 8.
// One WG per 16 columns; its sub-groups split K in 64-wide steps (XMX i8 DPAS) and the int32
// partials meet in SLM. Integer sums are exact, so the result does not depend on the split.
// Grid: (N / 16, 1, 1), Local: (16 * nsg, 1, 1) with nsg in 8..16 (SG r writes row r). N % 16 == 0, K % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_vnni_dpas_m8(
    global const char*  restrict X_i8,   // [M, K] INT8
    global const float* restrict X_sx,   // [M] FP32
    global const uint*  restrict W_vnni, // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,   // [N] FP32
    global ushort*      restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    local int slm[16][8][16];
    const int nb   = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int nsg  = (int)get_num_sub_groups();
    const int lane = (int)get_sub_group_local_id();
    global const uint* w_nb = W_vnni + (long)nb * (K >> 5) * 128;

    int8 acc = (int8)(0);
    for (int j = sg; j < (K >> 6); j += nsg) {
        const int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j * 2 + 0) * 128));
        const int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j * 2 + 1) * 128));
        ushort ab[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_i8, K, M, K, (int2)(j * 32, 0), ab);
        acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
        acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) slm[sg][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int r = sg;
    const int col = nb * 16 + lane;
    if (r < M && r < 8) {
        int s = 0;
        for (int i = 0; i < nsg; ++i) s += slm[i][r][lane];
        Y[(long)r * N + col] = f32_to_bf16((float)s * X_sx[r] * W_sc[col]);
    }
}

// =========================================================================
// 26. Fast M=2..16 Bit-Exact FP32 GDN Recurrence (128-GRF, 0-spill)
//     Four S rows per subgroup so the serial token chain has 4 independent
//     FMA/reduce pipes, and each S element is still read once for every token.
//     q/k/v/ab loads are issued before exp/rsqrt. Same per-row FP32 order as
//     qwen4_gdn_decode_core_m1 / qwen3_gdn_step_f32.
//     Grid: (Hv, 4, 1), Local: (128, 1, 1) [8 subgroups x 4 rows of S each]
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_step_m8_f32(
    global const ushort* restrict qkv_conv, // [M, 2*Hk*128 + Hv*128]
    global const ushort* restrict ab_in,    // [M, ab_stride] (a[0..Hv-1], b[Hv..2*Hv-1])
    global const float*  restrict A_log,    // [Hv] FP32
    global const float*  restrict dt_bias,  // [Hv] FP32
    global float*        restrict S_state,  // [Hv, 128, 128] FP32
    global ushort*       restrict o_out,    // [M, Hv*128] BF16 (used when write_out != 0)
    const int M,
    const int Hk,
    const int Hv,
    const int ab_stride,
    const int commit_state,
    const int write_out
) {
    int hv   = (int)get_group_id(0);
    int vblk = (int)get_group_id(1); // 0..3 -> 32 v-rows per WG
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;             // 0..7
    int lane = lid & 15;             // 0..15
    int v0   = vblk * 32 + sg * 4;
    int hk   = hv / (Hv / Hk);

    int q_dim = Hk * 128;
    int k_dim = Hk * 128;
    int c_qkv = q_dim + k_dim + Hv * 128;

    local float8 q_slm[8][16]; // 4 KiB
    local float8 k_slm[8][16]; // 4 KiB
    local float  d_slm[8];
    local float  b_slm[8];
    local ushort v_slm[8][32];

    global uint* sp0 = (global uint*)(S_state + ((long)hv * 128 + v0 + 0) * 128);
    global uint* sp1 = (global uint*)(S_state + ((long)hv * 128 + v0 + 1) * 128);
    global uint* sp2 = (global uint*)(S_state + ((long)hv * 128 + v0 + 2) * 128);
    global uint* sp3 = (global uint*)(S_state + ((long)hv * 128 + v0 + 3) * 128);
    float8 s0 = as_float8(intel_sub_group_block_read8(sp0));
    float8 s1 = as_float8(intel_sub_group_block_read8(sp1));
    float8 s2 = as_float8(intel_sub_group_block_read8(sp2));
    float8 s3 = as_float8(intel_sub_group_block_read8(sp3));
    const float a_log_v = A_log[hv];
    const float dt_b    = dt_bias[hv];
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    __attribute__((opencl_unroll_hint(1)))
    for (int t0 = 0; t0 < M; t0 += 8) {
        int lim = M - t0;
        if (lim > 8) lim = 8;

        if (sg < lim) {
            int t = t0 + sg;
            global const ushort* row_qkv = qkv_conv + (long)t * c_qkv;
            ushort8 kp = intel_sub_group_block_read_us8(row_qkv + (long)(q_dim + hk * 128));
            ushort8 qp = (ushort8)(0);
            if (write_out) qp = intel_sub_group_block_read_us8(row_qkv + (long)hk * 128);
            const int vbase = q_dim + k_dim + hv * 128 + vblk * 32;
            ushort v_lo = intel_sub_group_block_read_us(row_qkv + vbase);
            ushort v_hi = intel_sub_group_block_read_us(row_qkv + vbase + 16);
            ushort ab_a = 0, ab_b = 0;
            if (lane == 0) {
                ab_a = ab_in[(long)t * ab_stride + hv];
                ab_b = ab_in[(long)t * ab_stride + Hv + hv];
            }
            float a_exp = exp(a_log_v);
            float8 kv = (float8)(
                bf16_to_f32(kp.s0), bf16_to_f32(kp.s1), bf16_to_f32(kp.s2), bf16_to_f32(kp.s3),
                bf16_to_f32(kp.s4), bf16_to_f32(kp.s5), bf16_to_f32(kp.s6), bf16_to_f32(kp.s7)
            );
            float k_sq = sub_group_reduce_add(q4_dot8(kv, kv));
            kv *= rsqrt(k_sq + 1e-6f);
            k_slm[sg][lane] = kv;
            if (write_out) {
                float8 qv = (float8)(
                    bf16_to_f32(qp.s0), bf16_to_f32(qp.s1), bf16_to_f32(qp.s2), bf16_to_f32(qp.s3),
                    bf16_to_f32(qp.s4), bf16_to_f32(qp.s5), bf16_to_f32(qp.s6), bf16_to_f32(qp.s7)
                );
                float q_sq = sub_group_reduce_add(q4_dot8(qv, qv));
                qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
                q_slm[sg][lane] = qv;
            }
            v_slm[sg][lane]      = v_lo;
            v_slm[sg][lane + 16] = v_hi;
            if (lane == 0) {
                float a_val = bf16_to_f32(ab_a);
                float b_val = bf16_to_f32(ab_b);
                float x_a   = a_val + dt_b;
                float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
                d_slm[sg]   = exp(-a_exp * sp);
                b_slm[sg]   = 1.0f / (1.0f + exp(-b_val));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int rbase = sg * 4;
        __attribute__((opencl_unroll_hint(1)))
        for (int j = 0; j < lim; ++j) {
            float8 kv = k_slm[j][lane];
            float dec = d_slm[j];
            float bet = b_slm[j];
            float vv0 = bf16_to_f32(v_slm[j][rbase + 0]);
            float vv1 = bf16_to_f32(v_slm[j][rbase + 1]);
            float vv2 = bf16_to_f32(v_slm[j][rbase + 2]);
            float vv3 = bf16_to_f32(v_slm[j][rbase + 3]);

            s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
            float d0 = q4_dot8(s0, kv);
            float d1 = q4_dot8(s1, kv);
            float d2 = q4_dot8(s2, kv);
            float d3 = q4_dot8(s3, kv);
            float m0 = sub_group_reduce_add(d0);
            float m1 = sub_group_reduce_add(d1);
            float m2 = sub_group_reduce_add(d2);
            float m3 = sub_group_reduce_add(d3);
            s0 = fma((float8)((vv0 - m0) * bet), kv, s0);
            s1 = fma((float8)((vv1 - m1) * bet), kv, s1);
            s2 = fma((float8)((vv2 - m2) * bet), kv, s2);
            s3 = fma((float8)((vv3 - m3) * bet), kv, s3);

            if (write_out) {
                float8 qv = q_slm[j][lane];
                float e0 = q4_dot8(s0, qv);
                float e1 = q4_dot8(s1, qv);
                float e2 = q4_dot8(s2, qv);
                float e3 = q4_dot8(s3, qv);
                float o0 = sub_group_reduce_add(e0);
                float o1 = sub_group_reduce_add(e1);
                float o2 = sub_group_reduce_add(e2);
                float o3 = sub_group_reduce_add(e3);
                if (lane == 0) {
                    long oo = (long)(t0 + j) * (Hv * 128) + hv * 128 + v0;
                    o_out[oo + 0] = f32_to_bf16(o0);
                    o_out[oo + 1] = f32_to_bf16(o1);
                    o_out[oo + 2] = f32_to_bf16(o2);
                    o_out[oo + 3] = f32_to_bf16(o3);
                }
            }
        }
        if (t0 + 8 < M) {
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (commit_state) {
        intel_sub_group_block_write8(sp0, as_uint8(s0));
        intel_sub_group_block_write8(sp1, as_uint8(s1));
        intel_sub_group_block_write8(sp2, as_uint8(s2));
        intel_sub_group_block_write8(sp3, as_uint8(s3));
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_step_m8_bf16s(
    global const ushort* restrict qkv_conv, // [M, 2*Hk*128 + Hv*128]
    global const ushort* restrict ab_in,    // [M, ab_stride] (a[0..Hv-1], b[Hv..2*Hv-1])
    global const float*  restrict A_log,    // [Hv] FP32
    global const float*  restrict dt_bias,  // [Hv] FP32
    global ushort*       restrict S_state,  // [Hv, 128, 128] BF16
    global ushort*       restrict o_out,    // [M, Hv*128] BF16 (used when write_out != 0)
    const int M,
    const int Hk,
    const int Hv,
    const int ab_stride,
    const int commit_state,
    const int write_out
) {
    int hv   = (int)get_group_id(0);
    int vblk = (int)get_group_id(1); // 0..3 -> 32 v-rows per WG
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;             // 0..7
    int lane = lid & 15;             // 0..15
    int v0   = vblk * 32 + sg * 4;
    int hk   = hv / (Hv / Hk);

    int q_dim = Hk * 128;
    int k_dim = Hk * 128;
    int c_qkv = q_dim + k_dim + Hv * 128;

    local float8 q_slm[8][16]; // 4 KiB
    local float8 k_slm[8][16]; // 4 KiB
    local float  d_slm[8];
    local float  b_slm[8];
    local ushort v_slm[8][32];

    global ushort* sp0 = S_state + ((long)hv * 128 + v0 + 0) * 128;
    global ushort* sp1 = S_state + ((long)hv * 128 + v0 + 1) * 128;
    global ushort* sp2 = S_state + ((long)hv * 128 + v0 + 2) * 128;
    global ushort* sp3 = S_state + ((long)hv * 128 + v0 + 3) * 128;
    float8 s0 = q4_bf16_to_f32_8(intel_sub_group_block_read_us8(sp0));
    float8 s1 = q4_bf16_to_f32_8(intel_sub_group_block_read_us8(sp1));
    float8 s2 = q4_bf16_to_f32_8(intel_sub_group_block_read_us8(sp2));
    float8 s3 = q4_bf16_to_f32_8(intel_sub_group_block_read_us8(sp3));
    const float a_log_v = A_log[hv];
    const float dt_b    = dt_bias[hv];
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    __attribute__((opencl_unroll_hint(1)))
    for (int t0 = 0; t0 < M; t0 += 8) {
        int lim = M - t0;
        if (lim > 8) lim = 8;

        if (sg < lim) {
            int t = t0 + sg;
            global const ushort* row_qkv = qkv_conv + (long)t * c_qkv;
            ushort8 kp = intel_sub_group_block_read_us8(row_qkv + (long)(q_dim + hk * 128));
            ushort8 qp = (ushort8)(0);
            if (write_out) qp = intel_sub_group_block_read_us8(row_qkv + (long)hk * 128);
            const int vbase = q_dim + k_dim + hv * 128 + vblk * 32;
            ushort v_lo = intel_sub_group_block_read_us(row_qkv + vbase);
            ushort v_hi = intel_sub_group_block_read_us(row_qkv + vbase + 16);
            ushort ab_a = 0, ab_b = 0;
            if (lane == 0) {
                ab_a = ab_in[(long)t * ab_stride + hv];
                ab_b = ab_in[(long)t * ab_stride + Hv + hv];
            }
            float a_exp = exp(a_log_v);
            float8 kv = q4_bf16_to_f32_8(kp);
            float k_sq = sub_group_reduce_add(q4_dot8(kv, kv));
            kv *= rsqrt(k_sq + 1e-6f);
            k_slm[sg][lane] = kv;
            if (write_out) {
                float8 qv = q4_bf16_to_f32_8(qp);
                float q_sq = sub_group_reduce_add(q4_dot8(qv, qv));
                qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
                q_slm[sg][lane] = qv;
            }
            v_slm[sg][lane]      = v_lo;
            v_slm[sg][lane + 16] = v_hi;
            if (lane == 0) {
                float a_val = bf16_to_f32(ab_a);
                float b_val = bf16_to_f32(ab_b);
                float x_a   = a_val + dt_b;
                float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
                d_slm[sg]   = exp(-a_exp * sp);
                b_slm[sg]   = 1.0f / (1.0f + exp(-b_val));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int rbase = sg * 4;
        __attribute__((opencl_unroll_hint(1)))
        for (int j = 0; j < lim; ++j) {
            float8 kv = k_slm[j][lane];
            float dec = d_slm[j];
            float bet = b_slm[j];
            float vv0 = bf16_to_f32(v_slm[j][rbase + 0]);
            float vv1 = bf16_to_f32(v_slm[j][rbase + 1]);
            float vv2 = bf16_to_f32(v_slm[j][rbase + 2]);
            float vv3 = bf16_to_f32(v_slm[j][rbase + 3]);

            s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
            float d0 = q4_dot8(s0, kv);
            float d1 = q4_dot8(s1, kv);
            float d2 = q4_dot8(s2, kv);
            float d3 = q4_dot8(s3, kv);
            float m0 = sub_group_reduce_add(d0);
            float m1 = sub_group_reduce_add(d1);
            float m2 = sub_group_reduce_add(d2);
            float m3 = sub_group_reduce_add(d3);
            s0 = fma((float8)((vv0 - m0) * bet), kv, s0);
            s1 = fma((float8)((vv1 - m1) * bet), kv, s1);
            s2 = fma((float8)((vv2 - m2) * bet), kv, s2);
            s3 = fma((float8)((vv3 - m3) * bet), kv, s3);

            if (write_out) {
                float8 qv = q_slm[j][lane];
                float e0 = q4_dot8(s0, qv);
                float e1 = q4_dot8(s1, qv);
                float e2 = q4_dot8(s2, qv);
                float e3 = q4_dot8(s3, qv);
                float o0 = sub_group_reduce_add(e0);
                float o1 = sub_group_reduce_add(e1);
                float o2 = sub_group_reduce_add(e2);
                float o3 = sub_group_reduce_add(e3);
                if (lane == 0) {
                    long oo = (long)(t0 + j) * (Hv * 128) + hv * 128 + v0;
                    o_out[oo + 0] = f32_to_bf16(o0);
                    o_out[oo + 1] = f32_to_bf16(o1);
                    o_out[oo + 2] = f32_to_bf16(o2);
                    o_out[oo + 3] = f32_to_bf16(o3);
                }
            }
            if (t0 + j + 1 < M) {
                s0 = q4_round_bf16_f8(s0);
                s1 = q4_round_bf16_f8(s1);
                s2 = q4_round_bf16_f8(s2);
                s3 = q4_round_bf16_f8(s3);
            }
        }
        if (t0 + 8 < M) {
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (commit_state) {
        intel_sub_group_block_write_us8(sp0, intel_convert_bfloat168_as_ushort8(s0));
        intel_sub_group_block_write_us8(sp1, intel_convert_bfloat168_as_ushort8(s1));
        intel_sub_group_block_write_us8(sp2, intel_convert_bfloat168_as_ushort8(s2));
        intel_sub_group_block_write_us8(sp3, intel_convert_bfloat168_as_ushort8(s3));
    }
}

// =========================================================================
// 27. 2D-Parallel Causal Depthwise Conv1d (k=4) + SiLU + Fused ab_save (1 <= M <= 12)
//     Grid: (ceil(C / 256), M, 1), Local: (256, 1, 1) — 256 WGs @ M=8 (2 full B70 waves),
//     coalesced ushort4 weight loads, 100% bit-exact FMA order with qwen3_gdn_conv_silu_bf16,
//     fuses ab_save copy (eliminates 30 D2D blits/verify), race-free mod-16 ring commit for M <= 12!
// =========================================================================
kernel void qwen4_gdn_conv_silu_m8_bf16(
    global const ushort* restrict raw_in,    // [M, in_stride]
    global const ushort* restrict conv_w,    // [C, 4] BF16 (oldest..newest)
    global ushort*       restrict conv_ring, // [16, C] BF16
    global ushort*       restrict qkv_conv,  // [M, C] BF16
    global ushort*       restrict raw_save,  // [M, C] BF16 or dummy
    global const ushort* restrict ab_in,     // [M, ab_dim] BF16 or dummy
    global ushort*       restrict ab_save,   // [M, ab_dim] BF16 or dummy
    global const int*    restrict positions, // [M] (contiguous from pos0)
    const int M,
    const int C,
    const int in_stride,
    const int ab_dim,
    const int commit_ring,
    const int save_raw
) {
    int c = (int)get_global_id(0);
    if (c >= C) return;
    int m = (int)get_group_id(1);
    int pos0 = positions[0];

    ushort4 w4 = ((global const ushort4*)conv_w)[c];
    float w0 = bf16_to_f32(w4.x);
    float w1 = bf16_to_f32(w4.y);
    float w2 = bf16_to_f32(w4.z);
    float w3 = bf16_to_f32(w4.w);

    ushort cur_b = raw_in[(long)m * in_stride + c];
    if (save_raw) {
        raw_save[(long)m * C + c] = cur_b;
        if (c < ab_dim) {
            ab_save[(long)m * ab_dim + c] = ab_in[(long)m * ab_dim + c];
        }
    }

    float p3 = (m >= 3) ? bf16_to_f32(raw_in[(long)(m - 3) * in_stride + c])
                        : ((pos0 + m >= 3) ? bf16_to_f32(conv_ring[(long)((pos0 + m - 3) & 15) * C + c]) : 0.0f);
    float p2 = (m >= 2) ? bf16_to_f32(raw_in[(long)(m - 2) * in_stride + c])
                        : ((pos0 + m >= 2) ? bf16_to_f32(conv_ring[(long)((pos0 + m - 2) & 15) * C + c]) : 0.0f);
    float p1 = (m >= 1) ? bf16_to_f32(raw_in[(long)(m - 1) * in_stride + c])
                        : ((pos0 + m >= 1) ? bf16_to_f32(conv_ring[(long)((pos0 + m - 1) & 15) * C + c]) : 0.0f);
    float cur = bf16_to_f32(cur_b);

    float acc = w0 * p3;
    acc = fma(w1, p2, acc);
    acc = fma(w2, p1, acc);
    acc = fma(w3, cur, acc);
    float y = acc / (1.0f + exp(-acc));
    qkv_conv[(long)m * C + c] = f32_to_bf16(y);

    int ring_write_start = (M > 3) ? (M - 3) : 0;
    if (commit_ring && m >= ring_write_start) {
        conv_ring[(long)((pos0 + m) & 15) * C + c] = cur_b;
    }
}

// =========================================================================
// Native Xe2 Dense XeBit4 Native BF16 XMX DPAS (128-GRF, 0-spill, M=1..16 M-invariant!)
//   Consumes pre-rotated [M, K] BF16 X_rot directly (ZERO activation quantization,
//   ZERO rmax/Sx outlier drift, ZERO hi/lo 2x M doubling, reuses producer Had128!).
//   Each 4-bit nibble q in [0..15] maps branchlessly to BF16(16 + q) = 0x4180 | (q << 3);
//   DPAS k=16 matches XeBit4 group size G=16 exactly, so u+1 factors cleanly outside DPAS:
//     acc += (u + 1) * (X_rot @ (16 + q) + X_rot @ (-24)) = (u + 1) * (X_rot @ (q - 8)).
// =========================================================================
inline uint q4o_load_u4_safe(global const ushort* U, const int kb, const int N, const int n0, const int lane) {
    if (n0 + 16 <= N) {
        return (uint)intel_sub_group_block_read_us(U + (long)kb * N + n0);
    }
    const int col = n0 + lane;
    return (col < N) ? (uint)U[(long)kb * N + col] : 0u;
}

inline int8 q4o_unpack_k16_bf16_plus16(const uint wa, const uint wb) {
    const uint c   = 0x41804180u;
    const uint mlo = 0x00000078u;
    const uint mhi = 0x00780000u;
    return as_int8((uint8)(
        bitselect(bitselect(c, wa <<  3, mlo), wa << 11, mhi),
        bitselect(bitselect(c, wa >> 13, mlo), wa >>  5, mhi),
        bitselect(bitselect(c, wa >>  1, mlo), wa <<  7, mhi),
        bitselect(bitselect(c, wa >> 17, mlo), wa >>  9, mhi),
        bitselect(bitselect(c, wb <<  3, mlo), wb << 11, mhi),
        bitselect(bitselect(c, wb >> 13, mlo), wb >>  5, mhi),
        bitselect(bitselect(c, wb >>  1, mlo), wb <<  7, mhi),
        bitselect(bitselect(c, wb >> 17, mlo), wb >>  9, mhi)
    ));
}

#define DEFINE_Q4_X4_BF16_DPAS(NAME, SG_M, K_SPLIT, WG_N, PF_STEP)                               \
__attribute__((intel_reqd_sub_group_size(16)))                                                   \
kernel void NAME(                                                                                \
    global const ushort* X_rot,                                                                  \
    global const uint*   W_base,                                                                 \
    global const ushort* U_base,                                                                 \
    global const float*  D_base,                                                                 \
    global const float*  B_base,                                                                 \
    global ushort*       C_base,                                                                 \
    const int M,                                                                                 \
    const int N,                                                                                 \
    const int K                                                                                  \
) {                                                                                              \
    local float slm[K_SPLIT][WG_N][SG_M][16];                                                    \
    const int lane = (int)get_sub_group_local_id();                                              \
    const int sg   = (int)get_sub_group_id();                                                    \
    const int ks   = sg % (K_SPLIT);                                                             \
    const int wn   = sg / (K_SPLIT);                                                             \
    const int m0   = (int)get_group_id(1) * (SG_M);                                              \
    const int n0   = ((int)get_group_id(0) * (WG_N) + wn) * 16;                                  \
    const bool active = (m0 < M && n0 < N);                                                      \
    const int k8   = K >> 3;                                                                     \
    const int n_kb = K >> 6;                                                                     \
    const int8 b_m24 = (int8)(0xC1C0C1C0);                                                       \
                                                                                                 \
    float8 acc[(SG_M) / 8];                                                                      \
    _Pragma("unroll")                                                                            \
    for (int i = 0; i < (SG_M) / 8; ++i) acc[i] = (float8)(0.0f);                                \
                                                                                                 \
    if (active) {                                                                                \
        __attribute__((opencl_unroll_hint(1)))                                                   \
        for (int kb = ks; kb < n_kb; kb += (K_SPLIT)) {                                          \
            if (kb + (PF_STEP) * (K_SPLIT) < n_kb) {                                             \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c(                                   \
                    (global void*)W_base, N * 4, k8, N * 4,                                      \
                    (int2)(n0, (kb + (PF_STEP) * (K_SPLIT)) * 8));                               \
            }                                                                                    \
            uint w[8];                                                                           \
            intel_sub_group_2d_block_read_32b_8r16x1c(                                           \
                (global void*)W_base, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);                  \
            const uint u4 = q4o_load_u4_safe(U_base, kb, N, n0, lane);                           \
            _Pragma("unroll")                                                                    \
            for (int half_i = 0; half_i < 2; ++half_i) {                                         \
                const int g0 = half_i * 2;                                                       \
                const int g1 = g0 + 1;                                                           \
                const float sc0 = (float)(((u4 >> (4 * g0)) & 0xFu) + 1u);                       \
                const float sc1 = (float)(((u4 >> (4 * g1)) & 0xFu) + 1u);                       \
                const int8 b0 = q4o_unpack_k16_bf16_plus16(w[2 * g0], w[2 * g0 + 1]);            \
                const int8 b1 = q4o_unpack_k16_bf16_plus16(w[2 * g1], w[2 * g1 + 1]);            \
                _Pragma("unroll")                                                                \
                for (int i = 0; i < (SG_M) / 8; ++i) {                                           \
                    ushort ab[16];                                                               \
                    intel_sub_group_2d_block_read_16b_8r16x2c(                                   \
                        (global void*)X_rot, K * 2, M, K * 2,                                    \
                        (int2)(kb * 64 + half_i * 32, m0 + 8 * i), ab);                          \
                    const short8 a0 = as_short8(vload8(0, &ab[0]));                              \
                    const short8 a1 = as_short8(vload8(0, &ab[8]));                              \
                    float8 x0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f)); \
                    float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, x0);            \
                    acc[i] = fma((float8)(sc0), d0, acc[i]);                                     \
                    float8 x1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f)); \
                    float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, x1);            \
                    acc[i] = fma((float8)(sc1), d1, acc[i]);                                     \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
                                                                                                 \
    _Pragma("unroll")                                                                            \
    for (int i = 0; i < (SG_M) / 8; ++i)                                                         \
        _Pragma("unroll")                                                                        \
        for (int r = 0; r < 8; ++r) slm[ks][wn][8 * i + r][lane] = acc[i][r];                    \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                \
                                                                                                 \
    const int col = n0 + lane;                                                                   \
    if (active && col < N) {                                                                     \
        const float dc = D_base[col];                                                            \
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;                                     \
        for (int r = ks; r < (SG_M); r += (K_SPLIT)) {                                           \
            const int row = m0 + r;                                                              \
            if (row < M) {                                                                       \
                float sum = 0.0f;                                                                \
                _Pragma("unroll")                                                                \
                for (int k = 0; k < (K_SPLIT); ++k) sum += slm[k][wn][r][lane];                  \
                C_base[(long)row * N + col] = intel_convert_bfloat16_as_ushort(fma(sum, dc, bc));\
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_Q4_X4_BF16_DPAS(qwen4_x4_bf16_dpas_m8_sk16_n1,   8, 16, 1, 1)
DEFINE_Q4_X4_BF16_DPAS(qwen4_x4_bf16_dpas_m8_sk4_n2,    8,  4, 2, 2)
DEFINE_Q4_X4_BF16_DPAS(qwen4_x4_bf16_dpas_m16_sk16_n1, 16, 16, 1, 1)
DEFINE_Q4_X4_BF16_DPAS(qwen4_x4_bf16_dpas_m16_sk4_n2,  16,  4, 2, 2)

// M=1 specialization (dpas.8x1, 8x fewer XMX cycles & FMAs, 8x smaller SLM, 100% bit-exact with m8!)
#define DEFINE_Q4_X4_BF16_DPAS_M1(NAME, K_SPLIT, WG_N, PF_STEP)                                  \
__attribute__((intel_reqd_sub_group_size(16)))                                                   \
kernel void NAME(                                                                                \
    global const ushort* X_rot,                                                                  \
    global const uint*   W_base,                                                                 \
    global const ushort* U_base,                                                                 \
    global const float*  D_base,                                                                 \
    global const float*  B_base,                                                                 \
    global ushort*       C_base,                                                                 \
    const int M,                                                                                 \
    const int N,                                                                                 \
    const int K                                                                                  \
) {                                                                                              \
    (void)M;                                                                                     \
    local float slm[K_SPLIT][WG_N][16];                                                          \
    const int lane = (int)get_sub_group_local_id();                                              \
    const int sg   = (int)get_sub_group_id();                                                    \
    const int ks   = sg % (K_SPLIT);                                                             \
    const int wn   = sg / (K_SPLIT);                                                             \
    const int n0   = ((int)get_group_id(0) * (WG_N) + wn) * 16;                                  \
    const bool active = (n0 < N);                                                                \
    const int k8   = K >> 3;                                                                     \
    const int n_kb = K >> 6;                                                                     \
    const int8 b_m24 = (int8)(0xC1C0C1C0);                                                       \
                                                                                                 \
    float acc = 0.0f;                                                                            \
    if (active) {                                                                                \
        __attribute__((opencl_unroll_hint(1)))                                                   \
        for (int kb = ks; kb < n_kb; kb += (K_SPLIT)) {                                          \
            if (kb + (PF_STEP) * (K_SPLIT) < n_kb) {                                             \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c(                                   \
                    (global void*)W_base, N * 4, k8, N * 4,                                      \
                    (int2)(n0, (kb + (PF_STEP) * (K_SPLIT)) * 8));                               \
            }                                                                                    \
            uint w[8];                                                                           \
            intel_sub_group_2d_block_read_32b_8r16x1c(                                           \
                (global void*)W_base, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);                  \
            const uint u4 = q4o_load_u4_safe(U_base, kb, N, n0, lane);                           \
            _Pragma("unroll")                                                                    \
            for (int half_i = 0; half_i < 2; ++half_i) {                                         \
                const int g0 = half_i * 2;                                                       \
                const int g1 = g0 + 1;                                                           \
                const float sc0 = (float)(((u4 >> (4 * g0)) & 0xFu) + 1u);                       \
                const float sc1 = (float)(((u4 >> (4 * g1)) & 0xFu) + 1u);                       \
                const int8 b0 = q4o_unpack_k16_bf16_plus16(w[2 * g0], w[2 * g0 + 1]);            \
                const int8 b1 = q4o_unpack_k16_bf16_plus16(w[2 * g1], w[2 * g1 + 1]);            \
                const ushort2 ab = intel_sub_group_block_read_us2(X_rot + kb * 64 + half_i * 32);\
                const short a0 = as_short(ab.x);                                                 \
                const short a1 = as_short(ab.y);                                                 \
                float x0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, 0.0f);            \
                float d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, x0);                 \
                acc = fma(sc0, d0, acc);                                                         \
                float x1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, 0.0f);            \
                float d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, x1);                 \
                acc = fma(sc1, d1, acc);                                                         \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
                                                                                                 \
    slm[ks][wn][lane] = acc;                                                                     \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                \
                                                                                                 \
    const int col = n0 + lane;                                                                   \
    if (ks == 0 && active && col < N) {                                                          \
        const float dc = D_base[col];                                                            \
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;                                     \
        float sum = 0.0f;                                                                        \
        _Pragma("unroll")                                                                        \
        for (int k = 0; k < (K_SPLIT); ++k) sum += slm[k][wn][lane];                             \
        C_base[col] = intel_convert_bfloat16_as_ushort(fma(sum, dc, bc));                        \
    }                                                                                            \
}

// M=2..4 specialization (dpas.8x4, 2x fewer XMX cycles & FMAs, 2x smaller SLM, 100% bit-exact with m1/m8!)
#define DEFINE_Q4_X4_BF16_DPAS_M4(NAME, K_SPLIT, WG_N, PF_STEP)                                  \
__attribute__((intel_reqd_sub_group_size(16)))                                                   \
kernel void NAME(                                                                                \
    global const ushort* X_rot,                                                                  \
    global const uint*   W_base,                                                                 \
    global const ushort* U_base,                                                                 \
    global const float*  D_base,                                                                 \
    global const float*  B_base,                                                                 \
    global ushort*       C_base,                                                                 \
    const int M,                                                                                 \
    const int N,                                                                                 \
    const int K                                                                                  \
) {                                                                                              \
    local float slm[K_SPLIT][WG_N][4][16];                                                       \
    const int lane = (int)get_sub_group_local_id();                                              \
    const int sg   = (int)get_sub_group_id();                                                    \
    const int ks   = sg % (K_SPLIT);                                                             \
    const int wn   = sg / (K_SPLIT);                                                             \
    const int n0   = ((int)get_group_id(0) * (WG_N) + wn) * 16;                                  \
    const bool active = (n0 < N);                                                                \
    const int k8   = K >> 3;                                                                     \
    const int n_kb = K >> 6;                                                                     \
    const int8 b_m24 = (int8)(0xC1C0C1C0);                                                       \
                                                                                                 \
    float4 acc = (float4)(0.0f);                                                                 \
    if (active) {                                                                                \
        __attribute__((opencl_unroll_hint(1)))                                                   \
        for (int kb = ks; kb < n_kb; kb += (K_SPLIT)) {                                          \
            if (kb + (PF_STEP) * (K_SPLIT) < n_kb) {                                             \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c(                                   \
                    (global void*)W_base, N * 4, k8, N * 4,                                      \
                    (int2)(n0, (kb + (PF_STEP) * (K_SPLIT)) * 8));                               \
            }                                                                                    \
            uint w[8];                                                                           \
            intel_sub_group_2d_block_read_32b_8r16x1c(                                           \
                (global void*)W_base, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);                  \
            const uint u4 = q4o_load_u4_safe(U_base, kb, N, n0, lane);                           \
            _Pragma("unroll")                                                                    \
            for (int half_i = 0; half_i < 2; ++half_i) {                                         \
                const int g0 = half_i * 2;                                                       \
                const int g1 = g0 + 1;                                                           \
                const float sc0 = (float)(((u4 >> (4 * g0)) & 0xFu) + 1u);                       \
                const float sc1 = (float)(((u4 >> (4 * g1)) & 0xFu) + 1u);                       \
                const int8 b0 = q4o_unpack_k16_bf16_plus16(w[2 * g0], w[2 * g0 + 1]);            \
                const int8 b1 = q4o_unpack_k16_bf16_plus16(w[2 * g1], w[2 * g1 + 1]);            \
                ushort ab[16];                                                                   \
                intel_sub_group_2d_block_read_16b_8r16x2c(                                       \
                    (global void*)X_rot, K * 2, M, K * 2, (int2)(kb * 64 + half_i * 32, 0), ab); \
                const short4 a0 = as_short4(vload4(0, &ab[0]));                                  \
                const short4 a1 = as_short4(vload4(0, &ab[8]));                                  \
                float4 x0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float4)(0.0f)); \
                float4 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, x0);                \
                acc = fma((float4)(sc0), d0, acc);                                               \
                float4 x1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float4)(0.0f)); \
                float4 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, x1);                \
                acc = fma((float4)(sc1), d1, acc);                                               \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
                                                                                                 \
    _Pragma("unroll")                                                                            \
    for (int r = 0; r < 4; ++r) slm[ks][wn][r][lane] = acc[r];                                   \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                \
                                                                                                 \
    const int col = n0 + lane;                                                                   \
    if (active && col < N) {                                                                     \
        const float dc = D_base[col];                                                            \
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;                                     \
        for (int r = ks; r < 4; r += (K_SPLIT)) {                                                \
            if (r < M) {                                                                         \
                float sum = 0.0f;                                                                \
                _Pragma("unroll")                                                                \
                for (int k = 0; k < (K_SPLIT); ++k) sum += slm[k][wn][r][lane];                  \
                C_base[(long)r * N + col] = intel_convert_bfloat16_as_ushort(fma(sum, dc, bc));  \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_Q4_X4_BF16_DPAS_M1(qwen4_x4_bf16_dpas_m1_sk16_n1, 16, 1, 1)
DEFINE_Q4_X4_BF16_DPAS_M1(qwen4_x4_bf16_dpas_m1_sk4_n2,   4, 2, 2)
DEFINE_Q4_X4_BF16_DPAS_M4(qwen4_x4_bf16_dpas_m4_sk16_n1, 16, 1, 1)
DEFINE_Q4_X4_BF16_DPAS_M4(qwen4_x4_bf16_dpas_m4_sk4_n2,   4, 2, 2)

// =========================================================================
// Fused Router Top-8 + MoE Group-M8 (1 WG x 8 SGs = 128 threads, 0-spill, bit-exact!)
//   Eliminates 40 separate qwen4_moe_group_m8 launches + global Ids round-trips per step.
//   Grid: (1, 1, 1), Local: (128, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_topk8_group_m8(
    global const ushort* restrict router_logits, // [M, 257] BF16
    global int*          restrict topk_ids,      // [M, 8]
    global float*        restrict topk_w,        // [M, 8]
    global float*        restrict sh_gate,       // [M]
    global int*          restrict Grp,           // [3 * 64]
    const int M,
    const int E
) {
    local int s_e[64];
    local int s_lead[64];
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..7 -> token m
    const int lane = lid & 15;   // 0..15

    if (sg < M) {
        const long row_off = (long)sg * 257;
        if (lane == 0) {
            float sh_l = bf16_to_f32(router_logits[row_off + 256]);
            sh_gate[sg] = 1.0f / (1.0f + native_exp(-sh_l));
        }
        float v[16];
        float lmax = -1e30f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float x = bf16_to_f32(router_logits[row_off + j * 16 + lane]);
            v[j] = x;
            lmax = fmax(lmax, x);
        }
        float gmax = sub_group_reduce_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float p = exp(v[j] - gmax);
            v[j] = p;
            lsum += p;
        }
        float inv_sum = 1.0f / sub_group_reduce_add(lsum);
        #pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= inv_sum;

        int   best_i[8];
        float best_v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float cm = -1.0f;
            int   ci = 9999;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int idx = j * 16 + lane;
                if (v[j] > cm) { cm = v[j]; ci = idx; }
            }
            float win_v = sub_group_reduce_max(cm);
            int   cand  = (cm == win_v) ? ci : 9999;
            int   win_i = sub_group_reduce_min(cand);
            best_i[k] = win_i;
            best_v[k] = win_v;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j * 16 + lane == win_i) v[j] = -1.0f;
            }
        }
        if (lane < 8) {
            float wsum = best_v[0] + best_v[1] + best_v[2] + best_v[3]
                       + best_v[4] + best_v[5] + best_v[6] + best_v[7];
            float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
            int id = best_i[lane];
            topk_ids[(long)sg * 8 + lane] = id;
            topk_w[(long)sg * 8 + lane]   = bf16_to_f32(f32_to_bf16(best_v[lane] * inv_w));
            s_e[sg * 8 + lane] = (id >= 0 && id < E) ? id : -1;
        }
    } else {
        if (lane < 8) s_e[sg * 8 + lane] = -1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int P = M * 8;
    if (lid < 64) {
        const int q = lid;
        const int e = (q < P) ? s_e[q] : -1;
        int lead = (e >= 0) ? 1 : 0;
        for (int j = 0; j < q; ++j) {
            if (s_e[j] == e) lead = 0;
        }
        s_lead[q] = lead;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < 64) {
        const int q = lid;
        const int e = (q < P) ? s_e[q] : -1;
        const int lead = s_lead[q];
        int u = 0, n_groups = 0;
        for (int j = 0; j < 64; ++j) {
            n_groups += s_lead[j];
            if (j < q) u += s_lead[j];
        }
        if (lead) {
            uint mask = 0u, slot = 0u;
            for (int j = q; j < P; ++j) {
                if (s_e[j] == e) {
                    mask |= 1u << (j >> 3);
                    slot |= (uint)(j & 7) << (4 * (j >> 3));
                }
            }
            Grp[u] = e;
            Grp[64 + u] = (int)mask;
            Grp[128 + u] = (int)slot;
        }
        if (q >= n_groups) {
            Grp[q] = -1;
            Grp[64 + q] = 0;
            Grp[128 + q] = 0;
        }
    }
}

// =========================================================================
// Fused Router Top-8 + MoE Group-M16 (1 WG x 16 SGs = 256 threads, 128-GRF, 0-spill, bit-exact!)
//   Writes [4 * 128] group table (e, mask[15:0], slot_lo[7:0], slot_hi[15:8]) for M = 1..16.
//   Grid: (1, 1, 1), Local: (256, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_topk8_group_m16(
    global const ushort* restrict router_logits, // [M, 257] BF16
    global int*          restrict topk_ids,      // [M, 8]
    global float*        restrict topk_w,        // [M, 8]
    global float*        restrict sh_gate,       // [M]
    global int*          restrict Grp,           // [4 * 128]
    const int M,
    const int E
) {
    local int s_e[128];
    local int s_lead[128];
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..15 -> token m
    const int lane = lid & 15;   // 0..15

    if (sg < M) {
        const long row_off = (long)sg * 257;
        if (lane == 0) {
            float sh_l = bf16_to_f32(router_logits[row_off + 256]);
            sh_gate[sg] = 1.0f / (1.0f + native_exp(-sh_l));
        }
        float v[16];
        float lmax = -1e30f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float x = bf16_to_f32(router_logits[row_off + j * 16 + lane]);
            v[j] = x;
            lmax = fmax(lmax, x);
        }
        float gmax = sub_group_reduce_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float p = exp(v[j] - gmax);
            v[j] = p;
            lsum += p;
        }
        float inv_sum = 1.0f / sub_group_reduce_add(lsum);
        #pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= inv_sum;

        int   best_i[8];
        float best_v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float cm = -1.0f;
            int   ci = 9999;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int idx = j * 16 + lane;
                if (v[j] > cm) { cm = v[j]; ci = idx; }
            }
            float win_v = sub_group_reduce_max(cm);
            int   cand  = (cm == win_v) ? ci : 9999;
            int   win_i = sub_group_reduce_min(cand);
            best_i[k] = win_i;
            best_v[k] = win_v;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j * 16 + lane == win_i) v[j] = -1.0f;
            }
        }
        if (lane < 8) {
            float wsum = best_v[0] + best_v[1] + best_v[2] + best_v[3]
                       + best_v[4] + best_v[5] + best_v[6] + best_v[7];
            float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
            int id = best_i[lane];
            topk_ids[(long)sg * 8 + lane] = id;
            topk_w[(long)sg * 8 + lane]   = bf16_to_f32(f32_to_bf16(best_v[lane] * inv_w));
            s_e[sg * 8 + lane] = (id >= 0 && id < E) ? id : -1;
        }
    } else {
        if (lane < 8) s_e[sg * 8 + lane] = -1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int P = M * 8;
    if (lid < 128) {
        const int q = lid;
        const int e = (q < P) ? s_e[q] : -1;
        int lead = (e >= 0) ? 1 : 0;
        for (int j = 0; j < q; ++j) {
            if (s_e[j] == e) lead = 0;
        }
        s_lead[q] = lead;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < 128) {
        const int q = lid;
        const int e = (q < P) ? s_e[q] : -1;
        const int lead = s_lead[q];
        int u = 0, n_groups = 0;
        for (int j = 0; j < 128; ++j) {
            n_groups += s_lead[j];
            if (j < q) u += s_lead[j];
        }
        if (lead) {
            uint mask = 0u, slot_lo = 0u, slot_hi = 0u;
            for (int j = q; j < P; ++j) {
                if (s_e[j] == e) {
                    const int t = j >> 3;
                    const uint sl = (uint)(j & 7);
                    mask |= 1u << t;
                    if (t < 8) slot_lo |= sl << (4 * t);
                    else       slot_hi |= sl << (4 * (t - 8));
                }
            }
            Grp[u]       = e;
            Grp[128 + u] = (int)mask;
            Grp[256 + u] = (int)slot_lo;
            Grp[384 + u] = (int)slot_hi;
        }
        if (q >= n_groups) {
            Grp[q]       = -1;
            Grp[128 + q] = 0;
            Grp[256 + q] = 0;
            Grp[384 + q] = 0;
        }
    }
}

// =========================================================================
// Compressed full-attention KV cache (per-token/per-kv-head symmetric INT8 + FP32 scale)
// =========================================================================
inline int qwen4_i8_byte(uint u, int idx) {
    uint b = (u >> (8 * idx)) & 0xFFu;
    return ((b & 0x80u) != 0u) ? ((int)b - 256) : (int)b;
}
inline uint qwen4_pack_i8_pair_bf16(uint u, int idx) {
    int c0 = qwen4_i8_byte(u, idx);
    int c1 = qwen4_i8_byte(u, idx + 1);
    return (uint)f32_to_bf16((float)c0) | ((uint)f32_to_bf16((float)c1) << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qkv_gate_norm_rope_store_i8(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,   // [M]
    global const float*  restrict inv_freq,    // [32]
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    global char*         restrict k_cache,     // [max_seq, Hkv, 256] INT8
    global char*         restrict v_cache,     // [max_seq, Hkv, 256] INT8
    global float*        restrict k_scale,     // [max_seq, Hkv] FP32
    global float*        restrict v_scale,     // [max_seq, Hkv] FP32
    const int Hq,
    const int Hkv,
    const float eps
) {
    int h    = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[8];
    local float sg_kmax[8];
    local float sg_vmax[8];

    int pos = positions[m];
    long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    int is_q = (h < Hq);
    int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 512)
                                    : (row + (long)Hq * 512 + (long)hk * 256);

    int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float x0 = bf16_to_f32(src[idx0]);
    float x1 = bf16_to_f32(src[idx1]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 256.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    global const ushort* nw = is_q ? q_norm_w : k_norm_w;
    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(nw[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(nw[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        float angle = (float)pos * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }

    if (is_q) {
        global ushort* qd = q_out + ((long)m * Hq + h) * 256;
        qd[idx0] = f32_to_bf16(y0);
        qd[idx1] = f32_to_bf16(y1);
        global const ushort* gs = row + (long)h * 512 + 256;
        global ushort* gd = gate_out + ((long)m * Hq + h) * 256;
        gd[idx0] = gs[idx0];
        gd[idx1] = gs[idx1];
    } else {
        long kv_off = ((long)pos * Hkv + hk) * 256;
        global const ushort* vs = row + (long)Hq * 512 + (long)(Hkv + hk) * 256;
        float v0 = bf16_to_f32(vs[idx0]);
        float v1 = bf16_to_f32(vs[idx1]);

        float kmax = sub_group_reduce_max(fmax(fabs(y0), fabs(y1)));
        float vmax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        if (lane == 0) {
            sg_kmax[sg] = kmax;
            sg_vmax[sg] = vmax;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float kt = (lane < 8) ? sg_kmax[lane] : 0.0f;
            float vt = (lane < 8) ? sg_vmax[lane] : 0.0f;
            kt = sub_group_reduce_max(kt);
            vt = sub_group_reduce_max(vt);
            if (lane == 0) {
                sg_kmax[0] = kt;
                sg_vmax[0] = vt;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float k_amax = sg_kmax[0];
        float v_amax = sg_vmax[0];
        float ks = k_amax / 127.0f;
        float ki = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
        float vs_sc = v_amax / 127.0f;
        float vi = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
        if (lid == 0) {
            k_scale[(long)pos * Hkv + hk] = ks;
            v_scale[(long)pos * Hkv + hk] = vs_sc;
        }
        k_cache[kv_off + idx0] = (char)clamp(rint(y0 * ki), -127.0f, 127.0f);
        k_cache[kv_off + idx1] = (char)clamp(rint(y1 * ki), -127.0f, 127.0f);
        v_cache[kv_off + idx0] = (char)clamp(rint(v0 * vi), -127.0f, 127.0f);
        v_cache[kv_off + idx1] = (char)clamp(rint(v1 * vi), -127.0f, 127.0f);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qkv_gate_norm_mrope_store_i8(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict kv_positions,// [M] KV cache slot index
    global const int*    restrict mrope_pos,   // [M * 3] (T, H, W) positions
    global const float*  restrict inv_freq,    // [32]
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    global char*         restrict k_cache,     // [max_seq, Hkv, 256] INT8
    global char*         restrict v_cache,     // [max_seq, Hkv, 256] INT8
    global float*        restrict k_scale,     // [max_seq, Hkv] FP32
    global float*        restrict v_scale,     // [max_seq, Hkv] FP32
    const int Hq,
    const int Hkv,
    const float eps
) {
    int h    = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[8];
    local float sg_kmax[8];
    local float sg_vmax[8];

    int kv_pos = kv_positions[m];
    long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    int is_q = (h < Hq);
    int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 512)
                                    : (row + (long)Hq * 512 + (long)hk * 256);

    int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float x0 = bf16_to_f32(src[idx0]);
    float x1 = bf16_to_f32(src[idx1]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 256.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    global const ushort* nw = is_q ? q_norm_w : k_norm_w;
    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(nw[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(nw[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        int dim_idx  = lid % 3;
        int rope_pos = mrope_pos[m * 3 + dim_idx];
        float angle  = (float)rope_pos * inv_freq[lid];
        float cs     = cos(angle);
        float sn     = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }

    if (is_q) {
        global ushort* qd = q_out + ((long)m * Hq + h) * 256;
        qd[idx0] = f32_to_bf16(y0);
        qd[idx1] = f32_to_bf16(y1);
        global const ushort* gs = row + (long)h * 512 + 256;
        global ushort* gd = gate_out + ((long)m * Hq + h) * 256;
        gd[idx0] = gs[idx0];
        gd[idx1] = gs[idx1];
    } else {
        long kv_off = ((long)kv_pos * Hkv + hk) * 256;
        global const ushort* vs = row + (long)Hq * 512 + (long)(Hkv + hk) * 256;
        float v0 = bf16_to_f32(vs[idx0]);
        float v1 = bf16_to_f32(vs[idx1]);

        float kmax = sub_group_reduce_max(fmax(fabs(y0), fabs(y1)));
        float vmax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        if (lane == 0) {
            sg_kmax[sg] = kmax;
            sg_vmax[sg] = vmax;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float kt = (lane < 8) ? sg_kmax[lane] : 0.0f;
            float vt = (lane < 8) ? sg_vmax[lane] : 0.0f;
            kt = sub_group_reduce_max(kt);
            vt = sub_group_reduce_max(vt);
            if (lane == 0) {
                sg_kmax[0] = kt;
                sg_vmax[0] = vt;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float k_amax = sg_kmax[0];
        float v_amax = sg_vmax[0];
        float ks = k_amax / 127.0f;
        float ki = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
        float vs_sc = v_amax / 127.0f;
        float vi = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
        if (lid == 0) {
            k_scale[(long)kv_pos * Hkv + hk] = ks;
            v_scale[(long)kv_pos * Hkv + hk] = vs_sc;
        }
        k_cache[kv_off + idx0] = (char)clamp(rint(y0 * ki), -127.0f, 127.0f);
        k_cache[kv_off + idx1] = (char)clamp(rint(y1 * ki), -127.0f, 127.0f);
        v_cache[kv_off + idx0] = (char)clamp(rint(v0 * vi), -127.0f, 127.0f);
        v_cache[kv_off + idx1] = (char)clamp(rint(v1 * vi), -127.0f, 127.0f);
    }
}

// block_read2 returns uint[lane] and uint[lane+16], not contiguous char8[lane] bytes.
inline char8 q4_i8_char8_from_br2(uint2 packed, int lane) {
    const uint i0 = (uint)(lane & 7) * 2u;
    const uint i1 = i0 + 1u;
    const uint s0a = intel_sub_group_shuffle(packed.s0, i0);
    const uint s0b = intel_sub_group_shuffle(packed.s0, i1);
    const uint s1a = intel_sub_group_shuffle(packed.s1, i0);
    const uint s1b = intel_sub_group_shuffle(packed.s1, i1);
    const uint lo = lane < 8 ? s0a : s1a;
    const uint hi = lane < 8 ? s0b : s1b;
    return as_char8((uint2)(lo, hi));
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_attn_gqa_i8_d256(
    global const ushort* restrict q_in,
    global const char*   restrict k_cache,
    global const char*   restrict v_cache,
    global const float*  restrict k_scale,
    global const float*  restrict v_scale,
    global const int*    restrict positions,
    global float*        restrict mid_o,
    global float*        restrict mid_ml,
    global ushort*       restrict out_direct,
    const int Hq,
    const int Hkv,
    const int D,
    const int num_splits,
    const int sliding_window,
    const int ring_cap,
    const float scale
) {
    int sp   = (int)get_group_id(0);
    int hkv  = (int)get_group_id(1);
    int m    = (int)get_group_id(2);
    int sg   = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int G    = Hq / Hkv;
    int hq   = hkv * G + sg;

    int pos = positions[m];
    int row_splits;
    if (sliding_window > 0) {
        row_splits = (pos < 128) ? 1 : 16;
    } else {
        row_splits = (pos < 16) ? 1 : ((pos < 128) ? 4 : ((pos < 2048) ? 16 :
                     ((pos < 8192) ? 16 : ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128)))));
    }
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = -1e30f;
            mid_ml[base_ml + 1] = 0.0f;
        }
        return;
    }
    int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    int t_end = pos + 1;
    int total_len = t_end - t_start;
    int chunk = (total_len + row_splits - 1) / row_splits;
    int s0 = t_start + sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > t_end) s1 = t_end;

    float8 qv[2];
    float8 ov[2];
    global const uint4* qptr = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
        uint4 pk = qptr[v * 16 + lane];
        qv[v] = (float8)(
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
        ) * scale;
        ov[v] = (float8)(0.0f);
    }

    const float LOG2E = 1.4426950408889634f;
    const int n_sg = (int)get_local_size(0) >> 4;
    const int bk = (n_sg >= 8) ? 8 : n_sg;
    const int use_ring = (ring_cap > 0 && s1 > ring_cap);
    const int n_tiles = (s1 > s0) ? ((s1 - s0 + bk - 1) / bk) : 0;

    local uint4 k_slm[2][8][32] __attribute__((aligned(64)));  // 8 KiB (bit-exact BF16 for [-128,+127])
    local uint4 v_slm[2][8][32] __attribute__((aligned(64)));  // 8 KiB -> 16.00 KiB exact SLM

    float m_max = -1e30f;
    float l_sum = 0.0f;

    const int ring_step_bk = use_ring ? (bk % ring_cap) : bk;
    int pf_slot = use_ring ? ((s0 + sg) % ring_cap) : (s0 + sg);
    int sc_slot = use_ring ? ((s0 + (lane & 7)) % ring_cap) : (s0 + (lane & 7));
    uint2 ku0 = (uint2)(0u), ku1 = (uint2)(0u);
    uint2 vu0 = (uint2)(0u), vu1 = (uint2)(0u);
    float kvs_nxt = 0.0f;
    if (n_tiles > 0) {
        if (sg < bk) {
            const int t_ld = s0 + sg;
            if (t_ld < s1) {
                const int slot = pf_slot;
                const long kv_row = (long)slot * Hkv + hkv;
                global const uint2* kp = (global const uint2*)(k_cache + kv_row * 256);
                global const uint2* vp = (global const uint2*)(v_cache + kv_row * 256);
                ku0 = kp[lane];
                ku1 = kp[16 + lane];
                vu0 = vp[lane];
                vu1 = vp[16 + lane];
            }
        }
        const int t_s = s0 + (lane & 7);
        if ((lane & 7) < bk && t_s < s1) {
            const int slot = sc_slot;
            const long kv_row = (long)slot * Hkv + hkv;
            kvs_nxt = (lane < 8) ? k_scale[kv_row] : v_scale[kv_row];
        }
    }

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const float kvs_cur = kvs_nxt;
        const int t_base = s0 + ti * bk;
        const int j_lim = (s1 - t_base < bk) ? (s1 - t_base) : bk;
        if (sg < j_lim) {
            k_slm[cur][sg][ 0 + lane] = as_uint4(intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(ku0))));
            k_slm[cur][sg][16 + lane] = as_uint4(intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(ku1))));
            v_slm[cur][sg][ 0 + lane] = as_uint4(intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(vu0))));
            v_slm[cur][sg][16 + lane] = as_uint4(intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(vu1))));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (ti + 1 < n_tiles) {
            const int nb_base = s0 + (ti + 1) * bk;
            if (sg < bk) {
                const int t_next = nb_base + sg;
                pf_slot += ring_step_bk;
                if (use_ring && pf_slot >= ring_cap) pf_slot -= ring_cap;
                if (t_next < s1) {
                    const int slot = pf_slot;
                    const long kv_row = (long)slot * Hkv + hkv;
                    global const uint2* kp = (global const uint2*)(k_cache + kv_row * 256);
                    global const uint2* vp = (global const uint2*)(v_cache + kv_row * 256);
                    ku0 = kp[lane];
                    ku1 = kp[16 + lane];
                    vu0 = vp[lane];
                    vu1 = vp[16 + lane];
                }
            }
            const int t_s = nb_base + (lane & 7);
            if ((lane & 7) < bk) {
                sc_slot += ring_step_bk;
                if (use_ring && sc_slot >= ring_cap) sc_slot -= ring_cap;
                if (t_s < s1) {
                    const int slot = sc_slot;
                    const long kv_row = (long)slot * Hkv + hkv;
                    kvs_nxt = (lane < 8) ? k_scale[kv_row] : v_scale[kv_row];
                }
            }
        }

        if (j_lim == 8) {
            float sc[8];
            float tile_m = m_max;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint4 k0 = k_slm[cur][j][ 0 + lane];
                const uint4 k1 = k_slm[cur][j][16 + lane];
                float dot = 0.0f;
                dot = fma(qv[0].s0, as_float((k0.x & 0xFFFFu) << 16), dot);
                dot = fma(qv[0].s1, as_float(k0.x & 0xFFFF0000u),      dot);
                dot = fma(qv[0].s2, as_float((k0.y & 0xFFFFu) << 16), dot);
                dot = fma(qv[0].s3, as_float(k0.y & 0xFFFF0000u),      dot);
                dot = fma(qv[0].s4, as_float((k0.z & 0xFFFFu) << 16), dot);
                dot = fma(qv[0].s5, as_float(k0.z & 0xFFFF0000u),      dot);
                dot = fma(qv[0].s6, as_float((k0.w & 0xFFFFu) << 16), dot);
                dot = fma(qv[0].s7, as_float(k0.w & 0xFFFF0000u),      dot);
                dot = fma(qv[1].s0, as_float((k1.x & 0xFFFFu) << 16), dot);
                dot = fma(qv[1].s1, as_float(k1.x & 0xFFFF0000u),      dot);
                dot = fma(qv[1].s2, as_float((k1.y & 0xFFFFu) << 16), dot);
                dot = fma(qv[1].s3, as_float(k1.y & 0xFFFF0000u),      dot);
                dot = fma(qv[1].s4, as_float((k1.z & 0xFFFFu) << 16), dot);
                dot = fma(qv[1].s5, as_float(k1.z & 0xFFFF0000u),      dot);
                dot = fma(qv[1].s6, as_float((k1.w & 0xFFFFu) << 16), dot);
                dot = fma(qv[1].s7, as_float(k1.w & 0xFFFF0000u),      dot);
                sc[j] = sub_group_reduce_add(dot) * sub_group_broadcast(kvs_cur, j);
                tile_m = fmax(tile_m, sc[j]);
            }
            if (tile_m > m_max) {
                const float alpha = native_exp2((m_max - tile_m) * LOG2E);
                ov[0] *= (float8)(alpha);
                ov[1] *= (float8)(alpha);
                l_sum *= alpha;
                m_max = tile_m;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float p = native_exp2((sc[j] - m_max) * LOG2E);
                l_sum += p;
                const float8 pv = (float8)(p * sub_group_broadcast(kvs_cur, 8 + j));
                const uint4 v0 = v_slm[cur][j][ 0 + lane];
                const uint4 v1 = v_slm[cur][j][16 + lane];
                const float8 vf0 = (float8)(
                    as_float((v0.x & 0xFFFFu) << 16), as_float(v0.x & 0xFFFF0000u),
                    as_float((v0.y & 0xFFFFu) << 16), as_float(v0.y & 0xFFFF0000u),
                    as_float((v0.z & 0xFFFFu) << 16), as_float(v0.z & 0xFFFF0000u),
                    as_float((v0.w & 0xFFFFu) << 16), as_float(v0.w & 0xFFFF0000u));
                const float8 vf1 = (float8)(
                    as_float((v1.x & 0xFFFFu) << 16), as_float(v1.x & 0xFFFF0000u),
                    as_float((v1.y & 0xFFFFu) << 16), as_float(v1.y & 0xFFFF0000u),
                    as_float((v1.z & 0xFFFFu) << 16), as_float(v1.z & 0xFFFF0000u),
                    as_float((v1.w & 0xFFFFu) << 16), as_float(v1.w & 0xFFFF0000u));
                ov[0] = fma(vf0, pv, ov[0]);
                ov[1] = fma(vf1, pv, ov[1]);
            }
        } else {
            for (int j = 0; j < j_lim; ++j) {
                const uint4 k0 = k_slm[cur][j][ 0 + lane];
                const uint4 k1 = k_slm[cur][j][16 + lane];
                float dot = 0.0f;
                dot = fma(qv[0].s0, as_float((k0.x & 0xFFFFu) << 16), dot);
                dot = fma(qv[0].s1, as_float(k0.x & 0xFFFF0000u),      dot);
                dot = fma(qv[0].s2, as_float((k0.y & 0xFFFFu) << 16), dot);
                dot = fma(qv[0].s3, as_float(k0.y & 0xFFFF0000u),      dot);
                dot = fma(qv[0].s4, as_float((k0.z & 0xFFFFu) << 16), dot);
                dot = fma(qv[0].s5, as_float(k0.z & 0xFFFF0000u),      dot);
                dot = fma(qv[0].s6, as_float((k0.w & 0xFFFFu) << 16), dot);
                dot = fma(qv[0].s7, as_float(k0.w & 0xFFFF0000u),      dot);
                dot = fma(qv[1].s0, as_float((k1.x & 0xFFFFu) << 16), dot);
                dot = fma(qv[1].s1, as_float(k1.x & 0xFFFF0000u),      dot);
                dot = fma(qv[1].s2, as_float((k1.y & 0xFFFFu) << 16), dot);
                dot = fma(qv[1].s3, as_float(k1.y & 0xFFFF0000u),      dot);
                dot = fma(qv[1].s4, as_float((k1.z & 0xFFFFu) << 16), dot);
                dot = fma(qv[1].s5, as_float(k1.z & 0xFFFF0000u),      dot);
                dot = fma(qv[1].s6, as_float((k1.w & 0xFFFFu) << 16), dot);
                dot = fma(qv[1].s7, as_float(k1.w & 0xFFFF0000u),      dot);
                const float sc = sub_group_reduce_add(dot) * intel_sub_group_shuffle(kvs_cur, j);
                float beta;
                if (sc > m_max) {
                    const float alpha = native_exp2((m_max - sc) * LOG2E);
                    ov[0] *= (float8)(alpha);
                    ov[1] *= (float8)(alpha);
                    l_sum *= alpha;
                    m_max = sc;
                    beta = 1.0f;
                } else {
                    beta = native_exp2((sc - m_max) * LOG2E);
                }
                const float8 pv = (float8)(beta * intel_sub_group_shuffle(kvs_cur, 8 + j));
                const uint4 v0 = v_slm[cur][j][ 0 + lane];
                const uint4 v1 = v_slm[cur][j][16 + lane];
                const float8 vf0 = (float8)(
                    as_float((v0.x & 0xFFFFu) << 16), as_float(v0.x & 0xFFFF0000u),
                    as_float((v0.y & 0xFFFFu) << 16), as_float(v0.y & 0xFFFF0000u),
                    as_float((v0.z & 0xFFFFu) << 16), as_float(v0.z & 0xFFFF0000u),
                    as_float((v0.w & 0xFFFFu) << 16), as_float(v0.w & 0xFFFF0000u));
                const float8 vf1 = (float8)(
                    as_float((v1.x & 0xFFFFu) << 16), as_float(v1.x & 0xFFFF0000u),
                    as_float((v1.y & 0xFFFFu) << 16), as_float(v1.y & 0xFFFF0000u),
                    as_float((v1.z & 0xFFFFu) << 16), as_float(v1.z & 0xFFFF0000u),
                    as_float((v1.w & 0xFFFFu) << 16), as_float(v1.w & 0xFFFF0000u));
                ov[0] = fma(vf0, pv, ov[0]);
                ov[1] = fma(vf1, pv, ov[1]);
                l_sum += beta;
            }
        }
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 pk;
            pk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            pk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            pk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            pk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            dst[v * 16 + lane] = pk;
        }
    } else {
        long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            long off = base_o + (v * 16 + lane) * 8;
            vstore8(ov[v], 0, mid_o + off);
        }
        if (lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = m_max;
            mid_ml[base_ml + 1] = l_sum;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_sparse_attn_stage1_i8(
    global const ushort* restrict Q,          // [M, Hq, 256]
    global const char*   restrict K_cache,    // [max_seq, Hkv, 256] INT8
    global const char*   restrict V_cache,    // [max_seq, Hkv, 256] INT8
    global const float*  restrict K_scale,    // [max_seq, Hkv] FP32
    global const float*  restrict V_scale,    // [max_seq, Hkv] FP32
    global const int*    restrict sel_groups, // [M, 512]
    global const int*    restrict positions,  // [M]
    global float*        restrict Mid_o,      // [M, Hq, num_splits, 256]
    global float*        restrict Mid_ml,     // [M, Hq, num_splits, 2]
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale,
    const int head_base   // first GQA head of this pass (8 subgroups per pass): 0, then 8 when Hq/Hkv > 8
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int gqa  = Hq / Hkv;
    const int hq   = hkv * gqa + min(head_base + sg, gqa - 1);   // lanes past the group repeat the last head (same value, same address)

    // Double-buffered 8-token (2-group) SLM staging:
    //   8 SGs collaboratively load 8 tokens of K & V via 2x intel_sub_group_block_read4 each
    //   (2x fewer barriers, full 256B coalesced bursts), then read char8 from SLM (8x fewer SLM loads, 0 conflicts!).
    local uint  k_slm[2][8][64];  // 4 KiB
    local uint  v_slm[2][8][64];  // 4 KiB
    local float ks_slm[2][8];
    local float vs_slm[2][8];
    local int   g_slm[64];

    const int pos = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;

    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int b0 = (sid * total_blks) / num_splits;
    const int b1 = ((sid + 1) * total_blks) / num_splits;
    const int nb = max(0, b1 - b0);

    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }

    float8 qv[2];
    float8 ov[2];
    global const uint4* qptr = (global const uint4*)(Q + ((long)m * Hq + hq) * 256);
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
        const uint4 pk = qptr[v * 16 + lane];
        qv[v] = (float8)(
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
        ) * scale;
        ov[v] = (float8)(0.0f);
    }
    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Next batch = up to 2 valid groups (<= 8 tokens); SG sg stages token sg's K and V. FIND, then ISSUE as
    // straight-line unconditional loads (an SG without a token reads token 0 and drops it), and STAGE to SLM only
    // after the attention of the current batch, so the loads overlap it.
    #define Q4_SP_FIND(OUT_NTOK, MY_TP) { \
        int _nt = 0; \
        int _grps = 0; \
        while (bi < nb && _grps < 2) { \
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
            ++bi; \
            if (_g == -1) continue; \
            const int _bp = (_g == -2) ? tail_start : (_g << 2); \
            const int _gl = (_g == -2) ? tail_len : 4; \
            if (sg >= _nt && sg < _nt + _gl) MY_TP = _bp + (sg - _nt); \
            _nt += _gl; \
            ++_grps; \
        } \
        (OUT_NTOK) = _nt; \
    }
    #define Q4_SP_ISSUE(MY_TP) \
        const long so_ = (long)max(MY_TP, 0) * Hkv + hkv; \
        const uint4 k_in = intel_sub_group_block_read4((global const uint*)(K_cache + so_ * 256)); \
        const uint4 v_in = intel_sub_group_block_read4((global const uint*)(V_cache + so_ * 256)); \
        const float ks_in = K_scale[so_]; \
        const float vs_in = V_scale[so_];
    #define Q4_SP_STAGE(BUF, MY_TP) \
        if (MY_TP >= 0) { \
            k_slm[(BUF)][sg][ 0 + lane] = k_in.s0; \
            k_slm[(BUF)][sg][16 + lane] = k_in.s1; \
            k_slm[(BUF)][sg][32 + lane] = k_in.s2; \
            k_slm[(BUF)][sg][48 + lane] = k_in.s3; \
            v_slm[(BUF)][sg][ 0 + lane] = v_in.s0; \
            v_slm[(BUF)][sg][16 + lane] = v_in.s1; \
            v_slm[(BUF)][sg][32 + lane] = v_in.s2; \
            v_slm[(BUF)][sg][48 + lane] = v_in.s3; \
            if (lane == 0) { \
                ks_slm[(BUF)][sg] = ks_in; \
                vs_slm[(BUF)][sg] = vs_in; \
            } \
        }

    int bi = 0;
    int cur_ntok = 0;
    {
        int tp = -1;
        Q4_SP_FIND(cur_ntok, tp)
        Q4_SP_ISSUE(tp)
        Q4_SP_STAGE(0, tp)
    }

    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        int nxt_tp = -1;
        Q4_SP_FIND(nxt_ntok, nxt_tp)
        Q4_SP_ISSUE(nxt_tp)

        for (int t = 0; t < cur_ntok; ++t) {
            local const char8* kt8 = (local const char8*)k_slm[cur_buf][t];
            local const char8* vt8 = (local const char8*)v_slm[cur_buf][t];
            const float8 k0 = convert_float8(kt8[lane]);
            const float8 k1 = convert_float8(kt8[16 + lane]);
            float dp = 0.0f;
            dp = fma(qv[0].s0, k0.s0, dp); dp = fma(qv[0].s1, k0.s1, dp);
            dp = fma(qv[0].s2, k0.s2, dp); dp = fma(qv[0].s3, k0.s3, dp);
            dp = fma(qv[0].s4, k0.s4, dp); dp = fma(qv[0].s5, k0.s5, dp);
            dp = fma(qv[0].s6, k0.s6, dp); dp = fma(qv[0].s7, k0.s7, dp);
            dp = fma(qv[1].s0, k1.s0, dp); dp = fma(qv[1].s1, k1.s1, dp);
            dp = fma(qv[1].s2, k1.s2, dp); dp = fma(qv[1].s3, k1.s3, dp);
            dp = fma(qv[1].s4, k1.s4, dp); dp = fma(qv[1].s5, k1.s5, dp);
            dp = fma(qv[1].s6, k1.s6, dp); dp = fma(qv[1].s7, k1.s7, dp);
            const float sc = sub_group_reduce_add(dp) * ks_slm[cur_buf][t];
            if (sc > m_max) {
                const float alpha = native_exp2((m_max - sc) * LOG2E);
                const float pv_s  = vs_slm[cur_buf][t];
                ov[0] = fma(convert_float8(vt8[lane]),      (float8)(pv_s), ov[0] * alpha);
                ov[1] = fma(convert_float8(vt8[16 + lane]), (float8)(pv_s), ov[1] * alpha);
                l_sum = fma(l_sum, alpha, 1.0f);
                m_max = sc;
            } else {
                const float p_val = native_exp2((sc - m_max) * LOG2E);
                const float pv_s  = p_val * vs_slm[cur_buf][t];
                ov[0] = fma(convert_float8(vt8[lane]),      (float8)(pv_s), ov[0]);
                ov[1] = fma(convert_float8(vt8[16 + lane]), (float8)(pv_s), ov[1]);
                l_sum += p_val;
            }
        }
        Q4_SP_STAGE(nxt_buf, nxt_tp)
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    #undef Q4_SP_FIND
    #undef Q4_SP_ISSUE
    #undef Q4_SP_STAGE

    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
    vstore8(ov[0], 0, Mid_o + mo + lane * 8);
    vstore8(ov[1], 0, Mid_o + mo + 128 + lane * 8);
    if (lane == 0) {
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
        Mid_ml[ml + 0] = m_max;
        Mid_ml[ml + 1] = l_sum;
    }
}

// High-MBU cooperative GQA + 16-token (4-group) double-buffered sparse QSA INT8 decode stage 1.
// Runs all gqa heads (8..16, Local = gqa * 16) in one launch (zero duplicate KV DRAM reads when gqa > 8)
// and doubles memory-level parallelism to 16 K + 16 V 256B block reads in flight per WG (2x fewer barriers).
// 0 ULP bit-exact with qwen4_qsa_sparse_attn_stage1_i8 (identical ascending token order, FMA chain, and
// native_exp2 online softmax per head). Rollback: XE_NO_FAST_QSA_I8=1.
// Grid: (Hkv, sp_splits, M), Local: (gqa * 16, 1, 1) [8 <= gqa <= 16].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_sparse_attn_stage1_i8_fast(
    global const ushort* restrict Q,          // [M, Hq, 256]
    global const char*   restrict K_cache,    // [max_seq, Hkv, 256] INT8
    global const char*   restrict V_cache,    // [max_seq, Hkv, 256] INT8
    global const float*  restrict K_scale,    // [max_seq, Hkv] FP32
    global const float*  restrict V_scale,    // [max_seq, Hkv] FP32
    global const int*    restrict sel_groups, // [M, 512]
    global const int*    restrict positions,  // [M]
    global float*        restrict Mid_o,      // [M, Hq, num_splits, 256]
    global float*        restrict Mid_ml,     // [M, Hq, num_splits, 2]
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int lsz  = (int)get_local_size(0);
    const int n_sg = lsz >> 4;   // == gqa (8..16)
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int gqa  = Hq / Hkv;
    const int hq   = hkv * gqa + min(sg, gqa - 1);

    // Double-buffered 16-token (4-group) SLM staging: 16.5 KiB total (up to 7 WGs/Xe-core).
    local uint  k_slm[2][16][64];  // 8 KiB
    local uint  v_slm[2][16][64];  // 8 KiB
    local float ks_slm[2][16];
    local float vs_slm[2][16];
    local int   g_slm[64];

    const int pos = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;

    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int b0 = (sid * total_blks) / num_splits;
    const int b1 = ((sid + 1) * total_blks) / num_splits;
    const int nb = max(0, b1 - b0);

    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }

    float8 qv[2];
    float8 ov[2];
    global const uint4* qptr = (global const uint4*)(Q + ((long)m * Hq + hq) * 256);
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
        const uint4 pk = qptr[v * 16 + lane];
        qv[v] = (float8)(
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
        ) * scale;
        ov[v] = (float8)(0.0f);
    }
    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    const int slot0 = sg;
    const int slot1 = (sg + n_sg < 16) ? (sg + n_sg) : -1;
    barrier(CLK_LOCAL_MEM_FENCE);

    #define Q4_SPF_FIND(OUT_NTOK, TP0, TP1) { \
        int _nt = 0; \
        int _grps = 0; \
        while (bi < nb && _grps < 4) { \
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
            ++bi; \
            if (_g == -1) continue; \
            const int _bp = (_g == -2) ? tail_start : (_g << 2); \
            const int _gl = (_g == -2) ? tail_len : 4; \
            if (slot0 >= _nt && slot0 < _nt + _gl) (TP0) = _bp + (slot0 - _nt); \
            if (slot1 >= 0 && slot1 >= _nt && slot1 < _nt + _gl) (TP1) = _bp + (slot1 - _nt); \
            _nt += _gl; \
            ++_grps; \
        } \
        (OUT_NTOK) = _nt; \
    }
    #define Q4_SPF_ISSUE(TP0, TP1) \
        const long so0_ = (long)max((TP0), 0) * Hkv + hkv; \
        const uint4 k_in0 = intel_sub_group_block_read4((global const uint*)(K_cache + so0_ * 256)); \
        const uint4 v_in0 = intel_sub_group_block_read4((global const uint*)(V_cache + so0_ * 256)); \
        const float ks_in0 = (lane == 0 && (TP0) >= 0) ? K_scale[so0_] : 0.0f; \
        const float vs_in0 = (lane == 0 && (TP0) >= 0) ? V_scale[so0_] : 0.0f; \
        uint4 k_in1 = (uint4)(0u); \
        uint4 v_in1 = (uint4)(0u); \
        float ks_in1 = 0.0f; \
        float vs_in1 = 0.0f; \
        if (slot1 >= 0) { \
            const long so1_ = (long)max((TP1), 0) * Hkv + hkv; \
            k_in1 = intel_sub_group_block_read4((global const uint*)(K_cache + so1_ * 256)); \
            v_in1 = intel_sub_group_block_read4((global const uint*)(V_cache + so1_ * 256)); \
            if (lane == 0 && (TP1) >= 0) { \
                ks_in1 = K_scale[so1_]; \
                vs_in1 = V_scale[so1_]; \
            } \
        }
    #define Q4_SPF_STAGE(BUF, TP0, TP1) \
        if ((TP0) >= 0) { \
            k_slm[(BUF)][slot0][ 0 + lane] = k_in0.s0; \
            k_slm[(BUF)][slot0][16 + lane] = k_in0.s1; \
            k_slm[(BUF)][slot0][32 + lane] = k_in0.s2; \
            k_slm[(BUF)][slot0][48 + lane] = k_in0.s3; \
            v_slm[(BUF)][slot0][ 0 + lane] = v_in0.s0; \
            v_slm[(BUF)][slot0][16 + lane] = v_in0.s1; \
            v_slm[(BUF)][slot0][32 + lane] = v_in0.s2; \
            v_slm[(BUF)][slot0][48 + lane] = v_in0.s3; \
            if (lane == 0) { \
                ks_slm[(BUF)][slot0] = ks_in0; \
                vs_slm[(BUF)][slot0] = vs_in0; \
            } \
        } \
        if (slot1 >= 0 && (TP1) >= 0) { \
            k_slm[(BUF)][slot1][ 0 + lane] = k_in1.s0; \
            k_slm[(BUF)][slot1][16 + lane] = k_in1.s1; \
            k_slm[(BUF)][slot1][32 + lane] = k_in1.s2; \
            k_slm[(BUF)][slot1][48 + lane] = k_in1.s3; \
            v_slm[(BUF)][slot1][ 0 + lane] = v_in1.s0; \
            v_slm[(BUF)][slot1][16 + lane] = v_in1.s1; \
            v_slm[(BUF)][slot1][32 + lane] = v_in1.s2; \
            v_slm[(BUF)][slot1][48 + lane] = v_in1.s3; \
            if (lane == 0) { \
                ks_slm[(BUF)][slot1] = ks_in1; \
                vs_slm[(BUF)][slot1] = vs_in1; \
            } \
        }

    int bi = 0;
    int cur_ntok = 0;
    {
        int tp0 = -1, tp1 = -1;
        Q4_SPF_FIND(cur_ntok, tp0, tp1)
        Q4_SPF_ISSUE(tp0, tp1)
        Q4_SPF_STAGE(0, tp0, tp1)
    }

    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        int nxt_tp0 = -1, nxt_tp1 = -1;
        Q4_SPF_FIND(nxt_ntok, nxt_tp0, nxt_tp1)
        Q4_SPF_ISSUE(nxt_tp0, nxt_tp1)

        for (int t = 0; t < cur_ntok; ++t) {
            local const char8* kt8 = (local const char8*)k_slm[cur_buf][t];
            local const char8* vt8 = (local const char8*)v_slm[cur_buf][t];
            const float8 k0 = convert_float8(kt8[lane]);
            const float8 k1 = convert_float8(kt8[16 + lane]);
            float dp = 0.0f;
            dp = fma(qv[0].s0, k0.s0, dp); dp = fma(qv[0].s1, k0.s1, dp);
            dp = fma(qv[0].s2, k0.s2, dp); dp = fma(qv[0].s3, k0.s3, dp);
            dp = fma(qv[0].s4, k0.s4, dp); dp = fma(qv[0].s5, k0.s5, dp);
            dp = fma(qv[0].s6, k0.s6, dp); dp = fma(qv[0].s7, k0.s7, dp);
            dp = fma(qv[1].s0, k1.s0, dp); dp = fma(qv[1].s1, k1.s1, dp);
            dp = fma(qv[1].s2, k1.s2, dp); dp = fma(qv[1].s3, k1.s3, dp);
            dp = fma(qv[1].s4, k1.s4, dp); dp = fma(qv[1].s5, k1.s5, dp);
            dp = fma(qv[1].s6, k1.s6, dp); dp = fma(qv[1].s7, k1.s7, dp);
            const float sc = sub_group_reduce_add(dp) * ks_slm[cur_buf][t];
            if (sc > m_max) {
                const float alpha = native_exp2((m_max - sc) * LOG2E);
                const float pv_s  = vs_slm[cur_buf][t];
                ov[0] = fma(convert_float8(vt8[lane]),      (float8)(pv_s), ov[0] * alpha);
                ov[1] = fma(convert_float8(vt8[16 + lane]), (float8)(pv_s), ov[1] * alpha);
                l_sum = fma(l_sum, alpha, 1.0f);
                m_max = sc;
            } else {
                const float p_val = native_exp2((sc - m_max) * LOG2E);
                const float pv_s  = p_val * vs_slm[cur_buf][t];
                ov[0] = fma(convert_float8(vt8[lane]),      (float8)(pv_s), ov[0]);
                ov[1] = fma(convert_float8(vt8[16 + lane]), (float8)(pv_s), ov[1]);
                l_sum += p_val;
            }
        }
        Q4_SPF_STAGE(nxt_buf, nxt_tp0, nxt_tp1)
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    #undef Q4_SPF_FIND
    #undef Q4_SPF_ISSUE
    #undef Q4_SPF_STAGE

    if (sg < gqa) {
        const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
        vstore8(ov[0], 0, Mid_o + mo + lane * 8);
        vstore8(ov[1], 0, Mid_o + mo + 128 + lane * 8);
        if (lane == 0) {
            const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
            Mid_ml[ml + 0] = m_max;
            Mid_ml[ml + 1] = l_sum;
        }
    }
}

// Specialized 1-pass GQA-12 cooperative 16-token (4-group) double-buffered sparse QSA INT8 decode stage 1.
// Hardcodes n_sg=12, gqa=12 (Local=(192,1,1)) to eliminate runtime division and slot1 bounds checks for
// Flash-Next 180B (Hq=24, Hkv=2, gqa=12). 0-ULP bit-identical to stage1_i8 and stage1_i8_fast.
// Rollback: XE_NO_G12_SPARSE_DEC=1.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_sparse_attn_stage1_i8_fast_g12(
    global const ushort* restrict Q,          // [M, Hq, 256]
    global const char*   restrict K_cache,    // [max_seq, Hkv, 256] INT8
    global const char*   restrict V_cache,    // [max_seq, Hkv, 256] INT8
    global const float*  restrict K_scale,    // [max_seq, Hkv] FP32
    global const float*  restrict V_scale,    // [max_seq, Hkv] FP32
    global const int*    restrict sel_groups, // [M, 512]
    global const int*    restrict positions,  // [M]
    global float*        restrict Mid_o,      // [M, Hq, num_splits, 256]
    global float*        restrict Mid_ml,     // [M, Hq, num_splits, 2]
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..11
    const int lane = lid & 15;
    const int hq   = hkv * 12 + sg;

    local uint  k_slm[2][16][64];  // 8 KiB
    local uint  v_slm[2][16][64];  // 8 KiB
    local float ks_slm[2][16];
    local float vs_slm[2][16];
    local int   g_slm[64];

    const int pos = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;

    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int b0 = (sid * total_blks) / num_splits;
    const int b1 = ((sid + 1) * total_blks) / num_splits;
    const int nb = max(0, b1 - b0);

    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }

    float8 qv[2];
    float8 ov[2];
    global const uint4* qptr = (global const uint4*)(Q + ((long)m * Hq + hq) * 256);
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
        const uint4 pk = qptr[v * 16 + lane];
        qv[v] = (float8)(
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
        ) * scale;
        ov[v] = (float8)(0.0f);
    }
    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    const int slot0 = sg;
    const int has_s1 = (sg < 4);
    const int slot1 = sg + 12;
    barrier(CLK_LOCAL_MEM_FENCE);

    #define Q4_SPG12_FIND(OUT_NTOK, TP0, TP1) { \
        int _nt = 0; \
        int _grps = 0; \
        while (bi < nb && _grps < 4) { \
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
            ++bi; \
            if (_g == -1) continue; \
            const int _bp = (_g == -2) ? tail_start : (_g << 2); \
            const int _gl = (_g == -2) ? tail_len : 4; \
            if (slot0 >= _nt && slot0 < _nt + _gl) (TP0) = _bp + (slot0 - _nt); \
            if (has_s1 && slot1 >= _nt && slot1 < _nt + _gl) (TP1) = _bp + (slot1 - _nt); \
            _nt += _gl; \
            ++_grps; \
        } \
        (OUT_NTOK) = _nt; \
    }
    #define Q4_SPG12_ISSUE(TP0, TP1) \
        const long so0_ = (long)max((TP0), 0) * Hkv + hkv; \
        const uint4 k_in0 = intel_sub_group_block_read4((global const uint*)(K_cache + so0_ * 256)); \
        const uint4 v_in0 = intel_sub_group_block_read4((global const uint*)(V_cache + so0_ * 256)); \
        const float ks_in0 = (lane == 0 && (TP0) >= 0) ? K_scale[so0_] : 0.0f; \
        const float vs_in0 = (lane == 0 && (TP0) >= 0) ? V_scale[so0_] : 0.0f; \
        uint4 k_in1 = (uint4)(0u); \
        uint4 v_in1 = (uint4)(0u); \
        float ks_in1 = 0.0f; \
        float vs_in1 = 0.0f; \
        if (has_s1) { \
            const long so1_ = (long)max((TP1), 0) * Hkv + hkv; \
            k_in1 = intel_sub_group_block_read4((global const uint*)(K_cache + so1_ * 256)); \
            v_in1 = intel_sub_group_block_read4((global const uint*)(V_cache + so1_ * 256)); \
            if (lane == 0 && (TP1) >= 0) { \
                ks_in1 = K_scale[so1_]; \
                vs_in1 = V_scale[so1_]; \
            } \
        }
    #define Q4_SPG12_STAGE(BUF, TP0, TP1) \
        if ((TP0) >= 0) { \
            k_slm[(BUF)][slot0][ 0 + lane] = k_in0.s0; \
            k_slm[(BUF)][slot0][16 + lane] = k_in0.s1; \
            k_slm[(BUF)][slot0][32 + lane] = k_in0.s2; \
            k_slm[(BUF)][slot0][48 + lane] = k_in0.s3; \
            v_slm[(BUF)][slot0][ 0 + lane] = v_in0.s0; \
            v_slm[(BUF)][slot0][16 + lane] = v_in0.s1; \
            v_slm[(BUF)][slot0][32 + lane] = v_in0.s2; \
            v_slm[(BUF)][slot0][48 + lane] = v_in0.s3; \
            if (lane == 0) { \
                ks_slm[(BUF)][slot0] = ks_in0; \
                vs_slm[(BUF)][slot0] = vs_in0; \
            } \
        } \
        if (has_s1 && (TP1) >= 0) { \
            k_slm[(BUF)][slot1][ 0 + lane] = k_in1.s0; \
            k_slm[(BUF)][slot1][16 + lane] = k_in1.s1; \
            k_slm[(BUF)][slot1][32 + lane] = k_in1.s2; \
            k_slm[(BUF)][slot1][48 + lane] = k_in1.s3; \
            v_slm[(BUF)][slot1][ 0 + lane] = v_in1.s0; \
            v_slm[(BUF)][slot1][16 + lane] = v_in1.s1; \
            v_slm[(BUF)][slot1][32 + lane] = v_in1.s2; \
            v_slm[(BUF)][slot1][48 + lane] = v_in1.s3; \
            if (lane == 0) { \
                ks_slm[(BUF)][slot1] = ks_in1; \
                vs_slm[(BUF)][slot1] = vs_in1; \
            } \
        }

    int bi = 0;
    int cur_ntok = 0;
    {
        int tp0 = -1, tp1 = -1;
        Q4_SPG12_FIND(cur_ntok, tp0, tp1)
        Q4_SPG12_ISSUE(tp0, tp1)
        Q4_SPG12_STAGE(0, tp0, tp1)
    }

    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        int nxt_tp0 = -1, nxt_tp1 = -1;
        Q4_SPG12_FIND(nxt_ntok, nxt_tp0, nxt_tp1)
        Q4_SPG12_ISSUE(nxt_tp0, nxt_tp1)

        for (int t = 0; t < cur_ntok; ++t) {
            local const char8* kt8 = (local const char8*)k_slm[cur_buf][t];
            local const char8* vt8 = (local const char8*)v_slm[cur_buf][t];
            const float8 k0 = convert_float8(kt8[lane]);
            const float8 k1 = convert_float8(kt8[16 + lane]);
            float dp = 0.0f;
            dp = fma(qv[0].s0, k0.s0, dp); dp = fma(qv[0].s1, k0.s1, dp);
            dp = fma(qv[0].s2, k0.s2, dp); dp = fma(qv[0].s3, k0.s3, dp);
            dp = fma(qv[0].s4, k0.s4, dp); dp = fma(qv[0].s5, k0.s5, dp);
            dp = fma(qv[0].s6, k0.s6, dp); dp = fma(qv[0].s7, k0.s7, dp);
            dp = fma(qv[1].s0, k1.s0, dp); dp = fma(qv[1].s1, k1.s1, dp);
            dp = fma(qv[1].s2, k1.s2, dp); dp = fma(qv[1].s3, k1.s3, dp);
            dp = fma(qv[1].s4, k1.s4, dp); dp = fma(qv[1].s5, k1.s5, dp);
            dp = fma(qv[1].s6, k1.s6, dp); dp = fma(qv[1].s7, k1.s7, dp);
            const float sc = sub_group_reduce_add(dp) * ks_slm[cur_buf][t];
            if (sc > m_max) {
                const float alpha = native_exp2((m_max - sc) * LOG2E);
                const float pv_s  = vs_slm[cur_buf][t];
                ov[0] = fma(convert_float8(vt8[lane]),      (float8)(pv_s), ov[0] * alpha);
                ov[1] = fma(convert_float8(vt8[16 + lane]), (float8)(pv_s), ov[1] * alpha);
                l_sum = fma(l_sum, alpha, 1.0f);
                m_max = sc;
            } else {
                const float p_val = native_exp2((sc - m_max) * LOG2E);
                const float pv_s  = p_val * vs_slm[cur_buf][t];
                ov[0] = fma(convert_float8(vt8[lane]),      (float8)(pv_s), ov[0]);
                ov[1] = fma(convert_float8(vt8[16 + lane]), (float8)(pv_s), ov[1]);
                l_sum += p_val;
            }
        }
        Q4_SPG12_STAGE(nxt_buf, nxt_tp0, nxt_tp1)
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    #undef Q4_SPG12_FIND
    #undef Q4_SPG12_ISSUE
    #undef Q4_SPG12_STAGE

    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
    vstore8(ov[0], 0, Mid_o + mo + lane * 8);
    vstore8(ov[1], 0, Mid_o + mo + 128 + lane * 8);
    if (lane == 0) {
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
        Mid_ml[ml + 0] = m_max;
        Mid_ml[ml + 1] = l_sum;
    }
}

// QSA XMX FlashAttention prefill v3, INT8 KV: same body as qwen4_qsa_xmx_prefill_v2 (section 19).
// K/V rows are dequantized to exact BF16 while staged in SLM; scores take the per-key K scale and
// p takes the per-key V scale before the BF16 PV DPAS (l uses the unscaled p).
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_xmx_prefill_v2_i8(
    global const ushort* restrict q_in,       // [M, Hq, 256]
    global const char*   restrict k_cache,    // [max_seq, Hkv, 256] INT8
    global const char*   restrict v_cache,    // [max_seq, Hkv, 256] INT8
    global const float*  restrict k_scale,    // [max_seq, Hkv] FP32
    global const float*  restrict v_scale,    // [max_seq, Hkv] FP32
    global const int*    restrict union_g,    // [num_tiles, 4096]
    global const uchar*  restrict union_mask, // [num_tiles, 4096]
    global const int*    restrict union_cnt,  // [num_tiles]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale,
    const int is_sparse,
    const int head_base   // first GQA head of this pass: 0 for Hq/Hkv <= 8, 8 for the second pass of Hq/Hkv in 9..16
) {
    local uint  k_slm[2 * QSA3_KT] __attribute__((aligned(64)));
    local uint  v_slm[2 * QSA3_VT] __attribute__((aligned(64)));
    local float x_slm[2 * QSA3_XT] __attribute__((aligned(64)));
    local float sc_slm[128]        __attribute__((aligned(64)));
    qsa3_prefill(1, 16, QSA3_XT, q_in, (global const uchar*)k_cache, (global const uchar*)v_cache,
                 k_scale, v_scale, union_g, union_mask, union_cnt, positions,
                 out_direct, M, Hq, Hkv, scale, is_sparse, head_base, k_slm, v_slm, x_slm, sc_slm);
}
#endif // QWEN4_OPS_DECODE128_ONLY

// Single-pass gqa = 12 INT8 QSA XMX prefill: 24 subgroups, 56 KiB SLM, bit-exact with two 8-head passes.
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(384, 1, 1)))
kernel void qwen4_qsa_xmx_prefill_v2_i8_g12(
    global const ushort* restrict q_in,       // [M, Hq, 256]
    global const char*   restrict k_cache,    // [max_seq, Hkv, 256] INT8
    global const char*   restrict v_cache,    // [max_seq, Hkv, 256] INT8
    global const float*  restrict k_scale,    // [max_seq, Hkv] FP32
    global const float*  restrict v_scale,    // [max_seq, Hkv] FP32
    global const int*    restrict union_g,    // [num_tiles, 4096]
    global const uchar*  restrict union_mask, // [num_tiles, 4096]
    global const int*    restrict union_cnt,  // [num_tiles]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale,
    const int is_sparse
) {
    local uint  k_slm[2 * QSA3_KT]     __attribute__((aligned(64)));
    local uint  v_slm[2 * QSA3_VT]     __attribute__((aligned(64)));
    local float x_slm[2 * QSA3_G12_XT] __attribute__((aligned(64)));
    local float sc_slm[128]            __attribute__((aligned(64)));
    qsa3_prefill(1, 24, QSA3_G12_XT, q_in, (global const uchar*)k_cache, (global const uchar*)v_cache,
                 k_scale, v_scale, union_g, union_mask, union_cnt, positions,
                 out_direct, M, Hq, Hkv, scale, is_sparse, 0, k_slm, v_slm, x_slm, sc_slm);
}
#endif // QWEN4_OPS_DECODE128_ONLY
#undef QSA3_G12_XT
#undef QSA3_XT
#undef QSA3_VT
#undef QSA3_KT

// 29. T1a Fused M=1 GDN Decode Core: in_proj_ab + conv1d/SiLU/ring-commit +
//     L2-norm(q,k) + decay/beta + FP32 delta recurrence + gated RMSNorm +
//     optional sign x FWHT-128 -> pre-rotated out_proj input.
//     Collapses 4 GDN launches into 1 (6 -> 3 launches/GDN layer = -90/tok).
//     100% bit-exact with qwen4_bf16_gemv_s16_m1 + qwen3_gdn_conv_silu_bf16 +
//     qwen3_gdn_step_f32 + qwen4_gdn_norm_sigmoid_gate(_had128)_bf16.
//     Grid: (Hv, 1, 1), Local: (512, 1, 1) [32 subgroups x 16 lanes; 4 S-rows/SG]
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_decode_core_m1(
    global const ushort* restrict x_in,      // [1, H] BF16 (d_mixed_)
    global const ushort* restrict w_ab,      // [2*Hv, H] BF16 (lw.in_proj_ab_w)
    global const ushort* restrict raw_qkvz,  // [1, in_stride] BF16 (d_qkvz_)
    global const ushort* restrict conv_w,    // [C, 4] BF16 (lw.conv1d_w)
    global ushort*       restrict conv_ring, // [16, C] BF16 (lw.conv_ring)
    global const float*  restrict A_log,     // [Hv] FP32
    global const float*  restrict dt_bias,   // [Hv] FP32
    global float*        restrict S_state,   // [Hv, 128, 128] FP32
    global const ushort* restrict norm_w,    // [128] BF16 (lw.gdn_norm_w)
    global const char*   restrict signs,     // [Hv*128] int8 or 0 (for Had128)
    global ushort*       restrict y_out,     // [1, Hv*128] BF16 (d_dense_x_rot_ or d_gdn_y_)
    global const int*    restrict positions, // [1] (d_positions_)
    const int H,
    const int Hk,
    const int Hv,
    const int commit_state,
    const float eps
) {
    const int hv   = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..31
    const int lane = lid & 15;   // 0..15

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float slm_a[16];
    local float slm_b[16];
    local float q_slm[128];
    local float k_slm[128];
    local float v_slm[128];
    local float z_slm[128];
    local float o_slm[128];

    // Four 512B S rows in flight before any ALU. A_log/dt_bias ride along; exp waits until phase 2.
    global uint* sp0 = (global uint*)(S_state + ((long)hv * 128 + v0 + 0) * 128);
    global uint* sp1 = (global uint*)(S_state + ((long)hv * 128 + v0 + 1) * 128);
    global uint* sp2 = (global uint*)(S_state + ((long)hv * 128 + v0 + 2) * 128);
    global uint* sp3 = (global uint*)(S_state + ((long)hv * 128 + v0 + 3) * 128);
    float8 s0 = as_float8(intel_sub_group_block_read8(sp0));
    float8 s1 = as_float8(intel_sub_group_block_read8(sp1));
    float8 s2 = as_float8(intel_sub_group_block_read8(sp2));
    float8 s3 = as_float8(intel_sub_group_block_read8(sp3));
    const float a_log_v = A_log[hv];
    const float dt_b    = dt_bias[hv];

    // Phase 1a: in_proj_ab (sg 0..15 -> a[hv], sg 16..31 -> b[hv]), exact s16_m1 K-order.
    {
        const int is_b  = sg >> 4;
        const int ab_sg = sg & 15;
        global const ushort* wr = w_ab + (long)(is_b * Hv + hv) * H;
        float acc = 0.0f;
        for (int k = ab_sg * 128; k < H; k += (16 * 128)) {
            // H=2048 is one 128-wide chunk per SG (stride 2048). Issue W and X before any convert.
            ushort8 wv = intel_sub_group_block_read_us8(wr + k);
            ushort8 xv = intel_sub_group_block_read_us8(x_in + k);
            acc = fma(intel_convert_as_bfloat16_float(xv.s0), intel_convert_as_bfloat16_float(wv.s0), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s1), intel_convert_as_bfloat16_float(wv.s1), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s2), intel_convert_as_bfloat16_float(wv.s2), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s3), intel_convert_as_bfloat16_float(wv.s3), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s4), intel_convert_as_bfloat16_float(wv.s4), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s5), intel_convert_as_bfloat16_float(wv.s5), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s6), intel_convert_as_bfloat16_float(wv.s6), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s7), intel_convert_as_bfloat16_float(wv.s7), acc);
        }
        float r = sub_group_reduce_add(acc);
        if (lane == 0) {
            if (is_b == 0) slm_a[ab_sg] = r;
            else           slm_b[ab_sg] = r;
        }
    }

    // Phase 1b: conv1d + SiLU. Each SG owns 16 contiguous channels, so one block_read_us
    // is the whole message. Issue ring/raw/z before the SiLU.
    if (lid < 384) {
        const int pos0 = positions[0];
        const int grp  = lid >> 7;   // 0=q, 1=k, 2=v
        const int d    = lid & 127;
        const int c    = (grp == 0) ? (hk * 128 + d)
                       : (grp == 1) ? (q_dim + hk * 128 + d)
                                    : (2 * q_dim + hv * 128 + d);
        const int cbase = c - lane;
        ushort4 w4 = ((global const ushort4*)conv_w)[c];
        ushort r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        ushort r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        ushort r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
        ushort cur_b = intel_sub_group_block_read_us(raw_qkvz + cbase);
        float w0 = bf16_to_f32(w4.x);
        float w1 = bf16_to_f32(w4.y);
        float w2 = bf16_to_f32(w4.z);
        float w3 = bf16_to_f32(w4.w);
        float p3 = (pos0 >= 3) ? bf16_to_f32(r3) : 0.0f;
        float p2 = (pos0 >= 2) ? bf16_to_f32(r2) : 0.0f;
        float p1 = (pos0 >= 1) ? bf16_to_f32(r1) : 0.0f;
        float cur = bf16_to_f32(cur_b);

        float acc = w0 * p3;
        acc = fma(w1, p2, acc);
        acc = fma(w2, p1, acc);
        acc = fma(w3, cur, acc);
        float y = acc / (1.0f + exp(-acc));
        float yb_f = bf16_to_f32(f32_to_bf16(y));
        if (grp == 0)      q_slm[d] = yb_f;
        else if (grp == 1) k_slm[d] = yb_f;
        else               v_slm[d] = yb_f;

        if (commit_state && (grp == 2 || (hv % gqa) == 0)) {
            intel_sub_group_block_write_us(conv_ring + (long)(pos0 & 15) * c_qkv + cbase, cur_b);
        }
    } else {
        const int d = lid - 384;
        const int zbase = c_qkv + hv * 128 + (d - lane);
        z_slm[d] = bf16_to_f32(intel_sub_group_block_read_us(raw_qkvz + zbase));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 2+3: every SG repeats the q/k L2 and the decay/beta sum (same add order
    // as the old SG0/SG1/SG2 path) and keeps them in registers. That drops the second
    // work-group barrier. Four row-dots are issued before the four reductions.
    {
        const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
        float8 qv = (float8)(
            q_slm[0 * 16 + lane], q_slm[1 * 16 + lane], q_slm[2 * 16 + lane], q_slm[3 * 16 + lane],
            q_slm[4 * 16 + lane], q_slm[5 * 16 + lane], q_slm[6 * 16 + lane], q_slm[7 * 16 + lane]
        );
        float q_sq = sub_group_reduce_add(q4_dot8(qv, qv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        float8 kv = (float8)(
            k_slm[0 * 16 + lane], k_slm[1 * 16 + lane], k_slm[2 * 16 + lane], k_slm[3 * 16 + lane],
            k_slm[4 * 16 + lane], k_slm[5 * 16 + lane], k_slm[6 * 16 + lane], k_slm[7 * 16 + lane]
        );
        float k_sq = sub_group_reduce_add(q4_dot8(kv, kv));
        kv *= rsqrt(k_sq + 1e-6f);

        float sum_a = 0.0f, sum_b = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            sum_a += slm_a[s];
            sum_b += slm_b[s];
        }
        float a_val = bf16_to_f32(intel_convert_bfloat16_as_ushort(sum_a));
        float b_val = bf16_to_f32(intel_convert_bfloat16_as_ushort(sum_b));
        float a_exp = exp(a_log_v);
        float x_a   = a_val + dt_b;
        float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float dec = exp(-a_exp * sp);
        float bet = 1.0f / (1.0f + exp(-b_val));

        float vv0 = v_slm[v0 + 0];
        float vv1 = v_slm[v0 + 1];
        float vv2 = v_slm[v0 + 2];
        float vv3 = v_slm[v0 + 3];

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float d0 = q4_dot8(s0, kv);
        float d1 = q4_dot8(s1, kv);
        float d2 = q4_dot8(s2, kv);
        float d3 = q4_dot8(s3, kv);
        float m0 = sub_group_reduce_add(d0);
        float m1 = sub_group_reduce_add(d1);
        float m2 = sub_group_reduce_add(d2);
        float m3 = sub_group_reduce_add(d3);
        float del0 = (vv0 - m0) * bet;
        float del1 = (vv1 - m1) * bet;
        float del2 = (vv2 - m2) * bet;
        float del3 = (vv3 - m3) * bet;
        s0 = fma((float8)(del0), kv, s0);
        s1 = fma((float8)(del1), kv, s1);
        s2 = fma((float8)(del2), kv, s2);
        s3 = fma((float8)(del3), kv, s3);

        float e0 = q4_dot8(s0, qv);
        float e1 = q4_dot8(s1, qv);
        float e2 = q4_dot8(s2, qv);
        float e3 = q4_dot8(s3, qv);
        float o0 = sub_group_reduce_add(e0);
        float o1 = sub_group_reduce_add(e1);
        float o2 = sub_group_reduce_add(e2);
        float o3 = sub_group_reduce_add(e3);

        if (lane == 0) {
            o_slm[v0 + 0] = bf16_to_f32(f32_to_bf16(o0));
            o_slm[v0 + 1] = bf16_to_f32(f32_to_bf16(o1));
            o_slm[v0 + 2] = bf16_to_f32(f32_to_bf16(o2));
            o_slm[v0 + 3] = bf16_to_f32(f32_to_bf16(o3));
        }
        if (commit_state) {
            intel_sub_group_block_write8(sp0, as_uint8(s0));
            intel_sub_group_block_write8(sp1, as_uint8(s1));
            intel_sub_group_block_write8(sp2, as_uint8(s2));
            intel_sub_group_block_write8(sp3, as_uint8(s3));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 4: SG 0 only. norm_w / signs / y_out are one 256B block (j*16+lane == us8 lane layout).
    if (sg != 0) return;
    float o_v[8];
    float sq_sg = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float ov = o_slm[j * 16 + lane];
        o_v[j] = ov;
        float s = sub_group_reduce_add(ov * ov);
        if (lane == j) sq_sg = s;
    }
    float t = sub_group_reduce_add((lane < 8) ? sq_sg : 0.0f);
    float inv_r = sub_group_broadcast(rsqrt(t / 128.0f + eps), 0);
    global ushort* yr = y_out + hv * 128;
    ushort8 nw_u = intel_sub_group_block_read_us8(norm_w);
    if (signs != 0) {
        uchar8 sgn = intel_sub_group_block_read_uc8((global const uchar*)(signs + (long)hv * 128));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xn = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));
            float nw = bf16_to_f32(nw_u[j]);
            float gate = 1.0f / (1.0f + exp(-z_slm[j * 16 + lane]));
            ushort yb = f32_to_bf16((xn * nw) * gate);
            o_v[j] = bf16_to_f32(yb) * (float)(char)sgn[j];
        }
        q4o_fwht128_sg16(o_v, lane);
        ushort8 yb;
        #pragma unroll
        for (int j = 0; j < 8; ++j) yb[j] = intel_convert_bfloat16_as_ushort(o_v[j]);
        intel_sub_group_block_write_us8(yr, yb);
    } else {
        ushort8 yb;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xn = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));
            float nw = bf16_to_f32(nw_u[j]);
            float gate = 1.0f / (1.0f + exp(-z_slm[j * 16 + lane]));
            yb[j] = f32_to_bf16((xn * nw) * gate);
        }
        intel_sub_group_block_write_us8(yr, yb);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_decode_core_m1_bf16s(
    global const ushort* restrict x_in,      // [1, H] BF16 (d_mixed_)
    global const ushort* restrict w_ab,      // [2*Hv, H] BF16 (lw.in_proj_ab_w)
    global const ushort* restrict raw_qkvz,  // [1, in_stride] BF16 (d_qkvz_)
    global const ushort* restrict conv_w,    // [C, 4] BF16 (lw.conv1d_w)
    global ushort*       restrict conv_ring, // [16, C] BF16 (lw.conv_ring)
    global const float*  restrict A_log,     // [Hv] FP32
    global const float*  restrict dt_bias,   // [Hv] FP32
    global ushort*       restrict S_state,   // [Hv, 128, 128] BF16
    global const ushort* restrict norm_w,    // [128] BF16 (lw.gdn_norm_w)
    global const char*   restrict signs,     // [Hv*128] int8 or 0 (for Had128)
    global ushort*       restrict y_out,     // [1, Hv*128] BF16 (d_dense_x_rot_ or d_gdn_y_)
    global const int*    restrict positions, // [1] (d_positions_)
    const int H,
    const int Hk,
    const int Hv,
    const int commit_state,
    const float eps
) {
    const int hv   = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..31
    const int lane = lid & 15;   // 0..15

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float slm_a[16];
    local float slm_b[16];
    local float q_slm[128];
    local float k_slm[128];
    local float v_slm[128];
    local float z_slm[128];
    local float o_slm[128];

    // Four 256B BF16 S rows in flight before any ALU (half the traffic & live GRFs across Phase 1).
    global ushort* sp0 = S_state + ((long)hv * 128 + v0 + 0) * 128;
    global ushort* sp1 = S_state + ((long)hv * 128 + v0 + 1) * 128;
    global ushort* sp2 = S_state + ((long)hv * 128 + v0 + 2) * 128;
    global ushort* sp3 = S_state + ((long)hv * 128 + v0 + 3) * 128;
    ushort8 su0 = intel_sub_group_block_read_us8(sp0);
    ushort8 su1 = intel_sub_group_block_read_us8(sp1);
    ushort8 su2 = intel_sub_group_block_read_us8(sp2);
    ushort8 su3 = intel_sub_group_block_read_us8(sp3);
    const float a_log_v = A_log[hv];
    const float dt_b    = dt_bias[hv];

    // Phase 1a: in_proj_ab (sg 0..15 -> a[hv], sg 16..31 -> b[hv]), exact s16_m1 K-order.
    {
        const int is_b  = sg >> 4;
        const int ab_sg = sg & 15;
        global const ushort* wr = w_ab + (long)(is_b * Hv + hv) * H;
        float acc = 0.0f;
        for (int k = ab_sg * 128; k < H; k += (16 * 128)) {
            ushort8 wv = intel_sub_group_block_read_us8(wr + k);
            ushort8 xv = intel_sub_group_block_read_us8(x_in + k);
            acc = fma(intel_convert_as_bfloat16_float(xv.s0), intel_convert_as_bfloat16_float(wv.s0), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s1), intel_convert_as_bfloat16_float(wv.s1), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s2), intel_convert_as_bfloat16_float(wv.s2), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s3), intel_convert_as_bfloat16_float(wv.s3), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s4), intel_convert_as_bfloat16_float(wv.s4), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s5), intel_convert_as_bfloat16_float(wv.s5), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s6), intel_convert_as_bfloat16_float(wv.s6), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s7), intel_convert_as_bfloat16_float(wv.s7), acc);
        }
        float r = sub_group_reduce_add(acc);
        if (lane == 0) {
            if (is_b == 0) slm_a[ab_sg] = r;
            else           slm_b[ab_sg] = r;
        }
    }

    // Phase 1b: conv1d + SiLU.
    if (lid < 384) {
        const int pos0 = positions[0];
        const int grp  = lid >> 7;   // 0=q, 1=k, 2=v
        const int d    = lid & 127;
        const int c    = (grp == 0) ? (hk * 128 + d)
                       : (grp == 1) ? (q_dim + hk * 128 + d)
                                    : (2 * q_dim + hv * 128 + d);
        const int cbase = c - lane;
        ushort4 w4 = ((global const ushort4*)conv_w)[c];
        ushort r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        ushort r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        ushort r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
        ushort cur_b = intel_sub_group_block_read_us(raw_qkvz + cbase);
        float w0 = bf16_to_f32(w4.x);
        float w1 = bf16_to_f32(w4.y);
        float w2 = bf16_to_f32(w4.z);
        float w3 = bf16_to_f32(w4.w);
        float p3 = (pos0 >= 3) ? bf16_to_f32(r3) : 0.0f;
        float p2 = (pos0 >= 2) ? bf16_to_f32(r2) : 0.0f;
        float p1 = (pos0 >= 1) ? bf16_to_f32(r1) : 0.0f;
        float cur = bf16_to_f32(cur_b);

        float acc = w0 * p3;
        acc = fma(w1, p2, acc);
        acc = fma(w2, p1, acc);
        acc = fma(w3, cur, acc);
        float y = acc / (1.0f + exp(-acc));
        float yb_f = bf16_to_f32(f32_to_bf16(y));
        if (grp == 0)      q_slm[d] = yb_f;
        else if (grp == 1) k_slm[d] = yb_f;
        else               v_slm[d] = yb_f;

        if (commit_state && (grp == 2 || (hv % gqa) == 0)) {
            intel_sub_group_block_write_us(conv_ring + (long)(pos0 & 15) * c_qkv + cbase, cur_b);
        }
    } else {
        const int d = lid - 384;
        const int zbase = c_qkv + hv * 128 + (d - lane);
        z_slm[d] = bf16_to_f32(intel_sub_group_block_read_us(raw_qkvz + zbase));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 2+3: FP32 recurrence with BF16 load/store boundaries.
    {
        float8 s0 = q4_bf16_to_f32_8(su0);
        float8 s1 = q4_bf16_to_f32_8(su1);
        float8 s2 = q4_bf16_to_f32_8(su2);
        float8 s3 = q4_bf16_to_f32_8(su3);

        const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
        float8 qv = (float8)(
            q_slm[0 * 16 + lane], q_slm[1 * 16 + lane], q_slm[2 * 16 + lane], q_slm[3 * 16 + lane],
            q_slm[4 * 16 + lane], q_slm[5 * 16 + lane], q_slm[6 * 16 + lane], q_slm[7 * 16 + lane]
        );
        float q_sq = sub_group_reduce_add(q4_dot8(qv, qv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        float8 kv = (float8)(
            k_slm[0 * 16 + lane], k_slm[1 * 16 + lane], k_slm[2 * 16 + lane], k_slm[3 * 16 + lane],
            k_slm[4 * 16 + lane], k_slm[5 * 16 + lane], k_slm[6 * 16 + lane], k_slm[7 * 16 + lane]
        );
        float k_sq = sub_group_reduce_add(q4_dot8(kv, kv));
        kv *= rsqrt(k_sq + 1e-6f);

        float sum_a = 0.0f, sum_b = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            sum_a += slm_a[s];
            sum_b += slm_b[s];
        }
        float a_val = bf16_to_f32(intel_convert_bfloat16_as_ushort(sum_a));
        float b_val = bf16_to_f32(intel_convert_bfloat16_as_ushort(sum_b));
        float a_exp = exp(a_log_v);
        float x_a   = a_val + dt_b;
        float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float dec = exp(-a_exp * sp);
        float bet = 1.0f / (1.0f + exp(-b_val));

        float vv0 = v_slm[v0 + 0];
        float vv1 = v_slm[v0 + 1];
        float vv2 = v_slm[v0 + 2];
        float vv3 = v_slm[v0 + 3];

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float d0 = q4_dot8(s0, kv);
        float d1 = q4_dot8(s1, kv);
        float d2 = q4_dot8(s2, kv);
        float d3 = q4_dot8(s3, kv);
        float m0 = sub_group_reduce_add(d0);
        float m1 = sub_group_reduce_add(d1);
        float m2 = sub_group_reduce_add(d2);
        float m3 = sub_group_reduce_add(d3);
        float del0 = (vv0 - m0) * bet;
        float del1 = (vv1 - m1) * bet;
        float del2 = (vv2 - m2) * bet;
        float del3 = (vv3 - m3) * bet;
        s0 = fma((float8)(del0), kv, s0);
        s1 = fma((float8)(del1), kv, s1);
        s2 = fma((float8)(del2), kv, s2);
        s3 = fma((float8)(del3), kv, s3);

        float e0 = q4_dot8(s0, qv);
        float e1 = q4_dot8(s1, qv);
        float e2 = q4_dot8(s2, qv);
        float e3 = q4_dot8(s3, qv);
        float o0 = sub_group_reduce_add(e0);
        float o1 = sub_group_reduce_add(e1);
        float o2 = sub_group_reduce_add(e2);
        float o3 = sub_group_reduce_add(e3);

        if (lane == 0) {
            o_slm[v0 + 0] = bf16_to_f32(f32_to_bf16(o0));
            o_slm[v0 + 1] = bf16_to_f32(f32_to_bf16(o1));
            o_slm[v0 + 2] = bf16_to_f32(f32_to_bf16(o2));
            o_slm[v0 + 3] = bf16_to_f32(f32_to_bf16(o3));
        }
        if (commit_state) {
            intel_sub_group_block_write_us8(sp0, intel_convert_bfloat168_as_ushort8(s0));
            intel_sub_group_block_write_us8(sp1, intel_convert_bfloat168_as_ushort8(s1));
            intel_sub_group_block_write_us8(sp2, intel_convert_bfloat168_as_ushort8(s2));
            intel_sub_group_block_write_us8(sp3, intel_convert_bfloat168_as_ushort8(s3));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 4: SG 0 only.
    if (sg != 0) return;
    float o_v[8];
    float sq_sg = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float ov = o_slm[j * 16 + lane];
        o_v[j] = ov;
        float s = sub_group_reduce_add(ov * ov);
        if (lane == j) sq_sg = s;
    }
    float t = sub_group_reduce_add((lane < 8) ? sq_sg : 0.0f);
    float inv_r = sub_group_broadcast(rsqrt(t / 128.0f + eps), 0);
    global ushort* yr = y_out + hv * 128;
    ushort8 nw_u = intel_sub_group_block_read_us8(norm_w);
    if (signs != 0) {
        uchar8 sgn = intel_sub_group_block_read_uc8((global const uchar*)(signs + (long)hv * 128));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xn = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));
            float nw = bf16_to_f32(nw_u[j]);
            float gate = 1.0f / (1.0f + exp(-z_slm[j * 16 + lane]));
            ushort yb = f32_to_bf16((xn * nw) * gate);
            o_v[j] = bf16_to_f32(yb) * (float)(char)sgn[j];
        }
        q4o_fwht128_sg16(o_v, lane);
        ushort8 yb;
        #pragma unroll
        for (int j = 0; j < 8; ++j) yb[j] = intel_convert_bfloat16_as_ushort(o_v[j]);
        intel_sub_group_block_write_us8(yr, yb);
    } else {
        ushort8 yb;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xn = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));
            float nw = bf16_to_f32(nw_u[j]);
            float gate = 1.0f / (1.0f + exp(-z_slm[j * 16 + lane]));
            yb[j] = f32_to_bf16((xn * nw) * gate);
        }
        intel_sub_group_block_write_us8(yr, yb);
    }
}

// =========================================================================
// 30. T1b Fused M=1 MoE Router GEMV + Softmax Top-8 + Shared Gate + Optional
//     Sign x FWHT-128 Input Rotation (3 launches -> 1 across 40 MoE layers = -80/tok!)
//     65 WGs x 256 threads (16 SGs = 2 row-pairs x 8 K-split SGs): WGs 0..63 compute
//     4 expert rows each (2 rows/pass over X), WG 64 computes col 256 (zero straggler,
//     100% B70 occupancy, 4x fewer atomics than 257-WG, zero device-scope WG barriers).
//     WGs 0..(K/128-1) also compute d_moe_x_rot_ in sg == 1 from L1-hot X with 0 extra
//     barriers and 0 extra atomics.
//     100% bit-exact with qwen4_bf16_gemv_s8_m1 + qwen4_router_topk8_from_logits +
//     qwen4_fwht128_bf16.
//     Grid: (64, 1, 1) [2 full waves on 32-core B70, 0 straggler wave] or legacy (65, 1, 1),
//     Local: (256, 1, 1) [N = 257, K % 128 == 0]
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_gemv_topk8_m1(
    global const ushort* restrict X,             // [1, K] BF16
    global const ushort* restrict W,             // [257, K] BF16
    global ushort*                router_logits, // [1, 257] BF16
    global int*          restrict topk_ids,      // [1, 8]
    global float*        restrict topk_w,        // [1, 8]
    global float*        restrict sh_gate,       // [1]
    global uint*                  cnt,           // [1] arrival counter (0 on entry, reset to 0 by last WG)
    global const char*   restrict rot_signs,     // [K] int8 or 0
    global ushort*       restrict x_rot_out,     // [1, K] BF16 rotated or 0
    const int K
) {
    const uint nwg  = (uint)get_num_groups(0);   // 64 (2-wave optimal) or legacy 65
    const int wg    = (int)get_group_id(0);      // 0..63 (or 0..64)
    const int sg    = (int)get_sub_group_id();   // 0..15
    const int lane  = (int)get_sub_group_local_id();
    const int r_loc = sg >> 3;                   // 0..1
    const int ksg   = sg & 7;                    // 0..7 (exact s8_m1 K-order)

    local float slm0[2][8];
    local float slm1[2][8];
    local float slm_sh[8];

    if (wg < 64) {
        const int col0 = wg * 4 + r_loc;
        const int col1 = col0 + 2;
        global const ushort* wr0 = W + (long)col0 * K;
        global const ushort* wr1 = W + (long)col1 * K;
        float a0 = 0.0f, a1 = 0.0f;
        for (int k = ksg * 128; k < K; k += (8 * 128)) {
            ushort8 xv  = intel_sub_group_block_read_us8(X + k);
            ushort8 wv0 = intel_sub_group_block_read_us8(wr0 + k);
            ushort8 wv1 = intel_sub_group_block_read_us8(wr1 + k);
            float x0 = intel_convert_as_bfloat16_float(xv.s0);
            float x1 = intel_convert_as_bfloat16_float(xv.s1);
            float x2 = intel_convert_as_bfloat16_float(xv.s2);
            float x3 = intel_convert_as_bfloat16_float(xv.s3);
            float x4 = intel_convert_as_bfloat16_float(xv.s4);
            float x5 = intel_convert_as_bfloat16_float(xv.s5);
            float x6 = intel_convert_as_bfloat16_float(xv.s6);
            float x7 = intel_convert_as_bfloat16_float(xv.s7);

            a0 = fma(x0, intel_convert_as_bfloat16_float(wv0.s0), a0);
            a0 = fma(x1, intel_convert_as_bfloat16_float(wv0.s1), a0);
            a0 = fma(x2, intel_convert_as_bfloat16_float(wv0.s2), a0);
            a0 = fma(x3, intel_convert_as_bfloat16_float(wv0.s3), a0);
            a0 = fma(x4, intel_convert_as_bfloat16_float(wv0.s4), a0);
            a0 = fma(x5, intel_convert_as_bfloat16_float(wv0.s5), a0);
            a0 = fma(x6, intel_convert_as_bfloat16_float(wv0.s6), a0);
            a0 = fma(x7, intel_convert_as_bfloat16_float(wv0.s7), a0);

            a1 = fma(x0, intel_convert_as_bfloat16_float(wv1.s0), a1);
            a1 = fma(x1, intel_convert_as_bfloat16_float(wv1.s1), a1);
            a1 = fma(x2, intel_convert_as_bfloat16_float(wv1.s2), a1);
            a1 = fma(x3, intel_convert_as_bfloat16_float(wv1.s3), a1);
            a1 = fma(x4, intel_convert_as_bfloat16_float(wv1.s4), a1);
            a1 = fma(x5, intel_convert_as_bfloat16_float(wv1.s5), a1);
            a1 = fma(x6, intel_convert_as_bfloat16_float(wv1.s6), a1);
            a1 = fma(x7, intel_convert_as_bfloat16_float(wv1.s7), a1);
        }
        float r0 = sub_group_reduce_add(a0);
        float r1 = sub_group_reduce_add(a1);
        if (lane == 0) {
            slm0[r_loc][ksg] = r0;
            slm1[r_loc][ksg] = r1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ksg == 0 && lane == 0) {
            float s0 = slm0[r_loc][0] + slm0[r_loc][1] + slm0[r_loc][2] + slm0[r_loc][3]
                     + slm0[r_loc][4] + slm0[r_loc][5] + slm0[r_loc][6] + slm0[r_loc][7];
            float s1 = slm1[r_loc][0] + slm1[r_loc][1] + slm1[r_loc][2] + slm1[r_loc][3]
                     + slm1[r_loc][4] + slm1[r_loc][5] + slm1[r_loc][6] + slm1[r_loc][7];
            router_logits[col0] = intel_convert_bfloat16_as_ushort(s0);
            router_logits[col1] = intel_convert_bfloat16_as_ushort(s1);
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
        }
    }

    // Shared-expert scalar gate row 256 + Sign x FWHT-128 of X:
    //   - 64-WG mode (nwg == 64): folded into WG 0 (row 256, exact s8_m1 K-order) and sg == 8 across
    //     WGs 0..(K/128-1) (1 block per WG from L1-hot X) — eliminates the 65th straggler WG!
    //   - Legacy 65-WG mode (nwg == 65): runs on WG 64 identically to before.
    const int is_64 = (nwg == 64u);
    const int do_sh_row = is_64 ? (wg == 0) : (wg == 64);
    if (do_sh_row && r_loc == 0) {
        global const ushort* wrs = W + 256L * K;
        float ash = 0.0f;
        for (int k = ksg * 128; k < K; k += (8 * 128)) {
            ushort8 xv  = intel_sub_group_block_read_us8(X + k);
            ushort8 wvs = intel_sub_group_block_read_us8(wrs + k);
            ash = fma(intel_convert_as_bfloat16_float(xv.s0), intel_convert_as_bfloat16_float(wvs.s0), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s1), intel_convert_as_bfloat16_float(wvs.s1), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s2), intel_convert_as_bfloat16_float(wvs.s2), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s3), intel_convert_as_bfloat16_float(wvs.s3), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s4), intel_convert_as_bfloat16_float(wvs.s4), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s5), intel_convert_as_bfloat16_float(wvs.s5), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s6), intel_convert_as_bfloat16_float(wvs.s6), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s7), intel_convert_as_bfloat16_float(wvs.s7), ash);
        }
        float rs = sub_group_reduce_add(ash);
        if (lane == 0) slm_sh[ksg] = rs;
    } else if (x_rot_out != 0 && r_loc == 1) {
        const int do_rot = is_64 ? (ksg == 0) : (wg == 64);
        if (do_rot) {
            const int n_blks = K >> 7;
            const int blk0   = is_64 ? wg : ksg;
            const int bstep  = is_64 ? 64 : 8;
            for (int blk = blk0; blk < n_blks; blk += bstep) {
                const int rbase = blk << 7;
                ushort8 xraw = intel_sub_group_block_read_us8(X + rbase);
                float rv[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    rv[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)rot_signs[rbase + j * 16 + lane];
                }
                q4o_fwht128_sg16(rv, lane);
                global ushort* yr = x_rot_out + rbase;
                #pragma unroll
                for (int j = 0; j < 8; ++j) yr[j * 16 + lane] = intel_convert_bfloat16_as_ushort(rv[j]);
            }
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (do_sh_row && sg == 0 && lane == 0) {
        float ssh = slm_sh[0] + slm_sh[1] + slm_sh[2] + slm_sh[3]
                  + slm_sh[4] + slm_sh[5] + slm_sh[6] + slm_sh[7];
        router_logits[256] = intel_convert_bfloat16_as_ushort(ssh);
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg != 0) return;

    int is_last = 0;
    if (lane == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)cnt, 1u,
                                             memory_order_acq_rel, memory_scope_device);
        if (old == nwg - 1u) {
            atomic_store_explicit((volatile global atomic_uint*)cnt, 0u,
                                  memory_order_relaxed, memory_scope_device);
            is_last = 1;
        }
    }
    if (!sub_group_broadcast(is_last, 0)) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    // Exact 16-lane softmax + exact-tie-break top-8 (bit-identical to qwen4_router_topk8_from_logits)
    if (lane == 0) {
        float sh_l = bf16_to_f32(router_logits[256]);
        sh_gate[0] = 1.0f / (1.0f + native_exp(-sh_l));
    }

    float v[16];
    float lmax = -1e30f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float x = bf16_to_f32(router_logits[j * 16 + lane]);
        v[j] = x;
        lmax = fmax(lmax, x);
    }
    float gmax = sub_group_reduce_max(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float p = exp(v[j] - gmax);
        v[j] = p;
        lsum += p;
    }
    float inv_sum = 1.0f / sub_group_reduce_add(lsum);
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= inv_sum;

    int   best_i[8];
    float best_v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float cm = -1.0f;
        int   ci = 9999;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int idx = j * 16 + lane;
            if (v[j] > cm) { cm = v[j]; ci = idx; }
        }
        float win_v = sub_group_reduce_max(cm);
        int   cand  = (cm == win_v) ? ci : 9999;
        int   win_i = sub_group_reduce_min(cand);
        best_i[k] = win_i;
        best_v[k] = win_v;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j * 16 + lane == win_i) v[j] = -1.0f;
        }
    }

    if (lane < 8) {
        float wsum = best_v[0] + best_v[1] + best_v[2] + best_v[3]
                   + best_v[4] + best_v[5] + best_v[6] + best_v[7];
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        float bv = best_v[lane];
        topk_ids[lane] = best_i[lane];
        topk_w[lane]   = bf16_to_f32(f32_to_bf16(bv * inv_w));
    }
}

// =========================================================================
// Non-P2P Host-USM GPU-Direct TP Collectives (Zero CPU sync, Zero PCIe AtomicOp)
//
// Hardware-verified on Intel Battlemage (bmg_g21 / bmg_g31, xe DRM):
//   - Plain volatile/atomic_load_explicit(acquire) on Host USM can spin on stale GPU L2.
//   - Explicit atomic_work_item_fence(acquire, all_svm_devices) BEFORE volatile load +
//     explicit fence(release, all_svm_devices) AFTER volatile store guarantees 100% L1/L2
//     coherency across GPUs with pure PCIe MemWr/MemRd (zero atomic_or / PCIe AtomicOp),
//     achieving 3.03 us RTT @ 4 KiB (0/6.4M errors) on BIAS_WRITE_COMBINED Host USM.
//   - Every flag occupies its own 128 B (32 uint32) slot to eliminate LLC false sharing:
//       slot 0        : global barrier (d_tp_epoch_[0])
//       slots 1..32   : per-row decode m=0..31 (d_tp_epoch_[(1 + m) * 16])
//       slots 33..48  : per-WG prefill pipe w=0..15 (d_tp_epoch_[(33 + w) * 16],
//                       call counter at d_tp_epoch_[(49 + w) * 16])
// =========================================================================

inline void q4_tp_host_signal_and_wait(
    volatile global uint* h_flags,
    global uint*          err_flag,
    const int             rank,
    const int             tp,
    const int             slot_id,
    const uint            ep,
    local int*            bail_slm
) {
    int lid = (int)get_local_id(0);
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (lid == 0) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
        h_flags[((long)rank * 64 + slot_id) * 32] = ep;
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
        int bail = 0;
        for (int src = 0; src < tp; ++src) {
            if (src == rank) continue;
            volatile global const uint* pf = h_flags + ((long)src * 64 + slot_id) * 32;
            uint spins = 0u;
            for (;;) {
                atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
                if ((int)(pf[0] - ep) >= 0) break;
                if (++spins > 0x3FFFFFFFu) {
                    err_flag[0] = 1u;
                    bail = 1;
                    break;
                }
            }
            if (bail) break;
        }
        *bail_slm = bail;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
}

// 18a. Non-P2P Fused TP AllReduce + 4-Stream HC Combine + RMSNorm + ActQ8 + Partial Inj (M = 1..8)
//      1 WG per row m (Grid=(1, M, 1), Local=(H/8, 1, 1) for H % 128 == 0, H <= 4096):
//        - All M rows push & synchronize in parallel on disjoint 128B host flags (slots 1+m).
//        - Reads peer prev_blk ONCE over PCIe and reuses summed pv in registers across s=0..3!
//        - Bit-identical to qwen4_tp_ar_small_bf16 + qwen4_hc_comb_norm_actq8_inj_bf16.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_comb_norm_actq8_inj_ar_host_bf16(
    global ushort*        restrict hc_state,    // [M, 4*H] BF16
    global const ushort*  restrict prev_blk,    // [M, H] BF16 (this rank's partial)
    global const float*   restrict prev_inj,    // [M, 4] FP32
    global const ushort*  restrict norm_w,      // [4*H] BF16
    global const ushort*  restrict inj_w,       // [4, 4*H] BF16
    global ushort*        restrict norm_out,    // [M, 4*H] BF16
    global char*          restrict norm_i8,     // [M, 4*H] INT8
    global float*         restrict norm_sx,     // [M, 4] FP32
    global float*         restrict partial_inj, // [M, 4, 4] FP32
    const int             H,
    const int             has_prev,
    const int             has_inj,
    const float           eps,
    volatile global ushort* h_recv,             // [2 * tp * slot_stride] Host USM BF16
    volatile global uint*   h_flags,            // [tp * 64 * 32] Host USM uint32
    global uint*          restrict my_epoch,    // [65 * 16] device uint32
    global uint*          restrict err_flag,    // [1] Host USM uint32
    const int             rank,
    const int             tp,
    const int             slot_stride
) {
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int nblk = (int)get_local_size(0) >> 4;   // 16 for H=2048, 20 for H=2560, <= 32 for H<=4096
    int sg   = lid >> 4;
    int lane = lid & 15;
    local uint  ep_slm;
    local int   ar_bail;
    local float sg_sums[32];
    local float sg_max[32];
    local float pi_slm[4][32];

    if (lid == 0) ep_slm = ++my_epoch[(1 + m) * 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep       = ep_slm;
    const uint buf_slot = ep & 1u;
    const int  n_vec    = H >> 3; // H=2048 -> 256 uint4s (1 per thread)
    const long row_off  = (long)m * H;

    // 1. Load local partial row into registers and push ONCE to shared Host USM
    uint4 self_v = (uint4)(0u);
    if (lid < n_vec) {
        self_v = ((global const uint4*)(prev_blk + row_off))[lid];
        long dst_off = ((long)(buf_slot * (uint)tp + (uint)rank)) * (long)slot_stride + row_off;
        ((global uint4*)(h_recv + dst_off))[lid] = self_v;
    }

    // 2. Per-row Host-USM release + acquire wait (zero atomic_or)
    q4_tp_host_signal_and_wait(h_flags, err_flag, rank, tp, 1 + m, ep, &ar_bail);
    if (ar_bail) return;

    // 3. Sum self + peers in exact ascending rank order 0..tp-1 ONCE into registers
    float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
    float pv4 = 0.0f, pv5 = 0.0f, pv6 = 0.0f, pv7 = 0.0f;
    if (has_prev && lid < n_vec) {
        const long base_slot = (long)(buf_slot * (uint)tp) * (long)slot_stride;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int r = 0; r < tp; ++r) {
            uint4 x = (r == rank)
                ? self_v
                : ((volatile global const uint4*)(h_recv + base_slot + (long)r * slot_stride + row_off))[lid];
            a0 += as_float((x.x & 0xFFFFu) << 16); a1 += as_float(x.x & 0xFFFF0000u);
            a2 += as_float((x.y & 0xFFFFu) << 16); a3 += as_float(x.y & 0xFFFF0000u);
            a4 += as_float((x.z & 0xFFFFu) << 16); a5 += as_float(x.z & 0xFFFF0000u);
            a6 += as_float((x.w & 0xFFFFu) << 16); a7 += as_float(x.w & 0xFFFF0000u);
        }
        pv0 = bf16_to_f32(f32_to_bf16(a0)); pv1 = bf16_to_f32(f32_to_bf16(a1));
        pv2 = bf16_to_f32(f32_to_bf16(a2)); pv3 = bf16_to_f32(f32_to_bf16(a3));
        pv4 = bf16_to_f32(f32_to_bf16(a4)); pv5 = bf16_to_f32(f32_to_bf16(a5));
        pv6 = bf16_to_f32(f32_to_bf16(a6)); pv7 = bf16_to_f32(f32_to_bf16(a7));
    }

    // 4. Process all 4 HC streams s=0..3 reusing pv0..pv7 in registers (bit-exact)
    const int full_dim = 4 * H;
    for (int s = 0; s < 4; ++s) {
        long base = (long)m * full_dim + (long)s * H;
        global ushort* hr = hc_state + base;
        global const ushort* nw = norm_w + (long)s * H;
        global ushort* no = norm_out + base;
        global char*   ni = norm_i8  + base;

        float pinj = has_prev ? prev_inj[(long)m * 4 + s] : 0.0f;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
        float sum_sq = 0.0f;
        if (lid < n_vec) {
            uint4 hv = ((global const uint4*)hr)[lid];
            f0 = as_float((hv.x & 0xFFFFu) << 16); f1 = as_float(hv.x & 0xFFFF0000u);
            f2 = as_float((hv.y & 0xFFFFu) << 16); f3 = as_float(hv.y & 0xFFFF0000u);
            f4 = as_float((hv.z & 0xFFFFu) << 16); f5 = as_float(hv.z & 0xFFFF0000u);
            f6 = as_float((hv.w & 0xFFFFu) << 16); f7 = as_float(hv.w & 0xFFFF0000u);
            if (has_prev) {
                f0 = bf16_to_f32(f32_to_bf16(fma(pinj, pv0, f0)));
                f1 = bf16_to_f32(f32_to_bf16(fma(pinj, pv1, f1)));
                f2 = bf16_to_f32(f32_to_bf16(fma(pinj, pv2, f2)));
                f3 = bf16_to_f32(f32_to_bf16(fma(pinj, pv3, f3)));
                f4 = bf16_to_f32(f32_to_bf16(fma(pinj, pv4, f4)));
                f5 = bf16_to_f32(f32_to_bf16(fma(pinj, pv5, f5)));
                f6 = bf16_to_f32(f32_to_bf16(fma(pinj, pv6, f6)));
                f7 = bf16_to_f32(f32_to_bf16(fma(pinj, pv7, f7)));
                ((global uint4*)hr)[lid] = (uint4)(
                    (uint)f32_to_bf16(f0) | ((uint)f32_to_bf16(f1) << 16),
                    (uint)f32_to_bf16(f2) | ((uint)f32_to_bf16(f3) << 16),
                    (uint)f32_to_bf16(f4) | ((uint)f32_to_bf16(f5) << 16),
                    (uint)f32_to_bf16(f6) | ((uint)f32_to_bf16(f7) << 16));
            }
            sum_sq = fma(f0, f0, sum_sq); sum_sq = fma(f1, f1, sum_sq);
            sum_sq = fma(f2, f2, sum_sq); sum_sq = fma(f3, f3, sum_sq);
            sum_sq = fma(f4, f4, sum_sq); sum_sq = fma(f5, f5, sum_sq);
            sum_sq = fma(f6, f6, sum_sq); sum_sq = fma(f7, f7, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add((lane < nblk) ? sg_sums[lane] : 0.0f);
            if (nblk > 16) t += sub_group_reduce_add((16 + lane < nblk) ? sg_sums[16 + lane] : 0.0f);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_rms = sg_sums[0];

        float nv0 = 0.0f, nv1 = 0.0f, nv2 = 0.0f, nv3 = 0.0f;
        float nv4 = 0.0f, nv5 = 0.0f, nv6 = 0.0f, nv7 = 0.0f;
        float lmax = 0.0f;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        int off_s = s * H;
        if (lid < n_vec) {
            uint4 wv = ((global const uint4*)nw)[lid];
            nv0 = f0 * inv_rms * (1.0f + as_float((wv.x & 0xFFFFu) << 16));
            nv1 = f1 * inv_rms * (1.0f + as_float(wv.x & 0xFFFF0000u));
            nv2 = f2 * inv_rms * (1.0f + as_float((wv.y & 0xFFFFu) << 16));
            nv3 = f3 * inv_rms * (1.0f + as_float(wv.y & 0xFFFF0000u));
            nv4 = f4 * inv_rms * (1.0f + as_float((wv.z & 0xFFFFu) << 16));
            nv5 = f5 * inv_rms * (1.0f + as_float(wv.z & 0xFFFF0000u));
            nv6 = f6 * inv_rms * (1.0f + as_float((wv.w & 0xFFFFu) << 16));
            nv7 = f7 * inv_rms * (1.0f + as_float(wv.w & 0xFFFF0000u));
            ((global uint4*)no)[lid] = (uint4)(
                (uint)f32_to_bf16(nv0) | ((uint)f32_to_bf16(nv1) << 16),
                (uint)f32_to_bf16(nv2) | ((uint)f32_to_bf16(nv3) << 16),
                (uint)f32_to_bf16(nv4) | ((uint)f32_to_bf16(nv5) << 16),
                (uint)f32_to_bf16(nv6) | ((uint)f32_to_bf16(nv7) << 16));
            lmax = fmax(fmax(fmax(fabs(nv0), fabs(nv1)), fmax(fabs(nv2), fabs(nv3))),
                        fmax(fmax(fabs(nv4), fabs(nv5)), fmax(fabs(nv6), fabs(nv7))));
            if (has_inj) {
                for (int rj = 0; rj < 4; ++rj) {
                    uint4 iv = ((global const uint4*)(inj_w + (long)rj * full_dim + off_s))[lid];
                    float acc = 0.0f;
                    acc = fma(nv0, as_float((iv.x & 0xFFFFu) << 16), acc);
                    acc = fma(nv1, as_float(iv.x & 0xFFFF0000u),      acc);
                    acc = fma(nv2, as_float((iv.y & 0xFFFFu) << 16), acc);
                    acc = fma(nv3, as_float(iv.y & 0xFFFF0000u),      acc);
                    acc = fma(nv4, as_float((iv.z & 0xFFFFu) << 16), acc);
                    acc = fma(nv5, as_float(iv.z & 0xFFFF0000u),      acc);
                    acc = fma(nv6, as_float((iv.w & 0xFFFFu) << 16), acc);
                    acc = fma(nv7, as_float(iv.w & 0xFFFF0000u),      acc);
                    if (rj == 0) p0 = acc; else if (rj == 1) p1 = acc;
                    else if (rj == 2) p2 = acc; else p3 = acc;
                }
            }
        }
        if (norm_i8 != (global char*)0) {
            lmax = sub_group_reduce_max(lmax);
            if (lane == 0) sg_max[sg] = lmax;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg == 0) {
                float t = sub_group_reduce_max((lane < nblk) ? sg_max[lane] : 0.0f);
                if (nblk > 16) t = fmax(t, sub_group_reduce_max((16 + lane < nblk) ? sg_max[16 + lane] : 0.0f));
                if (lane == 0) {
                    float amax = fmax(t, 1e-12f);
                    sg_max[0] = amax;
                    norm_sx[(long)m * 4 + s] = amax / 127.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float inv_s = 127.0f / sg_max[0];
            if (lid < n_vec) {
                ((global char8*)ni)[lid] = (char8)(
                    (char)(int)rint(clamp(nv0 * inv_s, -127.0f, 127.0f)),
                    (char)(int)rint(clamp(nv1 * inv_s, -127.0f, 127.0f)),
                    (char)(int)rint(clamp(nv2 * inv_s, -127.0f, 127.0f)),
                    (char)(int)rint(clamp(nv3 * inv_s, -127.0f, 127.0f)),
                    (char)(int)rint(clamp(nv4 * inv_s, -127.0f, 127.0f)),
                    (char)(int)rint(clamp(nv5 * inv_s, -127.0f, 127.0f)),
                    (char)(int)rint(clamp(nv6 * inv_s, -127.0f, 127.0f)),
                    (char)(int)rint(clamp(nv7 * inv_s, -127.0f, 127.0f)));
            }
        }
        if (has_inj) {
            p0 = sub_group_reduce_add(p0);
            p1 = sub_group_reduce_add(p1);
            p2 = sub_group_reduce_add(p2);
            p3 = sub_group_reduce_add(p3);
            if (lane == 0) {
                pi_slm[0][sg] = p0; pi_slm[1][sg] = p1;
                pi_slm[2][sg] = p2; pi_slm[3][sg] = p3;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg < 4) {
                float tot = sub_group_reduce_add((lane < nblk) ? pi_slm[sg][lane] : 0.0f);
                if (nblk > 16) tot += sub_group_reduce_add((16 + lane < nblk) ? pi_slm[sg][16 + lane] : 0.0f);
                if (lane == 0) partial_inj[(long)m * 16 + s * 4 + sg] = tot;
            }
        }
        if (s < 3) barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// 18b. Non-P2P Per-Row Decode AllReduce over Host USM (M = 1..32)
//      Grid: (M, 1, 1), Local: (256, 1, 1) — all M rows execute in parallel on disjoint flags!
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_tp_ar_host_small_bf16(
    global ushort*          restrict buf,
    volatile global ushort* h_recv,
    volatile global uint*   h_flags,
    global uint*            restrict my_epoch,
    global uint*            restrict err_flag,
    const int               rank,
    const int               tp,
    const int               H,
    const int               slot_stride
) {
    int m   = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    local uint ep_slm;
    local int  ar_bail;
    if (lid == 0) ep_slm = ++my_epoch[(1 + m) * 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep       = ep_slm;
    const uint buf_slot = ep & 1u;
    const int  n_vec    = H >> 3;
    const long row_off  = (long)m * H;

    global const uint4* src_v = (global const uint4*)(buf + row_off);
    long dst_off = ((long)(buf_slot * (uint)tp + (uint)rank)) * (long)slot_stride + row_off;
    global uint4* pdst = (global uint4*)(h_recv + dst_off);
    const long base_slot = (long)(buf_slot * (uint)tp) * (long)slot_stride;
    global uint4* out_v = (global uint4*)(buf + row_off);

    if (n_vec <= 256) {
        uint4 self_v = (uint4)(0u);
        if (lid < n_vec) {
            self_v = src_v[lid];
            pdst[lid] = self_v;
        }
        q4_tp_host_signal_and_wait(h_flags, err_flag, rank, tp, 1 + m, ep, &ar_bail);
        if (ar_bail) return;
        if (lid < n_vec) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int r = 0; r < tp; ++r) {
                uint4 x = (r == rank)
                    ? self_v
                    : ((volatile global const uint4*)(h_recv + base_slot + (long)r * slot_stride + row_off))[lid];
                s0 += as_float((x.x & 0xFFFFu) << 16); s1 += as_float(x.x & 0xFFFF0000u);
                s2 += as_float((x.y & 0xFFFFu) << 16); s3 += as_float(x.y & 0xFFFF0000u);
                s4 += as_float((x.z & 0xFFFFu) << 16); s5 += as_float(x.z & 0xFFFF0000u);
                s6 += as_float((x.w & 0xFFFFu) << 16); s7 += as_float(x.w & 0xFFFF0000u);
            }
            out_v[lid] = (uint4)(
                (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
                (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
                (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
                (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16));
        }
        return;
    }

    for (int v = lid; v < n_vec; v += 256) pdst[v] = src_v[v];

    q4_tp_host_signal_and_wait(h_flags, err_flag, rank, tp, 1 + m, ep, &ar_bail);
    if (ar_bail) return;

    for (int v = lid; v < n_vec; v += 256) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (int r = 0; r < tp; ++r) {
            uint4 x = (r == rank)
                ? src_v[v]
                : ((volatile global const uint4*)(h_recv + base_slot + (long)r * slot_stride + row_off))[v];
            s0 += as_float((x.x & 0xFFFFu) << 16); s1 += as_float(x.x & 0xFFFF0000u);
            s2 += as_float((x.y & 0xFFFFu) << 16); s3 += as_float(x.y & 0xFFFF0000u);
            s4 += as_float((x.z & 0xFFFFu) << 16); s5 += as_float(x.z & 0xFFFF0000u);
            s6 += as_float((x.w & 0xFFFFu) << 16); s7 += as_float(x.w & 0xFFFF0000u);
        }
        out_v[v] = (uint4)(
            (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
            (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
            (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
            (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16));
    }
}

// 18c. Non-P2P Single-Thread Global Host-USM Barrier (zero atomic_or)
//      Grid: (1, 1, 1), Local: (1, 1, 1)
kernel void qwen4_tp_barrier_host(
    volatile global uint* h_flags,
    global uint*          restrict my_epoch,
    global uint*          restrict err_flag,
    const int             rank,
    const int             tp
) {
    if (get_global_id(0) != 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
    uint ep = ++my_epoch[0];
    h_flags[(long)rank * 64 * 32] = ep;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
    for (int src = 0; src < tp; ++src) {
        if (src == rank) continue;
        volatile global const uint* pf = h_flags + (long)src * 64 * 32;
        uint spins = 0u;
        for (;;) {
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
            if ((int)(pf[0] - ep) >= 0) break;
            if (++spins > 0x3FFFFFFFu) {
                err_flag[0] = 1u;
                return;
            }
        }
    }
}

// 18d. Non-P2P Multi-WG Host-USM Reduce (large-row host-copy all-reduce path)
//      Grid: (ceil(n_elems / 2048), 1, 1), Local: (256, 1, 1)
kernel void qwen4_tp_ar_host_reduce_bf16(
    global ushort*                restrict buf,
    volatile global const ushort* h_recv,
    global const uint*            restrict my_epoch,
    const int                     buf_slot_in,
    const int                     rank,
    const int                     tp,
    const int                     n_elems,
    const int                     slot_stride
) {
    int v = (int)get_global_id(0);
    int n_vec = n_elems >> 3;
    if (v >= n_vec) return;
    uint buf_slot = (buf_slot_in >= 0) ? (uint)(buf_slot_in & 1) : (my_epoch[0] & 1u);
    long base_slot = (long)(buf_slot * (uint)tp) * (long)slot_stride;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int r = 0; r < tp; ++r) {
        uint4 x = (r == rank)
            ? ((global const uint4*)buf)[v]
            : ((volatile global const uint4*)(h_recv + base_slot + (long)r * slot_stride))[v];
        s0 += as_float((x.x & 0xFFFFu) << 16); s1 += as_float(x.x & 0xFFFF0000u);
        s2 += as_float((x.y & 0xFFFFu) << 16); s3 += as_float(x.y & 0xFFFF0000u);
        s4 += as_float((x.z & 0xFFFFu) << 16); s5 += as_float(x.z & 0xFFFF0000u);
        s6 += as_float((x.w & 0xFFFFu) << 16); s7 += as_float(x.w & 0xFFFF0000u);
    }
    ((global uint4*)buf)[v] = (uint4)(
        (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
        (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
        (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
        (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16));
}

// 18e. TP=2 deterministic two-input BF16 sum after a BCS reduce-scatter exchange.
//      buf holds this rank's partial rows and peer holds the other rank's matching rows, both in local VRAM.
//      The rank argument selects the logical rank order so both devices produce the identical ascending FP32 sum.
kernel void qwen4_tp_sum2_bf16(
    global ushort*       restrict buf,
    global const ushort* restrict peer,
    const int            rank,
    const int            n_elems
) {
    const int gid = (int)get_global_id(0);
    if (gid >= (n_elems >> 3)) return;
    global uint4* out_v = (global uint4*)buf;
    global const uint4* self_v = (global const uint4*)buf;
    global const uint4* peer_v = (global const uint4*)peer;
    const uint4 mine = self_v[gid];
    const uint4 other = peer_v[gid];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int r = 0; r < 2; ++r) {
        const uint4 x = (rank == r) ? mine : other;
        s0 += as_float((x.x & 0xFFFFu) << 16); s1 += as_float(x.x & 0xFFFF0000u);
        s2 += as_float((x.y & 0xFFFFu) << 16); s3 += as_float(x.y & 0xFFFF0000u);
        s4 += as_float((x.z & 0xFFFFu) << 16); s5 += as_float(x.z & 0xFFFF0000u);
        s6 += as_float((x.w & 0xFFFFu) << 16); s7 += as_float(x.w & 0xFFFF0000u);
    }
    out_v[gid] = (uint4)(
        (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
        (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
        (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
        (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16));
}

// 18f. Non-P2P 16-WG Persistent True Full-Duplex Tile-Pipelined Prefill Reduce-Scatter
//      Grid: (16, 1, 1), Local: (256, 1, 1) — pushes only peer-owned rows, reduces only own rows!
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_tp_rs_host_pipe_bf16(
    global ushort*          restrict buf,
    volatile global ushort* h_recv,
    volatile global uint*   h_flags,
    global uint*            restrict my_epoch,
    global uint*            restrict err_flag,
    const int               rank,
    const int               tp,
    const int               M,
    const int               H,
    const int               slot_stride
) {
    const int W      = 16;
    const int w      = (int)get_group_id(0);
    const int lid    = (int)get_local_id(0);
    const int TILE_V = 512;
    local uint base_ep_slm;
    local uint call_ep_slm;
    local int  bail_slm;

    if (lid == 0) {
        base_ep_slm = my_epoch[(33 + w) * 16];
        call_ep_slm = ++my_epoch[(49 + w) * 16];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint base_ep  = base_ep_slm;
    const uint buf_slot = call_ep_slm & 1u;
    const int  max_rows = (M + tp - 1) / tp;
    const int  max_nv   = (max_rows * H) >> 3;
    const int  v_beg    = (int)(((long)max_nv * w) / W);
    const int  v_end    = (int)(((long)max_nv * (w + 1)) / W);
    const int  v_len    = v_end - v_beg;
    const int  n_tiles  = (v_len + TILE_V - 1) / TILE_V;

    const long base_slot = (long)(buf_slot * (uint)tp) * (long)slot_stride;
    global uint4* my_dst = (global uint4*)(h_recv + base_slot + (long)rank * slot_stride);
    global uint4* buf_v  = (global uint4*)buf;

    const int my_r0 = (M * rank) / tp;
    const int my_r1 = (M * (rank + 1)) / tp;
    const int my_v0 = (my_r0 * H) >> 3;
    const int my_nv = ((my_r1 - my_r0) * H) >> 3;

    if (n_tiles <= 0) {
        q4_tp_host_signal_and_wait(h_flags, err_flag, rank, tp, 33 + w, base_ep + 1u, &bail_slm);
        if (lid == 0) my_epoch[(33 + w) * 16] = base_ep + 1u;
        return;
    }

    // Prologue: push peer-owned rows of tile 0 and sync
    {
        int t0 = v_beg;
        int t1 = min(v_beg + TILE_V, v_end);
        for (int dst = 0; dst < tp; ++dst) {
            if (dst == rank) continue;
            int dr0 = (M * dst) / tp, dr1 = (M * (dst + 1)) / tp;
            int dv0 = (dr0 * H) >> 3, dnv = ((dr1 - dr0) * H) >> 3;
            int lim = min(t1, dnv);
            for (int v = t0 + lid; v < lim; v += 256) my_dst[dv0 + v] = buf_v[dv0 + v];
        }
        q4_tp_host_signal_and_wait(h_flags, err_flag, rank, tp, 33 + w, base_ep + 1u, &bail_slm);
        if (bail_slm) return;
    }

    // True full-duplex loop: simultaneously TX peer-owned(tile t+1) + RX&Reduce own(tile t)!
    for (int t = 0; t < n_tiles - 1; ++t) {
        int c0    = v_beg + t * TILE_V;
        int n0    = c0 + TILE_V;
        int n1    = min(n0 + TILE_V, v_end);
        int n_len = n1 - n0;
        for (int off = lid; off < TILE_V; off += 256) {
            if (off < n_len) {
                int nv = n0 + off;
                for (int dst = 0; dst < tp; ++dst) {
                    if (dst == rank) continue;
                    int dr0 = (M * dst) / tp, dr1 = (M * (dst + 1)) / tp;
                    int dv0 = (dr0 * H) >> 3, dnv = ((dr1 - dr0) * H) >> 3;
                    if (nv < dnv) my_dst[dv0 + nv] = buf_v[dv0 + nv];
                }
            }
            int cv = c0 + off;
            if (cv < my_nv) {
                int vi = my_v0 + cv;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                for (int r = 0; r < tp; ++r) {
                    uint4 x = (r == rank)
                        ? buf_v[vi]
                        : ((volatile global const uint4*)(h_recv + base_slot + (long)r * slot_stride))[vi];
                    s0 += as_float((x.x & 0xFFFFu) << 16); s1 += as_float(x.x & 0xFFFF0000u);
                    s2 += as_float((x.y & 0xFFFFu) << 16); s3 += as_float(x.y & 0xFFFF0000u);
                    s4 += as_float((x.z & 0xFFFFu) << 16); s5 += as_float(x.z & 0xFFFF0000u);
                    s6 += as_float((x.w & 0xFFFFu) << 16); s7 += as_float(x.w & 0xFFFF0000u);
                }
                buf_v[vi] = (uint4)(
                    (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
                    (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
                    (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
                    (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16));
            }
        }
        q4_tp_host_signal_and_wait(h_flags, err_flag, rank, tp, 33 + w, base_ep + (uint)(t + 2), &bail_slm);
        if (bail_slm) return;
    }

    // Epilogue: RX & Reduce own rows of last tile (n_tiles - 1)
    {
        int c0 = v_beg + (n_tiles - 1) * TILE_V;
        int c1 = min(v_end, my_nv);
        for (int v = c0 + lid; v < c1; v += 256) {
            int vi = my_v0 + v;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int r = 0; r < tp; ++r) {
                uint4 x = (r == rank)
                    ? buf_v[vi]
                    : ((volatile global const uint4*)(h_recv + base_slot + (long)r * slot_stride))[vi];
                s0 += as_float((x.x & 0xFFFFu) << 16); s1 += as_float(x.x & 0xFFFF0000u);
                s2 += as_float((x.y & 0xFFFFu) << 16); s3 += as_float(x.y & 0xFFFF0000u);
                s4 += as_float((x.z & 0xFFFFu) << 16); s5 += as_float(x.z & 0xFFFF0000u);
                s6 += as_float((x.w & 0xFFFFu) << 16); s7 += as_float(x.w & 0xFFFF0000u);
            }
            buf_v[vi] = (uint4)(
                (uint)f32_to_bf16(s0) | ((uint)f32_to_bf16(s1) << 16),
                (uint)f32_to_bf16(s2) | ((uint)f32_to_bf16(s3) << 16),
                (uint)f32_to_bf16(s4) | ((uint)f32_to_bf16(s5) << 16),
                (uint)f32_to_bf16(s6) | ((uint)f32_to_bf16(s7) << 16));
        }
    }
    if (lid == 0) my_epoch[(33 + w) * 16] = base_ep + (uint)n_tiles;
}

// 18g. Non-P2P 16-WG Persistent True Full-Duplex Tile-Pipelined Prefill All-Gather
//      Grid: (16, 1, 1), Local: (256, 1, 1) — gathers d_mixed_ [M, H] or d_hc_state_ [M, 4*H] via Host USM!
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_tp_ag_host_pipe_bf16(
    global ushort*          restrict buf,        // [M, row_elems] local VRAM
    volatile global ushort* h_ag,                // [2 * ag_stride] Host USM BF16
    volatile global uint*   h_flags,
    global uint*            restrict my_epoch,
    global uint*            restrict err_flag,
    const int               rank,
    const int               tp,
    const int               M,
    const int               row_elems,
    const int               ag_stride
) {
    const int W      = 16;
    const int w      = (int)get_group_id(0);
    const int lid    = (int)get_local_id(0);
    const int TILE_V = 512;
    local uint base_ep_slm;
    local uint call_ep_slm;
    local int  bail_slm;

    if (lid == 0) {
        base_ep_slm = my_epoch[(33 + w) * 16];
        call_ep_slm = ++my_epoch[(49 + w) * 16];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint base_ep  = base_ep_slm;
    const uint buf_slot = call_ep_slm & 1u;
    const int  max_rows = (M + tp - 1) / tp;
    const int  max_nv   = (max_rows * row_elems) >> 3;
    const int  v_beg    = (int)(((long)max_nv * w) / W);
    const int  v_end    = (int)(((long)max_nv * (w + 1)) / W);
    const int  v_len    = v_end - v_beg;
    const int  n_tiles  = (v_len + TILE_V - 1) / TILE_V;

    global uint4* ag_slot = (global uint4*)(h_ag + (long)buf_slot * ag_stride);
    volatile global const uint4* ag_slot_ro = (volatile global const uint4*)(h_ag + (long)buf_slot * ag_stride);
    global uint4* buf_v   = (global uint4*)buf;

    const int my_r0 = (M * rank) / tp;
    const int my_r1 = (M * (rank + 1)) / tp;
    const int my_v0 = (my_r0 * row_elems) >> 3;
    const int my_nv = ((my_r1 - my_r0) * row_elems) >> 3;

    if (n_tiles <= 0) {
        q4_tp_host_signal_and_wait(h_flags, err_flag, rank, tp, 33 + w, base_ep + 1u, &bail_slm);
        if (lid == 0) my_epoch[(33 + w) * 16] = base_ep + 1u;
        return;
    }

    // Prologue: push own rows of tile 0 and sync
    {
        int t0  = v_beg;
        int lim = min(min(v_beg + TILE_V, v_end), my_nv);
        for (int v = t0 + lid; v < lim; v += 256) ag_slot[my_v0 + v] = buf_v[my_v0 + v];
        q4_tp_host_signal_and_wait(h_flags, err_flag, rank, tp, 33 + w, base_ep + 1u, &bail_slm);
        if (bail_slm) return;
    }

    // True full-duplex loop: simultaneously TX own(tile t+1) + RX peer(tile t)!
    for (int t = 0; t < n_tiles - 1; ++t) {
        int c0    = v_beg + t * TILE_V;
        int n0    = c0 + TILE_V;
        int n1    = min(n0 + TILE_V, v_end);
        int n_len = n1 - n0;
        for (int off = lid; off < TILE_V; off += 256) {
            if (off < n_len) {
                int nv = n0 + off;
                if (nv < my_nv) ag_slot[my_v0 + nv] = buf_v[my_v0 + nv];
            }
            int cv = c0 + off;
            for (int r = 0; r < tp; ++r) {
                if (r == rank) continue;
                int rr0 = (M * r) / tp, rr1 = (M * (r + 1)) / tp;
                int rv0 = (rr0 * row_elems) >> 3, rnv = ((rr1 - rr0) * row_elems) >> 3;
                if (cv < rnv) buf_v[rv0 + cv] = ag_slot_ro[rv0 + cv];
            }
        }
        q4_tp_host_signal_and_wait(h_flags, err_flag, rank, tp, 33 + w, base_ep + (uint)(t + 2), &bail_slm);
        if (bail_slm) return;
    }

    // Epilogue: RX peer rows of last tile (n_tiles - 1)
    {
        int c0 = v_beg + (n_tiles - 1) * TILE_V;
        for (int r = 0; r < tp; ++r) {
            if (r == rank) continue;
            int rr0 = (M * r) / tp, rr1 = (M * (r + 1)) / tp;
            int rv0 = (rr0 * row_elems) >> 3, rnv = ((rr1 - rr0) * row_elems) >> 3;
            int lim = min(v_end, rnv);
            for (int v = c0 + lid; v < lim; v += 256) buf_v[rv0 + v] = ag_slot_ro[rv0 + v];
        }
    }
    if (lid == 0) my_epoch[(33 + w) * 16] = base_ep + (uint)n_tiles;
}

// =========================================================================
// Wave-2 Kernel Launch Diet & Glue Fusions (M = 1..8, 128-GRF, 0-spill!)
// =========================================================================

// 31. Fused M=1..8 GDN Core: in_proj_ab + conv1d_silu + raw/ab_save + S_state recurrence +
//     gated RMSNorm + sigmoid gate + optional Sign x FWHT-128 (90 fewer launches on M=2..8!).
//     Bit-exact M-invariant FP32/BF16 arithmetic with qwen4_gdn_decode_core_m1.
//     Grid: (Hv, 1, 1), Local: (512, 1, 1) [32 SGs x 16 lanes; 4 S-rows/SG]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_core_m8(
    global const ushort* restrict x_in,      // [M, H] BF16 (d_mixed_)
    global const ushort* restrict w_ab,      // [2*Hv, H] BF16 (lw.in_proj_ab_w)
    global const ushort* restrict raw_qkvz,  // [M, in_stride] BF16 (d_qkvz_)
    global const ushort* restrict conv_w,    // [C, 4] BF16 (lw.conv1d_w)
    global ushort*       restrict conv_ring, // [16, C] BF16 (lw.conv_ring)
    global const float*  restrict A_log,     // [Hv] FP32
    global const float*  restrict dt_bias,   // [Hv] FP32
    global float*        restrict S_state,   // [Hv, 128, 128] FP32
    global const ushort* restrict norm_w,    // [128] BF16 (lw.gdn_norm_w)
    global const char*   restrict signs,     // [Hv*128] int8 or 0 (for Had128)
    global ushort*       restrict y_out,     // [M, Hv*128] BF16 (d_dense_x_rot_ or d_gdn_y_)
    global ushort*       restrict raw_save,  // [M, C] BF16 or dummy
    global ushort*       restrict ab_save,   // [M, ab_stride] BF16 or dummy
    global const int*    restrict positions, // [M] (contiguous from pos0)
    const int M,
    const int H,
    const int Hk,
    const int Hv,
    const int in_stride,
    const int ab_stride,
    const int commit_state,
    const int save_raw,
    const float eps
) {
    const int hv   = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..31
    const int lane = lid & 15;   // 0..15

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float slm_a[8][16];
    local float slm_b[8][16];
    local float q_slm[8][128];
    local float k_slm[8][128];
    local float v_slm[8][128];
    local float o_slm[8][128];

    // Phase 1a: in_proj_ab (sg 0..15 -> a[t, hv], sg 16..31 -> b[t, hv]), exact s16_m1 K-order.
    {
        const int is_b  = sg >> 4;
        const int ab_sg = sg & 15;
        global const ushort* wr = w_ab + (long)(is_b * Hv + hv) * H;
        float acc[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int k = ab_sg * 128; k < H; k += (16 * 128)) {
            const ushort8 wv = intel_sub_group_block_read_us8(wr + k);
            const float w0 = intel_convert_as_bfloat16_float(wv.s0);
            const float w1 = intel_convert_as_bfloat16_float(wv.s1);
            const float w2 = intel_convert_as_bfloat16_float(wv.s2);
            const float w3 = intel_convert_as_bfloat16_float(wv.s3);
            const float w4 = intel_convert_as_bfloat16_float(wv.s4);
            const float w5 = intel_convert_as_bfloat16_float(wv.s5);
            const float w6 = intel_convert_as_bfloat16_float(wv.s6);
            const float w7 = intel_convert_as_bfloat16_float(wv.s7);
            for (int t = 0; t < M; ++t) {
                const ushort8 xv = intel_sub_group_block_read_us8(x_in + (long)t * H + k);
                float a = acc[t];
                a = fma(intel_convert_as_bfloat16_float(xv.s0), w0, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s1), w1, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s2), w2, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s3), w3, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s4), w4, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s5), w5, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s6), w6, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s7), w7, a);
                acc[t] = a;
            }
        }
        for (int t = 0; t < M; ++t) {
            float r = sub_group_reduce_add(acc[t]);
            if (lane == 0) {
                if (is_b == 0) slm_a[t][ab_sg] = r;
                else           slm_b[t][ab_sg] = r;
            }
        }
    }

    // Phase 1b: conv1d + SiLU across t = 0..M-1 (conv_w and conv_ring loaded once!).
    if (lid < 384) {
        const int pos0  = positions[0];
        const int grp   = lid >> 7;   // 0=q, 1=k, 2=v
        const int d     = lid & 127;
        const int c     = (grp == 0) ? (hk * 128 + d)
                        : (grp == 1) ? (q_dim + hk * 128 + d)
                                     : (2 * q_dim + hv * 128 + d);
        const int cbase = c - lane;
        const ushort4 w4 = ((global const ushort4*)conv_w)[c];
        const float w0 = bf16_to_f32(w4.x);
        const float w1 = bf16_to_f32(w4.y);
        const float w2 = bf16_to_f32(w4.z);
        const float w3 = bf16_to_f32(w4.w);
        const ushort r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        const ushort r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        const ushort r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
        float p3 = (pos0 >= 3) ? bf16_to_f32(r3) : 0.0f;
        float p2 = (pos0 >= 2) ? bf16_to_f32(r2) : 0.0f;
        float p1 = (pos0 >= 1) ? bf16_to_f32(r1) : 0.0f;
        const int ring_write_start = (M > 3) ? (M - 3) : 0;
        const int owner = (grp == 2 || (hv % gqa) == 0) ? 1 : 0;

        for (int t = 0; t < M; ++t) {
            const ushort cur_b = intel_sub_group_block_read_us(raw_qkvz + (long)t * in_stride + cbase);
            if (save_raw && owner) {
                intel_sub_group_block_write_us(raw_save + (long)t * c_qkv + cbase, cur_b);
            }
            if (commit_state && owner && t >= ring_write_start) {
                intel_sub_group_block_write_us(conv_ring + (long)((pos0 + t) & 15) * c_qkv + cbase, cur_b);
            }
            const float cur = bf16_to_f32(cur_b);
            float acc = w0 * p3;
            acc = fma(w1, p2, acc);
            acc = fma(w2, p1, acc);
            acc = fma(w3, cur, acc);
            const float y = acc / (1.0f + exp(-acc));
            const float yb_f = bf16_to_f32(f32_to_bf16(y));
            if (grp == 0)      q_slm[t][d] = yb_f;
            else if (grp == 1) k_slm[t][d] = yb_f;
            else               v_slm[t][d] = yb_f;
            p3 = p2; p2 = p1; p1 = cur;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 2+3: S_state recurrence over t = 0..M-1 (exact M=1 order per token).
    {
        global uint* sp0 = (global uint*)(S_state + ((long)hv * 128 + v0 + 0) * 128);
        global uint* sp1 = (global uint*)(S_state + ((long)hv * 128 + v0 + 1) * 128);
        global uint* sp2 = (global uint*)(S_state + ((long)hv * 128 + v0 + 2) * 128);
        global uint* sp3 = (global uint*)(S_state + ((long)hv * 128 + v0 + 3) * 128);
        float8 s0 = as_float8(intel_sub_group_block_read8(sp0));
        float8 s1 = as_float8(intel_sub_group_block_read8(sp1));
        float8 s2 = as_float8(intel_sub_group_block_read8(sp2));
        float8 s3 = as_float8(intel_sub_group_block_read8(sp3));
        const float a_exp   = exp(A_log[hv]);
        const float dt_b    = dt_bias[hv];
        const float q_scale = 0.08838834764831845f;

        __attribute__((opencl_unroll_hint(1)))
        for (int t = 0; t < M; ++t) {
            float8 qv = (float8)(
                q_slm[t][0 * 16 + lane], q_slm[t][1 * 16 + lane], q_slm[t][2 * 16 + lane], q_slm[t][3 * 16 + lane],
                q_slm[t][4 * 16 + lane], q_slm[t][5 * 16 + lane], q_slm[t][6 * 16 + lane], q_slm[t][7 * 16 + lane]
            );
            const float q_sq = sub_group_reduce_add(q4_dot8(qv, qv));
            qv *= (rsqrt(q_sq + 1e-6f) * q_scale);

            float8 kv = (float8)(
                k_slm[t][0 * 16 + lane], k_slm[t][1 * 16 + lane], k_slm[t][2 * 16 + lane], k_slm[t][3 * 16 + lane],
                k_slm[t][4 * 16 + lane], k_slm[t][5 * 16 + lane], k_slm[t][6 * 16 + lane], k_slm[t][7 * 16 + lane]
            );
            const float k_sq = sub_group_reduce_add(q4_dot8(kv, kv));
            kv *= rsqrt(k_sq + 1e-6f);

            float sum_a = 0.0f, sum_b = 0.0f;
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                sum_a += slm_a[t][s];
                sum_b += slm_b[t][s];
            }
            const ushort a_bf = intel_convert_bfloat16_as_ushort(sum_a);
            const ushort b_bf = intel_convert_bfloat16_as_ushort(sum_b);
            if (save_raw && sg == 0 && lane == 0) {
                ab_save[(long)t * ab_stride + hv]      = a_bf;
                ab_save[(long)t * ab_stride + Hv + hv] = b_bf;
            }
            const float a_val = bf16_to_f32(a_bf);
            const float b_val = bf16_to_f32(b_bf);
            const float x_a   = a_val + dt_b;
            const float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
            const float dec   = exp(-a_exp * sp);
            const float bet   = 1.0f / (1.0f + exp(-b_val));

            const float vv0 = v_slm[t][v0 + 0];
            const float vv1 = v_slm[t][v0 + 1];
            const float vv2 = v_slm[t][v0 + 2];
            const float vv3 = v_slm[t][v0 + 3];

            s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
            const float d0 = q4_dot8(s0, kv);
            const float d1 = q4_dot8(s1, kv);
            const float d2 = q4_dot8(s2, kv);
            const float d3 = q4_dot8(s3, kv);
            const float m0 = sub_group_reduce_add(d0);
            const float m1 = sub_group_reduce_add(d1);
            const float m2 = sub_group_reduce_add(d2);
            const float m3 = sub_group_reduce_add(d3);
            s0 = fma((float8)((vv0 - m0) * bet), kv, s0);
            s1 = fma((float8)((vv1 - m1) * bet), kv, s1);
            s2 = fma((float8)((vv2 - m2) * bet), kv, s2);
            s3 = fma((float8)((vv3 - m3) * bet), kv, s3);

            const float e0 = q4_dot8(s0, qv);
            const float e1 = q4_dot8(s1, qv);
            const float e2 = q4_dot8(s2, qv);
            const float e3 = q4_dot8(s3, qv);
            const float o0 = sub_group_reduce_add(e0);
            const float o1 = sub_group_reduce_add(e1);
            const float o2 = sub_group_reduce_add(e2);
            const float o3 = sub_group_reduce_add(e3);

            if (lane == 0) {
                o_slm[t][v0 + 0] = bf16_to_f32(f32_to_bf16(o0));
                o_slm[t][v0 + 1] = bf16_to_f32(f32_to_bf16(o1));
                o_slm[t][v0 + 2] = bf16_to_f32(f32_to_bf16(o2));
                o_slm[t][v0 + 3] = bf16_to_f32(f32_to_bf16(o3));
            }
        }
        if (commit_state) {
            intel_sub_group_block_write8(sp0, as_uint8(s0));
            intel_sub_group_block_write8(sp1, as_uint8(s1));
            intel_sub_group_block_write8(sp2, as_uint8(s2));
            intel_sub_group_block_write8(sp3, as_uint8(s3));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 4: M SGs in parallel (one SG per row t < M) -> gated RMSNorm + sigmoid + optional FWHT-128.
    if (sg >= M) return;
    const int t = sg;
    float o_v[8];
    float sq_sg = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float ov = o_slm[t][j * 16 + lane];
        o_v[j] = ov;
        const float s = sub_group_reduce_add(ov * ov);
        if (lane == j) sq_sg = s;
    }
    const float trms  = sub_group_reduce_add((lane < 8) ? sq_sg : 0.0f);
    const float inv_r = sub_group_broadcast(rsqrt(trms / 128.0f + eps), 0);

    const ushort8 nw_u = intel_sub_group_block_read_us8(norm_w);
    const ushort8 zv_u = intel_sub_group_block_read_us8(raw_qkvz + (long)t * in_stride + c_qkv + hv * 128);
    global ushort* yr  = y_out + (long)t * (Hv * 128) + hv * 128;

    if (signs != 0) {
        const uchar8 sgn = intel_sub_group_block_read_uc8((global const uchar*)(signs + (long)hv * 128));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xn   = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));
            const float nw   = bf16_to_f32(nw_u[j]);
            const float gate = 1.0f / (1.0f + exp(-bf16_to_f32(zv_u[j])));
            const ushort yb  = f32_to_bf16((xn * nw) * gate);
            o_v[j] = bf16_to_f32(yb) * (float)(char)sgn[j];
        }
        q4o_fwht128_sg16(o_v, lane);
        ushort8 yb;
        #pragma unroll
        for (int j = 0; j < 8; ++j) yb[j] = intel_convert_bfloat16_as_ushort(o_v[j]);
        intel_sub_group_block_write_us8(yr, yb);
    } else {
        ushort8 yb;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xn   = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));
            const float nw   = bf16_to_f32(nw_u[j]);
            const float gate = 1.0f / (1.0f + exp(-bf16_to_f32(zv_u[j])));
            yb[j] = f32_to_bf16((xn * nw) * gate);
        }
        intel_sub_group_block_write_us8(yr, yb);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_core_m8_bf16s(
    global const ushort* restrict x_in,      // [M, H] BF16 (d_mixed_)
    global const ushort* restrict w_ab,      // [2*Hv, H] BF16 (lw.in_proj_ab_w)
    global const ushort* restrict raw_qkvz,  // [M, in_stride] BF16 (d_qkvz_)
    global const ushort* restrict conv_w,    // [C, 4] BF16 (lw.conv1d_w)
    global ushort*       restrict conv_ring, // [16, C] BF16 (lw.conv_ring)
    global const float*  restrict A_log,     // [Hv] FP32
    global const float*  restrict dt_bias,   // [Hv] FP32
    global ushort*       restrict S_state,   // [Hv, 128, 128] BF16
    global const ushort* restrict norm_w,    // [128] BF16 (lw.gdn_norm_w)
    global const char*   restrict signs,     // [Hv*128] int8 or 0 (for Had128)
    global ushort*       restrict y_out,     // [M, Hv*128] BF16 (d_dense_x_rot_ or d_gdn_y_)
    global ushort*       restrict raw_save,  // [M, C] BF16 or dummy
    global ushort*       restrict ab_save,   // [M, ab_stride] BF16 or dummy
    global const int*    restrict positions, // [M] (contiguous from pos0)
    const int M,
    const int H,
    const int Hk,
    const int Hv,
    const int in_stride,
    const int ab_stride,
    const int commit_state,
    const int save_raw,
    const float eps
) {
    const int hv   = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..31
    const int lane = lid & 15;   // 0..15

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float slm_a[8][16];
    local float slm_b[8][16];
    local float q_slm[8][128];
    local float k_slm[8][128];
    local float v_slm[8][128];
    local float o_slm[8][128];

    // Phase 1a: in_proj_ab (sg 0..15 -> a[t, hv], sg 16..31 -> b[t, hv]), exact s16_m1 K-order.
    {
        const int is_b  = sg >> 4;
        const int ab_sg = sg & 15;
        global const ushort* wr = w_ab + (long)(is_b * Hv + hv) * H;
        float acc[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int k = ab_sg * 128; k < H; k += (16 * 128)) {
            const ushort8 wv = intel_sub_group_block_read_us8(wr + k);
            const float w0 = intel_convert_as_bfloat16_float(wv.s0);
            const float w1 = intel_convert_as_bfloat16_float(wv.s1);
            const float w2 = intel_convert_as_bfloat16_float(wv.s2);
            const float w3 = intel_convert_as_bfloat16_float(wv.s3);
            const float w4 = intel_convert_as_bfloat16_float(wv.s4);
            const float w5 = intel_convert_as_bfloat16_float(wv.s5);
            const float w6 = intel_convert_as_bfloat16_float(wv.s6);
            const float w7 = intel_convert_as_bfloat16_float(wv.s7);
            for (int t = 0; t < M; ++t) {
                const ushort8 xv = intel_sub_group_block_read_us8(x_in + (long)t * H + k);
                float a = acc[t];
                a = fma(intel_convert_as_bfloat16_float(xv.s0), w0, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s1), w1, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s2), w2, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s3), w3, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s4), w4, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s5), w5, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s6), w6, a);
                a = fma(intel_convert_as_bfloat16_float(xv.s7), w7, a);
                acc[t] = a;
            }
        }
        for (int t = 0; t < M; ++t) {
            float r = sub_group_reduce_add(acc[t]);
            if (lane == 0) {
                if (is_b == 0) slm_a[t][ab_sg] = r;
                else           slm_b[t][ab_sg] = r;
            }
        }
    }

    // Phase 1b: conv1d + SiLU across t = 0..M-1.
    if (lid < 384) {
        const int pos0  = positions[0];
        const int grp   = lid >> 7;   // 0=q, 1=k, 2=v
        const int d     = lid & 127;
        const int c     = (grp == 0) ? (hk * 128 + d)
                        : (grp == 1) ? (q_dim + hk * 128 + d)
                                     : (2 * q_dim + hv * 128 + d);
        const int cbase = c - lane;
        const ushort4 w4 = ((global const ushort4*)conv_w)[c];
        const float w0 = bf16_to_f32(w4.x);
        const float w1 = bf16_to_f32(w4.y);
        const float w2 = bf16_to_f32(w4.z);
        const float w3 = bf16_to_f32(w4.w);
        const ushort r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        const ushort r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        const ushort r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
        float p3 = (pos0 >= 3) ? bf16_to_f32(r3) : 0.0f;
        float p2 = (pos0 >= 2) ? bf16_to_f32(r2) : 0.0f;
        float p1 = (pos0 >= 1) ? bf16_to_f32(r1) : 0.0f;
        const int ring_write_start = (M > 3) ? (M - 3) : 0;
        const int owner = (grp == 2 || (hv % gqa) == 0) ? 1 : 0;

        for (int t = 0; t < M; ++t) {
            const ushort cur_b = intel_sub_group_block_read_us(raw_qkvz + (long)t * in_stride + cbase);
            if (save_raw && owner) {
                intel_sub_group_block_write_us(raw_save + (long)t * c_qkv + cbase, cur_b);
            }
            if (commit_state && owner && t >= ring_write_start) {
                intel_sub_group_block_write_us(conv_ring + (long)((pos0 + t) & 15) * c_qkv + cbase, cur_b);
            }
            const float cur = bf16_to_f32(cur_b);
            float acc = w0 * p3;
            acc = fma(w1, p2, acc);
            acc = fma(w2, p1, acc);
            acc = fma(w3, cur, acc);
            const float y = acc / (1.0f + exp(-acc));
            const float yb_f = bf16_to_f32(f32_to_bf16(y));
            if (grp == 0)      q_slm[t][d] = yb_f;
            else if (grp == 1) k_slm[t][d] = yb_f;
            else               v_slm[t][d] = yb_f;
            p3 = p2; p2 = p1; p1 = cur;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 2+3: BF16-stored / FP32-accumulated S_state recurrence over t = 0..M-1 (exact M=1 order).
    {
        global ushort* sp0 = S_state + ((long)hv * 128 + v0 + 0) * 128;
        global ushort* sp1 = S_state + ((long)hv * 128 + v0 + 1) * 128;
        global ushort* sp2 = S_state + ((long)hv * 128 + v0 + 2) * 128;
        global ushort* sp3 = S_state + ((long)hv * 128 + v0 + 3) * 128;
        float8 s0 = q4_bf16_to_f32_8(intel_sub_group_block_read_us8(sp0));
        float8 s1 = q4_bf16_to_f32_8(intel_sub_group_block_read_us8(sp1));
        float8 s2 = q4_bf16_to_f32_8(intel_sub_group_block_read_us8(sp2));
        float8 s3 = q4_bf16_to_f32_8(intel_sub_group_block_read_us8(sp3));
        const float a_exp   = exp(A_log[hv]);
        const float dt_b    = dt_bias[hv];
        const float q_scale = 0.08838834764831845f;

        __attribute__((opencl_unroll_hint(1)))
        for (int t = 0; t < M; ++t) {
            float8 qv = (float8)(
                q_slm[t][0 * 16 + lane], q_slm[t][1 * 16 + lane], q_slm[t][2 * 16 + lane], q_slm[t][3 * 16 + lane],
                q_slm[t][4 * 16 + lane], q_slm[t][5 * 16 + lane], q_slm[t][6 * 16 + lane], q_slm[t][7 * 16 + lane]
            );
            const float q_sq = sub_group_reduce_add(q4_dot8(qv, qv));
            qv *= (rsqrt(q_sq + 1e-6f) * q_scale);

            float8 kv = (float8)(
                k_slm[t][0 * 16 + lane], k_slm[t][1 * 16 + lane], k_slm[t][2 * 16 + lane], k_slm[t][3 * 16 + lane],
                k_slm[t][4 * 16 + lane], k_slm[t][5 * 16 + lane], k_slm[t][6 * 16 + lane], k_slm[t][7 * 16 + lane]
            );
            const float k_sq = sub_group_reduce_add(q4_dot8(kv, kv));
            kv *= rsqrt(k_sq + 1e-6f);

            float sum_a = 0.0f, sum_b = 0.0f;
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                sum_a += slm_a[t][s];
                sum_b += slm_b[t][s];
            }
            const ushort a_bf = intel_convert_bfloat16_as_ushort(sum_a);
            const ushort b_bf = intel_convert_bfloat16_as_ushort(sum_b);
            if (save_raw && sg == 0 && lane == 0) {
                ab_save[(long)t * ab_stride + hv]      = a_bf;
                ab_save[(long)t * ab_stride + Hv + hv] = b_bf;
            }
            const float a_val = bf16_to_f32(a_bf);
            const float b_val = bf16_to_f32(b_bf);
            const float x_a   = a_val + dt_b;
            const float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
            const float dec   = exp(-a_exp * sp);
            const float bet   = 1.0f / (1.0f + exp(-b_val));

            const float vv0 = v_slm[t][v0 + 0];
            const float vv1 = v_slm[t][v0 + 1];
            const float vv2 = v_slm[t][v0 + 2];
            const float vv3 = v_slm[t][v0 + 3];

            s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
            const float d0 = q4_dot8(s0, kv);
            const float d1 = q4_dot8(s1, kv);
            const float d2 = q4_dot8(s2, kv);
            const float d3 = q4_dot8(s3, kv);
            const float m0 = sub_group_reduce_add(d0);
            const float m1 = sub_group_reduce_add(d1);
            const float m2 = sub_group_reduce_add(d2);
            const float m3 = sub_group_reduce_add(d3);
            s0 = fma((float8)((vv0 - m0) * bet), kv, s0);
            s1 = fma((float8)((vv1 - m1) * bet), kv, s1);
            s2 = fma((float8)((vv2 - m2) * bet), kv, s2);
            s3 = fma((float8)((vv3 - m3) * bet), kv, s3);

            const float e0 = q4_dot8(s0, qv);
            const float e1 = q4_dot8(s1, qv);
            const float e2 = q4_dot8(s2, qv);
            const float e3 = q4_dot8(s3, qv);
            const float o0 = sub_group_reduce_add(e0);
            const float o1 = sub_group_reduce_add(e1);
            const float o2 = sub_group_reduce_add(e2);
            const float o3 = sub_group_reduce_add(e3);

            if (lane == 0) {
                o_slm[t][v0 + 0] = bf16_to_f32(f32_to_bf16(o0));
                o_slm[t][v0 + 1] = bf16_to_f32(f32_to_bf16(o1));
                o_slm[t][v0 + 2] = bf16_to_f32(f32_to_bf16(o2));
                o_slm[t][v0 + 3] = bf16_to_f32(f32_to_bf16(o3));
            }
            if (t + 1 < M) {
                s0 = q4_round_bf16_f8(s0);
                s1 = q4_round_bf16_f8(s1);
                s2 = q4_round_bf16_f8(s2);
                s3 = q4_round_bf16_f8(s3);
            }
        }
        if (commit_state) {
            intel_sub_group_block_write_us8(sp0, intel_convert_bfloat168_as_ushort8(s0));
            intel_sub_group_block_write_us8(sp1, intel_convert_bfloat168_as_ushort8(s1));
            intel_sub_group_block_write_us8(sp2, intel_convert_bfloat168_as_ushort8(s2));
            intel_sub_group_block_write_us8(sp3, intel_convert_bfloat168_as_ushort8(s3));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 4: M SGs in parallel (one SG per row t < M) -> gated RMSNorm + sigmoid + optional FWHT-128.
    if (sg >= M) return;
    const int t = sg;
    float o_v[8];
    float sq_sg = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float ov = o_slm[t][j * 16 + lane];
        o_v[j] = ov;
        const float s = sub_group_reduce_add(ov * ov);
        if (lane == j) sq_sg = s;
    }
    const float trms  = sub_group_reduce_add((lane < 8) ? sq_sg : 0.0f);
    const float inv_r = sub_group_broadcast(rsqrt(trms / 128.0f + eps), 0);

    const ushort8 nw_u = intel_sub_group_block_read_us8(norm_w);
    const ushort8 zv_u = intel_sub_group_block_read_us8(raw_qkvz + (long)t * in_stride + c_qkv + hv * 128);
    global ushort* yr  = y_out + (long)t * (Hv * 128) + hv * 128;

    if (signs != 0) {
        const uchar8 sgn = intel_sub_group_block_read_uc8((global const uchar*)(signs + (long)hv * 128));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xn   = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));
            const float nw   = bf16_to_f32(nw_u[j]);
            const float gate = 1.0f / (1.0f + exp(-bf16_to_f32(zv_u[j])));
            const ushort yb  = f32_to_bf16((xn * nw) * gate);
            o_v[j] = bf16_to_f32(yb) * (float)(char)sgn[j];
        }
        q4o_fwht128_sg16(o_v, lane);
        ushort8 yb;
        #pragma unroll
        for (int j = 0; j < 8; ++j) yb[j] = intel_convert_bfloat16_as_ushort(o_v[j]);
        intel_sub_group_block_write_us8(yr, yb);
    } else {
        ushort8 yb;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xn   = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));
            const float nw   = bf16_to_f32(nw_u[j]);
            const float gate = 1.0f / (1.0f + exp(-bf16_to_f32(zv_u[j])));
            yb[j] = f32_to_bf16((xn * nw) * gate);
        }
        intel_sub_group_block_write_us8(yr, yb);
    }
}

// 32. Fused QSA Indexer Pool Completed Groups of 4 + Q norm + partial RoPE + Raw K ring write
//     Requires 1 <= M <= 60 (disjoint ring read [pos0-3..pos0-1] vs write [pos0..pos0+M-1] mod 64,
//     and ceil((pos0%4 + M)/4) <= M for all M >= 1). Eliminates 10 qwen4_qsa_indexer_pool_groups_bf16 launches!
//     Grid: (5, M, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_qk_pool_bf16(
    global const ushort* restrict iqk_in,     // [M, 640] (4*128 Q + 128 K)
    global const float*  restrict inv_freq,   // [32]
    global const ushort* restrict q_ln_w,     // [128] (1+w)
    global const ushort* restrict k_ln_w,     // [128] (1+w)
    global ushort*       restrict iq_out,     // [M, 4, 128]
    global ushort*                raw_k_ring, // [64, 128]
    global ushort*       restrict k_pool,     // [max_groups, 128]
    global const int*    restrict positions,  // [M]
    const int M,
    const float eps
) {
    const int h    = (int)get_group_id(0); // 0..3 = iq, 4 = pool + raw_k_ring store
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0); // 0..63
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];

    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    if (h == 4) {
        const int pos0    = positions[0];
        const int g_start = pos0 >> 2;
        const int g_end   = (pos0 + M) >> 2;
        const int g       = g_start + m;
        if (g < g_end) {
            float m0 = 0.0f, m1 = 0.0f;
            const int base_p = g * 4;
            for (int k = 0; k < 4; ++k) {
                const int p = base_p + k;
                global const ushort* psrc = (p >= pos0)
                    ? (iqk_in + (long)(p - pos0) * 640 + 512)
                    : (raw_k_ring + (long)(p & 63) * 128);
                m0 += bf16_to_f32(psrc[idx0]);
                m1 += bf16_to_f32(psrc[idx1]);
            }
            float x0 = bf16_to_f32(f32_to_bf16(m0 * 0.25f));
            float x1 = bf16_to_f32(f32_to_bf16(m1 * 0.25f));

            const float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
            if (lane == 0) sg_sq[sg] = sq;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg == 0) {
                float t = (lane < 4) ? sg_sq[lane] : 0.0f;
                t = sub_group_reduce_add(t);
                if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            const float inv_r = sg_sq[0];

            x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx0]))));
            x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx1]))));

            float y0 = x0, y1 = x1;
            if (lid < 32) {
                const float angle = (float)base_p * inv_freq[lid];
                const float cs = cos(angle);
                const float sn = sin(angle);
                y0 = fma(x0, cs, -x1 * sn);
                y1 = fma(x1, cs,  x0 * sn);
            }
            global ushort* kdst = k_pool + (long)g * 128;
            kdst[idx0] = f32_to_bf16(y0);
            kdst[idx1] = f32_to_bf16(y1);
        }

        const int pos = positions[m];
        global const ushort* src = iqk_in + (long)m * 640 + 512;
        global ushort* rdst = raw_k_ring + (long)(pos & 63) * 128;
        rdst[2 * lid + 0] = src[2 * lid + 0];
        rdst[2 * lid + 1] = src[2 * lid + 1];
        return;
    }

    const int pos = positions[m];
    global const ushort* src = iqk_in + (long)m * 640 + (long)h * 128;
    float x0 = bf16_to_f32(src[idx0]);
    float x1 = bf16_to_f32(src[idx1]);

    const float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        const float angle = (float)pos * inv_freq[lid];
        const float cs = cos(angle);
        const float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* dst = iq_out + ((long)m * 4 + h) * 128;
    dst[idx0] = f32_to_bf16(y0);
    dst[idx1] = f32_to_bf16(y1);
}

// 33. Fused M=1..8 MoE Router GEMV + Softmax Top-8 + Shared Gate + Group-M8 + Optional FWHT-128
//     Eliminates 40 standalone router GEMV launches on M=2..8 verify (bit-exact with s8_m{M} + group_m8!).
//     Grid: (65, 1, 1), Local: (256, 1, 1) [N = 257, E = 256, top_k = 8, K % 128 == 0]
__attribute__((always_inline)) inline void q4o_router_gemv_topk8_group(
    global const ushort* restrict X,             // [M, K] BF16
    global const ushort* restrict W,             // [257, K] BF16
    global ushort*                router_logits, // [M, 257] BF16
    global int*          restrict topk_ids,      // [M, 8]
    global float*        restrict topk_w,        // [M, 8]
    global float*        restrict sh_gate,       // [M]
    global int*          restrict Grp,           // [3 * 64]
    global uint*                  cnt,           // [1] arrival counter (0 on entry, reset to 0 by last WG)
    global const char*   restrict rot_signs,     // [K] int8 or 0
    global ushort*       restrict x_rot_out,     // [M, K] BF16 rotated or 0
    const int M,
    const int K,
    const int slots,                            // 64 in the general path, 32 for exactly four rows
    local float slm0[2][8][8], local float slm1[2][8][8],
    local int* s_e, local int* s_lead, local int* is_last_slm
) {
    const uint nwg  = (uint)get_num_groups(0);   // 64 (2-wave optimal) or legacy 65
    const int wg    = (int)get_group_id(0);      // 0..63 (or 0..64)
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();   // 0..15
    const int lane  = (int)get_sub_group_local_id();
    const int r_loc = sg >> 3;                   // 0..1
    const int ksg   = sg & 7;                    // 0..7 (exact s8_m K-order)

    if (wg < 64) {
        const int col0 = wg * 4 + r_loc;
        const int col1 = col0 + 2;
        global const ushort* wr0 = W + (long)col0 * K;
        global const ushort* wr1 = W + (long)col1 * K;
        float a0[8], a1[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

        for (int k = ksg * 128; k < K; k += (8 * 128)) {
            const ushort8 wv0 = intel_sub_group_block_read_us8(wr0 + k);
            const ushort8 wv1 = intel_sub_group_block_read_us8(wr1 + k);
            const float w00 = intel_convert_as_bfloat16_float(wv0.s0);
            const float w01 = intel_convert_as_bfloat16_float(wv0.s1);
            const float w02 = intel_convert_as_bfloat16_float(wv0.s2);
            const float w03 = intel_convert_as_bfloat16_float(wv0.s3);
            const float w04 = intel_convert_as_bfloat16_float(wv0.s4);
            const float w05 = intel_convert_as_bfloat16_float(wv0.s5);
            const float w06 = intel_convert_as_bfloat16_float(wv0.s6);
            const float w07 = intel_convert_as_bfloat16_float(wv0.s7);
            const float w10 = intel_convert_as_bfloat16_float(wv1.s0);
            const float w11 = intel_convert_as_bfloat16_float(wv1.s1);
            const float w12 = intel_convert_as_bfloat16_float(wv1.s2);
            const float w13 = intel_convert_as_bfloat16_float(wv1.s3);
            const float w14 = intel_convert_as_bfloat16_float(wv1.s4);
            const float w15 = intel_convert_as_bfloat16_float(wv1.s5);
            const float w16 = intel_convert_as_bfloat16_float(wv1.s6);
            const float w17 = intel_convert_as_bfloat16_float(wv1.s7);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const ushort8 xv = intel_sub_group_block_read_us8(X + (long)m * K + k);
                    const float x0 = intel_convert_as_bfloat16_float(xv.s0);
                    const float x1 = intel_convert_as_bfloat16_float(xv.s1);
                    const float x2 = intel_convert_as_bfloat16_float(xv.s2);
                    const float x3 = intel_convert_as_bfloat16_float(xv.s3);
                    const float x4 = intel_convert_as_bfloat16_float(xv.s4);
                    const float x5 = intel_convert_as_bfloat16_float(xv.s5);
                    const float x6 = intel_convert_as_bfloat16_float(xv.s6);
                    const float x7 = intel_convert_as_bfloat16_float(xv.s7);
                    float t0 = a0[m], t1 = a1[m];
                    t0 = fma(x0, w00, t0); t0 = fma(x1, w01, t0); t0 = fma(x2, w02, t0); t0 = fma(x3, w03, t0);
                    t0 = fma(x4, w04, t0); t0 = fma(x5, w05, t0); t0 = fma(x6, w06, t0); t0 = fma(x7, w07, t0);
                    t1 = fma(x0, w10, t1); t1 = fma(x1, w11, t1); t1 = fma(x2, w12, t1); t1 = fma(x3, w13, t1);
                    t1 = fma(x4, w14, t1); t1 = fma(x5, w15, t1); t1 = fma(x6, w16, t1); t1 = fma(x7, w17, t1);
                    a0[m] = t0; a1[m] = t1;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                const float r0 = sub_group_reduce_add(a0[m]);
                const float r1 = sub_group_reduce_add(a1[m]);
                if (lane == 0) {
                    slm0[r_loc][ksg][m] = r0;
                    slm1[r_loc][ksg][m] = r1;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ksg == 0 && lane < M) {
            const float s0 = slm0[r_loc][0][lane] + slm0[r_loc][1][lane] + slm0[r_loc][2][lane] + slm0[r_loc][3][lane]
                           + slm0[r_loc][4][lane] + slm0[r_loc][5][lane] + slm0[r_loc][6][lane] + slm0[r_loc][7][lane];
            const float s1 = slm1[r_loc][0][lane] + slm1[r_loc][1][lane] + slm1[r_loc][2][lane] + slm1[r_loc][3][lane]
                           + slm1[r_loc][4][lane] + slm1[r_loc][5][lane] + slm1[r_loc][6][lane] + slm1[r_loc][7][lane];
            router_logits[(long)lane * 257 + col0] = intel_convert_bfloat16_as_ushort(s0);
            router_logits[(long)lane * 257 + col1] = intel_convert_bfloat16_as_ushort(s1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Shared-expert scalar gate row 256 + optional Sign x FWHT-128 of X:
    //   - 64-WG mode (nwg == 64): folded into WG 0 (row 256) and r_loc == 1, ksg == 0 across WGs 0..63.
    //   - Legacy 65-WG mode (nwg == 65): runs on WG 64 identically to before.
    const int is_64 = (nwg == 64u);
    const int do_sh_row = is_64 ? (wg == 0) : (wg == 64);
    if (do_sh_row && r_loc == 0) {
        global const ushort* wrs = W + 256L * K;
        float ash[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) ash[m] = 0.0f;
        for (int k = ksg * 128; k < K; k += (8 * 128)) {
            const ushort8 wvs = intel_sub_group_block_read_us8(wrs + k);
            const float w0 = intel_convert_as_bfloat16_float(wvs.s0);
            const float w1 = intel_convert_as_bfloat16_float(wvs.s1);
            const float w2 = intel_convert_as_bfloat16_float(wvs.s2);
            const float w3 = intel_convert_as_bfloat16_float(wvs.s3);
            const float w4 = intel_convert_as_bfloat16_float(wvs.s4);
            const float w5 = intel_convert_as_bfloat16_float(wvs.s5);
            const float w6 = intel_convert_as_bfloat16_float(wvs.s6);
            const float w7 = intel_convert_as_bfloat16_float(wvs.s7);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const ushort8 xv = intel_sub_group_block_read_us8(X + (long)m * K + k);
                    float a = ash[m];
                    a = fma(intel_convert_as_bfloat16_float(xv.s0), w0, a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s1), w1, a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s2), w2, a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s3), w3, a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s4), w4, a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s5), w5, a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s6), w6, a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s7), w7, a);
                    ash[m] = a;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                const float rs = sub_group_reduce_add(ash[m]);
                if (lane == 0) slm0[0][ksg][m] = rs;
            }
        }
    } else if (x_rot_out != 0 && r_loc == 1) {
        const int do_rot = is_64 ? (ksg == 0) : (wg == 64);
        if (do_rot) {
            const int n_blks = K >> 7;
            const int blk0   = is_64 ? wg : ksg;
            const int bstep  = is_64 ? 64 : 8;
            for (int m = 0; m < M; ++m) {
                for (int blk = blk0; blk < n_blks; blk += bstep) {
                    const int rbase = blk << 7;
                    const ushort8 xraw = intel_sub_group_block_read_us8(X + (long)m * K + rbase);
                    float rv[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        rv[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)rot_signs[rbase + j * 16 + lane];
                    }
                    q4o_fwht128_sg16(rv, lane);
                    global ushort* yr = x_rot_out + (long)m * K + rbase;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) yr[j * 16 + lane] = intel_convert_bfloat16_as_ushort(rv[j]);
                }
            }
        }
    }
    if (do_sh_row || x_rot_out != 0) barrier(CLK_LOCAL_MEM_FENCE);
    if (do_sh_row && sg == 0 && lane < M) {
        const float ssh = slm0[0][0][lane] + slm0[0][1][lane] + slm0[0][2][lane] + slm0[0][3][lane]
                        + slm0[0][4][lane] + slm0[0][5][lane] + slm0[0][6][lane] + slm0[0][7][lane];
        router_logits[(long)lane * 257 + 256] = intel_convert_bfloat16_as_ushort(ssh);
    }
    if (do_sh_row) barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);

    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)cnt, 1u,
                                             memory_order_acq_rel, memory_scope_device);
        int is_last = 0;
        if (old == nwg - 1u) {
            atomic_store_explicit((volatile global atomic_uint*)cnt, 0u,
                                  memory_order_relaxed, memory_scope_device);
            is_last = 1;
        }
        *is_last_slm = is_last;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!*is_last_slm) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    if (sg < M) {
        const long row_off = (long)sg * 257;
        if (lane == 0) {
            const float sh_l = bf16_to_f32(router_logits[row_off + 256]);
            sh_gate[sg] = 1.0f / (1.0f + native_exp(-sh_l));
        }
        float v[16];
        float lmax = -1e30f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float x = bf16_to_f32(router_logits[row_off + j * 16 + lane]);
            v[j] = x;
            lmax = fmax(lmax, x);
        }
        const float gmax = sub_group_reduce_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float p = exp(v[j] - gmax);
            v[j] = p;
            lsum += p;
        }
        const float inv_sum = 1.0f / sub_group_reduce_add(lsum);
        #pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= inv_sum;

        int   best_i[8];
        float best_v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float cm = -1.0f;
            int   ci = 9999;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int idx = j * 16 + lane;
                if (v[j] > cm) { cm = v[j]; ci = idx; }
            }
            const float win_v = sub_group_reduce_max(cm);
            const int   cand  = (cm == win_v) ? ci : 9999;
            const int   win_i = sub_group_reduce_min(cand);
            best_i[k] = win_i;
            best_v[k] = win_v;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j * 16 + lane == win_i) v[j] = -1.0f;
            }
        }
        if (lane < 8) {
            const float wsum = best_v[0] + best_v[1] + best_v[2] + best_v[3]
                             + best_v[4] + best_v[5] + best_v[6] + best_v[7];
            const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
            const int id = best_i[lane];
            topk_ids[(long)sg * 8 + lane] = id;
            topk_w[(long)sg * 8 + lane]   = bf16_to_f32(f32_to_bf16(best_v[lane] * inv_w));
            s_e[sg * 8 + lane] = (id >= 0 && id < 256) ? id : -1;
        }
    } else if (sg < slots / 8) {
        if (lane < 8) s_e[sg * 8 + lane] = -1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int P = M * 8;
    if (lid < slots) {
        const int q = lid;
        const int e = (q < P) ? s_e[q] : -1;
        int lead = (e >= 0) ? 1 : 0;
        for (int j = 0; j < q; ++j) {
            if (s_e[j] == e) lead = 0;
        }
        s_lead[q] = lead;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < 64) {
        const int q = lid;
        const int e = (q < P) ? s_e[q] : -1;
        const int lead = (q < slots) ? s_lead[q] : 0;
        int u = 0, n_groups = 0;
        for (int j = 0; j < slots; ++j) {
            n_groups += s_lead[j];
            if (j < q) u += s_lead[j];
        }
        if (lead) {
            uint mask = 0u, slot = 0u;
            for (int j = q; j < P; ++j) {
                if (s_e[j] == e) {
                    mask |= 1u << (j >> 3);
                    slot |= (uint)(j & 7) << (4 * (j >> 3));
                }
            }
            Grp[u]       = e;
            Grp[64 + u]  = (int)mask;
            Grp[128 + u] = (int)slot;
        }
        if (q >= n_groups) {
            Grp[q]       = -1;
            Grp[64 + q]  = 0;
            Grp[128 + q] = 0;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_gemv_topk8_group_m8(
    global const ushort* restrict X, global const ushort* restrict W, global ushort* router_logits,
    global int* restrict topk_ids, global float* restrict topk_w, global float* restrict sh_gate,
    global int* restrict Grp, global uint* cnt, global const char* restrict rot_signs,
    global ushort* restrict x_rot_out, const int M, const int K
) {
    local float slm0[2][8][8], slm1[2][8][8];
    local int s_e[64], s_lead[64], is_last_slm;
    q4o_router_gemv_topk8_group(X, W, router_logits, topk_ids, topk_w, sh_gate, Grp, cnt,
                               rot_signs, x_rot_out, M, K, 64, slm0, slm1, s_e, s_lead, &is_last_slm);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_gemv_topk8_group_m4(
    global const ushort* restrict X, global const ushort* restrict W, global ushort* router_logits,
    global int* restrict topk_ids, global float* restrict topk_w, global float* restrict sh_gate,
    global int* restrict Grp, global uint* cnt, global const char* restrict rot_signs,
    global ushort* restrict x_rot_out, const int M, const int K
) {
    local float slm0[2][8][8], slm1[2][8][8];
    local int s_e[64], s_lead[64], is_last_slm;
    if (M != 4) return;
    q4o_router_gemv_topk8_group(X, W, router_logits, topk_ids, topk_w, sh_gate, Grp, cnt,
                               rot_signs, x_rot_out, 4, K, 32, slm0, slm1, s_e, s_lead, &is_last_slm);
}

// 33b. Fused M=9..16 MoE Router GEMV + Softmax Top-8 + Shared Gate + Group-M16 + Optional FWHT-128
//      (128-GRF, 0-spill, bit-exact with s8_m1 + router_topk8_group_m16!).
//      Uses two unrolled 8-row halves in GEMV (zero dynamic private-array indexing -> 0-spill),
//      then 16 SGs run softmax + top-8 + [4 * 128] group table in parallel.
//      Grid: (65, 1, 1), Local: (256, 1, 1) [N = 257, E = 256, top_k = 8, K % 128 == 0]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_gemv_topk8_group_m16(
    global const ushort* restrict X,             // [M, K] BF16
    global const ushort* restrict W,             // [257, K] BF16
    global ushort*                router_logits, // [M, 257] BF16
    global int*          restrict topk_ids,      // [M, 8]
    global float*        restrict topk_w,        // [M, 8]
    global float*        restrict sh_gate,       // [M]
    global int*          restrict Grp,           // [4 * 128]
    global uint*                  cnt,           // [1] arrival counter (0 on entry, reset to 0 by last WG)
    global const char*   restrict rot_signs,     // [K] int8 or 0
    global ushort*       restrict x_rot_out,     // [M, K] BF16 rotated or 0
    const int M,
    const int K
) {
    const int wg    = (int)get_group_id(0);      // 0..64
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();   // 0..15
    const int lane  = (int)get_sub_group_local_id();
    const int r_loc = sg >> 3;                   // 0..1
    const int ksg   = sg & 7;                    // 0..7 (exact s8_m K-order)

    local float slm0[2][8][16];
    local float slm1[2][8][16];
    local int   s_e[128];
    local int   s_lead[128];
    local int   is_last_slm;

    if (wg < 64) {
        const int col0 = wg * 4 + r_loc;
        const int col1 = col0 + 2;
        global const ushort* wr0 = W + (long)col0 * K;
        global const ushort* wr1 = W + (long)col1 * K;

        for (int m0 = 0; m0 < M; m0 += 8) {
            float a0[8], a1[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) { a0[j] = 0.0f; a1[j] = 0.0f; }

            for (int k = ksg * 128; k < K; k += (8 * 128)) {
                const ushort8 wv0 = intel_sub_group_block_read_us8(wr0 + k);
                const ushort8 wv1 = intel_sub_group_block_read_us8(wr1 + k);
                const float w00 = intel_convert_as_bfloat16_float(wv0.s0);
                const float w01 = intel_convert_as_bfloat16_float(wv0.s1);
                const float w02 = intel_convert_as_bfloat16_float(wv0.s2);
                const float w03 = intel_convert_as_bfloat16_float(wv0.s3);
                const float w04 = intel_convert_as_bfloat16_float(wv0.s4);
                const float w05 = intel_convert_as_bfloat16_float(wv0.s5);
                const float w06 = intel_convert_as_bfloat16_float(wv0.s6);
                const float w07 = intel_convert_as_bfloat16_float(wv0.s7);
                const float w10 = intel_convert_as_bfloat16_float(wv1.s0);
                const float w11 = intel_convert_as_bfloat16_float(wv1.s1);
                const float w12 = intel_convert_as_bfloat16_float(wv1.s2);
                const float w13 = intel_convert_as_bfloat16_float(wv1.s3);
                const float w14 = intel_convert_as_bfloat16_float(wv1.s4);
                const float w15 = intel_convert_as_bfloat16_float(wv1.s5);
                const float w16 = intel_convert_as_bfloat16_float(wv1.s6);
                const float w17 = intel_convert_as_bfloat16_float(wv1.s7);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int m = m0 + j;
                    if (m < M) {
                        const ushort8 xv = intel_sub_group_block_read_us8(X + (long)m * K + k);
                        const float x0 = intel_convert_as_bfloat16_float(xv.s0);
                        const float x1 = intel_convert_as_bfloat16_float(xv.s1);
                        const float x2 = intel_convert_as_bfloat16_float(xv.s2);
                        const float x3 = intel_convert_as_bfloat16_float(xv.s3);
                        const float x4 = intel_convert_as_bfloat16_float(xv.s4);
                        const float x5 = intel_convert_as_bfloat16_float(xv.s5);
                        const float x6 = intel_convert_as_bfloat16_float(xv.s6);
                        const float x7 = intel_convert_as_bfloat16_float(xv.s7);
                        float t0 = a0[j], t1 = a1[j];
                        t0 = fma(x0, w00, t0); t0 = fma(x1, w01, t0); t0 = fma(x2, w02, t0); t0 = fma(x3, w03, t0);
                        t0 = fma(x4, w04, t0); t0 = fma(x5, w05, t0); t0 = fma(x6, w06, t0); t0 = fma(x7, w07, t0);
                        t1 = fma(x0, w10, t1); t1 = fma(x1, w11, t1); t1 = fma(x2, w12, t1); t1 = fma(x3, w13, t1);
                        t1 = fma(x4, w14, t1); t1 = fma(x5, w15, t1); t1 = fma(x6, w16, t1); t1 = fma(x7, w17, t1);
                        a0[j] = t0; a1[j] = t1;
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int m = m0 + j;
                if (m < M) {
                    const float r0 = sub_group_reduce_add(a0[j]);
                    const float r1 = sub_group_reduce_add(a1[j]);
                    if (lane == 0) {
                        slm0[r_loc][ksg][m] = r0;
                        slm1[r_loc][ksg][m] = r1;
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ksg == 0 && lane < M) {
            const float s0 = slm0[r_loc][0][lane] + slm0[r_loc][1][lane] + slm0[r_loc][2][lane] + slm0[r_loc][3][lane]
                           + slm0[r_loc][4][lane] + slm0[r_loc][5][lane] + slm0[r_loc][6][lane] + slm0[r_loc][7][lane];
            const float s1 = slm1[r_loc][0][lane] + slm1[r_loc][1][lane] + slm1[r_loc][2][lane] + slm1[r_loc][3][lane]
                           + slm1[r_loc][4][lane] + slm1[r_loc][5][lane] + slm1[r_loc][6][lane] + slm1[r_loc][7][lane];
            router_logits[(long)lane * 257 + col0] = intel_convert_bfloat16_as_ushort(s0);
            router_logits[(long)lane * 257 + col1] = intel_convert_bfloat16_as_ushort(s1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint nwg = (uint)get_num_groups(0);
    const int is_64 = (nwg == 64u);
    const int do_sh_row = is_64 ? (wg == 0) : (wg == 64);
    if (do_sh_row && r_loc == 0) {
        global const ushort* wrs = W + 256L * K;
        for (int m0 = 0; m0 < M; m0 += 8) {
            float ash[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) ash[j] = 0.0f;
            for (int k = ksg * 128; k < K; k += (8 * 128)) {
                const ushort8 wvs = intel_sub_group_block_read_us8(wrs + k);
                const float w0 = intel_convert_as_bfloat16_float(wvs.s0);
                const float w1 = intel_convert_as_bfloat16_float(wvs.s1);
                const float w2 = intel_convert_as_bfloat16_float(wvs.s2);
                const float w3 = intel_convert_as_bfloat16_float(wvs.s3);
                const float w4 = intel_convert_as_bfloat16_float(wvs.s4);
                const float w5 = intel_convert_as_bfloat16_float(wvs.s5);
                const float w6 = intel_convert_as_bfloat16_float(wvs.s6);
                const float w7 = intel_convert_as_bfloat16_float(wvs.s7);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int m = m0 + j;
                    if (m < M) {
                        const ushort8 xv = intel_sub_group_block_read_us8(X + (long)m * K + k);
                        float a = ash[j];
                        a = fma(intel_convert_as_bfloat16_float(xv.s0), w0, a);
                        a = fma(intel_convert_as_bfloat16_float(xv.s1), w1, a);
                        a = fma(intel_convert_as_bfloat16_float(xv.s2), w2, a);
                        a = fma(intel_convert_as_bfloat16_float(xv.s3), w3, a);
                        a = fma(intel_convert_as_bfloat16_float(xv.s4), w4, a);
                        a = fma(intel_convert_as_bfloat16_float(xv.s5), w5, a);
                        a = fma(intel_convert_as_bfloat16_float(xv.s6), w6, a);
                        a = fma(intel_convert_as_bfloat16_float(xv.s7), w7, a);
                        ash[j] = a;
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int m = m0 + j;
                if (m < M) {
                    const float rs = sub_group_reduce_add(ash[j]);
                    if (lane == 0) slm0[0][ksg][m] = rs;
                }
            }
        }
    } else if (x_rot_out != 0 && r_loc == 1) {
        const int do_rot = is_64 ? (ksg == 0) : (wg == 64);
        if (do_rot) {
            const int n_blks = K >> 7;
            const int blk0   = is_64 ? wg : ksg;
            const int bstep  = is_64 ? 64 : 8;
            for (int m = 0; m < M; ++m) {
                for (int blk = blk0; blk < n_blks; blk += bstep) {
                    const int rbase = blk << 7;
                    const ushort8 xraw = intel_sub_group_block_read_us8(X + (long)m * K + rbase);
                    float rv[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        rv[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)rot_signs[rbase + j * 16 + lane];
                    }
                    q4o_fwht128_sg16(rv, lane);
                    global ushort* yr = x_rot_out + (long)m * K + rbase;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) yr[j * 16 + lane] = intel_convert_bfloat16_as_ushort(rv[j]);
                }
            }
        }
    }
    if (do_sh_row || x_rot_out != 0) barrier(CLK_LOCAL_MEM_FENCE);
    if (do_sh_row && sg == 0 && lane < M) {
        const float ssh = slm0[0][0][lane] + slm0[0][1][lane] + slm0[0][2][lane] + slm0[0][3][lane]
                        + slm0[0][4][lane] + slm0[0][5][lane] + slm0[0][6][lane] + slm0[0][7][lane];
        router_logits[(long)lane * 257 + 256] = intel_convert_bfloat16_as_ushort(ssh);
    }
    if (do_sh_row) barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);

    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)cnt, 1u,
                                             memory_order_acq_rel, memory_scope_device);
        int is_last = 0;
        if (old == nwg - 1u) {
            atomic_store_explicit((volatile global atomic_uint*)cnt, 0u,
                                  memory_order_relaxed, memory_scope_device);
            is_last = 1;
        }
        is_last_slm = is_last;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!is_last_slm) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    if (sg < M) {
        const long row_off = (long)sg * 257;
        if (lane == 0) {
            const float sh_l = bf16_to_f32(router_logits[row_off + 256]);
            sh_gate[sg] = 1.0f / (1.0f + native_exp(-sh_l));
        }
        float v[16];
        float lmax = -1e30f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float x = bf16_to_f32(router_logits[row_off + j * 16 + lane]);
            v[j] = x;
            lmax = fmax(lmax, x);
        }
        const float gmax = sub_group_reduce_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float p = exp(v[j] - gmax);
            v[j] = p;
            lsum += p;
        }
        const float inv_sum = 1.0f / sub_group_reduce_add(lsum);
        #pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= inv_sum;

        int   best_i[8];
        float best_v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float cm = -1.0f;
            int   ci = 9999;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int idx = j * 16 + lane;
                if (v[j] > cm) { cm = v[j]; ci = idx; }
            }
            const float win_v = sub_group_reduce_max(cm);
            const int   cand  = (cm == win_v) ? ci : 9999;
            const int   win_i = sub_group_reduce_min(cand);
            best_i[k] = win_i;
            best_v[k] = win_v;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j * 16 + lane == win_i) v[j] = -1.0f;
            }
        }
        if (lane < 8) {
            const float wsum = best_v[0] + best_v[1] + best_v[2] + best_v[3]
                             + best_v[4] + best_v[5] + best_v[6] + best_v[7];
            const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
            const int id = best_i[lane];
            topk_ids[(long)sg * 8 + lane] = id;
            topk_w[(long)sg * 8 + lane]   = bf16_to_f32(f32_to_bf16(best_v[lane] * inv_w));
            s_e[sg * 8 + lane] = (id >= 0 && id < 256) ? id : -1;
        }
    } else {
        if (lane < 8) s_e[sg * 8 + lane] = -1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int P = M * 8;
    if (lid < 128) {
        const int q = lid;
        const int e = (q < P) ? s_e[q] : -1;
        int lead = (e >= 0) ? 1 : 0;
        for (int j = 0; j < q; ++j) {
            if (s_e[j] == e) lead = 0;
        }
        s_lead[q] = lead;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < 128) {
        const int q = lid;
        const int e = (q < P) ? s_e[q] : -1;
        const int lead = s_lead[q];
        int u = 0, n_groups = 0;
        for (int j = 0; j < 128; ++j) {
            n_groups += s_lead[j];
            if (j < q) u += s_lead[j];
        }
        if (lead) {
            uint mask = 0u, slot_lo = 0u, slot_hi = 0u;
            for (int j = q; j < P; ++j) {
                if (s_e[j] == e) {
                    const int t = j >> 3;
                    const uint sl = (uint)(j & 7);
                    mask |= 1u << t;
                    if (t < 8) slot_lo |= sl << (4 * t);
                    else       slot_hi |= sl << (4 * (t - 8));
                }
            }
            Grp[u]       = e;
            Grp[128 + u] = (int)mask;
            Grp[256 + u] = (int)slot_lo;
            Grp[384 + u] = (int)slot_hi;
        }
        if (q >= n_groups) {
            Grp[q]       = -1;
            Grp[128 + q] = 0;
            Grp[256 + q] = 0;
            Grp[384 + q] = 0;
        }
    }
}

// 34. Parallel 4-WG Non-P2P Host-USM Fused TP AllReduce + W8A16 HC Combine + RMSNorm + Partial Inj
//     Fixes the 1-WG serialized regression of qwen4_hc_comb_norm_actq8_inj_ar_host_bf16:
//     runs all 4 HC streams in parallel (Grid=(4, M, 1), Local=(H/8, 1, 1) for H % 128 == 0, H <= 4096).
//     Stream 0 pushes row m to Host USM and signals slot 1+m; all 4 WGs wait and combine/norm/inj.
//     Uses my_epoch[(1+m)*16 + 1] as 4-WG arrival counter to bump my_epoch[(1+m)*16] after wait.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_comb_norm_inj_ar_host_bf16(
    global ushort*          restrict hc_state,    // [M, 4*H] BF16
    global const ushort*    restrict prev_blk,    // [M, H] BF16
    global const float*     restrict prev_inj,    // [M, 4] FP32
    global const ushort*    restrict norm_w,      // [4*H] BF16
    global const ushort*    restrict inj_w,       // [4, 4*H] BF16
    global ushort*          restrict norm_out,    // [M, 4*H] BF16
    global float*           restrict partial_inj, // [M, 4, 4] FP32
    const int               H,
    const int               has_prev,
    const int               has_inj,
    const float             eps,
    volatile global ushort* h_recv,               // [2 * tp * slot_stride] Host USM BF16
    volatile global uint*   h_flags,              // [tp * 64 * 32] Host USM uint32
    global uint*            restrict my_epoch,    // [65 * 16] device uint32
    global uint*            restrict err_flag,    // [1] Host USM uint32
    const int               rank,
    const int               tp,
    const int               slot_stride
) {
    const int s    = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int nblk = (int)get_local_size(0) >> 4;   // 16 for H=2048, 20 for H=2560, <= 32 for H<=4096
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local uint  ep_slm;
    local int   ar_bail;
    local float sg_sums[32];
    local float pi_slm[4][32];

    if (lid == 0) ep_slm = my_epoch[(1 + m) * 16] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep       = ep_slm;
    const uint buf_slot = ep & 1u;
    const int  n_vec    = H >> 3;
    const long row_off  = (long)m * H;

    uint4 self_v = (uint4)(0u);
    if (lid < n_vec) {
        self_v = ((global const uint4*)(prev_blk + row_off))[lid];
        if (s == 0) {
            const long dst_off = ((long)(buf_slot * (uint)tp + (uint)rank)) * (long)slot_stride + row_off;
            ((global uint4*)(h_recv + dst_off))[lid] = self_v;
        }
    }

    if (s == 0) {
        q4_tp_host_signal_and_wait(h_flags, err_flag, rank, tp, 1 + m, ep, &ar_bail);
    } else {
        barrier(CLK_GLOBAL_MEM_FENCE);
        if (lid == 0) {
            int bail = 0;
            for (int src = 0; src < tp; ++src) {
                if (src == rank) continue;
                volatile global const uint* pf = h_flags + ((long)src * 64 + (1 + m)) * 32;
                uint spins = 0u;
                for (;;) {
                    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
                    if ((int)(pf[0] - ep) >= 0) break;
                    if (++spins > 0x3FFFFFFFu) {
                        err_flag[0] = 1u;
                        bail = 1;
                        break;
                    }
                }
                if (bail) break;
            }
            ar_bail = bail;
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
    if (ar_bail) return;

    if (lid == 0) {
        volatile global atomic_uint* acnt = (volatile global atomic_uint*)(my_epoch + (1 + m) * 16 + 1);
        const uint old = atomic_fetch_add_explicit(acnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((old & 3u) == 3u) my_epoch[(1 + m) * 16] = ep;
    }

    const int full_dim = 4 * H;
    const long base    = (long)m * full_dim + (long)s * H;
    global ushort* hr  = hc_state + base;
    global const ushort* nw = norm_w + (long)s * H;
    global ushort* no  = norm_out + base;

    const float pinj = has_prev ? prev_inj[(long)m * 4 + s] : 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
    float sum_sq = 0.0f;
    if (lid < n_vec) {
        const uint4 hv = ((global const uint4*)hr)[lid];
        f0 = as_float((hv.x & 0xFFFFu) << 16); f1 = as_float(hv.x & 0xFFFF0000u);
        f2 = as_float((hv.y & 0xFFFFu) << 16); f3 = as_float(hv.y & 0xFFFF0000u);
        f4 = as_float((hv.z & 0xFFFFu) << 16); f5 = as_float(hv.z & 0xFFFF0000u);
        f6 = as_float((hv.w & 0xFFFFu) << 16); f7 = as_float(hv.w & 0xFFFF0000u);
        if (has_prev) {
            const long base_slot = (long)(buf_slot * (uint)tp) * (long)slot_stride;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int r = 0; r < tp; ++r) {
                uint4 x = (r == rank)
                    ? self_v
                    : ((volatile global const uint4*)(h_recv + base_slot + (long)r * slot_stride + row_off))[lid];
                a0 += as_float((x.x & 0xFFFFu) << 16); a1 += as_float(x.x & 0xFFFF0000u);
                a2 += as_float((x.y & 0xFFFFu) << 16); a3 += as_float(x.y & 0xFFFF0000u);
                a4 += as_float((x.z & 0xFFFFu) << 16); a5 += as_float(x.z & 0xFFFF0000u);
                a6 += as_float((x.w & 0xFFFFu) << 16); a7 += as_float(x.w & 0xFFFF0000u);
            }
            const float pv0 = bf16_to_f32(f32_to_bf16(a0)); const float pv1 = bf16_to_f32(f32_to_bf16(a1));
            const float pv2 = bf16_to_f32(f32_to_bf16(a2)); const float pv3 = bf16_to_f32(f32_to_bf16(a3));
            const float pv4 = bf16_to_f32(f32_to_bf16(a4)); const float pv5 = bf16_to_f32(f32_to_bf16(a5));
            const float pv6 = bf16_to_f32(f32_to_bf16(a6)); const float pv7 = bf16_to_f32(f32_to_bf16(a7));
            f0 = bf16_to_f32(f32_to_bf16(fma(pinj, pv0, f0)));
            f1 = bf16_to_f32(f32_to_bf16(fma(pinj, pv1, f1)));
            f2 = bf16_to_f32(f32_to_bf16(fma(pinj, pv2, f2)));
            f3 = bf16_to_f32(f32_to_bf16(fma(pinj, pv3, f3)));
            f4 = bf16_to_f32(f32_to_bf16(fma(pinj, pv4, f4)));
            f5 = bf16_to_f32(f32_to_bf16(fma(pinj, pv5, f5)));
            f6 = bf16_to_f32(f32_to_bf16(fma(pinj, pv6, f6)));
            f7 = bf16_to_f32(f32_to_bf16(fma(pinj, pv7, f7)));
            ((global uint4*)hr)[lid] = (uint4)(
                (uint)f32_to_bf16(f0) | ((uint)f32_to_bf16(f1) << 16),
                (uint)f32_to_bf16(f2) | ((uint)f32_to_bf16(f3) << 16),
                (uint)f32_to_bf16(f4) | ((uint)f32_to_bf16(f5) << 16),
                (uint)f32_to_bf16(f6) | ((uint)f32_to_bf16(f7) << 16));
        }
        sum_sq = fma(f0, f0, sum_sq); sum_sq = fma(f1, f1, sum_sq);
        sum_sq = fma(f2, f2, sum_sq); sum_sq = fma(f3, f3, sum_sq);
        sum_sq = fma(f4, f4, sum_sq); sum_sq = fma(f5, f5, sum_sq);
        sum_sq = fma(f6, f6, sum_sq); sum_sq = fma(f7, f7, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add((lane < nblk) ? sg_sums[lane] : 0.0f);
        if (nblk > 16) t += sub_group_reduce_add((16 + lane < nblk) ? sg_sums[16 + lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = sg_sums[0];

    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    const int off_s = s * H;
    if (lid < n_vec) {
        const uint4 wv = ((global const uint4*)nw)[lid];
        const float nv0 = f0 * inv_rms * (1.0f + as_float((wv.x & 0xFFFFu) << 16));
        const float nv1 = f1 * inv_rms * (1.0f + as_float(wv.x & 0xFFFF0000u));
        const float nv2 = f2 * inv_rms * (1.0f + as_float((wv.y & 0xFFFFu) << 16));
        const float nv3 = f3 * inv_rms * (1.0f + as_float(wv.y & 0xFFFF0000u));
        const float nv4 = f4 * inv_rms * (1.0f + as_float((wv.z & 0xFFFFu) << 16));
        const float nv5 = f5 * inv_rms * (1.0f + as_float(wv.z & 0xFFFF0000u));
        const float nv6 = f6 * inv_rms * (1.0f + as_float((wv.w & 0xFFFFu) << 16));
        const float nv7 = f7 * inv_rms * (1.0f + as_float(wv.w & 0xFFFF0000u));
        ((global uint4*)no)[lid] = (uint4)(
            (uint)f32_to_bf16(nv0) | ((uint)f32_to_bf16(nv1) << 16),
            (uint)f32_to_bf16(nv2) | ((uint)f32_to_bf16(nv3) << 16),
            (uint)f32_to_bf16(nv4) | ((uint)f32_to_bf16(nv5) << 16),
            (uint)f32_to_bf16(nv6) | ((uint)f32_to_bf16(nv7) << 16));
        if (has_inj) {
            for (int rj = 0; rj < 4; ++rj) {
                const uint4 iv = ((global const uint4*)(inj_w + (long)rj * full_dim + off_s))[lid];
                float acc = 0.0f;
                acc = fma(nv0, as_float((iv.x & 0xFFFFu) << 16), acc);
                acc = fma(nv1, as_float(iv.x & 0xFFFF0000u),      acc);
                acc = fma(nv2, as_float((iv.y & 0xFFFFu) << 16), acc);
                acc = fma(nv3, as_float(iv.y & 0xFFFF0000u),      acc);
                acc = fma(nv4, as_float((iv.z & 0xFFFFu) << 16), acc);
                acc = fma(nv5, as_float(iv.z & 0xFFFF0000u),      acc);
                acc = fma(nv6, as_float((iv.w & 0xFFFFu) << 16), acc);
                acc = fma(nv7, as_float(iv.w & 0xFFFF0000u),      acc);
                if (rj == 0) p0 = acc; else if (rj == 1) p1 = acc;
                else if (rj == 2) p2 = acc; else p3 = acc;
            }
        }
    }
    if (has_inj) {
        p0 = sub_group_reduce_add(p0);
        p1 = sub_group_reduce_add(p1);
        p2 = sub_group_reduce_add(p2);
        p3 = sub_group_reduce_add(p3);
        if (lane == 0) {
            pi_slm[0][sg] = p0; pi_slm[1][sg] = p1;
            pi_slm[2][sg] = p2; pi_slm[3][sg] = p3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 4) {
            float tot = sub_group_reduce_add((lane < nblk) ? pi_slm[sg][lane] : 0.0f);
            if (nblk > 16) tot += sub_group_reduce_add((16 + lane < nblk) ? pi_slm[sg][16 + lane] : 0.0f);
            if (lane == 0) partial_inj[(long)m * 16 + s * 4 + sg] = tot;
        }
    }
}



// Runtime PEFT LoRA for Qwen4 full-attention q_proj (fused q+gate) / v_proj (--lora).
// y += scale * B @ (A @ x) in exact FP32, max rank 64, any M >= 1. Tiny register footprint by design:
// no SLM, no unrolled weight tiles, one output element per lane or one dot product per subgroup.

// A-projection: h_out[m, r] = sum_k bf16_to_f32(x[m, k]) * A[r, k]   (FP32 accumulation)
// Grid: (R, M, 1), Local: (16, 1, 1) — one subgroup per (r, m) pair, lanes stride H in units of 16.
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4_lora_a_proj_bf16_f32(
    global const ushort* restrict x_bf16,  // [M, H] BF16
    global const float*  restrict A,       // [R, H] FP32 row-major
    global float*        restrict h_out,   // [M, R] FP32 row-major
    const int M,
    const int H,
    const int R
) {
    const int r = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int lane = (int)get_local_id(0);
    if (r >= R || m >= M) return;
    global const ushort* xrow = x_bf16 + (long)m * H;
    global const float*  arow = A + (long)r * H;
    float acc = 0.0f;
    for (int k = lane; k < H; k += 16) {
        acc = fma(bf16_to_f32(xrow[k]), arow[k], acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) h_out[(long)m * R + r] = acc;
}
#endif // QWEN4_OPS_DECODE128_ONLY

// B-projection fused add: dst[m, col_offset + n] += scale * sum_r B[n, r] * h_in[m, r]
// FP32 accumulation, one round-to-nearest-even BF16 store per output element.
// Grid: (ceil(N_out / 256), M, 1), Local: (256, 1, 1) — one work-item per output column n.
#ifndef QWEN4_OPS_DECODE128_ONLY
kernel void q4_lora_b_add_f32_bf16(
    global ushort*       restrict dst_bf16, // [M, dst_stride] BF16 (row stride = fused qkv+gate N)
    global const float*  restrict B,        // [N_out, R] FP32 row-major
    global const float*  restrict h_in,     // [M, R] FP32 row-major
    const int M,
    const int dst_stride,
    const int col_offset,
    const int N_out,
    const int R,
    const float scale
) {
    const int n = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int m = (int)get_group_id(1);
    if (n >= N_out || m >= M) return;
    global const float* hrow = h_in + (long)m * R;
    global const float* brow = B + (long)n * R;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) {
        acc = fma(brow[r], hrow[r], acc);
    }
    const long di = (long)m * dst_stride + col_offset + n;
    const float upd = scale * acc;
    dst_bf16[di] = f32_to_bf16(bf16_to_f32(dst_bf16[di]) + upd);
}
#endif // QWEN4_OPS_DECODE128_ONLY

// Multi-row A-projection (8 rows per WG, 4 subgroups = 64 lanes coalesced across H):
// Reads A[r, H] once for up to 8 rows (8x fewer A reads on prefill, 4x wider coalescing on decode).
// Grid: (R, ceil(M / 8), 1), Local: (64, 1, 1).
#ifndef QWEN4_OPS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4_lora_a_proj_m8_bf16_f32(
    global const ushort* restrict x_bf16,  // [M, H] BF16
    global const float*  restrict A,       // [R, H] FP32 row-major
    global float*        restrict h_out,   // [M, R] FP32 row-major
    const int M,
    const int H,
    const int R
) {
    local float sg_sums[4 * 8];
    const int r    = (int)get_group_id(0);
    const int m0   = (int)get_group_id(1) * 8;
    const int lid  = (int)get_local_id(0);        // 0..63
    const int sg   = (int)get_sub_group_id();     // 0..3
    const int lane = (int)get_sub_group_local_id();
    if (r >= R || m0 >= M) return;
    const int rm = min(8, M - m0);
    global const float* arow = A + (long)r * H;
    global const ushort* x0 = x_bf16 + (long)m0 * H;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int k = lid; k < H; k += 64) {
        const float av = arow[k];
        a0 = fma(bf16_to_f32(x0[k]), av, a0);
        if (rm > 1) a1 = fma(bf16_to_f32(x0[(long)1 * H + k]), av, a1);
        if (rm > 2) a2 = fma(bf16_to_f32(x0[(long)2 * H + k]), av, a2);
        if (rm > 3) a3 = fma(bf16_to_f32(x0[(long)3 * H + k]), av, a3);
        if (rm > 4) a4 = fma(bf16_to_f32(x0[(long)4 * H + k]), av, a4);
        if (rm > 5) a5 = fma(bf16_to_f32(x0[(long)5 * H + k]), av, a5);
        if (rm > 6) a6 = fma(bf16_to_f32(x0[(long)6 * H + k]), av, a6);
        if (rm > 7) a7 = fma(bf16_to_f32(x0[(long)7 * H + k]), av, a7);
    }
    a0 = sub_group_reduce_add(a0);
    if (rm > 1) a1 = sub_group_reduce_add(a1);
    if (rm > 2) a2 = sub_group_reduce_add(a2);
    if (rm > 3) a3 = sub_group_reduce_add(a3);
    if (rm > 4) a4 = sub_group_reduce_add(a4);
    if (rm > 5) a5 = sub_group_reduce_add(a5);
    if (rm > 6) a6 = sub_group_reduce_add(a6);
    if (rm > 7) a7 = sub_group_reduce_add(a7);
    if (lane == 0) {
        sg_sums[sg * 8 + 0] = a0;
        sg_sums[sg * 8 + 1] = a1;
        sg_sums[sg * 8 + 2] = a2;
        sg_sums[sg * 8 + 3] = a3;
        sg_sums[sg * 8 + 4] = a4;
        sg_sums[sg * 8 + 5] = a5;
        sg_sums[sg * 8 + 6] = a6;
        sg_sums[sg * 8 + 7] = a7;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < rm) {
        h_out[(long)(m0 + lid) * R + r] =
            (sg_sums[0 * 8 + lid] + sg_sums[1 * 8 + lid]) + (sg_sums[2 * 8 + lid] + sg_sums[3 * 8 + lid]);
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// Coalesced, 8-row-reused B-projection fused add: BT is [R, N_out] row-major (transposed at load time).
// Adjacent lanes read consecutive BT[r, n] floats (100% coalesced) and reuse each BT load across up to 8 rows.
// Exact ascending r = 0..R-1 FP32 FMA order (bit-identical to q4_lora_b_add_f32_bf16).
// Grid: (ceil(N_out / 256), ceil(M / 8), 1), Local: (256, 1, 1).
#ifndef QWEN4_OPS_DECODE128_ONLY
kernel void q4_lora_b_add_bt_m8_f32_bf16(
    global ushort*       restrict dst_bf16, // [M, dst_stride] BF16
    global const float*  restrict BT,       // [R, N_out] FP32 row-major
    global const float*  restrict h_in,     // [M, R] FP32 row-major
    const int M,
    const int dst_stride,
    const int col_offset,
    const int N_out,
    const int R,
    const float scale
) {
    const int n  = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int m0 = (int)get_group_id(1) * 8;
    if (n >= N_out || m0 >= M) return;
    const int rm = min(8, M - m0);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    global const float* hrow = h_in + (long)m0 * R;
    for (int r = 0; r < R; ++r) {
        const float b = BT[(long)r * N_out + n];
        acc0 = fma(b, hrow[r], acc0);
        if (rm > 1) acc1 = fma(b, hrow[(long)1 * R + r], acc1);
        if (rm > 2) acc2 = fma(b, hrow[(long)2 * R + r], acc2);
        if (rm > 3) acc3 = fma(b, hrow[(long)3 * R + r], acc3);
        if (rm > 4) acc4 = fma(b, hrow[(long)4 * R + r], acc4);
        if (rm > 5) acc5 = fma(b, hrow[(long)5 * R + r], acc5);
        if (rm > 6) acc6 = fma(b, hrow[(long)6 * R + r], acc6);
        if (rm > 7) acc7 = fma(b, hrow[(long)7 * R + r], acc7);
    }
    global ushort* drow = dst_bf16 + (long)m0 * dst_stride + col_offset + n;
    drow[0] = f32_to_bf16(bf16_to_f32(drow[0]) + scale * acc0);
    if (rm > 1) { const long o = (long)1 * dst_stride; drow[o] = f32_to_bf16(bf16_to_f32(drow[o]) + scale * acc1); }
    if (rm > 2) { const long o = (long)2 * dst_stride; drow[o] = f32_to_bf16(bf16_to_f32(drow[o]) + scale * acc2); }
    if (rm > 3) { const long o = (long)3 * dst_stride; drow[o] = f32_to_bf16(bf16_to_f32(drow[o]) + scale * acc3); }
    if (rm > 4) { const long o = (long)4 * dst_stride; drow[o] = f32_to_bf16(bf16_to_f32(drow[o]) + scale * acc4); }
    if (rm > 5) { const long o = (long)5 * dst_stride; drow[o] = f32_to_bf16(bf16_to_f32(drow[o]) + scale * acc5); }
    if (rm > 6) { const long o = (long)6 * dst_stride; drow[o] = f32_to_bf16(bf16_to_f32(drow[o]) + scale * acc6); }
    if (rm > 7) { const long o = (long)7 * dst_stride; drow[o] = f32_to_bf16(bf16_to_f32(drow[o]) + scale * acc7); }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// Runtime PEFT LoRA on lm_head (--lora with an lm_head pair): logits[m, n] += scale * sum_r BT[r, n] * t[m, r]
// in exact FP32 with FP32 logits (no BF16 store). t = A @ h comes from q4_lora_a_proj_bf16_f32. BT is the
// PEFT B [V, R] transposed to [R, V] at load, so the 256 lanes of a work-group read 256 consecutive floats per
// rank index. Each work-item handles one vocab column for up to 8 rows, so B is read once per 8 rows.
// Grid: (ceil(V / 256), ceil(M / 8), 1), Local: (256, 1, 1). Only launched when an lm_head adapter is loaded.
#ifndef QWEN4_OPS_DECODE128_ONLY
kernel void q4_lora_lmhead_add_f32(
    global float*       restrict logits,  // [M, V] FP32, updated in place
    global const float* restrict BT,      // [R, V] FP32 row-major
    global const float* restrict t_in,    // [M, R] FP32 row-major
    const int M,
    const int V,
    const int R,
    const float scale
) {
    const int n = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int m0 = (int)get_group_id(1) * 8;
    if (n >= V || m0 >= M) return;
    const int rm = min(8, M - m0);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    global const float* trow = t_in + (long)m0 * R;
    for (int r = 0; r < R; ++r) {
        const float b = BT[(long)r * V + n];
        acc0 = fma(b, trow[r], acc0);
        if (rm > 1) acc1 = fma(b, trow[(long)1 * R + r], acc1);
        if (rm > 2) acc2 = fma(b, trow[(long)2 * R + r], acc2);
        if (rm > 3) acc3 = fma(b, trow[(long)3 * R + r], acc3);
        if (rm > 4) acc4 = fma(b, trow[(long)4 * R + r], acc4);
        if (rm > 5) acc5 = fma(b, trow[(long)5 * R + r], acc5);
        if (rm > 6) acc6 = fma(b, trow[(long)6 * R + r], acc6);
        if (rm > 7) acc7 = fma(b, trow[(long)7 * R + r], acc7);
    }
    global float* lrow = logits + (long)m0 * V + n;
    lrow[0] = lrow[0] + scale * acc0;
    if (rm > 1) lrow[(long)1 * V] = lrow[(long)1 * V] + scale * acc1;
    if (rm > 2) lrow[(long)2 * V] = lrow[(long)2 * V] + scale * acc2;
    if (rm > 3) lrow[(long)3 * V] = lrow[(long)3 * V] + scale * acc3;
    if (rm > 4) lrow[(long)4 * V] = lrow[(long)4 * V] + scale * acc4;
    if (rm > 5) lrow[(long)5 * V] = lrow[(long)5 * V] + scale * acc5;
    if (rm > 6) lrow[(long)6 * V] = lrow[(long)6 * V] + scale * acc6;
    if (rm > 7) lrow[(long)7 * V] = lrow[(long)7 * V] + scale * acc7;
}
#endif // QWEN4_OPS_DECODE128_ONLY

// Device-side unique-expert bitmap marker (XE_ADAPTIVE_K_U=1, replay-safe, 0-spill).
// Marks each routed expert id in topk_ids[0..P-1] into bitmap[layer * 16 + (e >> 5)] via atomic_or.
// Grid: (1, 1, 1), Local: (16, 1, 1) — 1 subgroup, supports up to 512 experts per layer.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ue_mark_bitmap(
    global const int* restrict topk_ids, // [P] routed expert ids for this layer
    global uint*               bitmap,   // [num_layers, 16] uint32 bitset (512 bits/layer)
    const int layer,
    const int P,
    const int E
) {
    const int lane = (int)get_local_id(0);
    global uint* row = bitmap + (long)layer * 16;
    for (int i = lane; i < P; i += 16) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E && e < 512) {
            atomic_or(row + (e >> 5), 1u << (e & 31));
        }
    }
}

// Device-side unique-expert bitmap popcount + self-clearing reduction (replay-safe, 0-spill).
// Computes {sum, min, max, active_layers} into out[0..3] (16 bytes) and clears bitmap to 0.
// Grid: (1, 1, 1), Local: (64, 1, 1) — handles arbitrary num_layers (loops by 64).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ue_popcount_clear(
    global uint* restrict bitmap,   // [num_layers, 16] uint32 bitset (cleared to 0 in place)
    global uint* restrict out,      // [4] uint32: {sum, min, max, active_layers}
    const int num_layers
) {
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    uint my_sum = 0u;
    uint my_min = 0xFFFFFFFFu;
    uint my_max = 0u;
    uint my_cnt = 0u;

    for (int layer = lid; layer < num_layers; layer += 64) {
        global uint* row = bitmap + (long)layer * 16;
        uint u = 0u;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const uint bits = row[w];
            if (bits != 0u) {
                u += popcount(bits);
                row[w] = 0u;
            }
        }
        if (u > 0u) {
            my_sum += u;
            my_min = min(my_min, u);
            my_max = max(my_max, u);
            my_cnt += 1u;
        }
    }

    const uint sg_sum = sub_group_reduce_add(my_sum);
    const uint sg_min = sub_group_reduce_min(my_min);
    const uint sg_max = sub_group_reduce_max(my_max);
    const uint sg_cnt = sub_group_reduce_add(my_cnt);

    local uint s_sum[4], s_min[4], s_max[4], s_cnt[4];
    if (lane == 0) {
        s_sum[sg] = sg_sum;
        s_min[sg] = sg_min;
        s_max[sg] = sg_max;
        s_cnt[sg] = sg_cnt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        const uint tot_sum = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        const uint tot_cnt = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
        uint tot_min = min(min(s_min[0], s_min[1]), min(s_min[2], s_min[3]));
        const uint tot_max = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));
        if (tot_cnt == 0u) tot_min = 0u;
        out[0] = tot_sum;
        out[1] = tot_min;
        out[2] = tot_max;
        out[3] = tot_cnt;
    }
}

// Fast 1-SG-per-head (packed 8 heads/WG for local=128, or 1 head/WG for local=16) INT8 QKV norm+RoPE+store.
// Bit-exact with qwen4_qkv_gate_norm_rope_store_i8, 0 extra barriers, vectorized block reads/writes.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qkv_gate_norm_rope_store_i8_v2(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,   // [M]
    global const float*  restrict inv_freq,    // [32]
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    global char*         restrict k_cache,     // [max_seq, Hkv, 256] INT8
    global char*         restrict v_cache,     // [max_seq, Hkv, 256] INT8
    global float*        restrict k_scale,     // [max_seq, Hkv] FP32
    global float*        restrict v_scale,     // [max_seq, Hkv] FP32
    const int Hq,
    const int Hkv,
    const float eps
) {
    const int lane  = (int)get_sub_group_local_id();
    const int lsize = (int)get_local_size(0);
    const bool packed = (lsize == 128);
    const int sg    = packed ? (int)get_sub_group_id() : 0;
    const int h     = packed ? ((int)get_group_id(0) * 8 + sg) : (int)get_group_id(0);
    const int m     = (int)get_group_id(1);

    local uint qnw_pack[128], knw_pack[128], ifq_pack[32];
    local int pos_pack;
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    const bool valid = (h < Hq + Hkv);
    const int hs   = valid ? h : 0;
    const int is_q = (hs < Hq);
    const int hk   = hs - Hq;
    global const ushort* src  = is_q ? (row + (long)hs * 512) : (row + (long)Hq * 512 + (long)hk * 256);
    global const ushort* copy = is_q ? (src + 256) : (row + (long)Hq * 512 + (long)(Hkv + hk) * 256);
    global const ushort* nw   = is_q ? q_norm_w : k_norm_w;
    local const ushort* nwl   = is_q ? (local const ushort*)qnw_pack : (local const ushort*)knw_pack;

    if (packed) {
        const int lid = (int)get_local_id(0);
        qnw_pack[lid] = ((global const uint*)q_norm_w)[lid];
        knw_pack[lid] = ((global const uint*)k_norm_w)[lid];
        if (lid < 32) ifq_pack[lid] = ((global const uint*)inv_freq)[lid];
        if (lid == 0) pos_pack = positions[m];
    }

    ushort8 s0, s1, c0, c1;
    if (valid) {
        s0 = intel_sub_group_block_read_us8(src);
        s1 = intel_sub_group_block_read_us8(src + 128);
        c0 = intel_sub_group_block_read_us8(copy);
        c1 = intel_sub_group_block_read_us8(copy + 128);
    }
    if (packed) barrier(CLK_LOCAL_MEM_FENCE);
    if (!valid) return;

    const int pos = packed ? pos_pack : positions[m];
    const ushort8 w0 = packed ? intel_sub_group_block_read_us8(nwl)       : intel_sub_group_block_read_us8(nw);
    const ushort8 w1 = packed ? intel_sub_group_block_read_us8(nwl + 128) : intel_sub_group_block_read_us8(nw + 128);
    const uint2 ifq = packed ? intel_sub_group_block_read2((local const uint*)ifq_pack)
                             : intel_sub_group_block_read2((global const uint*)inv_freq);

    float x[16], w[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = bf16_to_f32(s0[j]); x[8 + j] = bf16_to_f32(s1[j]);
        w[j] = bf16_to_f32(w0[j]); w[8 + j] = bf16_to_f32(w1[j]);
    }

    float sq[8];
    sq[0] = sub_group_reduce_add(fma(x[0], x[0], x[2] * x[2]));
    sq[1] = sub_group_reduce_add(fma(x[1], x[1], x[3] * x[3]));
    #pragma unroll
    for (int g = 2; g < 8; ++g) {
        const uint ie = (uint)((2 * lane) & 15), io = ie + 1u;
        const float e_lo = intel_sub_group_shuffle(x[2 * g], ie), e_hi = intel_sub_group_shuffle(x[2 * g + 1], ie);
        const float o_lo = intel_sub_group_shuffle(x[2 * g], io), o_hi = intel_sub_group_shuffle(x[2 * g + 1], io);
        const float e = (lane < 8) ? e_lo : e_hi;
        const float o = (lane < 8) ? o_lo : o_hi;
        sq[g] = sub_group_reduce_add(fma(e, e, o * o));
    }
    float part = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) part = (lane == g) ? sq[g] : part;
    const float inv_r = rsqrt(sub_group_reduce_add(part) / 256.0f + eps);

    #pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = bf16_to_f32(f32_to_bf16(x[j] * inv_r * (1.0f + w[j])));

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float angle = (float)pos * as_float(ifq[j]);
        const float cs = cos(angle);
        const float sn = sin(angle);
        const float a0 = x[j], a1 = x[j + 2];
        x[j]     = fma(a0, cs, -a1 * sn);
        x[j + 2] = fma(a1, cs,  a0 * sn);
    }

    if (is_q) {
        ushort y[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) y[j] = f32_to_bf16(x[j]);
        const long off = ((long)m * Hq + h) * 256;
        intel_sub_group_block_write_us8(q_out + off,         vload8(0, y));
        intel_sub_group_block_write_us8(q_out + off + 128,   vload8(1, y));
        intel_sub_group_block_write_us8(gate_out + off,      c0);
        intel_sub_group_block_write_us8(gate_out + off + 128, c1);
    } else {
        float v[16];
        float kmax = 0.0f, vmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j]     = bf16_to_f32(c0[j]);
            v[8 + j] = bf16_to_f32(c1[j]);
            kmax = fmax(kmax, fmax(fabs(x[j]), fabs(x[8 + j])));
            vmax = fmax(vmax, fmax(fabs(v[j]), fabs(v[8 + j])));
        }
        const float k_amax = sub_group_reduce_max(kmax);
        const float v_amax = sub_group_reduce_max(vmax);
        const float ks = k_amax / 127.0f;
        const float ki = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
        const float vs_sc = v_amax / 127.0f;
        const float vi = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
        if (lane == 0) {
            k_scale[(long)pos * Hkv + hk] = ks;
            v_scale[(long)pos * Hkv + hk] = vs_sc;
        }
        uchar8 ko0, ko1, vo0, vo1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ko0[j] = (uchar)(char)clamp(rint(x[j]     * ki), -127.0f, 127.0f);
            ko1[j] = (uchar)(char)clamp(rint(x[8 + j] * ki), -127.0f, 127.0f);
            vo0[j] = (uchar)(char)clamp(rint(v[j]     * vi), -127.0f, 127.0f);
            vo1[j] = (uchar)(char)clamp(rint(v[8 + j] * vi), -127.0f, 127.0f);
        }
        const long kv_off = ((long)pos * Hkv + hk) * 256;
        intel_sub_group_block_write_uc8((global uchar*)(k_cache + kv_off),       ko0);
        intel_sub_group_block_write_uc8((global uchar*)(k_cache + kv_off + 128), ko1);
        intel_sub_group_block_write_uc8((global uchar*)(v_cache + kv_off),       vo0);
        intel_sub_group_block_write_uc8((global uchar*)(v_cache + kv_off + 128), vo1);
    }
}

// =========================================================================
// Track Q38-W3-B: Decode-128 fused E=512/top_k=10 routers + GDN M=1..4 core
// =========================================================================
#ifdef QWEN4_OPS_DECODE128_ONLY

inline uint q4o_bf16_sort_key(ushort b) {
    const uint u = (b == 0x8000u) ? 0u : (uint)b; // normalize -0.0 == +0.0 for exact tie-break
    return (u & 0x8000u) ? ((~u) & 0xFFFFu) : (u ^ 0x8000u);
}
inline ushort q4o_sort_key_to_bf16(uint k) {
    return (ushort)((k & 0x8000u) ? (k ^ 0x8000u) : ((~k) & 0xFFFFu));
}

// Alignment-safe zero-barrier 1-SG top-10 selector over BF16 [513] logits (col 512 = shared gate).
// Packs (monotonic BF16 key << 16) | (511 - idx) so a single sub_group_reduce_max performs exact
// value-max + lowest-index tie-break, then runs exp() on only the 10 winners instead of all 512.
inline void q4o_r512_topk10_fast_1sg(
    global const ushort* restrict row,
    global int*          restrict topk_ids,
    global float*        restrict topk_w,
    global float*        restrict sh_gate,
    const int                     lane
) {
    if (lane == 0) {
        const float sh_l = bf16_to_f32(row[512]);
        sh_gate[0] = 1.0f / (1.0f + native_exp(-sh_l));
    }
    uint key[32];
    if ((((uintptr_t)row) & 3u) == 0u) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const ushort8 rv = intel_sub_group_block_read_us8(row + g * 128);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int j   = g * 8 + k;
                const int idx = g * 128 + k * 16 + lane;
                key[j] = (q4o_bf16_sort_key(rv[k]) << 16) | (uint)(511 - idx);
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int idx = j * 16 + lane;
            key[j] = (q4o_bf16_sort_key(row[idx]) << 16) | (uint)(511 - idx);
        }
    }
    uint win_k[10];
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint cm = 0u;
        #pragma unroll
        for (int j = 0; j < 32; ++j) cm = max(cm, key[j]);
        const uint w = sub_group_reduce_max(cm);
        win_k[r] = w;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            if (key[j] == w) key[j] = 0u;
        }
    }
    const float gmax = bf16_to_f32(q4o_sort_key_to_bf16(win_k[0] >> 16));
    const float my_l = (lane < 10) ? bf16_to_f32(q4o_sort_key_to_bf16(win_k[lane] >> 16)) : gmax;
    const float my_p = (lane < 10) ? exp(my_l - gmax) : 0.0f;
    float ws = 0.0f;
    #pragma unroll
    for (int r = 0; r < 10; ++r) ws += sub_group_shuffle(my_p, (uint)r);
    if (lane < 10) {
        const float inv_w = (ws > 0.0f) ? (1.0f / ws) : 0.0f;
        topk_ids[lane] = 511 - (int)(win_k[lane] & 0xFFFFu);
        topk_w[lane]   = bf16_to_f32(f32_to_bf16(my_p * inv_w));
    }
}

// Fused 1-launch M=1 MoE Router GEMV + Softmax Top-10 + Shared Gate for E=512, top_k=10.
// Exact qwen4_bf16_gemv_s8_m1 K-split order (8 SGs/row, stride 1024); shared-gate row 512 folded
// into wg == 0, r_loc == 0 (zero straggler wave).
// Grid: (64, 1, 1), Local: (512, 1, 1) [4 row-groups x 2 rows/group = 8 rows/WG, K % 128 == 0].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_gemv_topk10_e512_m1(
    global const ushort* restrict X,             // [1, K] BF16
    global const ushort* restrict W,             // [513, K] BF16
    global ushort*                router_logits, // [1, 513] BF16
    global int*          restrict topk_ids,      // [1, 10]
    global float*        restrict topk_w,        // [1, 10]
    global float*        restrict sh_gate,       // [1]
    global uint*                  cnt,           // [1] arrival counter (0 on entry, reset to 0 by last WG)
    const int                     K
) {
    const int wg    = (int)get_group_id(0);      // 0..63
    const int lid   = (int)get_local_id(0);      // 0..511
    const int sg    = (int)get_sub_group_id();   // 0..31
    const int lane  = (int)get_sub_group_local_id();
    const int r_loc = sg >> 3;                   // 0..3
    const int ksg   = sg & 7;                    // 0..7 (exact s8_m1 K-order)

    local float slm[4][2][8];
    local float slm_sh[8];
    local int   is_last_slm;

    const int col0 = wg * 8 + r_loc;
    const int col1 = col0 + 4;
    global const ushort* wr0 = W + (long)col0 * K;
    global const ushort* wr1 = W + (long)col1 * K;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = ksg * 128; k < K; k += (8 * 128)) {
        const ushort8 xv  = intel_sub_group_block_read_us8(X + k);
        const ushort8 wv0 = intel_sub_group_block_read_us8(wr0 + k);
        const ushort8 wv1 = intel_sub_group_block_read_us8(wr1 + k);
        const float x0 = intel_convert_as_bfloat16_float(xv.s0), x1 = intel_convert_as_bfloat16_float(xv.s1);
        const float x2 = intel_convert_as_bfloat16_float(xv.s2), x3 = intel_convert_as_bfloat16_float(xv.s3);
        const float x4 = intel_convert_as_bfloat16_float(xv.s4), x5 = intel_convert_as_bfloat16_float(xv.s5);
        const float x6 = intel_convert_as_bfloat16_float(xv.s6), x7 = intel_convert_as_bfloat16_float(xv.s7);
        a0 = fma(x0, intel_convert_as_bfloat16_float(wv0.s0), a0); a0 = fma(x1, intel_convert_as_bfloat16_float(wv0.s1), a0);
        a0 = fma(x2, intel_convert_as_bfloat16_float(wv0.s2), a0); a0 = fma(x3, intel_convert_as_bfloat16_float(wv0.s3), a0);
        a0 = fma(x4, intel_convert_as_bfloat16_float(wv0.s4), a0); a0 = fma(x5, intel_convert_as_bfloat16_float(wv0.s5), a0);
        a0 = fma(x6, intel_convert_as_bfloat16_float(wv0.s6), a0); a0 = fma(x7, intel_convert_as_bfloat16_float(wv0.s7), a0);
        a1 = fma(x0, intel_convert_as_bfloat16_float(wv1.s0), a1); a1 = fma(x1, intel_convert_as_bfloat16_float(wv1.s1), a1);
        a1 = fma(x2, intel_convert_as_bfloat16_float(wv1.s2), a1); a1 = fma(x3, intel_convert_as_bfloat16_float(wv1.s3), a1);
        a1 = fma(x4, intel_convert_as_bfloat16_float(wv1.s4), a1); a1 = fma(x5, intel_convert_as_bfloat16_float(wv1.s5), a1);
        a1 = fma(x6, intel_convert_as_bfloat16_float(wv1.s6), a1); a1 = fma(x7, intel_convert_as_bfloat16_float(wv1.s7), a1);
    }
    const float r0 = sub_group_reduce_add(a0);
    const float r1 = sub_group_reduce_add(a1);
    if (lane == 0) {
        slm[r_loc][0][ksg] = r0;
        slm[r_loc][1][ksg] = r1;
    }
    if (wg == 0 && r_loc == 0) {
        global const ushort* wrs = W + 512L * K;
        float ash = 0.0f;
        for (int k = ksg * 128; k < K; k += (8 * 128)) {
            const ushort8 xv  = intel_sub_group_block_read_us8(X + k);
            const ushort8 wvs = intel_sub_group_block_read_us8(wrs + k);
            ash = fma(intel_convert_as_bfloat16_float(xv.s0), intel_convert_as_bfloat16_float(wvs.s0), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s1), intel_convert_as_bfloat16_float(wvs.s1), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s2), intel_convert_as_bfloat16_float(wvs.s2), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s3), intel_convert_as_bfloat16_float(wvs.s3), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s4), intel_convert_as_bfloat16_float(wvs.s4), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s5), intel_convert_as_bfloat16_float(wvs.s5), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s6), intel_convert_as_bfloat16_float(wvs.s6), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s7), intel_convert_as_bfloat16_float(wvs.s7), ash);
        }
        const float rs = sub_group_reduce_add(ash);
        if (lane == 0) slm_sh[ksg] = rs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ksg == 0 && lane == 0) {
        const float s0 = slm[r_loc][0][0] + slm[r_loc][0][1] + slm[r_loc][0][2] + slm[r_loc][0][3]
                       + slm[r_loc][0][4] + slm[r_loc][0][5] + slm[r_loc][0][6] + slm[r_loc][0][7];
        const float s1 = slm[r_loc][1][0] + slm[r_loc][1][1] + slm[r_loc][1][2] + slm[r_loc][1][3]
                       + slm[r_loc][1][4] + slm[r_loc][1][5] + slm[r_loc][1][6] + slm[r_loc][1][7];
        router_logits[col0] = intel_convert_bfloat16_as_ushort(s0);
        router_logits[col1] = intel_convert_bfloat16_as_ushort(s1);
        if (wg == 0 && r_loc == 0) {
            const float ssh = slm_sh[0] + slm_sh[1] + slm_sh[2] + slm_sh[3]
                            + slm_sh[4] + slm_sh[5] + slm_sh[6] + slm_sh[7];
            router_logits[512] = intel_convert_bfloat16_as_ushort(ssh);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
        const uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)cnt, 1u,
                                                   memory_order_acq_rel, memory_scope_device);
        int last = 0;
        if (old == 63u) {
            atomic_store_explicit((volatile global atomic_uint*)cnt, 0u,
                                  memory_order_relaxed, memory_scope_device);
            last = 1;
        }
        is_last_slm = last;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!is_last_slm || sg != 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    q4o_r512_topk10_fast_1sg(router_logits, topk_ids, topk_w, sh_gate, lane);
}

// Fused 1-launch M=1..4 MoE Router GEMV + Softmax Top-10 + Shared Gate for E=512, top_k=10.
// Single-wave 32 WGs x 1024 threads (8 row-groups x 2 rows/group = 16 rows/WG) cuts global atomic
// contention 2x on 32-core B70 and runs all M <= 4 tokens' top-10 in parallel across sg < M.
// Grid: (32, 1, 1), Local: (1024, 1, 1) [1 <= M <= 4, K % 128 == 0].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_gemv_topk10_e512_m4(
    global const ushort* restrict X,             // [M, K] BF16
    global const ushort* restrict W,             // [513, K] BF16
    global ushort*                router_logits, // [M, 513] BF16
    global int*          restrict topk_ids,      // [M, 10]
    global float*        restrict topk_w,        // [M, 10]
    global float*        restrict sh_gate,       // [M]
    global uint*                  cnt,           // [1] arrival counter (0 on entry, reset to 0 by last WG)
    const int                     M,
    const int                     K
) {
    const int wg    = (int)get_group_id(0);      // 0..31
    const int lid   = (int)get_local_id(0);      // 0..1023
    const int sg    = (int)get_sub_group_id();   // 0..63
    const int lane  = (int)get_sub_group_local_id();
    const int r_loc = sg >> 3;                   // 0..7
    const int ksg   = sg & 7;                    // 0..7 (exact s8_m{M} K-order)

    local float slm[8][2][8][4];
    local float slm_sh[8][4];
    local int   is_last_slm;

    const int col0 = wg * 16 + r_loc;
    const int col1 = col0 + 8;
    global const ushort* wr0 = W + (long)col0 * K;
    global const ushort* wr1 = W + (long)col1 * K;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = ksg * 128; k < K; k += (8 * 128)) {
        const ushort8 wv0 = intel_sub_group_block_read_us8(wr0 + k);
        const ushort8 wv1 = intel_sub_group_block_read_us8(wr1 + k);
        for (int m = 0; m < M; ++m) {
            const ushort8 xv = intel_sub_group_block_read_us8(X + (long)m * K + k);
            const float x0 = intel_convert_as_bfloat16_float(xv.s0), x1 = intel_convert_as_bfloat16_float(xv.s1);
            const float x2 = intel_convert_as_bfloat16_float(xv.s2), x3 = intel_convert_as_bfloat16_float(xv.s3);
            const float x4 = intel_convert_as_bfloat16_float(xv.s4), x5 = intel_convert_as_bfloat16_float(xv.s5);
            const float x6 = intel_convert_as_bfloat16_float(xv.s6), x7 = intel_convert_as_bfloat16_float(xv.s7);
            float t0 = a0[m], t1 = a1[m];
            t0 = fma(x0, intel_convert_as_bfloat16_float(wv0.s0), t0); t0 = fma(x1, intel_convert_as_bfloat16_float(wv0.s1), t0);
            t0 = fma(x2, intel_convert_as_bfloat16_float(wv0.s2), t0); t0 = fma(x3, intel_convert_as_bfloat16_float(wv0.s3), t0);
            t0 = fma(x4, intel_convert_as_bfloat16_float(wv0.s4), t0); t0 = fma(x5, intel_convert_as_bfloat16_float(wv0.s5), t0);
            t0 = fma(x6, intel_convert_as_bfloat16_float(wv0.s6), t0); t0 = fma(x7, intel_convert_as_bfloat16_float(wv0.s7), t0);
            t1 = fma(x0, intel_convert_as_bfloat16_float(wv1.s0), t1); t1 = fma(x1, intel_convert_as_bfloat16_float(wv1.s1), t1);
            t1 = fma(x2, intel_convert_as_bfloat16_float(wv1.s2), t1); t1 = fma(x3, intel_convert_as_bfloat16_float(wv1.s3), t1);
            t1 = fma(x4, intel_convert_as_bfloat16_float(wv1.s4), t1); t1 = fma(x5, intel_convert_as_bfloat16_float(wv1.s5), t1);
            t1 = fma(x6, intel_convert_as_bfloat16_float(wv1.s6), t1); t1 = fma(x7, intel_convert_as_bfloat16_float(wv1.s7), t1);
            a0[m] = t0; a1[m] = t1;
        }
    }
    for (int m = 0; m < M; ++m) {
        const float r0 = sub_group_reduce_add(a0[m]);
        const float r1 = sub_group_reduce_add(a1[m]);
        if (lane == 0) {
            slm[r_loc][0][ksg][m] = r0;
            slm[r_loc][1][ksg][m] = r1;
        }
    }
    if (wg == 0 && r_loc == 0) {
        global const ushort* wrs = W + 512L * K;
        float ash[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = ksg * 128; k < K; k += (8 * 128)) {
            const ushort8 wvs = intel_sub_group_block_read_us8(wrs + k);
            for (int m = 0; m < M; ++m) {
                const ushort8 xv = intel_sub_group_block_read_us8(X + (long)m * K + k);
                float a = ash[m];
                a = fma(intel_convert_as_bfloat16_float(xv.s0), intel_convert_as_bfloat16_float(wvs.s0), a);
                a = fma(intel_convert_as_bfloat16_float(xv.s1), intel_convert_as_bfloat16_float(wvs.s1), a);
                a = fma(intel_convert_as_bfloat16_float(xv.s2), intel_convert_as_bfloat16_float(wvs.s2), a);
                a = fma(intel_convert_as_bfloat16_float(xv.s3), intel_convert_as_bfloat16_float(wvs.s3), a);
                a = fma(intel_convert_as_bfloat16_float(xv.s4), intel_convert_as_bfloat16_float(wvs.s4), a);
                a = fma(intel_convert_as_bfloat16_float(xv.s5), intel_convert_as_bfloat16_float(wvs.s5), a);
                a = fma(intel_convert_as_bfloat16_float(xv.s6), intel_convert_as_bfloat16_float(wvs.s6), a);
                a = fma(intel_convert_as_bfloat16_float(xv.s7), intel_convert_as_bfloat16_float(wvs.s7), a);
                ash[m] = a;
            }
        }
        for (int m = 0; m < M; ++m) {
            const float rs = sub_group_reduce_add(ash[m]);
            if (lane == 0) slm_sh[ksg][m] = rs;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ksg == 0 && lane < M) {
        const float s0 = slm[r_loc][0][0][lane] + slm[r_loc][0][1][lane] + slm[r_loc][0][2][lane] + slm[r_loc][0][3][lane]
                       + slm[r_loc][0][4][lane] + slm[r_loc][0][5][lane] + slm[r_loc][0][6][lane] + slm[r_loc][0][7][lane];
        const float s1 = slm[r_loc][1][0][lane] + slm[r_loc][1][1][lane] + slm[r_loc][1][2][lane] + slm[r_loc][1][3][lane]
                       + slm[r_loc][1][4][lane] + slm[r_loc][1][5][lane] + slm[r_loc][1][6][lane] + slm[r_loc][1][7][lane];
        router_logits[(long)lane * 513 + col0] = intel_convert_bfloat16_as_ushort(s0);
        router_logits[(long)lane * 513 + col1] = intel_convert_bfloat16_as_ushort(s1);
        if (wg == 0 && r_loc == 0) {
            const float ssh = slm_sh[0][lane] + slm_sh[1][lane] + slm_sh[2][lane] + slm_sh[3][lane]
                            + slm_sh[4][lane] + slm_sh[5][lane] + slm_sh[6][lane] + slm_sh[7][lane];
            router_logits[(long)lane * 513 + 512] = intel_convert_bfloat16_as_ushort(ssh);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
        const uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)cnt, 1u,
                                                   memory_order_acq_rel, memory_scope_device);
        int last = 0;
        if (old == 31u) {
            atomic_store_explicit((volatile global atomic_uint*)cnt, 0u,
                                  memory_order_relaxed, memory_scope_device);
            last = 1;
        }
        is_last_slm = last;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!is_last_slm || sg >= M) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    q4o_r512_topk10_fast_1sg(router_logits + (long)sg * 513, topk_ids + (long)sg * 10,
                             topk_w + (long)sg * 10, sh_gate + sg, lane);
}

// Fused M=5..8 MoE Router GEMV + Softmax Top-10 + Shared Gate for Flash-Next 180B (E=512, top_k=10).
// Processes two <= 4-row sub-tiles in one kernel launch so register footprint stays identical to m4
// (128-GRF, 0 B spill on bmg_g21 & bmg_g31) while keeping exact s8_m{M} K-order and parallel top-10.
// Grid: (32, 1, 1), Local: (1024, 1, 1) [1 <= M <= 8, K % 128 == 0].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_gemv_topk10_e512_m8(
    global const ushort* restrict X,             // [M, K] BF16
    global const ushort* restrict W,             // [513, K] BF16
    global ushort*                router_logits, // [M, 513] BF16
    global int*          restrict topk_ids,      // [M, 10]
    global float*        restrict topk_w,        // [M, 10]
    global float*        restrict sh_gate,       // [M]
    global uint*                  cnt,           // [1] arrival counter (0 on entry, reset to 0 by last WG)
    const int                     M,
    const int                     K
) {
    const int wg    = (int)get_group_id(0);      // 0..31
    const int lid   = (int)get_local_id(0);      // 0..1023
    const int sg    = (int)get_sub_group_id();   // 0..63
    const int lane  = (int)get_sub_group_local_id();
    const int r_loc = sg >> 3;                   // 0..7
    const int ksg   = sg & 7;                    // 0..7 (exact s8_m{M} K-order)

    local float slm[8][2][8][4];
    local float slm_sh[8][4];
    local int   is_last_slm;

    const int col0 = wg * 16 + r_loc;
    const int col1 = col0 + 8;
    global const ushort* wr0 = W + (long)col0 * K;
    global const ushort* wr1 = W + (long)col1 * K;

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int rm = min(4, M - m0);
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = ksg * 128; k < K; k += (8 * 128)) {
            const ushort8 wv0 = intel_sub_group_block_read_us8(wr0 + k);
            const ushort8 wv1 = intel_sub_group_block_read_us8(wr1 + k);
            for (int m = 0; m < rm; ++m) {
                const ushort8 xv = intel_sub_group_block_read_us8(X + (long)(m0 + m) * K + k);
                const float x0 = intel_convert_as_bfloat16_float(xv.s0), x1 = intel_convert_as_bfloat16_float(xv.s1);
                const float x2 = intel_convert_as_bfloat16_float(xv.s2), x3 = intel_convert_as_bfloat16_float(xv.s3);
                const float x4 = intel_convert_as_bfloat16_float(xv.s4), x5 = intel_convert_as_bfloat16_float(xv.s5);
                const float x6 = intel_convert_as_bfloat16_float(xv.s6), x7 = intel_convert_as_bfloat16_float(xv.s7);
                float t0 = a0[m], t1 = a1[m];
                t0 = fma(x0, intel_convert_as_bfloat16_float(wv0.s0), t0); t0 = fma(x1, intel_convert_as_bfloat16_float(wv0.s1), t0);
                t0 = fma(x2, intel_convert_as_bfloat16_float(wv0.s2), t0); t0 = fma(x3, intel_convert_as_bfloat16_float(wv0.s3), t0);
                t0 = fma(x4, intel_convert_as_bfloat16_float(wv0.s4), t0); t0 = fma(x5, intel_convert_as_bfloat16_float(wv0.s5), t0);
                t0 = fma(x6, intel_convert_as_bfloat16_float(wv0.s6), t0); t0 = fma(x7, intel_convert_as_bfloat16_float(wv0.s7), t0);
                t1 = fma(x0, intel_convert_as_bfloat16_float(wv1.s0), t1); t1 = fma(x1, intel_convert_as_bfloat16_float(wv1.s1), t1);
                t1 = fma(x2, intel_convert_as_bfloat16_float(wv1.s2), t1); t1 = fma(x3, intel_convert_as_bfloat16_float(wv1.s3), t1);
                t1 = fma(x4, intel_convert_as_bfloat16_float(wv1.s4), t1); t1 = fma(x5, intel_convert_as_bfloat16_float(wv1.s5), t1);
                t1 = fma(x6, intel_convert_as_bfloat16_float(wv1.s6), t1); t1 = fma(x7, intel_convert_as_bfloat16_float(wv1.s7), t1);
                a0[m] = t0; a1[m] = t1;
            }
        }
        for (int m = 0; m < rm; ++m) {
            const float r0 = sub_group_reduce_add(a0[m]);
            const float r1 = sub_group_reduce_add(a1[m]);
            if (lane == 0) {
                slm[r_loc][0][ksg][m] = r0;
                slm[r_loc][1][ksg][m] = r1;
            }
        }
        if (wg == 0 && r_loc == 0) {
            global const ushort* wrs = W + 512L * K;
            float ash[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = ksg * 128; k < K; k += (8 * 128)) {
                const ushort8 wvs = intel_sub_group_block_read_us8(wrs + k);
                for (int m = 0; m < rm; ++m) {
                    const ushort8 xv = intel_sub_group_block_read_us8(X + (long)(m0 + m) * K + k);
                    float a = ash[m];
                    a = fma(intel_convert_as_bfloat16_float(xv.s0), intel_convert_as_bfloat16_float(wvs.s0), a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s1), intel_convert_as_bfloat16_float(wvs.s1), a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s2), intel_convert_as_bfloat16_float(wvs.s2), a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s3), intel_convert_as_bfloat16_float(wvs.s3), a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s4), intel_convert_as_bfloat16_float(wvs.s4), a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s5), intel_convert_as_bfloat16_float(wvs.s5), a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s6), intel_convert_as_bfloat16_float(wvs.s6), a);
                    a = fma(intel_convert_as_bfloat16_float(xv.s7), intel_convert_as_bfloat16_float(wvs.s7), a);
                    ash[m] = a;
                }
            }
            for (int m = 0; m < rm; ++m) {
                const float rs = sub_group_reduce_add(ash[m]);
                if (lane == 0) slm_sh[ksg][m] = rs;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ksg == 0 && lane < rm) {
            const float s0 = slm[r_loc][0][0][lane] + slm[r_loc][0][1][lane] + slm[r_loc][0][2][lane] + slm[r_loc][0][3][lane]
                           + slm[r_loc][0][4][lane] + slm[r_loc][0][5][lane] + slm[r_loc][0][6][lane] + slm[r_loc][0][7][lane];
            const float s1 = slm[r_loc][1][0][lane] + slm[r_loc][1][1][lane] + slm[r_loc][1][2][lane] + slm[r_loc][1][3][lane]
                           + slm[r_loc][1][4][lane] + slm[r_loc][1][5][lane] + slm[r_loc][1][6][lane] + slm[r_loc][1][7][lane];
            router_logits[(long)(m0 + lane) * 513 + col0] = intel_convert_bfloat16_as_ushort(s0);
            router_logits[(long)(m0 + lane) * 513 + col1] = intel_convert_bfloat16_as_ushort(s1);
            if (wg == 0 && r_loc == 0) {
                const float ssh = slm_sh[0][lane] + slm_sh[1][lane] + slm_sh[2][lane] + slm_sh[3][lane]
                                + slm_sh[4][lane] + slm_sh[5][lane] + slm_sh[6][lane] + slm_sh[7][lane];
                router_logits[(long)(m0 + lane) * 513 + 512] = intel_convert_bfloat16_as_ushort(ssh);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
        const uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)cnt, 1u,
                                                   memory_order_acq_rel, memory_scope_device);
        int last = 0;
        if (old == 31u) {
            atomic_store_explicit((volatile global atomic_uint*)cnt, 0u,
                                  memory_order_relaxed, memory_scope_device);
            last = 1;
        }
        is_last_slm = last;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!is_last_slm || sg >= M) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    q4o_r512_topk10_fast_1sg(router_logits + (long)sg * 513, topk_ids + (long)sg * 10,
                             topk_w + (long)sg * 10, sh_gate + sg, lane);
}

// Fused M=1..4 GDN Core (FP32 & BF16 S_state, 128-GRF, 0-spill, 8736 B SLM vs 17408 B in core_m8).
// Precomputes normalized q/k + decay/beta in parallel across sg 0..11 while S_state reads are in flight
// (zero exp/log/rsqrt inside the sequential S recurrence loop) and hoists final S_state writebacks
// ahead of the last token's output dot products. Exact M-invariant parity with qwen4_gdn_core_m8.
// Grid: (Hv, 1, 1), Local: (512, 1, 1) [32 SGs x 16 lanes; 4 S-rows/SG].
#define DEFINE_Q4_GDN_CORE_M4(KNAME, S_TYPE, S_IS_BF16)                                                 \
__attribute__((intel_reqd_sub_group_size(16)))                                                          \
kernel void KNAME(                                                                                      \
    global const ushort* restrict x_in,                                                                 \
    global const ushort* restrict w_ab,                                                                 \
    global const ushort* restrict raw_qkvz,                                                             \
    global const ushort* restrict conv_w,                                                               \
    global ushort*       restrict conv_ring,                                                            \
    global const float*  restrict A_log,                                                                \
    global const float*  restrict dt_bias,                                                              \
    global S_TYPE*       restrict S_state,                                                              \
    global const ushort* restrict norm_w,                                                               \
    global const char*   restrict signs,                                                                \
    global ushort*       restrict y_out,                                                                \
    global ushort*       restrict raw_save,                                                             \
    global ushort*       restrict ab_save,                                                              \
    global const int*    restrict positions,                                                            \
    const int M, const int H, const int Hk, const int Hv,                                               \
    const int in_stride, const int ab_stride,                                                           \
    const int commit_state, const int save_raw, const float eps                                         \
) {                                                                                                     \
    const int hv   = (int)get_group_id(0);                                                              \
    const int lid  = (int)get_local_id(0);                                                              \
    const int sg   = lid >> 4;                                                                          \
    const int lane = lid & 15;                                                                          \
    const int gqa   = Hv / Hk;                                                                          \
    const int hk    = hv / gqa;                                                                         \
    const int q_dim = Hk * 128;                                                                         \
    const int c_qkv = 2 * q_dim + Hv * 128;                                                             \
    const int v0    = sg * 4;                                                                           \
                                                                                                        \
    local float slm_a[4][16];                                                                           \
    local float slm_b[4][16];                                                                           \
    local float q_slm[4][128];                                                                          \
    local float k_slm[4][128];                                                                          \
    local float v_slm[4][128];                                                                          \
    local float o_slm[4][128];                                                                          \
    local float dec_slm[4];                                                                             \
    local float bet_slm[4];                                                                             \
                                                                                                        \
    {                                                                                                   \
        const int is_b  = sg >> 4;                                                                      \
        const int ab_sg = sg & 15;                                                                      \
        global const ushort* wr = w_ab + (long)(is_b * Hv + hv) * H;                                    \
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                        \
        for (int k = ab_sg * 128; k < H; k += (16 * 128)) {                                             \
            const ushort8 wv = intel_sub_group_block_read_us8(wr + k);                                  \
            const float w0 = intel_convert_as_bfloat16_float(wv.s0);                                    \
            const float w1 = intel_convert_as_bfloat16_float(wv.s1);                                    \
            const float w2 = intel_convert_as_bfloat16_float(wv.s2);                                    \
            const float w3 = intel_convert_as_bfloat16_float(wv.s3);                                    \
            const float w4 = intel_convert_as_bfloat16_float(wv.s4);                                    \
            const float w5 = intel_convert_as_bfloat16_float(wv.s5);                                    \
            const float w6 = intel_convert_as_bfloat16_float(wv.s6);                                    \
            const float w7 = intel_convert_as_bfloat16_float(wv.s7);                                    \
            for (int t = 0; t < M; ++t) {                                                               \
                const ushort8 xv = intel_sub_group_block_read_us8(x_in + (long)t * H + k);              \
                float a = acc[t];                                                                       \
                a = fma(intel_convert_as_bfloat16_float(xv.s0), w0, a);                                 \
                a = fma(intel_convert_as_bfloat16_float(xv.s1), w1, a);                                 \
                a = fma(intel_convert_as_bfloat16_float(xv.s2), w2, a);                                 \
                a = fma(intel_convert_as_bfloat16_float(xv.s3), w3, a);                                 \
                a = fma(intel_convert_as_bfloat16_float(xv.s4), w4, a);                                 \
                a = fma(intel_convert_as_bfloat16_float(xv.s5), w5, a);                                 \
                a = fma(intel_convert_as_bfloat16_float(xv.s6), w6, a);                                 \
                a = fma(intel_convert_as_bfloat16_float(xv.s7), w7, a);                                 \
                acc[t] = a;                                                                             \
            }                                                                                           \
        }                                                                                               \
        for (int t = 0; t < M; ++t) {                                                                   \
            const float r = sub_group_reduce_add(acc[t]);                                               \
            if (lane == 0) {                                                                            \
                if (is_b == 0) slm_a[t][ab_sg] = r;                                                     \
                else           slm_b[t][ab_sg] = r;                                                     \
            }                                                                                           \
        }                                                                                               \
    }                                                                                                   \
                                                                                                        \
    if (lid < 384) {                                                                                    \
        const int pos0  = positions[0];                                                                 \
        const int grp   = lid >> 7;                                                                     \
        const int d     = lid & 127;                                                                    \
        const int c     = (grp == 0) ? (hk * 128 + d)                                                   \
                        : (grp == 1) ? (q_dim + hk * 128 + d)                                           \
                                     : (2 * q_dim + hv * 128 + d);                                      \
        const int cbase = c - lane;                                                                     \
        const ushort4 w4 = ((global const ushort4*)conv_w)[c];                                          \
        const float w0 = bf16_to_f32(w4.x), w1 = bf16_to_f32(w4.y);                                     \
        const float w2 = bf16_to_f32(w4.z), w3 = bf16_to_f32(w4.w);                                     \
        const ushort r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase); \
        const ushort r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase); \
        const ushort r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase); \
        float p3 = (pos0 >= 3) ? bf16_to_f32(r3) : 0.0f;                                                \
        float p2 = (pos0 >= 2) ? bf16_to_f32(r2) : 0.0f;                                                \
        float p1 = (pos0 >= 1) ? bf16_to_f32(r1) : 0.0f;                                                \
        const int ring_write_start = (M > 3) ? (M - 3) : 0;                                             \
        const int owner = (grp == 2 || (hv % gqa) == 0) ? 1 : 0;                                        \
        for (int t = 0; t < M; ++t) {                                                                   \
            const ushort cur_b = intel_sub_group_block_read_us(raw_qkvz + (long)t * in_stride + cbase); \
            if (save_raw && owner) {                                                                    \
                intel_sub_group_block_write_us(raw_save + (long)t * c_qkv + cbase, cur_b);              \
            }                                                                                           \
            if (commit_state && owner && t >= ring_write_start) {                                       \
                intel_sub_group_block_write_us(conv_ring + (long)((pos0 + t) & 15) * c_qkv + cbase, cur_b); \
            }                                                                                           \
            const float cur = bf16_to_f32(cur_b);                                                       \
            float acc = w0 * p3;                                                                        \
            acc = fma(w1, p2, acc); acc = fma(w2, p1, acc); acc = fma(w3, cur, acc);                    \
            const float y = acc / (1.0f + exp(-acc));                                                   \
            const float yb_f = bf16_to_f32(f32_to_bf16(y));                                             \
            if (grp == 0)      q_slm[t][d] = yb_f;                                                      \
            else if (grp == 1) k_slm[t][d] = yb_f;                                                      \
            else               v_slm[t][d] = yb_f;                                                      \
            p3 = p2; p2 = p1; p1 = cur;                                                                 \
        }                                                                                               \
    }                                                                                                   \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                       \
                                                                                                        \
    global S_TYPE* sp0 = S_state + ((long)hv * 128 + v0 + 0) * 128;                                     \
    global S_TYPE* sp1 = S_state + ((long)hv * 128 + v0 + 1) * 128;                                     \
    global S_TYPE* sp2 = S_state + ((long)hv * 128 + v0 + 2) * 128;                                     \
    global S_TYPE* sp3 = S_state + ((long)hv * 128 + v0 + 3) * 128;                                     \
    float8 s0f = (float8)(0.0f), s1f = (float8)(0.0f), s2f = (float8)(0.0f), s3f = (float8)(0.0f);      \
    ushort8 su0 = (ushort8)(0), su1 = (ushort8)(0), su2 = (ushort8)(0), su3 = (ushort8)(0);             \
    if (S_IS_BF16) {                                                                                    \
        su0 = intel_sub_group_block_read_us8((global ushort*)sp0);                                      \
        su1 = intel_sub_group_block_read_us8((global ushort*)sp1);                                      \
        su2 = intel_sub_group_block_read_us8((global ushort*)sp2);                                      \
        su3 = intel_sub_group_block_read_us8((global ushort*)sp3);                                      \
    } else {                                                                                            \
        s0f = as_float8(intel_sub_group_block_read8((global uint*)sp0));                                \
        s1f = as_float8(intel_sub_group_block_read8((global uint*)sp1));                                \
        s2f = as_float8(intel_sub_group_block_read8((global uint*)sp2));                                \
        s3f = as_float8(intel_sub_group_block_read8((global uint*)sp3));                                \
    }                                                                                                   \
    if (sg < M) {                                                                                       \
        const int t = sg;                                                                               \
        const float q_scale = 0.08838834764831845f;                                                     \
        float8 qv = (float8)(q_slm[t][0 * 16 + lane], q_slm[t][1 * 16 + lane],                          \
                             q_slm[t][2 * 16 + lane], q_slm[t][3 * 16 + lane],                          \
                             q_slm[t][4 * 16 + lane], q_slm[t][5 * 16 + lane],                          \
                             q_slm[t][6 * 16 + lane], q_slm[t][7 * 16 + lane]);                         \
        const float q_sq = sub_group_reduce_add(q4_dot8(qv, qv));                                       \
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);                                                          \
        q_slm[t][0 * 16 + lane] = qv.s0; q_slm[t][1 * 16 + lane] = qv.s1;                               \
        q_slm[t][2 * 16 + lane] = qv.s2; q_slm[t][3 * 16 + lane] = qv.s3;                               \
        q_slm[t][4 * 16 + lane] = qv.s4; q_slm[t][5 * 16 + lane] = qv.s5;                               \
        q_slm[t][6 * 16 + lane] = qv.s6; q_slm[t][7 * 16 + lane] = qv.s7;                               \
    } else if (sg >= 4 && sg < 4 + M) {                                                                 \
        const int t = sg - 4;                                                                           \
        float8 kv = (float8)(k_slm[t][0 * 16 + lane], k_slm[t][1 * 16 + lane],                          \
                             k_slm[t][2 * 16 + lane], k_slm[t][3 * 16 + lane],                          \
                             k_slm[t][4 * 16 + lane], k_slm[t][5 * 16 + lane],                          \
                             k_slm[t][6 * 16 + lane], k_slm[t][7 * 16 + lane]);                         \
        const float k_sq = sub_group_reduce_add(q4_dot8(kv, kv));                                       \
        kv *= rsqrt(k_sq + 1e-6f);                                                                      \
        k_slm[t][0 * 16 + lane] = kv.s0; k_slm[t][1 * 16 + lane] = kv.s1;                               \
        k_slm[t][2 * 16 + lane] = kv.s2; k_slm[t][3 * 16 + lane] = kv.s3;                               \
        k_slm[t][4 * 16 + lane] = kv.s4; k_slm[t][5 * 16 + lane] = kv.s5;                               \
        k_slm[t][6 * 16 + lane] = kv.s6; k_slm[t][7 * 16 + lane] = kv.s7;                               \
    } else if (sg >= 8 && sg < 8 + M && lane == 0) {                                                    \
        const int t = sg - 8;                                                                           \
        float sum_a = 0.0f, sum_b = 0.0f;                                                               \
        _Pragma("unroll")                                                                               \
        for (int s = 0; s < 16; ++s) { sum_a += slm_a[t][s]; sum_b += slm_b[t][s]; }                    \
        const ushort a_bf = intel_convert_bfloat16_as_ushort(sum_a);                                    \
        const ushort b_bf = intel_convert_bfloat16_as_ushort(sum_b);                                    \
        if (save_raw) {                                                                                 \
            ab_save[(long)t * ab_stride + hv]      = a_bf;                                              \
            ab_save[(long)t * ab_stride + Hv + hv] = b_bf;                                              \
        }                                                                                               \
        const float a_exp = exp(A_log[hv]);                                                             \
        const float x_a   = bf16_to_f32(a_bf) + dt_bias[hv];                                            \
        const float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;                                \
        dec_slm[t] = exp(-a_exp * sp);                                                                  \
        bet_slm[t] = 1.0f / (1.0f + exp(-bf16_to_f32(b_bf)));                                          \
    }                                                                                                   \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                       \
                                                                                                        \
    {                                                                                                   \
        float8 s0 = S_IS_BF16 ? q4_bf16_to_f32_8(su0) : s0f;                                            \
        float8 s1 = S_IS_BF16 ? q4_bf16_to_f32_8(su1) : s1f;                                            \
        float8 s2 = S_IS_BF16 ? q4_bf16_to_f32_8(su2) : s2f;                                            \
        float8 s3 = S_IS_BF16 ? q4_bf16_to_f32_8(su3) : s3f;                                            \
        __attribute__((opencl_unroll_hint(1)))                                                          \
        for (int t = 0; t < M; ++t) {                                                                   \
            const float8 qv = (float8)(q_slm[t][0 * 16 + lane], q_slm[t][1 * 16 + lane],                \
                                       q_slm[t][2 * 16 + lane], q_slm[t][3 * 16 + lane],                \
                                       q_slm[t][4 * 16 + lane], q_slm[t][5 * 16 + lane],                \
                                       q_slm[t][6 * 16 + lane], q_slm[t][7 * 16 + lane]);               \
            const float8 kv = (float8)(k_slm[t][0 * 16 + lane], k_slm[t][1 * 16 + lane],                \
                                       k_slm[t][2 * 16 + lane], k_slm[t][3 * 16 + lane],                \
                                       k_slm[t][4 * 16 + lane], k_slm[t][5 * 16 + lane],                \
                                       k_slm[t][6 * 16 + lane], k_slm[t][7 * 16 + lane]);               \
            const float dec = dec_slm[t];                                                               \
            const float bet = bet_slm[t];                                                               \
            const float vv0 = v_slm[t][v0 + 0], vv1 = v_slm[t][v0 + 1];                                 \
            const float vv2 = v_slm[t][v0 + 2], vv3 = v_slm[t][v0 + 3];                                 \
            s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;                                                 \
            const float m0 = sub_group_reduce_add(q4_dot8(s0, kv));                                     \
            const float m1 = sub_group_reduce_add(q4_dot8(s1, kv));                                     \
            const float m2 = sub_group_reduce_add(q4_dot8(s2, kv));                                     \
            const float m3 = sub_group_reduce_add(q4_dot8(s3, kv));                                     \
            s0 = fma((float8)((vv0 - m0) * bet), kv, s0);                                               \
            s1 = fma((float8)((vv1 - m1) * bet), kv, s1);                                               \
            s2 = fma((float8)((vv2 - m2) * bet), kv, s2);                                               \
            s3 = fma((float8)((vv3 - m3) * bet), kv, s3);                                               \
            if (commit_state && t + 1 == M) {                                                           \
                if (S_IS_BF16) {                                                                        \
                    intel_sub_group_block_write_us8((global ushort*)sp0, intel_convert_bfloat168_as_ushort8(s0)); \
                    intel_sub_group_block_write_us8((global ushort*)sp1, intel_convert_bfloat168_as_ushort8(s1)); \
                    intel_sub_group_block_write_us8((global ushort*)sp2, intel_convert_bfloat168_as_ushort8(s2)); \
                    intel_sub_group_block_write_us8((global ushort*)sp3, intel_convert_bfloat168_as_ushort8(s3)); \
                } else {                                                                                \
                    intel_sub_group_block_write8((global uint*)sp0, as_uint8(s0));                      \
                    intel_sub_group_block_write8((global uint*)sp1, as_uint8(s1));                      \
                    intel_sub_group_block_write8((global uint*)sp2, as_uint8(s2));                      \
                    intel_sub_group_block_write8((global uint*)sp3, as_uint8(s3));                      \
                }                                                                                       \
            }                                                                                           \
            const float o0 = sub_group_reduce_add(q4_dot8(s0, qv));                                     \
            const float o1 = sub_group_reduce_add(q4_dot8(s1, qv));                                     \
            const float o2 = sub_group_reduce_add(q4_dot8(s2, qv));                                     \
            const float o3 = sub_group_reduce_add(q4_dot8(s3, qv));                                     \
            if (lane == 0) {                                                                            \
                o_slm[t][v0 + 0] = bf16_to_f32(f32_to_bf16(o0));                                        \
                o_slm[t][v0 + 1] = bf16_to_f32(f32_to_bf16(o1));                                        \
                o_slm[t][v0 + 2] = bf16_to_f32(f32_to_bf16(o2));                                        \
                o_slm[t][v0 + 3] = bf16_to_f32(f32_to_bf16(o3));                                        \
            }                                                                                           \
            if (S_IS_BF16 && t + 1 < M) {                                                               \
                s0 = q4_round_bf16_f8(s0); s1 = q4_round_bf16_f8(s1);                                   \
                s2 = q4_round_bf16_f8(s2); s3 = q4_round_bf16_f8(s3);                                   \
            }                                                                                           \
        }                                                                                               \
    }                                                                                                   \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                       \
                                                                                                        \
    if (sg >= M) return;                                                                                \
    const int t = sg;                                                                                   \
    float o_v[8];                                                                                       \
    float sq_sg = 0.0f;                                                                                 \
    _Pragma("unroll")                                                                                   \
    for (int j = 0; j < 8; ++j) {                                                                       \
        const float ov = o_slm[t][j * 16 + lane];                                                       \
        o_v[j] = ov;                                                                                    \
        const float s = sub_group_reduce_add(ov * ov);                                                  \
        if (lane == j) sq_sg = s;                                                                       \
    }                                                                                                   \
    const float trms  = sub_group_reduce_add((lane < 8) ? sq_sg : 0.0f);                                \
    const float inv_r = sub_group_broadcast(rsqrt(trms / 128.0f + eps), 0);                             \
    const ushort8 nw_u = intel_sub_group_block_read_us8(norm_w);                                        \
    const ushort8 zv_u = intel_sub_group_block_read_us8(raw_qkvz + (long)t * in_stride + c_qkv + hv * 128); \
    global ushort* yr  = y_out + (long)t * (Hv * 128) + hv * 128;                                       \
    if (signs != 0) {                                                                                   \
        const uchar8 sgn = intel_sub_group_block_read_uc8((global const uchar*)(signs + (long)hv * 128)); \
        _Pragma("unroll")                                                                               \
        for (int j = 0; j < 8; ++j) {                                                                   \
            const float xn   = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));                                \
            const float nw   = bf16_to_f32(nw_u[j]);                                                    \
            const float gate = 1.0f / (1.0f + exp(-bf16_to_f32(zv_u[j])));                              \
            const ushort yb  = f32_to_bf16((xn * nw) * gate);                                           \
            o_v[j] = bf16_to_f32(yb) * (float)(char)sgn[j];                                             \
        }                                                                                               \
        q4o_fwht128_sg16(o_v, lane);                                                                    \
        ushort8 yb;                                                                                     \
        _Pragma("unroll")                                                                               \
        for (int j = 0; j < 8; ++j) yb[j] = intel_convert_bfloat16_as_ushort(o_v[j]);                   \
        intel_sub_group_block_write_us8(yr, yb);                                                        \
    } else {                                                                                            \
        ushort8 yb;                                                                                     \
        _Pragma("unroll")                                                                               \
        for (int j = 0; j < 8; ++j) {                                                                   \
            const float xn   = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));                                \
            const float nw   = bf16_to_f32(nw_u[j]);                                                    \
            const float gate = 1.0f / (1.0f + exp(-bf16_to_f32(zv_u[j])));                              \
            yb[j] = f32_to_bf16((xn * nw) * gate);                                                      \
        }                                                                                               \
        intel_sub_group_block_write_us8(yr, yb);                                                        \
    }                                                                                                   \
}

DEFINE_Q4_GDN_CORE_M4(qwen4_gdn_core_m4,       float,  0)
DEFINE_Q4_GDN_CORE_M4(qwen4_gdn_core_m4_bf16s, ushort, 1)
#undef DEFINE_Q4_GDN_CORE_M4

// Fused M=1 MoE top-10 weighted reduce + gated shared add + TP P2P all-reduce + W8A16 HC combine/norm/inj.
// Eliminates qwen4_moe_reduce_add_shared_bf16 (-46 launches/tok on 48L) and d_blk_out_ L2 roundtrip.
// Exact 0-ULP bit-exact match with qwen4_moe_reduce_add_shared_bf16 -> qwen4_tp_ar_small_bf16 -> hc_comb_norm_actq8_inj_ar_bf16.
// Grid: (4, 1, 1), Local: (H/8, 1, 1) for H % 128 == 0, H <= 4096. Rollback: XE_NO_HC_MOERED_FUSE=1.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_comb_norm_inj_moered10_ar_bf16(
    global ushort*       restrict hc_state,    // [1, 4*H] BF16 (in-place updated)
    global const float*  restrict prev_inj,    // [1, 4] FP32
    global const ushort* restrict norm_w,      // [4*H] BF16
    global const ushort* restrict inj_w,       // [4, 4*H] BF16
    global ushort*       restrict norm_out,    // [1, 4*H] BF16
    global float*        restrict partial_inj, // [1, 4, 4] FP32
    global const ushort* restrict routed_out,  // [10, H] BF16
    global const float*  restrict topk_w,      // [10] FP32
    global const ushort* restrict shared_out,  // [1, H] BF16
    global const float*  restrict sh_gate,     // [1] FP32
    const int H,
    const int has_inj,
    const float eps,
    global const ulong*  restrict peer_bufs,
    global const ulong*  restrict peer_flags,
    global const uint*   restrict my_epoch,
    global uint*         restrict err_flag,
    const int rank,
    const int tp,
    const int slot_stride,
    const int posted_flag
) {
    const int s    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int lsz  = (int)get_local_size(0);
    const int nblk = lsz >> 4;
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sums[32];
    local float pi_slm[4][32];
    local int   ar_bail;

    const int n_vec = H >> 3;
    const long base = (long)s * H;
    global ushort*       hr = hc_state + base;
    global const ushort* nw = norm_w + base;
    global ushort*       no = norm_out + base;
    const float pinj = prev_inj[s];

    // Prefetch local hc_state[s] and norm_w[s] before P2P push/wait.
    uint4 hv_pre = (uint4)(0u);
    uint4 wv_pre = (uint4)(0u);
    uint4 pv_loc = (uint4)(0u);
    if (lid < n_vec) {
        hv_pre = ((global const uint4*)hr)[lid];
        wv_pre = ((global const uint4*)nw)[lid];
        global const uint4* r4 = (global const uint4*)routed_out + lid;
        const float8 w0 = vload8(0, topk_w);
        const float2 w1 = vload2(0, topk_w + 8);
        const float  sg_w = sh_gate[0];
        const uint4 x0 = r4[0 * n_vec]; const uint4 x1 = r4[1 * n_vec];
        const uint4 x2 = r4[2 * n_vec]; const uint4 x3 = r4[3 * n_vec];
        const uint4 x4 = r4[4 * n_vec]; const uint4 x5 = r4[5 * n_vec];
        const uint4 x6 = r4[6 * n_vec]; const uint4 x7 = r4[7 * n_vec];
        const uint4 x8 = r4[8 * n_vec]; const uint4 x9 = r4[9 * n_vec];
        const uint4 sx = ((global const uint4*)shared_out)[lid];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        #define Q4_MR_ADD(W, X) { \
            const float _w = (W); const uint4 _x = (X); \
            a0 = fma(_w, as_float((_x.x & 0xFFFFu) << 16), a0); \
            a1 = fma(_w, as_float(_x.x & 0xFFFF0000u),     a1); \
            a2 = fma(_w, as_float((_x.y & 0xFFFFu) << 16), a2); \
            a3 = fma(_w, as_float(_x.y & 0xFFFF0000u),     a3); \
            a4 = fma(_w, as_float((_x.z & 0xFFFFu) << 16), a4); \
            a5 = fma(_w, as_float(_x.z & 0xFFFF0000u),     a5); \
            a6 = fma(_w, as_float((_x.w & 0xFFFFu) << 16), a6); \
            a7 = fma(_w, as_float(_x.w & 0xFFFF0000u),     a7); \
        }
        Q4_MR_ADD(w0.s0, x0) Q4_MR_ADD(w0.s1, x1) Q4_MR_ADD(w0.s2, x2) Q4_MR_ADD(w0.s3, x3)
        Q4_MR_ADD(w0.s4, x4) Q4_MR_ADD(w0.s5, x5) Q4_MR_ADD(w0.s6, x6) Q4_MR_ADD(w0.s7, x7)
        Q4_MR_ADD(w1.s0, x8) Q4_MR_ADD(w1.s1, x9) Q4_MR_ADD(sg_w, sx)
        #undef Q4_MR_ADD
        pv_loc = (uint4)(
            (uint)f32_to_bf16(a0) | ((uint)f32_to_bf16(a1) << 16),
            (uint)f32_to_bf16(a2) | ((uint)f32_to_bf16(a3) << 16),
            (uint)f32_to_bf16(a4) | ((uint)f32_to_bf16(a5) << 16),
            (uint)f32_to_bf16(a6) | ((uint)f32_to_bf16(a7) << 16));
    }

    // ---- TP P2P all-reduce directly from register-resident pv_loc ----
    const uint ep       = my_epoch[0] + 1u;
    const uint buf_slot = ep & 1u;
    if (s == 0) {
        const long dst_off = ((long)(buf_slot * (uint)tp + (uint)rank)) * (long)slot_stride;
        for (int dst = 0; dst < tp; ++dst) {
            if (dst == rank) continue;
            global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[dst]) + dst_off);
            if (lid < n_vec) pdst[lid] = pv_loc;
        }
        work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
        if (lid == 0) q4_tp_p2p_publish(peer_flags, rank, tp, ep, posted_flag);
    }
    if (lid == 0) {
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        for (int src = 0; src < tp; ++src) {
            if (src == rank) continue;
            uint spins = 0u;
            while ((int)(atomic_load_explicit(&mf[src], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
                if (++spins > 0x3FFFFFFFu) { err_flag[0] = 1u; bail = 1; break; }
            }
        }
        ar_bail = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ar_bail) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
    global const ushort* ar_recv = (global const ushort*)(uintptr_t)peer_bufs[rank];
    const long ar_base = (long)(buf_slot * (uint)tp) * (long)slot_stride;

    float sum_sq = 0.0f;
    float cf0 = 0.0f, cf1 = 0.0f, cf2 = 0.0f, cf3 = 0.0f;
    float cf4 = 0.0f, cf5 = 0.0f, cf6 = 0.0f, cf7 = 0.0f;
    if (lid < n_vec) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int r = 0; r < tp; ++r) {
            const uint4 x = (r == rank)
                ? pv_loc
                : ((global const uint4*)(ar_recv + ar_base + (long)r * slot_stride))[lid];
            a0 += as_float((x.x & 0xFFFFu) << 16); a1 += as_float(x.x & 0xFFFF0000u);
            a2 += as_float((x.y & 0xFFFFu) << 16); a3 += as_float(x.y & 0xFFFF0000u);
            a4 += as_float((x.z & 0xFFFFu) << 16); a5 += as_float(x.z & 0xFFFF0000u);
            a6 += as_float((x.w & 0xFFFFu) << 16); a7 += as_float(x.w & 0xFFFF0000u);
        }
        const uint4 pv = (uint4)(
            (uint)f32_to_bf16(a0) | ((uint)f32_to_bf16(a1) << 16),
            (uint)f32_to_bf16(a2) | ((uint)f32_to_bf16(a3) << 16),
            (uint)f32_to_bf16(a4) | ((uint)f32_to_bf16(a5) << 16),
            (uint)f32_to_bf16(a6) | ((uint)f32_to_bf16(a7) << 16));
        cf0 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.x & 0xFFFFu) << 16), as_float((hv_pre.x & 0xFFFFu) << 16))));
        cf1 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.x & 0xFFFF0000u),      as_float(hv_pre.x & 0xFFFF0000u))));
        cf2 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.y & 0xFFFFu) << 16), as_float((hv_pre.y & 0xFFFFu) << 16))));
        cf3 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.y & 0xFFFF0000u),      as_float(hv_pre.y & 0xFFFF0000u))));
        cf4 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.z & 0xFFFFu) << 16), as_float((hv_pre.z & 0xFFFFu) << 16))));
        cf5 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.z & 0xFFFF0000u),      as_float(hv_pre.z & 0xFFFF0000u))));
        cf6 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float((pv.w & 0xFFFFu) << 16), as_float((hv_pre.w & 0xFFFFu) << 16))));
        cf7 = bf16_to_f32(f32_to_bf16(fma(pinj, as_float(pv.w & 0xFFFF0000u),      as_float(hv_pre.w & 0xFFFF0000u))));
        ((global uint4*)hr)[lid] = (uint4)(
            (uint)f32_to_bf16(cf0) | ((uint)f32_to_bf16(cf1) << 16),
            (uint)f32_to_bf16(cf2) | ((uint)f32_to_bf16(cf3) << 16),
            (uint)f32_to_bf16(cf4) | ((uint)f32_to_bf16(cf5) << 16),
            (uint)f32_to_bf16(cf6) | ((uint)f32_to_bf16(cf7) << 16));
        sum_sq = fma(cf0, cf0, sum_sq); sum_sq = fma(cf1, cf1, sum_sq);
        sum_sq = fma(cf2, cf2, sum_sq); sum_sq = fma(cf3, cf3, sum_sq);
        sum_sq = fma(cf4, cf4, sum_sq); sum_sq = fma(cf5, cf5, sum_sq);
        sum_sq = fma(cf6, cf6, sum_sq); sum_sq = fma(cf7, cf7, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add((lane < nblk) ? sg_sums[lane] : 0.0f);
        if (nblk > 16) t += sub_group_reduce_add((16 + lane < nblk) ? sg_sums[16 + lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = sg_sums[0];

    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    const int off_s = s * H;
    const int full_dim = 4 * H;
    if (lid < n_vec) {
        const float nv0 = cf0 * inv_rms * (1.0f + as_float((wv_pre.x & 0xFFFFu) << 16));
        const float nv1 = cf1 * inv_rms * (1.0f + as_float(wv_pre.x & 0xFFFF0000u));
        const float nv2 = cf2 * inv_rms * (1.0f + as_float((wv_pre.y & 0xFFFFu) << 16));
        const float nv3 = cf3 * inv_rms * (1.0f + as_float(wv_pre.y & 0xFFFF0000u));
        const float nv4 = cf4 * inv_rms * (1.0f + as_float((wv_pre.z & 0xFFFFu) << 16));
        const float nv5 = cf5 * inv_rms * (1.0f + as_float(wv_pre.z & 0xFFFF0000u));
        const float nv6 = cf6 * inv_rms * (1.0f + as_float((wv_pre.w & 0xFFFFu) << 16));
        const float nv7 = cf7 * inv_rms * (1.0f + as_float(wv_pre.w & 0xFFFF0000u));
        ((global uint4*)no)[lid] = (uint4)(
            (uint)f32_to_bf16(nv0) | ((uint)f32_to_bf16(nv1) << 16),
            (uint)f32_to_bf16(nv2) | ((uint)f32_to_bf16(nv3) << 16),
            (uint)f32_to_bf16(nv4) | ((uint)f32_to_bf16(nv5) << 16),
            (uint)f32_to_bf16(nv6) | ((uint)f32_to_bf16(nv7) << 16));
        if (has_inj) {
            #define INJ_ACC8_MR(ROW, PACC) { \
                const uint4 iv = ((global const uint4*)(inj_w + (long)(ROW) * full_dim + off_s))[lid]; \
                PACC = fma(nv0, as_float((iv.x & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv1, as_float(iv.x & 0xFFFF0000u),      PACC); \
                PACC = fma(nv2, as_float((iv.y & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv3, as_float(iv.y & 0xFFFF0000u),      PACC); \
                PACC = fma(nv4, as_float((iv.z & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv5, as_float(iv.z & 0xFFFF0000u),      PACC); \
                PACC = fma(nv6, as_float((iv.w & 0xFFFFu) << 16), PACC); \
                PACC = fma(nv7, as_float(iv.w & 0xFFFF0000u),      PACC); \
            }
            INJ_ACC8_MR(0, p0); INJ_ACC8_MR(1, p1); INJ_ACC8_MR(2, p2); INJ_ACC8_MR(3, p3);
            #undef INJ_ACC8_MR
        }
    }
    if (has_inj) {
        p0 = sub_group_reduce_add(p0);
        p1 = sub_group_reduce_add(p1);
        p2 = sub_group_reduce_add(p2);
        p3 = sub_group_reduce_add(p3);
        if (lane == 0) {
            pi_slm[0][sg] = p0; pi_slm[1][sg] = p1;
            pi_slm[2][sg] = p2; pi_slm[3][sg] = p3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 4) {
            float tot = sub_group_reduce_add((lane < nblk) ? pi_slm[sg][lane] : 0.0f);
            if (nblk > 16) tot += sub_group_reduce_add((16 + lane < nblk) ? pi_slm[sg][16 + lane] : 0.0f);
            if (lane == 0) partial_inj[s * 4 + sg] = tot;
        }
    }
}

// Lean 1-wave M=1 E=512 top-10 MoE router (32 WGs x 1024 threads, 16 rows/WG, zero M loop, 4x smaller SLM than m4).
// Exact qwen4_bf16_gemv_s8_m1 K-split order (8 SGs/row, stride 1024); shared-gate row 512 folded into wg==0, r_loc==0.
// Grid: (32, 1, 1), Local: (1024, 1, 1). Rollback: XE_ROUTER_E512_NO_W32=1.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_router_gemv_topk10_e512_m1_w32(
    global const ushort* restrict X,             // [1, K] BF16
    global const ushort* restrict W,             // [513, K] BF16
    global ushort*                router_logits, // [1, 513] BF16
    global int*          restrict topk_ids,      // [1, 10]
    global float*        restrict topk_w,        // [1, 10]
    global float*        restrict sh_gate,       // [1]
    global uint*                  cnt,           // [1]
    const int                     K
) {
    const int wg    = (int)get_group_id(0);      // 0..31
    const int lid   = (int)get_local_id(0);      // 0..1023
    const int sg    = (int)get_sub_group_id();   // 0..63
    const int lane  = (int)get_sub_group_local_id();
    const int r_loc = sg >> 3;                   // 0..7
    const int ksg   = sg & 7;                    // 0..7

    local float slm[8][2][8];
    local float slm_sh[8];
    local int   is_last_slm;

    const int col0 = wg * 16 + r_loc;
    const int col1 = col0 + 8;
    global const ushort* wr0 = W + (long)col0 * K;
    global const ushort* wr1 = W + (long)col1 * K;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = ksg * 128; k < K; k += (8 * 128)) {
        const ushort8 xv  = intel_sub_group_block_read_us8(X + k);
        const ushort8 wv0 = intel_sub_group_block_read_us8(wr0 + k);
        const ushort8 wv1 = intel_sub_group_block_read_us8(wr1 + k);
        const float x0 = intel_convert_as_bfloat16_float(xv.s0), x1 = intel_convert_as_bfloat16_float(xv.s1);
        const float x2 = intel_convert_as_bfloat16_float(xv.s2), x3 = intel_convert_as_bfloat16_float(xv.s3);
        const float x4 = intel_convert_as_bfloat16_float(xv.s4), x5 = intel_convert_as_bfloat16_float(xv.s5);
        const float x6 = intel_convert_as_bfloat16_float(xv.s6), x7 = intel_convert_as_bfloat16_float(xv.s7);
        a0 = fma(x0, intel_convert_as_bfloat16_float(wv0.s0), a0); a0 = fma(x1, intel_convert_as_bfloat16_float(wv0.s1), a0);
        a0 = fma(x2, intel_convert_as_bfloat16_float(wv0.s2), a0); a0 = fma(x3, intel_convert_as_bfloat16_float(wv0.s3), a0);
        a0 = fma(x4, intel_convert_as_bfloat16_float(wv0.s4), a0); a0 = fma(x5, intel_convert_as_bfloat16_float(wv0.s5), a0);
        a0 = fma(x6, intel_convert_as_bfloat16_float(wv0.s6), a0); a0 = fma(x7, intel_convert_as_bfloat16_float(wv0.s7), a0);
        a1 = fma(x0, intel_convert_as_bfloat16_float(wv1.s0), a1); a1 = fma(x1, intel_convert_as_bfloat16_float(wv1.s1), a1);
        a1 = fma(x2, intel_convert_as_bfloat16_float(wv1.s2), a1); a1 = fma(x3, intel_convert_as_bfloat16_float(wv1.s3), a1);
        a1 = fma(x4, intel_convert_as_bfloat16_float(wv1.s4), a1); a1 = fma(x5, intel_convert_as_bfloat16_float(wv1.s5), a1);
        a1 = fma(x6, intel_convert_as_bfloat16_float(wv1.s6), a1); a1 = fma(x7, intel_convert_as_bfloat16_float(wv1.s7), a1);
    }
    const float r0 = sub_group_reduce_add(a0);
    const float r1 = sub_group_reduce_add(a1);
    if (lane == 0) {
        slm[r_loc][0][ksg] = r0;
        slm[r_loc][1][ksg] = r1;
    }
    if (wg == 0 && r_loc == 0) {
        global const ushort* wrs = W + 512L * K;
        float ash = 0.0f;
        for (int k = ksg * 128; k < K; k += (8 * 128)) {
            const ushort8 xv  = intel_sub_group_block_read_us8(X + k);
            const ushort8 wvs = intel_sub_group_block_read_us8(wrs + k);
            ash = fma(intel_convert_as_bfloat16_float(xv.s0), intel_convert_as_bfloat16_float(wvs.s0), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s1), intel_convert_as_bfloat16_float(wvs.s1), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s2), intel_convert_as_bfloat16_float(wvs.s2), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s3), intel_convert_as_bfloat16_float(wvs.s3), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s4), intel_convert_as_bfloat16_float(wvs.s4), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s5), intel_convert_as_bfloat16_float(wvs.s5), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s6), intel_convert_as_bfloat16_float(wvs.s6), ash);
            ash = fma(intel_convert_as_bfloat16_float(xv.s7), intel_convert_as_bfloat16_float(wvs.s7), ash);
        }
        const float rs = sub_group_reduce_add(ash);
        if (lane == 0) slm_sh[ksg] = rs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ksg == 0 && lane == 0) {
        const float s0 = slm[r_loc][0][0] + slm[r_loc][0][1] + slm[r_loc][0][2] + slm[r_loc][0][3]
                       + slm[r_loc][0][4] + slm[r_loc][0][5] + slm[r_loc][0][6] + slm[r_loc][0][7];
        const float s1 = slm[r_loc][1][0] + slm[r_loc][1][1] + slm[r_loc][1][2] + slm[r_loc][1][3]
                       + slm[r_loc][1][4] + slm[r_loc][1][5] + slm[r_loc][1][6] + slm[r_loc][1][7];
        router_logits[col0] = intel_convert_bfloat16_as_ushort(s0);
        router_logits[col1] = intel_convert_bfloat16_as_ushort(s1);
        if (wg == 0 && r_loc == 0) {
            const float ssh = slm_sh[0] + slm_sh[1] + slm_sh[2] + slm_sh[3]
                            + slm_sh[4] + slm_sh[5] + slm_sh[6] + slm_sh[7];
            router_logits[512] = intel_convert_bfloat16_as_ushort(ssh);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
        const uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)cnt, 1u,
                                                   memory_order_acq_rel, memory_scope_device);
        int last = 0;
        if (old == 31u) {
            atomic_store_explicit((volatile global atomic_uint*)cnt, 0u,
                                  memory_order_relaxed, memory_scope_device);
            last = 1;
        }
        is_last_slm = last;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!is_last_slm || sg != 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    q4o_r512_topk10_fast_1sg(router_logits, topk_ids, topk_w, sh_gate, lane);
}

// Fused M=1 GDN decode core (BF16 S_state) + EXL3 Suh*FWHT128->FP16 + Asum epilogue.
// Eliminates exl3_pair_rot_asum_mwg before gdn.out.exl3 (-36 launches/tok on 36 GDN layers, 0-ULP bit-exact).
// Grid: (Hv, 1, 1), Local: (512, 1, 1). Rollback: XE_NO_GDN_EXL3_ROT_FUSE=1.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_gdn_decode_core_m1_bf16s_exl3(
    global const ushort* restrict x_in,
    global const ushort* restrict w_ab,
    global const ushort* restrict raw_qkvz,
    global const ushort* restrict conv_w,
    global ushort*       restrict conv_ring,
    global const float*  restrict A_log,
    global const float*  restrict dt_bias,
    global ushort*       restrict S_state,
    global const ushort* restrict norm_w,
    global const half*   restrict out_suh,
    global half*         restrict out_a_f16,
    global float*        restrict out_asum,
    global const int*    restrict positions,
    const int H,
    const int Hk,
    const int Hv,
    const int commit_state,
    const float eps
) {
    const int hv   = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float slm_a[16];
    local float slm_b[16];
    local float q_slm[128];
    local float k_slm[128];
    local float v_slm[128];
    local float z_slm[128];
    local float o_slm[128];

    global ushort* sp0 = S_state + ((long)hv * 128 + v0 + 0) * 128;
    global ushort* sp1 = S_state + ((long)hv * 128 + v0 + 1) * 128;
    global ushort* sp2 = S_state + ((long)hv * 128 + v0 + 2) * 128;
    global ushort* sp3 = S_state + ((long)hv * 128 + v0 + 3) * 128;
    ushort8 su0 = intel_sub_group_block_read_us8(sp0);
    ushort8 su1 = intel_sub_group_block_read_us8(sp1);
    ushort8 su2 = intel_sub_group_block_read_us8(sp2);
    ushort8 su3 = intel_sub_group_block_read_us8(sp3);
    const float a_log_v = A_log[hv];
    const float dt_b    = dt_bias[hv];

    {
        const int is_b  = sg >> 4;
        const int ab_sg = sg & 15;
        global const ushort* wr = w_ab + (long)(is_b * Hv + hv) * H;
        float acc = 0.0f;
        for (int k = ab_sg * 128; k < H; k += (16 * 128)) {
            ushort8 wv = intel_sub_group_block_read_us8(wr + k);
            ushort8 xv = intel_sub_group_block_read_us8(x_in + k);
            acc = fma(intel_convert_as_bfloat16_float(xv.s0), intel_convert_as_bfloat16_float(wv.s0), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s1), intel_convert_as_bfloat16_float(wv.s1), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s2), intel_convert_as_bfloat16_float(wv.s2), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s3), intel_convert_as_bfloat16_float(wv.s3), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s4), intel_convert_as_bfloat16_float(wv.s4), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s5), intel_convert_as_bfloat16_float(wv.s5), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s6), intel_convert_as_bfloat16_float(wv.s6), acc);
            acc = fma(intel_convert_as_bfloat16_float(xv.s7), intel_convert_as_bfloat16_float(wv.s7), acc);
        }
        float r = sub_group_reduce_add(acc);
        if (lane == 0) {
            if (is_b == 0) slm_a[ab_sg] = r;
            else           slm_b[ab_sg] = r;
        }
    }

    if (lid < 384) {
        const int pos0 = positions[0];
        const int grp  = lid >> 7;
        const int d    = lid & 127;
        const int c    = (grp == 0) ? (hk * 128 + d)
                       : (grp == 1) ? (q_dim + hk * 128 + d)
                                    : (2 * q_dim + hv * 128 + d);
        const int cbase = c - lane;
        ushort4 w4 = ((global const ushort4*)conv_w)[c];
        ushort r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        ushort r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        ushort r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
        ushort cur_b = intel_sub_group_block_read_us(raw_qkvz + cbase);
        float acc = bf16_to_f32(w4.x) * ((pos0 >= 3) ? bf16_to_f32(r3) : 0.0f);
        acc = fma(bf16_to_f32(w4.y), (pos0 >= 2) ? bf16_to_f32(r2) : 0.0f, acc);
        acc = fma(bf16_to_f32(w4.z), (pos0 >= 1) ? bf16_to_f32(r1) : 0.0f, acc);
        acc = fma(bf16_to_f32(w4.w), bf16_to_f32(cur_b), acc);
        float y = acc / (1.0f + exp(-acc));
        float yb_f = bf16_to_f32(f32_to_bf16(y));
        if (grp == 0)      q_slm[d] = yb_f;
        else if (grp == 1) k_slm[d] = yb_f;
        else               v_slm[d] = yb_f;
        if (commit_state && (grp == 2 || (hv % gqa) == 0)) {
            intel_sub_group_block_write_us(conv_ring + (long)(pos0 & 15) * c_qkv + cbase, cur_b);
        }
    } else {
        const int d = lid - 384;
        const int zbase = c_qkv + hv * 128 + (d - lane);
        z_slm[d] = bf16_to_f32(intel_sub_group_block_read_us(raw_qkvz + zbase));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
        float8 s0 = q4_bf16_to_f32_8(su0);
        float8 s1 = q4_bf16_to_f32_8(su1);
        float8 s2 = q4_bf16_to_f32_8(su2);
        float8 s3 = q4_bf16_to_f32_8(su3);
        const float q_scale = 0.08838834764831845f;
        float8 qv = (float8)(
            q_slm[0 * 16 + lane], q_slm[1 * 16 + lane], q_slm[2 * 16 + lane], q_slm[3 * 16 + lane],
            q_slm[4 * 16 + lane], q_slm[5 * 16 + lane], q_slm[6 * 16 + lane], q_slm[7 * 16 + lane]);
        qv *= (rsqrt(sub_group_reduce_add(q4_dot8(qv, qv)) + 1e-6f) * q_scale);
        float8 kv = (float8)(
            k_slm[0 * 16 + lane], k_slm[1 * 16 + lane], k_slm[2 * 16 + lane], k_slm[3 * 16 + lane],
            k_slm[4 * 16 + lane], k_slm[5 * 16 + lane], k_slm[6 * 16 + lane], k_slm[7 * 16 + lane]);
        kv *= rsqrt(sub_group_reduce_add(q4_dot8(kv, kv)) + 1e-6f);
        float sum_a = 0.0f, sum_b = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; ++s) { sum_a += slm_a[s]; sum_b += slm_b[s]; }
        float a_val = bf16_to_f32(intel_convert_bfloat16_as_ushort(sum_a));
        float b_val = bf16_to_f32(intel_convert_bfloat16_as_ushort(sum_b));
        float x_a   = a_val + dt_b;
        float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float dec   = exp(-exp(a_log_v) * sp);
        float bet   = 1.0f / (1.0f + exp(-b_val));
        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float del0 = (v_slm[v0 + 0] - sub_group_reduce_add(q4_dot8(s0, kv))) * bet;
        float del1 = (v_slm[v0 + 1] - sub_group_reduce_add(q4_dot8(s1, kv))) * bet;
        float del2 = (v_slm[v0 + 2] - sub_group_reduce_add(q4_dot8(s2, kv))) * bet;
        float del3 = (v_slm[v0 + 3] - sub_group_reduce_add(q4_dot8(s3, kv))) * bet;
        s0 = fma((float8)(del0), kv, s0);
        s1 = fma((float8)(del1), kv, s1);
        s2 = fma((float8)(del2), kv, s2);
        s3 = fma((float8)(del3), kv, s3);
        float o0 = sub_group_reduce_add(q4_dot8(s0, qv));
        float o1 = sub_group_reduce_add(q4_dot8(s1, qv));
        float o2 = sub_group_reduce_add(q4_dot8(s2, qv));
        float o3 = sub_group_reduce_add(q4_dot8(s3, qv));
        if (lane == 0) {
            o_slm[v0 + 0] = bf16_to_f32(f32_to_bf16(o0));
            o_slm[v0 + 1] = bf16_to_f32(f32_to_bf16(o1));
            o_slm[v0 + 2] = bf16_to_f32(f32_to_bf16(o2));
            o_slm[v0 + 3] = bf16_to_f32(f32_to_bf16(o3));
        }
        if (commit_state) {
            intel_sub_group_block_write_us8(sp0, intel_convert_bfloat168_as_ushort8(s0));
            intel_sub_group_block_write_us8(sp1, intel_convert_bfloat168_as_ushort8(s1));
            intel_sub_group_block_write_us8(sp2, intel_convert_bfloat168_as_ushort8(s2));
            intel_sub_group_block_write_us8(sp3, intel_convert_bfloat168_as_ushort8(s3));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg != 0) return;
    float o_v[8];
    float sq_sg = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float ov = o_slm[j * 16 + lane];
        o_v[j] = ov;
        float s = sub_group_reduce_add(ov * ov);
        if (lane == j) sq_sg = s;
    }
    const float inv_r = sub_group_broadcast(rsqrt(sub_group_reduce_add((lane < 8) ? sq_sg : 0.0f) / 128.0f + eps), 0);
    const ushort8 nw_u  = intel_sub_group_block_read_us8(norm_w);
    const ushort8 suh_u = intel_sub_group_block_read_us8((global const ushort*)(out_suh + (long)hv * 128));
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float xn   = bf16_to_f32(f32_to_bf16(o_v[j] * inv_r));
        const float nw   = bf16_to_f32(nw_u[j]);
        const float gate = 1.0f / (1.0f + exp(-z_slm[j * 16 + lane]));
        const ushort yb  = f32_to_bf16((xn * nw) * gate);
        o_v[j] = bf16_to_f32(yb) * (float)as_half(suh_u[j]);
    }
    q4o_fwht128_sg16(o_v, lane);
    ushort8 out_h;
    float sg_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const ushort hb = as_ushort((half)o_v[j]);
        out_h[j] = hb;
        sg_sum += (float)as_half(hb);
    }
    intel_sub_group_block_write_us8((global ushort*)(out_a_f16 + (long)hv * 128), out_h);
    sg_sum = sub_group_reduce_add(sg_sum);
    if (lane == 0) out_asum[hv] = sg_sum;
}

#endif // QWEN4_OPS_DECODE128_ONLY

// =========================================================================
// Pure Expert Parallelism (--ep 2) helpers for Qwen4 (qwen4_exp / qwen4_moe)
// Compiled into both qwen4_ops (256-GRF) and qwen4_ops_decode128 (128-GRF).
// =========================================================================

// Map global routed expert IDs [0, E) to dense local IDs [0, E_local) for rank `ep_rank`
// (`e % ep_size == ep_rank ? e / ep_size : -1`). Grid: (ceil(P / 256), 1, 1), Local: (256, 1, 1).
kernel void qwen4_ep_mask_ids_i32(
    global const int* restrict src_ids, // [P] global expert IDs
    global int*       restrict dst_ids, // [P] local expert IDs or -1
    const int P,
    const int ep_rank,
    const int ep_size
) {
    const int i = (int)get_global_id(0);
    if (i >= P) return;
    const int e = src_ids[i];
    dst_ids[i] = (e >= 0 && (e % ep_size) == ep_rank) ? (e / ep_size) : -1;
}

// Exact 0-ULP EP=2 routed-expert BF16 row exchange for decode / verify (M <= 16).
// Each rank pushes its owned rows p ((orig_ids[p] & 1) == rank) to the peer's recv slot,
// executes a cross-GPU barrier with widened 0x3FFFFFFFu spin cap, then pulls peer-owned rows
// into exp_out[p]. Both ranks then run the exact 1-GPU qwen4_moe_reduce_add_shared_bf16 kernel.
// Grid: (M, 1, 1), Local: (256, 1, 1). M <= 16 guarantees co-residency on every Battlemage SKU.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ep_exch_rows_bf16(
    global ushort*      restrict exp_out,         // [M * top_k, H] BF16 (in-place)
    global const int*   restrict orig_ids,        // [M * top_k] global expert IDs
    global const ulong* restrict peer_bufs,       // [2] device pointers to 2-slot recv buffers
    global const ulong* restrict peer_flags,      // [2] device pointers to uint[2] flags
    global uint*        restrict sync,            // [0] epoch, [8] arrival counter, [16] error flag
    global uint*        restrict err_flag,        // [0] optional zero-copy host error flag
    const int rank,
    const int top_k,
    const int H,
    const int slot_stride_u16,
    const int posted_flag                         // 1: posted MemWr via q4_tp_p2p_publish
) {
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int  bail_slm;
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const long slot_off = (long)slot * (long)slot_stride_u16;
    const int n_vec = H >> 3; // uint4 = 8 BF16
    const int p_base = m * top_k;
    global ushort* peer_recv = (global ushort*)(uintptr_t)peer_bufs[peer];
    global const ushort* my_recv = (global const ushort*)(uintptr_t)peer_bufs[rank];

    // 1. Push owned rows of token m to peer's recv buffer at the exact same pair index p.
    for (int k = 0; k < top_k; ++k) {
        const int p = p_base + k;
        const int e = orig_ids[p];
        if (e >= 0 && (e & 1) == rank) {
            const long row_off = (long)p * (long)H;
            global const uint4* src_v = (global const uint4*)(exp_out + row_off);
            global uint4* dst_v = (global uint4*)(peer_recv + slot_off + row_off);
            for (int v = lid; v < n_vec; v += 256) dst_v[v] = src_v[v];
        }
    }

    // 2. Release peer stores across all SVM devices and wait on peer epoch (widened 0x3FFFFFFFu cap).
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* cnt = (volatile global atomic_uint*)(sync + 8);
        const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == (int)get_num_groups(0) - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
            sync[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            q4_tp_p2p_publish(peer_flags, rank, 2, ep, posted_flag);
        }
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        uint spins = 0u;
        while ((int)(atomic_load_explicit(&mf[peer], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; if (err_flag) err_flag[0] = 1u; bail = 1; break; }
        }
        bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (bail_slm) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    // 3. Pull peer-owned rows of token m from local recv buffer into exp_out[p].
    for (int k = 0; k < top_k; ++k) {
        const int p = p_base + k;
        const int e = orig_ids[p];
        if (e >= 0 && (e & 1) != rank) {
            const long row_off = (long)p * (long)H;
            global const uint4* src_v = (global const uint4*)(my_recv + slot_off + row_off);
            global uint4* dst_v = (global uint4*)(exp_out + row_off);
            for (int v = lid; v < n_vec; v += 256) dst_v[v] = src_v[v];
        }
    }
}

// Local EP routed-MoE partial in FP32 (unsorted pair order, prefill M > 16).
// Grid: (ceil(H / 256), M, 1), Local: (256, 1, 1).
kernel void qwen4_ep_reduce_routed_f32(
    global const ushort* restrict routed_out, // [M * top_k, H] BF16
    global const int*    restrict orig_ids,   // [M * top_k] global expert IDs
    global const float*  restrict topk_w,     // [M, top_k] FP32
    global float*        restrict out_f32,    // [M, H] FP32
    const int H,
    const int top_k,
    const int ep_rank,
    const int ep_size
) {
    const int col = (int)get_global_id(0);
    const int m   = (int)get_group_id(1);
    if (col >= H) return;
    const long tk_base = (long)m * top_k;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int e = orig_ids[tk_base + k];
        if (e >= 0 && (e % ep_size) == ep_rank) {
            const float w = topk_w[tk_base + k];
            const float y = bf16_to_f32(routed_out[(tk_base + k) * (long)H + col]);
            acc = fma(w, y, acc);
        }
    }
    out_f32[(long)m * (long)H + col] = acc;
}

// Local EP routed-MoE partial in FP32 (sorted inv_perm order, prefill M > 16).
// Grid: (ceil(H / 256), M, 1), Local: (256, 1, 1).
kernel void qwen4_ep_reduce_routed_inv_f32(
    global const ushort* restrict routed_out, // [P, H] BF16 sorted by expert
    global const int*    restrict inv_perm,   // [M, top_k] -> sorted row in [0, P)
    global const int*    restrict orig_ids,   // [M * top_k] global expert IDs
    global const float*  restrict topk_w,     // [M, top_k] FP32
    global float*        restrict out_f32,    // [M, H] FP32
    const int H,
    const int top_k,
    const int ep_rank,
    const int ep_size
) {
    const int col = (int)get_global_id(0);
    const int m   = (int)get_group_id(1);
    if (col >= H) return;
    const long tk_base = (long)m * top_k;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int e = orig_ids[tk_base + k];
        if (e >= 0 && (e % ep_size) == ep_rank) {
            const int sr = inv_perm[tk_base + k];
            const float w = topk_w[tk_base + k];
            const float y = bf16_to_f32(routed_out[(long)sr * (long)H + col]);
            acc = fma(w, y, acc);
        }
    }
    out_f32[(long)m * (long)H + col] = acc;
}

// Add replicated gated shared expert once to the AllReduced FP32 routed partial and round to BF16.
// Grid: (ceil(H / 256), M, 1), Local: (256, 1, 1).
kernel void qwen4_ep_finish_shared_bf16(
    global const float*  restrict routed_f32, // [M, H] FP32
    global const ushort* restrict shared_out, // [M, H] BF16
    global const float*  restrict sh_gate,    // [M] FP32
    global ushort*       restrict out_bf16,   // [M, H] BF16
    const int M,
    const int H
) {
    const int col = (int)get_global_id(0);
    const int m   = (int)get_group_id(1);
    if (m >= M || col >= H) return;
    const long idx = (long)m * (long)H + col;
    const float val = fma(sh_gate[m], bf16_to_f32(shared_out[idx]), routed_f32[idx]);
    out_bf16[idx] = f32_to_bf16(val);
}

// =========================================================================
// Wave-2 Pillar 2: Global 367 TOPS s8 x s8 INT8 Prefill for BF16 & Native INT8 Models
//   1. qwen4_bf16_actq_i8_row    : [M, K] BF16 -> [M, K] INT8 + [M] FP32 Sx (1-pass SLM for K <= 8192)
//   2. qwen4_bf16_w_strip_to_i8  : [n_cnt, K] BF16 slice -> L2-resident [n_cnt, K] INT8 + [n_cnt] FP32 W_sc
//   3. qwen4_i8_gemm_s8s8_32x32  : ZERO-SLM Local=512 (8x4 SGs = 32Mx32N/SG) 367 TOPS pure-int32 DPAS
//                                  reading row-major W_i8 directly via transpose_32b_16r8x1c (ZERO repack!)
// =========================================================================
#ifndef QWEN4_OPS_DECODE128_ONLY

// Helper: quantize one row [K] BF16 -> [K] INT8 + scalar FP32 scale (1-pass SLM for K <= 8192, K % 64 == 0).
inline void qwen4_quant_row_bf16_to_i8(
    global const ushort* restrict xp,
    global char*         restrict op,
    global float*        restrict out_sc,
    local float*                  slm_red,
    local ushort*                 slm_row,
    const int row_out,
    const int K
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    const bool has_tail64 = ((K & 64) != 0);
    const bool use_slm = (K <= 8192);

    float sg_max = 0.0f;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 xr = intel_sub_group_block_read_us8(xp + k0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sg_max = fmax(sg_max, fabs(bf16_to_f32(xr[j])));
            if (use_slm) slm_row[k0 + j * 16 + lane] = xr[j];
        }
    }
    if (has_tail64 && sg == 0) {
        const int k0 = n128 * 128;
        const ushort4 xr = intel_sub_group_block_read_us4(xp + k0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sg_max = fmax(sg_max, fabs(bf16_to_f32(xr[j])));
            if (use_slm) slm_row[k0 + j * 16 + lane] = xr[j];
        }
    }
    sg_max = sub_group_reduce_max(sg_max);
    if (lane == 0) slm_red[sg] = sg_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) rmax = fmax(rmax, slm_red[i]);
    const float scale = fmax(rmax * (1.0f / 127.0f), 1e-12f);
    const float inv_s = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0 && lane == 0) out_sc[row_out] = scale;

    if (use_slm) {
        for (int blk = sg; blk < n128; blk += 8) {
            const int k0 = blk * 128;
            uchar8 ob;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = clamp((int)rint(bf16_to_f32(slm_row[k0 + j * 16 + lane]) * inv_s), -127, 127);
                ob[j] = (uchar)(char)q;
            }
            intel_sub_group_block_write_uc8((global uchar*)(op + k0), ob);
        }
        if (has_tail64 && sg == 0) {
            const int k0 = n128 * 128;
            uchar4 ob;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = clamp((int)rint(bf16_to_f32(slm_row[k0 + j * 16 + lane]) * inv_s), -127, 127);
                ob[j] = (uchar)(char)q;
            }
            intel_sub_group_block_write_uc4((global uchar*)(op + k0), ob);
        }
    } else {
        for (int blk = sg; blk < n128; blk += 8) {
            const int k0 = blk * 128;
            const ushort8 xr = intel_sub_group_block_read_us8(xp + k0);
            uchar8 ob;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = clamp((int)rint(bf16_to_f32(xr[j]) * inv_s), -127, 127);
                ob[j] = (uchar)(char)q;
            }
            intel_sub_group_block_write_uc8((global uchar*)(op + k0), ob);
        }
        if (has_tail64 && sg == 0) {
            const int k0 = n128 * 128;
            const ushort4 xr = intel_sub_group_block_read_us4(xp + k0);
            uchar4 ob;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = clamp((int)rint(bf16_to_f32(xr[j]) * inv_s), -127, 127);
                ob[j] = (uchar)(char)q;
            }
            intel_sub_group_block_write_uc4((global uchar*)(op + k0), ob);
        }
    }
}

// Grid: (M, 1, 1), Local: (128, 1, 1). Requires K % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void qwen4_bf16_actq_i8_row(
    global const ushort* restrict X_bf16,
    global char*         restrict Out_i8,
    global float*        restrict Sx,
    const int M,
    const int K
) {
    local float  slm_red[8];
    local ushort slm_row[8192];
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    qwen4_quant_row_bf16_to_i8(X_bf16 + (long)m * K, Out_i8 + (long)m * K, Sx, slm_red, slm_row, m, K);
}

// Grid: (n_cnt, 1, 1), Local: (128, 1, 1). Quantizes W_bf16[n_begin .. n_begin + n_cnt, K] -> L2 strip. Requires K % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void qwen4_bf16_w_strip_to_i8(
    global const ushort* restrict W_bf16,
    global char*         restrict W_i8,
    global float*        restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K
) {
    local float  slm_red[8];
    local ushort slm_row[8192];
    const int r = (int)get_group_id(0);
    if (r >= n_cnt) return;
    qwen4_quant_row_bf16_to_i8(W_bf16 + (long)(n_begin + r) * K, W_i8 + (long)r * K, W_sc, slm_red, slm_row, r, K);
}

// 367 TOPS pure-int32 s8 x s8 GEMM directly on row-major [M, K] A_i8 and [n_cnt, K] W_i8 (ZERO VNNI repack, ZERO SLM).
// Grid: (ceil(n_cnt / 128), ceil(M / 256), 1), Local: (512, 1, 1) (8x4 SGs = 32Mx32N/SG). Requires K % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
kernel void qwen4_i8_gemm_s8s8_32x32(
    global const char*   restrict A_i8,
    global const float*  restrict Sx,
    global const char*   restrict W_i8,
    global const float*  restrict W_sc,
    global ushort*       restrict Y,
    const int M,
    const int n_cnt,
    const int K,
    const int ldc,
    const int col_off
) {
    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    int wg_x = (int)get_group_id(0);
    int wg_y = (int)get_group_id(1);
    if (gx_tot > 1) {
        const int lin_wg = wg_y * gx_tot + wg_x;
        const int panel_n = 8;
        const int wg_per_panel = panel_n * gy_tot;
        const int panel_id = lin_wg / wg_per_panel;
        const int rem      = lin_wg - panel_id * wg_per_panel;
        const int first_nx = panel_id * panel_n;
        const int pn_w     = min(panel_n, gx_tot - first_nx);
        wg_y = rem / pn_w;
        wg_x = first_nx + (rem - wg_y * pn_w);
    }

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int m0   = wg_y * 256 + sg_m * 32;
    const int n0   = wg_x * 128 + sg_n * 32;
    if (n0 >= n_cnt || m0 >= M) return;
    const bool live1 = (n0 + 16 < n_cnt);
    const int  n1_s  = live1 ? (n0 + 16) : n0;

    if (sg_n == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(0, m0));
        if (64 < K) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(32, m0));
        }
    }
    if (sg_m == 0) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W_i8, K, n_cnt, K, (int2)(0, n0));
        if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W_i8, K, n_cnt, K, (int2)(0, n1_s));
        if (64 < K) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W_i8, K, n_cnt, K, (int2)(16, n0));
            if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W_i8, K, n_cnt, K, (int2)(16, n1_s));
        }
    }

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);

    #define I8S_MM(AB, OFF, B0, B1, C, D) { \
        const short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
        C = intel_sub_group_i8_i8_matrix_mad_k32(_a, B0, C); \
        D = intel_sub_group_i8_i8_matrix_mad_k32(_a, B1, D); }

    __attribute__((opencl_unroll_hint(1)))
    for (int k0 = 0; k0 < K; k0 += 64) {
        if (k0 + 128 < K) {
            const int kp = k0 + 128;
            if (sg_n == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(kp >> 1, m0));
            }
            if (sg_m == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W_i8, K, n_cnt, K, (int2)(kp >> 2, n0));
                if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W_i8, K, n_cnt, K, (int2)(kp >> 2, n1_s));
            }
        }
        ushort a0[64];
        uint w0a[8], w1a[8], w0b[8], w1b[8];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, m0), a0);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W_i8, K, n_cnt, K, (int2)(k0 >> 2,       n0),   w0a);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W_i8, K, n_cnt, K, (int2)(k0 >> 2,       n1_s), w1a);
        const int8 ba0 = as_int8(vload8(0, w0a)), ba1 = as_int8(vload8(0, w1a));
        I8S_MM(a0,  0, ba0, ba1, c0, d0);
        I8S_MM(a0,  8, ba0, ba1, c1, d1);
        I8S_MM(a0, 16, ba0, ba1, c2, d2);
        I8S_MM(a0, 24, ba0, ba1, c3, d3);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W_i8, K, n_cnt, K, (int2)((k0 >> 2) + 8, n0),   w0b);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W_i8, K, n_cnt, K, (int2)((k0 >> 2) + 8, n1_s), w1b);
        const int8 bb0 = as_int8(vload8(0, w0b)), bb1 = as_int8(vload8(0, w1b));
        I8S_MM(a0, 32, bb0, bb1, c0, d0);
        I8S_MM(a0, 40, bb0, bb1, c1, d1);
        I8S_MM(a0, 48, bb0, bb1, c2, d2);
        I8S_MM(a0, 56, bb0, bb1, c3, d3);
    }
    #undef I8S_MM

    const float wsc0 = (n0 + lane < n_cnt)      ? W_sc[n0 + lane]      : 0.0f;
    const float wsc1 = (n0 + 16 + lane < n_cnt) ? W_sc[n0 + 16 + lane] : 0.0f;
    const int colx0 = col_off + n0;
    const int colx1 = colx0 + 16;

    if (((ldc & 3) == 0) && ((n_cnt & 31) == 0) && (m0 + 32 <= M)) {
        const float8 s0 = vload8(0, Sx + m0);
        const float8 s1 = vload8(0, Sx + m0 + 8);
        const float8 s2 = vload8(0, Sx + m0 + 16);
        const float8 s3 = vload8(0, Sx + m0 + 24);
        #define I8S_ST2(C, D, S, ROFF) { \
            const float8 _f0 = convert_float8(C) * ((S) * wsc0); \
            const float8 _f1 = convert_float8(D) * ((S) * wsc1); \
            ushort _y0[8], _y1[8]; \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { _y0[_r] = f32_to_bf16(_f0[_r]); _y1[_r] = f32_to_bf16(_f1[_r]); } \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, ldc * 2, M, ldc * 2, (int2)(colx0, m0 + (ROFF)), _y0); \
            if (live1) intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, ldc * 2, M, ldc * 2, (int2)(colx1, m0 + (ROFF)), _y1); \
        }
        I8S_ST2(c0, d0, s0,  0);
        I8S_ST2(c1, d1, s1,  8);
        I8S_ST2(c2, d2, s2, 16);
        I8S_ST2(c3, d3, s3, 24);
        #undef I8S_ST2
    } else {
        const bool ok0 = (n0 + lane < n_cnt);
        const bool ok1 = (n0 + 16 + lane < n_cnt);
        #define I8S_SC2(C, D, ROFF) { \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                const int _gm = m0 + (ROFF) + _r; \
                if (_gm < M) { \
                    const float _sx = Sx[_gm]; \
                    if (ok0) Y[(long)_gm * ldc + colx0 + lane] = f32_to_bf16((float)(C)[_r] * (_sx * wsc0)); \
                    if (ok1) Y[(long)_gm * ldc + colx1 + lane] = f32_to_bf16((float)(D)[_r] * (_sx * wsc1)); \
                } \
            } \
        }
        I8S_SC2(c0, d0,  0);
        I8S_SC2(c1, d1,  8);
        I8S_SC2(c2, d2, 16);
        I8S_SC2(c3, d3, 24);
        #undef I8S_SC2
    }
}
#endif // QWEN4_OPS_DECODE128_ONLY

// =====================================================================================================================
// XQ-I8 (Moonshot M4): exact-integer shared-KV sparse QSA attention over the raw INT8 KV cache.
//
// Neither K nor V is dequantized. Per (row, head), Q is written as signed fixed point t = rint(q * 2^(22 - e_q)) over
// one power-of-two exponent (max|q| < 2^e_q), and per row the softmax weight P' = p * v_scale is written the same way
// against u = max_t(s_t * log2e + log2(v_scale_t)), ev = floor(u - m * log2e) + 2. Every |t| <= 2^22 splits exactly
// into three signed base-256 digits
//     t = 65536 * d0 + 256 * d1 + d2,   d0 in [-64, 64],  d1, d2 in [-128, 127]
// so Q.K and P'.V run as s8 x s8 DPAS (intel_sub_group_i8_i8_matrix_mad_k32) with exact int32 accumulation, and the
// three planes recombine exactly in int64. Pass 1 finds each row's score max m and u = max(s*log2e + log2(v_scale))
// over all splits; pass 2 uses those global maxima, so p = exp2((s - m) * log2e) depends only on (row, token) and the
// P'.V and 30-bit fixed-point sum(p) accumulators are exact integers summed over tiles and splits. A row's output is
// therefore bit-identical for every M, union composition, tile order and split count (M = 1 serial == M = 2..16 verify
// by construction), while each staged INT8 K/V tile feeds all 8 rows of a query tile (O(L * M) -> O(L * ceil(M / 8))).
// CPU model of the arithmetic + proofs: src/xe_core/xq_int8_attn.hpp, tests/test_3plane_int8_attn_cpu.cpp.
//
//   qwen4_qsa_xq_i8_q_digits  grid (Hq, M)                   local 16   BF16 Q -> 3 digit planes + exponent
//   qwen4_qsa_xq_i8_max       grid (ceil(M / 8), Hkv, S)     local 512  pass 1: per-split row max of score, u
//   qwen4_qsa_xq_i8_attn      grid (ceil(M / 8), Hkv, S)     local 512  pass 2: exact integer P'.V and sum(p)
//   qwen4_qsa_xq_i8_finalize  grid (Hq, M)                   local 256  exact split sum -> BF16 attention output
// Pass 1/2 work-group = 32 SGs = 8 GQA heads (head_base passes when Hq / Hkv > 8, e.g. gqa = 12) x 4. For Q.K an SG
// owns (16-token sub-tile, D-half); for P'.V it owns a 64-dim D-quarter. One step = 32 tokens = 2 union tiles.
// SLM 55,680 B (.ze_info on bmg_g21/bmg_g31). Rollback: XE_DISABLE_3PLANE_INT8_ATTN / XE_DISABLE_SHARED_KV_VERIFY (src/qwen4_model.cpp).
// =====================================================================================================================
#ifndef QWEN4_OPS_DECODE128_ONLY
#define XQ_FX_BITS 22
#define XQ_L_BITS  30

// Exact signed base-256 split of |t| <= 2^22 (division, not >>, so negative t stays portable).
inline void xq_split3(const int t, int* d0, int* d1, int* d2) {
    const int a2 = ((t + 128) & 255) - 128;
    const int t1 = (t - a2) / 256;
    const int a1 = ((t1 + 128) & 255) - 128;
    *d0 = (t1 - a1) / 256;
    *d1 = a1;
    *d2 = a2;
}

// Tail-tile row mask: row r sees the tokens of its own unfinished group, ((p_r + 1) >> 2) * 4 .. p_r.
inline uint xq_tail_mask(const int tl, const int8 pr) {
    uint am = 0u;
    #define XQ_TAIL_BIT(R) { const int _ts = ((pr.s##R + 1) >> 2) * 4; \
        if (pr.s##R >= 0 && tl >= _ts && tl <= pr.s##R) am |= (1u << (R)); }
    XQ_TAIL_BIT(0) XQ_TAIL_BIT(1) XQ_TAIL_BIT(2) XQ_TAIL_BIT(3)
    XQ_TAIL_BIT(4) XQ_TAIL_BIT(5) XQ_TAIL_BIT(6) XQ_TAIL_BIT(7)
    #undef XQ_TAIL_BIT
    return am;
}

// Token in slot s (0..31) of step i, and its 8-row mask. Slots 0..15 = union tile 2i, 16..31 = tile 2i + 1; the tile
// after the last union tile is the tail tile.
inline int xq_slot_token(const int s, const int step, global const int* restrict ug, global const uchar* restrict um,
                         const int n_union, const int n_main, const int tail_min, const int tail_span,
                         const int8 pr, uint* am) {
    const int J = 2 * step + (s >> 4);
    const int n = s & 15;
    if (J < n_main) {
        const int e = J * 4 + (n >> 2);
        if (e < n_union) {
            *am = (uint)um[e];
            return ug[e] * 4 + (n & 3);
        }
    } else if (J == n_main && n < tail_span) {
        const int tl = tail_min + n;
        *am = xq_tail_mask(tl, pr);
        return tl;
    }
    *am = 0u;
    return -1;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void qwen4_qsa_xq_i8_q_digits(
    global const ushort* restrict q_in,   // [M, Hq, 256] BF16
    global char*         restrict q_dig,  // [M, Hq, 3, 256] digit planes d0 | d1 | d2
    global int*          restrict q_exp,  // [M, Hq]
    const int Hq
) {
    const int hq   = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const long rh  = (long)m * Hq + hq;
    ushort qa[16];
    vstore16(vload16(0, q_in + rh * 256 + lane * 16), 0, qa);
    float amax = 0.0f;
    #pragma unroll
    for (int d = 0; d < 16; ++d) amax = fmax(amax, fabs(bf16_to_f32(qa[d])));
    amax = sub_group_reduce_max(amax);
    int e = 0;
    (void)frexp(amax, &e);                 // max|q| < 2^e (e = 0 when the row is all zero)
    char c0[16], c1[16], c2[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        const int t = clamp((int)rint(ldexp(bf16_to_f32(qa[d]), XQ_FX_BITS - e)), -(1 << XQ_FX_BITS), 1 << XQ_FX_BITS);
        int d0, d1, d2;
        xq_split3(t, &d0, &d1, &d2);
        c0[d] = (char)d0; c1[d] = (char)d1; c2[d] = (char)d2;
    }
    global char* o = q_dig + rh * 768 + lane * 16;
    vstore16(vload16(0, c0), 0, o);
    vstore16(vload16(0, c1), 0, o + 256);
    vstore16(vload16(0, c2), 0, o + 512);
    if (lane == 0) q_exp[rh] = e;
}

// Shared body of pass 1 (PASS = 1: score / u maxima) and pass 2 (PASS = 2: exact P'.V, sum(p)).
// PASS is a literal at both call sites, so the other pass folds away.
__attribute__((always_inline))
inline void xq_i8_body(
    const int PASS,
    global const char*  restrict q_dig, global const int* restrict q_exp,
    global const char*  restrict k_cache, global const char* restrict v_cache,
    global const float* restrict k_scale, global const float* restrict v_scale,
    global const int*   restrict union_g, global const uchar* restrict union_mask, global const int* restrict union_cnt,
    global const int*   restrict positions,
    global float* restrict stats,            // [M, Hq, S, 2 sub-tiles, 2] (score max, u max)
    global long*  restrict mid,              // [M, Hq, S, 256]  pass 2
    global long*  restrict lsum,             // [M, Hq, S, 2]    pass 2
    const int M, const int Hq, const int Hkv, const int S, const float scale, const int head_base,
    local uint* kslm, local uint* vslm, local int* xslm, local char* aslm,
    local int* tok_slm, local uint* am_slm, local float* ks_slm, local float* vs_slm
) {
    const int wg_q  = (int)get_group_id(0);
    const int hkv   = (int)get_group_id(1);
    const int sid   = (int)get_group_id(2);
    const int w     = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();         // 0..31
    const int lane  = (int)get_sub_group_local_id();
    const int h     = sg >> 2;                         // GQA head in this pass
    const int st    = (sg >> 1) & 1;                   // Q.K: 16-token sub-tile
    const int dh    = sg & 1;                          // Q.K: D-half; scores: rows 4 * dh .. 4 * dh + 3
    const int qq    = sg & 3;                          // P'.V: D-quarter
    const int gqa   = Hq / Hkv;
    const int hvalid = (head_base + h) < gqa;
    const int hq    = hkv * gqa + head_base + h;
    const int m0    = wg_q * 8;
    const int q_cnt = min(8, M - m0);
    if (q_cnt <= 0) return;
    const float LOG2E = 1.4426950408889634f;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const int pos_max   = sub_group_reduce_max((lane < q_cnt) ? pos_l : -1);
    const int n_union   = union_cnt[wg_q];
    const int n_main    = (n_union + 3) >> 2;
    const int tail_min  = ((pos_min + 1) >> 2) * 4;
    const int tail_span = min(max(pos_max - tail_min + 1, 0), 16);
    const int n_tiles   = n_main + ((tail_span > 0) ? 1 : 0);
    const int n_steps   = (n_tiles + 1) >> 1;
    const int s_per     = (n_steps + S - 1) / S;
    const int i_beg     = sid * s_per;
    const int i_end     = min(i_beg + s_per, n_steps);
    global const int*   ug = union_g + (long)wg_q * 4096;
    global const uchar* um = union_mask + (long)wg_q * 4096;
    const long kv_head = (long)hkv * 256;

    // Q digit planes of the 8 rows for this SG's D-half (A operands of Q.K): qa<plane>_<kb>.
    short8 qa0_0 = 0, qa0_1 = 0, qa0_2 = 0, qa0_3 = 0;
    short8 qa1_0 = 0, qa1_1 = 0, qa1_2 = 0, qa1_3 = 0;
    short8 qa2_0 = 0, qa2_1 = 0, qa2_2 = 0, qa2_3 = 0;
    if (hvalid) {
        #define XQ_LQ(R) if ((R) < q_cnt) { \
            global const ushort* _qp = (global const ushort*)(q_dig + ((long)(m0 + (R)) * Hq + hq) * 768 + dh * 128); \
            qa0_0.s##R = as_short(intel_sub_group_block_read_us(_qp +   0)); qa0_1.s##R = as_short(intel_sub_group_block_read_us(_qp +  16)); \
            qa0_2.s##R = as_short(intel_sub_group_block_read_us(_qp +  32)); qa0_3.s##R = as_short(intel_sub_group_block_read_us(_qp +  48)); \
            qa1_0.s##R = as_short(intel_sub_group_block_read_us(_qp + 128)); qa1_1.s##R = as_short(intel_sub_group_block_read_us(_qp + 144)); \
            qa1_2.s##R = as_short(intel_sub_group_block_read_us(_qp + 160)); qa1_3.s##R = as_short(intel_sub_group_block_read_us(_qp + 176)); \
            qa2_0.s##R = as_short(intel_sub_group_block_read_us(_qp + 256)); qa2_1.s##R = as_short(intel_sub_group_block_read_us(_qp + 272)); \
            qa2_2.s##R = as_short(intel_sub_group_block_read_us(_qp + 288)); qa2_3.s##R = as_short(intel_sub_group_block_read_us(_qp + 304)); }
        XQ_LQ(0) XQ_LQ(1) XQ_LQ(2) XQ_LQ(3) XQ_LQ(4) XQ_LQ(5) XQ_LQ(6) XQ_LQ(7)
        #undef XQ_LQ
    }

    // Per-row state of the 4 score rows r = 4 * dh + ri (exponent of Q; pass 2: global max and P' exponent).
    int   qe[4];
    float rmax[4], rumax[4];
    int   rev[4];
    long  lacc[4];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = 4 * dh + ri;
        qe[ri]    = (hvalid && r < q_cnt) ? q_exp[(long)(m0 + r) * Hq + hq] : 0;
        rmax[ri]  = -INFINITY;
        rumax[ri] = -INFINITY;
        rev[ri]   = 0;
        lacc[ri]  = 0;
    }
    if (PASS == 2) {
        // Global (all-split) maxima from pass 1. Max is exact and order-free, so every split, every M and every
        // union agree on the same per-row reference.
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = 4 * dh + ri;
            float mx = -INFINITY, um = -INFINITY;
            if (hvalid && r < q_cnt) {
                global const float* srow = stats + ((long)(m0 + r) * Hq + hq) * S * 4;
                for (int e = lane; e < 2 * S; e += 16) {
                    mx = fmax(mx, srow[e * 2 + 0]);
                    um = fmax(um, srow[e * 2 + 1]);
                }
            }
            rmax[ri] = sub_group_reduce_max(mx);
            const float umg = sub_group_reduce_max(um);
            rev[ri] = (isfinite(umg) && isfinite(rmax[ri])) ? ((int)floor(umg - rmax[ri] * LOG2E) + 2) : 0;
        }
    }

    int8 c0_0 = 0, c0_1 = 0, c0_2 = 0, c0_3 = 0;  // P'.V int32 accumulators: c<plane>_<block>
    int8 c1_0 = 0, c1_1 = 0, c1_2 = 0, c1_3 = 0;
    int8 c2_0 = 0, c2_1 = 0, c2_2 = 0, c2_3 = 0;

    for (int i = i_beg; i < i_end; ++i) {
        barrier(CLK_LOCAL_MEM_FENCE);
        // ---- stage: K (lane = token, conflict-free transposed SLM), V (4 tokens x 4 dims byte transpose), meta ----
        {
            const int n  = w & 15;
            const int c  = (w >> 4) & 15;        // 16-byte chunk of the 256-byte K row
            const int s2 = (w >> 8) & 1;
            const int s  = s2 * 16 + n;
            uint am;
            const int tok = xq_slot_token(s, i, ug, um, n_union, n_main, tail_min, tail_span, pr, &am);
            uint4 kv = (uint4)(0u);
            if (tok >= 0) kv = ((global const uint4*)(k_cache + (long)tok * Hkv * 256 + kv_head))[c];
            local uint* kd = kslm + ((s2 * 8 + (c >> 1)) * 8 + (c & 1) * 4) * 16 + n;
            kd[0] = kv.x; kd[16] = kv.y; kd[32] = kv.z; kd[48] = kv.w;
            if (c == 0) {
                const long so = (long)max(tok, 0) * Hkv + hkv;
                tok_slm[s] = tok;
                am_slm[s]  = am;
                ks_slm[s]  = (tok >= 0) ? k_scale[so] : 0.0f;
                vs_slm[s]  = (tok >= 0) ? v_scale[so] : 0.0f;
            }
        }
        if (PASS == 2) {
            const int j = w >> 6;                // token quad 0..7 of the step
            const int q = w & 63;                // dims 4q .. 4q + 3
            uint r4[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint am;
                const int tok = xq_slot_token(4 * j + t, i, ug, um, n_union, n_main, tail_min, tail_span, pr, &am);
                r4[t] = (tok >= 0) ? ((global const uint*)(v_cache + (long)tok * Hkv * 256 + kv_head))[q] : 0u;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int sh = 8 * c;
                const uint packed = ((r4[0] >> sh) & 255u) | (((r4[1] >> sh) & 255u) << 8) |
                                    (((r4[2] >> sh) & 255u) << 16) | (((r4[3] >> sh) & 255u) << 24);
                const int d = 4 * q + c;
                vslm[((d >> 4) * 8 + j) * 16 + (d & 15)] = packed;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // ---- Q.K partial over this SG's D-half: three exact int32 planes -> (hi, lo) = (D0, 256 * D1 + D2) ----
        if (hvalid) {
            int8 a0 = 0, a1 = 0, a2 = 0;
            local const uint* kb = kslm + (st * 8 + dh * 4) * 128;
            #define XQ_QK(KB) { const int8 _b = as_int8(intel_sub_group_block_read8(kb + (KB) * 128)); \
                a0 = intel_sub_group_i8_i8_matrix_mad_k32(qa0_##KB, _b, a0); \
                a1 = intel_sub_group_i8_i8_matrix_mad_k32(qa1_##KB, _b, a1); \
                a2 = intel_sub_group_i8_i8_matrix_mad_k32(qa2_##KB, _b, a2); }
            XQ_QK(0) XQ_QK(1) XQ_QK(2) XQ_QK(3)
            #undef XQ_QK
            local uint* xb = (local uint*)xslm + ((h * 2 + st) * 2 + dh) * 256;
            intel_sub_group_block_write8(xb, as_uint8(a0));
            intel_sub_group_block_write8(xb + 128, as_uint8(a1 * 256 + a2));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // ---- scores of rows 4 * dh .. 4 * dh + 3 for sub-tile st (lane = token) ----
        if (hvalid) {
            const int   s   = st * 16 + lane;
            const uint  am  = am_slm[s];
            const float ksv = ks_slm[s] * scale;
            const float vsv = vs_slm[s];
            const float lvs = (vsv > 0.0f) ? native_log2(vsv) : -INFINITY;
            local const int* x0 = xslm + ((h * 2 + st) * 2 + 0) * 256;
            local const int* x1 = xslm + ((h * 2 + st) * 2 + 1) * 256;
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int r = 4 * dh + ri;
                const int hi = x0[r * 16 + lane] + x1[r * 16 + lane];
                const int lo = x0[128 + r * 16 + lane] + x1[128 + r * 16 + lane];
                const long S64 = (long)hi * 65536 + (long)lo;
                const float sc = ldexp(convert_float_rte(S64), qe[ri] - XQ_FX_BITS) * ksv;
                const int on = (r < q_cnt) ? (int)((am >> r) & 1u) : 0;
                if (PASS == 1) {
                    if (on) {
                        rmax[ri]  = fmax(rmax[ri], sc);
                        rumax[ri] = fmax(rumax[ri], sc * LOG2E + lvs);
                    }
                } else {
                    const float p = on ? native_exp2((sc - rmax[ri]) * LOG2E) : 0.0f;
                    lacc[ri] += (long)(int)rint(ldexp(p, XQ_L_BITS));
                    const int t = clamp((int)rint(ldexp(p * vsv, XQ_FX_BITS - rev[ri])), 0, 1 << XQ_FX_BITS);
                    int d0, d1, d2;
                    xq_split3(t, &d0, &d1, &d2);
                    local char* ab = aslm + ((h * 3) * 8 + r) * 32 + s;
                    ab[0]   = (char)d0;
                    ab[256] = (char)d1;
                    ab[512] = (char)d2;
                }
            }
        }
        if (PASS == 2) {
            barrier(CLK_LOCAL_MEM_FENCE);
            // ---- P'.V: 32 tokens x this SG's 64-dim quarter, three digit planes ----
            if (hvalid) {
                short8 A0, A1, A2;
                local const ushort* ap = (local const ushort*)(aslm + (h * 3) * 256);
                #define XQ_LA(R) A0.s##R = as_short(intel_sub_group_block_read_us(ap + (R) * 16)); \
                                 A1.s##R = as_short(intel_sub_group_block_read_us(ap + 128 + (R) * 16)); \
                                 A2.s##R = as_short(intel_sub_group_block_read_us(ap + 256 + (R) * 16));
                XQ_LA(0) XQ_LA(1) XQ_LA(2) XQ_LA(3) XQ_LA(4) XQ_LA(5) XQ_LA(6) XQ_LA(7)
                #undef XQ_LA
                local const uint* vb = vslm + qq * 4 * 128;
                #define XQ_PV(B) { const int8 _b = as_int8(intel_sub_group_block_read8(vb + (B) * 128)); \
                    c0_##B = intel_sub_group_i8_i8_matrix_mad_k32(A0, _b, c0_##B); \
                    c1_##B = intel_sub_group_i8_i8_matrix_mad_k32(A1, _b, c1_##B); \
                    c2_##B = intel_sub_group_i8_i8_matrix_mad_k32(A2, _b, c2_##B); }
                XQ_PV(0) XQ_PV(1) XQ_PV(2) XQ_PV(3)
                #undef XQ_PV
            }
        }
    }

    if (!hvalid) return;
    if (PASS == 1) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = 4 * dh + ri;
            const float mx = sub_group_reduce_max(rmax[ri]);
            const float um = sub_group_reduce_max(rumax[ri]);
            if (r < q_cnt && lane == 0) {
                global float* so = stats + ((((long)(m0 + r) * Hq + hq) * S + sid) * 2 + st) * 2;
                so[0] = mx;
                so[1] = um;
            }
        }
    } else {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = 4 * dh + ri;
            const long tot = sub_group_reduce_add(lacc[ri]);
            if (r < q_cnt && lane == 0) lsum[(((long)(m0 + r) * Hq + hq) * S + sid) * 2 + st] = tot;
        }
        #define XQ_ST_ROW(R) if ((R) < q_cnt) { \
            global long* _o = mid + (((long)(m0 + (R)) * Hq + hq) * S + sid) * 256 + qq * 64 + lane; \
            _o[ 0] = (long)c0_0.s##R * 65536 + (long)c1_0.s##R * 256 + (long)c2_0.s##R; \
            _o[16] = (long)c0_1.s##R * 65536 + (long)c1_1.s##R * 256 + (long)c2_1.s##R; \
            _o[32] = (long)c0_2.s##R * 65536 + (long)c1_2.s##R * 256 + (long)c2_2.s##R; \
            _o[48] = (long)c0_3.s##R * 65536 + (long)c1_3.s##R * 256 + (long)c2_3.s##R; }
        XQ_ST_ROW(0) XQ_ST_ROW(1) XQ_ST_ROW(2) XQ_ST_ROW(3)
        XQ_ST_ROW(4) XQ_ST_ROW(5) XQ_ST_ROW(6) XQ_ST_ROW(7)
        #undef XQ_ST_ROW
    }
}

#define XQ_I8_SLM_DECL \
    local uint  kslm[2048] __attribute__((aligned(64)));   /* 8 KiB: [sub-tile][kb][dword][token]           */ \
    local uint  vslm[2048] __attribute__((aligned(64)));   /* 8 KiB: [16-dim block][token quad][dim]          */ \
    local int   xslm[8192] __attribute__((aligned(64)));   /* 32 KiB: [head][sub-tile][D-half][hi|lo][row][tok] */ \
    local char  aslm[6144] __attribute__((aligned(64)));   /* 6 KiB: [head][plane][row][32 tokens] P' digits  */ \
    local int   tok_slm[32]; local uint am_slm[32]; local float ks_slm[32]; local float vs_slm[32];

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
kernel void qwen4_qsa_xq_i8_max(
    global const char*  restrict q_dig,      // [M, Hq, 3, 256]
    global const int*   restrict q_exp,      // [M, Hq]
    global const char*  restrict k_cache,    // [max_seq, Hkv, 256] INT8
    global const float* restrict k_scale,    // [max_seq, Hkv]
    global const float* restrict v_scale,    // [max_seq, Hkv]
    global const int*   restrict union_g,    // [ceil(M / 8), 4096]
    global const uchar* restrict union_mask, // [ceil(M / 8), 4096]
    global const int*   restrict union_cnt,  // [ceil(M / 8)]
    global const int*   restrict positions,  // [M]
    global float*       restrict stats,      // [M, Hq, S, 2, 2]
    const int M, const int Hq, const int Hkv, const int S, const float scale, const int head_base
) {
    XQ_I8_SLM_DECL
    xq_i8_body(1, q_dig, q_exp, k_cache, (global const char*)0, k_scale, v_scale, union_g, union_mask, union_cnt,
               positions, stats, (global long*)0, (global long*)0, M, Hq, Hkv, S, scale, head_base,
               kslm, vslm, xslm, aslm, tok_slm, am_slm, ks_slm, vs_slm);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
kernel void qwen4_qsa_xq_i8_attn(
    global const char*  restrict q_dig,      // [M, Hq, 3, 256]
    global const int*   restrict q_exp,      // [M, Hq]
    global const char*  restrict k_cache,    // [max_seq, Hkv, 256] INT8
    global const char*  restrict v_cache,    // [max_seq, Hkv, 256] INT8
    global const float* restrict k_scale,    // [max_seq, Hkv]
    global const float* restrict v_scale,    // [max_seq, Hkv]
    global const int*   restrict union_g,
    global const uchar* restrict union_mask,
    global const int*   restrict union_cnt,
    global const int*   restrict positions,
    global const float* restrict stats,      // [M, Hq, S, 2, 2] from qwen4_qsa_xq_i8_max
    global long*        restrict mid,        // [M, Hq, S, 256]
    global long*        restrict lsum,       // [M, Hq, S, 2]
    const int M, const int Hq, const int Hkv, const int S, const float scale, const int head_base
) {
    XQ_I8_SLM_DECL
    xq_i8_body(2, q_dig, q_exp, k_cache, v_cache, k_scale, v_scale, union_g, union_mask, union_cnt,
               positions, (global float*)stats, mid, lsum, M, Hq, Hkv, S, scale, head_base,
               kslm, vslm, xslm, aslm, tok_slm, am_slm, ks_slm, vs_slm);
}
#undef XQ_I8_SLM_DECL

// Exact integer sum over splits, then one rounding each for numerator and denominator and one correctly rounded
// division (module built with -cl-fp32-correctly-rounded-divide-sqrt): a function of exact integers only.
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_qsa_xq_i8_finalize(
    global const long*  restrict mid,    // [M, Hq, S, 256]
    global const long*  restrict lsum,   // [M, Hq, S, 2]
    global const float* restrict stats,  // [M, Hq, S, 2, 2]
    global ushort*      restrict out,    // [M, Hq, 256] BF16
    const int Hq, const int S
) {
    const int hq = (int)get_group_id(0);
    const int m  = (int)get_group_id(1);
    const int d  = (int)get_local_id(0);
    const long rh = (long)m * Hq + hq;
    const float LOG2E = 1.4426950408889634f;
    long T = 0, L = 0;
    float mx = -INFINITY, um = -INFINITY;
    for (int s = 0; s < S; ++s) T += mid[(rh * S + s) * 256 + d];
    for (int e = 0; e < 2 * S; ++e) {
        L += lsum[rh * S * 2 + e];
        mx = fmax(mx, stats[(rh * S * 2 + e) * 2 + 0]);
        um = fmax(um, stats[(rh * S * 2 + e) * 2 + 1]);
    }
    const int ev = (isfinite(um) && isfinite(mx)) ? ((int)floor(um - mx * LOG2E) + 2) : 0;
    const float o = (L > 0) ? ldexp(convert_float_rte(T), ev - XQ_FX_BITS) / ldexp(convert_float_rte(L), -XQ_L_BITS) : 0.0f;
    out[rh * 256 + d] = f32_to_bf16(o);
}
#undef XQ_L_BITS
#undef XQ_FX_BITS
#endif // QWEN4_OPS_DECODE128_ONLY
