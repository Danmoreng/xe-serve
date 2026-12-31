// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// @parity-family: inkling2_decode_verify

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "xe2_common.h"
// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"

// ============================================================================
// Inkling-2-Mini Native Xe2 (bmg_g31) OpenCL Kernels — Phase I-0
// Zero LUTs, exact NVFP4 E2M1 + E4M3 & MXFP8 bit-rebias codecs, 0-spill gate
// ============================================================================

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}

inline ushort f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}

inline float bf16_round(float f) {
    return bf16_to_f32(f32_to_bf16(f));
}

inline float f16_e2m1(uint code) {
    ushort bits = (ushort)(((code & 7u) << 9) | ((code & 8u) << 12));
    return convert_float(as_half(bits));
}

inline float f16_e4m3(uint code) {
    ushort bits = (ushort)(((code & 0x7Fu) << 7) | ((code & 0x80u) << 8));
    return convert_float(as_half(bits));
}


inline float8 unpack_e2m1_8(uint w) {
    ushort8 c = (ushort8)(
        (ushort)( w        & 0xFu), (ushort)((w >>  4) & 0xFu),
        (ushort)((w >>  8) & 0xFu), (ushort)((w >> 12) & 0xFu),
        (ushort)((w >> 16) & 0xFu), (ushort)((w >> 20) & 0xFu),
        (ushort)((w >> 24) & 0xFu), (ushort)((w >> 28) & 0xFu));
    ushort8 bits = ((c & (ushort8)7u) << (ushort8)9) | ((c & (ushort8)8u) << (ushort8)12);
    return convert_float8(as_half8(bits));
}

// 8 e2m1 nibbles -> 4 half2 bit pairs (value * 2^-14, as f16_e2m1), two nibbles per 32-bit op.
// Pair i holds nibbles (i, i + 4) of x.
inline uint4 ink2_e2m1_pairs(uint x) {
    return (uint4)(((x << 9) & 0x0E000E00u) | ((x << 12) & 0x80008000u),
                   ((x << 5) & 0x0E000E00u) | ((x << 8) & 0x80008000u),
                   ((x << 1) & 0x0E000E00u) | ((x << 4) & 0x80008000u),
                   ((x >> 3) & 0x0E000E00u) | ( x       & 0x80008000u));
}

// 16 e2m1 weights (uint2) -> floats in pair order: w.s(2p) / w.s(2p+1) = nibbles (p, p + 4) of pk.x for
// p < 4, of pk.y for p >= 4 (value * 2^-14, as f16_e2m1).
inline float16 ink2_e2m1_dec16(uint2 pk) {
    uint4 p0 = ink2_e2m1_pairs(pk.x), p1 = ink2_e2m1_pairs(pk.y);
    return (float16)(convert_float2(as_half2(p0.x)), convert_float2(as_half2(p0.y)),
                     convert_float2(as_half2(p0.z)), convert_float2(as_half2(p0.w)),
                     convert_float2(as_half2(p1.x)), convert_float2(as_half2(p1.y)),
                     convert_float2(as_half2(p1.z)), convert_float2(as_half2(p1.w)));
}

// sum_k w[k] * x[k] over 16 weights from ink2_e2m1_dec16 (xa = k 0..7, xb = k 8..15). One fixed order:
// every decode / verify NVFP4 GEMV (M = 1 and the grouped M = 2..16 kernels) uses it (ADR-005).
inline float ink2_dot16w(float16 w, float8 xa, float8 xb) {
    float d0 = w.s0 * xa.s0, d1 = w.s1 * xa.s4;
    d0 = fma(w.s2, xa.s1, d0); d1 = fma(w.s3, xa.s5, d1);
    d0 = fma(w.s4, xa.s2, d0); d1 = fma(w.s5, xa.s6, d1);
    d0 = fma(w.s6, xa.s3, d0); d1 = fma(w.s7, xa.s7, d1);
    d0 = fma(w.s8, xb.s0, d0); d1 = fma(w.s9, xb.s4, d1);
    d0 = fma(w.sa, xb.s1, d0); d1 = fma(w.sb, xb.s5, d1);
    d0 = fma(w.sc, xb.s2, d0); d1 = fma(w.sd, xb.s6, d1);
    d0 = fma(w.se, xb.s3, d0); d1 = fma(w.sf, xb.s7, d1);
    return d0 + d1;
}

inline float ink2_e2m1_dot16(uint2 pk, float8 xa, float8 xb) {
    return ink2_dot16w(ink2_e2m1_dec16(pk), xa, xb);
}

inline float8 unpack_e4m3_8(uint2 w) { return convert_float8(xe2_e4m3_u32x2_to_h8(w.x, w.y)); }

inline float8 unpack_bf16_8(uint4 v) {
    uint8 u = (uint8)(
        (v.x & 0xFFFFu) << 16, v.x & 0xFFFF0000u,
        (v.y & 0xFFFFu) << 16, v.y & 0xFFFF0000u,
        (v.z & 0xFFFFu) << 16, v.z & 0xFFFF0000u,
        (v.w & 0xFFFFu) << 16, v.w & 0xFFFF0000u);
    return as_float8(u);
}

inline float dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}

inline float mxfp8_scale(uint code) {
    return as_float((code + 8u) << 23);
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softcap_f32(float x, float cap) {
    return cap * tanh(x / cap);
}

inline float swiglu_softcap(float gate, float up, float gate_cap, float up_cap) {
    return (softcap_f32(gate, gate_cap) * sigmoid_f32(gate)) * softcap_f32(up, up_cap);
}

inline float log_scaling_tau(int pos) {
    float ratio = fmax((float)(pos + 1) * (1.0f / 8192.0f), 1.0f);
    return 1.0f + 0.1f * log(ratio);
}

// ============================================================================
// 1. Embed gather + RMSNorm (D = 2304, 256 threads/WG, 9 elems/thread)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_embed_norm(
    __global const int*    tok_ids,
    __global const ushort* embed_w,
    __global const ushort* norm_w,
    __global ushort*       out,
    const int D,
    const float eps
) {
    int m = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int tok = tok_ids[m];
    __global const ushort* row = embed_w + (long)tok * D;

    float v[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int idx = lid + i * 256;
        float x = (idx < D) ? bf16_to_f32(row[idx]) : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
    }
    sq = sub_group_reduce_add(sq);
    __local float s_sum[16];
    if (lane == 0) s_sum[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = (lid < 16) ? s_sum[lid] : 0.0f;
    if (sg == 0) {
        tot = sub_group_reduce_add(tot);
        if (lane == 0) s_sum[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float rstd = s_sum[0];

    __global ushort* dst = out + (long)m * D;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int idx = lid + i * 256;
        if (idx < D) {
            float w = bf16_to_f32(norm_w[idx]);
            dst[idx] = f32_to_bf16((v[i] * rstd) * w);
        }
    }
}

// ============================================================================
// 2. RMSNorm (D = 2304, 256 threads/WG)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_rms_norm(
    __global const ushort* x_in,
    __global const ushort* norm_w,
    __global ushort*       out,
    const int D,
    const float eps
) {
    int m = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    __global const ushort* row = x_in + (long)m * D;

    float v[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int idx = lid + i * 256;
        float x = (idx < D) ? bf16_to_f32(row[idx]) : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
    }
    sq = sub_group_reduce_add(sq);
    __local float s_sum[16];
    if (lane == 0) s_sum[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = (lid < 16) ? s_sum[lid] : 0.0f;
    if (sg == 0) {
        tot = sub_group_reduce_add(tot);
        if (lane == 0) s_sum[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float rstd = s_sum[0];

    __global ushort* dst = out + (long)m * D;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int idx = lid + i * 256;
        if (idx < D) {
            float w = bf16_to_f32(norm_w[idx]);
            dst[idx] = f32_to_bf16((v[i] * rstd) * w);
        }
    }
}

// ============================================================================
// 3. Block AttnRes Mix + optional RMSNorm (N_STACK <= 4, D = 2304)
// Grid: (Q, M) WGs of 256 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_attn_res(
    __global const ushort* stack,      // [N_STACK, stack_stride_s] (elements)
    __global const ushort* last_src,   // [M, D]
    __global const ushort* addend,     // [M, D] or dummy
    __global const float*  queries,    // [Q, D] pre-scaled by D^-0.5
    __global const ushort* norm_w,     // [Q, D] or dummy
    __global ushort*       out_bf16,   // [Q, M, D] used if apply_norm != 0
    __global float*        out_fp32,   // [Q, M, D] used if apply_norm == 0
    const long stack_stride_s,
    const int M,
    const int D,
    const int n_stack,
    const int has_addend,
    const int normalize_values,
    const int apply_norm,
    const float eps
) {
    int q_idx = get_group_id(0);
    int m = get_group_id(1);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    __local float s_sq[16];
    __local float s_dot[16];
    __local float s_logits[8];
    __local float s_inv_rms[8];
    __local float s_probs[8];

    __global const float* q_ptr = queries + (long)q_idx * D;
    float qv[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int idx = lid + i * 256;
        qv[i] = (idx < D) ? q_ptr[idx] : 0.0f;
    }

    int n_src = n_stack + 1;
    long row_off = (long)m * D;
    __local float s_arx_sq[6][16];
    __local float s_arx_dot[6][16];

    // All sources (n_src <= 6) are loaded once into registers and reduced behind one barrier (the former
    // per-source loop waited on two barriers and reloaded each row for the mix). Same arithmetic order.
    float xs[6][9];
    #pragma unroll
    for (int n = 0; n < 6; ++n) {
        if (n < n_src) {
            float sq = 0.0f;
            float dt = 0.0f;
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                int idx = lid + i * 256;
                float x = 0.0f;
                if (idx < D) {
                    if (n < n_stack) {
                        x = bf16_to_f32(stack[(long)n * stack_stride_s + row_off + idx]);
                    } else {
                        x = bf16_to_f32(last_src[row_off + idx]);
                        if (has_addend) x += bf16_to_f32(addend[row_off + idx]);
                    }
                }
                xs[n][i] = x;
                sq = fma(x, x, sq);
                dt = fma(qv[i], x, dt);
            }
            sq = sub_group_reduce_add(sq);
            dt = sub_group_reduce_add(dt);
            if (lane == 0) {
                s_arx_sq[n][sg] = sq;
                s_arx_dot[n][sg] = dt;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        for (int n = 0; n < n_src; ++n) {
            float t_sq = sub_group_reduce_add(s_arx_sq[n][lane]);
            float t_dt = sub_group_reduce_add(s_arx_dot[n][lane]);
            if (lane == 0) {
                float rstd = rsqrt(fma(t_sq, 1.0f / (float)D, eps));
                s_inv_rms[n] = rstd;
                s_logits[n] = t_dt * rstd;
            }
        }
        if (lane == 0) {
            float mx = s_logits[0];
            for (int n = 1; n < n_src; ++n) mx = fmax(mx, s_logits[n]);
            float psum = 0.0f;
            for (int n = 0; n < n_src; ++n) {
                float p = exp(s_logits[n] - mx);
                s_probs[n] = p;
                psum += p;
            }
            float inv_sum = 1.0f / psum;
            for (int n = 0; n < n_src; ++n) {
                float w = s_probs[n] * inv_sum;
                if (normalize_values) w *= s_inv_rms[n];
                s_probs[n] = w;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) acc[i] = 0.0f;
    #pragma unroll
    for (int n = 0; n < 6; ++n) {
        if (n < n_src) {
            float w = s_probs[n];
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                int idx = lid + i * 256;
                if (idx < D) acc[i] = fma(w, xs[n][i], acc[i]);
            }
        }
    }

    long out_off = ((long)q_idx * M + m) * D;
    if (apply_norm) {
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 9; ++i) sq = fma(acc[i], acc[i], sq);
        sq = sub_group_reduce_add(sq);
        if (lane == 0) s_sq[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float tot = sub_group_reduce_add(s_sq[lane]);
            if (lane == 0) s_sq[0] = rsqrt(tot / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float rstd = s_sq[0];
        __global const ushort* nw = norm_w + (long)q_idx * D;
        __global ushort* dst = out_bf16 + out_off;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int idx = lid + i * 256;
            if (idx < D) {
                dst[idx] = f32_to_bf16((acc[i] * rstd) * bf16_to_f32(nw[idx]));
            }
        }
    } else {
        __global float* dst = out_fp32 + out_off;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int idx = lid + i * 256;
            if (idx < D) dst[idx] = acc[i];
        }
    }
}

// ============================================================================
// 4. Loop Message Controller: pair_rms_norm & blend_rms_norm
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_pair_rms_norm(
    __global const float* dest,     // [S_dest, M, D]
    __global const float* msg,      // [S, M, D]
    __global ushort*      out,      // [S, M, 2*D]
    const long dest_stride_s,       // 0 for broadcast, or M*D
    const int M,
    const int D,
    const float eps
) {
    int s = get_group_id(0);
    int m = get_group_id(1);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    __global const float* dp = dest + (long)s * dest_stride_s + (long)m * D;
    __global const float* mp = msg + ((long)s * M + m) * D;

    float dv[9], mv[9];
    float dsq = 0.0f, msq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int idx = lid + i * 256;
        float d = (idx < D) ? dp[idx] : 0.0f;
        float g = (idx < D) ? mp[idx] : 0.0f;
        dv[i] = d; mv[i] = g;
        dsq = fma(d, d, dsq);
        msq = fma(g, g, msq);
    }
    dsq = sub_group_reduce_add(dsq);
    msq = sub_group_reduce_add(msq);
    __local float sd[16], sm[16];
    if (lane == 0) { sd[sg] = dsq; sm[sg] = msq; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float td = sub_group_reduce_add(sd[lane]);
        float tm = sub_group_reduce_add(sm[lane]);
        if (lane == 0) {
            sd[0] = rsqrt(td / (float)D + eps);
            sm[0] = rsqrt(tm / (float)D + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float dr = sd[0], mr = sm[0];
    __global ushort* dst = out + ((long)s * M + m) * (2 * D);
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int idx = lid + i * 256;
        if (idx < D) {
            dst[idx]     = f32_to_bf16(dv[i] * dr);
            dst[D + idx] = f32_to_bf16(mv[i] * mr);
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_blend_rms_norm(
    __global const float*  dest,
    __global const float*  msg,
    __global const float*  gain_forget, // [S, M, 2*D]
    __global const ushort* norm_w,      // [S_w, D]
    __global ushort*       out,         // [S, M, D]
    const long dest_stride_s,
    const long norm_stride_s,           // 0 for broadcast, or D
    const int M,
    const int D,
    const float eps
) {
    int s = get_group_id(0);
    int m = get_group_id(1);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    long row = (long)s * M + m;
    __global const float* dp = dest + (long)s * dest_stride_s + (long)m * D;
    __global const float* mp = msg + row * D;
    __global const float* gf = gain_forget + row * (2 * D);

    float xv[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int idx = lid + i * 256;
        float x = 0.0f;
        if (idx < D) {
            float d = dp[idx];
            float g = mp[idx];
            float gain = tanh(gf[idx]);
            float forg = tanh(gf[D + idx]);
            x = (1.0f - forg) * d + gain * g;
        }
        xv[i] = x;
        sq = fma(x, x, sq);
    }
    sq = sub_group_reduce_add(sq);
    __local float s_sum[16];
    if (lane == 0) s_sum[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tot = sub_group_reduce_add(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float rstd = s_sum[0];

    __global const ushort* nw = norm_w + (long)s * norm_stride_s;
    __global ushort* dst = out + row * D;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int idx = lid + i * 256;
        if (idx < D) {
            dst[idx] = f32_to_bf16((xv[i] * rstd) * bf16_to_f32(nw[idx]));
        }
    }
}

#ifndef INKLING2_DECODE128_ONLY
// ============================================================================
// 5. BF16 GEMV (batched M <= 8 per WG, K multiple of 128, uint4 coalesced)
// Grid: (ceil(N / 4), ceil(M / 8)) WGs of 64 threads (4 subgroups = 4 rows)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_bf16_gemv_bf16(
    __global const ushort* X,  // [M, K]
    __global const ushort* W,  // [N, K]
    __global ushort*       Y,  // [M, N]
    const int M,
    const int N,
    const int K
) {
    int wg_n = get_group_id(0);
    int m_base = get_group_id(1) * 8;
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int n = wg_n * 4 + sg;
    if (n >= N) return;

    int mb = min(8, M - m_base);
    __global const uint4* wrow = (__global const uint4*)(W + (long)n * K);
    int k_steps = K >> 7; // K / 128
    if (mb == 1) {
        __global const uint4* xrow = (__global const uint4*)(X + (long)m_base * K);
        float a = 0.0f;
        for (int s = 0; s < k_steps; ++s) {
            int v_idx = s * 16 + lane;
            uint4 wv = wrow[v_idx];
            uint4 xv = xrow[v_idx];
            a = fma(bf16_to_f32((ushort)(xv.x & 0xFFFFu)), bf16_to_f32((ushort)(wv.x & 0xFFFFu)), a);
            a = fma(bf16_to_f32((ushort)(xv.x >> 16)),     bf16_to_f32((ushort)(wv.x >> 16)),     a);
            a = fma(bf16_to_f32((ushort)(xv.y & 0xFFFFu)), bf16_to_f32((ushort)(wv.y & 0xFFFFu)), a);
            a = fma(bf16_to_f32((ushort)(xv.y >> 16)),     bf16_to_f32((ushort)(wv.y >> 16)),     a);
            a = fma(bf16_to_f32((ushort)(xv.z & 0xFFFFu)), bf16_to_f32((ushort)(wv.z & 0xFFFFu)), a);
            a = fma(bf16_to_f32((ushort)(xv.z >> 16)),     bf16_to_f32((ushort)(wv.z >> 16)),     a);
            a = fma(bf16_to_f32((ushort)(xv.w & 0xFFFFu)), bf16_to_f32((ushort)(wv.w & 0xFFFFu)), a);
            a = fma(bf16_to_f32((ushort)(xv.w >> 16)),     bf16_to_f32((ushort)(wv.w >> 16)),     a);
        }
        float sum = sub_group_reduce_add(a);
        if (lane == 0) Y[(long)m_base * N + n] = f32_to_bf16(sum);
        return;
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < k_steps; ++s) {
        int v_idx = s * 16 + lane;
        uint4 wv = wrow[v_idx];
        float w0 = bf16_to_f32((ushort)(wv.x & 0xFFFFu));
        float w1 = bf16_to_f32((ushort)(wv.x >> 16));
        float w2 = bf16_to_f32((ushort)(wv.y & 0xFFFFu));
        float w3 = bf16_to_f32((ushort)(wv.y >> 16));
        float w4 = bf16_to_f32((ushort)(wv.z & 0xFFFFu));
        float w5 = bf16_to_f32((ushort)(wv.z >> 16));
        float w6 = bf16_to_f32((ushort)(wv.w & 0xFFFFu));
        float w7 = bf16_to_f32((ushort)(wv.w >> 16));
        for (int mi = 0; mi < mb; ++mi) {
            __global const uint4* xrow = (__global const uint4*)(X + (long)(m_base + mi) * K);
            uint4 xv = xrow[v_idx];
            float a = acc[mi];
            a = fma(bf16_to_f32((ushort)(xv.x & 0xFFFFu)), w0, a);
            a = fma(bf16_to_f32((ushort)(xv.x >> 16)),     w1, a);
            a = fma(bf16_to_f32((ushort)(xv.y & 0xFFFFu)), w2, a);
            a = fma(bf16_to_f32((ushort)(xv.y >> 16)),     w3, a);
            a = fma(bf16_to_f32((ushort)(xv.z & 0xFFFFu)), w4, a);
            a = fma(bf16_to_f32((ushort)(xv.z >> 16)),     w5, a);
            a = fma(bf16_to_f32((ushort)(xv.w & 0xFFFFu)), w6, a);
            a = fma(bf16_to_f32((ushort)(xv.w >> 16)),     w7, a);
            acc[mi] = a;
        }
    }
    for (int mi = 0; mi < mb; ++mi) {
        float sum = sub_group_reduce_add(acc[mi]);
        if (lane == 0) Y[(long)(m_base + mi) * N + n] = f32_to_bf16(sum);
    }
}

#endif // INKLING2_DECODE128_ONLY
// ============================================================================
// 6. BF16 GEMV -> FP32 (for router logits & lm_head with optional softcap)
// Grid: (ceil(N / 4), ceil(M / 8)) WGs of 64 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_bf16_gemv_f32(
    __global const ushort* X,
    __global const ushort* W,
    __global float*        Y,
    const int M,
    const int N,
    const int K,
    const float softcap
) {
    int wg_n = get_group_id(0);
    int m_base = get_group_id(1) * 8;
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int n = wg_n * 4 + sg;
    if (n >= N) return;

    int mb = min(8, M - m_base);
    __global const uint4* wrow = (__global const uint4*)(W + (long)n * K);
    int k_steps = K >> 7;
    if (mb == 1) {
        __global const uint4* xrow = (__global const uint4*)(X + (long)m_base * K);
        float a = 0.0f;
        for (int s = 0; s < k_steps; ++s) {
            int v_idx = s * 16 + lane;
            uint4 wv = wrow[v_idx];
            uint4 xv = xrow[v_idx];
            a = fma(bf16_to_f32((ushort)(xv.x & 0xFFFFu)), bf16_to_f32((ushort)(wv.x & 0xFFFFu)), a);
            a = fma(bf16_to_f32((ushort)(xv.x >> 16)),     bf16_to_f32((ushort)(wv.x >> 16)),     a);
            a = fma(bf16_to_f32((ushort)(xv.y & 0xFFFFu)), bf16_to_f32((ushort)(wv.y & 0xFFFFu)), a);
            a = fma(bf16_to_f32((ushort)(xv.y >> 16)),     bf16_to_f32((ushort)(wv.y >> 16)),     a);
            a = fma(bf16_to_f32((ushort)(xv.z & 0xFFFFu)), bf16_to_f32((ushort)(wv.z & 0xFFFFu)), a);
            a = fma(bf16_to_f32((ushort)(xv.z >> 16)),     bf16_to_f32((ushort)(wv.z >> 16)),     a);
            a = fma(bf16_to_f32((ushort)(xv.w & 0xFFFFu)), bf16_to_f32((ushort)(wv.w & 0xFFFFu)), a);
            a = fma(bf16_to_f32((ushort)(xv.w >> 16)),     bf16_to_f32((ushort)(wv.w >> 16)),     a);
        }
        float sum = sub_group_reduce_add(a);
        if (lane == 0) {
            if (softcap > 0.0f) sum = softcap * tanh(sum / softcap);
            Y[(long)m_base * N + n] = sum;
        }
        return;
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < k_steps; ++s) {
        int v_idx = s * 16 + lane;
        uint4 wv = wrow[v_idx];
        float w0 = bf16_to_f32((ushort)(wv.x & 0xFFFFu));
        float w1 = bf16_to_f32((ushort)(wv.x >> 16));
        float w2 = bf16_to_f32((ushort)(wv.y & 0xFFFFu));
        float w3 = bf16_to_f32((ushort)(wv.y >> 16));
        float w4 = bf16_to_f32((ushort)(wv.z & 0xFFFFu));
        float w5 = bf16_to_f32((ushort)(wv.z >> 16));
        float w6 = bf16_to_f32((ushort)(wv.w & 0xFFFFu));
        float w7 = bf16_to_f32((ushort)(wv.w >> 16));
        for (int mi = 0; mi < mb; ++mi) {
            __global const uint4* xrow = (__global const uint4*)(X + (long)(m_base + mi) * K);
            uint4 xv = xrow[v_idx];
            float a = acc[mi];
            a = fma(bf16_to_f32((ushort)(xv.x & 0xFFFFu)), w0, a);
            a = fma(bf16_to_f32((ushort)(xv.x >> 16)),     w1, a);
            a = fma(bf16_to_f32((ushort)(xv.y & 0xFFFFu)), w2, a);
            a = fma(bf16_to_f32((ushort)(xv.y >> 16)),     w3, a);
            a = fma(bf16_to_f32((ushort)(xv.z & 0xFFFFu)), w4, a);
            a = fma(bf16_to_f32((ushort)(xv.z >> 16)),     w5, a);
            a = fma(bf16_to_f32((ushort)(xv.w & 0xFFFFu)), w6, a);
            a = fma(bf16_to_f32((ushort)(xv.w >> 16)),     w7, a);
            acc[mi] = a;
        }
    }
    for (int mi = 0; mi < mb; ++mi) {
        float sum = sub_group_reduce_add(acc[mi]);
        if (lane == 0) {
            if (softcap > 0.0f) sum = softcap * tanh(sum / softcap);
            Y[(long)(m_base + mi) * N + n] = sum;
        }
    }
}

// ============================================================================
// 7. Batched Stream BF16 GEMV for Loop Controllers (down K=4608->64 & up K=64->4608)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_ctrl_down_bf16(
    __global const ushort* X,   // [S, M, 4608]
    __global const ushort* W,   // [S, 64, 4608]
    __global ushort*       Y,   // [S, M, 64]
    const int M,
    const int R,
    const int K
) {
    int wg_r = get_group_id(0);
    int m_base = get_group_id(1) * 8;
    int s = get_group_id(2);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int r = wg_r * 4 + sg;
    if (r >= R) return;

    int mb = min(8, M - m_base);
    __global const uint4* wrow = (__global const uint4*)(W + ((long)s * R + r) * K);
    int steps = K >> 7;
    if (mb == 1) {
        __global const uint4* xrow = (__global const uint4*)(X + ((long)s * M + m_base) * K);
        float acc = 0.0f;
        for (int st = 0; st < steps; ++st) {
            int vi = st * 16 + lane;
            acc += dot8(unpack_bf16_8(xrow[vi]), unpack_bf16_8(wrow[vi]));
        }
        float sum = sub_group_reduce_add(acc);
        if (lane == 0) Y[((long)s * M + m_base) * R + r] = f32_to_bf16(sum);
        return;
    }
    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (int st = 0; st < steps; ++st) {
        int vi = st * 16 + lane;
        float8 wv = unpack_bf16_8(wrow[vi]);
        for (int mi = 0; mi < mb; ++mi) {
            __global const uint4* xrow = (__global const uint4*)(X + ((long)s * M + (m_base + mi)) * K);
            acc[mi] += dot8(unpack_bf16_8(xrow[vi]), wv);
        }
    }
    for (int mi = 0; mi < mb; ++mi) {
        float sum = sub_group_reduce_add(acc[mi]);
        if (lane == 0) Y[((long)s * M + (m_base + mi)) * R + r] = f32_to_bf16(sum);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_ctrl_up_f32(
    __global const ushort* X,   // [S, M, 64]
    __global const ushort* W,   // [S, 4608, 64]
    __global float*        Y,   // [S, M, 4608]
    const int M,
    const int N,
    const int R
) {
    int wg_n = get_group_id(0);
    int m_base = get_group_id(1) * 8;
    int s = get_group_id(2);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int n = wg_n * 4 + sg;
    if (n >= N) return;

    int mb = min(8, M - m_base);
    __global const uint2* wrow = (__global const uint2*)(W + ((long)s * N + n) * R);
    uint2 wv = wrow[lane];
    float w0 = bf16_to_f32((ushort)(wv.x & 0xFFFFu));
    float w1 = bf16_to_f32((ushort)(wv.x >> 16));
    float w2 = bf16_to_f32((ushort)(wv.y & 0xFFFFu));
    float w3 = bf16_to_f32((ushort)(wv.y >> 16));
    for (int mi = 0; mi < mb; ++mi) {
        __global const uint2* xrow = (__global const uint2*)(X + ((long)s * M + (m_base + mi)) * R);
        uint2 xv = xrow[lane];
        float acc = 0.0f;
        acc = fma(bf16_to_f32((ushort)(xv.x & 0xFFFFu)), w0, acc);
        acc = fma(bf16_to_f32((ushort)(xv.x >> 16)),     w1, acc);
        acc = fma(bf16_to_f32((ushort)(xv.y & 0xFFFFu)), w2, acc);
        acc = fma(bf16_to_f32((ushort)(xv.y >> 16)),     w3, acc);
        float sum = sub_group_reduce_add(acc);
        if (lane == 0) Y[((long)s * M + (m_base + mi)) * N + n] = sum;
    }
}

// ============================================================================
// 8. MoE Router Top-K Selection (E = 128, K = 8, exact tie-break lower ID)
// Grid: (M) WGs of 128 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_router_topk(
    __global const float* logits,   // [M, 128]
    __global const float* bias,     // [128]
    __global int*         out_ids,  // [M, 8]
    __global float*       out_w,    // [M, 8]
    const float route_scale
) {
    int m = get_group_id(0);
    int lid = get_local_id(0); // 0..127
    int sg = lid >> 4;         // 0..7
    int lane = lid & 15;
    __local float s_logit[128];
    __local float s_sg_val[8];
    __local int   s_sg_idx[8];
    __local int   s_chosen[8];
    __local float s_ls[8];

    float l = logits[(long)m * 128 + lid];
    s_logit[lid] = l;
    float my_score = sigmoid_f32(l) + bias[lid];

    // 8 parallel subgroup-accelerated argmax rounds (breaks ties by lowest expert index!)
    for (int k = 0; k < 8; ++k) {
        float sg_max = sub_group_reduce_max(my_score);
        int match_lane = (my_score == sg_max) ? lane : 16;
        int win_lane = sub_group_reduce_min(match_lane);
        if (lane == win_lane) {
            s_sg_val[sg] = sg_max;
            s_sg_idx[sg] = lid;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float v = (lane < 8) ? s_sg_val[lane] : -INFINITY;
            int id  = (lane < 8) ? s_sg_idx[lane] : 999;
            float gmax = sub_group_reduce_max(v);
            int mid = (v == gmax) ? id : 999;
            int best_e = sub_group_reduce_min(mid);
            if (lane == 0) {
                s_chosen[k] = best_e;
                float lv = s_logit[best_e];
                s_ls[k] = (lv >= 0.0f) ? -log1p(exp(-lv)) : (lv - log1p(exp(lv)));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == s_chosen[k]) my_score = -INFINITY;
    }

    if (sg == 0) {
        float lv = (lane < 8) ? s_ls[lane] : -INFINITY;
        float mx = sub_group_reduce_max(lv);
        float ex = (lane < 8) ? exp(lv - mx) : 0.0f;
        float psum = sub_group_reduce_add(ex);
        if (lane < 8) {
            out_ids[(long)m * 8 + lane] = s_chosen[lane];
            out_w[(long)m * 8 + lane]   = ex * (route_scale / psum);
        }
    }
}

// ============================================================================
// 9. Native NVFP4 MoE W13 (interleaved gate/up) + Softcapped SwiGLU
// W13: [128, 2304, 1152] U8 (adjacent nibbles, 16 weights = 8B = uint2 per group)
// S13: [128, 2304, 144]  U8 (F8_E4M3 per 16 weights)
// Grid: (1152 / 4 = 288, M * 8) WGs of 64 threads (4 subgroups = 4 pairs)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_nvfp4_moe_w13_swiglu(
    __global const ushort* X,           // [M, 2304]
    __global const int*    ids,         // [M * 8]
    __global const uchar*  W13,         // [128, 2304, 1152]
    __global const uchar*  S13,         // [128, 2304, 144]
    __global const float*  outer_scale, // [128] precomputed (amax/denom)*2^22
    __global ushort*       Act,         // [M * 8, 1152]
    const int inter_size,
    const int K,
    const float gate_cap,
    const float up_cap
) {
    int wg_j = get_group_id(0);
    int route = get_group_id(1);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int j = wg_j * 4 + sg;
    if (j >= inter_size) return;

    int expert = ids[route];
    int tok = route >> 3;
    int n_rows = inter_size * 2;
    long g_row = (long)expert * n_rows + (long)(j * 2);
    long u_row = g_row + 1;
    int half_k = K >> 1;      // 1152
    int n_grp = K >> 4;       // 144

    __global const uint2* wg_ptr = (__global const uint2*)(W13 + g_row * half_k);
    __global const uint2* wu_ptr = (__global const uint2*)(W13 + u_row * half_k);
    __global const uchar* sg_ptr = S13 + g_row * n_grp;
    __global const uchar* su_ptr = S13 + u_row * n_grp;
    __global const uint4* x_ptr  = (__global const uint4*)(X + (long)tok * K);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    #pragma unroll 3
    for (int g0 = 0; g0 < n_grp; g0 += 16) {
        int g = g0 + lane;
        uint2 pg = wg_ptr[g], pu = wu_ptr[g];
        uint scg = (uint)sg_ptr[g], scu = (uint)su_ptr[g];
        float8 xa = unpack_bf16_8(x_ptr[g * 2]);
        float8 xb = unpack_bf16_8(x_ptr[g * 2 + 1]);
        acc_g = fma(ink2_e2m1_dot16(pg, xa, xb), f16_e4m3(scg), acc_g);
        acc_u = fma(ink2_e2m1_dot16(pu, xa, xb), f16_e4m3(scu), acc_u);
    }

    float outer = outer_scale[expert];
    float gv = bf16_round(sub_group_reduce_add(acc_g) * outer);
    float uv = bf16_round(sub_group_reduce_add(acc_u) * outer);
    if (lane == 0) {
        Act[(long)route * inter_size + j] = f32_to_bf16(swiglu_softcap(gv, uv, gate_cap, up_cap));
    }
}

// ============================================================================
// 10. Native NVFP4 MoE W2 + Fused Top-8 Combine
// W2: [128, 2304, 576] U8 (K = 1152 -> 144 uints = 9 exact steps of 16 lanes!)
// S2: [128, 2304, 72]  U8 (F8_E4M3 per 16 weights -> scale index = u_idx >> 1)
// Grid: (2304 / 4 = 576, M) WGs of 64 threads
// ============================================================================
// 11. Native MXFP8 MoE W13 + Softcapped SwiGLU (Layers 20..23)
// W13: [128, 2304, 2304] F8_E4M3 (uint2 = 8 bytes/lane -> 128B coalesced, 18 iters)
// S13: [128, 2304, 72]   U8 (E8M0 per 32 weights -> scale index = u2_idx >> 2)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_mxfp8_moe_w13_swiglu(
    __global const ushort* X,
    __global const int*    ids,
    __global const uchar*  W13,
    __global const uchar*  S13,
    __global ushort*       Act,
    const int inter_size,
    const int K,
    const float gate_cap,
    const float up_cap
) {
    int wg_j = get_group_id(0);
    int route = get_group_id(1);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int j = wg_j * 4 + sg;
    if (j >= inter_size) return;

    int expert = ids[route];
    int tok = route >> 3;
    int n_rows = inter_size * 2;
    long g_row = (long)expert * n_rows + (long)(j * 2);
    long u_row = g_row + 1;
    int n_grp = K >> 5;  // 72
    int n_u2  = K >> 3;  // 288

    __global const uint2* wg_ptr = (__global const uint2*)(W13 + g_row * K);
    __global const uint2* wu_ptr = (__global const uint2*)(W13 + u_row * K);
    __global const uchar* sg_ptr = S13 + g_row * n_grp;
    __global const uchar* su_ptr = S13 + u_row * n_grp;
    __global const uint4* x_ptr  = (__global const uint4*)(X + (long)tok * K);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int u0 = 0; u0 < n_u2; u0 += 16) {
        int u = u0 + lane;
        float8 xv = unpack_bf16_8(x_ptr[u]);
        acc_g = fma(dot8(unpack_e4m3_8(wg_ptr[u]), xv), mxfp8_scale((uint)sg_ptr[u >> 2]), acc_g);
        acc_u = fma(dot8(unpack_e4m3_8(wu_ptr[u]), xv), mxfp8_scale((uint)su_ptr[u >> 2]), acc_u);
    }

    float gv = bf16_round(sub_group_reduce_add(acc_g));
    float uv = bf16_round(sub_group_reduce_add(acc_u));
    if (lane == 0) {
        Act[(long)route * inter_size + j] = f32_to_bf16(swiglu_softcap(gv, uv, gate_cap, up_cap));
    }
}

// ============================================================================
// 12. Native MXFP8 MoE W2 + Fused Top-8 Combine (Layers 20..23)
// W2: [128, 2304, 1152] F8_E4M3 (144 uint2s = 9 exact steps of 16 lanes!)
// S2: [128, 2304, 36]   U8 (E8M0 per 32 weights -> scale index = u2_idx >> 2)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_mxfp8_moe_w2_combine(
    __global const ushort* Act,
    __global const int*    ids,
    __global const float*  weights,
    __global const uchar*  W2,
    __global const uchar*  S2,
    __global ushort*       Out,
    const int N,
    const int K
) {
    int wg_n = get_group_id(0);
    int m = get_group_id(1);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int n = wg_n * 4 + sg;
    if (n >= N) return;

    int n_grp = K >> 5;  // 36
    int n_u2  = K >> 3;  // 144
    float total = 0.0f;

    for (int slot = 0; slot < 8; ++slot) {
        int route = m * 8 + slot;
        int expert = ids[route];
        float rw = weights[route];
        long row = (long)expert * N + n;

        __global const uint2* w_ptr = (__global const uint2*)(W2 + row * K);
        __global const uchar* s_ptr = S2 + row * n_grp;
        __global const uint4* a_ptr = (__global const uint4*)(Act + (long)route * K);

        float acc = 0.0f;
        for (int u0 = 0; u0 < n_u2; u0 += 16) {
            int u = u0 + lane;
            acc = fma(dot8(unpack_e4m3_8(w_ptr[u]), unpack_bf16_8(a_ptr[u])), mxfp8_scale((uint)s_ptr[u >> 2]), acc);
        }
        float val = bf16_round(sub_group_reduce_add(acc));
        total = fma(val, rw, total);
    }
    if (lane == 0) Out[(long)m * N + n] = f32_to_bf16(total);
}

// ============================================================================
// 13. Static Short Conv (W=4, ring size 16) + optional (res + addend) + y
// Handles arbitrary M >= 1 sequentially per channel with 0 ring race!
// Grid: (ceil(C / 256)) WGs of 256 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_sconv_static(
    __global const ushort* x_in,      // [M, C]
    __global const ushort* weight,    // [C, 4] (oldest..newest)
    __global ushort*       ring,      // [S, 16, C] (slot-strided when slot_ids != 0)
    __global ushort*       out,       // [M, C]
    __global const ushort* addend,    // [M, C] or dummy
    __global const ushort* residual,  // [M, C] or dummy
    __global const int*    pos_ptr,   // [1] starting position (per-row when slot_ids != 0)
    const int M,
    const int C,
    const int has_addend,
    const int has_residual,
    __global const int*    slot_ids,  // [M] per-row slot id, or null (single-state M rows)
    const long ring_stride            // ushort elements between consecutive slot rings
) {
    int c = get_global_id(0);
    if (c >= C) return;

    int pos0 = pos_ptr[0];
    const bool per_slot = (slot_ids != 0);
    const int m0 = per_slot ? (int)get_global_id(1) : 0;   // y dim = one slot row per WG
    const int m1 = per_slot ? (m0 + 1) : M;
    float w0 = bf16_to_f32(weight[(long)c * 4 + 0]);
    float w1 = bf16_to_f32(weight[(long)c * 4 + 1]);
    float w2 = bf16_to_f32(weight[(long)c * 4 + 2]);
    float w3 = bf16_to_f32(weight[(long)c * 4 + 3]);
    const float scale = 0.4472135955f; // 5^-0.5

    float p3 = (pos0 >= 3) ? bf16_to_f32(ring[(long)((pos0 - 3) & 15) * C + c]) : 0.0f;
    float p2 = (pos0 >= 2) ? bf16_to_f32(ring[(long)((pos0 - 2) & 15) * C + c]) : 0.0f;
    float p1 = (pos0 >= 1) ? bf16_to_f32(ring[(long)((pos0 - 1) & 15) * C + c]) : 0.0f;

    for (int m = m0; m < m1; ++m) {
        const int sidx = per_slot ? slot_ids[m] : 0;
        const int pos_r = per_slot ? pos_ptr[m] : (pos0 + m);
        __global ushort* ring_m = ring + sidx * ring_stride;
        if (per_slot) {
            // Rows are independent slot states: refresh the taps from this row's ring.
            p3 = (pos_r >= 3) ? bf16_to_f32(ring_m[(long)((pos_r - 3) & 15) * C + c]) : 0.0f;
            p2 = (pos_r >= 2) ? bf16_to_f32(ring_m[(long)((pos_r - 2) & 15) * C + c]) : 0.0f;
            p1 = (pos_r >= 1) ? bf16_to_f32(ring_m[(long)((pos_r - 1) & 15) * C + c]) : 0.0f;
        }
        long off = (long)m * C + c;
        ushort cur_b = x_in[off];
        float cur = bf16_to_f32(cur_b);
        ring_m[(long)(pos_r & 15) * C + c] = cur_b;

        float acc = w0 * p3;
        acc = fma(w1, p2, acc);
        acc = fma(w2, p1, acc);
        acc = fma(w3, cur, acc);
        float y = bf16_round((acc + cur) * scale);
        if (has_addend) {
            float a = bf16_to_f32(addend[off]);
            if (has_residual) a = bf16_to_f32(residual[off]) + a;
            y = a + y;
        }
        out[off] = f32_to_bf16(y);

        p3 = p2;
        p2 = p1;
        p1 = cur;
    }
}

// ============================================================================
// 16. Split-KV Relative-Bias GQA Attention (Hq=24, Hkv=8, G=3, D=128, NO RoPE)
// Grid: (Hkv=8, num_splits, M) WGs of 48 threads (3 subgroups = 3 Q heads)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_rel_attn_splitkv(
    __global const ushort* q_in,      // [M, 24, 128]
    __global const ushort* k_cache,   // [S, kv_cap, 8, 128] (slot-strided when slot_ids != 0)
    __global const ushort* v_cache,   // [S, kv_cap, 8, 128]
    __global const ushort* rel_bias,  // [M, 24, 1024]
    __global float*        o_part,    // [M, num_splits, 24, 128]
    __global float*        lse_part,  // [M, num_splits, 24]
    __global const int*    pos_ptr,   // [1] (per-row when slot_ids != 0)
    const int num_splits,
    const int kv_cap,
    const int is_local,
    __global const int*    slot_ids,  // [M] per-row slot id, or null (single-state M rows)
    const long kv_stride               // ushort elements between consecutive slot caches
) {
    int hkv = get_group_id(0);
    int sp  = get_group_id(1);
    int m   = get_group_id(2);
    int lid = get_local_id(0); // 0..47 (3 subgroups = 3 Q heads sharing hkv!)
    int g   = lid >> 4;
    int lane = lid & 15;
    int hq  = hkv * 3 + g;

    const bool per_slot = (slot_ids != 0);
    const int sidx = per_slot ? slot_ids[m] : 0;
    __global const ushort* kc = k_cache + sidx * kv_stride;
    __global const ushort* vc = v_cache + sidx * kv_stride;
    int q_pos = per_slot ? pos_ptr[m] : (pos_ptr[0] + m);
    int k_min = is_local ? max(0, q_pos - 1023) : 0;
    int k_tot = q_pos - k_min + 1;
    int chunk = (k_tot + num_splits - 1) / num_splits;
    int ks = k_min + sp * chunk;
    int ke = min(q_pos + 1, ks + chunk);

    long p_idx = ((long)m * num_splits + sp) * 24 + hq;
    if (ks >= ke) {
        if (lane == 0) lse_part[p_idx] = -INFINITY;
        __global float4* op4 = (__global float4*)(o_part + p_idx * 128);
        op4[lane * 2]     = (float4)(0.0f);
        op4[lane * 2 + 1] = (float4)(0.0f);
        return;
    }

    // 16 lanes * uint4 (8 consecutive BF16) = 128 dims in 1 SINGLE 256B coalesced burst!
    const float qk_scale_log2 = 0.08838834764831845f * 1.4426950408889634f; // 128^-0.5 * log2(e)
    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;

    __global const uint4* qp = (__global const uint4*)(q_in + ((long)m * 24 + hq) * 128);
    float8 qv = unpack_bf16_8(qp[lane]) * qk_scale_log2;
    __global const ushort* rb = rel_bias + ((long)m * 24 + hq) * 1024;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float8 acc = (float8)(0.0f);

    int rel_start = max(ks, q_pos - 1023);
    int far_end   = min(ke, rel_start);

    // Fast loop 1: keys with dist >= 1024 (global only: ZERO rel_bias load or branch!)
    for (int kp = ks; kp < far_end; ++kp) {
        long kv_off = ((long)hkv * kv_cap + kp) * 128;
        float8 kv = unpack_bf16_8(((__global const uint4*)(kc + kv_off))[lane]);
        float s = sub_group_reduce_add(dot8(qv, kv));
        float m_new = fmax(m_i, s);
        float alpha = native_exp2(m_i - m_new);
        float p     = native_exp2(s - m_new);
        l_i = fma(l_i, alpha, p);
        m_i = m_new;
        float8 vv = unpack_bf16_8(((__global const uint4*)(vc + kv_off))[lane]);
        acc = fma(acc, (float8)(alpha), vv * p);
    }

    // Fast loop 2: keys with 0 <= dist < 1024 (with relative bias)
    for (int kp = far_end; kp < ke; ++kp) {
        int slot = is_local ? (kp % kv_cap) : kp;
        long kv_off = ((long)hkv * kv_cap + slot) * 128;
        float8 kv = unpack_bf16_8(((__global const uint4*)(kc + kv_off))[lane]);
        float s = sub_group_reduce_add(dot8(qv, kv)) + bf16_to_f32(rb[q_pos - kp]) * LOG2E;
        float m_new = fmax(m_i, s);
        float alpha = native_exp2(m_i - m_new);
        float p     = native_exp2(s - m_new);
        l_i = fma(l_i, alpha, p);
        m_i = m_new;
        float8 vv = unpack_bf16_8(((__global const uint4*)(vc + kv_off))[lane]);
        acc = fma(acc, (float8)(alpha), vv * p);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float8 out_v = acc * inv_l;
    __global float4* op4 = (__global float4*)(o_part + p_idx * 128);
    op4[lane * 2]     = out_v.lo;
    op4[lane * 2 + 1] = out_v.hi;
    if (lane == 0) lse_part[p_idx] = (l_i > 0.0f) ? ((m_i + native_log2(l_i)) * LN2) : -INFINITY;
}

// ============================================================================
// 17. Split-KV Combine + Fused Output Gate & Attention Sink
// Grid: (Hq=24, M) WGs of 128 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_rel_attn_combine_gate_sink(
    __global const float*  o_part,    // [M, num_splits, 24, 128]
    __global const float*  lse_part,  // [M, num_splits, 24]
    __global const ushort* qside_in,  // [M, qside_stride]
    __global ushort*       out,       // [M, 24 * 128]
    const int num_splits,
    const int qside_stride,
    const int gate_col_off,
    const int sink_col_off
) {
    int hq = get_group_id(0);
    int m  = get_group_id(1);
    int d  = get_local_id(0); // 0..127

    float lse_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        float l = lse_part[((long)m * num_splits + s) * 24 + hq];
        lse_max = fmax(lse_max, l);
    }
    if (lse_max == -INFINITY) {
        out[((long)m * 24 + hq) * 128 + d] = (ushort)0;
        return;
    }

    float w_sum = 0.0f;
    float o = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        long p_idx = ((long)m * num_splits + s) * 24 + hq;
        float l = lse_part[p_idx];
        if (l > -1e30f) {
            float w = exp(l - lse_max);
            w_sum += w;
            o = fma(w, o_part[p_idx * 128 + d], o);
        }
    }
    o /= w_sum;
    float lse = lse_max + log(w_sum);
    long out_off = ((long)m * 24 + hq) * 128 + d;
    float g = bf16_to_f32(qside_in[(long)m * qside_stride + gate_col_off + (long)hq * 128 + d]);
    float sk = bf16_to_f32(qside_in[(long)m * qside_stride + sink_col_off + hq]);
    float res = (o * sigmoid_f32(g)) * sigmoid_f32(lse - sk);
    out[out_off] = f32_to_bf16(res);
}

// ============================================================================
// 18. Deterministic Argmax over unpadded_vocab_size (200058)
// Grid: (M) WGs of 256 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_argmax(
    __global const float* logits,   // [M, V]
    __global int*         out_tok,  // [M]
    const int V
) {
    int m = get_group_id(0);
    int lid = get_local_id(0);
    __global const float* row = logits + (long)m * V;

    float best_v = -INFINITY;
    int best_i = 0;
    for (int i = lid; i < V; i += 256) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    __local float sv[256];
    __local int   si[256];
    sv[lid] = best_v;
    si[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) {
            float v2 = sv[lid + stride];
            int i2 = si[lid + stride];
            if (v2 > sv[lid] || (v2 == sv[lid] && i2 < si[lid])) {
                sv[lid] = v2;
                si[lid] = i2;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out_tok[m] = si[0];
}

// ============================================================================
// 20. Parallel-Expert NVFP4 W2 (2304 WGs = 8x concurrency across all 32 Xe2 cores!)
// Grid: (2304 / 8 = 288, M * 8) WGs of 64 threads (2 rows/subgroup, uint2 = 16 weights/lane)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_nvfp4_moe_w2_expert(
    __global const ushort* Act,         // [M * 8, 1152]
    __global const int*    ids,         // [M * 8]
    __global const uchar*  W2,          // [128, 2304, 576]
    __global const uchar*  S2,          // [128, 2304, 72]
    __global const float*  outer_scale, // [128]
    __global ushort*       Part,        // [M * 8, 2304]
    const int N,
    const int K
) {
    int wg_n = get_group_id(0);
    int route = get_group_id(1);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int sub_row = lane >> 3;
    int lane8 = lane & 7;
    int n = (wg_n * 4 + sg) * 2 + sub_row;
    if (n >= N) return;

    int expert = ids[route];
    int half_k = K >> 1;
    int n_grp = K >> 4;
    long row = (long)expert * N + n;

    __global const uint2* w_ptr = (__global const uint2*)(W2 + row * half_k);
    __global const uchar* s_ptr = S2 + row * n_grp;
    __global const uint4* a_ptr = (__global const uint4*)(Act + (long)route * K);

    float acc = 0.0f;
    #pragma unroll 3
    for (int g0 = 0; g0 < n_grp; g0 += 8) {
        int g = g0 + lane8;
        uint2 pk = w_ptr[g];
        uint sc = (uint)s_ptr[g];
        float8 xa = unpack_bf16_8(a_ptr[g * 2]);
        float8 xb = unpack_bf16_8(a_ptr[g * 2 + 1]);
        acc = fma(ink2_e2m1_dot16(pk, xa, xb), f16_e4m3(sc), acc);
    }
    acc += intel_sub_group_shuffle_xor(acc, 4);
    acc += intel_sub_group_shuffle_xor(acc, 2);
    acc += intel_sub_group_shuffle_xor(acc, 1);
    if (lane8 == 0) {
        Part[(long)route * N + n] = f32_to_bf16(acc * outer_scale[expert]);
    }
}

// ============================================================================
// 21. Fused Top-8 MoE Weighted Reduce + MLP Short Conv + Residual Update
// Eliminates moe_out roundtrip and 1 launch per visit!
// Grid: (ceil(C / 256)) WGs of 256 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_moe_reduce_sconv(
    __global const ushort* Part,      // [M * 8, C]
    __global const float*  weights,   // [M, 8]
    __global const ushort* sconv_w,   // [C, 4]
    __global ushort*       ring,      // [S, 16, C] (slot-strided when slot_ids != 0)
    __global ushort*       out,       // [M, C]
    __global const ushort* addend,    // [M, C] (attn_out)
    __global const ushort* residual,  // [M, C] or dummy
    __global const int*    pos_ptr,   // [1]
    const int M,
    const int C,
    const int has_residual,
    __global const int*    slot_ids,  // [M] per-row slot id, or null (single-state M rows)
    const long ring_stride            // ushort elements between consecutive slot rings
) {
    int c = get_global_id(0);
    if (c >= C) return;

    int pos0 = pos_ptr[0];
    const bool per_slot = (slot_ids != 0);
    const int m0 = per_slot ? (int)get_global_id(1) : 0;   // y dim = one slot row per WG
    const int m1 = per_slot ? (m0 + 1) : M;
    float w0 = bf16_to_f32(sconv_w[(long)c * 4 + 0]);
    float w1 = bf16_to_f32(sconv_w[(long)c * 4 + 1]);
    float w2 = bf16_to_f32(sconv_w[(long)c * 4 + 2]);
    float w3 = bf16_to_f32(sconv_w[(long)c * 4 + 3]);
    const float scale = 0.4472135955f;

    float p3 = (pos0 >= 3) ? bf16_to_f32(ring[(long)((pos0 - 3) & 15) * C + c]) : 0.0f;
    float p2 = (pos0 >= 2) ? bf16_to_f32(ring[(long)((pos0 - 2) & 15) * C + c]) : 0.0f;
    float p1 = (pos0 >= 1) ? bf16_to_f32(ring[(long)((pos0 - 1) & 15) * C + c]) : 0.0f;

    for (int m = m0; m < m1; ++m) {
        const int sidx = per_slot ? slot_ids[m] : 0;
        const int pos_r = per_slot ? pos_ptr[m] : (pos0 + m);
        __global ushort* ring_m = ring + sidx * ring_stride;
        if (per_slot) {
            // Rows are independent slot states: refresh the taps from this row's ring.
            p3 = (pos_r >= 3) ? bf16_to_f32(ring_m[(long)((pos_r - 3) & 15) * C + c]) : 0.0f;
            p2 = (pos_r >= 2) ? bf16_to_f32(ring_m[(long)((pos_r - 2) & 15) * C + c]) : 0.0f;
            p1 = (pos_r >= 1) ? bf16_to_f32(ring_m[(long)((pos_r - 1) & 15) * C + c]) : 0.0f;
        }
        float tot = 0.0f;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            int route = m * 8 + slot;
            tot = fma(bf16_to_f32(Part[(long)route * C + c]), weights[route], tot);
        }
        ushort cur_b = f32_to_bf16(tot);
        float cur = bf16_to_f32(cur_b);
        ring_m[(long)(pos_r & 15) * C + c] = cur_b;

        float acc = w0 * p3;
        acc = fma(w1, p2, acc);
        acc = fma(w2, p1, acc);
        acc = fma(w3, cur, acc);
        float y = bf16_round((acc + cur) * scale);

        long off = (long)m * C + c;
        float a = bf16_to_f32(addend[off]);
        if (has_residual) a = bf16_to_f32(residual[off]) + a;
        out[off] = f32_to_bf16(a + y);

        p3 = p2; p2 = p1; p1 = cur;
    }
}

// ============================================================================
// 23. FUSION #2: Unified Attention Prologue (KV conv+clip/norm+cache, Q clip, R clip+rel_bias)
// Grid: (16 + 24*M + 24*M) WGs of 128 threads -> 64 WGs for M=1 (100% GPU occupancy!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_attn_prologue_all(
    __global const ushort* qside_in,  // [M, 6552]
    __global const ushort* k_in,      // [M, 1024]
    __global const ushort* v_in,      // [M, 1024]
    __global const ushort* wk,
    __global const ushort* wv,
    __global const ushort* dk,
    __global const ushort* dv,
    __global const ushort* q_scale,   // [24, 128]
    __global const ushort* r_scale,   // [24, 16]
    __global const ushort* rel_proj,  // [16, 1024]
    __global ushort*       k_ring,    // [16, 1024]
    __global ushort*       v_ring,    // [16, 1024]
    __global ushort*       k_cache,   // [kv_cap, 8, 128]
    __global ushort*       v_cache,   // [kv_cap, 8, 128]
    __global ushort*       q_out,     // [M, 24, 128]
    __global ushort*       rel_bias,  // [M, 24, 1024]
    __global const int*    pos_ptr,
    const int M,
    const int kv_cap,
    const int is_local,
    const int kv_wgs,                 // 16: branch A (K/V) here; 0: K/V done by ink2_prologue_kv_par
    __global const int*    slot_ids,  // [M] per-row slot id, or null (single-state M rows)
    const long kv_stride,             // ushort elements between consecutive slot KV caches
    const long ring_stride            // ushort elements between consecutive slot K/V rings
) {
    int gid = get_group_id(0);
    int lid = get_local_id(0); // 0..127
    int sg  = lid >> 4;
    int lane = lid & 15;
    int is_global = 1 - is_local;
    int pos0 = pos_ptr[0];
    const bool per_slot = (slot_ids != 0);
    __local float s_sq[8];
    __local float s_scale;
    __local float s_r[16];

    if (gid < kv_wgs) {
        // Branch A: K/V conv + L2 clip / V RMSNorm + KV cache write
        // per-slot rows are independent slot states -> one (head, k/v, row) per work-group;
        // single-state rows keep the sequential chunk loop with its register-carried taps.
        int h, is_v, m0, m1;
        if (per_slot) {
            h = gid & 7;
            is_v = (gid >> 3) & 1;
            m0 = gid >> 4;
            m1 = m0 + 1;
        } else {
            h = gid & 7;
            is_v = gid >> 3;
            m0 = 0;
            m1 = M;
        }
        int d = lid;
        int c = h * 128 + d;

        __global const ushort* x_in  = is_v ? v_in    : k_in;
        __global const ushort* w_ptr = is_v ? wv      : wk;
        __global const ushort* dyn   = is_v ? dv      : dk;
        __global ushort*       ring  = is_v ? v_ring  : k_ring;
        __global ushort*       cache = is_v ? v_cache : k_cache;

        float w0, w1, w2, w3;
        if (is_global) {
            w0 = bf16_to_f32(w_ptr[0 * 1024 + c]);
            w1 = bf16_to_f32(w_ptr[1 * 1024 + c]);
            w2 = bf16_to_f32(w_ptr[2 * 1024 + c]);
            w3 = bf16_to_f32(w_ptr[3 * 1024 + c]);
        } else {
            w0 = bf16_to_f32(w_ptr[(long)c * 4 + 0]);
            w1 = bf16_to_f32(w_ptr[(long)c * 4 + 1]);
            w2 = bf16_to_f32(w_ptr[(long)c * 4 + 2]);
            w3 = bf16_to_f32(w_ptr[(long)c * 4 + 3]);
        }
        const float scale = is_global ? (1.0f / 3.0f) : 0.4472135955f;
        float p3 = (pos0 >= 3) ? bf16_to_f32(ring[(long)((pos0 - 3) & 15) * 1024 + c]) : 0.0f;
        float p2 = (pos0 >= 2) ? bf16_to_f32(ring[(long)((pos0 - 2) & 15) * 1024 + c]) : 0.0f;
        float p1 = (pos0 >= 1) ? bf16_to_f32(ring[(long)((pos0 - 1) & 15) * 1024 + c]) : 0.0f;
        if (per_slot) {
            p3 = 0.0f; p2 = 0.0f; p1 = 0.0f;   // refreshed per row below
        }

        for (int m = m0; m < m1; ++m) {
            const int sidx = per_slot ? slot_ids[m] : 0;
            const int pos = per_slot ? pos_ptr[m] : (pos0 + m);
            __global ushort* ring_m  = ring + sidx * ring_stride;
            __global ushort* cache_m = cache + sidx * kv_stride;
            if (per_slot) {
                // Rows are independent slot states: refresh the taps from this row's ring.
                p3 = (pos >= 3) ? bf16_to_f32(ring_m[(long)((pos - 3) & 15) * 1024 + c]) : 0.0f;
                p2 = (pos >= 2) ? bf16_to_f32(ring_m[(long)((pos - 2) & 15) * 1024 + c]) : 0.0f;
                p1 = (pos >= 1) ? bf16_to_f32(ring_m[(long)((pos - 1) & 15) * 1024 + c]) : 0.0f;
            }
            ushort cur_b = x_in[(long)m * 1024 + c];
            float cur = bf16_to_f32(cur_b);
            ring_m[(long)(pos & 15) * 1024 + c] = cur_b;
            float acc;
            if (is_global) {
                long doff = ((long)m * 8 + h) * 4;
                acc = cur * (w0 + bf16_to_f32(dyn[doff + 0]));
                acc = fma(p1, w1 + bf16_to_f32(dyn[doff + 1]), acc);
                acc = fma(p2, w2 + bf16_to_f32(dyn[doff + 2]), acc);
                acc = fma(p3, w3 + bf16_to_f32(dyn[doff + 3]), acc);
            } else {
                acc = p3 * w0;
                acc = fma(p2, w1, acc);
                acc = fma(p1, w2, acc);
                acc = fma(cur, w3, acc);
            }
            float y = bf16_round((acc + cur) * scale);
            float sq = sub_group_reduce_add(y * y);
            if (lane == 0) s_sq[sg] = sq;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid == 0) {
                float tot = s_sq[0]+s_sq[1]+s_sq[2]+s_sq[3]+s_sq[4]+s_sq[5]+s_sq[6]+s_sq[7];
                if (is_v) s_scale = rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
                else {
                    float nrm = (tot > 0.0f) ? (tot * rsqrt(tot)) : 0.0f;
                    s_scale = fmin(22.627416997969522f / (nrm + 1e-6f), 1.0f);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float mult = s_scale;
            int slot = is_local ? (pos % kv_cap) : pos;
            cache_m[((long)h * kv_cap + slot) * 128 + d] = f32_to_bf16(y * mult);
            p3 = p2; p2 = p1; p1 = cur;
        }
        return;
    }

    int q_end = kv_wgs + 24 * M;
    if (gid < q_end) {
        // Branch B: Q L2 clip + optional tau
        int idx = gid - kv_wgs;
        int m = idx / 24;
        int h = idx - m * 24;
        int d = lid;
        long in_off = (long)m * 6552 + (long)h * 128 + d;
        long off    = ((long)m * 24 + h) * 128 + d;
        float q = bf16_to_f32(qside_in[in_off]) * bf16_to_f32(q_scale[(long)h * 128 + d]);
        float sq = sub_group_reduce_add(q * q);
        if (lane == 0) s_sq[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float tot = s_sq[0]+s_sq[1]+s_sq[2]+s_sq[3]+s_sq[4]+s_sq[5]+s_sq[6]+s_sq[7];
            float nrm = (tot > 0.0f) ? (tot * rsqrt(tot)) : 0.0f;
            s_sq[0] = fmin(22.627416997969522f / (nrm + 1e-6f), 1.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float y = q * s_sq[0];
        if (is_global) y = bf16_round(y) * log_scaling_tau(per_slot ? pos_ptr[m] : (pos0 + m));
        q_out[off] = f32_to_bf16(y);
        return;
    }

    // Branch C: R L2 clip + optional tau + direct rel_bias (128 threads * 8 cols = 1024 cols!)
    int idx = gid - q_end;
    int m = idx / 24;
    int h = idx - m * 24;
    if (lid < 16) {
        float r = bf16_to_f32(qside_in[(long)m * 6552 + 3072 + (long)h * 16 + lid]) *
                  bf16_to_f32(r_scale[(long)h * 16 + lid]);
        float tot = sub_group_reduce_add(r * r);
        float nrm = (tot > 0.0f) ? (tot * rsqrt(tot)) : 0.0f;
        float y = r * fmin(8.0f / (nrm + 1e-6f), 1.0f);
        if (is_global) y = bf16_round(y) * log_scaling_tau(per_slot ? pos_ptr[m] : (pos0 + m));
        s_r[lid] = bf16_round(y);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global ushort* dst = rel_bias + ((long)m * 24 + h) * 1024;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int col = lid + i * 128;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fma(s_r[k], bf16_to_f32(rel_proj[k * 1024 + col]), acc);
        }
        dst[col] = f32_to_bf16(acc);
    }
}

// ============================================================================
// 24. FUSION #5: Single-Launch Local SWA Attention + Gate + Sink (ZERO o_part/lse_part DRAM!)
// Grid: (Hq=24, M) WGs of 128 threads (8 subgroups cooperatively split <= 1024 keys in SLM!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_rel_attn_local_1pass(
    __global const ushort* q_in,      // [M, 24, 128]
    __global const ushort* k_cache,   // [S, kv_cap, 8, 128] (slot-strided when slot_ids != 0)
    __global const ushort* v_cache,   // [S, kv_cap, 8, 128]
    __global const ushort* rel_bias,  // [M, 24, 1024]
    __global const ushort* qside_in,  // [M, 6552]
    __global ushort*       out,       // [M, 24 * 128]
    __global const int*    pos_ptr,   // [1] (per-row when slot_ids != 0)
    const int kv_cap,
    __global const int*    slot_ids,  // [M] per-row slot id, or null (single-state M rows)
    const long kv_stride               // ushort elements between consecutive slot caches
) {
    int hq = get_group_id(0);
    int m  = get_group_id(1);
    int lid = get_local_id(0); // 0..127
    int sg  = lid >> 4;        // 0..7
    int lane = lid & 15;
    int hkv = hq / 3;

    const bool per_slot = (slot_ids != 0);
    const int sidx = per_slot ? slot_ids[m] : 0;
    __global const ushort* kc = k_cache + sidx * kv_stride;
    __global const ushort* vc = v_cache + sidx * kv_stride;
    int q_pos = per_slot ? pos_ptr[m] : (pos_ptr[0] + m);
    int k_min = max(0, q_pos - 1023);
    int k_tot = q_pos - k_min + 1;
    int chunk = (k_tot + 7) >> 3;
    int ks = k_min + sg * chunk;
    int ke = min(q_pos + 1, ks + chunk);

    const float qk_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;

    __global const uint4* qp = (__global const uint4*)(q_in + ((long)m * 24 + hq) * 128);
    float8 qv = unpack_bf16_8(qp[lane]) * qk_scale_log2;
    __global const ushort* rb = rel_bias + ((long)m * 24 + hq) * 1024;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float8 acc = (float8)(0.0f);

    int slot = (ks < ke) ? (ks % kv_cap) : 0;
    for (int kp = ks; kp < ke; ++kp) {
        long kv_off = ((long)hkv * kv_cap + slot) * 128;
        float8 kv = unpack_bf16_8(((__global const uint4*)(kc + kv_off))[lane]);
        float s = sub_group_reduce_add(dot8(qv, kv)) + bf16_to_f32(rb[q_pos - kp]) * LOG2E;
        float m_new = fmax(m_i, s);
        float alpha = native_exp2(m_i - m_new);
        float p     = native_exp2(s - m_new);
        l_i = fma(l_i, alpha, p);
        m_i = m_new;
        float8 vv = unpack_bf16_8(((__global const uint4*)(vc + kv_off))[lane]);
        acc = fma(acc, (float8)(alpha), vv * p);
        slot = (slot + 1 == kv_cap) ? 0 : slot + 1;
    }

    __local float s_o[8][128];
    __local float s_lse[8];
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float8 out_v = acc * inv_l;
    int d0 = lane * 8;
    s_o[sg][d0 + 0] = out_v.s0; s_o[sg][d0 + 1] = out_v.s1;
    s_o[sg][d0 + 2] = out_v.s2; s_o[sg][d0 + 3] = out_v.s3;
    s_o[sg][d0 + 4] = out_v.s4; s_o[sg][d0 + 5] = out_v.s5;
    s_o[sg][d0 + 6] = out_v.s6; s_o[sg][d0 + 7] = out_v.s7;
    if (lane == 0) s_lse[sg] = (l_i > 0.0f) ? ((m_i + native_log2(l_i)) * LN2) : -INFINITY;
    barrier(CLK_LOCAL_MEM_FENCE);

    float lse_max = -INFINITY;
    #pragma unroll
    for (int s = 0; s < 8; ++s) lse_max = fmax(lse_max, s_lse[s]);
    float w_sum = 0.0f;
    float o = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        float l = s_lse[s];
        if (l > -1e30f) {
            float w = exp(l - lse_max);
            w_sum += w;
            o = fma(w, s_o[s][lid], o);
        }
    }
    o = (w_sum > 0.0f) ? (o / w_sum) : 0.0f;
    float lse = (w_sum > 0.0f) ? (lse_max + log(w_sum)) : -INFINITY;
    float g = bf16_to_f32(qside_in[(long)m * 6552 + 3456 + (long)hq * 128 + lid]);
    float sk = bf16_to_f32(qside_in[(long)m * 6552 + 6528 + hq]);
    out[((long)m * 24 + hq) * 128 + lid] = f32_to_bf16((o * sigmoid_f32(g)) * sigmoid_f32(lse - sk));
}

#define INK2_AR_MAX_SRC 6

// ============================================================================
// 25. FUSION #3A: Attn Short Conv + MLP AttnRes Mix (M=1 fast single-WG fusion!)
// Grid: (1) WG of 256 threads (9 elems/thread = 2304 exact, keeps attn_out in registers!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_sconv_attn_res_m1(
    __global const ushort* x_in,       // [1, D] attn_partial
    __global const ushort* conv_w,     // [D, 4]
    __global ushort*       ring,       // [16, D]
    __global ushort*       conv_out,   // [1, D] (written for residual later!)
    __global const ushort* stack,      // [N_STACK, D]
    __global const ushort* partial,    // [1, D] (used if !first)
    __global const float*  query,      // [D]
    __global const ushort* norm_w,     // [D]
    __global ushort*       out_bf16,
    __global float*        out_fp32,
    __global const int*    pos_ptr,
    const int D,
    const int n_stack,                 // num_blocks + (first ? 1 : 0)
    const int is_first,
    const int apply_norm,
    const float eps
) {
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int pos0 = pos_ptr[0];
    const float scale = 0.4472135955f;

    // Loads only in the first loops, stores after them: a store in between keeps the compiler from issuing
    // the next element's loads early (possible aliasing) and serializes 9 memory round trips.
    float yv[9];
    float qv[9];
    ushort cur_bv[9], yb_v[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        qv[i] = query[c];
        ushort cur_b = x_in[c];
        float cur = bf16_to_f32(cur_b);
        float p3 = (pos0 >= 3) ? bf16_to_f32(ring[(long)((pos0 - 3) & 15) * D + c]) : 0.0f;
        float p2 = (pos0 >= 2) ? bf16_to_f32(ring[(long)((pos0 - 2) & 15) * D + c]) : 0.0f;
        float p1 = (pos0 >= 1) ? bf16_to_f32(ring[(long)((pos0 - 1) & 15) * D + c]) : 0.0f;
        float acc = bf16_to_f32(conv_w[(long)c * 4 + 0]) * p3;
        acc = fma(bf16_to_f32(conv_w[(long)c * 4 + 1]), p2, acc);
        acc = fma(bf16_to_f32(conv_w[(long)c * 4 + 2]), p1, acc);
        acc = fma(bf16_to_f32(conv_w[(long)c * 4 + 3]), cur, acc);
        ushort yb = f32_to_bf16((acc + cur) * scale);
        cur_bv[i] = cur_b;
        yb_v[i] = yb;
        yv[i] = bf16_to_f32(yb);
    }
    float lastv[9];   // AttnRes source n_stack: y (first) or partial + y
    ushort nwv[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        lastv[i] = is_first ? yv[i] : (bf16_to_f32(partial[c]) + yv[i]);
        nwv[i] = apply_norm ? norm_w[c] : (ushort)0;
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        ring[(long)(pos0 & 15) * D + c] = cur_bv[i];
        conv_out[c] = yb_v[i];
    }

    // All sources in one pass (no barrier per source; their loads overlap), then SG n reduces source n:
    // same reduction order as a per-source loop. n_src <= INK2_AR_MAX_SRC (stack_buf_ holds 5 slots).
    __local float s_sq[16], s_ar_sq[INK2_AR_MAX_SRC][16], s_ar_dot[INK2_AR_MAX_SRC][16], s_logits[8], s_inv_rms[8], s_probs[8];
    int n_src = n_stack + 1;
    #pragma unroll
    for (int n = 0; n < INK2_AR_MAX_SRC; ++n) {
        if (n < n_src) {
            float sq = 0.0f, dt = 0.0f;
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                int c = lid + i * 256;
                float x = (n < n_stack) ? bf16_to_f32(stack[(long)n * D + c]) : lastv[i];
                sq = fma(x, x, sq);
                dt = fma(qv[i], x, dt);
            }
            sq = sub_group_reduce_add(sq);
            dt = sub_group_reduce_add(dt);
            if (lane == 0) { s_ar_sq[n][sg] = sq; s_ar_dot[n][sg] = dt; }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < n_src) {
        float tsq = sub_group_reduce_add(s_ar_sq[sg][lane]);
        float tdt = sub_group_reduce_add(s_ar_dot[sg][lane]);
        if (lane == 0) {
            float rstd = rsqrt(fma(tsq, 1.0f / (float)D, eps));
            s_inv_rms[sg] = rstd;
            s_logits[sg] = tdt * rstd;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float mx = s_logits[0];
        for (int n = 1; n < n_src; ++n) mx = fmax(mx, s_logits[n]);
        float psum = 0.0f;
        for (int n = 0; n < n_src; ++n) { s_probs[n] = exp(s_logits[n] - mx); psum += s_probs[n]; }
        float inv_s = 1.0f / psum;
        for (int n = 0; n < n_src; ++n) s_probs[n] = (s_probs[n] * inv_s) * s_inv_rms[n];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[9] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (int n = 0; n < n_src; ++n) {
        float w = s_probs[n];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int c = lid + i * 256;
            float x = (n < n_stack) ? bf16_to_f32(stack[(long)n * D + c]) : lastv[i];
            acc[i] = fma(w, x, acc[i]);
        }
    }
    if (apply_norm) {
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 9; ++i) sq = fma(acc[i], acc[i], sq);
        sq = sub_group_reduce_add(sq);
        if (lane == 0) s_sq[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float tot = sub_group_reduce_add(s_sq[lane]);
            if (lane == 0) s_sq[0] = rsqrt(tot / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float rstd = s_sq[0];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int c = lid + i * 256;
            out_bf16[c] = f32_to_bf16((acc[i] * rstd) * bf16_to_f32(nwv[i]));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 9; ++i) out_fp32[lid + i * 256] = acc[i];
    }
}

// ============================================================================
// 26. FUSION #3B: MoE Top-8 Weighted Reduce + MLP Short Conv + Residual + Next AttnRes (M=1!)
// Grid: (Q) WGs of 256 threads (Q=1 only; q_idx==0 writes ring & stack[num_blocks]!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_moe_reduce_sconv_attnres_m1(
    __global const ushort* Part,       // [8, D]
    __global const float*  weights,    // [8]
    __global const ushort* conv_w,     // [D, 4]
    __global ushort*       ring,       // [16, D]
    __global ushort*       stack,      // [5, D] (writes stack[num_blocks]!)
    __global const ushort* attn_out,   // [D]
    __global const ushort* residual,   // [D] (used if has_res)
    __global const float*  queries,    // [Q, D]
    __global const ushort* norm_w,     // [Q, D]
    __global ushort*       out_bf16,   // [Q, D]
    __global float*        out_fp32,   // [Q, D]
    __global const int*    pos_ptr,
    const int D,
    const int num_blocks,              // AFTER increment if first!
    const int has_res,
    const int do_attn_res,             // 0 if next visit restarts a pass!
    const int apply_norm,
    const float eps
) {
    int q_idx = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int pos0 = pos_ptr[0];
    const float scale = 0.4472135955f;

    float w_r[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) w_r[s] = weights[s];

    float npv[9];
    ushort cur_bv[9], npb_v[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        float tot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) tot = fma(bf16_to_f32(Part[(long)s * D + c]), w_r[s], tot);
        ushort cur_b = f32_to_bf16(tot);
        float cur = bf16_to_f32(cur_b);
        float p3 = (pos0 >= 3) ? bf16_to_f32(ring[(long)((pos0 - 3) & 15) * D + c]) : 0.0f;
        float p2 = (pos0 >= 2) ? bf16_to_f32(ring[(long)((pos0 - 2) & 15) * D + c]) : 0.0f;
        float p1 = (pos0 >= 1) ? bf16_to_f32(ring[(long)((pos0 - 1) & 15) * D + c]) : 0.0f;
        float acc = bf16_to_f32(conv_w[(long)c * 4 + 0]) * p3;
        acc = fma(bf16_to_f32(conv_w[(long)c * 4 + 1]), p2, acc);
        acc = fma(bf16_to_f32(conv_w[(long)c * 4 + 2]), p1, acc);
        acc = fma(bf16_to_f32(conv_w[(long)c * 4 + 3]), cur, acc);
        float y = bf16_round((acc + cur) * scale);
        float a = bf16_to_f32(attn_out[c]);
        if (has_res) a = bf16_to_f32(residual[c]) + a;
        ushort npb = f32_to_bf16(a + y);
        cur_bv[i] = cur_b;
        npb_v[i] = npb;
        npv[i] = bf16_to_f32(npb);
    }
    // Stores after all loads (see ink2_sconv_attn_res_m1).
    if (q_idx == 0) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int c = lid + i * 256;
            ring[(long)(pos0 & 15) * D + c] = cur_bv[i];
            stack[(long)num_blocks * D + c] = npb_v[i];
        }
    }
    if (!do_attn_res) return;

    __global const float* q_ptr = queries + (long)q_idx * D;
    float qv[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) qv[i] = q_ptr[lid + i * 256];

    // All sources in one pass (no barrier per source; their loads overlap), then SG n reduces source n:
    // same reduction order as a per-source loop. n_src <= INK2_AR_MAX_SRC (stack_buf_ holds 5 slots).
    __local float s_sq[16], s_ar_sq[INK2_AR_MAX_SRC][16], s_ar_dot[INK2_AR_MAX_SRC][16], s_logits[8], s_inv_rms[8], s_probs[8];
    int n_src = num_blocks + 1;
    #pragma unroll
    for (int n = 0; n < INK2_AR_MAX_SRC; ++n) {
        if (n < n_src) {
            float sq = 0.0f, dt = 0.0f;
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                int c = lid + i * 256;
                float x = (n < num_blocks) ? bf16_to_f32(stack[(long)n * D + c]) : npv[i];
                sq = fma(x, x, sq);
                dt = fma(qv[i], x, dt);
            }
            sq = sub_group_reduce_add(sq);
            dt = sub_group_reduce_add(dt);
            if (lane == 0) { s_ar_sq[n][sg] = sq; s_ar_dot[n][sg] = dt; }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < n_src) {
        float tsq = sub_group_reduce_add(s_ar_sq[sg][lane]);
        float tdt = sub_group_reduce_add(s_ar_dot[sg][lane]);
        if (lane == 0) {
            float rstd = rsqrt(fma(tsq, 1.0f / (float)D, eps));
            s_inv_rms[sg] = rstd;
            s_logits[sg] = tdt * rstd;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float mx = s_logits[0];
        for (int n = 1; n < n_src; ++n) mx = fmax(mx, s_logits[n]);
        float psum = 0.0f;
        for (int n = 0; n < n_src; ++n) { s_probs[n] = exp(s_logits[n] - mx); psum += s_probs[n]; }
        float inv_s = 1.0f / psum;
        for (int n = 0; n < n_src; ++n) s_probs[n] = (s_probs[n] * inv_s) * s_inv_rms[n];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[9] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (int n = 0; n < n_src; ++n) {
        float w = s_probs[n];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int c = lid + i * 256;
            float x = (n < num_blocks) ? bf16_to_f32(stack[(long)n * D + c]) : npv[i];
            acc[i] = fma(w, x, acc[i]);
        }
    }
    long out_off = (long)q_idx * D;
    ushort nwv[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) nwv[i] = apply_norm ? norm_w[out_off + lid + i * 256] : (ushort)0;
    if (apply_norm) {
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 9; ++i) sq = fma(acc[i], acc[i], sq);
        sq = sub_group_reduce_add(sq);
        if (lane == 0) s_sq[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float tot = sub_group_reduce_add(s_sq[lane]);
            if (lane == 0) s_sq[0] = rsqrt(tot / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float rstd = s_sq[0];
        __global ushort* dst = out_bf16 + out_off;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int c = lid + i * 256;
            dst[c] = f32_to_bf16((acc[i] * rstd) * bf16_to_f32(nwv[i]));
        }
    } else {
        __global float* dst = out_fp32 + out_off;
        #pragma unroll
        for (int i = 0; i < 9; ++i) dst[lid + i * 256] = acc[i];
    }
}

// ============================================================================
// 27. FUSION #4: Fused Message AttnRes (bank[0..1]) + Pair RMSNorm (streams 0..2)!
// Grid: (4, M) WGs of 256 threads (all 4 write messages_fp32[s]; s<3 also write pair_bf16[s]!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_msg_pair_rms(
    __global const ushort* bank,        // [2, M, D]
    __global const float*  msg_queries, // [4, D]
    __global const float*  dest,        // [1 or 3, M, D]
    __global float*        msg_out,     // [4, M, D]
    __global ushort*       pair_out,    // [3, M, 2*D]
    const long dest_stride_s,
    const int M,
    const int D,
    const float eps
) {
    int s = get_group_id(0);
    int m = get_group_id(1);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    long row_off = (long)m * D;
    long stride_s = (long)M * D;

    __global const float* q_ptr = msg_queries + (long)s * D;
    float b0[9], b1[9], qv[9];
    float sq0 = 0.f, dt0 = 0.f, sq1 = 0.f, dt1 = 0.f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        float x0 = bf16_to_f32(bank[row_off + c]);
        float x1 = bf16_to_f32(bank[stride_s + row_off + c]);
        float q  = q_ptr[c];
        b0[i] = x0; b1[i] = x1; qv[i] = q;
        sq0 = fma(x0, x0, sq0); dt0 = fma(q, x0, dt0);
        sq1 = fma(x1, x1, sq1); dt1 = fma(q, x1, dt1);
    }
    sq0 = sub_group_reduce_add(sq0); dt0 = sub_group_reduce_add(dt0);
    sq1 = sub_group_reduce_add(sq1); dt1 = sub_group_reduce_add(dt1);
    __local float s0[16], d0[16], s1[16], d1[16], w01[2];
    if (lane == 0) { s0[sg] = sq0; d0[sg] = dt0; s1[sg] = sq1; d1[sg] = dt1; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float ts0 = sub_group_reduce_add(s0[lane]);
        float td0 = sub_group_reduce_add(d0[lane]);
        float ts1 = sub_group_reduce_add(s1[lane]);
        float td1 = sub_group_reduce_add(d1[lane]);
        if (lane == 0) {
            float r0 = rsqrt(fma(ts0, 1.0f / (float)D, eps));
            float r1 = rsqrt(fma(ts1, 1.0f / (float)D, eps));
            float l0 = td0 * r0;
            float l1 = td1 * r1;
            float mx = fmax(l0, l1);
            float p0 = exp(l0 - mx), p1 = exp(l1 - mx);
            float inv = 1.0f / (p0 + p1);
            w01[0] = (p0 * inv) * r0;
            w01[1] = (p1 * inv) * r1;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float w0 = w01[0], w1 = w01[1];

    __global float* mp = msg_out + ((long)s * M + m) * D;
    float mv[9];
    float msq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        float mv_i = fma(w0, b0[i], w1 * b1[i]);
        mv[i] = mv_i;
        mp[c] = mv_i;
        msq = fma(mv_i, mv_i, msq);
    }
    if (s >= 3) return;

    __global const float* dp = dest + (long)s * dest_stride_s + row_off;
    float dv[9];
    float dsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        float d = dp[c];
        dv[i] = d;
        dsq = fma(d, d, dsq);
    }
    dsq = sub_group_reduce_add(dsq);
    msq = sub_group_reduce_add(msq);
    if (lane == 0) { s0[sg] = dsq; s1[sg] = msq; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float td = sub_group_reduce_add(s0[lane]);
        float tm = sub_group_reduce_add(s1[lane]);
        if (lane == 0) {
            w01[0] = rsqrt(td / (float)D + eps);
            w01[1] = rsqrt(tm / (float)D + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float dr = w01[0], mr = w01[1];
    __global ushort* dst = pair_out + ((long)s * M + m) * (2 * D);
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        dst[c]     = f32_to_bf16(dv[i] * dr);
        dst[D + c] = f32_to_bf16(mv[i] * mr);
    }
}

#ifndef INKLING2_DECODE128_ONLY
// ============================================================================
// 28. GPU Expert Route Grouper for M <= 16 (max 128 routes, 1 WG of 128 threads, ~2 us!)
// Groups router_ids[0..M*8-1] by expert so each unique expert weight is read ONCE!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_moe_group_routes(
    __global const int* router_ids,    // [M * 8]
    __global int*       unique_exp,    // [128]
    __global int*       exp_start,     // [128]
    __global int*       exp_len,       // [128]
    __global int*       sorted_routes, // [M * 8]
    __global int*       num_unique,    // [1]
    const int n_routes                 // M * 8 (any M >= 2)
) {
    int lid = get_local_id(0); // 0..127
    int sg = lid >> 4;
    int lane = lid & 15;
    __local int s_cnt[128];
    __local int s_off[128];
    __local int s_sg_u[8];
    __local int s_sg_c[8];

    s_cnt[lid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int r = lid; r < n_routes; r += 128) {
        int e = router_ids[r];
        if (e >= 0 && e < 128) atomic_inc(&s_cnt[e]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int c = s_cnt[lid];
    int has = (c > 0) ? 1 : 0;
    int u_local = sub_group_scan_exclusive_add(has);
    int c_local = sub_group_scan_exclusive_add(c);
    if (lane == 15) {
        s_sg_u[sg] = u_local + has;
        s_sg_c[sg] = c_local + c;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        int su = (lane < 8) ? s_sg_u[lane] : 0;
        int sc = (lane < 8) ? s_sg_c[lane] : 0;
        int pu = sub_group_scan_exclusive_add(su);
        int pc = sub_group_scan_exclusive_add(sc);
        if (lane == 7) num_unique[0] = pu + su;
        if (lane < 8) {
            s_sg_u[lane] = pu;
            s_sg_c[lane] = pc;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int u_idx = s_sg_u[sg] + u_local;
    int c_off = s_sg_c[sg] + c_local;
    s_off[lid] = c_off;
    if (has) {
        unique_exp[u_idx] = lid;
        exp_start[u_idx]  = c_off;
        exp_len[u_idx]    = c;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int r = lid; r < n_routes; r += 128) {
        int e = router_ids[r];
        if (e >= 0 && e < 128) {
            int pos = atomic_inc(&s_off[e]);
            sorted_routes[pos] = r;
        }
    }
}

// ============================================================================
// 29. Expert-Grouped NVFP4 MoE W13 + Softcapped SwiGLU (low-GRF, zero-branch cnt=1/2/3/4!)
// Grid: (1152 / 4 = 288, max_unique = min(128, M * 8)) WGs of 64 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_nvfp4_moe_w13_grouped(
    __global const ushort* X,             // [M, 2304]
    __global const int*    unique_exp,    // [num_u]
    __global const int*    exp_start,     // [num_u]
    __global const int*    exp_len,       // [num_u]
    __global const int*    sorted_routes, // [M * 8]
    __global const int*    num_unique,    // [1]
    __global const uchar*  W13,           // [128, 2304, 1152]
    __global const uchar*  S13,           // [128, 2304, 144]
    __global const float*  outer_scale,   // [128]
    __global ushort*       Act,           // [M * 8, 1152]
    const int inter_size,
    const int K,
    const float gate_cap,
    const float up_cap
) {
    int u = get_group_id(1);
    if (u >= num_unique[0]) return;
    int wg_j = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int j = wg_j * 4 + sg;
    if (j >= inter_size) return;

    int expert = unique_exp[u];
    int r0 = exp_start[u];
    int cnt = exp_len[u];
    int n_rows = inter_size * 2;
    long g_row = (long)expert * n_rows + (long)(j * 2);
    long u_row = g_row + 1;
    int half_k = K >> 1;
    int n_grp = K >> 4;

    __global const uint2* wg_ptr = (__global const uint2*)(W13 + g_row * half_k);
    __global const uint2* wu_ptr = (__global const uint2*)(W13 + u_row * half_k);
    __global const uchar* sg_ptr = S13 + g_row * n_grp;
    __global const uchar* su_ptr = S13 + u_row * n_grp;
    float outer = outer_scale[expert];

    if (cnt == 1) {
        int route = sorted_routes[r0];
        __global const uint4* x_ptr = (__global const uint4*)(X + (long)(route >> 3) * K);
        float acc_g = 0.0f, acc_u = 0.0f;
        #pragma unroll 3
        for (int g0 = 0; g0 < n_grp; g0 += 16) {
            int g = g0 + lane;
            float8 xa = unpack_bf16_8(x_ptr[g * 2]);
            float8 xb = unpack_bf16_8(x_ptr[g * 2 + 1]);
            uint2 pk = wg_ptr[g]; float s = f16_e4m3((uint)sg_ptr[g]);
            acc_g = fma(ink2_e2m1_dot16(pk, xa, xb), s, acc_g);
            pk = wu_ptr[g]; s = f16_e4m3((uint)su_ptr[g]);
            acc_u = fma(ink2_e2m1_dot16(pk, xa, xb), s, acc_u);
        }
        float gv = bf16_round(sub_group_reduce_add(acc_g) * outer);
        float uv = bf16_round(sub_group_reduce_add(acc_u) * outer);
        if (lane == 0) Act[(long)route * inter_size + j] = f32_to_bf16(swiglu_softcap(gv, uv, gate_cap, up_cap));
        return;
    }

    if (cnt == 2) {
        int r_0 = sorted_routes[r0], r_1 = sorted_routes[r0 + 1];
        __global const uint4* xp0 = (__global const uint4*)(X + (long)(r_0 >> 3) * K);
        __global const uint4* xp1 = (__global const uint4*)(X + (long)(r_1 >> 3) * K);
        float g_0 = 0.f, g_1 = 0.f, u_0 = 0.f, u_1 = 0.f;
        #pragma unroll 3
        for (int g0 = 0; g0 < n_grp; g0 += 16) {
            int g = g0 + lane;
            uint2 pkg = wg_ptr[g]; float sgv = f16_e4m3((uint)sg_ptr[g]);
            float16 wg16 = ink2_e2m1_dec16(pkg);
            uint2 pku = wu_ptr[g]; float suv = f16_e4m3((uint)su_ptr[g]);
            float16 wu16 = ink2_e2m1_dec16(pku);
            float8 xa = unpack_bf16_8(xp0[g*2]), xb = unpack_bf16_8(xp0[g*2+1]);
            g_0 = fma(ink2_dot16w(wg16, xa, xb), sgv, g_0);
            u_0 = fma(ink2_dot16w(wu16, xa, xb), suv, u_0);
            xa = unpack_bf16_8(xp1[g*2]); xb = unpack_bf16_8(xp1[g*2+1]);
            g_1 = fma(ink2_dot16w(wg16, xa, xb), sgv, g_1);
            u_1 = fma(ink2_dot16w(wu16, xa, xb), suv, u_1);
        }
        float gv0 = bf16_round(sub_group_reduce_add(g_0) * outer), uv0 = bf16_round(sub_group_reduce_add(u_0) * outer);
        float gv1 = bf16_round(sub_group_reduce_add(g_1) * outer), uv1 = bf16_round(sub_group_reduce_add(u_1) * outer);
        if (lane == 0) {
            Act[(long)r_0 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv0, uv0, gate_cap, up_cap));
            Act[(long)r_1 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv1, uv1, gate_cap, up_cap));
        }
        return;
    }

    if (cnt == 3) {
        int r_0 = sorted_routes[r0], r_1 = sorted_routes[r0 + 1], r_2 = sorted_routes[r0 + 2];
        __global const uint4* xp0 = (__global const uint4*)(X + (long)(r_0 >> 3) * K);
        __global const uint4* xp1 = (__global const uint4*)(X + (long)(r_1 >> 3) * K);
        __global const uint4* xp2 = (__global const uint4*)(X + (long)(r_2 >> 3) * K);
        float g_0 = 0.f, g_1 = 0.f, g_2 = 0.f, u_0 = 0.f, u_1 = 0.f, u_2 = 0.f;
        #pragma unroll 3
        for (int g0 = 0; g0 < n_grp; g0 += 16) {
            int g = g0 + lane;
            uint2 pkg = wg_ptr[g]; float sgv = f16_e4m3((uint)sg_ptr[g]);
            float16 wg16 = ink2_e2m1_dec16(pkg);
            uint2 pku = wu_ptr[g]; float suv = f16_e4m3((uint)su_ptr[g]);
            float16 wu16 = ink2_e2m1_dec16(pku);
            float8 xa = unpack_bf16_8(xp0[g*2]), xb = unpack_bf16_8(xp0[g*2+1]);
            g_0 = fma(ink2_dot16w(wg16, xa, xb), sgv, g_0);
            u_0 = fma(ink2_dot16w(wu16, xa, xb), suv, u_0);
            xa = unpack_bf16_8(xp1[g*2]); xb = unpack_bf16_8(xp1[g*2+1]);
            g_1 = fma(ink2_dot16w(wg16, xa, xb), sgv, g_1);
            u_1 = fma(ink2_dot16w(wu16, xa, xb), suv, u_1);
            xa = unpack_bf16_8(xp2[g*2]); xb = unpack_bf16_8(xp2[g*2+1]);
            g_2 = fma(ink2_dot16w(wg16, xa, xb), sgv, g_2);
            u_2 = fma(ink2_dot16w(wu16, xa, xb), suv, u_2);
        }
        float gv0 = bf16_round(sub_group_reduce_add(g_0) * outer), uv0 = bf16_round(sub_group_reduce_add(u_0) * outer);
        float gv1 = bf16_round(sub_group_reduce_add(g_1) * outer), uv1 = bf16_round(sub_group_reduce_add(u_1) * outer);
        float gv2 = bf16_round(sub_group_reduce_add(g_2) * outer), uv2 = bf16_round(sub_group_reduce_add(u_2) * outer);
        if (lane == 0) {
            Act[(long)r_0 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv0, uv0, gate_cap, up_cap));
            Act[(long)r_1 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv1, uv1, gate_cap, up_cap));
            Act[(long)r_2 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv2, uv2, gate_cap, up_cap));
        }
        return;
    }

    for (int base = 0; base < cnt; base += 4) {
        int cb = min(4, cnt - base);
        int r_0 = sorted_routes[r0 + base + 0];
        int r_1 = (cb > 1) ? sorted_routes[r0 + base + 1] : r_0;
        int r_2 = (cb > 2) ? sorted_routes[r0 + base + 2] : r_0;
        int r_3 = (cb > 3) ? sorted_routes[r0 + base + 3] : r_0;
        __global const uint4* xp0 = (__global const uint4*)(X + (long)(r_0 >> 3) * K);
        __global const uint4* xp1 = (__global const uint4*)(X + (long)(r_1 >> 3) * K);
        __global const uint4* xp2 = (__global const uint4*)(X + (long)(r_2 >> 3) * K);
        __global const uint4* xp3 = (__global const uint4*)(X + (long)(r_3 >> 3) * K);
        float g_0 = 0.f, g_1 = 0.f, g_2 = 0.f, g_3 = 0.f;
        float u_0 = 0.f, u_1 = 0.f, u_2 = 0.f, u_3 = 0.f;
        #pragma unroll 3
        for (int g0 = 0; g0 < n_grp; g0 += 16) {
            int g = g0 + lane;
            uint2 pkg = wg_ptr[g]; float sgv = f16_e4m3((uint)sg_ptr[g]);
            float16 wg16 = ink2_e2m1_dec16(pkg);
            uint2 pku = wu_ptr[g]; float suv = f16_e4m3((uint)su_ptr[g]);
            float16 wu16 = ink2_e2m1_dec16(pku);
            float8 xa = unpack_bf16_8(xp0[g*2]), xb = unpack_bf16_8(xp0[g*2+1]);
            g_0 = fma(ink2_dot16w(wg16, xa, xb), sgv, g_0);
            u_0 = fma(ink2_dot16w(wu16, xa, xb), suv, u_0);
            xa = unpack_bf16_8(xp1[g*2]); xb = unpack_bf16_8(xp1[g*2+1]);
            g_1 = fma(ink2_dot16w(wg16, xa, xb), sgv, g_1);
            u_1 = fma(ink2_dot16w(wu16, xa, xb), suv, u_1);
            xa = unpack_bf16_8(xp2[g*2]); xb = unpack_bf16_8(xp2[g*2+1]);
            g_2 = fma(ink2_dot16w(wg16, xa, xb), sgv, g_2);
            u_2 = fma(ink2_dot16w(wu16, xa, xb), suv, u_2);
            xa = unpack_bf16_8(xp3[g*2]); xb = unpack_bf16_8(xp3[g*2+1]);
            g_3 = fma(ink2_dot16w(wg16, xa, xb), sgv, g_3);
            u_3 = fma(ink2_dot16w(wu16, xa, xb), suv, u_3);
        }
        float gv0 = bf16_round(sub_group_reduce_add(g_0) * outer), uv0 = bf16_round(sub_group_reduce_add(u_0) * outer);
        if (lane == 0) Act[(long)r_0 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv0, uv0, gate_cap, up_cap));
        if (cb > 1) {
            float gv1 = bf16_round(sub_group_reduce_add(g_1) * outer), uv1 = bf16_round(sub_group_reduce_add(u_1) * outer);
            if (lane == 0) Act[(long)r_1 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv1, uv1, gate_cap, up_cap));
        }
        if (cb > 2) {
            float gv2 = bf16_round(sub_group_reduce_add(g_2) * outer), uv2 = bf16_round(sub_group_reduce_add(u_2) * outer);
            if (lane == 0) Act[(long)r_2 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv2, uv2, gate_cap, up_cap));
        }
        if (cb > 3) {
            float gv3 = bf16_round(sub_group_reduce_add(g_3) * outer), uv3 = bf16_round(sub_group_reduce_add(u_3) * outer);
            if (lane == 0) Act[(long)r_3 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv3, uv3, gate_cap, up_cap));
        }
    }
}

// ============================================================================
// 30. Expert-Grouped NVFP4 MoE W2 (zero-branch cnt=1/2/3/4!)
// Grid: (2304 / 8 = 288, max_unique = min(128, M * 8)) WGs of 64 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_nvfp4_moe_w2_grouped(
    __global const ushort* Act,           // [M * 8, 1152]
    __global const int*    unique_exp,
    __global const int*    exp_start,
    __global const int*    exp_len,
    __global const int*    sorted_routes,
    __global const int*    num_unique,
    __global const uchar*  W2,            // [128, 2304, 576]
    __global const uchar*  S2,            // [128, 2304, 72]
    __global const float*  outer_scale,   // [128]
    __global ushort*       Part,          // [M * 8, 2304]
    const int N,
    const int K
) {
    int u = get_group_id(1);
    if (u >= num_unique[0]) return;
    int wg_n = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int sub_row = lane >> 3;
    int lane8 = lane & 7;
    int n = (wg_n * 4 + sg) * 2 + sub_row;
    if (n >= N) return;

    int expert = unique_exp[u];
    int r0 = exp_start[u];
    int cnt = exp_len[u];
    int half_k = K >> 1;
    int n_grp = K >> 4;
    long row = (long)expert * N + n;

    __global const uint2* w_ptr = (__global const uint2*)(W2 + row * half_k);
    __global const uchar* s_ptr = S2 + row * n_grp;
    float outer = outer_scale[expert];

    if (cnt == 1) {
        int route = sorted_routes[r0];
        __global const uint4* a_ptr = (__global const uint4*)(Act + (long)route * K);
        float acc = 0.0f;
        #pragma unroll 3
        for (int g0 = 0; g0 < n_grp; g0 += 8) {
            int g = g0 + lane8;
            uint2 pk = w_ptr[g]; float s = f16_e4m3((uint)s_ptr[g]);
            acc = fma(ink2_e2m1_dot16(pk, unpack_bf16_8(a_ptr[g*2]), unpack_bf16_8(a_ptr[g*2+1])), s, acc);
        }
        acc += intel_sub_group_shuffle_xor(acc, 4); acc += intel_sub_group_shuffle_xor(acc, 2); acc += intel_sub_group_shuffle_xor(acc, 1);
        if (lane8 == 0) Part[(long)route * N + n] = f32_to_bf16(acc * outer);
        return;
    }

    if (cnt == 2) {
        int r_0 = sorted_routes[r0], r_1 = sorted_routes[r0 + 1];
        __global const uint4* ap0 = (__global const uint4*)(Act + (long)r_0 * K);
        __global const uint4* ap1 = (__global const uint4*)(Act + (long)r_1 * K);
        float a0 = 0.f, a1 = 0.f;
        #pragma unroll 3
        for (int g0 = 0; g0 < n_grp; g0 += 8) {
            int g = g0 + lane8;
            uint2 pk = w_ptr[g]; float sc = f16_e4m3((uint)s_ptr[g]);
            float16 w16 = ink2_e2m1_dec16(pk);
            a0 = fma(ink2_dot16w(w16, unpack_bf16_8(ap0[g*2]), unpack_bf16_8(ap0[g*2+1])), sc, a0);
            a1 = fma(ink2_dot16w(w16, unpack_bf16_8(ap1[g*2]), unpack_bf16_8(ap1[g*2+1])), sc, a1);
        }
        a0 += intel_sub_group_shuffle_xor(a0, 4); a0 += intel_sub_group_shuffle_xor(a0, 2); a0 += intel_sub_group_shuffle_xor(a0, 1);
        a1 += intel_sub_group_shuffle_xor(a1, 4); a1 += intel_sub_group_shuffle_xor(a1, 2); a1 += intel_sub_group_shuffle_xor(a1, 1);
        if (lane8 == 0) {
            Part[(long)r_0 * N + n] = f32_to_bf16(a0 * outer);
            Part[(long)r_1 * N + n] = f32_to_bf16(a1 * outer);
        }
        return;
    }

    if (cnt == 3) {
        int r_0 = sorted_routes[r0], r_1 = sorted_routes[r0 + 1], r_2 = sorted_routes[r0 + 2];
        __global const uint4* ap0 = (__global const uint4*)(Act + (long)r_0 * K);
        __global const uint4* ap1 = (__global const uint4*)(Act + (long)r_1 * K);
        __global const uint4* ap2 = (__global const uint4*)(Act + (long)r_2 * K);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f;
        #pragma unroll 3
        for (int g0 = 0; g0 < n_grp; g0 += 8) {
            int g = g0 + lane8;
            uint2 pk = w_ptr[g]; float sc = f16_e4m3((uint)s_ptr[g]);
            float16 w16 = ink2_e2m1_dec16(pk);
            a0 = fma(ink2_dot16w(w16, unpack_bf16_8(ap0[g*2]), unpack_bf16_8(ap0[g*2+1])), sc, a0);
            a1 = fma(ink2_dot16w(w16, unpack_bf16_8(ap1[g*2]), unpack_bf16_8(ap1[g*2+1])), sc, a1);
            a2 = fma(ink2_dot16w(w16, unpack_bf16_8(ap2[g*2]), unpack_bf16_8(ap2[g*2+1])), sc, a2);
        }
        a0 += intel_sub_group_shuffle_xor(a0, 4); a0 += intel_sub_group_shuffle_xor(a0, 2); a0 += intel_sub_group_shuffle_xor(a0, 1);
        a1 += intel_sub_group_shuffle_xor(a1, 4); a1 += intel_sub_group_shuffle_xor(a1, 2); a1 += intel_sub_group_shuffle_xor(a1, 1);
        a2 += intel_sub_group_shuffle_xor(a2, 4); a2 += intel_sub_group_shuffle_xor(a2, 2); a2 += intel_sub_group_shuffle_xor(a2, 1);
        if (lane8 == 0) {
            Part[(long)r_0 * N + n] = f32_to_bf16(a0 * outer);
            Part[(long)r_1 * N + n] = f32_to_bf16(a1 * outer);
            Part[(long)r_2 * N + n] = f32_to_bf16(a2 * outer);
        }
        return;
    }

    for (int base = 0; base < cnt; base += 4) {
        int cb = min(4, cnt - base);
        int r_0 = sorted_routes[r0 + base + 0];
        int r_1 = (cb > 1) ? sorted_routes[r0 + base + 1] : r_0;
        int r_2 = (cb > 2) ? sorted_routes[r0 + base + 2] : r_0;
        int r_3 = (cb > 3) ? sorted_routes[r0 + base + 3] : r_0;
        __global const uint4* ap0 = (__global const uint4*)(Act + (long)r_0 * K);
        __global const uint4* ap1 = (__global const uint4*)(Act + (long)r_1 * K);
        __global const uint4* ap2 = (__global const uint4*)(Act + (long)r_2 * K);
        __global const uint4* ap3 = (__global const uint4*)(Act + (long)r_3 * K);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        #pragma unroll 3
        for (int g0 = 0; g0 < n_grp; g0 += 8) {
            int g = g0 + lane8;
            uint2 pk = w_ptr[g]; float sc = f16_e4m3((uint)s_ptr[g]);
            float16 w16 = ink2_e2m1_dec16(pk);
            a0 = fma(ink2_dot16w(w16, unpack_bf16_8(ap0[g*2]), unpack_bf16_8(ap0[g*2+1])), sc, a0);
            a1 = fma(ink2_dot16w(w16, unpack_bf16_8(ap1[g*2]), unpack_bf16_8(ap1[g*2+1])), sc, a1);
            a2 = fma(ink2_dot16w(w16, unpack_bf16_8(ap2[g*2]), unpack_bf16_8(ap2[g*2+1])), sc, a2);
            a3 = fma(ink2_dot16w(w16, unpack_bf16_8(ap3[g*2]), unpack_bf16_8(ap3[g*2+1])), sc, a3);
        }
        a0 += intel_sub_group_shuffle_xor(a0, 4); a0 += intel_sub_group_shuffle_xor(a0, 2); a0 += intel_sub_group_shuffle_xor(a0, 1);
        if (lane8 == 0) Part[(long)r_0 * N + n] = f32_to_bf16(a0 * outer);
        if (cb > 1) { a1 += intel_sub_group_shuffle_xor(a1, 4); a1 += intel_sub_group_shuffle_xor(a1, 2); a1 += intel_sub_group_shuffle_xor(a1, 1); if (lane8 == 0) Part[(long)r_1 * N + n] = f32_to_bf16(a1 * outer); }
        if (cb > 2) { a2 += intel_sub_group_shuffle_xor(a2, 4); a2 += intel_sub_group_shuffle_xor(a2, 2); a2 += intel_sub_group_shuffle_xor(a2, 1); if (lane8 == 0) Part[(long)r_2 * N + n] = f32_to_bf16(a2 * outer); }
        if (cb > 3) { a3 += intel_sub_group_shuffle_xor(a3, 4); a3 += intel_sub_group_shuffle_xor(a3, 2); a3 += intel_sub_group_shuffle_xor(a3, 1); if (lane8 == 0) Part[(long)r_3 * N + n] = f32_to_bf16(a3 * outer); }
    }
}

// ============================================================================
// 31. Expert-Grouped MXFP8 MoE W13 & W2 (ZERO indexed arrays! Pure scalar registers!)
// ============================================================================
// (unpack_e4m3_8 defined at top of file)

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_mxfp8_moe_w13_grouped(
    __global const ushort* X,
    __global const int*    unique_exp,
    __global const int*    exp_start,
    __global const int*    exp_len,
    __global const int*    sorted_routes,
    __global const int*    num_unique,
    __global const uchar*  W13,
    __global const uchar*  S13,
    __global ushort*       Act,
    const int inter_size,
    const int K,
    const float gate_cap,
    const float up_cap
) {
    int u = get_group_id(1);
    if (u >= num_unique[0]) return;
    int wg_j = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int j = wg_j * 4 + sg;
    if (j >= inter_size) return;

    int expert = unique_exp[u];
    int r0 = exp_start[u];
    int cnt = exp_len[u];
    int n_rows = inter_size * 2;
    long g_row = (long)expert * n_rows + (long)(j * 2);
    long u_row = g_row + 1;
    int n_grp = K >> 5;
    int n_u2  = K >> 3;

    __global const uint2* wg_ptr = (__global const uint2*)(W13 + g_row * K);
    __global const uint2* wu_ptr = (__global const uint2*)(W13 + u_row * K);
    __global const uchar* sg_ptr = S13 + g_row * n_grp;
    __global const uchar* su_ptr = S13 + u_row * n_grp;

    if (cnt == 1) {
        int route = sorted_routes[r0];
        __global const uint4* xp = (__global const uint4*)(X + (long)(route >> 3) * K);
        float g0 = 0.f, u0 = 0.f;
        #pragma unroll 3
        for (int b0 = 0; b0 < n_u2; b0 += 16) {
            int ui = b0 + lane;
            float8 xv = unpack_bf16_8(xp[ui]);
            g0 = fma(dot8(unpack_e4m3_8(wg_ptr[ui]), xv), mxfp8_scale((uint)sg_ptr[ui >> 2]), g0);
            u0 = fma(dot8(unpack_e4m3_8(wu_ptr[ui]), xv), mxfp8_scale((uint)su_ptr[ui >> 2]), u0);
        }
        float gv = bf16_round(sub_group_reduce_add(g0)), uv = bf16_round(sub_group_reduce_add(u0));
        if (lane == 0) Act[(long)route * inter_size + j] = f32_to_bf16(swiglu_softcap(gv, uv, gate_cap, up_cap));
        return;
    }

    if (cnt == 2) {
        int r_0 = sorted_routes[r0], r_1 = sorted_routes[r0 + 1];
        __global const uint4* xp0 = (__global const uint4*)(X + (long)(r_0 >> 3) * K);
        __global const uint4* xp1 = (__global const uint4*)(X + (long)(r_1 >> 3) * K);
        float g_0 = 0.f, g_1 = 0.f, u_0 = 0.f, u_1 = 0.f;
        #pragma unroll 3
        for (int b0 = 0; b0 < n_u2; b0 += 16) {
            int ui = b0 + lane;
            float8 w = unpack_e4m3_8(wg_ptr[ui]); float sv = mxfp8_scale((uint)sg_ptr[ui >> 2]);
            g_0 = fma(dot8(w, unpack_bf16_8(xp0[ui])), sv, g_0);
            g_1 = fma(dot8(w, unpack_bf16_8(xp1[ui])), sv, g_1);
            w = unpack_e4m3_8(wu_ptr[ui]); sv = mxfp8_scale((uint)su_ptr[ui >> 2]);
            u_0 = fma(dot8(w, unpack_bf16_8(xp0[ui])), sv, u_0);
            u_1 = fma(dot8(w, unpack_bf16_8(xp1[ui])), sv, u_1);
        }
        float gv0 = bf16_round(sub_group_reduce_add(g_0)), uv0 = bf16_round(sub_group_reduce_add(u_0));
        float gv1 = bf16_round(sub_group_reduce_add(g_1)), uv1 = bf16_round(sub_group_reduce_add(u_1));
        if (lane == 0) {
            Act[(long)r_0 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv0, uv0, gate_cap, up_cap));
            Act[(long)r_1 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv1, uv1, gate_cap, up_cap));
        }
        return;
    }

    for (int base = 0; base < cnt; base += 4) {
        int cb = min(4, cnt - base);
        int r_0 = sorted_routes[r0 + base + 0];
        int r_1 = (cb > 1) ? sorted_routes[r0 + base + 1] : r_0;
        int r_2 = (cb > 2) ? sorted_routes[r0 + base + 2] : r_0;
        int r_3 = (cb > 3) ? sorted_routes[r0 + base + 3] : r_0;
        __global const uint4* xp0 = (__global const uint4*)(X + (long)(r_0 >> 3) * K);
        __global const uint4* xp1 = (__global const uint4*)(X + (long)(r_1 >> 3) * K);
        __global const uint4* xp2 = (__global const uint4*)(X + (long)(r_2 >> 3) * K);
        __global const uint4* xp3 = (__global const uint4*)(X + (long)(r_3 >> 3) * K);
        float g_0 = 0.f, g_1 = 0.f, g_2 = 0.f, g_3 = 0.f;
        float u_0 = 0.f, u_1 = 0.f, u_2 = 0.f, u_3 = 0.f;
        #pragma unroll 3
        for (int b0 = 0; b0 < n_u2; b0 += 16) {
            int ui = b0 + lane;
            float8 w = unpack_e4m3_8(wg_ptr[ui]); float sv = mxfp8_scale((uint)sg_ptr[ui >> 2]);
            g_0 = fma(dot8(w, unpack_bf16_8(xp0[ui])), sv, g_0);
            g_1 = fma(dot8(w, unpack_bf16_8(xp1[ui])), sv, g_1);
            g_2 = fma(dot8(w, unpack_bf16_8(xp2[ui])), sv, g_2);
            g_3 = fma(dot8(w, unpack_bf16_8(xp3[ui])), sv, g_3);
            w = unpack_e4m3_8(wu_ptr[ui]); sv = mxfp8_scale((uint)su_ptr[ui >> 2]);
            u_0 = fma(dot8(w, unpack_bf16_8(xp0[ui])), sv, u_0);
            u_1 = fma(dot8(w, unpack_bf16_8(xp1[ui])), sv, u_1);
            u_2 = fma(dot8(w, unpack_bf16_8(xp2[ui])), sv, u_2);
            u_3 = fma(dot8(w, unpack_bf16_8(xp3[ui])), sv, u_3);
        }
        float gv0 = bf16_round(sub_group_reduce_add(g_0)), uv0 = bf16_round(sub_group_reduce_add(u_0));
        if (lane == 0) Act[(long)r_0 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv0, uv0, gate_cap, up_cap));
        if (cb > 1) { float gv1 = bf16_round(sub_group_reduce_add(g_1)), uv1 = bf16_round(sub_group_reduce_add(u_1)); if (lane == 0) Act[(long)r_1 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv1, uv1, gate_cap, up_cap)); }
        if (cb > 2) { float gv2 = bf16_round(sub_group_reduce_add(g_2)), uv2 = bf16_round(sub_group_reduce_add(u_2)); if (lane == 0) Act[(long)r_2 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv2, uv2, gate_cap, up_cap)); }
        if (cb > 3) { float gv3 = bf16_round(sub_group_reduce_add(g_3)), uv3 = bf16_round(sub_group_reduce_add(u_3)); if (lane == 0) Act[(long)r_3 * inter_size + j] = f32_to_bf16(swiglu_softcap(gv3, uv3, gate_cap, up_cap)); }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_mxfp8_moe_w2_grouped(
    __global const ushort* Act,
    __global const int*    unique_exp,
    __global const int*    exp_start,
    __global const int*    exp_len,
    __global const int*    sorted_routes,
    __global const int*    num_unique,
    __global const uchar*  W2,
    __global const uchar*  S2,
    __global ushort*       Part,
    const int N,
    const int K
) {
    int u = get_group_id(1);
    if (u >= num_unique[0]) return;
    int wg_n = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int n = wg_n * 4 + sg;
    if (n >= N) return;

    int expert = unique_exp[u];
    int r0 = exp_start[u];
    int cnt = exp_len[u];
    int n_grp = K >> 5;
    int n_u2  = K >> 3;
    long row = (long)expert * N + n;

    __global const uint2* w_ptr = (__global const uint2*)(W2 + row * K);
    __global const uchar* s_ptr = S2 + row * n_grp;

    if (cnt == 1) {
        int route = sorted_routes[r0];
        __global const uint4* ap = (__global const uint4*)(Act + (long)route * K);
        float a0 = 0.f;
        #pragma unroll 3
        for (int b0 = 0; b0 < n_u2; b0 += 16) {
            int ui = b0 + lane;
            a0 = fma(dot8(unpack_e4m3_8(w_ptr[ui]), unpack_bf16_8(ap[ui])), mxfp8_scale((uint)s_ptr[ui >> 2]), a0);
        }
        float v = sub_group_reduce_add(a0);
        if (lane == 0) Part[(long)route * N + n] = f32_to_bf16(v);
        return;
    }

    if (cnt == 2) {
        int r_0 = sorted_routes[r0], r_1 = sorted_routes[r0 + 1];
        __global const uint4* ap0 = (__global const uint4*)(Act + (long)r_0 * K);
        __global const uint4* ap1 = (__global const uint4*)(Act + (long)r_1 * K);
        float a0 = 0.f, a1 = 0.f;
        #pragma unroll 3
        for (int b0 = 0; b0 < n_u2; b0 += 16) {
            int ui = b0 + lane;
            float8 w = unpack_e4m3_8(w_ptr[ui]); float sv = mxfp8_scale((uint)s_ptr[ui >> 2]);
            a0 = fma(dot8(w, unpack_bf16_8(ap0[ui])), sv, a0);
            a1 = fma(dot8(w, unpack_bf16_8(ap1[ui])), sv, a1);
        }
        float v0 = sub_group_reduce_add(a0), v1 = sub_group_reduce_add(a1);
        if (lane == 0) {
            Part[(long)r_0 * N + n] = f32_to_bf16(v0);
            Part[(long)r_1 * N + n] = f32_to_bf16(v1);
        }
        return;
    }

    for (int base = 0; base < cnt; base += 4) {
        int cb = min(4, cnt - base);
        int r_0 = sorted_routes[r0 + base + 0];
        int r_1 = (cb > 1) ? sorted_routes[r0 + base + 1] : r_0;
        int r_2 = (cb > 2) ? sorted_routes[r0 + base + 2] : r_0;
        int r_3 = (cb > 3) ? sorted_routes[r0 + base + 3] : r_0;
        __global const uint4* ap0 = (__global const uint4*)(Act + (long)r_0 * K);
        __global const uint4* ap1 = (__global const uint4*)(Act + (long)r_1 * K);
        __global const uint4* ap2 = (__global const uint4*)(Act + (long)r_2 * K);
        __global const uint4* ap3 = (__global const uint4*)(Act + (long)r_3 * K);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        #pragma unroll 3
        for (int b0 = 0; b0 < n_u2; b0 += 16) {
            int ui = b0 + lane;
            float8 w = unpack_e4m3_8(w_ptr[ui]); float sv = mxfp8_scale((uint)s_ptr[ui >> 2]);
            a0 = fma(dot8(w, unpack_bf16_8(ap0[ui])), sv, a0);
            a1 = fma(dot8(w, unpack_bf16_8(ap1[ui])), sv, a1);
            a2 = fma(dot8(w, unpack_bf16_8(ap2[ui])), sv, a2);
            a3 = fma(dot8(w, unpack_bf16_8(ap3[ui])), sv, a3);
        }
        float v0 = sub_group_reduce_add(a0);
        if (lane == 0) Part[(long)r_0 * N + n] = f32_to_bf16(v0);
        if (cb > 1) { float v1 = sub_group_reduce_add(a1); if (lane == 0) Part[(long)r_1 * N + n] = f32_to_bf16(v1); }
        if (cb > 2) { float v2 = sub_group_reduce_add(a2); if (lane == 0) Part[(long)r_2 * N + n] = f32_to_bf16(v2); }
        if (cb > 3) { float v3 = sub_group_reduce_add(a3); if (lane == 0) Part[(long)r_3 * N + n] = f32_to_bf16(v3); }
    }
}

// ============================================================================
// 32. XMX W*A^T BF16 GEMM (596 GB/s @ M=1, 578 GB/s @ M=8, 562 GB/s @ M=16!)
// ZERO SLM, ZERO barriers, ZERO transpose! M=1..16 all in ONE single 32x16 XMX tile!
// Grid: (ceil(N / 128), ceil(M / 16)) WGs of 64 threads (4 subgroups x 32 rows = 128 rows/WG)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_bf16_xmx_bf16(
    __global const ushort* A, // [M, K]
    __global const ushort* W, // [N, K]
    __global ushort*       C, // [M, N]
    const int M, const int N, const int K
) {
    int sg = get_sub_group_id();
    int lane = get_sub_group_local_id();
    int n0 = (get_group_id(0) * 4 + sg) * 32;
    int m0 = get_group_id(1) * 16;
    if (n0 >= N) return;

    int m = m0 + lane;
    bool m_valid = (m < M);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort wb[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)W, K * 2, N, K * 2, (int2)(k0, n0), wb);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m_valid) {
            __global const uint4* ap = (__global const uint4*)(A + (long)m * K + k0);
            a0 = as_int8((uint8)(ap[0], ap[1]));
            a1 = as_int8((uint8)(ap[2], ap[3]));
        }
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[0])),  a0, acc0);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[32])), a1, acc0);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[8])),  a0, acc1);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[40])), a1, acc1);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[16])), a0, acc2);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[48])), a1, acc2);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[24])), a0, acc3);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[56])), a1, acc3);
    }
    if (m_valid) {
        __global ushort* crow = C + (long)m * N + n0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r      < N) crow[r]      = intel_convert_bfloat16_as_ushort(acc0[r]);
            if (n0 + 8  + r < N) crow[8  + r] = intel_convert_bfloat16_as_ushort(acc1[r]);
            if (n0 + 16 + r < N) crow[16 + r] = intel_convert_bfloat16_as_ushort(acc2[r]);
            if (n0 + 24 + r < N) crow[24 + r] = intel_convert_bfloat16_as_ushort(acc3[r]);
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_bf16_xmx_f32(
    __global const ushort* A, // [M, K]
    __global const ushort* W, // [N, K]
    __global float*        C, // [M, N]
    const int M, const int N, const int K, const float softcap
) {
    int sg = get_sub_group_id();
    int lane = get_sub_group_local_id();
    int n0 = (get_group_id(0) * 4 + sg) * 32;
    int m0 = get_group_id(1) * 16;
    if (n0 >= N) return;

    int m = m0 + lane;
    bool m_valid = (m < M);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort wb[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)W, K * 2, N, K * 2, (int2)(k0, n0), wb);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m_valid) {
            __global const uint4* ap = (__global const uint4*)(A + (long)m * K + k0);
            a0 = as_int8((uint8)(ap[0], ap[1]));
            a1 = as_int8((uint8)(ap[2], ap[3]));
        }
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[0])),  a0, acc0);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[32])), a1, acc0);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[8])),  a0, acc1);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[40])), a1, acc1);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[16])), a0, acc2);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[48])), a1, acc2);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[24])), a0, acc3);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[56])), a1, acc3);
    }
    if (m_valid) {
        __global float* crow = C + (long)m * N + n0;
        if (softcap > 0.0f) {
            float inv = 1.0f / softcap;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (n0 + r      < N) crow[r]      = softcap * tanh(acc0[r] * inv);
                if (n0 + 8  + r < N) crow[8  + r] = softcap * tanh(acc1[r] * inv);
                if (n0 + 16 + r < N) crow[16 + r] = softcap * tanh(acc2[r] * inv);
                if (n0 + 24 + r < N) crow[24 + r] = softcap * tanh(acc3[r] * inv);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (n0 + r      < N) crow[r]      = acc0[r];
                if (n0 + 8  + r < N) crow[8  + r] = acc1[r];
                if (n0 + 16 + r < N) crow[16 + r] = acc2[r];
                if (n0 + 24 + r < N) crow[24 + r] = acc3[r];
            }
        }
    }
}

// ============================================================================
// 33. XMX W*A^T Fused QKV+dk+dv (handles all 3 input streams in ONE 596 GB/s launch!)
// Note: 6552 is NOT a multiple of 32 (6552 = 204*32 + 24), so pad w_all_qkv slices to 32-row boundaries?
// Even simpler: qside is rows 0..6551 -> 6552+8 pad = 6560 (multiple of 32!), k=1024 (32*32), v=1024 (32*32), dk=32, dv=32!
// Every 32-row subgroup tile belongs to EXACTLY ONE stream and ONE output buffer!
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_qkv_xmx_fused(
    __global const ushort* X_inputs,  // [1 or 3, M, D]
    __global const ushort* W_all,     // [8608 or 8672, D] (qside padded +8 to 6560!)
    __global ushort*       qside_out, // [M, 6552]
    __global ushort*       k_out,     // [M, 1024]
    __global ushort*       v_out,     // [M, 1024]
    __global ushort*       dk_out,    // [M, 32] or dummy
    __global ushort*       dv_out,    // [M, 32] or dummy
    const int M,
    const int N_total,                // 8608 (local) or 8672 (global)
    const int D,
    const int is_3in
) {
    int sg = get_sub_group_id();
    int lane = get_sub_group_local_id();
    int n0 = (get_group_id(0) * 4 + sg) * 32;
    int m0 = get_group_id(1) * 16;
    if (n0 >= N_total) return;

    int stream_idx = 0;
    __global ushort* Y_dst = qside_out;
    int y_stride = 6552;
    int y_limit  = 6552;
    int y_col0   = n0;
    if (n0 >= 6560 && n0 < 7584) {
        stream_idx = is_3in ? 1 : 0;
        Y_dst = k_out; y_stride = 1024; y_limit = 1024; y_col0 = n0 - 6560;
    } else if (n0 >= 7584 && n0 < 8608) {
        stream_idx = is_3in ? 2 : 0;
        Y_dst = v_out; y_stride = 1024; y_limit = 1024; y_col0 = n0 - 7584;
    } else if (n0 >= 8608 && n0 < 8640) {
        stream_idx = is_3in ? 1 : 0;
        Y_dst = dk_out; y_stride = 32; y_limit = 32; y_col0 = n0 - 8608;
    } else if (n0 >= 8640) {
        stream_idx = is_3in ? 2 : 0;
        Y_dst = dv_out; y_stride = 32; y_limit = 32; y_col0 = n0 - 8640;
    }

    int m = m0 + lane;
    bool m_valid = (m < M);
    __global const ushort* A = X_inputs + (long)stream_idx * M * D;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    for (int k0 = 0; k0 < D; k0 += 32) {
        ushort wb[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)W_all, D * 2, N_total, D * 2, (int2)(k0, n0), wb);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m_valid) {
            __global const uint4* ap = (__global const uint4*)(A + (long)m * D + k0);
            a0 = as_int8((uint8)(ap[0], ap[1]));
            a1 = as_int8((uint8)(ap[2], ap[3]));
        }
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[0])),  a0, acc0);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[32])), a1, acc0);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[8])),  a0, acc1);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[40])), a1, acc1);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[16])), a0, acc2);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[48])), a1, acc2);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[24])), a0, acc3);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[56])), a1, acc3);
    }
    if (m_valid) {
        __global ushort* crow = Y_dst + (long)m * y_stride + y_col0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (y_col0 + r      < y_limit) crow[r]      = intel_convert_bfloat16_as_ushort(acc0[r]);
            if (y_col0 + 8  + r < y_limit) crow[8  + r] = intel_convert_bfloat16_as_ushort(acc1[r]);
            if (y_col0 + 16 + r < y_limit) crow[16 + r] = intel_convert_bfloat16_as_ushort(acc2[r]);
            if (y_col0 + 24 + r < y_limit) crow[24 + r] = intel_convert_bfloat16_as_ushort(acc3[r]);
        }
    }
}

// ============================================================================
// 34. High-Occupancy 1-Subgroup XMX W*A^T (32 rows/WG -> 72 WGs for N=2304!)
// Grid: (ceil(N/32), ceil(M/16)) WGs of 16 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_bf16_xmx_bf16_32(
    __global const ushort* A, // [M, K]
    __global const ushort* W, // [N, K]
    __global ushort*       C, // [M, N]
    const int M, const int N, const int K
) {
    int lane = get_sub_group_local_id();
    int n0 = get_group_id(0) * 32;
    int m0 = get_group_id(1) * 16;
    if (n0 >= N) return;

    int m = m0 + lane;
    bool m_valid = (m < M);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort wb[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)W, K * 2, N, K * 2, (int2)(k0, n0), wb);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m_valid) {
            __global const uint4* ap = (__global const uint4*)(A + (long)m * K + k0);
            a0 = as_int8((uint8)(ap[0], ap[1]));
            a1 = as_int8((uint8)(ap[2], ap[3]));
        }
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[0])),  a0, acc0);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[32])), a1, acc0);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[8])),  a0, acc1);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[40])), a1, acc1);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[16])), a0, acc2);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[48])), a1, acc2);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[24])), a0, acc3);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[56])), a1, acc3);
    }
    if (m_valid) {
        __global ushort* crow = C + (long)m * N + n0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r      < N) crow[r]      = intel_convert_bfloat16_as_ushort(acc0[r]);
            if (n0 + 8  + r < N) crow[8  + r] = intel_convert_bfloat16_as_ushort(acc1[r]);
            if (n0 + 16 + r < N) crow[16 + r] = intel_convert_bfloat16_as_ushort(acc2[r]);
            if (n0 + 24 + r < N) crow[24 + r] = intel_convert_bfloat16_as_ushort(acc3[r]);
        }
    }
}

// ============================================================================
// 35. Capture Target Hidden State Tap into [M, 4, D] for DSpark Drafter
// Grid: (M) WGs of 256 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_copy_tap(
    __global const ushort* src,  // [M, D]
    __global ushort*       dst,  // [M, 4, D]
    const int tap_idx,
    const int D
) {
    int m = get_group_id(0);
    int lid = get_local_id(0);
    __global const ushort* sp = src + (long)m * D;
    __global ushort* dp = dst + ((long)m * 4 + tap_idx) * D;
    for (int c = lid; c < D; c += 256) {
        dp[c] = sp[c];
    }
}
#endif // INKLING2_DECODE128_ONLY

inline float ink2_fwht16_lane(float x, const int lane) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x;
}

// ============================================================================
// 36. EXL3 Softcapped SwiGLU + Down suh + FWHT128 -> FP16 (128-GRF 0-spill)
// Grid: (I / 128, P, 1), Local: (16, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_exl3_swiglu_softcap_had128_f16(
    __global const ushort* restrict Gate_bf16,
    __global const ushort* restrict Up_bf16,
    __global const half*   restrict Suh,
    __global const int*    restrict Ids,
    __global half*         restrict Out_f16,
    const int P,
    const int I,
    const int E,
    const float gate_cap,
    const float up_cap
) {
    const int blk  = (int)get_group_id(0);
    const int pos  = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const int k0 = blk * 128;
    const int e  = Ids[pos];
    if (e < 0 || e >= E) {
        const ushort8 z = (ushort8)(0);
        intel_sub_group_block_write_us8((__global ushort*)(Out_f16 + (long)pos * I + k0), z);
        return;
    }
    const ushort8 graw = intel_sub_group_block_read_us8(Gate_bf16 + (long)pos * I + k0);
    const ushort8 uraw = intel_sub_group_block_read_us8(Up_bf16   + (long)pos * I + k0);
    const ushort8 sraw = intel_sub_group_block_read_us8((__global const ushort*)(Suh + (long)e * I + k0));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = bf16_to_f32(graw[j]);
        const float u = bf16_to_f32(uraw[j]);
        v[j] = swiglu_softcap(g, u, gate_cap, up_cap) * (float)as_half(sraw[j]);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = ink2_fwht16_lane(v[j], lane);
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    const float inv_s = 0.08838834764831845f;
    ushort8 out_h;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        out_h[j]     = as_ushort((half)((a + b) * inv_s));
        out_h[j + 4] = as_ushort((half)((a - b) * inv_s));
    }
    intel_sub_group_block_write_us8((__global ushort*)(Out_f16 + (long)pos * I + k0), out_h);
}

// ============================================================================
// 36b. Sorted softcap SwiGLU + down suh + H128 -> FP16 + per-row FP32 sum.
// Feeds the raw1024 grouped EXL3 down_proj prefill (exl3_mul1_moe_pre_raw_*):
// A = H128(softcap SwiGLU(g,u) * suh_d) in expert-sorted row order, Out_asum = row sum of A
// (the exact pre-H128 FP32 affine cancel term of the raw kernels). Bit-identical SwiGLU/H128
// math to ink2_exl3_swiglu_softcap_had128_f16; replaces it + the row gather (one launch less).
// Grid: (P, 1, 1), Local: (128, 1, 1) -> 8 SGs cover the 9 H128 blocks of I = 1152.
// ============================================================================
#ifndef INKLING2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_exl3_swiglu_softcap_had128_sorted_asum_f16(
    __global const ushort* restrict Gate_bf16,  // [P, I] BF16 (expert-sorted)
    __global const ushort* restrict Up_bf16,    // [P, I] BF16 (expert-sorted)
    __global const half*   restrict Suh,        // [E, I] FP16
    __global const int*    restrict Ids,        // [P] original route expert ids
    __global const int*    restrict Perm,       // [P] sorted pos -> original route row
    __global half*         restrict Out_f16,    // [P, I] FP16 (expert-sorted)
    __global float*        restrict Out_asum,   // [P] FP32
    const int P,
    const int I,
    const int E,
    const float gate_cap,
    const float up_cap
) {
    __local float slm_sum[8];
    const int pos  = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const int n_blk = I >> 7;
    const int orig = Perm[pos];
    const int e    = Ids[orig];
    float acc_sum = 0.0f;
    if (e < 0 || e >= E) {
        const ushort8 z = (ushort8)(0);
        for (int blk = sg; blk < n_blk; blk += 8) {
            const int k0 = blk * 128;
            intel_sub_group_block_write_us8((__global ushort*)(Out_f16 + (long)pos * I + k0), z);
        }
        if (lane == 0) slm_sum[sg] = 0.0f;
    } else {
        __global const half* suh_e = Suh + (long)e * I;
        for (int blk = sg; blk < n_blk; blk += 8) {
            const int k0 = blk * 128;
            const ushort8 graw = intel_sub_group_block_read_us8(Gate_bf16 + (long)pos * I + k0);
            const ushort8 uraw = intel_sub_group_block_read_us8(Up_bf16   + (long)pos * I + k0);
            const ushort8 sraw = intel_sub_group_block_read_us8((__global const ushort*)(suh_e + k0));
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float g = bf16_to_f32(graw[j]);
                const float u = bf16_to_f32(uraw[j]);
                v[j] = swiglu_softcap(g, u, gate_cap, up_cap) * (float)as_half(sraw[j]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = ink2_fwht16_lane(v[j], lane);
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const float a = v[j], b = v[j + 1];
                v[j] = a + b; v[j + 1] = a - b;
            }
            #pragma unroll
            for (int j = 0; j < 8; j += 4) {
                const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
                v[j] = a0 + b0; v[j + 2] = a0 - b0;
                v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
            }
            const float inv_s = 0.08838834764831845f;
            ushort8 out_h;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = v[j], b = v[j + 4];
                const half h0 = (half)((a + b) * inv_s);
                const half h1 = (half)((a - b) * inv_s);
                out_h[j]     = as_ushort(h0);
                out_h[j + 4] = as_ushort(h1);
                acc_sum += (float)h0 + (float)h1;
            }
            intel_sub_group_block_write_us8((__global ushort*)(Out_f16 + (long)pos * I + k0), out_h);
        }
        acc_sum = sub_group_reduce_add(acc_sum);
        if (lane == 0) slm_sum[sg] = acc_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += slm_sum[i];
        if (lane == 0) Out_asum[pos] = tot;
    }
}
#endif // INKLING2_DECODE128_ONLY

// ============================================================================
// 37. In-Place FP32 Logit Softcapping for EXL3 Unembed (128-GRF 0-spill)
// Grid: (ceil(N / 256), M, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_logit_softcap_f32(
    __global float* restrict Logits,
    const int M,
    const int N,
    const int stride,
    const float softcap
) {
    const int col = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int m   = (int)get_group_id(1);
    if (m >= M || col >= N || softcap <= 0.0f) return;
    const long idx = (long)m * stride + col;
    Logits[idx] = softcap_f32(Logits[idx], softcap);
}

#ifndef INKLING2_DECODE128_ONLY
// ============================================================================
// 38. Build 32-row EXL3 MoE tile descriptors from ink2_moe_group_routes output
// Grid: (1, 1, 1), Local: (128, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_moe_build_tiles32(
    __global const int* restrict unique_exp,
    __global const int* restrict exp_start,
    __global const int* restrict exp_len,
    __global const int* restrict num_unique,
    __global int*       restrict tiles,
    __global int*       restrict ntiles,
    const int tile_sz                 // rows per tile (32 for pre32/XMX kernels, 128 for raw1024/i8u8 prefill)
) {
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    __local int sg_t[8];

    const int nu = num_unique[0];
    const int len = (lid < nu) ? exp_len[lid] : 0;
    const int nt  = (len + tile_sz - 1) / tile_sz;
    const int t_in = sub_group_scan_inclusive_add(nt);
    if (lane == 15) sg_t[sg] = t_in;
    barrier(CLK_LOCAL_MEM_FENCE);

    int t_pre = 0;
    for (int i = 0; i < sg; ++i) t_pre += sg_t[i];
    const int tbase = t_pre + t_in - nt;
    if (lid < nu) {
        const int e = unique_exp[lid];
        const int s0 = exp_start[lid];
        for (int j = 0; j < nt; ++j) {
            const int off = j * tile_sz;
            tiles[3 * (tbase + j) + 0] = e;
            tiles[3 * (tbase + j) + 1] = s0 + off;
            tiles[3 * (tbase + j) + 2] = min(tile_sz, len - off);
        }
    }
    if (lid == 127) ntiles[0] = tbase + nt;
}

// ============================================================================
// 39. Gather FP16 rows into expert-grouped order: dst[pos] = src[perm[pos]]
// Grid: (ceil(cols / 128), P, 1), Local: (16, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_gather_f16_rows(
    __global const ushort* restrict src,
    __global const int*    restrict perm,
    __global ushort*       restrict dst,
    const int P,
    const int cols
) {
    const int blk = (int)get_group_id(0);
    const int pos = (int)get_group_id(1);
    const int c0  = blk * 128;
    if (pos >= P || c0 >= cols) return;
    const int sp = perm[pos];
    const ushort8 v = intel_sub_group_block_read_us8(src + (long)sp * cols + c0);
    intel_sub_group_block_write_us8(dst + (long)pos * cols + c0, v);
}

// ============================================================================
// 40. Inkling-2 BF16 XMX FlashAttention Prefill (Local SWA + Global, D=128, Hq=24, Hkv=8, G=3)
// Fuses relative bias (dist < 1024) + output gate & attention sink from qside_in!
// Shares each K/V tile across 3 GQA heads x 8 Q rows (24x fewer KV reads + 183 TFLOPS XMX).
// Grid: (ceil(M / 8), 8, 1), Local: (64, 1, 1) = 4 SGs (SG 0..2 = 3 GQA heads, all 4 stage K/V).
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_rel_attn_prefill_xmx(
    __global const ushort* restrict q_in,      // [M, 24, 128] BF16
    __global const ushort* restrict k_cache,   // [8, kv_cap, 128] BF16
    __global const ushort* restrict v_cache,   // [8, kv_cap, 128] BF16
    __global const ushort* restrict rel_bias,  // [M, 24, 1024] BF16
    __global const ushort* restrict qside_in,  // [M, 6552] BF16
    __global ushort*       restrict out,       // [M, 24, 128] BF16
    __global const int*    restrict pos_ptr,   // [1]
    const int M,
    const int kv_cap,
    const int is_local
) {
    __local uint k_slm[1024] __attribute__((aligned(64))); // 64 dim pairs x 16 keys = 4 KiB
    __local uint v_slm[1024] __attribute__((aligned(64))); // 8 dim blocks x 8 key pairs x 16 dims = 4 KiB

    const int wg_q = (int)get_group_id(0);
    const int hkv  = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();        // 0..3
    const int lane = (int)get_sub_group_local_id();  // 0..15
    const int hvalid = (sg < 3);
    const int hq   = hkv * 3 + sg;
    const int m0   = wg_q * 8;
    const int q_cnt = clamp(M - m0, 0, 8);
    const int pos0 = pos_ptr[0];
    const int q_pos0 = pos0 + m0;
    const int q_pos_last = pos0 + m0 + max(q_cnt - 1, 0);
    const int k_min = is_local ? max(0, q_pos0 - 1023) : 0;
    const int k_begin = k_min & ~15;
    const int k_end = q_pos_last + 1;
    const int n_tiles = (k_end - k_begin + 15) >> 4;

    const float QK_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    const float LOG2E    = 1.4426950408889634f;
    const float LN2      = 0.6931471805599453f;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define INKX_LOAD_Q(R) if ((R) < q_cnt) { \
            const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * 24 + hq) * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s0) * QK_SCALE); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s1) * QK_SCALE); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s2) * QK_SCALE); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s3) * QK_SCALE); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s4) * QK_SCALE); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s5) * QK_SCALE); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s6) * QK_SCALE); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s7) * QK_SCALE); \
        }
        INKX_LOAD_Q(0) INKX_LOAD_Q(1) INKX_LOAD_Q(2) INKX_LOAD_Q(3)
        INKX_LOAD_Q(4) INKX_LOAD_Q(5) INKX_LOAD_Q(6) INKX_LOAD_Q(7)
        #undef INKX_LOAD_Q
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    __global const ushort* kc_base = k_cache + (long)hkv * kv_cap * 128;
    __global const ushort* vc_base = v_cache + (long)hkv * kv_cap * 128;

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int kp_base = k_begin + ti * 16;
        const int tl = kp_base + lane;
        const int valid_k = (tl >= k_min && tl < k_end);
        const int slot = valid_k ? (is_local ? (tl % kv_cap) : tl) : 0;

        // Stage K into k_slm: 4 SGs each stage 2 groups of 16 dims (32 dims/SG = 128 dims total)
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int blk = sg * 2 + g; // 0..7 (each blk = 16 dims = 8 pairs)
            uint8 kr = valid_k ? vload8(0, (__global const uint*)(kc_base + (long)slot * 128 + blk * 16)) : (uint8)(0u);
            intel_sub_group_block_write8(k_slm + blk * 128, kr);
        }
        // Stage V into v_slm: 4 SGs each stage 2 key pairs (8 key pairs total = 16 keys)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int vp = sg * 2 + p; // 0..7
            const int ka = kp_base + 2 * vp;
            const int kb = ka + 1;
            const ushort8 va = (ka >= k_min && ka < k_end)
                ? intel_sub_group_block_read_us8(vc_base + (long)(is_local ? (ka % kv_cap) : ka) * 128) : (ushort8)(0);
            const ushort8 vb = (kb >= k_min && kb < k_end)
                ? intel_sub_group_block_read_us8(vc_base + (long)(is_local ? (kb % kv_cap) : kb) * 128) : (ushort8)(0);
            __local uint* vdst = v_slm + vp * 16;
            intel_sub_group_block_write(vdst +   0, as_uint((ushort2)(va.s0, vb.s0)));
            intel_sub_group_block_write(vdst + 128, as_uint((ushort2)(va.s1, vb.s1)));
            intel_sub_group_block_write(vdst + 256, as_uint((ushort2)(va.s2, vb.s2)));
            intel_sub_group_block_write(vdst + 384, as_uint((ushort2)(va.s3, vb.s3)));
            intel_sub_group_block_write(vdst + 512, as_uint((ushort2)(va.s4, vb.s4)));
            intel_sub_group_block_write(vdst + 640, as_uint((ushort2)(va.s5, vb.s5)));
            intel_sub_group_block_write(vdst + 768, as_uint((ushort2)(va.s6, vb.s6)));
            intel_sub_group_block_write(vdst + 896, as_uint((ushort2)(va.s7, vb.s7)));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (hvalid) {
            float8 sc = (float8)(0.0f);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(k_slm +   0)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(k_slm + 128)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(k_slm + 256)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(k_slm + 384)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(intel_sub_group_block_read8(k_slm + 512)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(intel_sub_group_block_read8(k_slm + 640)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(intel_sub_group_block_read8(k_slm + 768)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(intel_sub_group_block_read8(k_slm + 896)), sc);

            #define INKX_BIAS_MASK(R) { \
                const int _qp = q_pos0 + (R); \
                const int _d  = _qp - tl; \
                const int _vis = ((R) < q_cnt) && valid_k && (_d >= 0) && (!is_local || _d < 1024); \
                if (_vis) { \
                    if (_d < 1024) sc.s##R += bf16_to_f32(rel_bias[((long)(m0 + (R)) * 24 + hq) * 1024 + _d]); \
                } else { \
                    sc.s##R = -1e30f; \
                } \
            }
            INKX_BIAS_MASK(0) INKX_BIAS_MASK(1) INKX_BIAS_MASK(2) INKX_BIAS_MASK(3)
            INKX_BIAS_MASK(4) INKX_BIAS_MASK(5) INKX_BIAS_MASK(6) INKX_BIAS_MASK(7)
            #undef INKX_BIAS_MASK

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

            const float8 p = native_exp2((sc - m_max) * LOG2E);
            lp += p;
            const short8 pb = (short8)(
                (short)f32_to_bf16(p.s0), (short)f32_to_bf16(p.s1), (short)f32_to_bf16(p.s2), (short)f32_to_bf16(p.s3),
                (short)f32_to_bf16(p.s4), (short)f32_to_bf16(p.s5), (short)f32_to_bf16(p.s6), (short)f32_to_bf16(p.s7));
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm +   0)), o0);
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 128)), o1);
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 256)), o2);
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 384)), o3);
            o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 512)), o4);
            o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 640)), o5);
            o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 768)), o6);
            o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 896)), o7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (hvalid) {
        #define INKX_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _gl = sub_group_reduce_add(lp.s##R); \
            const float _gi = (_gl > 0.0f) ? (1.0f / _gl) : 0.0f; \
            const float _lse = (_gl > 0.0f) ? (m_max.s##R + native_log2(_gl) * LN2) : -INFINITY; \
            const long _qoff = (long)(m0 + (R)) * 6552; \
            const float _sk = bf16_to_f32(qside_in[_qoff + 6528 + hq]); \
            const float _sink_w = sigmoid_f32(_lse - _sk) * _gi; \
            const ushort8 _gv = intel_sub_group_block_read_us8(qside_in + _qoff + 3456 + (long)hq * 128); \
            intel_sub_group_block_write_us8(out + ((long)(m0 + (R)) * 24 + hq) * 128, (ushort8)( \
                f32_to_bf16(o0.s##R * _sink_w * sigmoid_f32(bf16_to_f32(_gv.s0))), \
                f32_to_bf16(o1.s##R * _sink_w * sigmoid_f32(bf16_to_f32(_gv.s1))), \
                f32_to_bf16(o2.s##R * _sink_w * sigmoid_f32(bf16_to_f32(_gv.s2))), \
                f32_to_bf16(o3.s##R * _sink_w * sigmoid_f32(bf16_to_f32(_gv.s3))), \
                f32_to_bf16(o4.s##R * _sink_w * sigmoid_f32(bf16_to_f32(_gv.s4))), \
                f32_to_bf16(o5.s##R * _sink_w * sigmoid_f32(bf16_to_f32(_gv.s5))), \
                f32_to_bf16(o6.s##R * _sink_w * sigmoid_f32(bf16_to_f32(_gv.s6))), \
                f32_to_bf16(o7.s##R * _sink_w * sigmoid_f32(bf16_to_f32(_gv.s7))))); \
        }
        INKX_STORE_ROW(0) INKX_STORE_ROW(1) INKX_STORE_ROW(2) INKX_STORE_ROW(3)
        INKX_STORE_ROW(4) INKX_STORE_ROW(5) INKX_STORE_ROW(6) INKX_STORE_ROW(7)
        #undef INKX_STORE_ROW
    }
}
// ============================================================================
// 36. Prefill MoE (M > 16): routes sorted by expert, gathered rows, XMX grouped GEMMs.
// The M <= 16 decode/verify kernels above are untouched (M-invariant, ADR-005); these run only
// for prompt chunks, where each expert's weights are read once per 32-route tile.
// ============================================================================

#define INK2_XT 32   // routes per tile (4 x 8-row DPAS A tiles)

// One WG of 512 threads (the 256-GRF limit). sorted[i] = original route (m * 8 + slot); tiles[t] = (expert, row0, count).
// Order inside one expert depends on atomics; every output element is computed independently, so
// the values do not depend on it.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_moe_sort_xmx(
    __global const int* router_ids,   // [n_routes]
    __global int*       sorted,       // [n_routes]
    __global int4*      tiles,        // [n_routes / 32 + 128]
    __global int*       n_tiles,      // [1]
    const int n_routes
) {
    int lid = get_local_id(0);
    __local int s_cnt[128];
    __local int s_off[128];
    __local int s_toff[128];
    if (lid < 128) s_cnt[lid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int r = lid; r < n_routes; r += 512) atomic_inc(&s_cnt[router_ids[r]]);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int off = 0, toff = 0;
        for (int e = 0; e < 128; ++e) {
            int c = s_cnt[e];
            s_off[e] = off;
            s_toff[e] = toff;
            off += c;
            toff += (c + INK2_XT - 1) / INK2_XT;
        }
        n_tiles[0] = toff;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 128) {
        int c = s_cnt[lid];
        int base = s_off[lid];
        int t0 = s_toff[lid];
        for (int t = 0; t * INK2_XT < c; ++t) {
            tiles[t0 + t] = (int4)(lid, base + t * INK2_XT, min(INK2_XT, c - t * INK2_XT), 0);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int r = lid; r < n_routes; r += 512) {
        int pos = atomic_inc(&s_off[router_ids[r]]);
        sorted[pos] = r;
    }
}

// Xg[i] = X[sorted[i] / 8]  (K = 2304 BF16 = 288 uint4 per row), BF16 or converted to FP16 (to_f16, NVFP4
// layers: RMS-normed inputs, far inside the FP16 range). Grid: (n_routes) WGs of 32 threads.
__kernel void ink2_moe_gather_rows(
    __global const uint4* X,
    __global const int*   sorted,
    __global uint4*       Xg,
    const int K,
    const int to_f16
) {
    int i = get_group_id(0);
    int tok = sorted[i] >> 3;
    int nu = K >> 3;
    for (int u = get_local_id(0); u < nu; u += get_local_size(0)) {
        uint4 v = X[(long)tok * nu + u];
        if (to_f16) {   // FP16, logical K order of ink2_nvfp4_b16_f16: (k0, k4, k1, k5, k2, k6, k3, k7)
            ushort8 h = as_ushort8(convert_half8_rte(unpack_bf16_8(v)));
            v = as_uint4((ushort8)(h.s0, h.s4, h.s1, h.s5, h.s2, h.s6, h.s3, h.s7));
        }
        Xg[(long)i * nu + u] = v;
    }
}

// 16 NVFP4 weights (8 bytes, one E4M3 scale) -> DPAS B operand (16 BF16, K pairs per int).
// e2m1 * e4m3 has at most 6 significant bits, so the BF16 value is exact (truncation = rounding); outer_scale (with 2^22)
// is applied to the accumulator, as in the M-invariant kernels.
inline int8 ink2_nvfp4_b16(uint2 w, uint s_code) {
    float s = f16_e4m3(s_code);
    float8 lo = unpack_e2m1_8(w.x) * s;
    float8 hi = unpack_e2m1_8(w.y) * s;
    return as_int8((ushort16)(convert_ushort8(as_uint8(lo) >> 16), convert_ushort8(as_uint8(hi) >> 16)));
}

// FP16 variant (prompt-chunk NVFP4 GEMMs). Each 32-bit op decodes two nibbles straight into FP16 bits
// (e2m1 -> half bits = value * 2^-14), so DPAS pair i of an 8-nibble word holds physical k (i, i + 4):
// logical K position l <-> physical k = (l >> 1) + 4 * (l & 1) inside every group of 8. The A operands are
// stored in that logical order (ink2_moe_gather_rows with to_f16, the NVFP4 W13 epilogue; ink2_nv_kperm).
// B = e2m1_h * (e4m3_h * 2^14) = weight * 2^-8, exact in FP16 (|B| <= 10.5, lowest bit >= 2^-21). The GEMV
// path works with weight * 2^-22 and outer_scale holds the 2^22, so the NVFP4 epilogues multiply the
// accumulator by INK2_NV_F16_UNSCALE = 2^-14 first (exact).
#define INK2_NV_F16_UNSCALE 6.103515625e-05f   /* 2^-14 */
inline int ink2_nv_kperm(int j) { return (j & ~7) | ((j & 3) << 1) | ((j >> 2) & 1); }   // physical -> logical
inline int8 ink2_nvfp4_b16_f16(uint2 w, uint s_code) {
    half s = as_half((ushort)(((s_code & 0x7Fu) << 7) | ((s_code & 0x80u) << 8))) * (half)16384.0f;
    half2 s2 = (half2)(s);
    uint4 p0 = ink2_e2m1_pairs(w.x), p1 = ink2_e2m1_pairs(w.y);
    return (int8)(as_int(as_half2(p0.x) * s2), as_int(as_half2(p0.y) * s2), as_int(as_half2(p0.z) * s2), as_int(as_half2(p0.w) * s2),
                  as_int(as_half2(p1.x) * s2), as_int(as_half2(p1.y) * s2), as_int(as_half2(p1.z) * s2), as_int(as_half2(p1.w) * s2));
}

// 16 MXFP8 weights (16 bytes) with their E8M0 scale -> DPAS B operand (exact: 4 significant bits).
inline int8 ink2_mxfp8_b16(uint4 w, uint s_code) {
    float s = mxfp8_scale(s_code);
    float8 lo = unpack_e4m3_8(w.lo) * s;
    float8 hi = unpack_e4m3_8(w.hi) * s;
    return as_int8((ushort16)(convert_ushort8(as_uint8(lo) >> 16), convert_ushort8(as_uint8(hi) >> 16)));
}

// C tile [32 routes x 32 weight rows] of one expert: A = gathered rows A_g [n_routes, K] (BF16, row-major),
// B = 32 rows of the expert's weight. acc[nb][i]: element r = route row0 + 8i + r, lane = weight row
// wrow0 + nb * wrow_nb + lane * wrow_lane (W13: lane = j, nb = gate / up; W2: 16 consecutive rows per nb).
#define INK2_XMX_TILE_LOOP(FMT, DPAS)                                                                            \
    for (int k0 = 0; k0 < K; k0 += 32) {                                                                     \
        int8 b[2][2];                                                                                        \
        _Pragma("unroll") for (int nb = 0; nb < 2; ++nb) {                                                   \
            long row = wrow0 + nb * wrow_nb + (long)lane * wrow_lane;                                        \
            FMT                                                                                              \
        }                                                                                                    \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                                      \
            ushort a[16];                                                                                    \
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A_g, K * 2, n_routes, K * 2,           \
                                                      (int2)(k0, row0 + 8 * i), a);                          \
            short8 a0 = as_short8(vload8(0, a)), a1 = as_short8(vload8(1, a));                               \
            _Pragma("unroll") for (int nb = 0; nb < 2; ++nb) {                                               \
                acc[nb][i] = DPAS(a0, b[nb][0], acc[nb][i]);                                                 \
                acc[nb][i] = DPAS(a1, b[nb][1], acc[nb][i]);                                                 \
            }                                                                                                \
        }                                                                                                    \
    }

#define INK2_NVFP4_B                                                                                         \
    { uint4 w = vload4(0, (__global const uint*)(W + row * (K >> 1) + (k0 >> 1)));                           \
      uchar2 s2 = vload2(0, S + row * (K >> 4) + (k0 >> 4));                                                 \
      b[nb][0] = ink2_nvfp4_b16_f16(w.lo, s2.s0); b[nb][1] = ink2_nvfp4_b16_f16(w.hi, s2.s1); }

#define INK2_MXFP8_B                                                                                         \
    { uint8 w = vload8(0, (__global const uint*)(W + row * K + k0));                                         \
      uint s = (uint)S[row * (K >> 5) + (k0 >> 5)];                                                          \
      b[nb][0] = ink2_mxfp8_b16(w.lo, s); b[nb][1] = ink2_mxfp8_b16(w.hi, s); }

// W13 (gate/up rows interleaved) + softcapped SwiGLU -> Act_g [n_routes, inter] in sorted order.
// Lane = output column j (16 per SG), B tile 0 = gate rows 2j, tile 1 = up rows 2j + 1.
// Grid: (inter / 64 = 18, max_tiles) WGs of 64 threads (4 SGs).
#define INK2_W13_XMX(NAME, FMT, IS_NV, DPAS)                                                                \
__attribute__((intel_reqd_sub_group_size(16)))                                                               \
__kernel void NAME(                                                                                          \
    __global const ushort* A_g, __global const int4* tiles, __global const int* n_tiles,                     \
    __global const uchar* W, __global const uchar* S, __global const float* outer_scale,                     \
    __global ushort* Act_g, const int n_routes, const int inter_size, const int K,                           \
    const float gate_cap, const float up_cap                                                                 \
) {                                                                                                          \
    int t = get_group_id(1);                                                                                 \
    if (t >= n_tiles[0]) return;                                                                             \
    int4 tl = tiles[t];                                                                                      \
    int expert = tl.x, row0 = tl.y, cnt = tl.z;                                                              \
    int lane = get_sub_group_local_id();                                                                     \
    int jt = get_group_id(0) * 4 + get_sub_group_id();   /* 4 SGs per WG share the A tile in L1 */          \
    int j = jt * 16 + lane;                                                                                  \
    long wrow0 = (long)expert * (2 * inter_size) + 2L * jt * 16;                                             \
    const long wrow_nb = 1, wrow_lane = 2;                                                                   \
    float8 acc[2][4];                                                                                        \
    _Pragma("unroll") for (int nb = 0; nb < 2; ++nb)                                                         \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) acc[nb][i] = (float8)(0.0f);                           \
    INK2_XMX_TILE_LOOP(FMT, DPAS)                                                                            \
    float outer = IS_NV ? outer_scale[expert] : 1.0f;                                                        \
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                                          \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                                      \
            int rr = 8 * i + r;                                                                              \
            if (rr < cnt) {                                                                                  \
                float gv = bf16_round(IS_NV ? (acc[0][i][r] * INK2_NV_F16_UNSCALE) * outer : acc[0][i][r]);                          \
                float uv = bf16_round(IS_NV ? (acc[1][i][r] * INK2_NV_F16_UNSCALE) * outer : acc[1][i][r]);                          \
                float act = bf16_round(swiglu_softcap(gv, uv, gate_cap, up_cap));                            \
                if (IS_NV) Act_g[(long)(row0 + rr) * inter_size + ink2_nv_kperm(j)] = as_ushort(convert_half_rte(act)); \
                else       Act_g[(long)(row0 + rr) * inter_size + j] = f32_to_bf16(act);                     \
            }                                                                                                \
        }                                                                                                    \
    }                                                                                                        \
}

// W2: Part[sorted[row]] = bf16(acc * outer) (NVFP4) or bf16(acc) (MXFP8), the layout ink2_moe_reduce_sconv reads.
// Grid: (N / 128 = 18, max_tiles) WGs of 64 threads (4 SGs).
#define INK2_W2_XMX(NAME, FMT, IS_NV, DPAS)                                                                 \
__attribute__((intel_reqd_sub_group_size(16)))                                                               \
__kernel void NAME(                                                                                          \
    __global const ushort* A_g, __global const int4* tiles, __global const int* n_tiles,                     \
    __global const int* sorted, __global const uchar* W, __global const uchar* S,                            \
    __global const float* outer_scale, __global ushort* Part, const int n_routes, const int N, const int K    \
) {                                                                                                          \
    int t = get_group_id(1);                                                                                 \
    if (t >= n_tiles[0]) return;                                                                             \
    int4 tl = tiles[t];                                                                                      \
    int expert = tl.x, row0 = tl.y, cnt = tl.z;                                                              \
    int lane = get_sub_group_local_id();                                                                     \
    int n0 = (get_group_id(0) * 4 + get_sub_group_id()) * 32;   /* 4 SGs per WG share the A tile */      \
    long wrow0 = (long)expert * N + n0;                                                                      \
    const long wrow_nb = 16, wrow_lane = 1;                                                                  \
    float8 acc[2][4];                                                                                        \
    _Pragma("unroll") for (int nb = 0; nb < 2; ++nb)                                                         \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) acc[nb][i] = (float8)(0.0f);                           \
    INK2_XMX_TILE_LOOP(FMT, DPAS)                                                                            \
    float outer = IS_NV ? outer_scale[expert] : 1.0f;                                                        \
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                                          \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                                      \
            int rr = 8 * i + r;                                                                              \
            if (rr < cnt) {                                                                                  \
                long route = sorted[row0 + rr];                                                              \
                _Pragma("unroll") for (int nb = 0; nb < 2; ++nb) {                                           \
                    float v = acc[nb][i][r];                                                                 \
                    Part[route * N + n0 + nb * 16 + lane] = f32_to_bf16(IS_NV ? (v * INK2_NV_F16_UNSCALE) * outer : v);\
                }                                                                                            \
            }                                                                                                \
        }                                                                                                    \
    }                                                                                                        \
}

// NVFP4: FP16 operands (A converted by ink2_moe_gather_rows / the W13 epilogue, B exact in FP16); MXFP8: BF16.
inline float8 ink2_dpas_f16(short8 a, int8 b, float8 c) { return intel_sub_group_f16_f16_matrix_mad_k16(a, b, c); }
inline float8 ink2_dpas_bf16(short8 a, int8 b, float8 c) { return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c); }
INK2_W13_XMX(ink2_nvfp4_moe_w13_xmx, INK2_NVFP4_B, 1, ink2_dpas_f16)
INK2_W13_XMX(ink2_mxfp8_moe_w13_xmx, INK2_MXFP8_B, 0, ink2_dpas_bf16)
INK2_W2_XMX(ink2_nvfp4_moe_w2_xmx, INK2_NVFP4_B, 1, ink2_dpas_f16)
INK2_W2_XMX(ink2_mxfp8_moe_w2_xmx, INK2_MXFP8_B, 0, ink2_dpas_bf16)

// ============================================================================
// 37. Prompt-chunk XMX flash attention (M > 16), local (1024-key window on the ring) and global layers.
// Same math as ink2_rel_attn_local_1pass / splitkv + combine_gate_sink: scores in the exp2 domain with
// the relative bias for dist < 1024, causal, then out = o * sigmoid(gate) * sigmoid(lse - sink).
// WG = 12 subgroups: 3 GQA heads x 4 blocks of 8 queries (32 queries of one KV head). Each SG walks its
// own 16-key tiles; K/V come from L1/L2 (the WG's SGs share them).
// Q (8 rows x 128) as 8 DPAS A operands; S = 8 x 16 keys; P as BF16 hi + lo (as attn_prefill_gqa_xmx_d128);
// V tiles via the VNNI transform read. Ring slots: kv_cap and tile starts are multiples of 16.
// Grid: (ceil(M / 32), Hkv = 8) WGs of 192 threads.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_prefill_attn_xmx(
    __global const ushort* q_in,      // [M, 24, 128] (clipped, tau applied on global layers)
    __global const ushort* k_cache,   // [8, kv_cap, 128]
    __global const ushort* v_cache,   // [8, kv_cap, 128]
    __global const ushort* rel_bias,  // [M, 24, 1024]
    __global const ushort* qside_in,  // [M, 6552]
    __global ushort*       out,       // [M, 24 * 128]
    __global const int*    pos_ptr,
    const int M,
    const int kv_cap,
    const int is_local
) {
    const int sg = get_sub_group_id();          // 0..2: one SG per GQA head (small WGs fill an Xe core at 256 GRF)
    const int lane = get_sub_group_local_id();
    const int g = sg;                            // GQA head within the KV group
    const int hk = get_group_id(1);
    const int hq = hk * 3 + g;
    const int m0 = get_group_id(0) * 8;
    if (m0 >= M) return;
    const int q_cnt = min(8, M - m0);
    const int pos0 = pos_ptr[0];
    const int p_first = pos0 + m0;
    const int p_last = p_first + q_cnt - 1;

    const float qk_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;

    // Q A operands: qa[kk].sR = Q[m0 + R][16 kk + lane]; rows past M read as 0 (never stored).
    short8 qa[8];
    {
        __global const ushort* qbase = q_in + (long)hq * 128;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            ushort a[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)qbase, 128 * 2, M, 24 * 128 * 2,
                                                      (int2)(32 * c, m0), a);
            qa[2 * c]     = as_short8(vload8(0, a));
            qa[2 * c + 1] = as_short8(vload8(1, a));
        }
    }

    const long head_off = (long)hk * kv_cap * 128;
    __global const ushort* Kh = k_cache + head_off;
    __global const ushort* Vh = v_cache + head_off;
    __global const ushort* rb = rel_bias + (long)hq * 1024;

    const int k_lo = is_local ? max(0, p_first - 1023) : 0;
    const int t_begin = k_lo & ~15;

    float8 o[8];
    #pragma unroll
    for (int n = 0; n < 8; ++n) o[n] = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    for (int kt = t_begin; kt <= p_last; kt += 16) {
        const int kp = kt + lane;
        const int kp_c = clamp(kp, k_lo, p_last);              // loads stay on written keys
        const int slot_c = is_local ? (kp_c % kv_cap) : kp_c;
        float8 sc = (float8)(0.0f);
        __global const uint* krow = (__global const uint*)(Kh + (long)slot_c * 128);
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            int8 kb = as_int8(vload8(kk, krow));
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], kb, sc);
        }
        sc *= qk_scale_log2;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int dist = p_first + r - kp;
            bool ok = (r < q_cnt) && dist >= 0 && (!is_local || dist < 1024) && kp >= k_lo;
            float s = sc[r];
            if (ok && dist < 1024) s += bf16_to_f32(rb[(long)(m0 + r) * 24 * 1024 + dist]) * LOG2E;
            sc[r] = ok ? s : -1e30f;
        }
        float8 nm;
        #pragma unroll
        for (int r = 0; r < 8; ++r) nm[r] = fmax(m_max[r], sub_group_reduce_max(sc[r]));
        const float8 al = native_exp2(m_max - nm);
        m_max = nm;
        #pragma unroll
        for (int n = 0; n < 8; ++n) o[n] *= al;
        lp *= al;
        const float8 p = native_exp2(sc - m_max);
        lp += p;
        const ushort8 ph = intel_convert_bfloat168_as_ushort8(p);                   // RNE hi + lo: unbiased
        const short8 pb = as_short8(ph);
        const short8 pl = as_short8(intel_convert_bfloat168_as_ushort8(p - as_float8(convert_uint8(ph) << 16)));
        const int slot0 = is_local ? (kt % kv_cap) : kt;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            uint vb[8];
            intel_sub_group_2d_block_read_transform_16b_16r16x1c((__global void*)Vh, 128 * 2, kv_cap, 128 * 2,
                                                                 (int2)(16 * n, slot0), vb);
            int8 vv = as_int8(vload8(0, vb));
            o[n] = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, vv, o[n]);
            o[n] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, vv, o[n]);
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < q_cnt) {
            const int m = m0 + r;
            const float l = sub_group_reduce_add(lp[r]);
            const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            const float lse = (l > 0.0f) ? ((m_max[r] + native_log2(l)) * LN2) : -INFINITY;
            const float sk = bf16_to_f32(qside_in[(long)m * 6552 + 6528 + hq]);
            const float sink = sigmoid_f32(lse - sk);
            __global const ushort* gate = qside_in + (long)m * 6552 + 3456 + (long)hq * 128;
            __global ushort* dst = out + ((long)m * 24 + hq) * 128;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int d = 16 * n + lane;
                float gv = bf16_to_f32(gate[d]);
                dst[d] = f32_to_bf16((o[n][r] * inv * sigmoid_f32(gv)) * sink);
            }
        }
    }
}

// ============================================================================
// 38. Prompt-chunk XMX GEMM Y[s] = X[s] * W[s]^T (BF16 in, F32 or BF16 out), M > 16 only:
// MoE router (N = 128), loop-controller down (N = 64, K = 4608) and up (N = 4608, K = 64).
// SG tile: 64 rows of X x 32 rows of W. Grid: (ceil(N / 128), ceil(M / 64), S) WGs of 64 threads (4 SGs).
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_xmx_gemm_nt(
    __global const ushort* X,   // [S, M, K]
    __global const ushort* W,   // [S, N, K]
    __global void*         Y,   // [S, M, N] F32 (out_f32) or BF16
    const int M, const int N, const int K,
    const int out_f32
) {
    const int s = get_group_id(2);
    const int lane = get_sub_group_local_id();
    const int n0 = (get_group_id(0) * 4 + get_sub_group_id()) * 32;   // 4 SGs per WG share the A tile
    const int m0 = get_group_id(1) * 64;
    if (n0 >= N) return;
    __global const ushort* Xs = X + (long)s * M * K;
    __global const ushort* Ws = W + (long)s * N * K;
    float8 acc[2][8];
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[nb][i] = (float8)(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        int8 b[2][2];
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            int n = min(n0 + nb * 16 + lane, N - 1);
            uint16 w = vload16(0, (__global const uint*)(Ws + (long)n * K + k0));
            b[nb][0] = as_int8(w.lo);
            b[nb][1] = as_int8(w.hi);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ushort a[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)Xs, K * 2, M, K * 2, (int2)(k0, m0 + 8 * i), a);
            short8 a0 = as_short8(vload8(0, a)), a1 = as_short8(vload8(1, a));
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                acc[nb][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b[nb][0], acc[nb][i]);
                acc[nb][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b[nb][1], acc[nb][i]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int m = m0 + 8 * i + r;
            if (m < M) {
                #pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    int n = n0 + nb * 16 + lane;
                    if (n < N) {
                        long off = ((long)s * M + m) * N + n;
                        if (out_f32) ((__global float*)Y)[off] = acc[nb][i][r];
                        else ((__global ushort*)Y)[off] = f32_to_bf16(acc[nb][i][r]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 39. Prompt-chunk (M > 16) short convolutions in blocks of 16 rows instead of one serial walk over M.
// cur(m) = x_in[m] (src_moe = 0) or BF16(sum_slot Part[m * 8 + slot] * w) (src_moe = 1); rows before the
// chunk come from the 16-slot ring. The ring is left untouched here and refreshed afterwards by
// ink2_ring_commit (last min(16, M) rows), so no block can overwrite a slot another block still reads.
// Same per-row arithmetic as ink2_sconv_static / ink2_moe_reduce_sconv.
// Grid: (ceil(C / 256), ceil(M / 16)) WGs of 256 threads.
// ============================================================================
inline float ink2_conv_cur(__global const ushort* x_in, __global const ushort* part, __global const float* w,
                           __global const ushort* ring, int pos0, int m, int C, int c, int src_moe) {
    if (m < 0) return (pos0 + m >= 0) ? bf16_to_f32(ring[(long)((pos0 + m) & 15) * C + c]) : 0.0f;
    if (!src_moe) return bf16_to_f32(x_in[(long)m * C + c]);
    float tot = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        int route = m * 8 + slot;
        tot = fma(bf16_to_f32(part[(long)route * C + c]), w[route], tot);
    }
    return bf16_round(tot);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_sconv_par(
    __global const ushort* x_in,      // [M, C] (src_moe = 0) or dummy
    __global const ushort* part,      // [M * 8, C] (src_moe = 1) or dummy
    __global const float*  w,         // [M, 8] (src_moe = 1) or dummy
    __global const ushort* weight,    // [C, 4]
    __global const ushort* ring,      // [16, C] (read only)
    __global ushort*       out,       // [M, C]
    __global const ushort* addend,    // [M, C] or dummy
    __global const ushort* residual,  // [M, C] or dummy
    __global const int*    pos_ptr,
    const int M, const int C,
    const int has_addend, const int has_residual, const int src_moe
) {
    int c = get_global_id(0);
    if (c >= C) return;
    int mb = get_group_id(1) * 16;
    int me = min(M, mb + 16);
    int pos0 = pos_ptr[0];
    float w0 = bf16_to_f32(weight[(long)c * 4 + 0]);
    float w1 = bf16_to_f32(weight[(long)c * 4 + 1]);
    float w2 = bf16_to_f32(weight[(long)c * 4 + 2]);
    float w3 = bf16_to_f32(weight[(long)c * 4 + 3]);
    const float scale = 0.4472135955f;
    float p3 = ink2_conv_cur(x_in, part, w, ring, pos0, mb - 3, C, c, src_moe);
    float p2 = ink2_conv_cur(x_in, part, w, ring, pos0, mb - 2, C, c, src_moe);
    float p1 = ink2_conv_cur(x_in, part, w, ring, pos0, mb - 1, C, c, src_moe);
    for (int m = mb; m < me; ++m) {
        float cur = ink2_conv_cur(x_in, part, w, ring, pos0, m, C, c, src_moe);
        float acc = w0 * p3;
        acc = fma(w1, p2, acc);
        acc = fma(w2, p1, acc);
        acc = fma(w3, cur, acc);
        float y = bf16_round((acc + cur) * scale);
        long off = (long)m * C + c;
        if (has_addend) {
            float a = bf16_to_f32(addend[off]);
            if (has_residual) a = bf16_to_f32(residual[off]) + a;
            y = a + y;
        }
        out[off] = f32_to_bf16(y);
        p3 = p2; p2 = p1; p1 = cur;
    }
}

// ring[(pos0 + m) & 15] = cur(m) for the last min(16, M) rows (after ink2_sconv_par / ink2_prologue_kv_par).
// Grid: (ceil(C / 256)) WGs of 256 threads.
__kernel void ink2_ring_commit(
    __global const ushort* x_in, __global const ushort* part, __global const float* w,
    __global ushort* ring, __global const int* pos_ptr, const int M, const int C, const int src_moe
) {
    int c = get_global_id(0);
    if (c >= C) return;
    int pos0 = pos_ptr[0];
    for (int m = max(0, M - 16); m < M; ++m)
        ring[(long)((pos0 + m) & 15) * C + c] = f32_to_bf16(ink2_conv_cur(x_in, part, w, ring, pos0, m, C, c, src_moe));
}

// Branch A of ink2_attn_prologue_all (K/V conv + K L2 clip / V RMSNorm + cache write) in blocks of 16 rows.
// Ring read only; ink2_ring_commit refreshes k_ring / v_ring afterwards.
// Grid: (16 = 8 heads x {K, V}, ceil(M / 16)) WGs of 128 threads.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_prologue_kv_par(
    __global const ushort* k_in, __global const ushort* v_in,
    __global const ushort* wk, __global const ushort* wv,
    __global const ushort* dk, __global const ushort* dv,
    __global const ushort* k_ring, __global const ushort* v_ring,
    __global ushort* k_cache, __global ushort* v_cache,
    __global const int* pos_ptr, const int M, const int kv_cap, const int is_local
) {
    int gid = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int is_global = 1 - is_local;
    int pos0 = pos_ptr[0];
    __local float s_sq[8];
    __local float s_scale;
    int h = gid & 7;
    int is_v = gid >> 3;
    int d = lid;
    int c = h * 128 + d;
    __global const ushort* x_in  = is_v ? v_in   : k_in;
    __global const ushort* w_ptr = is_v ? wv     : wk;
    __global const ushort* dyn   = is_v ? dv     : dk;
    __global const ushort* ring  = is_v ? v_ring : k_ring;
    __global ushort*       cache = is_v ? v_cache : k_cache;
    float w0, w1, w2, w3;
    if (is_global) {
        w0 = bf16_to_f32(w_ptr[0 * 1024 + c]);
        w1 = bf16_to_f32(w_ptr[1 * 1024 + c]);
        w2 = bf16_to_f32(w_ptr[2 * 1024 + c]);
        w3 = bf16_to_f32(w_ptr[3 * 1024 + c]);
    } else {
        w0 = bf16_to_f32(w_ptr[(long)c * 4 + 0]);
        w1 = bf16_to_f32(w_ptr[(long)c * 4 + 1]);
        w2 = bf16_to_f32(w_ptr[(long)c * 4 + 2]);
        w3 = bf16_to_f32(w_ptr[(long)c * 4 + 3]);
    }
    const float scale = is_global ? (1.0f / 3.0f) : 0.4472135955f;
    int mb = get_group_id(1) * 16;
    int me = min(M, mb + 16);
    float p3 = ink2_conv_cur(x_in, 0, 0, ring, pos0, mb - 3, 1024, c, 0);
    float p2 = ink2_conv_cur(x_in, 0, 0, ring, pos0, mb - 2, 1024, c, 0);
    float p1 = ink2_conv_cur(x_in, 0, 0, ring, pos0, mb - 1, 1024, c, 0);
    for (int m = mb; m < me; ++m) {
        int pos = pos0 + m;
        float cur = bf16_to_f32(x_in[(long)m * 1024 + c]);
        float acc;
        if (is_global) {
            long doff = ((long)m * 8 + h) * 4;
            acc = cur * (w0 + bf16_to_f32(dyn[doff + 0]));
            acc = fma(p1, w1 + bf16_to_f32(dyn[doff + 1]), acc);
            acc = fma(p2, w2 + bf16_to_f32(dyn[doff + 2]), acc);
            acc = fma(p3, w3 + bf16_to_f32(dyn[doff + 3]), acc);
        } else {
            acc = p3 * w0;
            acc = fma(p2, w1, acc);
            acc = fma(p1, w2, acc);
            acc = fma(cur, w3, acc);
        }
        float y = bf16_round((acc + cur) * scale);
        float sq = sub_group_reduce_add(y * y);
        if (lane == 0) s_sq[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float tot = s_sq[0]+s_sq[1]+s_sq[2]+s_sq[3]+s_sq[4]+s_sq[5]+s_sq[6]+s_sq[7];
            if (is_v) s_scale = rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
            else {
                float nrm = (tot > 0.0f) ? (tot * rsqrt(tot)) : 0.0f;
                s_scale = fmin(22.627416997969522f / (nrm + 1e-6f), 1.0f);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float mult = s_scale;
        int slot = is_local ? (pos % kv_cap) : pos;
        cache[((long)h * kv_cap + slot) * 128 + d] = f32_to_bf16(y * mult);
        p3 = p2; p2 = p1; p1 = cur;
    }
}

// ============================================================================
// 40. Decode / verify (M <= 16) attention. One WG per (KV head, [split,] query row): the 3 GQA query heads
// share every K/V load; 16 SGs split the key range and walk it 8 keys at a time with all loads issued up
// front (the per-key dependent chains of ink2_rel_attn_local_1pass / ink2_rel_attn_splitkv were latency
// bound). Merge over SGs in the exp2 domain. Row m depends only on row m (M-invariant, ADR-005).
// 256-GRF module only (occupancy is not the limit; the 8-key batch spills at 128 GRF).
// ============================================================================
#define INK2_LD_SG 16
#define INK2_LD_KB 8

// Keys [ks, ke) of KV head hkv for query row m (3 heads): online softmax state in the exp2 domain.
// Relative bias for dist < 1024. slot = kp % kv_cap (local ring) or kp (global cache).
inline void ink2_attn_dec_walk(
    __global const ushort* q_in, __global const ushort* k_cache, __global const ushort* v_cache,
    __global const ushort* rel_bias, int m, int hkv, int q_pos, int ks, int ke, int kv_cap, int is_local,
    float* m_i, float* l_i, float8* acc
) {
    const int lane = get_sub_group_local_id();
    const float qk_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    const float LOG2E = 1.4426950408889634f;
    float8 qv[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        qv[g] = unpack_bf16_8(((__global const uint4*)(q_in + ((long)m * 24 + hkv * 3 + g) * 128))[lane]) * qk_scale_log2;
        m_i[g] = -INFINITY; l_i[g] = 0.0f; acc[g] = (float8)(0.0f);
    }
    __global const ushort* rb = rel_bias + ((long)m * 24 + hkv * 3) * 1024;
    __global const uint4* kbase = (__global const uint4*)(k_cache + (long)hkv * kv_cap * 128);
    __global const uint4* vbase = (__global const uint4*)(v_cache + (long)hkv * kv_cap * 128);
    for (int k0 = ks; k0 < ke; k0 += INK2_LD_KB) {
        uint4 kr[INK2_LD_KB], vr[INK2_LD_KB];
        #pragma unroll
        for (int j = 0; j < INK2_LD_KB; ++j) {
            int kp = min(k0 + j, ke - 1);
            long row = (long)(is_local ? kp % kv_cap : kp) * 16 + lane;
            kr[j] = kbase[row];
            vr[j] = vbase[row];
        }
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float s[INK2_LD_KB];
            float bmax = -INFINITY;
            #pragma unroll
            for (int j = 0; j < INK2_LD_KB; ++j) {
                int kp = k0 + j;
                int dist = q_pos - kp;
                float d = sub_group_reduce_add(dot8(qv[g], unpack_bf16_8(kr[j])));
                if (dist < 1024) d += bf16_to_f32(rb[g * 1024 + max(dist, 0)]) * LOG2E;
                s[j] = (kp < ke) ? d : -INFINITY;
                bmax = fmax(bmax, s[j]);
            }
            float m_new = fmax(m_i[g], bmax);
            float alpha = native_exp2(m_i[g] - m_new);
            float8 a = acc[g] * alpha;
            float l = l_i[g] * alpha;
            #pragma unroll
            for (int j = 0; j < INK2_LD_KB; ++j) {
                float p = native_exp2(s[j] - m_new);
                l += p;
                a = fma(unpack_bf16_8(vr[j]), (float8)(p), a);
            }
            acc[g] = a; l_i[g] = l; m_i[g] = m_new;
        }
    }
}

// Merges the 16 SG states of the WG; thread t < 384 gets head g = t / 128, dim d = t % 128:
// *o = normalized output, *lse = natural-log LSE (-inf when the WG saw no key).
#define INK2_ATTN_DEC_MERGE(BODY)                                                                            \
    __local float s_acc[INK2_LD_SG][3][128];                                                                 \
    __local float s_m[INK2_LD_SG][3];                                                                        \
    __local float s_l[INK2_LD_SG][3];                                                                        \
    {                                                                                                        \
        int sg_ = get_sub_group_id(), lane_ = get_sub_group_local_id();                                      \
        _Pragma("unroll") for (int g = 0; g < 3; ++g) {                                                      \
            vstore8(acc[g], 0, &s_acc[sg_][g][lane_ * 8]);                                                   \
            if (lane_ == 0) { s_m[sg_][g] = m_i[g]; s_l[sg_][g] = l_i[g]; }                                  \
        }                                                                                                    \
    }                                                                                                        \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                            \
    for (int t = get_local_id(0); t < 3 * 128; t += 256) {                                                   \
        int g = t >> 7, d = t & 127;                                                                         \
        float mx = -INFINITY;                                                                                \
        _Pragma("unroll") for (int s = 0; s < INK2_LD_SG; ++s) mx = fmax(mx, s_m[s][g]);                     \
        float L = 0.0f, o = 0.0f;                                                                            \
        _Pragma("unroll") for (int s = 0; s < INK2_LD_SG; ++s) {                                             \
            if (s_m[s][g] > -INFINITY) {                                                                     \
                float w = native_exp2(s_m[s][g] - mx);                                                       \
                L = fma(s_l[s][g], w, L);                                                                    \
                o = fma(s_acc[s][g][d], w, o);                                                               \
            }                                                                                                \
        }                                                                                                    \
        o = (L > 0.0f) ? o / L : 0.0f;                                                                       \
        float lse = (L > 0.0f) ? (mx + native_log2(L)) * 0.6931471805599453f : -INFINITY;                   \
        BODY                                                                                                 \
    }


// Split-KV partials for ink2_rel_attn_combine_gate_sink (same o_part / lse_part layout as
// ink2_rel_attn_splitkv): global layers (all keys) or local layers (the 1024-key window on the ring).
// Grid: (8, num_splits, M) WGs of 256 threads.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_attn_dec_split(
    __global const ushort* q_in,      // [M, 24, 128]
    __global const ushort* k_cache,   // [8, kv_cap, 128]
    __global const ushort* v_cache,
    __global const ushort* rel_bias,  // [M, 24, 1024]
    __global float*        o_part,    // [M, num_splits, 24, 128]
    __global float*        lse_part,  // [M, num_splits, 24]
    __global const int*    pos_ptr,
    const int num_splits,
    const int kv_cap,
    const int is_local
) {
    const int hkv = get_group_id(0);
    const int sp = get_group_id(1);
    const int m = get_group_id(2);
    const int q_pos = pos_ptr[0] + m;
    const int k_lo = is_local ? max(0, q_pos - 1023) : 0;
    const int chunk = (q_pos - k_lo + num_splits) / num_splits;   // ceil(keys / num_splits)
    const int sg_chunk = (chunk + INK2_LD_SG - 1) / INK2_LD_SG;
    const int ws = k_lo + sp * chunk;
    const int we = min(q_pos + 1, ws + chunk);
    const int ks = ws + get_sub_group_id() * sg_chunk;
    const int ke = min(we, ks + sg_chunk);
    float m_i[3], l_i[3];
    float8 acc[3];
    ink2_attn_dec_walk(q_in, k_cache, v_cache, rel_bias, m, hkv, q_pos, ks, ke, kv_cap, is_local, m_i, l_i, acc);
    INK2_ATTN_DEC_MERGE({
        long p_idx = ((long)m * num_splits + sp) * 24 + hkv * 3 + g;
        o_part[p_idx * 128 + d] = o;
        if (d == 0) lse_part[p_idx] = lse;
    })
}

// ============================================================================
// 41. Decode / verify (M <= 16) block AttnRes over INK2_AR_SLICES WGs per (row, query) instead of one WG:
// a single WG keeps too few loads in flight on one Xe core (~30 us per call). Same math as ink2_attn_res
// with a different (fixed) summation order; used for every M <= 16 so row results do not depend on M.
//   ink2_ar_stats: per-slice sum(x^2) and sum(q * x) of every source -> part
//   ink2_ar_mix:   softmax over sources from the slice sums (fixed order), mix; out_fp32, or the mix and
//                  its per-slice sum of squares for ink2_ar_norm
//   ink2_ar_norm:  RMSNorm * norm_w -> out_bf16 (also after ink2_blend_part)
// Grid: (INK2_AR_SLICES, M, Q) WGs of 256 threads; element c = slice * 256 + lid (D = 2304 = 9 * 256).
// ============================================================================
#define INK2_AR_SLICES 9

inline float ink2_ar_src(__global const ushort* stack, __global const ushort* last_src, __global const ushort* addend,
                         long stack_stride_s, long row_off, int n, int n_stack, int has_addend, int c) {
    if (n < n_stack) return bf16_to_f32(stack[(long)n * stack_stride_s + row_off + c]);
    float x = bf16_to_f32(last_src[row_off + c]);
    if (has_addend) x += bf16_to_f32(addend[row_off + c]);
    return x;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_ar_stats(
    __global const ushort* stack, __global const ushort* last_src, __global const ushort* addend,
    __global const float* queries,   // [Q, D]
    __global float* part,            // [Q, M, INK2_AR_MAX_SRC, INK2_AR_SLICES, 2]
    const long stack_stride_s, const int M, const int D, const int n_stack, const int has_addend
) {
    const int sl = get_group_id(0), m = get_group_id(1), q = get_group_id(2);
    const int lid = get_local_id(0), sg = lid >> 4, lane = lid & 15;
    const int c = sl * 256 + lid;
    const long row_off = (long)m * D;
    const int n_src = n_stack + 1;
    const float qv = queries[(long)q * D + c];
    __local float s_sq[INK2_AR_MAX_SRC][16], s_dt[INK2_AR_MAX_SRC][16];
    #pragma unroll
    for (int n = 0; n < INK2_AR_MAX_SRC; ++n) {
        if (n < n_src) {
            float x = ink2_ar_src(stack, last_src, addend, stack_stride_s, row_off, n, n_stack, has_addend, c);
            float sq = sub_group_reduce_add(x * x);
            float dt = sub_group_reduce_add(qv * x);
            if (lane == 0) { s_sq[n][sg] = sq; s_dt[n][sg] = dt; }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < n_src) {
        float tsq = sub_group_reduce_add(s_sq[sg][lane]);
        float tdt = sub_group_reduce_add(s_dt[sg][lane]);
        if (lane == 0) {
            long o = ((((long)q * M + m) * INK2_AR_MAX_SRC + sg) * INK2_AR_SLICES + sl) * 2;
            part[o] = tsq;
            part[o + 1] = tdt;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_ar_mix(
    __global const ushort* stack, __global const ushort* last_src, __global const ushort* addend,
    __global const float* part,
    __global float* out_fp32,        // [Q, M, D]: the mix (apply_norm == 0) or its pre-norm value
    __global float* norm_part,       // [Q, M, INK2_AR_SLICES] (apply_norm != 0)
    const long stack_stride_s, const int M, const int D, const int n_stack, const int has_addend,
    const int normalize_values, const int apply_norm, const float eps
) {
    const int sl = get_group_id(0), m = get_group_id(1), q = get_group_id(2);
    const int lid = get_local_id(0), sg = lid >> 4, lane = lid & 15;
    const int c = sl * 256 + lid;
    const long row_off = (long)m * D;
    const int n_src = n_stack + 1;
    __local float s_w[INK2_AR_MAX_SRC];
    __local float s_sq[16];
    if (lid == 0) {
        float logit[INK2_AR_MAX_SRC], inv_rms[INK2_AR_MAX_SRC];
        __global const float* pq = part + ((long)q * M + m) * INK2_AR_MAX_SRC * INK2_AR_SLICES * 2;
        for (int n = 0; n < n_src; ++n) {
            float tsq = 0.0f, tdt = 0.0f;
            for (int s = 0; s < INK2_AR_SLICES; ++s) {
                tsq += pq[(n * INK2_AR_SLICES + s) * 2];
                tdt += pq[(n * INK2_AR_SLICES + s) * 2 + 1];
            }
            float rstd = rsqrt(fma(tsq, 1.0f / (float)D, eps));
            inv_rms[n] = rstd;
            logit[n] = tdt * rstd;
        }
        float mx = logit[0];
        for (int n = 1; n < n_src; ++n) mx = fmax(mx, logit[n]);
        float psum = 0.0f;
        for (int n = 0; n < n_src; ++n) { logit[n] = exp(logit[n] - mx); psum += logit[n]; }
        float inv_sum = 1.0f / psum;
        for (int n = 0; n < n_src; ++n) {
            float w = logit[n] * inv_sum;
            if (normalize_values) w *= inv_rms[n];
            s_w[n] = w;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float acc = 0.0f;
    #pragma unroll
    for (int n = 0; n < INK2_AR_MAX_SRC; ++n)
        if (n < n_src) acc = fma(s_w[n], ink2_ar_src(stack, last_src, addend, stack_stride_s, row_off, n, n_stack, has_addend, c), acc);
    long out_off = ((long)q * M + m) * D;
    out_fp32[out_off + c] = acc;
    if (apply_norm) {
        float sq = sub_group_reduce_add(acc * acc);
        if (lane == 0) s_sq[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float tot = sub_group_reduce_add(s_sq[lane]);
            if (lane == 0) norm_part[((long)q * M + m) * INK2_AR_SLICES + sl] = tot;
        }
    }
}

__kernel void ink2_ar_norm(
    __global const float* mixed,     // [Q, M, D]
    __global const float* norm_part, // [Q, M, INK2_AR_SLICES]
    __global const ushort* norm_w,   // [Q, norm_stride] (norm_stride 0: one row for every q)
    __global ushort* out_bf16,       // [Q, M, D]
    const int M, const int D, const long norm_stride, const float eps
) {
    const int sl = get_group_id(0), m = get_group_id(1), q = get_group_id(2);
    const int c = sl * 256 + get_local_id(0);
    __global const float* np = norm_part + ((long)q * M + m) * INK2_AR_SLICES;
    float tot = 0.0f;
    for (int s = 0; s < INK2_AR_SLICES; ++s) tot += np[s];
    float rstd = rsqrt(tot / (float)D + eps);
    long off = ((long)q * M + m) * D + c;
    out_bf16[off] = f32_to_bf16((mixed[off] * rstd) * bf16_to_f32(norm_w[(long)q * norm_stride + c]));
}

// ============================================================================
// 42. Decode / verify (M <= 16) small kernels spread over more Xe cores, one arithmetic for every M:
// ink2_gemv_splitk (loop-controller down projection, MoE router), ink2_blend_part (+ ink2_ar_norm),
// two-stage argmax.
// ============================================================================
// Y[s, m, n] = X[s, m, :] . W[s, n, :] (BF16), K a multiple of 128; 4 SGs take the 128-element steps
// st = sg, sg + 4, ... and are summed in SG order. Grid: (N, M, S) WGs of 64 threads.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_gemv_splitk(
    __global const ushort* X,   // [S, M, K]
    __global const ushort* W,   // [S, N, K]
    __global void*         Y,   // [S, M, N] F32 (out_f32) or BF16
    const int M, const int N, const int K, const int out_f32
) {
    const int n = get_group_id(0), m = get_group_id(1), s = get_group_id(2);
    const int lid = get_local_id(0), sg = lid >> 4, lane = lid & 15;
    __global const uint4* xr = (__global const uint4*)(X + ((long)s * M + m) * K);
    __global const uint4* wr = (__global const uint4*)(W + ((long)s * N + n) * K);
    float acc = 0.0f;
    #pragma unroll 3
    for (int st = sg; st < (K >> 7); st += 4) {
        int vi = st * 16 + lane;
        acc += dot8(unpack_bf16_8(xr[vi]), unpack_bf16_8(wr[vi]));
    }
    acc = sub_group_reduce_add(acc);
    __local float s_p[4];
    if (lane == 0) s_p[sg] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float tot = ((s_p[0] + s_p[1]) + s_p[2]) + s_p[3];
        long off = ((long)s * M + m) * N + n;
        if (out_f32) ((__global float*)Y)[off] = tot;
        else ((__global ushort*)Y)[off] = f32_to_bf16(tot);
    }
}

// Loop-controller blend x = (1 - tanh(f)) * dest + tanh(g) * msg (as ink2_blend_rms_norm) -> mixed, plus
// per-slice sum(x^2) for ink2_ar_norm. Grid: (INK2_AR_SLICES, M, S) WGs of 256 threads.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_blend_part(
    __global const float* dest, __global const float* msg, __global const float* gain_forget,
    __global float* mixed,           // [S, M, D]
    __global float* norm_part,       // [S, M, INK2_AR_SLICES]
    const long dest_stride_s, const int M, const int D
) {
    const int sl = get_group_id(0), m = get_group_id(1), s = get_group_id(2);
    const int lid = get_local_id(0), sg = lid >> 4, lane = lid & 15;
    const int c = sl * 256 + lid;
    const long row = (long)s * M + m;
    float d = dest[(long)s * dest_stride_s + (long)m * D + c];
    float g = msg[row * D + c];
    float gain = tanh(gain_forget[row * (2 * D) + c]);
    float forg = tanh(gain_forget[row * (2 * D) + D + c]);
    float x = (1.0f - forg) * d + gain * g;
    mixed[row * D + c] = x;
    float sq = sub_group_reduce_add(x * x);
    __local float s_sq[16];
    if (lane == 0) s_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tot = sub_group_reduce_add(s_sq[lane]);
        if (lane == 0) norm_part[row * INK2_AR_SLICES + sl] = tot;
    }
}

// Argmax in two stages (exact; ties -> lowest index, as ink2_argmax). Stage 1: grid (INK2_AM_PARTS, M) WGs
// of 256 threads over contiguous chunks; stage 2: grid (M) WGs of INK2_AM_PARTS threads.
#define INK2_AM_PARTS 64
inline void ink2_am_tree(__local float* sv, __local int* si, int lid, int n) {
    for (int stride = n >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) {
            float v2 = sv[lid + stride];
            int i2 = si[lid + stride];
            if (v2 > sv[lid] || (v2 == sv[lid] && i2 < si[lid])) { sv[lid] = v2; si[lid] = i2; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void ink2_argmax_part(__global const float* logits, __global float* pv, __global int* pi, const int V) {
    const int p = get_group_id(0), m = get_group_id(1), lid = get_local_id(0);
    const int chunk = (V + INK2_AM_PARTS - 1) / INK2_AM_PARTS;
    const int i0 = p * chunk, i1 = min(V, i0 + chunk);
    __global const float* row = logits + (long)m * V;
    float best_v = -INFINITY;
    int best_i = V;
    for (int i = i0 + lid; i < i1; i += 256) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    __local float sv[256];
    __local int si[256];
    sv[lid] = best_v; si[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    ink2_am_tree(sv, si, lid, 256);
    if (lid == 0) { pv[m * INK2_AM_PARTS + p] = sv[0]; pi[m * INK2_AM_PARTS + p] = si[0]; }
}

__kernel void ink2_argmax_final(__global const float* pv, __global const int* pi, __global int* out_tok) {
    const int m = get_group_id(0), lid = get_local_id(0);
    __local float sv[INK2_AM_PARTS];
    __local int si[INK2_AM_PARTS];
    sv[lid] = pv[m * INK2_AM_PARTS + lid]; si[lid] = pi[m * INK2_AM_PARTS + lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    ink2_am_tree(sv, si, lid, INK2_AM_PARTS);
    if (lid == 0) out_tok[m] = (sv[0] == -INFINITY) ? 0 : si[0];   // all -inf: 0, as ink2_argmax
}

// Loop-controller up projection for M <= 16: Y[s, m, n] = X[s, m, 0:64] . W[s, n, 0:64], one output per
// work-item (64 sequential FMAs; the X row is a broadcast load). Grid: (N / 64, M, S) WGs of 64 threads.
__kernel void ink2_ctrl_up_lane(
    __global const ushort* X,   // [S, M, 64]
    __global const ushort* W,   // [S, N, 64]
    __global float*        Y,   // [S, M, N]
    const int M, const int N
) {
    const int n = get_global_id(0), m = get_group_id(1), s = get_group_id(2);
    __global const uint4* xr = (__global const uint4*)(X + ((long)s * M + m) * 64);
    __global const uint4* wr = (__global const uint4*)(W + ((long)s * N + n) * 64);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float8 x = unpack_bf16_8(xr[i]);
        float8 w = unpack_bf16_8(wr[i]);
        acc = fma(x.s0, w.s0, acc); acc = fma(x.s1, w.s1, acc);
        acc = fma(x.s2, w.s2, acc); acc = fma(x.s3, w.s3, acc);
        acc = fma(x.s4, w.s4, acc); acc = fma(x.s5, w.s5, acc);
        acc = fma(x.s6, w.s6, acc); acc = fma(x.s7, w.s7, acc);
    }
    Y[((long)s * M + m) * N + n] = acc;
}

// Attention output projection for M <= 16 (K = 3072): ink2_bf16_xmx_bf16_32 with K split over the 4 SGs of a
// WG (quarters summed in SG order): 288 SGs instead of 72. Grid: (ceil(N / 32), ceil(M / 16)) WGs of 64.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink2_bf16_xmx_bf16_32_k4(
    __global const ushort* A, // [M, K]
    __global const ushort* W, // [N, K]
    __global ushort*       C, // [M, N]
    const int M, const int N, const int K
) {
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int n0 = get_group_id(0) * 32;
    const int m0 = get_group_id(1) * 16;
    const int m = m0 + lane;
    const bool m_valid = (m < M);
    const int kq = K >> 2;
    float8 acc[4] = {(float8)(0.0f), (float8)(0.0f), (float8)(0.0f), (float8)(0.0f)};
    for (int k0 = sg * kq; k0 < (sg + 1) * kq; k0 += 32) {
        ushort wb[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)W, K * 2, N, K * 2, (int2)(k0, n0), wb);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m_valid) {
            __global const uint4* ap = (__global const uint4*)(A + (long)m * K + k0);
            a0 = as_int8((uint8)(ap[0], ap[1]));
            a1 = as_int8((uint8)(ap[2], ap[3]));
        }
        #pragma unroll
        for (int x = 0; x < 4; ++x) {
            acc[x] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[8 * x])), a0, acc[x]);
            acc[x] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[32 + 8 * x])), a1, acc[x]);
        }
    }
    __local float s_acc[4][32][16];
    #pragma unroll
    for (int x = 0; x < 4; ++x)
        #pragma unroll
        for (int r = 0; r < 8; ++r) s_acc[sg][8 * x + r][lane] = acc[x][r];
    barrier(CLK_LOCAL_MEM_FENCE);
    // 64 threads: row pair (2 rows of 32 per thread x 16 columns)
    const int lid = get_local_id(0);
    const int col = lid & 15;
    if (m0 + col < M) {
        for (int row = lid >> 4; row < 32; row += 4) {
            if (n0 + row < N) {
                float v = ((s_acc[0][row][col] + s_acc[1][row][col]) + s_acc[2][row][col]) + s_acc[3][row][col];
                C[(long)(m0 + col) * N + n0 + row] = intel_convert_bfloat16_as_ushort(v);
            }
        }
    }
}
#endif // INKLING2_DECODE128_ONLY
