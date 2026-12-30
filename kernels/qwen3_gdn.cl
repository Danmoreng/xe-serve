// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// @parity-family: qwen3_hybrid_decode_verify

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#include "dg2_dpas.h"
// Qwen3.5 / Qwen3.8 Hybrid GDN + Full-Attention OpenCL Kernels (ADR-006)
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
inline float dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}

// Vectorized 8x BF16 helpers (packed in uint4) for coalesced 16B norm/residual ops.
inline float q3_u4_sumsq(const uint4 v) {
    float s = 0.0f;
    float a, b;
    a = as_float((v.x & 0xFFFFu) << 16); b = as_float(v.x & 0xFFFF0000u); s = fma(a, a, s); s = fma(b, b, s);
    a = as_float((v.y & 0xFFFFu) << 16); b = as_float(v.y & 0xFFFF0000u); s = fma(a, a, s); s = fma(b, b, s);
    a = as_float((v.z & 0xFFFFu) << 16); b = as_float(v.z & 0xFFFF0000u); s = fma(a, a, s); s = fma(b, b, s);
    a = as_float((v.w & 0xFFFFu) << 16); b = as_float(v.w & 0xFFFF0000u); s = fma(a, a, s); s = fma(b, b, s);
    return s;
}

inline uint4 q3_u4_add_bf16(const uint4 hv, const uint4 dv, float* sum_sq) {
    float s = *sum_sq;
    uint out[4];
    const uint ha[4] = {hv.x, hv.y, hv.z, hv.w};
    const uint da[4] = {dv.x, dv.y, dv.z, dv.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const ushort lo = f32_to_bf16(as_float((ha[k] & 0xFFFFu) << 16) + as_float((da[k] & 0xFFFFu) << 16));
        const ushort hi = f32_to_bf16(as_float(ha[k] & 0xFFFF0000u)     + as_float(da[k] & 0xFFFF0000u));
        const float flo = bf16_to_f32(lo);
        const float fhi = bf16_to_f32(hi);
        s = fma(flo, flo, s);
        s = fma(fhi, fhi, s);
        out[k] = (uint)lo | ((uint)hi << 16);
    }
    *sum_sq = s;
    return (uint4)(out[0], out[1], out[2], out[3]);
}

inline uint4 q3_u4_scale_1pw(const uint4 hv, const uint4 wv, const float inv_rms) {
    uint out[4];
    const uint ha[4] = {hv.x, hv.y, hv.z, hv.w};
    const uint wa[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float h0 = as_float((ha[k] & 0xFFFFu) << 16);
        const float w0 = 1.0f + as_float((wa[k] & 0xFFFFu) << 16);
        const float h1 = as_float(ha[k] & 0xFFFF0000u);
        const float w1 = 1.0f + as_float(wa[k] & 0xFFFF0000u);
        const ushort o0 = f32_to_bf16(h0 * inv_rms * w0);
        const ushort o1 = f32_to_bf16(h1 * inv_rms * w1);
        out[k] = (uint)o0 | ((uint)o1 << 16);
    }
    return (uint4)(out[0], out[1], out[2], out[3]);
}

// Exact in-register 128-point FWHT matching hf_int4_kernels.cl::fwht128_sg16 bit-for-bit.
inline void q3_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 8);
        v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    const float inv_s = 0.088388347648f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float a = v[j], b = v[j + 4];
        v[j]     = (a + b) * inv_s;
        v[j + 4] = (a - b) * inv_s;
    }
}

// 1. GemmaRMSNorm / Qwen3NextRMSNorm: y = rmsnorm(x, eps) * (1.0f + w)
//    Vectorized uint4 (8 BF16s/thread), 4x uint4 register cache (single-pass H <= 8192), 1 SLM barrier.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_rmsnorm_1pw_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global ushort*       restrict out,
    const int H,
    const float eps
) {
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sums[16];

    global const ushort* xr   = x   + (long)m * H;
    global ushort*       orow = out + (long)m * H;

    if ((H & 7) == 0) {
        const int n_vec = H >> 3;
        global const uint4* x4 = (global const uint4*)xr;
        global const uint4* w4 = (global const uint4*)w;
        global uint4*       o4 = (global uint4*)orow;

        uint4 xc[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int v = lid + c * 256;
            if (v < n_vec) {
                xc[c] = x4[v];
                sum_sq += q3_u4_sumsq(xc[c]);
            }
        }
        for (int v = lid + 1024; v < n_vec; v += 256) {
            sum_sq += q3_u4_sumsq(x4[v]);
        }

        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_rms = rsqrt(sub_group_reduce_add(sg_sums[lane]) / (float)H + eps);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int v = lid + c * 256;
            if (v < n_vec) {
                o4[v] = q3_u4_scale_1pw(xc[c], w4[v], inv_rms);
            }
        }
        for (int v = lid + 1024; v < n_vec; v += 256) {
            o4[v] = q3_u4_scale_1pw(x4[v], w4[v], inv_rms);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = rsqrt(sub_group_reduce_add(sg_sums[lane]) / (float)H + eps);

    for (int i = lid; i < H; i += 256) {
        float scale = 1.0f + bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * scale);
    }
}

// 2. Fused residual add + (1+w) RMSNorm
//    Vectorized uint4 (8 BF16s/thread), 4x uint4 register cache (eliminates Pass-2 hr re-read for H <= 8192), 1 barrier.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_add_rmsnorm_1pw_bf16(
    global ushort*       restrict hidden,
    global const ushort* restrict delta,
    global const ushort* restrict w,
    global ushort*       restrict norm_out,
    const int H,
    const float eps
) {
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sums[16];

    global ushort*       hr   = hidden   + (long)m * H;
    global const ushort* dr   = delta    + (long)m * H;
    global ushort*       orow = norm_out + (long)m * H;

    if ((H & 7) == 0) {
        const int n_vec = H >> 3;
        global uint4*       h4 = (global uint4*)hr;
        global const uint4* d4 = (global const uint4*)dr;
        global const uint4* w4 = (global const uint4*)w;
        global uint4*       o4 = (global uint4*)orow;

        uint4 hc[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int v = lid + c * 256;
            if (v < n_vec) {
                hc[c] = q3_u4_add_bf16(h4[v], d4[v], &sum_sq);
                h4[v] = hc[c];
            }
        }
        for (int v = lid + 1024; v < n_vec; v += 256) {
            h4[v] = q3_u4_add_bf16(h4[v], d4[v], &sum_sq);
        }

        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_rms = rsqrt(sub_group_reduce_add(sg_sums[lane]) / (float)H + eps);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int v = lid + c * 256;
            if (v < n_vec) {
                o4[v] = q3_u4_scale_1pw(hc[c], w4[v], inv_rms);
            }
        }
        for (int v = lid + 1024; v < n_vec; v += 256) {
            o4[v] = q3_u4_scale_1pw(h4[v], w4[v], inv_rms);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        ushort hb = f32_to_bf16(bf16_to_f32(hr[i]) + bf16_to_f32(dr[i]));
        hr[i] = hb;
        float v = bf16_to_f32(hb);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = rsqrt(sub_group_reduce_add(sg_sums[lane]) / (float)H + eps);

    for (int i = lid; i < H; i += 256) {
        float scale = 1.0f + bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(bf16_to_f32(hr[i]) * inv_rms * scale);
    }
}


// 2b. Fused residual add + (1+w) RMSNorm + DFlash-2 aux hidden tap write (ADR-007 B1)
//     Writes post-residual hidden (bf16(hr[i] + dr[i])) into aux_taps[m * num_taps * H + tap_idx * H + i].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_add_rmsnorm_1pw_tap_bf16(
    global ushort*       restrict hidden,
    global const ushort* restrict delta,
    global const ushort* restrict w,
    global ushort*       restrict norm_out,
    global ushort*       restrict aux_taps,
    const int H,
    const int tap_idx,
    const int num_taps,
    const float eps
) {
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sums[16];

    global ushort*       hr   = hidden   + (long)m * H;
    global const ushort* dr   = delta    + (long)m * H;
    global ushort*       orow = norm_out + (long)m * H;
    global ushort*       trow = aux_taps + ((long)m * num_taps + tap_idx) * H;

    if ((H & 7) == 0) {
        const int n_vec = H >> 3;
        global uint4*       h4 = (global uint4*)hr;
        global const uint4* d4 = (global const uint4*)dr;
        global const uint4* w4 = (global const uint4*)w;
        global uint4*       o4 = (global uint4*)orow;
        global uint4*       t4 = (global uint4*)trow;

        uint4 hc[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int v = lid + c * 256;
            if (v < n_vec) {
                hc[c] = q3_u4_add_bf16(h4[v], d4[v], &sum_sq);
                h4[v] = hc[c];
                t4[v] = hc[c];
            }
        }
        for (int v = lid + 1024; v < n_vec; v += 256) {
            const uint4 hb = q3_u4_add_bf16(h4[v], d4[v], &sum_sq);
            h4[v] = hb;
            t4[v] = hb;
        }

        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_rms = rsqrt(sub_group_reduce_add(sg_sums[lane]) / (float)H + eps);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int v = lid + c * 256;
            if (v < n_vec) {
                o4[v] = q3_u4_scale_1pw(hc[c], w4[v], inv_rms);
            }
        }
        for (int v = lid + 1024; v < n_vec; v += 256) {
            o4[v] = q3_u4_scale_1pw(h4[v], w4[v], inv_rms);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        ushort hb = f32_to_bf16(bf16_to_f32(hr[i]) + bf16_to_f32(dr[i]));
        hr[i] = hb;
        trow[i] = hb;
        float v = bf16_to_f32(hb);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = rsqrt(sub_group_reduce_add(sg_sums[lane]) / (float)H + eps);

    for (int i = lid; i < H; i += 256) {
        float scale = 1.0f + bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(bf16_to_f32(hr[i]) * inv_rms * scale);
    }
}

// 3. Causal depthwise conv1d (kernel=4, no bias) + SiLU, safe for arbitrary M & rollback!
//    Reads raw_in[m * in_stride + c], uses ONLY pre-batch history (pos0-3..pos0-1) from conv_ring[16, C].
//    If save_raw != 0: writes raw_save[m * C + c] = raw_in[m * in_stride + c] (for speculative commit).
//    If commit_ring != 0: writes ONLY the last min(M, 3) raw positions to conv_ring[(pos0+m)&15, c].
kernel void qwen3_gdn_conv_silu_bf16(
    global const ushort* restrict raw_in,    // [M, in_stride]
    global const ushort* restrict conv_w,    // [C, 4] BF16 (oldest..newest)
    global ushort*       restrict conv_ring, // [16, C] BF16
    global ushort*       restrict qkv_conv,  // [M, C] BF16
    global ushort*       restrict raw_save,  // [M, C] BF16 or dummy
    global ushort*       restrict ab_save,   // [M, ab_dim] BF16 or dummy (copied when save_raw && ab_dim > 0)
    global const int*    restrict positions, // [M] (contiguous from pos0)
    const int M,
    const int C,
    const int in_stride,
    const int ab_offset,
    const int ab_dim,
    const int commit_ring,
    const int save_raw
) {
    int c = (int)get_global_id(0);
    if (c >= C) return;

    int pos0 = positions[0];
    float w0 = bf16_to_f32(conv_w[(long)c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[(long)c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[(long)c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[(long)c * 4 + 3]);

    float p3 = (pos0 >= 3) ? bf16_to_f32(conv_ring[(long)((pos0 - 3) & 15) * C + c]) : 0.0f;
    float p2 = (pos0 >= 2) ? bf16_to_f32(conv_ring[(long)((pos0 - 2) & 15) * C + c]) : 0.0f;
    float p1 = (pos0 >= 1) ? bf16_to_f32(conv_ring[(long)((pos0 - 1) & 15) * C + c]) : 0.0f;

    int ring_write_start = (M > 3) ? (M - 3) : 0;
    for (int m = 0; m < M; ++m) {
        ushort cur_b = raw_in[(long)m * in_stride + c];
        if (save_raw) {
            raw_save[(long)m * C + c] = cur_b;
            if (c < ab_dim) {
                ab_save[(long)m * ab_dim + c] = raw_in[(long)m * in_stride + ab_offset + c];
            }
        }
        float cur = bf16_to_f32(cur_b);
        float acc = w0 * p3;
        acc = fma(w1, p2, acc);
        acc = fma(w2, p1, acc);
        acc = fma(w3, cur, acc);
        float y = acc / (1.0f + exp(-acc));
        qkv_conv[(long)m * C + c] = f32_to_bf16(y);

        if (commit_ring && m >= ring_write_start) {
            conv_ring[(long)((pos0 + m) & 15) * C + c] = cur_b;
        }
        p3 = p2;
        p2 = p1;
        p1 = cur;
    }
}

// 3b. Verify variant of the conv above: one work-group row per token, so M = 2..16 run in parallel instead of as a
//     loop inside each channel. History of the rows before pos0 comes from the committed ring, history inside the batch
//     from raw_in. It never writes the ring (the commit does), which is why any M is race free. Same FMA order as
//     qwen3_gdn_conv_silu_bf16, so the output is bit-identical. Saves the raw rows (and a fused a/b slice) for commit.
//     Grid: (ceil(C / 256), M, 1), Local: (256, 1, 1)
kernel void qwen3_gdn_conv_silu_verify_bf16(
    global const ushort* restrict raw_in,    // [M, in_stride]
    global const ushort* restrict conv_w,    // [C, 4] BF16 (oldest..newest)
    global const ushort* restrict conv_ring, // [16, C] BF16
    global ushort*       restrict qkv_conv,  // [M, C] BF16
    global ushort*       restrict raw_save,  // [M, C] BF16
    global ushort*       restrict ab_save,   // [M, ab_dim] BF16 (untouched when ab_dim == 0)
    global const int*    restrict positions, // [M] (contiguous from pos0)
    const int C,
    const int in_stride,
    const int ab_offset,
    const int ab_dim
) {
    int c = (int)get_global_id(0);
    if (c >= C) return;
    int m = (int)get_group_id(1);
    int pos = positions[0] + m;

    ushort cur_b = raw_in[(long)m * in_stride + c];
    raw_save[(long)m * C + c] = cur_b;
    if (c < ab_dim) {
        ab_save[(long)m * ab_dim + c] = raw_in[(long)m * in_stride + ab_offset + c];
    }

    float p3 = (m >= 3) ? bf16_to_f32(raw_in[(long)(m - 3) * in_stride + c])
                        : ((pos >= 3) ? bf16_to_f32(conv_ring[(long)((pos - 3) & 15) * C + c]) : 0.0f);
    float p2 = (m >= 2) ? bf16_to_f32(raw_in[(long)(m - 2) * in_stride + c])
                        : ((pos >= 2) ? bf16_to_f32(conv_ring[(long)((pos - 2) & 15) * C + c]) : 0.0f);
    float p1 = (m >= 1) ? bf16_to_f32(raw_in[(long)(m - 1) * in_stride + c])
                        : ((pos >= 1) ? bf16_to_f32(conv_ring[(long)((pos - 1) & 15) * C + c]) : 0.0f);

    float acc = bf16_to_f32(conv_w[(long)c * 4 + 0]) * p3;
    acc = fma(bf16_to_f32(conv_w[(long)c * 4 + 1]), p2, acc);
    acc = fma(bf16_to_f32(conv_w[(long)c * 4 + 2]), p1, acc);
    acc = fma(bf16_to_f32(conv_w[(long)c * 4 + 3]), bf16_to_f32(cur_b), acc);
    qkv_conv[(long)m * C + c] = f32_to_bf16(acc / (1.0f + exp(-acc)));
}

// 4. Gated DeltaNet FP32 Recurrence (Dk=128, Dv=128) — 0-SLM, 0-spill, exact M-invariant!
//    Grid: (Hv, Dv / 8, 1), Local: (128, 1, 1) [8 subgroups x 16 lanes]
//    Each subgroup owns 1 row v of S[hv, v, 0..127] (float8 per lane = 128 FP32 dims).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_gdn_step_f32(
    global const ushort* restrict qkv_conv, // [M, 2*Hk*128 + Hv*128]
    global const ushort* restrict ab_in,    // [M, 2*Hv] (a[0..Hv-1], b[Hv..2*Hv-1])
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
    int vblk = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int v    = vblk * 8 + sg;
    int hk   = hv / (Hv / Hk);

    int q_dim = Hk * 128;
    int k_dim = Hk * 128;
    int c_qkv = q_dim + k_dim + Hv * 128;

    float a_exp = exp(A_log[hv]);
    float dt_b  = dt_bias[hv];
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    // Load S[hv, v, 0..127] ONCE into registers via coalesced 512B block_read8 (j*16+lane bit-exact with m8/m1)
    long s_off = ((long)hv * 128 + v) * 128;
    global uint* s_ptr = (global uint*)(S_state + s_off);
    float8 s_row = as_float8(intel_sub_group_block_read8(s_ptr));

    for (int t = 0; t < M; ++t) {
        global const ushort* row_qkv = qkv_conv + (long)t * c_qkv;
        ushort8 qp = intel_sub_group_block_read_us8(row_qkv + (long)hk * 128);
        float8 qv = (float8)(
            bf16_to_f32(qp.s0), bf16_to_f32(qp.s1), bf16_to_f32(qp.s2), bf16_to_f32(qp.s3),
            bf16_to_f32(qp.s4), bf16_to_f32(qp.s5), bf16_to_f32(qp.s6), bf16_to_f32(qp.s7)
        );
        ushort8 kp = intel_sub_group_block_read_us8(row_qkv + (long)(q_dim + hk * 128));
        float8 kv = (float8)(
            bf16_to_f32(kp.s0), bf16_to_f32(kp.s1), bf16_to_f32(kp.s2), bf16_to_f32(kp.s3),
            bf16_to_f32(kp.s4), bf16_to_f32(kp.s5), bf16_to_f32(kp.s6), bf16_to_f32(kp.s7)
        );

        float q_sq = sub_group_reduce_add(dot8(qv, qv));
        float k_sq = sub_group_reduce_add(dot8(kv, kv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        kv *= rsqrt(k_sq + 1e-6f);

        float a_val = bf16_to_f32(ab_in[(long)t * ab_stride + hv]);
        float b_val = bf16_to_f32(ab_in[(long)t * ab_stride + Hv + hv]);
        float x_a   = a_val + dt_b;
        float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float decay = exp(-a_exp * sp);
        float beta  = 1.0f / (1.0f + exp(-b_val));

        float v_val = bf16_to_f32(row_qkv[q_dim + k_dim + hv * 128 + v]);

        s_row *= decay;
        float kv_mem = sub_group_reduce_add(dot8(s_row, kv));
        float delta  = (v_val - kv_mem) * beta;
        s_row = fma((float8)(delta), kv, s_row);

        if (write_out) {
            float o_val = sub_group_reduce_add(dot8(s_row, qv));
            if (lane == 0) {
                o_out[(long)t * (Hv * 128) + hv * 128 + v] = f32_to_bf16(o_val);
            }
        }
    }

    if (commit_state) {
        intel_sub_group_block_write8(s_ptr, as_uint8(s_row));
    }
}

inline float8 q3_bf16_to_f32_8(ushort8 b) {
    return (float8)(
        bf16_to_f32(b.s0), bf16_to_f32(b.s1), bf16_to_f32(b.s2), bf16_to_f32(b.s3),
        bf16_to_f32(b.s4), bf16_to_f32(b.s5), bf16_to_f32(b.s6), bf16_to_f32(b.s7)
    );
}

inline float8 q3_round_bf16_f8(float8 f) {
    return q3_bf16_to_f32_8(intel_convert_bfloat168_as_ushort8(f));
}

// 4b. Gated DeltaNet BF16-stored / FP32-accumulated Recurrence (XE_GDN_SSTATE=bf16, VER-014).
//     Loads/stores S_state as BF16 (256B block read/write = 2.0x less traffic); all recurrence math
//     stays FP32 and rounds S to BF16 between tokens so M > 1 verify/commit is bit-exact with M = 1.
//     Grid: (Hv, Dv / 8, 1), Local: (128, 1, 1) [8 subgroups x 16 lanes]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_gdn_step_bf16s(
    global const ushort* restrict qkv_conv, // [M, 2*Hk*128 + Hv*128]
    global const ushort* restrict ab_in,    // [M, 2*Hv] (a[0..Hv-1], b[Hv..2*Hv-1])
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
    int vblk = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int v    = vblk * 8 + sg;
    int hk   = hv / (Hv / Hk);

    int q_dim = Hk * 128;
    int k_dim = Hk * 128;
    int c_qkv = q_dim + k_dim + Hv * 128;

    float a_exp = exp(A_log[hv]);
    float dt_b  = dt_bias[hv];
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    // Load S[hv, v, 0..127] ONCE from BF16 into FP32 registers via coalesced 256B block_read_us8.
    long s_off = ((long)hv * 128 + v) * 128;
    global ushort* s_ptr = S_state + s_off;
    float8 s_row = q3_bf16_to_f32_8(intel_sub_group_block_read_us8(s_ptr));

    for (int t = 0; t < M; ++t) {
        global const ushort* row_qkv = qkv_conv + (long)t * c_qkv;
        ushort8 qp = intel_sub_group_block_read_us8(row_qkv + (long)hk * 128);
        float8 qv = q3_bf16_to_f32_8(qp);
        ushort8 kp = intel_sub_group_block_read_us8(row_qkv + (long)(q_dim + hk * 128));
        float8 kv = q3_bf16_to_f32_8(kp);

        float q_sq = sub_group_reduce_add(dot8(qv, qv));
        float k_sq = sub_group_reduce_add(dot8(kv, kv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        kv *= rsqrt(k_sq + 1e-6f);

        float a_val = bf16_to_f32(ab_in[(long)t * ab_stride + hv]);
        float b_val = bf16_to_f32(ab_in[(long)t * ab_stride + Hv + hv]);
        float x_a   = a_val + dt_b;
        float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float decay = exp(-a_exp * sp);
        float beta  = 1.0f / (1.0f + exp(-b_val));

        float v_val = bf16_to_f32(row_qkv[q_dim + k_dim + hv * 128 + v]);

        s_row *= decay;
        float kv_mem = sub_group_reduce_add(dot8(s_row, kv));
        float delta  = (v_val - kv_mem) * beta;
        s_row = fma((float8)(delta), kv, s_row);

        if (write_out) {
            float o_val = sub_group_reduce_add(dot8(s_row, qv));
            if (lane == 0) {
                o_out[(long)t * (Hv * 128) + hv * 128 + v] = f32_to_bf16(o_val);
            }
        }
        if (t + 1 < M) {
            s_row = q3_round_bf16_f8(s_row);
        }
    }

    if (commit_state) {
        intel_sub_group_block_write_us8(s_ptr, intel_convert_bfloat168_as_ushort8(s_row));
    }
}

// 5. GDN Per-Head Gated RMSNorm (plain norm_w, NOT 1+w, norm_before_gate=True):
//    y[v] = rmsnorm(o, eps) * norm_w[v] * silu(z[v])
//    1 subgroup per head, 8 elements/lane via 256B block reads/writes: 0 SLM, 0 barriers, bit-exact 8-partial reduction.
//    Grid: (Hv, M, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_gdn_norm_gate_bf16(
    global const ushort* restrict o_in,      // [M, Hv * 128]
    global const ushort* restrict qkvz_in,   // [M, C_qkv + Hv * 128 (+ 2*Hv)]
    global const ushort* restrict norm_w,    // [128] BF16 (plain w!)
    global ushort*       restrict y_out,     // [M, Hv * 128]
    const int C_qkv,
    const int z_stride,
    const int Hv,
    const float eps
) {
    const int hv   = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();

    const long o_off = (long)m * (Hv * 128) + (long)hv * 128;
    const long z_off = (long)m * z_stride + C_qkv + (long)hv * 128;

    const ushort8 ob = intel_sub_group_block_read_us8(o_in + o_off);
    const ushort8 zb = intel_sub_group_block_read_us8(qkvz_in + z_off);
    const ushort8 wb = intel_sub_group_block_read_us8(norm_w);

    float ov[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) ov[j] = bf16_to_f32(ob[j]);

    float part = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float tj = sub_group_reduce_add(ov[j] * ov[j]);
        if (lane == j) part = tj;
    }
    const float inv_rms = rsqrt(sub_group_reduce_add(part) / 128.0f + eps);

    ushort yv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float zv     = bf16_to_f32(zb[j]);
        const float normed = ov[j] * inv_rms * bf16_to_f32(wb[j]);
        const float gate   = zv / (1.0f + exp(-zv));
        yv[j] = f32_to_bf16(normed * gate);
    }
    intel_sub_group_block_write_us8(y_out + o_off, vload8(0, yv));
}

// 6. FullAttn QKV+Gate split + (1+w) QK-RMSNorm + Partial NeoX RoPE (rotary_dim=64, D=256) + KV Store
//    qkv_gate_in layout: [M, Hq*512 + Hkv*256 + Hkv*256]
//      For q head h: q_raw = [h*512 .. h*512+255], gate = [h*512+256 .. h*512+511]
//    Prefill launches pack eight independent head subgroups into one 128-thread work-group.  The
//    Q/K norm weights and inverse frequencies move through SLM once per work-group instead of once
//    per head, while every data row still moves as 256-byte sub-group block messages.  Legacy
//    Grid: (Hq + Hkv, M, 1), Local: (16, 1, 1) remains valid; fast Grid:
//    (ceil((Hq + Hkv)/8), M, 1), Local: (128, 1, 1). [x[j] of lane l = dim j*16 + l]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_qkv_gate_norm_rope_store_bf16(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,   // [M]
    global const float*  restrict inv_freq,    // [32] (rotary_dim/2 = 32)
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    global ushort*       restrict k_cache,     // [max_seq, Hkv, 256]
    global ushort*       restrict v_cache,     // [max_seq, Hkv, 256]
    const int Hq,
    const int Hkv,
    const float eps
) {
    const int lane = (int)get_sub_group_local_id();
    const int lsize = (int)get_local_size(0);
    const bool packed = (lsize == 128);
    const int sg = packed ? (int)get_sub_group_id() : 0;
    const int h = packed ? ((int)get_group_id(0) * 8 + sg) : (int)get_group_id(0);
    const int m = (int)get_group_id(1);

    local uint qnw_pack[128], knw_pack[128], ifq_pack[32];
    local int pos_pack;
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    const bool valid = (h < Hq + Hkv);
    const int hs   = valid ? h : 0;
    const int is_q = (hs < Hq);
    const int hk   = hs - Hq;
    global const ushort* src  = is_q ? (row + (long)hs * 512) : (row + (long)Hq * 512 + (long)hk * 256);
    global const ushort* copy = is_q ? (src + 256) : (row + (long)Hq * 512 + (long)(Hkv + hk) * 256);  // gate or V
    global const ushort* nw   = is_q ? q_norm_w : k_norm_w;
    local const ushort* nwl   = is_q ? (local const ushort*)qnw_pack : (local const ushort*)knw_pack;

    if (packed) {
        const int lid = (int)get_local_id(0);
        qnw_pack[lid] = ((global const uint*)q_norm_w)[lid];
        knw_pack[lid] = ((global const uint*)k_norm_w)[lid];
        if (lid < 32) ifq_pack[lid] = ((global const uint*)inv_freq)[lid];
        if (lid == 0) pos_pack = positions[m];
    }

    // Issue the independent head/gate-or-V row reads before the SLM barrier so their latency
    // overlaps the weight/position preload.  Invalid tail subgroups skip their row reads but
    // still reach the work-group barrier before returning.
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
                             : intel_sub_group_block_read2((global const uint*)inv_freq);   // dims lane, 16 + lane

    float x[16], w[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = bf16_to_f32(s0[j]); x[8 + j] = bf16_to_f32(s1[j]);
        w[j] = bf16_to_f32(w0[j]); w[8 + j] = bf16_to_f32(w1[j]);
    }

    // (1+w) GemmaRMSNorm over all 256 dims. The FP32 reduction tree is fixed: eight 32-dim partials, each a
    // 16-lane reduction of fma(a, a, b*b) over the pairs (i, i+32) for dims 0..63 and (i, i+1) above, then one
    // reduction over the eight partials.
    float sq[8];
    sq[0] = sub_group_reduce_add(fma(x[0], x[0], x[2] * x[2]));
    sq[1] = sub_group_reduce_add(fma(x[1], x[1], x[3] * x[3]));
    #pragma unroll
    for (int g = 2; g < 8; ++g) {
        // dims 64 + 32*(g-2) + {2*lane, 2*lane+1}: lanes 0..7 take them from register 2g, lanes 8..15 from 2g+1.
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

    // NeoX RoPE on the pairs (i, i+32), i < 32: registers 0/2 hold i = lane, registers 1/3 hold i = 16 + lane.
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float angle = (float)pos * as_float(ifq[j]);
        const float cs = cos(angle);
        const float sn = sin(angle);
        const float a0 = x[j], a1 = x[j + 2];
        x[j]     = fma(a0, cs, -a1 * sn);
        x[j + 2] = fma(a1, cs,  a0 * sn);
    }

    ushort y[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) y[j] = f32_to_bf16(x[j]);

    global ushort* dst;
    global ushort* copy_dst;
    if (is_q) {
        const long off = ((long)m * Hq + h) * 256;
        dst = q_out + off;
        copy_dst = gate_out + off;
    } else {
        const long off = ((long)pos * Hkv + hk) * 256;
        dst = k_cache + off;
        copy_dst = v_cache + off;
    }
    intel_sub_group_block_write_us8(dst,       vload8(0, y));
    intel_sub_group_block_write_us8(dst + 128, vload8(1, y));
    intel_sub_group_block_write_us8(copy_dst,       c0);
    intel_sub_group_block_write_us8(copy_dst + 128, c1);
}

// 7. FullAttn output sigmoid gate multiply: attn_out[i] *= sigmoid(gate[i])
//    Vectorized uint4 (8 BF16 elements/thread, 16B coalesced) when N % 8 == 0; exact scalar tail otherwise.
//    Grid: (ceil(N / 2048), M, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_attn_gate_mul_bf16(
    global ushort*       restrict attn_out, // [M, Hq*256]
    global const ushort* restrict gate,     // [M, Hq*256]
    const int N
) {
    const int tid  = (int)get_global_id(0);
    const int m    = (int)get_group_id(1);
    const int base = tid << 3;
    if (base >= N) return;
    global ushort*       ar = attn_out + (long)m * N;
    global const ushort* gr = gate     + (long)m * N;
    if ((N & 7) == 0) {
        const uint4 av = ((global const uint4*)ar)[tid];
        const uint4 gv = ((global const uint4*)gr)[tid];
        ushort ov[8];
        #define Q3_AGM_PAIR(AW, GW, D0, D1) { \
            const float _a0 = as_float(((AW) & 0xFFFFu) << 16); \
            const float _g0 = as_float(((GW) & 0xFFFFu) << 16); \
            D0 = f32_to_bf16(_a0 * (1.0f / (1.0f + exp(-_g0)))); \
            const float _a1 = as_float((AW) & 0xFFFF0000u); \
            const float _g1 = as_float((GW) & 0xFFFF0000u); \
            D1 = f32_to_bf16(_a1 * (1.0f / (1.0f + exp(-_g1)))); \
        }
        Q3_AGM_PAIR(av.x, gv.x, ov[0], ov[1]);
        Q3_AGM_PAIR(av.y, gv.y, ov[2], ov[3]);
        Q3_AGM_PAIR(av.z, gv.z, ov[4], ov[5]);
        Q3_AGM_PAIR(av.w, gv.w, ov[6], ov[7]);
        #undef Q3_AGM_PAIR
        ((global uint4*)ar)[tid] = (uint4)(
            (uint)ov[0] | ((uint)ov[1] << 16),
            (uint)ov[2] | ((uint)ov[3] << 16),
            (uint)ov[4] | ((uint)ov[5] << 16),
            (uint)ov[6] | ((uint)ov[7] << 16));
    } else {
        for (int k = 0; k < 8; ++k) {
            const int i = base + k;
            if (i < N) {
                const float a = bf16_to_f32(ar[i]);
                const float g = bf16_to_f32(gr[i]);
                ar[i] = f32_to_bf16(a * (1.0f / (1.0f + exp(-g))));
            }
        }
    }
}

// =========================================================================
// 8. Fused Prefill Activation + Hadamard-128 + Per-Token INT8 ActQ Kernels
//    Eliminate intermediate BF16 DRAM writes/reads and all 256 fused_fwht128_actq
//    launches during M > 8 prefill (had_block == 128).
// =========================================================================

// 8a. Fused (1+w) RMSNorm + Sign*FWHT128 + Per-Token INT8 ActQ (layer 0 prefill).
//     Grid: (M, 1, 1), Local: (256, 1, 1). Requires H % 128 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_rmsnorm_1pw_fwht128_actq(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global const char*   restrict signs,
    global char*         restrict x_i8,
    global float*        restrict sx_out,
    const int H,
    const float eps
) {
    local float sg_buf[16];
    // The max reduction gets its own array: all sub-groups read the sum-of-squares partials in sg_buf[], and
    // a sub-group that is already one pass ahead must not overwrite them with its next partial.
    local float sg_max[16];
    const int m       = (int)get_group_id(0);
    const int lid     = (int)get_local_id(0);
    const int sg      = lid >> 4;
    const int lane    = lid & 15;
    const int nblocks = H >> 7;

    global const ushort* xr = x + (long)m * H;
    ushort8 xc[5];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 16 * c;
        if (blk < nblocks) {
            xc[c] = intel_sub_group_block_read_us8(xr + (blk << 7));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float fv = bf16_to_f32(xc[c][j]);
                sum_sq = fma(fv, fv, sum_sq);
            }
        }
    }
    for (int blk = sg + 80; blk < nblocks; blk += 16) {
        const ushort8 xb = intel_sub_group_block_read_us8(xr + (blk << 7));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float fv = bf16_to_f32(xb[j]);
            sum_sq = fma(fv, fv, sum_sq);
        }
    }

    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_buf[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = rsqrt(sub_group_reduce_add(sg_buf[lane]) / (float)H + eps);

    float vc[5 * 8];
    float local_max = 1e-12f;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 16 * c;
        if (blk < nblocks) {
            const int base = blk << 7;
            const ushort8 wb   = intel_sub_group_block_read_us8(w + base);
            const uchar8  sgnb = intel_sub_group_block_read_uc8((global const uchar*)signs + base);
            private float* v = vc + c * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const ushort nb = f32_to_bf16(bf16_to_f32(xc[c][j]) * inv_rms * (1.0f + bf16_to_f32(wb[j])));
                v[j] = bf16_to_f32(nb) * (float)(char)sgnb[j];
            }
            q3_fwht128_sg16(v, lane);
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_max = fmax(local_max, fabs(v[j]));
        }
    }
    for (int blk = sg + 80; blk < nblocks; blk += 16) {
        const int base = blk << 7;
        const ushort8 xb   = intel_sub_group_block_read_us8(xr + base);
        const ushort8 wb   = intel_sub_group_block_read_us8(w + base);
        const uchar8  sgnb = intel_sub_group_block_read_uc8((global const uchar*)signs + base);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const ushort nb = f32_to_bf16(bf16_to_f32(xb[j]) * inv_rms * (1.0f + bf16_to_f32(wb[j])));
            v[j] = bf16_to_f32(nb) * (float)(char)sgnb[j];
        }
        q3_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) local_max = fmax(local_max, fabs(v[j]));
    }

    local_max = sub_group_reduce_max(local_max);
    if (lane == 0) sg_max[sg] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax      = sub_group_reduce_max(sg_max[lane]);
    const float inv_scale = 127.0f / rmax;
    if (lid == 0) sx_out[m] = rmax / 127.0f;

    global uchar* row_out = (global uchar*)x_i8 + (long)m * H;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 16 * c;
        if (blk < nblocks) {
            uchar o[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(vc[c * 8 + j] * inv_scale), -127.0f, 127.0f);
            intel_sub_group_block_write_uc8(row_out + (blk << 7), vload8(0, o));
        }
    }
    for (int blk = sg + 80; blk < nblocks; blk += 16) {
        const int base = blk << 7;
        const ushort8 xb   = intel_sub_group_block_read_us8(xr + base);
        const ushort8 wb   = intel_sub_group_block_read_us8(w + base);
        const uchar8  sgnb = intel_sub_group_block_read_uc8((global const uchar*)signs + base);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const ushort nb = f32_to_bf16(bf16_to_f32(xb[j]) * inv_rms * (1.0f + bf16_to_f32(wb[j])));
            v[j] = bf16_to_f32(nb) * (float)(char)sgnb[j];
        }
        q3_fwht128_sg16(v, lane);
        uchar o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(v[j] * inv_scale), -127.0f, 127.0f);
        intel_sub_group_block_write_uc8(row_out + base, vload8(0, o));
    }
}

// 8b. Fused Residual Add + (1+w) RMSNorm + Sign*FWHT128 + Per-Token INT8 ActQ.
//     Updates hidden in-place and writes x_i8 + sx_out directly (zero d_norm_ DRAM traffic!).
//     Grid: (M, 1, 1), Local: (256, 1, 1). Requires H % 128 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_add_rmsnorm_1pw_fwht128_actq(
    global ushort*       restrict hidden,
    global const ushort* restrict delta,
    global const ushort* restrict w,
    global const char*   restrict signs,
    global char*         restrict x_i8,
    global float*        restrict sx_out,
    const int H,
    const float eps
) {
    local float sg_buf[16];
    // The max reduction gets its own array: all sub-groups read the sum-of-squares partials in sg_buf[], and
    // a sub-group that is already one pass ahead must not overwrite them with its next partial.
    local float sg_max[16];
    const int m       = (int)get_group_id(0);
    const int lid     = (int)get_local_id(0);
    const int sg      = lid >> 4;
    const int lane    = lid & 15;
    const int nblocks = H >> 7;

    global ushort*       hr = hidden + (long)m * H;
    global const ushort* dr = delta  + (long)m * H;

    ushort8 hc[5];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 16 * c;
        if (blk < nblocks) {
            const int base = blk << 7;
            const ushort8 hb_in = intel_sub_group_block_read_us8(hr + base);
            const ushort8 db_in = intel_sub_group_block_read_us8(dr + base);
            ushort h_out[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const ushort s = f32_to_bf16(bf16_to_f32(hb_in[j]) + bf16_to_f32(db_in[j]));
                h_out[j] = s;
                const float fv = bf16_to_f32(s);
                sum_sq = fma(fv, fv, sum_sq);
            }
            hc[c] = vload8(0, h_out);
            intel_sub_group_block_write_us8(hr + base, hc[c]);
        }
    }
    for (int blk = sg + 80; blk < nblocks; blk += 16) {
        const int base = blk << 7;
        const ushort8 hb_in = intel_sub_group_block_read_us8(hr + base);
        const ushort8 db_in = intel_sub_group_block_read_us8(dr + base);
        ushort h_out[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const ushort s = f32_to_bf16(bf16_to_f32(hb_in[j]) + bf16_to_f32(db_in[j]));
            h_out[j] = s;
            const float fv = bf16_to_f32(s);
            sum_sq = fma(fv, fv, sum_sq);
        }
        intel_sub_group_block_write_us8(hr + base, vload8(0, h_out));
    }

    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_buf[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = rsqrt(sub_group_reduce_add(sg_buf[lane]) / (float)H + eps);

    float vc[5 * 8];
    float local_max = 1e-12f;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 16 * c;
        if (blk < nblocks) {
            const int base = blk << 7;
            const ushort8 wb   = intel_sub_group_block_read_us8(w + base);
            const uchar8  sgnb = intel_sub_group_block_read_uc8((global const uchar*)signs + base);
            private float* v = vc + c * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const ushort nb = f32_to_bf16(bf16_to_f32(hc[c][j]) * inv_rms * (1.0f + bf16_to_f32(wb[j])));
                v[j] = bf16_to_f32(nb) * (float)(char)sgnb[j];
            }
            q3_fwht128_sg16(v, lane);
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_max = fmax(local_max, fabs(v[j]));
        }
    }
    for (int blk = sg + 80; blk < nblocks; blk += 16) {
        const int base = blk << 7;
        const ushort8 hb   = intel_sub_group_block_read_us8(hr + base);
        const ushort8 wb   = intel_sub_group_block_read_us8(w + base);
        const uchar8  sgnb = intel_sub_group_block_read_uc8((global const uchar*)signs + base);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const ushort nb = f32_to_bf16(bf16_to_f32(hb[j]) * inv_rms * (1.0f + bf16_to_f32(wb[j])));
            v[j] = bf16_to_f32(nb) * (float)(char)sgnb[j];
        }
        q3_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) local_max = fmax(local_max, fabs(v[j]));
    }

    local_max = sub_group_reduce_max(local_max);
    if (lane == 0) sg_max[sg] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax      = sub_group_reduce_max(sg_max[lane]);
    const float inv_scale = 127.0f / rmax;
    if (lid == 0) sx_out[m] = rmax / 127.0f;

    global uchar* row_out = (global uchar*)x_i8 + (long)m * H;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 16 * c;
        if (blk < nblocks) {
            uchar o[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(vc[c * 8 + j] * inv_scale), -127.0f, 127.0f);
            intel_sub_group_block_write_uc8(row_out + (blk << 7), vload8(0, o));
        }
    }
    for (int blk = sg + 80; blk < nblocks; blk += 16) {
        const int base = blk << 7;
        const ushort8 hb   = intel_sub_group_block_read_us8(hr + base);
        const ushort8 wb   = intel_sub_group_block_read_us8(w + base);
        const uchar8  sgnb = intel_sub_group_block_read_uc8((global const uchar*)signs + base);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const ushort nb = f32_to_bf16(bf16_to_f32(hb[j]) * inv_rms * (1.0f + bf16_to_f32(wb[j])));
            v[j] = bf16_to_f32(nb) * (float)(char)sgnb[j];
        }
        q3_fwht128_sg16(v, lane);
        uchar o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(v[j] * inv_scale), -127.0f, 127.0f);
        intel_sub_group_block_write_uc8(row_out + base, vload8(0, o));
    }
}

// 8c. Fused GDN Per-Head Gated RMSNorm (SiLU gate) + Sign*FWHT128 + Per-Token INT8 ActQ.
//     Bit-exact with qwen3_gdn_norm_gate_bf16 -> fused_fwht128_actq; eliminates d_gdn_y_ DRAM traffic.
//     Grid: (M, 1, 1), Local: (256, 1, 1) [16 SGs, caches up to 4 heads/SG -> single-pass for Hv <= 64].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_gdn_norm_gate_fwht128_actq(
    global const ushort* restrict o_in,    // [M, Hv * 128]
    global const ushort* restrict qkvz_in, // [M, C_qkv + Hv * 128 (+ 2*Hv)]
    global const ushort* restrict norm_w,  // [128] BF16 (plain w!)
    global const char*   restrict signs,   // [Hv * 128] int8
    global char*         restrict x_i8,    // [M, Hv * 128] INT8
    global float*        restrict sx_out,  // [M] FP32
    const int C_qkv,
    const int z_stride,
    const int Hv,
    const float eps
) {
    local float sg_max[16];
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;

    const ushort8 wb = intel_sub_group_block_read_us8(norm_w);
    const long o_row = (long)m * (Hv * 128);
    const long z_row = (long)m * z_stride + C_qkv;

    #define Q3_GDN_FUSED_HEAD(HV_IDX, V_DST) { \
        const long _hoff = (long)(HV_IDX) * 128; \
        const ushort8 _ob   = intel_sub_group_block_read_us8(o_in + o_row + _hoff); \
        const ushort8 _zb   = intel_sub_group_block_read_us8(qkvz_in + z_row + _hoff); \
        const uchar8  _sgnb = intel_sub_group_block_read_uc8((global const uchar*)signs + _hoff); \
        float _ov[8]; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) _ov[_j] = bf16_to_f32(_ob[_j]); \
        float _part = 0.0f; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) { \
            const float _tj = sub_group_reduce_add(_ov[_j] * _ov[_j]); \
            if (lane == _j) _part = _tj; \
        } \
        const float _inv_r = rsqrt(sub_group_reduce_add(_part) / 128.0f + eps); \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) { \
            const float _zv   = bf16_to_f32(_zb[_j]); \
            const float _norm = _ov[_j] * _inv_r * bf16_to_f32(wb[_j]); \
            const float _gate = _zv / (1.0f + exp(-_zv)); \
            const ushort _yb  = f32_to_bf16(_norm * _gate); \
            (V_DST)[_j] = bf16_to_f32(_yb) * (float)(char)_sgnb[_j]; \
        } \
        q3_fwht128_sg16((V_DST), lane); \
    }

    float vc[4 * 8];
    float local_max = 1e-12f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int hv = sg + 16 * c;
        if (hv < Hv) {
            private float* v = vc + c * 8;
            Q3_GDN_FUSED_HEAD(hv, v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_max = fmax(local_max, fabs(v[j]));
        }
    }
    for (int hv = sg + 64; hv < Hv; hv += 16) {
        float v[8];
        Q3_GDN_FUSED_HEAD(hv, v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) local_max = fmax(local_max, fabs(v[j]));
    }

    local_max = sub_group_reduce_max(local_max);
    if (lane == 0) sg_max[sg] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax      = sub_group_reduce_max(sg_max[lane]);
    const float inv_scale = 127.0f / rmax;
    if (lid == 0) sx_out[m] = rmax / 127.0f;

    global uchar* row_out = (global uchar*)x_i8 + o_row;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int hv = sg + 16 * c;
        if (hv < Hv) {
            uchar o[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(vc[c * 8 + j] * inv_scale), -127.0f, 127.0f);
            intel_sub_group_block_write_uc8(row_out + (long)hv * 128, vload8(0, o));
        }
    }
    for (int hv = sg + 64; hv < Hv; hv += 16) {
        float v[8];
        Q3_GDN_FUSED_HEAD(hv, v);
        uchar o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(v[j] * inv_scale), -127.0f, 127.0f);
        intel_sub_group_block_write_uc8(row_out + (long)hv * 128, vload8(0, o));
    }
    #undef Q3_GDN_FUSED_HEAD
}

// 8d. Fused SwiGLU (SiLU(gate)*up) + Sign*FWHT128 + Per-Token INT8 ActQ.
//     Bit-exact with silu_mul_bf16 -> fused_fwht128_actq; eliminates d_mlp_act_ DRAM traffic (142.6 MB/layer!).
//     Grid: (M, 1, 1), Local: (512, 1, 1) [32 SGs x 5 cached blocks = single-pass up to I = 20,480].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_silu_mul_fwht128_actq(
    global const ushort* restrict in_gu,  // [M, 2*I] BF16 (gate | up)
    global const char*   restrict signs,  // [I] int8
    global char*         restrict x_i8,   // [M, I] INT8
    global float*        restrict sx_out, // [M] FP32
    const int I
) {
    local float sg_max[32];
    const int m       = (int)get_group_id(0);
    const int lid     = (int)get_local_id(0);
    const int sg      = lid >> 4; // 0..31
    const int lane    = lid & 15;
    const int nblocks = I >> 7;

    global const ushort* g_row = in_gu + (long)m * (2 * I);
    global const ushort* u_row = g_row + I;

    #define Q3_SILU_FUSED_BLK(BLK_IDX, V_DST) { \
        const int _base = (BLK_IDX) << 7; \
        const ushort8 _gv   = intel_sub_group_block_read_us8(g_row + _base); \
        const ushort8 _uv   = intel_sub_group_block_read_us8(u_row + _base); \
        const uchar8  _sgnb = intel_sub_group_block_read_uc8((global const uchar*)signs + _base); \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) { \
            const float _g   = bf16_to_f32(_gv[_j]); \
            const float _u   = bf16_to_f32(_uv[_j]); \
            const ushort _ab = f32_to_bf16((_g / (1.0f + exp(-_g))) * _u); \
            (V_DST)[_j] = bf16_to_f32(_ab) * (float)(char)_sgnb[_j]; \
        } \
        q3_fwht128_sg16((V_DST), lane); \
    }

    float vc[5 * 8];
    float local_max = 1e-12f;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 32 * c;
        if (blk < nblocks) {
            private float* v = vc + c * 8;
            Q3_SILU_FUSED_BLK(blk, v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_max = fmax(local_max, fabs(v[j]));
        }
    }
    for (int blk = sg + 160; blk < nblocks; blk += 32) {
        float v[8];
        Q3_SILU_FUSED_BLK(blk, v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) local_max = fmax(local_max, fabs(v[j]));
    }

    local_max = sub_group_reduce_max(local_max);
    if (lane == 0) sg_max[sg] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax      = sub_group_reduce_max(fmax(sg_max[lane], sg_max[lane + 16]));
    const float inv_scale = 127.0f / rmax;
    if (lid == 0) sx_out[m] = rmax / 127.0f;

    global uchar* row_out = (global uchar*)x_i8 + (long)m * I;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 32 * c;
        if (blk < nblocks) {
            uchar o[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(vc[c * 8 + j] * inv_scale), -127.0f, 127.0f);
            intel_sub_group_block_write_uc8(row_out + (blk << 7), vload8(0, o));
        }
    }
    for (int blk = sg + 160; blk < nblocks; blk += 32) {
        float v[8];
        Q3_SILU_FUSED_BLK(blk, v);
        uchar o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(v[j] * inv_scale), -127.0f, 127.0f);
        intel_sub_group_block_write_uc8(row_out + (blk << 7), vload8(0, o));
    }
    #undef Q3_SILU_FUSED_BLK
}

// 8e. Fused FullAttn Output Sigmoid Gate Multiply + Sign*FWHT128 + Per-Token INT8 ActQ.
//     Bit-exact with qwen3_attn_gate_mul_bf16 -> fused_fwht128_actq; eliminates d_attn_out_ write/read.
//     Grid: (M, 1, 1), Local: (256, 1, 1) [16 SGs x 5 cached blocks = single-pass up to N = 10,240].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_attn_gate_mul_fwht128_actq(
    global const ushort* restrict attn_out, // [M, N] BF16
    global const ushort* restrict gate,     // [M, N] BF16
    global const char*   restrict signs,    // [N] int8
    global char*         restrict x_i8,     // [M, N] INT8
    global float*        restrict sx_out,   // [M] FP32
    const int N
) {
    local float sg_max[16];
    const int m       = (int)get_group_id(0);
    const int lid     = (int)get_local_id(0);
    const int sg      = lid >> 4;
    const int lane    = lid & 15;
    const int nblocks = N >> 7;

    global const ushort* ar = attn_out + (long)m * N;
    global const ushort* gr = gate     + (long)m * N;

    #define Q3_AGM_FUSED_BLK(BLK_IDX, V_DST) { \
        const int _base = (BLK_IDX) << 7; \
        const ushort8 _av   = intel_sub_group_block_read_us8(ar + _base); \
        const ushort8 _gv   = intel_sub_group_block_read_us8(gr + _base); \
        const uchar8  _sgnb = intel_sub_group_block_read_uc8((global const uchar*)signs + _base); \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) { \
            const float _a   = bf16_to_f32(_av[_j]); \
            const float _g   = bf16_to_f32(_gv[_j]); \
            const ushort _yb = f32_to_bf16(_a * (1.0f / (1.0f + exp(-_g)))); \
            (V_DST)[_j] = bf16_to_f32(_yb) * (float)(char)_sgnb[_j]; \
        } \
        q3_fwht128_sg16((V_DST), lane); \
    }

    float vc[5 * 8];
    float local_max = 1e-12f;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 16 * c;
        if (blk < nblocks) {
            private float* v = vc + c * 8;
            Q3_AGM_FUSED_BLK(blk, v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_max = fmax(local_max, fabs(v[j]));
        }
    }
    for (int blk = sg + 80; blk < nblocks; blk += 16) {
        float v[8];
        Q3_AGM_FUSED_BLK(blk, v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) local_max = fmax(local_max, fabs(v[j]));
    }

    local_max = sub_group_reduce_max(local_max);
    if (lane == 0) sg_max[sg] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax      = sub_group_reduce_max(sg_max[lane]);
    const float inv_scale = 127.0f / rmax;
    if (lid == 0) sx_out[m] = rmax / 127.0f;

    global uchar* row_out = (global uchar*)x_i8 + (long)m * N;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int blk = sg + 16 * c;
        if (blk < nblocks) {
            uchar o[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(vc[c * 8 + j] * inv_scale), -127.0f, 127.0f);
            intel_sub_group_block_write_uc8(row_out + (blk << 7), vload8(0, o));
        }
    }
    for (int blk = sg + 80; blk < nblocks; blk += 16) {
        float v[8];
        Q3_AGM_FUSED_BLK(blk, v);
        uchar o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(v[j] * inv_scale), -127.0f, 127.0f);
        intel_sub_group_block_write_uc8(row_out + (blk << 7), vload8(0, o));
    }
    #undef Q3_AGM_FUSED_BLK
}

// =========================================================================
// 16. Dense causal GQA XMX FlashAttention prefill, D = 256, M_tile = 64 x 2 heads.
//     16 subgroups (256 threads) = 8 row-groups of 8 Q tokens x 2 GQA heads, FULL D = 256/SG.
//     60.5 KiB SLM (k_slm 16K + v_slm 16K + q_slm 28K for q9..q15 + sc_slm 0.5K) + 16 SGs ->
//     EXACT 2 WGs/Xe-Core = 32/32 active SGs (100% occupancy at 256-GRF with 2-WG barrier
//     hiding), ZERO x_slm cross-SG reduction, 1x softmax per Q row, and 2x K/V reuse vs M32xG2.
//     Grid: (ceil(M / 64), Hkv, ceil(gqa / 2)), Local: (256, 1, 1). 0 spills on bmg_g21 & bmg_g31.
// =========================================================================
#define Q3FA_KT   2048
#define Q3FA_VT   2048
#define Q3FA_QT   (16 * 7 * 64)

inline void q3fa_dense_d256_m64_g2(
    const int is_i8,
    global const ushort* restrict q_in,       // [M, Hq, 256] BF16
    global const uchar*  restrict k_cache,    // [max_seq, Hkv, 256] INT8 or BF16
    global const uchar*  restrict v_cache,    // [max_seq, Hkv, 256] INT8 or BF16
    global const float*  restrict k_scale,    // [max_seq, Hkv] FP32 (INT8 only)
    global const float*  restrict v_scale,    // [max_seq, Hkv] FP32 (INT8 only)
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256] BF16
    const int M,
    const int Hq,
    const int Hkv,
    const float scale,
    local uint*  restrict k_slm,
    local uint*  restrict v_slm,
    local uint*  restrict q_slm,
    local float* restrict sc_slm
) {
    const int wg_q      = (int)get_group_id(0);
    const int hk        = (int)get_group_id(1);
    const int head_base = (int)get_group_id(2) * 2;
    const int sg        = (int)get_sub_group_id();        // 0..15
    const int lane      = (int)get_sub_group_local_id();  // 0..15
    const int rg        = sg >> 1;                        // 0..7 (eight 8-row Q blocks = 64 Q tokens)
    const int gqa_h     = sg & 1;                         // 0..1 (two GQA heads)
    const int gqa_n     = Hq / Hkv;
    const int m0        = wg_q * 64 + rg * 8;
    const int q_cnt     = clamp(M - m0, 0, 8);
    const int hvalid    = (q_cnt > 0) && ((head_base + gqa_h) < gqa_n);
    const int hq        = hk * gqa_n + head_base + gqa_h;
    const int kv_row    = is_i8 ? 256 : 512;
    const int kv_tok    = Hkv * kv_row;
    const int vp        = sg & 7;
    const int vh        = sg >> 3;
    const float LOG2E   = 1.4426950408889634f;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    const int wg_last = positions[min(M, wg_q * 64 + 64) - 1];
    const int k_end   = wg_last + 1;
    const int n_tiles = (k_end + 15) >> 4;

    // Load upper half q8..q15 first: for INT8 KV park q9..q15 (28 KiB + 0.5 KiB sc_slm = 60.5 KiB);
    // for BF16 KV (no sc_slm) park q8..q15 (32 KiB -> exact 64 KiB, still 2 WGs/Xe-Core, 0 spills).
    const int n_q_slm = is_i8 ? 7 : 8;
    local uint* qs_sg = q_slm + sg * (n_q_slm * 64);
    short8 q8 = (short8)(0);
    if (hvalid) {
        short8 q9  = (short8)(0), q10 = (short8)(0), q11 = (short8)(0);
        short8 q12 = (short8)(0), q13 = (short8)(0), q14 = (short8)(0), q15 = (short8)(0);
        #define Q3FA_LOAD_QH_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _qh = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + 128); \
            q8.s##R  = (short)f32_to_bf16(bf16_to_f32(_qh.s0) * scale); \
            q9.s##R  = (short)f32_to_bf16(bf16_to_f32(_qh.s1) * scale); \
            q10.s##R = (short)f32_to_bf16(bf16_to_f32(_qh.s2) * scale); \
            q11.s##R = (short)f32_to_bf16(bf16_to_f32(_qh.s3) * scale); \
            q12.s##R = (short)f32_to_bf16(bf16_to_f32(_qh.s4) * scale); \
            q13.s##R = (short)f32_to_bf16(bf16_to_f32(_qh.s5) * scale); \
            q14.s##R = (short)f32_to_bf16(bf16_to_f32(_qh.s6) * scale); \
            q15.s##R = (short)f32_to_bf16(bf16_to_f32(_qh.s7) * scale); \
        }
        Q3FA_LOAD_QH_ROW(0) Q3FA_LOAD_QH_ROW(1) Q3FA_LOAD_QH_ROW(2) Q3FA_LOAD_QH_ROW(3)
        Q3FA_LOAD_QH_ROW(4) Q3FA_LOAD_QH_ROW(5) Q3FA_LOAD_QH_ROW(6) Q3FA_LOAD_QH_ROW(7)
        #undef Q3FA_LOAD_QH_ROW
        if (is_i8) {
            intel_sub_group_block_write4(qs_sg + 0 * 64, as_uint4(q9));
            intel_sub_group_block_write4(qs_sg + 1 * 64, as_uint4(q10));
            intel_sub_group_block_write4(qs_sg + 2 * 64, as_uint4(q11));
            intel_sub_group_block_write4(qs_sg + 3 * 64, as_uint4(q12));
            intel_sub_group_block_write4(qs_sg + 4 * 64, as_uint4(q13));
            intel_sub_group_block_write4(qs_sg + 5 * 64, as_uint4(q14));
            intel_sub_group_block_write4(qs_sg + 6 * 64, as_uint4(q15));
        } else {
            intel_sub_group_block_write4(qs_sg + 0 * 64, as_uint4(q8));
            intel_sub_group_block_write4(qs_sg + 1 * 64, as_uint4(q9));
            intel_sub_group_block_write4(qs_sg + 2 * 64, as_uint4(q10));
            intel_sub_group_block_write4(qs_sg + 3 * 64, as_uint4(q11));
            intel_sub_group_block_write4(qs_sg + 4 * 64, as_uint4(q12));
            intel_sub_group_block_write4(qs_sg + 5 * 64, as_uint4(q13));
            intel_sub_group_block_write4(qs_sg + 6 * 64, as_uint4(q14));
            intel_sub_group_block_write4(qs_sg + 7 * 64, as_uint4(q15));
        }
    }

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define Q3FA_LOAD_QL_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _ql = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 256); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_ql.s0) * scale); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_ql.s1) * scale); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_ql.s2) * scale); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_ql.s3) * scale); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_ql.s4) * scale); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_ql.s5) * scale); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_ql.s6) * scale); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_ql.s7) * scale); \
        }
        Q3FA_LOAD_QL_ROW(0) Q3FA_LOAD_QL_ROW(1) Q3FA_LOAD_QL_ROW(2) Q3FA_LOAD_QL_ROW(3)
        Q3FA_LOAD_QL_ROW(4) Q3FA_LOAD_QL_ROW(5) Q3FA_LOAD_QL_ROW(6) Q3FA_LOAD_QL_ROW(7)
        #undef Q3FA_LOAD_QL_ROW
    }

    uint8   kr  = (uint8)(0u);   uint4  kr8 = (uint4)(0u);
    ushort8 va  = (ushort8)(0),  vb  = (ushort8)(0);
    uint2   va8 = (uint2)(0u),   vb8 = (uint2)(0u);
    global const uchar* kc = k_cache + hk * kv_row + sg * (kv_row >> 4);
    global const uchar* vc = v_cache + hk * kv_row + vh * (kv_row >> 1);

    #define Q3FA_LOAD_K(TL) { \
        if (is_i8) { \
            const int _tk = max((TL), 0); \
            kr8 = vload4(0, (global const uint*)(kc + (ulong)(uint)_tk * (ulong)(uint)kv_tok)); \
        } else if ((TL) >= 0) { \
            kr = vload8(0, (global const uint*)(kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok)); \
        } \
    }
    #define Q3FA_LOAD_V(TL) { \
        const int _ta = sub_group_broadcast((TL), 2 * vp); \
        const int _tb = sub_group_broadcast((TL), 2 * vp + 1); \
        if (is_i8) { \
            const int _va = max(_ta, 0); \
            const int _vb = max(_tb, 0); \
            va8 = as_uint2(intel_sub_group_block_read_uc8(vc + (ulong)(uint)_va * (ulong)(uint)kv_tok)); \
            vb8 = as_uint2(intel_sub_group_block_read_uc8(vc + (ulong)(uint)_vb * (ulong)(uint)kv_tok)); \
        } else { \
            va = (_ta >= 0) ? intel_sub_group_block_read_us8((global const ushort*)(vc + (ulong)(uint)_ta * (ulong)(uint)kv_tok)) : (ushort8)(0); \
            vb = (_tb >= 0) ? intel_sub_group_block_read_us8((global const ushort*)(vc + (ulong)(uint)_tb * (ulong)(uint)kv_tok)) : (ushort8)(0); \
        } \
    }
    #define Q3FA_STORE_K(B) { \
        local uint* _ks = k_slm + (B) * Q3FA_KT + sg * 128; \
        if (is_i8) { \
            const ushort8 _lo = intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(kr8.lo))); \
            const ushort8 _hi = intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(kr8.hi))); \
            intel_sub_group_block_write4(_ks,      as_uint4(_lo)); \
            intel_sub_group_block_write4(_ks + 64, as_uint4(_hi)); \
        } else { \
            intel_sub_group_block_write8(_ks, kr); \
        } \
    }
    #define Q3FA_STORE_V(B) { \
        local uint* _vs = v_slm + (B) * Q3FA_VT + vh * 1024 + vp * 16; \
        ushort8 _a = va, _b = vb; \
        if (is_i8) { \
            const ushort4 _a0 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(va8.s0))); \
            const ushort4 _a1 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(va8.s1))); \
            const ushort4 _b0 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(vb8.s0))); \
            const ushort4 _b1 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(vb8.s1))); \
            _a = (ushort8)(_a0, _a1); \
            _b = (ushort8)(_b0, _b1); \
        } \
        intel_sub_group_block_write(_vs +   0, as_uint((ushort2)(_a.s0, _b.s0))); \
        intel_sub_group_block_write(_vs + 128, as_uint((ushort2)(_a.s1, _b.s1))); \
        intel_sub_group_block_write(_vs + 256, as_uint((ushort2)(_a.s2, _b.s2))); \
        intel_sub_group_block_write(_vs + 384, as_uint((ushort2)(_a.s3, _b.s3))); \
        intel_sub_group_block_write(_vs + 512, as_uint((ushort2)(_a.s4, _b.s4))); \
        intel_sub_group_block_write(_vs + 640, as_uint((ushort2)(_a.s5, _b.s5))); \
        intel_sub_group_block_write(_vs + 768, as_uint((ushort2)(_a.s6, _b.s6))); \
        intel_sub_group_block_write(_vs + 896, as_uint((ushort2)(_a.s7, _b.s7))); \
    }
    #define Q3FA_TILE(J, TOK, AM) { \
        const int _tk = ((J) << 4) + lane; \
        TOK = (_tk < k_end) ? _tk : -1; \
        if (TOK < 0) { \
            AM = 0u; \
        } else if (TOK <= pos_min) { \
            AM = 0xFFu; \
        } else { \
            AM = ((uint)(TOK <= pr.s0) << 0) | ((uint)(TOK <= pr.s1) << 1) | \
                 ((uint)(TOK <= pr.s2) << 2) | ((uint)(TOK <= pr.s3) << 3) | \
                 ((uint)(TOK <= pr.s4) << 4) | ((uint)(TOK <= pr.s5) << 5) | \
                 ((uint)(TOK <= pr.s6) << 6) | ((uint)(TOK <= pr.s7) << 7); \
        } \
    }
    #define Q3FA_SCALE(S, TL) (((TL) >= 0) ? (S)[(ulong)(uint)(TL) * (ulong)(uint)Hkv + hk] : 0.0f)

    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    Q3FA_TILE(0, t0, am0);
    Q3FA_TILE(1, t1, am1);
    Q3FA_TILE(2, t2, am2);
    Q3FA_TILE(3, t3, am3);
    Q3FA_LOAD_K(t0); Q3FA_STORE_K(0);
    Q3FA_LOAD_K(t1); Q3FA_STORE_K(1);
    Q3FA_LOAD_V(t0); Q3FA_STORE_V(0);
    Q3FA_LOAD_K(t2);
    Q3FA_LOAD_V(t1);
    float ks_pend = 0.0f, vs_pend = 0.0f;
    if (is_i8) {
        if (sg == 0) {
            sc_slm[0 * 32 + lane] = Q3FA_SCALE(k_scale, t0);
            sc_slm[1 * 32 + lane] = Q3FA_SCALE(k_scale, t1);
            ks_pend = Q3FA_SCALE(k_scale, t2);
        } else if (sg == 1) {
            sc_slm[0 * 32 + 16 + lane] = Q3FA_SCALE(v_scale, t0);
            sc_slm[1 * 32 + 16 + lane] = Q3FA_SCALE(v_scale, t1);
            vs_pend = Q3FA_SCALE(v_scale, t2);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0  = (float8)(0.0f), o1  = (float8)(0.0f), o2  = (float8)(0.0f), o3  = (float8)(0.0f);
    float8 o4  = (float8)(0.0f), o5  = (float8)(0.0f), o6  = (float8)(0.0f), o7  = (float8)(0.0f);
    float8 o8  = (float8)(0.0f), o9  = (float8)(0.0f), o10 = (float8)(0.0f), o11 = (float8)(0.0f);
    float8 o12 = (float8)(0.0f), o13 = (float8)(0.0f), o14 = (float8)(0.0f), o15 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = k_slm + cur * Q3FA_KT;
            #define Q3FA_QK_REG(ACC, N) (ACC) = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), (ACC));
            Q3FA_QK_REG(sc, 0) Q3FA_QK_REG(sc, 1) Q3FA_QK_REG(sc, 2) Q3FA_QK_REG(sc, 3)
            Q3FA_QK_REG(sc, 4) Q3FA_QK_REG(sc, 5) Q3FA_QK_REG(sc, 6) Q3FA_QK_REG(sc, 7)
            if (is_i8) {
                // Single accumulator, fully unrolled (pre-1b23d84f form): a second
                // live sc_hi here spills 256 B on both SKUs at 256 GRF.
                Q3FA_QK_REG(sc, 8)
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(intel_sub_group_block_read4(qs_sg + 0 * 64)), as_int8(intel_sub_group_block_read8(kb + 128 * 9)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(intel_sub_group_block_read4(qs_sg + 1 * 64)), as_int8(intel_sub_group_block_read8(kb + 128 * 10)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(intel_sub_group_block_read4(qs_sg + 2 * 64)), as_int8(intel_sub_group_block_read8(kb + 128 * 11)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(intel_sub_group_block_read4(qs_sg + 3 * 64)), as_int8(intel_sub_group_block_read8(kb + 128 * 12)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(intel_sub_group_block_read4(qs_sg + 4 * 64)), as_int8(intel_sub_group_block_read8(kb + 128 * 13)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(intel_sub_group_block_read4(qs_sg + 5 * 64)), as_int8(intel_sub_group_block_read8(kb + 128 * 14)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(intel_sub_group_block_read4(qs_sg + 6 * 64)), as_int8(intel_sub_group_block_read8(kb + 128 * 15)), sc);
            } else {
                float8 sc_hi = (float8)(0.0f);
                __attribute__((opencl_unroll_hint(1)))
                for (int _qs = 0; _qs < 8; ++_qs) {
                    sc_hi = intel_sub_group_bf16_bf16_matrix_mad_k16(
                        as_short8(intel_sub_group_block_read4(qs_sg + _qs * 64)),
                        as_int8(intel_sub_group_block_read8(kb + 128 * (8 + _qs))),
                        sc_hi);
                }
                sc += sc_hi;
            }
            #undef Q3FA_QK_REG
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        Q3FA_STORE_K(cur);
        Q3FA_STORE_V(cur ^ 1);
        Q3FA_LOAD_K(t3);
        Q3FA_LOAD_V(t2);
        if (is_i8) {
            const int _ws = ((i + 2) & 3) * 32;
            if (sg == 0) {
                sc_slm[_ws + lane] = ks_pend;
                ks_pend = Q3FA_SCALE(k_scale, t3);
            } else if (sg == 1) {
                sc_slm[_ws + 16 + lane] = vs_pend;
                vs_pend = Q3FA_SCALE(v_scale, t3);
            }
        }
        if (hvalid) {
            const int _rs = (i & 3) * 32;
            const float ks0 = is_i8 ? as_float(intel_sub_group_block_read((local const uint*)(sc_slm + _rs))) : 1.0f;
            const float vs0 = is_i8 ? as_float(intel_sub_group_block_read((local const uint*)(sc_slm + _rs + 16))) : 1.0f;
            if (is_i8) sc *= ks0;
            if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define Q3FA_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                Q3FA_MASK_ROW(0) Q3FA_MASK_ROW(1) Q3FA_MASK_ROW(2) Q3FA_MASK_ROW(3)
                Q3FA_MASK_ROW(4) Q3FA_MASK_ROW(5) Q3FA_MASK_ROW(6) Q3FA_MASK_ROW(7)
                #undef Q3FA_MASK_ROW
            }
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                #define Q3FA_RESCALE_ROW(R) { \
                    const float _nm = fmax(m_max.s##R, sub_group_reduce_max(sc.s##R)); \
                    if (_nm > m_max.s##R) { \
                        const float _al = native_exp2((m_max.s##R - _nm) * LOG2E); \
                        m_max.s##R = _nm; \
                        o0.s##R  *= _al; o1.s##R  *= _al; o2.s##R  *= _al; o3.s##R  *= _al; \
                        o4.s##R  *= _al; o5.s##R  *= _al; o6.s##R  *= _al; o7.s##R  *= _al; \
                        o8.s##R  *= _al; o9.s##R  *= _al; o10.s##R *= _al; o11.s##R *= _al; \
                        o12.s##R *= _al; o13.s##R *= _al; o14.s##R *= _al; o15.s##R *= _al; \
                        lp.s##R  *= _al; \
                    } \
                }
                Q3FA_RESCALE_ROW(0) Q3FA_RESCALE_ROW(1) Q3FA_RESCALE_ROW(2) Q3FA_RESCALE_ROW(3)
                Q3FA_RESCALE_ROW(4) Q3FA_RESCALE_ROW(5) Q3FA_RESCALE_ROW(6) Q3FA_RESCALE_ROW(7)
                #undef Q3FA_RESCALE_ROW
            }
            sc = native_exp2((sc - m_max) * LOG2E);
            lp += sc;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(is_i8 ? sc * vs0 : sc));
            local const uint* vb_ = v_slm + cur * Q3FA_VT;
            #define Q3FA_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * N)), o##N);
            Q3FA_PV(0)  Q3FA_PV(1)  Q3FA_PV(2)  Q3FA_PV(3)
            Q3FA_PV(4)  Q3FA_PV(5)  Q3FA_PV(6)  Q3FA_PV(7)
            Q3FA_PV(8)  Q3FA_PV(9)  Q3FA_PV(10) Q3FA_PV(11)
            Q3FA_PV(12) Q3FA_PV(13) Q3FA_PV(14) Q3FA_PV(15)
            #undef Q3FA_PV
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        Q3FA_TILE(i + 4, t3, am3);
    }
    #undef Q3FA_SCALE
    #undef Q3FA_TILE
    #undef Q3FA_STORE_V
    #undef Q3FA_STORE_K
    #undef Q3FA_LOAD_V
    #undef Q3FA_LOAD_K

    if (hvalid) {
        #define Q3FA_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _l = sub_group_reduce_add(lp.s##R); \
            const float _inv = (_l > 0.0f) ? (1.0f / _l) : 0.0f; \
            global ushort* _op = out_direct + ((long)(m0 + (R)) * Hq + hq) * 256; \
            intel_sub_group_block_write_us8(_op, (ushort8)( \
                f32_to_bf16(o0.s##R * _inv), f32_to_bf16(o1.s##R * _inv), f32_to_bf16(o2.s##R * _inv), f32_to_bf16(o3.s##R * _inv), \
                f32_to_bf16(o4.s##R * _inv), f32_to_bf16(o5.s##R * _inv), f32_to_bf16(o6.s##R * _inv), f32_to_bf16(o7.s##R * _inv))); \
            intel_sub_group_block_write_us8(_op + 128, (ushort8)( \
                f32_to_bf16(o8.s##R * _inv),  f32_to_bf16(o9.s##R * _inv),  f32_to_bf16(o10.s##R * _inv), f32_to_bf16(o11.s##R * _inv), \
                f32_to_bf16(o12.s##R * _inv), f32_to_bf16(o13.s##R * _inv), f32_to_bf16(o14.s##R * _inv), f32_to_bf16(o15.s##R * _inv))); \
        }
        Q3FA_STORE_ROW(0) Q3FA_STORE_ROW(1) Q3FA_STORE_ROW(2) Q3FA_STORE_ROW(3)
        Q3FA_STORE_ROW(4) Q3FA_STORE_ROW(5) Q3FA_STORE_ROW(6) Q3FA_STORE_ROW(7)
        #undef Q3FA_STORE_ROW
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen3_attn_prefill_xmx_d256_i8_m64_g2(
    global const ushort* restrict q_in,
    global const char*   restrict k_cache,
    global const char*   restrict v_cache,
    global const float*  restrict k_scale,
    global const float*  restrict v_scale,
    global const int*    restrict positions,
    global ushort*       restrict out_direct,
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    local uint  k_slm[2 * Q3FA_KT] __attribute__((aligned(64)));
    local uint  v_slm[2 * Q3FA_VT] __attribute__((aligned(64)));
    local uint  q_slm[Q3FA_QT]     __attribute__((aligned(64)));
    local float sc_slm[128]        __attribute__((aligned(64)));
    q3fa_dense_d256_m64_g2(1, q_in, (global const uchar*)k_cache, (global const uchar*)v_cache,
                           k_scale, v_scale, positions, out_direct, M, Hq, Hkv, scale,
                           k_slm, v_slm, q_slm, sc_slm);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen3_attn_prefill_xmx_d256_bf16_m64_g2(
    global const ushort* restrict q_in,
    global const ushort* restrict k_cache,
    global const ushort* restrict v_cache,
    global const int*    restrict positions,
    global ushort*       restrict out_direct,
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    local uint  k_slm[2 * Q3FA_KT] __attribute__((aligned(64)));
    local uint  v_slm[2 * Q3FA_VT] __attribute__((aligned(64)));
    local uint  q_slm[16 * 8 * 64] __attribute__((aligned(64)));
    q3fa_dense_d256_m64_g2(0, q_in, (global const uchar*)k_cache, (global const uchar*)v_cache,
                           (global const float*)0, (global const float*)0, positions, out_direct,
                           M, Hq, Hkv, scale, k_slm, v_slm, q_slm, (local float*)0);
}
#undef Q3FA_KT
#undef Q3FA_VT
#undef Q3FA_QT

// =========================================================================
// 17. Fused TP=2 INT8 Reduce-Scatter + Residual Add + (1+w) RMSNorm +
//     INT8 per-128-block All-Gather Quantize (with self-deq BF16 writeback).
//     Replaces qwen4_tp_rs_dequant_sum2_i8_bf16 + qwen3_add_rmsnorm_1pw_bf16 +
//     qwen4_tp_quant_slice_i8_blk128 (3 launches, 5 DRAM passes -> 1 launch, 1 pass).
//     Bit-exact with the 3-kernel chain; fail-closed sets err_flag[0]=2 on non-finite.
//     Grid: (M_own, 1, 1), Local: (256, 1, 1), H % 128 == 0, H <= 8192 cached.
// =========================================================================
inline uint4 q3_rs_add_blk_helper(
    global ushort*       restrict hidden,
    global const ushort* restrict delta_mine,
    global const uchar*  restrict peer_i8,
    const long n_elems,
    const long gblk,
    const int lane,
    const int rank,
    float* sum_sq,
    uint* bad_rs
) {
    const long e0 = (gblk << 7) + ((long)lane << 3);
    const uint4 mine = *((global const uint4*)(delta_mine + e0));
    const uint2 qp   = *((global const uint2*)(peer_i8 + e0));
    const float scp  = *((global const float*)(peer_i8 + n_elems + (gblk << 2)));
    const char4 qa   = as_char4(qp.x);
    const char4 qb   = as_char4(qp.y);
    float mv[8];
    mv[0] = as_float((mine.x & 0xFFFFu) << 16); mv[1] = as_float(mine.x & 0xFFFF0000u);
    mv[2] = as_float((mine.y & 0xFFFFu) << 16); mv[3] = as_float(mine.y & 0xFFFF0000u);
    mv[4] = as_float((mine.z & 0xFFFFu) << 16); mv[5] = as_float(mine.z & 0xFFFF0000u);
    mv[6] = as_float((mine.w & 0xFFFFu) << 16); mv[7] = as_float(mine.w & 0xFFFF0000u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(mv[i])) { mv[i] = 0.0f; *bad_rs = 1u; }
    }
    const float pv[8] = {
        (float)qa.s0 * scp, (float)qa.s1 * scp, (float)qa.s2 * scp, (float)qa.s3 * scp,
        (float)qb.s0 * scp, (float)qb.s1 * scp, (float)qb.s2 * scp, (float)qb.s3 * scp
    };
    ushort rs[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        rs[i] = f32_to_bf16((rank == 0) ? (mv[i] + pv[i]) : (pv[i] + mv[i]));
    }
    const uint4 rs4 = (uint4)(
        (uint)rs[0] | ((uint)rs[1] << 16), (uint)rs[2] | ((uint)rs[3] << 16),
        (uint)rs[4] | ((uint)rs[5] << 16), (uint)rs[6] | ((uint)rs[7] << 16));
    const uint4 hv = *((global const uint4*)(hidden + e0));
    const uint4 nh = q3_u4_add_bf16(hv, rs4, sum_sq);
    *((global uint4*)(hidden + e0)) = nh;
    return nh;
}

inline void q3_norm_quant_blk_helper(
    const uint4 in_hc,
    global const ushort* restrict w,
    global ushort*       restrict norm_out,
    global uchar*        restrict i8_send,
    global uint*                  err_flag,
    const long n_elems,
    const long gblk,
    const int blk,
    const int lane,
    const float inv_rms
) {
    const long e0  = (gblk << 7) + ((long)lane << 3);
    const long we0 = ((long)blk << 7) + ((long)lane << 3);
    const uint4 wv  = *((global const uint4*)(w + we0));
    const uint4 nv4 = q3_u4_scale_1pw(in_hc, wv, inv_rms);
    float nv[8];
    nv[0] = as_float((nv4.x & 0xFFFFu) << 16); nv[1] = as_float(nv4.x & 0xFFFF0000u);
    nv[2] = as_float((nv4.y & 0xFFFFu) << 16); nv[3] = as_float(nv4.y & 0xFFFF0000u);
    nv[4] = as_float((nv4.z & 0xFFFFu) << 16); nv[5] = as_float(nv4.z & 0xFFFF0000u);
    nv[6] = as_float((nv4.w & 0xFFFFu) << 16); nv[7] = as_float(nv4.w & 0xFFFF0000u);
    float amax = 0.0f;
    uint bad = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int fin = isfinite(nv[i]);
        bad |= fin ? 0u : 1u;
        amax = fin ? fmax(amax, fabs(nv[i])) : amax;
    }
    amax = sub_group_reduce_max(amax);
    bad  = sub_group_reduce_max(bad);
    float sc  = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) { inv = 0.0f; sc = 0.0f; }
    uint lo = 0u, hi = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float q = isfinite(nv[i]) ? clamp(rint(nv[i] * inv), -127.0f, 127.0f) : 0.0f;
        const uint b = (uint)(uchar)(char)(int)q;
        if (i < 4) lo |= b << (8 * i); else hi |= b << (8 * (i - 4));
    }
    if (bad != 0u && lane == 0) err_flag[0] = 2u;
    *((global uint2*)(i8_send + e0)) = (uint2)(lo, hi);
    if (lane == 0) *((global float*)(i8_send + n_elems + (gblk << 2))) = sc;
    const char4 oa = as_char4(lo), ob = as_char4(hi);
    *((global uint4*)(norm_out + e0)) = (uint4)(
        (uint)f32_to_bf16((float)oa.s0 * sc) | ((uint)f32_to_bf16((float)oa.s1 * sc) << 16),
        (uint)f32_to_bf16((float)oa.s2 * sc) | ((uint)f32_to_bf16((float)oa.s3 * sc) << 16),
        (uint)f32_to_bf16((float)ob.s0 * sc) | ((uint)f32_to_bf16((float)ob.s1 * sc) << 16),
        (uint)f32_to_bf16((float)ob.s2 * sc) | ((uint)f32_to_bf16((float)ob.s3 * sc) << 16));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen3_tp_rs_i8_add_rmsnorm_quant_i8(
    global ushort*       restrict hidden,      // [M_own, H] BF16 (in/out)
    global const ushort* restrict delta_mine,  // [M_own, H] BF16 (own partial proj)
    global const uchar*  restrict peer_i8,     // [M_own*H] int8 + [M_own*H/128] fp32 scale
    global const ushort* restrict w,           // [H] BF16 (1+w RMSNorm weight)
    global ushort*       restrict norm_out,    // [M_own, H] BF16 (self-dequantized norm)
    global uchar*        restrict i8_send,     // [M_own*H] int8 + [M_own*H/128] fp32 scale
    global uint*                  err_flag,    // fail-closed non-finite flag
    const int rank,
    const int M_own,
    const int H,
    const float eps
) {
    const int m     = (int)get_group_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int n_blks = H >> 7;
    const long n_elems = (long)M_own * (long)H;
    local float sg_sums[16];

    uint4 hc[4];
    float sum_sq = 0.0f;
    uint bad_rs = 0u;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int blk = sg + c * 16;
        if (blk < n_blks) {
            const long gblk = (long)m * (long)n_blks + (long)blk;
            hc[c] = q3_rs_add_blk_helper(hidden, delta_mine, peer_i8, n_elems, gblk, lane, rank, &sum_sq, &bad_rs);
        }
    }
    for (int blk = sg + 64; blk < n_blks; blk += 16) {
        const long gblk = (long)m * (long)n_blks + (long)blk;
        (void)q3_rs_add_blk_helper(hidden, delta_mine, peer_i8, n_elems, gblk, lane, rank, &sum_sq, &bad_rs);
    }

    if (bad_rs != 0u) err_flag[0] = 2u;

    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = rsqrt(sub_group_reduce_add(sg_sums[lane]) / (float)H + eps);

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int blk = sg + c * 16;
        if (blk < n_blks) {
            const long gblk = (long)m * (long)n_blks + (long)blk;
            q3_norm_quant_blk_helper(hc[c], w, norm_out, i8_send, err_flag, n_elems, gblk, blk, lane, inv_rms);
        }
    }
    for (int blk = sg + 64; blk < n_blks; blk += 16) {
        const long gblk = (long)m * (long)n_blks + (long)blk;
        const long e0   = (gblk << 7) + ((long)lane << 3);
        const uint4 hv  = *((global const uint4*)(hidden + e0));
        q3_norm_quant_blk_helper(hv, w, norm_out, i8_send, err_flag, n_elems, gblk, blk, lane, inv_rms);
    }
}
