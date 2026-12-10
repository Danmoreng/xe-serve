// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
// Qwen3.5 / Qwen3.8 Hybrid GDN + Full-Attention OpenCL Kernels (ADR-006)
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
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
inline void q3_gdn_conv_silu_bf16(
    global const ushort* restrict raw_in,
    global const ushort* restrict conv_w,
    global ushort*       restrict conv_ring,
    global ushort*       restrict qkv_conv,
    global ushort*       restrict raw_save,
    global ushort*       restrict ab_save,
    global const int*    restrict positions,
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

kernel void qwen3_gdn_conv_silu_bf16(
    global const ushort* restrict raw_in,
    global const ushort* restrict conv_w,
    global ushort*       restrict conv_ring,
    global ushort*       restrict qkv_conv,
    global ushort*       restrict raw_save,
    global ushort*       restrict ab_save,
    global const int*    restrict positions,
    const int M,
    const int C,
    const int in_stride,
    const int ab_offset,
    const int ab_dim,
    const int commit_ring,
    const int save_raw
) {
    q3_gdn_conv_silu_bf16(raw_in, conv_w, conv_ring, qkv_conv, raw_save, ab_save,
                          positions, M, C, in_stride, ab_offset, ab_dim, commit_ring, save_raw);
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
inline void q3_gdn_step_f32(
    global const ushort* restrict qkv_conv,
    global const ushort* restrict ab_in,
    global const float*  restrict A_log,
    global const float*  restrict dt_bias,
    global float*        restrict S_state,
    global ushort*       restrict o_out,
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

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_gdn_step_f32(
    global const ushort* restrict qkv_conv,
    global const ushort* restrict ab_in,
    global const float*  restrict A_log,
    global const float*  restrict dt_bias,
    global float*        restrict S_state,
    global ushort*       restrict o_out,
    const int M,
    const int Hk,
    const int Hv,
    const int ab_stride,
    const int commit_state,
    const int write_out
) {
    q3_gdn_step_f32(qkv_conv, ab_in, A_log, dt_bias, S_state, o_out,
                    M, Hk, Hv, ab_stride, commit_state, write_out);
}

// Each layer owns its ring, recurrence state, and slice of the convolution output.
typedef struct {
    ulong raw;
    ulong weights;
    ulong ring;
    ulong ab;
    ulong a_log;
    ulong bias;
    ulong state;
} Q3CommitLayer;

kernel void qwen3_gdn_conv_commit_layers(
    global const Q3CommitLayer* layers, global ushort* scratch,
    global const int* positions, global const int* result, const int C, const int max_rows
) {
    const int layer = (int)get_group_id(2);
    const Q3CommitLayer ptr = layers[layer];
    q3_gdn_conv_silu_bf16((global const ushort*)ptr.raw, (global const ushort*)ptr.weights,
                          (global ushort*)ptr.ring, scratch + (long)layer * max_rows * C, 0, 0,
                          positions, result[0], C, C, 0, 0, 1, 0);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_gdn_step_commit_layers(
    global const Q3CommitLayer* layers, global const ushort* scratch,
    global const int* result, const int Hk, const int Hv, const int C, const int max_rows
) {
    const int layer = (int)get_group_id(2);
    const Q3CommitLayer ptr = layers[layer];
    q3_gdn_step_f32(scratch + (long)layer * max_rows * C, (global const ushort*)ptr.ab,
                    (global const float*)ptr.a_log, (global const float*)ptr.bias,
                    (global float*)ptr.state, 0, result[0], Hk, Hv, 2 * Hv, 1, 0);
}

// One in-order work-item resolves the greedy prefix before any recurrent state is written.
// Result layout: committed row count, next position, anchor, accepted drafts, bonus.
kernel void qwen3_mtp_finish_device(
    global const int* proposed, global const int* target, global const int* positions,
    global int* result, const int draft_count
) {
    int accepted = 0;
    for (; accepted < draft_count; ++accepted) {
        if (proposed[1 + accepted] != target[accepted]) break;
    }
    result[0] = 1 + accepted;
    result[1] = positions[0] + 1 + accepted;
    for (int row = 0; row <= accepted; ++row) result[2 + row] = proposed[row];
    result[3 + accepted] = target[accepted];
}

kernel void qwen3_mtp_prepare_device(
    global const int* result, global int* catchup_tokens, global int* draft_positions,
    global int* proposed, global int* verify_positions,
    const int catchup_rows, const int draft_count, const int position_shift
) {
    const int position = result[1];
    for (int row = 0; row < catchup_rows; ++row) {
        catchup_tokens[row] = result[3 + row];
        draft_positions[row] = position - catchup_rows + row + position_shift;
    }
    proposed[0] = result[2 + catchup_rows];
    // Catch-up reserves space for up to four positions, followed by up to two draft positions.
    for (int step = 1; step < draft_count; ++step) {
        draft_positions[4 + step - 1] = position + step - 1 + position_shift;
    }
    for (int row = 0; row <= draft_count; ++row) verify_positions[row] = position + row;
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
    if (lane == 0) sg_buf[sg] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax      = sub_group_reduce_max(sg_buf[lane]);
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
    if (lane == 0) sg_buf[sg] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax      = sub_group_reduce_max(sg_buf[lane]);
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

// Preserve the BF16 residual and normalization rounding and the original
// RMSNorm reduction order before producing FP32 Hadamard activations.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_rmsnorm_1pw_fwht128_fp32(
    global ushort* restrict hidden,
    global const ushort* restrict delta,
    global const ushort* restrict w,
    global const char* restrict signs,
    global float* restrict rotated,
    const float eps
) {
    const int H = 2560;
    const int row = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    local uint4 residual[2560 / 8];
    local float sg_sums[16];
    global uint4* h4 = (global uint4*)(hidden + (long)row * H);

    float sum_sq = 0.0f;
    for (int v = lid; v < H / 8; v += 256) {
        uint4 hb = h4[v];
        if (delta) {
            const global uint4* d4 = (const global uint4*)(delta + (long)row * H);
            hb = q3_u4_add_bf16(hb, d4[v], &sum_sq);
            h4[v] = hb;
        } else {
            sum_sq += q3_u4_sumsq(hb);
        }
        residual[v] = hb;
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = rsqrt(sub_group_reduce_add(sg_sums[lane]) / (float)H + eps);

    const local ushort* h = (const local ushort*)residual;
    for (int block = sg; block < H / 128; block += 16) {
        const int base = block * 128;
        const ushort8 weight = intel_sub_group_block_read_us8(w + base);
        const uchar8 sign = intel_sub_group_block_read_uc8((global const uchar*)signs + base);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float norm = bf16_to_f32(h[base + 16 * j + lane]) * inv_rms * (1.0f + bf16_to_f32(weight[j]));
            v[j] = bf16_to_f32(f32_to_bf16(norm)) * (float)(char)sign[j];
        }
        q3_fwht128_sg16(v, lane);
        intel_sub_group_block_write8((global uint*)rotated + (long)row * H + base, as_uint8(vload8(0, v)));
    }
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

// 9. Stage-2 Argmax returning BOTH winning local token ID and winning FP32 logit value
//    (enables exact O(tp_size) host merge across TP-vocab-sharded lm_head ranks).
//    Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_argmax_stage2_val(
    global const float* restrict wg_max_val,
    global const int*   restrict wg_max_idx,
    global int*         restrict out_tok,
    global float*       restrict out_val,
    const int num_wg
) {
    const int m   = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    local float s_val[256];
    local int   s_idx[256];

    global const float* vp = wg_max_val + (long)m * num_wg;
    global const int*   ip = wg_max_idx + (long)m * num_wg;

    float bv = -INFINITY;
    int   bi = 0x7FFFFFFF;
    for (int i = lid; i < num_wg; i += 256) {
        const float v = vp[i];
        const int idx = ip[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    s_val[lid] = bv;
    s_idx[lid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) {
            if (s_val[lid + stride] > s_val[lid] ||
                (s_val[lid + stride] == s_val[lid] && s_idx[lid + stride] < s_idx[lid])) {
                s_val[lid] = s_val[lid + stride];
                s_idx[lid] = s_idx[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out_tok[m] = (s_idx[0] == 0x7FFFFFFF) ? 0 : s_idx[0];
        out_val[m] = s_val[0];
    }
}
