
// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
// Native Qwen4 Vision (27L ViT + 2x2 Merger) & Interleaved 3D M-RoPE OpenCL Kernels
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
inline float vis_gelu_tanh(float x) {
    float inner = 0.7978845608028654f * x * fma(0.044715f * x, x, 1.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}
inline float vis_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erf(x * 0.7071067811865475f));
}

// 1. Bilinear 48x48 learned pos_embed interpolation + in-place add into hidden [N, D]
//    Patches are in 2x2 spatial-merge block-major order: (bh, bw, mh, mw).
//    Matches Qwen3_5VisionModel (mode="bilinear", align_corners=True, padding="border").
//    Grid: (ceil(D / 128), N, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_pos_embed_add_bf16(
    global ushort*       restrict hidden,    // [N, D] BF16 (in-place += pos_embed)
    global const ushort* restrict pos_table, // [side*side, D] BF16
    const int N,
    const int D,
    const int grid_h,
    const int grid_w,
    const int side
) {
    int d = (int)get_global_id(0);
    int p = (int)get_group_id(1);
    if (d >= D || p >= N) return;

    int blocks_w = grid_w >> 1;
    int mw = p & 1;
    int mh = (p >> 1) & 1;
    int blk = p >> 2;
    int bw = blk % blocks_w;
    int bh = blk / blocks_w;
    int row = (bh << 1) + mh;
    int col = (bw << 1) + mw;

    float src_h = (grid_h > 1) ? ((float)row * (float)(side - 1) / (float)(grid_h - 1)) : 0.0f;
    float src_w = (grid_w > 1) ? ((float)col * (float)(side - 1) / (float)(grid_w - 1)) : 0.0f;
    float fh = floor(src_h);
    float fw = floor(src_w);
    float dh = src_h - fh;
    float dw = src_w - fw;

    int h0 = clamp((int)fh, 0, side - 1);
    int h1 = clamp(h0 + 1,  0, side - 1);
    int w0 = clamp((int)fw, 0, side - 1);
    int w1 = clamp(w0 + 1,  0, side - 1);

    float wh0 = 1.0f - dh, wh1 = dh;
    float ww0 = 1.0f - dw, ww1 = dw;

    float v00 = bf16_to_f32(pos_table[(long)(h0 * side + w0) * D + d]);
    float v01 = bf16_to_f32(pos_table[(long)(h0 * side + w1) * D + d]);
    float v10 = bf16_to_f32(pos_table[(long)(h1 * side + w0) * D + d]);
    float v11 = bf16_to_f32(pos_table[(long)(h1 * side + w1) * D + d]);

    float pe = fma(wh0 * ww0, v00, fma(wh0 * ww1, v01, fma(wh1 * ww0, v10, (wh1 * ww1) * v11)));
    // Match PyTorch: pos_embeds.to(hidden_states.dtype) before adding
    float pe_bf = bf16_to_f32(f32_to_bf16(pe));
    long off = (long)p * D + d;
    hidden[off] = f32_to_bf16(bf16_to_f32(hidden[off]) + pe_bf);
}

// 2. Standard LayerNorm with weight + bias (eps=1e-6), FP32 two-pass mean & variance
//    Grid: (N, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_layernorm_bf16(
    global const ushort* restrict x,    // [N, D] BF16
    global const ushort* restrict w,    // [D] BF16
    global const ushort* restrict b,    // [D] BF16
    global ushort*       restrict out,  // [N, D] BF16
    const int D,
    const float eps
) {
    int row  = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_buf[16];
    // One slot per reduction result: the next pass writes its partial sums to sg_buf[] while slower
    // sub-groups may still be reading the previous result, so a result must not live in sg_buf[0].
    local float sg_res[2];

    global const ushort* xr = x + (long)row * D;
    global ushort*       yr = out + (long)row * D;

    float sum = 0.0f;
    for (int i = lid; i < D; i += 256) {
        sum += bf16_to_f32(xr[i]);
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) sg_buf[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_buf[lane]);
        if (lane == 0) sg_res[0] = t / (float)D;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = sg_res[0];

    float var_sum = 0.0f;
    for (int i = lid; i < D; i += 256) {
        float d = bf16_to_f32(xr[i]) - mean;
        var_sum = fma(d, d, var_sum);
    }
    var_sum = sub_group_reduce_add(var_sum);
    if (lane == 0) sg_buf[sg] = var_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_buf[lane]);
        if (lane == 0) sg_res[1] = rsqrt(t / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_std = sg_res[1];

    for (int i = lid; i < D; i += 256) {
        float norm = (bf16_to_f32(xr[i]) - mean) * inv_std;
        float val  = fma(norm, bf16_to_f32(w[i]), bf16_to_f32(b[i]));
        yr[i] = f32_to_bf16(val);
    }
}

// Preserve the BF16 projection boundary before applying the fused activation or residual.
inline void vis_gemm_store(global ushort* dst, float projected, int epilogue) {
    const ushort rounded = f32_to_bf16(projected);
    const float x = bf16_to_f32(rounded);
    switch (epilogue) {
        case 1: *dst = f32_to_bf16(vis_gelu_tanh(x)); break;
        case 2: *dst = f32_to_bf16(vis_gelu_exact(x)); break;
        case 3: *dst = f32_to_bf16(bf16_to_f32(*dst) + x); break;
        default: *dst = rounded; break;
    }
}

// 3. Bank-Conflict-Free 64x64 XMX BF16 DPAS GEMM + Bias (supports ANY K % 8 == 0, incl. K=4304!)
//    Y[M, N] = A[M, K] @ W[N, K]^T + bias[N]
//    Grid: (ceil(N / 64), ceil(M / 64), 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_gemm_bf16_bias(
    global const ushort* restrict A,    // [M, K] BF16
    global const ushort* restrict W,    // [N, K] BF16
    global const ushort* restrict bias, // [N] BF16
    global ushort*       restrict Y,    // [M, N] BF16
    const int M,
    const int N,
    const int K,
    const int epilogue
) {
    int n_wg = (int)get_group_id(0) * 64;
    int m_wg = (int)get_group_id(1) * 64;
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;             // 0..7
    int lane = lid & 15;             // 0..15
    int sg_m = sg >> 2;              // 0..1 (32 rows each)
    int sg_n = sg & 3;               // 0..3 (16 cols each)

    local ushort A_slm[64][32];
    local uint   W_slm_t[16][65];

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);

    int l_row0 = lid >> 2; // 0..31
    int l_vec  = lid & 3;  // 0..3 (each uint4 = 8 BF16)
    int rm0 = sg_m * 32;
    int rn  = sg_n * 16 + lane;

    for (int k0 = 0; k0 < K; k0 += 32) {
        int in_k = (k0 + l_vec * 8) < K;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r = l_row0 + p * 32;
            int gm = m_wg + r;
            uint4 av = (gm < M && in_k) ? ((global const uint4*)(A + (long)gm * K + k0))[l_vec] : (uint4)(0u);
            ((local uint4*)&A_slm[r][0])[l_vec] = av;

            int gn = n_wg + r;
            uint4 wv = (gn < N && in_k) ? ((global const uint4*)(W + (long)gn * K + k0))[l_vec] : (uint4)(0u);
            int kp0 = l_vec * 4;
            W_slm_t[kp0 + 0][r] = wv.x;
            W_slm_t[kp0 + 1][r] = wv.y;
            W_slm_t[kp0 + 2][r] = wv.z;
            W_slm_t[kp0 + 3][r] = wv.w;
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
        float bv = bf16_to_f32(bias[col]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m_wg + rm0 +      r < M) vis_gemm_store(Y + (long)(m_wg + rm0 +      r) * N + col, c0[r] + bv, epilogue);
            if (m_wg + rm0 +  8 + r < M) vis_gemm_store(Y + (long)(m_wg + rm0 +  8 + r) * N + col, c1[r] + bv, epilogue);
            if (m_wg + rm0 + 16 + r < M) vis_gemm_store(Y + (long)(m_wg + rm0 + 16 + r) * N + col, c2[r] + bv, epilogue);
            if (m_wg + rm0 + 24 + r < M) vis_gemm_store(Y + (long)(m_wg + rm0 + 24 + r) * N + col, c3[r] + bv, epilogue);
        }
    }
}

// 3b. Hardware 2D-Block-Read 128x128 XMX BF16 DPAS GEMM + Bias + Epilogue (ZERO SLM, ZERO barriers!)
//     Supports any K % 16 == 0 (incl. P=1536, D=1152, I=4304, M_in=4608).
//     Grid: (ceil(N / 128), ceil(M / 128), 1), Local: (128, 1, 1) [8 SGs = 2m x 4n, 64x32 per SG]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_gemm_bf16_bias_2d(
    global const ushort* restrict A,    // [M, K] BF16
    global const ushort* restrict W,    // [N, K] BF16
    global const ushort* restrict bias, // [N] BF16
    global ushort*       restrict Y,    // [M, N] BF16
    const int M,
    const int N,
    const int K,
    const int epilogue
) {
    const int wg_x  = (int)get_group_id(0);
    const int wg_y  = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();       // 0..7
    const int lane  = (int)get_sub_group_local_id(); // 0..15
    const int sg_n  = sg & 3;                        // 0..3 (32 cols each = 128)
    const int sg_m  = sg >> 2;                       // 0..1 (64 rows each = 128)
    const int n0    = wg_x * 128 + sg_n * 32;
    const int m0    = wg_y * 128 + sg_m * 64;
    if (n0 >= N || m0 >= M) return;

    const bool live1 = (n0 + 16 < N);
    const int  n1_s  = live1 ? (n0 + 16) : n0;
    const int  k_main = K & ~31;

    if (sg_n == 0 && k_main > 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(0, m0));
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(0, m0 + 32));
        if (32 < k_main) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(32, m0));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, K * 2, M, K * 2, (int2)(32, m0 + 32));
        }
    }
    if (sg_m == 0 && k_main > 0) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(0, n0));
        if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(0, n0 + 16));
        if (32 < k_main) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(16, n0));
            if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)W, K * 2, N, K * 2, (int2)(16, n0 + 16));
        }
    }

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
    float8 c4 = (float8)(0.0f), c5 = (float8)(0.0f), c6 = (float8)(0.0f), c7 = (float8)(0.0f);
    float8 d0 = (float8)(0.0f), d1 = (float8)(0.0f), d2 = (float8)(0.0f), d3 = (float8)(0.0f);
    float8 d4 = (float8)(0.0f), d5 = (float8)(0.0f), d6 = (float8)(0.0f), d7 = (float8)(0.0f);

    #define VG2_MM(AB, OFF, B0, B1, C, D) { \
        const short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
        C = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B0, C); \
        D = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B1, D); }
    #define VG2_GRP(AB, KOFF, B0, B1, A0, A1, A2, A3, E0, E1, E2, E3) \
        VG2_MM(AB, (KOFF) +  0, B0, B1, A0, E0); \
        VG2_MM(AB, (KOFF) +  8, B0, B1, A1, E1); \
        VG2_MM(AB, (KOFF) + 16, B0, B1, A2, E2); \
        VG2_MM(AB, (KOFF) + 24, B0, B1, A3, E3);

    __attribute__((opencl_unroll_hint(1)))
    for (int k0 = 0; k0 < k_main; k0 += 32) {
        if (k0 + 64 < k_main) {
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
        VG2_GRP(a0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)((k0 >> 1) + 8, n0),   w0b);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)((k0 >> 1) + 8, n1_s), w1b);
        VG2_GRP(a1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);
        const int8 bb0 = as_int8(vload8(0, w0b)), bb1 = as_int8(vload8(0, w1b));
        VG2_GRP(a0, 32, bb0, bb1, c0, c1, c2, c3, d0, d1, d2, d3);
        VG2_GRP(a1, 32, bb0, bb1, c4, c5, c6, c7, d4, d5, d6, d7);
    }

    if (k_main < K) {
        ushort t0[16], t1[16], t2[16], t3[16];
        uint   w0t[8], w1t[8];
        intel_sub_group_2d_block_read_16b_16r16x1c((global void*)A, K * 2, M, K * 2, (int2)(k_main, m0 +  0), t0);
        intel_sub_group_2d_block_read_16b_16r16x1c((global void*)A, K * 2, M, K * 2, (int2)(k_main, m0 + 16), t1);
        intel_sub_group_2d_block_read_16b_16r16x1c((global void*)A, K * 2, M, K * 2, (int2)(k_main, m0 + 32), t2);
        intel_sub_group_2d_block_read_16b_16r16x1c((global void*)A, K * 2, M, K * 2, (int2)(k_main, m0 + 48), t3);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)(k_main >> 1, n0),   w0t);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)W, K * 2, N, K * 2, (int2)(k_main >> 1, n1_s), w1t);
        const int8 bt0 = as_int8(vload8(0, w0t)), bt1 = as_int8(vload8(0, w1t));
        VG2_MM(t0, 0, bt0, bt1, c0, d0); VG2_MM(t0, 8, bt0, bt1, c1, d1);
        VG2_MM(t1, 0, bt0, bt1, c2, d2); VG2_MM(t1, 8, bt0, bt1, c3, d3);
        VG2_MM(t2, 0, bt0, bt1, c4, d4); VG2_MM(t2, 8, bt0, bt1, c5, d5);
        VG2_MM(t3, 0, bt0, bt1, c6, d6); VG2_MM(t3, 8, bt0, bt1, c7, d7);
    }
    #undef VG2_GRP
    #undef VG2_MM

    const int col0 = n0 + lane;
    const int col1 = n0 + 16 + lane;
    const bool ok0 = (col0 < N);
    const bool ok1 = (col1 < N);
    const float bv0 = ok0 ? bf16_to_f32(bias[col0]) : 0.0f;
    const float bv1 = ok1 ? bf16_to_f32(bias[col1]) : 0.0f;

    #define VG2_ST(C, D, ROFF) { \
        _Pragma("unroll") \
        for (int _r = 0; _r < 8; ++_r) { \
            const int _gm = m0 + (ROFF) + _r; \
            if (_gm < M) { \
                if (ok0) vis_gemm_store(Y + (long)_gm * N + col0, (C)[_r] + bv0, epilogue); \
                if (ok1) vis_gemm_store(Y + (long)_gm * N + col1, (D)[_r] + bv1, epilogue); \
            } \
        } \
    }
    VG2_ST(c0, d0,  0); VG2_ST(c1, d1,  8); VG2_ST(c2, d2, 16); VG2_ST(c3, d3, 24);
    VG2_ST(c4, d4, 32); VG2_ST(c5, d5, 40); VG2_ST(c6, d6, 48); VG2_ST(c7, d7, 56);
    #undef VG2_ST
}

// 5. Axial 2D RoPE on Q and K + split QKV [N, 3, 16, 72] -> head-major Q, K, V [16, N, 72]
//    Grid: (16, N, 1), Local: (64, 1, 1) (lanes 0..35 active: pair (lid, lid+36))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_rope_2d_bf16(
    global const ushort* restrict qkv,      // [N, 3, 16, 72] BF16
    global const float*  restrict inv_freq, // [18] FP32 (1 / 10000^(2j/36))
    global ushort*       restrict q_out,    // [16, N, 96] BF16
    global ushort*       restrict k_out,    // [16, N, 96] BF16
    global ushort*       restrict v_out,    // [16, 96, padded_n] BF16
    const int N,
    const int grid_h,
    const int grid_w,
    const int padded_n
) {
    int h   = (int)get_group_id(0); // 0..15
    int p   = (int)get_group_id(1); // 0..N-1
    int lid = (int)get_local_id(0); // 0..63
    if (p >= N) return;
    const long dst_off = ((long)h * N + p) * 96;
    if (lid >= 36) {
        if (lid < 60) {
            q_out[dst_off + 72 + lid - 36] = 0;
            k_out[dst_off + 72 + lid - 36] = 0;
        }
        return;
    }

    int blocks_w = grid_w >> 1;
    int mw  = p & 1;
    int mh  = (p >> 1) & 1;
    int blk = p >> 2;
    int bw  = blk % blocks_w;
    int bh  = blk / blocks_w;
    int row = (bh << 1) + mh;
    int col = (bw << 1) + mw;

    int pos = (lid < 18) ? row : col;
    int fi  = (lid < 18) ? lid : (lid - 18);
    float angle = (float)pos * inv_freq[fi];
    float cs = cos(angle);
    float sn = sin(angle);

    long qkv_base = (long)p * 3456;
    global const ushort* qs = qkv + qkv_base + (long)(0 * 16 + h) * 72;
    global const ushort* ks = qkv + qkv_base + (long)(1 * 16 + h) * 72;
    global const ushort* vs = qkv + qkv_base + (long)(2 * 16 + h) * 72;

    float q0 = bf16_to_f32(qs[lid]);
    float q1 = bf16_to_f32(qs[lid + 36]);
    float k0 = bf16_to_f32(ks[lid]);
    float k1 = bf16_to_f32(ks[lid + 36]);

    q_out[dst_off + lid]      = f32_to_bf16(fma(q0, cs, -q1 * sn));
    q_out[dst_off + lid + 36] = f32_to_bf16(fma(q1, cs,  q0 * sn));
    k_out[dst_off + lid]      = f32_to_bf16(fma(k0, cs, -k1 * sn));
    k_out[dst_off + lid + 36] = f32_to_bf16(fma(k1, cs,  k0 * sn));
    const long v_head = (long)h * 96 * padded_n;
    v_out[v_head + (long)lid * padded_n + p] = vs[lid];
    v_out[v_head + (long)(lid + 36) * padded_n + p] = vs[lid + 36];
}

// BF16 XMX tile from xe2_ops.cl's lm_head_bf16_xmx_f32. Each subgroup
// computes 16 rows and 32 columns of A @ W^T with FP32 accumulators.
inline void matmul_tile(global const ushort* A,
                        global const ushort* W,
                        int m, int rows, int col, int cols, int width,
                        private float8 acc[4]) {
    for (int k = 0; k < width; k += 32) {
        ushort block[64];
        intel_sub_group_2d_block_read_16b_32r16x2c(
            (global void*)W, width * 2, cols, width * 2, (int2)(k, col), block);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m < rows) {
            global const uint4* row = (global const uint4*)(A + m * width + k);
            a0 = as_int8((uint8)(row[0], row[1]));
            a1 = as_int8((uint8)(row[2], row[3]));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                as_short8(vload8(i, block)), a0, acc[i]);
            acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                as_short8(vload8(i + 4, block)), a1, acc[i]);
        }
    }
}

inline int tile_column() { return ((int)get_group_id(0) * 4 + get_sub_group_id()) * 32; }
inline int tile_row() { return (int)get_group_id(1) * 16 + get_sub_group_local_id(); }

__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_qk_xmx(global const ushort* q, global const ushort* k, global float* scores,
                      int rows, int padded_rows, int start, int batch) {
    const int col = tile_column(), m = tile_row(), head = get_group_id(2);
    if (col >= rows) return;
    float8 acc[4] = {0, 0, 0, 0};
    matmul_tile(q + (head * rows + start) * 96, k + head * rows * 96,
                m, batch, col, rows, 96, acc);
    if (m >= batch) return;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        vstore8(acc[i] * 0.1178511301977579f, i, scores + (head * batch + m) * padded_rows + col);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_softmax_bf16_single(global const float* scores, global ushort* probabilities, global float* reciprocals,
                           int rows, int padded_rows) {
    const int base = (get_group_id(1) * get_num_groups(0) + get_group_id(0)) * padded_rows;
    const int tid = get_local_id(0), lane = get_sub_group_local_id(), subgroup = get_sub_group_id();
    local float reductions[8], max_score;
    float max_local = -INFINITY;
    for (int i = tid; i < rows; i += 128) max_local = fmax(max_local, scores[base + i]);
    max_local = sub_group_reduce_max(max_local);
    if (lane == 0) reductions[subgroup] = max_local;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
        max_local = sub_group_reduce_max(lane < 8 ? reductions[lane] : -INFINITY);
        if (lane == 0) max_score = max_local;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (int i = tid; i < padded_rows; i += 128) {
        if (i < rows) {
            const float p = exp(scores[base + i] - max_score);
            sum += p;
            probabilities[base + i] = f32_to_bf16(p);
        } else {
            probabilities[base + i] = 0;
        }
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) reductions[subgroup] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
        sum = sub_group_reduce_add(lane < 8 ? reductions[lane] : 0.0f);
        if (lane == 0) reciprocals[base / padded_rows] = 1.0f / sum;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_pv_xmx_bf16_single(global const ushort* probabilities, global const ushort* v,
                      global ushort* out, global const float* reciprocals, int padded_rows, int start, int batch, int heads) {
    const int col = tile_column(), m = tile_row(), head = get_group_id(2);
    if (col >= 72) return;
    float8 acc[4] = {0, 0, 0, 0};
    const int stride = batch * padded_rows;
    matmul_tile(probabilities + head * stride,
                v + head * 96 * padded_rows,
                m, batch, col, 96, padded_rows, acc);
    if (m >= batch) return;
    global ushort* dst = out + ((start + m) * heads + head) * 72 + col;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (col + 8 * i >= 72) break;
        ushort8 val;
        #pragma unroll
        for (int j = 0; j < 8; ++j) val[j] = f32_to_bf16(acc[i][j] * reciprocals[head * batch + m]);
        vstore8(val, i, dst);
    }
}

// 6b. Fused Single-Launch XMX Online-Softmax Bidirectional FlashAttention (D = 72, padded stride 96, 64 queries/WG)
//     Grid: (ceil(N / 64), heads, 1), Local: (128, 1, 1) [8 SGs x 8 query rows/SG = 64 queries/WG]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_sdpa_xmx_bf16(
    global const ushort* restrict Q,
    global const ushort* restrict K,
    global const ushort* restrict V,
    global ushort*       restrict out,
    const int N,
    const int padded_n,
    const int heads
) {
    const int q_wg  = (int)get_group_id(0) * 64;
    const int head  = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int q_sg  = q_wg + sg * 8;
    if (q_sg >= N) return;

    global const ushort* q_head = Q + (long)head * N * 96;
    global const ushort* k_head = K + (long)head * N * 96;
    global const ushort* v_head = V + (long)head * 96 * padded_n;

    ushort qb0[8], qb1[8], qb2[8], qb3[8], qb4[8];
    intel_sub_group_2d_block_read_16b_8r16x1c((global void*)q_head, 96 * 2, N, 96 * 2, (int2)( 0, q_sg), qb0);
    intel_sub_group_2d_block_read_16b_8r16x1c((global void*)q_head, 96 * 2, N, 96 * 2, (int2)(16, q_sg), qb1);
    intel_sub_group_2d_block_read_16b_8r16x1c((global void*)q_head, 96 * 2, N, 96 * 2, (int2)(32, q_sg), qb2);
    intel_sub_group_2d_block_read_16b_8r16x1c((global void*)q_head, 96 * 2, N, 96 * 2, (int2)(48, q_sg), qb3);
    intel_sub_group_2d_block_read_16b_8r16x1c((global void*)q_head, 96 * 2, N, 96 * 2, (int2)(64, q_sg), qb4);
    const short8 qa0 = as_short8(vload8(0, qb0)), qa1 = as_short8(vload8(0, qb1));
    const short8 qa2 = as_short8(vload8(0, qb2)), qa3 = as_short8(vload8(0, qb3));
    const short8 qa4 = as_short8(vload8(0, qb4));

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f), o4 = (float8)(0.0f);
    float8 mv = (float8)(-INFINITY), lv = (float8)(0.0f);
    const float scale_log2 = 0.1178511301977579f * 1.4426950408889634f;
    const int k_pitch = 96 * 2;
    const int v_pitch = padded_n * 2;

    __attribute__((opencl_unroll_hint(1)))
    for (int k_base = 0; k_base < N; k_base += 16) {
        float8 sv = (float8)(0.0f);
        #define VIS_QK8(QA, DOFF_U32) do {                                                                             \
            uint _k[8];                                                                                                \
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_head, k_pitch, N, k_pitch,             \
                                                                (int2)((DOFF_U32), k_base), _k);                       \
            sv = intel_sub_group_bf16_bf16_matrix_mad_k16((QA), as_int8(vload8(0, _k)), sv);                           \
        } while (0)
        VIS_QK8(qa0, 0); VIS_QK8(qa1, 8); VIS_QK8(qa2, 16); VIS_QK8(qa3, 24); VIS_QK8(qa4, 32);
        #undef VIS_QK8

        const int valid = (k_base + lane) < N;
        short8 pa;
        #define VIS_SM8(COMP) do {                                                                       \
            const float _s  = valid ? (sv.COMP * scale_log2) : -INFINITY;                                \
            const float _rm = sub_group_reduce_max(_s);                                                  \
            const float _mn = fmax(mv.COMP, _rm);                                                        \
            const float _al = (mv.COMP > -1e30f) ? native_exp2(mv.COMP - _mn) : 0.0f;                    \
            const float _p  = valid ? native_exp2(_s - _mn) : 0.0f;                                      \
            lv.COMP = fma(lv.COMP, _al, sub_group_reduce_add(_p));                                       \
            mv.COMP = _mn;                                                                               \
            o0.COMP *= _al; o1.COMP *= _al; o2.COMP *= _al; o3.COMP *= _al; o4.COMP *= _al;              \
            pa.COMP = (short)f32_to_bf16(_p);                                                            \
        } while (0)
        VIS_SM8(s0); VIS_SM8(s1); VIS_SM8(s2); VIS_SM8(s3);
        VIS_SM8(s4); VIS_SM8(s5); VIS_SM8(s6); VIS_SM8(s7);
        #undef VIS_SM8

        const int kb_u32 = k_base >> 1;
        #define VIS_PV8(OA, DOFF) do {                                                                                 \
            uint _v[8];                                                                                                \
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)v_head, v_pitch, 96, v_pitch,            \
                                                                (int2)(kb_u32, (DOFF)), _v);                           \
            (OA) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa, as_int8(vload8(0, _v)), (OA));                         \
        } while (0)
        VIS_PV8(o0, 0); VIS_PV8(o1, 16); VIS_PV8(o2, 32); VIS_PV8(o3, 48); VIS_PV8(o4, 64);
        #undef VIS_PV8
    }

    #define VIS_ST8(R_OFF, COMP) do {                                                                    \
        const int _qr = q_sg + (R_OFF);                                                                  \
        if (_qr < N) {                                                                                   \
            const float _inv_l = 1.0f / lv.COMP;                                                         \
            global ushort* _dst = out + ((long)_qr * heads + head) * 72;                                 \
            _dst[0  + lane] = f32_to_bf16(o0.COMP * _inv_l);                                             \
            _dst[16 + lane] = f32_to_bf16(o1.COMP * _inv_l);                                             \
            _dst[32 + lane] = f32_to_bf16(o2.COMP * _inv_l);                                             \
            _dst[48 + lane] = f32_to_bf16(o3.COMP * _inv_l);                                             \
            if (lane < 8) _dst[64 + lane] = f32_to_bf16(o4.COMP * _inv_l);                               \
        }                                                                                                \
    } while (0)
    VIS_ST8(0, s0); VIS_ST8(1, s1); VIS_ST8(2, s2); VIS_ST8(3, s3);
    VIS_ST8(4, s4); VIS_ST8(5, s5); VIS_ST8(6, s6); VIS_ST8(7, s7);
    #undef VIS_ST8
}

// 6c. Fused Single-Launch XMX Online-Softmax Bidirectional FlashAttention (D = 72, padded stride 96, 128 queries/WG)
//     Zero-SLM, zero-barrier hardware 2D-block-read K/V + hardware native_exp2 SFU softmax + 16 Q-rows/SG (2x K/V reuse)!
//     Grid: (ceil(N / 128), heads, 1), Local: (128, 1, 1) [8 SGs x 16 query rows/SG = 128 queries/WG]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_sdpa_xmx_q128_bf16(
    global const ushort* restrict Q,        // [heads, N, 96] BF16 (cols 72..95 zeroed)
    global const ushort* restrict K,        // [heads, N, 96] BF16 (cols 72..95 zeroed)
    global const ushort* restrict V,        // [heads, 96, padded_n] BF16 (k >= N zeroed)
    global ushort*       restrict out,      // [N, heads, 72] BF16
    const int N,
    const int padded_n,
    const int heads
) {
    const int q_wg  = (int)get_group_id(0) * 128;
    const int head  = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();       // 0..7
    const int lane  = (int)get_sub_group_local_id(); // 0..15
    const int q_sg0 = q_wg + sg * 16;
    const int q_sg1 = q_sg0 + 8;
    if (q_sg0 >= N) return;

    global const ushort* q_head = Q + (long)head * N * 96;
    global const ushort* k_head = K + (long)head * N * 96;
    global const ushort* v_head = V + (long)head * 96 * padded_n;

    float8 oa0 = (float8)(0.0f), oa1 = (float8)(0.0f), oa2 = (float8)(0.0f), oa3 = (float8)(0.0f), oa4 = (float8)(0.0f);
    float8 ob0 = (float8)(0.0f), ob1 = (float8)(0.0f), ob2 = (float8)(0.0f), ob3 = (float8)(0.0f), ob4 = (float8)(0.0f);
    float8 ma = (float8)(-INFINITY), mb = (float8)(-INFINITY);
    float8 la = (float8)(0.0f),      lb = (float8)(0.0f);

    const float scale_log2 = 0.1178511301977579f * 1.4426950408889634f;
    const int k_pitch = 96 * 2;
    const int v_pitch = padded_n * 2;

    __attribute__((opencl_unroll_hint(1)))
    for (int k_base = 0; k_base < N; k_base += 16) {
        if (k_base + 32 < N) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)k_head, k_pitch, N, k_pitch, (int2)(0, k_base + 32));
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)k_head, k_pitch, N, k_pitch, (int2)(16, k_base + 32));
        }

        // Q[16x72] (L1-resident) @ K[16x72]^T -> sa (rows 0..7), sb (rows 8..15), reusing each K tile 2x!
        float8 sa = (float8)(0.0f);
        float8 sb = (float8)(0.0f);
        #define VIS_QK16(DOFF_U16, DOFF_U32) do {                                                                      \
            ushort _q[16];                                                                                             \
            uint   _k[8];                                                                                              \
            intel_sub_group_2d_block_read_16b_16r16x1c((global void*)q_head, k_pitch, N, k_pitch,                      \
                                                       (int2)((DOFF_U16), q_sg0), _q);                                 \
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)k_head, k_pitch, N, k_pitch,             \
                                                                (int2)((DOFF_U32), k_base), _k);                       \
            const int8 _bk = as_int8(vload8(0, _k));                                                                   \
            sa = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, _q)), _bk, sa);                          \
            sb = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(1, _q)), _bk, sb);                          \
        } while (0)
        VIS_QK16( 0,  0);
        VIS_QK16(16,  8);
        VIS_QK16(32, 16);
        VIS_QK16(48, 24);
        VIS_QK16(64, 32);
        #undef VIS_QK16

        const int valid = (k_base + lane) < N;
        short8 pa, pb;
        #define VIS_SM16(COMP, SV, MV, LV, O0, O1, O2, O3, O4, PV) do {                                  \
            const float _s  = valid ? ((SV).COMP * scale_log2) : -INFINITY;                              \
            const float _rm = sub_group_reduce_max(_s);                                                  \
            const float _mn = fmax((MV).COMP, _rm);                                                      \
            const float _al = ((MV).COMP > -1e30f) ? native_exp2((MV).COMP - _mn) : 0.0f;                \
            const float _p  = valid ? native_exp2(_s - _mn) : 0.0f;                                      \
            (LV).COMP = fma((LV).COMP, _al, sub_group_reduce_add(_p));                                   \
            (MV).COMP = _mn;                                                                             \
            (O0).COMP *= _al; (O1).COMP *= _al; (O2).COMP *= _al; (O3).COMP *= _al; (O4).COMP *= _al;    \
            (PV).COMP = (short)f32_to_bf16(_p);                                                          \
        } while (0)
        VIS_SM16(s0, sa, ma, la, oa0, oa1, oa2, oa3, oa4, pa);
        VIS_SM16(s1, sa, ma, la, oa0, oa1, oa2, oa3, oa4, pa);
        VIS_SM16(s2, sa, ma, la, oa0, oa1, oa2, oa3, oa4, pa);
        VIS_SM16(s3, sa, ma, la, oa0, oa1, oa2, oa3, oa4, pa);
        VIS_SM16(s4, sa, ma, la, oa0, oa1, oa2, oa3, oa4, pa);
        VIS_SM16(s5, sa, ma, la, oa0, oa1, oa2, oa3, oa4, pa);
        VIS_SM16(s6, sa, ma, la, oa0, oa1, oa2, oa3, oa4, pa);
        VIS_SM16(s7, sa, ma, la, oa0, oa1, oa2, oa3, oa4, pa);
        VIS_SM16(s0, sb, mb, lb, ob0, ob1, ob2, ob3, ob4, pb);
        VIS_SM16(s1, sb, mb, lb, ob0, ob1, ob2, ob3, ob4, pb);
        VIS_SM16(s2, sb, mb, lb, ob0, ob1, ob2, ob3, ob4, pb);
        VIS_SM16(s3, sb, mb, lb, ob0, ob1, ob2, ob3, ob4, pb);
        VIS_SM16(s4, sb, mb, lb, ob0, ob1, ob2, ob3, ob4, pb);
        VIS_SM16(s5, sb, mb, lb, ob0, ob1, ob2, ob3, ob4, pb);
        VIS_SM16(s6, sb, mb, lb, ob0, ob1, ob2, ob3, ob4, pb);
        VIS_SM16(s7, sb, mb, lb, ob0, ob1, ob2, ob3, ob4, pb);
        #undef VIS_SM16

        // P[16x16] @ V[16x72], reusing each V tile 2x!
        const int kb_u32 = k_base >> 1;
        #define VIS_PV16(OA, OB, DOFF) do {                                                                            \
            uint _v[8];                                                                                                \
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)v_head, v_pitch, 96, v_pitch,            \
                                                                (int2)(kb_u32, (DOFF)), _v);                           \
            const int8 _bv = as_int8(vload8(0, _v));                                                                   \
            (OA) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa, _bv, (OA));                                            \
            (OB) = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, _bv, (OB));                                            \
        } while (0)
        VIS_PV16(oa0, ob0,  0);
        VIS_PV16(oa1, ob1, 16);
        VIS_PV16(oa2, ob2, 32);
        VIS_PV16(oa3, ob3, 48);
        VIS_PV16(oa4, ob4, 64);
        #undef VIS_PV16
    }

    #define VIS_STORE16(QBASE, R_OFF, COMP, LV, O0, O1, O2, O3, O4) do {                         \
        const int _qr = (QBASE) + (R_OFF);                                                       \
        if (_qr < N) {                                                                           \
            const float _inv_l = 1.0f / (LV).COMP;                                               \
            global ushort* _dst = out + ((long)_qr * heads + head) * 72;                         \
            _dst[0  + lane] = f32_to_bf16((O0).COMP * _inv_l);                                   \
            _dst[16 + lane] = f32_to_bf16((O1).COMP * _inv_l);                                   \
            _dst[32 + lane] = f32_to_bf16((O2).COMP * _inv_l);                                   \
            _dst[48 + lane] = f32_to_bf16((O3).COMP * _inv_l);                                   \
            if (lane < 8) _dst[64 + lane] = f32_to_bf16((O4).COMP * _inv_l);                     \
        }                                                                                        \
    } while (0)
    VIS_STORE16(q_sg0, 0, s0, la, oa0, oa1, oa2, oa3, oa4);
    VIS_STORE16(q_sg0, 1, s1, la, oa0, oa1, oa2, oa3, oa4);
    VIS_STORE16(q_sg0, 2, s2, la, oa0, oa1, oa2, oa3, oa4);
    VIS_STORE16(q_sg0, 3, s3, la, oa0, oa1, oa2, oa3, oa4);
    VIS_STORE16(q_sg0, 4, s4, la, oa0, oa1, oa2, oa3, oa4);
    VIS_STORE16(q_sg0, 5, s5, la, oa0, oa1, oa2, oa3, oa4);
    VIS_STORE16(q_sg0, 6, s6, la, oa0, oa1, oa2, oa3, oa4);
    VIS_STORE16(q_sg0, 7, s7, la, oa0, oa1, oa2, oa3, oa4);
    VIS_STORE16(q_sg1, 0, s0, lb, ob0, ob1, ob2, ob3, ob4);
    VIS_STORE16(q_sg1, 1, s1, lb, ob0, ob1, ob2, ob3, ob4);
    VIS_STORE16(q_sg1, 2, s2, lb, ob0, ob1, ob2, ob3, ob4);
    VIS_STORE16(q_sg1, 3, s3, lb, ob0, ob1, ob2, ob3, ob4);
    VIS_STORE16(q_sg1, 4, s4, lb, ob0, ob1, ob2, ob3, ob4);
    VIS_STORE16(q_sg1, 5, s5, lb, ob0, ob1, ob2, ob3, ob4);
    VIS_STORE16(q_sg1, 6, s6, lb, ob0, ob1, ob2, ob3, ob4);
    VIS_STORE16(q_sg1, 7, s7, lb, ob0, ob1, ob2, ob3, ob4);
    #undef VIS_STORE16
}

// 7. Qwen4 QSA FullAttn QKV+Gate split + (1+w) QK-RMSNorm + Interleaved 3D M-RoPE [11, 11, 10] + KV Store
//    kv_positions[m]: sequence slot index (0..max_seq-1) for k_cache / v_cache
//    mrope_pos[m*3 + {0,1,2}]: (pos_t, pos_h, pos_w) for interleaved M-RoPE on rotary pairs 0..31!
//    Grid: (Hq + Hkv, M, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qkv_gate_norm_mrope_store_bf16(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict kv_positions,// [M] KV cache slot index
    global const int*    restrict mrope_pos,   // [M * 3] (T, H, W) positions
    global const float*  restrict inv_freq,    // [32]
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
    int h    = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[8];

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
        // Interleaved M-RoPE [11, 11, 10] across 32 pairs:
        // lid % 3 == 0 -> T (11 pairs: 0,3,...,30)
        // lid % 3 == 1 -> H (11 pairs: 1,4,...,31)
        // lid % 3 == 2 -> W (10 pairs: 2,5,...,29)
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
        k_cache[kv_off + idx0] = f32_to_bf16(y0);
        k_cache[kv_off + idx1] = f32_to_bf16(y1);
        global const ushort* vs = row + (long)Hq * 512 + (long)(Hkv + hk) * 256;
        v_cache[kv_off + idx0] = vs[idx0];
        v_cache[kv_off + idx1] = vs[idx1];
    }
}

// QSA indexer: logical KV slots stay separate from the rotary coordinates.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_qk_mrope_bf16(
    global const ushort* restrict iqk_in,    // [M, 640] (4*128 Q + 128 K)
    global const int*    restrict positions, // [M]
    global const float*  restrict inv_freq,  // [32]
    global const ushort* restrict q_ln_w,    // [128] (1+w)
    global ushort*       restrict iq_out,    // [M, 4, 128]
    global ushort*       restrict raw_k_ring,// [64, 128]
    const int M,
    const float eps,
    global const int* restrict mrope // [M, 3]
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
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        int rope_pos = mrope[(long)m * 3 + lid % 3];
        float angle = (float)rope_pos * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* dst = iq_out + ((long)m * 4 + h) * 128;
    dst[idx0] = f32_to_bf16(y0);
    dst[idx1] = f32_to_bf16(y1);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_indexer_pool_mrope_bf16(
    global const ushort* restrict iqk_in,    // [M, 640]
    global const ushort* restrict raw_k_ring,// [64, 128]
    global const float*  restrict inv_freq,  // [32]
    global const ushort* restrict k_ln_w,    // [128] (1+w)
    global ushort*       restrict k_pool,    // [max_groups, 128]
    global const int*    restrict positions, // [M]
    const int M,
    const float eps,
    global const int* restrict mrope, // [M, 3]
    const int prev_t,
    const int prev_h,
    const int prev_w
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
        // The first group can start before this batch. Its coordinates arrive as scalars.
        int axis = lid % 3;
        int rope_pos = (base_p >= pos0) ? mrope[(long)(base_p - pos0) * 3 + axis]
                                      : (axis == 0 ? prev_t : (axis == 1 ? prev_h : prev_w));
        float angle = (float)rope_pos * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* dst = k_pool + (long)g * 128;
    dst[idx0] = f32_to_bf16(y0);
    dst[idx1] = f32_to_bf16(y1);
}

// =========================================================================
// Fast CUA Vision Kernels: GPU Patchify, 32x32 Dirty-Tile Diff, Sparse ViT
// =========================================================================

// 9. GPU RGB24/RGBX32/BGRX32 -> [N, 1536] BF16 patch pack in exact 2x2 merger order.
//    Bit-exact with CPU vision::build_vision_patches_bf16().
//    fmt: 0 = RGB24 (3 Bpp), 1 = RGBX32 (4 Bpp), 2 = BGRX32 (4 Bpp).
//    Grid: (N, 1, 1), Local: (256, 1, 1) [1 work-item per pixel in 16x16 patch]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_rgb_to_patches_bf16(
    global const uchar* restrict img,
    global ushort*      restrict out_patches, // [N, 1536] BF16
    const int N,
    const int grid_w,
    const int stride_bytes,
    const int fmt
) {
    const int p   = (int)get_group_id(0);
    const int lid = (int)get_local_id(0); // 0..255
    if (p >= N) return;

    const int blocks_w = grid_w >> 1;
    const int mw  = p & 1;
    const int mh  = (p >> 1) & 1;
    const int blk = p >> 2;
    const int bw  = blk % blocks_w;
    const int bh  = blk / blocks_w;
    const int y0  = ((bh << 1) + mh) << 4;
    const int x0  = ((bw << 1) + mw) << 4;

    const int py = lid >> 4;
    const int px = lid & 15;
    const int ch = (fmt == 0) ? 3 : 4;
    const long soff = (long)(y0 + py) * (long)stride_bytes + (long)(x0 + px) * (long)ch;

    const uchar r = (fmt == 2) ? img[soff + 2] : img[soff + 0];
    const uchar g = img[soff + 1];
    const uchar b = (fmt == 2) ? img[soff + 0] : img[soff + 2];

    const float inv255 = 1.0f / 255.0f;
    const ushort br = f32_to_bf16(((float)r * inv255 - 0.5f) * 2.0f);
    const ushort bg = f32_to_bf16(((float)g * inv255 - 0.5f) * 2.0f);
    const ushort bb = f32_to_bf16(((float)b * inv255 - 0.5f) * 2.0f);

    global ushort* dst = out_patches + (long)p * 1536;
    const int pix = (py << 4) + px;
    dst[0 * 256 + pix] = br;
    dst[1 * 256 + pix] = br;
    dst[2 * 256 + pix] = bg;
    dst[3 * 256 + pix] = bg;
    dst[4 * 256 + pix] = bb;
    dst[5 * 256 + pix] = bb;
}

// 10. GPU 32x32 super-patch dirty-tile detector comparing cur_img vs prev_img.
//     Writes tile_dirty[bh * blocks_w + bw] = 1 when L1 RGB sum across 1024 pixels > thresh_l1_sum.
//     Grid: (blocks_w, blocks_h, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_diff_tiles_32x32(
    global const uchar* restrict cur_img,
    global const uchar* restrict prev_img,
    global uchar*       restrict tile_dirty, // [blocks_h * blocks_w]
    const int blocks_w,
    const int blocks_h,
    const int stride_bytes,
    const int fmt,
    const int thresh_l1_sum
) {
    const int bw = (int)get_group_id(0);
    const int bh = (int)get_group_id(1);
    if (bw >= blocks_w || bh >= blocks_h) return;

    const int lid  = (int)get_local_id(0); // 0..255
    const int sg   = lid >> 4;             // 0..15
    const int lane = lid & 15;             // 0..15
    local uint sg_sum[16];

    const int y0 = bh << 5;
    const int x0 = bw << 5;
    const int ch = (fmt == 0) ? 3 : 4;

    uint acc = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pix = lid + (k << 8); // 0..1023
        const int py = pix >> 5;
        const int px = pix & 31;
        const long off = (long)(y0 + py) * (long)stride_bytes + (long)(x0 + px) * (long)ch;
        const int d0 = (int)cur_img[off + 0] - (int)prev_img[off + 0];
        const int d1 = (int)cur_img[off + 1] - (int)prev_img[off + 1];
        const int d2 = (int)cur_img[off + 2] - (int)prev_img[off + 2];
        acc += (uint)(d0 < 0 ? -d0 : d0) + (uint)(d1 < 0 ? -d1 : d1) + (uint)(d2 < 0 ? -d2 : d2);
    }

    acc = sub_group_reduce_add(acc);
    if (lane == 0) sg_sum[sg] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const uint total = sub_group_reduce_add(sg_sum[lane]);
        if (lane == 0) {
            tile_dirty[(long)bh * (long)blocks_w + bw] = (uchar)(total > (uint)thresh_l1_sum ? 1 : 0);
        }
    }
}

// 11. GPU sparse RGB -> [num_tiles * 4, 1536] BF16 patch pack + packed (row<<16|col) coords
//     for selected 32x32 super-patch tile IDs.
//     Grid: (num_tiles * 4, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_rgb_to_sparse_patches_bf16(
    global const uchar* restrict img,
    global const int*   restrict tile_ids,     // [num_tiles] (bh * blocks_w + bw)
    global ushort*      restrict out_patches,  // [num_tiles * 4, 1536] BF16
    global int*         restrict patch_coords, // [num_tiles * 4] (row << 16 | col)
    const int num_tiles,
    const int blocks_w,
    const int stride_bytes,
    const int fmt
) {
    const int p   = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (p >= num_tiles * 4) return;

    const int tile_slot = p >> 2;
    const int mh = (p >> 1) & 1;
    const int mw = p & 1;
    const int tid = tile_ids[tile_slot];
    const int bh = tid / blocks_w;
    const int bw = tid % blocks_w;
    const int row = (bh << 1) + mh;
    const int col = (bw << 1) + mw;
    if (lid == 0) {
        patch_coords[p] = (row << 16) | (col & 0xFFFF);
    }

    const int y0 = row << 4;
    const int x0 = col << 4;
    const int py = lid >> 4;
    const int px = lid & 15;
    const int ch = (fmt == 0) ? 3 : 4;
    const long soff = (long)(y0 + py) * (long)stride_bytes + (long)(x0 + px) * (long)ch;

    const uchar r = (fmt == 2) ? img[soff + 2] : img[soff + 0];
    const uchar g = img[soff + 1];
    const uchar b = (fmt == 2) ? img[soff + 0] : img[soff + 2];

    const float inv255 = 1.0f / 255.0f;
    const ushort br = f32_to_bf16(((float)r * inv255 - 0.5f) * 2.0f);
    const ushort bg = f32_to_bf16(((float)g * inv255 - 0.5f) * 2.0f);
    const ushort bb = f32_to_bf16(((float)b * inv255 - 0.5f) * 2.0f);

    global ushort* dst = out_patches + (long)p * 1536;
    const int pix = (py << 4) + px;
    dst[0 * 256 + pix] = br;
    dst[1 * 256 + pix] = br;
    dst[2 * 256 + pix] = bg;
    dst[3 * 256 + pix] = bg;
    dst[4 * 256 + pix] = bb;
    dst[5 * 256 + pix] = bb;
}

// 12. Sparse bilinear pos_embed add using explicit full-frame patch_coords[p] = (row<<16 | col).
//     Grid: (ceil(D / 128), N, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_pos_embed_add_sparse_bf16(
    global ushort*       restrict hidden,       // [N, D] BF16 (in-place += pos_embed)
    global const ushort* restrict pos_table,    // [side*side, D] BF16
    global const int*    restrict patch_coords, // [N] (row << 16 | col)
    const int N,
    const int D,
    const int grid_h,
    const int grid_w,
    const int side
) {
    const int d = (int)get_global_id(0);
    const int p = (int)get_group_id(1);
    if (d >= D || p >= N) return;

    const int coord = patch_coords[p];
    const int row = coord >> 16;
    const int col = coord & 0xFFFF;

    const float src_h = (grid_h > 1) ? ((float)row * (float)(side - 1) / (float)(grid_h - 1)) : 0.0f;
    const float src_w = (grid_w > 1) ? ((float)col * (float)(side - 1) / (float)(grid_w - 1)) : 0.0f;
    const float fh = floor(src_h);
    const float fw = floor(src_w);
    const float dh = src_h - fh;
    const float dw = src_w - fw;

    const int h0 = clamp((int)fh, 0, side - 1);
    const int h1 = clamp(h0 + 1,  0, side - 1);
    const int w0 = clamp((int)fw, 0, side - 1);
    const int w1 = clamp(w0 + 1,  0, side - 1);

    const float wh0 = 1.0f - dh, wh1 = dh;
    const float ww0 = 1.0f - dw, ww1 = dw;

    const float v00 = bf16_to_f32(pos_table[(long)(h0 * side + w0) * D + d]);
    const float v01 = bf16_to_f32(pos_table[(long)(h0 * side + w1) * D + d]);
    const float v10 = bf16_to_f32(pos_table[(long)(h1 * side + w0) * D + d]);
    const float v11 = bf16_to_f32(pos_table[(long)(h1 * side + w1) * D + d]);

    const float pe = fma(wh0 * ww0, v00, fma(wh0 * ww1, v01, fma(wh1 * ww0, v10, (wh1 * ww1) * v11)));
    const float pe_bf = bf16_to_f32(f32_to_bf16(pe));
    const long off = (long)p * D + d;
    hidden[off] = f32_to_bf16(bf16_to_f32(hidden[off]) + pe_bf);
}

// 13. Sparse Axial 2D RoPE on Q and K + split QKV using explicit patch_coords[p] = (row<<16 | col).
//     Grid: (16, N, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vis_rope_2d_sparse_bf16(
    global const ushort* restrict qkv,          // [N, 3, 16, 72] BF16
    global const float*  restrict inv_freq,     // [18] FP32
    global const int*    restrict patch_coords, // [N] (row << 16 | col)
    global ushort*       restrict q_out,        // [16, N, 96] BF16
    global ushort*       restrict k_out,        // [16, N, 96] BF16
    global ushort*       restrict v_out,        // [16, 96, padded_n] BF16
    const int N,
    const int padded_n
) {
    const int h   = (int)get_group_id(0); // 0..15
    const int p   = (int)get_group_id(1); // 0..N-1
    const int lid = (int)get_local_id(0); // 0..63
    if (p >= N) return;
    const long dst_off = ((long)h * N + p) * 96;
    if (lid >= 36) {
        if (lid < 60) {
            q_out[dst_off + 72 + lid - 36] = 0;
            k_out[dst_off + 72 + lid - 36] = 0;
        }
        return;
    }

    const int coord = patch_coords[p];
    const int row = coord >> 16;
    const int col = coord & 0xFFFF;

    const int pos = (lid < 18) ? row : col;
    const int fi  = (lid < 18) ? lid : (lid - 18);
    const float angle = (float)pos * inv_freq[fi];
    const float cs = cos(angle);
    const float sn = sin(angle);

    const long qkv_base = (long)p * 3456;
    global const ushort* qs = qkv + qkv_base + (long)(0 * 16 + h) * 72;
    global const ushort* ks = qkv + qkv_base + (long)(1 * 16 + h) * 72;
    global const ushort* vs = qkv + qkv_base + (long)(2 * 16 + h) * 72;

    const float q0 = bf16_to_f32(qs[lid]);
    const float q1 = bf16_to_f32(qs[lid + 36]);
    const float k0 = bf16_to_f32(ks[lid]);
    const float k1 = bf16_to_f32(ks[lid + 36]);

    q_out[dst_off + lid]      = f32_to_bf16(fma(q0, cs, -q1 * sn));
    q_out[dst_off + lid + 36] = f32_to_bf16(fma(q1, cs,  q0 * sn));
    k_out[dst_off + lid]      = f32_to_bf16(fma(k0, cs, -k1 * sn));
    k_out[dst_off + lid + 36] = f32_to_bf16(fma(k1, cs,  k0 * sn));
    const long v_head = (long)h * 96 * padded_n;
    v_out[v_head + (long)lid * padded_n + p] = vs[lid];
    v_out[v_head + (long)(lid + 36) * padded_n + p] = vs[lid + 36];
}
