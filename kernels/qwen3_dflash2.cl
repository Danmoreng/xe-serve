
// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"
// SPDX-License-Identifier: Apache-2.0
// @parity-family: qwen3_hybrid_decode_verify
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
// Native Qwen3 DFlash-2 Block-Diffusion Drafter OpenCL Kernels (ADR-007)
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V
// Matches vLLM DFlash2Qwen3ForCausalLM + DFlash2Speculator exactly.

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}

// 1. Plain RMSNorm (w, NOT 1+w): used for hidden_norm, layer0 input_layernorm, final norm
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_rmsnorm_plain_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global ushort*       restrict out,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];

    global const ushort* xr = x + (long)m * H;
    global ushort* orow = out + (long)m * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    for (int i = lid; i < H; i += 256) {
        orow[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * bf16_to_f32(w[i]));
    }
}

// 2. Fused residual add + plain RMSNorm
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_add_rmsnorm_plain_bf16(
    global ushort*       restrict hidden,
    global const ushort* restrict delta,
    global const ushort* restrict w,
    global ushort*       restrict norm_out,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];

    global ushort* hr = hidden + (long)m * H;
    global const ushort* dr = delta + (long)m * H;
    global ushort* orow = norm_out + (long)m * H;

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
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    for (int i = lid; i < H; i += 256) {
        orow[i] = f32_to_bf16(bf16_to_f32(hr[i]) * inv_rms * bf16_to_f32(w[i]));
    }
}

// 2b. DSpine adjacent-position injection (dspine_config transfer "elementwise_gate") fused into 2, out of place:
//       h_out[m] = bf16(h_in[m] + delta[m] + gate[:] * inj_src[m - 1])   (injection term only when inj != 0, m >= 1)
//     then plain RMSNorm of h_out[m] into norm_out[m]. With inj == 0 and h_in == h_out it gives the bits of
//     dflash2_add_rmsnorm_plain_bf16 (same rounding points, FP_CONTRACT OFF).
//     The host ping-pongs the residual (dspine_layer_bufs in src/dspine_b16.hpp): inj_src is the layer's input
//     buffer, which no launch of the layer writes, so no work-group reads a row another work-group updates.
//     h_in may equal h_out (a work-item reads, then writes, only its own elements); inj_src never equals h_out.
//     Used by the Qwen3.5/3.8 hybrid and the dense Gemma-4 drafters. Grid: (B, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_add_rmsnorm_inj_bf16(
    global const ushort*          h_in,     // [B, H] residual read
    global const ushort* restrict delta,    // [B, H]
    global ushort*                h_out,    // [B, H] residual written (may be h_in)
    global const ushort*          inj_src,  // [B, H] layer input (never h_out)
    global const ushort* restrict inj_gate, // [H]
    global const ushort* restrict w,        // [H] (plain w)
    global ushort*       restrict norm_out, // [B, H]
    const int H,
    const float eps,
    const int inj
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];
    const int use_inj = inj && m >= 1;

    global const ushort* hi = h_in + (long)m * H;
    global const ushort* dr = delta + (long)m * H;
    global ushort* ho = h_out + (long)m * H;
    global const ushort* sp = use_inj ? (inj_src + (long)(m - 1) * H) : hi;
    global ushort* orow = norm_out + (long)m * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float t = bf16_to_f32(hi[i]) + bf16_to_f32(dr[i]);
        if (use_inj) t = t + bf16_to_f32(inj_gate[i]) * bf16_to_f32(sp[i]);
        ushort hb = f32_to_bf16(t);
        ho[i] = hb;
        float v = bf16_to_f32(hb);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    for (int i = lid; i < H; i += 256) {
        orow[i] = f32_to_bf16(bf16_to_f32(ho[i]) * inv_rms * bf16_to_f32(w[i]));
    }
}

// 3. Embed block [anchor_tok, mask_tok_id x K] from shared target embed_tokens
//    Grid: (ceil(H / 256), B, 1), Local: (256, 1, 1)
kernel void dflash2_embed_block_bf16(
    global const ushort* restrict embed_tokens, // [V, H]
    global ushort*       restrict out,          // [B, H]
    const int anchor_tok,
    const int mask_tok_id,
    const int H,
    const float emb_scale
) {
    int i = (int)get_global_id(0);
    int b = (int)get_group_id(1);
    if (i >= H) return;
    int tid = (b == 0) ? anchor_tok : mask_tok_id;
    ushort v = embed_tokens[(long)tid * H + i];
    if (emb_scale != 1.0f) {
        v = f32_to_bf16(bf16_to_f32(v) * emb_scale);
    }
    out[(long)b * H + i] = v;
}

// 4. DFlash-2 Grouped Causal Block Conv (taps=2, group_size=16, block_size=B=1+K)
//    Exact match to vLLM qwen3_dflash2.py:_dflash2_grouped_conv_kernel!
//    coeff layout: [B, 2 (side), 2 (taps), G (num_groups)] BF16
//    base  layout: [2 (side), 2 (taps), C] BF16
//    Grid: (ceil(C / 256), B, 1), Local: (256, 1, 1)
kernel void dflash2_grouped_conv_bf16(
    global const ushort* restrict x,     // [B, C]
    global const ushort* restrict coeff, // [B, 2, 2, G]
    global const ushort* restrict base,  // [2, 2, C]
    global ushort*       restrict out,   // [B, C]
    const int B,
    const int C,
    const int group_size,
    const int side // 0 = prepare (pre), 1 = finish (post)
) {
    int c = (int)get_global_id(0);
    int p = (int)get_group_id(1);
    if (c >= C || p >= B) return;

    int G = C / group_size;
    int g = c / group_size;

    long b0_off = ((long)side * 2 + 0) * C + c;
    long d0_off = (((long)p * 2 + side) * 2 + 0) * G + g;
    float c0 = bf16_to_f32(base[b0_off]) + bf16_to_f32(coeff[d0_off]);
    float acc = c0 * bf16_to_f32(x[(long)p * C + c]);

    if (p >= 1) {
        long b1_off = ((long)side * 2 + 1) * C + c;
        long d1_off = (((long)p * 2 + side) * 2 + 1) * G + g;
        float c1 = bf16_to_f32(base[b1_off]) + bf16_to_f32(coeff[d1_off]);
        acc = fma(c1, bf16_to_f32(x[(long)(p - 1) * C + c]), acc);
    }
    out[(long)p * C + c] = f32_to_bf16(acc);
}

// 5. Context KV K-RMSNorm + Full 128-dim NeoX RoPE + Ring Store
//    kv_in layout: [n_ctx, 2 * Hkv * 128] (k[0..Hkv*128-1], v[Hkv*128..2*Hkv*128-1])
//    Grid: (Hkv, n_ctx, 1), Local: (64, 1, 1) [4 subgroups x 16 lanes = 64 pairs]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_ctx_kv_norm_rope_store_bf16(
    global const ushort* restrict kv_in,    // [n_ctx, 2*Hkv*128]
    global const ushort* restrict k_norm_w, // [128] (plain w)
    global const float*  restrict inv_freq, // [64]
    global ushort*       restrict k_cache,  // [ring_cap, Hkv, 128]
    global ushort*       restrict v_cache,  // [ring_cap, Hkv, 128]
    const int pos0,
    const int Hkv,
    const int ring_cap,
    const float eps
) {
    int hk   = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..63
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[4];

    int pos = pos0 + m;
    int slot = pos % ring_cap;
    long row_stride = (long)2 * Hkv * 128;
    global const ushort* row = kv_in + (long)m * row_stride;
    global const ushort* ks = row + (long)hk * 128;
    global const ushort* vs = row + (long)(Hkv + hk) * 128;

    float x0 = bf16_to_f32(ks[lid]);
    float x1 = bf16_to_f32(ks[lid + 64]);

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

    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * bf16_to_f32(k_norm_w[lid])));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * bf16_to_f32(k_norm_w[lid + 64])));

    float angle = (float)pos * inv_freq[lid];
    float cs = cos(angle);
    float sn = sin(angle);
    float y0 = fma(x0, cs, -x1 * sn);
    float y1 = fma(x1, cs,  x0 * sn);

    long dst_off = ((long)slot * Hkv + hk) * 128;
    k_cache[dst_off + lid]      = f32_to_bf16(y0);
    k_cache[dst_off + lid + 64] = f32_to_bf16(y1);
    v_cache[dst_off + lid]      = vs[lid];
    v_cache[dst_off + lid + 64] = vs[lid + 64];
}

// 8. Tall XMX BF16 GEMM (M up to 128 in 64-row tiles) for fc [n_ctx, 25600] -> [n_ctx, 5120]
//    Each subgroup owns 16 N-cols x 64 M-rows (4 M-tiles of 16 lanes -> 4x weight reuse vs m16!)
//    Grid: (ceil(N / 64), ceil(M / 64), 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_bf16_xmx_m64_bf16(
    global const ushort* restrict A, // [M, K] BF16
    global const ushort* restrict W, // [N, K] BF16
    global ushort*       restrict C, // [M, N] BF16
    const int M, const int N, const int K
) {
    int sg   = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int n0   = ((int)get_group_id(0) * 4 + sg) * 16;
    int m0   = (int)get_group_id(1) * 64;
    if (n0 >= N) return;

    float8 a00 = (float8)(0.0f), a01 = (float8)(0.0f);
    float8 a10 = (float8)(0.0f), a11 = (float8)(0.0f);
    float8 a20 = (float8)(0.0f), a21 = (float8)(0.0f);
    float8 a30 = (float8)(0.0f), a31 = (float8)(0.0f);

    int rm0 = m0 + lane;
    int rm1 = m0 + 16 + lane;
    int rm2 = m0 + 32 + lane;
    int rm3 = m0 + 48 + lane;

    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort wb[32];
        intel_sub_group_2d_block_read_16b_16r16x2c((global void*)W, K * 2, N, K * 2, (int2)(k0, n0), wb);
        short8 w0 = as_short8(vload8(0, &wb[0]));
        short8 w1 = as_short8(vload8(0, &wb[8]));
        short8 w2 = as_short8(vload8(0, &wb[16]));
        short8 w3 = as_short8(vload8(0, &wb[24]));

        if (rm0 < M) {
            global const uint4* ap = (global const uint4*)(A + (long)rm0 * K + k0);
            int8 x0 = as_int8((uint8)(ap[0], ap[1]));
            int8 x1 = as_int8((uint8)(ap[2], ap[3]));
            a00 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, x0, a00);
            a00 = intel_sub_group_bf16_bf16_matrix_mad_k16(w2, x1, a00);
            a01 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, x0, a01);
            a01 = intel_sub_group_bf16_bf16_matrix_mad_k16(w3, x1, a01);
        }
        if (rm1 < M) {
            global const uint4* ap = (global const uint4*)(A + (long)rm1 * K + k0);
            int8 x0 = as_int8((uint8)(ap[0], ap[1]));
            int8 x1 = as_int8((uint8)(ap[2], ap[3]));
            a10 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, x0, a10);
            a10 = intel_sub_group_bf16_bf16_matrix_mad_k16(w2, x1, a10);
            a11 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, x0, a11);
            a11 = intel_sub_group_bf16_bf16_matrix_mad_k16(w3, x1, a11);
        }
        if (rm2 < M) {
            global const uint4* ap = (global const uint4*)(A + (long)rm2 * K + k0);
            int8 x0 = as_int8((uint8)(ap[0], ap[1]));
            int8 x1 = as_int8((uint8)(ap[2], ap[3]));
            a20 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, x0, a20);
            a20 = intel_sub_group_bf16_bf16_matrix_mad_k16(w2, x1, a20);
            a21 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, x0, a21);
            a21 = intel_sub_group_bf16_bf16_matrix_mad_k16(w3, x1, a21);
        }
        if (rm3 < M) {
            global const uint4* ap = (global const uint4*)(A + (long)rm3 * K + k0);
            int8 x0 = as_int8((uint8)(ap[0], ap[1]));
            int8 x1 = as_int8((uint8)(ap[2], ap[3]));
            a30 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, x0, a30);
            a30 = intel_sub_group_bf16_bf16_matrix_mad_k16(w2, x1, a30);
            a31 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, x0, a31);
            a31 = intel_sub_group_bf16_bf16_matrix_mad_k16(w3, x1, a31);
        }
    }

    if (rm0 < M) {
        global ushort* crow = C + (long)rm0 * N + n0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r     < N) crow[r]     = intel_convert_bfloat16_as_ushort(a00[r]);
            if (n0 + 8 + r < N) crow[8 + r] = intel_convert_bfloat16_as_ushort(a01[r]);
        }
    }
    if (rm1 < M) {
        global ushort* crow = C + (long)rm1 * N + n0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r     < N) crow[r]     = intel_convert_bfloat16_as_ushort(a10[r]);
            if (n0 + 8 + r < N) crow[8 + r] = intel_convert_bfloat16_as_ushort(a11[r]);
        }
    }
    if (rm2 < M) {
        global ushort* crow = C + (long)rm2 * N + n0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r     < N) crow[r]     = intel_convert_bfloat16_as_ushort(a20[r]);
            if (n0 + 8 + r < N) crow[8 + r] = intel_convert_bfloat16_as_ushort(a21[r]);
        }
    }
    if (rm3 < M) {
        global ushort* crow = C + (long)rm3 * N + n0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r     < N) crow[r]     = intel_convert_bfloat16_as_ushort(a30[r]);
            if (n0 + 8 + r < N) crow[8 + r] = intel_convert_bfloat16_as_ushort(a31[r]);
        }
    }
}

// 10. Convert BF16 buffer [N] -> FP32 [N] (for compact C-INT4 draft lm_head -> topk_f32)
kernel void dflash2_bf16_to_f32(
    global const ushort* restrict src,
    global float*        restrict dst,
    const int N
) {
    int i = (int)get_global_id(0);
    if (i >= N) return;
    dst[i] = bf16_to_f32(src[i]);
}

// 11. Remap compact C-INT4 candidate IDs [N] through id_map[V_compact] -> full vocab IDs
kernel void dflash2_remap_ids(
    global int*        restrict ids,
    global const int*  restrict id_map,
    const int N
) {
    int i = (int)get_global_id(0);
    if (i >= N) return;
    ids[i] = id_map[ids[i]];
}

// NemoChonk Nano uses two dynamic, four-tap convolutions per sublayer.
// One work item owns one (row, channel). Round base and dynamic updates
// separately, and never read across a block boundary or from a future row.
kernel void dflash2_grouped_conv4_bf16(
    global const ushort* restrict x,
    global const ushort* restrict coeff,
    global const ushort* restrict base,
    global ushort* restrict out,
    const int width, const int side
) {
    const int c = (int)get_global_id(0);
    const int row = (int)get_group_id(1);
    if (c >= width) return;
    const int groups = width / 16;
    float sum = 0.0f;
    for (int j = 0; j < 4 && j <= (row & 15); ++j) {
        const float input = bf16_to_f32(x[(row - j) * width + c]);
        const float w = bf16_to_f32(base[(4 * side + j) * width + c]);
        const float d = bf16_to_f32(coeff[(8 * row + 4 * side + j) * groups + c / 16]);
        const float term = bf16_to_f32(f32_to_bf16(input * w));
        sum = bf16_to_f32(f32_to_bf16(sum + term));
        sum = bf16_to_f32(f32_to_bf16(fma(input, d, sum)));
    }
    out[row * width + c] = f32_to_bf16(sum);
}

// Tree rows are stored in topological order after the common prefix. Keep
// scores in physical order so the target's stable tie-break still holds.
__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void dflash2_tree_mask_scores(
    global float* restrict scores, global const uint* restrict ancestors,
    const int prefix, const int stride, const int first_row
) {
    const int col = get_local_id(0);
    const int row = get_group_id(1);
    if (prefix + col < stride && !(ancestors[first_row + row] & (1u << col)))
        scores[(size_t)row * stride + prefix + col] = -INFINITY;
}

// For a dense row (also when the batch straddles the sparse cutoff), compact
// the ancestor positions before split-K. Holes would change the reduction order.
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void dflash2_tree_dense_indices(
    global int* restrict indices, global const uint* restrict ancestors,
    const int prefix, const int stride
) {
    const int row = get_group_id(1), col = get_global_id(0);
    uint mask = ancestors[row];
    if (col >= stride || prefix + (int)popcount(mask) > stride) return;
    int pos = col;
    if (col >= prefix) {
        for (int j = prefix; j < col && mask; ++j) mask &= mask - 1;
        pos = mask ? prefix + (int)ctz(mask) : -1;
    }
    indices[(size_t)row * stride + col] = pos;
}
