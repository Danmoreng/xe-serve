// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// @parity-family: dflash_xmx_verify
//
// XeDraft-v2 L2-resident shortlist LM head (H22):
//   12,288 static DPAS-aligned hot rows (12.75 MiB @ H=2048, INT4 g128)
// +  4,096 dynamic prompt/repo LRU ring rows (4.25 MiB @ H=2048, INT4 g128)
// = 16,384 total rows (17.00 MiB weights+scales, fits inside B70 24 MiB L2).
//
// All kernels target Intel Xe2 (Battlemage bmg_g21 & bmg_g31), SIMD16,
// 128-GRF mode, hard 0 B register-spill budget.
//
// Weight layout matches existing q4df_w4 / xe2::dflash::pack_w4:
//   words  : [N_pad/16, K/128, 16, 16] uint32 (8 signed s4 nibbles/dword, lsb first)
//   scales : [N_pad/16, K/128, 16]     float  (per-128-group symmetric scale, amax/7)
// Static and ring buffers are passed separately so concurrent requests can share
// the immutable 12.75 MiB static tier while updating their own 4.25 MiB ring.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// ---------------------------------------------------------------------------
// Inline Xe2 primitives (self-contained; mirrors xe2_common.h / dflash_xmx.cl)
// ---------------------------------------------------------------------------

inline float xd2_bf16_to_f32(const ushort b) {
    return intel_convert_as_bfloat16_float(b);
}

inline int xd2_better(const float av, const int ai, const float bv, const int bi) {
    return (av > bv) | ((av == bv) & (ai < bi));
}

inline void xd2_tk16_half_clean(float* v, int* ix, const int d, const int lane) {
    const float ov = sub_group_shuffle_xor(*v, (uint)d);
    const int   oi = sub_group_shuffle_xor(*ix, (uint)d);
    const int take = ((lane & d) == 0) == xd2_better(ov, oi, *v, *ix);
    *v  = take ? ov : *v;
    *ix = take ? oi : *ix;
}

// Merge sorted descending top-16 list A (held in av/ai) with sorted list B given
// reversed (lane p holds B[15 - p]). Leaves the top 16 in descending (val, -slot) order.
inline void xd2_tk16_merge_rev(float* av, int* ai, const float rv, const int ri, const int lane) {
    const int take = xd2_better(rv, ri, *av, *ai);
    *av = take ? rv : *av;
    *ai = take ? ri : *ai;
    xd2_tk16_half_clean(av, ai, 8, lane);
    xd2_tk16_half_clean(av, ai, 4, lane);
    xd2_tk16_half_clean(av, ai, 2, lane);
    xd2_tk16_half_clean(av, ai, 1, lane);
}

// Unpack two uint32 words holding 16 signed 4-bit nibbles (two's complement [-7, 7])
// into BF16 packed as int8 for intel_sub_group_bf16_bf16_matrix_mad_k16.
// Integers in [-7, 7] are exact in BF16; FP32 group scale applies once per 128-term dot.
inline int8 xd2_w4_b(const uint lo, const uint hi) {
    ushort16 b;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint q = (i < 8 ? lo : hi) >> (4 * (i & 7));
        b[i] = (ushort)(as_uint(convert_float((int)((q & 15u) ^ 8u) - 8)) >> 16);
    }
    return as_int8(b);
}

// ---------------------------------------------------------------------------
// Per-chunk fused top-16 reduction over 8 subgroups (128 channels per WG)
// Tie-breaks strictly on compact slot index BEFORE token ID remapping.
// ---------------------------------------------------------------------------
inline void xd2_head_chunk_top16_row_slice(
    float8 logits,
    local float* tile,   // [8 * 128] float SLM (4 KiB)
    const int m_count,   // valid rows in this 8-row slice (1..8)
    const int row_base,  // 0 for rows [0..7], 8 for rows [8..15]
    const int chunk,
    const int n_chunks,
    const int total_v,
    global float* part_val, // [M_total, n_chunks * 16]
    global int*   part_idx  // [M_total, n_chunks * 16] (compact slot indices)
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col  = chunk * 128 + sg * 16 + lane;

    for (int r = 0; r < m_count; ++r) {
        tile[r * 128 + sg * 16 + lane] = (col < total_v && isfinite(logits[r])) ? logits[r] : -INFINITY;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < m_count) {
        float best = -INFINITY;
        int   idx  = INT_MAX;
        for (int s = 0; s < 8; ++s) {
            float v  = tile[sg * 128 + s * 16 + lane];
            int   id = chunk * 128 + s * 16 + lane;
            // Bitonic sort of 16 lanes in descending (value, -compact_slot) order.
            #pragma unroll
            for (int size = 2; size <= 16; size *= 2) {
                #pragma unroll
                for (int d = size / 2; d; d /= 2) {
                    const float ov = sub_group_shuffle_xor(v, (uint)d);
                    const int   oi = sub_group_shuffle_xor(id, (uint)d);
                    const int want_best = ((lane & d) == 0) ^ ((lane & size) != 0);
                    if (want_best == xd2_better(ov, oi, v, id)) {
                        v  = ov;
                        id = oi;
                    }
                }
            }
            xd2_tk16_merge_rev(
                &best, &idx,
                sub_group_shuffle(v, 15 - lane),
                sub_group_shuffle(id, 15 - lane),
                lane
            );
        }
        const long off = ((long)(row_base + sg) * n_chunks + chunk) * 16 + lane;
        part_val[off] = best;
        part_idx[off] = idx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// ---------------------------------------------------------------------------
// BF16 x INT4 g128 DPAS dot over one 16-row block (8 rows or 16 rows).
// When two == 1, unpacked B registers (b0, b1) are reused across both 8-row tiles.
// ---------------------------------------------------------------------------
inline void xd2_w4_dot_block(
    global const ushort* x,
    global const uint*   words,
    global const float*  scales,
    const int M,
    const int K,
    const int nb_local,
    const int two,
    float8* y0,
    float8* y1
) {
    const int ng    = K >> 7;
    const int pitch = K << 1;
    const int lane  = (int)get_sub_group_local_id();
    const long base = (long)nb_local * ng;

    for (int g = 0; g < ng; ++g) {
        const float scale = scales[(base + g) * 16 + lane];
        float8 c0 = (float8)(0.0f);
        float8 c1 = (float8)(0.0f);
        for (int t = 0; t < 4; ++t) {
            const uint4 w = intel_sub_group_block_read4(words + (base + g) * 256 + t * 64);
            const int8 b0 = xd2_w4_b(w.s0, w.s1);
            const int8 b1 = xd2_w4_b(w.s2, w.s3);
            const int k0 = 128 * g + 32 * t;
            ushort a[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, pitch, M, pitch, (int2)(k0, 0), a);
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, a)), b0, c0);
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(1, a)), b1, c0);
            if (two) {
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, pitch, M, pitch, (int2)(k0, 8), a);
                c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, a)), b0, c1);
                c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(1, a)), b1, c1);
            }
        }
        *y0 = fma(c0, (float8)(scale), *y0);
        if (two) *y1 = fma(c1, (float8)(scale), *y1);
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: xedraft_v2_head_w4_top16_m8
// Split static (12K) + dynamic ring (4K) INT4 g128 shortlist head, M <= 8 rows.
// Requires static_n % 16 == 0, ring_n % 16 == 0, K % 128 == 0.
// Grid: (ceil((static_n + ring_n) / 128), 1, 1), Local: (128, 1, 1).
// Outputs [M, n_chunks * 16] sorted per-chunk top-16 (val, compact_slot_idx).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void muse_xedraft_v2_head_w4_top16_m8(
    global const ushort* restrict x,          // [M, K] BF16
    global const uint*   restrict w_static,   // [static_n/16, K/128, 16, 16] s4
    global const float*  restrict sc_static,  // [static_n/16, K/128, 16] FP32
    global const uint*   restrict w_ring,     // [ring_n/16, K/128, 16, 16] s4
    global const float*  restrict sc_ring,    // [ring_n/16, K/128, 16] FP32
    global float*        restrict part_val,   // [M, n_chunks * 16] FP32
    global int*          restrict part_idx,   // [M, n_chunks * 16] I32 compact slot
    const int M,
    const int static_n,
    const int ring_n,
    const int K
) {
    const int chunk     = (int)get_group_id(0);
    const int n_chunks  = (int)get_num_groups(0);
    const int sg        = (int)get_sub_group_id();
    const int nb        = chunk * 8 + sg;
    const int static_nb = static_n >> 4;
    const int total_v   = static_n + ring_n;

    float8 a = (float8)(0.0f);
    float8 unused = (float8)(0.0f);
    if (nb * 16 < total_v) {
        if (nb < static_nb) {
            xd2_w4_dot_block(x, w_static, sc_static, M, K, nb, 0, &a, &unused);
        } else {
            xd2_w4_dot_block(x, w_ring, sc_ring, M, K, nb - static_nb, 0, &a, &unused);
        }
    }

    local float tile[8 * 128];
    xd2_head_chunk_top16_row_slice(a, tile, M, 0, chunk, n_chunks, total_v, part_val, part_idx);
}

// ---------------------------------------------------------------------------
// Kernel 2: xedraft_v2_head_w4_top16_m16
// Single-pass M = 9..16 (K=15 drafts) split static + dynamic ring INT4 g128 head.
// Unpacks each INT4 weight block ONCE and reuses it across rows [0..7] & [8..15],
// halving both L2/DRAM reads and nibble-unpack ALU versus two m8 launches.
// Grid: (ceil((static_n + ring_n) / 128), 1, 1), Local: (128, 1, 1).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void muse_xedraft_v2_head_w4_top16_m16(
    global const ushort* restrict x,          // [M, K] BF16 (M <= 16)
    global const uint*   restrict w_static,   // [static_n/16, K/128, 16, 16] s4
    global const float*  restrict sc_static,  // [static_n/16, K/128, 16] FP32
    global const uint*   restrict w_ring,     // [ring_n/16, K/128, 16, 16] s4
    global const float*  restrict sc_ring,    // [ring_n/16, K/128, 16] FP32
    global float*        restrict part_val,   // [M, n_chunks * 16] FP32
    global int*          restrict part_idx,   // [M, n_chunks * 16] I32 compact slot
    const int M,
    const int static_n,
    const int ring_n,
    const int K
) {
    const int chunk     = (int)get_group_id(0);
    const int n_chunks  = (int)get_num_groups(0);
    const int sg        = (int)get_sub_group_id();
    const int nb        = chunk * 8 + sg;
    const int static_nb = static_n >> 4;
    const int total_v   = static_n + ring_n;

    float8 a0 = (float8)(0.0f);
    float8 a1 = (float8)(0.0f);
    if (nb * 16 < total_v) {
        if (nb < static_nb) {
            xd2_w4_dot_block(x, w_static, sc_static, M, K, nb, 1, &a0, &a1);
        } else {
            xd2_w4_dot_block(x, w_ring, sc_ring, M, K, nb - static_nb, 1, &a0, &a1);
        }
    }

    local float tile[8 * 128];
    const int m0 = (M < 8) ? M : 8;
    xd2_head_chunk_top16_row_slice(a0, tile, m0, 0, chunk, n_chunks, total_v, part_val, part_idx);
    if (M > 8) {
        xd2_head_chunk_top16_row_slice(a1, tile, M - 8, 8, chunk, n_chunks, total_v, part_val, part_idx);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: xedraft_v2_head_top16_merge_remap
// Stage-2 merge of n_chunks per-chunk sorted top-16 lists + fused remap from
// compact slot indices to vocabulary token IDs (split static/ring ID tables).
// Tie-breaks remain strictly on compact slot index through the full tree merge.
// Grid: (1, M, 1), Local: (256, 1, 1) [16 SGs per output row].
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void muse_xedraft_v2_head_top16_merge_remap(
    global const float* restrict part_val,    // [M, n_chunks * 16]
    global const int*   restrict part_idx,    // [M, n_chunks * 16] (compact slots)
    global const int*   restrict ids_static,  // [static_n] compact -> vocab ID
    global const int*   restrict ids_ring,    // [ring_n]   compact -> vocab ID
    global float*       restrict out_val,     // [M, k_out]
    global int*         restrict out_vocab,   // [M, k_out] remapped vocab IDs
    const int static_n,
    const int n_chunks,
    const int k_out
) {
    local float s_v[8][16];
    local int   s_i[8][16];
    const int lane = (int)get_sub_group_local_id();
    const int sg   = (int)get_sub_group_id();
    const int m    = (int)get_group_id(1);
    global const float* pv = part_val + (long)m * n_chunks * 16 + (15 - lane);
    global const int*   pi = part_idx + (long)m * n_chunks * 16 + (15 - lane);

    float lv = -INFINITY;
    int   li = INT_MAX;
    for (int c0 = sg; c0 < n_chunks; c0 += 16 * 8) {
        float bv[8];
        int   bi[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int c = c0 + 16 * r;
            bv[r] = (c < n_chunks) ? pv[(long)c * 16] : -INFINITY;
            bi[r] = (c < n_chunks) ? pi[(long)c * 16] : INT_MAX;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (xd2_better(sub_group_broadcast(bv[r], 15), sub_group_broadcast(bi[r], 15),
                           sub_group_broadcast(lv, 15), sub_group_broadcast(li, 15))) {
                xd2_tk16_merge_rev(&lv, &li, bv[r], bi[r], lane);
            }
        }
    }

    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            s_v[sg >> 1][lane] = lv;
            s_i[sg >> 1][lane] = li;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            xd2_tk16_merge_rev(&lv, &li, s_v[src][15 - lane], s_i[src][15 - lane], lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sg == 0 && lane < k_out) {
        int vocab_id = 0;
        if (lv > -INFINITY && li != INT_MAX) {
            vocab_id = (li < static_n) ? ids_static[li] : ids_ring[li - static_n];
        }
        out_val[(long)m * k_out + lane]   = lv;
        out_vocab[(long)m * k_out + lane] = vocab_id;
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: xedraft_v2_ring_gather_w4
// Updates dirty rows inside the 4,096-row dynamic prompt/repo INT4 g128 ring
// by requantizing directly from the owning target shard's INT8 VNNI lm_head.
// pairs[2*i] = ring_slot in [0, ring_n), pairs[2*i+1] = vocab_id in [0, V).
// Grid: (n_updates, K / 128, 1), Local: (16, 1, 1).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xedraft_v2_ring_gather_w4(
    global const uint*  restrict w0,       // target shard 0 INT8 VNNI
    global const float* restrict sc0,      // target shard 0 row scales
    global const uint*  restrict w1,       // target shard 1 INT8 VNNI (or == w0)
    global const float* restrict sc1,      // target shard 1 row scales (or == sc0)
    global const int*   restrict pairs,    // [n_updates * 2]: (ring_slot, vocab_id)
    global uint*        restrict dst_w,    // [ring_n/16, K/128, 16, 16] s4
    global float*       restrict dst_sc,   // [ring_n/16, K/128, 16] FP32
    global int*         restrict ids_ring, // [ring_n] ring_slot -> vocab_id
    const int split,
    const int K
) {
    const int i    = (int)get_group_id(0);
    const int g    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();

    const int ring_slot = pairs[2 * i];
    const int id        = pairs[2 * i + 1];
    const int far       = (id >= split);
    const int row       = far ? (id - split) : id;

    global const uint* p = (far ? w1 : w0) + (long)(row >> 4) * K * 4 + (g * 32 + 2 * lane) * 16 + (row & 15);
    const char8 q = as_char8((uint2)(p[0], p[16]));

    int peak = 0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) peak = max(peak, (int)abs((int)q[t]));
    peak = sub_group_reduce_max(peak);

    uint packed = 0u;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int mag = peak ? (14 * abs((int)q[t]) + peak) / (2 * peak) : 0;
        packed |= ((uint)(q[t] < 0 ? -mag : mag) & 15u) << (4 * t);
    }

    const long group = (long)(ring_slot >> 4) * (K >> 7) + g;
    dst_w[group * 256 + lane * 16 + (ring_slot & 15)] = packed;
    if (lane == 0) {
        dst_sc[group * 16 + (ring_slot & 15)] = (peak / 7.0f) * (far ? sc1[row] : sc0[row]);
        if (g == 0) ids_ring[ring_slot] = id;
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: xedraft_v2_other_logit_f32
// Computes the calibrated 1-vector "other" escape bucket logit [M] from a
// single FP32/BF16 prototype vector [K] so SpecAdaptiveBackoff / host verifier
// can detect likely out-of-shortlist tokens without expanding the head.
// Grid: (1, M, 1), Local: (128, 1, 1).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xedraft_v2_other_logit_f32(
    global const ushort* restrict x,           // [M, K] BF16
    global const ushort* restrict other_w,     // [K] BF16 learned escape vector
    global float*        restrict other_logit, // [M] FP32
    const int K
) {
    const int tid = (int)get_local_id(0);
    const int m   = (int)get_group_id(1);
    global const ushort* xr = x + (long)m * K;

    float acc = 0.0f;
    for (int k = tid; k < K; k += 128) {
        acc = fma(xd2_bf16_to_f32(xr[k]), xd2_bf16_to_f32(other_w[k]), acc);
    }
    acc = sub_group_reduce_add(acc);

    local float sg_sum[8];
    if (get_sub_group_local_id() == 0) sg_sum[get_sub_group_id()] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0) {
        float total = sg_sum[0];
        #pragma unroll
        for (int s = 1; s < 8; ++s) total += sg_sum[s];
        other_logit[m] = total;
    }
}
