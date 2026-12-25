// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Zero-copy shared-prefix paged KV kernels for Qwen4 INT8 KV (XE_KV_ZEROCOPY_PREFIX=1).
//
// Every physical block holds 1024 token positions for one QSA layer with 5 packed planes:
//   K_cache    : [1024, Hkv, 256] char    at byte offset 0
//   V_cache    : [1024, Hkv, 256] char    at byte offset K_BYTES
//   K_scale    : [1024, Hkv]      float   at byte offset 2 * K_BYTES
//   V_scale    : [1024, Hkv]      float   at byte offset 2 * K_BYTES + KS_BYTES
//   idx_k_pool : [256, 128]       ushort  at byte offset 2 * K_BYTES + 2 * KS_BYTES
// where K_BYTES = 1024 * Hkv * 256 and KS_BYTES = 1024 * Hkv * 4.
//
// Slot IDs for batched multi-slot launches (M <= 32) are packed 8 per ulong into (sid0..sid3),
// avoiding an extra pointer-table build launch or host sync inside recorded command lists.
// For single-slot prefill/decode launches, pass tbl_stride = 0 and slot_blk_ptrs = slot's row.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

inline float pg_bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }
inline ushort pg_f32_to_bf16(float f) {
    uint u = as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (ushort)((u >> 16) | 0x0040u);
    uint bias = 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)((u + bias) >> 16);
}

inline int pg_slot_of(int m, int use_sids, ulong sid0, ulong sid1, ulong sid2, ulong sid3) {
    if (!use_sids) return 0;
    const int q = m >> 3;
    const int s = (m & 7) * 8;
    ulong w = (q == 0) ? sid0 : ((q == 1) ? sid1 : ((q == 2) ? sid2 : sid3));
    return (int)((w >> s) & 0xFFul);
}

#define PG_K_BYTES(HKV)   ((long)1024 * (long)(HKV) * 256L)
#define PG_KS_BYTES(HKV)  ((long)1024 * (long)(HKV) * 4L)
#define PG_V_OFF(HKV)     (PG_K_BYTES(HKV))
#define PG_KS_OFF(HKV)    (2L * PG_K_BYTES(HKV))
#define PG_VS_OFF(HKV)    (2L * PG_K_BYTES(HKV) + PG_KS_BYTES(HKV))
#define PG_POOL_OFF(HKV)  (2L * PG_K_BYTES(HKV) + 2L * PG_KS_BYTES(HKV))

// -------------------------------------------------------------------------
// 1. Paged QKV+Gate split + (1+w) QK-RMSNorm + partial NeoX RoPE (rotary_dim=64)
//    + INT8 KV store. Handles prefill (use_sids=0, arbitrary M), single-slot
//    decode (M=1), and multi-slot batched decode (use_sids=1, M<=32).
//    Grid: (Hq + Hkv, M, 1), Local: (128, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_pg_qkv_rope_store_i8(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,   // [M]
    global const float*  restrict inv_freq,    // [32]
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global const ulong*  restrict blk_tbl,     // [max_slots, max_blocks] base ptrs
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    const int Hq,
    const int Hkv,
    const int max_blocks,
    const int use_sids,
    const ulong sid0, const ulong sid1, const ulong sid2, const ulong sid3,
    const float eps
) {
    const int h    = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[8];
    local float sg_kmax[8];
    local float sg_vmax[8];

    const int pos = positions[m];
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    const int is_q = (h < Hq);
    const int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 512)
                                    : (row + (long)Hq * 512 + (long)hk * 256);

    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float x0 = pg_bf16_to_f32(src[idx0]);
    float x1 = pg_bf16_to_f32(src[idx1]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 256.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    global const ushort* nw = is_q ? q_norm_w : k_norm_w;
    x0 = pg_bf16_to_f32(pg_f32_to_bf16(x0 * inv_r * (1.0f + pg_bf16_to_f32(nw[idx0]))));
    x1 = pg_bf16_to_f32(pg_f32_to_bf16(x1 * inv_r * (1.0f + pg_bf16_to_f32(nw[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        const float angle = (float)pos * inv_freq[lid];
        const float cs = cos(angle);
        const float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }

    if (is_q) {
        global ushort* qd = q_out + ((long)m * Hq + h) * 256;
        qd[idx0] = pg_f32_to_bf16(y0);
        qd[idx1] = pg_f32_to_bf16(y1);
        global const ushort* gs = row + (long)h * 512 + 256;
        global ushort* gd = gate_out + ((long)m * Hq + h) * 256;
        gd[idx0] = gs[idx0];
        gd[idx1] = gs[idx1];
    } else {
        const int slot = pg_slot_of(m, use_sids, sid0, sid1, sid2, sid3);
        const int blk  = pos >> 10;
        const int in_b = pos & 1023;
        global uchar* base = (global uchar*)(ulong)blk_tbl[(long)slot * max_blocks + blk];
        global char*  k_cache = (global char*)(base);
        global char*  v_cache = (global char*)(base + PG_V_OFF(Hkv));
        global float* k_scale = (global float*)(base + PG_KS_OFF(Hkv));
        global float* v_scale = (global float*)(base + PG_VS_OFF(Hkv));

        const long kv_off = ((long)in_b * Hkv + hk) * 256;
        global const ushort* vs = row + (long)Hq * 512 + (long)(Hkv + hk) * 256;
        const float v0 = pg_bf16_to_f32(vs[idx0]);
        const float v1 = pg_bf16_to_f32(vs[idx1]);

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
        const float k_amax = sg_kmax[0];
        const float v_amax = sg_vmax[0];
        const float ks = k_amax / 127.0f;
        const float ki = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
        const float vs_sc = v_amax / 127.0f;
        const float vi = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
        if (lid == 0) {
            k_scale[(long)in_b * Hkv + hk] = ks;
            v_scale[(long)in_b * Hkv + hk] = vs_sc;
        }
        k_cache[kv_off + idx0] = (char)clamp(rint(y0 * ki), -127.0f, 127.0f);
        k_cache[kv_off + idx1] = (char)clamp(rint(y1 * ki), -127.0f, 127.0f);
        v_cache[kv_off + idx0] = (char)clamp(rint(v0 * vi), -127.0f, 127.0f);
        v_cache[kv_off + idx1] = (char)clamp(rint(v1 * vi), -127.0f, 127.0f);
    }
}


__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_pg_qkv_mrope_store_i8(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,   // [M]
    global const int*    restrict mrope_pos,   // [M, 3]
    global const float*  restrict inv_freq,    // [32]
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global const ulong*  restrict blk_tbl,     // [max_slots, max_blocks] base ptrs
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    const int Hq,
    const int Hkv,
    const int max_blocks,
    const int use_sids,
    const ulong sid0, const ulong sid1, const ulong sid2, const ulong sid3,
    const float eps
) {
    const int h    = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[8];
    local float sg_kmax[8];
    local float sg_vmax[8];

    const int pos = positions[m];
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    const int is_q = (h < Hq);
    const int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 512)
                                    : (row + (long)Hq * 512 + (long)hk * 256);

    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float x0 = pg_bf16_to_f32(src[idx0]);
    float x1 = pg_bf16_to_f32(src[idx1]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 256.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    global const ushort* nw = is_q ? q_norm_w : k_norm_w;
    x0 = pg_bf16_to_f32(pg_f32_to_bf16(x0 * inv_r * (1.0f + pg_bf16_to_f32(nw[idx0]))));
    x1 = pg_bf16_to_f32(pg_f32_to_bf16(x1 * inv_r * (1.0f + pg_bf16_to_f32(nw[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        const int dim_idx = lid % 3;
        const int rope_pos = mrope_pos[m * 3 + dim_idx];
        const float angle = (float)rope_pos * inv_freq[lid];
        const float cs = cos(angle);
        const float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }

    if (is_q) {
        global ushort* qd = q_out + ((long)m * Hq + h) * 256;
        qd[idx0] = pg_f32_to_bf16(y0);
        qd[idx1] = pg_f32_to_bf16(y1);
        global const ushort* gs = row + (long)h * 512 + 256;
        global ushort* gd = gate_out + ((long)m * Hq + h) * 256;
        gd[idx0] = gs[idx0];
        gd[idx1] = gs[idx1];
    } else {
        const int slot = pg_slot_of(m, use_sids, sid0, sid1, sid2, sid3);
        const int blk  = pos >> 10;
        const int in_b = pos & 1023;
        global uchar* base = (global uchar*)(ulong)blk_tbl[(long)slot * max_blocks + blk];
        global char*  k_cache = (global char*)(base);
        global char*  v_cache = (global char*)(base + PG_V_OFF(Hkv));
        global float* k_scale = (global float*)(base + PG_KS_OFF(Hkv));
        global float* v_scale = (global float*)(base + PG_VS_OFF(Hkv));

        const long kv_off = ((long)in_b * Hkv + hk) * 256;
        global const ushort* vs = row + (long)Hq * 512 + (long)(Hkv + hk) * 256;
        const float v0 = pg_bf16_to_f32(vs[idx0]);
        const float v1 = pg_bf16_to_f32(vs[idx1]);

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
        const float k_amax = sg_kmax[0];
        const float v_amax = sg_vmax[0];
        const float ks = k_amax / 127.0f;
        const float ki = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
        const float vs_sc = v_amax / 127.0f;
        const float vi = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
        if (lid == 0) {
            k_scale[(long)in_b * Hkv + hk] = ks;
            v_scale[(long)in_b * Hkv + hk] = vs_sc;
        }
        k_cache[kv_off + idx0] = (char)clamp(rint(y0 * ki), -127.0f, 127.0f);
        k_cache[kv_off + idx1] = (char)clamp(rint(y1 * ki), -127.0f, 127.0f);
        v_cache[kv_off + idx0] = (char)clamp(rint(v0 * vi), -127.0f, 127.0f);
        v_cache[kv_off + idx1] = (char)clamp(rint(v1 * vi), -127.0f, 127.0f);
    }
}


// -------------------------------------------------------------------------
// 2. Paged QSA Indexer Pool (prefill: many completed 4-token groups)
//    Grid: (ceil(M / 4), 1, 1), Local: (64, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_pg_idx_pool_groups(
    global const ushort* restrict iqk_in,     // [M, 640]
    global const ushort* restrict raw_k_ring, // [64, 128]
    global const float*  restrict inv_freq,   // [32]
    global const ushort* restrict k_ln_w,     // [128] (1+w)
    global const ulong*  restrict slot_blks,  // [max_blocks]
    global const int*    restrict positions,  // [M]
    const int M,
    const int Hkv,
    const float eps
) {
    const int pos0    = positions[0];
    const int g_start = pos0 >> 2;
    const int g_end   = (pos0 + M) >> 2;
    const int g       = g_start + (int)get_group_id(0);
    if (g >= g_end) return;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];

    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float m0 = 0.0f, m1 = 0.0f;
    const int base_p = g * 4;
    for (int k = 0; k < 4; ++k) {
        const int p = base_p + k;
        global const ushort* src = (p >= pos0)
            ? (iqk_in + (long)(p - pos0) * 640 + 512)
            : (raw_k_ring + (long)(p & 63) * 128);
        m0 += pg_bf16_to_f32(src[idx0]);
        m1 += pg_bf16_to_f32(src[idx1]);
    }
    float x0 = pg_bf16_to_f32(pg_f32_to_bf16(m0 * 0.25f));
    float x1 = pg_bf16_to_f32(pg_f32_to_bf16(m1 * 0.25f));

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    x0 = pg_bf16_to_f32(pg_f32_to_bf16(x0 * inv_r * (1.0f + pg_bf16_to_f32(k_ln_w[idx0]))));
    x1 = pg_bf16_to_f32(pg_f32_to_bf16(x1 * inv_r * (1.0f + pg_bf16_to_f32(k_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        const float angle = (float)base_p * inv_freq[lid];
        const float cs = cos(angle);
        const float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    const int blk = g >> 8;
    const int in_b_g = g & 255;
    global ushort* pool = (global ushort*)((global uchar*)(ulong)slot_blks[blk] + PG_POOL_OFF(Hkv));
    global ushort* dst = pool + (long)in_b_g * 128;
    dst[idx0] = pg_f32_to_bf16(y0);
    dst[idx1] = pg_f32_to_bf16(y1);
}

// -------------------------------------------------------------------------
// 3. Paged QSA Indexer Pool (single/multi-slot decode, 1 token per row)
//    Grid: (1, 1, M), Local: (64, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_pg_idx_pool_m1(
    global const ushort* restrict iqk_in,    // [M, 640]
    global const ulong*  restrict ring_ptrs, // [M] -> raw K ring [64, 128]
    global const float*  restrict inv_freq,  // [32]
    global const ushort* restrict k_ln_w,    // [128]
    global const ulong*  restrict blk_tbl,   // [max_slots, max_blocks]
    global const int*    restrict positions, // [M]
    const int Hkv,
    const int max_blocks,
    const int use_sids,
    const ulong sid0, const ulong sid1, const ulong sid2, const ulong sid3,
    const float eps
) {
    const int m    = (int)get_group_id(2);
    const int pos0 = positions[m];
    const int g    = pos0 >> 2;
    if (((pos0 + 1) >> 2) == g) return;

    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];

    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    global const ushort* ring = (global const ushort*)(ulong)ring_ptrs[m];
    float m0 = 0.0f, m1 = 0.0f;
    const int base_p = g * 4;
    for (int k = 0; k < 4; ++k) {
        const int p = base_p + k;
        global const ushort* src = (p >= pos0)
            ? (iqk_in + (long)m * 640 + 512)
            : (ring + (long)(p & 63) * 128);
        m0 += pg_bf16_to_f32(src[idx0]);
        m1 += pg_bf16_to_f32(src[idx1]);
    }
    float x0 = pg_bf16_to_f32(pg_f32_to_bf16(m0 * 0.25f));
    float x1 = pg_bf16_to_f32(pg_f32_to_bf16(m1 * 0.25f));

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    x0 = pg_bf16_to_f32(pg_f32_to_bf16(x0 * inv_r * (1.0f + pg_bf16_to_f32(k_ln_w[idx0]))));
    x1 = pg_bf16_to_f32(pg_f32_to_bf16(x1 * inv_r * (1.0f + pg_bf16_to_f32(k_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        const float angle = (float)base_p * inv_freq[lid];
        const float cs = cos(angle);
        const float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    const int slot = pg_slot_of(m, use_sids, sid0, sid1, sid2, sid3);
    const int blk = g >> 8;
    const int in_b_g = g & 255;
    global ushort* pool = (global ushort*)((global uchar*)(ulong)blk_tbl[(long)slot * max_blocks + blk] + PG_POOL_OFF(Hkv));
    global ushort* dst = pool + (long)in_b_g * 128;
    dst[idx0] = pg_f32_to_bf16(y0);
    dst[idx1] = pg_f32_to_bf16(y1);
}

// -------------------------------------------------------------------------
// 4. Paged QSA Indexer Score FP32 (single/multi-slot decode & small prefill)
//    Grid: (ceil(score_stride / 16), 1, M), Local: (256, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_pg_idx_score_f32(
    global const ushort* restrict iq_in,      // [M, 4, 128]
    global const ulong*  restrict blk_tbl,    // [max_slots, max_blocks]
    global const int*    restrict positions,  // [M]
    global float*        restrict scores_out, // [M, score_stride]
    const int score_stride,
    const int Hkv,
    const int max_blocks,
    const int use_sids,
    const ulong sid0, const ulong sid1, const ulong sid2, const ulong sid3
) {
    const int g    = (int)get_group_id(0) * 16 + (int)(get_local_id(0) >> 4);
    const int m    = (int)get_group_id(2);
    const int lane = (int)(get_local_id(0) & 15);
    if (g >= score_stride) return;
    const int comp_g = (positions[m] + 1) >> 2;
    if (g >= comp_g) return;

    const int slot = pg_slot_of(m, use_sids, sid0, sid1, sid2, sid3);
    const int blk = g >> 8;
    const int in_b_g = g & 255;
    global const ushort* k_pool = (global const ushort*)((global const uchar*)(ulong)blk_tbl[(long)slot * max_blocks + blk] + PG_POOL_OFF(Hkv));
    const uint4 kp = ((global const uint4*)(k_pool + (long)in_b_g * 128))[lane];
    const float k0 = as_float((kp.x & 0xFFFFu) << 16), k1 = as_float(kp.x & 0xFFFF0000u);
    const float k2 = as_float((kp.y & 0xFFFFu) << 16), k3 = as_float(kp.y & 0xFFFF0000u);
    const float k4 = as_float((kp.z & 0xFFFFu) << 16), k5 = as_float(kp.z & 0xFFFF0000u);
    const float k6 = as_float((kp.w & 0xFFFFu) << 16), k7 = as_float(kp.w & 0xFFFF0000u);
    global const uint4* qv = (global const uint4*)(iq_in + (long)m * 512);
    #define PG_IDX_DOT8(QROW, OUT) { \
        const uint4 qp = qv[(QROW) * 16 + lane]; \
        float a = 0.0f; \
        a = fma(as_float((qp.x & 0xFFFFu) << 16), k0, a); \
        a = fma(as_float(qp.x & 0xFFFF0000u),     k1, a); \
        a = fma(as_float((qp.y & 0xFFFFu) << 16), k2, a); \
        a = fma(as_float(qp.y & 0xFFFF0000u),     k3, a); \
        a = fma(as_float((qp.z & 0xFFFFu) << 16), k4, a); \
        a = fma(as_float(qp.z & 0xFFFF0000u),     k5, a); \
        a = fma(as_float((qp.w & 0xFFFFu) << 16), k6, a); \
        a = fma(as_float(qp.w & 0xFFFF0000u),     k7, a); \
        OUT = a; \
    }
    float d0, d1, d2, d3;
    PG_IDX_DOT8(0, d0); PG_IDX_DOT8(1, d1); PG_IDX_DOT8(2, d2); PG_IDX_DOT8(3, d3);
    #undef PG_IDX_DOT8
    d0 = fmax(0.0f, sub_group_reduce_add(d0));
    d1 = fmax(0.0f, sub_group_reduce_add(d1));
    d2 = fmax(0.0f, sub_group_reduce_add(d2));
    d3 = fmax(0.0f, sub_group_reduce_add(d3));
    if (lane == 0) {
        scores_out[(long)m * score_stride + g] = (d0 + d1 + d2 + d3) * 0.08838834764831845f;
    }
}

// -------------------------------------------------------------------------
// 5. Paged QSA Indexer Score XMX BF16 (prefill, M > 16)
//    Exact same DPAS matrix-mad order as qwen4_qsa_indexer_score_xmx_bf16.
//    Grid: (ceil(score_stride / 64), ceil(M / 16), 1), Local: (128, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_pg_idx_score_xmx(
    global const ushort* restrict iq_in,      // [M, 4, 128] BF16
    global const ulong*  restrict slot_blks,  // [max_blocks]
    global const int*    restrict positions,  // [M]
    global float*        restrict scores_out, // [M, score_stride] FP32
    const int M,
    const int score_stride,
    const int Hkv
) {
    const int g_wg = (int)get_group_id(0) * 64;
    const int m_wg = (int)get_group_id(1) * 16;
    const int sg   = (int)get_local_id(0) >> 4;
    const int lane = (int)get_local_id(0) & 15;
    const int m    = m_wg + lane;
    const int g0   = g_wg + sg * 8;

    int comp = 0;
    if (m < M) comp = (positions[m] + 1) >> 2;
    const int max_cg = sub_group_reduce_max(comp);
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
        // All 8 consecutive groups g0..g0+7 belong to the same 256-group block (g0 is 8-aligned).
        const int blk = g0 >> 8;
        const int in_b_g0 = g0 & 255;
        global const ushort* k_pool = (global const ushort*)((global const uchar*)(ulong)slot_blks[blk] + PG_POOL_OFF(Hkv));
        for (int t = 0; t < 4; ++t) {
            ushort raw[16];
            if (in_b_g0 + 8 <= 256 && g0 + 8 <= score_stride) {
                intel_sub_group_2d_block_read_16b_8r16x2c(
                    (global void*)k_pool, 128 * 2, 256, 128 * 2, (int2)(t * 32, in_b_g0), raw);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int g = g0 + r;
                    if (g < score_stride) {
                        global const ushort* kp = (global const ushort*)((global const uchar*)(ulong)slot_blks[g >> 8] + PG_POOL_OFF(Hkv));
                        raw[r]     = kp[(long)(g & 255) * 128 + t * 32 + lane];
                        raw[8 + r] = kp[(long)(g & 255) * 128 + t * 32 + 16 + lane];
                    } else {
                        raw[r] = (ushort)0;
                        raw[8 + r] = (ushort)0;
                    }
                }
            }
            const short8 ka = as_short8(vload8(0, &raw[0]));
            const short8 kb = as_short8(vload8(0, &raw[8]));
            const int kh = t * 2;
            int8 h0 = (int8)(0), h1 = (int8)(0), h2 = (int8)(0), h3 = (int8)(0);
            if (m < M) {
                h0 = as_int8(vload8(kh, q0p));
                h1 = as_int8(vload8(kh, q1p));
                h2 = as_int8(vload8(kh, q2p));
                h3 = as_int8(vload8(kh, q3p));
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
                const int g = g0 + r;
                if (g < comp && g < score_stride) {
                    scores_out[(long)m * score_stride + g] = sum[r] * inv_s;
                }
            }
        }
    }
}

// -------------------------------------------------------------------------
// 6. Paged Dense GQA INT8-KV Attention Stage 1 (D=256, pos < 2048).
//    Exact same arithmetic & reduction order as qwen4_ms_attn_gqa_i8_d256_s1.
//    Grid: (num_splits, Hkv, M), Local: (gqa * 16, 1, 1)
// -------------------------------------------------------------------------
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
kernel void qwen4_pg_attn_gqa_i8_d256_s1(
    global const ushort* restrict q_in,      // [M, Hq, D] BF16
    global const ulong*  restrict blk_tbl,   // [max_slots, max_blocks]
    global const int*    restrict positions, // [M]
    global float*        restrict mid_o,     // [M, Hq, num_splits, D] FP32
    global float*        restrict mid_ml,    // [M, Hq, num_splits, 2] FP32
    global ushort*       restrict out_direct,// [M, Hq, D] BF16 (num_splits == 1)
    const int Hq,
    const int Hkv,
    const int D,
    const int num_splits,
    const int max_blocks,
    const int use_sids,
    const ulong sid0, const ulong sid1, const ulong sid2, const ulong sid3,
    const float scale
) {
    const int sp   = (int)get_group_id(0);
    const int hkv  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    const int hq   = hkv * G + sg;

    const int slot = pg_slot_of(m, use_sids, sid0, sid1, sid2, sid3);
    global const ulong* row_blks = blk_tbl + (long)slot * max_blocks;

    const int pos = positions[m];
    int row_splits = (pos < 16) ? 1 : ((pos < 128) ? 4 : ((pos < 2048) ? 16 :
                     ((pos < 8192) ? 16 : ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128)))));
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = -1e30f;
            mid_ml[base_ml + 1] = 0.0f;
        }
        return;
    }
    const int t_end = pos + 1;
    const int chunk = (t_end + row_splits - 1) / row_splits;
    const int s0 = sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > t_end) s1 = t_end;

    float8 qv[2];
    float8 ov[2];
    global const uint4* qptr = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);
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
    const long v_off = PG_V_OFF(Hkv);
    const long ks_off = PG_KS_OFF(Hkv);
    const long vs_off = PG_VS_OFF(Hkv);

    for (int t = s0; t < s1; ++t) {
        global const uchar* base = (global const uchar*)(ulong)row_blks[t >> 10];
        const long in_b = (long)(t & 1023) * Hkv + hkv;
        global const uint* kbase = (global const uint*)(base + in_b * 256);
        global const uint* vbase = (global const uint*)(base + v_off + in_b * 256);
        const char8 k0_c = q4_i8_char8_from_br2(intel_sub_group_block_read2(kbase), lane);
        const char8 k1_c = q4_i8_char8_from_br2(intel_sub_group_block_read2(kbase + 32), lane);
        const char8 v0_c = q4_i8_char8_from_br2(intel_sub_group_block_read2(vbase), lane);
        const char8 v1_c = q4_i8_char8_from_br2(intel_sub_group_block_read2(vbase + 32), lane);
        const float ks = ((global const float*)(base + ks_off))[in_b];
        const float vs = ((global const float*)(base + vs_off))[in_b];
        const float8 kf0 = convert_float8(k0_c);
        const float8 kf1 = convert_float8(k1_c);
        float dot = 0.0f;
        dot = fma(qv[0].s0, kf0.s0, dot); dot = fma(qv[0].s1, kf0.s1, dot);
        dot = fma(qv[0].s2, kf0.s2, dot); dot = fma(qv[0].s3, kf0.s3, dot);
        dot = fma(qv[0].s4, kf0.s4, dot); dot = fma(qv[0].s5, kf0.s5, dot);
        dot = fma(qv[0].s6, kf0.s6, dot); dot = fma(qv[0].s7, kf0.s7, dot);
        dot = fma(qv[1].s0, kf1.s0, dot); dot = fma(qv[1].s1, kf1.s1, dot);
        dot = fma(qv[1].s2, kf1.s2, dot); dot = fma(qv[1].s3, kf1.s3, dot);
        dot = fma(qv[1].s4, kf1.s4, dot); dot = fma(qv[1].s5, kf1.s5, dot);
        dot = fma(qv[1].s6, kf1.s6, dot); dot = fma(qv[1].s7, kf1.s7, dot);
        const float sc = sub_group_reduce_add(dot) * ks;
        const float new_m = fmax(m_max, sc);
        const float alpha = native_exp2((m_max - new_m) * LOG2E);
        const float beta  = native_exp2((sc - new_m) * LOG2E);
        const float pv = beta * vs;
        ov[0] = fma(convert_float8(v0_c), (float8)(pv), ov[0] * alpha);
        ov[1] = fma(convert_float8(v1_c), (float8)(pv), ov[1] * alpha);
        l_sum = fma(l_sum, alpha, beta);
        m_max = new_m;
    }

    if (num_splits == 1) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            const float8 r = ov[v] * inv_l;
            uint4 pk;
            pk.x = (uint)pg_f32_to_bf16(r.s0) | ((uint)pg_f32_to_bf16(r.s1) << 16);
            pk.y = (uint)pg_f32_to_bf16(r.s2) | ((uint)pg_f32_to_bf16(r.s3) << 16);
            pk.z = (uint)pg_f32_to_bf16(r.s4) | ((uint)pg_f32_to_bf16(r.s5) << 16);
            pk.w = (uint)pg_f32_to_bf16(r.s6) | ((uint)pg_f32_to_bf16(r.s7) << 16);
            dst[v * 16 + lane] = pk;
        }
    } else {
        const long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            vstore8(ov[v], 0, mid_o + base_o + (v * 16 + lane) * 8);
        }
        if (lane == 0) {
            const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = m_max;
            mid_ml[base_ml + 1] = l_sum;
        }
    }
}

// -------------------------------------------------------------------------
// 7. Paged QSA Sparse FlashAttention Stage 1, INT8 KV (ndiff = 0 with
//    qwen4_ms_qsa_sparse_s1_i8: identical double-buffered 8-token staging,
//    FMA order, and native_exp2 online softmax).
//    Grid: (Hkv, num_splits, M), Local: (128, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_pg_qsa_sparse_s1_i8(
    global const ushort* restrict Q,          // [M, Hq, 256]
    global const ulong*  restrict blk_tbl,    // [max_slots, max_blocks]
    global const int*    restrict sel_groups, // [M, 512]
    global const int*    restrict positions,  // [M]
    global float*        restrict Mid_o,      // [M, Hq, num_splits, 256]
    global float*        restrict Mid_ml,     // [M, Hq, num_splits, 2]
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale,
    const int head_base,
    const int max_blocks,
    const int use_sids,
    const ulong sid0, const ulong sid1, const ulong sid2, const ulong sid3
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int gqa  = Hq / Hkv;
    const int hq   = hkv * gqa + min(head_base + sg, gqa - 1);

    const int slot = pg_slot_of(m, use_sids, sid0, sid1, sid2, sid3);
    global const ulong* row_blks = blk_tbl + (long)slot * max_blocks;
    const long v_off  = PG_V_OFF(Hkv);
    const long ks_off = PG_KS_OFF(Hkv);
    const long vs_off = PG_VS_OFF(Hkv);

    local uint  k_slm[2][8][64];
    local uint  v_slm[2][8][64];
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

    #define PG_SP_FIND(OUT_NTOK, MY_TP) { \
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
    #define PG_SP_ISSUE(MY_TP) \
        const int _tk = max(MY_TP, 0); \
        global const uchar* _base = (global const uchar*)(ulong)row_blks[_tk >> 10]; \
        const long _so = (long)(_tk & 1023) * Hkv + hkv; \
        const uint4 k_in = intel_sub_group_block_read4((global const uint*)(_base + _so * 256)); \
        const uint4 v_in = intel_sub_group_block_read4((global const uint*)(_base + v_off + _so * 256)); \
        const float ks_in = ((global const float*)(_base + ks_off))[_so]; \
        const float vs_in = ((global const float*)(_base + vs_off))[_so];
    #define PG_SP_STAGE(BUF, MY_TP) \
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
        PG_SP_FIND(cur_ntok, tp)
        PG_SP_ISSUE(tp)
        PG_SP_STAGE(0, tp)
    }

    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        int nxt_tp = -1;
        PG_SP_FIND(nxt_ntok, nxt_tp)
        PG_SP_ISSUE(nxt_tp)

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
        PG_SP_STAGE(nxt_buf, nxt_tp)
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    #undef PG_SP_FIND
    #undef PG_SP_ISSUE
    #undef PG_SP_STAGE

    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
    vstore8(ov[0], 0, Mid_o + mo + lane * 8);
    vstore8(ov[1], 0, Mid_o + mo + 128 + lane * 8);
    if (lane == 0) {
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
        Mid_ml[ml + 0] = m_max;
        Mid_ml[ml + 1] = l_sum;
    }
}

// -------------------------------------------------------------------------
// 8. Paged QSA XMX Prefill (sparse & dense, INT8 KV, D=256).
//    Same 8-query x 8-head DPAS tiling and exact FP32 online softmax as
//    qwen4_qsa_xmx_prefill_v2_i8, with per-token block-table indirection.
//    Grid: (ceil(M / 8), Hkv, 1), Local: (256, 1, 1)
// -------------------------------------------------------------------------
#define PG_QSA3_KT 2048
#define PG_QSA3_VT 2048
#define PG_QSA3_XT 2048

inline int pg_qsa3_tile_token(int j, int lane, int is_sparse, int k_end, int n_main, int tail_min, int tail_span) {
    if (!is_sparse) { const int t = j * 16 + lane; return (t < k_end) ? t : -1; }
    if (j == n_main) return (lane < tail_span) ? (tail_min + lane) : -1;
    return -1;
}
inline uint pg_qsa3_tile_mask(int j, int tok, int is_sparse, int8 pr, int pos_min) {
    if (!is_sparse) {
        if (j * 16 + 15 <= pos_min) return 0xFFu;
        if (tok < 0) return 0u;
        return (uint)(tok <= pr.s0)        | ((uint)(tok <= pr.s1) << 1) | ((uint)(tok <= pr.s2) << 2) |
               ((uint)(tok <= pr.s3) << 3) | ((uint)(tok <= pr.s4) << 4) | ((uint)(tok <= pr.s5) << 5) |
               ((uint)(tok <= pr.s6) << 6) | ((uint)(tok <= pr.s7) << 7);
    }
    if (tok < 0) return 0u;
    // Tail tile: row r sees only the tokens of its own unfinished group, ((p_r + 1) >> 2) * 4 .. p_r.
    uint am = 0u;
    #define PG_QSA3_TAIL_BIT(R) { \
        const int _q3ts = ((pr.s##R + 1) >> 2) * 4; \
        if (pr.s##R >= 0 && tok >= _q3ts && tok <= pr.s##R) am |= (1u << (R)); \
    }
    PG_QSA3_TAIL_BIT(0) PG_QSA3_TAIL_BIT(1) PG_QSA3_TAIL_BIT(2) PG_QSA3_TAIL_BIT(3)
    PG_QSA3_TAIL_BIT(4) PG_QSA3_TAIL_BIT(5) PG_QSA3_TAIL_BIT(6) PG_QSA3_TAIL_BIT(7)
    #undef PG_QSA3_TAIL_BIT
    return am;
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_pg_qsa_xmx_prefill_v2_i8(
    global const ushort* restrict q_in,       // [M, Hq, 256]
    global const ulong*  restrict slot_blks,  // [max_blocks]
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
    const int head_base
) {
    local uint  k_slm[2 * PG_QSA3_KT] __attribute__((aligned(64)));
    local uint  v_slm[2 * PG_QSA3_VT] __attribute__((aligned(64)));
    local float x_slm[2 * PG_QSA3_XT] __attribute__((aligned(64)));
    local float sc_slm[128]           __attribute__((aligned(64)));

    const int tid  = (int)get_group_id(0);
    const int hk   = (int)get_group_id(1);
    const int sg   = (int)get_local_id(0) >> 4;   // 0..15
    const int lane = (int)get_local_id(0) & 15;
    const int m0   = tid * 8;
    const int q_cnt = min(8, M - m0);
    if (q_cnt <= 0) return;
    const int gqa  = Hq / Hkv;
    const int hloc = head_base + (sg >> 1);
    const int dh   = sg & 1;
    const int hvalid = (hloc < gqa);
    const int hq   = hk * gqa + min(hloc, gqa - 1);
    const int vh   = sg >> 3;
    const int vp   = sg & 7;
    const float LOG2E = 1.4426950408889634f;
    const long v_off  = PG_V_OFF(Hkv);
    const long ks_off = PG_KS_OFF(Hkv);
    const long vs_off = PG_VS_OFF(Hkv);

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last  = sub_group_broadcast(pos_l, q_cnt - 1);
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << (uint)q_cnt) & 0xFFu;

    // Q (8 rows x this SG's D-half) as 8 DPAS A operands: qKK.sR = bf16(Q[R][128*dh + 16*KK + lane] * scale).
    short8 qa0 = (short8)(0), qa1 = (short8)(0), qa2 = (short8)(0), qa3 = (short8)(0);
    short8 qa4 = (short8)(0), qa5 = (short8)(0), qa6 = (short8)(0), qa7 = (short8)(0);
    if (hvalid) {
        #define PG3_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _q3v = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128); \
            qa0.s##R = (short)pg_f32_to_bf16(pg_bf16_to_f32(_q3v.s0) * scale); \
            qa1.s##R = (short)pg_f32_to_bf16(pg_bf16_to_f32(_q3v.s1) * scale); \
            qa2.s##R = (short)pg_f32_to_bf16(pg_bf16_to_f32(_q3v.s2) * scale); \
            qa3.s##R = (short)pg_f32_to_bf16(pg_bf16_to_f32(_q3v.s3) * scale); \
            qa4.s##R = (short)pg_f32_to_bf16(pg_bf16_to_f32(_q3v.s4) * scale); \
            qa5.s##R = (short)pg_f32_to_bf16(pg_bf16_to_f32(_q3v.s5) * scale); \
            qa6.s##R = (short)pg_f32_to_bf16(pg_bf16_to_f32(_q3v.s6) * scale); \
            qa7.s##R = (short)pg_f32_to_bf16(pg_bf16_to_f32(_q3v.s7) * scale); \
        }
        PG3_LOAD_Q_ROW(0) PG3_LOAD_Q_ROW(1) PG3_LOAD_Q_ROW(2) PG3_LOAD_Q_ROW(3)
        PG3_LOAD_Q_ROW(4) PG3_LOAD_Q_ROW(5) PG3_LOAD_Q_ROW(6) PG3_LOAD_Q_ROW(7)
        #undef PG3_LOAD_Q_ROW
    }

    const int n_union = is_sparse ? union_cnt[tid] : 0;
    global const int*   ug = union_g    + (long)tid * 4096;
    global const uchar* um = union_mask + (long)tid * 4096;
    int k_end = pos_last + 1;
    int n_main = 0, tail_min = 0, tail_span = 0, n_tiles = 0;
    if (!is_sparse) {
        n_tiles = (k_end + 15) >> 4;
    } else {
        n_main    = (n_union + 3) >> 2;
        tail_min  = ((pr.s0 + 1) >> 2) * 4;
        tail_span = min(pos_last - tail_min + 1, 16);
        n_tiles   = n_main + ((tail_span > 0) ? 1 : 0);
    }

    uint4 kr8 = (uint4)(0u);
    uint2 va8 = (uint2)(0u), vb8 = (uint2)(0u);

    #define PG3_LOAD_K(TL) { \
        const int _tk = max((TL), 0); \
        global const uchar* _b = (global const uchar*)(ulong)slot_blks[_tk >> 10]; \
        global const uchar* _kc = _b + ((long)(_tk & 1023) * Hkv + hk) * 256 + sg * 16; \
        kr8 = vload4(0, (global const uint*)_kc); \
    }
    #define PG3_LOAD_V(TL) { \
        const int _ta = max(sub_group_broadcast((TL), 2 * vp), 0); \
        const int _tb = max(sub_group_broadcast((TL), 2 * vp + 1), 0); \
        global const uchar* _ba = (global const uchar*)(ulong)slot_blks[_ta >> 10]; \
        global const uchar* _bb = (global const uchar*)(ulong)slot_blks[_tb >> 10]; \
        global const uchar* _vca = _ba + v_off + ((long)(_ta & 1023) * Hkv + hk) * 256 + vh * 128; \
        global const uchar* _vcb = _bb + v_off + ((long)(_tb & 1023) * Hkv + hk) * 256 + vh * 128; \
        va8 = as_uint2(intel_sub_group_block_read_uc8(_vca)); \
        vb8 = as_uint2(intel_sub_group_block_read_uc8(_vcb)); \
    }
    #define PG3_STORE_K(B) { \
        local uint* _ks = k_slm + (B) * PG_QSA3_KT + sg * 128; \
        const ushort8 _lo = intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(kr8.lo))); \
        const ushort8 _hi = intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(kr8.hi))); \
        intel_sub_group_block_write4(_ks,      as_uint4(_lo)); \
        intel_sub_group_block_write4(_ks + 64, as_uint4(_hi)); \
    }
    #define PG3_STORE_V(B) { \
        local uint* _vs = v_slm + (B) * PG_QSA3_VT + vh * 1024 + vp * 16; \
        const ushort4 _a0 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(va8.s0))); \
        const ushort4 _a1 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(va8.s1))); \
        const ushort4 _b0 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(vb8.s0))); \
        const ushort4 _b1 = intel_convert_bfloat164_as_ushort4(convert_float4(as_char4(vb8.s1))); \
        const ushort8 _qa = (ushort8)(_a0, _a1); \
        const ushort8 _qb = (ushort8)(_b0, _b1); \
        intel_sub_group_block_write(_vs +   0, as_uint((ushort2)(_qa.s0, _qb.s0))); \
        intel_sub_group_block_write(_vs + 128, as_uint((ushort2)(_qa.s1, _qb.s1))); \
        intel_sub_group_block_write(_vs + 256, as_uint((ushort2)(_qa.s2, _qb.s2))); \
        intel_sub_group_block_write(_vs + 384, as_uint((ushort2)(_qa.s3, _qb.s3))); \
        intel_sub_group_block_write(_vs + 512, as_uint((ushort2)(_qa.s4, _qb.s4))); \
        intel_sub_group_block_write(_vs + 640, as_uint((ushort2)(_qa.s5, _qb.s5))); \
        intel_sub_group_block_write(_vs + 768, as_uint((ushort2)(_qa.s6, _qb.s6))); \
        intel_sub_group_block_write(_vs + 896, as_uint((ushort2)(_qa.s7, _qb.s7))); \
    }
    #define PG3_SCALE(OFF, TL) (((TL) >= 0) ? ((global const float*)((global const uchar*)(ulong)slot_blks[(TL) >> 10] + (OFF)))[(long)((TL) & 1023) * Hkv + hk] : 0.0f)

    uint gw = 0u, gw_nxt = 0u;
    uchar mw = 0, mw_nxt = 0;
    if (is_sparse && n_union > 0) {
        gw_nxt = intel_sub_group_block_read((global const uint*)ug);
        mw_nxt = intel_sub_group_block_read_uc(um);
    }
    #define PG3_TILE(J, TOK, AM) { \
        const int _j = (J); \
        if (is_sparse && _j < n_main) { \
            if ((_j & 3) == 0) { \
                gw = gw_nxt; mw = mw_nxt; \
                const int _n = _j * 4 + 16; \
                if (_n < n_union) { \
                    gw_nxt = intel_sub_group_block_read((global const uint*)ug + _n); \
                    mw_nxt = intel_sub_group_block_read_uc(um + _n); \
                } \
            } \
            const uint _ix = (uint)(((_j & 3) << 2) + (lane >> 2)); \
            const uint _g  = intel_sub_group_shuffle(gw, _ix); \
            const uint _m  = (uint)intel_sub_group_shuffle(mw, _ix); \
            const int  _ok = (_j * 4 + (lane >> 2)) < n_union; \
            TOK = _ok ? (int)(_g << 2) + (lane & 3) : -1; \
            AM  = _ok ? _m : 0u; \
        } else { \
            TOK = pg_qsa3_tile_token(_j, lane, is_sparse, k_end, n_main, tail_min, tail_span); \
            AM  = pg_qsa3_tile_mask(_j, TOK, is_sparse, pr, pos_min); \
        } \
    }

    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    PG3_TILE(0, t0, am0); PG3_TILE(1, t1, am1); PG3_TILE(2, t2, am2); PG3_TILE(3, t3, am3);
    PG3_LOAD_K(t0); PG3_STORE_K(0);
    PG3_LOAD_K(t1); PG3_STORE_K(1);
    PG3_LOAD_V(t0); PG3_STORE_V(0);
    PG3_LOAD_K(t2);
    PG3_LOAD_V(t1);
    float ks_pend = 0.0f, vs_pend = 0.0f;
    if (sg == 0) {
        sc_slm[0 * 32 + lane] = PG3_SCALE(ks_off, t0);
        sc_slm[1 * 32 + lane] = PG3_SCALE(ks_off, t1);
        ks_pend = PG3_SCALE(ks_off, t2);
    } else if (sg == 1) {
        sc_slm[0 * 32 + 16 + lane] = PG3_SCALE(vs_off, t0);
        sc_slm[1 * 32 + 16 + lane] = PG3_SCALE(vs_off, t1);
        vs_pend = PG3_SCALE(vs_off, t2);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    local const uint* kqp = k_slm + 1024 * dh;
    local const uint* vqp = v_slm + 1024 * dh;
    local uint*       xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * PG_QSA3_KT;
            #define PG3_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(qa##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
            PG3_QK(0) PG3_QK(1) PG3_QK(2) PG3_QK(3) PG3_QK(4) PG3_QK(5) PG3_QK(6) PG3_QK(7)
            #undef PG3_QK
            intel_sub_group_block_write8(xwp + cur * PG_QSA3_XT, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        PG3_STORE_K(cur);
        PG3_STORE_V(cur ^ 1);
        PG3_LOAD_K(t3);
        PG3_LOAD_V(t2);
        {
            const int _ws = ((i + 2) & 3) * 32;
            if (sg == 0) {
                sc_slm[_ws + lane] = ks_pend;
                ks_pend = PG3_SCALE(ks_off, t3);
            } else if (sg == 1) {
                sc_slm[_ws + 16 + lane] = vs_pend;
                vs_pend = PG3_SCALE(vs_off, t3);
            }
        }
        if (hvalid) {
            const int _rs = (i & 3) * 32;
            const float ks0 = as_float(intel_sub_group_block_read((local const uint*)(sc_slm + _rs)));
            const float vs0 = as_float(intel_sub_group_block_read((local const uint*)(sc_slm + _rs + 16)));
            sc += as_float8(intel_sub_group_block_read8(xrp + cur * PG_QSA3_XT));
            sc *= ks0;
            if (is_sparse || sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define PG3_MASK(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                PG3_MASK(0) PG3_MASK(1) PG3_MASK(2) PG3_MASK(3)
                PG3_MASK(4) PG3_MASK(5) PG3_MASK(6) PG3_MASK(7)
                #undef PG3_MASK
            }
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
            const float8 p = native_exp2((sc - m_max) * LOG2E);
            lp += p;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(p * vs0));
            local const uint* vb_ = vqp + cur * PG_QSA3_VT;
            #define PG3_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * N)), o##N);
            PG3_PV(0) PG3_PV(1) PG3_PV(2) PG3_PV(3) PG3_PV(4) PG3_PV(5) PG3_PV(6) PG3_PV(7)
            #undef PG3_PV
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        PG3_TILE(i + 4, t3, am3);
    }
    #undef PG3_SCALE
    #undef PG3_TILE
    #undef PG3_STORE_V
    #undef PG3_STORE_K
    #undef PG3_LOAD_V
    #undef PG3_LOAD_K

    if (hvalid) {
        #define PG3_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _l = sub_group_reduce_add(lp.s##R); \
            const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; \
            intel_sub_group_block_write_us8(out_direct + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128, (ushort8)( \
                pg_f32_to_bf16(o0.s##R * _i), pg_f32_to_bf16(o1.s##R * _i), pg_f32_to_bf16(o2.s##R * _i), pg_f32_to_bf16(o3.s##R * _i), \
                pg_f32_to_bf16(o4.s##R * _i), pg_f32_to_bf16(o5.s##R * _i), pg_f32_to_bf16(o6.s##R * _i), pg_f32_to_bf16(o7.s##R * _i))); \
        }
        PG3_STORE_ROW(0) PG3_STORE_ROW(1) PG3_STORE_ROW(2) PG3_STORE_ROW(3)
        PG3_STORE_ROW(4) PG3_STORE_ROW(5) PG3_STORE_ROW(6) PG3_STORE_ROW(7)
        #undef PG3_STORE_ROW
    }
}
