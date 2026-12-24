// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Zero-copy shared-prefix paged BF16 global KV kernels for Muse Glimmer (XE_MUSE_KV_ZEROCOPY=1).
//
// Each physical block covers 1024 token positions for one global attention layer, packed as:
//   K_cache : [1024, H_kv, 128] ushort (BF16) at element offset 0
//   V_cache : [1024, H_kv, 128] ushort (BF16) at element offset 1024 * H_kv * 128
//
// Single-span calls pass use_arrays=0, pos0, and slot_blk_ptrs=slot's row in blk_tbl.
// Multi-span batched calls pass use_arrays=1, slot_ids[M], pos_ids[M], and full blk_tbl.

#define MPG_SG 16
#define MPG_LOG2E 1.4426950408889634f
#define MPG_BLK_MASK 1023
#define MPG_BLK_SHIFT 10
#define MPGX_KT 1024
#define MPGX_VT 1024

inline float mpg_bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort mpg_f2bf(float f) {
    uint u = as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (ushort)((u >> 16) | 0x0040u);
    uint bias = 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)((u + bias) >> 16);
}
inline float8 mpg_unpack_bf16_8(uint4 pk) {
    float8 r;
    r.s0 = as_float((pk.x & 0xFFFFu) << 16); r.s1 = as_float(pk.x & 0xFFFF0000u);
    r.s2 = as_float((pk.y & 0xFFFFu) << 16); r.s3 = as_float(pk.y & 0xFFFF0000u);
    r.s4 = as_float((pk.z & 0xFFFFu) << 16); r.s5 = as_float(pk.z & 0xFFFF0000u);
    r.s6 = as_float((pk.w & 0xFFFFu) << 16); r.s7 = as_float(pk.w & 0xFFFF0000u);
    return r;
}

// 1. Paged QK-norm + optional RoPE + BF16 KV store (non-fused Q, K_in, V_in).
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MPG_SG)))
kernel void mg_pg_qk_norm_kv_bf16(
    global ushort*       restrict Q,
    const global ushort* restrict K_in,
    const global ushort* restrict V_in,
    const global ulong*  restrict blk_tbl,
    const global int*    restrict slot_ids,
    const global int*    restrict pos_ids,
    const int M, const int H_q, const int H_kv, const int D,
    const int max_blocks, const int use_arrays, const int pos0,
    const int use_rope, const float rope_theta, const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid    = (int)get_local_id(0);
    const int sg     = tid >> 4;
    const int lane   = tid & 15;
    const int half_d = D >> 1;
    const int pos    = use_arrays ? pos_ids[m] : (pos0 + m);
    local float sg_red[4];

    if (h_idx < H_q) {
        global ushort* qr = Q + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mpg_bf2f(qr[i]);
            const float x1 = mpg_bf2f(qr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mpg_bf2f(qr[i]) * inv;
            float x1 = mpg_bf2f(qr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                const float ang = (float)pos * inv_freq;
                const float c = cos(ang), s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s), r1 = fma(x1, c, x0 * s);
                x0 = r0; x1 = r1;
            }
            qr[i]          = mpg_f2bf(x0);
            qr[i + half_d] = mpg_f2bf(x1);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int slot = use_arrays ? slot_ids[m] : 0;
        const int blk  = pos >> MPG_BLK_SHIFT;
        const int off  = pos & MPG_BLK_MASK;
        const ulong base_addr = blk_tbl[(size_t)slot * (size_t)max_blocks + (size_t)blk];
        const size_t v_off_e = 1024UL * (size_t)H_kv * (size_t)D;
        const size_t src_off = ((size_t)m * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const size_t dst_off = ((size_t)off * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const global ushort* kr = K_in + src_off;
        const global ushort* vr = V_in + src_off;
        global ushort* kd = (global ushort*)(uintptr_t)base_addr + dst_off;
        global ushort* vd = (global ushort*)(uintptr_t)base_addr + v_off_e + dst_off;

        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mpg_bf2f(kr[i]);
            const float x1 = mpg_bf2f(kr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps);

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mpg_bf2f(kr[i]) * inv;
            float x1 = mpg_bf2f(kr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                const float ang = (float)pos * inv_freq;
                const float c = cos(ang), s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s), r1 = fma(x1, c, x0 * s);
                x0 = r0; x1 = r1;
            }
            kd[i]          = mpg_f2bf(x0);
            kd[i + half_d] = mpg_f2bf(x1);
            vd[i]          = vr[i];
            vd[i + half_d] = vr[i + half_d];
        }
    }
}

// 2. Paged QK-norm + optional RoPE + BF16 KV store (fused strided QKVG).
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MPG_SG)))
kernel void mg_pg_qk_norm_kv_qkvg_bf16(
    const global ushort* restrict qkvg,
    global ushort*       restrict q_out,
    const global ulong*  restrict blk_tbl,
    const global int*    restrict slot_ids,
    const global int*    restrict pos_ids,
    const int M, const int H_q, const int H_kv, const int D, const int qkvg_stride,
    const int max_blocks, const int use_arrays, const int pos0,
    const int use_rope, const float rope_theta, const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid    = (int)get_local_id(0);
    const int sg     = tid >> 4;
    const int lane   = tid & 15;
    const int half_d = D >> 1;
    const int pos    = use_arrays ? pos_ids[m] : (pos0 + m);
    const size_t row_base = (size_t)m * (size_t)qkvg_stride;
    local float sg_red[4];

    if (h_idx < H_q) {
        const global ushort* qr = qkvg  + row_base + (size_t)h_idx * (size_t)D;
        global ushort*       qd = q_out + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mpg_bf2f(qr[i]);
            const float x1 = mpg_bf2f(qr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mpg_bf2f(qr[i]) * inv;
            float x1 = mpg_bf2f(qr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                const float ang = (float)pos * inv_freq;
                const float c = cos(ang), s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s), r1 = fma(x1, c, x0 * s);
                x0 = r0; x1 = r1;
            }
            qd[i]          = mpg_f2bf(x0);
            qd[i + half_d] = mpg_f2bf(x1);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int slot = use_arrays ? slot_ids[m] : 0;
        const int blk  = pos >> MPG_BLK_SHIFT;
        const int off  = pos & MPG_BLK_MASK;
        const ulong base_addr = blk_tbl[(size_t)slot * (size_t)max_blocks + (size_t)blk];
        const size_t v_off_e = 1024UL * (size_t)H_kv * (size_t)D;
        const size_t dst_off = ((size_t)off * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const global ushort* kr = qkvg + row_base + (size_t)(H_q + h_kv) * (size_t)D;
        const global ushort* vr = qkvg + row_base + (size_t)(H_q + H_kv + h_kv) * (size_t)D;
        global ushort* kd = (global ushort*)(uintptr_t)base_addr + dst_off;
        global ushort* vd = (global ushort*)(uintptr_t)base_addr + v_off_e + dst_off;

        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mpg_bf2f(kr[i]);
            const float x1 = mpg_bf2f(kr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps);

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mpg_bf2f(kr[i]) * inv;
            float x1 = mpg_bf2f(kr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                const float ang = (float)pos * inv_freq;
                const float c = cos(ang), s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s), r1 = fma(x1, c, x0 * s);
                x0 = r0; x1 = r1;
            }
            kd[i]          = mpg_f2bf(x0);
            kd[i + half_d] = mpg_f2bf(x1);
            vd[i]          = vr[i];
            vd[i + half_d] = vr[i + half_d];
        }
    }
}

// 3. Paged Cooperative SLM Split-KV FlashDecoding Stage 1 (BF16 global KV, D=128).
//    0-ULP identical reduction order to mg_gqa_splitkv_s1_bf16_d128 / _batch_bf16_d128.
// Grid: (H_kv, n_splits, M), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MPG_SG)))
kernel void mg_pg_gqa_splitkv_s1_bf16_d128(
    const global ushort* restrict Q,
    const global ulong*  restrict blk_tbl,
    const global int*    restrict slot_ids,
    const global int*    restrict pos_ids,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const int M, const int H_q, const int H_kv,
    const int max_blocks, const int use_arrays, const int pos0,
    const float attn_scale, const int n_splits
) {
    const int hkv = (int)get_group_id(0);
    const int sp  = (int)get_group_id(1);
    const int m   = (int)get_group_id(2);
    if (hkv >= H_kv || sp >= n_splits || m >= M) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = H_q / H_kv;
    const bool q_active = (sg < G);
    const int hq   = hkv * G + sg;

    const int slot_id = use_arrays ? slot_ids[m] : 0;
    const int q_pos   = use_arrays ? pos_ids[m] : (pos0 + m);
    const global ulong* srow = blk_tbl + (size_t)slot_id * (size_t)max_blocks;
    const size_t v_off_e = 1024UL * (size_t)H_kv * 128UL;

    const int t_end    = q_pos + 1;
    const int chunk    = (t_end + n_splits - 1) / n_splits;
    const int sp_start = sp * chunk;
    const int sp_end   = min(t_end, sp_start + chunk);

    float8 ov   = (float8)(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    local uint4 sm_k[16][16];
    local uint4 sm_v[16][16];

    if (sp_start < sp_end) {
        float8 qv = (float8)(0.0f);
        if (q_active) {
            const global uint4* qptr = (const global uint4*)(Q + ((size_t)m * (size_t)H_q + (size_t)hq) * 128ULL);
            qv = mpg_unpack_bf16_8(qptr[lane]) * attn_scale;
        }
        for (int t0 = sp_start; t0 < sp_end; t0 += 16) {
            const int t_ld = t0 + sg;
            if (t_ld < sp_end) {
                const ulong base_addr = srow[t_ld >> MPG_BLK_SHIFT];
                const int in_blk = t_ld & MPG_BLK_MASK;
                const size_t off = ((size_t)in_blk * (size_t)H_kv + (size_t)hkv) * 128ULL;
                const global ushort* kb = (const global ushort*)(uintptr_t)base_addr;
                sm_k[sg][lane] = ((const global uint4*)(kb + off))[lane];
                sm_v[sg][lane] = ((const global uint4*)(kb + v_off_e + off))[lane];
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (q_active) {
                const int valid_t = min(16, sp_end - t0);
                for (int ti = 0; ti < valid_t; ++ti) {
                    const uint4 kp = sm_k[ti][lane];
                    const uint4 vp = sm_v[ti][lane];
                    float dot = 0.0f;
                    dot = fma(qv.s0, as_float((kp.x & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s1, as_float(kp.x & 0xFFFF0000u),      dot);
                    dot = fma(qv.s2, as_float((kp.y & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s3, as_float(kp.y & 0xFFFF0000u),      dot);
                    dot = fma(qv.s4, as_float((kp.z & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s5, as_float(kp.z & 0xFFFF0000u),      dot);
                    dot = fma(qv.s6, as_float((kp.w & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s7, as_float(kp.w & 0xFFFF0000u),      dot);
                    const float sc    = sub_group_reduce_add(dot);
                    const float new_m = fmax(m_max, sc);
                    const float alpha = native_exp2((m_max - new_m) * MPG_LOG2E);
                    const float beta  = native_exp2((sc - new_m) * MPG_LOG2E);
                    const float8 vf   = mpg_unpack_bf16_8(vp);
                    ov    = fma(ov, (float8)(alpha), vf * beta);
                    l_sum = fma(l_sum, alpha, beta);
                    m_max = new_m;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (q_active) {
        const size_t ps_idx = ((size_t)m * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            part_m[ps_idx] = m_max;
            part_l[ps_idx] = l_sum;
        }
        vstore8(ov, 0, part_o + ps_idx * 128ULL + (size_t)lane * 8ULL);
    }
}

// 4. Paged Xe2 XMX DPAS Causal GQA Prefill (D=128, BF16 global KV, up to 16:1 GQA).
//    One uniform 64-bit block-pointer lookup per 16-token KV tile (since 1024 % 16 == 0).
// Grid: (ceil(M / 8), H_kv, 1), Local: (256, 1, 1)
inline int mpgx_tile_pos(const int J, const int lane, const int k_end) {
    const int k_pos = J * 16 + lane;
    return (k_pos < k_end) ? k_pos : -1;
}

inline uint mpgx_tile_mask(const int J, const int lane, const int k_end,
                           const int pos_first, const int q_cnt) {
    const int t0 = J * 16;
    const int k_pos = t0 + lane;
    if (k_pos >= k_end) return 0u;
    if (t0 + 15 <= pos_first) return 0xFFu;
    uint mask = 0u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const bool ok = (r < q_cnt) && (k_pos <= pos_first + r);
        mask |= ((uint)ok << r);
    }
    return mask;
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MPG_SG)))
kernel void mg_pg_gqa_prefill_xmx_d128(
    const global ushort* restrict Q,
    const global ulong*  restrict slot_blk_ptrs,
    global ushort*       restrict O,
    const int M, const int H_q, const int H_kv,
    const int pos0, const float attn_scale
) {
    local uint k_slm[2 * MPGX_KT] __attribute__((aligned(64)));
    local uint v_slm[2 * MPGX_VT] __attribute__((aligned(64)));

    const int wg_q  = (int)get_num_groups(0) - 1 - (int)get_group_id(0);
    const int hk    = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int gqa_n = H_q / H_kv;
    const int hvalid = (sg < gqa_n);
    const int hq    = hk * gqa_n + sg;
    const int m0    = wg_q * 8;
    if (m0 >= M || hk >= H_kv) return;
    const int q_cnt = min(8, M - m0);
    const ulong kv_tok = (ulong)H_kv * 128ULL;
    const ulong v_off_e = 1024ULL * kv_tok;
    const int vp    = sg & 7;
    const int vh    = sg >> 3;
    const float qk_scale = attn_scale * MPG_LOG2E;

    const int pos_first = pos0 + m0;
    const int pos_last  = pos_first + q_cnt - 1;
    const int k_end     = pos_last + 1;
    const int n_tiles   = (k_end > 0) ? ((k_end + 15) >> 4) : 0;
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define MPGX_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        MPGX_LOAD_Q_ROW(0) MPGX_LOAD_Q_ROW(1) MPGX_LOAD_Q_ROW(2) MPGX_LOAD_Q_ROW(3)
        MPGX_LOAD_Q_ROW(4) MPGX_LOAD_Q_ROW(5) MPGX_LOAD_Q_ROW(6) MPGX_LOAD_Q_ROW(7)
        #undef MPGX_LOAD_Q_ROW
    }

    uint4   kr = (uint4)(0u);
    ushort4 va = (ushort4)(0), vb = (ushort4)(0);
    const ulong k_head_off = (ulong)hk * 128ULL + (ulong)sg * 8ULL;
    const ulong v_head_off = v_off_e + (ulong)hk * 128ULL + (ulong)vh * 64ULL;

    #define MPGX_LOAD_K(KP, BA) { \
        if ((KP) >= 0) { \
            const global ushort* _kb = (const global ushort*)(uintptr_t)(BA) + k_head_off; \
            kr = vload4(0, (const global uint*)(_kb + (ulong)(uint)((KP) & MPG_BLK_MASK) * kv_tok)); \
        } \
    }
    #define MPGX_LOAD_V(KP, BA) { \
        const int _nta = sub_group_broadcast((KP), 2 * vp); \
        const int _ntb = sub_group_broadcast((KP), 2 * vp + 1); \
        const global ushort* _vb = (const global ushort*)(uintptr_t)(BA) + v_head_off; \
        va = (_nta >= 0) ? intel_sub_group_block_read_us4(_vb + (ulong)(uint)(_nta & MPG_BLK_MASK) * kv_tok) : (ushort4)(0); \
        vb = (_ntb >= 0) ? intel_sub_group_block_read_us4(_vb + (ulong)(uint)(_ntb & MPG_BLK_MASK) * kv_tok) : (ushort4)(0); \
    }
    #define MPGX_STORE_K(B) intel_sub_group_block_write4(k_slm + (B) * MPGX_KT + sg * 64, kr);
    #define MPGX_STORE_V(B) { \
        local uint* _nvs = v_slm + (B) * MPGX_VT + vh * 512 + vp * 16; \
        intel_sub_group_block_write(_nvs +   0, as_uint((ushort2)(va.s0, vb.s0))); \
        intel_sub_group_block_write(_nvs + 128, as_uint((ushort2)(va.s1, vb.s1))); \
        intel_sub_group_block_write(_nvs + 256, as_uint((ushort2)(va.s2, vb.s2))); \
        intel_sub_group_block_write(_nvs + 384, as_uint((ushort2)(va.s3, vb.s3))); \
    }
    #define MPGX_TILE(J, KP, BA, AM) { \
        const int _t0 = (J) * 16; \
        KP = mpgx_tile_pos((J), lane, k_end); \
        BA = (_t0 < k_end) ? slot_blk_ptrs[_t0 >> MPG_BLK_SHIFT] : 0UL; \
        AM = mpgx_tile_mask((J), lane, k_end, pos_first, q_cnt); \
    }

    int s0, s1, s2, s3;
    ulong ba0, ba1, ba2, ba3;
    uint am0, am1, am2, am3;
    MPGX_TILE(0, s0, ba0, am0);
    MPGX_TILE(1, s1, ba1, am1);
    MPGX_TILE(2, s2, ba2, am2);
    MPGX_TILE(3, s3, ba3, am3);
    MPGX_LOAD_K(s0, ba0); MPGX_STORE_K(0);
    MPGX_LOAD_K(s1, ba1); MPGX_STORE_K(1);
    MPGX_LOAD_V(s0, ba0); MPGX_STORE_V(0);
    MPGX_LOAD_K(s2, ba2);
    MPGX_LOAD_V(s1, ba1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = k_slm + cur * MPGX_KT;
            #define MPGX_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
            MPGX_QK(0) MPGX_QK(1) MPGX_QK(2) MPGX_QK(3) MPGX_QK(4) MPGX_QK(5) MPGX_QK(6) MPGX_QK(7)
            #undef MPGX_QK
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        MPGX_STORE_K(cur);
        MPGX_LOAD_K(s3, ba3);
        MPGX_STORE_V(cur ^ 1);
        MPGX_LOAD_V(s2, ba2);
        if (hvalid) {
            sc *= qk_scale;
            if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define MPGX_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                MPGX_MASK_ROW(0) MPGX_MASK_ROW(1) MPGX_MASK_ROW(2) MPGX_MASK_ROW(3)
                MPGX_MASK_ROW(4) MPGX_MASK_ROW(5) MPGX_MASK_ROW(6) MPGX_MASK_ROW(7)
                #undef MPGX_MASK_ROW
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
            local const uint* vb_ = v_slm + cur * MPGX_VT;
            #define MPGX_PV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
                o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, _nvb, o##N); \
                o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, _nvb, o##N); }
            MPGX_PV(0) MPGX_PV(1) MPGX_PV(2) MPGX_PV(3) MPGX_PV(4) MPGX_PV(5) MPGX_PV(6) MPGX_PV(7)
            #undef MPGX_PV
        }
        am0 = am1; am1 = am2; am2 = am3;
        s2 = s3; ba2 = ba3;
        MPGX_TILE(i + 4, s3, ba3, am3);
    }
    #undef MPGX_TILE
    #undef MPGX_STORE_V
    #undef MPGX_STORE_K
    #undef MPGX_LOAD_V
    #undef MPGX_LOAD_K

    if (hvalid) {
        #define MPGX_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const float _ni = (_nl > 0.0f) ? (1.0f / _nl) : 0.0f; \
            intel_sub_group_block_write_us8(O + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL, (ushort8)( \
                mpg_f2bf(o0.s##R * _ni), mpg_f2bf(o1.s##R * _ni), mpg_f2bf(o2.s##R * _ni), mpg_f2bf(o3.s##R * _ni), \
                mpg_f2bf(o4.s##R * _ni), mpg_f2bf(o5.s##R * _ni), mpg_f2bf(o6.s##R * _ni), mpg_f2bf(o7.s##R * _ni))); \
        }
        MPGX_STORE_ROW(0) MPGX_STORE_ROW(1) MPGX_STORE_ROW(2) MPGX_STORE_ROW(3)
        MPGX_STORE_ROW(4) MPGX_STORE_ROW(5) MPGX_STORE_ROW(6) MPGX_STORE_ROW(7)
        #undef MPGX_STORE_ROW
    }
}
