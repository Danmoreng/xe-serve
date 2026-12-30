// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// ============================================================================================================
// NemoChonk / Mistral 5 Pixtral vision tower helpers (128-GRF, 0 B spill on bmg_g21 / bmg_g31).
// The BF16 GEMMs run on nemochonk_ops' nc_bf16_transpose_t + nc_bf16_xmx_gemm_nt; this module holds the
// element-wise and attention kernels of the 30-layer ViT (D=2048, 16 heads x 128), the 2x2 patch merger and
// the GELU-tanh vision-language adapter. Rounding points follow vLLM's BF16 Pixtral forward:
//   RMSNorm: bf16(x * rsqrt(mean(x^2) + eps)) * w     SwiGLU: bf16(silu(a)) * b     RoPE: complex (2i, 2i+1) pairs
// ============================================================================================================

#define NCV_SG 16

inline float ncv_bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort ncv_f2bf(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float ncv_bfr(float f) { return ncv_bf2f(ncv_f2bf(f)); }

// 1. Weighted RMSNorm over rows: out[n, :] = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w). In-place safe.
// Grid: (N, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_rmsnorm_bf16(
    const global ushort* x,
    const global ushort* restrict w,
    global ushort*       out,
    const int N, const int D, const float eps
) {
    const int row = (int)get_group_id(0);
    if (row >= N) return;
    const int tid = (int)get_local_id(0);
    const global ushort* xr = x + (size_t)row * (size_t)D;
    global ushort* yr = out + (size_t)row * (size_t)D;
    local float sg_red[16];

    float sum2 = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = ncv_bf2f(xr[i]);
        sum2 = fma(v, v, sum2);
    }
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_red[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];
    for (int i = tid; i < D; i += 256) {
        const float nrm = ncv_bfr(ncv_bf2f(xr[i]) * inv);
        yr[i] = ncv_f2bf(nrm * ncv_bf2f(w[i]));
    }
}

// 2. In-place 2D RoPE on interleaved (2i, 2i+1) pairs of Q and K inside a fused QKV row buffer.
//    q(n, h) at qkv[n * stride + h * HD], k(n, h) at qkv[n * stride + k_off + h * HD].
//    cos/sin tables: [N, HD/2] FP32 (Pixtral: first HD/4 angles row * f[0::2], last HD/4 col * f[1::2]).
// Grid: (ceil(H * HD/2 / 128), N, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_rope2d_bf16(
    global ushort*      restrict qkv,
    const global float* restrict cos_tbl,
    const global float* restrict sin_tbl,
    const int N, const int H, const int HD, const int stride, const int k_off
) {
    const int idx = (int)get_global_id(0);
    const int n = (int)get_group_id(1);
    const int hd2 = HD >> 1;
    if (n >= N || idx >= H * hd2) return;
    const int h = idx / hd2;
    const int i = idx - h * hd2;
    const float c = cos_tbl[(size_t)n * (size_t)hd2 + (size_t)i];
    const float s = sin_tbl[(size_t)n * (size_t)hd2 + (size_t)i];
    global ushort* q = qkv + (size_t)n * (size_t)stride + (size_t)h * (size_t)HD + (size_t)(2 * i);
    global ushort* k = q + k_off;
    const float q0 = ncv_bf2f(q[0]), q1 = ncv_bf2f(q[1]);
    const float k0 = ncv_bf2f(k[0]), k1 = ncv_bf2f(k[1]);
    q[0] = ncv_f2bf(q0 * c - q1 * s);
    q[1] = ncv_f2bf(q0 * s + q1 * c);
    k[0] = ncv_f2bf(k0 * c - k1 * s);
    k[1] = ncv_f2bf(k0 * s + k1 * c);
}

// 3. Bidirectional (full, single image) attention, head_dim 128, online FP32 softmax.
//    One sub-group serves 4 query rows of one head (K/V rows loaded once per 4 queries); lane l owns dims
//    l + 16 * j (j = 0..7). Q/K/V live in the fused QKV buffer (row stride `stride`, K at +k_off, V at +v_off).
//    O: [N, H * 128] BF16.
// Grid: (ceil(N / 32), H, 1), Local: (128, 1, 1)
#define NCV_QR 4
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_attn_d128_bf16(
    const global ushort* restrict qkv,
    global ushort*       restrict O,
    const int N, const int H, const int stride, const int k_off, const int v_off, const float scale
) {
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int q0r  = ((int)get_group_id(0) * 8 + sg) * NCV_QR;
    const int h    = (int)get_group_id(1);
    if (q0r >= N || h >= H) return;

    const float qk_scale = scale * 1.4426950408889634f; // log2(e): softmax via exp2
    float q[NCV_QR][8];
    float o[NCV_QR][8];
    float m[NCV_QR], l[NCV_QR];
    for (int r = 0; r < NCV_QR; ++r) {
        const int qr = min(q0r + r, N - 1);
        const global ushort* qp = qkv + (size_t)qr * (size_t)stride + (size_t)h * 128u + (size_t)lane;
        for (int j = 0; j < 8; ++j) {
            q[r][j] = ncv_bf2f(qp[16 * j]) * qk_scale;
            o[r][j] = 0.0f;
        }
        m[r] = -INFINITY;
        l[r] = 0.0f;
    }

    const global ushort* kb = qkv + (size_t)k_off + (size_t)h * 128u + (size_t)lane;
    const global ushort* vb = qkv + (size_t)v_off + (size_t)h * 128u + (size_t)lane;
    for (int kv = 0; kv < N; ++kv) {
        const global ushort* kp = kb + (size_t)kv * (size_t)stride;
        const global ushort* vp = vb + (size_t)kv * (size_t)stride;
        float kk[8], vv[8];
        for (int j = 0; j < 8; ++j) {
            kk[j] = ncv_bf2f(kp[16 * j]);
            vv[j] = ncv_bf2f(vp[16 * j]);
        }
        for (int r = 0; r < NCV_QR; ++r) {
            float d = 0.0f;
            for (int j = 0; j < 8; ++j) d = fma(q[r][j], kk[j], d);
            const float score = sub_group_reduce_add(d);
            const float new_m = fmax(m[r], score);
            const float alpha = native_exp2(m[r] - new_m);
            const float p = native_exp2(score - new_m);
            m[r] = new_m;
            l[r] = fma(l[r], alpha, p);
            for (int j = 0; j < 8; ++j) o[r][j] = fma(o[r][j], alpha, p * vv[j]);
        }
    }

    for (int r = 0; r < NCV_QR; ++r) {
        const int qr = q0r + r;
        if (qr >= N) break;
        const float inv_l = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
        global ushort* op = O + (size_t)qr * (size_t)(H * 128) + (size_t)h * 128u + (size_t)lane;
        for (int j = 0; j < 8; ++j) op[16 * j] = ncv_f2bf(o[r][j] * inv_l);
    }
}

#define NCV_XMX_SG    16
#define NCV_XMX_HD    128
#define NCV_XMX_LOG2E 1.4426950408889634f

inline ushort ncv_xmx_f2bf(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}

inline float ncv_xmx_bf2f(ushort b) {
    return as_float(((uint)b) << 16);
}

// Pack one FP32 8-row probability column into (hi, lo) BF16 operands for 2-pass DPAS P @ V.
// Preserves ~16 mantissa bits of P (matching FP32 P to ~2^-17 relative).
inline void ncv_xmx_split_p_bf16(float p, private short* p_hi_out, private short* p_lo_out) {
    const ushort hi = ncv_xmx_f2bf(p);
    const ushort lo = ncv_xmx_f2bf(p - ncv_xmx_bf2f(hi));
    *p_hi_out = (short)hi;
    *p_lo_out = (short)lo;
}

// ============================================================================================================
// Primary 256-GRF Kernel: BQ = 128 queries/WG, BK = 32 keys/tile, Q pinned in registers (0 B spill on BMG)
// Grid: (ceil(N / 128), H, 1), Local: (256, 1, 1)
// ============================================================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_XMX_SG)))
kernel void ncv_attn_d128_xmx_bf16(
    const global ushort* restrict qkv,
    global ushort*       restrict O,
    const int N,
    const int H,
    const int stride,
    const int k_off,
    const int v_off,
    const float scale
) {
    const int h = (int)get_group_id(1);
    if (h >= H || N <= 0) return;

    const int q_wg  = (int)get_group_id(0) * 128;
    const int lid   = (int)get_local_id(0);        // 0..255
    const int sg    = lid >> 4;                    // 0..15
    const int lane  = lid & 15;                    // 0..15
    const int q_sg  = q_wg + sg * 8;               // first query row of this sub-group

    const ulong ustride = (ulong)stride;
    const ulong h_off   = (ulong)h * (ulong)NCV_XMX_HD;
    const global ushort* q_head = qkv + h_off;
    const global ushort* k_head = qkv + (ulong)k_off + h_off;
    const global ushort* v_head = qkv + (ulong)v_off + h_off;

    // Preload this SG's 8 query rows across all 128 dims (8 DPAS A-operands).
    // Safe if q_sg >= N: zero-filled and masked out on store, while thread still executes all barriers.
    #define NCV_LOAD_Q8(DST, DOFF) do {                                                              \
        const ulong _c = (ulong)((DOFF) + lane);                                                     \
        (DST) = (short8)(                                                                            \
            (q_sg + 0 < N) ? (short)q_head[(ulong)(q_sg + 0) * ustride + _c] : (short)0,             \
            (q_sg + 1 < N) ? (short)q_head[(ulong)(q_sg + 1) * ustride + _c] : (short)0,             \
            (q_sg + 2 < N) ? (short)q_head[(ulong)(q_sg + 2) * ustride + _c] : (short)0,             \
            (q_sg + 3 < N) ? (short)q_head[(ulong)(q_sg + 3) * ustride + _c] : (short)0,             \
            (q_sg + 4 < N) ? (short)q_head[(ulong)(q_sg + 4) * ustride + _c] : (short)0,             \
            (q_sg + 5 < N) ? (short)q_head[(ulong)(q_sg + 5) * ustride + _c] : (short)0,             \
            (q_sg + 6 < N) ? (short)q_head[(ulong)(q_sg + 6) * ustride + _c] : (short)0,             \
            (q_sg + 7 < N) ? (short)q_head[(ulong)(q_sg + 7) * ustride + _c] : (short)0);            \
    } while (0)
    short8 qa0, qa1, qa2, qa3, qa4, qa5, qa6, qa7;
    NCV_LOAD_Q8(qa0, 0);
    NCV_LOAD_Q8(qa1, 16);
    NCV_LOAD_Q8(qa2, 32);
    NCV_LOAD_Q8(qa3, 48);
    NCV_LOAD_Q8(qa4, 64);
    NCV_LOAD_Q8(qa5, 80);
    NCV_LOAD_Q8(qa6, 96);
    NCV_LOAD_Q8(qa7, 112);
    #undef NCV_LOAD_Q8

    // Bank-padded SLM tiles for BK = 32 keys (16,704 B total = 16.31 KiB)
    local uint K_slm[64][33];   // [64 BF16 dim-pairs (D=128)][32 keys + 1 pad]
    local uint V_slm[16][129];  // [16 BF16 key-pairs (BK=32)][128 dims + 1 pad]

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float m4 = -INFINITY, m5 = -INFINITY, m6 = -INFINITY, m7 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float l4 = 0.0f, l5 = 0.0f, l6 = 0.0f, l7 = 0.0f;

    const float qk_scale = scale * NCV_XMX_LOG2E;
    const int d_v4 = lane;        // 0..15 (16 x uint4 = 128 BF16 dims = 256 B coalesced row/SG)
    const int dd_v = lane * 8;    // 0, 8, ..., 120 (dim offset in V_slm)
    const int kp_v = sg;          // 0..15 (key-pair index for V load: keys 2*sg, 2*sg+1)

    for (int k_base = 0; k_base < N; k_base += 32) {
        // 1. Cooperative coalesced 256 B/SG load of K[k_base..k_base+31, 0..127] -> K_slm[p][kr]
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int kr = sg + s * 16;
            const int gk = k_base + kr;
            const uint4 kv = (gk < N)
                ? ((const global uint4*)(k_head + (ulong)gk * ustride))[d_v4]
                : (uint4)(0u);
            const int p = d_v4 * 4;
            K_slm[p + 0][kr] = kv.x;
            K_slm[p + 1][kr] = kv.y;
            K_slm[p + 2][kr] = kv.z;
            K_slm[p + 3][kr] = kv.w;
        }

        // 2. Cooperative coalesced 256 B/SG load of V[k_base..k_base+31, 0..127] -> VNNI-packed V_slm[kp][d]
        {
            const int gk0 = k_base + kp_v * 2;
            const int gk1 = gk0 + 1;
            const uint4 v0 = (gk0 < N)
                ? ((const global uint4*)(v_head + (ulong)gk0 * ustride))[d_v4]
                : (uint4)(0u);
            const uint4 v1 = (gk1 < N)
                ? ((const global uint4*)(v_head + (ulong)gk1 * ustride))[d_v4]
                : (uint4)(0u);
            const ushort8 a = as_ushort8(v0);
            const ushort8 b = as_ushort8(v1);
            V_slm[kp_v][dd_v + 0] = as_uint((ushort2)(a.s0, b.s0));
            V_slm[kp_v][dd_v + 1] = as_uint((ushort2)(a.s1, b.s1));
            V_slm[kp_v][dd_v + 2] = as_uint((ushort2)(a.s2, b.s2));
            V_slm[kp_v][dd_v + 3] = as_uint((ushort2)(a.s3, b.s3));
            V_slm[kp_v][dd_v + 4] = as_uint((ushort2)(a.s4, b.s4));
            V_slm[kp_v][dd_v + 5] = as_uint((ushort2)(a.s5, b.s5));
            V_slm[kp_v][dd_v + 6] = as_uint((ushort2)(a.s6, b.s6));
            V_slm[kp_v][dd_v + 7] = as_uint((ushort2)(a.s7, b.s7));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Q @ K^T via BF16 XMX DPAS -> s_lo (keys +0..15), s_hi (keys +16..31)
        float8 s_lo = (float8)(0.0f);
        float8 s_hi = (float8)(0.0f);
        #define NCV_QK_STEP(QA, KB) do {                                                             \
            const int _p = (KB) * 8;                                                                 \
            const int8 _bl = (int8)(                                                                 \
                as_int(K_slm[_p + 0][lane]),      as_int(K_slm[_p + 1][lane]),                       \
                as_int(K_slm[_p + 2][lane]),      as_int(K_slm[_p + 3][lane]),                       \
                as_int(K_slm[_p + 4][lane]),      as_int(K_slm[_p + 5][lane]),                       \
                as_int(K_slm[_p + 6][lane]),      as_int(K_slm[_p + 7][lane]));                      \
            s_lo = intel_sub_group_bf16_bf16_matrix_mad_k16((QA), _bl, s_lo);                        \
            const int8 _bh = (int8)(                                                                 \
                as_int(K_slm[_p + 0][16 + lane]), as_int(K_slm[_p + 1][16 + lane]),                  \
                as_int(K_slm[_p + 2][16 + lane]), as_int(K_slm[_p + 3][16 + lane]),                  \
                as_int(K_slm[_p + 4][16 + lane]), as_int(K_slm[_p + 5][16 + lane]),                  \
                as_int(K_slm[_p + 6][16 + lane]), as_int(K_slm[_p + 7][16 + lane]));                 \
            s_hi = intel_sub_group_bf16_bf16_matrix_mad_k16((QA), _bh, s_hi);                        \
        } while (0)
        NCV_QK_STEP(qa0, 0);
        NCV_QK_STEP(qa1, 1);
        NCV_QK_STEP(qa2, 2);
        NCV_QK_STEP(qa3, 3);
        NCV_QK_STEP(qa4, 4);
        NCV_QK_STEP(qa5, 5);
        NCV_QK_STEP(qa6, 6);
        NCV_QK_STEP(qa7, 7);
        #undef NCV_QK_STEP

        // 4. Online base-2 softmax + rescale O + pack 2-pass BF16 P = p_hi + p_lo
        const int valid_lo = (k_base + lane) < N;
        const int valid_hi = (k_base + 16 + lane) < N;
        short8 pa_lo_h, pa_lo_l;
        short8 pa_hi_h, pa_hi_l;
        #define NCV_SOFTMAX_ROW(COMP, MVAR, LVAR) do {                                               \
            const float _sl = valid_lo ? (s_lo.COMP * qk_scale) : -INFINITY;                         \
            const float _sh = valid_hi ? (s_hi.COMP * qk_scale) : -INFINITY;                         \
            const float _rm = fmax(sub_group_reduce_max(_sl), sub_group_reduce_max(_sh));            \
            const float _mn = fmax((MVAR), _rm);                                                     \
            const float _al = ((MVAR) > -INFINITY) ? native_exp2((MVAR) - _mn) : 0.0f;               \
            const float _pl = valid_lo ? native_exp2(_sl - _mn) : 0.0f;                              \
            const float _ph = valid_hi ? native_exp2(_sh - _mn) : 0.0f;                              \
            const float _tl = sub_group_reduce_add(_pl) + sub_group_reduce_add(_ph);                 \
            (LVAR) = fma((LVAR), _al, _tl);                                                          \
            (MVAR) = _mn;                                                                            \
            o0.COMP *= _al; o1.COMP *= _al; o2.COMP *= _al; o3.COMP *= _al;                          \
            o4.COMP *= _al; o5.COMP *= _al; o6.COMP *= _al; o7.COMP *= _al;                          \
            short _lh, _ll, _hh, _hl;                                                                \
            ncv_xmx_split_p_bf16(_pl, &_lh, &_ll);                                                   \
            ncv_xmx_split_p_bf16(_ph, &_hh, &_hl);                                                   \
            pa_lo_h.COMP = _lh; pa_lo_l.COMP = _ll;                                                  \
            pa_hi_h.COMP = _hh; pa_hi_l.COMP = _hl;                                                  \
        } while (0)
        NCV_SOFTMAX_ROW(s0, m0, l0);
        NCV_SOFTMAX_ROW(s1, m1, l1);
        NCV_SOFTMAX_ROW(s2, m2, l2);
        NCV_SOFTMAX_ROW(s3, m3, l3);
        NCV_SOFTMAX_ROW(s4, m4, l4);
        NCV_SOFTMAX_ROW(s5, m5, l5);
        NCV_SOFTMAX_ROW(s6, m6, l6);
        NCV_SOFTMAX_ROW(s7, m7, l7);
        #undef NCV_SOFTMAX_ROW

        // 5. P @ V via 2-pass BF16 XMX DPAS (p_hi + p_lo) across 8 x 16 = 128 output dims
        #define NCV_PV_STEP(OACC, DOFF) do {                                                         \
            const int _d = (DOFF) + lane;                                                            \
            const int8 _vl = (int8)(                                                                 \
                as_int(V_slm[0][_d]), as_int(V_slm[1][_d]),                                          \
                as_int(V_slm[2][_d]), as_int(V_slm[3][_d]),                                          \
                as_int(V_slm[4][_d]), as_int(V_slm[5][_d]),                                          \
                as_int(V_slm[6][_d]), as_int(V_slm[7][_d]));                                         \
            (OACC) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa_lo_h, _vl, (OACC));                 \
            (OACC) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa_lo_l, _vl, (OACC));                 \
            const int8 _vh = (int8)(                                                                 \
                as_int(V_slm[8][_d]),  as_int(V_slm[9][_d]),                                         \
                as_int(V_slm[10][_d]), as_int(V_slm[11][_d]),                                        \
                as_int(V_slm[12][_d]), as_int(V_slm[13][_d]),                                        \
                as_int(V_slm[14][_d]), as_int(V_slm[15][_d]));                                       \
            (OACC) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa_hi_h, _vh, (OACC));                 \
            (OACC) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa_hi_l, _vh, (OACC));                 \
        } while (0)
        NCV_PV_STEP(o0, 0);
        NCV_PV_STEP(o1, 16);
        NCV_PV_STEP(o2, 32);
        NCV_PV_STEP(o3, 48);
        NCV_PV_STEP(o4, 64);
        NCV_PV_STEP(o5, 80);
        NCV_PV_STEP(o6, 96);
        NCV_PV_STEP(o7, 112);
        #undef NCV_PV_STEP

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 6. Final normalization & BF16 store to O[q, h, 0..127]
    const ulong o_stride = (ulong)H * (ulong)NCV_XMX_HD;
    #define NCV_STORE_ROW(R_OFF, COMP, LVAR) do {                                                    \
        const int _qr = q_sg + (R_OFF);                                                              \
        if (_qr < N) {                                                                               \
            const float _inv_l = ((LVAR) > 0.0f) ? (1.0f / (LVAR)) : 0.0f;                           \
            global ushort* _dst = O + (ulong)_qr * o_stride + h_off;                                 \
            _dst[0   + lane] = ncv_xmx_f2bf(o0.COMP * _inv_l);                                       \
            _dst[16  + lane] = ncv_xmx_f2bf(o1.COMP * _inv_l);                                       \
            _dst[32  + lane] = ncv_xmx_f2bf(o2.COMP * _inv_l);                                       \
            _dst[48  + lane] = ncv_xmx_f2bf(o3.COMP * _inv_l);                                       \
            _dst[64  + lane] = ncv_xmx_f2bf(o4.COMP * _inv_l);                                       \
            _dst[80  + lane] = ncv_xmx_f2bf(o5.COMP * _inv_l);                                       \
            _dst[96  + lane] = ncv_xmx_f2bf(o6.COMP * _inv_l);                                       \
            _dst[112 + lane] = ncv_xmx_f2bf(o7.COMP * _inv_l);                                       \
        }                                                                                            \
    } while (0)
    NCV_STORE_ROW(0, s0, l0);
    NCV_STORE_ROW(1, s1, l1);
    NCV_STORE_ROW(2, s2, l2);
    NCV_STORE_ROW(3, s3, l3);
    NCV_STORE_ROW(4, s4, l4);
    NCV_STORE_ROW(5, s5, l5);
    NCV_STORE_ROW(6, s6, l6);
    NCV_STORE_ROW(7, s7, l7);
    #undef NCV_STORE_ROW
}

// 4. SwiGLU: in [N, 2I] = [w1(x) | w3(x)] -> out[n, i] = bf16(bf16(silu(a)) * b).
// Grid: (ceil(I / 128), N, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_swiglu_bf16(
    const global ushort* restrict in,
    global ushort*       restrict out,
    const int N, const int I
) {
    const int i = (int)get_global_id(0);
    const int n = (int)get_group_id(1);
    if (i >= I || n >= N) return;
    const size_t base = (size_t)n * (size_t)(2 * I);
    const float a = ncv_bf2f(in[base + (size_t)i]);
    const float b = ncv_bf2f(in[base + (size_t)I + (size_t)i]);
    const float sa = ncv_bfr(a / (1.0f + exp(-a)));
    out[(size_t)n * (size_t)I + (size_t)i] = ncv_f2bf(sa * b);
}

// 5. Residual add: x[i] = bf16(x[i] + y[i]) over `count` elements.
// Grid: (ceil(count / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_add_bf16(
    global ushort*       restrict x,
    const global ushort* restrict y,
    const int count
) {
    const int i = (int)get_global_id(0);
    if (i >= count) return;
    x[i] = ncv_f2bf(ncv_bf2f(x[i]) + ncv_bf2f(y[i]));
}

// 6. 2x2 patch merge (torch F.unfold order): src [gh * gw, D] -> dst [(gh/2) * (gw/2), 4D],
//    dst[t, c * 4 + dy * 2 + dx] = src[(2 by + dy) * gw + (2 bx + dx), c].
// Grid: (ceil(D / 128), (gh/2) * (gw/2), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_patch_merge_bf16(
    const global ushort* restrict src,
    global ushort*       restrict dst,
    const int gh, const int gw, const int D
) {
    const int c = (int)get_global_id(0);
    const int t = (int)get_group_id(1);
    const int bw = gw >> 1;
    if (c >= D || t >= (gh >> 1) * bw) return;
    const int by = t / bw;
    const int bx = t - by * bw;
    const size_t r00 = (size_t)(2 * by) * (size_t)gw + (size_t)(2 * bx);
    const size_t r10 = r00 + (size_t)gw;
    const ushort4 v = (ushort4)(src[r00 * (size_t)D + (size_t)c], src[(r00 + 1) * (size_t)D + (size_t)c],
                                src[r10 * (size_t)D + (size_t)c], src[(r10 + 1) * (size_t)D + (size_t)c]);
    ((global uint2*)(dst + (size_t)t * (size_t)(4 * D)))[c] = as_uint2(v);
}

// 7. In-place GELU (tanh approximation) on `count` BF16 elements.
// Grid: (ceil(count / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NCV_SG)))
kernel void ncv_gelu_tanh_bf16(
    global ushort* restrict x,
    const int count
) {
    const int i = (int)get_global_id(0);
    if (i >= count) return;
    const float v = ncv_bf2f(x[i]);
    const float t = tanh(0.7978845608028654f * (v + 0.044715f * v * v * v));
    x[i] = ncv_f2bf(0.5f * v * (1.0f + t));
}

// Rebuild one 128 x 128 EXL3 block in place. The incoming FP16 values
// are the exact MUL1 codebook entries in [N/16,K/16,8,16] VNNI format.
// Reproduce exl3_unpack_matrix_bf16_crop's butterfly and rounding order.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define NCV_WHT(v, count) do { \
    _Pragma("unroll") \
    for (int d = 1; d < count; d *= 2) { \
        _Pragma("unroll") \
        for (int i = 0; i < count; i += 2*d) { \
            _Pragma("unroll") \
            for (int j = 0; j < d; ++j) { \
                float a = v[i+j], b = v[i+j+d]; \
                v[i+j] = a+b; v[i+j+d] = a-b; \
            } \
        } \
    } \
} while(0)
__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void ncv_unpack_bf16(
    global uint* restrict w,
    global const half* restrict su,
    global const half* restrict sv,
    const int K
) {
    const int tid = (int)get_local_id(0);
    const int lane = (int)get_sub_group_local_id();
    const int nb = (int)get_group_id(0);
    const int k0 = (int)get_group_id(1) * 128;
    const int n = tid & 127, q = tid >> 7;
    const float inv = 0x1.6a09e6p-4f;
    local float tile[128][128];
    w += nb * 8 * K * 8 + k0 * 8;
    su += k0;
    sv += nb * 128;
    {
        float v[32];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint8 u = intel_sub_group_block_read8(w + (n >> 4)*K*8 + q*256 + i*128);
            float16 f = convert_float16(as_half16(u));
            #pragma unroll
            for (int j = 0; j < 16; ++j) v[16*i+j] = f[j];
        }
        NCV_WHT(v, 32);
        #pragma unroll
        for (int j = 0; j < 32; ++j) tile[q*32+j][n] = v[j];
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = q*8+i;
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = tile[k+j*32][n];
        NCV_WHT(v, 4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = (v[j] * inv) * (float)su[k+j*32];
            #pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
                const float y = intel_sub_group_shuffle_xor(x, d);
                x = (lane & d) ? y - x : x + y;
            }
            tile[k+j*32][n] = x;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int k = (tid >> 4)*4 + i*2;
        uint pair[8];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = tile[k+r][j*16+lane];
            NCV_WHT(v, 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint b = ncv_f2bf((v[j] * inv) * (float)sv[j*16+lane]);
                if (!r) pair[j] = b;
                else pair[j] |= b << 16;
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) w[j*K*8 + k*8 + lane] = pair[j];
    }
}
#undef NCV_WHT
