// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Sprint K4-A: GPU-Driven Zero-Sync Grouped MoE KroQ (XeFITQ v4.1) Kernels.
//
// Targets (pure 128-GRF, 0 B spill on bmg_g21 & bmg_g31, 0 FP64 in portable SPIR-V):
//   - Intel Arc Pro B70 / B65 (bmg_g31): 32 Xe-cores, 128-GRF = 2,048 HW threads.
//   - Intel Arc B580 / B60 / B50 (bmg_g21): 20 Xe-cores, 128-GRF = 1,280 HW threads.
//
// Kernels (4 total):
//   1. xefitq_v4_moe_grouped_m1_gateup_silu : Single GPU dispatch for all P=top_k active
//      experts (gy = P, reads d_topk_ids[p] directly on GPU, zero host sync, L0 Graph safe).
//      Computes gate(x), up(x), and SiLU(gate) * up fused in registers/SLM.
//   2. xefitq_v4_moe_grouped_m1_down        : Single GPU dispatch for all P=top_k active
//      experts (gy = P, reads d_topk_ids[p] directly on GPU, zero host sync, L0 Graph safe).
//      Computes down(d_exp_act[p]) -> d_exp_out[p, H] (zeros unowned EP rows).
//   3. xefitq_v4_moe_repack_silu_mul        : Fused flat [n, I] gate + [n, I] up -> [n, I]
//      SiLU(gate)*up without intermediate repack D2D copies (M > 1 MoE).
//   4. xefitq_v4_moe_scatter_rows           : Batched GPU row scatter d_src[r] -> d_dst[d_dst_idx[r]]
//      eliminating per-row l0_.d2d() loops (M > 1 MoE).

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// Normative XeTrellis-v4 / EXL3-mul1 constants (normal binary16 / FP32)
#define XM_MUL1_MULT        0x83DCD12Du
#define XM_C_MUL1_F32       0.00676727294921875f
#define XM_BIAS_D_MUL1_F32  (-56771.453125f)
#define XM_CUBIC_C0_F32     0.94775390625f
#define XM_CUBIC_C1_F32     0.0189361572265625f

#define XM_INV_SQRT16       0.25f
#define XM_INV_SQRT128      0.08838834764831845f

// Per-projection flags packed in XeFitqV4MoeExpertDevMeta::{gate,up,down}_flags
#define XF_MOE_FLAG_IS_B18        (1u << 0)
#define XF_MOE_FLAG_H_IN_SHIFT    1u
#define XF_MOE_FLAG_H_OUT_SHIFT   3u
#define XF_MOE_FLAG_USE_SUH_SHIFT 5u
#define XF_MOE_FLAG_SHARE_GU_SUH  (1u << 7)

// Exact 64-byte ABI matching C++ xe2::XeFitqV4MoeExpertDevMeta
typedef struct XeFitqV4MoeExpertDevMeta {
    uint  gate_off;
    uint  up_off;
    uint  down_off;
    uint  gate_n16;
    uint  gate_mask16;
    uint  up_n16;
    uint  up_mask16;
    uint  down_n16;
    uint  down_mask16;
    uint  gate_flags;
    uint  up_flags;
    uint  down_flags;
    float gate_g;
    float up_g;
    float down_g;
    uint  pad;
} XeFitqV4MoeExpertDevMeta;

inline ushort xm_f32_to_bf16_rne(const float f) {
    const uint u = as_uint(f);
    const uint round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)((u + round_bias) >> 16);
}

inline float xm_bf16_to_f32(const ushort b) {
    return as_float(((uint)b) << 16);
}

inline uint xm_shfl_prev_u32(const uint cur, const uint wrap_lane15, const int lane) {
    const uint up = sub_group_shuffle_up(cur, 1u);
    return select(up, wrap_lane15, lane == 0);
}

inline float xm_fwht16_lane(float x, const int lane) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x;
}

inline void xm_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 8);
        v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b;
        v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = (a + b) * XM_INV_SQRT128;
        v[j + 4] = (a - b) * XM_INV_SQRT128;
    }
}

inline float xm_h8_row(const float s0, const float s1, const float s2, const float s3,
                       const float s4, const float s5, const float s6, const float s7,
                       const int n_grp) {
    const float a0 = s0 + ((n_grp & 1) ? -s1 : s1);
    const float a1 = s2 + ((n_grp & 1) ? -s3 : s3);
    const float a2 = s4 + ((n_grp & 1) ? -s5 : s5);
    const float a3 = s6 + ((n_grp & 1) ? -s7 : s7);
    const float b0 = a0 + ((n_grp & 2) ? -a1 : a1);
    const float b1 = a2 + ((n_grp & 2) ? -a3 : a3);
    return (b0 + ((n_grp & 4) ? -b1 : b1)) * XM_INV_SQRT128;
}

#define XM_C_H_BITS         0x1EEEu
#define XM_D_H_BITS         0xC931u
#define XM_CUBIC_C0_H_BITS  0x3B95u
#define XM_CUBIC_C1_H_BITS  0x24D9u

inline uint xm_bsum_b16_6400(const ushort s) {
    return dot_acc_sat(as_uchar4((uint)s * XM_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
}

inline uint xm_bsum_b18_6400(const uint s18) {
    return dot_acc_sat(as_uchar4((s18 & 0x3FFFFu) * XM_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
}

inline float xm_cubic02_f16_from_b6400(const uint b6400) {
    const half t = fma(as_half((ushort)b6400), as_half((ushort)XM_C_H_BITS), as_half((ushort)XM_D_H_BITS));
    const half y = t * fma(as_half((ushort)XM_CUBIC_C1_H_BITS), t * t, as_half((ushort)XM_CUBIC_C0_H_BITS));
    return (float)y;
}

inline uint xm_bsum_b16_fp32_bias(const ushort s) {
    return dot_acc_sat(as_uchar4((uint)s * XM_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x4B000000u);
}

inline float xm_cubic02_f32_from_bias(const uint b_bias) {
    const float bf = as_float(b_bias);
    const float t  = fma(bf, XM_C_MUL1_F32, XM_BIAS_D_MUL1_F32);
    return t * fma(XM_CUBIC_C1_F32, t * t, XM_CUBIC_C0_F32);
}

inline float xm_cubic02_f32_from_s16(const ushort s) {
    return xm_cubic02_f32_from_bias(xm_bsum_b16_fp32_bias(s));
}

inline ushort xm_extract_k4_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 20u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

inline ushort xm_extract_k2_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 18u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

inline void xm_fill_tile_u16_slm(
    __global const ushort *__restrict tw16,
    __local ushort *__restrict slm_tw,
    const uint total_u16,
    const int lane
) {
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    const uint ulane = (uint)lane;
    if ((total_u16 & 3u) == 0u) {
        const uint n4 = total_u16 >> 2;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const uint i4 = ulane + (uint)s * 16u;
            if (i4 < n4) {
                const ushort4 v = vload4(i4, tw16);
                const uint dst = i4 << 2;
                slm_tw[dst + 0u] = v.x;
                slm_tw[dst + 1u] = v.y;
                slm_tw[dst + 2u] = v.z;
                slm_tw[dst + 3u] = v.w;
            }
        }
    } else if ((total_u16 & 1u) == 0u) {
        const uint n2 = total_u16 >> 1;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const uint i2 = ulane + (uint)s * 16u;
            if (i2 < n2) {
                const ushort2 v = vload2(i2, tw16);
                const uint dst = i2 << 1;
                slm_tw[dst + 0u] = v.x;
                slm_tw[dst + 1u] = v.y;
            }
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
            const uint idx = ulane + (uint)s * 16u;
            if (idx < total_u16) slm_tw[idx] = tw16[idx];
        }
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
}

inline ushort xm_extract_u16_endbit_slm(
    __local const ushort *__restrict tw16,
    const uint end_bit,
    const uint total_bits,
    const uint total_u16
) {
    const int sb = (int)end_bit - 16;
    const uint start_bit = (uint)select(sb, sb + (int)total_bits, sb < 0);
    const uint u16_idx = start_bit >> 4;
    const uint bit_in  = start_bit & 15u;
    const uint u16_nxt = select(u16_idx + 1u, 0u, u16_idx + 1u == total_u16);
    const uint pair = ((uint)tw16[u16_idx] << 16) | (uint)tw16[u16_nxt];
    return (ushort)(pair >> (16u - bit_in));
}

inline uint xm_extract_u16_endbit_b18_slm(
    __local const ushort *__restrict tw16,
    const uint end_bit,
    const uint total_bits,
    const uint total_u16
) {
    const uint eb_m1 = (end_bit > 0u) ? (end_bit - 1u) : (total_bits - 1u);
    const uint wi    = eb_m1 >> 4;
    const uint pwi   = (wi == 0u) ? (total_u16 - 1u) : (wi - 1u);
    const uint ppwi  = (pwi == 0u) ? (total_u16 - 1u) : (pwi - 1u);
    const uint r     = 15u - (eb_m1 & 15u);
    const ulong win  = ((ulong)tw16[ppwi] << 32) | ((ulong)tw16[pwi] << 16) | (ulong)tw16[wi];
    return ((uint)(win >> r)) & 0x3FFFFu;
}

inline void xm_fill_slm_xf16(
    __local half slm_xf[16][128],
    const int j0, const int j_end, const int n_kblk,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh,
    const int K, const int use_suh, const int h_in_mode,
    const int sg, const int lane
) {
    const int n_fill = (j_end - j0) << 2;
    if (sg >= n_fill) return;
    const int kb = (j0 + (sg >> 2)) * 4 + (sg & 3);
    if (kb >= n_kblk) return;
    const int k_base = kb << 7;
    float v[8];
    if (k_base + 128 <= K) {
        const ushort8 xr = intel_sub_group_block_read_us8(X_in + k_base);
        const ushort8 sr = (use_suh != 0) ? intel_sub_group_block_read_us8(Suh + k_base) : (ushort8)(0x3F80u);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            float xv = xm_bf16_to_f32(xr[p]);
            if (use_suh == 1) xv *= xm_bf16_to_f32(sr[p]);
            else if (use_suh == 2) xv *= (float)as_half(sr[p]);
            v[p] = xv;
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = k_base + (p << 4) + lane;
            if (idx < K) {
                float xv = xm_bf16_to_f32(X_in[idx]);
                if (use_suh == 1) xv *= xm_bf16_to_f32(Suh[idx]);
                else if (use_suh == 2) xv *= (float)as_half(Suh[idx]);
                v[p] = xv;
            } else {
                v[p] = 0.0f;
            }
        }
    }
    if (h_in_mode == 2) {
        xm_fwht128_sg16(v, lane);
    } else if (h_in_mode == 1) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            v[p] = xm_fwht16_lane(v[p], lane) * XM_INV_SQRT16;
        }
    }
    __local half *dst = slm_xf[sg];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        dst[(p << 4) + lane] = (half)v[p];
    }
}

inline uint xm_pack4_shifts(
    const uint ka, const uint mask16, uint *eb, const uint base_sh
) {
    uint e = *eb;
    uint packed = 0u;
    e += ka + ((mask16 >> 0) & 1u); packed |= (base_sh - e) <<  0;
    e += ka + ((mask16 >> 1) & 1u); packed |= (base_sh - e) <<  8;
    e += ka + ((mask16 >> 2) & 1u); packed |= (base_sh - e) << 16;
    e += ka + ((mask16 >> 3) & 1u); packed |= (base_sh - e) << 24;
    *eb = e;
    return packed;
}

#define XM_FRAC_STEP16(R0, R1, R2, R3, XP_PTR) do { \
    const float4 _xl = convert_float4(vload4(0, (XP_PTR))); \
    const float4 _xh = convert_float4(vload4(2, (XP_PTR))); \
    const uint _w0 = rotate((R0), 16u); \
    const uint _w1 = rotate((R1), 16u); \
    const uint _w2 = rotate((R2), 16u); \
    const uint _w3 = rotate((R3), 16u); \
    const uint _s0 = (_w0 << boff) | ((_w1 >> rsh) & nz_mask); \
    const uint _s1 = (_w1 << boff) | ((_w2 >> rsh) & nz_mask); \
    const uint _s2 = (_w2 << boff) | ((_w3 >> rsh) & nz_mask); \
    const ulong _win0 = ((ulong)_s0 << 32) | (ulong)_s1; \
    const ulong _win1 = ((ulong)_s1 << 32) | (ulong)_s2; \
    const ulong _wq2 = q2_hi   ? _win1 : _win0; \
    const ulong _wq3 = need_w3 ? _win1 : _win0; \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p0 >>  0) & 0x3Fu))), _xl.x, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p0 >>  8) & 0x3Fu))), _xl.y, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p0 >> 16) & 0x3Fu))), _xh.x, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p0 >> 24) & 0x3Fu))), _xh.y, a0); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p1 >>  0) & 0x3Fu))), _xl.x, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p1 >>  8) & 0x3Fu))), _xl.y, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p1 >> 16) & 0x3Fu))), _xh.x, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p1 >> 24) & 0x3Fu))), _xh.y, a1); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_wq2  >> ((p2 >>  0) & 0x3Fu))), _xl.z, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_wq2  >> ((p2 >>  8) & 0x3Fu))), _xl.w, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_wq2  >> ((p2 >> 16) & 0x3Fu))), _xh.z, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_wq2  >> ((p2 >> 24) & 0x3Fu))), _xh.w, a0); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_wq3  >> ((p3 >>  0) & 0x3Fu))), _xl.z, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_wq3  >> ((p3 >>  8) & 0x3Fu))), _xl.w, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_wq3  >> ((p3 >> 16) & 0x3Fu))), _xh.z, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_wq3  >> ((p3 >> 24) & 0x3Fu))), _xh.w, a1); \
} while (0)

// Lean 0-spill K-block accumulator: 1-ahead pipelined coalesced paths for K=4 (n16=64) and K=2 (n16=32),
// 2-tile-batched zero-SLM register-resident ulong bit-window loop for ALL other even n16 in
// [24..80] (including K=3 / n16=48), plus low-register SLM Bresenham fallback for odd n16 and B=18.
inline void xm_accum_kblk(
    __global const uchar *__restrict w_base,
    __local const half *xp_blk,
    __local ushort *__restrict slm_tw,
    const int tk0, const int tiles_k, const int tiles_n, const int tn,
    const uint total_u16, const uint mask16, const int is_b18,
    const int lane, float *acc0, float *acc1
) {
    float a0 = *acc0;
    float a1 = *acc1;
    const int p_lim = min(8, tiles_k - tk0);
    if (is_b18 == 0 && total_u16 == 64u) {
        const size_t tk_stride = (size_t)tiles_n * 32u;
        __global const uint *tw = (__global const uint *)w_base + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 32u;
        if (p_lim > 0) {
            uint2 pa = vload2((size_t)lane, tw);
            tw += tk_stride;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < p_lim; ++p) {
                uint2 pa_nxt = pa;
                if (p + 1 < p_lim) {
                    pa_nxt = vload2((size_t)lane, tw);
                    tw += tk_stride;
                }
                __local const half *xp = xp_blk + (p << 4);
                const float4 xl = convert_float4(vload4(0, xp));
                const float4 xh = convert_float4(vload4(2, xp));
                const uint w0 = rotate(pa.x, 16u);
                const uint w1 = rotate(pa.y, 16u);
                const uint prev = xm_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev, 28u)), xl.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev, 24u)), xl.y, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev, 20u)), xh.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev, 16u)), xh.y, a0);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev, 12u)), xl.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev,  8u)), xl.y, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev,  4u)), xh.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev,  0u)), xh.y, a1);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,   28u)), xl.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,   24u)), xl.w, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,   20u)), xh.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,   16u)), xh.w, a0);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,   12u)), xl.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,    8u)), xl.w, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,    4u)), xh.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,    0u)), xh.w, a1);
                pa = pa_nxt;
            }
        }
    } else if (is_b18 == 0 && total_u16 == 32u) {
        const size_t tk_stride = (size_t)tiles_n * 16u;
        __global const uint *tw = (__global const uint *)w_base + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 16u;
        if (p_lim > 0) {
            uint raw = intel_sub_group_block_read(tw);
            tw += tk_stride;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < p_lim; ++p) {
                uint raw_nxt = raw;
                if (p + 1 < p_lim) {
                    raw_nxt = intel_sub_group_block_read(tw);
                    tw += tk_stride;
                }
                __local const half *xp = xp_blk + (p << 4);
                const float4 xl = convert_float4(vload4(0, xp));
                const float4 xh = convert_float4(vload4(2, xp));
                const uint w0 = rotate(raw, 16u);
                const uint prev = xm_shfl_prev_u32(w0, sub_group_broadcast(w0, 15u), lane);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 30u)), xl.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 28u)), xl.y, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 26u)), xh.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 24u)), xh.y, a0);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 22u)), xl.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 20u)), xl.y, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 18u)), xh.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 16u)), xh.y, a1);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 14u)), xl.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 12u)), xl.w, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 10u)), xh.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev,  8u)), xh.w, a0);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev,  6u)), xl.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev,  4u)), xl.w, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev,  2u)), xh.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev,  0u)), xh.w, a1);
                raw = raw_nxt;
            }
        }
    } else if (is_b18 == 0 && total_u16 >= 24u && total_u16 <= 80u && (total_u16 & 1u) == 0u) {
        const uint n32 = total_u16 >> 1;
        const uint ka = total_u16 >> 4;
        const uint sb = (lane == 0) ? (total_u16 * 16u - 16u) : ((uint)lane * total_u16 - 16u);
        const uint u0_i = sb >> 5;
        const uint u1_i = select(u0_i + 1u, 0u, u0_i + 1u == n32);
        const uint u2_i = select(u1_i + 1u, 0u, u1_i + 1u == n32);
        const int need_w3 = (total_u16 > 48u);
        const int q2_hi   = (total_u16 > 62u);
        const uint u3_i = need_w3 ? select(u2_i + 1u, 0u, u2_i + 1u == n32) : u2_i;
        const uint boff = sb & 31u;
        const uint rsh = (32u - boff) & 31u;
        const uint nz_mask = (uint)(-(int)(boff != 0u));
        const size_t tk_stride = (size_t)tiles_n * (size_t)n32;
        __global const uint *tw = (__global const uint *)w_base +
                                  ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * (size_t)n32;
        __global const uint *tp0 = tw + u0_i;
        __global const uint *tp1 = tw + u1_i;
        __global const uint *tp2 = tw + u2_i;
        __global const uint *tp3 = tw + u3_i;
        uint eb = 0u;
        // Proven safe for ANY mask16 with popcount == frac:
        //   n16 <= 48: E_0..E_15 <= 48 (all win0, base 48)
        //   50..62:    E_0..E_11 <= 48 (win0, base 48), E_12..E_15 in [39..62] (win1, base 80)
        //   66..80:    E_0..E_7  <= 40 (win0, base 48), E_8..E_15  in [36..80] (win1, base 80)
        const uint p0 = xm_pack4_shifts(ka, mask16 >>  0, &eb, 48u);
        const uint p1 = xm_pack4_shifts(ka, mask16 >>  4, &eb, 48u);
        const uint p2 = xm_pack4_shifts(ka, mask16 >>  8, &eb, q2_hi   ? 80u : 48u);
        const uint p3 = xm_pack4_shifts(ka, mask16 >> 12, &eb, need_w3 ? 80u : 48u);
        int p = 0;
        __attribute__((opencl_unroll_hint(1)))
        for (; p + 1 < p_lim; p += 2) {
            const uint a_r0 = tp0[0], a_r1 = tp1[0], a_r2 = tp2[0];
            const uint a_r3 = need_w3 ? tp3[0] : 0u;
            const uint b_r0 = tp0[tk_stride], b_r1 = tp1[tk_stride], b_r2 = tp2[tk_stride];
            const uint b_r3 = need_w3 ? tp3[tk_stride] : 0u;
            tp0 += 2u * tk_stride; tp1 += 2u * tk_stride;
            tp2 += 2u * tk_stride; tp3 += 2u * tk_stride;
            __local const half *xp = xp_blk + (p << 4);
            XM_FRAC_STEP16(a_r0, a_r1, a_r2, a_r3, xp);
            XM_FRAC_STEP16(b_r0, b_r1, b_r2, b_r3, xp + 16);
        }
        if (p < p_lim) {
            const uint a_r0 = tp0[0], a_r1 = tp1[0], a_r2 = tp2[0];
            const uint a_r3 = need_w3 ? tp3[0] : 0u;
            XM_FRAC_STEP16(a_r0, a_r1, a_r2, a_r3, xp_blk + (p << 4));
        }
    } else {
#undef XM_FRAC_STEP16
        const uint ka = total_u16 >> 4;
        const uint total_bits = total_u16 << 4;
        const uint base_bit = (uint)lane * total_u16;
        const size_t tk_stride = (size_t)tiles_n * (size_t)total_u16;
        __global const ushort *tw = (__global const ushort *)w_base +
                                    ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * (size_t)total_u16;
        __attribute__((opencl_unroll_hint(1)))
        for (int p = 0; p < p_lim; ++p) {
            xm_fill_tile_u16_slm(tw, slm_tw, total_u16, lane);
            __local const half *xp = xp_blk + (p << 4);
            const float4 xl = convert_float4(vload4(0, xp));
            const float4 xh = convert_float4(vload4(2, xp));
            uint bit_off = base_bit;
            __attribute__((opencl_unroll_hint(1)))
            for (int j = 0; j < 16; ++j) {
                bit_off += ka + ((mask16 >> (uint)j) & 1u);
                const float w = (is_b18 != 0)
                    ? xm_cubic02_f16_from_b6400(xm_bsum_b18_6400(
                          xm_extract_u16_endbit_b18_slm(slm_tw, bit_off, total_bits, total_u16)))
                    : xm_cubic02_f16_from_b6400(xm_bsum_b16_6400(
                          xm_extract_u16_endbit_slm(slm_tw, bit_off, total_bits, total_u16)));
                const int sub = j & 3;
                const int hi = (j >= 8) ? 1 : 0;
                const float xv = (hi == 0)
                    ? ((sub < 2) ? ((sub == 0) ? xl.x : xl.y) : ((sub == 2) ? xh.x : xh.y))
                    : ((sub < 2) ? ((sub == 0) ? xl.z : xl.w) : ((sub == 2) ? xh.z : xh.w));
                if ((j & 4) == 0) a0 = fma(w, xv, a0);
                else              a1 = fma(w, xv, a1);
            }
            tw += tk_stride;
        }
    }
    *acc0 = a0;
    *acc1 = a1;
}

inline int xm_resolve_local_slot(const int e, const int E_total, const int E_loc, const int ep_rank, const int ep_size) {
    if (e < 0 || e >= E_total) return -1;
    if (ep_size > 1) {
        if ((e % ep_size) != ep_rank) return -1;
        const int slot_e = e / ep_size;
        return (slot_e >= 0 && slot_e < E_loc) ? slot_e : -1;
    }
    return (e < E_loc) ? e : -1;
}

inline float xm_reduce_128_proj(
    const float acc0, const float acc1, const int odd,
    const int wg_n0, const int N, const int sg_n, const int sg_k, const int lane,
    __global const half *__restrict Svh, const float g_scale, const int h_out_mode,
    __local float slm_red[4][128], int *out_gn
) {
    const float s0 = acc0 + sub_group_shuffle_xor(acc0, 1);
    const float s1 = acc1 + sub_group_shuffle_xor(acc1, 1);
    const float acc_comb = (odd == 0) ? s0 : s1;
    const int mc16 = (lane >> 1) + ((lane & 1) << 3);
    slm_red[sg_k][sg_n * 16 + mc16] = acc_comb;
    barrier(CLK_LOCAL_MEM_FENCE);
    float val = 0.0f;
    const int c128 = sg_n * 16 + lane;
    const int gn = wg_n0 + c128;
    *out_gn = gn;
    if (h_out_mode == 2) {
        if (sg_k == 0) {
            const float sum4 = (slm_red[0][c128] + slm_red[1][c128])
                             + (slm_red[2][c128] + slm_red[3][c128]);
            slm_red[0][c128] = xm_fwht16_lane(sum4, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_k == 0 && gn < N) {
            const float h128 = xm_h8_row(
                slm_red[0][0 * 16 + lane], slm_red[0][1 * 16 + lane],
                slm_red[0][2 * 16 + lane], slm_red[0][3 * 16 + lane],
                slm_red[0][4 * 16 + lane], slm_red[0][5 * 16 + lane],
                slm_red[0][6 * 16 + lane], slm_red[0][7 * 16 + lane], sg_n);
            val = h128 * (float)Svh[gn] * g_scale;
        }
    } else if (sg_k == 0) {
        float sum4 = (slm_red[0][c128] + slm_red[1][c128])
                   + (slm_red[2][c128] + slm_red[3][c128]);
        if (h_out_mode == 1) {
            sum4 = xm_fwht16_lane(sum4, lane) * XM_INV_SQRT16;
        }
        if (gn < N) {
            val = sum4 * (float)Svh[gn] * g_scale;
        }
    }
    return val;
}

// ---------------------------------------------------------------------------
// Kernel 1: GPU-Driven Zero-Sync Grouped M=1 Gate+Up+SiLU
//   Grid:  (ceil(I_local / 128), P, 1)
//   Local: (512, 1, 1)  (32 SGs of SIMD16: 8 N-tiles x 4 K-slices)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_grouped_m1_gateup_silu(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_topk_ids,
    __global const ushort                   *__restrict d_x_bf16,
    __global ushort                         *__restrict d_exp_act,
    const ulong expert_stride_bytes,
    const uint  suh_stride,
    const uint  svh_stride,
    const int   H,
    const int   I_local,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size,
    const int   top_k
) {
    __local float slm_red[4][128];
    __local float slm_gate[128];
    __local half slm_xf[16][128];
    __local ushort slm_tw[32][96];

    const int wg_n0 = (int)get_group_id(0) * 128;
    const int p     = (int)get_group_id(1);
    if (wg_n0 >= I_local) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int lid  = sg * 16 + lane;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (lid < 128 && wg_n0 + lid < I_local) {
            d_exp_act[(size_t)p * (size_t)I_local + (size_t)(wg_n0 + lid)] = (ushort)0;
        }
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    __global const uchar  *slot_base = d_slab + (ulong)slot_e * expert_stride_bytes;
    __global const ushort *suh_base  = d_suh_all + (size_t)slot_e * (size_t)suh_stride;
    __global const half   *svh_base  = d_svh_all + (size_t)slot_e * (size_t)svh_stride;
    const int tok_idx = (top_k > 0) ? (p / top_k) : 0;
    __global const ushort *x_tok     = d_x_bf16 + (size_t)tok_idx * (size_t)H;

    const int sg_n    = sg & 7;
    const int sg_k    = sg >> 3;
    const int odd     = lane & 1;
    const int tiles_n = I_local >> 4;
    const int tiles_k = H >> 4;
    const int tn      = (wg_n0 >> 4) + sg_n;
    const int n_kblk  = (H + 127) >> 7;
    const int n_j     = (n_kblk + 3) >> 2;
    const int share_x = (int)((meta.gate_flags & XF_MOE_FLAG_SHARE_GU_SUH) != 0u) && (n_kblk <= 16);

    __attribute__((opencl_unroll_hint(1)))
    for (int pj = 0; pj < 2; ++pj) {
        const uint p_off   = (pj == 0) ? meta.gate_off    : meta.up_off;
        const uint p_n16   = (pj == 0) ? meta.gate_n16    : meta.up_n16;
        const uint p_mask  = (pj == 0) ? meta.gate_mask16 : meta.up_mask16;
        const uint p_flags = (pj == 0) ? meta.gate_flags  : meta.up_flags;
        const float p_g    = (pj == 0) ? meta.gate_g      : meta.up_g;
        __global const uchar  *w_p   = slot_base + (ulong)p_off;
        __global const ushort *suh_p = suh_base + (size_t)(pj * H);
        __global const half   *svh_p = svh_base + (size_t)(pj * I_local);

        const int p_b18  = (int)(p_flags & XF_MOE_FLAG_IS_B18);
        const int p_hin  = (int)((p_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
        const int p_hout = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
        const int p_usuh = (int)((p_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);

        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int j0 = 0; j0 < n_j; j0 += 4) {
            const int j_end = min(j0 + 4, n_j);
            if (pj == 0 || !share_x) {
                xm_fill_slm_xf16(slm_xf, j0, j_end, n_kblk, x_tok, suh_p, H, p_usuh, p_hin, sg, lane);
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (tn < tiles_n) {
                __attribute__((opencl_unroll_hint(1)))
                for (int j = j0; j < j_end; ++j) {
                    const int k_blk = j * 4 + sg_k;
                    if (k_blk < n_kblk) {
                        __local const half *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2);
                        xm_accum_kblk(w_p, xp_blk, slm_tw[sg], k_blk << 3, tiles_k, tiles_n, tn,
                                      p_n16, p_mask, p_b18, lane, &acc0, &acc1);
                    }
                }
            }
            if (j_end < n_j && (pj == 0 || !share_x)) barrier(CLK_LOCAL_MEM_FENCE);
        }

        int gn = 0;
        const float val = xm_reduce_128_proj(acc0, acc1, odd, wg_n0, I_local, sg_n, sg_k, lane,
                                             svh_p, p_g, p_hout, slm_red, &gn);
        if (pj == 0) {
            if (sg_k == 0) {
                slm_gate[sg_n * 16 + lane] = xm_bf16_to_f32(xm_f32_to_bf16_rne(val));
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        } else if (sg_k == 0 && gn < I_local) {
            const float gf = slm_gate[sg_n * 16 + lane];
            const float uf = xm_bf16_to_f32(xm_f32_to_bf16_rne(val));
            const float out_f = (gf / (1.0f + exp(-gf))) * uf;
            d_exp_act[(size_t)p * (size_t)I_local + (size_t)gn] = xm_f32_to_bf16_rne(out_f);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: GPU-Driven Zero-Sync Grouped M=1 Down Projection
//   Grid:  (ceil(H / 128), P, 1)
//   Local: (512, 1, 1)  (32 SGs of SIMD16: 8 N-tiles x 4 K-slices)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_grouped_m1_down(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_topk_ids,
    __global const ushort                   *__restrict d_exp_act,
    __global ushort                         *__restrict d_exp_out,
    const ulong expert_stride_bytes,
    const uint  suh_stride,
    const uint  svh_stride,
    const int   H,
    const int   I_local,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_red[4][128];
    __local half slm_xf[16][128];
    __local ushort slm_tw[32][96];

    const int wg_n0 = (int)get_group_id(0) * 128;
    const int p     = (int)get_group_id(1);
    if (wg_n0 >= H) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int lid  = sg * 16 + lane;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (lid < 128 && wg_n0 + lid < H) {
            d_exp_out[(size_t)p * (size_t)H + (size_t)(wg_n0 + lid)] = (ushort)0;
        }
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    __global const uchar  *w_down = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.down_off;
    __global const ushort *suh_d  = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * H);
    __global const half   *svh_d  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(2 * I_local);
    __global const ushort *act_p  = d_exp_act + (size_t)p * (size_t)I_local;

    const int d_b18  = (int)(meta.down_flags & XF_MOE_FLAG_IS_B18);
    const int d_hin  = (int)((meta.down_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int d_hout = (int)((meta.down_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);

    const int sg_n    = sg & 7;
    const int sg_k    = sg >> 3;
    const int odd     = lane & 1;
    const int tiles_n = H >> 4;
    const int tiles_k = I_local >> 4;
    const int tn      = (wg_n0 >> 4) + sg_n;
    const int n_kblk  = (I_local + 127) >> 7;
    const int n_j     = (n_kblk + 3) >> 2;

    float acc0 = 0.0f, acc1 = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int j0 = 0; j0 < n_j; j0 += 4) {
        const int j_end = min(j0 + 4, n_j);
        xm_fill_slm_xf16(slm_xf, j0, j_end, n_kblk, act_p, suh_d, I_local, d_usuh, d_hin, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tn < tiles_n) {
            __attribute__((opencl_unroll_hint(1)))
            for (int j = j0; j < j_end; ++j) {
                const int k_blk = j * 4 + sg_k;
                if (k_blk < n_kblk) {
                    __local const half *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2);
                    xm_accum_kblk(w_down, xp_blk, slm_tw[sg], k_blk << 3, tiles_k, tiles_n, tn,
                                  meta.down_n16, meta.down_mask16, d_b18, lane, &acc0, &acc1);
                }
            }
        }
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE);
    }

    int gn = 0;
    const float out_f = xm_reduce_128_proj(acc0, acc1, odd, wg_n0, H, sg_n, sg_k, lane,
                                           svh_d, meta.down_g, d_hout, slm_red, &gn);
    if (sg_k == 0 && gn < H) {
        d_exp_out[(size_t)p * (size_t)H + (size_t)gn] = xm_f32_to_bf16_rne(out_f);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Flat [n, I] gate + [n, I] up -> [n, I] SiLU(gate) * up (zero repack D2D!)
//   Grid:  (ceil(I / 2048), n, 1), Local: (256, 1, 1)
// ---------------------------------------------------------------------------
__kernel void xefitq_v4_moe_repack_silu_mul(
    __global const ushort *__restrict d_gate, // [n, I] BF16
    __global const ushort *__restrict d_up,   // [n, I] BF16
    __global ushort       *__restrict d_act,  // [n, I] BF16
    const int I
) {
    const int tid  = (int)get_global_id(0);
    const int row  = (int)get_group_id(1);
    const int base = tid << 3;
    if (base >= I) return;
    __global const ushort *gr = d_gate + (size_t)row * (size_t)I;
    __global const ushort *ur = d_up   + (size_t)row * (size_t)I;
    __global ushort       *orow = d_act + (size_t)row * (size_t)I;
    if ((I & 7) == 0 && base + 8 <= I) {
        const uint4 gv = vload4((size_t)tid, (__global const uint *)gr);
        const uint4 uv = vload4((size_t)tid, (__global const uint *)ur);
        ushort ov[8];
        #define XM_SM_PAIR(GW, UW, D0, D1) do { \
            const float _g0 = as_float(((GW) & 0xFFFFu) << 16); \
            const float _u0 = as_float(((UW) & 0xFFFFu) << 16); \
            (D0) = xm_f32_to_bf16_rne((_g0 / (1.0f + exp(-_g0))) * _u0); \
            const float _g1 = as_float((GW) & 0xFFFF0000u); \
            const float _u1 = as_float((UW) & 0xFFFF0000u); \
            (D1) = xm_f32_to_bf16_rne((_g1 / (1.0f + exp(-_g1))) * _u1); \
        } while (0)
        XM_SM_PAIR(gv.x, uv.x, ov[0], ov[1]);
        XM_SM_PAIR(gv.y, uv.y, ov[2], ov[3]);
        XM_SM_PAIR(gv.z, uv.z, ov[4], ov[5]);
        XM_SM_PAIR(gv.w, uv.w, ov[6], ov[7]);
        #undef XM_SM_PAIR
        const uint4 out4 = (uint4)(
            (uint)ov[0] | ((uint)ov[1] << 16),
            (uint)ov[2] | ((uint)ov[3] << 16),
            (uint)ov[4] | ((uint)ov[5] << 16),
            (uint)ov[6] | ((uint)ov[7] << 16));
        vstore4(out4, (size_t)tid, (__global uint *)orow);
    } else {
        for (int j = 0; j < 8; ++j) {
            const int i = base + j;
            if (i < I) {
                const float g = xm_bf16_to_f32(gr[i]);
                const float u = xm_bf16_to_f32(ur[i]);
                orow[i] = xm_f32_to_bf16_rne((g / (1.0f + exp(-g))) * u);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Batched Row Scatter d_src[r, H] -> d_dst[d_dst_idx[r], H]
//   Grid:  (n, 1, 1), Local: (256, 1, 1)
// ---------------------------------------------------------------------------
__kernel void xefitq_v4_moe_scatter_rows(
    __global const ushort *__restrict d_src,     // [n, H] BF16
    __global ushort       *__restrict d_dst,     // [P, H] BF16
    __global const int    *__restrict d_dst_idx, // [n] destination row index p
    const int H
) {
    const int row   = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int dst_p = d_dst_idx[row];
    if (dst_p < 0) return;
    if ((H & 7) == 0) {
        const int n_vec = H >> 3;
        __global const uint4 *s4 = (__global const uint4 *)(d_src + (size_t)row * (size_t)H);
        __global uint4       *d4 = (__global uint4 *)(d_dst + (size_t)dst_p * (size_t)H);
        for (int v = lid; v < n_vec; v += 256) {
            d4[v] = s4[v];
        }
    } else {
        __global const ushort *s = d_src + (size_t)row * (size_t)H;
        __global ushort       *d = d_dst + (size_t)dst_p * (size_t)H;
        for (int h = lid; h < H; h += 256) {
            d[h] = s[h];
        }
    }
}

// ===========================================================================
// Wave 5: Zero-Sync GPU-Driven Bucketed INT8 XMX Prefill MoE (M > grouped_max_m)
// Eliminates host d2h/h2d/sync AND per-expert launch storms (2,304 -> 6 launches/layer!).
// Pure 128-GRF, 0 B spill on bmg_g21 & bmg_g31, 0 FP64.
// ===========================================================================

#define XM_C0_3600_BITS     0x1F6Cu
#define XM_C1_3600_BITS     0x08BFu
#define XM_BIAS_3600        0x3600u
#define XM_SW_3600_F32      0.031926673228f
#define XM_FP32_MAGIC_BIAS  12582912.0f

#ifdef XEFITQ_PORTABLE_CPU
inline ushort xm_f32_to_bf16_hw(const float f) { return xm_f32_to_bf16_rne(f); }
inline void xm_sg_store_uc8(__global uchar *p, const uchar8 v, const int lane) {
    p[0 * 16 + lane] = v.s0; p[1 * 16 + lane] = v.s1;
    p[2 * 16 + lane] = v.s2; p[3 * 16 + lane] = v.s3;
    p[4 * 16 + lane] = v.s4; p[5 * 16 + lane] = v.s5;
    p[6 * 16 + lane] = v.s6; p[7 * 16 + lane] = v.s7;
}
inline ushort8 xm_sg_load_us8(__global const ushort *p, const int lane) {
    return (ushort8)(
        p[0 * 16 + lane], p[1 * 16 + lane], p[2 * 16 + lane], p[3 * 16 + lane],
        p[4 * 16 + lane], p[5 * 16 + lane], p[6 * 16 + lane], p[7 * 16 + lane]);
}
#else
inline ushort xm_f32_to_bf16_hw(const float f) { return intel_convert_bfloat16_as_ushort(f); }
inline void xm_sg_store_uc8(__global uchar *p, const uchar8 v, const int lane) {
    (void)lane;
    intel_sub_group_block_write_uc8(p, v);
}
inline ushort8 xm_sg_load_us8(__global const ushort *p, const int lane) {
    (void)lane;
    return intel_sub_group_block_read_us8(p);
}
#endif

inline float xm_suh_decode(const ushort raw, const int use_suh) {
    return (use_suh == 1) ? xm_bf16_to_f32(raw) : ((use_suh == 2) ? (float)as_half(raw) : 1.0f);
}

inline void xm_rot_vec8(float v[8], const int h_in_mode, const int lane) {
    if (h_in_mode == 2) {
        xm_fwht128_sg16(v, lane);
    } else if (h_in_mode == 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = xm_fwht16_lane(v[j], lane) * XM_INV_SQRT16;
    }
}

inline void xm_zero_a8_row(__global char *op, __global float *d_sx, const int row, const int K, const int sg, const int lane) {
    if (sg == 0 && lane == 0) d_sx[row] = 1e-12f;
    const int n128 = K >> 7;
    const uchar8 z = (uchar8)(0);
    for (int blk = sg; blk < n128; blk += 8) {
        xm_sg_store_uc8((__global uchar *)(op + (blk << 7)), z, lane);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Bucketed Gather + Suh + Hadamard + INT8 ActQ (Gate/Up)
//   Grid:  (P, 1, 1), Local: (128, 1, 1) (8 SGs of SIMD16)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_bucket_actq_s8(
    __global const ushort                   *__restrict d_x_bf16,
    __global const int                      *__restrict d_perm,
    __global const int                      *__restrict d_topk_ids,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global char                           *__restrict d_a8,
    __global float                          *__restrict d_sx,
    const uint suh_stride,
    const int  K,
    const int  top_k,
    const int  pj,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    __local float slm_red[8];
    const int r    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int p    = d_perm[r];
    __global char *op = d_a8 + (size_t)r * (size_t)K;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        xm_zero_a8_row(op, d_sx, r, K, sg, lane);
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_flags = (pj == 0) ? meta.gate_flags : meta.up_flags;
    const int  p_hin   = (int)((p_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int  p_usuh  = (int)((p_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int  tok_idx = (top_k > 0) ? (p / top_k) : 0;
    __global const ushort *xp    = d_x_bf16 + (size_t)tok_idx * (size_t)K;
    __global const ushort *suh_p = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(pj * K);
    const int n128 = K >> 7;

    if (n128 <= 16) {
        float vb[2][8];
        float sg_max = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                const int k0 = blk << 7;
                const ushort8 xr = xm_sg_load_us8(xp + k0, lane);
                const ushort8 sr = (p_usuh != 0) ? xm_sg_load_us8(suh_p + k0, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = xm_bf16_to_f32(xr[j]) * xm_suh_decode(sr[j], p_usuh);
                xm_rot_vec8(v, p_hin, lane);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sg_max = fmax(sg_max, fabs(v[j]));
                    vb[bi][j] = v[j];
                }
            }
        }
        sg_max = sub_group_reduce_max(sg_max);
        if (lane == 0) slm_red[sg] = sg_max;
        barrier(CLK_LOCAL_MEM_FENCE);
        float rmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) rmax = fmax(rmax, slm_red[i]);
        const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
        const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
        if (sg == 0 && lane == 0) d_sx[r] = scale;
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = valid_rmax ? vb[bi][j] : 0.0f;
                    ob[j] = (uchar)(as_uint(fma(val, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu);
                }
                xm_sg_store_uc8((__global uchar *)(op + (blk << 7)), ob, lane);
            }
        }
        return;
    }

    float sg_max = 0.0f;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 xr = xm_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (p_usuh != 0) ? xm_sg_load_us8(suh_p + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = xm_bf16_to_f32(xr[j]) * xm_suh_decode(sr[j], p_usuh);
        xm_rot_vec8(v, p_hin, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sg_max = fmax(sg_max, fabs(v[j]));
    }
    sg_max = sub_group_reduce_max(sg_max);
    if (lane == 0) slm_red[sg] = sg_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) rmax = fmax(rmax, slm_red[i]);
    const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
    const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
    if (sg == 0 && lane == 0) d_sx[r] = scale;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 xr = xm_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (p_usuh != 0) ? xm_sg_load_us8(suh_p + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = xm_bf16_to_f32(xr[j]) * xm_suh_decode(sr[j], p_usuh);
        xm_rot_vec8(v, p_hin, lane);
        uchar8 ob;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = valid_rmax ? v[j] : 0.0f;
            ob[j] = (uchar)(as_uint(fma(val, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu);
        }
        xm_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Bucketed Fused SiLU(gate)*up + Down Suh + Hadamard + INT8 ActQ
//   Grid:  (P, 1, 1), Local: (128, 1, 1) (8 SGs of SIMD16)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_bucket_silu_actq_s8(
    __global const ushort                   *__restrict d_gate,
    __global const ushort                   *__restrict d_up,
    __global const int                      *__restrict d_perm,
    __global const int                      *__restrict d_topk_ids,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global char                           *__restrict d_a8,
    __global float                          *__restrict d_sx,
    const uint suh_stride,
    const int  H,
    const int  I_local,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    __local float slm_red[8];
    const int r    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int p    = d_perm[r];
    __global char *op = d_a8 + (size_t)r * (size_t)I_local;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        xm_zero_a8_row(op, d_sx, r, I_local, sg, lane);
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const int d_hin  = (int)((meta.down_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    __global const ushort *gp    = d_gate + (size_t)r * (size_t)I_local;
    __global const ushort *up    = d_up   + (size_t)r * (size_t)I_local;
    __global const ushort *suh_d = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * H);
    const int n128 = I_local >> 7;

    if (n128 <= 16) {
        float vb[2][8];
        float sg_max = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                const int k0 = blk << 7;
                const ushort8 gr = xm_sg_load_us8(gp + k0, lane);
                const ushort8 ur = xm_sg_load_us8(up + k0, lane);
                const ushort8 sr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + k0, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float gf = xm_bf16_to_f32(gr[j]);
                    const float uf = xm_bf16_to_f32(ur[j]);
                    const float af = xm_bf16_to_f32(xm_f32_to_bf16_rne((gf / (1.0f + exp(-gf))) * uf));
                    v[j] = af * xm_suh_decode(sr[j], d_usuh);
                }
                xm_rot_vec8(v, d_hin, lane);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sg_max = fmax(sg_max, fabs(v[j]));
                    vb[bi][j] = v[j];
                }
            }
        }
        sg_max = sub_group_reduce_max(sg_max);
        if (lane == 0) slm_red[sg] = sg_max;
        barrier(CLK_LOCAL_MEM_FENCE);
        float rmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) rmax = fmax(rmax, slm_red[i]);
        const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
        const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
        if (sg == 0 && lane == 0) d_sx[r] = scale;
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = valid_rmax ? vb[bi][j] : 0.0f;
                    ob[j] = (uchar)(as_uint(fma(val, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu);
                }
                xm_sg_store_uc8((__global uchar *)(op + (blk << 7)), ob, lane);
            }
        }
        return;
    }

    float sg_max = 0.0f;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 gr = xm_sg_load_us8(gp + k0, lane);
        const ushort8 ur = xm_sg_load_us8(up + k0, lane);
        const ushort8 sr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gf = xm_bf16_to_f32(gr[j]);
            const float uf = xm_bf16_to_f32(ur[j]);
            const float af = xm_bf16_to_f32(xm_f32_to_bf16_rne((gf / (1.0f + exp(-gf))) * uf));
            v[j] = af * xm_suh_decode(sr[j], d_usuh);
        }
        xm_rot_vec8(v, d_hin, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sg_max = fmax(sg_max, fabs(v[j]));
    }
    sg_max = sub_group_reduce_max(sg_max);
    if (lane == 0) slm_red[sg] = sg_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) rmax = fmax(rmax, slm_red[i]);
    const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
    const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
    if (sg == 0 && lane == 0) d_sx[r] = scale;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 gr = xm_sg_load_us8(gp + k0, lane);
        const ushort8 ur = xm_sg_load_us8(up + k0, lane);
        const ushort8 sr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gf = xm_bf16_to_f32(gr[j]);
            const float uf = xm_bf16_to_f32(ur[j]);
            const float af = xm_bf16_to_f32(xm_f32_to_bf16_rne((gf / (1.0f + exp(-gf))) * uf));
            v[j] = af * xm_suh_decode(sr[j], d_usuh);
        }
        xm_rot_vec8(v, d_hin, lane);
        uchar8 ob;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = valid_rmax ? v[j] : 0.0f;
            ob[j] = (uchar)(as_uint(fma(val, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu);
        }
        xm_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
    }
}

// ---------------------------------------------------------------------------
// Direct-register VNNI B-operand unpackers for Bucketed XMX M32 (exact match to xefitq_v4_batch_xmx.cl)
// ---------------------------------------------------------------------------
inline uint xm_pack4_lo_from_u32_pairs(const uint p0, const uint p1) {
    return (p0 & 0xFFu) | ((p0 >> 8) & 0xFF00u) | ((p1 & 0xFFu) << 16) | ((p1 & 0xFF0000u) << 8);
}

inline uint xm_pair_bias_3600_u32(const uint b0, const uint b1) {
    const half2 c_h  = (half2)(as_half((ushort)XM_C_H_BITS), as_half((ushort)XM_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)XM_D_H_BITS), as_half((ushort)XM_D_H_BITS));
    const half2 c0_s = (half2)(as_half((ushort)XM_C0_3600_BITS), as_half((ushort)XM_C0_3600_BITS));
    const half2 c1_s = (half2)(as_half((ushort)XM_C1_3600_BITS), as_half((ushort)XM_C1_3600_BITS));
    const half2 bias = (half2)(as_half((ushort)XM_BIAS_3600), as_half((ushort)XM_BIAS_3600));
    const half2 t    = fma(as_half2(b0 | (b1 << 16)), c_h, d_h);
    return as_uint(fma(t, fma(c1_s, t * t, c0_s), bias));
}

inline uint xm_quad_s8_3600(const ushort s0, const ushort s1, const ushort s2, const ushort s3) {
    const uint b0 = xm_bsum_b16_6400(s0);
    const uint b1 = xm_bsum_b16_6400(s1);
    const uint b2 = xm_bsum_b16_6400(s2);
    const uint b3 = xm_bsum_b16_6400(s3);
    return xm_pack4_lo_from_u32_pairs(xm_pair_bias_3600_u32(b0, b1), xm_pair_bias_3600_u32(b2, b3));
}

inline uint xm_rotl4_lane(uint v, const int lane) {
    const uint p1 = sub_group_shuffle_xor(v, 3);
    v = (((lane ^ (lane >> 1)) & 1) != 0) ? p1 : v;
    const uint p2 = sub_group_shuffle_xor(v, 6);
    v = ((((lane >> 1) ^ (lane >> 2)) & 1) != 0) ? p2 : v;
    const uint p3 = sub_group_shuffle_xor(v, 12);
    v = ((((lane >> 2) ^ (lane >> 3)) & 1) != 0) ? p3 : v;
    return v;
}

inline int4 xm_quads_to_vnni_col(const uint c0_lo, const uint c0_hi,
                                 const uint c1_lo, const uint c1_hi,
                                 const int lane) {
    const int odd = lane & 1;
    const uint recv_lo = sub_group_shuffle_xor((odd == 0) ? c1_lo : c0_lo, 1);
    const uint recv_hi = sub_group_shuffle_xor((odd == 0) ? c1_hi : c0_hi, 1);
    const uint q0 = (odd == 0) ? c0_lo : recv_lo;
    const uint q1 = (odd == 0) ? recv_lo : c1_lo;
    const uint q2 = (odd == 0) ? c0_hi : recv_hi;
    const uint q3 = (odd == 0) ? recv_hi : c1_hi;
    return (int4)(
        as_int(xm_rotl4_lane(q0, lane)),
        as_int(xm_rotl4_lane(q1, lane)),
        as_int(xm_rotl4_lane(q2, lane)),
        as_int(xm_rotl4_lane(q3, lane)));
}

inline float xm_h4(const float v0, const float v1, const float v2, const float v3, const int s) {
    const float a0 = v0 + ((s & 1) ? -v1 : v1);
    const float a1 = v2 + ((s & 1) ? -v3 : v3);
    return a0 + ((s & 2) ? -a1 : a1);
}

inline uint xm_wrap_idx(const uint idx, const uint n) { return (idx >= n) ? (idx - n) : idx; }

inline int4 xm_unpack_k4_raw(const uint2 raw, const int lane) {
    const uint w0   = rotate(raw.x, 16u);
    const uint w1   = rotate(raw.y, 16u);
    const uint prev = xm_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane);
    const uint c0_lo = xm_quad_s8_3600(
        xm_extract_k4_b16(w0, prev, 28u), xm_extract_k4_b16(w0, prev, 24u),
        xm_extract_k4_b16(w1, w0,   28u), xm_extract_k4_b16(w1, w0,   24u));
    const uint c0_hi = xm_quad_s8_3600(
        xm_extract_k4_b16(w0, prev, 20u), xm_extract_k4_b16(w0, prev, 16u),
        xm_extract_k4_b16(w1, w0,   20u), xm_extract_k4_b16(w1, w0,   16u));
    const uint c1_lo = xm_quad_s8_3600(
        xm_extract_k4_b16(w0, prev, 12u), xm_extract_k4_b16(w0, prev,  8u),
        xm_extract_k4_b16(w1, w0,   12u), xm_extract_k4_b16(w1, w0,    8u));
    const uint c1_hi = xm_quad_s8_3600(
        xm_extract_k4_b16(w0, prev,  4u), xm_extract_k4_b16(w0, prev,  0u),
        xm_extract_k4_b16(w1, w0,    4u), xm_extract_k4_b16(w1, w0,    0u));
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xm_unpack_k4_vnni(__global const uint *__restrict tw, const int lane) {
    return xm_unpack_k4_raw(vload2((size_t)lane, tw), lane);
}

#define XM_SHL96_STEP(HI, MI, LO, KA, M16, J, OUT) \
    do { \
        const uint _k = (KA) + (((M16) >> (J)) & 1u); \
        const uint _r = 32u - _k; \
        (HI) = ((HI) << _k) | ((MI) >> _r); \
        (MI) = ((MI) << _k) | ((LO) >> _r); \
        (LO) = (LO) << _k; \
        (OUT) = (ushort)((HI) >> 16); \
    } while (0)

inline int4 xm_unpack_generic_u16_vnni(
    __global const ushort *__restrict tw,
    const uint n16,
    const uint w0_i, const uint boff16, const uint rsh16, const uint nz_mask16,
    const uint ka, const uint m16, const int lane
) {
    const uint w1_i = xm_wrap_idx(w0_i + 1u, n16);
    const uint w2_i = xm_wrap_idx(w1_i + 1u, n16);
    const uint w3_i = xm_wrap_idx(w2_i + 1u, n16);
    const uint w4_i = xm_wrap_idx(w3_i + 1u, n16);
    const uint w5_i = xm_wrap_idx(w4_i + 1u, n16);
    const uint w6_i = xm_wrap_idx(w5_i + 1u, n16);
    const uint a0 = ((uint)tw[w0_i] << 16) | (uint)tw[w1_i];
    const uint a1 = ((uint)tw[w2_i] << 16) | (uint)tw[w3_i];
    const uint a2 = ((uint)tw[w4_i] << 16) | (uint)tw[w5_i];
    const uint a3 = ((uint)tw[w6_i] << 16);
    uint hi = (a0 << boff16) | ((a1 >> rsh16) & nz_mask16);
    uint mi = (a1 << boff16) | ((a2 >> rsh16) & nz_mask16);
    uint lo = (a2 << boff16) | ((a3 >> rsh16) & nz_mask16);
    ushort s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  0u, s0);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  1u, s1);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  2u, s2);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  3u, s3);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  4u, s4);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  5u, s5);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  6u, s6);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  7u, s7);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  8u, s8);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  9u, s9);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 10u, s10);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 11u, s11);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 12u, s12);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 13u, s13);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 14u, s14);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 15u, s15);
    const uint c0_lo = xm_quad_s8_3600(s0, s1, s8,  s9);
    const uint c0_hi = xm_quad_s8_3600(s2, s3, s10, s11);
    const uint c1_lo = xm_quad_s8_3600(s4, s5, s12, s13);
    const uint c1_hi = xm_quad_s8_3600(s6, s7, s14, s15);
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}
#undef XM_SHL96_STEP

#ifdef XEFITQ_PORTABLE_CPU
inline int8 xm_cpu_dpas_col(__global const char *A_i8, const int P, const int K,
                            const int m0, const int k0, const int4 b_lo, const int4 b_hi, int8 acc) {
    const uint bw[8] = {
        as_uint(b_lo.s0), as_uint(b_lo.s1), as_uint(b_lo.s2), as_uint(b_lo.s3),
        as_uint(b_hi.s0), as_uint(b_hi.s1), as_uint(b_hi.s2), as_uint(b_hi.s3)
    };
    int r[8] = { acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7 };
    for (int mi = 0; mi < 8; ++mi) {
        const int gm = m0 + mi;
        if (gm < P) {
            int s = r[mi];
            __global const char *ap = A_i8 + (long)gm * K + k0;
            for (int d = 0; d < 8; ++d) {
                const uint pk = bw[d];
                s += (int)ap[d * 4 + 0] * (int)(char)(pk & 0xFFu);
                s += (int)ap[d * 4 + 1] * (int)(char)((pk >> 8) & 0xFFu);
                s += (int)ap[d * 4 + 2] * (int)(char)((pk >> 16) & 0xFFu);
                s += (int)ap[d * 4 + 3] * (int)(char)((pk >> 24) & 0xFFu);
            }
            r[mi] = s;
        }
    }
    return (int8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}
#define XM_M32_DPAS_BODY \
    c0 = xm_cpu_dpas_col(d_a8, P, K, row0 +  0, kt << 4, b_lo, b_hi, c0); \
    if (nr >  8) c1 = xm_cpu_dpas_col(d_a8, P, K, row0 +  8, kt << 4, b_lo, b_hi, c1); \
    if (nr > 16) c2 = xm_cpu_dpas_col(d_a8, P, K, row0 + 16, kt << 4, b_lo, b_hi, c2); \
    if (nr > 24) c3 = xm_cpu_dpas_col(d_a8, P, K, row0 + 24, kt << 4, b_lo, b_hi, c3);
#define XM_BLOCK_WRITE8(Y, N, P, COLX, ROW0, OB) \
    do { for (int _rr = 0; _rr < 8; ++_rr) (Y)[(long)((ROW0) + _rr) * (N) + (COLX) + lane] = (OB)[_rr]; } while (0)
#else
#define XM_M32_DPAS_BODY \
    { \
        const int8 _b = (int8)(b_lo, b_hi); \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0), _a0); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, c0); \
        if (nr >  8) c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, c1); \
        if (nr > 16) c2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, c2); \
        if (nr > 24) c3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, c3); \
    }
#define XM_BLOCK_WRITE8(Y, N, P, COLX, ROW0, OB) \
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)(Y), (N) * 2, (P), (N) * 2, (int2)((COLX), (ROW0)), (OB))
#endif

#define XM_REDUCE_K_I8(C_VEC, SLMI) \
    do { \
        if (sg_k != 0) { \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) (SLMI)[sg_k - 1][sg_n][_e][lane] = (C_VEC)[_e]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg_k == 0) { \
            _Pragma("unroll") \
            for (int _ks = 0; _ks < 3; ++_ks) { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) (C_VEC)[_e] += (SLMI)[_ks][sg_n][_e][lane]; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } while (0)

#define XM_EPI_CHUNK_BUCKET(F_VEC, ROFF) \
    do { \
        if ((ROFF) < nr) { \
            if (p_hout == 2) { \
                if (sg_k == 0) { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) slm_f[sg_n][_e][lane] = (F_VEC)[_e]; \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
                if (sg_k == 0) { \
                    const int _p0 = sn << 1; \
                    const int _p1 = _p0 + 1; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _fa = slm_f[_p0][_e][lane]; \
                        const float _fb = slm_f[_p1][_e][lane]; \
                        const float _t  = (odd_n == 0) ? (_fa + _fb) : (_fa - _fb); \
                        slm_h[sg_n][_e][lane] = xm_fwht16_lane(_t, lane); \
                    } \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
                if (sg_k == 0 && live_n) { \
                    if (fast_st && ((ROFF) + 8 <= nr)) { \
                        const float8 _scv = vload8(0, d_sx + row0 + (ROFF)) * k_h128; \
                        ushort _y[8]; \
                        _Pragma("unroll") \
                        for (int _e = 0; _e < 8; ++_e) { \
                            const float _h = xm_h4(slm_h[odd_n + 0][_e][lane], slm_h[odd_n + 2][_e][lane], \
                                                   slm_h[odd_n + 4][_e][lane], slm_h[odd_n + 6][_e][lane], sn); \
                            _y[_e] = xm_f32_to_bf16_hw(_h * (_scv[_e] * sv)); \
                        } \
                        XM_BLOCK_WRITE8(Y_out, N, P, n0, row0 + (ROFF), _y); \
                    } else if (ok_col) { \
                        _Pragma("unroll") \
                        for (int _e = 0; _e < 8; ++_e) { \
                            const int _rl = (ROFF) + _e; \
                            if (_rl < nr) { \
                                const int _gm = row0 + _rl; \
                                const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                                const float _h = xm_h4(slm_h[odd_n + 0][_e][lane], slm_h[odd_n + 2][_e][lane], \
                                                       slm_h[odd_n + 4][_e][lane], slm_h[odd_n + 6][_e][lane], sn); \
                                Y_out[(long)_dst_r * N + col] = xm_f32_to_bf16_hw(_h * (d_sx[_gm] * k_h128 * sv)); \
                            } \
                        } \
                    } \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
            } else if (sg_k == 0 && live_n && ok_col) { \
                const float _ksc = (p_hout == 1) ? (w_scale * XM_INV_SQRT16) : w_scale; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _rl = (ROFF) + _e; \
                    if (_rl < nr) { \
                        const int _gm = row0 + _rl; \
                        const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                        float _v = (F_VEC)[_e]; \
                        if (p_hout == 1) _v = xm_fwht16_lane(_v, lane); \
                        Y_out[(long)_dst_r * N + col] = xm_f32_to_bf16_hw(_v * (d_sx[_gm] * _ksc * sv)); \
                    } \
                } \
            } \
        } \
    } while (0)

// ---------------------------------------------------------------------------
// Kernel 7 & 8: Zero-Sync Bucketed INT8 XMX M32 MoE (K4 fast + generic B=16)
//   Grid:  (ceil(N / 128), max_tiles, proj_cnt), Local: (512, 1, 1)
// ---------------------------------------------------------------------------
#define XM_DEFINE_BUCKET_XMX_M32(KNAME, IS_K4) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global ushort                         *__restrict d_out, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   proj_base, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_f[8][8][16]; \
    __local float slm_h[8][8][16]; \
    __local int   slm_i[3][8][8][16]; \
    const int wg_x = (int)get_group_id(0); \
    const int t    = (int)get_group_id(1); \
    const int gz   = (int)get_group_id(2); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int sg_n = sg & 7; \
    const int sg_k = sg >> 3; \
    const int pj   = proj_base + gz; \
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        if (pj == 2) { \
            const int lid = sg * 16 + lane; \
            const int col = wg_x * 128 + (lid & 127); \
            if (col < N) { \
                for (int rr = (lid >> 7); rr < nr; rr += 4) { \
                    const int gm = row0 + rr; \
                    const int dst_r = (d_perm != 0) ? d_perm[gm] : gm; \
                    Y_out[(long)dst_r * N + col] = (ushort)0; \
                } \
            } \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off); \
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags); \
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g); \
    const int p_hout   = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u); \
    const float w_scale = XM_SW_3600_F32 * p_g; \
    const float k_h128  = w_scale * XM_INV_SQRT128; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off; \
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local); \
    const int sn     = sg_n >> 1; \
    const int odd_n  = sg_n & 1; \
    const int n_tile = wg_x * 8 + sg_n; \
    const int n0     = n_tile << 4; \
    const int col    = n0 + lane; \
    const bool live_n = (n0 < N); \
    const bool ok_col = (col < N); \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
    if (live_n) { \
        if (IS_K4) { \
            __global const uint *tw_base = (__global const uint *)w_base; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = sg_k * 2; kt < k_tiles; kt += 8) { \
                const int4 b_lo = xm_unpack_k4_vnni(tw_base + ((long)kt * n_tiles_n + n_tile) * 32L, lane); \
                const int4 b_hi = xm_unpack_k4_vnni(tw_base + ((long)(kt + 1) * n_tiles_n + n_tile) * 32L, lane); \
                XM_M32_DPAS_BODY \
            } \
        } else { \
            const uint n16 = (pj == 0) ? meta.gate_n16 : ((pj == 1) ? meta.up_n16 : meta.down_n16); \
            const uint m16 = (pj == 0) ? meta.gate_mask16 : ((pj == 1) ? meta.up_mask16 : meta.down_mask16); \
            const uint ka  = n16 >> 4; \
            const uint sb  = (lane == 0) ? (n16 * 16u - 16u) : ((uint)lane * n16 - 16u); \
            const uint w0i = sb >> 4; \
            const uint boff16 = sb & 15u; \
            const uint rsh16  = (32u - boff16) & 31u; \
            const uint nz16   = (uint)(-(int)(boff16 != 0u)); \
            __global const ushort *tw_base = (__global const ushort *)w_base; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = sg_k * 2; kt < k_tiles; kt += 8) { \
                const int4 b_lo = xm_unpack_generic_u16_vnni(tw_base + ((long)kt * n_tiles_n + n_tile) * (long)n16, \
                                                             n16, w0i, boff16, rsh16, nz16, ka, m16, lane); \
                const int4 b_hi = xm_unpack_generic_u16_vnni(tw_base + ((long)(kt + 1) * n_tiles_n + n_tile) * (long)n16, \
                                                             n16, w0i, boff16, rsh16, nz16, ka, m16, lane); \
                XM_M32_DPAS_BODY \
            } \
        } \
    } \
    XM_REDUCE_K_I8(c0, slm_i); \
    if (nr >  8) XM_REDUCE_K_I8(c1, slm_i); \
    if (nr > 16) XM_REDUCE_K_I8(c2, slm_i); \
    if (nr > 24) XM_REDUCE_K_I8(c3, slm_i); \
    const float sv = ok_col ? (float)svh_p[col] : 0.0f; \
    const bool fast_st = (d_perm == 0) && ((N & 31) == 0) && ((n0 & 3) == 0) && (wg_x * 128 + sn * 32 + 32 <= N); \
    const float8 f0 = convert_float8(c0); \
    XM_EPI_CHUNK_BUCKET(f0,  0); \
    if (nr >  8) { const float8 f1 = convert_float8(c1); XM_EPI_CHUNK_BUCKET(f1,  8); } \
    if (nr > 16) { const float8 f2 = convert_float8(c2); XM_EPI_CHUNK_BUCKET(f2, 16); } \
    if (nr > 24) { const float8 f3 = convert_float8(c3); XM_EPI_CHUNK_BUCKET(f3, 24); } \
}

XM_DEFINE_BUCKET_XMX_M32(xefitq_v4_moe_bucket_xmx_m32_k4,      1)
XM_DEFINE_BUCKET_XMX_M32(xefitq_v4_moe_bucket_xmx_m32_generic, 0)

// ---------------------------------------------------------------------------
// Kernel 9: Zero-Sync Bucketed INT8 XMX M64 K4 (halves weight reads at pp2048/pp4096)
//   Grid:  (ceil(N / 128), max_tiles, proj_cnt), Local: (512, 1, 1)
// ---------------------------------------------------------------------------
#ifdef XEFITQ_PORTABLE_CPU
#define XM_M64_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        C0 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  0, kt << 4, b_lo, b_hi, C0); \
        if (nr > (ROFF_BASE) +  8) C1 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  8, kt << 4, b_lo, b_hi, C1); \
        if (nr > (ROFF_BASE) + 16) C2 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 16, kt << 4, b_lo, b_hi, C2); \
        if (nr > (ROFF_BASE) + 24) C3 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 24, kt << 4, b_lo, b_hi, C3); \
    }
#else
#define XM_M64_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        const int8 _b = (int8)(b_lo, b_hi); \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0 + (ROFF_BASE)), _a0); \
        C0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, C0); \
        if (nr > (ROFF_BASE) +  8) C1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, C1); \
        if (nr > (ROFF_BASE) + 16) C2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, C2); \
        if (nr > (ROFF_BASE) + 24) C3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, C3); \
    }
#endif

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m64_k4(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_tiles,
    __global const int                      *__restrict d_ntiles,
    __global const int                      *__restrict d_perm,
    __global const char                     *__restrict d_a8,
    __global const float                    *__restrict d_sx,
    __global ushort                         *__restrict d_out,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   P,
    const int   K,
    const int   N,
    const int   I_local,
    const int   proj_base,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_f[8][8][16];
    __local float slm_h[8][8][16];
    __local int   slm_i[3][8][8][16];
    const int wg_x = (int)get_group_id(0);
    const int t    = (int)get_group_id(1);
    const int gz   = (int)get_group_id(2);
    if (t >= d_ntiles[0]) return;
    const int e    = d_tiles[3 * t + 0];
    const int row0 = d_tiles[3 * t + 1];
    const int nr   = d_tiles[3 * t + 2];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_n = sg & 7;
    const int sg_k = sg >> 3;
    const int pj   = proj_base + gz;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (pj == 2) {
            const int lid = sg * 16 + lane;
            const int col = wg_x * 128 + (lid & 127);
            if (col < N) {
                for (int rr = (lid >> 7); rr < nr; rr += 4) {
                    const int gm = row0 + rr;
                    const int dst_r = (d_perm != 0) ? d_perm[gm] : gm;
                    Y_out[(long)dst_r * N + col] = (ushort)0;
                }
            }
        }
        return;
    }
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const float w_scale = XM_SW_3600_F32 * p_g;
    const float k_h128  = w_scale * XM_INV_SQRT128;
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off;
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local);
    const int sn     = sg_n >> 1;
    const int odd_n  = sg_n & 1;
    const int n_tile = wg_x * 8 + sg_n;
    const int n0     = n_tile << 4;
    const int col    = n0 + lane;
    const bool live_n = (n0 < N);
    const bool ok_col = (col < N);
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    if (live_n) {
        __global const uint *tw_base = (__global const uint *)w_base;
        __attribute__((opencl_unroll_hint(1)))
        for (int kt = sg_k * 2; kt < k_tiles; kt += 8) {
            const int4 b_lo = xm_unpack_k4_vnni(tw_base + ((long)kt * n_tiles_n + n_tile) * 32L, lane);
            const int4 b_hi = xm_unpack_k4_vnni(tw_base + ((long)(kt + 1) * n_tiles_n + n_tile) * 32L, lane);
            XM_M64_DPAS_HALF(c0, c1, c2, c3,  0,  0);
            XM_M64_DPAS_HALF(c4, c5, c6, c7, 32, 32);
        }
    }
    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 31) == 0) && ((n0 & 3) == 0) && (wg_x * 128 + sn * 32 + 32 <= N);
    XM_REDUCE_K_I8(c0, slm_i);
    if (nr >  8) XM_REDUCE_K_I8(c1, slm_i);
    if (nr > 16) XM_REDUCE_K_I8(c2, slm_i);
    if (nr > 24) XM_REDUCE_K_I8(c3, slm_i);
    { const float8 f0 = convert_float8(c0); XM_EPI_CHUNK_BUCKET(f0,  0); }
    if (nr >  8) { const float8 f1 = convert_float8(c1); XM_EPI_CHUNK_BUCKET(f1,  8); }
    if (nr > 16) { const float8 f2 = convert_float8(c2); XM_EPI_CHUNK_BUCKET(f2, 16); }
    if (nr > 24) { const float8 f3 = convert_float8(c3); XM_EPI_CHUNK_BUCKET(f3, 24); }
    if (nr > 32) {
        XM_REDUCE_K_I8(c4, slm_i);
        if (nr > 40) XM_REDUCE_K_I8(c5, slm_i);
        if (nr > 48) XM_REDUCE_K_I8(c6, slm_i);
        if (nr > 56) XM_REDUCE_K_I8(c7, slm_i);
        { const float8 f4 = convert_float8(c4); XM_EPI_CHUNK_BUCKET(f4, 32); }
        if (nr > 40) { const float8 f5 = convert_float8(c5); XM_EPI_CHUNK_BUCKET(f5, 40); }
        if (nr > 48) { const float8 f6 = convert_float8(c6); XM_EPI_CHUNK_BUCKET(f6, 48); }
        if (nr > 56) { const float8 f7 = convert_float8(c7); XM_EPI_CHUNK_BUCKET(f7, 56); }
    }
}
#undef XM_M64_DPAS_HALF

// ---------------------------------------------------------------------------
// Kernel 10: Zero-K-Split Bucketed INT8 XMX M64xN512 K4 (0 K-reduce barriers,
//   4x fewer A reads on N=512 gate/up, contiguous n_tile DRAM access,
//   1-stage vload2 software pipeline + A_i8 32r16x2c prefetch, H16-first epilogue)
//   Grid:  (N / 512, max_tiles, proj_cnt), Local: (512, 1, 1)  [requires N % 512 == 0]
// ---------------------------------------------------------------------------
#ifdef XEFITQ_PORTABLE_CPU
#define XM_N512_PREFETCH_A(KT_POS) ((void)0)
#else
#define XM_N512_PREFETCH_A(KT_POS) \
    do { \
        if (sg < 2 && (sg * 32) < nr) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)d_a8, K, P, K, (int2)((KT_POS) << 3, row0 + sg * 32)); \
        } \
    } while (0)
#endif

#define XM_N512_FLUSH8(C_VEC, RB) \
    do { \
        if (nr > (RB)) { \
            const float8 _fv = convert_float8(C_VEC); \
            if (p_hout == 2) { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) slm_f[hb][sg_n][_e][lane] = _fv[_e]; \
                barrier(CLK_LOCAL_MEM_FENCE); \
                { \
                    const int _p0 = sn << 1; \
                    const int _p1 = _p0 + 1; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _fa = slm_f[hb][_p0][_e][lane]; \
                        const float _fb = slm_f[hb][_p1][_e][lane]; \
                        const float _t  = (odd_n == 0) ? (_fa + _fb) : (_fa - _fb); \
                        slm_h[hb][sg_n][_e][lane] = xm_fwht16_lane(_t, lane); \
                    } \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
                if (fast_st && ((RB) + 8 <= nr)) { \
                    const float8 _scv = vload8(0, d_sx + row0 + (RB)) * k_h128; \
                    ushort _y[8]; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _h = xm_h4(slm_h[hb][odd_n + 0][_e][lane], slm_h[hb][odd_n + 2][_e][lane], \
                                               slm_h[hb][odd_n + 4][_e][lane], slm_h[hb][odd_n + 6][_e][lane], sn); \
                        _y[_e] = xm_f32_to_bf16_hw(_h * (_scv[_e] * sv)); \
                    } \
                    XM_BLOCK_WRITE8(Y_out, N, P, n0, row0 + (RB), _y); \
                } else if (ok_col) { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const int _rl = (RB) + _e; \
                        if (_rl < nr) { \
                            const int _gm = row0 + _rl; \
                            const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                            const float _h = xm_h4(slm_h[hb][odd_n + 0][_e][lane], slm_h[hb][odd_n + 2][_e][lane], \
                                                   slm_h[hb][odd_n + 4][_e][lane], slm_h[hb][odd_n + 6][_e][lane], sn); \
                            Y_out[(long)_dst_r * N + col] = xm_f32_to_bf16_hw(_h * (d_sx[_gm] * k_h128 * sv)); \
                        } \
                    } \
                } \
                if ((RB) + 8 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
            } else if (ok_col) { \
                const float _ksc = (p_hout == 1) ? (w_scale * XM_INV_SQRT16) : w_scale; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _rl = (RB) + _e; \
                    if (_rl < nr) { \
                        const int _gm = row0 + _rl; \
                        const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                        float _v = _fv[_e]; \
                        if (p_hout == 1) _v = xm_fwht16_lane(_v, lane); \
                        Y_out[(long)_dst_r * N + col] = xm_f32_to_bf16_hw(_v * (d_sx[_gm] * _ksc * sv)); \
                    } \
                } \
            } \
        } \
    } while (0)

#ifdef XEFITQ_PORTABLE_CPU
#define XM_N512_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        C0 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  0, kt << 4, b_lo, b_hi, C0); \
        if (nr > (ROFF_BASE) +  8) C1 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  8, kt << 4, b_lo, b_hi, C1); \
        if (nr > (ROFF_BASE) + 16) C2 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 16, kt << 4, b_lo, b_hi, C2); \
        if (nr > (ROFF_BASE) + 24) C3 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 24, kt << 4, b_lo, b_hi, C3); \
    }
#else
#define XM_N512_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        const int8 _b = (int8)(b_lo, b_hi); \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0 + (ROFF_BASE)), _a0); \
        C0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, C0); \
        if (nr > (ROFF_BASE) +  8) C1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, C1); \
        if (nr > (ROFF_BASE) + 16) C2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, C2); \
        if (nr > (ROFF_BASE) + 24) C3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, C3); \
    }
#endif

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m64_n512_k4(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_tiles,
    __global const int                      *__restrict d_ntiles,
    __global const int                      *__restrict d_perm,
    __global const char                     *__restrict d_a8,
    __global const float                    *__restrict d_sx,
    __global ushort                         *__restrict d_out,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   P,
    const int   K,
    const int   N,
    const int   I_local,
    const int   proj_base,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_f[4][8][8][16]; // 16 KiB
    __local float slm_h[4][8][8][16]; // 16 KiB (total 32 KiB, exact 0-ULP H2->H16->H4)
    const int wg_x = (int)get_group_id(0);
    const int t    = (int)get_group_id(1);
    const int gz   = (int)get_group_id(2);
    if (t >= d_ntiles[0]) return;
    const int e    = d_tiles[3 * t + 0];
    const int row0 = d_tiles[3 * t + 1];
    const int nr   = d_tiles[3 * t + 2];
    if (nr <= 0) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int hb    = sg >> 3;
    const int sg_n  = sg & 7;
    const int sn    = sg_n >> 1;
    const int odd_n = sg_n & 1;
    const int pj    = proj_base + gz;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (pj == 2) {
            const int col = wg_x * 512 + sg * 16 + lane;
            if (col < N) {
                for (int rr = 0; rr < nr; ++rr) {
                    const int gm = row0 + rr;
                    const int dst_r = (d_perm != 0) ? d_perm[gm] : gm;
                    Y_out[(long)dst_r * N + col] = (ushort)0;
                }
            }
        }
        return;
    }
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const float w_scale = XM_SW_3600_F32 * p_g;
    const float k_h128  = w_scale * XM_INV_SQRT128;
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off;
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local);
    const int n_tile    = wg_x * 32 + sg;
    const int n0        = n_tile << 4;
    const int col       = n0 + lane;
    const bool ok_col   = (col < N);
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;
    const long tw_step  = (long)n_tiles_n * 32L;
    __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 32L;

    XM_N512_PREFETCH_A(0);
    uint2 raw_lo = vload2((size_t)lane, tw_p);
    uint2 raw_hi = vload2((size_t)lane, tw_p + tw_step);

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    __attribute__((opencl_unroll_hint(1)))
    for (int kt = 0; kt < k_tiles; kt += 2) {
        if ((kt & 3) == 0 && (kt + 4 < k_tiles)) {
            XM_N512_PREFETCH_A(kt + 4);
        }
        uint2 n_lo = raw_lo, n_hi = raw_hi;
        if (kt + 2 < k_tiles) {
            __global const uint *tw_next = tw_p + (long)(kt + 2) * tw_step;
            n_lo = vload2((size_t)lane, tw_next);
            n_hi = vload2((size_t)lane, tw_next + tw_step);
        }
        const int4 b_lo = xm_unpack_k4_raw(raw_lo, lane);
        const int4 b_hi = xm_unpack_k4_raw(raw_hi, lane);
        XM_N512_DPAS_HALF(c0, c1, c2, c3,  0,  0);
        XM_N512_DPAS_HALF(c4, c5, c6, c7, 32, 32);
        raw_lo = n_lo;
        raw_hi = n_hi;
    }

    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 15) == 0) && (n0 + 16 <= N);
    XM_N512_FLUSH8(c0,  0); XM_N512_FLUSH8(c1,  8);
    XM_N512_FLUSH8(c2, 16); XM_N512_FLUSH8(c3, 24);
    XM_N512_FLUSH8(c4, 32); XM_N512_FLUSH8(c5, 40);
    XM_N512_FLUSH8(c6, 48); XM_N512_FLUSH8(c7, 56);
}
#undef XM_N512_DPAS_HALF
#undef XM_N512_PREFETCH_A

// ---------------------------------------------------------------------------
// Kernel 11: Zero-K-Split Bucketed INT8 XMX M64xN512 K3 (n16=48, 3.000 bpw)
//   Exact twin of m64_n512_k4 with 24 uint32/tile K=3 direct-register unpack.
//   Grid:  (N / 512, max_tiles, proj_cnt), Local: (512, 1, 1)  [requires N % 512 == 0]
// ---------------------------------------------------------------------------
inline uint2 xm_load_k3_raw(__global const uint *__restrict tw32, const int lane) {
    const int odd = lane & 1;
    const int p3  = (lane >> 1) * 3;
    return (uint2)(tw32[p3 + odd], tw32[p3 + odd + 1]);
}

inline int4 xm_unpack_k3_raw(const uint2 raw, const int lane) {
    const int odd = lane & 1;
    const uint w0 = raw.x;
    const uint w1 = raw.y;
    const uint u0 = (odd != 0) ? (w0 >> 16)       : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu)   : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)       : (w1 & 0xFFFFu);
    const uint up = xm_shfl_prev_u32(u2, sub_group_broadcast(u2, 15u), lane);
    const uint hi = (up << 16) | u0;
    const uint lo = (u1 << 16) | u2;
    const uint c0_lo = xm_quad_s8_3600(
        (ushort)(hi >> 13), (ushort)(hi >> 10),
        (ushort)((u0 << 11) | (u1 >> 5)), (ushort)((u0 << 14) | (u1 >> 2)));
    const uint c0_hi = xm_quad_s8_3600(
        (ushort)(hi >>  7), (ushort)(hi >>  4),
        (ushort)(lo >> 15), (ushort)(lo >> 12));
    const uint c1_lo = xm_quad_s8_3600(
        (ushort)(hi >>  1), (ushort)((hi << 2) | (u1 >> 14)),
        (ushort)(lo >>  9), (ushort)(lo >>  6));
    const uint c1_hi = xm_quad_s8_3600(
        (ushort)((u0 << 5) | (u1 >> 11)), (ushort)((u0 << 8) | (u1 >> 8)),
        (ushort)(lo >>  3), (ushort)(lo >>  0));
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

#ifdef XEFITQ_PORTABLE_CPU
#define XM_N512K3_PREFETCH_A(KT_POS) ((void)0)
#define XM_N512K3_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        C0 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  0, kt << 4, b_lo, b_hi, C0); \
        if (nr > (ROFF_BASE) +  8) C1 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  8, kt << 4, b_lo, b_hi, C1); \
        if (nr > (ROFF_BASE) + 16) C2 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 16, kt << 4, b_lo, b_hi, C2); \
        if (nr > (ROFF_BASE) + 24) C3 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 24, kt << 4, b_lo, b_hi, C3); \
    }
#else
#define XM_N512K3_PREFETCH_A(KT_POS) \
    do { \
        if (sg < 2 && (sg * 32) < nr) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)d_a8, K, P, K, (int2)((KT_POS) << 3, row0 + sg * 32)); \
        } \
    } while (0)
#define XM_N512K3_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        const int8 _b = (int8)(b_lo, b_hi); \
        { ushort _a0[16]; \
          intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0 + (ROFF_BASE)), _a0); \
          C0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, C0); \
          if (nr > (ROFF_BASE) +  8) C1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, C1); } \
        if (nr > (ROFF_BASE) + 16) { ushort _a1[16]; \
          intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0 + (ROFF_BASE) + 16), _a1); \
          C2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a1[0])),  _b, C2); \
          if (nr > (ROFF_BASE) + 24) C3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a1[8])),  _b, C3); } \
    }
#endif

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m64_n512_k3(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_tiles,
    __global const int                      *__restrict d_ntiles,
    __global const int                      *__restrict d_perm,
    __global const char                     *__restrict d_a8,
    __global const float                    *__restrict d_sx,
    __global ushort                         *__restrict d_out,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   P,
    const int   K,
    const int   N,
    const int   I_local,
    const int   proj_base,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_f[4][8][8][16];
    __local float slm_h[4][8][8][16];
    const int wg_x = (int)get_group_id(0);
    const int t    = (int)get_group_id(1);
    const int gz   = (int)get_group_id(2);
    if (t >= d_ntiles[0]) return;
    const int e    = d_tiles[3 * t + 0];
    const int row0 = d_tiles[3 * t + 1];
    const int nr   = d_tiles[3 * t + 2];
    if (nr <= 0) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int hb    = sg >> 3;
    const int sg_n  = sg & 7;
    const int sn    = sg_n >> 1;
    const int odd_n = sg_n & 1;
    const int pj    = proj_base + gz;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (pj == 2) {
            const int col = wg_x * 512 + sg * 16 + lane;
            if (col < N) {
                for (int rr = 0; rr < nr; ++rr) {
                    const int gm = row0 + rr;
                    const int dst_r = (d_perm != 0) ? d_perm[gm] : gm;
                    Y_out[(long)dst_r * N + col] = (ushort)0;
                }
            }
        }
        return;
    }
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const float w_scale = XM_SW_3600_F32 * p_g;
    const float k_h128  = w_scale * XM_INV_SQRT128;
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off;
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local);
    const int n_tile    = wg_x * 32 + sg;
    const int n0        = n_tile << 4;
    const int col       = n0 + lane;
    const bool ok_col   = (col < N);
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;
    const long tw_step  = (long)n_tiles_n * 24L;
    __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 24L;

    XM_N512K3_PREFETCH_A(0);

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    __attribute__((opencl_unroll_hint(1)))
    for (int kt = 0; kt < k_tiles; kt += 2) {
        if ((kt & 3) == 0 && (kt + 4 < k_tiles)) {
            XM_N512K3_PREFETCH_A(kt + 4);
        }
        __global const uint *tw_cur = tw_p + (long)kt * tw_step;
        const int4 b_lo = xm_unpack_k3_raw(xm_load_k3_raw(tw_cur, lane), lane);
        const int4 b_hi = xm_unpack_k3_raw(xm_load_k3_raw(tw_cur + tw_step, lane), lane);
        XM_N512K3_DPAS_HALF(c0, c1, c2, c3,  0,  0);
        XM_N512K3_DPAS_HALF(c4, c5, c6, c7, 32, 32);
    }

    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 15) == 0) && (n0 + 16 <= N);
    XM_N512_FLUSH8(c0,  0); XM_N512_FLUSH8(c1,  8);
    XM_N512_FLUSH8(c2, 16); XM_N512_FLUSH8(c3, 24);
    XM_N512_FLUSH8(c4, 32); XM_N512_FLUSH8(c5, 40);
    XM_N512_FLUSH8(c6, 48); XM_N512_FLUSH8(c7, 56);
}

// Kernel 12: Bucketed INT8 XMX M64xN128 K3 (n16=48, 3.000 bpw, arbitrary N%128)
//   Exact K=3 twin of m64_k4 for TP=2 (I_local=256) where N%512 != 0.
//   Grid:  (ceil(N / 128), max_tiles, proj_cnt), Local: (512, 1, 1)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m64_k3(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_tiles,
    __global const int                      *__restrict d_ntiles,
    __global const int                      *__restrict d_perm,
    __global const char                     *__restrict d_a8,
    __global const float                    *__restrict d_sx,
    __global ushort                         *__restrict d_out,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   P,
    const int   K,
    const int   N,
    const int   I_local,
    const int   proj_base,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_f[8][8][16];
    __local float slm_h[8][8][16];
    __local int   slm_i[3][8][8][16];
    const int wg_x = (int)get_group_id(0);
    const int t    = (int)get_group_id(1);
    const int gz   = (int)get_group_id(2);
    if (t >= d_ntiles[0]) return;
    const int e    = d_tiles[3 * t + 0];
    const int row0 = d_tiles[3 * t + 1];
    const int nr   = d_tiles[3 * t + 2];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_n = sg & 7;
    const int sg_k = sg >> 3;
    const int pj   = proj_base + gz;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (pj == 2) {
            const int lid = sg * 16 + lane;
            const int col = wg_x * 128 + (lid & 127);
            if (col < N) {
                for (int rr = (lid >> 7); rr < nr; rr += 4) {
                    const int gm = row0 + rr;
                    const int dst_r = (d_perm != 0) ? d_perm[gm] : gm;
                    Y_out[(long)dst_r * N + col] = (ushort)0;
                }
            }
        }
        return;
    }
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const float w_scale = XM_SW_3600_F32 * p_g;
    const float k_h128  = w_scale * XM_INV_SQRT128;
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off;
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local);
    const int sn     = sg_n >> 1;
    const int odd_n  = sg_n & 1;
    const int n_tile = wg_x * 8 + sg_n;
    const int n0     = n_tile << 4;
    const int col    = n0 + lane;
    const bool live_n = (n0 < N);
    const bool ok_col = (col < N);
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    if (live_n) {
        const long tw_step = (long)n_tiles_n * 24L;
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 24L;
        __attribute__((opencl_unroll_hint(1)))
        for (int kt = sg_k * 2; kt < k_tiles; kt += 8) {
            __global const uint *tw_cur = tw_p + (long)kt * tw_step;
            const int4 b_lo = xm_unpack_k3_raw(xm_load_k3_raw(tw_cur, lane), lane);
            const int4 b_hi = xm_unpack_k3_raw(xm_load_k3_raw(tw_cur + tw_step, lane), lane);
            XM_N512K3_DPAS_HALF(c0, c1, c2, c3,  0,  0);
            XM_N512K3_DPAS_HALF(c4, c5, c6, c7, 32, 32);
        }
    }
    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 31) == 0) && ((n0 & 3) == 0) && (wg_x * 128 + sn * 32 + 32 <= N);
    XM_REDUCE_K_I8(c0, slm_i);
    if (nr >  8) XM_REDUCE_K_I8(c1, slm_i);
    if (nr > 16) XM_REDUCE_K_I8(c2, slm_i);
    if (nr > 24) XM_REDUCE_K_I8(c3, slm_i);
    { const float8 f0 = convert_float8(c0); XM_EPI_CHUNK_BUCKET(f0,  0); }
    if (nr >  8) { const float8 f1 = convert_float8(c1); XM_EPI_CHUNK_BUCKET(f1,  8); }
    if (nr > 16) { const float8 f2 = convert_float8(c2); XM_EPI_CHUNK_BUCKET(f2, 16); }
    if (nr > 24) { const float8 f3 = convert_float8(c3); XM_EPI_CHUNK_BUCKET(f3, 24); }
    if (nr > 32) {
        XM_REDUCE_K_I8(c4, slm_i);
        if (nr > 40) XM_REDUCE_K_I8(c5, slm_i);
        if (nr > 48) XM_REDUCE_K_I8(c6, slm_i);
        if (nr > 56) XM_REDUCE_K_I8(c7, slm_i);
        { const float8 f4 = convert_float8(c4); XM_EPI_CHUNK_BUCKET(f4, 32); }
        if (nr > 40) { const float8 f5 = convert_float8(c5); XM_EPI_CHUNK_BUCKET(f5, 40); }
        if (nr > 48) { const float8 f6 = convert_float8(c6); XM_EPI_CHUNK_BUCKET(f6, 48); }
        if (nr > 56) { const float8 f7 = convert_float8(c7); XM_EPI_CHUNK_BUCKET(f7, 56); }
    }
}
#undef XM_N512K3_DPAS_HALF
#undef XM_N512K3_PREFETCH_A
#undef XM_N512_FLUSH8





