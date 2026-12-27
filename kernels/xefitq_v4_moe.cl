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
    const int   ep_size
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
                xm_fill_slm_xf16(slm_xf, j0, j_end, n_kblk, d_x_bf16, suh_p, H, p_usuh, p_hin, sg, lane);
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
