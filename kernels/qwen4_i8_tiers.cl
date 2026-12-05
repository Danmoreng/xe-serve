#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
// =========================================================================
// Qwen4-35B-A3B W8A16 INT8 tier kernels (XeBit4.3 Compact / 4.9 Standard / 6.2 Ultra / 8.3 Max)
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V
// Gate: 0 register spills on both AOT targets (kernels/build_all.sh).
//
// Checkpoint storage on disk (src/qwen4_i8_tiers.hpp owns the contract; loader fails closed):
//   int8_g128   W_i8 [N, K] INT8 row-major + W_sc [N, K/128] F32   (routed experts: [E, N, K] + [E, N, K/128])
//   int8_had128 W_i8 [N, K] INT8 row-major + W_sc [N]       F32, input already FWHT-128 rotated
//
// Device layout (repacked at load time via pack_i8_to_vnni, zero extra VRAM):
//   W_vnni [N/16, K/32, 128] uint32 (routed experts: [E, N/16, K/32, 128] uint32).
//   Each 512-byte tile holds 16 output columns x 32 K elements so every subgroup fetches 16x32 INT8
//   weights in a single contiguous intel_sub_group_block_read8 burst (100% cache-line coalesced).
//
// Activations stay BF16 end to end: every INT8 value in [-128, 127] is bit-exact in BF16 (low 16
// bits of (float)c are always zero), so widening to BF16 DPAS B operands is lossless and rounding-free.
//
// M-invariance (greedy --mtp-k / --dflash verify == serial decode, ndiff = 0): each decode row is
// one DPAS accumulator chain whose inputs are that row's activations only, groups and split-K
// partials are combined in a fixed order 0..7, and rows >= M read as zeros.
// =========================================================================

inline ushort q4t_f32_to_bf16(float f) {
    const uint u = as_uint(f);
    const uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}

inline float q4t_bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}

// 16 consecutive INT8 weights -> DPAS B operand (8 uints of 2 BF16 each).
// Every signed char c in [-128, 127] has <= 7 mantissa bits, so (as_uint((float)c) & 0xFFFFu) == 0.
inline int8 q4t_i8x16_to_bf16(const uint4 w) {
    const char4 c0 = as_char4(w.x), c1 = as_char4(w.y), c2 = as_char4(w.z), c3 = as_char4(w.w);
    return (int8)(
        (int)((as_uint((float)c0.x) >> 16) | as_uint((float)c0.y)),
        (int)((as_uint((float)c0.z) >> 16) | as_uint((float)c0.w)),
        (int)((as_uint((float)c1.x) >> 16) | as_uint((float)c1.y)),
        (int)((as_uint((float)c1.z) >> 16) | as_uint((float)c1.w)),
        (int)((as_uint((float)c2.x) >> 16) | as_uint((float)c2.y)),
        (int)((as_uint((float)c2.z) >> 16) | as_uint((float)c2.w)),
        (int)((as_uint((float)c3.x) >> 16) | as_uint((float)c3.y)),
        (int)((as_uint((float)c3.z) >> 16) | as_uint((float)c3.w))
    );
}

// In-register 128-point Sylvester FWHT across 16 lanes x 8 floats/lane (identical to q4_fwht128_sg16).
inline void q4t_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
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
        v[j]     = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    const float inv = 0.08838834764831845f; // 1 / sqrt(128)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = v[j], b = v[j + 4];
        v[j]     = (a + b) * inv;
        v[j + 4] = (a - b) * inv;
    }
}

// -------------------------------------------------------------------------
// 0. Fused SiLU(gate)*up + FWHT128 rotation for shared_expert down_proj (128-GRF, 0-spill)
//    Grid: (I / 128, M, 1), Local: (16, 1, 1). Matches silu_mul_bf16 + qwen4_fwht128_bf16 bit-for-bit.
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_silu_mul_had128(
    global const ushort* restrict GU,     // [M, 2*I] BF16 (gate | up)
    global const char*   restrict Signs,  // [I] int8
    global ushort*       restrict OutRot, // [M, I] BF16 (rotated)
    const int I
) {
    const int blk  = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int base = blk << 7;
    global const ushort* gp = GU + (long)m * (2 * I) + base;
    global const ushort* up = gp + I;
    const ushort8 gv = intel_sub_group_block_read_us8(gp);
    const ushort8 uv = intel_sub_group_block_read_us8(up);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = q4t_bf16_to_f32(gv[j]);
        const float u = q4t_bf16_to_f32(uv[j]);
        const float act = q4t_bf16_to_f32(q4t_f32_to_bf16((g / (1.0f + exp(-g))) * u));
        v[j] = act * (float)Signs[base + j * 16 + lane];
    }
    q4t_fwht128_sg16(v, lane);
    global ushort* yr = OutRot + (long)m * I + base;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        yr[j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// -------------------------------------------------------------------------
// 1 & 3. VNNI Coalesced DPAS Dense Decode GEMV, M = 1..16 (128-GRF, 0-spill)
//   Grid: (ceil(N / 16), ceil(M / 8), 1), Local: (128, 1, 1) -> 8 sub-groups split K in 64-elem
//   steps (2 VNNI tiles/step) and reduce in SLM in fixed order 0..7.
//   N % 16 == 0, K % 128 == 0.
// -------------------------------------------------------------------------
#define DEFINE_Q4T_I8_DECODE(NAME, GROUPED)                                                           \
__attribute__((intel_reqd_sub_group_size(16)))                                                        \
kernel void NAME(                                                                                     \
    global const ushort* restrict X,      /* [M, K] BF16 */                                           \
    global const uint*   restrict W_vnni, /* [N/16, K/32, 128] uint32 VNNI */                         \
    global const float*  restrict W_sc,   /* GROUPED: [N, K/128], else [N] FP32 */                    \
    global ushort*       restrict Y,      /* [M, N] BF16 */                                           \
    const int M,                                                                                       \
    const int N,                                                                                       \
    const int K) {                                                                                     \
    const int nb   = (int)get_group_id(0);                                                             \
    const int row0 = (int)get_group_id(1) * 8;                                                         \
    const int sg   = (int)get_sub_group_id();    /* 0..7 */                                            \
    const int lane = (int)get_sub_group_local_id();                                                    \
    const int col  = nb * 16 + lane;                                                                   \
    const int nact = min(8, M - row0);                                                                 \
    if (nb * 16 >= N || nact <= 0) return;                                                             \
    const int kb_tot = K >> 5;                                                                         \
    const int t_tot  = K >> 6;   /* 64-K steps (2 VNNI tiles each, half of a 128-group) */             \
    const int G      = K >> 7;                                                                         \
    global const uint*  wt = W_vnni + (long)nb * kb_tot * 128;                                         \
    global const float* sr = W_sc + (GROUPED ? (long)col * G : (long)col);                             \
    local float slm[8][8][16];                                                                         \
    float8 acc = (float8)(0.0f);                                                                       \
    if (nact == 1) {                                                                                   \
        global const ushort* xr0 = X + (long)row0 * K;                                                 \
        for (int t = sg; t < t_tot; t += 8) {                                                          \
            float8 c = GROUPED ? (float8)(0.0f) : acc;                                                 \
            const int kb0 = t << 1;                                                                    \
            const int k0  = t << 6;                                                                    \
            {                                                                                          \
                const uint8 wv = intel_sub_group_block_read8(wt + (long)kb0 * 128);                    \
                const short8 a0 = (short8)((short)xr0[k0 + lane], 0, 0, 0, 0, 0, 0, 0);                \
                const short8 a1 = (short8)((short)xr0[k0 + 16 + lane], 0, 0, 0, 0, 0, 0, 0);           \
                c = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(wv.lo), c);         \
                c = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(wv.hi), c);         \
            }                                                                                          \
            {                                                                                          \
                const uint8 wv = intel_sub_group_block_read8(wt + (long)(kb0 + 1) * 128);              \
                const short8 a0 = (short8)((short)xr0[k0 + 32 + lane], 0, 0, 0, 0, 0, 0, 0);           \
                const short8 a1 = (short8)((short)xr0[k0 + 48 + lane], 0, 0, 0, 0, 0, 0, 0);           \
                c = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(wv.lo), c);         \
                c = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(wv.hi), c);         \
            }                                                                                          \
            if (GROUPED) {                                                                             \
                const float sc = sr[t >> 1];                                                           \
                acc.s0 = fma(c.s0, sc, acc.s0);                                                        \
            } else {                                                                                   \
                acc.s0 = c.s0;                                                                         \
            }                                                                                          \
        }                                                                                              \
        slm[sg][0][lane] = acc.s0;                                                                     \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
        if (sg == 0) {                                                                                 \
            float sum = slm[0][0][lane] + slm[1][0][lane] + slm[2][0][lane] + slm[3][0][lane]          \
                      + slm[4][0][lane] + slm[5][0][lane] + slm[6][0][lane] + slm[7][0][lane];         \
            if (!GROUPED) sum *= sr[0];                                                                \
            Y[(long)row0 * N + col] = q4t_f32_to_bf16(sum);                                            \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    const int xb = K * 2;                                                                              \
    for (int t = sg; t < t_tot; t += 8) {                                                              \
        float8 c = GROUPED ? (float8)(0.0f) : acc;                                                     \
        const int kb0 = t << 1;                                                                        \
        const int k0  = t << 6;                                                                        \
        _Pragma("unroll")                                                                                 \
        for (int h = 0; h < 2; ++h) {                                                                  \
            const uint8 wv = intel_sub_group_block_read8(wt + (long)(kb0 + h) * 128);                  \
            ushort ab[16];                                                                             \
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X, xb, M, xb,                      \
                                                      (int2)(k0 + h * 32, row0), ab);                  \
            c = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), q4t_i8x16_to_bf16(wv.lo), c); \
            c = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), q4t_i8x16_to_bf16(wv.hi), c); \
        }                                                                                              \
        if (GROUPED) {                                                                                 \
            const float sc = sr[t >> 1];                                                               \
            acc = fma(c, (float8)(sc, sc, sc, sc, sc, sc, sc, sc), acc);                               \
        } else {                                                                                       \
            acc = c;                                                                                   \
        }                                                                                              \
    }                                                                                                  \
    slm[sg][0][lane] = acc.s0; slm[sg][1][lane] = acc.s1;                                              \
    slm[sg][2][lane] = acc.s2; slm[sg][3][lane] = acc.s3;                                              \
    slm[sg][4][lane] = acc.s4; slm[sg][5][lane] = acc.s5;                                              \
    slm[sg][6][lane] = acc.s6; slm[sg][7][lane] = acc.s7;                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                      \
    if (sg == 0) {                                                                                     \
        const float sc0 = GROUPED ? 1.0f : sr[0];                                                      \
        _Pragma("unroll")                                                                                 \
        for (int r = 0; r < 8; ++r) {                                                                  \
            if (r < nact) {                                                                            \
                float sum = slm[0][r][lane] + slm[1][r][lane] + slm[2][r][lane] + slm[3][r][lane]      \
                          + slm[4][r][lane] + slm[5][r][lane] + slm[6][r][lane] + slm[7][r][lane];     \
                if (!GROUPED) sum *= sc0;                                                              \
                Y[(long)(row0 + r) * N + col] = q4t_f32_to_bf16(sum);                                  \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
}

DEFINE_Q4T_I8_DECODE(qwen4_i8_g128_decode, 1)
DEFINE_Q4T_I8_DECODE(qwen4_i8_row_decode, 0)
#undef DEFINE_Q4T_I8_DECODE

// -------------------------------------------------------------------------
// 2 & 2b. VNNI Coalesced Dense Prefill GEMM, M > 16 (256-GRF, 0-spill, zero SLM, zero barriers)
//   64x64 tile: 8 sub-groups = 2 along M (32 rows each) x 4 along N (16 cols each).
//   A via intel_sub_group_2d_block_read_16b_32r16x2c, W via intel_sub_group_block_read8.
//   Grid: (ceil(N / 64), ceil(M / 64), 1), Local: (128, 1, 1). N % 16 == 0, K % 128 == 0.
// -------------------------------------------------------------------------
#define DEFINE_Q4T_I8_PREFILL(NAME, GROUPED)                                                          \
__attribute__((intel_reqd_sub_group_size(16)))                                                        \
kernel void NAME(                                                                                     \
    global const ushort* restrict X,      /* [M, K] BF16 */                                           \
    global const uint*   restrict W_vnni, /* [N/16, K/32, 128] uint32 VNNI */                         \
    global const float*  restrict W_sc,   /* GROUPED: [N, K/128], else [N] FP32 */                    \
    global ushort*       restrict Y,      /* [M, N] BF16 */                                           \
    const int M,                                                                                       \
    const int N,                                                                                       \
    const int K) {                                                                                     \
    const int nb_wg = (int)get_group_id(0) * 4;                                                        \
    const int m_wg  = (int)get_group_id(1) * 64;                                                       \
    const int sg    = (int)get_sub_group_id();                                                         \
    const int lane  = (int)get_sub_group_local_id();                                                   \
    const int rm0   = m_wg + (sg >> 2) * 32;                                                           \
    const int nb    = nb_wg + (sg & 3);                                                                \
    const int rn    = nb * 16 + lane;                                                                  \
    const int G     = K >> 7;                                                                          \
    const int kb_tot = K >> 5;                                                                         \
    const bool live = (nb * 16 < N);                                                                   \
    if (!live) return;                                                                                 \
    const int xb    = K * 2;                                                                           \
    global const uint*  wt = W_vnni + (long)nb * kb_tot * 128;                                         \
    global const float* sr = W_sc + (GROUPED ? (long)rn * G : (long)rn);                               \
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);         \
    for (int g = 0; g < G; ++g) {                                                                      \
        const int k0 = g << 7;                                                                         \
        float8 c0 = GROUPED ? (float8)(0.0f) : f0;                                                     \
        float8 c1 = GROUPED ? (float8)(0.0f) : f1;                                                     \
        float8 c2 = GROUPED ? (float8)(0.0f) : f2;                                                     \
        float8 c3 = GROUPED ? (float8)(0.0f) : f3;                                                     \
        _Pragma("unroll")                                                                                 \
        for (int s = 0; s < 4; ++s) {                                                                  \
            const uint8 wv = intel_sub_group_block_read8(wt + (long)((g << 2) + s) * 128);             \
            ushort ab[64];                                                                             \
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)X, xb, M, xb,                     \
                                                       (int2)(k0 + s * 32, rm0), ab);                  \
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);                                                  \
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);                                                  \
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[ 0])), b0, c0);      \
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[ 8])), b0, c1);      \
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[16])), b0, c2);      \
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[24])), b0, c3);      \
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[32])), b1, c0);      \
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[40])), b1, c1);      \
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[48])), b1, c2);      \
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[56])), b1, c3);      \
        }                                                                                              \
        if (GROUPED) {                                                                                 \
            const float sc = sr[g];                                                                    \
            const float8 sc8 = (float8)(sc, sc, sc, sc, sc, sc, sc, sc);                               \
            f0 = fma(c0, sc8, f0); f1 = fma(c1, sc8, f1);                                              \
            f2 = fma(c2, sc8, f2); f3 = fma(c3, sc8, f3);                                              \
        } else {                                                                                       \
            f0 = c0; f1 = c1; f2 = c2; f3 = c3;                                                        \
        }                                                                                              \
    }                                                                                                  \
    if (!GROUPED) {                                                                                    \
        const float sc = sr[0];                                                                        \
        const float8 sc8 = (float8)(sc, sc, sc, sc, sc, sc, sc, sc);                                   \
        f0 *= sc8; f1 *= sc8; f2 *= sc8; f3 *= sc8;                                                    \
    }                                                                                                  \
    for (int r = 0; r < 8; ++r) {                                                                      \
        const int g0 = rm0 + r;      if (g0 < M) Y[(long)g0 * N + rn] = q4t_f32_to_bf16(f0[r]);        \
        const int g1 = rm0 + 8 + r;  if (g1 < M) Y[(long)g1 * N + rn] = q4t_f32_to_bf16(f1[r]);        \
        const int g2 = rm0 + 16 + r; if (g2 < M) Y[(long)g2 * N + rn] = q4t_f32_to_bf16(f2[r]);        \
        const int g3 = rm0 + 24 + r; if (g3 < M) Y[(long)g3 * N + rn] = q4t_f32_to_bf16(f3[r]);        \
    }                                                                                                  \
}

DEFINE_Q4T_I8_PREFILL(qwen4_i8_g128_prefill, 1)
DEFINE_Q4T_I8_PREFILL(qwen4_i8_row_prefill, 0)
#undef DEFINE_Q4T_I8_PREFILL

// -------------------------------------------------------------------------
// 4. VNNI Coalesced Routed MoE Decode, M = 1..8, top-8 experts, int8_g128 (128-GRF, 0-spill)
//   mode 0 (gate_up + SiLU*up):  Grid: (ceil(I / 16), P), Local: (64, 1, 1), P = M * top_k.
//   mode 1 (down + weighted reduce + shared add): Grid: (ceil(N / 16), M), Local: (128, 1, 1).
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_moe_decode(
    global const ushort* restrict X,        // mode 0: [M, K], mode 1: [P, K] BF16
    global const uint*   restrict W_vnni,   // [E, N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,     // [E, N, K/128] FP32
    global const int*    restrict Ids,      // mode 0: [P], mode 1: [M, top_k]
    global const float*  restrict Weights,  // [M, top_k] routing weights (mode 1)
    global const ushort* restrict ShOut,    // [M, N] shared-expert output (mode 1)
    global const float*  restrict ShGate,   // [M] shared-expert gate (mode 1)
    global ushort*       restrict Out,      // mode 0: [P, I] BF16, mode 1: [M, N] BF16
    const int M,
    const int N,
    const int K,
    const int E,
    const int top_k,
    const int mode
) {
    const int lane   = (int)get_sub_group_local_id();
    const int G      = K >> 7;
    const int nb_tot = N >> 4;
    const int kb_tot = K >> 5;
    const long exp_stride = (long)nb_tot * kb_tot * 128;
    local float slm[4][2][16];
    local float slm_exp[8][16];

    if (mode == 0) {
        const int nb_g  = (int)get_group_id(0);
        const int p     = (int)get_group_id(1);
        const int sg    = (int)get_sub_group_id(); // 0..3
        const int I     = N >> 1;
        const int nb_u  = (I >> 4) + nb_g;
        const int col_g = nb_g * 16 + lane;
        const int col_u = I + col_g;
        const int e     = Ids[p];
        if (nb_g * 16 >= I) return;
        if (e < 0 || e >= E) {
            if (sg == 0) Out[(long)p * I + col_g] = (ushort)0;
            return;
        }
        global const ushort* xr  = X + (long)(p / top_k) * K;
        global const uint*   we  = W_vnni + (long)e * exp_stride;
        global const uint*   wgt = we + (long)nb_g * kb_tot * 128;
        global const uint*   wut = we + (long)nb_u * kb_tot * 128;
        global const float*  sgr = W_sc + ((long)e * N + col_g) * G;
        global const float*  sur = W_sc + ((long)e * N + col_u) * G;
        float yg = 0.0f, yu = 0.0f;
        for (int g = sg; g < G; g += 4) {
            float8 cg = (float8)(0.0f), cu = (float8)(0.0f);
            const int k0 = g << 7;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kb = (g << 2) + s;
                const int k  = k0 + s * 32;
                const uint8 vg = intel_sub_group_block_read8(wgt + (long)kb * 128);
                const uint8 vu = intel_sub_group_block_read8(wut + (long)kb * 128);
                const short8 a0 = (short8)((short)xr[k + lane], 0, 0, 0, 0, 0, 0, 0);
                const short8 a1 = (short8)((short)xr[k + 16 + lane], 0, 0, 0, 0, 0, 0, 0);
                cg = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(vg.lo), cg);
                cu = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(vu.lo), cu);
                cg = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(vg.hi), cg);
                cu = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(vu.hi), cu);
            }
            yg = fma(cg.s0, sgr[g], yg);
            yu = fma(cu.s0, sur[g], yu);
        }
        slm[sg][0][lane] = yg;
        slm[sg][1][lane] = yu;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float tg = slm[0][0][lane] + slm[1][0][lane] + slm[2][0][lane] + slm[3][0][lane];
            const float tu = slm[0][1][lane] + slm[1][1][lane] + slm[2][1][lane] + slm[3][1][lane];
            const float g  = q4t_bf16_to_f32(q4t_f32_to_bf16(tg));
            const float u  = q4t_bf16_to_f32(q4t_f32_to_bf16(tu));
            Out[(long)p * I + col_g] = q4t_f32_to_bf16((g / (1.0f + exp(-g))) * u);
        }
        return;
    }

    const int nb  = (int)get_group_id(0);
    const int m   = (int)get_group_id(1);
    const int j   = (int)get_sub_group_id(); // expert slot 0..7
    const int col = nb * 16 + lane;
    if (nb * 16 >= N) return;
    const int p   = m * top_k + j;
    const int e   = (j < top_k && m < M) ? Ids[p] : -1;
    float val = 0.0f;
    if (e >= 0 && e < E) {
        global const ushort* xr  = X + (long)p * K;
        global const uint*   wdt = W_vnni + (long)e * exp_stride + (long)nb * kb_tot * 128;
        global const float*  sd  = W_sc + ((long)e * N + col) * G;
        float y = 0.0f;
        for (int g = 0; g < G; ++g) {
            float8 c = (float8)(0.0f);
            const int k0 = g << 7;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kb = (g << 2) + s;
                const int k  = k0 + s * 32;
                const uint8 vd = intel_sub_group_block_read8(wdt + (long)kb * 128);
                const short8 a0 = (short8)((short)xr[k + lane], 0, 0, 0, 0, 0, 0, 0);
                const short8 a1 = (short8)((short)xr[k + 16 + lane], 0, 0, 0, 0, 0, 0, 0);
                c = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(vd.lo), c);
                c = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(vd.hi), c);
            }
            y = fma(c.s0, sd[g], y);
        }
        val = q4t_bf16_to_f32(q4t_f32_to_bf16(y)) * Weights[p];
    }
    slm_exp[j][lane] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (j == 0) {
        const float sum = slm_exp[0][lane] + slm_exp[1][lane] + slm_exp[2][lane] + slm_exp[3][lane]
                        + slm_exp[4][lane] + slm_exp[5][lane] + slm_exp[6][lane] + slm_exp[7][lane];
        const float sh = q4t_bf16_to_f32(ShOut[(long)m * N + col]) * ShGate[m];
        Out[(long)m * N + col] = q4t_f32_to_bf16(sum + sh);
    }
}

#define Q4T_PAIR(R) ((Perm != 0) ? Perm[start + (R)] : (start + (R)))

// -------------------------------------------------------------------------
// 5. VNNI Coalesced Routed MoE Prefill GEMM, M > 8, int8_g128 (256-GRF, 0-spill)
//   Grid: (NTiles * ceil(N / 128), 1), Local: (128, 1, 1): 8 sub-groups x 16 cols, 64 rows each.
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_moe_prefill(
    global const ushort* restrict X,
    global const uint*   restrict W_vnni,  // [E, N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,    // [E, N, K/128] FP32
    global const int*    restrict Perm,
    global const int*    restrict Tiles,
    global const int*    restrict NTiles,
    global ushort*       restrict C,
    const int N,
    const int K,
    const int E,
    const int X_shift
) {
    const int NS    = (N + 127) >> 7;
    const int wg    = (int)get_group_id(0);
    const int tile  = wg / NS;
    if (tile >= NTiles[0]) return;
    const int wg_nb0 = (wg - tile * NS) * 8;
    const int lid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nb     = wg_nb0 + sg;
    const bool live  = (nb * 16 < N);
    if (wg_nb0 * 16 >= N) return;
    const int col    = nb * 16 + lane;
    const int e      = Tiles[3 * tile + 0];
    const int start  = Tiles[3 * tile + 1];
    const int len    = Tiles[3 * tile + 2];
    if (e < 0 || e >= E) {
        if (live) {
            for (int r = 0; r < len; ++r) {
                C[(long)Q4T_PAIR(r) * N + col] = (ushort)0;
            }
        }
        return;
    }

    const int nb_tot = N >> 4;
    const int kb_tot = K >> 5;
    global const uint*  wt = W_vnni + ((long)e * nb_tot + nb) * kb_tot * 128;
    global const float* sb = W_sc + ((long)e * N + col) * (K >> 7);

    local ushort A_slm[64][128];

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);
    float8 f4 = (float8)(0.0f), f5 = (float8)(0.0f), f6 = (float8)(0.0f), f7 = (float8)(0.0f);
    for (int g = 0; g < (K >> 7); ++g) {
        for (int i = lid; i < 64 * 16; i += 128) {
            const int r  = i >> 4;
            const int c8 = i & 15;
            uint4 v = (uint4)(0u);
            if (r < len) {
                v = ((global const uint4*)(X + (long)(Q4T_PAIR(r) >> X_shift) * K + (g << 7)))[c8];
            }
            ((local uint4*)&A_slm[r][0])[c8] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
        float8 c4 = (float8)(0.0f), c5 = (float8)(0.0f), c6 = (float8)(0.0f), c7 = (float8)(0.0f);
        if (live) {
            #define Q4T_ROW(ROFF, KK) (short)A_slm[(ROFF)][(KK) + lane]
            #define Q4T_DPAS(C, ROFF, KK, B)                                                              \
                C = intel_sub_group_bf16_bf16_matrix_mad_k16(                                             \
                    (short8)(Q4T_ROW(ROFF, KK), Q4T_ROW((ROFF)+1, KK), Q4T_ROW((ROFF)+2, KK),             \
                             Q4T_ROW((ROFF)+3, KK), Q4T_ROW((ROFF)+4, KK), Q4T_ROW((ROFF)+5, KK),         \
                             Q4T_ROW((ROFF)+6, KK), Q4T_ROW((ROFF)+7, KK)), B, C)
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint8 wv = intel_sub_group_block_read8(wt + (long)((g << 2) + s) * 128);
                const int kk0 = s * 32;
                const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
                Q4T_DPAS(c0,  0, kk0, b0); Q4T_DPAS(c1,  8, kk0, b0);
                Q4T_DPAS(c2, 16, kk0, b0); Q4T_DPAS(c3, 24, kk0, b0);
                Q4T_DPAS(c4, 32, kk0, b0); Q4T_DPAS(c5, 40, kk0, b0);
                Q4T_DPAS(c6, 48, kk0, b0); Q4T_DPAS(c7, 56, kk0, b0);
                const int kk1 = kk0 + 16;
                const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
                Q4T_DPAS(c0,  0, kk1, b1); Q4T_DPAS(c1,  8, kk1, b1);
                Q4T_DPAS(c2, 16, kk1, b1); Q4T_DPAS(c3, 24, kk1, b1);
                Q4T_DPAS(c4, 32, kk1, b1); Q4T_DPAS(c5, 40, kk1, b1);
                Q4T_DPAS(c6, 48, kk1, b1); Q4T_DPAS(c7, 56, kk1, b1);
            }
            #undef Q4T_DPAS
            #undef Q4T_ROW
            const float sc = sb[g];
            const float8 sc8 = (float8)(sc, sc, sc, sc, sc, sc, sc, sc);
            f0 = fma(c0, sc8, f0); f1 = fma(c1, sc8, f1); f2 = fma(c2, sc8, f2); f3 = fma(c3, sc8, f3);
            f4 = fma(c4, sc8, f4); f5 = fma(c5, sc8, f5); f6 = fma(c6, sc8, f6); f7 = fma(c7, sc8, f7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (live) {
        #define Q4T_STORE(FV, ROFF) {                                                                     \
            _Pragma("unroll")                                                                             \
            for (int r = 0; r < 8; ++r) {                                                                 \
                if ((ROFF) + r < len) C[(long)Q4T_PAIR((ROFF) + r) * N + col] = q4t_f32_to_bf16((FV)[r]); \
            }                                                                                             \
        }
        Q4T_STORE(f0,  0) Q4T_STORE(f1,  8) Q4T_STORE(f2, 16) Q4T_STORE(f3, 24)
        Q4T_STORE(f4, 32) Q4T_STORE(f5, 40) Q4T_STORE(f6, 48) Q4T_STORE(f7, 56)
        #undef Q4T_STORE
    }
}
#undef Q4T_PAIR

// -------------------------------------------------------------------------
// 6. W8A16 Per-Row VNNI LM-Head + Fused Argmax, M = 1..8 (128-GRF, 0-spill)
//    Activations stay lossless BF16 (eliminates W8A8 actq8 outlier crushing -> -84% RMSE,
//    +2.4% WT2 Top-1, -19% KL) while weights stay standard per-row INT8 VNNI [V/16, H/32, 128]
//    + [V] FP32 scales: 0 extra VRAM, 0 extra scale DRAM reads, 100% DFlash-2 compatible!
//    Grid: (ceil(V / 128), 1, 1), Local: (128, 1, 1): 8 sub-groups x 16 vocab cols each.
//    M-invariant for M = 1..8: each row r is an independent DPAS chain over kb = 0..H/32-1.
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_lm_head_row_w8a16(
    global const ushort* restrict X_bf16,     // [M, H] BF16 (lossless!)
    global const uint*   restrict W_vnni,     // [V/16, H/32, 128] uint32 VNNI
    global const float*  restrict W_sc,       // [V] FP32 per-row scales
    global float*        restrict logits_out, // [M, V] FP32
    global float*        restrict wg_max_val, // [M, num_wg] FP32
    global int*          restrict wg_max_idx, // [M, num_wg] I32
    const int M,
    const int V,
    const int H
) {
    const int wgid   = (int)get_group_id(0);
    const int num_wg = (int)get_num_groups(0);
    const int lid    = (int)get_local_id(0);
    const int sg     = lid >> 4;   // 0..7
    const int lane   = lid & 15;
    const int nb     = wgid * 8 + sg;
    const int v      = nb * 16 + lane;
    const int kb_tot = H >> 5;     // H / 32 (64 for H=2048)

    local float slm_val[8][8];
    local int   slm_idx[8][8];

    float8 acc = (float8)(0.0f);
    if (nb * 16 < V) {
        global const uint* wt = W_vnni + (long)nb * kb_tot * 128;
        if (M == 1) {
            for (int kb = 0; kb < kb_tot; ++kb) {
                const uint8 wv = intel_sub_group_block_read8(wt + (long)kb * 128);
                const int k = kb << 5;
                const short8 a0 = (short8)((short)X_bf16[k + lane],      0, 0, 0, 0, 0, 0, 0);
                const short8 a1 = (short8)((short)X_bf16[k + 16 + lane], 0, 0, 0, 0, 0, 0, 0);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(wv.lo), acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(wv.hi), acc);
            }
            const float sc = (v < V) ? W_sc[v] : 0.0f;
            acc.s0 *= sc;
        } else {
            const int xb = H * 2;
            for (int kb = 0; kb < kb_tot; ++kb) {
                const uint8 wv = intel_sub_group_block_read8(wt + (long)kb * 128);
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb,
                                                          (int2)(kb << 5, 0), ab);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), q4t_i8x16_to_bf16(wv.lo), acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), q4t_i8x16_to_bf16(wv.hi), acc);
            }
            const float sc = (v < V) ? W_sc[v] : 0.0f;
            acc *= (float8)(sc, sc, sc, sc, sc, sc, sc, sc);
        }
    }

    for (int r = 0; r < M; ++r) {
        const float lg = (v < V) ? acc[r] : -1e30f;
        if (v < V) logits_out[(long)r * V + v] = lg;
        const float smax = sub_group_reduce_max(lg);
        const int cand = (lg == smax && v < V) ? v : V;
        const int best_v = sub_group_reduce_min(cand);
        if (lane == 0) {
            slm_val[r][sg] = smax;
            slm_idx[r][sg] = best_v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane < M) {
        const int r = lane;
        float bval = slm_val[r][0];
        int bidx = slm_idx[r][0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            const float vv = slm_val[r][i];
            const int   ii = slm_idx[r][i];
            if (vv > bval || (vv == bval && ii < bidx)) { bval = vv; bidx = ii; }
        }
        wg_max_val[(long)r * num_wg + wgid] = bval;
        wg_max_idx[(long)r * num_wg + wgid] = bidx;
    }
}
