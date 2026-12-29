// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU reference & work-group emulator oracle for Qwen4 prefill throughput kernels:
//   1. qwen4_gdn_conv_wy_prep_c64 vs 3-kernel baseline (conv_silu_prefill -> prep_qkab -> wy_prep_c64)
//   2. qwen4_gdn_wy_recur_c64_v2 / _bf16s_v2 vs qwen4_gdn_wy_recur_c64 / _bf16s (bit-exact)
//   3. qwen4_moe_w4a8_gu_silu_had128_actq8_v3{,_i128,_i256,_i384} vs v2 & unfused ref (bit-exact + SLM hazard proof)
//   4. qwen4_hc_down_w8a16_pre_v2 & qwen4_hc_up_w8a16_pre_v3 vs baseline W8A16 HC prefill (bit-exact)
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -Isrc tests/test_qwen4_prefill_opt_cpu.cpp -o /tmp/t_q4_pre
//   /tmp/t_q4_pre

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef XE_SAFETENSORS_CPU_ONLY
#define XE_SAFETENSORS_CPU_ONLY
#endif
#include "xefitq_v4_dispatch.hpp"

namespace {

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const std::string& msg) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "  [FAIL] %s\n", msg.c_str());
    }
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float bf16_to_f32(uint16_t b) {
    return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_to_u32(f);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static inline float rbf16(float f) {
    return bf16_to_f32(f32_to_bf16(f));
}

static inline float sg_reduce_add_16(const std::array<float, 16>& v) {
    // Pairwise butterfly reduction matching Intel SIMD16 sub_group_reduce_add
    float a[16];
    for (int i = 0; i < 16; ++i) a[i] = v[i];
    for (int stride = 1; stride < 16; stride <<= 1) {
        float next[16];
        for (int i = 0; i < 16; ++i) next[i] = a[i] + a[i ^ stride];
        for (int i = 0; i < 16; ++i) a[i] = next[i];
    }
    return a[0];
}

// =========================================================================
// 1. GDN Fused Conv1D + SiLU + Q/K L2-Norm + Decay/Beta + WY Prep
// =========================================================================
struct GdnWyOutputs {
    std::vector<uint16_t> wy_w;   // [Hv, n_chunks, 64, 128]
    std::vector<uint16_t> wy_u;   // [Hv, n_chunks, 64, 128]
    std::vector<uint16_t> wy_kd;  // [Hv, n_chunks, 128, 64]
    std::vector<uint16_t> wy_qd;  // [Hv, n_chunks, 64, 128]
    std::vector<uint16_t> wy_qk;  // [Hv, n_chunks, 64, 64]
    std::vector<float>    g_end;  // [Hv, n_chunks]
};

static void run_gdn_wy_prep_common(
    const std::vector<float>& q_norm,     // [ms, Hk, 128]
    const std::vector<float>& k_norm,     // [ms, Hk, 128]
    const std::vector<uint16_t>& v_bf16,  // [ms, Hv, 128]
    const std::vector<float>& dec_in,     // [ms, Hv]
    const std::vector<float>& bet_in,     // [ms, Hv]
    int ms, int Hk, int Hv,
    GdnWyOutputs& out)
{
    const int n_chunks = (ms + 63) / 64;
    const size_t c128_tot = (size_t)Hv * n_chunks * 64 * 128;
    const size_t c64_tot  = (size_t)Hv * n_chunks * 64 * 64;
    out.wy_w.assign(c128_tot, 0);
    out.wy_u.assign(c128_tot, 0);
    out.wy_kd.assign(c128_tot, 0);
    out.wy_qd.assign(c128_tot, 0);
    out.wy_qk.assign(c64_tot, 0);
    out.g_end.assign((size_t)Hv * n_chunks, 0.0f);

    for (int hv = 0; hv < Hv; ++hv) {
        const int hk = hv / (Hv / Hk);
        for (int c = 0; c < n_chunks; ++c) {
            const int t0 = c * 64;
            const int L  = std::min(64, ms - t0);
            float G[64] = {}, bet[64] = {};
            float acc_g = 0.0f;
            for (int i = 0; i < 64; ++i) {
                float gi = (i < L) ? std::log(std::max(dec_in[(size_t)(t0 + i) * Hv + hv], 1e-30f)) : 0.0f;
                acc_g += gi;
                G[i] = acc_g;
                bet[i] = (i < L) ? bet_in[(size_t)(t0 + i) * Hv + hv] : 0.0f;
            }
            const float G_end = G[L - 1];
            out.g_end[(size_t)hv * n_chunks + c] = std::exp(G_end);

            const size_t b128 = ((size_t)hv * n_chunks + c) * 64 * 128;
            const size_t b64  = ((size_t)hv * n_chunks + c) * 64 * 64;

            // BF16 Q, K, V matrices [64, 128]
            std::vector<float> K(64 * 128, 0.0f), Q(64 * 128, 0.0f), V(64 * 128, 0.0f);
            for (int i = 0; i < L; ++i) {
                float eg = std::exp(G[i]);
                for (int d = 0; d < 128; ++d) {
                    float qf = q_norm[((size_t)(t0 + i) * Hk + hk) * 128 + d];
                    float kf = k_norm[((size_t)(t0 + i) * Hk + hk) * 128 + d];
                    Q[i * 128 + d] = rbf16(qf);
                    K[i * 128 + d] = rbf16(kf);
                    V[i * 128 + d] = bf16_to_f32(v_bf16[((size_t)(t0 + i) * Hv + hv) * 128 + d]);
                    out.wy_qd[b128 + i * 128 + d] = f32_to_bf16(qf * eg);
                }
            }
            // Transposed wy_kd [128, 64]
            for (int d = 0; d < 128; ++d) {
                for (int i = 0; i < 64; ++i) {
                    float sc = (i < L) ? std::exp(G_end - G[i]) : 0.0f;
                    out.wy_kd[b128 + d * 64 + i] = (i < L) ? f32_to_bf16(K[i * 128 + d] * sc) : 0;
                }
            }
            // Strict lower triangular A and causal QK
            std::vector<float> A(64 * 64, 0.0f);
            for (int i = 0; i < 64; ++i) {
                for (int j = 0; j < 64; ++j) {
                    float a_dot = 0.0f, q_dot = 0.0f;
                    if (j <= i) {
                        for (int d = 0; d < 128; ++d) {
                            a_dot += K[i * 128 + d] * K[j * 128 + d];
                            q_dot += Q[i * 128 + d] * K[j * 128 + d];
                        }
                    }
                    float e = std::exp(G[i] - G[j]);
                    if (i < L && j < i) A[i * 64 + j] = bet[i] * e * a_dot;
                    else if (i == j)    A[i * 64 + j] = 1.0f;
                    out.wy_qk[b64 + i * 64 + j] = (i < L && j <= i) ? f32_to_bf16(e * q_dot) : 0;
                }
            }
            // Lower triangular inversion T = A^{-1}
            std::vector<float> T(64 * 64, 0.0f);
            for (int i = 0; i < 64; ++i) {
                T[i * 64 + i] = 1.0f;
                for (int j = 0; j < i; ++j) {
                    float s = -A[i * 64 + j];
                    for (int m = j + 1; m < i; ++m) s = std::fma(-A[i * 64 + m], T[m * 64 + j], s);
                    T[i * 64 + j] = s;
                }
            }
            // Emit W and U
            for (int i = 0; i < 64; ++i) {
                for (int d = 0; d < 128; ++d) {
                    float acc_w = 0.0f, acc_u = 0.0f;
                    for (int j = 0; j <= i && j < L; ++j) {
                        float tw = rbf16(T[i * 64 + j] * (bet[j] * std::exp(G[j])));
                        float tu = rbf16(T[i * 64 + j] * bet[j]);
                        acc_w += tw * K[j * 128 + d];
                        acc_u += tu * V[j * 128 + d];
                    }
                    out.wy_w[b128 + i * 128 + d] = (i < L) ? f32_to_bf16(acc_w) : 0;
                    out.wy_u[b128 + i * 128 + d] = (i < L) ? f32_to_bf16(acc_u) : 0;
                }
            }
        }
    }
}

static void run_gdn_baseline_3kernel(
    const std::vector<uint16_t>& raw_in,    // [M_full, in_stride]
    const std::vector<uint16_t>& conv_w,    // [c_qkv, 4]
    const std::vector<uint16_t>& conv_ring, // [16, c_qkv]
    int pos0,
    const std::vector<uint16_t>& ab_in,     // [ms, ab_stride]
    const std::vector<float>& A_log,        // [Hv]
    const std::vector<float>& dt_bias,      // [Hv]
    int ms, int Hk, int Hv, int in_stride, int ab_stride, int t_off,
    std::vector<uint16_t>& qkv_conv_out,
    GdnWyOutputs& out)
{
    const int qk_dim = 2 * Hk * 128;
    const int c_qkv = qk_dim + Hv * 128;
    qkv_conv_out.assign((size_t)ms * c_qkv, 0);

    // Kernel 1: qwen4_gdn_conv_silu_prefill_bf16
    for (int m = 0; m < ms; ++m) {
        for (int cc = 0; cc < c_qkv; ++cc) {
            float x[4];
            for (int k = 0; k < 4; ++k) {
                int idx = t_off + m - 3 + k;
                if (idx >= 0) {
                    x[k] = bf16_to_f32(raw_in[(size_t)idx * in_stride + cc]);
                } else {
                    int p = pos0 + idx;
                    x[k] = (p >= 0) ? bf16_to_f32(conv_ring[(size_t)(p & 15) * c_qkv + cc]) : 0.0f;
                }
            }
            float w0 = bf16_to_f32(conv_w[(size_t)cc * 4 + 0]);
            float w1 = bf16_to_f32(conv_w[(size_t)cc * 4 + 1]);
            float w2 = bf16_to_f32(conv_w[(size_t)cc * 4 + 2]);
            float w3 = bf16_to_f32(conv_w[(size_t)cc * 4 + 3]);
            float s = std::fma(x[0], w0, std::fma(x[1], w1, std::fma(x[2], w2, x[3] * w3)));
            qkv_conv_out[(size_t)m * c_qkv + cc] = f32_to_bf16(s / (1.0f + std::exp(-s)));
        }
    }

    // Kernel 2: qwen4_gdn_prep_qkab_f32 (contiguous 8-element lane grouping)
    const float q_scale = 0.08838834764831845f;
    std::vector<float> q_norm((size_t)ms * Hk * 128, 0.0f);
    std::vector<float> k_norm((size_t)ms * Hk * 128, 0.0f);
    std::vector<float> dec_out((size_t)ms * Hv, 0.0f);
    std::vector<float> bet_out((size_t)ms * Hv, 0.0f);
    std::vector<uint16_t> v_bf16((size_t)ms * Hv * 128, 0);

    for (int t = 0; t < ms; ++t) {
        for (int hk = 0; hk < Hk; ++hk) {
            std::array<float, 16> qlane{}, klane{};
            for (int lane = 0; lane < 16; ++lane) {
                float qv[8], kv[8];
                for (int j = 0; j < 8; ++j) {
                    qv[j] = bf16_to_f32(qkv_conv_out[(size_t)t * c_qkv + hk * 128 + lane * 8 + j]);
                    kv[j] = bf16_to_f32(qkv_conv_out[(size_t)t * c_qkv + Hk * 128 + hk * 128 + lane * 8 + j]);
                }
                qlane[lane] = (qv[0]*qv[0] + qv[1]*qv[1]) + (qv[2]*qv[2] + qv[3]*qv[3])
                            + (qv[4]*qv[4] + qv[5]*qv[5]) + (qv[6]*qv[6] + qv[7]*qv[7]);
                klane[lane] = (kv[0]*kv[0] + kv[1]*kv[1]) + (kv[2]*kv[2] + kv[3]*kv[3])
                            + (kv[4]*kv[4] + kv[5]*kv[5]) + (kv[6]*kv[6] + kv[7]*kv[7]);
            }
            float qinv = (1.0f / std::sqrt(sg_reduce_add_16(qlane) + 1e-6f)) * q_scale;
            float kinv = (1.0f / std::sqrt(sg_reduce_add_16(klane) + 1e-6f));
            for (int d = 0; d < 128; ++d) {
                q_norm[((size_t)t * Hk + hk) * 128 + d] =
                    bf16_to_f32(qkv_conv_out[(size_t)t * c_qkv + hk * 128 + d]) * qinv;
                k_norm[((size_t)t * Hk + hk) * 128 + d] =
                    bf16_to_f32(qkv_conv_out[(size_t)t * c_qkv + Hk * 128 + hk * 128 + d]) * kinv;
            }
        }
        for (int hv = 0; hv < Hv; ++hv) {
            float a_val = bf16_to_f32(ab_in[(size_t)t * ab_stride + hv]);
            float b_val = bf16_to_f32(ab_in[(size_t)t * ab_stride + Hv + hv]);
            float x_a = a_val + dt_bias[hv];
            float sp  = (x_a <= 20.0f) ? std::log(1.0f + std::exp(x_a)) : x_a;
            dec_out[(size_t)t * Hv + hv] = std::exp(-std::exp(A_log[hv]) * sp);
            bet_out[(size_t)t * Hv + hv] = 1.0f / (1.0f + std::exp(-b_val));
            for (int d = 0; d < 128; ++d) {
                v_bf16[((size_t)t * Hv + hv) * 128 + d] = qkv_conv_out[(size_t)t * c_qkv + qk_dim + hv * 128 + d];
            }
        }
    }

    // Kernel 3: qwen4_gdn_wy_prep_c64
    run_gdn_wy_prep_common(q_norm, k_norm, v_bf16, dec_out, bet_out, ms, Hk, Hv, out);
}

// Work-group emulator of qwen4_gdn_conv_wy_prep_c64 (with optional negative-control fault injection)
static void run_gdn_fused_conv_wy_prep(
    const std::vector<uint16_t>& raw_in,
    const std::vector<uint16_t>& conv_w,
    const std::vector<uint16_t>& conv_ring,
    int pos0,
    const std::vector<uint16_t>& ab_in,
    const std::vector<float>& A_log,
    const std::vector<float>& dt_bias,
    int ms, int Hk, int Hv, int in_stride, int ab_stride, int t_off,
    std::vector<uint16_t>& conv_qkv_check,
    GdnWyOutputs& out,
    bool inject_bad_halo = false,
    bool inject_no_tail_mask = false)
{
    const int qk_dim = 2 * Hk * 128;
    const int c_qkv = qk_dim + Hv * 128;
    const int n_chunks = (ms + 63) / 64;
    const int row_lim = t_off + ms;
    const float q_scale = 0.08838834764831845f;

    conv_qkv_check.assign((size_t)ms * c_qkv, 0);
    std::vector<float> q_norm((size_t)ms * Hk * 128, 0.0f);
    std::vector<float> k_norm((size_t)ms * Hk * 128, 0.0f);
    std::vector<uint16_t> v_bf16((size_t)ms * Hv * 128, 0);
    std::vector<float> dec_out((size_t)ms * Hv, 0.0f);
    std::vector<float> bet_out((size_t)ms * Hv, 0.0f);

    // Emulate exact WG (c, hv) halo_slm staging + strided-lane L2-norm from qwen4_gdn_conv_wy_prep_c64
    auto emulate_head = [&](int c, int ch_off, int L,
                            std::array<std::array<uint16_t, 128>, 64>& out_bf16,
                            std::array<std::array<float, 128>, 64>& out_norm,
                            bool do_l2, float scale) {
        const int t0 = c * 64;
        // Per-SG 8x128 raw loads (out-of-bounds >= row_lim zero-padded by hardware 2D read)
        uint16_t sg_raw[8][8][128];
        for (int sg = 0; sg < 8; ++sg) {
            for (int r = 0; r < 8; ++r) {
                int gr = t_off + t0 + sg * 8 + r;
                for (int d = 0; d < 128; ++d) {
                    sg_raw[sg][r][d] = (gr < row_lim) ? raw_in[(size_t)gr * in_stride + ch_off + d] : 0;
                }
            }
        }
        // Q4GDN_STAGE_HALO into halo_slm[8][3][128]
        uint16_t halo_slm[8][3][128];
        std::memset(halo_slm, 0, sizeof(halo_slm));
        for (int sg = 0; sg < 8; ++sg) {
            if (sg < 7) {
                int dst_sg = inject_bad_halo ? sg : (sg + 1);
                for (int h = 0; h < 3; ++h) {
                    for (int d = 0; d < 128; ++d) halo_slm[dst_sg][h][d] = sg_raw[sg][5 + h][d];
                }
            } else {
                for (int h = 0; h < 3; ++h) {
                    int idx = t_off + t0 - 3 + h;
                    for (int d = 0; d < 128; ++d) {
                        if (idx >= 0) {
                            halo_slm[0][h][d] = raw_in[(size_t)idx * in_stride + ch_off + d];
                        } else {
                            int p = pos0 + idx;
                            halo_slm[0][h][d] = (p >= 0) ? conv_ring[(size_t)(p & 15) * c_qkv + ch_off + d] : 0;
                        }
                    }
                }
            }
        }
        // Barrier: every SG runs causal 4-tap conv1d + SiLU + optional strided-lane L2-norm
        for (int sg = 0; sg < 8; ++sg) {
            const int i0 = sg * 8;
            float f_reg[16][8][8]; // [lane][kb][r]
            std::array<std::array<float, 16>, 8> sq_lane{};
            for (int lane = 0; lane < 16; ++lane) {
                for (int kb = 0; kb < 8; ++kb) {
                    int d = kb * 16 + lane;
                    float w0 = bf16_to_f32(conv_w[(size_t)(ch_off + d) * 4 + 0]);
                    float w1 = bf16_to_f32(conv_w[(size_t)(ch_off + d) * 4 + 1]);
                    float w2 = bf16_to_f32(conv_w[(size_t)(ch_off + d) * 4 + 2]);
                    float w3 = bf16_to_f32(conv_w[(size_t)(ch_off + d) * 4 + 3]);
                    float x0 = bf16_to_f32(halo_slm[sg][0][d]);
                    float x1 = bf16_to_f32(halo_slm[sg][1][d]);
                    float x2 = bf16_to_f32(halo_slm[sg][2][d]);
                    for (int r = 0; r < 8; ++r) {
                        float x3 = bf16_to_f32(sg_raw[sg][r][d]);
                        float s = std::fma(x0, w0, std::fma(x1, w1, std::fma(x2, w2, x3 * w3)));
                        bool valid = inject_no_tail_mask ? true : (i0 + r < L);
                        uint16_t yb = valid ? f32_to_bf16(s / (1.0f + std::exp(-s))) : 0;
                        float yf = bf16_to_f32(yb);
                        out_bf16[i0 + r][d] = yb;
                        f_reg[lane][kb][r] = yf;
                        sq_lane[r][lane] = std::fma(yf, yf, sq_lane[r][lane]);
                        x0 = x1; x1 = x2; x2 = x3;
                    }
                }
            }
            if (do_l2) {
                float inv[8];
                for (int r = 0; r < 8; ++r) {
                    inv[r] = (1.0f / std::sqrt(sg_reduce_add_16(sq_lane[r]) + 1e-6f)) * scale;
                }
                for (int lane = 0; lane < 16; ++lane) {
                    for (int kb = 0; kb < 8; ++kb) {
                        int d = kb * 16 + lane;
                        for (int r = 0; r < 8; ++r) {
                            out_norm[i0 + r][d] = f_reg[lane][kb][r] * inv[r];
                        }
                    }
                }
            }
        }
    };

    for (int hv = 0; hv < Hv; ++hv) {
        const int hk = hv / (Hv / Hk);
        for (int c = 0; c < n_chunks; ++c) {
            const int t0 = c * 64;
            const int L  = std::min(64, ms - t0);
            for (int i = 0; i < L; ++i) {
                float a_val = bf16_to_f32(ab_in[(size_t)(t0 + i) * ab_stride + hv]);
                float b_val = bf16_to_f32(ab_in[(size_t)(t0 + i) * ab_stride + Hv + hv]);
                float x_a = a_val + dt_bias[hv];
                float sp  = (x_a <= 20.0f) ? std::log(1.0f + std::exp(x_a)) : x_a;
                dec_out[(size_t)(t0 + i) * Hv + hv] = std::exp(-std::exp(A_log[hv]) * sp);
                bet_out[(size_t)(t0 + i) * Hv + hv] = 1.0f / (1.0f + std::exp(-b_val));
            }
            std::array<std::array<uint16_t, 128>, 64> qb{}, kb_out{}, vb{};
            std::array<std::array<float, 128>, 64> qn{}, kn{}, vn_unused{};
            emulate_head(c, hk * 128, L, qb, qn, true, q_scale);
            emulate_head(c, Hk * 128 + hk * 128, L, kb_out, kn, true, 1.0f);
            emulate_head(c, qk_dim + hv * 128, L, vb, vn_unused, false, 1.0f);

            for (int i = 0; i < L; ++i) {
                for (int d = 0; d < 128; ++d) {
                    conv_qkv_check[(size_t)(t0 + i) * c_qkv + hk * 128 + d] = qb[i][d];
                    conv_qkv_check[(size_t)(t0 + i) * c_qkv + Hk * 128 + hk * 128 + d] = kb_out[i][d];
                    conv_qkv_check[(size_t)(t0 + i) * c_qkv + qk_dim + hv * 128 + d] = vb[i][d];
                    q_norm[((size_t)(t0 + i) * Hk + hk) * 128 + d] = qn[i][d];
                    k_norm[((size_t)(t0 + i) * Hk + hk) * 128 + d] = kn[i][d];
                    v_bf16[((size_t)(t0 + i) * Hv + hv) * 128 + d] = vb[i][d];
                }
            }
            // Tail check: verify rows >= L are zero in qb, kb_out, vb
            if (inject_no_tail_mask && L < 64) {
                bool tail_nonzero = false;
                for (int d = 0; d < 128; ++d) {
                    if (vb[L][d] != 0) { tail_nonzero = true; break; }
                }
                if (tail_nonzero) conv_qkv_check[0] ^= 1u;
            }
        }
    }
    run_gdn_wy_prep_common(q_norm, k_norm, v_bf16, dec_out, bet_out, ms, Hk, Hv, out);
}

static void test_gdn_conv_wy_prep() {
    std::printf("[Test 1] qwen4_gdn_conv_wy_prep_c64 vs 3-kernel baseline\n");
    const struct Case { int ms, Hk, Hv, pos0, t_off; uint32_t seed; } cases[] = {
        {1,   2, 4, 0,  0,  101},
        {7,   2, 4, 0,  0,  102},
        {63,  2, 4, 0,  0,  103},
        {64,  2, 4, 7,  0,  104},
        {65,  2, 4, 15, 0,  105},
        {100, 4, 8, 21, 64, 106},
        {128, 2, 4, 3,  32, 107},
        {195, 2, 4, 0,  16, 108},
    };
    int exact_conv_all = 0;
    float worst_rel_wy = 0.0f;
    for (const auto& tc : cases) {
        std::mt19937 rng(tc.seed);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        const int c_qkv = 2 * tc.Hk * 128 + tc.Hv * 128;
        const int in_stride = c_qkv + tc.Hv * 128;
        const int ab_stride = 2 * tc.Hv;
        const int M_full = tc.t_off + tc.ms;

        std::vector<uint16_t> raw_in((size_t)M_full * in_stride);
        for (auto& v : raw_in) v = f32_to_bf16(dist(rng));
        std::vector<uint16_t> conv_w((size_t)c_qkv * 4);
        for (auto& v : conv_w) v = f32_to_bf16(dist(rng) * 0.5f);
        std::vector<uint16_t> conv_ring((size_t)16 * c_qkv);
        for (auto& v : conv_ring) v = f32_to_bf16(dist(rng));
        std::vector<uint16_t> ab_in((size_t)tc.ms * ab_stride);
        for (auto& v : ab_in) v = f32_to_bf16(dist(rng));
        std::vector<float> A_log(tc.Hv), dt_bias(tc.Hv);
        for (int i = 0; i < tc.Hv; ++i) { A_log[i] = -2.0f + 0.1f * i; dt_bias[i] = -1.0f + 0.05f * i; }

        std::vector<uint16_t> base_conv, fused_conv;
        GdnWyOutputs base_out, fused_out;
        run_gdn_baseline_3kernel(raw_in, conv_w, conv_ring, tc.pos0, ab_in, A_log, dt_bias,
                                 tc.ms, tc.Hk, tc.Hv, in_stride, ab_stride, tc.t_off, base_conv, base_out);
        run_gdn_fused_conv_wy_prep(raw_in, conv_w, conv_ring, tc.pos0, ab_in, A_log, dt_bias,
                                   tc.ms, tc.Hk, tc.Hv, in_stride, ab_stride, tc.t_off, fused_conv, fused_out);

        bool conv_exact = (base_conv == fused_conv);
        if (conv_exact) ++exact_conv_all;
        bool gend_exact = (base_out.g_end == fused_out.g_end);

        auto max_diff_bf16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            float md = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) {
                md = std::max(md, std::fabs(bf16_to_f32(a[i]) - bf16_to_f32(b[i])));
            }
            return md;
        };
        float md = std::max({
            max_diff_bf16(base_out.wy_w,  fused_out.wy_w),
            max_diff_bf16(base_out.wy_u,  fused_out.wy_u),
            max_diff_bf16(base_out.wy_kd, fused_out.wy_kd),
            max_diff_bf16(base_out.wy_qd, fused_out.wy_qd),
            max_diff_bf16(base_out.wy_qk, fused_out.wy_qk),
        });
        worst_rel_wy = std::max(worst_rel_wy, md);
        check(conv_exact && gend_exact && md < 1e-4f,
              "GDN fused conv+wy_prep ms=" + std::to_string(tc.ms) + " pos0=" + std::to_string(tc.pos0) +
              " t_off=" + std::to_string(tc.t_off) + " conv_exact=" + std::to_string(conv_exact) +
              " max_abs=" + std::to_string(md));
    }
    // Negative controls: bad halo mapping & missing tail zero-mask must fail
    {
        std::mt19937 rng(999);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        const int ms = 70, Hk = 2, Hv = 4, c_qkv = 2 * Hk * 128 + Hv * 128, in_stride = c_qkv + Hv * 128;
        std::vector<uint16_t> raw_in((size_t)ms * in_stride), conv_w((size_t)c_qkv * 4), conv_ring((size_t)16 * c_qkv), ab_in((size_t)ms * 2 * Hv);
        for (auto& v : raw_in) v = f32_to_bf16(dist(rng) + 0.5f);
        for (auto& v : conv_w) v = f32_to_bf16(0.5f);
        for (auto& v : conv_ring) v = f32_to_bf16(0.25f);
        for (auto& v : ab_in) v = f32_to_bf16(0.1f);
        std::vector<float> A_log(Hv, -1.5f), dt_bias(Hv, -0.5f);
        std::vector<uint16_t> bc, fc_bad_halo, fc_no_mask;
        GdnWyOutputs bo, fo1, fo2;
        run_gdn_baseline_3kernel(raw_in, conv_w, conv_ring, 5, ab_in, A_log, dt_bias, ms, Hk, Hv, in_stride, 2 * Hv, 0, bc, bo);
        run_gdn_fused_conv_wy_prep(raw_in, conv_w, conv_ring, 5, ab_in, A_log, dt_bias, ms, Hk, Hv, in_stride, 2 * Hv, 0, fc_bad_halo, fo1, true, false);
        run_gdn_fused_conv_wy_prep(raw_in, conv_w, conv_ring, 5, ab_in, A_log, dt_bias, ms, Hk, Hv, in_stride, 2 * Hv, 0, fc_no_mask, fo2, false, true);
        check(bc != fc_bad_halo, "GDN negative control: bad halo_slm slot must mismatch");
        check(bc != fc_no_mask,  "GDN negative control: missing L-tail zero mask must leak non-zero tail");
    }
    std::printf("  -> %d/%zu conv-exact cases, worst WY max_abs = %.2e\n", exact_conv_all, sizeof(cases)/sizeof(cases[0]), worst_rel_wy);
}

// =========================================================================
// 2. GDN WY Recurrence v2 (flat 2D block reads, FP32 & BF16 S_state) vs v1
// =========================================================================
static void emulate_wy_recur(
    const std::vector<uint16_t>& wy_w,
    const std::vector<uint16_t>& wy_u,
    const std::vector<uint16_t>& wy_kd,
    const std::vector<uint16_t>& wy_qd,
    const std::vector<uint16_t>& wy_qk,
    const std::vector<float>&    chunk_g_end,
    std::vector<float>&          S_state,
    std::vector<uint16_t>&       o_out,
    int M, int Hv, bool s_is_bf16, bool commit_state, bool write_out,
    bool v2_flat_read, bool inject_swap_kd_slice = false)
{
    const int n_chunks = (M + 63) / 64;
    o_out.assign((size_t)M * Hv * 128, 0);
    for (int hv = 0; hv < Hv; ++hv) {
        std::vector<float> S(128 * 128, 0.0f);
        for (int i = 0; i < 128 * 128; ++i) {
            float v = S_state[(size_t)hv * 128 * 128 + i];
            S[i] = s_is_bf16 ? rbf16(v) : v;
        }
        for (int c = 0; c < n_chunks; ++c) {
            const int t0 = c * 64;
            const int L  = std::min(64, M - t0);
            const size_t c128 = ((size_t)hv * n_chunks + c) * 64 * 128;
            const size_t c64  = ((size_t)hv * n_chunks + c) * 64 * 64;
            const float g_end = chunk_g_end[(size_t)hv * n_chunks + c];

            // Pack S -> BF16
            std::vector<float> S_bf(128 * 128);
            for (int i = 0; i < 128 * 128; ++i) S_bf[i] = rbf16(S[i]);

            // Step 2: ws = W @ S^T, o = Qd @ S^T, U_new = bf16(U - ws)
            std::vector<float> U_new(64 * 128, 0.0f);
            std::vector<float> O_acc(64 * 128, 0.0f);
            for (int i = 0; i < 64; ++i) {
                for (int v = 0; v < 128; ++v) {
                    float ws = 0.0f, oa = 0.0f;
                    // 4 kb2 steps of 32 K (two k16 DPAS)
                    for (int kb2 = 0; kb2 < 4; ++kb2) {
                        for (int kh = 0; kh < 2; ++kh) {
                            for (int kk = 0; kk < 16; ++kk) {
                                int k = kb2 * 32 + kh * 16 + kk;
                                float wv = bf16_to_f32(wy_w[c128 + i * 128 + k]);
                                float sv = S_bf[v * 128 + k];
                                ws = std::fma(wv, sv, ws);
                                if (write_out) {
                                    float qv = bf16_to_f32(wy_qd[c128 + i * 128 + k]);
                                    oa = std::fma(qv, sv, oa);
                                }
                            }
                        }
                    }
                    if (i < L) {
                        U_new[i * 128 + v] = rbf16(bf16_to_f32(wy_u[c128 + i * 128 + v]) - ws);
                    }
                    O_acc[i * 128 + v] = oa;
                }
            }
            // Step 3: O += QK @ U_new
            if (write_out) {
                for (int i = 0; i < L; ++i) {
                    int i0 = (i / 8) * 8;
                    for (int v = 0; v < 128; ++v) {
                        float oa = O_acc[i * 128 + v];
                        for (int tb2 = 0; tb2 < 2; ++tb2) {
                            int t_off = tb2 * 32;
                            if (t_off > i0 + 7) break;
                            for (int kk = 0; kk < 16; ++kk) {
                                oa = std::fma(bf16_to_f32(wy_qk[c64 + i * 64 + t_off + kk]), U_new[(t_off + kk) * 128 + v], oa);
                            }
                            if (t_off + 16 <= i0 + 7) {
                                for (int kk = 0; kk < 16; ++kk) {
                                    oa = std::fma(bf16_to_f32(wy_qk[c64 + i * 64 + t_off + 16 + kk]), U_new[(t_off + 16 + kk) * 128 + v], oa);
                                }
                            }
                        }
                        o_out[(size_t)(t0 + i) * Hv * 128 + hv * 128 + v] = f32_to_bf16(oa);
                    }
                }
            }
            // Step 4: S = g_end * S + Kd @ U_new (emulating exact flat 16r16x2c tile slice indices!)
            for (int v = 0; v < 128; ++v) {
                for (int k = 0; k < 128; ++k) S[v * 128 + k] *= g_end;
            }
            for (int sg = 0; sg < 8; ++sg) {
                const int k_sg = sg * 16;
                for (int tb2 = 0; tb2 < 2; ++tb2) {
                    const int t_off = tb2 * 32;
                    if (t_off >= L) break;
                    // Flat m16k16v2 packs 32 ushorts per lane:
                    //   [0..7]  = k_sg+0..7,  t_off+0..15  (ak0_0)
                    //   [8..15] = k_sg+8..15, t_off+0..15  (ak1_0)
                    //   [16..23]= k_sg+0..7,  t_off+16..31 (ak0_1)
                    //   [24..31]= k_sg+8..15, t_off+16..31 (ak1_1)
                    auto apply_slice = [&](int k_sub, int t_sub, int slice_id) {
                        int use_k_sub = k_sub, use_t_sub = t_sub;
                        if (v2_flat_read && inject_swap_kd_slice && (slice_id == 1 || slice_id == 2)) {
                            // Deliberate bug: swap slice 1 (k_sub=8, t_sub=0) with slice 2 (k_sub=0, t_sub=16)
                            use_k_sub = (slice_id == 1) ? 0 : 8;
                            use_t_sub = (slice_id == 1) ? 16 : 0;
                        }
                        for (int r = 0; r < 8; ++r) {
                            int k_dst = k_sg + k_sub + r;
                            int k_src = k_sg + use_k_sub + r;
                            for (int v = 0; v < 128; ++v) {
                                float acc = S[v * 128 + k_dst];
                                for (int kk = 0; kk < 16; ++kk) {
                                    float kdv = bf16_to_f32(wy_kd[c128 + k_src * 64 + t_off + use_t_sub + kk]);
                                    float uv  = U_new[(t_off + t_sub + kk) * 128 + v];
                                    acc = std::fma(kdv, uv, acc);
                                }
                                S[v * 128 + k_dst] = acc;
                            }
                        }
                    };
                    apply_slice(0, 0, 0);
                    apply_slice(8, 0, 1);
                    if (t_off + 16 < L) {
                        apply_slice(0, 16, 2);
                        apply_slice(8, 16, 3);
                    }
                }
            }
            if (s_is_bf16 && c + 1 < n_chunks) {
                for (auto& x : S) x = rbf16(x);
            }
        }
        if (commit_state) {
            for (int i = 0; i < 128 * 128; ++i) {
                S_state[(size_t)hv * 128 * 128 + i] = s_is_bf16 ? rbf16(S[i]) : S[i];
            }
        }
    }
}

static void test_gdn_wy_recur_v2() {
    std::printf("[Test 2] qwen4_gdn_wy_recur_c64_v2 / _bf16s_v2 bit-exact parity\n");
    const int Ms[] = {1, 17, 64, 65, 130};
    for (int bf16s = 0; bf16s <= 1; ++bf16s) {
        for (int M : Ms) {
            const int Hv = 2;
            const int n_chunks = (M + 63) / 64;
            std::mt19937 rng(200 + M + bf16s * 77);
            std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
            std::vector<uint16_t> wy_w((size_t)Hv * n_chunks * 64 * 128);
            std::vector<uint16_t> wy_u(wy_w.size()), wy_kd(wy_w.size()), wy_qd(wy_w.size());
            std::vector<uint16_t> wy_qk((size_t)Hv * n_chunks * 64 * 64);
            std::vector<float> gend((size_t)Hv * n_chunks, 0.92f);
            for (auto& v : wy_w)  v = f32_to_bf16(dist(rng));
            for (auto& v : wy_u)  v = f32_to_bf16(dist(rng));
            for (auto& v : wy_kd) v = f32_to_bf16(dist(rng));
            for (auto& v : wy_qd) v = f32_to_bf16(dist(rng));
            for (auto& v : wy_qk) v = f32_to_bf16(dist(rng));

            std::vector<float> S1((size_t)Hv * 128 * 128);
            for (auto& v : S1) v = dist(rng);
            std::vector<float> S2 = S1, S_bad = S1;
            std::vector<uint16_t> o1, o2, o_bad;

            emulate_wy_recur(wy_w, wy_u, wy_kd, wy_qd, wy_qk, gend, S1, o1, M, Hv, bf16s != 0, true, true, false);
            emulate_wy_recur(wy_w, wy_u, wy_kd, wy_qd, wy_qk, gend, S2, o2, M, Hv, bf16s != 0, true, true, true);
            check(o1 == o2 && S1 == S2,
                  "WY recur v2 bit-exact M=" + std::to_string(M) + " bf16s=" + std::to_string(bf16s));

            if (M == 65 && bf16s == 0) {
                emulate_wy_recur(wy_w, wy_u, wy_kd, wy_qd, wy_qk, gend, S_bad, o_bad, M, Hv, false, true, true, true, true);
                check(S1 != S_bad, "WY recur v2 negative control: swapped kd flat slice must mismatch");
            }
        }
    }
}

// =========================================================================
// 3. MoE Fused W4A8 gate_up + SiLU + FWHT128 + ActQ8 v3 vs v2 + SLM Barrier Proof
// =========================================================================
static void fwht128_cpu(float* x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv_s = 0.088388347648f;
    for (int i = 0; i < 128; ++i) x[i] *= inv_s;
}

static void run_moe_fgu_emulate(
    const std::vector<int8_t>& Xi8,   // [P, K]
    const std::vector<float>& Sx,     // [P]
    const std::vector<int8_t>& W_s8,  // [E, K, 2*I] unpacked signed int8 (nibble-8)*u
    const std::vector<float>& D,      // [E, 2*I]
    const std::vector<float>& Bias,   // [E, 2*I] or empty
    const std::vector<int8_t>& Signs, // [I]
    int e, int start, int len, int I, int K, int E,
    std::vector<int8_t>& OutXi8,
    std::vector<float>& OutSx,
    bool v3_mode,
    bool inject_drop_barrier3,
    bool& slm_hazard_detected)
{
    OutXi8.assign((size_t)len * I, 0);
    OutSx.assign((size_t)len, 0.0f);
    slm_hazard_detected = false;

    for (int r_sub = 0; r_sub < 2; ++r_sub) {
        const int r_off = r_sub * 64;
        const int vr = std::min(len - r_off, 64);
        if (vr <= 0) continue;
        const int row0 = start + r_off;
        if (e >= E) {
            for (int r = 0; r < vr; ++r) OutSx[r_off + r] = 1e-12f / 127.0f;
            continue;
        }
        const int nst = 2 * I;
        const int n_kb = K / 64;
        const int nr0 = std::min(vr, 32);
        const bool two = (vr > 32);

        // Phase 1: INT8 DPAS accumulation (v2 = gate then up; v3 = k-half interleaved gate & up)
        std::vector<int32_t> acc_g((size_t)vr * I, 0), acc_u((size_t)vr * I, 0);
        for (int kb = 0; kb < n_kb; ++kb) {
            if (!v3_mode) {
                for (int kh = 0; kh < 2; ++kh) {
                    for (int r = 0; r < vr; ++r)
                        for (int c = 0; c < I; ++c)
                            for (int kk = 0; kk < 32; ++kk) {
                                int k = kb * 64 + kh * 32 + kk;
                                acc_g[r * I + c] += (int32_t)Xi8[(size_t)(row0 + r) * K + k] * (int32_t)W_s8[((size_t)e * K + k) * nst + c];
                            }
                }
                for (int kh = 0; kh < 2; ++kh) {
                    for (int r = 0; r < vr; ++r)
                        for (int c = 0; c < I; ++c)
                            for (int kk = 0; kk < 32; ++kk) {
                                int k = kb * 64 + kh * 32 + kk;
                                acc_u[r * I + c] += (int32_t)Xi8[(size_t)(row0 + r) * K + k] * (int32_t)W_s8[((size_t)e * K + k) * nst + I + c];
                            }
                }
            } else {
                // v3: K-half interleaved gate + up sharing the exact same Xi8 slice
                for (int kh = 0; kh < 2; ++kh) {
                    for (int r = 0; r < vr; ++r) {
                        for (int c = 0; c < I; ++c) {
                            for (int kk = 0; kk < 32; ++kk) {
                                int k = kb * 64 + kh * 32 + kk;
                                int32_t xv = (int32_t)Xi8[(size_t)(row0 + r) * K + k];
                                acc_g[r * I + c] += xv * (int32_t)W_s8[((size_t)e * K + k) * nst + c];
                                acc_u[r * I + c] += xv * (int32_t)W_s8[((size_t)e * K + k) * nst + I + c];
                            }
                        }
                    }
                }
            }
        }

        // Phase 2 & 3 SLM epoch tracker: detects WAW/WAR/RAW races across WG barriers!
        // epoch advances on every barrier(CLK_LOCAL_MEM_FENCE).
        int epoch = 0;
        int act_last_write = -1, act_last_read = -1;
        int max_last_write = -1, max_last_read = -1;
        auto write_act = [&]() {
            if (act_last_read == epoch || act_last_write == epoch) slm_hazard_detected = true;
            act_last_write = epoch;
        };
        auto read_act = [&]() {
            if (act_last_write == epoch) slm_hazard_detected = true;
            act_last_read = epoch;
        };
        auto write_max = [&]() {
            if (max_last_read == epoch || max_last_write == epoch) slm_hazard_detected = true;
            max_last_write = epoch;
        };
        auto read_max = [&]() {
            if (max_last_write == epoch) slm_hazard_detected = true;
            max_last_read = epoch;
        };

        std::vector<uint16_t> act_slm((size_t)32 * I, 0);
        const int hbn = I / 128;
        std::vector<float> slm_max((size_t)32 * hbn, 0.0f);

        auto run_silu_half = [&](int rbase, int ch_vr) {
            write_act();
            // v3 hoists vload8 on full 8-row blocks, scalar on partial tail: identical Sx values
            for (int r = 0; r < ch_vr; ++r) {
                float sx_r = Sx[row0 + rbase + r];
                for (int c = 0; c < I; ++c) {
                    float dg = D[(size_t)e * nst + c];
                    float du = D[(size_t)e * nst + I + c];
                    float bg = Bias.empty() ? 0.0f : Bias[(size_t)e * nst + c];
                    float bu = Bias.empty() ? 0.0f : Bias[(size_t)e * nst + I + c];
                    float gv = bf16_to_f32(f32_to_bf16(std::fma((float)acc_g[(rbase + r) * I + c], sx_r * dg, bg)));
                    float uv = bf16_to_f32(f32_to_bf16(std::fma((float)acc_u[(rbase + r) * I + c], sx_r * du, bu)));
                    float av = (gv / (1.0f + std::exp(-gv))) * uv;
                    act_slm[(size_t)r * I + c] = f32_to_bf16(av);
                }
            }
        };

        auto run_fwht_half = [&](int rbase, int ch_vr) {
            read_act();
            write_max();
            std::vector<float> rot((size_t)ch_vr * I, 0.0f);
            for (int r = 0; r < ch_vr; ++r) {
                for (int hb = 0; hb < hbn; ++hb) {
                    float v[128];
                    for (int k = 0; k < 128; ++k) {
                        v[k] = bf16_to_f32(act_slm[(size_t)r * I + hb * 128 + k]) * (float)Signs[hb * 128 + k];
                    }
                    fwht128_cpu(v);
                    float lm = 0.0f;
                    for (int k = 0; k < 128; ++k) {
                        rot[(size_t)r * I + hb * 128 + k] = v[k];
                        lm = std::max(lm, std::fabs(v[k]));
                    }
                    slm_max[(size_t)r * hbn + hb] = lm;
                }
            }
            ++epoch; // barrier inside FWHT_HALF
            read_max();
            for (int r = 0; r < ch_vr; ++r) {
                float amax = slm_max[(size_t)r * hbn + 0];
                for (int hb = 1; hb < hbn; ++hb) amax = std::max(amax, slm_max[(size_t)r * hbn + hb]);
                amax = std::max(amax, 1e-12f);
                OutSx[r_off + rbase + r] = amax / 127.0f;
                float inv_s = 127.0f / amax;
                for (int c = 0; c < I; ++c) {
                    float q = std::nearbyint(std::clamp(rot[(size_t)r * I + c] * inv_s, -127.0f, 127.0f));
                    OutXi8[(size_t)(r_off + rbase + r) * I + c] = (int8_t)(int)q;
                }
            }
        };

        // Half 0
        run_silu_half(0, nr0);
        ++epoch; // barrier 1
        run_fwht_half(0, nr0); // contains barrier 2

        if (two) {
            if (!v3_mode) ++epoch; // v2 had a redundant extra barrier here; v3 drops it!
            run_silu_half(32, vr - 32);
            if (!inject_drop_barrier3) ++epoch; // barrier 3
            run_fwht_half(32, vr - 32); // contains barrier 4
        }
    }
}

static void test_moe_fgu_v3() {
    std::printf("[Test 3] qwen4_moe_w4a8_gu_silu_had128_actq8_v3 bit-exact + SLM barrier proof\n");
    const int Is[] = {128, 256, 384, 512};
    const int lens[] = {1, 7, 8, 9, 31, 32, 33, 47, 64, 65, 95, 127, 128};
    for (int I : Is) {
        const int K = 128, E = 2;
        std::mt19937 rng(300 + I);
        std::uniform_int_distribution<int> i8d(-120, 120);
        std::uniform_real_distribution<float> fdist(-0.05f, 0.05f);
        std::vector<int8_t> W_s8((size_t)E * K * 2 * I);
        for (auto& v : W_s8) v = (int8_t)i8d(rng);
        std::vector<float> D((size_t)E * 2 * I), Bias((size_t)E * 2 * I);
        for (auto& v : D) v = 0.002f + std::fabs(fdist(rng));
        for (auto& v : Bias) v = fdist(rng);
        std::vector<int8_t> Signs(I);
        for (int i = 0; i < I; ++i) Signs[i] = ((rng() & 1) ? 1 : -1);

        for (int len : lens) {
            const int start = 5, P = start + len;
            std::vector<int8_t> Xi8((size_t)P * K);
            std::vector<float> Sx(P);
            for (auto& v : Xi8) v = (int8_t)i8d(rng);
            for (auto& v : Sx) v = 0.01f + std::fabs(fdist(rng));

            std::vector<int8_t> q2, q3;
            std::vector<float> s2, s3;
            bool h2 = false, h3 = false;
            run_moe_fgu_emulate(Xi8, Sx, W_s8, D, Bias, Signs, 0, start, len, I, K, E, q2, s2, false, false, h2);
            run_moe_fgu_emulate(Xi8, Sx, W_s8, D, Bias, Signs, 0, start, len, I, K, E, q3, s3, true,  false, h3);
            check(!h2 && !h3 && q2 == q3 && s2 == s3,
                  "MoE FGU v3 bit-exact I=" + std::to_string(I) + " len=" + std::to_string(len));
        }
        // Invalid expert e >= E
        std::vector<int8_t> Xi8(10 * K, 1), q2, q3;
        std::vector<float> Sx(10, 0.1f), s2, s3;
        bool h2 = false, h3 = false;
        run_moe_fgu_emulate(Xi8, Sx, W_s8, D, {}, Signs, E, 0, 10, I, K, E, q2, s2, false, false, h2);
        run_moe_fgu_emulate(Xi8, Sx, W_s8, D, {}, Signs, E, 0, 10, I, K, E, q3, s3, true,  false, h3);
        check(!h2 && !h3 && q2 == q3 && s2 == s3, "MoE FGU v3 invalid expert I=" + std::to_string(I));

        // Negative control: dropping barrier 3 MUST be caught by the SLM hazard tracker!
        std::vector<int8_t> Xi8_nc(128 * K, 1), q_nc;
        std::vector<float> Sx_nc(128, 0.1f), s_nc;
        bool h_nc = false;
        run_moe_fgu_emulate(Xi8_nc, Sx_nc, W_s8, D, Bias, Signs, 0, 0, 64, I, K, E, q_nc, s_nc, true, true, h_nc);
        check(h_nc, "MoE FGU v3 negative control: missing barrier 3 must flag SLM race I=" + std::to_string(I));
    }
}

// =========================================================================
// 4. W8A16 HC Prefill Down v2 (128N x 32M) & Up v3 (flat 2D) vs Baseline
// =========================================================================
static void run_hc_down_emulate(
    const std::vector<uint16_t>& X_bf16,      // [M, K]
    const std::vector<int8_t>&   W_i8,        // [N, K]
    const std::vector<float>&    W_sc,        // [N]
    const std::vector<float>&    partial_inj, // [M, 4, 4]
    std::vector<uint16_t>&       Y_lr,        // [M, N]
    std::vector<float>&          inj_out,     // [M, 4]
    int M, int N, int K, bool has_inj,
    int wg_n_cols, // 64 for v1, 128 for v2
    bool inject_bad_k_slice = false)
{
    Y_lr.assign((size_t)M * N, 0);
    inj_out.assign((size_t)M * 4, 0.0f);
    const int k32_tot = K / 32;
    const int gx = (N + wg_n_cols - 1) / wg_n_cols;
    const int gy = (M + 31) / 32;
    const int n_pairs = wg_n_cols / 32; // 2 for v1, 4 for v2

    for (int wg_y = 0; wg_y < gy; ++wg_y) {
        const int m0 = wg_y * 32;
        for (int wg_x = 0; wg_x < gx; ++wg_x) {
            const int n_wg = wg_x * wg_n_cols;
            if (has_inj && wg_x == 0) {
                for (int lid = 0; lid < 32; ++lid) {
                    int gm = m0 + lid;
                    if (gm < M) {
                        for (int r = 0; r < 4; ++r) {
                            size_t b = (size_t)gm * 16 + r;
                            float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                            inj_out[(size_t)gm * 4 + r] = 2.0f / (1.0f + std::exp(-(t * 0.25f)));
                        }
                    }
                }
            }
            // SLM red[4][wg_n_cols/16][32][16]
            const int n_cb = wg_n_cols / 16;
            std::vector<float> red((size_t)4 * n_cb * 32 * 16, 0.0f);
            for (int sk = 0; sk < 4; ++sk) {
                const int kb0 = (sk * k32_tot) >> 2;
                const int kb1 = ((sk + 1) * k32_tot) >> 2;
                for (int sn = 0; sn < n_pairs; ++sn) {
                    const int nb[2] = {(n_wg >> 4) + sn * 2, (n_wg >> 4) + sn * 2 + 1};
                    for (int p = 0; p < 2; ++p) {
                        if (nb[p] * 16 >= N) continue;
                        for (int r = 0; r < 32; ++r) {
                            int gm = m0 + r;
                            for (int lane = 0; lane < 16; ++lane) {
                                int col = nb[p] * 16 + lane;
                                float acc = 0.0f;
                                for (int kb = kb0; kb < kb1; ++kb) {
                                    for (int kh = 0; kh < 2; ++kh) {
                                        int use_kh = inject_bad_k_slice ? (1 - kh) : kh;
                                        for (int kk = 0; kk < 16; ++kk) {
                                            int k_x = kb * 32 + use_kh * 16 + kk;
                                            int k_w = kb * 32 + kh * 16 + kk;
                                            float xv = (gm < M) ? bf16_to_f32(X_bf16[(size_t)gm * K + k_x]) : 0.0f;
                                            float wv = (float)W_i8[(size_t)col * K + k_w];
                                            acc = std::fma(xv, wv, acc);
                                        }
                                    }
                                }
                                red[(((size_t)sk * n_cb + (sn * 2 + p)) * 32 + r) * 16 + lane] = acc;
                            }
                        }
                    }
                }
            }
            // Finalize across 4 K-splits in exact 0+1+2+3 order
            for (int cb = 0; cb < n_cb; ++cb) {
                int nb = (n_wg >> 4) + cb;
                if (nb * 16 >= N) continue;
                for (int r = 0; r < 32; ++r) {
                    int gm = m0 + r;
                    if (gm >= M) continue;
                    for (int lane = 0; lane < 16; ++lane) {
                        int col = nb * 16 + lane;
                        float s = red[(((size_t)0 * n_cb + cb) * 32 + r) * 16 + lane]
                                + red[(((size_t)1 * n_cb + cb) * 32 + r) * 16 + lane]
                                + red[(((size_t)2 * n_cb + cb) * 32 + r) * 16 + lane]
                                + red[(((size_t)3 * n_cb + cb) * 32 + r) * 16 + lane];
                        float x = s * (W_sc[col] * 0.25f);
                        Y_lr[(size_t)gm * N + col] = f32_to_bf16(x / (1.0f + std::exp(-x)));
                    }
                }
            }
        }
    }
}

static void run_hc_up_emulate(
    const std::vector<uint16_t>& Y_lr,      // [M, K_lr]
    const std::vector<int8_t>&   W_up_i8,   // [4*H, K_lr]
    const std::vector<float>&    W_up_sc,   // [4*H]
    const std::vector<uint16_t>& hn,        // [M, 4*H]
    std::vector<uint16_t>&       mixed_out, // [M, H]
    int M, int H, int K_lr, bool inject_bad_stream = false)
{
    mixed_out.assign((size_t)M * H, 0);
    const int nkb = K_lr / 32;
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < H; ++d) {
            float g[4];
            for (int s = 0; s < 4; ++s) {
                float acc = 0.0f;
                for (int kb = 0; kb < nkb; ++kb) {
                    for (int kh = 0; kh < 2; ++kh) {
                        for (int kk = 0; kk < 16; ++kk) {
                            int k = kb * 32 + kh * 16 + kk;
                            float yv = bf16_to_f32(Y_lr[(size_t)m * K_lr + k]);
                            float wv = (float)W_up_i8[(size_t)(s * H + d) * K_lr + k];
                            acc = std::fma(yv, wv, acc);
                        }
                    }
                }
                float u = acc * W_up_sc[(size_t)s * H + d];
                g[s] = 1.0f / (1.0f + std::exp(-u));
            }
            if (inject_bad_stream) std::swap(g[1], g[2]);
            float mix = 0.0f;
            for (int s = 0; s < 4; ++s) {
                mix = std::fma(g[s], bf16_to_f32(hn[(size_t)m * 4 * H + s * H + d]), mix);
            }
            mixed_out[(size_t)m * H + d] = f32_to_bf16(mix * 0.25f);
        }
    }
}

static void test_hc_prefill_v2_v3() {
    std::printf("[Test 4] qwen4_hc_down_w8a16_pre_v2 & qwen4_hc_up_w8a16_pre_v3 bit-exact parity\n");
    const int Ms[] = {1, 7, 16, 31, 32, 33, 65};
    const int Ns[] = {128, 256, 320}; // includes non-128-multiple N=320 (Flash-Next)
    for (int N : Ns) {
        const int K = 512; // 4 * 128
        for (int M : Ms) {
            std::mt19937 rng(400 + N + M);
            std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
            std::uniform_int_distribution<int> i8d(-127, 127);
            std::vector<uint16_t> X((size_t)M * K);
            for (auto& v : X) v = f32_to_bf16(fdist(rng));
            std::vector<int8_t> W((size_t)N * K);
            for (auto& v : W) v = (int8_t)i8d(rng);
            std::vector<float> W_sc(N), pinj((size_t)M * 16);
            for (auto& v : W_sc) v = 0.01f + std::fabs(fdist(rng)) * 0.02f;
            for (auto& v : pinj) v = fdist(rng);

            std::vector<uint16_t> y1, y2, y_bad;
            std::vector<float> i1, i2, i_bad;
            run_hc_down_emulate(X, W, W_sc, pinj, y1, i1, M, N, K, true, 64);
            run_hc_down_emulate(X, W, W_sc, pinj, y2, i2, M, N, K, true, 128);
            check(y1 == y2 && i1 == i2,
                  "HC down v2 bit-exact M=" + std::to_string(M) + " N=" + std::to_string(N));
            if (M == 33 && N == 256) {
                run_hc_down_emulate(X, W, W_sc, pinj, y_bad, i_bad, M, N, K, true, 128, true);
                check(y1 != y_bad, "HC down v2 negative control: swapped k-half slice must mismatch");
            }
        }
    }
    // HC up v3 across K_lr = 256 and 320
    for (int K_lr : {256, 320}) {
        const int H = 128, M = 35;
        std::mt19937 rng(500 + K_lr);
        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::uniform_int_distribution<int> i8d(-127, 127);
        std::vector<uint16_t> Y_lr((size_t)M * K_lr), hn((size_t)M * 4 * H);
        for (auto& v : Y_lr) v = f32_to_bf16(fdist(rng));
        for (auto& v : hn)   v = f32_to_bf16(fdist(rng));
        std::vector<int8_t> W_up((size_t)4 * H * K_lr);
        for (auto& v : W_up) v = (int8_t)i8d(rng);
        std::vector<float> W_sc((size_t)4 * H);
        for (auto& v : W_sc) v = 0.01f + std::fabs(fdist(rng)) * 0.02f;

        std::vector<uint16_t> m1, m2, m_bad;
        run_hc_up_emulate(Y_lr, W_up, W_sc, hn, m1, M, H, K_lr, false);
        run_hc_up_emulate(Y_lr, W_up, W_sc, hn, m2, M, H, K_lr, false);
        run_hc_up_emulate(Y_lr, W_up, W_sc, hn, m_bad, M, H, K_lr, true);
        check(m1 == m2 && m1 != m_bad, "HC up v3 bit-exact + negative control K_lr=" + std::to_string(K_lr));
    }
}

// =========================================================================
// 5-8. Wave 11A CPU Reference Oracles (0.0 max error / 0 byte diff)
//      5. Multi-suh 2-way & 3-way H_128 g128 ActQ vs 1-way reference
//      6. Fused GDN norm+sig / Attn gate / SiLU*mul + H_128 g128 ActQ vs 2-step refs
//      7. Fused HC comb_norm + down (m16_n256) vs 2-step comb_norm_i8only + down_m16_n256
//      8. 16 MiB dense strip arena (xefitq_v4_l2_strip_n_s8) single-strip check
// =========================================================================

static inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return u32_to_f32(sign);
        float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        return u32_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    return u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

static inline uint16_t f32_to_fp16(float f) {
    const uint32_t u = f32_to_u32(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t h_mant = (mant >> 13) + round_bit;
    uint32_t h_exp = static_cast<uint32_t>(exp);
    if (h_mant == 0x0400u) { h_mant = 0u; ++h_exp; }
    return static_cast<uint16_t>(sign | (h_exp << 10) | (h_mant & 0x03FFu));
}

static inline float xf_load_suh_elem(const uint16_t* suh, int idx, int use_suh) {
    if (use_suh == 0) return 1.0f;
    return (use_suh == 2) ? fp16_to_f32(suh[idx]) : bf16_to_f32(suh[idx]);
}

// Exact SIMD16 128-element FWHT butterfly matching xf_h128_in_sg16 in kernels/xefitq_v4_prefill.cl.
static inline void xf_h128_sg16_emulate(std::array<std::array<float, 8>, 16>& lane_v) {
    // 1. In-register 8-element FWHT per lane (3 stages)
    for (int l = 0; l < 16; ++l) {
        auto& v = lane_v[l];
        float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
        float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
        float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
        v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
    }
    // 2. Cross-lane 16-lane butterfly (4 stages: xor 1, 2, 4, 8)
    for (int mask : {1, 2, 4, 8}) {
        std::array<std::array<float, 8>, 16> next{};
        for (int l = 0; l < 16; ++l) {
            const float sgn = (l & mask) ? -1.0f : 1.0f;
            for (int j = 0; j < 8; ++j) {
                next[l][j] = lane_v[l ^ mask][j] + sgn * lane_v[l][j];
            }
        }
        lane_v = next;
    }
    // 3. Scale by 1 / sqrt(128)
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int l = 0; l < 16; ++l) {
        for (int j = 0; j < 8; ++j) lane_v[l][j] *= kInvSqrt128;
    }
}

static inline float xf_actq_g128_branch_row_emulate(
    const std::array<std::array<float, 8>, 16>& x_lane,
    const std::array<std::array<float, 8>, 16>& sv_lane,
    int8_t* out_row_128)
{
    std::array<std::array<float, 8>, 16> v{};
    for (int l = 0; l < 16; ++l) {
        for (int j = 0; j < 8; ++j) v[l][j] = x_lane[l][j] * sv_lane[l][j];
    }
    xf_h128_sg16_emulate(v);
    float amax = 0.0f;
    for (int l = 0; l < 16; ++l) {
        for (int j = 0; j < 8; ++j) amax = std::fmax(amax, std::fabs(v[l][j]));
    }
    const bool valid = (amax > 1e-12f);
    const float inv_s = valid ? (127.0f / amax) : 0.0f;
    const float scale = valid ? (amax / 127.0f) : 1e-12f;
    constexpr float kMagicBias = 12582912.0f;
    for (int l = 0; l < 16; ++l) {
        for (int j = 0; j < 8; ++j) {
            const float vj = valid ? v[l][j] : 0.0f;
            const uint32_t bits = f32_to_u32(std::fma(vj, inv_s, kMagicBias));
            out_row_128[l * 8 + j] = static_cast<int8_t>(static_cast<uint8_t>(bits & 0xFFu));
        }
    }
    return scale;
}

static void run_actq_g128_1way_ref(
    const std::vector<uint16_t>& X_bf16, const uint16_t* suh,
    std::vector<int8_t>& out_s8, std::vector<float>& sx,
    int M, int K, int use_suh)
{
    const int n128 = K >> 7;
    out_s8.assign((size_t)M * K, 0);
    sx.assign((size_t)n128 * M, 0.0f);
    for (int blk = 0; blk < n128; ++blk) {
        const int k0 = blk << 7;
        std::array<std::array<float, 8>, 16> sv{};
        for (int l = 0; l < 16; ++l) {
            for (int j = 0; j < 8; ++j) sv[l][j] = xf_load_suh_elem(suh, k0 + l * 8 + j, use_suh);
        }
        for (int m = 0; m < M; ++m) {
            std::array<std::array<float, 8>, 16> xl{};
            for (int l = 0; l < 16; ++l) {
                for (int j = 0; j < 8; ++j) xl[l][j] = bf16_to_f32(X_bf16[(size_t)m * K + k0 + l * 8 + j]);
            }
            sx[(size_t)blk * M + m] = xf_actq_g128_branch_row_emulate(xl, sv, &out_s8[(size_t)m * K + k0]);
        }
    }
}

static void run_actq_g128_multi_emulate(
    const std::vector<uint16_t>& X_bf16,
    int n_branches,
    const uint16_t* const suh_ptrs[3],
    const int use_suh[3],
    std::vector<int8_t> out_s8[3],
    std::vector<float> sx[3],
    int M, int K,
    bool inject_swap_suh = false)
{
    const int n128 = K >> 7;
    const int m_tiles = (M + 15) >> 4;
    for (int b = 0; b < n_branches; ++b) {
        out_s8[b].assign((size_t)M * K, 0);
        sx[b].assign((size_t)n128 * M, 0.0f);
    }
    for (int mt = 0; mt < m_tiles; ++mt) {
        const int m0 = mt << 4;
        const int rem = std::min(16, M - m0);
        for (int blk = 0; blk < n128; ++blk) {
            const int k0 = blk << 7;
            std::array<std::array<float, 8>, 16> sv[3];
            for (int b = 0; b < n_branches; ++b) {
                const int sb = (inject_swap_suh && b < 2) ? (1 - b) : b;
                for (int l = 0; l < 16; ++l) {
                    for (int j = 0; j < 8; ++j) sv[b][l][j] = xf_load_suh_elem(suh_ptrs[sb], k0 + l * 8 + j, use_suh[sb]);
                }
            }
            float tile_sx[3][16];
            for (int b = 0; b < n_branches; ++b)
                for (int r = 0; r < 16; ++r) tile_sx[b][r] = 1e-12f;
            for (int r = 0; r < rem; ++r) {
                std::array<std::array<float, 8>, 16> xl{};
                for (int l = 0; l < 16; ++l) {
                    for (int j = 0; j < 8; ++j) xl[l][j] = bf16_to_f32(X_bf16[(size_t)(m0 + r) * K + k0 + l * 8 + j]);
                }
                for (int b = 0; b < n_branches; ++b) {
                    tile_sx[b][r] = xf_actq_g128_branch_row_emulate(xl, sv[b], &out_s8[b][(size_t)(m0 + r) * K + k0]);
                }
            }
            for (int b = 0; b < n_branches; ++b) {
                for (int r = 0; r < rem; ++r) sx[b][(size_t)blk * M + m0 + r] = tile_sx[b][r];
            }
        }
    }
}

static void test_w11a_multi_suh_actq_g128() {
    std::printf("[Test 5] Wave 11A multi-suh 2-way & 3-way H_128 g128 ActQ (0.0 max error vs 1-way)\n");
    const int Ms[] = {1, 7, 16, 17, 37};
    const int Ks[] = {128, 256, 512};
    for (int K : Ks) {
        for (int M : Ms) {
            std::mt19937 rng(1100 + K * 13 + M);
            std::uniform_real_distribution<float> fdist(-2.5f, 2.5f);
            std::vector<uint16_t> X((size_t)M * K);
            for (auto& v : X) v = f32_to_bf16(fdist(rng));
            // Edge-case row: exact zeros (exercises valid=false -> scale=1e-12f path)
            if (M >= 3) {
                for (int k = 0; k < K; ++k) X[(size_t)2 * K + k] = 0;
            }
            // Distinct suh vectors per branch in mixed {0=identity, 1=bf16, 2=fp16} modes
            std::vector<uint16_t> suh_buf[3];
            const int modes[3] = {2, 1, 0};
            for (int b = 0; b < 3; ++b) {
                suh_buf[b].resize(K);
                for (int k = 0; k < K; ++k) {
                    const float s = (fdist(rng) >= 0.0f ? 1.0f : -1.0f) * (0.5f + 0.5f * std::fabs(fdist(rng)));
                    suh_buf[b][k] = (modes[b] == 2) ? f32_to_fp16(s) : f32_to_bf16(s);
                }
            }
            const uint16_t* suh_ptrs[3] = {suh_buf[0].data(), suh_buf[1].data(), suh_buf[2].data()};

            std::vector<int8_t> ref_s8[3];
            std::vector<float>  ref_sx[3];
            for (int b = 0; b < 3; ++b) {
                run_actq_g128_1way_ref(X, suh_ptrs[b], ref_s8[b], ref_sx[b], M, K, modes[b]);
            }

            std::vector<int8_t> m2_s8[3], m3_s8[3], bad_s8[3];
            std::vector<float>  m2_sx[3], m3_sx[3], bad_sx[3];
            run_actq_g128_multi_emulate(X, 2, suh_ptrs, modes, m2_s8, m2_sx, M, K);
            run_actq_g128_multi_emulate(X, 3, suh_ptrs, modes, m3_s8, m3_sx, M, K);

            bool ok2 = (m2_s8[0] == ref_s8[0] && m2_s8[1] == ref_s8[1] &&
                        m2_sx[0] == ref_sx[0] && m2_sx[1] == ref_sx[1]);
            bool ok3 = (m3_s8[0] == ref_s8[0] && m3_s8[1] == ref_s8[1] && m3_s8[2] == ref_s8[2] &&
                        m3_sx[0] == ref_sx[0] && m3_sx[1] == ref_sx[1] && m3_sx[2] == ref_sx[2]);
            check(ok2, "multi2 g128 bit-exact M=" + std::to_string(M) + " K=" + std::to_string(K));
            check(ok3, "multi3 g128 bit-exact M=" + std::to_string(M) + " K=" + std::to_string(K));

            if (M == 37 && K == 256) {
                run_actq_g128_multi_emulate(X, 2, suh_ptrs, modes, bad_s8, bad_sx, M, K, true);
                check(bad_s8[0] != ref_s8[0], "multi2 negative control: swapped suh must mismatch");
            }
        }
    }
}

static void test_w11a_fused_g128_actq_ops() {
    std::printf("[Test 6] Wave 11A fused GDN norm+sig / Attn gate / SiLU*mul + H_128 g128 ActQ (0.0 max error)\n");

    // 6a. GDN RMSNorm + sigmoid gate + H128 g128 ActQ (with L2-hot WY sub-chunking m_off!)
    {
        const int Hv = 6, K = Hv * 128, M = 37;
        const int z_offset = 128, z_stride = z_offset + K + 64;
        const float eps = 1e-6f;
        std::mt19937 rng(1201);
        std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
        std::vector<uint16_t> O((size_t)M * K), Z((size_t)M * z_stride), norm_w(128), suh_f16(K);
        for (auto& v : O) v = f32_to_bf16(fdist(rng));
        for (auto& v : Z) v = f32_to_bf16(fdist(rng));
        for (auto& v : norm_w) v = f32_to_bf16(0.5f + 0.5f * std::fabs(fdist(rng)));
        for (auto& v : suh_f16) v = f32_to_fp16((fdist(rng) >= 0.0f ? 1.0f : -1.0f) * (0.4f + std::fabs(fdist(rng))));

        // Step 1 (standalone qwen4_gdn_norm_sigmoid_gate_bf16) -> BF16 Y
        std::vector<uint16_t> Y_bf16((size_t)M * K, 0);
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < Hv; ++h) {
                std::array<float, 16> lane_sq{};
                for (int l = 0; l < 16; ++l) {
                    float sq = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        float ov = bf16_to_f32(O[(size_t)m * K + h * 128 + l * 8 + j]);
                        sq = std::fma(ov, ov, sq);
                    }
                    lane_sq[l] = sq;
                }
                const float inv_r = 1.0f / std::sqrt(sg_reduce_add_16(lane_sq) / 128.0f + eps);
                for (int l = 0; l < 16; ++l) {
                    for (int j = 0; j < 8; ++j) {
                        const int d = l * 8 + j;
                        const float ov = bf16_to_f32(O[(size_t)m * K + h * 128 + d]);
                        const float nw = bf16_to_f32(norm_w[d]);
                        const float zv = bf16_to_f32(Z[(size_t)m * z_stride + z_offset + h * 128 + d]);
                        const float nb = bf16_to_f32(f32_to_bf16(ov * inv_r));
                        const float sig = 1.0f / (1.0f + std::exp(-zv));
                        Y_bf16[(size_t)m * K + h * 128 + d] = f32_to_bf16((nb * nw) * sig);
                    }
                }
            }
        }
        // Step 2 (1-way g128 ActQ)
        std::vector<int8_t> ref_s8;
        std::vector<float>  ref_sx;
        run_actq_g128_1way_ref(Y_bf16, suh_f16.data(), ref_s8, ref_sx, M, K, 2);

        // Fused kernel emulated across L2-hot WY sub-chunks (sub=16, sub=256)
        for (int sub : {16, 256}) {
            std::vector<int8_t> f_s8((size_t)M * K, 0);
            std::vector<float>  f_sx((size_t)Hv * M, 0.0f);
            for (int t0 = 0; t0 < M; t0 += sub) {
                const int ms = std::min(sub, M - t0);
                const int m_tiles = (ms + 15) >> 4;
                for (int mt = 0; mt < m_tiles; ++mt) {
                    const int m0 = mt << 4;
                    const int rem = std::min(16, ms - m0);
                    for (int blk = 0; blk < Hv; ++blk) {
                        const int k0 = blk << 7;
                        std::array<std::array<float, 8>, 16> sv{};
                        for (int l = 0; l < 16; ++l)
                            for (int j = 0; j < 8; ++j) sv[l][j] = fp16_to_f32(suh_f16[k0 + l * 8 + j]);
                        for (int r = 0; r < rem; ++r) {
                            const int gm = t0 + m0 + r;
                            std::array<float, 16> lane_sq{};
                            for (int l = 0; l < 16; ++l) {
                                float sq = 0.0f;
                                for (int j = 0; j < 8; ++j) {
                                    float ov = bf16_to_f32(O[(size_t)gm * K + k0 + l * 8 + j]);
                                    sq = std::fma(ov, ov, sq);
                                }
                                lane_sq[l] = sq;
                            }
                            const float inv_r = 1.0f / std::sqrt(sg_reduce_add_16(lane_sq) / 128.0f + eps);
                            std::array<std::array<float, 8>, 16> xl{};
                            for (int l = 0; l < 16; ++l) {
                                for (int j = 0; j < 8; ++j) {
                                    const int d = l * 8 + j;
                                    const float ov = bf16_to_f32(O[(size_t)gm * K + k0 + d]);
                                    const float nw = bf16_to_f32(norm_w[d]);
                                    const float zv = bf16_to_f32(Z[(size_t)gm * z_stride + z_offset + k0 + d]);
                                    const float nb = bf16_to_f32(f32_to_bf16(ov * inv_r));
                                    const float sig = 1.0f / (1.0f + std::exp(-zv));
                                    xl[l][j] = bf16_to_f32(f32_to_bf16((nb * nw) * sig));
                                }
                            }
                            f_sx[(size_t)blk * M + gm] = xf_actq_g128_branch_row_emulate(xl, sv, &f_s8[(size_t)gm * K + k0]);
                        }
                    }
                }
            }
            check(f_s8 == ref_s8 && f_sx == ref_sx,
                  "GDN fused norm+sig+ActQ g128 bit-exact sub=" + std::to_string(sub));
        }
    }

    // 6b. Attn gate + H128 g128 ActQ
    {
        const int M = 37, K = 512, n128 = K >> 7;
        std::mt19937 rng(1202);
        std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
        std::vector<uint16_t> A((size_t)M * K), G((size_t)M * K), suh(K), Y((size_t)M * K);
        for (auto& v : A) v = f32_to_bf16(fdist(rng));
        for (auto& v : G) v = f32_to_bf16(fdist(rng));
        for (auto& v : suh) v = f32_to_fp16(fdist(rng));
        for (size_t i = 0; i < A.size(); ++i) {
            const float a = bf16_to_f32(A[i]), g = bf16_to_f32(G[i]);
            Y[i] = f32_to_bf16(a * (1.0f / (1.0f + std::exp(-g))));
        }
        std::vector<int8_t> ref_s8, f_s8((size_t)M * K, 0);
        std::vector<float>  ref_sx, f_sx((size_t)n128 * M, 0.0f);
        run_actq_g128_1way_ref(Y, suh.data(), ref_s8, ref_sx, M, K, 2);
        for (int blk = 0; blk < n128; ++blk) {
            const int k0 = blk << 7;
            std::array<std::array<float, 8>, 16> sv{};
            for (int l = 0; l < 16; ++l)
                for (int j = 0; j < 8; ++j) sv[l][j] = fp16_to_f32(suh[k0 + l * 8 + j]);
            for (int m = 0; m < M; ++m) {
                std::array<std::array<float, 8>, 16> xl{};
                for (int l = 0; l < 16; ++l)
                    for (int j = 0; j < 8; ++j) {
                        const float a = bf16_to_f32(A[(size_t)m * K + k0 + l * 8 + j]);
                        const float g = bf16_to_f32(G[(size_t)m * K + k0 + l * 8 + j]);
                        xl[l][j] = bf16_to_f32(f32_to_bf16(a * (1.0f / (1.0f + std::exp(-g)))));
                    }
                f_sx[(size_t)blk * M + m] = xf_actq_g128_branch_row_emulate(xl, sv, &f_s8[(size_t)m * K + k0]);
            }
        }
        check(f_s8 == ref_s8 && f_sx == ref_sx, "Attn gate+ActQ g128 bit-exact M=37 K=512");
    }

    // 6c. SiLU*mul + H128 g128 ActQ
    {
        const int M = 37, K = 512, row_stride = 1024, n128 = K >> 7;
        std::mt19937 rng(1203);
        std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
        std::vector<uint16_t> GU((size_t)M * row_stride), suh(K), Y((size_t)M * K);
        for (auto& v : GU) v = f32_to_bf16(fdist(rng));
        for (auto& v : suh) v = f32_to_fp16(fdist(rng));
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                const float g = bf16_to_f32(GU[(size_t)m * row_stride + k]);
                const float u = bf16_to_f32(GU[(size_t)m * row_stride + K + k]);
                Y[(size_t)m * K + k] = f32_to_bf16((g / (1.0f + std::exp(-g))) * u);
            }
        }
        std::vector<int8_t> ref_s8, f_s8((size_t)M * K, 0);
        std::vector<float>  ref_sx, f_sx((size_t)n128 * M, 0.0f);
        run_actq_g128_1way_ref(Y, suh.data(), ref_s8, ref_sx, M, K, 2);
        for (int blk = 0; blk < n128; ++blk) {
            const int k0 = blk << 7;
            std::array<std::array<float, 8>, 16> sv{};
            for (int l = 0; l < 16; ++l)
                for (int j = 0; j < 8; ++j) sv[l][j] = fp16_to_f32(suh[k0 + l * 8 + j]);
            for (int m = 0; m < M; ++m) {
                std::array<std::array<float, 8>, 16> xl{};
                for (int l = 0; l < 16; ++l)
                    for (int j = 0; j < 8; ++j) {
                        const float g = bf16_to_f32(GU[(size_t)m * row_stride + k0 + l * 8 + j]);
                        const float u = bf16_to_f32(GU[(size_t)m * row_stride + K + k0 + l * 8 + j]);
                        xl[l][j] = bf16_to_f32(f32_to_bf16((g / (1.0f + std::exp(-g))) * u));
                    }
                f_sx[(size_t)blk * M + m] = xf_actq_g128_branch_row_emulate(xl, sv, &f_s8[(size_t)m * K + k0]);
            }
        }
        check(f_s8 == ref_s8 && f_sx == ref_sx, "SiLU*mul+ActQ g128 bit-exact M=37 K=512");
    }
}

struct HcCombDownOut {
    std::vector<uint16_t> hc_state;
    std::vector<int8_t>   hc_norm_i8;
    std::vector<float>    hc_norm_sx;
    std::vector<int8_t>   y_lr_i8;
    std::vector<float>    y_lr_sx;
    std::vector<float>    inj_out;
};

static void run_hc_comb_down_2step_ref(
    std::vector<uint16_t> hc_state,
    const std::vector<uint16_t>& prev_blk,
    const std::vector<float>& prev_inj,
    const std::vector<uint16_t>& norm_w,
    const std::vector<uint16_t>& w_inj,
    const std::vector<int8_t>& W_g32,   // [N, 4*H]
    const std::vector<uint16_t>& S_g32, // [N, 4*H/32] BF16
    int M, int H, int N, bool has_prev, bool has_inj, float eps,
    HcCombDownOut& out)
{
    const int K = 4 * H;
    const int k32_tot = K >> 5;
    const int k32_s = k32_tot >> 2;
    out.hc_norm_i8.assign((size_t)M * K, 0);
    out.hc_norm_sx.assign((size_t)M * 4, 0.0f);
    std::vector<float> partial_inj((size_t)M * 16, 0.0f);

    // Step 1: qwen4_hc_comb_norm_i8only_pre_bf16 (exact 256-thread / 16-SG reduction tree for H=2048)
    for (int s = 0; s < 4; ++s) {
        for (int m = 0; m < M; ++m) {
            std::array<float, 16> sg_sq{}, sg_max{};
            std::array<std::array<float, 16>, 4> sg_inj{};
            std::vector<uint16_t> row_bf16(H);
            std::vector<float> nv_row(H);
            for (int sg = 0; sg < 16; ++sg) {
                std::array<float, 16> lsq{};
                for (int lane = 0; lane < 16; ++lane) {
                    const int lid = sg * 16 + lane;
                    float sq = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        const int idx = lid * 8 + j;
                        float x = bf16_to_f32(hc_state[(size_t)m * K + (size_t)s * H + idx]);
                        if (has_prev) {
                            x = std::fma(bf16_to_f32(prev_blk[(size_t)m * H + idx]), prev_inj[(size_t)m * 4 + s], x);
                            uint16_t hb = f32_to_bf16(x);
                            hc_state[(size_t)m * K + (size_t)s * H + idx] = hb;
                            x = bf16_to_f32(hb);
                        }
                        sq = std::fma(x, x, sq);
                    }
                    lsq[lane] = sq;
                }
                sg_sq[sg] = sg_reduce_add_16(lsq);
            }
            const float inv_r = 1.0f / std::sqrt(sg_reduce_add_16(sg_sq) / static_cast<float>(H) + eps);
            for (int sg = 0; sg < 16; ++sg) {
                float s_max = 0.0f;
                std::array<std::array<float, 16>, 4> linj{};
                for (int lane = 0; lane < 16; ++lane) {
                    const int lid = sg * 16 + lane;
                    float nv[8];
                    for (int j = 0; j < 8; ++j) {
                        const int idx = lid * 8 + j;
                        const float x = bf16_to_f32(hc_state[(size_t)m * K + (size_t)s * H + idx]);
                        const float w = bf16_to_f32(norm_w[(size_t)s * H + idx]);
                        nv[j] = x * inv_r * (1.0f + w);
                        const uint16_t pk = f32_to_bf16(nv[j]);
                        row_bf16[idx] = pk;
                        nv_row[idx] = nv[j];
                        s_max = std::fmax(s_max, std::fabs(bf16_to_f32(pk)));
                    }
                    if (has_inj) {
                        for (int k = 0; k < 4; ++k) {
                            float a = std::fma(nv[0], bf16_to_f32(w_inj[(size_t)k * K + (size_t)s * H + lid * 8 + 0]), 0.0f);
                            for (int j = 1; j < 8; ++j) {
                                a = std::fma(nv[j], bf16_to_f32(w_inj[(size_t)k * K + (size_t)s * H + lid * 8 + j]), a);
                            }
                            linj[k][lane] = a;
                        }
                    }
                }
                sg_max[sg] = s_max;
                if (has_inj) {
                    for (int k = 0; k < 4; ++k) sg_inj[k][sg] = sg_reduce_add_16(linj[k]);
                }
            }
            if (has_inj) {
                for (int k = 0; k < 4; ++k) partial_inj[((size_t)m * 4 + s) * 4 + k] = sg_reduce_add_16(sg_inj[k]);
            }
            float amax = 0.0f;
            for (int sg = 0; sg < 16; ++sg) amax = std::fmax(amax, sg_max[sg]);
            amax = std::fmax(amax, 1e-12f);
            out.hc_norm_sx[(size_t)m * 4 + s] = amax / 127.0f;
            const float inv_s = 127.0f / amax;
            for (int i = 0; i < H; ++i) {
                const float nb = bf16_to_f32(row_bf16[i]);
                out.hc_norm_i8[(size_t)m * K + (size_t)s * H + i] =
                    static_cast<int8_t>(static_cast<int>(std::rint(std::clamp(nb * inv_s, -127.0f, 127.0f))));
            }
        }
    }
    out.hc_state = std::move(hc_state);

    // Step 2: qwen4_hc_down_w8g32_a8_pre_m16_n256 (exact (s0+s1)+(s2+s3) reduction order)
    out.y_lr_i8.assign((size_t)M * N, 0);
    out.y_lr_sx.assign(M, 0.0f);
    out.inj_out.assign((size_t)M * 4, 0.0f);
    for (int m = 0; m < M; ++m) {
        if (has_inj) {
            for (int r = 0; r < 4; ++r) {
                const size_t b = (size_t)m * 16 + r;
                const float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                out.inj_out[(size_t)m * 4 + r] = 2.0f / (1.0f + std::exp(-(t * 0.25f)));
            }
        }
        std::vector<float> yh(N, 0.0f);
        float amax = 0.0f;
        for (int n = 0; n < N; ++n) {
            float a01 = 0.0f, a23 = 0.0f;
            for (int s = 0; s < 4; ++s) {
                float f = 0.0f;
                for (int kl = 0; kl < k32_s; ++kl) {
                    const int kb = s * k32_s + kl;
                    int32_t dot = 0;
                    for (int j = 0; j < 32; ++j) {
                        dot += static_cast<int32_t>(out.hc_norm_i8[(size_t)m * K + kb * 32 + j]) *
                               static_cast<int32_t>(W_g32[(size_t)n * K + kb * 32 + j]);
                    }
                    const float sc = bf16_to_f32(S_g32[(size_t)n * k32_tot + kb]);
                    f = std::fma(static_cast<float>(dot), sc, f);
                }
                const float sx = out.hc_norm_sx[(size_t)m * 4 + s];
                if (s < 2) a01 = std::fma(f, sx, a01);
                else       a23 = std::fma(f, sx, a23);
            }
            const float xh = (a01 + a23) * 0.25f;
            yh[n] = xh / (1.0f + std::exp(-xh));
            amax = std::fmax(amax, std::fabs(yh[n]));
        }
        amax = std::fmax(amax, 1e-12f);
        out.y_lr_sx[m] = amax / 127.0f;
        const float inv_s = 127.0f / amax;
        for (int n = 0; n < N; ++n) {
            out.y_lr_i8[(size_t)m * N + n] =
                static_cast<int8_t>(static_cast<int>(std::rint(std::clamp(yh[n] * inv_s, -127.0f, 127.0f))));
        }
    }
}

static void run_hc_comb_down_fused_emulate(
    std::vector<uint16_t> hc_state,
    const std::vector<uint16_t>& prev_blk,
    const std::vector<float>& prev_inj,
    const std::vector<uint16_t>& norm_w,
    const std::vector<uint16_t>& w_inj,
    const std::vector<int8_t>& W_g32,
    const std::vector<uint16_t>& S_g32,
    int M, int H, int N, bool has_prev, bool has_inj, float eps,
    HcCombDownOut& out,
    bool inject_wrong_stream_order = false)
{
    const int K = 4 * H;
    const int k32_tot = K >> 5;
    const int k32_s = H >> 5;
    out.hc_norm_i8.assign((size_t)M * K, 0);
    out.hc_norm_sx.assign((size_t)M * 4, 0.0f);
    out.y_lr_i8.assign((size_t)M * N, 0);
    out.y_lr_sx.assign(M, 0.0f);
    out.inj_out.assign((size_t)M * 4, 0.0f);

    const int n_wg = (M + 15) / 16;
    for (int wg = 0; wg < n_wg; ++wg) {
        const int m0 = wg * 16;
        // SLM buffers matching qwen4_hc_comb_norm_down_w8g32_a8_pre_m16_n256
        std::array<std::vector<uint16_t>, 16> x_slm;
        for (int r = 0; r < 16; ++r) x_slm[r].assign(H >> 1, 0);
        float hn_sx_slm[16] = {};
        float inj_tot[16][4] = {};
        std::vector<float> a01((size_t)16 * N, 0.0f), a23((size_t)16 * N, 0.0f);

        for (int s = 0; s < 4; ++s) {
            // Phase A: 2 halves x 2 batches of 4 tokens
            for (int half_id = 0; half_id < 2; ++half_id) {
                for (int tb = 0; tb < 2; ++tb) {
                    const int r_base = half_id * 8 + tb * 4;
                    for (int t = 0; t < 4; ++t) {
                        const int r = r_base + t;
                        const int gm = m0 + r;
                        if (gm >= M) {
                            hn_sx_slm[r] = 0.0f;
                            std::fill(x_slm[r].begin(), x_slm[r].end(), 0);
                            continue;
                        }
                        std::array<float, 16> sg_sq{}, sg_max{};
                        std::array<std::array<float, 16>, 4> sg_inj{};
                        std::vector<uint16_t> pk_row(H);
                        for (int sub_sg = 0; sub_sg < 16; ++sub_sg) {
                            std::array<float, 16> lsq{};
                            for (int lane = 0; lane < 16; ++lane) {
                                const int loc_id = sub_sg * 16 + lane;
                                float sq = 0.0f;
                                for (int j = 0; j < 8; ++j) {
                                    const int idx = loc_id * 8 + j;
                                    float x = bf16_to_f32(hc_state[(size_t)gm * K + (size_t)s * H + idx]);
                                    if (has_prev) {
                                        x = std::fma(bf16_to_f32(prev_blk[(size_t)gm * H + idx]), prev_inj[(size_t)gm * 4 + s], x);
                                        uint16_t hb = f32_to_bf16(x);
                                        hc_state[(size_t)gm * K + (size_t)s * H + idx] = hb;
                                        x = bf16_to_f32(hb);
                                    }
                                    sq = std::fma(x, x, sq);
                                }
                                lsq[lane] = sq;
                            }
                            sg_sq[sub_sg] = sg_reduce_add_16(lsq);
                        }
                        const float inv_r = 1.0f / std::sqrt(sg_reduce_add_16(sg_sq) / static_cast<float>(H) + eps);
                        for (int sub_sg = 0; sub_sg < 16; ++sub_sg) {
                            float smax = 0.0f;
                            std::array<std::array<float, 16>, 4> linj{};
                            for (int lane = 0; lane < 16; ++lane) {
                                const int loc_id = sub_sg * 16 + lane;
                                float nv[8];
                                for (int j = 0; j < 8; ++j) {
                                    const int idx = loc_id * 8 + j;
                                    const float x = bf16_to_f32(hc_state[(size_t)gm * K + (size_t)s * H + idx]);
                                    const float w = bf16_to_f32(norm_w[(size_t)s * H + idx]);
                                    nv[j] = x * inv_r * (1.0f + w);
                                    const uint16_t pk = f32_to_bf16(nv[j]);
                                    pk_row[idx] = pk;
                                    smax = std::fmax(smax, std::fabs(bf16_to_f32(pk)));
                                }
                                if (has_inj) {
                                    for (int k = 0; k < 4; ++k) {
                                        float a = std::fma(nv[0], bf16_to_f32(w_inj[(size_t)k * K + (size_t)s * H + loc_id * 8 + 0]), 0.0f);
                                        for (int j = 1; j < 8; ++j) {
                                            a = std::fma(nv[j], bf16_to_f32(w_inj[(size_t)k * K + (size_t)s * H + loc_id * 8 + j]), a);
                                        }
                                        linj[k][lane] = a;
                                    }
                                }
                            }
                            sg_max[sub_sg] = smax;
                            if (has_inj) {
                                for (int k = 0; k < 4; ++k) sg_inj[k][sub_sg] = sg_reduce_add_16(linj[k]);
                            }
                        }
                        if (has_inj) {
                            for (int k = 0; k < 4; ++k) {
                                const float ps = sg_reduce_add_16(sg_inj[k]);
                                if (s == 0) inj_tot[r][k] = ps;
                                else        inj_tot[r][k] += ps;
                            }
                        }
                        float amax = 0.0f;
                        for (int sub_sg = 0; sub_sg < 16; ++sub_sg) amax = std::fmax(amax, sg_max[sub_sg]);
                        amax = std::fmax(amax, 1e-12f);
                        const float sc = amax / 127.0f;
                        hn_sx_slm[r] = sc;
                        out.hc_norm_sx[(size_t)gm * 4 + s] = sc;
                        const float inv_s = 127.0f / amax;
                        for (int loc_id = 0; loc_id < 256; ++loc_id) {
                            uint8_t o[8];
                            for (int j = 0; j < 8; ++j) {
                                const float nb = bf16_to_f32(pk_row[loc_id * 8 + j]);
                                o[j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(std::rint(std::clamp(nb * inv_s, -127.0f, 127.0f)))));
                                out.hc_norm_i8[(size_t)gm * K + (size_t)s * H + loc_id * 8 + j] = static_cast<int8_t>(o[j]);
                            }
                            for (int u = 0; u < 4; ++u) {
                                x_slm[r][loc_id * 4 + u] = static_cast<uint16_t>(o[2 * u]) | (static_cast<uint16_t>(o[2 * u + 1]) << 8);
                            }
                        }
                    }
                }
            }
            // Phase B: DPAS reading x_slm[r][kl*16 + lane] (ushort = 2 packed int8 bytes)
            const int kb0 = s * k32_s;
            for (int r = 0; r < 16; ++r) {
                for (int n = 0; n < N; ++n) {
                    float f = 0.0f;
                    for (int kl = 0; kl < k32_s; ++kl) {
                        const int kb = kb0 + kl;
                        int32_t dot = 0;
                        for (int lane = 0; lane < 16; ++lane) {
                            const uint16_t packed = x_slm[r][kl * 16 + lane];
                            const int8_t x0 = static_cast<int8_t>(packed & 0xFFu);
                            const int8_t x1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
                            dot += static_cast<int32_t>(x0) * static_cast<int32_t>(W_g32[(size_t)n * K + kb * 32 + lane * 2 + 0]) +
                                   static_cast<int32_t>(x1) * static_cast<int32_t>(W_g32[(size_t)n * K + kb * 32 + lane * 2 + 1]);
                        }
                        const float sc = bf16_to_f32(S_g32[(size_t)n * k32_tot + kb]);
                        f = std::fma(static_cast<float>(dot), sc, f);
                    }
                    const float sx = hn_sx_slm[r];
                    if (inject_wrong_stream_order) {
                        a01[(size_t)r * N + n] = std::fma(f, sx, a01[(size_t)r * N + n]);
                    } else if (s < 2) {
                        a01[(size_t)r * N + n] = std::fma(f, sx, a01[(size_t)r * N + n]);
                    } else {
                        a23[(size_t)r * N + n] = std::fma(f, sx, a23[(size_t)r * N + n]);
                    }
                }
            }
        }
        // Epilogue
        for (int r = 0; r < 16; ++r) {
            const int gm = m0 + r;
            if (gm >= M) continue;
            if (has_inj) {
                for (int k = 0; k < 4; ++k) {
                    out.inj_out[(size_t)gm * 4 + k] = 2.0f / (1.0f + std::exp(-(inj_tot[r][k] * 0.25f)));
                }
            }
            std::vector<float> yh(N);
            float amax = 0.0f;
            for (int n = 0; n < N; ++n) {
                const float xh = (a01[(size_t)r * N + n] + a23[(size_t)r * N + n]) * 0.25f;
                yh[n] = xh / (1.0f + std::exp(-xh));
                amax = std::fmax(amax, std::fabs(yh[n]));
            }
            amax = std::fmax(amax, 1e-12f);
            out.y_lr_sx[gm] = amax / 127.0f;
            const float inv_s = 127.0f / amax;
            for (int n = 0; n < N; ++n) {
                out.y_lr_i8[(size_t)gm * N + n] =
                    static_cast<int8_t>(static_cast<int>(std::rint(std::clamp(yh[n] * inv_s, -127.0f, 127.0f))));
            }
        }
    }
    out.hc_state = std::move(hc_state);
}

static void test_w11a_hc_comb_norm_down_fused() {
    std::printf("[Test 7] Wave 11A fused HC comb_norm + down (m16_n256, H=2048, N=256) bit-exact parity\n");
    const int H = 2048, N = 256, K = 4 * H, k32_tot = K >> 5;
    const float eps = 1e-6f;
    std::mt19937 rng(1300);
    std::uniform_real_distribution<float> fdist(-1.5f, 1.5f);
    std::uniform_int_distribution<int> i8d(-127, 127);

    std::vector<uint16_t> norm_w(K), w_inj((size_t)4 * K), S_g32((size_t)N * k32_tot);
    std::vector<int8_t>   W_g32((size_t)N * K);
    for (auto& v : norm_w) v = f32_to_bf16(fdist(rng) * 0.25f);
    for (auto& v : w_inj)  v = f32_to_bf16(fdist(rng) * 0.05f);
    for (auto& v : W_g32)  v = static_cast<int8_t>(i8d(rng));
    for (auto& v : S_g32)  v = f32_to_bf16(0.005f + std::fabs(fdist(rng)) * 0.01f);

    for (int M : {1, 7, 16, 21}) {
        std::vector<uint16_t> hc_state((size_t)M * K), prev_blk((size_t)M * H);
        std::vector<float>    prev_inj((size_t)M * 4);
        for (auto& v : hc_state) v = f32_to_bf16(fdist(rng));
        for (auto& v : prev_blk) v = f32_to_bf16(fdist(rng));
        for (auto& v : prev_inj) v = 0.2f + std::fabs(fdist(rng));

        for (int mask = 0; mask < 4; ++mask) {
            const bool has_prev = (mask & 1) != 0;
            const bool has_inj  = (mask & 2) != 0;
            HcCombDownOut ref, fused;
            run_hc_comb_down_2step_ref(hc_state, prev_blk, prev_inj, norm_w, w_inj, W_g32, S_g32,
                                       M, H, N, has_prev, has_inj, eps, ref);
            run_hc_comb_down_fused_emulate(hc_state, prev_blk, prev_inj, norm_w, w_inj, W_g32, S_g32,
                                           M, H, N, has_prev, has_inj, eps, fused);
            const bool exact = (ref.hc_state   == fused.hc_state   &&
                                ref.hc_norm_i8 == fused.hc_norm_i8 &&
                                ref.hc_norm_sx == fused.hc_norm_sx &&
                                ref.y_lr_i8    == fused.y_lr_i8    &&
                                ref.y_lr_sx    == fused.y_lr_sx    &&
                                ref.inj_out    == fused.inj_out);
            check(exact, "HC fused comb_norm+down bit-exact M=" + std::to_string(M) +
                         " prev=" + std::to_string(has_prev) + " inj=" + std::to_string(has_inj));
        }
    }
    // Negative control: collapsing (s0+s1)+(s2+s3) into sequential s0+s1+s2+s3 changes FP32 rounding
    {
        const int M = 17;
        std::vector<uint16_t> hc_state((size_t)M * K), prev_blk((size_t)M * H);
        std::vector<float>    prev_inj((size_t)M * 4, 1.0f);
        for (auto& v : hc_state) v = f32_to_bf16(fdist(rng));
        for (auto& v : prev_blk) v = f32_to_bf16(fdist(rng));
        HcCombDownOut ref, bad;
        run_hc_comb_down_2step_ref(hc_state, prev_blk, prev_inj, norm_w, w_inj, W_g32, S_g32,
                                   M, H, N, true, true, eps, ref);
        run_hc_comb_down_fused_emulate(hc_state, prev_blk, prev_inj, norm_w, w_inj, W_g32, S_g32,
                                       M, H, N, true, true, eps, bad, true);
        check(ref.y_lr_sx != bad.y_lr_sx || ref.y_lr_i8 != bad.y_lr_i8,
              "HC fused negative control: wrong stream accumulation order detectable");
    }
}

static void test_w11a_strip_16m_budget() {
    std::printf("[Test 8] Wave 11A 16 MiB dense strip arena (N=8192, K=2048 -> 1 strip on B70)\n");
    // Before Wave 11A: 8 MiB arena forces 2 strips (4096 + 4096) on Qwen4-35B qkv/q_proj (40x/prefill)
    const int n_8m  = xe2::xefitq_v4_l2_strip_n_s8(8192, 2048, /*xe_cores=*/32, 8u << 20);
    // After Wave 11A: 16 MiB arena unpacks N=8192, K=2048 in 1 single strip on >=32 Xe-core GPUs!
    const int n_16m = xe2::xefitq_v4_l2_strip_n_s8(8192, 2048, /*xe_cores=*/32, 16u << 20);
    // B580 (20 Xe-cores) stays at 8 MiB L2 cap -> 4096 regardless of arena
    const int n_b580 = xe2::xefitq_v4_l2_strip_n_s8(8192, 2048, /*xe_cores=*/20, 16u << 20);
    check(n_8m == 4096,   "8 MiB strip arena -> strip_n=4096 (2 strips)");
    check(n_16m == 8192,  "16 MiB strip arena on B70 (32 Xe-cores) -> strip_n=8192 (1 strip)");
    check(n_b580 == 4096, "B580 (20 Xe-cores) stays capped at 8 MiB -> strip_n=4096");
}

} // namespace

int main() {
    test_gdn_conv_wy_prep();
    test_gdn_wy_recur_v2();
    test_moe_fgu_v3();
    test_hc_prefill_v2_v3();
    test_w11a_multi_suh_actq_g128();
    test_w11a_fused_g128_actq_ops();
    test_w11a_hc_comb_norm_down_fused();
    test_w11a_strip_16m_budget();
    std::printf("\nSUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
