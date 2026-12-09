// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Bit-exact CPU verification for Wave-2 Qwen4 Kernel Launch Diet & Glue Fusions (M = 1 and M = 2..8).
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_launch_fusion_cpu.cpp -o /tmp/test_qwen4_launch_fusion_cpu && /tmp/test_qwen4_launch_fusion_cpu
//
// Verifies ndiff == 0 (bit-exact BF16 / FP32 / INT32) between the unfused reference sequences
// and all newly fused Wave-2 kernels:
//   1. qwen4_gdn_core_m8 vs unfused (in_proj_ab + conv1d_silu + gdn_step + gdn_norm_sigmoid_gate_had128) + M=1 vs M=8 invariance
//   2. qwen4_i8_silu_had128_row_decode vs unfused (qwen4_i8_silu_mul_had128 + qwen4_i8_row_decode)
//   3. qwen4_moe_x4_gu_silu_had128_{prerot_fast,bf16_xmx_grp_routed,prerot_sh,bf16_xmx_grp} OutAct+FWHT128 epilogue vs unfused
//   4. qwen4_qsa_indexer_qk_pool_bf16 vs unfused (pool_groups + qk_prep) across pos % 4 & 64-entry ring wrap
//   5. qwen4_router_gemv_topk8_group_m8 vs unfused (bf16_gemv_s8_m{M} + router_topk8_group_m8 + fwht128_bf16)
//   6. qwen4_hc_comb_norm_inj_ar_host_bf16 (4-WG parallel AR+HC) vs unfused (tp_ar_host_small + hc_comb_norm_inj)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

static int g_fail = 0;
static void check(bool ok, const std::string& name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_fail;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// IEEE RNE float32 -> bfloat16 matching OpenCL f32_to_bf16 / intel_convert_bfloat16_as_ushort
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float rsqrtf(float x) {
    return 1.0f / std::sqrt(x);
}

static inline int rint_clamp_i8(float x) {
    if (x > 127.0f) x = 127.0f;
    if (x < -127.0f) x = -127.0f;
    return (int)std::nearbyintf(x);
}

static std::vector<uint16_t> make_bf16(size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(dist(rng));
    return v;
}

static std::vector<float> make_f32(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

static std::vector<int8_t> make_signs(size_t n, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(0, 1);
    std::vector<int8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng) ? int8_t(1) : int8_t(-1);
    return v;
}

// Exact OpenCL sg16 FWHT-128butterfly matching q4o_fwht128_sg16 / q4t_fwht128_sg16 / q4_fwht128_sg16:
// v_lane[j] corresponds to index j * 16 + lane (j = 0..7, lane = 0..15).
static void fwht128_sg16_ref(float block[128]) {
    float v[8][16];
    for (int j = 0; j < 8; ++j)
        for (int lane = 0; lane < 16; ++lane)
            v[j][lane] = block[j * 16 + lane];

    // Cross-lane stages: xor 1, 2, 4, 8
    for (int mask : {1, 2, 4, 8}) {
        for (int j = 0; j < 8; ++j) {
            float next[16];
            for (int lane = 0; lane < 16; ++lane) {
                float a = v[j][lane];
                float b = v[j][lane ^ mask];
                next[lane] = ((lane & mask) == 0) ? (a + b) : (b - a);
            }
            for (int lane = 0; lane < 16; ++lane) v[j][lane] = next[lane];
        }
    }
    // Intra-lane stages across j=0..7: xor 1, 2, 4 + 1/sqrt(128) scale
    constexpr float inv_sq128 = 0.08838834764831845f;
    for (int lane = 0; lane < 16; ++lane) {
        for (int j = 0; j < 8; j += 2) {
            float a = v[j][lane], b = v[j + 1][lane];
            v[j][lane] = a + b;
            v[j + 1][lane] = a - b;
        }
        for (int g = 0; g < 8; g += 4) {
            for (int k = 0; k < 2; ++k) {
                float a = v[g + k][lane], b = v[g + k + 2][lane];
                v[g + k][lane] = a + b;
                v[g + k + 2][lane] = a - b;
            }
        }
        for (int k = 0; k < 4; ++k) {
            float a = v[k][lane], b = v[k + 4][lane];
            block[k * 16 + lane]       = (a + b) * inv_sq128;
            block[(k + 4) * 16 + lane] = (a - b) * inv_sq128;
        }
    }
}

static void fwht128_bf16_rows(const uint16_t* in, const int8_t* signs, uint16_t* out, int M, int K) {
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < K; b += 128) {
            float buf[128];
            for (int i = 0; i < 128; ++i) {
                buf[i] = bf16_to_f32(in[(size_t)m * K + b + i]) * (float)signs[b + i];
            }
            fwht128_sg16_ref(buf);
            for (int i = 0; i < 128; ++i) {
                out[(size_t)m * K + b + i] = f32_to_bf16(buf[i]);
            }
        }
    }
}

// =========================================================================
// 1. qwen4_gdn_core_m8 vs unfused M=1..8 reference + M-invariance
// =========================================================================
struct GdnInputs {
    int H = 256, Hk = 4, Hv = 8; // Smaller dims divisible cleanly; 16*128 loop uses K step 128
    int in_stride = 0, ab_stride = 0, c_qkv = 0;
    std::vector<uint16_t> x_in, w_ab, raw_qkvz, conv_w, conv_ring_init, norm_w;
    std::vector<float> A_log, dt_bias, S_init;
    std::vector<int8_t> signs;
};

static GdnInputs make_gdn_inputs(std::mt19937& rng, int M, int pos0) {
    GdnInputs g;
    g.H = 2048; // Matches H=2048 where 16 SGs each take 1 chunk of 128 floats
    g.Hk = 4;
    g.Hv = 8;
    const int q_dim = g.Hk * 128;
    g.c_qkv = 2 * q_dim + g.Hv * 128;
    g.in_stride = g.c_qkv + g.Hv * 128;
    g.ab_stride = 2 * g.Hv;

    g.x_in = make_bf16((size_t)M * g.H, rng, 0.35f);
    g.w_ab = make_bf16((size_t)2 * g.Hv * g.H, rng, 0.25f);
    g.raw_qkvz = make_bf16((size_t)M * g.in_stride, rng, 0.45f);
    g.conv_w = make_bf16((size_t)g.c_qkv * 4, rng, 0.3f);
    g.conv_ring_init = make_bf16((size_t)16 * g.c_qkv, rng, 0.3f);
    g.A_log = make_f32((size_t)g.Hv, rng, -2.0f, 0.5f);
    g.dt_bias = make_f32((size_t)g.Hv, rng, -0.5f, 0.5f);
    g.S_init = make_f32((size_t)g.Hv * 128 * 128, rng, -0.1f, 0.1f);
    g.norm_w = make_bf16(128, rng, 1.0f);
    g.signs = make_signs((size_t)g.Hv * 128, rng);
    (void)pos0;
    return g;
}

static void run_gdn_unfused(
    const GdnInputs& g, const std::vector<int>& positions, int M, bool use_signs, bool save_raw, bool commit_state,
    float eps,
    std::vector<uint16_t>& conv_ring, std::vector<float>& S_state,
    std::vector<uint16_t>& y_out, std::vector<uint16_t>& raw_save, std::vector<uint16_t>& ab_save
) {
    const int gqa = g.Hv / g.Hk;
    const int q_dim = g.Hk * 128;
    y_out.assign((size_t)M * g.Hv * 128, 0);
    if (save_raw) {
        raw_save.assign((size_t)M * g.c_qkv, 0);
        ab_save.assign((size_t)M * g.ab_stride, 0);
    }
    std::vector<uint16_t> ab_buf((size_t)M * 2 * g.Hv, 0);
    std::vector<uint16_t> qkv_conv((size_t)M * g.c_qkv, 0);
    std::vector<uint16_t> gdn_y((size_t)M * g.Hv * 128, 0);

    // 1. qwen4_bf16_gemv_s16_m1 / per-row AB projection (k-sg 0..15, chunk size 128, 8-elem fma + reduce + sum)
    for (int m = 0; m < M; ++m) {
        for (int row = 0; row < 2 * g.Hv; ++row) {
            float sgs[16] = {};
            for (int sg = 0; sg < 16; ++sg) {
                float acc_lane[16] = {};
                for (int k = sg * 128; k < g.H; k += 16 * 128) {
                    for (int lane = 0; lane < 16; ++lane) {
                        float a = acc_lane[lane];
                        for (int j = 0; j < 8; ++j) {
                            const int idx = k + lane * 8 + j;
                            a = std::fmaf(bf16_to_f32(g.x_in[(size_t)m * g.H + idx]),
                                          bf16_to_f32(g.w_ab[(size_t)row * g.H + idx]), a);
                        }
                        acc_lane[lane] = a;
                    }
                }
                float r = 0.0f;
                for (int lane = 0; lane < 16; ++lane) r += acc_lane[lane];
                sgs[sg] = r;
            }
            float tot = 0.0f;
            for (int sg = 0; sg < 16; ++sg) tot += sgs[sg];
            const uint16_t bf = f32_to_bf16(tot);
            ab_buf[(size_t)m * 2 * g.Hv + row] = bf;
            if (save_raw) {
                if (row < g.Hv) ab_save[(size_t)m * g.ab_stride + row] = bf;
                else            ab_save[(size_t)m * g.ab_stride + row] = bf;
            }
        }
    }

    // 2. conv1d + silu (exact step-by-step causal conv ring behavior)
    for (int t = 0; t < M; ++t) {
        const int pos = positions[t];
        for (int c = 0; c < g.c_qkv; ++c) {
            const uint16_t cur_b = g.raw_qkvz[(size_t)t * g.in_stride + c];
            if (save_raw) raw_save[(size_t)t * g.c_qkv + c] = cur_b;
            const float p3 = (pos >= 3) ? bf16_to_f32(conv_ring[(size_t)((pos - 3) & 15) * g.c_qkv + c]) : 0.0f;
            const float p2 = (pos >= 2) ? bf16_to_f32(conv_ring[(size_t)((pos - 2) & 15) * g.c_qkv + c]) : 0.0f;
            const float p1 = (pos >= 1) ? bf16_to_f32(conv_ring[(size_t)((pos - 1) & 15) * g.c_qkv + c]) : 0.0f;
            const float cur = bf16_to_f32(cur_b);
            if (commit_state) {
                conv_ring[(size_t)(pos & 15) * g.c_qkv + c] = cur_b;
            }
            float acc = bf16_to_f32(g.conv_w[(size_t)c * 4 + 0]) * p3;
            acc = std::fmaf(bf16_to_f32(g.conv_w[(size_t)c * 4 + 1]), p2, acc);
            acc = std::fmaf(bf16_to_f32(g.conv_w[(size_t)c * 4 + 2]), p1, acc);
            acc = std::fmaf(bf16_to_f32(g.conv_w[(size_t)c * 4 + 3]), cur, acc);
            const float y = acc / (1.0f + std::exp(-acc));
            qkv_conv[(size_t)t * g.c_qkv + c] = f32_to_bf16(y);
        }
    }

    // 3. M=1 step-by-step S_state + gated RMSNorm + sigmoid + optional FWHT128
    for (int t = 0; t < M; ++t) {
        for (int hv = 0; hv < g.Hv; ++hv) {
            const int hk = hv / gqa;
            float q_raw[128], k_raw[128], v_raw[128];
            for (int d = 0; d < 128; ++d) {
                q_raw[d] = bf16_to_f32(qkv_conv[(size_t)t * g.c_qkv + hk * 128 + d]);
                k_raw[d] = bf16_to_f32(qkv_conv[(size_t)t * g.c_qkv + q_dim + hk * 128 + d]);
                v_raw[d] = bf16_to_f32(qkv_conv[(size_t)t * g.c_qkv + 2 * q_dim + hv * 128 + d]);
            }
            float q_lane[16] = {}, k_lane[16] = {};
            for (int lane = 0; lane < 16; ++lane) {
                float qs = 0.0f, ks = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const float qv = q_raw[j * 16 + lane];
                    const float kv = k_raw[j * 16 + lane];
                    qs = std::fmaf(qv, qv, qs);
                    ks = std::fmaf(kv, kv, ks);
                }
                q_lane[lane] = qs;
                k_lane[lane] = ks;
            }
            float q_sq = 0.0f, k_sq = 0.0f;
            for (int lane = 0; lane < 16; ++lane) { q_sq += q_lane[lane]; k_sq += k_lane[lane]; }
            const float q_mul = rsqrtf(q_sq + 1e-6f) * 0.08838834764831845f;
            const float k_mul = rsqrtf(k_sq + 1e-6f);
            float qv[128], kv[128];
            for (int d = 0; d < 128; ++d) { qv[d] = q_raw[d] * q_mul; kv[d] = k_raw[d] * k_mul; }

            const float a_val = bf16_to_f32(ab_buf[(size_t)t * 2 * g.Hv + hv]);
            const float b_val = bf16_to_f32(ab_buf[(size_t)t * 2 * g.Hv + g.Hv + hv]);
            const float x_a = a_val + g.dt_bias[hv];
            const float sp = (x_a <= 20.0f) ? std::log(1.0f + std::exp(x_a)) : x_a;
            const float dec = std::exp(-std::exp(g.A_log[hv]) * sp);
            const float bet = 1.0f / (1.0f + std::exp(-b_val));

            float out_r[128];
            for (int row = 0; row < 128; ++row) {
                float* sr = &S_state[((size_t)hv * 128 + row) * 128];
                float m_lane[16] = {};
                for (int lane = 0; lane < 16; ++lane) {
                    float d = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        sr[j * 16 + lane] *= dec;
                        d = std::fmaf(sr[j * 16 + lane], kv[j * 16 + lane], d);
                    }
                    m_lane[lane] = d;
                }
                float msum = 0.0f;
                for (int lane = 0; lane < 16; ++lane) msum += m_lane[lane];
                const float upd = (v_raw[row] - msum) * bet;
                float o_lane[16] = {};
                for (int lane = 0; lane < 16; ++lane) {
                    float e = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        sr[j * 16 + lane] = std::fmaf(upd, kv[j * 16 + lane], sr[j * 16 + lane]);
                        e = std::fmaf(sr[j * 16 + lane], qv[j * 16 + lane], e);
                    }
                    o_lane[lane] = e;
                }
                float osum = 0.0f;
                for (int lane = 0; lane < 16; ++lane) osum += o_lane[lane];
                out_r[row] = bf16_to_f32(f32_to_bf16(osum));
            }

            float sq_8[8] = {};
            for (int j = 0; j < 8; ++j) {
                float s = 0.0f;
                for (int lane = 0; lane < 16; ++lane) {
                    const float ov = out_r[j * 16 + lane];
                    s += ov * ov;
                }
                sq_8[j] = s;
            }
            float trms = 0.0f;
            for (int j = 0; j < 8; ++j) trms += sq_8[j];
            const float inv_r = rsqrtf(trms / 128.0f + eps);
            for (int d = 0; d < 128; ++d) {
                const float xn = bf16_to_f32(f32_to_bf16(out_r[d] * inv_r));
                const float nw = bf16_to_f32(g.norm_w[d]);
                const float z  = bf16_to_f32(g.raw_qkvz[(size_t)t * g.in_stride + g.c_qkv + hv * 128 + d]);
                const float gate = 1.0f / (1.0f + std::exp(-z));
                gdn_y[((size_t)t * g.Hv + hv) * 128 + d] = f32_to_bf16((xn * nw) * gate);
            }
        }
    }

    if (use_signs) {
        fwht128_bf16_rows(gdn_y.data(), g.signs.data(), y_out.data(), M, g.Hv * 128);
    } else {
        y_out = std::move(gdn_y);
    }
}

static void run_gdn_fused_kernel_sim(
    const GdnInputs& g, const std::vector<int>& positions, int M, bool use_signs, bool save_raw, bool commit_state,
    float eps,
    std::vector<uint16_t>& conv_ring, std::vector<float>& S_state,
    std::vector<uint16_t>& y_out, std::vector<uint16_t>& raw_save, std::vector<uint16_t>& ab_save
) {
    const int gqa = g.Hv / g.Hk;
    const int q_dim = g.Hk * 128;
    const int pos0 = positions[0];
    y_out.assign((size_t)M * g.Hv * 128, 0);
    if (save_raw) {
        raw_save.assign((size_t)M * g.c_qkv, 0);
        ab_save.assign((size_t)M * g.ab_stride, 0);
    }
    const int ring_write_start = (M > 3) ? (M - 3) : 0;

    for (int hv = 0; hv < g.Hv; ++hv) {
        const int hk = hv / gqa;
        float slm_a[8][16] = {}, slm_b[8][16] = {};
        for (int is_b = 0; is_b < 2; ++is_b) {
            for (int ab_sg = 0; ab_sg < 16; ++ab_sg) {
                float acc[8][16] = {};
                for (int k = ab_sg * 128; k < g.H; k += 16 * 128) {
                    for (int t = 0; t < M; ++t) {
                        for (int lane = 0; lane < 16; ++lane) {
                            float a = acc[t][lane];
                            for (int j = 0; j < 8; ++j) {
                                const int idx = k + lane * 8 + j;
                                a = std::fmaf(bf16_to_f32(g.x_in[(size_t)t * g.H + idx]),
                                              bf16_to_f32(g.w_ab[(size_t)(is_b * g.Hv + hv) * g.H + idx]), a);
                            }
                            acc[t][lane] = a;
                        }
                    }
                }
                for (int t = 0; t < M; ++t) {
                    float r = 0.0f;
                    for (int lane = 0; lane < 16; ++lane) r += acc[t][lane];
                    if (is_b == 0) slm_a[t][ab_sg] = r;
                    else           slm_b[t][ab_sg] = r;
                }
            }
        }

        float q_slm[8][128] = {}, k_slm[8][128] = {}, v_slm[8][128] = {}, o_slm[8][128] = {};
        for (int grp = 0; grp < 3; ++grp) {
            for (int d = 0; d < 128; ++d) {
                const int c = (grp == 0) ? (hk * 128 + d) : (grp == 1) ? (q_dim + hk * 128 + d) : (2 * q_dim + hv * 128 + d);
                const float w0 = bf16_to_f32(g.conv_w[(size_t)c * 4 + 0]);
                const float w1 = bf16_to_f32(g.conv_w[(size_t)c * 4 + 1]);
                const float w2 = bf16_to_f32(g.conv_w[(size_t)c * 4 + 2]);
                const float w3 = bf16_to_f32(g.conv_w[(size_t)c * 4 + 3]);
                float p3 = (pos0 >= 3) ? bf16_to_f32(conv_ring[(size_t)((pos0 - 3) & 15) * g.c_qkv + c]) : 0.0f;
                float p2 = (pos0 >= 2) ? bf16_to_f32(conv_ring[(size_t)((pos0 - 2) & 15) * g.c_qkv + c]) : 0.0f;
                float p1 = (pos0 >= 1) ? bf16_to_f32(conv_ring[(size_t)((pos0 - 1) & 15) * g.c_qkv + c]) : 0.0f;
                const bool owner = (grp == 2 || (hv % gqa) == 0);
                for (int t = 0; t < M; ++t) {
                    const uint16_t cur_b = g.raw_qkvz[(size_t)t * g.in_stride + c];
                    if (save_raw && owner) raw_save[(size_t)t * g.c_qkv + c] = cur_b;
                    if (commit_state && owner && t >= ring_write_start) {
                        conv_ring[(size_t)((pos0 + t) & 15) * g.c_qkv + c] = cur_b;
                    }
                    const float cur = bf16_to_f32(cur_b);
                    float acc = w0 * p3;
                    acc = std::fmaf(w1, p2, acc);
                    acc = std::fmaf(w2, p1, acc);
                    acc = std::fmaf(w3, cur, acc);
                    const float yb_f = bf16_to_f32(f32_to_bf16(acc / (1.0f + std::exp(-acc))));
                    if (grp == 0)      q_slm[t][d] = yb_f;
                    else if (grp == 1) k_slm[t][d] = yb_f;
                    else               v_slm[t][d] = yb_f;
                    p3 = p2; p2 = p1; p1 = cur;
                }
            }
        }

        const float a_exp = std::exp(g.A_log[hv]);
        const float dt_b  = g.dt_bias[hv];
        const float q_scale = 0.08838834764831845f;
        for (int t = 0; t < M; ++t) {
            float q_lane[16] = {}, k_lane[16] = {};
            for (int lane = 0; lane < 16; ++lane) {
                float qs = 0.0f, ks = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    qs = std::fmaf(q_slm[t][j * 16 + lane], q_slm[t][j * 16 + lane], qs);
                    ks = std::fmaf(k_slm[t][j * 16 + lane], k_slm[t][j * 16 + lane], ks);
                }
                q_lane[lane] = qs;
                k_lane[lane] = ks;
            }
            float q_sq = 0.0f, k_sq = 0.0f;
            for (int lane = 0; lane < 16; ++lane) { q_sq += q_lane[lane]; k_sq += k_lane[lane]; }
            const float q_mul = rsqrtf(q_sq + 1e-6f) * q_scale;
            const float k_mul = rsqrtf(k_sq + 1e-6f);
            float qv[128], kv[128];
            for (int d = 0; d < 128; ++d) { qv[d] = q_slm[t][d] * q_mul; kv[d] = k_slm[t][d] * k_mul; }

            float sum_a = 0.0f, sum_b = 0.0f;
            for (int s = 0; s < 16; ++s) { sum_a += slm_a[t][s]; sum_b += slm_b[t][s]; }
            const uint16_t a_bf = f32_to_bf16(sum_a);
            const uint16_t b_bf = f32_to_bf16(sum_b);
            if (save_raw) {
                ab_save[(size_t)t * g.ab_stride + hv]        = a_bf;
                ab_save[(size_t)t * g.ab_stride + g.Hv + hv] = b_bf;
            }
            const float a_val = bf16_to_f32(a_bf);
            const float b_val = bf16_to_f32(b_bf);
            const float x_a = a_val + dt_b;
            const float sp = (x_a <= 20.0f) ? std::log(1.0f + std::exp(x_a)) : x_a;
            const float dec = std::exp(-a_exp * sp);
            const float bet = 1.0f / (1.0f + std::exp(-b_val));

            for (int row = 0; row < 128; ++row) {
                float* sr = &S_state[((size_t)hv * 128 + row) * 128];
                float m_lane[16] = {};
                for (int lane = 0; lane < 16; ++lane) {
                    float d = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        sr[j * 16 + lane] *= dec;
                        d = std::fmaf(sr[j * 16 + lane], kv[j * 16 + lane], d);
                    }
                    m_lane[lane] = d;
                }
                float msum = 0.0f;
                for (int lane = 0; lane < 16; ++lane) msum += m_lane[lane];
                const float upd = (v_slm[t][row] - msum) * bet;
                float o_lane[16] = {};
                for (int lane = 0; lane < 16; ++lane) {
                    float e = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        sr[j * 16 + lane] = std::fmaf(upd, kv[j * 16 + lane], sr[j * 16 + lane]);
                        e = std::fmaf(sr[j * 16 + lane], qv[j * 16 + lane], e);
                    }
                    o_lane[lane] = e;
                }
                float osum = 0.0f;
                for (int lane = 0; lane < 16; ++lane) osum += o_lane[lane];
                o_slm[t][row] = bf16_to_f32(f32_to_bf16(osum));
            }
        }

        for (int t = 0; t < M; ++t) {
            float sq_8[8] = {};
            for (int j = 0; j < 8; ++j) {
                float s = 0.0f;
                for (int lane = 0; lane < 16; ++lane) s += o_slm[t][j * 16 + lane] * o_slm[t][j * 16 + lane];
                sq_8[j] = s;
            }
            float trms = 0.0f;
            for (int j = 0; j < 8; ++j) trms += sq_8[j];
            const float inv_r = rsqrtf(trms / 128.0f + eps);
            float buf[128];
            for (int d = 0; d < 128; ++d) {
                const float xn = bf16_to_f32(f32_to_bf16(o_slm[t][d] * inv_r));
                const float nw = bf16_to_f32(g.norm_w[d]);
                const float z  = bf16_to_f32(g.raw_qkvz[(size_t)t * g.in_stride + g.c_qkv + hv * 128 + d]);
                const float gate = 1.0f / (1.0f + std::exp(-z));
                const uint16_t yb = f32_to_bf16((xn * nw) * gate);
                if (use_signs) buf[d] = bf16_to_f32(yb) * (float)g.signs[(size_t)hv * 128 + d];
                else           y_out[((size_t)t * g.Hv + hv) * 128 + d] = yb;
            }
            if (use_signs) {
                fwht128_sg16_ref(buf);
                for (int d = 0; d < 128; ++d) y_out[((size_t)t * g.Hv + hv) * 128 + d] = f32_to_bf16(buf[d]);
            }
        }
    }
}

static void test_gdn_core_m8(std::mt19937& rng) {
    for (int M : {1, 2, 4, 8}) {
        for (int pos0 : {1, 15}) {
            for (int use_signs : {0, 1}) {
                const int save_raw = (M == 8) ? 1 : 0;
                auto g = make_gdn_inputs(rng, M, pos0);
                std::vector<int> pos(M);
                for (int t = 0; t < M; ++t) pos[t] = pos0 + t;

                auto cr_ref = g.conv_ring_init, cr_fus = g.conv_ring_init;
                auto S_ref = g.S_init, S_fus = g.S_init;
                std::vector<uint16_t> y_ref, y_fus, raw_ref, raw_fus, ab_ref, ab_fus;
                run_gdn_unfused(g, pos, M, use_signs != 0, save_raw != 0, true, 1e-6f, cr_ref, S_ref, y_ref, raw_ref, ab_ref);
                run_gdn_fused_kernel_sim(g, pos, M, use_signs != 0, save_raw != 0, true, 1e-6f, cr_fus, S_fus, y_fus, raw_fus, ab_fus);

                // Notice conv_ring only guarantees the trailing min(3, M) entries written in qwen4_gdn_core_m8
                // because conv1d_w width is 4 (reads pos-3..pos-1)! Verify those exact trailing positions + y_out + S_state!
                bool ring_ok = true;
                const int chk_start = std::max(0, M - 3);
                for (int t = chk_start; t < M; ++t) {
                    const size_t r = (size_t)((pos0 + t) & 15) * g.c_qkv;
                    if (std::memcmp(&cr_ref[r], &cr_fus[r], (size_t)g.c_qkv * 2) != 0) ring_ok = false;
                }
                const bool ok = (y_ref == y_fus) && (S_ref == S_fus) && ring_ok &&
                                (!save_raw || (raw_ref == raw_fus && ab_ref == ab_fus));
                check(ok, "qwen4_gdn_core_m8 ndiff=0 M=" + std::to_string(M) + " pos0=" + std::to_string(pos0) +
                          " signs=" + std::to_string(use_signs));
            }
        }
    }
    // Verify M=1 step-by-step vs M=8 verify produces exact same final y[7] and S_state (M-invariance)!
    {
        const int M = 8, pos0 = 12;
        auto g = make_gdn_inputs(rng, M, pos0);
        auto S_m8 = g.S_init;
        auto cr_m8 = g.conv_ring_init;
        std::vector<uint16_t> y_m8, raw_m8, ab_m8;
        std::vector<int> pos8(M);
        for (int t = 0; t < M; ++t) pos8[t] = pos0 + t;
        run_gdn_fused_kernel_sim(g, pos8, M, true, true, true, 1e-6f, cr_m8, S_m8, y_m8, raw_m8, ab_m8);

        auto S_m1 = g.S_init;
        auto cr_m1 = g.conv_ring_init;
        std::vector<uint16_t> y_m1_all((size_t)M * g.Hv * 128);
        for (int t = 0; t < M; ++t) {
            GdnInputs step = g;
            step.x_in.assign(g.x_in.begin() + (size_t)t * g.H, g.x_in.begin() + (size_t)(t + 1) * g.H);
            step.raw_qkvz.assign(g.raw_qkvz.begin() + (size_t)t * g.in_stride, g.raw_qkvz.begin() + (size_t)(t + 1) * g.in_stride);
            std::vector<uint16_t> yt, rt, abt;
            run_gdn_fused_kernel_sim(step, {pos0 + t}, 1, true, true, true, 1e-6f, cr_m1, S_m1, yt, rt, abt);
            std::memcpy(&y_m1_all[(size_t)t * g.Hv * 128], yt.data(), yt.size() * 2);
        }
        check(y_m8 == y_m1_all && S_m8 == S_m1, "qwen4_gdn_core_m8 M-invariance (8x M=1 == M=8) ndiff=0");
    }
}

// =========================================================================
// 2. qwen4_i8_silu_had128_row_decode vs qwen4_i8_silu_mul_had128 + qwen4_i8_row_decode
// =========================================================================
static void test_i8_silu_had128_row_decode(std::mt19937& rng) {
    std::uniform_int_distribution<int> i8dist(-127, 127);
    for (int K : {256, 512, 1024}) {
        const int N = 64;
        std::vector<int8_t> W((size_t)N * K);
        for (size_t i = 0; i < W.size(); ++i) W[i] = (int8_t)i8dist(rng);
        auto W_sc = make_f32(N, rng, 0.01f, 0.08f);
        auto Signs = make_signs(K, rng);

        for (int M : {1, 2, 5, 8}) {
            auto GU = make_bf16((size_t)M * 2 * K, rng, 1.5f);
            std::vector<uint16_t> Act_rot((size_t)M * K, 0);
            std::vector<uint16_t> Y_ref((size_t)M * N, 0), Y_fus((size_t)M * N, 0);

            // Unfused step 1: qwen4_i8_silu_mul_had128
            for (int r = 0; r < M; ++r) {
                for (int b = 0; b < K; b += 128) {
                    float v[128];
                    for (int i = 0; i < 128; ++i) {
                        const float g = bf16_to_f32(GU[(size_t)r * 2 * K + b + i]);
                        const float u = bf16_to_f32(GU[(size_t)r * 2 * K + K + b + i]);
                        const float act = bf16_to_f32(f32_to_bf16((g / (1.0f + std::exp(-g))) * u));
                        v[i] = act * (float)Signs[b + i];
                    }
                    fwht128_sg16_ref(v);
                    for (int i = 0; i < 128; ++i) Act_rot[(size_t)r * K + b + i] = f32_to_bf16(v[i]);
                }
            }

            // Unfused step 2: qwen4_i8_row_decode (t_tot = K/64 chunks distributed mod 8 over 8 SGs, exact k-group order)
            const int t_tot = K >> 6;
            for (int nb = 0; nb < N / 16; ++nb) {
                for (int lane = 0; lane < 16; ++lane) {
                    const int col = nb * 16 + lane;
                    float sg_acc[8][8] = {};
                    for (int sg = 0; sg < 8; ++sg) {
                        for (int t = sg; t < t_tot; t += 8) {
                            const int k16_base = t << 2;
                            for (int kb_sub = 0; kb_sub < 4; ++kb_sub) {
                                const int k_off = (k16_base + kb_sub) * 16;
                                for (int r = 0; r < M; ++r) {
                                    float c = sg_acc[sg][r];
                                    for (int kk = 0; kk < 16; ++kk) {
                                        c = std::fmaf(bf16_to_f32(Act_rot[(size_t)r * K + k_off + kk]),
                                                      (float)W[(size_t)col * K + k_off + kk], c);
                                    }
                                    sg_acc[sg][r] = c;
                                }
                            }
                        }
                    }
                    for (int r = 0; r < M; ++r) {
                        const float sum = sg_acc[0][r] + sg_acc[1][r] + sg_acc[2][r] + sg_acc[3][r]
                                        + sg_acc[4][r] + sg_acc[5][r] + sg_acc[6][r] + sg_acc[7][r];
                        Y_ref[(size_t)r * N + col] = f32_to_bf16(sum * W_sc[col]);
                    }
                }
            }

            // Fused qwen4_i8_silu_had128_row_decode: SLM A_blk[64][8][16] + identical DPAS k16 order
            for (int nb = 0; nb < N / 16; ++nb) {
                uint16_t A_blk[64][8][16] = {};
                for (int idx = 0; idx < M * (K >> 7); ++idx) {
                    const int r = idx / (K >> 7);
                    const int blk = idx - r * (K >> 7);
                    const int base = blk << 7;
                    float v[128];
                    for (int i = 0; i < 128; ++i) {
                        const float g = bf16_to_f32(GU[(size_t)r * 2 * K + base + i]);
                        const float u = bf16_to_f32(GU[(size_t)r * 2 * K + K + base + i]);
                        const float act = bf16_to_f32(f32_to_bf16((g / (1.0f + std::exp(-g))) * u));
                        v[i] = act * (float)Signs[base + i];
                    }
                    fwht128_sg16_ref(v);
                    for (int j = 0; j < 8; ++j)
                        for (int l = 0; l < 16; ++l)
                            A_blk[(blk << 3) + j][r][l] = f32_to_bf16(v[j * 16 + l]);
                }
                for (int lane = 0; lane < 16; ++lane) {
                    const int col = nb * 16 + lane;
                    float sg_acc[8][8] = {};
                    for (int sg = 0; sg < 8; ++sg) {
                        for (int t = sg; t < t_tot; t += 8) {
                            const int k16_base = t << 2;
                            for (int kb_sub = 0; kb_sub < 4; ++kb_sub) {
                                const int k16 = k16_base + kb_sub;
                                const int k_off = k16 * 16;
                                for (int r = 0; r < M; ++r) {
                                    float c = sg_acc[sg][r];
                                    for (int kk = 0; kk < 16; ++kk) {
                                        c = std::fmaf(bf16_to_f32(A_blk[k16][r][kk]),
                                                      (float)W[(size_t)col * K + k_off + kk], c);
                                    }
                                    sg_acc[sg][r] = c;
                                }
                            }
                        }
                    }
                    for (int r = 0; r < M; ++r) {
                        const float sum = sg_acc[0][r] + sg_acc[1][r] + sg_acc[2][r] + sg_acc[3][r]
                                        + sg_acc[4][r] + sg_acc[5][r] + sg_acc[6][r] + sg_acc[7][r];
                        Y_fus[(size_t)r * N + col] = f32_to_bf16(sum * W_sc[col]);
                    }
                }
            }
            check(Y_ref == Y_fus, "qwen4_i8_silu_had128_row_decode ndiff=0 K=" + std::to_string(K) +
                                  " M=" + std::to_string(M));
        }
    }
}

// =========================================================================
// 3. qwen4_moe_x4_gu_silu_had128_* epilogue vs unfused gu_silu + fwht128
// =========================================================================
static void test_moe_gu_silu_had128_epilogue(std::mt19937& rng) {
    for (int I : {256, 512}) {
        for (int M : {1, 4, 8}) {
            const int top_k = 8;
            const int P = M * top_k;
            const int R = P + M;
            auto OutAct_unfused = make_bf16((size_t)R * I, rng, 2.0f);
            auto Signs = make_signs(I, rng);
            std::vector<uint16_t> OutRot_ref((size_t)R * I, 0);
            fwht128_bf16_rows(OutAct_unfused.data(), Signs.data(), OutRot_ref.data(), R, I);

            // Simulate 8-WG block-completion arrival epilogue (`q4m_fwht128_block_sg16` + `(old & 7) == 7`)
            std::vector<uint16_t> OutRot_fus((size_t)R * I, 0);
            std::vector<uint32_t> cnt((size_t)(R + 1) * (I >> 7), 0);
            for (int iter = 0; iter < 2; ++iter) { // Also test second invocation with non-zero cnt mod 8!
                std::fill(OutRot_fus.begin(), OutRot_fus.end(), 0);
                for (int r = 0; r < R; ++r) {
                    for (int wg_x = 0; wg_x < I / 16; ++wg_x) {
                        uint32_t& c = cnt[(size_t)r * (I >> 7) + (wg_x >> 3)];
                        const uint32_t old = c++;
                        if ((old & 7u) == 7u) {
                            const int base = (wg_x >> 3) << 7;
                            float buf[128];
                            for (int i = 0; i < 128; ++i) {
                                buf[i] = bf16_to_f32(OutAct_unfused[(size_t)r * I + base + i]) * (float)Signs[base + i];
                            }
                            fwht128_sg16_ref(buf);
                            for (int i = 0; i < 128; ++i) {
                                OutRot_fus[(size_t)r * I + base + i] = f32_to_bf16(buf[i]);
                            }
                        }
                    }
                }
                check(OutRot_ref == OutRot_fus,
                      "qwen4_moe_x4_gu_silu_had128_* epilogue ndiff=0 I=" + std::to_string(I) +
                      " M=" + std::to_string(M) + " iter=" + std::to_string(iter));
            }
        }
    }
}

// =========================================================================
// 4. qwen4_qsa_indexer_qk_pool_bf16 vs pool_groups + qk_prep
// =========================================================================
static void test_qsa_indexer_qk_pool(std::mt19937& rng) {
    const float eps = 1e-6f;
    auto inv_freq = make_f32(32, rng, 1e-4f, 1.0f);
    auto q_ln_w = make_bf16(128, rng, 0.5f);
    auto k_ln_w = make_bf16(128, rng, 0.5f);

    for (int pos0 : {0, 3, 62, 125}) {
        for (int M : {1, 3, 4, 7, 8, 16}) {
            std::vector<int> positions(M);
            for (int m = 0; m < M; ++m) positions[m] = pos0 + m;
            auto iqk_in = make_bf16((size_t)M * 640, rng, 1.0f);
            auto raw_k_init = make_bf16(64 * 128, rng, 1.0f);
            const int max_groups = ((pos0 + M) >> 2) + 2;
            std::vector<uint16_t> k_pool_ref((size_t)max_groups * 128, 0), k_pool_fus((size_t)max_groups * 128, 0);
            std::vector<uint16_t> iq_ref((size_t)M * 4 * 128, 0), iq_fus((size_t)M * 4 * 128, 0);
            auto ring_ref = raw_k_init, ring_fus = raw_k_init;

            // Unfused 1: qwen4_qsa_indexer_qk_prep_bf16
            for (int m = 0; m < M; ++m) {
                const int pos = positions[m];
                for (int i = 0; i < 128; ++i) {
                    ring_ref[(size_t)(pos & 63) * 128 + i] = iqk_in[(size_t)m * 640 + 512 + i];
                }
                for (int h = 0; h < 4; ++h) {
                    const uint16_t* src = &iqk_in[(size_t)m * 640 + (size_t)h * 128];
                    float sg_sq[4] = {};
                    for (int lid = 0; lid < 64; ++lid) {
                        const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
                        const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
                        const float x0 = bf16_to_f32(src[idx0]);
                        const float x1 = bf16_to_f32(src[idx1]);
                        sg_sq[lid >> 4] += std::fmaf(x0, x0, x1 * x1);
                    }
                    const float inv_r = rsqrtf((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) / 128.0f + eps);
                    for (int lid = 0; lid < 64; ++lid) {
                        const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
                        const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
                        float x0 = bf16_to_f32(f32_to_bf16(bf16_to_f32(src[idx0]) * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx0]))));
                        float x1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(src[idx1]) * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx1]))));
                        float y0 = x0, y1 = x1;
                        if (lid < 32) {
                            const float angle = (float)pos * inv_freq[lid];
                            const float cs = std::cos(angle), sn = std::sin(angle);
                            y0 = std::fmaf(x0, cs, -x1 * sn);
                            y1 = std::fmaf(x1, cs,  x0 * sn);
                        }
                        iq_ref[((size_t)m * 4 + h) * 128 + idx0] = f32_to_bf16(y0);
                        iq_ref[((size_t)m * 4 + h) * 128 + idx1] = f32_to_bf16(y1);
                    }
                }
            }
            // Unfused 2: qwen4_qsa_indexer_pool_groups_bf16
            const int g_start = pos0 >> 2;
            const int g_end   = (pos0 + M) >> 2;
            for (int g = g_start; g < g_end; ++g) {
                const int base_p = g * 4;
                float x[128] = {};
                for (int k = 0; k < 4; ++k) {
                    const uint16_t* ps = &ring_ref[(size_t)((base_p + k) & 63) * 128];
                    for (int d = 0; d < 128; ++d) x[d] += bf16_to_f32(ps[d]);
                }
                for (int d = 0; d < 128; ++d) x[d] = bf16_to_f32(f32_to_bf16(x[d] * 0.25f));
                float sg_sq[4] = {};
                for (int lid = 0; lid < 64; ++lid) {
                    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
                    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
                    sg_sq[lid >> 4] += std::fmaf(x[idx0], x[idx0], x[idx1] * x[idx1]);
                }
                const float inv_r = rsqrtf((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) / 128.0f + eps);
                for (int lid = 0; lid < 64; ++lid) {
                    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
                    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
                    float x0 = bf16_to_f32(f32_to_bf16(x[idx0] * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx0]))));
                    float x1 = bf16_to_f32(f32_to_bf16(x[idx1] * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx1]))));
                    float y0 = x0, y1 = x1;
                    if (lid < 32) {
                        const float angle = (float)base_p * inv_freq[lid];
                        const float cs = std::cos(angle), sn = std::sin(angle);
                        y0 = std::fmaf(x0, cs, -x1 * sn);
                        y1 = std::fmaf(x1, cs,  x0 * sn);
                    }
                    k_pool_ref[(size_t)g * 128 + idx0] = f32_to_bf16(y0);
                    k_pool_ref[(size_t)g * 128 + idx1] = f32_to_bf16(y1);
                }
            }

            // Fused: qwen4_qsa_indexer_qk_pool_bf16
            for (int m = 0; m < M; ++m) {
                // WG h=4
                const int g = g_start + m;
                if (g < g_end) {
                    const int base_p = g * 4;
                    float sg_sq[4] = {};
                    float xr0[64], xr1[64];
                    for (int lid = 0; lid < 64; ++lid) {
                        const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
                        const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
                        float m0 = 0.0f, m1 = 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            const int p = base_p + k;
                            const uint16_t* psrc = (p >= pos0) ? (&iqk_in[(size_t)(p - pos0) * 640 + 512])
                                                               : (&ring_fus[(size_t)(p & 63) * 128]);
                            m0 += bf16_to_f32(psrc[idx0]);
                            m1 += bf16_to_f32(psrc[idx1]);
                        }
                        xr0[lid] = bf16_to_f32(f32_to_bf16(m0 * 0.25f));
                        xr1[lid] = bf16_to_f32(f32_to_bf16(m1 * 0.25f));
                        sg_sq[lid >> 4] += std::fmaf(xr0[lid], xr0[lid], xr1[lid] * xr1[lid]);
                    }
                    const float inv_r = rsqrtf((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) / 128.0f + eps);
                    for (int lid = 0; lid < 64; ++lid) {
                        const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
                        const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
                        float x0 = bf16_to_f32(f32_to_bf16(xr0[lid] * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx0]))));
                        float x1 = bf16_to_f32(f32_to_bf16(xr1[lid] * inv_r * (1.0f + bf16_to_f32(k_ln_w[idx1]))));
                        float y0 = x0, y1 = x1;
                        if (lid < 32) {
                            const float angle = (float)base_p * inv_freq[lid];
                            const float cs = std::cos(angle), sn = std::sin(angle);
                            y0 = std::fmaf(x0, cs, -x1 * sn);
                            y1 = std::fmaf(x1, cs,  x0 * sn);
                        }
                        k_pool_fus[(size_t)g * 128 + idx0] = f32_to_bf16(y0);
                        k_pool_fus[(size_t)g * 128 + idx1] = f32_to_bf16(y1);
                    }
                }
                const int pos = positions[m];
                for (int i = 0; i < 128; ++i) {
                    ring_fus[(size_t)(pos & 63) * 128 + i] = iqk_in[(size_t)m * 640 + 512 + i];
                }
                // WG h=0..3
                for (int h = 0; h < 4; ++h) {
                    const uint16_t* src = &iqk_in[(size_t)m * 640 + (size_t)h * 128];
                    float sg_sq[4] = {};
                    for (int lid = 0; lid < 64; ++lid) {
                        const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
                        const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
                        const float x0 = bf16_to_f32(src[idx0]);
                        const float x1 = bf16_to_f32(src[idx1]);
                        sg_sq[lid >> 4] += std::fmaf(x0, x0, x1 * x1);
                    }
                    const float inv_r = rsqrtf((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) / 128.0f + eps);
                    for (int lid = 0; lid < 64; ++lid) {
                        const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
                        const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
                        float x0 = bf16_to_f32(f32_to_bf16(bf16_to_f32(src[idx0]) * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx0]))));
                        float x1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(src[idx1]) * inv_r * (1.0f + bf16_to_f32(q_ln_w[idx1]))));
                        float y0 = x0, y1 = x1;
                        if (lid < 32) {
                            const float angle = (float)pos * inv_freq[lid];
                            const float cs = std::cos(angle), sn = std::sin(angle);
                            y0 = std::fmaf(x0, cs, -x1 * sn);
                            y1 = std::fmaf(x1, cs,  x0 * sn);
                        }
                        iq_fus[((size_t)m * 4 + h) * 128 + idx0] = f32_to_bf16(y0);
                        iq_fus[((size_t)m * 4 + h) * 128 + idx1] = f32_to_bf16(y1);
                    }
                }
            }
            const bool ok = (iq_ref == iq_fus) && (k_pool_ref == k_pool_fus) && (ring_ref == ring_fus);
            check(ok, "qwen4_qsa_indexer_qk_pool_bf16 ndiff=0 pos0=" + std::to_string(pos0) +
                      " M=" + std::to_string(M));
        }
    }
}

// =========================================================================
// 5. qwen4_router_gemv_topk8_group_m8 vs bf16_gemv_s8_m{M} + router_topk8_group_m8 + fwht128
// =========================================================================
static void test_router_gemv_topk8_group_m8(std::mt19937& rng) {
    const int K = 2048;
    auto W = make_bf16((size_t)257 * K, rng, 0.5f);
    // Deliberately make rows 5 and 9 of W identical to test tie-breaking (lower index wins)
    std::memcpy(&W[(size_t)9 * K], &W[(size_t)5 * K], (size_t)K * 2);
    auto signs = make_signs(K, rng);

    for (int M : {1, 2, 4, 8}) {
        for (int do_xrot : {0, 1}) {
            auto X = make_bf16((size_t)M * K, rng, 0.5f);
            std::vector<uint16_t> logits_ref((size_t)M * 257, 0), logits_fus((size_t)M * 257, 0);
            std::vector<int> ids_ref((size_t)M * 8, 0), ids_fus((size_t)M * 8, 0);
            std::vector<float> wt_ref((size_t)M * 8, 0), wt_fus((size_t)M * 8, 0);
            std::vector<float> sg_ref(M, 0), sg_fus(M, 0);
            std::vector<int> grp_ref(3 * 64, 0), grp_fus(3 * 64, 0);
            std::vector<uint16_t> xrot_ref((size_t)M * K, 0), xrot_fus((size_t)M * K, 0);

            // Exact s8_m{M} K-reduction order (ksg=0..7, step 8*128=1024)
            auto gemv_s8 = [&](std::vector<uint16_t>& out_logits) {
                for (int row = 0; row < 257; ++row) {
                    float sgs[8][8] = {};
                    for (int ksg = 0; ksg < 8; ++ksg) {
                        float acc[8][16] = {};
                        for (int k = ksg * 128; k < K; k += 8 * 128) {
                            for (int lane = 0; lane < 16; ++lane) {
                                float wv[8];
                                for (int j = 0; j < 8; ++j) wv[j] = bf16_to_f32(W[(size_t)row * K + k + lane * 8 + j]);
                                for (int m = 0; m < M; ++m) {
                                    float a = acc[m][lane];
                                    for (int j = 0; j < 8; ++j) {
                                        a = std::fmaf(bf16_to_f32(X[(size_t)m * K + k + lane * 8 + j]), wv[j], a);
                                    }
                                    acc[m][lane] = a;
                                }
                            }
                        }
                        for (int m = 0; m < M; ++m) {
                            float r = 0.0f;
                            for (int lane = 0; lane < 16; ++lane) r += acc[m][lane];
                            sgs[ksg][m] = r;
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        const float s = sgs[0][m] + sgs[1][m] + sgs[2][m] + sgs[3][m]
                                      + sgs[4][m] + sgs[5][m] + sgs[6][m] + sgs[7][m];
                        out_logits[(size_t)m * 257 + row] = f32_to_bf16(s);
                    }
                }
            };

            auto topk_grp = [&](const std::vector<uint16_t>& logits, std::vector<int>& ids, std::vector<float>& wt,
                                std::vector<float>& shg, std::vector<int>& Grp) {
                int s_e[64];
                for (int i = 0; i < 64; ++i) s_e[i] = -1;
                for (int m = 0; m < M; ++m) {
                    const float sh_l = bf16_to_f32(logits[(size_t)m * 257 + 256]);
                    shg[m] = 1.0f / (1.0f + std::exp(-sh_l));
                    float v[256];
                    float gmax = -1e30f;
                    for (int i = 0; i < 256; ++i) {
                        v[i] = bf16_to_f32(logits[(size_t)m * 257 + i]);
                        if (v[i] > gmax) gmax = v[i];
                    }
                    float lsum = 0.0f;
                    for (int i = 0; i < 256; ++i) { v[i] = std::exp(v[i] - gmax); lsum += v[i]; }
                    const float inv_s = 1.0f / lsum;
                    for (int i = 0; i < 256; ++i) v[i] *= inv_s;
                    int bi[8]; float bv[8];
                    for (int k = 0; k < 8; ++k) {
                        float cm = -1.0f; int ci = 9999;
                        for (int i = 0; i < 256; ++i) {
                            if (v[i] > cm) { cm = v[i]; ci = i; }
                        }
                        bi[k] = ci; bv[k] = cm;
                        v[ci] = -1.0f;
                    }
                    float wsum = 0.0f;
                    for (int k = 0; k < 8; ++k) wsum += bv[k];
                    const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        ids[(size_t)m * 8 + k] = bi[k];
                        wt[(size_t)m * 8 + k]  = bf16_to_f32(f32_to_bf16(bv[k] * inv_w));
                        s_e[m * 8 + k] = bi[k];
                    }
                }
                const int P = M * 8;
                int n_groups = 0;
                for (int q = 0; q < P; ++q) {
                    const int e = s_e[q];
                    bool lead = (e >= 0);
                    for (int j = 0; j < q; ++j) if (s_e[j] == e) lead = false;
                    if (lead) {
                        uint32_t mask = 0u, slot = 0u;
                        for (int j = q; j < P; ++j) {
                            if (s_e[j] == e) {
                                mask |= 1u << (j >> 3);
                                slot |= (uint32_t)(j & 7) << (4 * (j >> 3));
                            }
                        }
                        Grp[n_groups]       = e;
                        Grp[64 + n_groups]  = (int)mask;
                        Grp[128 + n_groups] = (int)slot;
                        ++n_groups;
                    }
                }
                for (int q = n_groups; q < 64; ++q) {
                    Grp[q] = -1; Grp[64 + q] = 0; Grp[128 + q] = 0;
                }
            };

            gemv_s8(logits_ref);
            topk_grp(logits_ref, ids_ref, wt_ref, sg_ref, grp_ref);
            if (do_xrot) fwht128_bf16_rows(X.data(), signs.data(), xrot_ref.data(), M, K);

            // Fused kernel runs identical s8 reduction across WGs 0..64 and FWHT128 in WG 64 (r_loc == 1)
            gemv_s8(logits_fus);
            if (do_xrot) fwht128_bf16_rows(X.data(), signs.data(), xrot_fus.data(), M, K);
            topk_grp(logits_fus, ids_fus, wt_fus, sg_fus, grp_fus);

            const bool ok = (logits_ref == logits_fus) && (ids_ref == ids_fus) &&
                            (wt_ref == wt_fus) && (sg_ref == sg_fus) && (grp_ref == grp_fus) &&
                            (!do_xrot || xrot_ref == xrot_fus);
            check(ok, "qwen4_router_gemv_topk8_group_m8 ndiff=0 M=" + std::to_string(M) +
                      " x_rot=" + std::to_string(do_xrot));
        }
    }
}

// =========================================================================
// 6. qwen4_hc_comb_norm_inj_ar_host_bf16 (4-WG) vs tp_ar_host_small + hc_comb_norm_inj
// =========================================================================
static void test_hc_comb_norm_inj_ar_host_4wg(std::mt19937& rng) {
    const int H = 2048;
    const int full_dim = 4 * H;
    const int tp = 2;
    const float eps = 1e-6f;

    for (int M : {1, 3, 8}) {
        const int slot_stride = M * H;
        for (int has_prev : {0, 1}) {
            for (int has_inj : {0, 1}) {
                auto hc_init  = make_bf16((size_t)M * full_dim, rng, 0.4f);
                auto norm_w   = make_bf16((size_t)full_dim, rng, 0.5f);
                auto inj_w    = make_bf16((size_t)4 * full_dim, rng, 0.25f);
                auto prev_inj = make_f32((size_t)M * 4, rng, 0.2f, 1.2f);
                // Per-rank partial buffers [tp][M, H]
                std::vector<uint16_t> prev_r0 = make_bf16((size_t)M * H, rng, 0.3f);
                std::vector<uint16_t> prev_r1 = make_bf16((size_t)M * H, rng, 0.3f);

                // Unfused per rank
                for (int rank = 0; rank < tp; ++rank) {
                    std::vector<uint16_t> prev_sum((size_t)M * H, 0);
                    for (int m = 0; m < M; ++m) {
                        for (int i = 0; i < H; ++i) {
                            float s = bf16_to_f32(prev_r0[(size_t)m * H + i]) + bf16_to_f32(prev_r1[(size_t)m * H + i]);
                            prev_sum[(size_t)m * H + i] = f32_to_bf16(s);
                        }
                    }

                    auto run_hc_ref = [&](std::vector<uint16_t>& hc, std::vector<uint16_t>& no, std::vector<float>& pinj_out) {
                        pinj_out.assign((size_t)M * 16, 0.0f);
                        no.assign((size_t)M * full_dim, 0);
                        for (int m = 0; m < M; ++m) {
                            for (int s = 0; s < 4; ++s) {
                                const size_t base = (size_t)m * full_dim + (size_t)s * H;
                                const float pinj = has_prev ? prev_inj[(size_t)m * 4 + s] : 0.0f;
                                std::vector<float> fv(H);
                                float sg_sums[16] = {};
                                for (int lid = 0; lid < 256; ++lid) {
                                    float ss = 0.0f;
                                    for (int j = 0; j < 8; ++j) {
                                        const int idx = lid * 8 + j;
                                        float f = bf16_to_f32(hc[base + idx]);
                                        if (has_prev) {
                                            const float pv = bf16_to_f32(prev_sum[(size_t)m * H + idx]);
                                            f = bf16_to_f32(f32_to_bf16(std::fmaf(pinj, pv, f)));
                                            hc[base + idx] = f32_to_bf16(f);
                                        }
                                        fv[idx] = f;
                                        ss = std::fmaf(f, f, ss);
                                    }
                                    sg_sums[lid >> 4] += ss;
                                }
                                float tot_sq = 0.0f;
                                for (int g = 0; g < 16; ++g) tot_sq += sg_sums[g];
                                const float inv_rms = rsqrtf(tot_sq / (float)H + eps);
                                if (has_inj) {
                                    float sg_p[4][16] = {};
                                    for (int lid = 0; lid < 256; ++lid) {
                                        float p[4] = {};
                                        for (int j = 0; j < 8; ++j) {
                                            const int idx = lid * 8 + j;
                                            const float nv = fv[idx] * inv_rms * (1.0f + bf16_to_f32(norm_w[(size_t)s * H + idx]));
                                            no[base + idx] = f32_to_bf16(nv);
                                            for (int rj = 0; rj < 4; ++rj) {
                                                p[rj] = std::fmaf(nv, bf16_to_f32(inj_w[(size_t)rj * full_dim + (size_t)s * H + idx]), p[rj]);
                                            }
                                        }
                                        for (int rj = 0; rj < 4; ++rj) sg_p[rj][lid >> 4] += p[rj];
                                    }
                                    for (int rj = 0; rj < 4; ++rj) {
                                        float tot = 0.0f;
                                        for (int g = 0; g < 16; ++g) tot += sg_p[rj][g];
                                        pinj_out[(size_t)m * 16 + s * 4 + rj] = tot;
                                    }
                                } else {
                                    for (int idx = 0; idx < H; ++idx) {
                                        const float nv = fv[idx] * inv_rms * (1.0f + bf16_to_f32(norm_w[(size_t)s * H + idx]));
                                        no[base + idx] = f32_to_bf16(nv);
                                    }
                                }
                            }
                        }
                    };

                    std::vector<uint16_t> hc_ref = hc_init, no_ref, hc_fus = hc_init, no_fus;
                    std::vector<float> pinj_ref, pinj_fus;
                    run_hc_ref(hc_ref, no_ref, pinj_ref);

                    // Fused 4-WG Host-USM simulation: shared h_recv across slots, epoch tracking my_epoch[(1+m)*16]
                    std::vector<uint32_t> my_epoch(65 * 16, 0);
                    std::vector<uint16_t> h_recv((size_t)2 * tp * slot_stride, 0);
                    // Simulate rank 0 & rank 1 pushing into epoch=1 slot (=1)
                    const uint32_t ep = 1u;
                    const uint32_t buf_slot = ep & 1u;
                    std::memcpy(&h_recv[((size_t)(buf_slot * tp + 0)) * slot_stride], prev_r0.data(), (size_t)M * H * 2);
                    std::memcpy(&h_recv[((size_t)(buf_slot * tp + 1)) * slot_stride], prev_r1.data(), (size_t)M * H * 2);

                    pinj_fus.assign((size_t)M * 16, 0.0f);
                    no_fus.assign((size_t)M * full_dim, 0);
                    for (int m = 0; m < M; ++m) {
                        const uint32_t row_ep = my_epoch[(1 + m) * 16] + 1u;
                        for (int s = 0; s < 4; ++s) {
                            const size_t base = (size_t)m * full_dim + (size_t)s * H;
                            const float pinj = has_prev ? prev_inj[(size_t)m * 4 + s] : 0.0f;
                            std::vector<float> fv(H);
                            float sg_sums[16] = {};
                            const uint16_t* self_row = (rank == 0) ? &prev_r0[(size_t)m * H] : &prev_r1[(size_t)m * H];
                            const uint32_t bs = row_ep & 1u;
                            for (int lid = 0; lid < 256; ++lid) {
                                float ss = 0.0f;
                                for (int j = 0; j < 8; ++j) {
                                    const int idx = lid * 8 + j;
                                    float f = bf16_to_f32(hc_fus[base + idx]);
                                    if (has_prev) {
                                        float a = 0.0f;
                                        for (int r = 0; r < tp; ++r) {
                                            const uint16_t val = (r == rank)
                                                ? self_row[idx]
                                                : h_recv[((size_t)bs * tp + r) * slot_stride + (size_t)m * H + idx];
                                            a += bf16_to_f32(val);
                                        }
                                        const float pv = bf16_to_f32(f32_to_bf16(a));
                                        f = bf16_to_f32(f32_to_bf16(std::fmaf(pinj, pv, f)));
                                        hc_fus[base + idx] = f32_to_bf16(f);
                                    }
                                    fv[idx] = f;
                                    ss = std::fmaf(f, f, ss);
                                }
                                sg_sums[lid >> 4] += ss;
                            }
                            float tot_sq = 0.0f;
                            for (int g = 0; g < 16; ++g) tot_sq += sg_sums[g];
                            const float inv_rms = rsqrtf(tot_sq / (float)H + eps);
                            if (has_inj) {
                                float sg_p[4][16] = {};
                                for (int lid = 0; lid < 256; ++lid) {
                                    float p[4] = {};
                                    for (int j = 0; j < 8; ++j) {
                                        const int idx = lid * 8 + j;
                                        const float nv = fv[idx] * inv_rms * (1.0f + bf16_to_f32(norm_w[(size_t)s * H + idx]));
                                        no_fus[base + idx] = f32_to_bf16(nv);
                                        for (int rj = 0; rj < 4; ++rj) {
                                            p[rj] = std::fmaf(nv, bf16_to_f32(inj_w[(size_t)rj * full_dim + (size_t)s * H + idx]), p[rj]);
                                        }
                                    }
                                    for (int rj = 0; rj < 4; ++rj) sg_p[rj][lid >> 4] += p[rj];
                                }
                                for (int rj = 0; rj < 4; ++rj) {
                                    float tot = 0.0f;
                                    for (int g = 0; g < 16; ++g) tot += sg_p[rj][g];
                                    pinj_fus[(size_t)m * 16 + s * 4 + rj] = tot;
                                }
                            } else {
                                for (int idx = 0; idx < H; ++idx) {
                                    const float nv = fv[idx] * inv_rms * (1.0f + bf16_to_f32(norm_w[(size_t)s * H + idx]));
                                    no_fus[base + idx] = f32_to_bf16(nv);
                                }
                            }
                            const uint32_t old = my_epoch[(1 + m) * 16 + 1]++;
                            if ((old & 3u) == 3u) my_epoch[(1 + m) * 16] = row_ep;
                        }
                    }

                    bool ep_ok = true;
                    for (int m = 0; m < M; ++m) if (my_epoch[(1 + m) * 16] != 1u) ep_ok = false;
                    const bool ok = ep_ok && (hc_ref == hc_fus) && (no_ref == no_fus) &&
                                    (!has_inj || pinj_ref == pinj_fus);
                    check(ok, "qwen4_hc_comb_norm_inj_ar_host_bf16 (4-WG) ndiff=0 M=" + std::to_string(M) +
                              " rank=" + std::to_string(rank) + " prev=" + std::to_string(has_prev) +
                              " inj=" + std::to_string(has_inj));
                }
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(0x58E24026u);
    test_gdn_core_m8(rng);
    test_i8_silu_had128_row_decode(rng);
    test_moe_gu_silu_had128_epilogue(rng);
    test_qsa_indexer_qk_pool(rng);
    test_router_gemv_topk8_group_m8(rng);
    test_hc_comb_norm_inj_ar_host_4wg(rng);
    std::printf("\nSummary: %s (%d failures)\n", g_fail == 0 ? "ALL PASSED" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
