// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU emulator & bit-exactness verification for Qwen3.8-27B prefill/decode kernel overhaul:
//   1. Vectorized uint4 silu_mul_bf16 & qwen3_attn_gate_mul_bf16
//   2. Vectorized uint4 1-barrier register-cached qwen3_(add_)rmsnorm_1pw(_tap)_bf16
//   3. 1-SG 0-SLM 0-barrier qwen3_gdn_norm_gate_bf16
//   4. Fused prefill *_fwht128_actq kernels (rmsnorm, add_rmsnorm, gdn_norm_gate, silu_mul Local=512, attn_gate_mul)
//   5. Exhaustive SWAR unpack parity (x3_s8_from_u3 & hf_s8_from_u4)
//   6. Full 256Mx256N (Local=512) & 128Mx256N (Local=256) tile emulators for xebit3_dpas_m256_n256 & hf_dpas_m256_n256
//   7. Load-time INT8 VNNI W8A16 lm_head + TP=2 vocab-sharded argmax & top-K merge parity
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

inline uint16_t rand_bf16(std::mt19937& rng, float scale = 2.0f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    return f32_to_bf16(dist(rng));
}

// Exact OpenCL 16-lane sub_group_reduce_add (binary tree over 16 lanes)
inline float sg16_reduce_add(const float lane_vals[16]) {
    float a[16];
    for (int i = 0; i < 16; ++i) a[i] = lane_vals[i];
    for (int s = 8; s > 0; s >>= 1) {
        for (int i = 0; i < s; ++i) a[i] = a[i] + a[i + s];
    }
    return a[0];
}

// Exact 128-point Sylvester FWHT matching fwht128_sg16 / q3_fwht128_sg16 (16 lanes x 8 floats/lane)
inline void fwht128_sg16_emu(float v[16][8]) {
    for (int mask : {1, 2, 4, 8}) {
        float tmp[16][8];
        for (int lane = 0; lane < 16; ++lane) {
            for (int j = 0; j < 8; ++j) {
                float o = v[lane ^ mask][j];
                tmp[lane][j] = (lane & mask) ? (o - v[lane][j]) : (v[lane][j] + o);
            }
        }
        std::memcpy(v, tmp, sizeof(tmp));
    }
    for (int lane = 0; lane < 16; ++lane) {
        for (int j = 0; j < 8; j += 2) {
            float a = v[lane][j], b = v[lane][j + 1];
            v[lane][j] = a + b;
            v[lane][j + 1] = a - b;
        }
        for (int j = 0; j < 8; j += 4) {
            float a0 = v[lane][j], a1 = v[lane][j + 1], b0 = v[lane][j + 2], b1 = v[lane][j + 3];
            v[lane][j] = a0 + b0; v[lane][j + 2] = a0 - b0;
            v[lane][j + 1] = a1 + b1; v[lane][j + 3] = a1 - b1;
        }
        const float inv_s = 0.088388347648f;
        for (int j = 0; j < 4; ++j) {
            float a = v[lane][j], b = v[lane][j + 4];
            v[lane][j] = (a + b) * inv_s;
            v[lane][j + 4] = (a - b) * inv_s;
        }
    }
}

inline int8_t actq8_quant(float v, float inv_scale) {
    float q = std::clamp(std::rintf(v * inv_scale), -127.0f, 127.0f);
    return (int8_t)(int)q;
}

// Reference fused_fwht128_actq (hf_int4_kernels.cl)
void ref_fused_fwht128_actq(const std::vector<uint16_t>& x_bf16, const std::vector<int8_t>& signs,
                            int M, int K, std::vector<int8_t>& out_i8, std::vector<float>& out_sx) {
    out_i8.assign((size_t)M * K, 0);
    out_sx.assign((size_t)M, 0.0f);
    const int nblocks = K >> 7;
    for (int m = 0; m < M; ++m) {
        std::vector<float> rot((size_t)K);
        float rmax = 1e-12f;
        for (int blk = 0; blk < nblocks; ++blk) {
            float v[16][8];
            const int base = blk << 7;
            for (int lane = 0; lane < 16; ++lane) {
                for (int j = 0; j < 8; ++j) {
                    int idx = base + j * 16 + lane;
                    v[lane][j] = bf16_to_f32(x_bf16[(size_t)m * K + idx]) * (float)signs[(size_t)idx];
                }
            }
            fwht128_sg16_emu(v);
            for (int lane = 0; lane < 16; ++lane) {
                for (int j = 0; j < 8; ++j) {
                    int idx = base + j * 16 + lane;
                    rot[(size_t)idx] = v[lane][j];
                    rmax = std::fmax(rmax, std::fabs(v[lane][j]));
                }
            }
        }
        out_sx[(size_t)m] = rmax / 127.0f;
        const float inv_scale = 127.0f / rmax;
        for (int k = 0; k < K; ++k) {
            out_i8[(size_t)m * K + k] = actq8_quant(rot[(size_t)k], inv_scale);
        }
    }
}

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

// =========================================================================
// Test 1: silu_mul_bf16 (uint4 vectorized + odd-I fallback) & qwen3_attn_gate_mul_bf16
// =========================================================================
void test_silu_and_attn_gate(std::mt19937& rng) {
    for (int I : {131, 512, 8704, 17408}) {
        const int M = 3;
        std::vector<uint16_t> gu((size_t)M * 2 * I);
        for (auto& v : gu) v = rand_bf16(rng, 4.0f);
        // Inject edge values
        gu[0] = f32_to_bf16(0.0f); gu[1] = f32_to_bf16(-0.0f);
        gu[2] = f32_to_bf16(-40.0f); gu[3] = f32_to_bf16(40.0f);

        std::vector<uint16_t> ref((size_t)M * I), vec((size_t)M * I);
        // Scalar reference
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < I; ++i) {
                float g = bf16_to_f32(gu[(size_t)m * 2 * I + i]);
                float u = bf16_to_f32(gu[(size_t)m * 2 * I + I + i]);
                ref[(size_t)m * I + i] = f32_to_bf16((g / (1.0f + std::exp(-g))) * u);
            }
        }
        // Emulate vectorized silu_mul_bf16
        const int gx = (I + 2047) / 2048;
        for (int row = 0; row < M; ++row) {
            const uint16_t* r = gu.data() + (size_t)row * 2 * I;
            uint16_t* o = vec.data() + (size_t)row * I;
            for (int wg = 0; wg < gx; ++wg) {
                for (int lid = 0; lid < 256; ++lid) {
                    const int tid = wg * 256 + lid;
                    const int base = tid << 3;
                    if (base >= I) continue;
                    if ((I & 7) == 0) {
                        uint32_t gv[4], uv[4], ov32[4];
                        std::memcpy(gv, r + base, 16);
                        std::memcpy(uv, r + I + base, 16);
                        for (int k = 0; k < 4; ++k) {
                            uint32_t g0u = (gv[k] & 0xFFFFu) << 16, u0u = (uv[k] & 0xFFFFu) << 16;
                            uint32_t g1u = gv[k] & 0xFFFF0000u,     u1u = uv[k] & 0xFFFF0000u;
                            float g0, u0, g1, u1;
                            std::memcpy(&g0, &g0u, 4); std::memcpy(&u0, &u0u, 4);
                            std::memcpy(&g1, &g1u, 4); std::memcpy(&u1, &u1u, 4);
                            uint16_t d0 = f32_to_bf16((g0 / (1.0f + std::exp(-g0))) * u0);
                            uint16_t d1 = f32_to_bf16((g1 / (1.0f + std::exp(-g1))) * u1);
                            ov32[k] = (uint32_t)d0 | ((uint32_t)d1 << 16);
                        }
                        std::memcpy(o + base, ov32, 16);
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            int i = base + k;
                            if (i < I) {
                                float g = bf16_to_f32(r[i]);
                                float u = bf16_to_f32(r[I + i]);
                                o[i] = f32_to_bf16((g / (1.0f + std::exp(-g))) * u);
                            }
                        }
                    }
                }
            }
        }
        check(ref == vec, "silu_mul_bf16 uint4 bit-exact parity");
    }

    // qwen3_attn_gate_mul_bf16
    for (int N : {131, 3072, 6144}) {
        const int M = 3;
        std::vector<uint16_t> a((size_t)M * N), g((size_t)M * N);
        for (auto& v : a) v = rand_bf16(rng, 2.0f);
        for (auto& v : g) v = rand_bf16(rng, 4.0f);
        std::vector<uint16_t> ref = a, vec = a;
        for (int m = 0; m < M; ++m)
            for (int i = 0; i < N; ++i)
                ref[(size_t)m * N + i] = f32_to_bf16(bf16_to_f32(ref[(size_t)m * N + i]) * (1.0f / (1.0f + std::exp(-bf16_to_f32(g[(size_t)m * N + i])))));

        const int gx = (N + 2047) / 2048;
        for (int m = 0; m < M; ++m) {
            uint16_t* ar = vec.data() + (size_t)m * N;
            const uint16_t* gr = g.data() + (size_t)m * N;
            for (int wg = 0; wg < gx; ++wg) {
                for (int lid = 0; lid < 256; ++lid) {
                    int tid = wg * 256 + lid;
                    int base = tid << 3;
                    if (base >= N) continue;
                    if ((N & 7) == 0) {
                        uint32_t av[4], gv[4], ov[4];
                        std::memcpy(av, ar + base, 16);
                        std::memcpy(gv, gr + base, 16);
                        for (int k = 0; k < 4; ++k) {
                            uint32_t a0u = (av[k] & 0xFFFFu) << 16, g0u = (gv[k] & 0xFFFFu) << 16;
                            uint32_t a1u = av[k] & 0xFFFF0000u,     g1u = gv[k] & 0xFFFF0000u;
                            float a0, g0, a1, g1;
                            std::memcpy(&a0, &a0u, 4); std::memcpy(&g0, &g0u, 4);
                            std::memcpy(&a1, &a1u, 4); std::memcpy(&g1, &g1u, 4);
                            uint16_t d0 = f32_to_bf16(a0 * (1.0f / (1.0f + std::exp(-g0))));
                            uint16_t d1 = f32_to_bf16(a1 * (1.0f / (1.0f + std::exp(-g1))));
                            ov[k] = (uint32_t)d0 | ((uint32_t)d1 << 16);
                        }
                        std::memcpy(ar + base, ov, 16);
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            int i = base + k;
                            if (i < N) ar[i] = f32_to_bf16(bf16_to_f32(ar[i]) * (1.0f / (1.0f + std::exp(-bf16_to_f32(gr[i])))));
                        }
                    }
                }
            }
        }
        check(ref == vec, "qwen3_attn_gate_mul_bf16 uint4 bit-exact parity");
    }
    std::printf("[PASS] silu_mul_bf16 & qwen3_attn_gate_mul_bf16 (0 ULP bit-exact)\n");
}

// =========================================================================
// Test 2: Vectorized uint4 1-barrier qwen3_add_rmsnorm_1pw(_tap)_bf16 + M-invariance
// =========================================================================
void emu_add_rmsnorm_1pw_u4(std::vector<uint16_t>& hidden, const std::vector<uint16_t>& delta,
                            const std::vector<uint16_t>& w, std::vector<uint16_t>& norm_out,
                            int M, int H, float eps) {
    norm_out.assign((size_t)M * H, 0);
    for (int m = 0; m < M; ++m) {
        uint16_t* hr = hidden.data() + (size_t)m * H;
        const uint16_t* dr = delta.data() + (size_t)m * H;
        uint16_t* orow = norm_out.data() + (size_t)m * H;
        float sg_sums[16]{};
        if ((H & 7) == 0) {
            const int n_vec = H >> 3;
            for (int sg = 0; sg < 16; ++sg) {
                float lane_sq[16]{};
                for (int lane = 0; lane < 16; ++lane) {
                    int lid = (sg << 4) | lane;
                    float sum_sq = 0.0f;
                    for (int v = lid; v < n_vec; v += 256) {
                        for (int k = 0; k < 8; ++k) {
                            int idx = (v << 3) + k;
                            uint16_t hb = f32_to_bf16(bf16_to_f32(hr[idx]) + bf16_to_f32(dr[idx]));
                            hr[idx] = hb;
                            float fv = bf16_to_f32(hb);
                            sum_sq = std::fma(fv, fv, sum_sq);
                        }
                    }
                    lane_sq[lane] = sum_sq;
                }
                sg_sums[sg] = sg16_reduce_add(lane_sq);
            }
            const float inv_rms = 1.0f / std::sqrt(sg16_reduce_add(sg_sums) / (float)H + eps);
            for (int lid = 0; lid < 256; ++lid) {
                for (int v = lid; v < n_vec; v += 256) {
                    for (int k = 0; k < 8; ++k) {
                        int idx = (v << 3) + k;
                        orow[idx] = f32_to_bf16(bf16_to_f32(hr[idx]) * inv_rms * (1.0f + bf16_to_f32(w[idx])));
                    }
                }
            }
        } else {
            for (int sg = 0; sg < 16; ++sg) {
                float lane_sq[16]{};
                for (int lane = 0; lane < 16; ++lane) {
                    int lid = (sg << 4) | lane;
                    float sum_sq = 0.0f;
                    for (int i = lid; i < H; i += 256) {
                        uint16_t hb = f32_to_bf16(bf16_to_f32(hr[i]) + bf16_to_f32(dr[i]));
                        hr[i] = hb;
                        float fv = bf16_to_f32(hb);
                        sum_sq = std::fma(fv, fv, sum_sq);
                    }
                    lane_sq[lane] = sum_sq;
                }
                sg_sums[sg] = sg16_reduce_add(lane_sq);
            }
            const float inv_rms = 1.0f / std::sqrt(sg16_reduce_add(sg_sums) / (float)H + eps);
            for (int i = 0; i < H; ++i)
                orow[i] = f32_to_bf16(bf16_to_f32(hr[i]) * inv_rms * (1.0f + bf16_to_f32(w[i])));
        }
    }
}

void test_add_rmsnorm(std::mt19937& rng) {
    const float eps = 1e-6f;
    for (int H : {131, 5120, 10240}) {
        const int M = 4;
        std::vector<uint16_t> h0((size_t)M * H), d((size_t)M * H), w((size_t)H);
        for (auto& v : h0) v = rand_bf16(rng, 2.0f);
        for (auto& v : d) v = rand_bf16(rng, 2.0f);
        for (auto& v : w) v = rand_bf16(rng, 0.5f);

        std::vector<uint16_t> h_vec = h0, out_vec;
        emu_add_rmsnorm_1pw_u4(h_vec, d, w, out_vec, M, H, eps);

        // Verify exact residual add & tight norm agreement vs FP64 reference, PLUS bit-exact M=1 vs M=4 invariance
        int max_ulp = 0;
        for (int m = 0; m < M; ++m) {
            std::vector<uint16_t> h_m1(h0.begin() + (size_t)m * H, h0.begin() + (size_t)(m + 1) * H);
            std::vector<uint16_t> d_m1(d.begin() + (size_t)m * H, d.begin() + (size_t)(m + 1) * H);
            std::vector<uint16_t> out_m1;
            emu_add_rmsnorm_1pw_u4(h_m1, d_m1, w, out_m1, 1, H, eps);
            for (int i = 0; i < H; ++i) {
                check(h_m1[(size_t)i] == h_vec[(size_t)m * H + i], "add_rmsnorm M-invariance hidden");
                check(out_m1[(size_t)i] == out_vec[(size_t)m * H + i], "add_rmsnorm M-invariance norm_out");
            }
            double sum_sq = 0.0;
            for (int i = 0; i < H; ++i) {
                uint16_t hb = f32_to_bf16(bf16_to_f32(h0[(size_t)m * H + i]) + bf16_to_f32(d[(size_t)m * H + i]));
                check(hb == h_vec[(size_t)m * H + i], "add_rmsnorm hidden exact");
                double v = (double)bf16_to_f32(hb);
                sum_sq += v * v;
            }
            float inv_ref = (float)(1.0 / std::sqrt(sum_sq / (double)H + (double)eps));
            for (int i = 0; i < H; ++i) {
                uint16_t exp_b = f32_to_bf16(bf16_to_f32(h_vec[(size_t)m * H + i]) * inv_ref * (1.0f + bf16_to_f32(w[(size_t)i])));
                int ulp = std::abs((int)exp_b - (int)out_vec[(size_t)m * H + i]);
                if (ulp > max_ulp) max_ulp = ulp;
            }
        }
        check(max_ulp <= 1, "add_rmsnorm within 1 BF16 ULP of FP64 ref");
    }
    std::printf("[PASS] qwen3_add_rmsnorm_1pw_bf16 (0 ULP M-invariant, <=1 ULP vs FP64)\n");
}

// =========================================================================
// Test 3: qwen3_gdn_norm_gate_bf16 (1-SG 0-SLM 0-barrier) vs old 8-SG SLM
// =========================================================================
void test_gdn_norm_gate(std::mt19937& rng) {
    const float eps = 1e-6f;
    for (int Hv : {24, 48}) {
        const int Hk = Hv / 3;
        const int C_qkv = (2 * Hk + Hv) * 128;
        const int z_stride = C_qkv + Hv * 128 + 2 * Hv; // ab_fused stride (non-128 aligned!)
        const int M = 3;
        std::vector<uint16_t> o_in((size_t)M * Hv * 128);
        std::vector<uint16_t> qkvz((size_t)M * z_stride);
        std::vector<uint16_t> nw(128);
        for (auto& v : o_in) v = rand_bf16(rng, 2.0f);
        for (auto& v : qkvz) v = rand_bf16(rng, 3.0f);
        for (auto& v : nw) v = rand_bf16(rng, 1.5f);

        std::vector<uint16_t> old_y((size_t)M * Hv * 128), new_y((size_t)M * Hv * 128);
        for (int m = 0; m < M; ++m) {
            for (int hv = 0; hv < Hv; ++hv) {
                const size_t o_base = (size_t)m * Hv * 128 + (size_t)hv * 128;
                const size_t z_base = (size_t)m * z_stride + (size_t)C_qkv + (size_t)hv * 128;

                // Old 8-SG SLM kernel: sg = lid >> 4 (0..7), lane = lid & 15
                float sg_sq[16]{};
                for (int sg = 0; sg < 8; ++sg) {
                    float lane_sq[16];
                    for (int lane = 0; lane < 16; ++lane) {
                        float ov = bf16_to_f32(o_in[o_base + sg * 16 + lane]);
                        lane_sq[lane] = ov * ov;
                    }
                    sg_sq[sg] = sg16_reduce_add(lane_sq);
                }
                float inv_old = 1.0f / std::sqrt(sg16_reduce_add(sg_sq) / 128.0f + eps);
                for (int lid = 0; lid < 128; ++lid) {
                    float ov = bf16_to_f32(o_in[o_base + lid]);
                    float zv = bf16_to_f32(qkvz[z_base + lid]);
                    float normed = ov * inv_old * bf16_to_f32(nw[(size_t)lid]);
                    float gate = zv / (1.0f + std::exp(-zv));
                    old_y[o_base + lid] = f32_to_bf16(normed * gate);
                }

                // New 1-SG block_read_us8 kernel (j = 0..7, lane = 0..15 -> lid = j*16 + lane)
                float part[16]{};
                for (int j = 0; j < 8; ++j) {
                    float lane_sq[16];
                    for (int lane = 0; lane < 16; ++lane) {
                        float ov = bf16_to_f32(o_in[o_base + j * 16 + lane]);
                        lane_sq[lane] = ov * ov;
                    }
                    part[j] = sg16_reduce_add(lane_sq);
                }
                float inv_new = 1.0f / std::sqrt(sg16_reduce_add(part) / 128.0f + eps);
                for (int j = 0; j < 8; ++j) {
                    for (int lane = 0; lane < 16; ++lane) {
                        int lid = j * 16 + lane;
                        float ov = bf16_to_f32(o_in[o_base + lid]);
                        float zv = bf16_to_f32(qkvz[z_base + lid]);
                        float normed = ov * inv_new * bf16_to_f32(nw[(size_t)lid]);
                        float gate = zv / (1.0f + std::exp(-zv));
                        new_y[o_base + lid] = f32_to_bf16(normed * gate);
                    }
                }
            }
        }
        check(old_y == new_y, "qwen3_gdn_norm_gate_bf16 0-ULP bit-exact parity");
    }
    std::printf("[PASS] qwen3_gdn_norm_gate_bf16 (0 ULP bit-exact vs 8-SG SLM)\n");
}

// =========================================================================
// Test 4: Fused prefill *_fwht128_actq kernels (bit-exact vs unfused + fused_fwht128_actq)
// =========================================================================
void test_fused_fwht128_actq(std::mt19937& rng) {
    const float eps = 1e-6f;
    // 4a. qwen3_silu_mul_fwht128_actq (Local=512, single-pass I=17408 AND overflow I=21504 + zero row!)
    for (int I : {17408, 21504}) {
        const int M = 2;
        std::vector<uint16_t> gu((size_t)M * 2 * I, 0);
        // Row 0: random, Row 1: all zeros (tests 1e-12f floor)
        for (int i = 0; i < 2 * I; ++i) gu[(size_t)i] = rand_bf16(rng, 3.0f);
        std::vector<int8_t> signs((size_t)I);
        for (auto& s : signs) s = (rng() & 1) ? 1 : -1;

        // Unfused: silu_mul_bf16 -> fused_fwht128_actq
        std::vector<uint16_t> act((size_t)M * I);
        for (int m = 0; m < M; ++m)
            for (int i = 0; i < I; ++i) {
                float g = bf16_to_f32(gu[(size_t)m * 2 * I + i]);
                float u = bf16_to_f32(gu[(size_t)m * 2 * I + I + i]);
                act[(size_t)m * I + i] = f32_to_bf16((g / (1.0f + std::exp(-g))) * u);
            }
        std::vector<int8_t> ref_i8;
        std::vector<float> ref_sx;
        ref_fused_fwht128_actq(act, signs, M, I, ref_i8, ref_sx);

        // Fused Local=512 (32 SGs x 5 cached blocks + overflow)
        std::vector<int8_t> fus_i8((size_t)M * I, 0);
        std::vector<float> fus_sx((size_t)M, 0.0f);
        const int nblocks = I >> 7;
        for (int m = 0; m < M; ++m) {
            float sg_max[32];
            std::vector<std::array<std::array<float, 8>, 16>> cached((size_t)nblocks);
            for (int sg = 0; sg < 32; ++sg) {
                float lmax = 1e-12f;
                for (int blk = sg; blk < nblocks; blk += 32) {
                    const int base = blk << 7;
                    float v[16][8];
                    for (int lane = 0; lane < 16; ++lane) {
                        for (int j = 0; j < 8; ++j) {
                            int idx = base + j * 16 + lane;
                            float g = bf16_to_f32(gu[(size_t)m * 2 * I + idx]);
                            float u = bf16_to_f32(gu[(size_t)m * 2 * I + I + idx]);
                            uint16_t ab = f32_to_bf16((g / (1.0f + std::exp(-g))) * u);
                            v[lane][j] = bf16_to_f32(ab) * (float)signs[(size_t)idx];
                        }
                    }
                    fwht128_sg16_emu(v);
                    for (int lane = 0; lane < 16; ++lane)
                        for (int j = 0; j < 8; ++j) {
                            cached[(size_t)blk][(size_t)lane][(size_t)j] = v[lane][j];
                            lmax = std::fmax(lmax, std::fabs(v[lane][j]));
                        }
                }
                sg_max[sg] = lmax;
            }
            float rmax = 1e-12f;
            for (int lane = 0; lane < 16; ++lane) rmax = std::fmax(rmax, std::fmax(sg_max[lane], sg_max[lane + 16]));
            fus_sx[(size_t)m] = rmax / 127.0f;
            const float inv_s = 127.0f / rmax;
            for (int blk = 0; blk < nblocks; ++blk) {
                const int base = blk << 7;
                for (int lane = 0; lane < 16; ++lane)
                    for (int j = 0; j < 8; ++j)
                        fus_i8[(size_t)m * I + base + j * 16 + lane] = actq8_quant(cached[(size_t)blk][(size_t)lane][(size_t)j], inv_s);
            }
        }
        check(ref_i8 == fus_i8, "qwen3_silu_mul_fwht128_actq X_i8 bit-exact");
        check(ref_sx == fus_sx, "qwen3_silu_mul_fwht128_actq Sx bit-exact");
    }

    // 4b. qwen3_gdn_norm_gate_fwht128_actq (Hv=48 single-pass & Hv=80 overflow)
    for (int Hv : {48, 80}) {
        const int Hk = 16;
        const int C_qkv = (2 * Hk + Hv) * 128;
        const int z_stride = C_qkv + Hv * 128 + 2 * Hv;
        const int M = 2;
        const int K = Hv * 128;
        std::vector<uint16_t> o_in((size_t)M * K), qkvz((size_t)M * z_stride), nw(128);
        std::vector<int8_t> signs((size_t)K);
        for (auto& v : o_in) v = rand_bf16(rng, 2.0f);
        for (auto& v : qkvz) v = rand_bf16(rng, 3.0f);
        for (auto& v : nw) v = rand_bf16(rng, 1.5f);
        for (auto& s : signs) s = (rng() & 1) ? 1 : -1;

        std::vector<uint16_t> y_bf16((size_t)M * K);
        for (int m = 0; m < M; ++m) {
            for (int hv = 0; hv < Hv; ++hv) {
                const size_t ob = (size_t)m * K + (size_t)hv * 128;
                const size_t zb = (size_t)m * z_stride + (size_t)C_qkv + (size_t)hv * 128;
                float part[16]{};
                for (int j = 0; j < 8; ++j) {
                    float lsq[16];
                    for (int lane = 0; lane < 16; ++lane) {
                        float ov = bf16_to_f32(o_in[ob + j * 16 + lane]);
                        lsq[lane] = ov * ov;
                    }
                    part[j] = sg16_reduce_add(lsq);
                }
                float inv_r = 1.0f / std::sqrt(sg16_reduce_add(part) / 128.0f + eps);
                for (int i = 0; i < 128; ++i) {
                    float zv = bf16_to_f32(qkvz[zb + i]);
                    y_bf16[ob + i] = f32_to_bf16(bf16_to_f32(o_in[ob + i]) * inv_r * bf16_to_f32(nw[(size_t)i]) * (zv / (1.0f + std::exp(-zv))));
                }
            }
        }
        std::vector<int8_t> ref_i8;
        std::vector<float> ref_sx;
        ref_fused_fwht128_actq(y_bf16, signs, M, K, ref_i8, ref_sx);

        // Fused emulation
        std::vector<int8_t> fus_i8((size_t)M * K, 0);
        std::vector<float> fus_sx((size_t)M, 0.0f);
        for (int m = 0; m < M; ++m) {
            float rmax = 1e-12f;
            std::vector<float> rot((size_t)K);
            for (int hv = 0; hv < Hv; ++hv) {
                const size_t ob = (size_t)m * K + (size_t)hv * 128;
                const size_t zb = (size_t)m * z_stride + (size_t)C_qkv + (size_t)hv * 128;
                float part[16]{};
                for (int j = 0; j < 8; ++j) {
                    float lsq[16];
                    for (int lane = 0; lane < 16; ++lane) {
                        float ov = bf16_to_f32(o_in[ob + j * 16 + lane]);
                        lsq[lane] = ov * ov;
                    }
                    part[j] = sg16_reduce_add(lsq);
                }
                float inv_r = 1.0f / std::sqrt(sg16_reduce_add(part) / 128.0f + eps);
                float v[16][8];
                for (int lane = 0; lane < 16; ++lane) {
                    for (int j = 0; j < 8; ++j) {
                        int i = j * 16 + lane;
                        float zv = bf16_to_f32(qkvz[zb + i]);
                        uint16_t yb = f32_to_bf16(bf16_to_f32(o_in[ob + i]) * inv_r * bf16_to_f32(nw[(size_t)i]) * (zv / (1.0f + std::exp(-zv))));
                        v[lane][j] = bf16_to_f32(yb) * (float)signs[(size_t)hv * 128 + i];
                    }
                }
                fwht128_sg16_emu(v);
                for (int lane = 0; lane < 16; ++lane)
                    for (int j = 0; j < 8; ++j) {
                        rot[(size_t)hv * 128 + j * 16 + lane] = v[lane][j];
                        rmax = std::fmax(rmax, std::fabs(v[lane][j]));
                    }
            }
            fus_sx[(size_t)m] = rmax / 127.0f;
            float inv_s = 127.0f / rmax;
            for (int k = 0; k < K; ++k) fus_i8[(size_t)m * K + k] = actq8_quant(rot[(size_t)k], inv_s);
        }
        check(ref_i8 == fus_i8, "qwen3_gdn_norm_gate_fwht128_actq X_i8 bit-exact");
        check(ref_sx == fus_sx, "qwen3_gdn_norm_gate_fwht128_actq Sx bit-exact");
    }
    std::printf("[PASS] Fused *_fwht128_actq kernels (0 ULP bit-exact vs unfused + fused_fwht128_actq)\n");
}

// =========================================================================
// Test 5: Exhaustive SWAR unpack parity (XeBit3 & HF-INT4)
// =========================================================================
inline int32_t old_swar_x3(uint32_t nib4, uint32_t u) {
    uint32_t y_lo = ((4u * u) & 0x7Fu) * 0x01010101u;
    uint32_t y_inv = (~(4u * u)) * 0x01010101u;
    uint32_t prod = nib4 * u;
    return (int32_t)(((prod | 0x80808080u) - y_lo) ^ ((prod ^ y_inv) & 0x80808080u));
}

inline int32_t new_swar_x3(uint32_t nib4, uint16_t u) {
    return (int32_t)((nib4 * (uint32_t)u + (0x80808080u - (uint32_t)u * 0x04040404u)) ^ 0x80808080u);
}

inline int32_t old_swar_x4(uint32_t nib4, uint32_t u) {
    uint32_t y_lo = ((8u * u) & 0x7Fu) * 0x01010101u;
    uint32_t y_inv = (~(8u * u)) * 0x01010101u;
    uint32_t prod = nib4 * u;
    return (int32_t)(((prod | 0x80808080u) - y_lo) ^ ((prod ^ y_inv) & 0x80808080u));
}

inline int32_t new_swar_x4(uint32_t nib4, uint16_t u) {
    return (int32_t)((nib4 * (uint32_t)u + (0x80808080u - (uint32_t)u * 0x08080808u)) ^ 0x80808080u);
}

inline uint32_t pack4_3b(uint32_t lo8, uint32_t hi4) {
    return ((((lo8 & 0x33u) * 0x00001001u) & 0x00030003u) |
            (((lo8 & 0xCCu) * 0x00040040u) & 0x03000300u) |
            ((hi4 * 0x00810204u) & 0x04040404u));
}

void test_swar_unpack_exhaustive(std::mt19937& rng) {
    // Exhaustive single-byte + 4-byte XeBit3 (all 8^2 * 16 combos + random 4-lane)
    for (uint16_t u = 1; u <= 16; ++u) {
        for (uint32_t q0 = 0; q0 < 8; ++q0) {
            for (uint32_t q1 = 0; q1 < 8; ++q1) {
                uint32_t q2 = (q0 + q1) & 7u, q3 = (q0 * 3 + q1 + 1) & 7u;
                uint32_t nib4 = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                int32_t a = old_swar_x3(nib4, u);
                int32_t b = new_swar_x3(nib4, u);
                check(a == b, "x3_s8_from_u3 matches swar_unpack4_x3");
                int8_t bytes[4];
                std::memcpy(bytes, &b, 4);
                check(bytes[0] == (int8_t)(((int)q0 - 4) * (int)u), "x3 byte0 exact");
                check(bytes[1] == (int8_t)(((int)q1 - 4) * (int)u), "x3 byte1 exact");
                check(bytes[2] == (int8_t)(((int)q2 - 4) * (int)u), "x3 byte2 exact");
                check(bytes[3] == (int8_t)(((int)q3 - 4) * (int)u), "x3 byte3 exact");
            }
        }
    }
    // Exhaustive HF-INT4 (all 16^2 * 16 combos)
    for (uint16_t u = 1; u <= 16; ++u) {
        for (uint32_t q0 = 0; q0 < 16; ++q0) {
            for (uint32_t q1 = 0; q1 < 16; ++q1) {
                uint32_t q2 = (q0 + q1) & 15u, q3 = (q0 * 5 + q1 + 3) & 15u;
                uint32_t nib4 = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                int32_t a = old_swar_x4(nib4, u);
                int32_t b = new_swar_x4(nib4, u);
                check(a == b, "hf_s8_from_u4 matches swar_unpack_4");
                int8_t bytes[4];
                std::memcpy(bytes, &b, 4);
                check(bytes[0] == (int8_t)(((int)q0 - 8) * (int)u), "x4 byte0 exact");
                check(bytes[1] == (int8_t)(((int)q1 - 8) * (int)u), "x4 byte1 exact");
                check(bytes[2] == (int8_t)(((int)q2 - 8) * (int)u), "x4 byte2 exact");
                check(bytes[3] == (int8_t)(((int)q3 - 8) * (int)u), "x4 byte3 exact");
            }
        }
    }
    // Random 32-bit packed words check
    for (int it = 0; it < 1000; ++it) {
        uint32_t lo0 = rng(), lo1 = rng(), hi = rng();
        uint16_t u0 = (uint16_t)((rng() & 15u) + 1u);
        uint16_t u1 = (uint16_t)((rng() & 15u) + 1u);
        for (int g = 0; g < 4; ++g) {
            uint32_t n0 = pack4_3b((lo0 >> (8 * g)) & 0xFFu, (hi >> (4 * g)) & 0xFu);
            uint32_t n1 = pack4_3b((lo1 >> (8 * g)) & 0xFFu, (hi >> (16 + 4 * g)) & 0xFu);
            check(old_swar_x3(n0, u0) == new_swar_x3(n0, u0), "x3 random lo0");
            check(old_swar_x3(n1, u1) == new_swar_x3(n1, u1), "x3 random lo1");
        }
    }
    std::printf("[PASS] Exhaustive SWAR unpack parity (XeBit3 1024+1000 & HF-INT4 4096 cases, 0 diffs)\n");
}

// =========================================================================
// Test 6: Full 256Mx256N (Local=512) & 128Mx256N (Local=256) Tile Emulator
//         for BOTH xebit3_dpas_m256_n256 AND hf_dpas_m256_n256!
// =========================================================================
inline std::array<int32_t, 8> unpack_x3_k32(uint32_t lo0, uint32_t lo1, uint32_t hi, uint16_t u0, uint16_t u1) {
    return {
        new_swar_x3(pack4_3b( lo0        & 0xFFu,  hi        & 0xFu), u0),
        new_swar_x3(pack4_3b((lo0 >>  8) & 0xFFu, (hi >>  4) & 0xFu), u0),
        new_swar_x3(pack4_3b((lo0 >> 16) & 0xFFu, (hi >>  8) & 0xFu), u0),
        new_swar_x3(pack4_3b((lo0 >> 24) & 0xFFu, (hi >> 12) & 0xFu), u0),
        new_swar_x3(pack4_3b( lo1        & 0xFFu, (hi >> 16) & 0xFu), u1),
        new_swar_x3(pack4_3b((lo1 >>  8) & 0xFFu, (hi >> 20) & 0xFu), u1),
        new_swar_x3(pack4_3b((lo1 >> 16) & 0xFFu, (hi >> 24) & 0xFu), u1),
        new_swar_x3(pack4_3b((lo1 >> 24) & 0xFFu, (hi >> 28) & 0xFu), u1),
    };
}

inline std::array<int32_t, 8> unpack_x4_k32(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint16_t u0, uint16_t u1) {
    return {
        new_swar_x4( w0       & 0x0F0F0F0Fu, u0), new_swar_x4((w0 >> 4) & 0x0F0F0F0Fu, u0),
        new_swar_x4( w1       & 0x0F0F0F0Fu, u0), new_swar_x4((w1 >> 4) & 0x0F0F0F0Fu, u0),
        new_swar_x4( w2       & 0x0F0F0F0Fu, u1), new_swar_x4((w2 >> 4) & 0x0F0F0F0Fu, u1),
        new_swar_x4( w3       & 0x0F0F0F0Fu, u1), new_swar_x4((w3 >> 4) & 0x0F0F0F0Fu, u1),
    };
}

// Emulates intel_sub_group_i8_i8_matrix_mad_k32 for one SG (8 rows x 16 cols x k32)
// A_k32[row][k] is 8x32 int8, B_k32[col][k32_word] is 16 lanes x 8 packed int32 words (= 32 int8 weights/col)
inline void dpas_i8_k32_sg(const int8_t A_row[8][32], const std::array<int32_t, 8> B_col[16], int32_t acc[16][8]) {
    for (int lane = 0; lane < 16; ++lane) {
        int8_t w[32];
        std::memcpy(w, B_col[lane].data(), 32);
        for (int r = 0; r < 8; ++r) {
            int32_t s = acc[lane][r];
            for (int k = 0; k < 32; ++k) s += (int32_t)A_row[r][k] * (int32_t)w[k];
            acc[lane][r] = s;
        }
    }
}

void test_dpas_m256_n256_tile_emu(std::mt19937& rng, bool is_xebit3, int M, int N, int K, int local_sz, bool has_bias) {
    const int n_kb = K >> 6;
    const int w_rows = is_xebit3 ? ((K >> 5) * 3) : (K >> 3);
    std::vector<int8_t> A((size_t)M * K);
    std::vector<uint32_t> W((size_t)w_rows * N);
    std::vector<uint16_t> U((size_t)n_kb * N);
    std::vector<float> Sx((size_t)M), D((size_t)N), Bias((size_t)N);
    for (auto& v : A) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : W) v = rng();
    for (auto& v : U) v = (uint16_t)(rng() & 0xFFFFu);
    std::uniform_real_distribution<float> fdist(-0.05f, 0.05f);
    for (auto& v : Sx) v = std::fabs(fdist(rng)) + 1e-4f;
    for (auto& v : D) v = fdist(rng);
    for (auto& v : Bias) v = has_bias ? fdist(rng) : 0.0f;

    // 1. Reference scalar GEMM (dequantized exact int8 weights)
    std::vector<uint16_t> C_ref((size_t)M * N, 0);
    for (int col = 0; col < N; ++col) {
        std::vector<int8_t> w_col((size_t)K);
        for (int kb = 0; kb < n_kb; ++kb) {
            uint16_t u4 = U[(size_t)kb * N + col];
            uint16_t u0 = (uint16_t)(( u4        & 0xFu) + 1u);
            uint16_t u1 = (uint16_t)(((u4 >>  4) & 0xFu) + 1u);
            uint16_t u2 = (uint16_t)(((u4 >>  8) & 0xFu) + 1u);
            uint16_t u3 = (uint16_t)(((u4 >> 12) & 0xFu) + 1u);
            std::array<int32_t, 8> b0, b1;
            if (is_xebit3) {
                b0 = unpack_x3_k32(W[(size_t)(kb * 6 + 0) * N + col], W[(size_t)(kb * 6 + 1) * N + col], W[(size_t)(kb * 6 + 2) * N + col], u0, u1);
                b1 = unpack_x3_k32(W[(size_t)(kb * 6 + 3) * N + col], W[(size_t)(kb * 6 + 4) * N + col], W[(size_t)(kb * 6 + 5) * N + col], u2, u3);
            } else {
                b0 = unpack_x4_k32(W[(size_t)(kb * 8 + 0) * N + col], W[(size_t)(kb * 8 + 1) * N + col],
                                   W[(size_t)(kb * 8 + 2) * N + col], W[(size_t)(kb * 8 + 3) * N + col], u0, u1);
                b1 = unpack_x4_k32(W[(size_t)(kb * 8 + 4) * N + col], W[(size_t)(kb * 8 + 5) * N + col],
                                   W[(size_t)(kb * 8 + 6) * N + col], W[(size_t)(kb * 8 + 7) * N + col], u2, u3);
            }
            std::memcpy(w_col.data() + (size_t)kb * 64,      b0.data(), 32);
            std::memcpy(w_col.data() + (size_t)kb * 64 + 32, b1.data(), 32);
        }
        const float dc = D[(size_t)col];
        const float bc = has_bias ? Bias[(size_t)col] : 0.0f;
        for (int row = 0; row < M; ++row) {
            int32_t s = 0;
            for (int k = 0; k < K; ++k) s += (int32_t)A[(size_t)row * K + k] * (int32_t)w_col[(size_t)k];
            C_ref[(size_t)row * N + col] = f32_to_bf16(std::fma((float)s, Sx[(size_t)row] * dc, bc));
        }
    }

    // 2. Emulate xebit3_dpas_m256_n256 / hf_dpas_m256_n256 (exact WG swizzle + OOB clamping + 2D block reads)
    const int m_tile = local_sz >> 1;
    const int gx_tot = (N + 255) / 256;
    const int gy_tot = (M + m_tile - 1) / m_tile;
    const int n_sg = local_sz >> 4;
    std::vector<uint16_t> C_emu((size_t)M * N, 0xBEEFu);

    auto read_x32 = [&](int kb, int row0, int8_t out_k0[32][32], int8_t out_k1[32][32]) {
        for (int r = 0; r < 32; ++r) {
            int gm = row0 + r;
            for (int k = 0; k < 32; ++k) {
                out_k0[r][k] = (gm < M && kb * 64 + k < K)      ? A[(size_t)gm * K + kb * 64 + k]      : 0;
                out_k1[r][k] = (gm < M && kb * 64 + 32 + k < K) ? A[(size_t)gm * K + kb * 64 + 32 + k] : 0;
            }
        }
    };
    auto read_w8 = [&](int col0, int row0, uint32_t out_w[16][8]) {
        for (int lane = 0; lane < 16; ++lane) {
            int c = col0 + lane;
            for (int r = 0; r < 8; ++r) {
                int gr = row0 + r;
                out_w[lane][r] = (c < N && gr < w_rows) ? W[(size_t)gr * N + c] : 0u;
            }
        }
    };

    for (int raw_gy = 0; raw_gy < gy_tot; ++raw_gy) {
        for (int raw_gx = 0; raw_gx < gx_tot; ++raw_gx) {
            const int lin_wg = raw_gy * gx_tot + raw_gx;
            const int panel_n = 8;
            const int wg_per_panel = panel_n * gy_tot;
            const int panel_id = lin_wg / wg_per_panel;
            const int rem = lin_wg - panel_id * wg_per_panel;
            const int first_nx = panel_id * panel_n;
            const int pn_w = std::min(panel_n, gx_tot - first_nx);
            const int wg_y = rem / pn_w;
            const int wg_x = first_nx + (rem - wg_y * pn_w);

            for (int sg = 0; sg < n_sg; ++sg) {
                const int rm0 = wg_y * m_tile + (sg >> 3) * 64;
                const int n0  = (wg_x * 8 + (sg & 7)) * 32;
                const int n1  = n0 + 16;
                if (n0 >= N || rm0 >= M) continue;
                const bool live1 = (n1 < N);
                const int n1_safe = live1 ? n1 : n0;

                int32_t c[8][16][8]{};
                int32_t d[8][16][8]{};
                for (int kb = 0; kb < n_kb; ++kb) {
                    int8_t x0_k0[32][32], x0_k1[32][32], x1_k0[32][32], x1_k1[32][32];
                    read_x32(kb, rm0,      x0_k0, x0_k1);
                    read_x32(kb, rm0 + 32, x1_k0, x1_k1);
                    uint32_t wc[16][8], wd[16][8];
                    const int w_stride = is_xebit3 ? 6 : 8;
                    read_w8(n0,      kb * w_stride, wc);
                    read_w8(n1_safe, kb * w_stride, wd);

                    std::array<int32_t, 8> b0c[16], b1c[16], b0d[16], b1d[16];
                    for (int lane = 0; lane < 16; ++lane) {
                        uint16_t ua = (n0 + lane < N) ? U[(size_t)kb * N + n0 + lane] : 0;
                        uint16_t ub = (n1 + lane < N) ? U[(size_t)kb * N + n1 + lane] : 0;
                        uint16_t ua0 = (uint16_t)((ua & 0xFu) + 1u), ua1 = (uint16_t)(((ua >> 4) & 0xFu) + 1u);
                        uint16_t ua2 = (uint16_t)(((ua >> 8) & 0xFu) + 1u), ua3 = (uint16_t)(((ua >> 12) & 0xFu) + 1u);
                        uint16_t ub0 = (uint16_t)((ub & 0xFu) + 1u), ub1 = (uint16_t)(((ub >> 4) & 0xFu) + 1u);
                        uint16_t ub2 = (uint16_t)(((ub >> 8) & 0xFu) + 1u), ub3 = (uint16_t)(((ub >> 12) & 0xFu) + 1u);
                        if (is_xebit3) {
                            b0c[lane] = unpack_x3_k32(wc[lane][0], wc[lane][1], wc[lane][2], ua0, ua1);
                            b1c[lane] = unpack_x3_k32(wc[lane][3], wc[lane][4], wc[lane][5], ua2, ua3);
                            b0d[lane] = unpack_x3_k32(wd[lane][0], wd[lane][1], wd[lane][2], ub0, ub1);
                            b1d[lane] = unpack_x3_k32(wd[lane][3], wd[lane][4], wd[lane][5], ub2, ub3);
                        } else {
                            b0c[lane] = unpack_x4_k32(wc[lane][0], wc[lane][1], wc[lane][2], wc[lane][3], ua0, ua1);
                            b1c[lane] = unpack_x4_k32(wc[lane][4], wc[lane][5], wc[lane][6], wc[lane][7], ua2, ua3);
                            b0d[lane] = unpack_x4_k32(wd[lane][0], wd[lane][1], wd[lane][2], wd[lane][3], ub0, ub1);
                            b1d[lane] = unpack_x4_k32(wd[lane][4], wd[lane][5], wd[lane][6], wd[lane][7], ub2, ub3);
                        }
                    }
                    for (int rb = 0; rb < 4; ++rb) {
                        dpas_i8_k32_sg(&x0_k0[rb * 8], b0c, c[rb]);
                        dpas_i8_k32_sg(&x0_k1[rb * 8], b1c, c[rb]);
                        dpas_i8_k32_sg(&x0_k0[rb * 8], b0d, d[rb]);
                        dpas_i8_k32_sg(&x0_k1[rb * 8], b1d, d[rb]);
                        dpas_i8_k32_sg(&x1_k0[rb * 8], b0c, c[rb + 4]);
                        dpas_i8_k32_sg(&x1_k1[rb * 8], b1c, c[rb + 4]);
                        dpas_i8_k32_sg(&x1_k0[rb * 8], b0d, d[rb + 4]);
                        dpas_i8_k32_sg(&x1_k1[rb * 8], b1d, d[rb + 4]);
                    }
                }
                for (int blk = 0; blk < 8; ++blk) {
                    int roff = blk * 8;
                    if (rm0 + roff >= M) continue;
                    for (int r = 0; r < 8; ++r) {
                        int gm = rm0 + roff + r;
                        if (gm >= M) continue;
                        float sx = Sx[(size_t)gm];
                        for (int lane = 0; lane < 16; ++lane) {
                            int col0 = n0 + lane, col1 = n1 + lane;
                            if (col0 < N) {
                                float bc0 = has_bias ? Bias[(size_t)col0] : 0.0f;
                                C_emu[(size_t)gm * N + col0] = f32_to_bf16(std::fma((float)c[blk][lane][r], sx * D[(size_t)col0], bc0));
                            }
                            if (live1 && col1 < N) {
                                float bc1 = has_bias ? Bias[(size_t)col1] : 0.0f;
                                C_emu[(size_t)gm * N + col1] = f32_to_bf16(std::fma((float)d[blk][lane][r], sx * D[(size_t)col1], bc1));
                            }
                        }
                    }
                }
            }
        }
    }
    check(C_ref == C_emu, "dpas_m256_n256 tile emulator 0-ULP bit-exact parity");
}

// =========================================================================
// Test 7: Load-time INT8 VNNI W8A16 lm_head + TP=2 vocab-sharded merge parity
// =========================================================================
void quant_pack_vnni_slice(const std::vector<uint16_t>& w_bf16, int K, int row_start, int row_len,
                           std::vector<uint32_t>& vnni, std::vector<float>& sc) {
    const int nb_tot = row_len >> 4;
    const int kb_tot = K >> 5;
    vnni.assign((size_t)nb_tot * kb_tot * 128, 0);
    sc.assign((size_t)row_len, 0.0f);
    std::vector<int8_t> qblk((size_t)16 * K);
    for (int nb = 0; nb < nb_tot; ++nb) {
        for (int c = 0; c < 16; ++c) {
            int r = nb * 16 + c;
            const uint16_t* row = w_bf16.data() + (size_t)(row_start + r) * K;
            float amax = 0.0f;
            for (int k = 0; k < K; ++k) amax = std::fmax(amax, std::fabs(bf16_to_f32(row[k])));
            float s = std::fmax(amax, 1e-12f) / 127.0f;
            float inv = 1.0f / s;
            sc[(size_t)r] = s;
            for (int k = 0; k < K; ++k) {
                int q = (int)std::lrintf(bf16_to_f32(row[k]) * inv);
                qblk[(size_t)c * K + k] = (int8_t)std::clamp(q, -127, 127);
            }
        }
        for (int kb = 0; kb < kb_tot; ++kb) {
            uint32_t* out = vnni.data() + ((size_t)nb * kb_tot + kb) * 128;
            for (int c = 0; c < 16; ++c) {
                const uint32_t* qr = reinterpret_cast<const uint32_t*>(qblk.data() + (size_t)c * K + kb * 32);
                for (int r = 0; r < 8; ++r) out[r * 16 + c] = qr[r];
            }
        }
    }
}

void emu_i8_lm_head_w8a16(const std::vector<uint16_t>& x_bf16, const std::vector<uint32_t>& vnni,
                          const std::vector<float>& sc, int M, int V, int H,
                          std::vector<float>& logits, std::vector<int>& out_tok, std::vector<float>& out_val) {
    logits.assign((size_t)M * V, 0.0f);
    out_tok.assign((size_t)M, 0);
    out_val.assign((size_t)M, -std::numeric_limits<float>::infinity());
    const int kb_tot = H >> 5;
    const int nb_tot = V >> 4;
    for (int m = 0; m < M; ++m) {
        float best_v = -std::numeric_limits<float>::infinity();
        int best_i = V;
        for (int nb = 0; nb < nb_tot; ++nb) {
            for (int lane = 0; lane < 16; ++lane) {
                int v = nb * 16 + lane;
                float acc = 0.0f;
                for (int kb = 0; kb < kb_tot; ++kb) {
                    const uint32_t* wt = vnni.data() + ((size_t)nb * kb_tot + kb) * 128;
                    int8_t w32[32];
                    for (int r = 0; r < 8; ++r) std::memcpy(w32 + r * 4, &wt[r * 16 + lane], 4);
                    for (int k = 0; k < 32; ++k) {
                        acc += bf16_to_f32(x_bf16[(size_t)m * H + kb * 32 + k]) * (float)w32[k];
                    }
                }
                float lg = acc * sc[(size_t)v];
                logits[(size_t)m * V + v] = lg;
                if (lg > best_v || (lg == best_v && v < best_i)) { best_v = lg; best_i = v; }
            }
        }
        out_tok[(size_t)m] = best_i;
        out_val[(size_t)m] = best_v;
    }
}

void test_int8_lm_head_and_tp2(std::mt19937& rng) {
    const int V = 1024, H = 256, M = 5;
    std::vector<uint16_t> w_bf16((size_t)V * H), x_bf16((size_t)M * H);
    for (auto& v : w_bf16) v = rand_bf16(rng, 1.0f);
    for (auto& v : x_bf16) v = rand_bf16(rng, 1.5f);
    // Force an exact tie between rank 0 (row 77) and rank 1 (row 77 + 512) on row 0
    std::memcpy(w_bf16.data() + (size_t)(512 + 77) * H, w_bf16.data() + (size_t)77 * H, (size_t)H * 2);

    // 1x GPU
    std::vector<uint32_t> v_full; std::vector<float> s_full;
    quant_pack_vnni_slice(w_bf16, H, 0, V, v_full, s_full);
    std::vector<float> lg_full, val_full; std::vector<int> tok_full;
    emu_i8_lm_head_w8a16(x_bf16, v_full, s_full, M, V, H, lg_full, tok_full, val_full);

    // M=1 vs M=5 invariance check
    std::vector<uint16_t> x_m1(x_bf16.begin(), x_bf16.begin() + H);
    std::vector<float> lg_m1, val_m1; std::vector<int> tok_m1;
    emu_i8_lm_head_w8a16(x_m1, v_full, s_full, 1, V, H, lg_m1, tok_m1, val_m1);
    check(tok_m1[0] == tok_full[0] && val_m1[0] == val_full[0], "INT8 lm_head M=1 vs M=5 bit-exact");

    // TP=2 vocab-sharded
    const int chunk_v = ((V + 1) / 2 + 127) & ~127;
    std::vector<float> lg_tp((size_t)M * V, 0.0f);
    std::vector<int> tok_tp((size_t)M, 0);
    std::vector<float> best_v((size_t)M, -std::numeric_limits<float>::infinity());
    for (int r = 0; r < 2; ++r) {
        int v0 = std::min(r * chunk_v, V);
        int vl = std::min(chunk_v, V - v0);
        std::vector<uint32_t> vr; std::vector<float> sr;
        quant_pack_vnni_slice(w_bf16, H, v0, vl, vr, sr);
        std::vector<float> lgr, valr; std::vector<int> tokr;
        emu_i8_lm_head_w8a16(x_bf16, vr, sr, M, vl, H, lgr, tokr, valr);
        for (int m = 0; m < M; ++m) {
            std::memcpy(lg_tp.data() + (size_t)m * V + v0, lgr.data() + (size_t)m * vl, (size_t)vl * sizeof(float));
            int gtok = v0 + tokr[(size_t)m];
            if (valr[(size_t)m] > best_v[(size_t)m] || (valr[(size_t)m] == best_v[(size_t)m] && gtok < tok_tp[(size_t)m])) {
                best_v[(size_t)m] = valr[(size_t)m];
                tok_tp[(size_t)m] = gtok;
            }
        }
    }
    check(lg_full == lg_tp, "TP=2 vocab-sharded INT8 lm_head logits bit-exact");
    check(tok_full == tok_tp, "TP=2 vocab-sharded INT8 lm_head argmax bit-exact");

    // Verify INT8 quantization accuracy vs BF16 reference (cosine similarity > 0.9995)
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int v = 0; v < V; ++v) {
        float ref = 0.0f;
        for (int k = 0; k < H; ++k) ref += bf16_to_f32(x_bf16[(size_t)k]) * bf16_to_f32(w_bf16[(size_t)v * H + k]);
        float got = lg_full[(size_t)v];
        dot += (double)ref * (double)got;
        na += (double)ref * (double)ref;
        nb += (double)got * (double)got;
    }
    double cos_sim = dot / std::sqrt(na * nb);
    check(cos_sim > 0.9995, "INT8 W8A16 lm_head cosine similarity > 0.9995");
    std::printf("[PASS] INT8 W8A16 lm_head + TP=2 vocab-sharded merge (0 ULP TP parity, cos=%.6f)\n", cos_sim);
}

} // namespace

int main() {
    std::mt19937 rng(20261208u);
    test_silu_and_attn_gate(rng);
    test_add_rmsnorm(rng);
    test_gdn_norm_gate(rng);
    test_fused_fwht128_actq(rng);
    test_swar_unpack_exhaustive(rng);
    test_dpas_m256_n256_tile_emu(rng, /*is_xebit3=*/true,  263, 528, 192, 512, true);
    test_dpas_m256_n256_tile_emu(rng, /*is_xebit3=*/true,  135, 272, 256, 256, false);
    test_dpas_m256_n256_tile_emu(rng, /*is_xebit3=*/false, 263, 528, 192, 512, true);
    test_dpas_m256_n256_tile_emu(rng, /*is_xebit3=*/false, 135, 272, 256, 256, false);
    std::printf("[PASS] xebit3_dpas_m256_n256 & hf_dpas_m256_n256 tile emulators (Local=512 & 256, odd N/16, K%%128==64, 0 ULP)\n");
    test_int8_lm_head_and_tp2(rng);
    std::printf("ALL QWEN3 PREFILL/DECODE KERNEL CPU PARITY TESTS PASSED!\n");
    return 0;
}
