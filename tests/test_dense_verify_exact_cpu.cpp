// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU bit-exact reference oracle for Dense 12B-33B speculative verify (Gemma-4 12B Dense & Qwen3.8-27B):
//   1. Single-pass register-cached fused_fwht{128,64}_actq16 vs 2-pass scalar reference (0-ULP bit-identical).
//   2. XeBit4 (hf_dpas_m{8,16,32}_{sk4,sk8_wgn1}, dump_i32=2) and XeBit3 (xebit3_dpas_m{8,16,32}_{sk4,sk8_wgn1}):
//      every row r in M=2..16 is 0-ULP bit-identical to M=1 serial, and sk8_wgn1 == sk4 == sequential K oracle.
//   3. lm_head_bf16_xmx_f32 row independence (M=1 vs M=2..8 bit-identical FP32 logits with softcap).
//   4. Policy & fail-closed Qwen3 quantization_config validation (actionable error when 'layout' is absent).
//
// Build & run:
//   g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -Isrc tests/test_dense_verify_exact_cpu.cpp -o /tmp/test_dense_verify_exact_cpu
//   /tmp/test_dense_verify_exact_cpu
#include "gemma4_xmx_policy.hpp"
#include "qwen3_hybrid_layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& msg) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", msg.c_str());
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

// Exact OpenCL fwht128_sg16 / fwht64_sg16 butterfly order (kernels/hf_int4_kernels.cl).
void fwht_sg16(float* blk, int B) {
    // Lane bits 0..3 -> xor 1, 2, 4, 8; j bits 4..5/6 -> stride 16, 32, 64.
    const int nj = B / 16;
    for (int d : {1, 2, 4, 8}) {
        for (int j = 0; j < nj; ++j) {
            for (int lane = 0; lane < 16; ++lane) {
                if ((lane & d) == 0) {
                    const int i0 = j * 16 + lane;
                    const int i1 = j * 16 + (lane ^ d);
                    const float a = blk[i0], b = blk[i1];
                    blk[i0] = a + b;
                    blk[i1] = a - b;
                }
            }
        }
    }
    for (int j = 0; j < nj; j += 2) {
        for (int lane = 0; lane < 16; ++lane) {
            const float a = blk[j * 16 + lane], b = blk[(j + 1) * 16 + lane];
            blk[j * 16 + lane] = a + b;
            blk[(j + 1) * 16 + lane] = a - b;
        }
    }
    if (B == 64) {
        const float inv_s = 0.125f;
        for (int j = 0; j < 2; ++j) {
            for (int lane = 0; lane < 16; ++lane) {
                const float a = blk[j * 16 + lane], b = blk[(j + 2) * 16 + lane];
                blk[j * 16 + lane] = (a + b) * inv_s;
                blk[(j + 2) * 16 + lane] = (a - b) * inv_s;
            }
        }
        return;
    }
    for (int j = 0; j < 8; j += 4) {
        for (int lane = 0; lane < 16; ++lane) {
            const float a0 = blk[j * 16 + lane], a1 = blk[(j + 1) * 16 + lane];
            const float b0 = blk[(j + 2) * 16 + lane], b1 = blk[(j + 3) * 16 + lane];
            blk[j * 16 + lane] = a0 + b0;
            blk[(j + 2) * 16 + lane] = a0 - b0;
            blk[(j + 1) * 16 + lane] = a1 + b1;
            blk[(j + 3) * 16 + lane] = a1 - b1;
        }
    }
    const float inv_s = 0.088388347648f;
    for (int j = 0; j < 4; ++j) {
        for (int lane = 0; lane < 16; ++lane) {
            const float a = blk[j * 16 + lane], b = blk[(j + 4) * 16 + lane];
            blk[j * 16 + lane] = (a + b) * inv_s;
            blk[(j + 4) * 16 + lane] = (a - b) * inv_s;
        }
    }
}

struct ActQ16Out {
    std::vector<int8_t> xi8; // [2*M, K]
    std::vector<float> sx;   // [M]
};

// Models both the legacy 2-pass scalar DEFINE_FWHT_ACTQ16 and the single-pass register-cached
// DEFINE_FWHT_ACTQ16 (FWHT_ACTQ_CACHED = 5 -> first 80 blocks cached, tail recomputed).
ActQ16Out run_fwht_actq16(const std::vector<uint16_t>& x_bf16, const std::vector<int8_t>& signs,
                          int M, int K, int had_block, bool single_pass_cached) {
    ActQ16Out out;
    out.xi8.assign(static_cast<size_t>(2 * M) * K, 0);
    out.sx.assign(static_cast<size_t>(M), 0.0f);
    const int nblocks = K / had_block;
    const int cached_limit = single_pass_cached ? std::min(nblocks, 16 * 5) : 0;

    for (int m = 0; m < M; ++m) {
        std::vector<float> cached(static_cast<size_t>(cached_limit) * had_block, 0.0f);
        float sg_max[16] = {};
        for (int sg = 0; sg < 16; ++sg) {
            float local_max = 0.0f;
            for (int blk = sg; blk < nblocks; blk += 16) {
                float v[128];
                const int base = blk * had_block;
                for (int i = 0; i < had_block; ++i) {
                    v[i] = bf16_to_f32(x_bf16[static_cast<size_t>(m) * K + base + i]) *
                           static_cast<float>(signs[base + i]);
                }
                fwht_sg16(v, had_block);
                for (int i = 0; i < had_block; ++i) local_max = std::fmax(local_max, std::fabs(v[i]));
                if (blk < cached_limit) {
                    std::memcpy(&cached[static_cast<size_t>(blk) * had_block], v, static_cast<size_t>(had_block) * 4);
                }
            }
            sg_max[sg] = local_max;
        }
        float rmax = 0.0f;
        for (int sg = 0; sg < 16; ++sg) rmax = std::fmax(rmax, sg_max[sg]);
        const float scale = (rmax > 1e-30f) ? (rmax / 32639.0f) : 0.0f;
        const float inv_scale = (rmax > 1e-30f) ? (32639.0f / rmax) : 0.0f;
        out.sx[m] = scale;

        for (int blk = 0; blk < nblocks; ++blk) {
            float v[128];
            const int base = blk * had_block;
            if (blk < cached_limit) {
                std::memcpy(v, &cached[static_cast<size_t>(blk) * had_block], static_cast<size_t>(had_block) * 4);
            } else {
                for (int i = 0; i < had_block; ++i) {
                    v[i] = bf16_to_f32(x_bf16[static_cast<size_t>(m) * K + base + i]) *
                           static_cast<float>(signs[base + i]);
                }
                fwht_sg16(v, had_block);
            }
            for (int i = 0; i < had_block; ++i) {
                const float r = std::nearbyint(v[i] * inv_scale);
                const int xq = static_cast<int>(std::clamp(r, -32639.0f, 32639.0f));
                const int hi = ((xq + 32896) >> 8) - 128;
                const int lo = xq - hi * 256;
                out.xi8[static_cast<size_t>(2 * m) * K + base + i] = static_cast<int8_t>(hi);
                out.xi8[static_cast<size_t>(2 * m + 1) * K + base + i] = static_cast<int8_t>(lo);
            }
        }
    }
    return out;
}

// Reference XeBit4 / XeBit3 small-M DPAS kernel (dump_i32 == 2) parameterized by (SG_M, K_SPLIT, WG_N, bits).
// Mirrors DEFINE_HF_DPAS_SMALLM_SLM (64-K step) and DEFINE_XEBIT3_DPAS_SMALLM_SLM (128-K step + odd 64-K tail).
std::vector<uint16_t> run_dpas_smallm_a16(
    const std::vector<int8_t>& a_i8,  // [2*M, K]
    const std::vector<int8_t>& w_s8,  // [K, N] unpacked signed int8 weights (q * u)
    const std::vector<float>& sx,     // [M]
    const std::vector<float>& d_row,  // [N]
    const std::vector<float>* bias,   // [N] or nullptr
    int M, int N, int K, int sg_m, int k_split, int wg_n, int bits
) {
    const int M2 = 2 * M;
    std::vector<uint16_t> out(static_cast<size_t>(M) * N, 0);
    const int gx_count = (N + wg_n * 16 - 1) / (wg_n * 16);
    const int gy_count = (M2 + sg_m - 1) / sg_m;

    for (int gy = 0; gy < gy_count; ++gy) {
        const int m0 = gy * sg_m;
        for (int gx = 0; gx < gx_count; ++gx) {
            for (int wn = 0; wn < wg_n; ++wn) {
                const int n0 = (gx * wg_n + wn) * 16;
                if (m0 >= M2 || n0 >= N) continue;

                std::vector<int32_t> slm(static_cast<size_t>(k_split) * sg_m * 16, 0);
                for (int ks = 0; ks < k_split; ++ks) {
                    if (bits == 4) {
                        const int n_kb = K >> 6;
                        for (int kb = ks; kb < n_kb; kb += k_split) {
                            const int k0 = kb * 64;
                            for (int r = 0; r < sg_m; ++r) {
                                const int gm = m0 + r;
                                if (gm >= M2) continue;
                                for (int lane = 0; lane < 16; ++lane) {
                                    const int col = n0 + lane;
                                    if (col >= N) continue;
                                    int32_t acc = slm[(static_cast<size_t>(ks) * sg_m + r) * 16 + lane];
                                    for (int kk = 0; kk < 64; ++kk) {
                                        acc += static_cast<int32_t>(a_i8[static_cast<size_t>(gm) * K + k0 + kk]) *
                                               static_cast<int32_t>(w_s8[static_cast<size_t>(k0 + kk) * N + col]);
                                    }
                                    slm[(static_cast<size_t>(ks) * sg_m + r) * 16 + lane] = acc;
                                }
                            }
                        }
                    } else {
                        const int n_k128 = K >> 7;
                        for (int blk = ks; blk < n_k128; blk += k_split) {
                            const int k0 = blk * 128;
                            for (int r = 0; r < sg_m; ++r) {
                                const int gm = m0 + r;
                                if (gm >= M2) continue;
                                for (int lane = 0; lane < 16; ++lane) {
                                    const int col = n0 + lane;
                                    if (col >= N) continue;
                                    int32_t acc = slm[(static_cast<size_t>(ks) * sg_m + r) * 16 + lane];
                                    for (int kk = 0; kk < 128; ++kk) {
                                        acc += static_cast<int32_t>(a_i8[static_cast<size_t>(gm) * K + k0 + kk]) *
                                               static_cast<int32_t>(w_s8[static_cast<size_t>(k0 + kk) * N + col]);
                                    }
                                    slm[(static_cast<size_t>(ks) * sg_m + r) * 16 + lane] = acc;
                                }
                            }
                        }
                        if (((K >> 6) & 1) != 0 && ks == 0) {
                            const int k0 = ((K >> 6) - 1) * 64;
                            for (int r = 0; r < sg_m; ++r) {
                                const int gm = m0 + r;
                                if (gm >= M2) continue;
                                for (int lane = 0; lane < 16; ++lane) {
                                    const int col = n0 + lane;
                                    if (col >= N) continue;
                                    int32_t acc = slm[(static_cast<size_t>(ks) * sg_m + r) * 16 + lane];
                                    for (int kk = 0; kk < 64; ++kk) {
                                        acc += static_cast<int32_t>(a_i8[static_cast<size_t>(gm) * K + k0 + kk]) *
                                               static_cast<int32_t>(w_s8[static_cast<size_t>(k0 + kk) * N + col]);
                                    }
                                    slm[(static_cast<size_t>(ks) * sg_m + r) * 16 + lane] = acc;
                                }
                            }
                        }
                    }
                }

                for (int lane = 0; lane < 16; ++lane) {
                    const int col = n0 + lane;
                    if (col >= N) continue;
                    const float dc = d_row[col];
                    const float bc = bias ? (*bias)[col] : -0.0f;
                    for (int i = 0; i < sg_m / 8; ++i) {
                        for (int r = 0; r < 4; ++r) {
                            const int orow = (m0 >> 1) + 4 * i + r;
                            if (orow >= M) continue;
                            int32_t s_hi = 0, s_lo = 0;
                            for (int k = 0; k < k_split; ++k) {
                                s_hi += slm[(static_cast<size_t>(k) * sg_m + 8 * i + 2 * r) * 16 + lane];
                                s_lo += slm[(static_cast<size_t>(k) * sg_m + 8 * i + 2 * r + 1) * 16 + lane];
                            }
                            const int64_t comb64 = (static_cast<int64_t>(s_hi) << 8) + static_cast<int64_t>(s_lo);
                            const float fv = std::fma(static_cast<float>(comb64), sx[orow] * dc, bc);
                            out[static_cast<size_t>(orow) * N + col] = f32_to_bf16(fv);
                        }
                    }
                }
            }
        }
    }
    return out;
}

// Reference lm_head_bf16_xmx_f32 (kernels/xe2_ops.cl:3286): fixed k0 += 32 order, per-row independent.
std::vector<float> run_lm_head_xmx(const std::vector<uint16_t>& A, const std::vector<uint16_t>& W,
                                   int M, int V, int K, float softcap) {
    std::vector<float> C(static_cast<size_t>(M) * V, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int v = 0; v < V; ++v) {
            float acc = 0.0f;
            for (int k0 = 0; k0 < K; k0 += 32) {
                float p0 = 0.0f, p1 = 0.0f;
                for (int kk = 0; kk < 16; ++kk) {
                    p0 += bf16_to_f32(W[static_cast<size_t>(v) * K + k0 + kk]) *
                          bf16_to_f32(A[static_cast<size_t>(m) * K + k0 + kk]);
                    p1 += bf16_to_f32(W[static_cast<size_t>(v) * K + k0 + 16 + kk]) *
                          bf16_to_f32(A[static_cast<size_t>(m) * K + k0 + 16 + kk]);
                }
                acc += p0;
                acc += p1;
            }
            if (softcap > 0.0f) acc = softcap * std::tanh(acc * (1.0f / softcap));
            C[static_cast<size_t>(m) * V + v] = acc;
        }
    }
    return C;
}

void test_fwht_actq16_single_pass_exact() {
    for (int had_block : {64, 128}) {
        const std::vector<int> ks = (had_block == 64)
            ? std::vector<int>{64, 192, 704, 5120, 6144}
            : std::vector<int>{128, 256, 3840, 5120, 10240, 15360};
        for (int K : ks) {
            std::mt19937 rng(static_cast<uint32_t>(K * 17 + had_block));
            std::normal_distribution<float> nd(0.0f, 3.0f);
            const int M = 4;
            std::vector<uint16_t> x(static_cast<size_t>(M) * K);
            std::vector<int8_t> signs(K);
            for (int k = 0; k < K; ++k) signs[k] = (rng() & 1u) ? 1 : -1;
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < K; ++k) {
                    float v = nd(rng);
                    if (m == 1) v = 0.0f;                                   // exact zero row
                    else if (m == 2) v = (k & 1) ? -0.0f : 1e-36f;          // signed zero + subnormal
                    else if (m == 3 && k == K - 1) v = 1e4f;                // large outlier in tail
                    x[static_cast<size_t>(m) * K + k] = f32_to_bf16(v);
                }
            }
            const auto ref = run_fwht_actq16(x, signs, M, K, had_block, /*single_pass_cached=*/false);
            const auto fast = run_fwht_actq16(x, signs, M, K, had_block, /*single_pass_cached=*/true);
            bool ok = (ref.xi8 == fast.xi8 && ref.sx.size() == fast.sx.size());
            for (size_t i = 0; ok && i < ref.sx.size(); ++i) {
                ok = (f32_bits(ref.sx[i]) == f32_bits(fast.sx[i]));
            }
            check(ok, "fused_fwht" + std::to_string(had_block) + "_actq16 single-pass cached == 2-pass scalar at K=" +
                          std::to_string(K));
        }
    }
}

void test_dpas_m1_vs_verify_and_sk8_exact() {
    struct Shape { int bits; int N; int K; };
    const std::vector<Shape> shapes = {
        {4, 16, 128},   // minimal aligned
        {4, 48, 512},   // odd 16-col N tail (N % 32 != 0), K_SPLIT=8 boundary
        {4, 80, 1024},  // odd 16-col N tail
        {4, 96, 3840},  // Gemma-4 H=3840 scale
        {3, 48, 192},   // XeBit3 odd-64 trailing block + odd 16-col N
        {3, 64, 704},   // XeBit3 odd-64 trailing block (Gemma-4/Qwen3 style)
        {3, 96, 1024},  // XeBit3 sk8_wgn1 boundary (128-K x 8)
        {3, 80, 1536},  // XeBit3 multi-iteration sk8_wgn1
    };

    for (uint32_t seed : {101u, 2026u, 99991u}) {
        std::mt19937 rng(seed);
        for (const auto& s : shapes) {
            const int M_max = 16;
            const int had_block = (s.K % 128 == 0) ? 128 : 64;
            std::normal_distribution<float> nd(0.0f, 1.5f);
            std::uniform_int_distribution<int> ud(1, 16);
            std::uniform_int_distribution<int> qd(s.bits == 3 ? -4 : -8, s.bits == 3 ? 3 : 7);

            std::vector<uint16_t> x_all(static_cast<size_t>(M_max) * s.K);
            for (auto& v : x_all) v = f32_to_bf16(nd(rng));
            std::vector<int8_t> signs(s.K);
            for (auto& sg : signs) sg = (rng() & 1u) ? 1 : -1;

            std::vector<int8_t> w_s8(static_cast<size_t>(s.K) * s.N);
            for (int kg = 0; kg < s.K; kg += 16) {
                for (int n = 0; n < s.N; ++n) {
                    const int u = ud(rng);
                    for (int i = 0; i < 16; ++i) {
                        w_s8[static_cast<size_t>(kg + i) * s.N + n] = static_cast<int8_t>(qd(rng) * u);
                    }
                }
            }
            std::vector<float> d_row(s.N), bias_vec(s.N);
            for (int n = 0; n < s.N; ++n) {
                d_row[n] = 0.002f * (1.0f + 0.1f * static_cast<float>(n % 7));
                bias_vec[n] = (seed & 1u) ? (0.01f * static_cast<float>((n % 5) - 2)) : 0.0f;
            }
            const std::vector<float>* bias_ptr = (seed & 1u) ? &bias_vec : nullptr;

            // Serial M=1 baseline using sk4 (m8_sk4) for every row r = 0..15 independently.
            std::vector<uint16_t> serial_m1(static_cast<size_t>(M_max) * s.N);
            for (int r = 0; r < M_max; ++r) {
                std::vector<uint16_t> x1(x_all.begin() + static_cast<ptrdiff_t>(r) * s.K,
                                         x_all.begin() + static_cast<ptrdiff_t>(r + 1) * s.K);
                const auto q1 = run_fwht_actq16(x1, signs, 1, s.K, had_block, true);
                const auto y1_sk4 = run_dpas_smallm_a16(q1.xi8, w_s8, q1.sx, d_row, bias_ptr,
                                                        1, s.N, s.K, 8, 4, 2, s.bits);
                const auto y1_sk8 = run_dpas_smallm_a16(q1.xi8, w_s8, q1.sx, d_row, bias_ptr,
                                                        1, s.N, s.K, 8, 8, 1, s.bits);
                const auto y1_seq = run_dpas_smallm_a16(q1.xi8, w_s8, q1.sx, d_row, bias_ptr,
                                                        1, s.N, s.K, 8, 1, 1, s.bits);
                if (y1_sk4 != y1_sk8 || y1_sk4 != y1_seq) {
                    check(false, "M=1 sk4/sk8/seq mismatch bits=" + std::to_string(s.bits) +
                                     " N=" + std::to_string(s.N) + " K=" + std::to_string(s.K));
                    return;
                }
                std::copy(y1_sk4.begin(), y1_sk4.end(), serial_m1.begin() + static_cast<ptrdiff_t>(r) * s.N);
            }

            // Verify batches M = 2..16 across both sk4 (WG_N=2) and sk8_wgn1 (WG_N=1) with matching tile height.
            bool all_m_exact = true;
            for (int M : {2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
                const int sg_m = (2 * M <= 8) ? 8 : ((2 * M <= 16) ? 16 : 32);
                std::vector<uint16_t> xm(x_all.begin(), x_all.begin() + static_cast<ptrdiff_t>(M) * s.K);
                const auto qm = run_fwht_actq16(xm, signs, M, s.K, had_block, true);
                const auto ym_sk4 = run_dpas_smallm_a16(qm.xi8, w_s8, qm.sx, d_row, bias_ptr,
                                                        M, s.N, s.K, sg_m, 4, 2, s.bits);
                const auto ym_sk8 = run_dpas_smallm_a16(qm.xi8, w_s8, qm.sx, d_row, bias_ptr,
                                                        M, s.N, s.K, sg_m, 8, 1, s.bits);
                for (int r = 0; r < M; ++r) {
                    for (int n = 0; n < s.N; ++n) {
                        const uint16_t ref = serial_m1[static_cast<size_t>(r) * s.N + n];
                        const uint16_t v4 = ym_sk4[static_cast<size_t>(r) * s.N + n];
                        const uint16_t v8 = ym_sk8[static_cast<size_t>(r) * s.N + n];
                        if (v4 != ref || v8 != ref) all_m_exact = false;
                    }
                }
            }
            check(all_m_exact, "XeBit" + std::to_string(s.bits) + " M=2..16 (sk4 & sk8_wgn1) == M=1 bit-exact (seed=" +
                                   std::to_string(seed) + " N=" + std::to_string(s.N) + " K=" + std::to_string(s.K) + ")");
        }
    }
}

void test_lm_head_xmx_row_invariance() {
    const int V = 160, K = 256;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> W(static_cast<size_t>(V) * K);
    std::vector<uint16_t> A(static_cast<size_t>(8) * K);
    for (auto& w : W) w = f32_to_bf16(nd(rng));
    for (auto& a : A) a = f32_to_bf16(nd(rng));

    for (float softcap : {0.0f, 30.0f}) {
        const auto y8 = run_lm_head_xmx(A, W, 8, V, K, softcap);
        bool exact = true;
        for (int r = 0; r < 8; ++r) {
            std::vector<uint16_t> a1(A.begin() + static_cast<ptrdiff_t>(r) * K,
                                     A.begin() + static_cast<ptrdiff_t>(r + 1) * K);
            const auto y1 = run_lm_head_xmx(a1, W, 1, V, K, softcap);
            for (int v = 0; v < V; ++v) {
                if (f32_bits(y1[v]) != f32_bits(y8[static_cast<size_t>(r) * V + v])) exact = false;
            }
        }
        check(exact, "lm_head_bf16_xmx_f32 M=8 == M=1 bit-exact (softcap=" + std::to_string(static_cast<int>(softcap)) + ")");
    }
}

bool throws_containing(const std::function<void()>& fn, const std::string& needle, const std::string& forbid = "") {
    try {
        fn();
        return false;
    } catch (const std::runtime_error& e) {
        const std::string s(e.what());
        const bool has = s.find(needle) != std::string::npos;
        const bool clean = forbid.empty() || s.find(forbid) == std::string::npos;
        return has && clean;
    }
}

void test_q3_quant_hygiene_and_sk8_policy() {
    using namespace xe2;
    // sk8_wgn1 dispatch for Qwen3.8-27B shapes (4-bit and 3-bit)
    check(q3_use_sk8_wgn1(5120, 6144, 4) && q3_use_sk8_wgn1(5120, 17408, 4) && q3_use_sk8_wgn1(96, 5120, 4),
          "Qwen3 XeBit4 narrow-N projections select sk8_wgn1");
    check(!q3_use_sk8_wgn1(16384, 5120, 4) && !q3_use_sk8_wgn1(34816, 5120, 4) && !q3_use_sk8_wgn1(5120, 256, 4),
          "Qwen3 XeBit4 wide-N or tiny-K projections stay on sk4");
    check(q3_use_sk8_wgn1(5120, 1024, 3) && q3_use_sk8_wgn1(5120, 17408, 3) && !q3_use_sk8_wgn1(5120, 768, 3),
          "Qwen3 XeBit3 sk8_wgn1 requires K >= 1024 (8 x 128-K blocks)");

    // Raw BF16 checkpoint (no quantization_config)
    check(throws_containing([] { (void)q3_validate_quant_config(JsonParser::parse("{}")); },
                            "Missing quantization_config", "JSON missing key"),
          "raw BF16 checkpoint gives actionable missing quantization_config error");

    // Upstream FP8 / AWQ / GPTQ checkpoint (quantization_config present, NO 'layout' key!)
    check(throws_containing(
              [] {
                  (void)q3_validate_quant_config(
                      JsonParser::parse(R"({"quantization_config":{"quant_method":"fp8","activation_scheme":"dynamic"}})"));
              },
              "missing required 'layout'", "JSON missing key"),
          "upstream FP8 checkpoint without 'layout' fails closed with actionable message (never raw JSON missing key)");
    check(throws_containing(
              [] {
                  (void)q3_validate_quant_config(
                      JsonParser::parse(R"({"quantization_config":{"quant_method":"awq","bits":4,"group_size":128}})"));
              },
              "quant_method='awq'", "JSON missing key"),
          "upstream AWQ checkpoint without 'layout' names quant_method cleanly");

    // Missing group_size / rotation
    check(throws_containing(
              [] {
                  (void)q3_validate_quant_config(JsonParser::parse(
                      R"({"quantization_config":{"quant_method":"xebit4","layout":"xe2_dpas_native_v1"}})"));
              },
              "group_size", "JSON missing key"),
          "missing group_size gives clean error");
    check(throws_containing(
              [] {
                  (void)q3_validate_quant_config(JsonParser::parse(
                      R"({"quantization_config":{"quant_method":"xebit4","layout":"xe2_dpas_native_v1","group_size":16}})"));
              },
              "Missing rotation", "JSON missing key"),
          "missing rotation gives clean error");

    // Valid XeBit4, XeBit3, XeBitMixed headers
    const auto h4 = q3_validate_quant_config(JsonParser::parse(
        R"({"quantization_config":{"quant_method":"xebit4","layout":"xe2_dpas_native_v1","group_size":16,"rotation":"Had128NoPerm","had_seed":101}})"));
    check(h4.default_bits == 4 && h4.xebit_tier == "XeBit4" && h4.had_seed == 101, "valid XeBit4 config parses");
    const auto h3 = q3_validate_quant_config(JsonParser::parse(
        R"({"quantization_config":{"quant_method":"xebit3","layout":"xebit3_g16_v1","group_size":16,"rotation":"HadAutoNoPerm","sign_sha256_by_k":{},"xebit_tier":"XeBit3"}})"));
    check(h3.default_bits == 3 && h3.require_sign_sha && h3.xebit_tier == "XeBit3", "valid XeBit3 config parses");
    const auto hm = q3_validate_quant_config(JsonParser::parse(
        R"({"quantization_config":{"quant_method":"xebit","layout":"xebit_mixed_v1","group_size":16,"rotation":"HadAutoNoPerm","sign_sha256_by_k":{},"xebit_tier":"XeBit3.6m"}})"));
    check(hm.default_bits == 0 && hm.require_sign_sha && hm.xebit_tier == "XeBit3.6m", "valid XeBit3.6m config parses");
}

} // namespace

int main() {
    test_fwht_actq16_single_pass_exact();
    test_dpas_m1_vs_verify_and_sk8_exact();
    test_lm_head_xmx_row_invariance();
    test_q3_quant_hygiene_and_sk8_policy();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
