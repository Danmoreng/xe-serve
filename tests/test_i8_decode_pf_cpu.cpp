// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU sub-group emulator for the decode kernels of the Track-3 decode work:
//   - qwen4_i8_row_decode_pf (KS = 1/2/4/8, any L1 prefetch depth) against qwen4_i8_row_decode_nosplit and
//     qwen4_i8_row_decode, and M = 1 against M = 2..16;
//   - qwen4_hc_up_w8a16_dec_fast_sk4_m8 (SLM block layout) against qwen4_hc_down_sk4_reduce +
//     qwen4_hc_up_w8a16_dec_fast (M = 2..8) and against qwen4_hc_up_w8a16_dec_fast_sk4_m1 (row 0);
//   - i8tiers::i8_dec_pf_ks, the host K-split choice (depends on N and K only);
//   - the L1 prefetch schedule of qwen4_i8_row_decode_pf (every step after the first two exactly once);
//   - the P2P row-parallel all-reduce protocol of qwen4_tp_ar_small_rows_bf16 (2 ranks x M WGs as threads,
//     interleaved with the single-WG qwen4_tp_ar_small_bf16 on the same epoch sequence).
//
// DPAS is modelled as one deterministic FP32 add chain per row (acc, then k = 0..15). Each emulated kernel
// mirrors its OpenCL source literally: per-SG loops, register pipeline (which step's data is consumed),
// K-split, SLM layout and SLM reduction order. Equal outputs therefore mean the kernels issue the same
// chains in the same order. The emulator cannot prove the hardware premise this repo already relies on:
// row r of a dpas.8x8 equals a dpas.8x1 on row r alone.
//
// Build from repository root:
//   g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -pthread -Isrc tests/test_i8_decode_pf_cpu.cpp -o /tmp/test_i8_decode_pf_cpu
// Run:
//   /tmp/test_i8_decode_pf_cpu
#include "qwen4_i8_tiers.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

uint16_t f2bf(float f) {  // q4t_f32_to_bf16 / f32_to_bf16: RNE, no NaN special case
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// One DPAS row: c + sum_k a[k] * b[k] as a fixed FP32 chain. a is BF16, b is INT8, so every product is exact.
float dpas_row(float c, const float* a, const float* b) {
    float s = c;
    for (int k = 0; k < 16; ++k) s = s + a[k] * b[k];
    return s;
}

// pack_i8_to_vnni (src/qwen4_model.cpp): [N, K] INT8 -> [N/16, K/32, 8, 16] uint32.
std::vector<uint32_t> pack_vnni(const std::vector<int8_t>& w, int N, int K) {
    const int nb_tot = N >> 4, kb_tot = K >> 5;
    std::vector<uint32_t> dst((size_t)nb_tot * kb_tot * 128);
    for (int nb = 0; nb < nb_tot; ++nb)
        for (int kb = 0; kb < kb_tot; ++kb) {
            uint32_t* out = dst.data() + ((size_t)nb * kb_tot + kb) * 128;
            for (int c = 0; c < 16; ++c)
                for (int r = 0; r < 8; ++r) {
                    uint32_t v;
                    std::memcpy(&v, w.data() + (size_t)(nb * 16 + c) * K + kb * 32 + 4 * r, 4);
                    out[r * 16 + c] = v;
                }
        }
    return dst;
}

// intel_sub_group_block_read8 on one 512-byte tile: lane l gets tile[j * 16 + l], j = 0..7.
// q4t_i8x16_to_bf16(half ? .hi : .lo) -> DPAS B column l, k = 0..15 (int k = 4 * j + byte).
void tile_b(const uint32_t* tile, int lane, int half, float b[16]) {
    for (int j = 0; j < 4; ++j) {
        const uint32_t w = tile[(half * 4 + j) * 16 + lane];
        for (int byte = 0; byte < 4; ++byte) b[4 * j + byte] = (float)(int8_t)((w >> (8 * byte)) & 0xFFu);
    }
}

struct Dense {
    int N = 0, K = 0;
    std::vector<uint32_t> w;   // VNNI
    std::vector<float> sc;     // [N]
    const uint32_t* tile(int nb, int kb) const { return w.data() + ((size_t)nb * (K >> 5) + kb) * 128; }
};

Dense make_dense(int N, int K, std::mt19937& rng) {
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> s(0.001f, 0.02f);
    std::vector<int8_t> w((size_t)N * K);
    for (auto& v : w) v = (int8_t)q(rng);
    Dense d;
    d.N = N;
    d.K = K;
    d.w = pack_vnni(w, N, K);
    d.sc.resize(N);
    for (auto& v : d.sc) v = s(rng);
    return d;
}

// Activations with a wide exponent range (2^-20 .. 2^20): FP32 partial sums then round at every step,
// so a different add order changes the BF16 output and the equality checks below have teeth.
std::vector<uint16_t> make_x(int M, int K, std::mt19937& rng) {
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::uniform_int_distribution<int> e(-20, 20);
    std::vector<uint16_t> x((size_t)M * K);
    for (auto& v : x) v = f2bf(std::ldexp(n(rng), e(rng)));
    return x;
}

// A row slice through the 2D block read with surface height M: rows >= M read as 0.
void a_row(const std::vector<uint16_t>& X, int M, int K, int row, int k0, float a[16]) {
    for (int k = 0; k < 16; ++k) a[k] = (row < M) ? bf2f(X[(size_t)row * K + k0 + k]) : 0.0f;
}

// ---------------- qwen4_i8_row_decode (DEFINE_Q4T_I8_DECODE, GROUPED = 0) ----------------
std::vector<float> emu_row_decode(const std::vector<uint16_t>& X, const Dense& W, int M) {
    const int N = W.N, K = W.K, t_tot = K >> 6;
    std::vector<float> Y((size_t)M * N, NAN);
    for (int gy = 0; gy < (M + 7) / 8; ++gy)
        for (int nb = 0; nb < N / 16; ++nb) {
            const int row0 = gy * 8, nact = std::min(8, M - row0);
            float slm[8][8][16] = {};
            for (int sg = 0; sg < 8; ++sg)
                for (int lane = 0; lane < 16; ++lane) {
                    float acc[8] = {};
                    for (int t = sg; t < t_tot; t += 8) {
                        float b[4][16];
                        tile_b(W.tile(nb, 2 * t), lane, 0, b[0]);
                        tile_b(W.tile(nb, 2 * t), lane, 1, b[1]);
                        tile_b(W.tile(nb, 2 * t + 1), lane, 0, b[2]);
                        tile_b(W.tile(nb, 2 * t + 1), lane, 1, b[3]);
                        const int rows = (nact == 1) ? 1 : 8;
                        for (int r = 0; r < rows; ++r) {
                            float c = acc[r];
                            for (int j = 0; j < 4; ++j) {
                                float a[16];
                                a_row(X, M, K, row0 + r, 64 * t + 16 * j, a);
                                c = dpas_row(c, a, b[j]);
                            }
                            acc[r] = c;
                        }
                    }
                    for (int r = 0; r < 8; ++r) slm[sg][r][lane] = acc[r];
                }
            for (int lane = 0; lane < 16; ++lane) {
                const int col = nb * 16 + lane;
                for (int r = 0; r < nact; ++r) {
                    float sum = slm[0][r][lane] + slm[1][r][lane] + slm[2][r][lane] + slm[3][r][lane]
                              + slm[4][r][lane] + slm[5][r][lane] + slm[6][r][lane] + slm[7][r][lane];
                    sum *= W.sc[col];
                    Y[(size_t)(row0 + r) * N + col] = sum;
                }
            }
        }
    return Y;
}

// ---------------- qwen4_i8_row_decode_nosplit ----------------
std::vector<float> emu_nosplit(const std::vector<uint16_t>& X, const Dense& W, int M) {
    const int N = W.N, K = W.K, kb_tot = K >> 5;
    std::vector<float> Y((size_t)M * N, NAN);
    for (int gy = 0; gy < (M + 7) / 8; ++gy)
        for (int nb = 0; nb < N / 16; ++nb) {
            const int row0 = gy * 8, nact = std::min(8, M - row0);
            for (int lane = 0; lane < 16; ++lane) {
                const int col = nb * 16 + lane;
                const int rows = (nact == 1) ? 1 : 8;
                for (int r = 0; r < rows; ++r) {
                    float acc = 0.0f;
                    for (int kb = 0; kb < kb_tot; ++kb) {
                        float a[16], b[16];
                        a_row(X, M, K, row0 + r, kb * 32, a);
                        tile_b(W.tile(nb, kb), lane, 0, b);
                        acc = dpas_row(acc, a, b);
                        a_row(X, M, K, row0 + r, kb * 32 + 16, a);
                        tile_b(W.tile(nb, kb), lane, 1, b);
                        acc = dpas_row(acc, a, b);
                    }
                    if (r < nact) Y[(size_t)(row0 + r) * N + col] = acc * W.sc[col];
                }
            }
        }
    return Y;
}

// ---------------- qwen4_i8_row_decode_pf (literal transcription, incl. the register pipeline) ----------------
std::vector<float> emu_pf(const std::vector<uint16_t>& X, const Dense& W, int M, int KS) {
    const int N = W.N, K = W.K, t_tot = K >> 6;
    const int nbw = 8 / KS, cols = 16 * nbw;
    std::vector<float> Y((size_t)M * N, NAN);
    for (int gy = 0; gy < (M + 7) / 8; ++gy)
        for (int gx = 0; gx < (N + cols - 1) / cols; ++gx) {
            const int row0 = gy * 8, nact = std::min(8, M - row0);
            if (nact <= 0) continue;
            float slm[8][8][16];
            for (auto& a : slm) for (auto& b : a) for (auto& c : b) c = NAN;   // unwritten reads poison the sum
            float out1[8][16];                                                // KS == 1 per-SG results
            float outm[8][8][16];
            bool live_sg[8];
            for (int sg = 0; sg < 8; ++sg) {
                const int nbi = sg / KS, s = sg - nbi * KS, nb = gx * nbw + nbi;
                const bool live = nb * 16 < N, run = live && s < t_tot;
                live_sg[sg] = live;
                for (int lane = 0; lane < 16; ++lane) {
                    const int rows = (nact == 1) ? 1 : 8;
                    float acc[8] = {};
                    if (run) {
                        int t = s;
                        int cur = t;                         // step whose X / W registers are live
                        for (; t < t_tot; t += KS) {
                            const int tn = std::min(t + KS, t_tot - 1);
                            const int nxt = tn;              // loaded before the DPAS chain of `cur`
                            float b[4][16];
                            tile_b(W.tile(nb, 2 * cur), lane, 0, b[0]);
                            tile_b(W.tile(nb, 2 * cur), lane, 1, b[1]);
                            tile_b(W.tile(nb, 2 * cur + 1), lane, 0, b[2]);
                            tile_b(W.tile(nb, 2 * cur + 1), lane, 1, b[3]);
                            // M = 1: x comes from the register pipeline (step cur); M > 1: X is read at step t.
                            const int xstep = (nact == 1) ? cur : t;
                            for (int r = 0; r < rows; ++r)
                                for (int j = 0; j < 4; ++j) {
                                    float a[16];
                                    a_row(X, M, K, row0 + r, 64 * xstep + 16 * j, a);
                                    acc[r] = dpas_row(acc[r], a, b[j]);
                                }
                            cur = nxt;
                        }
                    }
                    if (nact == 1) {
                        out1[sg][lane] = acc[0];
                        if (KS > 1) slm[sg][0][lane] = acc[0];
                    } else {
                        for (int r = 0; r < 8; ++r) outm[sg][r][lane] = acc[r];
                        if (KS > 1) for (int r = 0; r < 8; ++r) slm[sg][r][lane] = acc[r];
                    }
                }
            }
            // barrier; epilogue
            for (int sg = 0; sg < 8; ++sg) {
                const int nbi = sg / KS, s = sg - nbi * KS, nb = gx * nbw + nbi;
                if (!live_sg[sg]) continue;
                for (int lane = 0; lane < 16; ++lane) {
                    const int col = nb * 16 + lane;
                    if (KS == 1) {
                        for (int r = 0; r < nact; ++r) {
                            const float v = (nact == 1) ? out1[sg][lane] : outm[sg][r][lane];
                            Y[(size_t)(row0 + r) * N + col] = v * W.sc[col];
                        }
                        continue;
                    }
                    if (s != 0) continue;
                    const int b = nbi * KS;
                    for (int r = 0; r < nact; ++r) {
                        float sum = slm[b][r][lane];
                        for (int i = 1; i < KS; ++i) sum += slm[b + i][r][lane];
                        Y[(size_t)(row0 + r) * N + col] = sum * W.sc[col];
                    }
                }
            }
        }
    return Y;
}

// The emulators return the FP32 value each kernel hands to its final BF16 round. Bit-equal FP32 implies
// bit-equal BF16 output, and FP32 shows add-order changes that the 8-bit BF16 mantissa would mostly hide.
bool same_bits(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub && !std::isnan(a);   // NaN marks an output the kernel never wrote
}

bool same_bits(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!same_bits(a[i], b[i])) return false;
    return true;
}

struct Diff {
    int bits = 0;    // FP32 bit differences (or unwritten outputs)
    int value = 0;   // differences that are not +0 vs -0
};

Diff diff(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!same_bits(a[i], b[i])) {
            ++d.bits;
            if (!(a[i] == b[i])) ++d.value;
        }
    }
    return d;
}

// Row r of a batched run equals the M = 1 run on row r alone, for every r.
template <typename F>
bool m_invariant(F&& kernel, const std::vector<uint16_t>& X, int M, int K, int N) {
    const auto Yb = kernel(X, M);
    for (int r = 0; r < M; ++r) {
        std::vector<uint16_t> xr(X.begin() + (size_t)r * K, X.begin() + (size_t)(r + 1) * K);
        const auto y1 = kernel(xr, 1);
        if (!same_bits(y1.data(), Yb.data() + (size_t)r * N, (size_t)N)) return false;
    }
    return true;
}

void test_dense_decode() {
    std::mt19937 rng(20261208);
    struct Shape { int N, K; };
    // K = 2048 / 4096 / 512 / 256 / 384 cover t_tot = 32, 64, 8, 4, 6; N = 96 leaves dead SGs for KS = 1 and 2.
    const Shape shapes[] = {{96, 2048}, {64, 4096}, {64, 512}, {96, 256}, {64, 384}};
    for (const Shape sh : shapes) {
        const Dense W = make_dense(sh.N, sh.K, rng);
        for (int M : {1, 2, 3, 5, 8, 9, 12, 16}) {
            const auto X = make_x(M, sh.K, rng);
            const std::string tag = " N=" + std::to_string(sh.N) + " K=" + std::to_string(sh.K) + " M=" + std::to_string(M);
            const auto y_ns  = emu_nosplit(X, W, M);
            const auto y_rd  = emu_row_decode(X, W, M);
            const auto y_ks1 = emu_pf(X, W, M, 1);
            check(diff(y_ks1, y_ns).bits == 0, "pf KS=1 == nosplit (bit-exact)" + tag);
            if (sh.K / 64 >= 8) {
                const auto y_ks8 = emu_pf(X, W, M, 8);
                check(diff(y_ks8, y_rd).bits == 0, "pf KS=8 == row_decode (bit-exact)" + tag);
            }
            if (sh.K / 64 == 4) {
                const auto y_ks4 = emu_pf(X, W, M, 4);
                check(diff(y_ks4, y_rd).value == 0, "pf KS=4 == row_decode up to the sign of zero at K/64 = 4" + tag);
            }
            for (int ks : {1, 2, 4, 8}) {
                if (ks > 1 && sh.K / 64 < ks) continue;   // the host never picks KS > K / 64
                auto run = [&](const std::vector<uint16_t>& x, int m) { return emu_pf(x, W, m, ks); };
                check(m_invariant(run, X, M, sh.K, sh.N), "pf KS=" + std::to_string(ks) + " M-invariant" + tag);
            }
            auto ns = [&](const std::vector<uint16_t>& x, int m) { return emu_nosplit(x, W, m); };
            check(m_invariant(ns, X, M, sh.K, sh.N), "nosplit M-invariant" + tag);
        }
    }
    // Teeth: a different K-split tree must change some outputs, otherwise the checks above prove nothing.
    {
        const Dense W = make_dense(64, 2048, rng);
        const auto X = make_x(8, 2048, rng);
        check(diff(emu_pf(X, W, 8, 2), emu_row_decode(X, W, 8)).value > 0, "teeth: KS=2 differs from row_decode");
        check(diff(emu_pf(X, W, 8, 8), emu_nosplit(X, W, 8)).value > 0, "teeth: KS=8 differs from nosplit");
    }
}

// ---------------- prefetch schedule of qwen4_i8_row_decode_pf ----------------
void test_prefetch_schedule() {
    bool ok = true;
    for (int t_tot : {2, 4, 6, 8, 32, 64})
        for (int KS : {1, 2, 4, 8})
            for (int PD = 0; PD <= 8; ++PD)
                for (int s = 0; s < KS && s < t_tot; ++s) {
                    std::multiset<int> got;
                    for (int i = 2; i <= PD; ++i) if (s + i * KS < t_tot) got.insert(s + i * KS);   // prologue
                    const int lead = (PD + 1) * KS;
                    for (int t = s; t < t_tot; t += KS) if (PD > 0 && t + lead < t_tot) got.insert(t + lead);
                    std::multiset<int> want;
                    if (PD > 0) for (int t = s + 2 * KS; t < t_tot; t += KS) want.insert(t);
                    if (got != want) {
                        ok = false;
                        std::printf("  prefetch mismatch t_tot=%d KS=%d PD=%d s=%d\n", t_tot, KS, PD, s);
                    }
                }
    check(ok, "prefetch: every step after the first two of an SG's walk is prefetched exactly once (PD > 0), none for PD = 0");
}

// ---------------- host K-split choice ----------------
void test_dispatch_ks() {
    using xe2::i8tiers::i8_dec_pf_ks;
    // Qwen4-35B-A3B decode projections, TP = 1 and TP = 2 (N, K) -> KS with the defaults (ks_narrow = 8).
    struct Case { int N, K, ks; const char* what; };
    const Case cases[] = {
        {12288, 2048, 1, "TP1 in_proj_qkvz"}, {9216, 2048, 1, "TP1 qkv_gate"},
        {1024, 2048, 8, "TP1 sh_gate_up"},    {2048, 512, 8, "TP1 sh_down"},
        {2048, 4096, 8, "TP1 o_proj"},
        {6144, 2048, 1, "TP2 in_proj_qkvz"},  {4608, 2048, 1, "TP2 qkv_gate"},
        {512, 2048, 8, "TP2 sh_gate_up"},     {2048, 256, 4, "TP2 sh_down"},
        {2048, 2048, 8, "TP2 o_proj"},
    };
    for (const Case& c : cases) {
        check(i8_dec_pf_ks(c.N, c.K, 8, true) == c.ks, std::string("dispatch KS ") + c.what);
    }
    check(i8_dec_pf_ks(6144, 2048, 8, false) == 8, "dispatch: XE_NO_I8_FAST_DEC sends wide N to KS=8");
    check(i8_dec_pf_ks(2048, 2048, 4, true) == 4, "dispatch: XE_I8_DEC_KS=4");
    check(i8_dec_pf_ks(2048, 2048, 2, true) == 2, "dispatch: XE_I8_DEC_KS=2");
    check(i8_dec_pf_ks(2048, 128, 8, true) == 2, "dispatch: K=128 -> KS=2");
}

// ---------------- HC up kernels (decode, M <= 8) ----------------
struct Hc {
    int H = 0, K_lr = 0;
    std::vector<float> dn_part;   // [4, 8, K_lr]
    std::vector<float> dn_sc;     // [K_lr]
    Dense up;                     // [4H, K_lr]
    std::vector<uint16_t> hn;     // [8, 4H]
};

Hc make_hc(int H, int K_lr, std::mt19937& rng) {
    std::normal_distribution<float> n(0.0f, 40.0f);
    Hc h;
    h.H = H;
    h.K_lr = K_lr;
    h.dn_part.resize((size_t)4 * 8 * K_lr);
    for (auto& v : h.dn_part) v = n(rng);
    h.dn_sc.resize(K_lr);
    std::uniform_real_distribution<float> s(0.001f, 0.02f);
    for (auto& v : h.dn_sc) v = s(rng);
    h.up = make_dense(4 * H, K_lr, rng);
    h.hn.resize((size_t)8 * 4 * H);
    std::normal_distribution<float> hv(0.0f, 1.0f);
    for (auto& v : h.hn) v = f2bf(hv(rng));
    return h;
}

uint16_t sk4_silu(const Hc& h, int r, int k) {   // qwen4_hc_down_sk4_reduce element
    const float sc = h.dn_sc[k] * 0.25f;
    float sum = h.dn_part[((size_t)0 * 8 + r) * h.K_lr + k];
    sum += h.dn_part[((size_t)1 * 8 + r) * h.K_lr + k];
    sum += h.dn_part[((size_t)2 * 8 + r) * h.K_lr + k];
    sum += h.dn_part[((size_t)3 * 8 + r) * h.K_lr + k];
    const float x = sum * sc;
    return f2bf(x / (1.0f + std::exp(-x)));
}

// Shared tail of the up kernels: sigmoid gate, 4-stream mix in order 0..3, x 0.25, BF16.
// a_of(r, k) returns the BF16 A operand value of row r (0 for rows >= M).
template <typename AOf>
std::vector<float> emu_hc_up(const Hc& h, int M, AOf&& a_of, bool m1_form) {
    const int H = h.H, nkb = h.K_lr >> 5, h16 = H >> 4;
    std::vector<float> out((size_t)M * H, NAN);
    for (int wg = 0; wg < H / 32; ++wg) {
        float mix[2][4][8][16];
        for (int sg = 0; sg < 8; ++sg) {
            const int sn = sg >> 2, s = sg & 3, nb_h = wg * 2 + sn, nb = s * h16 + nb_h;
            for (int lane = 0; lane < 16; ++lane) {
                const int d = nb_h * 16 + lane, col_s = s * H + d;
                const int rows = m1_form ? 1 : 8;
                for (int r = 0; r < rows; ++r) {
                    float acc = 0.0f;
                    for (int kb = 0; kb < nkb; ++kb) {
                        float a[16], b[16];
                        for (int k = 0; k < 16; ++k) a[k] = a_of(r, kb * 32 + k);
                        tile_b(h.up.tile(nb, kb), lane, 0, b);
                        acc = dpas_row(acc, a, b);
                        for (int k = 0; k < 16; ++k) a[k] = a_of(r, kb * 32 + 16 + k);
                        tile_b(h.up.tile(nb, kb), lane, 1, b);
                        acc = dpas_row(acc, a, b);
                    }
                    float val = 0.0f;
                    if (r < M) {
                        const float u = acc * h.up.sc[col_s];
                        const float g = 1.0f / (1.0f + std::exp(-u));
                        val = g * bf2f(h.hn[(size_t)r * 4 * H + col_s]);
                    }
                    mix[sn][s][r][lane] = val;
                }
            }
        }
        for (int sn = 0; sn < 2; ++sn)
            for (int lane = 0; lane < 16; ++lane) {
                const int d = (wg * 2 + sn) * 16 + lane;
                for (int r = 0; r < M; ++r) {
                    float tot = mix[sn][0][r][lane];
                    tot += mix[sn][1][r][lane];
                    tot += mix[sn][2][r][lane];
                    tot += mix[sn][3][r][lane];
                    out[(size_t)r * H + d] = tot * 0.25f;
                }
            }
    }
    return out;
}

// sk4_reduce -> Y_lr in global memory, then qwen4_hc_up_w8a16_dec_fast (M > 1 form, 2D reads, rows >= M = 0).
std::vector<float> emu_reduce_then_fast(const Hc& h, int M) {
    std::vector<uint16_t> ylr((size_t)M * h.K_lr);
    for (int r = 0; r < M; ++r)
        for (int k = 0; k < h.K_lr; ++k) ylr[(size_t)r * h.K_lr + k] = sk4_silu(h, r, k);
    return emu_hc_up(h, M, [&](int r, int k) { return r < M ? bf2f(ylr[(size_t)r * h.K_lr + k]) : 0.0f; }, false);
}

// qwen4_hc_up_w8a16_dec_fast_sk4_m1: A_slm[k] from row 0, dpas.8x1.
std::vector<float> emu_sk4_m1(const Hc& h) {
    std::vector<uint16_t> a_slm(h.K_lr);
    for (int base = 0; base < 128 * 2; base += 2)                  // lid * 2, step 256 (all lids)
        for (int b = base; b < h.K_lr; b += 256) {
            a_slm[b + 0] = sk4_silu(h, 0, b + 0);
            a_slm[b + 1] = sk4_silu(h, 0, b + 1);
        }
    return emu_hc_up(h, 1, [&](int, int k) { return bf2f(a_slm[k]); }, true);
}

// qwen4_hc_up_w8a16_dec_fast_sk4_m8: reduction loop writes A_blk[k / 16][r][k % 16], block_read_us8 reads it.
std::vector<float> emu_sk4_m8(const Hc& h, int M, bool* idx_ok) {
    std::vector<uint16_t> a_blk(20 * 128, 0xBEEFu);
    std::vector<int> written(20 * 128, 0);
    for (int lid = 0; lid < 128; ++lid)
        for (int i = lid * 2; i < 8 * h.K_lr; i += 256) {
            const int r = i / h.K_lr, k = i - r * h.K_lr;
            uint16_t y0 = 0, y1 = 0;
            if (r < M) {
                y0 = sk4_silu(h, r, k);
                y1 = sk4_silu(h, r, k + 1);
            }
            const int idx = (k >> 4) * 128 + r * 16 + (k & 15);
            if (idx < 0 || idx + 1 >= (int)a_blk.size()) { *idx_ok = false; continue; }
            a_blk[idx] = y0;
            a_blk[idx + 1] = y1;
            ++written[idx];
            ++written[idx + 1];
        }
    const int used = (h.K_lr / 16) * 128;
    for (int i = 0; i < used; ++i) if (written[i] != 1) *idx_ok = false;   // each A element written exactly once
    // block_read_us8(A_blk + kb * 256 [+ 128]): lane l, component j = A_blk[base + 16 j + l] -> row j, k = l.
    auto a_of = [&](int r, int k) {
        const int kb = k >> 5, half = (k >> 4) & 1, l = k & 15;
        return bf2f(a_blk[(size_t)kb * 256 + half * 128 + 16 * r + l]);
    };
    return emu_hc_up(h, M, a_of, false);
}

void test_hc_sk4_m8() {
    std::mt19937 rng(7);
    for (int K_lr : {256, 320}) {
        const Hc h = make_hc(128, K_lr, rng);
        const auto ref_m1 = emu_sk4_m1(h);
        std::vector<float> full8;
        for (int M = 1; M <= 8; ++M) {
            const std::string tag = " K_lr=" + std::to_string(K_lr) + " M=" + std::to_string(M);
            bool idx_ok = true;
            const auto y = emu_sk4_m8(h, M, &idx_ok);
            check(idx_ok, "sk4_m8 SLM layout writes every A element exactly once, in bounds" + tag);
            if (M >= 2) check(diff(y, emu_reduce_then_fast(h, M)).bits == 0, "sk4_m8 == sk4_reduce + hc_up_dec_fast (bit-exact)" + tag);
            check(same_bits(ref_m1.data(), y.data(), ref_m1.size()), "sk4_m8 row 0 == sk4_m1 (bit-exact)" + tag);
            if (M == 8) full8 = y;
        }
        for (int M = 1; M < 8; ++M) {
            bool idx_ok = true;
            const auto y = emu_sk4_m8(h, M, &idx_ok);
            check(same_bits(y.data(), full8.data(), y.size()), "sk4_m8 rows 0..M-1 identical at M and at M=8, M=" + std::to_string(M));
        }
    }
}

// ---------------- P2P decode all-reduce protocol (qwen4_tp_ar_small_rows_bf16 + qwen4_tp_ar_small_bf16) ----------------
struct P2PRank {
    std::vector<uint16_t> buf;              // [Mmax, H]
    std::vector<uint16_t> recv;             // [2 * tp * slot_stride]
    std::atomic<uint32_t> flags[2];         // written by the peer
    std::atomic<uint32_t> epoch{0};         // my_epoch[0]
    std::atomic<uint32_t> cnt{0};           // my_epoch[8]
    std::atomic<int> err{0};
};

constexpr int kTp = 2;

void sum_row(P2PRank* rk[kTp], int rank, int m, int H, int slot_stride, uint32_t ep, std::vector<uint16_t>& self_row) {
    P2PRank& me = *rk[rank];
    const long base_slot = (long)(ep & 1u) * kTp * slot_stride + (long)m * H;
    for (int i = 0; i < H; ++i) {
        float s = 0.0f;
        for (int r = 0; r < kTp; ++r) {
            const uint16_t x = (r == rank) ? self_row[i] : me.recv[base_slot + (long)r * slot_stride + i];
            s += bf2f(x);
        }
        me.buf[(size_t)m * H + i] = f2bf(s);
    }
}

bool wait_peers(P2PRank& me, int rank, uint32_t ep) {
    for (int src = 0; src < kTp; ++src) {
        if (src == rank) continue;
        const auto t0 = std::chrono::steady_clock::now();
        while ((int)(me.flags[src].load(std::memory_order_acquire) - ep) < 0) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) { me.err = 1; return false; }
            std::this_thread::yield();
        }
    }
    return true;
}

// One launch of qwen4_tp_ar_small_rows_bf16 on `rank`: M work-groups as threads.
void launch_rows(P2PRank* rk[kTp], int rank, int M, int H, int slot_stride) {
    std::vector<std::thread> wgs;
    for (int m = 0; m < M; ++m) {
        wgs.emplace_back([=]() {
            P2PRank& me = *rk[rank];
            const uint32_t ep = me.epoch.load(std::memory_order_relaxed) + 1u;
            std::vector<uint16_t> self_row(me.buf.begin() + (size_t)m * H, me.buf.begin() + (size_t)(m + 1) * H);
            for (int dst = 0; dst < kTp; ++dst) {
                if (dst == rank) continue;
                const long dst_off = ((long)(ep & 1u) * kTp + rank) * slot_stride + (long)m * H;
                std::copy(self_row.begin(), self_row.end(), rk[dst]->recv.begin() + dst_off);
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);   // work_group_barrier(all_svm_devices)
            const uint32_t old = me.cnt.fetch_add(1u, std::memory_order_acq_rel);
            if ((int)old == M - 1) {
                me.cnt.store(0u, std::memory_order_relaxed);
                me.epoch.store(ep, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                for (int dst = 0; dst < kTp; ++dst)
                    if (dst != rank) rk[dst]->flags[rank].store(ep, std::memory_order_release);
            }
            if (!wait_peers(me, rank, ep)) return;
            sum_row(rk, rank, m, H, slot_stride, ep, self_row);
        });
    }
    for (auto& t : wgs) t.join();
}

// One launch of qwen4_tp_ar_small_bf16 on `rank`: a single work-group handles every row.
void launch_1wg(P2PRank* rk[kTp], int rank, int M, int H, int slot_stride) {
    P2PRank& me = *rk[rank];
    const uint32_t ep = me.epoch.load(std::memory_order_relaxed) + 1u;
    me.epoch.store(ep, std::memory_order_relaxed);
    std::vector<uint16_t> self(me.buf.begin(), me.buf.begin() + (size_t)M * H);
    for (int dst = 0; dst < kTp; ++dst) {
        if (dst == rank) continue;
        const long dst_off = ((long)(ep & 1u) * kTp + rank) * slot_stride;
        std::copy(self.begin(), self.end(), rk[dst]->recv.begin() + dst_off);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int dst = 0; dst < kTp; ++dst)
        if (dst != rank) rk[dst]->flags[rank].store(ep, std::memory_order_release);
    if (!wait_peers(me, rank, ep)) return;
    for (int m = 0; m < M; ++m) {
        std::vector<uint16_t> row(self.begin() + (size_t)m * H, self.begin() + (size_t)(m + 1) * H);
        sum_row(rk, rank, m, H, slot_stride, ep, row);
    }
}

void test_p2p_rows_protocol() {
    const int H = 64, Mmax = 8, slot_stride = Mmax * H, n_exch = 400;
    P2PRank r0, r1;
    P2PRank* rk[kTp] = {&r0, &r1};
    for (P2PRank* r : rk) {
        r->buf.assign((size_t)Mmax * H, 0);
        r->recv.assign((size_t)2 * kTp * slot_stride, 0);
        r->flags[0] = 0;
        r->flags[1] = 0;
    }
    // Both ranks run the same launch sequence (as both engines do): random M, random kernel choice.
    std::mt19937 seq(99);
    std::vector<std::pair<int, bool>> plan;   // (M, use rows kernel)
    for (int i = 0; i < n_exch; ++i) plan.emplace_back(1 + (int)(seq() % Mmax), (seq() % 4) != 0);
    std::vector<std::vector<uint16_t>> in0(n_exch), in1(n_exch);
    std::mt19937 data(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < n_exch; ++i) {
        in0[i].resize((size_t)plan[i].first * H);
        in1[i].resize((size_t)plan[i].first * H);
        for (auto& v : in0[i]) v = f2bf(nd(data));
        for (auto& v : in1[i]) v = f2bf(nd(data));
    }
    std::vector<std::vector<uint16_t>> out0(n_exch), out1(n_exch);
    auto driver = [&](int rank) {
        P2PRank& me = *rk[rank];
        for (int i = 0; i < n_exch; ++i) {
            const int M = plan[i].first;
            const auto& in = rank == 0 ? in0[i] : in1[i];
            std::copy(in.begin(), in.end(), me.buf.begin());
            if (plan[i].second) launch_rows(rk, rank, M, H, slot_stride);
            else                launch_1wg(rk, rank, M, H, slot_stride);
            (rank == 0 ? out0[i] : out1[i]).assign(me.buf.begin(), me.buf.begin() + (size_t)M * H);
            if (me.err) return;
        }
    };
    std::thread t0(driver, 0), t1(driver, 1);
    t0.join();
    t1.join();
    check(r0.err == 0 && r1.err == 0, "P2P rows AR: no spin timeout over 400 mixed exchanges");
    int bad = 0;
    for (int i = 0; i < n_exch && r0.err == 0 && r1.err == 0; ++i)
        for (size_t j = 0; j < in0[i].size(); ++j) {
            const uint16_t want = f2bf((0.0f + bf2f(in0[i][j])) + bf2f(in1[i][j]));   // 0.0f seed, ranks 0, 1
            if (out0[i][j] != want || out1[i][j] != want) ++bad;
        }
    check(bad == 0, "P2P rows AR: every row equals the rank-ordered BF16 sum on both ranks (" + std::to_string(bad) + " bad)");
    check(r0.epoch == (uint32_t)n_exch && r1.epoch == (uint32_t)n_exch, "P2P rows AR: epoch advances by exactly 1 per exchange");
    check(r0.cnt == 0 && r1.cnt == 0, "P2P rows AR: arrival counter returns to 0");
}

}  // namespace

int main() {
    test_dense_decode();
    test_prefetch_schedule();
    test_dispatch_ks();
    test_hc_sk4_m8();
    test_p2p_rows_protocol();
    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail != 0) return 1;
    std::printf("ALL PASSED\n");
    return 0;
}
