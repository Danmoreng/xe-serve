// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU proof for XQ-I8 (Moonshot M4): 3-plane s8 x s8 Q.K / P'.V attention over raw INT8 KV
// (src/xe_core/xq_int8_attn.hpp models kernels/qwen4_ops.cl qwen4_qsa_xq_i8_*).
//
//   1. digits     : every t in [-2^22, 2^22] splits into d0 in [-64, 64], d1, d2 in [-128, 127] and recombines exactly.
//   2. q-exact    : BF16 Q within 2^15 of its row max is represented exactly by the three planes.
//   3. score      : 3-plane score == correctly rounded exact dot (bitwise) for representable Q; error vs FP64 against
//                   2-plane and the scalar FP32 FMA chain across random, cancellation-impulse and outlier inputs.
//   4. invariance : a row's BF16 attention output is bit-identical across M = 1..16 (union composition), split
//                   counts 1..64 and arbitrary token order (ndiff = 0, max |delta| = 0).
//   5. accuracy   : attention output vs FP64 softmax, next to the scalar FP32 online-softmax path.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror tests/test_3plane_int8_attn_cpu.cpp -o /tmp/t && /tmp/t
#include "../src/xe_core/xq_int8_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <vector>

using namespace xe2::core;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                              \
    do {                                                                                              \
        if (cond) {                                                                                   \
            ++g_pass;                                                                                 \
        } else {                                                                                      \
            ++g_fail;                                                                                 \
            std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond);                           \
            std::printf(__VA_ARGS__);                                                                 \
            std::printf("\n");                                                                        \
        }                                                                                             \
    } while (0)

static constexpr int D = kXqHeadDim;
static constexpr float kScale = 0.0625f;  // 1 / sqrt(256)

static uint16_t bf16_of(float f) { return xq_f32_to_bf16(f); }

// ---- 1. digit split ------------------------------------------------------------------------------------------------
static bool split_ok(int t, int planes) {
    int g[kXqMaxPlanes];
    xq_split(t, planes, g);
    long long r = 0;
    bool range = g[0] >= -64 && g[0] <= 64;
    for (int p = 0; p < planes; ++p) {
        r = r * 256 + g[p];
        if (p > 0) range = range && g[p] >= -128 && g[p] <= 127;
    }
    return range && r == t;
}

static void test_digits() {
    long bad3 = 0, bad4 = 0, n4 = 0;
    for (int t = -(1 << 22); t <= (1 << 22); ++t) bad3 += split_ok(t, 3) ? 0 : 1;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> u4(-(1 << 30), 1 << 30);
    for (int i = 0; i < 4000000; ++i, ++n4) bad4 += split_ok(u4(rng), 4) ? 0 : 1;
    for (int base : {-(1 << 30), 1 << 30, 0})  // edges and the digit carry boundaries around them
        for (int o = -70000; o <= 70000; ++o, ++n4) {
            const long long t = (long long)base + o;
            if (t < -(1LL << 30) || t > (1LL << 30)) continue;
            bad4 += split_ok((int)t, 4) ? 0 : 1;
        }
    CHECK(bad3 == 0, "%ld of 2^23 + 1 values failed the exact 3-plane split / digit range", bad3);
    CHECK(bad4 == 0, "%ld of %ld values failed the exact 4-plane split / digit range", bad4, n4);
    std::printf("[digits]     3-plane: all 8388609 t in [-2^22, 2^22]; 4-plane: %ld t in [-2^30, 2^30] (random + edges): "
                "exact recombination, d0 in [-64,64], d>0 in [-128,127]: %s\n", n4, (bad3 | bad4) ? "FAIL" : "OK");
}

// ---- 2. exact Q representation -------------------------------------------------------------------------------------
static std::vector<uint16_t> rand_q(std::mt19937& rng, int spread_log2, float base) {
    std::uniform_real_distribution<float> mant(1.0f, 2.0f);
    std::uniform_int_distribution<int> ex(0, spread_log2);
    std::bernoulli_distribution sgn(0.5);
    std::vector<uint16_t> q(D);
    for (int d = 0; d < D; ++d) q[d] = bf16_of((sgn(rng) ? -1.f : 1.f) * std::ldexp(base * mant(rng), -ex(rng)));
    q[(size_t)rng() % D] = bf16_of(base * 1.9921875f);  // pin the row max
    return q;
}

static double planes_value(const XqQPlanes& p, int d) {
    long long t = 0;
    for (int k = 0; k < p.planes; ++k) t = t * 256 + p.d[(size_t)k * D + d];
    return std::ldexp((double)t, p.e - xq_fx_bits(p.planes));
}

// Claim: q is exact iff |q| >= 2^(e - F + 7) (a BF16 value has 8 significant bits); below that the absolute error is
// <= 2^(e - F - 1) (one rint on the 2^(e - F) grid).
static void test_q_exact() {
    std::mt19937 rng(20261230);
    for (int planes : {3, 4}) {
        const int F = xq_fx_bits(planes);
        long covered = 0, inexact = 0, total = 0, bound_viol = 0;
        for (int trial = 0; trial < 2000; ++trial) {
            const float base = std::ldexp(1.0f, (int)(rng() % 60) - 30);
            const auto q = rand_q(rng, 40, base);
            const XqQPlanes p = xq_q_digits(q.data(), D, planes);
            for (int d = 0; d < D; ++d) {
                const double qd = xq_bf16_to_f32(q[d]);
                const double err = std::fabs(planes_value(p, d) - qd);
                ++total;
                if (std::fabs(qd) >= std::ldexp(1.0, p.e - F + 7)) {
                    ++covered;
                    inexact += err != 0.0 ? 1 : 0;
                } else {
                    bound_viol += err > std::ldexp(1.0, p.e - F - 1) ? 1 : 0;
                }
            }
        }
        CHECK(inexact == 0, "%d-plane: %ld of %ld covered BF16 elements not exact", planes, inexact, covered);
        CHECK(bound_viol == 0, "%d-plane: %ld uncovered elements above the 2^(e-F-1) error bound", planes, bound_viol);
        std::printf("[q-exact]    %d-plane (F=%d): %ld/%ld elements with |q| >= 2^(e-%d) exact, %ld below it within "
                    "2^(e-%d) abs error (spread 2^-40..1 of max)\n", planes, F, covered - inexact, covered, F - 7,
                    total - covered, F + 1);
    }
}

// ---- 3. score accuracy ---------------------------------------------------------------------------------------------
// The existing scalar INT8 path (qwen4_qsa_sparse_attn_stage1_i8): q * scale in FP32, per-lane 16-term FMA chain over
// dims {8l..8l+7, 128+8l..128+8l+7}, a 16-lane pairwise sub-group sum, then * k_scale.
static float fp32_chain_score(const std::vector<uint16_t>& q, const int8_t* k, float ks) {
    float lanes[16];
    for (int l = 0; l < 16; ++l) {
        float dp = 0.0f;
        for (int h = 0; h < 2; ++h)
            for (int j = 0; j < 8; ++j) {
                const int d = h * 128 + l * 8 + j;
                dp = std::fma(xq_bf16_to_f32(q[d]) * kScale, (float)k[d], dp);
            }
        lanes[l] = dp;
    }
    for (int w = 8; w >= 1; w >>= 1)
        for (int l = 0; l < w; ++l) lanes[l] += lanes[l + w];
    return lanes[0] * ks;
}

struct ErrStat {
    double max_rel = 0, max_norm = 0;
    long cr_mismatch = 0, n = 0;
};

static void test_scores() {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> k8(-127, 127);
    std::uniform_real_distribution<float> ksd(0.004f, 0.08f);
    ErrStat e4, e3, e3_std, e2, ef, ef_std;
    long exact_cases = 0, exact_bit_equal = 0;
    const char* kinds[] = {"random", "cancel-impulse", "outlier-channel", "tiny-magnitude"};
    for (int kind = 0; kind < 4; ++kind) {
        for (int trial = 0; trial < 3000; ++trial) {
            std::vector<uint16_t> q(D);
            std::vector<int8_t> k(D);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (int d = 0; d < D; ++d) { q[d] = bf16_of(nd(rng)); k[d] = (int8_t)k8(rng); }
            if (kind == 2) {  // extreme outlier channels in Q (2^16x normal) and K
                q[(size_t)rng() % D] = bf16_of(nd(rng) * 4096.f);
                q[(size_t)rng() % D] = bf16_of(nd(rng) * 65536.f);
                k[(size_t)rng() % D] = 127;
                k[(size_t)rng() % D] = -127;
            }
            if (kind == 3)
                for (auto& b : q) b = bf16_of(xq_bf16_to_f32(b) * 0x1p-110f);
            if (kind == 1) {
                // Drive the exact dot towards zero: greedily adjust K entries against the running sum.
                long double s = 0;
                for (int d = 0; d < D; ++d) s += (long double)xq_bf16_to_f32(q[d]) * k[d];
                for (int it = 0; it < 4 * D && std::fabs((double)s) > 0; ++it) {
                    const int d = (int)(rng() % D);
                    const long double qd = xq_bf16_to_f32(q[d]);
                    if (qd == 0) continue;
                    int nk = (int)std::lround((double)(k[d] - s / qd));
                    nk = std::clamp(nk, -127, 127);
                    s += qd * (nk - k[d]);
                    k[d] = (int8_t)nk;
                }
            }
            const float ks = ksd(rng);
            long double exact = 0, absum = 0;
            for (int d = 0; d < D; ++d) {
                const long double t = (long double)xq_bf16_to_f32(q[d]) * k[d];
                exact += t;
                absum += std::fabs(t);
            }
            const long double ref = exact * ks * kScale, refabs = absum * ks * kScale;
            const XqQPlanes p4 = xq_q_digits(q.data(), D, 4);
            const XqQPlanes p3 = xq_q_digits(q.data(), D, 3);
            const XqQPlanes p2 = xq_q_digits(q.data(), D, 2);
            // Bitwise: (float)(int64 dot) * 2^(e-22) is the correctly rounded exact dot whenever Q is representable.
            // Q is exact in 3 planes (F=22) iff every nonzero |q_d| >= 2^(e - 22 + 7) = 2^(e - 15).
            float amin_nz = INFINITY;
            for (auto b : q) {
                const float a = std::fabs(xq_bf16_to_f32(b));
                if (a > 0) amin_nz = std::fmin(amin_nz, a);
            }
            if (amin_nz >= std::ldexp(1.0f, p3.e - xq_fx_bits(3) + 7)) {
                ++exact_cases;
                const float cr = (float)exact;  // long double holds this exact sum; one rounding to FP32
                const float x3 = std::ldexp((float)xq_dot_planes(p3, k.data(), D), p3.e - xq_fx_bits(3));
                exact_bit_equal += (cr == x3) ? 1 : 0;
            }
            auto acc = [&](ErrStat& es, float v) {
                const double err = std::fabs((double)((long double)v - ref));
                es.max_norm = std::max(es.max_norm, err / (double)refabs);
                if (std::fabs((double)ref) > 1e-3 * (double)refabs) es.max_rel = std::max(es.max_rel, err / std::fabs((double)ref));
                es.cr_mismatch += (v != (float)ref) ? 1 : 0;
                ++es.n;
            };
            const float v3 = xq_score(p3, k.data(), D, ks, kScale);
            const float vf = fp32_chain_score(q, k.data(), ks);
            acc(e4, xq_score(p4, k.data(), D, ks, kScale));
            acc(e3, v3);
            acc(e2, xq_score(p2, k.data(), D, ks, kScale));
            acc(ef, vf);
            if (kind != 2) {
                acc(e3_std, v3);
                acc(ef_std, vf);
            }
        }
        std::printf("[score]      after %-16s 3-plane max_rel=%.3g norm=%.3g | 4-plane max_rel=%.3g norm=%.3g | "
                    "2-plane max_rel=%.3g norm=%.3g | fp32-chain max_rel=%.3g norm=%.3g\n",
                    kinds[kind], e3.max_rel, e3.max_norm, e4.max_rel, e4.max_norm,
                    e2.max_rel, e2.max_norm, ef.max_rel, ef.max_norm);
    }
    CHECK(exact_bit_equal == exact_cases, "3-plane dot != correctly rounded exact dot in %ld of %ld representable cases",
          exact_cases - exact_bit_equal, exact_cases);
    CHECK(e3_std.max_rel < 1e-5, "3-plane (std) max relative error %.3g >= 1e-5", e3_std.max_rel);
    CHECK(e3_std.max_norm < 1e-6, "3-plane (std) condition-normalized error %.3g >= 1e-6", e3_std.max_norm);
    CHECK(e3_std.max_norm <= ef_std.max_norm, "3-plane (std) normalized error %.3g above scalar FP32 chain %.3g",
          e3_std.max_norm, ef_std.max_norm);
    CHECK(e3.max_rel < 1e-3, "3-plane (incl. 65536x outlier) max relative error %.3g >= 1e-3", e3.max_rel);
    CHECK(e3.max_norm < 1e-3, "3-plane (incl. 65536x outlier) normalized error %.3g >= 1e-3", e3.max_norm);
    CHECK(e4.max_rel < 1e-5 && e4.max_norm < 1e-6 && e4.max_norm <= ef.max_norm,
          "4-plane (all incl. 65536x outlier) rel=%.3g norm=%.3g vs fp32 %.3g", e4.max_rel, e4.max_norm, ef.max_norm);
    std::printf("[score]      %ld/%ld representable cases bit-equal to the correctly rounded exact dot (ndiff = 0); "
                "score != fp32(FP64 ref): 3-plane %ld, 4-plane %ld, fp32-chain %ld of %ld\n", exact_bit_equal, exact_cases,
                e3.cr_mismatch, e4.cr_mismatch, ef.cr_mismatch, e3.n);
}

// ---- 4/5. attention ------------------------------------------------------------------------------------------------
struct Problem {
    XqKv kv;
    std::vector<std::vector<uint16_t>> q;      // per row
    std::vector<std::vector<int>> groups;      // per row: selected 4-token groups (sorted)
    std::vector<int> pos;                      // per row
};

static Problem make_problem(std::mt19937& rng, int rows, int ctx, int mode) {
    Problem pb;
    pb.kv.D = D;
    const int ntok = ctx + rows;
    pb.kv.k.resize((size_t)ntok * D);
    pb.kv.v.resize((size_t)ntok * D);
    pb.kv.ks.resize(ntok);
    pb.kv.vs.resize(ntok);
    std::uniform_int_distribution<int> k8(-127, 127);
    std::uniform_real_distribution<float> sd(0.002f, 0.05f);
    for (auto& x : pb.kv.k) x = (int8_t)k8(rng);
    for (auto& x : pb.kv.v) x = (int8_t)k8(rng);
    for (int t = 0; t < ntok; ++t) { pb.kv.ks[t] = sd(rng); pb.kv.vs[t] = sd(rng); }
    if (mode >= 1) {  // outlier V scales (attention-sink style) and saturated channels
        for (int i = 0; i < 8; ++i) pb.kv.vs[(size_t)rng() % ntok] = 3.0f;
        for (int t = 0; t < ntok; ++t) pb.kv.v[(size_t)t * D + 17] = (t & 1) ? 127 : -127;  // +/- cancellation channel
    }
    const int ngroups = ctx / 4;
    std::vector<int> base(ngroups);
    std::iota(base.begin(), base.end(), 0);
    std::shuffle(base.begin(), base.end(), rng);
    base.resize(std::min(512, ngroups));
    for (int r = 0; r < rows; ++r) {
        pb.pos.push_back(ctx + r);
        std::vector<int> g = base;
        for (int i = 0; i < 60; ++i) g[(size_t)rng() % g.size()] = (int)(rng() % ngroups);  // ~88% overlap
        std::sort(g.begin(), g.end());
        g.erase(std::unique(g.begin(), g.end()), g.end());
        pb.groups.push_back(g);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<uint16_t> q(D);
        for (auto& b : q) b = bf16_of(nd(rng) * 2.0f);
        if (mode >= 1) q[3] = bf16_of(60.f);  // outlier Q channel -> peaked softmax
        if (mode == 2)                       // cancellation impulse: K channel 3 of one token pair dominates
            for (int t = 0; t < 2; ++t) pb.kv.k[(size_t)(4 * g[(size_t)t * 7]) * D + 3] = 127;
        pb.q.push_back(q);
    }
    return pb;
}

// Tokens of `row` (its groups + its tail) and the union stream of the 8-row tile [t0, t0 + cnt) it sits in.
// Uses pos_min..pos_max across the tile to mirror hardened qwen4_qsa_tile8_union / qwen4_qsa_xq_i8_* for
// non-monotonic / tree-verify positions.
static void row_stream(const Problem& pb, int row, int t0, int cnt, std::vector<int>& stream, std::vector<uint8_t>& mine) {
    std::set<int> ug;
    int pos_min = pb.pos[t0], pos_max = pb.pos[t0];
    for (int r = t0; r < t0 + cnt; ++r) {
        ug.insert(pb.groups[r].begin(), pb.groups[r].end());
        pos_min = std::min(pos_min, pb.pos[r]);
        pos_max = std::max(pos_max, pb.pos[r]);
    }
    const std::set<int> my(pb.groups[row].begin(), pb.groups[row].end());
    stream.clear();
    mine.clear();
    for (int g : ug)
        for (int j = 0; j < 4; ++j) {
            stream.push_back(4 * g + j);
            mine.push_back(my.count(g) ? 1 : 0);
        }
    while (stream.size() % 16) { stream.push_back(0); mine.push_back(0); }  // partial union tile padding
    const int tail_min = ((pos_min + 1) >> 2) * 4;
    const int ts_row = ((pb.pos[row] + 1) >> 2) * 4;
    for (int tl = tail_min; tl <= pos_max; ++tl) {
        stream.push_back(tl);
        mine.push_back(tl >= ts_row && tl <= pb.pos[row] ? 1 : 0);
    }
}

static std::vector<double> fp64_ref_tokens(const XqKv& kv, const std::vector<uint16_t>& q, const std::vector<int>& toks) {
    std::vector<double> out(D, 0.0);
    if (toks.empty()) return out;
    std::vector<long double> s(toks.size());
    long double m = -INFINITY;
    for (size_t i = 0; i < toks.size(); ++i) {
        long double a = 0;
        for (int d = 0; d < D; ++d) a += (long double)xq_bf16_to_f32(q[d]) * kv.k[(size_t)toks[i] * D + d];
        s[i] = a * kv.ks[toks[i]] * kScale;
        m = std::max(m, s[i]);
    }
    std::vector<long double> o(D, 0);
    long double l = 0;
    for (size_t i = 0; i < toks.size(); ++i) {
        const long double p = std::exp(s[i] - m);
        l += p;
        for (int d = 0; d < D; ++d) o[d] += p * kv.vs[toks[i]] * kv.v[(size_t)toks[i] * D + d];
    }
    for (int d = 0; d < D; ++d) out[d] = (l > 0) ? (double)(o[d] / l) : 0.0;
    return out;
}

static std::vector<double> fp64_ref(const Problem& pb, int row) {
    std::vector<int> toks;
    for (int g : pb.groups[row]) for (int j = 0; j < 4; ++j) toks.push_back(4 * g + j);
    for (int tl = ((pb.pos[row] + 1) >> 2) * 4; tl <= pb.pos[row]; ++tl) toks.push_back(tl);
    return fp64_ref_tokens(pb.kv, pb.q[row], toks);
}

// Scalar FP32 online-softmax path of the existing per-row kernel (ascending tokens, 16 splits, stage-2 merge).
static std::vector<float> fp32_scalar_attn(const Problem& pb, int row) {
    std::vector<int> toks;
    for (int g : pb.groups[row]) for (int j = 0; j < 4; ++j) toks.push_back(4 * g + j);
    for (int tl = ((pb.pos[row] + 1) >> 2) * 4; tl <= pb.pos[row]; ++tl) toks.push_back(tl);
    const int S = 16, n = (int)toks.size();
    std::vector<float> mo((size_t)S * D, 0.f), mm(S, -1e30f), ml(S, 0.f);
    for (int s = 0; s < S; ++s) {
        float m = -1e30f, l = 0;
        std::vector<float> o(D, 0.f);
        for (int i = s * n / S; i < (s + 1) * n / S; ++i) {
            const int t = toks[i];
            const float sc = fp32_chain_score(pb.q[row], &pb.kv.k[(size_t)t * D], pb.kv.ks[t]);
            const float vs = pb.kv.vs[t];
            if (sc > m) {
                const float a = std::exp2((m - sc) * 1.4426950408889634f);
                for (int d = 0; d < D; ++d) o[d] = std::fma((float)pb.kv.v[(size_t)t * D + d], vs, o[d] * a);
                l = std::fma(l, a, 1.0f);
                m = sc;
            } else {
                const float p = std::exp2((sc - m) * 1.4426950408889634f);
                for (int d = 0; d < D; ++d) o[d] = std::fma((float)pb.kv.v[(size_t)t * D + d], p * vs, o[d]);
                l += p;
            }
        }
        mm[s] = m; ml[s] = l;
        std::copy(o.begin(), o.end(), mo.begin() + (size_t)s * D);
    }
    float gm = -1e30f;
    for (float x : mm) gm = std::max(gm, x);
    std::vector<float> out(D);
    float L = 0;
    for (int s = 0; s < S; ++s) L += ml[s] * std::exp2((mm[s] - gm) * 1.4426950408889634f);
    for (int d = 0; d < D; ++d) {
        float acc = 0;
        for (int s = 0; s < S; ++s) acc += mo[(size_t)s * D + d] * std::exp2((mm[s] - gm) * 1.4426950408889634f);
        out[d] = acc / L;
    }
    return out;
}

static void test_attention() {
    auto exp2f_det = [](float x) { return std::exp2(x); };
    auto log2f_det = [](float x) { return std::log2(x); };
    const char* modes[] = {"random", "outlier-vscale+cancel-channel", "cancel-impulse"};
    for (int mode = 0; mode < 3; ++mode) {
        for (int ctx : {8192, 32768}) {
            std::mt19937 rng(1000 + mode * 17 + ctx);
            const int rows = 16;
            const Problem pb = make_problem(rng, rows, ctx, mode);
            long invariance_diffs = 0, configs = 0;
            double xq_norm = 0, f32_norm = 0;
            long xq_bf16_off = 0, f32_bf16_off = 0, total = 0;
            for (int row : {0, 3, 7, 8, 15}) {
                std::vector<uint16_t> ref_bits;
                const XqQPlanes qp = xq_q_digits(pb.q[row].data(), D, 3);
                std::vector<float> o_f32;
                for (int M : {1, 2, 4, 8, 16}) {
                    if (row >= M) continue;
                    const int t0 = (row / 8) * 8, cnt = std::min(8, M - t0);
                    std::vector<int> stream;
                    std::vector<uint8_t> mine;
                    row_stream(pb, row, t0, cnt, stream, mine);
                    for (int S : {1, 2, 3, 5, 8, 16, 64}) {
                        std::vector<float> f;
                        const XqRowCfg cfg{S, 3, kScale};
                        const auto bits = xq_attend_row(qp, pb.kv, stream, mine, cfg, exp2f_det, log2f_det, &f);
                        if (ref_bits.empty()) { ref_bits = bits; o_f32 = f; }
                        for (int d = 0; d < D; ++d) invariance_diffs += (bits[d] != ref_bits[d]) ? 1 : 0;
                        ++configs;
                    }
                    // Arbitrary visiting order (not what the GPU does, but integer sums do not care).
                    std::vector<size_t> perm(stream.size());
                    std::iota(perm.begin(), perm.end(), 0);
                    std::shuffle(perm.begin(), perm.end(), rng);
                    std::vector<int> s2(stream.size());
                    std::vector<uint8_t> m2(stream.size());
                    for (size_t i = 0; i < perm.size(); ++i) { s2[i] = stream[perm[i]]; m2[i] = mine[perm[i]]; }
                    const XqRowCfg cfg7{7, 3, kScale};
                    const auto bits = xq_attend_row(qp, pb.kv, s2, m2, cfg7, exp2f_det, log2f_det);
                    for (int d = 0; d < D; ++d) invariance_diffs += (bits[d] != ref_bits[d]) ? 1 : 0;
                    ++configs;
                }
                // Accuracy against FP64, next to the scalar FP32 path.
                const auto ref = fp64_ref(pb, row);
                const auto f32 = fp32_scalar_attn(pb, row);
                double ostd = 0;
                for (double x : ref) ostd = std::max(ostd, std::fabs(x));
                for (int d = 0; d < D; ++d) {
                    xq_norm = std::max(xq_norm, std::fabs(o_f32[d] - ref[d]) / ostd);
                    f32_norm = std::max(f32_norm, std::fabs(f32[d] - ref[d]) / ostd);
                    const uint16_t rb = xq_f32_to_bf16((float)ref[d]);
                    xq_bf16_off += (ref_bits[d] != rb) ? 1 : 0;
                    f32_bf16_off += (xq_f32_to_bf16(f32[d]) != rb) ? 1 : 0;
                    ++total;
                }
            }
            CHECK(invariance_diffs == 0, "%s ctx=%d: %ld BF16 outputs differ across M / splits / order", modes[mode],
                  ctx, invariance_diffs);
            CHECK(xq_norm < 1e-5, "%s ctx=%d: XQ max |delta| / max|o| = %.3g >= 1e-5", modes[mode], ctx, xq_norm);
            std::printf("[attn]       %-30s ctx=%-5d invariance: %ld configs (M=1,2,4,8,16 x S=1..64 x shuffled), "
                        "ndiff=%ld max|delta|=0 | vs FP64: XQ %.3g, FP32-scalar %.3g (max|d|/max|o|); "
                        "BF16 != bf16(FP64): XQ %ld, FP32-scalar %ld of %ld\n",
                        modes[mode], ctx, configs, invariance_diffs, xq_norm, f32_norm, xq_bf16_off, f32_bf16_off,
                        total);
        }
    }
}

// ---- 6. long-context (128K / 256K) sparse union verify -------------------------------------------------------------
// Directly populates selected sparse groups + tail tokens at true 128K / 256K positions to prove zero index overflow,
// zero accuracy drift, and bit-exact M=1..16 / split invariance at 256K context.
static void test_long_context() {
    auto exp2f_det = [](float x) { return std::exp2(x); };
    auto log2f_det = [](float x) { return std::log2(x); };
    for (int ctx : {131072, 262144}) {
        std::mt19937 rng(900000 + ctx);
        const int rows = 16;
        const int ngroups = ctx / 4;
        std::vector<int> base(512);
        std::uniform_int_distribution<int> gdist(0, ngroups - 1);
        for (int i = 0; i < 512; ++i) base[i] = gdist(rng);
        std::sort(base.begin(), base.end());
        base.erase(std::unique(base.begin(), base.end()), base.end());

        // Collect all referenced physical token indices (selected groups + tail [ctx..ctx+rows-1]) and compactly map
        // them while keeping real high positions in Problem::pos and Problem::groups to test high-index math.
        std::vector<std::vector<int>> groups(rows);
        std::vector<int> pos(rows);
        std::set<int> all_g;
        for (int r = 0; r < rows; ++r) {
            pos[r] = ctx + r;
            std::vector<int> g = base;
            for (int i = 0; i < 48; ++i) g[(size_t)rng() % g.size()] = gdist(rng);
            std::sort(g.begin(), g.end());
            g.erase(std::unique(g.begin(), g.end()), g.end());
            all_g.insert(g.begin(), g.end());
            groups[r] = std::move(g);
        }

        // Fast deterministic KV buffer at full [0 .. ctx+rows) addresses using xorshift64 only on touched tokens.
        XqKv kv;
        kv.D = D;
        const size_t ntok = (size_t)ctx + rows;
        kv.k.assign(ntok * D, 0);
        kv.v.assign(ntok * D, 0);
        kv.ks.assign(ntok, 0.01f);
        kv.vs.assign(ntok, 0.01f);
        uint64_t xs = 0x9e3779b97f4a7c15ULL ^ (uint64_t)ctx;
        auto next_u64 = [&]() {
            xs ^= xs >> 12;
            xs ^= xs << 25;
            xs ^= xs >> 27;
            return xs * 2685821657736338717ULL;
        };
        auto fill_tok = [&](int t) {
            for (int d = 0; d < D; ++d) {
                const uint64_t r = next_u64();
                kv.k[(size_t)t * D + d] = (int8_t)((int)(r % 255) - 127);
                kv.v[(size_t)t * D + d] = (int8_t)((int)((r >> 16) % 255) - 127);
            }
            kv.ks[t] = 0.002f + 0.05f * (float)(next_u64() & 0xffffu) / 65535.f;
            kv.vs[t] = 0.002f + 0.05f * (float)(next_u64() & 0xffffu) / 65535.f;
        };
        for (int g : all_g) for (int j = 0; j < 4; ++j) fill_tok(4 * g + j);
        for (int t = (ctx & ~3); t < ctx + rows; ++t) fill_tok(t);
        // Inject an attention-sink scale on the earliest selected token.
        kv.vs[4 * (*all_g.begin())] = 2.5f;

        Problem pb;
        pb.kv = std::move(kv);
        pb.groups = std::move(groups);
        pb.pos = std::move(pos);
        std::normal_distribution<float> nd(0.f, 1.5f);
        for (int r = 0; r < rows; ++r) {
            std::vector<uint16_t> q(D);
            for (auto& b : q) b = bf16_of(nd(rng));
            q[5] = bf16_of(48.f);
            pb.q.push_back(std::move(q));
        }

        long inv_diffs = 0;
        double max_norm = 0.0;
        for (int row : {0, 7, 8, 15}) {
            const XqQPlanes qp = xq_q_digits(pb.q[row].data(), D, 3);
            std::vector<uint16_t> ref_bits;
            std::vector<float> o_f32;
            for (int M : {1, 8, 16}) {
                if (row >= M) continue;
                const int t0 = (row / 8) * 8, cnt = std::min(8, M - t0);
                std::vector<int> stream;
                std::vector<uint8_t> mine;
                row_stream(pb, row, t0, cnt, stream, mine);
                for (int S : {1, 16, 64}) {
                    std::vector<float> f;
                    const auto bits = xq_attend_row(qp, pb.kv, stream, mine, XqRowCfg{S, 3, kScale},
                                                    exp2f_det, log2f_det, &f);
                    if (ref_bits.empty()) { ref_bits = bits; o_f32 = f; }
                    for (int d = 0; d < D; ++d) inv_diffs += (bits[d] != ref_bits[d]) ? 1 : 0;
                }
            }
            const auto ref = fp64_ref(pb, row);
            double ostd = 0;
            for (double x : ref) ostd = std::max(ostd, std::fabs(x));
            for (int d = 0; d < D; ++d) max_norm = std::max(max_norm, std::fabs(o_f32[d] - ref[d]) / ostd);
        }
        CHECK(inv_diffs == 0, "long-ctx %d: %ld invariance diffs across M=1,8,16 / S=1,16,64", ctx, inv_diffs);
        CHECK(max_norm < 1e-5, "long-ctx %d: max |delta|/max|o| = %.3g >= 1e-5", ctx, max_norm);
        std::printf("[long-ctx]   ctx=%-6d ndiff=%ld (M=1,8,16 x S=1,16,64) | vs FP64 max|d|/max|o|=%.3g\n",
                    ctx, inv_diffs, max_norm);
    }
}

// ---- 7. gqa=12 two-pass (head_base = 0, 8) verification ------------------------------------------------------------
static void test_gqa12_two_pass() {
    auto exp2f_det = [](float x) { return std::exp2(x); };
    auto log2f_det = [](float x) { return std::log2(x); };
    constexpr int Hkv = 2, GQA = 12, Hq = Hkv * GQA;
    std::mt19937 rng(20261212);
    const int ctx = 8192, rows = 8;
    // Shared union groups across all heads, distinct KV per KV head, distinct Q per query head.
    const Problem base_pb = make_problem(rng, rows, ctx, 1);
    std::vector<XqKv> kv_per_hkv(Hkv);
    kv_per_hkv[0] = base_pb.kv;
    kv_per_hkv[1] = make_problem(rng, rows, ctx, 0).kv;
    std::normal_distribution<float> nd(0.f, 2.0f);
    std::vector<std::vector<std::vector<uint16_t>>> q_all(rows, std::vector<std::vector<uint16_t>>(Hq, std::vector<uint16_t>(D)));
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < Hq; ++h)
            for (int d = 0; d < D; ++d) q_all[r][h][d] = bf16_of(nd(rng));

    long inv_diffs = 0;
    double max_norm = 0.0;
    int heads_checked = 0;
    for (int hkv = 0; hkv < Hkv; ++hkv) {
        for (int hb = 0; hb < GQA; hb += 8) {
            const int h_cnt = std::min(8, GQA - hb);  // pass 0: 8 heads, pass 1: 4 heads
            for (int lh = 0; lh < h_cnt; ++lh) {
                const int hq = hkv * GQA + hb + lh;
                for (int row : {0, 3, 7}) {
                    const XqQPlanes qp = xq_q_digits(q_all[row][hq].data(), D, 3);
                    std::vector<int> s1, s8;
                    std::vector<uint8_t> m1, m8;
                    row_stream(base_pb, row, row, 1, s1, m1);
                    row_stream(base_pb, row, 0, 8, s8, m8);
                    std::vector<float> o_f32;
                    const auto b1 = xq_attend_row(qp, kv_per_hkv[hkv], s1, m1, XqRowCfg{1, 3, kScale},
                                                  exp2f_det, log2f_det, &o_f32);
                    const auto b8 = xq_attend_row(qp, kv_per_hkv[hkv], s8, m8, XqRowCfg{16, 3, kScale},
                                                  exp2f_det, log2f_det);
                    for (int d = 0; d < D; ++d) inv_diffs += (b1[d] != b8[d]) ? 1 : 0;
                    std::vector<int> toks;
                    for (int g : base_pb.groups[row]) for (int j = 0; j < 4; ++j) toks.push_back(4 * g + j);
                    for (int tl = ((base_pb.pos[row] + 1) >> 2) * 4; tl <= base_pb.pos[row]; ++tl) toks.push_back(tl);
                    const auto ref = fp64_ref_tokens(kv_per_hkv[hkv], q_all[row][hq], toks);
                    double ostd = 0;
                    for (double x : ref) ostd = std::max(ostd, std::fabs(x));
                    for (int d = 0; d < D; ++d) max_norm = std::max(max_norm, std::fabs(o_f32[d] - ref[d]) / ostd);
                }
                ++heads_checked;
            }
        }
    }
    CHECK(heads_checked == Hq, "gqa=12 two-pass visited %d != %d heads", heads_checked, Hq);
    CHECK(inv_diffs == 0, "gqa=12 two-pass: %ld diffs between M=1/S=1 and M=8/S=16", inv_diffs);
    CHECK(max_norm < 1e-5, "gqa=12 two-pass: max |delta|/max|o| = %.3g >= 1e-5", max_norm);
    std::printf("[gqa=12]     Hkv=%d Hq=%d (hb=0:8h + hb=8:4h): %d heads checked, ndiff=%ld, vs FP64 max|d|/max|o|=%.3g\n",
                Hkv, Hq, heads_checked, inv_diffs, max_norm);
}

// ---- 8. tree-verify unsorted/duplicate positions + tree ancestor mask ----------------------------------------------
static void test_tree_verify_mask() {
    auto exp2f_det = [](float x) { return std::exp2(x); };
    auto log2f_det = [](float x) { return std::log2(x); };
    std::mt19937 rng(20260777);
    const int base_ctx = 8196;  // 4-aligned
    Problem pb = make_problem(rng, 8, base_ctx, 1);
    // Unsorted + duplicate tree positions (root at base_ctx, two branches at +1/+2/+3, plus sibling re-order).
    const int tree_pos[8] = {base_ctx + 2, base_ctx + 0, base_ctx + 1, base_ctx + 3,
                             base_ctx + 1, base_ctx + 2, base_ctx + 0, base_ctx + 2};
    // Ancestor bitmask over the 8 tree nodes (bit j == 1 iff node j is an ancestor of node r, including self).
    const uint8_t tree_anc[8] = {
        0b00000111,  // row 0 (depth 2) -> {0,1,2}
        0b00000010,  // row 1 (depth 0) -> {1}
        0b00000110,  // row 2 (depth 1) -> {1,2}
        0b00001111,  // row 3 (depth 3) -> {0,1,2,3}
        0b00010010,  // row 4 (depth 1, alt branch) -> {1,4}
        0b00110010,  // row 5 (depth 2, alt branch) -> {1,4,5}
        0b01000000,  // row 6 (independent root) -> {6}
        0b10010010,  // row 7 (depth 2, 3rd branch) -> {1,4,7}
    };
    for (int r = 0; r < 8; ++r) pb.pos[r] = tree_pos[r];

    // Build shared union stream with pos_min..pos_max tail (plus per-branch tree tokens) and check every row against
    // its standalone serial stream and FP64 reference.
    std::set<int> ug;
    int pos_min = pb.pos[0], pos_max = pb.pos[0];
    for (int r = 0; r < 8; ++r) {
        ug.insert(pb.groups[r].begin(), pb.groups[r].end());
        pos_min = std::min(pos_min, pb.pos[r]);
        pos_max = std::max(pos_max, pb.pos[r]);
    }
    const int tail_min = ((pos_min + 1) >> 2) * 4;
    long inv_diffs = 0;
    double max_norm = 0.0;
    for (int r = 0; r < 8; ++r) {
        const std::set<int> my(pb.groups[r].begin(), pb.groups[r].end());
        std::vector<int> union_stream, serial_stream;
        std::vector<uint8_t> union_mine, serial_mine;
        for (int g : ug) {
            for (int j = 0; j < 4; ++j) {
                const int tok = 4 * g + j;
                const uint8_t keep = my.count(g) ? 1 : 0;
                union_stream.push_back(tok);
                union_mine.push_back(keep);
                if (keep) { serial_stream.push_back(tok); serial_mine.push_back(1); }
            }
        }
        while (union_stream.size() % 16) { union_stream.push_back(0); union_mine.push_back(0); }
        // Causal tail tokens (tail_min .. pos_max) filtered by tree ancestor mask on the 8 tree slots.
        for (int tl = tail_min; tl <= pos_max; ++tl) {
            const bool is_ancestor = (tl >= base_ctx && tl < base_ctx + 8)
                                         ? ((tree_anc[r] >> (tl - base_ctx)) & 1) != 0
                                         : (tl <= pb.pos[r]);
            union_stream.push_back(tl);
            union_mine.push_back(is_ancestor ? 1 : 0);
            if (is_ancestor) { serial_stream.push_back(tl); serial_mine.push_back(1); }
        }
        const XqQPlanes qp = xq_q_digits(pb.q[r].data(), D, 3);
        std::vector<float> o_f32;
        const auto b_ser = xq_attend_row(qp, pb.kv, serial_stream, serial_mine, XqRowCfg{1, 3, kScale},
                                         exp2f_det, log2f_det, &o_f32);
        const auto b_uni = xq_attend_row(qp, pb.kv, union_stream, union_mine, XqRowCfg{16, 3, kScale},
                                         exp2f_det, log2f_det);
        for (int d = 0; d < D; ++d) inv_diffs += (b_ser[d] != b_uni[d]) ? 1 : 0;
        const auto ref = fp64_ref_tokens(pb.kv, pb.q[r], serial_stream);
        double ostd = 0;
        for (double x : ref) ostd = std::max(ostd, std::fabs(x));
        for (int d = 0; d < D; ++d) max_norm = std::max(max_norm, std::fabs(o_f32[d] - ref[d]) / ostd);
    }
    CHECK(inv_diffs == 0, "tree-verify: %ld diffs between 8-row unsorted/masked union and serial M=1", inv_diffs);
    CHECK(max_norm < 1e-5, "tree-verify: max |delta|/max|o| = %.3g >= 1e-5", max_norm);
    std::printf("[tree-mask]  8-row unsorted/duplicate pos + tree ancestor mask: ndiff=%ld, vs FP64 max|d|/max|o|=%.3g\n",
                inv_diffs, max_norm);
}

// ---- 9. boundary seq_len cases (0, 1, 3, 4, 5, 15, 16, 17, 2047, 2048, 2049) ---------------------------------------
static void test_boundary_seq_lens() {
    auto exp2f_det = [](float x) { return std::exp2(x); };
    auto log2f_det = [](float x) { return std::log2(x); };
    std::mt19937 rng(20260999);
    const int max_len = 2064;
    XqKv kv;
    kv.D = D;
    kv.k.resize((size_t)max_len * D);
    kv.v.resize((size_t)max_len * D);
    kv.ks.resize(max_len);
    kv.vs.resize(max_len);
    std::uniform_int_distribution<int> k8(-127, 127);
    std::uniform_real_distribution<float> sd(0.004f, 0.05f);
    for (auto& x : kv.k) x = (int8_t)k8(rng);
    for (auto& x : kv.v) x = (int8_t)k8(rng);
    for (int t = 0; t < max_len; ++t) { kv.ks[t] = sd(rng); kv.vs[t] = sd(rng); }
    std::normal_distribution<float> nd(0.f, 1.5f);
    std::vector<uint16_t> q(D);
    for (auto& b : q) b = bf16_of(nd(rng));
    const XqQPlanes qp = xq_q_digits(q.data(), D, 3);

    long inv_diffs = 0, bad_zero = 0, bf16_gt1ulp = 0;
    double max_norm = 0.0;
    for (int seq_len : {0, 1, 3, 4, 5, 15, 16, 17, 2047, 2048, 2049}) {
        std::vector<int> stream(seq_len);
        std::iota(stream.begin(), stream.end(), 0);
        std::vector<uint8_t> mine(seq_len, 1);
        std::vector<uint16_t> ref_bits;
        std::vector<float> o_f32;
        for (int S : {1, 2, 7, 16, 64}) {
            std::vector<float> f;
            const auto bits = xq_attend_row(qp, kv, stream, mine, XqRowCfg{S, 3, kScale}, exp2f_det, log2f_det, &f);
            if (ref_bits.empty()) { ref_bits = bits; o_f32 = f; }
            for (int d = 0; d < D; ++d) inv_diffs += (bits[d] != ref_bits[d]) ? 1 : 0;
            if (seq_len == 0) {
                for (int d = 0; d < D; ++d) bad_zero += (bits[d] != 0 || !std::isfinite(f[d])) ? 1 : 0;
            }
        }
        if (seq_len > 0) {
            const auto ref = fp64_ref_tokens(kv, q, stream);
            double ostd = 0;
            for (double x : ref) ostd = std::max(ostd, std::fabs(x));
            for (int d = 0; d < D; ++d) {
                max_norm = std::max(max_norm, std::fabs(o_f32[d] - ref[d]) / ostd);
                const uint16_t rb = xq_f32_to_bf16((float)ref[d]);
                const int ulp = std::abs((int)ref_bits[d] - (int)rb);
                if (ulp > 1) ++bf16_gt1ulp;
            }
        }
    }
    CHECK(bad_zero == 0, "seq_len=0 produced %ld non-zero or non-finite outputs", bad_zero);
    CHECK(inv_diffs == 0, "boundary seq_lens: %ld invariance diffs across S=1,2,7,16,64", inv_diffs);
    CHECK(max_norm < 2e-5, "boundary seq_lens: max |delta|/max|o| = %.3g >= 2e-5", max_norm);
    CHECK(bf16_gt1ulp == 0, "boundary seq_lens: %ld BF16 outputs > 1 ULP from bf16(FP64)", bf16_gt1ulp);
    std::printf("[boundary]   seq_len in {0,1,3,4,5,15,16,17,2047,2048,2049} x S={1,2,7,16,64}: "
                "ndiff=%ld, zero_err=%ld, bf16>1ulp=%ld, vs FP64 max|d|/max|o|=%.3g\n",
                inv_diffs, bad_zero, bf16_gt1ulp, max_norm);
}

// ---- 10. M5: |t| > 2^22 clamping parity with qwen4_qsa_xq_i8_q_digits ----------------------------------------------
static void test_q_clamp_bounds() {
    const int lim3 = 1 << 22;
    const int lim4 = 1 << 30;
    // Direct out-of-range inputs (|ldexp(x, 22 - e)| > 2^22) must clamp to +-2^22 so d0 stays in [-64, 64].
    const int pos_over = xq_quant_clamp(1.5f, 0, 3);
    const int neg_over = xq_quant_clamp(-1.5f, 0, 3);
    const int huge_pos = xq_quant_clamp(1e20f, 0, 3);
    const int huge_neg = xq_quant_clamp(-1e20f, 0, 3);
    const int inf_pos  = xq_quant_clamp(std::numeric_limits<float>::infinity(), 0, 3);
    const int inf_neg  = xq_quant_clamp(-std::numeric_limits<float>::infinity(), 0, 3);
    const int nan_val  = xq_quant_clamp(std::numeric_limits<float>::quiet_NaN(), 0, 3);
    const int pos_over4 = xq_quant_clamp(2.0f, 0, 4);
    const int neg_over4 = xq_quant_clamp(-2.0f, 0, 4);

    CHECK(pos_over == lim3 && neg_over == -lim3,
          "3-plane clamp failed for +-1.5 at e=0: got (%d, %d)", pos_over, neg_over);
    CHECK(huge_pos == lim3 && huge_neg == -lim3,
          "3-plane clamp failed for +-1e20 at e=0: got (%d, %d)", huge_pos, huge_neg);
    CHECK(inf_pos == lim3 && inf_neg == -lim3 && nan_val == 0,
          "3-plane clamp failed for non-finite inputs: got (%d, %d, %d)", inf_pos, inf_neg, nan_val);
    CHECK(pos_over4 == lim4 && neg_over4 == -lim4,
          "4-plane clamp failed for +-2.0 at e=0: got (%d, %d)", pos_over4, neg_over4);

    // Every clamped value splits with d0 in [-64, 64] and d1, d2 in [-128, 127].
    for (int t : {pos_over, neg_over, huge_pos, huge_neg}) {
        CHECK(split_ok(t, 3), "clamped 3-plane value %d failed digit bounds", t);
    }

    // End-to-end xq_q_digits on extreme BF16 magnitudes (including +-max finite BF16 and zeros).
    std::vector<uint16_t> q(D, 0);
    q[0] = 0x7f7fu;  // +max finite BF16
    q[1] = 0xff7fu;  // -max finite BF16
    q[2] = bf16_of(1.9921875f);
    const XqQPlanes qp = xq_q_digits(q.data(), D, 3);
    long bad_d0 = 0;
    for (int d = 0; d < D; ++d) {
        const int d0 = qp.d[(size_t)d];
        if (d0 < -64 || d0 > 64) ++bad_d0;
    }
    CHECK(bad_d0 == 0, "xq_q_digits produced %ld out-of-range d0 digits on extreme BF16 row", bad_d0);
    std::printf("[q-clamp]    |t| > 2^22 clamped to +-2^22 (and +-2^30 for 4-plane), d0 in [-64,64]: OK\n");
}

// ---- 11. H5/B1: shared-KV verify min_m dispatch gate and rollback invariants ---------------------------------------
static void test_shared_verify_min_m_gate() {
    using Fmt = QsaSharedVerifyFormat;
    const Fmt non_xq[] = {Fmt::Bf16, Fmt::Int4, Fmt::Manifold, Fmt::K8V4};
    const int kMaxBatch = 16;

    // Out of the box Int8Xq is off at every M, so INT8 verify uses the same per-row kernels as serial and multi-slot.
    for (int m : {1, 2, 4, 8, 16}) {
        CHECK(!qsa_shared_verify_allows(Fmt::Int8Xq, m, kMaxBatch, QsaSharedVerifyGate{}),
              "Int8Xq must be opt-in, but the default gate allows M=%d", m);
    }

    // Int8Xq opted in: all formats keep M=1 on the fast per-row kernel and activate at M >= 2.
    const QsaSharedVerifyGate def_gate{/*shared_kv_enabled=*/true, /*xq_i8_enabled=*/true, /*min_m_override=*/0};
    CHECK(qsa_shared_verify_min_m(Fmt::Int8Xq, 0) == 2, "Int8Xq default min_m must be 2");
    CHECK(!qsa_shared_verify_allows(Fmt::Int8Xq, 1, kMaxBatch, def_gate), "Int8Xq must keep M=1 on per-row kernel");
    CHECK(qsa_shared_verify_allows(Fmt::Int8Xq, 2, kMaxBatch, def_gate), "Int8Xq must allow M=2");
    CHECK(qsa_shared_verify_allows(Fmt::Int8Xq, 16, kMaxBatch, def_gate), "Int8Xq must allow M=16");
    CHECK(!qsa_shared_verify_allows(Fmt::Int8Xq, 0, kMaxBatch, def_gate), "M=0 must be rejected");
    CHECK(!qsa_shared_verify_allows(Fmt::Int8Xq, 17, kMaxBatch, def_gate), "M>max_batch must be rejected");

    for (Fmt f : non_xq) {
        CHECK(qsa_shared_verify_min_m(f, 0) == 2, "non-XQ format %d default min_m must be 2", (int)f);
        CHECK(!qsa_shared_verify_allows(f, 1, kMaxBatch, def_gate),
              "non-XQ format %d must keep M=1 on proven per-row kernel", (int)f);
        CHECK(qsa_shared_verify_allows(f, 2, kMaxBatch, def_gate),
              "non-XQ format %d must allow shared-KV verify at M=2", (int)f);
        CHECK(qsa_shared_verify_allows(f, 8, kMaxBatch, def_gate),
              "non-XQ format %d must allow shared-KV verify at M=8", (int)f);
        CHECK(!qsa_shared_verify_allows(f, 17, kMaxBatch, def_gate),
              "non-XQ format %d must reject M>max_batch", (int)f);
    }

    // Rollback 1: XE_DISABLE_3PLANE_INT8_ATTN=1 reverts Int8Xq only; other formats still activate at M >= 2.
    const QsaSharedVerifyGate no_xq{/*shared_kv_enabled=*/true, /*xq_i8_enabled=*/false, /*min_m_override=*/0};
    for (int m : {1, 2, 4, 8, 16}) {
        CHECK(!qsa_shared_verify_allows(Fmt::Int8Xq, m, kMaxBatch, no_xq),
              "XE_DISABLE_3PLANE_INT8_ATTN=1 must disable Int8Xq at M=%d", m);
    }
    for (Fmt f : non_xq) {
        CHECK(!qsa_shared_verify_allows(f, 1, kMaxBatch, no_xq),
              "XE_DISABLE_3PLANE_INT8_ATTN=1 must keep non-XQ format %d off at M=1", (int)f);
        CHECK(qsa_shared_verify_allows(f, 2, kMaxBatch, no_xq),
              "XE_DISABLE_3PLANE_INT8_ATTN=1 must leave non-XQ format %d active at M=2", (int)f);
    }

    // Rollback 2: XE_DISABLE_SHARED_KV_VERIFY=1 disables EVERY format at every M (restores baseline).
    const QsaSharedVerifyGate no_shared{/*shared_kv_enabled=*/false, /*xq_i8_enabled=*/true, /*min_m_override=*/0};
    for (Fmt f : {Fmt::Int8Xq, Fmt::Bf16, Fmt::Int4, Fmt::Manifold, Fmt::K8V4}) {
        for (int m : {1, 2, 8, 16}) {
            CHECK(!qsa_shared_verify_allows(f, m, kMaxBatch, no_shared),
                  "XE_DISABLE_SHARED_KV_VERIFY=1 must disable format %d at M=%d", (int)f, m);
        }
    }

    // Explicit XE_QSA_SPARSE_XMX_MIN_M override.
    const QsaSharedVerifyGate ov4{/*shared_kv_enabled=*/true, /*xq_i8_enabled=*/true, /*min_m_override=*/4};
    CHECK(!qsa_shared_verify_allows(Fmt::Int8Xq, 3, kMaxBatch, ov4), "override=4 must reject M=3");
    CHECK(qsa_shared_verify_allows(Fmt::Int8Xq, 4, kMaxBatch, ov4), "override=4 must allow M=4");
    CHECK(!qsa_shared_verify_allows(Fmt::Bf16, 3, kMaxBatch, ov4), "override=4 must reject BF16 M=3");
    CHECK(qsa_shared_verify_allows(Fmt::Bf16, 4, kMaxBatch, ov4), "override=4 must allow BF16 M=4");
    std::printf("[min-m-gate] Int8Xq opt-in; min_m=2 for every format; rollback & override gates: OK\n");
}

int main() {
    test_digits();
    test_q_exact();
    test_scores();
    test_attention();
    test_long_context();
    test_gqa12_two_pass();
    test_tree_verify_mask();
    test_boundary_seq_lens();
    test_q_clamp_bounds();
    test_shared_verify_min_m_gate();
    std::printf("%s: pass=%d fail=%d\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
