// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Muse Glimmer attention over the Q4 (gs=32) global KV: mg_gqa_prefill_q4_xmx_* and mg_gqa_splitkv_q4_xmx_*.
//   1. Every output row is compared with a double-precision CPU reference over the unrounded Q4 values.
//   2. A verify row must have the same bytes for any M, any row offset and both work-group shapes (serial = verify).
//   3. Rows past the last position hold NaN scales and must not show up.
//   4. Tiny softmax weights must contribute even at 32K context.
//   5. With --time, wall time per attention call, averaged over four calls per sync.
//
// g++ -std=c++20 -O2 -Isrc tests/test_muse_q4_attn_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_muse_q4_attn
// ./check_muse_q4_attn <kernel_directory> [device_index] [--time]

#include "l0_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

namespace {
constexpr int kHq = 32, kHkv = 2, kHd = 128, kGqa = kHq / kHkv;
constexpr int kLongContext = 32768;
constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)

uint16_t bf16(float f) { // round to nearest even
    uint32_t b;
    std::memcpy(&b, &f, 4);
    b += 0x7fffu + ((b >> 16) & 1u);
    return (uint16_t)(b >> 16);
}
float from_bf16(uint16_t v) { const uint32_t b = uint32_t(v) << 16; float f; std::memcpy(&f, &b, 4); return f; }
uint16_t half_bits(float f) { // normal range only
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t s = (b >> 16) & 0x8000u;
    const int e = int((b >> 23) & 255u) - 112;
    if (e <= 0) return (uint16_t)s;
    return (uint16_t)(s | (uint32_t(e) << 10) | ((b >> 13) & 0x3ffu));
}
float from_half(uint16_t h) {
    const int e = (h >> 10) & 31;
    const float m = e ? std::ldexp(1.0f + float(h & 1023) / 1024.0f, e - 15) : 0.0f;
    return (h & 0x8000) ? -m : m;
}

struct Side { // one of K, V: nibbles [t][hkv][64 B], scale and offset [t][hkv][4]
    std::vector<uint8_t> q;
    std::vector<uint16_t> sc, off;
    uint8_t* dq = nullptr;
    uint16_t *dsc = nullptr, *doff = nullptr;
    float at(int t, int hk, int d) const {
        const size_t r = size_t(t) * kHkv + hk;
        const int n = (q[r * 64 + d / 2] >> ((d & 1) * 4)) & 15;
        const float s = from_half(sc[r * 4 + d / 32]);
        return std::fma(float(n), s, from_half(off[r * 4 + d / 32]) * s);
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_directory> [device_index] [--time]\n", argv[0]);
        return 2;
    }
    const bool timing = std::string(argv[argc - 1]) == "--time";
    const int max_pos = timing ? 131072 : 6000, max_m = timing ? 1024 : 300;
    L0Runtime rt(argc > 2 && argv[2][0] != '-' ? std::atoi(argv[2]) : 0);
    auto mod = rt.load_module(argv[1], "muse_glimmer_ops",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    auto mod128 = rt.load_module(argv[1], "muse_glimmer_ops_decode128",
                                 "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");
    auto pre8 = rt.get_kernel(mod, "mg_gqa_prefill_q4_xmx_d128");
    auto pre16 = rt.try_get_kernel(mod, "mg_gqa_prefill_q4_xmx_r16_d128");
    auto ver8 = rt.try_get_kernel(mod, "mg_gqa_splitkv_q4_xmx_d128");
    auto ver16 = rt.try_get_kernel(mod, "mg_gqa_splitkv_q4_xmx_r16_d128");
    auto old4 = rt.get_kernel(mod128, "mg_gqa_splitkv_s1_q4_m4_d128");
    auto old1 = rt.get_kernel(mod128, "mg_gqa_splitkv_s1_q4_d128");
    auto s2 = rt.get_kernel(mod128, "mg_gqa_splitkv_s2_bf16");

    std::mt19937_64 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    const size_t rows = size_t(max_pos + max_m) * kHkv;
    Side K, V;
    for (Side* s : {&K, &V}) {
        s->q.resize(rows * 64);
        for (size_t i = 0; i + 8 <= s->q.size(); i += 8) { const uint64_t r = rng(); std::memcpy(&s->q[i], &r, 8); }
        s->sc.resize(rows * 4);
        s->off.resize(rows * 4);
        for (auto& x : s->sc) x = half_bits(0.05f + 0.25f * uni(rng));
        for (auto& x : s->off) x = half_bits(-7.5f + 2.0f * (uni(rng) - 0.5f));
        // Keep the original random samples, then make room for the long-context case.
        const size_t capacity = std::max(rows, size_t(kLongContext) * kHkv);
        s->q.resize(capacity * 64);
        s->sc.resize(capacity * 4);
        s->off.resize(capacity * 4);
        s->dq = static_cast<uint8_t*>(rt.alloc_device(s->q.size(), 64));
        s->dsc = static_cast<uint16_t*>(rt.alloc_device(s->sc.size() * 2, 64));
        s->doff = static_cast<uint16_t*>(rt.alloc_device(s->off.size() * 2, 64));
        rt.h2d(s->dq, s->q.data(), s->q.size());
        rt.sync();
    }
    std::vector<uint16_t> qh(size_t(max_m) * kHq * kHd);
    for (auto& x : qh) x = bf16(normal(rng) * 0.6f);
    auto* q = static_cast<uint16_t*>(rt.alloc_device(qh.size() * 2, 64));
    auto* o = static_cast<uint16_t*>(rt.alloc_device(qh.size() * 2, 64));
    const size_t parts = size_t(16) * kHq * 32;
    auto* pm = static_cast<float*>(rt.alloc_device(parts * 4, 64));
    auto* pl = static_cast<float*>(rt.alloc_device(parts * 4, 64));
    auto* po = static_cast<float*>(rt.alloc_device(parts * kHd * 4, 64));
    rt.h2d(q, qh.data(), qh.size() * 2);
    rt.sync();

    // Uploads scales with NaN past row `end`.
    auto limit = [&](int end) {
        for (Side* s : {&K, &V}) {
            for (auto [dev, src] : {std::pair{s->dsc, &s->sc}, std::pair{s->doff, &s->off}}) {
                std::vector<uint16_t> img(*src);
                std::fill(img.begin() + (long)std::min(img.size(), size_t(end) * kHkv * 4), img.end(), uint16_t(0x7e00));
                rt.h2d(dev, img.data(), img.size() * 2);
                rt.sync();
            }
        }
    };
    enum Kind { Pre8, Pre16, Ver8, Ver16, Old };
    // q rows [m0, m0 + M) at positions pos .. pos + M - 1
    auto launch = [&](Kind k, int m0, int M, int pos) {
        const uint16_t* qp = q + size_t(m0) * kHq * kHd;
        if (k == Pre8 || k == Pre16) {
            const int r = k == Pre8 ? 8 : 16;
            rt.launch(k == Pre8 ? pre8 : pre16, (uint32_t)((M + r - 1) / r), kHkv, 1, (uint32_t)(32 * r), 1, 1,
                      qp, K.dq, K.dsc, K.doff, V.dq, V.dsc, V.doff, o, M, kHq, kHkv, pos, kScale);
            return;
        }
        if (k == Old && M == 1)
            rt.launch(old1, kHkv, 32, 1, 256, 1, 1, qp, K.dq, K.dsc, K.doff, V.dq, V.dsc, V.doff, pm, pl, po, 1, kHq, kHkv, pos, kScale, 32);
        else if (k == Old)
            rt.launch(old4, kHkv, 32, (uint32_t)(M + 3) / 4, 256, 1, 1, qp, K.dq, K.dsc, K.doff, V.dq, V.dsc, V.doff, pm, pl, po,
                      M, kHq, kHkv, pos, kScale, 32);
        else {
            const int r = k == Ver8 ? 8 : 16;
            rt.launch(k == Ver8 ? ver8 : ver16, (uint32_t)((M + r - 1) / r), kHkv, 32, (uint32_t)(32 * r), 1, 1,
                      qp, K.dq, K.dsc, K.doff, V.dq, V.dsc, V.doff, pm, pl, po, M, kHq, kHkv, pos, kScale, 32);
        }
        rt.launch(s2, kHq, (uint32_t)M, 1, 16, 1, 1, pm, pl, po, o, M, kHq, 32);
    };
    auto run = [&](Kind k, int m0, int M, int pos) {
        std::vector<uint16_t> out(size_t(M) * kHq * kHd, 0x7fc0);
        rt.h2d(o, out.data(), out.size() * 2);
        launch(k, m0, M, pos);
        rt.d2h(out.data(), o, out.size() * 2);
        rt.sync();
        return out;
    };

    if (timing) {
        limit(max_pos + max_m);
        const char* names[] = {"prefill r8", "prefill r16", "verify r8", "verify r16", "verify old"};
        for (int pos : {2000, 27000, 60000, 120000}) {
            for (auto [k, M] : {std::pair{Pre8, 1024}, {Pre16, 1024}, {Old, 1}, {Ver8, 1}, {Old, 8}, {Ver8, 8}, {Ver16, 8}, {Old, 16}, {Ver8, 16}, {Ver16, 16}}) {
                if ((k == Pre16 && !pre16) || (k == Ver8 && !ver8) || (k == Ver16 && !ver16)) continue;
                std::vector<double> t;
                for (int i = 0; i < 7; ++i) {
                    rt.sync();
                    const auto a = std::chrono::steady_clock::now();
                    for (int j = 0; j < 4; ++j) launch(k, 0, M, pos);
                    rt.sync();
                    t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 4);
                }
                std::sort(t.begin(), t.end());
                std::printf("pos %6d  M %4d  %-12s %9.1f us  (min %.1f)\n", pos, M, names[k], t[3], t[0]);
            }
        }
        return 0;
    }

    int cases = 0, failed = 0;
    auto expect = [&](bool ok, const char* what, int M, int pos, double val) {
        ++cases;
        if (ok) return;
        if (++failed <= 12) std::printf("[FAIL] %s: M=%d pos=%d (%g)\n", what, M, pos, val);
    };
    // Largest row error relative to the row's norm.
    std::vector<float> kf, vf;
    auto error = [&](const std::vector<uint16_t>& out, int m0, int M, int pos) {
        double worst = 0;
        for (int m = 0; m < M; m += std::max(1, M / 5)) {
            const int n = pos + m + 1;
            for (int hq : {0, 7, 15, 16, 31}) {
                const int hk = hq / kGqa;
                std::vector<double> s(n);
                double mx = -1e300, l = 0;
                for (int t = 0; t < n; ++t) {
                    double a = 0;
                    for (int d = 0; d < kHd; ++d)
                        a += double(from_bf16(qh[(size_t(m0 + m) * kHq + hq) * kHd + d])) * kf[(size_t(t) * kHkv + hk) * kHd + d];
                    s[t] = a * kScale;
                    mx = std::max(mx, s[t]);
                }
                std::vector<double> r(kHd, 0.0);
                for (int t = 0; t < n; ++t) {
                    const double p = std::exp(s[t] - mx);
                    l += p;
                    for (int d = 0; d < kHd; ++d) r[d] += p * vf[(size_t(t) * kHkv + hk) * kHd + d];
                }
                double e = 0, nn = 0;
                for (int d = 0; d < kHd; ++d) {
                    const double g = from_bf16(out[(size_t(m) * kHq + hq) * kHd + d]), w = r[d] / l;
                    e += (g - w) * (g - w);
                    nn += w * w;
                }
                const double rel = std::sqrt(e / nn);
                worst = std::max(worst, std::isfinite(rel) ? rel : 1e9);
            }
        }
        return worst;
    };
    kf.resize(rows * kHd);
    vf.resize(rows * kHd);
    for (size_t r = 0; r < rows; ++r)
        for (int d = 0; d < kHd; ++d) {
            kf[r * kHd + d] = K.at(int(r / kHkv), int(r % kHkv), d);
            vf[r * kHd + d] = V.at(int(r / kHkv), int(r % kHkv), d);
        }
    double worst_new = 0, worst_old = 0;
    for (int pos : {0, 3, 15, 16, 500, 511, 513, 5111}) {
        for (int M : {1, 2, 7, 8, 9, 15, 16}) {
            limit(pos + M);
            const auto a = run(Ver8, 0, M, pos), b = run(Ver16, 0, M, pos);
            const double e = error(a, 0, M, pos), eo = error(run(Old, 0, M, pos), 0, M, pos);
            worst_new = std::max(worst_new, e);
            worst_old = std::max(worst_old, eo);
            expect(e < 6e-3, "verify error", M, pos, e);
            expect(a == b, "work-group shapes differ", M, pos, 0);
            const size_t row = size_t(kHq) * kHd;
            for (int m : {0, M / 2, M - 1}) {
                const auto one = run(Ver8, m, 1, pos + m);
                expect(std::equal(one.begin(), one.end(), a.begin() + long(m * row)), "M=1 row differs from verify row", M, pos + m, 0);
            }
        }
        for (int M : {17, 40, 129, 300}) {
            limit(pos + M);
            const auto a = run(Pre8, 0, M, pos), b = run(Pre16, 0, M, pos);
            const double e = error(a, 0, M, pos);
            worst_new = std::max(worst_new, e);
            expect(e < 6e-3, "prefill error", M, pos, e);
            expect(a == b, "prefill work-group shapes differ", M, pos, 0);
        }
    }
    // One K=1 in the first tile of each round-robin split, K=0 elsewhere.
    // The resulting score gap (~17.85) makes each nonpeak weight round to
    // zero in unscaled FP16. Even V dimensions isolate their combined mass,
    // odd ones isolate the peaks. All inputs are exactly representable.
    constexpr int peaks = 32;
    std::fill(qh.begin(), qh.end(), bf16(1.578125f));
    for (Side* s : {&K, &V}) {
        std::fill(s->sc.begin(), s->sc.end(), half_bits(1.f));
        std::fill(s->off.begin(), s->off.end(), half_bits(0.f));
    }
    for (int t = 0; t < kLongContext; ++t) {
        const bool peak = t % 16 == 0 && t / 16 < peaks;
        const size_t off = size_t(t) * kHkv * 64;
        std::fill_n(K.q.begin() + off, kHkv * 64, peak ? 0x11 : 0x00);
        std::fill_n(V.q.begin() + off, kHkv * 64, peak ? 0x10 : 0x01);
    }
    rt.h2d(q, qh.data(), qh.size() * 2);
    for (Side* s : {&K, &V}) rt.h2d(s->dq, s->q.data(), s->q.size());
    rt.sync();
    limit(kLongContext);
    const double gap = double(from_bf16(qh[0])) * kHd * kScale;
    for (int M : {1, 16}) {
        const int pos = kLongContext - M;
        for (auto [kind, name] : {std::pair{Pre8, "tail prefill r8"}, {Pre16, "tail prefill r16"},
                                 {Ver8, "tail verify r8"}, {Ver16, "tail verify r16"}}) {
            const auto out = run(kind, 0, M, pos);
            double worst = 0;
            for (int m = 0; m < M; ++m) {
                const double tail = (pos + m + 1 - peaks) * std::exp(-gap);
                for (int i = 0; i < kHq * kHd; ++i) {
                    const double ref = (i % 2 ? peaks : tail) / (peaks + tail);
                    const double got = from_bf16(out[size_t(m) * kHq * kHd + i]);
                    worst = std::max(worst, std::isfinite(got) ? std::abs(got / ref - 1) : 1e9);
                }
            }
            expect(worst < 6e-3, name, M, pos, worst);
        }
    }
    std::printf("worst relative row error: new %.2e, old scalar verify %.2e\n", worst_new, worst_old);
    if (failed) {
        std::printf("[FAIL] %d of %d checks\n", failed, cases);
        return 1;
    }
    std::printf("[PASS] Muse Q4 KV attention: %d checks\n", cases);
    return 0;
}
