// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU accuracy test for --kv-quant int4 (kernels/qwen4_kv_int4.cl): attention output with BF16 KV vs
// INT8 KV vs packed group-32 INT4 KV on synthetic RMS-normed, partially rotated Q/K and heavy-tailed V.
// The quantizers repeat the store kernels' arithmetic. Synthetic data: it ranks the formats, it does
// not measure model quality.
//
//   g++ -std=c++20 -O2 tests/test_kv_int4_cpu.cpp -o /tmp/test_kv_int4_cpu && /tmp/test_kv_int4_cpu
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int D = 256;      // head_dim
constexpr int kGroup = 32;  // dims per INT4 scale
constexpr int kKeys = 2048; // dense decode window / sparse top-512 groups
constexpr int kQueries = 256;

using Vec = std::vector<float>;

float bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&f, &u, 4);
    return f;
}

// vstore_half_rtp for x >= 0: the smallest FP16 value >= x.
float half_round_up(float x) {
    if (x <= 0.0f) return 0.0f;
    int e = 0;
    std::frexp(x, &e);
    const float ulp = std::ldexp(1.0f, std::max(e - 1, -14) - 10);
    return std::min(std::ceil(x / ulp) * ulp, 65504.0f);
}

struct Int4Group {
    uint8_t bytes[kGroup / 2];
    float scale;
};

Int4Group pack_int4(const float* x, int n) {
    Int4Group g{};
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    g.scale = half_round_up(amax / 7.0f);
    const float inv = g.scale > 0.0f ? 1.0f / g.scale : 0.0f;
    for (int i = 0; i < n; ++i) {
        const int q = (int)std::clamp(std::nearbyint(x[i] * inv), -7.0f, 7.0f);
        g.bytes[i / 2] |= (uint8_t)((q + 8) << (4 * (i & 1)));
    }
    return g;
}

float unpack_int4(const Int4Group& g, int i) {
    return (float)((int)((g.bytes[i / 2] >> (4 * (i & 1))) & 0xF) - 8) * g.scale;
}

// Store a 256-dim row in a format and read it back.
Vec as_bf16(const Vec& x) {
    Vec y(D);
    for (int d = 0; d < D; ++d) y[d] = bf16(x[d]);
    return y;
}

Vec as_int8(const Vec& x) { // one FP32 scale per head, as qwen4_qkv_gate_norm_rope_store_i8
    float amax = 0.0f;
    for (float v : x) amax = std::max(amax, std::fabs(v));
    const float s = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    Vec y(D);
    for (int d = 0; d < D; ++d) y[d] = std::clamp(std::nearbyint(x[d] * inv), -127.0f, 127.0f) * s;
    return y;
}

Vec as_int4_group32(const Vec& x) {
    Vec y(D);
    for (int g = 0; g < D / kGroup; ++g) {
        const Int4Group p = pack_int4(x.data() + g * kGroup, kGroup);
        for (int i = 0; i < kGroup; ++i) y[g * kGroup + i] = unpack_int4(p, i);
    }
    return y;
}

Vec as_int4_per_head(const Vec& x) { // comparison only: one scale for all 256 dims
    float amax = 0.0f;
    for (float v : x) amax = std::max(amax, std::fabs(v));
    const float s = half_round_up(amax / 7.0f), inv = s > 0.0f ? 1.0f / s : 0.0f;
    Vec y(D);
    for (int d = 0; d < D; ++d) y[d] = std::clamp(std::nearbyint(x[d] * inv), -7.0f, 7.0f) * s;
    return y;
}

// Channel statistics shared by every token of a head: log-normal gains plus a few large outlier channels.
struct Channels {
    Vec gain, norm_w;
    Channels(std::mt19937& rng, int outliers, float outlier_gain) : gain(D), norm_w(D) {
        std::normal_distribution<float> n(0.0f, 1.0f);
        for (int d = 0; d < D; ++d) {
            gain[d] = std::exp(0.5f * n(rng));
            norm_w[d] = 0.1f * n(rng);
        }
        for (int i = 0; i < outliers; ++i) gain[rng() % D] *= outlier_gain;
    }
    Vec sample(std::mt19937& rng) const {
        std::student_t_distribution<float> t(4.0f);
        Vec x(D);
        for (int d = 0; d < D; ++d) x[d] = gain[d] * t(rng);
        return x;
    }
};

Vec rms_norm(Vec x, const Vec& w) {
    float sq = 0.0f;
    for (float v : x) sq += v * v;
    const float inv = 1.0f / std::sqrt(sq / (float)D + 1e-6f);
    for (int d = 0; d < D; ++d) x[d] = bf16(x[d] * inv * (1.0f + w[d]));
    return x;
}

// Qwen4 partial RoPE: dims i and i + 32 for i < 32.
Vec rope(Vec x, int pos) {
    for (int i = 0; i < 32; ++i) {
        const float a = (float)pos / std::pow(1.0e6f, (float)i / 32.0f);
        const float cs = std::cos(a), sn = std::sin(a), x0 = x[i], x1 = x[i + 32];
        x[i] = x0 * cs - x1 * sn;
        x[i + 32] = x1 * cs + x0 * sn;
    }
    return x;
}

struct Attention {
    std::vector<double> p, o;
};

Attention attend(const Vec& q, const std::vector<Vec>& K, const std::vector<Vec>& V) {
    Attention a{std::vector<double>(K.size()), std::vector<double>(D, 0.0)};
    double mx = -1e300, l = 0.0;
    for (size_t t = 0; t < K.size(); ++t) {
        float s = 0.0f;
        for (int d = 0; d < D; ++d) s += q[d] * K[t][d];
        a.p[t] = (double)s / 16.0; // 1 / sqrt(256)
        mx = std::max(mx, a.p[t]);
    }
    for (double& p : a.p) { p = std::exp(p - mx); l += p; }
    for (size_t t = 0; t < K.size(); ++t) {
        a.p[t] /= l;
        for (int d = 0; d < D; ++d) a.o[d] += a.p[t] * V[t][d];
    }
    return a;
}

double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (int d = 0; d < D; ++d) { ab += a[d] * b[d]; aa += a[d] * a[d]; bb += b[d] * b[d]; }
    return ab / std::sqrt(aa * bb);
}

struct Stats {
    double cos_sum = 0, cos_min = 1, dp_max = 0;
    int n = 0;
    double mean() const { return cos_sum / n; }
    void add(const Attention& got, const Attention& ref) {
        const double c = cosine(got.o, ref.o);
        cos_sum += c;
        cos_min = std::min(cos_min, c);
        for (size_t t = 0; t < ref.p.size(); ++t) dp_max = std::max(dp_max, std::fabs(got.p[t] - ref.p[t]));
        ++n;
    }
};

using Store = Vec (*)(const Vec&);
struct Format { const char* name; Store store; };
constexpr Format kFormats[] = {{"int8 (per head)", as_int8},
                               {"int4 group-32", as_int4_group32},
                               {"int4 per head", as_int4_per_head}};
constexpr int kNumFormats = 3;

struct Result { Stats s[kNumFormats]; double p_top = 0; };

// focus = 0: queries unrelated to the keys (diffuse attention).
// focus > 0: each query is mixed with one stored key (concentrated attention).
Result run_regime(float focus, int outliers, float outlier_gain) {
    std::mt19937 rng(20261208);
    const Channels ck(rng, outliers, outlier_gain), cq(rng, outliers, outlier_gain), cv(rng, outliers, outlier_gain);
    std::vector<Vec> K, V;
    for (int t = 0; t < kKeys; ++t) {
        K.push_back(rope(rms_norm(ck.sample(rng), ck.norm_w), t));
        V.push_back(cv.sample(rng));
    }
    auto stored = [&](const std::vector<Vec>& x, Store f) {
        std::vector<Vec> y;
        for (const Vec& r : x) y.push_back(f(r));
        return y;
    };
    const auto Kb = stored(K, as_bf16), Vb = stored(V, as_bf16);
    std::vector<Vec> Kq[kNumFormats], Vq[kNumFormats];
    for (int f = 0; f < kNumFormats; ++f) {
        Kq[f] = stored(K, kFormats[f].store);
        Vq[f] = stored(V, kFormats[f].store);
    }
    Result r;
    for (int i = 0; i < kQueries; ++i) {
        Vec q = rope(rms_norm(cq.sample(rng), cq.norm_w), kKeys);
        if (focus > 0.0f) {
            const Vec& target = K[rng() % kKeys];
            for (int d = 0; d < D; ++d) q[d] = bf16((1.0f - focus) * q[d] + focus * target[d]);
        }
        const Attention ref = attend(q, Kb, Vb); // BF16 KV = today's default
        r.p_top += *std::max_element(ref.p.begin(), ref.p.end()) / kQueries;
        for (int f = 0; f < kNumFormats; ++f) r.s[f].add(attend(q, Kq[f], Vq[f]), ref);
    }
    return r;
}

void test_pack_round_trip() {
    float x[kGroup];
    for (int i = 0; i < kGroup; ++i) x[i] = (float)(i % 15 - 7); // every level, amax = 7 -> scale = 1
    const Int4Group g = pack_int4(x, kGroup);
    assert(g.scale == 1.0f);
    for (int i = 0; i < kGroup; ++i) assert(unpack_int4(g, i) == x[i]);

    const float zero[kGroup] = {};
    const Int4Group z = pack_int4(zero, kGroup);
    assert(z.scale == 0.0f);
    for (int i = 0; i < kGroup; ++i) assert(z.bytes[i / 2] == 0x88 && unpack_int4(z, i) == 0.0f);

    // The round-up scale never clips: every element is within half a step.
    std::mt19937 rng(7);
    std::student_t_distribution<float> t(3.0f);
    for (int it = 0; it < 20000; ++it) {
        const float mag = std::pow(10.0f, (float)(it % 7) - 3.0f);
        for (float& v : x) v = mag * t(rng);
        const Int4Group p = pack_int4(x, kGroup);
        for (int i = 0; i < kGroup; ++i) assert(std::fabs(unpack_int4(p, i) - x[i]) <= 0.5f * p.scale * 1.0001f);
    }
}

} // namespace

int main() {
    test_pack_round_trip();

    // Per (token, KV head), K + V: BF16 vs packed INT4 + 8 FP16 scales each.
    constexpr int bf16_bytes = 2 * D * 2, int4_bytes = 2 * (D / 2 + D / kGroup * 2);
    static_assert(bf16_bytes == 1024 && int4_bytes == 288);
    // Qwen4-35B-A3B: 11 KV layers (10 QSA + MTP), 2 KV heads, plus 32 B/token/layer of indexer keys.
    constexpr int per_token = 11 * (2 * int4_bytes + 32);
    static_assert(per_token == 6688);
    std::printf("KV bytes/token (11 layers incl. indexer keys): bf16 %d, int4 %d (%.2fx smaller)\n",
                11 * (2 * bf16_bytes + 32), per_token, (double)(11 * (2 * bf16_bytes + 32)) / per_token);
    std::printf("int4 KV at 32K / 128K / 256K / 1M tokens: %.0f MiB / %.0f MiB / %.2f GiB / %.2f GiB\n\n",
                32768.0 * per_token / (1 << 20), 131072.0 * per_token / (1 << 20),
                262144.0 * per_token / (1 << 30), 1048576.0 * per_token / (1 << 30));

    struct Regime { const char* name; float focus; int outliers; float gain; };
    const Regime regimes[] = {{"diffuse", 0.0f, 0, 1.0f},
                              {"diffuse + outlier channels", 0.0f, 6, 12.0f},
                              {"concentrated", 0.5f, 0, 1.0f},
                              {"concentrated + outlier channels", 0.5f, 6, 12.0f}};
    std::printf("Reference = BF16 KV. %d keys, %d queries per regime.\n", kKeys, kQueries);
    std::printf("Targets: min cosine > 0.999, max |attention probability error| < 1e-3.\n");
    for (const Regime& rg : regimes) {
        const Result r = run_regime(rg.focus, rg.outliers, rg.gain);
        std::printf("\n%s (mean top-1 probability %.3f)\n", rg.name, r.p_top);
        for (int f = 0; f < kNumFormats; ++f) {
            const Stats& s = r.s[f];
            const bool met = s.cos_min > 0.999 && s.dp_max < 1e-3;
            std::printf("  %-16s cosine mean %.5f min %.5f | max dp %.2e | targets %s\n",
                        kFormats[f].name, s.mean(), s.cos_min, s.dp_max, met ? "MET" : "NOT MET");
        }
        // Regression floors, not quality claims.
        const Stats &i8 = r.s[0], &g32 = r.s[1], &head = r.s[2];
        assert(i8.mean() > 0.999);
        assert(g32.mean() > 0.97);
        assert(i8.mean() >= g32.mean());
        assert(g32.mean() >= head.mean());
    }
    std::printf("\ntest_kv_int4_cpu: PASS (packing, sizes and regression floors; see the table for the targets)\n");
    return 0;
}
