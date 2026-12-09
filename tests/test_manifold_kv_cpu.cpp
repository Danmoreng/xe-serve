// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU reference checks for the ManifoldKV row contract, Lloyd-Max codebooks, packing order,
// and the orthonormal FWHT-256 used by kernels/qwen4_kv_manifold.cl. No GPU or Level-Zero runtime
// (the header include only needs the usual Level-Zero development headers at compile time).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o /tmp/test_manifold_kv_cpu tests/test_manifold_kv_cpu.cpp
//   /tmp/test_manifold_kv_cpu
#include "../src/qwen4_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using xe2::Q4KvQuant;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

static constexpr float kCb2[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
static constexpr float kCb3[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};
static constexpr float kCb4[16] = {
    -2.7325926f, -2.0690169f, -1.6180494f, -1.2561598f,
    -0.9423438f, -0.6567580f, -0.3880492f, -0.1283978f,
     0.1283978f,  0.3880492f,  0.6567580f,  0.9423438f,
     1.2561598f,  1.6180494f,  2.0690169f,  2.7325926f
};
static constexpr float kCb5[32] = {
    -3.2607325f, -2.6911196f, -2.3177394f, -2.0287284f,
    -1.7872332f, -1.5762281f, -1.3863403f, -1.2118044f,
    -1.0487833f, -0.8945651f, -0.7471357f, -0.6049336f,
    -0.4666995f, -0.3313783f, -0.1980518f, -0.0658897f,
     0.0658897f,  0.1980518f,  0.3313783f,  0.4666995f,
     0.6049336f,  0.7471357f,  0.8945651f,  1.0487833f,
     1.2118044f,  1.3863403f,  1.5762281f,  1.7872332f,
     2.0287284f,  2.3177394f,  2.6911196f,  3.2607325f
};

static unsigned quant_2b(float z) {
    const float a = std::fabs(z);
    const unsigned hi = (a > 0.9815988f) ? 1u : 0u;
    return (z < 0.0f) ? (1u - hi) : (2u + hi);
}
static unsigned quant_3b(float z) {
    const float a = std::fabs(z);
    const unsigned p = (a < 1.0499573f) ? ((a < 0.5005497f) ? 0u : 1u)
                                      : ((a < 1.7479275f) ? 2u : 3u);
    return (z < 0.0f) ? (3u - p) : (4u + p);
}
static unsigned quant_4b(float z) {
    const float a = std::fabs(z);
    unsigned p;
    if (a < 1.0992518f) {
        if (a < 0.5224036f) p = (a < 0.2582235f) ? 0u : 1u;
        else                p = (a < 0.7995509f) ? 2u : 3u;
    } else {
        if (a < 1.84353315f) p = (a < 1.4371046f) ? 4u : 5u;
        else                 p = (a < 2.40080475f) ? 6u : 7u;
    }
    return (z < 0.0f) ? (7u - p) : (8u + p);
}
static unsigned quant_5b(float z) {
    const float a = std::fabs(z);
    unsigned lo = 16u, hi = 31u;
    while (lo < hi) {
        const unsigned mid = (lo + hi) >> 1;
        const float th = 0.5f * (kCb5[mid] + kCb5[mid + 1]);
        if (a > th) lo = mid + 1u;
        else hi = mid;
    }
    const unsigned p = lo - 16u;
    return (z < 0.0f) ? (15u - p) : (16u + p);
}

static void test_rows_and_names() {
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold2b, 256).data == 64);
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold3b, 256).data == 96);
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold4b, 256).data == 128);
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold5b, 256).data == 160);
    for (Q4KvQuant q : {Q4KvQuant::Manifold2b, Q4KvQuant::Manifold3b, Q4KvQuant::Manifold4b, Q4KvQuant::Manifold5b}) {
        CHECK(xe2::q4_kv_is_manifold(q));
        CHECK(xe2::q4_kv_row(q, 256).scale == sizeof(float));
    }
    CHECK(!xe2::q4_kv_is_manifold(Q4KvQuant::Bf16));
    CHECK(!xe2::q4_kv_is_manifold(Q4KvQuant::Int8));
    CHECK(!xe2::q4_kv_is_manifold(Q4KvQuant::Int4));
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold2b) == 2);
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold3b) == 3);
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold4b) == 4);
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold5b) == 5);
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold2b)) == "manifold_2b");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold3b)) == "manifold_3b");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold4b)) == "manifold_4b");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold5b)) == "manifold_5b");
}

template <int N>
static void check_codebook(const float (&cb)[N], unsigned (*qf)(float), const char* name) {
    double moment1 = 0.0;
    for (int i = 0; i < N; ++i) {
        moment1 += cb[i];
        if (i) CHECK(cb[i] > cb[i - 1]);
        CHECK(std::fabs(cb[i] + cb[N - 1 - i]) < 2e-6f);
    }
    CHECK(std::fabs(moment1) < 2e-5);
    int bad = 0;
    for (int k = 0; k <= 40000; ++k) {
        const float z = -4.0f + 8.0f * (float)k / 40000.0f;
        const unsigned got = qf(z);
        unsigned best = 0;
        for (unsigned i = 1; i < (unsigned)N; ++i) {
            if (std::fabs(z - cb[i]) < std::fabs(z - cb[best])) best = i;
        }
        if (got != best && std::fabs(std::fabs(z - cb[got]) - std::fabs(z - cb[best])) > 1e-6f) ++bad;
    }
    CHECK(bad == 0);
    std::printf("  %s codebook: nearest-centroid grid OK\n", name);
}

static void test_quantizers() {
    check_codebook<4>(kCb2, quant_2b, "2b");
    check_codebook<8>(kCb3, quant_3b, "3b");
    check_codebook<16>(kCb4, quant_4b, "4b");
    check_codebook<32>(kCb5, quant_5b, "5b");
    // 2b's branch-free decode permutation is exact Gray ordering, not a table lookup.
    for (unsigned q = 0; q < 4; ++q) {
        const unsigned m = (q ^ (q >> 1)) & 1u;
        const float mag = m ? 0.4527800f : 1.5104176f;
        const float dec = (q & 2u) ? mag : -mag;
        CHECK(std::fabs(dec - kCb2[q]) < 1e-7f);
    }
}

static void test_bitpacking() {
    std::mt19937 rng(123);
    for (int bits = 2; bits <= 5; ++bits) {
        const unsigned mask = (1u << bits) - 1u;
        const int bytes = bits;
        for (int trial = 0; trial < 200; ++trial) {
            unsigned q[8];
            for (auto& v : q) v = (unsigned)rng() & mask;
            uint64_t packed = 0;
            for (int i = 0; i < 8; ++i) packed |= (uint64_t)q[i] << (bits * i);
            uint8_t bytebuf[8] = {};
            for (int i = 0; i < bytes; ++i) bytebuf[i] = (uint8_t)(packed >> (8 * i));
            uint64_t reread = 0;
            for (int i = 0; i < bytes; ++i) reread |= (uint64_t)bytebuf[i] << (8 * i);
            for (int i = 0; i < 8; ++i) CHECK(((reread >> (bits * i)) & mask) == q[i]);
        }
    }
}

static void bfly8(float* v) {
    auto bf = [](float a, float b, float& x, float& y) { x = a + b; y = a - b; };
    for (int stride = 1; stride <= 4; stride <<= 1) {
        for (int i = 0; i < 8; ++i) {
            if ((i & stride) == 0) bf(v[i], v[i + stride], v[i], v[i + stride]);
        }
    }
}

static std::vector<float> fwht_sg16_model(const std::vector<float>& x) {
    float a[16][8], b[16][8];
    for (int l = 0; l < 16; ++l) {
        for (int j = 0; j < 8; ++j) {
            a[l][j] = x[l * 8 + j];
            b[l][j] = x[128 + l * 8 + j];
        }
        bfly8(a[l]);
        bfly8(b[l]);
    }
    for (int mask : {1, 2, 4, 8}) {
        float na[16][8], nb[16][8];
        for (int l = 0; l < 16; ++l) {
            const int p = l ^ mask;
            for (int j = 0; j < 8; ++j) {
                if (l & mask) {
                    na[l][j] = a[p][j] - a[l][j];
                    nb[l][j] = b[p][j] - b[l][j];
                } else {
                    na[l][j] = a[l][j] + a[p][j];
                    nb[l][j] = b[l][j] + b[p][j];
                }
            }
        }
        for (int l = 0; l < 16; ++l) for (int j = 0; j < 8; ++j) { a[l][j] = na[l][j]; b[l][j] = nb[l][j]; }
    }
    std::vector<float> out(256);
    for (int l = 0; l < 16; ++l) {
        for (int j = 0; j < 8; ++j) {
            out[l * 8 + j]       = (a[l][j] + b[l][j]) * 0.0625f;
            out[128 + l * 8 + j] = (a[l][j] - b[l][j]) * 0.0625f;
        }
    }
    return out;
}

static void test_fwht() {
    std::mt19937 rng(77);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (int trial = 0; trial < 16; ++trial) {
        std::vector<float> x(256);
        for (auto& v : x) v = norm(rng);
        const std::vector<float> got = fwht_sg16_model(x);
        double max_err = 0.0, energy_x = 0.0, energy_y = 0.0;
        for (int i = 0; i < 256; ++i) {
            float ref = 0.0f;
            for (int j = 0; j < 256; ++j) {
                const int parity = __builtin_popcount((unsigned)(i & j)) & 1;
                ref += (parity ? -x[j] : x[j]);
            }
            ref *= 0.0625f;
            max_err = std::max(max_err, (double)std::fabs(ref - got[i]));
            energy_x += (double)x[i] * x[i];
            energy_y += (double)got[i] * got[i];
        }
        CHECK(max_err < 2e-4);
        CHECK(std::fabs(energy_x - energy_y) < 1e-2);
        const std::vector<float> roundtrip = fwht_sg16_model(got);
        double rt_err = 0.0;
        for (int i = 0; i < 256; ++i) rt_err = std::max(rt_err, (double)std::fabs(roundtrip[i] - x[i]));
        CHECK(rt_err < 2e-4);
    }
}

int main() {
    test_rows_and_names();
    test_quantizers();
    test_bitpacking();
    test_fwht();
    if (g_fail == 0) std::printf("ALL PASSED: %d checks passed, 0 failed\n", g_pass);
    else std::printf("FAILED: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
