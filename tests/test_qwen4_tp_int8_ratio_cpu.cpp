// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests for --tp-ratio planning and the INT8 TP prefill collective (no GPU, no Level Zero).
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_tp_int8_ratio_cpu.cpp -o /tmp/test_qwen4_tp_int8_ratio_cpu
//
// The INT8 oracle below restates qwen4_tp_quant_bf16_to_i8_blk128 and qwen4_tp_dequant_add_i8_blk128_bf16
// (kernels/qwen4_ops.cl) on the wire format documented in src/qwen4_tp_int8.hpp.
#include "../src/qwen4_tp_int8.hpp"
#include "../src/qwen4_tp_pipeline.hpp"
#include "../src/qwen4_tp_ratio.hpp"
#include "qwen4_tp_pipeline_sim.hpp"
#include <algorithm>
#include <array>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++failures;
    }
}
#define CHECK(x) check((x), #x, __LINE__)

template <class F>
bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// ---------------------------------------------------------------- BF16 helpers (kernel semantics)
float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

// ---------------------------------------------------------------- INT8 oracle
// Encodes one rank's n BF16 elements into the wire region; returns true when any input was NaN/Inf
// (the kernel stores err_flag = kQ4TpErrInt8NonFinite).
bool quantize_region(const std::vector<uint16_t>& src, std::vector<uint8_t>& region) {
    const size_t n = src.size();
    region.assign(xe2::q4_tp_int8_wire_bytes(n), 0);
    bool bad = false;
    for (size_t b = 0; b < n / xe2::kQ4TpInt8Block; ++b) {
        float amax = 0.0f;
        bool blk_bad = false;
        for (int i = 0; i < xe2::kQ4TpInt8Block; ++i) {
            const float v = bf16_to_f32(src[b * 128 + i]);
            if (std::isfinite(v)) amax = std::fmax(amax, std::fabs(v));
            else blk_bad = true;
        }
        bad |= blk_bad;
        float scale = amax / 127.0f;
        float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        if (!std::isfinite(inv)) { inv = 0.0f; scale = 0.0f; }
        for (int i = 0; i < xe2::kQ4TpInt8Block; ++i) {
            const float v = bf16_to_f32(src[b * 128 + i]);
            float q = 0.0f;
            if (std::isfinite(v)) {
                const volatile float prod = v * inv; // single rounding, as FP_CONTRACT OFF in the kernel
                q = std::fmin(std::fmax(std::nearbyint(prod), -127.0f), 127.0f);
            }
            region[b * 128 + i] = (uint8_t)(int8_t)(int)q;
        }
        std::memcpy(&region[xe2::q4_tp_int8_scale_offset(n) + b * 4], &scale, 4);
    }
    return bad;
}

// Rank-ordered FP32 dequant + sum over every rank's region, rounded to BF16.
std::vector<uint16_t> dequant_sum(const std::vector<std::vector<uint8_t>>& regions, size_t n) {
    std::vector<uint16_t> out(n);
    for (size_t e = 0; e < n; ++e) {
        float acc = 0.0f;
        for (const auto& reg : regions) {
            float sc;
            std::memcpy(&sc, &reg[xe2::q4_tp_int8_scale_offset(n) + (e / 128) * 4], 4);
            const volatile float term = (float)(int8_t)reg[e] * sc;
            acc += term;
        }
        out[e] = f32_to_bf16(acc);
    }
    return out;
}

// Exact BF16 all-reduce reference (qwen4_tp_ar_large_reduce_bf16): FP32 rank-ordered sum, BF16 round.
std::vector<uint16_t> exact_sum(const std::vector<std::vector<uint16_t>>& parts) {
    std::vector<uint16_t> out(parts[0].size());
    for (size_t e = 0; e < out.size(); ++e) {
        float acc = 0.0f;
        for (const auto& p : parts) acc += bf16_to_f32(p[e]);
        out[e] = f32_to_bf16(acc);
    }
    return out;
}

double cosine(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = bf16_to_f32(a[i]), y = bf16_to_f32(b[i]);
        ab += x * y; aa += x * x; bb += y * y;
    }
    return ab / std::sqrt(aa * bb);
}

std::vector<uint16_t> random_bf16(size_t n, std::mt19937& rng, float sigma) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_bf16(d(rng));
    return v;
}

// Full TP=2 collective through the oracle: each rank quantizes its own partial, regions are exchanged,
// each rank dequant-sums all regions. Returns rank 0's result after checking rank 1 matches bit-for-bit.
std::vector<uint16_t> int8_allreduce(const std::vector<std::vector<uint16_t>>& parts, bool* bad = nullptr) {
    const size_t n = parts[0].size();
    std::vector<std::vector<uint8_t>> regions(parts.size());
    bool any_bad = false;
    for (size_t r = 0; r < parts.size(); ++r) any_bad |= quantize_region(parts[r], regions[r]);
    if (bad) *bad = any_bad;
    const auto rank0 = dequant_sum(regions, n);
    const auto rank1 = dequant_sum(regions, n); // rank 1 reads the identical bytes in the same rank order
    CHECK(rank0 == rank1);
    return rank0;
}

// ---------------------------------------------------------------- INT8 SP RS/AG oracles
// Restates qwen4_tp_quant_slice_i8_blk128 (kernels/qwen4_ops.cl): quantizes `src` to `region` and,
// when write_self_deq is true (AG), writes the dequantized BF16 back to `src` in place.
bool quantize_slice(std::vector<uint16_t>& src, std::vector<uint8_t>& region, bool write_self_deq) {
    const bool bad = quantize_region(src, region);
    if (write_self_deq) {
        const size_t n = src.size();
        for (size_t e = 0; e < n; ++e) {
            float sc;
            std::memcpy(&sc, &region[xe2::q4_tp_int8_scale_offset(n) + (e / 128) * 4], 4);
            const volatile float term = (float)(int8_t)region[e] * sc;
            src[e] = f32_to_bf16(term);
        }
    }
    return bad;
}

// Restates qwen4_tp_rs_dequant_sum2_i8_bf16 (kernels/qwen4_ops.cl): exact BF16 self partial + dequantized
// peer INT8 partial in ascending rank order (rank 0 then rank 1) in FP32, rounded to BF16.
bool rs_dequant_sum2(std::vector<uint16_t>& own_buf, const std::vector<uint8_t>& peer_reg, int rank) {
    const size_t n = own_buf.size();
    bool bad = false;
    for (size_t e = 0; e < n; ++e) {
        float m = bf16_to_f32(own_buf[e]);
        if (!std::isfinite(m)) {
            m = 0.0f;
            bad = true;
        }
        float sc;
        std::memcpy(&sc, &peer_reg[xe2::q4_tp_int8_scale_offset(n) + (e / 128) * 4], 4);
        const volatile float p = (float)(int8_t)peer_reg[e] * sc;
        const float sum = (rank == 0) ? (m + p) : (p + m);
        own_buf[e] = f32_to_bf16(sum);
    }
    return bad;
}

// Restates qwen4_tp_ag_dequant_i8_bf16 (kernels/qwen4_ops.cl).
std::vector<uint16_t> ag_dequant(const std::vector<uint8_t>& peer_reg, size_t n) {
    std::vector<uint16_t> dst(n);
    for (size_t e = 0; e < n; ++e) {
        float sc;
        std::memcpy(&sc, &peer_reg[xe2::q4_tp_int8_scale_offset(n) + (e / 128) * 4], 4);
        const volatile float term = (float)(int8_t)peer_reg[e] * sc;
        dst[e] = f32_to_bf16(term);
    }
    return dst;
}

struct SpRoundTrip {
    std::vector<uint16_t> out;
    size_t rs_wire_bytes = 0;
    size_t ag_wire_bytes = 0;
    bool bad = false;
};

// Full TP=2 sequence-parallel Reduce-Scatter -> All-Gather round-trip oracle on [M, H] (including odd M).
// Verifies rank 0 and rank 1 hold bit-identical full [M, H] tensors after AG.
SpRoundTrip int8_sp_rs_ag_roundtrip(const std::vector<uint16_t>& p0, const std::vector<uint16_t>& p1,
                                    int M, int H) {
    const int r0_beg = 0, r0_end = M / 2;
    const int r1_beg = M / 2, r1_end = M;
    const size_t n0 = (size_t)(r0_end - r0_beg) * (size_t)H;
    const size_t n1 = (size_t)(r1_end - r1_beg) * (size_t)H;
    SpRoundTrip res;

    // 1. Reduce-Scatter: each rank quantizes peer-owned rows and sends INT8+scales.
    std::vector<uint16_t> r0_send_slice(p0.begin() + (ptrdiff_t)n0, p0.end());
    std::vector<uint16_t> r1_send_slice(p1.begin(), p1.begin() + (ptrdiff_t)n0);
    std::vector<uint8_t> reg0_to_1, reg1_to_0;
    res.bad |= quantize_slice(r0_send_slice, reg0_to_1, /*write_self_deq=*/false);
    res.bad |= quantize_slice(r1_send_slice, reg1_to_0, /*write_self_deq=*/false);
    res.rs_wire_bytes = reg0_to_1.size() + reg1_to_0.size();

    // Rank 0 reduces rows [0, M/2) in rank order (0 then 1); Rank 1 reduces rows [M/2, M) in rank order (0 then 1).
    std::vector<uint16_t> r0_own(p0.begin(), p0.begin() + (ptrdiff_t)n0);
    std::vector<uint16_t> r1_own(p1.begin() + (ptrdiff_t)n0, p1.end());
    res.bad |= rs_dequant_sum2(r0_own, reg1_to_0, /*rank=*/0);
    res.bad |= rs_dequant_sum2(r1_own, reg0_to_1, /*rank=*/1);

    // 2. All-Gather: each rank quantizes its own rows with write_self_deq=true and sends INT8+scales to peer.
    std::vector<uint8_t> ag0_to_1, ag1_to_0;
    res.bad |= quantize_slice(r0_own, ag0_to_1, /*write_self_deq=*/true);
    res.bad |= quantize_slice(r1_own, ag1_to_0, /*write_self_deq=*/true);
    res.ag_wire_bytes = ag0_to_1.size() + ag1_to_0.size();

    // Reconstruct full [M, H] on both ranks and prove bit-identity across ranks.
    const auto r0_peer_part = ag_dequant(ag1_to_0, n1);
    const auto r1_peer_part = ag_dequant(ag0_to_1, n0);
    std::vector<uint16_t> full_rank0;
    full_rank0.reserve(n0 + n1);
    full_rank0.insert(full_rank0.end(), r0_own.begin(), r0_own.end());
    full_rank0.insert(full_rank0.end(), r0_peer_part.begin(), r0_peer_part.end());
    std::vector<uint16_t> full_rank1;
    full_rank1.reserve(n0 + n1);
    full_rank1.insert(full_rank1.end(), r1_peer_part.begin(), r1_peer_part.end());
    full_rank1.insert(full_rank1.end(), r1_own.begin(), r1_own.end());
    CHECK(full_rank0 == full_rank1);
    res.out = std::move(full_rank0);
    return res;
}

// ---------------------------------------------------------------- --tp-ratio tests
void test_ratio_parse() {
    const auto r11 = xe2::q4_parse_tp_ratio("1:1");
    CHECK(r11.w[0] == 1 && r11.w[1] == 1 && !r11.auto_profile && r11.symmetric());
    const auto r31 = xe2::q4_parse_tp_ratio("3:1");
    CHECK(r31.w[0] == 3 && r31.w[1] == 1 && !r31.symmetric() && r31.str() == "3:1");
    const auto r22 = xe2::q4_parse_tp_ratio("2:2");
    CHECK(r22.w[0] == 1 && r22.w[1] == 1 && r22.symmetric());
    const auto r64 = xe2::q4_parse_tp_ratio("64:48");
    CHECK(r64.w[0] == 4 && r64.w[1] == 3);
    const auto ra = xe2::q4_parse_tp_ratio("auto");
    CHECK(ra.auto_profile && !ra.symmetric() && ra.str() == "auto");
    for (const char* bad : {"", "1", "3:", ":1", "0:1", "1:0", "-1:1", "1:-1", "a:b", "1:1:1", "65:1", "1:100",
                            " 1:1", "1:1 ", "1.5:1", "AUTO", "1/1", "+1:1", "001:1"}) {
        const bool rejected = throws([&] { (void)xe2::q4_parse_tp_ratio(bad); });
        if (!rejected) std::fprintf(stderr, "  accepted bad --tp-ratio '%s'\n", bad);
        CHECK(rejected);
    }
}

void test_ratio_splits() {
    using xe2::TpRatio;
    auto split = [](int D, const char* r) { return xe2::q4_tp_col_split(D, xe2::q4_parse_tp_ratio(r)); };
    // The four expressible H=2048 ratios from the design table.
    CHECK((split(2048, "3:1") == std::array<int, 2>{1536, 512}));
    CHECK((split(2048, "11:5") == std::array<int, 2>{1408, 640}));
    CHECK((split(2048, "5:3") == std::array<int, 2>{1280, 768}));
    CHECK((split(2048, "1:1") == std::array<int, 2>{1024, 1024}));
    CHECK((split(2048, "1:3") == std::array<int, 2>{512, 1536}));
    // MoE expert intermediate (512) and shared-expert intermediate (512) on Qwen4-35B-A3B.
    CHECK((split(512, "1:1") == std::array<int, 2>{256, 256}));
    CHECK((split(512, "3:1") == std::array<int, 2>{384, 128}));
    CHECK((split(512, "1:3") == std::array<int, 2>{128, 384}));
    // Extreme ratios clamp so each rank keeps at least one 128-column block.
    CHECK((split(2048, "64:1") == std::array<int, 2>{1920, 128}));
    CHECK((split(2048, "1:64") == std::array<int, 2>{128, 1920}));
    CHECK((split(256, "7:1") == std::array<int, 2>{128, 128}));
    // Invariants over a grid of ratios and dimensions.
    int checked = 0;
    for (int D : {256, 384, 512, 1024, 2048, 4096, 17408}) {
        for (int a = 1; a <= 8; ++a) {
            for (int b = 1; b <= 8; ++b) {
                const auto s = xe2::q4_tp_col_split(D, xe2::q4_parse_tp_ratio(std::to_string(a) + ":" + std::to_string(b)));
                CHECK(s[0] + s[1] == D);
                CHECK(s[0] >= 128 && s[1] >= 128);
                if (a != b) CHECK(s[0] % 128 == 0 && s[1] % 128 == 0);
                if (a > b) CHECK(s[0] >= s[1]);
                if (a < b) CHECK(s[0] <= s[1]);
                ++checked;
            }
        }
    }
    CHECK(checked == 7 * 64);
    // Fail closed on unsplittable dims.
    CHECK(throws([&] { (void)split(200, "3:1"); }));
    CHECK(throws([&] { (void)split(128, "3:1"); }));
    CHECK(throws([&] { (void)split(0, "1:1"); }));
    CHECK(throws([&] { (void)split(-256, "3:1"); }));
    CHECK(throws([&] { (void)split(2047, "1:1"); }));
    CHECK(throws([&] { (void)xe2::q4_tp_col_split(2048, xe2::q4_parse_tp_ratio("auto")); }));
}

void test_ratio_symmetric_is_legacy() {
    const auto r = xe2::q4_parse_tp_ratio("1:1");
    const int tp = 2;
    // Legacy engine: moe_i_local_ = I / tp, shared_i_local_ = I_sh / tp, qsa/gdn heads / tp.
    for (int D = 2; D <= 20000; D += 2) {
        const auto s = xe2::q4_tp_col_split(D, r);
        CHECK(s[0] == D / tp && s[1] == D / tp);
    }
    // Legacy sequence-parallel rows: rank r owns [(M * r) / tp, (M * (r + 1)) / tp).
    for (int M = 0; M <= 4096; ++M) {
        const int r0 = xe2::q4_tp_ratio_rows0(M, r);
        CHECK(r0 == (M * 1) / tp);
        const auto b = xe2::q4_pipe_bounds(M, r0, M - r0);
        CHECK(b.row0_begin == (M * 0) / tp && b.row0_end == (M * 1) / tp);
        CHECK(b.row1_begin == (M * 1) / tp && b.row1_end == (M * 2) / tp);
    }
}

void test_pipe_bounds() {
    int checked = 0;
    for (int m = 0; m <= 256; ++m) {
        for (int r0 = 0; r0 <= m; ++r0) {
            const auto b = xe2::q4_pipe_bounds(m, r0, m - r0);
            CHECK(b.row0_begin == 0 && b.row0_end == r0 && b.row1_begin == b.row0_end && b.row1_end == m);
            std::vector<int> owner(m, 0);
            for (int i = b.row0_begin; i < b.row0_end; ++i) ++owner[i];
            for (int i = b.row1_begin; i < b.row1_end; ++i) ++owner[i];
            for (int i = 0; i < m; ++i) CHECK(owner[i] == 1); // every row once, no holes
            ++checked;
        }
    }
    CHECK(checked > 30000);
    for (const char* rs : {"3:1", "11:5", "5:3", "1:7"}) {
        const auto r = xe2::q4_parse_tp_ratio(rs);
        for (int M = 0; M <= 2048; ++M) {
            const int r0 = xe2::q4_tp_ratio_rows0(M, r);
            CHECK(r0 >= 0 && r0 <= M);
            const auto b = xe2::q4_pipe_bounds(M, r0, M - r0);
            CHECK(b.row1_end - b.row0_begin == M);
        }
    }
    CHECK(xe2::q4_tp_ratio_rows0(2048, xe2::q4_parse_tp_ratio("3:1")) == 1536);
    CHECK(throws([] { (void)xe2::q4_pipe_bounds(10, 4, 5); }));
    CHECK(throws([] { (void)xe2::q4_pipe_bounds(10, 6, 5); }));
    CHECK(throws([] { (void)xe2::q4_pipe_bounds(10, -1, 11); }));
    CHECK(throws([] { (void)xe2::q4_pipe_bounds(-1, 0, -1); }));
    CHECK(throws([] { (void)xe2::q4_tp_ratio_rows0(-1, xe2::TpRatio{}); }));
}

void test_ratio_fail_closed() {
    const auto r11 = xe2::q4_parse_tp_ratio("1:1");
    CHECK(!throws([&] { xe2::q4_tp_ratio_check_supported(r11, 2); }));
    CHECK(throws([&] { xe2::q4_tp_ratio_check_supported(r11, 1); }));
    CHECK(throws([&] { xe2::q4_tp_ratio_check_supported(r11, 4); }));
    CHECK(throws([&] { xe2::q4_tp_ratio_check_supported(xe2::q4_parse_tp_ratio("3:1"), 2); }));
    CHECK(throws([&] { xe2::q4_tp_ratio_check_supported(xe2::q4_parse_tp_ratio("1:3"), 2); }));
    CHECK(throws([&] { xe2::q4_tp_ratio_check_supported(xe2::q4_parse_tp_ratio("auto"), 2); }));
    try {
        xe2::q4_tp_ratio_check_supported(xe2::q4_parse_tp_ratio("3:1"), 2);
    } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find("mis-shard") != std::string::npos);
    }
}

// ---------------------------------------------------------------- INT8 collective tests
void test_dtype_policy() {
    using D = xe2::Q4TpCollectiveDtype;
    CHECK(xe2::q4_parse_tp_collective_dtype("bf16") == D::Bf16);
    CHECK(xe2::q4_parse_tp_collective_dtype("int8") == D::Int8);
    for (const char* bad : {"", "INT8", "fp8", "int4", "bf16 "}) {
        CHECK(throws([&] { (void)xe2::q4_parse_tp_collective_dtype(bad); }));
    }
    CHECK(xe2::q4_resolve_tp_collective_dtype(nullptr, nullptr) == D::Bf16);
    CHECK(xe2::q4_resolve_tp_collective_dtype(nullptr, "0") == D::Bf16);
    CHECK(xe2::q4_resolve_tp_collective_dtype(nullptr, "1") == D::Int8);
    CHECK(xe2::q4_resolve_tp_collective_dtype("bf16", "1") == D::Bf16); // the flag wins over the env alias
    CHECK(xe2::q4_resolve_tp_collective_dtype("int8", "0") == D::Int8);
    for (const char* bad : {"", "2", "true", "yes", "01", " 1"}) {
        CHECK(throws([&] { (void)xe2::q4_resolve_tp_collective_dtype(nullptr, bad); }));
    }
    CHECK(throws([] { (void)xe2::q4_resolve_tp_collective_dtype("int16", nullptr); }));
}

void test_decode_forces_bf16() {
    // XE_TP_PREFILL_INT8=1 as main() reads it.
    CHECK(setenv("XE_TP_PREFILL_INT8", "1", 1) == 0);
    const bool on = xe2::q4_resolve_tp_collective_dtype(nullptr, std::getenv("XE_TP_PREFILL_INT8")) ==
                    xe2::Q4TpCollectiveDtype::Int8;
    CHECK(on);
    for (int M = 1; M <= 32; ++M) CHECK(!xe2::q4_tp_use_int8(on, M)); // decode, MTP/DFlash verify: exact BF16
    for (int M = 33; M <= 4096; ++M) CHECK(xe2::q4_tp_use_int8(on, M));
    for (int M = 1; M <= 4096; ++M) CHECK(!xe2::q4_tp_use_int8(false, M));
    static_assert(!xe2::q4_tp_use_int8(true, 32) && xe2::q4_tp_use_int8(true, 33));
    CHECK(unsetenv("XE_TP_PREFILL_INT8") == 0);
}

void test_wire_bytes() {
    const size_t n = 2048u * 2048u; // one 2048-row prefill chunk at H = 2048
    CHECK(xe2::q4_tp_bf16_wire_bytes(n) == 8u << 20);
    CHECK(xe2::q4_tp_int8_wire_bytes(n) == n + n / 32);
    const double reduction = (double)xe2::q4_tp_bf16_wire_bytes(n) / (double)xe2::q4_tp_int8_wire_bytes(n);
    std::printf("  wire: BF16 %zu B -> INT8+scales %zu B per rank per all-reduce (%.4fx)\n",
                xe2::q4_tp_bf16_wire_bytes(n), xe2::q4_tp_int8_wire_bytes(n), reduction);
    CHECK(std::fabs(reduction - 64.0 / 33.0) < 1e-12); // 2 / (1 + 4/128) = 1.9394x
    CHECK(reduction > 1.93 && reduction < 1.94);
    for (size_t m = 33; m <= 2048; m += 101) {
        const size_t e = m * 2048;
        CHECK(xe2::q4_tp_int8_wire_bytes(e) <= xe2::q4_tp_bf16_wire_bytes(e)); // fits the BF16 recv slot
        CHECK(xe2::q4_tp_int8_scale_offset(e) % 4 == 0);
    }
}

void test_int8_accuracy() {
    std::mt19937 rng(1234);
    const size_t n = 64u * 2048u; // M = 64 rows, H = 2048
    for (float sigma : {1e-3f, 1.0f, 300.0f}) {
        std::vector<std::vector<uint16_t>> parts = {random_bf16(n, rng, sigma), random_bf16(n, rng, sigma)};
        const auto got = int8_allreduce(parts);
        const auto ref = exact_sum(parts);
        const double cs = cosine(got, ref);
        std::printf("  sigma=%g: cosine(INT8 all-reduce, exact BF16 all-reduce) = %.7f\n", (double)sigma, cs);
        CHECK(cs >= 0.9999);
        // Per-element bound: |err| <= sum over ranks of scale_r / 2, plus one BF16 rounding of the sum.
        size_t worst = 0;
        double worst_ratio = 0.0;
        for (size_t e = 0; e < n; ++e) {
            double bound = 0.0;
            for (const auto& p : parts) {
                float amax = 0.0f;
                for (size_t i = (e / 128) * 128; i < (e / 128 + 1) * 128; ++i) amax = std::fmax(amax, std::fabs(bf16_to_f32(p[i])));
                bound += amax / 127.0 * 0.5 * (1.0 + 1e-6);
            }
            double exact = 0.0;
            for (const auto& p : parts) exact += bf16_to_f32(p[e]);
            bound += std::fabs(exact) * (1.0 / 128.0) + bound / 128.0; // two BF16 roundings (inputs exact, output RNE)
            const double err = std::fabs((double)bf16_to_f32(got[e]) - exact);
            if (err / bound > worst_ratio) { worst_ratio = err / bound; worst = e; }
        }
        if (worst_ratio > 1.0) std::fprintf(stderr, "  element %zu exceeds the INT8 error bound (%.3fx)\n", worst, worst_ratio);
        CHECK(worst_ratio <= 1.0);
    }
}

void test_int8_zero_and_tiny_blocks() {
    const size_t n = 4 * 128;
    std::vector<uint16_t> zeros(n, 0), neg_zero(n, 0x8000), tiny(n, 0);
    for (size_t i = 0; i < n; ++i) tiny[i] = f32_to_bf16((i & 1) ? 1e-38f : -2e-38f); // amax < 3.7e-37: inv overflows
    std::vector<uint8_t> reg;
    CHECK(!quantize_region(zeros, reg));
    for (size_t b = 0; b < n / 128; ++b) {
        float sc;
        std::memcpy(&sc, &reg[n + b * 4], 4);
        CHECK(sc == 0.0f);
    }
    for (size_t e = 0; e < n; ++e) CHECK(reg[e] == 0);
    const auto z = int8_allreduce({zeros, neg_zero});
    for (auto v : z) CHECK(bf16_to_f32(v) == 0.0f && !std::isnan(bf16_to_f32(v)));
    const auto t = int8_allreduce({tiny, zeros});
    for (auto v : t) CHECK(std::isfinite(bf16_to_f32(v)) && std::fabs(bf16_to_f32(v)) < 1e-30f);
}

void test_int8_dynamic_range() {
    // Neighbouring blocks 60 decades apart: per-block scales keep each block's relative error small.
    const size_t n = 8 * 128;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<uint16_t> a(n), b(n);
    for (size_t e = 0; e < n; ++e) {
        const float mag = ((e / 128) % 2 == 0) ? 1e30f : 1e-30f;
        a[e] = f32_to_bf16(u(rng) * mag);
        b[e] = f32_to_bf16(u(rng) * mag);
    }
    // One block holding BF16's largest finite magnitude: amax / 127 and 127 / amax stay finite.
    a[2 * 128] = 0x7F7F;
    b[2 * 128 + 1] = 0xFF7F;
    const auto got = int8_allreduce({a, b});
    const auto ref = exact_sum({a, b});
    for (size_t blk = 0; blk < n / 128; ++blk) {
        std::vector<uint16_t> g(got.begin() + blk * 128, got.begin() + (blk + 1) * 128);
        std::vector<uint16_t> r(ref.begin() + blk * 128, ref.begin() + (blk + 1) * 128);
        for (auto v : g) CHECK(std::isfinite(bf16_to_f32(v)));
        if (blk == 2) continue; // amax ~3.4e38: the other 127 entries drop below one quantum, by design
        CHECK(cosine(g, r) >= 0.9995);
    }
    // Values fit the symmetric INT8 range on every block.
    std::vector<uint8_t> reg;
    CHECK(!quantize_region(a, reg));
    for (size_t e = 0; e < n; ++e) CHECK((int8_t)reg[e] >= -127);
}

void test_int8_non_finite_guard() {
    const size_t n = 3 * 128;
    std::mt19937 rng(99);
    auto a = random_bf16(n, rng, 1.0f), b = random_bf16(n, rng, 1.0f);
    a[5] = 0x7FC0;       // NaN
    a[130] = 0x7F80;     // +Inf
    b[300] = 0xFF80;     // -Inf
    bool bad = false;
    const auto got = int8_allreduce({a, b}, &bad);
    CHECK(bad); // the kernel stores err_flag = 2: Qwen4TPGroup::check_tp_errors fails the request closed
    static_assert(xe2::kQ4TpErrInt8NonFinite == 2u);
    for (auto v : got) CHECK(std::isfinite(bf16_to_f32(v))); // no NaN/Inf leaks into the replicated state
    // Finite neighbours keep their own scale: block 0 without a[5] still matches the exact sum closely.
    auto a_clean = a; a_clean[5] = 0; a_clean[130] = 0;
    auto b_clean = b; b_clean[300] = 0;
    const auto ref = exact_sum({a_clean, b_clean});
    CHECK(cosine(got, ref) >= 0.999);
    // A clean batch reports no error.
    bool bad_clean = true;
    (void)int8_allreduce({a_clean, b_clean}, &bad_clean);
    CHECK(!bad_clean);
}

void test_int8_sp_rs_ag_roundtrip() {
    std::mt19937 rng(2026);
    const int H = 2048;

    // 1. Accuracy & bit-identity across even M = 64 and odd M = 65 across wide dynamic ranges.
    for (int M : {64, 65}) {
        const size_t n = (size_t)M * (size_t)H;
        const size_t bf16_total_wire = xe2::q4_tp_bf16_wire_bytes(n); // rank 0 sends n1, rank 1 sends n0 -> sum = n elems
        for (float sigma : {1e-3f, 1.0f, 300.0f}) {
            const auto p0 = random_bf16(n, rng, sigma);
            const auto p1 = random_bf16(n, rng, sigma);
            const auto sp = int8_sp_rs_ag_roundtrip(p0, p1, M, H);
            CHECK(!sp.bad);
            const auto ref = exact_sum({p0, p1});
            const double cs = cosine(sp.out, ref);
            std::printf("  SP RS+AG M=%d sigma=%g: cosine=%.7f wire_ratio=%.4fx\n",
                        M, (double)sigma, cs, (double)bf16_total_wire / (double)sp.rs_wire_bytes);
            CHECK(cs >= 0.9999);
            // Both RS and AG must hit the exact 64/33 = 1.9394x wire reduction.
            const double rs_ratio = (double)bf16_total_wire / (double)sp.rs_wire_bytes;
            const double ag_ratio = (double)bf16_total_wire / (double)sp.ag_wire_bytes;
            CHECK(std::fabs(rs_ratio - 64.0 / 33.0) < 1e-12);
            CHECK(std::fabs(ag_ratio - 64.0 / 33.0) < 1e-12);
        }
    }

    // 2. 4*H flush AG (d_hc_state_) wire budget & buffer fit check: must fit inside one P2P d_tp_recv_ slot
    //    (4 * max_batch * H bytes) and one Host h_tp_ag_ rank region (4 * max_batch * H bytes), even for odd M.
    for (int max_batch : {1024, 2048, 4096, 8192}) {
        const size_t slot_bytes = (size_t)4 * (size_t)max_batch * (size_t)H;
        for (int M : {33, max_batch - 1, max_batch}) {
            const int max_own_rows = (M + 1) / 2;
            const size_t flush_elems = (size_t)max_own_rows * (size_t)(4 * H);
            const size_t flush_wire = xe2::q4_tp_int8_wire_bytes(flush_elems);
            CHECK(flush_wire <= slot_bytes);
            const double ratio = (double)xe2::q4_tp_bf16_wire_bytes(flush_elems) / (double)flush_wire;
            CHECK(std::fabs(ratio - 64.0 / 33.0) < 1e-12);
        }
        // Overlap quarter staging budget inside d_tp_recv_ (8 * max_batch * H bytes).
        if (max_batch >= 4096) {
            const size_t stride = (size_t)max_batch * (size_t)H;
            const size_t rs_q = (xe2::q4_tp_int8_wire_bytes((size_t)(max_batch / 4) * (size_t)H) + 63u) & ~size_t(63u);
            const size_t ag_q = (xe2::q4_tp_int8_wire_bytes((size_t)(max_batch / 4) * (size_t)(4 * H)) + 63u) & ~size_t(63u);
            CHECK(2u * rs_q <= stride);
            CHECK(2u * ag_q <= 3u * stride);
        }
    }

    // 3. NaN/Inf fail-closed guard on BOTH local unquantized BF16 partial and peer quantized INT8 partial!
    {
        const int M = 64;
        const size_t n = (size_t)M * (size_t)H;
        const auto base0 = random_bf16(n, rng, 1.0f);
        const auto base1 = random_bf16(n, rng, 1.0f);
        // 3a. Non-finite in rank 0's own row (unquantized local side of RS -> caught by rs_dequant_sum2).
        auto p0_local_nan = base0;
        p0_local_nan[7] = 0x7FC0; // NaN in rank 0's own row 0
        const auto r_local = int8_sp_rs_ag_roundtrip(p0_local_nan, base1, M, H);
        CHECK(r_local.bad);
        for (auto v : r_local.out) CHECK(std::isfinite(bf16_to_f32(v)));
        // 3b. Non-finite in rank 0's peer-bound row (quantized side of RS -> caught by quantize_slice).
        auto p0_peer_inf = base0;
        p0_peer_inf[(size_t)(M / 2) * (size_t)H + 13] = 0x7F80; // +Inf in rank 1's row
        const auto r_peer = int8_sp_rs_ag_roundtrip(p0_peer_inf, base1, M, H);
        CHECK(r_peer.bad);
        for (auto v : r_peer.out) CHECK(std::isfinite(bf16_to_f32(v)));
        // 3c. Clean inputs report no error.
        const auto r_ok = int8_sp_rs_ag_roundtrip(base0, base1, M, H);
        CHECK(!r_ok.bad);
    }

    // 4. Hard M <= 32 BF16 guard holds for RS/AG via the single q4_tp_use_int8 gate.
    for (int M = 1; M <= 32; ++M) CHECK(!xe2::q4_tp_use_int8(true, M));
    for (int M = 33; M <= 128; ++M) CHECK(xe2::q4_tp_use_int8(true, M));
}

void test_issue107_p2p_layout_and_invariants() {
    // 1. P2P non-overlap staging layout fits strictly inside d_tp_recv_ (8 * tp_slot_stride bytes),
    //    is 64-byte aligned, pairwise disjoint, and covers every short/odd/full M (Issue #107).
    const int H = 2048;
    for (int max_batch : {64, 256, 2048, 4096, 8192}) {
        const size_t stride = (size_t)max_batch * (size_t)H;
        const size_t alloc_bytes = 8u * stride;
        const auto lay = xe2::q4_tp_int8_p2p_layout(stride);
        CHECK(lay.slot_bytes > 0);
        CHECK((lay.slot_bytes % 64u) == 0);
        CHECK((lay.recv_off[0] % 64u) == 0);
        CHECK((lay.recv_off[1] % 64u) == 0);
        CHECK((lay.send_off % 64u) == 0);
        CHECK(lay.recv_off[0] + lay.slot_bytes <= lay.recv_off[1]);
        CHECK(lay.recv_off[1] + lay.slot_bytes <= lay.send_off);
        CHECK(lay.send_off + lay.slot_bytes == lay.total_bytes);
        CHECK(lay.total_bytes <= alloc_bytes);

        for (int M : {33, 34, 35, 50, 51, 63, 64, 127, 128, 512, 2048, 2908, 4096, 8192}) {
            if (M > max_batch) continue;
            for (int row_elems : {H, 4 * H}) {
                for (int r = 0; r < 2; ++r) {
                    const int r0 = (M * r) / 2;
                    const int r1 = (M * (r + 1)) / 2;
                    const size_t elems = (size_t)(r1 - r0) * (size_t)row_elems;
                    CHECK(elems > 0 && (elems % xe2::kQ4TpInt8Block) == 0);
                    CHECK(xe2::q4_tp_int8_wire_bytes(elems) <= lay.slot_bytes);
                }
            }
        }
    }

    // 2. Odd/short Issue #107 prompt lengths (33, 35, 51) round-trip bit-identically across ranks.
    std::mt19937 rng(107);
    for (int M : {33, 35, 51}) {
        const size_t n = (size_t)M * (size_t)H;
        const auto p0 = random_bf16(n, rng, 1.0f);
        const auto p1 = random_bf16(n, rng, 1.0f);
        const auto rt = int8_sp_rs_ag_roundtrip(p0, p1, M, H);
        CHECK(!rt.bad);
        CHECK(cosine(rt.out, exact_sum({p0, p1})) > 0.999);
    }

    // 3. Source-level guard (Issue #107): prevent reintroducing direct peer-pointer CCS writes or
    //    uninitialized d_tp_recv_ in Qwen4Engine TP=2 INT8 collectives.
    const std::filesystem::path root = std::filesystem::path(__FILE__).parent_path().parent_path();
    std::ifstream in(root / "src" / "qwen4_model.cpp");
    CHECK(static_cast<bool>(in));
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();

    CHECK(src.find("l0_.memset_zero(d_tp_recv_,") != std::string::npos);

    auto slice_fn = [&](const char* sig) {
        const size_t pos = src.find(sig);
        CHECK(pos != std::string::npos);
        const size_t next = src.find("\nvoid Qwen4Engine::", pos + 1);
        return (pos == std::string::npos) ? std::string() : src.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
    };
    const std::string rs_fn = slice_fn("void Qwen4Engine::tp_reduce_scatter_rows(");
    const std::string ag_fn = slice_fn("void Qwen4Engine::tp_all_gather_rows(");
    const std::string ar_fn = slice_fn("void Qwen4Engine::enqueue_tp_allreduce(");

    // P2P RS/AG must quantize into local_send and transfer via l0_.d2d() + l0_.barrier(), never
    // passing tp_peer_recv_host_ directly into k_tp_quant_slice_i8_.
    CHECK(rs_fn.find("q4_tp_int8_p2p_layout(") != std::string::npos);
    CHECK(rs_fn.find("l0_.d2d(peer_recv, local_send, send_wire)") != std::string::npos);
    CHECK(rs_fn.find("l0_.barrier();") != std::string::npos);
    CHECK(rs_fn.find("tp_peer_p2p_ ? tp_peer_recv_host_") == std::string::npos);

    CHECK(ag_fn.find("q4_tp_int8_p2p_layout(") != std::string::npos);
    CHECK(ag_fn.find("l0_.d2d(peer_recv, local_send, send_wire)") != std::string::npos);
    CHECK(ag_fn.find("l0_.barrier();") != std::string::npos);
    CHECK(ag_fn.find("? tp_peer_recv_host_") == std::string::npos);

    // enqueue_tp_allreduce must never launch k_tp_quant_i8_ on direct P2P (must gate on !tp_peer_p2p_).
    CHECK(ar_fn.find("!tp_peer_p2p_") != std::string::npos);
    CHECK(ar_fn.find("tp_peer_p2p_ ? d_tp_recv_ : h_tp_recv_") == std::string::npos);
}

} // namespace


namespace tp_pipe_tests {
using namespace xe2;
using tp_pipeline_sim::Stage;
using tp_pipeline_sim::U;
using tp_pipeline_sim::Words;
using tp_pipeline_sim::is_copy;

constexpr int kSimLayers = 8;
constexpr int kSimPleLayer = 1;

// Vector-clock race checker generalized to arbitrary tp_size in [2, kQ4MaxTpPipeRanks].
struct ClockN {
    int nq = 0;
    std::array<int, 2 * kQ4MaxTpPipeRanks> v{};
    explicit ClockN(int nq_ = 0) : nq(nq_) {}
};

struct BufferN {
    struct Access { ClockN read, write; };
    Words data;
    std::vector<Access> slices;
    int grain = 1;
    int nq = 0;

    BufferN(int size, int grain_, int nq_)
        : data(static_cast<size_t>(size)),
          slices(static_cast<size_t>(size / grain_), Access{ClockN(nq_), ClockN(nq_)}),
          grain(grain_), nq(nq_) {}

    U* use(int off, int n, bool write, int queue, const ClockN& now) {
        if (off < 0 || off + n > int(data.size()) || off % grain || n % grain) {
            throw std::runtime_error("bad N-rank TP buffer slice");
        }
        for (int i = off / grain; i < (off + n) / grain; ++i) {
            auto& a = slices.at(static_cast<size_t>(i));
            for (int j = 0; j < nq; ++j) {
                if (a.write.v[j] > now.v[j] || (write && a.read.v[j] > now.v[j])) {
                    throw std::runtime_error("unordered N-rank TP buffer access (data race)");
                }
            }
            (write ? a.write : a.read).v[queue] = now.v[queue];
        }
        return data.data() + off;
    }
};

struct CmdN {
    Q4PipeOp op;
    Stage stage;
    int layer = 0;
    int tile = 0;
    int peer = -1;
    bool prev = false;
    Q4TPEvent signal;
    std::vector<Q4TPEvent> waits;
};

struct OracleN {
    Words state;
    explicit OracleN(int n, int tp_size) : state(static_cast<size_t>(4 * n)) {
        std::vector<std::vector<tp_pipeline_sim::Causal>> c(
            static_cast<size_t>(tp_size), std::vector<tp_pipeline_sim::Causal>(kSimLayers));
        Words mixed(static_cast<size_t>(n)), inj(static_cast<size_t>(n));
        tp_pipeline_sim::init(state);
        for (int l = 0; l < kSimLayers; ++l) {
            if (l == kSimPleLayer) tp_pipeline_sim::ple(state.data(), n);
            for (int j = 0; j < 2; ++j) {
                const Stage st = j ? Stage::MLP : Stage::Attention;
                for (int i = 0; i < n; ++i) mixed[i] = tp_pipeline_sim::hc(&state[4 * i], inj[i], l, st);
                Words sum(static_cast<size_t>(n), 0u);
                Words part(static_cast<size_t>(n), 0u);
                for (int r = 0; r < tp_size; ++r) {
                    tp_pipeline_sim::block(mixed.data(), part.data(), 0, n, r, l, st, c[r][l]);
                    for (int i = 0; i < n; ++i) sum[i] += part[i];
                }
                for (int i = 0; i < n; ++i) tp_pipeline_sim::combine(&state[4 * i], sum[i], inj[i]);
            }
        }
    }
};

void run_n_rank(const OracleN& ref, int n, int tp_size, bool direct, bool serial, bool split_moe, unsigned seed) {
    const int nq = 2 * tp_size;
    const int half_evs = q4_pipe_half_events_n(tp_size);
    const int phase_evs = q4_pipe_events_n(tp_size);
    const int rows = n / (2 * tp_size);

    std::vector<std::vector<CmdN>> q(static_cast<size_t>(nq));
    for (int r = 0; r < tp_size; ++r) {
        int i = 0, prev = -1;
        auto emit_phase = [&](Stage stage, int l, bool split_blk) {
            q4_tp_pipe_phase_n(r, tp_size, i, prev, direct, serial, stage == Stage::Flush, split_blk,
                [&](Q4PipeOp op, int t, int peer, Q4TPEvent s, const Q4TPEvent* ws, int nw) {
                    CmdN cmd;
                    cmd.op = op;
                    cmd.stage = stage;
                    cmd.layer = l;
                    cmd.tile = t;
                    cmd.peer = peer;
                    cmd.prev = (prev >= 0);
                    cmd.signal = s;
                    cmd.waits.assign(ws, ws + nw);
                    q[static_cast<size_t>(2 * r + is_copy(op))].push_back(std::move(cmd));
                });
            prev = (stage == Stage::Flush) ? -1 : i;
            ++i;
        };
        for (int l = 0; l < kSimLayers; ++l) {
            if (l == kSimPleLayer) {
                emit_phase(Stage::Flush, l, true);
                CmdN ple_cmd;
                ple_cmd.op = Q4PipeOp::Wait;
                ple_cmd.stage = Stage::PLE;
                ple_cmd.layer = l;
                q[static_cast<size_t>(2 * r)].push_back(ple_cmd);
            }
            emit_phase(Stage::Attention, l, /*split_blk=*/true);
            emit_phase(Stage::MLP, l, /*split_blk=*/split_moe);
        }
        emit_phase(Stage::Flush, kSimLayers, true);
    }

    struct RankBuf {
        BufferN state, inj, mixed, part;
        std::vector<BufferN> recv; // recv[src_peer] of size n
        RankBuf(int n_, int rows_, int tp_size_, int nq_)
            : state(4 * n_, rows_, nq_), inj(n_, rows_, nq_), mixed(n_, rows_, nq_), part(n_, rows_, nq_) {
            tp_pipeline_sim::init(state.data);
            recv.reserve(static_cast<size_t>(tp_size_));
            for (int p = 0; p < tp_size_; ++p) recv.emplace_back(n_, rows_, nq_);
        }
    };
    std::vector<RankBuf> ranks;
    ranks.reserve(static_cast<size_t>(tp_size));
    for (int r = 0; r < tp_size; ++r) ranks.emplace_back(n, rows, tp_size, nq);

    // Staged host buffers: per-sender RS bank [tp_size][n] and AG bank [4 * n]
    std::vector<BufferN> host_rs;
    host_rs.reserve(static_cast<size_t>(tp_size));
    for (int r = 0; r < tp_size; ++r) host_rs.emplace_back(n, rows, nq);
    BufferN host_ag(4 * n, rows, nq);

    std::vector<std::vector<tp_pipeline_sim::Causal>> c(
        static_cast<size_t>(tp_size), std::vector<tp_pipeline_sim::Causal>(kSimLayers));
    struct Signal { bool set = false; ClockN clock; };
    const int max_ev = (2 * kSimLayers + 2) * phase_evs;
    std::vector<std::vector<Signal>> events(
        static_cast<size_t>(tp_size), std::vector<Signal>(static_cast<size_t>(max_ev), Signal{false, ClockN(nq)}));

    std::vector<ClockN> clock(static_cast<size_t>(nq), ClockN(nq));
    std::vector<size_t> head(static_cast<size_t>(nq), 0u);
    size_t left = 0;
    for (const auto& fifo : q) left += fifo.size();
    std::mt19937 rng(seed);

    while (left) {
        int which = -1;
        const unsigned start = rng() % static_cast<unsigned>(nq);
        for (unsigned j = start; j < start + static_cast<unsigned>(nq); ++j) {
            const int k = int(j % static_cast<unsigned>(nq));
            if (head[k] == q[k].size()) continue;
            const CmdN& op = q[k][head[k]];
            bool ready = true;
            for (const Q4TPEvent& e : op.waits) {
                if (e.rank >= 0 && !events.at(e.rank).at(e.slot).set) { ready = false; break; }
            }
            if (ready) { which = k; break; }
        }
        if (which < 0) throw std::runtime_error("N-rank TP pipeline deadlock");
        const CmdN& op = q[which][head[which]++];
        auto& now = clock[which];
        for (const Q4TPEvent& ev : op.waits) {
            if (ev.rank < 0) continue;
            const auto& dep = events.at(ev.rank).at(ev.slot).clock;
            for (int j = 0; j < nq; ++j) now.v[j] = std::max(now.v[j], dep.v[j]);
        }
        ++now.v[which];

        const int r = which / 2;
        RankBuf& a = ranks[r];
        auto use = [&](BufferN& b, int off, int count, bool wr) { return b.use(off, count, wr, which, now); };
        auto copy = [&](BufferN& dst, int to, BufferN& src, int from, int count) {
            const U* data = use(src, from, count, false);
            std::copy_n(data, count, use(dst, to, count, true));
        };
        const bool flush = (op.stage == Stage::Flush);
        const int width = flush ? 4 : 1;
        BufferN& ag = flush ? a.state : a.mixed;

        if (op.stage == Stage::PLE) {
            tp_pipeline_sim::ple(use(a.state, 0, 4 * n, true), n);
        } else {
            switch (op.op) {
            case Q4PipeOp::HC: {
                const int own = q4_pipe_row_n(n, tp_size, r, op.tile);
                U* s = use(a.state, 4 * own, 4 * rows, op.prev);
                U* inj = use(a.inj, own, rows, !flush);
                if (op.prev) {
                    U* out = use(a.part, own, rows, true);
                    for (int d = 0; d < tp_size - 1; ++d) {
                        const int p = (r + 1 + d) % tp_size;
                        const U* rv = use(a.recv[p], own, rows, false);
                        for (int i = 0; i < rows; ++i) out[i] += rv[i];
                    }
                    for (int i = 0; i < rows; ++i) tp_pipeline_sim::combine(s + 4 * i, out[i], inj[i]);
                }
                if (!flush) {
                    U* x = use(a.mixed, own, rows, true);
                    for (int i = 0; i < rows; ++i) x[i] = tp_pipeline_sim::hc(s + 4 * i, inj[i], op.layer, op.stage);
                }
                break;
            }
            case Q4PipeOp::Block: {
                const int lo = (op.tile < 0) ? 0 : (op.tile * (n / 2));
                const int count = (op.tile < 0) ? n : (n / 2);
                U* x = use(a.mixed, lo, count, false);
                U* y = use(a.part, lo, count, true);
                tp_pipeline_sim::block(x, y, lo, count, r, op.layer, op.stage, c[r][op.layer]);
                break;
            }
            case Q4PipeOp::SendAG: {
                const int own = q4_pipe_row_n(n, tp_size, r, op.tile);
                BufferN& dst = direct ? (flush ? ranks[op.peer].state : ranks[op.peer].mixed) : host_ag;
                copy(dst, width * own, ag, width * own, width * rows);
                break;
            }
            case Q4PipeOp::PullAG: {
                const int other = q4_pipe_row_n(n, tp_size, op.peer, op.tile);
                copy(ag, width * other, host_ag, width * other, width * rows);
                break;
            }
            case Q4PipeOp::SendRS: {
                const int other = q4_pipe_row_n(n, tp_size, op.peer, op.tile);
                BufferN& dst = direct ? ranks[op.peer].recv[r] : host_rs[r];
                copy(dst, other, a.part, other, rows);
                break;
            }
            case Q4PipeOp::PullRS: {
                const int own = q4_pipe_row_n(n, tp_size, r, op.tile);
                copy(a.recv[op.peer], own, host_rs[op.peer], own, rows);
                break;
            }
            case Q4PipeOp::Wait:
                break;
            }
        }
        if (op.signal.rank >= 0) {
            auto& sig = events.at(op.signal.rank).at(op.signal.slot);
            if (sig.set || op.signal.rank != r) throw std::runtime_error("invalid N-rank TP event producer");
            sig = {true, now};
            // Unsplit Block signals both half-0 and half-1 block events.
            if (op.op == Q4PipeOp::Block && op.tile < 0) {
                auto& sig1 = events.at(op.signal.rank).at(op.signal.slot + half_evs);
                if (sig1.set) throw std::runtime_error("duplicate unsplit block signal");
                sig1 = {true, now};
            }
        }
        --left;
    }

    for (int r = 0; r < tp_size; ++r) {
        if (ranks[r].state.data != ref.state) {
            throw std::runtime_error("N-rank TP final residual mismatch");
        }
    }
}

void run_tp2_unsplit_moe(int n, bool direct, bool serial, unsigned seed) {
    OracleN ref(n, 2);
    // Test the 2-rank specialization q4_tp_pipe_phase(..., split_block = false) directly!
    const int nq = 4;
    const int rows = n / 4;
    std::vector<std::vector<CmdN>> q(4);
    for (int r = 0; r < 2; ++r) {
        int i = 0, prev = -1;
        auto emit_phase = [&](Stage stage, int l, bool split_blk) {
            q4_tp_pipe_phase(r, i, prev, direct, serial, stage == Stage::Flush,
                [&](Q4PipeOp op, int t, Q4TPEvent s, Q4TPEvent a, Q4TPEvent b) {
                    CmdN cmd;
                    cmd.op = op;
                    cmd.stage = stage;
                    cmd.layer = l;
                    cmd.tile = t;
                    cmd.peer = 1 - r;
                    cmd.prev = (prev >= 0);
                    cmd.signal = s;
                    if (a.rank >= 0) cmd.waits.push_back(a);
                    if (b.rank >= 0) cmd.waits.push_back(b);
                    q[static_cast<size_t>(2 * r + is_copy(op))].push_back(std::move(cmd));
                },
                split_blk);
            prev = (stage == Stage::Flush) ? -1 : i;
            ++i;
        };
        for (int l = 0; l < kSimLayers; ++l) {
            if (l == kSimPleLayer) {
                emit_phase(Stage::Flush, l, true);
                CmdN ple_cmd;
                ple_cmd.op = Q4PipeOp::Wait;
                ple_cmd.stage = Stage::PLE;
                ple_cmd.layer = l;
                q[static_cast<size_t>(2 * r)].push_back(ple_cmd);
            }
            emit_phase(Stage::Attention, l, true);
            emit_phase(Stage::MLP, l, false);
        }
        emit_phase(Stage::Flush, kSimLayers, true);
    }

    struct Rank2 {
        BufferN state, inj, mixed, part, recv;
        Rank2(int n_, int rows_)
            : state(4 * n_, rows_, 4), inj(n_, rows_, 4), mixed(n_, rows_, 4), part(n_, rows_, 4), recv(n_, rows_, 4) {
            tp_pipeline_sim::init(state.data);
        }
    };
    std::array<Rank2, 2> ranks{Rank2(n, rows), Rank2(n, rows)};
    BufferN host(8 * n, rows, 4);
    std::array<std::array<tp_pipeline_sim::Causal, kSimLayers>, 2> c{};
    struct Signal { bool set = false; ClockN clock{4}; };
    std::array<std::vector<Signal>, 2> events{
        std::vector<Signal>((2 * kSimLayers + 2) * q4_pipe_events),
        std::vector<Signal>((2 * kSimLayers + 2) * q4_pipe_events)};
    std::array<ClockN, 4> clock{ClockN(4), ClockN(4), ClockN(4), ClockN(4)};
    size_t head[4]{}, left = 0;
    for (const auto& fifo : q) left += fifo.size();
    std::mt19937 rng(seed);
    while (left) {
        int which = -1;
        const unsigned start = rng() % 4u;
        for (unsigned j = start; j < start + 4u; ++j) {
            int k = int(j % 4u);
            if (head[k] == q[k].size()) continue;
            const CmdN& op = q[k][head[k]];
            bool ready = true;
            for (const Q4TPEvent& e : op.waits) {
                if (e.rank >= 0 && !events.at(e.rank).at(e.slot).set) { ready = false; break; }
            }
            if (ready) { which = k; break; }
        }
        if (which < 0) throw std::runtime_error("TP2 unsplit MoE deadlock");
        const CmdN& op = q[which][head[which]++];
        auto& now = clock[which];
        for (const Q4TPEvent& ev : op.waits) {
            if (ev.rank < 0) continue;
            const auto& dep = events.at(ev.rank).at(ev.slot).clock;
            for (int j = 0; j < nq; ++j) now.v[j] = std::max(now.v[j], dep.v[j]);
        }
        ++now.v[which];
        const int r = which / 2, p = 1 - r;
        auto use = [&](BufferN& b, int off, int count, bool wr) { return b.use(off, count, wr, which, now); };
        auto copy = [&](BufferN& dst, int to, BufferN& src, int from, int count) {
            const U* data = use(src, from, count, false);
            std::copy_n(data, count, use(dst, to, count, true));
        };
        Rank2& a = ranks[r];
        const bool flush = (op.stage == Stage::Flush);
        const int width = flush ? 4 : 1;
        BufferN& ag = flush ? a.state : a.mixed;
        BufferN& peer_ag = flush ? ranks[p].state : ranks[p].mixed;
        if (op.stage == Stage::PLE) {
            tp_pipeline_sim::ple(use(a.state, 0, 4 * n, true), n);
        } else {
            switch (op.op) {
            case Q4PipeOp::HC: {
                const int own = q4_pipe_row(n, r, op.tile);
                U* s = use(a.state, 4 * own, 4 * rows, op.prev);
                U* inj = use(a.inj, own, rows, !flush);
                if (op.prev) {
                    U* out = use(a.part, own, rows, true);
                    U* rv = use(a.recv, own, rows, false);
                    for (int i = 0; i < rows; ++i) { out[i] += rv[i]; tp_pipeline_sim::combine(s + 4 * i, out[i], inj[i]); }
                }
                if (!flush) {
                    U* x = use(a.mixed, own, rows, true);
                    for (int i = 0; i < rows; ++i) x[i] = tp_pipeline_sim::hc(s + 4 * i, inj[i], op.layer, op.stage);
                }
                break;
            }
            case Q4PipeOp::Block: {
                const int lo = (op.tile < 0) ? 0 : (op.tile * (n / 2));
                const int count = (op.tile < 0) ? n : (n / 2);
                U* x = use(a.mixed, lo, count, false);
                U* y = use(a.part, lo, count, true);
                tp_pipeline_sim::block(x, y, lo, count, r, op.layer, op.stage, c[r][op.layer]);
                break;
            }
            case Q4PipeOp::SendAG: {
                const int own = q4_pipe_row(n, r, op.tile);
                copy(direct ? peer_ag : host, (direct ? 0 : 4 * n) + width * own, ag, width * own, width * rows);
                break;
            }
            case Q4PipeOp::PullAG: {
                const int other = q4_pipe_row(n, p, op.tile);
                copy(ag, width * other, host, 4 * n + width * other, width * rows);
                break;
            }
            case Q4PipeOp::SendRS: {
                const int other = q4_pipe_row(n, p, op.tile);
                copy(direct ? ranks[p].recv : host, other, a.part, other, rows);
                break;
            }
            case Q4PipeOp::PullRS: {
                const int own = q4_pipe_row(n, r, op.tile);
                copy(a.recv, own, host, own, rows);
                break;
            }
            case Q4PipeOp::Wait:
                break;
            }
        }
        if (op.signal.rank >= 0) {
            auto& sig = events.at(op.signal.rank).at(op.signal.slot);
            if (sig.set || op.signal.rank != r) throw std::runtime_error("invalid TP2 event producer");
            sig = {true, now};
            if (op.op == Q4PipeOp::Block && op.tile < 0) {
                auto& sig1 = events.at(op.signal.rank).at(op.signal.slot + 6);
                if (sig1.set) throw std::runtime_error("duplicate TP2 unsplit block signal");
                sig1 = {true, now};
            }
        }
        --left;
    }
    for (int r = 0; r < 2; ++r) {
        if (ranks[r].state.data != ref.state) throw std::runtime_error("TP2 unsplit MoE final residual mismatch");
    }
}

void test_int8_layout_n() {
    const size_t stride = 8192u * 2048u;
    const auto l2_legacy = q4_tp_int8_p2p_layout(stride);
    const auto l2 = q4_tp_int8_p2p_layout_n(stride, 2);
    if (l2.slot_bytes != l2_legacy.slot_bytes || l2.send_off != l2_legacy.send_off ||
        l2.total_bytes != l2_legacy.total_bytes || l2.recv_off[0] != l2_legacy.recv_off[0] ||
        l2.recv_off[1] != l2_legacy.recv_off[1]) {
        throw std::runtime_error("q4_tp_int8_p2p_layout_n(tp=2) mismatch with legacy layout");
    }
    for (int tp : {2, 4, 8}) {
        const auto lay = q4_tp_int8_p2p_layout_n(stride, tp);
        if (lay.tp_size != tp || (lay.slot_bytes % 64u) != 0u) {
            throw std::runtime_error("invalid N-rank INT8 layout alignment");
        }
        const size_t ar_wire = q4_tp_int8_wire_bytes(stride);
        const size_t flush_wire = q4_tp_int8_wire_bytes((4u * stride) / static_cast<size_t>(tp));
        if (lay.slot_bytes < ar_wire || lay.slot_bytes < flush_wire) {
            throw std::runtime_error("N-rank INT8 layout slot too small");
        }
        for (int r = 1; r < tp; ++r) {
            if (lay.recv_off[r] < lay.recv_off[r - 1] + lay.slot_bytes) {
                throw std::runtime_error("N-rank INT8 layout recv overlap");
            }
        }
        if (lay.send_off < lay.recv_off[tp - 1] + lay.slot_bytes) {
            throw std::runtime_error("N-rank INT8 layout send overlap");
        }
    }
    std::printf("[PASS] q4_tp_int8_p2p_layout_n verified for tp_size = 2, 4, 8\n");
}

inline bool is_sp_copy(Q4SpMoePipeOp op) {
    return op == Q4SpMoePipeOp::SendAG || op == Q4SpMoePipeOp::PullAG ||
           op == Q4SpMoePipeOp::SendRS || op == Q4SpMoePipeOp::PullRS;
}

// Vector-clock race checker + exact single-GPU oracle for SP-MoE fused schedule (TP2 dedicated & N-rank TP2/4/8).
void run_sp_moe_sim(int n, int tp_size, bool use_tp2_fn, bool direct, bool serial, bool split_attn, unsigned seed) {
    // Oracle: Attention is TP-sharded across tp_size ranks; MLP is full-weight unsharded (modeled as rank 0 full sum).
    Words ref_state(static_cast<size_t>(4 * n));
    {
        std::vector<std::vector<tp_pipeline_sim::Causal>> c(
            static_cast<size_t>(tp_size), std::vector<tp_pipeline_sim::Causal>(kSimLayers));
        Words mixed(static_cast<size_t>(n)), inj(static_cast<size_t>(n));
        tp_pipeline_sim::init(ref_state);
        for (int l = 0; l < kSimLayers; ++l) {
            if (l == kSimPleLayer) tp_pipeline_sim::ple(ref_state.data(), n);
            // Attention (TP-sharded)
            for (int i = 0; i < n; ++i) mixed[i] = tp_pipeline_sim::hc(&ref_state[4 * i], inj[i], l, Stage::Attention);
            Words sum(static_cast<size_t>(n), 0u), part(static_cast<size_t>(n), 0u);
            for (int r = 0; r < tp_size; ++r) {
                tp_pipeline_sim::block(mixed.data(), part.data(), 0, n, r, l, Stage::Attention, c[r][l]);
                for (int i = 0; i < n; ++i) sum[i] += part[i];
            }
            for (int i = 0; i < n; ++i) tp_pipeline_sim::combine(&ref_state[4 * i], sum[i], inj[i]);
            // MLP (full unsharded MoE: identical function on any token subset, rank=0 full weights!)
            for (int i = 0; i < n; ++i) mixed[i] = tp_pipeline_sim::hc(&ref_state[4 * i], inj[i], l, Stage::MLP);
            tp_pipeline_sim::Causal dummy{};
            tp_pipeline_sim::block(mixed.data(), sum.data(), 0, n, /*rank=*/0, l, Stage::MLP, dummy);
            for (int i = 0; i < n; ++i) tp_pipeline_sim::combine(&ref_state[4 * i], sum[i], inj[i]);
        }
    }

    const int nq = 2 * tp_size;
    const int half_evs = use_tp2_fn ? 6 : q4_pipe_half_events_n(tp_size);
    const int phase_evs = 2 * half_evs;
    const int rows = n / (2 * tp_size);

    struct SpCmd {
        Q4SpMoePipeOp op = Q4SpMoePipeOp::Wait;
        bool is_ple = false;
        bool flush = false;
        int prev_mlp_layer = -1;
        int attn_layer = -1;
        int tile = 0;
        int peer = -1;
        bool has_prev_rs = false;
        Q4TPEvent signal;
        Q4TPEvent signal2;
        std::vector<Q4TPEvent> waits;
    };

    std::vector<std::vector<SpCmd>> q(static_cast<size_t>(nq));
    for (int r = 0; r < tp_size; ++r) {
        int i = 0, prev = -1, pending_mlp_l = -1;
        auto emit_attn_only = [&](int l) {
            // Standalone Attention phase (l == 0 or l == ple_layer_idx): prev == -1.
            if (use_tp2_fn) {
                q4_tp_pipe_phase(r, i, prev, direct, serial, /*flush=*/false,
                    [&](Q4PipeOp pop, int t, Q4TPEvent s, Q4TPEvent wa, Q4TPEvent wb) {
                        SpCmd cmd;
                        switch (pop) {
                        case Q4PipeOp::HC: cmd.op = Q4SpMoePipeOp::HC; break;
                        case Q4PipeOp::SendAG: cmd.op = Q4SpMoePipeOp::SendAG; cmd.peer = 1 - r; break;
                        case Q4PipeOp::PullAG: cmd.op = Q4SpMoePipeOp::PullAG; cmd.peer = 1 - r; break;
                        case Q4PipeOp::Block: cmd.op = Q4SpMoePipeOp::Block; break;
                        case Q4PipeOp::SendRS: cmd.op = Q4SpMoePipeOp::SendRS; cmd.peer = 1 - r; break;
                        case Q4PipeOp::PullRS: cmd.op = Q4SpMoePipeOp::PullRS; cmd.peer = 1 - r; break;
                        case Q4PipeOp::Wait: cmd.op = Q4SpMoePipeOp::Wait; break;
                        }
                        cmd.attn_layer = l;
                        cmd.tile = t;
                        cmd.has_prev_rs = false;
                        cmd.signal = s;
                        if (cmd.op == Q4SpMoePipeOp::Block && t < 0 && s.rank >= 0) {
                            cmd.signal2 = Q4TPEvent{s.rank, s.slot + half_evs};
                        }
                        if (wa.rank >= 0) cmd.waits.push_back(wa);
                        if (wb.rank >= 0) cmd.waits.push_back(wb);
                        q[static_cast<size_t>(2 * r + is_sp_copy(cmd.op))].push_back(std::move(cmd));
                    },
                    split_attn);
            } else {
                q4_tp_pipe_phase_n(r, tp_size, i, prev, direct, serial, /*flush=*/false, split_attn,
                    [&](Q4PipeOp pop, int t, int peer, Q4TPEvent s, const Q4TPEvent* ws, int nw) {
                        SpCmd cmd;
                        switch (pop) {
                        case Q4PipeOp::HC: cmd.op = Q4SpMoePipeOp::HC; break;
                        case Q4PipeOp::SendAG: cmd.op = Q4SpMoePipeOp::SendAG; break;
                        case Q4PipeOp::PullAG: cmd.op = Q4SpMoePipeOp::PullAG; break;
                        case Q4PipeOp::Block: cmd.op = Q4SpMoePipeOp::Block; break;
                        case Q4PipeOp::SendRS: cmd.op = Q4SpMoePipeOp::SendRS; break;
                        case Q4PipeOp::PullRS: cmd.op = Q4SpMoePipeOp::PullRS; break;
                        case Q4PipeOp::Wait: cmd.op = Q4SpMoePipeOp::Wait; break;
                        }
                        cmd.attn_layer = l;
                        cmd.tile = t;
                        cmd.peer = peer;
                        cmd.has_prev_rs = false;
                        cmd.signal = s;
                        if (cmd.op == Q4SpMoePipeOp::Block && t < 0 && s.rank >= 0) {
                            cmd.signal2 = Q4TPEvent{s.rank, s.slot + half_evs};
                        }
                        cmd.waits.assign(ws, ws + nw);
                        q[static_cast<size_t>(2 * r + is_sp_copy(cmd.op))].push_back(std::move(cmd));
                    });
            }
            prev = i++;
        };
        auto emit_sp_fused = [&](int mlp_l, int attn_l, bool flush) {
            if (use_tp2_fn) {
                q4_tp_pipe_phase_sp_moe(r, i, prev, direct, serial, flush,
                    [&](Q4SpMoePipeOp op, int t, Q4TPEvent s, Q4TPEvent wa, Q4TPEvent wb) {
                        SpCmd cmd;
                        cmd.op = op;
                        cmd.flush = flush;
                        cmd.prev_mlp_layer = mlp_l;
                        cmd.attn_layer = attn_l;
                        cmd.tile = t;
                        cmd.peer = is_sp_copy(op) ? (1 - r) : -1;
                        cmd.has_prev_rs = (prev >= 0);
                        cmd.signal = s;
                        if (op == Q4SpMoePipeOp::Block && t < 0 && s.rank >= 0) {
                            cmd.signal2 = Q4TPEvent{s.rank, s.slot + half_evs};
                        }
                        if (wa.rank >= 0) cmd.waits.push_back(wa);
                        if (wb.rank >= 0) cmd.waits.push_back(wb);
                        q[static_cast<size_t>(2 * r + is_sp_copy(op))].push_back(std::move(cmd));
                    },
                    split_attn);
            } else {
                q4_tp_pipe_phase_sp_moe_n(r, tp_size, i, prev, direct, serial, flush,
                    [&](Q4SpMoePipeOp op, int t, int peer, Q4TPEvent s, const Q4TPEvent* ws, int nw) {
                        SpCmd cmd;
                        cmd.op = op;
                        cmd.flush = flush;
                        cmd.prev_mlp_layer = mlp_l;
                        cmd.attn_layer = attn_l;
                        cmd.tile = t;
                        cmd.peer = peer;
                        cmd.has_prev_rs = (prev >= 0);
                        cmd.signal = s;
                        if (op == Q4SpMoePipeOp::Block && t < 0 && s.rank >= 0) {
                            cmd.signal2 = Q4TPEvent{s.rank, s.slot + half_evs};
                        }
                        cmd.waits.assign(ws, ws + nw);
                        q[static_cast<size_t>(2 * r + is_sp_copy(op))].push_back(std::move(cmd));
                    },
                    split_attn);
            }
            prev = flush ? -1 : i;
            ++i;
        };
        for (int l = 0; l < kSimLayers; ++l) {
            if (l == kSimPleLayer) {
                if (pending_mlp_l >= 0) {
                    emit_sp_fused(pending_mlp_l, -1, /*flush=*/true);
                    pending_mlp_l = -1;
                }
                SpCmd ple_cmd;
                ple_cmd.is_ple = true;
                ple_cmd.attn_layer = l;
                q[static_cast<size_t>(2 * r)].push_back(ple_cmd);
            }
            if (pending_mlp_l >= 0) emit_sp_fused(pending_mlp_l, l, /*flush=*/false);
            else emit_attn_only(l);
            pending_mlp_l = l;
        }
        if (pending_mlp_l >= 0) emit_sp_fused(pending_mlp_l, -1, /*flush=*/true);
    }

    struct RankBuf {
        BufferN state, inj, mixed, part, sp_x, sp_y;
        std::vector<BufferN> recv;
        RankBuf(int n_, int rows_, int tp_size_, int nq_)
            : state(4 * n_, rows_, nq_), inj(n_, rows_, nq_), mixed(n_, rows_, nq_), part(n_, rows_, nq_),
              sp_x(2 * rows_, rows_, nq_), sp_y(2 * rows_, rows_, nq_) {
            tp_pipeline_sim::init(state.data);
            recv.reserve(static_cast<size_t>(tp_size_));
            for (int p = 0; p < tp_size_; ++p) recv.emplace_back(n_, rows_, nq_);
        }
    };
    std::vector<RankBuf> ranks;
    ranks.reserve(static_cast<size_t>(tp_size));
    for (int r = 0; r < tp_size; ++r) ranks.emplace_back(n, rows, tp_size, nq);

    std::vector<BufferN> host_rs;
    host_rs.reserve(static_cast<size_t>(tp_size));
    for (int r = 0; r < tp_size; ++r) host_rs.emplace_back(n, rows, nq);
    BufferN host_ag(4 * n, rows, nq);

    std::vector<std::vector<tp_pipeline_sim::Causal>> c(
        static_cast<size_t>(tp_size), std::vector<tp_pipeline_sim::Causal>(kSimLayers));
    struct Signal { bool set = false; ClockN clock; };
    const int max_ev = (kSimLayers + 4) * phase_evs;
    std::vector<std::vector<Signal>> events(
        static_cast<size_t>(tp_size), std::vector<Signal>(static_cast<size_t>(max_ev), Signal{false, ClockN(nq)}));

    std::vector<ClockN> clock(static_cast<size_t>(nq), ClockN(nq));
    std::vector<size_t> head(static_cast<size_t>(nq), 0u);
    size_t left = 0;
    for (const auto& fifo : q) left += fifo.size();
    std::mt19937 rng(seed);

    while (left) {
        int which = -1;
        const unsigned start = rng() % static_cast<unsigned>(nq);
        for (unsigned j = start; j < start + static_cast<unsigned>(nq); ++j) {
            const int k = int(j % static_cast<unsigned>(nq));
            if (head[k] == q[k].size()) continue;
            const SpCmd& op = q[k][head[k]];
            bool ready = true;
            for (const Q4TPEvent& e : op.waits) {
                if (e.rank >= 0 && !events.at(e.rank).at(e.slot).set) { ready = false; break; }
            }
            if (ready) { which = k; break; }
        }
        if (which < 0) throw std::runtime_error("SP-MoE TP pipeline deadlock");
        const SpCmd& op = q[which][head[which]++];
        auto& now = clock[which];
        for (const Q4TPEvent& ev : op.waits) {
            if (ev.rank < 0) continue;
            const auto& dep = events.at(ev.rank).at(ev.slot).clock;
            for (int j = 0; j < nq; ++j) now.v[j] = std::max(now.v[j], dep.v[j]);
        }
        ++now.v[which];

        const int r = which / 2;
        RankBuf& a = ranks[r];
        auto use = [&](BufferN& b, int off, int count, bool wr) { return b.use(off, count, wr, which, now); };
        auto copy = [&](BufferN& dst, int to, BufferN& src, int from, int count) {
            const U* data = use(src, from, count, false);
            std::copy_n(data, count, use(dst, to, count, true));
        };
        const int width = op.flush ? 4 : 1;
        BufferN& ag = op.flush ? a.state : a.mixed;

        if (op.is_ple) {
            tp_pipeline_sim::ple(use(a.state, 0, 4 * n, true), n);
        } else {
            switch (op.op) {
            case Q4SpMoePipeOp::PreHC: {
                const int own = q4_pipe_row_n(n, tp_size, r, op.tile);
                U* s = use(a.state, 4 * own, 4 * rows, true);
                U* inj = use(a.inj, own, rows, true);
                U* out = use(a.part, own, rows, true);
                for (int d = 0; d < tp_size - 1; ++d) {
                    const int p = (r + 1 + d) % tp_size;
                    const U* rv = use(a.recv[p], own, rows, false);
                    for (int i = 0; i < rows; ++i) out[i] += rv[i];
                }
                for (int i = 0; i < rows; ++i) tp_pipeline_sim::combine(s + 4 * i, out[i], inj[i]);
                U* x = use(a.sp_x, op.tile * rows, rows, true);
                for (int i = 0; i < rows; ++i) x[i] = tp_pipeline_sim::hc(s + 4 * i, inj[i], op.prev_mlp_layer, Stage::MLP);
                break;
            }
            case Q4SpMoePipeOp::SpMoE: {
                U* x = use(a.sp_x, 0, 2 * rows, false);
                U* y = use(a.sp_y, 0, 2 * rows, true);
                tp_pipeline_sim::Causal dummy{};
                // Note: MLP block is row-independent in tp_pipeline_sim::block (pos only affects Attention).
                tp_pipeline_sim::block(x, y, 0, 2 * rows, /*rank=*/0, op.prev_mlp_layer, Stage::MLP, dummy);
                break;
            }
            case Q4SpMoePipeOp::HC: {
                const int own = q4_pipe_row_n(n, tp_size, r, op.tile);
                U* s = use(a.state, 4 * own, 4 * rows, op.prev_mlp_layer >= 0);
                U* inj = use(a.inj, own, rows, !op.flush);
                if (op.prev_mlp_layer >= 0) {
                    const U* y = use(a.sp_y, op.tile * rows, rows, false);
                    for (int i = 0; i < rows; ++i) tp_pipeline_sim::combine(s + 4 * i, y[i], inj[i]);
                }
                if (!op.flush) {
                    U* x = use(a.mixed, own, rows, true);
                    for (int i = 0; i < rows; ++i) x[i] = tp_pipeline_sim::hc(s + 4 * i, inj[i], op.attn_layer, Stage::Attention);
                }
                break;
            }
            case Q4SpMoePipeOp::Block: {
                const int lo = (op.tile < 0) ? 0 : (op.tile * (n / 2));
                const int count = (op.tile < 0) ? n : (n / 2);
                U* x = use(a.mixed, lo, count, false);
                U* y = use(a.part, lo, count, true);
                tp_pipeline_sim::block(x, y, lo, count, r, op.attn_layer, Stage::Attention, c[r][op.attn_layer]);
                break;
            }
            case Q4SpMoePipeOp::SendAG: {
                const int own = q4_pipe_row_n(n, tp_size, r, op.tile);
                BufferN& dst = direct ? (op.flush ? ranks[op.peer].state : ranks[op.peer].mixed) : host_ag;
                copy(dst, width * own, ag, width * own, width * rows);
                break;
            }
            case Q4SpMoePipeOp::PullAG: {
                const int other = q4_pipe_row_n(n, tp_size, op.peer, op.tile);
                copy(ag, width * other, host_ag, width * other, width * rows);
                break;
            }
            case Q4SpMoePipeOp::SendRS: {
                const int other = q4_pipe_row_n(n, tp_size, op.peer, op.tile);
                BufferN& dst = direct ? ranks[op.peer].recv[r] : host_rs[r];
                copy(dst, other, a.part, other, rows);
                break;
            }
            case Q4SpMoePipeOp::PullRS: {
                const int own = q4_pipe_row_n(n, tp_size, r, op.tile);
                copy(a.recv[op.peer], own, host_rs[op.peer], own, rows);
                break;
            }
            case Q4SpMoePipeOp::Wait:
                break;
            }
        }
        auto set_sig = [&](const Q4TPEvent& ev) {
            if (ev.rank < 0) return;
            auto& sig = events.at(ev.rank).at(ev.slot);
            if (sig.set) throw std::runtime_error("SP-MoE event signaled twice");
            sig = {true, now};
        };
        set_sig(op.signal);
        set_sig(op.signal2);
        --left;
    }

    for (int r = 0; r < tp_size; ++r) {
        if (ranks[r].state.data != ref_state) {
            throw std::runtime_error("SP-MoE final residual mismatch against oracle");
        }
    }
}

void run_all() {
// 1. Existing 2-rank split simulator (40 layers, M=4096/6144/8192).
    tp_pipeline_sim::test();

    // 2. 2-rank unsplit MoE (split_block = false) across M=1024/2048/4096.
    for (int m : {1024, 2048, 4096}) {
        for (bool direct : {false, true}) {
            for (bool serial : {false, true}) {
                for (unsigned seed : {7u, 29u, 101u}) {
                    run_tp2_unsplit_moe(m, direct, serial, seed);
                }
            }
        }
        std::printf("[PASS] TP2 unsplit-MoE M=%d: direct/staged x overlap/serial, 0 races, exact residual\n", m);
    }

    // 3. Generalized N-rank (tp_size = 2, 4, 8) pipeline schedule across split and unsplit MoE.
    for (int tp : {2, 4, 8}) {
        const int m = 64 * tp; // divisible by 2 * tp
        OracleN ref(m, tp);
        for (bool direct : {false, true}) {
            for (bool serial : {false, true}) {
                for (bool split_moe : {true, false}) {
                    for (unsigned seed : {5u, 41u}) {
                        run_n_rank(ref, m, tp, direct, serial, split_moe, seed);
                    }
                }
            }
        }
        std::printf("[PASS] TP%d generalized pipeline (split+unsplit MoE, direct+staged, overlap+serial): 0 races\n", tp);
    }

    // 4. SP-MoE fused schedule (TP2 dedicated + generalized N-rank TP2/4/8, split+unsplit Attn, direct+staged x overlap+serial).
    for (int m : {1024, 2048, 4096}) {
        for (bool direct : {false, true}) {
            for (bool serial : {false, true}) {
                for (bool split_attn : {true, false}) {
                    for (unsigned seed : {3u, 19u}) {
                        run_sp_moe_sim(m, 2, /*use_tp2_fn=*/true, direct, serial, split_attn, seed);
                    }
                }
            }
        }
    }
    std::printf("[PASS] TP2 SP-MoE fused pipeline M=1024/2048/4096 (split+unsplit Attn, direct+staged x overlap+serial): 0 races, exact residual\n");
    for (int tp : {2, 4, 8}) {
        const int m = 64 * tp;
        for (bool direct : {false, true}) {
            for (bool serial : {false, true}) {
                for (bool split_attn : {true, false}) {
                    for (unsigned seed : {11u, 53u}) {
                        run_sp_moe_sim(m, tp, /*use_tp2_fn=*/false, direct, serial, split_attn, seed);
                    }
                }
            }
        }
        std::printf("[PASS] TP%d SP-MoE generalized pipeline (split+unsplit Attn, direct+staged x overlap+serial): 0 races, exact residual\n", tp);
    }

    // 5. Generalized N-rank INT8 P2P staging layout.
    test_int8_layout_n();
}
} // namespace tp_pipe_tests

int main() {
    test_ratio_parse();
    test_ratio_splits();
    test_ratio_symmetric_is_legacy();
    test_pipe_bounds();
    test_ratio_fail_closed();
    test_dtype_policy();
    test_decode_forces_bf16();
    test_wire_bytes();
    test_int8_accuracy();
    test_int8_zero_and_tiny_blocks();
    test_int8_dynamic_range();
    test_int8_non_finite_guard();
    test_int8_sp_rs_ag_roundtrip();
    test_issue107_p2p_layout_and_invariants();
    tp_pipe_tests::run_all();
    if (failures != 0) {
        std::fprintf(stderr, "test_qwen4_tp_int8_ratio_cpu: %d FAILED\n", failures);
        return 1;
    }
    std::printf("test_qwen4_tp_int8_ratio_cpu: PASS\n");
    return 0;
}
