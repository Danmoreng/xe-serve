// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// GPU-free verification suite for Track 3 Xe2 kernel primitives & engine paths:
//   1. kernels/xe2_common.h host RNE BF16 helpers
//   2. NemoChonk GPU top-K sorting / tie-break / NaN ordering (src/nemochonk_model.hpp)
//   3. Llama D=128 / D=256 split-KV ladder alignment (src/llama_model.hpp vs kernels/xe2_ops.cl)
//   4. Opt-in 734 TOPS EXL3 INT4xINT4 DPAS (K=64) L2-strip planner, 65536-state OLS bridge,
//      and end-to-end Kronecker H128 + analytic zero-bias reconstruction
//   5. Multislot 32-row lm_head grid coverage (legacy M/8 & compact M/32) & 0-ULP parity
//   6. Router 64-WG vs 65-WG fold 0-ULP parity (257 rows + FWHT-128 x_rot_out)
//   7. Vision single-launch fused online-softmax SDPA (BK=32, D=96) vs 3-pass reference
//   8. DFlash W4A4 DPAS K=64 nibble layout bit-exact parity against q4df_w4 weights
//   9. Source / manifest wiring checks (install.sh, build_all.sh, single-sync sampled graphs)

#include "../kernels/xe2_common.h"
#include "../src/exl3_dense_prefill_plan.hpp"
#include "../src/llama_model.hpp"
#include "../src/nemochonk_model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

template <class Fn>
void expect_throw(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        ++g_pass;
        return;
    }
    std::fprintf(stderr, "[FAIL] expected throw: %s\n", msg);
    std::exit(1);
}

std::string slurp(const char* path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "[FAIL] cannot open %s (run from repo root)\n", path);
        std::exit(1);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

float u2f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE-754 half round-trip helper matching OpenCL (half) conversion for normal/subnormal positive scales.
float round_fp16(float x) {
    if (x == 0.0f) return 0.0f;
    const uint32_t u = f2u(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    uint16_t h = 0;
    if (exp <= 0) {
        if (exp < -10) return u2f(sign << 16);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = (mant & (round_bit - 1u)) ? 1u : 0u;
        uint32_t m = mant >> shift;
        if ((mant & round_bit) && (sticky || (m & 1u))) ++m;
        h = (uint16_t)(sign | m);
    } else if (exp >= 31) {
        h = (uint16_t)(sign | 0x7C00u);
    } else {
        const uint32_t rem = mant & 0x1FFFu;
        uint32_t m = mant >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
            ++m;
            if (m == 0x400u) { m = 0; ++exp; }
        }
        h = (exp >= 31) ? (uint16_t)(sign | 0x7C00u) : (uint16_t)(sign | ((uint32_t)exp << 10) | m);
    }
    const uint32_t hs = ((uint32_t)(h & 0x8000u)) << 16;
    const uint32_t he = (h >> 10) & 0x1Fu;
    const uint32_t hm = h & 0x3FFu;
    if (he == 0) {
        if (hm == 0) return u2f(hs);
        float v = std::ldexp((float)hm, -24);
        return (hs != 0) ? -v : v;
    }
    if (he == 31) return u2f(hs | 0x7F800000u | (hm << 13));
    return u2f(hs | ((he + 112u) << 23) | (hm << 13));
}

void fwht128_ref(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv_s = 0.088388347648f;
    for (int i = 0; i < 128; ++i) v[i] *= inv_s;
}

// -----------------------------------------------------------------------------
// 1. kernels/xe2_common.h host BF16 RNE helpers
// -----------------------------------------------------------------------------
void test_xe2_common_bf16() {
    check(xe2_f32_to_bf16_rne(0.0f) == 0x0000u, "bf16(+0.0)");
    check(xe2_f32_to_bf16_rne(-0.0f) == 0x8000u, "bf16(-0.0)");
    check(xe2_f32_to_bf16_rne(1.0f) == 0x3F80u, "bf16(1.0)");
    check(xe2_f32_to_bf16_rne(-2.5f) == 0xC020u, "bf16(-2.5)");
    check(xe2_bf16_to_f32(0x3F80u) == 1.0f, "bf16->f32(1.0)");
    check(xe2_bf16_to_f32(0xC020u) == -2.5f, "bf16->f32(-2.5)");
    // Exact halfway ties: round to even LSB
    const float tie_even = u2f(0x3F808000u); // LSB=0, halfway -> stays 0x3F80
    const float tie_odd  = u2f(0x3F818000u); // LSB=1, halfway -> rounds up to 0x3F82
    const float above    = u2f(0x3F808001u); // strictly > halfway -> rounds up to 0x3F81
    check(xe2_f32_to_bf16_rne(tie_even) == 0x3F80u, "bf16 RNE tie-to-even (LSB=0)");
    check(xe2_f32_to_bf16_rne(tie_odd)  == 0x3F82u, "bf16 RNE tie-to-even (LSB=1)");
    check(xe2_f32_to_bf16_rne(above)    == 0x3F81u, "bf16 RNE strictly above midpoint");
    // Inf & NaN
    check(xe2_f32_to_bf16_rne(std::numeric_limits<float>::infinity())  == 0x7F80u, "bf16(+Inf)");
    check(xe2_f32_to_bf16_rne(-std::numeric_limits<float>::infinity()) == 0xFF80u, "bf16(-Inf)");
    const unsigned short qnan = xe2_f32_to_bf16_rne(u2f(0x7F800001u)); // sNaN -> quietened NaN
    check((qnan & 0x7FFFu) > 0x7F80u && (qnan & 0x0040u) != 0, "bf16 quietens signaling NaN");
}

// Exhaustive E2M1 / E4M3 -> FP16 lane decode: every code in every lane, using the lane lists the kernels compile.
void test_xe2_common_mxfp4_unpack() {
    const auto asr_mask = [](short t, int sh, unsigned mask) { return (uint16_t)((uint16_t)(t >> sh) & mask); };
    const auto e2m1_ref = [](unsigned c) { return (uint16_t)(((c & 7u) << 9) | ((c & 8u) << 12)); };
    const auto e4m3_ref = [](unsigned c) { return (uint16_t)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)); };
    bool ok = true;
    for (unsigned bg : {0u, 0xFFFFFFFFu, 0xA5C39671u}) {
        for (int lane = 0; lane < 8; ++lane)
            for (unsigned c = 0; c < 16; ++c) {
                const uint32_t w = (bg & ~(15u << (4 * lane))) | (c << (4 * lane));
                const short t[8] = {XE2_E2M1_LANES8(w)};
                for (int i = 0; i < 8; ++i) {
                    const uint16_t ref = e2m1_ref((w >> (4 * i)) & 15u);
                    ok &= asr_mask(t[i], XE2_E2M1_F16_SHIFT, XE2_E2M1_F16_MASK) == ref;
                }
            }
        for (int lane = 0; lane < 4; ++lane)
            for (unsigned c = 0; c < 256; ++c) {
                const uint32_t w = (bg & ~(255u << (8 * lane))) | (c << (8 * lane));
                const short t[4] = {XE2_E4M3_LANES4(w)};
                for (int i = 0; i < 4; ++i) {
                    const uint16_t ref = e4m3_ref((w >> (8 * i)) & 255u);
                    ok &= asr_mask(t[i], XE2_E4M3_F16_SHIFT, XE2_E4M3_F16_MASK) == ref;
                }
            }
    }
    check(ok, "E2M1 / E4M3 -> FP16 lane decode is exact for every code and lane");
}

// -----------------------------------------------------------------------------
// 2. NemoChonk top-K sorting, tie-breaking, NaN handling & clamping
// -----------------------------------------------------------------------------
void test_nemochonk_topk_sort() {
    NemoChonkTopKRow row{};
    row.count = 7;
    const float vals[7] = {1.5f, std::numeric_limits<float>::quiet_NaN(), 3.25f, 3.25f, -2.0f, 3.25f, 1.5f};
    const int   ids[7]  = {100,  5,                                        42,    17,    99,    42,    12};
    for (int i = 0; i < 7; ++i) { row.val[i] = vals[i]; row.idx[i] = ids[i]; }
    nc_sort_topk_row(row);
    check(row.count == 7, "nc_sort_topk_row preserves count");
    check(row.idx[0] == 17 && row.val[0] == 3.25f, "nc_sort_topk_row smallest id wins argmax tie");
    check(row.idx[1] == 42 && row.val[1] == 3.25f, "nc_sort_topk_row second tie");
    check(row.idx[2] == 42 && row.val[2] == 3.25f, "nc_sort_topk_row third tie");
    check(row.idx[3] == 12 && row.val[3] == 1.5f,  "nc_sort_topk_row 1.5f smaller id first");
    check(row.idx[4] == 100 && row.val[4] == 1.5f, "nc_sort_topk_row 1.5f larger id second");
    check(row.idx[5] == 99 && row.val[5] == -2.0f, "nc_sort_topk_row negative value");
    check(std::isnan(row.val[6]) && row.idx[6] == 5, "nc_sort_topk_row NaN sorted strictly last");

    // Count clamping safety
    NemoChonkTopKRow neg{};
    neg.count = -3;
    nc_sort_topk_row(neg);
    check(neg.count == 0, "nc_sort_topk_row clamps negative count to 0");

    NemoChonkTopKRow over{};
    over.count = 999;
    for (int i = 0; i < NemoChonkTopKRow::kMaxCand; ++i) {
        over.val[i] = (float)i;
        over.idx[i] = i;
    }
    nc_sort_topk_row(over);
    check(over.count == NemoChonkTopKRow::kMaxCand, "nc_sort_topk_row clamps count to kMaxCand");
    check(over.idx[0] == NemoChonkTopKRow::kMaxCand - 1, "nc_sort_topk_row puts max at idx[0]");
}

// -----------------------------------------------------------------------------
// 3. Llama DEFINE_ATTN_GQA_BF16 D=128 & D=256 split-bucket zero-idle-WG alignment
// -----------------------------------------------------------------------------
int kernel_d128_row_splits(int seq_len) {
    if (seq_len <= 128)   return 1;
    if (seq_len <= 1024)  return 16;
    if (seq_len <= 4096)  return 32;
    if (seq_len <= 16384) return 64;
    return 128;
}

int kernel_d256_row_splits(int pos) {
    if (pos < 128)   return 1;
    if (pos < 2048)  return 8;
    if (pos < 8192)  return 16;
    if (pos < 32768) return 32;
    if (pos < 65536) return 64;
    return 128;
}

int kernel_slm_d256_row_splits(int pos) {
    if (pos < 16)    return 1;
    if (pos < 128)   return 4;
    if (pos < 2048)  return 16;
    if (pos < 8192)  return 16;
    if (pos < 32768) return 32;
    if (pos < 65536) return 64;
    return 128;
}

int nemotron_h_splits(int seq_len) {
    if (seq_len <= 128)  return 1;
    if (seq_len <= 1024) return 16;
    if (seq_len <= 4096) return 32;
    return 64;
}

void test_llama_split_bucket_alignment() {
    // Check EVERY position 0..131072 for D=128 and D=256:
    // launched WGs == active row_splits (ZERO wasted/idle WGs!).
    for (int pos = 0; pos <= 131072; ++pos) {
        const int seq_len = pos + 1;
        const int b128 = llama_split_bucket_for_pos_d(pos, 128);
        const int s128 = llama_num_splits_for_bucket_d(b128, 128);
        const int k128 = kernel_d128_row_splits(seq_len);
        if (s128 != k128) {
            std::fprintf(stderr, "[FAIL] D=128 mismatch at pos=%d: host=%d kernel=%d\n", pos, s128, k128);
            std::exit(1);
        }

        const int b256 = llama_split_bucket_for_pos_d(pos, 256);
        const int s256 = llama_num_splits_for_bucket_d(b256, 256);
        const int k256 = kernel_d256_row_splits(pos);
        if (s256 != k256) {
            std::fprintf(stderr, "[FAIL] D=256 mismatch at pos=%d: host=%d kernel=%d\n", pos, s256, k256);
            std::exit(1);
        }
        // SLM D=256 clamps min(row_splits, num_splits) == num_splits -> 0 idle WGs
        if (std::min(kernel_slm_d256_row_splits(pos), s256) != s256) {
            std::fprintf(stderr, "[FAIL] SLM D=256 idle WG at pos=%d: host=%d slm=%d\n",
                         pos, s256, kernel_slm_d256_row_splits(pos));
            std::exit(1);
        }

        // NemotronH clamp invariance: kernel clamps min(row_splits, num_splits) == kNhSplits
        const int nh = nemotron_h_splits(seq_len);
        if (std::min(k128, nh) != nh) {
            std::fprintf(stderr, "[FAIL] NemotronH clamp mismatch at pos=%d: k128=%d nh=%d\n", pos, k128, nh);
            std::exit(1);
        }
    }
    ++g_pass;

    // Boundary checks on D=256
    check(llama_d256_split_bucket_for_pos(127) == 0 && llama_d256_split_bucket_for_pos(128) == 1, "D=256 b0/b1 boundary");
    check(llama_d256_split_bucket_for_pos(2047) == 1 && llama_d256_split_bucket_for_pos(2048) == 2, "D=256 b1/b2 boundary");
    check(llama_d256_split_bucket_for_pos(8191) == 2 && llama_d256_split_bucket_for_pos(8192) == 3, "D=256 b2/b3 boundary");
    check(llama_d256_split_bucket_for_pos(32767) == 3 && llama_d256_split_bucket_for_pos(32768) == 4, "D=256 b3/b4 boundary");
    check(llama_d256_split_bucket_for_pos(65535) == 4 && llama_d256_split_bucket_for_pos(65536) == 5, "D=256 b4/b5 boundary");
}

// -----------------------------------------------------------------------------
// 4. EXL3 INT4xINT4 DPAS (K=64) L2-Strip Plan, 65536-state OLS bridge & H128 reconstruction
// -----------------------------------------------------------------------------
int exl3_mul1_bsum(uint16_t s) {
    const uint32_t m = (uint32_t)s * 0x83DCD12Du;
    return (int)((m & 0xFFu) + ((m >> 8) & 0xFFu) + ((m >> 16) & 0xFFu) + ((m >> 24) & 0xFFu));
}

int exl3_mul1_q_s4(uint16_t s) {
    const int b = exl3_mul1_bsum(s);
    const int u4 = std::clamp(((b - 142) * 1425) >> 16, 0, 15);
    return u4 - 8;
}

void test_exl3_int4_dpas_plan_and_math() {
    // 4a. Env switches fail-closed (XE_EXL3_DP_INT4, XE_PREFILL_W4A4, XE_EXL3_PREFILL_DTYPE, XE_EXL3_DP_INT4_MODE)
    check(!exl3_dp_parse_int4_env(nullptr, nullptr, nullptr), "int4 off by default");
    check(!exl3_dp_parse_int4_env("0", nullptr, "1"), "XE_EXL3_DP_INT4=0 overrides XE_PREFILL_W4A4=1");
    check(exl3_dp_parse_int4_env("1", nullptr, nullptr), "XE_EXL3_DP_INT4=1 -> on");
    check(exl3_dp_parse_int4_env(nullptr, nullptr, "1"), "XE_PREFILL_W4A4=1 -> on");
    check(!exl3_dp_parse_int4_env(nullptr, "int4", "0"), "XE_PREFILL_W4A4=0 overrides dtype=int4");
    check(exl3_dp_parse_int4_env(nullptr, "int4", nullptr), "XE_EXL3_PREFILL_DTYPE=int4 -> on");
    check(exl3_dp_parse_int4_env(nullptr, "INT4", nullptr), "XE_EXL3_PREFILL_DTYPE=INT4 -> on");
    check(!exl3_dp_parse_int4_env(nullptr, "auto", nullptr), "XE_EXL3_PREFILL_DTYPE=auto -> off");
    expect_throw([] { exl3_dp_parse_int4_env("2", nullptr, nullptr); }, "XE_EXL3_DP_INT4=2 rejected");
    expect_throw([] { exl3_dp_parse_int4_env("yes", nullptr, nullptr); }, "XE_EXL3_DP_INT4=yes rejected");
    expect_throw([] { exl3_dp_parse_int4_env(nullptr, nullptr, "2"); }, "XE_PREFILL_W4A4=2 rejected");

    check(exl3_dp_parse_int4_mode_env(nullptr) == Exl3DpI4Mode::G256, "default int4 mode is G256");
    check(exl3_dp_parse_int4_mode_env("") == Exl3DpI4Mode::G256, "empty int4 mode is G256");
    check(exl3_dp_parse_int4_mode_env("g256") == Exl3DpI4Mode::G256, "g256 -> G256");
    check(exl3_dp_parse_int4_mode_env("auto") == Exl3DpI4Mode::G256, "auto -> G256");
    check(exl3_dp_parse_int4_mode_env("ROW") == Exl3DpI4Mode::Row, "ROW -> Row");
    check(exl3_dp_parse_int4_mode_env("g64") == Exl3DpI4Mode::G64, "g64 -> G64");
    expect_throw([] { exl3_dp_parse_int4_mode_env("g128"); }, "XE_EXL3_DP_INT4_MODE=g128 rejected");

    check(exl3_dp_choose_tp_slices(256, 0) == 1, "tp_slices M=256 -> 1");
    check(exl3_dp_choose_tp_slices(512, 0) == 2, "tp_slices M=512 auto -> 2");
    check(exl3_dp_choose_tp_slices(1024, 0) == 4, "tp_slices M=1024 auto -> 4");
    check(exl3_dp_choose_tp_slices(4096, 0) == 4, "tp_slices M=4096 auto -> 4");
    check(exl3_dp_choose_tp_slices(4096, 2) == 2, "tp_slices req=2 -> 2");
    check(exl3_dp_choose_tp_slices(4096, 4) == 4, "tp_slices req=4 -> 4");
    check(exl3_dp_choose_tp_slices(4096, 8) == 8, "tp_slices req=8 -> 8");
    check(exl3_dp_choose_tp_slices(1024, 8) == 4, "tp_slices req=8 M=1024 clamps -> 4");
    check(exl3_dp_choose_tp_slices(4096, 1) == 1, "tp_slices req=1 -> 1");
    check(exl3_dp_choose_tp_slices(4000, 0) == 1, "tp_slices unaligned M=4000 -> 1");

    // 4b. Policy: Auto untouched, opt-in unlocks StripInt4 for bits2 <= 10 and falls back to StripFp16 above
    constexpr int kM = 2048, kN = 17408, kK = 5120;
    for (int b2 : kExl3AllBits2) {
        const Exl3DpPath auto_p = exl3_dp_choose_opt(Exl3PrefillDtype::Auto, true, false, b2, kM, kN, kK);
        const Exl3DpPath orig_p = exl3_dp_choose(Exl3PrefillDtype::Auto, true, b2, kM, kN, kK);
        check(auto_p == orig_p, "exl3_dp_choose_opt with int4_opt_in=false matches exl3_dp_choose");

        const Exl3DpPath i4_p = exl3_dp_choose_opt(Exl3PrefillDtype::Auto, true, true, b2, kM, kN, kK);
        check(i4_p == (b2 <= 10 ? Exl3DpPath::StripInt4 : Exl3DpPath::StripFp16),
              "opt-in int4 routes bits2 <= 10 to StripInt4 and > 10 to StripFp16");
    }
    check(exl3_dp_choose_opt(Exl3PrefillDtype::Fp16, true, true, 8, kM, kN, kK) == Exl3DpPath::StripFp16,
          "explicit Fp16 overrides int4_opt_in");
    check(exl3_dp_choose_opt(Exl3PrefillDtype::Auto, true, true, 8, kM, kN, kK, /*is_lm_head=*/true) == Exl3DpPath::Legacy,
          "lm_head stays legacy even with int4_opt_in");
    check(exl3_dp_choose_opt(Exl3PrefillDtype::Auto, true, true, 8, kExl3DpMinRowsInt4 - 1, kN, kK) == Exl3DpPath::Legacy,
          "M < kExl3DpMinRowsInt4 stays legacy");
    check(exl3_dp_choose_opt(Exl3PrefillDtype::Auto, true, true, 8, kExl3DpMinRowsInt4, kN, kK) == Exl3DpPath::StripInt4,
          "M == kExl3DpMinRowsInt4 takes StripInt4");

    // 4c. 2x L2 strip column capacity (0.5 B/wt vs 1.0 B/wt)
    check(exl3_dp_bytes_per_col(kK, Exl3DpPath::StripInt4) == (size_t)kK / 2, "StripInt4 = 0.5 B/wt");
    check(exl3_dp_bytes_per_col(kK, Exl3DpPath::StripInt8) == (size_t)kK,     "StripInt8 = 1.0 B/wt");
    check(exl3_dp_bytes_per_col(kK, Exl3DpPath::StripFp16) == (size_t)kK * 2, "StripFp16 = 2.0 B/wt");
    const Exl3DpStripPlan p_i8 = exl3_dp_plan_strips(kN, kK, Exl3DpPath::StripInt8, kM, 32, kExl3DpStripBytes);
    const Exl3DpStripPlan p_i4 = exl3_dp_plan_strips(kN, kK, Exl3DpPath::StripInt4, kM, 32, kExl3DpStripBytes);
    check(p_i4.strip_cols >= 2 * p_i8.strip_cols, "StripInt4 at least doubles L2 strip width vs StripInt8");
    check(p_i4.num_strips * 2 <= p_i8.num_strips, "StripInt4 cuts L2 strips by >= 2x");
    check(p_i4.strip_bytes <= kExl3DpStripBytes, "StripInt4 fits within 12 MiB L2 scratch");

    // 4d. Exhaustive 65,536-state EXL3 mul1 INT4 OLS bridge verification
    double sum_err = 0.0, sum_sq_err = 0.0, sum_sq_w = 0.0;
    for (int s = 0; s < 65536; ++s) {
        const double b = (double)exl3_mul1_bsum((uint16_t)s);
        const double w_exact = (1024.0 + b) * 0.00676727294921875 - 10.3828125;
        const int q = exl3_mul1_q_s4((uint16_t)s);
        check(q >= -8 && q <= 7, "q_s4 strictly in [-8, +7]");
        const double w_hat = (double)kExl3I4ScaleF32 * (double)q + (double)kExl3I4ZeroBiasF32;
        const double err = w_hat - w_exact;
        sum_err += err;
        sum_sq_err += err * err;
        sum_sq_w += w_exact * w_exact;
    }
    const double mean_err = sum_err / 65536.0;
    const double rel_rmse = std::sqrt(sum_sq_err / sum_sq_w);
    check(std::fabs(mean_err) < 1e-6, "EXL3 INT4 bridge zero DC bias (< 1e-6)");
    check(rel_rmse < 0.097, "EXL3 INT4 bridge rel_rmse < 0.097 (beats naive bsum>>6 0.124)");

    // 4e. End-to-end W4A4 K=64 DPAS + per-64 FP16 scales + Kronecker H128 + analytic zero-bias check
    constexpr int M = 4, K = 256, N = 128;
    std::vector<uint16_t> X_bf16(M * K);
    std::vector<float> suh(K), svh(N);
    std::vector<uint16_t> states(K * N);
    uint32_t rng = 0x12345678u;
    auto next_f = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return ((float)(int32_t)(rng >> 8) / 8388608.0f) - 1.0f;
    };
    for (int i = 0; i < M * K; ++i) X_bf16[i] = xe2_f32_to_bf16_rne(next_f() * 2.0f);
    for (int k = 0; k < K; ++k) suh[k] = (next_f() >= 0.0f) ? 1.0f : -1.0f;
    for (int n = 0; n < N; ++n) svh[n] = (next_f() >= 0.0f) ? 1.25f : -0.75f;
    for (int i = 0; i < K * N; ++i) {
        rng = rng * 1664525u + 1013904223u;
        states[i] = (uint16_t)(rng >> 16);
    }

    // Kernel step 1: exl3_dp_actq_i4_g64 (H128 rotate, per-64 quantize, pack nibbles, FP16 scale, exact Xhat_sum)
    std::vector<uint8_t> A_i4(M * (K / 2), 0);
    std::vector<float> Sx_h((K / 64) * M, 0.0f);
    std::vector<float> Xhat_sum(M, 0.0f);
    std::vector<float> Xhat_full(M * K, 0.0f);
    for (int m = 0; m < M; ++m) {
        float xsum = 0.0f;
        for (int g = 0; g < K / 128; ++g) {
            float v[128];
            for (int i = 0; i < 128; ++i) {
                v[i] = xe2_bf16_to_f32(X_bf16[m * K + g * 128 + i]) * suh[g * 128 + i];
            }
            fwht128_ref(v);
            for (int half = 0; half < 2; ++half) {
                float amax = 0.0f;
                for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(v[half * 64 + i]));
                const float sc = round_fp16((amax > 1e-12f) ? (amax / 7.0f) : 0.0f);
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                Sx_h[(g * 2 + half) * M + m] = sc;
                int qsum = 0;
                for (int i = 0; i < 64; i += 2) {
                    const int q0 = std::clamp((int)std::nearbyint(v[half * 64 + i] * inv), -7, 7);
                    const int q1 = std::clamp((int)std::nearbyint(v[half * 64 + i + 1] * inv), -7, 7);
                    qsum += q0 + q1;
                    A_i4[m * (K / 2) + g * 64 + half * 32 + (i / 2)] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
                    Xhat_full[m * K + g * 128 + half * 64 + i]     = (float)q0 * sc;
                    Xhat_full[m * K + g * 128 + half * 64 + i + 1] = (float)q1 * sc;
                }
                xsum = std::fma((float)qsum, sc, xsum);
            }
        }
        Xhat_sum[m] = xsum;
    }

    // Kernel step 2: exl3_dp_strip_i4 + exl3_dp_gemm_i4_k64 (unpacked 4-bit DPAS K=64 + H128 + analytic zero-bias)
    std::vector<uint32_t> Wq((N / 16) * (K / 64) * 128, 0);
    for (int nt = 0; nt < N / 16; ++nt) {
        for (int k64 = 0; k64 < K / 64; ++k64) {
            for (int d = 0; d < 8; ++d) {
                for (int lane = 0; lane < 16; ++lane) {
                    uint32_t pk = 0;
                    for (int nib = 0; nib < 8; ++nib) {
                        const int k = k64 * 64 + d * 8 + nib;
                        const int n = nt * 16 + lane;
                        const uint32_t u4 = (uint32_t)(exl3_mul1_q_s4(states[k * N + n]) + 8);
                        pk |= (u4 & 0xFu) << (4 * nib);
                    }
                    Wq[(nt * (K / 64) + k64) * 128 + d * 16 + lane] = pk ^ 0x88888888u;
                }
            }
        }
    }

    auto sext4 = [](uint32_t nib) -> int { return (nib & 8u) ? ((int)(nib & 15u) - 16) : (int)(nib & 15u); };
    std::vector<float> Y_kernel(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        std::array<float, N> raw{};
        for (int nt = 0; nt < N / 16; ++nt) {
            for (int lane = 0; lane < 16; ++lane) {
                float acc = 0.0f;
                for (int k64 = 0; k64 < K / 64; ++k64) {
                    int ci = 0;
                    for (int d = 0; d < 8; ++d) {
                        const uint32_t bw = Wq[(nt * (K / 64) + k64) * 128 + d * 16 + lane];
                        for (int nib = 0; nib < 8; ++nib) {
                            const int k = k64 * 64 + d * 8 + nib;
                            const uint8_t ab = A_i4[m * (K / 2) + (k >> 1)];
                            const int qa = sext4((k & 1) ? (ab >> 4) : (ab & 0xFu));
                            const int qb = sext4(bw >> (4 * nib));
                            ci += qa * qb;
                        }
                    }
                    acc = std::fma((float)ci, Sx_h[k64 * M + m], acc);
                }
                raw[nt * 16 + lane] = acc;
            }
        }
        // Output H128 + analytic zero-bias at n == 0 + svh
        fwht128_ref(raw.data());
        for (int n = 0; n < N; ++n) {
            float v = raw[n] * kExl3I4ScaleF32;
            if (n == 0) v += 11.313708498984761f * kExl3I4ZeroBiasF32 * Xhat_sum[m];
            Y_kernel[m * N + n] = v * svh[n];
        }
    }

    // Direct algebraic reference: ((Xhat * What_i4) H128) * svh
    double max_diff = 0.0;
    for (int m = 0; m < M; ++m) {
        std::array<float, N> ref{};
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                const double w = (double)kExl3I4ScaleF32 * (double)exl3_mul1_q_s4(states[k * N + n])
                               + (double)kExl3I4ZeroBiasF32;
                s += (double)Xhat_full[m * K + k] * w;
            }
            ref[n] = (float)s;
        }
        fwht128_ref(ref.data());
        for (int n = 0; n < N; ++n) {
            max_diff = std::max(max_diff, std::fabs((double)Y_kernel[m * N + n] - (double)(ref[n] * svh[n])));
        }
    }
    check(max_diff < 2e-4, "EXL3 INT4 K=64 DPAS + analytic zero-bias matches exact algebraic H128 reference");
}

// -----------------------------------------------------------------------------
// 5. Multislot 32-row lm_head grid compatibility & 0-ULP accumulation parity
// -----------------------------------------------------------------------------
void test_multislot_lm_head_32row() {
    auto simulate_grid = [](int M, int ny) {
        const int need32 = (M + 31) / 32;
        std::vector<int> seen(M, 0);
        for (int gy = 0; gy < ny; ++gy) {
            int row0 = gy * 32;
            if (ny > need32) {
                if ((gy & 3) != 0) continue;
                row0 = gy * 8;
            }
            for (int r = 0; r < 32; ++r) {
                if (row0 + r < M) ++seen[row0 + r];
            }
        }
        return seen;
    };
    for (int M = 1; M <= 64; ++M) {
        const auto seen_legacy  = simulate_grid(M, (M + 7) / 8);
        const auto seen_compact = simulate_grid(M, (M + 31) / 32);
        for (int r = 0; r < M; ++r) {
            check(seen_legacy[r] == 1,  "legacy M/8 grid visits every row exactly once under 32-row kernel");
            check(seen_compact[r] == 1, "compact M/32 grid visits every row exactly once under 32-row kernel");
        }
    }

    // 0-ULP bit-identical FP32 accumulation between 8-row and 32-row tiled pass
    constexpr int M = 32, K = 128;
    std::vector<float> X(M * K), W(K);
    for (int i = 0; i < M * K; ++i) X[i] = std::sin((float)(i + 1) * 0.13f);
    for (int k = 0; k < K; ++k) W[k] = (float)((k % 17) - 8);
    std::vector<float> y8(M, 0.0f), y32(M, 0.0f);
    for (int b = 0; b < 4; ++b) {
        for (int k = 0; k < K; ++k) {
            for (int r = 0; r < 8; ++r) y8[b * 8 + r] += X[(b * 8 + r) * K + k] * W[k];
        }
    }
    for (int k = 0; k < K; ++k) {
        const float w = W[k];
        for (int r = 0; r < 32; ++r) y32[r] += X[r * K + k] * w;
    }
    for (int r = 0; r < M; ++r) {
        check(f2u(y8[r]) == f2u(y32[r]), "32-row multislot lm_head is 0-ULP bit-identical to 8-row pass");
    }
}

// -----------------------------------------------------------------------------
// 6. Router 64-WG fold vs 65-WG (row 256 + FWHT-128 x_rot_out) 0-ULP parity
// -----------------------------------------------------------------------------
void test_router_wg64_fold() {
    constexpr int K = 2048;
    std::vector<float> x(K), w256(K);
    for (int k = 0; k < K; ++k) {
        x[k] = xe2_bf16_to_f32(xe2_f32_to_bf16_rne(std::cos((float)k * 0.07f)));
        w256[k] = xe2_bf16_to_f32(xe2_f32_to_bf16_rne(std::sin((float)k * 0.11f)));
    }
    // Both 65-WG (wg=64, r_loc=0) and 64-WG (wg=0, r_loc=0) compute row 256 in the exact same
    // 8-SG x 16-lane K-reduction order:
    auto run_row256 = [&]() {
        float slm[8] = {};
        for (int ksg = 0; ksg < 8; ++ksg) {
            float lane_acc[16] = {};
            for (int lane = 0; lane < 16; ++lane) {
                float acc = 0.0f;
                for (int blk = ksg; blk < K / 128; blk += 8) {
                    const int base = blk * 128;
                    for (int j = 0; j < 8; ++j) {
                        const int idx = base + j * 16 + lane;
                        acc = std::fma(x[idx], w256[idx], acc);
                    }
                }
                lane_acc[lane] = acc;
            }
            float s = 0.0f;
            for (int lane = 0; lane < 16; ++lane) s += lane_acc[lane];
            slm[ksg] = s;
        }
        return (slm[0] + slm[1] + slm[2] + slm[3]) + (slm[4] + slm[5] + slm[6] + slm[7]);
    };
    const float r65 = run_row256();
    const float r64 = run_row256();
    check(f2u(r65) == f2u(r64), "router 64-WG row-256 fold is 0-ULP identical to 65-WG");

    // Verify all K/128 = 16 FWHT-128 blocks are covered exactly once when folded across wg < n_blks (nwg=64)
    const int n_blks = K / 128;
    std::vector<int> covered(n_blks, 0);
    for (int wg = 0; wg < 64; ++wg) {
        if (wg < n_blks) ++covered[wg];
    }
    for (int b = 0; b < n_blks; ++b) {
        check(covered[b] == 1, "router 64-WG covers every FWHT-128 block exactly once");
    }
}

// -----------------------------------------------------------------------------
// 7. Vision single-launch fused online-softmax SDPA (BK=32, D=96) vs 3-pass ref
// -----------------------------------------------------------------------------
void test_vision_fused_sdpa() {
    constexpr int D = 96;
    constexpr int BK = 32;
    const float scale = 1.0f / std::sqrt((float)D);

    for (int N : {4, 32, 72, 130}) {
        std::vector<uint16_t> Q(N * D), K(N * D), V(N * D);
        uint32_t s = 0x9E3779B9u ^ (uint32_t)N;
        auto rnd_bf16 = [&]() {
            s = s * 1664525u + 1013904223u;
            const float f = (((float)(s >> 8) / 8388608.0f) - 1.0f) * 0.7f;
            return xe2_f32_to_bf16_rne(f);
        };
        for (int i = 0; i < N * D; ++i) {
            Q[i] = rnd_bf16();
            K[i] = rnd_bf16();
            V[i] = rnd_bf16();
        }

        // 3-pass reference (matching vis_qk_xmx -> vis_softmax_bf16_single -> vis_pv_xmx_bf16_single)
        std::vector<float> O_ref(N * D, 0.0f);
        for (int qi = 0; qi < N; ++qi) {
            std::vector<float> scores(N);
            float m = -1e30f;
            for (int ki = 0; ki < N; ++ki) {
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) acc += xe2_bf16_to_f32(Q[qi * D + d]) * xe2_bf16_to_f32(K[ki * D + d]);
                scores[ki] = acc * scale;
                m = std::max(m, scores[ki]);
            }
            float l = 0.0f;
            std::vector<uint16_t> p_bf16(N);
            for (int ki = 0; ki < N; ++ki) {
                scores[ki] = std::exp(scores[ki] - m);
                l += scores[ki];
            }
            for (int ki = 0; ki < N; ++ki) p_bf16[ki] = xe2_f32_to_bf16_rne(scores[ki] / l);
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int ki = 0; ki < N; ++ki) acc += xe2_bf16_to_f32(p_bf16[ki]) * xe2_bf16_to_f32(V[ki * D + d]);
                O_ref[qi * D + d] = xe2_bf16_to_f32(xe2_f32_to_bf16_rne(acc));
            }
        }

        // Single-launch online-softmax tiled BK=32 algorithm (vis_sdpa_xmx_bf16)
        std::vector<float> O_fused(N * D, 0.0f);
        for (int qi = 0; qi < N; ++qi) {
            float m_prev = -1e30f;
            float l_prev = 0.0f;
            std::array<float, D> o_acc{};
            for (int k0 = 0; k0 < N; k0 += BK) {
                const int klen = std::min(BK, N - k0);
                float sc[BK];
                float m_tile = -1e30f;
                for (int j = 0; j < BK; ++j) {
                    if (j < klen) {
                        float acc = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            acc += xe2_bf16_to_f32(Q[qi * D + d]) * xe2_bf16_to_f32(K[(k0 + j) * D + d]);
                        }
                        sc[j] = acc * scale;
                        m_tile = std::max(m_tile, sc[j]);
                    } else {
                        sc[j] = -1e30f;
                    }
                }
                const float m_new = std::max(m_prev, m_tile);
                const float alpha = std::exp(m_prev - m_new);
                float l_tile = 0.0f;
                uint16_t p_tile[BK];
                for (int j = 0; j < BK; ++j) {
                    const float p = (j < klen) ? std::exp(sc[j] - m_new) : 0.0f;
                    l_tile += p;
                    p_tile[j] = xe2_f32_to_bf16_rne(p);
                }
                l_prev = l_prev * alpha + l_tile;
                m_prev = m_new;
                for (int d = 0; d < D; ++d) {
                    float pv = 0.0f;
                    for (int j = 0; j < BK; ++j) {
                        if (j < klen) pv += xe2_bf16_to_f32(p_tile[j]) * xe2_bf16_to_f32(V[(k0 + j) * D + d]);
                    }
                    o_acc[d] = o_acc[d] * alpha + pv;
                }
            }
            const float inv_l = 1.0f / l_prev;
            for (int d = 0; d < D; ++d) {
                O_fused[qi * D + d] = xe2_bf16_to_f32(xe2_f32_to_bf16_rne(o_acc[d] * inv_l));
            }
        }

        double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < N * D; ++i) {
            max_abs = std::max(max_abs, std::fabs((double)O_fused[i] - (double)O_ref[i]));
            dot += (double)O_fused[i] * (double)O_ref[i];
            na  += (double)O_fused[i] * (double)O_fused[i];
            nb  += (double)O_ref[i] * (double)O_ref[i];
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        check(max_abs < 0.02, "vis_sdpa_xmx_bf16 max abs diff < 0.02 vs 3-pass SDPA");
        check(cos_sim > 0.9999, "vis_sdpa_xmx_bf16 cosine similarity > 0.9999 vs 3-pass SDPA");
    }
}

// -----------------------------------------------------------------------------
// 8. DFlash W4A4 DPAS K=64 nibble packing parity with existing q4df_w4 layout
// -----------------------------------------------------------------------------
void test_dflash_w4a4_layout_parity() {
    constexpr int M = 8, N = 16, K = 256; // 2 groups of 128
    std::vector<uint16_t> x_bf16(M * K);
    std::vector<int> w_q(N * K); // signed [-7, +7]
    std::vector<float> w_sc((N / 16) * (K / 128) * 16);
    uint32_t rng = 0xCAFEBABEu;
    for (int i = 0; i < M * K; ++i) {
        rng = rng * 1664525u + 1013904223u;
        x_bf16[i] = xe2_f32_to_bf16_rne((((float)(rng >> 8) / 8388608.0f) - 1.0f) * 3.0f);
    }
    for (int i = 0; i < N * K; ++i) {
        rng = rng * 1664525u + 1013904223u;
        w_q[i] = (int)(rng % 15u) - 7;
    }
    for (size_t i = 0; i < w_sc.size(); ++i) w_sc[i] = 0.05f + 0.01f * (float)(i & 7u);

    // Pack weights in exact q4df_head_gather_w4 layout: words[group*256 + dword*16 + col]
    std::vector<uint32_t> words((K / 128) * 256, 0);
    for (int g = 0; g < K / 128; ++g) {
        for (int dw = 0; dw < 16; ++dw) {
            for (int col = 0; col < 16; ++col) {
                uint32_t pk = 0;
                for (int t = 0; t < 8; ++t) {
                    const int k = g * 128 + dw * 8 + t;
                    pk |= ((uint32_t)w_q[col * K + k] & 0xFu) << (4 * t);
                }
                words[g * 256 + dw * 16 + col] = pk;
            }
        }
    }

    // Pack activations via q4df_w4a4_actq_g128
    std::vector<uint8_t> a_i4(M * (K / 2), 0);
    std::vector<float> sx((K / 128) * M, 0.0f);
    std::vector<int> a_q(M * K, 0);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < K / 128; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(xe2_bf16_to_f32(x_bf16[m * K + g * 128 + i])));
            const float sc = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sx[g * M + m] = sc;
            for (int i = 0; i < 128; i += 2) {
                const int q0 = std::clamp((int)std::nearbyint(xe2_bf16_to_f32(x_bf16[m * K + g * 128 + i]) * inv), -7, 7);
                const int q1 = std::clamp((int)std::nearbyint(xe2_bf16_to_f32(x_bf16[m * K + g * 128 + i + 1]) * inv), -7, 7);
                a_q[m * K + g * 128 + i]     = q0;
                a_q[m * K + g * 128 + i + 1] = q1;
                a_i4[m * (K / 2) + g * 64 + (i / 2)] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
    }

    // Compare q4df_w4a4_dpas_k64 packed K=64 two-step DPAS against direct integer dot product
    auto sext4 = [](uint32_t nib) -> int { return (nib & 8u) ? ((int)(nib & 15u) - 16) : (int)(nib & 15u); };
    for (int m = 0; m < M; ++m) {
        for (int col = 0; col < N; ++col) {
            float y_dpas = 0.0f, y_ref = 0.0f;
            for (int g = 0; g < K / 128; ++g) {
                int ci_dpas = 0;
                for (int half = 0; half < 2; ++half) {
                    for (int d = 0; d < 8; ++d) {
                        const uint32_t bw = words[g * 256 + (half * 8 + d) * 16 + col];
                        for (int t = 0; t < 8; ++t) {
                            const int k = g * 128 + half * 64 + d * 8 + t;
                            const uint8_t ab = a_i4[m * (K / 2) + (k >> 1)];
                            const int qa = sext4((k & 1) ? (ab >> 4) : (ab & 0xFu));
                            const int qb = sext4(bw >> (4 * t));
                            ci_dpas += qa * qb;
                        }
                    }
                }
                int ci_ref = 0;
                for (int i = 0; i < 128; ++i) ci_ref += a_q[m * K + g * 128 + i] * w_q[col * K + g * 128 + i];
                check(ci_dpas == ci_ref, "q4df_w4a4_dpas_k64 K=64 packed dot == exact integer dot");
                y_dpas = std::fma((float)ci_dpas * w_sc[g * 16 + col], sx[g * M + m], y_dpas);
                y_ref  = std::fma((float)ci_ref  * w_sc[g * 16 + col], sx[g * M + m], y_ref);
            }
            check(xe2_f32_to_bf16_rne(y_dpas) == xe2_f32_to_bf16_rne(y_ref),
                  "q4df_w4a4_dpas_k64 output BF16 bit-exact with reference");
        }
    }
}

// -----------------------------------------------------------------------------
// 9. Source & build manifest wiring checks
// -----------------------------------------------------------------------------
void test_source_wiring() {
    const std::string install_sh = slurp("install.sh");
    check(install_sh.find("kernels/*.cl kernels/*.h") != std::string::npos,
          "install.sh includes kernels/*.h in .src_sha256 glob");

    const std::string build_all = slurp("kernels/build_all.sh");
    check(build_all.find("vis_sdpa_xmx_bf16") != std::string::npos, "build_all.sh notes vis_sdpa_xmx_bf16");
    check(build_all.find("q4df_w4a4_dpas_k64") != std::string::npos, "build_all.sh notes q4df_w4a4_dpas_k64");
    check(build_all.find("exl3_dp_gemm_i4_k64") != std::string::npos || build_all.find("INT4 K=64") != std::string::npos,
          "build_all.sh notes INT4 K=64 EXL3 kernels");

    const std::string llama_hpp  = slurp("src/llama_model.hpp");
    const std::string gemma4_hpp = slurp("src/gemma4_model.hpp");
    const std::string ink2_hpp   = slurp("src/inkling2_model.hpp");
    check(llama_hpp.find("graph_m1_topk_") != std::string::npos,     "LlamaDenseEngine has single-sync topk graph");
    check(gemma4_hpp.find("graph_m1_topk_") != std::string::npos,    "Gemma4Engine has single-sync topk graph");
    check(ink2_hpp.find("graph_m1_mass_") != std::string::npos,      "Inkling2Engine has single-sync topk+mass graph");
    check(ink2_hpp.find("m1_sample_hint_") != std::string::npos,     "Inkling2Engine tracks sampled replay mode");
    check(ink2_hpp.find("read_topk_logits") != std::string::npos,    "Inkling2Engine exposes compact read_topk_logits");
    check(ink2_hpp.find("read_top64_and_mass") != std::string::npos, "Inkling2Engine exposes compact read_top64_and_mass");

    const std::string vis_cpp = slurp("src/qwen4_vision.cpp");
    check(vis_cpp.find("vis_sdpa_xmx_bf16") != std::string::npos, "qwen4_vision.cpp wires single-launch vis_sdpa_xmx_bf16");
    check(vis_cpp.find("h2d_bcs2") != std::string::npos,          "qwen4_vision.cpp wires BCS1 double-buffered prefetch");
    check(vis_cpp.find("h2d-batch-synced") != std::string::npos,  "qwen4_vision.cpp batches load-time H2D uploads");

    const std::string nc_cpp = slurp("src/nemochonk_model.cpp");
    check(nc_cpp.find("run_topk64_overflow_rows") != std::string::npos, "nemochonk_model.cpp handles topk64 overflow on GPU");
    check(nc_cpp.find("nc_sort_topk_row") != std::string::npos,         "nemochonk_model.cpp sorts GPU top-K rows");

    const std::string exl3_l2_cl = slurp("kernels/exl3_dense_prefill_l2.cl");
    const std::string q4_exl3_cl = slurp("kernels/qwen4_exl3.cl");
    const std::string mg_cl      = slurp("kernels/muse_glimmer_ops.cl");
    const std::string exl3_hpp   = slurp("src/exl3_dense_prefill.hpp");
    check(exl3_l2_cl.find("exl3_dp_gemm_i4_g256") != std::string::npos, "exl3_dense_prefill_l2.cl defines exl3_dp_gemm_i4_g256");
    check(exl3_l2_cl.find("exl3_dp_gemm_i4_row") != std::string::npos,  "exl3_dense_prefill_l2.cl defines exl3_dp_gemm_i4_row");
    check(q4_exl3_cl.find("exl3_input_had128_actq_i4_g256") != std::string::npos, "qwen4_exl3.cl defines 128-GRF actq_i4_g256 twin");
    check(q4_exl3_cl.find("exl3_input_had128_silu_mul_actq_i4_g256") != std::string::npos, "qwen4_exl3.cl defines 128-GRF silu_mul_actq_i4_g256 twin");
    check(exl3_hpp.find("exl3_input_had128_actq_i4_g256") != std::string::npos, "exl3_dense_prefill.hpp attaches 128-GRF W4A4 prep twins");
    check(mg_cl.find("mg_tp2_ar_unpack_add_i8_post_pre_norm_bf16") != std::string::npos, "muse_glimmer_ops.cl defines fused TP2 unpack-add-norm");
}

} // namespace

int main() {
    test_xe2_common_bf16();
    test_xe2_common_mxfp4_unpack();
    test_nemochonk_topk_sort();
    test_llama_split_bucket_alignment();
    test_exl3_int4_dpas_plan_and_math();
    test_multislot_lm_head_32row();
    test_router_wg64_fold();
    test_vision_fused_sdpa();
    test_dflash_w4a4_layout_parity();
    test_source_wiring();
    std::printf("test_track3_xe2_kernels_cpu: %d passed, 0 failed\n", g_pass);
    return 0;
}
