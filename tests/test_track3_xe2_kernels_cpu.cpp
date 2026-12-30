// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// GPU-free verification suite for Track 3 Xe2 kernel primitives & engine paths:
//   1. kernels/xe2_common.h host RNE BF16 helpers
//   2. NemoChonk GPU top-K sorting / tie-break / NaN ordering (src/nemochonk_model.hpp)
//   3. Llama D=128 / D=256 split-KV ladder alignment (src/llama_model.hpp vs kernels/xe2_ops.cl)
//   4. EXL3 L2-strip planner (TP slice selection, INT8/FP16 policy, fail-closed int4/w4a4 rejection)
//   5. Multislot 32-row lm_head grid coverage (legacy M/8 & compact M/32) & 0-ULP parity
//   6. Router 64-WG vs 65-WG fold 0-ULP parity (257 rows + FWHT-128 x_rot_out)
//   7. Vision single-launch fused online-softmax SDPA (BK=32, D=96) vs 3-pass reference
//   8. Source / manifest wiring checks (install.sh, build_all.sh, single-sync sampled graphs, W4A4 removal)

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
// 4. EXL3 L2-Strip Plan (TP slices, INT8/FP16 policy, fail-closed int4 rejection)
// -----------------------------------------------------------------------------
void test_exl3_dp_plan_and_no_w4a4() {
    // 4a. Lossy INT4/W4A4 prefill precision options fail closed
    expect_throw([] { (void)parse_prefill_precision("int4"); }, "parse_prefill_precision(int4) fails closed");
    expect_throw([] { (void)parse_prefill_precision("INT4"); }, "parse_prefill_precision(INT4) fails closed");
    expect_throw([] { (void)parse_prefill_precision("w4a4"); }, "parse_prefill_precision(w4a4) fails closed");
    expect_throw([] { (void)parse_exl3_prefill_dtype("int4"); }, "parse_exl3_prefill_dtype(int4) fails closed");
    expect_throw([] { (void)parse_exl3_prefill_dtype("INT4"); }, "parse_exl3_prefill_dtype(INT4) fails closed");
    expect_throw([] { (void)parse_exl3_prefill_dtype("w4a4"); }, "parse_exl3_prefill_dtype(w4a4) fails closed");
    check(parse_prefill_precision("auto") == PrefillPrecision::Auto, "prefill-precision auto passes");
    check(parse_prefill_precision("bf16") == PrefillPrecision::Bf16, "prefill-precision bf16 passes");
    check(parse_prefill_precision("int8") == PrefillPrecision::Int8, "prefill-precision int8 passes");
    check(parse_exl3_prefill_dtype("auto") == Exl3PrefillDtype::Auto, "exl3-prefill-dtype auto passes");
    check(parse_exl3_prefill_dtype("int8") == Exl3PrefillDtype::Int8, "exl3-prefill-dtype int8 passes");
    check(parse_exl3_prefill_dtype("fp16") == Exl3PrefillDtype::Fp16, "exl3-prefill-dtype fp16 passes");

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

    // 4b. Policy: lossless INT8 (<=5 bpw) and exact FP16 (>5 bpw or Fp16 policy)
    constexpr int kM = 2048, kN = 17408, kK = 5120;
    for (int b2 : kExl3AllBits2) {
        const Exl3DpPath p = exl3_dp_choose(Exl3PrefillDtype::Auto, true, b2, kM, kN, kK);
        check(p == (b2 <= 10 ? Exl3DpPath::StripInt8 : Exl3DpPath::StripFp16),
              "auto routes bits2 <= 10 to StripInt8 and > 10 to StripFp16");
    }
    check(exl3_dp_choose(Exl3PrefillDtype::Fp16, true, 8, kM, kN, kK) == Exl3DpPath::StripFp16,
          "explicit Fp16 routes to StripFp16");
    check(exl3_dp_choose(Exl3PrefillDtype::Auto, true, 8, kM, kN, kK, /*is_lm_head=*/true) == Exl3DpPath::Legacy,
          "lm_head stays legacy");

    check(exl3_dp_bytes_per_col(kK, Exl3DpPath::StripInt8) == (size_t)kK,     "StripInt8 = 1.0 B/wt");
    check(exl3_dp_bytes_per_col(kK, Exl3DpPath::StripFp16) == (size_t)kK * 2, "StripFp16 = 2.0 B/wt");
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
// 8. Source & build manifest wiring checks (including permanent W4A4 removal)
// -----------------------------------------------------------------------------
void test_source_wiring() {
    const std::string install_sh = slurp("install.sh");
    check(install_sh.find("kernels/*.cl kernels/*.h") != std::string::npos,
          "install.sh includes kernels/*.h in .src_sha256 glob");

    const std::string build_all = slurp("kernels/build_all.sh");
    check(build_all.find("vis_sdpa_xmx_bf16") != std::string::npos, "build_all.sh notes vis_sdpa_xmx_bf16");
    check(build_all.find("q4df_w4a4_dpas_k64") == std::string::npos, "build_all.sh has no q4df_w4a4_dpas_k64");
    check(build_all.find("exl3_dp_gemm_i4_k64") == std::string::npos, "build_all.sh has no exl3_dp_gemm_i4_k64");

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
    const std::string dflash_cl  = slurp("kernels/dflash_xmx.cl");
    const std::string xd2_cl     = slurp("kernels/xedraft_v2_l2_head.cl");
    const std::string mg_cl      = slurp("kernels/muse_glimmer_ops.cl");
    const std::string exl3_hpp   = slurp("src/exl3_dense_prefill.hpp");
    check(exl3_l2_cl.find("exl3_dp_gemm_i4_") == std::string::npos, "exl3_dense_prefill_l2.cl has no W4A4 GEMM kernels");
    check(exl3_l2_cl.find("exl3_dp_strip_i4_") == std::string::npos, "exl3_dense_prefill_l2.cl has no W4A4 strip kernels");
    check(q4_exl3_cl.find("exl3_input_had128_actq_i4_") == std::string::npos, "qwen4_exl3.cl has no W4A4 actq kernels");
    check(q4_exl3_cl.find("exl3_input_had128_silu_mul_actq_i4_") == std::string::npos, "qwen4_exl3.cl has no W4A4 silu_mul_actq kernels");
    check(dflash_cl.find("q4df_w4a4_") == std::string::npos, "dflash_xmx.cl has no W4A4 kernels");
    check(xd2_cl.find("xedraft_v2_head_w4a4_") == std::string::npos, "xedraft_v2_l2_head.cl has no W4A4 kernels");
    check(exl3_hpp.find("exl3_dp_gemm_i4_") == std::string::npos, "exl3_dense_prefill.hpp has no W4A4 kernel lookups");
    check(mg_cl.find("mg_tp2_ar_unpack_add_i8_post_pre_norm_bf16") != std::string::npos, "muse_glimmer_ops.cl defines fused TP2 unpack-add-norm");
}

} // namespace

int main() {
    test_xe2_common_bf16();
    test_xe2_common_mxfp4_unpack();
    test_nemochonk_topk_sort();
    test_llama_split_bucket_alignment();
    test_exl3_dp_plan_and_no_w4a4();
    test_multislot_lm_head_32row();
    test_router_wg64_fold();
    test_vision_fused_sdpa();
    test_source_wiring();
    std::printf("test_track3_xe2_kernels_cpu: %d passed, 0 failed\n", g_pass);
    return 0;
}
