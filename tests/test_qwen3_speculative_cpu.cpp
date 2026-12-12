// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free CPU unit tests for Qwen3.5-4B Verify options, Qwen3.8-27B TP=2 speculative decode (DFlash-2 & Native MTP),
// Adaptive-K verify cost/policy convergence, and MTP config/geometry validation.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o test_qwen3_speculative_cpu tests/test_qwen3_speculative_cpu.cpp && ./test_qwen3_speculative_cpu
//
#include "../src/qwen3_hybrid_layout.hpp"
#include "../src/qwen4_adaptive_k.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

template <class Fn>
static bool throws(Fn fn) {
    try { fn(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    using namespace xe2;

    // Qwen3.8-27B global geometry: H=5120, I=17408, Hq=24, Hkv=4, D=256, Hk=16, Hv=48.
    const Q3Dims q3_27b{5120, 17408, 24, 4, 256, 16, 48};

    // 1. MTP geometry validation (fail-closed)
    q3_validate_mtp_geometry(q3_27b, 64, true);
    CHECK(q3_validate_mtp_geometry(q3_27b, 5120, 17408, 24, 4, 256, 1), "valid 27B MTP sidecar matches");
    CHECK(!q3_validate_mtp_geometry(q3_27b, 4096, 17408, 24, 4, 256, 1), "reject hidden mismatch");
    CHECK(!q3_validate_mtp_geometry(q3_27b, 5120, 17408, 16, 4, 256, 1), "reject num_heads mismatch");
    CHECK(!q3_validate_mtp_geometry(q3_27b, 5120, 17408, 24, 4, 256, 0), "reject 0 MTP layers");
    CHECK(throws([&] { q3_validate_mtp_geometry(q3_27b, 32, true); }), "reject wrong rotary_dim");
    CHECK(throws([&] { q3_validate_mtp_geometry(q3_27b, 64, false); }), "reject missing attn_output_gate");
    Q3Dims bad_d = q3_27b;
    bad_d.D = 128;
    CHECK(throws([&] { q3_validate_mtp_geometry(bad_d, 64, true); }), "reject head_dim != 256");

    // 2. MTP fc [H, 2*H] column split & footprint accounting
    auto fc_cols = q3_split_fc_col_ranges(q3_27b.H);
    CHECK(fc_cols.first.begin == 0 && fc_cols.first.count == 5120 &&
          fc_cols.second.begin == 5120 && fc_cols.second.count == 5120,
          "mtp.fc splits cleanly into [emb, hid]");
    CHECK(throws([&] { q3_split_fc_col_ranges(5000); }), "reject non-128-aligned H");

    const size_t mtp_w_i8 = q3_mtp_weight_bytes(q3_27b, true);
    const size_t mtp_w_bf16 = q3_mtp_weight_bytes(q3_27b, false);
    CHECK(mtp_w_i8 < mtp_w_bf16 && mtp_w_i8 > (380ULL << 20) && mtp_w_i8 < (460ULL << 20),
          "27B INT8 MTP weights ~405 MiB (got %.1f MiB)", mtp_w_i8 / 1048576.0);
    const size_t mtp_kv_128k = q3_mtp_kv_bytes(q3_27b, 131072);
    CHECK(mtp_kv_128k == 2ULL * 131072ULL * 4ULL * 256ULL * 2ULL,
          "27B MTP KV at 128K is 512 MiB (got %zu)", mtp_kv_128k);

    // 3. Qwen3 TP=2 speculative verify/commit/rollback span validation
    for (int tp_rank : {0, 1}) {
        const Q3Dims loc = q3_local_dims(q3_27b, {tp_rank, 2});
        CHECK(loc.Hv == 24 && loc.Hkv == 2 && loc.Hq == 12 && loc.I == 8704, "tp=2 rank %d dims", tp_rank);
        const Q3ScratchPerRow sr = q3_scratch_per_row(loc);
        const Q3ScratchPerRow sg = q3_scratch_per_row(q3_27b);
        CHECK(sg.proj > sr.proj && sg.q == 2 * sr.q, "rank-0 MTP uses global scratch dims while rank-1 stays local");
    }
    CHECK(q3_commit_span_valid(0, 1, 8, 32768), "commit 1 valid");
    CHECK(q3_commit_span_valid(32760, 8, 8, 32768), "commit tail exact fit valid");
    CHECK(!q3_commit_span_valid(32761, 8, 8, 32768), "reject commit past max_seq (rollback guard)");
    CHECK(!q3_commit_span_valid(10, 0, 8, 32768), "reject n_commit <= 0");
    CHECK(!q3_commit_span_valid(10, 9, 8, 32768), "reject n_commit > max_decode_batch");
    CHECK(!q3_commit_span_valid(-1, 2, 8, 32768), "reject negative pos0");

    // 4. DFlash-2 split buckets across sliding window
    CHECK(q3_dflash_splits(0, 512, 7, 32) == 1, "short ctx uses 1 split");
    CHECK(q3_dflash_splits(250, 512, 7, 32) == 8, "mid ctx uses 8 splits");
    CHECK(q3_dflash_splits(600, 1024, 7, 32) == 16, "window ~600 uses 16 splits");
    CHECK(q3_dflash_splits(1900, 2048, 7, 32) == 32, "window ~2048 uses 32 splits");

    // 5. Qwen4VerifyCost + Qwen4AdaptiveK convergence on TP=2 Qwen3.8-27B latency regime
    Qwen4VerifyCost cost_tp2(2);
    // Simulate Qwen3.8-27B TP=2 verify cost (~19ms at M=2, ~22.5ms at M=8) & draft fixed (~3.5ms)
    for (int step = 0; step < 6; ++step) {
        cost_tp2.observe(2, 19.0, 3.5);
        cost_tp2.observe(8, 22.5, 3.5);
    }
    CHECK(std::fabs(cost_tp2.ver_ms(2) - 19.0) < 0.05 && std::fabs(cost_tp2.ver_ms(8) - 22.5) < 0.05,
          "measured M=2 and M=8 verify latencies calibrate cleanly");
    CHECK(cost_tp2.ver_ms(4) > cost_tp2.ver_ms(2) && cost_tp2.ver_ms(4) < cost_tp2.ver_ms(8),
          "interpolated M=4 stays monotonic");

    Qwen4AdaptiveK policy;
    float low_conf[7]  = {0.20f, 0.15f, 0.10f, 0.05f, 0.05f, 0.05f, 0.05f};
    float high_conf[7] = {0.98f, 0.96f, 0.95f, 0.93f, 0.91f, 0.89f, 0.86f};
    // Drain warmup steps (first 3 calls to choose() always probe k_cap).
    for (int w = 0; w < Qwen4AdaptiveK::kWarmupSteps; ++w) {
        CHECK(policy.choose(low_conf, 7, cost_tp2) == 7, "warmup step %d returns k_cap", w);
    }
    for (int i = 0; i < 40; ++i) {
        policy.observe(7, 0);
        policy.observe(7, 1);
    }
    int k_low = policy.choose(low_conf, 7, cost_tp2);
    CHECK(k_low >= 1 && k_low < 7, "low confidence / low EMA picks compact K=%d < 7", k_low);
    for (int i = 0; i < 80; ++i) {
        policy.observe(7, 6);
    }
    int k_hi_after = policy.choose(high_conf, 7, cost_tp2);
    CHECK(k_hi_after > k_low, "high EMA + high conf picks wider K (%d > %d)",
          k_hi_after, k_low);

    // 6. Top-1 confidence softmax normalization invariant
    float scores[4] = {2.0f, 1.0f, 0.0f, -1.0f};
    float tp1 = top_prob_t1(scores, 4);
    CHECK(tp1 > 0.60f && tp1 < 0.70f, "top_prob_t1 softmax peak %.4f", tp1);

    // 7. A child option must never disappear because the pre-rotation path was disabled.
    for (int mask = 0; mask < 8; ++mask) {
        const auto check_rot = [mask](bool exact, int cols) {
            return throws([&] { q3_validate_prerotation(exact, cols, mask & 1, mask & 2, mask & 4); });
        };
        CHECK(check_rot(false, 0) == (mask != 0), "default numerics, rotation mask %d", mask);
        CHECK(check_rot(true, 0) == (mask != 0), "exact only, rotation mask %d", mask);
        CHECK(check_rot(false, 1), "pre-rotation needs exact verify, mask %d", mask);
        CHECK(!check_rot(true, 1), "long-context settings, mask %d", mask);
        CHECK(!check_rot(true, 2560), "narrow M4 threshold is inclusive, mask %d", mask);
        CHECK(check_rot(true, 2561) == ((mask & 4) != 0), "narrow M4 excluded, mask %d", mask);
    }

    // 8. Verify can run without native MTP. Only catchup pruning requires W8 projections.
    q3_validate_mtp_optimizations(false, false, false, false);
    q3_validate_mtp_optimizations(true, false, true, false);
    q3_validate_mtp_optimizations(false, true, true, true);
    q3_validate_mtp_optimizations(true, true, true, true);
    CHECK(throws([] { q3_validate_mtp_optimizations(true, false, false, false); }), "GPU commit needs MTP");
    CHECK(throws([] { q3_validate_mtp_optimizations(false, true, false, false); }), "catchup needs MTP");
    CHECK(throws([] { q3_validate_mtp_optimizations(false, true, true, false); }), "reject pruned W4 catchup");

    std::printf("%s: %d checks, %d failed\n", g_failed ? "FAIL" : "PASS", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
