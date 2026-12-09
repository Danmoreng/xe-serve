// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of how the Qwen3 hybrid engine dispatches a speculative verify batch (src/qwen3_hybrid_layout.hpp):
// which GEMM path every M takes, that the activation scratch holds it, the KV cache size per --kv-quant, and the split
// count of each recorded graph.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o test_qwen3_verify_cpu tests/test_qwen3_verify_cpu.cpp && ./test_qwen3_verify_cpu
//
// What a failure means: a verify batch would fall onto a slower or different-numerics path (greedy drafting no longer
// matches serial greedy), overrun the activation scratch, or split attention differently from serial decode.
#include "../src/qwen3_hybrid_layout.hpp"

#include <cstdio>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// The per-row split counts inside the two attention kernels (attn_gqa_bf16_d256_pf, qwen4_attn_gqa_i8_d256).
static int kernel_splits(xe2::Q3KvQuant quant, int pos) {
    if (quant == xe2::Q3KvQuant::Int8 && pos < 128) return pos < 16 ? 1 : 4;
    if (pos < 128) return 1;
    if (pos < 2048) return quant == xe2::Q3KvQuant::Int8 ? 16 : 8;
    return pos < 8192 ? 16 : (pos < 32768 ? 32 : (pos < 65536 ? 64 : 128));
}

int main() {
    using namespace xe2;
    // Input widths of the Qwen3.8-27B projections: H, the two output projections, and the half-width MLP of --tp 2.
    const int widths[] = {5120, 6144, 8704, 17408};

    // 1. Every verify batch of 2..16 tokens is one 16-bit-activation XMX launch over the weights.
    for (int bits : {3, 4}) {
        for (int K : widths) {
            for (int M = 2; M <= kQ3MaxVerifyRows; ++M) {
                const Q3LinearPlan p = q3_plan_linear(M, bits, K, kQ3MaxVerifyRows, false, false);
                CHECK(p.kind == Q3Gemm::DpasA16 && p.rows == 2 * M, "M=%d bits=%d K=%d: kind %d rows %d", M, bits, K,
                      (int)p.kind, p.rows);
                CHECK((p.tile_rows == 8 || p.tile_rows == 16 || p.tile_rows == 32) && p.tile_rows >= p.rows,
                      "M=%d: tile %d does not cover %d rows in one pass", M, p.tile_rows, p.rows);
            }
        }
    }

    // 2. One token takes the SIMT kernel unless --dpas-m1 asks for the verify numerics.
    CHECK(q3_plan_linear(1, 4, 5120, 16, false, false).kind == Q3Gemm::SimtPerRow, "M=1 default");
    const Q3LinearPlan one = q3_plan_linear(1, 4, 5120, 16, false, true);
    CHECK(one.kind == Q3Gemm::DpasA16 && one.rows == 2 && one.tile_rows == 8, "M=1 --dpas-m1");

    // 3. --verify-w4a8 keeps 8-bit activations; prefill (beyond the verify width) always does.
    for (int M = 2; M <= 16; ++M) {
        const Q3LinearPlan p = q3_plan_linear(M, 4, 5120, 16, true, false);
        CHECK(p.kind == Q3Gemm::DpasA8 && p.rows == M, "--verify-w4a8 M=%d", M);
    }
    for (int M : {17, 33, 64, 65, 128, 512, 2048, 4096}) {
        const Q3LinearPlan p = q3_plan_linear(M, 4, 5120, 16, false, false);
        CHECK(p.kind == Q3Gemm::DpasA8 && p.rows == M, "prefill M=%d", M);
        CHECK(p.tile_rows == (M <= 32 ? 32 : M <= 64 ? 64 : 128), "prefill tile for M=%d is %d", M, p.tile_rows);
    }

    // 4. A K that could overflow the INT32 accumulator never reaches XMX.
    CHECK(q3_plan_linear(8, 4, 1 << 17, 16, false, false).kind == Q3Gemm::SimtPerRow, "4-bit K=2^17");
    CHECK(q3_plan_linear(8, 3, 1 << 17, 16, false, false).kind == Q3Gemm::DpasA16, "3-bit K=2^17 still fits");

    // 5. The activation scratch (max(chunk, 2 * verify width) rows) holds every batch the engine accepts.
    for (int chunk : {1, 2, 8, 15, 16, 31, 32, 128, 2048, kQ3MaxChunk}) {
        const int verify = std::min(kQ3MaxVerifyRows, chunk);
        const int scratch_rows = std::max(chunk, 2 * verify);
        for (int M = 1; M <= chunk; ++M) {
            const Q3LinearPlan p = q3_plan_linear(M, 4, 5120, verify, false, true);
            CHECK(p.rows <= scratch_rows, "chunk=%d M=%d needs %d of %d rows", chunk, M, p.rows, scratch_rows);
        }
    }

    // 6. KV bytes. Qwen3.8-27B has 4 KV heads of 256; --tp 2 keeps 2 per card.
    const Q3Dims g{5120, 17408, 24, 4, 256, 16, 48};
    const size_t bf16 = q3_kv_layer_bytes(Q3KvQuant::Bf16, g, 262144);
    const size_t int8 = q3_kv_layer_bytes(Q3KvQuant::Int8, g, 262144);
    CHECK(bf16 == 2ULL * 262144 * 4 * 512, "bf16 KV bytes per layer: %zu", bf16);
    CHECK(int8 == 2ULL * 262144 * 4 * (256 + 4), "int8 KV bytes per layer: %zu", int8);
    const Q3Dims half = q3_local_dims(g, {1, 2});
    CHECK(2 * q3_kv_layer_bytes(Q3KvQuant::Int8, half, 262144) == int8, "--tp 2 splits the KV heads");
    CHECK(q3_kv_rows(1) == 64 && q3_kv_rows(64) == 64 && q3_kv_rows(65) == 128, "KV length rounds up to 64");

    // 7. A recorded graph offers at least as many splits as any row in it asks for, so a row's partition of the
    //    history depends on its position alone and a verify row sums exactly like the same token decoded serially.
    for (Q3KvQuant quant : {Q3KvQuant::Bf16, Q3KvQuant::Int8}) {
        int short_at = -1;
        for (int pos = 0; pos < (1 << 20); ++pos) {
            if (kernel_splits(quant, pos) > q3_bucket_splits(quant, q3_split_bucket(pos))) { short_at = pos; break; }
        }
        CHECK(short_at < 0, "quant %d: too few splits at position %d", (int)quant, short_at);
        for (int b = 0; b < kQ3SplitBuckets; ++b) {
            CHECK(q3_bucket_splits(quant, b) <= 128, "bucket %d exceeds the split scratch", b);
            CHECK(b == 0 || q3_bucket_splits(quant, b) >= q3_bucket_splits(quant, b - 1), "bucket %d shrinks", b);
        }
    }

    std::printf("%d/%d checks passed\n", g_checks - g_failed, g_checks);
    return g_failed ? 1 : 0;
}
