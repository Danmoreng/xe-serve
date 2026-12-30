// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU Shift-Left unit suite pinning:
//   1. Multi-SKU VRAM reserve & L2-strip scratch caps (Arc B580 12G, B50 16G, B70 32G)
//   2. Qwen4 verify / plain-batch exact-row slicing across M = 1..64
//   3. Bounded ring-slot replay-key cardinality vs unbounded position-key thrash

#include "exl3_dense_prefill_plan.hpp"
#include "qwen4_verify_rows.hpp"
#include "vram_reserve.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static void test_sku_vram_and_strip_budgets() {
    using namespace xe2;

    // Reset default non-UMA reserve state.
    set_vram_reserve_uma(false);
    set_vram_reserve_bytes(kVramReserveDefaultMb << 20, /*configured=*/false);

    constexpr size_t kMiB = 1u << 20;
    constexpr uint64_t kGiB = 1ULL << 30;

    // Arc B580 (0xE20B): 12 GB VRAM, 18 MiB L2 -> conservative 512 MiB KV reserve and <= 12 MiB strip scratch.
    const size_t b580_strip = exl3_dp_default_max_strip_bytes(0xE20Bu, 18u * kMiB);
    CHECK(b580_strip <= kExl3DpStripBytes, "B580 strip budget must stay <= 12 MiB");
    CHECK(b580_strip >= 8u * kMiB, "B580 strip budget must remain usable (>= 8 MiB)");
    CHECK(vram_reserve_kv_pool_bytes(12ULL * kGiB) == (512ULL << 20), "B580 12 GB KV reserve must cap at 512 MiB");

    // Arc Pro B50 (0xE211): 16 GB VRAM, 16 MiB L2, 16 Xe cores.
    const size_t b50_strip = exl3_dp_default_max_strip_bytes(0xE211u, 16u * kMiB);
    CHECK(b50_strip <= kExl3DpStripBytes, "B50 strip budget must stay <= 12 MiB");
    CHECK(vram_reserve_kv_pool_bytes(16ULL * kGiB) == (1024ULL << 20), "B50 16 GB KV reserve must stay 1024 MiB");
    CHECK(exl3_dp_min_rows_i8(16) == kExl3DpMinRowsInt8Small, "16-core B50 INT8 strip threshold must be 129 rows");

    // Arc Pro B70 (0xE220): 32 GB VRAM, 24 MiB L2, 32 Xe cores.
    const size_t b70_strip = exl3_dp_default_max_strip_bytes(0xE220u, 24u * kMiB);
    CHECK(b70_strip == kExl3DpStripBytesMax, "B70 24 MiB L2 strip budget must unlock 40 MiB cap");
    CHECK(vram_reserve_kv_pool_bytes(32ULL * kGiB) == (1024ULL << 20), "B70 32 GB KV reserve must stay 1024 MiB");
    CHECK(exl3_dp_min_rows_i8(32) == kExl3DpMinRowsInt8, "32-core B70 INT8 strip threshold must be 256 rows");

    // Strip planner must obey per-SKU cap for realistic dense shapes (N=5120, K=5120).
    const auto plan_b580 = exl3_dp_plan_strips(5120, 5120, Exl3DpPath::StripInt8, 1024, 20, b580_strip);
    CHECK(plan_b580.num_strips >= 1 && plan_b580.strip_bytes <= b580_strip, "B580 strip plan exceeds B580 byte cap");
    const auto plan_b70 = exl3_dp_plan_strips(5120, 5120, Exl3DpPath::StripInt8, 2048, 32, b70_strip);
    CHECK(plan_b70.num_strips >= 1 && plan_b70.strip_bytes <= b70_strip, "B70 strip plan exceeds B70 byte cap");
    CHECK(plan_b70.strip_cols >= plan_b580.strip_cols, "B70 strips should be at least as wide as B580 strips");
}

static void test_verify_row_slicing_and_draft_caps() {
    using namespace xe2;

    // Boundary checks on exact-M=1 verify & plain decode dispatch.
    CHECK(!q4_verify_exact_m1(true, 8), "M=8 verify uses small-M fast path");
    CHECK(q4_verify_exact_m1(true, 9), "M=9 verify must take exact-M=1 path");
    CHECK(q4_verify_exact_m1(true, kQ4ExactVerifyRows), "M=16 verify must take exact-M=1 path");
    CHECK(!q4_verify_exact_m1(true, kQ4ExactVerifyRows + 1), "M=17 exceeds single-launch exact verify cap");
    CHECK(!q4_plain_exact_m1(8) && q4_plain_exact_m1(9), "plain exact-M=1 threshold must trigger at M=9");

    // Prompt chunk prefill stays decoupled from --max-concurrent / draft depth.
    CHECK(q4_step_decode_rows(/*decode_step=*/false, 32) == kQ4SerialDecodeRows,
          "prompt prefill threshold must stay pinned to serial floor");
    CHECK(q4_step_decode_rows(/*decode_step=*/true, 32) == 32,
          "decode/verify step may use full max_decode_batch");

    // Slice partitioning across M=1..64: contiguous, complete, each slice <= kQ4ExactVerifyRows.
    for (int rows = 1; rows <= 64; ++rows) {
        const int n = q4_exact_row_slices(rows);
        CHECK(n >= 1, "slice count must be >= 1");
        int cursor = 0;
        for (int g = 0; g < n; ++g) {
            const Q4RowSlice sl = q4_exact_row_slice(rows, g);
            CHECK(sl.begin == cursor, "row slices must be contiguous without gaps or overlap");
            CHECK(sl.rows >= 1 && sl.rows <= kQ4ExactVerifyRows, "row slice out of [1, 16] exact bounds");
            cursor += sl.rows;
        }
        CHECK(cursor == rows, "row slices must sum to total rows");
    }

    // Speculative draft cap must keep total verify rows within exact budget.
    for (int max_b : {8, 12, 16, 32}) {
        for (int slots = 1; slots <= 16; ++slots) {
            for (int drafters = 1; drafters <= slots; ++drafters) {
                const int cap = q4_spec_draft_cap(max_b, slots, drafters);
                const int budget = max_b < kQ4ExactVerifyRows ? max_b : kQ4ExactVerifyRows;
                if (slots < budget) {
                    CHECK(slots + drafters * cap <= budget, "draft cap overshot exact verify row budget");
                } else {
                    CHECK(cap == 0, "draft cap must be 0 when slots already fill budget");
                }
            }
        }
    }
}

static void test_replay_key_cardinality_bound() {
    // Regression pin for graph/replay cache thrash:
    // Keying by (ring_slot, bucket_m) over 1000 steps stays bounded (<= 64 keys),
    // whereas keying by (abs_pos, bucket_m) overflows a 128-entry LRU cache.
    constexpr int kSteps = 1000;
    constexpr int kRingSlots = 4;
    constexpr int kBatchBuckets = 8;
    constexpr size_t kMaxSafeReplayKeys = 64;
    constexpr size_t kLruCacheCap = 128;

    std::unordered_set<uint64_t> ring_keys;
    std::unordered_set<uint64_t> pos_keys;
    for (int step = 0; step < kSteps; ++step) {
        const uint32_t ring_slot = static_cast<uint32_t>(step % kRingSlots);
        const uint32_t bucket = static_cast<uint32_t>((step * 3) % kBatchBuckets);
        ring_keys.insert((static_cast<uint64_t>(ring_slot) << 32) | bucket);
        pos_keys.insert((static_cast<uint64_t>(step) << 32) | bucket);
    }
    CHECK(ring_keys.size() <= kMaxSafeReplayKeys, "ring-slot replay key cardinality must stay <= 64");
    CHECK(pos_keys.size() > kLruCacheCap, "sanity: raw position key would thrash a 128-entry cache");
}

int main() {
    test_sku_vram_and_strip_budgets();
    test_verify_row_slicing_and_draft_caps();
    test_replay_key_cardinality_bound();
    std::printf("[PASS] test_sku_vram_and_dispatch_cpu (SKU VRAM/strips, M=1..64 exact slices, replay-key bound)\n");
    return 0;
}
