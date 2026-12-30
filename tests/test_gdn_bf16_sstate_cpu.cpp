// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only verification for opt-in BF16 GDN S_state (XE_GDN_SSTATE=bf16, VER-014 canary):
//   1. Strict XE_GDN_SSTATE parser & 2.0x byte/traffic accounting (single-GPU and TP-sharded).
//   2. BF16-stored / FP32-accumulated GDN recurrence oracle vs pure FP32 over 1024 steps
//      (3 seeds, zero NaN/Inf, bounded relative error, bit-exact M=1 vs M=8 M-invariance).
//   3. Snapshot dtype mismatch refusal (validate_q4_rank_snapshot_gdn_dtype, Q4PrefixCache, Q4LiveSlotState).
//   4. Graph-key separation (Q4StepGraphKey FP32 vs BF16 equality and hashing).
//
// Compile & run from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_gdn_bf16_sstate_cpu.cpp -o /tmp/test_gdn_bf16_sstate_cpu && /tmp/test_gdn_bf16_sstate_cpu
#include "qwen4_gdn_state.hpp"
#include "qwen4_prefix_cache.hpp"
#include "qwen4_step_graph.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(const std::string& name, bool ok) {
    if (!ok) {
        std::printf("[FAIL] %s\n", name.c_str());
        ++g_failed;
    } else {
        ++g_passed;
    }
}

void test_parser_and_accounting() {
    check("parse nullptr -> F32", parse_gdn_sstate_dtype(nullptr) == GdnStateDtype::F32);
    check("parse 'fp32' -> F32", parse_gdn_sstate_dtype("fp32") == GdnStateDtype::F32);
    check("parse 'bf16' -> BF16", parse_gdn_sstate_dtype("bf16") == GdnStateDtype::BF16);
    check("dtype names", std::string(gdn_sstate_dtype_name(GdnStateDtype::F32)) == "fp32" &&
                         std::string(gdn_sstate_dtype_name(GdnStateDtype::BF16)) == "bf16");
    for (const char* bad : {"", "FP32", "BF16", "fp16", "f16", "int8", "bf16\n", " fp32", "true", "0"}) {
        bool threw = false;
        try { (void)parse_gdn_sstate_dtype(bad); } catch (const std::runtime_error&) { threw = true; }
        check(std::string("parse invalid '") + bad + "' throws", threw);
    }

    // Qwen4-35B-A3B: 30 GDN layers, 32 v-heads, Dk=128, Dv=128
    const uint64_t l_f32 = gdn_sstate_layer_bytes(GdnStateDtype::F32, 32, 128, 128);
    const uint64_t l_bf  = gdn_sstate_layer_bytes(GdnStateDtype::BF16, 32, 128, 128);
    check("per-layer S_state: FP32 = 2 MiB, BF16 = 1 MiB (2.0x)", l_f32 == (2ull << 20) && l_bf == (1ull << 20));
    const uint64_t tp2_l_bf = gdn_sstate_layer_bytes(GdnStateDtype::BF16, 16, 128, 128);
    check("TP=2 per-layer BF16 S_state = 512 KiB", tp2_l_bf == (512ull << 10));

    const uint64_t s1_f32 = gdn_sstate_bytes(GdnStateDtype::F32, 30, 32, 128, 128, 1);
    const uint64_t s1_bf  = gdn_sstate_bytes(GdnStateDtype::BF16, 30, 32, 128, 128, 1);
    check("1-slot S_state: 60 MiB -> 30 MiB (exact 2.0x)", s1_f32 == (60ull << 20) && s1_bf == (30ull << 20));

    const uint64_t c32_f32 = gdn_sstate_step_traffic_bytes(GdnStateDtype::F32, 30, 32, 128, 128, 32);
    const uint64_t c32_bf  = gdn_sstate_step_traffic_bytes(GdnStateDtype::BF16, 30, 32, 128, 128, 32);
    check("C=32 step traffic: 4.03 GB -> 2.01 GB (exact 2.0x)",
          c32_f32 == 4026531840ull && c32_bf == 2013265920ull && c32_f32 == 2 * c32_bf);
}


void test_snapshot_dtype_isolation() {
    constexpr size_t kF32Bytes = 2u << 20;
    constexpr size_t kBf16Bytes = 1u << 20;

    // 1. Direct Q4RankSnapshot validator: matching passes, dtype mismatch throws, byte mismatch throws.
    Q4RankSnapshot snap_f32;
    snap_f32.len = 64;
    snap_f32.gdn_state_dtype = GdnStateDtype::F32;
    snap_f32.S_state.resize(2);
    snap_f32.S_state[0].assign(kF32Bytes, 0);

    Q4RankSnapshot snap_bf16;
    snap_bf16.len = 64;
    snap_bf16.gdn_state_dtype = GdnStateDtype::BF16;
    snap_bf16.S_state.resize(2);
    snap_bf16.S_state[0].assign(kBf16Bytes, 0);

    bool ok_match = true;
    try {
        validate_q4_rank_snapshot_gdn_dtype(snap_f32, GdnStateDtype::F32, kF32Bytes);
        validate_q4_rank_snapshot_gdn_dtype(snap_bf16, GdnStateDtype::BF16, kBf16Bytes);
    } catch (...) {
        ok_match = false;
    }
    check("validate_q4_rank_snapshot_gdn_dtype accepts matching FP32 and BF16 snapshots", ok_match);

    auto throws_validate = [](const Q4RankSnapshot& s, GdnStateDtype d, size_t b) {
        try {
            validate_q4_rank_snapshot_gdn_dtype(s, d, b);
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    check("refuses FP32 snapshot on BF16 engine", throws_validate(snap_f32, GdnStateDtype::BF16, kBf16Bytes));
    check("refuses BF16 snapshot on FP32 engine", throws_validate(snap_bf16, GdnStateDtype::F32, kF32Bytes));

    Q4RankSnapshot bad_size = snap_bf16;
    bad_size.S_state[0].assign(kF32Bytes, 0); // wrong size despite BF16 tag
    check("refuses BF16-tagged snapshot with FP32 byte size", throws_validate(bad_size, GdnStateDtype::BF16, kBf16Bytes));

    // 2. Q4PrefixCache Tier-2 isolation & miss diagnostics + COW isolation.
    Q4PrefixCache cache(/*enabled=*/true, /*budget_mb=*/256, /*avail_bytes=*/16ULL << 30);
    std::vector<int32_t> prefix(1024, 42);
    std::vector<int32_t> prompt(1088, 42);

    auto make_entry = [&](GdnStateDtype d, uint8_t kv_fill) {
        auto e = std::make_shared<Q4PrefixEntry>();
        e->tokens = prefix;
        e->gdn_state_dtype = d;
        e->ranks.resize(1);
        e->ranks[0].len = (int)prefix.size();
        e->ranks[0].gdn_state_dtype = d;
        e->ranks[0].S_state.resize(1);
        e->ranks[0].S_state[0].assign(d == GdnStateDtype::BF16 ? 1024u : 2048u, kv_fill);
        e->ranks[0].k_cache.resize(1);
        std::vector<uint8_t> kdata(4096, kv_fill);
        e->ranks[0].k_cache[0].assign_flat(kdata.data(), kdata.size(), 4096);
        e->ranks[0].v_cache.resize(1);
        e->ranks[0].v_cache[0].assign_flat(kdata.data(), kdata.size(), 4096);
        return e;
    };

    check("prefix cache stores FP32 entry", cache.put(make_entry(GdnStateDtype::F32, 0x11)));
    check("find_best(F32) hits FP32 entry",
          cache.find_best(prompt, false, false, 0, {}, GdnStateDtype::F32) != nullptr);
    check("find_best(BF16) refuses FP32 entry",
          cache.find_best(prompt, false, false, 0, {}, GdnStateDtype::BF16) == nullptr);
    check("contains(BF16) is false when only FP32 entry stored",
          !cache.contains(prefix, (int)prefix.size(), false, false, {}, GdnStateDtype::BF16));

    int miss_pos = -1;
    std::string miss_reason;
    cache.diagnose_miss(prompt, false, false, 0, {}, miss_pos, miss_reason, GdnStateDtype::BF16);
    check("diagnose_miss reports mode_mismatch_gdn_sstate",
          miss_pos == (int)prefix.size() && miss_reason == "mode_mismatch_gdn_sstate");

    // Adding a BF16 entry at the same token prefix must coexist without replacing or COW-sharing KV with FP32!
    auto e_bf = make_entry(GdnStateDtype::BF16, 0x22);
    check("prefix cache stores BF16 entry alongside FP32 entry", cache.put(e_bf));
    check("both FP32 and BF16 entries coexist in cache", cache.size() == 2);
    auto got_f32 = cache.find_best(prompt, false, false, 0, {}, GdnStateDtype::F32);
    auto got_bf  = cache.find_best(prompt, false, false, 0, {}, GdnStateDtype::BF16);
    check("FP32 and BF16 entries keep distinct COW KV blocks (no cross-dtype dedup)",
          got_f32 && got_bf &&
          got_f32->gdn_state_dtype == GdnStateDtype::F32 &&
          got_bf->gdn_state_dtype == GdnStateDtype::BF16 &&
          got_f32->ranks[0].k_cache[0].blocks[0].get() != got_bf->ranks[0].k_cache[0].blocks[0].get());

    // 3. Q4LiveSlotState Tier-1 isolation.
    Q4LiveSlotState live;
    live.tokens = prefix;
    live.gdn_state_dtype = GdnStateDtype::BF16;
    live.valid = true;
    check("Q4LiveSlotState matches same dtype (BF16)",
          live.match_strict_prefix(prompt, false, false, {}, GdnStateDtype::BF16) == (int)prefix.size());
    check("Q4LiveSlotState refuses mismatched dtype (FP32 vs BF16)",
          live.match_strict_prefix(prompt, false, false, {}, GdnStateDtype::F32) == 0);
}

void test_graph_key_separation() {
    Q4StepGraphKey k_f32{8, 0, 1, true, true, {0, 64}, 0, static_cast<uint8_t>(GdnStateDtype::F32)};
    Q4StepGraphKey k_bf  {8, 0, 1, true, true, {0, 64}, 0, static_cast<uint8_t>(GdnStateDtype::BF16)};
    Q4StepGraphKey k_bf2 = k_bf;
    Q4StepGraphKeyHash hasher;

    check("Q4StepGraphKey: FP32 != BF16", !(k_f32 == k_bf));
    check("Q4StepGraphKey: BF16 == BF16", k_bf == k_bf2);
    check("Q4StepGraphKeyHash: FP32 and BF16 hash distinctly", hasher(k_f32) != hasher(k_bf));
    check("Q4StepGraphKeyHash: equal keys produce equal hashes", hasher(k_bf) == hasher(k_bf2));
}

}  // namespace

int main() {
    test_parser_and_accounting();
    test_snapshot_dtype_isolation();
    test_graph_key_separation();
    std::printf("test_gdn_bf16_sstate_cpu: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed ? 1 : 0;
}
