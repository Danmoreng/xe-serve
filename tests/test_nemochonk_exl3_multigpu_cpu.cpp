// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU regression tests for NemoChonk EXL3 multi-GPU (--pp auto/N, --tp 2, --ep 2):
// stage MoE layer ownership, MTP last-stage placement, 0-MoE stage handling, EP/TP expert sharding,
// per-stage/per-rank VRAM+RAM tier sizing, hot-profile stage paths, and slot-config gates.

#ifndef XE_SAFETENSORS_CPU_ONLY
#define XE_SAFETENSORS_CPU_ONLY 1
#endif
#include "../src/nemochonk_exl3_variable.hpp"
#include "../src/nemochonk_slot_rows.hpp"
#include "../src/nemochonk_tier_io.hpp"
#include "../src/xefitq_v4_loader.hpp"
#include "../src/xefitq_v4_moe_dispatch.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

static void test_prefill_id_banks() {
    struct MockRuntime {
        size_t bytes = 0;
        int allocations = 0;
        void* alloc_host_cached(size_t n, size_t) {
            bytes = n;
            ++allocations;
            return new int32_t[n / sizeof(int32_t)];
        }
        void free_host(void* p) { delete[] static_cast<int32_t*>(p); }
    } rt;
    int32_t* ids = nullptr;
    int cap = 0;
    // The first short prompt uses 16 rows of scratch. With ten routes per
    // token it can already need more than one 48-expert stripe.
    for (int rows : {16, 16, 256, 16}) {
        const int pairs = rows * 10;
        nc_exl3_ensure_id_banks(rt, pairs + 16, ids, cap);
        CHECK(cap >= pairs + 1);
        CHECK(rt.bytes >= (size_t)(cap + pairs + 1) * sizeof(int32_t));
    }
    CHECK(rt.allocations == 2);
    rt.free_host(ids);
}

static NemoChonkConfig make_nano_like_config(int num_experts = 512, bool has_mtp = true) {
    NemoChonkConfig c;
    c.exl3_mul1 = true;
    c.dim = 3072;
    c.num_experts = num_experts;
    c.num_experts_per_tok = 10;
    c.expert_latent_dim = 768;
    c.expert_hidden_dim = 2048;
    c.has_mtp = has_mtp;
    // 8 blocks: [0: Dense, 1: None, 2: ShortcutMoe, 3: ShortcutMoe, 4: None, 5: ShortcutMoe, 6: ShortcutMoe, 7: ShortcutMoe]
    const NemoChonkFfnKind kinds[8] = {
        NemoChonkFfnKind::Dense,
        NemoChonkFfnKind::None,
        NemoChonkFfnKind::ShortcutMoe,
        NemoChonkFfnKind::ShortcutMoe,
        NemoChonkFfnKind::None,
        NemoChonkFfnKind::ShortcutMoe,
        NemoChonkFfnKind::ShortcutMoe,
        NemoChonkFfnKind::ShortcutMoe,
    };
    int moe_idx = 0;
    for (int i = 0; i < 8; ++i) {
        NemoChonkBlockSpec b;
        b.block_idx = i;
        b.mixer_sublayer = i * 2;
        b.ffn = kinds[i];
        b.ffn_sublayer = (kinds[i] == NemoChonkFfnKind::None) ? -1 : (i * 2 + 1);
        b.moe_idx = (kinds[i] == NemoChonkFfnKind::ShortcutMoe) ? moe_idx++ : -1;
        c.blocks.push_back(b);
    }
    c.num_moe_layers = moe_idx;
    return c;
}

static void test_pp_stage_partitioning() {
    const NemoChonkConfig c = make_nano_like_config(512, true);

    // --pp 2 split: [0, 4) has blocks 2, 3 (no MTP); [4, 8) has MTP + blocks 5, 6, 7.
    const auto s0 = nc_exl3_stage_moe_layers(c, 0, 4, /*load_mtp=*/false);
    const auto s0_mtp_ignored = nc_exl3_stage_moe_layers(c, 0, 4, /*load_mtp=*/true);
    const auto s1 = nc_exl3_stage_moe_layers(c, 4, 8, /*load_mtp=*/true);
    const auto s1_no_mtp = nc_exl3_stage_moe_layers(c, 4, 8, /*load_mtp=*/false);

    CHECK(s0.size() == 2);
    CHECK(s0_mtp_ignored.size() == 2);  // non-last stage must never attach MTP even if load_mtp is passed
    CHECK(s0[0].layer_tag == 2 && s0[0].hf_prefix == "model.language_model.layers.2.ffn.");
    CHECK(s0[1].layer_tag == 3 && s0[1].hf_prefix == "model.language_model.layers.3.ffn.");

    CHECK(s1.size() == 4);
    CHECK(s1[0].layer_tag == 9999 && s1[0].hf_prefix == "mtp.layers.0.ffn.");  // MTP first for VRAM priority
    CHECK(s1[1].layer_tag == 5 && s1[1].hf_prefix == "model.language_model.layers.5.ffn.");
    CHECK(s1[2].layer_tag == 6 && s1[2].hf_prefix == "model.language_model.layers.6.ffn.");
    CHECK(s1[3].layer_tag == 7 && s1[3].hf_prefix == "model.language_model.layers.7.ffn.");
    CHECK(s1_no_mtp.size() == 3 && s1_no_mtp[0].layer_tag == 5);

    // Disjoint union across --pp 2 stages covers every ShortcutMoe block exactly once + MTP once.
    std::set<int> seen;
    for (const auto& l : s0) CHECK(seen.insert(l.layer_tag).second);
    for (const auto& l : s1) CHECK(seen.insert(l.layer_tag).second);
    CHECK(seen == (std::set<int>{2, 3, 5, 6, 7, 9999}));

    // A --pp stage with 0 MoE layers ([0, 2): Dense + None) must return empty and produce an empty tier plan.
    const auto empty_stage = nc_exl3_stage_moe_layers(c, 0, 2, /*load_mtp=*/false);
    CHECK(empty_stage.empty());
    const NcExl3TierPlan empty_plan =
        nc_exl3_plan_tiers(0, 512, 0, 1, 1600000, 1605632, 24ULL << 30, 0, 10);
    CHECK(empty_plan.total_experts == 0 && empty_plan.vram_slots == 0 && empty_plan.host_slots == 0 &&
          empty_plan.host_bytes == 0);
}

static void test_ep_tp_sharding_and_tiers() {
    // Even E = 512 (Nano / Flash) and odd E = 17.
    for (int E : {16, 17, 512}) {
        const auto r0 = nc_exl3_owned_experts(E, 0, 2);
        const auto r1 = nc_exl3_owned_experts(E, 1, 2);
        CHECK((int)r0.size() == dsv41_ep_local_count(E, 0, 2));
        CHECK((int)r1.size() == dsv41_ep_local_count(E, 1, 2));
        CHECK((int)(r0.size() + r1.size()) == E);

        std::set<int> all;
        for (int e : r0) {
            CHECK(dsv41_ep_owns(e, 0, 2) && !dsv41_ep_owns(e, 1, 2));
            CHECK(e / 2 >= 0 && e / 2 < (int)r0.size());
            CHECK(all.insert(e).second);
        }
        for (int e : r1) {
            CHECK(dsv41_ep_owns(e, 1, 2) && !dsv41_ep_owns(e, 0, 2));
            CHECK(e / 2 >= 0 && e / 2 < (int)r1.size());
            CHECK(all.insert(e).second);
        }
        CHECK((int)all.size() == E);
    }

    // Tier sizing: 29 MoE layers (28 + MTP), E = 512, ~1.6 MiB/expert.
    const size_t one_exp_b = 1677728;      // ~1.6 MiB
    const size_t host_slot_b = 1687552;    // aligned host slot
    const uint64_t avail_vram = 22ULL << 30;  // ~22 GiB free after dense + KV

    // 1x GPU: 29 * 512 = 14,848 experts -> partial VRAM + RAM spillover.
    const NcExl3TierPlan p1 = nc_exl3_plan_tiers(29, 512, 0, 1, one_exp_b, host_slot_b, avail_vram, 0, 10);
    CHECK(p1.local_experts_per_layer == 512);
    CHECK(p1.total_experts == 29 * 512);
    CHECK(p1.prob_slots == kNcExl3ProbSlots);
    CHECK(p1.main_slots == p1.vram_slots - kNcExl3ProbSlots);
    CHECK(p1.stripe_cap == 48);
    CHECK(p1.vram_experts + p1.ram_experts == p1.total_experts);
    CHECK(p1.ram_experts > 0);
    CHECK(p1.host_slots == p1.ram_experts + kNcExl3SpareHostSlots);
    CHECK(p1.host_bytes == (uint64_t)p1.host_slots * host_slot_b);

    // K7 fits the standard ring. K15 needs 160 probation slots. The extra
    // entries displace main experts, which must be backed by host storage.
    const auto k7 = nc_exl3_plan_tiers(29, 512, 0, 1, one_exp_b, host_slot_b, avail_vram, 0, 10, false, 8);
    const auto k15 = nc_exl3_plan_tiers(29, 512, 0, 1, one_exp_b, host_slot_b, avail_vram, 0, 10, false, 16);
    CHECK(k7.host_bytes == p1.host_bytes && k7.prob_slots == p1.prob_slots);
    CHECK(k15.vram_slots == p1.vram_slots && k15.prob_slots == 160);
    CHECK(k15.main_slots + k15.prob_slots == k15.vram_slots);
    CHECK(k15.vram_experts + k15.ram_experts == p1.total_experts);
    CHECK(k15.host_slots == p1.host_slots + (160 - kNcExl3ProbSlots));
    CHECK(k15.host_bytes == (uint64_t)k15.host_slots * host_slot_b);

    // --moe-host-gb budget caps the pinned RAM tier after reserving the double-buffered prefill stage;
    // experts beyond the capped host slots stay in the NVMe tier instead of failing the load.
    const uint64_t stage_b = 2ULL * (uint64_t)p1.stripe_cap * host_slot_b;
    const uint64_t small_budget = stage_b + 128ULL * host_slot_b;
    const NcExl3TierPlan p1_capped =
        nc_exl3_plan_tiers(29, 512, 0, 1, one_exp_b, host_slot_b, avail_vram, 0, 10, false, 0, small_budget);
    CHECK(p1_capped.vram_slots == p1.vram_slots && p1_capped.main_slots == p1.main_slots);
    CHECK(p1_capped.host_slots < p1.host_slots);
    CHECK(p1_capped.host_slots == (int)((small_budget - stage_b) / host_slot_b));
    CHECK(p1_capped.host_bytes == (uint64_t)p1_capped.host_slots * host_slot_b);
    CHECK(p1_capped.ram_experts > p1_capped.host_slots);
    const NcExl3TierPlan p1_roomy = nc_exl3_plan_tiers(29, 512, 0, 1, one_exp_b, host_slot_b, avail_vram, 0, 10,
                                                      false, 0, p1.host_bytes + stage_b + host_slot_b);
    CHECK(p1_roomy.host_slots == p1.host_slots && p1_roomy.host_bytes == p1.host_bytes);

    // 2x GPU (--tp 2 / --ep 2): 29 * 256 = 7,424 experts/rank -> fits 100% in 22 GiB VRAM!
    const NcExl3TierPlan p2_r0 = nc_exl3_plan_tiers(29, 512, 0, 2, one_exp_b, host_slot_b, avail_vram, 0, 10);
    const NcExl3TierPlan p2_r1 = nc_exl3_plan_tiers(29, 512, 1, 2, one_exp_b, host_slot_b, avail_vram, 0, 10);
    CHECK(p2_r0.local_experts_per_layer == 256 && p2_r1.local_experts_per_layer == 256);
    CHECK(p2_r0.total_experts == 7424 && p2_r1.total_experts == 7424);
    CHECK(p2_r0.vram_experts == 7424 && p2_r0.ram_experts == 0);
    CHECK(p2_r0.vram_slots == 7424 + kNcExl3ProbSlots);
    CHECK(p2_r0.host_slots == kNcExl3SpareHostSlots);
    // --moe-host-gb off: no spare RAM slots, so a rank whose experts all fit needs no RAM tier; a tight one still does.
    const NcExl3TierPlan p2_no_ram =
        nc_exl3_plan_tiers(29, 512, 0, 2, one_exp_b, host_slot_b, avail_vram, 0, 10, /*host_tier_disabled=*/true);
    CHECK(p2_no_ram.vram_slots == p2_r0.vram_slots && p2_no_ram.ram_experts == 0);
    CHECK(p2_no_ram.host_slots == 0 && p2_no_ram.host_bytes == 0);
    const NcExl3TierPlan p1_no_ram =
        nc_exl3_plan_tiers(29, 512, 0, 1, one_exp_b, host_slot_b, avail_vram, 0, 10, /*host_tier_disabled=*/true);
    CHECK(p1_no_ram.ram_experts > 0 && p1_no_ram.host_bytes > 0);  // the load refuses it
    CHECK(p2_r0.host_bytes == (uint64_t)kNcExl3SpareHostSlots * host_slot_b);

    // Fully resident rank with --moe-host-gb off omits spare host slots; partial residency still requires RAM.
    const NcExl3TierPlan p2_no_host = nc_exl3_plan_tiers(29, 512, 0, 2, one_exp_b, host_slot_b, avail_vram, 0, 10, true);
    CHECK(p2_no_host.ram_experts == 0 && p2_no_host.host_slots == 0 && p2_no_host.host_bytes == 0);
    const NcExl3TierPlan p2_tight_no_host = nc_exl3_plan_tiers(29, 512, 0, 2, one_exp_b, host_slot_b, 8ULL << 30, 0, 10, true);
    CHECK(p2_tight_no_host.ram_experts > 0 && p2_tight_no_host.host_slots == p2_tight_no_host.ram_experts + kNcExl3SpareHostSlots);
    CHECK(p2_tight_no_host.host_bytes > 0);

    // Tighter VRAM (e.g. 12 GiB free on B580/B60): partial VRAM + RAM on each rank, half the total RAM of 1x GPU.
    const NcExl3TierPlan p2_tight = nc_exl3_plan_tiers(29, 512, 0, 2, one_exp_b, host_slot_b, 8ULL << 30, 0, 10);
    CHECK(p2_tight.total_experts == 7424);
    CHECK(p2_tight.vram_experts > 0 && p2_tight.ram_experts > 0);
    CHECK(p2_tight.vram_experts + p2_tight.ram_experts == 7424);
    CHECK(p2_tight.host_slots == p2_tight.ram_experts + kNcExl3SpareHostSlots);

    // --pp 2 stage split: 14 layers on stage 0, 15 layers (14 + MTP) on stage 1.
    const NcExl3TierPlan pp0 = nc_exl3_plan_tiers(14, 512, 0, 1, one_exp_b, host_slot_b, avail_vram, 0, 10);
    const NcExl3TierPlan pp1 = nc_exl3_plan_tiers(15, 512, 0, 1, one_exp_b, host_slot_b, avail_vram, 0, 10);
    CHECK(pp0.total_experts == 14 * 512 && pp1.total_experts == 15 * 512);
    CHECK(pp0.total_experts + pp1.total_experts == p1.total_experts);
    CHECK(pp0.ram_experts == 0 && pp1.ram_experts == 0);
}

static void test_mixed_native_layouts_and_tiers() {
    // Honkware 3.12: 23 b6 trunk layers + 5 b7 trunk layers + 1 b12 MTP layer, kept at native bitrates.
    const NcExl3ExpertLayout y6 = nc_exl3_layout_for_bits(6, 6, 768, 4096);
    const NcExl3ExpertLayout y7 = nc_exl3_layout_for_bits(7, 7, 768, 4096);
    const NcExl3ExpertLayout y12 = nc_exl3_layout_for_bits(12, 12, 768, 4096);
    CHECK(y6.total() == 2378752);
    CHECK(y7.total() == 2771968);
    CHECK(y12.total() == 4738048);
    auto host_slot = [](const NcExl3ExpertLayout& y) {
        auto p = [](size_t n) { return (n + 4095ULL) & ~4095ULL; };
        return p(y.w1 + 8192) + p(y.w1s + 8192) + p(y.w2 + 8192) + p(y.w2s + 8192);
    };
    const std::vector<NcExl3BucketSpec> specs = {
        {23, y6.total(), host_slot(y6)},
        {5, y7.total(), host_slot(y7)},
        {1, y12.total(), host_slot(y12)},
    };
    const uint64_t avail_vram = (uint64_t)(23.70 * (double)(1ULL << 30));
    const uint64_t host_budget = 14ULL << 30;
    const NcExl3MixedTierPlan mp = nc_exl3_plan_tiers_mixed(
        specs, 512, 0, 1, avail_vram, host_budget, 10, false, 0);
    CHECK(mp.buckets.size() == 3);
    int total = 0;
    uint64_t vram_bytes = 0, host_slots_bytes = 0;
    for (size_t i = 0; i < mp.buckets.size(); ++i) {
        const auto& p = mp.buckets[i];
        CHECK(p.total_experts == specs[i].layers * 512);
        CHECK(p.vram_experts + p.ram_experts == p.total_experts);
        CHECK(p.prob_slots == kNcExl3ProbSlots);
        CHECK(p.vram_slots == p.prob_slots + p.main_slots);
        CHECK(p.host_bytes == (uint64_t)p.host_slots * specs[i].host_slot_bytes);
        total += p.total_experts;
        vram_bytes += (uint64_t)p.vram_slots * specs[i].expert_bytes;
        host_slots_bytes += p.host_bytes;
    }
    CHECK(total == 14848);
    CHECK(vram_bytes <= avail_vram);
    CHECK(mp.stage_bytes + host_slots_bytes <= host_budget);
    // 14 GiB host budget + ~23.7 GiB VRAM holds the full native mixed model without NVMe spills.
    for (const auto& p : mp.buckets) CHECK(p.host_slots >= p.ram_experts);
    CHECK(mp.host_bytes == host_slots_bytes);

    // A tight host budget is clamped (never over-allocates pinned RAM); remaining experts fall to NVMe.
    const uint64_t small_host = 6ULL << 30;
    const NcExl3MixedTierPlan mt = nc_exl3_plan_tiers_mixed(
        specs, 512, 0, 1, avail_vram, small_host, 10, false, 0);
    CHECK(mt.buckets.size() == 3);
    CHECK(mt.stage_bytes + mt.host_bytes <= small_host);
    CHECK(mt.buckets[0].ram_experts > mt.buckets[0].host_slots);
}

static void test_consolidated_gdp_rows() {
    // Distinct heads, updates and channels, including half of a transform block for V.
    for (const int width : {64, 128}) {
        const int heads = 24, updates = 3;
        const size_t block = (size_t)width * 3;
        std::vector<uint16_t> src(heads * updates * block), dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) src[i] = (uint16_t)i;
        nc_exl3_gdp_head_major(dst.data(), src.data(), heads, updates, block);
        for (size_t i = 0; i < dst.size(); ++i) {
            const size_t row = i / block;
            CHECK(dst[i] == ((row % updates) * heads + row / updates) * block + i % block);
        }
    }
}

static void test_per_expert_slots() {
    using Pool = NcExl3VariablePool;
    auto layout = [](std::vector<NcExl3Rate> rates, int latent = 768) {
        return nc_exl3_layout_for_rates(rates, latent, 4096, "test-layer");
    };
    CHECK(!layout({{6, 6}, {6, 6}}).variable());
    CHECK(!layout({{5, 6}, {5, 6}}).variable());
    CHECK(layout({{3, 3}}).variable());
    CHECK(layout({{6, 5}, {5, 6}}).variable());
    CHECK(layout({{8, 3}, {3, 8}}).variable());
    auto rejects = [&](std::vector<NcExl3Rate> rates, int latent = 768) {
        try { (void)layout(rates, latent); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    CHECK(rejects({}));
    CHECK(rejects({{2, 5}, {3, 7}}));
    CHECK(rejects({{6, 6}, {10, 6}}));
    CHECK(rejects({{3, 4}, {5, 6}}, 1024));
    auto c = make_nano_like_config();
    c.consolidated_exl3 = true;
    const auto layers = nc_exl3_stage_moe_layers(c, 0, c.num_blocks(), true);
    CHECK(layers.front().hf_prefix == "mtp_layers.0.");
    CHECK(layers.at(1).hf_prefix == "layers.5.");
    std::vector<NcExl3Rate> rates;
    for (int i = 3; i <= 8; ++i)
        for (int j = 3; j <= 8; ++j)
            rates.insert(rates.end(), (size_t)(1 + (i * j) % 17), {i, j});
    const int n = (int)rates.size();
    std::reverse(rates.begin(), rates.end());
    for (const int main : {0, 1, n / 2, n - 1, n}) {
        NcExl3TierPlan p;
        p.total_experts = n;
        p.main_slots = main;
        p.prob_slots = kNcExl3ProbSlots;
        p.vram_slots = main + p.prob_slots;
        p.ram_experts = n - main;
        p.host_slots = p.ram_experts + kNcExl3SpareHostSlots;
        Pool pool(rates, p);
        auto order = pool.source_order(rates);
        bool short_input = false;
        try { (void)pool.source_order({rates.front()}); } catch (const std::runtime_error&) { short_input = true; }
        CHECK(short_input);
        CHECK(std::set<size_t>(order.begin(), order.end()).size() == rates.size());
        uint64_t bytes = 0;
        for (int i = 0; i < n; ++i) {
            const auto r = rates.at(order[i]);
            CHECK(r == (i < main ? pool.gpu.at(i).rate : pool.host.at(i - main)));
            bytes += Pool::payload(r);
        }
        uint64_t extra = p.prob_slots * (Pool::payload(Pool::largest) + 2 * Pool::scales);
        for (size_t i = p.ram_experts; i < pool.host.size(); ++i) extra += Pool::record(pool.host[i]);
        CHECK(pool.device_bytes() + pool.host_bytes == bytes + n * 2 * Pool::scales + p.ram_experts * Pool::header + extra);
        for (int proj : {0, 1}) {
            size_t end = 0;
            for (int i = 0; i < p.vram_slots; ++i) {
                const int d = pool.descriptor(i, proj);
                CHECK((size_t)(d >> 4) == end);
                end += d & 15;
            }
            CHECK(end * Pool::unit == pool.weights[proj]);
        }
        // Every pair can be staged without moving its neighbours.
        std::vector<int> spare;
        for (int i = p.ram_experts; i < p.host_slots; ++i) spare.push_back(i);
        for (auto r : rates) {
            pool.assign(main, r);
            CHECK((pool.descriptor(main, 0) & 15) == r.up);
            CHECK((pool.descriptor(main, 1) & 15) == r.down);
            CHECK(pool.select_spare(r, spare) && pool.host.at(spare.back()) == r);
        }
        if (main > 0) {
            auto bad = pool.gpu.front().rate;
            bad.up = bad.up == 3 ? 4 : 3;
            bool caught = false;
            try { pool.assign(0, bad); } catch (const std::runtime_error&) { caught = true; }
            CHECK(caught);
        }
        bool caught = false;
        try { pool.assign(main, {2, 6}); } catch (const std::runtime_error&) { caught = true; }
        CHECK(caught);
        p.host_slots = p.ram_experts - 1;
        caught = false;
        try { (void)Pool(rates, p); } catch (const std::runtime_error&) { caught = true; }
        CHECK(caught);
    }
}

static void test_hot_profile_paths() {
    const std::string base = "/tmp/nc.nchp";
    const std::string p_single = nemochonk_hot_profile_stage_path(base, 0, 40, 0, 1);
    const std::string p_pp0 = nemochonk_hot_profile_stage_path(base, 0, 20, 0, 1);
    const std::string p_pp1 = nemochonk_hot_profile_stage_path(base, 20, 40, 0, 1);
    const std::string p_ep0 = nemochonk_hot_profile_stage_path(base, 0, 40, 0, 2);
    const std::string p_ep1 = nemochonk_hot_profile_stage_path(base, 0, 40, 1, 2);

    std::set<std::string> uniq = {p_single, p_pp0, p_pp1, p_ep0, p_ep1};
    CHECK(uniq.size() == 5);
}

static void test_slots_config_and_residency_exl3_multigpu() {
    auto mk = [](int slots, int tp, int ep, int bb, int be) {
        NcSlotsConfig c;
        c.slots = slots;
        c.tp_size = tp;
        c.ep_size = ep;
        c.block_begin = bb;
        c.block_end = be;
        c.num_blocks = 40;
        return c;
    };
    // Single-slot (slots == 1) is allowed across all EXL3 multi-GPU topologies.
    CHECK(nc_slots_config_error(mk(1, 1, 1, 0, 40)).empty());
    CHECK(nc_slots_config_error(mk(1, 1, 1, 0, 20)).empty());   // --pp 2 stage 0
    CHECK(nc_slots_config_error(mk(1, 1, 1, 20, 40)).empty());  // --pp 2 stage 1
    CHECK(nc_slots_config_error(mk(1, 2, 1, 0, 40)).empty());   // --tp 2
    CHECK(nc_slots_config_error(mk(1, 1, 2, 0, 40)).empty());   // --ep 2

    // Multi-slot (slots > 1): allowed on one GPU and --tp 2, fail-closed on --pp / --ep.
    CHECK(nc_slots_config_error(mk(4, 1, 1, 0, 40)).empty());
    CHECK(!nc_slots_config_error(mk(4, 1, 1, 0, 20)).empty());
    CHECK(!nc_slots_config_error(mk(4, 1, 2, 0, 40)).empty());
    CHECK(nc_slots_config_error(mk(4, 2, 1, 0, 40)).empty());

    // Residency gate: EXL3 streams experts by design, so tier_active is allowed.
    CHECK(nc_slots_residency_error(1, true, true).empty());
    CHECK(nc_slots_residency_error(4, true, true).empty());
    CHECK(!nc_slots_residency_error(4, false, true).empty());
}

static void test_kroq_geometry_and_tp2_sharding() {
    const NemoChonkKroqGeometry g = nc_kroq_nano_95b_geometry();
    CHECK(g.num_blocks == 40);
    CHECK(g.num_gdp_layers == 32 && g.num_dsa_layers == 8);
    CHECK(g.num_moe_layers == 28 && g.num_dense_ffn_layers == 4);
    CHECK(g.dim == 3072 && g.hidden_dim == 12288);
    CHECK(g.expert_latent_dim == 768 && g.expert_hidden_dim == 4096);
    CHECK(g.num_experts == 512 && g.num_experts_per_tok == 10);
    CHECK(g.n_heads == 16 && g.n_kv_heads == 1 && g.head_dim == 256 && g.vocab_size == 262144);
    CHECK(g.gdp_n_qk_heads == 24 && g.gdp_n_v_heads == 24 &&
          g.gdp_qk_head_dim == 128 && g.gdp_v_head_dim == 64 && g.gdp_num_householder == 3);

    // Tile-aligned (256-col) ColK sharding for L=768 under TP=1 and TP=2:
    const NcKroqColSlice s_tp1 = nc_kroq_tp_col_k_slice(g.expert_latent_dim, 0, 1);
    CHECK(s_tp1.col_begin == 0 && s_tp1.col_count == 768);
    const NcKroqColSlice s_r0 = nc_kroq_tp_col_k_slice(g.expert_latent_dim, 0, 2);
    const NcKroqColSlice s_r1 = nc_kroq_tp_col_k_slice(g.expert_latent_dim, 1, 2);
    CHECK(s_r0.col_begin == 0 && s_r0.col_count == 512);
    CHECK(s_r1.col_begin == 512 && s_r1.col_count == 256);
    CHECK((s_r0.col_count % 256) == 0 && (s_r1.col_count % 256) == 0);
    CHECK(s_r0.col_count + s_r1.col_count == g.expert_latent_dim);

    // Verify XeFitqV4ShardSpec slice planning across Nano-95B dense TP=2 projections (RowN & ColK):
    auto mk_hdr = [](uint32_t N, uint32_t K, uint16_t n16 = 48u) {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1;
        h.wire_ver_raw = 1u;
        h.wire_ver_u32 = 41u;
        h.n_out = N;
        h.k_in = K;
        h.k_pad = K;
        h.n_pad = N;
        h.n16 = n16;
        h.words_per_tile = n16;
        h.state_bits = 16u;
        return h;
    };
    // RowN: dense w1 [12288, 3072] -> [6144, 3072] per rank; shared_w1 [4096, 3072] -> [2048, 3072]; lm_head [262144, 3072] -> [131072, 3072]
    for (int rk = 0; rk < 2; ++rk) {
        std::string err;
        XeFitqV4SlicePlan w1_sl{};
        CHECK(plan_xefitq_v4_shard_slice(
            mk_hdr((uint32_t)g.hidden_dim, (uint32_t)g.dim),
            XeFitqV4ShardSpec{XeFitqV4ShardAxis::RowN, rk, 2, 0u, 0u, 0u}, w1_sl, &err));
        CHECK(w1_sl.row_count == (uint32_t)(g.hidden_dim / 2) && w1_sl.col_count == (uint32_t)g.dim);
        XeFitqV4SlicePlan sh1_sl{};
        CHECK(plan_xefitq_v4_shard_slice(
            mk_hdr((uint32_t)g.expert_hidden_dim, (uint32_t)g.dim),
            XeFitqV4ShardSpec{XeFitqV4ShardAxis::RowN, rk, 2, 0u, 0u, 0u}, sh1_sl, &err));
        CHECK(sh1_sl.row_count == (uint32_t)(g.expert_hidden_dim / 2) && sh1_sl.col_count == (uint32_t)g.dim);
        XeFitqV4SlicePlan head_sl{};
        CHECK(plan_xefitq_v4_shard_slice(
            mk_hdr((uint32_t)g.vocab_size, (uint32_t)g.dim),
            XeFitqV4ShardSpec{XeFitqV4ShardAxis::RowN, rk, 2, 0u, 0u, 0u}, head_sl, &err));
        CHECK(head_sl.row_count == (uint32_t)(g.vocab_size / 2) && head_sl.col_count == (uint32_t)g.dim);
        // ColK: routed_expert_up_proj [3072, 768] -> rank 0 [3072, 512], rank 1 [3072, 256]
        const NcKroqColSlice cs = nc_kroq_tp_col_k_slice(g.expert_latent_dim, rk, 2);
        XeFitqV4SlicePlan up_sl{};
        CHECK(plan_xefitq_v4_shard_slice(
            mk_hdr((uint32_t)g.dim, (uint32_t)g.expert_latent_dim),
            XeFitqV4ShardSpec{XeFitqV4ShardAxis::ColK, rk, 2, 0u, (uint32_t)cs.col_begin, (uint32_t)cs.col_count},
            up_sl, &err));
        CHECK(up_sl.row_count == (uint32_t)g.dim && up_sl.col_begin == (uint32_t)cs.col_begin &&
              up_sl.col_count == (uint32_t)cs.col_count);
    }
}

static void test_kroq_schema_validation_fail_closed() {
    NemoChonkConfig cfg;
    cfg.kroq_v1 = true;
    cfg.exl3_mul1 = false;
    cfg.dim = 3072;
    cfg.hidden_dim = 12288;
    cfg.expert_latent_dim = 768;
    cfg.expert_hidden_dim = 4096;
    cfg.num_experts = 2;
    cfg.num_experts_per_tok = 1;
    cfg.num_shared_experts = 1;
    cfg.n_heads = 16;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 256;
    cfg.vocab_size = 262144;
    cfg.gdp_n_qk_heads = 24;
    cfg.gdp_n_v_heads = 24;
    cfg.gdp_qk_head_dim = 128;
    cfg.gdp_v_head_dim = 64;
    cfg.gdp_num_householder = 3;
    cfg.nope = "nope";
    cfg.ffn_type = "squared_relu";
    cfg.squared_relu_tanh_clamp_scale = 16.0f;
    cfg.dsa_head_dim = 128;
    cfg.dsa_n_heads = 4;
    cfg.dsa_topk = 2048;
    cfg.dsa_match_nope = true;
    cfg.num_residuals = 3;
    cfg.gdp_conv_kernel = 4;
    cfg.gdp_output_gate = "mamba2";
    cfg.gdp_decay_activation = "softplus";
    cfg.expert_latent_rms_norm = true;
    cfg.renorm_strategy = "NORMALIZED_SIGMOID";
    cfg.has_mtp = false;

    NemoChonkBlockSpec b0;
    b0.block_idx = 0;
    b0.mixer_sublayer = 0;
    b0.is_gdp = false;
    b0.dsa_idx = 0;
    b0.has_indexer = false;
    b0.ffn = NemoChonkFfnKind::ShortcutMoe;
    b0.ffn_sublayer = 1;
    b0.moe_idx = 0;
    cfg.blocks = {b0};
    cfg.n_sublayers = 2;
    cfg.num_dsa_layers = 1;
    cfg.num_moe_layers = 1;
    cfg.validate();

    std::vector<NemoChonkTensorInfo> tensors;
    auto add = [&](const std::string& name, const std::string& dt, std::vector<int64_t> sh, uint64_t bytes) {
        tensors.push_back({name, dt, std::move(sh), bytes});
    };
    auto add_kroq = [&](const std::string& base, int64_t N, int64_t K) {
        const std::string stem = base + ".kroq";
        add(stem + ".header", "U8", {48}, 48u);
        add(stem + ".stream", "U8", {(N / 16) * (K / 16) * 96}, (uint64_t)((N / 16) * (K / 16) * 96));
        add(stem + ".suh_f16", "F16", {K}, (uint64_t)K * 2u);
        add(stem + ".svh", "F16", {N}, (uint64_t)N * 2u);
        add(stem + ".s_row", "F32", {N}, (uint64_t)N * 4u);
    };
    add("tok_embeddings.weight", "BF16", {cfg.vocab_size, cfg.dim}, (uint64_t)cfg.vocab_size * cfg.dim * 2u);
    add("norm.weight", "BF16", {cfg.dim}, (uint64_t)cfg.dim * 2u);
    add("wide_residual_readout.read_logit", "BF16", {3}, 6);
    add_kroq("output", cfg.vocab_size, cfg.dim);
    // Block 0 DSA mixer
    add("layers.0.attention_connection.reader.read_logit", "BF16", {3}, 6);
    add("layers.0.attention_connection.writer.write_logit", "BF16", {3}, 6);
    add("layers.0.attention_connection.writer.discount.retention_logit", "BF16", {3}, 6);
    add("layers.0.attention_norm.weight", "BF16", {cfg.dim}, (uint64_t)cfg.dim * 2u);
    add_kroq("layers.0.attention.wq", 4096, cfg.dim);
    add_kroq("layers.0.attention.wk", 256, cfg.dim);
    add_kroq("layers.0.attention.wv", 256, cfg.dim);
    add_kroq("layers.0.attention.wo", cfg.dim, 4096);
    // Block 0 ShortcutMoE
    add("layers.1.ffn_connection.reader.read_logit", "BF16", {3}, 6);
    add("layers.1.ffn_connection.writer.write_logit", "BF16", {3}, 6);
    add("layers.1.ffn_connection.writer.discount.retention_logit", "BF16", {3}, 6);
    add("layers.1.ffn_norm.weight", "BF16", {cfg.dim}, (uint64_t)cfg.dim * 2u);
    add("layers.1.shortcut_moe_reader.read_logit", "BF16", {3}, 6);
    add("layers.1.shortcut_moe_pre_norm.weight", "BF16", {cfg.dim}, (uint64_t)cfg.dim * 2u);
    add("layers.1.gate.weight", "BF16", {cfg.num_experts, cfg.dim}, (uint64_t)cfg.num_experts * cfg.dim * 2u);
    add("layers.1.router_biases", "F32", {cfg.num_experts}, (uint64_t)cfg.num_experts * 4u);
    add_kroq("layers.1.routed_expert_down_proj", cfg.expert_latent_dim, cfg.dim);
    add("layers.1.routed_expert_norm.weight", "BF16", {cfg.expert_latent_dim}, (uint64_t)cfg.expert_latent_dim * 2u);
    add_kroq("layers.1.routed_expert_up_proj", cfg.dim, cfg.expert_latent_dim);
    add_kroq("layers.1.shared_experts.w1", cfg.expert_hidden_dim, cfg.dim);
    add_kroq("layers.1.shared_experts.w2", cfg.dim, cfg.expert_hidden_dim);
    for (int e = 0; e < cfg.num_experts; ++e) {
        add_kroq("layers.1.experts." + std::to_string(e) + ".w1", cfg.expert_hidden_dim, cfg.expert_latent_dim);
        add_kroq("layers.1.experts." + std::to_string(e) + ".w2", cfg.expert_latent_dim, cfg.expert_hidden_dim);
    }

    const NemoChonkSchemaReport rep = nemochonk_validate_schema(cfg, tensors);
    CHECK(rep.kroq_linear_tensors >= 9);
    CHECK(rep.kroq_expert_tensors == (size_t)(cfg.num_experts * 2));
    CHECK(rep.mxfp4_expert_tensors == 0);

    // Fail-closed 1: mixing EXL3 and KroQ in config must throw.
    {
        NemoChonkConfig bad = cfg;
        bad.exl3_mul1 = true;
        bool threw = false;
        try { bad.validate(); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
    // Fail-closed 2: missing .kroq.suh_f16 companion must throw.
    {
        std::vector<NemoChonkTensorInfo> bad_t = tensors;
        bad_t.erase(std::remove_if(bad_t.begin(), bad_t.end(),
                                   [](const NemoChonkTensorInfo& ti) { return ti.name == "layers.0.attention.wo.kroq.suh_f16"; }),
                    bad_t.end());
        bool threw = false;
        try { (void)nemochonk_validate_schema(cfg, bad_t); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
    // Fail-closed 3: mixing MXFP4 experts with KroQ config must throw.
    {
        std::vector<NemoChonkTensorInfo> bad_t = tensors;
        bad_t.push_back({"layers.1.experts.0.w1.weight_scale", "U8", {1}, 1});
        bool threw = false;
        try { (void)nemochonk_validate_schema(cfg, bad_t); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
}

static void test_kroq_moe_2proj_slab_w2d_and_dev_meta() {
    const NemoChonkKroqGeometry g = nc_kroq_nano_95b_geometry();
    for (int fixed_k : {3, 4}) {
        const uint16_t n16 = (fixed_k == 3) ? 48u : 64u;
        const uint64_t tile_bytes = (uint64_t)n16 * 2u; // 96 B for K=3, 128 B for K=4
        const uint64_t w1_bytes = (uint64_t)(g.expert_latent_dim / 16) * (uint64_t)(g.expert_hidden_dim / 16) * tile_bytes;
        const uint64_t w2_bytes = (uint64_t)(g.expert_hidden_dim / 16) * (uint64_t)(g.expert_latent_dim / 16) * tile_bytes;
        CHECK(w1_bytes == w2_bytes);

        XeFitqMoeExpertShape sh{};
        sh.hidden_size = (uint32_t)g.expert_latent_dim;
        sh.moe_inter = (uint32_t)g.expert_hidden_dim;
        sh.bpw_n16 = n16;
        sh.bit1_suh = false;
        sh.share_gu_suh = false;
        sh.n_proj = 2u; // NemoChonk 2-proj MoE (w1 + w2)
        CHECK(sh.gate_payload_bytes() == w1_bytes);
        CHECK(sh.up_payload_bytes() == 0ULL);
        CHECK(sh.down_payload_bytes() == w2_bytes);

        // 1x GPU & 2x GPU EP=2 slab plans must be 4 KiB-aligned and have up_off == down_off.
        const auto ep1 = plan_xefitq_moe_ep(sh, (uint32_t)g.num_experts, 0, 1, 0ULL, 0ULL, true);
        const auto ep2_0 = plan_xefitq_moe_ep(sh, (uint32_t)g.num_experts, 0, 2, 0ULL, 0ULL, true);
        const auto ep2_1 = plan_xefitq_moe_ep(sh, (uint32_t)g.num_experts, 1, 2, 0ULL, 0ULL, true);
        CHECK(ep1.local_experts == 512u && ep2_0.local_experts == 256u && ep2_1.local_experts == 256u);
        CHECK((ep2_0.layout.expert_stride_bytes % 4096ULL) == 0);
        CHECK(ep2_0.layout.up_off == ep2_0.layout.down_off);
        CHECK(ep2_0.layout.gate_off == 0ULL && ep2_0.layout.down_off == w1_bytes);
        CHECK(ep2_0.global_expert_id(0) == 0 && ep2_0.global_expert_id(1) == 2);
        CHECK(ep2_1.global_expert_id(0) == 1 && ep2_1.global_expert_id(1) == 3);

        // Verify W2D in-place repack is an exact permutation (bijection) of all u32 payload words for both w1 and w2!
        const std::vector<std::tuple<int, int, uint64_t>> shapes = {
            {g.expert_latent_dim, g.expert_hidden_dim, w1_bytes},
            {g.expert_hidden_dim, g.expert_latent_dim, w2_bytes},
        };
        for (const auto& [K, N, bytes] : shapes) {
            std::vector<uint32_t> words((size_t)(bytes / 4u));
            std::iota(words.begin(), words.end(), 1u);
            xefitq_v4_moe_repack_w2d_inplace(reinterpret_cast<uint8_t*>(words.data()), K, N, fixed_k);
            std::sort(words.begin(), words.end());
            bool exact_perm = true;
            for (size_t i = 0; i < words.size(); ++i) {
                if (words[i] != (uint32_t)(i + 1u)) { exact_perm = false; break; }
            }
            CHECK(exact_perm);
        }

        // Verify make_xefitq_v4_moe_dev_meta packs gate & down identically for 2-proj w1/w2 + W2D flag.
        XeFitqV4Header h1{};
        h1.magic = kKroqMagicKrq1;
        h1.wire_ver_raw = 1u;
        h1.wire_ver_u32 = 41u;
        h1.k_pad = (uint32_t)g.expert_latent_dim;
        h1.n_pad = (uint32_t)g.expert_hidden_dim;
        h1.n16 = n16;
        h1.words_per_tile = n16;
        h1.state_bits = 16u;
        auto m1 = make_xefitq_v4_moe_dev_meta(
            ep2_0.layout.gate_off, 0ULL, ep2_0.layout.gate_off,
            h1, XeFitqV4Header{}, h1,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f,
            XeFitqV4HMode::Identity, XeFitqV4HMode::Identity, 0u, 1.0f,
            XeFitqV4HMode::H128, XeFitqV4HMode::H128, 1u, 1.0f, false);
        m1.gate_flags |= kXeFitqMoeFlagW2dLayout;
        m1.down_flags |= kXeFitqMoeFlagW2dLayout;
        CHECK(m1.gate_off == ep2_0.layout.gate_off && m1.down_off == ep2_0.layout.gate_off);
        CHECK(m1.gate_n16 == n16 && m1.down_n16 == n16);
        CHECK((m1.gate_flags & kXeFitqMoeFlagW2dLayout) != 0u);
        CHECK((m1.down_flags & kXeFitqMoeFlagW2dLayout) != 0u);
    }
}

static void test_replay_key_tree_bit() {
    const uint64_t k_chain = nc_forward_replay_key(8, 3, true, true, false, false, 4, 8, 12, false);
    const uint64_t k_tree  = nc_forward_replay_key(8, 3, true, true, false, false, 4, 8, 12, true);
    CHECK(k_chain != k_tree);
    CHECK((k_tree ^ k_chain) == (1ULL << 41));
}

int main() {
    test_prefill_id_banks();
    test_pp_stage_partitioning();
    test_ep_tp_sharding_and_tiers();
    test_mixed_native_layouts_and_tiers();
    test_consolidated_gdp_rows();
    test_per_expert_slots();
    test_hot_profile_paths();
    test_slots_config_and_residency_exl3_multigpu();
    test_kroq_geometry_and_tp2_sharding();
    test_kroq_schema_validation_fail_closed();
    test_kroq_moe_2proj_slab_w2d_and_dev_meta();
    test_replay_key_tree_bit();
    if (g_fail) {
        std::fprintf(stderr, "test_nemochonk_exl3_multigpu_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_exl3_multigpu_cpu: PASS\n");
    return 0;
}
