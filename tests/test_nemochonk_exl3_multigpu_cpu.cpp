// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU regression tests for NemoChonk EXL3 multi-GPU (--pp auto/N, --tp 2, --ep 2):
// stage MoE layer ownership, MTP last-stage placement, 0-MoE stage handling, EP/TP expert sharding,
// per-stage/per-rank VRAM+RAM tier sizing, hot-profile stage paths, and slot-config gates.

#include "../src/nemochonk_exl3.hpp"
#include "../src/nemochonk_slot_rows.hpp"
#include "../src/nemochonk_tier_io.hpp"

#include <cstdio>
#include <set>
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

int main() {
    test_prefill_id_banks();
    test_pp_stage_partitioning();
    test_ep_tp_sharding_and_tiers();
    test_hot_profile_paths();
    test_slots_config_and_residency_exl3_multigpu();
    if (g_fail) {
        std::fprintf(stderr, "test_nemochonk_exl3_multigpu_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_exl3_multigpu_cpu: PASS\n");
    return 0;
}
