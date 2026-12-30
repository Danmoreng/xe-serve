// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression coverage for the four v0.21 launch P0 fixes:
//   #575  NemoChonk model-card min_p survives CLI filter copy; explicit --min-p still overrides.
//   #536  Lineage prefix cache abort (invalidate_live) keeps committed host checkpoints matchable.
//   #199  GLM-5.3 serial M=1 vs MTP M=2..16 use identical non-XMX arithmetic by default.
//   #535  Qwen4 TP2 VRAM planning: accurate SP-MoE budget, deferred MoE KV-pool subtraction, and
//         prefill-chunk auto-reduction for 2x B60 24 GiB (0.18 GiB OOM).

#include "../src/glm5_next_model.hpp"
#include "../src/lineage_prefix_cache.hpp"
#include "../src/qwen4_tp_vram_plan.hpp"
#include "../src/sampling_params.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int g_fail = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

using Cache = xe2::LineagePrefixCache<int>;

std::vector<int> seq(int n, int base = 100) {
    std::vector<int> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = base + i;
    return v;
}

void test_575_sampling_filters_preserve_model_card() {
    // NemoChonk with no generation_config.json: model-card defaults (T=1, P=1, K=0, min_p=0.005).
    xe2::SamplingParams model_card;
    model_card.temperature = 1.0f;
    model_card.top_p = 1.0f;
    model_card.top_k = 0;
    model_card.min_p = 0.005f;
    model_card.seed = 42;

    xe2::SamplingParams cli; // --temp/--min-p/... absent => all zero/default
    xe2::copy_sampling_filters(cli, model_card, /*explicit_mask=*/0);
    check(model_card.min_p == 0.005f, "#575: absent --min-p must not clobber model-card min_p=0.005");
    check(model_card.temperature == 1.0f && model_card.top_p == 1.0f && model_card.top_k == 0,
          "#575: absent temperature/top-p/top-k defaults stay intact");

    // Explicit --min-p 0.02 overrides; other absent filters leave model-card values alone.
    xe2::SamplingParams cli_minp;
    cli_minp.min_p = 0.02f;
    const auto* opt = xe2::sampling_filter_for_flag("--min-p");
    check(opt != nullptr && opt->explicit_bit == xe2::kSamplingFilterMinP, "#575: --min-p option maps to its explicit bit");
    xe2::copy_sampling_filters(cli_minp, model_card, xe2::kSamplingFilterMinP);
    check(model_card.min_p == 0.02f, "#575: explicit --min-p overrides model-card min_p");

    // Explicit --min-p 0.0f must override NemoChonk's model-card 0.005f (the old truthiness heuristic dropped 0).
    xe2::SamplingParams cli_minp0;
    cli_minp0.min_p = 0.0f;
    model_card.min_p = 0.005f;
    check(opt != nullptr && opt->accepts(0.0), "#575: --min-p accepts the explicit 0.0 boundary");
    xe2::copy_sampling_filters(cli_minp0, model_card, xe2::kSamplingFilterMinP);
    check(model_card.min_p == 0.0f, "#575: explicit --min-p 0.0 overrides NemoChonk model-card min_p=0.005");

    // Explicit --presence-penalty only touches presence_penalty, not min_p.
    xe2::SamplingParams cli_pen;
    cli_pen.presence_penalty = 0.25f;
    cli_pen.frequency_penalty = 0.5f;
    cli_pen.repetition_penalty = 1.1f;
    model_card.min_p = 0.005f;
    xe2::copy_sampling_filters(cli_pen, model_card, xe2::kSamplingFilterPresencePenalty);
    check(model_card.presence_penalty == 0.25f, "#575: explicit presence penalty copied");
    check(model_card.frequency_penalty == 0.0f && model_card.repetition_penalty == 1.0f,
          "#575: unset sibling penalties keep defaults");
    check(model_card.min_p == 0.005f, "#575: min_p survives an unrelated explicit filter");

    // Non-float filter bits follow the same mask.
    xe2::SamplingParams cli_guard;
    cli_guard.penalty_last_n = 16;
    cli_guard.repetition_guard = true;
    cli_guard.max_generation_seconds = 3.0f;
    model_card.penalty_last_n = 64;
    model_card.repetition_guard = false;
    model_card.max_generation_seconds = 0.0f;
    xe2::copy_sampling_filters(cli_guard, model_card,
                               xe2::kSamplingFilterPenaltyLastN | xe2::kSamplingFilterMaxGenerationSeconds);
    check(model_card.penalty_last_n == 16 && model_card.max_generation_seconds == 3.0f,
          "#575: explicitly set scalar filters copy through");
    check(!model_card.repetition_guard, "#575: unset --repetition-guard keeps the destination default");
}

void test_536_invalidate_live_preserves_checkpoints() {
    Cache c(/*enabled=*/true, /*max_bytes=*/1024, /*max_checkpoints=*/4);
    const auto prompt = seq(80);
    check(c.record_checkpoint(std::vector<int>(prompt.begin(), prompt.begin() + 32), true, 100, 1),
          "#536: system checkpoint recorded");
    check(c.record_checkpoint(std::vector<int>(prompt.begin(), prompt.begin() + 64), true, 100, 2),
          "#536: pre-think/end checkpoint recorded");
    auto live = prompt;
    live.push_back(9001);
    live.push_back(9002);
    c.set_live(live, true);
    check(c.live_valid() && c.num_checkpoints() == 2 && c.cur_bytes() == 200, "#536: committed live state");

    // Client disconnects mid-next-turn: live tokens include partial suffix writes, but the two host
    // checkpoints are immutable prefixes whose KV rows were never overwritten.
    c.invalidate_live();
    check(!c.live_valid() && c.live_len() == 0, "#536: abort drops in-flight live state");
    check(c.num_checkpoints() == 2 && c.cur_bytes() == 200, "#536: abort keeps committed host checkpoints");

    // Next turn matching the checkpoint must hit snapshot 64, not stale live tokens.
    auto next_turn = std::vector<int>(prompt.begin(), prompt.begin() + 64);
    next_turn.push_back(777);
    int out = 0;
    auto m = c.match_and_prepare(next_turn, true, &out);
    check(m.kind == Cache::MatchKind::Snapshot && m.matched_len == 64 && out == 2,
          "#536: next turn restores preserved checkpoint after abort");

    // Full reset still clears everything.
    c.invalidate_all();
    check(!c.live_valid() && c.num_checkpoints() == 0 && c.cur_bytes() == 0, "#536: invalidate_all still wipes everything");
}

void test_199_glm5_mla_parity_default() {
    check(xe2::kGlm5MlaXmxDefaultMinM == 17,
          "#199: GLM5 MLA XMX default min_m must be 17 (serial/MTP/SoloSpec identical arithmetic)");
    for (int m : {1, 2, 3, 4, 8, 11, 16}) {
        const auto serial = xe2::glm5_plan_mla_xmx(1, xe2::kGlm5MlaXmxDefaultMinM, 16, true, true);
        const auto verify = xe2::glm5_plan_mla_xmx(m, xe2::kGlm5MlaXmxDefaultMinM, 16, true, true);
        const auto verify_vnni = xe2::glm5_plan_mla_xmx(m, xe2::kGlm5MlaXmxDefaultMinM, 16, true, true, true);
        check(!serial.use_xmx && !verify.use_xmx && !verify_vnni.use_xmx,
              "#199: default min_m=17 keeps all M=1..16 off XMX/VNNI");
    }
    check(xe2::glm5_plan_mla_xmx(17, xe2::kGlm5MlaXmxDefaultMinM, 16, true, true).use_xmx,
          "#199: wide prefill M=17 still uses XMX");
    // Rollback/diagnostic override restored at runtime through XE_GLM5_MLA_XMX_MIN_M=1.
    check(xe2::glm5_plan_mla_xmx(1, 1, 16, true, true).use_xmx &&
              xe2::glm5_plan_mla_xmx(3, 1, 16, true, true).use_xmx,
          "#199: min_m=1 override opts into sliced XMX for diagnostics");
}

xe2::Q4PrefillScratchShape flashnext_shape(int tp_size, bool has_mtp) {
    xe2::Q4PrefillScratchShape s;
    s.hidden_size = 2560;
    s.hc_count = 4;
    s.hc_lowrank = 320;
    s.ple_embed_dim = 2560;
    s.num_heads = 24;
    s.head_dim = 256;
    s.num_kv_heads = 2;
    s.vocab_size = 248320;
    // Production passes global GDN head counts; q4_prefill_scratch_bytes divides locally by tp_size (#535 M2).
    s.gdn_num_k_heads = 16;
    s.gdn_num_v_heads = 48;
    s.gdn_k_head_dim = 128;
    s.gdn_v_head_dim = 128;
    s.num_experts = 512;
    s.top_k = 10;
    s.moe_intermediate_size = 640;
    s.shared_expert_intermediate_size = 0;
    s.indexer_n_heads = 4;
    s.indexer_head_dim = 128;
    s.indexer_compress_ratio = 4;
    s.indexer_budget = 2048;
    s.max_seq = 131072;
    s.max_decode_batch = 8;
    s.max_splits = 128;
    s.tp_size = tp_size;
    s.tp_rank = 0;
    s.num_layers = 48;
    s.num_linear_layers = 36;
    s.num_ple_layers = 1;
    s.has_mtp = has_mtp;
    s.is_exl3 = true;
    return s;
}

void test_535_tp2_b60_180b_vram_plan() {
    constexpr double kGib = 1073741824.0;
    const uint64_t gib = 1ULL << 30;

    // Accurate SP-MoE eligibility: full-MoE bytes that pass the old `total - 6 GiB` check must
    // still be rejected when non-MoE/MTP/KV/scratch + driver reserve are counted.
    xe2::Q4TpSpMoeBudget b;
    b.total_vram_bytes = (uint64_t)(23.43 * kGib);
    b.moe_full_bytes = 16ULL * gib;
    b.non_moe_bytes = (uint64_t)(3.5 * kGib);
    b.mtp_bytes = (uint64_t)(1.5 * kGib);
    b.kv_bytes = (uint64_t)(1.5 * kGib);
    b.scratch_bytes = (uint64_t)(1.0 * kGib);
    b.driver_reserve_bytes = 1ULL * gib;
    // Old check: moe 16 <= 23.43 - 6 = 17.43 would have enabled SP-MoE and oversubscribed.
    check(b.moe_full_bytes <= b.total_vram_bytes - (6ULL << 30), "#535: fixture passes legacy 6 GiB headroom check");
    check(!xe2::q4_tp_sp_moe_fits(b), "#535: accurate SP-MoE budget rejects the oversubscribed plan");
    b.scratch_bytes = (uint64_t)(0.2 * kGib);
    b.non_moe_bytes = (uint64_t)(2.5 * kGib);
    check(xe2::q4_tp_sp_moe_fits(b), "#535: accurate SP-MoE budget accepts a plan that truly fits");

    // 2x B60 24 GiB (23.43 GiB visible) Qwen3.8-Flash-Next 180B TP2 EXL3:
    // deferred MoE = 18.06 GiB/rank, dense+MTP weights before scratch ~3.78 GiB, reserve 1 GiB.
    const uint64_t total = (uint64_t)(23.43 * kGib);
    const uint64_t reserve = 1ULL * gib;
    const uint64_t deferred_moe = (uint64_t)(18.06 * kGib);
    const xe2::Q4PrefillScratchShape shape2048 = flashnext_shape(2, true);
    xe2::Q4PrefillScratchShape shape1024 = shape2048;
    shape1024.max_batch = 1024;
    xe2::Q4PrefillScratchShape shape2048b = shape2048;
    shape2048b.max_batch = 2048;
    const uint64_t scratch2048 = xe2::q4_prefill_scratch_bytes(shape2048b);
    const uint64_t scratch1024 = xe2::q4_prefill_scratch_bytes(shape1024);
    check(scratch1024 > 0 && scratch2048 > scratch1024, "#535: prefill scratch grows with chunk size");
    const uint64_t loaded = (uint64_t)(3.78 * kGib); // independent dense+MTP weights constant (#535 M2)
    const int picked = xe2::q4_tp_pick_prefill_chunk(
        2048, total, reserve, loaded, deferred_moe,
        [&](int m) {
            xe2::Q4PrefillScratchShape s = shape2048;
            s.max_batch = m;
            return xe2::q4_prefill_scratch_bytes(s);
        });
    check(picked == 1024, "#535: 2x B60 180B auto-reduces prefill chunk 2048 -> 1024 (no 0.18 GiB OOM)");
    check(loaded + deferred_moe + reserve + scratch2048 > total,
          "#535: chunk 2048 really oversubscribes this fixture");
    check(loaded + deferred_moe + reserve + scratch1024 <= total,
          "#535: chosen chunk 1024 fits under total - reserve");
    check(xe2::q4_tp_pick_prefill_chunk(2048, total, reserve, total, 0, [](int) { return uint64_t{0}; }) == 0,
          "#535: planner fails closed (0) when even minimum scratch cannot fit");
    // A 2x B70 32 GiB class card keeps the requested 2048 chunk.
    check(xe2::q4_tp_pick_prefill_chunk(
              2048, (uint64_t)(31.25 * kGib), reserve, loaded, deferred_moe,
              [&](int m) {
                  xe2::Q4PrefillScratchShape s = shape2048;
                  s.max_batch = m;
                  return xe2::q4_prefill_scratch_bytes(s);
              }) == 2048,
          "#535: 31.25 GiB card keeps chunk 2048");

    // KV pool target subtracts deferred MoE weights and never exceeds the available headroom.
    const uint64_t used_after_shrink = loaded + scratch1024;
    const uint64_t pool_target =
        xe2::q4_kv_pool_target_bytes(total, used_after_shrink, reserve, deferred_moe, /*explicit=*/0);
    const uint64_t expected = total - used_after_shrink - reserve - deferred_moe;
    check(pool_target == expected, "#535: KV pool target subtracts deferred MoE + reserve + used");
    check(pool_target < total - used_after_shrink - reserve,
          "#535: KV pool target no longer grabs deferred-MoE bytes");
    check(xe2::q4_kv_pool_target_bytes(total, used_after_shrink, reserve, deferred_moe, 64ULL * 1024 * 1024) ==
              64ULL * 1024 * 1024,
          "#535: explicit KV pool budget stays unchanged when it fits");
    check(xe2::q4_kv_pool_target_bytes(total, used_after_shrink, reserve, deferred_moe, 64ULL * gib) ==
              expected,
          "#535: explicit KV pool budget is clamped to real available headroom");
}

void test_535_rank_invariant_group_plans() {
    constexpr double kGib = 1073741824.0;
    const uint64_t gib = 1ULL << 30;
    const uint64_t big = (uint64_t)(31.25 * kGib);
    const uint64_t small = (uint64_t)(23.43 * kGib);
    const uint64_t reserve = 1ULL * gib;
    const uint64_t deferred = (uint64_t)(18.06 * kGib);
    const uint64_t loaded = (uint64_t)(3.78 * kGib);
    const xe2::Q4PrefillScratchShape base = flashnext_shape(2, true);
    auto scratch = [&](int m) {
        xe2::Q4PrefillScratchShape s = base;
        s.max_batch = m;
        return xe2::q4_prefill_scratch_bytes(s);
    };

    const std::vector<uint64_t> same{small, small};
    const std::vector<uint64_t> hetero{big, small};
    check(xe2::q4_tp_group_min_vram(same) == small, "#535 B1: identical GPU min VRAM is that rank's VRAM");
    check(xe2::q4_tp_group_min_vram(hetero) == small, "#535 B1: heterogeneous GPU min VRAM is the smaller rank");

    // B1: both identical and heterogeneous TP2 groups decide the chunk once against min VRAM.
    check(xe2::q4_tp_group_pick_max_batch(same, 2048, reserve, loaded, deferred, scratch) == 1024,
          "#535 B1: identical-GPU TP2 group chunk agreed (2048 -> 1024)");
    check(xe2::q4_tp_group_pick_max_batch(hetero, 2048, reserve, loaded, deferred, scratch) == 1024,
          "#535 B1: heterogeneous-GPU TP2 group chunk uses min VRAM (2048 -> 1024)");
    check(xe2::q4_tp_pick_prefill_chunk(2048, big, reserve, loaded, deferred, scratch) == 2048,
          "#535 B1: rank-local larger GPU would keep 2048 (the B1 mismatch source)");

    // B2: SP-MoE decision uses min VRAM across ranks, never the local rank's leftover chunk.
    xe2::Q4TpSpMoeBudget b;
    b.moe_full_bytes = 16ULL * gib;
    b.non_moe_bytes = (uint64_t)(3.5 * kGib);
    b.mtp_bytes = (uint64_t)(1.5 * kGib);
    b.kv_bytes = (uint64_t)(1.5 * kGib);
    b.scratch_bytes = (uint64_t)(1.0 * kGib);
    b.driver_reserve_bytes = 1ULL * gib;
    b.total_vram_bytes = big;
    check(b.fits(), "#535 B2: SP-MoE budget fits rank 0's larger GPU alone");
    check(xe2::q4_tp_sp_moe_fits_group(b, {big, big}),
          "#535 B2: identical big GPUs agree SP-MoE fits");
    check(!xe2::q4_tp_sp_moe_fits_group(b, hetero),
          "#535 B2: heterogeneous group SP-MoE decision uses min VRAM (fail-closed)");
    b.non_moe_bytes = (uint64_t)(2.5 * kGib);
    b.scratch_bytes = (uint64_t)(0.2 * kGib);
    check(xe2::q4_tp_sp_moe_fits_group(b, hetero),
          "#535 B2: heterogeneous group accepts SP-MoE only when the smaller rank fits");
    check(xe2::q4_tp_rank_arena_matches(1024, 8, 1024, 8), "#535 B1: matching rank arenas accepted");
    check(!xe2::q4_tp_rank_arena_matches(2048, 8, 1024, 8),
          "#535 B1: rank max_batch_ mismatch rejected fail-closed");
    check(!xe2::q4_tp_rank_arena_matches(1024, 8, 1024, 16),
          "#535 B1: rank max_decode_batch_ mismatch rejected fail-closed");

    // B2 identical-GPU regression: budget evaluated once at requested chunk 2048 (rejects) must stay false
    // on every rank even though the post-reduction chunk 1024 alone has enough scratch headroom.
    xe2::Q4TpSpMoeBudget b2;
    b2.total_vram_bytes = small;
    b2.moe_full_bytes = 16ULL * gib;
    b2.non_moe_bytes = (uint64_t)(3.0 * kGib);
    b2.mtp_bytes = 1ULL * gib;
    b2.kv_bytes = (uint64_t)(1.5 * kGib);
    b2.driver_reserve_bytes = 1ULL * gib;
    b2.scratch_bytes = 1ULL * gib;
    check(!b2.fits(), "#535 B2: fixture rejects SP-MoE at requested chunk 2048");
    b2.scratch_bytes = (uint64_t)(0.4 * kGib);
    check(b2.fits(), "#535 B2: fixture would spuriously accept at reduced chunk 1024 if re-evaluated");
}

void test_535_unified_kv_floor_and_fail_closed() {
    constexpr double kGib = 1073741824.0;
    const uint64_t gib = 1ULL << 30;
    check(xe2::q4_unified_kv_pool_floor_bytes(0, 0) == (256ULL << 20),
          "#535 H2: unified KV floor defaults to 256 MiB when one-slot size is unknown");
    check(xe2::q4_unified_kv_pool_floor_bytes(512ULL << 20, 0) == (256ULL << 20),
          "#535 H2: unified KV floor is capped at 256 MiB");
    check(xe2::q4_unified_kv_pool_floor_bytes(64ULL << 20, 0) == (64ULL << 20),
          "#535 H2: unified KV floor shrinks to one-slot bytes when smaller");
    check(xe2::q4_unified_kv_pool_floor_bytes(512ULL << 20, 96ULL << 20) == (96ULL << 20),
          "#535 H2: explicit --kv-pool is the unified KV floor");

    const uint64_t total = (uint64_t)(23.43 * kGib);
    const uint64_t reserve = 1ULL * gib;
    const uint64_t deferred = (uint64_t)(18.06 * kGib);
    const xe2::Q4PrefillScratchShape base = flashnext_shape(2, true);
    auto scratch = [&](int m) {
        xe2::Q4PrefillScratchShape s = base;
        s.max_batch = m;
        return xe2::q4_prefill_scratch_bytes(s);
    };
    const uint64_t s2048 = scratch(2048);
    const uint64_t s1024 = scratch(1024);
    // Near-full fixture: chunk 2048 leaves only 16 MiB for KV unless the unified floor is reserved.
    const uint64_t tight_loaded = total - reserve - deferred - s2048 - (16ULL << 20);
    check(xe2::q4_tp_pick_prefill_chunk(2048, total, reserve, tight_loaded, deferred, scratch) == 2048,
          "#535 H2: without a unified KV floor the near-full 2048 chunk is kept");
    const uint64_t kv_floor = xe2::q4_unified_kv_pool_floor_bytes(512ULL << 20, 0);
    check(kv_floor == (256ULL << 20), "#535 H2: unified KV floor is 256 MiB");
    const int picked =
        xe2::q4_tp_pick_prefill_chunk(2048, total, reserve, tight_loaded, deferred, scratch, kv_floor);
    check(picked == 1024, "#535 H2: unified-KV floor shrinks near-full 2048 -> 1024 instead of starving KV");
    check(tight_loaded + deferred + reserve + kv_floor + s1024 <= total,
          "#535 H2: shrink-to-1024 leaves the 256 MiB KV floor intact");

    // target_pool == 0 fail-closed regression: returns 0 when fixed allocations exhaust VRAM (no 256 MiB grab).
    check(xe2::q4_kv_pool_target_bytes(total, total, reserve, deferred, 0) == 0,
          "#535 H2: KV pool target is 0 when weights exceed VRAM");
    check(xe2::q4_kv_pool_target_bytes(total, total - reserve, reserve, 0, 0) == 0,
          "#535 H2: KV pool target is 0 when only the driver reserve remains");
}

void test_535_overflow_and_shape_edges() {
    const uint64_t umax = std::numeric_limits<uint64_t>::max();
    check(xe2::q4_sat_add(umax - 4, 10) == umax, "#535 M1: saturating add clamps uint64_t overflow");
    check(xe2::q4_kv_pool_target_bytes(4000, umax - 4, 100, 100, 0) == 0,
          "#535 M1: KV pool target is overflow-safe (no wrap to huge avail)");
    check(xe2::q4_tp_pick_prefill_chunk(2048, 4000, 100, umax - 4, 100,
                                        [](int) { return uint64_t{64}; }) == 0,
          "#535 M1: chunk planner fails closed on uint64_t overflow");
    check(xe2::q4_tp_pick_prefill_chunk(2048, 1024, 2048, 0, 0, [](int) { return uint64_t{0}; }) == 0,
          "#535 M2: reserved > total fails closed");
    xe2::Q4PrefillScratchShape bad;
    bad.max_batch = -16;
    bad.gdn_num_v_heads = -8;
    const uint64_t bad_bytes = xe2::q4_prefill_scratch_bytes(bad);
    check(bad_bytes < (1ULL << 40), "#535 M2: negative shape dimensions clamp instead of wrapping u(int)");
    xe2::Q4PrefillScratchShape r0 = flashnext_shape(2, true);
    xe2::Q4PrefillScratchShape r1 = r0;
    r1.tp_rank = 1;
    check(xe2::q4_prefill_scratch_bytes(r0) > xe2::q4_prefill_scratch_bytes(r1),
          "#535 B2: rank 0 worst-case scratch includes MTP buffers used by the rank-invariant budget");

    xe2::Q4PrefillScratchShape s = flashnext_shape(2, true);
    const uint64_t base = xe2::q4_prefill_scratch_bytes(s);
    xe2::Q4PrefillScratchShape shadow = s;
    shadow.has_shadow_lm_head = true;
    check(xe2::q4_prefill_scratch_bytes(shadow) > base,
          "#535 M3: shadow lm_head expands the draft logits buffer");
    xe2::Q4PrefillScratchShape bf16 = s;
    bf16.gdn_sstate_bf16 = true;
    check(xe2::q4_prefill_scratch_bytes(bf16) < base,
          "#535 M3: gdn_sstate bf16 shrinks S_state accounting");
    xe2::Q4PrefillScratchShape ue = s;
    ue.ue_device_count = true;
    check(xe2::q4_prefill_scratch_bytes(ue) > base, "#535 M3: UE bitmap buffer is accounted");
    xe2::Q4PrefillScratchShape tk = s;
    tk.top_k = 16;
    check(xe2::q4_prefill_scratch_bytes(tk) > base, "#535 M3: top_k plumbing buffers are accounted");
}

} // namespace

int main() {
    test_575_sampling_filters_preserve_model_card();
    test_536_invalidate_live_preserves_checkpoints();
    test_199_glm5_mla_parity_default();
    test_535_tp2_b60_180b_vram_plan();
    test_535_rank_invariant_group_plans();
    test_535_unified_kv_floor_and_fail_closed();
    test_535_overflow_and_shape_edges();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_v021_p0_fixes_cpu: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_v021_p0_fixes_cpu: ALL PASSED\n");
    return 0;
}
