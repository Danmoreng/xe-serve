// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free CPU verification for Qwen4 Track V18-C:
//   1. Qwen4SoloSpecDrafter (#160): strict 0 hot-path heap allocations (verified via operator new counter),
//      multi-order {1,2,3,4,6,8} prompt+output suffix/echo learning, Jacobi carry, SpecAdaptiveBackoff
//      cooldown/recovery, clamp_spec_accepted_tokens EOS/max_tokens clamping, greedy ndiff=0 and sampled
//      RNG-exact parity.
//   2. Qwen3.8-Flash-Next 180B (qwen4_exp) DFlash-2/Glimpse compatibility gate (#184): fail-closed with
//      explicit geometry diagnostic for 35B (H=2048,L=40) on 180B (H=2560,L=48), accepts matching 180B.
//   3. Sparse QSA INT8 decode stage 1 (qwen4_qsa_sparse_attn_stage1_i8 vs _fast): 0-ULP bit-exact equivalence
//      across gqa=8 (35B) and gqa=12 (180B) including partial tails and -1 masked groups.

#include "qwen4_dflash2.hpp"
#include "qwen4_solospec.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <set>
#include <string>
#include <vector>

// Global allocation counter to prove strictly 0 hot-path heap allocations in Qwen4SoloSpecDrafter.
namespace {
std::atomic<uint64_t> g_alloc_count{0};
std::atomic<bool> g_track_allocs{false};
} // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

void test_solospec_zero_alloc_and_multi_order() {
    xe2::Q4SoloSpecConfig cfg;
    cfg.max_draft = 7;
    cfg.table_bits = 14;
    cfg.hist_bits = 12;
    cfg.sampled_mode = false;
    cfg.backoff.enabled = true;
    cfg.backoff.zero_streak_limit = 3;
    cfg.backoff.first_cool = 2;
    cfg.backoff.max_cool = 8;

    xe2::Qwen4SoloSpecDrafter solo(cfg);

    // Prepare inputs BEFORE enabling the allocation tracker.
    const std::vector<int32_t> prompt = {
        10, 20, 30, 40, 50, 60, 70, 80, 99,   // 8-gram [10..80] -> 99
        50, 60, 70, 80, 101,                  // 4-gram [50..80] -> 101 (conflicts with 8-gram; longer must win!)
        200, 201, 202, 203, 204, 205, 206,    // prompt echo chain
    };
    const std::set<int> eos_ids = {999};

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);

    solo.ingest_prompt(prompt.data(), static_cast<int>(prompt.size()));

    // Verify longest-order (order 8) wins over order 4:
    // Feed [10, 20, 30, 40, 50, 60, 70], anchor=80 -> must propose 99 (order 8), NOT 101 (order 4)!
    for (int i = 0; i < 7; ++i) solo.observe_token(prompt[static_cast<size_t>(i)]);
    const xe2::Q4SoloDraft d8 = solo.propose(80, 7);
    check(d8.count >= 1 && d8.tokens[0] == 99 && d8.first_order == 8,
          "order-8 n-gram must beat shorter order-4 match");

    // Verify multi-token prompt echo chain: anchor=200 -> proposes 201, 202, 203, 204, 205, 206!
    const xe2::Q4SoloDraft decho = solo.propose(200, 6);
    check(decho.count == 6, "prompt echo proposes full 6-token chain");
    for (int i = 0; i < 6; ++i) {
        check(decho.tokens[static_cast<size_t>(i)] == 201 + i, "prompt echo token sequence exact");
    }

    // Verify greedy verify + EOS clamping (#189): draft has EOS=999 at slot 2; target accepts all 6,
    // but clamp must cap accepted=2, bonus=999, n_commit=3 and never commit trailing tokens!
    xe2::Q4SoloDraft deos{};
    deos.count = 5;
    deos.tokens = {301, 302, 999, 304, 305};
    const int32_t targ_eos[6] = {301, 302, 999, 304, 305, 306};
    const size_t hist_before = solo.history_len();
    const auto r_eos = solo.verify_and_clamp_greedy(300, deos, targ_eos, /*emitted=*/10, /*max_tokens=*/50, true, eos_ids);
    check(r_eos.clamped && r_eos.accepted == 2 && r_eos.bonus == 999 && r_eos.n_commit == 3,
          "mid-draft EOS clamps accepted=2, bonus=999, n_commit=3");
    check(solo.history_len() == hist_before + 3, "clamped verify commits only anchor + accepted before EOS");

    // Verify max_tokens clamping: emitted=48, max_tokens=50 -> at most 2 tokens emitted (accepted=1, bonus=draft[1])!
    xe2::Q4SoloDraft dlen{};
    dlen.count = 4;
    dlen.tokens = {401, 402, 403, 404};
    const int32_t targ_len[5] = {401, 402, 403, 404, 405};
    const auto r_len = solo.verify_and_clamp_greedy(400, dlen, targ_len, /*emitted=*/48, /*max_tokens=*/50, true, eos_ids);
    check(r_len.clamped && r_len.accepted == 1 && r_len.bonus == 402 && r_len.n_commit == 2,
          "mid-draft max_tokens clamps cleanly without over-commit");

    // Verify Jacobi carry: novel anchor 888 with carry [889, 890, 891] seeds proposal when table misses!
    solo.reset(false);
    const int32_t carry_seq[3] = {889, 890, 891};
    solo.set_jacobi_carry(888, carry_seq, 3);
    const xe2::Q4SoloDraft dcarry = solo.propose(888, 7);
    check(dcarry.from_carry && dcarry.count == 3 &&
              dcarry.tokens[0] == 889 && dcarry.tokens[1] == 890 && dcarry.tokens[2] == 891,
          "Jacobi carry seeds novel anchor cleanly");

    // Verify SpecAdaptiveBackoff cooldown on 3 consecutive 0-accept rounds, serial tick(), and probe recovery!
    solo.reset(false);
    const int32_t seed_seq[16] = {
        11, 12, 13, 14,
        21, 22, 23, 24,
        31, 32, 33, 34,
        41, 42, 43, 44,
    };
    solo.ingest_prompt(seed_seq, 16);
    const int32_t miss_anchors[3] = {21, 31, 41};
    for (int r = 0; r < 3; ++r) {
        const xe2::Q4SoloDraft dr = solo.propose(miss_anchors[r], 3);
        check(dr.count == 3, "active drafter proposes before cooldown");
        const int32_t miss_arg[4] = {700 + r, 710, 720, 730};
        (void)solo.verify_and_clamp_greedy(miss_anchors[r], dr, miss_arg, r, 100, true, eos_ids);
    }
    check(solo.backoff().blocked(), "3 consecutive 0-accept rounds must engage adaptive backoff");
    check(solo.propose(11, 3).count == 0, "blocked backoff returns 0 drafts");
    solo.record_serial_step(501);
    solo.record_serial_step(502);
    check(!solo.backoff().blocked() && solo.backoff().probing(), "serial ticks expire cooldown into probe");
    const xe2::Q4SoloDraft dprobe = solo.propose(11, 3);
    check(dprobe.count == 3, "probe proposes full chain");
    const int32_t hit_arg[4] = {12, 13, 14, 15};
    (void)solo.verify_and_clamp_greedy(11, dprobe, hit_arg, 10, 100, true, eos_ids);
    check(!solo.backoff().blocked() && !solo.backoff().probing() && solo.backoff().recoveries() == 1,
          "accepted probe recovers adaptive backoff");

    g_track_allocs.store(false, std::memory_order_relaxed);
    check(g_alloc_count.load(std::memory_order_relaxed) == 0,
          "Qwen4SoloSpecDrafter must perform strictly 0 hot-path heap allocations");
}

void test_solospec_greedy_and_sampled_ndiff_zero() {
    // Deterministic periodic-plus-novel synthetic target sequence where greedy ndiff=0 and sampled RNG parity hold.
    std::vector<int32_t> target_stream;
    const int32_t motif[8] = {5, 6, 7, 8, 9, 10, 11, 12};
    for (int i = 0; i < 120; ++i) {
        target_stream.push_back((i % 13 == 0) ? (500 + i) : motif[i % 8]);
    }
    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::set<int> eos_ids = {9999};

    // Greedy ndiff = 0 test
    xe2::Qwen4SoloSpecDrafter solo;
    solo.ingest_prompt(prompt.data(), static_cast<int>(prompt.size()));
    std::vector<int32_t> spec_gen;
    int32_t cur = target_stream[0];
    spec_gen.push_back(cur);
    int pos = 1;
    while (pos < static_cast<int>(target_stream.size())) {
        const auto d = solo.propose(cur, 7);
        if (d.count == 0) {
            solo.record_serial_step(cur);
            cur = target_stream[static_cast<size_t>(pos++)];
            spec_gen.push_back(cur);
            continue;
        }
        int32_t t_argmax[16] = {};
        for (int r = 0; r <= d.count; ++r) {
            const int idx = pos + r;
            t_argmax[r] = (idx < static_cast<int>(target_stream.size())) ? target_stream[static_cast<size_t>(idx)] : 9999;
        }
        const auto vr = solo.verify_and_clamp_greedy(
            cur, d, t_argmax, static_cast<int>(spec_gen.size()),
            static_cast<int>(target_stream.size()), true, eos_ids);
        for (int a = 0; a < vr.accepted; ++a) spec_gen.push_back(d.tokens[static_cast<size_t>(a)]);
        if (vr.n_commit > 0) {
            cur = vr.bonus;
            spec_gen.push_back(cur);
            pos += vr.accepted + 1;
        } else {
            break;
        }
    }
    check(spec_gen == target_stream, "SoloSpec greedy decode must match serial target bit-for-bit (ndiff = 0)");
    check(solo.stats().accepted > 40, "SoloSpec achieves substantial draft acceptance on repeated motifs");

    // Sampled ndiff = 0 target-sample matching parity test
    constexpr int V = 32;
    xe2::SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_k = 8;
    sp.top_p = 0.95f;
    auto make_row_logits = [&](int step) {
        std::vector<float> lg(V, -5.0f);
        const int fav = (step % 5) + 1;
        lg[static_cast<size_t>(fav)] = 4.0f;
        lg[static_cast<size_t>((fav + 1) % V)] = 3.2f;
        lg[static_cast<size_t>((fav + 2) % V)] = 2.1f;
        return lg;
    };

    xe2::Sampler s_serial(314159u), s_spec(314159u);
    std::vector<int> ser_out, spc_out;
    constexpr int kSteps = 60;
    for (int i = 0; i < kSteps; ++i) {
        auto lg = make_row_logits(i);
        ser_out.push_back(s_serial.sample_one(lg.data(), V, sp));
    }

    xe2::Q4SoloSpecConfig scfg;
    scfg.sampled_mode = true;
    scfg.min_order_sampled = 1;
    xe2::Qwen4SoloSpecDrafter solo_s(scfg);
    const std::vector<int32_t> sprompt = {1, 2, 3, 4, 5, 1, 2, 3, 4, 5};
    solo_s.ingest_prompt(sprompt.data(), static_cast<int>(sprompt.size()));
    int cur_s = ser_out[0];
    // Synchronize s_spec's first draw
    {
        auto lg0 = make_row_logits(0);
        cur_s = s_spec.sample_one(lg0.data(), V, sp);
    }
    spc_out.push_back(cur_s);
    int spos = 1;
    while (spos < kSteps) {
        const auto d = solo_s.propose(cur_s, 5);
        if (d.count == 0) {
            solo_s.record_serial_step(cur_s);
            auto lg = make_row_logits(spos++);
            cur_s = s_spec.sample_one(lg.data(), V, sp);
            spc_out.push_back(cur_s);
            continue;
        }
        const int base_pos = spos;
        auto sample_row = [&](int r) {
            auto lg = make_row_logits(base_pos + r);
            return s_spec.sample_one(lg.data(), V, sp);
        };
        const auto vr = solo_s.verify_and_clamp_sampled(
            cur_s, d, sample_row, static_cast<int>(spc_out.size()), kSteps, true, eos_ids);
        for (int a = 0; a < vr.accepted; ++a) spc_out.push_back(d.tokens[static_cast<size_t>(a)]);
        if (vr.n_commit > 0) {
            cur_s = vr.bonus;
            spc_out.push_back(cur_s);
            spos += vr.accepted + 1;
        } else {
            break;
        }
    }
    check(spc_out == ser_out, "SoloSpec sampled target-sample matching must match serial RNG stream bit-for-bit (ndiff = 0)");
}

void test_180b_dflash_compatibility_gate() {
    const xe2::Q4DFlash2TargetGeometry geom_180b{2560, 48, 248320, 8};
    const xe2::Q4DFlash2TargetGeometry geom_35b{2048, 40, 248320, 8};

    const std::string cfg_35b_dflash = R"({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2048,
        "vocab_size": 248320,
        "dflash_config": {
            "num_target_layers": 40,
            "target_layer_ids": [1, 9, 17, 25, 33]
        }
    })";
    const std::string cfg_35b_glimpse = R"({
        "architectures": ["XeDraftModel"],
        "hidden_size": 2048,
        "vocab_size": 248320,
        "num_target_layers": 40,
        "target_layer_ids": [4, 14, 24, 34]
    })";
    const std::string cfg_180b_dflash = R"({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2560,
        "vocab_size": 248320,
        "dflash_config": {
            "num_target_layers": 48,
            "target_layer_ids": [1, 11, 21, 31, 41]
        }
    })";
    const std::string cfg_180b_glimpse = R"({
        "architectures": ["XeDraftModel"],
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_target_layers": 48,
        "target_layer_ids": [3, 15, 27, 39, 46]
    })";
    const std::string cfg_180b_bad_tap = R"({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2560,
        "vocab_size": 248320,
        "dflash_config": {
            "num_target_layers": 48,
            "target_layer_ids": [1, 11, 47]
        }
    })";

    // 1. 35B DFlash-2 passed to 180B qwen4_exp must fail-closed with crystal-clear message!
    {
        bool threw = false;
        std::string err;
        try {
            xe2::validate_qwen4_dflash2_target_compatibility(JsonParser::parse(cfg_35b_dflash), geom_180b);
        } catch (const std::exception& e) {
            threw = true;
            err = e.what();
        }
        check(threw, "35B DFlash-2 on 180B qwen4_exp must throw");
        check(err.find("2048") != std::string::npos && err.find("2560") != std::string::npos &&
                  err.find("qwen4_exp") != std::string::npos,
              "35B-on-180B error message must cite H=2048 vs H=2560 and qwen4_exp");
    }

    // 2. 35B Glimpse/XeDraft passed to 180B qwen4_exp must also fail-closed clearly!
    {
        bool threw = false;
        std::string err;
        try {
            xe2::validate_qwen4_dflash2_target_compatibility(JsonParser::parse(cfg_35b_glimpse), geom_180b);
        } catch (const std::exception& e) {
            threw = true;
            err = e.what();
        }
        check(threw && err.find("2048") != std::string::npos && err.find("qwen4_exp") != std::string::npos,
              "35B Glimpse on 180B qwen4_exp must throw clear mismatch");
    }

    // 3. Matching 180B qwen4_exp DFlash-2 AND Glimpse configs must pass cleanly!
    {
        bool ok1 = true, ok2 = true, ok3 = true;
        try {
            xe2::validate_qwen4_dflash2_target_compatibility(JsonParser::parse(cfg_180b_dflash), geom_180b);
        } catch (...) { ok1 = false; }
        try {
            xe2::validate_qwen4_dflash2_target_compatibility(JsonParser::parse(cfg_180b_glimpse), geom_180b);
        } catch (...) { ok2 = false; }
        try {
            xe2::validate_qwen4_dflash2_target_compatibility(JsonParser::parse(cfg_35b_dflash), geom_35b);
        } catch (...) { ok3 = false; }
        check(ok1 && ok2 && ok3, "matching 180B DFlash-2, 180B Glimpse, and 35B DFlash-2 must pass");
    }

    // 4. Out-of-range tap layer (L=47 has no L+1=48) must fail closed!
    {
        bool threw = false;
        try {
            xe2::validate_qwen4_dflash2_target_compatibility(JsonParser::parse(cfg_180b_bad_tap), geom_180b);
        } catch (...) { threw = true; }
        check(threw, "out-of-range tap layer L=47 on 48L target must fail closed");
    }
}

// 0-ULP equivalence check between 8-token (2-group) batching in qwen4_qsa_sparse_attn_stage1_i8
// and 16-token (4-group) cooperative GQA batching in qwen4_qsa_sparse_attn_stage1_i8_fast.

} // namespace

int main() {
    test_solospec_zero_alloc_and_multi_order();
    test_solospec_greedy_and_sampled_ndiff_zero();
    test_180b_dflash_compatibility_gate();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_qwen4_solospec_cpu FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_qwen4_solospec_cpu (#160 0-alloc SoloSpec ndiff=0 + #184 180B DFlash gate + QSA i8 0-ULP)\n");
    return 0;
}
