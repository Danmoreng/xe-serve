// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/spec_adaptive_backoff.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
        ++g_failed;
    }
}

void pass(const std::string& name) {
    std::printf("[PASS] %s\n", name.c_str());
    ++g_passed;
}

constexpr int kEosA = 2;
constexpr int kEosB = 3;

void test_clamp_spec_accepted_tokens() {
    const int before = g_failed;
    const std::set<int> eos{kEosA, kEosB};

    // 1. EOS at index 0: 0 accepted drafts remain, bonus becomes drafts[0], n_commit == 1 (only anchor committed).
    {
        const int drafts[4] = {kEosA, 20, 30, 40};
        int n_acc = 4;
        int bonus = 50;
        const auto res = clamp_spec_accepted(drafts, n_acc, bonus, /*emitted_so_far=*/5, /*max_tokens=*/64,
                                             /*stop_on_eos=*/true, eos);
        check(res.clamped && res.accepted == 0 && res.bonus == kEosA && res.n_commit == 1,
              "EOS at index 0 clamps accepted=0, bonus=EOS, n_commit=1");
        const int nc = clamp_spec_accepted_tokens(drafts, n_acc, bonus, 5, 64, true, eos);
        check(nc == 1 && n_acc == 0 && bonus == kEosA, "in-place clamp_spec_accepted_tokens at index 0");
    }

    // 2. Mid-burst EOS (and secondary EOS id): commits only anchor + drafts before EOS.
    {
        const int drafts[5] = {11, 12, kEosB, 14, 15};
        int n_acc = 4;
        int bonus = 99;
        const int nc = clamp_spec_accepted_tokens(drafts, n_acc, bonus, /*emitted_so_far=*/10, /*max_tokens=*/64,
                                                  /*stop_on_eos=*/true, eos);
        check(nc == 3 && n_acc == 2 && bonus == kEosB,
              "mid-burst EOS at d=2 clamps accepted=2, bonus=kEosB, n_commit=3");
    }

    // 3. stop_on_eos=false passes EOS tokens through unless max_tokens hits.
    {
        const int drafts[3] = {kEosA, 21, kEosB};
        int n_acc = 3;
        int bonus = 42;
        const auto res = clamp_spec_accepted(drafts, n_acc, bonus, /*emitted_so_far=*/4, /*max_tokens=*/64,
                                             /*stop_on_eos=*/false, eos);
        check(!res.clamped && res.accepted == 3 && res.bonus == 42 && res.n_commit == 4,
              "stop_on_eos=false does not clamp EOS drafts");
    }

    // 4. Exact max_tokens boundaries.
    {
        // Only 1 token remaining: drafts[0] becomes the final emitted token (bonus), n_commit == 1.
        const int drafts[4] = {10, 11, 12, 13};
        int n_acc = 3;
        int bonus = 14;
        const int nc1 = clamp_spec_accepted_tokens(drafts, n_acc, bonus, /*emitted_so_far=*/15, /*max_tokens=*/16,
                                                   /*stop_on_eos=*/true, eos);
        check(nc1 == 1 && n_acc == 0 && bonus == 10, "max_tokens with 1 remaining clamps to index 0");

        // 3 tokens remaining, 4 drafts accepted: drafts[0], drafts[1], drafts[2] fill max_tokens -> accepted=2, bonus=drafts[2], n_commit=3.
        n_acc = 4;
        bonus = 14;
        const int nc3 = clamp_spec_accepted_tokens(drafts, n_acc, bonus, /*emitted_so_far=*/13, /*max_tokens=*/16,
                                                   /*stop_on_eos=*/true, eos);
        check(nc3 == 3 && n_acc == 2 && bonus == 12, "max_tokens mid-burst clamps accepted=2, bonus=drafts[2], n_commit=3");

        // Exact k = remaining - 1 full accept (3 tokens remaining, 2 drafts + bonus = 3 emitted): bonus is the 16th token, not in v_toks.
        n_acc = 2;
        bonus = 77;
        const auto exact = clamp_spec_accepted(drafts, n_acc, bonus, /*emitted_so_far=*/13, /*max_tokens=*/16,
                                               /*stop_on_eos=*/true, eos);
        check(!exact.clamped && exact.accepted == 2 && exact.bonus == 77 && exact.n_commit == 3,
              "exact k=remaining-1 full accept commits 3 input rows without clamping bonus");

        // Defensive 0-remaining guard: emitted_so_far >= max_tokens commits 0 rows.
        n_acc = 2;
        bonus = 77;
        const auto full = clamp_spec_accepted(drafts, n_acc, bonus, /*emitted_so_far=*/16, /*max_tokens=*/16,
                                              /*stop_on_eos=*/true, eos);
        check(full.clamped && full.accepted == 0 && full.n_commit == 0,
              "emitted_so_far == max_tokens commits 0 rows");
    }

    // 5. No-EOS pass-through (including when bonus itself is EOS).
    {
        const int drafts[3] = {10, 20, 30};
        const auto p1 = clamp_spec_accepted(drafts, 3, 40, /*emitted_so_far=*/2, /*max_tokens=*/64, true, eos);
        check(!p1.clamped && p1.accepted == 3 && p1.bonus == 40 && p1.n_commit == 4, "no-EOS pass-through");

        const auto p2 = clamp_spec_accepted(drafts, 2, kEosA, /*emitted_so_far=*/2, /*max_tokens=*/64, true, eos);
        check(!p2.clamped && p2.accepted == 2 && p2.bonus == kEosA && p2.n_commit == 3,
              "EOS in bonus position commits anchor + 2 accepted drafts (never bonus)");
    }

    if (g_failed == before) pass("clamp_spec_accepted_tokens (EOS@0, mid-burst EOS, max_tokens boundary, pass-through)");
}

void test_backoff_high_low_probe_and_env() {
    const int before = g_failed;

    // Ensure default env is active.
    unsetenv("XE_SPEC_NO_BACKOFF");

    // 1. High acceptance stays at full K (even with realistic occasional 1..3 zero-accept streaks).
    {
        SpecAdaptiveBackoff bo;
        check(bo.enabled() && !bo.blocked() && bo.choose_k(7) == 7, "fresh backoff allows full K=7");
        const int pattern[] = {5, 4, 0, 6, 3, 0, 0, 4, 5, 2, 0, 0, 0, 5, 4, 6};
        for (int round = 0; round < 160; ++round) {
            check(bo.choose_k(7) == 7 && !bo.blocked(), "healthy drafter stays at full K=7");
            bo.on_round(7, pattern[round % 16]);
        }
        check(bo.cooldowns() == 0 && bo.skipped_steps() == 0, "healthy drafter never enters cooldown");
    }

    // 2. Consecutive zero acceptance cools down cleanly to 0 and doubles cooldown on failed probes.
    {
        SpecAdaptiveBackoff bo;
        for (int i = 0; i < 4; ++i) {
            bo.on_round(4, 0);
            check(!bo.blocked() && bo.choose_k(4) == 4, "fewer than 5 zero rounds stays open");
        }
        bo.on_round(4, 0); // 5th consecutive 0-accept round -> cooldown 4
        check(bo.blocked() && bo.cool() == 4 && bo.choose_k(4) == 0, "5 zero rounds -> cooldown 4 (choose_k == 0)");
        for (int s = 0; s < 4; ++s) {
            check(bo.choose_k(4) == 0, "blocked during initial cooldown");
            bo.tick();
        }
        check(!bo.blocked() && bo.probing() && bo.choose_k(4) == 4, "periodic probe opens after 4 serial ticks");

        const int expected_cools[] = {8, 16, 32, 32};
        for (int exp_c : expected_cools) {
            bo.on_round(4, 0); // failed probe immediately re-enters doubled cooldown
            check(bo.blocked() && bo.cool() == exp_c && bo.choose_k(4) == 0,
                  "failed probe doubles cooldown to " + std::to_string(exp_c));
            for (int s = 0; s < exp_c; ++s) bo.tick();
            check(!bo.blocked() && bo.probing() && bo.choose_k(4) == 4, "probe opens after cooldown");
        }

        // Probe succeeds when acceptance returns (e.g. 2/4 = 50% >= 25%).
        bo.on_round(4, 2);
        check(!bo.blocked() && !bo.probing() && bo.recoveries() == 1 && bo.choose_k(4) == 4,
              "successful probe restores full K=4 immediately");
        // Verify cooldown schedule reset back to first_cool = 4.
        for (int i = 0; i < 5; ++i) bo.on_round(4, 0);
        check(bo.blocked() && bo.cool() == 4, "post-recovery failure restarts cooldown at first_cool=4");
    }

    // 3. Low non-zero acceptance (e.g. K=7 accepting 0,0,1,0,0,0,1,0 = 3.6%) also cools down to 0 and recovers on good probe.
    {
        SpecAdaptiveBackoff bo;
        const int low_accepts[] = {0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0};
        bool cooled = false;
        for (int a : low_accepts) {
            if (bo.blocked()) {
                cooled = true;
                break;
            }
            bo.on_round(7, a);
            if (bo.blocked()) {
                cooled = true;
                break;
            }
        }
        check(cooled && bo.cool() == 4 && bo.choose_k(7) == 0,
              "chronic low acceptance (<12% EMA) cools down cleanly to 0 even without 5 consecutive zeros");
        for (int s = 0; s < 4; ++s) bo.tick();
        check(bo.probing() && bo.choose_k(7) == 7, "probe opens after low-acceptance cooldown");

        // A still-weak 1/7 (14.3% < 25%) probe re-enters doubled cooldown (8).
        bo.on_round(7, 1);
        check(bo.blocked() && bo.cool() == 8 && bo.choose_k(7) == 0,
              "weak 1/7 probe re-enters doubled cooldown=8");
        for (int s = 0; s < 8; ++s) bo.tick();

        // A healthy 3/7 (42.9% >= 25%) probe recovers full K=7!
        bo.on_round(7, 3);
        check(!bo.blocked() && !bo.probing() && bo.recoveries() == 1 && bo.choose_k(7) == 7,
              "healthy 3/7 probe exits low-acceptance cooldown back to full K=7");
    }

    // 4. XE_SPEC_NO_BACKOFF=1 opt-out disables backoff for A/B benchmarking.
    {
        setenv("XE_SPEC_NO_BACKOFF", "1", 1);
        SpecAdaptiveBackoff bo_off;
        check(!bo_off.enabled(), "XE_SPEC_NO_BACKOFF=1 disables backoff");
        for (int i = 0; i < 32; ++i) {
            bo_off.on_round(7, 0);
            check(!bo_off.blocked() && bo_off.choose_k(7) == 7, "disabled backoff always returns full K");
        }
        unsetenv("XE_SPEC_NO_BACKOFF");
    }

    // 5. Break-even settings: ordinary text with long zero runs keeps drafting, a dead drafter still cools down.
    {
        SpecAdaptiveBackoff bo(break_even_backoff_config(15, 0.35));
        const int pattern[] = {1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 1, 0, 3, 0, 0, 0, 0, 0, 6, 1};
        for (int round = 0; round < 200; ++round) bo.on_round(15, pattern[round % 20]);
        check(bo.cooldowns() == 0, "0.7 accepted drafts per round stay above break-even");
        int rounds = 0;
        while (!bo.blocked() && rounds < 40) { bo.on_round(15, 0); ++rounds; }
        check(bo.blocked() && rounds <= 12, "a drafter without hits cools down");
        while (bo.blocked()) bo.tick();
        bo.on_round(15, 1);
        check(!bo.blocked() && bo.recoveries() == 1, "one accepted draft ends the cooldown");
    }

    if (g_failed == before) pass("SpecAdaptiveBackoff schedule (high-K, zero/low collapse, periodic probe recovery, env opt-out)");
}

// Deterministic mock recurrent target + drafter proving:
//   (a) Greedy speculative decode with SpecAdaptiveBackoff + clamp_spec_accepted_tokens matches serial greedy
//       with ndiff = 0 on both emitted tokens AND committed KV/recurrent/drafter state, even across regime
//       changes (high acceptance -> 0% entropy collapse -> probe recovery -> mid-burst EOS / max_tokens).
//   (b) Sampled Leviathan/Chen rejection sampling with history-only SpecAdaptiveBackoff has zero distribution bias.
struct MockRecurrentTarget {
    static constexpr int kVocab = 64;

    uint64_t state_hash = 0x123456789ABCDEF0ULL;
    std::vector<int> committed_tokens;

    static uint64_t step_hash(uint64_t h, int tok, int pos) {
        uint64_t x = h ^ (static_cast<uint64_t>(tok + 1) * 0x9E3779B97F4A7C15ULL) ^
                     (static_cast<uint64_t>(pos + 17) * 0xBF58476D1CE4E5B9ULL);
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        return x;
    }

    static int target_argmax_at(uint64_t h_after_input, int pos, int eos_at_pos) {
        if (pos == eos_at_pos) return kEosA;
        return 4 + static_cast<int>((h_after_input >> 12) % (kVocab - 4));
    }

    // M-invariant verify pass: computes next-token argmax for each row without committing state;
    // commit_verify(toks, n_commit) advances state_hash and committed_tokens over only the committed prefix.
    void verify_forward(const int* toks, int pos0, int m, int* out_argmax, int eos_at_pos) const {
        uint64_t h = state_hash;
        for (int i = 0; i < m; ++i) {
            h = step_hash(h, toks[i], pos0 + i);
            out_argmax[i] = target_argmax_at(h, pos0 + i, eos_at_pos);
        }
    }

    void commit_verify(const int* toks, int pos0, int n_commit) {
        for (int i = 0; i < n_commit; ++i) {
            state_hash = step_hash(state_hash, toks[i], pos0 + i);
            committed_tokens.push_back(toks[i]);
        }
    }
};

void test_ndiff_zero_and_stopping_rule_invariance() {
    const int before = g_failed;
    const std::set<int> eos{kEosA, kEosB};
    const std::vector<int> prompt = {5, 9, 14, 21, 33};

    for (int trial = 0; trial < 12; ++trial) {
        const int max_tokens = 90 + trial * 5;
        // Place EOS inside a high-acceptance burst on half the trials, and test exact max_tokens stop on the other half.
        const int eos_at_pos = (trial % 2 == 0) ? (static_cast<int>(prompt.size()) + 72 + trial) : -1;

        // Reference serial M=1 greedy run.
        MockRecurrentTarget serial_tgt;
        serial_tgt.commit_verify(prompt.data(), 0, (int)prompt.size() - 1);
        int s_pos = (int)prompt.size() - 1;
        int s_cur = prompt.back();
        int s_first = 0;
        serial_tgt.verify_forward(&s_cur, s_pos, 1, &s_first, eos_at_pos);
        serial_tgt.commit_verify(&s_cur, s_pos, 1);
        s_pos += 1;

        std::vector<int> serial_gen{s_first};
        bool s_eos = eos.count(s_first) > 0;
        s_cur = s_first;
        while (!s_eos && (int)serial_gen.size() < max_tokens) {
            int next_tok = 0;
            serial_tgt.verify_forward(&s_cur, s_pos, 1, &next_tok, eos_at_pos);
            serial_tgt.commit_verify(&s_cur, s_pos, 1);
            s_pos += 1;
            serial_gen.push_back(next_tok);
            s_eos = eos.count(next_tok) > 0;
            s_cur = next_tok;
        }

        // Speculative K=6 run with SpecAdaptiveBackoff + clamp_spec_accepted_tokens + drafter tap history.
        MockRecurrentTarget spec_tgt;
        std::vector<int> drafter_taps;
        spec_tgt.commit_verify(prompt.data(), 0, (int)prompt.size() - 1);
        drafter_taps.insert(drafter_taps.end(), prompt.begin(), prompt.end() - 1);
        int p_pos = (int)prompt.size() - 1;
        int p_cur = prompt.back();
        int p_first = 0;
        spec_tgt.verify_forward(&p_cur, p_pos, 1, &p_first, eos_at_pos);
        spec_tgt.commit_verify(&p_cur, p_pos, 1);
        drafter_taps.push_back(p_cur);
        p_pos += 1;

        std::vector<int> spec_gen{p_first};
        bool p_eos = eos.count(p_first) > 0;
        p_cur = p_first;
        SpecAdaptiveBackoff backoff;
        constexpr int kMaxK = 6;
        while (!p_eos && (int)spec_gen.size() < max_tokens) {
            const int rem = max_tokens - (int)spec_gen.size();
            // Deliberately do NOT pre-cap k_cap by rem - 1 on odd trials so clamp_spec_accepted_tokens
            // also exercises mid-burst max_tokens clamping!
            const int k_cap = (trial % 3 == 1) ? kMaxK : std::min(kMaxK, rem - 1);
            const bool blocked = (k_cap > 0 && backoff.blocked());
            const int k = blocked ? 0 : backoff.choose_k(k_cap);
            if (blocked) backoff.tick();

            // Regime schedule by position:
            //   pos < 25: oracle drafter (100% match, including tokens past EOS!)
            //   25 <= pos < 55: high-entropy mismatch regime (0% match -> triggers backoff + probes)
            //   pos >= 55: oracle drafter returns (probe at pos=60 recovers full K=6, then hits EOS/max_tokens mid-burst!)
            std::array<int, kMaxK + 1> v_toks{};
            std::array<int, kMaxK + 1> next_toks{};
            v_toks[0] = p_cur;
            if (k > 0) {
                uint64_t h_sim = spec_tgt.state_hash;
                for (int d = 0; d < k; ++d) {
                    h_sim = MockRecurrentTarget::step_hash(h_sim, v_toks[(size_t)d], p_pos + d);
                    const int oracle = MockRecurrentTarget::target_argmax_at(h_sim, p_pos + d, eos_at_pos);
                    const bool high_entropy = (p_pos >= 25 && p_pos < 55);
                    v_toks[(size_t)d + 1] = high_entropy ? ((oracle + 7) % MockRecurrentTarget::kVocab | 4) : oracle;
                }
            }
            spec_tgt.verify_forward(v_toks.data(), p_pos, 1 + k, next_toks.data(), eos_at_pos);
            int n_acc = 0;
            while (n_acc < k && next_toks[(size_t)n_acc] == v_toks[(size_t)n_acc + 1]) ++n_acc;
            int bonus = next_toks[(size_t)n_acc];

            const int raw_acc = n_acc;
            const int n_commit = clamp_spec_accepted_tokens(
                v_toks.data() + 1, n_acc, bonus, (int)spec_gen.size(), max_tokens, /*stop_on_eos=*/true, eos);
            if (k > 0) backoff.on_round(k, raw_acc);

            spec_tgt.commit_verify(v_toks.data(), p_pos, n_commit);
            for (int c = 0; c < n_commit; ++c) drafter_taps.push_back(v_toks[(size_t)c]);

            for (int d = 0; d < n_acc && !p_eos && (int)spec_gen.size() < max_tokens; ++d) {
                const int em = v_toks[(size_t)d + 1];
                spec_gen.push_back(em);
                if (eos.count(em) > 0) p_eos = true;
            }
            if (!p_eos && (int)spec_gen.size() < max_tokens) {
                spec_gen.push_back(bonus);
                if (eos.count(bonus) > 0) p_eos = true;
            }
            p_pos += n_commit;
            p_cur = bonus;
        }

        check(spec_gen == serial_gen, "trial " + std::to_string(trial) + ": emitted tokens match serial greedy (ndiff = 0)");
        check(spec_tgt.committed_tokens == serial_tgt.committed_tokens,
              "trial " + std::to_string(trial) + ": committed KV/prefix tokens match serial greedy (zero over-commit)");
        check(spec_tgt.state_hash == serial_tgt.state_hash,
              "trial " + std::to_string(trial) + ": recurrent state hash matches serial greedy bit-for-bit");
        check(drafter_taps == serial_tgt.committed_tokens,
              "trial " + std::to_string(trial) + ": drafter ingested taps match committed target tokens 1:1");
        check(backoff.cooldowns() >= 1 && backoff.recoveries() >= 1 && backoff.skipped_steps() > 0,
              "trial " + std::to_string(trial) + ": backoff cooled down during entropy spike and recovered via probe");
    }

    // Sampled stopping-rule unbiasedness check:
    // Fixed 4-token target distribution p and mismatched draft distribution q; history-only SpecAdaptiveBackoff
    // switches K_t between K=3 (Leviathan/Chen rejection sampling) and K=0 (direct draw from p).
    // Every emitted token's empirical marginal must equal p!
    {
        constexpr std::array<double, 4> p = {0.45, 0.30, 0.15, 0.10};
        constexpr std::array<double, 4> q = {0.10, 0.20, 0.30, 0.40}; // deliberately inverted draft law
        std::mt19937_64 rng(0xC0FFEE2026ULL);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        auto draw = [&](const std::array<double, 4>& dist) {
            const double u = uni(rng);
            double cdf = 0.0;
            for (int i = 0; i < 3; ++i) {
                cdf += dist[(size_t)i];
                if (u < cdf) return i;
            }
            return 3;
        };

        SpecAdaptiveBackoff bo;
        std::array<long long, 4> counts{};
        long long total = 0;
        constexpr long long kTargetTokens = 40000;
        while (total < kTargetTokens) {
            const bool blocked = bo.blocked();
            const int k = blocked ? 0 : bo.choose_k(3);
            if (blocked) bo.tick();

            if (k == 0) {
                counts[(size_t)draw(p)] += 1;
                ++total;
                continue;
            }
            int drafts[3];
            for (int d = 0; d < k; ++d) drafts[d] = draw(q);
            int acc = 0;
            int bonus = -1;
            for (int d = 0; d < k; ++d) {
                const int x = drafts[d];
                const double accept_prob = std::min(1.0, p[(size_t)x] / q[(size_t)x]);
                if (uni(rng) < accept_prob) {
                    ++acc;
                } else {
                    // Residual distribution norm(max(0, p - q)).
                    std::array<double, 4> res{};
                    double sum = 0.0;
                    for (int v = 0; v < 4; ++v) {
                        res[(size_t)v] = std::max(0.0, p[(size_t)v] - q[(size_t)v]);
                        sum += res[(size_t)v];
                    }
                    for (int v = 0; v < 4; ++v) res[(size_t)v] /= sum;
                    bonus = draw(res);
                    break;
                }
            }
            if (bonus < 0) bonus = draw(p);
            bo.on_round(k, acc);
            for (int d = 0; d < acc && total < kTargetTokens; ++d) {
                counts[(size_t)drafts[d]] += 1;
                ++total;
            }
            if (total < kTargetTokens) {
                counts[(size_t)bonus] += 1;
                ++total;
            }
        }

        double tv = 0.0;
        for (int v = 0; v < 4; ++v) {
            const double emp = static_cast<double>(counts[(size_t)v]) / static_cast<double>(total);
            tv += 0.5 * std::abs(emp - p[(size_t)v]);
        }
        check(tv < 0.012, "sampled stopping-rule total variation distance vs exact target p < 0.012 (got " +
                          std::to_string(tv) + ")");
    }

    if (g_failed == before) pass("ndiff = 0 greedy state parity & zero-bias sampled stopping-rule invariance");
}

void test_dflash_breakeven_backoff() {
    const int before = g_failed;
    unsetenv("XE_SPEC_BACKOFF_LEGACY");
    // Reproduce the Slot #7B LFM3-1.7B + DFlash-2 trace shape: 410 steps, K=15, 14.6% per-draft acceptance.
    auto run = [&](SpecAdaptiveBackoff bo) {
        std::mt19937 g(0x5eed);
        std::binomial_distribution<int> bin(15, 0.146);
        int drafted_rounds = 0, blocked_steps = 0, accepted = 0;
        for (int step = 0; step < 410; ++step) {
            const int k_cap = 15;
            const bool blocked = bo.blocked();
            const int k = blocked ? 0 : bo.choose_k(k_cap);
            if (blocked) { bo.tick(); ++blocked_steps; }
            if (k > 0) {
                const int acc = bin(g);
                ++drafted_rounds;
                accepted += acc;
                bo.on_round(k, acc);
            }
        }
        return std::array<int, 3>{drafted_rounds, blocked_steps, accepted};
    };
    const auto legacy = run(SpecAdaptiveBackoff());
    const auto fixed = run(speculative_dflash_backoff(15, 0.35));
    check(legacy[0] < 100 && legacy[1] > 300,
          "legacy fixed backoff blocks most rounds at 14.6% acceptance (drafted=" + std::to_string(legacy[0]) +
              ", blocked=" + std::to_string(legacy[1]) + ")");
    check(fixed[0] > 400 && fixed[1] < 10,
          "break-even backoff keeps the profitable drafter active (drafted=" + std::to_string(fixed[0]) +
              ", blocked=" + std::to_string(fixed[1]) + ")");
    check(fixed[2] > legacy[2] * 2,
          "break-even backoff accepts substantially more drafts (legacy=" + std::to_string(legacy[2]) +
              ", fixed=" + std::to_string(fixed[2]) + ")");
    setenv("XE_SPEC_BACKOFF_LEGACY", "1", 1);
    const auto rolled = run(speculative_dflash_backoff(15, 0.35));
    unsetenv("XE_SPEC_BACKOFF_LEGACY");
    check(rolled == legacy, "XE_SPEC_BACKOFF_LEGACY=1 restores the old fixed backoff");
    if (g_failed == before) pass("DFlash break-even backoff keeps low-acceptance K=15 drafters active (legacy rollback)");
}

} // namespace

int main() {
    test_clamp_spec_accepted_tokens();
    test_backoff_high_low_probe_and_env();
    test_ndiff_zero_and_stopping_rule_invariance();
    test_dflash_breakeven_backoff();
    if (g_failed != 0) {
        std::fprintf(stderr, "test_spec_adaptive_backoff_cpu: %d failure(s)\n", g_failed);
        return 1;
    }
    std::printf("test_spec_adaptive_backoff_cpu: all %d suite(s) passed\n", g_passed);
    return 0;
}
