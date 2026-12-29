// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the sampler and the DFlash-2 adaptive-K policy (header-only code, no Level Zero).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_wave3_cpu.cpp -o /tmp/test_wave3_cpu && /tmp/test_wave3_cpu
//
// 1. sample_small_logits: denormal / NaN / tiny temperature, T = 0, T = 1, ties (bug B1 of the drafting audit).
// 2. Qwen4VerifyCost (online verify-time curve) and Qwen4AdaptiveK (rate within 2% of the best fixed k, TP=2 keeps
//    k = 7 on code, recovers from a wrong curve), and the verify command lists it makes the target record.
// 3. Exactness: a Markov target verified chain-wise, as run_qwen4_dflash2_session does. Sampled output must follow
//    the target law for every policy that is a stopping rule; the rule that peeks at each draft's own q (negative
//    control) must be caught. Greedy output must equal serial greedy for every policy.
#include "qwen4_adaptive_k.hpp"
#include "qwen4_topk_merge.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}
static bool one_hot(const float* p, int n, int at) {
    for (int i = 0; i < n; ++i) if (p[i] != (i == at ? 1.0f : 0.0f)) return false;
    return true;
}

static void test_sample_small_logits() {
    Sampler s(7);
    const int n = 16;
    float sc[n], pr[n];
    for (int i = 0; i < n; ++i) sc[i] = -0.25f * (float)((i * 7) % n); // best at index 0 (score 0)
    sc[5] = 1.5f;                                                        // unique best: index 5

    for (float t : {1e-40f, 1e-39f, 1e-7f, std::numeric_limits<float>::quiet_NaN(), 0.0f, -1.0f}) {
        int c = s.sample_small_logits(sc, n, t, pr);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "T=%g draws the argmax with a one-hot q", (double)t);
        check(c == 5 && one_hot(pr, n, 5), buf);
    }

    // T = 1: a proper law, and draws follow it.
    s.sample_small_logits(sc, n, 1.0f, pr);
    double sum = 0.0;
    bool finite = true;
    for (int i = 0; i < n; ++i) { sum += pr[i]; finite = finite && std::isfinite(pr[i]) && pr[i] > 0.0f; }
    check(finite && std::fabs(sum - 1.0) < 1e-6, "T=1 q is finite, positive and sums to 1");
    std::vector<double> cnt(n, 0.0);
    const int draws = 400000;
    for (int k = 0; k < draws; ++k) cnt[s.sample_small_logits(sc, n, 1.0f, pr)] += 1.0;
    double chi2 = 0.0;
    for (int i = 0; i < n; ++i) { const double e = draws * pr[i]; chi2 += (cnt[i] - e) * (cnt[i] - e) / e; }
    check(chi2 / (n - 1) < 2.0, "T=1 draws follow q (chi2/df=" + std::to_string(chi2 / (n - 1)) + ")");

    // Ties: greedy branches take the lowest index; T = 1 splits the mass evenly.
    float tie[4] = {0.5f, 2.0f, 2.0f, -1.0f};
    check(s.sample_small_logits(tie, 4, 0.0f, pr) == 1 && one_hot(pr, 4, 1), "tie, T=0: lowest index");
    check(s.sample_small_logits(tie, 4, 1e-40f, pr) == 1 && one_hot(pr, 4, 1), "tie, T=1e-40: lowest index");
    s.sample_small_logits(tie, 4, 1.0f, pr);
    check(pr[1] == pr[2] && pr[1] > pr[0], "tie, T=1: equal q for tied candidates");

    // Non-finite scores never get mass and are never drawn.
    float bad[4] = {std::numeric_limits<float>::quiet_NaN(), 0.0f, std::numeric_limits<float>::infinity(), -0.5f};
    bool never = true;
    for (int k = 0; k < 20000; ++k) {
        int c = s.sample_small_logits(bad, 4, 1.0f, pr);
        never = never && c != 0 && c != 2 && pr[0] == 0.0f && pr[2] == 0.0f;
    }
    check(never, "NaN / inf scores: q = 0, never drawn");

    // Audit outcome (ii): T=1e-40 used to emit the drafter's worst candidate. Speculative must match serial.
    float tv[64]; int ti[64];
    for (int i = 0; i < 64; ++i) { tv[i] = 3.0f - 0.1f * (float)i; ti[i] = 100 + i; }
    SamplingParams sp; sp.temperature = 1e-40f; sp.top_k = 20;
    float dsc[n]; int qid[n];
    for (int i = 0; i < n; ++i) { dsc[i] = -0.3f * (float)i; qid[i] = 100 + i; } // drafter best = target argmax
    int same = 0;
    for (int k = 0; k < 1000; ++k) {
        const int c = s.sample_small_logits(dsc, n, sp.temperature, pr);
        int repl = -1;
        const bool acc = s.verify_draft_token_dist_topk(tv, ti, 64, qid[c], qid, pr, n, sp, repl);
        same += ((acc ? qid[c] : repl) == s.sample_from_topk(tv, ti, 64, sp)) ? 1 : 0;
    }
    check(same == 1000, "T=1e-40 speculative emits what serial emits (" + std::to_string(same) + "/1000)");
}

// A machine: verify wall ms for M = 2..8 rows (index M - 2) and the fixed per-step part.
struct Machine { double ver[7]; double fixed; };
static const Machine kTp2 = {{8.55, 8.82, 9.10, 9.37, 9.64, 9.91, 10.18}, 1.5};  // 2x B70, flat
static const Machine kOne = {{9.20, 10.00, 10.85, 11.70, 12.55, 13.40, 14.25}, 1.7};
static const Machine kOldTp = {{7.6, 8.4, 9.8, 11.8, 13.4, 14.8, 16.2}, 2.0};     // the curve v0.10.0 shipped for TP

// Teaches a cost model a machine: n samples of every M.
static void feed(Qwen4VerifyCost& c, const Machine& m, int n) {
    for (int i = 0; i < n; ++i)
        for (int rows = 2; rows <= 8; ++rows) c.observe(rows, m.ver[rows - 2], m.fixed);
}

// Closed loop on a machine: depth d accepts with probability acc[d] and conf[d] = acc[d]; each step's timing
// (with +-3% noise) goes back into the cost model. Counts k and tokens over the steps after `skip`.
struct LoopResult {
    long hist[8] = {0};
    long n = 0;
    double rate = 0.0;       // tokens per ms of the policy
    double best_fixed = 0.0; // tokens per ms of the best constant k on the same drafts
};
static LoopResult run_loop(const double* acc, const Machine& m, Qwen4VerifyCost cost, int steps, int skip, uint64_t seed) {
    Qwen4AdaptiveK pol;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0), jitter(0.97, 1.03);
    float conf[7];
    for (int d = 0; d < 7; ++d) conf[d] = (float)acc[d];
    LoopResult r;
    double tok = 0, ms = 0, tok_f[8] = {0}, ms_f[8] = {0};
    for (int t = 0; t < steps; ++t) {
        const int k = pol.choose(conf, 7, cost);
        int depth_ok = 0; // how many drafts the target would accept in a row this step
        while (depth_ok < 7 && u(rng) < acc[depth_ok]) ++depth_ok;
        const int n_acc = std::min(depth_ok, k);
        pol.observe(k, n_acc);
        cost.observe(k + 1, m.ver[k - 1] * jitter(rng), m.fixed * jitter(rng));
        if (t < skip) continue;
        r.hist[k]++; r.n++;
        tok += 1 + n_acc; ms += m.fixed + m.ver[k - 1];
        for (int f = 1; f <= 7; ++f) { tok_f[f] += 1 + std::min(depth_ok, f); ms_f[f] += m.fixed + m.ver[f - 1]; }
    }
    r.rate = tok / ms;
    for (int f = 1; f <= 7; ++f) r.best_fixed = std::max(r.best_fixed, tok_f[f] / ms_f[f]);
    return r;
}

static std::string hist_str(const LoopResult& r) {
    std::string s = "k1..7 =";
    for (int k = 1; k <= 7; ++k) s += " " + std::to_string(r.hist[k]);
    return s;
}

static bool non_decreasing(const Qwen4VerifyCost& c) {
    for (int m = 2; m <= 8; ++m) {
        if (!(c.ver_ms(m) > 0.0) || !std::isfinite(c.ver_ms(m))) return false;
        if (m > 2 && c.ver_ms(m) < c.ver_ms(m - 1) - 1e-12) return false;
    }
    return true;
}

static void test_verify_cost() {
    {
        const Qwen4VerifyCost tp(2), one(1);
        check(tp.ver_ms(8) < 10.5 && tp.ver_ms(8) - tp.ver_ms(4) < 1.5 && non_decreasing(tp), "TP=2 prior is flat");
        check(one.ver_ms(8) - one.ver_ms(4) > 2.5 && non_decreasing(one), "1x prior is steeper than TP=2");
        check(Qwen4VerifyCost(4).ver_ms(8) == tp.ver_ms(8), "TP>2 starts from the TP=2 prior");
    }
    {
        Qwen4VerifyCost c(2);
        c.observe(8, 92.0, 40.0); // cold first step
        check(c.ver_ms(8) == Qwen4VerifyCost(2).ver_ms(8) && c.fixed_ms() == 1.5, "one cold sample changes nothing");
        c.observe(8, 10.0, 1.4);
        c.observe(8, 10.2, 1.6);
        check(c.ver_ms(8) == 10.2 && c.fixed_ms() == 1.6, "median of the first three drops the cold sample (m8=" +
                                                              std::to_string(c.ver_ms(8)) + ")");
        c.observe(8, 60.0, 30.0);
        check(c.ver_ms(8) < 10.3 && c.fixed_ms() < 1.7, "a later single spike is dropped too");
        for (double bad : {0.0, -3.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
            c.observe(8, bad, bad);
        }
        c.observe(1, 5.0, 1.5);
        c.observe(9, 5.0, 1.5);
        check(non_decreasing(c) && c.samples(8) == 4, "non-finite, non-positive and out-of-range samples are ignored");
    }
    {
        // A card 2.2x slower, seen only at M = 8: every other M scales with it, the shape stays.
        Qwen4VerifyCost c(1);
        for (int i = 0; i < 3; ++i) c.observe(8, 2.2 * 14.25, 3.7);
        const double ratio = c.ver_ms(4) / c.ver_ms(8);
        check(std::fabs(ratio - 10.85 / 14.25) < 1e-9, "uniform slowdown keeps the prior's shape");
    }
    {
        // Two measured M: the ones between are interpolated.
        Qwen4VerifyCost c(1);
        for (int i = 0; i < 3; ++i) { c.observe(4, 9.0, 1.5); c.observe(8, 11.0, 1.5); }
        check(c.ver_ms(6) == 10.0 && non_decreasing(c), "unmeasured M between two measured ones is interpolated");
    }
    {
        Qwen4VerifyCost c(2);
        std::mt19937_64 rng(99);
        std::uniform_int_distribution<int> rows(2, 8);
        std::uniform_real_distribution<double> ms(1.0, 40.0);
        bool mono = true;
        for (int i = 0; i < 20000; ++i) {
            c.observe(rows(rng), ms(rng), ms(rng));
            mono = mono && non_decreasing(c);
        }
        check(mono, "20000 random samples never invert ver_ms(M)");
    }
}

static void test_adaptive_k() {
    {
        Qwen4AdaptiveK pol;
        const Qwen4VerifyCost cost(1);
        const float low[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        for (int t = 0; t < Qwen4AdaptiveK::kWarmupSteps; ++t) check(pol.choose(low, 5, cost) == 5, "warm-up step verifies every draft");
        for (int d = 0; d < 50; ++d) pol.observe(1, 0);
        int at64 = 0, at128 = 0, others = 0;
        for (int t = Qwen4AdaptiveK::kWarmupSteps; t <= 2 * Qwen4AdaptiveK::kProbePeriod; ++t) {
            const int k = pol.choose(low, 7, cost);
            if (t == Qwen4AdaptiveK::kProbePeriod) at64 = k;
            else if (t == 2 * Qwen4AdaptiveK::kProbePeriod) at128 = k;
            else others = std::max(others, k);
        }
        check(at64 == 7 && at128 == 3 && others == 1, "probes at steps 64 and 128 verify all and half of the drafts");
        check(pol.choose(low, 3, cost) <= 3, "k never exceeds k_cap");
    }

    // The failure of 2026-12-08: 2x B70, accept rates as logged (ts_tp2_dflash.log). The shipped TP curve
    // picks k = 3; the measured one keeps k = 7.
    {
        const float logged[7] = {0.82f, 0.90f, 0.68f, 0.62f, 0.78f, 0.78f, 0.78f};
        auto settled_k = [&](const Qwen4VerifyCost& cost) {
            Qwen4AdaptiveK pol;
            int k = 0;
            for (int t = 0; t <= Qwen4AdaptiveK::kWarmupSteps; ++t) k = pol.choose(logged, 7, cost);
            return k;
        };
        Qwen4VerifyCost old(2);
        feed(old, kOldTp, 3);
        const int k_old = settled_k(old), k_new = settled_k(Qwen4VerifyCost(2));
        check(k_old == 3, "logged state, old TP curve: k = 3 (got " + std::to_string(k_old) + ")");
        check(k_new == 7, "logged state, TP=2 prior: k = 7 (got " + std::to_string(k_new) + ")");
    }

    const double code80[7] = {0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80};
    const double code85[7] = {0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85};
    const double prose[7]  = {0.58, 0.55, 0.45, 0.40, 0.35, 0.30, 0.25};
    const double dull[7]   = {0.30, 0.20, 0.15, 0.10, 0.10, 0.10, 0.10};
    const double* profiles[4] = {code80, code85, prose, dull};
    const char* names[4] = {"code .80", "code .85", "prose", "low-accept"};
    for (int tp = 0; tp < 2; ++tp) {
        const Machine& m = tp ? kTp2 : kOne;
        for (int i = 0; i < 4; ++i) {
            const LoopResult r = run_loop(profiles[i], m, Qwen4VerifyCost(tp ? 2 : 1), 20000, 200, 11 + i);
            char buf[220];
            std::snprintf(buf, sizeof(buf), "%s %s: %.4f tok/ms vs best fixed k %.4f; %s", tp ? "TP=2" : "1x",
                          names[i], r.rate, r.best_fixed, hist_str(r).c_str());
            check(r.rate >= 0.98 * r.best_fixed, buf);
        }
        // On 1x k = 5, 6 and 7 are within 0.3% of each other at 80% acceptance; on TP=2 the flat curve wants 7.
        const LoopResult code = run_loop(code80, m, Qwen4VerifyCost(tp ? 2 : 1), 20000, 200, 5);
        const LoopResult low = run_loop(dull, m, Qwen4VerifyCost(tp ? 2 : 1), 20000, 200, 6);
        const long long_k = tp ? code.hist[7] : code.hist[5] + code.hist[6] + code.hist[7];
        check(long_k > 0.95 * code.n, std::string(tp ? "TP=2 code keeps k = 7: " : "1x code keeps k >= 5: ") + hist_str(code));
        check(low.hist[1] + low.hist[2] > 0.95 * low.n, std::string(tp ? "TP=2" : "1x") + " low accept rate drops k: " + hist_str(low));
    }

    // Online recovery: a model taught the old curve runs on the flat machine. The probe steps and the visited
    // bins must walk it back to k = 7.
    {
        Qwen4VerifyCost wrong(2);
        feed(wrong, kOldTp, 3);
        const LoopResult r = run_loop(code80, kTp2, wrong, 4000, 2000, 21);
        check(r.hist[7] > 0.95 * r.n, "wrong curve recovers to k = 7 from live timings: " + hist_str(r));
    }
    // And the other way: a flat prior on a steep machine learns to verify less.
    {
        const Machine steep = {{9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0}, 1.5};
        const LoopResult r = run_loop(code80, steep, Qwen4VerifyCost(2), 8000, 4000, 22);
        check(r.hist[7] < 0.05 * r.n && r.rate >= 0.97 * r.best_fixed,
              "flat prior on a steep machine shortens k: " + hist_str(r));
    }
}

// TP top-64: merging the ranks' sorted lists must equal a full sort of their union, ties and -inf included.
// The target records the verify list of a size on its first use and nothing is recorded to begin with (a run
// past position 8192, where startup records no list). Counts the lists and adds their cost to the run.
struct ColdResult {
    int lists = 0;
    long hist[8] = {0};
    double ms = 0.0, tokens = 0.0;
    double best_fixed = 0.0; // tokens per ms of the best constant k, which records one list
};
static ColdResult run_cold(const double* acc, const Machine& m, int tp, int steps, uint64_t seed) {
    Qwen4VerifyCost cost(tp ? 2 : 1);
    Qwen4AdaptiveK pol;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    float conf[7];
    for (int d = 0; d < 7; ++d) conf[d] = (float)acc[d];
    ColdResult r;
    unsigned recorded = 0;
    double tok_f[8] = {0};
    for (int t = 0; t < steps; ++t) {
        cost.note_submit();
        cost.note_finish(recorded);
        const int k = pol.choose(conf, 7, cost);
        int depth_ok = 0;
        while (depth_ok < 7 && u(rng) < acc[depth_ok]) ++depth_ok;
        const int n_acc = std::min(depth_ok, k);
        pol.observe(k, n_acc);
        const bool cold = !((recorded >> k) & 1u);
        if (cold) { recorded |= 1u << k; ++r.lists; r.ms += Qwen4VerifyCost::kRecordMs; }
        else cost.observe(k + 1, m.ver[k - 1], m.fixed); // as the CLI loop: a recording step is no sample
        r.hist[k]++;
        r.ms += m.fixed + m.ver[k - 1];
        r.tokens += 1 + n_acc;
        for (int f = 1; f <= 7; ++f) tok_f[f] += 1 + std::min(depth_ok, f);
    }
    for (int f = 1; f <= 7; ++f)
        r.best_fixed = std::max(r.best_fixed, tok_f[f] / (steps * (m.fixed + m.ver[f - 1]) + Qwen4VerifyCost::kRecordMs));
    return r;
}

static void test_recorded_lists() {
    {
        Qwen4VerifyCost c(2);
        c.note_submit(); c.note_finish(~0u);
        const bool one = c.drafting_slots() == 1;
        c.note_submit(); c.note_submit(); c.note_finish(~0u);
        const bool two = c.drafting_slots() == 2;
        c.note_finish(0x80u); // second slot of the same round
        const bool still_two = c.drafting_slots() == 2 && c.recorded() == 0x80u;
        c.note_submit(); c.note_finish(~0u);
        check(one && two && still_two && c.drafting_slots() == 1, "drafting slots are counted per round");

        const float low[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        Qwen4AdaptiveK pol;
        c.note_submit(); c.note_submit(); c.note_finish(~0u);
        bool all_cap = true;
        for (int t = 0; t < 200; ++t) { all_cap &= pol.choose(low, 7, c) == 7; pol.observe(7, 0); }
        check(all_cap, "two drafting slots always verify k_cap (one list per row mix)");
        c.note_submit(); c.note_finish(~0u);
        check(pol.choose(low, 7, c) == 1, "back to one slot, the policy shortens k again");
    }
    {   // Only recorded sizes, plus the set, plus k_cap.
        const float low[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        Qwen4VerifyCost c(2);
        c.note_submit(); c.note_finish(1u << 5);
        Qwen4AdaptiveK pol;
        for (int t = 0; t < 20; ++t) pol.observe(7, 0); // history: the first draft always misses
        for (int t = 0; t < Qwen4AdaptiveK::kWarmupSteps; ++t) pol.choose(low, 7, c);
        check(pol.choose(low, 7, c) == 5, "an unrecorded size waits while a recorded one serves");
        int first_cheaper = 0;
        for (int t = 1; t < 200 && !first_cheaper; ++t) if (pol.choose(low, 7, c) < 5) first_cheaper = t;
        check(first_cheaper > 10, "it is bought once the missed savings reach the record cost (after " +
              std::to_string(first_cheaper) + " steps)");
        c.note_submit(); c.note_finish(0);
        check(pol.choose(low, 7, c) == 1, "with nothing recorded the best size is recorded at once");
    }
    // The live 2x B70 case: 56 steps of high-acceptance code.
    const double code85[7] = {0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85};
    const double mixed[7]  = {0.82, 0.90, 0.68, 0.62, 0.78, 0.78, 0.78};
    const double prose[7]  = {0.58, 0.55, 0.45, 0.40, 0.35, 0.30, 0.25};
    const double dull[7]   = {0.30, 0.20, 0.15, 0.10, 0.10, 0.10, 0.10};
    const double* profiles[4] = {code85, mixed, prose, dull};
    const char* names[4] = {"code .85", "logged mix", "prose", "low-accept"};
    for (int tp = 0; tp < 2; ++tp) {
        const Machine& m = tp ? kTp2 : kOne;
        for (int i = 0; i < 4; ++i) {
            for (int steps : {56, 4000}) {
                const ColdResult r = run_cold(profiles[i], m, tp, steps, 31 + i);
                const double rate = r.tokens / r.ms;
                // High acceptance must cost nothing; a short run elsewhere buys at most two more lists.
                const bool lists_ok = steps > 56 ? r.lists <= 5 : (i < 2 ? r.lists == 1 : r.lists <= 3);
                char buf[220];
                std::snprintf(buf, sizeof(buf), "%s %s %d steps: %d list(s), %.4f tok/ms vs best fixed k %.4f",
                              tp ? "TP=2" : "1x", names[i], steps, r.lists, rate, r.best_fixed);
                check(lists_ok && (steps == 56 || rate >= 0.98 * r.best_fixed), buf);
            }
        }
    }
}

static void test_merge_topk64() {
    std::mt19937_64 rng(5);
    std::uniform_int_distribution<int> level(0, 40); // few distinct values: many ties, within and across ranks
    bool same = true;
    for (int trial = 0; trial < 200; ++trial) {
        const int ranks = 2 + trial % 3, rows = 1 + trial % 8, shard = 1000;
        std::vector<std::vector<float>> val(ranks);
        std::vector<std::vector<int>> idx(ranks);
        std::vector<Topk64Shard> shards;
        std::vector<std::vector<std::pair<float, int>>> all(rows);
        auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        };
        for (int r = 0; r < ranks; ++r) {
            val[r].assign((size_t)rows * 64, -std::numeric_limits<float>::infinity());
            idx[r].assign((size_t)rows * 64, 0);
            for (int m = 0; m < rows; ++m) {
                std::vector<std::pair<float, int>> local;
                const int finite = (trial % 7 == 0) ? 20 : shard; // short lists end in the kernel's (-inf, 0) fillers
                for (int i = 0; i < finite; ++i) local.emplace_back((float)level(rng) * 0.25f, i);
                std::sort(local.begin(), local.end(), better);
                for (int k = 0; k < 64 && k < (int)local.size(); ++k) {
                    val[r][(size_t)m * 64 + k] = local[k].first;
                    idx[r][(size_t)m * 64 + k] = local[k].second;
                }
                for (int k = 0; k < 64; ++k) all[m].emplace_back(val[r][(size_t)m * 64 + k], idx[r][(size_t)m * 64 + k] + r * shard);
            }
            shards.push_back({val[r].data(), idx[r].data(), r * shard});
        }
        std::vector<float> out_val((size_t)rows * 64);
        std::vector<int> out_idx((size_t)rows * 64), next(rows);
        merge_topk64(shards, rows, out_val.data(), out_idx.data(), next.data());
        for (int m = 0; m < rows; ++m) {
            std::sort(all[m].begin(), all[m].end(), better);
            same = same && next[m] == all[m][0].second;
            for (int k = 0; k < 64; ++k) {
                same = same && out_val[(size_t)m * 64 + k] == all[m][k].first && out_idx[(size_t)m * 64 + k] == all[m][k].second;
            }
        }
    }
    check(same, "TP top-64 merge equals a full sort of the ranks' union (200 random cases, 2..4 ranks)");
}

// ---- Exactness: chain verification against a Markov target -------------------------------------------------------
static const int V = 16, KC = 7;
struct World { std::vector<float> lp, lq; std::vector<double> P; };
static World make_world(uint64_t seed) {
    std::mt19937_64 r(seed);
    std::normal_distribution<double> n01(0.0, 1.0);
    World w; w.lp.resize(V * V); w.lq.resize(V * V); w.P.resize(V * V);
    for (int i = 0; i < V * V; ++i) { w.lp[i] = (float)(1.6 * n01(r)); w.lq[i] = (float)(0.8 * w.lp[i] + 1.2 * n01(r)); }
    for (int a = 0; a < V; ++a) {
        float mx = -1e30f; double z = 0;
        for (int b = 0; b < V; ++b) mx = std::max(mx, w.lp[a * V + b]);
        for (int b = 0; b < V; ++b) { w.P[a * V + b] = std::exp((double)(w.lp[a * V + b] - mx)); z += w.P[a * V + b]; }
        for (int b = 0; b < V; ++b) w.P[a * V + b] /= z;
    }
    return w;
}
// Negative control: argmax of score(k) over all k with p_hat from each draft's own q (looks at the draw it tests).
static int peeking_k(const float* q_chosen) {
    const double ver[9] = {0, 6.9, 8.2, 9.1, 9.8, 10.3, 10.8, 11.3, 11.7};
    double reach = 1, e = 1, best = -1; int bk = 1;
    for (int j = 0; j < KC; ++j) {
        reach *= std::clamp(0.55 * 0.55 + 0.45 * q_chosen[j], 0.05, 0.98); e += reach;
        const double s = e / (2.0 + ver[j + 2]);
        if (s > best) { best = s; bk = j + 1; }
    }
    return bk;
}
// policy: 0 fixed k = 7, 1 Qwen4AdaptiveK, 2 peeking control, 3 Qwen4AdaptiveK while the recorded lists are
// dropped every 500 steps (a new depth bucket), so most choices go through the cold-list gate. Returns bigram chi2/df vs the target law
// (sampled), or the number of tokens that differ from serial greedy (greedy).
// 4 and 5 exercise the prefix-rank policy with warm and cold lists respectively.
static double run_chain(const World& w, int policy, bool greedy, long N, uint64_t seed) {
    SamplingParams sp; sp.temperature = greedy ? 0.0f : 1.0f; sp.top_p = 1.0f; sp.top_k = 0; sp.seed = seed;
    Sampler s(seed);
    Qwen4AdaptiveK pol;
    Qwen4VerifyCost cost(1);
    unsigned recorded = 0;
    long step = 0;
    std::vector<int> ids(V); for (int i = 0; i < V; ++i) ids[i] = i;
    std::vector<double> cnt(V * V, 0.0), row_n(V, 0.0);
    std::vector<float> q((size_t)KC * V);
    int q_ids[KC * V];
    for (int j = 0; j < KC * V; ++j) q_ids[j] = j % V;
    const bool ranked = policy == 4 || policy == 5;
    float conf[KC], q_chosen[KC]; int x[KC];
    long made = 0, diff = 0; int cur = 0, serial = 0;
    auto emit = [&](int t) {
        cnt[cur * V + t] += 1; row_n[cur] += 1; cur = t; ++made;
        if (greedy) { serial = s.sample_one(&w.lp[serial * V], V, sp); diff += (t != serial); }
    };
    while (made < N) {
        int prev = cur;
        for (int d = 0; d < KC; ++d) {
            const float* row = &w.lq[prev * V];
            conf[d] = top_prob_t1(row, V);
            x[d] = s.sample_small_logits(row, V, sp.temperature, &q[(size_t)d * V]);
            q_chosen[d] = greedy ? conf[d] : q[(size_t)d * V + x[d]];
            prev = x[d];
        }
        if (policy == 3 || policy == 5) {
            if (step++ % 500 == 0) recorded = 0;
            cost.note_submit();
            cost.note_finish(recorded);
        }
        const bool adaptive = policy == 1 || policy == 3 || ranked;
        const xe2::Qwen4DraftRanks prefix{q_ids, q.data(), x};
        const int k = policy == 0 ? KC : adaptive ? pol.choose(conf, KC, cost, ranked ? &prefix : nullptr)
                                                  : peeking_k(q_chosen);
        recorded |= 1u << k;
        int n_acc = 0, repl = -1, vprev = cur; bool rej = false;
        for (int d = 0; d < k; ++d) {
            int rp = -1;
            if (s.verify_draft_token_dist(&w.lp[vprev * V], V, x[d], ids.data(), &q[(size_t)d * V], V, sp, rp)) {
                ++n_acc; vprev = x[d];
            } else { rej = true; repl = rp; break; }
        }
        for (int d = 0; d < n_acc && made < N; ++d) emit(x[d]);
        if (made < N) emit(rej ? repl : s.sample_one(&w.lp[vprev * V], V, sp));
        if (ranked) pol.observe_rate(k, n_acc, cost);
        if (adaptive) pol.observe(k, n_acc);
    }
    if (greedy) return (double)diff;
    double chi2 = 0; int df = 0;
    for (int a = 0; a < V; ++a) {
        if (row_n[a] <= 0) continue;
        for (int b = 0; b < V; ++b) {
            const double e = row_n[a] * w.P[a * V + b];
            if (e >= 5) { chi2 += (cnt[a * V + b] - e) * (cnt[a * V + b] - e) / e; ++df; }
        }
        --df;
    }
    return chi2 / df;
}

static void test_ranked_stopping_rule() {
    // At depth d the decision to verify draft d must be independent of that draw
    // and all later rows. Check every boundary, including the cold list gate.
    std::mt19937 rng(217);
    int ids[KC * V], x[KC];
    float q[KC * V], conf[KC];
    for (int i = 0; i < KC * V; ++i) {
        ids[i] = 100 + i;
        q[i] = (float)(V - i % V) / (V * (V + 1) / 2);
    }
    const xe2::Qwen4DraftRanks prefix{ids, q, x};
    Qwen4AdaptiveK pol;
    Qwen4VerifyCost cost(1);
    bool stopped = false, continued = false, saw_effect = false;
    bool bounded = true, causal = true, final_independent = true;
    for (int round = 0; round < 5000; ++round) {
        const int cap = 1 + (int)(rng() % KC);
        cost.note_submit();
        cost.note_finish(round % 3 == 0 ? (1u << cap) : ~0u);
        for (int i = 0; i < cap; ++i) {
            conf[i] = (float)(rng() % 101) / 100;
            x[i] = ids[i * V + rng() % V];
        }
        if (round % 121 == 0) conf[0] = std::numeric_limits<float>::quiet_NaN();
        const auto before = pol;
        const int k = pol.choose(conf, cap, cost, &prefix);
        bounded &= 1 <= k && k <= cap;
        if (!bounded) break;
        stopped |= k < cap;
        continued |= k > 1;
        for (int d = 0; d < cap; ++d) {
            float other[KC];
            int alt[KC];
            for (int j = 0; j < cap; ++j) {
                other[j] = j <= d ? conf[j] : 1 - conf[j];
                alt[j] = j < d ? x[j] : ids[j * V + (round % 2 ? 0 : V - 1)];
            }
            const xe2::Qwen4DraftRanks changed{ids, q, alt};
            auto probe = before;
            const int v = probe.choose(other, cap, cost, &changed);
            causal &= (v > d) == (k > d);
            if (d == cap - 1) final_independent &= v == k;
            auto rank_only = before;
            saw_effect |= rank_only.choose(conf, cap, cost, &changed) != k;
        }
        const int accepted = (int)(rng() % (k + 1));
        pol.observe_rate(k, accepted, cost);
        pol.observe(k, accepted);
    }
    check(bounded, "ranked K bounds");
    check(causal, "no peeking at an undecided draw");
    check(final_independent, "last draw never affects the decision");
    check(stopped && continued && saw_effect, "prefix ranks affect later verification decisions");
    x[0] = ids[3];
    check(prefix.rank(0) == 3, "rank in an ordered row");
    std::swap(q[0], q[3]);
    check(prefix.rank(0) == 0, "probability rank independent of logit order");
    q[2] = q[3];
    check(prefix.rank(0) == 0, "ties use strictly greater probability");
    x[0] = -1;
    bool caught = false;
    try { (void)prefix.rank(0); } catch (const std::logic_error&) { caught = true; }
    check(caught, "absent proposal rejected");
    cost.note_submit();
    cost.note_submit();
    cost.note_finish(~0u);
    check(pol.choose(conf, KC, cost, &prefix) == KC, "two-slot bypass never reads ranks");
}

static void test_exactness() {
    const World w = make_world(1234);
    const long N = 2000000; // df = 240: three-sigma band for chi2/df is 1 +- 0.27
    const double fixed = run_chain(w, 0, false, N, 1), adaptive = run_chain(w, 1, false, N, 1);
    const double peek = run_chain(w, 2, false, N, 1), cold = run_chain(w, 3, false, N, 1);
    for (int p : {4, 5}) {
        const double ranked = run_chain(w, p, false, N, 1);
        check(ranked < 1.27, "sampled, prefix-rank policy " + std::to_string(p) +
                             " bigram chi2/df=" + std::to_string(ranked));
    }
    check(fixed < 1.27, "sampled, fixed k=7: bigram chi2/df=" + std::to_string(fixed));
    check(adaptive < 1.27, "sampled, Qwen4AdaptiveK: bigram chi2/df=" + std::to_string(adaptive));
    check(cold < 1.27, "sampled, Qwen4AdaptiveK with cold lists: bigram chi2/df=" + std::to_string(cold));
    check(peek > 3.0, "sampled, negative control (k from each draft's own q) is caught: chi2/df=" + std::to_string(peek));
    for (int p = 0; p < 4; ++p) {
        const double d = run_chain(w, p, true, 200000, 3);
        check(d == 0.0, std::string("greedy output equals serial greedy, policy ") + std::to_string(p) +
                            " (" + std::to_string((long)d) + " tokens differ)");
    }
}

static void test_adaptive_k_stepper_parity() {
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::uniform_int_distribution<int> cap_dist(1, 15);
    std::uniform_int_distribution<unsigned> rec_dist(0, 0xFFFFu);
    int total_steps_full = 0;
    int total_steps_early = 0;
    bool exact = true;
    for (int mode = 0; mode < 2; ++mode) {
        Qwen4AdaptiveK p_ref, p_inc;
        Qwen4VerifyCost c_ref(1), c_inc(1);
        for (int t = 0; t < 5000; ++t) {
            const int k_cap = cap_dist(rng);
            const unsigned rec = (mode == 0) ? ~0u : (rec_dist(rng) & ~1u);
            c_ref.note_submit(); c_ref.note_finish(rec);
            c_inc.note_submit(); c_inc.note_finish(rec);
            float conf[15];
            for (int d = 0; d < k_cap; ++d) conf[d] = u(rng);
            const int k_ref = p_ref.choose(conf, k_cap, c_ref);
            auto st = p_inc.begin_choose(k_cap, c_inc);
            int ran = 0;
            for (int s = 0; s < k_cap; ++s) {
                if (st.done_before_step(s)) break;
                ++ran;
                if (st.stop_after_conf(s, conf[s])) break;
            }
            const int k_inc = p_inc.finish_choose(st);
            if (k_inc != k_ref) exact = false;
            if (mode == 0) {
                total_steps_full += k_cap;
                total_steps_early += ran;
            }
            const int n_acc = std::min(k_ref, (int)(u(rng) * (k_ref + 1)));
            p_ref.observe(k_ref, n_acc);
            p_inc.observe(k_inc, n_acc);
        }
    }
    check(exact, "AdaptiveK::Stepper matches choose() bit-for-bit across 10000 warm+cold steps");
    check(total_steps_early < total_steps_full, "AdaptiveK::Stepper skips unused AR32 steps (" +
          std::to_string(total_steps_early) + "/" + std::to_string(total_steps_full) + ")");
}

int main() {
    test_sample_small_logits();
    test_verify_cost();
    test_adaptive_k();
    test_adaptive_k_stepper_parity();
    test_recorded_lists();
    test_merge_topk64();
    test_ranked_stopping_rule();
    test_exactness();
    std::printf(g_fail ? "%d FAILED\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
