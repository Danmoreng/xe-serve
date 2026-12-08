// GPU-free checks for the sampler and the DFlash-2 adaptive-K policy (header-only code, no Level Zero).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_wave3_cpu.cpp -o /tmp/test_wave3_cpu && /tmp/test_wave3_cpu
//
// 1. sample_small_logits: denormal / NaN / tiny temperature, T = 0, T = 1, ties (bug B1 of the drafting audit).
// 2. Qwen4AdaptiveK: Code-like acceptance stays at higher k (1x: 4..5, TP=2: 3 on the v0.5+ verify curve), prose drops to k = 2..4.
// 3. Exactness: a Markov target verified chain-wise, as run_qwen4_dflash2_session does. Sampled output must follow
//    the target law for every policy that is a stopping rule; the rule that peeks at each draft's own q (negative
//    control) must be caught. Greedy output must equal serial greedy for every policy.
#include "qwen4_adaptive_k.hpp"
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

// Closed loop: depth d accepts with probability acc[d]; conf[d] = acc[d]. Returns counts of k after warm-up and
// the modelled tokens per ms (timing from the policy's own initial table) for the policy and for fixed k_cap.
struct LoopResult { long hist[8] = {0}; double gain = 0.0; };
static LoopResult run_loop(const double* acc, bool tp, int steps, uint64_t seed) {
    Qwen4AdaptiveK pol(tp);
    const Qwen4AdaptiveK table(tp);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    float conf[7];
    for (int d = 0; d < 7; ++d) conf[d] = (float)acc[d];
    LoopResult r;
    double tok_a = 0, ms_a = 0, tok_f = 0, ms_f = 0;
    for (int t = 0; t < steps; ++t) {
        const int k = pol.choose(conf, 7);
        int depth_ok = 0; // how many drafts the target would accept in a row this step
        while (depth_ok < 7 && u(rng) < acc[depth_ok]) ++depth_ok;
        const int n_acc = std::min(depth_ok, k);
        pol.observe(k, n_acc);
        if (t >= Qwen4AdaptiveK::kWarmupSteps) {
            r.hist[k]++;
            tok_a += 1 + n_acc; ms_a += table.fixed_ms() + table.ver_ms(k + 1);
            tok_f += 1 + depth_ok; ms_f += table.fixed_ms() + table.ver_ms(8);
        }
    }
    r.gain = (tok_a / ms_a) / (tok_f / ms_f) - 1.0;
    return r;
}

static void test_adaptive_k() {
    // Right after warm-up the history is the 0.78 prior.
    {
        Qwen4AdaptiveK pol(false);
        float code[7] = {0.85f, 0.84f, 0.83f, 0.82f, 0.81f, 0.80f, 0.80f};
        int k = 0;
        for (int t = 0; t <= Qwen4AdaptiveK::kWarmupSteps; ++t) k = pol.choose(code, 7);
        check(k == 4, "prior history + Code confidence: k = 4 on v0.5+ curve (got " + std::to_string(k) + ")");
        Qwen4AdaptiveK pol2(false);
        float cap[7] = {0.85f, 0.84f, 0.83f, 0.82f, 0.81f, 0.80f, 0.80f};
        for (int t = 0; t < Qwen4AdaptiveK::kWarmupSteps; ++t) check(pol2.choose(cap, 5) == 5, "warm-up step verifies every draft");
        check(pol2.choose(cap, 3) <= 3, "k never exceeds k_cap");
    }
    const double code80[7] = {0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80};
    const double code85[7] = {0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85};
    const double prose[7]  = {0.58, 0.55, 0.45, 0.40, 0.35, 0.30, 0.25};
    const double prose_flat[7] = {0.58, 0.55, 0.45, 0.45, 0.45, 0.45, 0.45};
    for (int tp = 0; tp < 2; ++tp) {
        const char* tag = tp ? "TP=2" : "1x";
        for (const double* prof : {code80, code85}) {
            LoopResult r = run_loop(prof, tp, 20000, 11);
            long n = 0; for (long h : r.hist) n += h;
            int exp_k = tp ? 3 : (prof[0] >= 0.85 ? 5 : 4);
            double min_frac = tp ? 0.95 : (prof[0] >= 0.85 ? 0.45 : 0.90);
            double min_gain = tp ? 0.0 : (prof[0] >= 0.85 ? -0.02 : 0.01);
            const double f_exp = (double)r.hist[exp_k] / n;
            char buf[200];
            std::snprintf(buf, sizeof(buf), "%s Code acc=%.2f: k=%d on %.1f%% of steps [k3..7: %ld %ld %ld %ld %ld], modelled gain %+.1f%%",
                          tag, prof[0], exp_k, 100 * f_exp, r.hist[3], r.hist[4], r.hist[5], r.hist[6], r.hist[7], 100 * r.gain);
            check(f_exp >= min_frac && r.gain > min_gain, buf);
        }
        for (const double* prof : {prose, prose_flat}) {
            LoopResult r = run_loop(prof, tp, 20000, 12);
            long n = 0, mid = 0; for (int k = 1; k <= 7; ++k) { n += r.hist[k]; if (k >= 2 && k <= 4) mid += r.hist[k]; }
            char buf[200];
            std::snprintf(buf, sizeof(buf), "%s Prose d0..d2=.58/.55/.45 (tail %.2f): k in 2..4 on %.1f%% of steps "
                          "[k1..7: %ld %ld %ld %ld %ld %ld %ld], modelled gain %+.1f%%", tag, prof[3], 100.0 * mid / n,
                          r.hist[1], r.hist[2], r.hist[3], r.hist[4], r.hist[5], r.hist[6], r.hist[7], 100 * r.gain);
            check((double)mid / n >= 0.90 && r.gain > 0.05, buf);
        }
    }
    // Monotonicity: noisy observe_time updates must never invert ver_ms(m) ordering.
    {
        for (int tp = 0; tp < 2; ++tp) {
            Qwen4AdaptiveK pol(tp != 0);
            pol.observe_time(8, 12.0, 2.5, true);
            pol.observe_time(2, 11.5, 2.0, true); // noisy high latency at small M
            pol.observe_time(6, 10.0, 2.2, true);
            pol.observe_time(3, 14.0, 3.0, true); // adversarial inversion spike
            pol.observe_time(8, 9.5, 1.8, true);
            bool mono = true;
            for (int m = 2; m < 8; ++m) {
                if (!(pol.ver_ms(m) < pol.ver_ms(m + 1))) mono = false;
            }
            check(mono, std::string(tp ? "TP=2" : "1x") + " observe_time preserves strictly monotonic ver_ms(2..8)");
        }
    }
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
// policy: 0 fixed k = 7, 1 Qwen4AdaptiveK, 2 peeking control. Returns bigram chi2/df vs the target law
// (sampled), or the number of tokens that differ from serial greedy (greedy).
static double run_chain(const World& w, int policy, bool greedy, long N, uint64_t seed) {
    SamplingParams sp; sp.temperature = greedy ? 0.0f : 1.0f; sp.top_p = 1.0f; sp.top_k = 0; sp.seed = seed;
    Sampler s(seed);
    Qwen4AdaptiveK pol(false);
    std::vector<int> ids(V); for (int i = 0; i < V; ++i) ids[i] = i;
    std::vector<double> cnt(V * V, 0.0), row_n(V, 0.0);
    std::vector<float> q((size_t)KC * V);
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
        const int k = policy == 0 ? KC : policy == 1 ? pol.choose(conf, KC) : peeking_k(q_chosen);
        int n_acc = 0, repl = -1, vprev = cur; bool rej = false;
        for (int d = 0; d < k; ++d) {
            int rp = -1;
            if (s.verify_draft_token_dist(&w.lp[vprev * V], V, x[d], ids.data(), &q[(size_t)d * V], V, sp, rp)) {
                ++n_acc; vprev = x[d];
            } else { rej = true; repl = rp; break; }
        }
        for (int d = 0; d < n_acc && made < N; ++d) emit(x[d]);
        if (made < N) emit(rej ? repl : s.sample_one(&w.lp[vprev * V], V, sp));
        if (policy == 1) pol.observe(k, n_acc);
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

static void test_exactness() {
    const World w = make_world(1234);
    const long N = 2000000; // df = 240: three-sigma band for chi2/df is 1 +- 0.27
    const double fixed = run_chain(w, 0, false, N, 1), adaptive = run_chain(w, 1, false, N, 1);
    const double peek = run_chain(w, 2, false, N, 1);
    check(fixed < 1.27, "sampled, fixed k=7: bigram chi2/df=" + std::to_string(fixed));
    check(adaptive < 1.27, "sampled, Qwen4AdaptiveK: bigram chi2/df=" + std::to_string(adaptive));
    check(peek > 3.0, "sampled, negative control (k from each draft's own q) is caught: chi2/df=" + std::to_string(peek));
    for (int p = 0; p < 3; ++p) {
        const double d = run_chain(w, p, true, 200000, 3);
        check(d == 0.0, std::string("greedy output equals serial greedy, policy ") + std::to_string(p) +
                            " (" + std::to_string((long)d) + " tokens differ)");
    }
}

int main() {
    test_sample_small_logits();
    test_adaptive_k();
    test_exactness();
    std::printf(g_fail ? "%d FAILED\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
