// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free check that sampled speculative verification keeps the target distribution (src/sampler.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_spec_sampling_dist_cpu.cpp -o /tmp/test_spec_dist && /tmp/test_spec_dist
//
// Each case emits two tokens per trial the way a speculative step does (verify drafts, stop at the first rejection,
// then continue serially), and compares the joint histogram of (t1, t2) with plain serial sampling of the same
// logits under the same SamplingParams (two-sample chi-square, 400K trials each, 99.9% limit). A negative control
// that misreports the draft distribution must fail the same test, so the test can see a bias of that size.
#include "sampler.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

using xe2::Sampler;
using xe2::SamplingParams;

static int g_failed = 0;
static void check(const std::string& name, bool ok, double chi2, int df) {
    std::printf("[%s] %s (chi2 %.1f, df %d)\n", ok ? "PASS" : "FAIL", name.c_str(), chi2, df);
    if (!ok) ++g_failed;
}

constexpr int V = 10;
constexpr int kTrials = 400000;

// Logits of the second position depend on the first token, as a real model's do.
static std::vector<float> logits_after(int t1) {
    std::vector<float> l(V);
    for (int i = 0; i < V; ++i) l[(size_t)i] = 1.7f * std::sin(0.9f * (float)i + 0.37f * (float)t1) + 0.15f * (float)(i % 3);
    return l;
}
static const std::vector<float> kFirst = {2.1f, 1.9f, 0.4f, 1.2f, -0.5f, 0.8f, 1.95f, -1.0f, 0.1f, 1.0f};

// A draft distribution q over `ids` (some outside the target support, some target tokens missing).
struct Draft {
    std::vector<int> ids;
    std::vector<float> probs;
};
static Draft draft_dist(int salt) {
    Draft d{{(salt + 1) % V, (salt + 4) % V, (salt + 6) % V, (salt + 7) % V, (salt + 9) % V}, {0.35f, 0.25f, 0.2f, 0.15f, 0.05f}};
    return d;
}
static int draw(std::mt19937_64& rng, const Draft& d) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng), acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.probs[i];
        if (r < acc) return d.ids[i];
    }
    return d.ids.back();
}

// GPU top-K pairs of a logits row: values descending, then id ascending (the kernel's order).
static void topk(const std::vector<float>& l, int K, std::vector<float>& vals, std::vector<int>& ids) {
    std::vector<int> order(V);
    for (int i = 0; i < V; ++i) order[(size_t)i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return l[(size_t)a] != l[(size_t)b] ? l[(size_t)a] > l[(size_t)b] : a < b; });
    vals.clear();
    ids.clear();
    for (int i = 0; i < K; ++i) {
        ids.push_back(order[(size_t)i]);
        vals.push_back(l[(size_t)order[(size_t)i]]);
    }
}

using Joint = std::vector<double>;  // V * V counts of (t1, t2)

static Joint serial_joint(const SamplingParams& p, uint64_t seed) {
    Joint h((size_t)V * V, 0.0);
    for (int t = 0; t < kTrials; ++t) {
        SamplingParams ps = p;
        ps.seed = seed * 1000003ULL + (uint64_t)t;
        Sampler r(ps, {3});
        const int t1 = r.sample_one(kFirst.data(), V, ps);
        const auto l2 = logits_after(t1);
        const int t2 = r.sample_one(l2.data(), V, ps);
        h[(size_t)t1 * V + (size_t)t2] += 1.0;
    }
    return h;
}

// One speculative step with two drafts, then serial continuation when fewer than two tokens were emitted.
using Step = std::function<std::pair<int, int>(Sampler&, const SamplingParams&, std::mt19937_64&)>;

static Joint spec_joint(const SamplingParams& p, uint64_t seed, const Step& step) {
    Joint h((size_t)V * V, 0.0);
    std::mt19937_64 draft_rng(seed ^ 0xA5A5A5A5ULL);
    for (int t = 0; t < kTrials; ++t) {
        SamplingParams ps = p;
        ps.seed = seed * 7919ULL + (uint64_t)t;
        Sampler r(ps, {3});
        const auto [t1, t2] = step(r, ps, draft_rng);
        h[(size_t)t1 * V + (size_t)t2] += 1.0;
    }
    return h;
}

static double two_sample_chi2(const Joint& a, const Joint& b, int& df) {
    double chi2 = 0.0;
    df = -1;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] + b[i] < 20.0) continue;  // sparse cells add noise, not power
        chi2 += (a[i] - b[i]) * (a[i] - b[i]) / (a[i] + b[i]);
        ++df;
    }
    return chi2;
}

// 99.9% chi-square quantile, Wilson-Hilferty.
static double chi2_limit(int df) {
    const double z = 3.09, k = (double)df;
    return k * std::pow(1.0 - 2.0 / (9.0 * k) + z * std::sqrt(2.0 / (9.0 * k)), 3.0);
}

// Leviathan/Chen on full-vocab rows: draft 1 from q1, draft 2 from q2(. | draft 1) (a Markov selector, as DFlash).
static std::pair<int, int> leviathan_full(Sampler& r, const SamplingParams& p, std::mt19937_64& g) {
    const Draft q1 = draft_dist(0);
    const int d1 = draw(g, q1);
    const Draft q2 = draft_dist(d1 + 2);
    const int d2 = draw(g, q2);
    int repl = -1;
    if (!r.verify_draft_token_dist(kFirst.data(), V, d1, q1.ids.data(), q1.probs.data(), (int)q1.ids.size(), p, repl)) {
        const auto l2 = logits_after(repl);
        return {repl, r.sample_one(l2.data(), V, p)};
    }
    const auto l2 = logits_after(d1);
    if (!r.verify_draft_token_dist(l2.data(), V, d2, q2.ids.data(), q2.probs.data(), (int)q2.ids.size(), p, repl)) return {d1, repl};
    return {d1, d2};
}

// Same rule on GPU top-K rows (exact when 0 < top_k <= K).
static std::pair<int, int> leviathan_topk(Sampler& r, const SamplingParams& p, std::mt19937_64& g) {
    constexpr int K = 8;
    std::vector<float> vals;
    std::vector<int> ids;
    const Draft q1 = draft_dist(1);
    const int d1 = draw(g, q1);
    const Draft q2 = draft_dist(d1 + 5);
    const int d2 = draw(g, q2);
    int repl = -1;
    topk(kFirst, K, vals, ids);
    if (!r.verify_draft_token_dist_topk(vals.data(), ids.data(), K, d1, q1.ids.data(), q1.probs.data(), (int)q1.ids.size(), p, repl)) {
        topk(logits_after(repl), K, vals, ids);
        return {repl, r.sample_from_topk(vals.data(), ids.data(), K, p)};
    }
    topk(logits_after(d1), K, vals, ids);
    if (!r.verify_draft_token_dist_topk(vals.data(), ids.data(), K, d2, q2.ids.data(), q2.probs.data(), (int)q2.ids.size(), p, repl)) return {d1, repl};
    return {d1, d2};
}

// Target-sample matching against point-mass drafts (MTP greedy drafts under sampling, structured requests).
static std::pair<int, int> point_mass(Sampler& r, const SamplingParams& p, std::mt19937_64& g) {
    const int d1 = (int)(g() % V);
    const int d2 = (int)(g() % V);
    int repl = -1;
    if (!r.verify_draft_token(kFirst.data(), V, d1, p, repl)) {
        const auto l2 = logits_after(repl);
        return {repl, r.sample_one(l2.data(), V, p)};
    }
    const auto l2 = logits_after(d1);
    if (!r.verify_draft_token(l2.data(), V, d2, p, repl)) return {d1, repl};
    return {d1, d2};
}

// Negative control: Leviathan with a misreported q (the two top candidate probabilities swapped, as an ordering bug
// between the drafter's ids and probs would do). The test must detect this bias.
static std::pair<int, int> misreported_q(Sampler& r, const SamplingParams& p, std::mt19937_64& g) {
    const Draft q1 = draft_dist(0);
    const int d1 = draw(g, q1);
    Draft wrong = q1;
    std::swap(wrong.probs[0], wrong.probs[1]);
    int repl = -1;
    const int t1 = r.verify_draft_token_dist(kFirst.data(), V, d1, wrong.ids.data(), wrong.probs.data(), (int)wrong.ids.size(), p, repl)
                   ? d1 : repl;
    const auto l2 = logits_after(t1);
    return {t1, r.sample_one(l2.data(), V, p)};
}

// A rare draft outside the target support must be rejected even when
// the larger proposal weights have rounded up to the full target mass.
static void check_rounded_residuals() {
    for (int n : {2, 17}) {
        SamplingParams sp;
        sp.temperature = 1.f;
        sp.suppressed_token_id = 1;
        Sampler sampler(42);
        std::vector<float> logits(n, -25.f);
        std::vector<int> ids(n);
        for (int i = 0; i < n; ++i) ids[i] = i;
        logits[0] = 0.f;
        logits[1] = -19.f;
        std::vector<int> qi;
        std::vector<float> q;
        // The small proposal sampler sees raw candidate scores. Force the
        // rare second candidate, rather than waiting millions of draws.
        sampler.sample_topk_with_probs(logits.data(), ids.data(), n, sp, qi, q);
        if ((int)q.size() != n || (int)qi.size() != n) {
            std::printf("[FAIL] rounded residual proposal size, n_q=%d\n", n);
            ++g_failed;
            continue;
        }
        bool ok = q[0] == 1.f && qi[1] == 1 && q[1] > 0.f;
        auto verify = [&](float tail, int expected) {
            std::vector<float> target(n + 1, -100.f);
            target[0] = target[1] = 0.f; // full sampler must apply the veto
            target[n] = tail;
            const float vals[] = {0.f, tail};
            const int idxs[] = {0, n};
            int full = -1, compact = -1;
            const bool a = sampler.verify_draft_token_dist(target.data(), n + 1, 1, qi.data(), q.data(), n, sp, full);
            const bool b = sampler.verify_draft_token_dist_topk(vals, idxs, 2, 1, qi.data(), q.data(), n, sp, compact);
            return !a && !b && full == expected && compact == expected;
        };
        ok &= verify(-100.f, 0); // P=[1], raw residual zero
        const auto original = q;
        std::fill(q.begin() + 1, q.end(), 0.f);
        q[1] = 1.e-20f;
        ok &= verify(-100.f, 0); // too small even for double summation
        q[1] = std::exp(-29.f);
        ok &= verify(-29.f, n);  // equal totals, positive residual below 1e-12
        q = original;
        if (n == 17) {
            // Normalization reveals a residual only on ID 0. Drawing from
            // the unmodified target instead would also produce ID n.
            qi[2] = n;
            q[0] = .5f;
            q[2] = std::nextafter(.5f, 1.f);
            for (int i = 0; i < 32; ++i) ok &= verify(0.f, 0);
        }
        const char* result = ok ? "PASS" : "FAIL";
        std::printf("[%s] rounded and tiny residuals, full and compact targets, n_q=%d\n", result, n);
        if (!ok) ++g_failed;
    }
}

int main() {
    check_rounded_residuals();
    struct Case {
        const char* name;
        SamplingParams p;
    };
    std::vector<Case> params;
    {
        SamplingParams a; a.temperature = 0.8f; a.top_k = 0; a.top_p = 1.0f; params.push_back({"T=0.8", a});
        SamplingParams b; b.temperature = 1.0f; b.top_k = 6; b.top_p = 0.9f; params.push_back({"T=1 top_k=6 top_p=0.9", b});
        SamplingParams c; c.temperature = 0.7f; c.top_k = 0; c.top_p = 1.0f; c.repetition_penalty = 1.3f; params.push_back({"T=0.7 rep=1.3", c});
    }
    uint64_t seed = 11;
    for (const auto& c : params) {
        const Joint ref = serial_joint(c.p, seed++);
        int df = 0;
        double chi2 = two_sample_chi2(ref, spec_joint(c.p, seed++, leviathan_full), df);
        check(std::string("Leviathan full-vocab keeps p, ") + c.name, chi2 < chi2_limit(df), chi2, df);
        chi2 = two_sample_chi2(ref, spec_joint(c.p, seed++, point_mass), df);
        check(std::string("point-mass matching keeps p, ") + c.name, chi2 < chi2_limit(df), chi2, df);
        if (!c.p.has_penalties() && c.p.top_k > 0) {
            chi2 = two_sample_chi2(ref, spec_joint(c.p, seed++, leviathan_topk), df);
            check(std::string("Leviathan top-64 rows keep p, ") + c.name, chi2 < chi2_limit(df), chi2, df);
        }
        chi2 = two_sample_chi2(ref, spec_joint(c.p, seed++, misreported_q), df);
        check(std::string("negative control (misreported q) is detected, ") + c.name, chi2 > chi2_limit(df), chi2, df);
    }
    std::printf("%s\n", g_failed ? "FAILED" : "ALL PASS");
    return g_failed ? 1 : 0;
}
