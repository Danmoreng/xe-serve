// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit tests for:
//   1. Exact speculative rejection sampling for deterministic (delta-distribution) SuffixDrafter tokens:
//      - Analytical target distribution p_target under T=1.0, top_k=20, top_p=0.95 (chi-squared GOF)
//      - verify_draft_token_topk, verify_draft_token, and point-mass verify_draft_token_dist_topk
//      - Acceptance probability == p_target(draft_tok) for top-1, mid, tail, and out-of-support drafts
//      - Greedy ndiff = 0 exactness at T=0 across SuffixDrafter::match_tail and mtp_tail
//      - Mixed MTP (distributional d=0) + Suffix (delta d=1..k-1) chained rejection sampling
//   2. 180B M=8 x top_k=10..16 pair capacity constants (MoeDecodePlan & CpuColdMoePool = 128)

#include "../src/drafter.hpp"
#include "../src/qwen4_moe_cpu_cold.hpp"
#include "../src/qwen4_moe_residency.hpp"
#include "../src/sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace xe2;

static int g_failures = 0;

static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// Reference filtered distribution matching Sampler's T=1.0, top_k=20, top_p=0.95 logic.
static std::vector<double> ref_probs(const std::vector<float>& logits, const SamplingParams& sp) {
    const int V = (int)logits.size();
    std::vector<std::pair<int, double>> items;
    items.reserve((size_t)V);
    float mx = -1e30f;
    for (float v : logits) if (v > mx) mx = v;
    const double inv_t = 1.0 / (double)sp.temperature;
    for (int i = 0; i < V; ++i) {
        if (logits[i] > mx - 30.0f * sp.temperature) {
            items.emplace_back(i, std::exp(((double)logits[i] - (double)mx) * inv_t));
        }
    }
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
    });
    if (sp.top_k > 0 && sp.top_k < (int)items.size()) items.resize((size_t)sp.top_k);
    double sum = 0.0;
    for (const auto& kv : items) sum += kv.second;
    if (sp.top_p < 1.0f && items.size() > 1) {
        double cum = 0.0;
        size_t keep = 0;
        const double thresh = (double)sp.top_p * sum;
        for (size_t i = 0; i < items.size(); ++i) {
            cum += items[i].second;
            keep = i + 1;
            if (cum >= thresh) break;
        }
        items.resize(keep);
        sum = cum;
    }
    std::vector<double> p((size_t)V, 0.0);
    for (const auto& kv : items) p[(size_t)kv.first] = kv.second / sum;
    return p;
}

static std::vector<int> topk_indices_sorted(const std::vector<float>& logits, int K) {
    std::vector<int> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
        return (logits[(size_t)a] != logits[(size_t)b]) ? (logits[(size_t)a] > logits[(size_t)b]) : (a < b);
    });
    idx.resize((size_t)K);
    return idx;
}

static void check_chi2_delta_draft(const char* label,
                                   const std::vector<float>& logits,
                                   const std::vector<double>& target_p,
                                   int draft_tok,
                                   const SamplingParams& sp,
                                   int mode) {
    constexpr int N = 200000;
    constexpr int K = 64;
    const int V = (int)logits.size();
    const auto tk_idx = topk_indices_sorted(logits, std::min(K, V));
    std::vector<float> tk_val(tk_idx.size());
    for (size_t i = 0; i < tk_idx.size(); ++i) tk_val[i] = logits[(size_t)tk_idx[i]];

    Sampler sampler(0x50F1AULL + (uint64_t)mode * 131ULL + (uint64_t)draft_tok * 17ULL);
    std::vector<int64_t> counts((size_t)V, 0);
    int64_t accepted = 0;
    const int q_id = draft_tok;
    const float q_prob = 1.0f;

    for (int i = 0; i < N; ++i) {
        int repl = -1;
        bool ok = false;
        if (mode == 0) {
            ok = sampler.verify_draft_token_topk(tk_val.data(), tk_idx.data(), (int)tk_idx.size(), draft_tok, sp, repl);
        } else if (mode == 1) {
            ok = sampler.verify_draft_token(logits.data(), V, draft_tok, sp, repl);
        } else {
            ok = sampler.verify_draft_token_dist_topk(tk_val.data(), tk_idx.data(), (int)tk_idx.size(),
                                                      draft_tok, &q_id, &q_prob, 1, sp, repl);
        }
        const int emitted = ok ? draft_tok : repl;
        if (ok) ++accepted;
        check(emitted >= 0 && emitted < V, "emitted token in range");
        check(target_p[(size_t)emitted] > 0.0, "emitted token outside filtered support");
        counts[(size_t)emitted] += 1;
    }

    const double emp_acc = (double)accepted / (double)N;
    const double exp_acc = target_p[(size_t)draft_tok];
    const double acc_se = std::sqrt(std::max(1e-9, exp_acc * (1.0 - exp_acc) / (double)N));
    check(std::fabs(emp_acc - exp_acc) <= 5.0 * acc_se + 1e-4, "acceptance rate matches p_target(draft)");

    double chi2 = 0.0;
    int df = 0;
    for (int v = 0; v < V; ++v) {
        const double exp_c = target_p[(size_t)v] * (double)N;
        if (exp_c < 5.0) continue;
        const double diff = (double)counts[(size_t)v] - exp_c;
        chi2 += (diff * diff) / exp_c;
        ++df;
    }
    --df;
    // Generous ~5-sigma upper tail threshold for chi-squared(df) with zero false positives while catching any bias.
    const double max_chi2 = (double)df + 5.0 * std::sqrt(2.0 * (double)std::max(1, df));
    std::printf("  %-34s draft=%2d acc=%.4f (exp %.4f) chi2=%.2f (df=%d, max=%.2f)\n",
                label, draft_tok, emp_acc, exp_acc, chi2, df, max_chi2);
    check(chi2 <= max_chi2, "chi-squared goodness-of-fit failed for delta-draft suffix verification");
}

static void test_m8_pair_constants() {
    static_assert(MoeDecodePlan::kMaxPairs == 128, "MoeDecodePlan::kMaxPairs must be 128");
    static_assert(kCpuColdMaxPairs == 128, "kCpuColdMaxPairs must be 128");
    static_assert(CpuColdMoePool::kMaxPairs == 128, "CpuColdMoePool::kMaxPairs must be 128");
    static_assert(cpu_cold_moe_step_eligible(8, 8, 10), "M=8 top_k=10 must be eligible for CPU-cold MoE");
    static_assert(cpu_cold_moe_step_eligible(8, 8, 16), "M=8 top_k=16 (128) must be eligible for CPU-cold MoE");
    static_assert(!cpu_cold_moe_step_eligible(8, 8, 17), "M=8 top_k=17 (>128 and >Q4_TOPK_MAX) must be ineligible");
    static_assert(!cpu_cold_moe_step_eligible(9, 9, 10), "M=9 (>kMaxRows) must be ineligible");
    std::printf("  kMaxPairs=128 constants & eligibility: ok\n");
}

static void test_sampled_delta_distribution() {
    std::mt19937 rng(0xC0FFEE12u);
    std::normal_distribution<float> nd(0.0f, 1.35f);
    constexpr int V = 128;
    std::vector<float> logits(V);
    for (int i = 0; i < V; ++i) logits[(size_t)i] = nd(rng);
    // Shape a realistic peaked + tail distribution inside top_k=20, top_p=0.95.
    logits[7] = 4.2f;
    logits[3] = 3.5f;
    logits[19] = 3.0f;
    logits[42] = 2.6f;

    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    const auto target_p = ref_probs(logits, sp);
    const auto tk_idx = topk_indices_sorted(logits, 64);

    // Test top-1, mid-rank, lowest-kept tail, and completely out-of-support draft token.
    const int top1_tok = tk_idx[0];
    const int mid_tok = tk_idx[4];
    int tail_tok = top1_tok;
    int oos_tok = -1;
    for (int v = 0; v < V; ++v) {
        if (target_p[(size_t)v] > 0.0 && target_p[(size_t)v] < target_p[(size_t)tail_tok]) tail_tok = v;
        if (target_p[(size_t)v] == 0.0 && oos_tok < 0) oos_tok = v;
    }
    check(oos_tok >= 0, "expected an out-of-support token for top_k=20 top_p=0.95");

    const char* mode_names[3] = {
        "verify_draft_token_topk",
        "verify_draft_token",
        "verify_draft_token_dist_topk(q=1)"
    };
    for (int m = 0; m < 3; ++m) {
        check_chi2_delta_draft(mode_names[m], logits, target_p, top1_tok, sp, m);
        check_chi2_delta_draft(mode_names[m], logits, target_p, mid_tok, sp, m);
        check_chi2_delta_draft(mode_names[m], logits, target_p, tail_tok, sp, m);
        check_chi2_delta_draft(mode_names[m], logits, target_p, oos_tok, sp, m);
    }
}

static void test_greedy_ndiff_zero_and_mixed_chain() {
    std::vector<float> logits_a = {0.1f, 3.5f, 2.0f, -1.0f, 1.5f};
    std::vector<float> logits_b = {0.0f, 1.0f, 4.2f, 2.1f, -0.5f};
    std::vector<float> logits_c = {5.0f, 0.2f, 0.3f, 0.4f, 0.5f};
    const std::vector<std::vector<float>> seq = {logits_a, logits_b, logits_c};
    const std::vector<int> ids = {0, 1, 2, 3, 4};

    // Build SuffixDrafter with a known repeated pattern [10, 11, 1, 2, 0].
    SuffixDrafter sd(2, 5);
    const std::vector<int> hist = {10, 11, 1, 2, 0, 99, 10, 11};
    sd.ingest(hist.data(), hist.size());
    const auto sm = sd.match_tail(nullptr, 0, 3);
    check(sm.num_draft == 3 && sm.tokens[0] == 1 && sm.tokens[1] == 2 && sm.tokens[2] == 0,
          "SuffixDrafter match_tail must recover [1, 2, 0]");

    const auto mt = sd.mtp_tail(1, 3, 5);
    check(mt.num_draft == 2 && mt.tokens[0] == 2 && mt.tokens[1] == 0,
          "SuffixDrafter mtp_tail must recover [2, 0]");

    SamplingParams greedy;
    greedy.temperature = 0.0f;
    greedy.top_k = 1;
    Sampler s_serial(42), s_spec_tk(42), s_spec_full(42), s_spec_dist(42);
    for (int step = 0; step < 3; ++step) {
        const auto tk_idx = topk_indices_sorted(seq[(size_t)step], 5);
        std::vector<float> tk_val(5);
        for (size_t i = 0; i < 5; ++i) tk_val[i] = seq[(size_t)step][(size_t)tk_idx[i]];
        const int ref_tok = s_serial.sample_from_topk(tk_val.data(), tk_idx.data(), 5, greedy);
        const int draft_tok = sm.tokens[(size_t)step];
        int repl = -1;
        bool ok_tk = s_spec_tk.verify_draft_token_topk(tk_val.data(), tk_idx.data(), 5, draft_tok, greedy, repl);
        int em_tk = ok_tk ? draft_tok : repl;
        bool ok_fl = s_spec_full.verify_draft_token(seq[(size_t)step].data(), 5, draft_tok, greedy, repl);
        int em_fl = ok_fl ? draft_tok : repl;
        const float one = 1.0f;
        bool ok_ds = s_spec_dist.verify_draft_token_dist_topk(tk_val.data(), tk_idx.data(), 5, draft_tok,
                                                              &draft_tok, &one, 1, greedy, repl);
        int em_ds = ok_ds ? draft_tok : repl;
        check(em_tk == ref_tok && em_fl == ref_tok && em_ds == ref_tok, "greedy T=0 ndiff=0 parity");
    }

    // Wrong draft at T=0 must reject and emit exact target argmax.
    int repl = -1;
    const auto tk_idx = topk_indices_sorted(logits_b, 5);
    std::vector<float> tk_val(5);
    for (size_t i = 0; i < 5; ++i) tk_val[i] = logits_b[(size_t)tk_idx[i]];
    check(!s_spec_tk.verify_draft_token_topk(tk_val.data(), tk_idx.data(), 5, 4, greedy, repl) && repl == 2,
          "wrong greedy suffix draft must reject to exact argmax");

    // Mixed MTP (d=0 distributional) + Suffix (d=1 point-mass) chain under T=1.0, top_k=20, top_p=0.95.
    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    std::vector<float> d_logits = {0.2f, 2.8f, 2.6f, 0.5f, 1.4f};
    std::vector<float> t_logits = {0.1f, 3.0f, 2.5f, 0.9f, 1.1f};
    const auto t_p = ref_probs(t_logits, sp);
    const auto d_tk = topk_indices_sorted(d_logits, 5);
    const auto t_tk = topk_indices_sorted(t_logits, 5);
    std::vector<float> d_tv(5), t_tv(5);
    for (size_t i = 0; i < 5; ++i) {
        d_tv[i] = d_logits[(size_t)d_tk[i]];
        t_tv[i] = t_logits[(size_t)t_tk[i]];
    }
    Sampler s_chain(777);
    std::vector<int> q_ids;
    std::vector<float> q_probs;
    std::array<int64_t, 5> cnt_d0{}, cnt_d1{};
    constexpr int N_CHAIN = 120000;
    for (int i = 0; i < N_CHAIN; ++i) {
        const int d0 = s_chain.sample_topk_with_probs(d_tv.data(), d_tk.data(), 5, sp, q_ids, q_probs);
        int r0 = -1;
        const bool ok0 = s_chain.verify_draft_token_dist_topk(t_tv.data(), t_tk.data(), 5, d0,
                                                              q_ids.data(), q_probs.data(), (int)q_ids.size(), sp, r0);
        cnt_d0[(size_t)(ok0 ? d0 : r0)] += 1;
        if (ok0) {
            const int d1 = 1; // deterministic suffix continuation
            int r1 = -1;
            const bool ok1 = s_chain.verify_draft_token_topk(t_tv.data(), t_tk.data(), 5, d1, sp, r1);
            cnt_d1[(size_t)(ok1 ? d1 : r1)] += 1;
        }
    }
    int64_t tot_d1 = 0;
    for (auto c : cnt_d1) tot_d1 += c;
    check(tot_d1 > N_CHAIN / 2, "chained d1 should execute often");
    double chi0 = 0.0, chi1 = 0.0;
    int df_c = 0;
    for (int v = 0; v < 5; ++v) {
        if (t_p[(size_t)v] <= 0.0) {
            check(cnt_d0[(size_t)v] == 0 && cnt_d1[(size_t)v] == 0, "out-of-support token emitted in chain");
            continue;
        }
        const double e0 = t_p[(size_t)v] * (double)N_CHAIN;
        const double e1 = t_p[(size_t)v] * (double)tot_d1;
        chi0 += ((double)cnt_d0[(size_t)v] - e0) * ((double)cnt_d0[(size_t)v] - e0) / e0;
        chi1 += ((double)cnt_d1[(size_t)v] - e1) * ((double)cnt_d1[(size_t)v] - e1) / e1;
        ++df_c;
    }
    --df_c;
    const double max_chi = (double)df_c + 5.0 * std::sqrt(2.0 * (double)std::max(1, df_c));
    std::printf("  mixed MTP+Suffix chain: chi2_d0=%.2f chi2_d1=%.2f (df=%d, max=%.2f)\n", chi0, chi1, df_c, max_chi);
    check(chi0 <= max_chi && chi1 <= max_chi, "mixed MTP+Suffix chain distribution mismatch");
}

// Vary only the proposal law. One target token is missing from q, one
// proposed token is vetoed by the target, and one candidate has zero mass.
static void test_proposal_temperature() {
    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_k = 3;
    sp.top_p = 1.0f;
    const int pi[] = {3, 7, 9}, qi[] = {7, 3, 11, 9};
    const float pv[] = {std::log(0.72f), std::log(0.25f), std::log(0.03f)};
    const float qv[] = {0.0f, 0.7f, 0.3f, -std::numeric_limits<float>::infinity()};
    constexpr int draws = 100000;
    for (float temp : {0.25f, 0.7f, 1.0f, 2.0f}) {
        Sampler sampler(10091);
        int counts[3]{}, accepted = 0;
        float q[4]{};
        for (int i = 0; i < draws; ++i) {
            const int d = qi[sampler.sample_small_logits(qv, 4, temp, q)];
            int r = -1;
            const bool ok = sampler.verify_draft_token_dist_topk(pv, pi, 3, d, qi, q, 4, sp, r);
            accepted += ok;
            const int tok = ok ? d : r;
            check(tok == 3 || tok == 7 || tok == 9, "no token outside target support");
            ++counts[tok == 3 ? 0 : tok == 7 ? 1 : 2];
        }
        check(q[3] == 0.0f && std::abs(q[1] / q[0] - std::exp(0.7f / temp)) < 1e-5f,
              "exported probabilities use the requested proposal temperature");
        auto within = [](int n, double p) {
            return std::abs(n - draws * p) < 6.0 * std::sqrt(draws * p * (1.0 - p)) + 1.0;
        };
        for (int j = 0; j < 3; ++j)
            check(within(counts[j], std::exp(pv[j])), "proposal temperature preserves target distribution");
        check(within(accepted, std::min(q[0], 0.25f) + std::min(q[1], 0.72f)),
              "acceptance follows proposal and target overlap");
    }
}

int main() {
    std::printf("== test_sampled_suffix_verify_cpu\n");
    test_m8_pair_constants();
    test_sampled_delta_distribution();
    test_proposal_temperature();
    test_greedy_ndiff_zero_and_mixed_chain();
    if (g_failures != 0) {
        std::printf("SAMPLED-SUFFIX-VERIFY-FAIL (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("SAMPLED-SUFFIX-VERIFY-PASS\n");
    return 0;
}
