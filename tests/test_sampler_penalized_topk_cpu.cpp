// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Penalized target rows from the GPU top-64 list (Sampler::sample_penalized_topk / verify_penalized_topk) against the
// full vocabulary row (sample_one / verify_draft_token_dist): same tokens, same accept decision, same replacement, over
// many consecutive draws with one RNG and one penalty history each. A row may be refused (counted), it may never differ.

#include "../src/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace xe2;

namespace {
constexpr int V = 4096, K = 64;
int failures = 0;
void check(bool ok, const char* what, int a, int b) {
    if (ok) return;
    if (++failures < 20) std::printf("FAIL %s (%d, %d)\n", what, a, b);
}

struct Top { std::vector<float> v; std::vector<int> i; };
Top top64(const std::vector<float>& row, bool ties_high) {
    std::vector<int> o((size_t)V);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + K, o.end(), [&](int a, int b) {
        return row[(size_t)a] != row[(size_t)b] ? row[(size_t)a] > row[(size_t)b] : (ties_high ? a > b : a < b);
    });
    Top t;
    for (int k = 0; k < K; ++k) { t.i.push_back(o[(size_t)k]); t.v.push_back(row[(size_t)o[(size_t)k]]); }
    return t;
}
} // namespace

int main() {
    std::vector<SamplingParams> cfgs;
    auto add = [&](float t, int k, float tp, float mp, float pres, float freq, float rep, int last_n) {
        SamplingParams p;
        p.temperature = t; p.top_k = k; p.top_p = tp; p.min_p = mp;
        p.presence_penalty = pres; p.frequency_penalty = freq; p.repetition_penalty = rep; p.penalty_last_n = last_n;
        cfgs.push_back(p);
    };
    add(0.0f, 0, 1.0f, 0.0f, 1.5f, 0.0f, 1.0f, 64);
    add(0.0f, 0, 1.0f, 0.0f, 0.3f, 0.4f, 1.2f, 0);
    add(1.0f, 64, 0.95f, 0.0f, 1.5f, 0.0f, 1.0f, 64);
    add(1.0f, 20, 0.95f, 0.05f, 1.5f, 0.2f, 1.0f, 16);
    add(0.7f, 40, 1.0f, 0.0f, 0.0f, 0.5f, 1.1f, 64);
    add(0.01f, 1, 1.0f, 0.0f, 2.0f, 0.0f, 1.3f, 64);
    long used = 0, refused = 0, accepts = 0, rejects = 0;
    for (size_t c = 0; c < cfgs.size(); ++c) {
        const auto& p = cfgs[c];
        check(PenalizedTopK::eligible(p), "eligible", (int)c, 0);
        for (int seed = 0; seed < 40; ++seed) {
            std::mt19937 g((unsigned)(1000 * c + (size_t)seed));
            const std::vector<int> prompt = {1, 2, 3, 77, 78};
            SamplingParams ps = p;
            ps.seed = seed + 1;
            Sampler full(ps, prompt), list(ps, prompt);
            std::normal_distribution<float> noise(0.0f, 1.0f);
            for (int step = 0; step < 150; ++step) {
                std::vector<float> row((size_t)V);
                const int shape = (int)(g() % 4);
                for (auto& x : row) {
                    x = noise(g) * (shape == 0 ? 0.5f : 2.0f);
                    if (shape == 2) x = std::round(x * 2.0f) * 0.5f; // many exact ties, also across the list boundary
                    if (shape == 3) x -= 8.0f;                       // negative logits: repetition penalty multiplies
                }
                // Peaks on a small set of ids, so that the history hits them again and again.
                for (int h = 0; h < 12; ++h) row[g() % 40] += 6.0f + 2.0f * noise(g);
                const Top t = top64(row, step & 1);
                int a = -1, b = -1;
                if (step % 3 == 0) {
                    a = full.sample_one(row.data(), V, p);
                    if (list.sample_penalized_topk(t.v.data(), t.i.data(), K, t.v.back(), p, b)) ++used;
                    else { ++refused; b = list.sample_one(row.data(), V, p); }
                    check(a == b, "sample", (int)c, step);
                } else {
                    // Draft distribution over a few candidates, drafted token among them.
                    int q_ids[16]; float q[16]; float sum = 0.0f;
                    const int n_q = p.temperature > 0.0f ? 16 : 0;
                    for (int k = 0; k < 16; ++k) { q_ids[k] = t.i[(size_t)k]; q[k] = 0.05f + (float)(g() % 100) / 100.0f; sum += q[k]; }
                    for (auto& x : q) x /= sum;
                    const int draft = q_ids[g() % 4];
                    int ra = -1, rb = -1;
                    bool acc = false;
                    const bool fa = full.verify_draft_token_dist(row.data(), V, draft, q_ids, q, n_q, p, ra);
                    if (list.verify_penalized_topk(t.v.data(), t.i.data(), K, t.v.back(), draft, q_ids, q, n_q, p, acc, rb)) ++used;
                    else { ++refused; acc = list.verify_draft_token_dist(row.data(), V, draft, q_ids, q, n_q, p, rb); }
                    check(fa == acc && (fa || ra == rb), "verify", (int)c, step);
                    (fa ? accepts : rejects)++;
                }
            }
        }
    }
    // Settings the list cannot prove.
    SamplingParams bad = cfgs[2];
    bad.presence_penalty = -0.5f;  check(!PenalizedTopK::eligible(bad), "negative presence", 0, 0);
    bad = cfgs[2]; bad.repetition_penalty = 0.9f; check(!PenalizedTopK::eligible(bad), "repetition < 1", 0, 0);
    bad = cfgs[2]; bad.logit_bias = {{5, 3.0f}};  check(!PenalizedTopK::eligible(bad), "logit_bias", 0, 0);
    bad = cfgs[2]; bad.top_k = 0;                 check(!PenalizedTopK::eligible(bad), "top_k 0", 0, 0);
    check(used > 20 * refused / 10 && refused > 0 && accepts > 1000 && rejects > 1000, "coverage", (int)used, (int)refused);
    if (failures) { std::printf("%d failures\n", failures); return 1; }
    std::printf("PASS penalized top-64 rows: %ld from the list, %ld from the full row, %ld accepted, %ld rejected\n",
                used, refused, accepts, rejects);
    return 0;
}
