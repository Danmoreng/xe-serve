// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Sampler::sample_nucleus_from_topk draws top-p (top_k = 0) from the 64 largest logits plus the total softmax mass,
// so the full row never leaves the GPU. This test feeds it the top-64 of random 32768-entry rows and the mass that
// build_dist sums, and checks, for many seeds and consecutive draws, that it returns exactly the token sample_one
// draws from the full row whenever the nucleus fits in the 64 values, and returns false (drawing nothing, so the
// RNG stream stays aligned) whenever it does not. It also checks that a mass off by a few float ulps (the GPU sums in
// float, in another order) still gives the same tokens except where the cut sits on the boundary. The expected token
// always comes from ReferenceSampler (the full sort), so the fallback, which runs build_dist's sort-free nucleus, is
// checked against the sampler as it was; rows built with nucleus sizes of 65 to 5,000 tokens force that fallback.
#include "sampler_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace xe2;

namespace {

int failures = 0;

void check(bool ok, const char* what, long detail) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s (%ld)\n", what, detail);
}

struct Top64 {
    float val[64];
    int idx[64];
    double mass;       // as build_dist sums it: double, weight-sorted order
    int nucleus_size;  // tokens build_dist keeps at top_p
};

// Top-64 (value descending, ties by lower id, as topk_f32_stage2) and the mass and nucleus build_dist computes.
Top64 reference(const std::vector<float>& row, const SamplingParams& p) {
    Top64 t{};
    std::vector<int> order(row.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 64, order.end(),
                      [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
    for (int i = 0; i < 64; ++i) { t.val[i] = row[order[i]]; t.idx[i] = order[i]; }
    const float mx = t.val[0], inv_t = 1.0f / p.temperature, cutoff = mx - 30.0f * p.temperature;
    std::vector<float> w;
    for (float v : row) if (std::isfinite(v) && v > cutoff) w.push_back(std::exp((v - mx) * inv_t));
    std::sort(w.begin(), w.end(), std::greater<float>());
    double s = 0.0;
    for (float x : w) s += x;
    t.mass = s;
    double cum = 0.0;
    t.nucleus_size = 0;
    while (t.nucleus_size < (int)w.size() && cum < p.top_p * s) cum += w[(size_t)t.nucleus_size++];
    return t;
}

struct Counts {
    long fit_rows = 0, wide_rows = 0, draws = 0, ulp_diff = 0, ulp_draws = 0;
    int min_wide = 1 << 30, max_wide = 0;
};

// Draw `draws` tokens per seed the way the session does (GPU top-64 + mass, else the full row) and compare each with
// the full-sort reference for the same seed and draw index.
void check_row(const std::vector<float>& row, SamplingParams p, int seeds, int draws, Counts& c) {
    const int V = (int)row.size();
    check(Sampler::nucleus_from_topk_ok(p), "card settings are eligible", 0);
    const Top64 t = reference(row, p);
    const bool fits = t.nucleus_size <= 64;
    if (fits) {
        c.fit_rows += 1;
    } else {
        c.wide_rows += 1;
        c.min_wide = std::min(c.min_wide, t.nucleus_size);
        c.max_wide = std::max(c.max_wide, t.nucleus_size);
    }
    for (int seed = 0; seed < seeds; ++seed) {
        p.seed = (uint64_t)seed;
        ReferenceSampler full(p, {});
        Sampler top((uint64_t)seed), top_ulp((uint64_t)seed);
        for (int d = 0; d < draws; ++d) {
            const int want = full.sample_one(row.data(), V, p);
            int got = -1;
            const bool ok = top.sample_nucleus_from_topk(t.val, t.idx, 64, t.mass, p, got);
            check(ok == fits, "returns true exactly when the nucleus fits in 64", t.nucleus_size);
            if (!ok) got = top.sample_one(row.data(), V, p);  // the caller's fallback
            check(got == want, "same token as the full-sort sampler for the same seed and draw", seed);
            ++c.draws;
            // Mass as a float GPU sum could round it: 4 ulps high.
            const double m4 = (double)std::nextafter(std::nextafter(std::nextafter(std::nextafter(
                (float)t.mass, 1e30f), 1e30f), 1e30f), 1e30f);
            int got_u = -1;
            if (!top_ulp.sample_nucleus_from_topk(t.val, t.idx, 64, m4, p, got_u)) got_u = top_ulp.sample_one(row.data(), V, p);
            c.ulp_diff += got_u != want;
            ++c.ulp_draws;
        }
    }
}

}  // namespace

int main() {
    std::mt19937 gen(20261210);
    Counts c;
    // Row shapes from sharp (nucleus of 1-3 tokens) to flat (nucleus of thousands), plus exact ties at the top.
    {
        constexpr int V = 32768;
        for (float scale : {12.0f, 8.0f, 6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f}) {
            for (int rep = 0; rep < 3; ++rep) {
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> row(V);
                for (auto& v : row) v = nd(gen) * scale;
                if (rep == 2) { row[77] = row[5000] = row[30000] = 9.0f * scale; }  // three-way tie for the maximum
                for (float tp : {0.95f, 0.8f}) {
                    SamplingParams p;
                    p.temperature = 1.0f; p.top_p = tp; p.top_k = 0;
                    check_row(row, p, 8, 6, c);
                }
            }
        }
    }
    check(c.fit_rows > 0 && c.wide_rows > 0, "both regimes covered", c.fit_rows * 1000 + c.wide_rows);
    const long grid_draws = c.draws;

    // Fallback rows at the NemotronH vocabulary: a plateau of P tokens with logits in [0, 1) over a background whose
    // mass is about 2% of the plateau's, so the nucleus is a little below P; quantized plateaus add ties at the cut.
    Counts w;
    {
        constexpr int V = 131072;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::uniform_int_distribution<int> pick(0, V - 1);
        for (int plateau : {72, 80, 100, 160, 400, 1000, 2500, 4000, 5300}) {
            for (int rep = 0; rep < 2; ++rep) {
                const float sigma = 1.5f;
                const float mu = std::log(0.02f * 1.72f * (float)plateau / (float)(V - plateau)) - 0.5f * sigma * sigma;
                std::normal_distribution<float> bg(mu, sigma);
                std::vector<float> row(V);
                for (auto& v : row) v = bg(gen);
                for (int i = 0; i < plateau; ++i) {
                    const float u = ud(gen);
                    row[(size_t)pick(gen)] = rep == 1 ? std::round(u * 8.0f) / 8.0f : u;
                }
                SamplingParams p;
                p.temperature = 1.0f; p.top_p = 0.95f; p.top_k = 0;
                check_row(row, p, 4, 4, w);
            }
        }
    }
    check(w.fit_rows == 0, "plateau rows all need the fallback", w.fit_rows);
    check(w.min_wide >= 65 && w.min_wide <= 80 && w.max_wide >= 4500 && w.max_wide <= 5000,
          "plateau rows span nucleus sizes 65..5000", w.min_wide * 100000L + w.max_wide);

    // Ineligible settings are refused, never silently approximated.
    SamplingParams q; q.temperature = 1.0f; q.top_p = 0.95f;
    q.top_k = 20; check(!Sampler::nucleus_from_topk_ok(q), "top_k > 0 is not this path", 20);
    q.top_k = 0; q.top_p = 1.0f; check(!Sampler::nucleus_from_topk_ok(q), "top_p = 1 keeps the whole tail", 1);
    q.top_p = 0.95f; q.min_p = 0.05f; check(!Sampler::nucleus_from_topk_ok(q), "min_p changes the kept set", 5);
    q.min_p = 0.0f; q.temperature = 0.0f; check(!Sampler::nucleus_from_topk_ok(q), "greedy is not sampling", 0);
    q.temperature = 1.0f; q.repetition_penalty = 1.1f; check(!Sampler::nucleus_from_topk_ok(q), "penalties edit logits", 11);

    std::printf("%s: %ld draws over %ld fitting / %ld wide rows identical to the full-sort sampler; mass +4 ulps changed "
                "%ld of %ld draws\n", failures ? "FAIL" : "PASS", grid_draws, c.fit_rows, c.wide_rows, c.ulp_diff, c.ulp_draws);
    std::printf("%s: %ld fallback draws over %ld rows with nucleus sizes %d..%d identical to the full-sort sampler; "
                "mass +4 ulps changed %ld of %ld draws\n", failures ? "FAIL" : "PASS", w.draws, w.wide_rows, w.min_wide,
                w.max_wide, w.ulp_diff, w.ulp_draws);
    return failures ? 1 : 0;
}
