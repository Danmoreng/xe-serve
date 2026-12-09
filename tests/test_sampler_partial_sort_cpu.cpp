// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Full-vocabulary sampling keeps only the top_k candidates. Sampler::build_dist selects them with a partial sort;
// this test checks that it draws exactly the tokens the previous full sort drew, for the same seed, over random
// rows with ties, non-finite logits, penalties, min_p, top_p and every top_k regime, and reports the cost per row.
#include "../src/sampler.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace xe2;

namespace {

int failures = 0;

void check(bool ok, const char* what, int detail) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s (%d)\n", what, detail);
}

// The sampling path as it was before the partial sort: penalties, the filtered law built with a full std::sort,
// then one uniform draw. Same RNG engine, same distribution, same arithmetic.
class ReferenceSampler {
    std::mt19937_64 rng_;
    std::vector<std::pair<int, float>> active_;
    TokenPenaltyState penalties_;
    std::vector<float> adjusted_;

    static int argmax_finite(const float* logits, int V) {
        int best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    void build_dist(const float* logits, int V, const SamplingParams& p) {
        active_.clear();
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > mx) mx = logits[i];
        }
        if (!std::isfinite(mx)) {
            active_.emplace_back(0, 1.0f);
            return;
        }
        const float inv_t = 1.0f / p.temperature;
        const float cutoff = mx - 30.0f * p.temperature;
        const bool min_p_enabled = p.min_p > 0.0f;
        const float threshold = min_p_enabled ? std::max(cutoff, mx + p.temperature * std::log(p.min_p)) : cutoff;
        if (!std::isfinite(inv_t)) {
            active_.emplace_back(argmax_finite(logits, V), 1.0f);
            return;
        }
        for (int i = 0; i < V; ++i) {
            const float v = logits[i];
            if (std::isfinite(v) && (min_p_enabled ? v >= threshold : v > threshold)) {
                active_.emplace_back(i, std::exp((v - mx) * inv_t));
            }
        }
        if (active_.empty()) {
            active_.emplace_back(argmax_finite(logits, V), 1.0f);
            return;
        }
        const bool need_sort = (p.top_k > 0 && p.top_k < (int)active_.size()) || (p.top_p < 1.0f);
        if (need_sort) {
            std::sort(active_.begin(), active_.end(), [](const auto& a, const auto& b) {
                return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
            });
            if (p.top_k > 0 && p.top_k < (int)active_.size()) active_.resize((size_t)p.top_k);
        }
        double sum = 0.0;
        for (const auto& kv : active_) sum += kv.second;
        if (p.top_p < 1.0f && active_.size() > 1) {
            double cum = 0.0;
            size_t keep = 0;
            const double thresh = (double)p.top_p * sum;
            for (size_t i = 0; i < active_.size(); ++i) {
                cum += active_[i].second;
                keep = i + 1;
                if (cum >= thresh) break;
            }
            active_.resize(keep);
            sum = cum;
        }
        const float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
        for (auto& kv : active_) kv.second *= inv_sum;
    }

    int draw() {
        double tot = 0.0;
        for (const auto& kv : active_) tot += kv.second;
        if (!(tot > 0.0) || !std::isfinite(tot)) return active_[0].first;
        std::uniform_real_distribution<double> uni(0.0, tot);
        const double r = uni(rng_);
        double acc = 0.0;
        int last = active_[0].first;
        for (const auto& kv : active_) {
            last = kv.first;
            acc += kv.second;
            if (r < acc) return kv.first;
        }
        return last;
    }

public:
    ReferenceSampler(const SamplingParams& p, const std::vector<int>& prompt) : rng_(p.seed) {
        if (p.repetition_penalty != 1.0f) penalties_.seed_prompt(prompt);
    }

    int sample_one(const float* logits, int V, const SamplingParams& p) {
        if (p.has_penalties()) {
            adjusted_.assign(logits, logits + V);
            penalties_.apply_to_logits(adjusted_.data(), V, p);
            logits = adjusted_.data();
        }
        const int choice = p.temperature <= 0.0f ? argmax_finite(logits, V) : (build_dist(logits, V, p), draw());
        if (p.has_penalties()) penalties_.push_generated(choice);
        return choice;
    }
};

std::vector<float> random_row(std::mt19937& g, int V, int style) {
    std::normal_distribution<float> spread(0.0f, style == 2 ? 0.5f : 3.0f);
    std::vector<float> row((size_t)V);
    for (auto& x : row) x = spread(g);
    std::uniform_int_distribution<int> pick(0, V - 1);
    if (style == 1) {
        // Quantized logits: many exact ties, including ties among the top candidates.
        for (auto& x : row) x = std::round(x * 2.0f) / 2.0f;
        for (int i = 0; i < 8; ++i) row[(size_t)pick(g)] = 12.0f;
    } else {
        row[(size_t)pick(g)] = 14.0f;
        row[(size_t)pick(g)] = 13.5f;
    }
    for (int i = 0; i < 4; ++i) row[(size_t)pick(g)] = -INFINITY;
    row[(size_t)pick(g)] = NAN;
    return row;
}

void compare_streams() {
    const int top_ks[] = {0, 1, 2, 20, 40, 64, 500, 4999, 5000, 20000};
    const float top_ps[] = {1.0f, 0.95f, 0.5f};
    const float temps[] = {0.0f, 0.3f, 1.0f, 1.5f};
    const float min_ps[] = {0.0f, 0.05f};
    const float presence[] = {0.0f, 1.5f, -0.5f};
    const int V = 5000;
    std::mt19937 g(7);
    int cases = 0, draws = 0;
    for (int top_k : top_ks)
        for (float top_p : top_ps)
            for (float t : temps)
                for (float min_p : min_ps)
                    for (float pres : presence) {
                        SamplingParams p;
                        p.top_k = top_k;
                        p.top_p = top_p;
                        p.temperature = t;
                        p.min_p = min_p;
                        p.presence_penalty = pres;
                        p.frequency_penalty = pres != 0.0f ? 0.05f : 0.0f;
                        p.repetition_penalty = pres > 1.0f ? 1.1f : 1.0f;
                        p.seed = 1000u + (uint64_t)cases;
                        const std::vector<int> prompt{1, 2, 3, 4000, 4001};
                        Sampler fast(p, prompt);
                        ReferenceSampler ref(p, prompt);
                        for (int step = 0; step < 6; ++step) {
                            const auto row = random_row(g, V, (cases + step) % 3);
                            const int a = fast.sample_one(row.data(), V, p);
                            const int b = ref.sample_one(row.data(), V, p);
                            check(a == b, "sample_one draws the same token as the full sort", cases);
                            ++draws;
                        }
                        ++cases;
                    }
    std::printf("same token in %d draws over %d parameter sets\n", draws, cases);
}

void compare_rejection() {
    // verify_draft_token_dist rebuilds the law with build_dist and walks it for the residual draw.
    const int V = 4096;
    std::mt19937 g(11);
    for (int c = 0; c < 200; ++c) {
        SamplingParams p;
        p.temperature = 1.0f;
        p.top_p = 0.95f;
        p.top_k = 20;
        p.seed = 77u + (uint64_t)c;
        const auto row = random_row(g, V, c % 3);
        int best = 0;
        for (int i = 1; i < V; ++i)
            if (std::isfinite(row[(size_t)i]) && row[(size_t)i] > row[(size_t)best]) best = i;
        const int q_ids[2] = {best, (best + 1) % V};
        const float q_probs[2] = {0.6f, 0.4f};
        Sampler fast(p.seed);
        Sampler again(p.seed);
        int r1 = -1, r2 = -1;
        const bool a1 = fast.verify_draft_token_dist(row.data(), V, q_ids[1], q_ids, q_probs, 2, p, r1);
        const bool a2 = again.verify_draft_token_dist(row.data(), V, q_ids[1], q_ids, q_probs, 2, p, r2);
        check(a1 == a2 && (a1 || r1 == r2), "rejection sampling is deterministic for a seed", c);
        if (!a1) {
            // The replacement comes from the top_k residual law, never from outside the top 20.
            int better = 0;
            for (int i = 0; i < V; ++i)
                if (std::isfinite(row[(size_t)i]) && row[(size_t)i] > row[(size_t)r1]) ++better;
            check(better < 20, "replacement lies inside the top_k candidates", c);
        }
    }
}

void report_cost() {
    // A Qwen-sized vocabulary at T = 1: most tokens lie within 30 logits of the maximum and survive the cutoff.
    const int V = 248320;
    std::mt19937 g(3);
    std::normal_distribution<float> spread(0.0f, 3.0f);
    std::vector<float> row((size_t)V);
    for (auto& x : row) x = spread(g);
    row[123] = 25.0f;
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 0.95f;
    p.top_k = 20;
    p.presence_penalty = 1.5f;
    Sampler fast(p, {});
    ReferenceSampler ref(p, {});
    const int n = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) (void)fast.sample_one(row.data(), V, p);
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) (void)ref.sample_one(row.data(), V, p);
    auto t2 = std::chrono::steady_clock::now();
    const double fast_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n;
    const double ref_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / n;
    std::printf("full-vocab row, V=%d, T=1, top_k=20, top_p=0.95, presence 1.5: %.2f ms (full sort %.2f ms)\n", V,
                fast_ms, ref_ms);
}

} // namespace

int main() {
    compare_streams();
    compare_rejection();
    report_cost();
    if (failures) {
        std::printf("%d FAILED\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
