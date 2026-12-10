// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Reference full-vocabulary sampler for the sampler tests: Sampler::sample_one as it was before build_dist learned
// the partial sort (top_k) and the sort-free nucleus (top_p), kept verbatim so both can be checked against it.
#pragma once
#include "../src/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace xe2 {

// The sampling path as it was before both: penalties, the filtered law built with a full std::sort,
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

}  // namespace xe2
