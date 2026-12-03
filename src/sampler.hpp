#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace xe2 {

struct SamplingParams {
    float temperature = 0.0f; // 0.0 => greedy argmax (exactness checks only)
    float top_p = 1.0f;       // (0, 1]
    int   top_k = 0;          // 0 => disabled
    uint64_t seed = 42;
};

class Sampler {
    std::mt19937_64 rng_;
    std::vector<std::pair<int, float>> active_;

    // Exact argmax matching GPU kernels (strictly finite preference, tie-break lowest index).
    static int argmax_finite(const float* logits, int V) {
        int best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            if (std::isfinite(v) && v > best_v) {
                best_v = v;
                best = i;
            }
        }
        return best;
    }

    // Build normalized target distribution over finite logits > max - 20*T
    // (exp(-20) = 2.06e-9, well below FP32 mantissa precision).
    // Applies optional top_k and top_p filtering identically to HuggingFace/vLLM.
    void build_dist(const float* logits, int V, const SamplingParams& p) {
        active_.clear();
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            if (std::isfinite(v) && v > mx) mx = v;
        }
        if (!std::isfinite(mx)) {
            active_.emplace_back(0, 1.0f);
            return;
        }
        const float inv_t = 1.0f / p.temperature;
        const float cutoff = mx - 20.0f * p.temperature;
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            if (std::isfinite(v) && v > cutoff) {
                active_.emplace_back(i, std::exp((v - mx) * inv_t));
            }
        }
        if (active_.empty()) {
            active_.emplace_back(argmax_finite(logits, V), 1.0f);
            return;
        }
        bool need_sort = (p.top_k > 0 && p.top_k < (int)active_.size()) || (p.top_p < 1.0f);
        if (need_sort) {
            std::sort(active_.begin(), active_.end(),
                      [](const auto& a, const auto& b) {
                          return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
                      });
            if (p.top_k > 0 && p.top_k < (int)active_.size()) {
                active_.resize((size_t)p.top_k);
            }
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

    int draw_from_active() {
        double tot = 0.0;
        for (const auto& kv : active_) tot += kv.second;
        if (tot <= 0.0) return active_[0].first;
        std::uniform_real_distribution<double> uni(0.0, tot);
        double r = uni(rng_);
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
    explicit Sampler(uint64_t seed = 42) : rng_(seed) { active_.reserve(1024); }

    int sample_one(const float* logits, int V, const SamplingParams& p) {
        if (p.temperature <= 0.0f) {
            return argmax_finite(logits, V);
        }
        build_dist(logits, V, p);
        return draw_from_active();
    }

    // Exact lossless Target-Sample Matching against a point-mass draft candidate:
    //   Draw sampled ~ p_target(logits).
    //   Accept iff sampled == draft_tok; otherwise emit sampled.
    // Properties:
    //   1. Marginal output distribution is identically p_target (zero division / residual drift).
    //   2. Acceptance rate equals p_target(draft_tok) (optimal for any deterministic/argmax draft).
    //   3. Consumes exactly 1 RNG draw per output position -> when target verify logits are
    //      M-invariant (verified ndiff=0 on Inkling-2-Mini M=1..14), speculative decode produces
    //      the exact same token stream bit-for-bit as serial decode for the same seed. When target
    //      reduction splits vary with batch max_pos (e.g., Gemma-4 FlashDecoding split boundaries),
    //      the marginal output distribution remains exact while tie-adjacent draws may differ.
    bool verify_draft_token(const float* logits, int V, int draft_tok,
                            const SamplingParams& p, int& replacement_tok) {
        int sampled = sample_one(logits, V, p);
        if (sampled == draft_tok) return true;
        replacement_tok = sampled;
        return false;
    }
};

} // namespace xe2
