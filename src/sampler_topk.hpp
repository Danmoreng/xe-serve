// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "sampling_params.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace xe2 {

// What an engine's GPU top-p readback returns: the topk kernels plus kernels/xe2_ops.cl logit_mass_f32_stage1/2.
struct GpuTop64Mass {
    static constexpr int K = 64;
    static constexpr int kMassWorkGroups = 128;  // logit_mass_f32_stage1 grid (256 lanes each); see logit_mass_rel_bound
    float val[K];           // the K largest logits, value descending, ties by lower id
    int idx[K];
    float mass = 0.0f;         // float sum of exp((v - max) / T) over finite v > max - 30 T
    bool row_has_nan = false;  // the top-k order is then not trusted
};

// Bound on |M_ref - M_gpu| / M_gpu, where M_ref is the double sum sample_one forms (weights by CPU expf, descending
// order) and M_gpu the float GpuTop64Mass::mass of the same row. Every weight is positive, so a float sum along any
// binary tree in which no term passes more than d roundings is within gamma_d = d u / (1 - d u) of its exact value
// (u = 2^-24). The kernels give d = (L - 1) + 15 + 15 (stage 1: L = ceil(V / (num_wg * 256)) terms per lane in
// order, then two 16-value sub-group sums, each at most 15 roundings deep in any order) + (L2 - 1) + 15 + 15
// (stage 2, L2 = ceil(num_wg / 256)). Each GPU weight differs from the CPU expf weight by at most 4 ulp <= 8u
// relative (OpenCL exp <= 3 ulp, glibc expf < 1 ulp; the argument (v - max) * (1 / T) rounds identically). A
// contracted cutoff may move terms of weight < 1e-13 in or out, and M >= 1 (the maximum contributes exp(0) = 1):
// V * 1e-13 relative. The double reference sum adds V * 2^-53. Second-order terms are covered by the 1.01 factor.
inline double logit_mass_rel_bound(int V, int num_wg = GpuTop64Mass::kMassWorkGroups) {
    const double u = 0x1p-24;
    const long lanes = (long)num_wg * 256;
    const long L = (V + lanes - 1) / lanes, L2 = (num_wg + 255) / 256;
    const double d = (double)((L - 1) + 30 + (L2 - 1) + 30);
    const double gamma = d * u / (1.0 - d * u);
    return 1.01 * (gamma + 8.0 * u + (double)V * 1e-13 + (double)V * 0x1p-53);
}

// A vocabulary row after presence / frequency / repetition penalties, from the GPU top-K list of the raw row.
// `tail_bound` is the smallest raw logit of the list: no unlisted token is above it, and penalties_only_lower() keeps it
// that way after the penalties. The penalized list holds the whole answer when nothing at `tail_bound` could enter it:
//   greedy:  the best penalized logit is strictly greater;
//   sampled: also the top_k-th penalized weight is strictly greater, or `tail_bound` is below the 30 T cutoff.
struct PenalizedTopK {
    std::vector<float> val; // penalized logits in list order
    int best = -1;          // position of the largest one, ties by lower id

    static bool eligible(const SamplingParams& p) {
        return p.penalties_only_lower() && !p.reports_logprobs() && p.suppressed_token_id < 0 &&
               (p.temperature <= 0.0f || (p.top_k > 0 && p.top_k <= GpuTop64Mass::K));
    }

    // false: not proven, use the full row.
    bool build(const TokenPenaltyState& state, const float* raw, const int* ids, int K, float tail_bound,
               const SamplingParams& p) {
        if (!eligible(p)) throw std::logic_error("PenalizedTopK: unsupported sampling settings");
        if (K <= 0 || !std::isfinite(tail_bound)) return false;
        val.resize((size_t)K);
        best = -1;
        for (int i = 0; i < K; ++i) {
            const float v = val[(size_t)i] = state.penalized_logit(ids[i], raw[i], p);
            if (!std::isfinite(v)) return false;
            if (best < 0 || v > val[(size_t)best] || (v == val[(size_t)best] && ids[i] < ids[best])) best = i;
        }
        const float mx = val[(size_t)best];
        if (!(mx > tail_bound)) return false;
        if (p.temperature <= 0.0f) return true;
        const float inv_t = 1.0f / p.temperature;
        if (!std::isfinite(inv_t)) return false;
        if (tail_bound <= mx - 30.0f * p.temperature) return true;
        if (p.top_k > K) return false;
        rank_ = val;
        const auto kth = rank_.begin() + (p.top_k - 1);
        std::nth_element(rank_.begin(), kth, rank_.end(), std::greater<float>());
        return std::exp((*kth - mx) * inv_t) > std::exp((tail_bound - mx) * inv_t);
    }

private:
    std::vector<float> rank_;
};

} // namespace xe2
