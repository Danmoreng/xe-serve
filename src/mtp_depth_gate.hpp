// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
// Chooses the MTP draft depth token by token (XE_MTP_DEPTH_GATE=1; --mtp-k is then the upper limit).
//
// A verify step costs little more per extra row, so deep drafts pay when they are likely right and waste time when
// they are not. The drafter's own probability of the token it drew separates the two well: on Qwen4-35B-A3B with the
// 1207 sidecar, 95 % of the drafts drawn with probability >= 0.99 were accepted, but only 32-71 % of the others.
// The gate multiplies the acceptance rates of the drafts made so far and stops when the product falls below kStop.
//
// The choice depends only on draft tokens and probabilities and on past rounds, never on the target's distribution
// for the pending rows, so verification stays exact for greedy and sampled output.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace xe2 {

// Probability of the largest of n logits under a softmax over those n.
inline float top1_softmax(const float* logits, int n) {
    const float top = *std::max_element(logits, logits + n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += std::exp((double)logits[i] - top);
    return (float)(1.0 / sum);
}

class MtpDepthGate {
public:
    static constexpr double kStop = 0.31;
    static constexpr double kPriorWeight = 40.0;  // drafts the starting rates count for
    static constexpr double kMemory = 400.0;      // drafts after which older ones fade

    // Start of a round.
    void begin() { chain_ = 1.0; }

    // Adds a draft drawn with probability q and says whether another one is worth drafting.
    bool keep_going(float q) {
        chain_ *= rate(bucket(q));
        return chain_ >= kStop;
    }

    // q[0..drafted) are the probabilities passed to keep_going, `accepted` the length of the accepted prefix.
    // Drafts after the first rejected one were never judged.
    void on_round(const float* q, int drafted, int accepted) {
        for (int d = 0; d < std::min(drafted, accepted + 1); ++d) {
            Cell& c = cells_[bucket(q[d])];
            const double keep = c.n >= kMemory ? 1.0 - 1.0 / kMemory : 1.0;
            c.n = c.n * keep + 1.0;
            c.hits = c.hits * keep + (d < accepted ? 1.0 : 0.0);
        }
    }

    double rate(std::size_t b) const { return cells_[b].hits / cells_[b].n; }
    static std::size_t bucket(float q) {
        std::size_t b = 0;
        while (b < kEdges.size() && q >= kEdges[b]) ++b;
        return b;
    }

private:
    struct Cell { double hits, n; };
    static constexpr std::array<float, 4> kEdges{0.2f, 0.7f, 0.9f, 0.99f};
    static constexpr Cell prior(double p) { return {p * kPriorWeight, kPriorWeight}; }
    std::array<Cell, 5> cells_{prior(0.32), prior(0.50), prior(0.60), prior(0.66), prior(0.95)};
    double chain_ = 1.0;
};

}  // namespace xe2
