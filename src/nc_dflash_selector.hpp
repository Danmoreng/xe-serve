// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "nc_dflash_tree.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {
namespace nc_dflash_detail {

inline constexpr int kRank = 256;
inline constexpr int kTop = 32;
inline constexpr int kVocab = 262144;

inline float widen(uint16_t x) {
    return std::bit_cast<float>(static_cast<uint32_t>(x) << 16);
}

// Round to nearest BF16, ties to even. Preserve non-finites for the score check.
inline float round_bf16(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) return x;
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return std::bit_cast<float>(bits & 0xffff0000u);
}

// Both walks rescore the same top-32 head row for a particular predecessor.
// A branch changes the predecessor codebook row, not the draft hidden state.
inline int select_row(std::span<const uint16_t> pred, std::span<const uint16_t> succ, int prev,
                      const uint16_t* h, const float* logits, const int* ids, int count, float* scores = nullptr) {
    const size_t vocab = pred.size() / kRank;
    if (pred.size() != succ.size() || pred.size() % kRank != 0 || prev < 0 ||
        static_cast<size_t>(prev) >= vocab || count <= 0 || count > kTop || !h || !logits || !ids)
        throw std::invalid_argument("NemoChonk DFlash2: invalid selector row");

    const auto* a = pred.data() + static_cast<size_t>(prev) * kRank;
    float gated[kRank];
    for (int j = 0; j < kRank; ++j) gated[j] = round_bf16(widen(a[j]) * widen(h[j]));

    float best = 0.f;
    int winner = -1;
    for (int i = 0; i < count; ++i) {
        if (ids[i] < 0 || static_cast<size_t>(ids[i]) >= vocab)
            throw std::invalid_argument("NemoChonk DFlash2: candidate ID outside codebook");
        const auto* b = succ.data() + static_cast<size_t>(ids[i]) * kRank;

        // Match the reference reduction: two four-element dots per lane,
        // followed by a 32-lane tree. No scaling or softcap in the Nano head.
        float lanes[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int j = lane * 8;
            float lo = gated[j] * widen(b[j]);
            float hi = gated[j + 4] * widen(b[j + 4]);
            for (int k = 1; k < 4; ++k) {
                lo = std::fma(gated[j + k], widen(b[j + k]), lo);
                hi = std::fma(gated[j + k + 4], widen(b[j + k + 4]), hi);
            }
            lanes[lane] = lo + hi;
        }
        for (int step = 16; step; step /= 2)
            for (int j = 0; j < step; ++j) lanes[j] += lanes[j + step];
        const float score = round_bf16(round_bf16(logits[i]) + round_bf16(lanes[0]));
        if (!std::isfinite(score)) throw std::runtime_error("NemoChonk DFlash2: non-finite selector score");
        if (scores) scores[i] = score;
        if (winner == -1 || score > best) {  // Ties preserve the earlier head rank.
            winner = ids[i];
            best = score;
        }
    }
    return winner;
}

// TensorFold 8x4 best-first walk. Each node enters the frontier only after
// its parent has been emitted, so every prefix is a valid verification tree.
// Restricting both branching factors to 1 gives the confidence-limited chain.
template<bool Branch, class Rows>
NcDFlashTree walk(std::span<const uint16_t> pred, std::span<const uint16_t> succ, int anchor,
                  const uint16_t* hidden, int count, const Rows& rows, float min_conf, float temperature,
                  const NcDFlashDraw& draw = {}) {
    if (!hidden || count < 1 || count > NcDFlashTree::capacity || std::size(rows) < static_cast<size_t>(count) ||
        !(min_conf >= 0.f && min_conf <= 1.f) || !std::isfinite(temperature) || temperature < 0.f)
        throw std::invalid_argument("NemoChonk DFlash2: invalid selector walk");
    const float inv_t = temperature == 0.f ? 1.f : 1.f / std::max(temperature, 1.e-6f);
    constexpr int root_width = Branch ? 8 : 1;
    constexpr int deep_width = Branch ? 4 : 1;
    struct Candidate {
        int token, parent, depth;
        float prob; // Negative marks a vacant slot.
    };
    // At most eight insertions for the root and four for each later step.
    Candidate pending[root_width + (NcDFlashTree::capacity - 1) * deep_width];
    int used = 0;
    NcDFlashTree out;
    Candidate parent{anchor, -1, 0, 1.f};
    while (out.count < count) {
        const auto& row = rows[parent.depth];
        if (row.count < kTop || std::size(row.idx) < static_cast<size_t>(row.count) ||
            std::size(row.val) < static_cast<size_t>(row.count))
            throw std::invalid_argument("NemoChonk DFlash2: invalid selector head row");
        float scores[kTop], p[kTop];
        select_row(pred, succ, parent.token, hidden + kRank * parent.depth, std::data(row.val),
                   std::data(row.idx), kTop, scores);
        const int peak_idx = static_cast<int>(std::max_element(scores, scores + kTop) - scores);
        const float peak = scores[peak_idx];
        float sum = 0.f;
        for (int i = 0; i < kTop; ++i) {
            p[i] = std::exp((scores[i] - peak) * inv_t);
            sum += p[i];
        }
        if constexpr (!Branch) {
            if (draw) {
                // Stop *before* sampling. Dropping an unlikely token after the
                // draw would condition q without telling the verifier.
                if (out.count && parent.prob / sum < min_conf) break;
                const auto* ids = std::data(row.idx);
                const int tok = draw(scores, ids, kTop);
                const auto* found = std::find(ids, ids + kTop, tok);
                if (found == ids + kTop) throw std::logic_error("DFlash2 proposal outside selector support");
                const int node = out.count++;
                parent = {tok, node - 1, node + 1, parent.prob * (p[found - ids] / sum)};
                out.tokens[node] = tok;
                out.parents[node] = node - 1;
                out.depths[node] = node + 1;
                out.probs[node] = parent.prob;
                continue;
            }
        }
        for (int j = 0; j < (out.count == 0 ? root_width : deep_width); ++j) {
            // Strict comparison retains the earlier head rank on ties.
            // Chain argmax precedes exp() to retain the original winner even
            // when two distinct logits yield identical rounded probabilities.
            const int i = Branch ? static_cast<int>(std::max_element(p, p + kTop) - p) : peak_idx;
            const float cp = parent.prob * (p[i] / sum);
            if (p[i] <= 0.f || (cp < min_conf && (out.count || j))) break;
            p[i] = 0.f;
            int slot = 0;
            while (slot < used && pending[slot].prob >= 0.f) ++slot;
            if (slot == used) ++used;
            pending[slot] = {row.idx[i], out.count - 1, parent.depth + 1, cp};
        }
        // Descending path probability, then shallower depth, then first
        // occupied frontier slot. A popped slot is reused on the next step.
        int best = -1;
        for (int i = 0; i < used; ++i) {
            const auto& c = pending[i];
            if (c.prob < 0.f) continue;
            if (best < 0 || c.prob > pending[best].prob ||
                (c.prob == pending[best].prob && c.depth < pending[best].depth)) best = i;
        }
        if (best < 0) break;
        parent = pending[best];
        pending[best].prob = -1.f;
        const int node = out.count++;
        out.tokens[node] = parent.token;
        out.parents[node] = parent.parent;
        out.depths[node] = parent.depth;
        out.probs[node] = parent.prob;
    }
    return out;
}

} // namespace nc_dflash_detail

class NcDFlashSelector {
    std::vector<uint16_t> pred_, succ_;

public:
    explicit NcDFlashSelector(const SafetensorsStore& st) {
        using namespace nc_dflash_detail;
        const auto get_book = [&](const char* name) -> const TensorView& {
            const auto& t = st.get(name);
            if (t.dtype != "BF16" || t.shape != std::vector<int64_t>{kVocab, kRank} ||
                t.nbytes != static_cast<size_t>(kVocab) * kRank * sizeof(uint16_t))
                throw std::runtime_error(std::string("NemoChonk DFlash2: invalid codebook ") + name);
            return t;
        };
        const auto& pred = get_book("candidate_selector.predecessor_codebook");
        const auto& succ = get_book("candidate_selector.successor_codebook");
        pred_.resize(pred.nbytes / sizeof(uint16_t));
        succ_.resize(succ.nbytes / sizeof(uint16_t));
        st.read_tensor(pred, pred_.data());
        st.read_tensor(succ, succ_.data());
    }

    int select(int prev, const uint16_t* h, const float* logits, const int* ids, int count) const {
        return nc_dflash_detail::select_row(pred_, succ_, prev, h, logits, ids, count);
    }

    template<class Rows>
    NcDFlashTree tree(int anchor, const uint16_t* hidden, int count, const Rows& rows,
                      float min_conf = .01f, float temperature = 1.f) const {
        return nc_dflash_detail::walk<true>(pred_, succ_, anchor, hidden, count, rows, min_conf, temperature);
    }

    template<class Rows>
    NcDFlashTree chain(int anchor, const uint16_t* hidden, int count, const Rows& rows,
                       float min_conf = 0.f, float temperature = 1.f, const NcDFlashDraw& draw = {}) const {
        return nc_dflash_detail::walk<false>(pred_, succ_, anchor, hidden, count, rows, min_conf, temperature, draw);
    }
};
} // namespace xe2
