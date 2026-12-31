// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "minicpmo55_duplex.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <unordered_set>
#include <vector>

namespace xe2::mcpo_live {

// Validate the device result *before* inserting any -infinity masks.
// The generic sampler also supports already-masked CPU test distributions.
inline void check_raw_logits(std::span<const float> logits) {
    if (logits.empty()) throw std::runtime_error("MiniCPM-o: missing device logits");
    if (!std::all_of(logits.begin(), logits.end(), [](float f) { return std::isfinite(f); }))
        throw std::runtime_error("MiniCPM-o: non-finite device logits");
}

// Both protocols use the same bounded top-k/top-p transform. Their
// control masks, repetition histories and treatment of EOS differ.
template <class Draw>
int sample_filtered(std::span<float> logits, const MiniCPMO55TokenTable& t, std::span<const int> history,
                    bool greedy, Draw&& draw) {
    using Table = MiniCPMO55TokenTable;
    constexpr float masked = -std::numeric_limits<float>::infinity();
    constexpr int top_k = 100;
    std::unordered_set<int> unique;
    for (int id : history.last(std::min<size_t>(history.size(), 512))) {
        if (id >= 0 && id < t.endoftext && unique.insert(id).second) {
            float& f = logits[id];
            f = f > 0 ? f / 1.05f : f * 1.05f;
        }
    }
    if (greedy) {
        auto it = std::max_element(logits.begin(), logits.end());
        if (*it == masked) throw std::runtime_error("MiniCPM-o: all text logits masked");
        return static_cast<int>(it - logits.begin());
    }

    // A strict cutoff, preserving ties at rank 100. Keep the token which
    // first crosses p=0.8. The final CDF, like the first, is in ID order.
    struct Candidate {
        float logit;
        int id;
    };
    auto higher = [](const Candidate& a, const Candidate& b) {
        return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
    };
    std::vector<Candidate> k;
    k.reserve(top_k);
    for (int i = 0; i < Table::kLlmVocabSize; ++i) {
        if (logits[i] == masked || (k.size() == top_k && logits[i] <= k.front().logit)) continue;
        if (k.size() == top_k) {
            std::pop_heap(k.begin(), k.end(), higher);
            k.pop_back();
        }
        k.push_back({logits[i], i});
        std::push_heap(k.begin(), k.end(), higher);
    }
    if (k.empty()) throw std::runtime_error("MiniCPM-o: all text logits masked");
    if (k.size() == top_k) {
        const float cutoff = k.front().logit;
        k.clear();
        for (int i = 0; i < Table::kLlmVocabSize; ++i)
            if (logits[i] >= cutoff) k.push_back({logits[i], i});
    }
    std::sort(k.begin(), k.end(), higher);
    const float top = k.front().logit;
    double sum = 0;
    for (auto& c : k) {
        c.logit = std::exp((c.logit - top) / 0.7f);
        sum += c.logit;
    }
    double kept = 0;
    size_t n = 0;
    do {
        kept += k[n++].logit;
    } while (n < k.size() && kept <= 0.8 * sum);
    k.resize(n);
    std::sort(k.begin(), k.end(), [](auto& a, auto& b) { return a.id < b.id; });
    double u = draw() * kept;
    for (const auto& c : k)
        if ((u -= c.logit) < 0) return c.id;
    return k.back().id;
}

// cap_duplex.py and utils.StreamDecoder.decode at 360ce87c. The decision
// logits never pass through this sampler. draw() supplies a uniform on [0,1).
// Supplying it separately makes the number and order of draws testable.
template <class Draw>
int sample_spoken(std::span<float> logits, const MiniCPMO55NoFcController& controller,
                  std::span<const int> history, bool greedy, Draw&& draw) {
    using Table = MiniCPMO55TokenTable;
    const auto& t = controller.tokens();
    if (logits.size() != Table::kLlmVocabSize)
        throw std::invalid_argument("MiniCPM-o: wrong spoken vocabulary");
    constexpr float masked = -std::numeric_limits<float>::infinity();

    // Only the six boundary IDs and the strict decision mask apply to
    // the untruncated T=1 draw. The base tokenizer's bad_token_ids is empty.
    for (int id : t.nofc_slot_mask_ids()) logits[id] = masked;
    if (controller.config().strict_decision) logits[t.listen] = logits[t.speak] = masked;
    float maximum = masked;
    int best = -1;
    for (int i = 0; i < Table::kLlmVocabSize; ++i) {
        const auto f = logits[i];
        if (!std::isfinite(f) && f != masked) throw std::runtime_error("MiniCPM-o: invalid spoken logit");
        if (f > maximum) {
            best = i;
            maximum = f;
        }
    }
    if (best < 0) throw std::runtime_error("MiniCPM-o: no spoken logits");
    if (greedy) {
        if (best == t.chunk_eos) return best;
    } else {
        // Only EOS can win this first draw, so its CDF interval suffices.
        // Include all mass (even tokens removed by top-k or top-p below).
        double total = 0, before = 0, after = 0;
        for (int i = 0; i < Table::kLlmVocabSize; ++i) {
            if (i == t.chunk_eos) before = total;
            total += std::exp(logits[i] - maximum);
            if (i == t.chunk_eos) after = total;
        }
        const double pos = draw() * total;
        if (pos >= before && pos < after) return t.chunk_eos;
    }
    logits[t.chunk_eos] = masked;
    if (controller.config().mask_tts_pad) logits[t.tts_pad] = masked;
    return sample_filtered(logits, t, history, greedy, draw);
}

struct SpokenChunk {
    MiniCPMO55LsDecision decision;
    bool end = false;
    std::vector<int> speech, caption;
    std::vector<uint16_t> hidden;
};

// Backend may be the native engine or a scripted CPU trace. Every token is
// consumed exactly once, including turn_eos. Neither terminator owns a hidden row.
template <class Backend, class Next>
SpokenChunk spoken_track(Backend& engine, MiniCPMO55NoFcController& controller, Next&& next,
                         std::vector<int>* history = nullptr) {
    const int steps = controller.config().max_spoken_steps;
    if (steps < 2) throw std::invalid_argument("MiniCPM-o: no space for decision and terminator");
    const auto& t = controller.tokens();
    auto [listen, speak] = engine.read_last_listen_speak_logits();
    SpokenChunk chunk;
    chunk.decision = controller.decide(listen, speak);
    if (!chunk.decision.speak) {
        engine.prefill_tokens({t.listen, t.ai_spoken_slot_end, t.unit_end});
        return chunk;
    }
    engine.step_token(t.speak);
    std::vector<uint16_t> row;
    for (int j = 1; j < steps; ++j) {
        int id = j == steps - 1 ? t.chunk_eos : next();
        // Keep the sampled chunk terminator where possible. After turn_eos
        // reject all further content, even if a damaged distribution would
        // have started another slot. A discarded draw owns no KV/history.
        if (chunk.end && id != t.chunk_eos && id != t.chunk_tts_eos) id = t.chunk_eos;
        bool done = false;
        controller.on_spoken_token(id, done, chunk.end);
        if (done) {
            engine.prefill_tokens({id, t.ai_spoken_slot_end, t.unit_end});
            return chunk;
        }
        if (!controller.is_speech_eligible(id)) throw std::runtime_error("MiniCPM-o: invalid spoken control");
        engine.step_token(id);
        if (history && id < t.endoftext) {
            if (history->size() >= 512) history->erase(history->begin(), history->end() - 511);
            history->push_back(id);
        }
        if (controller.config().generate_audio) {
            engine.read_final_hidden_bf16(row);
            if (row.size() != 2048) throw std::runtime_error("MiniCPM-o: missing speech conditioning row");
            chunk.speech.push_back(id);
            chunk.hidden.insert(chunk.hidden.end(), row.begin(), row.end());
        }
        if (id < t.endoftext && controller.is_caption_visible(id)) chunk.caption.push_back(id);
    }
    throw std::logic_error("MiniCPM-o: missing spoken terminator");
}

} // namespace xe2::mcpo_live
