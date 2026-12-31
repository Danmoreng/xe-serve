// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xe2 {

struct SamplingParams {
    float temperature = 0.0f; // 0.0 => greedy argmax (exactness checks only)
    float top_p = 1.0f;       // HTTP [0, 1] (0 keeps the best token), CLI (0, 1]
    int   top_k = 0;          // 0 => disabled
    uint64_t seed = 42;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int penalty_last_n = 64; // default 64 (matches llama.cpp; 0 uses entire generated response for presence/frequency penalties)
    float repetition_penalty = 1.0f;
    int logprob_top = -1; // negative disables reporting, including for greedy decoding
    // Server-internal hard veto (not a client sampling knob): currently the reasoning close token
    // after a prompt that already closed reasoning. CPU selection must treat it as -inf.
    int suppressed_token_id = -1;
    // Engine-side loop guards (RFC #167): abort degenerate n-gram cycles with finish_reason
    // "repetition", and cap the wall-clock budget from admission to the last token with
    // finish_reason "timeout" (0 = unlimited). Both limits are opt-in.
    bool repetition_guard = false;
    int repetition_guard_window = 64; // tokens remembered for the repetition guard (>= 16)
    float max_generation_seconds = 0.0f;
    static constexpr size_t kMaxLogitBias = 1024;
    std::vector<std::pair<int32_t, float>> logit_bias; // sorted, unique token IDs

    bool reports_logprobs() const { return logprob_top >= 0; }
    bool has_history_penalties() const {
        return presence_penalty != 0.0f || frequency_penalty != 0.0f || repetition_penalty != 1.0f;
    }
    bool has_penalties() const {
        return has_history_penalties() || !logit_bias.empty();
    }
    bool vetoes(int id) const {
        if (id == suppressed_token_id) return true;
        const auto it = std::lower_bound(logit_bias.begin(), logit_bias.end(), id,
            [](const auto& entry, int token) { return entry.first < token; });
        return it != logit_bias.end() && it->first == id && it->second <= -100.0f;
    }
    bool needs_cpu_selection() const { return temperature > 0.0f || has_penalties() || reports_logprobs(); }
    // Penalties that can only lower a logit: a token outside a GPU top-K list then stays at or below the list's last
    // raw value, so the penalized row can be certified from the list alone (PenalizedTopK).
    bool penalties_only_lower() const {
        return has_history_penalties() && logit_bias.empty() && presence_penalty >= 0.0f && frequency_penalty >= 0.0f &&
               repetition_penalty >= 1.0f;
    }
    bool uses_gpu_topk() const {
        return temperature > 0.0f && !has_penalties() && !reports_logprobs() && top_k > 0 && top_k <= 64;
    }
};

class TokenPenaltyState {
    std::unordered_map<int, int> gen_counts_;
    std::unordered_set<int> repetition_seen_; // prompt plus generated tokens evicted from recent_
    std::vector<int> recent_; // ring allocated only for windowed presence/frequency penalties
    size_t oldest_recent_ = 0;

public:
    void seed_prompt(const std::vector<int>& prompt) {
        repetition_seen_.clear();
        repetition_seen_.insert(prompt.begin(), prompt.end());
    }
    void push_generated(int token) { ++gen_counts_[token]; }
    void pop_generated(int token) {
        auto it = gen_counts_.find(token);
        if (it != gen_counts_.end() && --it->second == 0) gen_counts_.erase(it);
    }
    void push_generated(int token, const SamplingParams& p) {
        push_generated(token);
        if (p.penalty_last_n <= 0 || (p.frequency_penalty == 0.0f && p.presence_penalty == 0.0f)) return;
        if (recent_.size() < static_cast<size_t>(p.penalty_last_n)) {
            recent_.push_back(token);
            return;
        }
        const int evicted = recent_[oldest_recent_];
        if (p.repetition_penalty != 1.0f) repetition_seen_.insert(evicted);
        pop_generated(evicted);
        recent_[oldest_recent_] = token;
        if (++oldest_recent_ == recent_.size()) oldest_recent_ = 0;
    }
    static float penalized(float logit, int count, const SamplingParams& p) {
        if (!std::isfinite(logit)) return logit;
        double v = logit;
        v = v > 0.0 ? v / p.repetition_penalty : v * p.repetition_penalty;
        if (count > 0) v -= p.presence_penalty + (double)p.frequency_penalty * count;
        constexpr double limit = std::numeric_limits<float>::max();
        return (float)std::clamp(v, -limit, limit);
    }
    // One token's logit after the history penalties: the value apply_to_logits() writes for it (logit_bias excluded).
    float penalized_logit(int token, float logit, const SamplingParams& p) const {
        const auto it = gen_counts_.find(token);
        if (it != gen_counts_.end()) return penalized(logit, it->second, p);
        if (p.repetition_penalty != 1.0f && repetition_seen_.contains(token)) return penalized(logit, 0, p);
        return logit;
    }
    void apply_to_logits(float* logits, int vocab, const SamplingParams& p) const {
        const auto adjust = [&](int token, int count) {
            if (token < 0 || token >= vocab) return;
            logits[token] = penalized(logits[token], count, p);
        };
        for (const auto& [token, count] : gen_counts_) adjust(token, count);
        if (p.repetition_penalty != 1.0f) {
            for (int token : repetition_seen_) {
                if (!gen_counts_.contains(token)) adjust(token, 0);
            }
        }
        for (auto [id, bias] : p.logit_bias) {
            if (id < 0 || id >= vocab) continue;
            if (bias <= -100.0f) logits[id] = -std::numeric_limits<float>::infinity();
            else if (std::isfinite(logits[id])) logits[id] += bias;
        }
    }
};

// Explicit CLI filter tracking (#575). A model card (e.g. NemoChonk generation_config absent ->
// min_p=0.005) supplies defaults; only filters actually passed on the command line may overwrite them.
inline constexpr uint32_t kSamplingFilterMinP = 1u << 0;
inline constexpr uint32_t kSamplingFilterPresencePenalty = 1u << 1;
inline constexpr uint32_t kSamplingFilterFrequencyPenalty = 1u << 2;
inline constexpr uint32_t kSamplingFilterRepetitionPenalty = 1u << 3;
inline constexpr uint32_t kSamplingFilterPenaltyLastN = 1u << 4;
inline constexpr uint32_t kSamplingFilterRepetitionGuard = 1u << 5;
inline constexpr uint32_t kSamplingFilterRepetitionGuardWindow = 1u << 6;
inline constexpr uint32_t kSamplingFilterMaxGenerationSeconds = 1u << 7;
inline constexpr uint32_t kSamplingFilterLogitBias = 1u << 8;
inline constexpr uint32_t kSamplingFilterAll = (1u << 9) - 1u;

struct SamplingFilterOption {
    const char* json_name;
    std::string_view flag;
    float SamplingParams::* field;
    double minimum;
    double maximum;
    bool exclusive_min;
    const char* interval;
    uint32_t explicit_bit;

    bool accepts(double value) const {
        return std::isfinite(value) && value >= minimum && value <= maximum &&
               (!exclusive_min || static_cast<float>(value) > minimum);
    }
};

inline constexpr std::array sampling_filter_options{
    SamplingFilterOption{"min_p", "--min-p", &SamplingParams::min_p, 0, 1, false, "[0, 1]", kSamplingFilterMinP},
    SamplingFilterOption{"presence_penalty", "--presence-penalty", &SamplingParams::presence_penalty, -2, 2, false, "[-2, 2]",
                         kSamplingFilterPresencePenalty},
    SamplingFilterOption{"frequency_penalty", "--frequency-penalty", &SamplingParams::frequency_penalty, -2, 2, false, "[-2, 2]",
                         kSamplingFilterFrequencyPenalty},
    SamplingFilterOption{"repetition_penalty", "--repetition-penalty", &SamplingParams::repetition_penalty, 0, 10, true, "(0, 10]",
                         kSamplingFilterRepetitionPenalty},
};

inline const SamplingFilterOption* sampling_filter_for_flag(std::string_view flag) {
    const auto it = std::ranges::find(sampling_filter_options, flag, &SamplingFilterOption::flag);
    return it == sampling_filter_options.end() ? nullptr : &*it;
}

// Copy only filters selected in `explicit_mask` (default: all). Fields absent from the mask keep `to`'s
// existing model-card value.
inline void copy_sampling_filters(const SamplingParams& from, SamplingParams& to,
                                  uint32_t explicit_mask = kSamplingFilterAll) {
    for (const auto& option : sampling_filter_options) {
        if (explicit_mask & option.explicit_bit) to.*option.field = from.*option.field;
    }
    if (explicit_mask & kSamplingFilterPenaltyLastN) to.penalty_last_n = from.penalty_last_n;
    if (explicit_mask & kSamplingFilterRepetitionGuard) to.repetition_guard = from.repetition_guard;
    if (explicit_mask & kSamplingFilterRepetitionGuardWindow) to.repetition_guard_window = from.repetition_guard_window;
    if (explicit_mask & kSamplingFilterMaxGenerationSeconds) to.max_generation_seconds = from.max_generation_seconds;
    if (explicit_mask & kSamplingFilterLogitBias) to.logit_bias = from.logit_bias;
}

} // namespace xe2
