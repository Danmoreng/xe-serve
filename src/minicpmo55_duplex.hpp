// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "minicpmo55_canvas.hpp"
#include "minicpmo55_manifest.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace xe2 {

// Binary FP32 listen/speak decision (Sections 7.1, 7.2, Appendix F.3).
// Computes p_speak = softmax_fp32([logit_listen, logit_speak])[1] with stable max subtraction,
// converts to double for host threshold comparison so 0.3 is not pre-rounded to float, and treats
// exact equality as LISTEN (speak strictly when p_speak > threshold).
struct MiniCPMO55LsDecision {
    bool speak = false;
    double p_speak = 0.0;
    int32_t selected_token = 0;
    bool forced_listen = false;
    bool locked_continuation = false;
};

inline MiniCPMO55LsDecision evaluate_minicpmo55_ls_decision(float logit_listen,
                                                            float logit_speak,
                                                            double threshold,
                                                            bool open_turn,
                                                            bool turn_interrupted,
                                                            int remaining_force_listen,
                                                            bool revised_open_turn_priority,
                                                            const MiniCPMO55TokenTable& tok) {
    if (!std::isfinite(logit_listen) || !std::isfinite(logit_speak)) {
        throw std::runtime_error("MiniCPM-o 5.5: non-finite listen/speak decision logits");
    }
    const float m = std::max(logit_listen, logit_speak);
    const float el = std::exp(logit_listen - m);
    const float es = std::exp(logit_speak - m);
    const float pf = es / (el + es);
    const double p_speak = static_cast<double>(pf);

    MiniCPMO55LsDecision d;
    d.p_speak = p_speak;

    // FC revised protocol: an open uninterrupted turn always locks to SPEAK even during force_listen_count.
    // No-FC protocol: force_listen applies first, then uninterrupted open turn locks to SPEAK.
    if (revised_open_turn_priority) {
        if (open_turn && !turn_interrupted) {
            d.speak = true;
            d.locked_continuation = true;
        } else if (remaining_force_listen > 0) {
            d.speak = false;
            d.forced_listen = true;
        } else {
            d.speak = (p_speak > threshold);
        }
    } else {
        if (remaining_force_listen > 0) {
            d.speak = false;
            d.forced_listen = true;
        } else if (open_turn && !turn_interrupted) {
            d.speak = true;
            d.locked_continuation = true;
        } else {
            d.speak = (p_speak > threshold);
        }
    }
    d.selected_token = d.speak ? tok.speak : tok.listen;
    return d;
}

// Speech conditioning pair retained for Talker synthesis (Section 8.1).
// Stores owned post-final-norm BF16[2048] row aligned with the consumed token_id.
struct MiniCPMO55SpeechPair {
    uint64_t session_id = 0;
    uint64_t epoch = 0;
    uint64_t unit_index = 0;
    uint64_t turn_id = 0;
    int position = 0;
    int32_t token_id = 0;
    bool is_turn_end = false;
    std::vector<uint16_t> norm_hidden_bf16; // 2048 elements
};

// Exact eager Talker acoustic chunk sampler (Section 8.2 item 3).
// - Full 6,562-code vocabulary (NO top-k / top-p truncation).
// - Divide FP32 logits by temperature (default 0.8).
// - For t > 0: count repeats in chunk_tokens[max(0, t-16)..t) (THIS chunk only, reset every chunk!).
//   Multiply negative logits by 1.05^count, divide nonnegative logits by 1.05^count.
// - Mask acoustic EOS (6561) while t < min_new_tokens.
// - FP32 softmax + single multinomial draw.
struct MiniCPMO55TalkerSampleParams {
    float temperature = 0.8f;
    float repeat_penalty = 1.05f;
    int repeat_window = 16;
    int acoustic_vocab_size = 6562;
    int acoustic_eos_id = 6561;
};

inline std::vector<float> compute_talker_step_probs(const float* raw_logits,
                                                    const std::vector<int32_t>& chunk_tokens_so_far,
                                                    int step_t,
                                                    int min_new_tokens,
                                                    const MiniCPMO55TalkerSampleParams& p) {
    const int V = p.acoustic_vocab_size;
    std::vector<float> adj(static_cast<size_t>(V));
    const float inv_temp = (p.temperature > 0.0f) ? (1.0f / p.temperature) : 1.0f;
    for (int i = 0; i < V; ++i) {
        if (!std::isfinite(raw_logits[i])) {
            throw std::runtime_error("MiniCPM-o 5.5 Talker: non-finite acoustic logit");
        }
        adj[static_cast<size_t>(i)] = raw_logits[i] * inv_temp;
    }

    if (step_t > 0 && p.repeat_penalty != 1.0f && !chunk_tokens_so_far.empty()) {
        const int end_i = std::min(step_t, static_cast<int>(chunk_tokens_so_far.size()));
        const int start_i = std::max(0, end_i - p.repeat_window);
        std::unordered_map<int32_t, int> counts;
        for (int i = start_i; i < end_i; ++i) {
            const int32_t c = chunk_tokens_so_far[static_cast<size_t>(i)];
            if (c >= 0 && c < V) counts[c] += 1;
        }
        for (const auto& [code, cnt] : counts) {
            const float factor = std::pow(p.repeat_penalty, static_cast<float>(cnt));
            float& val = adj[static_cast<size_t>(code)];
            val = (val < 0.0f) ? (val * factor) : (val / factor);
        }
    }

    if (step_t < min_new_tokens && p.acoustic_eos_id >= 0 && p.acoustic_eos_id < V) {
        adj[static_cast<size_t>(p.acoustic_eos_id)] = -std::numeric_limits<float>::infinity();
    }

    float mx = -std::numeric_limits<float>::infinity();
    for (float v : adj) if (v > mx) mx = v;
    if (!std::isfinite(mx)) {
        throw std::runtime_error("MiniCPM-o 5.5 Talker: all acoustic logits masked");
    }
    double sum = 0.0;
    std::vector<float> probs(static_cast<size_t>(V), 0.0f);
    for (int i = 0; i < V; ++i) {
        if (std::isfinite(adj[static_cast<size_t>(i)])) {
            const float e = std::exp(adj[static_cast<size_t>(i)] - mx);
            probs[static_cast<size_t>(i)] = e;
            sum += static_cast<double>(e);
        }
    }
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (float& pr : probs) pr *= inv_sum;
    return probs;
}

inline int32_t sample_talker_step(const float* raw_logits,
                                  const std::vector<int32_t>& chunk_tokens_so_far,
                                  int step_t,
                                  int min_new_tokens,
                                  const MiniCPMO55TalkerSampleParams& p,
                                  std::mt19937_64& rng) {
    const std::vector<float> probs = compute_talker_step_probs(raw_logits, chunk_tokens_so_far, step_t, min_new_tokens, p);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double u = uni(rng);
    double cdf = 0.0;
    int32_t last_valid = 0;
    for (int i = 0; i < p.acoustic_vocab_size; ++i) {
        if (probs[static_cast<size_t>(i)] > 0.0f) {
            last_valid = i;
            cdf += static_cast<double>(probs[static_cast<size_t>(i)]);
            if (u < cdf) return i;
        }
    }
    return last_valid;
}

// Distinct No-FC vs FC Token2wav streaming flush policy (Section 8.2 table).
struct MiniCPMO55Token2WavFlushPolicy {
    bool fc_mode = false;
    int chunk_size = 25;
    int prelook_size = 3;
    int silence_code = 4218;
    int silence_prefix_count = 3;

    bool first_flush_done = false;
    bool initial_mel_floor_armed = true;
    std::vector<int32_t> buffered_codes;

    void reset_turn() {
        first_flush_done = false;
        initial_mel_floor_armed = true;
        buffered_codes.clear();
        buffered_codes.assign(static_cast<size_t>(silence_prefix_count), silence_code);
    }

    struct FlushBatch {
        std::vector<int32_t> emit_codes;
        bool is_final = false;
        bool pad_audio_left_to_1s = false;
        bool apply_initial_mel_floor = false;
    };

    // Push newly generated S3 codes from Talker and return zero or one flush batch.
    std::optional<FlushBatch> push_codes(const std::vector<int32_t>& new_codes, bool is_turn_end) {
        if (buffered_codes.empty() && !first_flush_done) {
            buffered_codes.assign(static_cast<size_t>(silence_prefix_count), silence_code);
        }
        buffered_codes.insert(buffered_codes.end(), new_codes.begin(), new_codes.end());

        const int min_first = fc_mode ? 0 : 10;
        const int need_for_stream = chunk_size + prelook_size; // 28 codes (25 + 3 lookahead)

        if (!is_turn_end) {
            if (!first_flush_done && !fc_mode && static_cast<int>(buffered_codes.size()) < min_first) {
                return std::nullopt;
            }
            if (static_cast<int>(buffered_codes.size()) >= need_for_stream) {
                FlushBatch b;
                b.emit_codes.assign(buffered_codes.begin(), buffered_codes.begin() + need_for_stream);
                b.is_final = false;
                b.pad_audio_left_to_1s = (!fc_mode);
                b.apply_initial_mel_floor = fc_mode ? initial_mel_floor_armed : true;
                initial_mel_floor_armed = false;
                // Keep lookahead codes across calls!
                buffered_codes.erase(buffered_codes.begin(), buffered_codes.begin() + chunk_size);
                first_flush_done = true;
                return b;
            }
            return std::nullopt;
        }

        // Final turn flush
        if (buffered_codes.empty()) {
            if (!fc_mode) {
                FlushBatch b;
                b.is_final = true;
                b.apply_initial_mel_floor = true;
                first_flush_done = true;
                return b;
            }
            return std::nullopt;
        }
        if (!fc_mode && !first_flush_done && static_cast<int>(buffered_codes.size()) < 8) {
            while (static_cast<int>(buffered_codes.size()) < 8) {
                buffered_codes.push_back(silence_code);
            }
        }
        FlushBatch b;
        b.emit_codes = std::move(buffered_codes);
        buffered_codes.clear();
        b.is_final = true;
        b.pad_audio_left_to_1s = false;
        b.apply_initial_mel_floor = fc_mode ? initial_mel_floor_armed : true;
        initial_mel_floor_armed = false;
        first_flush_done = true;
        return b;
    }
};

// No-FC Conversation Duplex Controller (Section 7.1 + Section 9.2 + Appendix F.4).
class MiniCPMO55NoFcController {
public:
    struct Config {
        double ls_threshold = 0.3;
        int force_listen_count = 0;
        int max_spoken_steps = 20; // Includes decision + reserved forced <|chunk_eos|>
        bool mask_tts_pad = true;
        bool strict_decision = true;
        bool generate_audio = true;
    };

    struct InterruptAck {
        uint64_t retired_epoch = 0;
        uint64_t new_epoch = 0;
        std::string last_committed_input_id;
        std::string recovery; // "closed_unit" | "restored_snapshot" | "already_retired"
    };

    struct Snapshot {
        bool open_turn = false;
        bool turn_interrupted = false;
        int remaining_force_listen = 0;
        uint64_t unit_index = 0;
        uint64_t turn_id = 0;
        std::string last_committed_input_id;
    };

    MiniCPMO55NoFcController(MiniCPMO55TokenTable tokens, Config cfg)
        : tok_(tokens), cfg_(cfg), remaining_force_listen_(cfg.force_listen_count) {}

    void reset() {
        open_turn_ = false;
        turn_interrupted_ = false;
        remaining_force_listen_ = cfg_.force_listen_count;
        unit_index_ = 0;
        turn_id_ = 0;
        epoch_ = 1;
        last_committed_input_id_.clear();
    }

    Snapshot snapshot() const {
        return {open_turn_, turn_interrupted_, remaining_force_listen_, unit_index_, turn_id_, last_committed_input_id_};
    }

    void restore(const Snapshot& s) {
        open_turn_ = s.open_turn;
        turn_interrupted_ = s.turn_interrupted;
        remaining_force_listen_ = s.remaining_force_listen;
        unit_index_ = s.unit_index;
        turn_id_ = s.turn_id;
        last_committed_input_id_ = s.last_committed_input_id;
    }

    // Reserve worst-case rows for one no-FC unit (Section 11.2):
    //   prefill_rows + max_spoken_steps + 2 (</ai_spoken_slot>, </unit>)
    int max_unit_rows(int prefill_rows) const {
        return prefill_rows + cfg_.max_spoken_steps + 2;
    }

    // Evaluate decision at the opening <ai_spoken_slot> logits.
    MiniCPMO55LsDecision decide(float logit_listen, float logit_speak) {
        auto d = evaluate_minicpmo55_ls_decision(logit_listen, logit_speak, cfg_.ls_threshold,
                                                 open_turn_, turn_interrupted_,
                                                 remaining_force_listen_, /*revised_open_turn_priority=*/false, tok_);
        if (remaining_force_listen_ > 0) --remaining_force_listen_;
        if (d.speak) {
            if (!open_turn_) {
                ++turn_id_;
                open_turn_ = true;
            }
            turn_interrupted_ = false;
        }
        return d;
    }

    // Forbidden token IDs during no-FC spoken generation after step 0 (Section 7.1 item 6).
    std::vector<int32_t> step_forbidden_ids() const {
        std::vector<int32_t> mask;
        for (int32_t id : tok_.nofc_slot_mask_ids()) mask.push_back(id);
        if (cfg_.strict_decision) {
            mask.push_back(tok_.listen);
            mask.push_back(tok_.speak);
        }
        if (cfg_.mask_tts_pad) {
            mask.push_back(tok_.tts_pad);
        }
        return mask;
    }

    // Eligibility for Talker speech state collection (Section 8.1):
    // Excludes decision (<|listen|>/<|speak|>) and chunk terminators (<|chunk_eos|>/<|chunk_tts_eos|>);
    // INCLUDES <|turn_eos|> with its hidden state and validates ID < 248144!
    bool is_speech_eligible(int32_t id) const {
        if (id == tok_.listen || id == tok_.speak ||
            id == tok_.chunk_eos || id == tok_.chunk_tts_eos ||
            id == tok_.ai_spoken_slot_end || id == tok_.unit_end) {
            return false;
        }
        if (!tok_.is_valid_tts_text_id(id)) {
            throw std::runtime_error("MiniCPM-o 5.5: unexpected 5.5 slot/event token ID " +
                                     std::to_string(id) + " in spoken speech stream (TTS vocab limit 248144)");
        }
        return true;
    }

    bool is_caption_visible(int32_t id) const {
        if (!is_speech_eligible(id)) return false;
        return id != tok_.turn_eos && id != tok_.tts_pad && id != tok_.tts_bos && id != tok_.tts_eos;
    }

    void on_spoken_token(int32_t id, bool& chunk_done, bool& turn_done) {
        chunk_done = (id == tok_.chunk_eos || id == tok_.chunk_tts_eos);
        if (id == tok_.turn_eos) {
            turn_done = true;
            open_turn_ = false;
        }
    }

    void commit_unit(const std::string& input_id) {
        ++unit_index_;
        last_committed_input_id_ = input_id;
    }

    // Idempotent xe.interrupt handling (Appendix F.4): stale epochs never cancel a newer turn.
    InterruptAck interrupt(uint64_t target_epoch) {
        if (target_epoch < epoch_) {
            return {target_epoch, epoch_, last_committed_input_id_, "already_retired"};
        }
        const uint64_t retired = epoch_;
        ++epoch_;
        open_turn_ = false;
        turn_interrupted_ = true;
        return {retired, epoch_, last_committed_input_id_, "closed_unit"};
    }

    bool open_turn() const { return open_turn_; }
    uint64_t epoch() const { return epoch_; }
    uint64_t unit_index() const { return unit_index_; }
    uint64_t turn_id() const { return turn_id_; }
    const MiniCPMO55TokenTable& tokens() const { return tok_; }
    const Config& config() const { return cfg_; }

private:
    MiniCPMO55TokenTable tok_;
    Config cfg_;
    bool open_turn_ = false;
    bool turn_interrupted_ = false;
    int remaining_force_listen_ = 0;
    uint64_t unit_index_ = 0;
    uint64_t turn_id_ = 0;
    uint64_t epoch_ = 1;
    std::string last_committed_input_id_;
};

} // namespace xe2
