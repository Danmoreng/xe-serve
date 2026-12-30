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

// Pure-CPU Talker 26-draw chunk driver matching OpenBMB modeling_minicpmo.py:2352-2453.
// draw 0 uses conditioning logits (L rows already in KV). Each draw t >= 1 feeds the previous
// drawn code into KV (+1) and commits it to audio_codes. The final (max_codes + 1)-th draw is
// discarded and NEVER fed into KV, so kv_delta == cond_rows + audio_codes.size() (L + 25 for
// 26 ordinary draws, L + k if EOS drawn at step k).
struct MiniCPMO55TalkerChunkTrace {
    std::vector<int32_t> audio_codes;
    int kv_delta = 0;
    int draws_performed = 0;
    bool reached_eos = false;
};

template <typename DrawFn>
inline MiniCPMO55TalkerChunkTrace run_minicpmo55_talker_chunk_driver(
    int cond_rows,
    int max_codes,
    int min_new_tokens,
    bool force_no_stop,
    int acoustic_eos_id,
    DrawFn&& draw_next_code) {
    if (cond_rows < 0 || max_codes < 0) {
        throw std::invalid_argument("run_minicpmo55_talker_chunk_driver: negative cond_rows or max_codes");
    }
    MiniCPMO55TalkerChunkTrace tr;
    tr.kv_delta = cond_rows;
    const int max_draws = max_codes + 1;
    const int effective_min = force_no_stop ? max_draws : std::max(0, min_new_tokens);
    std::vector<int32_t> history;
    history.reserve(static_cast<size_t>(max_codes));

    int32_t prev_code = -1;
    for (int draw = 0; draw < max_draws; ++draw) {
        if (draw > 0) {
            ++tr.kv_delta;
            tr.audio_codes.push_back(prev_code);
            history.push_back(prev_code);
        }
        tr.draws_performed = draw + 1;
        const bool mask_eos = (draw < effective_min);
        const int32_t code = draw_next_code(draw, mask_eos, history);
        if (code == acoustic_eos_id) {
            if (mask_eos) {
                throw std::logic_error("Talker draw returned masked acoustic EOS while draw < min_new_tokens");
            }
            tr.reached_eos = true;
            break;
        }
        prev_code = code;
    }
    return tr;
}

// Distinct No-FC vs FC Token2wav streaming flush policy matching OpenBMB utils.py & cap_duplex.py / cap_fc_duplex.py.
// - No-FC defaults: silence_prefix=3, first_flush_min=10 (3 silence + 7 generated -> early flush retaining 3 lookahead),
//   short_turn_pad_to=8, mel_flat_prefix=true, mel_flat_frames=2, seam_notch_half_ms=30.0,
//   left_pad_non_final_to_1s=true, flush_empty_final_chunk=true.
// - FC defaults: first_flush_min disabled (streams only at chunk_size + prelook_size = 28),
//   short_turn_pad_to=0, left_pad_non_final_to_1s=false, flush_empty_final_chunk=false.
struct MiniCPMO55Token2WavFlushPolicy {
    bool fc_mode = false;
    int chunk_size = 25;
    int prelook_size = 3;
    int silence_code = 4218;
    int silence_prefix_count = 3;
    int first_flush_min = 10;          // No-FC early flush threshold (ignored when fc_mode == true)
    int short_turn_pad_to = 8;         // No-FC short turn pad (ignored when fc_mode == true)
    bool mel_flat_prefix = true;
    int mel_flat_frames = 2;           // 0 means full 2 * silence_prefix_count
    float seam_notch_half_ms = 30.0f;
    bool left_pad_non_final_to_1s = true;
    bool flush_empty_final_chunk = true;

    bool turn_initialized = false;
    bool first_flush_done = false;
    bool pending_first_flush = false;
    bool tail_drained = false;
    bool seam_notch_pending = false;
    int mel_floor_frames_remaining = 0;
    std::vector<int32_t> buffered_codes;

    void validate() const {
        if (chunk_size <= 0 || prelook_size < 0) {
            throw std::invalid_argument("MiniCPMO55Token2WavFlushPolicy: invalid chunk_size/prelook_size");
        }
        if (mel_flat_frames < 0 || seam_notch_half_ms < 0.0f ||
            silence_prefix_count < 0 || short_turn_pad_to < 0) {
            throw std::invalid_argument("MiniCPMO55Token2WavFlushPolicy: negative policy parameter");
        }
        const float prefix_ms = static_cast<float>(silence_prefix_count) * 40.0f;
        if (silence_prefix_count > 0 && seam_notch_half_ms > prefix_ms) {
            throw std::invalid_argument("MiniCPMO55Token2WavFlushPolicy: seam_notch_half_ms exceeds silence prefix duration");
        }
        if (!fc_mode && first_flush_min > 0 && first_flush_min <= prelook_size) {
            throw std::invalid_argument("MiniCPMO55Token2WavFlushPolicy: first_flush_min must exceed prelook_size");
        }
    }

    int compute_initial_mel_floor_budget() const {
        if (!mel_flat_prefix || silence_prefix_count <= 0) return 0;
        const int max_prefix_mel = 2 * silence_prefix_count;
        return (mel_flat_frames > 0) ? std::min(mel_flat_frames, max_prefix_mel) : max_prefix_mel;
    }

    void reset_turn() {
        validate();
        turn_initialized = true;
        first_flush_done = false;
        pending_first_flush = !fc_mode;
        tail_drained = false;
        seam_notch_pending = (silence_prefix_count > 0 && seam_notch_half_ms > 0.0f);
        mel_floor_frames_remaining = compute_initial_mel_floor_budget();
        buffered_codes.assign(static_cast<size_t>(silence_prefix_count), silence_code);
    }

    // Optional feedback hook for the real Token2wav vocoder to write back exact remaining mel-floor frames.
    void set_mel_floor_frames_remaining(int remaining) {
        mel_floor_frames_remaining = std::max(0, remaining);
    }

    struct FlushBatch {
        std::vector<int32_t> emit_codes;
        int consumed_codes = 0;            // codes removed from buffer (emit_codes.size() - prelook_size, or all on final)
        bool is_final = false;
        bool pad_audio_left_to_1s = false;
        int mel_floor_frames_budget = 0;   // carried-in mel-floor budget for this vocoder call
        bool apply_turn_start_seam_notch = false; // true at most once per turn (first emitted batch)
        int seam_notch_mel_frame = 0;      // 2 * silence_prefix_count when apply_turn_start_seam_notch is true
        float seam_notch_half_ms = 0.0f;
    };

    // Push newly generated S3 codes from Talker and return zero, one, or multiple flush batches.
    // Pass force_flush_override explicitly (e.g. pending_first_flush && !is_turn_end in No-FC mode);
    // when omitted, No-FC mode uses OpenBMB's cap_duplex default (pending_first_flush && !is_turn_end).
    // Never scans acoustic codes for LLM terminator IDs.
    std::vector<FlushBatch> push_codes(const std::vector<int32_t>& new_codes,
                                       bool is_turn_end,
                                       std::optional<bool> force_flush_override = std::nullopt) {
        if (!turn_initialized) {
            reset_turn();
        }
        std::vector<FlushBatch> batches;
        if (tail_drained) {
            return batches;
        }
        buffered_codes.insert(buffered_codes.end(), new_codes.begin(), new_codes.end());

        auto emit_one = [&](std::vector<int32_t> codes, int consumed, bool final_batch) {
            FlushBatch b;
            b.emit_codes = std::move(codes);
            b.consumed_codes = consumed;
            b.is_final = final_batch;
            b.pad_audio_left_to_1s = (!fc_mode) && left_pad_non_final_to_1s && (!is_turn_end);
            b.mel_floor_frames_budget = mel_floor_frames_remaining;
            // Each S3 acoustic token yields 2 mel frames in StepAudio2 flow; carry any remaining floor across calls.
            const int mel_produced = std::max(0, consumed) * 2;
            mel_floor_frames_remaining = std::max(0, mel_floor_frames_remaining - mel_produced);
            if (seam_notch_pending) {
                b.apply_turn_start_seam_notch = true;
                b.seam_notch_mel_frame = 2 * silence_prefix_count;
                b.seam_notch_half_ms = seam_notch_half_ms;
                seam_notch_pending = false;
            }
            batches.push_back(std::move(b));
            first_flush_done = true;
            pending_first_flush = false;
        };

        const int need_for_stream = chunk_size + prelook_size; // 28 codes (25 + 3 lookahead)
        const bool use_early_flush =
            (!fc_mode) && (first_flush_min > 0) &&
            (force_flush_override.has_value() ? *force_flush_override : (pending_first_flush && !is_turn_end));

        if (use_early_flush) {
            while (static_cast<int>(buffered_codes.size()) >= first_flush_min) {
                const int chunk_to_process =
                    std::min(need_for_stream, static_cast<int>(buffered_codes.size()));
                const int step = std::min(chunk_size, chunk_to_process - prelook_size);
                std::vector<int32_t> slice(buffered_codes.begin(), buffered_codes.begin() + chunk_to_process);
                buffered_codes.erase(buffered_codes.begin(), buffered_codes.begin() + step);
                emit_one(std::move(slice), step, false);
            }
        } else {
            while (static_cast<int>(buffered_codes.size()) >= need_for_stream) {
                std::vector<int32_t> slice(buffered_codes.begin(), buffered_codes.begin() + need_for_stream);
                buffered_codes.erase(buffered_codes.begin(), buffered_codes.begin() + chunk_size);
                emit_one(std::move(slice), chunk_size, false);
            }
        }

        if (is_turn_end) {
            pending_first_flush = false;
            const int pad_to = fc_mode ? 0 : short_turn_pad_to;
            if (pad_to > 0 && !first_flush_done && static_cast<int>(buffered_codes.size()) < pad_to) {
                buffered_codes.resize(static_cast<size_t>(pad_to), silence_code);
            }
            const bool flush_empty = fc_mode ? false : flush_empty_final_chunk;
            if (!buffered_codes.empty() || flush_empty) {
                const int consumed = static_cast<int>(buffered_codes.size());
                std::vector<int32_t> tail = std::move(buffered_codes);
                buffered_codes.clear();
                emit_one(std::move(tail), consumed, true);
            }
            tail_drained = true;
        }
        return batches;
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

    // Idempotent xe.interrupt handling (Appendix F.4): stale epochs never cancel a newer turn,
    // and future epochs (> current epoch_) fail closed instead of retiring the active turn.
    InterruptAck interrupt(uint64_t target_epoch) {
        if (target_epoch < epoch_) {
            return {target_epoch, epoch_, last_committed_input_id_, "already_retired"};
        }
        if (target_epoch > epoch_) {
            throw std::invalid_argument("MiniCPMO55NoFcController::interrupt: future target_epoch " +
                                        std::to_string(target_epoch) + " > current epoch " +
                                        std::to_string(epoch_));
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
