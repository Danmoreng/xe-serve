// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_session.hpp"
#include "minicpmo55_model.hpp"
#include "minicpmo55_fc_decode.hpp"
#include "minicpmo55_spoken.hpp"
#include "minicpmo55_session_plan.hpp"
#include "minicpmo55_voice.hpp"
#include "tokenizer.hpp"

#include <optional>
#include <random>
#include <unordered_set>

namespace xe2 {
namespace {
using mcpo_live::acoustic_rows;

MiniCPMO55NoFcController::Config policy(const MiniCPMO55SessionOptions& options) {
    if (!(options.speak_threshold >= 0 && options.speak_threshold <= 1) || options.force_listen_count < 0 ||
        options.force_listen_count > 60)
        throw std::invalid_argument("MiniCPM-o: invalid listen policy");
    MiniCPMO55NoFcController::Config config;
    config.generate_audio = options.generate_audio;
    config.force_listen_count = options.force_listen_count;
    config.ls_threshold = options.speak_threshold;
    return config;
}
} // namespace

struct MiniCPMO55Session::Impl {
    MiniCPMO55Engine& engine;
    const Tokenizer& tok;
    MiniCPMO55Voice* voice;
    const MiniCPMO55TokenTable& t;
    MiniCPMO55NoFcController ctrl;
    std::optional<mcpo_live::LiveTools> fc;
    std::string last_committed;
    MiniCPMO55Token2WavFlushPolicy flush;
    std::optional<Tokenizer::StreamDecoder> decoder;
    std::vector<int> prefix, history;
    std::vector<float> logits;
    std::mt19937 text_rng;
    uint64_t audio_rng;
    std::unordered_set<std::string> seen;
    bool greedy, failed = false, closed = false;

    Impl(MiniCPMO55Engine& e, const Tokenizer& tokenizer, const MiniCPMO55SessionOptions& opt)
        : engine(e), tok(tokenizer), voice(opt.generate_audio ? e.voice() : nullptr), t(e.manifest().tokens),
          ctrl(t, policy(opt)), text_rng(opt.seed), audio_rng((uint64_t(opt.seed) << 32) | 0x85ebca6bU),
          greedy(opt.greedy) {
        if (!tok.is_loaded() || tok.token_to_id("<ai_spoken_slot>") != t.ai_spoken_slot_start ||
            !engine.has_audio() || (opt.generate_audio && (!engine.has_talker() || !voice)))
            throw std::invalid_argument("MiniCPM-o: missing tokenizer or realtime weights");
        if (opt.fc_duplex) {
            if (opt.omni && !engine.has_vision()) throw std::invalid_argument("MiniCPM-o: FC needs vision");
            fc.emplace(opt, t);
            for (const auto& text : mcpo_live::fc_prefix(opt, fc->ctrl.has_tools())) {
                auto ids = ordinary(text, 3072);
                prefix.insert(prefix.end(), ids.begin(), ids.end());
            }
            if (prefix.size() > 4096) throw std::invalid_argument("MiniCPM-o: FC prefix too large");
        } else {
            if (opt.tools != "[]") throw std::invalid_argument("MiniCPM-o: tools require FC");
            prefix = ordinary("system\n" + opt.system_prompt, 1024);
        }
        prefix.insert(prefix.begin(), t.im_start);
        prefix.push_back(t.im_end);
        const int room = fc ? fc->ctrl.max_unit_rows(mcpo_live::minimum_fc_rows(engine.config(), opt.omni))
                            : ctrl.max_unit_rows(3);
        if (int(prefix.size()) + room > engine.max_seq())
            throw std::invalid_argument("MiniCPM-o: system prompt exceeds context");
        flush.fc_mode = opt.fc_duplex;
        begin_context();
    }

    std::vector<int> ordinary(const std::string& text, int max_tokens) const {
        if (text.size() > size_t(max_tokens) * 8 || text.find('\0') != std::string::npos)
            throw std::invalid_argument("MiniCPM-o: invalid text length");
        auto ids = tok.encode(text, false, false);
        if ((!text.empty() && ids.empty()) || ids.size() > size_t(max_tokens) ||
            std::any_of(ids.begin(), ids.end(), [&](int id) { return id < 0 || id >= t.endoftext; }))
            throw std::invalid_argument("MiniCPM-o: invalid ordinary text");
        return ids;
    }

    void begin_context(bool rollover = false) {
        history.clear();
        decoder.reset();
        if (voice) flush.reset_turn();
        if (rollover)
            engine.rollover_conversation();
        else
            engine.reset_state();
        engine.prefill_tokens(prefix);
    }
    void discard_turn() {
        decoder.reset();
        if (voice) {
            engine.talker()->reset_session();
            flush.reset_turn();
            voice->reset();
        }
    }

    int sample() {
        engine.read_logits(logits);
        mcpo_live::check_raw_logits(logits);
        return mcpo_live::sample_spoken(logits, ctrl, history, greedy,
                                        [this] { return text_rng() * 0x1p-32; });
    }

    bool submit(uint64_t session_id, const std::string& id, MiniCPMO55Result kind,
                const std::string& content) {
        if (failed || closed || !fc) return false;
        return fc->submit(session_id, id, kind, content,
                          [this](const auto& s, int max) { return ordinary(s, max); });
    }

    // Reserve the entire unit and every forced suffix before advancing
    // either streaming encoder. A camera frame contributes exactly one grid.
    MiniCPMO55Output append(const MiniCPMO55Input& in) {
        if (failed || closed) throw std::logic_error("MiniCPM-o: inactive session");
        const auto text = ordinary(in.text, 256);
        mcpo_live::LiveTools::Events events;
        if (fc) events = fc->prepare(text, [this](const auto& s, int max) { return ordinary(s, max); });
        auto prepare = [&](const auto& policy, const auto& ids) {
            return mcpo_live::plan_unit(in, ids, seen, policy, engine.config(), engine.has_vision(),
                                        int(prefix.size()), engine.kv_pos(), engine.max_seq());
        };
        const auto plan = fc ? prepare(fc->ctrl, events.ids) : prepare(ctrl, text);
        if (fc) {
            // Never move a result into a new context without its call.
            if (plan.rollover && (!fc->ctrl.outstanding_calls().empty() || fc->ctrl.has_partial_track()))
                throw std::length_error("MiniCPM-o: pending tool context cannot roll");
            fc->ctrl.validate_media_geometry(bool(plan.img_start), plan.grid.out_h, plan.grid.out_w);
        }
        MiniCPMO55Output out;
        out.input_id = in.id;
        out.context_reset = plan.rollover;
        out.audio_rows = plan.audio_rows;
        if (plan.img_start) out.image_rows = plan.grid.num_vision_rows();

        // No speculative output. If a device operation throws, require a
        // new session. Truncating only the LLM KV would leave GDN/audio dirty.
        failed = true;
        seen.insert(in.id);
        if (out.context_reset) {
            if (fc) {
                out.aborted_turn = fc->rollover_turn();
                fc->ctrl.validate_media_geometry(bool(plan.img_start), plan.grid.out_h, plan.grid.out_w);
            } else {
                out.aborted_turn = mcpo_live::rollover_turn(ctrl);
            }
            begin_context(true);
        }

        std::vector<MiniCPMO55MediaRowSpan> media;
        MiniCPMO55EncodedImage image;
        MiniCPMO55EncodedAudio audio;
        if (plan.img_start) {
            image = engine.vision()->encode_rgb(in.rgb.data(), in.width, in.height, 448 * 448);
            if (image.num_tokens != out.image_rows || image.grid_h != plan.grid.out_h ||
                image.grid_w != plan.grid.out_w)
                throw std::runtime_error("MiniCPM-o: unexpected image rows");
            media.push_back(
                {plan.img_start, image.embeds_bf16.data(), image.num_tokens, image.grid_h, image.grid_w});
        }
        if (plan.aud_start) {
            audio = engine.audio()->encode_pcm_chunk(in.audio.data(), in.audio.size());
            if (audio.num_tokens != out.audio_rows)
                throw std::runtime_error("MiniCPM-o: unexpected audio rows");
            media.push_back({plan.aud_start, audio.embeds_bf16.data(), audio.num_tokens, 0, 0});
        }
        engine.prefill_multimodal(plan.ids, media);
        const bool continuing = fc ? fc->ctrl.open_turn() : ctrl.open_turn();
        mcpo_live::SpokenChunk chunk;
        if (fc) {
            auto next = [&](mcpo_live::FcChoices allowed, std::span<const int> recent) {
                engine.read_logits(logits);
                return allowed.sample(logits, t, recent, greedy, [this] { return text_rng() * 0x1p-32; });
            };
            chunk = mcpo_live::fc_spoken(engine, *fc, out, voice != nullptr, history, next);
            mcpo_live::fc_non_spoken(engine, *fc, out, next,
                                     [this](int id) { return tok.decode_token_raw(id); });
            fc->commit(events, out);
            last_committed = in.id;
            out.turn = fc->ctrl.turn_id();
            out.unit = fc->ctrl.unit_index();
            out.epoch = fc->ctrl.epoch();
        } else {
            chunk = mcpo_live::spoken_track(engine, ctrl, [this] { return sample(); }, &history);
            ctrl.commit_unit(in.id);
            out.turn = ctrl.turn_id();
            out.unit = ctrl.unit_index();
            out.epoch = ctrl.epoch();
        }
        out.decision = chunk.decision;
        out.turn_end = chunk.end;
        out.kv = engine.kv_pos();
        if (chunk.decision.speak && !out.muted_close) {
            if (!continuing) {
                discard_turn();
                decoder.emplace(tok, true, false);
            }
            for (int id : chunk.caption) out.text += decoder->push(id);
            if (voice) speak(chunk, out, continuing);
            if (out.turn_end) {
                out.text += decoder->finish();
                decoder.reset();
            }
        }
        failed = false;
        return out;
    }

    void speak(const mcpo_live::SpokenChunk& chunk, MiniCPMO55Output& out, bool continuing) {
        auto& talker = *engine.talker();
        bool limit = mcpo_live::must_finish(talker.capacity() - talker.cursor(), int(chunk.speech.size()),
                                            fc ? fc->ctrl.config().max_spoken_steps + 1
                                               : ctrl.config().max_spoken_steps);
        if (!out.turn_end && limit) {
            out.turn_limit = out.turn_end = true;
            if (fc) {
                fc->close_speech = true;
            } else {
                auto state = ctrl.snapshot();
                state.open_turn = false;
                state.turn_interrupted = true;
                ctrl.restore(state);
            }
        }
        talker.feed_text_condition(chunk.speech, chunk.hidden.data(), false, out.turn_end, true);
        const int minimum = continuing && !out.turn_end ? acoustic_rows + 1 : 0;
        auto audio = talker.generate_chunk(audio_rng, 0.8f, acoustic_rows, minimum, false);
        out.pcm = voice->render(flush.push_codes(audio.audio_codes, out.turn_end));
        if (out.turn_end) talker.reset_session();
    }

    Ack interrupt(uint64_t epoch, bool reset_context) {
        if (failed || closed) throw std::logic_error("MiniCPM-o: inactive session");
        if (fc) {
            const bool accepted = fc->ctrl.interrupt(epoch);
            if (!accepted) return {epoch, fc->ctrl.epoch(), last_committed, "already_retired"};
            failed = true;
            fc->retire(reset_context);
            if (reset_context)
                begin_context();
            else
                discard_turn();
            failed = false;
            return {epoch, fc->ctrl.epoch(), last_committed, reset_context ? "fresh_context" : "closed_unit"};
        }
        auto ack = ctrl.interrupt(epoch);
        if (ack.recovery == "closed_unit") {
            failed = true;
            if (reset_context) {
                begin_context();
                auto state = ctrl.snapshot();
                state.remaining_force_listen = ctrl.config().force_listen_count;
                state.turn_interrupted = false;
                ctrl.restore(state);
                ack.recovery = "fresh_context";
            } else {
                discard_turn();
            }
            failed = false;
        }
        return ack;
    }
    void close() {
        if (closed) return;
        closed = true;
        decoder.reset();
        history.clear();
        seen.clear();
        fc.reset();
        engine.reset_state();
    }
};

MiniCPMO55Session::MiniCPMO55Session(MiniCPMO55Engine& engine, const Tokenizer& tok,
                                     const MiniCPMO55SessionOptions& options)
    : impl_(std::make_unique<Impl>(engine, tok, options)) {}
MiniCPMO55Session::~MiniCPMO55Session() {
    try {
        close();
    } catch (...) {
        // Device errors can only be reported from an explicit close().
    }
}
MiniCPMO55Output MiniCPMO55Session::append(const MiniCPMO55Input& in) { return impl_->append(in); }
MiniCPMO55Session::Ack MiniCPMO55Session::interrupt(uint64_t epoch, bool reset_context) {
    return impl_->interrupt(epoch, reset_context);
}
bool MiniCPMO55Session::submit(uint64_t session_id, const std::string& id, MiniCPMO55Result kind,
                               const std::string& content) {
    return impl_->submit(session_id, id, kind, content);
}
void MiniCPMO55Session::close() { impl_->close(); }
} // namespace xe2
