// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_session.hpp"
#include "minicpmo55_model.hpp"
#include "minicpmo55_spoken.hpp"
#include "minicpmo55_voice.hpp"
#include "tokenizer.hpp"

#include <optional>
#include <random>
#include <unordered_set>

namespace xe2 {
namespace {
constexpr int acoustic_rows = 25;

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
        prefix = ordinary("system\n" + opt.system_prompt, 1024);
        prefix.insert(prefix.begin(), t.im_start);
        prefix.push_back(t.im_end);
        if (int(prefix.size()) + ctrl.max_unit_rows(2) > engine.max_seq())
            throw std::invalid_argument("MiniCPM-o: system prompt exceeds context");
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

    void begin_context() {
        history.clear();
        decoder.reset();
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
        int id =
            mcpo_live::sample_spoken(logits, ctrl, history, greedy, [this] { return text_rng() * 0x1p-32; });
        if (id < t.endoftext) {
            if (history.size() == 512) history.erase(history.begin());
            history.push_back(id);
        }
        return id;
    }

    // Reserve the entire unit and every forced suffix before advancing
    // either streaming encoder. A camera frame contributes exactly one grid.
    MiniCPMO55Output append(const MiniCPMO55Input& in) {
        if (failed || closed) throw std::logic_error("MiniCPM-o: inactive session");
        if (in.id.empty() || in.id.size() > 128 || seen.size() >= 16384 || seen.contains(in.id))
            throw std::invalid_argument("MiniCPM-o: invalid or repeated input ID");
        if (in.audio.empty() && in.rgb.empty() && in.text.empty())
            throw std::invalid_argument("MiniCPM-o: empty input");
        if (!in.audio.empty() &&
            (in.audio.size() != 16000 ||
             std::any_of(in.audio.begin(), in.audio.end(), [](float f) { return !(f >= -1 && f <= 1); })))
            throw std::invalid_argument("MiniCPM-o: expected 16000 normalized samples");
        if (in.rgb.empty() ? (in.width != 0 || in.height != 0)
                           : (!engine.has_vision() || in.width < 32 || in.height < 32 || in.width > 1920 ||
                              in.height > 1920 || in.width * in.height > 1920 * 1080 ||
                              in.rgb.size() != size_t(in.width) * in.height * 3 || in.width > 4 * in.height ||
                              in.height > 4 * in.width))
            throw std::invalid_argument("MiniCPM-o: unsupported frame geometry or vision disabled");
        MiniCPMO55Output out;
        out.input_id = in.id;
        auto text = ordinary(in.text, 256);
        std::vector<int> ids{t.unit_start};
        int img_start = 0, aud_start = 0;
        MiniCPMO55VisionGrid grid;
        if (!in.rgb.empty()) {
            const auto& cfg = engine.config().vision;
            grid =
                compute_minicpmo55_vision_grid(in.width, in.height, 448, cfg.patch_size, cfg.downsample_16x);
            out.image_rows = grid.num_vision_rows();
            ids.insert(ids.end(), {t.user_video_slot_start, t.image_start});
            img_start = int(ids.size());
            ids.insert(ids.end(), out.image_rows, t.unk_image_placeholder);
            ids.insert(ids.end(), {t.image_end, t.user_video_slot_end});
        }
        if (!in.audio.empty()) {
            out.audio_rows = 10;
            ids.push_back(t.user_audio_slot_start);
            aud_start = int(ids.size());
            ids.insert(ids.end(), out.audio_rows, t.audio_placeholder);
            ids.push_back(t.user_audio_slot_end);
        }
        ids.insert(ids.end(), text.begin(), text.end());
        ids.push_back(t.ai_spoken_slot_start);
        const int rows = ctrl.max_unit_rows(int(ids.size()));
        if (rows + int(prefix.size()) > engine.max_seq())
            throw std::length_error("MiniCPM-o: input cannot fit even in a fresh context");
        out.context_reset = engine.kv_pos() + rows > engine.max_seq();

        // No speculative output. If a device operation throws, require a
        // new session. Truncating only the LLM KV would leave GDN/audio dirty.
        failed = true;
        seen.insert(in.id);
        if (out.context_reset) {
            auto state = ctrl.snapshot();
            state.open_turn = false;
            state.turn_interrupted = false;
            state.remaining_force_listen = 0;
            ctrl.restore(state); // Preserve input, turn and cancellation counters.
            begin_context();
        }

        std::vector<MiniCPMO55MediaRowSpan> media;
        MiniCPMO55EncodedImage image;
        MiniCPMO55EncodedAudio audio;
        if (img_start) {
            image = engine.vision()->encode_rgb(in.rgb.data(), in.width, in.height, 448 * 448);
            if (image.num_tokens != out.image_rows || image.grid_h != grid.out_h ||
                image.grid_w != grid.out_w)
                throw std::runtime_error("MiniCPM-o: unexpected image rows");
            media.push_back(
                {img_start, image.embeds_bf16.data(), image.num_tokens, image.grid_h, image.grid_w});
        }
        if (aud_start) {
            audio = engine.audio()->encode_pcm_chunk(in.audio.data(), in.audio.size());
            if (audio.num_tokens != out.audio_rows)
                throw std::runtime_error("MiniCPM-o: unexpected audio rows");
            media.push_back({aud_start, audio.embeds_bf16.data(), audio.num_tokens, 0, 0});
        }
        engine.prefill_multimodal(ids, media);
        const bool continuing = ctrl.open_turn();
        auto chunk = mcpo_live::spoken_track(engine, ctrl, [this] { return sample(); });
        ctrl.commit_unit(in.id);
        out.decision = chunk.decision;
        out.turn_end = chunk.end;
        out.turn = ctrl.turn_id();
        out.unit = ctrl.unit_index();
        out.epoch = ctrl.epoch();
        out.kv = engine.kv_pos();
        if (chunk.decision.speak) {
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
        // Up to 18 eligible rows, plain text EOS, audio BOS and 25 S3
        // codes. The discarded 26th draw does not advance KV.
        const int room = talker.capacity() - talker.cursor();
        const int reserve = int(chunk.speech.size()) + 2 + acoustic_rows;
        if (reserve > room) throw std::length_error("MiniCPM-o: insufficient Talker context");
        const int next = ctrl.config().max_spoken_steps + acoustic_rows;
        if (!out.turn_end && room - reserve < next) {
            out.turn_limit = out.turn_end = true;
            auto state = ctrl.snapshot();
            state.open_turn = false;
            state.turn_interrupted = true;
            ctrl.restore(state);
        }
        talker.feed_text_condition(chunk.speech, chunk.hidden.data(), false, out.turn_end, true);
        const int minimum = continuing && !out.turn_end ? acoustic_rows + 1 : 0;
        auto audio = talker.generate_chunk(audio_rng, 0.8f, acoustic_rows, minimum, false);
        out.pcm = voice->render(flush.push_codes(audio.audio_codes, out.turn_end));
        if (out.turn_end) talker.reset_session();
    }

    Ack interrupt(uint64_t epoch) {
        if (failed || closed) throw std::logic_error("MiniCPM-o: inactive session");
        auto ack = ctrl.interrupt(epoch);
        if (ack.recovery == "closed_unit") {
            failed = true;
            discard_turn();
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
        if (voice) voice->reset();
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
MiniCPMO55Session::Ack MiniCPMO55Session::interrupt(uint64_t epoch) { return impl_->interrupt(epoch); }
void MiniCPMO55Session::close() { impl_->close(); }
} // namespace xe2
