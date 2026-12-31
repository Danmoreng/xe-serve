// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_realtime.hpp"

#if defined(XE_SERVE_REALTIME)
#include "http_connection.hpp"
#include "http_server.hpp"
#include "minicpmo55_model.hpp"
#include "minicpmo55_session.hpp"
#include "microphone_captions.hpp"
#include "realtime_media.hpp"
#include "realtime_upgrade.hpp"
#include "qwen4_vision.hpp"
#include "../third_party/stb_image.h"
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <atomic>
#include <chrono>
#include <random>

namespace xe2 {
namespace {
using std::string;
using std::to_string;
using namespace realtime;
using Clock = std::chrono::steady_clock;

void check(bool condition, const char* why) {
    if (!condition) throw ProtocolError{"invalid_request", why};
}

void fields(const JsonVal& obj, std::initializer_list<std::string_view> names) {
    check(obj.type == JsonVal::Object, "Object expected");
    for (const auto& item : obj.obj)
        if (std::find(names.begin(), names.end(), item.first) == names.end())
            throw ProtocolError{"unsupported_option", "Unsupported realtime option"};
}
const JsonVal& get(const JsonVal& obj, const char* name, JsonVal::Type type) {
    check(obj.has(name) && obj.at(name).type == type, "Missing or invalid event field");
    return obj.at(name);
}
string value(const JsonVal& obj, const char* name, const string& fallback = "") {
    return obj.has(name) ? get(obj, name, JsonVal::String).str : fallback;
}
bool flag(const JsonVal& obj, const char* name, bool fallback) {
    return obj.has(name) ? get(obj, name, JsonVal::Bool).b : fallback;
}
uint64_t number(const JsonVal& obj, const char* name, uint64_t limit) {
    const auto& n = get(obj, name, JsonVal::Number);
    check(n.is_int && n.i64 >= 0 && static_cast<uint64_t>(n.i64) <= limit, "Invalid non-negative integer");
    return static_cast<uint64_t>(n.i64);
}

void frame(MiniCPMO55Input& in, const std::string& encoded) {
    auto bytes = unbase64(encoded, 640 * 1024);
    constexpr unsigned char png[] = {137, 80, 78, 71, 13, 10, 26, 10};
    bool supported = bytes.size() >= 8 && ((bytes[0] == 255 && bytes[1] == 216 && bytes[2] == 255) ||
                                           std::memcmp(bytes.data(), png, 8) == 0);
    int w = 0, h = 0, channels = 0;
    if (!supported ||
        !stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels) || w < 32 ||
        h < 32 || w > 1920 || h > 1920 || w * h > 1920 * 1080 || w > h * 4 || h > w * 4)
        throw ProtocolError{"invalid_media", "Expected one bounded JPEG or PNG camera frame"};
    string error;
    if (!vision::decode_image_rgb(bytes.data(), bytes.size(), in.width, in.height, in.rgb, error) ||
        in.width != w || in.height != h)
        throw ProtocolError{"invalid_media", "Invalid camera frame"};
}

struct Conversation {
    MiniCPMO55Engine& engine;
    const Tokenizer& tok;
    const string& model;
    string mode, id;
    std::unique_ptr<MiniCPMO55Session> session;
    std::unique_ptr<MicrophoneCaptions> captions;
    string language = "off";
    bool extended = false;
    uint64_t epoch = 1, turn = 0;

    Conversation(MiniCPMO55Engine& e, const Tokenizer& t, const string& m, const string& query)
        : engine(e), tok(t), model(m) {
        Query params;
        check(parse_query(query, params), "Invalid query");
        mode = params.contains("mode") ? params.at("mode") : (e.has_vision() ? "omni" : "audio");
        static std::atomic<uint64_t> next{1};
        id = "mcpo-" + to_string(next.fetch_add(1));
    }

    Reply init(const JsonVal& msg) {
        fields(msg, {"type", "payload"});
        const auto& p = get(msg, "payload", JsonVal::Object);
        fields(p, {"fc_duplex", "generate_audio", "system_prompt", "decode_mode", "max_slice_nums", "xe"});
        check(!flag(p, "fc_duplex", false), "Function calling is unavailable in conversation mode");
        check(!p.has("max_slice_nums") || number(p, "max_slice_nums", 1) == 1,
              "Sliced frames are unsupported");
        check(mode == "audio" || engine.has_vision(), "Vision is disabled");
        MiniCPMO55SessionOptions opt;
        opt.generate_audio = flag(p, "generate_audio", engine.voice() != nullptr);
        check(!opt.generate_audio || engine.voice(), "No prepared voice is loaded");
        auto decode = value(p, "decode_mode", "sampling");
        check(decode == "greedy" || decode == "sampling", "Expected greedy or sampling");
        opt.greedy = decode == "greedy";
        opt.seed = std::random_device{}();
        opt.system_prompt = value(p, "system_prompt", opt.system_prompt);
        if (p.has("xe")) {
            const auto& xe = get(p, "xe", JsonVal::Object);
            fields(xe, {"version", "seed", "force_listen_count", "speak_threshold", "transcription"});
            check(number(xe, "version", 1) == 1, "Only xe version 1 is supported");
            extended = true;
            language = value(xe, "transcription", "off");
            check(language == "off" || language == "auto" || language == "de" || language == "en",
                  "Unsupported transcription language");
            if (language != "off") {
                check(engine.asr() && engine.vad(), "No microphone recognizer is loaded");
                static_assert(MicrophoneCaptions::max_hops * SileroVad::hop == CohereAsrNano::max_samples);
                captions = std::make_unique<MicrophoneCaptions>(
                    [this](auto pcm) { return engine.vad()->score(pcm); },
                    [this](auto pcm) { return engine.asr()->transcribe(pcm, language); },
                    [this] { engine.vad()->reset(); });
            }
            if (xe.has("seed")) opt.seed = static_cast<uint32_t>(number(xe, "seed", UINT32_MAX));
            if (xe.has("force_listen_count"))
                opt.force_listen_count = int(number(xe, "force_listen_count", 60));
            if (xe.has("speak_threshold"))
                opt.speak_threshold = get(xe, "speak_threshold", JsonVal::Number).num;
        }
        session = std::make_unique<MiniCPMO55Session>(engine, tok, opt);
        string config = string("{\"fc_duplex\":false,\"generate_audio\":") +
                        (opt.generate_audio ? "true" : "false") +
                        ",\"sample_rate\":24000,\"input_sample_rate\":16000,\"max_slice_nums\":1";
        if (extended)
            config += ",\"xe\":{\"version\":1,\"interrupt\":true,\"reset\":true,\"epoch\":1,"
                      "\"transcription\":" +
                      json_escape(language) + "}";
        return {{"{\"type\":\"session.created\",\"session_id\":" + json_escape(id) +
                 ",\"model\":" + json_escape(model) + ",\"mode\":" + json_escape(mode) +
                 ",\"resume\":false,\"metrics\":{},\"system_prefill\":{},\"session_config\":" + config +
                 "}}"}};
    }

    Reply interrupt(const JsonVal& msg, bool reset) {
        fields(msg, {"type", "epoch", "turn_id", "played_samples"});
        uint64_t target = number(msg, "epoch", UINT32_MAX);
        uint64_t target_turn = number(msg, "turn_id", UINT32_MAX);
        uint64_t played = number(msg, "played_samples", uint64_t(24000) * 86400);
        check(target && target <= epoch && target_turn <= turn, "Unexpected interrupt epoch or turn");
        auto ack = session->interrupt(target, reset);
        epoch = ack.new_epoch;
        if (captions && ack.recovery == "fresh_context") captions->clear();
        return {{"{\"type\":\"xe.interrupted\",\"retired_epoch\":" + to_string(ack.retired_epoch) +
                 ",\"epoch\":" + to_string(epoch) + ",\"turn_id\":" + to_string(target_turn) +
                 ",\"played_samples\":" + to_string(played) + ",\"recovery\":" + json_escape(ack.recovery) +
                 ",\"last_committed_input_id\":" + json_escape(ack.last_committed_input_id) + "}"}};
    }

    MiniCPMO55Input parse(const JsonVal& msg) {
        fields(msg, {"type", "input"});
        const auto& data = get(msg, "input", JsonVal::Object);
        fields(data, {"input_id", "audio_base64", "video_frames", "text", "text_list"});
        MiniCPMO55Input in;
        in.id = value(data, "input_id");
        check(!in.id.empty() && in.id.size() <= 128, "Expected an input ID");
        check(!(data.has("text") && data.has("text_list")), "Use either text or text_list");
        if (data.has("text") && data.at("text").type == JsonVal::String)
            in.text = data.at("text").str;
        else if (data.has("text_list") || data.has("text")) {
            const auto& parts = get(data, data.has("text") ? "text" : "text_list", JsonVal::Array).arr;
            for (const auto& s : parts) {
                check(s.type == JsonVal::String, "Text list must contain strings");
                in.text += s.str;
            }
        }
        if (data.has("audio_base64")) in.audio = decode_pcm(value(data, "audio_base64"));
        if (data.has("video_frames")) {
            const auto& images = get(data, "video_frames", JsonVal::Array).arr;
            check(images.size() <= 1 &&
                      (images.empty() || (mode == "omni" && images[0].type == JsonVal::String)),
                  "Only one camera frame per omni unit is supported");
            if (!images.empty()) frame(in, images[0].str);
        }
        return in;
    }

    static void revisions(Reply& events, const MicrophoneCaptions::Events& updates) {
        for (const auto& e : updates)
            events.push_back({"{\"type\":\"xe.transcript\",\"id\":" + to_string(e.id) + ",\"input_id\":" +
                              json_escape(e.input_id) + ",\"final\":" + (e.final ? "true" : "false") +
                              ",\"text\":" + json_escape(e.text) + "}"});
    }

    Reply append(const JsonVal& msg) {
        auto start = Clock::now();
        auto in = parse(msg);
        auto result = session->append(in);
        turn = result.turn;
        epoch = result.epoch;
        Reply events;
        if (result.aborted_turn) {
            string terminal = "{\"type\":\"response.done\",\"reason\":\"context_reset\",\"response_id\":" +
                              json_escape(id + "-" + to_string(result.aborted_turn)) +
                              ",\"input_id\":" + json_escape(in.id);
            if (extended)
                terminal += ",\"epoch\":" + to_string(epoch) + ",\"turn_id\":" + to_string(result.aborted_turn) +
                            ",\"unit_index\":" + to_string(result.unit);
            events.push_back({terminal + "}", epoch});
        }
        if (captions && !in.audio.empty()) revisions(events, captions->append(in.id, in.audio));
        string meta;
        if (extended) {
            meta = ",\"input_id\":" + json_escape(in.id) + ",\"unit_index\":" + to_string(result.unit) +
                   ",\"turn_id\":" + to_string(turn) + ",\"epoch\":" + to_string(epoch);
            if (result.context_reset) events.push_back({"{\"type\":\"xe.context_reset\"" + meta + "}"});
        }
        auto delta = [&](const std::string& kind, const std::string& extra) {
            events.push_back(
                {"{\"type\":\"response.output.delta\",\"kind\":\"" + kind + "\"" + extra + meta + "}",
                 epoch});
        };
        if (!result.text.empty()) delta("text", ",\"text\":" + json_escape(result.text));
        if (!result.pcm.empty())
            delta("audio", ",\"sample_rate\":24000,\"audio\":\"" + encode_pcm(result.pcm) + "\"");
        if (!result.decision.speak || result.turn_end) delta("listen", "");
        if (result.turn_end) {
            auto reason = result.turn_limit ? "turn_limit" : "end_of_turn";
            events.push_back({"{\"type\":\"response.done\",\"reason\":" + json_escape(reason) +
                                  ",\"response_id\":" + json_escape(id + "-" + to_string(turn)) +
                                  (extended ? meta : ",\"input_id\":" + json_escape(in.id)) + "}",
                              epoch});
        }
        if (extended) {
            auto elapsed =
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
            events.push_back({"{\"type\":\"xe.unit.committed\"" + meta +
                              ",\"speak\":" + (result.decision.speak ? "true" : "false") +
                              ",\"turn_end\":" + (result.turn_end ? "true" : "false") +
                              ",\"audio_rows\":" + to_string(result.audio_rows) +
                              ",\"image_rows\":" + to_string(result.image_rows) +
                              ",\"kv\":" + to_string(result.kv) + ",\"ms\":" + to_string(elapsed) + "}"});
        }
        return events;
    }

    Reply handle(const JsonVal& msg) {
        try {
            auto type = value(msg, "type");
            if (type == "session.init" && !session) return init(msg);
            check(bool(session), "Expected session.init");
            if (type == "session.close") {
                fields(msg, {"type", "tail"});
                Reply events;
                if (msg.has("tail")) {
                    check(bool(captions), "Audio tail requires microphone transcription");
                    const auto& tail = get(msg, "tail", JsonVal::Object);
                    fields(tail, {"input_id", "audio_base64"});
                    auto tail_id = value(tail, "input_id");
                    check(!tail_id.empty() && tail_id.size() <= 128, "Expected a tail ID");
                    // Client zero-pads a partial microphone block. It is for
                    // captions only and must never start another model turn.
                    auto pcm = decode_pcm(value(tail, "audio_base64"));
                    revisions(events, captions->finish(tail_id, pcm));
                } else if (captions) {
                    revisions(events, captions->finish());
                }
                session->close();
                events.push_back({"{\"type\":\"session.closed\",\"reason\":\"client_close\"}"});
                return events;
            }
            if (type == "input.append") return append(msg);
            if (extended && (type == "xe.interrupt" || type == "xe.reset"))
                return interrupt(msg, type == "xe.reset");
            throw ProtocolError{"unsupported_event", "Unsupported session event"};
        } catch (const std::invalid_argument&) {
            throw ProtocolError{"invalid_request", "Invalid MiniCPM session or input"};
        } catch (const std::length_error&) {
            throw ProtocolError{"context_limit", "Insufficient model context"};
        }
    }
};

} // namespace

void configure_minicpmo55_realtime(HttpServerConfig& cfg, MiniCPMO55Engine& engine, const Tokenizer& tok,
                                   std::function<void()> clear_prefix) {
    if (!engine.has_audio() || !tok.is_loaded() ||
        tok.token_to_id("<ai_spoken_slot>") != engine.manifest().tokens.ai_spoken_slot_start)
        throw std::invalid_argument("Realtime requires MiniCPM-o audio and a complete 5.5 tokenizer");
    cfg.realtime_capabilities = string("{\"protocol\":\"map.realtime\",\"fc_duplex\":false,"
                                       "\"text\":true,\"audio_input\":\"f32le-16000\",\"video_frames\":") +
                                (engine.has_vision() ? "1" : "0") +
                                ",\"audio_output\":" + (engine.voice() ? "\"f32le-24000\"" : "null") +
                                ",\"interrupt\":true,\"transcription\":" + (engine.asr() ? "true" : "false") +
                                "}";
    cfg.realtime = [&engine, &tok, model = cfg.model_id,
                    clear = std::move(clear_prefix)](int fd, const HttpRequest& req, bool admitted) {
        if (!admitted) {
            run_socket(fd, req, false, {});
            return;
        }
        // A live-prefix hit in a later chat must never refer to rows now
        // owned by a conversation. Immutable snapshots remain reusable.
        clear();
        Conversation c(engine, tok, model, req.realtime_query);
        run_socket(fd, req, true, [&c](const JsonVal& msg) { return c.handle(msg); });
    };
}
} // namespace xe2
#endif
