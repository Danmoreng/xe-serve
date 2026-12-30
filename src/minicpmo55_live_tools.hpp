// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "minicpmo55_fc.hpp"
#include "minicpmo55_session.hpp"
#include "minicpmo55_session_plan.hpp"
#include <chrono>
#include <map>
#include <span>

namespace xe2::mcpo_live {

using Fc = MiniCPMO55FcController;

// The FC worker advertises and enforces a closed subset of JSON Schema.
// Reject unsupported constraints instead of advertising stronger validation
// than the XML serializer actually provides.
inline void schema_check(bool ok) {
    if (!ok) throw std::invalid_argument("MiniCPM-o: unsupported tool schema");
}
inline void only_fields(const JsonVal& obj, std::initializer_list<std::string_view> names) {
    schema_check(obj.type == JsonVal::Object);
    for (const auto& [key, _] : obj.obj)
        schema_check(std::find(names.begin(), names.end(), key) != names.end());
}
inline void tool_name(const std::string& name) {
    schema_check(!name.empty() && name.size() <= 64 &&
                 name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") ==
                     std::string::npos);
}
inline const JsonVal& field(const JsonVal& obj, const char* key, JsonVal::Type type) {
    schema_check(obj.has(key) && obj.at(key).type == type);
    return obj.at(key);
}
inline void description(const JsonVal& item) {
    if (item.has("description")) {
        const auto& text = field(item, "description", JsonVal::String).str;
        schema_check(text.size() <= 1024 && minicpmo55_xml_text(text, 1024));
    }
}

inline std::vector<Fc::ToolDefinition> definitions(const std::string& source) {
    schema_check(source.size() <= 8192);
    JsonVal tools;
    schema_check(minicpmo55_xml_text(source, std::string::npos) && JsonParser::try_parse_wire(source, tools) &&
                 tools.type == JsonVal::Array &&
                 tools.arr.size() <= 8);
    std::vector<Fc::ToolDefinition> defs;
    std::unordered_set<std::string> names;
    for (const auto& tool : tools.arr) {
        only_fields(tool, {"type", "function"});
        schema_check(field(tool, "type", JsonVal::String).str == "function");
        const auto& fn = field(tool, "function", JsonVal::Object);
        only_fields(fn, {"name", "description", "parameters"});
        Fc::ToolDefinition def;
        def.name = field(fn, "name", JsonVal::String).str;
        tool_name(def.name);
        schema_check(names.insert(def.name).second);
        description(fn);
        const auto& params = field(fn, "parameters", JsonVal::Object);
        only_fields(params, {"type", "properties", "required", "additionalProperties"});
        schema_check(field(params, "type", JsonVal::String).str == "object");
        if (params.has("additionalProperties"))
            schema_check(!field(params, "additionalProperties", JsonVal::Bool).b);
        const auto& props = field(params, "properties", JsonVal::Object).obj;
        schema_check(props.size() <= 16);
        for (const auto& [name, descriptor] : props) {
            tool_name(name);
            only_fields(descriptor, {"type", "description", "maxLength"});
            description(descriptor);
            auto& dst = def.properties[name];
            dst.type = field(descriptor, "type", JsonVal::String).str;
            schema_check(dst.type == "string" || dst.type == "integer" || dst.type == "boolean" ||
                         dst.type == "number");
            if (descriptor.has("maxLength")) {
                const auto& n = field(descriptor, "maxLength", JsonVal::Number);
                schema_check(dst.type == "string" && n.is_int && n.i64 >= 0 && n.i64 <= 8192);
                dst.max_length = size_t(n.i64);
            }
        }
        if (params.has("required")) {
            for (const auto& name : field(params, "required", JsonVal::Array).arr) {
                schema_check(name.type == JsonVal::String && def.properties.contains(name.str) &&
                             std::find(def.required.begin(), def.required.end(), name.str) ==
                                 def.required.end());
                def.required.push_back(name.str);
            }
        }
        defs.push_back(std::move(def));
    }
    return defs;
}

inline std::string fc_instructions(bool video) {
    std::string prompt = "You are operating in duplex Agent mode. Each unit lasts about one second. ";
    if (video) prompt += "The user_video_slot contains one current camera image. ";
    return prompt +
           "The user_audio_slot contains microphone audio. In the ai_spoken_slot, listen while the user is "
           "talking. Once the user finishes, speak in short natural English sentences. "
           "Use the ai_non_spoken_slot for tool calls only. Do not output private reasoning. "
           "Choose no_action when there is no tool to call. The input_event_slot carries results or typed "
           "messages. "
           "If the task requires a tool, briefly acknowledge it aloud and start the tool call in the same "
           "unit. "
           "Wait for the result before confirming success. Never read markup or tool syntax aloud.\n";
}

inline std::vector<std::string> fc_prefix(const MiniCPMO55SessionOptions& opt, bool tools) {
    std::vector<std::string> pieces{"system\n", fc_instructions(opt.omni)};
    if (!opt.system_prompt.empty() && opt.system_prompt != "Streaming Omni Conversation.")
        pieces.push_back(opt.system_prompt + "\n");
    if (tools) {
        pieces.emplace_back("Available function signatures are listed inside <tools> tags.\n");
        pieces.push_back("<tools>\n" + opt.tools + "\n</tools>\n");
        pieces.emplace_back(
            "You may call zero or more functions. Use one XML element for each call.\n"
            "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
            "Use a CDATA section for multi-line values and values containing < or &.\n");
    }
    return pieces;
}

// The model sees short call identifiers. The public wire qualifies them
// with the unique live session. Results stay pending until their unit commits.
class LiveTools {
  public:
    using Clock = std::chrono::steady_clock;
    static constexpr size_t max_outstanding = 8;
    static constexpr int max_result_tokens = 200;
    using Result = MiniCPMO55Result;
    struct Events {
        Fc::EventLease lease;
        std::vector<int> ids;
    };
    Fc ctrl;
    bool close_speech = false, drain_partial = false;
    std::vector<int> reasoning; // only the bounded penalty window, never sent

    explicit LiveTools(const MiniCPMO55SessionOptions& opt, const MiniCPMO55TokenTable& tokens = {})
        : ctrl(opt.session_id, tokens, config(opt)), session_id(opt.session_id) {
        for (auto& def : definitions(opt.tools)) ctrl.register_tool_definition(std::move(def));
    }

    bool can_open_tool() const {
        return ctrl.has_tools() && ctrl.staged_calls() < 3 &&
               ctrl.outstanding_calls().size() + ctrl.staged_calls() < max_outstanding;
    }

    template <class Encode>
    bool submit(uint64_t session, const std::string& id, Result kind, const std::string& content,
                Encode&& encode, Clock::time_point now = Clock::now()) {
        auto it = pending.find(id);
        if (session != session_id || it == pending.end()) return false;
        auto& wait = it->second;
        if (wait.sealed) return false;
        if (now >= wait.deadline) {
            seal(id, wait, R"({"error":"timeout"})", encode);
            return false;
        }
        if (kind == Result::Cancel) return seal(id, wait, R"({"error":"cancelled"})", encode);
        if (content.size() > 1600 - wait.buffer.size() || content.find('\0') != std::string::npos)
            return false;
        if (kind == Result::Delta) {
            if (content.empty() || wait.parts >= 64) return false;
            wait.buffer += content;
            ++wait.parts;
            return true;
        }
        if (kind == Result::Done) {
            if (!wait.parts) return false;
            return seal(id, wait, wait.buffer + content, encode);
        }
        if (kind != Result::Complete || wait.parts) return false;
        return seal(id, wait, content, encode);
    }

    template <class Encode>
    Events prepare(std::span<const int> text, Encode&& encode, Clock::time_point now = Clock::now()) {
        for (auto& [id, wait] : pending)
            if (!wait.sealed && now >= wait.deadline) seal(id, wait, R"({"error":"timeout"})", encode);
        Events events;
        events.lease = ctrl.lease_pending_events(text.empty() ? 0 : int(text.size()) + 2);
        auto& ids = events.ids;
        if (!events.lease.count && text.empty()) return events;
        const auto& t = ctrl.tokens();
        ids.push_back(t.input_event_slot_start);
        for (const auto& result : events.lease.events) {
            ids.insert(ids.end(), {t.tool_response_event_start, t.tool_call_id_start});
            auto key = encode(result.call_id, 32);
            ids.insert(ids.end(), key.begin(), key.end());
            ids.insert(ids.end(), {t.tool_call_id_end, t.tool_response_start});
            auto content = encode(result.content, max_result_tokens);
            ids.insert(ids.end(), content.begin(), content.end());
            ids.insert(ids.end(), {t.tool_response_end, t.tool_response_event_end});
        }
        if (!text.empty()) {
            ids.push_back(t.standalone_event_start);
            ids.insert(ids.end(), text.begin(), text.end());
            ids.push_back(t.standalone_event_end);
        }
        ids.push_back(t.input_event_slot_end);
        if (int(ids.size()) > ctrl.config().max_event_rows_per_unit)
            throw std::logic_error("MiniCPM-o: event reservation mismatch");
        return events;
    }

    // A queued callback can add event rows, but never substitutes for the
    // input itself. Stage timeout sealing and first-frame geometry with the
    // bounded control state until all validation including row limits passes.
    template <class Plan, class Encode>
    UnitPlan preflight(const MiniCPMO55Input& in, std::span<const int> text, Events& events, Plan&& plan,
                       Encode&& encode, Clock::time_point now = Clock::now()) {
        if (in.audio.empty() && in.rgb.empty() && text.empty())
            throw std::invalid_argument("MiniCPM-o: empty input");
        auto staged = *this;
        auto batch = staged.prepare(text, encode, now);
        auto unit = plan(staged.ctrl, batch.ids);
        if (unit.rollover && (!staged.ctrl.outstanding_calls().empty() ||
                              (staged.ctrl.has_partial_track() && !staged.drain_partial)))
            throw std::length_error("MiniCPM-o: pending tool context cannot roll");
        staged.ctrl.validate_media_geometry(bool(unit.img_start), unit.grid.out_h, unit.grid.out_w);
        events = std::move(batch);
        *this = std::move(staged);
        return unit;
    }

    void commit(const Events& events, MiniCPMO55Output& out, Clock::time_point now = Clock::now()) {
        auto calls = ctrl.commit_unit(events.lease);
        for (const auto& e : events.lease.events) {
            pending.erase(e.call_id);
            out.results.push_back(e.call_id);
        }
        for (auto& call : calls) {
            if (pending.size() >= max_outstanding ||
                !pending.try_emplace(call.call_id, Wait{now + std::chrono::seconds(30), {}, 0, false}).second)
                throw std::logic_error("MiniCPM-o: invalid tool commit");
            out.calls.push_back(
                {std::move(call.call_id), std::move(call.name), std::move(call.arguments_json)});
        }
    }

    uint64_t rollover_turn() {
        // A cut or cap retires output immediately, before the next media
        // unit closes the grammar. Never report that turn as aborted twice.
        const auto abandoned = ctrl.open_turn() && !close_speech ? ctrl.turn_id() : 0;
        retire(true, true);
        return abandoned;
    }
    void retire(bool reset, bool rollover = false) {
        if (reset) {
            ctrl.reset_context(rollover);
            reasoning.clear();
            pending.clear();
            close_speech = drain_partial = false;
        } else {
            // The next actual user unit carries the legal forced speech
            // terminator. Keep committed calls outstanding. An incomplete
            // wrapper drains under the same grammar but cannot be delivered.
            close_speech = ctrl.open_turn();
            drain_partial = ctrl.has_partial_track();
        }
    }

  private:
    struct Wait {
        Clock::time_point deadline;
        std::string buffer;
        size_t parts;
        bool sealed;
    };
    uint64_t session_id;
    std::map<std::string, Wait> pending;

    static Fc::Config config(const MiniCPMO55SessionOptions& opt) {
        if (!opt.session_id || opt.spoken_steps < 2 || opt.spoken_steps > 64 || opt.listening_budget < 1 ||
            opt.listening_budget > 64 || opt.speaking_budget < 1 || opt.speaking_budget > 64)
            throw std::invalid_argument("MiniCPM-o: invalid FC budget");
        Fc::Config cfg;
        cfg.ls_threshold = opt.speak_threshold;
        cfg.force_listen_count = opt.force_listen_count;
        cfg.omni_mode = opt.omni;
        cfg.max_spoken_steps = opt.spoken_steps;
        cfg.max_non_spoken_listen = opt.listening_budget;
        cfg.max_non_spoken_speak = opt.speaking_budget;
        return cfg;
    }
    template <class Encode>
    bool seal(const std::string& id, Wait& wait, const std::string& content, Encode&& encode) {
        if (content.empty()) return false;
        try {
            int rows = int(encode(id, 32).size() + encode(content, max_result_tokens).size());
            if (!ctrl.enqueue_tool_result(session_id, id, content, rows)) return false;
        } catch (const std::invalid_argument&) {
            return false;
        }
        wait.sealed = true;
        wait.buffer.clear();
        return true;
    }
};

} // namespace xe2::mcpo_live
