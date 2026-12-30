// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Raw model output and the tool callback are both scripted. Nothing
// executes on a device and no tool accesses a file or the network.
#ifdef NDEBUG
#undef NDEBUG // Several checks drive the state machine.
#endif
#include "minicpmo55_fc_decode.hpp"

#include <cassert>
#include <chrono>
#include <deque>
#include <iostream>

using namespace xe2;
using namespace xe2::mcpo_live;
using namespace std::chrono_literals;
namespace {
const MiniCPMO55TokenTable t;
const std::string defs = R"([{"type":"function","function":{"name":"show_note","description":"Show",
  "parameters":{"type":"object","properties":{"text":{"type":"string","maxLength":5}},
   "required":["text"],"additionalProperties":false}}}])";

template <class F> void reject(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void numbers() {
    std::unordered_map<std::string, MiniCPMO55ToolDefinition> specs;
    specs["amount"] = {"amount", {{"x", {"number"}}}, {"x"}};
    auto parse = [&](const std::string& value) {
        const auto xml = R"(<function name="amount"><param name="x">)" + value + "</param></function>";
        std::string name, args, error;
        if (!parse_minicpm4_xml_call_impl(xml, name, args, &error, &specs)) return false;
        JsonVal object;
        assert(JsonParser::try_parse_strict(args, object) && object.at("x").type == JsonVal::Number);
        return true;
    };
    for (auto good : {"-0", "0.5", "-15.25e+02", "1E-4"}) assert(parse(good));
    for (auto bad : {"+1", ".5", "1.", "010", "-01", "0x1p2", "NaN", "INF", "1e999", "true", "1 0"})
        assert(!parse(bad));
    assert(!parse(std::string("1\0", 2) + ",\"other\":2"));
}

void structured_values() {
    std::unordered_map<std::string, MiniCPMO55ToolDefinition> specs;
    specs["record"] = {"record", {{"x", {"object"}}}, {"x"}};
    auto parse = [&](const std::string& value) {
        const auto xml = R"(<function name="record"><param name="x"><![CDATA[)" + value +
                         "]]></param></function>";
        std::string name, args, error;
        if (!parse_minicpm4_xml_call_impl(xml, name, args, &error, &specs)) return false;
        JsonVal object;
        assert(JsonParser::try_parse_wire(args, object) && object.at("x").type == JsonVal::Object);
        return true;
    };
    assert(parse(R"({"ok":[true,null,"line\nbreak","\ud83d\ude00",42]})"));
    for (auto bad : {R"({"a":[1e999]})", R"({"a":"\x20"})", R"({"a":"\ud800"})",
                     R"({"a":"\udc00"})", R"({"a":"\ud800\u0000"})", R"({"a":1,"a":2})",
                     "{\"a\":\"bad\ntext\"}", "{\"a\":\"\xc0\x80\"}", R"({"a":2} {"b":1})"})
        assert(!parse(bad));
    JsonVal legacy;
    assert(JsonParser::try_parse_strict(R"({"a":"\x20"})", legacy));
    assert(!JsonParser::try_parse_wire(R"({"a":"\x20"})", legacy));
}

void schemas() {
    auto valid = definitions(defs);
    assert(valid.size() == 1 && valid.front().properties.at("text").max_length == 5);
    reject([] { definitions("{}"); });
    reject([] { definitions("[{}]"); });
    for (auto [from, to] : {std::pair{"show_note", "invalid name"},
                            {"\"string\"", "\"integer\""},
                            {"\"maxLength\"", "\"pattern\""},
                            {"false", "true"},
                            {"\"maxLength\":5", "\"maxLength\":-9"},
                            {"[\"text\"]", "[\"missing\"]"}}) {
        auto wrong = defs;
        wrong.replace(wrong.find(from), std::string(from).size(), to);
        reject([&] { definitions(wrong); });
    }
    assert(minicpmo55_xml_text("käse😀", 5));
    assert(!minicpmo55_xml_text("käse😀!", 5));
    assert(!minicpmo55_xml_text("\xed\xa0\x80", 4));
    assert(!minicpmo55_xml_text("\xf4\x90\x80\x80", 4));
    assert(!minicpmo55_xml_text("\xc0\x80", 4));
    assert(!minicpmo55_xml_text("\xef\xbf\xbf", 4));
    assert(!minicpmo55_xml_text("\xe2\x82", 4));
    assert(!minicpmo55_xml_text("\x0b", 1));
    MiniCPMO55SessionOptions opt;
    opt.spoken_steps = 1;
    reject([&] { (void)LiveTools(opt); });
    opt.spoken_steps = 24;
    opt.listening_budget = 0;
    reject([&] { (void)LiveTools(opt); });
}

struct Engine {
    std::vector<int> rows;
    bool speak = false;
    auto read_last_listen_speak_logits() const { return std::pair{0.f, speak ? 4.f : -4.f}; }
    void step_token(int id) { rows.push_back(id); }
    void prefill_tokens(std::initializer_list<int> ids) { rows.insert(rows.end(), ids); }
    void read_final_hidden_bf16(std::vector<uint16_t>& row) { row.assign(2048, uint16_t(rows.back())); }
};

auto encode = [](const std::string& value, int max) {
    if (int(value.size()) > max) throw std::invalid_argument("size");
    return std::vector<int>(value.begin(), value.end());
};
struct Trace {
    Engine engine;
    std::deque<int> script;
    std::vector<int> history;
    bool saw_previous_spoken = false;
    std::string payload = R"(<function name="show_note"><param name="text">käse😀</param></function>)";
    bool saw_private_history = false;
    LiveTools::Clock::time_point now{};
    MiniCPMO55Output unit(LiveTools& fc, bool speak, std::deque<int> picks) {
        auto events = fc.prepare({}, encode, now);
        engine.speak = speak;
        engine.rows.clear();
        script = std::move(picks);
        auto pick = [&](FcChoices allowed, std::span<const int> recent) {
            if (recent.size() == 1 && recent.front() == 22) saw_previous_spoken = true;
            if (fc.ctrl.non_spoken_state() == Fc::NonSpokenState::InThink && !recent.empty())
                saw_private_history = true;
            if (fc.ctrl.open_tool_wrapper() && recent.data() != history.data()) assert(recent.empty());
            assert(!script.empty());
            int id = script.front();
            script.pop_front();
            assert(allowed.allows(id, t));
            return id;
        };
        MiniCPMO55Output out;
        auto chunk = fc_spoken(engine, fc, out, true, history, pick);
        out.turn_end = chunk.end;
        assert(chunk.hidden.size() == 2048 * chunk.speech.size());
        for (size_t i = 0; i < chunk.speech.size(); i++) {
            assert(chunk.hidden[2048 * i] == uint16_t(chunk.speech[i]));
            assert(chunk.speech[i] < t.endoftext || chunk.speech[i] == t.turn_eos ||
                   chunk.speech[i] == t.tts_pad);
        }
        for (int id : chunk.caption) assert(id < t.endoftext);
        fc_non_spoken(engine, fc, out, pick, [&](int) { return payload; });
        assert(script.empty());
        fc.commit(events, out, now);
        assert(engine.rows.back() == t.unit_end);
        assert(std::count(engine.rows.begin(), engine.rows.end(), t.ai_spoken_slot_end) == 1);
        assert(std::count(engine.rows.begin(), engine.rows.end(), t.ai_non_spoken_slot_end) == 1);
        assert(int(engine.rows.size()) <= fc.ctrl.max_unit_rows(0));
        return out;
    }
};

MiniCPMO55SessionOptions options() {
    MiniCPMO55SessionOptions opt;
    opt.fc_duplex = true;
    opt.tools = defs;
    opt.omni = false;
    opt.session_id = 42;
    return opt;
}
void calls() {
    auto opt = options();
    LiveTools fc(opt);
    Trace trace;
    const auto now = trace.now;
    auto first = trace.unit(fc, true,
                            {22, t.chunk_eos, t.think_start, 31, t.think_end, t.tool_call_start, 70,
                             t.tool_call_end, t.tool_call_start, 72, t.tool_call_end, t.non_spoken_eos});
    assert(trace.saw_private_history && first.calls.size() == 2);
    assert(first.calls[0].name == "show_note" && first.calls[0].arguments_json == R"({"text":"käse😀"})");
    auto a = first.calls[0].id, b = first.calls[1].id;
    assert(a != b && fc.ctrl.open_turn());
    assert(trace.history == std::vector<int>{22});
    trace.saw_previous_spoken = false;
    auto second = trace.unit(fc, false, {t.tts_pad, t.no_action});
    assert(trace.saw_previous_spoken);
    assert(second.pad && !second.turn_end);
    assert(fc.ctrl.interrupt(1));
    fc.retire(false);
    assert(!fc.ctrl.interrupt(1) && fc.ctrl.outstanding_calls().size() == 2);
    using R = LiveTools::Result;
    assert(!fc.submit(1, a, R::Complete, "stale", encode, now));
    assert(!fc.submit(42, a, R::Done, "", encode, now));
    assert(!fc.submit(42, a, R::Complete, std::string(201, 'x'), encode, now));
    assert(!fc.submit(42, b, R::Complete, std::string(1601, 'x'), encode, now));
    assert(fc.submit(42, b, R::Delta, "y", encode, now));
    assert(!fc.submit(42, b, R::Complete, "y", encode, now));
    assert(fc.submit(42, b, R::Delta, "e", encode, now));
    assert(fc.submit(42, b, R::Done, "s", encode, now));
    assert(!fc.submit(42, b, R::Done, "", encode, now));
    assert(fc.submit(42, a, R::Complete, "ok", encode, now));
    assert(!fc.submit(42, a, R::Complete, "twice", encode, now));
    auto e = fc.prepare({}, encode, now);
    assert(e.lease.count == 2 && e.lease.events[0].content == "yes");
    assert(int(e.ids.size()) == e.lease.total_rows);
    assert(e.ids.front() == t.input_event_slot_start && e.ids.back() == t.input_event_slot_end);
    assert(std::count(e.ids.begin(), e.ids.end(), t.tool_response_start) == 2);
    auto closed = trace.unit(fc, false, {t.no_action});
    assert(closed.muted_close && closed.turn_end && !fc.ctrl.open_turn());
    assert((closed.results == std::vector<std::string>{b, a}));
    assert(fc.ctrl.outstanding_calls().empty());
    assert(!fc.submit(42, b, R::Complete, "duplicate", encode, now));
    auto next = trace.unit(fc, false, {t.tool_call_start, 70, t.tool_call_end, t.non_spoken_eos});
    auto id = next.calls.at(0).id;
    MiniCPMO55Input in;
    in.id = "invalid";
    LiveTools::Events batch;
    std::unordered_set<std::string> seen;
    auto plan = [&](const auto& ctrl, const auto& ids) {
        return plan_unit(in, ids, seen, ctrl, MiniCPMO55Config{}, false, 10, 10, 4096);
    };
    // Empty and malformed media may not admit an expired call as input,
    // advance its deadline state or acquire a committed result lease.
    reject([&] { fc.preflight(in, {}, batch, plan, encode, now + 31s); });
    in.audio.resize(15999);
    reject([&] { fc.preflight(in, {}, batch, plan, encode, now + 31s); });
    assert(fc.prepare({}, encode, now).lease.count == 0);
    assert(batch.lease.count == 0);
    assert(!fc.submit(42, id, R::Complete, "late", encode, now + 31s));
    assert(fc.prepare({}, encode, now + 31s).lease.events.at(0).content.find("timeout") != std::string::npos);
    fc.retire(true);
    assert(!fc.submit(42, id, R::Complete, "after reset", encode, now + 32s));
    auto fresh = trace.unit(fc, false, {t.tool_call_start, 70, t.tool_call_end, t.non_spoken_eos});
    assert(fresh.calls.at(0).id != id);
    assert(fc.submit(42, fresh.calls.at(0).id, R::Cancel, "", encode, now));
    in.audio.clear();
    reject([&] { fc.preflight(in, {}, batch, plan, encode, now); });
    in.audio.resize(16000);
    assert(fc.preflight(in, {}, batch, plan, encode, now).audio_rows == 10);
    assert(batch.lease.count == 1);
    assert(fc.prepare({}, encode, now).lease.events.at(0).content.find("cancelled") != std::string::npos);
    trace.payload = R"(<function name="show_note"><param name="text">toobig</param></function>)";
    auto bad = trace.unit(fc, false, {t.tool_call_start, 70, t.tool_call_end, t.non_spoken_eos});
    assert(bad.calls.empty() && bad.rejected_call);
}
void rollover() {
    auto opt = options();
    opt.force_listen_count = 2;
    LiveTools fc(opt);
    Trace trace;
    trace.unit(fc, true, {t.no_action});
    assert(fc.rollover_turn() == 0);
    assert(fc.ctrl.snapshot().remaining_force_listen == 1);
    fc.retire(true);
    assert(fc.ctrl.snapshot().remaining_force_listen == 2);
    for (bool cut : {false, true}) {
        LiveTools open(options());
        trace.unit(open, true, {22, t.chunk_eos, t.no_action});
        assert(open.ctrl.open_turn());
        if (cut) {
            assert(open.ctrl.interrupt(1));
            open.retire(false);
        }
        assert(open.rollover_turn() == (cut ? 0u : 1u));
        assert(open.rollover_turn() == 0);
    }
    int limit = fc.ctrl.config().max_event_rows_per_unit;
    reject([&] { fc.ctrl.lease_pending_events(limit - 1); });
    assert(fc.ctrl.lease_pending_events(limit - 2).count == 0);
}
void budget() {
    auto opt = options();
    opt.spoken_steps = 2;
    opt.speaking_budget = opt.listening_budget = 1;
    LiveTools fc(opt);
    Trace trace;
    assert(trace.unit(fc, true, {5, t.tool_call_start}).calls.empty());
    assert(fc.ctrl.open_tool_wrapper());
    assert(trace.unit(fc, true, {t.turn_eos, 6}).calls.empty());
    assert(trace.unit(fc, false, {t.tool_call_end}).calls.size() == 1);
    assert(fc.ctrl.non_spoken_eos_owed());
    assert(trace.unit(fc, false, {t.non_spoken_eos}).calls.empty());
    assert(!fc.ctrl.non_spoken_eos_owed());
    trace.unit(fc, false, {t.tool_call_start});
    assert(fc.ctrl.interrupt(1));
    fc.retire(false);
    assert(trace.unit(fc, false, {6}).calls.empty()); // first payload token required
    assert(trace.unit(fc, false, {}).calls.empty());  // drain valid call without publishing it
    assert(trace.unit(fc, false, {}).calls.empty());  // owed EOS
    assert(!fc.drain_partial && fc.ctrl.outstanding_calls().size() == 1);
    auto text = encode("question", 256);
    auto e = fc.prepare(text, encode, trace.now);
    assert(e.ids.size() == text.size() + 4 && e.ids[1] == t.standalone_event_start);
    std::vector<float> logits(t.kLlmVocabSize, 0);
    logits[t.speak] = 99;
    logits[11] = 10;
    logits[12] = 9.99f;
    const FcChoices legal{true, t.turn_eos};
    const int repeated[] = {11};
    assert(legal.sample(logits, t, repeated, true, [] { return 0.; }) == 11);
    logits.assign(logits.size(), 0);
    logits[t.speak] = 99;
    logits[11] = 10;
    logits[12] = 9.99f;
    assert(legal.sample(logits, t, repeated, false, [] { return .99; }) == 12);
}
} // namespace
int main() {
    numbers();
    structured_values();
    schemas();
    rollover();
    calls();
    budget();
    std::puts("PASS FC masks, typed calls, interruption, result ordering, timeouts, resets and budget cuts");
}
