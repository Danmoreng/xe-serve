// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression: the order in which the model generated the parameters of a tool call survives the
// whole round trip, so the prompt of the next turn contains the tokens of the slot byte for byte.
//
//   model body (<parameter=...> in generated order)
//     -> parse_tool_call_body      (response `arguments`)
//     -> client resends the assistant message (string or object `arguments`)
//     -> parse_message_tool_calls  (request)
//     -> Tokenizer::apply_chat_template (render)
//
// JsonVal::obj is a std::map, so every hop used to sort the keys alphabetically. A prompt that differs from the
// generated tokens makes the strict prefix match return 0 and the turn falls back to a snapshot or a full recompute.
//
// Build & run (needs the Level Zero headers, not a GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Isrc tests/test_tool_call_arg_order_cpu.cpp
//       src/tokenizer.cpp src/qwen4_vision.cpp src/structured_output.cpp -Wl,--gc-sections -lpthread -o /tmp/test_tool_call_arg_order_cpu
//   /tmp/test_tool_call_arg_order_cpu
#include "../src/http_server.cpp"
#include "../src/anthropic_api.hpp"
#include "../src/responses_api.hpp"
#include "http_test_client.hpp"

#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <set>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;
const std::unordered_map<std::string, ToolParamSchema> draw_tools{{"draw", {}}};

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    ++(ok ? g_pass : g_fail);
}

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

// The partial_json pieces of an Anthropic SSE body, joined.
std::string joined_partial_json(const std::string& sse) {
    std::string joined;
    for (size_t at = sse.find("data: "); at != std::string::npos; at = sse.find("data: ", at)) {
        const size_t end = sse.find('\n', at);
        const JsonVal ev = JsonParser::parse(sse.substr(at + 6, end - at - 6));
        at = end;
        if (ev.has("delta") && ev.at("delta").has("partial_json")) joined += ev.at("delta").at("partial_json").str;
    }
    return joined;
}

// The <parameter=NAME> names of a rendered or generated body, in order.
std::vector<std::string> param_names(const std::string& text) {
    std::vector<std::string> out;
    size_t pos = 0;
    while ((pos = text.find("<parameter=", pos)) != std::string::npos) {
        const size_t end = text.find('>', pos);
        out.push_back(text.substr(pos + 11, end - (pos + 11)));
        pos = end;
    }
    return out;
}

std::string xml_body(const std::vector<std::pair<std::string, std::string>>& params) {
    std::string b = "\n<function=draw>\n";
    for (const auto& p : params) b += "<parameter=" + p.first + ">\n" + p.second + "\n</parameter>\n";
    return b + "</function>\n";
}

std::string render(const std::string& arguments_json) {
    Tokenizer tok;
    ChatTemplateOptions opt;
    opt.enable_thinking = false;
    const std::vector<ChatMessage> msgs{
        {"user", "draw"},
        {"assistant", "", "", "", {{"call_1", "draw", arguments_json}}},
    };
    return tok.apply_chat_template("qwen4", msgs, opt);
}

// Client side: the assistant message as the OpenAI chat API carries it (arguments as a JSON string).
std::string client_message_string_args(const ParsedToolCall& tc) {
    return "[" + format_tool_call_json(tc, false) + "]";
}

std::string resend(const std::string& tool_calls_json) {
    std::vector<ChatToolCall> calls;
    std::string err;
    const bool ok = parse_message_tool_calls(JsonParser::parse_document(tool_calls_json, false, JsonParser::Order::Arguments), calls, err);
    return (ok && calls.size() == 1) ? calls[0].arguments_json : "<" + err + ">";
}

void test_measured_case_roundtrip() {
    // The measured case: color,x1,y1,z1,x2,y2,z2 (not alphabetical: x1,x2,y1,... would be).
    const std::vector<std::pair<std::string, std::string>> gen{
        {"color", "red"}, {"x1", "1"}, {"y1", "2"}, {"z1", "3"}, {"x2", "4"}, {"y2", "5"}, {"z2", "6"}};
    ParsedToolCall tc;
    check(parse_tool_call_body(xml_body(gen), draw_tools, tc), "response: XML body parses");
    check(tc.arguments_json == R"({"color":"red","x1":1,"y1":2,"z1":3,"x2":4,"y2":5,"z2":6})",
          "response: arguments keep the generated order: " + tc.arguments_json);

    // Resend as a string and as an object: same bytes, same order.
    const std::string via_string = resend(client_message_string_args(tc));
    check(via_string == tc.arguments_json, "request: string arguments keep the order: " + via_string);
    const std::string via_object = resend(R"([{"id":"c","type":"function","function":{"name":"draw","arguments":)" +
                                          tc.arguments_json + "}}]");
    check(via_object == tc.arguments_json, "request: object arguments keep the order: " + via_object);

    // Render: the parameters come out in the generated order, and the call text equals the generated one.
    const std::string prompt = render(via_string);
    check(param_names(prompt) == std::vector<std::string>({"color", "x1", "y1", "z1", "x2", "y2", "z2"}),
          "render: parameters in generated order");
    const std::string call_text = "<tool_call>\n<function=draw>\n" + xml_body(gen).substr(strlen("\n<function=draw>\n"));
    check(has(prompt, call_text), "render: the tool call text equals the generated text byte for byte");
}

void test_already_sorted_unchanged() {
    const std::string sorted = R"({"a":1,"b":"x","c":true})";
    check(resend(R"([{"id":"c","type":"function","function":{"name":"f","arguments":")" +
                 json_escape(sorted).substr(1, json_escape(sorted).size() - 2) + R"("}}])") == sorted,
          "request: an alphabetical call is returned unchanged");
    check(param_names(render(sorted)) == std::vector<std::string>({"a", "b", "c"}),
          "render: an alphabetical call renders alphabetically");
}

void test_values_nested_and_special() {
    const std::vector<std::pair<std::string, std::string>> gen{
        {"zeta", "line1\nline2 \"q\" \\ \t <b>é€😀</b>"},
        {"opts", R"({"z":1,"a":[3,{"k":null,"b":false}]})"},
        {"alpha", "[1, 2]"}};
    ParsedToolCall tc;
    check(parse_tool_call_body(xml_body(gen), draw_tools, tc), "special: body parses");
    JsonVal parsed;
    check(JsonParser::try_parse_strict(tc.arguments_json, parsed) && parsed.type == JsonVal::Object,
          "special: response arguments are valid JSON");
    check(parsed.at("zeta").str == "line1\nline2 \"q\" \\ \t <b>é€😀</b>", "special: escapes round-trip");
    check(parsed.at("opts").at("a").arr.size() == 2 && parsed.at("alpha").arr.size() == 2, "special: nested values intact");
    const std::string back = resend(client_message_string_args(tc));
    check(back == tc.arguments_json, "special: request returns the response string unchanged");
    check(has(tc.arguments_json, R"("zeta":)") && tc.arguments_json.find("\"zeta\"") < tc.arguments_json.find("\"opts\"") &&
              tc.arguments_json.find("\"opts\"") < tc.arguments_json.find("\"alpha\""),
          "special: top-level order zeta,opts,alpha");
    check(param_names(render(back)) == std::vector<std::string>({"zeta", "opts", "alpha"}),
          "special: render order zeta,opts,alpha");
    // Nested objects inside a parameter value are unchanged by this fix: still sorted in the response and rendered by
    // json_stringify_py, i.e. with Python spacing (see Follow-ups in the PR).
    check(has(render(back), "<parameter=opts>\n{\"a\": [3, {\"b\": false, \"k\": null}], \"z\": 1}\n</parameter>"),
          "special: the render writes the nested object in the Python form of json_stringify_py");
    check(has(tc.arguments_json, R"("opts":{"a":[3,{"b":false,"k":null}],"z":1})"),
          "special: a nested object value keeps its previous (sorted) form: " + tc.arguments_json);
}

void test_repeated_parameter() {
    ParsedToolCall tc;
    check(!parse_tool_call_body(xml_body({{"b", "1"}, {"a", "2"}, {"b", "3"}}), draw_tools, tc),
          "repeat: reject ambiguous generated parameters instead of overwriting a value");
}

void test_hermes_json_body() {
    ParsedToolCall tc;
    check(parse_tool_call_body(R"({"name":"draw","arguments":{"y":1,"x":2,"m":{"q":1,"p":2}}})", draw_tools, tc),
          "hermes: object arguments parse");
    check(tc.arguments_json == R"({"y":1,"x":2,"m":{"q":1,"p":2}})", "hermes: object arguments keep the order: " + tc.arguments_json);
    ParsedToolCall ta;
    check(!parse_tool_call_body(R"({"name":"draw","arguments":[{"b":1,"a":2}]})", draw_tools, ta),
          "hermes: reject a top-level array instead of invoking a tool with non-object arguments");
    check(parse_tool_call_body(R"({"name":"draw","arguments":{"items":[{"b":1,"a":2}]}})", draw_tools, ta) &&
              ta.arguments_json == R"({"items":[{"b":1,"a":2}]})", "hermes: nested arrays retain key order");
    ParsedToolCall ts;
    check(parse_tool_call_body(R"({"name":"draw","arguments":"{\"y\":1,\"x\":2}"})", draw_tools, ts) &&
              ts.arguments_json == R"({"y":1,"x":2})",
          "hermes: string arguments keep the order");
}

Tokenizer make_byte_tokenizer();

void test_empty_and_raw_tool_arguments() {
    // Hermes string arguments: explicit empty stays empty, raw non-JSON text passes through untouched.
    ParsedToolCall tc;
    check(parse_tool_call_body(R"({"name":"draw","arguments":""})", draw_tools, tc) && tc.arguments_json.empty(),
          "empty Hermes string arguments stay empty");
    check(parse_tool_call_body(R"({"name":"draw","arguments":"  "})", draw_tools, tc) && tc.arguments_json == "  ",
          "blank Hermes string arguments keep their text");
    check(!parse_tool_call_body(R"({"name":"draw","arguments":"raw text, not json"})", draw_tools, tc),
          "malformed Hermes JSON arguments stay rejected and fall back to text");
    check(parse_tool_call_body(xml_body({{"text", ""}, {"raw", "a\nb  c"}}), draw_tools, tc) &&
              tc.arguments_json == R"({"text":"","raw":"a\nb  c"})",
          "empty and raw XML parameter text preserved");
    // XML declared integer keeps arbitrary-length digits in the tool arguments.
    const std::unordered_map<std::string, ToolParamSchema> typed{{"send", {{{"id", "integer"}, {"note", "string"}}}}};
    check(parse_tool_call_body(
              "<function=send>\n<parameter=id>\n123456789012345678901234567890\n</parameter>\n"
              "<parameter=note>\n   \n</parameter>\n</function>",
              typed, tc) &&
              tc.arguments_json == R"({"id":123456789012345678901234567890,"note":"   "})",
          "XML arbitrary integer and whitespace string argument preserved: " + tc.arguments_json);
    // Incoming chat tool_calls preserve empty/raw string arguments too.
    std::vector<ChatToolCall> calls;
    std::string err;
    check(parse_message_tool_calls(JsonParser::parse(R"([{"id":"c","function":{"name":"f","arguments":""}}])"), calls, err) &&
              calls.size() == 1 && calls[0].arguments_json.empty(),
          "incoming empty string arguments stay empty: " + err);
    calls.clear();
    check(!parse_message_tool_calls(JsonParser::parse(R"([{"id":"c","function":{"name":"f","arguments":"raw text"}}])"), calls, err),
          "incoming malformed string arguments fail closed");
    // Big integer through the object/string JSON round-trip.
    calls.clear();
    check(parse_message_tool_calls(JsonParser::parse_document(
              R"([{"id":"c","function":{"name":"f","arguments":"{\"id\":123456789012345678901234567890}"}}])", false,
              JsonParser::Order::Arguments), calls, err) &&
              calls.size() == 1 && calls[0].arguments_json == R"({"id":123456789012345678901234567890})",
          "incoming big integer tool argument preserved: " + calls[0].arguments_json);
}

void test_anthropic_multiblock_prompt_order() {
    const Tokenizer tok = make_byte_tokenizer();
    ChatTemplateOptions opt;
    opt.enable_thinking = false;
    ChatMessage a;
    a.role = "assistant";
    a.reasoning = "first";
    a.content = "between";
    a.tool_calls = {{"c1", "draw", R"({"y":1,"x":2})"}};
    a.blocks = {
        {ChatAssistantBlock::Kind::Thinking, "first exact", -1},
        {ChatAssistantBlock::Kind::Text, "visible between", -1},
        {ChatAssistantBlock::Kind::Thinking, "second exact", -1},
        {ChatAssistantBlock::Kind::ToolCall, "", 0},
    };
    const std::vector<ChatMessage> msgs{{"user", "go"}, a};
    const std::string prompt = tok.apply_chat_template("qwen4", msgs, opt);
    const size_t p0 = prompt.find("first exact");
    const size_t p1 = prompt.find("visible between");
    const size_t p2 = prompt.find("second exact");
    const size_t p3 = prompt.find("<tool_call>");
    check(p0 != std::string::npos && p1 != std::string::npos && p2 != std::string::npos &&
              p3 != std::string::npos && p0 < p1 && p1 < p2 && p2 < p3,
          "qwen4 blocks: thinking, text, thinking, tool_use render chronologically: " + prompt);
    check(prompt.find("first exact") != std::string::npos &&
              prompt.find("second exact") != std::string::npos,
          "qwen4 blocks: each thinking block keeps its exact text");
}

void test_other_endpoints() {
    // Anthropic: the tool_use `input` object a client resends becomes the ordered `arguments` string, and the
    // assistant `input` / partial_json the server emits keeps the order of the arguments it holds.
    const JsonVal req = JsonParser::parse_document(R"({"model":"q","max_tokens":8,"messages":[
        {"role":"user","content":"x"},
        {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"draw","input":{"color":"red","x1":1,"y1":2,"x2":3}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"ok"}]}]})", false, JsonParser::Order::Arguments);
    JsonVal out;
    std::string err;
    std::vector<std::string> warn;
    check(xe2::anthropic::translate_request(req, out, err, warn, true), "anthropic: request translates");
    const std::string args = out.at("messages").arr[1].at("tool_calls").arr[0].at("function").at("arguments").str;
    check(args == R"({"color":"red","x1":1,"y1":2,"x2":3})", "anthropic: input object keeps the order: " + args);

    xe2::anthropic::MessageAssembler m("msg_1", "qwen4");
    m.start(10, 0);
    const std::string sse = m.tool_use(xe2::proto::ToolCallOut{"call_1", "draw", R"({"color":"red","x1":1,"y1":2,"x2":3})"});
    check(has(sse, R"(\"color\":\"red\",\"x1\":1,\"y1\":2,\"x2\":3)"), "anthropic: partial_json keeps the order");
    check(has(m.message_json("tool_use", "", xe2::proto::UsageCounts{}), R"("input":{"color":"red","x1":1,"y1":2,"x2":3})"),
          "anthropic: non-streaming input object keeps the order");

    // Responses: a function_call item whose `arguments` is an object (a string is passed through untouched).
    const JsonVal rreq = JsonParser::parse_document(R"({"model":"q","input":[
        {"type":"message","role":"user","content":"x"},
        {"type":"function_call","call_id":"c1","name":"draw","arguments":{"color":"red","x1":1,"y1":2,"x2":3}},
        {"type":"function_call","call_id":"c2","name":"draw","arguments":"{\"y\": 1, \"x\": 2}"}]})", false, JsonParser::Order::Arguments);
    JsonVal rout;
    std::vector<std::string> rwarn;
    std::set<std::string> rcustom;
    check(xe2::responses::translate_request(rreq, rout, err, rwarn, rcustom), "responses: request translates");
    const auto& rcalls = rout.at("messages").arr[1].at("tool_calls").arr;
    check(rcalls.size() == 2 && rcalls[0].at("function").at("arguments").str == R"({"color":"red","x1":1,"y1":2,"x2":3})" &&
              rcalls[1].at("function").at("arguments").str == R"({"y": 1, "x": 2})",
          "responses: object arguments keep the order, string arguments pass through");
}

void test_parser_order_modes() {
    // A repeated key keeps its first position and its first value (as before this change).
    const JsonVal dup = JsonParser::parse_document(R"({"b":1,"a":2,"b":3})", false, JsonParser::Order::All);
    check(json_stringify_ordered(dup) == R"({"b":1,"a":2})", "parser: duplicate key keeps first position and first value: " + json_stringify_ordered(dup));
    // The order is recorded on demand only.
    check(JsonParser::parse(R"({"b":1,"a":2})").key_order.empty(), "parser: default mode records no order");
    check(json_stringify_ordered(JsonParser::parse(R"({"b":1,"a":2})")) == R"({"a":2,"b":1})",
          "parser: an object without a recorded order falls back to sorted keys");
    const JsonVal args_mode = JsonParser::parse_document(R"({"z":{"y":1,"x":2},"arguments":{"q":1,"p":{"n":1,"m":2}},"input":{"k":1,"j":2},"w":[{"v":1,"u":2}]})",
                                                         false, JsonParser::Order::Arguments);
    check(args_mode.key_order.empty() && args_mode.at("z").key_order.empty() && args_mode.at("w").arr[0].key_order.empty(),
          "parser: Arguments mode records nothing outside `arguments` / object `input`");
    check(args_mode.at("arguments").key_order == std::vector<std::string>({"q", "p"}) &&
              args_mode.at("arguments").at("p").key_order == std::vector<std::string>({"n", "m"}) &&
              args_mode.at("input").key_order == std::vector<std::string>({"k", "j"}),
          "parser: Arguments mode records `arguments` and object `input`, nested included");
    const JsonVal in_array = JsonParser::parse_document(R"({"input":[{"b":1,"a":2}]})", false, JsonParser::Order::Arguments);
    check(in_array.at("input").arr[0].key_order.empty(), "parser: an `input` array (Responses) is not recorded");
}

void test_empty_arguments() {
    ParsedToolCall tc;
    check(parse_tool_call_body(xml_body({}), draw_tools, tc) && tc.arguments_json == "{}", "empty: a call without parameters gives {}");
    const std::string prompt = render("{}");
    check(has(prompt, "<tool_call>\n<function=draw>\n</function>\n</tool_call>") && param_names(prompt).empty(),
          "empty: {} renders a call without parameters");
    check(resend(R"([{"id":"c","type":"function","function":{"name":"draw","arguments":"{}"}}])") == "{}", "empty: request keeps {}");
}

void test_duplicate_key_in_string_arguments() {
    // A duplicate JSON key must reach the render once, with the first value, at the first position.
    const std::string prompt = render(R"({"b":1,"a":2,"b":3})");
    check(param_names(prompt) == std::vector<std::string>({"b", "a"}), "render: a duplicate key in string arguments renders once (b, a)");
    check(has(prompt, "<parameter=b>\n1\n</parameter>\n<parameter=a>\n2\n</parameter>\n"), "render: the duplicate key keeps its first value and position");
}

void test_nested_in_arrays() {
    const JsonVal all = JsonParser::parse_document(R"({"items":[{"b":1,"a":2}]})", false, JsonParser::Order::All);
    check(all.at("items").arr[0].key_order == std::vector<std::string>({"b", "a"}), "parser: All mode records objects inside arrays");
    const JsonVal args = JsonParser::parse_document(R"({"arguments":{"items":[{"b":1,"a":2}]}})", false, JsonParser::Order::Arguments);
    check(args.at("arguments").at("items").arr[0].key_order == std::vector<std::string>({"b", "a"}),
          "parser: Arguments mode records objects inside arrays below `arguments`");
    check(json_stringify_ordered(args.at("arguments")) == R"({"items":[{"b":1,"a":2}]})", "parser: ordered output keeps the order inside arrays");
}

void test_chatml_families_keep_client_order() {
    // emit_chatml_assistant_calls inserts the arguments string as received for qwen3_5, qwen3_5_text, qwen3_next and the generic
    // ChatML fallback: the prompt now carries the client's order (it used to carry the sorted order the request parser produced).
    Tokenizer tok;
    ChatTemplateOptions opt;
    opt.enable_thinking = false;
    const std::vector<ChatMessage> msgs{{"user", "x"}, {"assistant", "", "", "", {{"c1", "draw", R"({"y":1,"x":2})"}}}};
    const std::string prompt = tok.apply_chat_template("qwen3_5", msgs, opt);
    check(has(prompt, R"("arguments":{"y":1,"x":2})"), "qwen3_5: the arguments string reaches the prompt in the client's order");
}

// ---- the three HTTP handlers: object `arguments` / `input` must reach the render in the client's order -----------
// A real server runs in-process against a stub backend and a byte-level tokenizer, so the prompt the backend receives can be
// decoded and inspected. Removing JsonParser::Order::Arguments from any of the three request handlers makes these checks fail.
// Feed the same body across text and control-token boundaries. No completion
// may consume a later call to make a truncated argument look well-formed.
void test_qwen_container_delimiters() {
    const std::unordered_map<std::string, ToolParamSchema> tools{
        {"edit", {{{"path", "string"}, {"edits", "array"}, {"opts", "object"}}}},
        {"log", {{{"content", "string"}}}}
    };
    const std::string start = "<function=edit>\n<parameter=edits>\n";
    const std::string close = "\n</parameter>\n</parameter>\n";
    const std::string path = "<parameter=path>\na.cpp\n</parameter>\n";
    const std::string after = "<function=log>\n<parameter=content>\nhello\n</parameter>\n</function>";
    const std::string literal = R"([{"oldText":"</parameter><parameter=path>"}])";
    const auto parse = [&](const std::string& body) {
        ParsedToolCall tc;
        return parse_xml_tool_call(body, tools, tc) ? tc.arguments_json : std::string{};
    };
    check(parse(start + "[]" + close + path + "</function>") == R"({"edits":[],"path":"a.cpp"})",
          "array with one duplicate line, then a second parameter");
    check(parse("<function=edit>\r\n<parameter=opts>\r\n{}\r\n</parameter>\r\n</parameter>\r\n</function>") ==
          R"({"opts":{}})", "CRLF duplicate object close");
    check(parse("<function=edit>\n<parameter=path>\nhello" + close + "</function>") ==
          R"({"path":"hello\n</parameter>"})", "literal closing line survives in a string");
    check(parse(start + literal + "\n</parameter>\n</function>") == "{\"edits\":" + literal + "}",
          "valid JSON string preserves both kinds of tags");
    for (const std::string& bad : std::vector<std::string>{
             "[{" + close, "{}" + close, "[]\n</parameter></parameter>\n", "[]</parameter>\n</parameter>\n",
             "[]" + close + "</parameter>\n", R"([{"old":"a","old":"b"}])" + close,
             "[]" + close + "junk", "[]" + close + path + path,
             "[]" + close + "<parameter=opts>\n{}" + close}) {
        check(parse(start + bad + "</function>").empty(), "reject ambiguous container recovery");
    }
    check(parse(start + literal + "\n" + path + "</function>") ==
          "{\"edits\":" + literal + ",\"path\":\"a.cpp\"}",
          "complete container can still precede an omitted close, with quoted tags inside");
    check(parse(start + "[]\n<parameter=opts>\n{}" + close + "</function>").empty(),
          "a missing close and duplicated close cannot jointly authorize recovery");
    check(parse(start + "[{\"x\":\"\n" + path + "</function>").empty(),
          "unclosed JSON cannot be split at an embedded opener");
    for (const std::string& bad : std::vector<std::string>{
             R"(["bad\q"])", R"(["\ud800"])", R"(["\udfff"])", "[\"actual\nnewline\"]",
             "[\"raw\ttab\"]", "[\"\xc0\xa0\"]", "[1e999]", "[1e-9999]", "[01]", "[1.]",
             "[123456789012345678901234567890]", R"([{"a":1,"\u0061":2}])"}) {
        check(parse(start + bad + close + "</function>").empty(), "reject lossy JSON before a repeated closer");
    }
    check(!parse(start + R"([{"oldText":"\ud83d\ude00\\\"\/\n","x":-1.25e+1}])" + close + "</function>").empty(),
          "a complete surrogate pair, valid escapes and a finite number still recover");
    const std::string text = "<function=edit>\n<parameter=path>\n";
    const std::string later = "<parameter=edits>\n[]\n</parameter>\n</function>";
    check(parse(text + "x\n" + later) == R"({"path":"x","edits":[]})", "missing close before a real parameter line");
    check(parse(text + "x " + later).empty(), "inline tag cannot split a string");
    check(parse(text + "x<parameter=bad>\n</parameter>\n" + later).empty(), "do not consume an earlier closer");
    check(parse(text + "x<parameter=bad>\n" + later).empty(), "do not consume an earlier opener");
    const std::string good = start + literal + close + path + "</function>";
    const std::string broken = start + "[]" + close + "<parameter=path>\nabc</function>";
    ParsedToolCall probe;
    check(!parse_xml_tool_call(good, tools, probe, /*framed=*/false), "no recovery at an unconfirmed close");
    check(parse(broken + "\n</tool_call>\n<tool_call>\n" + after).empty(), "recovery cannot span calls");
    for (bool control : {false, true}) for (bool events : {false, true}) for (bool valid : {false, true}) {
        bool ok = true;
        for (size_t step = 1; step <= good.size() + 1; ++step) {
            ToolCallStreamParser parser(tools);
            parser.stream_calls(events);
            if (control) parser.use_control_token_ids(100, 101);
            std::vector<ParsedToolCall> calls;
            std::unordered_map<int, std::string> pieces;
            const auto collect = [&](const ToolParseOut& out) {
                for (const auto& c : out.calls) calls.push_back(c);
                for (const auto& e : out.events) {
                    if (e.kind == ToolStreamEvent::Args) pieces[e.call.index] += e.text;
                    if (e.kind == ToolStreamEvent::End && !e.cut)
                        ok &= pieces[e.call.index] == e.call.arguments_json;
                }
            };
            const auto feed = [&](int id, const std::string& text) {
                if (control) parser.note_visible_token(id, text);
                collect(parser.push(text));
            };
            const auto frame = [&](const std::string& body) {
                if (control) feed(100, "<tool_call>");
                std::string s = control ? body : "<tool_call>" + body + "</tool_call>";
                for (size_t off = 0; off < s.size(); off += step) feed(1, s.substr(off, step));
                if (control) feed(101, "</tool_call>");
            };
            frame(valid ? good : broken);
            feed(1, "\n");
            frame(after);
            collect(parser.finish());
            if (valid) {
                ok &= calls.size() == 2 && calls[0].name == "edit" &&
                      calls[0].arguments_json == "{\"edits\":" + literal + ",\"path\":\"a.cpp\"}" &&
                      calls[1].name == "log" && calls[1].arguments_json == R"({"content":"hello"})";
            } else {
                for (const auto& c : calls) ok &= c.name != "edit";
            }
        }
        check(ok, "framed XML, all chunk sizes, no cross-call repair or inconsistent deltas");
    }
}

Tokenizer make_byte_tokenizer() {
    std::vector<int> bs, cs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b)
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); cs.push_back(256 + n++); }
    std::string vocab;
    for (size_t i = 0; i < cs.size(); ++i) {
        std::string ch;
        json_append_utf8(ch, (uint32_t)cs[i]);
        vocab += (i ? "," : "") + json_escape(ch) + ":" + std::to_string(i);
    }
    const auto dir = std::filesystem::temp_directory_path() / ("xe-arg-order-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << "{\"model\":{\"type\":\"BPE\",\"vocab\":{" << vocab << "},\"merges\":[]},\"added_tokens\":["
        "{\"id\":248045,\"content\":\"<|im_start|>\",\"special\":true},{\"id\":248046,\"content\":\"<|im_end|>\",\"special\":true},"
        "{\"id\":248058,\"content\":\"<tool_call>\",\"special\":true},{\"id\":248059,\"content\":\"</tool_call>\",\"special\":true},"
        "{\"id\":248068,\"content\":\"<think>\",\"special\":true},{\"id\":248069,\"content\":\"</think>\",\"special\":true}]}";
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok && tok.decode(tok.encode("<parameter=a>")) == "<parameter=a>", "fixture: byte-level tokenizer round-trips text");
    return tok;
}

std::mutex g_prompt_mu;
std::vector<int32_t> g_prompt_ids;
std::vector<int32_t> g_script;  // tokens the stub backend emits (guarded by g_prompt_mu); empty = none

void test_http_handlers_keep_order() {
    const Tokenizer tok = make_byte_tokenizer();
    HttpServerConfig cfg;
    cfg.port = http_test::test_port();
    cfg.model_id = "stub";
    cfg.model_family = "qwen4";
    cfg.default_thinking = false;
    std::thread server([&] {
        run_openai_http_server(cfg, tok, [](const GenerateRequest& r, TokenCallback cb) {
            std::vector<int32_t> script;
            { std::lock_guard<std::mutex> lock(g_prompt_mu); g_prompt_ids = r.prompt_ids; script = g_script; }
            GenerateStats st;
            st.prompt_tokens = (int)r.prompt_ids.size();
            for (int32_t t : script) {
                if (!cb(t, nullptr)) break;
                ++st.completion_tokens;
            }
            st.finish_reason = "stop";
            return st;
        });
    });
    const auto ask = [&](const std::string& path, const std::string& body, const std::string& what) {
        { std::lock_guard<std::mutex> lock(g_prompt_mu); g_prompt_ids.clear(); }
        http_test::Client c(cfg.port);
        c.send(http_test::post(body, path));
        const std::string resp = c.response();
        check(resp.rfind("HTTP/1.1 200", 0) == 0, what + ": HTTP 200 (" + resp.substr(0, 100) + ")");
        std::lock_guard<std::mutex> lock(g_prompt_mu);
        return param_names(tok.decode(g_prompt_ids, false));
    };
    const std::vector<std::string> want{"color", "x1", "y1", "x2"};
    const std::string obj = R"({"color":"red","x1":1,"y1":2,"x2":3})";
    check(ask("/v1/chat/completions",
              R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"draw","arguments":)" + obj +
              R"(}}]},{"role":"tool","tool_call_id":"c1","content":"ok"}]})", "chat object arguments") == want,
          "handler: chat completions, object `arguments` rendered in the client's order");
    check(ask("/v1/chat/completions",
              R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"draw","arguments":)" + json_escape(obj) +
              R"(}}]},{"role":"tool","tool_call_id":"c1","content":"ok"}]})", "chat string arguments") == want,
          "handler: chat completions, string `arguments` rendered in the client's order");
    check(ask("/v1/messages",
              R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"draw","input":)" + obj +
              R"(}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"ok"}]}]})", "anthropic") == want,
          "handler: Anthropic Messages, `input` object rendered in the client's order");
    check(ask("/v1/responses",
              R"({"model":"m","max_output_tokens":4,"input":[{"role":"user","content":"hi"},{"type":"function_call","call_id":"c1","name":"draw","arguments":)" + obj +
              R"(},{"type":"function_call_output","call_id":"c1","output":"ok"}]})", "responses") == want,
          "handler: Responses, object `arguments` rendered in the client's order");
    check(ask("/v1/messages",
              R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"draw","input":)" + json_escape(obj) +
              R"(}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"ok"}]}]})", "anthropic string input") == want,
          "handler: Anthropic Messages, string `input` rendered in the client's order");
    check(ask("/v1/responses",
              R"({"model":"m","max_output_tokens":4,"input":[{"role":"user","content":"hi"},{"type":"function_call","call_id":"c1","name":"draw","arguments":)" + json_escape(obj) +
              R"(},{"type":"function_call_output","call_id":"c1","output":"ok"}]})", "responses string arguments") == want,
          "handler: Responses, string `arguments` rendered in the client's order");

    {
        // Anthropic multi-thinking-block assistant turn: exact block text and chronological order
        // (thinking, text, thinking, tool_use) must survive translation into the Qwen4 prompt.
        { std::lock_guard<std::mutex> lock(g_prompt_mu); g_prompt_ids.clear(); }
        http_test::Client mc(cfg.port);
        mc.send(http_test::post(R"({"model":"m","max_tokens":4,"messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","content":[
              {"type":"thinking","thinking":"first exact"},
              {"type":"text","text":"visible between"},
              {"type":"thinking","thinking":"second exact"},
              {"type":"tool_use","id":"toolu_1","name":"draw","input":{"y":1,"x":2}}
            ]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"ok"}]}]})", "/v1/messages"));
        const std::string mr = mc.response();
        check(mr.rfind("HTTP/1.1 200", 0) == 0, "handler: Anthropic multi-thinking-block turn accepted (" + mr.substr(0, 120) + ")");
        std::string prompt;
        { std::lock_guard<std::mutex> lock(g_prompt_mu); prompt = tok.decode(g_prompt_ids, false); }
        const size_t p0 = prompt.find("first exact");
        const size_t p1 = prompt.find("visible between");
        const size_t p2 = prompt.find("second exact");
        const size_t p3 = prompt.find("<tool_call>");
        check(p0 != std::string::npos && p1 != std::string::npos && p2 != std::string::npos && p3 != std::string::npos &&
                  p0 < p1 && p1 < p2 && p2 < p3,
              "handler: Anthropic multi-thinking blocks render chronologically in the Qwen4 prompt: " + prompt);
        const auto call_order = param_names(prompt);
        check(call_order == std::vector<std::string>({"y", "x"}),
              "handler: Anthropic multi-thinking turn keeps tool argument order");
    }

    // Responses and streams: the model generates the call as XML in the order color,x1,y1,x2; every endpoint, streaming or not,
    // must hand it back in that order (alphabetical would be color,x1,x2,y1).
    {
        std::lock_guard<std::mutex> lock(g_prompt_mu);
        g_script = tok.encode("<tool_call>\n<function=draw>\n<parameter=color>\nred\n</parameter>\n<parameter=x1>\n1\n</parameter>\n"
                              "<parameter=y1>\n2\n</parameter>\n<parameter=x2>\n3\n</parameter>\n</function>\n</tool_call>");
    }
    const std::string props = R"({"color":{"type":"string"},"x1":{"type":"integer"},"y1":{"type":"integer"},"x2":{"type":"integer"}})";
    const std::string schema = R"({"type":"object","properties":)" + props + "}";
    const std::string esc = R"({\"color\":\"red\",\"x1\":1,\"y1\":2,\"x2\":3})";        // inside a JSON string
    const std::string sorted_esc = R"({\"color\":\"red\",\"x1\":1,\"x2\":3,\"y1\":2})";
    const auto generate = [&](const std::string& path, const std::string& body) {
        http_test::Client c(cfg.port);
        c.send(http_test::post(body, path));
        return has(body, "\"stream\":true") ? c.until_closed() : c.response();  // SSE ends with the connection
    };
    const std::string chat_tools = R"("tools":[{"type":"function","function":{"name":"draw","parameters":)" + schema + "}}]";
    for (const char* stream : {"false", "true"}) {
        const std::string st = std::string("\"stream\":") + stream;
        const std::string tag = std::string(" (stream=") + stream + ")";
        std::string r = generate("/v1/chat/completions", R"({"model":"m","max_tokens":200,)" + st + "," + chat_tools + R"(,"messages":[{"role":"user","content":"hi"}]})");
        check(has(r, esc) && !has(r, sorted_esc), "generate: chat completions returns the arguments in generated order" + tag);
        r = generate("/v1/messages", R"({"model":"m","max_tokens":200,)" + st + R"(,"tools":[{"name":"draw","input_schema":)" + schema + R"(}],"messages":[{"role":"user","content":"hi"}]})");
        // A streamed tool_use input arrives as input_json_delta pieces: join them as a client does.
        const bool anthropic_ok = std::string(stream) == "true" ? joined_partial_json(r) == R"({"color":"red","x1":1,"y1":2,"x2":3})"
                                  : (has(r, R"("input":{"color":"red","x1":1,"y1":2,"x2":3})"));
        check(anthropic_ok, "generate: Anthropic Messages returns the input in generated order" + tag);
        r = generate("/v1/responses", R"({"model":"m","max_output_tokens":200,)" + st + R"(,"tools":[{"type":"function","name":"draw","parameters":)" + schema + R"(}],"input":"hi"})");
        check(has(r, esc) && !has(r, sorted_esc), "generate: Responses returns the arguments in generated order" + tag);
    }
    // Real byte tokenizer -> stub backend -> HTTP / SSE. Accept exactly the
    // declared array, including a literal tag in its JSON string.
    {
        std::lock_guard<std::mutex> lock(g_prompt_mu);
        g_script = tok.encode("<tool_call>\n<function=edit>\n<parameter=edits>\n"
                              "[{\"oldText\":\"<parameter=path>\"}]\n</parameter>\n</parameter>\n"
                              "<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>");
    }
    const std::string params = R"({"type":"object","properties":{"edits":{"type":"array","items":{"type":"object"}},"path":{"type":"string"}}})";
    const std::string expected = R"({"edits":[{"oldText":"<parameter=path>"}],"path":"x"})";
    for (bool streamed : {false, true}) {
        const std::string start = std::string("{\"model\":\"m\",\"stream\":") + (streamed ? "true" : "false");
        const std::string end = R"(,"messages":[{"role":"user","content":"hi"}],"max_tokens":300})";
        const std::string before = start + R"(,"tools":[{"type":"function","function":{"name":"edit","parameters":)";
        const std::string resp = generate("/v1/chat/completions", before + params + "}}]" + end);
        check(has(resp, json_escape(expected)), "chat: duplicate closer preserves edit array on the wire");
        const std::string anthropic = generate("/v1/messages", start + R"(,"tools":[{"name":"edit","input_schema":)" +
                                                params + "}]" + end);
        check(streamed ? joined_partial_json(anthropic) == expected : has(anthropic, "\"input\":" + expected),
              "Anthropic: complete typed input matches the joined SSE pieces");
        std::string ambiguous = params;
        ambiguous.replace(ambiguous.find("\"array\""), 7, "[\"array\",\"string\"]");
        check(!has(generate("/v1/chat/completions", before + ambiguous + "}}]" + end), json_escape(expected)),
              "a union cannot authorize recovery");
    }
    { std::lock_guard<std::mutex> lock(g_prompt_mu); g_script.clear(); }
    assert(::kill(getpid(), SIGINT) == 0);
    server.join();
}

void test_history_accounts_key_order() {
    // Items stored with store:true come from a body parsed with Order::Arguments; their key_order heap must be charged.
    const auto stored_bytes = [](JsonParser::Order order) {
        std::string args;
        for (int i = 0; i < 40; ++i) args += (i ? "," : "") + std::string("\"parameter_name_number_") + std::to_string(i) + "\":" + std::to_string(i);
        JsonVal body = JsonParser::parse_document(R"({"store":true,"input":[{"type":"function_call","call_id":"c","name":"f","arguments":{)" + args + "}}]}",
                                                  false, order);
        xe2::responses::ResponseHistory history({.bytes = 8 << 20, .responses = 2});
        xe2::responses::ResponseHistory::Request request;
        const auto error = history.resolve(body, request);
        const bool kept = error == xe2::responses::ResponseHistory::Error::None && history.remember("resp_1", std::move(request), {});
        return kept ? history.stats().bytes : size_t(0);
    };
    // 40 key names longer than any small-string buffer. The vector of an identically parsed copy has the same capacity (64, not 40),
    // so the expected extra is exact for the vector term (capacity() vs size()), the `+ 1` per key and the key bytes. The per-key
    // `capacity()` vs `size()` choice cannot be told apart here: the key copies kept in key_order have capacity == size.
    std::string args;
    for (int i = 0; i < 40; ++i) args += (i ? "," : "") + std::string("\"parameter_name_number_") + std::to_string(i) + "\":" + std::to_string(i);
    const JsonVal reference = JsonParser::parse_document(R"({"arguments":{)" + args + "}}", false, JsonParser::Order::Arguments);
    const auto& recorded = reference.at("arguments").key_order;
    size_t expected_extra = recorded.capacity() * sizeof(std::string);
    for (const auto& key : recorded) expected_extra += key.capacity() + 1;
    check(recorded.capacity() != recorded.size(), "history fixture: the recorded vector has spare capacity");
    const size_t plain = stored_bytes(JsonParser::Order::None), ordered = stored_bytes(JsonParser::Order::Arguments);
    check(plain > 0 && ordered == plain + expected_extra,
          "history: the key order of stored items is counted (" + std::to_string(plain) + " -> " + std::to_string(ordered) + " bytes)");
}

void test_ordered_stringify_partial_order() {
    // Keys missing from key_order are appended after the recorded ones, sorted.
    JsonVal v;
    v.type = JsonVal::Object;
    for (const char* k : {"a", "b", "c"}) { v.obj[k].type = JsonVal::Number; v.obj[k].is_int = true; v.obj[k].i64 = k[0] - 'a' + 1; }
    v.key_order = {"b"};
    check(json_stringify_ordered(v) == R"({"b":2,"a":1,"c":3})", "stringify: keys missing from a partial key_order follow, sorted: " + json_stringify_ordered(v));
}

void test_ordered_stringify_duplicate_order() {
    JsonVal v;
    v.type = JsonVal::Object;
    v.obj["a"].type = JsonVal::Number; v.obj["a"].is_int = true; v.obj["a"].i64 = 1;
    v.obj["b"].type = JsonVal::Number; v.obj["b"].is_int = true; v.obj["b"].i64 = 2;
    v.key_order = {"b", "b", "a", "missing", "a"};
    check(json_stringify_ordered(v) == R"({"b":2,"a":1})", "stringify: a key listed twice or missing in key_order is emitted once or skipped: " + json_stringify_ordered(v));
}

}  // namespace

int main() {
    test_measured_case_roundtrip();
    test_already_sorted_unchanged();
    test_values_nested_and_special();
    test_repeated_parameter();
    test_parser_order_modes();
    test_empty_arguments();
    test_duplicate_key_in_string_arguments();
    test_nested_in_arrays();
    test_chatml_families_keep_client_order();
    test_qwen_container_delimiters();
    test_http_handlers_keep_order();
    test_history_accounts_key_order();
    test_ordered_stringify_duplicate_order();
    test_ordered_stringify_partial_order();
    test_hermes_json_body();
    test_other_endpoints();
    test_empty_and_raw_tool_arguments();
    test_anthropic_multiblock_prompt_order();
    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
