// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression for Issue #48: a tool call that starts before </think>.
//
// Qwen4 sometimes opens <tool_call> without closing its reasoning block first. The reasoning splitter used
// to end the block only at </think>, so the whole call stayed in reasoning_content and the client got no
// tool call. With tools in the request, the block now also ends at the <tool_call> token.
//
// The request goes through the real OpenAI request parser (prepare_openai_request) and run_generation
// (UTF-8 decode -> reasoning split -> stop strings -> tool-call parser), with a scripted token stream.
//
// Build & run (needs the Level Zero headers, not a GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Isrc tests/test_tool_call_reasoning_cpu.cpp
//       src/tokenizer.cpp src/qwen4_vision.cpp src/structured_output.cpp -Wl,--gc-sections -lpthread -o /tmp/test_tool_call_reasoning_cpu
//   /tmp/test_tool_call_reasoning_cpu
#include "../src/http_server.cpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    ++(ok ? g_pass : g_fail);
}

// Qwen4 control token ids (special, as in the Qwen4-35B-A3B tokenizer.json).
constexpr int32_t kImEnd = 248046;
constexpr int32_t kToolCall = 248058;
constexpr int32_t kToolCallEnd = 248059;
constexpr int32_t kThinkEnd = 248069;
// Ordinary text tokens of the fixture vocabulary (byte-level: "Ġ" = space, "Ċ" = newline).
constexpr int32_t kPlan = 0;   // "Let me check the weather."
constexpr int32_t kNl = 1;     // "\n"
constexpr int32_t kBody = 2;   // "\n<function=get_weather>\n<parameter=city>\nMadrid\n</parameter>\n</function>\n"
constexpr int32_t kAnswer = 3; // "Sunny."

Tokenizer make_tokenizer() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-tool-reasoning-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << R"({
      "model":{"type":"BPE","vocab":{
        "LetĠmeĠcheckĠtheĠweather.":0,"Ċ":1,
        "Ċ<function=get_weather>Ċ<parameter=city>ĊMadridĊ</parameter>Ċ</function>Ċ":2,"Sunny.":3,
        "Ċ<function=get_weather>Ċ":4,"<parameter=city>Ċ":5,"Ċ</parameter>Ċ</function>Ċ":6,
        "</":510,"tool":13766,"_call":13042,">":29,"parameter":15704,"<":27},"merges":[]},
      "added_tokens":[
        {"id":248045,"content":"<|im_start|>","special":true},{"id":248046,"content":"<|im_end|>","special":true},
        {"id":248058,"content":"<tool_call>","special":true},{"id":248059,"content":"</tool_call>","special":true},
        {"id":248068,"content":"<think>","special":true},{"id":248069,"content":"</think>","special":true}]
    })";
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok && tok.token_to_id("<tool_call>") == kToolCall && tok.decode_token_raw(kBody, false).find("Madrid") != std::string::npos,
          "fixture: tokenizer with Qwen4 reasoning and tool tokens loads");
    return tok;
}

const char* kTools = R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",)"
                     R"("properties":{"city":{"type":"string"}},"required":["city"]}}}])";

struct Outcome {
    bool prepared = false;
    std::string prep_error;
    int tool_call_id = -2; // GenerateRequest::thinking_tool_call_id
    GenResult r;
};

Outcome run(const Tokenizer& tok, bool tools, bool thinking, const std::vector<int32_t>& script,
            const std::string& extra = "") {
    HttpServerConfig cfg;
    cfg.model_family = "qwen4_moe";
    cfg.max_seq = 1 << 16;
    std::string body = R"({"messages":[{"role":"user","content":"Weather in Madrid?"}],"chat_template_kwargs":{"enable_thinking":)";
    body += thinking ? "true}" : "false}";
    if (tools) body += std::string(R"(,"tools":)") + kTools;
    body += extra + "}";
    Outcome o;
    PreparedChat p;
    PrepError e;
    o.prepared = prepare_openai_request(cfg, tok, JsonParser::parse(body), /*is_chat=*/true, /*count_only=*/false, p, e);
    o.prep_error = e.message;
    if (!o.prepared) return o;
    o.tool_call_id = p.greq.thinking_tool_call_id;
    GenerateFn gen = [&](const GenerateRequest&, TokenCallback cb) {
        GenerateStats st;
        for (int32_t t : script) {
            if (!cb(t, nullptr)) break;
            ++st.completion_tokens;
        }
        st.finish_reason = "stop";
        return st;
    };
    xe2::HttpMetricsRegistry metrics;
    o.r = run_generation(cfg, tok, gen, p, /*cfd=*/-1, GenSink{}, metrics);
    return o;
}

bool is_weather_call(const GenResult& r) {
    if (r.tool_calls.size() != 1) return false;
    const auto& tc = r.tool_calls[0];
    return tc.name == "get_weather" && tc.arguments_json.find("\"city\"") != std::string::npos &&
           tc.arguments_json.find("Madrid") != std::string::npos;
}

void test_issue48() {
    const Tokenizer tok = make_tokenizer();

    // The bug: reasoning, then <tool_call> without </think>.
    const Outcome bug = run(tok, true, true, {kPlan, kNl, kToolCall, kBody, kToolCallEnd, kImEnd});
    check(bug.prepared, "request with tools and thinking prepares (" + bug.prep_error + ")");
    check(bug.tool_call_id == kToolCall, "tool requests pass the <tool_call> id to the thinking budget");
    check(is_weather_call(bug.r), "#48: a call that starts before </think> is returned as a tool call");
    check(bug.r.full_reasoning == "Let me check the weather.\n", "#48: reasoning_content stops at the call");
    check(bug.r.full_reasoning.find("<tool_call>") == std::string::npos && bug.r.full_reasoning.find("Madrid") == std::string::npos,
          "#48: the call no longer leaks into reasoning_content");
    check(bug.r.full_content.find("<tool_call>") == std::string::npos, "#48: no raw tool markup in content");

    // A </think> the model emits after such a call does not reach the client.
    const Outcome late = run(tok, true, true, {kPlan, kToolCall, kBody, kToolCallEnd, kThinkEnd, kImEnd});
    check(is_weather_call(late.r) && late.r.full_content.find("</think>") == std::string::npos,
          "#48: a late </think> after the call is dropped");

    // The usual order is unchanged.
    const Outcome normal = run(tok, true, true, {kPlan, kThinkEnd, kNl, kToolCall, kBody, kToolCallEnd, kImEnd});
    check(is_weather_call(normal.r) && normal.r.full_reasoning == "Let me check the weather.",
          "reasoning, </think>, then a tool call: unchanged");
    const Outcome answer = run(tok, true, true, {kPlan, kThinkEnd, kNl, kAnswer, kImEnd});
    check(answer.r.tool_calls.empty() && answer.r.full_reasoning == "Let me check the weather." && answer.r.full_content == "Sunny.",
          "reasoning, </think>, then text: unchanged");

    // Thinking off: the prompt closes the block, the call is a normal tool call.
    const Outcome off = run(tok, true, false, {kToolCall, kBody, kToolCallEnd, kImEnd});
    check(is_weather_call(off.r) && off.r.full_reasoning.empty(), "thinking off: tool call unchanged");

    // Without tools in the request nothing changes: the special tool tokens are not output, and the
    // reasoning is not split at them.
    const Outcome no_tools = run(tok, false, true, {kPlan, kToolCall, kBody, kToolCallEnd, kImEnd});
    check(no_tools.tool_call_id == -1, "no tools: thinking_tool_call_id stays -1");
    check(no_tools.r.tool_calls.empty() && no_tools.r.full_content.empty() &&
          no_tools.r.full_reasoning.find("Madrid") != std::string::npos,
          "no tools: text after the token stays reasoning (unchanged)");
}

void test_qwen_controls() {
    const Tokenizer tok = make_tokenizer();
    // Ordinary Qwen4 IDs spelling the same bytes as a control tag.
    const std::vector<int32_t> payload = {510, 13766, 13042, 29};
    const auto literal = [&](const Outcome& o, const std::string& value) {
        return o.prepared && !o.r.failed && o.r.full_content.empty() && o.r.tool_calls.size() == 1 &&
               o.r.tool_calls[0].name == "get_weather" && o.r.tool_calls[0].arguments_json == "{\"city\":\"" + value + "\"}";
    };
    const auto script = [&](std::vector<int32_t> prefix) {
        prefix.insert(prefix.end(), payload.begin(), payload.end());
        prefix.insert(prefix.end(), {6, kToolCallEnd});
        return prefix;
    };
    check(literal(run(tok, true, true, script({kPlan, kToolCall, 4, 5})), "</tool_call>"),
          "reasoning -> control -> ordinary closing text -> real closing control");
    check(literal(run(tok, true, false, script({5}),
                      R"(,"tool_choice":{"type":"function","function":{"name":"get_weather"}})"), "</tool_call>"),
          "named tool choice prefills the opener and function");
    check(literal(run(tok, true, false, script({4, 5}), R"(,"tool_choice":"required","stop":"UNSEEN")"), "</tool_call>"),
          "required tool choice and stop filter splitting the closing token");
    check(literal(run(tok, true, false, {kToolCall, 4, 5, 510, 15704, 29, 6, kToolCallEnd}), "</parameter>"),
          "ordinary parameter closer on the value line");
    const auto plain = run(tok, true, false, {27, 13766, 13042, 29, kBody, 510, 13766, 13042, 29});
    check(plain.prepared && plain.r.tool_calls.empty() &&
          plain.r.full_content == "<tool_call>" + tok.decode_token_raw(kBody, false) + "</tool_call>",
          "a complete example written as ordinary tokens stays text");
    const auto bad = run(tok, true, false, {kToolCall, kBody, 510, 13766, 13042, 29, kAnswer, kToolCallEnd});
    check(bad.prepared && bad.r.tool_calls.empty() && bad.r.full_content.ends_with("</tool_call>Sunny.</tool_call>"),
          "a text closer after a valid body cannot prematurely emit a call");
    const auto two = run(tok, true, false, {kToolCall, kBody, kToolCallEnd, kNl, kToolCall, kBody, kToolCallEnd},
                         R"(,"stop":"a long stop that buffers several complete control tokens but is never present in the response")");
    check(two.prepared && two.r.full_content.empty() && two.r.tool_calls.size() == 2 &&
          two.r.tool_calls[0].index == 0 && two.r.tool_calls[1].index == 1, "two calls buffered by stop filter");
}

} // namespace

int main() {
    test_issue48();
    test_qwen_controls();
    std::printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "ALL PASSED", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
