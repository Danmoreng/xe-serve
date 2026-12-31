// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression: Anthropic Messages streams a Qwen XML tool call while it decodes.
//
// A streaming /v1/messages client used to get a tool_use block only after </tool_call>: content_block_start, one
// input_json_delta with the whole input and content_block_stop, all at the end of the call. Now the block opens as soon
// as <function=NAME> names a tool of the request, and input_json_delta pieces follow as each parameter is delimited
// (Anthropic's own stream also sends a key and its value once they are complete). The pieces are always a prefix of the
// whole-call parse, so the input a client assembles is the one the whole call would have carried, byte for byte.
//
//   1. the parser (ToolCallStreamParser::stream_calls) on 12 fixtures x 200 random splits of the model's text;
//   2. run_generation with a scripted token stream and a streaming GenSink, fed to MessageAssembler: the client's
//      assembled input equals the whole-call path's, and the block opens before the last argument token;
//   3. a reply cut inside a call (max_tokens) closes the open block with the parameters that were complete;
//   4. the loop guard: a call that may trip it is held until it is whole, so a refused call never reaches the client.
//
// Build & run (needs the Level Zero headers, not a GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Isrc tests/test_anthropic_tool_stream_cpu.cpp
//       src/tokenizer.cpp src/qwen4_vision.cpp src/structured_output.cpp -Wl,--gc-sections -lpthread -o /tmp/test_anthropic_tool_stream_cpu
//   /tmp/test_anthropic_tool_stream_cpu
#include "../src/http_server.cpp"
#include "../src/anthropic_api.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) std::printf("[FAIL] %s\n", what.c_str());
    ++(ok ? g_pass : g_fail);
}

using Schemas = std::unordered_map<std::string, ToolParamSchema>;

const Schemas kSchemas{
    {"Bash", {{{"command", "string"}, {"description", "string"}, {"timeout", "number"}}}},
    {"Edit", {{{"file_path", "string"}, {"old_string", "string"}, {"new_string", "string"}, {"replace_all", "boolean"}}}},
    {"Grep", {{{"pattern", "string"}, {"glob", "string"}, {"head_limit", "integer"}, {"paths", "array"}, {"opts", "object"}}}},
    {"Ls", {}},
};

// What the parser makes of TEXT in the given split: the text, the whole calls, and (streaming) per call its Start,
// the joined Args pieces, its End, and the byte offset of the push that produced its Start.
struct Seen {
    std::string text;
    std::vector<ParsedToolCall> calls;
    struct Streamed {
        ParsedToolCall start, end;
        std::string joined;
        bool prefix_ok = true, cut = false, ended = false;
        size_t start_at = 0;
    };
    std::vector<Streamed> streamed;
};

Seen parse(const std::string& text, const std::vector<size_t>& cuts, bool stream, bool length_limited = false) {
    ToolCallStreamParser p(kSchemas, ToolFormat::Qwen);
    p.stream_calls(stream);
    Seen s;
    size_t pushed = 0;
    auto take = [&](const ToolParseOut& out) {
        if (!stream) {
            s.text += out.content;
            for (const auto& c : out.calls) s.calls.push_back(c);
            return;
        }
        for (const auto& ev : out.events) {
            switch (ev.kind) {
                case ToolStreamEvent::Text: s.text += ev.text; break;
                case ToolStreamEvent::Call: s.calls.push_back(ev.call); break;
                case ToolStreamEvent::Start: s.streamed.push_back({}); s.streamed.back().start = ev.call; s.streamed.back().start_at = pushed; break;
                case ToolStreamEvent::Args: s.streamed.back().joined += ev.text; break;
                case ToolStreamEvent::End:
                    s.streamed.back().end = ev.call;
                    s.streamed.back().cut = ev.cut;
                    s.streamed.back().ended = true;
                    if (!ev.cut) s.calls.push_back(ev.call);
                    break;
            }
        }
    };
    size_t at = 0;
    for (size_t c : cuts) {
        pushed = c;
        take(p.push(text.substr(at, c - at)));
        at = c;
    }
    pushed = text.size();
    take(p.push(text.substr(at)));
    take(p.finish(length_limited));
    return s;
}

std::vector<size_t> every_byte(size_t n) {
    std::vector<size_t> cuts;
    for (size_t i = 1; i < n; ++i) cuts.push_back(i);
    return cuts;
}

std::vector<size_t> random_cuts(size_t n, std::mt19937& rng) {
    std::vector<size_t> cuts;
    if (n < 2) return cuts;
    std::uniform_int_distribution<int> step(1, 9);
    for (size_t at = step(rng); at < n; at += step(rng)) cuts.push_back(at);
    return cuts;
}

std::string call(const std::string& name, const std::vector<std::pair<std::string, std::string>>& params, const char* nl = "\n") {
    std::string b = std::string("<tool_call>") + nl + "<function=" + name + ">" + nl;
    for (const auto& [k, v] : params) b += "<parameter=" + k + ">" + nl + v + nl + "</parameter>" + nl;
    return b + "</function>" + nl + "</tool_call>";
}

struct Fixture {
    const char* name;
    std::string text;
    int streamed; // calls that stream (Start .. End)
};

std::vector<Fixture> fixtures() {
    return {
        {"Claude Code Bash", call("Bash", {{"command", "git status --short && git log --oneline -3"}, {"description", "Show the tree"}}), 1},
        {"multi-line Edit with escapes and non-ASCII",
         "I will fix it.\n\n" + call("Edit", {{"file_path", "/w/src/a.cpp"},
                                             {"old_string", "\tif (x) {\n\t\treturn \"a\\\\b\";\n\t}"},
                                             {"new_string", "\tif (x) {\n\t\treturn \"Grüße 東京 ☀\";\n\t}"},
                                             {"replace_all", "false"}}), 1},
        {"two calls with text around", "First.\n" + call("Ls", {}) + "\n" + call("Bash", {{"command", "ls"}}) + "\nDone.", 2},
        {"typed values", call("Grep", {{"pattern", "fn main"}, {"head_limit", "20"}, {"paths", "[\"src\", \"tests\"]"},
                                      {"opts", "{\"i\": true, \"n\": 3}"}, {"glob", "*.rs"}}), 1},
        {"untyped and number values", call("Bash", {{"command", "sleep 1"}, {"timeout", "1.5"}}), 1},
        {"CRLF", call("Bash", {{"command", "echo hi"}, {"description", "Say hi"}}, "\r\n"), 1},
        {"literal </parameter> in a value",
         "<tool_call>\n<function=Edit>\n<parameter=file_path>\n/w/x.md\n</parameter>\n<parameter=old_string>\n"
         "a </parameter> b\n</parameter>\n<parameter=new_string>\nc\n</parameter>\n</function>\n</tool_call>", 1},
        {"unknown function stays text", call("Nope", {{"x", "1"}}), 0},
        {"Hermes JSON body arrives whole", "<tool_call>\n{\"name\": \"Bash\", \"arguments\": {\"command\": \"pwd\"}}\n</tool_call>", 0},
        {"plain text", "No tool is needed here; the answer is 42.", 0},
        {"no parameters", call("Ls", {}), 1},
        {"long value", call("Bash", {{"command", std::string(3000, 'x') + " | wc -c"}, {"description", "Count"}}), 1},
    };
}

void test_parser_splits() {
    std::mt19937 rng(20261220);
    for (const auto& f : fixtures()) {
        const Seen whole = parse(f.text, {}, false);
        bool same_text = true, same_calls = true, joined_ok = true, starts = true, ended = true, early = true, prefix = true;
        for (int round = 0; round < 200; ++round) {
            const auto cuts = random_cuts(f.text.size(), rng);
            const Seen w = parse(f.text, cuts, false);
            const Seen s = parse(f.text, cuts, true);
            same_text &= s.text == whole.text && w.text == whole.text;
            same_calls &= s.calls.size() == whole.calls.size();
            for (size_t i = 0; same_calls && i < s.calls.size(); ++i) {
                same_calls &= s.calls[i].name == whole.calls[i].name && s.calls[i].arguments_json == whole.calls[i].arguments_json &&
                              s.calls[i].index == whole.calls[i].index;
            }
            starts &= (int)s.streamed.size() == f.streamed;
            for (const auto& st : s.streamed) {
                ended &= st.ended && !st.cut && st.start.id == st.end.id && st.start.name == st.end.name;
                joined_ok &= st.joined == st.end.arguments_json;
                // Start comes with the push that completes <function=NAME> (a push is at most 9 bytes here)
                const size_t name_end = f.text.find('>', f.text.find("<function=" + st.start.name));
                early &= st.start_at <= name_end + 9;
            }
        }
        // every piece of a streamed call is a prefix of the whole parse (checked on one split, piece by piece)
        {
            ToolCallStreamParser p(kSchemas, ToolFormat::Qwen);
            p.stream_calls(true);
            std::string joined;
            std::vector<std::string> prefixes;
            for (size_t i = 0; i < f.text.size(); ++i) {
                for (const auto& ev : p.push(f.text.substr(i, 1)).events) {
                    if (ev.kind == ToolStreamEvent::Start) joined.clear();
                    if (ev.kind == ToolStreamEvent::Args) {
                        joined += ev.text;
                        prefixes.push_back(joined);
                    }
                    if (ev.kind == ToolStreamEvent::End) {
                        for (const auto& pre : prefixes) prefix &= ev.call.arguments_json.starts_with(pre);
                        prefixes.clear();
                    }
                }
            }
        }
        const std::string n = f.name;
        check(same_text, n + ": streamed text equals the whole-call text, 200 splits");
        check(same_calls, n + ": streamed calls equal the whole calls (name, index, arguments_json)");
        check(starts, n + ": " + std::to_string(f.streamed) + " call(s) streamed");
        check(ended && joined_ok, n + ": the pieces join to End's arguments_json, End matches Start");
        check(early, n + ": Start comes with the push that completes the name");
        check(prefix, n + ": every joined piece is a prefix of the whole parse");
    }
}

void test_parser_edges() {
    // A parameter written twice: the whole parse refuses the body (it becomes text); a streamed call is already
    // open, so it closes cut, with the parameter that was delimited before the repeat.
    const std::string dup = call("Bash", {{"command", "ls"}, {"description", "a"}, {"command", "pwd"}});
    const Seen w = parse(dup, every_byte(dup.size()), false);
    const Seen s = parse(dup, every_byte(dup.size()), true);
    check(w.calls.empty() && w.text.find("<function=Bash>") != std::string::npos, "repeated parameter: whole path keeps the text");
    check(s.streamed.size() == 1 && s.streamed[0].cut && s.calls.empty() && s.text.empty(),
          "repeated parameter: the streamed call ends cut, and no call is run");
    check(!s.streamed.empty() && s.streamed[0].end.arguments_json == "{\"command\":\"ls\",\"description\":\"a\"}" &&
              s.streamed[0].joined == s.streamed[0].end.arguments_json,
          "repeated parameter: the cut call keeps the parameters before the repeat");

    // Output cut by max_tokens inside the second parameter: the open call closes with the first parameter.
    const std::string full = call("Bash", {{"command", "make -j8"}, {"description", "Build it all"}});
    const std::string cut = full.substr(0, full.find("Build it"));
    const Seen wc = parse(cut, every_byte(cut.size()), false, /*length_limited=*/true);
    const Seen sc = parse(cut, every_byte(cut.size()), true, /*length_limited=*/true);
    check(wc.calls.empty() && wc.text.empty(), "max_tokens inside a call: whole path drops it (#170)");
    check(sc.streamed.size() == 1 && sc.streamed[0].cut && sc.streamed[0].end.arguments_json == "{\"command\":\"make -j8\"}" &&
              sc.streamed[0].joined == sc.streamed[0].end.arguments_json && sc.calls.empty(),
          "max_tokens inside a call: the open block closes with the complete parameter, marked cut");

    // The outer </tool_call> missing at the end of the output: the whole function is recovered in both paths.
    const std::string open = full.substr(0, full.find("</tool_call>"));
    const Seen wo = parse(open, every_byte(open.size()), false);
    const Seen so = parse(open, every_byte(open.size()), true);

    // A call that arrives in one push is never opened early: it goes out whole, as before.
    const Seen one = parse(full, {}, true);
    check(one.streamed.empty() && one.calls.size() == 1, "one push: the call arrives whole (a Call event)");
    check(wo.calls.size() == 1 && so.calls.size() == 1 && !so.streamed.empty() && !so.streamed[0].cut &&
              so.calls[0].arguments_json == wo.calls[0].arguments_json,
          "missing </tool_call>: the streamed call ends whole, as the whole path recovers it");
}

// ---- run_generation with a scripted token stream ---------------------------------------------------------------

constexpr int32_t kToolCall = 248058;
constexpr int32_t kToolCallEnd = 248059;
constexpr int32_t kFn = 0;      // "\n<function=Edit>\n"
constexpr int32_t kPath = 1;    // "<parameter=file_path>\n/w/a.txt\n</parameter>\n"
constexpr int32_t kOldOpen = 2; // "<parameter=old_string>\n"
constexpr int32_t kOld = 3;     // "one two"
constexpr int32_t kParamEnd = 4; // "\n</parameter>\n"
constexpr int32_t kNewOpen = 5; // "<parameter=new_string>\n"
constexpr int32_t kNew = 6;     // "three"
constexpr int32_t kFnEnd = 7;   // "</function>\n"
constexpr int32_t kText = 8;    // "Editing."
constexpr int32_t kNew2 = 9;    // "four"

Tokenizer make_tokenizer() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-tool-stream-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << R"({
      "model":{"type":"BPE","vocab":{
        "Ċ<function=Edit>Ċ":0,"<parameter=file_path>Ċ/w/a.txtĊ</parameter>Ċ":1,"<parameter=old_string>Ċ":2,"oneĠtwo":3,
        "Ċ</parameter>Ċ":4,"<parameter=new_string>Ċ":5,"three":6,"</function>Ċ":7,"Editing.":8,"four":9},"merges":[]},
      "added_tokens":[
        {"id":248045,"content":"<|im_start|>","special":true},{"id":248046,"content":"<|im_end|>","special":true},
        {"id":248058,"content":"<tool_call>","special":true},{"id":248059,"content":"</tool_call>","special":true},
        {"id":248068,"content":"<think>","special":true},{"id":248069,"content":"</think>","special":true}]
    })";
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok && tok.token_to_id("<tool_call>") == kToolCall && tok.decode_token_raw(kOld, false) == "one two",
          "fixture: tokenizer with Qwen4 tool tokens loads");
    return tok;
}

const char* kTools = R"([{"type":"function","function":{"name":"Edit","parameters":{"type":"object","properties":{)"
                     R"("file_path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"}},)"
                     R"("required":["file_path","old_string","new_string"]}}}])";

const std::vector<int32_t> kCall{kToolCall, kFn, kPath, kOldOpen, kOld, kParamEnd, kNewOpen, kNew, kParamEnd, kFnEnd, kToolCallEnd};

struct Wire {
    GenResult r;
    std::string sse;         // what a streaming /v1/messages client reads
    std::string message;     // message_json
    std::string stop_reason;
    int open_token = -1;     // the token count when the first tool_use block opened
    int last_arg_token = -1; // the token that ends the last argument's value
};

Wire run(const Tokenizer& tok, const std::vector<int32_t>& script, bool stream, int guard = 0, const char* reason = "stop") {
    HttpServerConfig cfg;
    cfg.model_family = "qwen4_moe";
    cfg.max_seq = 1 << 16;
    cfg.tool_loop_guard = guard;
    const std::string body = std::string(R"({"messages":[{"role":"user","content":"Edit it."}],)"
                                         R"("chat_template_kwargs":{"enable_thinking":false},"tools":)") + kTools + "}";
    PreparedChat p;
    PrepError e;
    Wire w;
    if (!prepare_openai_request(cfg, tok, JsonParser::parse(body), /*is_chat=*/true, /*count_only=*/false, p, e)) {
        check(false, "fixture: request prepares: " + e.message);
        return w;
    }
    int emitted = 0;
    GenerateFn gen = [&](const GenerateRequest&, TokenCallback cb) {
        GenerateStats st;
        for (int32_t t : script) {
            ++emitted;
            if (!cb(t, nullptr)) break;
            ++st.completion_tokens;
        }
        st.finish_reason = reason;
        return st;
    };
    xe2::anthropic::MessageAssembler asm_msg("msg_test", "m");
    auto send = [&](const std::string& ev) { w.sse += ev; return true; };
    GenSink sink;
    sink.on_content = [&](const std::string& t) { return send(asm_msg.text(t)); };
    sink.on_tool_call = [&](const ParsedToolCall& tc) {
        if (w.open_token < 0) w.open_token = emitted;
        return send(asm_msg.tool_use(xe2::proto::ToolCallOut{tc.id, tc.name, tc.arguments_json}));
    };
    if (stream) {
        sink.on_tool_start = [&](const ParsedToolCall& tc) {
            if (w.open_token < 0) w.open_token = emitted;
            return send(asm_msg.tool_start(tc.id, tc.name));
        };
        sink.on_tool_args = [&](const std::string& piece) { return send(asm_msg.tool_args(piece)); };
        sink.on_tool_end = [&](const ParsedToolCall& tc) { return send(asm_msg.tool_end(tc.arguments_json)); };
    }
    xe2::HttpMetricsRegistry metrics;
    w.r = run_generation(cfg, tok, gen, p, /*cfd=*/-1, sink, metrics);
    w.stop_reason = xe2::anthropic::stop_reason_for(w.r.stats.finish_reason,
                                                    asm_msg.tool_call_count() > 0 && !w.r.tool_call_cut, !w.r.matched_stop.empty());
    w.sse += asm_msg.finish(w.stop_reason, "", {});
    w.message = asm_msg.message_json(w.stop_reason, "", {});
    for (size_t i = 0; i < script.size(); ++i) if (script[i] == kNew) w.last_arg_token = (int)i + 1;
    return w;
}

// TEXT with every tool_use id ("toolu_...") replaced by "toolu_": ids are fresh per call.
std::string without_ids(std::string text) {
    for (size_t at = text.find("\"toolu_"); at != std::string::npos; at = text.find("\"toolu_", at + 7)) {
        text.erase(at + 7, text.find('"', at + 7) - (at + 7));
    }
    return text;
}

// The tool_use blocks a client assembles from the SSE: name and the joined partial_json, by block index.
struct Block {
    std::string type, name, input;
    int deltas = 0;
    bool stopped = false;
};

std::vector<Block> client_blocks(const std::string& sse) {
    std::map<int, Block> by_index;
    size_t at = 0;
    while ((at = sse.find("data: ", at)) != std::string::npos) {
        const size_t end = sse.find('\n', at);
        const JsonVal ev = JsonParser::parse(sse.substr(at + 6, end - at - 6));
        at = end;
        const std::string type = ev.has("type") ? ev.at("type").str : "";
        const int index = ev.has("index") ? (int)ev.at("index").as_int(-1) : -1;
        if (type == "content_block_start") {
            by_index[index].type = ev.at("content_block").at("type").str;
            if (ev.at("content_block").has("name")) by_index[index].name = ev.at("content_block").at("name").str;
        } else if (type == "content_block_delta" && ev.at("delta").at("type").str == "input_json_delta") {
            by_index[index].input += ev.at("delta").at("partial_json").str;
            ++by_index[index].deltas;
        } else if (type == "content_block_stop") {
            by_index[index].stopped = true;
        }
    }
    std::vector<Block> out;
    for (auto& [i, b] : by_index) out.push_back(b);
    return out;
}

void test_wire() {
    const Tokenizer tok = make_tokenizer();
    std::vector<int32_t> script{kText};
    script.insert(script.end(), kCall.begin(), kCall.end());
    const Wire whole = run(tok, script, false);
    const Wire streamed = run(tok, script, true);
    const auto wb = client_blocks(whole.sse), sb = client_blocks(streamed.sse);
    check(wb.size() == 2 && sb.size() == 2 && wb[1].type == "tool_use" && sb[1].type == "tool_use" && sb[1].name == "Edit",
          "wire: a text block and a tool_use block on both paths");
    check(sb.size() == 2 && wb.size() == 2 && sb[1].input == wb[1].input && sb[1].stopped,
          "wire: the input a client assembles equals the whole-call input, byte for byte: " + (sb.size() > 1 ? sb[1].input : ""));
    check(sb.size() == 2 && sb[1].deltas >= 4, "wire: the input arrives in pieces (an empty delta, then one a parameter)");
    check(without_ids(streamed.message) == without_ids(whole.message), "wire: message_json is the same, but for the tool_use id");
    check(streamed.stop_reason == "tool_use" && whole.stop_reason == "tool_use", "wire: stop_reason tool_use");
    check(whole.open_token > streamed.last_arg_token, "tooth: the whole-call path opens the block after the last argument");
    check(streamed.open_token >= 0 && streamed.open_token < streamed.last_arg_token,
          "wire: the block opens at token " + std::to_string(streamed.open_token) + ", before the last argument token " +
              std::to_string(streamed.last_arg_token));
    check(streamed.r.tool_calls.size() == 1 && whole.r.tool_calls.size() == 1 &&
              streamed.r.tool_calls[0].arguments_json == whole.r.tool_calls[0].arguments_json,
          "wire: GenResult::tool_calls is the same");

    // max_tokens inside new_string: the open block closes with the two complete parameters; stop_reason max_tokens.
    const std::vector<int32_t> cut_script{kToolCall, kFn, kPath, kOldOpen, kOld, kParamEnd, kNewOpen, kNew};
    const Wire cut = run(tok, cut_script, true, 0, "length");
    const auto cb = client_blocks(cut.sse);
    check(cb.size() == 1 && cb[0].stopped && cb[0].input == R"({"file_path":"/w/a.txt","old_string":"one two"})" &&
              cut.stop_reason == "max_tokens" && cut.r.tool_call_cut && cut.r.tool_calls.empty(),
          "cut: the open block closes with the complete parameters, stop_reason max_tokens");
    // A call given up inside a value for another one: its block closes with its complete parameter, and neither runs.
    std::vector<int32_t> given_up{kToolCall, kFn, kPath, kOldOpen, kOld};
    given_up.insert(given_up.end(), kCall.begin(), kCall.end());
    const Wire next = run(tok, given_up, true);
    const auto nb = client_blocks(next.sse);
    check(nb.size() == 1 && nb[0].stopped && nb[0].input == R"({"file_path":"/w/a.txt"})" &&
              next.stop_reason == "end_turn" && next.r.tool_call_cut && next.r.tool_calls.empty(),
          "given up: one block, closed with its complete parameter, stop_reason end_turn");
    const Wire cut_whole = run(tok, cut_script, false, 0, "length");
    check(client_blocks(cut_whole.sse).empty() && cut_whole.stop_reason == "max_tokens", "cut: the whole-call path sends no block (#170)");
}

void test_loop_guard() {
    const Tokenizer tok = make_tokenizer();
    std::vector<int32_t> three;
    for (int i = 0; i < 3; ++i) three.insert(three.end(), kCall.begin(), kCall.end());
    const Wire whole = run(tok, three, false, 3);
    const Wire streamed = run(tok, three, true, 3);
    const auto wb = client_blocks(whole.sse), sb = client_blocks(streamed.sse);
    check(whole.r.stats.finish_reason == "tool_loop" && whole.stop_reason == "tool_loop" && wb.size() == 2,
          "guard: the whole-call path sends 2 calls and stops with tool_loop");
    check(streamed.r.stats.finish_reason == "tool_loop" && streamed.stop_reason == "tool_loop" && sb.size() == 2 &&
              sb[0].stopped && sb[1].stopped && sb[1].input == wb[1].input,
          "guard: streaming sends the same 2 calls, the third is held and never opened, tool_loop");
    check(streamed.r.tool_calls.size() == 2, "guard: GenResult has the 2 calls the client got");

    // The third call has the guard's name but other arguments: held until whole, then sent whole, no tool_loop.
    std::vector<int32_t> other = three;
    other[other.size() - 4] = kNew2;
    const Wire held = run(tok, other, true, 3);
    const auto hb = client_blocks(held.sse);
    check(held.r.stats.finish_reason == "stop" && held.stop_reason == "tool_use" && hb.size() == 3 &&
              hb[2].input.find("four") != std::string::npos && hb[2].stopped,
          "guard: a third call with other arguments is held, then sent");
    const Wire off = run(tok, three, true, 0);
    check(client_blocks(off.sse).size() == 3 && off.stop_reason == "tool_use", "guard off: all 3 calls stream");

    // Alternating arguments trip the guard's oscillation rule on the sixth call (threshold 3). That call is held too:
    // the client gets the same five complete blocks as the whole-call path, never a sixth half-open one.
    std::vector<int32_t> alt_a = kCall, alt_b = kCall, alternating;
    alt_b[7] = kNew2;
    for (int i = 0; i < 3; ++i) {
        alternating.insert(alternating.end(), alt_a.begin(), alt_a.end());
        alternating.insert(alternating.end(), alt_b.begin(), alt_b.end());
    }
    const Wire osc = run(tok, alternating, true, 3);
    const auto ob = client_blocks(osc.sse);
    check(osc.r.stats.finish_reason == "tool_loop" && ob.size() == 5 &&
              std::all_of(ob.begin(), ob.end(), [](const Block& b) { return b.stopped; }),
          "guard: an oscillating sixth call is held and never opened");
}

} // namespace

int main() {
    test_parser_splits();
    test_parser_edges();
    test_wire();
    test_loop_guard();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
