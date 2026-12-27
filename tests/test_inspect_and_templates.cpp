// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/checkpoint_inspect.hpp"
#include "../src/hadamard_signs.hpp"
#include "../src/http_server.cpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <sstream>

static void test_qwen_tool_calls() {
    std::unordered_map<std::string, ToolParamSchema> tools;
    tools["write"].param_types["text"] = "string";
    tools["write"].param_types["count"] = "integer";
    const auto test = [&](const std::string& input, const std::string& expected_args) {
        // Every possible two-chunk split, including tool-choice prefill and both outer tags.
        for (size_t split = 0; split <= input.size(); ++split) {
            ToolCallStreamParser parser(tools);
            std::string content;
            std::vector<ParsedToolCall> calls;
            const auto collect = [&](ToolParseOut parts) {
                content += parts.content;
                for (auto& call : parts.calls) calls.push_back(std::move(call));
            };
            collect(parser.push(input.substr(0, split)));
            collect(parser.push(input.substr(split)));
            collect(parser.finish());
            if (expected_args.empty()) {
                assert(calls.empty() && content == input);
            } else {
                assert(content.empty() && calls.size() == 1 && calls.front().name == "write");
                assert(calls.front().arguments_json == expected_args);
            }
        }
    };

    test(R"(<tool_call> {"name":"write","arguments":{"text":"<function=demo>"}} </tool_call>)",
         R"({"text":"<function=demo>"})");
    test(R"(<tool_call>{"name":"write","arguments":{"text":"a\"</tool_call>\\b"}}</tool_call>)",
         R"({"text":"a\"</tool_call>\\b"})");
    test(R"(<tool_call>{"name":"write","arguments":"{\"text\":\"</tool_call>\"}"}</tool_call>)",
         R"({"text":"</tool_call>"})");
    test(R"(<tool_call>{"name":"write","arguments":{"text":"</tool_call><tool_call>{\"name\":\"write\"}"}}</tool_call>)",
         R"({"text":"</tool_call><tool_call>{\"name\":\"write\"}"})");
    test(R"(<tool_call>{"name":"write","arguments":"{broken"}</tool_call>)", "");
    test(R"(<tool_call>{"name":"write","arguments":[1]}</tool_call>)", "");
    test(R"(<tool_call>{"name":"write","arguments":"42"}</tool_call>)", "");
    test(R"(<tool_call>{"name":"write","arguments":true}</tool_call>)", "");
    test(R"(<tool_call>{"name":"write","name":"write","arguments":{}}</tool_call>)", "");
    test(R"(<tool_call>{"name":"write","arguments":"{\"text\":1,\"text\":2}"}</tool_call>)", "");
    test(R"(<tool_call>{"name":"unknown","arguments":{}}</tool_call>)", "");
    test(R"(<tool_call>{"name":"write","arguments":{"text":"</function>"}})", "");
    test("<tool_call>\n<function=write>\n</function>\n</tool_call>", "{}");

    // At EOF the outer closing tag may be absent, but the function and each parameter must be complete.
    for (const std::string& suffix : {std::string(), std::string("</tool_call>")}) {
        test("<tool_call>\n<function=write>\n<parameter=text>\n001\n</parameter>\n"
             "<parameter=count>2</parameter>\n</function>\n" + suffix, R"({"text":"001","count":2})");
        for (const std::string literal : {"</function>", "</tool_call>", "</parameter>", "print </parameter> here"}) {
            test("<tool_call>\n<function=write>\n<parameter=text>\n" + literal +
                 "\n</parameter>\n<parameter=count>2</parameter>\n</function>\n" + suffix,
                 "{\"text\":\"" + literal + "\",\"count\":2}");
        }
        // A value may quote the model's whole call format: embedded tags stay inside the value when each
        // accepted </parameter> is followed by whitespace or a <parameter= whose remaining list parses.
        const std::string block = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call";
        std::string esc;
        for (const char c : block) { if (c == '\n') esc += "\\n"; else if (c == '"') esc += "\\\""; else esc += c; }
        test("<tool_call>\n<function=write>\n<parameter=text>\n" + block + "\n</parameter>\n</function>\n" + suffix,
             "{\"text\":\"" + esc + "\"}");
        test("<tool_call>\n<function=write>\n<parameter=text>\n" + block +
             "\n</parameter>\n<parameter=count>\n2</parameter>\n</function>\n" + suffix,
             "{\"text\":\"" + esc + "\",\"count\":2}");
        test("<tool_call><function=write><parameter=text>x</parameter>junk</parameter></function>" + suffix, "");
        test("<tool_call><function=write><parameter=text>x</parameter><parameter=text>y</parameter></function>" + suffix, "");
        test("<tool_call>\n<function=write>\n<parameter=text>\n001\n</parameter>\n<parameter=text>\n002\n</parameter>\n</function>\n" + suffix, "");
        test("<tool_call><function=write><parameter=text>x</parameter></parameter></function>" + suffix, "");
        test("<tool_call><function=unknown></function>" + suffix, "");
        test("<tool_call><function=write><parameter=text>x</function>" + suffix, "");
        test("<tool_call><function=write><parameter=text>x</parameter><parameter=count>2</function>" + suffix, "");
        test("<tool_call><function=write><parameter=text>x<parameter=count>2</parameter></function>" + suffix, "");
        test("<tool_call><function=write><parameter=text>x</parameter>" + suffix, "");
        test("<tool_call>stray <function=write></function>" + suffix, "");
    }
    const std::string valid = R"(<tool_call>{"name":"write","arguments":{}}</tool_call>)";
    const std::string bad = R"(<tool_call>{"name":"write","arguments":"unfinished</tool_call>)";
    for (const auto& first : {valid, bad}) {
        for (const std::string sep : {"", "\n"}) {
            const auto input = first + sep + valid;
            for (size_t split = 0; split <= input.size(); ++split) {
                ToolCallStreamParser parser(tools);
                auto left = parser.push(input.substr(0, split));
                auto right = parser.push(input.substr(split));
                auto tail = parser.finish();
                assert(left.content + right.content + tail.content == (first == valid ? "" : bad + sep));
                assert(left.calls.size() + right.calls.size() == (first == valid ? 2u : 1u) && tail.calls.empty());
                int index = 0;
                for (const auto& call : left.calls) assert(call.index == index++);
                for (const auto& call : right.calls) assert(call.index == index++);
            }
        }
    }
}

static void test_qwen_nested_control_markup() {
    std::unordered_map<std::string, ToolParamSchema> tools;
    tools["write"].param_types["path"] = "string";
    tools["write"].param_types["content"] = "string";
    // The model quotes its own call format and the inner </tool_call> arrives as a real control token:
    // it must not end the call; parsing keeps collecting until a closing token whose body parses.
    const std::vector<std::pair<int32_t, std::string>> tokens = {
        {248058, "<tool_call>"},
        {-1, "\n<function=write>\n<parameter=path>\ndocs/c.md\n</parameter>\n<parameter=content>\n"
             "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"},
        {248059, "</tool_call>"},
        {-1, "\n</parameter>\n</function>\n"},
        {248059, "</tool_call>"},
    };
    const auto feed = [&](size_t upto) {
        ToolCallStreamParser parser(tools);
        parser.use_control_token_ids(248058, 248059);
        std::string content;
        std::vector<ParsedToolCall> calls;
        for (size_t i = 0; i < upto; ++i) {
            parser.note_visible_token(tokens[i].first, tokens[i].second);
            auto out = parser.push(tokens[i].second);
            content += out.content;
            for (auto& call : out.calls) calls.push_back(std::move(call));
        }
        auto tail = parser.finish();
        content += tail.content;
        for (auto& call : tail.calls) calls.push_back(std::move(call));
        return std::make_pair(content, calls);
    };
    const auto [content, calls] = feed(tokens.size());
    assert(content.empty() && calls.size() == 1 && calls.front().name == "write");
    assert(calls.front().arguments_json ==
           R"({"path":"docs/c.md","content":"<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"})");
    // A stream cut before the real closing tag still recovers the whole call.
    const auto [cut_content, cut_calls] = feed(tokens.size() - 1);
    assert(cut_content.empty() && cut_calls.size() == 1 && cut_calls.front().name == "write");
    assert(cut_calls.front().arguments_json == calls.front().arguments_json);
}

// Regression for the long-agent-session leaks (observed on live serve at 60K-230K token contexts):
// the model imitates its call format as plain text, so the control-token scanner never sees an
// opener and the whole call used to stream out as chat text. A literal opener outside a call must
// frame a call in control mode too; well-formed bodies also parse in plain text mode.
static void test_qwen_literal_markup_fallback() {
    std::unordered_map<std::string, ToolParamSchema> tools;
    tools["bash"].param_types["command"] = "string";
    tools["bash"].param_types["timeout"] = "integer";
    // The two exact payloads that leaked as text in production sessions.
    const std::vector<std::pair<std::string, std::string>> payloads = {
        {"<tool_call>\n<function=bash>\n<parameter=command>\ncd \"D:/Projects/wos-infer\" && ctest --test-dir build/arm64-release 2>&1 | tail -12\n</parameter>\n<parameter=timeout>\n2400\n</parameter>\n</function>\n</tool_call>",
         "{\"command\":\"cd \\\"D:/Projects/wos-infer\\\" && ctest --test-dir build/arm64-release 2>&1 | tail -12\",\"timeout\":2400}"},
        {"<tool_call>\n<function=bash>\n<parameter=command>\ncd \"D:/Projects/wos-infer\" && cmake --build build/arm64-release --target wos-run-qwen4exp wos-test-qwen4exp-spec 2>&1 | tail -8\n</parameter>\n<parameter=timeout>\n300\n</parameter>\n</function>\n</tool_call>",
         "{\"command\":\"cd \\\"D:/Projects/wos-infer\\\" && cmake --build build/arm64-release --target wos-run-qwen4exp wos-test-qwen4exp-spec 2>&1 | tail -8\",\"timeout\":300}"},
    };
    // Plain text mode: the well-formed bodies parse (they always did; the leak was upstream of parsing).
    for (const auto& [input, expected] : payloads) {
        for (size_t split = 0; split <= input.size(); ++split) {
            ToolCallStreamParser parser(tools);
            std::string content;
            std::vector<ParsedToolCall> calls;
            const auto collect = [&](ToolParseOut parts) {
                content += parts.content;
                for (auto& call : parts.calls) calls.push_back(std::move(call));
            };
            collect(parser.push(input.substr(0, split)));
            collect(parser.push(input.substr(split)));
            collect(parser.finish());
            assert(content.empty() && calls.size() == 1 && calls.front().name == "bash");
            assert(calls.front().arguments_json == expected);
        }
    }
    // Control mode, whole call as literal text (no control tokens registered): now a call, not text.
    for (const auto& [input, expected] : payloads) {
        for (size_t split = 0; split <= input.size(); ++split) {
            ToolCallStreamParser parser(tools);
            parser.use_control_token_ids(248058, 248059);
            std::string content;
            std::vector<ParsedToolCall> calls;
            const auto collect = [&](ToolParseOut parts) {
                content += parts.content;
                for (auto& call : parts.calls) calls.push_back(std::move(call));
            };
            collect(parser.push(input.substr(0, split)));
            collect(parser.push(input.substr(split)));
            collect(parser.finish());
            assert(content.empty() && calls.size() == 1 && calls.front().name == "bash");
            assert(calls.front().arguments_json == expected);
        }
    }
    // Mixed framing: literal opener, real control-token close.
    {
        ToolCallStreamParser parser(tools);
        parser.use_control_token_ids(248058, 248059);
        const std::string body = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n";
        parser.note_visible_token(-1, body);
        parser.push(body);
        parser.note_visible_token(248059, "</tool_call>");
        auto out = parser.push("</tool_call>");
        auto tail = parser.finish();
        assert(out.content.empty() && tail.content.empty());
        assert(out.calls.size() == 1 && out.calls.front().name == "bash");
        assert(out.calls.front().arguments_json == R"({"command":"ls"})");
    }
    // Prose that merely mentions the opener without a well-formed body stays text, no call.
    {
        ToolCallStreamParser parser(tools);
        parser.use_control_token_ids(248058, 248059);
        const std::string prose = "Remember the format: <tool_call> opens a call.";
        auto out = parser.push(prose);
        auto tail = parser.finish();
        assert(out.calls.empty() && tail.calls.empty());
        assert(out.content + tail.content == prose);
    }
    // A literal opener inside an open control call's value must not re-trigger framing.
    {
        ToolCallStreamParser parser(tools);
        parser.use_control_token_ids(248058, 248059);
        const std::string body = "\n<function=bash>\n<parameter=command>\necho '<tool_call>'\n</parameter>\n</function>\n";
        parser.note_visible_token(248058, "<tool_call>");
        parser.push("<tool_call>");
        parser.note_visible_token(-1, body);
        parser.push(body);
        parser.note_visible_token(248059, "</tool_call>");
        auto out = parser.push("</tool_call>");
        auto tail = parser.finish();
        assert(out.content.empty() && tail.content.empty());
        // A control-token close only becomes pending at push; the call commits at end of stream.
        assert(out.calls.empty() && tail.calls.size() == 1 && tail.calls.front().name == "bash");
        assert(tail.calls.front().arguments_json == R"({"command":"echo '<tool_call>'"})");
    }
}

// Regression for the two live leak classes observed after the quoted-markup hardening:
// (1) a literal-framed call whose argument quotes nested close spellings used to end at the
// first textual candidate, truncating the body mid-argument and leaking the whole call;
// (2) a multi-line parameter whose own closing tag the model omitted used to swallow the next
// parameter opener and fail the whole-body parse. Markup fragments are assembled by
// concatenation so this fixture never spells a full tag inline.
static void test_qwen_nested_quote_and_missing_closer() {
    std::unordered_map<std::string, ToolParamSchema> tools;
    tools["write"].param_types["text"] = "string";
    tools["write"].param_types["count"] = "integer";
    tools["edit"].param_types["edits"] = "array";
    tools["edit"].param_types["path"] = "string";
    const std::string TO = std::string("<") + "tool_call" + ">";
    const std::string TC = std::string("<") + "/tool_call" + ">";
    const std::string FO = std::string("<") + "function=";
    const std::string FC = std::string("<") + "/function" + ">";
    const std::string PO = std::string("<") + "parameter=";
    const std::string PC = std::string("<") + "/parameter" + ">";

    const auto run = [&](const std::string& input) {
        ToolCallStreamParser parser(tools);
        std::string content;
        std::vector<ParsedToolCall> calls;
        auto o1 = parser.push(input);
        auto o2 = parser.finish();
        content += o1.content + o2.content;
        for (auto* o : {&o1, &o2})
            for (auto& c : o->calls) calls.push_back(std::move(c));
        return std::make_tuple(content, calls);
    };

    // (1) The model omitted the closer of the first parameter: the second opener sat inside the
    // first value and the whole call used to leak. Recovery splits at the known, not-yet-collected
    // parameter and parses the continuation whole.
    {
        const std::string edits_json = "[{\"newText\":\"a<<b\",\"oldText\":\"c>>d\"}]";
        const std::string input = TO + "\n" + FO + "edit>\n" + PO + "edits>\n" + edits_json +
                                  "\n" + PO + "path>\nD:/x/moe.hpp\n" + PC + "\n" + FC + "\n" + TC;
        const auto [content, calls] = run(input);
        assert(content.empty() && calls.size() == 1 && calls.front().name == "edit");
        assert(calls.front().arguments_json ==
               "{\"edits\":[{\"newText\":\"a<<b\",\"oldText\":\"c>>d\"}],\"path\":\"D:/x/moe.hpp\"}");
        // Control-token framing recovers the same call at end of stream.
        ToolCallStreamParser parser(tools);
        parser.use_control_token_ids(248058, 248059);
        const std::string body = "\n" + FO + "edit>\n" + PO + "edits>\n" + edits_json +
                                 "\n" + PO + "path>\nD:/x/moe.hpp\n" + PC + "\n" + FC + "\n";
        parser.note_visible_token(248058, TO);
        parser.push(TO);
        parser.note_visible_token(-1, body);
        parser.push(body);
        parser.note_visible_token(248059, TC);
        parser.push(TC);
        auto tail = parser.finish();
        assert(tail.content.empty() && tail.calls.size() == 1 && tail.calls.front().name == "edit");
        assert(tail.calls.front().arguments_json ==
               "{\"edits\":[{\"newText\":\"a<<b\",\"oldText\":\"c>>d\"}],\"path\":\"D:/x/moe.hpp\"}");
    }
    // Recovery stays fail-closed: an unknown or already-collected embedded key is not a closer,
    // and inline values never recover.
    {
        const std::string unknown = TO + "\n" + FO + "write>\n" + PO + "text>\n001\n" + PO + "junk>\nx\n" +
                                    PC + "\n" + FC + "\n" + TC;
        const auto [uc, ucalls] = run(unknown);
        assert(ucalls.empty() && uc == unknown);
        const std::string dup = TO + "\n" + FO + "write>\n" + PO + "text>\n001\n" + PO + "text>\n002\n" +
                                PC + "\n" + FC + "\n" + TC;
        const auto [dc, dcalls] = run(dup);
        assert(dcalls.empty() && dc == dup);
        const std::string inline_known = TO + FO + "write>" + PO + "text>x" + PO + "count>2" + PC + FC + TC;
        const auto [ic, icalls] = run(inline_known);
        assert(icalls.empty() && ic == inline_known);
    }
    // (2) A literal-framed call whose argument quotes a whole nested block (including the nested
    // close spelling) must end at the real close, not the quoted one.
    {
        const std::string nested = TO + "\n" + FO + "bash>\n" + PO + "command>\nls\n" + PC + "\n" + FC + "\n" + TC;
        // The quoted value must end on its own line (a value carrying a literal closing tag is
        // only accepted when it closes its line); the parser normalizes that outer newline away.
        const std::string quoted = "quoted block:\n" + nested + "\nand more";
        const std::string input = TO + "\n" + FO + "write>\n" + PO + "text>\n" + quoted + "\n" + PC + "\n" + FC + "\n" + TC;
        const auto [content, calls] = run(input);
        assert(content.empty() && calls.size() == 1 && calls.front().name == "write");
        std::string esc;
        for (const char c : quoted) {
            if (c == '\n') esc += "\\n";
            else esc += c;
        }
        assert(calls.front().arguments_json == "{\"text\":\"" + esc + "\"}");
    }
}

static void test_mistral_tool_calls() {
    const std::unordered_map<std::string, ToolParamSchema> tools{{"edit", {}}, {"read", {}}};
    const std::string args = R"({"edits":[{"oldText":"a","newText":"\"} [TOOL_CALLS] \\"}],"path":"demo"})";
    const std::string good = "[TOOL_CALLS]edit[CALL_ID]abc[ARGS]" + args;
    const auto test = [&](const std::string& input, const std::string& text, bool invalid, int count) {
        for (size_t split = 0; split <= input.size(); ++split) {
            ToolCallStreamParser parser(tools, ToolFormat::MistralV15);
            auto a = parser.push(input.substr(0, split));
            auto b = parser.push(input.substr(split));
            auto tail = parser.finish();
            assert(parser.invalid_call() == invalid);
            assert(a.content + b.content + tail.content == text);
            int n = 0;
            for (const auto* part : {&a, &b, &tail}) {
                for (const auto& call : part->calls) {
                    assert(call.index == n++ && call.id == "abc" && call.name == "edit" && call.arguments_json == args);
                }
            }
            assert(n == count);
        }
    };
    test("hello [TOOL_", "hello [TOOL_", false, 0);
    test("before" + good + " \n" + good + "after", "beforeafter", false, 2);
    test(R"(before[TOOL_CALLS]edit[ARGS]{"edits":[{"x":1,"path":"demo"})", "before", true, 0);
    test(R"([TOOL_CALLS]read "limit":1})", "", true, 0);
    test(R"([TOOL_CALLS]edit[ARGS]{"edits":})" + good, "", true, 0);
    test(R"([TOOL_CALLS]edit[ARGS]{"path":"a","path":"b"})", "", true, 0);
    test("[TOOL_CALLS]unknown[ARGS]{}", "", true, 0);
    test("[TOOL_CALLS]read[CALL_ID]abc" + good, "", true, 0);
    test("[TOOL_CALLS]read[CALL_ID][ARGS]{}", "", true, 0);
    test("[TOOL_CALLS]read[CALL_ID]a[CALL_ID]b[ARGS]{}", "", true, 0);
}

int main(int argc, char** argv) {
    test_qwen_tool_calls();
    test_qwen_nested_control_markup();
    test_qwen_literal_markup_fallback();
    test_qwen_nested_quote_and_missing_closer();
    test_mistral_tool_calls();
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("xe-inspect-" + std::to_string(getpid()));
    fs::create_directory(dir);
    std::ofstream(dir / "config.json") << R"({
        "model_type":"qwen4_moe","text_config":{"num_hidden_layers":40,"num_key_value_heads":2,"head_dim":256},
        "quantization_config":{"quant_method":"mixed","format_version":"1","tier":"XeBit4+INT8","had_block":128,"had_seed":101}
    })";
    const std::string header = R"({"weight":{"dtype":"I8","shape":[3],"data_offsets":[0,3]}})";
    {
        std::ofstream shard(dir / "part.safetensors", std::ios::binary);
        const uint64_t len = header.size();
        shard.write((const char*)&len, sizeof(len));
        shard << header << "abc";
    }
    const auto manifest_file = dir / "tensor_sha256_manifest.json";
    std::ofstream(manifest_file) << R"({"num_tensors":1,"tensors":{"weight":{"sha256":)"
        "\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\"}}}";
    std::ostringstream report;
    xe2::inspect_checkpoint(dir.string(), true, true, report);
    const auto inspected = JsonParser::parse(report.str());
    assert(inspected.at("effective_bpw").num == 8.0);
    assert(inspected.at("verified_tensors").as_int() == 1);
    assert(inspected.at("tensors").at("INT8").at("count").as_int() == 1);
    assert(inspected.at("vram_estimates").arr.size() == 4);
    std::ofstream(manifest_file) << R"({"num_tensors":1,"tensors":{"weight":")" << std::string(64, '0') << "\"}}";
    bool mismatch = false;
    try { xe2::inspect_checkpoint(dir.string(), true, true, report); }
    catch (const std::runtime_error& e) { mismatch = std::string_view(e.what()).find("mismatch") != std::string_view::npos; }
    assert(mismatch);
    // Place raw INT8 and packed weights alongside one another, as in a mixed tier.
    const std::string mixed_header = R"({
        "three.q_pack":{"dtype":"I32","shape":[6],"data_offsets":[0,24]},
        "three.u_pack":{"dtype":"BF16","shape":[1],"data_offsets":[24,26]},
        "three.d_row":{"dtype":"F32","shape":[1],"data_offsets":[26,30]},
        "four.q_pack":{"dtype":"I32","shape":[8],"data_offsets":[30,62]},
        "four.u_pack":{"dtype":"BF16","shape":[1],"data_offsets":[62,64]},
        "four.d_row":{"dtype":"F32","shape":[1],"data_offsets":[64,68]},
        "eight.q_pack":{"dtype":"I32","shape":[16],"data_offsets":[68,132]},
        "eight.u_pack":{"dtype":"BF16","shape":[1],"data_offsets":[132,134]},
        "eight.d_row":{"dtype":"F32","shape":[1],"data_offsets":[134,138]},
        "full.weight":{"dtype":"BF16","shape":[2],"data_offsets":[138,142]}
    })";
    {
        std::ofstream shard(dir / "mixed.safetensors", std::ios::binary);
        const uint64_t len = mixed_header.size();
        shard.write((const char*)&len, sizeof(len));
        shard << mixed_header << std::string(142, '\0');
    }
    std::ostringstream mixed_report;
    xe2::inspect_checkpoint(dir.string(), false, true, mixed_report);
    const auto mixed = JsonParser::parse(mixed_report.str());
    const auto& groups = mixed.at("tensors");
    assert(mixed.at("tensor_count").as_int() == 11);
    assert(groups.at("XeBit3").at("count").as_int() == 1);
    assert(groups.at("XeBit4").at("count").as_int() == 1);
    assert(groups.at("INT8").at("count").as_int() == 2);
    assert(groups.at("BF16").at("count").as_int() == 1);
    assert(std::abs(mixed.at("effective_bpw").num - 145.0 * 8 / 197) < 0.0001);
    fs::remove_all(dir);

    // Native EXL3 checkpoint inspection: 3D .trellis [K/16, N/16, 16*bits] + .suh/.svh/.mul1
    const auto exl3_dir = fs::temp_directory_path() / ("xe-inspect-exl3-" + std::to_string(getpid()));
    fs::create_directory(exl3_dir);
    std::ofstream(exl3_dir / "config.json") << R"({
        "model_type":"qwen4_moe","text_config":{"num_hidden_layers":40,"num_key_value_heads":2,"head_dim":256}
    })";
    std::ofstream(exl3_dir / "quantization_config.json") << R"({
        "quant_method":"exl3","version":"0.0.1","bits":4.17,"head_bits":5,"codebook":"mul1",
        "tensor_storage":{"proj":{"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"proj.mul1":{}}}}
    })";
    // [K/16=2, N/16=2, 64] I16 -> 1024 weights, 512 bytes trellis + 64 bytes suh + 64 bytes svh + 2 bytes mul1 = 642 bytes
    const std::string exl3_hdr = R"({
        "proj.trellis":{"dtype":"I16","shape":[2,2,64],"data_offsets":[0,512]},
        "proj.suh":{"dtype":"F16","shape":[32],"data_offsets":[512,576]},
        "proj.svh":{"dtype":"F16","shape":[32],"data_offsets":[576,640]},
        "proj.mul1":{"dtype":"I16","shape":[1],"data_offsets":[640,642]}
    })";
    {
        std::ofstream shard(exl3_dir / "model.safetensors", std::ios::binary);
        const uint64_t len = exl3_hdr.size();
        shard.write((const char*)&len, sizeof(len));
        shard << exl3_hdr << std::string(642, '\0');
    }
    std::ostringstream exl3_report;
    xe2::inspect_checkpoint(exl3_dir.string(), false, true, exl3_report);
    const auto exl3_insp = JsonParser::parse(exl3_report.str());
    assert(exl3_insp.at("quant_method").str == "exl3");
    assert(exl3_insp.at("tier").str == "EXL3-4.17");
    assert(exl3_insp.at("tensors").at("EXL3").at("count").as_int() == 1);
    assert(std::abs(exl3_insp.at("effective_bpw").num - (642.0 * 8.0 / 1024.0)) < 0.0001);
    bool missing_manifest = false;
    try { xe2::inspect_checkpoint(exl3_dir.string(), true, true, exl3_report); }
    catch (const std::runtime_error& e) {
        missing_manifest = std::string_view(e.what()).find("tensor_sha256_manifest.json") != std::string_view::npos;
    }
    assert(missing_manifest);
    fs::remove_all(exl3_dir);

    std::string sha_block(1000, 'a');
    assert(xe2::sha256_hex(reinterpret_cast<const uint8_t*>(sha_block.data()), sha_block.size()) ==
           "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");

    Tokenizer tok;
    ChatTemplateOptions opt;
    opt.enable_thinking = false;
    opt.tools_json = {R"({"type":"function","function":{"name":"weather","description":"Forecast",)"
                      R"("parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})"};
    const std::vector<ChatMessage> messages{
        {"developer", "Brief answers."},
        {"user", "Weather in Madrid?"},
        {"assistant", "", "Find current weather.", "", {{"call_01", "weather", R"({"city":"Madrid"})"}}},
        {"tool", R"({"temperature":15,"summary":"sunny"})", "", "call_01"}
    };
    const auto prompt = tok.apply_chat_template("gemma4", messages, opt);
    assert(prompt.find("<|turn>system\nBrief answers.") != std::string::npos);
    assert(prompt.find("<|tool>declaration:weather") != std::string::npos);
    assert(prompt.find("type:<|\"|>STRING<|\"|>") != std::string::npos);
    assert(prompt.find("<|tool_call>call:weather{city:<|\"|>Madrid<|\"|>}<tool_call|>") != std::string::npos);
    assert(prompt.ends_with("<|tool_response>response:weather{summary:<|\"|>sunny<|\"|>,temperature:15}<tool_response|>"));

    std::unordered_map<std::string, ToolParamSchema> tools{{"weather", {}}};
    const std::string call = R"(<|tool_call>call:weather{city:<|"|>Madrid, {Spain}<|"|>,options:[true,null,{x:-1.5}]}<tool_call|>)";
    ToolCallStreamParser streaming(tools, ToolFormat::Gemma);
    std::vector<ParsedToolCall> calls;
    for (char c : call) {
        auto parts = streaming.push(std::string(1, c));
        assert(parts.content.empty());
        for (auto& item : parts.calls) calls.push_back(std::move(item));
    }
    assert(streaming.finish().content.empty());
    assert(calls.size() == 1 && calls[0].name == "weather");
    assert(JsonParser::parse(calls[0].arguments_json).at("city").str == "Madrid, {Spain}");
    ToolCallStreamParser whole(tools, ToolFormat::Gemma);
    auto result = whole.push("Before " + call + " after");
    assert(result.calls.size() == 1 && result.calls[0].arguments_json == calls[0].arguments_json);
    assert(result.content == "Before  after");
    ToolCallStreamParser legacy(tools, ToolFormat::GemmaLegacy);
    assert(legacy.push("<|call>call:weather{}<call|>").calls.size() == 1);
    assert(legacy.push("<|call>call:unknown{}<call|>").calls.empty());

    opt.tools_json.clear();
    opt.enable_thinking = true;
    opt.effort = ThinkEffort::Low;
    const auto ink = tok.apply_chat_template("inkling2", {{"developer", "Be brief."}}, opt);
    assert(ink.find("Be brief.") != std::string::npos && ink.find("0.3") != std::string::npos);

    // DeepSeek-V4.1 reasoning efforts: off, low (50), high (75), xhigh/max (100), and numeric 1..100.
    {
        ChatTemplateOptions ds;
        ds.add_generation_prompt = true;
        ds.enable_thinking = true;
        ds.effort = ThinkEffort::Low;
        const auto s50 = tok.apply_chat_template("deepseek_v41", {{"user", "hi"}}, ds);
        assert(s50.find("Reasoning Effort: 50 ") != std::string::npos && s50.find("<think>") != std::string::npos);
        ds.effort = ThinkEffort::High;
        const auto s75 = tok.apply_chat_template("deepseek_v41", {{"user", "hi"}}, ds);
        assert(s75.find("Reasoning Effort: 75 ") != std::string::npos);
        ds.effort = ThinkEffort::XHigh;
        const auto s100 = tok.apply_chat_template("deepseek_v41", {{"user", "hi"}}, ds);
        assert(s100.find("Reasoning Effort: 100 ") != std::string::npos);
        ds.effort_numeric = 25;
        const auto s25 = tok.apply_chat_template("deepseek_v41", {{"user", "hi"}}, ds);
        assert(s25.find("Reasoning Effort: 25 ") != std::string::npos);
        ds.enable_thinking = false;
        ds.effort = ThinkEffort::Off;
        ds.effort_numeric = 0;
        const auto soff = tok.apply_chat_template("deepseek_v41", {{"user", "hi"}}, ds);
        assert(soff.find("Reasoning Effort:") == std::string::npos && soff.find("</think>") != std::string::npos);
    }

    // parse_thinking_options + build_capabilities_json for deepseek_v41: all efforts + numeric 1..100 + fail-closed.
    {
        const auto ddir = fs::temp_directory_path() / ("xe-inspect-dsv41-" + std::to_string(getpid()));
        fs::create_directory(ddir);
        std::ofstream(ddir / "tokenizer.json") << R"({"model":{"type":"BPE","vocab":{"a":0,"h":1,"i":2},"merges":[]},)"
            R"("added_tokens":[{"id":3,"content":"<think>","special":true},{"id":4,"content":"</think>","special":true}]})";
        Tokenizer dtok;
        assert(dtok.load(ddir.string()));
        fs::remove_all(ddir);

        HttpServerConfig dcfg;
        dcfg.model_family = "deepseek_v41";
        dcfg.max_seq = 4096;
        dcfg.default_thinking = true;
        dcfg.default_reasoning_effort = ThinkEffort::High;

        const std::string caps = build_capabilities_json(dcfg, dtok);
        const auto cj = JsonParser::parse(caps);
        const auto& effs = cj.at("reasoning_efforts").arr;
        assert(effs.size() == 4 && effs[0].str == "off" && effs[1].str == "low" &&
               effs[2].str == "high" && effs[3].str == "xhigh");

        auto check_eff = [&](const std::string& json_val, bool want_ok, bool want_think, ThinkEffort want_lvl, int want_num) {
            ChatTemplateOptions co;
            std::string perr;
            const std::string body = R"({"reasoning_effort":)" + json_val + "}";
            const bool ok = parse_thinking_options(JsonParser::parse(body), true, ThinkEffort::High, co, perr);
            assert(ok == want_ok);
            if (want_ok) {
                assert(co.enable_thinking == want_think && co.effort == want_lvl && co.effort_numeric == want_num);
            } else {
                assert(!perr.empty());
            }
        };
        check_eff("\"low\"", true, true, ThinkEffort::Low, 0);
        check_eff("\"high\"", true, true, ThinkEffort::High, 0);
        check_eff("\"xhigh\"", true, true, ThinkEffort::XHigh, 0);
        check_eff("\"max\"", true, true, ThinkEffort::XHigh, 0);
        check_eff("\"off\"", true, false, ThinkEffort::Off, 0);
        check_eff("0", true, false, ThinkEffort::Off, 0);
        check_eff("25", true, true, ThinkEffort::Low, 25);
        check_eff("75", true, true, ThinkEffort::High, 75);
        check_eff("100", true, true, ThinkEffort::XHigh, 100);
        check_eff("\"15\"", true, true, ThinkEffort::Low, 15);
        check_eff("101", false, false, ThinkEffort::Off, 0);
        check_eff("-1", false, false, ThinkEffort::Off, 0);
        check_eff("12.5", false, false, ThinkEffort::Off, 0);
        check_eff("\"999\"", false, false, ThinkEffort::Off, 0);
    }
    const auto body = JsonParser::parse(R"({"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"none"})");
    std::string error;
    assert(!parse_tools_and_choice(body, true, "inkling2", tok, opt, tools, error));
    assert(!error.empty());

    if (argc == 2) {
        std::ostringstream live;
        xe2::inspect_checkpoint(argv[1], false, true, live);
        const auto info = JsonParser::parse(live.str());
        assert(info.at("tensor_count").as_int() > 0);
        assert(info.at("tensors").at("XeBit4").at("count").as_int() > 0);
        assert(info.at("ngram_tables").type == JsonVal::Object);
    }
}
