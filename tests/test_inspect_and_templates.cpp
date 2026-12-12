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
             "<parameter=count>2</parameter>\n</function>\n" + suffix, R"({"count":2,"text":"001"})");
        for (const std::string literal : {"</function>", "</tool_call>", "</parameter>", "print </parameter> here"}) {
            test("<tool_call>\n<function=write>\n<parameter=text>\n" + literal +
                 "\n</parameter>\n<parameter=count>2</parameter>\n</function>\n" + suffix,
                 "{\"count\":2,\"text\":\"" + literal + "\"}");
        }
        test("<tool_call><function=write><parameter=text>x</parameter>junk</parameter></function>" + suffix, "");
        test("<tool_call><function=write><parameter=text>x</parameter><parameter=text>y</parameter></function>" + suffix, "");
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

int main(int argc, char** argv) {
    test_qwen_tool_calls();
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
    ToolCallStreamParser streaming(tools, true);
    std::vector<ParsedToolCall> calls;
    for (char c : call) {
        auto parts = streaming.push(std::string(1, c));
        assert(parts.content.empty());
        for (auto& item : parts.calls) calls.push_back(std::move(item));
    }
    assert(streaming.finish().content.empty());
    assert(calls.size() == 1 && calls[0].name == "weather");
    assert(JsonParser::parse(calls[0].arguments_json).at("city").str == "Madrid, {Spain}");
    ToolCallStreamParser whole(tools, true);
    auto result = whole.push("Before " + call + " after");
    assert(result.calls.size() == 1 && result.calls[0].arguments_json == calls[0].arguments_json);
    assert(result.content == "Before  after");
    ToolCallStreamParser legacy(tools, true, true);
    assert(legacy.push("<|call>call:weather{}<call|>").calls.size() == 1);
    assert(legacy.push("<|call>call:unknown{}<call|>").calls.empty());

    opt.tools_json.clear();
    opt.enable_thinking = true;
    opt.effort = ThinkEffort::Low;
    const auto ink = tok.apply_chat_template("inkling2", {{"developer", "Be brief."}}, opt);
    assert(ink.find("Be brief.") != std::string::npos && ink.find("0.3") != std::string::npos);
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
