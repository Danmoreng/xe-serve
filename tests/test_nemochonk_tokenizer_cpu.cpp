// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "eos_ids.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::string b64_encode(const std::string& raw) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((raw.size() + 2) / 3) * 4);
    for (size_t i = 0; i < raw.size(); i += 3) {
        uint32_t v = ((uint32_t)(unsigned char)raw[i]) << 16;
        if (i + 1 < raw.size()) v |= ((uint32_t)(unsigned char)raw[i + 1]) << 8;
        if (i + 2 < raw.size()) v |= (uint32_t)(unsigned char)raw[i + 2];
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(i + 1 < raw.size() ? kTab[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < raw.size() ? kTab[v & 63] : '=');
    }
    return out;
}

std::filesystem::path write_fixture() {
    auto dir = std::filesystem::temp_directory_path() / "xe_nemochonk_tok_test";
    std::filesystem::create_directories(dir);
    std::ofstream ofs(dir / "tekken.json", std::ios::binary);
    ofs << R"({
  "config": {
    "pattern": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "num_vocab_tokens": 1300,
    "default_vocab_size": 1300,
    "default_num_special_tokens": 1000,
    "version": "v15"
  },
  "model_settings_builder": {
    "reasoning_effort": {
      "type": "enum",
      "accepts_none": true,
      "default": "high",
      "values": ["low", "high", "max"]
    }
  },
  "special_tokens": [
    {"rank": 0, "token_str": "<unk>", "is_control": true},
    {"rank": 1, "token_str": "<s>", "is_control": true},
    {"rank": 2, "token_str": "</s>", "is_control": true},
    {"rank": 3, "token_str": "[INST]", "is_control": true},
    {"rank": 4, "token_str": "[/INST]", "is_control": true},
    {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
    {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
    {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
    {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
    {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
    {"rank": 10, "token_str": "[IMG]", "is_control": true},
    {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true},
    {"rank": 13, "token_str": "[IMG_END]", "is_control": true},
    {"rank": 32, "token_str": "[ARGS]", "is_control": true},
    {"rank": 33, "token_str": "[CALL_ID]", "is_control": true},
    {"rank": 34, "token_str": "[THINK]", "is_control": false},
    {"rank": 35, "token_str": "[/THINK]", "is_control": false},
    {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
    {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true},
    {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
    {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true}
  ],
  "vocab": [
)";
    // Ranks 0..255: single bytes
    for (int b = 0; b < 256; ++b) {
        std::string s(1, (char)b);
        ofs << "    {\"rank\": " << b << ", \"token_bytes\": \"" << b64_encode(s) << "\", \"token_str\": null},\n";
    }
    // Ranks 256..263: merged tokens to verify tiktoken lowest-rank merge + RTL 3-digit split
    const std::vector<std::string> extra = {
        "he", "ll", "lo", "hello", "12", "234", "345", " world"
    };
    for (size_t i = 0; i < extra.size(); ++i) {
        ofs << "    {\"rank\": " << (256 + (int)i) << ", \"token_bytes\": \"" << b64_encode(extra[i])
            << "\", \"token_str\": null}" << (i + 1 < extra.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return dir;
}

} // namespace

int main(int argc, char** argv) {
    // Optional dump mode for test_nemochonk_tokenizer.py: <binary> --dump <tekken_dir> <records_file>
    if (argc == 4 && std::string(argv[1]) == "--dump") {
        Tokenizer tok;
        if (!tok.load(argv[2])) {
            std::fprintf(stderr, "Failed to load Tekken tokenizer from %s\n", argv[2]);
            return 2;
        }
        std::ifstream ifs(argv[3], std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        size_t start = 0;
        while (start <= all.size()) {
            size_t sep = all.find('\x1e', start);
            std::string rec = (sep == std::string::npos) ? all.substr(start) : all.substr(start, sep - start);
            std::vector<int32_t> ids;
            if (!rec.empty() && rec[0] == '\x1d') {
                // Chat record: \x1d<effort_char><role>=<content>\x1f...
                char ec = rec[1];
                ChatTemplateOptions opt;
                opt.add_generation_prompt = true;
                opt.enable_thinking = (ec != 'O');
                opt.effort = (ec == 'L') ? ThinkEffort::Low
                           : (ec == 'X') ? ThinkEffort::XHigh
                           : (ec == 'O') ? ThinkEffort::Off : ThinkEffort::High;
                std::vector<ChatMessage> msgs;
                size_t p = 2;
                while (p < rec.size()) {
                    size_t f = rec.find('\x1f', p);
                    std::string part = (f == std::string::npos) ? rec.substr(p) : rec.substr(p, f - p);
                    size_t eq = part.find('=');
                    if (eq != std::string::npos) {
                        ChatMessage m;
                        m.role = part.substr(0, eq);
                        m.content = part.substr(eq + 1);
                        msgs.push_back(std::move(m));
                    }
                    if (f == std::string::npos) break;
                    p = f + 1;
                }
                ids = tok.encode_chat("nemochonk", msgs, opt);
            } else {
                ids = tok.encode(rec, /*add_bos=*/false, /*allow_special=*/false);
            }
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) std::putchar(',');
                std::printf("%d", ids[i]);
            }
            std::putchar('\n');
            if (sep == std::string::npos) break;
            start = sep + 1;
        }
        return 0;
    }

    auto dir = write_fixture();
    Tokenizer tok;
    assert(tok.load(dir.string()));
    assert(tok.mode() == Tokenizer::Mode::TekkenV15);
    assert(tok.vocab_size() == 1300);
    assert(tok.token_to_id("<s>") == 1);
    assert(tok.token_to_id("</s>") == 2);
    assert(tok.token_to_id("[INST]") == 3);
    assert(tok.token_to_id("[/INST]") == 4);
    assert(tok.token_to_id("[TOOL_CALLS]") == 9);
    assert(tok.token_to_id("[ARGS]") == 32);
    assert(tok.token_to_id("[THINK]") == 34);
    assert(tok.token_to_id("[/THINK]") == 35);
    assert(tok.token_to_id("[MODEL_SETTINGS]") == 36);
    assert(tok.token_to_id("[/MODEL_SETTINGS]") == 37);
    assert(tok.supports_tool_calling("nemochonk"));

    // 1. Direct token hit + multi-piece BPE + roundtrip decode
    auto ids = tok.encode("hello world", false, false);
    assert(ids.size() == 2);
    assert(ids[0] == 1000 + 259); // "hello"
    assert(ids[1] == 1000 + 263); // " world"
    assert(tok.decode(ids, true) == "hello world");

    // 2. Right-to-left 3-digit grouping: "1234" -> "1" + "234", "12345" -> "12" + "345"
    auto n4 = tok.encode("1234", false, false);
    assert(n4.size() == 2);
    assert(n4[0] == 1000 + (int)'1');
    assert(n4[1] == 1000 + 261); // "234"
    auto n5 = tok.encode("12345", false, false);
    assert(n5.size() == 2);
    assert(n5[0] == 1000 + 260); // "12"
    assert(n5[1] == 1000 + 262); // "345"

    // 3. Chat template v15: system + tools + model_settings + user + assistant tool call + tool result + user
    ChatTemplateOptions opt;
    opt.add_generation_prompt = true;
    opt.enable_thinking = true;
    opt.effort = ThinkEffort::High;
    opt.tools_json = {R"({"type": "function", "function": {"name": "get_weather", "parameters": {}}})"};
    std::vector<ChatMessage> msgs;
    msgs.push_back({"system", "Be terse."});
    msgs.push_back({"user", "Weather?"});
    ChatMessage am;
    am.role = "assistant";
    am.reasoning = "Check weather.";
    am.tool_calls.push_back({"call_1", "get_weather", R"({"city":"Paris"})"});
    msgs.push_back(am);
    msgs.push_back({"tool", "Sunny 20C", "", "call_1"});
    msgs.push_back({"user", "Thanks"});

    std::string rendered = tok.apply_chat_template("nemochonk", msgs, opt);
    const std::string expected =
        "<s>[SYSTEM_PROMPT]Be terse.[/SYSTEM_PROMPT]"
        R"([AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "parameters": {}}}][/AVAILABLE_TOOLS])"
        R"([MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS])"
        "[INST]Weather?[/INST]"
        "[THINK]Check weather.[/THINK]"
        R"([TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>)"
        "[TOOL_RESULTS]Sunny 20C[/TOOL_RESULTS]"
        "[INST]Thanks[/INST]";
    assert(rendered == expected);

    // The shareable prefix covers the system prompt and the tools and settings behind it, up to the first [INST].
    {
        auto other = msgs;
        other[1].content = "Something else";
        int len = 0, len_other = 0;
        const auto ids = tok.encode_chat_with_prefix("nemochonk", msgs, opt, 1, &len);
        const auto ids_other = tok.encode_chat_with_prefix("nemochonk", other, opt, 1, &len_other);
        const int inst = tok.token_to_id("[INST]");
        assert(ids == tok.encode_chat("nemochonk", msgs, opt));
        assert(len > 0 && len == len_other && ids[(size_t)len] == inst);
        assert(std::find(ids.begin(), ids.begin() + len, inst) == ids.begin() + len);
        assert(std::equal(ids.begin(), ids.begin() + len, ids_other.begin()));
        // A later breakpoint keeps its own boundary.
        int later = 0;
        (void)tok.encode_chat_with_prefix("nemochonk", msgs, opt, 4, &later);
        assert(later > len && ids[(size_t)later] == inst);
    }

    {
        auto pictured = msgs;
        using Kind = ChatContentPart::Kind;
        auto& tool = pictured.at(3);
        tool.parts = {{Kind::Text, "x"}, {Kind::Image, "", 4, 2}};
        auto check_parts = [&](std::vector<int> want) {
            const auto got = tok.encode_chat("nemochonk", pictured, opt);
            const auto start = std::find(got.begin(), got.end(), 7);
            assert(start != got.end() && std::vector<int>(start, std::find(start, got.end(), 8)) == want);
        };
        check_parts({7, 10, 10, 12, 10, 10, 13, 1000 + 'x'});
        tool.parts.push_back({Kind::Image, "", 1, 1});
        check_parts({7, 1000 + 'x', 10, 10, 12, 10, 10, 13, 10, 13});
        tool.parts = {{Kind::Image, "", 1, 1}};
        check_parts({7, 10, 13});
        tool.parts[0].image_cols = 2;
        bool rejected = false;
        try { (void)tok.encode_chat("nemochonk", pictured, opt); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }

    // 3b. Thinking OFF appends closed [THINK][/THINK] generation prompt
    ChatTemplateOptions off_opt;
    off_opt.add_generation_prompt = true;
    off_opt.enable_thinking = false;
    off_opt.effort = ThinkEffort::Off;
    std::string rendered_off = tok.apply_chat_template("nemochonk", {{"user", "Hi"}}, off_opt);
    assert(rendered_off.ends_with("[INST]Hi[/INST][THINK][/THINK]"));

    // 3c. tool_choice=required: final user turn carries the forced-call note, prompt opens [TOOL_CALLS].
    ChatTemplateOptions req_opt;
    req_opt.add_generation_prompt = true;
    req_opt.enable_thinking = false;
    req_opt.effort = ThinkEffort::Off;
    req_opt.tools_json = {R"({"type": "function", "function": {"name": "get_weather", "parameters": {}}})"};
    req_opt.tool_choice_mode = "required";
    const std::string rendered_req =
        tok.apply_chat_template("nemochonk", {{"user", "Tell me about Madrid."}}, req_opt);
    const std::string expected_req =
        "<s>"
        R"([AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "parameters": {}}}][/AVAILABLE_TOOLS])"
        R"([MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS])"
        "[INST]Tell me about Madrid.\n\nYou MUST call at least one of the provided functions in your response.[/INST]"
        "[TOOL_CALLS]";
    assert(rendered_req == expected_req);

    // 4. ReasoningSplitter with [THINK] / [/THINK] (and verify special-token decode preserves tags for HTTP splitter)
    assert(tok.is_special_token(34) && tok.decode_token_raw(34) == "[THINK]");
    assert(tok.is_special_token(35) && tok.decode_token_raw(35) == "[/THINK]");
    Tokenizer::ReasoningSplitter rs("nemochonk", PromptReasoning::None);
    assert(rs.start_tag() == "[THINK]" && rs.end_tag() == "[/THINK]");
    auto d1 = rs.push(34, tok.decode_token_raw(34));
    assert(d1.reasoning.empty() && d1.content.empty());
    auto d2 = rs.push(1259, "hello");
    auto d3 = rs.push(35, tok.decode_token_raw(35));
    auto d4 = rs.push(1263, " world");
    auto d5 = rs.finish();
    assert(d2.reasoning + d3.reasoning == "hello");
    assert(d3.content + d4.content + d5.content == " world");

    // 5. EOS resolution for nemochonk
    auto eos = xe2::load_eos_ids(dir.string(), "nemochonk", [&](const std::string& s) { return tok.token_to_id(s); });
    assert(eos.ids.size() == 1 && eos.ids.count(2) == 1);

    std::filesystem::remove_all(dir);
    std::puts("test_nemochonk_tokenizer_cpu: ALL PASSED");
    return 0;
}
