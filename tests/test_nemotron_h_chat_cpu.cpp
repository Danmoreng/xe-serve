// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU test: the C++ "nemotron_h" chat template (src/tokenizer.cpp) against the checkpoint's own template.
// Oracle: tests/fixtures/nemotron_h_chat/oracle.json, written by tests/nemotron_h_chat_oracle.py with transformers
// apply_chat_template on the same checkpoint. Every case must give the same token ids. Also checks the fail-closed
// template gate (src/nemotron_h_config.hpp: missing or different template refused) and that tools are refused.
//
//   g++ -std=c++20 -O2 -Isrc tests/test_nemotron_h_chat_cpu.cpp src/tokenizer.cpp -o test_nemotron_h_chat_cpu
//   ./test_nemotron_h_chat_cpu <nemotron_h_model_dir> tests/fixtures/nemotron_h_chat/oracle.json
#include "../src/json_mini.hpp"
#include "../src/nemotron_h_config.hpp"
#include "../src/tokenizer.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <unistd.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (cond) { ++g_pass; }                                                                              \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

static bool throws(const std::string& dir) {
    try {
        nemotron_h_check_chat_template(dir);
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <nemotron_h_model_dir> <oracle.json>\n", argv[0]); return 2; }
    const std::string model_dir = argv[1];
    Tokenizer tok;
    if (!tok.load(model_dir)) { std::fprintf(stderr, "cannot load the tokenizer of %s\n", model_dir.c_str()); return 2; }

    const JsonVal cases = JsonParser::parse(slurp(argv[2]));
    for (const auto& c : cases.arr) {
        std::vector<ChatMessage> msgs;
        for (const auto& m : c.at("messages").arr) {
            ChatMessage cm{m.at("role").str, m.at("content").str};
            if (m.has("reasoning_content")) cm.reasoning = m.at("reasoning_content").str;
            msgs.push_back(cm);
        }
        ChatTemplateOptions opt;
        opt.add_generation_prompt = true;
        opt.enable_thinking = c.at("enable_thinking").b;
        opt.effort = opt.enable_thinking ? ThinkEffort::High : ThinkEffort::Off;
        const std::vector<int32_t> got = tok.encode_chat("nemotron_h", msgs, opt);
        std::vector<int32_t> want;
        for (const auto& v : c.at("ids").arr) want.push_back((int32_t)v.as_int());
        size_t first = 0;
        while (first < got.size() && first < want.size() && got[first] == want[first]) ++first;
        std::printf("  %-24s %zu ids, %s\n", c.at("name").str.c_str(), want.size(),
                    got == want ? "identical to the checkpoint template" : "DIFFERENT");
        CHECK(got == want, "%s: first difference at id %zu (got %zu ids, oracle %zu)", c.at("name").str.c_str(), first,
              got.size(), want.size());
        const PromptReasoning pr = tok.chat_prompt_reasoning("nemotron_h", opt);
        CHECK(pr == (opt.enable_thinking ? PromptReasoning::Open : PromptReasoning::Closed), "%s: prompt reasoning state",
              c.at("name").str.c_str());
    }

    // Tools: the template's tool format is not rendered, so a request with tools must be refused.
    {
        ChatTemplateOptions opt;
        opt.tools_json = {R"({"type":"function","function":{"name":"f","parameters":{"type":"object"}}})"};
        bool refused = false;
        try {
            (void)tok.encode_chat("nemotron_h", {{"user", "hi"}}, opt);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        CHECK(refused, "tools must be refused for nemotron_h");
    }

    // Template gate: the real directory passes; a missing, edited, or tokenizer_config-only template behaves as declared.
    CHECK(!throws(model_dir), "the checkpoint template must be accepted");
    const fs::path tmp = fs::temp_directory_path() / ("nh_chat_gate_" + std::to_string(::getpid()));
    fs::create_directories(tmp);
    CHECK(throws(tmp.string()), "a directory without a template must be refused");
    const std::string tmpl = slurp(fs::path(model_dir) / "chat_template.jinja");
    {
        std::ofstream(tmp / "chat_template.jinja", std::ios::binary) << tmpl << " ";
    }
    CHECK(throws(tmp.string()), "an edited template must be refused");
    fs::remove(tmp / "chat_template.jinja");
    {
        std::string esc;
        for (char ch : tmpl) {
            if (ch == '"' || ch == '\\') { esc += '\\'; esc += ch; }
            else if (ch == '\n') esc += "\\n";
            else if (ch == '\t') esc += "\\t";
            else esc += ch;
        }
        std::ofstream(tmp / "tokenizer_config.json", std::ios::binary) << "{\"chat_template\": \"" << esc << "\"}";
    }
    CHECK(!throws(tmp.string()), "the same template in tokenizer_config.json must be accepted");
    fs::remove_all(tmp);

    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass + g_fail, g_fail);
    return g_fail ? 1 : 0;
}
