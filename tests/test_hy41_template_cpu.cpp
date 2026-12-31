// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free Hy4.1-flash chat-template checks: the hy_v4_flash renderer must emit every tool-call
// argument in the client's insertion order with the template's <arg_key>/<arg_value> tags, and
// must fail closed on malformed argument JSON instead of emitting a bare function name.
#include "json_mini.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what, const std::string& detail = "") {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s%s%s\n", what, detail.empty() ? "" : "\n  ", detail.substr(0, 800).c_str());
        ++g_fail;
    }
}

std::string byte_token(int b) {
    int cp = b;
    if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))) {
        int n = 0;
        for (int x = 0; x < b; ++x)
            if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255))) ++n;
        cp = 256 + n;
    }
    std::string out;
    json_append_utf8(out, (uint32_t)cp);
    return out;
}

Tokenizer make_tokenizer() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-hy41-template-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::string vocab;
    for (int b = 0; b < 256; ++b) vocab += (b ? "," : "") + json_escape(byte_token(b)) + ":" + std::to_string(b + 2);
    std::ofstream(dir / "tokenizer.json") << R"({"model":{"type":"BPE","vocab":{)" << vocab << R"(},"merges":[]},
      "added_tokens":[{"id":0,"content":"<bos>","special":true}]})";
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok, "fixture: byte-level tokenizer loads");
    return tok;
}

void test_hy41_tool_arguments_render_in_order(const Tokenizer& tok) {
    check(tok.supports_tool_calling("hy_v4_flash"), "hy_v4_flash supports tool calling");
    ChatTemplateOptions opt;
    opt.enable_thinking = false;
    opt.effort = ThinkEffort::Off;
    opt.tools_json = {R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}})"};

    ChatMessage call{"assistant", ""};
    call.tool_calls = {{"c1", "get_weather",
                        R"({"city":"Madrid","days":3,"units":["c"],"obj":{"z":1,"a":true},"none":null})"}};
    ChatMessage tool{"tool", "Sunny."};
    tool.tool_call_id = "c1";
    const std::string out = tok.apply_chat_template("hy_v4_flash", {{"user", "Weather?"}, call, tool}, opt);

    const std::string want =
        "<tool_call:opensource>get_weather"
        "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Madrid</arg_value:opensource>"
        "<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource>"
        "<arg_key:opensource>units</arg_key:opensource><arg_value:opensource>[\"c\"]</arg_value:opensource>"
        "<arg_key:opensource>obj</arg_key:opensource><arg_value:opensource>{\"z\": 1, \"a\": true}</arg_value:opensource>"
        "<arg_key:opensource>none</arg_key:opensource><arg_value:opensource>null</arg_value:opensource>"
        "</tool_call:opensource>";
    check(out.find(want) != std::string::npos, "all tool-call arguments render with tags in insertion order", out);

    ChatMessage bad{"assistant", ""};
    bad.tool_calls = {{"c2", "get_weather", R"({"city":"Madrid"} trailing)"}};
    const std::string bad_out = tok.apply_chat_template("hy_v4_flash", {{"user", "Weather?"}, bad}, opt);
    check(bad_out.find("<tool_call:opensource>get_weather</tool_call:opensource>") != std::string::npos &&
              bad_out.find("<tool_call:opensource>get_weather<arg_key") == std::string::npos,
          "malformed tool-call arguments fail closed without emitting argument tags", bad_out);
}

bool load_tokenizer_fixture(const std::string& filename, const std::string& body) {
    static int seq = 0;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("xe-tokenizer-bounds-" + std::to_string(getpid()) + "-" + std::to_string(++seq));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / filename) << body;
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    return ok;
}

void test_tokenizer_id_bounds() {
    check(!load_tokenizer_fixture(
              "tokenizer.json",
              R"({"model":{"type":"BPE","vocab":{"a":0},"merges":[]},"added_tokens":[{"id":2147483647,"content":"<huge>","special":true}]})"),
          "tokenizer rejects an added-token id above the allocation bound");
    check(!load_tokenizer_fixture(
              "tokenizer.json",
              R"({"model":{"type":"BPE","vocab":{"a":2147483647},"merges":[]}})"),
          "tokenizer rejects a vocab id above the allocation bound");
    check(!load_tokenizer_fixture(
              "tekken.json",
              R"({"config":{"default_vocab_size":2147483647,"default_num_special_tokens":1},"vocab":[],"special_tokens":[]})"),
          "tekken tokenizer rejects an oversized default_vocab_size");
}

} // namespace

int main() {
    const Tokenizer tok = make_tokenizer();
    test_hy41_tool_arguments_render_in_order(tok);
    test_tokenizer_id_bounds();
    if (g_fail) {
        std::fprintf(stderr, "test_hy41_template_cpu: %d FAILED\n", g_fail);
        return 1;
    }
    std::puts("test_hy41_template_cpu: PASS");
    return 0;
}
