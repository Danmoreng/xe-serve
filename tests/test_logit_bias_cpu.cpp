// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression for Issue #70: OpenAI logit_bias must fail closed instead of being ignored.
//
// Build & run (needs the Level Zero headers, not a GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Isrc tests/test_logit_bias_cpu.cpp
//       src/tokenizer.cpp src/qwen4_vision.cpp src/structured_output.cpp -Wl,--gc-sections -lpthread -o /tmp/test_logit_bias_cpu
//   /tmp/test_logit_bias_cpu
#include "../src/http_server.cpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    ++(ok ? g_pass : g_fail);
}

Tokenizer make_tokenizer() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-logit-bias-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << R"({
      "model":{"type":"BPE","vocab":{"Hello":0,"Ġworld":1},"merges":[]},
      "added_tokens":[
        {"id":248045,"content":"<|im_start|>","special":true},{"id":248046,"content":"<|im_end|>","special":true},
        {"id":248068,"content":"<think>","special":true},{"id":248069,"content":"</think>","special":true}]
    })";
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok, "fixture: tokenizer loads");
    return tok;
}

struct Outcome {
    bool ok = false;
    std::string error;
};

Outcome prepare(const Tokenizer& tok, bool chat, const std::string& logit_bias_json) {
    HttpServerConfig cfg;
    cfg.model_family = "qwen4_moe";
    cfg.max_seq = 4096;
    std::string body;
    if (chat) {
        body = R"({"messages":[{"role":"user","content":"Hello"}])";
    } else {
        body = R"({"prompt":[0])";
    }
    if (!logit_bias_json.empty()) body += std::string(",\"logit_bias\":") + logit_bias_json;
    body += "}";
    PreparedChat p;
    PrepError e;
    Outcome o;
    o.ok = prepare_openai_request(cfg, tok, JsonParser::parse(body), chat, /*count_only=*/false, p, e);
    o.error = e.message;
    return o;
}

void test_endpoint(const Tokenizer& tok, bool chat, const char* name) {
    const Outcome missing = prepare(tok, chat, "");
    check(missing.ok, std::string(name) + ": missing logit_bias is accepted (" + missing.error + ")");
    const Outcome null_bias = prepare(tok, chat, "null");
    check(null_bias.ok, std::string(name) + ": null logit_bias is accepted (" + null_bias.error + ")");
    const Outcome empty = prepare(tok, chat, "{}");
    check(empty.ok, std::string(name) + ": empty logit_bias object is accepted (" + empty.error + ")");
    const Outcome nonempty = prepare(tok, chat, "{\"0\":1.5}");
    check(!nonempty.ok && nonempty.error == "logit_bias is not supported",
          std::string(name) + ": non-empty logit_bias fails closed with the contract error");
    const Outcome wrong_type = prepare(tok, chat, "[]");
    check(!wrong_type.ok && wrong_type.error == "logit_bias is not supported",
          std::string(name) + ": typed logit_bias input cannot silently bypass validation");
}

} // namespace

int main() {
    const Tokenizer tok = make_tokenizer();
    test_endpoint(tok, true, "chat completions");
    test_endpoint(tok, false, "completions");
    if (g_fail == 0) std::printf("%d passed, 0 failed\n", g_pass);
    return g_fail == 0 ? 0 : 1;
}
