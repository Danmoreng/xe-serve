// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression for the thinking-off reasoning-close veto in constrained decoding.
//
// A qwen4 chat prompt with enable_thinking=false already contains a closed empty <think></think>
// block. The special </think> token is therefore impossible in a well-formed continuation. The
// structured-output path samples on CPU; the request wiring must carry that terminal state into the
// sampler instead of relying only on incidental JSON grammar rejection.
//
// Build & run (needs the Level Zero headers, not a GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Isrc
//       tests/test_thinking_close_mask_cpu.cpp src/tokenizer.cpp src/qwen4_vision.cpp
//       src/structured_output.cpp -Wl,--gc-sections -lpthread -o /tmp/test_thinking_close_mask_cpu
//   /tmp/test_thinking_close_mask_cpu
#include "../src/http_server.cpp"

#include <algorithm>
#include <cmath>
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

struct Fixture {
    Tokenizer tok;
    int open_brace = -1;
    int close_brace = -1;
    int eos = -1;
    int think_open = -1;
    int think_close = -1;

    Fixture() {
        std::vector<std::string> regular;
        for (char c = 0x20; c < 0x7f; ++c) regular.emplace_back(1, c);
        regular.emplace_back("\n");
        open_brace = (int)(std::find(regular.begin(), regular.end(), "{") - regular.begin());
        close_brace = (int)(std::find(regular.begin(), regular.end(), "}") - regular.begin());
        eos = (int)regular.size();
        think_open = eos + 1;
        think_close = eos + 2;
        const int im_start = eos + 3;
        const int im_end = eos + 4;

        std::string json = R"({"model":{"type":"BPE","merges":[],"vocab":{)";
        for (size_t i = 0; i < regular.size(); ++i)
            json += (i ? "," : "") + json_escape(regular[i]) + ":" + std::to_string(i);
        json += R"(}},"added_tokens":[)";
        const std::vector<std::pair<int, std::string>> special = {
            {eos, "<eos>"}, {think_open, "<think>"}, {think_close, "</think>"},
            {im_start, "<|im_start|>"}, {im_end, "<|im_end|>"},
        };
        for (size_t i = 0; i < special.size(); ++i)
            json += std::string(i ? "," : "") + "{\"id\":" + std::to_string(special[i].first) +
                    ",\"content\":" + json_escape(special[i].second) + ",\"special\":true}";
        json += "]}";

        const auto dir = std::filesystem::temp_directory_path() / ("xe-think-close-" + std::to_string(getpid()));
        std::filesystem::create_directory(dir);
        std::ofstream(dir / "tokenizer.json") << json;
        const bool loaded = tok.load(dir.string());
        std::filesystem::remove_all(dir);
        check(loaded && tok.token_to_id("</think>") == think_close, "fixture tokenizer loads Qwen reasoning tokens");
    }
};

constexpr const char* kSchema = R"({"type":"object","properties":{},"additionalProperties":false})";

PreparedChat prepare(const Fixture& f, bool thinking) {
    HttpServerConfig cfg;
    cfg.model_family = "qwen4_moe";
    cfg.max_seq = 4096;
    cfg.default_thinking = true;
    const std::string body = std::string(R"({"messages":[{"role":"user","content":"hi"}],)" ) +
        "\"enable_thinking\":" + (thinking ? "true" : "false") +
        R"(,"response_format":{"type":"json_schema","json_schema":{"name":"empty","strict":true,"schema":)" + kSchema + "}}}";
    PreparedChat p;
    PrepError err;
    StructuredVocabCache cache;
    check(prepare_openai_request(cfg, f.tok, JsonParser::parse(body), true, false, p, err, &cache),
          "structured chat request prepares: " + err.message);
    return p;
}

std::vector<float> row_with_close_first(const Fixture& f) {
    std::vector<float> row(f.tok.vocab_size(), 0.0f);
    row[(size_t)f.think_close] = 100.0f;
    row[(size_t)f.open_brace] = 50.0f;
    row[(size_t)f.close_brace] = 40.0f;
    return row;
}

void test_thinking_off() {
    const Fixture f;
    PreparedChat p = prepare(f, false);
    check(p.chat_opt.enable_thinking == false && p.chat_opt.effort == ThinkEffort::Off,
          "enable_thinking=false resolves to effort off");
    check(f.tok.chat_prompt_reasoning("qwen4_moe", p.chat_opt) == PromptReasoning::Closed,
          "qwen4 thinking-off prompt is already closed");
    check(p.greq.structured != nullptr, "response_format creates the grammar constraint");
    check(p.greq.sampling.suppressed_token_id == f.think_close,
          "closed prompt carries the </think> veto into request sampling");

    // Observable sampler behavior: the close control token has the largest raw logit but cannot be emitted.
    xe2::Sampler sampler;
    auto row = row_with_close_first(f);
    const int first = sampler.sample_one(row.data(), (int)row.size(), p.greq.sampling);
    check(first == f.open_brace, "thinking off: CPU sampling rejects the highest-logit </think>");

    // The same invariant holds through the real structured target-selection entry point.
    PreparedChat constrained = prepare(f, false);
    xe2::Sampler structured_sampler;
    row = row_with_close_first(f);
    const int a = sample_structured_target(structured_sampler, row.data(), (int)row.size(),
                                           constrained.greq.sampling, constrained.greq.structured.get(), {f.eos});
    row = row_with_close_first(f);
    row[(size_t)f.close_brace] = 60.0f;
    const int b = sample_structured_target(structured_sampler, row.data(), (int)row.size(),
                                           constrained.greq.sampling, constrained.greq.structured.get(), {f.eos});
    std::string visible;
    for (int token : {a, b}) visible += f.tok.decode_token_raw(token, false);
    check(a == f.open_brace && b == f.close_brace && visible == "{}" && visible.find("</think>") == std::string::npos,
          "thinking off: constrained output is {} with no </think> leak");
    check(constrained.greq.structured->complete(), "thinking off: grammar reaches a complete empty object");
}

void test_thinking_on_unchanged() {
    const Fixture f;
    PreparedChat p = prepare(f, true);
    check(f.tok.chat_prompt_reasoning("qwen4_moe", p.chat_opt) == PromptReasoning::Open,
          "qwen4 thinking-on prompt is open");
    check(p.greq.sampling.suppressed_token_id == -1,
          "thinking on: no close-token veto is installed");

    // In an open reasoning block the close token remains legal and starts the JSON phase. Raw row one
    // prefers it; row two starts the object. This is the pre-existing handoff and must not change.
    xe2::Sampler sampler;
    auto row = row_with_close_first(f);
    const int close = sample_structured_target(sampler, row.data(), (int)row.size(),
                                               p.greq.sampling, p.greq.structured.get(), {f.eos});
    std::vector<float> open_row(f.tok.vocab_size(), 0.0f);
    open_row[(size_t)f.open_brace] = 50.0f;
    const int open = sample_structured_target(sampler, open_row.data(), (int)open_row.size(),
                                              p.greq.sampling, p.greq.structured.get(), {f.eos});
    std::vector<float> close_row(f.tok.vocab_size(), 0.0f);
    close_row[(size_t)f.close_brace] = 50.0f;
    const int end = sample_structured_target(sampler, close_row.data(), (int)close_row.size(),
                                             p.greq.sampling, p.greq.structured.get(), {f.eos});
    check(close == f.think_close && open == f.open_brace && end == f.close_brace,
          "thinking on: </think> remains the reasoning-to-JSON handoff");
    check(p.greq.structured->complete(), "thinking on: grammar still completes after the handoff");
}

} // namespace

int main() {
    test_thinking_off();
    test_thinking_on_unchanged();
    std::printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "ALL PASSED", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
