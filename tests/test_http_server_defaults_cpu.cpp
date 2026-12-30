// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression for issue #547 (Phase 1): every engine serve branch shares one
// build_http_server_config() default builder so CLI defaults (--max-body-mb, --reasoning-effort,
// --thinking-token-budget, --thinking-budget-message, --no-think, timeouts) behave identically
// across Qwen4, MiniCPM-o 5.5, DeepSeek, NemoChonk, Muse, GLM-5, Gemma-4, and Llama/generic paths.
#include "../src/http_server.cpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) ++g_pass;
    else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

Tokenizer make_fixture_tokenizer() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("xe-http-defaults-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    std::string json = R"({"model":{"type":"BPE","vocab":{
        "a":0,"b":1,"Hi":2,"Reasoning":3,"Effort":4,":":5,"Ġ":6,"Low":7,"High":8,"Max":9,
        "CLI":10,"_TEST":11,"REQ":12,"R":13,"e":14,"s":15,"o":16,"n":17,"i":18,"g":19,
        "E":20,"f":21,"r":22,"t":23,"L":24,"w":25,"H":26,"M":27,"x":28,"C":29,"I":30,
        "_":31,"T":32,"S":33,"Q":34,"Ċ":35,"h":36,"m":37,"d":38,"u":39},
        "merges":[]},
      "added_tokens":[
        {"id":40,"content":"<|im_start|>","special":true},
        {"id":41,"content":"<|im_end|>","special":true},
        {"id":42,"content":"<think>","special":true},
        {"id":43,"content":"</think>","special":true},
        {"id":44,"content":"[THINK]","special":true},
        {"id":45,"content":"[/THINK]","special":true},
        {"id":46,"content":"[gMASK]","special":true},
        {"id":47,"content":"<sop>","special":true},
        {"id":48,"content":"<|system|>","special":true},
        {"id":49,"content":"<|user|>","special":true},
        {"id":50,"content":"<|assistant|>","special":true},
        {"id":51,"content":"<|channel>","special":true},
        {"id":52,"content":"<channel|>","special":true}]})";
    std::ofstream(dir / "tokenizer.json") << json;
    Tokenizer tok;
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok, "fixture tokenizer loads");
    return tok;
}

HttpServerCliDefaults make_nondefault_cli(const std::string& family) {
    HttpServerCliDefaults d;
    d.host = "0.0.0.0";
    d.port = 9123;
    d.cors_origin = "https://example.test";
    d.model_id = "test-model";
    d.model_family = family;
    d.repo_grounding_root = "/tmp/ground";
    d.default_max_tokens = 256;
    d.compact_threshold = 0.72;
    d.max_body_mb = 7;
    d.sse_keep_alive_interval = std::chrono::milliseconds(9000);
    d.header_timeout_seconds = 11.0;
    d.keep_alive_idle_seconds = 22.0;
    d.request_timeout_seconds = 33.0;
    d.default_sampling.temperature = 0.6f;
    d.model_card_top_k = 32;
    d.enable_thinking = true;
    d.default_reasoning_effort = ThinkEffort::Low;
    d.cli_effort_explicit = true;
    d.cli_effort_medium = false;
    d.thinking_token_budget = 27;
    d.thinking_budget_message = "CLI_TEST";
    d.api_key = "secret-key";
    d.idle_exit_seconds = 45.0;
    return d;
}

int send_and_read_body(size_t body_len, size_t max_body_bytes) {
    int fds[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return -1;
    std::string req_hdr = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                          std::to_string(body_len) + "\r\n\r\n";
    // Send headers only if exceeding max_body_bytes (read_http_request rejects on Content-Length immediately),
    // otherwise send headers + tiny payload.
    std::string wire = req_hdr;
    if (body_len <= max_body_bytes) wire.append(body_len, 'a');
    size_t off = 0;
    while (off < wire.size()) {
        ssize_t n = ::send(fds[1], wire.data() + off, wire.size() - off, MSG_NOSIGNAL);
        if (n <= 0) break;
        off += (size_t)n;
    }
    ::shutdown(fds[1], SHUT_WR);
    HttpRequest req;
    std::string ra;
    const int rc = read_http_request(fds[0], req, ra, max_body_bytes);
    ::close(fds[0]);
    ::close(fds[1]);
    return rc;
}

} // namespace

int main() {
    const Tokenizer tok = make_fixture_tokenizer();

    // 1. Every engine family inherits shared defaults from build_http_server_config()
    //    (with Gemma-4 keeping its intentional default_thinking=false exception).
    const char* kFamilies[] = {
        "qwen4_moe", "minicpmo", "deepseek_v41", "nemochonk", "muse_glimmer", "glm5_next", "llama", "gemma4"
    };
    for (const char* fam : kFamilies) {
        const std::string f(fam);
        const bool is_gemma = (f == "gemma4");
        const auto d = make_nondefault_cli(f);
        const HttpServerConfig hc = build_http_server_config(d, "dev0", 8ULL << 30, 32768);
        check(hc.host == "0.0.0.0" && hc.port == 9123, f + ": host/port");
        check(hc.cors_origin == "https://example.test", f + ": cors_origin");
        check(hc.model_id == "test-model" && hc.model_family == f, f + ": model_id/family");
        check(hc.repo_grounding_root == "/tmp/ground", f + ": repo_grounding_root");
        check(hc.device_name == "dev0" && hc.max_seq == 32768, f + ": device/max_seq");
        check(hc.vram_gib > 7.99 && hc.vram_gib < 8.01, f + ": vram_gib");
        check(hc.default_max_tokens == 256 && hc.compact_threshold == 0.72, f + ": max_tokens/compact");
        check(hc.max_body_bytes == 7ULL * 1024ULL * 1024ULL, f + ": max_body_bytes honors --max-body-mb 7");
        check(hc.header_timeout_seconds == 11.0 && hc.keep_alive_idle_seconds == 22.0 &&
                  hc.request_timeout_seconds == 33.0, f + ": timeouts");
        check(hc.model_card_top_k == 32 && hc.default_sampling.temperature == 0.6f, f + ": sampling");
        check(hc.default_thinking == !is_gemma, f + ": default_thinking");
        check(hc.default_reasoning_effort == (is_gemma ? ThinkEffort::Off : ThinkEffort::Low),
              f + ": default_reasoning_effort");
        check(hc.default_effort_explicit == !is_gemma, f + ": default_effort_explicit");
        check(!hc.default_effort_medium, f + ": default_effort_medium");
        check(hc.default_thinking_token_budget == 27, f + ": default_thinking_token_budget");
        check(hc.default_thinking_budget_message == "CLI_TEST", f + ": default_thinking_budget_message");
        check(hc.api_key == "secret-key" && hc.idle_exit_seconds == 45.0, f + ": api_key/idle_exit");
    }

    // 2. Regression #547-1: NemoChonk with --thinking-token-budget 27 --thinking-budget-message CLI_TEST.
    {
        auto drain_forced_text = [&](xe2::ThinkingBudget tb) {
            std::vector<int32_t> forced_toks;
            for (int step = 0; step < 64 && tb.enabled() && !tb.settled(); ++step) {
                bool forced = false;
                const int32_t wish = (tb.phase() == xe2::ThinkingBudget::Phase::BeforeThink) ? 44 : 0;
                const int32_t tid = tb.step([&] { return wish; }, forced);
                if (forced) forced_toks.push_back(tid);
            }
            return tok.decode(forced_toks);
        };

        HttpServerConfig nc = build_http_server_config(make_nondefault_cli("nemochonk"), "tp2 x2", 0, 65536);
        nc.thinking_budget_enforced = true;
        PreparedChat p;
        PrepError e;
        // Omitted in request -> inherits CLI budget and CLI_TEST message.
        const bool ok_def = prepare_openai_request(
            nc, tok, JsonParser::parse(R"({"messages":[{"role":"user","content":"Hi"}]})"),
            /*is_chat=*/true, /*count_only=*/false, p, e);
        check(ok_def && p.greq.thinking_budget.enabled(), "nemochonk: CLI budget active when omitted");
        check(p.greq.thinking_budget.budget() == 27, "nemochonk: CLI budget == 27");
        check(p.greq.thinking_budget.has_close_prefix(), "nemochonk: CLI_TEST message encoded into close prefix");
        const std::string def_forced = drain_forced_text(p.greq.thinking_budget);
        check(def_forced.find("CLI_TEST") != std::string::npos,
              "nemochonk: omitted request emits CLI_TEST wrap-up (" + def_forced + ")");

        // Explicit request override replaces CLI_TEST.
        PreparedChat p_ov;
        const bool ok_ov = prepare_openai_request(
            nc, tok,
            JsonParser::parse(R"({"messages":[{"role":"user","content":"Hi"}],"thinking_budget_message":"REQ_TEST"})"),
            true, false, p_ov, e);
        const std::string ov_forced = ok_ov ? drain_forced_text(p_ov.greq.thinking_budget) : std::string();
        check(ok_ov && ov_forced.find("REQ_TEST") != std::string::npos &&
                  ov_forced.find("CLI_TEST") == std::string::npos,
              "nemochonk: explicit REQ_TEST overrides CLI_TEST (" + ov_forced + ")");

        // Explicit empty string must NOT fall back to CLI_TEST.
        PreparedChat p_empty;
        const bool ok_empty = prepare_openai_request(
            nc, tok,
            JsonParser::parse(R"({"messages":[{"role":"user","content":"Hi"}],"thinking_budget_message":""})"),
            true, false, p_empty, e);
        check(ok_empty && !p_empty.greq.thinking_budget.has_close_prefix() &&
                  p_empty.greq.thinking_budget.force_seq_len() == 1,
              "nemochonk: explicit empty thinking_budget_message preserved");

        // Disabled budget (-1) stays off.
        auto d_off = make_nondefault_cli("nemochonk");
        d_off.thinking_token_budget = -1;
        HttpServerConfig nc_off = build_http_server_config(d_off, "tp2 x2", 0, 65536);
        nc_off.thinking_budget_enforced = true;
        PreparedChat p_off;
        check(prepare_openai_request(nc_off, tok, JsonParser::parse(R"({"messages":[{"role":"user","content":"Hi"}]})"),
                                     true, false, p_off, e) && !p_off.greq.thinking_budget.enabled(),
              "nemochonk: disabled budget stays off");
    }

    // 3. Regression #547-2: GLM-5 with --reasoning-effort low / unspecified / medium / --no-think.
    {
        auto render_glm5 = [&](const HttpServerConfig& cfg, const std::string& body) {
            PreparedChat p;
            PrepError e;
            const bool ok = prepare_openai_request(cfg, tok, JsonParser::parse(body), true, false, p, e);
            check(ok, "glm5: prepare_openai_request ok (" + e.message + ")");
            return std::pair{p.chat_opt, tok.decode(p.greq.prompt_ids)};
        };

        // Explicit CLI --reasoning-effort low -> template renders "Reasoning Effort: Low" (not Max).
        HttpServerConfig glm_low = build_http_server_config(make_nondefault_cli("glm5_next"), "pipeline x1", 0, 65536);
        glm_low.thinking_budget_enforced = true;
        auto [opt_low, text_low] = render_glm5(glm_low, R"({"messages":[{"role":"user","content":"Hi"}]})");
        check(opt_low.effort == ThinkEffort::Low && opt_low.effort_explicit, "glm5: CLI low propagates effort_explicit");
        check(text_low.find("Reasoning Effort: Low") != std::string::npos,
              "glm5: CLI --reasoning-effort low renders Low (" + text_low + ")");

        // Request override "reasoning_effort":"high" overrides CLI low.
        auto [opt_hi, text_hi] = render_glm5(
            glm_low, R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high"})");
        check(opt_hi.effort == ThinkEffort::High && opt_hi.effort_explicit && !opt_hi.is_medium_effort,
              "glm5: request high overrides CLI low");
        check(text_hi.find("Reasoning Effort: High") != std::string::npos,
              "glm5: request high renders High (" + text_hi + ")");

        // Unspecified CLI tier preserves GLM-5's implicit Max default.
        auto d_unspec = make_nondefault_cli("glm5_next");
        d_unspec.default_reasoning_effort = ThinkEffort::High;
        d_unspec.cli_effort_explicit = false;
        d_unspec.cli_effort_medium = false;
        HttpServerConfig glm_unspec = build_http_server_config(d_unspec, "pipeline x1", 0, 65536);
        glm_unspec.thinking_budget_enforced = true;
        auto [opt_unspec, text_unspec] = render_glm5(glm_unspec, R"({"messages":[{"role":"user","content":"Hi"}]})");
        check(!opt_unspec.effort_explicit, "glm5: unspecified CLI keeps effort_explicit=false");
        check(text_unspec.find("Reasoning Effort: Max") != std::string::npos,
              "glm5: unspecified CLI preserves implicit Max (" + text_unspec + ")");

        // CLI --reasoning-effort medium sets both explicit and medium flags.
        auto d_med = make_nondefault_cli("glm5_next");
        d_med.default_reasoning_effort = ThinkEffort::High;
        d_med.cli_effort_explicit = true;
        d_med.cli_effort_medium = true;
        HttpServerConfig glm_med = build_http_server_config(d_med, "pipeline x1", 0, 65536);
        check(glm_med.default_effort_explicit && glm_med.default_effort_medium, "glm5: CLI medium flags set");

        // CLI --no-think forces effort Off and clears explicit/medium metadata.
        auto d_nothink = make_nondefault_cli("glm5_next");
        d_nothink.enable_thinking = false;
        d_nothink.default_reasoning_effort = ThinkEffort::High; // stale value must be clamped to Off
        d_nothink.cli_effort_explicit = true;
        d_nothink.cli_effort_medium = true;
        HttpServerConfig glm_off = build_http_server_config(d_nothink, "pipeline x1", 0, 65536);
        check(!glm_off.default_thinking && glm_off.default_reasoning_effort == ThinkEffort::Off &&
                  !glm_off.default_effort_explicit && !glm_off.default_effort_medium,
              "glm5: --no-think clamps effort metadata off");
    }

    // 4. Regression #547-3: Llama/generic --max-body-mb 7 enforces 7 MiB boundary (rejects 7 MiB + 1 with 413).
    {
        const HttpServerConfig llama = build_http_server_config(make_nondefault_cli("llama"), "dev0", 0, 32768);
        const size_t limit = llama.max_body_bytes;
        check(limit == 7ULL * 1024ULL * 1024ULL, "llama: max_body_bytes == 7 MiB");
        check(send_and_read_body(128, limit) == 0, "llama: small body accepted under 7 MiB limit");
        check(send_and_read_body(limit + 1, limit) == 413, "llama: 7 MiB + 1 rejected with HTTP 413");

        // Non-positive max_body_mb must retain the 64 MiB fallback instead of collapsing to 0.
        auto d_zero = make_nondefault_cli("minicpmo");
        d_zero.max_body_mb = 0;
        const HttpServerConfig mcpo_zero = build_http_server_config(d_zero, "dev0", 0, 8192);
        check(mcpo_zero.max_body_bytes == 64ULL * 1024ULL * 1024ULL,
              "minicpmo: non-positive max_body_mb preserves 64 MiB fallback");
    }

    std::printf("test_http_server_defaults_cpu: PASS %d, FAIL %d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
