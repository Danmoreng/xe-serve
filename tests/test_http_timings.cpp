// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free regression for the JSON/SSE `timings` object and the Prometheus decode counters.
// `predicted_per_second` and `predicted_per_token_ms` count only tokens produced inside `predicted_ms`:
// the first completion token comes from prefill. `predicted_n` stays the full completion count.
//
// Build & run (needs the Level Zero headers, not a GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -ffunction-sections -fdata-sections -Isrc tests/test_http_timings.cpp -Wl,--gc-sections -lpthread -o /tmp/test_http_timings
//   /tmp/test_http_timings
#include "../src/http_server.cpp"

#include <cstdio>

static int g_fail = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

static JsonVal timings(int completion_tokens, double decode_ms, int drafted = 0) {
    GenerateStats st;
    st.prompt_tokens = 10;
    st.prefill_ms = 20.0;
    st.completion_tokens = completion_tokens;
    st.decode_ms = decode_ms;
    st.spec_drafted = drafted;
    st.spec_accepted = drafted / 2;
    return JsonParser::parse(build_timings_json(st));
}

int main() {
    // Serial and speculative branches: 4 tokens, 3 decoded in 125 ms -> 24 tok/s (was 32).
    for (int drafted : {0, 4}) {
        const JsonVal t = timings(4, 125.0, drafted);
        check(t.at("predicted_n").as_int() == 4, "predicted_n keeps the full completion count");
        check(t.at("predicted_per_second").num == 24.0, "predicted_per_second excludes the prefill token");
        check(t.at("prompt_per_token_ms").num == 2.0, "prompt_per_token_ms uses processed prompt tokens");
        check(t.at("predicted_per_token_ms").num == 41.67, "predicted_per_token_ms uses decode tokens");
        check(t.at("predicted_ms").num == 125.0, "predicted_ms unchanged");
        check(t.has("spec_drafted") == (drafted > 0), "spec fields only when drafting");
        check(!t.has("spec_batched_steps"), "spec_batched_steps omitted when zero");
    }
    {
        GenerateStats st;
        st.prompt_tokens = 10;
        st.prefill_ms = 20.0;
        st.completion_tokens = 4;
        st.decode_ms = 125.0;
        st.spec_drafted = 4;
        st.spec_accepted = 2;
        st.spec_batched_steps = 3;
        const JsonVal t = JsonParser::parse(build_timings_json(st));
        check(t.at("predicted_n").as_int() == 4, "batched spec keeps predicted_n");
        check(t.at("predicted_per_second").num == 24.0, "batched spec keeps the decode-token rate");
        check(t.at("spec_batched_steps").as_int() == 3, "spec_batched_steps");
    }
    // The report from PR #37: 256 tokens in 1235.08 ms -> 255 / 1.23508 s = 206.46 tok/s.
    check(timings(256, 1235.08).at("predicted_per_second").num == 206.46, "256-token report");

    // llama-swap-compat fields: cache_n / draft_n / draft_n_accepted / draft_rounds.
    {
        GenerateStats st;
        st.prompt_tokens = 100;
        st.cached_tokens = 40;
        st.prefill_ms = 50.0;
        st.completion_tokens = 4;
        st.decode_ms = 100.0;
        st.spec_drafted = 8;
        st.spec_accepted = 5;
        st.spec_rounds = 3;
        const JsonVal t = JsonParser::parse(build_timings_json(st));
        check(t.at("prompt_n").as_int() == 60, "prompt_n is processed tokens (prompt - cached)");
        check(t.at("cache_n").as_int() == 40, "cache_n is cached tokens");
        check(t.at("prompt_n").as_int() + t.at("cache_n").as_int() == st.prompt_tokens,
              "prompt_n + cache_n == prompt_tokens");
        check(t.at("prompt_per_second").num == 1000.0 * 60.0 / 50.0,
              "prompt_per_second is consistent with prompt_n on cache hits");
        check(t.at("prompt_per_token_ms").num == 0.83, "prompt_per_token_ms is consistent with prompt_n");
        check(t.at("predicted_per_token_ms").num == 33.33, "predicted_per_token_ms uses decode tokens");
        check(t.at("draft_n").as_int() == 8 && t.at("draft_n_accepted").as_int() == 5,
              "draft_n/draft_n_accepted mirror spec_drafted/spec_accepted");
        check(t.at("draft_rounds").as_int() == 3, "draft_rounds emitted when > 0");
    }
    {
        // draft_rounds omitted when zero (both branches); cache_n present without speculation.
        GenerateStats st;
        st.prompt_tokens = 10;
        st.cached_tokens = 10;
        st.prefill_ms = 20.0;
        st.completion_tokens = 4;
        st.decode_ms = 125.0;
        const JsonVal t = JsonParser::parse(build_timings_json(st));
        check(t.at("cache_n").as_int() == 10, "cache_n emitted without speculation");
        check(t.at("prompt_n").as_int() == 0, "fully cached prompt has prompt_n 0");
        check(t.at("prompt_per_token_ms").num == 0.0, "fully cached prompt has no prompt per-token time");
        check(t.at("prompt_per_second").num == 0.0, "fully cached prompt has no prompt rate");
        check(!t.has("draft_rounds"), "draft_rounds omitted when zero (non-spec branch)");
        check(!t.has("draft_n"), "draft_n omitted when not drafting");
        st.spec_drafted = 4;
        st.spec_accepted = 2;
        const JsonVal t2 = JsonParser::parse(build_timings_json(st));
        check(!t2.has("draft_rounds"), "draft_rounds omitted when zero (spec branch)");
        check(t2.at("draft_n").as_int() == 4, "draft_n present when drafting");
    }
    {
        // Clamping: synthetic stats must never emit negative fields (http_metrics.hpp parity).
        GenerateStats over;
        over.prompt_tokens = 10;
        over.cached_tokens = 25; // > prompt_tokens
        over.prefill_ms = 20.0;
        over.completion_tokens = 1;
        const JsonVal t = JsonParser::parse(build_timings_json(over));
        check(t.at("cache_n").as_int() == 10, "cache_n clamped to prompt_tokens");
        check(t.at("prompt_n").as_int() == 0, "prompt_n clamped to >= 0");
        GenerateStats neg;
        neg.prompt_tokens = 10;
        neg.cached_tokens = -3; // < 0
        neg.prefill_ms = 20.0;
        neg.completion_tokens = 1;
        const JsonVal t2 = JsonParser::parse(build_timings_json(neg));
        check(t2.at("cache_n").as_int() == 0, "negative cached clamped to 0");
        check(t2.at("prompt_n").as_int() == 10, "negative cached leaves prompt_n == prompt_tokens");
    }

    // Zero or one generated token: nothing decoded, so no rate, even with timer overhead.
    for (int n : {-1, 0, 1}) {
        const JsonVal t = timings(n, 0.001);
        check(t.at("predicted_per_second").num == 0.0, "<= 1 token has no decode rate");
        check(t.at("predicted_per_token_ms").num == 0.0, "<= 1 token has no decode per-token time");
    }
    // Zero or negative decode time: no rate (no division by zero, no negative rate).
    for (double ms : {0.0, -5.0}) {
        check(timings(4, ms).at("predicted_per_second").num == 0.0, "<= 0 ms has no decode rate");
        check(timings(4, ms).at("predicted_per_token_ms").num == 0.0, "<= 0 ms has no decode per-token time");
    }

    // Prometheus counters use the same rule.
    xe2::HttpMetricsRegistry metrics;
    GenerateStats s;
    s.prompt_tokens = 10;
    s.completion_tokens = 4;
    s.decode_ms = 125.0;
    metrics.record(s);
    const std::string prom = metrics.prometheus();
    check(prom.find("xe_serve_generation_tokens_total 4\n") != std::string::npos, "generated counter");
    check(prom.find("xe_serve_decode_tokens_total 3\n") != std::string::npos, "decoded counter");
    check(prom.find("xe_serve_live_generation_tokens_total 0\n") != std::string::npos, "record() does not touch the live counter");
    metrics.record_live_token();
    metrics.record_live_token();
    check(metrics.prometheus().find("xe_serve_live_generation_tokens_total 2\n") != std::string::npos, "live counter");
    check(metrics.prometheus().find("xe_serve_generation_tokens_total 4\n") != std::string::npos, "live counter leaves the completion counter");

    // llama-server-compatible prompt_progress JSON clamping matches timings cache_n/prompt_n semantics.
    {
        const JsonVal pp = JsonParser::parse(xe2::build_prompt_progress_json({100, 40, 70, 35}));
        check(pp.at("total").as_int() == 100 && pp.at("cache").as_int() == 40 &&
              pp.at("processed").as_int() == 70 && pp.at("time_ms").as_int() == 35,
              "prompt_progress fields");
        const JsonVal clamped = JsonParser::parse(xe2::build_prompt_progress_json({10, 25, 5, -2}));
        check(clamped.at("total").as_int() == 10 && clamped.at("cache").as_int() == 10 &&
              clamped.at("processed").as_int() == 10 && clamped.at("time_ms").as_int() == 0,
              "prompt_progress clamps invalid bounds");
    }

    if (g_fail) {
        std::fprintf(stderr, "test_http_timings: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_http_timings: all checks passed\n");
    return 0;
}
