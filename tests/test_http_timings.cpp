// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free regression for the JSON/SSE `timings` object and the Prometheus decode counters.
// `predicted_per_second` counts only tokens produced inside `predicted_ms`: the first completion
// token comes from prefill. `predicted_n` stays the full completion count.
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

    // Zero or one generated token: nothing decoded, so no rate, even with timer overhead.
    for (int n : {-1, 0, 1}) {
        const JsonVal t = timings(n, 0.001);
        check(t.at("predicted_per_second").num == 0.0, "<= 1 token has no decode rate");
    }
    // Zero or negative decode time: no rate (no division by zero, no negative rate).
    for (double ms : {0.0, -5.0}) {
        check(timings(4, ms).at("predicted_per_second").num == 0.0, "<= 0 ms has no decode rate");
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

    if (g_fail) {
        std::fprintf(stderr, "test_http_timings: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_http_timings: all checks passed\n");
    return 0;
}
