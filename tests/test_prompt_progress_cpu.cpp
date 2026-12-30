// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for llama-server-compatible prompt processing progress (`src/prompt_progress.hpp`).
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wuninitialized -Werror -Isrc tests/test_prompt_progress_cpu.cpp -lpthread -o /tmp/test_prompt_progress_cpu
//   /tmp/test_prompt_progress_cpu

#include "../src/prompt_progress.hpp"
#include "../src/json_mini.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

void test_clamping_and_json() {
    {
        const auto p = xe2::clamp_prompt_progress({-10, -5, -1, -99});
        check(p.total == 0 && p.cache == 0 && p.processed == 0 && p.time_ms == 0,
              "negative values clamp to 0");
    }
    {
        const auto p = xe2::clamp_prompt_progress({100, 150, 20, 42});
        check(p.total == 100 && p.cache == 100 && p.processed == 100 && p.time_ms == 42,
              "cache > total clamps cache and processed to total");
    }
    {
        const auto p = xe2::clamp_prompt_progress({100, 40, 10, 15});
        check(p.total == 100 && p.cache == 40 && p.processed == 40 && p.time_ms == 15,
              "processed < cache clamps processed up to cache");
    }
    {
        const auto p = xe2::clamp_prompt_progress({100, 25, 250, 88});
        check(p.total == 100 && p.cache == 25 && p.processed == 100 && p.time_ms == 88,
              "processed > total clamps processed down to total");
    }
    {
        const JsonVal j = JsonParser::parse(xe2::build_prompt_progress_json({4096, 512, 2048, 1234}));
        check(j.at("total").as_int() == 4096, "json total");
        check(j.at("cache").as_int() == 512, "json cache");
        check(j.at("processed").as_int() == 2048, "json processed");
        check(j.at("time_ms").as_int() == 1234, "json time_ms");
    }
}

void test_sse_formatting() {
    {
        const std::string frame = xe2::build_prompt_progress_sse(
            /*is_chat=*/true, "\"chatcmpl-1\"", 1700000000LL, "\"test-model\"", {2048, 256, 1024, 310});
        check(frame.starts_with("data: ") && frame.ends_with("\n\n"), "chat SSE framing");
        const JsonVal obj = JsonParser::parse(frame.substr(6, frame.size() - 8));
        check(obj.at("id").str == "chatcmpl-1", "chat id");
        check(obj.at("object").str == "chat.completion.chunk", "chat object");
        check(obj.at("created").as_int() == 1700000000LL, "chat created");
        check(obj.at("model").str == "test-model", "chat model");
        check(obj.at("choices").arr.size() == 1, "chat choices[0] present for OpenAI SDK compatibility");
        const JsonVal& c0 = obj.at("choices").arr[0];
        check(c0.at("index").as_int() == 0, "chat choice index 0");
        check(c0.at("delta").type == JsonVal::Object && c0.at("delta").obj.empty(), "chat delta is empty object");
        check(c0.at("finish_reason").type == JsonVal::Null, "chat finish_reason null");
        const JsonVal& pp = obj.at("prompt_progress");
        check(pp.at("total").as_int() == 2048 && pp.at("cache").as_int() == 256 &&
              pp.at("processed").as_int() == 1024 && pp.at("time_ms").as_int() == 310,
              "chat prompt_progress payload");
    }
    {
        const std::string frame = xe2::build_prompt_progress_sse(
            /*is_chat=*/false, "\"cmpl-1\"", 1700000001LL, "\"test-model\"", {1024, 0, 512, 95});
        check(frame.starts_with("data: ") && frame.ends_with("\n\n"), "completions SSE framing");
        const JsonVal obj = JsonParser::parse(frame.substr(6, frame.size() - 8));
        check(obj.at("object").str == "text_completion", "completions object");
        check(obj.at("choices").arr.size() == 1, "completions choices[0] present");
        const JsonVal& c0 = obj.at("choices").arr[0];
        check(c0.at("text").str.empty(), "completions text is empty string");
        check(c0.at("finish_reason").type == JsonVal::Null, "completions finish_reason null");
        const JsonVal& pp = obj.at("prompt_progress");
        check(pp.at("total").as_int() == 1024 && pp.at("cache").as_int() == 0 &&
              pp.at("processed").as_int() == 512 && pp.at("time_ms").as_int() == 95,
              "completions prompt_progress payload");
    }
}

void test_reporter_monotonic_and_abort() {
    // Null callback is a no-op that never aborts.
    xe2::PromptProgressReporter empty;
    check(!empty && !empty.aborted(), "empty reporter inactive");
    check(empty.emit(100, 0, 50, 10), "empty reporter returns true");

    std::vector<xe2::PromptProgress> seen;
    bool allow = true;
    xe2::PromptProgressReporter rep([&](const xe2::PromptProgress& p) {
        seen.push_back(p);
        return allow;
    });
    check(rep.emit(100, 20, 20, 0), "initial cached progress emitted");
    check(rep.emit(100, 20, 20, 5), "duplicate processed suppressed");
    check(rep.emit(100, 20, 10, 8), "regressing processed suppressed");
    check(rep.emit(100, 20, 60, 25), "intermediate chunk emitted");
    check(seen.size() == 2 && seen[0].processed == 20 && seen[1].processed == 60,
          "only strictly increasing progress updates delivered");

    // Abort latches permanently.
    allow = false;
    check(!rep.emit(100, 20, 100, 50), "false return propagates abort");
    check(rep.aborted(), "abort flag latched");
    allow = true;
    check(!rep.emit(100, 20, 100, 60), "latched abort keeps returning false without re-invoking");
    check(seen.size() == 3, "callback not invoked after abort");
}

void test_slot_coalescing_and_ordering() {
    xe2::PromptProgressSlot slot;
    check(slot.publish_locked({4096, 512, 512, 0}), "initial publish");
    check(slot.publish_locked({4096, 512, 1536, 40}), "superseding publish coalesces");
    check(!slot.publish_locked({4096, 512, 1024, 50}), "older processed ignored while pending");
    check(slot.publish_locked({4096, 512, 2560, 90}), "newer processed replaces pending");

    xe2::PromptProgress out{};
    check(slot.take_locked(out), "take coalesced progress");
    check(out.processed == 2560 && out.time_ms == 90 && out.cache == 512 && out.total == 4096,
          "coalesced progress holds latest values");
    check(!slot.take_locked(out), "second take empty");
    check(!slot.publish_locked({4096, 512, 2560, 95}), "duplicate after delivery suppressed");
    check(slot.publish_locked({4096, 512, 4096, 150}), "final progress accepted");
    check(slot.take_locked(out) && out.processed == 4096, "final progress delivered");

    // Cross-thread producer/consumer ordering: final progress published before first token
    // is always drained before token 0 on the consumer thread.
    std::mutex mu;
    std::condition_variable cv;
    xe2::PromptProgressSlot xslot;
    std::deque<int> toks;
    bool done = false;

    std::vector<int> progress_before_tok0;
    std::vector<int> progress_after_tok0;
    bool saw_tok = false;

    std::thread producer([&] {
        for (int p : {0, 1024, 2048, 4096}) {
            {
                std::lock_guard<std::mutex> lk(mu);
                xslot.publish_locked({4096, 0, p, p / 10});
            }
            cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            toks.push_back(42);
            done = true;
        }
        cv.notify_one();
    });

    for (;;) {
        xe2::PromptProgress p{};
        int tok = -1;
        bool has_p = false, has_t = false, finished = false;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return xslot.pending || !toks.empty() || done; });
            has_p = xslot.take_locked(p);
            if (!has_p && !toks.empty()) {
                tok = toks.front();
                toks.pop_front();
                has_t = true;
            }
            finished = done && !xslot.pending && toks.empty();
        }
        if (has_p) {
            if (saw_tok) progress_after_tok0.push_back(p.processed);
            else progress_before_tok0.push_back(p.processed);
        } else if (has_t) {
            check(tok == 42, "received expected token");
            saw_tok = true;
        }
        if (finished) break;
    }
    producer.join();

    check(saw_tok, "consumer saw token");
    check(!progress_before_tok0.empty() && progress_before_tok0.back() == 4096,
          "final 100% progress arrived before token 0");
    check(progress_after_tok0.empty(), "no progress arrived after token 0");
}

} // namespace

int main() {
    test_clamping_and_json();
    test_sse_formatting();
    test_reporter_monotonic_and_abort();
    test_slot_coalescing_and_ordering();
    if (g_fail) {
        std::fprintf(stderr, "test_prompt_progress_cpu: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_prompt_progress_cpu: all checks passed\n");
    return 0;
}
