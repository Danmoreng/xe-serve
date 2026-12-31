// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for xe2::ThinkingBudget and parse_thinking_token_budget (RFC #24).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_thinking_budget_cpu.cpp -o /tmp/test_thinking_budget_cpu && /tmp/test_thinking_budget_cpu

#include "thinking_budget.hpp"
#include "sampler.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; }
    else { ++g_fail; std::fprintf(stderr, "[FAIL] %s\n", msg); }
}

int main() {
    constexpr int OPEN = 100, CLOSE = 101;

    // 1. Disabled (-1) is a total no-op
    {
        xe2::ThinkingBudget b(-1, true, OPEN, CLOSE);
        check(!b.enabled(), "budget=-1 is disabled");
        for (int i = 0; i < 50; ++i) check(b.apply_step(42) == 42, "budget=-1 never modifies tokens");
        check(!b.forced(), "budget=-1 never forces");
    }

    // 2. Budget = 0 forces close immediately on token 0 and never double-closes
    {
        xe2::ThinkingBudget b(0, true, OPEN, CLOSE);
        check(b.must_force_close(), "budget=0 forces immediately when starts_in_thinking");
        check(b.apply_step(7) == CLOSE, "budget=0 replaces token 0 with CLOSE");
        check(b.forced() && b.phase() == xe2::ThinkingBudget::Phase::Closed, "budget=0 transitions to Closed");
        check(b.apply_step(8) == 8 && b.apply_step(9) == 9, "budget=0 does not double-close");
    }

    // 3. Budget = 3 allows exactly 3 thinking tokens, forces CLOSE on the 4th, then stays open for content
    {
        xe2::ThinkingBudget b(3, true, OPEN, CLOSE);
        check(b.apply_step(10) == 10, "N=3 tok 0 passes");
        check(b.apply_step(11) == 11, "N=3 tok 1 passes");
        check(b.apply_step(12) == 12, "N=3 tok 2 passes");
        check(b.must_force_close(), "N=3 must force after 3 thinking tokens");
        check(b.apply_step(13) == CLOSE, "N=3 tok 3 forced to CLOSE");
        check(b.thinking_tokens() == 3, "N=3 count stays 3");
        check(b.apply_step(14) == 14, "N=3 visible token passes");
    }

    // 4. Natural early close leaves budget unforced and never triggers later
    {
        xe2::ThinkingBudget b(5, true, OPEN, CLOSE);
        check(b.apply_step(10) == 10, "early close tok 0");
        check(b.apply_step(CLOSE) == CLOSE, "early natural CLOSE passes");
        check(!b.forced() && b.phase() == xe2::ThinkingBudget::Phase::Closed, "natural close sets Closed without forced");
        for (int i = 0; i < 10; ++i) check(b.apply_step(20 + i) == 20 + i, "after natural close all tokens pass");
    }

    // 5. BeforeThink -> InThink -> Closed (e.g. non-template-opened thinking)
    {
        xe2::ThinkingBudget b(2, false, OPEN, CLOSE);
        check(b.apply_step(1) == 1 && b.apply_step(2) == 2, "BeforeThink ignores non-open tokens");
        check(b.apply_step(OPEN) == OPEN, "OPEN transitions to InThink");
        check(b.apply_step(3) == 3 && b.apply_step(4) == 4, "2 thinking tokens pass");
        check(b.apply_step(5) == CLOSE, "3rd thinking token forced to CLOSE");
        check(b.apply_step(6) == 6, "content passes after forced close");
    }

    // 6. Speculative apply_verify matches serial apply_step bit-for-bit across every cutoff & bonus position
    for (int budget = 0; budget <= 8; ++budget) {
        const std::vector<int> stream = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        // Serial reference
        xe2::ThinkingBudget bs(budget, true, OPEN, CLOSE);
        std::vector<int> ref;
        for (int t : stream) {
            int out = bs.apply_step(t);
            ref.push_back(out);
            if (out == CLOSE) break;
        }
        // Speculative waves of varying k (1..7)
        for (int k = 1; k <= 7; ++k) {
            xe2::ThinkingBudget bp(budget, true, OPEN, CLOSE);
            std::vector<int> got;
            size_t idx = 0;
            while (idx < stream.size()) {
                int n_acc = std::min<int>(k, (int)(stream.size() - idx) - 1);
                if (n_acc < 0) n_acc = 0;
                const int* drafts = stream.data() + idx;
                int bonus = stream[idx + (size_t)n_acc];
                bp.apply_verify(drafts, n_acc, bonus);
                for (int d = 0; d < n_acc; ++d) got.push_back(drafts[d]);
                got.push_back(bonus);
                idx += (size_t)(n_acc + 1);
                if (bonus == CLOSE) break;
            }
            check(got == ref, "speculative apply_verify equals serial bit-for-bit");
        }
    }

    // 7. Tool requests (#48): a tool-call start token inside the block ends it like CLOSE, so the budget
    //    never forces CLOSE into the middle of a tool call. Without tool_call_id it stays a thinking token.
    {
        constexpr int TOOL = 102;
        xe2::ThinkingBudget b(3, true, OPEN, CLOSE, TOOL);
        check(b.apply_step(10) == 10 && b.apply_step(11) == 11, "tool: 2 thinking tokens pass");
        check(b.apply_step(TOOL) == TOOL, "tool: TOOL passes unchanged");
        check(b.phase() == xe2::ThinkingBudget::Phase::Closed && !b.forced(), "tool: TOOL ends the block, unforced");
        for (int i = 0; i < 10; ++i) check(b.apply_step(30 + i) == 30 + i, "tool: call body is never forced to CLOSE");

        xe2::ThinkingBudget plain(3, true, OPEN, CLOSE);
        check(plain.apply_step(10) == 10 && plain.apply_step(11) == 11, "no tool id: 2 thinking tokens pass");
        check(plain.apply_step(TOOL) == TOOL && plain.thinking_tokens() == 3, "no tool id: TOOL counts as thinking");
        check(plain.apply_step(30) == CLOSE, "no tool id: budget fires after TOOL (old behaviour)");

        xe2::ThinkingBudget at_limit(2, true, OPEN, CLOSE, TOOL);
        check(at_limit.apply_step(10) == 10 && at_limit.apply_step(11) == 11, "tool at limit: 2 thinking tokens pass");
        check(at_limit.apply_step(TOOL) == CLOSE && at_limit.forced(), "tool at limit: the budget still forces CLOSE first");

        // Speculative path: TOOL inside the accepted drafts closes the block at the same position as serial.
        xe2::ThinkingBudget spec(3, true, OPEN, CLOSE, TOOL);
        const int drafts[] = {10, TOOL, 31, 32};
        int n_acc = 4, bonus = 33;
        spec.apply_verify(drafts, n_acc, bonus);
        check(n_acc == 4 && bonus == 33 && !spec.forced(), "tool: apply_verify keeps drafts after TOOL");
        check(spec.phase() == xe2::ThinkingBudget::Phase::Closed, "tool: apply_verify ends the block at TOOL");
    }

    // 8. JSON parser validation
    {
        auto parse = [](const char* json_s, int def_b, int& out, std::string& err) {
            JsonVal j;
            if (!JsonParser::try_parse_strict(json_s, j)) return false;
            return xe2::parse_thinking_token_budget(j, def_b, out, err);
        };
        int b = -99; std::string err;
        check(parse("{}", -1, b, err) && b == -1, "omitted keeps default -1");
        check(parse("{}", 64, b, err) && b == 64, "omitted keeps default 64");
        check(parse("{\"thinking_token_budget\": 0}", -1, b, err) && b == 0, "accepts 0");
        check(parse("{\"thinking_token_budget\": 256}", -1, b, err) && b == 256, "accepts 256");
        check(parse("{\"thinking_token_budget\": -1}", 128, b, err) && b == -1, "accepts -1 override");
        check(parse("{\"reasoning_budget\": 32}", -1, b, err) && b == 32, "accepts reasoning_budget alias");
        check(parse("{\"reasoning\": {\"budget_tokens\": 48}}", -1, b, err) && b == 48, "accepts reasoning.budget_tokens");
        check(!parse("{\"thinking_token_budget\": -2}", -1, b, err) && err.find("thinking_token_budget") != std::string::npos, "rejects -2");
        check(!parse("{\"thinking_token_budget\": 1.5}", -1, b, err), "rejects float 1.5");
        check(!parse("{\"thinking_token_budget\": \"64\"}", -1, b, err), "rejects string");
        check(!parse("{\"thinking_token_budget\": 1e300}", -1, b, err), "rejects huge integral double without cast overflow");
        check(!parse("{\"thinking_token_budget\": 9223372036854775808}", -1, b, err), "rejects integer beyond int64");
        check(!parse("{\"thinking_token_budget\": 2147483648}", -1, b, err), "rejects integer beyond int32");
    }

    // 9. step(): the serial session step. A forced step never calls pick().
    {
        xe2::ThinkingBudget b(2, true, OPEN, CLOSE);
        int picks = 0;
        bool forced = true;
        auto pick = [&] { ++picks; return 7; };
        check(b.step(pick, forced) == 7 && !forced && b.step(pick, forced) == 7 && !forced, "step: two picked tokens");
        check(b.step(pick, forced) == CLOSE && forced && picks == 2, "step: third step forces CLOSE without picking");
        check(b.step(pick, forced) == 7 && !forced && b.settled(), "step: after the close the model picks again");
        xe2::ThinkingBudget off(-1, true, OPEN, CLOSE);
        check(off.settled() && off.step(pick, forced) == 7 && !forced, "step: disabled budget only picks");
    }

    // 10. Multi-token open tag (Gemma-4 "<|channel>thought\n"): the tail after the open token is never counted
    //     and a close is never forced inside it.
    {
        const xe2::ReasoningBlock g4{OPEN, 2, CLOSE, true};
        constexpr int THOUGHT = 5, NL = 6, A = 7;
        xe2::ThinkingBudget b(1, false, g4);
        check(b.phase() == xe2::ThinkingBudget::Phase::BeforeThink && !b.settled(), "g4: thinking off waits for an open");
        bool forced = false;
        std::vector<int> out;
        const int model[] = {OPEN, THOUGHT, NL, A, A, A};
        for (int i = 0, m = 0; i < 6; ++i) {
            const int t = b.step([&] { return model[m++]; }, forced);
            out.push_back(t);
        }
        check((out == std::vector<int>{OPEN, THOUGHT, NL, A, CLOSE, A}), "g4: budget 1 closes after one thought token, not inside the tag");
        check(!b.settled(), "g4: a reopening family is never settled");

        // Budget 0 with the block already open (thinking on): the close is the first token.
        xe2::ThinkingBudget z(0, true, g4);
        check(z.step([] { return A; }, forced) == CLOSE && forced, "g4: budget 0 in an open block forces at once");
    }

    // 11. Reopening family: every block counts toward one budget; a block opened after it is spent closes after its tag.
    {
        const xe2::ReasoningBlock g4{OPEN, 2, CLOSE, true};
        constexpr int THOUGHT = 5, NL = 6, A = 7, TXT = 8;
        xe2::ThinkingBudget b(3, true, g4);
        bool forced = false;
        const int model[] = {A, A, CLOSE, TXT, OPEN, THOUGHT, NL, A, A, A, A};
        std::vector<int> out;
        int m = 0;
        for (int i = 0; i < 11 && m < 11; ++i) out.push_back(b.step([&] { return model[m++]; }, forced));
        check((out == std::vector<int>{A, A, CLOSE, TXT, OPEN, THOUGHT, NL, A, CLOSE, A, A}),
              "g4 reopen: 2 + 1 thought tokens, then the second block is closed");
        check(b.thinking_tokens() == 3, "g4 reopen: the count spans both blocks");
        xe2::ThinkingBudget again(1, true, g4);
        for (int t : {A, CLOSE, OPEN, THOUGHT, NL}) again.on_token(t);
        check(again.must_force_close(), "g4 reopen: a block opened with the budget spent closes right after its tag");

        // A non-reopening family (Qwen) ignores a later open: it is content by contract.
        xe2::ThinkingBudget q(1, true, OPEN, CLOSE);
        for (int t : {CLOSE, OPEN, A, A}) q.on_token(t);
        check(q.settled() && !q.must_force_close(), "qwen: an open after the close is not a new block");
    }

    // 12. thinking_budget_supported: the one rule the server applies before any header.
    {
        std::string err;
        const xe2::ThinkingBudget none(-1, false, -1, -1), zero(0, false, -1, -1), no_block(64, false, -1, -1),
            ok(64, true, OPEN, CLOSE);
        check(xe2::thinking_budget_supported(none, false, "llama", err), "supported: -1 always passes");
        check(xe2::thinking_budget_supported(zero, false, "llama", err), "supported: 0 always passes (prompt turns thinking off)");
        check(xe2::thinking_budget_supported(ok, true, "qwen4", err), "supported: enforcing path with a block passes");
        err.clear();
        check(!xe2::thinking_budget_supported(ok, false, "gemma4", err) &&
                  err.find("not supported by the 'gemma4' serve path") != std::string::npos,
              "supported: a path that does not apply budgets refuses");
        err.clear();
        check(!xe2::thinking_budget_supported(no_block, true, "llama", err) &&
                  err.find("no reasoning block") != std::string::npos,
              "supported: a family without a closable block refuses");
    }

    // 13. Multi-token thinking-budget injection message: serial vs speculative apply_verify parity,
    // budget == 0 skips message, reopening blocks do not repeat the cue, and sampleable_rows prevents penalty drift.
    {
        constexpr int M0 = 301, M1 = 302, M2 = 303, ANS = 401;
        const std::vector<int> cue = {M0, M1, CLOSE, OPEN, M2}; // CLOSE and OPEN are filtered out
        xe2::ThinkingBudget ser(2, true, OPEN, CLOSE, -1, cue);
        check(ser.has_close_prefix() && ser.force_seq_len() == 4, "cue filters control tags and appends CLOSE");

        std::vector<int> ser_out;
        int picks = 0;
        for (int step = 0; step < 8; ++step) {
            bool forced = false;
            const int tok = ser.step([&]() {
                ++picks;
                return step < 2 ? (10 + step) : ANS;
            }, forced);
            ser_out.push_back(tok);
        }
        check((ser_out == std::vector<int>{10, 11, M0, M1, M2, CLOSE, ANS, ANS}),
              "serial emits budget tokens, cue tokens, CLOSE, then answer");
        check(picks == 4 && ser.phase() == xe2::ThinkingBudget::Phase::Closed && ser.forced(),
              "serial never calls pick() during cue/CLOSE injection");

        // Speculative verify with multi-token drafts must match serial token-for-token.
        xe2::ThinkingBudget spec(2, true, OPEN, CLOSE, -1, cue);
        std::vector<int> spec_out;
        {
            // Round 1: drafts {10, 11, 99} -> budget hits at d=2 -> emits 10, 11, M0
            const int d1[] = {10, 11, 99};
            check(spec.sampleable_rows(d1, 3) == 2, "sampleable_rows stops before M0 at d=2");
            int acc = 2, bonus = 777;
            spec.apply_verify(d1, acc, bonus);
            check(acc == 2 && bonus == M0, "spec round 1 truncates at budget and injects M0");
            for (int d = 0; d < acc; ++d) spec_out.push_back(d1[d]);
            spec_out.push_back(bonus);
        }
        // Subsequent steps while force_idx_ > 0: sampleable_rows == 0, emits M1, M2, CLOSE
        for (int expect : {M1, M2, CLOSE}) {
            const int d[] = {99, 98};
            check(spec.must_force_close() && spec.sampleable_rows(d, 2) == 0, "mid-cue forces 0 sampleable rows");
            int acc = 0, bonus = 777;
            spec.apply_verify(d, acc, bonus);
            check(acc == 0 && bonus == expect, "mid-cue emits exact next cue/CLOSE token");
            spec_out.push_back(bonus);
        }
        check(spec.phase() == xe2::ThinkingBudget::Phase::Closed && !spec.must_force_close(),
              "spec transitions to Closed right after CLOSE");
        {
            const int d_ans[] = {ANS};
            int acc = 1, bonus = ANS;
            spec.apply_verify(d_ans, acc, bonus);
            spec_out.push_back(d_ans[0]);
            spec_out.push_back(bonus);
        }
        check(spec_out == ser_out, "speculative cue+CLOSE output is bit-identical to serial");

        // budget == 0 never injects the wrap-up cue.
        xe2::ThinkingBudget zero(0, true, OPEN, CLOSE, -1, cue);
        check(!zero.has_close_prefix() && zero.forced_close_token() == CLOSE,
              "budget=0 skips cue and forces CLOSE directly");

        // Reopening family (Gemma-4): cue fires once, subsequent reopens close immediately with CLOSE.
        const xe2::ReasoningBlock g4{OPEN, 1, CLOSE, true};
        xe2::ThinkingBudget rg(1, true, g4, -1, {M0, M1});
        check(rg.apply_step(10) == 10, "g4 cue: counts 1 thinking token");
        check(rg.apply_step(99) == M0 && rg.apply_step(99) == M1 && rg.apply_step(99) == CLOSE,
              "g4 cue: emits M0, M1, CLOSE on first exhaustion");
        rg.on_token(OPEN);
        rg.on_token(50); // open_tail
        check(rg.must_force_close() && rg.apply_step(99) == CLOSE && rg.phase() == xe2::ThinkingBudget::Phase::Closed,
              "g4 reopen after cue closes immediately with CLOSE without repeating cue");

        // Penalty history parity with sampleable_rows (PR #117 regression):
        for (int k : {1, 2}) {
            xe2::SamplingParams p;
            p.frequency_penalty = 1.0f;
            xe2::Sampler sampler(p, {});
            xe2::ThinkingBudget b(2, true, 4, 3);
            const float first[] = {5, 0, 0, 0, 0}, discarded[] = {0, 3, 1, 0, 0}, next[] = {0, 3, 2.5f, 0, 0};
            b.on_token(sampler.sample_one(first, 5, p));
            const int drafts[] = {0, 2};
            const int rows = b.sampleable_rows(drafts, k);
            check(rows == 1, "sampleable_rows stops before forced row");
            int accepted = 0, bonus = -1;
            for (; accepted < k && accepted < rows; ++accepted) {
                if (!sampler.verify_draft_token(accepted ? discarded : first, 5, drafts[accepted], p, bonus)) break;
            }
            if (accepted == k && accepted < rows) bonus = sampler.sample_one(discarded, 5, p);
            b.apply_verify(drafts, accepted, bonus);
            check(accepted == 1 && bonus == 3 && b.forced(), "only one draft precedes forced close");
            check(sampler.sample_one(next, 5, p) == 1, "discarded forced row never enters penalty history");
        }

        // parse_thinking_budget_message validation
        {
            std::string msg, err;
            auto parse = [&](const char* js, const std::string& def) {
                msg.clear(); err.clear();
                return xe2::parse_thinking_budget_message(JsonParser::parse(js), def, msg, err);
            };
            check(parse("{}", xe2::kDefaultThinkingBudgetMessage) && msg == xe2::kDefaultThinkingBudgetMessage,
                  "parse_msg: inherits default cue");
            check(parse(R"({"thinking_budget_message":"default"})", "") && msg == xe2::kDefaultThinkingBudgetMessage,
                  "parse_msg: 'default' selects built-in cue");
            check(parse(R"({"thinking_budget_message":"none"})", xe2::kDefaultThinkingBudgetMessage) && msg.empty(),
                  "parse_msg: 'none' disables cue");
            check(parse(R"({"thinking_budget_message":""})", xe2::kDefaultThinkingBudgetMessage) && msg.empty(),
                  "parse_msg: empty string disables cue");
            check(parse(R"({"reasoning":{"budget_message":"Stop now."}})", "") && msg == "Stop now.",
                  "parse_msg: reasoning.budget_message overrides default");
            check(!parse(R"({"thinking_budget_message":123})", "") && err.find("must be a string") != std::string::npos,
                  "parse_msg: non-string fails closed");
        }
    }

    std::printf("[thinking-budget] %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
