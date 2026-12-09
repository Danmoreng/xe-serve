// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for xe2::ThinkingBudget and parse_thinking_token_budget (RFC #24).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_thinking_budget_cpu.cpp -o /tmp/test_thinking_budget_cpu && /tmp/test_thinking_budget_cpu

#include "thinking_budget.hpp"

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
    }

    std::printf("[thinking-budget] %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
