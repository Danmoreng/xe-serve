// GPU-free checks for the Qwen4 verify-row budget (src/qwen4_verify_rows.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_verify_rows_cpu.cpp -o /tmp/test_q4_verify_rows && /tmp/test_q4_verify_rows
//
// Regression for GitHub issue #55: two DFlash slots with K=7 verify 16 rows in one batch. Rows 9..16 must run the
// exact-M=1 kernels, and no speculative batch may exceed 16 rows, otherwise paired greedy output differs from serial.
#include "qwen4_verify_rows.hpp"

#include <cstdio>
#include <string>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

int main() {
    using namespace xe2;

    bool exact_range = true;
    for (int rows = 1; rows <= 32; ++rows) {
        const bool want = rows >= 9 && rows <= 16;
        exact_range &= (q4_verify_exact_m1(true, rows) == want);
        exact_range &= !q4_verify_exact_m1(false, rows);  // serial multi-slot decode never takes the exact path
    }
    check("exact_m1 is set for verify batches of 9..16 rows only", exact_range);

    check("2 slots x K=7 (16 rows) fit: cap 7", q4_spec_draft_cap(16, 2, 2) == 7);
    check("3 slots: cap 4 (15 rows)", q4_spec_draft_cap(16, 3, 3) == 4);
    check("4 slots: cap 3 (16 rows)", q4_spec_draft_cap(16, 4, 4) == 3);
    check("one drafting slot next to a plain slot: cap 14 (callers clamp to the drafter limit)", q4_spec_draft_cap(16, 2, 1) == 14);
    check("an engine buffer of 32 rows does not raise the cap above 16 rows", q4_spec_draft_cap(32, 4, 4) == 3);
    check("an engine buffer of 8 rows keeps the old limit", q4_spec_draft_cap(8, 2, 2) == 3);
    check("no drafting slot: cap 0", q4_spec_draft_cap(16, 2, 0) == 0);
    check("no room left: cap 0", q4_spec_draft_cap(4, 4, 4) == 0);

    bool within = true, maximal = true;
    for (int buffer : {8, 12, 16, 24, 32}) {
        for (int slots = 1; slots <= 4; ++slots) {
            for (int drafting = 1; drafting <= slots; ++drafting) {
                const int cap = q4_spec_draft_cap(buffer, slots, drafting);
                const int rows = slots + cap * drafting;
                within &= rows <= kQ4ExactVerifyRows && rows <= buffer;
                const int more = slots + (cap + 1) * drafting;
                maximal &= more > kQ4ExactVerifyRows || more > buffer;
            }
        }
    }
    check("slots + cap x drafting never exceeds 16 rows or the engine buffer", within);
    check("the cap is the largest draft depth that stays in range", maximal);

    std::printf("%s\n", g_failed ? "FAILED" : "ALL PASS");
    return g_failed ? 1 : 0;
}
