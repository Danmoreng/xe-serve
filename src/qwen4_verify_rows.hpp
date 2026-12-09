#pragma once
// Row budget of one Qwen4 target verify batch (header-only, CPU-testable: tests/test_qwen4_verify_rows_cpu.cpp).
//
// Greedy speculation must match serial greedy bit for bit, so every verify row has to be computed by kernels
// whose reduction order does not depend on the batch width. Rows 1..8 use the M-invariant small-M kernels.
// Rows 9..16 use the single-pass "exact M=1" kernels (or two <=8-row slices) selected by `exact_m1`.
// Above 16 rows no exact kernel family exists, so a speculative batch must never grow past it.
//
// The rule is shared by the single-slot verify body, the multi-slot verify body (several slots in one batch)
// and the DFlash scheduler that sizes each slot's draft.
namespace xe2 {

inline constexpr int kQ4ExactVerifyRows = 16;

// True when a verify batch of `rows` rows must run the exact-M=1 kernel variants.
constexpr bool q4_verify_exact_m1(bool verify, int rows) {
    return verify && rows > 8 && rows <= kQ4ExactVerifyRows;
}

// Draft tokens each of `drafting_slots` slots may propose so that the whole batch (`slots` committed rows plus
// the drafts) stays within the exact range. `slots` includes slots that do not draft this round.
constexpr int q4_spec_draft_cap(int max_decode_batch, int slots, int drafting_slots) {
    if (drafting_slots <= 0 || slots <= 0) return 0;
    const int budget = max_decode_batch < kQ4ExactVerifyRows ? max_decode_batch : kQ4ExactVerifyRows;
    const int room = budget - slots;
    return room > 0 ? room / drafting_slots : 0;
}

}  // namespace xe2
