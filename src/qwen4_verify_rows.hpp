// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Row budget of one Qwen4 target verify batch (header-only, CPU-testable: tests/test_qwen4_verify_rows_cpu.cpp).
//
// Greedy speculation must match serial greedy bit for bit, so every verify row has to be computed by kernels
// whose reduction order does not depend on the batch width. Rows 1..8 use the M-invariant small-M kernels.
// Rows 9..16 use the single-pass "exact M=1" kernels (or two <=8-row slices) selected by `exact_m1`.
// Above 16 rows no single exact kernel pass exists, so a speculative batch must never grow past it. Plain
// multi-slot decode (one row per slot, up to 32) obeys the same rule and runs wider steps as <= 16-row slices.
//
// The rule is shared by the single-slot verify body, the multi-slot step body (verify and plain decode)
// and the DFlash scheduler that sizes each slot's draft.
namespace xe2 {

inline constexpr int kQ4ExactVerifyRows = 16;

// Rows [begin, begin + rows) of a batch that one exact kernel launch covers.
struct Q4RowSlice {
    int begin = 0;
    int rows = 0;
};

// True when a verify batch of `rows` rows must run the exact-M=1 kernel variants.
constexpr bool q4_verify_exact_m1(bool verify, int rows) {
    return verify && rows > 8 && rows <= kQ4ExactVerifyRows;
}

// Plain (non-speculative) multi-slot decode: greedy rows must also equal serial greedy, so a step of 9..32 rows
// takes the same exact path. Rows 1..8 already run the M-invariant small-M kernels.
constexpr bool q4_plain_exact_m1(int rows) {
    return rows > 8;
}

// A batch wider than 16 rows is cut into ceil(rows / 16) near-equal slices of at most 16 rows; each slice runs the
// exact kernels of its own width (1..8 or 9..16 rows). Slice g of `rows` rows (0 <= g < q4_exact_row_slices(rows)).
constexpr int q4_exact_row_slices(int rows) {
    return rows <= 0 ? 0 : (rows + kQ4ExactVerifyRows - 1) / kQ4ExactVerifyRows;
}
constexpr Q4RowSlice q4_exact_row_slice(int rows, int g) {
    const int n = q4_exact_row_slices(rows);
    if (n == 0 || g < 0 || g >= n) return {};
    const int base = rows / n, extra = rows % n;
    return {g * base + (g < extra ? g : extra), base + (g < extra ? 1 : 0)};
}

// Draft tokens each of `drafting_slots` slots may propose so that the whole batch (`slots` committed rows plus
// the drafts) stays within the exact range. `slots` includes slots that do not draft this round.
constexpr int q4_spec_draft_cap(int max_decode_batch, int slots, int drafting_slots) {
    if (drafting_slots <= 0 || slots <= 0) return 0;
    const int budget = max_decode_batch < kQ4ExactVerifyRows ? max_decode_batch : kQ4ExactVerifyRows;
    const int room = budget - slots;
    return room > 0 ? room / drafting_slots : 0;
}

// Two text lanes can replay one MTP depth together. Each gets four staging rows
// for the K=3 target span, and one row for its chained hidden state and output.
inline constexpr int kQ4MtpLaneRows = 4;
constexpr bool q4_mtp_pair_shape(int k0, int k1, int rows0, int rows1) {
    return k0 > 0 && k0 == k1 && k0 < kQ4MtpLaneRows &&
           rows0 > 0 && rows0 <= kQ4MtpLaneRows && rows1 > 0 && rows1 <= kQ4MtpLaneRows;
}

// Physical slot order fixes the KV pointers. Bucket, row count and readback
// choice fix the kernel launches. Chained proposals always have one input row.
constexpr unsigned q4_mtp_pair_key(int first_slot, int bucket0, int bucket1, int rows0, int rows1,
                                   bool from_target, bool topk) {
    return unsigned(first_slot) | (unsigned(bucket0) << 1) | (unsigned(bucket1) << 4) |
           (unsigned(rows0) << 7) | (unsigned(rows1) << 10) | (unsigned(from_target) << 13) |
           (unsigned(topk) << 14);
}

// Rows the serial engine (`--max-concurrent 1`, no drafter) runs with the decode kernels: the floor of max_decode_batch.
inline constexpr int kQ4SerialDecodeRows = 8;

// Largest M that one step runs with the decode/verify kernels; a larger M runs the prefill kernels. Decode and
// verify steps may use the whole decode batch. A prompt chunk keeps the serial threshold, so the kernels that
// prefill a prompt (and with them the greedy output) do not depend on --max-concurrent or the draft depth, which
// only size max_decode_batch.
constexpr int q4_step_decode_rows(bool decode_step, int max_decode_batch) {
    if (decode_step) return max_decode_batch;
    return max_decode_batch < kQ4SerialDecodeRows ? max_decode_batch : kQ4SerialDecodeRows;
}

}  // namespace xe2
