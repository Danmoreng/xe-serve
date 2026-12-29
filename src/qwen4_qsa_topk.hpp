// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Launch shape of the QSA top-512 selector (kernels/qwen4_ops.cl: qwen4_qsa_topk512_hist, _collect, _select).
// Pure host logic, covered by tests/test_qwen4_qsa_top512_cpu.cpp.
#include <algorithm>

namespace xe2 {

// Rows and bins of the persistent level-0 histogram buffer ([rows, 2048] u32). It lives outside the phase arena and
// is zero between launches: qwen4_qsa_topk512_select re-zeroes every row qwen4_qsa_topk512_hist filled.
inline constexpr int kQsaTopkHistRows = 512;
inline constexpr int kQsaTopkHistBins = 2048;
// Candidate regions of qwen4_qsa_topk512_collect: one per (row, slice), 2048 group indices each.
inline constexpr int kQsaTopkCandRegions = 512;
inline constexpr int kQsaTopkCandPerRegion = 2048;
// Rows of at most this many groups are held whole in the select kernel's SLM; _hist and _collect skip them.
inline constexpr int kQsaTopkWholeRowGroups = 4096;

// qwen4_qsa_topk512_hist / _collect workgroups per row (0 = the select kernel alone, one workgroup per row).
//   max_comp_g <= 4096 (when known) or score_stride <= 4096: every row fits in the select kernel's SLM whole, so
//   _hist and _collect would return immediately as dead launches.
//   fewer than 16 rows at eff_g <= 8192 (decode and verify below a 32K context): the two extra launches cost
//   more than one workgroup walking a row of at most 8192 groups.
//   more than kQsaTopkHistRows rows: no buffer room.
// Otherwise up to 32 slices so a single decode row spreads over the Xe-cores, about 128 workgroups per launch, and
// one slice per row for prefill tiles of more than 128 rows. rows * slices <= kQsaTopkCandRegions.
// Every width gives the same histogram and the same ascending candidate order, so the selection does not depend on
// the row count or the stride.
inline int qwen4_qsa_topk_hist_groups(int rows, int score_stride, int max_comp_g = -1) {
    if (rows <= 0 || rows > kQsaTopkHistRows || score_stride <= kQsaTopkWholeRowGroups) return 0;
    if (max_comp_g >= 0 && max_comp_g <= kQsaTopkWholeRowGroups) return 0;
    const int eff_g = (max_comp_g >= 0) ? std::min(score_stride, max_comp_g) : score_stride;
    if (rows < 16 && eff_g <= 8192) return 0;
    return std::clamp(128 / rows, 1, 32);
}

} // namespace xe2
