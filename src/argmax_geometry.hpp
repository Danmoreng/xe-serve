// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

namespace xe2 {

// argmax_f32_stage1 (kernels/xe2_ops.cl) reduces exactly 1024 logits per work-group and has no stride loop,
// so a launch over a row of V logits needs ceil(V / 1024) groups. Fewer groups silently drop every id past
// groups * 1024 from the argmax (with 128 groups: every id >= 131,072, which includes the chat EOS tokens).
// argmax_reduce_stage2 must be given the same count.
constexpr int kArgmaxStage1Span = 1024;

constexpr int argmax_stage1_groups(int V) { return (V + kArgmaxStage1Span - 1) / kArgmaxStage1Span; }

}  // namespace xe2
