// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Shared BF16 -> INT8 VNNI weight upload helpers (defined in src/qwen4_model.cpp).
// Allows non-flagship engines and block drafters to pack and upload INT8 VNNI matrices
// without including full engine headers.

#include "xe_core/linear_desc.hpp"
#include <cstdint>

namespace xe2 {

class L0Runtime;

// Row-wise symmetric INT8 of BF16 rows [N, K] (host), packed VNNI [N/16, K/32, 8, 16] for the
// i8 DPAS kernels: bits = 8, q_pack = VNNI weights, d_row = per-row FP32 scale. N % 16 == 0, K % 32 == 0.
core::XeLinear upload_bf16_rows_as_int8_vnni(L0Runtime& l0, const uint16_t* rows, int N, int K);

}  // namespace xe2
