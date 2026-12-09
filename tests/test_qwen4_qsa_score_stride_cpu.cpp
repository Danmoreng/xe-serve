// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// c++ -std=c++20 -Isrc tests/test_qwen4_qsa_score_stride_cpu.cpp -o /tmp/qsa-score-test && /tmp/qsa-score-test
// Chunk-specific prefill strides (the issue #65 replay case) are covered by tests/test_host_pipeline_cpu.cpp.
#include "qwen4_qsa_score_stride.hpp"

using xe2::qwen4_qsa_score_stride;

constexpr int max_seq = 1048576;
constexpr int ratio = 4;

// Each sparse bucket's stride covers its last position, capped by --max-seq.
static_assert(qwen4_qsa_score_stride(2, max_seq, ratio) == 8192 / ratio);
static_assert(qwen4_qsa_score_stride(3, max_seq, ratio) == 32768 / ratio);
static_assert(qwen4_qsa_score_stride(4, max_seq, ratio) == 65536 / ratio);
static_assert(qwen4_qsa_score_stride(5, max_seq, ratio) == max_seq / ratio);
static_assert(qwen4_qsa_score_stride(5, 800001, ratio) == 200001);
static_assert(qwen4_qsa_score_stride(5, max_seq, ratio) >= (799101 / 2048 * 2048) / ratio);

// --max-seq above one million tokens: the deepest bucket must still cover every compressed row.
static_assert(qwen4_qsa_score_stride(5, 2097152, ratio) == 2097152 / ratio);
static_assert(qwen4_qsa_score_stride(5, 1500000, ratio) == 375000);
static_assert(qwen4_qsa_score_stride(5, max_seq, 8) == max_seq / 8);

int main() {}
