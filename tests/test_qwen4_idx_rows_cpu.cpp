// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU test for src/qwen4_idx_rows.hpp: rows per prefill QSA indexer launch and the score buffer they share.
//
// For every max_batch, max_seq and prefill shape the engine can produce:
//   - the buffer is the old size for max_batch <= 128 and never smaller;
//   - a launch never writes past the buffer (q_tile * score_stride <= floats);
//   - prefill never takes fewer rows than the old fixed tile, and takes more only within kIdxScoreL2Bytes;
//   - decode keeps 128 rows; the 8K-context prefill shape gets 1536 rows.
//
// Build from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_qwen4_idx_rows_cpu.cpp -o /tmp/test_qwen4_idx_rows_cpu
// Run:
//   /tmp/test_qwen4_idx_rows_cpu
#include "qwen4_idx_rows.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

using namespace xe2;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

int old_q_tile(bool prefill, int score_stride) {
    if (!prefill) return 128;
    return score_stride > 49152 ? 32 : score_stride > 24576 ? 64 : 128;
}

}  // namespace

int main() {
    int n = 0;
    for (int max_batch : {8, 64, 128, 129, 512, 1024, 2048, 4096, 8192, 16384}) {
        for (int max_seq : {4096, 8192, 32768, 131072, 262144, 1048576}) {
            const size_t max_g = (size_t)(max_seq + 3) / 4;
            const size_t floats = qwen4_idx_scores_floats(max_batch, max_g);
            const size_t old_floats = (size_t)std::min(max_batch, 128) * max_g;
            check(floats >= old_floats && (max_batch > 128 || floats == old_floats),
                  "buffer size max_batch=" + std::to_string(max_batch) + " max_seq=" + std::to_string(max_seq));
            ++n;
            for (int M = 1; M <= max_batch; M = M < 16 ? M + 1 : M * 2 + 1) {
                const bool prefill = M > 8;  // max_decode_batch_ = 8
                // Strides launch_qsa uses: bucket caps (512 .. 262144, clamped to max_g) and the prefill exact stride
                // min(max_g, max(64, round_up_64((pos + 1) / 4))).
                for (int stride0 : {1, 64, 512, 2048, 8192, 16384, 24576, 24640, 49152, 49216, 65536, 262144}) {
                    const int stride = (int)std::min<size_t>(max_g, (size_t)stride0);
                    const int q = qwen4_idx_q_tile(M, prefill, stride);
                    const int q_old = old_q_tile(prefill, stride);
                    const int rows = std::min(q, M);  // the launch loop never exceeds M rows
                    const std::string where = "max_batch=" + std::to_string(max_batch) + " max_seq=" + std::to_string(max_seq) +
                                              " M=" + std::to_string(M) + " stride=" + std::to_string(stride);
                    check((size_t)rows * stride <= floats, where + ": no overrun");
                    check(q >= q_old, where + ": never fewer rows than before");
                    check(q == q_old || (size_t)q * stride * sizeof(float) <= kIdxScoreL2Bytes, where + ": extra rows within L2 budget");
                    check(prefill || q == 128, where + ": decode keeps 128");
                    ++n;
                }
            }
        }
    }
    // The 8K-context prefill shape: M = 8192, max_seq 262144, exact stride 2048.
    check(qwen4_idx_q_tile(8192, true, 2048) == 1536, "8K context: 1536 rows per launch");
    std::printf("%d shapes, %d checks passed, %d failed\n", n, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
