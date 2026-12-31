// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Wave 11A 16 MiB dense strip arena sizing policy.
#include <cstdio>

#ifndef XE_SAFETENSORS_CPU_ONLY
#define XE_SAFETENSORS_CPU_ONLY
#endif
#include "xefitq_v4_dispatch.hpp"

static int g_pass = 0;
static int g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) ++g_pass;
    else { ++g_fail; std::fprintf(stderr, "  [FAIL] %s\n", msg); }
}
static void test_w11a_strip_16m_budget() {
    std::printf("[Test 8] Wave 11A 16 MiB dense strip arena (N=8192, K=2048 -> 1 strip on B70)\n");
    // Before Wave 11A: 8 MiB arena forces 2 strips (4096 + 4096) on Qwen4-35B qkv/q_proj (40x/prefill)
    const int n_8m  = xe2::xefitq_v4_l2_strip_n_s8(8192, 2048, /*xe_cores=*/32, 8u << 20);
    // After Wave 11A: 16 MiB arena unpacks N=8192, K=2048 in 1 single strip on >=32 Xe-core GPUs!
    const int n_16m = xe2::xefitq_v4_l2_strip_n_s8(8192, 2048, /*xe_cores=*/32, 16u << 20);
    // B580 (20 Xe-cores) stays at 8 MiB L2 cap -> 4096 regardless of arena
    const int n_b580 = xe2::xefitq_v4_l2_strip_n_s8(8192, 2048, /*xe_cores=*/20, 16u << 20);
    check(n_8m == 4096,   "8 MiB strip arena -> strip_n=4096 (2 strips)");
    check(n_16m == 8192,  "16 MiB strip arena on B70 (32 Xe-cores) -> strip_n=8192 (1 strip)");
    check(n_b580 == 4096, "B580 (20 Xe-cores) stays capped at 8 MiB -> strip_n=4096");
}

int main() {
    test_w11a_strip_16m_budget();
    std::printf("\nSUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
