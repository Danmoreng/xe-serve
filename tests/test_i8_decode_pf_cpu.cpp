// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Host K-split dispatch policy for Qwen4 INT8 decode projections.
#include "qwen4_i8_tiers.hpp"

#include <cstdio>
#include <string>

namespace {
int g_pass = 0;
int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) ++g_pass;
    else { ++g_fail; std::printf("[FAIL] %s\n", what.c_str()); }
}
void test_dispatch_ks() {
    using xe2::i8tiers::i8_dec_pf_ks;
    // Qwen4-35B-A3B decode projections, TP = 1 and TP = 2 (N, K) -> KS with the defaults (ks_narrow = 8).
    struct Case { int N, K, ks; const char* what; };
    const Case cases[] = {
        {12288, 2048, 1, "TP1 in_proj_qkvz"}, {9216, 2048, 1, "TP1 qkv_gate"},
        {1024, 2048, 8, "TP1 sh_gate_up"},    {2048, 512, 8, "TP1 sh_down"},
        {2048, 4096, 8, "TP1 o_proj"},
        {6144, 2048, 1, "TP2 in_proj_qkvz"},  {4608, 2048, 1, "TP2 qkv_gate"},
        {512, 2048, 8, "TP2 sh_gate_up"},     {2048, 256, 4, "TP2 sh_down"},
        {2048, 2048, 8, "TP2 o_proj"},
    };
    for (const Case& c : cases) {
        check(i8_dec_pf_ks(c.N, c.K, 8, true) == c.ks, std::string("dispatch KS ") + c.what);
    }
    check(i8_dec_pf_ks(6144, 2048, 8, false) == 8, "dispatch: XE_NO_I8_FAST_DEC sends wide N to KS=8");
    check(i8_dec_pf_ks(2048, 2048, 4, true) == 4, "dispatch: XE_I8_DEC_KS=4");
    check(i8_dec_pf_ks(2048, 2048, 2, true) == 2, "dispatch: XE_I8_DEC_KS=2");
    check(i8_dec_pf_ks(2048, 128, 8, true) == 2, "dispatch: K=128 -> KS=2");
}
}  // namespace

int main() {
    test_dispatch_ks();
    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
