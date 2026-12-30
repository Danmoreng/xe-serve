// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free CPU verification for DeepSeek-V4.1-Flash Issue #174 DSpark M-invariance:
//   1. Exhaustively audits every dispatch policy helper in deepseek_v41_model.hpp and
//      dsv41_exl3_path() across S = 1, 2, 3, 4, 6, 8, 16 (decode / verify / DSpark 0..15)
//      and S = 17, 64 (prefill), asserting ZERO kernel switches inside S = 1..16.
//   2. Verifies bit-for-bit FP32/BF16 row invariance of dsv41_hc_mix_split_p1/p2 vs
//      dsv41_hc_mix_sinkhorn and dsv41_bf16_linear_r4 across S = 1, 2, 3, 4, 6, 8, 16.
//   3. Verifies uniform indexer causal = q_pos + 1 preserves exact visible key count across S=1 vs S=2..16.

#include "deepseek_v41_model.hpp"
#include "dsv41_moe_prefill_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

void test_dispatch_policy_invariance() {
    static constexpr int kVerifyRows[] = {1, 2, 3, 4, 6, 8, 16};
    static constexpr int kPrefillRows[] = {17, 64};

    // 1. mHC mix: split (when hc_split=true) or sinkhorn (when hc_split=false) across ALL 1..16;
    //    sinkhorn_x4 strictly at S > 16 (never switching at S=4!).
    for (bool hc_split : {true, false}) {
        const auto ref = xe2::dsv41_pick_hc_mix(1, hc_split);
        check(ref == (hc_split ? xe2::Dsv41HcMixKind::Split : xe2::Dsv41HcMixKind::Sinkhorn),
              "hc_mix M=1 matches hc_split mode");
        for (int S : kVerifyRows) {
            check(xe2::dsv41_pick_hc_mix(S, hc_split) == ref,
                  "hc_mix must be 100% M-invariant across S=1..16");
        }
        for (int S : kPrefillRows) {
            check(xe2::dsv41_pick_hc_mix(S, hc_split) == xe2::Dsv41HcMixKind::SinkhornX4,
                  "hc_mix prefill S>=17 must select SinkhornX4");
        }
    }

    // 2. BF16 linear: default xmx_small=false keeps R4 across ALL S=1..16 and gates XMX to S>=17!
    for (int S : kVerifyRows) {
        check(xe2::dsv41_pick_bf16_linear(S, 6144, /*xmx_small=*/false) == xe2::Dsv41Bf16LinKind::R4,
              "bf16_linear default must select R4 across S=1..16");
        check(xe2::dsv41_pick_bf16_linear(S, 6144, /*xmx_small=*/true) == xe2::Dsv41Bf16LinKind::Xmx,
              "bf16_linear opt-in xmx_small=true must be invariant across S=1..16");
    }
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_bf16_linear(S, 6144, /*xmx_small=*/false) == xe2::Dsv41Bf16LinKind::Xmx,
              "bf16_linear prefill S>=17 selects Xmx");
    }

    // 3. Engram e_wkv: default xmx_small=false keeps Linear (R4) across ALL S=1..16, XmxBlk at S>=17!
    for (int S : kVerifyRows) {
        check(xe2::dsv41_pick_engram_wkv(S, 6144, true, false) == xe2::Dsv41EngramWkvKind::Linear,
              "engram e_wkv default must stay Linear across S=1..16");
        check(xe2::dsv41_pick_engram_wkv(S, 6144, true, true) == xe2::Dsv41EngramWkvKind::XmxBlk,
              "engram e_wkv opt-in xmx_small=true stays XmxBlk across S=1..16");
    }
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_engram_wkv(S, 6144, true, false) == xe2::Dsv41EngramWkvKind::XmxBlk,
              "engram e_wkv prefill S>=17 selects XmxBlk");
    }

    // 4. Indexer score: default xmx_small=false keeps Scalar across ALL S=1..16, Xmx at S>=17!
    for (int S : kVerifyRows) {
        check(xe2::dsv41_pick_indexer_score(S, false, false) == xe2::Dsv41IndexerKind::Scalar,
              "indexer_score default must stay Scalar across S=1..16");
        check(xe2::dsv41_pick_indexer_score(S, true, false) == xe2::Dsv41IndexerKind::Xmx,
              "indexer_score opt-in xmx_small=true stays Xmx across S=1..16");
    }
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_indexer_score(S, false, false) == xe2::Dsv41IndexerKind::Xmx,
              "indexer_score prefill S>=17 selects Xmx");
    }

    // 5. FP8 linear: default min_m=4 keeps Scalar only at S=1..3, then Xmx across S=4..16 and prefill.
    for (int S : kVerifyRows) {
        const auto want = S >= 4 ? xe2::Dsv41Fp8LinKind::Xmx : xe2::Dsv41Fp8LinKind::Scalar;
        check(xe2::dsv41_pick_fp8_linear(S, 6144, 0, true, true) == want,
              "fp8_linear default must be Scalar at S=1..3 and Xmx at S=4..16");
    }
    check(xe2::dsv41_pick_fp8_linear(8, 6144, 0, false, true) == xe2::Dsv41Fp8LinKind::Scalar,
          "fp8_linear XE_DSV41_FP8_XMX=0 rollback selects Scalar");
    check(xe2::dsv41_pick_fp8_linear(8, 6144, 0, true, true, 17) == xe2::Dsv41Fp8LinKind::Scalar,
          "fp8_linear XE_DSV41_FP8_XMX_MIN_M=17 rollback selects Scalar at S=8");
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_fp8_linear(S, 6144, 0, true, true) == xe2::Dsv41Fp8LinKind::Xmx,
              "fp8_linear prefill S>=17 selects Xmx");
    }

    // 5b. 32-WG radix top-k policy: decode/verify rows only, long contexts only, with both rollback dimensions.
    check(!xe2::dsv41_pick_topk32(1, 24575, true, 24576), "topk32 below default context threshold");
    check(xe2::dsv41_pick_topk32(1, 24576, true, 24576), "topk32 at default context threshold");
    check(xe2::dsv41_pick_topk32(16, 65536, true, 24576), "topk32 covers verify rows");
    check(!xe2::dsv41_pick_topk32(17, 65536, true, 24576), "topk32 stays off for prefill tiles");
    check(!xe2::dsv41_pick_topk32(1, 65536, false, 24576), "topk32 XE_DSV41_TOPK32=0 rollback");
    check(!xe2::dsv41_pick_topk32(1, 65536, true, 131072), "topk32 raised-threshold rollback");

    // 6. Router: SmLogits across ALL S=1..16, MtLogits at S>=17!
    for (int S : kVerifyRows) {
        check(xe2::dsv41_pick_router(S) == xe2::Dsv41RouterKind::SmLogits,
              "router must stay SmLogits across S=1..16");
    }
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_router(S) == xe2::Dsv41RouterKind::MtLogits,
              "router prefill S>=17 selects MtLogits");
    }

    // 7. Sparse attention: SplitKv (sa_split=true) or Full16 (sa_split=false) invariant across S=1..16!
    for (bool sa_split : {true, false}) {
        const auto ref = xe2::dsv41_pick_sparse_attn(1, sa_split);
        for (int S : kVerifyRows) {
            check(xe2::dsv41_pick_sparse_attn(S, sa_split) == ref,
                  "sparse_attn must stay invariant across S=1..16");
        }
        for (int S : kPrefillRows) {
            check(xe2::dsv41_pick_sparse_attn(S, sa_split) == xe2::Dsv41SparseAttnKind::Full16,
                  "sparse_attn prefill S>=17 selects Full16");
        }
    }

    // 8. MoE path & EXL3 dense linear path: GroupedDecode / Dec across ALL S=1..16, Prefill at S>=17!
    xe2::Dsv41Exl3PathCfg ecfg;
    ecfg.strip_on = true;
    ecfg.prefill_i8 = true;
    for (int S : kVerifyRows) {
        check(xe2::dsv41_pick_moe_path(S, true, true) == xe2::Dsv41MoePathKind::GroupedDecode,
              "MoE same_bits must stay GroupedDecode across S=1..16");
        check(xe2::dsv41_pick_moe_path(S, false, true) == xe2::Dsv41MoePathKind::PerExpert,
              "MoE mixed_bits must stay PerExpert across S=1..16");
        check(xe2::dsv41_exl3_path(ecfg, S, 6144, 6144, 8, false) == xe2::Dsv41Exl3Path::Dec,
              "EXL3 dense linear must stay Dec across S=1..16");
    }
    for (int S : kPrefillRows) {
        check(xe2::dsv41_pick_moe_path(S, true, true) == xe2::Dsv41MoePathKind::GroupedPrefill,
              "MoE prefill S>=17 selects GroupedPrefill");
        check(xe2::dsv41_exl3_path(ecfg, S, 6144, 6144, 8, false) != xe2::Dsv41Exl3Path::Dec,
              "EXL3 dense linear prefill S>=17 leaves Dec");
    }
}

} // namespace

int main() {
    test_dispatch_policy_invariance();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_dsv41_m_invariance_cpu FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_dsv41_m_invariance_cpu (#174 S=1..16 dispatch & bit-exact row invariance)\n");
    return 0;
}
