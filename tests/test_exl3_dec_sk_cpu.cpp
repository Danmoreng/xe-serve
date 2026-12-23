// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU checks of the Split-K EXL3 dense decode planner (src/exl3_dense_dec_sk.hpp):
//   1. the split of the projection shapes measured on B70 (64 work-group slots; tests/test_exl3_dec_sk_gpu.cpp),
//   2. every K lane of every split owns at least one 128-row block,
//   3. the partial scratch allocated at load covers every (N, K) at M = 16, for B70 and the 20-core bmg_g21 SKUs,
//   4. full grids stay single-pass.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_exl3_dec_sk_cpu.cpp -o test_exl3_dec_sk_cpu

#include "../src/exl3_dense_dec_sk.hpp"

#include <cstdio>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

int main() {
    struct Case { int N, K, sk; const char* tag; };
    const Case b70[] = {
        {512, 2048, 4, "qwen4 k/v_proj, shared gate/up (16 K blocks cap the split)"},
        {640, 2048, 4, "qwen4 index_qk_proj"},
        {1152, 1152, 2, "qwen4 vision attention (9 K blocks)"},
        {2048, 512, 1, "qwen4 shared down_proj (4 K blocks)"},
        {2048, 4096, 8, "qwen4 o_proj / out_proj"},
        {4096, 2048, 1, "qwen4 in_proj_z: half-full grid, short K"},
        {8192, 2048, 1, "qwen4 q_proj / in_proj_qkv: full grid"},
        {10240, 2560, 1, "qwen3.8 180B in_proj_qkv: full grid"},
        {6144, 2560, 1, "qwen3.8 180B in_proj_z: half-full grid, short K"},
        {2560, 6144, 8, "qwen3.8 180B o_proj / out_proj"},
        {512, 2560, 4, "qwen3.8 180B k/v_proj (20 K blocks cap split)"},
        {640, 2560, 4, "qwen3.8 180B index_qk / shared gate,up"},
        {2560, 640, 1, "qwen3.8 180B shared down_proj (5 K blocks)"},
        {512, 5120, 8, "dsv41 wkv, compressor wkv / wgate"},
        {1024, 4096, 8, "dsv41 wo_a slice"},
        {1280, 5120, 8, "dsv41 wq_a"},
        {2304, 5120, 8, "dsv41 shared w1 / w3"},
        {4096, 1280, 1, "dsv41 indexer wq_b: half-full grid, short K"},
        {5120, 8192, 8, "dsv41 wo_b: half-full grid, long K"},
        {5120, 2304, 1, "dsv41 shared w2: half-full grid, short K"},
        {1024, 3840, 4, "gemma4-12b k/v (30 K blocks)"},
    };
    for (const Case& c : b70) {
        const int sk = exl3_dec_sk_split(c.N, c.K, 64);
        CHECK(sk == c.sk, "%s N=%d K=%d: sk=%d, expected %d", c.tag, c.N, c.K, sk, c.sk);
    }
    for (const int target : {16, 24, 40, 64}) {   // LNL (8 Xe), PTL (12 Xe), B580 / B60 (20 Xe), B70 (32 Xe)
        int bad_lane = 0, bad_bytes = 0, bad_full = 0;
        for (int N = 128; N <= 4 * target * 128; N += 128) {
            for (int K = 128; K <= 16384; K += 128) {
                const int sk = exl3_dec_sk_split(N, K, target);
                bad_lane += sk > 1 && 4 * sk > K / 128;
                bad_bytes += exl3_dec_sk_part_bytes(sk, 16, N) > exl3_dec_sk_max_part_bytes(target) && sk > 1;
                bad_full += (N + 127) / 128 >= target && sk != 1;
                bad_lane += sk != 1 && sk != 2 && sk != 4 && sk != 8;
            }
        }
        CHECK(bad_lane == 0, "target=%d: %d splits leave a K lane without a block or are not 2/4/8", target, bad_lane);
        CHECK(bad_bytes == 0, "target=%d: %d shapes overflow the partial scratch", target, bad_bytes);
        CHECK(bad_full == 0, "target=%d: %d full grids were split", target, bad_full);
    }
    // 8-12 Xe-core iGPU UMA heuristic: smallest power-of-two split that fills target_wgs instead of blind 8x.
    const Case igpu_ptl[] = {
        {2048, 4096, 2, "PTL qwen4 o_proj / out_proj (16*2=32 >= 24)"},
        {1024, 4096, 4, "PTL k/v_proj long-K (8*4=32 >= 24)"},
        {512,  5120, 8, "PTL narrow long-K (4*8=32 >= 24)"},
        {512,  2048, 4, "PTL qwen4 k/v_proj (16 K blocks cap split)"},
    };
    for (const Case& c : igpu_ptl) {
        const int sk = exl3_dec_sk_split(c.N, c.K, 24);
        CHECK(sk == c.sk, "%s N=%d K=%d: sk=%d, expected %d", c.tag, c.N, c.K, sk, c.sk);
    }
    const Case igpu_lnl[] = {
        {2048, 4096, 1, "LNL qwen4 o_proj / out_proj (16 tiles fill wave)"},
        {1024, 4096, 2, "LNL k/v_proj long-K (8*2=16 >= 16)"},
        {512,  5120, 4, "LNL narrow long-K (4*4=16 >= 16)"},
        {512,  2048, 4, "LNL qwen4 k/v_proj (4*4=16 >= 16)"},
    };
    for (const Case& c : igpu_lnl) {
        const int sk = exl3_dec_sk_split(c.N, c.K, 16);
        CHECK(sk == c.sk, "%s N=%d K=%d: sk=%d, expected %d", c.tag, c.N, c.K, sk, c.sk);
    }
    // Paired b10 decode: two-slice work-groups only where the four-slice grid leaves a partial last wave.
    CHECK(exl3_pair_ks2_fits(8192 + 4096, 64), "B70 qkv + z: 96 tiles run as one two-slice wave");
    CHECK(!exl3_pair_ks2_fits(8192, 64), "B70: 64 tiles already fill one four-slice wave");
    CHECK(!exl3_pair_ks2_fits(16384, 64), "B70: 128 tiles fill two four-slice waves");
    CHECK(!exl3_pair_ks2_fits(8192 + 4096, 40), "B60: 96 tiles overflow one two-slice wave");
    // Multi-WG rot_asum partition counts (independent of M, bounded by [1, min(K/128, 64)]).
    CHECK(exl3_rot_asum_n_part(2560) == 20, "K=2560 n_part=%d expected 20", exl3_rot_asum_n_part(2560));
    CHECK(exl3_rot_asum_n_part(3072) == 24, "K=3072 n_part=%d expected 24", exl3_rot_asum_n_part(3072));
    CHECK(exl3_rot_asum_n_part(6144) == 48, "K=6144 n_part=%d expected 48", exl3_rot_asum_n_part(6144));
    CHECK(exl3_rot_asum_n_part(8192) == 48, "K=8192 n_part=%d expected 48", exl3_rot_asum_n_part(8192));
    CHECK(exl3_rot_asum_n_part(128)  == 1,  "K=128 n_part=%d expected 1", exl3_rot_asum_n_part(128));
    // Paired Split-K shared-expert planner (exl3_sh_b8_sk): 180B TP=2 shards (N=256/384, K=2560) pick SK=5;
    // 1x GPU full I_sh=640 picks SK=5 on B70 (64) and SK=4 on B60/B580 (40).
    CHECK(exl3_sh_b8_sk(256, 2560, 64) == 5, "TP=2 shared N=256 K=2560 B70: sk=%d expected 5", exl3_sh_b8_sk(256, 2560, 64));
    CHECK(exl3_sh_b8_sk(384, 2560, 64) == 5, "TP=2 shared N=384 K=2560 B70: sk=%d expected 5", exl3_sh_b8_sk(384, 2560, 64));
    CHECK(exl3_sh_b8_sk(640, 2560, 64) == 5, "1x shared N=640 K=2560 B70: sk=%d expected 5", exl3_sh_b8_sk(640, 2560, 64));
    CHECK(exl3_sh_b8_sk(256, 2560, 40) == 5, "TP=2 shared N=256 K=2560 B60: sk=%d expected 5", exl3_sh_b8_sk(256, 2560, 40));
    CHECK(exl3_sh_b8_sk(384, 2560, 40) == 5, "TP=2 shared N=384 K=2560 B60: sk=%d expected 5", exl3_sh_b8_sk(384, 2560, 40));
    CHECK(exl3_sh_b8_sk(640, 2560, 40) == 4, "1x shared N=640 K=2560 B60: sk=%d expected 4", exl3_sh_b8_sk(640, 2560, 40));
    CHECK(exl3_sh_b8_sk(2048, 2560, 64) == 0, "wide pair N=2048 should not split: sk=%d", exl3_sh_b8_sk(2048, 2560, 64));
    CHECK(exl3_sh_b8_sk(256, 512, 64) == 0, "short K=512 should not split: sk=%d", exl3_sh_b8_sk(256, 512, 64));
    std::printf("test_exl3_dec_sk_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
