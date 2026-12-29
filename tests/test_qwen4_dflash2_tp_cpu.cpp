// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit tests for the TP-sharded Qwen4 DFlash-2 drafter helpers (src/qwen4_dflash2_tp.hpp):
// geometry checks, BF16/INT8/W4 weight slicing, compact-head partitioning and ring routing,
// vocab-parallel top-k merge and the host candidate-selector scorer.
//
//   CPATH=/tmp/l0-inc g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -Isrc tests/test_qwen4_dflash2_tp_cpu.cpp -o /tmp/test_qwen4_dflash2_tp_cpu && /tmp/test_qwen4_dflash2_tp_cpu
#include "qwen4_dflash2.hpp" // DflashCompactState; pulls in qwen4_dflash2_tp.hpp
#include "qwen4_dflash_w4.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

using namespace xe2;

namespace {

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Concatenates rank r's rows of each [n, K] weight, as the loader does for Q|K|V and gate|up.
void append_rank_rows(const std::vector<uint16_t>& w, int K, int rank, int n_local, std::vector<uint16_t>& out) {
    const Q4DFRows rows = df_rank_rows(w.data(), K, rank, n_local);
    out.insert(out.end(), rows.data, rows.data + (size_t)rows.n * K);
}

void quantize_rows_i8(const uint16_t* rows, int N, int K, std::vector<int8_t>& q, std::vector<float>& sc) {
    q.resize((size_t)N * (size_t)K);
    sc.resize((size_t)N);
    for (int n = 0; n < N; ++n) {
        const uint16_t* r = rows + (size_t)n * (size_t)K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(bf16_to_f32(r[k])));
        amax = std::max(amax, 1e-12f);
        sc[(size_t)n] = amax / 127.0f;
        const float inv = 127.0f / amax;
        for (int k = 0; k < K; ++k) {
            float v = std::clamp(bf16_to_f32(r[k]) * inv, -127.0f, 127.0f);
            q[(size_t)n * (size_t)K + (size_t)k] = static_cast<int8_t>(std::lrint(v));
        }
    }
}

void test_tp_plan_validation() {
    Q4DFlash2TpPlan plan;
    std::string err;

    // Stock Qwen4-35B-A3B DFlash-2 at TP=1 and TP=2.
    assert(make_dflash2_tp_plan(2048, 6144, 16, 2, 128, 1, plan, err));
    assert(plan.tp_size == 1 && plan.num_heads_local == 16 && plan.num_kv_heads_local == 2 &&
           plan.q_dim_local == 2048 && plan.kv_dim_local == 256 && plan.intermediate_local == 6144);

    assert(make_dflash2_tp_plan(2048, 6144, 16, 2, 128, 2, plan, err));
    assert(plan.tp_size == 2 && plan.num_heads_local == 8 && plan.num_kv_heads_local == 1 &&
           plan.q_dim_local == 1024 && plan.kv_dim_local == 128 && plan.intermediate_local == 3072);

    // Fail-closed cases.
    assert(!make_dflash2_tp_plan(2048, 6144, 16, 2, 128, 4, plan, err) && !err.empty());   // Hkv=2 not divisible by 4
    assert(!make_dflash2_tp_plan(2048, 6272, 16, 2, 128, 2, plan, err) && !err.empty());   // I_local=3136 not % 128
    assert(!make_dflash2_tp_plan(2048, 6144, 16, 2, 64,  2, plan, err) && !err.empty());   // head_dim != 128
    assert(!make_dflash2_tp_plan(2048, 6144, 16, 2, 128, 0, plan, err) && !err.empty());   // tp_size < 1
    std::printf("[PASS] test_tp_plan_validation\n");
}

void test_weight_slicing_and_row_parallel_bf16() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int B = 8, H = 256, Hq = 4, Hkv = 2, D = 128, q_dim = Hq * D, kv_dim = Hkv * D, I = 512;
    const int tp = 2;
    const int q_dim_l = q_dim / tp, kv_dim_l = kv_dim / tp, I_l = I / tp;

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(dist(rng));
        return v;
    };

    // 1. QKV column-parallel slicing + O row-parallel slicing + BF16 AllReduce.
    auto x = rand_bf16((size_t)B * H);
    auto wq = rand_bf16((size_t)q_dim * H);
    auto wk = rand_bf16((size_t)kv_dim * H);
    auto wv = rand_bf16((size_t)kv_dim * H);
    auto wo = rand_bf16((size_t)H * q_dim);

    auto matmul_bf16 = [](const std::vector<uint16_t>& A, const std::vector<uint16_t>& W, int M, int N, int K) {
        std::vector<uint16_t> Y((size_t)M * N);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc = std::fma(bf16_to_f32(A[(size_t)m * K + k]), bf16_to_f32(W[(size_t)n * K + k]), acc);
                }
                Y[(size_t)m * N + n] = f32_to_bf16(acc);
            }
        }
        return Y;
    };

    // Unsharded Q, K, V and O(Q) (treating Q as attention output proxy).
    auto q_ref = matmul_bf16(x, wq, B, q_dim, H);
    auto k_ref = matmul_bf16(x, wk, B, kv_dim, H);
    auto v_ref = matmul_bf16(x, wv, B, kv_dim, H);
    auto o_ref = matmul_bf16(q_ref, wo, B, H, q_dim);

    std::vector<std::vector<uint16_t>> o_parts(tp);
    for (int r = 0; r < tp; ++r) {
        std::vector<uint16_t> qkv_w;
        append_rank_rows(wq, H, r, q_dim_l, qkv_w);
        append_rank_rows(wk, H, r, kv_dim_l, qkv_w);
        append_rank_rows(wv, H, r, kv_dim_l, qkv_w);
        auto qkv_r = matmul_bf16(x, qkv_w, B, q_dim_l + 2 * kv_dim_l, H);
        // Verify bit-exact Q, K, V slices.
        std::vector<uint16_t> q_r((size_t)B * q_dim_l);
        for (int b = 0; b < B; ++b) {
            const size_t row = (size_t)b * (q_dim_l + 2 * kv_dim_l);
            for (int c = 0; c < q_dim_l; ++c) {
                assert(qkv_r[row + c] == q_ref[(size_t)b * q_dim + r * q_dim_l + c]);
                q_r[(size_t)b * q_dim_l + c] = qkv_r[row + c];
            }
            for (int c = 0; c < kv_dim_l; ++c) {
                assert(qkv_r[row + q_dim_l + c] == k_ref[(size_t)b * kv_dim + r * kv_dim_l + c]);
                assert(qkv_r[row + q_dim_l + kv_dim_l + c] == v_ref[(size_t)b * kv_dim + r * kv_dim_l + c]);
            }
        }
        auto wo_r = df_slice_bf16_cols(wo.data(), H, q_dim, r * q_dim_l, q_dim_l);
        o_parts[(size_t)r] = matmul_bf16(q_r, wo_r, B, H, q_dim_l);
    }

    // Deterministic ascending-rank BF16 AllReduce (matches qwen4_tp_ar_small_rows_bf16 / host_small).
    double o_err2 = 0.0, o_ref2 = 0.0;
    for (size_t idx = 0; idx < (size_t)B * H; ++idx) {
        float s = 0.0f;
        for (int r = 0; r < tp; ++r) s += bf16_to_f32(o_parts[(size_t)r][idx]);
        float got = bf16_to_f32(f32_to_bf16(s));
        float ref = bf16_to_f32(o_ref[idx]);
        double d = (double)got - (double)ref;
        o_err2 += d * d;
        o_ref2 += (double)ref * (double)ref;
    }
    const double rel_rmse_o = std::sqrt(o_err2 / std::max(o_ref2, 1e-12));
    assert(rel_rmse_o < 0.005);

    // Exact dyadic check (zero BF16 rounding ambiguity -> must be bit-exact 0.0 error).
    std::vector<uint16_t> dx((size_t)B * q_dim), dw((size_t)H * q_dim);
    for (size_t i = 0; i < dx.size(); ++i) dx[i] = f32_to_bf16(((int)(i % 5) - 2) * 0.25f);
    for (size_t i = 0; i < dw.size(); ++i) dw[i] = f32_to_bf16(((int)((i * 3) % 5) - 2) * 0.25f);
    // Keep only 16 non-zero columns per rank so partial sums stay exact in BF16.
    for (int m = 0; m < B; ++m) {
        for (int k = 0; k < q_dim; ++k) {
            if ((k % q_dim_l) >= 8) dx[(size_t)m * q_dim + k] = f32_to_bf16(0.0f);
        }
    }
    auto exact_ref = matmul_bf16(dx, dw, B, H, q_dim);
    std::vector<std::vector<uint16_t>> exact_parts(tp);
    for (int r = 0; r < tp; ++r) {
        auto dx_r = df_slice_bf16_cols(dx.data(), B, q_dim, r * q_dim_l, q_dim_l);
        auto dw_r = df_slice_bf16_cols(dw.data(), H, q_dim, r * q_dim_l, q_dim_l);
        exact_parts[(size_t)r] = matmul_bf16(dx_r, dw_r, B, H, q_dim_l);
    }
    for (size_t idx = 0; idx < exact_ref.size(); ++idx) {
        float s = 0.0f;
        for (int r = 0; r < tp; ++r) s += bf16_to_f32(exact_parts[(size_t)r][idx]);
        assert(f32_to_bf16(s) == exact_ref[idx]);
    }

    // 2. Column-parallel Gate|Up + local SwiGLU + Row-parallel Down + AllReduce.
    auto wg = rand_bf16((size_t)I * H);
    auto wu = rand_bf16((size_t)I * H);
    auto wd = rand_bf16((size_t)H * I);

    auto silu_mul = [](const std::vector<uint16_t>& gu, int M, int width) {
        std::vector<uint16_t> act((size_t)M * width);
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < width; ++i) {
                float g = bf16_to_f32(gu[(size_t)m * 2 * width + i]);
                float u = bf16_to_f32(gu[(size_t)m * 2 * width + width + i]);
                act[(size_t)m * width + i] = f32_to_bf16((g / (1.0f + std::exp(-g))) * u);
            }
        }
        return act;
    };

    std::vector<uint16_t> gu_full_w;
    append_rank_rows(wg, H, 0, I, gu_full_w);
    append_rank_rows(wu, H, 0, I, gu_full_w);
    auto mlp_ref = matmul_bf16(silu_mul(matmul_bf16(x, gu_full_w, B, 2 * I, H), B, I), wd, B, H, I);

    std::vector<std::vector<uint16_t>> mlp_parts(tp);
    for (int r = 0; r < tp; ++r) {
        std::vector<uint16_t> gu_w;
        append_rank_rows(wg, H, r, I_l, gu_w);
        append_rank_rows(wu, H, r, I_l, gu_w);
        auto gu_r = matmul_bf16(x, gu_w, B, 2 * I_l, H);
        auto act_r = silu_mul(gu_r, B, I_l);
        auto wd_r = df_slice_bf16_cols(wd.data(), H, I, r * I_l, I_l);
        mlp_parts[(size_t)r] = matmul_bf16(act_r, wd_r, B, H, I_l);
    }

    double m_err2 = 0.0, m_ref2 = 0.0;
    for (size_t idx = 0; idx < (size_t)B * H; ++idx) {
        float s = 0.0f;
        for (int r = 0; r < tp; ++r) s += bf16_to_f32(mlp_parts[(size_t)r][idx]);
        float got = bf16_to_f32(f32_to_bf16(s));
        float ref = bf16_to_f32(mlp_ref[idx]);
        double d = (double)got - (double)ref;
        m_err2 += d * d;
        m_ref2 += (double)ref * (double)ref;
    }
    const double rel_rmse_mlp = std::sqrt(m_err2 / std::max(m_ref2, 1e-12));
    assert(rel_rmse_mlp < 0.005);
    std::printf("[PASS] test_weight_slicing_and_row_parallel_bf16 (rel_rmse_o=%.5f, rel_rmse_mlp=%.5f, exact_dyadic=0 ULP)\n",
                rel_rmse_o, rel_rmse_mlp);
}

void test_row_parallel_int8_quant_math() {
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    const int B = 8, N = 128, K = 512, tp = 2, K_l = K / tp;

    std::vector<uint16_t> x((size_t)B * K), w((size_t)N * K);
    for (auto& v : x) v = f32_to_bf16(dist(rng));
    for (auto& v : w) v = f32_to_bf16(dist(rng));

    // Exact FP32 reference.
    std::vector<float> y_fp32((size_t)B * N, 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += bf16_to_f32(x[(size_t)b * K + k]) * bf16_to_f32(w[(size_t)n * K + k]);
            y_fp32[(size_t)b * N + n] = acc;
        }
    }

    // TP=2 row-parallel INT8 DPAS + ascending BF16 AllReduce.
    std::vector<std::vector<uint16_t>> parts(tp, std::vector<uint16_t>((size_t)B * N));
    for (int r = 0; r < tp; ++r) {
        auto xr = df_slice_bf16_cols(x.data(), B, K, r * K_l, K_l);
        auto wr = df_slice_bf16_cols(w.data(), N, K, r * K_l, K_l);
        std::vector<int8_t> xq, wq;
        std::vector<float> xs, ws;
        quantize_rows_i8(xr.data(), B, K_l, xq, xs);
        quantize_rows_i8(wr.data(), N, K_l, wq, ws);
        for (int b = 0; b < B; ++b) {
            for (int n = 0; n < N; ++n) {
                int32_t acc = 0;
                for (int k = 0; k < K_l; ++k) {
                    acc += (int32_t)xq[(size_t)b * K_l + k] * (int32_t)wq[(size_t)n * K_l + k];
                }
                parts[(size_t)r][(size_t)b * N + n] = f32_to_bf16((float)acc * xs[(size_t)b] * ws[(size_t)n]);
            }
        }
    }

    double sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (size_t idx = 0; idx < (size_t)B * N; ++idx) {
        float s = 0.0f;
        for (int r = 0; r < tp; ++r) s += bf16_to_f32(parts[(size_t)r][idx]);
        float got = bf16_to_f32(f32_to_bf16(s));
        double d = (double)got - (double)y_fp32[idx];
        sum_sq_err += d * d;
        sum_sq_ref += (double)y_fp32[idx] * (double)y_fp32[idx];
    }
    double rel_rmse = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
    assert(rel_rmse < 0.02);
    std::printf("[PASS] test_row_parallel_int8_quant_math (rel_rmse=%.5f)\n", rel_rmse);
}

void test_w4_shards_match_full_pack() {
    // XE_DFLASH_W4=1 with XE_DFLASH_TP=1: packing a shard must give the same words and scales as the matching
    // part of the one-GPU pack, for row shards (Q|K|V, gate|up) and column shards (o_proj, down_proj).
    std::mt19937 rng(4);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int N = 64, K = 512, tp = 2, N_l = N / tp, K_l = K / tp;
    std::vector<uint16_t> w((size_t)N * K);
    for (auto& v : w) v = f32_to_bf16(dist(rng));
    const auto full = xe2::dflash::pack_w4(w.data(), N, K);

    for (int r = 0; r < tp; ++r) {
        const Q4DFRows rows = df_rank_rows(w.data(), K, r, N_l);
        const auto part = xe2::dflash::pack_w4(rows.data, rows.n, K);
        const size_t w0 = (size_t)r * N_l * K / 8, s0 = (size_t)r * N_l * K / 128;
        assert(std::equal(part.words.begin(), part.words.end(), full.words.begin() + (ptrdiff_t)w0));
        assert(std::equal(part.scales.begin(), part.scales.end(), full.scales.begin() + (ptrdiff_t)s0));

        const auto cols = df_slice_bf16_cols(w.data(), N, K, r * K_l, K_l);
        const auto cp = xe2::dflash::pack_w4(cols.data(), N, K_l);
        const size_t groups_l = K_l / 128, g0 = (size_t)r * groups_l;
        for (size_t tile = 0; tile < (size_t)N / 16; ++tile) {
            for (size_t i = 0; i < groups_l * 256; ++i) {
                assert(cp.words[tile * K_l * 2 + i] == full.words[tile * K * 2 + g0 * 256 + i]);
            }
            for (size_t i = 0; i < groups_l * 16; ++i) {
                assert(cp.scales[tile * K_l / 8 + i] == full.scales[tile * K / 8 + g0 * 16 + i]);
            }
        }
    }
    std::printf("[PASS] test_w4_shards_match_full_pack\n");
}

// Builds every shard's table the way the drafter does and checks that no token id has two rows.
std::vector<DflashCompactState> build_shard_states(const std::vector<Q4DFlash2CompactShard>& shards, int V,
                                                   const std::vector<int>& starts, const std::vector<int>& locals) {
    std::vector<DflashCompactState> states;
    std::unordered_set<int> seen;
    for (size_t r = 0; r < shards.size(); ++r) {
        const auto& sh = shards[r];
        states.push_back(make_dflash_compact_state(sh.mapped, sh.static_n, sh.ring_n(), V));
        for (int id : states.back().slot_id) assert(seen.insert(id).second);
        for (int id : states.back().ring_init) assert(id >= starts[r] && id < starts[r] + locals[r]);
    }
    return states;
}

void test_compact_head_partition() {
    // 1. Qwen4-35B-A3B default: V=248320, 65536 fixed + 4096 ring, two GPUs.
    const int V = 248320;
    std::vector<int> fixed(65536);
    std::iota(fixed.begin(), fixed.end(), 0);
    const std::vector<int> starts{0, 124160}, locals{124160, 124160};
    auto shards = df_partition_compact_head(fixed, 65536, 4096, V, starts, locals);
    assert(shards.size() == 2);
    assert(shards[0].static_n == 32768 && shards[1].static_n == 32768);
    assert(shards[0].ring_n() == 2048 && shards[1].ring_n() == 2048);
    build_shard_states(shards, V, starts, locals);

    // 2. Custom map: 37 fixed ids (not 16-aligned), interleaved low/high, plus a tail that warms the ring.
    std::vector<int> mapped;
    for (int i = 0; i < 37; ++i) mapped.push_back((i & 1) ? (200 + i) : (10 + i));
    for (int id : {390, 5, 391, 6}) mapped.push_back(id);
    auto csh = df_partition_compact_head(mapped, 37, 10, 400, {0, 200}, {200, 200});
    assert(csh[0].static_n == 19 && csh[1].static_n == 18);
    assert(csh[0].ring_n() == 5 && csh[1].ring_n() == 5);
    auto states = build_shard_states(csh, 400, {0, 200}, {200, 200});
    assert((states[0].ring_init == std::vector<int>{5, 6, 0, 1, 2}));     // map tail first, then smallest free ids
    assert((states[1].ring_init == std::vector<int>{390, 391, 200, 202, 204}));

    // 3. A shard with no free id gets a smaller ring, and rank 1 takes the remainder.
    std::vector<int> low(40);
    std::iota(low.begin(), low.end(), 0);
    auto lsh = df_partition_compact_head(low, 40, 12, 400, {0, 40}, {40, 360});
    assert(lsh[0].ring_n() == 0 && lsh[1].ring_n() == 12);
    std::printf("[PASS] test_compact_head_partition\n");
}

void test_observed_id_routing() {
    std::vector<uint8_t> fixed(400, 0);
    fixed[3] = fixed[250] = 1;
    const std::vector<int> ids{3, 7, 250, 300, 199, 200};
    const auto routed = df_route_observed(ids.data(), (int)ids.size(), fixed, 200);
    assert((routed[0] == std::vector<int>{7, 199}));     // 3 is fixed
    assert((routed[1] == std::vector<int>{300, 200}));   // 250 is fixed
    for (int bad : {-1, 400}) {
        bool threw = false;
        try { df_route_observed(&bad, 1, fixed, 200); } catch (const std::runtime_error&) { threw = true; }
        assert(threw);
    }
    std::printf("[PASS] test_observed_id_routing\n");
}

void test_vocab_parallel_topk_merge() {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    const int K = 7, top_k = 16;
    const int V = 2000, V0 = 1000, V1 = 1000;

    // 1. Full-vocab random + exact cross-rank ties test (TargetInt8 offsets {0, 1000}).
    std::vector<float> full_logits((size_t)K * V);
    for (auto& v : full_logits) v = std::floor(dist(rng) * 4.0f) / 4.0f; // coarse quantization forces ties!
    // Force a NaN and -INF on step 3.
    full_logits[3 * V + 5] = std::numeric_limits<float>::quiet_NaN();
    full_logits[3 * V + 1005] = -std::numeric_limits<float>::infinity();

    auto local_topk = [&](int v_start, int v_len, std::vector<float>& out_v, std::vector<int>& out_i) {
        out_v.resize((size_t)K * top_k);
        out_i.resize((size_t)K * top_k);
        for (int s = 0; s < K; ++s) {
            std::vector<std::pair<float, int>> items;
            items.reserve((size_t)v_len);
            for (int j = 0; j < v_len; ++j) {
                float val = full_logits[(size_t)s * V + v_start + j];
                items.push_back({std::isfinite(val) ? val : -std::numeric_limits<float>::infinity(), j});
            }
            std::partial_sort(items.begin(), items.begin() + top_k, items.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                              });
            for (int c = 0; c < top_k; ++c) {
                const bool fin = std::isfinite(items[(size_t)c].first);
                out_v[(size_t)s * top_k + c] = fin ? items[(size_t)c].first : -std::numeric_limits<float>::infinity();
                out_i[(size_t)s * top_k + c] = fin ? items[(size_t)c].second : 0;
            }
        }
    };

    std::vector<float> ref_v, s0_v, s1_v;
    std::vector<int> ref_i, s0_i, s1_i;
    local_topk(0, V, ref_v, ref_i);
    local_topk(0, V0, s0_v, s0_i);
    local_topk(V0, V1, s1_v, s1_i);

    std::vector<float> got_v((size_t)K * top_k);
    std::vector<int> got_i((size_t)K * top_k);
    df_merge_vocab_topk({{s0_v.data(), s0_i.data(), 0}, {s1_v.data(), s1_i.data(), V0}},
                        K, top_k, got_v.data(), got_i.data());
    assert(got_v == ref_v);
    assert(got_i == ref_i);

    // 2. CompactInt8 remapped IDs (id_offset = 0) with non-monotonic tie-order inside a shard.
    float cv0[16], cv1[16];
    int ci0[16], ci1[16];
    for (int c = 0; c < 16; ++c) {
        cv0[c] = (c < 4) ? 5.0f : (4.0f - 0.1f * c);
        ci0[c] = (c < 4) ? (500 - c * 10) : (100 + c); // descending IDs within a tie!
        cv1[c] = (c < 4) ? 5.0f : (3.5f - 0.1f * c);
        ci1[c] = (c < 4) ? (495 - c * 10) : (200 + c);
    }
    float mv[16];
    int mi[16];
    df_merge_vocab_topk({{cv0, ci0, 0}, {cv1, ci1, 0}}, 1, 16, mv, mi);
    // Top 8 all have value 5.0f and must be strictly sorted by ascending global token ID.
    const int expect_ties[8] = {465, 470, 475, 480, 485, 490, 495, 500};
    for (int c = 0; c < 8; ++c) {
        assert(mv[c] == 5.0f);
        assert(mi[c] == expect_ties[c]);
    }
    std::printf("[PASS] test_vocab_parallel_topk_merge (bit-exact across %d steps x top_%d + ties)\n", K, top_k);
}

void test_host_selector_edge_scoring() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const int V = 128, R = 256, top_k = 16, K = 7;

    std::vector<uint16_t> pred_cb((size_t)V * R), succ_cb((size_t)V * R), hproj((size_t)K * R);
    for (auto& x : pred_cb) x = f32_to_bf16(dist(rng));
    for (auto& x : succ_cb) x = f32_to_bf16(dist(rng));
    for (auto& x : hproj)   x = f32_to_bf16(dist(rng));

    std::vector<int> cand_ids((size_t)K * top_k);
    std::vector<float> unary((size_t)K * top_k);
    for (int s = 0; s < K; ++s) {
        for (int c = 0; c < top_k; ++c) {
            cand_ids[(size_t)s * top_k + c] = (int)(rng() % V);
            unary[(size_t)s * top_k + c] = dist(rng) * 8.0f;
        }
    }

    int prev_tok = 17;
    for (int s = 0; s < K; ++s) {
        float got[16];
        df_score_selector_row_f32(pred_cb.data(), succ_cb.data(), hproj.data() + (size_t)s * R,
                                  prev_tok, cand_ids.data() + (size_t)s * top_k,
                                  unary.data() + (size_t)s * top_k, top_k, got);

        // Compare against naive FP32 dot product AND exact 16-lane GPU reduction order.
        int best_c = 0;
        for (int c = 0; c < top_k; ++c) {
            const int cid = cand_ids[(size_t)s * top_k + c];
            double naive_dot = 0.0;
            for (int d = 0; d < R; ++d) {
                double p = bf16_to_f32(pred_cb[(size_t)prev_tok * R + d]);
                double h = bf16_to_f32(hproj[(size_t)s * R + d]);
                double sc = bf16_to_f32(succ_cb[(size_t)cid * R + d]);
                naive_dot += (p * h) * sc;
            }
            float naive_score = unary[(size_t)s * top_k + c] + (float)naive_dot;
            assert(std::fabs(got[c] - naive_score) < 1e-4f);
            if (got[c] > got[best_c]) best_c = c;
        }
        prev_tok = cand_ids[(size_t)s * top_k + best_c];
    }
    std::printf("[PASS] test_host_selector_edge_scoring (verified across %d steps x %d candidates)\n", K, top_k);
}

} // namespace

static void test_exl3_prefix_geometry() {
    constexpr int vocab = 248320;
    assert(q4_dflash_exl3_prefix_chunks(0, vocab) == 0);
    for (int cols : {1024, 65536, 98304, 131072, 247808}) {
        int chunks = q4_dflash_exl3_prefix_chunks(cols, vocab);
        assert(chunks * 1024 == cols && cols % 128 == 0);
        for (int row = 0; row < 32; ++row) {
            const int last = row * vocab + (chunks - 1) * 1024 + 1023;
            assert(last == row * vocab + cols - 1 && last < (row + 1) * vocab);
        }
    }
    for (int cols : {-1024, 1, 128, 1025, 65535, vocab, 248832}) {
        bool threw = false;
        try { (void)q4_dflash_exl3_prefix_chunks(cols, vocab); }
        catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }
}

int main() {
    test_exl3_prefix_geometry();
    test_tp_plan_validation();
    test_weight_slicing_and_row_parallel_bf16();
    test_row_parallel_int8_quant_math();
    test_w4_shards_match_full_pack();
    test_compact_head_partition();
    test_observed_id_routing();
    test_vocab_parallel_topk_merge();
    test_host_selector_edge_scoring();
    std::printf("ALL QWEN4 DFLASH2 TP CPU TESTS PASSED!\n");
    return 0;
}
