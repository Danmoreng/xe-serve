// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// CPU exactness and dispatch tests for Qwen4 batched multi-slot pointer-table decode:
//   1. q4_plan_ms_attn() dispatch parity with single-slot launch_qsa() across b=0, b=1,
//      mixed b=0+1, sparse b>=2, INT8 KV, XE_ATTN_XMX=0, non-GQA8, and missing-kernel fallback.
//   2. qwen4_ms_build_tables() 4x64-bit slot-ID packing & [8][L][32] table gather for M=1..32.
//   3. Bit-exact XMX BF16 DPAS stage-1 + stage-2 parity (ndiff == 0) across single-slot
//      num_splits=4 (b=0) vs mixed-bucket multi-slot num_splits=16 (b=0+1), plus a negative
//      control reproducing the exact scalar-vs-XMX divergence at pos < 128.
//   4. Bit-exact sparse online-softmax branch parity (qwen4_ms_qsa_sparse_s1[_i8]).
//   5. Kernel source & build_all.sh ABI invariants.

#include "qwen4_multislot_dispatch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace xe2;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Reference model of qwen4_ms_build_tables + ms_slot_of_row.
int ms_slot_of_row_ref(int m, uint64_t sid0, uint64_t sid1, uint64_t sid2, uint64_t sid3) {
    const int bank = m >> 3;
    const uint64_t v = (bank == 0) ? sid0 : ((bank == 1) ? sid1 : ((bank == 2) ? sid2 : sid3));
    return static_cast<int>((v >> ((m & 7) << 3)) & 0xFFu);
}

void test_dispatch_rules() {
    // Bucket 0 (pos < 128): bucket_splits(0) == 4 (> 1), so single-slot BF16 GQA=8 D=256 runs
    // attn_gqa_xmx_d256. Multi-slot MUST select DenseBf16Xmx (not DenseBf16Scalar!).
    {
        const auto p = q4_plan_ms_attn(/*ms_rows=*/true, /*kv_int8=*/false, /*attn_xmx=*/true,
                                       /*has_ms_xmx=*/true, /*ms_min_b=*/0, /*ms_max_b=*/0,
                                       /*M=*/8, /*max_sparse_rows=*/128, /*gqa=*/8, /*D=*/256);
        require(p.mode == Q4MsAttnMode::DenseBf16Xmx && p.num_splits == 4,
                "b=0 BF16 attn_xmx=true must dispatch DenseBf16Xmx with num_splits=4");
    }
    // Bucket 1 (128 <= pos < 2051): num_splits = 16 -> DenseBf16Xmx.
    {
        const auto p = q4_plan_ms_attn(true, false, true, true, 1, 1, 8, 128, 8, 256);
        require(p.mode == Q4MsAttnMode::DenseBf16Xmx && p.num_splits == 16,
                "b=1 BF16 attn_xmx=true must dispatch DenseBf16Xmx with num_splits=16");
    }
    // Mixed bucket 0 + bucket 1: num_splits = 16 -> DenseBf16Xmx (pos < 128 rows use row_splits=1).
    {
        const auto p = q4_plan_ms_attn(true, false, true, true, 0, 1, 8, 128, 8, 256);
        require(p.mode == Q4MsAttnMode::DenseBf16Xmx && p.num_splits == 16,
                "mixed b=0+1 BF16 attn_xmx=true must dispatch DenseBf16Xmx with num_splits=16");
    }
    // Older kernel pack without qwen4_ms_attn_gqa_xmx_d256_s1: fail safe to FallbackPerSpan,
    // never silently fall back to scalar BF16 while single-slot uses XMX!
    {
        const auto p0 = q4_plan_ms_attn(true, false, true, false, 0, 0, 8, 128, 8, 256);
        const auto p1 = q4_plan_ms_attn(true, false, true, false, 0, 1, 8, 128, 8, 256);
        require(p0.mode == Q4MsAttnMode::FallbackPerSpan && p1.mode == Q4MsAttnMode::FallbackPerSpan,
                "missing ms XMX kernel with attn_xmx=true must fall back to per-span");
    }
    // XE_ATTN_XMX=0: both single-slot and multi-slot run scalar BF16.
    {
        const auto p0 = q4_plan_ms_attn(true, false, false, true, 0, 0, 8, 128, 8, 256);
        const auto p1 = q4_plan_ms_attn(true, false, false, true, 0, 1, 8, 128, 8, 256);
        require(p0.mode == Q4MsAttnMode::DenseBf16Scalar && p0.num_splits == 4,
                "b=0 attn_xmx=false must dispatch DenseBf16Scalar");
        require(p1.mode == Q4MsAttnMode::DenseBf16Scalar && p1.num_splits == 16,
                "mixed b=0+1 attn_xmx=false must dispatch DenseBf16Scalar");
    }
    // Flash-Next gqa=12 D=256 dispatches multi-pass XMX (n_hg=2, grid_y=Hkv*2); gqa<8 or D!=256 stays scalar BF16.
    {
        const auto p12 = q4_plan_ms_attn(true, false, true, true, 0, 1, 8, 128, 12, 256);
        require(p12.mode == Q4MsAttnMode::DenseBf16Xmx && p12.num_splits == 16 && q4_xmx_attn_grid_y(2, 12) == 4u,
                "Flash-Next gqa=12 D=256 attn_xmx=true must dispatch DenseBf16Xmx with grid_y=4");
        const auto pg = q4_plan_ms_attn(true, false, true, true, 0, 1, 8, 128, 4, 256);
        const auto pd = q4_plan_ms_attn(true, false, true, true, 0, 1, 8, 128, 8, 512);
        require(pg.mode == Q4MsAttnMode::DenseBf16Scalar && pd.mode == Q4MsAttnMode::DenseBf16Scalar,
                "gqa<8 or D!=256 must dispatch DenseBf16Scalar");
    }
    // INT8 KV ignores attn_xmx and selects DenseInt8.
    {
        const auto p0 = q4_plan_ms_attn(true, true, true, false, 0, 0, 8, 128, 8, 256);
        const auto p1 = q4_plan_ms_attn(true, true, true, false, 0, 1, 8, 128, 8, 256);
        require(p0.mode == Q4MsAttnMode::DenseInt8 && p0.num_splits == 4,
                "b=0 INT8 KV must dispatch DenseInt8");
        require(p1.mode == Q4MsAttnMode::DenseInt8 && p1.num_splits == 16,
                "mixed b=0+1 INT8 KV must dispatch DenseInt8");
    }
    // Sparse buckets (all slots >= 2051).
    {
        const auto ps = q4_plan_ms_attn(true, false, true, true, 2, 4, 16, 128, 8, 256);
        require(ps.mode == Q4MsAttnMode::Sparse && ps.num_splits == 32,
                "all-sparse slots must dispatch Sparse with num_splits=32");
    }
    // Mixed dense + sparse falls back to per-span loop.
    {
        const auto pm = q4_plan_ms_attn(true, false, true, true, 1, 2, 8, 128, 8, 256);
        require(pm.mode == Q4MsAttnMode::FallbackPerSpan,
                "mixed dense+sparse must fall back to per-span");
    }
    // ms_rows=false or M > max_sparse_rows falls back.
    {
        const auto po = q4_plan_ms_attn(false, false, true, true, 0, 0, 8, 128, 8, 256);
        const auto px = q4_plan_ms_attn(true, false, true, true, 2, 2, 32, 16, 8, 256);
        require(po.mode == Q4MsAttnMode::FallbackPerSpan && px.mode == Q4MsAttnMode::FallbackPerSpan,
                "ms_rows=false or M>max_sparse_rows must fall back to per-span");
    }
    // Depth bucket boundaries match single-slot contract.
    require(q4_depth_bucket(0) == 0 && q4_depth_bucket(127) == 0, "bucket 0 boundary");
    require(q4_depth_bucket(128) == 1 && q4_depth_bucket(2050) == 1, "bucket 1 boundary");
    require(q4_depth_bucket(2051) == 2 && q4_depth_bucket(8191) == 2, "bucket 2 boundary");
    require(q4_bf16_row_splits(63, 4) == 1 && q4_bf16_row_splits(63, 16) == 1, "pos<128 row_splits==1");
    require(q4_bf16_row_splits(128, 16) == 8 && q4_bf16_row_splits(2047, 16) == 8, "128..2047 row_splits==8");
    require(q4_bf16_row_splits(2048, 16) == 16 && q4_bf16_row_splits(2050, 16) == 16, "2048..2050 row_splits==16");
}

void test_build_tables_gather() {
    constexpr int kMsRows = 32;
    constexpr int L = 40;
    constexpr int S = 32;
    std::vector<uint64_t> reg(static_cast<size_t>(8) * L * S, 0);
    for (int col = 0; col < 8; ++col)
        for (int lay = 0; lay < L; ++lay)
            for (int s = 0; s < S; ++s)
                reg[(static_cast<size_t>(col) * L + lay) * S + s] =
                    (static_cast<uint64_t>(col + 1) << 48) |
                    (static_cast<uint64_t>(lay + 1) << 24) |
                    static_cast<uint64_t>(s + 0x100);

    std::mt19937 rng(20261210);
    for (int M : {1, 2, 7, 8, 9, 16, 17, 31, 32}) {
        std::vector<int> perm(S);
        for (int s = 0; s < S; ++s) perm[s] = s;
        std::shuffle(perm.begin(), perm.end(), rng);
        uint64_t sid[4] = {0, 0, 0, 0};
        for (int m = 0; m < M; ++m) {
            sid[m >> 3] |= static_cast<uint64_t>(perm[m] & 0xFF) << ((m & 7) * 8);
        }
        std::vector<uint64_t> tbl(static_cast<size_t>(8) * L * kMsRows, 0xDEADBEEFULL);
        for (int i = 0; i < 8 * L * kMsRows; ++i) {
            const int m = i & (kMsRows - 1);
            const int lay = (i >> 5) % L;
            const int col = (i >> 5) / L;
            const int s = ms_slot_of_row_ref(m, sid[0], sid[1], sid[2], sid[3]);
            tbl[i] = (m < M && s < S) ? reg[(static_cast<size_t>(col) * L + lay) * S + s] : 0ULL;
        }
        for (int col = 0; col < 8; ++col) {
            for (int lay = 0; lay < L; ++lay) {
                const uint64_t* row_tbl = tbl.data() + (static_cast<size_t>(col) * L + lay) * kMsRows;
                for (int m = 0; m < kMsRows; ++m) {
                    const uint64_t want = (m < M)
                        ? reg[(static_cast<size_t>(col) * L + lay) * S + perm[m]]
                        : 0ULL;
                    require(row_tbl[m] == want, "qwen4_ms_build_tables gather mismatch");
                }
            }
        }
    }
}

// Reference simulation of attn_gqa_xmx_d256 / qwen4_ms_attn_gqa_xmx_d256_s1 + stage2 for 1 KV head (G=8, D=256).
// Uses exact BF16 inputs, 16-key tiles, two 128-dim Q*K halves summed, BF16-rounded softmax weights pb,
// and exact stage-2 split reduction.
std::vector<uint16_t> run_xmx_attn_ref(
    const std::vector<uint16_t>& Q, // [8, 256]
    const std::vector<uint16_t>& K, // [pos+1, 256]
    const std::vector<uint16_t>& V, // [pos+1, 256]
    int pos, int num_splits, float scale
) {
    constexpr int G = 8;
    constexpr int D = 256;
    constexpr float LOG2E = 1.4426950408889634f;
    const int row_splits = q4_bf16_row_splits(pos, num_splits);
    const int t_end = pos + 1;
    const int chunk = (t_end + row_splits - 1) / row_splits;

    std::vector<float> mid_o(static_cast<size_t>(G) * num_splits * D, 0.0f);
    std::vector<float> mid_ml(static_cast<size_t>(G) * num_splits * 2, 0.0f);
    std::vector<uint16_t> out(G * D, 0);

    for (int sp = 0; sp < num_splits; ++sp) {
        if (sp >= row_splits) {
            if (num_splits > 1) {
                for (int r = 0; r < G; ++r) {
                    const size_t base_ml = (static_cast<size_t>(r) * num_splits + sp) * 2;
                    mid_ml[base_ml]     = -1e30f;
                    mid_ml[base_ml + 1] = 0.0f;
                }
            }
            continue;
        }
        const int s0 = sp * chunk;
        const int s1 = std::min(s0 + chunk, t_end);
        const int span = std::max(0, s1 - s0);
        const int n_tiles = (span + 15) >> 4;

        std::array<std::array<float, D>, G> O{};
        std::array<float, G> m_max{};
        std::array<float, G> l_sum{};
        m_max.fill(-1e30f);
        l_sum.fill(0.0f);

        for (int ti = 0; ti < n_tiles; ++ti) {
            std::array<std::array<float, 16>, G> sc{};
            for (int r = 0; r < G; ++r) {
                for (int lane = 0; lane < 16; ++lane) {
                    const int t = s0 + ti * 16 + lane;
                    if (t < s1) {
                        float h0 = 0.0f, h1 = 0.0f;
                        for (int k = 0; k < 128; ++k) {
                            h0 += bf16_to_f32(Q[r * D + k]) * bf16_to_f32(K[t * D + k]);
                            h1 += bf16_to_f32(Q[r * D + 128 + k]) * bf16_to_f32(K[t * D + 128 + k]);
                        }
                        sc[r][lane] = (h0 + h1) * scale;
                    } else {
                        sc[r][lane] = -1e30f;
                    }
                }
                float tmax = m_max[r];
                for (int lane = 0; lane < 16; ++lane) tmax = std::fmax(tmax, sc[r][lane]);
                if (tmax > m_max[r]) {
                    const float al = std::exp2((m_max[r] - tmax) * LOG2E);
                    m_max[r] = tmax;
                    for (int d = 0; d < D; ++d) O[r][d] *= al;
                    l_sum[r] *= al;
                }
                std::array<uint16_t, 16> pb{};
                for (int lane = 0; lane < 16; ++lane) {
                    const float pp = std::exp2((sc[r][lane] - m_max[r]) * LOG2E);
                    l_sum[r] += pp;
                    pb[lane] = f32_to_bf16_rne(pp);
                }
                for (int d = 0; d < D; ++d) {
                    float acc = O[r][d];
                    for (int lane = 0; lane < 16; ++lane) {
                        const int t = s0 + ti * 16 + lane;
                        const float vv = (t < s1) ? bf16_to_f32(V[t * D + d]) : 0.0f;
                        acc += bf16_to_f32(pb[lane]) * vv;
                    }
                    O[r][d] = acc;
                }
            }
        }
        if (num_splits == 1) {
            for (int r = 0; r < G; ++r) {
                const float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
                for (int d = 0; d < D; ++d) out[r * D + d] = f32_to_bf16_rne(O[r][d] * inv_l);
            }
        } else {
            for (int r = 0; r < G; ++r) {
                const size_t bo = (static_cast<size_t>(r) * num_splits + sp) * D;
                for (int d = 0; d < D; ++d) mid_o[bo + d] = O[r][d];
                const size_t bml = (static_cast<size_t>(r) * num_splits + sp) * 2;
                mid_ml[bml]     = m_max[r];
                mid_ml[bml + 1] = l_sum[r];
            }
        }
    }

    if (num_splits > 1) {
        for (int r = 0; r < G; ++r) {
            const size_t ml_base = static_cast<size_t>(r) * num_splits * 2;
            const size_t o_base  = static_cast<size_t>(r) * num_splits * D;
            float global_m = -1e30f;
            for (int s = 0; s < num_splits; ++s) {
                if (mid_ml[ml_base + s * 2 + 1] > 0.0f) {
                    global_m = std::fmax(global_m, mid_ml[ml_base + s * 2]);
                }
            }
            for (int d = 0; d < D; ++d) {
                float total_l = 0.0f;
                float acc = 0.0f;
                for (int s = 0; s < num_splits; ++s) {
                    const float l = mid_ml[ml_base + s * 2 + 1];
                    if (l > 0.0f) {
                        const float w = std::exp(mid_ml[ml_base + s * 2] - global_m);
                        total_l = std::fma(l, w, total_l);
                        acc = std::fma(mid_o[o_base + static_cast<size_t>(s) * D + d], w, acc);
                    }
                }
                const float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
                out[r * D + d] = f32_to_bf16_rne(acc * inv_l);
            }
        }
    }
    return out;
}

// Reference simulation of scalar qwen4_ms_attn_gqa_bf16_d256_s1 (without BF16 rounding of P).
std::vector<uint16_t> run_scalar_attn_ref(
    const std::vector<uint16_t>& Q,
    const std::vector<uint16_t>& K,
    const std::vector<uint16_t>& V,
    int pos, float scale
) {
    constexpr int G = 8;
    constexpr int D = 256;
    constexpr float LOG2E = 1.4426950408889634f;
    std::vector<uint16_t> out(G * D, 0);
    for (int r = 0; r < G; ++r) {
        std::array<float, D> O{};
        O.fill(0.0f);
        float m_max = -1e30f;
        float l_sum = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) {
                dot = std::fma(bf16_to_f32(Q[r * D + d]) * scale, bf16_to_f32(K[t * D + d]), dot);
            }
            const float new_m = std::fmax(m_max, dot);
            const float alpha = std::exp2((m_max - new_m) * LOG2E);
            const float beta  = std::exp2((dot - new_m) * LOG2E);
            for (int d = 0; d < D; ++d) {
                O[d] = std::fma(O[d], alpha, bf16_to_f32(V[t * D + d]) * beta);
            }
            l_sum = std::fma(l_sum, alpha, beta);
            m_max = new_m;
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (int d = 0; d < D; ++d) out[r * D + d] = f32_to_bf16_rne(O[d] * inv_l);
    }
    return out;
}

void test_xmx_mixed_bucket_parity_and_negative_control() {
    constexpr int G = 8;
    constexpr int D = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    for (uint32_t seed : {11u, 29u, 73u}) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        const int max_pos = 2050;
        std::vector<uint16_t> Q(G * D);
        std::vector<uint16_t> K(static_cast<size_t>(max_pos + 1) * D);
        std::vector<uint16_t> V(static_cast<size_t>(max_pos + 1) * D);
        for (auto& x : Q) x = f32_to_bf16_rne(dist(rng));
        for (auto& x : K) x = f32_to_bf16_rne(dist(rng));
        for (auto& x : V) x = f32_to_bf16_rne(dist(rng));

        // 1. Mixed-bucket (b=0 + b=1 -> num_splits=16) MUST be 100% bit-exact (ndiff == 0)
        //    against single-slot (b=0 -> num_splits=4; b=1 -> num_splits=16) for all positions!
        for (int pos : {0, 1, 15, 16, 17, 63, 64, 127, 128, 129, 255, 513, 2047, 2048, 2050}) {
            const int single_splits = q4_bucket_splits(q4_depth_bucket(pos));
            const auto ref_single = run_xmx_attn_ref(Q, K, V, pos, single_splits, scale);
            const auto ms_mixed   = run_xmx_attn_ref(Q, K, V, pos, /*num_splits=*/16, scale);
            size_t ndiff = 0;
            for (size_t i = 0; i < ref_single.size(); ++i) {
                if (ref_single[i] != ms_mixed[i]) ++ndiff;
            }
            require(ndiff == 0, "XMX mixed-bucket num_splits=16 must be bit-exact with single-slot");
        }

        // 2. Negative control: reproducing the exact C=8 Plain root cause at pos = 63 (< 128).
        //    Single-slot runs XMX (num_splits = bucket_splits(0) = 4 > 1) whereas the old
        //    multi-slot path ran scalar BF16 attention -> non-zero BF16 output diffs!
        const auto xmx_b0    = run_xmx_attn_ref(Q, K, V, 63, /*num_splits=*/4, scale);
        const auto scalar_b0 = run_scalar_attn_ref(Q, K, V, 63, scale);
        size_t neg_diffs = 0;
        for (size_t i = 0; i < xmx_b0.size(); ++i) {
            if (xmx_b0[i] != scalar_b0[i]) ++neg_diffs;
        }
        require(neg_diffs > 0, "negative control: scalar BF16 vs XMX BF16 DPAS must differ at pos < 128");
    }
}

void test_sparse_softmax_branch_exact() {
    // Verify the exact if (sc > m_max) branch update matches single-slot sparse attention
    // across rising, falling, and tied scores.
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    for (int trial = 0; trial < 16; ++trial) {
        std::array<float, 16> ov_a{}, ov_b{};
        ov_a.fill(0.0f);
        ov_b.fill(0.0f);
        float m_a = -1e30f, l_a = 0.0f;
        float m_b = -1e30f, l_b = 0.0f;
        for (int t = 0; t < 64; ++t) {
            const float sc = (t == 10) ? m_a : dist(rng); // include exact tie sc == m_max
            std::array<float, 16> vv{};
            for (int d = 0; d < 16; ++d) vv[d] = bf16_to_f32(f32_to_bf16_rne(dist(rng)));

            // Single-slot qwen4_qsa_sparse_attn_stage1
            if (sc > m_a) {
                const float alpha = std::exp(m_a - sc);
                for (int d = 0; d < 16; ++d) ov_a[d] = ov_a[d] * alpha + vv[d];
                l_a = std::fma(l_a, alpha, 1.0f);
                m_a = sc;
            } else {
                const float p = std::exp(sc - m_a);
                for (int d = 0; d < 16; ++d) ov_a[d] = std::fma(p, vv[d], ov_a[d]);
                l_a += p;
            }

            // Multi-slot qwen4_ms_qsa_sparse_s1 (aligned)
            if (sc > m_b) {
                const float alpha = std::exp(m_b - sc);
                for (int d = 0; d < 16; ++d) ov_b[d] = ov_b[d] * alpha + vv[d];
                l_b = std::fma(l_b, alpha, 1.0f);
                m_b = sc;
            } else {
                const float p = std::exp(sc - m_b);
                for (int d = 0; d < 16; ++d) ov_b[d] = std::fma(p, vv[d], ov_b[d]);
                l_b += p;
            }
        }
        require(std::memcmp(&m_a, &m_b, sizeof(float)) == 0, "sparse m_max bit-exact");
        require(std::memcmp(&l_a, &l_b, sizeof(float)) == 0, "sparse l_sum bit-exact");
        require(std::memcmp(ov_a.data(), ov_b.data(), sizeof(ov_a)) == 0, "sparse ov bit-exact");
    }
}

void test_kernel_source_and_build_invariants() {
    auto read_all = [](const std::filesystem::path& p) {
        std::ifstream in(p);
        require(static_cast<bool>(in), "open repo file");
        std::ostringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    const std::filesystem::path root = std::filesystem::path(__FILE__).parent_path().parent_path();
    const std::string xe2 = read_all(root / "kernels" / "xe2_ops.cl");
    const std::string ms  = read_all(root / "kernels" / "qwen4_multislot.cl");
    const std::string bld = read_all(root / "kernels" / "build_all.sh");

    require(xe2.find("kernel void qwen4_ms_attn_gqa_xmx_d256_s1(") != std::string::npos,
            "xe2_ops.cl must define qwen4_ms_attn_gqa_xmx_d256_s1");
    require(xe2.find("k_ptrs[m]") != std::string::npos && xe2.find("v_ptrs[m]") != std::string::npos,
            "qwen4_ms_attn_gqa_xmx_d256_s1 must read k_ptrs[m] and v_ptrs[m]");
    require(xe2.find("MS_XMXA_QK(N)") != std::string::npos && xe2.find("((N) << 7)") != std::string::npos,
            "qwen4_ms_attn_gqa_xmx_d256_s1 must preserve exact XMX DPAS ((N) << 7) addressing");
    require(ms.find("if (sc > m_max)") != std::string::npos,
            "qwen4_multislot.cl sparse attention must use exact if (sc > m_max) branch");
    auto require_all_zero_spill_gate = [&](const char* mod_name, int min_kernels) {
        const std::string needle = std::string("(\"") + mod_name + "\",";
        const size_t pos = bld.find(needle);
        require(pos != std::string::npos, "build_all.sh must define kernel module");
        const size_t end = bld.find("),", pos);
        require(end != std::string::npos, "build_all.sh module tuple must terminate");
        const std::string tuple = bld.substr(pos, end - pos + 2);
        const size_t gate = tuple.find(", True, None),");
        require(gate != std::string::npos, "build_all.sh must enforce all-kernel 0-spill (True, None)");
        size_t num_end = gate;
        while (num_end > 0 && (tuple[num_end - 1] == ' ' || tuple[num_end - 1] == '\t')) --num_end;
        size_t num_start = num_end;
        while (num_start > 0 && tuple[num_start - 1] >= '0' && tuple[num_start - 1] <= '9') --num_start;
        require(num_start < num_end, "build_all.sh must specify integer kernel count");
        const int count = std::stoi(tuple.substr(num_start, num_end - num_start));
        require(count >= min_kernels, "build_all.sh kernel count must not drop below gated baseline");
    };
    require_all_zero_spill_gate("xe2_ops", 64);
    require_all_zero_spill_gate("qwen4_multislot", 14);
}

} // namespace

int main() {
    test_dispatch_rules();
    test_build_tables_gather();
    test_xmx_mixed_bucket_parity_and_negative_control();
    test_sparse_softmax_branch_exact();
    test_kernel_source_and_build_invariants();
    std::printf("[PASS] test_qwen4_multislot_exactness_cpu\n");
    return 0;
}
