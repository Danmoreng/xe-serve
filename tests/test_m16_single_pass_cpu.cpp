// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Bit-exact CPU verification for Single-Pass M=9..16 Verify (Grouped MoE + W8A16 Decode HC + Router).
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror tests/test_m16_single_pass_cpu.cpp -o /tmp/test_m16_single_pass_cpu && /tmp/test_m16_single_pass_cpu
//
// Verifies 0-ULP bit-exact parity with M=1 serial greedy and 1x weight-read count across M=9..16:
//   1. qwen4_moe_group_m16 grouping table [4 * gs] (all-same cnt==16, all-distinct n_groups==128,
//      lo-only / hi-only / mixed masks, invalid ids, and generic top_k=10 / gs=256).
//   2. qwen4_router_gemv_topk8_group_m16 & qwen4_router_topk8_group_m16 vs M=1 serial router.
//   3. Single-pass M=9..16 Routed-Only BF16 XMX Grouped MoE (XeBit4.9) vs M=1 serial (ndiff == 0).
//   4. Single-pass M=9..16 Shared-Folded BF16 XMX Grouped MoE (XeBit4.3) vs M=1 serial (ndiff == 0).
//   5. Single-pass M=9..16 W8A16 Decode HC (sk4_m16 + up_fast_sk4_m16 + inj_out + rot_out) vs M=1 serial (ndiff == 0).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

static int g_fail = 0;
static void check(bool ok, const std::string& name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_fail;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static std::vector<uint16_t> make_bf16(size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(dist(rng));
    return v;
}

static std::vector<float> make_f32(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

static std::vector<int8_t> make_signs(size_t n, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(0, 1);
    std::vector<int8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng) ? int8_t(1) : int8_t(-1);
    return v;
}

// Exact OpenCL sg16 FWHT-128 butterfly matching q4o_fwht128_sg16 / q4t_fwht128_sg16 / q4_fwht128_sg16.
static void fwht128_sg16_ref(float block[128]) {
    float v[8][16];
    for (int j = 0; j < 8; ++j)
        for (int lane = 0; lane < 16; ++lane)
            v[j][lane] = block[j * 16 + lane];

    for (int mask : {1, 2, 4, 8}) {
        for (int j = 0; j < 8; ++j) {
            float nxt[16];
            for (int lane = 0; lane < 16; ++lane) {
                float a = v[j][lane], b = v[j][lane ^ mask];
                nxt[lane] = ((lane & mask) == 0) ? (a + b) : (b - a);
            }
            for (int lane = 0; lane < 16; ++lane) v[j][lane] = nxt[lane];
        }
    }
    const float inv = 0.08838834764831845f; // 1 / sqrt(128)
    for (int lane = 0; lane < 16; ++lane) {
        auto bfly = [](float& a, float& b) { float s = a + b, d = a - b; a = s; b = d; };
        for (int j = 0; j < 8; j += 2) bfly(v[j][lane], v[j + 1][lane]);
        for (int j = 0; j < 8; j += 4) { bfly(v[j][lane], v[j + 2][lane]); bfly(v[j + 1][lane], v[j + 3][lane]); }
        for (int j = 0; j < 4; ++j)    bfly(v[j][lane], v[j + 4][lane]);
        for (int j = 0; j < 8; ++j)    block[j * 16 + lane] = v[j][lane] * inv;
    }
}

static void fwht128_rows_bf16(const std::vector<uint16_t>& x, const std::vector<int8_t>& signs,
                              std::vector<uint16_t>& out, int rows, int K) {
    out.resize((size_t)rows * K);
    for (int r = 0; r < rows; ++r) {
        for (int blk = 0; blk < K / 128; ++blk) {
            float buf[128];
            const int base = blk * 128;
            for (int i = 0; i < 128; ++i) buf[i] = bf16_to_f32(x[(size_t)r * K + base + i]) * (float)signs[base + i];
            fwht128_sg16_ref(buf);
            for (int i = 0; i < 128; ++i) out[(size_t)r * K + base + i] = f32_to_bf16(buf[i]);
        }
    }
}

// Exact simulator of qwen4_moe_group_m16: compacts P pairs into [4 * gs] (e, mask, slot_lo, slot_hi).
static std::vector<int32_t> sim_moe_group_m16(const std::vector<int32_t>& ids, int P, int E, int top_k, int gs) {
    std::vector<int32_t> s_e(gs, -1), s_lead(gs, 0);
    for (int q = 0; q < gs; ++q) {
        if (q < P) {
            const int id = ids[q];
            s_e[q] = (id >= 0 && id < E) ? id : -1;
        }
    }
    for (int q = 0; q < gs; ++q) {
        int lead = (s_e[q] >= 0) ? 1 : 0;
        for (int j = 0; j < q; ++j) if (s_e[j] == s_e[q]) lead = 0;
        s_lead[q] = lead;
    }
    std::vector<int32_t> grp(4 * gs, 0);
    int n_groups = 0;
    for (int j = 0; j < gs; ++j) n_groups += s_lead[j];
    for (int q = 0; q < gs; ++q) {
        int u = 0;
        for (int j = 0; j < q; ++j) u += s_lead[j];
        if (s_lead[q]) {
            const int e = s_e[q];
            uint32_t mask = 0u, slot_lo = 0u, slot_hi = 0u;
            for (int j = q; j < P; ++j) {
                if (s_e[j] == e) {
                    const int t = j / top_k;
                    const uint32_t sl = (uint32_t)(j - t * top_k);
                    mask |= 1u << t;
                    if (t < 8) slot_lo |= sl << (4 * t);
                    else       slot_hi |= sl << (4 * (t - 8));
                }
            }
            grp[u]          = e;
            grp[gs + u]     = (int32_t)mask;
            grp[2 * gs + u] = (int32_t)slot_lo;
            grp[3 * gs + u] = (int32_t)slot_hi;
        }
        if (q >= n_groups) {
            grp[q]          = -1;
            grp[gs + q]     = 0;
            grp[2 * gs + q] = 0;
            grp[3 * gs + q] = 0;
        }
    }
    return grp;
}

static bool verify_group_table_exact(const std::vector<int32_t>& ids, const std::vector<int32_t>& grp,
                                     int M, int E, int top_k, int gs) {
    const int P = M * top_k;
    // Reconstruct every (t, slot) -> expert from grp and verify exact bijection with valid pairs in ids.
    std::vector<int32_t> recon(P, -1);
    std::set<int32_t> seen_e;
    int n_groups = 0;
    bool hit_end = false;
    for (int u = 0; u < gs; ++u) {
        const int e = grp[u];
        const uint32_t mask    = (uint32_t)grp[gs + u];
        const uint32_t slot_lo = (uint32_t)grp[2 * gs + u];
        const uint32_t slot_hi = (uint32_t)grp[3 * gs + u];
        if (e < 0) {
            hit_end = true;
            if (mask != 0u || slot_lo != 0u || slot_hi != 0u) return false;
            continue;
        }
        if (hit_end || e >= E || seen_e.count(e)) return false;
        seen_e.insert(e);
        ++n_groups;
        if (mask == 0u || (mask >> M) != 0u) return false;
        for (int t = 0; t < M; ++t) {
            if ((mask >> t) & 1u) {
                const uint32_t sl = (t < 8) ? ((slot_lo >> (4 * t)) & 0xFu)
                                            : ((slot_hi >> (4 * (t - 8))) & 0xFu);
                if ((int)sl >= top_k) return false;
                const int p = t * top_k + (int)sl;
                if (recon[p] != -1) return false;
                recon[p] = e;
            }
        }
    }
    for (int p = 0; p < P; ++p) {
        const int expect = (ids[p] >= 0 && ids[p] < E) ? ids[p] : -1;
        if (recon[p] != expect) return false;
    }
    // Check unique count matches distinct valid experts.
    std::set<int32_t> expect_e;
    for (int p = 0; p < P; ++p) if (ids[p] >= 0 && ids[p] < E) expect_e.insert(ids[p]);
    return n_groups == (int)expect_e.size();
}

// =========================================================================
// Test 1: qwen4_moe_group_m16 edge cases (M=1..16, top_k=8 & top_k=10)
// =========================================================================
static void test_moe_group_m16() {
    std::mt19937 rng(42);
    // 1a. All 16 tokens route to the exact same 8 experts (cnt == 16 for every active expert!)
    {
        const int M = 16, top_k = 8, E = 256, gs = 128;
        std::vector<int32_t> ids(M * top_k);
        for (int t = 0; t < M; ++t)
            for (int k = 0; k < top_k; ++k)
                ids[t * top_k + k] = (k * 17 + 3) % E;
        auto grp = sim_moe_group_m16(ids, M * top_k, E, top_k, gs);
        bool ok = verify_group_table_exact(ids, grp, M, E, top_k, gs);
        for (int u = 0; u < 8; ++u) ok = ok && ((uint32_t)grp[gs + u] == 0xFFFFu);
        ok = ok && (grp[8] == -1);
        check(ok, "group_m16: all 16 tokens share same 8 experts (cnt == 16, mask == 0xFFFF)");
    }

    // 1b. All 128 routed pairs are 128 distinct experts (n_groups == 128, full table)
    {
        const int M = 16, top_k = 8, E = 256, gs = 128;
        std::vector<int32_t> ids(M * top_k);
        for (int p = 0; p < M * top_k; ++p) ids[p] = p;
        auto grp = sim_moe_group_m16(ids, M * top_k, E, top_k, gs);
        bool ok = verify_group_table_exact(ids, grp, M, E, top_k, gs);
        for (int u = 0; u < 128; ++u) ok = ok && (grp[u] == u);
        check(ok, "group_m16: 128 distinct experts (n_groups == 128, zero overflow)");
    }

    // 1c. Lo-only (tokens 0..7), Hi-only (tokens 8..15), mixed, and invalid expert ids (-1, E)
    {
        const int M = 16, top_k = 8, E = 256, gs = 128;
        std::vector<int32_t> ids(M * top_k, -1);
        for (int t = 0; t < 8; ++t) {
            ids[t * 8 + 0] = 5;            // lo-only
            ids[t * 8 + 1] = 100;          // mixed (both lo & hi)
            ids[t * 8 + 2] = 20 + t;       // unique lo
            ids[t * 8 + 3] = -1;           // invalid negative
            ids[t * 8 + 4] = E;            // invalid >= E
        }
        for (int t = 8; t < 16; ++t) {
            ids[t * 8 + 0] = 77;           // hi-only
            ids[t * 8 + 5] = 100;          // mixed (different slot than lo!)
            ids[t * 8 + 6] = 150 + (t - 8);// unique hi
        }
        auto grp = sim_moe_group_m16(ids, M * top_k, E, top_k, gs);
        bool ok = verify_group_table_exact(ids, grp, M, E, top_k, gs);
        // Check expert 5 is lo-only (0x00FF), expert 77 is hi-only (0xFF00), expert 100 is 0xFFFF
        for (int u = 0; u < gs && grp[u] >= 0; ++u) {
            if (grp[u] == 5)   ok = ok && ((uint32_t)grp[gs + u] == 0x00FFu);
            if (grp[u] == 77)  ok = ok && ((uint32_t)grp[gs + u] == 0xFF00u);
            if (grp[u] == 100) ok = ok && ((uint32_t)grp[gs + u] == 0xFFFFu);
        }
        check(ok, "group_m16: lo-only (0x00FF), hi-only (0xFF00), mixed (0xFFFF), invalid ids skipped");
    }

    // 1d. Sweep all M = 1..16 with random routing (top_k = 8, gs = 128) + Flash-Next (top_k = 10, gs = 256)
    {
        bool ok = true;
        for (int M = 1; M <= 16; ++M) {
            for (int top_k : {8, 10}) {
                const int E = (top_k == 8) ? 256 : 512;
                const int gs = (16 * top_k <= 128) ? 128 : 256;
                std::vector<int32_t> ids(M * top_k);
                for (int t = 0; t < M; ++t) {
                    std::set<int> used;
                    for (int k = 0; k < top_k; ++k) {
                        int e;
                        do { e = (int)(rng() % 40); } while (used.count(e)); // high overlap
                        used.insert(e);
                        ids[t * top_k + k] = e;
                    }
                }
                auto grp = sim_moe_group_m16(ids, M * top_k, E, top_k, gs);
                if (!verify_group_table_exact(ids, grp, M, E, top_k, gs)) ok = false;
            }
        }
        check(ok, "group_m16: random routing sweep M=1..16 for top_k=8 (gs=128) and top_k=10 (gs=256)");
    }
}

// =========================================================================
// Test 2: Router GEMV + Softmax Top-8 + Group-M16 vs M=1 serial (0-ULP)
// =========================================================================
static void sim_router_gemv_topk8(const std::vector<uint16_t>& X, const std::vector<uint16_t>& W,
                                  const std::vector<int8_t>& signs,
                                  int M, int K,
                                  std::vector<uint16_t>& logits_out,
                                  std::vector<int32_t>& topk_ids,
                                  std::vector<float>& topk_w,
                                  std::vector<float>& sh_gate,
                                  std::vector<int32_t>& grp_out,
                                  std::vector<uint16_t>& x_rot_out) {
    logits_out.assign((size_t)M * 257, 0);
    // Exact s8_m K-order (ksg = 0..7, k = ksg*128; k < K; k += 1024; 8 FMAs per lane; sg_reduce_add; sum ksg 0..7)
    for (int col = 0; col < 257; ++col) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            for (int j = 0; j < 8; ++j) {
                const int m = m0 + j;
                if (m >= M) continue;
                float slm[8];
                for (int ksg = 0; ksg < 8; ++ksg) {
                    float lane_acc[16] = {};
                    for (int k = ksg * 128; k < K; k += 8 * 128) {
                        for (int lane = 0; lane < 16; ++lane) {
                            float a = lane_acc[lane];
                            for (int e = 0; e < 8; ++e) {
                                const int idx = k + e * 16 + lane;
                                a = std::fma(bf16_to_f32(X[(size_t)m * K + idx]),
                                             bf16_to_f32(W[(size_t)col * K + idx]), a);
                            }
                            lane_acc[lane] = a;
                        }
                    }
                    float r = 0.0f;
                    for (int lane = 0; lane < 16; ++lane) r += lane_acc[lane];
                    slm[ksg] = r;
                }
                const float s = slm[0] + slm[1] + slm[2] + slm[3] + slm[4] + slm[5] + slm[6] + slm[7];
                logits_out[(size_t)m * 257 + col] = f32_to_bf16(s);
            }
        }
    }
    topk_ids.resize((size_t)M * 8);
    topk_w.resize((size_t)M * 8);
    sh_gate.resize((size_t)M);
    for (int m = 0; m < M; ++m) {
        const float sh_l = bf16_to_f32(logits_out[(size_t)m * 257 + 256]);
        sh_gate[m] = 1.0f / (1.0f + std::exp(-sh_l));
        float v[256];
        float gmax = -1e30f;
        for (int i = 0; i < 256; ++i) {
            v[i] = bf16_to_f32(logits_out[(size_t)m * 257 + i]);
            gmax = std::fmax(gmax, v[i]);
        }
        float lane_sum[16] = {};
        for (int j = 0; j < 16; ++j)
            for (int lane = 0; lane < 16; ++lane) {
                float p = std::exp(v[j * 16 + lane] - gmax);
                v[j * 16 + lane] = p;
                lane_sum[lane] += p;
            }
        float tot_sum = 0.0f;
        for (int lane = 0; lane < 16; ++lane) tot_sum += lane_sum[lane];
        float inv_sum = 1.0f / tot_sum;
        for (int i = 0; i < 256; ++i) v[i] *= inv_sum;

        int best_i[8];
        float best_v[8];
        for (int k = 0; k < 8; ++k) {
            float win_v = -1.0f;
            int win_i = 9999;
            for (int i = 0; i < 256; ++i) {
                if (v[i] > win_v || (v[i] == win_v && i < win_i)) { win_v = v[i]; win_i = i; }
            }
            best_i[k] = win_i;
            best_v[k] = win_v;
            v[win_i] = -1.0f;
        }
        float wsum = best_v[0] + best_v[1] + best_v[2] + best_v[3]
                   + best_v[4] + best_v[5] + best_v[6] + best_v[7];
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        for (int k = 0; k < 8; ++k) {
            topk_ids[(size_t)m * 8 + k] = best_i[k];
            topk_w[(size_t)m * 8 + k]   = bf16_to_f32(f32_to_bf16(best_v[k] * inv_w));
        }
    }
    grp_out = sim_moe_group_m16(topk_ids, M * 8, 256, 8, 128);
    fwht128_rows_bf16(X, signs, x_rot_out, M, K);
}

static void test_router_gemv_m16_parity() {
    std::mt19937 rng(101);
    const int K = 2048;
    auto W = make_bf16((size_t)257 * K, rng, 0.25f);
    auto signs = make_signs(K, rng);
    bool ok = true;
    for (int M : {9, 12, 15, 16}) {
        auto X = make_bf16((size_t)M * K, rng, 0.5f);
        std::vector<uint16_t> lg16, xrot16;
        std::vector<int32_t> ids16, grp16;
        std::vector<float> w16, sh16;
        sim_router_gemv_topk8(X, W, signs, M, K, lg16, ids16, w16, sh16, grp16, xrot16);
        if (!verify_group_table_exact(ids16, grp16, M, 256, 8, 128)) ok = false;
        for (int m = 0; m < M; ++m) {
            std::vector<uint16_t> X1(X.begin() + (size_t)m * K, X.begin() + (size_t)(m + 1) * K);
            std::vector<uint16_t> lg1, xrot1;
            std::vector<int32_t> ids1, grp1;
            std::vector<float> w1, sh1;
            sim_router_gemv_topk8(X1, W, signs, 1, K, lg1, ids1, w1, sh1, grp1, xrot1);
            for (int c = 0; c < 257; ++c)
                if (lg16[(size_t)m * 257 + c] != lg1[c]) ok = false;
            for (int k = 0; k < 8; ++k) {
                if (ids16[(size_t)m * 8 + k] != ids1[k]) ok = false;
                if (f32_bits(w16[(size_t)m * 8 + k]) != f32_bits(w1[k])) ok = false;
            }
            if (f32_bits(sh16[m]) != f32_bits(sh1[0])) ok = false;
            for (int k = 0; k < K; ++k)
                if (xrot16[(size_t)m * K + k] != xrot1[k]) ok = false;
        }
    }
    check(ok, "router_gemv_topk8_group_m16: 0-ULP bit-exact with M=1 serial across M={9,12,15,16}");
}

// =========================================================================
// Test 3 & 4: Single-Pass M=9..16 BF16 XMX Grouped MoE (Routed & Shared-Folded)
// =========================================================================
// Exact BF16 DPAS k=16 dot product matching intel_sub_group_bf16_bf16_matrix_mad_k16:
//   d0 = sum_{j=0..15} bf16(a[j]) * bf16(-24.0f)
//   d1 = d0 + sum_{j=0..15} bf16(a[j]) * bf16(16 + q[j])
static float xmx_x4_k16_dot(const uint16_t* a16, const uint8_t* q16) {
    const float b_m24 = -24.0f;
    float d = 0.0f;
    for (int j = 0; j < 16; ++j) d += bf16_to_f32(a16[j]) * b_m24;
    for (int j = 0; j < 16; ++j) {
        const uint16_t bq = (uint16_t)(0x4180u | ((uint32_t)(q16[j] & 0xFu) << 3));
        d += bf16_to_f32(a16[j]) * bf16_to_f32(bq);
    }
    return d;
}

struct MockX4Tensor {
    int E, N, K;
    std::vector<uint8_t> q; // [E, K, N] nibbles 0..15
    std::vector<uint8_t> u; // [E, K/16, N] scales 0..15 (effective scale u+1)
    std::vector<float>   d; // [E, N]
    std::vector<float>   b; // [E, N]
};

static MockX4Tensor make_x4(int E, int N, int K, std::mt19937& rng) {
    MockX4Tensor t{E, N, K, {}, {}, {}, {}};
    t.q.resize((size_t)E * K * N);
    t.u.resize((size_t)E * (K / 16) * N);
    for (auto& v : t.q) v = (uint8_t)(rng() & 15u);
    for (auto& v : t.u) v = (uint8_t)(rng() & 15u);
    t.d = make_f32((size_t)E * N, rng, -0.02f, 0.02f);
    t.b = make_f32((size_t)E * N, rng, -0.1f, 0.1f);
    return t;
}

// Compute 1 token's GU (ks=0..3 interleaved 128-K blocks) and Down (ks=0..1 contiguous half split).
static void sim_moe_m1_serial(const std::vector<uint16_t>& X_rot,
                              const MockX4Tensor& eg, const MockX4Tensor& ed,
                              const MockX4Tensor& sh_gu, const MockX4Tensor& sh_dn,
                              const std::vector<int8_t>& ed_signs,
                              const std::vector<int32_t>& ids,
                              const std::vector<float>& wts,
                              const std::vector<float>& sh_gate,
                              const std::vector<uint16_t>& sh_out_ext,
                              bool fold_sh, int M, int top_k,
                              std::vector<uint16_t>& out) {
    const int K_gu = eg.K, I = eg.N / 2, K_dn = ed.K, N_dn = ed.N;
    out.assign((size_t)M * N_dn, 0);
    const int n_blk_gu = K_gu >> 7;
    const int n_blk_dn = K_dn >> 7;
    const int n_half_dn = (n_blk_dn + 1) >> 1;

    for (int m = 0; m < M; ++m) {
        std::vector<uint16_t> exp_act((size_t)(top_k + (fold_sh ? 1 : 0)) * I, 0);
        // Routed experts gate+up+silu
        for (int k = 0; k < top_k; ++k) {
            const int e = ids[m * top_k + k];
            if (e < 0 || e >= eg.E) continue;
            for (int col = 0; col < I; ++col) {
                float pg[4] = {}, pu[4] = {};
                for (int ks = 0; ks < 4; ++ks) {
                    float ag = 0.0f, au = 0.0f;
                    for (int blk = ks; blk < n_blk_gu; blk += 4) {
                        for (int half_i = 0; half_i < 2; ++half_i) {
                            const int kb = blk * 2 + half_i;
                            for (int g = 0; g < 4; ++g) {
                                const int k0 = kb * 64 + g * 16;
                                uint8_t qg[16], qu[16];
                                for (int j = 0; j < 16; ++j) {
                                    qg[j] = eg.q[((size_t)e * K_gu + k0 + j) * eg.N + col];
                                    qu[j] = eg.q[((size_t)e * K_gu + k0 + j) * eg.N + I + col];
                                }
                                const float scg = (float)(eg.u[((size_t)e * (K_gu / 16) + kb * 4 + g) * eg.N + col] + 1u);
                                const float scu = (float)(eg.u[((size_t)e * (K_gu / 16) + kb * 4 + g) * eg.N + I + col] + 1u);
                                ag = std::fma(scg, xmx_x4_k16_dot(&X_rot[(size_t)m * K_gu + k0], qg), ag);
                                au = std::fma(scu, xmx_x4_k16_dot(&X_rot[(size_t)m * K_gu + k0], qu), au);
                            }
                        }
                    }
                    pg[ks] = ag; pu[ks] = au;
                }
                const float tg = pg[0] + pg[1] + pg[2] + pg[3];
                const float tu = pu[0] + pu[1] + pu[2] + pu[3];
                const float gv = std::fma(tg, eg.d[(size_t)e * eg.N + col], eg.b[(size_t)e * eg.N + col]);
                const float uv = std::fma(tu, eg.d[(size_t)e * eg.N + I + col], eg.b[(size_t)e * eg.N + I + col]);
                const float act = (gv / (1.0f + std::exp(-gv))) * uv;
                exp_act[(size_t)k * I + col] = f32_to_bf16(act);
            }
        }
        // Folded shared expert gate+up+silu
        if (fold_sh) {
            for (int col = 0; col < I; ++col) {
                float pg[4] = {}, pu[4] = {};
                for (int ks = 0; ks < 4; ++ks) {
                    float ag = 0.0f, au = 0.0f;
                    for (int blk = ks; blk < n_blk_gu; blk += 4) {
                        for (int half_i = 0; half_i < 2; ++half_i) {
                            const int kb = blk * 2 + half_i;
                            for (int g = 0; g < 4; ++g) {
                                const int k0 = kb * 64 + g * 16;
                                uint8_t qg[16], qu[16];
                                for (int j = 0; j < 16; ++j) {
                                    qg[j] = sh_gu.q[(size_t)(k0 + j) * sh_gu.N + col];
                                    qu[j] = sh_gu.q[(size_t)(k0 + j) * sh_gu.N + I + col];
                                }
                                const float scg = (float)(sh_gu.u[(size_t)(kb * 4 + g) * sh_gu.N + col] + 1u);
                                const float scu = (float)(sh_gu.u[(size_t)(kb * 4 + g) * sh_gu.N + I + col] + 1u);
                                ag = std::fma(scg, xmx_x4_k16_dot(&X_rot[(size_t)m * K_gu + k0], qg), ag);
                                au = std::fma(scu, xmx_x4_k16_dot(&X_rot[(size_t)m * K_gu + k0], qu), au);
                            }
                        }
                    }
                    pg[ks] = ag; pu[ks] = au;
                }
                const float tg = pg[0] + pg[1] + pg[2] + pg[3];
                const float tu = pu[0] + pu[1] + pu[2] + pu[3];
                float gv = std::fma(tg, sh_gu.d[col], sh_gu.b[col]);
                float uv = std::fma(tu, sh_gu.d[I + col], sh_gu.b[I + col]);
                gv = bf16_to_f32(f32_to_bf16(gv));
                uv = bf16_to_f32(f32_to_bf16(uv));
                exp_act[(size_t)top_k * I + col] = f32_to_bf16((gv / (1.0f + std::exp(-gv))) * uv);
            }
        }
        std::vector<uint16_t> act_rot;
        fwht128_rows_bf16(exp_act, ed_signs, act_rot, top_k + (fold_sh ? 1 : 0), K_dn);

        // Down + reduce + shared add
        for (int col = 0; col < N_dn; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const int e = ids[m * top_k + k];
                if (e < 0 || e >= ed.E) continue;
                float part[2] = {};
                for (int ks = 0; ks < 2; ++ks) {
                    const int b0 = ks * n_half_dn;
                    const int b1 = (ks == 0) ? n_half_dn : n_blk_dn;
                    float acc = 0.0f;
                    for (int blk = b0; blk < b1; ++blk) {
                        for (int half_i = 0; half_i < 2; ++half_i) {
                            const int kb = blk * 2 + half_i;
                            for (int g = 0; g < 4; ++g) {
                                const int k0 = kb * 64 + g * 16;
                                uint8_t qd[16];
                                for (int j = 0; j < 16; ++j) qd[j] = ed.q[((size_t)e * K_dn + k0 + j) * N_dn + col];
                                const float sc = (float)(ed.u[((size_t)e * (K_dn / 16) + kb * 4 + g) * N_dn + col] + 1u);
                                acc = std::fma(sc, xmx_x4_k16_dot(&act_rot[(size_t)k * K_dn + k0], qd), acc);
                            }
                        }
                    }
                    part[ks] = acc;
                }
                const float tot = part[0] + part[1];
                const float out_e = bf16_to_f32(f32_to_bf16(std::fma(tot, ed.d[(size_t)e * N_dn + col], ed.b[(size_t)e * N_dn + col])));
                if (fold_sh) sum = std::fma(out_e, wts[m * top_k + k], sum);
                else         sum += out_e * wts[m * top_k + k];
            }
            if (fold_sh) {
                float part[2] = {};
                for (int ks = 0; ks < 2; ++ks) {
                    const int b0 = ks * n_half_dn;
                    const int b1 = (ks == 0) ? n_half_dn : n_blk_dn;
                    float acc = 0.0f;
                    for (int blk = b0; blk < b1; ++blk) {
                        for (int half_i = 0; half_i < 2; ++half_i) {
                            const int kb = blk * 2 + half_i;
                            for (int g = 0; g < 4; ++g) {
                                const int k0 = kb * 64 + g * 16;
                                uint8_t qd[16];
                                for (int j = 0; j < 16; ++j) qd[j] = sh_dn.q[(size_t)(k0 + j) * N_dn + col];
                                const float sc = (float)(sh_dn.u[(size_t)(kb * 4 + g) * N_dn + col] + 1u);
                                acc = std::fma(sc, xmx_x4_k16_dot(&act_rot[(size_t)top_k * K_dn + k0], qd), acc);
                            }
                        }
                    }
                    part[ks] = acc;
                }
                const float tot_sh = part[0] + part[1];
                const float out_sh = bf16_to_f32(f32_to_bf16(std::fma(tot_sh, sh_dn.d[col], sh_dn.b[col])));
                out[(size_t)m * N_dn + col] = f32_to_bf16(std::fma(out_sh, sh_gate[m], sum));
            } else {
                const float out_sh = bf16_to_f32(sh_out_ext[(size_t)m * N_dn + col]);
                out[(size_t)m * N_dn + col] = f32_to_bf16(sum + out_sh * sh_gate[m]);
            }
        }
    }
}

// Single-pass M=9..16 grouped kernel simulator (counting weight reads per unique expert!).
static void sim_moe_m16_single_pass(const std::vector<uint16_t>& X_rot,
                                    const MockX4Tensor& eg, const MockX4Tensor& ed,
                                    const MockX4Tensor& sh_gu, const MockX4Tensor& sh_dn,
                                    const std::vector<int8_t>& ed_signs,
                                    const std::vector<int32_t>& ids,
                                    const std::vector<float>& wts,
                                    const std::vector<float>& sh_gate,
                                    const std::vector<uint16_t>& sh_out_ext,
                                    bool fold_sh, int M, int top_k, int gs,
                                    std::vector<uint16_t>& out,
                                    int& gu_weight_passes, int& dn_weight_passes) {
    const int P = M * top_k;
    const int K_gu = eg.K, I = eg.N / 2, K_dn = ed.K, N_dn = ed.N;
    const int n_blk_gu = K_gu >> 7;
    const int n_blk_dn = K_dn >> 7;
    const int n_half_dn = (n_blk_dn + 1) >> 1;

    auto grp = sim_moe_group_m16(ids, P, eg.E, top_k, gs);
    std::vector<uint16_t> out_act((size_t)(P + (fold_sh ? M : 0)) * I, 0);
    gu_weight_passes = 0;
    dn_weight_passes = 0;

    // 1. Grouped Gate+Up+SiLU (one weight read per unique expert + 1 for folded shared)
    const int total_u = fold_sh ? (P + 1) : P;
    for (int u = 0; u < total_u; ++u) {
        const bool is_sh = fold_sh && (u == 0);
        const int gu_idx = fold_sh ? (u - 1) : u;
        int e = -1;
        uint32_t mask = 0u, slot_lo = 0u, slot_hi = 0u;
        if (is_sh) {
            mask = (1u << M) - 1u;
        } else {
            e = grp[gu_idx];
            if (e < 0) continue;
            mask    = (uint32_t)grp[gs + gu_idx];
            slot_lo = (uint32_t)grp[2 * gs + gu_idx];
            slot_hi = (uint32_t)grp[3 * gs + gu_idx];
        }
        ++gu_weight_passes;
        const bool has_lo = (mask & 0xFFu) != 0u;
        const bool has_hi = (mask >> 8) != 0u;
        const MockX4Tensor& wt = is_sh ? sh_gu : eg;
        const int ew = is_sh ? 0 : e;

        for (int col = 0; col < I; ++col) {
            float slm[4][2][16] = {};
            for (int ks = 0; ks < 4; ++ks) {
                for (int is_up = 0; is_up < 2; ++is_up) {
                    const int cw = is_up * I + col;
                    float acc0[8] = {}, acc1[8] = {};
                    for (int blk = ks; blk < n_blk_gu; blk += 4) {
                        for (int half_i = 0; half_i < 2; ++half_i) {
                            const int kb = blk * 2 + half_i;
                            for (int g = 0; g < 4; ++g) {
                                const int k0 = kb * 64 + g * 16;
                                uint8_t q16[16];
                                for (int j = 0; j < 16; ++j) q16[j] = wt.q[((size_t)ew * K_gu + k0 + j) * wt.N + cw];
                                const float sc = (float)(wt.u[((size_t)ew * (K_gu / 16) + kb * 4 + g) * wt.N + cw] + 1u);
                                if (has_lo) {
                                    for (int t = 0; t < std::min(8, M); ++t)
                                        acc0[t] = std::fma(sc, xmx_x4_k16_dot(&X_rot[(size_t)t * K_gu + k0], q16), acc0[t]);
                                }
                                if (has_hi) {
                                    for (int t = 0; t < std::max(0, M - 8); ++t)
                                        acc1[t] = std::fma(sc, xmx_x4_k16_dot(&X_rot[(size_t)(8 + t) * K_gu + k0], q16), acc1[t]);
                                }
                            }
                        }
                    }
                    for (int t = 0; t < 8; ++t) { slm[ks][is_up][t] = acc0[t]; slm[ks][is_up][8 + t] = acc1[t]; }
                }
            }
            for (int t = 0; t < M; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float tg = slm[0][0][t] + slm[1][0][t] + slm[2][0][t] + slm[3][0][t];
                const float tu = slm[0][1][t] + slm[1][1][t] + slm[2][1][t] + slm[3][1][t];
                float gv = std::fma(tg, wt.d[(size_t)ew * wt.N + col], wt.b[(size_t)ew * wt.N + col]);
                float uv = std::fma(tu, wt.d[(size_t)ew * wt.N + I + col], wt.b[(size_t)ew * wt.N + I + col]);
                if (is_sh) {
                    gv = bf16_to_f32(f32_to_bf16(gv));
                    uv = bf16_to_f32(f32_to_bf16(uv));
                    out_act[(size_t)(P + t) * I + col] = f32_to_bf16((gv / (1.0f + std::exp(-gv))) * uv);
                } else {
                    const uint32_t sl = (t < 8) ? ((slot_lo >> (4 * t)) & 0xFu) : ((slot_hi >> (4 * (t - 8))) & 0xFu);
                    out_act[(size_t)(t * top_k + (int)sl) * I + col] = f32_to_bf16((gv / (1.0f + std::exp(-gv))) * uv);
                }
            }
        }
    }

    // 2. FWHT-128 on OutAct
    std::vector<uint16_t> act_rot;
    fwht128_rows_bf16(out_act, ed_signs, act_rot, P + (fold_sh ? M : 0), K_dn);

    // 3. Grouped Down + Reduce + Shared Add
    int n_grp = 0;
    for (int i = 0; i < P; ++i) if (grp[i] >= 0) ++n_grp;
    dn_weight_passes = n_grp + (fold_sh ? 1 : 0);

    out.assign((size_t)M * N_dn, 0);
    for (int col = 0; col < N_dn; ++col) {
        std::vector<float> slm_val(2 * 16 * top_k, 0.0f);
        float slm_sh[2][16] = {};
        std::vector<int32_t> slm_e(16 * top_k, -1);

        const int n_items = fold_sh ? (n_grp + 1) : n_grp;
        for (int item = 0; item < n_items; ++item) {
            const bool is_sh = fold_sh && (item == 0);
            const int gu_idx = fold_sh ? (item - 1) : item;
            const int e = is_sh ? 0 : grp[gu_idx];
            const uint32_t mask    = is_sh ? ((1u << M) - 1u) : (uint32_t)grp[gs + gu_idx];
            const uint32_t slot_lo = is_sh ? 0u : (uint32_t)grp[2 * gs + gu_idx];
            const uint32_t slot_hi = is_sh ? 0u : (uint32_t)grp[3 * gs + gu_idx];
            const bool has_lo = (mask & 0xFFu) != 0u;
            const bool has_hi = (mask >> 8) != 0u;
            const MockX4Tensor& wt = is_sh ? sh_dn : ed;

            for (int ks = 0; ks < 2; ++ks) {
                const int b0 = ks * n_half_dn;
                const int b1 = (ks == 0) ? n_half_dn : n_blk_dn;
                float acc0[8] = {}, acc1[8] = {};
                for (int blk = b0; blk < b1; ++blk) {
                    for (int half_i = 0; half_i < 2; ++half_i) {
                        const int kb = blk * 2 + half_i;
                        for (int g = 0; g < 4; ++g) {
                            const int k0 = kb * 64 + g * 16;
                            uint8_t q16[16];
                            for (int j = 0; j < 16; ++j) q16[j] = wt.q[((size_t)e * K_dn + k0 + j) * N_dn + col];
                            const float sc = (float)(wt.u[((size_t)e * (K_dn / 16) + kb * 4 + g) * N_dn + col] + 1u);
                            if (has_lo) {
                                for (int t = 0; t < std::min(8, M); ++t) {
                                    if (!((mask >> t) & 1u)) continue;
                                    const int row = is_sh ? (P + t) : (t * top_k + (int)((slot_lo >> (4 * t)) & 0xFu));
                                    acc0[t] = std::fma(sc, xmx_x4_k16_dot(&act_rot[(size_t)row * K_dn + k0], q16), acc0[t]);
                                }
                            }
                            if (has_hi) {
                                for (int t = 0; t < std::max(0, M - 8); ++t) {
                                    if (!((mask >> (8 + t)) & 1u)) continue;
                                    const int row = is_sh ? (P + 8 + t) : ((8 + t) * top_k + (int)((slot_hi >> (4 * t)) & 0xFu));
                                    acc1[t] = std::fma(sc, xmx_x4_k16_dot(&act_rot[(size_t)row * K_dn + k0], q16), acc1[t]);
                                }
                            }
                        }
                    }
                }
                if (is_sh) {
                    for (int t = 0; t < std::min(8, M); ++t) slm_sh[ks][t] = acc0[t];
                    for (int t = 0; t < std::max(0, M - 8); ++t) slm_sh[ks][8 + t] = acc1[t];
                } else {
                    if (has_lo) {
                        for (int t = 0; t < 8; ++t) if ((mask >> t) & 1u) {
                            const int k = (int)((slot_lo >> (4 * t)) & 0xFu);
                            slm_val[(ks * 16 + t) * top_k + k] = acc0[t];
                            if (ks == 0) slm_e[t * top_k + k] = e;
                        }
                    }
                    if (has_hi) {
                        for (int t = 0; t < 8; ++t) if ((mask >> (8 + t)) & 1u) {
                            const int k = (int)((slot_hi >> (4 * t)) & 0xFu);
                            slm_val[(ks * 16 + 8 + t) * top_k + k] = acc1[t];
                            if (ks == 0) slm_e[(8 + t) * top_k + k] = e;
                        }
                    }
                }
            }
        }

        for (int t = 0; t < M; ++t) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const int e = fold_sh ? slm_e[t * top_k + k] : ids[t * top_k + k];
                if (e >= 0 && e < ed.E) {
                    const float tot = slm_val[(0 * 16 + t) * top_k + k] + slm_val[(1 * 16 + t) * top_k + k];
                    const float out_e = bf16_to_f32(f32_to_bf16(std::fma(tot, ed.d[(size_t)e * N_dn + col], ed.b[(size_t)e * N_dn + col])));
                    if (fold_sh) sum = std::fma(out_e, wts[t * top_k + k], sum);
                    else         sum += out_e * wts[t * top_k + k];
                }
            }
            if (fold_sh) {
                const float tot_sh = slm_sh[0][t] + slm_sh[1][t];
                const float out_sh = bf16_to_f32(f32_to_bf16(std::fma(tot_sh, sh_dn.d[col], sh_dn.b[col])));
                out[(size_t)t * N_dn + col] = f32_to_bf16(std::fma(out_sh, sh_gate[t], sum));
            } else {
                const float out_sh = bf16_to_f32(sh_out_ext[(size_t)t * N_dn + col]);
                out[(size_t)t * N_dn + col] = f32_to_bf16(sum + out_sh * sh_gate[t]);
            }
        }
    }
}

static void test_moe_m16_bit_exact_parity() {
    std::mt19937 rng(777);
    const int E = 32, K_gu = 256, I = 128, N_dn = 32;
    auto eg    = make_x4(E, 2 * I, K_gu, rng);
    auto ed    = make_x4(E, N_dn, I, rng);
    auto sh_gu = make_x4(1, 2 * I, K_gu, rng);
    auto sh_dn = make_x4(1, N_dn, I, rng);
    auto ed_signs = make_signs(I, rng);

    for (bool fold_sh : {false, true}) {
        bool ok = true;
        int total_saved_passes = 0;
        for (int M : {9, 13, 16}) {
            const int top_k = 8, gs = 128;
            auto X_rot = make_bf16((size_t)M * K_gu, rng, 0.3f);
            auto sh_out = make_bf16((size_t)M * N_dn, rng, 0.3f);
            auto wts = make_f32((size_t)M * top_k, rng, 0.05f, 0.3f);
            auto sh_gate = make_f32((size_t)M, rng, 0.1f, 0.9f);

            // Mix hot shared experts (cnt == M across both halves), lo-only, hi-only, and unique experts!
            std::vector<int32_t> ids(M * top_k);
            for (int t = 0; t < M; ++t) {
                ids[t * 8 + 0] = 0;                            // all M tokens (cnt == M!)
                ids[t * 8 + 1] = (t < 8) ? 1 : 2;              // lo-only vs hi-only
                std::set<int> used = {ids[t * 8 + 0], ids[t * 8 + 1]};
                for (int k = 2; k < 8; ++k) {
                    int e;
                    do { e = 3 + (int)(rng() % (E - 3)); } while (used.count(e));
                    used.insert(e);
                    ids[t * 8 + k] = e;
                }
            }

            std::vector<uint16_t> ref_out, sp_out;
            int gu_passes = 0, dn_passes = 0;
            sim_moe_m1_serial(X_rot, eg, ed, sh_gu, sh_dn, ed_signs, ids, wts, sh_gate, sh_out,
                              fold_sh, M, top_k, ref_out);
            sim_moe_m16_single_pass(X_rot, eg, ed, sh_gu, sh_dn, ed_signs, ids, wts, sh_gate, sh_out,
                                    fold_sh, M, top_k, gs, sp_out, gu_passes, dn_passes);
            if (ref_out != sp_out) ok = false;

            // Verify single-pass read count == unique active experts (+1 if folded shared), strictly < 2-slice!
            std::set<int32_t> uniq_all, uniq_lo, uniq_hi;
            for (int t = 0; t < M; ++t)
                for (int k = 0; k < top_k; ++k) {
                    uniq_all.insert(ids[t * 8 + k]);
                    if (t < 8) uniq_lo.insert(ids[t * 8 + k]);
                    else       uniq_hi.insert(ids[t * 8 + k]);
                }
            const int expect_passes = (int)uniq_all.size() + (fold_sh ? 1 : 0);
            const int two_slice_passes = (int)uniq_lo.size() + (int)uniq_hi.size() + (fold_sh ? 2 : 0);
            if (gu_passes != expect_passes || dn_passes != expect_passes) ok = false;
            total_saved_passes += (two_slice_passes - expect_passes);
        }
        check(ok && total_saved_passes > 0,
              std::string("moe_m16_single_pass (") + (fold_sh ? "XeBit4.3 shared-folded" : "XeBit4.9 routed-only") +
              "): 0-ULP bit-exact with M=1 serial & 1x weight reads (saved " +
              std::to_string(total_saved_passes) + " expert weight passes across M={9,13,16})");
    }
}

// =========================================================================
// Test 5: Single-Pass M=9..16 W8A16 Decode HC (sk4_m16 + up_fast_sk4_m16) vs M=1 serial
// =========================================================================
static float i8_bf16_k16_dot(const uint16_t* a16, const int8_t* w16) {
    float acc = 0.0f;
    for (int j = 0; j < 16; ++j) acc += bf16_to_f32(a16[j]) * bf16_to_f32(f32_to_bf16((float)w16[j]));
    return acc;
}

static void sim_hc_sk4(const std::vector<uint16_t>& hn,        // [M, 4*H] BF16
                       const std::vector<int8_t>&   w_dn,      // [K_lr, 4*H] INT8
                       const std::vector<float>&    sc_dn,     // [K_lr] FP32
                       const std::vector<float>&    part_inj,  // [M, 4, 4] FP32
                       const std::vector<int8_t>&   w_up,      // [4*H, K_lr] INT8
                       const std::vector<float>&    sc_up,     // [4*H] FP32
                       const std::vector<int8_t>&   rot_signs, // [H] int8
                       int M, int H, int K_lr, int part_stride_rows,
                       std::vector<float>&    inj_out,
                       std::vector<uint16_t>& mixed_out,
                       std::vector<uint16_t>& rot_out,
                       int& dn_w_reads, int& up_w_reads) {
    const int K = 4 * H;
    const int k32_tot = K >> 5;
    // 1. inj_out
    inj_out.resize((size_t)M * 4);
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < 4; ++s) {
            const float t = part_inj[(size_t)m * 16 + s + 0] + part_inj[(size_t)m * 16 + s + 4]
                          + part_inj[(size_t)m * 16 + s + 8] + part_inj[(size_t)m * 16 + s + 12];
            inj_out[(size_t)m * 4 + s] = 2.0f / (1.0f + std::exp(-(t * 0.25f)));
        }
    }
    // 2. hc_down_w8a16_dec_sk4[_m16]
    std::vector<float> part_buf((size_t)4 * part_stride_rows * K_lr, 0.0f);
    dn_w_reads = 0;
    for (int col = 0; col < K_lr; ++col) {
        for (int s = 0; s < 4; ++s) {
            const int kb_s0 = (s * k32_tot) >> 2;
            const int kb_s1 = ((s + 1) * k32_tot) >> 2;
            const int k32_str = kb_s1 - kb_s0;
            float s_acc[16][8] = {};
            for (int sg = 0; sg < 8; ++sg) {
                const int kb_sg0 = kb_s0 + ((sg * k32_str) >> 3);
                const int kb_sg1 = kb_s0 + (((sg + 1) * k32_str) >> 3);
                for (int kb = kb_sg0; kb < kb_sg1; ++kb) {
                    if (col == 0) ++dn_w_reads; // count weight tile reads once
                    for (int r = 0; r < M; ++r) {
                        s_acc[r][sg] += i8_bf16_k16_dot(&hn[(size_t)r * K + kb * 32],      &w_dn[(size_t)col * K + kb * 32]);
                        s_acc[r][sg] += i8_bf16_k16_dot(&hn[(size_t)r * K + kb * 32 + 16], &w_dn[(size_t)col * K + kb * 32 + 16]);
                    }
                }
            }
            for (int r = 0; r < M; ++r) {
                float sum = 0.0f;
                for (int sg = 0; sg < 8; ++sg) sum += s_acc[r][sg];
                part_buf[((size_t)s * part_stride_rows + r) * K_lr + col] = sum;
            }
        }
    }
    // 3. Cooperative Split-K4 reduce + SiLU -> A_blk
    std::vector<uint16_t> y_lr((size_t)M * K_lr, 0);
    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < K_lr; ++k) {
            const float sc = sc_dn[k] * 0.25f;
            float sum = part_buf[((size_t)0 * part_stride_rows + r) * K_lr + k];
            sum += part_buf[((size_t)1 * part_stride_rows + r) * K_lr + k];
            sum += part_buf[((size_t)2 * part_stride_rows + r) * K_lr + k];
            sum += part_buf[((size_t)3 * part_stride_rows + r) * K_lr + k];
            const float x = sum * sc;
            y_lr[(size_t)r * K_lr + k] = f32_to_bf16(x / (1.0f + std::exp(-x)));
        }
    }
    // 4. hc_up_w8a16_dec_fast_sk4[_m16] + 4-stream mix
    const int nkb = K_lr >> 5;
    mixed_out.assign((size_t)M * H, 0);
    up_w_reads = 0;
    for (int d = 0; d < H; ++d) {
        float mix[4][16] = {};
        for (int s = 0; s < 4; ++s) {
            const int col_s = s * H + d;
            float acc[16] = {};
            for (int kb = 0; kb < nkb; ++kb) {
                if (d == 0) ++up_w_reads;
                for (int r = 0; r < M; ++r) {
                    acc[r] += i8_bf16_k16_dot(&y_lr[(size_t)r * K_lr + kb * 32],      &w_up[(size_t)col_s * K_lr + kb * 32]);
                    acc[r] += i8_bf16_k16_dot(&y_lr[(size_t)r * K_lr + kb * 32 + 16], &w_up[(size_t)col_s * K_lr + kb * 32 + 16]);
                }
            }
            for (int r = 0; r < M; ++r) {
                const float u = acc[r] * sc_up[col_s];
                const float g = 1.0f / (1.0f + std::exp(-u));
                mix[s][r] = g * bf16_to_f32(hn[(size_t)r * K + col_s]);
            }
        }
        for (int r = 0; r < M; ++r) {
            const float tot = ((mix[0][r] + mix[1][r]) + mix[2][r]) + mix[3][r];
            mixed_out[(size_t)r * H + d] = f32_to_bf16(tot * 0.25f);
        }
    }
    // 5. Optional fused FWHT-128 rot_out across all M rows
    fwht128_rows_bf16(mixed_out, rot_signs, rot_out, M, H);
}

static void test_hc_w8a16_m16_parity() {
    std::mt19937 rng(2026);
    const int H = 256; // 4*H = 1024, divisible by 128 and 32*4
    for (int K_lr : {256, 320}) {
        std::vector<int8_t> w_dn((size_t)K_lr * 4 * H), w_up((size_t)4 * H * K_lr);
        for (auto& v : w_dn) v = (int8_t)((int)(rng() % 255) - 127);
        for (auto& v : w_up) v = (int8_t)((int)(rng() % 255) - 127);
        auto sc_dn = make_f32(K_lr, rng, 0.001f, 0.02f);
        auto sc_up = make_f32(4 * H, rng, 0.001f, 0.02f);
        auto rot_signs = make_signs(H, rng);

        bool ok = true;
        for (int M : {9, 12, 15, 16}) {
            auto hn = make_bf16((size_t)M * 4 * H, rng, 0.5f);
            auto part_inj = make_f32((size_t)M * 16, rng, -1.0f, 1.0f);

            std::vector<float> inj16;
            std::vector<uint16_t> mix16, rot16;
            int dn_r16 = 0, up_r16 = 0;
            sim_hc_sk4(hn, w_dn, sc_dn, part_inj, w_up, sc_up, rot_signs,
                       M, H, K_lr, 16, inj16, mix16, rot16, dn_r16, up_r16);

            // Verify weight reads == 1x (same as a single M=1 pass, NOT 2x!)
            int dn_r1_ref = 0, up_r1_ref = 0;
            for (int r = 0; r < M; ++r) {
                std::vector<uint16_t> hn1(hn.begin() + (size_t)r * 4 * H, hn.begin() + (size_t)(r + 1) * 4 * H);
                std::vector<float> pinj1(part_inj.begin() + (size_t)r * 16, part_inj.begin() + (size_t)(r + 1) * 16);
                std::vector<float> inj1;
                std::vector<uint16_t> mix1, rot1;
                sim_hc_sk4(hn1, w_dn, sc_dn, pinj1, w_up, sc_up, rot_signs,
                           1, H, K_lr, 8, inj1, mix1, rot1, dn_r1_ref, up_r1_ref);
                for (int s = 0; s < 4; ++s)
                    if (f32_bits(inj16[(size_t)r * 4 + s]) != f32_bits(inj1[s])) ok = false;
                for (int d = 0; d < H; ++d) {
                    if (mix16[(size_t)r * H + d] != mix1[d]) ok = false;
                    if (rot16[(size_t)r * H + d] != rot1[d]) ok = false;
                }
            }
            if (dn_r16 != dn_r1_ref || up_r16 != up_r1_ref) ok = false;
        }
        check(ok, "hc_w8a16_sk4_m16 (K_lr=" + std::to_string(K_lr) +
                  "): 0-ULP bit-exact inj_out/mixed_out/rot_out with M=1 serial & 1x weight reads");
    }
}

} // namespace

int main() {
    test_moe_group_m16();
    test_router_gemv_m16_parity();
    test_moe_m16_bit_exact_parity();
    test_hc_w8a16_m16_parity();
    if (g_fail > 0) {
        std::printf("\nFAILED %d checks!\n", g_fail);
        return 1;
    }
    std::printf("\nALL M=9..16 SINGLE-PASS CPU BIT-EXACT PARITY CHECKS PASSED!\n");
    return 0;
}
