// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/muse_tree_spec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

using namespace xe2;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static void test_step_meta_layout() {
    static_assert(sizeof(MuseStepMeta) == 264, "MuseStepMeta must be 264 bytes to match OpenCL C struct");
    static_assert(offsetof(MuseStepMeta, pos0) == 0);
    static_assert(offsetof(MuseStepMeta, is_tree) == 4);
    static_assert(offsetof(MuseStepMeta, depths) == 8);
    static_assert(offsetof(MuseStepMeta, anc_mask) == 136);

    MuseStepMeta meta{};
    meta.fill_linear(123, 8);
    CHECK(meta.pos0 == 123);
    CHECK(meta.is_tree == 0);
    for (int i = 0; i < 8; ++i) {
        CHECK(meta.depths[i] == i);
        CHECK(meta.anc_mask[i] == ((2u << i) - 1u));
    }
    CHECK(meta.anc_mask[31] == 0xFFFFFFFFu || meta.anc_mask[8] == 0u);
    std::printf("[ok] MuseStepMeta layout & fill_linear\n");
}

static void test_gumbel_moments_and_determinism() {
    const uint64_t s1 = muse_splitmix64(42ULL);
    const uint64_t s2 = muse_splitmix64(43ULL);
    const uint64_t pk1 = muse_gumbel_pos_key(s1, 100);
    const uint64_t pk2 = muse_gumbel_pos_key(s1, 101);
    const uint64_t pk3 = muse_gumbel_pos_key(s2, 100);
    CHECK(pk1 != pk2);
    CHECK(pk1 != pk3);
    CHECK(muse_gumbel_noise(pk1, 7) == muse_gumbel_noise(pk1, 7));
    CHECK(muse_gumbel_noise(pk1, 7) != muse_gumbel_noise(pk1, 8));

    constexpr int N = 200000;
    double sum = 0.0, sum2 = 0.0;
    for (int i = 0; i < N; ++i) {
        const double g = static_cast<double>(muse_gumbel_noise(pk1, i));
        CHECK(std::isfinite(g));
        sum += g;
        sum2 += g * g;
    }
    const double mean = sum / N;
    const double var = sum2 / N - mean * mean;
    // Standard Gumbel(0, 1): E[G] = gamma ≈ 0.57721566, Var[G] = pi^2 / 6 ≈ 1.644934
    CHECK(std::fabs(mean - 0.57721566) < 0.015);
    CHECK(std::fabs(var - 1.644934) < 0.04);
    std::printf("[ok] Gumbel(0,1) moments: mean=%.4f (0.5772), var=%.4f (1.6449)\n", mean, var);
}

static void test_coupled_gumbel_exact_distribution() {
    // 100-vocab distribution with T=1.0, top_p=0.95, top_k=64 (Meta Muse model-card sampling).
    constexpr int V = 100;
    std::vector<float> logits(V, -20.0f);
    logits[5]  = 3.2f;
    logits[17] = 2.7f;
    logits[23] = 2.1f;
    logits[41] = 1.6f;
    logits[59] = 0.9f;
    logits[72] = 0.2f;
    logits[88] = -0.3f;
    for (int i = 0; i < V; ++i) {
        if (logits[i] < -10.0f) logits[i] = -6.0f - 0.05f * static_cast<float>(i);
    }

    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = 64;
    sp.min_p = 0.0f;

    // Build exact top-64 array (intentionally shuffled to verify order invariance).
    std::vector<std::pair<float, int>> pairs;
    pairs.reserve(V);
    for (int i = 0; i < V; ++i) pairs.emplace_back(logits[i], i);
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    std::vector<float> tk_val(64);
    std::vector<int> tk_idx(64);
    for (int i = 0; i < 64; ++i) {
        const int src = (i * 17 + 5) % 64;
        tk_val[i] = pairs[src].first;
        tk_idx[i] = pairs[src].second;
    }

    // Exact reference probabilities after top_k=64 + top_p=0.95.
    std::vector<std::pair<int, float>> support;
    float mx = 0.0f;
    muse_filter_topk_support(tk_val.data(), tk_idx.data(), 64, sp, support, mx);
    double z = 0.0;
    for (const auto& [id, lv] : support) z += std::exp(static_cast<double>(lv - mx) / sp.temperature);
    std::vector<double> ref_p(V, 0.0);
    for (const auto& [id, lv] : support) ref_p[id] = std::exp(static_cast<double>(lv - mx) / sp.temperature) / z;

    // Verify 100% bit-exact parity between topk and full-vocab coupled Gumbel-Max across 50,000 draws
    // AND verify empirical frequencies match exact ref_p!
    constexpr int TRIALS = 50000;
    std::vector<int> counts(V, 0);
    for (int t = 0; t < TRIALS; ++t) {
        const uint64_t sk = muse_splitmix64(100000ULL + static_cast<uint64_t>(t));
        const int y_tk = muse_sample_coupled_gumbel_topk(tk_val.data(), tk_idx.data(), 64, sp, sk, 77);
        const int y_fl = muse_sample_coupled_gumbel_full(logits.data(), V, sp, sk, 77);
        CHECK(y_tk == y_fl);
        CHECK(y_tk >= 0 && y_tk < V);
        CHECK(ref_p[y_tk] > 0.0); // never samples outside top_p/top_k support!
        counts[y_tk]++;
    }

    double max_err = 0.0;
    for (int v = 0; v < V; ++v) {
        const double emp = static_cast<double>(counts[v]) / TRIALS;
        const double err = std::fabs(emp - ref_p[v]);
        if (err > max_err) max_err = err;
        const double se = std::sqrt(std::max(ref_p[v] * (1.0 - ref_p[v]), 1e-6) / TRIALS);
        CHECK(err < 4.5 * se + 1e-4);
    }
    std::printf("[ok] Coupled Gumbel-Max exactness (T=1.0, P=0.95, K=64): topk==full 50K/50K, max_p_err=%.5f\n",
                max_err);
}

static void test_tree_builder_invariants() {
    constexpr int K = 6;
    constexpr int TOPK = 8;
    constexpr int RANK = 4;
    constexpr int V = 32;

    std::vector<int> cand_id(K * TOPK);
    std::vector<float> unary(K * TOPK);
    for (int d = 0; d < K; ++d) {
        for (int c = 0; c < TOPK; ++c) {
            cand_id[d * TOPK + c] = (d * 3 + c) % V;
            unary[d * TOPK + c] = 3.0f - 0.55f * static_cast<float>(c);
        }
    }
    std::vector<uint16_t> sel_h(K * RANK, f32_to_bf16(0.25f));
    std::vector<uint16_t> pred_cb(V * RANK, f32_to_bf16(0.2f));
    std::vector<uint16_t> succ_cb(V * RANK, f32_to_bf16(0.2f));

    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = 64;

    for (bool noisy : {false, true}) {
        for (int tw : {1, 7, 15, 23, 31}) {
            MuseTreePlan plan;
            muse_build_dflash_tree(3, 50, K, tw, cand_id.data(), unary.data(), TOPK,
                                   sel_h.data(), pred_cb.data(), succ_cb.data(), RANK, V,
                                   sp, 1.0f, noisy, muse_splitmix64(999ULL), plan);
            CHECK(plan.num_nodes == tw + 1);
            CHECK(plan.tokens[0] == 3);
            CHECK(plan.parents[0] == -1);
            CHECK(plan.depths[0] == 0);
            CHECK(plan.anc_mask[0] == 1u);
            for (int i = 1; i < plan.num_nodes; ++i) {
                const int p = plan.parents[i];
                CHECK(p >= 0 && p < i);
                CHECK(plan.depths[i] == plan.depths[p] + 1);
                CHECK(plan.depths[i] <= K);
                CHECK(plan.anc_mask[i] == (plan.anc_mask[p] | (1u << static_cast<unsigned>(i))));
                CHECK((plan.anc_mask[i] & 1u) == 1u);
                // No duplicate sibling tokens under the same parent
                for (int j = p + 1; j < i; ++j) {
                    if (plan.parents[j] == p) {
                        CHECK(plan.tokens[j] != plan.tokens[i]);
                    }
                }
            }
            MuseStepMeta meta{};
            plan.fill_step_meta(50, meta);
            CHECK(meta.pos0 == 50);
            CHECK(meta.is_tree == (plan.is_linear_chain() ? 0 : 1));
            for (int i = 0; i < plan.num_nodes; ++i) {
                CHECK(meta.depths[i] == plan.depths[i]);
                CHECK(meta.anc_mask[i] == plan.anc_mask[i]);
            }
        }
    }
    std::printf("[ok] muse_build_dflash_tree topological/anc_mask/sibling invariants\n");
}

static void test_end_to_end_serial_vs_tree_ndiff0() {
    // Deterministic synthetic Markov target LM (V=32) + imperfect drafter (perturbed logits).
    // Verify bit-exact ndiff=0 across serial M=1, linear chain, un-noised tree, and Gumbel-noised tree
    // at T=1.0, top_p=0.95, top_k=16, AND confirm Gumbel-noised tree achieves higher tok/round!
    constexpr int V = 32;
    constexpr int TOPK = 16;
    constexpr int STEPS = 200;
    constexpr int K_DEPTH = 8;

    auto target_logits = [&](int prev_tok, int pos) {
        std::array<float, V> out{};
        for (int v = 0; v < V; ++v) {
            const uint64_t h = muse_splitmix64(static_cast<uint64_t>(prev_tok) * 1315423911ULL ^
                                               static_cast<uint64_t>(pos) * 2654435761ULL ^
                                               static_cast<uint64_t>(v));
            const float u = static_cast<float>((h >> 40) & 0xFFFFFFu) / static_cast<float>(1u << 24);
            out[v] = -2.0f + 1.8f * u;
        }
        // 3 plausible continuations per state (typical T=1.0 entropy!)
        out[(prev_tok + 1) % V] += 2.8f;
        out[(prev_tok + 5) % V] += 2.3f;
        out[(prev_tok + 11) % V] += 1.9f;
        return out;
    };

    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = TOPK;
    sp.seed = 2026ULL;
    const uint64_t seed_key = muse_splitmix64(sp.seed ^ 0x4d75736547756d62ULL);

    auto sample_target_at = [&](int tok, int abs_pos) {
        const auto lg = target_logits(tok, abs_pos);
        return muse_sample_coupled_gumbel_full(lg.data(), V, sp, seed_key, abs_pos);
    };

    // 1. Reference pure M=1 serial sequence
    std::vector<int> ref_seq;
    ref_seq.reserve(STEPS);
    int cur = 7;
    for (int p = 0; p < STEPS; ++p) {
        cur = sample_target_at(cur, p);
        ref_seq.push_back(cur);
    }

    // Helper: run tree speculation with given (tree_width, use_tree_noise)
    auto run_tree = [&](int tw, bool use_noise) -> double {
        std::vector<int> out;
        out.reserve(STEPS);
        int anchor = 7;
        int pos = 0;
        int rounds = 0;
        while (pos < STEPS) {
            // Drafter sees slightly perturbed unary logits at each depth around the chain from anchor
            std::vector<int> cand_id(K_DEPTH * TOPK);
            std::vector<float> unary(K_DEPTH * TOPK);
            int d_tok = anchor;
            for (int d = 0; d < K_DEPTH; ++d) {
                auto lg = target_logits(d_tok, pos + d);
                // Add small draft mismatch noise
                std::vector<std::pair<float, int>> pvec;
                pvec.reserve(V);
                for (int v = 0; v < V; ++v) {
                    const uint64_t h = muse_splitmix64(static_cast<uint64_t>(pos + d) * 97ULL + static_cast<uint64_t>(v) * 31ULL);
                    const float eps = (static_cast<float>((h >> 40) & 0xFFFFu) / 65536.0f - 0.5f) * 0.6f;
                    pvec.emplace_back(lg[v] + eps, v);
                }
                std::sort(pvec.begin(), pvec.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first;
                });
                for (int c = 0; c < TOPK; ++c) {
                    unary[d * TOPK + c] = pvec[c].first;
                    cand_id[d * TOPK + c] = pvec[c].second;
                }
                d_tok = pvec[0].second;
            }

            MuseTreePlan plan;
            muse_build_dflash_tree(anchor, pos, K_DEPTH, tw,
                                   cand_id.data(), unary.data(), TOPK,
                                   nullptr, nullptr, nullptr, 0, V,
                                   sp, 1.0f, use_noise, seed_key, plan);

            const auto vr = muse_verify_tree_walk(plan, pos, [&](int node, int abs_pos) {
                return sample_target_at(plan.tokens[node], abs_pos);
            });
            for (int i = 0; i < vr.n_acc && static_cast<int>(out.size()) < STEPS; ++i) {
                out.push_back(vr.accepted_tokens[i]);
                ++pos;
            }
            if (static_cast<int>(out.size()) < STEPS) {
                out.push_back(vr.bonus);
                ++pos;
            }
            anchor = out.back();
            ++rounds;
        }
        CHECK(out == ref_seq);
        return static_cast<double>(STEPS) / static_cast<double>(rounds);
    };

    auto run_tree_tuned = [&](int tw, float t_tree, float slope) -> double {
        std::vector<int> out;
        out.reserve(STEPS);
        int anchor = 7;
        int pos = 0;
        int rounds = 0;
        while (pos < STEPS) {
            std::vector<int> cand_id(K_DEPTH * TOPK);
            std::vector<float> unary(K_DEPTH * TOPK);
            int d_tok = anchor;
            for (int d = 0; d < K_DEPTH; ++d) {
                auto lg = target_logits(d_tok, pos + d);
                std::vector<std::pair<float, int>> pvec;
                pvec.reserve(V);
                for (int v = 0; v < V; ++v) {
                    const uint64_t h = muse_splitmix64(static_cast<uint64_t>(pos + d) * 97ULL + static_cast<uint64_t>(v) * 31ULL);
                    const float eps = (static_cast<float>((h >> 40) & 0xFFFFu) / 65536.0f - 0.5f) * 0.6f;
                    pvec.emplace_back(lg[v] + eps, v);
                }
                std::sort(pvec.begin(), pvec.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first;
                });
                for (int c = 0; c < TOPK; ++c) {
                    unary[d * TOPK + c] = pvec[c].first;
                    cand_id[d * TOPK + c] = pvec[c].second;
                }
                d_tok = pvec[0].second;
            }
            MuseTreePlan plan;
            muse_build_dflash_tree(anchor, pos, K_DEPTH, tw,
                                   cand_id.data(), unary.data(), TOPK,
                                   nullptr, nullptr, nullptr, 0, V,
                                   sp, t_tree, /*use_tree_noise=*/true, seed_key, plan, slope);
            const auto vr = muse_verify_tree_walk(plan, pos, [&](int node, int abs_pos) {
                return sample_target_at(plan.tokens[node], abs_pos);
            });
            for (int i = 0; i < vr.n_acc && static_cast<int>(out.size()) < STEPS; ++i) {
                out.push_back(vr.accepted_tokens[i]);
                ++pos;
            }
            if (static_cast<int>(out.size()) < STEPS) {
                out.push_back(vr.bonus);
                ++pos;
            }
            anchor = out.back();
            ++rounds;
        }
        CHECK(out == ref_seq);
        return static_cast<double>(STEPS) / static_cast<double>(rounds);
    };

    const double tpr_tw1_off   = run_tree(1, false);
    const double tpr_tw15_off  = run_tree(15, false);
    const double tpr_tw15_on   = run_tree(15, true);
    const double tpr_tw15_w2   = run_tree_tuned(15, 0.45f, 0.025f);
    const double tpr_tw23_on   = run_tree(23, true);
    CHECK(tpr_tw15_on > tpr_tw1_off);
    CHECK(tpr_tw15_w2 > tpr_tw15_off);
    CHECK(tpr_tw23_on >= tpr_tw15_off);
    std::printf("[ok] E2E ndiff=0 (200 tok @ T=1.0,P=0.95,K=16): tw1=%.2f, tw15(off)=%.2f, tw15(G1.0)=%.2f, tw15(W2-0.45)=%.2f, tw23(G1.0)=%.2f tok/round\n",
                tpr_tw1_off, tpr_tw15_off, tpr_tw15_on, tpr_tw15_w2, tpr_tw23_on);
}

static void test_post_meta_layout() {
    static_assert(sizeof(MusePostMeta) == 144, "MusePostMeta must be 144 bytes to match OpenCL C struct");
    static_assert(offsetof(MusePostMeta, pos0) == 0);
    static_assert(offsetof(MusePostMeta, n_commit) == 4);
    static_assert(offsetof(MusePostMeta, do_compact) == 8);
    static_assert(offsetof(MusePostMeta, reserved) == 12);
    static_assert(offsetof(MusePostMeta, path_nodes) == 16);

    const int32_t path[4] = {0, 2, 5, 9};
    MusePostMeta pm{};
    pm.fill(321, 4, true, path);
    CHECK(pm.pos0 == 321);
    CHECK(pm.n_commit == 4);
    CHECK(pm.do_compact == 1);
    CHECK(pm.path_nodes[0] == 0 && pm.path_nodes[1] == 2 && pm.path_nodes[2] == 5 && pm.path_nodes[3] == 9);
    CHECK(pm.path_nodes[4] == 4);
    std::printf("[ok] MusePostMeta layout & fill\n");
}

int main() {
    test_step_meta_layout();
    test_post_meta_layout();
    test_gumbel_moments_and_determinism();
    test_coupled_gumbel_exact_distribution();
    test_tree_builder_invariants();
    test_end_to_end_serial_vs_tree_ndiff0();
    std::printf("ALL muse_tree_spec_cpu tests PASSED\n");
    return 0;
}
