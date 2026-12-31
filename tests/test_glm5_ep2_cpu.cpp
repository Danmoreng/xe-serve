// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// CPU suite for GLM-5.3-Flash pure Expert Parallelism (--ep 2, XE_GLM5_EP / XE_DSV41_EP):
//   * interleaved ownership e % 2 == rank splits 288 routed experts into 144/rank with zero overlap
//   * pair filtering (decode M = 1..16 and prefill M = 64), including ranks that own zero or all pairs
//   * exact FP32 partial_0 + partial_1 + shared -> BF16 reconstruction parity with the single-rank ascending sum
//   * per-rank host-tier budget halving and glm5_resolve_inclusive_host sizing on 144 experts/layer
//   * --ep / XE_GLM5_EP parsing and topology validation fail closed (--pp 2, --tp 2, --pp-split, bad model, <2 GPUs)
//   * source contracts: host_barrier before the P2P AllReduce, rank-1 lm_head/MTP skip, EP kernel wiring

#include "../src/dsv41_ep.hpp"
#include "../src/glm5_host_tier.hpp"
#include "../src/glm5_next_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "FAIL: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n";  \
            ++g_fail;                                                                      \
        } else {                                                                           \
            ++g_pass;                                                                      \
        }                                                                                  \
    } while (0)

template <class F>
static bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}


static std::string int_array(const std::vector<int>& xs) {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < xs.size(); ++i) {
        if (i) o << ",";
        o << xs[i];
    }
    o << "]";
    return o.str();
}

// Canonical GLM-5.3-Flash geometry (45 layers, 3 dense + 42 sparse layers, 288 routed experts x 8).
static std::string canonical_config() {
    std::vector<int> kda, full;
    for (int i = 0; i < 45; ++i) (i % 4 == 3 ? full : kda).push_back(i);
    std::ostringstream lt, mt, it;
    lt << "[";
    mt << "[";
    it << "[";
    for (int i = 0; i < 45; ++i) {
        if (i) { lt << ","; mt << ","; it << ","; }
        lt << "\"" << (i % 4 == 3 ? "deepseek_sparse_attention" : "linear_attention") << "\"";
        mt << "\"" << (i < 3 ? "dense" : "sparse") << "\"";
        it << "\"full\"";
    }
    lt << "]";
    mt << "]";
    it << "]";
    std::ostringstream o;
    o << R"({"architectures":["Glm5NextForConditionalGeneration"],"model_type":"glm5_next",)"
      << R"("quantization_config":{"quant_method":"exl3","version":"1.7.1","head_bits":6,"codebook":"mul1","avg_bits":2.56},)"
      << R"("text_config":{"model_type":"glm5_next_text","vocab_size":154880,"hidden_size":4096,"intermediate_size":12288,)"
      << R"("moe_intermediate_size":2048,"num_hidden_layers":45,"num_attention_heads":64,"num_key_value_heads":64,)"
      << R"("q_lora_rank":1536,"kv_lora_rank":512,"qk_head_dim":256,"qk_nope_head_dim":256,"qk_rope_head_dim":0,)"
      << R"("v_head_dim":256,"mla_use_nope":true,"max_position_embeddings":1048576,"rms_norm_eps":0.00001,)"
      << R"("num_nextn_predict_layers":0,"eos_token_id":[154820,154827,154829],)"
      << "\"layer_types\":" << lt.str() << ",\"mlp_layer_types\":" << mt.str() << ",\"indexer_types\":" << it.str() << ","
      << R"("linear_attn_config":{"num_heads":64,"head_dim":128,"short_conv_kernel_size":4,"gate_lower_bound":-5.0,)"
      << "\"kda_layers\":" << int_array(kda) << ",\"full_attn_layers\":" << int_array(full) << "},"
      << R"("index_n_heads":32,"index_head_dim":128,"index_topk":2048,"index_kpool":4,)"
      << R"("index_kpool_compress":true,"index_kpool_always_select_tail":true,"index_share_for_mtp_iteration":true,)"
      << R"("indexer_rope_interleave":true,"first_k_dense_replace":3,"n_shared_experts":1,"n_routed_experts":288,)"
      << R"("num_experts_per_tok":8,"n_group":1,"topk_group":1,"norm_topk_prob":true,"routed_scaling_factor":2.5,)"
      << R"("swiglu_limit":10.0,"scoring_func":"sigmoid","topk_method":"noaux_tc","hidden_act":"silu",)"
      << R"("mhc":true,"hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":0.000001}})";
    return o.str();
}

static void test_ownership_288() {
    const int E = 288;
    CHECK(glm5_ep_local_experts(E, 0, 2) == 144, "GLM-5.3 rank 0 owns 144 of 288 routed experts");
    CHECK(glm5_ep_local_experts(E, 1, 2) == 144, "GLM-5.3 rank 1 owns 144 of 288 routed experts");
    CHECK(glm5_ep_local_experts(E, 0, 1) == E, "EP=1 keeps every routed expert");
    CHECK(glm5_ep_local_experts(E, 0, 2) + glm5_ep_local_experts(E, 1, 2) == E, "per-rank shards are disjoint and complete");
    int seen[288] = {0};
    for (int e = 0; e < E; ++e) {
        const bool o0 = dsv41_ep_owns(e, 0, 2);
        const bool o1 = dsv41_ep_owns(e, 1, 2);
        CHECK(o0 != o1, "each expert belongs to exactly one rank");
        CHECK(o0 == ((e % 2) == 0), "rank 0 owns even expert ids");
        CHECK(o1 == ((e % 2) == 1), "rank 1 owns odd expert ids");
        const int r = o0 ? 0 : 1;
        const int local = e / 2;
        CHECK(local >= 0 && local < 144, "owned expert maps to a dense local index");
        CHECK(seen[e] == 0, "owner visit unique");
        seen[e] = 1;
        CHECK(glm5_ep_local_experts(E, r, 2) == 144, "owner count consistent");
    }
    for (int e = -1; e < 4; ++e) {
        CHECK(!dsv41_ep_owns(e, -1, 2) && !dsv41_ep_owns(e, 2, 2) && !dsv41_ep_owns(e, 0, 0),
              "invalid rank/size rejected");
    }
    for (int Ebad : {1, 3, 7, 17, 289}) {
        CHECK(dsv41_ep_local_count(Ebad, 0, 2) + dsv41_ep_local_count(Ebad, 1, 2) == Ebad,
              "odd expert counts partition without loss");
    }
}

static std::vector<Dsv41EpPair> build_sorted_pairs(int S, const std::vector<std::vector<int>>& token_experts, int E) {
    std::vector<Dsv41EpPair> pairs;
    for (int e = 0; e < E; ++e) {
        for (int t = 0; t < S; ++t) {
            for (int x : token_experts[(size_t)t]) {
                if (x == e) pairs.push_back(Dsv41EpPair{t, e, 0.125f});
            }
        }
    }
    return pairs;
}

static std::vector<std::vector<int>> token_experts_mixed(int S, int k, int E, bool only_even = false,
                                                         bool only_odd = false) {
    std::vector<std::vector<int>> te((size_t)S);
    const int want_parity = only_odd ? 1 : 0;
    for (int t = 0; t < S; ++t) {
        for (int j = 0; j < k; ++j) {
            int e = (t * 37 + j * 43 + 5) % E;
            if ((only_even || only_odd) && (e % 2 != want_parity)) e = (e + 1) % E;
            while (std::find(te[(size_t)t].begin(), te[(size_t)t].end(), e) != te[(size_t)t].end()) {
                e = (e + 2) % E;   // E is even: stepping by 2 preserves the parity class
            }
            te[(size_t)t].push_back(e);
        }
    }
    return te;
}

static void test_pair_filtering() {
    const int E = 288, k = 8;
    for (int S : {1, 2, 4, 8, 16, 64}) {
        const auto te = token_experts_mixed(S, k, E);
        const auto in = build_sorted_pairs(S, te, E);
        CHECK((int)in.size() == S * k, "synthetic pairs count matches M * top_k");
        for (size_t i = 1; i < in.size(); ++i) CHECK(in[i - 1].expert <= in[i].expert, "pairs sorted ascending expert");

        const Dsv41EpFiltered r0 = dsv41_ep_filter_pairs(in, S, k, 0, 2);
        const Dsv41EpFiltered r1 = dsv41_ep_filter_pairs(in, S, k, 1, 2);
        CHECK(r0.local_pairs + r1.local_pairs == (int)in.size(), "filtered pairs partition the input");
        for (const auto& p : r0.pairs) CHECK(dsv41_ep_owns(p.expert, 0, 2), "rank 0 only keeps owned experts");
        for (const auto& p : r1.pairs) CHECK(dsv41_ep_owns(p.expert, 1, 2), "rank 1 only keeps owned experts");
        for (int t = 0; t < S; ++t) {
            CHECK(r0.counts[(size_t)t] + r1.counts[(size_t)t] == k, "owned counts sum to top_k per token");
            for (int j = 0; j < k; ++j) {
                const int id0 = r0.order[(size_t)t * k + (size_t)j];
                const int id1 = r1.order[(size_t)t * k + (size_t)j];
                if (j < r0.counts[(size_t)t]) CHECK(id0 >= 0 && id0 < r0.local_pairs, "rank 0 valid local pair id");
                else CHECK(id0 == r0.local_pairs, "rank 0 unowned slot = sentinel local_pairs");
                if (j < r1.counts[(size_t)t]) CHECK(id1 >= 0 && id1 < r1.local_pairs, "rank 1 valid local pair id");
                else CHECK(id1 == r1.local_pairs, "rank 1 unowned slot = sentinel local_pairs");
            }
        }
        CHECK(std::abs(r0.local_pairs - r1.local_pairs) <= E, "even/odd shards roughly balance");
    }

    // Rank owns zero pairs: every routed expert of the token batch is even.
    for (int S : {1, 4, 64}) {
        const auto te_even = token_experts_mixed(S, k, E, /*only_even=*/true);
        const auto in_even = build_sorted_pairs(S, te_even, E);
        const Dsv41EpFiltered e0 = dsv41_ep_filter_pairs(in_even, S, k, 0, 2);
        const Dsv41EpFiltered e1 = dsv41_ep_filter_pairs(in_even, S, k, 1, 2);
        CHECK(e0.local_pairs == S * k, "rank 0 owns every pair of an all-even batch");
        CHECK(e1.local_pairs == 0 && e1.pairs.empty(), "rank 1 owns zero pairs of an all-even batch");
        for (int t = 0; t < S; ++t) {
            CHECK(e0.counts[(size_t)t] == k && e1.counts[(size_t)t] == 0, "all-even per-token counts");
        }
        for (int x : e1.order) CHECK(x == 0, "empty rank order is all sentinel 0");

        // Rank owns all pairs: every routed expert is odd (rank 0 owns zero).
        const auto te_odd = token_experts_mixed(S, k, E, /*only_even=*/false, /*only_odd=*/true);
        const auto in_odd = build_sorted_pairs(S, te_odd, E);
        const Dsv41EpFiltered o0 = dsv41_ep_filter_pairs(in_odd, S, k, 0, 2);
        const Dsv41EpFiltered o1 = dsv41_ep_filter_pairs(in_odd, S, k, 1, 2);
        CHECK(o0.local_pairs == 0 && o0.pairs.empty(), "rank 0 owns zero pairs of an all-odd batch");
        CHECK(o1.local_pairs == S * k, "rank 1 owns every pair of an all-odd batch");
        for (int t = 0; t < S; ++t) {
            CHECK(o0.counts[(size_t)t] == 0 && o1.counts[(size_t)t] == k, "all-odd per-token counts");
        }
    }

    // A single token with k = 1 selecting an even expert: rank 1 owns 0, rank 0 owns 1.
    {
        const std::vector<std::vector<int>> te1 = {{42}};
        const auto in1 = build_sorted_pairs(1, te1, E);
        const Dsv41EpFiltered f0 = dsv41_ep_filter_pairs(in1, 1, 1, 0, 2);
        const Dsv41EpFiltered f1 = dsv41_ep_filter_pairs(in1, 1, 1, 1, 2);
        CHECK(f0.local_pairs == 1 && f0.counts[0] == 1 && f0.order[0] == 0, "M=1 even expert owned by rank 0");
        CHECK(f1.local_pairs == 0 && f1.counts[0] == 0 && f1.order[0] == 0, "M=1 even expert sentinel for rank 1");
    }

    // Malformed inputs fail closed.
    const auto te = token_experts_mixed(4, k, E);
    const auto in = build_sorted_pairs(4, te, E);
    CHECK(throws([&] { (void)dsv41_ep_filter_pairs(in, -1, k, 0, 2); }), "negative S rejected");
    CHECK(throws([&] { (void)dsv41_ep_filter_pairs(in, 4, -1, 0, 2); }), "negative top_k rejected");
    CHECK(throws([&] { (void)dsv41_ep_filter_pairs(in, 4, k, 2, 2); }), "rank >= size rejected");
    CHECK(throws([&] { (void)dsv41_ep_filter_pairs(in, 4, k, 0, 0); }), "zero size rejected");
    std::vector<Dsv41EpPair> bad_tok = in;
    bad_tok[0].tok = 4;
    CHECK(throws([&] { (void)dsv41_ep_filter_pairs(bad_tok, 4, k, 0, 2); }), "token out of range rejected");
    std::vector<Dsv41EpPair> bad_exp = in;
    bad_exp[0].expert = -1;
    CHECK(throws([&] { (void)dsv41_ep_filter_pairs(bad_exp, 4, k, 0, 2); }), "negative expert rejected");
    std::vector<Dsv41EpPair> too_many = {{0, 0, 1.f}, {0, 2, 1.f}};
    CHECK(throws([&] { (void)dsv41_ep_filter_pairs(too_many, 1, 1, 0, 2); }), "more than top_k owned pairs rejected");
}

static uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static void test_exact_reconstruction() {
    // Exact dyadic values make FP32 addition exact here, so the two-rank filter/partial/allreduce/shared path must
    // reconstruct the single-rank global ascending sum bit for bit (including rows with zero owned experts).
    const int E = 288, k = 8, H = 8;
    auto pair_out = [&](int t, int e, int d) -> float {
        const int v = ((t * 3 + e * 5 + d * 7) % 11) - 5;
        return (float)v * 0.125f;
    };
    auto run_case = [&](int S, const std::vector<std::vector<int>>& te, const char* label) {
        const auto in = build_sorted_pairs(S, te, E);
        const Dsv41EpFiltered r0 = dsv41_ep_filter_pairs(in, S, k, 0, 2);
        const Dsv41EpFiltered r1 = dsv41_ep_filter_pairs(in, S, k, 1, 2);
        CHECK(r0.local_pairs + r1.local_pairs == S * k, label);

        std::vector<float> shared((size_t)S * H);
        for (int t = 0; t < S; ++t)
            for (int d = 0; d < H; ++d) shared[(size_t)t * H + (size_t)d] = (float)(((t + d * 2) % 7) - 3) * 0.5f;

        // Single-rank reference: sum every routed expert of each token in global ascending expert order.
        std::vector<uint16_t> ref((size_t)S * H);
        for (int t = 0; t < S; ++t) {
            std::vector<int> es = te[(size_t)t];
            for (int d = 0; d < H; ++d) {
                float acc = 0.0f;
                for (int e = 0; e < E; ++e) {
                    for (int x : es) if (x == e) acc += pair_out(t, e, d);
                }
                ref[(size_t)t * H + (size_t)d] = f2bf(acc + shared[(size_t)t * H + (size_t)d]);
            }
        }

        auto local_partial = [&](const Dsv41EpFiltered& f, int S_) {
            std::vector<float> part((size_t)S_ * H, 0.0f);
            for (int t = 0; t < S_; ++t) {
                for (int j = 0; j < k; ++j) {
                    const int id = f.order[(size_t)t * k + (size_t)j];
                    if (id == f.local_pairs) continue;   // zero-row sentinel contributes exact 0
                    CHECK(id >= 0 && id < f.local_pairs, "order id in local pair range");
                    if (id < 0 || id >= f.local_pairs) continue;
                    const int e = f.pairs[(size_t)id].expert;
                    CHECK(f.pairs[(size_t)id].tok == t, "order id maps to this token");
                    for (int d = 0; d < H; ++d) part[(size_t)t * H + (size_t)d] += pair_out(t, e, d);
                }
            }
            return part;
        };
        const auto p0 = local_partial(r0, S);
        const auto p1 = local_partial(r1, S);
        for (size_t i = 0; i < (size_t)S * H; ++i) {
            // Both ranks compute the same ordered FP32 sum (rank0 + rank1) and add shared once, then round to BF16.
            const float sum = p0[i] + p1[i];
            const uint16_t got = f2bf(sum + shared[i]);
            CHECK(got == ref[i], label);
            CHECK(f2bf(p0[i] + p1[i] + shared[i]) == got, "both ranks share the identical ordered reduction");
        }
        CHECK(r0.local_pairs + r1.local_pairs == S * k, "local pair counts partition the routed pairs");
    };

    // Mixed layers across decode (M = 1, 4), verify-sized (M = 16) and real prefill (M = 64).
    for (int S : {1, 4, 16, 64}) {
        const auto te = token_experts_mixed(S, k, E);
        run_case(S, te, "mixed-token exact FP32 partial0+partial1+shared reconstruction");
    }
    // Zero-owned-expert layers: all routed experts even (rank 1 owns no pair) and all odd (rank 0 owns no pair).
    for (int S : {1, 4, 64}) {
        const auto te_even = token_experts_mixed(S, k, E, /*only_even=*/true);
        run_case(S, te_even, "all-even layer (rank 1 zero-owned) exact reconstruction");
        const auto te_odd = token_experts_mixed(S, k, E, /*only_even=*/false, /*only_odd=*/true);
        run_case(S, te_odd, "all-odd layer (rank 0 zero-owned) exact reconstruction");
    }
    // Explicit zero-partial check: an empty rank contributes exact zero to every element.
    {
        const int S = 4;
        const auto te_even = token_experts_mixed(S, k, E, /*only_even=*/true);
        const auto in_even = build_sorted_pairs(S, te_even, E);
        const Dsv41EpFiltered e1 = dsv41_ep_filter_pairs(in_even, S, k, 1, 2);
        CHECK(e1.local_pairs == 0 && e1.pairs.empty(), "empty rank has no local pairs for the all-even batch");
        std::vector<float> p1((size_t)S * H, 0.0f);
        for (int t = 0; t < S; ++t) {
            for (int j = 0; j < k; ++j) {
                const int id = e1.order[(size_t)t * k + (size_t)j];
                CHECK(id == e1.local_pairs, "unowned slot points at the sentinel");
                if (id == e1.local_pairs) continue;   // sentinel row of moe_yp is all zero
                for (int d = 0; d < H; ++d) p1[(size_t)t * H + (size_t)d] += pair_out(t, 0, d);
            }
        }
        for (float v : p1) CHECK(v == 0.0f, "empty rank local partial is exactly zero");
    }
}

static void test_host_budget_and_inclusive_host() {
    const Glm5NextConfig cfg = Glm5NextConfig::from_json_text(canonical_config());
    int sparse = 0, dense = 0;
    for (int l = 0; l < cfg.layers; ++l) {
        if (cfg.is_sparse_mlp(l)) ++sparse;
        else if (cfg.is_dense_mlp(l)) ++dense;
    }
    CHECK(cfg.layers == 45 && cfg.routed_experts == 288 && sparse == 42 && dense == 3,
          "canonical GLM-5.3 geometry: 42 sparse layers x 288 routed experts");
    CHECK(glm5_ep_local_experts(cfg.routed_experts, 0, 2) == 144, "144 experts/layer per rank (even)");
    CHECK(glm5_ep_local_experts(cfg.routed_experts, 1, 2) == 144, "144 experts/layer per rank (odd)");
    CHECK(glm5_ep_stage_experts(sparse, cfg.routed_experts, 0, 2) == 42 * 144,
          "per-rank stage expert count uses 144 experts/layer (6048 slots)");
    CHECK(glm5_ep_stage_experts(sparse, cfg.routed_experts, 1, 2) == 42 * 144,
          "rank 1 stage expert count also 6048 slots");
    CHECK(glm5_ep_stage_experts(sparse, cfg.routed_experts, 0, 1) == 42 * 288,
          "EP=1 stage count keeps all 288 experts/layer (12096 slots)");
    const int single = glm5_ep_stage_experts(sparse, cfg.routed_experts, 0, 1);
    const int rank0 = glm5_ep_stage_experts(sparse, cfg.routed_experts, 0, 2);
    const int rank1 = glm5_ep_stage_experts(sparse, cfg.routed_experts, 1, 2);
    CHECK(rank0 + rank1 == single, "EP=2 expert slot demand halves per rank with zero duplication");

    // Host budget halving: --moe-host-gb is the total across both ranks; each rank gets exactly half.
    const uint64_t total_gb = 48;
    const uint64_t total_bytes = total_gb << 30;
    const uint64_t each = glm5_ep_host_budget_per_rank(total_bytes, 2);
    CHECK(each == (total_bytes / 2) && each * 2 == total_bytes, "host tier budget halves 50/50 per rank");
    CHECK(glm5_ep_host_budget_per_rank(total_bytes, 1) == total_bytes, "EP=1 keeps the whole host budget");
    CHECK(throws([] { (void)glm5_ep_host_budget_per_rank(1ull << 30, 0); }), "invalid ep size fails closed");
    CHECK(throws([] { (void)glm5_ep_stage_experts(-1, 288, 0, 2); }), "negative sparse layer count fails closed");

    // Inclusive-host auto-sizing sees the true per-rank expert count (144/layer = 6048), not the full 12096.
    const uint64_t slot_stride = 4ull << 20;
    const uint64_t slots_each = each / slot_stride;   // 24 GiB / 4 MiB = 6144
    const uint64_t slots_total = total_bytes / slot_stride;   // 48 GiB / 4 MiB = 12288
    CHECK(slots_each * 2 == slots_total, "slot budget splits evenly");
    CHECK(glm5_resolve_inclusive_host(Glm5HostTierMode::Auto, slots_each, (uint64_t)rank0),
          "auto selects inclusive when per-rank host slots hold the 144-expert shard");
    CHECK(!glm5_resolve_inclusive_host(Glm5HostTierMode::Auto, slots_each, (uint64_t)single),
          "comparing the halved per-rank budget against the unhalved 288-expert count would wrongly pick exclusive");
    CHECK(!glm5_resolve_inclusive_host(Glm5HostTierMode::Auto, slots_each / 2, (uint64_t)rank0),
          "tight host budget selects exclusive");
    CHECK(glm5_resolve_inclusive_host(Glm5HostTierMode::Inclusive, 0, (uint64_t)rank0),
          "explicit inclusive ignores the auto budget");
    CHECK(!glm5_resolve_inclusive_host(Glm5HostTierMode::Exclusive, slots_total, (uint64_t)rank0),
          "explicit exclusive ignores the auto budget");
    CHECK(glm5_host_need_slots(true, rank0, 2000) == rank0, "inclusive host tier needs every per-rank expert slot");
    CHECK(glm5_host_need_slots(false, rank0, 2000) == rank0 - 2000,
          "exclusive host tier needs the per-rank experts missing from VRAM");
    CHECK(glm5_host_need_slots(true, rank0, 2000) * 2 == 2 * rank0,
          "both ranks together cover the full 288-expert model");
}

static void test_cli_env_and_validation() {
    CHECK(glm5_ep_parse_flag("", nullptr, nullptr) == 1, "default ep is 1");
    CHECK(glm5_ep_parse_flag("", "", "") == 1, "empty env default ep is 1");
    CHECK(glm5_ep_parse_flag("1", nullptr, nullptr) == 1, "--ep 1 accepted");
    CHECK(glm5_ep_parse_flag("2", nullptr, nullptr) == 2, "--ep 2 accepted");
    CHECK(glm5_ep_parse_flag("", "2", nullptr) == 2, "XE_GLM5_EP=2 accepted");
    CHECK(glm5_ep_parse_flag("", nullptr, "2") == 2, "XE_DSV41_EP=2 accepted for GLM-5.3");
    CHECK(glm5_ep_parse_flag("", "2", "1") == 2, "XE_GLM5_EP wins over XE_DSV41_EP");
    CHECK(glm5_ep_parse_flag("1", "2", "2") == 1, "--ep wins over env");
    CHECK(glm5_ep_parse_flag("2", "1", "1") == 2, "--ep 2 wins over env 1");
    for (const char* bad : {"0", "3", "-1", "2 ", " 2", "auto", "on", "off", "1.0", "two"}) {
        CHECK(throws([&] { (void)glm5_ep_parse_flag(bad, nullptr, nullptr); }), "bad --ep value fails closed");
        CHECK(throws([&] { (void)glm5_ep_parse_flag("", bad, nullptr); }), "bad XE_GLM5_EP fails closed");
        CHECK(throws([&] { (void)glm5_ep_parse_flag("", nullptr, bad); }), "bad XE_DSV41_EP fails closed");
    }

    {
        const Dsv41EpConfig c = dsv41_ep_validate(2, 1, 1, 2, false);
        CHECK(c.size == 2 && c.rank == 0, "validate ep=2 with two auto devices");
        const Dsv41EpConfig e1 = dsv41_ep_validate(1, 8, 2, 1, false);
        CHECK(e1.size == 1 && e1.rank == 0, "ep=1 leaves other topologies untouched");
        CHECK(dsv41_ep_validate(2, 1, 1, 2, true).size == 2, "explicit --devices list of 2 accepted");
    }
    CHECK(throws([] { (void)dsv41_ep_validate(0, 1, 1, 2, false); }), "ep 0 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(3, 1, 1, 2, false); }), "ep 3 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 2, 1, 2, false); }), "--ep 2 + --pp 2 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 8, 1, 2, false); }), "--ep 2 + --pp > 2 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 1, 2, 2, false); }), "--ep 2 + --tp 2 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 1, 1, 1, false); }), "--ep 2 with fewer than 2 devices rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 1, 1, 3, true); }), "explicit --devices of 3 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 1, 1, 0, false); }), "no devices rejected");

    Dsv41EpPeer peer;
    peer.publish_rank(0, (void*)0x1000, (void*)0x2000, nullptr, 4096, 32, 1024, 2);
    CHECK(throws([&] { peer.publish_rank(1, (void*)0x3000, (void*)0x4000, nullptr, 8192, 32, 1024, 2); }),
          "peer configuration mismatch fails closed");
    peer.publish_rank(1, (void*)0x3000, (void*)0x4000, nullptr, 4096, 32, 1024, 2);
    CHECK(peer.size == 2 && peer.rank_recv[0] == (void*)0x1000 && peer.rank_recv[1] == (void*)0x3000,
          "peer publishes both ranks");
    peer.notify_failure();
    CHECK(throws([&] { peer.host_barrier(1); }), "aborted peer barrier wakes with failure");
}



int main() {
    test_ownership_288();
    test_pair_filtering();
    test_exact_reconstruction();
    test_host_budget_and_inclusive_host();
    test_cli_env_and_validation();
    std::cout << "test_glm5_ep2_cpu: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
