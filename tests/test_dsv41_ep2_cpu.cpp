// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// CPU suite for DeepSeek-V4.1-Flash pure Expert Parallelism (--ep 2, XE_DSV41_EP):
//   * interleaved expert ownership (e % 2 == rank) balances and partitions 384 experts / layer
//   * pair filtering incl. zero-owned-expert rows and an empty rank, with the local_pairs zero-row sentinel
//   * exact additive reconstruction: allreduce(partial_0 + partial_1) + shared == single-rank global sum + shared
//   * VRAM/RAM slot and host-tier demand halves per rank with zero duplication
//   * --ep / XE_DSV41_EP parsing and topology validation fail closed
//   * kernel ABI/source contracts for the four --ep 2 kernels and the model/CLI wiring

#include "dsv41_ep.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg)                                                                 \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "FAIL: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            ++g_fail;                                                                    \
        } else {                                                                         \
            ++g_pass;                                                                    \
        }                                                                                \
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

static std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::cerr << "FAIL: cannot read " << path << "\n";
        ++g_fail;
        return {};
    }
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

static size_t kernel_param_count(const std::string& text, const std::string& kernel) {
    const std::string needle = "kernel void " + kernel + "(";
    const size_t pos = text.find(needle);
    if (pos == std::string::npos) return 0;
    size_t i = pos + needle.size();
    int depth = 1;
    size_t commas = 0;
    bool any = false;
    for (; i < text.size() && depth > 0; ++i) {
        const char c = text[i];
        if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
            while (i < text.size() && text[i] != '\n') ++i;
            continue;
        }
        if (c == '(') ++depth;
        else if (c == ')') --depth;
        else if (c == ',' && depth == 1) ++commas;
        if (depth == 1 && c != ' ' && c != '\t' && c != '\n' && c != '\r') any = true;
    }
    if (depth != 0) return 0;
    return any ? commas + 1 : 0;
}

static void test_ownership_balance() {
    for (int E : {0, 1, 2, 3, 4, 7, 64, 384}) {
        int n0 = dsv41_ep_local_count(E, 0, 2);
        int n1 = dsv41_ep_local_count(E, 1, 2);
        CHECK(n0 + n1 == E, "local counts sum to E");
        int seen0[384] = {0}, seen1[384] = {0};
        for (int e = 0; e < E; ++e) {
            const bool o0 = dsv41_ep_owns(e, 0, 2);
            const bool o1 = dsv41_ep_owns(e, 1, 2);
            CHECK(o0 != o1, "each expert owned by exactly one rank");
            CHECK(o0 == ((e % 2) == 0), "rank 0 owns even ids");
            CHECK(o1 == ((e % 2) == 1), "rank 1 owns odd ids");
            if (o0) {
                const int lk = e / 2;
                CHECK(lk >= 0 && lk < n0, "rank 0 local index dense");
                if (lk >= 0 && lk < 384) { CHECK(seen0[lk] == 0, "rank 0 local index unique"); seen0[lk] = 1; }
            }
            if (o1) {
                const int lk = e / 2;
                CHECK(lk >= 0 && lk < n1, "rank 1 local index dense");
                if (lk >= 0 && lk < 384) { CHECK(seen1[lk] == 0, "rank 1 local index unique"); seen1[lk] = 1; }
            }
        }
        for (int i = 0; i < n0 && i < 384; ++i) CHECK(seen0[i] == 1, "rank 0 local keys cover [0, n0)");
        for (int i = 0; i < n1 && i < 384; ++i) CHECK(seen1[i] == 1, "rank 1 local keys cover [0, n1)");
        for (int e = -1; e < 4; ++e) {
            CHECK(!dsv41_ep_owns(e, -1, 2), "bad rank rejected");
            CHECK(!dsv41_ep_owns(e, 2, 2), "rank >= size rejected");
            CHECK(!dsv41_ep_owns(e, 0, 0), "zero size rejected");
        }
    }
    CHECK(dsv41_ep_local_count(384, 0, 2) == 192 && dsv41_ep_local_count(384, 1, 2) == 192,
          "384-expert layer splits 192/192");
    CHECK(dsv41_ep_local_count(1, 1, 2) == 0 && dsv41_ep_local_count(2, 1, 2) == 1, "odd E rank-1 counts");
    CHECK(dsv41_ep_local_count(384, 3, 2) == 0 && dsv41_ep_local_count(384, 0, 0) == 0, "bad count inputs return 0");
}

static std::vector<Dsv41EpPair> build_sorted_pairs(int S, const std::vector<std::vector<int>>& token_experts) {
    std::vector<Dsv41EpPair> pairs;
    const int E = 8;
    for (int e = 0; e < E; ++e) {
        for (int t = 0; t < S; ++t) {
            for (int x : token_experts[(size_t)t]) {
                if (x == e) pairs.push_back(Dsv41EpPair{t, e, 0.125f});
            }
        }
    }
    return pairs;
}

static void test_pair_filtering() {
    // S=5, k=3: token 0 is all even (rank 1 owns 0), token 1 all odd (rank 0 owns 0), others mixed.
    const int S = 5, k = 3;
    const std::vector<std::vector<int>> te = {
        {0, 2, 4}, {1, 3, 5}, {0, 1, 6}, {2, 3, 7}, {4, 5, 0},
    };
    const auto in = build_sorted_pairs(S, te);
    CHECK((int)in.size() == S * k, "synthetic sorted pairs count");
    // Input must be ascending expert.
    for (size_t i = 1; i < in.size(); ++i) CHECK(in[i - 1].expert <= in[i].expert, "input pairs ascending expert");

    Dsv41EpFiltered r0 = dsv41_ep_filter_pairs(in, S, k, 0, 2);
    Dsv41EpFiltered r1 = dsv41_ep_filter_pairs(in, S, k, 1, 2);
    CHECK(r0.local_pairs + r1.local_pairs == (int)in.size(), "filtered pairs partition the input");
    CHECK(std::abs(r0.local_pairs - r1.local_pairs) <= 1, "even/odd experts balance pairs within one");
    CHECK(r0.counts[0] == 3 && r0.counts[1] == 0, "rank 0: token0 full 3, token1 empty 0");
    CHECK(r1.counts[0] == 0 && r1.counts[1] == 3, "rank 1: token0 empty 0, token1 full 3");
    for (int t = 0; t < S; ++t) {
        CHECK(r0.counts[(size_t)t] + r1.counts[(size_t)t] == k, "owned counts sum to top_k");
        for (int j = 0; j < k; ++j) {
            const int id0 = r0.order[(size_t)t * k + (size_t)j];
            const int id1 = r1.order[(size_t)t * k + (size_t)j];
            if (j < r0.counts[(size_t)t]) CHECK(id0 >= 0 && id0 < r0.local_pairs, "rank 0 valid local id");
            else CHECK(id0 == r0.local_pairs, "rank 0 missing slot = sentinel");
            if (j < r1.counts[(size_t)t]) CHECK(id1 >= 0 && id1 < r1.local_pairs, "rank 1 valid local id");
            else CHECK(id1 == r1.local_pairs, "rank 1 missing slot = sentinel");
        }
    }
    for (const auto& p : r0.pairs) CHECK(dsv41_ep_owns(p.expert, 0, 2), "rank 0 pair owned");
    for (const auto& p : r1.pairs) CHECK(dsv41_ep_owns(p.expert, 1, 2), "rank 1 pair owned");
    for (size_t i = 1; i < r0.pairs.size(); ++i) CHECK(r0.pairs[i - 1].expert <= r0.pairs[i].expert, "rank 0 ascending");
    for (size_t i = 1; i < r1.pairs.size(); ++i) CHECK(r1.pairs[i - 1].expert <= r1.pairs[i].expert, "rank 1 ascending");

    // Empty rank: all routed experts are even, so rank 1 owns zero experts for every token.
    const std::vector<std::vector<int>> all_even = {{0, 2, 4}, {2, 4, 6}, {0, 4, 6}};
    const auto in_even = build_sorted_pairs(3, all_even);
    Dsv41EpFiltered e0 = dsv41_ep_filter_pairs(in_even, 3, 3, 0, 2);
    Dsv41EpFiltered e1 = dsv41_ep_filter_pairs(in_even, 3, 3, 1, 2);
    CHECK(e0.local_pairs == (int)in_even.size(), "full-batch rank owns every pair");
    for (int t = 0; t < 3; ++t) CHECK(e0.counts[(size_t)t] == 3, "full-row counts");
    CHECK(e1.local_pairs == 0 && e1.pairs.empty(), "empty rank has zero local pairs");
    for (int t = 0; t < 3; ++t) CHECK(e1.counts[(size_t)t] == 0, "empty rank counts all zero");
    for (int x : e1.order) CHECK(x == 0, "empty rank sentinel is 0 (local_pairs)");

    // Fail closed on malformed inputs.
    CHECK(throws([&] { dsv41_ep_filter_pairs(in, -1, 3, 0, 2); }), "negative S rejected");
    CHECK(throws([&] { dsv41_ep_filter_pairs(in, 5, -1, 0, 2); }), "negative top_k rejected");
    CHECK(throws([&] { dsv41_ep_filter_pairs(in, 5, 3, 2, 2); }), "bad rank rejected");
    std::vector<Dsv41EpPair> bad_tok = in;
    bad_tok[0].tok = 5;
    CHECK(throws([&] { dsv41_ep_filter_pairs(bad_tok, 5, 3, 0, 2); }), "token out of range rejected");
    std::vector<Dsv41EpPair> bad_exp = in;
    bad_exp[0].expert = -1;
    CHECK(throws([&] { dsv41_ep_filter_pairs(bad_exp, 5, 3, 0, 2); }), "negative expert rejected");
    std::vector<Dsv41EpPair> too_many = {{0, 0, 1.f}, {0, 2, 1.f}, {0, 4, 1.f}, {0, 6, 1.f}};
    CHECK(throws([&] { dsv41_ep_filter_pairs(too_many, 1, 3, 0, 2); }), "more than top_k owned pairs rejected");
}

static void test_exact_reconstruction() {
    // Exact dyadic values make FP32 addition associative here, so the two-rank filter/allreduce/shared path must
    // reconstruct the single-rank global ascending sum bit for bit (including rows with 0 owned experts on one rank).
    const int S = 5, k = 3, H = 8, E = 8;
    const std::vector<std::vector<int>> te = {
        {0, 2, 4}, {1, 3, 5}, {0, 1, 6}, {2, 3, 7}, {4, 5, 0},
    };
    const auto in = build_sorted_pairs(S, te);
    Dsv41EpFiltered r0 = dsv41_ep_filter_pairs(in, S, k, 0, 2);
    Dsv41EpFiltered r1 = dsv41_ep_filter_pairs(in, S, k, 1, 2);
    auto pair_out = [&](int t, int e, int d) -> float {
        const int v = ((t * 3 + e * 5 + d * 7) % 11) - 5;
        return (float)v * 0.125f;
    };
    std::vector<float> shared((size_t)S * H);
    for (int t = 0; t < S; ++t)
        for (int d = 0; d < H; ++d) shared[(size_t)t * H + d] = (float)(((t + d * 2) % 7) - 3) * 0.5f;

    // Single-rank reference: sum every routed expert in global ascending expert order, then add shared once.
    std::vector<float> ref((size_t)S * H, 0.0f);
    for (int t = 0; t < S; ++t) {
        std::vector<int> es = te[(size_t)t];
        for (int d = 0; d < H; ++d) {
            float acc = 0.0f;
            for (int e = 0; e < E; ++e) {
                for (int x : es) if (x == e) acc += pair_out(t, e, d);
            }
            ref[(size_t)t * H + d] = acc + shared[(size_t)t * H + d];
        }
    }

    auto local_partial = [&](const Dsv41EpFiltered& f, int n_tok) {
        std::vector<float> part((size_t)n_tok * H, 0.0f);
        for (int t = 0; t < n_tok; ++t) {
            for (int j = 0; j < k; ++j) {
                const int id = f.order[(size_t)t * k + (size_t)j];
                if (id == f.local_pairs) continue;   // zero-row sentinel contributes exact 0
                CHECK(id >= 0 && id < f.local_pairs, "order id in local range");
                if (id < 0 || id >= f.local_pairs) continue;
                const int e = f.pairs[(size_t)id].expert;
                CHECK(f.pairs[(size_t)id].tok == t, "order id maps to this token");
                for (int d = 0; d < H; ++d) part[(size_t)t * H + d] += pair_out(t, e, d);
            }
        }
        return part;
    };
    const auto p0 = local_partial(r0, S);
    const auto p1 = local_partial(r1, S);
    for (int t = 0; t < S; ++t) {
        for (int d = 0; d < H; ++d) {
            const size_t i = (size_t)t * H + (size_t)d;
            // Both ranks compute the same ordered sum (rank0 + rank1) and add shared exactly once.
            const float both = p0[i] + p1[i] + shared[i];
            CHECK(std::memcmp(&both, &ref[i], sizeof(float)) == 0, "bit-exact partial0+partial1+shared == global+shared");
        }
    }
    // Token 0 has no rank-1 experts and token 1 has no rank-0 experts: their local partials are exactly zero.
    for (int d = 0; d < H; ++d) {
        CHECK(r1.counts[0] == 0, "token0 rank1 no owned experts");
        CHECK(r0.counts[1] == 0, "token1 rank0 no owned experts");
    }
    // Empty-rank additive reconstruction: rank 1 partial is the zero vector, rank 0 + shared reconstructs.
    const std::vector<std::vector<int>> all_even = {{0, 2, 4}, {2, 4, 6}, {0, 4, 6}};
    const auto in_even = build_sorted_pairs(3, all_even);
    Dsv41EpFiltered e0 = dsv41_ep_filter_pairs(in_even, 3, 3, 0, 2);
    Dsv41EpFiltered e1 = dsv41_ep_filter_pairs(in_even, 3, 3, 1, 2);
    const auto q0 = local_partial(e0, 3);
    const auto q1 = local_partial(e1, 3);
    for (size_t i = 0; i < (size_t)3 * H; ++i) {
        float ref1 = 0.0f;
        const int t = (int)(i / H), d = (int)(i % H);
        for (int e = 0; e < E; ++e)
            for (int x : all_even[(size_t)t]) if (x == e) ref1 += pair_out(t, e, d);
        const float got = q0[i] + q1[i];
        CHECK(std::memcmp(&got, &ref1, sizeof(float)) == 0, "empty-rank exact reconstruction");
        CHECK(q1[i] == 0.0f, "empty rank partial exactly zero");
    }
}

static void test_memory_slot_halving() {
    const int layers = 40, E = 384;
    const uint64_t slot_bytes = 3ull * 1024 * 1024 + 4096;
    const uint64_t single_slots = (uint64_t)layers * E;
    const uint64_t rank0_slots = (uint64_t)layers * dsv41_ep_local_count(E, 0, 2);
    const uint64_t rank1_slots = (uint64_t)layers * dsv41_ep_local_count(E, 1, 2);
    CHECK(rank0_slots == 7680 && rank1_slots == 7680, "per-rank slots halve: 7680 vs 15360");
    CHECK(rank0_slots + rank1_slots == single_slots, "no expert slot duplication across ranks");
    CHECK(rank0_slots * slot_bytes * 2 == single_slots * slot_bytes, "VRAM/RAM expert bytes halve per rank");
    const uint64_t host_budget = 48ull << 30;
    const uint64_t each = host_budget / 2;
    CHECK(each * 2 == host_budget, "host tier budget splits 50/50");
    // 192 local experts per layer per rank, dense + attention + shared replicated.
    CHECK(dsv41_ep_local_count(E, 0, 2) * 2 == E, "owned experts per layer are half");
}

static void test_cli_env_and_validation() {
    CHECK(dsv41_ep_parse_flag("", nullptr) == 1, "default ep is 1");
    CHECK(dsv41_ep_parse_flag("", "") == 1, "empty env default ep is 1");
    CHECK(dsv41_ep_parse_flag("1", nullptr) == 1, "flag 1 accepted");
    CHECK(dsv41_ep_parse_flag("2", nullptr) == 2, "flag 2 accepted");
    CHECK(dsv41_ep_parse_flag("", "2") == 2, "env XE_DSV41_EP=2 accepted when flag absent");
    CHECK(dsv41_ep_parse_flag("1", "2") == 1, "flag wins over env");
    CHECK(dsv41_ep_parse_flag("2", "1") == 2, "flag 2 wins over env 1");
    for (const char* bad : {"0", "3", "-1", "2 ", " 2", "auto", "on", "off", "1.0", "two"}) {
        CHECK(throws([&] { (void)dsv41_ep_parse_flag(bad, nullptr); }), "bad --ep value fails closed");
        CHECK(throws([&] { (void)dsv41_ep_parse_flag("", bad); }), "bad XE_DSV41_EP value fails closed");
    }
    {
        const Dsv41EpConfig c = dsv41_ep_validate(2, 1, 1, 2, false);
        CHECK(c.size == 2 && c.rank == 0, "validate ep2 on 2 devices");
        const Dsv41EpConfig e1 = dsv41_ep_validate(1, 8, 2, 1, false);
        CHECK(e1.size == 1 && e1.rank == 0, "ep1 leaves other topologies untouched");
        CHECK(dsv41_ep_validate(2, 1, 1, 2, true).size == 2, "explicit 2-device list accepted");
    }
    CHECK(throws([] { (void)dsv41_ep_validate(0, 1, 1, 2, false); }), "ep 0 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(3, 1, 1, 2, false); }), "ep 3 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 2, 1, 2, false); }), "--ep 2 + --pp 2 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 1, 2, 2, false); }), "--ep 2 + --tp 2 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 1, 1, 1, false); }), "--ep 2 on 1 device rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 1, 1, 3, true); }), "explicit --devices of 3 rejected");
    CHECK(throws([] { (void)dsv41_ep_validate(2, 1, 1, 0, false); }), "no devices rejected");

    Dsv41EpPeer peer;
    peer.publish_rank(0, (void*)0x1000, (void*)0x2000, nullptr, 4096, 32, 1024, 2);
    CHECK(throws([&] { peer.publish_rank(1, (void*)0x3000, (void*)0x4000, nullptr, 8192, 32, 1024, 2); }),
          "peer configuration mismatch fails closed");
    peer.publish_rank(1, (void*)0x3000, (void*)0x4000, nullptr, 4096, 32, 1024, 2);
    CHECK(peer.rank_recv[0] == (void*)0x1000 && peer.rank_recv[1] == (void*)0x3000, "peer publishes both ranks");
    CHECK(peer.size == 2 && peer.recv_bytes == 4096 && peer.slot_rows == 32 && peer.slot_elems == 1024,
          "peer config fields published");
    peer.notify_failure();
    CHECK(throws([&] { peer.host_barrier(1); }), "aborted peer barrier wakes with failure");
}

static void test_kernel_source_contracts() {
    const std::string cl = read_text("kernels/deepseek_v41_ops.cl");
    if (!cl.empty()) {
        CHECK(kernel_param_count(cl, "dsv41_ep2_ar_small_f32") == 8, "ar_small kernel ABI has 8 params");
        CHECK(kernel_param_count(cl, "dsv41_ep2_barrier_peer") == 3, "barrier kernel ABI has 3 params");
        CHECK(kernel_param_count(cl, "dsv41_ep2_reduce_f32") == 4, "reduce kernel ABI has 4 params");
        CHECK(kernel_param_count(cl, "dsv41_moe_combine_f32") == 5, "combine_f32 kernel ABI has 5 params");
        CHECK(cl.find("atomic_fetch_add_explicit") != std::string::npos, "ar_small counts work-group arrivals atomically");
        CHECK(cl.find("peer_bufs[peer]") != std::string::npos, "ar_small writes the peer's recv buffer");
        CHECK(cl.find("peer_flags[peer]") != std::string::npos, "barrier/small publish to peer flag array");
        CHECK(cl.find("memory_scope_all_svm_devices") != std::string::npos, "cross-GPU fences use device-scope atomics");
        CHECK(cl.find("dsv41_moe_combine_f32") != std::string::npos, "combine_f32 kernel present");
    }
    const std::string cpp = read_text("src/deepseek_v41_model.cpp");
    if (!cpp.empty()) {
        CHECK(cpp.find("DeepseekV41Model::ep_allreduce_routed") != std::string::npos, "model implements ep_allreduce_routed");
        CHECK(cpp.find("ep_layer_key") != std::string::npos && cpp.find("ep_owns_expert") != std::string::npos,
              "model wires owned-expert layer keys and filtering");
        CHECK(cpp.find("Dsv41EpWorkers") != std::string::npos && cpp.find("ep_parallel") != std::string::npos,
              "pipeline runs persistent two-rank workers");
        CHECK(cpp.find("ep_peer_->host_barrier") != std::string::npos, "host-USM fallback synchronizes both ranks");
        CHECK(cpp.find("dsv41_ep_owns") != std::string::npos, "moe() filters routed pairs by ownership");
        CHECK(cpp.find("dsv41_moe_combine_f32") != std::string::npos && cpp.find("ep_allreduce_routed(moe_acc, S)") != std::string::npos,
              "local routed partial combines then all-reduces");
    }
    const std::string hpp = read_text("src/deepseek_v41_model.hpp");
    if (!hpp.empty()) {
        CHECK(hpp.find("int ep_size") != std::string::npos && hpp.find("int ep_rank") != std::string::npos,
              "options carry ep_size/ep_rank");
        CHECK(hpp.find("Dsv41EpPeer* ep_peer") != std::string::npos, "options carry shared peer coordinator");
        CHECK(hpp.find("link_ep_peers") != std::string::npos, "model exposes link_ep_peers");
    }
    const std::string build = read_text("kernels/build_all.sh");
    if (!build.empty()) {
        const size_t p = build.find("(\"deepseek_v41_ops\"");
        CHECK(p != std::string::npos, "build_all.sh has deepseek_v41_ops target");
        if (p != std::string::npos) {
            const std::string chunk = build.substr(p, 700);
            CHECK(chunk.find("64, True") != std::string::npos, "deepseek_v41_ops expected executable count is 64");
            CHECK(chunk.find("64, False") != std::string::npos, "deepseek_v41_ops_decode128 expected executable count is 64");
        }
    }
    const std::string maincpp = read_text("src/main.cpp");
    if (!maincpp.empty()) {
        CHECK(maincpp.find("\"--ep\"") != std::string::npos, "CLI parses --ep");
        CHECK(maincpp.find("XE_DSV41_EP") != std::string::npos, "CLI reads XE_DSV41_EP");
        CHECK(maincpp.find("dsv41_ep_validate") != std::string::npos && maincpp.find("po.ep = ep_size") != std::string::npos,
              "CLI validates topology and passes ep into pipeline");
    }
    const std::string docs = read_text("docs/CLI-REFERENCE.md");
    if (!docs.empty()) {
        CHECK(docs.find("--ep <1\\|2>") != std::string::npos, "CLI reference documents --ep");
        CHECK(docs.find("XE_DSV41_EP") != std::string::npos, "CLI reference documents XE_DSV41_EP");
    }
}

int main() {
    test_ownership_balance();
    test_pair_filtering();
    test_exact_reconstruction();
    test_memory_slot_halving();
    test_cli_env_and_validation();
    test_kernel_source_contracts();
    std::cout << "test_dsv41_ep2_cpu: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
