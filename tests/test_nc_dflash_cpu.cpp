// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/nc_dflash_config.hpp"
#include "../src/nc_dflash_selector.hpp"
#include "../src/nc_dflash_replay.hpp"

#include <array>
#include <cstdio>
#include <limits>

using namespace xe2;
using namespace xe2::nc_dflash_detail;

static int failures;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); ++failures; } } while (0)

template<class F> static bool rejects(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return true; }
    catch (const std::runtime_error&) { return true; }
    return false;
}

static void test_predict_replay() {
    struct Mock {
        bool queue_ = true, ts_enabled_ = false, fail_close = false;
        bool dma_fault_poisoned_ = false;
        int failed_waits = 0;
        int cmdlist_ = 0, active_cl_ = 0;
        int submit_seq_ = 0, synced_seq_ = 0;
        int made = 0, destroyed = 0, aborted = 0, executed = 0, syncs = 0;
        int begin_record() { return active_cl_ = ++made; }
        void end_record(int id) {
            CHECK(active_cl_ == id);
            if (fail_close) throw std::runtime_error("close");
            active_cl_ = cmdlist_;
        }
        void abort_record() { ++aborted; active_cl_ = cmdlist_; }
        void sync() { CHECK(active_cl_ == cmdlist_); ++syncs; }
        void sync_queue() {
            if (failed_waits > 0) {
                --failed_waits;
                throw std::runtime_error("queue wait");
            }
            synced_seq_ = submit_seq_;
        }
        void execute_recorded(int id) {
            CHECK(syncs == submit_seq_ + 1);
            executed = id;
            ++submit_seq_;
            sync_queue();
        }
        void destroy_recorded(int) { CHECK(synced_seq_ == submit_seq_); ++destroyed; }
    } rt;
    NcDFlashReplay<Mock> cache;
    auto shape = [](int pos, int k) {
        NcDFlashShape s{k, {}};
        s.splits.fill(NcDFlashShape::partitions(pos, 4096));
        s.splits.back() = NcDFlashShape::partitions(pos, 32784);
        return s;
    };
    CHECK(shape(112, 7) == shape(1, 7));
    CHECK(shape(112, 7) != shape(113, 7));
    CHECK(shape(4096, 7).splits.front() == shape(4224, 7).splits.front());
    CHECK(shape(4096, 7) != shape(4224, 7));
    CHECK(shape(16384, 7) == shape(30000, 7));
    int calls = 0;
    auto run = [&](int pos, int k) { return cache.run(rt, shape(pos, k), [&] { ++calls; }, [](int) { return false; }); };
    CHECK(run(311, 7) && run(312, 7) && rt.executed == 1 && calls == 1);
    CHECK(run(311, 6) && rt.executed == 2);
    CHECK(run(311, 7) && rt.executed == 1);
    rt.ts_enabled_ = true;
    CHECK(!run(311, 7) && rt.made == 2 && calls == 3);
    rt.ts_enabled_ = false;
    rt.fail_close = true;
    CHECK(rejects([&] { run(444, 7); }));
    CHECK(rt.aborted == 1 && rt.destroyed == 1 && rt.active_cl_ == rt.cmdlist_);
    rt.fail_close = false;
    CHECK(run(444, 7) && rt.executed == 4);
    for (int i = 0; i < 10; ++i) CHECK(run(4096 + i * 128, 7));
    CHECK(rt.destroyed == rt.made - 8);
    CHECK(run(311, 7) && rt.executed == rt.made);
    const int syncs = rt.syncs;
    int appended = 0;
    CHECK(cache.run(rt, shape(311, 7), [] { CHECK(false); },
                    [&](int list) { appended = list; return true; }));
    CHECK(appended == rt.made && rt.syncs == syncs);
    cache.release(rt);
    CHECK(rt.syncs == syncs + 1 && rt.destroyed == rt.made);
    Mock failed;
    NcDFlashReplay<Mock> fresh;
    failed.submit_seq_ = 2;
    failed.synced_seq_ = 1;
    fresh.before_staging(failed);
    CHECK(failed.synced_seq_ == 2);
    CHECK(rejects([&] {
        fresh.run(failed, shape(448, 7), [] {}, [](int) -> bool { throw std::runtime_error("append"); });
    }));
    CHECK(failed.made == 1 && failed.destroyed == 0);
    fresh.release(failed);
    fresh.release(failed);
    CHECK(failed.destroyed == 1);
    for (int failures_left : {1, 2}) {
        Mock q;
        q.failed_waits = failures_left;
        NcDFlashReplay<Mock> replay;
        CHECK(rejects([&] { replay.run(q, shape(311, 7), [] {}, [](int) { return false; }); }));
        CHECK(q.failed_waits == 0 && q.submit_seq_ == 1);
        CHECK(q.dma_fault_poisoned_ == (failures_left == 2));
        CHECK(rejects([&] { replay.before_staging(q); }) == q.dma_fault_poisoned_);
        replay.release(q);
        CHECK(q.destroyed == (failures_left == 1 ? 1 : 0));
    }
    // Immediate-list failure is reported by the runtime unwind guard.
    Mock poisoned;
    poisoned.dma_fault_poisoned_ = true;
    CHECK(rejects([&] { fresh.before_staging(poisoned); }));
}

static void test_q4_groups() {
    // Two groups per row, retaining a row already uploaded for Q.
    std::array<uint16_t, 6> out{1, 0, 0, 2, 0, 0};
    std::array<uint8_t, 9> storage{0, 3, 0, 4, 0, 5, 0, 6, 0};
    auto params = std::span(storage).subspan(1);
    nc_dflash_q4_params(out, 2, 1, params, true);
    CHECK((out == std::array<uint16_t, 6>{1, 3, 5, 2, 4, 6}));
    std::array<uint16_t, 4> kv{};
    nc_dflash_q4_params(kv, 2, 0, params, true);
    CHECK((kv == std::array<uint16_t, 4>{3, 5, 4, 6}));
    CHECK(rejects([&] { nc_dflash_q4_params(kv, 2, 1, params, true); }));
    CHECK(rejects([&] { nc_dflash_q4_params(kv, 2, 0, params.first(7), true); }));
    CHECK(rejects([&] { nc_dflash_q4_params(kv, 2, 0, params.first(6), true); }));
    CHECK(rejects([&] { nc_dflash_q4_params(kv, 0, 0, params, true); }));
    for (unsigned bits : {0u, 0x8000u, 0xbc00u, 0x7c00u, 0xfe00u}) {
        params[0] = bits & 0xff;
        params[1] = bits >> 8;
        CHECK(rejects([&] { nc_dflash_q4_params(kv, 2, 0, params, true); }));
        CHECK(rejects([&] { nc_dflash_q4_params(kv, 2, 0, params, false); }) ==
              ((bits & 0x7c00u) == 0x7c00u));
    }
}

static void test_config() {
    const std::string spec = R"({
        "architectures":["DFlash2DraftModel"], "model_type":"qwen3", "dtype":"bfloat16",
        "hidden_act":"silu", "attention_bias":false, "is_causal":false,
        "use_sliding_window":true, "tie_word_embeddings":false,
        "hidden_size":3072, "intermediate_size":12288, "num_hidden_layers":5,
        "num_attention_heads":24, "num_key_value_heads":8, "head_dim":128,
        "num_target_layers":40, "vocab_size":262144, "draft_vocab_size":262144,
        "sliding_window":4096, "rope_theta":10000.0, "rms_norm_eps":1e-6,
        "rope_parameters":{"rope_theta":10000,"rope_type":"default"}, "no_rope_layers":[4],
        "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                       "sliding_attention","full_attention"],
        "dflash_config":{"block_size":16,"mask_token_id":999,"conv_group_size":16,
                         "conv_kernel_size":4,"selector_rank":256,"selector_top_k":32,
                         "tap_mode":"block_readout","target_layer_ids":[0,10,19,29,39]}
    })";
    nc_validate_dflash_config(spec);
    auto invalid = [&](const std::string& field, const std::string& replacement) {
        std::string bad = spec;
        bad.replace(bad.find(field), field.size(), replacement);
        CHECK(rejects([&] { nc_validate_dflash_config(bad); }));
    };
    invalid("block_readout", "hidden_state");
    invalid("19,29", "20,30");
    invalid("19,29", "19.5,29");
    invalid("full_attention", "sliding_attention");
    invalid("[4]", "[3]");
    invalid("999", "0");
    invalid("block_size\":16", "block_size\":8");
    invalid("selector_top_k\":32", "selector_top_k\":64");
    invalid("is_causal\":false", "is_causal\":true");
    invalid("bfloat16", "float16");
}

static void test_linear_walk() {
    constexpr uint16_t one = 0x3f80, minus_one = 0xbf80;
    std::array<uint16_t, kRank * kTop> a{}, b{};
    std::array<uint16_t, kRank> h{};
    int ids[kTop];
    float logits[kTop];
    for (int i = 0; i < kTop; ++i) {
        ids[i] = kTop - 1 - i;
        logits[i] = -1.f;
    }
    const auto pick = [&](int prev, int count) {
        return select_row(a, b, prev, h.data(), logits, ids, count);
    };
    CHECK(pick(0, kTop) == 31);  // With tied edges, preserve head rank.
    h[255] = one;
    a[kRank + 255] = one;
    a[255] = minus_one;
    b[255] = one;
    logits[0] = -.5f;
    CHECK(pick(1, kTop - 1) == 31);
    const int first = pick(1, kTop);
    CHECK(first == 0);           // The final candidate wins by its edge score.
    CHECK(pick(first, kTop) == 31);  // Changing the predecessor changes the winner.

    // Score 1 + 1/256 rounds back to 1 in BF16. Doubling the edge breaks the tie.
    logits[0] = logits[1] = 1.f;
    b[30 * kRank + 255] = 0x3b80;
    CHECK(pick(1, 2) == 31);
    b[30 * kRank + 255] = 0x3c00;
    CHECK(pick(1, 2) == 30);
    CHECK(round_bf16(1.f + 3.f / 256) == 1.f + 4.f / 256);
    CHECK(round_bf16(-1.f - 1.f / 256) == -1.f);

    CHECK(rejects([&] { pick(-1, 1); }));
    CHECK(rejects([&] { pick(kTop, 1); }));
    CHECK(rejects([&] { pick(0, 0); }));
    CHECK(rejects([&] { pick(0, kTop + 1); }));
    ids[1] = kTop;
    CHECK(rejects([&] { pick(1, 2); }));
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(rejects([&] { pick(1, 1); }));
    logits[0] = 0.f;
    h[255] = 0x7f80;
    CHECK(rejects([&] { pick(1, 1); }));
}

static void test_proposal_tree() {
    constexpr int n = NcDFlashTree::capacity;
    struct Row {
        int count = kTop;
        int idx[kTop]{};
        float val[kTop]{};
    };
    std::array<Row, n> rows{};
    std::array<uint16_t, kRank * kTop> a{}, b{};
    std::array<uint16_t, kRank * n> h{};
    for (auto& row : rows)
        for (int i = 0; i < kTop; ++i) row.idx[i] = i;
    auto tree = [&](float cutoff, int k = NcDFlashTree::capacity, float t = 1.f) {
        return walk<true>(a, b, 0, h.data(), k, rows, cutoff, t);
    };
    auto chain = [&](float cutoff, float t = 1.f) {
        return walk<false>(a, b, 0, h.data(), n, rows, cutoff, t);
    };
    // At 1/32 per child only the eight root proposals clear a 1% cutoff.
    const auto roots = tree(.01f);
    CHECK(roots.count == 8);
    for (int i = 0; i < roots.count; ++i) {
        CHECK(roots.tokens[i] == i && roots.depths[i] == 1 && roots.parents[i] == -1);
        CHECK(roots.probs[i] == 1.f / kTop);
    }
    CHECK(tree(1.f).count == 1);  // Keep the strongest first token.
    // The old max reduction may return +0 for a token whose own logit is
    // -0. Keeping the original sign must not change proposals or the RNG.
    {
        int draws = 0;
        auto sampled = [&] {
            return walk<false>(a, b, 0, h.data(), n, rows, 0.f, 1.f,
                               [&](const float*, const int* ids, int count) { return ids[draws++ % count]; });
        };
        auto same = [](const NcDFlashTree& x, const NcDFlashTree& y) {
            CHECK(x.count == y.count && x.tokens == y.tokens && x.parents == y.parents &&
                  x.depths == y.depths && x.probs == y.probs && x.masks() == y.masks());
        };
        const auto plain = chain(0.f), picked = sampled();
        const int expected = draws;
        for (auto& row : rows)
            for (int i = 0; i < kTop; i += 2) row.val[i] = -0.f;
        draws = 0;
        same(roots, tree(.01f));
        same(plain, chain(0.f));
        same(picked, sampled());
        CHECK(draws == expected && draws == n);
        for (auto& row : rows)
            for (float& x : row.val) x = 0.f;
    }
    rows[0].val[1] = 1000.f;
    const auto next = tree(.01f);
    CHECK(next.count == 5 && next.tokens[0] == 1);
    for (int i = 1; i < next.count; ++i) {
        CHECK(next.parents[i] == 0 && next.depths[i] == 2 && next.tokens[i] == i - 1);
    }

    // Equal root probabilities and deterministic children. The shallower
    // sibling must win over the child inserted in the earlier frontier slot.
    for (auto& row : rows) {
        row.val[1] = 0.f;
        for (int i = 2; i < kTop; ++i) row.val[i] = -1000.f;
    }
    rows[1].val[1] = -1000.f;
    const auto tied = tree(.01f, 4);
    CHECK(tied.count == 4 && tied.parents[1] == -1 && tied.parents[2] == 0 && tied.parents[3] == 1);
    for (int i = 0; i < tied.count; ++i) CHECK(tied.probs[i] == .5f);
    rows[1].val[1] = 0.f;
    CHECK(chain(.125f).count == 3);  // Cumulative, including equality at the cutoff.
    // The sampled path must retain even a low-probability draw. Only the
    // decision to start another row can depend on that draw.
    rows[0].val[1] = -2.f;
    int calls = 0;
    auto sample = [&](const float* logits, const int* ids, int count) {
        ++calls;
        CHECK(count == kTop && logits[1] == -2.f);
        return ids[1];
    };
    const auto picked = walk<false>(a, b, 0, h.data(), n, rows, .25f, 1.f, sample);
    CHECK(picked.count == 1 && picked.tokens[0] == 1 && picked.probs[0] < .25f && calls == 1);
    CHECK(chain(.46f, .5f).count == 2 && chain(.46f, 1.f).count == 1);
    rows[0].val[1] = 0.f;
    auto choose_second = [](const float*, const int* ids, int) { return ids[1]; };
    const auto draws = walk<false>(a, b, 0, h.data(), n, rows, .125f, 1.f, choose_second);
    CHECK(draws.count == 3 && draws.tokens[2] == 1 && draws.masks()[3] == 15u);
    const auto all = chain(0.f);
    CHECK(all.count == n);
    for (int i = 0; i < all.count; ++i) {
        CHECK(all.tokens[i] == 0 && all.parents[i] == i - 1 && all.depths[i] == i + 1);
    }
    rows[0].val[1] = 1.e-10f;  // exp(-1e-10) rounds to 1.
    CHECK(chain(0.f).tokens[0] == 1);
    rows[0].val[1] = 1.f;
    CHECK(chain(0.f, .5f).probs[0] > chain(0.f).probs[0]);
    CHECK(tree(0.f, n, 0.f).probs[0] == tree(0.f).probs[0]);

    // The same hidden state and head row must predict different successors
    // under the two different parent tokens. The anchor uses h[0] = 0.
    rows[0].val[1] = 0.f;
    h[kRank] = 0x3f80;
    a[0] = 0x4080;
    a[kRank] = 0xc080;
    b[0] = 0x3f80;
    b[kRank] = 0xbf80;
    const auto siblings = tree(.01f, 4);
    CHECK(siblings.count == 4 && siblings.parents[2] == 0 && siblings.parents[3] == 1);
    CHECK(siblings.tokens[2] == 0 && siblings.tokens[3] == 1);
    const auto mask = siblings.masks();
    CHECK(mask[0] == 1u && mask[1] == 3u && mask[2] == 5u);
    CHECK(mask[3] == 0b01011u && mask[4] == 0b10101u && mask[5] == 0u);
    CHECK(siblings.child(0, 0) == 1 && siblings.child(0, 1) == 2);
    CHECK(siblings.child(1, 0) == 3 && siblings.child(2, 1) == 4);
    CHECK(siblings.child(1, 1) == -1 && siblings.child(2, 0) == -1);
    CHECK(siblings.child(-1, 0) == -1 && siblings.child(4, 1) == -1);
    CHECK(all.masks()[n] == 0xffffu && all.child(n - 1, 0) == n);
    CHECK(NcDFlashTree{}.masks()[0] == 1u);
    auto bad = siblings;
    bad.count = n + 1;
    CHECK(rejects([&] { bad.masks(); }));
    CHECK(rejects([&] { bad.child(0, 1); }));
    bad.count = -1;
    CHECK(rejects([&] { bad.masks(); }));
    bad = siblings;
    bad.parents[2] = 2;
    CHECK(rejects([&] { bad.masks(); }));
    bad.parents[2] = -2;
    CHECK(rejects([&] { bad.masks(); }));
    bad = siblings;
    bad.depths[2] = 1;
    CHECK(rejects([&] { bad.masks(); }));
    bad = siblings;
    bad.tokens[1] = bad.tokens[0];
    CHECK(rejects([&] { bad.masks(); }));
    for (int k = 1; k <= n; ++k) {
        const auto plan = tree(0.f, k);
        CHECK(plan.count == k);
        const auto masks = plan.masks();
        for (int i = 0; i < plan.count; ++i) {
            const int parent = plan.parents[i];
            CHECK(parent >= -1 && parent < i);
            CHECK(plan.depths[i] == (parent < 0 ? 1 : plan.depths[parent] + 1));
            CHECK(i == 0 || plan.probs[i] <= plan.probs[i - 1]);
            CHECK(plan.child(parent + 1, plan.tokens[i]) == i + 1);
            CHECK(std::popcount(masks[i + 1]) == plan.depths[i] + 1);
        }
    }

    CHECK(rejects([&] { tree(-.1f); }));
    CHECK(rejects([&] { tree(1.1f); }));
    CHECK(rejects([&] { chain(std::numeric_limits<float>::quiet_NaN()); }));
    CHECK(rejects([&] { tree(0.f, n, -1.f); }));
    CHECK(rejects([&] { tree(0.f, 0); }));
    CHECK(rejects([&] { tree(0.f, n + 1); }));
    CHECK(rejects([&] { walk<true>(a, b, 0, nullptr, n, rows, .01f, 1.f); }));
    CHECK(rejects([&] { walk<false>(a, b, 0, h.data(), n, std::span(rows).first(2), .01f, 1.f); }));
    rows[0].count = kTop - 1;
    CHECK(rejects([&] { tree(0.f); }));
    rows[0].count = kTop + 1;
    CHECK(rejects([&] { chain(0.f); }));
}

static void test_codebook_contract() {
    SafetensorsStore st;
    bool accessed = false;
    const auto fill = [&](void*) { accessed = true; };
    st.add_virtual("candidate_selector.predecessor_codebook", "BF16", {kVocab, kRank},
                   size_t{kVocab} * kRank * sizeof(uint16_t), fill);
    st.add_virtual("candidate_selector.successor_codebook", "F16", {kVocab, kRank},
                   size_t{kVocab} * kRank * sizeof(uint16_t), fill);
    CHECK(rejects([&] { NcDFlashSelector selector(st); }));
    CHECK(!accessed);  // Validate both tables before copying either one.
}

int main() {
    test_predict_replay();
    test_q4_groups();
    test_config();
    test_linear_walk();
    test_proposal_tree();
    test_codebook_contract();
    if (failures) return 1;
    std::puts("test_nc_dflash_cpu: PASS");
    return 0;
}
