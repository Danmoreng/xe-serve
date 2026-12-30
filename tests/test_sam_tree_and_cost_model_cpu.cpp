// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Comprehensive CPU unit, fuzz, ndiff=0 equivalence, zero-alloc, and microbenchmark suite for:
//   1. xe2::core::SAMTreeDrafter (src/xe_core/sam_tree_drafter.hpp)
//   2. xe2::core::SpecCostModel  (src/xe_core/spec_cost_model.hpp)
//   3. xe2::core::TreeVerifyDriver (src/xe_core/tree_verify_driver.hpp)
//   4. Muse & Qwen4 clean integration bridges (muse_tree_spec.hpp, muse_spec_policy.hpp,
//      qwen4_solospec.hpp, qwen4_adaptive_k.hpp).
//
// Zero GPU / Level-Zero dependencies. Runs cleanly under -O2 -Wall -Wextra -Wuninitialized -Werror
// and under ASan+UBSan.

#include "muse_spec_policy.hpp"
#include "muse_tree_spec.hpp"
#include "qwen4_adaptive_k.hpp"
#include "qwen4_solospec.hpp"
#include "xe_core/sam_tree_drafter.hpp"
#include "xe_core/spec_cost_model.hpp"
#include "xe_core/tree_verify_driver.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <utility>
#include <vector>

// Global operator new hook to prove strictly 0 hot-path heap allocations in SAMTreeDrafter & SpecCostModel.
namespace {
std::atomic<uint64_t> g_allocs{0};
std::atomic<bool> g_track_allocs{false};
}  // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace xe2::core;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* msg) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

// Deterministic synthetic language model conditioned on (pos, prev_tok, history_hash)
// so any tree node's exact causal logits depend strictly on its ancestor path (just like a Transformer!).
void make_causal_logits(uint64_t model_seed, int32_t vocab, const std::vector<int32_t>& prefix,
                        std::vector<float>& out_logits) {
    out_logits.resize(static_cast<size_t>(vocab));
    uint64_t h = splitmix64(model_seed ^ (static_cast<uint64_t>(prefix.size()) * 0x9e3779b97f4a7c15ULL));
    for (int32_t t : prefix) {
        h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(t)) + 0x517cc1b727220a95ULL));
    }
    // Create a peaked distribution with 6..12 plausible tokens and realistic tail logits.
    for (int32_t v = 0; v < vocab; ++v) {
        const uint64_t hv = splitmix64(h ^ static_cast<uint64_t>(v));
        const float u = static_cast<float>(hv >> 40) * 0x1.0p-24f;
        out_logits[static_cast<size_t>(v)] = -5.0f + 3.5f * u;
    }
    const int32_t hot_count = 4 + static_cast<int32_t>(h % 6u);
    for (int32_t j = 0; j < hot_count; ++j) {
        const uint64_t hj = splitmix64(h + static_cast<uint64_t>(j + 1) * 0xbf58476d1ce4e5b9ULL);
        const int32_t tok = static_cast<int32_t>(hj % static_cast<uint64_t>(vocab));
        out_logits[static_cast<size_t>(tok)] = 2.0f + 3.5f * (static_cast<float>((hj >> 40) & 0xFFFFFFu) * 0x1.0p-24f);
    }
}

// Build a randomized arbitrary topological verification tree of size M in [2 .. max_m] rooted at anchor_tok.
XeTreePlan make_random_tree(std::mt19937_64& rng, int32_t anchor_tok, int32_t vocab, int32_t target_m,
                            const std::vector<int32_t>& likely_tokens) {
    XeTreePlan plan;
    plan.init_root(anchor_tok);
    const int32_t M = std::clamp(target_m, 1, kMaxTreeNodes);
    for (int32_t i = 1; i < M; ++i) {
        const int32_t parent = static_cast<int32_t>(rng() % static_cast<uint64_t>(plan.num_nodes));
        // Mix likely tokens (to trigger deep multi-branch accepts) and random tokens (to trigger rejections).
        int32_t tok = 0;
        for (int tries = 0; tries < 32; ++tries) {
            if (!likely_tokens.empty() && (rng() % 100u) < 65u) {
                tok = likely_tokens[rng() % likely_tokens.size()];
            } else {
                tok = static_cast<int32_t>(rng() % static_cast<uint64_t>(vocab));
            }
            if (plan.find_child(parent, tok) < 0) break;
        }
        if (plan.find_child(parent, tok) >= 0) continue;
        plan.add_child(parent, tok, 0.5f, XeTreeNodeSource::Primary);
    }
    return plan;
}

// Extract top-K sorted pairs from a full-vocab logit row (exact when K >= vocab or top_k <= K).
void extract_topk_row(const std::vector<float>& logits, int32_t K, std::vector<float>& vals, std::vector<int32_t>& idxs) {
    const int32_t V = static_cast<int32_t>(logits.size());
    std::vector<std::pair<float, int32_t>> pairs;
    pairs.reserve(static_cast<size_t>(V));
    for (int32_t i = 0; i < V; ++i) pairs.emplace_back(logits[static_cast<size_t>(i)], i);
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    const int32_t take = std::min(V, K);
    vals.resize(static_cast<size_t>(take));
    idxs.resize(static_cast<size_t>(take));
    for (int32_t i = 0; i < take; ++i) {
        vals[static_cast<size_t>(i)] = pairs[static_cast<size_t>(i)].first;
        idxs[static_cast<size_t>(i)] = pairs[static_cast<size_t>(i)].second;
    }
}

// -----------------------------------------------------------------------------
// Test 1: TreeVerifyDriver ndiff = 0 equivalence across 1,200+ randomized trials
// (greedy T=0, Coupled Gumbel-Max T>0, top_k/top_p/min_p, presence/frequency/
//  repetition penalties, logit_bias, suppressed_token_id, EOS/max_tokens clamp,
//  and KvRemapPlan in-place compaction oracle up to M=32).
// -----------------------------------------------------------------------------
void test_tree_verify_driver_ndiff_zero_fuzz() {
    std::mt19937_64 rng(0x5A3F19C0D7E21107ULL);
    constexpr int32_t kVocab = 96;
    constexpr int32_t kEosId = 95;
    constexpr int kTrials = 1200;

    int total_steps_verified = 0;
    int total_accepted = 0;
    int total_eos_clamps = 0;
    int total_max_clamps = 0;
    int total_compactions = 0;
    int penalty_trials = 0;
    int topk_trials = 0;

    auto is_eos = [](int32_t t) noexcept { return t == kEosId; };

    for (int trial = 0; trial < kTrials; ++trial) {
        const uint64_t model_seed = rng();
        const uint64_t seed_key = splitmix64(rng());

        TreeSamplingParams sp{};
        const int mode = trial % 6;
        if (mode == 0) {
            // Pure greedy (T = 0)
            sp.temperature = 0.0f;
        } else if (mode == 1) {
            // Coupled Gumbel-Max T > 0, no truncation
            sp.temperature = 0.35f + 1.15f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            sp.top_k = 0;
            sp.top_p = 1.0f;
            sp.min_p = 0.0f;
        } else if (mode == 2) {
            // Coupled Gumbel-Max T > 0 with top_k + top_p + min_p
            sp.temperature = 0.5f + 0.8f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            sp.top_k = 8 + static_cast<int32_t>(rng() % 24u);
            sp.top_p = 0.70f + 0.28f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            sp.min_p = 0.02f + 0.08f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
        } else if (mode == 3) {
            // Coupled Gumbel-Max T > 0 WITH presence + frequency + repetition penalties + last_n!
            sp.temperature = 0.6f + 0.7f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            sp.top_k = 16;
            sp.top_p = 0.92f;
            sp.presence_penalty = 0.4f + 0.6f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            sp.frequency_penalty = 0.2f + 0.5f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            sp.repetition_penalty = 1.15f + 0.35f * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            sp.penalty_last_n = (trial % 12 == 3) ? 8 : 64;
            ++penalty_trials;
        } else if (mode == 4) {
            // Greedy T = 0 WITH penalties + logit_bias + suppressed_token_id!
            sp.temperature = 0.0f;
            sp.presence_penalty = 0.5f;
            sp.frequency_penalty = 0.35f;
            sp.repetition_penalty = 1.25f;
            sp.penalty_last_n = 16;
            sp.suppressed_token_id = static_cast<int32_t>(rng() % 20u);
            sp.logit_bias.push_back({static_cast<int32_t>(rng() % kVocab), 1.75f});
            sp.logit_bias.push_back({static_cast<int32_t>(rng() % kVocab), -100.0f});
            ++penalty_trials;
        } else {
            // Pre-extracted Top-K slice mode (T > 0, top_k <= 32, WITH penalties on full-coverage K = kVocab)
            sp.temperature = 0.75f;
            sp.top_k = 12;
            sp.top_p = 0.90f;
            sp.min_p = 0.03f;
            sp.presence_penalty = 0.45f;
            sp.frequency_penalty = 0.25f;
            sp.repetition_penalty = 1.18f;
            sp.penalty_last_n = 32;
            ++topk_trials;
            ++penalty_trials;
        }

        // Seed prompt prefix & penalty state.
        const int32_t prompt_len = 4 + static_cast<int32_t>(rng() % 12u);
        std::vector<int32_t> prompt(static_cast<size_t>(prompt_len));
        for (int32_t i = 0; i < prompt_len; ++i) {
            prompt[static_cast<size_t>(i)] = static_cast<int32_t>(rng() % (kVocab - 1));
        }

        TreePenaltyState serial_pen;
        serial_pen.seed_prompt(prompt);
        TreePenaltyState tree_pen = serial_pen;

        const int32_t max_tokens = 3 + static_cast<int32_t>(rng() % 14u);
        const bool stop_on_eos = (trial % 7 != 0);

        // 1. Run reference SERIAL decoding to generate the ground-truth token trajectory.
        std::vector<int32_t> serial_ctx = prompt;
        std::vector<int32_t> serial_emitted;
        std::vector<float> row_logits;
        std::vector<float> scratch;
        for (int32_t step = 0; step < max_tokens; ++step) {
            const int32_t abs_pos = static_cast<int32_t>(serial_ctx.size()) - 1;
            make_causal_logits(model_seed, kVocab, serial_ctx, row_logits);
            // Periodically boost EOS to exercise immediate EOS clamping!
            if (trial % 5 == 0 && step == (trial % 4) + 1) {
                row_logits[static_cast<size_t>(kEosId)] = 18.0f;
            }
            const int32_t y = TreeVerifyDriver::sample_row_full(
                row_logits.data(), kVocab, sp, seed_key, static_cast<uint64_t>(abs_pos),
                &serial_pen, scratch);
            serial_emitted.push_back(y);
            serial_pen.push_generated(y, sp);
            serial_ctx.push_back(y);
            if (stop_on_eos && is_eos(y)) break;
        }

        // 2. Run TREE SPECULATIVE decoding over arbitrary branching trees up to M = 32!
        std::vector<int32_t> tree_ctx = prompt;
        std::vector<int32_t> tree_emitted;
        // Simulated KV cache: stores the exact token sequence written at each KV slot.
        std::vector<int32_t> kv_tokens(static_cast<size_t>(prompt_len + max_tokens + kMaxTreeNodes + 8), -1);
        for (int32_t i = 0; i < prompt_len - 1; ++i) kv_tokens[static_cast<size_t>(i)] = prompt[static_cast<size_t>(i)];

        int guard_rounds = 0;
        while (static_cast<int32_t>(tree_emitted.size()) < max_tokens && guard_rounds < max_tokens + 4) {
            ++guard_rounds;
            const int32_t anchor_pos = static_cast<int32_t>(tree_ctx.size()) - 1;
            const int32_t anchor_tok = tree_ctx.back();

            // Seed likely tokens from the ground truth tail to exercise deep multi-node matches & forks!
            std::vector<int32_t> likely;
            const size_t emitted_now = tree_emitted.size();
            for (size_t j = emitted_now; j < std::min(serial_emitted.size(), emitted_now + 6u); ++j) {
                likely.push_back(serial_emitted[j]);
            }
            const int32_t target_m = 2 + static_cast<int32_t>(rng() % static_cast<uint64_t>(kMaxTreeNodes - 1));
            const XeTreePlan plan = make_random_tree(rng, anchor_tok, kVocab, target_m, likely);
            check(plan.validate(), "random tree plan must satisfy topological & mask invariants");

            const int32_t M = plan.num_nodes;
            std::vector<float> all_logits(static_cast<size_t>(M) * static_cast<size_t>(kVocab));
            std::vector<int32_t> node_path;
            for (int32_t n = 0; n < M; ++n) {
                // Reconstruct exact ancestor token path for node n.
                node_path.clear();
                for (int32_t u = n; u >= 0; u = plan.parent_idx[static_cast<size_t>(u)]) {
                    node_path.push_back(plan.tokens[static_cast<size_t>(u)]);
                }
                std::reverse(node_path.begin(), node_path.end());
                std::vector<int32_t> full_prefix(tree_ctx.begin(), tree_ctx.end() - 1);
                full_prefix.insert(full_prefix.end(), node_path.begin(), node_path.end());

                make_causal_logits(model_seed, kVocab, full_prefix, row_logits);
                const int32_t gen_step = static_cast<int32_t>(full_prefix.size()) - prompt_len;
                if (trial % 5 == 0 && gen_step == (trial % 4) + 1) {
                    row_logits[static_cast<size_t>(kEosId)] = 18.0f;
                }
                std::copy(row_logits.begin(), row_logits.end(),
                          all_logits.begin() + static_cast<ptrdiff_t>(n) * kVocab);
                // Simulate target writing node n's KV row to slot anchor_pos + n.
                kv_tokens[static_cast<size_t>(anchor_pos + n)] = plan.tokens[static_cast<size_t>(n)];
            }

            TreeVerifyResult vr{};
            if (mode == 5) {
                // Pre-extracted Top-K slice mode (full K = kVocab so penalties see every token exactly).
                std::vector<float> tk_vals(static_cast<size_t>(M) * static_cast<size_t>(kVocab));
                std::vector<int32_t> tk_idxs(static_cast<size_t>(M) * static_cast<size_t>(kVocab));
                std::vector<float> rvals;
                std::vector<int32_t> ridxs;
                for (int32_t n = 0; n < M; ++n) {
                    std::vector<float> row(
                        all_logits.begin() + static_cast<ptrdiff_t>(n) * kVocab,
                        all_logits.begin() + static_cast<ptrdiff_t>(n + 1) * kVocab);
                    extract_topk_row(row, kVocab, rvals, ridxs);
                    std::copy(rvals.begin(), rvals.end(), tk_vals.begin() + static_cast<ptrdiff_t>(n) * kVocab);
                    std::copy(ridxs.begin(), ridxs.end(), tk_idxs.begin() + static_cast<ptrdiff_t>(n) * kVocab);
                }
                vr = TreeVerifyDriver::verify_topk_rows(
                    plan, anchor_pos, tk_vals.data(), tk_idxs.data(), kVocab, nullptr,
                    sp, seed_key, &tree_pen, /*commit_penalty=*/true,
                    static_cast<int32_t>(tree_emitted.size()), max_tokens, stop_on_eos, is_eos);
            } else {
                vr = TreeVerifyDriver::verify_full_logits(
                    plan, anchor_pos, all_logits.data(), kVocab,
                    sp, seed_key, &tree_pen, /*commit_penalty=*/true,
                    static_cast<int32_t>(tree_emitted.size()), max_tokens, stop_on_eos, is_eos);
            }

            // Apply KvRemapPlan in-place and assert every compacted KV row holds the exact winning prefix token!
            if (vr.needs_compact()) ++total_compactions;
            for (int32_t m = 0; m < vr.kv_remap_plan.num_copies; ++m) {
                const auto mv = vr.kv_remap_plan.ops[static_cast<size_t>(m)];
                kv_tokens[static_cast<size_t>(mv.dst_pos)] = kv_tokens[static_cast<size_t>(mv.src_pos)];
            }
            for (int32_t d = 0; d < vr.n_commit; ++d) {
                const int32_t expected_tok = (d == 0) ? anchor_tok : vr.accepted_tokens[static_cast<size_t>(d - 1)];
                check(kv_tokens[static_cast<size_t>(anchor_pos + d)] == expected_tok,
                      "KvRemapPlan in-place compaction must place exact winning path tokens without aliasing");
            }

            total_accepted += vr.accepted;
            ++total_steps_verified;
            if (vr.clamped && vr.hit_eos) ++total_eos_clamps;
            if (vr.clamped && !vr.hit_eos) ++total_max_clamps;

            for (int32_t d = 0; d < vr.accepted; ++d) {
                const int32_t et = vr.accepted_tokens[static_cast<size_t>(d)];
                tree_emitted.push_back(et);
                tree_ctx.push_back(et);
            }
            if (vr.n_commit > vr.accepted) {
                tree_emitted.push_back(vr.bonus_token);
                tree_ctx.push_back(vr.bonus_token);
            }
            if (vr.hit_eos) break;
        }

        // Exact trajectory parity check: ndiff MUST be 0!
        bool exact = (tree_emitted.size() == serial_emitted.size());
        if (exact) {
            for (size_t i = 0; i < serial_emitted.size(); ++i) {
                if (tree_emitted[i] != serial_emitted[i]) {
                    exact = false;
                    break;
                }
            }
        }
        check(exact, "TreeVerifyDriver trajectory must be 100% bit-identical (ndiff = 0) to serial decode");
        check(tree_pen.recent_tokens() == serial_pen.recent_tokens(),
              "TreeVerifyDriver penalty history must stay 100% identical to serial decode after EOS/max_tokens");
    }

    std::printf("[ok] TreeVerifyDriver ndiff=0 fuzz: %d trials (%d penalty trials, %d topk trials), "
                "%d tree rounds, %d accepted tokens, %d compactions, %d EOS clamps, %d max_tokens clamps -> 0 diffs!\n",
                kTrials, penalty_trials, topk_trials, total_steps_verified, total_accepted,
                total_compactions, total_eos_clamps, total_max_clamps);
}

// -----------------------------------------------------------------------------
// Test 2: SAMTreeDrafter zero-alloc, <= 8 MiB RAM, bounded compaction,
//         deterministic tie-breaking, branch donation, and Muse/Qwen4 bridges
// -----------------------------------------------------------------------------
void test_sam_tree_drafter_unit_and_zero_alloc() {
    SAMTreeDrafter default_sam;
    check(default_sam.memory_bytes() <= 8u * 1024u * 1024u,
          "default SAMTreeDrafter arena must be <= 8 MiB");
    std::printf("[ok] SAMTreeDrafter default arena: %.3f MiB (<= 8.000 MiB, 0 B VRAM)\n",
                static_cast<double>(default_sam.memory_bytes()) / (1024.0 * 1024.0));

    // Zero hot-path heap allocation verification.
    const std::vector<int32_t> prompt = {
        10, 20, 30, 40, 50, 60, 70, 80,
        10, 20, 30, 40, 51, 61, 71, 81,
        10, 20, 30, 40, 50, 60, 70, 82,
        10, 20, 30, 40, 52, 62, 72, 83,
    };
    XeTreePlan primary;
    primary.init_root(40);
    const int32_t p1 = primary.add_child(0, 50, 0.9f, XeTreeNodeSource::Primary);
    primary.add_child(p1, 999, 0.4f, XeTreeNodeSource::Primary);

    int32_t chain_buf[16]{};

    g_allocs.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);

    default_sam.ingest_prompt(prompt.data(), static_cast<int>(prompt.size()));
    default_sam.append(10);
    default_sam.append(20);
    default_sam.append(30);

    const XeTreePlan tree1 = default_sam.propose_tree(40, 16);
    const XeTreePlan tree2 = default_sam.propose_tree(40, 16);
    const int chain_n = default_sam.propose_chain(40, chain_buf, 8);
    const int donated = default_sam.donate_branches_into(primary, 16, 40, 2, 6);
    default_sam.reset();

    g_track_allocs.store(false, std::memory_order_relaxed);
    const uint64_t hot_allocs = g_allocs.load(std::memory_order_relaxed);
    check(hot_allocs == 0u, "SAMTreeDrafter hot paths must perform strictly 0 heap allocations");

    check(tree1.validate(), "SAMTreeDrafter proposed tree must satisfy all tree invariants");
    check(tree1.num_nodes >= 4 && tree1.num_nodes <= 16, "SAMTreeDrafter emits multi-branch tree");
    check(tree1.root_match_len >= 4, "SAM matches exact 4-token suffix [10,20,30,40]");
    // Deterministic tie-breaking: identical calls produce identical trees.
    check(tree1.num_nodes == tree2.num_nodes &&
              tree1.tokens == tree2.tokens &&
              tree1.parent_idx == tree2.parent_idx &&
              tree1.depth == tree2.depth &&
              tree1.tree_mask == tree2.tree_mask,
          "SAMTreeDrafter proposals must be 100% deterministic");
    // Multi-branching check: root (40) should branch to at least {50, 51, 52}.
    int root_children = 0;
    for (int i = 1; i < tree1.num_nodes; ++i) {
        if (tree1.parent_idx[static_cast<size_t>(i)] == 0) ++root_children;
    }
    check(root_children >= 2, "SAMTreeDrafter must emit multi-branch forks from ambiguous suffixes");
    check(chain_n >= 3 && chain_buf[0] == 50 && chain_buf[1] == 60 && chain_buf[2] == 70,
          "SAMTreeDrafter propose_chain picks highest-frequency/recency continuation");

    // Branch donation check: primary node [40 -> 50 -> 999] preserved, SAM donates [50 -> 60 -> 70] and [40 -> 51/52]!
    check(primary.validate(), "primary tree after SAM donation must remain valid");
    check(donated > 0, "SAM donor must add novel continuation branches into spare slots");
    check(primary.find_child(0, 50) == 1 && primary.find_child(1, 999) == 2,
          "SAM donation must never overwrite primary DFlash-2 nodes");
    check(primary.find_child(1, 60) >= 0,
          "SAM donation must attach novel continuation under shared primary prefix node");

    // Bounded compaction stress test: small arena (max_states=256), push 6,000 tokens -> triggers multiple compactions!
    SamTreeConfig small_cfg{};
    small_cfg.max_states = 256;
    small_cfg.max_edges = 512;
    small_cfg.hash_bits = 10;
    small_cfg.ring_cap = 256;
    small_cfg.retain_on_compact = 64;
    SAMTreeDrafter compact_sam(small_cfg);
    const size_t cap_bytes = compact_sam.memory_bytes();
    for (int i = 0; i < 6000; ++i) {
        compact_sam.append(100 + ((i * 7 + (i / 29)) % 41));
    }
    // Append a distinct recent pattern after compaction and verify exact lookup survives!
    // Feed [9001..9006, 9001, 9002, 9003] as committed history, then pass 9004 as pending anchor -> must predict 9005 -> 9006!
    const int32_t recent[9] = {9001, 9002, 9003, 9004, 9005, 9006, 9001, 9002, 9003};
    compact_sam.observe_tokens(recent, 9);
    const XeTreePlan post_cmp = compact_sam.propose_tree(9004, 8);
    check(compact_sam.stats().compactions >= 10u, "bounded arena must compact cleanly under long streams");
    check(compact_sam.memory_bytes() == cap_bytes, "compaction must never grow arena memory");
    check(post_cmp.validate() && post_cmp.find_child(0, 9005) >= 0,
          "post-compaction SAM must retain recent suffix continuations exactly");

    // Integration bridge checks: MuseSpecPolicy (live observe-anchor contract) + muse_donate_sam_branches + Qwen4SamTreeSession.
    xe2::MuseSpecPolicy mpol(7);
    std::vector<int> prompt_i(prompt.begin(), prompt.end());
    mpol.observe(prompt_i.data(), prompt_i.size());
    mpol.observe(10);
    mpol.observe(20);
    mpol.observe(30);
    mpol.observe(40);  // Live Muse contract: anchor is observed into policy before propose/donate.
    xe2::MuseTreePlan mplan;
    mplan.init_root(40);
    mplan.add_child(0, 50);
    const int muse_don = xe2::muse_donate_sam_branches(mpol.sam(), mplan, 12, 2, 6);
    check(muse_don > 0 && mplan.num_nodes > 2 && mplan.num_nodes <= 12,
          "muse_donate_sam_branches merges SAM branches cleanly into MuseTreePlan");

    xe2::Qwen4SamTreeSession q4s;
    q4s.ingest_prompt(prompt.data(), static_cast<int>(prompt.size()));
    q4s.observe_token(10);
    q4s.observe_token(20);
    q4s.observe_token(30);
    const auto fork = q4s.propose_one_fork(40, 8);
    check(fork.has_fork && fork.m_ver >= 4 && fork.m_ver <= 8 && fork.plan.validate(),
          "Qwen4SamTreeSession::propose_one_fork emits valid M=4..8 1-fork dense-QSA tree");

    std::printf("[ok] SAMTreeDrafter unit/zero-alloc/compaction/bridges: 0 hot allocs, %llu compactions, "
                "muse_donated=%d, qwen4_1fork_M=%d\n",
                static_cast<unsigned long long>(compact_sam.stats().compactions), muse_don, fork.m_ver);
}

// -----------------------------------------------------------------------------
// Test 3: SAMTreeDrafter microbenchmark (< 20 us for M=16) & realistic C++/JSON/
//         agent-edit acceptance rate + lossless decode speedup simulation
//         using the EXACT live MuseSpecPolicy observe/propose loop order
// -----------------------------------------------------------------------------
struct TraceBenchResult {
    const char* name = "";
    double mean_propose_us = 0.0;
    double p99_propose_us = 0.0;
    double mean_append_us = 0.0;
    double mean_accepted = 0.0;
    double tokens_per_step = 0.0;
    double simulated_speedup = 0.0;
};

TraceBenchResult run_sam_trace_benchmark(const char* name, const std::vector<int32_t>& prompt,
                                         const std::vector<int32_t>& generated) {
    xe2::MuseSpecPolicy policy(xe2::MuseSpecPolicy::kMaxDraft);
    std::vector<int> prompt_i(prompt.begin(), prompt.end());
    const auto t_ing0 = std::chrono::steady_clock::now();
    policy.observe(prompt_i.data(), prompt_i.size());
    const auto t_ing1 = std::chrono::steady_clock::now();
    const double append_us =
        std::chrono::duration<double, std::micro>(t_ing1 - t_ing0).count() / std::max<size_t>(1u, prompt.size());

    if (generated.empty()) {
        return TraceBenchResult{name, 0.0, 0.0, append_us, 0.0, 1.0, 1.0};
    }

    // Exact live Muse loop contract (src/main.cpp run_muse_glimmer_session):
    // prefill emits generated[0] (first_tok), policy observes prompt then first_tok,
    // and each round proposes from prev_tok then observes step.emitted.
    int32_t cur_tok = generated[0];
    policy.observe(static_cast<int>(cur_tok));

    std::vector<double> propose_lat_us;
    propose_lat_us.reserve(generated.size());
    std::vector<int> emitted_buf;
    emitted_buf.reserve(16);

    size_t idx = 1;
    int64_t total_acc = 0;
    int64_t total_rounds = 0;
    int64_t total_emitted = 0;
    double total_verify_ms = 0.0;
    constexpr double kSerialStepMs = 10.0;  // normalized 10 ms/step reference

    while (idx < generated.size()) {
        XeTreePlan plan;
        const auto tp0 = std::chrono::steady_clock::now();
        (void)policy.propose_sam_tree(static_cast<int>(cur_tok), 16, plan);
        const auto tp1 = std::chrono::steady_clock::now();
        propose_lat_us.push_back(std::chrono::duration<double, std::micro>(tp1 - tp0).count());

        // Exact lossless greedy verification against the true generated token stream!
        int32_t cur = 0;
        int32_t acc = 0;
        emitted_buf.clear();
        while (idx + static_cast<size_t>(acc) < generated.size()) {
            const int32_t target_next = generated[idx + static_cast<size_t>(acc)];
            const int32_t child = plan.find_child(cur, target_next);
            if (child >= 0) {
                emitted_buf.push_back(static_cast<int>(target_next));
                cur = child;
                ++acc;
            } else {
                break;
            }
        }
        // Emit `acc` accepted tokens + 1 bonus token (if stream remains).
        if (idx + static_cast<size_t>(acc) < generated.size()) {
            emitted_buf.push_back(static_cast<int>(generated[idx + static_cast<size_t>(acc)]));
        }
        // Live Muse observe order: feed step.emitted into policy after verify.
        policy.observe(emitted_buf.data(), emitted_buf.size());
        if (!emitted_buf.empty()) {
            cur_tok = static_cast<int32_t>(emitted_buf.back());
        }
        const int32_t emitted = static_cast<int32_t>(emitted_buf.size());
        idx += static_cast<size_t>(emitted);
        total_acc += acc;
        total_emitted += emitted;
        ++total_rounds;

        // Xe2 bandwidth-bound verify cost model: M=1 -> 10.0 ms, M<=16 -> 10.0 + 0.12*(M-1) ms (~11.8 ms at M=16).
        const double step_ms = (plan.num_nodes <= 1) ? kSerialStepMs
                                                     : (kSerialStepMs + 0.12 * static_cast<double>(plan.num_nodes - 1));
        total_verify_ms += step_ms;
    }

    std::sort(propose_lat_us.begin(), propose_lat_us.end());
    const double mean_us = std::accumulate(propose_lat_us.begin(), propose_lat_us.end(), 0.0) /
                           std::max<size_t>(1u, propose_lat_us.size());
    const double p99_us = propose_lat_us.empty()
                              ? 0.0
                              : propose_lat_us[std::min(propose_lat_us.size() - 1u,
                                                        (propose_lat_us.size() * 99u) / 100u)];
    const double serial_ms = static_cast<double>(total_emitted) * kSerialStepMs;
    const double tps = static_cast<double>(total_emitted) / std::max<double>(1.0, static_cast<double>(total_rounds));
    return TraceBenchResult{
        name,
        mean_us,
        p99_us,
        append_us,
        static_cast<double>(total_acc) / std::max<double>(1.0, static_cast<double>(total_rounds)),
        tps,
        serial_ms / std::max(1e-6, total_verify_ms),
    };
}

void test_sam_tree_microbenchmark_and_speedup() {
    std::mt19937_64 rng(0xC0FFEE2026ULL);

    // 1. Realistic C++ code trace: repeated struct/method idioms, headers, variable names, localized edits.
    std::vector<int32_t> cpp_prompt, cpp_gen;
    const std::vector<std::vector<int32_t>> cpp_idioms = {
        {101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112},  // const auto& x = ...;
        {201, 202, 203, 204, 205, 206, 207, 208, 209, 210},            // for (int i = 0; i < n; ++i) {
        {301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311},       // if (ptr != nullptr) return ...;
        {401, 402, 403, 404, 405, 406, 407, 408},                      // std::clamp(val, lo, hi);
    };
    for (int b = 0; b < 120; ++b) {
        const auto& id = cpp_idioms[static_cast<size_t>(b % 4)];
        cpp_prompt.insert(cpp_prompt.end(), id.begin(), id.end());
        cpp_prompt.push_back(500 + (b % 9));
        cpp_prompt.push_back(600 + (b % 5));
    }
    for (int b = 0; b < 45; ++b) {
        const auto& id = cpp_idioms[static_cast<size_t>(b % 4)];
        cpp_gen.insert(cpp_gen.end(), id.begin(), id.end());
        cpp_gen.push_back(500 + (b % 9));
        cpp_gen.push_back((b % 3 == 0) ? (900 + b) : (600 + (b % 5)));
    }

    // 2. Realistic JSON structured API trace: repeated schema keys with varying values.
    std::vector<int32_t> json_prompt, json_gen;
    const std::vector<int32_t> json_rec = {
        10, 11, 12, 13, 14, 15,  // {"id":
        20, 21, 22, 23, 24,      // , "status": "ok"
        30, 31, 32, 33, 34, 35,  // , "latency_ms":
        40, 41, 42, 43, 44,      // , "tokens":
        50, 51,                  // }\n
    };
    for (int r = 0; r < 60; ++r) {
        for (size_t j = 0; j < json_rec.size(); ++j) {
            json_prompt.push_back(json_rec[j]);
            if (j == 5 || j == 16 || j == 21) json_prompt.push_back(2000 + (r % 11));
        }
    }
    for (int r = 0; r < 28; ++r) {
        for (size_t j = 0; j < json_rec.size(); ++j) {
            json_gen.push_back(json_rec[j]);
            if (j == 5 || j == 16 || j == 21) json_gen.push_back(2000 + static_cast<int32_t>(rng() % 18u));
        }
    }

    // 3. Realistic Agent-Edit trace: 2048-token file in prompt rewritten with ~10% localized edits.
    std::vector<int32_t> edit_prompt;
    edit_prompt.reserve(2048);
    for (int i = 0; i < 2048; ++i) {
        edit_prompt.push_back(3000 + static_cast<int32_t>(rng() % 400u));
    }
    std::vector<int32_t> edit_gen(edit_prompt.begin() + 400, edit_prompt.begin() + 1100);
    // Apply 12 localized 3-token edits inside the rewritten slice.
    for (int e = 0; e < 12; ++e) {
        const size_t pos = static_cast<size_t>(e * 55 + 20);
        edit_gen[pos] = 9500 + e * 3;
        edit_gen[pos + 1] = 9501 + e * 3;
        edit_gen[pos + 2] = 9502 + e * 3;
    }

    const TraceBenchResult r_cpp = run_sam_trace_benchmark("C++ idioms", cpp_prompt, cpp_gen);
    const TraceBenchResult r_json = run_sam_trace_benchmark("JSON schema", json_prompt, json_gen);
    const TraceBenchResult r_edit = run_sam_trace_benchmark("Agent file edit", edit_prompt, edit_gen);

    for (const auto& r : {r_cpp, r_json, r_edit}) {
        std::printf("[bench] SAM M=16 %-16s: propose=%.2f us (p99=%.2f us), append=%.3f us/tok, "
                    "mean_acc=%.2f, tok/step=%.2f, sim_speedup=%.2fx\n",
                    r.name, r.mean_propose_us, r.p99_propose_us, r.mean_append_us,
                    r.mean_accepted, r.tokens_per_step, r.simulated_speedup);
        check(r.mean_propose_us < 20.0, "SAM M=16 tree proposal mean latency must be < 20 us");
        check(r.simulated_speedup >= 1.8, "SAM lossless simulated speedup on structured/code/edit traces must be >= 1.8x");
    }
}

// -----------------------------------------------------------------------------
// Test 4: SpecCostModel closed-form K*(C), monotonicity across C=1..32,
//         anti-thrashing hysteresis, unbiased alpha, and ITL prefill chunking
// -----------------------------------------------------------------------------
void test_spec_cost_model() {
    // 4a. Unbiased geometric MLE alpha recovery as K varies dynamically across {2, 4, 8, 12}.
    {
        SpecCostConfig cfg{};
        cfg.alpha_decay = 0.992;  // slow decay for tight statistical recovery
        for (double true_alpha : {0.25, 0.55, 0.80}) {
            SpecCostModel model(cfg);
            std::mt19937_64 rng(0xABCD1234ULL + static_cast<uint64_t>(true_alpha * 1000.0));
            std::uniform_real_distribution<double> uni(0.0, 1.0);
            const int ks[4] = {2, 4, 8, 12};
            for (int step = 0; step < 3000; ++step) {
                const int K = ks[step % 4];
                int acc = 0;
                while (acc < K && uni(rng) < true_alpha) ++acc;
                model.observe_acceptance(K, acc);
            }
            const double est = model.alpha();
            check(std::fabs(est - true_alpha) < 0.045,
                  "SpecCostModel geometric MLE alpha must converge without bias under varying K");
        }
    }

    // 4b. Dense & MoE monotonic K*(C) adaptation across C = 1, 4, 8, 16, 32.
    const int concurrencies[5] = {1, 4, 8, 16, 32};
    for (int regime = 0; regime < 2; ++regime) {
        SpecCostConfig cfg{};
        cfg.is_moe = (regime == 1);
        cfg.num_experts = 256;
        cfg.moe_top_k = 8;
        cfg.xmx_row_knee = 16;
        cfg.base_decode_ms = (regime == 1) ? 8.3 : 12.0;
        cfg.per_slot_decode_ms = 0.25;
        cfg.per_row_compute_ms = (regime == 1) ? 0.40 : 0.60;
        cfg.per_row_kv_ms = 0.08;
        cfg.moe_ref_ms = 12.5;
        cfg.draft_fixed_ms = 0.02;  // zero-sidecar SAM
        cfg.init_alpha = 0.72;

        SpecCostModel model(cfg);
        int prev_k = SpecCostModel::kMaxDraftK + 1;
        int ks_out[5] = {};
        for (int i = 0; i < 5; ++i) {
            const int C = concurrencies[i];
            const int k_star = model.optimal_k_stateless(C);
            const double k_cont = model.solve_continuous_k_star(C);
            ks_out[i] = k_star;
            // Verify monotonic non-increasing K*(C) as concurrency increases!
            check(k_star <= prev_k, "SpecCostModel K*(C) must be monotonically non-increasing across C=1..32");
            // Verify discrete K*(C) achieves >= throughput of serial K=0 and all neighbors.
            const double r_star = model.throughput_rate(C, k_star);
            check(r_star >= model.throughput_rate(C, 0) - 1e-12,
                  "optimal K*(C) must never be slower than serial K=0");
            if (k_star > 0) {
                check(r_star >= model.throughput_rate(C, k_star - 1) - 1e-12,
                      "optimal K*(C) must beat K*-1");
            }
            if (k_star < SpecCostModel::kMaxDraftK) {
                check(r_star >= model.throughput_rate(C, k_star + 1) - 1e-12,
                      "optimal K*(C) must beat K*+1");
            }
            // Verify continuous closed-form Newton solver tracks the discrete optimum closely on linear regimes.
            if (!cfg.is_moe && C >= 16) {
                check(std::fabs(k_cont - static_cast<double>(k_star)) <= 1.5,
                      "closed-form continuous K*(C) must agree with discrete optimum past XMX knee");
            }
            prev_k = k_star;
        }
        check(ks_out[0] > ks_out[4],
              "SpecCostModel must reduce K*(C) substantially from C=1 to C=32");
        std::printf("[ok] SpecCostModel (%s, alpha=%.2f) K*(C): C=1->%d, C=4->%d, C=8->%d, C=16->%d, C=32->%d\n",
                    cfg.is_moe ? "MoE-256" : "Dense-XMX", model.alpha(),
                    ks_out[0], ks_out[1], ks_out[2], ks_out[3], ks_out[4]);
    }

    // 4c. Anti-thrashing hysteresis under stationary noisy EWMA observations (0 heap allocs verified too!).
    {
        SpecCostConfig cfg{};
        cfg.init_alpha = 0.68;
        cfg.hysteresis_margin = 0.03;
        SpecCostModel model(cfg);
        // Freeze stationary ground-truth latencies from the initial model before injecting measurement noise.
        std::array<double, SpecCostModel::kMaxDraftK + 1> true_ver_ms{};
        const double true_dec_ms = model.t_decode(4);
        for (int k = 0; k <= SpecCostModel::kMaxDraftK; ++k) {
            true_ver_ms[static_cast<size_t>(k)] = model.t_verify(4, k);
        }
        std::mt19937_64 rng(0x13579BDFULL);
        std::normal_distribution<double> noise(0.0, 0.025);
        std::uniform_real_distribution<double> uni(0.0, 1.0);

        g_allocs.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);

        int prev = model.optimal_k(4);
        int switches = 0;
        for (int step = 0; step < 400; ++step) {
            const int k_used = std::max(1, prev);
            const double t_dec = true_dec_ms * (1.0 + noise(rng));
            const double t_ver = true_ver_ms[static_cast<size_t>(k_used)] * (1.0 + noise(rng));
            model.observe_decode(4, t_dec);
            model.observe_verify(4, k_used, t_ver, 0.02);
            int acc = 0;
            while (acc < k_used && uni(rng) < 0.68) ++acc;
            model.observe_acceptance(k_used, acc);
            const int cur = model.optimal_k(4);
            if (cur != prev) {
                ++switches;
                prev = cur;
            }
        }
        g_track_allocs.store(false, std::memory_order_relaxed);
        check(g_allocs.load(std::memory_order_relaxed) == 0u,
              "SpecCostModel hot paths must perform strictly 0 heap allocations");
        check(switches <= 4, "SpecCostModel hysteresis must prevent K*(C) thrashing under noisy telemetry");
        std::printf("[ok] SpecCostModel anti-thrashing: %d switches across 400 noisy steps (0 allocs)\n", switches);
    }

    // 4d. ITL-budgeted prefill chunk sizing + Qwen4VerifyCost bridge.
    {
        SpecCostConfig cfg{};
        cfg.base_decode_ms = 10.0;
        cfg.per_slot_decode_ms = 0.4;
        cfg.prefill_fixed_ms = 2.0;
        cfg.prefill_ms_per_tok = 0.05;  // 20,000 tok/s
        cfg.min_prefill_chunk = 64;
        cfg.max_prefill_chunk = 2048;
        cfg.prefill_chunk_align = 64;
        SpecCostModel model(cfg);

        const int ch_tight = model.optimal_prefill_chunk(1, 30.0, 0);
        const int ch_med = model.optimal_prefill_chunk(1, 60.0, 0);
        const int ch_loose = model.optimal_prefill_chunk(1, 150.0, 0);
        const int ch_high_c = model.optimal_prefill_chunk(32, 60.0, 0);
        check(ch_tight % 64 == 0 && ch_med % 64 == 0 && ch_loose % 64 == 0 && ch_high_c % 64 == 0,
              "optimal_prefill_chunk must align to Xe2 64-token tile boundary");
        check(ch_tight < ch_med && ch_med < ch_loose,
              "optimal_prefill_chunk must grow monotonically with ITL budget");
        check(ch_high_c <= ch_med,
              "optimal_prefill_chunk must shrink as concurrency C increases");

        xe2::Qwen4VerifyCost q4vc(/*tp_world=*/1);
        for (int s = 0; s < 4; ++s) {
            q4vc.observe(4, 10.5, 1.4);
            q4vc.observe(8, 13.8, 1.4);
        }
        const SpecCostModel bridged = xe2::qwen4_make_spec_cost_model(q4vc, 256, 8);
        check(bridged.snapshot().verify_obs >= 2u && bridged.t_verify(1, 7) > bridged.t_decode(1),
              "qwen4_make_spec_cost_model bridges measured Qwen4VerifyCost bins cleanly");
        std::printf("[ok] SpecCostModel prefill chunks: ITL=30ms->%d, 60ms->%d (C=32->%d), 150ms->%d\n",
                    ch_tight, ch_med, ch_high_c, ch_loose);
    }
}

// -----------------------------------------------------------------------------
// Test 5: Live Muse loop observe/propose regression (Grok 4.7 falsifier)
//         Replicates exact main.cpp:10085-10099 sequence:
//           observe(prompt) -> observe(first_tok) -> propose_sam_tree(anchor)
//           + muse_donate_sam_branches(...) -> verify -> observe(step.emitted)
// -----------------------------------------------------------------------------
void test_live_muse_loop_observe_propose_regression() {
    // Prompt mirrors Grok 4.7's exact falsifier: 3 branching continuations after [10, 20, 30, 40],
    // ending with suffix [10, 20, 30], while prefill emits first_tok = 40.
    const std::vector<int> prompt = {
        10, 20, 30, 40, 50, 60, 70, 80,
        99,
        10, 20, 30, 40, 51, 61, 71, 81,
        98,
        10, 20, 30, 40, 50, 60, 70, 82,
        97,
        10, 20, 30, 40, 52, 62, 72,
        96,
        10, 20, 30,
    };
    const int first_tok = 40;

    xe2::MuseSpecPolicy policy(xe2::MuseSpecPolicy::kMaxDraft);
    policy.observe(prompt.data(), prompt.size());
    policy.observe(first_tok);
    check(policy.sam_pending_token() == first_tok,
          "MuseSpecPolicy must keep current verify anchor pending for SAM");

    // Round 1: propose_sam_tree(40) MUST find multi-node branching tree (NOT nodes=1 / match=1!).
    XeTreePlan sam_plan;
    const int n_nodes = policy.propose_sam_tree(first_tok, 12, sam_plan);
    check(n_nodes > 1 && sam_plan.validate(),
          "live Muse order propose_sam_tree(anchor) must produce multi-node tree (nodes > 1)");
    check(sam_plan.root_match_len == 4,
          "live Muse order propose_sam_tree(anchor) must match full 4-token suffix [10,20,30,40]");
    check(sam_plan.find_child(0, 50) >= 0 && sam_plan.find_child(0, 51) >= 0 && sam_plan.find_child(0, 52) >= 0,
          "live Muse order propose_sam_tree(anchor) must branch to all {50, 51, 52} continuations");

    // DFlash-2 SAM donor with min_match_len=3 MUST donate novel branches into spare verify slots.
    xe2::MuseTreePlan mplan;
    mplan.init_root(first_tok);
    mplan.add_child(0, 50);
    const int donated = xe2::muse_donate_sam_branches(policy.sam(), mplan, 12, /*min_match_len=*/3, /*max_depth=*/6);
    check(donated > 0 && mplan.num_nodes > 2,
          "live Muse order muse_donate_sam_branches(min_match=3) must donate >0 branches");

    // Simulate Round 1 verify accepting [50, 60] + bonus 70 -> emitted = {50, 60, 70}.
    const std::vector<int> round1_emitted = {50, 60, 70};
    policy.observe(round1_emitted.data(), round1_emitted.size());
    check(policy.sam_pending_token() == 70,
          "after observing step.emitted, bonus token 70 becomes next pending anchor");

    // MuseContextCopy must see the latest observed token 70 immediately (7-token suffix -> bin 1 -> proposes 82),
    // while SAM keeps 70 pending so both contracts hold simultaneously!
    std::vector<int32_t> copy_draft;
    policy.propose_copy(6, copy_draft);
    check(!copy_draft.empty() && copy_draft[0] == 82,
          "MuseContextCopy must still observe latest anchor immediately while SAM lags anchor by 1 token");

    // Round 2: propose_sam_tree(70) MUST match 7-token suffix [10,20,30,40,50,60,70] and branch to {80, 82}!
    XeTreePlan sam_plan2;
    const int n_nodes2 = policy.propose_sam_tree(70, 12, sam_plan2);
    check(n_nodes2 > 1 && sam_plan2.validate(),
          "Round 2 live Muse propose_sam_tree(70) must produce multi-node tree");
    check(sam_plan2.root_match_len == 7,
          "Round 2 live Muse propose_sam_tree(70) must match full 7-token suffix");
    check(sam_plan2.find_child(0, 80) >= 0 && sam_plan2.find_child(0, 82) >= 0,
          "Round 2 live Muse propose_sam_tree(70) must propose both continuations {80, 82}");

    // Edge case: consecutive repeated token [..., 40] + first_tok=40 MUST NOT drop the first 40!
    const std::vector<int> rep_prompt = {10, 20, 30, 40, 40, 55, 66, 99, 10, 20, 30, 40};
    xe2::MuseSpecPolicy rep_pol(xe2::MuseSpecPolicy::kMaxDraft);
    rep_pol.observe(rep_prompt.data(), rep_prompt.size());
    rep_pol.observe(40);
    XeTreePlan rep_plan;
    const int rep_nodes = rep_pol.propose_sam_tree(40, 8, rep_plan);
    check(rep_nodes >= 3 && rep_plan.root_match_len == 5 && rep_plan.find_child(0, 55) >= 0,
          "live Muse 1-token SAM lag must handle repeated consecutive anchor tokens cleanly");

    // Rollback env var check: XE_DISABLE_SAM_TREE=1 disables SAM cleanly.
    const char* prev_env = std::getenv("XE_DISABLE_SAM_TREE");
    const std::string saved_env = prev_env ? std::string(prev_env) : std::string();
    const bool had_env = (prev_env != nullptr);
    setenv("XE_DISABLE_SAM_TREE", "1", 1);
    check(!xe2::MuseSpecPolicy::sam_tree_enabled(),
          "XE_DISABLE_SAM_TREE=1 must disable MuseSpecPolicy::sam_tree_enabled()");
    unsetenv("XE_DISABLE_SAM_TREE");
    check(xe2::MuseSpecPolicy::sam_tree_enabled(),
          "default (unset XE_DISABLE_SAM_TREE) must enable MuseSpecPolicy::sam_tree_enabled()");
    if (had_env) setenv("XE_DISABLE_SAM_TREE", saved_env.c_str(), 1);

    std::printf("[ok] Live Muse loop regression: r1_nodes=%d (match=%d), donated=%d, r2_nodes=%d (match=%d), rep_nodes=%d\n",
                n_nodes, sam_plan.root_match_len, donated, n_nodes2, sam_plan2.root_match_len, rep_nodes);
}

// -----------------------------------------------------------------------------
// Test 6: Qwen4SamTreeSession + SpecCostModel end-to-end wiring regression
//         (1-fork dense-QSA promotion, linear chain, sampled mode, EOS clamp,
//          serial observation, and XE_DISABLE_SAM_TREE rollback)
// -----------------------------------------------------------------------------
void test_qwen4_sam_tree_session_wiring() {
    const std::vector<int32_t> prompt = {
        10, 20, 30, 40, 50, 60, 70, 80,
        99,
        10, 20, 30, 40, 51, 61, 71, 81,
        98,
        10, 20, 30, 40, 50, 60, 70, 82,
        97,
        10, 20, 30,
    };
    const std::set<int> eos_ids = {2};

    xe2::Qwen4SamTreeSession sess;
    sess.ingest_prompt(prompt.data(), static_cast<int>(prompt.size()));

    // 6a. Greedy 1-fork dense-QSA verify where target chooses secondary fork branch (d0_r2 = 51 -> 61 -> bonus 71).
    bool saw_fork_forward = false;
    bool saw_promote = false;
    int promoted_fork_idx = -1;
    int promoted_acc = -1;
    std::vector<int> committed_toks;
    const auto r1 = sess.execute_verify_step(
        /*cur_tok=*/40, /*pos=*/static_cast<int32_t>(prompt.size()), /*k_cap=*/7,
        /*emitted_so_far=*/1, /*max_tokens=*/64, /*stop_on_eos=*/true, eos_ids,
        /*do_sample=*/false, /*can_1fork_tree=*/true, /*concurrency=*/1,
        [&](const int* v_toks, const int*, int m_ver, bool use_fork, int* out_argmax) {
            saw_fork_forward = use_fork;
            check(use_fork && m_ver >= 4 && m_ver <= 8,
                  "Qwen4SamTreeSession must build a 1-fork M=4..8 verify batch when 2 root branches exist");
            const int fidx = m_ver - 2;
            // Target rejects spine[0] (50) and selects fork[0] (v_toks[fidx]), then matches fork[1] (v_toks[fidx+1]),
            // then emits bonus 71.
            out_argmax[0] = v_toks[fidx];
            for (int i = 1; i < fidx; ++i) out_argmax[i] = 999;
            out_argmax[fidx] = v_toks[fidx + 1];
            out_argmax[fidx + 1] = 71;
        },
        [&](int pos0, int fork_idx, int n_acc) {
            (void)pos0;
            saw_promote = true;
            promoted_fork_idx = fork_idx;
            promoted_acc = n_acc;
        },
        [&](const int* v_toks, int pos0, int n_commit) {
            (void)pos0;
            committed_toks.assign(v_toks, v_toks + n_commit);
        },
        [](int, int) { return 0; });

    check(r1.handled && r1.used_fork && saw_fork_forward,
          "Qwen4SamTreeSession execute_verify_step must dispatch 1-fork verify");
    check(saw_promote && promoted_fork_idx >= 2 && promoted_acc == 2,
          "Qwen4SamTreeSession must promote winning secondary fork branch");
    check(r1.accepted == 2 && r1.bonus == 71 && r1.n_commit == 3,
          "Qwen4SamTreeSession 1-fork verify must accept 2 fork tokens + bonus 71");
    check(committed_toks.size() == 3u && committed_toks[0] == 40 &&
              committed_toks[1] == r1.accepted_tokens[0] && committed_toks[2] == r1.accepted_tokens[1],
          "Qwen4SamTreeSession must commit rewritten promoted tokens [anchor, fork0, fork1]");
    check(sess.cost_model().snapshot().verify_obs == 1u,
          "Qwen4SamTreeSession must record verify telemetry into SpecCostModel");

    // 6b. Round 2 immediately follows with pending anchor bonus=71 -> must match [10,20,30,40,51,61,71] -> predict 81!
    const auto r2 = sess.execute_verify_step(
        /*cur_tok=*/71, /*pos=*/static_cast<int32_t>(prompt.size()) + r1.n_commit, /*k_cap=*/7,
        /*emitted_so_far=*/4, /*max_tokens=*/64, /*stop_on_eos=*/true, eos_ids,
        /*do_sample=*/false, /*can_1fork_tree=*/false, /*concurrency=*/1,
        [&](const int* v_toks, const int*, int m_ver, bool use_fork, int* out_argmax) {
            check(!use_fork && m_ver >= 2 && v_toks[1] == 81,
                  "Round 2 Qwen4SamTreeSession must maintain pending-anchor lockstep and propose 81 after 71");
            out_argmax[0] = 81;
            out_argmax[1] = 2;  // EOS as bonus
        },
        [](int, int, int) { check(false, "linear chain must not call promote_fork"); },
        [](const int*, int, int) {},
        [](int, int) { return 0; });
    check(r2.handled && !r2.used_fork && r2.accepted == 1 && r2.accepted_tokens[0] == 81 && r2.bonus == 2,
          "Round 2 linear Qwen4 SAM verify must accept 81 and return EOS bonus 2");

    // 6c. Sampled mode + EOS clamping on accepted token (must not commit past EOS or draw extra rows).
    xe2::Qwen4SamTreeSession sess_samp;
    const std::vector<int32_t> eos_prompt = {100, 101, 2, 102, 103, 99, 100};
    sess_samp.ingest_prompt(eos_prompt.data(), static_cast<int>(eos_prompt.size()));
    int sample_calls = 0;
    int committed_n = -1;
    const auto rs = sess_samp.execute_verify_step(
        /*cur_tok=*/101, /*pos=*/7, /*k_cap=*/4,
        /*emitted_so_far=*/1, /*max_tokens=*/16, /*stop_on_eos=*/true, eos_ids,
        /*do_sample=*/true, /*can_1fork_tree=*/true, /*concurrency=*/1,
        [&](const int*, const int*, int m_ver, bool use_fork, int*) {
            check(!use_fork && m_ver >= 2, "sampled mode must use linear chain (not greedy 1-fork)");
        },
        [](int, int, int) {},
        [&](const int*, int, int n_commit) { committed_n = n_commit; },
        [&](int row, int) -> int {
            ++sample_calls;
            return (row == 0) ? 2 : 102;  // row 0 draws EOS=2 matching draft[0]=2 -> must stop immediately!
        });
    check(rs.handled && rs.accepted == 0 && rs.bonus == 2 && sample_calls == 1 && committed_n == 1 && rs.n_commit == 1,
          "sampled Qwen4 SAM verify must clamp EOS immediately (1 sample draw, bonus=EOS, n_commit=1)");

    // 6d. Serial observation + XE_DISABLE_SAM_TREE=1 rollback.
    sess_samp.observe_serial(555, 11.5, 1);
    check(sess_samp.cost_model().snapshot().decode_obs == 1u,
          "Qwen4SamTreeSession::observe_serial must update SpecCostModel decode telemetry");

    const char* prev_env = std::getenv("XE_DISABLE_SAM_TREE");
    const std::string saved_env = prev_env ? std::string(prev_env) : std::string();
    const bool had_env = (prev_env != nullptr);
    setenv("XE_DISABLE_SAM_TREE", "1", 1);
    check(!xe2::Qwen4SamTreeSession::env_enabled(),
          "XE_DISABLE_SAM_TREE=1 must disable Qwen4SamTreeSession::env_enabled()");
    bool cb_called = false;
    const auto r_off = sess.execute_verify_step(
        40, 32, 7, 1, 64, true, eos_ids, false, true, 1,
        [&](const int*, const int*, int, bool, int*) { cb_called = true; },
        [&](int, int, int) { cb_called = true; },
        [&](const int*, int, int) { cb_called = true; },
        [&](int, int) { cb_called = true; return 0; });
    check(!r_off.handled && !cb_called,
          "XE_DISABLE_SAM_TREE=1 must make Qwen4SamTreeSession::execute_verify_step return handled=false cleanly");
    if (had_env) setenv("XE_DISABLE_SAM_TREE", saved_env.c_str(), 1);
    else unsetenv("XE_DISABLE_SAM_TREE");

    std::printf("[ok] Qwen4SamTreeSession wiring: 1-fork promoted (acc=%d), linear r2 (acc=%d), sampled EOS clamp (draws=%d), rollback=ok\n",
                r1.accepted, r2.accepted, sample_calls);
}

// -----------------------------------------------------------------------------
// Test 7: KvRemapPlan strictly-ascending alias-safety fail-closed invariant
// -----------------------------------------------------------------------------
void test_kv_remap_plan_ascending_invariant() {
    // Valid strictly ascending non-contiguous path: {0, 2, 5, 7} -> dst {0, 1, 2, 3} with src > dst.
    const int32_t good_path[4] = {0, 2, 5, 7};
    const KvRemapPlan good = xe2::core::build_kv_remap_plan(/*pos0=*/100, good_path, 4);
    check(good.valid && good.is_ascending_alias_safe() && good.needs_compact &&
              good.n_commit == 4 && good.rollback_pos == 104 && good.num_copies == 3,
          "build_kv_remap_plan must accept strictly ascending path_nodes");

    // Valid contiguous identity path: {0, 1, 2} -> no copies needed, still valid & alias-safe.
    const int32_t contig_path[3] = {0, 1, 2};
    const KvRemapPlan contig = xe2::core::build_kv_remap_plan(/*pos0=*/50, contig_path, 3);
    check(contig.valid && contig.is_ascending_alias_safe() && !contig.needs_compact &&
              contig.n_commit == 3 && contig.rollback_pos == 53 && contig.num_copies == 0,
          "build_kv_remap_plan must treat contiguous identity path as zero-copy valid");

    // Invalid cases that MUST fail closed (valid == false, num_copies == 0, n_commit == 0):
    const int32_t rev_path[3] = {0, 3, 2};
    const KvRemapPlan bad_rev = xe2::core::build_kv_remap_plan(100, rev_path, 3);
    check(!bad_rev.valid && !bad_rev.needs_compact && bad_rev.num_copies == 0 && bad_rev.n_commit == 0 &&
              bad_rev.rollback_pos == 100,
          "build_kv_remap_plan must fail closed on non-ascending/reverse path_nodes");

    const int32_t dup_path[3] = {0, 2, 2};
    const KvRemapPlan bad_dup = xe2::core::build_kv_remap_plan(100, dup_path, 3);
    check(!bad_dup.valid && !bad_dup.needs_compact && bad_dup.num_copies == 0 && bad_dup.n_commit == 0,
          "build_kv_remap_plan must fail closed on duplicate path_nodes");

    const int32_t neg_path[2] = {0, -1};
    const KvRemapPlan bad_neg = xe2::core::build_kv_remap_plan(100, neg_path, 2);
    check(!bad_neg.valid && !bad_neg.needs_compact && bad_neg.num_copies == 0,
          "build_kv_remap_plan must fail closed on negative path_nodes");

    const int32_t oob_path[2] = {0, kMaxTreeNodes};
    const KvRemapPlan bad_oob = xe2::core::build_kv_remap_plan(100, oob_path, 2);
    check(!bad_oob.valid && !bad_oob.needs_compact && bad_oob.num_copies == 0,
          "build_kv_remap_plan must fail closed on out-of-bounds path_nodes");

    std::printf("[ok] KvRemapPlan ascending fail-closed invariant: 2 valid + 4 invalid cases verified\n");
}

}  // namespace

int main() {
    test_tree_verify_driver_ndiff_zero_fuzz();
    test_sam_tree_drafter_unit_and_zero_alloc();
    test_sam_tree_microbenchmark_and_speedup();
    test_spec_cost_model();
    test_live_muse_loop_observe_propose_regression();
    test_qwen4_sam_tree_session_wiring();
    test_kv_remap_plan_ascending_invariant();

    std::printf("test_sam_tree_and_cost_model_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
