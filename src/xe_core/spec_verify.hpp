// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: zero-vtable, zero-alloc speculative verification and window clamping primitives.
//
// Centralizes the accept/reject loop order across all 10 engines so greedy, top-k, full-logits,
// and Leviathan/Chen distribution rejection sampling share one tested RNG and penalty call order.
// Zero virtual dispatch, zero heap allocations, zero <string>/<iostream>/<mutex>/<functional>.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace xe2::core {

struct XeSpecVerifyResult {
    int accepted = 0;
    int bonus = 0;
    bool rejected = false;
};

// Fail-closed draft window clamp shared by all engines: respects remaining output tokens,
// remaining KV positions (pos + 1 + k < max_seq), and optional max_decode_batch (1 + k <= M_max).
constexpr int xe_clamp_draft_window(int max_draft, int remaining_tokens, int max_seq, int pos,
                                    int max_decode_batch = 0) noexcept {
    int k = std::min(max_draft, remaining_tokens - 1);
    k = std::min(k, max_seq - pos - 2);
    if (max_decode_batch > 0) k = std::min(k, max_decode_batch - 1);
    return k > 0 ? k : 0;
}

// Greedy argmax verification: returns exact prefix match count and next target token.
inline XeSpecVerifyResult xe_verify_greedy_rows(const int* next_toks, const int* drafts, int k) noexcept {
    XeSpecVerifyResult r;
    for (int i = 0; i < k; ++i) {
        if (next_toks[i] == drafts[i]) {
            ++r.accepted;
        } else {
            r.rejected = true;
            break;
        }
    }
    r.bonus = next_toks[r.accepted];
    return r;
}

// Coupled Gumbel-Max verification: given target tokens [0..k] sampled with the exact same position-keyed
// Coupled Gumbel-Max law as serial decode (gen_pos = pos + 1 + r), accept the longest matching prefix
// and return target_toks[accepted] as the bonus token. Guarantees bit-exact ndiff == 0 vs serial decode.
inline XeSpecVerifyResult xe_verify_coupled_gumbel_rows(const int* target_toks, const int* drafts, int k) noexcept {
    return xe_verify_greedy_rows(target_toks, drafts, k);
}

// Point-mass target-sample matching over pre-extracted GPU top-K rows [1 + k, stride_k].
template <class SamplerT, class ParamsT>
inline XeSpecVerifyResult xe_verify_topk_rows(SamplerT& sampler, const float* tk_v, const int* tk_i,
                                              int stride_k, const int* drafts, int k, const ParamsT& sp) {
    XeSpecVerifyResult r;
    for (int i = 0; i < k; ++i) {
        int repl = 0;
        const size_t off = static_cast<size_t>(i) * static_cast<size_t>(stride_k);
        if (sampler.verify_draft_token_topk(tk_v + off, tk_i + off, stride_k, drafts[i], sp, repl)) {
            ++r.accepted;
        } else {
            r.bonus = repl;
            r.rejected = true;
            return r;
        }
    }
    const size_t off = static_cast<size_t>(k) * static_cast<size_t>(stride_k);
    r.bonus = sampler.sample_from_topk(tk_v + off, tk_i + off, stride_k, sp);
    return r;
}

// Point-mass target-sample matching over full logit rows [1 + k, vocab_size].
template <class SamplerT, class ParamsT>
inline XeSpecVerifyResult xe_verify_full_logits_rows(SamplerT& sampler, const float* logits, int vocab_size,
                                                     const int* drafts, int k, const ParamsT& sp) {
    XeSpecVerifyResult r;
    for (int i = 0; i < k; ++i) {
        int repl = 0;
        const float* row = logits + static_cast<size_t>(i) * static_cast<size_t>(vocab_size);
        if (sampler.verify_draft_token(row, vocab_size, drafts[i], sp, repl)) {
            ++r.accepted;
        } else {
            r.bonus = repl;
            r.rejected = true;
            return r;
        }
    }
    r.bonus = sampler.sample_one(logits + static_cast<size_t>(k) * static_cast<size_t>(vocab_size), vocab_size, sp);
    return r;
}

// Leviathan/Chen rejection sampling over strided GPU top-K target rows and strided proposal laws [k, q_stride].
template <class SamplerT, class ParamsT>
inline XeSpecVerifyResult xe_verify_dist_topk_strided(SamplerT& sampler, const float* tk_v, const int* tk_i,
                                                      int stride_k, const int* drafts,
                                                      const int* q_ids, const float* q_probs, int q_stride,
                                                      int k, const ParamsT& sp) {
    XeSpecVerifyResult r;
    for (int i = 0; i < k; ++i) {
        int repl = 0;
        const size_t roff = static_cast<size_t>(i) * static_cast<size_t>(stride_k);
        const size_t qoff = static_cast<size_t>(i) * static_cast<size_t>(q_stride);
        if (sampler.verify_draft_token_dist_topk(tk_v + roff, tk_i + roff, stride_k, drafts[i],
                                                 q_ids + qoff, q_probs + qoff, q_stride, sp, repl)) {
            ++r.accepted;
        } else {
            r.bonus = repl;
            r.rejected = true;
            return r;
        }
    }
    const size_t off = static_cast<size_t>(k) * static_cast<size_t>(stride_k);
    r.bonus = sampler.sample_from_topk(tk_v + off, tk_i + off, stride_k, sp);
    return r;
}

// Leviathan/Chen rejection sampling over full target logit rows and strided proposal laws [k, q_stride].
template <class SamplerT, class ParamsT>
inline XeSpecVerifyResult xe_verify_dist_full_strided(SamplerT& sampler, const float* logits, int vocab_size,
                                                      const int* drafts,
                                                      const int* q_ids, const float* q_probs, int q_stride,
                                                      int k, const ParamsT& sp) {
    XeSpecVerifyResult r;
    for (int i = 0; i < k; ++i) {
        int repl = 0;
        const float* row = logits + static_cast<size_t>(i) * static_cast<size_t>(vocab_size);
        const size_t qoff = static_cast<size_t>(i) * static_cast<size_t>(q_stride);
        if (sampler.verify_draft_token_dist(row, vocab_size, drafts[i],
                                            q_ids + qoff, q_probs + qoff, q_stride, sp, repl)) {
            ++r.accepted;
        } else {
            r.bonus = repl;
            r.rejected = true;
            return r;
        }
    }
    r.bonus = sampler.sample_one(logits + static_cast<size_t>(k) * static_cast<size_t>(vocab_size), vocab_size, sp);
    return r;
}

// Ragged distribution (or point-mass fallback) verification over GPU top-K target rows.
// When `use_dist` is true and row i carries a non-empty proposal law, calls verify_draft_token_dist_topk;
// otherwise calls verify_draft_token_topk.
template <class SamplerT, class ParamsT, class QIdsRows, class QProbsRows>
inline XeSpecVerifyResult xe_verify_dist_or_point_topk(SamplerT& sampler, const float* tk_v, const int* tk_i,
                                                       int stride_k, const int* drafts,
                                                       const QIdsRows& q_ids, const QProbsRows& q_probs,
                                                       int k, const ParamsT& sp, bool use_dist,
                                                       const uint8_t* point_mask = nullptr) {
    XeSpecVerifyResult r;
    for (int i = 0; i < k; ++i) {
        int repl = 0;
        const size_t roff = static_cast<size_t>(i) * static_cast<size_t>(stride_k);
        const bool force_point = (point_mask != nullptr && point_mask[i] != 0);
        const bool ok = (use_dist && !force_point && !q_ids[static_cast<size_t>(i)].empty())
            ? sampler.verify_draft_token_dist_topk(tk_v + roff, tk_i + roff, stride_k, drafts[i],
                                                   q_ids[static_cast<size_t>(i)].data(),
                                                   q_probs[static_cast<size_t>(i)].data(),
                                                   static_cast<int>(q_ids[static_cast<size_t>(i)].size()),
                                                   sp, repl)
            : sampler.verify_draft_token_topk(tk_v + roff, tk_i + roff, stride_k, drafts[i], sp, repl);
        if (ok) {
            ++r.accepted;
        } else {
            r.bonus = repl;
            r.rejected = true;
            return r;
        }
    }
    const size_t off = static_cast<size_t>(k) * static_cast<size_t>(stride_k);
    r.bonus = sampler.sample_from_topk(tk_v + off, tk_i + off, stride_k, sp);
    return r;
}

// Ragged distribution (or point-mass fallback) verification over full target logit rows.
template <class SamplerT, class ParamsT, class QIdsRows, class QProbsRows>
inline XeSpecVerifyResult xe_verify_dist_or_point_full(SamplerT& sampler, const float* logits, int vocab_size,
                                                       const int* drafts,
                                                       const QIdsRows& q_ids, const QProbsRows& q_probs,
                                                       int k, const ParamsT& sp, bool use_dist,
                                                       const uint8_t* point_mask = nullptr) {
    XeSpecVerifyResult r;
    for (int i = 0; i < k; ++i) {
        int repl = 0;
        const float* row = logits + static_cast<size_t>(i) * static_cast<size_t>(vocab_size);
        const bool force_point = (point_mask != nullptr && point_mask[i] != 0);
        const bool ok = (use_dist && !force_point && !q_ids[static_cast<size_t>(i)].empty())
            ? sampler.verify_draft_token_dist(row, vocab_size, drafts[i],
                                              q_ids[static_cast<size_t>(i)].data(),
                                              q_probs[static_cast<size_t>(i)].data(),
                                              static_cast<int>(q_ids[static_cast<size_t>(i)].size()),
                                              sp, repl)
            : sampler.verify_draft_token(row, vocab_size, drafts[i], sp, repl);
        if (ok) {
            ++r.accepted;
        } else {
            r.bonus = repl;
            r.rejected = true;
            return r;
        }
    }
    r.bonus = sampler.sample_one(logits + static_cast<size_t>(k) * static_cast<size_t>(vocab_size), vocab_size, sp);
    return r;
}

// Per-row serial-choice matching (for engines that sample each verify row via the exact serial path).
// Stops advancing before consuming a matched EOS or exceeding max_tokens, leaving r.bonus == matched stop draft.
template <class ChoiceFn, class StopFn>
inline XeSpecVerifyResult xe_verify_choice_match(const int* drafts, int k, int gen_size, int max_tokens,
                                                 ChoiceFn&& choice_at_row, StopFn&& is_stop) {
    XeSpecVerifyResult r;
    r.bonus = choice_at_row(0);
    while (r.accepted < k && r.bonus == drafts[r.accepted]) {
        if (is_stop(r.bonus) || (gen_size + r.accepted + 1 >= max_tokens)) break;
        ++r.accepted;
        r.bonus = choice_at_row(r.accepted);
    }
    r.rejected = (r.accepted < k && r.bonus != drafts[r.accepted]);
    return r;
}

} // namespace xe2::core
