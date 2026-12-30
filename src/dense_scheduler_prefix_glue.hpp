// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Engine-optional Tier-2 prefix-cache and step-graph hooks shared by the dense batch scheduler.
// Kept in a small header so dense_batch_scheduler.hpp stays within the G6 header size budget.

#include "llama_model.hpp"
#include "llama_prefix_cache.hpp"
#include "xe_core/step_graph_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace xe2 {

inline bool dense_batch_model(std::string_view type) noexcept {
    return type == "llama" || type == "qwen3" || type == "qwen3_5" || type == "qwen3_5_text" ||
           type == "inkling2_loop" || type == "gemma4";
}

// Optional Tier-2 prefix store behind the scheduler: host snapshots of a slot's restoreable state,
// so a conversation whose slot was reused can resume without re-prefilling (Inkling-2 today).
struct DensePrefixTier2 {
    virtual ~DensePrefixTier2() = default;
    virtual int restore(int slot, const std::vector<int32_t>& prompt, double* restore_ms = nullptr) = 0;
    virtual int64_t capture(int slot, int n_tokens, const std::vector<int32_t>& tokens, double* capture_ms = nullptr) = 0;
    virtual size_t entries() const = 0;
    virtual size_t bytes() const = 0;
};

template <class Engine>
inline constexpr bool dense_has_planned_v = requires(Engine& e, int n, const int* s, const int* t,
                                                     const int* p, int* o, int mode, float mt) {
    e.decode_slots_planned(n, s, t, p, o, mode, mt);
};

template <class Engine>
inline constexpr bool dense_has_t2_v = requires(Engine& e, const std::vector<int>& p, int s) {
    e.restore_t2_prefix(p, 0, s);
    e.capture_t2_prefix(p, s);
    e.t2_prefix_cache_enabled();
};

// Restores a cached prefix longer than the live-slot match. Returns {effective_len, restored}.
template <class Engine>
inline std::pair<size_t, bool> dense_scheduler_t2_restore(Engine& e, bool enabled,
                                                           const std::vector<int>& prompt,
                                                           size_t matched, int slot) {
    if constexpr (dense_has_t2_v<Engine>) {
        if (enabled && e.t2_prefix_cache_enabled()) {
            const int min_len = std::min<int>((int)prompt.size() - 1,
                                              std::max<int>((int)matched + 1, kLlamaT2BlockTokens));
            const auto hit = e.restore_t2_prefix(prompt, min_len, slot);
            if (hit.len > (int)matched) return {(size_t)hit.len, true};
        }
    } else {
        (void)e; (void)enabled; (void)prompt; (void)matched; (void)slot;
    }
    return {matched, false};
}

// Canonical multi-slot decode through the engine-owned recorded command lists. The cache is a
// non-owning key/index layer: recording is deliberately done by the engine's ordinary decode_slots
// call. That call has already produced this step's outputs, so a Recorded result must not be
// replayed a second time. Returns false when the caller must use the ordinary noncanonical path.
template <class Engine>
bool dense_decode_slots_step_graph(Engine& engine, core::StepGraphCache<uint32_t>& cache, int n,
                                   const int* slot_ids, const int* tok_ids, const int* positions,
                                   int* out, bool full_logits) {
    if (full_logits || n < 2 || !engine.use_graph_replay_) return false;

    constexpr bool llama_shape = requires(Engine& e) {
        e.graph_slots_;
        e.h_graph_tok_;
        e.h_graph_pos_;
        e.h_graph_out_;
    };
    constexpr bool inkling_shape = requires(Engine& e) {
        e.slot_graphs_;
        e.h_slot_toks_;
        e.h_slot_pos_;
        e.h_slot_out_;
    };
    constexpr bool llama_slot_table = requires(Engine& e) {
        e.h_slot_ids_;
        e.d_slot_ids_;
    };
    if constexpr (!llama_shape && !inkling_shape) {
        return false;
    } else {
        bool canonical = true;
        int max_pos = 0;
        for (int i = 0; i < n; ++i) {
            canonical = canonical && slot_ids[i] == i;
            if (positions[i] > max_pos) max_pos = positions[i];
        }
        // Llama's slot graphs read the slot table through the pointer-table kernels, so any slot
        // assignment replays the same recorded graph. Engines without a slot table stay canonical-only.
        if (!canonical && !(llama_shape && llama_slot_table)) return false;

        int head_dim = 128;
        if constexpr (requires { engine.cfg_.head_dim; }) head_dim = engine.cfg_.head_dim;
        const uint32_t key = llama_shape
            ? (uint32_t)((n << 4) | llama_split_bucket_for_pos_d(max_pos, head_dim))
            : (uint32_t)n;
        auto record = [&](uint32_t k) -> core::XeGraphHandle {
            engine.decode_slots(n, slot_ids, tok_ids, positions, out, nullptr);
            if constexpr (llama_shape) {
                auto it = engine.graph_slots_.find((int)k);
                return it == engine.graph_slots_.end() ? nullptr : it->second;
            } else {
                auto it = engine.slot_graphs_.find((int)k);
                return it == engine.slot_graphs_.end() ? nullptr : it->second;
            }
        };
        auto release = [](core::XeGraphHandle) {};
        const auto result = cache.get_or_record(key, record, release);
        // RecordFailed means the engine decode above already ran but did not publish a handle:
        // its outputs are complete and must not be produced a second time.
        if (result.status == core::XeGraphCacheStatus::Recorded ||
            result.status == core::XeGraphCacheStatus::RecordFailed) return true;
        if (result.status != core::XeGraphCacheStatus::Hit) return false;

        int vocab = 0;
        if constexpr (requires { engine.cfg_.unpadded_vocab_size; }) vocab = engine.cfg_.unpadded_vocab_size;
        else vocab = engine.cfg_.vocab_size;
        for (int i = 0; i < n; ++i) {
            if constexpr (llama_shape && llama_slot_table) {
                if (slot_ids[i] < 0 || slot_ids[i] >= engine.num_slots_)
                    throw std::invalid_argument("dense graph decode slot out of range");
            }
            if (tok_ids[i] < 0 || tok_ids[i] >= vocab) throw std::invalid_argument("dense graph decode token out of range");
            if (positions[i] < 0 || positions[i] >= engine.max_seq_) throw std::invalid_argument("dense graph decode position out of range");
        }
        if constexpr (requires(Engine& e) { e.imm_dirty_; e.l0_; }) {
            if (engine.imm_dirty_) {
                engine.l0_.sync();
                engine.imm_dirty_ = false;
            }
        }
        if constexpr (llama_shape) {
            for (int i = 0; i < n; ++i) {
                engine.h_graph_tok_[i] = tok_ids[i];
                engine.h_graph_pos_[i] = positions[i];
                if constexpr (llama_slot_table) engine.h_slot_ids_[i] = slot_ids[i];
            }
            engine.l0_.execute_recorded(result.graph);
            for (int i = 0; i < n; ++i) out[i] = engine.h_graph_out_[i];
        } else {
            for (int i = 0; i < n; ++i) {
                engine.h_slot_toks_[i] = tok_ids[i];
                engine.h_slot_pos_[i] = positions[i];
                if constexpr (requires(Engine& e) { e.h_slot_ids_; }) engine.h_slot_ids_[i] = slot_ids[i];
            }
            engine.l0_.execute_recorded(result.graph);
            for (int i = 0; i < n; ++i) out[i] = engine.h_slot_out_[i];
        }
        return true;
    }
}

template <class Engine>
inline void dense_scheduler_t2_capture(Engine& e, bool enabled,
                                       const std::vector<int32_t>& hist, int slot) {
    if constexpr (dense_has_t2_v<Engine>) {
        if (enabled && !hist.empty() && e.t2_prefix_cache_enabled()) {
            std::vector<int> toks(hist.begin(), hist.end());
            try {
                (void)e.capture_t2_prefix(toks, slot);
            } catch (...) {
            }
        }
    } else {
        (void)e; (void)enabled; (void)hist; (void)slot;
    }
}

} // namespace xe2
