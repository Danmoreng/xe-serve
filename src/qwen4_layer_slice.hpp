// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Zero-stall layer-sliced prefill planner and state machine (header-only, no Level Zero,
// CPU-testable: tests/test_qwen4_layer_slice_cpu.cpp & tests/test_interleave_policy_cpu.cpp).
//
// Motivation:
//   On a 128K-context Qwen4 prompt, a single 512-token prefill chunk across all 40 layers takes
//   ~140 ms (~3.5 ms/layer) on an Arc Pro B70. Running the whole chunk atomically stalls concurrent
//   decoding slots for ~140 ms per chunk, breaking a <= 15 ms p99 TBT SLO.
//
// Invariants (fail-closed, bit-exact ndiff = 0):
//   1. Layer boundaries ONLY: a slice executes layers [layer_begin, layer_end) with
//      0 <= layer_begin < layer_end <= num_layers. It NEVER splits inside a GDN recurrence or
//      conv1d update: every GDN layer commits its full chunk recurrence atomically before yielding.
//   2. Token-chunk geometry unchanged: [token_begin, token_end) is fixed at chunk start and never
//      re-partitioned across slices, preserving GDN 64-row WY block invariance and DFlash-2 tap
//      shapes bit-for-bit.
//   3. Exact HC boundary flush: at layer_end < num_layers, the last layer's MLP residual is flushed
//      into d_hc_state_ via qwen4_hc_combine_only_bf16 (BF16 round + store). In qwen4_ops.cl,
//      q4_hc_comb_inj_slots packs fma(prev_blk, prev_inj, hc) to BF16 and unpacks it before RMSNorm,
//      so flushing at layer_end and resuming layer_end with has_prev = false is bit-identical.
//   4. Dedicated per-slice staging isolation: concurrent decode steps overwrite shared engine
//      scratch (d_hc_state_, d_positions_, d_mrope_pos_, d_ple_in_, dflash_taps_). When
//      --prefill-layer-slice > 0, the engine lazily allocates a dedicated stash arena (0 bytes when
//      off) and saves/restores the live inter-slice tensors across decode interleaves.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace xe2 {

inline constexpr int kQ4MaxLayerSlice = 64;

// Strict decimal parser for --prefill-layer-slice N / XE_PREFILL_LAYER_SLICE=N (0 = off, 1..64;
// runtime startup checks N <= model num_layers, covering both 40L Qwen4 and 48L Qwen3.8-Flash-Next).
inline int q4_parse_prefill_layer_slice_str(std::string_view s, const char* source) {
    if (s.empty()) {
        throw std::invalid_argument(std::string(source) + " must be an integer in 0.." +
                                    std::to_string(kQ4MaxLayerSlice) + " (got empty string)");
    }
    int v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') {
            throw std::invalid_argument(std::string(source) + " must be an integer in 0.." +
                                        std::to_string(kQ4MaxLayerSlice) + " (got '" + std::string(s) + "')");
        }
        v = v * 10 + (c - '0');
        if (v > kQ4MaxLayerSlice) {
            throw std::invalid_argument(std::string(source) + " must be in 0.." +
                                        std::to_string(kQ4MaxLayerSlice) + " (got '" + std::string(s) + "')");
        }
    }
    return v;
}

// Resolves CLI option (takes precedence when present) over XE_PREFILL_LAYER_SLICE env var.
inline int q4_resolve_prefill_layer_slice(const std::optional<int>& cli_val, const char* env_val) {
    if (cli_val.has_value()) {
        if (*cli_val < 0 || *cli_val > kQ4MaxLayerSlice) {
            throw std::invalid_argument("--prefill-layer-slice must be in 0.." +
                                        std::to_string(kQ4MaxLayerSlice) + " (got " + std::to_string(*cli_val) + ")");
        }
        return *cli_val;
    }
    if (env_val != nullptr && env_val[0] != '\0') {
        return q4_parse_prefill_layer_slice_str(env_val, "XE_PREFILL_LAYER_SLICE");
    }
    return 0;
}

// Startup fail-closed compatibility gate for --prefill-layer-slice.
inline void q4_check_prefill_layer_slice_supported(int slice_layers, int tp_size, int pp_size,
                                                   bool pp_auto, bool want_loop, bool qwen4_full_type,
                                                   int num_layers = 0) {
    if (slice_layers < 0 || slice_layers > kQ4MaxLayerSlice) {
        throw std::invalid_argument("--prefill-layer-slice must be in 0.." +
                                    std::to_string(kQ4MaxLayerSlice) + " (got " + std::to_string(slice_layers) + ")");
    }
    if (slice_layers == 0) return;
    if (!qwen4_full_type) {
        throw std::invalid_argument("--prefill-layer-slice is supported on Qwen4 models only");
    }
    if (pp_size > 1 || pp_auto) {
        throw std::invalid_argument("--prefill-layer-slice cannot combine with --pp (pipeline stages already split layers across GPUs)");
    }
    if (tp_size > 1) {
        throw std::invalid_argument("--prefill-layer-slice currently requires single-GPU --tp 1 (got --tp " +
                                    std::to_string(tp_size) + ")");
    }
    if (want_loop) {
        throw std::invalid_argument("--prefill-layer-slice cannot combine with --loop (multi-pass loop workspaces span layers 12..27)");
    }
    if (num_layers > 0 && slice_layers > num_layers) {
        throw std::invalid_argument("--prefill-layer-slice (" + std::to_string(slice_layers) +
                                    ") exceeds model num_layers (" + std::to_string(num_layers) + ")");
    }
}

// Descriptor for one atomic layer-slice execution of a single prefill token chunk.
struct LayerSlicePlan {
    int job_slot = -1;
    int token_begin = 0;
    int token_end = 0;                 // immutable chunk end
    int layer_begin = 0;               // inclusive, in [0, num_layers)
    int layer_end = 0;                 // exclusive, in (layer_begin, num_layers]
    int num_layers = 0;
    int slice_index = 0;               // 0-based slice index within this chunk
    int total_slices = 0;
    bool is_first_slice = false;       // layer_begin == 0: embed + PLE gather + broadcast
    bool is_last_slice = false;        // layer_end == num_layers: MTP pre-mixer save + optional LM head
    bool commits_kv = false;           // true only on final layer of final token chunk
    bool runs_ple = false;             // true iff ple_layer_idx is in [layer_begin, layer_end)
    bool needs_stash_save = false;     // !is_last_slice: stash flushed d_hc_state_ before yielding
    bool needs_stash_restore = false;  // !is_first_slice: restore stashed d_hc_state_ before resuming
    bool needs_ple_stash_save = false;    // is_first_slice && ple_layer_idx >= layer_end
    bool needs_ple_stash_restore = false; // !is_first_slice && runs_ple

    constexpr int token_count() const { return token_end - token_begin; }
    constexpr int layer_count() const { return layer_end - layer_begin; }
};

using PrefillSlicePlan = LayerSlicePlan;

// Exact device staging byte accounting for the per-slice stash arena.
// Allocated lazily ONLY when --prefill-layer-slice > 0; 0 bytes when disabled.
struct PrefillSliceStashLayout {
    size_t hc_state_bytes = 0;      // [M, hc_count * H] BF16 (flushed HC residual stream)
    size_t ple_in_bytes = 0;        // [M, ple_embed_dim] BF16 (kept until ple_layer_idx runs)
    size_t positions_bytes = 0;     // [M] int32
    size_t mrope_pos_bytes = 0;     // [M, 3] int32 (for multimodal prompts)
    size_t dflash_taps_bytes = 0;   // [n_dflash_taps, M, H] BF16 (only when DFlash taps enabled)

    constexpr size_t total_bytes() const {
        return hc_state_bytes + ple_in_bytes + positions_bytes + mrope_pos_bytes + dflash_taps_bytes;
    }
};

constexpr PrefillSliceStashLayout q4_prefill_slice_stash_layout(
    int slice_layers, int max_batch, int hidden_size, int hc_count,
    int ple_embed_dim, int n_dflash_taps) {
    if (slice_layers <= 0 || max_batch <= 0 || hidden_size <= 0 || hc_count <= 0) {
        return {};
    }
    const size_t M = (size_t)max_batch;
    const size_t H = (size_t)hidden_size;
    const size_t hc_dim = (size_t)hc_count * H;
    PrefillSliceStashLayout lo;
    lo.hc_state_bytes = M * hc_dim * sizeof(uint16_t);
    lo.ple_in_bytes = ple_embed_dim > 0 ? M * (size_t)ple_embed_dim * sizeof(uint16_t) : 0;
    lo.positions_bytes = M * sizeof(int32_t);
    lo.mrope_pos_bytes = M * 3u * sizeof(int32_t);
    lo.dflash_taps_bytes = n_dflash_taps > 0 ? (size_t)n_dflash_taps * M * H * sizeof(uint16_t) : 0;
    return lo;
}

// First-order TBT model for a decoding slot during concurrent sliced prefill:
//   tbt_ms = (full_chunk_ms / num_layers) * eff_slice_layers + decode_step_ms.
constexpr double q4_layer_slice_estimate_tbt_ms(double full_chunk_ms, int num_layers,
                                                int slice_layers, double decode_step_ms) {
    if (num_layers <= 0) return decode_step_ms;
    const int eff = (slice_layers <= 0 || slice_layers >= num_layers) ? num_layers : slice_layers;
    return (full_chunk_ms / (double)num_layers) * (double)eff + decode_step_ms;
}

// Pure state machine owning one in-flight sliced prefill token chunk.
// At most one prefill chunk may be paused mid-stack at a time, matching the single per-engine
// stash arena and preventing a second prefill job from clobbering the stashed HC tensor.
struct PrefillSliceState {
    bool active = false;
    int job_slot = -1;
    uint64_t job_epoch = 0;
    int token_begin = 0;
    int token_end = 0;
    int num_layers = 0;
    int ple_layer_idx = 1;
    int next_layer = 0;
    int slice_layers = 0;      // 0 => full chunk [0, num_layers) in one slice
    int slices_completed = 0;
    int total_slices = 0;
    bool is_last_chunk = false;
    bool has_stashed_state = false;

    bool in_flight() const { return active; }
    bool chunk_done() const { return !active; }
    int remaining_layers() const { return active ? (num_layers - next_layer) : 0; }

    void begin_chunk(int slot, int tok_begin, int tok_end, int n_layers, int slice_l,
                     bool last_chunk, int ple_idx = 1, uint64_t epoch = 0) {
        if (active) {
            throw std::logic_error("Fail-closed: PrefillSliceState::begin_chunk called while a slice is already in flight");
        }
        if (slot < 0) {
            throw std::invalid_argument("Fail-closed: PrefillSliceState slot must be >= 0");
        }
        if (tok_begin < 0 || tok_end <= tok_begin) {
            throw std::invalid_argument("Fail-closed: PrefillSliceState empty or negative token chunk");
        }
        if (n_layers < 1) {
            throw std::invalid_argument("Fail-closed: PrefillSliceState num_layers must be >= 1");
        }
        if (slice_l < 0) {
            throw std::invalid_argument("Fail-closed: PrefillSliceState slice_layers must be >= 0");
        }
        const int eff_step = (slice_l == 0 || slice_l >= n_layers) ? n_layers : slice_l;
        active = true;
        job_slot = slot;
        job_epoch = epoch;
        token_begin = tok_begin;
        token_end = tok_end;
        num_layers = n_layers;
        ple_layer_idx = ple_idx;
        next_layer = 0;
        slice_layers = eff_step;
        slices_completed = 0;
        total_slices = (n_layers + eff_step - 1) / eff_step;
        is_last_chunk = last_chunk;
        has_stashed_state = false;
    }

    LayerSlicePlan next_slice() const {
        if (!active || next_layer < 0 || next_layer >= num_layers) {
            throw std::logic_error("Fail-closed: PrefillSliceState::next_slice called with no pending layer slice");
        }
        const int l_begin = next_layer;
        const int l_end = std::min(num_layers, l_begin + slice_layers);
        LayerSlicePlan p;
        p.job_slot = job_slot;
        p.token_begin = token_begin;
        p.token_end = token_end;
        p.layer_begin = l_begin;
        p.layer_end = l_end;
        p.num_layers = num_layers;
        p.slice_index = slices_completed;
        p.total_slices = total_slices;
        p.is_first_slice = (l_begin == 0);
        p.is_last_slice = (l_end == num_layers);
        p.commits_kv = p.is_last_slice && is_last_chunk;
        p.runs_ple = (ple_layer_idx >= l_begin && ple_layer_idx < l_end);
        p.needs_stash_restore = !p.is_first_slice;
        p.needs_stash_save = !p.is_last_slice;
        p.needs_ple_stash_save = p.is_first_slice && (ple_layer_idx >= l_end && ple_layer_idx < num_layers);
        p.needs_ple_stash_restore = !p.is_first_slice && p.runs_ple;
        return p;
    }

    void complete_slice(const LayerSlicePlan& executed) {
        if (!active) {
            throw std::logic_error("Fail-closed: PrefillSliceState::complete_slice called when idle");
        }
        if (executed.job_slot != job_slot ||
            executed.token_begin != token_begin || executed.token_end != token_end ||
            executed.layer_begin != next_layer ||
            executed.layer_end <= executed.layer_begin || executed.layer_end > num_layers ||
            executed.num_layers != num_layers) {
            throw std::logic_error("Fail-closed: PrefillSliceState::complete_slice boundary mismatch");
        }
        next_layer = executed.layer_end;
        ++slices_completed;
        if (next_layer == num_layers) {
            active = false;
            has_stashed_state = false;
        } else {
            has_stashed_state = true;
        }
    }

    void abort() noexcept {
        active = false;
        job_slot = -1;
        job_epoch = 0;
        token_begin = 0;
        token_end = 0;
        num_layers = 0;
        next_layer = 0;
        slices_completed = 0;
        total_slices = 0;
        is_last_chunk = false;
        has_stashed_state = false;
    }
};

} // namespace xe2
