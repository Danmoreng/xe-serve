// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

// Thin backward-compatible wrapper forwarding to cross-engine xe-core v2 TP prefill overlap primitives.
#include "xe_core/tp_prefill_overlap.hpp"

namespace xe2 {

using Q4TPEvent = core::TpEvent;
using Q4PipeOp = core::TpPipeOp;
using Q4SpMoePipeOp = core::TpSpMoePipeOp;

inline constexpr int q4_pipe_events = core::kTpPipeEvents2;
inline constexpr int kQ4MaxTpPipeRanks = core::kMaxTpPipeRanks;

inline constexpr int q4_pipe_row(int m, int rank, int half) noexcept {
    return core::tp_pipe_row(m, rank, half);
}

inline constexpr int q4_pipe_row_n(int m, int tp_size, int rank, int half) noexcept {
    return core::tp_pipe_row_n(m, tp_size, rank, half);
}

inline constexpr int q4_pipe_half_events_n(int tp_size) noexcept {
    return core::tp_pipe_half_events_n(tp_size);
}

inline constexpr int q4_pipe_events_n(int tp_size) noexcept {
    return core::tp_pipe_events_n(tp_size);
}

template <class F>
void q4_tp_pipe_phase(int rank, int phase, int prev, bool direct, bool serial, bool flush, F emit,
                      bool split_block = true) {
    core::tp_pipe_phase(rank, phase, prev, direct, serial, flush, emit, split_block);
}

template <class F>
void q4_tp_pipe_phase_n(int rank, int tp_size, int phase, int prev, bool direct, bool serial, bool flush,
                        bool split_block, F emit) {
    core::tp_pipe_phase_n(rank, tp_size, phase, prev, direct, serial, flush, split_block, emit);
}

template <class F>
void q4_tp_pipe_phase_sp_moe(int rank, int phase, int prev, bool direct, bool serial, bool flush, F emit,
                             bool split_block = true) {
    core::tp_pipe_phase_sp_moe(rank, phase, prev, direct, serial, flush, emit, split_block);
}

template <class F>
void q4_tp_pipe_phase_sp_moe_n(int rank, int tp_size, int phase, int prev, bool direct, bool serial, bool flush,
                               F emit, bool split_block = true) {
    core::tp_pipe_phase_sp_moe_n(rank, tp_size, phase, prev, direct, serial, flush, emit, split_block);
}

} // namespace xe2
