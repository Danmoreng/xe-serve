// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

namespace xe2 {

struct Q4TPEvent { int rank = -1, slot = -1; };
enum class Q4PipeOp { HC, SendAG, PullAG, Block, SendRS, PullRS, Wait };
inline constexpr int q4_pipe_events = 12; // six single-use events per half, per phase, per rank

inline constexpr int q4_pipe_row(int m, int rank, int half) {
    return half * (m / 2) + rank * (m / 4);
}

// A phase consumes the preceding block's partials, gathers HC inputs, then produces
// attention or MLP partials. A flush gathers the 4H residual instead (PLE/final mixer).
// Both destination readiness and outgoing DMA completion matter when ranks drift apart.
template<class F>
void q4_tp_pipe_phase(int rank, int phase, int prev, bool direct, bool serial, bool flush, F emit) {
    using W = Q4PipeOp;
    using E = Q4TPEvent;
    auto ev = [](int r, int i, int t, int s) { return i < 0 ? E{} : E{r, i*q4_pipe_events + t*6 + s}; };
    const int peer = 1 - rank, ag = direct ? 1 : 2, rs = direct ? 4 : 5;
    auto join = [&](int t, int s) {
        emit(W::Wait, t, E{}, ev(rank, phase, t, s), ev(peer, phase, t, s));
    };
    for (int t = 0; t < 2; ++t) {
        emit(W::HC, t, ev(rank, phase, t, 0), ev(rank, prev, t, rs), ev(peer, prev, t, rs));
        emit(W::SendAG, t, ev(rank, phase, t, 1), ev(rank, phase, t, 0), ev(peer, phase, t, 0));
        if (!direct) emit(W::PullAG, t, ev(rank, phase, t, 2), ev(peer, phase, t, 1), E{});
        if (serial) join(t, ag);
    }
    for (int t = 0; t < 2; ++t) {
        if (flush) {
            if (!serial) join(t, ag);
            continue;
        }
        emit(W::Block, t, ev(rank, phase, t, 3), ev(rank, phase, t, ag), ev(peer, phase, t, ag));
        emit(W::SendRS, t, ev(rank, phase, t, 4), ev(rank, phase, t, 3), ev(peer, phase, t, 3));
        if (!direct) emit(W::PullRS, t, ev(rank, phase, t, 5), ev(peer, phase, t, 4), E{});
        if (serial) join(t, rs);
    }
}

} // namespace xe2
