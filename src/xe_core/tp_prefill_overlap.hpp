// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: cross-engine N=2..8 BCS/CCS overlapped TP prefill schedule, INT8 collective wire
// layouts, micro-chunk slice planners, and reusable zero-vtable BCS/CCS handoff helpers.
//
// Model-agnostic header-only runtime primitives shared across Dense, Hybrid, and MoE engines:
//   1. Generalized N-rank (tp_size = 2..8) sequence-parallel & SP-MoE transitive happens-before
//      schedules (`tp_pipe_phase_n`, `tp_pipe_phase_sp_moe_n`, `TpPrefillScheduler`).
//   2. INT8 collective wire sizing & N-rank P2P staging layouts (`TpInt8P2pLayoutN`,
//      `tp_int8_wire_bytes`, `tp_int8_g128_fp16_slice_bytes`, `tp_int8_row_f32_slice_bytes`).
//   3. Micro-chunk row-slice planners (`tp_plan_tapered_slices`, `tp_plan_uniform_slices`) and
//      `TpBcsSliceOverlap<Runtime>` for zero-bubble CCS/BCS P2P AllReduce overlap across N=2..8
//      ranks (including 2-stage early/late unpack and optional tail CCS overlap work).
//
// Hot-header contract: zero vtables, zero heap allocations, zero <string>, zero model identifiers.

#include "event_ring.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace xe2::core {

// -----------------------------------------------------------------------------
// 1. N-rank (2..8) Sequence-Parallel & BCS/CCS Overlap Phase Schedule
// -----------------------------------------------------------------------------

inline constexpr int kMaxTpPipeRanks = 8;
inline constexpr int kTpPipeEvents2 = 12; // six single-use events per half, per phase, per rank (N=2)

struct TpEvent {
    int rank = -1;
    int slot = -1;

    constexpr bool valid() const noexcept { return rank >= 0 && slot >= 0; }
    constexpr bool operator==(const TpEvent&) const = default;
};

enum class TpPipeOp { HC, SendAG, PullAG, Block, SendRS, PullRS, Wait };
enum class TpSpMoePipeOp { PreHC, SpMoE, HC, SendAG, PullAG, Block, SendRS, PullRS, Wait };

inline constexpr int tp_pipe_row(int m, int rank, int half) noexcept {
    return half * (m / 2) + rank * (m / 4);
}

inline constexpr int tp_pipe_row_n(int m, int tp_size, int rank, int half) noexcept {
    return half * (m / 2) + rank * (m / (2 * tp_size));
}

struct TpPipeTileRange { int row = 0, rows = 0; };
// Arbitrary-M tile planner (lifts M % 512 == 0 cliff for N = 2..8 with zero overlap/gap).
inline constexpr TpPipeTileRange tp_pipe_half_range(int m, int half) noexcept {
    const int h0 = (m + 1) / 2; return (half == 0) ? TpPipeTileRange{0, h0} : TpPipeTileRange{h0, m - h0};
}
inline constexpr TpPipeTileRange tp_pipe_tile_range_n(int m, int tp_size, int rank, int half) noexcept {
    const TpPipeTileRange hr = tp_pipe_half_range(m, half);
    const int base = hr.rows / tp_size, rem = hr.rows % tp_size;
    return {hr.row + rank * base + (rank < rem ? rank : rem), base + (rank < rem ? 1 : 0)};
}
inline constexpr bool tp_overlap_full_shape_ok(int m, int tp_size = 2, int min_m = 256, int max_m = 8192) noexcept {
    return tp_size >= 2 && tp_size <= kMaxTpPipeRanks && m >= min_m && m <= max_m;
}

// Per-phase event budget for arbitrary tp_size in [2, kMaxTpPipeRanks]:
// per half t in {0, 1}:
//   0             : HC(r, phase, t)
//   1 .. N-1      : SendAG(r -> peer_d, phase, t)
//   N .. 2N-2     : PullAG(r <- peer_d, phase, t)  (staged only)
//   2N-1          : Block(r, phase, t)
//   2N .. 3N-2    : SendRS(r -> peer_d, phase, t)
//   3N-1 .. 4N-3  : PullRS(r <- peer_d, phase, t)  (staged only)
// Total per half = 4N - 2 -> per phase = 2 * (4N - 2). For N=2: 2 * 6 = 12 == kTpPipeEvents2.
inline constexpr int tp_pipe_half_events_n(int tp_size) noexcept {
    return 4 * tp_size - 2;
}

inline constexpr int tp_pipe_events_n(int tp_size) noexcept {
    return 2 * tp_pipe_half_events_n(tp_size);
}

// Deterministic peer ring ordering: d in [0, tp_size - 2] -> peer = (rank + 1 + d) % tp_size.
inline constexpr int tp_pipe_peer_at(int rank, int tp_size, int d) noexcept {
    return (rank + 1 + d) % tp_size;
}

inline constexpr int tp_pipe_peer_idx(int src, int dst, int tp_size) noexcept {
    return ((dst - src + tp_size) % tp_size) - 1;
}

// TP=2 minimal transitive happens-before phase schedule.
// Callback signature: emit(TpPipeOp op, int tile, TpEvent signal, TpEvent wait0, TpEvent wait1).
template <class F>
void tp_pipe_phase(int rank, int phase, int prev, bool direct, bool serial, bool flush, F emit,
                   bool split_block = true) {
    using W = TpPipeOp;
    using E = TpEvent;
    auto ev = [](int r, int i, int t, int s) -> E {
        return i < 0 ? E{} : E{r, i * kTpPipeEvents2 + t * 6 + s};
    };
    const int peer = 1 - rank;
    const int ag = direct ? 1 : 2;
    const int rs = direct ? 4 : 5;
    auto ev_in_ag = [&](int t) -> E { return direct ? ev(peer, phase, t, 1) : ev(rank, phase, t, 2); };
    auto ev_in_rs = [&](int t) -> E {
        return prev < 0 ? E{} : (direct ? ev(peer, prev, t, 4) : ev(rank, prev, t, 5));
    };
    auto join = [&](int t, int s) {
        emit(W::Wait, t, E{}, ev(rank, phase, t, s), ev(peer, phase, t, s));
    };
    const bool after_flush = (prev < 0 && phase > 0);
    for (int t = 0; t < 2; ++t) {
        emit(W::HC, t, ev(rank, phase, t, 0), ev_in_rs(t), E{});
        emit(W::SendAG, t, ev(rank, phase, t, 1), ev(rank, phase, t, 0),
             after_flush ? ev(peer, phase, t, 0) : E{});
        if (!direct) emit(W::PullAG, t, ev(rank, phase, t, 2), ev(peer, phase, t, 1), E{});
        if (serial) join(t, ag);
    }
    if (flush) {
        if (!serial) {
            for (int t = 0; t < 2; ++t) join(t, ag);
        }
        return;
    }
    if (split_block) {
        for (int t = 0; t < 2; ++t) {
            emit(W::Block, t, ev(rank, phase, t, 3), serial ? E{} : ev_in_ag(t), E{});
            emit(W::SendRS, t, ev(rank, phase, t, 4), ev(rank, phase, t, 3), E{});
            if (!direct) emit(W::PullRS, t, ev(rank, phase, t, 5), ev(peer, phase, t, 4), E{});
            if (serial) join(t, rs);
        }
    } else {
        emit(W::Block, -1, ev(rank, phase, 0, 3),
             serial ? E{} : ev_in_ag(0),
             serial ? E{} : ev_in_ag(1));
        for (int t = 0; t < 2; ++t) {
            emit(W::SendRS, t, ev(rank, phase, t, 4), ev(rank, phase, t, 3), E{});
            if (!direct) emit(W::PullRS, t, ev(rank, phase, t, 5), ev(peer, phase, t, 4), E{});
            if (serial) join(t, rs);
        }
    }
}

// Generalized N-rank (tp_size = 2..kMaxTpPipeRanks) sequence-parallel + BCS-overlapped schedule.
// Callback signature: emit(TpPipeOp op, int tile, int peer, TpEvent signal, const TpEvent* waits, int nwaits).
//   - For HC, Block, Wait: peer == -1.
//   - For SendAG/SendRS: peer is the destination rank != rank (or -1 for broadcast host-stage SendAG).
//   - For PullAG/PullRS: peer is the source rank != rank.
template <class F>
void tp_pipe_phase_n(int rank, int tp_size, int phase, int prev, bool direct, bool serial, bool flush,
                     bool split_block, F emit) {
    using W = TpPipeOp;
    using E = TpEvent;
    const int n = tp_size;
    const int half_evs = tp_pipe_half_events_n(n);
    const int phase_evs = 2 * half_evs;
    const int npeers = n - 1;
    const int s_hc = 0;
    const int s_send_ag = 1;
    const int s_pull_ag = n;
    const int s_blk = 2 * n - 1;
    const int s_send_rs = 2 * n;
    const int s_pull_rs = 3 * n - 1;

    auto ev = [&](int r, int i, int t, int s) -> E {
        return i < 0 ? E{} : E{r, i * phase_evs + t * half_evs + s};
    };
    auto peer_at = [&](int r, int d) -> int { return tp_pipe_peer_at(r, n, d); };
    auto peer_idx = [&](int src, int dst) -> int { return tp_pipe_peer_idx(src, dst, n); };

    auto ev_in_ag = [&](int p, int t) -> E {
        return direct ? ev(p, phase, t, s_send_ag + peer_idx(p, rank))
                      : ev(rank, phase, t, s_pull_ag + peer_idx(rank, p));
    };
    auto ev_in_rs = [&](int p, int t) -> E {
        if (prev < 0) return E{};
        return direct ? ev(p, prev, t, s_send_rs + peer_idx(p, rank))
                      : ev(rank, prev, t, s_pull_rs + peer_idx(rank, p));
    };
    auto join_ag = [&](int t) {
        E waits[2 * kMaxTpPipeRanks];
        int nw = 0;
        if (!direct) waits[nw++] = ev(rank, phase, t, s_send_ag);
        for (int d = 0; d < npeers; ++d) {
            const int p = peer_at(rank, d);
            waits[nw++] = ev_in_ag(p, t);
            if (direct) waits[nw++] = ev(rank, phase, t, s_send_ag + d);
        }
        emit(W::Wait, t, -1, E{}, waits, nw);
    };
    auto join_rs = [&](int t) {
        E waits[2 * kMaxTpPipeRanks];
        int nw = 0;
        for (int d = 0; d < npeers; ++d) {
            const int p = peer_at(rank, d);
            waits[nw++] = direct ? ev(p, phase, t, s_send_rs + peer_idx(p, rank))
                                 : ev(rank, phase, t, s_pull_rs + d);
            waits[nw++] = ev(rank, phase, t, s_send_rs + d);
        }
        emit(W::Wait, t, -1, E{}, waits, nw);
    };

    const bool after_flush = (prev < 0 && phase > 0);
    for (int t = 0; t < 2; ++t) {
        E hc_waits[kMaxTpPipeRanks];
        int n_hc = 0;
        if (prev >= 0) {
            for (int d = 0; d < npeers; ++d) hc_waits[n_hc++] = ev_in_rs(peer_at(rank, d), t);
        }
        emit(W::HC, t, -1, ev(rank, phase, t, s_hc), hc_waits, n_hc);

        if (direct) {
            for (int d = 0; d < npeers; ++d) {
                const int p = peer_at(rank, d);
                E ag_waits[2] = {ev(rank, phase, t, s_hc), E{}};
                int n_ag = 1;
                if (after_flush) ag_waits[n_ag++] = ev(p, phase, t, s_hc);
                emit(W::SendAG, t, p, ev(rank, phase, t, s_send_ag + d), ag_waits, n_ag);
            }
        } else {
            E ag_waits[kMaxTpPipeRanks];
            int n_ag = 0;
            ag_waits[n_ag++] = ev(rank, phase, t, s_hc);
            if (after_flush) {
                for (int d = 0; d < npeers; ++d) ag_waits[n_ag++] = ev(peer_at(rank, d), phase, t, s_hc);
            }
            emit(W::SendAG, t, -1, ev(rank, phase, t, s_send_ag), ag_waits, n_ag);
            for (int d = 0; d < npeers; ++d) {
                const int p = peer_at(rank, d);
                E pull_w = ev(p, phase, t, s_send_ag);
                emit(W::PullAG, t, p, ev(rank, phase, t, s_pull_ag + d), &pull_w, 1);
            }
        }
        if (serial) join_ag(t);
    }

    if (flush) {
        if (!serial) {
            for (int t = 0; t < 2; ++t) join_ag(t);
        }
        return;
    }

    if (split_block) {
        for (int t = 0; t < 2; ++t) {
            E blk_waits[kMaxTpPipeRanks];
            int n_blk = 0;
            if (!serial) {
                for (int d = 0; d < npeers; ++d) blk_waits[n_blk++] = ev_in_ag(peer_at(rank, d), t);
            }
            emit(W::Block, t, -1, ev(rank, phase, t, s_blk), blk_waits, n_blk);
            for (int d = 0; d < npeers; ++d) {
                const int p = peer_at(rank, d);
                E rs_w = ev(rank, phase, t, s_blk);
                emit(W::SendRS, t, p, ev(rank, phase, t, s_send_rs + d), &rs_w, 1);
            }
            if (!direct) {
                for (int d = 0; d < npeers; ++d) {
                    const int p = peer_at(rank, d);
                    E pull_w = ev(p, phase, t, s_send_rs + peer_idx(p, rank));
                    emit(W::PullRS, t, p, ev(rank, phase, t, s_pull_rs + d), &pull_w, 1);
                }
            }
            if (serial) join_rs(t);
        }
    } else {
        E blk_waits[2 * kMaxTpPipeRanks];
        int n_blk = 0;
        if (!serial) {
            for (int t = 0; t < 2; ++t) {
                for (int d = 0; d < npeers; ++d) blk_waits[n_blk++] = ev_in_ag(peer_at(rank, d), t);
            }
        }
        emit(W::Block, -1, -1, ev(rank, phase, 0, s_blk), blk_waits, n_blk);
        for (int t = 0; t < 2; ++t) {
            for (int d = 0; d < npeers; ++d) {
                const int p = peer_at(rank, d);
                E rs_w = ev(rank, phase, t, s_blk);
                emit(W::SendRS, t, p, ev(rank, phase, t, s_send_rs + d), &rs_w, 1);
            }
            if (!direct) {
                for (int d = 0; d < npeers; ++d) {
                    const int p = peer_at(rank, d);
                    E pull_w = ev(p, phase, t, s_send_rs + peer_idx(p, rank));
                    emit(W::PullRS, t, p, ev(rank, phase, t, s_pull_rs + d), &pull_w, 1);
                }
            }
            if (serial) join_rs(t);
        }
    }
}

// TP=2 Sequence-Parallel MoE fused phase schedule (full-weight MoE on M/2 local tokens per rank).
template <class F>
void tp_pipe_phase_sp_moe(int rank, int phase, int prev, bool direct, bool serial, bool flush, F emit,
                          bool split_block = true) {
    using W = TpSpMoePipeOp;
    using E = TpEvent;
    auto ev = [](int r, int i, int t, int s) -> E {
        return i < 0 ? E{} : E{r, i * kTpPipeEvents2 + t * 6 + s};
    };
    const int peer = 1 - rank;
    const int ag = direct ? 1 : 2;
    const int rs = direct ? 4 : 5;
    auto ev_in_ag = [&](int t) -> E { return direct ? ev(peer, phase, t, 1) : ev(rank, phase, t, 2); };
    auto ev_in_rs = [&](int t) -> E {
        return prev < 0 ? E{} : (direct ? ev(peer, prev, t, 4) : ev(rank, prev, t, 5));
    };
    auto join = [&](int t, int s) {
        emit(W::Wait, t, E{}, ev(rank, phase, t, s), ev(peer, phase, t, s));
    };

    for (int t = 0; t < 2; ++t) {
        emit(W::PreHC, t, E{}, serial ? E{} : ev_in_rs(t), E{});
    }
    emit(W::SpMoE, -1, E{}, E{}, E{});

    for (int t = 0; t < 2; ++t) {
        emit(W::HC, t, ev(rank, phase, t, 0), E{}, E{});
        emit(W::SendAG, t, ev(rank, phase, t, 1), ev(rank, phase, t, 0), E{});
        if (!direct) emit(W::PullAG, t, ev(rank, phase, t, 2), ev(peer, phase, t, 1), E{});
        if (serial) join(t, ag);
    }
    if (flush) {
        if (!serial) {
            for (int t = 0; t < 2; ++t) join(t, ag);
        }
        return;
    }
    if (split_block) {
        for (int t = 0; t < 2; ++t) {
            emit(W::Block, t, ev(rank, phase, t, 3), serial ? E{} : ev_in_ag(t), E{});
            emit(W::SendRS, t, ev(rank, phase, t, 4), ev(rank, phase, t, 3), E{});
            if (!direct) emit(W::PullRS, t, ev(rank, phase, t, 5), ev(peer, phase, t, 4), E{});
            if (serial) join(t, rs);
        }
    } else {
        emit(W::Block, -1, ev(rank, phase, 0, 3),
             serial ? E{} : ev_in_ag(0),
             serial ? E{} : ev_in_ag(1));
        for (int t = 0; t < 2; ++t) {
            emit(W::SendRS, t, ev(rank, phase, t, 4), ev(rank, phase, t, 3), E{});
            if (!direct) emit(W::PullRS, t, ev(rank, phase, t, 5), ev(peer, phase, t, 4), E{});
            if (serial) join(t, rs);
        }
    }
}

// Generalized N-rank (tp_size = 2..kMaxTpPipeRanks) Sequence-Parallel MoE fused phase schedule.
template <class F>
void tp_pipe_phase_sp_moe_n(int rank, int tp_size, int phase, int prev, bool direct, bool serial, bool flush,
                            F emit, bool split_block = true) {
    using W = TpSpMoePipeOp;
    using E = TpEvent;
    const int n = tp_size;
    const int half_evs = tp_pipe_half_events_n(n);
    const int phase_evs = 2 * half_evs;
    const int npeers = n - 1;
    const int s_hc = 0;
    const int s_send_ag = 1;
    const int s_pull_ag = n;
    const int s_blk = 2 * n - 1;
    const int s_send_rs = 2 * n;
    const int s_pull_rs = 3 * n - 1;

    auto ev = [&](int r, int i, int t, int s) -> E {
        return i < 0 ? E{} : E{r, i * phase_evs + t * half_evs + s};
    };
    auto peer_at = [&](int r, int d) -> int { return tp_pipe_peer_at(r, n, d); };
    auto peer_idx = [&](int src, int dst) -> int { return tp_pipe_peer_idx(src, dst, n); };

    auto ev_in_ag = [&](int p, int t) -> E {
        return direct ? ev(p, phase, t, s_send_ag + peer_idx(p, rank))
                      : ev(rank, phase, t, s_pull_ag + peer_idx(rank, p));
    };
    auto ev_in_rs = [&](int p, int t) -> E {
        if (prev < 0) return E{};
        return direct ? ev(p, prev, t, s_send_rs + peer_idx(p, rank))
                      : ev(rank, prev, t, s_pull_rs + peer_idx(rank, p));
    };
    auto join_ag = [&](int t) {
        E waits[2 * kMaxTpPipeRanks];
        int nw = 0;
        if (!direct) waits[nw++] = ev(rank, phase, t, s_send_ag);
        for (int d = 0; d < npeers; ++d) {
            const int p = peer_at(rank, d);
            waits[nw++] = ev_in_ag(p, t);
            if (direct) waits[nw++] = ev(rank, phase, t, s_send_ag + d);
        }
        emit(W::Wait, t, -1, E{}, waits, nw);
    };
    auto join_rs = [&](int t) {
        E waits[2 * kMaxTpPipeRanks];
        int nw = 0;
        for (int d = 0; d < npeers; ++d) {
            const int p = peer_at(rank, d);
            waits[nw++] = direct ? ev(p, phase, t, s_send_rs + peer_idx(p, rank))
                                 : ev(rank, phase, t, s_pull_rs + d);
            waits[nw++] = ev(rank, phase, t, s_send_rs + d);
        }
        emit(W::Wait, t, -1, E{}, waits, nw);
    };

    for (int t = 0; t < 2; ++t) {
        E pre_waits[kMaxTpPipeRanks];
        int n_pre = 0;
        if (prev >= 0 && !serial) {
            for (int d = 0; d < npeers; ++d) pre_waits[n_pre++] = ev_in_rs(peer_at(rank, d), t);
        }
        emit(W::PreHC, t, -1, E{}, pre_waits, n_pre);
    }
    emit(W::SpMoE, -1, -1, E{}, nullptr, 0);

    for (int t = 0; t < 2; ++t) {
        emit(W::HC, t, -1, ev(rank, phase, t, s_hc), nullptr, 0);
        if (direct) {
            for (int d = 0; d < npeers; ++d) {
                const int p = peer_at(rank, d);
                E w = ev(rank, phase, t, s_hc);
                emit(W::SendAG, t, p, ev(rank, phase, t, s_send_ag + d), &w, 1);
            }
        } else {
            E w = ev(rank, phase, t, s_hc);
            emit(W::SendAG, t, -1, ev(rank, phase, t, s_send_ag), &w, 1);
            for (int d = 0; d < npeers; ++d) {
                const int p = peer_at(rank, d);
                E pw = ev(p, phase, t, s_send_ag);
                emit(W::PullAG, t, p, ev(rank, phase, t, s_pull_ag + d), &pw, 1);
            }
        }
        if (serial) join_ag(t);
    }
    if (flush) {
        if (!serial) {
            for (int t = 0; t < 2; ++t) join_ag(t);
        }
        return;
    }
    if (split_block) {
        for (int t = 0; t < 2; ++t) {
            E blk_waits[kMaxTpPipeRanks];
            int n_blk = 0;
            if (!serial) {
                for (int d = 0; d < npeers; ++d) blk_waits[n_blk++] = ev_in_ag(peer_at(rank, d), t);
            }
            emit(W::Block, t, -1, ev(rank, phase, t, s_blk), blk_waits, n_blk);
            for (int d = 0; d < npeers; ++d) {
                const int p = peer_at(rank, d);
                E rw = ev(rank, phase, t, s_blk);
                emit(W::SendRS, t, p, ev(rank, phase, t, s_send_rs + d), &rw, 1);
            }
            if (!direct) {
                for (int d = 0; d < npeers; ++d) {
                    const int p = peer_at(rank, d);
                    E pw = ev(p, phase, t, s_send_rs + peer_idx(p, rank));
                    emit(W::PullRS, t, p, ev(rank, phase, t, s_pull_rs + d), &pw, 1);
                }
            }
            if (serial) join_rs(t);
        }
    } else {
        E blk_waits[2 * kMaxTpPipeRanks];
        int n_blk = 0;
        if (!serial) {
            for (int t = 0; t < 2; ++t) {
                for (int d = 0; d < npeers; ++d) blk_waits[n_blk++] = ev_in_ag(peer_at(rank, d), t);
            }
        }
        emit(W::Block, -1, -1, ev(rank, phase, 0, s_blk), blk_waits, n_blk);
        for (int t = 0; t < 2; ++t) {
            for (int d = 0; d < npeers; ++d) {
                const int p = peer_at(rank, d);
                E rw = ev(rank, phase, t, s_blk);
                emit(W::SendRS, t, p, ev(rank, phase, t, s_send_rs + d), &rw, 1);
            }
            if (!direct) {
                for (int d = 0; d < npeers; ++d) {
                    const int p = peer_at(rank, d);
                    E pw = ev(p, phase, t, s_send_rs + peer_idx(p, rank));
                    emit(W::PullRS, t, p, ev(rank, phase, t, s_pull_rs + d), &pw, 1);
                }
            }
            if (serial) join_rs(t);
        }
    }
}

// Stateful value-type driver for multi-phase sequence-parallel prefill across N = 2..8 ranks.
// Lets any Dense or MoE engine drive overlapped phases with ~15 lines of callback glue.
class TpPrefillScheduler {
    int rank_ = 0;
    int tp_size_ = 2;
    bool direct_p2p_ = true;
    bool serial_ = false;
    int phase_ = 0;
    int prev_ = -1;

public:
    constexpr TpPrefillScheduler(int rank, int tp_size, bool direct_p2p, bool serial = false) noexcept
        : rank_(rank), tp_size_(tp_size), direct_p2p_(direct_p2p), serial_(serial) {}

    constexpr int rank() const noexcept { return rank_; }
    constexpr int tp_size() const noexcept { return tp_size_; }
    constexpr bool direct_p2p() const noexcept { return direct_p2p_; }
    constexpr bool serial() const noexcept { return serial_; }
    constexpr int current_phase() const noexcept { return phase_; }
    constexpr int prev_phase() const noexcept { return prev_; }
    constexpr int events_per_phase() const noexcept { return tp_pipe_events_n(tp_size_); }
    constexpr int half_events() const noexcept { return tp_pipe_half_events_n(tp_size_); }
    constexpr int tile_rows(int m) const noexcept { return m / (2 * tp_size_); }
    constexpr int row_offset(int m, int half) const noexcept { return tp_pipe_row_n(m, tp_size_, rank_, half); }

    constexpr void reset() noexcept {
        phase_ = 0;
        prev_ = -1;
    }

    template <class EmitFn>
    void step(bool flush, bool split_block, EmitFn&& emit) {
        tp_pipe_phase_n(rank_, tp_size_, phase_, prev_, direct_p2p_, serial_, flush, split_block, emit);
        prev_ = flush ? -1 : phase_;
        ++phase_;
    }

    template <class EmitFn>
    void step_sp_moe(bool flush, bool split_block, EmitFn&& emit) {
        tp_pipe_phase_sp_moe_n(rank_, tp_size_, phase_, prev_, direct_p2p_, serial_, flush, emit, split_block);
        prev_ = flush ? -1 : phase_;
        ++phase_;
    }
};

// -----------------------------------------------------------------------------
// 2. INT8 Collective Policy & N-Rank Wire / Staging Layouts
// -----------------------------------------------------------------------------

enum class TpCollectiveDtype : uint8_t { Bf16, Int8 };

inline constexpr int kTpInt8Block = 128;
inline constexpr int kTpInt8MaxExactRows = 32; // M <= 32: decode / speculative verify stays exact BF16
inline constexpr uint32_t kTpErrInt8NonFinite = 2u;

inline constexpr bool tp_try_parse_collective_dtype(std::string_view s, TpCollectiveDtype& out) noexcept {
    if (s == "bf16") {
        out = TpCollectiveDtype::Bf16;
        return true;
    }
    if (s == "int8") {
        out = TpCollectiveDtype::Int8;
        return true;
    }
    return false;
}

inline constexpr bool tp_use_int8(bool prefill_int8, int M) noexcept {
    return prefill_int8 && M > kTpInt8MaxExactRows;
}

// Block-128 FP32-scale wire layout: [n_elems int8][n_elems / 128 float32 scales] (1.9394x wire reduction).
inline constexpr size_t tp_int8_scale_offset(size_t n_elems) noexcept { return n_elems; }
inline constexpr size_t tp_int8_wire_bytes(size_t n_elems) noexcept {
    return n_elems + (n_elems / kTpInt8Block) * sizeof(float);
}
inline constexpr size_t tp_int8_slice_bytes(size_t n_elems) noexcept { return tp_int8_wire_bytes(n_elems); }
inline constexpr size_t tp_bf16_wire_bytes(size_t n_elems) noexcept { return n_elems * 2u; }

// Row-strided block-128 FP16-scale wire layout (64-byte row-aligned; lossless g128 dense prefill AR).
inline constexpr size_t tp_int8_g128_fp16_row_stride(int H) noexcept {
    return (static_cast<size_t>(H) + static_cast<size_t>(H >> 7) * sizeof(uint16_t) + 63ULL) & ~63ULL;
}
inline constexpr size_t tp_int8_g128_fp16_slice_bytes(int nr, int H) noexcept {
    return static_cast<size_t>(nr) * tp_int8_g128_fp16_row_stride(H);
}

// Contiguous per-row FP32-scale wire layout: [align16(nr * H) int8][nr float32 scales].
inline constexpr size_t tp_int8_row_f32_slice_bytes(int nr, int H) noexcept {
    return (((static_cast<size_t>(nr) * static_cast<size_t>(H)) + 15ULL) & ~15ULL) +
           static_cast<size_t>(nr) * sizeof(float);
}

struct TpInt8P2pLayout {
    size_t slot_bytes = 0;
    size_t recv_off[2]{};
    size_t send_off = 0;
    size_t total_bytes = 0;
};

inline constexpr TpInt8P2pLayout tp_int8_p2p_layout(size_t tp_slot_stride) noexcept {
    const size_t slot = ((tp_slot_stride * 5u) / 2u) & ~size_t(63u);
    TpInt8P2pLayout lay{};
    lay.slot_bytes = slot;
    lay.recv_off[0] = 0;
    lay.recv_off[1] = slot;
    lay.send_off = 2u * slot;
    lay.total_bytes = 3u * slot;
    return lay;
}

// Generalized N-rank (tp_size = 2..kMaxTpPipeRanks) non-overlap P2P INT8 staging layout.
// Allocates `tp_size` receive slots plus 1 local send staging slot, each 64-byte aligned.
struct TpInt8P2pLayoutN {
    int tp_size = 0;
    size_t slot_bytes = 0;
    size_t recv_off[kMaxTpPipeRanks]{};
    size_t send_off = 0;
    size_t total_bytes = 0;
};

inline constexpr TpInt8P2pLayoutN tp_int8_p2p_layout_n(size_t tp_slot_stride, int tp_size) noexcept {
    TpInt8P2pLayoutN lay{};
    if (tp_size < 2 || tp_size > kMaxTpPipeRanks) return lay;
    lay.tp_size = tp_size;
    // Per-rank 4H SP flush is (4 / tp_size) * stride BF16 elems -> INT8+scale wire <= (4.125 / tp_size).
    // N=2 needs 2.5x stride (5/2); N=3..8 fit within 1.5x stride (3/2 >= max(4.125/3, 1.03125)).
    const size_t sp_flush_num = (tp_size == 2) ? 5u : 3u;
    const size_t slot = ((tp_slot_stride * sp_flush_num) / 2u) & ~size_t(63u);
    lay.slot_bytes = slot;
    for (int r = 0; r < tp_size; ++r) lay.recv_off[r] = static_cast<size_t>(r) * slot;
    lay.send_off = static_cast<size_t>(tp_size) * slot;
    lay.total_bytes = static_cast<size_t>(tp_size + 1) * slot;
    return lay;
}

// -----------------------------------------------------------------------------
// 3. Micro-Chunk Row-Slice Planners & Reusable N-Rank BCS/CCS Overlap Helpers
// -----------------------------------------------------------------------------

template <class R>
concept XeTpBcsRuntimeLike = requires(R& rt, XeEventHandle ev, const XeEventHandle* evs, uint32_t cnt,
                                      void* dst, const void* src, size_t bytes, uint32_t ev_idx) {
    { rt.has_copy_engine() } -> std::convertible_to<bool>;
    { rt.copy_event(ev_idx) } -> std::same_as<XeEventHandle>;
    { rt.ccs_barrier_signal(ev) };
    { rt.ccs_wait(ev) };
    { rt.ccs_wait_many(evs, cnt) };
    { rt.ccs_reset_event(ev) };
    { rt.bcs_wait(ev) };
    { rt.bcs_reset_event(ev) };
    { rt.copy_bcs(dst, src, bytes, ev, cnt, static_cast<XeEventHandle*>(nullptr)) };
    { rt.barrier() };
};

struct TpSliceRec {
    int r0 = 0;
    int nr = 0;
    size_t byte_off = 0;
};

struct TpBcsSplitPlan {
    int split_si = -1;
    int early_rows = 0;
    bool contiguous_pack = false;
};

// Geometric tapering slice planner for CCS/BCS P2P overlap:
// Keeps early slices large (up to max_nr, 256-aligned for full XMX M-tiles & wave fill) and
// tapers >= 0.50x so early slices complete BCS DMA well before the final slice finishes CCS,
// enabling 2-stage early/late unpack to hide the final slice's BCS P2P latency.
template <class PackBytesFn>
inline bool tp_plan_tapered_slices(int M, int max_nr, PackBytesFn&& pack_bytes_fn,
                                   TpSliceRec* recs, int max_recs,
                                   int& out_n_slices, size_t& out_total_packed,
                                   int min_tail = 512, size_t align_bytes = 0) noexcept {
    out_n_slices = 0;
    out_total_packed = 0;
    if (M <= 0 || max_nr <= 0 || recs == nullptr || max_recs < 2) return false;
    int r0 = 0;
    while (r0 < M) {
        if (out_n_slices >= max_recs) return false;
        const int left = M - r0;
        int nr = left;
        if (left > max_nr + 1536) {
            nr = max_nr;
        } else if (left > min_tail) {
            const int target = (left * 55 + 50) / 100;
            const int cap = (left * 67) / 100;
            nr = ((target + 128) / 256) * 256;
            if (nr > cap) nr = (cap / 256) * 256;
            if (nr > max_nr) nr = max_nr;
            if (nr < 256) nr = 256;
            if (nr >= left) nr = 256;
        }
        if (align_bytes > 1u) {
            out_total_packed = (out_total_packed + (align_bytes - 1u)) & ~(align_bytes - 1u);
        }
        const size_t pb = pack_bytes_fn(nr);
        recs[out_n_slices++] = {r0, nr, out_total_packed};
        out_total_packed += pb;
        r0 += nr;
    }
    return (out_n_slices >= 2 && out_n_slices <= max_recs);
}

// Uniform row-slice planner (splits M into S equal chunks when divisible, or tail-capped chunks).
template <class PackBytesFn>
inline bool tp_plan_uniform_slices(int M, int slice_rows, PackBytesFn&& pack_bytes_fn,
                                   TpSliceRec* recs, int max_recs,
                                   int& out_n_slices, size_t& out_total_packed,
                                   size_t align_bytes = 0) noexcept {
    out_n_slices = 0;
    out_total_packed = 0;
    if (M <= 0 || slice_rows <= 0 || recs == nullptr || max_recs < 2) return false;
    for (int r0 = 0; r0 < M; r0 += slice_rows) {
        if (out_n_slices >= max_recs) return false;
        const int nr = std::min(slice_rows, M - r0);
        if (align_bytes > 1u) {
            out_total_packed = (out_total_packed + (align_bytes - 1u)) & ~(align_bytes - 1u);
        }
        const size_t pb = pack_bytes_fn(nr);
        recs[out_n_slices++] = {r0, nr, out_total_packed};
        out_total_packed += pb;
    }
    return (out_n_slices >= 2 && out_n_slices <= max_recs);
}

// Detects whether slice byte offsets are strictly contiguous with pack_bytes_fn(r0), enabling
// 1-launch contiguous unpack and 2-stage early/late split unpack when n_slices >= 3.
template <class PackBytesFn>
inline TpBcsSplitPlan tp_bcs_plan_split_unpack(const TpSliceRec* recs, int n_slices,
                                               PackBytesFn&& pack_bytes_fn) noexcept {
    TpBcsSplitPlan sp{};
    if (recs == nullptr || n_slices <= 0) return sp;
    bool contig = true;
    for (int i = 0; i < n_slices; ++i) {
        if (recs[i].byte_off != pack_bytes_fn(recs[i].r0)) {
            contig = false;
            break;
        }
    }
    sp.contiguous_pack = contig;
    if (contig && n_slices >= 3) {
        sp.split_si = n_slices - 3;
        sp.early_rows = recs[sp.split_si + 1].r0;
    }
    return sp;
}

// GPU-only CCS<->BCS handoff event `i`: the runtime's device-only bank when it has one (no host-visible
// pool, and host waits on it fail closed), else the shared host-visible copy_event(i).
template <XeTpBcsRuntimeLike Runtime>
inline XeEventHandle tp_bcs_handoff_event(Runtime& rt, uint32_t i) {
    if constexpr (requires { { rt.copy_handoff_event(i) } -> std::same_as<XeEventHandle>; }) {
        return rt.copy_handoff_event(i);
    } else {
        return rt.copy_event(i);
    }
}

// CCS -> BCS zero-wait handoff for N = 2..8 ranks (fans out copy_bcs to n_peers = tp_size - 1 peers
// on an IN_ORDER BCS list, signaling ev_done on the final peer copy).
template <XeTpBcsRuntimeLike Runtime>
inline void tp_bcs_handoff_copy_n(Runtime& rt, XeEventHandle ev_c2b,
                                  void* const* peer_dsts, int n_peers,
                                  const void* local_src, size_t bytes,
                                  XeEventHandle ev_done = nullptr) {
    if (n_peers <= 0 || bytes == 0u) return;
    rt.ccs_barrier_signal(ev_c2b);
    rt.bcs_wait(ev_c2b);
    rt.bcs_reset_event(ev_c2b);
    for (int p = 0; p < n_peers; ++p) {
        const bool is_last = (p + 1 == n_peers);
        rt.copy_bcs(peer_dsts[p], local_src, bytes, is_last ? ev_done : nullptr, 0, nullptr);
    }
}

// Single-peer (TP=2) convenience overload of tp_bcs_handoff_copy_n.
template <XeTpBcsRuntimeLike Runtime>
inline void tp_bcs_handoff_copy(Runtime& rt, XeEventHandle ev_c2b,
                                void* peer_dst, const void* local_src, size_t bytes,
                                XeEventHandle ev_done = nullptr) {
    void* dsts[1] = {peer_dst};
    tp_bcs_handoff_copy_n(rt, ev_c2b, dsts, 1, local_src, bytes, ev_done);
}

// CCS completion fence for an in-flight BCS P2P DMA: waits on ev_done, resets it on CCS,
// executes the cross-rank peer barrier, and optionally issues an L1/L2 cache invalidate barrier.
template <XeTpBcsRuntimeLike Runtime, class BarrierFn>
inline void tp_ccs_finish_bcs_and_barrier(Runtime& rt, XeEventHandle ev_done,
                                          BarrierFn&& barrier_fn,
                                          bool cache_invalidate = true) {
    rt.ccs_wait(ev_done);
    rt.ccs_reset_event(ev_done);
    barrier_fn();
    if (cache_invalidate) rt.barrier();
}

// Reusable micro-chunked CCS/BCS AllReduce overlap driver (N = 2..8 ranks, zero vtable, zero alloc).
// Plugs into any Dense or MoE engine via 4 inline callbacks:
//   1. slice_compute_pack_fn(si, rec): computes slice `si` and packs into local_pack_base + rec.byte_off
//   2. tail_ccs_fn():                  optional CCS work overlapped behind the final slice's BCS DMA
//   3. barrier_fn():                   cross-rank P2P barrier kernel launch
//   4. unpack_contiguous_fn(r0, nr) / unpack_slice_fn(si, rec): unpacks + reduces (and optionally fuses norm/actq)
template <XeTpBcsRuntimeLike Runtime>
class TpBcsSliceOverlap {
    Runtime* rt_;
    int n_peers_;
    uint32_t ev_early_idx_;
    uint32_t ev_done_idx_;
    uint32_t ev_slice_base_;

public:
    explicit TpBcsSliceOverlap(Runtime& rt, int tp_size = 2,
                               uint32_t ev_early_idx = 14u, uint32_t ev_done_idx = 15u,
                               uint32_t ev_slice_base = 0u) noexcept
        : rt_(&rt),
          n_peers_(tp_size > 1 ? std::min(tp_size - 1, kMaxTpPipeRanks - 1) : 0),
          ev_early_idx_(ev_early_idx),
          ev_done_idx_(ev_done_idx),
          ev_slice_base_(ev_slice_base) {}

    template <class PackBytesFn, class SliceComputePackFn, class TailCcsFn, class BarrierFn,
              class UnpackContigFn, class UnpackSliceFn>
    void run(int M, const TpSliceRec* recs, int n_slices,
             const void* local_pack_base, void* const* peer_recv_bases,
             PackBytesFn&& pack_bytes_fn,
             SliceComputePackFn&& slice_compute_pack_fn,
             TailCcsFn&& tail_ccs_fn,
             BarrierFn&& barrier_fn,
             UnpackContigFn&& unpack_contiguous_fn,
             UnpackSliceFn&& unpack_slice_fn,
             bool cache_invalidate = true) const {
        if (n_slices <= 0 || n_peers_ <= 0) return;
        const TpBcsSplitPlan sp = tp_bcs_plan_split_unpack(recs, n_slices, pack_bytes_fn);
        const XeEventHandle ev_early = (sp.split_si >= 0) ? tp_bcs_handoff_event(*rt_, ev_early_idx_) : nullptr;
        const XeEventHandle ev_done = tp_bcs_handoff_event(*rt_, ev_done_idx_);

        void* peer_slice_dsts[kMaxTpPipeRanks - 1]{};
        for (int si = 0; si < n_slices; ++si) {
            const TpSliceRec& rec = recs[si];
            const bool is_last = (si + 1 == n_slices);
            slice_compute_pack_fn(si, rec);

            const void* pack_src = static_cast<const uint8_t*>(local_pack_base) + rec.byte_off;
            for (int p = 0; p < n_peers_; ++p) {
                peer_slice_dsts[p] = static_cast<uint8_t*>(peer_recv_bases[p]) + rec.byte_off;
            }
            const XeEventHandle ev_p = tp_bcs_handoff_event(*rt_, ev_slice_base_ + static_cast<uint32_t>(si));
            const XeEventHandle ev_sig = is_last ? ev_done : ((si == sp.split_si) ? ev_early : nullptr);
            tp_bcs_handoff_copy_n(*rt_, ev_p, peer_slice_dsts, n_peers_, pack_src, pack_bytes_fn(rec.nr), ev_sig);
        }

        tail_ccs_fn();

        if (sp.split_si >= 0) {
            tp_ccs_finish_bcs_and_barrier(*rt_, ev_early, barrier_fn, cache_invalidate);
            unpack_contiguous_fn(0, sp.early_rows);
            tp_ccs_finish_bcs_and_barrier(*rt_, ev_done, barrier_fn, cache_invalidate);
            unpack_contiguous_fn(sp.early_rows, M - sp.early_rows);
        } else {
            tp_ccs_finish_bcs_and_barrier(*rt_, ev_done, barrier_fn, cache_invalidate);
            if (sp.contiguous_pack) {
                unpack_contiguous_fn(0, M);
            } else {
                for (int si = 0; si < n_slices; ++si) {
                    unpack_slice_fn(si, recs[si]);
                }
            }
        }
    }
};

// Pre-allocated GPU-only event ring helper for overlapped prefill phases (zero zeEventHostReset).
template <uint32_t Capacity = 64>
struct TpOverlapEventRing {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1u)) == 0u, "Capacity must be power-of-two >= 2");
    std::array<XeEventHandle, Capacity> slots_{};
    uint32_t head_ = 0u, count_ = 0u;
    constexpr void bind(uint32_t idx, XeEventHandle ev) noexcept {
        if (idx < Capacity) { slots_[idx] = ev; if (idx + 1u > count_) count_ = idx + 1u; }
    }
    constexpr uint32_t size() const noexcept { return count_; }
    constexpr XeEventHandle acquire() noexcept {
        for (uint32_t tries = 0u; tries < count_; ++tries) {
            const uint32_t idx = head_ % count_; head_ = (head_ + 1u) % count_;
            if (slots_[idx] != nullptr) return slots_[idx];
        }
        return nullptr;
    }
    template <XeTpBcsRuntimeLike Runtime>
    void recycle_all_on_ccs(Runtime& rt) noexcept {
        for (uint32_t i = 0u; i < count_; ++i) if (slots_[i]) rt.ccs_reset_event(slots_[i]);
        head_ = 0u;
    }
};

}  // namespace xe2::core
