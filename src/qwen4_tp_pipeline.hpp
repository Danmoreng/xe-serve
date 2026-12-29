// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstdint>

namespace xe2 {

struct Q4TPEvent { int rank = -1, slot = -1; };
enum class Q4PipeOp { HC, SendAG, PullAG, Block, SendRS, PullRS, Wait };
inline constexpr int q4_pipe_events = 12; // six single-use events per half, per phase, per rank
inline constexpr int kQ4MaxTpPipeRanks = 8;

inline constexpr int q4_pipe_row(int m, int rank, int half) {
    return half * (m / 2) + rank * (m / 4);
}

inline constexpr int q4_pipe_row_n(int m, int tp_size, int rank, int half) {
    return half * (m / 2) + rank * (m / (2 * tp_size));
}

// Per-phase event budget for arbitrary tp_size >= 2:
// per half t in {0, 1}:
//   0             : HC(r, phase, t)
//   1 .. N-1      : SendAG(r -> peer_d, phase, t)
//   N .. 2N-2     : PullAG(r <- peer_d, phase, t)  (staged only)
//   2N-1          : Block(r, phase, t)
//   2N .. 3N-2    : SendRS(r -> peer_d, phase, t)
//   3N-1 .. 4N-3  : PullRS(r <- peer_d, phase, t)  (staged only)
// Total per half = 4N - 2 -> per phase = 2 * (4N - 2). For N=2: 2 * 6 = 12 == q4_pipe_events.
inline constexpr int q4_pipe_half_events_n(int tp_size) {
    return 4 * tp_size - 2;
}
inline constexpr int q4_pipe_events_n(int tp_size) {
    return 2 * q4_pipe_half_events_n(tp_size);
}

// A phase consumes the preceding block's partials, gathers HC inputs, then produces
// attention or MLP partials. A flush gathers the 4H residual instead (PLE/final mixer).
//
// Minimal transitive happens-before edges (tp_size == 2):
//   - HC(r, phase, t) waits ONLY on incoming RS from peer (SendAG(r,prev,t) < Block(p,prev,t)
//     < SendRS(p,prev,t) <= PullRS(r,prev,t) < HC(r,phase,t) guarantees WAR on local mixed/ag_send).
//   - SendAG(r, phase, t) waits ONLY on local HC(r, phase, t) when prev >= 0 (peer's Block(p,prev,t)
//     is already transitively before HC(r,phase,t)), and adds peer's HC(p,phase,t) only on the
//     single phase immediately following a Flush+PLE (prev < 0 && phase > 0).
//   - Block(r, phase, t) waits ONLY on incoming AG(t) (local SendRS(r,prev,t) is transitively
//     before HC(p,phase,t) < SendAG(p,phase,t) <= PullAG(r,phase,t) < Block(r,phase,t)).
//   - SendRS(r, phase, t) waits ONLY on local Block(r, phase, t) (peer's HC(p,phase,t) is
//     transitively before SendAG(p,phase,t) < Block(r,phase,t)).
//
// When split_block == false (e.g. unsplit full-M MoE), HC and AG still overlap in two micro-tiles
// (t = 0, 1), Block is emitted once with tile = -1 waiting on BOTH incoming AG tiles and signaling
// slots (t=0, s=3) and (t=1, s=3) (slot + 6), and SendRS runs in two micro-tiles so the next
// phase's HC(0) starts as soon as tile-0 RS arrives.
template<class F>
void q4_tp_pipe_phase(int rank, int phase, int prev, bool direct, bool serial, bool flush, F emit,
                      bool split_block = true) {
    using W = Q4PipeOp;
    using E = Q4TPEvent;
    auto ev = [](int r, int i, int t, int s) { return i < 0 ? E{} : E{r, i * q4_pipe_events + t * 6 + s}; };
    const int peer = 1 - rank, ag = direct ? 1 : 2, rs = direct ? 4 : 5;
    auto ev_in_ag = [&](int t) { return direct ? ev(peer, phase, t, 1) : ev(rank, phase, t, 2); };
    auto ev_in_rs = [&](int t) { return prev < 0 ? E{} : (direct ? ev(peer, prev, t, 4) : ev(rank, prev, t, 5)); };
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

// Generalized N-rank (tp_size = 2..kQ4MaxTpPipeRanks) sequence-parallel + BCS-overlapped schedule.
// Callback signature: emit(Q4PipeOp op, int tile, int peer, Q4TPEvent signal, const Q4TPEvent* waits, int nwaits).
//   - For HC, Block, Wait: peer == -1.
//   - For SendAG/SendRS: peer is the destination rank != rank.
//   - For PullAG/PullRS: peer is the source rank != rank.
template<class F>
void q4_tp_pipe_phase_n(int rank, int tp_size, int phase, int prev, bool direct, bool serial, bool flush,
                        bool split_block, F emit) {
    using W = Q4PipeOp;
    using E = Q4TPEvent;
    const int n = tp_size;
    const int half_evs = q4_pipe_half_events_n(n);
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
    // Deterministic peer order: d in [0, n-2] -> peer = (r + 1 + d) % n.
    // Inverse index: for src sending to dst, d = (dst - src + n) % n - 1.
    auto peer_at = [&](int r, int d) -> int { return (r + 1 + d) % n; };
    auto peer_idx = [&](int src, int dst) -> int { return ((dst - src + n) % n) - 1; };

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
        E waits[2 * kQ4MaxTpPipeRanks];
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
        E waits[2 * kQ4MaxTpPipeRanks];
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
        E hc_waits[kQ4MaxTpPipeRanks];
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
            E ag_waits[kQ4MaxTpPipeRanks];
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
            E blk_waits[kQ4MaxTpPipeRanks];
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
        E blk_waits[2 * kQ4MaxTpPipeRanks];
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

// Sequence-Parallel MoE fused phase schedule (VRAM-gated full-weight MoE on M/N local tokens per rank).
// Eliminates the MoE All-Gather and MoE Reduce-Scatter completely (halving total collectives 80 -> 40
// and scaling Router + Bucket + ActQ + Gate + Up + Down + Shared + Reduce linearly by 1/N).
//
// Inside one fused phase (between Attention l-1 and Attention l, or between Attention L-1 and Flush):
//   - PreHC(t=0,1): wait incoming RS from prev Attention(t), sum RS, run mlp_hc on rank's own tile t
//                   writing contiguously to d_sp_moe_x[t * rows .. (t+1) * rows).
//   - SpMoE:        run full-weight MoE ONCE on contiguous [M/N, H] d_sp_moe_x -> d_sp_moe_y (0 collective!).
//   - HC(t=0,1):    combine d_sp_moe_y[t] into d_hc_state_[own_row(t)] and run attn_hc (or comb_only if flush),
//                   signaling SendAG(t) immediately so SendAG(0) overlaps HC(1) and SendAG(1) overlaps Attn(0).
//   - Block(t=0,1): run Attention(t) on M/2 rows and signal SendRS(t) so SendRS(0) overlaps Attn(1) and
//                   SendRS(1) overlaps next phase's PreHC(0).
enum class Q4SpMoePipeOp { PreHC, SpMoE, HC, SendAG, PullAG, Block, SendRS, PullRS, Wait };

template<class F>
void q4_tp_pipe_phase_sp_moe(int rank, int phase, int prev, bool direct, bool serial, bool flush, F emit,
                             bool split_block = true) {
    using W = Q4SpMoePipeOp;
    using E = Q4TPEvent;
    auto ev = [](int r, int i, int t, int s) { return i < 0 ? E{} : E{r, i * q4_pipe_events + t * 6 + s}; };
    const int peer = 1 - rank, ag = direct ? 1 : 2, rs = direct ? 4 : 5;
    auto ev_in_ag = [&](int t) { return direct ? ev(peer, phase, t, 1) : ev(rank, phase, t, 2); };
    auto ev_in_rs = [&](int t) { return prev < 0 ? E{} : (direct ? ev(peer, prev, t, 4) : ev(rank, prev, t, 5)); };
    auto join = [&](int t, int s) {
        emit(W::Wait, t, E{}, ev(rank, phase, t, s), ev(peer, phase, t, s));
    };

    // 1. Consume prev Attention RS into mlp_hc (per tile t=0,1 -> contiguous [M/2, H]), then run full-M/2 MoE.
    for (int t = 0; t < 2; ++t) {
        emit(W::PreHC, t, E{}, serial ? E{} : ev_in_rs(t), E{});
    }
    emit(W::SpMoE, -1, E{}, E{}, E{});

    // 2. Run next Attention HC (or 4H comb_only on flush) + AG (overlapped per tile).
    // Transitive happens-before: Attn(p, prev, t) < SendRS(p, prev, t) <= PullRS(r, prev, t)
    //   < PreHC(r, phase, t) < SpMoE(r, phase) < HC(r, phase, t) < SendAG(r, phase, t)
    // guarantees WAR on peer's mixed/ag_recv and staged host_ag with zero extra peer wait.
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
    // 3. Run Attention (split M/2 halves or unsplit full M) + RS (overlapped per tile).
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

template<class F>
void q4_tp_pipe_phase_sp_moe_n(int rank, int tp_size, int phase, int prev, bool direct, bool serial, bool flush,
                               F emit, bool split_block = true) {
    using W = Q4SpMoePipeOp;
    using E = Q4TPEvent;
    const int n = tp_size;
    const int half_evs = q4_pipe_half_events_n(n);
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
    auto peer_at = [&](int r, int d) -> int { return (r + 1 + d) % n; };
    auto peer_idx = [&](int src, int dst) -> int { return ((dst - src + n) % n) - 1; };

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
        E waits[2 * kQ4MaxTpPipeRanks];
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
        E waits[2 * kQ4MaxTpPipeRanks];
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
        E pre_waits[kQ4MaxTpPipeRanks];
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
            E blk_waits[kQ4MaxTpPipeRanks];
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
        E blk_waits[2 * kQ4MaxTpPipeRanks];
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

} // namespace xe2
