// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "qwen4_tp_pipeline.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

// This checks the driver schedule, not XMX arithmetic. Integer row signatures let the
// independent, unsplit reference compare every block and the full final residual exactly.
namespace tp_pipeline_sim {
using namespace xe2;
using U = uint32_t;
using Clock = std::array<int, 4>;
using Words = std::vector<U>;
constexpr int layers = 40, ple_layer = 1;
enum class Stage { Attention, MLP, Flush, PLE };

struct Cmd {
    Q4PipeOp op;
    Stage stage;
    int layer, tile;
    bool prev;
    Q4TPEvent signal, a, b;
};

inline bool is_copy(Q4PipeOp w) {
    return w == Q4PipeOp::SendAG || w == Q4PipeOp::PullAG ||
           w == Q4PipeOp::SendRS || w == Q4PipeOp::PullRS;
}

inline auto queues(bool direct, bool serial) {
    std::array<std::vector<Cmd>, 4> q;
    for (int r = 0; r < 2; ++r) {
        int i = 0, prev = -1;
        auto phase = [&](Stage stage, int l) {
            q4_tp_pipe_phase(r, i, prev, direct, serial, stage == Stage::Flush,
                [&](Q4PipeOp op, int t, Q4TPEvent s, Q4TPEvent a, Q4TPEvent b) {
                    q[2*r + is_copy(op)].push_back({op, stage, l, t, prev >= 0, s, a, b});
                });
            prev = stage == Stage::Flush ? -1 : i;
            ++i;
        };
        for (int l = 0; l < layers; ++l) {
            if (l == ple_layer) {
                phase(Stage::Flush, l);
                q[2*r].push_back({Q4PipeOp::Wait, Stage::PLE, l, 0, false, {}, {}, {}});
            }
            phase(Stage::Attention, l);
            phase(Stage::MLP, l);
        }
        phase(Stage::Flush, layers);
    }
    return q;
}

struct Buffer {
    struct Access { Clock read{}, write{}; };
    Words data;
    std::vector<Access> slices;
    int grain;
    Buffer(int size, int grain_) : data(size), slices(size / grain_), grain(grain_) {}

    // For *every* pair of accesses with a writer, demand a FIFO/event path between
    // them, not just a lucky order in the chosen topological execution.
    U* use(int off, int n, bool write, int queue, const Clock& now) {
        if (off < 0 || off+n > int(data.size()) || off % grain || n % grain)
            throw std::runtime_error("bad TP buffer slice");
        for (int i = off/grain; i < (off+n)/grain; ++i) {
            auto& a = slices.at(i);
            for (int j = 0; j < 4; ++j)
                if (a.write[j] > now[j] || (write && a.read[j] > now[j]))
                    throw std::runtime_error("unordered TP buffer access");
            (write ? a.write : a.read)[queue] = now[queue];
        }
        return data.data()+off;
    }
};

inline U scramble(U x) { return std::rotl(x * 0x85ebca6bu + 12345u, 13); }
inline void init(Words& s) {
    for (size_t i = 0; i < s.size(); ++i) s[i] = scramble(U(i)+19u);
}
inline void ple(U* s, int n) {
    U history = 37;
    for (int i = 0; i < 4*n; ++i) { history = scramble(history ^ s[i]); s[i] += history; }
}
inline void combine(U* s, U part, U inj) {
    for (int k = 0; k < 4; ++k) s[k] += scramble(part + U(k)) * inj;
}
inline U hc(const U* s, U& inj, int l, Stage stage) {
    U x = U(2*l + (stage == Stage::MLP));
    for (int k = 0; k < 4; ++k) x = scramble(x ^ s[k]);
    inj = x | 1u;
    return std::rotl(x, 7);
}

struct Causal {
    int next = 0;
    std::array<U,3> ring{5, 7, 11};
    U state = 17;
    Words kv;
};
inline void block(const U* x, U* y, int off, int n, int r, int l, Stage stage, Causal& c) {
    if (stage == Stage::Attention && off != c.next) throw std::runtime_error("out-of-order causal block");
    for (int i = 0; i < n; ++i) {
        const U a = scramble(x[i] + U(43*r+l));
        const int pos = off+i;
        if (stage == Stage::MLP) {
            const U expert = a % 11u;
            y[i] = scramble(a + expert*31u) + scramble(x[i] ^ 121u);
        } else if (l % 4 == 3) {
            // Append a key; each query uses the causal prefix and one explicit older key.
            c.kv.push_back(a);
            c.state += a;
            y[i] = scramble(c.state ^ c.kv[pos/2] ^ x[i]);
        } else {
            c.state = scramble(c.state + a + 3*c.ring[0] + 7*c.ring[1] + 11*c.ring[2]);
            c.ring[pos%3] = a;
            y[i] = c.state;
        }
    }
    if (stage == Stage::Attention) c.next += n;
}

using States = std::array<std::array<Causal, layers>, 2>;
struct Oracle {
    Words state;
    std::array<std::array<Words, 2>, 2*layers> partials;
    explicit Oracle(int n) : state(4*n) {
        States c;
        Words mixed(n), inj(n);
        init(state);
        for (int l = 0; l < layers; ++l) {
            if (l == ple_layer) ple(state.data(), n);
            for (int j = 0; j < 2; ++j) {
                const Stage stage = j ? Stage::MLP : Stage::Attention;
                auto& part = partials[2*l+j];
                for (int i = 0; i < n; ++i) mixed[i] = hc(&state[4*i], inj[i], l, stage);
                for (int r = 0; r < 2; ++r) {
                    part[r].resize(n);
                    block(mixed.data(), part[r].data(), 0, n, r, l, stage, c[r][l]);
                }
                for (int i = 0; i < n; ++i) combine(&state[4*i], part[0][i] + part[1][i], inj[i]);
            }
        }
    }
};

struct Rank {
    Buffer state, inj, mixed, part, recv;
    explicit Rank(int n) : state(4*n,n/4), inj(n,n/4), mixed(n,n/4), part(n,n/4), recv(n,n/4) {
        init(state.data);
    }
};

inline void run(const Oracle& ref, int n, bool direct, bool serial, unsigned seed) {
    const auto q = queues(direct, serial);
    std::array<Rank,2> ranks{Rank(n), Rank(n)};
    Buffer host(8*n,n/4); // RS bank then 4H AG bank, as in the TP group
    States c;
    struct Signal { bool set = false; Clock clock{}; };
    std::array<std::array<Signal, (2*layers+2)*q4_pipe_events>,2> events{};
    Clock clock[4]{};
    size_t head[4]{}, left = 0;
    for (const auto& fifo : q) left += fifo.size();
    std::mt19937 rng(seed);
    while (left) {
        int which = -1;
        const unsigned start = rng() % 4;
        for (unsigned j = start; j < start+4; ++j) {
            int k = int(j%4);
            if (head[k] == q[k].size()) continue;
            const Cmd& op = q[k][head[k]];
            auto ready = [&](Q4TPEvent e) { return e.rank < 0 || events.at(e.rank).at(e.slot).set; };
            if (ready(op.a) && ready(op.b)) { which = k; break; }
        }
        if (which < 0) throw std::runtime_error("full TP queue deadlock");
        const Cmd& op = q[which][head[which]++];
        auto& now = clock[which];
        for (Q4TPEvent ev : {op.a,op.b}) if (ev.rank >= 0) {
            const auto& dep = events.at(ev.rank).at(ev.slot).clock;
            for (int j = 0; j < 4; ++j) now[j] = std::max(now[j], dep[j]);
        }
        ++now[which];
        int r = which/2, p = 1-r, rows = n/4, lo = op.tile*n/2;
        int own = q4_pipe_row(n,r,op.tile), other = q4_pipe_row(n,p,op.tile);
        auto use = [&](Buffer& b, int off, int count, bool wr) { return b.use(off,count,wr,which,now); };
        auto copy = [&](Buffer& dst, int to, Buffer& src, int from, int count) {
            const U* data = use(src,from,count,false);
            std::copy_n(data,count,use(dst,to,count,true));
        };
        Rank& a = ranks[r];
        const bool flush = op.stage == Stage::Flush;
        const int width = flush ? 4 : 1;
        Buffer& ag = flush ? a.state : a.mixed;
        Buffer& peer_ag = flush ? ranks[p].state : ranks[p].mixed;
        if (op.stage == Stage::PLE) ple(use(a.state,0,4*n,true), n);
        else switch (op.op) {
        case Q4PipeOp::HC: {
            U* s = use(a.state,4*own,4*rows,op.prev);
            U* inj = use(a.inj,own,rows,!flush);
            if (op.prev) {
                U* out = use(a.part,own,rows,true);
                U* recv = use(a.recv,own,rows,false);
                for (int i = 0; i < rows; ++i) { out[i] += recv[i]; combine(s+4*i,out[i],inj[i]); }
            }
            if (!flush) {
                U* x = use(a.mixed,own,rows,true);
                for (int i = 0; i < rows; ++i) x[i] = hc(s+4*i,inj[i],op.layer,op.stage);
            }
            break;
        }
        case Q4PipeOp::Block: {
            U* x = use(a.mixed,lo,2*rows,false);
            U* y = use(a.part,lo,2*rows,true);
            block(x,y,lo,2*rows,r,op.layer,op.stage,c[r][op.layer]);
            const Words& expected = ref.partials[2*op.layer+(op.stage==Stage::MLP)][r];
            if (!std::equal(y,y+2*rows,expected.data()+lo)) throw std::runtime_error("block signature mismatch");
            break;
        }
        case Q4PipeOp::SendAG:
            copy(direct ? peer_ag : host, (direct ? 0 : 4*n)+width*own, ag, width*own, width*rows);
            break;
        case Q4PipeOp::PullAG:
            copy(ag,width*other,host,4*n+width*other,width*rows);
            break;
        case Q4PipeOp::SendRS:
            copy(direct ? ranks[p].recv : host,other,a.part,other,rows);
            break;
        case Q4PipeOp::PullRS:
            copy(a.recv,own,host,own,rows);
            break;
        case Q4PipeOp::Wait: break;
        }
        if (op.signal.rank >= 0) {
            auto& sig = events.at(op.signal.rank).at(op.signal.slot);
            if (sig.set || op.signal.rank != r) throw std::runtime_error("invalid TP event producer");
            sig = {true,now};
        }
        --left;
    }
    for (auto& r : ranks) if (r.state.data != ref.state) throw std::runtime_error("final residual mismatch");

    // Reachability, independent of the simulated run order: RS(A) may run beside
    // Block(B); AG(B) may run beside Block(A). The serial control must close both windows.
    auto before = [](const Clock& a, const Clock& b) {
        for (int j = 0; j < 4; ++j) if (a[j] > b[j]) return false;
        return true;
    };
    for (int r = 0; r < 2; ++r) {
        for (const Cmd& cmd : q[2*r]) {
            if (cmd.op != Q4PipeOp::Block || cmd.tile != 0) continue;
            const int base = cmd.signal.slot - 3;
            auto stamp = [&](int s) { return events[r].at(base+s).clock; };
            auto ordered = [&](int a, int b) { return before(stamp(a),stamp(b)) || before(stamp(b),stamp(a)); };
            if (ordered(direct ? 4 : 5,9) != serial || ordered(direct ? 7 : 8,3) != serial)
                throw std::runtime_error("wrong full TP overlap/serial edges");
        }
    }
}

inline int test() {
    for (int n : {4096,6144,8192}) {
        Oracle ref(n);
        for (bool direct : {false,true}) for (bool serial : {false,true}) {
            for (unsigned seed : {3u,19u,71u}) run(ref,n,direct,serial,seed);
            std::printf("[PASS] full TP M=%d %s/%s: 40 layers, 3 interleavings, no races or signature diffs\n",
                        n,direct?"P2P":"staged",serial?"serial":"overlap");
        }
    }
    return 0;
}
} // namespace tp_pipeline_sim
