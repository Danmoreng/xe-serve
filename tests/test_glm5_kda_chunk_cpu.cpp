// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// CPU oracle for the GLM-5.3 prefill kernels of kernels/glm5_next_ops_prefill.h: the chunkwise WY Kimi delta
// attention (prep + recurrence) and the batched mHC mix (XMX GEMM + Sinkhorn epilogue).
//
// The kernel bodies are compiled into this test (G5_CPU_EMULATION) and executed work-item by work-item under a
// lock-step emulator: each work-item is a ucontext fiber, the XMX matrix instruction and the sub-group reduction
// rendezvous the 16 lanes of a sub-group (the emulator rebuilds the 8 x 16 tile product from every lane's fragments
// exactly as the hardware lays them out: lane = column, element = row), and a barrier stops the whole work-group.
// A rendezvous the lanes reach at different points aborts, so divergent control flow cannot pass silently.
//
// Oracle: the sequential FP32 recurrence per head, both from the raw inputs (glm5_kda_step_reference, the reference
// the GPU parity suite checks the step kernel against) and from the prep outputs the chunk kernels consume
// (glm5_kda_step_prepped_f32 semantics). Chunk tails, decay from none to e^-5 per token, mixed per-key decay and
// state carried across strips are all covered; output and final state must agree within 1e-4.

#include <ucontext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "dsv41_moe_prefill_plan.hpp"
#include "glm5_next_model.hpp"

#include <random>

namespace {

int g_checks = 0;

[[noreturn]] void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    std::exit(1);
}

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) fail(what);
}

// ------------------------------------------------------------------------------------------------------------
// OpenCL vector types with the component indexing the kernel bodies use.
// ------------------------------------------------------------------------------------------------------------
struct float8 {
    float v[8];
    float8() = default;
    explicit float8(float x) { for (int i = 0; i < 8; ++i) v[i] = x; }
    float8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
        const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        for (int i = 0; i < 8; ++i) v[i] = a[i];
    }
    float& operator[](int i) { return v[i]; }
    const float& operator[](int i) const { return v[i]; }
    float8& operator+=(const float8& o) {
        for (int i = 0; i < 8; ++i) v[i] += o.v[i];
        return *this;
    }
};
float8 operator*(const float8& a, const float8& b) {
    float8 r;
    for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] * b.v[i];
    return r;
}
float8 operator+(const float8& a, const float8& b) {
    float8 r;
    for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] + b.v[i];
    return r;
}
struct short8 {
    short v[8];
    short8() = default;
    short8(short a0, short a1, short a2, short a3, short a4, short a5, short a6, short a7) {
        const short a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        for (int i = 0; i < 8; ++i) v[i] = a[i];
    }
    short& operator[](int i) { return v[i]; }
    const short& operator[](int i) const { return v[i]; }
};
struct ushort8 {
    unsigned short v[8];
    ushort8() = default;
    unsigned short& operator[](int i) { return v[i]; }
    const unsigned short& operator[](int i) const { return v[i]; }
};
short8 as_short8(const ushort8& x) {
    short8 r;
    for (int i = 0; i < 8; ++i) r.v[i] = (short)x.v[i];
    return r;
}
struct int8 {   // 8 ints = 16 packed BF16: the B operand of the matrix instruction
    int v[8];
    int8() = default;
};

inline float g5_bf2f(unsigned short b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline unsigned short g5_f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (unsigned short)((u + 0x7FFFu + lsb) >> 16);
}
float bf(float x) { return g5_bf2f(g5_f2bf(x)); }

// ------------------------------------------------------------------------------------------------------------
// Lock-step emulator.
// ------------------------------------------------------------------------------------------------------------
struct Exch {
    struct Buf {
        float a_hi[16][8];
        float a_lo[16][8];
        uint32_t b_hi[16][8];
        uint32_t b_lo[16][8];
        uint64_t step[16];
    };
    Buf buf[2];
    int arrived = 0;
    uint64_t gen = 0;
};
struct Red {
    float val[2][16];
    uint64_t step[2][16];
    int arrived = 0;
    uint64_t gen = 0;
};

struct Emu {
    struct Fiber {
        ucontext_t ctx;
        std::function<void()> fn;
        std::function<bool()> pred;
        bool waiting = false;
        bool done = false;
    };
    ucontext_t sched;
    int n = 0;
    int cur = -1;
    std::vector<Fiber> f;
    std::vector<Exch> ex;
    std::vector<Red> rd;
    std::vector<std::vector<unsigned char>> stacks;
    uint64_t steps[128] = {};
    int bar_arrived = 0;
    uint64_t bar_gen = 0;
    static Emu* self;

    void reset(int local) {
        check(local % 16 == 0 && local <= 128, "emulator work-group size");
        n = local;
        f.assign((size_t)n, Fiber());
        ex.assign((size_t)(n / 16), Exch());
        rd.assign((size_t)(n / 16), Red());
        if ((int)stacks.size() < n) stacks.resize((size_t)n);
        for (auto& s : stacks) s.resize((size_t)1 << 19);
        std::memset(steps, 0, sizeof(steps));
        bar_arrived = 0;
        bar_gen = 0;
    }

    static void trampoline() {
        Emu* e = self;
        const int lid = e->cur;
        e->f[(size_t)lid].fn();
        e->f[(size_t)lid].done = true;
    }

    void wait(std::function<bool()> pred) {
        Fiber& fb = f[(size_t)cur];
        fb.waiting = true;
        fb.pred = std::move(pred);
        swapcontext(&fb.ctx, &sched);
    }

    // Runs one work-group: every work-item executes body(lid) to completion, in lock step.
    template <typename F>
    void run(F&& body) {
        self = this;
        for (int lid = 0; lid < n; ++lid) {
            Fiber& fb = f[(size_t)lid];
            fb.waiting = false;
            fb.done = false;
            fb.fn = [this, lid, &body] { body(lid); };
            getcontext(&fb.ctx);
            fb.ctx.uc_stack.ss_sp = stacks[(size_t)lid].data();
            fb.ctx.uc_stack.ss_size = stacks[(size_t)lid].size();
            fb.ctx.uc_link = &sched;
            makecontext(&fb.ctx, trampoline, 0);
        }
        int done = 0;
        int rr = 0;
        while (done < n) {
            int pick = -1;
            for (int i = 0; i < n; ++i) {
                const int c = (rr + i) % n;
                if (!f[(size_t)c].done && (!f[(size_t)c].waiting || f[(size_t)c].pred())) {
                    pick = c;
                    break;
                }
            }
            if (pick < 0) fail("kernel emulator deadlock");
            rr = pick + 1;
            f[(size_t)pick].waiting = false;
            cur = pick;
            swapcontext(&sched, &f[(size_t)pick].ctx);
            if (f[(size_t)pick].done) ++done;
        }
        cur = -1;
    }
};
Emu* Emu::self = nullptr;

std::vector<std::pair<uint16_t*, float>> g_trace;   // G5_PUT_OUT: FP32 value before the BF16 store
int g_stores = 0;

// One XMX matrix instruction over a 16-wide contraction: the lane deposits its fragments, waits for the 16 lanes of
// its sub-group, then accumulates column `lane` of A[8 x 16] * B[16 x 16] from the fragments of all lanes.
float8 xmx_step(const short8& a_hi, const short8& a_lo, const int8& b_hi, const int8& b_lo, const float8& c) {
    Emu& e = *Emu::self;
    const int lid = e.cur;
    const int sg = lid >> 4;
    const int lane = lid & 15;
    Exch& x = e.ex[(size_t)sg];
    const uint64_t my = x.gen;
    Exch::Buf& t = x.buf[my & 1];
    for (int i = 0; i < 8; ++i) {
        t.a_hi[lane][i] = g5_bf2f((unsigned short)a_hi.v[i]);
        t.a_lo[lane][i] = g5_bf2f((unsigned short)a_lo.v[i]);
    }
    for (int p = 0; p < 8; ++p) {
        t.b_hi[lane][p] = (uint32_t)b_hi.v[p];
        t.b_lo[lane][p] = (uint32_t)b_lo.v[p];
    }
    t.step[lane] = ++e.steps[lid];
    if (++x.arrived == 16) {
        for (int k = 1; k < 16; ++k) check(t.step[k] == t.step[0], "sub-group lanes diverged at a matrix instruction");
        x.arrived = 0;
        ++x.gen;
    }
    e.wait([&x, my] { return x.gen > my; });
    const Exch::Buf& s = x.buf[my & 1];
    auto bk = [](uint32_t w, int k) { return g5_bf2f((unsigned short)((w >> (16 * (k & 1))) & 0xFFFFu)); };
    float8 r;
    for (int row = 0; row < 8; ++row) {
        float acc = c.v[row];
        for (int k = 0; k < 16; ++k) {
            const float bh = bk(s.b_hi[lane][k >> 1], k);
            const float bl = bk(s.b_lo[lane][k >> 1], k);
            const float ah = s.a_hi[k][row];
            const float al = s.a_lo[k][row];
            acc = std::fma(ah, bh, acc);
            acc = std::fma(ah, bl, acc);
            acc = std::fma(al, bh, acc);
        }
        r.v[row] = acc;
    }
    return r;
}

const int8 g_zero_i8 = int8();
const short8 g_zero_s8 = short8();

inline float8 g5_mad3(const short8& a_hi, const short8& a_lo, const int8& b_hi, const int8& b_lo, const float8& c) {
    return xmx_step(a_hi, a_lo, b_hi, b_lo, c);
}
inline float8 g5_mad(const short8& a, const int8& b, const float8& c) {
    return xmx_step(a, g_zero_s8, b, g_zero_i8, c);
}
inline float g5_reduce_add(float v) {
    Emu& e = *Emu::self;
    const int lid = e.cur;
    const int sg = lid >> 4;
    const int lane = lid & 15;
    Red& r = e.rd[(size_t)sg];
    const uint64_t my = r.gen;
    r.val[my & 1][lane] = v;
    r.step[my & 1][lane] = ++e.steps[lid];
    if (++r.arrived == 16) {
        for (int k = 1; k < 16; ++k) check(r.step[my & 1][k] == r.step[my & 1][0], "sub-group lanes diverged at a reduction");
        r.arrived = 0;
        ++r.gen;
    }
    e.wait([&r, my] { return r.gen > my; });
    float s = 0.0f;
    for (int k = 0; k < 16; ++k) s += r.val[my & 1][k];
    return s;
}
inline void g5_barrier() {
    Emu& e = *Emu::self;
    const uint64_t my = e.bar_gen;
    if (++e.bar_arrived == e.n) {
        e.bar_arrived = 0;
        ++e.bar_gen;
    }
    e.wait([&e, my] { return e.bar_gen > my; });
}
// 8 rows x 32 BF16 columns of a 2D view (width and pitch in bytes); rows past the height read as 0.
inline void g5_read8r32(const void* base, int width, int height, int pitch, int x, int y, short8* h0, short8* h1) {
    const int lane = Emu::self->cur & 15;
    const uint16_t* m = (const uint16_t*)base;
    check((pitch & 15) == 0 && (x & 31) == 0 && width >= 64 && (width & 15) == 0 && pitch >= width,
          "2D block read geometry");
    check(x + 32 <= pitch / 2, "2D block read past the row pitch");
    for (int e = 0; e < 8; ++e) {
        const int row = y + e;
        h0->v[e] = (row < height) ? (short)m[(size_t)row * (pitch / 2) + x + lane] : (short)0;
        h1->v[e] = (row < height) ? (short)m[(size_t)row * (pitch / 2) + x + 16 + lane] : (short)0;
    }
}
inline int8 g5_b16c(const uint16_t* p) {
    int8 r;
    for (int i = 0; i < 8; ++i) r.v[i] = (uint32_t)p[2 * i] | ((uint32_t)p[2 * i + 1] << 16);
    return r;
}
inline int8 g5_b16s(const uint16_t* p) { return g5_b16c(p); }
inline void g5_slm_write8(float* p, const float8& v) {
    const int lane = Emu::self->cur & 15;
    for (int c = 0; c < 8; ++c) p[c * 16 + lane] = v.v[c];
}
inline void g5_cpu_put_out(uint16_t* p, float v) {
    g_trace.emplace_back(p, v);
    ++g_stores;
    *p = g5_f2bf(v);
}
}  // namespace

// The kernel bodies are plain C at global scope: give them the OpenCL builtins they call.
using std::exp;
using std::fma;
using std::fmax;
using std::max;
using std::min;
using std::sqrt;

#define G5_CPU_EMULATION
#include "../kernels/glm5_next_ops_prefill.h"

namespace {

using std::max;
using std::min;

struct Rng {
    uint64_t s;
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t)(s >> 11);
    }
    float uniform(float a, float b) { return a + (b - a) * (float)(next() % (1u << 24)) / (float)(1u << 24); }
    float normal() {
        const float u1 = max(1e-7f, uniform(0.0f, 1.0f));
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * uniform(0.0f, 1.0f));
    }
};

constexpr int kDim = 128;
constexpr float kQScale = 0.08838834764831845f;   // 1 / sqrt(128), the prep kernel's query scale

//-------------------------------------------------------------------------------------------------------------
// Inputs of one chunk-path run (BF16 rows exactly as the attention kernels see them).
//-------------------------------------------------------------------------------------------------------------
struct KdaInput {
    int M = 0;
    int H = 0;
    float lower_bound = -5.0f;
    float beta_logit_mean = -0.5f;     // beta = sigmoid(b): the delta-rule step size
    float beta_logit_std = 1.0f;
    std::vector<uint16_t> q, k, v, a_in;   // [M][H * 128]
    std::vector<float> dt_bias;            // [H * 128]
    std::vector<float> a_log;              // [H]
    std::vector<float> b_logit;            // [M][H]
    std::vector<float> s0;                 // [H][128][128]
};

enum Regime { kNormal, kForget, kNone, kMixed };

// Decay regime per head and key dimension: sigmoid(A_log * (a_in + dt_bias)) spans the whole range.
KdaInput make_input(int M, int H, Regime regime, uint64_t seed) {
    KdaInput in;
    in.M = M;
    in.H = H;
    const int qd = H * kDim;
    in.q.resize((size_t)M * qd);
    in.k.resize((size_t)M * qd);
    in.v.resize((size_t)M * 3 * qd);   // fused conv layout [rows][3 * qd]: q | k | v, the kernels read the v rows
    in.a_in.resize((size_t)M * qd);
    in.dt_bias.resize((size_t)qd);
    in.a_log.resize((size_t)H);
    in.b_logit.resize((size_t)M * H);
    in.s0.resize((size_t)H * kDim * kDim);
    Rng rng{seed * 0x9E3779B97F4A7C15ull + 12345};
    // Per key dimension: gate logit scale and sign, so decay is none, total or anything between.
    std::vector<float> gate(qd), amp(qd);
    for (int j = 0; j < qd; ++j) {
        const float r = rng.uniform(0.0f, 1.0f);
        switch (regime) {
            case kForget: gate[j] = 6.0f; amp[j] = 1.0f; break;                 // sigmoid ~ 1: decay e^-5
            case kNone: gate[j] = -6.0f; amp[j] = 1.0f; break;                  // sigmoid ~ 0: no decay
            case kMixed: gate[j] = r < 0.5f ? 6.0f : -6.0f; amp[j] = 1.0f; break;
            default: gate[j] = rng.normal(); amp[j] = rng.normal(); break;
        }
    }
    for (int hv = 0; hv < H; ++hv) {
        in.a_log[(size_t)hv] = regime == kNormal ? rng.normal() * 0.8f : 0.0f;
        for (int j = 0; j < kDim; ++j) in.dt_bias[(size_t)hv * kDim + j] = regime == kNormal ? rng.normal() * 0.5f : 0.0f;
        for (int r = 0; r < kDim; ++r)
            for (int c = 0; c < kDim; ++c) in.s0[((size_t)hv * kDim + r) * kDim + c] = rng.normal();
    }
    for (int t = 0; t < M; ++t) {
        for (int j = 0; j < qd; ++j) {
            in.q[(size_t)t * qd + j] = g5_f2bf(rng.normal());
            in.k[(size_t)t * qd + j] = g5_f2bf(rng.normal());
            in.v[(size_t)t * 3 * qd + 2 * qd + j] = g5_f2bf(rng.normal() * 1.5f);
            in.a_in[(size_t)t * qd + j] = g5_f2bf(gate[j] * (amp[j] + rng.normal() * 0.05f));
        }
        for (int hv = 0; hv < H; ++hv) in.b_logit[(size_t)t * H + hv] = in.beta_logit_mean + rng.normal() * in.beta_logit_std;
    }
    return in;
}

// glm5_kda_prep_f32 on the CPU: L2-normalized keys and queries (queries scaled), plus the sigmoid gate inputs.
void prep_cpu(const KdaInput& in, std::vector<float>& q_hat, std::vector<float>& k_hat, std::vector<float>& beta) {
    const int qd = in.H * kDim;
    q_hat.resize((size_t)in.M * qd);
    k_hat.resize((size_t)in.M * qd);
    beta.resize((size_t)in.M * in.H);
    for (int t = 0; t < in.M; ++t)
        for (int hv = 0; hv < in.H; ++hv) {
            float qs = 0.0f, ks = 0.0f;
            for (int j = 0; j < kDim; ++j) {
                const float qv = g5_bf2f(in.q[(size_t)t * qd + hv * kDim + j]);
                const float kv = g5_bf2f(in.k[(size_t)t * qd + hv * kDim + j]);
                qs += qv * qv;
                ks += kv * kv;
            }
            for (int j = 0; j < kDim; ++j) {
                q_hat[(size_t)t * qd + hv * kDim + j] = g5_bf2f(in.q[(size_t)t * qd + hv * kDim + j]) * (1.0f / std::sqrt(qs + 1e-6f)) * kQScale;
                k_hat[(size_t)t * qd + hv * kDim + j] = g5_bf2f(in.k[(size_t)t * qd + hv * kDim + j]) * (1.0f / std::sqrt(ks + 1e-6f));
            }
            beta[(size_t)t * in.H + hv] = 1.0f / (1.0f + std::exp(-in.b_logit[(size_t)t * in.H + hv]));
        }
}

// Sequential recurrence from the prep outputs (what glm5_kda_step_prepped_f32 computes), FP32 state and output.
void step_prepped_reference(const KdaInput& in, const std::vector<float>& q_hat, const std::vector<float>& k_hat,
                            const std::vector<float>& beta, int hv, std::vector<float>& state, std::vector<float>& out) {
    const int qd = in.H * kDim;
    std::vector<float> decay((size_t)kDim);
    const float a_exp = std::exp(in.a_log[(size_t)hv]);
    float* s = state.data() + (size_t)hv * kDim * kDim;
    for (int t = 0; t < in.M; ++t) {
        for (int j = 0; j < kDim; ++j) {
            const float xv = g5_bf2f(in.a_in[(size_t)t * qd + hv * kDim + j]) + in.dt_bias[(size_t)hv * kDim + j];
            const float sig = 1.0f / (1.0f + std::exp(-a_exp * xv));
            decay[(size_t)j] = std::exp(in.lower_bound * sig);
        }
        const float b = beta[(size_t)t * in.H + hv];
        const float* kh = k_hat.data() + (size_t)t * qd + hv * kDim;
        const float* qh = q_hat.data() + (size_t)t * qd + hv * kDim;
        for (int r = 0; r < kDim; ++r) {
            const float vr = g5_bf2f(in.v[(size_t)t * 3 * qd + 2 * qd + hv * kDim + r]);
            float mem = 0.0f;
            for (int c = 0; c < kDim; ++c) {
                s[(size_t)r * kDim + c] *= decay[(size_t)c];
                mem += s[(size_t)r * kDim + c] * kh[c];
            }
            const float delta = (vr - mem) * b;
            float o = 0.0f;
            for (int c = 0; c < kDim; ++c) {
                s[(size_t)r * kDim + c] += delta * kh[c];
                o += s[(size_t)r * kDim + c] * qh[c];
            }
            out[(size_t)t * qd + hv * kDim + r] = o;
        }
    }
}

const char* regime_name(Regime r) {
    return r == kNormal ? "normal" : r == kForget ? "full-forget" : r == kNone ? "no-decay" : "mixed";
}

std::string fmt(float x) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.2e", x);
    return b;
}

//-------------------------------------------------------------------------------------------------------------
// Tiles of one strip: what the engine allocates for glm5_kda_chunk_prep and glm5_kda_chunk_recur.
//-------------------------------------------------------------------------------------------------------------
struct StripTiles {
    std::vector<float> c_end, t_mat;
    std::vector<uint16_t> kp_hi, kp_lo, kc_hi, kc_lo, vv_hi, vv_lo, qd_hi, qd_lo, kd_hi, kd_lo, qk_hi, qk_lo;
    std::vector<uint16_t> s_hi, s_lo;
    explicit StripTiles(size_t nch, int H)
        : c_end(nch * kDim), t_mat(nch * 64 * 64), kp_hi(nch * 64 * kDim), kp_lo(nch * 64 * kDim),
          kc_hi(nch * 64 * kDim), kc_lo(nch * 64 * kDim), vv_hi(nch * 64 * kDim), vv_lo(nch * 64 * kDim),
          qd_hi(nch * 64 * kDim), qd_lo(nch * 64 * kDim), kd_hi(nch * kDim * 64), kd_lo(nch * kDim * 64),
          qk_hi(nch * 64 * 64), qk_lo(nch * 64 * 64), s_hi((size_t)H * kDim * kDim), s_lo((size_t)H * kDim * kDim) {}
    float tile(const std::vector<uint16_t>& hi, const std::vector<uint16_t>& lo, size_t off) const {
        return g5_bf2f(hi[off]) + g5_bf2f(lo[off]);
    }
};

// Cumulative log-decay c_t[j] of a chunk's tokens (the tail repeats the last live token).
void cum_log_decay(const KdaInput& in, int base, int hv, int c, int rows, std::vector<float>& clog) {
    const int qd = in.H * kDim;
    clog.assign((size_t)64 * kDim, 0.0f);
    const float a_exp = std::exp(in.a_log[(size_t)hv]);
    for (int t = 0; t < min(64, rows - c * 64); ++t)
        for (int j = 0; j < kDim; ++j) {
            const float xv = g5_bf2f(in.a_in[(size_t)(base + c * 64 + t) * qd + hv * kDim + j]) + in.dt_bias[(size_t)hv * kDim + j];
            const float sig = 1.0f / (1.0f + std::exp(-a_exp * xv));
            clog[(size_t)t * kDim + j] = (t ? clog[(size_t)(t - 1) * kDim + j] : 0.0f) + in.lower_bound * sig;
        }
    for (int t = min(64, rows - c * 64); t < 64; ++t)
        for (int j = 0; j < kDim; ++j) clog[(size_t)t * kDim + j] = clog[(size_t)(min(64, rows - c * 64) - 1) * kDim + j];
}

// Scalar check of one prep work-group: every tile against its formula, causal QK, and T (I + L) = I with
// L = tril(beta A, -1). The product is recomputed from the formula, not from the kernel's tiles.
void verify_prep_tiles(const KdaInput& in, const std::vector<float>& q_hat, const std::vector<float>& k_hat,
                       const std::vector<float>& beta, const StripTiles& tiles, int base, int c, int hv, int rows,
                       int n_chunks) {
    const int H = in.H;
    const int qd = H * kDim;
    const size_t ch = (size_t)hv * n_chunks + c;
    const int L = min(64, rows - c * 64);
    std::vector<float> clog;
    cum_log_decay(in, base, hv, c, rows, clog);
    auto clo = [&](int t, int j) { return clog[(size_t)min(t, L - 1) * kDim + j]; };
    auto near = [&](const char* what, int t, int j, double got, double want, double rel) {
        check(std::fabs(got - want) <= rel * (1.0 + std::fabs(want)),
              std::string(what) + " tile differs at chunk " + std::to_string(c) + " token " + std::to_string(t) +
                  " dim " + std::to_string(j) + ": got " + fmt((float)got) + " want " + fmt((float)want));
    };
    for (int t = 0; t < 64; ++t) {
        const int row = base + c * 64 + t;
        const float bt = t < L ? beta[(size_t)row * H + hv] : 0.0f;
        for (int j = 0; j < kDim; ++j) {
            const float kk = t < L ? k_hat[(size_t)row * qd + hv * kDim + j] : 0.0f;
            const float qq = t < L ? q_hat[(size_t)row * qd + hv * kDim + j] : 0.0f;
            const double kp = kk * std::exp(clo((t & ~15) + 8, j) - clo(t, j));
            near("k'", t, j, tiles.tile(tiles.kp_hi, tiles.kp_lo, ch * 8192 + t * 128 + j), kp, 4e-3);
            near("beta k e^c", t, j, tiles.tile(tiles.kc_hi, tiles.kc_lo, ch * 8192 + t * 128 + j),
                 bt * kk * std::exp(clo(t, j)), 4e-3);
            near("q e^c", t, j, tiles.tile(tiles.qd_hi, tiles.qd_lo, ch * 8192 + t * 128 + j), qq * std::exp(clo(t, j)), 4e-3);
            near("k e^(c_end - c)", t, j, tiles.tile(tiles.kd_hi, tiles.kd_lo, ch * 8192 + j * 64 + t),
                 kk * std::exp(clo(L - 1, j) - clo(t, j)), 4e-3);
            const double vv = t < L ? bt * g5_bf2f(in.v[(size_t)row * 3 * qd + 2 * qd + hv * kDim + j]) : 0.0;
            near("beta v", t, j, tiles.tile(tiles.vv_hi, tiles.vv_lo, ch * 8192 + t * 128 + j), vv, 4e-3);
        }
    }
    // L and QK straight from the formula.
    std::vector<double> lmat((size_t)64 * 64, 0.0), qkw((size_t)64 * 64, 0.0);
    for (int t = 0; t < L; ++t) {
        const int row = base + c * 64 + t;
        const float bt = beta[(size_t)row * H + hv];
        for (int i = 0; i <= t; ++i) {
            double a = 0.0, qk = 0.0;
            for (int j = 0; j < kDim; ++j) {
                const double e = std::exp(clo(t, j) - clo(i, j));
                a += (double)k_hat[(size_t)row * qd + hv * kDim + j] * k_hat[(size_t)(base + c * 64 + i) * qd + hv * kDim + j] * e;
                qk += (double)q_hat[(size_t)row * qd + hv * kDim + j] * k_hat[(size_t)(base + c * 64 + i) * qd + hv * kDim + j] * e;
            }
            if (i < t) lmat[(size_t)t * 64 + i] = bt * a;
            qkw[(size_t)t * 64 + i] = qk;
        }
    }
    for (int t = 0; t < 64; ++t)
        for (int i = 0; i < 64; ++i) {
            near("QK", t, i, tiles.tile(tiles.qk_hi, tiles.qk_lo, ch * 4096 + t * 64 + i), qkw[(size_t)t * 64 + i], 1e-2);
            if (i > t) check(tiles.t_mat[ch * 4096 + t * 64 + i] == 0.0f, "T is not lower triangular");
        }
    for (int t = 0; t < 64; ++t)
        for (int m = 0; m <= t; ++m) {
            double acc = 0.0;
            for (int i = m; i <= t; ++i)
                acc += (double)tiles.t_mat[ch * 4096 + t * 64 + i] * ((i == m ? 1.0 : 0.0) + lmat[(size_t)i * 64 + m]);
            check(std::fabs(acc - (t == m ? 1.0 : 0.0)) < 2e-2,
                  "T (I + L) != I at chunk " + std::to_string(c) + " (" + std::to_string(t) + ", " + std::to_string(m) + ")");
        }
}

// Scalar check of one recurrence work-group of a single-chunk strip (state = S0): delta = T (beta v - Kc S0) from the
// SLM tiles, and the traced outputs Qd S0 + QK delta.
void verify_recur(const KdaInput& in, const StripTiles& tiles, int hv, int vblk, int rows, const uint16_t* y_hi,
                  const uint16_t* y_lo, const uint16_t* d_hi, const uint16_t* d_lo, const std::vector<uint16_t>& out_bf,
                  size_t out_base) {
    const size_t ch = (size_t)hv;
    std::vector<double> y((size_t)64 * kDim), dl((size_t)64 * kDim);
    double rowsum_t = 0.0;
    for (int t = 0; t < 64; ++t) {
        double rs = 0.0;
        for (int i = 0; i < 64; ++i) rs += std::fabs((double)tiles.t_mat[ch * 4096 + t * 64 + i]);
        rowsum_t = max(rowsum_t, rs);
    }
    auto tol = [&](double want) { return 1e-5 * (1.0 + std::fabs(want)) * (1.0 + rowsum_t); };
    for (int t = 0; t < rows; ++t)
        for (int v = 0; v < kDim; ++v) {
            double ws = 0.0;
            for (int k = 0; k < kDim; ++k)
                ws += (double)tiles.tile(tiles.kc_hi, tiles.kc_lo, ch * 8192 + t * 128 + k) * in.s0[(size_t)hv * kDim * kDim + v * kDim + k];
            y[(size_t)t * kDim + v] = tiles.tile(tiles.vv_hi, tiles.vv_lo, ch * 8192 + t * 128 + v) - ws;
        }
    for (int t = 0; t < rows; ++t)
        for (int v = 0; v < kDim; ++v) {
            double acc = 0.0;
            for (int i = 0; i <= t; ++i) acc += (double)tiles.t_mat[ch * 4096 + t * 64 + i] * y[(size_t)i * kDim + v];
            dl[(size_t)t * kDim + v] = acc;
        }
    for (int t = 0; t < rows; ++t)
        for (int v = 0; v < 32; ++v) {
            const double want = dl[(size_t)t * kDim + vblk * 32 + v];   // SLM row v is state row vblk * 32 + v
            const double got = g5_bf2f(d_hi[v * 72 + t]) + g5_bf2f(d_lo[v * 72 + t]);
            check(std::fabs(got - want) <= tol(want), "delta = T y differs at token " + std::to_string(t) + " row " +
                                                          std::to_string(vblk * 32 + v) + ": got " + fmt((float)got) +
                                                          " want " + fmt((float)want));
            (void)y_hi;
            (void)y_lo;
        }
    for (const auto& rec : g_trace) {
        const size_t idx = (size_t)(rec.first - out_bf.data()) - out_base;
        const int t = (int)(idx / (in.H * kDim)), v = (int)(idx % kDim);
        double want = 0.0;
        for (int k = 0; k < kDim; ++k)
            want += (double)tiles.tile(tiles.qd_hi, tiles.qd_lo, ch * 8192 + t * 128 + k) * in.s0[(size_t)hv * kDim * kDim + v * kDim + k];
        for (int i = 0; i <= t; ++i) want += (double)tiles.tile(tiles.qk_hi, tiles.qk_lo, ch * 4096 + t * 64 + i) * dl[(size_t)i * kDim + v];
        check(std::fabs(rec.second - want) <= tol(want), "output = Qd S0 + QK delta differs at token " + std::to_string(t) +
                                                              " row " + std::to_string(v) + ": got " + fmt(rec.second) +
                                                              " want " + fmt((float)want));
    }
}

//-------------------------------------------------------------------------------------------------------------
// The chunk path: per strip of `strip_rows` rows, glm5_kda_chunk_prep over grid (n_chunks, H) then
// glm5_kda_chunk_recur over grid (4, H). `verify` adds the scalar checks of the intermediate tiles (first case only:
// they re-derive every tile from its formula, which localizes a failure to the exact tile).
//-------------------------------------------------------------------------------------------------------------
void run_chunk_path(const KdaInput& in, const std::vector<float>& q_hat, const std::vector<float>& k_hat,
                    const std::vector<float>& beta, int strip_rows, bool verify, std::vector<float>& state,
                    std::vector<uint16_t>& out_bf, std::vector<float>& out_pre, float& max_t) {
    const int H = in.H;
    const int qd = H * kDim;
    out_bf.assign((size_t)in.M * qd, 0);
    out_pre.assign((size_t)in.M * qd, 0.0f);
    g_stores = 0;
    max_t = 0.0f;
    Emu emu;
    emu.reset(128);
    for (int base = 0; base < in.M; base += strip_rows) {
        const int rows = min(strip_rows, in.M - base);
        const int n_chunks = (rows + 63) / 64;
        StripTiles tiles((size_t)H * n_chunks, H);
        for (int c = 0; c < n_chunks; ++c)
            for (int hv = 0; hv < H; ++hv) {
                float c_slm[64 * kDim], t_slm[15 * 16 * 16];
                emu.run([&](int lid) {
                    g5_kda_chunk_prep_body(q_hat.data() + (size_t)base * qd, k_hat.data() + (size_t)base * qd,
                                           in.a_in.data() + (size_t)base * qd, in.a_log.data(), in.dt_bias.data(),
                                           beta.data() + (size_t)base * H, in.v.data() + (size_t)base * (3 * qd),
                                           tiles.c_end.data(), tiles.kp_hi.data(), tiles.kp_lo.data(), tiles.kc_hi.data(),
                                           tiles.kc_lo.data(), tiles.vv_hi.data(), tiles.vv_lo.data(), tiles.qd_hi.data(),
                                           tiles.qd_lo.data(), tiles.kd_hi.data(), tiles.kd_lo.data(), tiles.qk_hi.data(),
                                           tiles.qk_lo.data(), tiles.t_mat.data(), state.data(), tiles.s_hi.data(),
                                           tiles.s_lo.data(), c_slm, t_slm, in.lower_bound, rows, H, n_chunks, c, hv, lid);
                });
                if (verify) verify_prep_tiles(in, q_hat, k_hat, beta, tiles, base, c, hv, rows, n_chunks);
            }
        for (const float v : tiles.t_mat) max_t = max(max_t, std::fabs(v));
        for (int vblk = 0; vblk < 4; ++vblk)
            for (int hv = 0; hv < H; ++hv) {
                uint16_t y_hi[32 * 72], y_lo[32 * 72], d_hi[32 * 72], d_lo[32 * 72];
                float s_f32_slm[32 * 128];
                uint16_t s_hi_slm[32 * 128], s_lo_slm[32 * 128];
                g_trace.clear();
                emu.run([&](int lid) {
                    g5_kda_chunk_recur_body(tiles.kc_hi.data(), tiles.kc_lo.data(), tiles.vv_hi.data(), tiles.vv_lo.data(),
                                            tiles.qd_hi.data(), tiles.qd_lo.data(), tiles.kd_hi.data(), tiles.kd_lo.data(),
                                            tiles.qk_hi.data(), tiles.qk_lo.data(), tiles.t_mat.data(), tiles.c_end.data(),
                                            state.data(), tiles.s_hi.data(), tiles.s_lo.data(), out_bf.data() + (size_t)base * qd,
                                            y_hi, y_lo, d_hi, d_lo, s_f32_slm, s_hi_slm, s_lo_slm,
                                            rows, H, n_chunks, vblk, hv, lid);
                });
                if (verify && n_chunks == 1)
                    verify_recur(in, tiles, hv, vblk, rows, y_hi, y_lo, d_hi, d_lo, out_bf, (size_t)base * qd);
                for (const auto& rec : g_trace) {
                    check(rec.first >= out_bf.data() + (size_t)base * qd && rec.first < out_bf.data() + (size_t)(base + rows) * qd,
                          "chunk output store outside the strip");
                    out_pre[(size_t)(rec.first - out_bf.data())] = rec.second;
                }
            }
    }
}

constexpr float kTol = 1e-4f;

// One KDA case: chunk path against both sequential references, output before rounding and final state.
void kda_case(int M, int H, Regime regime, int strip_rows, uint64_t seed, bool verify, float lower_bound = -5.0f) {
    KdaInput in = make_input(M, H, regime, seed);
    in.lower_bound = lower_bound;
    std::vector<float> q_hat, k_hat, beta;
    prep_cpu(in, q_hat, k_hat, beta);
    const int qd = H * kDim;
    // Reference 1: sequential recurrence from the prep outputs.
    std::vector<float> ref_state = in.s0, ref_out((size_t)M * qd);
    for (int hv = 0; hv < H; ++hv) step_prepped_reference(in, q_hat, k_hat, beta, hv, ref_state, ref_out);
    // Reference 2: glm5_kda_step_reference from the raw rows (the oracle of the GPU parity suite).
    std::vector<float> raw_state = in.s0, raw_out((size_t)M * qd);
    std::vector<float> qrow((size_t)kDim), krow((size_t)kDim), vrow((size_t)kDim), grow((size_t)kDim), orow((size_t)kDim);
    for (int hv = 0; hv < H; ++hv) {
        for (int t = 0; t < in.M; ++t) {
            for (int j = 0; j < kDim; ++j) {
                qrow[(size_t)j] = g5_bf2f(in.q[(size_t)t * qd + hv * kDim + j]);
                krow[(size_t)j] = g5_bf2f(in.k[(size_t)t * qd + hv * kDim + j]);
                vrow[(size_t)j] = g5_bf2f(in.v[(size_t)t * 3 * qd + 2 * qd + hv * kDim + j]);
                grow[(size_t)j] = g5_bf2f(in.a_in[(size_t)t * qd + hv * kDim + j]) + in.dt_bias[(size_t)hv * kDim + j];
            }
            xe2::glm5_kda_step_reference(qrow.data(), krow.data(), vrow.data(), grow.data(), in.b_logit[(size_t)t * H + hv],
                                         in.a_log[(size_t)hv], in.lower_bound, kDim, raw_state.data() + (size_t)hv * kDim * kDim,
                                         orow.data());
            for (int r = 0; r < kDim; ++r) raw_out[(size_t)t * qd + hv * kDim + r] = orow[(size_t)r];
        }
    }
    float raw_out_err = 0.0f, raw_state_err = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) raw_out_err = max(raw_out_err, std::fabs(ref_out[i] - raw_out[i]));
    for (size_t i = 0; i < ref_state.size(); ++i) raw_state_err = max(raw_state_err, std::fabs(ref_state[i] - raw_state[i]));
    // Both references are sequential FP32 and only differ by the norm summation order.
    check(raw_out_err < kTol && raw_state_err < kTol, "sequential references disagree");

    // Chunk path.
    std::vector<float> chunk_state = in.s0, chunk_out;
    std::vector<uint16_t> chunk_bf;
    float max_t = 0.0f;
    run_chunk_path(in, q_hat, k_hat, beta, strip_rows, verify, chunk_state, chunk_bf, chunk_out, max_t);

    float out_err = 0.0f, state_err = 0.0f, out_scale = 0.0f, state_scale = 0.0f;
    bool finite = true;
    for (size_t i = 0; i < chunk_out.size(); ++i) {
        out_err = max(out_err, std::fabs(chunk_out[i] - ref_out[i]));
        out_scale = max(out_scale, std::fabs(ref_out[i]));
        finite = finite && std::isfinite(chunk_out[i]);
        check(bf(chunk_out[i]) == g5_bf2f(chunk_bf[i]), "stored BF16 output is not the rounding of the traced value");
    }
    for (size_t i = 0; i < chunk_state.size(); ++i) {
        state_err = max(state_err, std::fabs(chunk_state[i] - ref_state[i]));
        state_scale = max(state_scale, std::fabs(ref_state[i]));
        finite = finite && std::isfinite(chunk_state[i]);
    }
    check(finite, "non-finite value in the chunk path");
    check(g_stores == M * qd, "chunk path did not store every output exactly once");
    const std::string tag = "M=" + std::to_string(M) + " H=" + std::to_string(H) + " " + regime_name(regime) +
                            " lower_bound=" + fmt(in.lower_bound) + " strip=" + std::to_string(strip_rows);
    std::printf("  KDA %-52s out max_err %s (ref max %s), state max_err %s (ref max %s), max|T| %s\n", tag.c_str(),
                fmt(out_err).c_str(), fmt(out_scale).c_str(), fmt(state_err).c_str(), fmt(state_scale).c_str(),
                fmt(max_t).c_str());
    check(out_err < kTol, "chunkwise output differs from the step recurrence (" + tag + ")");
    check(state_err < kTol, "chunkwise final state differs from the step recurrence (" + tag + ")");
}

//-------------------------------------------------------------------------------------------------------------
// mHC mix: XMX GEMM + Sinkhorn epilogue against glm5_hc_mix_reference.
//-------------------------------------------------------------------------------------------------------------
void hc_mix_case(int rows, int hidden, int hc, uint64_t seed) {
    const int D = hidden * hc;
    const int nrow = (2 + hc) * hc;
    Rng rng{seed * 0x2545F4914F6CDD1Dull + 7};
    std::vector<uint16_t> x((size_t)rows * D);
    for (auto& e : x) e = g5_f2bf(rng.normal());
    std::vector<float> fn((size_t)nrow * D);
    for (auto& e : fn) e = (float)(rng.normal() * 0.02);
    std::vector<float> base((size_t)nrow), scale = {0.7f, 1.3f, 0.9f};
    for (auto& e : base) e = (float)(rng.normal() * 0.1);
    // Split mix matrix, rows nrow..31 zero.
    std::vector<uint16_t> fn_hi(32 * (size_t)D, 0xffff), fn_lo(32 * (size_t)D, 0xffff);
    std::vector<float> mixes((size_t)rows * 32, -1.0f), sq((size_t)rows, -1.0f);
    Emu emu;
    emu.reset(128);
    for (int g = 0; g < D / 128; ++g)   // the kernel launches 256 per work-group; the body only uses the global id
        emu.run([&](int lid) { g5_hc_fn_split_body(fn.data(), fn_hi.data(), fn_lo.data(), nrow, D, g * 128 + lid, D); });
    for (int r = 0; r < 32; ++r)
        for (int i = 0; i < D; ++i) {
            const size_t o = (size_t)r * D + i;
            if (r >= nrow) { check(fn_hi[o] == 0 && fn_lo[o] == 0, "mHC split padding row not zero"); continue; }
            const float want = fn[o];
            check(std::fabs(g5_bf2f(fn_hi[o]) + g5_bf2f(fn_lo[o]) - want) <= std::ldexp(std::fabs(want), -16),
                  "mHC split does not reproduce the FP32 mix matrix to 2^-16");
        }
    emu.reset(128);
    for (int g = 0; g < (rows + 127) / 128; ++g)
        emu.run([&](int lid) { g5_hc_mix_xmx_body(x.data(), fn_hi.data(), fn_lo.data(), mixes.data(), sq.data(), D, rows, g, lid); });
    const int iters = 4;
    const float norm_eps = 1e-5f, hc_eps = 1e-6f;
    std::vector<float> pre((size_t)rows * hc), post((size_t)rows * hc), comb((size_t)rows * hc * hc);
    // Rows past the mix matrix are never written; poison them so a stray read shows up in the epilogue.
    for (int t = 0; t < rows; ++t)
        for (int r = nrow; r < 32; ++r) mixes[(size_t)t * 32 + r] = std::nanf("");
    const int gsz = max(128, (rows + 127) / 128 * 128);
    emu.reset(128);
    for (int g = 0; g < gsz / 128; ++g)
        emu.run([&](int lid) {
            g5_hc_sinkhorn_body(mixes.data(), sq.data(), scale.data(), base.data(), pre.data(), post.data(), comb.data(), D,
                                norm_eps, hc_eps, iters, rows, g * 128 + lid, gsz);
        });
    // Reference per token: dense mixes in double, then the shared Sinkhorn reference. The split GEMM drops the
    // lo * lo term of every product and each half rounds at 2^-8, so its error is bounded by 2^-16 of the sum of
    // absolute terms, plus D FP32 roundings of the running sum (mix_excess is the first bound alone).
    float mix_excess = 0.0f, mix_abs_err = 0.0f, pre_err = 0.0f, post_err = 0.0f, comb_err = 0.0f, sq_rel = 0.0f;
    std::vector<float> rpre((size_t)hc), rpost((size_t)hc), rcomb((size_t)hc * hc);
    std::vector<float> xf((size_t)D);
    for (int t = 0; t < rows; ++t) {
        double ss = 0.0;
        for (int i = 0; i < D; ++i) {
            xf[(size_t)i] = g5_bf2f(x[(size_t)t * D + i]);
            ss += (double)xf[(size_t)i] * xf[(size_t)i];
        }
        check(sq[(size_t)t] > 0.0f, "mHC row norm was not written");
        sq_rel = max(sq_rel, std::fabs(sq[(size_t)t] / (float)ss - 1.0f));
        for (int r = 0; r < nrow; ++r) {
            double acc = 0.0, abs_sum = 0.0;
            for (int i = 0; i < D; ++i) {
                acc += (double)xf[(size_t)i] * fn[(size_t)r * D + i];
                abs_sum += std::fabs((double)xf[(size_t)i] * fn[(size_t)r * D + i]);
            }
            const float got = mixes[(size_t)t * 32 + r];
            check(got != -1.0f, "mHC mix row not written");
            mix_abs_err = max(mix_abs_err, std::fabs(got - (float)acc));
            const double bound = std::ldexp(1.0, -16) * abs_sum;
            mix_excess = max(mix_excess, (float)(std::fabs(got - (float)acc) / bound));
            check(std::fabs(got - (float)acc) <= bound + (double)D * std::ldexp(1.0, -24) * abs_sum,
                  "mHC XMX mix GEMM error exceeds the dropped-term bound");
        }
        xe2::glm5_hc_mix_reference(xf.data(), fn.data(), base.data(), scale.data(), hidden, hc, iters, norm_eps, hc_eps, rpre.data(),
                                   rpost.data(), rcomb.data());
        for (int l = 0; l < hc; ++l) {
            pre_err = max(pre_err, std::fabs(pre[(size_t)t * hc + l] - rpre[(size_t)l]));
            post_err = max(post_err, std::fabs(post[(size_t)t * hc + l] - rpost[(size_t)l]));
            for (int m = 0; m < hc; ++m)
                comb_err = max(comb_err, std::fabs(comb[(size_t)t * hc * hc + l * hc + m] - rcomb[(size_t)(l * hc + m)]));
        }
    }
    std::printf("  mHC rows=%d D=%d: mix max err %s (%.3f of the lo*lo bound), sq max rel err %s, pre %s, post %s, comb %s\n",
                rows, D, fmt(mix_abs_err).c_str(), mix_excess, fmt(sq_rel).c_str(), fmt(pre_err).c_str(), fmt(post_err).c_str(),
                fmt(comb_err).c_str());
    check(sq_rel < 1e-5f, "mHC row norm differs from the dense sum");
    check(std::isfinite(pre_err) && std::isfinite(post_err) && std::isfinite(comb_err), "mHC epilogue read a padding row");
    check(pre_err < kTol && post_err < kTol && comb_err < kTol, "mHC Sinkhorn epilogue differs from the reference");
}

//-------------------------------------------------------------------------------------------------------------
// Grouped MoE device tables of a GLM-5.3 layer (288 experts, top-8, strip items capped to the 12 MiB L2 budget, i.e.
// one item of H * I = 8 MiB): the engine sizes the table buffer at 12 words per pair + 16 per expert + 1024. Every
// block emits its slots (<= np), its tokens (<= np), three words per Dec tile, three per 128-row INT8 tile and four
// per 256-row strip tile, plus one per strip item; brute-forced here against the real planner.
//-------------------------------------------------------------------------------------------------------------
using xe2::Dsv41Exl3PathCfg;
using xe2::Dsv41MoeLimits;
using xe2::Dsv41MoePlan;
using xe2::dsv41_moe_block_tables;
using xe2::dsv41_moe_plan;
using xe2::kExl3DpStripBytes;

void moe_table_bound_case(int S, int E, int wave_max, uint64_t seed, bool adversarial) {
    constexpr int H = 4096, I = 2048, topk = 8;
    const int bits[3] = {4, 4, 4};
    const Dsv41Exl3PathCfg pcfg{true, true};
    const int item_cap = (int)(kExl3DpStripBytes / ((size_t)H * (size_t)I));
    const Dsv41MoeLimits lim{4096, 512, item_cap};
    // Expert-sorted pair offsets of a routing: random with a skew, or hand-built edge cases.
    std::vector<int> first;
    std::vector<int32_t> tok_old;
    std::mt19937_64 rng(seed);
    if (adversarial) {
        // One expert with most pairs, then experts at the 16 / 256 / 512 / 513-row family and tile edges, and singles.
        const std::vector<int> rows = {S * topk - 2000, 513, 512, 511, 256, 255, 17, 16, 1, 1, 1, 127, 128, 129, 384, 768};
        int left = S * topk;
        for (int r : rows) {
            if (r > left) r = left;
            left -= r;
            first.push_back((int)tok_old.size());
            for (int i = 0; i < r; ++i) tok_old.push_back((int)tok_old.size() % S);
        }
        first.push_back((int)tok_old.size());
    } else {
        std::vector<std::vector<int>> by_e((size_t)E);
        std::vector<double> pop((size_t)E);
        for (int e = 0; e < E; ++e) pop[(size_t)e] = 1.0 / std::pow((double)(e % 37) + 1.0, 1.5);
        std::shuffle(pop.begin(), pop.end(), rng);
        for (int t = 0; t < S; ++t) {
            std::vector<double> p = pop;
            for (int k = 0; k < topk; ++k) {
                std::discrete_distribution<int> d(p.begin(), p.end());
                const int e = d(rng);
                by_e[(size_t)e].push_back(t);
                p[(size_t)e] = 0.0;
            }
        }
        for (int e = 0; e < E; ++e) {
            if (by_e[(size_t)e].empty()) continue;
            first.push_back((int)tok_old.size());
            for (int t : by_e[(size_t)e]) tok_old.push_back(t);
        }
        first.push_back((int)tok_old.size());
    }
    const int P = (int)tok_old.size();
    Dsv41MoePlan plan;
    check(dsv41_moe_plan(first, wave_max, H, I, bits, pcfg, lim, plan), "grouped MoE planner rejected a GLM-5.3 routing");
    check(plan.max_items <= item_cap, "grouped MoE plan exceeds the strip item cap");
    check((size_t)plan.max_items * (size_t)H * (size_t)I <= kExl3DpStripBytes, "strip weight scratch exceeds the L2 budget");
    std::vector<int32_t> tok_new((size_t)P, -1);
    for (int p = 0; p < P; ++p) tok_new[(size_t)plan.perm[(size_t)p]] = tok_old[(size_t)p];
    std::vector<int> slot_of((size_t)(first.size() - 1));
    for (size_t i = 0; i < slot_of.size(); ++i) slot_of[i] = (int)i;
    std::vector<int32_t> tab;
    std::vector<int> mark((size_t)S, -1);
    size_t max_block = 0;
    for (int bi = 0; bi < (int)plan.blocks.size(); ++bi) {
        const size_t before = tab.size();
        (void)dsv41_moe_block_tables(plan, bi, slot_of, tok_new.data(), mark, tab);
        max_block = max(max_block, tab.size() - before);
    }
    const size_t bound = 12 * (size_t)P + 16 * (size_t)E + 1024;
    check(tab.size() <= bound, "grouped MoE device tables exceed 12 P + 16 E + 1024 words");
}

void moe_table_bound() {
    for (int S : {1, 7, 31, 32, 64, 500, 2048, 4096})
        for (int wave_max : {1, 16}) moe_table_bound_case(S, 288, wave_max, (uint64_t)S * 31 + (uint64_t)wave_max, false);
    for (int S : {260, 300, 1024, 4096}) moe_table_bound_case(S, 288, 16, (uint64_t)S, true);
    std::printf("  MoE tables: 20 routings within 12 P + 16 E + 1024 words\n");
}

// The emulator's model of the matrix instruction itself: C[r][n] = sum_k A[r][k] B[k][n] with A[r][k] = (r + 1) 2^(k - 8)
// and B[k][n] = 2^(8 - k) (n + 1), i.e. C[r][n] = 16 (r + 1) (n + 1), exact in BF16 and FP32.

}  // namespace

int main() {
    std::printf("GLM-5.3 chunkwise KDA + mHC mix CPU oracle (lock-step kernel emulation)\n");
    moe_table_bound();
    // M = 64, 128, 137 (tail of 9), 512; decay regimes normal, e^-5 per token, none, and mixed per key dimension.
    // The first case also re-derives every intermediate tile.
    bool first = true;
    for (int M : {64, 128, 137, 512})
        for (Regime regime : {kNormal, kForget, kNone, kMixed}) {
            kda_case(M, 3, regime, 512, (uint64_t)M * 10 + (int)regime, first);
            first = false;
        }
    // Stronger decay than the model's bound, still inside the range the chunk form is allowed for.
    kda_case(137, 2, kForget, 512, 91, false, -8.0f);
    // State carried across strips (the engine runs 512-row strips; smaller strips here exercise the carry).
    kda_case(512, 2, kNormal, 192, 77, false);
    kda_case(512, 2, kMixed, 100, 78, false);
    kda_case(1100, 2, kNormal, 512, 79, false);
    hc_mix_case(32, 256, 4, 1);
    hc_mix_case(100, 512, 4, 2);
    hc_mix_case(300, 1024, 4, 3);
    hc_mix_case(129, 4096, 4, 4);
    std::printf("test_glm5_kda_chunk_cpu: OK (%d checks)\n", g_checks);
    return 0;
}
