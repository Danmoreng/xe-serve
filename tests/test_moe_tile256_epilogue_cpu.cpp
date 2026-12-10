// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU sub-group emulator for the epilogue of qwen4_moe_w4a8_dpas_tile256_bf16 (kernels/qwen4_moe_kernels.cl):
// the store paths before and after the row scales (Sx), column scales (D) and bias moved into registers read once
// after the K loop. The K loop is unchanged, so the accumulators are random INT32 inputs here.
//
// Both versions mirror their OpenCL source per lane: T256_ST (full 8-row 2D block store, partial-row scalar store),
// T256_SC (Perm scatter), T256_ST2 / T256_SC2 / T256_EPI, the two-half order (rows 32..63, then 0..31). The 2D
// block store writes lane l's ob[r] to C[row + r, x + l] and drops elements outside the (N columns, P rows)
// surface, as intel_sub_group_2d_block_write_16b_8r16x1c does. Equal C (every element, including the ones no
// path may touch) for every vr = 1..64, Perm on/off, Bias on/off and ragged N means the new code stores the
// same bits at the same places.
//
// Build from repository root:
//   g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra tests/test_moe_tile256_epilogue_cpu.cpp -o /tmp/test_moe_tile256_epilogue_cpu
// Run:
//   /tmp/test_moe_tile256_epilogue_cpu
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

uint16_t f2bf(float f) {  // intel_convert_bfloat16_as_ushort: RNE
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

using Acc = std::array<int32_t, 8>;  // one int8 accumulator of one lane: rows ROFF..ROFF+7

struct Sg {  // one sub-group's epilogue inputs
    int P, N, n0, row0, vr, e;
    bool two;
    const float* Sx;
    const float* D;
    const float* Bias;  // or nullptr
    const int* Perm;    // or nullptr
    std::array<std::array<Acc, 8>, 16> p, q;  // [lane][acc]: p0..p7, q0..q7
};

// intel_sub_group_2d_block_write_16b_8r16x1c(C, N * 2, P, N * 2, (int2)(x, y), ob) for one lane.
void block_write_lane(std::vector<uint16_t>& C, const Sg& s, int x, int y, int lane, const uint16_t* ob) {
    const int col = x + lane;
    for (int r = 0; r < 8; ++r) {
        const int row = y + r;
        if (col >= 0 && col < s.N && row >= 0 && row < s.P) C[(size_t)row * s.N + col] = ob[r];
    }
}

// ---- HEAD (71182c9) epilogue ----
void st_old(std::vector<uint16_t>& C, const Sg& s, int lane, const Acc& acc, int roff, int cb, int col, bool ok, float dc,
            float bc) {
    if (roff + 8 <= s.vr) {
        uint16_t ob[8];
        for (int r = 0; r < 8; ++r) ob[r] = f2bf(std::fma((float)acc[r], s.Sx[s.row0 + roff + r] * dc, bc));
        if (cb == 0 || s.n0 + 16 < s.N) block_write_lane(C, s, s.n0 + 16 * cb, s.row0 + roff, lane, ob);
    } else if (ok) {
        for (int r = 0; r < 8; ++r) {
            const int m = roff + r;
            if (m < s.vr) C[(size_t)(s.row0 + m) * s.N + col] = f2bf(std::fma((float)acc[r], s.Sx[s.row0 + m] * dc, bc));
        }
    }
}
void sc_old(std::vector<uint16_t>& C, const Sg& s, const Acc& acc, int roff, int col, bool ok, float dc, float bc) {
    if (ok)
        for (int r = 0; r < 8; ++r) {
            const int m = roff + r;
            if (m < s.vr) C[(size_t)s.Perm[s.row0 + m] * s.N + col] = f2bf(std::fma((float)acc[r], s.Sx[s.row0 + m] * dc, bc));
        }
}
void epi_old(std::vector<uint16_t>& C, const Sg& s, int lane, const std::array<Acc, 8>& a, int r0) {
    const int col0 = s.n0 + lane, col1 = col0 + 16;
    const float* D_base = s.D + (long)s.e * s.N;
    const float* B_base = s.Bias ? s.Bias + (long)s.e * s.N : nullptr;
    const bool ok0 = col0 < s.N, ok1 = col1 < s.N;
    const float dc0 = ok0 ? D_base[col0] : 0.0f;
    const float dc1 = ok1 ? D_base[col1] : 0.0f;
    const float bc0 = (ok0 && B_base) ? B_base[col0] : 0.0f;
    const float bc1 = (ok1 && B_base) ? B_base[col1] : 0.0f;
    for (int g = 0; g < 4; ++g) {
        const int roff = r0 + 8 * g;
        if (roff >= s.vr) continue;
        if (s.Perm == nullptr) {
            st_old(C, s, lane, a[g], roff, 0, col0, ok0, dc0, bc0);
            st_old(C, s, lane, a[4 + g], roff, 1, col1, ok1, dc1, bc1);
        } else {
            sc_old(C, s, a[g], roff, col0, ok0, dc0, bc0);
            sc_old(C, s, a[4 + g], roff, col1, ok1, dc1, bc1);
        }
    }
}
void run_old(std::vector<uint16_t>& C, const Sg& s) {
    if (s.two)
        for (int lane = 0; lane < 16; ++lane) epi_old(C, s, lane, s.q[lane], 32);
    for (int lane = 0; lane < 16; ++lane) epi_old(C, s, lane, s.p[lane], 0);
}

// ---- new epilogue: D, Bias and the full blocks' row scales loaded once (T256_SXLOAD), T256_SXB(ROFF)[r] ----
struct Regs {
    float dc0, dc1, bc0, bc1;
    std::array<std::array<float, 8>, 8> sxb;  // sxb0..sxb7, uniform across lanes
    bool ok0, ok1;
    int col0, col1;
};
Regs sxload(const Sg& s, int lane) {
    Regs g{};
    g.col0 = s.n0 + lane;
    g.col1 = g.col0 + 16;
    const float* D_base = s.D + (long)s.e * s.N;
    const float* B_base = s.Bias ? s.Bias + (long)s.e * s.N : nullptr;
    g.ok0 = g.col0 < s.N;
    g.ok1 = g.col1 < s.N;
    g.dc0 = g.ok0 ? D_base[g.col0] : 0.0f;
    g.dc1 = g.ok1 ? D_base[g.col1] : 0.0f;
    g.bc0 = (g.ok0 && B_base) ? B_base[g.col0] : 0.0f;
    g.bc1 = (g.ok1 && B_base) ? B_base[g.col1] : 0.0f;
    for (auto& v : g.sxb) v.fill(0.0f);
    for (int i = 0; i < 8; ++i)
        if (s.vr >= 8 * (i + 1))  // if (vr >= 8 (i + 1)) sxb_i = vload8(i, Sx + row0)
            for (int r = 0; r < 8; ++r) g.sxb[i][r] = s.Sx[s.row0 + 8 * i + r];
    return g;
}
const std::array<float, 8>& sxb_of(const Regs& g, int roff) {  // T256_SXB(ROFF)
    return roff == 0 ? g.sxb[0] : roff == 8 ? g.sxb[1] : roff == 16 ? g.sxb[2] : roff == 24 ? g.sxb[3]
         : roff == 32 ? g.sxb[4] : roff == 40 ? g.sxb[5] : roff == 48 ? g.sxb[6] : g.sxb[7];
}
void st_new(std::vector<uint16_t>& C, const Sg& s, const Regs& g, int lane, const Acc& acc, int roff, int cb, int col, bool ok,
            float dc, float bc) {
    if (roff + 8 <= s.vr) {
        uint16_t ob[8];
        for (int r = 0; r < 8; ++r) ob[r] = f2bf(std::fma((float)acc[r], sxb_of(g, roff)[r] * dc, bc));
        if (cb == 0 || s.n0 + 16 < s.N) block_write_lane(C, s, s.n0 + 16 * cb, s.row0 + roff, lane, ob);
    } else if (ok) {
        for (int r = 0; r < 8; ++r) {
            const int m = roff + r;
            if (m < s.vr) C[(size_t)(s.row0 + m) * s.N + col] = f2bf(std::fma((float)acc[r], s.Sx[s.row0 + m] * dc, bc));
        }
    }
}
void epi_new(std::vector<uint16_t>& C, const Sg& s, const Regs& g, int lane, const std::array<Acc, 8>& a, int r0) {
    for (int k = 0; k < 4; ++k) {
        const int roff = r0 + 8 * k;
        if (roff >= s.vr) continue;
        if (s.Perm == nullptr) {
            st_new(C, s, g, lane, a[k], roff, 0, g.col0, g.ok0, g.dc0, g.bc0);
            st_new(C, s, g, lane, a[4 + k], roff, 1, g.col1, g.ok1, g.dc1, g.bc1);
        } else {
            sc_old(C, s, a[k], roff, g.col0, g.ok0, g.dc0, g.bc0);  // T256_SC is unchanged
            sc_old(C, s, a[4 + k], roff, g.col1, g.ok1, g.dc1, g.bc1);
        }
    }
}
void run_new(std::vector<uint16_t>& C, const Sg& s) {
    std::array<Regs, 16> g;
    for (int lane = 0; lane < 16; ++lane) g[lane] = sxload(s, lane);
    if (s.two)
        for (int lane = 0; lane < 16; ++lane) epi_new(C, s, g[lane], lane, s.q[lane], 32);
    for (int lane = 0; lane < 16; ++lane) epi_new(C, s, g[lane], lane, s.p[lane], 0);
}

}  // namespace

int main() {
    std::mt19937 rng(20261208);
    std::uniform_int_distribution<int32_t> acc_d(-(1 << 22), 1 << 22);
    std::uniform_real_distribution<float> f_d(-0.05f, 0.05f);
    int n_cases = 0;
    for (int N : {2048, 256, 272, 48, 16}) {
        for (int bias : {0, 1}) {
            for (int perm : {0, 1}) {
                for (int len = 1; len <= 128; ++len) {
                    // The tile's two sub-group halves as in the kernel: hrows = len > 64 ? 64 : 32, r0 = (sg & 1) * hrows.
                    const int hrows = len > 64 ? 64 : 32;
                    for (int half = 0; half < 2; ++half) {
                        const int r0 = half * hrows;
                        const int vr = std::min(len - r0, hrows);
                        if (vr <= 0) continue;
                        const int start = 3 + (len % 5);  // tile start: not a multiple of 8 or 16
                        const int P = start + len + (len % 3);
                        const int E = 3, e = len % E;
                        std::vector<float> Sx(P), D((size_t)E * N), B((size_t)E * N);
                        for (auto& v : Sx) v = std::ldexp(1.0f + f_d(rng), -7 - (int)(rng() % 4));
                        for (auto& v : D) v = f_d(rng);
                        for (auto& v : B) v = f_d(rng);
                        std::vector<int> Pm(P);
                        for (int i = 0; i < P; ++i) Pm[i] = i;
                        std::shuffle(Pm.begin(), Pm.end(), rng);
                        for (int n0 = (N >= 32 ? N - 32 - 16 * (len % 2) : 0); n0 < N; n0 += 32) {
                            if (n0 < 0) continue;
                            Sg s{};
                            s.P = P; s.N = N; s.n0 = n0; s.row0 = start + r0; s.vr = vr; s.e = e; s.two = vr > 32;
                            s.Sx = Sx.data(); s.D = D.data(); s.Bias = bias ? B.data() : nullptr; s.Perm = perm ? Pm.data() : nullptr;
                            for (auto& lane : s.p) for (auto& a : lane) for (auto& v : a) v = acc_d(rng);
                            for (auto& lane : s.q) for (auto& a : lane) for (auto& v : a) v = acc_d(rng);
                            std::vector<uint16_t> c_old((size_t)P * N, 0xDEAD), c_new((size_t)P * N, 0xDEAD);
                            run_old(c_old, s);
                            run_new(c_new, s);
                            size_t touched = 0;
                            for (uint16_t v : c_old) touched += (v != 0xDEAD);
                            check(c_old == c_new && touched > 0,
                                  "N=" + std::to_string(N) + " bias=" + std::to_string(bias) + " perm=" + std::to_string(perm) +
                                  " len=" + std::to_string(len) + " half=" + std::to_string(half) + " vr=" + std::to_string(vr) +
                                  " n0=" + std::to_string(n0));
                            ++n_cases;
                        }
                    }
                }
            }
        }
    }
    std::printf("%d cases, %d checks passed, %d failed\n", n_cases, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
