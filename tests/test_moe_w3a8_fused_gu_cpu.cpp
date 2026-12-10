// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU bit-exactness emulator for Wave 5A/5B XeBit3 MoE prefill kernels (kernels/qwen4_moe_kernels.cl):
//   1. qwen4_moe_w3a8_dpas_tile128_bf16: refactored single-unpack W3_KSTEP_TWO/ONE, zero-duplicate
//      pf_w/pf_x prefetch coverage across all active subgroups, and paired W3_PUT_PAIR epilogue
//      against the pre-refactor reference.
//   2. qwen4_moe_w3a8_gu_silu_had128_actq8_i512 (32 SGs, 1 pass) and
//      qwen4_moe_w3a8_gu_silu_had128_actq8_i640 (20 SGs, 2 passes x 320 cols with split slm_p1/slm_p2)
//      against unfused qwen4_moe_w3a8_dpas_tile128_bf16 + qwen4_moe_silu_actq8_had128.
//
// Build from repository root:
//   g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/test_moe_w3a8_fused_gu_cpu.cpp -o /tmp/test_moe_w3a8_fused_gu_cpu
// Run:
//   /tmp/test_moe_w3a8_fused_gu_cpu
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
        if (g_fail <= 16) std::printf("[FAIL] %s\n", what.c_str());
    }
}

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

float bf2f(uint16_t bf) {
    const uint32_t u = (uint32_t)bf << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t silu_bf16_round(float av) {
    uint32_t bi;
    std::memcpy(&bi, &av, 4);
    return (uint16_t)((bi + 0x7FFFu + ((bi >> 16) & 1u)) >> 16);
}

uint32_t dswap(uint32_t x, uint32_t m, uint32_t d) {
    const uint32_t t = ((x >> d) ^ x) & m;
    return x ^ t ^ (t << d);
}

int32_t s8_from_u3(uint32_t nib4, uint16_t u) {
    return (int32_t)((nib4 * (uint32_t)u + (0x80808080u - (uint32_t)u * 0x04040404u)) ^ 0x80808080u);
}

std::array<int32_t, 8> unpack_x3_k32_s8_us(uint32_t lo0, uint32_t lo1, uint32_t hi, uint16_t u0, uint16_t u1) {
    const uint32_t l0 = dswap(dswap(lo0, 0x0000F0F0u, 12u), 0x00CC00CCu, 6u);
    const uint32_t l1 = dswap(dswap(lo1, 0x0000F0F0u, 12u), 0x00CC00CCu, 6u);
    const uint32_t h  = dswap(dswap(hi,  0x0000CCCCu, 14u), 0x00AA00AAu, 7u);
    return {
        s8_from_u3(((l0     ) & 0x03030303u) | ((h << 2) & 0x04040404u), u0),
        s8_from_u3(((l0 >> 2) & 0x03030303u) | ((h >> 2) & 0x04040404u), u0),
        s8_from_u3(((l0 >> 4) & 0x03030303u) | ((h << 1) & 0x04040404u), u0),
        s8_from_u3(((l0 >> 6) & 0x03030303u) | ((h >> 3) & 0x04040404u), u0),
        s8_from_u3(((l1     ) & 0x03030303u) | ((h     ) & 0x04040404u), u1),
        s8_from_u3(((l1 >> 2) & 0x03030303u) | ((h >> 4) & 0x04040404u), u1),
        s8_from_u3(((l1 >> 4) & 0x03030303u) | ((h >> 1) & 0x04040404u), u1),
        s8_from_u3(((l1 >> 6) & 0x03030303u) | ((h >> 5) & 0x04040404u), u1),
    };
}

// Reference q4_pack4_3b unpack (pre-delta-swap) for independent verification.
uint32_t pack4_3b_ref(uint32_t lo8, uint32_t hi4) {
    return ((((lo8 & 0x33u) * 0x00001001u) & 0x00030003u) |
            (((lo8 & 0xCCu) * 0x00040040u) & 0x03000300u) |
            ((hi4 * 0x00810204u) & 0x04040404u));
}

std::array<int32_t, 8> unpack_x3_k32_ref(uint32_t lo0, uint32_t lo1, uint32_t hi, uint16_t u0, uint16_t u1) {
    return {
        s8_from_u3(pack4_3b_ref( lo0        & 0xFFu,  hi        & 0xFu), u0),
        s8_from_u3(pack4_3b_ref((lo0 >>  8) & 0xFFu, (hi >>  4) & 0xFu), u0),
        s8_from_u3(pack4_3b_ref((lo0 >> 16) & 0xFFu, (hi >>  8) & 0xFu), u0),
        s8_from_u3(pack4_3b_ref((lo0 >> 24) & 0xFFu, (hi >> 12) & 0xFu), u0),
        s8_from_u3(pack4_3b_ref( lo1        & 0xFFu, (hi >> 16) & 0xFu), u1),
        s8_from_u3(pack4_3b_ref((lo1 >>  8) & 0xFFu, (hi >> 20) & 0xFu), u1),
        s8_from_u3(pack4_3b_ref((lo1 >> 16) & 0xFFu, (hi >> 24) & 0xFu), u1),
        s8_from_u3(pack4_3b_ref((lo1 >> 24) & 0xFFu, (hi >> 28) & 0xFu), u1),
    };
}

// Emulates intel_sub_group_i8_i8_matrix_mad_k32 for one column `col` (lane) and 8 rows [r0..r0+7], k in [k0..k0+31].
int32_t dot_i8_k32(const int8_t* x_row, const std::array<int32_t, 8>& b) {
    int32_t sum = 0;
    for (int d = 0; d < 8; ++d) {
        const uint32_t bw = (uint32_t)b[d];
        for (int byte = 0; byte < 4; ++byte) {
            const int8_t w = (int8_t)((bw >> (8 * byte)) & 0xFFu);
            sum += (int32_t)x_row[4 * d + byte] * (int32_t)w;
        }
    }
    return sum;
}

// Exact mirror of q4_fwht128_sg16 across 16 lanes (v[lane][0..7]).
void fwht128_sg16(std::array<std::array<float, 8>, 16>& v) {
    for (int j = 0; j < 8; ++j) {
        for (int d = 1; d <= 8; d <<= 1) {
            std::array<float, 16> next{};
            for (int lane = 0; lane < 16; ++lane) {
                const float cur = v[lane][j];
                const float o = v[lane ^ d][j];
                next[lane] = (lane & d) ? (o - cur) : (cur + o);
            }
            for (int lane = 0; lane < 16; ++lane) v[lane][j] = next[lane];
        }
    }
    for (int lane = 0; lane < 16; ++lane) {
        for (int j = 0; j < 8; j += 2) {
            const float a = v[lane][j], b = v[lane][j + 1];
            v[lane][j] = a + b;
            v[lane][j + 1] = a - b;
        }
        for (int j = 0; j < 8; j += 4) {
            const float a0 = v[lane][j], b0 = v[lane][j + 2];
            v[lane][j] = a0 + b0;
            v[lane][j + 2] = a0 - b0;
            const float a1 = v[lane][j + 1], b1 = v[lane][j + 3];
            v[lane][j + 1] = a1 + b1;
            v[lane][j + 3] = a1 - b1;
        }
        const float inv_s = 0.08838834764831844f;
        for (int j = 0; j < 4; ++j) {
            const float a = v[lane][j], b = v[lane][j + 4];
            v[lane][j] = (a + b) * inv_s;
            v[lane][j + 4] = (a - b) * inv_s;
        }
    }
}

struct W3Problem {
    int E, P, N, K;
    std::vector<int8_t> Xi8;
    std::vector<float> Sx;
    std::vector<uint32_t> W;
    std::vector<uint16_t> U;
    std::vector<float> D;
    std::vector<float> Bias;
    bool has_bias = false;
    std::vector<int> Perm;
    bool has_perm = false;
    std::vector<int> Tiles;  // [nt, 3]
    int nt = 0;
};

W3Problem make_problem(std::mt19937& rng, int E, int N, int K, const std::vector<std::array<int, 2>>& tile_specs,
                       bool has_bias, bool has_perm) {
    W3Problem pr{};
    pr.E = E;
    pr.N = N;
    pr.K = K;
    pr.has_bias = has_bias;
    pr.has_perm = has_perm;
    int P = 0;
    for (const auto& ts : tile_specs) {
        pr.Tiles.push_back(ts[0]);
        pr.Tiles.push_back(P);
        pr.Tiles.push_back(ts[1]);
        P += ts[1];
    }
    pr.P = P;
    pr.nt = (int)tile_specs.size();

    std::uniform_int_distribution<int> d_i8(-127, 127);
    std::uniform_int_distribution<uint32_t> d_u32(0, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> d_sc(0.002f, 0.08f);
    std::uniform_real_distribution<float> d_bias(-0.5f, 0.5f);

    pr.Xi8.resize((size_t)P * K);
    for (auto& x : pr.Xi8) x = (int8_t)d_i8(rng);
    pr.Sx.resize((size_t)P);
    for (auto& s : pr.Sx) s = d_sc(rng);

    const int w_rows = (K >> 5) * 3;
    pr.W.resize((size_t)E * w_rows * N);
    for (auto& w : pr.W) w = d_u32(rng);
    pr.U.resize((size_t)E * (K >> 6) * N);
    for (auto& u : pr.U) u = (uint16_t)(d_u32(rng) & 0xFFFFu);
    pr.D.resize((size_t)E * N);
    for (auto& d : pr.D) d = d_sc(rng) * ((d_u32(rng) & 1u) ? 1.0f : -1.0f);
    if (has_bias) {
        pr.Bias.resize((size_t)E * N);
        for (auto& b : pr.Bias) b = d_bias(rng);
    }
    if (has_perm) {
        pr.Perm.resize((size_t)P);
        for (int i = 0; i < P; ++i) pr.Perm[i] = i;
        std::shuffle(pr.Perm.begin(), pr.Perm.end(), rng);
    }
    return pr;
}

uint16_t w3_u(uint16_t v, int shift) { return (uint16_t)(((v >> shift) & 0xFu) + 1u); }

// Reference unfused qwen4_moe_w3a8_dpas_tile128_bf16 (pre-refactor math & layout).
void run_tile128_ref(const W3Problem& pr, std::vector<uint16_t>& C) {
    C.assign((size_t)pr.P * pr.N, 0xDEADu);
    const int w_rows = (pr.K >> 5) * 3;
    const int n_kb = pr.K >> 6;
    for (int tile = 0; tile < pr.nt; ++tile) {
        const int e = pr.Tiles[3 * tile + 0];
        const int start = pr.Tiles[3 * tile + 1];
        const int len = pr.Tiles[3 * tile + 2];
        if (e >= pr.E) {
            for (int m = 0; m < len; ++m) {
                const int dr = pr.has_perm ? pr.Perm[start + m] : (start + m);
                for (int col = 0; col < pr.N; ++col) C[(size_t)dr * pr.N + col] = 0;
            }
            continue;
        }
        const uint32_t* W_base = pr.W.data() + (size_t)e * w_rows * pr.N;
        const uint16_t* U_base = pr.U.data() + (size_t)e * n_kb * pr.N;
        const float* D_base = pr.D.data() + (size_t)e * pr.N;
        const float* B_base = pr.has_bias ? (pr.Bias.data() + (size_t)e * pr.N) : nullptr;
        for (int col = 0; col < pr.N; ++col) {
            const float dc = D_base[col];
            const float bc = B_base ? B_base[col] : 0.0f;
            std::vector<int32_t> acc((size_t)len, 0);
            for (int kb = 0; kb < n_kb; ++kb) {
                const uint32_t* w0 = W_base + (size_t)(kb * 6) * pr.N + col;
                const uint16_t uv = U_base[(size_t)kb * pr.N + col];
                const auto b0 = unpack_x3_k32_ref(w0[0 * pr.N], w0[1 * pr.N], w0[2 * pr.N], w3_u(uv, 0), w3_u(uv, 4));
                const auto b1 = unpack_x3_k32_ref(w0[3 * pr.N], w0[4 * pr.N], w0[5 * pr.N], w3_u(uv, 8), w3_u(uv, 12));
                for (int m = 0; m < len; ++m) {
                    const int8_t* xr = pr.Xi8.data() + (size_t)(start + m) * pr.K + kb * 64;
                    acc[(size_t)m] += dot_i8_k32(xr, b0);
                    acc[(size_t)m] += dot_i8_k32(xr + 32, b1);
                }
            }
            for (int m = 0; m < len; ++m) {
                const int dr = pr.has_perm ? pr.Perm[start + m] : (start + m);
                C[(size_t)dr * pr.N + col] = f2bf(std::fma((float)acc[(size_t)m], pr.Sx[start + m] * dc, bc));
            }
        }
    }
}

// Emulates refactored qwen4_moe_w3a8_dpas_tile128_bf16 (including WG/SG map, pf_w/pf_x checks,
// single-unpack K-step, Half-1-first, paired W3_PUT_PAIR epilogue).
void run_tile128_new(const W3Problem& pr, std::vector<uint16_t>& C, bool check_prefetch) {
    C.assign((size_t)pr.P * pr.N, 0xDEADu);
    const int NS = (pr.N + 127) >> 7;
    const int w_rows = (pr.K >> 5) * 3;
    const int n_kb = pr.K >> 6;

    for (int tile = 0; tile < pr.nt; ++tile) {
        const int e = pr.Tiles[3 * tile + 0];
        const int start = pr.Tiles[3 * tile + 1];
        const int len = pr.Tiles[3 * tile + 2];

        // Prefetch coverage accounting for this tile: every active W col16 block and Xi8 row32 block.
        std::vector<int> pf_w_cnt((size_t)((pr.N + 15) / 16), 0);
        std::vector<int> pf_x_cnt((size_t)((len + 31) / 32), 0);
        std::vector<int> need_w((size_t)((pr.N + 15) / 16), 0);
        std::vector<int> need_x((size_t)((len + 31) / 32), 0);

        for (int ws = 0; ws < NS; ++ws) {
            for (int sg = 0; sg < 8; ++sg) {
                int n0, row0, hlen;
                if (len <= 64) {
                    n0 = ws * 256 + sg * 32;
                    row0 = start;
                    hlen = len;
                } else {
                    n0 = ws * 128 + (sg & 3) * 32;
                    row0 = start + (sg >> 2) * 64;
                    hlen = len - (sg >> 2) * 64;
                }
                if (n0 >= pr.N || hlen <= 0) continue;
                const int live1 = (n0 + 16 < pr.N) ? 1 : 0;
                const int rows = (hlen > 64) ? 64 : hlen;
                const bool two = (rows > 32);
                const bool pf_w = (len <= 64) || (sg < 4);
                const bool pf_x = (len <= 64) ? (sg == 0) : ((sg & 3) == 0);

                need_w[(size_t)(n0 / 16)] = 1;
                if (live1) need_w[(size_t)((n0 + 16) / 16)] = 1;
                need_x[(size_t)((row0 - start) / 32)] = 1;
                if (two) need_x[(size_t)((row0 - start + 32) / 32)] = 1;
                if (pf_w) {
                    pf_w_cnt[(size_t)(n0 / 16)] += 1;
                    if (live1) pf_w_cnt[(size_t)((n0 + 16) / 16)] += 1;
                }
                if (pf_x && ws == 0) {
                    pf_x_cnt[(size_t)((row0 - start) / 32)] += 1;
                    if (two) pf_x_cnt[(size_t)((row0 - start + 32) / 32)] += 1;
                }

                if (e >= pr.E) {
                    for (int lane = 0; lane < 16; ++lane) {
                        const int col = n0 + lane, col1 = n0 + 16 + lane;
                        for (int m = 0; m < hlen; ++m) {
                            const int dr = pr.has_perm ? pr.Perm[row0 + m] : (row0 + m);
                            if (col < pr.N) C[(size_t)dr * pr.N + col] = 0;
                            if (col1 < pr.N) C[(size_t)dr * pr.N + col1] = 0;
                        }
                    }
                    continue;
                }

                const uint32_t* W_base = pr.W.data() + (size_t)e * w_rows * pr.N;
                const uint16_t* U_base = pr.U.data() + (size_t)e * n_kb * pr.N;
                const float* D_base = pr.D.data() + (size_t)e * pr.N;
                const float* B_base = pr.has_bias ? (pr.Bias.data() + (size_t)e * pr.N) : nullptr;

                for (int lane = 0; lane < 16; ++lane) {
                    const int col = n0 + lane;
                    const int col1 = n0 + 16 + lane;
                    std::array<int32_t, 64> ac{}, ad{};
                    for (int kb = 0; kb < n_kb; ++kb) {
                        const uint16_t ux = (col < pr.N) ? U_base[(size_t)kb * pr.N + col] : 0;
                        const uint16_t uy = (col1 < pr.N) ? U_base[(size_t)kb * pr.N + col1] : 0;
                        auto ld_w = [&](int c, int r) -> uint32_t {
                            return (c < pr.N && kb * 6 + r < w_rows) ? W_base[(size_t)(kb * 6 + r) * pr.N + c] : 0u;
                        };
                        const auto b0c = unpack_x3_k32_s8_us(ld_w(col, 0), ld_w(col, 1), ld_w(col, 2), w3_u(ux, 0), w3_u(ux, 4));
                        const auto b0d = unpack_x3_k32_s8_us(ld_w(col1, 0), ld_w(col1, 1), ld_w(col1, 2), w3_u(uy, 0), w3_u(uy, 4));
                        const auto b1c = unpack_x3_k32_s8_us(ld_w(col, 3), ld_w(col, 4), ld_w(col, 5), w3_u(ux, 8), w3_u(ux, 12));
                        const auto b1d = unpack_x3_k32_s8_us(ld_w(col1, 3), ld_w(col1, 4), ld_w(col1, 5), w3_u(uy, 8), w3_u(uy, 12));
                        const int rlim = two ? 64 : 32;
                        for (int m = 0; m < rlim; ++m) {
                            if (row0 + m >= pr.P) continue;
                            const int8_t* xr = pr.Xi8.data() + (size_t)(row0 + m) * pr.K + kb * 64;
                            ac[m] += dot_i8_k32(xr, b0c);
                            ad[m] += dot_i8_k32(xr, b0d);
                            ac[m] += dot_i8_k32(xr + 32, b1c);
                            ad[m] += dot_i8_k32(xr + 32, b1d);
                        }
                    }
                    const float dc0 = (col < pr.N) ? D_base[col] : 0.0f;
                    const float bc0 = (col < pr.N && B_base) ? B_base[col] : 0.0f;
                    const float dc1 = (live1 && col1 < pr.N) ? D_base[col1] : 0.0f;
                    const float bc1 = (live1 && col1 < pr.N && B_base) ? B_base[col1] : 0.0f;

                    auto put_pair = [&](int off) {
                        if (!pr.has_perm) {
                            if (off + 8 <= rows) {
                                for (int r = 0; r < 8; ++r) {
                                    const float sx = pr.Sx[row0 + off + r];
                                    if (col < pr.N) C[(size_t)(row0 + off + r) * pr.N + col] = f2bf(std::fma((float)ac[off + r], sx * dc0, bc0));
                                    if (live1 && col1 < pr.N) C[(size_t)(row0 + off + r) * pr.N + col1] = f2bf(std::fma((float)ad[off + r], sx * dc1, bc1));
                                }
                            } else {
                                for (int r = 0; r < 8; ++r) {
                                    const int m = off + r;
                                    if (m < rows) {
                                        const float sx = pr.Sx[row0 + m];
                                        if (col < pr.N) C[(size_t)(row0 + m) * pr.N + col] = f2bf(std::fma((float)ac[m], sx * dc0, bc0));
                                        if (live1 && col1 < pr.N) C[(size_t)(row0 + m) * pr.N + col1] = f2bf(std::fma((float)ad[m], sx * dc1, bc1));
                                    }
                                }
                            }
                        } else {
                            for (int r = 0; r < 8; ++r) {
                                const int m = off + r;
                                if (m < rows) {
                                    const int dr = pr.Perm[row0 + m];
                                    const float sx = pr.Sx[row0 + m];
                                    if (col < pr.N) C[(size_t)dr * pr.N + col] = f2bf(std::fma((float)ac[m], sx * dc0, bc0));
                                    if (live1 && col1 < pr.N) C[(size_t)dr * pr.N + col1] = f2bf(std::fma((float)ad[m], sx * dc1, bc1));
                                }
                            }
                        }
                    };
                    if (two) {
                        put_pair(32);
                        if (rows > 40) put_pair(40);
                        if (rows > 48) put_pair(48);
                        if (rows > 56) put_pair(56);
                    }
                    put_pair(0);
                    if (rows > 8) put_pair(8);
                    if (rows > 16) put_pair(16);
                    if (rows > 24) put_pair(24);
                }
            }
        }

        if (check_prefetch) {
            bool ok_w = true, ok_x = true;
            for (size_t i = 0; i < need_w.size(); ++i)
                if (pf_w_cnt[i] != need_w[i]) ok_w = false;
            for (size_t i = 0; i < need_x.size(); ++i)
                if (pf_x_cnt[i] != need_x[i]) ok_x = false;
            check(ok_w && ok_x, "tile128 prefetch exact-once coverage N=" + std::to_string(pr.N) + " len=" + std::to_string(len));
        }
    }
}

// Reference unfused qwen4_moe_silu_actq8_had128 (Perm = 0, sorted intermediate).
void run_silu_actq8_ref(const std::vector<uint16_t>& ExpGU, const std::vector<int8_t>& Signs,
                        int P, int I, std::vector<int8_t>& OutXi8, std::vector<float>& OutSx) {
    OutXi8.assign((size_t)P * I, 0);
    OutSx.assign((size_t)P, 0.0f);
    const int n_sg = I >> 7;
    for (int idx = 0; idx < P; ++idx) {
        const uint16_t* g_row = ExpGU.data() + (size_t)idx * (2 * I);
        const uint16_t* u_row = g_row + I;
        std::vector<std::array<std::array<float, 8>, 16>> blocks((size_t)n_sg);
        std::vector<float> slm_max((size_t)n_sg, 0.0f);
        for (int sg = 0; sg < n_sg; ++sg) {
            const int base = sg << 7;
            auto& v = blocks[(size_t)sg];
            float lmax = 0.0f;
            for (int lane = 0; lane < 16; ++lane) {
                for (int j = 0; j < 8; ++j) {
                    const int col = base + j * 16 + lane;
                    const float g = bf2f(g_row[col]);
                    const float u = bf2f(u_row[col]);
                    const float act = (g / (1.0f + std::exp(-g))) * u;
                    const uint16_t bf = silu_bf16_round(act);
                    v[lane][j] = bf2f(bf) * (float)Signs[col];
                }
            }
            fwht128_sg16(v);
            for (int lane = 0; lane < 16; ++lane)
                for (int j = 0; j < 8; ++j) lmax = std::fmax(lmax, std::fabs(v[lane][j]));
            slm_max[(size_t)sg] = lmax;
        }
        float amax = 0.0f;
        for (int sg = 0; sg < n_sg; ++sg) amax = std::fmax(amax, slm_max[(size_t)sg]);
        amax = std::fmax(amax, 1e-12f);
        OutSx[(size_t)idx] = amax / 127.0f;
        const float inv_s = 127.0f / amax;
        for (int sg = 0; sg < n_sg; ++sg) {
            const int base = sg << 7;
            const auto& v = blocks[(size_t)sg];
            for (int lane = 0; lane < 16; ++lane) {
                for (int j = 0; j < 8; ++j) {
                    const float c = std::clamp(v[lane][j] * inv_s, -127.0f, 127.0f);
                    OutXi8[(size_t)idx * I + base + j * 16 + lane] = (int8_t)(int)std::rint(c);
                }
            }
        }
    }
}

// Emulates qwen4_moe_w3a8_gu_silu_had128_actq8_i512 (Local=512, 32 SGs, 1 pass, act_slm[32][512]).
void run_fused_w3_i512(const W3Problem& pr, const std::vector<int8_t>& Signs,
                       std::vector<int8_t>& OutXi8, std::vector<float>& OutSx) {
    OutXi8.assign((size_t)pr.P * 512, 0x5A);
    OutSx.assign((size_t)pr.P, -999.0f);
    const int w_rows = (pr.K >> 5) * 3;
    const int n_kb = pr.K >> 6;
    constexpr int I = 512;
    constexpr int nst = 1024;

    for (int wg = 0; wg < pr.nt * 2; ++wg) {
        const int tile = wg >> 1;
        const int r_sub = wg & 1;
        const int e = pr.Tiles[3 * tile + 0];
        const int start = pr.Tiles[3 * tile + 1];
        const int len = pr.Tiles[3 * tile + 2];
        const int r_off = r_sub * 64;
        const int vr = std::min(len - r_off, 64);
        if (vr <= 0) continue;
        const int row0 = start + r_off;

        if (e >= pr.E) {
            for (int sg = 0; sg < 32; ++sg) {
                const int rw = sg >> 2;
                const int hb = sg & 3;
                const int hbase = hb << 7;
                for (int rr = 0; rr < 8; ++rr) {
                    const int r = rw * 8 + rr;
                    if (r < vr) {
                        for (int c = 0; c < 128; ++c) OutXi8[(size_t)(row0 + r) * I + hbase + c] = 0;
                        if (hb == 0) OutSx[row0 + r] = 1e-12f / 127.0f;
                    }
                }
            }
            continue;
        }

        const uint32_t* W_base = pr.W.data() + (size_t)e * w_rows * nst;
        const uint16_t* U_base = pr.U.data() + (size_t)e * n_kb * nst;
        const float* D_base = pr.D.data() + (size_t)e * nst;
        const float* B_base = pr.has_bias ? (pr.Bias.data() + (size_t)e * nst) : nullptr;
        const bool two = (vr > 32);
        const int nr0 = std::min(vr, 32);

        std::vector<std::array<int32_t, 64>> p(I), q(I);
        for (int sg = 0; sg < 32; ++sg) {
            const int n_g = sg * 16;
            const int n_u = I + n_g;
            for (int lane = 0; lane < 16; ++lane) {
                const int cg = n_g + lane, cu = n_u + lane;
                for (int kb = 0; kb < n_kb; ++kb) {
                    const uint16_t ug = U_base[(size_t)kb * nst + cg];
                    const uint16_t uu = U_base[(size_t)kb * nst + cu];
                    auto ldw = [&](int c, int r) { return W_base[(size_t)(kb * 6 + r) * nst + c]; };
                    const auto bg0 = unpack_x3_k32_s8_us(ldw(cg, 0), ldw(cg, 1), ldw(cg, 2), w3_u(ug, 0), w3_u(ug, 4));
                    const auto bu0 = unpack_x3_k32_s8_us(ldw(cu, 0), ldw(cu, 1), ldw(cu, 2), w3_u(uu, 0), w3_u(uu, 4));
                    const auto bg1 = unpack_x3_k32_s8_us(ldw(cg, 3), ldw(cg, 4), ldw(cg, 5), w3_u(ug, 8), w3_u(ug, 12));
                    const auto bu1 = unpack_x3_k32_s8_us(ldw(cu, 3), ldw(cu, 4), ldw(cu, 5), w3_u(uu, 8), w3_u(uu, 12));
                    for (int m = 0; m < vr; ++m) {
                        const int8_t* xr = pr.Xi8.data() + (size_t)(row0 + m) * pr.K + kb * 64;
                        p[cg][m] += dot_i8_k32(xr, bg0) + dot_i8_k32(xr + 32, bg1);
                        q[cg][m] += dot_i8_k32(xr, bu0) + dot_i8_k32(xr + 32, bu1);
                    }
                }
            }
        }

        std::array<std::array<uint16_t, I>, 32> act_slm{};
        std::array<std::array<float, 4>, 32> slm_max{};

        auto run_half = [&](int rbase, int ch_vr) {
            for (int cg = 0; cg < I; ++cg) {
                const int cu = I + cg;
                const float dg = D_base[cg], du = D_base[cu];
                const float bg = B_base ? B_base[cg] : 0.0f;
                const float bu = B_base ? B_base[cu] : 0.0f;
                for (int m = 0; m < ch_vr; ++m) {
                    const float sx = pr.Sx[row0 + rbase + m];
                    const float gv = bf2f(f2bf(std::fma((float)p[cg][rbase + m], sx * dg, bg)));
                    const float uv = bf2f(f2bf(std::fma((float)q[cg][rbase + m], sx * du, bu)));
                    act_slm[m][cg] = silu_bf16_round((gv / (1.0f + std::exp(-gv))) * uv);
                }
            }
            // barrier
            std::array<std::array<std::array<std::array<float, 8>, 16>, 4>, 32> v_sg{};
            for (int sg = 0; sg < 32; ++sg) {
                const int rw = sg >> 2;
                const int hb = sg & 3;
                const int hbase = hb << 7;
                for (int ri = 0; ri < 4; ++ri) {
                    const int rm = rw * 4 + ri;
                    if (rm >= ch_vr) continue;
                    auto& v = v_sg[sg][ri];
                    for (int lane = 0; lane < 16; ++lane)
                        for (int j = 0; j < 8; ++j)
                            v[lane][j] = bf2f(act_slm[rm][hbase + j * 16 + lane]) * (float)Signs[hbase + j * 16 + lane];
                    fwht128_sg16(v);
                    float lm = 0.0f;
                    for (int lane = 0; lane < 16; ++lane)
                        for (int j = 0; j < 8; ++j) lm = std::fmax(lm, std::fabs(v[lane][j]));
                    slm_max[rm][hb] = lm;
                }
            }
            // barrier
            for (int sg = 0; sg < 32; ++sg) {
                const int rw = sg >> 2;
                const int hb = sg & 3;
                const int hbase = hb << 7;
                for (int ri = 0; ri < 4; ++ri) {
                    const int rm = rw * 4 + ri;
                    if (rm >= ch_vr) continue;
                    const float amax = std::fmax(
                        std::fmax(std::fmax(slm_max[rm][0], slm_max[rm][1]), std::fmax(slm_max[rm][2], slm_max[rm][3])),
                        1e-12f);
                    if (hb == 0) OutSx[row0 + rbase + rm] = amax / 127.0f;
                    const float inv_s = 127.0f / amax;
                    const auto& v = v_sg[sg][ri];
                    for (int lane = 0; lane < 16; ++lane)
                        for (int j = 0; j < 8; ++j)
                            OutXi8[(size_t)(row0 + rbase + rm) * I + hbase + j * 16 + lane] =
                                (int8_t)(int)std::rint(std::clamp(v[lane][j] * inv_s, -127.0f, 127.0f));
                }
            }
        };

        if (two) run_half(32, vr - 32);
        run_half(0, nr0);
    }
}

// Emulates qwen4_moe_w3a8_gu_silu_had128_actq8_i640 (Local=320, 20 SGs, 2 passes x 320 cols,
// slm_p1[64][320] + slm_p2[32][320] + slm_max[32][5], split hb==2 read, 16-row sub-batches).
void run_fused_w3_i640(const W3Problem& pr, const std::vector<int8_t>& Signs,
                       std::vector<int8_t>& OutXi8, std::vector<float>& OutSx) {
    OutXi8.assign((size_t)pr.P * 640, 0x5A);
    OutSx.assign((size_t)pr.P, -999.0f);
    const int w_rows = (pr.K >> 5) * 3;
    const int n_kb = pr.K >> 6;
    constexpr int I = 640;
    constexpr int nst = 1280;

    for (int wg = 0; wg < pr.nt * 2; ++wg) {
        const int tile = wg >> 1;
        const int r_sub = wg & 1;
        const int e = pr.Tiles[3 * tile + 0];
        const int start = pr.Tiles[3 * tile + 1];
        const int len = pr.Tiles[3 * tile + 2];
        const int r_off = r_sub * 64;
        const int vr = std::min(len - r_off, 64);
        if (vr <= 0) continue;
        const int row0 = start + r_off;

        if (e >= pr.E) {
            for (int sg = 0; sg < 20; ++sg) {
                const int rw = sg / 5;
                const int hb = sg - rw * 5;
                const int hbase = hb << 7;
                for (int rr = 0; rr < 16; ++rr) {
                    const int r = rw * 16 + rr;
                    if (r < vr) {
                        for (int c = 0; c < 128; ++c) OutXi8[(size_t)(row0 + r) * I + hbase + c] = 0;
                        if (hb == 0) OutSx[row0 + r] = 1e-12f / 127.0f;
                    }
                }
            }
            continue;
        }

        const uint32_t* W_base = pr.W.data() + (size_t)e * w_rows * nst;
        const uint16_t* U_base = pr.U.data() + (size_t)e * n_kb * nst;
        const float* D_base = pr.D.data() + (size_t)e * nst;
        const float* B_base = pr.has_bias ? (pr.Bias.data() + (size_t)e * nst) : nullptr;
        const bool two = (vr > 32);
        const int nr0 = std::min(vr, 32);

        std::array<std::array<uint16_t, 320>, 64> slm_p1{};
        std::array<std::array<uint16_t, 320>, 32> slm_p2{};
        std::array<std::array<float, 5>, 32> slm_max{};

        auto run_pass_gemm = [&](int col_base, std::vector<std::array<int32_t, 64>>& p,
                                 std::vector<std::array<int32_t, 64>>& q) {
            p.assign(320, {});
            q.assign(320, {});
            for (int sg = 0; sg < 20; ++sg) {
                const int n_g = col_base + sg * 16;
                const int n_u = I + n_g;
                for (int lane = 0; lane < 16; ++lane) {
                    const int c_loc = sg * 16 + lane;
                    const int cg = n_g + lane, cu = n_u + lane;
                    for (int kb = 0; kb < n_kb; ++kb) {
                        const uint16_t ug = U_base[(size_t)kb * nst + cg];
                        const uint16_t uu = U_base[(size_t)kb * nst + cu];
                        auto ldw = [&](int c, int r) { return W_base[(size_t)(kb * 6 + r) * nst + c]; };
                        const auto bg0 = unpack_x3_k32_s8_us(ldw(cg, 0), ldw(cg, 1), ldw(cg, 2), w3_u(ug, 0), w3_u(ug, 4));
                        const auto bu0 = unpack_x3_k32_s8_us(ldw(cu, 0), ldw(cu, 1), ldw(cu, 2), w3_u(uu, 0), w3_u(uu, 4));
                        const auto bg1 = unpack_x3_k32_s8_us(ldw(cg, 3), ldw(cg, 4), ldw(cg, 5), w3_u(ug, 8), w3_u(ug, 12));
                        const auto bu1 = unpack_x3_k32_s8_us(ldw(cu, 3), ldw(cu, 4), ldw(cu, 5), w3_u(uu, 8), w3_u(uu, 12));
                        for (int m = 0; m < vr; ++m) {
                            const int8_t* xr = pr.Xi8.data() + (size_t)(row0 + m) * pr.K + kb * 64;
                            p[c_loc][m] += dot_i8_k32(xr, bg0) + dot_i8_k32(xr + 32, bg1);
                            q[c_loc][m] += dot_i8_k32(xr, bu0) + dot_i8_k32(xr + 32, bu1);
                        }
                    }
                }
            }
        };

        // Pass 1: cols 0..319 -> slm_p1[0..vr-1][0..319]
        {
            std::vector<std::array<int32_t, 64>> p, q;
            run_pass_gemm(0, p, q);
            for (int c_loc = 0; c_loc < 320; ++c_loc) {
                const int cg = c_loc, cu = I + cg;
                const float dg = D_base[cg], du = D_base[cu];
                const float bg = B_base ? B_base[cg] : 0.0f;
                const float bu = B_base ? B_base[cu] : 0.0f;
                for (int m = 0; m < vr; ++m) {
                    const float sx = pr.Sx[row0 + m];
                    const float gv = bf2f(f2bf(std::fma((float)p[c_loc][m], sx * dg, bg)));
                    const float uv = bf2f(f2bf(std::fma((float)q[c_loc][m], sx * du, bu)));
                    slm_p1[m][c_loc] = silu_bf16_round((gv / (1.0f + std::exp(-gv))) * uv);
                }
            }
        }

        // Pass 2: cols 320..639 -> slm_p2 -> FWHT-128 + INT8 actq8 (Half 1 first, then Half 0)
        {
            std::vector<std::array<int32_t, 64>> p, q;
            run_pass_gemm(320, p, q);

            auto run_sb = [&](int rbase, int ch_vr, int sb_off) {
                std::array<std::array<std::array<std::array<float, 8>, 16>, 4>, 20> v_sg{};
                for (int sg = 0; sg < 20; ++sg) {
                    const int rw = sg / 5;
                    const int hb = sg - rw * 5;
                    const int hbase = hb << 7;
                    const int r0_h = sb_off + rw * 4;
                    for (int ri = 0; ri < 4; ++ri) {
                        const int rm = r0_h + ri;
                        if (rm >= ch_vr) continue;
                        const int p1r = rbase + rm;
                        auto& v = v_sg[sg][ri];
                        for (int lane = 0; lane < 16; ++lane) {
                            if (hb < 2) {
                                for (int j = 0; j < 8; ++j)
                                    v[lane][j] = bf2f(slm_p1[p1r][hbase + j * 16 + lane]) * (float)Signs[hbase + j * 16 + lane];
                            } else if (hb == 2) {
                                for (int j = 0; j < 4; ++j)
                                    v[lane][j] = bf2f(slm_p1[p1r][256 + j * 16 + lane]) * (float)Signs[hbase + j * 16 + lane];
                                for (int j = 0; j < 4; ++j)
                                    v[lane][j + 4] = bf2f(slm_p2[rm][j * 16 + lane]) * (float)Signs[hbase + (j + 4) * 16 + lane];
                            } else {
                                const int p2b = hbase - 320;
                                for (int j = 0; j < 8; ++j)
                                    v[lane][j] = bf2f(slm_p2[rm][p2b + j * 16 + lane]) * (float)Signs[hbase + j * 16 + lane];
                            }
                        }
                        fwht128_sg16(v);
                        float lm = 0.0f;
                        for (int lane = 0; lane < 16; ++lane)
                            for (int j = 0; j < 8; ++j) lm = std::fmax(lm, std::fabs(v[lane][j]));
                        slm_max[rm][hb] = lm;
                    }
                }
                // barrier
                for (int sg = 0; sg < 20; ++sg) {
                    const int rw = sg / 5;
                    const int hb = sg - rw * 5;
                    const int hbase = hb << 7;
                    const int r0_h = sb_off + rw * 4;
                    for (int ri = 0; ri < 4; ++ri) {
                        const int rm = r0_h + ri;
                        if (rm >= ch_vr) continue;
                        const float amax = std::fmax(
                            std::fmax(std::fmax(slm_max[rm][0], slm_max[rm][1]), std::fmax(slm_max[rm][2], slm_max[rm][3])),
                            std::fmax(slm_max[rm][4], 1e-12f));
                        if (hb == 0) OutSx[row0 + rbase + rm] = amax / 127.0f;
                        const float inv_s = 127.0f / amax;
                        const auto& v = v_sg[sg][ri];
                        for (int lane = 0; lane < 16; ++lane)
                            for (int j = 0; j < 8; ++j)
                                OutXi8[(size_t)(row0 + rbase + rm) * I + hbase + j * 16 + lane] =
                                    (int8_t)(int)std::rint(std::clamp(v[lane][j] * inv_s, -127.0f, 127.0f));
                    }
                }
            };

            auto store_p2 = [&](int rbase, int ch_vr) {
                for (int c_loc = 0; c_loc < 320; ++c_loc) {
                    const int cg = 320 + c_loc, cu = I + cg;
                    const float dg = D_base[cg], du = D_base[cu];
                    const float bg = B_base ? B_base[cg] : 0.0f;
                    const float bu = B_base ? B_base[cu] : 0.0f;
                    for (int m = 0; m < ch_vr; ++m) {
                        const float sx = pr.Sx[row0 + rbase + m];
                        const float gv = bf2f(f2bf(std::fma((float)p[c_loc][rbase + m], sx * dg, bg)));
                        const float uv = bf2f(f2bf(std::fma((float)q[c_loc][rbase + m], sx * du, bu)));
                        slm_p2[m][c_loc] = silu_bf16_round((gv / (1.0f + std::exp(-gv))) * uv);
                    }
                }
            };

            if (two) {
                const int nr1 = vr - 32;
                store_p2(32, nr1);
                run_sb(32, nr1, 0);
                if (nr1 > 16) run_sb(32, nr1, 16);
            }
            store_p2(0, nr0);
            run_sb(0, nr0, 0);
            if (nr0 > 16) run_sb(0, nr0, 16);
        }
    }
}

bool floats_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) return false;
    }
    return true;
}

}  // namespace

int main() {
    std::mt19937 rng(0x5A3F19C2u);

    // 1. qwen4_moe_w3a8_dpas_tile128_bf16 bit-exactness + prefetch exact-once coverage.
    {
        const int lens[] = {1, 7, 8, 9, 31, 32, 33, 40, 63, 64, 65, 72, 95, 96, 97, 127, 128};
        const int Ns[] = {17, 31, 47, 128, 130, 260, 640};
        for (int N : Ns) {
            for (int perm = 0; perm < 2; ++perm) {
                for (int bias = 0; bias < 2; ++bias) {
                    std::vector<std::array<int, 2>> tiles;
                    int idx = 0;
                    for (int len : lens) {
                        const int e = (idx % 5 == 4) ? 4 : (idx % 4);  // includes e == E sentinel
                        tiles.push_back({e, len});
                        ++idx;
                    }
                    const W3Problem pr = make_problem(rng, 4, N, 128, tiles, bias != 0, perm != 0);
                    std::vector<uint16_t> c_ref, c_new;
                    run_tile128_ref(pr, c_ref);
                    run_tile128_new(pr, c_new, /*check_prefetch=*/(perm == 0 && bias == 0));
                    check(c_ref == c_new,
                          "tile128 bit-exact N=" + std::to_string(N) + " perm=" + std::to_string(perm) +
                              " bias=" + std::to_string(bias));
                }
            }
        }
    }

    // 2. Fused qwen4_moe_w3a8_gu_silu_had128_actq8_i512 & _i640 vs unfused tile128 + silu_actq8_had128.
    {
        const int lens[] = {1, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 80, 96, 111, 112, 113, 127, 128};
        for (int I : {512, 640}) {
            std::vector<int8_t> signs((size_t)I);
            for (int i = 0; i < I; ++i) signs[(size_t)i] = (rng() & 1u) ? int8_t{1} : int8_t{-1};
            for (int K : {128, 256}) {
                for (int bias = 0; bias < 2; ++bias) {
                    std::vector<std::array<int, 2>> tiles;
                    int idx = 0;
                    for (int len : lens) {
                        const int e = (idx % 6 == 5) ? 3 : (idx % 3);  // includes e == E sentinel
                        tiles.push_back({e, len});
                        ++idx;
                    }
                    const W3Problem pr = make_problem(rng, 3, 2 * I, K, tiles, bias != 0, /*has_perm=*/false);

                    // Unfused reference: tile128_bf16 -> silu_actq8_had128.
                    std::vector<uint16_t> exp_gu;
                    run_tile128_ref(pr, exp_gu);
                    std::vector<int8_t> xi8_ref;
                    std::vector<float> sx_ref;
                    run_silu_actq8_ref(exp_gu, signs, pr.P, I, xi8_ref, sx_ref);

                    // Fused kernel emulation.
                    std::vector<int8_t> xi8_fused;
                    std::vector<float> sx_fused;
                    if (I == 512) {
                        run_fused_w3_i512(pr, signs, xi8_fused, sx_fused);
                    } else {
                        run_fused_w3_i640(pr, signs, xi8_fused, sx_fused);
                    }

                    const std::string tag = "fused_w3_i" + std::to_string(I) + " K=" + std::to_string(K) +
                                            " bias=" + std::to_string(bias);
                    check(xi8_ref == xi8_fused, tag + " OutXi8 bit-exact");
                    check(floats_bit_equal(sx_ref, sx_fused), tag + " OutSx bit-exact");
                }
            }
        }
    }

    if (g_fail) {
        std::printf("FAILED: %d passed, %d failed\n", g_pass, g_fail);
        return 1;
    }
    std::printf("PASS: %d/%d Wave 5A/5B XeBit3 MoE tile128 + fused GU checks bit-exact\n", g_pass, g_pass);
    return 0;
}
