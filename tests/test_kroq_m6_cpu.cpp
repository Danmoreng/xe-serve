// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// CPU Software Model, Tile-Decoder Bijection & C++ Route/Rollback Verification for Wave 2 Lane B (Moonshot M6):
//   NOTE: This suite is compiled with XE_SAFETENSORS_CPU_ONLY and does NOT execute OpenCL GPU kernels.
//         Actual GPU kernel parity and hardware dual-sentinel OOB proofs are run in tests/bench_kroq_m6_gpu.cpp
//         and tests/xe_exact_parity_harness.py.
//   1. CPU model: VerifyXmxM2_16 natural-lane tile decoder bijection (k4/k3/k2) & M={1,2,3,5,7,8,13,16} model bounds
//   2. CPU model: Quad-matrix M=1 interleaved split-K schedule (my_k0=ks_wg*4, ks_step=4*k_splits, sg_k tree reduce)
//   3. C++ repack + CPU model: xefitq_v4_moe_repack_w2d_inplace bijection + M=1 MoE prerot/shared-fold schedule
//   4. CPU model: Pillar 3B 16-row-chunked verify_m16_gusu schedule (t512/t256, nr={1,2,3,5,7,8,13,16,20})
//   5. C++ routing: select_xefitq_v4_route default-ON M6 verify routes & XE_KROQ_NO_FUSE=1 rollback

#include "prefill_precision.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_format.hpp"
#include "xefitq_v4_moe_dispatch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

uint64_t rng_next(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

float rng_f32(uint64_t& s, float scale = 1.0f) {
    const int32_t v = static_cast<int32_t>(rng_next(s) % 2001u) - 1000;
    return static_cast<float>(v) * (0.001f * scale);
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

constexpr float kSw3600F32 = 1.0f / 64.0f;
constexpr float kFold3Alpha = 6.701884746551514f;
constexpr float kInvSqrt16 = 0.25f;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr uint16_t kSentRef = 0xDEADu;
constexpr uint16_t kSentGot = 0xBABEu;
constexpr uint8_t kSentByteRef = 0xDEu;
constexpr uint8_t kSentByteGot = 0xBAu;
constexpr float kSentF32Ref = -12345.5f;
constexpr float kSentF32Got = 54321.25f;

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

// Exact OpenCL v4_fwht16_lane + v4_h8_row / xm_fwht128_sg16 butterfly order.
void fwht16_inplace(float* x) {
    for (int d : {1, 2, 4, 8}) {
        for (int i = 0; i < 16; ++i) {
            if ((i & d) == 0) {
                const float a = x[i], b = x[i ^ d];
                x[i] = a + b;
                x[i ^ d] = a - b;
            }
        }
    }
}

void fwht128_inplace(float* x) {
    for (int g = 0; g < 8; ++g) fwht16_inplace(x + g * 16);
    for (int lane = 0; lane < 16; ++lane) {
        const float y0 = x[0 * 16 + lane] + x[1 * 16 + lane];
        const float y1 = x[0 * 16 + lane] - x[1 * 16 + lane];
        const float y2 = x[2 * 16 + lane] + x[3 * 16 + lane];
        const float y3 = x[2 * 16 + lane] - x[3 * 16 + lane];
        const float y4 = x[4 * 16 + lane] + x[5 * 16 + lane];
        const float y5 = x[4 * 16 + lane] - x[5 * 16 + lane];
        const float y6 = x[6 * 16 + lane] + x[7 * 16 + lane];
        const float y7 = x[6 * 16 + lane] - x[7 * 16 + lane];
        const float z0 = y0 + y2, z2 = y0 - y2;
        const float z1 = y1 + y3, z3 = y1 - y3;
        const float z4 = y4 + y6, z6 = y4 - y6;
        const float z5 = y5 + y7, z7 = y5 - y7;
        x[0 * 16 + lane] = (z0 + z4) * kInvSqrt128;
        x[1 * 16 + lane] = (z1 + z5) * kInvSqrt128;
        x[2 * 16 + lane] = (z2 + z6) * kInvSqrt128;
        x[3 * 16 + lane] = (z3 + z7) * kInvSqrt128;
        x[4 * 16 + lane] = (z0 - z4) * kInvSqrt128;
        x[5 * 16 + lane] = (z1 - z5) * kInvSqrt128;
        x[6 * 16 + lane] = (z2 - z6) * kInvSqrt128;
        x[7 * 16 + lane] = (z3 - z7) * kInvSqrt128;
    }
}

void fwht128_unscaled_rows(float* x) {
    for (int g = 0; g < 8; ++g) fwht16_inplace(x + g * 16);
    for (int lane = 0; lane < 16; ++lane) {
        const float y0 = x[0 * 16 + lane] + x[1 * 16 + lane];
        const float y1 = x[0 * 16 + lane] - x[1 * 16 + lane];
        const float y2 = x[2 * 16 + lane] + x[3 * 16 + lane];
        const float y3 = x[2 * 16 + lane] - x[3 * 16 + lane];
        const float y4 = x[4 * 16 + lane] + x[5 * 16 + lane];
        const float y5 = x[4 * 16 + lane] - x[5 * 16 + lane];
        const float y6 = x[6 * 16 + lane] + x[7 * 16 + lane];
        const float y7 = x[6 * 16 + lane] - x[7 * 16 + lane];
        const float z0 = y0 + y2, z2 = y0 - y2;
        const float z1 = y1 + y3, z3 = y1 - y3;
        const float z4 = y4 + y6, z6 = y4 - y6;
        const float z5 = y5 + y7, z7 = y5 - y7;
        x[0 * 16 + lane] = (z0 + z4);
        x[1 * 16 + lane] = (z1 + z5);
        x[2 * 16 + lane] = (z2 + z6);
        x[3 * 16 + lane] = (z3 + z7);
        x[4 * 16 + lane] = (z0 - z4);
        x[5 * 16 + lane] = (z1 - z5);
        x[6 * 16 + lane] = (z2 - z6);
        x[7 * 16 + lane] = (z3 - z7);
    }
}

// Canonical perm_a mapping: flat index t in [0..255] -> (k_row, n_col) inside 16x16 tile.
void perm_a_coords(int t, int& out_k, int& out_n) noexcept {
    const int grp = t >> 3;
    const int sub = t & 7;
    const int r0 = (grp & 3) * 2;
    const int c0 = grp >> 2;
    static constexpr int kRowOff[4] = {0, 1, 8, 9};
    out_k = r0 + kRowOff[sub & 3];
    out_n = c0 + ((sub >> 2) * 8);
}

// Reference canonical 16x16 tile decoder using normative xefitq_v4_unpack_tile_n16 + perm_a.
void decode_tile_i8_ref(const uint16_t* tw, int k_bits, int8_t out[16][16]) {
    const uint32_t n16 = static_cast<uint32_t>(k_bits * 16);
    std::array<int8_t, 256> flat{};
    const bool ok = xefitq_v4_unpack_tile_n16(
        std::span<const uint16_t>{tw, n16}, 16, n16, false,
        {}, {}, {}, std::span<int8_t>{flat});
    check(ok, "xefitq_v4_unpack_tile_n16 i8");
    for (int t = 0; t < 256; ++t) {
        int k = 0, n = 0;
        perm_a_coords(t, k, n);
        out[k][n] = flat[static_cast<size_t>(t)];
    }
}

// Exact bit-faithful C++ translation of kernels/xefitq_v4_decode.cl:
//   v4_tile16_i8_k4_nat, v4_tile16_i8_k3_nat, v4_tile16_i8_k2 + v4_rotl4_lane_f32!
void decode_tile_i8_nat(const uint16_t* tw_u16, int k_bits, int8_t out[16][16]) {
    const uint32_t* tw = reinterpret_cast<const uint32_t*>(tw_u16);
    auto q4_i8 = [](uint16_t s0, uint16_t s1, uint16_t s2, uint16_t s3, int8_t dst[4]) {
        dst[0] = xefitq_v4_eval_3600_i8(s0, 16);
        dst[1] = xefitq_v4_eval_3600_i8(s1, 16);
        dst[2] = xefitq_v4_eval_3600_i8(s2, 16);
        dst[3] = xefitq_v4_eval_3600_i8(s3, 16);
    };
    auto unpack_dpas_lane = [&](int col, const int8_t q0[4], const int8_t q1[4],
                                const int8_t q2[4], const int8_t q3[4]) {
        // DPAS B layout for 16 K-rows: q0=(k=0,1,2,3), q1=(k=4,5,6,7), q2=(k=8,9,10,11), q3=(k=12,13,14,15).
        for (int j = 0; j < 4; ++j) {
            out[0 + j][col] = q0[j];
            out[4 + j][col] = q1[j];
            out[8 + j][col] = q2[j];
            out[12 + j][col] = q3[j];
        }
    };

    if (k_bits == 4) {
        // Exact mirror of v4_tile16_i8_k4_nat (lines 3365-3388 of kernels/xefitq_v4_decode.cl).
        uint32_t raw_x[16], raw_y[16], ry_o[16];
        for (int lane = 0; lane < 16; ++lane) {
            const int idx = ((lane & 7) << 1) | (lane >> 3);
            raw_x[lane] = tw[2 * idx + 0];
            raw_y[lane] = tw[2 * idx + 1];
        }
        for (int lane = 0; lane < 16; ++lane) {
            const int ch = lane >> 3;
            ry_o[lane] = (ch == 0) ? raw_y[lane ^ 8] : raw_y[lane];
        }
        for (int lane = 0; lane < 16; ++lane) {
            const int ch = lane >> 3;
            const uint32_t px = raw_x[lane ^ 8];
            const uint32_t py = raw_y[lane ^ 8];
            // intel_sub_group_shuffle_up(ry_o, ry_o, 1u): lane==0 gets ry_o[15], lane>0 gets ry_o[lane-1].
            const uint32_t prev_ry = (lane == 0) ? ry_o[15] : ry_o[lane - 1];
            const uint16_t hx0 = static_cast<uint16_t>(raw_x[lane] & 0xFFFFu);
            const uint16_t hx1 = static_cast<uint16_t>(raw_x[lane] >> 16);
            const uint16_t hy0 = static_cast<uint16_t>(raw_y[lane] & 0xFFFFu);
            const uint16_t hy1 = static_cast<uint16_t>(raw_y[lane] >> 16);
            const uint16_t hpx0 = static_cast<uint16_t>(px & 0xFFFFu);
            const uint16_t hpx1 = static_cast<uint16_t>(px >> 16);
            const uint16_t hpy0 = static_cast<uint16_t>(py & 0xFFFFu);
            const uint16_t hpy1 = static_cast<uint16_t>(py >> 16);
            const uint16_t hpr1 = static_cast<uint16_t>(prev_ry >> 16);
            const uint32_t v0_e = static_cast<uint32_t>((ch == 0) ? hx0 : hpx1) | (static_cast<uint32_t>((ch == 0) ? hpr1 : hpx0) << 16);
            const uint32_t v1_e = static_cast<uint32_t>((ch == 0) ? hy0 : hpy1) | (static_cast<uint32_t>((ch == 0) ? hx1 : hpy0) << 16);
            const uint32_t v0_o = static_cast<uint32_t>((ch == 0) ? hpx0 : hx1) | (static_cast<uint32_t>((ch == 0) ? hy1 : hx0) << 16);
            const uint32_t v1_o = static_cast<uint32_t>((ch == 0) ? hpy0 : hy1) | (static_cast<uint32_t>((ch == 0) ? hpx1 : hy0) << 16);
            int8_t q0[4], q1[4], q2[4], q3[4];
            q4_i8(v0_e >> 12, v0_e >> 8, v1_e >> 12, v1_e >> 8, q0);
            q4_i8(v0_o >> 12, v0_o >> 8, v1_o >> 12, v1_o >> 8, q1);
            q4_i8(v0_e >> 4, v0_e >> 0, v1_e >> 4, v1_e >> 0, q2);
            q4_i8(v0_o >> 4, v0_o >> 0, v1_o >> 4, v1_o >> 0, q3);
            unpack_dpas_lane(lane, q0, q1, q2, q3);
        }
    } else if (k_bits == 3) {
        // Exact mirror of v4_tile16_i8_k3_nat (lines 3391-3426 of kernels/xefitq_v4_decode.cl).
        uint32_t r0[16], r1[16], u2_o_arr[16];
        for (int lane = 0; lane < 16; ++lane) {
            const int base = (lane & 7) * 3 + (lane >> 3);
            r0[lane] = tw[base];
            r1[lane] = tw[base + 1];
        }
        for (int lane = 0; lane < 16; ++lane) {
            const int ch = lane >> 3;
            const uint32_t p1 = r1[lane ^ 8];
            const uint32_t t2 = (ch == 0) ? p1 : r1[lane];
            u2_o_arr[lane] = t2 >> 16;
        }
        for (int lane = 0; lane < 16; ++lane) {
            const int ch = lane >> 3;
            const uint32_t p0 = r0[lane ^ 8];
            const uint32_t p1 = r1[lane ^ 8];
            const uint32_t t0 = (ch == 0) ? r0[lane] : p0;
            const uint32_t t1 = (ch == 0) ? r1[lane] : r0[lane];
            const uint32_t t2 = (ch == 0) ? p1 : r1[lane];
            const uint32_t u2_o = t2 >> 16;
            const uint32_t prev_e = (lane == 0) ? u2_o_arr[15] : u2_o_arr[lane - 1];
            const uint32_t u0_e = t0 & 0xFFFFu, u1_e = t0 >> 16;
            const uint32_t u2_e = t1 & 0xFFFFu, u0_o = t1 >> 16;
            const uint32_t u1_o = t2 & 0xFFFFu;
            const uint32_t hi_e = (prev_e << 16) | u0_e;
            const uint32_t lo_e = (u1_e << 16) | u2_e;
            const uint32_t a_e = (ch == 0) ? hi_e : ((hi_e << 12) | (lo_e >> 20));
            const uint32_t b_e = (ch == 0) ? ((hi_e << 20) | (lo_e >> 12)) : lo_e;
            const uint32_t hi_o = (u2_e << 16) | u0_o;
            const uint32_t lo_o = (u1_o << 16) | u2_o;
            const uint32_t a_o = (ch == 0) ? hi_o : ((hi_o << 12) | (lo_o >> 20));
            const uint32_t b_o = (ch == 0) ? ((hi_o << 20) | (lo_o >> 12)) : lo_o;
            int8_t q0[4], q1[4], q2[4], q3[4];
            q4_i8(a_e >> 13, a_e >> 10, b_e >> 9, b_e >> 6, q0);
            q4_i8(a_o >> 13, a_o >> 10, b_o >> 9, b_o >> 6, q1);
            q4_i8(a_e >> 7, a_e >> 4, b_e >> 3, b_e >> 0, q2);
            q4_i8(a_o >> 7, a_o >> 4, b_o >> 3, b_o >> 0, q3);
            unpack_dpas_lane(lane, q0, q1, q2, q3);
        }
    } else {
        // Exact mirror of v4_tile16_i8_k2 + v4_rotl4_lane_f32 (permuted col -> natural col).
        auto rotl4_lane = [](const std::array<float, 16>& in) {
            std::array<float, 16> v = in, tmp{};
            for (int l = 0; l < 16; ++l) tmp[l] = (((l ^ (l >> 1)) & 1) != 0) ? v[l ^ 3] : v[l];
            v = tmp;
            for (int l = 0; l < 16; ++l) tmp[l] = ((((l >> 1) ^ (l >> 2)) & 1) != 0) ? v[l ^ 6] : v[l];
            v = tmp;
            for (int l = 0; l < 16; ++l) tmp[l] = ((((l >> 2) ^ (l >> 3)) & 1) != 0) ? v[l ^ 12] : v[l];
            return tmp;
        };
        // Verify rotl4_lane maps my_col = (l >> 1) | ((l & 1) << 3) back to natural lane index!
        std::array<float, 16> test_perm{};
        for (int l = 0; l < 16; ++l) test_perm[l] = static_cast<float>((l >> 1) | ((l & 1) << 3));
        const auto unperm = rotl4_lane(test_perm);
        for (int l = 0; l < 16; ++l) check(unperm[l] == static_cast<float>(l), "v4_rotl4_lane_f32 exact inverse");

        // Mirror v4_load_word_be16 + v4_tile16_i8_k2 + v4_rotl4_lane_f32.
        auto be16 = [](uint32_t w) -> uint32_t { return (w << 16) | (w >> 16); };
        auto ext_k2 = [](uint32_t w, uint32_t prev, uint32_t shift) -> uint16_t {
            if (shift == 0u) return static_cast<uint16_t>(w & 0xFFFFu);
            if (shift >= 16u) {
                return static_cast<uint16_t>(((w >> shift) | (prev << (32u - shift))) & 0xFFFFu);
            }
            return static_cast<uint16_t>((w >> shift) & 0xFFFFu);
        };
        uint32_t w0_arr[16];
        for (int lane = 0; lane < 16; ++lane) w0_arr[lane] = be16(tw[lane]);
        int8_t perm_out[16][16];
        for (int lane = 0; lane < 16; ++lane) {
            const uint32_t w0 = w0_arr[lane];
            const uint32_t prev0 = (lane == 0) ? w0_arr[15] : w0_arr[lane - 1];
            int8_t c0_lo[4], c1_lo[4], c0_hi[4], c1_hi[4];
            q4_i8(ext_k2(w0, prev0, 30u), ext_k2(w0, prev0, 28u), ext_k2(w0, prev0, 14u), ext_k2(w0, prev0, 12u), c0_lo);
            q4_i8(ext_k2(w0, prev0, 22u), ext_k2(w0, prev0, 20u), ext_k2(w0, prev0, 6u), ext_k2(w0, prev0, 4u), c1_lo);
            q4_i8(ext_k2(w0, prev0, 26u), ext_k2(w0, prev0, 24u), ext_k2(w0, prev0, 10u), ext_k2(w0, prev0, 8u), c0_hi);
            q4_i8(ext_k2(w0, prev0, 18u), ext_k2(w0, prev0, 16u), ext_k2(w0, prev0, 2u), ext_k2(w0, prev0, 0u), c1_hi);
            for (int j = 0; j < 4; ++j) {
                perm_out[0 + j][lane] = c0_lo[j];
                perm_out[4 + j][lane] = c1_lo[j];
                perm_out[8 + j][lane] = c0_hi[j];
                perm_out[12 + j][lane] = c1_hi[j];
            }
        }
        // Apply odd/even xor-1 swap (matching v4_tile16_i8_k2) and rotl4 unpermute (matching V4_DEFINE_VERIFY_H128).
        for (int k = 0; k < 16; ++k) {
            std::array<float, 16> per_lane{};
            for (int lane = 0; lane < 16; ++lane) {
                const int odd = lane & 1;
                const int grp_k = k >> 2;
                int8_t v = 0;
                if (grp_k == 0) v = (odd == 0) ? perm_out[k][lane] : perm_out[k + 4][lane ^ 1];
                else if (grp_k == 1) v = (odd == 0) ? perm_out[k - 4][lane ^ 1] : perm_out[k][lane];
                else if (grp_k == 2) v = (odd == 0) ? perm_out[k][lane] : perm_out[k + 4][lane ^ 1];
                else v = (odd == 0) ? perm_out[k - 4][lane ^ 1] : perm_out[k][lane];
                per_lane[lane] = static_cast<float>(v);
            }
            const auto nat_row = rotl4_lane(per_lane);
            for (int lane = 0; lane < 16; ++lane) out[k][lane] = static_cast<int8_t>(nat_row[lane]);
        }
    }
}

void decode_tile_fold3_raw(const uint16_t* tw, int k_bits, float out[16][16]) {
    const uint32_t n16 = static_cast<uint32_t>(k_bits * 16);
    std::array<float, 256> flat{};
    const bool ok = xefitq_v4_unpack_tile_n16(
        std::span<const uint16_t>{tw, n16}, 16, n16, true,
        {}, {}, std::span<float>{flat}, {});
    check(ok, "xefitq_v4_unpack_tile_n16 fold3");
    for (int t = 0; t < 256; ++t) {
        int k = 0, n = 0;
        perm_a_coords(t, k, n);
        out[k][n] = flat[static_cast<size_t>(t)];
    }
}

// Decode a tile from 2D-repacked payload (matching xefitq_v4_moe_repack_w2d_inplace).
void decode_tile_fold3_w2d(const uint8_t* payload, int K, int N, int kt, int tn, int k_bits, float out[16][16]) {
    const uint32_t* u32 = reinterpret_cast<const uint32_t*>(payload);
    std::vector<uint32_t> tw_u32(k_bits == 4 ? 32u : 24u, 0u);
    if (k_bits == 4) {
        const uint32_t* r0 = u32 + static_cast<size_t>(2 * kt + 0) * N + static_cast<size_t>(tn) * 16u;
        const uint32_t* r1 = u32 + static_cast<size_t>(2 * kt + 1) * N + static_cast<size_t>(tn) * 16u;
        for (int lane = 0; lane < 16; ++lane) {
            const int j = ((lane & 7) << 1) | (lane >> 3);
            tw_u32[2 * j + 0] = r0[lane];
            tw_u32[2 * j + 1] = r1[lane];
        }
    } else {
        const int p = kt >> 1;
        const int odd = kt & 1;
        const uint32_t* r0 = u32 + static_cast<size_t>(3 * p + 0) * N + static_cast<size_t>(tn) * 16u;
        const uint32_t* r1 = u32 + static_cast<size_t>(3 * p + 1) * N + static_cast<size_t>(tn) * 16u;
        const uint32_t* r2 = u32 + static_cast<size_t>(3 * p + 2) * N + static_cast<size_t>(tn) * 16u;
        for (int k = 0; k < 8; ++k) {
            if (!odd) {
                tw_u32[3 * k + 0] = r0[k];
                tw_u32[3 * k + 1] = r1[k];
                tw_u32[3 * k + 2] = r0[k + 8];
            } else {
                tw_u32[3 * k + 0] = r2[k];
                tw_u32[3 * k + 1] = r1[k + 8];
                tw_u32[3 * k + 2] = r2[k + 8];
            }
        }
    }
    (void)K;
    decode_tile_fold3_raw(reinterpret_cast<const uint16_t*>(tw_u32.data()), k_bits, out);
}

// ---------------------------------------------------------------------------
// Test 1: VerifyXmxM2_16 (H_128 + k4/k3/k2, M=1,2,4,8,16, dual-sentinel OOB)
// ---------------------------------------------------------------------------
void run_verify_m16_kernel_cpu(
    const uint16_t* payload, const int8_t* a8, const float* sx,
    const uint16_t* svh_f16, uint16_t* dst_bf16,
    int M, int K, int N_pad, int N_out, int ldc, int col_off,
    int k_bits, int apply_h128, float g_scale, bool use_nat_decoder) {
    const int n16 = k_bits * 16;
    const int tiles_k = K >> 4;
    const int tiles_n = N_pad >> 4;
    const int n_blocks = apply_h128 ? ((N_pad + 127) >> 7) : ((N_pad + 127) >> 7);
    const float sc_base = kSw3600F32 * g_scale * (apply_h128 ? kInvSqrt128 : 1.0f);

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int n0 = blk * 128;
        std::vector<float> acc(static_cast<size_t>(M) * 128u, 0.0f);
        for (int sg_n = 0; sg_n < 8; ++sg_n) {
            const int tn = (n0 >> 4) + sg_n;
            if (tn >= tiles_n) continue; // Mirrors OOB guard in V4_DEFINE_VERIFY_H128!
            std::vector<int32_t> iacc(static_cast<size_t>(M) * 16u, 0);
            for (int kt = 0; kt < tiles_k; ++kt) {
                const uint16_t* tw = payload + (static_cast<size_t>(kt) * tiles_n + tn) * n16;
                int8_t w[16][16];
                if (use_nat_decoder) decode_tile_i8_nat(tw, k_bits, w);
                else                 decode_tile_i8_ref(tw, k_bits, w);
                for (int r = 0; r < M; ++r) {
                    const int8_t* ar = a8 + static_cast<size_t>(r) * K + static_cast<size_t>(kt) * 16u;
                    for (int lane = 0; lane < 16; ++lane) {
                        int32_t s = 0;
                        for (int k = 0; k < 16; ++k) s += static_cast<int32_t>(ar[k]) * static_cast<int32_t>(w[k][lane]);
                        iacc[static_cast<size_t>(r) * 16u + lane] += s;
                    }
                }
            }
            for (int r = 0; r < M; ++r) {
                for (int lane = 0; lane < 16; ++lane) {
                    acc[static_cast<size_t>(r) * 128u + sg_n * 16 + lane] =
                        static_cast<float>(iacc[static_cast<size_t>(r) * 16u + lane]);
                }
            }
        }
        for (int r = 0; r < M; ++r) {
            float* row = acc.data() + static_cast<size_t>(r) * 128u;
            if (apply_h128) fwht128_unscaled_rows(row);
            const float sc = sx[r] * sc_base;
            for (int c = 0; c < 128; ++c) {
                const int gn = n0 + c;
                if (gn < N_out) {
                    const float sv = xefitq_v4_fp16_to_f32(svh_f16[gn]);
                    dst_bf16[static_cast<size_t>(r) * ldc + col_off + gn] = f32_to_bf16_rne(row[c] * sc * sv);
                }
            }
        }
    }
}

void test_verify_xmx_m2_16_parity_and_oob() {
    uint64_t rng = 0x1020304050607080ULL;
    const int K = 128;

    // 1a. Verify exact 0-ULP tile decode match between decode_tile_i8_nat and decode_tile_i8_ref for k=4,3,2.
    for (int k_bits : {4, 3, 2}) {
        const int n16 = k_bits * 16;
        std::vector<uint16_t> tw(static_cast<size_t>(n16));
        for (auto& w : tw) w = static_cast<uint16_t>(rng_next(rng) & 0xFFFFu);
        int8_t ref[16][16], nat[16][16];
        decode_tile_i8_ref(tw.data(), k_bits, ref);
        decode_tile_i8_nat(tw.data(), k_bits, nat);
        bool ok = true;
        for (int k = 0; k < 16; ++k)
            for (int n = 0; n < 16; ++n)
                if (ref[k][n] != nat[k][n]) ok = false;
        check(ok, "CPU model: VerifyXmxM2_16 natural-lane tile decoder matches canonical reference");
    }

    // 1b. Sweep M in {1,2,3,5,7,8,13,16}, k in {4,3,2}, apply_h128 in {0,1}, aligned + non-128-multiple tail, ldc/col_off.
    struct Shape { int N_pad, N_out, ldc, col_off, apply_h128; };
    const std::vector<Shape> shapes = {
        {128, 128, 128, 0,  1},
        {256, 256, 384, 64, 1},
        {128, 128, 128, 0,  0},
        {160, 144, 256, 32, 0}, // Exercises tn < tiles_n OOB guard when N_pad % 128 != 0!
    };
    constexpr int kGuardRows = 2;

    for (int k_bits : {4, 3, 2}) {
        const int n16 = k_bits * 16;
        for (const auto& sh : shapes) {
            const int tiles_k = K >> 4;
            const int tiles_n = sh.N_pad >> 4;
            std::vector<uint16_t> payload(static_cast<size_t>(tiles_k) * tiles_n * n16);
            for (auto& w : payload) w = static_cast<uint16_t>(rng_next(rng) & 0xFFFFu);
            std::vector<uint16_t> svh(static_cast<size_t>(sh.N_pad));
            for (auto& s : svh) s = xefitq_v4_f32_to_fp16_rne(0.25f + 0.5f * std::fabs(rng_f32(rng)));
            const float g_scale = 0.75f;

            // Fixed 16-row input pool to verify CPU model cross-M row invariance across M={1,2,3,5,7,8,13,16}.
            std::vector<int8_t> a8_all(16u * K);
            std::vector<float> sx_all(16u);
            for (auto& v : a8_all) v = static_cast<int8_t>(static_cast<int>(rng_next(rng) % 255u) - 127);
            for (auto& s : sx_all) s = 0.01f + 0.05f * std::fabs(rng_f32(rng));

            std::vector<uint16_t> m1_rows(16u * sh.N_out, 0u);
            for (int r = 0; r < 16; ++r) {
                std::vector<uint16_t> one(static_cast<size_t>(sh.ldc), kSentRef);
                run_verify_m16_kernel_cpu(
                    payload.data(), a8_all.data() + static_cast<size_t>(r) * K, &sx_all[r],
                    svh.data(), one.data(), 1, K, sh.N_pad, sh.N_out, sh.ldc, sh.col_off,
                    k_bits, sh.apply_h128, g_scale, false);
                std::memcpy(m1_rows.data() + static_cast<size_t>(r) * sh.N_out,
                            one.data() + sh.col_off, static_cast<size_t>(sh.N_out) * 2u);
            }

            for (int M : {1, 2, 3, 5, 7, 8, 13, 16}) {
                const size_t total_elems = static_cast<size_t>(M + 2 * kGuardRows) * sh.ldc;
                std::vector<uint16_t> ref_buf(total_elems, kSentRef);
                std::vector<uint16_t> got_buf(total_elems, kSentGot);
                uint16_t* ref_live = ref_buf.data() + static_cast<size_t>(kGuardRows) * sh.ldc;
                uint16_t* got_live = got_buf.data() + static_cast<size_t>(kGuardRows) * sh.ldc;

                run_verify_m16_kernel_cpu(
                    payload.data(), a8_all.data(), sx_all.data(), svh.data(), ref_live,
                    M, K, sh.N_pad, sh.N_out, sh.ldc, sh.col_off, k_bits, sh.apply_h128, g_scale, false);
                run_verify_m16_kernel_cpu(
                    payload.data(), a8_all.data(), sx_all.data(), svh.data(), got_live,
                    M, K, sh.N_pad, sh.N_out, sh.ldc, sh.col_off, k_bits, sh.apply_h128, g_scale, true);

                bool exact_ok = true;
                bool sent_ok = true;
                bool inv_ok = true;
                for (int r = 0; r < M + 2 * kGuardRows; ++r) {
                    const bool row_live = (r >= kGuardRows && r < kGuardRows + M);
                    for (int c = 0; c < sh.ldc; ++c) {
                        const bool col_live = (c >= sh.col_off && c < sh.col_off + sh.N_out);
                        const size_t idx = static_cast<size_t>(r) * sh.ldc + c;
                        if (row_live && col_live) {
                            if (ref_buf[idx] != got_buf[idx]) exact_ok = false;
                            const int lr = r - kGuardRows;
                            const int lc = c - sh.col_off;
                            if (got_buf[idx] != m1_rows[static_cast<size_t>(lr) * sh.N_out + lc]) inv_ok = false;
                        } else {
                            if (ref_buf[idx] != kSentRef || got_buf[idx] != kSentGot) sent_ok = false;
                        }
                    }
                }
                check(exact_ok, "CPU model: VerifyXmxM2_16 nat-decoder matches canonical decoder");
                check(sent_ok, "CPU model: VerifyXmxM2_16 software sentinel bounds intact");
                check(inv_ok, "CPU model: VerifyXmxM2_16 row invariance across M={1,2,3,5,7,8,13,16}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: CPU model — Quad-matrix M=1 interleaved split-K + fused epilogue
// Mirrors kernels/xefitq_v4_decode.cl interleaved split-K schedule:
//   my_k0 = ks_wg * 4, ks_step = k_splits * 4, k_blk = my_k0 + j * ks_step + sg_k
//   and 4-slice sg_k tree reduction: (s0 + s1) + (s2 + s3).
// ---------------------------------------------------------------------------
void prerot_m1_cpu(const uint16_t* x_bf16, const uint16_t* suh, int use_suh, int h_in, int K,
                   std::vector<float>& out_x_f16) {
    out_x_f16.assign(static_cast<size_t>(K), 0.0f);
    for (int blk = 0; blk < (K >> 7); ++blk) {
        float v[128];
        for (int i = 0; i < 128; ++i) {
            float xv = bf16_to_f32(x_bf16[blk * 128 + i]);
            if (use_suh == 1 && suh) xv *= bf16_to_f32(suh[blk * 128 + i]);
            else if (use_suh == 2 && suh) xv *= xefitq_v4_fp16_to_f32(suh[blk * 128 + i]);
            v[i] = xv;
        }
        if (h_in == 2) fwht128_inplace(v);
        else if (h_in == 1) {
            for (int g = 0; g < 8; ++g) {
                fwht16_inplace(v + g * 16);
                for (int i = 0; i < 16; ++i) v[g * 16 + i] *= kInvSqrt16;
            }
        }
        for (int i = 0; i < 128; ++i) {
            out_x_f16[blk * 128 + i] = xefitq_v4_fp16_to_f32(xefitq_v4_f32_to_fp16_rne(v[i]));
        }
    }
}

void dec_m1_single_interleaved_cpu(
    const uint16_t* payload, const uint16_t* svh_f16, const float* x_rot_f16,
    uint16_t* dst_bf16, int K, int N_pad, int N_out, int k_bits, int h_out, float g_scale, int k_splits) {
    const int n16 = k_bits * 16;
    const int tiles_n = N_pad >> 4;
    const int n_kblk = (K + 127) >> 7;
    const int ks_step = k_splits * 4;
    std::vector<float> partial(static_cast<size_t>(k_splits) * N_pad, 0.0f);

    // Exact GPU interleaved split-K schedule (decode.cl:1091-1109, 2578-2596).
    std::vector<int> kblk_visits(static_cast<size_t>(n_kblk), 0);
    for (int ks_wg = 0; ks_wg < k_splits; ++ks_wg) {
        const int my_k0 = ks_wg * 4;
        const int n_j = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0;
        for (int j = 0; j < n_j; ++j) {
            for (int sg_k = 0; sg_k < 4; ++sg_k) {
                const int k_blk = my_k0 + j * ks_step + sg_k;
                if (k_blk < n_kblk) kblk_visits[static_cast<size_t>(k_blk)]++;
            }
        }
        for (int tn = 0; tn < tiles_n; ++tn) {
            float acc_sgk[4][16] = {};
            for (int j = 0; j < n_j; ++j) {
                for (int sg_k = 0; sg_k < 4; ++sg_k) {
                    const int k_blk = my_k0 + j * ks_step + sg_k;
                    if (k_blk >= n_kblk) continue;
                    for (int sub = 0; sub < 8; ++sub) {
                        const int kt = k_blk * 8 + sub;
                        float w[16][16];
                        decode_tile_fold3_raw(payload + (static_cast<size_t>(kt) * tiles_n + tn) * n16, k_bits, w);
                        for (int k = 0; k < 16; ++k) {
                            const float xv = x_rot_f16[kt * 16 + k];
                            for (int n = 0; n < 16; ++n) acc_sgk[sg_k][n] += xv * w[k][n];
                        }
                    }
                }
            }
            for (int n = 0; n < 16; ++n) {
                partial[static_cast<size_t>(ks_wg) * N_pad + tn * 16 + n] =
                    (acc_sgk[0][n] + acc_sgk[1][n]) + (acc_sgk[2][n] + acc_sgk[3][n]);
            }
        }
    }
    bool part_exact = true;
    for (int v : kblk_visits) {
        if (v != 1) part_exact = false;
    }
    check(part_exact, "CPU model: interleaved split-K schedule visits every K-block exactly once");

    for (int blk = 0; blk < ((N_pad + 127) >> 7); ++blk) {
        float row[128] = {};
        for (int c = 0; c < 128; ++c) {
            const int gn = blk * 128 + c;
            if (gn >= N_pad) continue;
            float s = 0.0f;
            for (int ks_wg = 0; ks_wg < k_splits; ++ks_wg) s += partial[static_cast<size_t>(ks_wg) * N_pad + gn];
            row[c] = s;
        }
        if (h_out == 2) fwht128_inplace(row);
        else if (h_out == 1) {
            for (int g = 0; g < 8; ++g) {
                fwht16_inplace(row + g * 16);
                for (int i = 0; i < 16; ++i) row[g * 16 + i] *= kInvSqrt16;
            }
        }
        for (int c = 0; c < 128; ++c) {
            const int gn = blk * 128 + c;
            if (gn < N_out) {
                const float sv = xefitq_v4_fp16_to_f32(svh_f16[gn]);
                dst_bf16[gn] = f32_to_bf16_rne(row[c] * sv * (g_scale * kFold3Alpha));
            }
        }
    }
}

void test_quad_dec_m1_and_splitk_epilogue() {
    uint64_t rng = 0xAABBCCDD11223344ULL;
    const int K = 2048; // 16 K-blocks of 128 -> exercises multi-wave interleaved split-K (n_j >= 2).
    const std::array<int, 4> n_pads = {256, 128, 128, 128};
    const std::array<int, 4> n_outs = {240, 128, 96, 128};
    constexpr int kPadGuard = 16;

    std::vector<uint16_t> x_bf16(static_cast<size_t>(K));
    std::vector<uint16_t> suh_f16(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
        x_bf16[i] = f32_to_bf16_rne(rng_f32(rng));
        suh_f16[i] = xefitq_v4_f32_to_fp16_rne((rng_next(rng) & 1u) ? 1.0f : -1.0f);
    }

    for (int k_bits : {4, 3}) {
        const int n16 = k_bits * 16;
        for (int h_out : {0, 2}) {
            for (int ks : {1, 2, 3, 4}) {
                std::array<std::vector<uint16_t>, 4> payloads, svhs;
                std::array<float, 4> g_scales = {0.8f, 1.0f, 0.5f, 1.25f};
                for (int p = 0; p < 4; ++p) {
                    payloads[p].resize(static_cast<size_t>(K >> 4) * (n_pads[p] >> 4) * n16);
                    for (auto& w : payloads[p]) w = static_cast<uint16_t>(rng_next(rng) & 0xFFFFu);
                    svhs[p].resize(static_cast<size_t>(n_pads[p]));
                    for (auto& s : svhs[p]) s = xefitq_v4_f32_to_fp16_rne(0.2f + 0.4f * std::fabs(rng_f32(rng)));
                }
                std::vector<float> x_rot;
                prerot_m1_cpu(x_bf16.data(), suh_f16.data(), 2, 2, K, x_rot);

                // Reference CPU model: 4 independent solo interleaved split-K decodes.
                std::array<std::vector<uint16_t>, 4> ref_out, got_out;
                for (int p = 0; p < 4; ++p) {
                    const int eff_out = (h_out == 2) ? n_pads[p] : n_outs[p];
                    ref_out[p].assign(static_cast<size_t>(eff_out + 2 * kPadGuard), kSentRef);
                    got_out[p].assign(static_cast<size_t>(eff_out + 2 * kPadGuard), kSentGot);
                    dec_m1_single_interleaved_cpu(payloads[p].data(), svhs[p].data(), x_rot.data(),
                                                  ref_out[p].data() + kPadGuard, K, n_pads[p], eff_out,
                                                  k_bits, h_out, g_scales[p], ks);
                }

                // Candidate CPU model: packed 1D quad dispatch (V4_QUAD_PACKED_SELECT) + interleaved split-K.
                std::array<int, 4> tiles_p{};
                std::array<int, 4> ks_p = {ks, ks, ks, ks};
                int total_wgs = 0;
                for (int p = 0; p < 4; ++p) {
                    tiles_p[p] = n_pads[p] >> 7;
                    total_wgs += tiles_p[p] * ks_p[p];
                }
                const int w_a = tiles_p[0] * ks_p[0];
                const int w_b = tiles_p[1] * ks_p[1];
                const int w_c = tiles_p[2] * ks_p[2];

                std::array<std::vector<float>, 4> partials;
                for (int p = 0; p < 4; ++p) partials[p].assign(static_cast<size_t>(ks_p[p]) * n_pads[p], 0.0f);
                const int n_kblk = (K + 127) >> 7;

                for (int wg = 0; wg < total_wgs; ++wg) {
                    const int p = (wg < w_a) ? 0 : ((wg < w_a + w_b) ? 1 : ((wg < w_a + w_b + w_c) ? 2 : 3));
                    const int loc = (p == 0) ? wg : ((p == 1) ? (wg - w_a) : ((p == 2) ? (wg - w_a - w_b) : (wg - w_a - w_b - w_c)));
                    const int ks_wg = loc / tiles_p[p];
                    const int local_gid = loc - ks_wg * tiles_p[p];
                    const int n0 = local_gid * 128;
                    const int tiles_n = n_pads[p] >> 4;
                    const int ks_step = ks_p[p] * 4;
                    const int my_k0 = ks_wg * 4;
                    const int n_j = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0;

                    for (int sg_n = 0; sg_n < 8; ++sg_n) {
                        const int tn = (n0 >> 4) + sg_n;
                        if (tn >= tiles_n) continue;
                        float acc_sgk[4][16] = {};
                        for (int j = 0; j < n_j; ++j) {
                            for (int sg_k = 0; sg_k < 4; ++sg_k) {
                                const int k_blk = my_k0 + j * ks_step + sg_k;
                                if (k_blk >= n_kblk) continue;
                                for (int sub = 0; sub < 8; ++sub) {
                                    const int kt = k_blk * 8 + sub;
                                    float w[16][16];
                                    decode_tile_fold3_raw(
                                        payloads[p].data() + (static_cast<size_t>(kt) * tiles_n + tn) * n16,
                                        k_bits, w);
                                    for (int k = 0; k < 16; ++k) {
                                        const float xv = x_rot[kt * 16 + k];
                                        for (int n = 0; n < 16; ++n) acc_sgk[sg_k][n] += xv * w[k][n];
                                    }
                                }
                            }
                        }
                        for (int n = 0; n < 16; ++n) {
                            partials[p][static_cast<size_t>(ks_wg) * n_pads[p] + tn * 16 + n] =
                                (acc_sgk[0][n] + acc_sgk[1][n]) + (acc_sgk[2][n] + acc_sgk[3][n]);
                        }
                    }
                }
                // Fused quad_splitk_h128_epilogue CPU model across all 4 outputs in 1 packed 1D grid.
                for (int p = 0; p < 4; ++p) {
                    const int eff_out = (h_out == 2) ? n_pads[p] : n_outs[p];
                    for (int blk = 0; blk < ((n_pads[p] + 127) >> 7); ++blk) {
                        float row[128] = {};
                        for (int c = 0; c < 128; ++c) {
                            const int gn = blk * 128 + c;
                            float sum = 0.0f;
                            for (int s = 0; s < ks_p[p]; ++s) sum += partials[p][static_cast<size_t>(s) * n_pads[p] + gn];
                            row[c] = sum;
                        }
                        if (h_out == 2) fwht128_inplace(row);
                        for (int c = 0; c < 128; ++c) {
                            const int gn = blk * 128 + c;
                            if (gn < eff_out) {
                                const float sv = xefitq_v4_fp16_to_f32(svhs[p][gn]);
                                got_out[p][kPadGuard + gn] = f32_to_bf16_rne(row[c] * sv * (g_scales[p] * kFold3Alpha));
                            }
                        }
                    }
                }

                bool eq_ok = true, sent_ok = true;
                for (int p = 0; p < 4; ++p) {
                    const int eff_out = (h_out == 2) ? n_pads[p] : n_outs[p];
                    for (int i = 0; i < eff_out + 2 * kPadGuard; ++i) {
                        const bool live = (i >= kPadGuard && i < kPadGuard + eff_out);
                        if (live) {
                            if (ref_out[p][i] != got_out[p][i]) eq_ok = false;
                        } else {
                            if (ref_out[p][i] != kSentRef || got_out[p][i] != kSentGot) sent_ok = false;
                        }
                    }
                }
                check(eq_ok, "CPU model: Quad M1 packed interleaved split-K matches 4 solo models");
                check(sent_ok, "CPU model: Quad M1 software sentinel bounds intact");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 3: M=1 MoE single pre-rotation + shared-expert folding (w2d routed + raw shared)
// ---------------------------------------------------------------------------
void test_moe_m1_prerot_and_shared_fold() {
    uint64_t rng = 0x5566778899AABBCCULL;
    const int H = 256, I = 256, E = 4, top_k = 3;
    constexpr int kGuard = 16;

    // 3a. Verify exact 0-ULP bijection of xefitq_v4_moe_repack_w2d_inplace for k4 and k3!
    for (int k_bits : {4, 3}) {
        const int n16 = k_bits * 16;
        std::vector<uint8_t> raw(static_cast<size_t>(H >> 4) * (I >> 4) * n16 * 2u);
        for (auto& b : raw) b = static_cast<uint8_t>(rng_next(rng) & 0xFFu);
        std::vector<uint8_t> w2d = raw;
        xefitq_v4_moe_repack_w2d_inplace(w2d.data(), H, I, k_bits);

        bool match = true;
        for (int kt = 0; kt < (H >> 4); ++kt) {
            for (int tn = 0; tn < (I >> 4); ++tn) {
                float tr[16][16], tw[16][16];
                decode_tile_fold3_raw(
                    reinterpret_cast<const uint16_t*>(raw.data()) + (static_cast<size_t>(kt) * (I >> 4) + tn) * n16,
                    k_bits, tr);
                decode_tile_fold3_w2d(w2d.data(), H, I, kt, tn, k_bits, tw);
                for (int k = 0; k < 16; ++k)
                    for (int n = 0; n < 16; ++n)
                        if (f32_bits(tr[k][n]) != f32_bits(tw[k][n])) match = false;
            }
        }
        check(match, "C++ repack: xefitq_v4_moe_repack_w2d_inplace exact 0-ULP bijection vs canonical raw layout (k4/k3)");
    }

    // 3b. End-to-end M=1 MoE folded shared expert (has_sh=1 & has_sh=0, share_gu_suh=true & false).
    std::vector<uint16_t> x_bf16(static_cast<size_t>(H));
    for (auto& v : x_bf16) v = f32_to_bf16_rne(rng_f32(rng));

    struct ExpertW {
        int k_bits;
        bool use_w2d;
        bool share_gu_suh;
        int suh_mode; // 1=BF16, 2=FP16
        std::vector<uint8_t> wg, wu, wd;
        std::vector<uint16_t> suh_g, suh_u, suh_d;
        std::vector<uint16_t> svh_g, svh_u, svh_d;
        float gg, gu, gd;
    };

    auto make_expert = [&](int k_bits, bool use_w2d, bool share_gu, int suh_mode) {
        ExpertW ex{};
        ex.k_bits = k_bits;
        ex.use_w2d = use_w2d;
        ex.share_gu_suh = share_gu;
        ex.suh_mode = suh_mode;
        const int n16 = k_bits * 16;
        ex.wg.resize(static_cast<size_t>(H >> 4) * (I >> 4) * n16 * 2u);
        ex.wu.resize(static_cast<size_t>(H >> 4) * (I >> 4) * n16 * 2u);
        ex.wd.resize(static_cast<size_t>(I >> 4) * (H >> 4) * n16 * 2u);
        for (auto& b : ex.wg) b = static_cast<uint8_t>(rng_next(rng) & 0xFFu);
        for (auto& b : ex.wu) b = static_cast<uint8_t>(rng_next(rng) & 0xFFu);
        for (auto& b : ex.wd) b = static_cast<uint8_t>(rng_next(rng) & 0xFFu);
        if (use_w2d) {
            xefitq_v4_moe_repack_w2d_inplace(ex.wg.data(), H, I, k_bits);
            xefitq_v4_moe_repack_w2d_inplace(ex.wu.data(), H, I, k_bits);
            xefitq_v4_moe_repack_w2d_inplace(ex.wd.data(), I, H, k_bits);
        }
        auto rand_suh = [&](int len) {
            std::vector<uint16_t> v(static_cast<size_t>(len));
            for (auto& e : v) {
                const float s = (rng_next(rng) & 1u) ? 1.0f : -1.0f;
                e = (suh_mode == 1) ? f32_to_bf16_rne(s) : xefitq_v4_f32_to_fp16_rne(s);
            }
            return v;
        };
        ex.suh_g = rand_suh(H);
        ex.suh_u = share_gu ? ex.suh_g : rand_suh(H);
        ex.suh_d = rand_suh(I);
        auto rand_svh = [&](int len) {
            std::vector<uint16_t> v(static_cast<size_t>(len));
            for (auto& e : v) e = xefitq_v4_f32_to_fp16_rne(0.15f + 0.35f * std::fabs(rng_f32(rng)));
            return v;
        };
        ex.svh_g = rand_svh(I);
        ex.svh_u = rand_svh(I);
        ex.svh_d = rand_svh(H);
        ex.gg = 1.0f; ex.gu = 1.0f; ex.gd = 1.0f;
        return ex;
    };

    auto eval_proj = [&](const uint8_t* w_bytes, bool w2d, int k_bits, int K_in, int N_out,
                         const std::vector<float>& x_rot, const std::vector<uint16_t>& svh, float g_sc,
                         std::vector<uint16_t>& out_bf16) {
        const int n16 = k_bits * 16;
        const int tiles_k = K_in >> 4;
        const int tiles_n = N_out >> 4;
        std::vector<float> acc(static_cast<size_t>(N_out), 0.0f);
        for (int tn = 0; tn < tiles_n; ++tn) {
            for (int kt = 0; kt < tiles_k; ++kt) {
                float w[16][16];
                if (w2d) decode_tile_fold3_w2d(w_bytes, K_in, N_out, kt, tn, k_bits, w);
                else     decode_tile_fold3_raw(reinterpret_cast<const uint16_t*>(w_bytes) + (static_cast<size_t>(kt) * tiles_n + tn) * n16, k_bits, w);
                for (int k = 0; k < 16; ++k) {
                    const float xv = x_rot[kt * 16 + k];
                    for (int n = 0; n < 16; ++n) acc[tn * 16 + n] += xv * w[k][n];
                }
            }
        }
        for (int blk = 0; blk < (N_out >> 7); ++blk) fwht128_inplace(acc.data() + blk * 128);
        out_bf16.resize(static_cast<size_t>(N_out));
        for (int n = 0; n < N_out; ++n) {
            out_bf16[n] = f32_to_bf16_rne(acc[n] * xefitq_v4_fp16_to_f32(svh[n]) * (g_sc * kFold3Alpha));
        }
    };

    for (int has_sh : {0, 1}) {
        for (bool share_gu : {false, true}) {
            std::vector<ExpertW> routed;
            for (int e = 0; e < E; ++e) routed.push_back(make_expert((e & 1) ? 3 : 4, true, share_gu, 1));
            ExpertW shared = make_expert(4, false, share_gu, 2); // Shared expert is dense canonical raw layout + FP16 suh!
            const std::array<int, 3> topk_ids = {2, 0, 3};

            const int n_slots = top_k + has_sh;
            std::vector<uint16_t> ref_exp_out(static_cast<size_t>(top_k) * H + 2 * kGuard, kSentRef);
            std::vector<uint16_t> got_exp_out(static_cast<size_t>(top_k) * H + 2 * kGuard, kSentGot);
            std::vector<uint16_t> ref_sh_out(static_cast<size_t>(H) + 2 * kGuard, kSentRef);
            std::vector<uint16_t> got_sh_out(static_cast<size_t>(H) + 2 * kGuard, kSentGot);

            // Reference: independent routed + independent shared.
            auto run_one_expert_ref = [&](const ExpertW& ex, uint16_t* dst_out) {
                std::vector<float> xr_g, xr_u, xr_d;
                prerot_m1_cpu(x_bf16.data(), ex.suh_g.data(), ex.suh_mode, 2, H, xr_g);
                if (ex.share_gu_suh) xr_u = xr_g;
                else prerot_m1_cpu(x_bf16.data(), ex.suh_u.data(), ex.suh_mode, 2, H, xr_u);
                std::vector<uint16_t> g_bf16, u_bf16, act_bf16(static_cast<size_t>(I)), d_bf16;
                eval_proj(ex.wg.data(), ex.use_w2d, ex.k_bits, H, I, xr_g, ex.svh_g, ex.gg, g_bf16);
                eval_proj(ex.wu.data(), ex.use_w2d, ex.k_bits, H, I, xr_u, ex.svh_u, ex.gu, u_bf16);
                for (int i = 0; i < I; ++i) {
                    const float gf = bf16_to_f32(g_bf16[i]);
                    const float uf = bf16_to_f32(u_bf16[i]);
                    act_bf16[i] = f32_to_bf16_rne((gf / (1.0f + std::exp(-gf))) * uf);
                }
                prerot_m1_cpu(act_bf16.data(), ex.suh_d.data(), ex.suh_mode, 2, I, xr_d);
                eval_proj(ex.wd.data(), ex.use_w2d, ex.k_bits, I, H, xr_d, ex.svh_d, ex.gd, d_bf16);
                std::memcpy(dst_out, d_bf16.data(), static_cast<size_t>(H) * 2u);
            };
            for (int p = 0; p < top_k; ++p) run_one_expert_ref(routed[topk_ids[p]], ref_exp_out.data() + kGuard + p * H);
            if (has_sh) run_one_expert_ref(shared, ref_sh_out.data() + kGuard);

            // Candidate: 3-launch folded pipeline (moe_prerot_m1 -> gateup_silu_sh -> down_sh).
            std::vector<float> x_rot_buf(static_cast<size_t>(n_slots) * 2u * H, 0.0f);
            for (int p = 0; p < n_slots; ++p) {
                const ExpertW& ex = (has_sh && p == top_k) ? shared : routed[topk_ids[p]];
                std::vector<float> rg, ru;
                prerot_m1_cpu(x_bf16.data(), ex.suh_g.data(), ex.suh_mode, 2, H, rg);
                std::memcpy(x_rot_buf.data() + (static_cast<size_t>(p) * 2u + 0u) * H, rg.data(), H * sizeof(float));
                if (!ex.share_gu_suh) {
                    prerot_m1_cpu(x_bf16.data(), ex.suh_u.data(), ex.suh_mode, 2, H, ru);
                    std::memcpy(x_rot_buf.data() + (static_cast<size_t>(p) * 2u + 1u) * H, ru.data(), H * sizeof(float));
                }
            }
            std::vector<uint16_t> exp_act(static_cast<size_t>(top_k) * I, 0u);
            std::vector<uint16_t> sh_act(static_cast<size_t>(I), 0u);
            for (int p = 0; p < n_slots; ++p) {
                const bool is_sh = (has_sh && p == top_k);
                const ExpertW& ex = is_sh ? shared : routed[topk_ids[p]];
                std::vector<float> rg(x_rot_buf.begin() + (static_cast<size_t>(p) * 2u + 0u) * H,
                                      x_rot_buf.begin() + (static_cast<size_t>(p) * 2u + 1u) * H);
                std::vector<float> ru = ex.share_gu_suh
                    ? rg
                    : std::vector<float>(x_rot_buf.begin() + (static_cast<size_t>(p) * 2u + 1u) * H,
                                         x_rot_buf.begin() + (static_cast<size_t>(p) * 2u + 2u) * H);
                std::vector<uint16_t> g_bf16, u_bf16;
                eval_proj(ex.wg.data(), ex.use_w2d, ex.k_bits, H, I, rg, ex.svh_g, ex.gg, g_bf16);
                eval_proj(ex.wu.data(), ex.use_w2d, ex.k_bits, H, I, ru, ex.svh_u, ex.gu, u_bf16);
                uint16_t* dst_act = is_sh ? sh_act.data() : (exp_act.data() + static_cast<size_t>(p) * I);
                for (int i = 0; i < I; ++i) {
                    const float gf = bf16_to_f32(g_bf16[i]);
                    const float uf = bf16_to_f32(u_bf16[i]);
                    dst_act[i] = f32_to_bf16_rne((gf / (1.0f + std::exp(-gf))) * uf);
                }
            }
            for (int p = 0; p < n_slots; ++p) {
                const bool is_sh = (has_sh && p == top_k);
                const ExpertW& ex = is_sh ? shared : routed[topk_ids[p]];
                const uint16_t* src_act = is_sh ? sh_act.data() : (exp_act.data() + static_cast<size_t>(p) * I);
                std::vector<float> rd;
                prerot_m1_cpu(src_act, ex.suh_d.data(), ex.suh_mode, 2, I, rd);
                std::vector<uint16_t> d_bf16;
                eval_proj(ex.wd.data(), ex.use_w2d, ex.k_bits, I, H, rd, ex.svh_d, ex.gd, d_bf16);
                uint16_t* dst_out = is_sh ? (got_sh_out.data() + kGuard) : (got_exp_out.data() + kGuard + p * H);
                std::memcpy(dst_out, d_bf16.data(), static_cast<size_t>(H) * 2u);
            }

            bool ok_exp = true, ok_sh = true, ok_sent = true;
            for (size_t i = 0; i < ref_exp_out.size(); ++i) {
                const bool live = (i >= kGuard && i < kGuard + static_cast<size_t>(top_k) * H);
                if (live) { if (ref_exp_out[i] != got_exp_out[i]) ok_exp = false; }
                else      { if (ref_exp_out[i] != kSentRef || got_exp_out[i] != kSentGot) ok_sent = false; }
            }
            for (size_t i = 0; i < ref_sh_out.size(); ++i) {
                const bool live = (has_sh != 0) && (i >= kGuard && i < kGuard + static_cast<size_t>(H));
                if (live) { if (ref_sh_out[i] != got_sh_out[i]) ok_sh = false; }
                else      { if (ref_sh_out[i] != kSentRef || got_sh_out[i] != kSentGot) ok_sent = false; }
            }
            check(ok_exp, "CPU model: M=1 MoE prerot + folded routed experts matches unfused model");
            check(ok_sh, "CPU model: M=1 MoE folded shared expert (raw layout + FP16 suh) matches unfused model");
            check(ok_sent, "CPU model: M=1 MoE folded software sentinel bounds intact");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 4: CPU Model — Pillar 3B Fused Verify M<=16 MoE (verify_m16_gusu_{t512,t256}_{k4,k3})
// ---------------------------------------------------------------------------
void test_pillar3b_verify_m16_gusu() {
    uint64_t rng = 0xCAFE1234DEADBEEFULL;
    const int K = 128;
    constexpr int kGuardRows = 2;

    for (int I_local : {256, 512}) {
        for (int k_bits : {4, 3}) {
            const int n16 = k_bits * 16;
            std::vector<uint16_t> wg(static_cast<size_t>(K >> 4) * (I_local >> 4) * n16);
            std::vector<uint16_t> wu(static_cast<size_t>(K >> 4) * (I_local >> 4) * n16);
            for (auto& w : wg) w = static_cast<uint16_t>(rng_next(rng) & 0xFFFFu);
            for (auto& w : wu) w = static_cast<uint16_t>(rng_next(rng) & 0xFFFFu);
            std::vector<uint16_t> svh_g(static_cast<size_t>(I_local)), svh_u(static_cast<size_t>(I_local));
            std::vector<uint16_t> suh_d(static_cast<size_t>(I_local));
            for (int i = 0; i < I_local; ++i) {
                svh_g[i] = xefitq_v4_f32_to_fp16_rne(0.2f + 0.3f * std::fabs(rng_f32(rng)));
                svh_u[i] = xefitq_v4_f32_to_fp16_rne(0.2f + 0.3f * std::fabs(rng_f32(rng)));
                suh_d[i] = f32_to_bf16_rne((rng_next(rng) & 1u) ? 1.0f : -1.0f);
            }

            // Sweep odd/even M in {1,2,3,5,7,8,13,16} plus nr=20 (multi-chunk 16+4 inside a 32-row bucket tile).
            for (int nr : {1, 2, 3, 5, 7, 8, 13, 16, 20}) {
                std::vector<int8_t> a8_g(static_cast<size_t>(nr) * K), a8_u(static_cast<size_t>(nr) * K);
                std::vector<float> sx_g(static_cast<size_t>(nr)), sx_u(static_cast<size_t>(nr));
                for (auto& v : a8_g) v = static_cast<int8_t>(static_cast<int>(rng_next(rng) % 255u) - 127);
                for (auto& v : a8_u) v = static_cast<int8_t>(static_cast<int>(rng_next(rng) % 255u) - 127);
                for (int r = 0; r < nr; ++r) {
                    sx_g[r] = 0.01f + 0.04f * std::fabs(rng_f32(rng));
                    sx_u[r] = 0.01f + 0.04f * std::fabs(rng_f32(rng));
                }

                // 2-step baseline: grp_xmx_m32 (gate & up -> BF16) + bucket_silu_actq_s8 -> (a8, sx).
                std::vector<uint16_t> gate_bf16(static_cast<size_t>(nr) * I_local, 0u);
                std::vector<uint16_t> up_bf16(static_cast<size_t>(nr) * I_local, 0u);
                run_verify_m16_kernel_cpu(wg.data(), a8_g.data(), sx_g.data(), svh_g.data(), gate_bf16.data(),
                                          nr, K, I_local, I_local, I_local, 0, k_bits, 1, 1.0f, false);
                run_verify_m16_kernel_cpu(wu.data(), a8_u.data(), sx_u.data(), svh_u.data(), up_bf16.data(),
                                          nr, K, I_local, I_local, I_local, 0, k_bits, 1, 1.0f, false);

                std::vector<uint8_t> ref_a8(static_cast<size_t>(nr + 2 * kGuardRows) * I_local, kSentByteRef);
                std::vector<float> ref_sx(static_cast<size_t>(nr + 2 * kGuardRows), kSentF32Ref);
                for (int r = 0; r < nr; ++r) {
                    std::vector<float> row(static_cast<size_t>(I_local));
                    for (int i = 0; i < I_local; ++i) {
                        const float gf = bf16_to_f32(gate_bf16[static_cast<size_t>(r) * I_local + i]);
                        const float uf = bf16_to_f32(up_bf16[static_cast<size_t>(r) * I_local + i]);
                        row[i] = (gf / (1.0f + std::exp(-gf))) * uf * bf16_to_f32(suh_d[i]);
                    }
                    for (int blk = 0; blk < (I_local >> 7); ++blk) fwht128_inplace(row.data() + blk * 128);
                    float rmx = 0.0f;
                    for (float v : row) rmx = std::max(rmx, std::fabs(v));
                    const bool vok = std::isfinite(rmx) && rmx > 1e-12f;
                    const float sc = vok ? std::max(rmx * (1.0f / 127.0f), 1e-12f) : 1e-12f;
                    const float isc = vok ? (127.0f / rmx) : 0.0f;
                    ref_sx[kGuardRows + r] = sc;
                    for (int i = 0; i < I_local; ++i) {
                        const int q = vok ? std::max(-127, std::min(127, static_cast<int>(std::nearbyint(row[i] * isc)))) : 0;
                        ref_a8[static_cast<size_t>(kGuardRows + r) * I_local + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                    }
                }

                // Candidate: Pillar 3B 16-row-chunked fused verify_m16_gusu (0 B DRAM gate/up write).
                std::vector<uint8_t> got_a8(static_cast<size_t>(nr + 2 * kGuardRows) * I_local, kSentByteGot);
                std::vector<float> got_sx(static_cast<size_t>(nr + 2 * kGuardRows), kSentF32Got);
                for (int r_blk = 0; r_blk < nr; r_blk += 16) {
                    const int nr_b = std::min(nr - r_blk, 16);
                    std::vector<uint16_t> g_loc(static_cast<size_t>(nr_b) * I_local, 0u);
                    std::vector<uint16_t> u_loc(static_cast<size_t>(nr_b) * I_local, 0u);
                    run_verify_m16_kernel_cpu(
                        wg.data(), a8_g.data() + static_cast<size_t>(r_blk) * K, sx_g.data() + r_blk,
                        svh_g.data(), g_loc.data(), nr_b, K, I_local, I_local, I_local, 0, k_bits, 1, 1.0f, true);
                    run_verify_m16_kernel_cpu(
                        wu.data(), a8_u.data() + static_cast<size_t>(r_blk) * K, sx_u.data() + r_blk,
                        svh_u.data(), u_loc.data(), nr_b, K, I_local, I_local, I_local, 0, k_bits, 1, 1.0f, true);
                    for (int lr = 0; lr < nr_b; ++lr) {
                        std::vector<float> row(static_cast<size_t>(I_local));
                        for (int i = 0; i < I_local; ++i) {
                            const float gf = bf16_to_f32(g_loc[static_cast<size_t>(lr) * I_local + i]);
                            const float uf = bf16_to_f32(u_loc[static_cast<size_t>(lr) * I_local + i]);
                            row[i] = (gf / (1.0f + std::exp(-gf))) * uf * bf16_to_f32(suh_d[i]);
                        }
                        for (int blk = 0; blk < (I_local >> 7); ++blk) fwht128_inplace(row.data() + blk * 128);
                        float rmx = 0.0f;
                        for (float v : row) rmx = std::max(rmx, std::fabs(v));
                        const bool vok = std::isfinite(rmx) && rmx > 1e-12f;
                        const float sc = vok ? std::max(rmx * (1.0f / 127.0f), 1e-12f) : 1e-12f;
                        const float isc = vok ? (127.0f / rmx) : 0.0f;
                        got_sx[kGuardRows + r_blk + lr] = sc;
                        for (int i = 0; i < I_local; ++i) {
                            const int q = vok ? std::max(-127, std::min(127, static_cast<int>(std::nearbyint(row[i] * isc)))) : 0;
                            got_a8[static_cast<size_t>(kGuardRows + r_blk + lr) * I_local + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                        }
                    }
                }

                bool eq_ok = true, sent_ok = true;
                for (int r = 0; r < nr + 2 * kGuardRows; ++r) {
                    const bool live = (r >= kGuardRows && r < kGuardRows + nr);
                    if (live) {
                        if (f32_bits(ref_sx[r]) != f32_bits(got_sx[r])) eq_ok = false;
                        for (int i = 0; i < I_local; ++i) {
                            const size_t idx = static_cast<size_t>(r) * I_local + i;
                            if (ref_a8[idx] != got_a8[idx]) eq_ok = false;
                        }
                    } else {
                        if (f32_bits(ref_sx[r]) != f32_bits(kSentF32Ref) ||
                            f32_bits(got_sx[r]) != f32_bits(kSentF32Got)) sent_ok = false;
                        for (int i = 0; i < I_local; ++i) {
                            const size_t idx = static_cast<size_t>(r) * I_local + i;
                            if (ref_a8[idx] != kSentByteRef || got_a8[idx] != kSentByteGot) sent_ok = false;
                        }
                    }
                }
                check(eq_ok, "CPU model: Pillar 3B 16-row-chunked verify_m16_gusu matches 2-step model");
                check(sent_ok, "CPU model: Pillar 3B verify_m16_gusu software sentinel bounds intact");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 5: Production C++ Route Selection & XE_KROQ_NO_FUSE=1 Rollback
// ---------------------------------------------------------------------------
void test_m6_route_selection_and_rollback() {
    auto make_hdr = [](uint32_t n16, bool h128_out, uint32_t n_out, uint32_t n_pad) {
        XeFitqV4Header h{};
        h.magic = kKroqMagicKrq1;
        h.state_bits = 16u;
        h.n16 = n16;
        h.mask16 = 0u;
        h.n_out = n_out;
        h.n_pad = n_pad;
        h.k_in = 2048u;
        h.k_pad = 2048u;
        h.flags = kXeFitqV4FlagZeroSlm3600V1 | (h128_out ? kXeFitqV4FlagUseH128Out : 0u);
        return h;
    };

    XeFitqV4EnvFlags def_env{};
    XeFitqV4EnvFlags no_fuse_env{};
    no_fuse_env.no_fuse = true;
    XeFitqV4EnvFlags no_verify_env{};
    no_verify_env.no_verify_xmx = true;

    // 5a. Default-ON M6 routes: H_128 + k4/k3/k2 and plain k3 route to VerifyXmxM2_16 for M in [2,16].
    for (uint32_t n16 : {64u, 48u, 32u}) {
        const XeFitqV4Header h_h128 = make_hdr(n16, true, 512u, 512u);
        const XeFitqV4Header h_plain = make_hdr(n16, false, 512u, 512u);
        check(select_xefitq_v4_route(1, h_h128, Exl3PrefillDtype::Int8, false, def_env) == XeFitqV4Route::DecodeM1,
              "C++ routing: M=1 always selects DecodeM1");
        for (int m : {2, 3, 5, 7, 13, 16}) {
            XeFitqV4EnvFlags nob_env{}; nob_env.no_batch_xmx = true;
            check(select_xefitq_v4_route(m, h_h128, Exl3PrefillDtype::Int8, false, def_env) == XeFitqV4Route::DirectRegBatchXmx,
                  "C++ routing: default H128 k4/k3/k2 M in [2,16] stays on fast DirectRegBatchXmx");
            check(select_xefitq_v4_route(m, h_h128, Exl3PrefillDtype::Int8, false, nob_env) == XeFitqV4Route::VerifyXmxM2_16,
                  "C++ routing: no_batch_xmx H128 k4/k3/k2 M in [2,16] selects VerifyXmxM2_16");
            check(select_xefitq_v4_route(m, h_plain, Exl3PrefillDtype::Int8, false, def_env) == XeFitqV4Route::VerifyXmxM2_16,
                  "C++ routing: default-ON plain k4/k3/k2 M in [2,16] selects VerifyXmxM2_16");
            // XE_KROQ_NO_FUSE=1 disables M6 verify extensions (H_128 k4/k3/k2 and plain k3), falling back to DirectRegBatchXmx.
            check(select_xefitq_v4_route(m, h_h128, Exl3PrefillDtype::Int8, false, no_fuse_env) == XeFitqV4Route::DirectRegBatchXmx,
                  "C++ routing: XE_KROQ_NO_FUSE=1 rolls back H128 verify to DirectRegBatchXmx");
            const XeFitqV4Route expected_plain_nf = (n16 == 48u) ? XeFitqV4Route::DirectRegBatchXmx : XeFitqV4Route::VerifyXmxM2_16;
            check(select_xefitq_v4_route(m, h_plain, Exl3PrefillDtype::Int8, false, no_fuse_env) == expected_plain_nf,
                  "C++ routing: XE_KROQ_NO_FUSE=1 rolls back plain k3 verify while preserving legacy plain k4/k2");
            // XE_KROQ_NO_VERIFY_XMX=1 disables VerifyXmxM2_16 completely.
            check(select_xefitq_v4_route(m, h_plain, Exl3PrefillDtype::Int8, false, no_verify_env) == XeFitqV4Route::DirectRegBatchXmx,
                  "C++ routing: XE_KROQ_NO_VERIFY_XMX=1 disables VerifyXmxM2_16");
        }
        // M > 16 never enters VerifyXmxM2_16.
        for (int m : {17, 32}) {
            check(select_xefitq_v4_route(m, h_h128, Exl3PrefillDtype::Int8, false, def_env) == XeFitqV4Route::DirectRegBatchXmx,
                  "C++ routing: M in [17,32] selects DirectRegBatchXmx (not VerifyXmxM2_16)");
        }
    }

    // 5b. Fail-closed guard: unaligned H_128 (n_pad % 128 != 0) or tail (n_out != n_pad) never enters VerifyXmxM2_16.
    const XeFitqV4Header h_unaligned = make_hdr(64u, true, 192u, 192u);
    check(select_xefitq_v4_route(8, h_unaligned, Exl3PrefillDtype::Int8, false, def_env) == XeFitqV4Route::L2StripS8S8,
          "C++ routing: fail-closed unaligned H128 (n_pad%128!=0) falls back to L2StripS8S8");
    const XeFitqV4Header h_tail = make_hdr(64u, true, 500u, 512u);
    check(select_xefitq_v4_route(8, h_tail, Exl3PrefillDtype::Int8, false, def_env) == XeFitqV4Route::DirectRegBatchXmx,
          "C++ routing: fail-closed tail (n_out!=n_pad) bypasses VerifyXmxM2_16");
}

} // namespace

int main() {
    test_verify_xmx_m2_16_parity_and_oob();
    test_quad_dec_m1_and_splitk_epilogue();
    test_moe_m1_prerot_and_shared_fold();
    test_pillar3b_verify_m16_gusu();
    test_m6_route_selection_and_rollback();

    if (g_fail != 0) {
        std::fprintf(stderr, "test_kroq_m6_cpu: %d failure(s), %d passed\n", g_fail, g_pass);
        return 1;
    }
    std::printf("test_kroq_m6_cpu: ALL PASS (%d CPU model/decoder/routing checks; GPU kernel parity requires bench_kroq_m6_gpu)\n",
                g_pass);
    return 0;
}
