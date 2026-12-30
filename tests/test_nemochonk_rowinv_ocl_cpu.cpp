// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Row invariance of the NemoChonk decode kernels that a shared decode step of several slots reuses unchanged, run on
// the Intel OpenCL CPU runtime (no GPU is opened).
//
// A shared step above four rows (src/nemochonk_slot_rows.hpp) runs every projection and the routed MoE in chunks of
// M <= 4 rows, and every per-row kernel with M = batch rows. That is bit-exact against one session decoded alone
// only if, for each kernel the serial M = 1 decode uses, a row computed inside an M = 2..4 launch has the same bytes
// as the row computed alone. This test checks exactly that, kernel by kernel, including the routed MoE whose
// M = 1 path (per-pair w1/w2) and M = 2..4 path (grouped by expert) are different kernels.
//
//   g++ -std=c++20 -O2 tests/test_nemochonk_rowinv_ocl_cpu.cpp -lOpenCL -o /tmp/t && /tmp/t [kernels/nemochonk_ops.cl]
//
// Prints SKIP and exits 0 without an Intel CPU OpenCL runtime.

#include "nemochonk_ocl_cpu_harness.hpp"

#include <functional>

namespace {

using namespace nc_ocl;

std::vector<uint8_t> rand_fp8_vec(std::mt19937& rng, size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = rand_fp8(rng);
    return v;
}

// UE8M0 block scales near 2^0 (127 = 1.0) so FP8 dot products stay in a sane range.
std::vector<uint8_t> rand_ue8m0(std::mt19937& rng, size_t n, int lo = 118, int hi = 130) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = (uint8_t)(lo + (int)(rng() % (uint32_t)(hi - lo + 1)));
    return v;
}

// Packed E2M1 bytes (two 4-bit codes per byte): every code is a valid MXFP4 value.
std::vector<uint8_t> rand_u8(std::mt19937& rng, size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = (uint8_t)(rng() & 0xFF);
    return v;
}

// ---- GEMV family (run_linear with M <= 4) ----------------------------------------------------------------------
enum class Gemv { Bf16, Bf16F32, Bf16NarrowF32, Fp8, Fp8Narrow, Fp8SmallK, I8RowF32 };

const char* gemv_name(Gemv g) {
    switch (g) {
        case Gemv::Bf16: return "nc_bf16_gemv_bf16";
        case Gemv::Bf16F32: return "nc_bf16_gemv_bf16";
        case Gemv::Bf16NarrowF32: return "nc_bf16_narrow_gemv_f32";
        case Gemv::Fp8: return "nc_fp8_u8_gemv_bf16";
        case Gemv::Fp8Narrow: return "nc_fp8_narrow_gemv_bf16";
        case Gemv::Fp8SmallK: return "nc_fp8_smallk_gemv_bf16";
        case Gemv::I8RowF32: return "nc_i8_row_gemv";
    }
    return "";
}

void test_gemv(Cl& cl, Gemv kind, int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    const bool fp8 = kind == Gemv::Fp8 || kind == Gemv::Fp8Narrow || kind == Gemv::Fp8SmallK;
    const bool out_f32 = kind == Gemv::Bf16F32 || kind == Gemv::Bf16NarrowF32 || kind == Gemv::I8RowF32;
    const bool i8 = kind == Gemv::I8RowF32;
    const int a_stride = K + 64, c_stride = N + 24, c_col_off = 8;
    const size_t c_elem = out_f32 ? 4 : 2;
    const auto A = rand_vec(rng, (size_t)4 * a_stride, 1.0f, true);
    std::vector<uint8_t> W8, Wsc;
    std::vector<uint16_t> W16;
    std::vector<float> Wsc_f32;
    if (fp8) {
        W8 = rand_fp8_vec(rng, (size_t)N * K);
        Wsc = rand_ue8m0(rng, (size_t)N * (K / 32));
    } else if (i8) {  // INT8 per-row lm_head (the default NemoChonk head)
        W8 = rand_u8(rng, (size_t)N * K);
        Wsc_f32.resize((size_t)N);
        std::uniform_real_distribution<float> us(1e-4f, 1e-2f);
        for (auto& x : Wsc_f32) x = us(rng);
    } else {
        W16 = rand_vec(rng, (size_t)N * K, 0.05f, false);
    }
    Mem dW((fp8 || i8) ? cl.buf(W8.size(), W8.data()) : cl.buf(W16.size() * 2, W16.data()));
    Mem dWs(i8 ? cl.buf(Wsc_f32.size() * 4, Wsc_f32.data())
               : cl.buf(std::max<size_t>(Wsc.size(), 16), Wsc.empty() ? nullptr : Wsc.data()));
    Kern k(cl.kernel(gemv_name(kind)));

    auto launch = [&](const Mem& a, const Mem& c, int M) {
        switch (kind) {
            case Gemv::Bf16:
            case Gemv::Bf16F32:
                k.args(a, dW, c, M, N, K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
                cl.run(k.k, (size_t)(N + 7) / 8, 1, 128);
                break;
            case Gemv::Bf16NarrowF32:
                k.args(a, dW, c, M, N, K, a_stride, c_stride, c_col_off);
                cl.run(k.k, (size_t)N, 1, 64);
                break;
            case Gemv::Fp8:
            case Gemv::Fp8SmallK:
                k.args(a, dW, dWs, c, M, N, K, a_stride, c_stride, c_col_off);
                cl.run(k.k, (size_t)(N + 15) / 16, 1, 128);
                break;
            case Gemv::Fp8Narrow:
                k.args(a, dW, dWs, c, M, N, K, a_stride, c_stride, c_col_off);
                cl.run(k.k, (size_t)N, 1, 64);
                break;
            case Gemv::I8RowF32:
                k.args(a, dW, dWs, c, M, N, K, a_stride, c_stride, c_col_off, 1);
                cl.run(k.k, (size_t)(N + 15) / 16, 1, 128);
                break;
        }
    };

    const size_t c_row_bytes = (size_t)c_stride * c_elem;
    // Reference: each row alone (M = 1).
    std::vector<uint8_t> ref((size_t)4 * c_row_bytes, 0);
    for (int r = 0; r < 4; ++r) {
        Mem a1(cl.buf((size_t)a_stride * 2, A.data() + (size_t)r * a_stride));
        std::vector<uint8_t> zero(c_row_bytes, 0);
        Mem c1(cl.buf(c_row_bytes, zero.data()));
        launch(a1, c1, 1);
        cl.read(c1.m, ref.data() + (size_t)r * c_row_bytes, c_row_bytes);
    }
    for (int M = 2; M <= 4; ++M) {
        Mem a(cl.buf((size_t)M * a_stride * 2, A.data()));
        std::vector<uint8_t> zero((size_t)M * c_row_bytes, 0);
        Mem c(cl.buf(zero.size(), zero.data()));
        launch(a, c, M);
        std::vector<uint8_t> got(zero.size());
        cl.read(c.m, got.data(), got.size());
        for (int r = 0; r < M; ++r) {
            char what[96];
            std::snprintf(what, sizeof(what), "%s%s M=%d row %d", gemv_name(kind), out_f32 ? " f32" : "", M, r);
            expect_same(what, ref.data() + (size_t)r * c_row_bytes, got.data() + (size_t)r * c_row_bytes, c_row_bytes, 0);
        }
    }
    if (kind == Gemv::Fp8 && N % 8 == 0 && K % 256 == 0) {
        for (int M = 1; M <= 4; ++M) {
            std::string name = std::string(gemv_name(kind)) + "_full_m" + std::to_string(M);
            Kern full(cl.kernel(name.c_str()));
            Mem a(cl.buf((size_t)M * a_stride * 2, A.data()));
            std::vector<uint8_t> got((size_t)M * c_row_bytes, 0);
            Mem c(cl.buf(got.size(), got.data()));
            full.args(a, dW, dWs, c, M, N, K, a_stride, c_stride, c_col_off);
            cl.run(full.k, (size_t)N / 8, 1, 64);
            cl.read(c.m, got.data(), got.size());
            expect_same(name.c_str(), ref.data(), got.data(), got.size(), M);
        }
    }
    std::printf("  %-26s%s N=%-5d K=%-5d rows of M=2..4 == M=1\n", gemv_name(kind), out_f32 ? " (f32)" : "      ", N, K);
}

// ---- Router + routed MXFP4 MoE + latent reduce (run_moe, resident experts) --------------------------------------
void test_moe(Cl& cl, int E, int TK, int L, int I, int n_slots, uint32_t seed, bool all_same = false) {
    std::mt19937 rng(seed);
    const float clamp = 16.0f, routed_scale = 2.5f, eps = 1e-5f;
    std::uniform_real_distribution<float> ul(-4.0f, 4.0f);
    std::vector<float> logits((size_t)4 * E), bias((size_t)E);
    for (auto& x : logits) x = ul(rng);
    for (auto& x : bias) x = ul(rng) * 0.1f;
    // Rows 1 and 2 share most of their experts with row 0, so the grouped kernel really groups pairs.
    for (int e = 0; e < E; ++e) {
        logits[(size_t)1 * E + e] = logits[(size_t)e] + ul(rng) * 0.05f;
        logits[(size_t)2 * E + e] = logits[(size_t)e] + ul(rng) * 0.5f;
        // all_same: four copies of one prompt route to the same experts, so every grouped tile carries 4 rows
        if (all_same) logits[(size_t)3 * E + e] = logits[(size_t)e] + ul(rng) * 0.01f;
    }
    std::vector<int32_t> slot_map((size_t)E);
    for (int e = 0; e < E; ++e) slot_map[(size_t)e] = e % n_slots;
    const auto u = rand_vec(rng, (size_t)4 * L, 1.0f, false);
    const auto w1 = rand_u8(rng, (size_t)n_slots * I * (L / 2));
    const auto w1s = rand_ue8m0(rng, (size_t)n_slots * I * (L / 32), 120, 126);
    const auto w2 = rand_u8(rng, (size_t)n_slots * L * (I / 2));
    const auto w2s = rand_ue8m0(rng, (size_t)n_slots * L * (I / 32), 116, 122);
    const auto norm_w = rand_vec(rng, (size_t)L, 1.0f, false);

    Kern k_router(cl.kernel("nc_router_sigmoid_topk_f32"));
    Kern k_w1(cl.kernel("nc_mxfp4_moe_w1_relu2_bf16"));
    Kern k_w2(cl.kernel("nc_mxfp4_moe_w2_bf16"));
    Kern k_group(cl.kernel("nc_moe_group_small_m"));
    Kern k_w1g(cl.kernel("nc_mxfp4_moe_w1_small_grouped"));
    Kern k_w2g(cl.kernel("nc_mxfp4_moe_w2_small_grouped"));
    Kern k_red(cl.kernel("nc_moe_latent_reduce_rmsnorm_bf16"));

    Mem d_bias(cl.buf(bias.size() * 4, bias.data())), d_smap(cl.buf(slot_map.size() * 4, slot_map.data()));
    Mem d_w1(cl.buf(w1.size(), w1.data())), d_w1s(cl.buf(w1s.size(), w1s.data()));
    Mem d_w2(cl.buf(w2.size(), w2.data())), d_w2s(cl.buf(w2s.size(), w2s.data()));
    Mem d_nw(cl.buf(norm_w.size() * 2, norm_w.data()));

    struct Out {
        std::vector<int32_t> ids;
        std::vector<float> w;
        std::vector<uint16_t> h, y, lat;
    };
    // run_moe's routed part for M rows, choosing the kernels exactly as run_moe does (M == 1: per pair).
    auto run = [&](int M, int row0) {
        Out o;
        const int mk = M * TK;
        Mem d_lg(cl.buf((size_t)M * E * 4, logits.data() + (size_t)row0 * E));
        Mem d_ids(cl.buf((size_t)mk * 4)), d_w(cl.buf((size_t)mk * 4));
        k_router.args(d_lg, d_bias, d_ids, d_w, E, TK, routed_scale, 0);
        cl.run(k_router.k, (size_t)M, 1, 64);
        Mem d_u(cl.buf((size_t)M * L * 2, u.data() + (size_t)row0 * L));
        Mem d_h(cl.buf((size_t)mk * I * 2)), d_y(cl.buf((size_t)mk * L * 2));
        if (M == 1) {
            k_w1.args(d_u, d_ids, d_smap, d_w1, d_w1s, d_h, TK, I, L, clamp, 1.0f / clamp);
            cl.run(k_w1.k, (size_t)(I + 7) / 8, (size_t)mk, 64);
            k_w2.args(d_h, d_ids, d_smap, d_w2, d_w2s, d_y, L, I);
            cl.run(k_w2.k, (size_t)(L + 7) / 8, (size_t)mk, 64);
        } else {
            if (mk > 64) throw std::logic_error("grouped small-M MoE needs M * top_k <= 64");
            Mem d_tiles(cl.buf((size_t)mk * 3 * 4)), d_ptok(cl.buf((size_t)mk * 4)), d_pmk(cl.buf((size_t)mk * 4)),
                d_cnt(cl.buf(4));
            k_group.args(d_ids, d_smap, d_tiles, d_ptok, d_pmk, d_cnt, M, TK);
            cl.run(k_group.k, 1, 1, 64);
            const size_t gy = (size_t)std::min(mk, 36);
            k_w1g.args(d_u, d_tiles, d_ptok, d_pmk, d_cnt, d_w1, d_w1s, d_h, I, L, clamp, 1.0f / clamp);
            cl.run(k_w1g.k, (size_t)(I + 15) / 16, gy, 128);
            k_w2g.args(d_h, d_tiles, d_pmk, d_cnt, d_w2, d_w2s, d_y, L, I);
            cl.run(k_w2g.k, (size_t)(L + 7) / 8, gy, 64);
        }
        Mem d_lf(cl.buf((size_t)M * L * 4)), d_lb(cl.buf((size_t)M * L * 2));
        k_red.args(d_y, d_w, d_ids, d_nw, d_lf, d_lb, TK, L, eps, 0, 1, 1);
        cl.run(k_red.k, (size_t)M, 1, 256);
        o.ids.resize((size_t)mk);
        o.w.resize((size_t)mk);
        o.h.resize((size_t)mk * I);
        o.y.resize((size_t)mk * L);
        o.lat.resize((size_t)M * L);
        cl.read(d_ids.m, o.ids.data(), o.ids.size() * 4);
        cl.read(d_w.m, o.w.data(), o.w.size() * 4);
        cl.read(d_h.m, o.h.data(), o.h.size() * 2);
        cl.read(d_y.m, o.y.data(), o.y.size() * 2);
        cl.read(d_lb.m, o.lat.data(), o.lat.size() * 2);
        return o;
    };

    std::vector<Out> ref;
    for (int r = 0; r < 4; ++r) ref.push_back(run(1, r));
    int shared = 0;
    for (int k = 0; k < TK; ++k)
        for (int j = 0; j < TK; ++j) shared += ref[0].ids[(size_t)k] == ref[1].ids[(size_t)j];
    for (int M = 2; M <= 4; ++M) {
        const Out got = run(M, 0);
        for (int r = 0; r < M; ++r) {
            char what[64];
            std::snprintf(what, sizeof(what), "router ids M=%d row %d", M, r);
            expect_same(what, ref[(size_t)r].ids.data(), got.ids.data() + (size_t)r * TK, (size_t)TK * 4, 0);
            std::snprintf(what, sizeof(what), "router weights M=%d row %d", M, r);
            expect_same(what, ref[(size_t)r].w.data(), got.w.data() + (size_t)r * TK, (size_t)TK * 4, 0);
            std::snprintf(what, sizeof(what), "moe w1 h M=%d row %d", M, r);
            expect_same(what, ref[(size_t)r].h.data(), got.h.data() + (size_t)r * TK * I, (size_t)TK * I * 2, 0);
            std::snprintf(what, sizeof(what), "moe w2 y M=%d row %d", M, r);
            expect_same(what, ref[(size_t)r].y.data(), got.y.data() + (size_t)r * TK * L, (size_t)TK * L * 2, 0);
            std::snprintf(what, sizeof(what), "moe latent M=%d row %d", M, r);
            expect_same(what, ref[(size_t)r].lat.data(), got.lat.data() + (size_t)r * L, (size_t)L * 2, 0);
        }
    }
    std::printf("  router + MXFP4 MoE + reduce E=%d top%d L=%d I=%d%s: grouped M=2..4 == per-pair M=1 (%d experts shared by rows 0/1)\n",
                E, TK, L, I, all_same ? " (4 near-identical rows)" : "", shared);
}

// ---- Per-row kernels: wide residual read/write + RMSNorm, GDP gated RMSNorm --------------------------------------
void test_rowwise(Cl& cl, int D, int Hv, uint32_t seed) {
    std::mt19937 rng(seed);
    const int M = 4;
    const float eps = 1e-5f, max_forget = 0.1f;
    const auto streams0 = rand_vec(rng, (size_t)M * 3 * D, 1.0f, true);
    const auto upd = rand_vec(rng, (size_t)M * D, 1.0f, true);
    const auto ext = rand_vec(rng, (size_t)M * D, 1.0f, true);
    const auto lg = rand_vec(rng, 24, 2.0f, false);  // 5 x [3] logits; padded: Cl::buf copies >= 16 B
    const auto nw0 = rand_vec(rng, (size_t)D, 1.0f, false), nw1 = rand_vec(rng, (size_t)D, 1.0f, false);
    const int gate_stride = Hv * 64 + 40, gate_off = 24;
    const auto o_in = rand_vec(rng, (size_t)M * Hv * 64, 1.0f, true);
    const auto gate = rand_vec(rng, (size_t)M * gate_stride, 2.0f, false);
    const auto onw = rand_vec(rng, (size_t)Hv * 64, 1.0f, false);

    Kern k_r2(cl.kernel("nc_wide_read2_rmsnorm_bf16"));
    Kern k_wr2(cl.kernel("nc_wide_write_read2_rmsnorm_bf16"));
    Kern k_g(cl.kernel("nc_gdp_gated_rmsnorm_bf16"));
    Mem d_l0(cl.buf(6, lg.data())), d_l1(cl.buf(6, lg.data() + 3)), d_l2(cl.buf(6, lg.data() + 6)),
        d_l3(cl.buf(6, lg.data() + 9)), d_l4(cl.buf(6, lg.data() + 12));
    Mem d_nw0(cl.buf((size_t)D * 2, nw0.data())), d_nw1(cl.buf((size_t)D * 2, nw1.data())),
        d_onw(cl.buf(onw.size() * 2, onw.data()));

    struct Res { std::vector<uint16_t> a, b, streams, c, d, g; };
    auto run = [&](int rows, int row0) {
        Res r;
        Mem d_s(cl.buf((size_t)rows * 3 * D * 2, streams0.data() + (size_t)row0 * 3 * D));
        Mem d_u(cl.buf((size_t)rows * D * 2, upd.data() + (size_t)row0 * D));
        Mem d_e(cl.buf((size_t)rows * D * 2, ext.data() + (size_t)row0 * D));
        Mem d_a(cl.buf((size_t)rows * D * 2)), d_b(cl.buf((size_t)rows * D * 2)), d_c(cl.buf((size_t)rows * D * 2)),
            d_d(cl.buf((size_t)rows * D * 2));
        k_r2.args(d_s, d_l0, d_nw0, d_a, d_l1, d_nw1, d_b, D, eps);
        cl.run(k_r2.k, (size_t)rows, 1, 256);
        k_wr2.args(d_s, d_u, d_e, d_l2, d_l3, d_l4, d_nw0, d_c, d_l0, d_nw1, d_d, D, max_forget, eps, 1);
        cl.run(k_wr2.k, (size_t)rows, 1, 256);
        Mem d_o(cl.buf((size_t)rows * Hv * 64 * 2, o_in.data() + (size_t)row0 * Hv * 64));
        Mem d_gt(cl.buf((size_t)rows * gate_stride * 2, gate.data() + (size_t)row0 * gate_stride));
        Mem d_go(cl.buf((size_t)rows * Hv * 64 * 2));
        k_g.args(d_o, d_gt, d_onw, d_go, Hv, gate_stride, gate_off, eps);
        cl.run(k_g.k, (size_t)rows * Hv, 1, 64);
        r.a.resize((size_t)rows * D); r.b.resize(r.a.size()); r.c.resize(r.a.size()); r.d.resize(r.a.size());
        r.streams.resize((size_t)rows * 3 * D);
        r.g.resize((size_t)rows * Hv * 64);
        cl.read(d_a.m, r.a.data(), r.a.size() * 2);
        cl.read(d_b.m, r.b.data(), r.b.size() * 2);
        cl.read(d_c.m, r.c.data(), r.c.size() * 2);
        cl.read(d_d.m, r.d.data(), r.d.size() * 2);
        cl.read(d_s.m, r.streams.data(), r.streams.size() * 2);
        cl.read(d_go.m, r.g.data(), r.g.size() * 2);
        return r;
    };
    const Res all = run(M, 0);
    for (int r = 0; r < M; ++r) {
        const Res one = run(1, r);
        expect_same("wide_read2 out0", one.a.data(), all.a.data() + (size_t)r * D, (size_t)D * 2, r);
        expect_same("wide_read2 out1", one.b.data(), all.b.data() + (size_t)r * D, (size_t)D * 2, r);
        expect_same("wide_write_read2 streams", one.streams.data(), all.streams.data() + (size_t)r * 3 * D, (size_t)3 * D * 2, r);
        expect_same("wide_write_read2 out0", one.c.data(), all.c.data() + (size_t)r * D, (size_t)D * 2, r);
        expect_same("wide_write_read2 out1", one.d.data(), all.d.data() + (size_t)r * D, (size_t)D * 2, r);
        expect_same("gdp gated rmsnorm", one.g.data(), all.g.data() + (size_t)r * Hv * 64, (size_t)Hv * 64 * 2, r);
    }
    std::printf("  wide read2/write_read2 RMSNorm D=%d + GDP gated RMSNorm Hv=%d: rows of M=4 == M=1\n", D, Hv);
}


// The TP=2 P2P single-barrier MoE (forward_stage) launches the per-pair kernels over M * top_k pairs for any M > 4.
// Pairs are independent, so a row inside an M = 16 launch must equal the same row alone (M = 1, the serial path).
void test_moe_pairs_m16(Cl& cl, uint32_t seed) {
    std::mt19937 rng(seed);
    const int E = 512, TK = 10, L = 768, I = 4096, n_slots = 16, M = 16;
    const float clamp = 16.0f;
    std::vector<int32_t> slot_map((size_t)E), ids((size_t)M * TK);
    for (int e = 0; e < E; ++e) slot_map[(size_t)e] = e % n_slots;
    for (auto& x : ids) x = (int32_t)(rng() % (uint32_t)E);
    const auto u = rand_vec(rng, (size_t)M * L, 1.0f, false);
    const auto w1 = rand_u8(rng, (size_t)n_slots * I * (L / 2));
    const auto w1s = rand_ue8m0(rng, (size_t)n_slots * I * (L / 32), 120, 126);
    const auto w2 = rand_u8(rng, (size_t)n_slots * L * (I / 2));
    const auto w2s = rand_ue8m0(rng, (size_t)n_slots * L * (I / 32), 116, 122);
    Kern k_w1(cl.kernel("nc_mxfp4_moe_w1_relu2_bf16"));
    Kern k_w2(cl.kernel("nc_mxfp4_moe_w2_bf16"));
    Mem d_smap(cl.buf(slot_map.size() * 4, slot_map.data()));
    Mem d_w1(cl.buf(w1.size(), w1.data())), d_w1s(cl.buf(w1s.size(), w1s.data()));
    Mem d_w2(cl.buf(w2.size(), w2.data())), d_w2s(cl.buf(w2s.size(), w2s.data()));
    auto run = [&](int rows, int row0, std::vector<uint16_t>& y) {
        const int mk = rows * TK;
        Mem d_u(cl.buf((size_t)rows * L * 2, u.data() + (size_t)row0 * L));
        Mem d_ids(cl.buf((size_t)mk * 4, ids.data() + (size_t)row0 * TK));
        Mem d_h(cl.buf((size_t)mk * I * 2)), d_y(cl.buf((size_t)mk * L * 2));
        k_w1.args(d_u, d_ids, d_smap, d_w1, d_w1s, d_h, TK, I, L, clamp, 1.0f / clamp);
        cl.run(k_w1.k, (size_t)(I + 7) / 8, (size_t)mk, 64);
        k_w2.args(d_h, d_ids, d_smap, d_w2, d_w2s, d_y, L, I);
        cl.run(k_w2.k, (size_t)(L + 7) / 8, (size_t)mk, 64);
        y.resize((size_t)mk * L);
        cl.read(d_y.m, y.data(), y.size() * 2);
    };
    std::vector<uint16_t> all, one;
    run(M, 0, all);
    for (int r0 = 0; r0 < M; ++r0) {
        run(1, r0, one);
        expect_same("moe per-pair M=16 row", one.data(), all.data() + (size_t)r0 * TK * L, (size_t)TK * L * 2, r0);
    }
    std::printf("  MXFP4 MoE per-pair kernels (TP=2 inline path) I=%d: rows of M=16 == M=1\n", I);
}

// Remaining per-row kernels of the decode step: single-read wide residual, indexer LayerNorm + Q quantisation, and
// the two-stage vocabulary argmax over M rows.
void test_rowwise_more(Cl& cl, uint32_t seed) {
    std::mt19937 rng(seed);
    const int M = 5, D = 3072, n_idx = 4, kw_stride = 128 + n_idx, V = 4097, num_wg = 256;
    const float eps = 1e-5f;
    const auto streams0 = rand_vec(rng, (size_t)M * 3 * D, 1.0f, true);
    const auto upd = rand_vec(rng, (size_t)M * D, 1.0f, true);
    const auto lg = rand_vec(rng, 24, 2.0f, false);
    const auto nw = rand_vec(rng, (size_t)D, 1.0f, false), lnb = rand_vec(rng, (size_t)D, 0.1f, false);
    const auto x = rand_vec(rng, (size_t)M * D, 1.0f, true);
    const auto q = rand_vec(rng, (size_t)M * n_idx * 128, 1.0f, true);
    const auto kw = rand_vec(rng, (size_t)M * kw_stride, 1.0f, false);
    std::vector<float> logits((size_t)M * V);
    std::uniform_real_distribution<float> ul(-5.0f, 5.0f);
    for (auto& v : logits) v = ul(rng);
    logits[(size_t)1 * V + 7] = logits[(size_t)1 * V + 4000] = 99.0f;  // a tie: the smaller id must win in both

    Kern k_r(cl.kernel("nc_wide_read_rmsnorm_bf16")), k_wr(cl.kernel("nc_wide_write_read_rmsnorm_bf16"));
    Kern k_ln(cl.kernel("nc_layernorm_bf16")), k_qq(cl.kernel("nc_dsa_idx_q_quant_fp8"));
    Kern k_a1(cl.kernel("nc_argmax_f32_s1")), k_a2(cl.kernel("nc_argmax_f32_s2_val"));
    Mem d_l0(cl.buf(6, lg.data())), d_l1(cl.buf(6, lg.data() + 3)), d_l2(cl.buf(6, lg.data() + 6));
    Mem d_nw(cl.buf((size_t)D * 2, nw.data())), d_lnb(cl.buf((size_t)D * 2, lnb.data()));

    struct Res { std::vector<uint16_t> rd, streams, wr, ln; std::vector<uint8_t> qq; std::vector<float> ws; std::vector<int> tok; std::vector<float> val; };
    auto run = [&](int rows, int row0) {
        Res o;
        Mem d_s(cl.buf((size_t)rows * 3 * D * 2, streams0.data() + (size_t)row0 * 3 * D));
        Mem d_u(cl.buf((size_t)rows * D * 2, upd.data() + (size_t)row0 * D));
        Mem d_rd(cl.buf((size_t)rows * D * 2)), d_wr(cl.buf((size_t)rows * D * 2));
        k_r.args(d_s, d_l0, d_nw, d_rd, D, eps);
        cl.run(k_r.k, (size_t)rows, 1, 256);
        k_wr.args(d_s, d_u, d_u, d_l1, d_l2, d_l0, d_nw, d_wr, D, 0.1f, eps, 0);
        cl.run(k_wr.k, (size_t)rows, 1, 256);
        Mem d_x(cl.buf((size_t)rows * D * 2, x.data() + (size_t)row0 * D)), d_ln(cl.buf((size_t)rows * D * 2));
        k_ln.args(d_x, d_nw, d_lnb, d_ln, D, eps);
        cl.run(k_ln.k, (size_t)rows, 1, 256);
        Mem d_q(cl.buf((size_t)rows * n_idx * 128 * 2, q.data() + (size_t)row0 * n_idx * 128));
        Mem d_kw(cl.buf((size_t)rows * kw_stride * 2, kw.data() + (size_t)row0 * kw_stride));
        Mem d_qq(cl.buf((size_t)rows * n_idx * 128)), d_ws(cl.buf((size_t)rows * n_idx * 4));
        k_qq.args(d_q, d_kw, d_qq, d_ws, n_idx, kw_stride, 128, 0.0442f);
        cl.run(k_qq.k, (size_t)rows, (size_t)n_idx, 128);
        Mem d_lg(cl.buf((size_t)rows * V * 4, logits.data() + (size_t)row0 * V));
        Mem d_wv(cl.buf((size_t)rows * num_wg * 4)), d_wi(cl.buf((size_t)rows * num_wg * 4));
        Mem d_tok(cl.buf((size_t)rows * 4)), d_val(cl.buf((size_t)rows * 4));
        k_a1.args(d_lg, d_wv, d_wi, V, num_wg);
        cl.run(k_a1.k, (size_t)num_wg, (size_t)rows, 256);
        k_a2.args(d_wv, d_wi, d_tok, d_val, num_wg);
        cl.run(k_a2.k, (size_t)rows, 1, 256);
        o.rd.resize((size_t)rows * D); o.wr.resize(o.rd.size()); o.ln.resize(o.rd.size());
        o.streams.resize((size_t)rows * 3 * D); o.qq.resize((size_t)rows * n_idx * 128); o.ws.resize((size_t)rows * n_idx);
        o.tok.resize((size_t)rows); o.val.resize((size_t)rows);
        cl.read(d_rd.m, o.rd.data(), o.rd.size() * 2);
        cl.read(d_wr.m, o.wr.data(), o.wr.size() * 2);
        cl.read(d_s.m, o.streams.data(), o.streams.size() * 2);
        cl.read(d_ln.m, o.ln.data(), o.ln.size() * 2);
        cl.read(d_qq.m, o.qq.data(), o.qq.size());
        cl.read(d_ws.m, o.ws.data(), o.ws.size() * 4);
        cl.read(d_tok.m, o.tok.data(), o.tok.size() * 4);
        cl.read(d_val.m, o.val.data(), o.val.size() * 4);
        return o;
    };
    const Res all = run(M, 0);
    for (int r0 = 0; r0 < M; ++r0) {
        const Res one = run(1, r0);
        expect_same("wide_read rmsnorm", one.rd.data(), all.rd.data() + (size_t)r0 * D, (size_t)D * 2, r0);
        expect_same("wide_write_read streams", one.streams.data(), all.streams.data() + (size_t)r0 * 3 * D, (size_t)3 * D * 2, r0);
        expect_same("wide_write_read rmsnorm", one.wr.data(), all.wr.data() + (size_t)r0 * D, (size_t)D * 2, r0);
        expect_same("indexer layernorm", one.ln.data(), all.ln.data() + (size_t)r0 * D, (size_t)D * 2, r0);
        expect_same("indexer q quant", one.qq.data(), all.qq.data() + (size_t)r0 * n_idx * 128, (size_t)n_idx * 128, r0);
        expect_same("indexer q weights", one.ws.data(), all.ws.data() + (size_t)r0 * n_idx, (size_t)n_idx * 4, r0);
        expect_same("argmax token", one.tok.data(), all.tok.data() + r0, 4, r0);
        expect_same("argmax value", one.val.data(), all.val.data() + r0, 4, r0);
    }
    if (all.tok[1] != 7) {
        std::printf("  [FAIL] argmax tie: expected token 7, got %d\n", all.tok[1]);
        ++g_fail;
    }
    std::printf("  wide read/write_read, indexer layernorm + q quant, argmax s1/s2_val (with a tie): rows of M=%d == M=1\n", M);
}

// In-test negative controls: a perturbed copy of a kernel must be caught.
void run_negative_controls(Cl& cl, const std::string& src) {
    struct Ctl { const char* name; std::string mutated; std::function<void()> run; };
    std::string grouped = src;
    {   // perturb every BF16 store of the grouped small-M w2 kernel
        const size_t k = grouped.find("kernel void nc_mxfp4_moe_w2_small_grouped(");
        const size_t end = grouped.find("\n}\n", k);
        std::string body = grouped.substr(k, end - k);
        size_t at = 0;
        int n = 0;
        while ((at = body.find("nc_f2bf(", at)) != std::string::npos) {
            const size_t close = body.find(')', at);
            const std::string arg = body.substr(at + 8, close - (at + 8));
            body.replace(at, close - at + 1, "nc_f2bf(" + arg + " * 1.0000001f)");
            at += 8;
            ++n;
        }
        if (n == 0) throw std::runtime_error("negative control: no stores found in the grouped w2 kernel");
        grouped = grouped.substr(0, k) + body + grouped.substr(end);
    }
    const std::vector<Ctl> ctls = {
        {"grouped small-M MoE w2 stores x(1+1e-7)", grouped,
         [&] { for (uint32_t sd = 0; sd < 12; ++sd) test_moe(cl, 512, 10, 768, 512, (sd & 1) ? 6 : 24, 100u + sd); }},
        {"BF16 GEMV multi-row reduction x(1+1e-7)",
         mutate_kernel(src, "nc_bf16_gemv_bf16", "float t1 = sub_group_reduce_add(acc1);", "float t1 = sub_group_reduce_add(acc1 * 1.0000001f);"),
         [&] { test_gemv(cl, Gemv::Bf16F32, 136, 3072, 2u); }},
    };
    for (const auto& c : ctls) {
        cl.build(c.mutated);
        const int base = g_fail;
        g_quiet = true;
        std::printf("  negative control '%s':\n", c.name);
        c.run();
        g_quiet = false;
        const int caught = g_fail - base;
        g_fail = base;
        if (caught > 0) std::printf("    -> caught (%d mismatching comparisons)\n", caught);
        else { std::printf("  [FAIL] negative control '%s' was NOT detected\n", c.name); ++g_fail; }
    }
    cl.build(src);
}
} // namespace

int main(int argc, char** argv) {
    const std::string cl_path = nemochonk_cl_path(argc, argv, __FILE__);
    if (!restrict_to_cpu_icd()) {
        return skip_or_fail("no Intel CPU OpenCL runtime (libintelocl) registered");
    }
    try {
        Cl cl;
        const std::string src = read_file(cl_path);
        if (!cl.init(src)) {
            return skip_or_fail("no OpenCL CPU device");
        }
        char name[256] = {};
        clGetDeviceInfo(cl.dev, CL_DEVICE_NAME, sizeof(name), name, nullptr);
        std::printf("[nemochonk row invariance / OpenCL %s] %s\n", ocl_test_on_gpu() ? "GPU" : "CPU", name);
        // Nano shapes (dim 3072): GDP/DSA projections, shared expert, router, lm_head-sized rows.
        test_gemv(cl, Gemv::Bf16, 200, 3072, 1u);
        test_gemv(cl, Gemv::Bf16F32, 136, 3072, 2u);
        test_gemv(cl, Gemv::Bf16NarrowF32, 512, 3072, 3u);
        test_gemv(cl, Gemv::Fp8, 300, 3072, 4u);
        test_gemv(cl, Gemv::Fp8, 96, 4096, 5u);
        test_gemv(cl, Gemv::Fp8, 1032, 3072, 501u);
        test_gemv(cl, Gemv::Fp8, 1032, 1280, 502u);  // five 256-wide input tiles
        test_gemv(cl, Gemv::Fp8Narrow, 768, 3072, 6u);
        test_gemv(cl, Gemv::Fp8SmallK, 1000, 768, 7u);
        test_gemv(cl, Gemv::I8RowF32, 2050, 3072, 8u);   // lm_head shard rows
        // BF16 outputs absorb most sub-ULP arithmetic changes, so the MoE runs over many seeds (~1M compared
        // values) to give a reordered reduction a real chance to cross a rounding boundary somewhere.
        for (uint32_t sd = 0; sd < 12; ++sd) test_moe(cl, 512, 10, 768, 512, (sd & 1) ? 6 : 24, 100u + sd);
        for (uint32_t sd = 0; sd < 6; ++sd) test_gemv(cl, Gemv::Bf16, 512, 3072, 200u + sd);
        test_gemv(cl, Gemv::Bf16, 132, 3072, 210u);   // indexer wk|weights_proj width: N not a multiple of 8
        test_gemv(cl, Gemv::Fp8, 132, 3072, 211u);
        for (uint32_t sd = 0; sd < 2; ++sd) test_moe(cl, 512, 10, 768, 4096, 24, 300u + sd);        // real Nano I
        for (uint32_t sd = 0; sd < 2; ++sd) test_moe(cl, 512, 10, 768, 4096, 24, 310u + sd, true);  // 4-row tiles
        test_moe_pairs_m16(cl, 320u);
        test_rowwise_more(cl, 330u);
        test_rowwise(cl, 3072, 12, 21u);
        run_negative_controls(cl, src);
    } catch (const std::exception& e) {
        std::printf("[FAIL] %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("[FAIL] %d mismatching comparisons\n", g_fail);
        return 1;
    }
    std::printf("[PASS] NemoChonk decode kernels are row-invariant for M = 1..4\n");
    return 0;
}
