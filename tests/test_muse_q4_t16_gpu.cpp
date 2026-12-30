// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Byte parity of the Muse Glimmer INT4 projection kernels: tiles with inline scales, plain tiles, and the prefill strip
// path against the row-major M <= 16 kernels.
//
// g++ -std=c++20 -O2 -mf16c -Isrc tests/test_muse_q4_t16_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_muse_t16
// ./check_muse_t16 <kernel_directory> [device_index]

#include "l0_runtime.hpp"
#include "muse_q4_strip.hpp"
#include "nc_dflash_layout.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace xe2;

constexpr uint16_t kSentinel = 0xa5c3;
constexpr int kMaxM = 32;
constexpr int kZeroRow = 1, kMaxRow = 2;       // activation rows with fixed content
constexpr int kStripM = 300;                   // rows of the prefill GEMM cases
constexpr size_t kTileWords = 528, kStripWords = 1056; // MG_T16S_GROUP, MG_STRIP_GROUP

template<class T>
struct DeviceBuffer {
    L0Runtime& rt;
    size_t bytes;
    T* data;
    DeviceBuffer(L0Runtime& rt, size_t count)
        : rt(rt), bytes(count * sizeof(T)), data(static_cast<T*>(rt.alloc_device(bytes, 64))) {}
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { rt.free_device(data, bytes); }
};

struct Kernels {
    ze_kernel_handle_t quant, gemv, xmx, xmx32, strip, gemm, gemm_sm, plain_xmx16, repack, t16_gemv, t16_xmx, t16_xmx16, t16_strip;
};

uint16_t half_bits(float f) { return (uint16_t)_cvtss_sh(f, 0); }
float half_value(uint16_t h) { return _cvtsh_ss(h); }
uint16_t bf16_bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t)(b >> 16); }

// [G, N] scales or offsets. One entry in eight is a corner case: signed zero, smallest / largest subnormal, a negative
// value. The largest finite halves (and with nonfinite also Inf / NaN) stay in every fourth column, because one such
// group swamps the running FP32 sum and would hide a changed accumulation order in all the others.
std::vector<uint16_t> random_halves(std::mt19937_64& rng, size_t groups, int N, float lo, float hi, bool nonfinite) {
    static constexpr uint16_t corner[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x94d2, 0x7bff, 0xfbff,
                                          0x7c00, 0xfc00, 0x7e00};
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<uint16_t> v(groups * (size_t)N);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint64_t r = rng();
        const size_t kinds = (i % (size_t)N) % 4 != 3 ? 7 : nonfinite ? 12 : 9;
        v[i] = (r & 7) ? half_bits(u(rng)) : corner[(r >> 8) % kinds];
    }
    return v;
}

template<class T>
void require_same(const std::vector<T>& want, const std::vector<T>& got, const std::string& what) {
    if (want.size() == got.size() && std::memcmp(want.data(), got.data(), want.size() * sizeof(T)) == 0) return;
    size_t bad = 0, first = want.size();
    for (size_t i = 0; i < want.size(); ++i) {
        if (want[i] == got[i]) continue;
        if (!bad++) first = i;
    }
    std::fprintf(stderr, "%s: %zu of %zu differ, first at %zu: old=%x new=%x\n", what.c_str(), bad, want.size(), first,
                 (unsigned)want[first], (unsigned)got[first]);
    throw std::runtime_error("INT4 projection output differs from the reference path");
}

size_t check(L0Runtime& rt, const Kernels& k, int N, int K, uint64_t seed, bool nonfinite) {
    std::mt19937_64 rng(seed * 1000003 + (uint64_t)N * 131 + (uint64_t)K);
    const std::string tag = "N=" + std::to_string(N) + " K=" + std::to_string(K) + " seed=" + std::to_string(seed) +
                            (nonfinite ? " nonfinite" : "");
    const size_t wb = (size_t)N * K / 2, G = (size_t)K / 256;

    std::vector<uint8_t> weights(wb);
    for (size_t i = 0; i < wb; i += 8) { const uint64_t r = rng(); std::memcpy(&weights[i], &r, 8); }
    std::fill_n(weights.begin(), K / 2, uint8_t(0xff));            // row 0: all 15, largest group dots on kMaxRow
    std::fill_n(weights.begin() + K / 2, K / 2, uint8_t(0x00));    // row 1: all 0
    const auto scales = random_halves(rng, G, N, 0.001f, 0.01f, nonfinite);
    const auto offsets = random_halves(rng, G, N, -8.0f, 8.0f, nonfinite);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> x((size_t)kStripM * K);
    for (auto& e : x) e = bf16_bits(nd(rng));
    for (int c = 0; c < K; ++c) {
        x[(size_t)kZeroRow * K + c] = 0;
        x[(size_t)kMaxRow * K + c] = bf16_bits(((c / 256) % 3 == 0 || (c & 1)) ? 64.0f : -64.0f); // all +/-127 as int8
    }
    if (nonfinite) std::fill_n(x.begin() + (size_t)3 * K, K, uint16_t(0x7f7f)); // largest finite BF16: scale overflows half

    DeviceBuffer<uint8_t> w(rt, wb), plain(rt, wb);
    DeviceBuffer<uint32_t> wt(rt, (size_t)N / 16 * G * kTileWords);
    DeviceBuffer<uint16_t> sc(rt, scales.size()), off(rt, offsets.size()), dx(rt, x.size()), dsc(rt, kStripM + 32);
    DeviceBuffer<int8_t> dxi(rt, x.size());
    DeviceBuffer<float> dgs(rt, (size_t)kStripM * (G + 1));
    DeviceBuffer<uint16_t> out(rt, (size_t)(kMaxM + 1) * N); // one guard row behind M = 32
    L0Runtime::DmaUnwindGuard drain(rt);
    rt.h2d(w.data, weights.data(), w.bytes);
    rt.h2d(sc.data, scales.data(), sc.bytes);
    rt.h2d(off.data, offsets.data(), off.bytes);
    rt.h2d(dx.data, x.data(), dx.bytes);
    rt.sync();
    size_t cases = 0;

    { // Load-time tiles against the host layout: 512 weight words, then 16 (scale, offset) half pairs per group.
        std::vector<uint32_t> tiles(wb / 4), want((size_t)N / 16 * G * kTileWords), got(want.size());
        nc_dflash_q4_t16(tiles, weights, N, K);
        rt.h2d(plain.data, tiles.data(), plain.bytes);
        for (size_t t = 0; t < (size_t)N / 16; ++t) {
            for (size_t g = 0; g < G; ++g) {
                uint32_t* dst = &want[(t * G + g) * kTileWords];
                std::copy_n(&tiles[(t * G + g) * 512], 512, dst);
                for (size_t i = 0; i < 16; ++i) {
                    const size_t gn = g * (size_t)N + t * 16 + i;
                    dst[512 + i] = (uint32_t)scales[gn] | ((uint32_t)offsets[gn] << 16);
                }
            }
        }
        if (wt.bytes != muse_q4_tiled_bytes(N, K) || wt.bytes != wb + sc.bytes + off.bytes)
            throw std::runtime_error(tag + ": tile size");
        rt.launch(k.repack, (uint32_t)N / 16, (uint32_t)G, 1, 16, 1, 1, w.data, sc.data, off.data, wt.data, K, N);
        rt.d2h(got.data(), wt.data, wt.bytes);
        rt.sync();
        require_same(want, got, tag + " repack");
        ++cases;
        // The engine rebuilds in place through a bounce buffer: one tile per chunk (small shapes), several, and all at once.
        const size_t scale_b = sc.bytes + off.bytes, tile_b = G * kTileWords * 4, tiles_n = (size_t)N / 16;
        for (size_t chunk : {size_t(1), size_t(7), tiles_n}) {
            if (tiles_n / chunk > 600) continue;
            DeviceBuffer<uint8_t> bounce(rt, scale_b + chunk * tile_b + 64);
            rt.d2d(wt.data, w.data, wb);
            rt.d2d((uint8_t*)wt.data + wb, sc.data, sc.bytes);
            rt.d2d((uint8_t*)wt.data + wb + sc.bytes, off.data, off.bytes);
            if (muse_q4_tile_in_place(rt, k.repack, wt.data, N, K, bounce.data, scale_b + tile_b - 1) ||
                !muse_q4_tile_in_place(rt, k.repack, wt.data, N, K, bounce.data, bounce.bytes))
                throw std::runtime_error(tag + ": bounce size check");
            rt.d2h(got.data(), wt.data, wt.bytes);
            rt.sync();
            require_same(want, got, tag + " in place, tiles per chunk=" + std::to_string(chunk));
            ++cases;
        }
    }

    // Strip dequant: whole or first strip, a nonzero n_begin, and a row count that leaves subgroups idle.
    const int strips[3][2] = {{0, std::min(N, 1024)}, {N - std::min(N / 2, 1024), std::min(N / 2, 1024)}, {16, 16}};
    for (const auto& s : strips) {
        const int nb = s[0], nc = s[1];
        const size_t live = (size_t)nc / 16 * G * kStripWords;
        const std::vector<uint32_t> blank(live + 128, 0xa5c3a5c3u); // 128 guard words behind the strip
        DeviceBuffer<uint32_t> strip(rt, blank.size());
        std::vector<uint32_t> want(blank), got(blank), first_path;
        for (size_t t = 0; t < (size_t)nc / 16; ++t) {
            for (size_t g = 0; g < G; ++g) {
                uint32_t* dst = &want[(t * G + g) * kStripWords];
                for (size_t i = 0; i < 16; ++i) {
                    const size_t row = (size_t)nb + t * 16 + i;
                    for (size_t c = 0; c < 256; ++c) { // int8 VNNI: [64 four-column steps][16 rows]
                        const uint8_t b = weights[row * (K / 2) + g * 128 + c / 2];
                        reinterpret_cast<uint8_t*>(&dst[c / 4 * 16 + i])[c % 4] = (c & 1) ? b >> 4 : b & 15;
                    }
                    const float sc_w = half_value(scales[g * (size_t)N + row]);
                    const float sc_off = sc_w * half_value(offsets[g * (size_t)N + row]);
                    std::memcpy(&dst[1024 + i], &sc_w, 4);
                    std::memcpy(&dst[1040 + i], &sc_off, 4);
                }
            }
        }
        const std::string what = tag + " strip n_begin=" + std::to_string(nb) + " n_cnt=" + std::to_string(nc);
        const auto verify = [&](const char* name) {
            rt.d2h(got.data(), strip.data, strip.bytes);
            rt.sync();
            if (nonfinite) { // NaN payloads may differ between host and GPU: compare the two GPU paths with each other
                if (first_path.empty()) { first_path = got; return; }
                require_same(first_path, got, what + name);
            } else {
                require_same(want, got, what + name);
            }
            if (!std::equal(got.begin() + (ptrdiff_t)live, got.end(), blank.begin()))
                throw std::runtime_error(what + name + ": wrote behind the strip");
            ++cases;
        };
        rt.h2d(strip.data, blank.data(), strip.bytes);
        rt.launch(k.strip, (uint32_t)(nc + 63) / 64, (uint32_t)G, 1, 64, 1, 1, w.data, sc.data, off.data, strip.data,
                  nb, nc, K, N);
        verify(" row-major");
        rt.h2d(strip.data, blank.data(), strip.bytes);
        rt.launch(k.t16_strip, (uint32_t)(nc + 63) / 64, (uint32_t)G, 1, 64, 1, 1, wt.data, strip.data, nb, nc, K);
        verify(" tiles");
    }

    const std::vector<uint16_t> blank((size_t)(kMaxM + 1) * N, kSentinel);
    std::vector<uint16_t> want(blank), got(blank);
    const auto run = [&](ze_kernel_handle_t h, uint32_t groups, uint32_t rows, uint32_t local, const void* weight, bool inline_sc, int M,
                         std::vector<uint16_t>& dst) {
        rt.h2d(out.data, blank.data(), out.bytes);
        if (inline_sc) rt.launch(h, groups, rows, 1, local, 1, 1, dxi.data, dsc.data, dgs.data, weight, out.data, M, K, N);
        else rt.launch(h, groups, rows, 1, local, 1, 1, dxi.data, dsc.data, dgs.data, weight, sc.data, off.data, out.data, M, K, N);
        rt.d2h(dst.data(), out.data, out.bytes);
        rt.sync();
    };
    const auto compare = [&](int M, int row, const char* name) {
        const std::string what = tag + " M=" + std::to_string(M) + " row=" + std::to_string(row) + " " + name;
        require_same(want, got, what);
        if (!std::equal(got.begin() + (ptrdiff_t)((size_t)M * N), got.end(), blank.begin()))
            throw std::runtime_error(what + ": wrote behind row M");
        ++cases;
    };
    for (int M : {1, 2, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32}) {
        // M = 1 visits the random, zero, max (and overflow) rows one by one; larger M start at row 0.
        for (int row = 0; row < (M == 1 ? 4 : 1); ++row) {
            rt.launch(k.quant, (uint32_t)M, 1, 1, 256, 1, 1, dx.data + (size_t)row * K, dxi.data, dsc.data, dgs.data, M, K);
            if (M == 1) run(k.gemv, (uint32_t)(N + 15) / 16, 1, 128, w.data, false, M, want);
            else run(M <= 16 ? k.xmx : k.xmx32, (uint32_t)(N + 63) / 64, 1, 64, w.data, false, M, want);
            // The engine uses the GEMV for M = 1 up to K = 32768 and the XMX kernel for everything else.
            if (M == 1 && K <= 32768) {
                run(k.t16_gemv, (uint32_t)(N + 15) / 16, 1, 128, wt.data, true, M, got);
                compare(M, row, "t16_gemv");
            }
            run(k.t16_xmx, (uint32_t)(N + 31) / 32, (uint32_t)(M + 15) / 16, 64, wt.data, true, M, got);
            compare(M, row, "t16_m8x2");
            if (M > 16) { // the engine's choice for 17..32 rows
                run(k.t16_xmx16, (uint32_t)(N + 63) / 64, (uint32_t)(M + 15) / 16, 64, wt.data, true, M, got);
                compare(M, row, "t16_m16");
                run(k.plain_xmx16, (uint32_t)(N + 63) / 64, (uint32_t)(M + 15) / 16, 64, plain.data, false, M, got);
                compare(M, row, "plain_m16");
            }
        }
    }

    // Prefill: strip dequant + GEMM over several strips, both group sizes and both weight layouts, against the M <= 16
    // kernel run on 16-row windows of the same activations.
    std::vector<uint16_t> ref((size_t)kStripM * N);
    DeviceBuffer<uint16_t> pre(rt, (size_t)(kStripM + 1) * N);
    for (int r = 0; r < kStripM; r += 16) {
        const int m = std::min(16, kStripM - r);
        rt.launch(k.quant, (uint32_t)m, 1, 1, 256, 1, 1, dx.data + (size_t)r * K, dxi.data, dsc.data, dgs.data, m, K);
        rt.launch(k.xmx, (uint32_t)(N + 63) / 64, 1, 1, 64, 1, 1, dxi.data, dsc.data, dgs.data, w.data, sc.data, off.data,
                  pre.data + (size_t)r * N, m, K, N);
    }
    rt.d2h(ref.data(), pre.data, ref.size() * 2);
    rt.sync();
    const int strip_n = std::min((N + 127) / 128 * 128, 640);
    DeviceBuffer<uint32_t> strip(rt, muse_q4_strip_buffer_bytes((size_t)strip_n * K) / 4);
    const std::vector<uint16_t> clean((size_t)(kStripM + 1) * N, kSentinel);
    for (int M : {17, 33, 64, 100, 129, kStripM}) {
        rt.launch(k.quant, (uint32_t)M, 1, 1, 256, 1, 1, dx.data, dxi.data, dsc.data, dgs.data, M, K);
        for (int variant = 0; variant < 4; ++variant) {
            const bool tiled = variant & 1, small = variant & 2;
            rt.h2d(pre.data, clean.data(), pre.bytes);
            for (int nb = 0; nb < N; nb += strip_n) {
                const int nc = std::min(strip_n, N - nb);
                const uint32_t gx = (uint32_t)(nc + 63) / 64;
                if (tiled) rt.launch(k.t16_strip, gx, (uint32_t)G, 1, 64, 1, 1, wt.data, strip.data, nb, nc, K);
                else rt.launch(k.strip, gx, (uint32_t)G, 1, 64, 1, 1, w.data, sc.data, off.data, strip.data, nb, nc, K, N);
                const int rows = small ? 64 : 128;
                rt.launch(small ? k.gemm_sm : k.gemm, (uint32_t)(nc + 127) / 128, (uint32_t)((M + rows - 1) / rows), 1,
                          (uint32_t)rows * 2, 1, 1, dxi.data, dsc.data, dgs.data, strip.data, pre.data, M, nc, K, N, nb);
            }
            std::vector<uint16_t> out_rows((size_t)(M + 1) * N);
            rt.d2h(out_rows.data(), pre.data, out_rows.size() * 2);
            rt.sync();
            const std::string what = tag + " prefill M=" + std::to_string(M) + (tiled ? " tiles" : " row-major") +
                                     (small ? " 64-row groups" : " 128-row groups");
            if (!std::all_of(out_rows.begin() + (ptrdiff_t)((size_t)M * N), out_rows.end(), [](uint16_t v) { return v == kSentinel; }))
                throw std::runtime_error(what + ": wrote behind row M");
            out_rows.resize((size_t)M * N);
            require_same(std::vector<uint16_t>(ref.begin(), ref.begin() + (ptrdiff_t)out_rows.size()), out_rows, what);
            ++cases;
        }
    }
    return cases;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s KERNEL_DIR [DEVICE_INDEX]\n", argv[0]);
        return 2;
    }
    try {
        L0Runtime rt(argc == 3 ? std::atoi(argv[2]) : 0);
        const auto mod = rt.load_module(argv[1], "muse_glimmer_ops_decode128",
                                        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");
        const auto mod256 = rt.load_module(argv[1], "muse_glimmer_ops",
                                           "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        const Kernels k{rt.get_kernel(mod, "mg_act_quant_i8"),              rt.get_kernel(mod, "mg_q4_gemv_2r_i8_bf16"),
                        rt.get_kernel(mod, "mg_q4_xmx_m16_i8_bf16"),        rt.get_kernel(mod, "mg_q4_xmx_m32_i8_bf16"),
                        rt.get_kernel(mod, "mg_q4_strip_dequant_sc_i8"),    rt.get_kernel(mod256, "mg_dp_gemm_sc_i8"),
                        rt.get_kernel(mod256, "mg_dp_gemm_sc_i8_sm"),       rt.get_kernel(mod, "mg_q4_t16_xmx_m16_i8_bf16"),
                        rt.get_kernel(mod, "mg_q4_t16s_repack"),            rt.get_kernel(mod, "mg_q4_t16s_gemv_i8_bf16"),
                        rt.get_kernel(mod, "mg_q4_t16s_xmx_m8x2_i8_bf16"),  rt.get_kernel(mod, "mg_q4_t16s_xmx_m16_i8_bf16"),
                        rt.get_kernel(mod, "mg_q4_t16s_strip_dequant_i8")};
        // qkvg, o, gate|up, down, drafter fc (K > 32768), and small shapes with idle subgroups and odd group counts.
        const int shapes[][2] = {{8704, 6656}, {6656, 4096}, {39936, 6656}, {6656, 19968}, {6656, 33280},
                                 {32, 256},    {32, 2304},   {96, 2304}};
        size_t cases = 0;
        for (const auto& s : shapes) {
            size_t n = 0;
            for (uint64_t seed : {1, 2, 3, 4, 5}) n += check(rt, k, s[0], s[1], seed, false);
            std::printf("[PASS] N=%-5d K=%-5d %zu cases byte-identical\n", s[0], s[1], n);
            std::fflush(stdout);
            cases += n;
        }
        for (uint64_t seed : {1, 2, 3, 4, 5}) cases += check(rt, k, 96, 2304, seed, true);
        std::printf("PASS: Muse INT4 projection kernels match the row-major M <= 16 kernels byte for byte (%zu cases)\n", cases);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
