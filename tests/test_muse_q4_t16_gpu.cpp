// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Byte parity of the tiled Muse Glimmer INT4 projection kernels with the row-major kernels they replace.
//
// g++ -std=c++20 -O2 -mf16c -Isrc tests/test_muse_q4_t16_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_muse_t16
// ./check_muse_t16 <kernel_directory> [device_index]

#include "l0_runtime.hpp"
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
constexpr size_t kBounce = size_t(32) << 20;   // same bounce size as the engine's load-time reorder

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
    ze_kernel_handle_t quant, gemv, xmx, strip, t16_gemv, t16_xmx, t16_strip, repack, xmx32, t16_xmx16;
};

uint16_t half_bits(float f) { return (uint16_t)_cvtss_sh(f, 0); }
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
    throw std::runtime_error("tiled INT4 output differs from the row-major path");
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
    std::vector<uint16_t> x((size_t)kMaxM * K);
    for (auto& e : x) e = bf16_bits(nd(rng));
    for (int c = 0; c < K; ++c) {
        x[(size_t)kZeroRow * K + c] = 0;
        x[(size_t)kMaxRow * K + c] = bf16_bits(((c / 256) % 3 == 0 || (c & 1)) ? 64.0f : -64.0f); // all +/-127 as int8
    }
    if (nonfinite) std::fill_n(x.begin() + (size_t)3 * K, K, uint16_t(0x7f7f)); // largest finite BF16: scale overflows half

    DeviceBuffer<uint8_t> w(rt, wb), wt(rt, wb);
    DeviceBuffer<uint16_t> sc(rt, scales.size()), off(rt, offsets.size()), dx(rt, x.size()), dsc(rt, 64);
    DeviceBuffer<int8_t> dxi(rt, x.size());
    DeviceBuffer<float> dgs(rt, kMaxM * (G + 1));
    DeviceBuffer<uint16_t> out(rt, (size_t)(kMaxM + 1) * N); // one guard row behind M = 32
    L0Runtime::DmaUnwindGuard drain(rt);
    rt.h2d(w.data, weights.data(), w.bytes);
    rt.h2d(wt.data, weights.data(), wt.bytes);
    rt.h2d(sc.data, scales.data(), sc.bytes);
    rt.h2d(off.data, offsets.data(), off.bytes);
    rt.h2d(dx.data, x.data(), dx.bytes);
    rt.sync();
    size_t cases = 0;

    { // Reorder in place through a bounce buffer, as the engine does, and compare with the host layout function.
        const size_t tile_b = (size_t)16 * (K / 2), tiles = (size_t)N / 16, step = kBounce / tile_b;
        DeviceBuffer<uint8_t> tmp(rt, std::min(kBounce, wb));
        for (size_t t = 0; t < tiles; t += step) {
            const size_t nt = std::min(step, tiles - t);
            rt.launch(k.repack, (uint32_t)nt, (uint32_t)(K / 128), 1, 16, 1, 1, wt.data + t * tile_b, tmp.data, K);
            rt.d2d(wt.data + t * tile_b, tmp.data, nt * tile_b);
        }
        std::vector<uint32_t> want(wb / 4), got(wb / 4);
        nc_dflash_q4_t16(want, weights, N, K);
        rt.d2h(got.data(), wt.data, wb);
        rt.sync();
        require_same(want, got, tag + " repack");
        ++cases;
    }

    // Strip dequant: whole or first strip, a nonzero n_begin, and a row count that leaves subgroups idle.
    const int strips[3][2] = {{0, std::min(N, 1024)}, {N - std::min(N / 2, 1024), std::min(N / 2, 1024)}, {16, 16}};
    for (const auto& s : strips) {
        const int nb = s[0], nc = s[1];
        const size_t live = (size_t)nc * K / 4;
        const std::vector<uint32_t> blank(live + 128, 0xa5c3a5c3u); // 128 guard words behind the strip
        DeviceBuffer<uint32_t> strip(rt, blank.size());
        std::vector<uint32_t> want(blank), got(blank);
        rt.h2d(strip.data, blank.data(), strip.bytes);
        rt.launch(k.strip, (uint32_t)(nc + 63) / 64, (uint32_t)(K / 256), 1, 64, 1, 1, w.data, strip.data, nb, nc, K);
        rt.d2h(want.data(), strip.data, strip.bytes);
        rt.h2d(strip.data, blank.data(), strip.bytes);
        rt.launch(k.t16_strip, (uint32_t)(nc + 63) / 64, (uint32_t)(K / 256), 1, 64, 1, 1, wt.data, strip.data, nb, nc, K);
        rt.d2h(got.data(), strip.data, strip.bytes);
        rt.sync();
        const std::string what = tag + " strip n_begin=" + std::to_string(nb) + " n_cnt=" + std::to_string(nc);
        require_same(want, got, what);
        if (!std::equal(got.begin() + (ptrdiff_t)live, got.end(), blank.begin()))
            throw std::runtime_error(what + ": wrote behind the strip");
        ++cases;
    }

    const std::vector<uint16_t> blank((size_t)(kMaxM + 1) * N, kSentinel);
    std::vector<uint16_t> want(blank), got(blank);
    const auto run = [&](ze_kernel_handle_t h, uint32_t groups, uint32_t rows, uint32_t local, const void* weight, int M,
                         std::vector<uint16_t>& dst) {
        rt.h2d(out.data, blank.data(), out.bytes);
        rt.launch(h, groups, rows, 1, local, 1, 1, dxi.data, dsc.data, dgs.data, weight, sc.data, off.data, out.data, M, K, N);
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
            if (M == 1) run(k.gemv, (uint32_t)(N + 15) / 16, 1, 128, w.data, M, want);
            else run(M <= 16 ? k.xmx : k.xmx32, (uint32_t)(N + 63) / 64, 1, 64, w.data, M, want);
            // The engine uses the GEMV for M = 1 up to K = 32768 and the XMX kernel for everything else.
            if (M == 1 && K <= 32768) {
                run(k.t16_gemv, (uint32_t)(N + 15) / 16, 1, 128, wt.data, M, got);
                compare(M, row, "t16_gemv");
            }
            run(k.t16_xmx, (uint32_t)(N + 31) / 32, (uint32_t)(M + 15) / 16, 64, wt.data, M, got);
            compare(M, row, "t16_m8x2");
            if (M > 16) { // the engine's choice for 17..32 rows
                run(k.t16_xmx16, (uint32_t)(N + 63) / 64, (uint32_t)(M + 15) / 16, 64, wt.data, M, got);
                compare(M, row, "t16_m16");
            }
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
        const Kernels k{rt.get_kernel(mod, "mg_act_quant_i8"),          rt.get_kernel(mod, "mg_q4_gemv_2r_i8_bf16"),
                        rt.get_kernel(mod, "mg_q4_xmx_m16_i8_bf16"),    rt.get_kernel(mod, "mg_q4_strip_dequant_i8"),
                        rt.get_kernel(mod, "mg_q4_t16_gemv_i8_bf16"),   rt.get_kernel(mod, "mg_q4_t16_xmx_m8x2_i8_bf16"),
                        rt.get_kernel(mod, "mg_q4_t16_strip_dequant_i8"), rt.get_kernel(mod, "mg_q4_repack_t16"),
                        rt.get_kernel(mod, "mg_q4_xmx_m32_i8_bf16"),    rt.get_kernel(mod, "mg_q4_t16_xmx_m16_i8_bf16")};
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
        std::printf("PASS: tiled Muse INT4 kernels match the row-major kernels byte for byte (%zu cases)\n", cases);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
