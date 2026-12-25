// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Muse Glimmer BF16 KV attention (mg_gqa_prefill_xmx_d128, mg_gqa_splitkv_xmx_d128): the 2D tile loads must read the
// same rows wherever they lie. Every case runs on a linear cache and on ring caches of the same rows (all wrap points,
// also inside a tile); outputs must match byte for byte. Rows past the last position hold NaN and must not show up.
// With a second kernel directory, the linear run is also compared with the kernels in that directory.
//
// g++ -std=c++20 -O2 -Isrc tests/test_muse_kv_tiles_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_muse_kv
// ./check_muse_kv <kernel_directory> [device_index] [reference_kernel_directory]

#include "l0_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

namespace {
constexpr int kHq = 32, kHkv = 2, kHd = 128, kMaxM = 300, kMaxPos = 9000, kWindow = 2048;
constexpr size_t kRow = size_t(kHkv) * kHd; // elements per cache row
constexpr float kScale = 0.03f;

uint16_t bf16_bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t)(b >> 16); }

struct Kernels {
    ze_kernel_handle_t prefill, verify;
    Kernels(L0Runtime& rt, const std::string& dir) {
        auto mod = rt.load_module(dir, "muse_glimmer_ops",
                                  "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        prefill = rt.get_kernel(mod, "mg_gqa_prefill_xmx_d128");
        verify = rt.get_kernel(mod, "mg_gqa_splitkv_xmx_d128");
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_directory> [device_index] [reference_kernel_directory]\n", argv[0]);
        return 2;
    }
    L0Runtime rt(argc > 2 ? std::atoi(argv[2]) : 0);
    const Kernels now(rt, argv[1]);
    std::vector<Kernels> ref;
    if (argc > 3) ref.emplace_back(rt, argv[3]);

    std::mt19937_64 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto random = [&](size_t n, float s) {
        std::vector<uint16_t> v(n);
        for (auto& e : v) e = bf16_bits(normal(rng) * s);
        return v;
    };
    const auto keys = random(kMaxPos * kRow, 1.0f), values = random(kMaxPos * kRow, 1.0f);
    const auto queries = random(size_t(kMaxM) * kHq * kHd, 0.3f);

    auto* q = static_cast<uint16_t*>(rt.alloc_device(queries.size() * 2, 64));
    auto* k = static_cast<uint16_t*>(rt.alloc_device(keys.size() * 2, 64));
    auto* v = static_cast<uint16_t*>(rt.alloc_device(values.size() * 2, 64));
    auto* o = static_cast<uint16_t*>(rt.alloc_device(queries.size() * 2, 64));
    const size_t parts = size_t(16) * kHq * 32;
    auto* pm = static_cast<float*>(rt.alloc_device(parts * 4, 64));
    auto* pl = static_cast<float*>(rt.alloc_device(parts * 4, 64));
    auto* po = static_cast<float*>(rt.alloc_device(parts * kHd * 4, 64));
    rt.h2d(q, queries.data(), queries.size() * 2);
    rt.sync();

    // Lays rows [end - live, end) out in a cache of `ring` rows (0: linear); everything else is NaN.
    std::vector<uint16_t> image;
    auto upload = [&](uint16_t* dst, const std::vector<uint16_t>& src, int end, int ring) {
        image.assign(keys.size(), 0x7fc0);
        for (int p = ring ? std::max(0, end - ring) : 0; p < end; ++p)
            std::memcpy(&image[size_t(ring ? p % ring : p) * kRow], &src[size_t(p) * kRow], kRow * 2);
        rt.h2d(dst, image.data(), image.size() * 2);
        rt.sync();
    };
    auto run = [&](const Kernels& ks, int M, int pos, int ring, int window) {
        std::vector<uint8_t> out;
        if (M > 16) {
            rt.launch(ks.prefill, (uint32_t)(M + 7) / 8, kHkv, 1, 256, 1, 1, q, k, v, o, M, kHq, kHkv, pos, ring, window, kScale);
            out.resize(size_t(M) * kHq * kHd * 2);
            rt.d2h(out.data(), o, out.size());
        } else {
            const int splits = window ? 16 : 32;
            rt.launch(ks.verify, (uint32_t)(M + 7) / 8, kHkv, (uint32_t)splits, 256, 1, 1, q, k, v, pm, pl, po,
                      M, kHq, kHkv, pos, ring, window, kScale, splits);
            const size_t n = size_t(M) * kHq * splits * 4;
            out.resize(n * (2 + kHd));
            rt.d2h(out.data(), pm, n);
            rt.d2h(out.data() + n, pl, n);
            rt.d2h(out.data() + 2 * n, po, n * kHd);
        }
        rt.sync();
        return out;
    };
    auto finite = [](const std::vector<uint8_t>& b, bool bf16) {
        for (size_t i = 0; i + 4 <= b.size(); i += bf16 ? 2 : 4) {
            uint32_t w = 0;
            std::memcpy(&w, &b[i], bf16 ? 2 : 4);
            if (bf16) w <<= 16;
            if ((w & 0x7f800000u) == 0x7f800000u) return false;
        }
        return true;
    };

    int cases = 0, failed = 0;
    auto expect = [&](bool ok, const char* what, int M, int pos, int ring, int window) {
        ++cases;
        if (ok) return;
        if (++failed <= 10) std::printf("[FAIL] %s: M=%d pos=%d ring=%d window=%d\n", what, M, pos, ring, window);
    };
    for (int M : {1, 7, 8, 9, 12, 16, 17, 40, 129, 300}) {
        for (int pos : {0, 3, 16, 1000, 2047, 2050, 4095, 5111, 6150, 8192}) {
            upload(k, keys, pos + M, 0);
            upload(v, values, pos + M, 0);
            for (int window : {0, kWindow}) {
                const auto linear = run(now, M, pos, 0, window);
                expect(finite(linear, M > 16), "NaN past the last row is visible", M, pos, 0, window);
                for (const auto& r : ref) expect(run(r, M, pos, 0, window) == linear, "reference kernel differs", M, pos, 0, window);
            }
            const auto linear = run(now, M, pos, 0, kWindow);
            for (int ring : {2384, 2400, 4096, 6144}) {
                upload(k, keys, pos + M, ring);
                upload(v, values, pos + M, ring);
                expect(run(now, M, pos, ring, kWindow) == linear, "ring differs from linear", M, pos, ring, kWindow);
            }
        }
    }
    if (failed) {
        std::printf("[FAIL] %d of %d checks\n", failed, cases);
        return 1;
    }
    std::printf("[PASS] Muse KV tile loads: %d checks, linear = ring%s, byte for byte\n", cases, ref.empty() ? "" : " = reference");
    return 0;
}
