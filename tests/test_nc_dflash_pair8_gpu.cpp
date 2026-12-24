// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// g++ -std=c++20 -O2 -Isrc tests/test_nc_dflash_pair8_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_pair8
// ./check_pair8 <kernel_directory> [device_index]

#include "l0_runtime.hpp"
#include "nc_dflash_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace xe2;

template<class T>
struct DeviceBuffer {
    L0Runtime& rt;
    size_t bytes;
    T* data;
    DeviceBuffer(L0Runtime& rt, size_t count)
        : rt(rt), bytes(count * sizeof(T)), data(static_cast<T*>(rt.alloc_device(bytes))) {}
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { rt.free_device(data, bytes); }
};

void check(L0Runtime& rt, ze_module_handle_t mod, int n, int k, int offset) {
    constexpr uint16_t sentinel = 0x7fc1;
    const int as = k + 8, cs = n + 16;
    std::mt19937 rng(173 + n + k);
    std::vector<uint16_t> activations(8 * as), blank(9 * cs, sentinel), reference(blank), actual(blank);
    std::vector<uint8_t> weights(n * k), scales(n * (k / 32));
    for (auto& v : activations) v = (rng() & 0x8000) | (0x3e00 + rng() % 512);
    for (auto& v : weights) v = (rng() & 128) | (rng() % 127);
    for (auto& v : scales) v = 117 + rng() % 14;
    DeviceBuffer<uint16_t> a(rt, activations.size()), out(rt, blank.size());
    DeviceBuffer<uint8_t> w(rt, weights.size()), sc(rt, scales.size());
    const auto serial = rt.get_kernel(mod, "nc_fp8_u8_gemv_bf16");
    const auto pair = rt.get_kernel(mod, "nc_fp8_u8_gemv_bf16_pair8");
    L0Runtime::DmaUnwindGuard drain(rt);
    rt.h2d(a.data, activations.data(), a.bytes);
    rt.h2d(w.data, weights.data(), w.bytes);
    rt.h2d(sc.data, scales.data(), sc.bytes);
    for (int rows = 5; rows <= 8; ++rows) {
        if (!nc_dflash_pair8_shape(rows, n, k, as, a.data, w.data))
            throw std::runtime_error("ineligible fixture");
        rt.h2d(out.data, blank.data(), out.bytes);
        for (int r = 0; r < rows; ++r)
            rt.launch(serial, (n + 15) / 16, 1, 1, 128, 1, 1,
                      a.data + r * as, w.data, sc.data, out.data + r * cs, 1, n, k, as, cs, offset);
        rt.d2h(reference.data(), out.data, out.bytes);
        rt.h2d(out.data, blank.data(), out.bytes);
        rt.launch(pair, (n + 15) / 16, 1, 1, 128, 1, 1,
                  a.data, w.data, sc.data, out.data, rows, n, k, as, cs, offset);
        rt.d2h(actual.data(), out.data, out.bytes);
        rt.sync();
        for (int i = 0; i < (int)actual.size(); ++i) {
            const bool valid = i / cs < rows && i % cs >= offset && i % cs < offset + n;
            if (actual[i] != reference[i] || (valid ? (actual[i] & 0x7f80) == 0x7f80 : actual[i] != sentinel)) {
                std::fprintf(stderr, "M=%d N=%d K=%d index=%d serial=%04x pair=%04x\n",
                             rows, n, k, i, reference[i], actual[i]);
                throw std::runtime_error("paired FP8 GEMV differs or wrote outside its slice");
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    try {
        xe2::L0Runtime rt(argc == 3 ? std::atoi(argv[2]) : 0);
        const auto mod = rt.load_module(argv[1], "nemochonk_ops_decode128",
                                        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        check(rt, mod, 2050, 2048, 3);
        check(rt, mod, 3072, 3072, 0);
        check(rt, mod, 6144, 3072, 1);
        check(rt, mod, 3072, 6144, 8);
        std::puts("PASS: paired FP8 GEMV matches serial output and preserves padding");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
