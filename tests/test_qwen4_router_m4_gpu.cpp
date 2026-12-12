// SPDX-License-Identifier: Apache-2.0
// Compare all outputs of the fused four-row router, including the 3 x 64 group table.
// ./test_router_m4 <rebuilt kernel directory> [device index] [original kernel directory]
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using xe2::L0Runtime;

static bool check(L0Runtime& rt, ze_kernel_handle_t ref, ze_kernel_handle_t candidate,
                  int M, int K, int seed, bool rotate) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> x(M * K), w(257 * K);
    std::vector<int8_t> signs(K);
    for (auto& v : x) v = (rng() & 0x8000u) | (0x3c00u + rng() % 896u);
    for (auto& v : w) v = (rng() & 0x8000u) | (0x3c00u + rng() % 896u);
    for (auto& v : signs) v = (rng() & 1u) ? 1 : -1;
    // Equal logits exercise tie breaking. Equal activations force multi-row group masks.
    if (seed == 0) std::fill(w.begin(), w.end(), 0);
    if (seed == 1) for (int m = 1; m < M; ++m) std::copy_n(x.data(), K, x.data() + m * K);

    // Keep an untouched guard after each array, even where an output ends on a cache line.
    auto next = [](size_t end) { return (end + 127) & ~size_t(63); };
    const size_t logits = 0, ids = next(M * 257 * 2), weights = next(ids + M * 8 * 4);
    const size_t gate = next(weights + M * 8 * 4), groups = next(gate + M * 4);
    const size_t counter = next(groups + 3 * 64 * 4), rotated = next(counter + 4);
    const size_t bytes = next(rotated + x.size() * 2);
    void* dx = rt.alloc_device(x.size() * 2);
    void* dw = rt.alloc_device(w.size() * 2);
    void* ds = rt.alloc_device(signs.size());
    auto* out = static_cast<uint8_t*>(rt.alloc_device(bytes));
    std::vector<uint8_t> a(bytes, 0x5a), b(bytes, 0xa5);
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.h2d(dx, x.data(), x.size() * 2);
    rt.h2d(dw, w.data(), w.size() * 2);
    rt.h2d(ds, signs.data(), signs.size());
    rt.sync();
    auto run = [&](ze_kernel_handle_t kernel, std::vector<uint8_t>& host) {
        const auto canary = host.front();
        std::fill_n(host.data() + counter, 4, 0);
        rt.h2d(out, host.data(), bytes);
        rt.launch(kernel, 65, 1, 1, 256, 1, 1, dx, dw, out + logits, out + ids, out + weights,
                  out + gate, out + groups, out + counter, rotate ? ds : nullptr,
                  rotate ? out + rotated : nullptr, M, K);
        rt.sync();
        rt.d2h(host.data(), out, bytes);
        rt.sync();
        auto intact = [&](size_t from, size_t to) {
            for (size_t i = from; i < to; ++i) if (host[i] != canary) return false;
            std::fill(host.begin() + from, host.begin() + to, 0);
            return true;
        };
        return intact(M * 257 * 2, ids) && intact(ids + M * 8 * 4, weights) &&
               intact(weights + M * 8 * 4, gate) && intact(gate + M * 4, groups) &&
               intact(groups + 3 * 64 * 4, counter) && intact(counter + 4, rotated) &&
               intact(rotated + (rotate ? x.size() * 2 : 0), bytes) &&
               std::all_of(host.begin() + counter, host.begin() + counter + 4, [](auto v) { return v == 0; });
    };
    const bool ok = run(ref, a) && run(candidate, b);
    rt.free_device(out, bytes);
    rt.free_device(ds, signs.size());
    rt.free_device(dw, w.size() * 2);
    rt.free_device(dx, x.size() * 2);
    if (!ok || a != b) {
        const auto diff = std::mismatch(a.begin(), a.end(), b.begin());
        std::fprintf(stderr, "%s M=%d K=%d seed=%d rotate=%d byte=%td\n",
                     ok ? "router mismatch" : "guard or counter error", M, K, seed, rotate, diff.first - a.begin());
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 4) return 2;
    L0Runtime rt(argc >= 3 ? std::atoi(argv[2]) : 0);
    auto mod = rt.load_module(argv[1], "qwen4_ops_decode128");
    auto general = rt.get_kernel(mod, "qwen4_router_gemv_topk8_group_m8");
    auto four = rt.get_kernel(mod, "qwen4_router_gemv_topk8_group_m4");
    int n = 0;
    for (int K : {1024, 1152, 2048, 4096, 8192}) {
        for (int seed : {0, 1, 17, 137}) {
            for (bool rotate : {false, true}) {
                if (!check(rt, general, four, 4, K, seed, rotate)) return 1;
                ++n;
            }
        }
    }
    std::printf("PASS: %d four-row router cases\n", n);
    if (argc == 4) {
        auto old_mod = rt.load_module(argv[3], "qwen4_ops_decode128");
        auto old = rt.get_kernel(old_mod, "qwen4_router_gemv_topk8_group_m8");
        for (int M = 1; M <= 8; ++M)
            for (bool rotate : {false, true})
                if (!check(rt, old, general, M, 2048, 311, rotate)) return 1;
        std::puts("PASS: 16 general router cases vs original pack");
    }
}
