// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Compare the FP32 split-KV partials and final BF16 rows of Muse batch XMX attention
// against independent, unsplit single-slot launches with linear caches. No checkpoint needed.
//
// g++ -std=c++20 -O2 -Isrc tests/test_muse_batch_attn_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_muse_batch_attn
// ./check_muse_batch_attn <kernel_directory> [device_index]

#include "l0_runtime.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace xe2;

namespace {
constexpr int kHq = 32, kHkv = 2, kHd = 128, kSlots = 4, kMaxRows = 64;
constexpr int kWindow = 2048, kRing = kWindow + 64, kCapacity = 2 * kRing + 32;
constexpr size_t kKv = kHkv * kHd, kQ = kHq * kHd;
constexpr uint64_t kLinearStride = kCapacity * kKv, kRingStride = kRing * kKv;
// Deliberately different padding for the byte and half-element strides.
constexpr uint64_t kQ4Stride = kLinearStride / 2 + 64, kScStride = kLinearStride / 32 + 64;
constexpr float kScale = 0.08838834764831845f;

struct Span { int slot, pos, rows; };
struct Side {
    std::vector<uint16_t> linear;
    uint16_t *bf, *ring, *sc, *off;
    uint8_t* q4;
};
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_directory> [device_index]\n", argv[0]);
        return 2;
    }
    L0Runtime rt(argc > 2 ? std::atoi(argv[2]) : 0);
    auto mod = rt.load_module(argv[1], "muse_glimmer_ops",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    auto dec = rt.load_module(argv[1], "muse_glimmer_ops_decode128",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");
    auto single_bf = rt.get_kernel(mod, "mg_gqa_splitkv_xmx_d128");
    auto single_q4 = rt.get_kernel(mod, "mg_gqa_splitkv_q4_xmx_d128");
    auto single_q4_r16 = rt.get_kernel(mod, "mg_gqa_splitkv_q4_xmx_r16_d128");
    auto batch_bf = rt.get_kernel(mod, "mg_gqa_splitkv_batch_bf16_xmx_d128");
    auto batch_q4 = rt.get_kernel(mod, "mg_gqa_splitkv_batch_q4_xmx_d128");
    auto reduce = rt.get_kernel(dec, "mg_gqa_splitkv_s2_bf16");

    auto alloc = [&](size_t n) { return static_cast<uint16_t*>(rt.alloc_device(n * 2)); };
    auto upload = [&](auto* dst, const auto& src) {
        rt.h2d(dst, src.data(), src.size() * sizeof(src[0]));
        rt.sync();
    };
    Side K, V;
    for (Side* s : {&K, &V}) {
        s->linear.resize(kSlots * kLinearStride);
        s->bf = alloc(s->linear.size());
        s->ring = alloc(kSlots * kRingStride);
        s->q4 = static_cast<uint8_t*>(rt.alloc_device(kSlots * kQ4Stride));
        s->sc = alloc(kSlots * kScStride);
        s->off = alloc(kSlots * kScStride);
    }
    auto* q = alloc(kMaxRows * kQ);
    auto* blocks = static_cast<int*>(rt.alloc_device(kMaxRows * 4 * sizeof(int)));
    constexpr size_t guard = 32; // 64 bytes on either side of every output
    auto* scratch = alloc(5 * guard + kMaxRows * (kHq * 32 * (2 + kHd) * 2 + kQ));

    const std::vector<std::vector<Span>> layouts = {
        // The nine-row span crosses the first ring boundary. Slot 2 crosses the second one.
        {{3, kRing - 4, 9}, {0, 0, 8}, {2, 2 * kRing - 7, 16}, {1, kWindow - 1, 1}},
        {{1, 15, 2}, {3, kRing + 15, 4}},
        {{2, 16, 16}, {1, kRing, 16}, {3, kWindow - 8, 16}, {0, 2 * kRing - 8, 16}},
    };
    int checks = 0;
    for (int seed : {7, 42, 101}) {
        std::mt19937 rng(seed);
        auto bf = [&]() {
            const float x = float(int(rng() % 1025) - 512) / 512.0f;
            return uint16_t(std::bit_cast<uint32_t>(x) >> 16);
        };
        std::vector<uint16_t> query(kMaxRows * kQ);
        std::generate(query.begin(), query.end(), bf);
        upload(q, query);
        for (Side* s : {&K, &V}) {
            std::generate(s->linear.begin(), s->linear.end(), bf);
            upload(s->bf, s->linear);
            std::vector<uint8_t> codes(kSlots * kQ4Stride);
            for (auto& x : codes) x = uint8_t(rng());
            upload(s->q4, codes);
            std::vector<uint16_t> h(kSlots * kScStride);
            for (auto& x : h) x = uint16_t(0x2c00 + rng() % 2048); // FP16 scales in [1/16, 1/4)
            upload(s->sc, h);
            for (auto& x : h) x = uint16_t(0xc600 + rng() % 512); // FP16 offsets near -7
            upload(s->off, h);
        }
        for (const auto& spans : layouts) {
            std::vector<int> desc;
            int M = 0;
            for (auto [slot, pos, rows] : spans) {
                for (int r = 0; r < rows; r += 8)
                    desc.insert(desc.end(), {M + r, std::min(8, rows - r), slot, pos + r});
                M += rows;
            }
            const int count = int(desc.size() / 4);
            upload(blocks, desc);
            for (Side* s : {&K, &V}) {
                std::vector<uint16_t> ring(kSlots * kRingStride, 0x7fc0);
                for (auto [slot, pos, rows] : spans) {
                    for (int p = std::max(0, pos + rows - kRing); p < pos + rows; ++p)
                        std::copy_n(s->linear.data() + slot * kLinearStride + p * kKv, kKv,
                                    ring.data() + slot * kRingStride + (p % kRing) * kKv);
                }
                upload(s->ring, ring);
            }
            for (bool q4 : {false, true}) {
                const int splits = q4 ? 32 : 16;
                const size_t n = size_t(M) * kHq * splits;
                // Offsets and lengths in 16-bit words. Different initial values catch missing writes.
                const std::array<size_t, 4> len{2 * n, 2 * n, 2 * n * kHd, M * kQ};
                const char* names[] = {"part_m", "part_l", "part_o", "output"};
                auto* pm = reinterpret_cast<float*>(scratch + guard);
                auto* pl = pm + n + guard / 2;
                auto* po = pl + n + guard / 2;
                auto* o = reinterpret_cast<uint16_t*>(po + n * kHd) + guard;
                const size_t words = (o - scratch) + len[3] + guard;
                auto run = [&](bool batch, uint16_t sentinel) {
                    std::vector<uint16_t> out(words, sentinel);
                    upload(scratch, out);
                    if (!batch) {
                        int row = 0;
                        for (auto [slot, pos, rows] : spans) {
                            const size_t p = size_t(row) * kHq * splits;
                            const uint32_t groups = (rows + 7) / 8;
                            if (q4) {
                                const size_t a = slot * kQ4Stride, b = slot * kScStride;
                                // Match the production single-slot kernel on either side of 8 -> 9.
                                const bool r16 = rows > 8;
                                rt.launch(r16 ? single_q4_r16 : single_q4, r16 ? 1u : groups, kHkv, splits,
                                          r16 ? 512u : 256u, 1, 1, q + row * kQ,
                                          K.q4 + a, K.sc + b, K.off + b, V.q4 + a, V.sc + b, V.off + b,
                                          pm + p, pl + p, po + p * kHd, rows, kHq, kHkv, pos, kScale, splits);
                            } else {
                                rt.launch(single_bf, groups, kHkv, splits, 256, 1, 1, q + row * kQ,
                                          K.bf + slot * kLinearStride, V.bf + slot * kLinearStride,
                                          pm + p, pl + p, po + p * kHd, rows, kHq, kHkv, pos, 0, kWindow, kScale, splits);
                            }
                            row += rows;
                        }
                    } else if (q4) {
                        rt.launch(batch_q4, count, kHkv, splits, 256, 1, 1,
                                  q, K.q4, K.sc, K.off, V.q4, V.sc, V.off, blocks, pm, pl, po,
                                  count, kHq, kHkv, kQ4Stride, kScStride, kScale, splits);
                    } else {
                        rt.launch(batch_bf, count, kHkv, splits, 256, 1, 1,
                                  q, K.ring, V.ring, blocks, pm, pl, po,
                                  count, kHq, kHkv, kRingStride, kRing, kWindow, kScale, splits);
                    }
                    rt.launch(reduce, kHq, M, 1, 16, 1, 1, pm, pl, po, o, M, kHq, splits);
                    rt.d2h(out.data(), scratch, out.size() * 2);
                    rt.sync();
                    return out;
                };
                const auto ref = run(false, 0xdead), got = run(true, 0xbabe);
                size_t start = 0;
                for (size_t j = 0; j <= len.size(); ++j) {
                    for (size_t i = start; i < start + guard; ++i) {
                        if (ref[i] != 0xdead || got[i] != 0xbabe) {
                            std::printf("[FAIL] guard %zu overwritten: seed=%d M=%d q4=%d\n", j, seed, M, q4);
                            return 1;
                        }
                    }
                    if (j == len.size()) break;
                    start += guard;
                    for (size_t i = 0; i < len[j]; ++i) {
                        const uint16_t a = ref[start + i], b = got[start + i];
                        // On little-endian hosts the high half contains the FP32 exponent.
                        const bool nonfinite = j == 3 ? (a & 0x7f80) == 0x7f80 : (i % 2 && (a & 0x7f80) == 0x7f80);
                        if (a != b || nonfinite) {
                            std::printf("[FAIL] %s word %zu: seed=%d M=%d q4=%d ref=%04x batch=%04x\n",
                                        names[j], i, seed, M, q4, a, b);
                            return 1;
                        }
                    }
                    start += len[j];
                    ++checks;
                }
            }
        }
    }
    std::printf("[PASS] Muse multi-slot XMX attention: %d byte-parity checks (Q4 global, BF16 SWA ring)\n", checks);
    return 0;
}
