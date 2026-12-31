// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU test: q4df_cache_attn_xmx_rows_bf16 (+ q4df_attn_merge_bf16), the attention of NemotronH decode and verify rows, at
// the published geometry (Hq 32 / Hkv 2 / D 128). Random BF16 inputs: no checkpoint is needed.
//   1. Row invariance: rows [r0, r0 + n) of an 8-row block, run as their own block of n rows (n = 1, 2, 4, 8), give the raw
//      FP32 partials and BF16 output of the 8-row run, byte for byte. Positions cover partial tiles, every pos % 16 and
//      the split buckets; one seed has cancelling impulses in V.
//   2. Slot invariance: single rows of two cache slots at different positions, in one launch, give the bytes of their own runs.
//   3. Bounds: sentinels behind the partials and the output stay intact.
//   4. Value: the output is within BF16 rounding of a double-precision softmax attention.
//   5. With a second kernel directory: q4df_block_attn_xmx_bf16, which shares the kernel body, gives the same bytes in
//      both builds, sliding-window and causal modes included.
// Negative control: q4df_block_attn_xmx_bf16 on the same rows must fail check 1 (its splits depend on the block length).
//
//   cmake --build build --target test_nemotron_h_xmx_attn_gpu
//   flock /tmp/xe-gpu<N>.lock build/test_nemotron_h_xmx_attn_gpu <kernel_dir> [device_idx=0] [reference_kernel_dir]
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (cond) { ++g_pass; }                                                                              \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static constexpr int Hq = 32, Hkv = 2, D = 128, B = 8, kSlots = 2, kGuard = 4096;

static constexpr uint32_t kImpulseSeed = 14;

static uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4);
    return f;
}

struct Run {
    std::vector<uint32_t> o, ml;  // raw partials [n, Hq, S, D] and [n, Hq, S, 2]
    std::vector<uint16_t> out;    // [n, Hq, D]
    bool guard = true;
};

struct Bench {
    L0Runtime& rt;
    ze_kernel_handle_t merge;
    int cap;
    void *q, *kc, *vc, *kb, *vb, *po, *ml, *out, *pos_, *slot_;

    Bench(L0Runtime& r, ze_kernel_handle_t m, int cap_) : rt(r), merge(m), cap(cap_) {
        q = rt.alloc_device(B * Hq * D * 2, 64);
        kc = rt.alloc_device((size_t)kSlots * cap * Hkv * D * 2, 64);
        vc = rt.alloc_device((size_t)kSlots * cap * Hkv * D * 2, 64);
        kb = rt.alloc_device(B * Hkv * D * 2, 64);
        vb = rt.alloc_device(B * Hkv * D * 2, 64);
        po = rt.alloc_device((size_t)B * Hq * 64 * D * 4 + kGuard, 64);
        ml = rt.alloc_device((size_t)B * Hq * 64 * 2 * 4 + kGuard, 64);
        out = rt.alloc_device((size_t)B * Hq * D * 2 + kGuard, 64);
        pos_ = rt.alloc_device(64, 64);
        slot_ = rt.alloc_device(64, 64);
    }
    long stride() const { return (long)cap * Hkv * D; }
    // Launch and read back `rows` rows. go(q) runs the attention kernel on the rows from r0 on.
    template <typename F> Run run(int r0, int rows, int S, const std::vector<int>& pos, const std::vector<int>& slot, F go) {
        const size_t no = (size_t)rows * Hq * S * D, nm = (size_t)rows * Hq * S * 2, nx = (size_t)rows * Hq * D;
        const std::vector<uint32_t> so(no + kGuard / 4, 0xdeadbabeu), sm(nm + kGuard / 4, 0xdeadbabeu);
        const std::vector<uint16_t> sx(nx + kGuard / 2, 0xbabeu);
        rt.h2d(po, so.data(), so.size() * 4);
        rt.h2d(ml, sm.data(), sm.size() * 4);
        rt.h2d(out, sx.data(), sx.size() * 2);
        rt.h2d(pos_, pos.data(), pos.size() * 4);
        rt.h2d(slot_, slot.data(), slot.size() * 4);
        rt.sync();
        go(static_cast<void*>(static_cast<uint16_t*>(q) + (size_t)r0 * Hq * D));
        rt.launch(merge, (uint32_t)Hq, (uint32_t)rows, 1u, 16u, 1u, 1u, po, ml, out, Hq, S);
        Run r;
        r.o.resize(so.size());
        r.ml.resize(sm.size());
        r.out.resize(sx.size());
        rt.sync();
        rt.d2h(r.o.data(), po, so.size() * 4);
        rt.d2h(r.ml.data(), ml, sm.size() * 4);
        rt.d2h(r.out.data(), out, sx.size() * 2);
        rt.sync();
        for (size_t i = no; i < r.o.size(); ++i) r.guard = r.guard && r.o[i] == 0xdeadbabeu;
        for (size_t i = nm; i < r.ml.size(); ++i) r.guard = r.guard && r.ml[i] == 0xdeadbabeu;
        for (size_t i = nx; i < r.out.size(); ++i) r.guard = r.guard && r.out[i] == 0xbabeu;
        r.o.resize(no);
        r.ml.resize(nm);
        r.out.resize(nx);
        return r;
    }
    // The kernel under test: n groups of b rows; group g has slot[g] and its first row at pos[g].
    Run rows(ze_kernel_handle_t k, int r0, int b, int S, const std::vector<int>& pos, const std::vector<int>& slot) {
        const int n = (int)pos.size();
        return run(r0, n * b, S, pos, slot, [&](void* q0) {
            rt.launch(k, (uint32_t)(Hkv * ((Hq / Hkv + 7) / 8)), (uint32_t)S, (uint32_t)n, 256u, 1u, 1u, q0, kc, vc, po, ml, pos_, slot_, b,
                      Hq, Hkv, stride(), 1.0f / std::sqrt((float)D));
        });
    }
    // The drafters' kernel on slot 1: a block of n rows at pos whose own K/V are block rows r0 .. r0 + n - 1.
    Run block(ze_kernel_handle_t k, int r0, int n, int pos, int S, int window, int causal) {
        return run(r0, n, S, {pos, 0}, {0}, [&](void* q0) {
            void* k0 = static_cast<uint16_t*>(kb) + (size_t)r0 * Hkv * D;
            void* v0 = static_cast<uint16_t*>(vb) + (size_t)r0 * Hkv * D;
            void* kc1 = static_cast<uint16_t*>(kc) + stride();
            void* vc1 = static_cast<uint16_t*>(vc) + stride();
            rt.launch(k, (uint32_t)(Hkv * ((Hq / Hkv + 7) / 8)), (uint32_t)S, 1u, 256u, 1u, 1u, q0, kc1, vc1, k0, v0, po, ml, pos_, n, Hq,
                      Hkv, window, cap, causal, 1.0f / std::sqrt((float)D));
        });
    }
};

// Inputs of one seed: 8 query rows and the K/V caches of two slots.
struct Input {
    std::vector<uint16_t> q, k, v;
    Input(uint32_t seed, int cap) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto rnd = [&](size_t n, float sd) {
            std::vector<uint16_t> x(n);
            for (auto& e : x) e = f2bf(sd * nd(rng));
            return x;
        };
        q = rnd((size_t)B * Hq * D, 1.5f);
        k = rnd((size_t)kSlots * cap * Hkv * D, 1.0f);
        v = rnd((size_t)kSlots * cap * Hkv * D, 1.0f);
        if (seed != kImpulseSeed) return;
        for (size_t i = 0; i + 1 < (size_t)kSlots * cap; i += 1 + rng() % 7u) {  // neighbouring keys, large values of opposite sign
            for (int j = 0; j < Hkv * D; ++j) {
                v[i * Hkv * D + j] = f2bf(3.0e4f);
                v[(i + 1) * Hkv * D + j] = f2bf(-3.0e4f);
            }
        }
    }
    void upload(Bench& t) const {
        t.rt.h2d(t.q, q.data(), q.size() * 2);
        t.rt.h2d(t.kc, k.data(), k.size() * 2);
        t.rt.h2d(t.vc, v.data(), v.size() * 2);
        t.rt.sync();
    }
    void upload_block(Bench& t, int pos) const {  // the drafters' kernel takes the block's K/V apart from the cache
        const size_t at = (size_t)t.stride() + (size_t)pos * Hkv * D;
        t.rt.h2d(t.kb, k.data() + at, (size_t)B * Hkv * D * 2);
        t.rt.h2d(t.vb, v.data() + at, (size_t)B * Hkv * D * 2);
        t.rt.sync();
    }
};

// Rows [r0, r0 + n) of the 8-row run `a` against the n-row run `b`.
static bool rows_equal(const Run& a, const Run& b, int r0, int n, int S) {
    const size_t o = (size_t)Hq * S * D, m = (size_t)Hq * S * 2, x = (size_t)Hq * D;
    return std::memcmp(a.o.data() + r0 * o, b.o.data(), n * o * 4) == 0 && std::memcmp(a.ml.data() + r0 * m, b.ml.data(), n * m * 4) == 0 &&
           std::memcmp(a.out.data() + r0 * x, b.out.data(), n * x * 2) == 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0] [reference_kernel_dir]\n", argv[0]); return 2; }
    const char* flags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    L0Runtime rt(argc > 2 ? std::atoi(argv[2]) : 0);
    auto mod = rt.load_module(argv[1], "qwen4_dflash2", flags);
    ze_kernel_handle_t k_rows = rt.get_kernel(mod, "q4df_cache_attn_xmx_rows_bf16");
    ze_kernel_handle_t k_ctg = rt.get_kernel(mod, "q4df_block_attn_xmx_bf16");
    constexpr int kCap = 33100;  // not a power of two, like the engine's max_seq
    Bench t(rt, rt.get_kernel(mod, "q4df_attn_merge_bf16"), kCap);

    struct Case { int pos, S; };
    std::vector<Case> cases;
    for (int p = 1; p <= 16; ++p) cases.push_back({p, 2});           // every pos % 16, fewer tiles than splits
    for (int p : {119, 120}) cases.push_back({p, 2});
    for (int p : {129, 1000, 2039}) cases.push_back({p, 8});
    for (int p : {2048, 2051, 8184}) cases.push_back({p, 16});
    for (int p : {8193, 32760}) cases.push_back({p, 32});
    for (int p : {32769, 33007, 33080}) cases.push_back({p, 64});
    bool control_failed = false;
    double worst = 0.0;
    std::vector<Run> contiguous;  // check 5, in launch order

    for (uint32_t seed : {11u, 12u, 13u, kImpulseSeed}) {
        const Input in(seed, kCap);
        in.upload(t);
        for (const Case c : cases) {
            const Run full = t.rows(k_rows, 0, B, c.S, {c.pos}, {1});
            CHECK(full.guard, "seed %u pos %d: write past the end", seed, c.pos);
            for (int n : {1, 2, 4, 8}) {
                for (int r0 = 0; r0 + n <= B; r0 += n) {
                    const Run part = t.rows(k_rows, r0, n, c.S, {c.pos + r0}, {1});
                    CHECK(part.guard, "seed %u pos %d r0 %d n %d: write past the end", seed, c.pos, r0, n);
                    CHECK(rows_equal(full, part, r0, n, c.S), "seed %u pos %d r0 %d n %d S %d: rows differ", seed, c.pos, r0, n, c.S);
                }
            }
            // Query rows 0..2 on slots 1, 0, 1 at three positions of the bucket.
            const std::vector<int> pos = {c.pos, c.pos + 5, c.pos + 1}, slot = {1, 0, 1};
            const Run multi = t.rows(k_rows, 0, 1, c.S, pos, slot);
            CHECK(multi.guard, "seed %u pos %d slots: write past the end", seed, c.pos);
            for (int g = 0; g < 3; ++g) {
                const Run one = t.rows(k_rows, g, 1, c.S, {pos[(size_t)g]}, {slot[(size_t)g]});
                CHECK(rows_equal(multi, one, g, 1, c.S), "seed %u pos %d group %d: slot rows differ", seed, c.pos, g);
            }
            in.upload_block(t, c.pos);
            control_failed = control_failed || !rows_equal(t.block(k_ctg, 0, B, c.pos, c.S, kCap + 1, 1), t.block(k_ctg, 0, 1, c.pos, c.S, kCap + 1, 1), 0, 1, c.S);
            for (int causal : {0, 1}) contiguous.push_back(t.block(k_ctg, 0, B, c.pos, c.S, 2048, causal));
            if (seed != kImpulseSeed && c.pos <= 2051) {  // value check of rows 0 and 7, heads 0 and 31
                for (int r : {0, 7}) {
                    for (int h : {0, 31}) {
                        const int kv = h / (Hq / Hkv), n = c.pos + r + 1;
                        std::vector<double> sc((size_t)n), acc(D, 0.0);
                        double mx = -1e300, sum = 0.0;
                        for (int i = 0; i < n; ++i) {
                            double s = 0.0;
                            for (int d = 0; d < D; ++d) s += (double)bf2f(in.q[((size_t)r * Hq + h) * D + d]) * bf2f(in.k[(((size_t)kCap + i) * Hkv + kv) * D + d]);
                            sc[(size_t)i] = s / std::sqrt((double)D);
                            mx = std::max(mx, sc[(size_t)i]);
                        }
                        for (int i = 0; i < n; ++i) {
                            const double p = std::exp(sc[(size_t)i] - mx);
                            sum += p;
                            for (int d = 0; d < D; ++d) acc[(size_t)d] += p * bf2f(in.v[(((size_t)kCap + i) * Hkv + kv) * D + d]);
                        }
                        double e = 0.0, ref = 0.0;
                        for (int d = 0; d < D; ++d) {
                            const double w = acc[(size_t)d] / sum, g = bf2f(full.out[((size_t)r * Hq + h) * D + d]);
                            e += (g - w) * (g - w);
                            ref += w * w;
                        }
                        worst = std::max(worst, std::sqrt(e / ref));
                    }
                }
            }
        }
    }
    CHECK(worst < 0.01, "relative error %.2e against double precision", worst);
    CHECK(control_failed, "the contiguous kernel passed the row check: the check cannot fail");
    std::printf("  relative error against double precision: %.2e\n", worst);

    if (argc > 3) {
        auto mod2 = rt.load_module(argv[3], "qwen4_dflash2", flags);
        ze_kernel_handle_t k_old = rt.get_kernel(mod2, "q4df_block_attn_xmx_bf16");
        Bench u(rt, rt.get_kernel(mod2, "q4df_attn_merge_bf16"), kCap);
        size_t i = 0;
        for (uint32_t seed : {11u, 12u, 13u, kImpulseSeed}) {
            const Input in(seed, kCap);
            in.upload(u);
            for (const Case c : cases) {
                in.upload_block(u, c.pos);
                for (int causal : {0, 1}) {
                    CHECK(rows_equal(contiguous[i++], u.block(k_old, 0, B, c.pos, c.S, 2048, causal), 0, B, c.S),
                          "seed %u pos %d causal %d: q4df_block_attn_xmx_bf16 differs from the reference build", seed, c.pos, causal);
                }
            }
        }
        std::printf("  q4df_block_attn_xmx_bf16 compared with the reference build: %zu runs\n", i);
    }
    std::printf("test_nemotron_h_xmx_attn_gpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
