// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-planned NemoChonk EXL3 experts (kernels/nemochonk_exl3_ops.cl) against the host plan and the separate kernels
// of the RAM-tier path:
//   nc_exl3_plan_small       == the expert groups NemoChonkModel builds on the host for M = 1..4
//   nc_exl3_pair_slots       == slot_map of every sorted pair, -1 behind the last owned pair
//   nc_exl3_expert_rot_f16   == (gather | clamped ReLU^2) + exl3_moe_input_had128_bf16, byte for byte
//   b6 routed projections    == four-way K reduction for all 15 active row masks
// Usage: test_nemochonk_exl3_plan_gpu <kernel_dir> [device]

#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { std::printf("[FAIL] %s\n", what.c_str()); ++g_fail; }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s <kernel_dir> [device]\n", argv[0]); return 2; }
    const std::string kd = argv[1];
    L0Runtime rt(argc > 2 ? std::atoi(argv[2]) : 0);
    ze_module_handle_t glue = rt.load_module(kd, "nemochonk_exl3_ops", "-cl-std=CL3.0");
    ze_module_handle_t x3 = rt.load_module(kd, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    ze_module_handle_t nc = rt.load_module(kd, "nemochonk_ops_decode128",
                                           "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DNC_DECODE128_ONLY");
    auto k_plan = rt.get_kernel(glue, "nc_exl3_plan_small");
    auto k_plan_m16 = rt.get_kernel(glue, "nc_exl3_plan_m16");
    auto k_slots = rt.get_kernel(glue, "nc_exl3_pair_slots");
    auto k_rot = rt.get_kernel(glue, "nc_exl3_expert_rot_f16");
    auto k_ref_rot = rt.get_kernel(x3, "exl3_moe_input_had128_bf16");
    auto k_relu2 = rt.get_kernel(nc, "nc_clamped_relu2_bf16");
    const int E = 512, TK = 10;
    std::vector<std::pair<void*, size_t>> mem;
    auto dev = [&](size_t n) { void* p = rt.alloc_device(n); mem.push_back({p, n}); return p; };
    auto up = [&](const void* src, size_t n) { void* p = dev(n); rt.h2d(p, src, n); rt.sync(); return p; };
    auto down = [&](const void* src, size_t n) { std::vector<uint8_t> v(n); rt.d2h(v.data(), src, n); rt.sync(); return v; };

    for (int seed = 1; seed <= 6; ++seed) {
        std::mt19937 rng((unsigned)seed);
        for (int ep : {1, 2}) {
            std::vector<int32_t> smap((size_t)E, -1);
            for (int e = 0; e < E; ++e) if (e % ep == ep - 1) smap[(size_t)e] = e / ep;
            void* d_smap = up(smap.data(), smap.size() * 4);
            for (int M : {1, 2, 3, 4, 8, 9, 12, 16}) {
                const int P = M * TK;
                const int hi = (M > 8) ? 1 : 0;
                std::vector<int32_t> ids((size_t)P);
                const int span = seed == 1 ? 12 : seed == 2 ? 24 : E;  // small spans: rows share most of their experts
                for (int t = 0; t < M; ++t) {
                    std::vector<int> pool((size_t)span);
                    for (int i = 0; i < span; ++i) pool[(size_t)i] = i;
                    std::shuffle(pool.begin(), pool.end(), rng);
                    for (int k = 0; k < TK; ++k) ids[(size_t)(t * TK + k)] = pool[(size_t)k];
                }
                std::vector<int32_t> want_ids((size_t)P), want((size_t)((3 + hi) * P), 0);
                for (int p = 0; p < P; ++p) want[(size_t)p] = -1;
                int gs = 0;
                for (int p = 0; p < P; ++p) {
                    const int sl = smap[(size_t)ids[(size_t)p]];
                    want_ids[(size_t)p] = sl;
                    if (sl < 0) continue;
                    int u = 0;
                    while (u < gs && want[(size_t)u] != sl) ++u;
                    if (u == gs) want[(size_t)gs++] = sl;
                    const int t = p / TK;
                    want[(size_t)(P + u)] |= 1 << t;
                    if (t < 8) {
                        want[(size_t)(2 * P + u)] |= (p % TK) << (4 * t);
                    } else {
                        want[(size_t)(3 * P + u)] |= (p % TK) << (4 * (t - 8));
                    }
                }
                void* d_ids = up(ids.data(), ids.size() * 4);
                std::vector<int32_t> junk((size_t)((3 + hi) * P), 0x5A5A5A5A);
                void* d_out = up(junk.data(), (size_t)P * 4);
                void* d_grp = up(junk.data(), junk.size() * 4);
                if (hi) {
                    rt.launch(k_plan_m16, 1, 1, 1, 256, 1, 1, d_ids, d_smap, d_out, d_grp, M, TK, E);
                } else {
                    rt.launch(k_plan, 1, 1, 1, 128, 1, 1, d_ids, d_smap, d_out, d_grp, M, TK, E);
                }
                const std::string tag = "seed " + std::to_string(seed) + " ep " + std::to_string(ep) + " M " + std::to_string(M);
                check(std::memcmp(down(d_out, (size_t)P * 4).data(), want_ids.data(), (size_t)P * 4) == 0, "plan ids " + tag);
                check(std::memcmp(down(d_grp, want.size() * 4).data(), want.data(), want.size() * 4) == 0, "plan groups " + tag);
            }
            const int P = 700, n_own = 431;
            std::vector<int32_t> topk((size_t)P), pmk((size_t)P);
            for (int p = 0; p < P; ++p) {
                topk[(size_t)p] = (int)(rng() % (unsigned)(E / ep)) * ep + (ep - 1);
                pmk[(size_t)p] = p;
            }
            std::shuffle(pmk.begin(), pmk.end(), rng);
            const int32_t meta[2] = {n_own, 9};
            void* d_out = dev((size_t)P * 4);
            rt.launch(k_slots, (P + 255) / 256, 1, 1, 256, 1, 1, up(topk.data(), topk.size() * 4), d_smap,
                      up(pmk.data(), pmk.size() * 4), up(meta, sizeof meta), d_out, P);
            const auto raw = down(d_out, (size_t)P * 4);
            const auto* got = reinterpret_cast<const int32_t*>(raw.data());
            bool ok = true;
            for (int p = 0; p < P; ++p) ok &= got[p] == (p < n_own ? smap[(size_t)topk[(size_t)pmk[(size_t)p]]] : -1);
            check(ok, "pair slots seed " + std::to_string(seed) + " ep " + std::to_string(ep));
        }

        // Rotation: K = 768 gathers token rows, K = 4096 applies the clamped ReLU^2 in place.
        for (int K : {768, 4096}) {
            const int P = 96, S = 7, rows = 24;
            const bool relu = K == 4096;
            std::uniform_real_distribution<float> u(-3.0f, 3.0f);
            auto bf16 = [](float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16); };
            const int xr = relu ? P : rows;
            std::vector<uint16_t> x((size_t)xr * K), suh((size_t)S * K);
            for (auto& v : x) {
                const unsigned r = rng() % 256;
                v = r == 0 ? 0x0000 : r == 1 ? 0x8000 : r == 2 ? 0x0003 : r == 3 ? bf16(200.0f) : r == 4 ? bf16(-200.0f) : bf16(u(rng));
            }
            for (auto& v : suh) v = (uint16_t)(((rng() & 1u) << 15) | (0x3800u + rng() % 0x0800u));
            std::vector<int32_t> ids((size_t)P), row((size_t)P);
            for (int p = 0; p < P; ++p) {
                ids[(size_t)p] = (int)(rng() % (unsigned)S);
                row[(size_t)p] = relu ? p : (int)(rng() % (unsigned)rows);
            }
            std::vector<uint16_t> gathered((size_t)P * K);
            for (int p = 0; p < P; ++p) std::memcpy(&gathered[(size_t)p * K], &x[(size_t)row[(size_t)p] * K], (size_t)K * 2);
            void* d_suh = up(suh.data(), suh.size() * 2);
            void* d_ids = up(ids.data(), ids.size() * 4);
            void* d_ref = up(gathered.data(), gathered.size() * 2);
            void* none = nullptr;
            const float cs = 16.0f;
            const int64_t tot = (int64_t)P * K;
            if (relu) rt.launch(k_relu2, (uint32_t)(((tot + 7) / 8 + 255) / 256), 1, 1, 256, 1, 1, d_ref, d_ref, tot, cs, 1.0f / cs);
            rt.launch(k_ref_rot, (uint32_t)(K / 128), (uint32_t)P, 1, 16, 1, 1, d_ref, d_suh, d_ids, none, d_ref, P, K, S, 1);
            void* d_x = up(x.data(), x.size() * 2);
            void* d_new = relu ? d_x : dev((size_t)P * K * 2);
            void* d_row = relu ? nullptr : up(row.data(), row.size() * 4);
            rt.launch(k_rot, (uint32_t)(K / 128), (uint32_t)P, 1, 16, 1, 1, d_x, d_row, d_suh, d_ids, d_new, P, K, 1,
                      relu ? cs : 0.0f, relu ? 1.0f / cs : 0.0f);
            const auto a = down(d_ref, (size_t)tot * 2), b = down(d_new, (size_t)tot * 2);
            size_t nd = 0;
            for (size_t i = 0; i < a.size(); i += 2) nd += (a[i] != b[i] || a[i + 1] != b[i + 1]);
            check(nd == 0, "rotation K " + std::to_string(K) + " seed " + std::to_string(seed) + ": " + std::to_string(nd) + " values differ");
        }
        for (auto& m : mem) rt.free_device(m.first, m.second);
        mem.clear();
    }
    // Each non-empty mask over four rows occurs once. This includes holes
    // left by the other wave, single-row experts and padded three-row DPAS.
    {
        constexpr int groups = 15, pairs = TK * 4;
        std::mt19937 rng(815);
        std::vector<int> grp(groups * 3, 0), ids(pairs, -1), routed(4, 0);
        for (int i = 0; i < groups; ++i) {
            const int mask = i + 1;
            grp[i] = groups - 1 - i;
            grp[groups + i] = mask;
            for (int t = 0; t < 4; ++t) if (mask & (1 << t)) {
                const int slot = TK - 1 - routed[t]++;
                ids[t * TK + slot] = grp[i];
                grp[2 * groups + i] |= slot << (4 * t);
            }
        }
        auto d_grp = up(grp.data(), grp.size() * sizeof(int));
        auto d_ids = up(ids.data(), ids.size() * sizeof(int));
        std::vector<uint32_t> w(groups * 4096 * 768 / 128 * 12);
        std::vector<uint16_t> act(pairs * 4096), scale(groups * 4096);
        for (auto& x : w) x = rng();
        for (auto& x : act) x = (rng() & 0x8000) | (0x2600 + rng() % 3072);
        for (auto& x : scale) x = 0x2000 + rng() % 512;
        auto d_a = up(act.data(), act.size() * 2);
        auto d_s = up(scale.data(), scale.size() * 2);
        auto d_w = up(w.data(), w.size() * 4);
        auto ref = rt.get_kernel(x3, "exl3_mul1_moe_dec_b6");
        for (int n : {4096, 768}) {
            const int k = n == 768 ? 4096 : 768;
            const size_t bytes = (size_t)pairs * n * 2;
            std::vector<uint16_t> poison((size_t)pairs * n, 0x7fff);
            auto out = up(poison.data(), bytes);
            rt.launch(ref, n / 128, 1, groups, 512, 1, 1, d_a, d_w, d_s, out, d_a, d_w, d_s, out,
                      d_ids, d_grp, pairs, n, k, groups, TK, groups, 0, 1);
            const auto expect = down(out, bytes);
            for (int split : {1, 2, 4}) {
                if (n == 4096 && split != 2) continue;
                const std::string variant = n == 4096 ? "up" : split == 1 ? "down_s1" : split == 4 ? "down_s4" : "down";
                auto kernel = rt.get_kernel(x3, "exl3_mul1_moe_dec_b6_nc_" + variant);
                rt.h2d(out, poison.data(), bytes);
                rt.launch(kernel, n / 128, 1, groups, 128 * split, 1, 1, d_a, d_w, d_s, out, d_grp, groups, TK);
                check(expect == down(out, bytes), "b6 projection " + variant + " vs four-way K reduction");
            }
        }
        for (auto& m : mem) rt.free_device(m.first, m.second);
        mem.clear();
    }
    // Mixed up/down widths in one dispatch. Use the independent fixed-rate
    // dense kernels as a four-way reduction oracle, including b3. Keep each
    // row in one rotating K partition to avoid comparing different reduction
    // trees. Alternate balanced pairs with a nonzero activation sum. Decode
    // uses the first 16 rows, prefill spans a full tile and a partial tile.
    {
        const auto pre = rt.load_module(kd, "qwen4_exl3", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
        const auto pre_mix = rt.get_kernel(pre, "exl3_mul1_moe_pre_raw_t256_nc_mix");
        constexpr int masks[] = {0x1000, 0x0001, 0x2002, 0x0404, 0x4028, 0x80c0, 0x0b10};
        constexpr int experts = 6, decode_rows = 16, rows = 128 + decode_rows, pairs = experts * rows;
        constexpr int per_expert = 7, groups = per_expert * experts;
        // The two words must differ. A constant slot would hide a wrong word or nibble index.
        auto slot = [](int e, int t) { return (e + t) % experts; };
        std::mt19937 rng(521);
        for (int n : {4096, 768}) {
            const int k = n == 768 ? 4096 : 768;
            const size_t unit = (size_t)n * k / 64; // u32 per half bit
            std::vector<uint32_t> w;
            std::vector<int> tiles, nt(1, 0), grp(6 * groups), perm;
            std::vector<uint16_t> act(pairs * k), sorted(pairs * k), scales;
            std::vector<float> sums(pairs);
            std::vector<int> offset;
            for (int e = 0; e < experts; ++e) {
                const int b = n == 4096 ? 3 + e : 8 - e;
                offset.push_back((int)(w.size() / unit));
                const int desc = offset.back() * 16 + b;
                w.resize(w.size() + unit * b);
                scales.insert(scales.end(), n, (uint16_t)(0x2000 + e * 0x400));
                for (int first = 0; first < rows; first += 128) {
                    tiles.insert(tiles.end(), {e, e * rows + first, std::min(128, rows - first)});
                    nt.insert(nt.end(), {n == 4096 ? desc : 0, n == 768 ? desc : 0});
                    ++nt[0];
                }
                for (int j = 0; j < per_expert; ++j) {
                    const int u = per_expert * e + j;
                    grp[u] = e;
                    grp[groups + u] = masks[j];
                    for (int t = 0; t < decode_rows; ++t)
                        if (masks[j] & (1 << t))
                            grp[(2 + t / 8) * groups + u] |= slot(e, t) << (4 * (t % 8));
                    grp[(n == 4096 ? 4 : 5) * groups + u] = desc;
                }
                for (int t = 0; t < rows; ++t) {
                    const int pair = t * experts + slot(e, t);
                    perm.push_back(pair);
                    for (int i = 0; i < k; i += 2) {
                        const uint16_t x = (i / 128) % 4 == t % 4 ? (uint16_t)(0x3000 | (rng() & 0x8000)) : 0;
                        const int a = pair * k + i, b0 = (e * rows + t) * k + i;
                        const bool same_sign = (t & 1) && i == (t % 4) * 128;
                        act[a] = sorted[b0] = x;
                        act[a + 1] = sorted[b0 + 1] = same_sign ? x : x ^ 0x8000;
                        if (same_sign) sums[e * rows + t] = (x & 0x8000) ? -0.25f : 0.25f;
                    }
                }
            }
            for (auto& x : w) x = rng();
            auto* weights = (uint32_t*)up(w.data(), w.size() * 4);
            auto* scale = (uint16_t*)up(scales.data(), scales.size() * 2);
            auto* input = (uint16_t*)up(sorted.data(), sorted.size() * 2);
            auto act_dev = up(act.data(), act.size() * 2);
            auto grp_dev = up(grp.data(), grp.size() * 4);
            const size_t bytes = (size_t)pairs * n * 2;
            auto* ref = (uint16_t*)dev(bytes);
            for (int e = 0; e < experts; ++e) {
                const auto kernel = rt.get_kernel(x3, "exl3_mul1_dense_dec_b" + std::to_string(n == 4096 ? 3 + e : 8 - e));
                for (int t = 0; t < rows; t += decode_rows) {
                    const int base = e * rows + t;
                    rt.launch(kernel, n / 128, 1, 1, 512, 1, 1, input + base * k, weights + offset[e] * unit,
                              scale + e * n, ref + base * n, decode_rows, n, k, 1);
                }
            }
            const auto dense = down(ref, bytes);
            std::vector<uint8_t> expected(bytes);
            for (int i = 0; i < pairs; ++i)
                std::memcpy(expected.data() + perm[i] * n * 2, dense.data() + i * n * 2, n * 2);
            std::vector<uint16_t> poison((size_t)pairs * n, 0x7fff);
            auto out = dev(bytes);
            for (int split : {1, 2, 4}) {
                if (n == 4096 && split != 2) continue;
                const std::string variant = n == 4096 ? "up" : split == 1 ? "down_s1" : split == 4 ? "down_s4" : "down";
                auto kernel = rt.get_kernel(x3, "exl3_mul1_moe_dec_mix_nc_" + variant);
                rt.h2d(out, poison.data(), bytes);
                rt.launch(kernel, n / 128, 1, groups, 128 * split, 1, 1, act_dev, weights, scale, out, grp_dev, groups, experts);
                const size_t dec_bytes = (size_t)decode_rows * experts * n * 2;
                const auto decoded = down(out, dec_bytes);
                check(std::equal(decoded.begin(), decoded.end(), expected.begin()), "mixed decode b3..b8 " + variant);

                // A 16-bit mask still has room for only four active rows per group.
                const int invalid[] = {0, 0x001f, 0, 0, 3, 8};
                auto bad_grp = up(invalid, sizeof(invalid));
                rt.h2d(out, poison.data(), dec_bytes);
                rt.launch(kernel, n / 128, 1, 1, 128 * split, 1, 1, act_dev, weights, scale, out, bad_grp, 1, experts);
                const auto untouched = down(out, dec_bytes);
                check(std::memcmp(untouched.data(), poison.data(), dec_bytes) == 0, "reject five-row group " + variant);
            }
            auto tile_dev = up(tiles.data(), tiles.size() * 4);
            auto count_dev = up(nt.data(), nt.size() * 4);
            auto sum_dev = up(sums.data(), sums.size() * 4);
            auto perm_dev = up(perm.data(), perm.size() * 4);
            void* none = nullptr;
            rt.h2d(out, poison.data(), bytes);
            rt.launch(pre_mix, nt[0] * (n / 256), 1, 1, 256, 1, 1, input, sum_dev, weights, scale, perm_dev,
                      tile_dev, count_dev, none, none, out, none, pairs, n, k, experts, 1);
            check(expected == down(out, bytes), "mixed prefill b3..b8 N=" + std::to_string(n));
            for (auto& m : mem) rt.free_device(m.first, m.second);
            mem.clear();
        }
    }
    std::printf("%s test_nemochonk_exl3_plan_gpu\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
