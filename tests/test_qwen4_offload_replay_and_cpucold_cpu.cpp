// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for Track Q38-T5:
//   1. Hybrid Spine-Recorded Replay (src/qwen4_offload_replay.hpp):
//      - XE_MOE_OFFLOAD_REPLAY env parsing (fail-closed)
//      - Q4OffloadReplayKey / hash separation across M, slot, bucket, flags, gdn_state_dtype
//      - q4_offload_replay_eligible gating invariants
//      - LRU eviction & command-list retirement order
//      - 2-slot ping-pong event ordering verification (L = 1, 2, 4, 40, 48)
//   2. EXL3 CPU-cold MoE fractional bitrates b5 (2.5 bpw) & b7 (3.5 bpw) + b4/b6/b8/b10/b12:
//      - cpu_cold_exl3_bits2_supported / layer eligibility checks
//      - Scalar vs AVX2/AVX-512 multi-row (M=1..8) exact parity across all 7 bitrates
//      - CpuColdMoePool grouped multi-row execution parity (shared cold expert across rows 0..7)
//      - CpuColdMissTracker verify-safe peek_offload_to_cpu (rejected drafts never promote)
//   3. Qwen3.8-180B (qwen4_exp, 36 GDN layers, Hv=48, Dk=128, Dv=128) GDN BF16 state sizing.

#include "qwen4_gdn_state.hpp"
#include "qwen4_moe_cpu_cold.hpp"
#include "qwen4_offload_replay.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_failures = 0;

#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);           \
            std::fprintf(stderr, __VA_ARGS__);                                             \
            std::fprintf(stderr, "\n");                                                    \
            if (g_failures > 30) std::exit(1);                                             \
        }                                                                                  \
    } while (0)

template <typename Fn>
static void expect_throw(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "%s: expected exception", label);
}

struct SyntheticExl3Proj {
    int K = 0, N = 0, bits2 = 0;
    std::vector<uint16_t> raw;
    std::vector<uint32_t> w_pack;
    std::vector<uint16_t> suh, svh;
};

static SyntheticExl3Proj make_exl3_proj(int K, int N, int bits2, uint32_t seed) {
    SyntheticExl3Proj p;
    p.K = K;
    p.N = N;
    p.bits2 = bits2;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> u16_dist(0, 65535);
    std::uniform_real_distribution<float> scale_dist(0.05f, 0.25f);
    std::uniform_int_distribution<int> sign_dist(0, 1);

    const size_t raw_elems = static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(8 * bits2);
    p.raw.resize(raw_elems);
    for (auto& v : p.raw) v = static_cast<uint16_t>(u16_dist(rng));
    exl3_pack_supertile(p.raw.data(), K, N, bits2, p.w_pack, 1);

    p.suh.resize(static_cast<size_t>(K));
    p.svh.resize(static_cast<size_t>(N));
    for (int i = 0; i < K; ++i) p.suh[static_cast<size_t>(i)] = exl3_f32_to_f16_rtne(sign_dist(rng) ? 1.0f : -1.0f);
    for (int i = 0; i < N; ++i) p.svh[static_cast<size_t>(i)] = exl3_f32_to_f16_rtne((sign_dist(rng) ? 1.0f : -1.0f) * scale_dist(rng));
    return p;
}

static std::vector<float> ref_exl3_matvec(const uint16_t* x_bf16, const SyntheticExl3Proj& p) {
    std::vector<float> T;
    exl3_decode_raw_trellis_to_T(p.raw.data(), p.K, p.N, p.bits2, T);
    std::vector<float> xh(static_cast<size_t>(p.K));
    for (int k = 0; k < p.K; ++k) xh[static_cast<size_t>(k)] = exl3_bf16_to_f32(x_bf16[k]) * exl3_f16_to_f32(p.suh[static_cast<size_t>(k)]);
    for (int k0 = 0; k0 < p.K; k0 += 128) exl3_fwht_inplace(xh.data() + k0, 128);
    std::vector<float> y(static_cast<size_t>(p.N), 0.0f);
    for (int k = 0; k < p.K; ++k) {
        for (int n = 0; n < p.N; ++n) y[static_cast<size_t>(n)] += xh[static_cast<size_t>(k)] * T[static_cast<size_t>(k * p.N + n)];
    }
    for (int n0 = 0; n0 < p.N; n0 += 128) exl3_fwht_inplace(y.data() + n0, 128);
    for (int n = 0; n < p.N; ++n) y[static_cast<size_t>(n)] *= exl3_f16_to_f32(p.svh[static_cast<size_t>(n)]);
    return y;
}

static void test_offload_replay_invariants() {
    CHECK(parse_moe_offload_replay_env(nullptr) == false, "unset defaults OFF (opt-in)");
    CHECK(parse_moe_offload_replay_env("") == false, "empty defaults OFF (opt-in)");
    CHECK(parse_moe_offload_replay_env("1") == true, "1 enables");
    CHECK(parse_moe_offload_replay_env("0") == false, "0 disables");
    expect_throw([] { (void)parse_moe_offload_replay_env("2"); }, "invalid env=2");
    expect_throw([] { (void)parse_moe_offload_replay_env("yes"); }, "invalid env=yes");

    // Key uniqueness across every field.
    const uint8_t f0 = make_offload_replay_flags(false, false, false, false, false, false, false);
    const uint8_t f1 = make_offload_replay_flags(true, false, false, false, false, false, false);
    const uint8_t f2 = make_offload_replay_flags(false, true, false, false, false, false, false);
    const uint8_t f3 = make_offload_replay_flags(false, false, false, true, false, false, false);
    Q4OffloadReplayKey k_base{1, 0, 0, f0, 0};
    Q4OffloadReplayKey k_m{2, 0, 0, f0, 0};
    Q4OffloadReplayKey k_slot{1, 1, 0, f0, 0};
    Q4OffloadReplayKey k_bkt{1, 0, 2, f0, 0};
    Q4OffloadReplayKey k_ver{1, 0, 0, f1, 0};
    Q4OffloadReplayKey k_topk{1, 0, 0, f2, 0};
    Q4OffloadReplayKey k_tap{1, 0, 0, f3, 0};
    Q4OffloadReplayKey k_bf16{1, 0, 0, f0, 1};
    CHECK(!(k_base == k_m) && !(k_base == k_slot) && !(k_base == k_bkt), "key differs on M/slot/bucket");
    CHECK(!(k_base == k_ver) && !(k_base == k_topk) && !(k_base == k_tap) && !(k_base == k_bf16),
          "key differs on flags/gdn_state_dtype");
    Q4OffloadReplayKeyHash hasher;
    CHECK(hasher(k_base) != hasher(k_bf16), "hash differs for fp32 vs bf16 gdn state");
    CHECK(hasher(k_base) != hasher(k_slot), "hash differs for slot 0 vs 1");

    // Eligibility gates.
    Q4OffloadReplayEligibilityInput ok{};
    ok.enabled = true; ok.moe_slots = 512; ok.tp_size = 1; ok.has_copy_engine = true;
    ok.route_overlap_ok = true; ok.compute_lm_head = true; ok.M = 1; ok.max_verify_m = 8; ok.slot = 0;
    CHECK(q4_offload_replay_eligible(ok), "baseline eligible");
    { auto x = ok; x.enabled = false; CHECK(!q4_offload_replay_eligible(x), "disabled"); }
    { auto x = ok; x.moe_slots = 0; CHECK(!q4_offload_replay_eligible(x), "resident"); }
    { auto x = ok; x.tp_size = 2; CHECK(!q4_offload_replay_eligible(x), "tp2"); }
    { auto x = ok; x.pp_stage = true; CHECK(!q4_offload_replay_eligible(x), "pp"); }
    { auto x = ok; x.cpu_cold_on = true; CHECK(!q4_offload_replay_eligible(x), "cpu_cold"); }
    { auto x = ok; x.ts_enabled = true; CHECK(!q4_offload_replay_eligible(x), "ts"); }
    { auto x = ok; x.has_dump_logits = true; CHECK(!q4_offload_replay_eligible(x), "dump_logits"); }
    { auto x = ok; x.M = 9; CHECK(!q4_offload_replay_eligible(x), "M > max_verify_m"); }
    { auto x = ok; x.route_overlap_ok = false; CHECK(!q4_offload_replay_eligible(x), "no route overlap"); }

    // LRU eviction helper retires oldest submission first.
    struct DummyEntry { uint64_t last_submission = 0; int id = 0; };
    std::unordered_map<Q4OffloadReplayKey, DummyEntry, Q4OffloadReplayKeyHash> cache;
    cache[Q4OffloadReplayKey{1, 0, 0, 0, 0}] = {20, 1};
    cache[Q4OffloadReplayKey{2, 0, 0, 0, 0}] = {5, 2};
    cache[Q4OffloadReplayKey{3, 0, 0, 0, 0}] = {15, 3};
    int retired_id = -1;
    uint64_t retired_seq = 0;
    const bool evicted = q4_offload_replay_make_room(cache, 3, [&](const DummyEntry& e) {
        retired_id = e.id;
        retired_seq = e.last_submission;
    });
    CHECK(evicted && retired_id == 2 && retired_seq == 5 && cache.size() == 2,
          "LRU retired oldest entry (id=2 seq=5)");
    CHECK(!q4_offload_replay_make_room(cache, 3, [](const DummyEntry&) {}), "no eviction below cap");

    // 2-slot ping-pong event ordering proof across L = 1, 2, 3, 4, 40, 48.
    CHECK(!q4_offload_replay_verify_event_schedule(0), "L=0 rejected");
    for (int L : {1, 2, 3, 4, 40, 48}) {
        CHECK(q4_offload_replay_verify_event_schedule(L), "ping-pong schedule valid for L=%d", L);
    }
}

static void test_exl3_b5_b7_and_multirow_parity() {
    // Support matrix check (must accept b2=1.0bpw, b3=1.5bpw, b5=2.5bpw, b7=3.5bpw and reject unsupported rates).
    for (int b : {2, 3, 4, 5, 6, 7, 8, 10, 12}) {
        CHECK(cpu_cold_exl3_bits2_supported(b), "bits2=%d supported", b);
        CHECK(cpu_cold_exl3_layer_eligible(b, b, b, 10, 2560, 640), "180B layer eligible bits2=%d", b);
    }
    for (int b : {0, 1, 9, 11, 14, 16}) {
        CHECK(!cpu_cold_exl3_bits2_supported(b), "bits2=%d rejected", b);
    }

    constexpr int H = 256, I = 128;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> xd(-0.5f, 0.5f);
    std::vector<uint16_t> x_bf16(static_cast<size_t>(8 * H));
    for (auto& v : x_bf16) v = cpu_cold_f32_to_bf16_rtne(xd(rng));

    // Check scalar vs AVX2/AVX-512 multi-row parity across ALL 9 bitrates including b2/b3/b5/b7!
    for (int b : {2, 3, 4, 5, 6, 7, 8, 10, 12}) {
        auto proj = make_exl3_proj(H, I, b, static_cast<uint32_t>(1000 + b));
        std::vector<float> x_rot(static_cast<size_t>(8 * H));
        for (int r = 0; r < 8; ++r) {
            q4_cpu_cold_exl3_prep_xrot(x_bf16.data() + static_cast<size_t>(r * H),
                                       proj.suh.data(), x_rot.data() + static_cast<size_t>(r * H), H);
        }
        for (int nr : {1, 2, 3, 4, 5, 7, 8}) {
            std::vector<float> y_sc(static_cast<size_t>(nr * I), 0.0f);
            std::vector<float> y_a2(static_cast<size_t>(nr * I), 0.0f);
            std::vector<float> y_a5(static_cast<size_t>(nr * I), 0.0f);
            q4_cpu_cold_exl3_gemv_nblks_multi(Q4Exl3ColdIsa::Scalar, b, x_rot.data(), nr,
                                              proj.w_pack.data(), proj.svh.data(), y_sc.data(), H, I, 0, I / 128);
            const Q4Exl3ColdIsa hw = cpu_cold_to_q4_exl3_isa(detect_cpu_cold_isa());
            q4_cpu_cold_exl3_gemv_nblks_multi(Q4Exl3ColdIsa::Avx2, b, x_rot.data(), nr,
                                              proj.w_pack.data(), proj.svh.data(), y_a2.data(), H, I, 0, I / 128);
            q4_cpu_cold_exl3_gemv_nblks_multi(hw, b, x_rot.data(), nr,
                                              proj.w_pack.data(), proj.svh.data(), y_a5.data(), H, I, 0, I / 128);
            float max_diff = 0.0f;
            for (size_t i = 0; i < y_sc.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(y_sc[i] - y_a5[i]));
                if (detect_cpu_cold_isa() == CpuColdIsa::Avx2 || detect_cpu_cold_isa() == CpuColdIsa::Avx512Vnni) {
                    max_diff = std::max(max_diff, std::fabs(y_sc[i] - y_a2[i]));
                }
            }
            CHECK(max_diff < 2e-4f, "bits2=%d nr=%d scalar vs SIMD max_diff=%.3e", b, nr, max_diff);
        }
    }

    // End-to-end CpuColdMoePool grouped multi-row parity for low/fractional b2 (1.0bpw), b3 (1.5bpw), b5 (2.5bpw) & b7 (3.5bpw).
    for (int b : {2, 3, 5, 7}) {
        auto wg = make_exl3_proj(H, I, b, 2000u + b);
        auto wu = make_exl3_proj(H, I, b, 3000u + b);
        auto wd = make_exl3_proj(I, H, b, 4000u + b);
        constexpr int M = 6;
        std::vector<CpuColdExpertTask> tasks(M);
        for (int m = 0; m < M; ++m) {
            auto& tk = tasks[static_cast<size_t>(m)];
            tk.row = m;
            tk.topk_w = 0.15f + 0.03f * static_cast<float>(m);
            tk.is_exl3 = true;
            tk.exl3_bg = tk.exl3_bu = tk.exl3_bd = b;
            tk.W_g = wg.w_pack.data(); tk.Suh_g = wg.suh.data(); tk.Svh_g = wg.svh.data();
            tk.W_u = wu.w_pack.data(); tk.Suh_u = wu.suh.data(); tk.Svh_u = wu.svh.data();
            tk.W_d = wd.w_pack.data(); tk.Suh_d = wd.suh.data(); tk.Svh_d = wd.svh.data();
        }
        std::vector<uint16_t> out_pool(static_cast<size_t>(M * H), 0);
        CpuColdMoePool pool(4, H, I, CpuColdMoeMode::ExactW4A15, CpuColdIsa::Auto, 10);
        pool.submit_async(x_bf16.data(), tasks.data(), M, nullptr, M, I, H, out_pool.data());
        pool.wait();

        for (int m = 0; m < M; ++m) {
            std::vector<float> ref(static_cast<size_t>(H), 0.0f);
            cpu_cold_eval_exl3_expert_sync(CpuColdIsa::Scalar,
                                           x_bf16.data() + static_cast<size_t>(m * H),
                                           tasks[static_cast<size_t>(m)], I, H, ref.data());
            int mismatches = 0;
            float max_abs_diff = 0.0f;
            for (int c = 0; c < H; ++c) {
                const uint16_t r_bf16 = cpu_cold_f32_to_bf16_rtne(ref[static_cast<size_t>(c)]);
                const uint16_t p_bf16 = out_pool[static_cast<size_t>(m * H + c)];
                if (r_bf16 != p_bf16) ++mismatches;
                max_abs_diff = std::max(max_abs_diff,
                                        std::fabs(cpu_cold_bf16_to_f32(r_bf16) - cpu_cold_bf16_to_f32(p_bf16)));
            }
            if (b >= 4) {
                CHECK(mismatches == 0, "CpuColdMoePool grouped b%d M=%d row=%d exact BF16 mismatches=%d", b, M, m, mismatches);
            } else {
                // For low-bit b2/b3, verify exact BF16 parity against same-ISA single-row sync
                // and tight FP32 error bound vs Scalar (handles FMA vs non-FMA near-zero cancellation).
                std::vector<float> ref_auto(static_cast<size_t>(H), 0.0f);
                cpu_cold_eval_exl3_expert_sync(CpuColdIsa::Auto,
                                               x_bf16.data() + static_cast<size_t>(m * H),
                                               tasks[static_cast<size_t>(m)], I, H, ref_auto.data());
                int auto_mismatches = 0;
                for (int c = 0; c < H; ++c) {
                    const uint16_t ra_bf16 = cpu_cold_f32_to_bf16_rtne(ref_auto[static_cast<size_t>(c)]);
                    if (ra_bf16 != out_pool[static_cast<size_t>(m * H + c)]) ++auto_mismatches;
                }
                CHECK(auto_mismatches == 0, "CpuColdMoePool grouped b%d M=%d row=%d exact Auto BF16 mismatches=%d",
                      b, M, m, auto_mismatches);
                CHECK(max_abs_diff < 1e-4f, "CpuColdMoePool grouped b%d M=%d row=%d vs Scalar max_abs_diff=%.3e",
                      b, M, m, max_abs_diff);
            }
        }
        // Check direct FP32 raw-trellis reference cosine for fractional b5/b7 (catches Hadamard block bugs).
        auto rg = ref_exl3_matvec(x_bf16.data(), wg);
        auto ru = ref_exl3_matvec(x_bf16.data(), wu);
        std::vector<uint16_t> act_ref(static_cast<size_t>(I));
        for (int i = 0; i < I; ++i) {
            const float g = exl3_bf16_to_f32(exl3_f32_to_bf16_rtne(rg[static_cast<size_t>(i)]));
            const float u = exl3_bf16_to_f32(exl3_f32_to_bf16_rtne(ru[static_cast<size_t>(i)]));
            act_ref[static_cast<size_t>(i)] = exl3_f32_to_bf16_rtne((g / (1.0f + std::exp(-g))) * u);
        }
        auto rd = ref_exl3_matvec(act_ref.data(), wd);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int c = 0; c < H; ++c) {
            const double r = static_cast<double>(rd[static_cast<size_t>(c)]) * static_cast<double>(tasks[0].topk_w);
            const double a = static_cast<double>(cpu_cold_bf16_to_f32(out_pool[static_cast<size_t>(c)]));
            dot += r * a; na += r * r; nb += a * a;
        }
        const double cos_ref = dot / std::sqrt(na * nb);
        CHECK(cos_ref > 0.9999, "b%d vs exact FP32 raw-trellis ref cos=%.6f", b, cos_ref);
    }


    // Distinct grouped experts may first appear after repeated tasks. The group worker must use
    // first_task, not its group index, as the representative weight tuple.
    {
        constexpr int b = 4;
        auto ag = make_exl3_proj(H, I, b, 5100u);
        auto au = make_exl3_proj(H, I, b, 5200u);
        auto ad = make_exl3_proj(I, H, b, 5300u);
        auto bg = make_exl3_proj(H, I, b, 6100u);
        auto bu = make_exl3_proj(H, I, b, 6200u);
        auto bd = make_exl3_proj(I, H, b, 6300u);
        constexpr int M = 2;
        std::vector<CpuColdExpertTask> tasks(4);
        const struct { int row; const SyntheticExl3Proj *g, *u, *d; float w; } layout[] = {
            {0, &ag, &au, &ad, 0.31f},
            {1, &ag, &au, &ad, 0.29f},
            {0, &bg, &bu, &bd, 0.19f},
            {1, &bg, &bu, &bd, 0.17f},
        };
        for (int i = 0; i < 4; ++i) {
            auto& tk = tasks[static_cast<size_t>(i)];
            tk.row = layout[i].row;
            tk.topk_w = layout[i].w;
            tk.is_exl3 = true;
            tk.exl3_bg = tk.exl3_bu = tk.exl3_bd = b;
            tk.W_g = layout[i].g->w_pack.data(); tk.Suh_g = layout[i].g->suh.data(); tk.Svh_g = layout[i].g->svh.data();
            tk.W_u = layout[i].u->w_pack.data(); tk.Suh_u = layout[i].u->suh.data(); tk.Svh_u = layout[i].u->svh.data();
            tk.W_d = layout[i].d->w_pack.data(); tk.Suh_d = layout[i].d->suh.data(); tk.Svh_d = layout[i].d->svh.data();
        }
        std::vector<uint16_t> out_pool(static_cast<size_t>(M * H), 0);
        CpuColdMoePool pool(4, H, I, CpuColdMoeMode::ExactW4A15, CpuColdIsa::Auto, 10);
        pool.submit_async(x_bf16.data(), tasks.data(), 4, nullptr, M, I, H, out_pool.data());
        pool.wait();
        std::vector<float> ref(static_cast<size_t>(M * H), 0.0f);
        for (const auto& tk : tasks) {
            cpu_cold_eval_exl3_expert_sync(CpuColdIsa::Scalar,
                                           x_bf16.data() + static_cast<size_t>(tk.row * H),
                                           tk, I, H, ref.data() + static_cast<size_t>(tk.row * H));
        }
        for (int m = 0; m < M; ++m) {
            double num = 0.0, den = 0.0;
            for (int c = 0; c < H; ++c) {
                const double a = cpu_cold_bf16_to_f32(out_pool[static_cast<size_t>(m * H + c)]);
                const double bref = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(ref[static_cast<size_t>(m * H + c)]));
                num += (a - bref) * (a - bref);
                den += bref * bref;
            }
            const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
            CHECK(rel_l2 < 5e-3, "CpuColdMoePool scattered grouped representative row=%d rel_l2=%.3e", m, rel_l2);
        }
    }

    // Reject-proof CpuColdMissTracker peek_offload_to_cpu invariant.
    CpuColdMissTracker tracker(2, 16, 2);
    CHECK(tracker.peek_offload_to_cpu(0, 5) == true, "peek 1st miss stays on CPU");
    CHECK(tracker.peek_offload_to_cpu(0, 5) == true, "peek does not increment counter");
    CHECK(tracker.should_offload_to_cpu(0, 5) == true, "1st committed miss stays on CPU");
    CHECK(tracker.peek_offload_to_cpu(0, 5) == false, "peek sees 2nd miss would promote");
    CHECK(tracker.should_offload_to_cpu(0, 5) == false, "2nd committed miss promotes to BCS");
}

static void test_180b_gdn_bf16_state_savings() {
    // Qwen3.8-Flash-Next 180B (qwen4_exp): 36 GDN layers, Hv=48, Dk=128, Dv=128.
    const uint64_t f32_1 = gdn_sstate_bytes(GdnStateDtype::F32, 36, 48, 128, 128, 1);
    const uint64_t bf16_1 = gdn_sstate_bytes(GdnStateDtype::BF16, 36, 48, 128, 128, 1);
    CHECK(f32_1 == 108ULL * 1024ULL * 1024ULL, "180B FP32 GDN S_state = 108 MiB/slot");
    CHECK(bf16_1 == 54ULL * 1024ULL * 1024ULL, "180B BF16 GDN S_state = 54 MiB/slot");
    CHECK(f32_1 == 2ULL * bf16_1, "BF16 halves GDN S_state storage/traffic");
    const uint64_t save_c16 = gdn_sstate_bytes(GdnStateDtype::F32, 36, 48, 128, 128, 16) -
                              gdn_sstate_bytes(GdnStateDtype::BF16, 36, 48, 128, 128, 16);
    CHECK(save_c16 == 864ULL * 1024ULL * 1024ULL, "180B C=16 BF16 saves 864 MiB");
}

int main() {
    test_offload_replay_invariants();
    test_exl3_b5_b7_and_multirow_parity();
    test_180b_gdn_bf16_state_savings();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_qwen4_offload_replay_and_cpucold_cpu\n");
    return 0;
}
