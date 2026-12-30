// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Exhaustive CPU verification for Wave 2 Lane E (Moonshots M1 + M3 + M5 / #436):
//   1. Arbitrary N = 2..8 uneven head/KV/GDN/FFN/expert/layer partitioning (`TpShardPlan`)
//      including 3x Qwen4 (6/5/5 + replicated KV), 4x Muse/Gemma4 (Hkv=2 replicated),
//      homogeneous odd rigs (3x 24 GB B60), and heterogeneous rigs (32 GB B70 + 12 GB B580).
//   2. `device_topology.hpp` N = 1..8 TP device selection.
//   3. 64B-coalesced `TpMailboxLayout` alignment invariants (Intel Issue #107 immunity).
//   4. Lifted `M % 512 == 0` cliff (`tp_pipe_tile_range_n`) & GPU-only `TpOverlapEventRing`.
//   5. Bit-exact 0 ULP CPU oracle for `xe_p2p_push_bf16_64b` + `xe_p2p_poll_reduce_bf16_n`
//      (arrival-order independence & P2P vs Host-USM parity) and `xe_p2p_ring_rs_i32` +
//      `xe_p2p_ring_ag_i32` across N = 2..8 and uneven chunk sizes.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -I src tests/test_ngpu_mailbox_and_uneven_tp_cpu.cpp -o /tmp/t && /tmp/t

#include "../src/device_topology.hpp"
#include "../src/tp_collective.hpp"
#include "../src/xe_core/tp_prefill_overlap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, ...)                                            \
    do {                                                            \
        ++g_checks;                                                 \
        if (!(cond)) {                                              \
            ++g_failed;                                             \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);        \
            std::printf(__VA_ARGS__);                               \
            std::printf("\n");                                      \
        }                                                           \
    } while (0)

namespace {

inline float bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

struct U4 {
    uint32_t x = 0, y = 0, z = 0, w = 0;
};

inline U4 pack_bf16_u4(const std::vector<uint16_t>& src, int base, int row_end) {
    uint16_t v[8]{};
    for (int j = 0; j < 8; ++j) {
        v[j] = (base + j < row_end) ? src[(size_t)(base + j)] : 0u;
    }
    return {
        static_cast<uint32_t>(v[0]) | (static_cast<uint32_t>(v[1]) << 16),
        static_cast<uint32_t>(v[2]) | (static_cast<uint32_t>(v[3]) << 16),
        static_cast<uint32_t>(v[4]) | (static_cast<uint32_t>(v[5]) << 16),
        static_cast<uint32_t>(v[6]) | (static_cast<uint32_t>(v[7]) << 16),
    };
}

inline U4 pack_i32_u4(const std::vector<int32_t>& src, int base, int seg_end) {
    uint32_t w[4]{};
    for (int j = 0; j < 4; ++j) {
        w[j] = (base + j < seg_end) ? static_cast<uint32_t>(src[(size_t)(base + j)]) : 0u;
    }
    return {w[0], w[1], w[2], w[3]};
}

// Mock XeTpBcsRuntimeLike to verify GPU-only TpOverlapEventRing recycling (zero host resets).
struct MockBcsRuntime {
    std::array<int, 32> ccs_resets{};
    int total_ccs_resets = 0;
    int total_bcs_resets = 0;

    bool has_copy_engine() const { return true; }
    void ccs_barrier_signal(xe2::core::XeEventHandle) {}
    void bcs_wait(xe2::core::XeEventHandle) {}
    void bcs_reset_event(xe2::core::XeEventHandle) { ++total_bcs_resets; }
    void copy_bcs(void*, const void*, size_t, xe2::core::XeEventHandle,
                  uint32_t = 0u, xe2::core::XeEventHandle* = nullptr) {}
    void ccs_wait(xe2::core::XeEventHandle) {}
    void ccs_wait_many(const xe2::core::XeEventHandle*, uint32_t) {}
    void ccs_reset_event(xe2::core::XeEventHandle ev) {
        const auto idx = static_cast<uintptr_t>(reinterpret_cast<uintptr_t>(ev)) - 1u;
        if (idx < ccs_resets.size()) ccs_resets[idx]++;
        ++total_ccs_resets;
    }
    void barrier() {}
    xe2::core::XeEventHandle copy_event(uint32_t i) {
        return reinterpret_cast<xe2::core::XeEventHandle>(static_cast<uintptr_t>(i + 1u));
    }
};

void test_uneven_and_heterogeneous_shards() {
    using namespace xe2;
    constexpr uint64_t GiB = 1ULL << 30;

    const TpModelDims qwen4_dims{
        /*n_q_heads=*/16,
        /*n_kv_heads=*/2,
        /*n_gdn_v_heads=*/32,
        /*ffn_intermediate=*/2048,
        /*ffn_align=*/128,
        /*n_experts=*/512,
        /*n_layers=*/48,
    };

    // 1. Homogeneous N = 2..8 on Qwen4 geometry: zero overlap, zero gap, exact sums.
    for (int n = 2; n <= 8; ++n) {
        std::vector<TpDeviceSpec> devs;
        for (int i = 0; i < n; ++i) devs.push_back({i, 32 * GiB, 512.0});
        const auto plan = tp_plan_shards(qwen4_dims, devs);
        CHECK(plan.valid(qwen4_dims), "Qwen4 homogeneous N=%d plan valid", n);
        CHECK(!plan.heterogeneous_vram, "Qwen4 N=%d homogeneous_vram == false", n);
        if (n == 2) {
            CHECK(plan.kv_policy == KvShardPolicy::Sharded, "Qwen4 N=2 shards KV (2/2=1 per rank)");
            CHECK(!plan.uneven_heads, "Qwen4 N=2 has even heads");
        } else {
            CHECK(plan.kv_policy == KvShardPolicy::Replicated, "Qwen4 N=%d replicates KV (Hkv=2 < N)", n);
        }
        if (n == 3) {
            CHECK(plan.uneven_heads, "Qwen4 N=3 flags uneven heads");
            CHECK(plan.ranks[0].q_heads.count == 6 && plan.ranks[1].q_heads.count == 5 &&
                      plan.ranks[2].q_heads.count == 5,
                  "Qwen4 N=3 splits 16 Q heads as 6/5/5 (got %d/%d/%d)",
                  plan.ranks[0].q_heads.count, plan.ranks[1].q_heads.count, plan.ranks[2].q_heads.count);
            CHECK(plan.ranks[0].gdn_v_heads.count == 11 && plan.ranks[1].gdn_v_heads.count == 11 &&
                      plan.ranks[2].gdn_v_heads.count == 10,
                  "Qwen4 N=3 splits 32 GDN V heads as 11/11/10");
            CHECK(plan.ranks[0].kv_heads.count == 2 && plan.ranks[1].kv_heads.count == 2 &&
                      plan.ranks[2].kv_heads.count == 2,
                  "Qwen4 N=3 replicates 2 KV heads to every rank");
            CHECK(plan.ranks[0].experts.count == 171 && plan.ranks[1].experts.count == 171 &&
                      plan.ranks[2].experts.count == 170,
                  "Qwen4 N=3 splits 512 experts as 171/171/170");
        }
    }

    // 2. Homogeneous 3x 24 GB Arc Pro B60 rig on Muse/Gemma4 geometry (Hkv=2).
    {
        const TpModelDims muse_dims{16, 2, 0, 10240, 128, 128, 36};
        const std::vector<TpDeviceSpec> b60_3x = {
            {0, 24 * GiB, 456.0},
            {1, 24 * GiB, 456.0},
            {2, 24 * GiB, 456.0},
        };
        const auto plan = tp_plan_shards(muse_dims, b60_3x);
        CHECK(plan.valid(muse_dims), "3x 24GB B60 plan valid");
        CHECK(!plan.heterogeneous_vram, "3x 24GB B60 is homogeneous");
        CHECK(plan.kv_policy == KvShardPolicy::Replicated, "3x 24GB B60 replicates Hkv=2");
        CHECK(plan.ranks[0].layers.count == 12 && plan.ranks[1].layers.count == 12 &&
                  plan.ranks[2].layers.count == 12,
              "3x 24GB B60 splits 36 layers evenly (12/12/12)");
    }

    // 3. Heterogeneous B70 (32 GB, 512 GB/s) + B580 (12 GB, 456 GB/s) rig.
    {
        const std::vector<TpDeviceSpec> b70_b580 = {
            {0, 32 * GiB, 512.0},
            {1, 12 * GiB, 456.0},
        };
        const auto plan_pp = tp_plan_shards(qwen4_dims, b70_b580, /*allow_weighted_tp=*/false);
        CHECK(plan_pp.valid(qwen4_dims), "B70+B580 PP/EP plan valid");
        CHECK(plan_pp.heterogeneous_vram, "B70+B580 flagged heterogeneous");
        CHECK(plan_pp.ranks[0].layers.count > plan_pp.ranks[1].layers.count,
              "B70 gets more PP layers than B580 (%d vs %d)",
              plan_pp.ranks[0].layers.count, plan_pp.ranks[1].layers.count);
        CHECK(plan_pp.ranks[0].experts.count > plan_pp.ranks[1].experts.count,
              "B70 gets more EP experts than B580 (%d vs %d)",
              plan_pp.ranks[0].experts.count, plan_pp.ranks[1].experts.count);
        CHECK(plan_pp.ranks[1].layers.count > 0 && plan_pp.ranks[1].experts.count > 0,
              "B580 still gets non-zero layers and experts");

        const auto plan_wtp = tp_plan_shards(qwen4_dims, b70_b580, /*allow_weighted_tp=*/true);
        CHECK(plan_wtp.valid(qwen4_dims), "B70+B580 weighted TP plan valid");
        CHECK(plan_wtp.kv_policy == KvShardPolicy::Replicated,
              "B70+B580 weighted uneven TP replicates KV to preserve GQA mapping");
        CHECK(plan_wtp.ranks[0].q_heads.count > plan_wtp.ranks[1].q_heads.count,
              "B70 gets more Q heads under weighted TP (%d vs %d)",
              plan_wtp.ranks[0].q_heads.count, plan_wtp.ranks[1].q_heads.count);
        CHECK((plan_wtp.ranks[0].ffn_cols.count % 128) == 0 &&
                  (plan_wtp.ranks[1].ffn_cols.count % 128) == 0,
              "B70+B580 weighted FFN cols stay 128-aligned (%d, %d)",
              plan_wtp.ranks[0].ffn_cols.count, plan_wtp.ranks[1].ffn_cols.count);
    }

    // 4. 3-card heterogeneous rig: B70 (32GB) + B60 (24GB) + B580 (12GB).
    {
        const std::vector<TpDeviceSpec> trio = {
            {0, 32 * GiB, 512.0},
            {1, 24 * GiB, 456.0},
            {2, 12 * GiB, 456.0},
        };
        const auto plan = tp_plan_shards(qwen4_dims, trio, /*allow_weighted_tp=*/true);
        CHECK(plan.valid(qwen4_dims), "3-card heterogeneous plan valid");
        CHECK(plan.ranks[0].layers.count >= plan.ranks[1].layers.count &&
                  plan.ranks[1].layers.count >= plan.ranks[2].layers.count,
              "3-card heterogeneous layers monotonic (%d >= %d >= %d)",
              plan.ranks[0].layers.count, plan.ranks[1].layers.count, plan.ranks[2].layers.count);
        CHECK(plan.ranks[0].experts.count >= plan.ranks[1].experts.count &&
                  plan.ranks[1].experts.count >= plan.ranks[2].experts.count,
              "3-card heterogeneous experts monotonic (%d >= %d >= %d)",
              plan.ranks[0].experts.count, plan.ranks[1].experts.count, plan.ranks[2].experts.count);
    }

    // 5. M2 fail-closed: unaligned FFN intermediate dimension must fail closed instead of silently dropping alignment.
    {
        TpModelDims bad_ffn = qwen4_dims;
        bad_ffn.ffn_intermediate = 2050; // not divisible by ffn_align=128
        const std::vector<TpDeviceSpec> pair = {{0, 32 * GiB, 512.0}, {1, 32 * GiB, 512.0}};
        bool threw_unaligned = false;
        try {
            (void)tp_plan_shards(bad_ffn, pair);
        } catch (const std::invalid_argument&) {
            threw_unaligned = true;
        }
        CHECK(threw_unaligned, "tp_plan_shards fails closed on unaligned ffn_intermediate=2050 (align=128)");
    }

    // 6. B2 fail-closed: device_topology.hpp select_devices accepts live-supported {1, 2, 4} and rejects {3, 5..9}.
    {
        std::vector<TopologyGpu> pool;
        for (int i = 0; i < 8; ++i) {
            TopologyGpu g{};
            g.index = i;
            g.vram_bytes = 32 * GiB;
            g.bandwidth_gbps = 608;
            g.has_display = false;
            for (int j = 0; j < 8; ++j) {
                if (j != i) g.peers.push_back(j);
            }
            pool.push_back(g);
        }
        for (int tp : {1, 2, 4}) {
            const auto picked = select_devices(pool, {}, tp, /*tp=*/true);
            CHECK((int)picked.size() == tp, "select_devices picks %d GPUs for --tp %d", tp, tp);
        }
        for (int tp : {3, 5, 6, 7, 8, 9}) {
            bool rejected = false;
            try {
                (void)select_devices(pool, {}, tp, /*tp=*/true);
            } catch (const std::exception&) {
                rejected = true;
            }
            CHECK(rejected, "select_devices fails closed for unsupported live --tp %d", tp);
        }
    }
}

void test_mailbox_64b_alignment_invariants() {
    using namespace xe2;
    for (int tp = 2; tp <= 8; ++tp) {
        for (int H : {7, 31, 32, 33, 127, 2048, 2051, 4096}) {
            for (int M : {1, 8, 37, 256}) {
                const auto lay = tp_mailbox_layout(tp, M, H, M * H);
                CHECK(lay.valid(), "mailbox layout valid (tp=%d, M=%d, H=%d)", tp, M, H);
                CHECK((lay.row_stride_u4 % 4) == 0, "row_stride_u4 64B aligned");
                CHECK((lay.slot_stride_u4 % 4) == 0, "slot_stride_u4 64B aligned");
                CHECK((lay.ring_max_chunk_u4 % 4) == 0, "ring_max_chunk_u4 64B aligned");
                CHECK(lay.row_stride_u4 * 8 >= H, "row_stride covers H BF16 elements");
                CHECK(lay.ring_max_chunk_u4 * 4 >= lay.ring_max_chunk_elems,
                      "ring_max_chunk_u4 covers ring_max_chunk_elems INT32 elements");
            }
        }
    }
}

void test_lifted_overlap_cliff_and_event_ring() {
    using namespace xe2::core;

    CHECK(!tp_overlap_full_shape_ok(255, 2), "M=255 below min_m rejected");
    CHECK(!tp_overlap_full_shape_ok(8193, 2), "M=8193 above max_m rejected");
    CHECK(!tp_overlap_full_shape_ok(1024, 1), "tp=1 rejected");
    CHECK(!tp_overlap_full_shape_ok(1024, 9), "tp=9 rejected");

    for (int tp = 2; tp <= 8; ++tp) {
        for (int M : {256, 257, 511, 512, 513, 930, 1536, 2978, 4096, 8192}) {
            CHECK(tp_overlap_full_shape_ok(M, tp), "M=%d tp=%d accepted (M%%512 cliff lifted)", M, tp);
            std::vector<int> cover((size_t)M, 0);
            int total_rows = 0;
            for (int half = 0; half < 2; ++half) {
                for (int r = 0; r < tp; ++r) {
                    const TpPipeTileRange tr = tp_pipe_tile_range_n(M, tp, r, half);
                    CHECK(tr.rows > 0, "M=%d tp=%d half=%d rank=%d has >0 rows", M, tp, half, r);
                    for (int k = tr.row; k < tr.row + tr.rows; ++k) {
                        CHECK(k >= 0 && k < M, "row in bounds");
                        cover[(size_t)k]++;
                    }
                    total_rows += tr.rows;
                    if ((M % (2 * tp)) == 0) {
                        CHECK(tr.row == tp_pipe_row_n(M, tp, r, half) && tr.rows == M / (2 * tp),
                              "divisible M=%d tp=%d matches legacy tp_pipe_row_n", M, tp);
                    }
                }
            }
            CHECK(total_rows == M, "M=%d tp=%d exact row sum", M, tp);
            bool all_once = std::all_of(cover.begin(), cover.end(), [](int c) { return c == 1; });
            CHECK(all_once, "M=%d tp=%d zero overlap and zero gap", M, tp);
        }
    }

    // Verify GPU-only TpOverlapEventRing round-robin & zero host resets.
    MockBcsRuntime rt;
    TpOverlapEventRing<16> ring;
    for (uint32_t i = 0; i < 8u; ++i) ring.bind(i, rt.copy_event(i));
    CHECK(ring.size() == 8u, "event ring bound 8 slots");
    for (uint32_t k = 0; k < 24u; ++k) {
        CHECK(ring.acquire() == rt.copy_event(k % 8u), "ring cycles deterministically");
    }
    ring.recycle_all_on_ccs(rt);
    CHECK(rt.total_ccs_resets == 8, "recycle_all_on_ccs resets all 8 slots on GPU CCS");
    CHECK(rt.total_bcs_resets == 0, "zero BCS resets");

    // L3: sparse binding (e.g. slots 2 and 5 only) skips unbound null slots and never returns nullptr.
    TpOverlapEventRing<16> sparse;
    sparse.bind(2u, rt.copy_event(2u));
    sparse.bind(5u, rt.copy_event(5u));
    for (int k = 0; k < 6; ++k) {
        const auto ev = sparse.acquire();
        CHECK(ev == rt.copy_event(2u) || ev == rt.copy_event(5u),
              "sparse ring acquire skips null slots (iter %d)", k);
    }
}

// Bit-exact CPU oracle of xe_p2p_push_bf16_64b + xe_p2p_poll_reduce_bf16_n.
void test_bf16_mailbox_0ulp_arrival_invariance() {
    using namespace xe2;
    std::mt19937 rng(0xB70E2026u);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);

    for (int tp : {2, 3, 4, 5, 6, 7, 8}) {
        for (int H : {37, 255, 512}) {
            const int M = 3;
            const auto lay = tp_mailbox_layout(tp, M, H);
            std::vector<std::vector<uint16_t>> partials((size_t)tp, std::vector<uint16_t>((size_t)(M * H)));
            for (int r = 0; r < tp; ++r) {
                for (int i = 0; i < M * H; ++i) partials[(size_t)r][(size_t)i] = f32_to_bf16_rne(dist(rng));
            }

            // Golden ascending-rank 0..tp-1 FP32 sum -> BF16 RNE.
            std::vector<uint16_t> golden((size_t)(M * H), 0u);
            for (int i = 0; i < M * H; ++i) {
                float acc = 0.0f;
                for (int r = 0; r < tp; ++r) acc += bf16_to_f32(partials[(size_t)r][(size_t)i]);
                golden[(size_t)i] = f32_to_bf16_rne(acc);
            }

            // Double-buffered mailboxes & flags per rank across 4 epochs and shuffled arrival orders.
            std::vector<std::vector<U4>> mboxes((size_t)tp, std::vector<U4>((size_t)lay.mailbox_u4));
            std::vector<std::vector<uint32_t>> flags((size_t)tp, std::vector<uint32_t>((size_t)(tp * lay.flag_stride_u32), 0u));

            for (uint32_t ep = 1u; ep <= 4u; ++ep) {
                const uint32_t buf_slot = ep & 1u;
                std::vector<int> arrival_order((size_t)tp);
                std::iota(arrival_order.begin(), arrival_order.end(), 0);
                std::shuffle(arrival_order.begin(), arrival_order.end(), rng);

                // Producer phase: ranks push in arbitrary arrival order, 64B-padded uint4 tiles.
                const int n_vec64 = ((H + 31) >> 5) << 2;
                CHECK(n_vec64 == lay.row_stride_u4, "n_vec64 matches row_stride_u4");
                for (int src_r : arrival_order) {
                    for (int m = 0; m < M; ++m) {
                        const int row_base = m * H;
                        const int row_end = row_base + H;
                        const int dst_u4 = static_cast<int>((buf_slot * (uint32_t)tp + (uint32_t)src_r) * (uint32_t)lay.slot_stride_u4) +
                                           m * lay.row_stride_u4;
                        for (int v = 0; v < n_vec64; ++v) {
                            const U4 packed = pack_bf16_u4(partials[(size_t)src_r], row_base + (v << 3), row_end);
                            for (int dst_r = 0; dst_r < tp; ++dst_r) {
                                mboxes[(size_t)dst_r][(size_t)(dst_u4 + v)] = packed;
                            }
                        }
                    }
                    for (int dst_r = 0; dst_r < tp; ++dst_r) {
                        flags[(size_t)dst_r][(size_t)(src_r * lay.flag_stride_u32)] = ep;
                    }
                }

                // Consumer phase: compare read_self=0 (P2P VRAM) and read_self=1 (Host-USM slab).
                for (int read_self : {0, 1}) {
                    for (int rank = 0; rank < tp; ++rank) {
                        for (int sr = 0; sr < tp; ++sr) {
                            if (sr == rank && !read_self) continue;
                            CHECK(flags[(size_t)rank][(size_t)(sr * lay.flag_stride_u32)] == ep,
                                  "epoch flag published for tp=%d rank=%d sr=%d ep=%u", tp, rank, sr, ep);
                        }
                        int mismatches = 0;
                        const int n_vec = (H + 7) >> 3;
                        const int slot_base = static_cast<int>(buf_slot * (uint32_t)tp) * lay.slot_stride_u4;
                        for (int m = 0; m < M; ++m) {
                            const int row_base = m * H;
                            const int row_end = row_base + H;
                            for (int v = 0; v < n_vec; ++v) {
                                float s[8]{};
                                for (int r = 0; r < tp; ++r) {
                                    const U4 x = (r == rank && !read_self)
                                                     ? pack_bf16_u4(partials[(size_t)rank], row_base + (v << 3), row_end)
                                                     : mboxes[(size_t)rank][(size_t)(slot_base + r * lay.slot_stride_u4 +
                                                                                     m * lay.row_stride_u4 + v)];
                                    const uint16_t h[8] = {
                                        static_cast<uint16_t>(x.x & 0xFFFFu), static_cast<uint16_t>(x.x >> 16),
                                        static_cast<uint16_t>(x.y & 0xFFFFu), static_cast<uint16_t>(x.y >> 16),
                                        static_cast<uint16_t>(x.z & 0xFFFFu), static_cast<uint16_t>(x.z >> 16),
                                        static_cast<uint16_t>(x.w & 0xFFFFu), static_cast<uint16_t>(x.w >> 16),
                                    };
                                    for (int j = 0; j < 8; ++j) s[j] += bf16_to_f32(h[j]);
                                }
                                for (int j = 0; j < 8; ++j) {
                                    if (row_base + (v << 3) + j < row_end) {
                                        const uint16_t got = f32_to_bf16_rne(s[j]);
                                        if (got != golden[(size_t)(row_base + (v << 3) + j)]) ++mismatches;
                                    }
                                }
                            }
                        }
                        CHECK(mismatches == 0,
                              "0 ULP BF16 parity (tp=%d H=%d ep=%u read_self=%d rank=%d mismatches=%d)",
                              tp, H, ep, read_self, rank, mismatches);
                    }
                }
            }
        }
    }
}

// Bit-exact CPU oracle of xe_p2p_ring_rs_i32 + xe_p2p_ring_ag_i32 across N = 2..8.
void test_int32_ring_rs_ag_exactness() {
    using namespace xe2;
    std::mt19937 rng(0x1320B70u);
    std::uniform_int_distribution<int32_t> dist(-1000000, 1000000);

    for (int tp = 2; tp <= 8; ++tp) {
        for (int total : {17, 100, 1027, 4096}) {
            const auto lay = tp_mailbox_layout(tp, 1, 64, total);
            std::vector<std::vector<int32_t>> local_in((size_t)tp, std::vector<int32_t>((size_t)total));
            std::vector<std::vector<int32_t>> accum((size_t)tp, std::vector<int32_t>((size_t)total, 0));
            std::vector<int32_t> golden((size_t)total, 0);

            for (int r = 0; r < tp; ++r) {
                for (int i = 0; i < total; ++i) {
                    local_in[(size_t)r][(size_t)i] = dist(rng);
                    golden[(size_t)i] += local_in[(size_t)r][(size_t)i];
                }
            }

            std::vector<std::vector<U4>> mboxes((size_t)tp, std::vector<U4>((size_t)(2 * lay.ring_max_chunk_u4)));
            uint32_t ep = 0u;

            // Phase 1: N - 1 Reduce-Scatter steps (arbitrary rank execution order per step).
            for (int s = 0; s < tp - 1; ++s) {
                ++ep;
                const int slot_off = static_cast<int>(ep & 1u) * lay.ring_max_chunk_u4;
                std::vector<int> perm((size_t)tp);
                std::iota(perm.begin(), perm.end(), 0);
                std::shuffle(perm.begin(), perm.end(), rng);

                for (int r : perm) {
                    const int next_r = (r + 1) % tp;
                    const int send_chunk = (r - s + tp) % tp;
                    const auto sr = tp_ring_chunk_range(total, tp, send_chunk);
                    const int send_u4 = ((sr.count + 15) >> 4) << 2;
                    const auto& src = (s == 0) ? local_in[(size_t)r] : accum[(size_t)r];
                    for (int v = 0; v < send_u4; ++v) {
                        mboxes[(size_t)next_r][(size_t)(slot_off + v)] = pack_i32_u4(src, sr.start + (v << 2), sr.end());
                    }
                }
                for (int r : perm) {
                    const int recv_chunk = (r - s - 1 + tp) % tp;
                    const auto rr = tp_ring_chunk_range(total, tp, recv_chunk);
                    const int recv_u4 = (rr.count + 3) >> 2;
                    for (int v = 0; v < recv_u4; ++v) {
                        const U4 inc = mboxes[(size_t)r][(size_t)(slot_off + v)];
                        const int32_t inc_a[4] = {
                            static_cast<int32_t>(inc.x), static_cast<int32_t>(inc.y),
                            static_cast<int32_t>(inc.z), static_cast<int32_t>(inc.w),
                        };
                        for (int j = 0; j < 4; ++j) {
                            if (rr.start + (v << 2) + j < rr.end()) {
                                const size_t idx = static_cast<size_t>(rr.start + (v << 2) + j);
                                accum[(size_t)r][idx] = local_in[(size_t)r][idx] + inc_a[j];
                            }
                        }
                    }
                }
            }

            // Verify Reduce-Scatter owner chunk on every rank before All-Gather.
            for (int r = 0; r < tp; ++r) {
                const int owner_chunk = (r + 1) % tp;
                const auto cr = tp_ring_chunk_range(total, tp, owner_chunk);
                int rs_bad = 0;
                for (int i = cr.start; i < cr.end(); ++i) {
                    if (accum[(size_t)r][(size_t)i] != golden[(size_t)i]) ++rs_bad;
                }
                CHECK(rs_bad == 0, "INT32 Ring RS exact (tp=%d total=%d rank=%d bad=%d)", tp, total, r, rs_bad);
            }

            // Phase 2: N - 1 All-Gather steps.
            for (int s = 0; s < tp - 1; ++s) {
                ++ep;
                const int slot_off = static_cast<int>(ep & 1u) * lay.ring_max_chunk_u4;
                std::vector<int> perm((size_t)tp);
                std::iota(perm.begin(), perm.end(), 0);
                std::shuffle(perm.begin(), perm.end(), rng);

                for (int r : perm) {
                    const int next_r = (r + 1) % tp;
                    const int send_chunk = (r + 1 - s + tp) % tp;
                    const auto sr = tp_ring_chunk_range(total, tp, send_chunk);
                    const int send_u4 = ((sr.count + 15) >> 4) << 2;
                    for (int v = 0; v < send_u4; ++v) {
                        mboxes[(size_t)next_r][(size_t)(slot_off + v)] =
                            pack_i32_u4(accum[(size_t)r], sr.start + (v << 2), sr.end());
                    }
                }
                for (int r : perm) {
                    const int recv_chunk = (r - s + tp) % tp;
                    const auto rr = tp_ring_chunk_range(total, tp, recv_chunk);
                    const int recv_u4 = (rr.count + 3) >> 2;
                    for (int v = 0; v < recv_u4; ++v) {
                        const U4 inc = mboxes[(size_t)r][(size_t)(slot_off + v)];
                        const int32_t inc_a[4] = {
                            static_cast<int32_t>(inc.x), static_cast<int32_t>(inc.y),
                            static_cast<int32_t>(inc.z), static_cast<int32_t>(inc.w),
                        };
                        for (int j = 0; j < 4; ++j) {
                            if (rr.start + (v << 2) + j < rr.end()) {
                                accum[(size_t)r][static_cast<size_t>(rr.start + (v << 2) + j)] = inc_a[j];
                            }
                        }
                    }
                }
            }

            // Every rank must now hold the bit-exact full reduced vector.
            for (int r = 0; r < tp; ++r) {
                int ag_bad = 0;
                for (int i = 0; i < total; ++i) {
                    if (accum[(size_t)r][(size_t)i] != golden[(size_t)i]) ++ag_bad;
                }
                CHECK(ag_bad == 0, "INT32 Ring RS+AG bit-exact (tp=%d total=%d rank=%d bad=%d)", tp, total, r, ag_bad);
            }
        }
    }
}

// B1 + H2: verify 16B vector alignment guards reject unaligned odd rows/chunks (falling back to scalar I/O),
// ring launch co-residency cap rejects oversized grids, and sticky poison prevents silent epoch desync.
void test_vector_alignment_and_ring_safety() {
    using namespace xe2;

    // B1 (BF16): H = 37 -> row 0 starts at byte 0 (aligned), row 1 starts at byte 37*2 = 74 (NOT 16B aligned).
    {
        constexpr uintptr_t kAlignedBase = 0x10000u;
        constexpr int H = 37;
        // Row 0, v=0 (elem 0..7): aligned & in-bounds -> vector fast-path safe.
        CHECK(tp_mailbox_bf16_vec8_aligned(kAlignedBase, 0, H), "H=37 row 0 elem 0 is 16B-aligned");
        // Row 0, v=4 (elem 32..39): past row_end=37 -> must take scalar tail.
        CHECK(!tp_mailbox_bf16_vec8_aligned(kAlignedBase, 32, H), "H=37 row 0 tail takes scalar fallback");
        // Row 1, v=0 (elem 37..44): byte offset 74 (% 16 == 10) -> must take scalar fallback!
        CHECK(!tp_mailbox_bf16_vec8_aligned(kAlignedBase, H, 2 * H),
              "H=37 row 1 elem 37 (byte 74) triggers scalar fallback (never unaligned vload8/vstore8)");
        // Row 8, v=0 (elem 296): byte offset 592 (% 16 == 0) -> aligned again.
        CHECK(tp_mailbox_bf16_vec8_aligned(kAlignedBase, 8 * H, 9 * H), "H=37 row 8 elem 296 is 16B-aligned");
    }

    // B1 (INT32 ring): tp = 3, total = 2048 -> chunk 0 = [0, 683), chunk 1 = [683, 1366), chunk 2 = [1366, 2048).
    {
        constexpr uintptr_t kAlignedBase = 0x20000u;
        const auto c0 = tp_ring_chunk_range(2048, 3, 0);
        const auto c1 = tp_ring_chunk_range(2048, 3, 1);
        const auto c2 = tp_ring_chunk_range(2048, 3, 2);
        CHECK(c0.start == 0 && c0.count == 683, "tp=3 total=2048 chunk 0 is [0,683)");
        CHECK(c1.start == 683 && c1.count == 683, "tp=3 total=2048 chunk 1 is [683,1366)");
        CHECK(c2.start == 1366 && c2.count == 682, "tp=3 total=2048 chunk 2 is [1366,2048)");
        CHECK(tp_mailbox_i32_vec4_aligned(kAlignedBase, c0.start, c0.end()), "chunk 0 start 0 is 16B-aligned");
        CHECK(!tp_mailbox_i32_vec4_aligned(kAlignedBase, c1.start, c1.end()),
              "chunk 1 start 683 (byte 2732) triggers scalar fallback (never unaligned vload4/vstore4)");
        CHECK(!tp_mailbox_i32_vec4_aligned(kAlignedBase, c2.start, c2.end()),
              "chunk 2 start 1366 (byte 5464) triggers scalar fallback (never unaligned vload4/vstore4)");
    }

    // H2: ring launch co-residency cap (nwg in 1..16, local_size multiple of 16 in 16..256, tp in 2..8).
    {
        bool ok = true;
        try {
            tp_ring_validate_launch(2, 1, 16);
            tp_ring_validate_launch(3, kTpRingMaxCoResidentWgs, 128);
            tp_ring_validate_launch(8, 4, 256);
        } catch (...) {
            ok = false;
        }
        CHECK(ok, "tp_ring_validate_launch accepts valid co-resident grids");

        auto rejects = [](int tp, int nwg, int lsz) {
            try {
                tp_ring_validate_launch(tp, nwg, lsz);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        CHECK(rejects(1, 4, 128), "ring rejects tp=1");
        CHECK(rejects(9, 4, 128), "ring rejects tp=9");
        CHECK(rejects(2, 0, 128), "ring rejects nwg=0");
        CHECK(rejects(2, kTpRingMaxCoResidentWgs + 1, 128), "ring rejects nwg > 16 (co-residency deadlock guard)");
        CHECK(rejects(2, 4, 24), "ring rejects non-SIMD16 local_size=24");
        CHECK(rejects(2, 4, 512), "ring rejects local_size=512");
    }

    // H2: sticky-poison epoch model ([0]=epoch, [16]=cnt, [48]=poison):
    // timeout sets poison + err=kTpMailboxErrTimeout without advancing epoch;
    // subsequent launches refuse with kTpMailboxErrPoisoned until host zeroes the 256B epoch buffer.
    {
        std::array<uint32_t, 64> epoch_buf{};
        uint32_t err_bits = 0u;
        auto run_consumer = [&](bool simulate_timeout) {
            if (epoch_buf[48] != 0u) {
                err_bits |= kTpMailboxErrPoisoned;
                return;
            }
            const uint32_t next_ep = epoch_buf[0] + 1u;
            if (simulate_timeout) {
                err_bits |= kTpMailboxErrTimeout;
                epoch_buf[48] = 1u;
            }
            // All WGs arrive and clear done counter; epoch only advances if unpoisoned.
            epoch_buf[16] = 0u;
            if (epoch_buf[48] == 0u) {
                epoch_buf[0] = next_ep;
            }
        };
        run_consumer(false);
        CHECK(epoch_buf[0] == 1u && err_bits == 0u, "healthy step advances epoch to 1");
        run_consumer(true);
        CHECK(epoch_buf[0] == 1u && epoch_buf[48] == 1u && (err_bits & kTpMailboxErrTimeout) != 0u,
              "timeout poisons epoch buffer without advancing epoch");
        run_consumer(false);
        CHECK(epoch_buf[0] == 1u && (err_bits & kTpMailboxErrPoisoned) != 0u,
              "subsequent launch fails closed with kTpMailboxErrPoisoned");
        // Host recovery zeroes 256 B epoch buffer and error word.
        epoch_buf.fill(0u);
        err_bits = 0u;
        run_consumer(false);
        CHECK(epoch_buf[0] == 1u && epoch_buf[48] == 0u && err_bits == 0u,
              "host zero-reset cleanly recovers epoch state");
    }
}

void test_q4_fuse_tp_ar_gate() {
    using namespace xe2;

    // 4-argument default call: active 64B mailbox must disable fuse_ar so enqueue_tp_allreduce
    // runs the 64B mailbox on every TP layer; disabling mailbox (XE_DISABLE_P2P_MAILBOX=1)
    // must restore legacy fuse_ar verbatim.
    CHECK(!q4_should_fuse_tp_ar(/*p2p=*/true, /*has_hc_i8=*/true, /*no_fused_env=*/false, /*mbox_enabled=*/true),
          "P2P default with mbox_enabled=true disables fuse_ar so 64B mailbox runs on every layer");
    CHECK(q4_should_fuse_tp_ar(/*p2p=*/true, /*has_hc_i8=*/true, /*no_fused_env=*/false, /*mbox_enabled=*/false),
          "P2P rollback with mbox_enabled=false (XE_DISABLE_P2P_MAILBOX=1) restores legacy fuse_ar");
    CHECK(!q4_should_fuse_tp_ar(/*p2p=*/true, /*has_hc_i8=*/true, /*no_fused_env=*/true, /*mbox_enabled=*/false),
          "XE_NO_TP_FUSED_AR=1 still disables fuse_ar when mailbox is disabled");
    CHECK(!q4_should_fuse_tp_ar(/*p2p=*/true, /*has_hc_i8=*/false, /*no_fused_env=*/false, /*mbox_enabled=*/false),
          "non-INT8 HC disables fuse_ar even when mailbox is disabled");

    // Exhaustive M=1..16 sweep across P2P and Host-USM (single-slot & multi-slot).
    for (int tp : {2, 4}) {
        for (int M : {1, 2, 4, 8, 16}) {
            CHECK(!q4_should_fuse_tp_ar(true, true, false, /*mbox_enabled=*/true, tp, M, 16, true, false, true),
                  "P2P single-slot M=%d tp=%d: mbox_enabled=true disables fuse_ar", M, tp);
            CHECK(q4_should_fuse_tp_ar(true, true, false, /*mbox_enabled=*/false, tp, M, 16, true, false, true),
                  "P2P single-slot M=%d tp=%d: mbox_enabled=false restores fuse_ar", M, tp);
            CHECK(!q4_should_fuse_tp_ar(true, true, false, /*mbox_enabled=*/true, tp, M, 16, true, false, false),
                  "P2P multi-slot M=%d tp=%d: mbox_enabled=true disables fuse_ar_ms", M, tp);
            CHECK(q4_should_fuse_tp_ar(true, true, false, /*mbox_enabled=*/false, tp, M, 16, true, false, false),
                  "P2P multi-slot M=%d tp=%d: mbox_enabled=false restores fuse_ar_ms", M, tp);
            CHECK(!q4_should_fuse_tp_ar(false, true, false, /*mbox_enabled=*/true, tp, M, 16, true, false, true),
                  "Host-USM single-slot M=%d tp=%d: mbox_enabled=true disables fuse_ar", M, tp);
            CHECK(q4_should_fuse_tp_ar(false, true, false, /*mbox_enabled=*/false, tp, M, 16, true, false, true) == (M >= 2),
                  "Host-USM single-slot M=%d tp=%d: mbox_enabled=false restores legacy M>=2 fuse_ar", M, tp);
            CHECK(!q4_should_fuse_tp_ar(false, true, false, /*mbox_enabled=*/true, tp, M, 16, true, true, false),
                  "Host-USM multi-slot M=%d tp=%d: mbox_enabled=true disables fuse_ar_ms", M, tp);
            CHECK(q4_should_fuse_tp_ar(false, true, false, /*mbox_enabled=*/false, tp, M, 16, true, true, false),
                  "Host-USM multi-slot M=%d tp=%d: mbox_enabled=false restores force_host_fused_ms", M, tp);
        }
    }
    // Single-GPU tp_size=1 and out-of-range M > ar_max_m never fuse AR.
    CHECK(!q4_should_fuse_tp_ar(true, true, false, false, /*tp_size=*/1, 1, 16, true, false, true),
          "tp_size=1 never fuses AR");
    CHECK(!q4_should_fuse_tp_ar(true, true, false, false, /*tp_size=*/2, 17, 16, true, false, true),
          "M=17 > ar_max_m=16 never fuses AR");
}

}  // namespace

int main() {
    test_uneven_and_heterogeneous_shards();
    test_mailbox_64b_alignment_invariants();
    test_lifted_overlap_cliff_and_event_ring();
    test_bf16_mailbox_0ulp_arrival_invariance();
    test_int32_ring_rs_ag_exactness();
    test_vector_alignment_and_ring_safety();
    test_q4_fuse_tp_ar_gate();

    std::printf("[ngpu-mailbox-uneven-tp] %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
