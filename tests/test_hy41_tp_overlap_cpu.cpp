// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure CPU unit tests for Hy4.1 Phase-2 xe-core BCS/CCS overlapped TP prefill + INT8 g128 collectives:
//  1. Environment flag parsing (default ON INT8, XE_NO_HY41_TP_OVERLAP=1, XE_HY41_TP_BF16=1).
//  2. Micro-chunk slice planner invariants across M = 16..4096 (nr >= 32, contiguous byte_off, 2-stage split, capacity cap).
//  3. g128 FP16-scale INT8 pack / unpack+add math (64B-aligned row stride, zero/overflow NaN safety, N=2/4/8 SQNR).
//  4. Full multi-threaded Hy41TpComm N=2, 3, 4, 8 execution with a XeTpBcsRuntimeLike mock runtime:
//     - BCS/CCS overlapped INT8 (default) & bit-exact BF16 (XE_HY41_TP_BF16=1, ndiff=0).
//     - Rollback (XE_NO_HY41_TP_OVERLAP=1) returning false and executing exact blocking BF16 path.
//     - Medium-M (M=64) BCS handoff + !p2p_ staged INT8/BF16 + clean free_rank_l0 accounting.

#include "hy41_tp.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace xe2;

namespace {

enum class MockKernelId : uintptr_t {
    ArP2pBf16 = 1,
    BarrierPeer = 2,
    AddBf16 = 3,
    PackI8G128 = 4,
    UnpackAddI8G128 = 5,
};

struct MockKernelHandle {
    MockKernelId id;
};

static MockKernelHandle kMockArP2p{MockKernelId::ArP2pBf16};
static MockKernelHandle kMockBarrier{MockKernelId::BarrierPeer};
static MockKernelHandle kMockAddBf16{MockKernelId::AddBf16};
static MockKernelHandle kMockPackI8{MockKernelId::PackI8G128};
static MockKernelHandle kMockUnpackI8{MockKernelId::UnpackAddI8G128};

struct MockBcsL0 {
    struct DmaUnwindGuard {
        explicit DmaUnwindGuard(MockBcsL0&) {}
    };

    Hy41TpComm* comm = nullptr;
    bool bcs_enabled = true;
    uint32_t event_count = 0;
    std::vector<uint8_t> event_tokens;

    std::atomic<int> alloc_dev_cnt{0};
    std::atomic<int> free_dev_cnt{0};
    std::atomic<int> alloc_host_cnt{0};
    std::atomic<int> free_host_cnt{0};
    std::atomic<int> bcs_copy_cnt{0};
    std::atomic<int> ccs_signal_cnt{0};
    std::atomic<int> bcs_wait_cnt{0};
    std::atomic<int> ccs_wait_cnt{0};
    std::atomic<int> d2d_cnt{0};
    std::atomic<int> pack_launches{0};
    std::atomic<int> unpack_launches{0};
    std::atomic<int> add_launches{0};
    std::atomic<int> barrier_launches{0};

    bool init_copy_engine(uint32_t n_events) {
        if (!bcs_enabled) return false;
        if (n_events > event_count) {
            event_count = n_events;
            event_tokens.resize(n_events);
            for (uint32_t i = 0; i < n_events; ++i) event_tokens[i] = static_cast<uint8_t>(i & 0xFFu);
        }
        return true;
    }

    bool has_copy_engine() const noexcept { return bcs_enabled && event_count > 0; }
    core::XeEventHandle copy_event(uint32_t idx) const {
        assert(idx < event_count);
        return reinterpret_cast<core::XeEventHandle>(const_cast<uint8_t*>(&event_tokens[idx]));
    }
    void ccs_barrier_signal(core::XeEventHandle ev) {
        assert(ev != nullptr);
        ccs_signal_cnt.fetch_add(1, std::memory_order_relaxed);
    }
    void bcs_wait(core::XeEventHandle ev) {
        assert(ev != nullptr);
        bcs_wait_cnt.fetch_add(1, std::memory_order_relaxed);
    }
    void bcs_reset_event(core::XeEventHandle ev) { assert(ev != nullptr); }
    void ccs_wait(core::XeEventHandle ev) {
        assert(ev != nullptr);
        ccs_wait_cnt.fetch_add(1, std::memory_order_relaxed);
    }
    void ccs_wait_many(const core::XeEventHandle* evs, uint32_t cnt) {
        for (uint32_t i = 0; i < cnt; ++i) assert(evs[i] != nullptr);
        ccs_wait_cnt.fetch_add(static_cast<int>(cnt), std::memory_order_relaxed);
    }
    void ccs_reset_event(core::XeEventHandle ev) { assert(ev != nullptr); }
    void copy_bcs(void* dst, const void* src, size_t bytes, core::XeEventHandle /*sig*/,
                  uint32_t /*wait_cnt*/, const core::XeEventHandle* /*waits*/) {
        assert(dst != nullptr && src != nullptr);
        std::memcpy(dst, src, bytes);
        bcs_copy_cnt.fetch_add(1, std::memory_order_relaxed);
    }
    void barrier() {}
    void sync() {}

    void* alloc_device_peer(size_t bytes, size_t /*align*/ = 64) {
        alloc_dev_cnt.fetch_add(1, std::memory_order_relaxed);
        return std::calloc(1, std::max<size_t>(bytes, 1));
    }
    void* alloc_device(size_t bytes, size_t align = 64) { return alloc_device_peer(bytes, align); }
    void free_device(void* p) {
        if (p) {
            free_dev_cnt.fetch_add(1, std::memory_order_relaxed);
            std::free(p);
        }
    }
    void* alloc_host(size_t bytes) {
        alloc_host_cnt.fetch_add(1, std::memory_order_relaxed);
        return std::calloc(1, std::max<size_t>(bytes, 1));
    }
    void free_host(void* p) {
        if (p) {
            free_host_cnt.fetch_add(1, std::memory_order_relaxed);
            std::free(p);
        }
    }
    void memset_zero(void* p, size_t bytes) { std::memset(p, 0, bytes); }
    void h2d(void* dst, const void* src, size_t bytes) { std::memcpy(dst, src, bytes); }
    void d2h(void* dst, const void* src, size_t bytes) { std::memcpy(dst, src, bytes); }
    void d2d(void* dst, const void* src, size_t bytes) {
        std::memcpy(dst, src, bytes);
        d2d_cnt.fetch_add(1, std::memory_order_relaxed);
    }

    // Kernel launch overloads matching Hy41TpComm exact ABI
    void launch(MockKernelHandle* k, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                void* /*peer_flags*/, void* /*sync*/, int /*rank*/) {
        assert(k && k->id == MockKernelId::BarrierPeer);
        barrier_launches.fetch_add(1, std::memory_order_relaxed);
        assert(comm != nullptr);
        comm->host_barrier();
    }

    void launch(MockKernelHandle* k, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                const void* p0, const void* p1, int nr, int H) {
        assert(k != nullptr);
        if (k->id == MockKernelId::PackI8G128) {
            pack_launches.fetch_add(1, std::memory_order_relaxed);
            hy41_tp_pack_i8_g128_cpu(static_cast<const uint16_t*>(p0),
                                     const_cast<uint8_t*>(static_cast<const uint8_t*>(p1)), nr, H);
        } else if (k->id == MockKernelId::UnpackAddI8G128) {
            unpack_launches.fetch_add(1, std::memory_order_relaxed);
            hy41_tp_unpack_add_i8_g128_cpu(const_cast<uint16_t*>(static_cast<const uint16_t*>(p0)),
                                           static_cast<const uint8_t*>(p1), nr, H);
        } else {
            assert(false && "unexpected 4-arg kernel id");
        }
    }

    void launch(MockKernelHandle* k, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                void* a, const void* b, void* out, int elems) {
        assert(k && k->id == MockKernelId::AddBf16);
        add_launches.fetch_add(1, std::memory_order_relaxed);
        auto* pa = static_cast<const uint16_t*>(a);
        auto* pb = static_cast<const uint16_t*>(b);
        auto* po = static_cast<uint16_t*>(out);
        for (int i = 0; i < elems; ++i) {
            po[i] = hy41_f32_to_bf16(hy41_bf16_to_f32(pa[i]) + hy41_bf16_to_f32(pb[i]));
        }
    }

    void launch(MockKernelHandle* k, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                void* /*local*/, void* /*peer_bufs*/, void* /*peer_flags*/, void* /*sync*/,
                int /*rank*/, int /*M*/, int /*H*/, int /*slot_stride*/) {
        assert(k && k->id == MockKernelId::ArP2pBf16);
    }
};

static_assert(xe2::core::XeTpBcsRuntimeLike<MockBcsL0>,
              "MockBcsL0 must satisfy xe2::core::XeTpBcsRuntimeLike");

static float compute_sqnr_db(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& test) {
    assert(ref.size() == test.size());
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(hy41_bf16_to_f32(ref[i]));
        const double t = static_cast<double>(hy41_bf16_to_f32(test[i]));
        assert(std::isfinite(t));
        sig += r * r;
        const double d = r - t;
        err += d * d;
    }
    if (err == 0.0) return 120.0f;
    return static_cast<float>(10.0 * std::log10(sig / err));
}

static void test_env_config_parsing() {
    {
        const auto c = hy41_tp_prefill_config_from_env(nullptr, nullptr);
        assert(c.overlap_enabled);
        assert(c.dtype == core::TpCollectiveDtype::Int8);
        assert(c.min_overlap_rows == kHy41TpOverlapMinRows);
    }
    {
        const auto c = hy41_tp_prefill_config_from_env("0", "0");
        assert(c.overlap_enabled);
        assert(c.dtype == core::TpCollectiveDtype::Int8);
    }
    {
        const auto c = hy41_tp_prefill_config_from_env("", "");
        assert(c.overlap_enabled);
        assert(c.dtype == core::TpCollectiveDtype::Int8);
    }
    {
        const auto c = hy41_tp_prefill_config_from_env("1", nullptr);
        assert(!c.overlap_enabled);
        assert(c.dtype == core::TpCollectiveDtype::Int8);
    }
    {
        const auto c = hy41_tp_prefill_config_from_env(nullptr, "1");
        assert(c.overlap_enabled);
        assert(c.dtype == core::TpCollectiveDtype::Bf16);
    }
    {
        const auto c = hy41_tp_prefill_config_from_env("1", "1");
        assert(!c.overlap_enabled);
        assert(c.dtype == core::TpCollectiveDtype::Bf16);
    }
    std::printf("[PASS] test_env_config_parsing\n");
}

static void test_slice_planner() {
    const int H = 3072;
    const size_t max_bf16 = static_cast<size_t>(4096) * H * sizeof(uint16_t);
    const size_t max_i8 = core::tp_int8_g128_fp16_slice_bytes(4096, H);
    assert(core::tp_int8_g128_fp16_row_stride(H) == 3136u);
    assert(max_i8 < max_bf16 * 52u / 100u); // ~51% of BF16 wire bytes

    core::TpSliceRec recs[kHy41TpBcsMaxSlices]{};
    int n_slices = 0;
    size_t total_packed = 0;

    // Below min threshold fails closed.
    for (int m : {0, 1, 16, 64, 127}) {
        assert(!hy41_tp_plan_prefill_slices(m, H, core::TpCollectiveDtype::Int8, max_i8,
                                            recs, (int)kHy41TpBcsMaxSlices, n_slices, total_packed));
        assert(!hy41_tp_plan_prefill_slices(m, H, core::TpCollectiveDtype::Bf16, max_bf16,
                                            recs, (int)kHy41TpBcsMaxSlices, n_slices, total_packed));
    }

    // Valid prefill sizes across Int8 and Bf16.
    const int ms[] = {128, 129, 192, 256, 257, 384, 512, 768, 1024, 1025, 2048, 4096};
    for (int m : ms) {
        for (auto dt : {core::TpCollectiveDtype::Int8, core::TpCollectiveDtype::Bf16}) {
            const size_t cap = (dt == core::TpCollectiveDtype::Int8) ? max_i8 : max_bf16;
            const bool ok = hy41_tp_plan_prefill_slices(
                m, H, dt, cap, recs, (int)kHy41TpBcsMaxSlices, n_slices, total_packed);
            assert(ok);
            assert(n_slices >= 2 && n_slices <= (int)kHy41TpBcsMaxSlices);
            int sum = 0;
            for (int i = 0; i < n_slices; ++i) {
                assert(recs[i].r0 == sum);
                assert(recs[i].nr >= 32);
                assert(recs[i].byte_off == hy41_tp_slice_wire_bytes(recs[i].r0, H, dt));
                sum += recs[i].nr;
            }
            assert(sum == m);
            assert(total_packed == hy41_tp_slice_wire_bytes(m, H, dt));
            assert(total_packed <= cap);

            auto pack_fn = [H, dt](int nr) noexcept { return hy41_tp_slice_wire_bytes(nr, H, dt); };
            const auto sp = core::tp_bcs_plan_split_unpack(recs, n_slices, pack_fn);
            assert(sp.contiguous_pack);
            if (n_slices >= 3) {
                assert(sp.split_si == n_slices - 3);
                assert(sp.early_rows > 0 && sp.early_rows < m);
            } else {
                assert(sp.split_si == -1);
            }
        }
    }

    // Capacity overflow fails closed.
    assert(!hy41_tp_plan_prefill_slices(512, H, core::TpCollectiveDtype::Int8,
                                        core::tp_int8_g128_fp16_slice_bytes(511, H),
                                        recs, (int)kHy41TpBcsMaxSlices, n_slices, total_packed));
    // Indivisible H % 128 != 0 fails Int8 cleanly but succeeds for Bf16.
    assert(!hy41_tp_plan_prefill_slices(256, 3008, core::TpCollectiveDtype::Int8,
                                        1024u * 1024u * 16u,
                                        recs, (int)kHy41TpBcsMaxSlices, n_slices, total_packed));
    assert(hy41_tp_plan_prefill_slices(256, 3008, core::TpCollectiveDtype::Bf16,
                                       static_cast<size_t>(256) * 3008u * 2u,
                                       recs, (int)kHy41TpBcsMaxSlices, n_slices, total_packed));
    std::printf("[PASS] test_slice_planner\n");
}

static void test_int8_g128_math_and_edge_cases() {
    // IEEE-754 FP16 round-trip sanity
    assert(hy41_f16_to_f32(hy41_f32_to_f16(0.0f)) == 0.0f);
    assert(std::fabs(hy41_f16_to_f32(hy41_f32_to_f16(1.0f)) - 1.0f) < 1e-6f);
    assert(std::fabs(hy41_f16_to_f32(hy41_f32_to_f16(0.015625f)) - 0.015625f) < 1e-6f);
    assert(hy41_f16_to_f32(hy41_f32_to_f16(65504.0f)) == 65504.0f);
    assert(std::isinf(hy41_f16_to_f32(hy41_f32_to_f16(1e9f))));
    assert(std::isfinite(hy41_f16_to_f32(hy41_f32_to_f16(1e-7f))));

    const int M = 8, H = 3072;
    const size_t row_stride = core::tp_int8_g128_fp16_row_stride(H);
    assert(row_stride == 3136u);

    // Edge cases: row 0 = all zeros, row 1 = huge values (> 65504 * 127), rows 2..7 = mixed dynamic range.
    std::vector<uint16_t> a((size_t)M * H, 0), b((size_t)M * H, 0);
    for (int c = 0; c < H; ++c) {
        a[c] = hy41_f32_to_bf16(0.0f);
        b[c] = hy41_f32_to_bf16(0.0f);
        a[H + c] = hy41_f32_to_bf16((c & 1) ? 1.0e8f : -1.0e8f);
        b[H + c] = hy41_f32_to_bf16((c & 1) ? 1.0e4f : -1.0e4f);
    }
    for (int r = 2; r < M; ++r) {
        for (int c = 0; c < H; ++c) {
            const float g_scale = (c % 256 < 128) ? 0.05f : 3.5f;
            const float va = g_scale * std::sin(0.013f * (float)(r * 73 + c));
            const float vb = g_scale * std::cos(0.017f * (float)(r * 41 + c));
            a[(size_t)r * H + c] = hy41_f32_to_bf16(va);
            b[(size_t)r * H + c] = hy41_f32_to_bf16(vb);
        }
    }

    std::vector<uint8_t> packed((size_t)M * row_stride, 0xCC);
    hy41_tp_pack_i8_g128_cpu(b.data(), packed.data(), M, H);

    // Row 0 zero check: no NaN/Inf
    std::vector<uint16_t> out = a;
    hy41_tp_unpack_add_i8_g128_cpu(out.data(), packed.data(), M, H);
    for (int c = 0; c < H; ++c) {
        assert(hy41_bf16_to_f32(out[c]) == 0.0f);
        assert(std::isfinite(hy41_bf16_to_f32(out[H + c])));
    }

    // Compare rows 2..7 against exact BF16 sum
    std::vector<uint16_t> ref_slice, out_slice;
    for (int r = 2; r < M; ++r) {
        for (int c = 0; c < H; ++c) {
            const size_t idx = (size_t)r * H + c;
            ref_slice.push_back(hy41_f32_to_bf16(hy41_bf16_to_f32(a[idx]) + hy41_bf16_to_f32(b[idx])));
            out_slice.push_back(out[idx]);
        }
    }
    const float sqnr = compute_sqnr_db(ref_slice, out_slice);
    assert(sqnr > 42.0f);
    std::printf("[PASS] test_int8_g128_math_and_edge_cases (SQNR=%.2f dB)\n", sqnr);
}

static void run_multirank_overlap_case(int tp_size, int M, int H, bool p2p, bool bcs,
                                       const Hy41TpPrefillConfig& cfg, bool expect_overlap) {
    Hy41TpComm comm(p2p, 10u, 50u, tp_size);
    std::vector<std::unique_ptr<MockBcsL0>> rts((size_t)tp_size);
    std::vector<Hy41TpComm::RankState> states((size_t)tp_size);

    for (int r = 0; r < tp_size; ++r) {
        rts[r] = std::make_unique<MockBcsL0>();
        rts[r]->comm = &comm;
        rts[r]->bcs_enabled = bcs;
        // Pre-populate kernel handles as Hy41Engine::load_kernels does before init_rank_l0
        states[r].k_pack_i8_g128_ = &kMockPackI8;
        states[r].k_unpack_add_i8_g128_ = &kMockUnpackI8;
        comm.init_rank_l0(*rts[r], r, std::max(M, 512), H, states[r]);
        assert(states[r].k_pack_i8_g128_ == &kMockPackI8);
        assert(states[r].k_unpack_add_i8_g128_ == &kMockUnpackI8);
        if (p2p && bcs) {
            assert(states[r].bcs_ready);
            assert(rts[r]->event_count >= kHy41TpBcsMinEvents);
        }
    }
    for (int r = 0; r < tp_size; ++r) {
        comm.link_rank_l0(*rts[r], r, states[r]);
    }

    // Prepare deterministic per-rank input tensors (small exact values for BF16 bit-exact check, smooth for INT8).
    std::vector<std::vector<uint16_t>> init_vals((size_t)tp_size, std::vector<uint16_t>((size_t)M * H));
    for (int r = 0; r < tp_size; ++r) {
        for (int row = 0; row < M; ++row) {
            for (int c = 0; c < H; ++c) {
                float v = 0.0f;
                if (cfg.dtype == core::TpCollectiveDtype::Bf16 || !cfg.overlap_enabled) {
                    // Use exact representable BF16 sums (small integer eighths) so addition order is bit-exact for N>=2.
                    const int k = ((row * 7 + c * 3 + r * 5) % 15) - 7;
                    v = static_cast<float>(k) * 0.25f;
                } else {
                    v = std::sin(0.011f * (float)(row * 31 + c + r * 17)) * 2.0f;
                }
                init_vals[r][(size_t)row * H + c] = hy41_f32_to_bf16(v);
            }
        }
    }

    // Exact BF16 reference (rank 0..N-1 accumulation).
    std::vector<uint16_t> ref((size_t)M * H, 0);
    for (size_t i = 0; i < ref.size(); ++i) {
        float acc = hy41_bf16_to_f32(init_vals[0][i]);
        for (int r = 1; r < tp_size; ++r) acc += hy41_bf16_to_f32(init_vals[r][i]);
        ref[i] = hy41_f32_to_bf16(acc);
    }

    std::vector<std::vector<uint16_t>> outputs((size_t)tp_size, std::vector<uint16_t>((size_t)M * H, 0));
    // One byte per rank: std::vector<bool> packs ranks into a shared machine word, so concurrent
    // writes from different rank threads are a data race (and can drop a rank's flag under load).
    std::vector<char> ran_overlap((size_t)tp_size, 0);
    std::vector<std::thread> threads;

    for (int r = 0; r < tp_size; ++r) {
        threads.emplace_back([&, r]() {
            auto& rt = *rts[r];
            auto& st = states[r];
            auto& out = outputs[r];
            const auto& in = init_vals[r];
            const auto k_pack = static_cast<MockKernelHandle*>(st.k_pack_i8_g128_);
            const auto k_unpack = static_cast<MockKernelHandle*>(st.k_unpack_add_i8_g128_);
            const bool ov = comm.allreduce_prefill_overlap_l0(
                rt, r, st, out.data(), M, H, cfg,
                &kMockBarrier, &kMockAddBf16, k_pack, k_unpack,
                [&](int r0, int nr) {
                    std::memcpy(out.data() + (size_t)r0 * H,
                                in.data() + (size_t)r0 * H,
                                (size_t)nr * H * sizeof(uint16_t));
                },
                []() {});
            ran_overlap[r] = ov;
            if (!ov) {
                std::memcpy(out.data(), in.data(), (size_t)M * H * sizeof(uint16_t));
                comm.allreduce_prefill_l0(
                    rt, r, st, out.data(), M, H, cfg,
                    &kMockArP2p, &kMockBarrier, &kMockAddBf16, k_pack, k_unpack);
            }
        });
    }
    for (auto& t : threads) t.join();

    for (int r = 0; r < tp_size; ++r) {
        assert(ran_overlap[r] == expect_overlap);
        if (expect_overlap) {
            assert(rts[r]->bcs_copy_cnt.load() >= 2 * (tp_size - 1));
            assert(rts[r]->ccs_wait_cnt.load() >= 1);
            if (cfg.dtype == core::TpCollectiveDtype::Int8) {
                assert(rts[r]->pack_launches.load() >= 2);
                assert(rts[r]->unpack_launches.load() >= (tp_size - 1));
            } else {
                assert(rts[r]->pack_launches.load() == 0);
                assert(rts[r]->add_launches.load() >= (tp_size - 1));
            }
        }
        if (cfg.dtype == core::TpCollectiveDtype::Bf16 || !cfg.overlap_enabled) {
            // Bit-exact ndiff=0 check!
            size_t ndiff = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (outputs[r][i] != ref[i]) ++ndiff;
            }
            assert(ndiff == 0);
        } else {
            const float sqnr = compute_sqnr_db(ref, outputs[r]);
            assert(sqnr > 40.0f);
        }
        Hy41TpComm::free_rank_l0(*rts[r], states[r]);
        assert(rts[r]->alloc_dev_cnt.load() == rts[r]->free_dev_cnt.load());
        assert(rts[r]->alloc_host_cnt.load() == rts[r]->free_host_cnt.load());
    }
}

static void test_multirank_bcs_overlap_and_fallbacks() {
    const auto cfg_i8 = hy41_tp_prefill_config_from_env(nullptr, nullptr);
    const auto cfg_bf16 = hy41_tp_prefill_config_from_env(nullptr, "1");
    const auto cfg_off = hy41_tp_prefill_config_from_env("1", nullptr);

    // TP=2 P2P BCS overlap: default INT8 (M=512 -> 2-stage split unpack!), exact BF16 (ndiff=0), rollback OFF (ndiff=0)
    run_multirank_overlap_case(2, 512, 3072, /*p2p=*/true, /*bcs=*/true, cfg_i8, /*expect_overlap=*/true);
    run_multirank_overlap_case(2, 512, 3072, /*p2p=*/true, /*bcs=*/true, cfg_bf16, /*expect_overlap=*/true);
    run_multirank_overlap_case(2, 512, 3072, /*p2p=*/true, /*bcs=*/true, cfg_off, /*expect_overlap=*/false);

    // TP=4 and TP=8 P2P BCS overlap: N=2..8 fan-out verified for both INT8 & BF16!
    run_multirank_overlap_case(4, 256, 512, /*p2p=*/true, /*bcs=*/true, cfg_i8, /*expect_overlap=*/true);
    run_multirank_overlap_case(4, 256, 512, /*p2p=*/true, /*bcs=*/true, cfg_bf16, /*expect_overlap=*/true);
    run_multirank_overlap_case(8, 256, 256, /*p2p=*/true, /*bcs=*/true, cfg_i8, /*expect_overlap=*/true);
    run_multirank_overlap_case(8, 256, 256, /*p2p=*/true, /*bcs=*/true, cfg_bf16, /*expect_overlap=*/true);

    // Medium M (M=64 < 128): non-sliced BCS INT8 & BF16 handoff via allreduce_prefill_l0
    run_multirank_overlap_case(2, 64, 512, /*p2p=*/true, /*bcs=*/true, cfg_i8, /*expect_overlap=*/false);
    run_multirank_overlap_case(2, 64, 512, /*p2p=*/true, /*bcs=*/true, cfg_bf16, /*expect_overlap=*/false);

    // !p2p_ staged INT8 & BF16 across N=2 and N=3 ranks
    run_multirank_overlap_case(2, 192, 512, /*p2p=*/false, /*bcs=*/false, cfg_i8, /*expect_overlap=*/false);
    run_multirank_overlap_case(3, 192, 512, /*p2p=*/false, /*bcs=*/false, cfg_i8, /*expect_overlap=*/false);
    run_multirank_overlap_case(3, 192, 512, /*p2p=*/false, /*bcs=*/false, cfg_bf16, /*expect_overlap=*/false);

    std::printf("[PASS] test_multirank_bcs_overlap_and_fallbacks (N=2,3,4,8 INT8+BF16+rollback+staged)\n");
}

}  // namespace

int main() {
    test_env_config_parsing();
    test_slice_planner();
    test_int8_g128_math_and_edge_cases();
    test_multirank_bcs_overlap_and_fallbacks();
    std::printf("ALL HY41 TP OVERLAP CPU TESTS PASSED!\n");
    return 0;
}
