// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure CPU unit tests for Hy4.1-flash async 3-tier MoE & Engram prefetch runtime (src/hy41_moe_async.hpp):
//  1. Hy41ColdExpertPool parallel batch reads (both io_uring 128-QD when available and multi-threaded pread pool)
//     across unaligned file offsets and multiple shards, verifying bit-exact payload reconstruction.
//  2. prewarm_experts() exclusive VRAM + Host RAM startup pre-warming (round-robin + priority keys).
//  3. Hy41BcsExpertMover batched BCS1 / BCS0 / ComputeList routing & event ordering (zero host sync on wait_ccs).
//  4. Hy41EngramPrefetch concurrent background worker (condition_variable, zero races, cancel/drain/error propagation).

#include "hy41_engram.hpp"
#include "hy41_moe_async.hpp"
#include "qwen4_ngram_exl3_lru.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

using namespace xe2;

namespace {

static std::vector<uint8_t> make_shard_bytes(size_t n, uint32_t seed) {
    std::vector<uint8_t> buf(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        buf[i] = (uint8_t)(x >> 24);
    }
    return buf;
}

static int write_temp_file(const std::vector<uint8_t>& data, std::string& out_path) {
    char tmpl[] = "/tmp/xe_hy41_async_test_XXXXXX";
    int fd = ::mkstemp(tmpl);
    assert(fd >= 0);
    out_path = tmpl;
    size_t pos = 0;
    while (pos < data.size()) {
        ssize_t w = ::write(fd, data.data() + pos, data.size() - pos);
        assert(w > 0);
        pos += (size_t)w;
    }
    ::close(fd);
    int rfd = ::open(out_path.c_str(), O_RDONLY);
    assert(rfd >= 0);
    return rfd;
}

static size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static void test_cold_expert_pool_and_prewarm() {
    // 2 MoE layers, 8 experts each, 4 tensors per expert with unaligned base offsets across 2 shards.
    constexpr int L = 2;
    constexpr int E = 8;
    const std::array<size_t, 4> ebytes = {6144, 512, 3072, 256};
    std::array<size_t, 4> eoff{};
    size_t cur = 0;
    for (int t = 0; t < 4; ++t) {
        eoff[(size_t)t] = cur;
        cur = align_up(cur + ebytes[(size_t)t], 256);
    }
    const size_t slot_bytes = align_up(cur, 4096);

    const auto shard0 = make_shard_bytes(256 * 1024, 0x1111u);
    const auto shard1 = make_shard_bytes(256 * 1024, 0x2222u);
    std::string p0, p1;
    int fd_buf0 = write_temp_file(shard0, p0);
    int fd_buf1 = write_temp_file(shard1, p1);
    int fd_dir0 = ::open(p0.c_str(), O_RDONLY | O_DIRECT);
    int fd_dir1 = ::open(p1.c_str(), O_RDONLY | O_DIRECT);

    std::vector<std::array<MoeColdRow, 4>> cold((size_t)L);
    // Intentionally unaligned base offsets (e.g. 137, 777) to stress O_DIRECT skew handling.
    cold[0][0] = MoeColdRow{0, 137, ebytes[0]};
    cold[0][1] = MoeColdRow{0, 60000 + 73, ebytes[1]};
    cold[0][2] = MoeColdRow{0, 80000 + 511, ebytes[2]};
    cold[0][3] = MoeColdRow{0, 140000 + 19, ebytes[3]};

    cold[1][0] = MoeColdRow{1, 333, ebytes[0]};
    cold[1][1] = MoeColdRow{1, 65536 + 17, ebytes[1]};
    cold[1][2] = MoeColdRow{1, 90000 + 4095, ebytes[2]};
    cold[1][3] = MoeColdRow{1, 150000 + 255, ebytes[3]};

    auto verify_expert = [&](int l, int e, const uint8_t* got) {
        for (int t = 0; t < 4; ++t) {
            const auto& cr = cold[(size_t)l][(size_t)t];
            const auto& ref = (cr.file_idx == 0) ? shard0 : shard1;
            const size_t off = (size_t)cr.base_off + (size_t)e * cr.per_expert;
            assert(std::memcmp(got + eoff[(size_t)t], ref.data() + off, cr.per_expert) == 0);
        }
    };

    // Test both io_uring (if kernel allows it) and forced worker-pool paths.
    for (int mode = 0; mode < 2; ++mode) {
        Hy41ColdExpertPool pool(cold, eoff, ebytes, {fd_buf0, fd_buf1}, {fd_dir0, fd_dir1}, {4096, 4096}, 8,
                                /*use_io_uring=*/mode == 0);
        if (mode == 1) pool.force_disable_io_uring();

        // Batch read all 16 experts in reverse order
        std::vector<uint8_t> out((size_t)(L * E) * slot_bytes, 0);
        std::vector<Hy41ColdReadReq> reqs;
        for (int l = L - 1; l >= 0; --l) {
            for (int e = E - 1; e >= 0; --e) {
                const size_t idx = (size_t)(l * E + e);
                reqs.push_back({l, e, out.data() + idx * slot_bytes});
            }
        }
        pool.read_batch(reqs.data(), reqs.size());
        assert(pool.total_experts_read() == (uint64_t)(L * E));
        for (int l = 0; l < L; ++l) {
            for (int e = 0; e < E; ++e) {
                verify_expert(l, e, out.data() + (size_t)(l * E + e) * slot_bytes);
            }
        }

        // Prewarm: 6 VRAM slots + 6 Host RAM slots (2 chunks of 3 slots each), with priority keys {15, 7}.
        MoeHostTier vram_lru(L * E, 6);
        MoeHostTier host_lru(L * E, 6);
        std::vector<uint8_t> mock_vram(6 * slot_bytes, 0);
        std::vector<uint8_t> chunk0(3 * slot_bytes, 0);
        std::vector<uint8_t> chunk1(3 * slot_bytes, 0);
        std::vector<void*> chunks = {chunk0.data(), chunk1.data()};
        int sync_calls = 0;
        const std::array<int32_t, 2> prio = {15, 7};
        auto res = pool.prewarm_experts(
            E, &vram_lru, &host_lru, chunks, 3, slot_bytes,
            [&](int vslot, const uint8_t* src, size_t bytes) {
                std::memcpy(mock_vram.data() + (size_t)vslot * slot_bytes, src, bytes);
            },
            [&]() { ++sync_calls; }, prio, /*wave_size=*/4);

        assert(res.vram_loaded == 6);
        assert(res.host_loaded == 6);
        assert(sync_calls >= 2);
        assert(vram_lru.resident() == 6);
        assert(host_lru.resident() == 6);
        // Priority keys landed in VRAM
        assert(vram_lru.lookup(15) >= 0);
        assert(vram_lru.lookup(7) >= 0);
        // Strict exclusivity between VRAM and Host RAM
        for (int k = 0; k < L * E; ++k) {
            const int vs = vram_lru.lookup(k);
            const int hs = host_lru.lookup(k);
            assert(!(vs >= 0 && hs >= 0));
            if (vs >= 0) verify_expert(k / E, k % E, mock_vram.data() + (size_t)vs * slot_bytes);
            if (hs >= 0) {
                const uint8_t* hp = static_cast<const uint8_t*>(chunks[(size_t)(hs / 3)]) +
                                    (size_t)(hs % 3) * slot_bytes;
                verify_expert(k / E, k % E, hp);
            }
        }
    }

    ::close(fd_buf0);
    ::close(fd_buf1);
    if (fd_dir0 >= 0) ::close(fd_dir0);
    if (fd_dir1 >= 0) ::close(fd_dir1);
    ::unlink(p0.c_str());
    ::unlink(p1.c_str());
    std::printf("[PASS] Hy41ColdExpertPool + prewarm_experts (io_uring + worker pool)\n");
}

struct FakeL0 {
    bool copy_eng = false;
    bool dual_copy = false;
    std::vector<std::string> log;
    bool has_copy_engine() const { return copy_eng; }
    bool has_dual_copy_engine() const { return copy_eng && dual_copy; }
    bool init_copy_engine(uint32_t) { return copy_eng; }
    void* copy_event(uint32_t i) const { return reinterpret_cast<void*>((uintptr_t)(i + 1u)); }
    void event_host_reset(void* ev) { log.push_back("reset:" + std::to_string((uintptr_t)ev)); }
    void ccs_barrier_signal(void* ev) { log.push_back("ccs_sig:" + std::to_string((uintptr_t)ev)); }
    void bcs_wait(void* ev) { log.push_back("bcs0_wait:" + std::to_string((uintptr_t)ev)); }
    void bcs2_wait(void* ev) { log.push_back("bcs1_wait:" + std::to_string((uintptr_t)ev)); }
    void ccs_wait(void* ev) { log.push_back("ccs_wait:" + std::to_string((uintptr_t)ev)); }
    void h2d(void* d, const void* s, size_t n) {
        std::memcpy(d, s, n);
        log.push_back("h2d_ccs");
    }
    void h2d_bcs(void* d, const void* s, size_t n, void* sig) {
        std::memcpy(d, s, n);
        log.push_back(sig ? "h2d_bcs0_sig" : "h2d_bcs0");
    }
    void h2d_bcs2(void* d, const void* s, size_t n, void* sig) {
        std::memcpy(d, s, n);
        log.push_back(sig ? "h2d_bcs1_sig" : "h2d_bcs1");
    }
};

static void test_bcs_expert_mover() {
    std::vector<uint8_t> src0 = {1, 2, 3, 4}, src1 = {5, 6, 7, 8};
    std::vector<uint8_t> dst0(4, 0), dst1(4, 0);
    const std::array<Hy41BcsTransfer, 2> xfers = {{
        {dst0.data(), src0.data(), 4},
        {dst1.data(), src1.data(), 4},
    }};

    // 1. Dual copy engine -> BCS1
    {
        FakeL0 rt{true, true, {}};
        Hy41BcsExpertMover<FakeL0> mover;
        assert(mover.init(rt, true, 0));
        assert(mover.using_bcs1());
        mover.submit_batch(rt, xfers.data(), xfers.size(), true);
        assert(mover.pending());
        mover.wait_ccs(rt);
        assert(!mover.pending());
        assert(dst0 == src0 && dst1 == src1);
        const std::vector<std::string> expect = {
            "reset:1", "reset:2", "ccs_sig:1", "bcs1_wait:1", "h2d_bcs1", "h2d_bcs1_sig", "ccs_wait:2",
        };
        assert(rt.log == expect);
    }

    // 2. Single copy engine -> BCS0
    {
        FakeL0 rt{true, false, {}};
        Hy41BcsExpertMover<FakeL0> mover;
        assert(mover.init(rt, true, 0));
        assert(mover.active() && !mover.using_bcs1());
        mover.submit_batch(rt, xfers.data(), xfers.size(), false);
        mover.wait_ccs(rt);
        const std::vector<std::string> expect = {"reset:1", "reset:2", "h2d_bcs0", "h2d_bcs0_sig", "ccs_wait:2"};
        assert(rt.log == expect);
    }

    // 3. No copy engine -> ComputeList fallback
    {
        FakeL0 rt{false, false, {}};
        Hy41BcsExpertMover<FakeL0> mover;
        assert(!mover.init(rt, true, 0));
        assert(!mover.active());
        mover.submit_batch(rt, xfers.data(), xfers.size(), true);
        assert(!mover.pending());
        mover.wait_ccs(rt);
        const std::vector<std::string> expect = {"h2d_ccs", "h2d_ccs"};
        assert(rt.log == expect);
    }
    std::printf("[PASS] Hy41BcsExpertMover (BCS1, BCS0, ComputeList fallback)\n");
}

static void test_engram_prefetch_worker() {
    constexpr int n_el = 4;
    constexpr int n_heads = 16;
    constexpr int hdim = 96;
    std::atomic<int> calls{0};

    Hy41EngramPrefetch pf(
        [&](int el, const int64_t* rows, int count, uint16_t* dst) {
            calls.fetch_add(1, std::memory_order_relaxed);
            for (int h = 0; h < count; ++h) {
                const uint16_t val = (uint16_t)((el * 1000 + rows[h]) & 0xFFFF);
                for (int d = 0; d < hdim; ++d) {
                    dst[(size_t)h * (size_t)hdim + (size_t)d] = (uint16_t)(val + d);
                }
            }
        },
        n_el, n_heads, hdim);

    // Run 32 consecutive chunks (varying M) back-to-back to stress condition_variable handoff.
    for (int iter = 0; iter < 32; ++iter) {
        const int M = (iter % 4) + 1;
        std::vector<int64_t> rows((size_t)M * (size_t)n_el * (size_t)n_heads);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (int64_t)(iter * 17 + (int)i);
        pf.start_chunk(M, rows.data());
        for (int el = 0; el < n_el; ++el) {
            size_t elems = 0;
            const uint16_t* got = pf.wait_layer(el, &elems);
            assert(elems == (size_t)M * (size_t)n_heads * (size_t)hdim);
            for (int t = 0; t < M; ++t) {
                for (int h = 0; h < n_heads; ++h) {
                    const int64_t r = rows[((size_t)t * (size_t)n_el + (size_t)el) * (size_t)n_heads + (size_t)h];
                    const uint16_t val = (uint16_t)((el * 1000 + r) & 0xFFFF);
                    const uint16_t* cell = got + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)hdim;
                    assert(cell[0] == val && cell[hdim - 1] == (uint16_t)(val + hdim - 1));
                }
            }
        }
    }
    assert(pf.layers_prefetched() == 32u * (uint64_t)n_el);

    // Verify cancel() and error propagation cleanly without deadlock.
    {
        std::vector<int64_t> rows((size_t)n_el * (size_t)n_heads, 42);
        pf.start_chunk(1, rows.data());
        pf.cancel();
    }
    {
        Hy41EngramPrefetch err_pf(
            [](int el, const int64_t*, int, uint16_t*) {
                if (el == 2) throw std::runtime_error("simulated disk error");
            },
            n_el, n_heads, hdim);
        std::vector<int64_t> rows((size_t)n_el * (size_t)n_heads, 1);
        err_pf.start_chunk(1, rows.data());
        assert(err_pf.wait_layer(0) != nullptr);
        assert(err_pf.wait_layer(1) != nullptr);
        bool caught = false;
        try {
            (void)err_pf.wait_layer(2);
        } catch (const std::runtime_error& e) {
            caught = std::string(e.what()).find("simulated disk error") != std::string::npos;
        }
        assert(caught);
        err_pf.drain();
    }
    std::printf("[PASS] Hy41EngramPrefetch (32 chunks, cancel, error propagation, zero races)\n");
}

static void test_engram_prefetch_batched_pinned_and_tp2() {
    constexpr int n_el = 4;
    constexpr int n_heads = 16;
    constexpr int hdim = 96;

    auto expected_val = [](int el, int64_t row, int d) -> uint16_t {
        return (uint16_t)(((el * 131 + row * 7 + d) ^ 0x5A3C) & 0xFFFF);
    };

    // 1. Batched BatchFetchFn + start_chunk_into direct-to-pinned-buffer zero-copy path.
    {
        std::atomic<int> batch_calls{0};
        Hy41EngramPrefetch pf(
            Hy41EngramPrefetch::BatchFetchFn(
                [&](int M, int nh, const int64_t* rows, uint16_t* const* dsts, int lo, int hi) {
                    batch_calls.fetch_add(1, std::memory_order_relaxed);
                    for (int el = lo; el < hi; ++el) {
                        uint16_t* base = dsts[el];
                        assert(base != nullptr);
                        for (int t = 0; t < M; ++t) {
                            const int64_t* rptr = rows + ((size_t)t * (size_t)n_el + (size_t)el) * (size_t)nh;
                            uint16_t* tok_dst = base + (size_t)t * (size_t)nh * (size_t)hdim;
                            for (int h = 0; h < nh; ++h) {
                                for (int d = 0; d < hdim; ++d) {
                                    tok_dst[(size_t)h * (size_t)hdim + (size_t)d] = expected_val(el, rptr[h], d);
                                }
                            }
                        }
                    }
                }),
            n_el, n_heads, hdim);
        assert(pf.is_batched());

        constexpr int max_M = 8;
        std::array<std::vector<uint16_t>, n_el> pinned;
        std::array<uint16_t*, n_el> pinned_ptrs{};
        for (int el = 0; el < n_el; ++el) {
            pinned[(size_t)el].resize((size_t)max_M * (size_t)n_heads * (size_t)hdim, 0);
            pinned_ptrs[(size_t)el] = pinned[(size_t)el].data();
        }

        const int ms[] = {1, 2, 4, 8};
        for (int iter = 0; iter < 16; ++iter) {
            const int M = ms[iter % 4];
            const int lo = (iter % 4 == 3) ? 1 : 0;
            const int hi = (iter % 4 == 3) ? 3 : n_el;
            std::vector<int64_t> rows((size_t)M * (size_t)n_el * (size_t)n_heads);
            for (size_t i = 0; i < rows.size(); ++i) rows[i] = (int64_t)(iter * 29 + (int)i);

            // Mix full pinned array and partial null entry (el=1 falls back to internal buffer on iter==5).
            std::array<uint16_t*, n_el> call_ptrs = pinned_ptrs;
            if (iter == 5) call_ptrs[1] = nullptr;

            const uint64_t cid = pf.start_chunk_into(M, rows.data(), call_ptrs.data(), lo, hi);
            assert(cid == (uint64_t)(iter + 1));
            assert(pf.current_chunk_id() == cid);
            pf.wait_all(cid);

            for (int el = lo; el < hi; ++el) {
                size_t elems = 0;
                const uint16_t* got = pf.wait_layer(el, &elems, cid);
                assert(elems == (size_t)M * (size_t)n_heads * (size_t)hdim);
                if (call_ptrs[(size_t)el] != nullptr) {
                    assert(got == call_ptrs[(size_t)el]);
                } else {
                    assert(got != nullptr && got != pinned_ptrs[(size_t)el]);
                }
                for (int t = 0; t < M; ++t) {
                    for (int h = 0; h < n_heads; ++h) {
                        const int64_t r = rows[((size_t)t * (size_t)n_el + (size_t)el) * (size_t)n_heads + (size_t)h];
                        const uint16_t* cell = got + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)hdim;
                        assert(cell[0] == expected_val(el, r, 0));
                        assert(cell[hdim - 1] == expected_val(el, r, hdim - 1));
                    }
                }
            }
        }
        // Exactly 1 batched fetch call per chunk (not 4 serial per-layer calls).
        assert(batch_calls.load() == 16);

        // Batched error propagation via wait_layer and wait_all.
        Hy41EngramPrefetch err_pf(
            Hy41EngramPrefetch::BatchFetchFn([](int, int, const int64_t*, uint16_t* const*, int, int) {
                throw std::runtime_error("batched io_uring fault");
            }),
            n_el, n_heads, hdim);
        std::vector<int64_t> rows((size_t)n_el * (size_t)n_heads, 7);
        const uint64_t cid = err_pf.start_chunk(1, rows.data());
        bool caught_wait_all = false;
        try {
            err_pf.wait_all(cid);
        } catch (const std::runtime_error& e) {
            caught_wait_all = std::string(e.what()).find("batched io_uring fault") != std::string::npos;
        }
        assert(caught_wait_all);
        bool caught_wait_layer = false;
        try {
            (void)err_pf.wait_layer(0, nullptr, cid);
        } catch (const std::runtime_error& e) {
            caught_wait_layer = std::string(e.what()).find("batched io_uring fault") != std::string::npos;
        }
        assert(caught_wait_layer);
        err_pf.drain();
    }

    // 2. from_store_shared + TP=2 multi-threaded concurrent readers across 64 chunks.
    {
        struct MockLegacyStore {
            int num_layers() const { return n_el; }
            int head_dim() const { return hdim; }
            void fetch_rows(int el, const int64_t* r, int c, uint16_t* d) {
                for (int i = 0; i < c; ++i)
                    for (int k = 0; k < hdim; ++k) d[(size_t)i * (size_t)hdim + (size_t)k] = (uint16_t)(el + r[i] + k);
            }
        };
        auto legacy_pf = Hy41EngramPrefetch::from_store_shared(std::make_shared<MockLegacyStore>(), n_heads);
        assert(!legacy_pf->is_batched());

        struct MockBatchedStore {
            std::atomic<int> batch_calls{0};
            std::atomic<int> row_calls{0};
            int num_layers() const { return n_el; }
            int head_dim() const { return hdim; }
            void fetch_rows(int el, const int64_t* r, int c, uint16_t* d) {
                row_calls.fetch_add(1, std::memory_order_relaxed);
                for (int i = 0; i < c; ++i)
                    for (int k = 0; k < hdim; ++k)
                        d[(size_t)i * (size_t)hdim + (size_t)k] = (uint16_t)(((el * 131 + r[i] * 7 + k) ^ 0x5A3C) & 0xFFFF);
            }
            void fetch_all_layers(int M, int nh, const int64_t* rows, uint16_t* const* dsts, int lo, int hi) {
                batch_calls.fetch_add(1, std::memory_order_relaxed);
                for (int el = lo; el < hi; ++el) {
                    for (int t = 0; t < M; ++t) {
                        const int64_t* rptr = rows + ((size_t)t * (size_t)n_el + (size_t)el) * (size_t)nh;
                        uint16_t* tok_dst = dsts[el] + (size_t)t * (size_t)nh * (size_t)hdim;
                        for (int h = 0; h < nh; ++h)
                            for (int k = 0; k < hdim; ++k)
                                tok_dst[(size_t)h * (size_t)hdim + (size_t)k] =
                                    (uint16_t)(((el * 131 + rptr[h] * 7 + k) ^ 0x5A3C) & 0xFFFF);
                    }
                }
            }
        };

        auto store = std::make_shared<MockBatchedStore>();
        auto shared_pf = Hy41EngramPrefetch::from_store_shared(store, n_heads);
        assert(shared_pf->is_batched());

        constexpr int kChunks = 64;
        constexpr int kMaxM = 4;
        std::array<std::vector<uint16_t>, n_el> shared_pinned;
        std::array<uint16_t*, n_el> shared_ptrs{};
        for (int el = 0; el < n_el; ++el) {
            shared_pinned[(size_t)el].resize((size_t)kMaxM * (size_t)n_heads * (size_t)hdim, 0);
            shared_ptrs[(size_t)el] = shared_pinned[(size_t)el].data();
        }

        // Reusable step state synchronized via simple barrier between Rank 0 and Rank 1.
        std::mutex step_mu;
        std::condition_variable step_cv;
        int phase_done = 0;
        int cur_step = -1;
        int step_M = 1;
        uint64_t step_cid = 0;
        std::vector<int64_t> step_rows;
        std::atomic<int> rank0_ok{0}, rank1_ok{0};

        auto verify_rank = [&](int rank, int step, int M, uint64_t cid, const std::vector<int64_t>& rows) {
            for (int k = 0; k < n_el; ++k) {
                const int el = (rank == 0) ? k : (n_el - 1 - k);
                size_t elems = 0;
                const uint16_t* got = shared_pf->wait_layer(el, &elems, cid);
                assert(elems == (size_t)M * (size_t)n_heads * (size_t)hdim);
                if (step < 32) {
                    assert(got == shared_ptrs[(size_t)el]);
                }
                for (int t = 0; t < M; ++t) {
                    for (int h = 0; h < n_heads; ++h) {
                        const int64_t r = rows[((size_t)t * (size_t)n_el + (size_t)el) * (size_t)n_heads + (size_t)h];
                        const uint16_t* cell = got + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)hdim;
                        assert(cell[0] == expected_val(el, r, 0));
                        assert(cell[hdim / 2] == expected_val(el, r, hdim / 2));
                        assert(cell[hdim - 1] == expected_val(el, r, hdim - 1));
                    }
                }
            }
            shared_pf->wait_all(cid);
        };

        // Rank 1 runs in its own thread; Rank 0 drives steps and consumes concurrently with Rank 1.
        std::thread rank1([&] {
            for (int step = 0; step < kChunks; ++step) {
                int M = 0;
                uint64_t cid = 0;
                std::vector<int64_t> rows_local;
                if (step < 32) {
                    // Pattern A: wait for Rank 0 to publish chunk, then read concurrently.
                    std::unique_lock<std::mutex> lk(step_mu);
                    step_cv.wait(lk, [&] { return cur_step == step; });
                    M = step_M;
                    cid = step_cid;
                    rows_local = step_rows;
                } else {
                    // Pattern B: Rank 1 calls wait_layer(expected_chunk_id) BEFORE Rank 0 calls start_chunk!
                    M = (step % kMaxM) + 1;
                    cid = (uint64_t)(step + 1);
                    rows_local.resize((size_t)M * (size_t)n_el * (size_t)n_heads);
                    for (size_t i = 0; i < rows_local.size(); ++i) rows_local[i] = (int64_t)(step * 37 + (int)i);
                }
                verify_rank(1, step, M, cid, rows_local);
                rank1_ok.fetch_add(1, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(step_mu);
                    ++phase_done;
                }
                step_cv.notify_all();
                // Wait for Rank 0 to finish verifying this step before advancing to next step.
                {
                    std::unique_lock<std::mutex> lk(step_mu);
                    step_cv.wait(lk, [&] { return phase_done >= (step + 1) * 2; });
                }
            }
        });

        for (int step = 0; step < kChunks; ++step) {
            const int M = (step % kMaxM) + 1;
            std::vector<int64_t> rows((size_t)M * (size_t)n_el * (size_t)n_heads);
            for (size_t i = 0; i < rows.size(); ++i) rows[i] = (int64_t)(step * 37 + (int)i);
            uint64_t cid = 0;
            if (step < 32) {
                cid = shared_pf->start_chunk_into(M, rows.data(), shared_ptrs.data());
                assert(cid == (uint64_t)(step + 1));
                {
                    std::lock_guard<std::mutex> lk(step_mu);
                    step_M = M;
                    step_cid = cid;
                    step_rows = rows;
                    cur_step = step;
                }
                step_cv.notify_all();
            } else {
                // Intentionally yield briefly so Rank 1 enters wait_layer(expected_chunk_id) first.
                if (step % 2 == 0) std::this_thread::yield();
                cid = shared_pf->start_chunk(M, rows.data());
                assert(cid == (uint64_t)(step + 1));
            }
            verify_rank(0, step, M, cid, rows);
            rank0_ok.fetch_add(1, std::memory_order_relaxed);
            {
                std::unique_lock<std::mutex> lk(step_mu);
                ++phase_done;
                step_cv.notify_all();
                step_cv.wait(lk, [&] { return phase_done >= (step + 1) * 2; });
            }
        }
        rank1.join();

        assert(rank0_ok.load() == kChunks);
        assert(rank1_ok.load() == kChunks);
        assert(store->batch_calls.load() == kChunks);
        assert(store->row_calls.load() == 0);
        assert(shared_pf->layers_prefetched() == (uint64_t)kChunks * (uint64_t)n_el);
    }

    std::printf("[PASS] Hy41EngramPrefetch batched + start_chunk_into + TP=2 shared readers (64 chunks)\n");
}

static void test_engram_store_exl3_trellis() {
    constexpr int n_layers = 2;
    constexpr int layer_ids[n_layers] = {1, 11};
    constexpr int n_heads = 16;
    constexpr int hdim = 96;
    constexpr int K = 3;
    constexpr size_t row_bytes = 2 + hdim * K / 8;  // 38 bytes = 19 uint16 words
    constexpr int rows_per_head = 4;
    constexpr int total_rows = n_heads * rows_per_head;

    auto build_safetensors = [&](const std::string& codebook_meta,
                                 std::vector<std::vector<uint8_t>>& out_raw_layers,
                                 std::vector<std::vector<float>>& out_bias_f32) -> std::string {
        std::vector<uint8_t> blob;
        std::string json = "{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"version\":\"1\",\"K\":\"3\","
                           "\"codebook\":\"" + codebook_meta + "\",\"row_dim\":\"96\"}";
        auto add_tensor = [&](const std::string& name, const std::string& dtype,
                              const std::vector<int64_t>& shape, const void* data, size_t nbytes) {
            const size_t off0 = blob.size();
            blob.insert(blob.end(), static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + nbytes);
            const size_t off1 = blob.size();
            json += ",\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
            for (size_t i = 0; i < shape.size(); ++i) {
                if (i) json += ",";
                json += std::to_string(shape[i]);
            }
            json += "],\"data_offsets\":[" + std::to_string(off0) + "," + std::to_string(off1) + "]}";
        };

        out_raw_layers.assign(n_layers, {});
        out_bias_f32.assign(n_layers, {});
        for (int el = 0; el < n_layers; ++el) {
            const std::string pref =
                "model.layers." + std::to_string(layer_ids[el]) + ".engram_layer.multi_head_embedding.embedding";
            std::vector<uint16_t> hb_f16((size_t)n_heads * (size_t)hdim);
            out_bias_f32[(size_t)el].resize(hb_f16.size());
            for (int h = 0; h < n_heads; ++h) {
                for (int d = 0; d < hdim; ++d) {
                    const uint16_t bits = (uint16_t)(0x3800u + (((el * 31 + h * 7 + d) & 0xFF) << 2));
                    hb_f16[(size_t)h * (size_t)hdim + (size_t)d] = bits;
                    out_bias_f32[(size_t)el][(size_t)h * (size_t)hdim + (size_t)d] = exl3_f16_to_f32(bits);
                }
            }
            std::vector<int64_t> offs(n_heads), vsz(n_heads);
            for (int h = 0; h < n_heads; ++h) {
                offs[(size_t)h] = (int64_t)h * rows_per_head;
                vsz[(size_t)h] = rows_per_head;
            }
            out_raw_layers[(size_t)el] = make_shard_bytes((size_t)total_rows * row_bytes, (uint32_t)(7001 + el * 97));
            // Write valid positive FP16 scales in word 0 of each row.
            for (int r = 0; r < total_rows; ++r) {
                const uint16_t sc = (uint16_t)(0x3400u + ((r * 13 + el * 5) & 0x3FF));
                std::memcpy(out_raw_layers[(size_t)el].data() + (size_t)r * row_bytes, &sc, 2);
            }
            add_tensor(pref + ".head_bias", "F16", {n_heads, hdim}, hb_f16.data(), hb_f16.size() * 2);
            add_tensor(pref + ".head_offsets", "I64", {n_heads}, offs.data(), offs.size() * 8);
            add_tensor(pref + ".head_vocab_sizes", "I64", {n_heads}, vsz.data(), vsz.size() * 8);
            add_tensor(pref + ".trellis", "I16", {total_rows, (int64_t)(row_bytes / 2)},
                       out_raw_layers[(size_t)el].data(), out_raw_layers[(size_t)el].size());
        }
        json += "}";
        std::vector<uint8_t> file_bytes(8 + json.size() + blob.size());
        const uint64_t hlen = (uint64_t)json.size();
        std::memcpy(file_bytes.data(), &hlen, 8);
        std::memcpy(file_bytes.data() + 8, json.data(), json.size());
        std::memcpy(file_bytes.data() + 8 + json.size(), blob.data(), blob.size());
        std::string path;
        int fd = write_temp_file(file_bytes, path);
        ::close(fd);
        return path;
    };

    Hy41Config cfg;
    cfg.engram_layer_indices = {1, 11};
    cfg.engram_max_ngram_size = 3;
    cfg.engram_n_head_per_ngram = 8;
    cfg.engram_n_embed_per_ngram = 768;

    std::vector<std::vector<uint8_t>> raw_layers;
    std::vector<std::vector<float>> bias_f32;
    const std::string good_path = build_safetensors("mul1", raw_layers, bias_f32);
    struct UnlinkGuard {
        std::string p;
        ~UnlinkGuard() {
            if (!p.empty()) ::unlink(p.c_str());
        }
    } good_guard{good_path};

    SafetensorsStore st;
    st.open_file(good_path);
    Hy41EngramStore store(st, cfg, 64);
    st.close_all();
    assert(store.is_exl3_trellis());
    assert(store.num_layers() == n_layers);
    assert(store.head_dim() == hdim);

    // Verify fetch_all_layers across M=2 tokens, all 16 heads, 2 layers (cache miss -> decode),
    // then repeat (100% cache hit) and verify bit-exact 0-ULP parity against scalar reference!
    constexpr int M = 2;
    std::vector<int64_t> rows((size_t)M * (size_t)n_layers * (size_t)n_heads);
    for (int t = 0; t < M; ++t) {
        for (int el = 0; el < n_layers; ++el) {
            for (int h = 0; h < n_heads; ++h) {
                rows[((size_t)t * (size_t)n_layers + (size_t)el) * (size_t)n_heads + (size_t)h] =
                    (int64_t)h * rows_per_head + ((t + el + h) % rows_per_head);
            }
        }
    }
    std::vector<uint16_t> out0((size_t)M * (size_t)n_heads * (size_t)hdim, 0xBEEF);
    std::vector<uint16_t> out1((size_t)M * (size_t)n_heads * (size_t)hdim, 0xBEEF);
    uint16_t* dsts[2] = {out0.data(), out1.data()};
    store.fetch_all_layers(M, n_heads, rows.data(), dsts, 0, n_layers);
    assert(store.cache_misses() > 0);
    const uint64_t hits_before = store.cache_hits();
    std::vector<uint16_t> out0_hit(out0.size(), 0);
    std::vector<uint16_t> out1_hit(out1.size(), 0);
    uint16_t* dsts_hit[2] = {out0_hit.data(), out1_hit.data()};
    store.fetch_all_layers(M, n_heads, rows.data(), dsts_hit, 0, n_layers);
    assert(store.cache_hits() == hits_before + (uint64_t)(M * n_layers * n_heads));
    assert(out0 == out0_hit && out1 == out1_hit);

    for (int el = 0; el < n_layers; ++el) {
        const uint16_t* got_base = (el == 0) ? out0.data() : out1.data();
        for (int t = 0; t < M; ++t) {
            for (int h = 0; h < n_heads; ++h) {
                const int64_t r = rows[((size_t)t * (size_t)n_layers + (size_t)el) * (size_t)n_heads + (size_t)h];
                uint16_t ref[hdim];
                exl3_ngram_decode_raw_scalar(raw_layers[(size_t)el].data() + (size_t)r * row_bytes, hdim, K,
                                             bias_f32[(size_t)el].data() + (size_t)h * (size_t)hdim, ref);
                const uint16_t* got = got_base + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)hdim;
                assert(std::memcmp(got, ref, sizeof(ref)) == 0);
            }
        }
    }

    // Out-of-range row must zero full out_row_bytes (192 B), not disk row_bytes (38 B).
    std::vector<uint16_t> oob(hdim, 0xABCD);
    const int64_t bad_r = total_rows + 5;
    store.fetch_rows(0, &bad_r, 1, oob.data());
    for (uint16_t v : oob) assert(v == 0);

    // Fail-closed rejection on unsupported codebook ("mcg").
    std::vector<std::vector<uint8_t>> dummy_raw;
    std::vector<std::vector<float>> dummy_bias;
    const std::string bad_path = build_safetensors("mcg", dummy_raw, dummy_bias);
    UnlinkGuard bad_guard{bad_path};
    SafetensorsStore bad_st;
    bad_st.open_file(bad_path);
    bool rejected = false;
    try {
        Hy41EngramStore bad_store(bad_st, cfg, 16);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    bad_st.close_all();
    assert(rejected);
    std::printf("[PASS] Hy41EngramStore EXL3 exl3_ngram_trellis (0-ULP scalar parity, cache hit/miss, OOB zero, fail-closed)\n");
}

}  // namespace

int main() {
    test_cold_expert_pool_and_prewarm();
    test_bcs_expert_mover();
    test_engram_prefetch_worker();
    test_engram_prefetch_batched_pinned_and_tp2();
    test_engram_store_exl3_trellis();
    std::printf("ALL HY4.1 ASYNC CPU TESTS PASSED\n");
    return 0;
}
