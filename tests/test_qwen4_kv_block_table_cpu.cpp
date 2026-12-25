// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit tests for Q4KvBlockPool under ASan/UBSan:
//   1. Exact block geometry (INT8 Hkv=2, D=256)
//   2. Zero-copy multi-slot prefix sharing (C=8, 32K prefix -> 8x prefix saving, 0 D2D)
//   3. COW block detachment on unaligned writes (shared block stays untouched!)
//   4. Zero COW detach on aligned suffix writes (fresh private child block!)
//   5. Eviction safety (blocks with refcount >= 2 are never evicted)
//   6. LRU eviction reclaims only unreferenced cached blocks (refcount == 1)
//   7. Hash-collision witness rejection (same hash/idx, different token -> miss)
//   8. Multi-slot pointer-table mapping & cleanup (0 leaked blocks on destruction)

#include "../src/qwen4_kv_block_table.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

namespace {

using xe2::Q4KvBlockGeom;
using xe2::Q4KvBlockPool;

struct CpuBackend final : Q4KvBlockPool::Backend {
    struct Alloc {
        std::vector<uint8_t> data;
    };
    std::map<void*, std::unique_ptr<Alloc>> live;
    size_t alloc_count = 0;
    size_t free_count = 0;
    size_t d2d_count = 0;
    size_t d2d_bytes = 0;
    size_t sync_count = 0;

    void* alloc_block(size_t bytes) override {
        auto a = std::make_unique<Alloc>();
        a->data.assign(bytes, 0);
        void* p = a->data.data();
        live.emplace(p, std::move(a));
        ++alloc_count;
        return p;
    }
    void free_block(void* ptr, size_t bytes) noexcept override {
        auto it = live.find(ptr);
        assert(it != live.end());
        assert(it->second->data.size() == bytes);
        live.erase(it);
        ++free_count;
    }
    void d2d(void* dst, const void* src, size_t bytes) override {
        std::memcpy(dst, src, bytes);
        ++d2d_count;
        d2d_bytes += bytes;
    }
    void h2d(void* dst, const void* src, size_t bytes) override {
        std::memcpy(dst, src, bytes);
    }
    void d2h(void* dst, const void* src, size_t bytes) override {
        std::memcpy(dst, src, bytes);
    }
    void* alloc_host_block(size_t bytes) override {
        if (fail_host_after >= 0 && static_cast<int>(host_alloc_count) >= fail_host_after) {
            throw std::runtime_error("simulated HostPinBudget exhaustion");
        }
        auto a = std::make_unique<Alloc>();
        a->data.assign(bytes, 0);
        void* p = a->data.data();
        live_host.emplace(p, std::move(a));
        ++host_alloc_count;
        return p;
    }
    void free_host_block(void* ptr, size_t bytes) noexcept override {
        auto it = live_host.find(ptr);
        assert(it != live_host.end());
        assert(it->second->data.size() == bytes);
        live_host.erase(it);
        ++host_free_count;
    }
    std::map<void*, std::unique_ptr<Alloc>> live_host;
    size_t host_alloc_count = 0;
    size_t host_free_count = 0;
    int fail_host_after = -1;
    void sync() override { ++sync_count; }
};

std::vector<int32_t> make_tokens(size_t n, int32_t seed = 100) {
    std::vector<int32_t> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = seed + static_cast<int32_t>(i);
    return t;
}

Q4KvBlockGeom make_geom(int layers = 10, int hkv = 2) {
    Q4KvBlockGeom g;
    g.num_qsa_layers = layers;
    g.hkv = hkv;
    return g;
}

void test_geometry() {
    const auto g = make_geom(10, 2);
    assert(g.valid());
    assert(g.k_bytes() == 524288);
    assert(g.v_bytes() == 524288);
    assert(g.ks_bytes() == 8192);
    assert(g.vs_bytes() == 8192);
    assert(g.pool_bytes() == 65536);
    assert(g.layer_block_bytes() == 1130496); // 1,104 KiB
    assert(g.bundle_bytes() == 11304960);     // 10.781 MiB
    std::printf("[PASS] geometry\n");
}

void test_zerocopy_c8_32k_sharing() {
    CpuBackend be;
    const auto g = make_geom(10, 2);
    const int kSlots = 8;
    const int kPrefixToks = 32768; // 32 blocks
    const auto prefix = make_tokens(kPrefixToks, 7);
    const Q4KvBlockPool::KeyContext ctx{kPrefixToks, 0x0202, 0, 12345ULL};

    {
        Q4KvBlockPool pool(be, g, kSlots, 128, 256);
        assert(pool.prepare_slot_write(0, 0, kPrefixToks));
        assert(pool.slot_num_blocks(0) == 32);
        // Tag every shared block in slot 0 with a unique byte pattern.
        for (int b = 0; b < 32; ++b) {
            const int32_t pid = pool.slot_phys_id(0, b);
            auto* p = static_cast<uint8_t*>(pool.block_layer_ptr(pid, 0));
            std::memset(p, static_cast<int>(0x30 + b), 256);
        }
        const size_t pub = pool.publish_prefix_blocks(0, ctx, prefix.data(), prefix.size());
        assert(pub == 32);
        assert(pool.phys_refcount(pool.slot_phys_id(0, 0)) == 2); // slot 0 + prefix cache

        const size_t d2d_before = be.d2d_count;
        const size_t alloc_before = be.alloc_count;
        // Attach slots 1..7 zero-copy to the exact same 32 physical blocks!
        for (int s = 1; s < kSlots; ++s) {
            const size_t att = pool.try_attach_shared_prefix(s, ctx, prefix.data(), prefix.size());
            assert(att == 32);
            assert(pool.phys_refcount(pool.slot_phys_id(s, 0)) == static_cast<uint32_t>(s + 2));
            for (int b = 0; b < 32; ++b) {
                assert(pool.slot_phys_id(s, b) == pool.slot_phys_id(0, b));
            }
        }
        // ZERO allocations and ZERO D2D copies during 7x 32K forks!
        assert(be.d2d_count == d2d_before);
        assert(be.alloc_count == alloc_before);

        // Aligned suffix writes allocate ONLY 1 private child block per slot (0 COW copy!).
        for (int s = 0; s < kSlots; ++s) {
            assert(pool.prepare_slot_write(s, kPrefixToks, kPrefixToks + 256));
            assert(pool.slot_num_blocks(s) == 33);
            assert(pool.phys_refcount(pool.slot_phys_id(s, 32)) == 1);
        }
        assert(be.d2d_count == d2d_before); // strictly zero COW copies on aligned fork!

        // Check multi-slot pointer-table mapping matches block pointers for every slot & layer.
        std::vector<int> sids = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<uint64_t> tbl(static_cast<size_t>(kSlots) * 128, 0);
        for (int l = 0; l < g.num_qsa_layers; ++l) {
            pool.fill_layer_ptr_table(l, sids.data(), kSlots, tbl.data());
            for (int s = 0; s < kSlots; ++s) {
                for (int b = 0; b < 32; ++b) {
                    const uint64_t p0 = tbl[static_cast<size_t>(0) * 128 + b];
                    const uint64_t ps = tbl[static_cast<size_t>(s) * 128 + b];
                    assert(p0 != 0 && ps == p0);
                }
                // Suffix block 32 is strictly distinct for every slot!
                const uint64_t p_suf = tbl[static_cast<size_t>(s) * 128 + 32];
                for (int t = 0; t < s; ++t) {
                    assert(p_suf != tbl[static_cast<size_t>(t) * 128 + 32]);
                }
                // Unmapped tail is zeroed.
                assert(tbl[static_cast<size_t>(s) * 128 + 33] == 0);
            }
        }

        const auto st = pool.stats();
        assert(st.unique_slot_blocks == 40);     // 32 shared + 8 private suffix
        assert(st.total_slot_refs == 8 * 33);    // 264 logical blocks
        assert(st.shared_slot_refs_saved == 224); // 7 * 32 saved!
        assert(st.cow_detaches == 0);
        assert(st.zc_attach_blocks == 7 * 32);
        assert(st.bytes_saved == 224ULL * g.bundle_bytes());

        // Verify slot 0 data is intact.
        for (int b = 0; b < 32; ++b) {
            const auto* p = static_cast<const uint8_t*>(pool.block_layer_ptr(pool.slot_phys_id(0, b), 0));
            assert(p[0] == static_cast<uint8_t>(0x30 + b));
        }
    }
    assert(be.live.empty());
    assert(be.alloc_count == be.free_count);
    std::printf("[PASS] zerocopy C=8 32K sharing + pointer table\n");
}

void test_cow_detach_on_unaligned_write() {
    CpuBackend be;
    const auto g = make_geom(4, 2);
    const auto toks = make_tokens(2048, 42);
    const Q4KvBlockPool::KeyContext ctx{1024, 0x0202, 0, 99ULL};

    {
        Q4KvBlockPool pool(be, g, 4, 16, 16);
        assert(pool.prepare_slot_write(0, 0, 2048));
        const int32_t orig_b0 = pool.slot_phys_id(0, 0);
        const int32_t orig_b1 = pool.slot_phys_id(0, 1);
        auto* p0 = static_cast<uint8_t*>(pool.block_layer_ptr(orig_b0, 0));
        auto* p1 = static_cast<uint8_t*>(pool.block_layer_ptr(orig_b1, 0));
        std::memset(p0, 0xAA, g.layer_block_bytes());
        std::memset(p1, 0xBB, g.layer_block_bytes());

        assert(pool.publish_prefix_blocks(0, ctx, toks.data(), toks.size()) == 2);
        assert(pool.try_attach_shared_prefix(1, ctx, toks.data(), toks.size()) == 2);
        assert(pool.phys_refcount(orig_b1) == 3); // slot 0 + slot 1 + cache

        // Unaligned write inside block 1 on slot 1 MUST COW-detach block 1 only!
        assert(pool.prepare_slot_write(1, 1500, 1600));
        assert(pool.slot_phys_id(1, 0) == orig_b0); // block 0 stays shared!
        const int32_t new_b1 = pool.slot_phys_id(1, 1);
        assert(new_b1 != orig_b1);
        assert(pool.phys_refcount(orig_b1) == 2); // slot 0 + cache
        assert(pool.phys_refcount(new_b1) == 1);  // private to slot 1

        // Detached copy preserved original bytes before mutation.
        auto* p1_copy = static_cast<uint8_t*>(pool.block_layer_ptr(new_b1, 0));
        assert(p1_copy[0] == 0xBB && p1_copy[g.layer_block_bytes() - 1] == 0xBB);
        std::memset(p1_copy, 0xCC, 128);
        assert(p1[0] == 0xBB); // original shared block completely untouched!

        const auto st = pool.stats();
        assert(st.cow_detaches == 1);
        assert(st.cow_bytes_copied == g.bundle_bytes());
    }
    assert(be.live.empty());
    std::printf("[PASS] COW detach on unaligned write\n");
}

void test_prepare_restore_partial_and_full_miss() {
    CpuBackend be;
    const auto g = make_geom(3, 2);
    auto toks_a = make_tokens(2048, 1000);
    auto toks_partial = make_tokens(3072, 1000);
    auto toks_miss = make_tokens(2048, 9000);
    for (size_t i = 1024; i < toks_partial.size(); ++i) toks_partial[i] += 20000;
    const Q4KvBlockPool::KeyContext ctx{1024, 0x0202, 0, 4242ULL};

    {
        Q4KvBlockPool pool(be, g, 2, 8, 8);
        assert(pool.prepare_slot_write(0, 0, 2048));
        const int32_t a0 = pool.slot_phys_id(0, 0);
        const int32_t a1 = pool.slot_phys_id(0, 1);
        for (int layer = 0; layer < g.num_qsa_layers; ++layer) {
            std::memset(pool.block_layer_ptr(a0, layer), 0x50 + layer, g.layer_block_bytes());
            std::memset(pool.block_layer_ptr(a1, layer), 0x70 + layer, g.layer_block_bytes());
        }
        assert(pool.publish_prefix_blocks(0, ctx, toks_a.data(), toks_a.size()) == 2);

        // A restores into the second slot as two shared blocks.
        assert(pool.prepare_restore(1, ctx, toks_a.data(), toks_a.size()) == 2);
        assert(pool.slot_phys_id(1, 0) == a0 && pool.slot_phys_id(1, 1) == a1);
        assert(pool.phys_refcount(a0) == 3 && pool.phys_refcount(a1) == 3);

        // Partial B keeps only block zero shared and allocates the missing tail.
        assert(pool.prepare_restore(1, ctx, toks_partial.data(), toks_partial.size()) == 1);
        assert(pool.slot_num_blocks(1) == 3);
        assert(pool.slot_phys_id(1, 0) == a0);
        assert(pool.slot_phys_id(1, 1) != a1);
        assert(pool.phys_refcount(a0) == 3);
        assert(pool.phys_refcount(a1) == 2);
        for (size_t b = 1; b < 3; ++b) {
            const int32_t pid = pool.slot_phys_id(1, static_cast<int>(b));
            for (int layer = 0; layer < g.num_qsa_layers; ++layer)
                std::memset(pool.block_layer_ptr(pid, layer), static_cast<int>(0x90 + b + layer), g.layer_block_bytes());
        }

        // Reattaching A must not disturb either published A plane.
        assert(pool.prepare_restore(1, ctx, toks_a.data(), toks_a.size()) == 2);
        for (int layer = 0; layer < g.num_qsa_layers; ++layer) {
            const auto* p0 = static_cast<const uint8_t*>(pool.block_layer_ptr(a0, layer));
            const auto* p1 = static_cast<const uint8_t*>(pool.block_layer_ptr(a1, layer));
            assert(std::all_of(p0, p0 + g.layer_block_bytes(),
                               [&](uint8_t v) { return v == uint8_t(0x50 + layer); }));
            assert(std::all_of(p1, p1 + g.layer_block_bytes(),
                               [&](uint8_t v) { return v == uint8_t(0x70 + layer); }));
        }

        // A sub-block prompt (17 tokens) can never attach a 1024-token block: it is a full
        // miss, releases the old attachment and allocates exactly one private block.
        auto toks_sub = make_tokens(17, 1000);
        assert(pool.prepare_restore(1, ctx, toks_sub.data(), toks_sub.size()) == 0);
        assert(pool.slot_num_blocks(1) == 1);
        assert(pool.slot_phys_id(1, 0) != a0);
        assert(pool.phys_refcount(a0) == 2 && pool.phys_refcount(a1) == 2);

        // A full miss releases the old attachment before allocating replacement blocks.
        assert(pool.prepare_restore(1, ctx, toks_miss.data(), toks_miss.size()) == 0);
        assert(pool.slot_num_blocks(1) == 2);
        assert(pool.slot_phys_id(1, 0) != a0 && pool.slot_phys_id(1, 1) != a1);
        assert(pool.phys_refcount(a0) == 2 && pool.phys_refcount(a1) == 2);
        for (size_t b = 0; b < 2; ++b) {
            const int32_t pid = pool.slot_phys_id(1, static_cast<int>(b));
            for (int layer = 0; layer < g.num_qsa_layers; ++layer)
                std::memset(pool.block_layer_ptr(pid, layer), 0xB0 + layer, g.layer_block_bytes());
        }
        assert(pool.prepare_restore(1, ctx, toks_a.data(), toks_a.size()) == 2);
        for (int layer = 0; layer < g.num_qsa_layers; ++layer) {
            const auto* p0 = static_cast<const uint8_t*>(pool.block_layer_ptr(a0, layer));
            const auto* p1 = static_cast<const uint8_t*>(pool.block_layer_ptr(a1, layer));
            assert(std::all_of(p0, p0 + g.layer_block_bytes(),
                               [&](uint8_t v) { return v == uint8_t(0x50 + layer); }));
            assert(std::all_of(p1, p1 + g.layer_block_bytes(),
                               [&](uint8_t v) { return v == uint8_t(0x70 + layer); }));
        }
        pool.release_slot(0);
        pool.release_slot(1);
    }
    assert(be.live.empty());
    assert(be.alloc_count == be.free_count);
    std::printf("[PASS] prepare_restore partial/full miss and shared-plane preservation\n");
}

void test_eviction_safety_and_collision_witness() {
    CpuBackend be;
    const auto g = make_geom(2, 2);
    const auto toks_a = make_tokens(2048, 1);
    auto toks_b = toks_a;
    toks_b[512] = 999999; // differs inside block 0 -> must miss!
    const Q4KvBlockPool::KeyContext ctx{1024, 0x0202, 0, 1ULL};

    {
        Q4KvBlockPool pool(be, g, 4, 16, 16);
        assert(pool.prepare_slot_write(0, 0, 2048));
        assert(pool.publish_prefix_blocks(0, ctx, toks_a.data(), toks_a.size()) == 2);

        // Collision / changed token MUST miss cleanly (0 blocks attached).
        assert(pool.try_attach_shared_prefix(1, ctx, toks_b.data(), toks_b.size()) == 0);
        // Active slot 0 holds refcount 2 -> evict_unused_cached MUST evict 0 blocks!
        assert(pool.evict_unused_cached(10) == 0);
        assert(pool.stats().cached_entries == 2);

        // Release slot 0 -> refcount drops to 1 (cache-only). Now eviction succeeds!
        pool.release_slot(0);
        assert(pool.evict_unused_cached(1) == 1);
        assert(pool.stats().cached_entries == 1);
        assert(pool.evict_unused_cached(10) == 1);
        assert(pool.stats().cached_entries == 0);
        assert(pool.stats().free_list_blocks == 2);
        assert(pool.trim_free_blocks() == 2);
        assert(be.live.empty());
    }
    assert(be.live.empty());
    std::printf("[PASS] eviction safety & collision witness\n");
}

void test_streaming_vram_bound_and_rollback() {
    CpuBackend be;
    const auto g = make_geom(2, 2);
    const int kResBlocks = 24;
    const size_t n_lay = static_cast<size_t>(g.num_qsa_layers);

    // 1. Cold single-jump write 0 -> 64K must never allocate > kResBlocks VRAM blocks.
    {
        Q4KvBlockPool pool(be, g, 1, 128, 0);
        const int end_pos = 64 * 1024;
        const int end_blk = (end_pos - 1) >> Q4KvBlockGeom::kBlockShift;
        (void)pool.demote_cold_blocks(0, kResBlocks, end_blk, 1);
        assert(pool.ensure_slot_blocks_streaming(0, end_pos, kResBlocks, 1));
        assert(!pool.prepare_slot_write(0, 0, end_pos));
        assert(pool.slot_num_blocks(0) == 64);
        assert(pool.stats().vram_allocated_blocks == static_cast<size_t>(kResBlocks));
        assert(pool.stats().host_allocated_blocks == 40);
        assert(be.alloc_count == static_cast<size_t>(kResBlocks) * n_lay);
        assert(be.host_alloc_count == 40u * n_lay);
        assert(!pool.is_host_block(pool.slot_phys_id(0, 0)));  // sink pinned in VRAM
        for (int b = 1; b < 41; ++b) assert(pool.is_host_block(pool.slot_phys_id(0, b)));
        for (int b = 41; b < 64; ++b) assert(!pool.is_host_block(pool.slot_phys_id(0, b)));
        pool.release_slot(0);
    }
    assert(be.live.empty() && be.live_host.empty());
    assert(be.alloc_count == be.free_count);
    assert(be.host_alloc_count == be.host_free_count);

    // 2. Incremental growth 24K -> 46K -> 64K reuses demoted VRAM blocks without overshoot.
    {
        const size_t vram_base = be.alloc_count;
        Q4KvBlockPool pool(be, g, 1, 128, 0);
        auto step_write = [&](int s, int e) {
            const int end_blk = (e - 1) >> Q4KvBlockGeom::kBlockShift;
            (void)pool.demote_cold_blocks(0, kResBlocks, end_blk, 1);
            (void)pool.ensure_slot_blocks_streaming(0, e, kResBlocks, 1);
            (void)pool.prepare_slot_write(0, s, e);
            assert(pool.stats().vram_allocated_blocks <= static_cast<size_t>(kResBlocks));
            assert((be.alloc_count - vram_base) <= static_cast<size_t>(kResBlocks) * n_lay);
        };
        step_write(0, 24 * 1024);
        assert(pool.stats().host_allocated_blocks == 0);
        step_write(24 * 1024, 46 * 1024);
        assert(pool.count_slot_host_blocks(0) == 22);
        step_write(46 * 1024, 64 * 1024);
        assert(pool.count_slot_host_blocks(0) == 40);
        assert(pool.stats().vram_allocated_blocks == static_cast<size_t>(kResBlocks));
        pool.release_slot(0);
    }
    assert(be.live.empty() && be.live_host.empty());

    // 3. Mid-loop alloc_host_block failure in demote_cold_blocks rolls back cleanly with sync().
    {
        Q4KvBlockPool pool(be, g, 1, 64, 0);
        assert(pool.ensure_slot_blocks_streaming(0, 24 * 1024, kResBlocks, 1));
        const size_t sync_before = be.sync_count;
        // Allow exactly 1 host block (n_lay allocs), fail on the 2nd.
        be.fail_host_after = static_cast<int>(be.host_alloc_count + n_lay);
        bool threw = false;
        try {
            (void)pool.demote_cold_blocks(0, kResBlocks, 30, 1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        be.fail_host_after = -1;
        assert(threw);
        assert(be.sync_count > sync_before);
        // No block was switched to host and the rolled-back host block is reusable.
        assert(pool.count_slot_host_blocks(0) == 0);
        assert(pool.demote_cold_blocks(0, kResBlocks, 30, 1) == 7);
        assert(pool.count_slot_host_blocks(0) == 7);
        pool.release_slot(0);
    }
    assert(be.live.empty() && be.live_host.empty());
    assert(be.alloc_count == be.free_count);
    assert(be.host_alloc_count == be.host_free_count);
    std::printf("[PASS] streaming VRAM bound, incremental growth, and demote rollback\n");
}

void test_kv_zerocopy_prefix_cli_guard() {
    auto throws_rt = [](auto fn) {
        try {
            fn();
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };

    // Disabled or non-Qwen4 never throws.
    assert(!throws_rt([] { xe2::q4_check_kv_zerocopy_prefix_supported(false, true, true, 3, 8); }));
    assert(!throws_rt([] { xe2::q4_check_kv_zerocopy_prefix_supported(true, false, true, 3, 8); }));

    // Valid Qwen4 ZC combinations: multi-slot without speculation, or serial with/without MTP.
    assert(!throws_rt([] { xe2::q4_check_kv_zerocopy_prefix_supported(true, true, false, 0, 8); }));
    assert(!throws_rt([] { xe2::q4_check_kv_zerocopy_prefix_supported(true, true, false, 0, 1); }));
    assert(!throws_rt([] { xe2::q4_check_kv_zerocopy_prefix_supported(true, true, false, 3, 1); }));

    // Rejected: --dflash at any concurrency, and --mtp-k > 0 with --max-concurrent > 1.
    assert(throws_rt([] { xe2::q4_check_kv_zerocopy_prefix_supported(true, true, true, 0, 1); }));
    assert(throws_rt([] { xe2::q4_check_kv_zerocopy_prefix_supported(true, true, true, 0, 4); }));
    assert(throws_rt([] { xe2::q4_check_kv_zerocopy_prefix_supported(true, true, true, 2, 4); }));
    assert(throws_rt([] { xe2::q4_check_kv_zerocopy_prefix_supported(true, true, false, 2, 4); }));
    std::printf("[PASS] XE_KV_ZEROCOPY_PREFIX CLI compatibility guard\n");
}

} // namespace

int main() {
    test_geometry();
    test_zerocopy_c8_32k_sharing();
    test_cow_detach_on_unaligned_write();
    test_prepare_restore_partial_and_full_miss();
    test_eviction_safety_and_collision_witness();
    test_streaming_vram_bound_and_rollback();
    test_kv_zerocopy_prefix_cli_guard();
    std::printf("[ALL PASS] test_qwen4_kv_block_table_cpu\n");
    return 0;
}
