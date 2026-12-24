// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// ASan/UBSan + zero-hot-alloc + randomized stress tests for xe2::core::PagedKvTable.

#include "xe_core/paged_kv_table.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

std::atomic<bool> g_track_alloc{false};
std::atomic<size_t> g_alloc_count{0};

} // namespace

void* operator new(std::size_t n) {
    if (g_track_alloc.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(n == 0 ? 1 : n);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using xe2::core::PagedKvGeom;
using xe2::core::PagedKvKeyContext;
using xe2::core::PagedKvTable;

struct MemBackend {
    struct Alloc {
        std::vector<uint8_t> data;
    };
    std::map<void*, std::unique_ptr<Alloc>> live;
    size_t allocs = 0;
    size_t frees = 0;
    size_t d2ds = 0;
    size_t syncs = 0;
    bool fail_next_alloc = false;
    bool fail_next_d2d = false;
    bool fail_next_sync = false;
    int d2d_fail_after = -1;
    int alloc_fail_after = -1;
    bool track_map = true;

    void* alloc_block(size_t bytes) {
        if (fail_next_alloc || alloc_fail_after == 0) {
            fail_next_alloc = false;
            alloc_fail_after = -1;
            return nullptr;
        }
        if (alloc_fail_after > 0) --alloc_fail_after;
        auto a = std::make_unique<Alloc>();
        a->data.assign(bytes, 0);
        void* p = a->data.data();
        if (track_map) live.emplace(p, std::move(a));
        ++allocs;
        return p;
    }
    void free_block(void* ptr, size_t bytes) noexcept {
        if (!track_map) return;
        auto it = live.find(ptr);
        assert(it != live.end());
        assert(it->second->data.size() == bytes);
        live.erase(it);
        ++frees;
    }
    void d2d(void* dst, const void* src, size_t bytes) {
        if (fail_next_d2d || d2d_fail_after == 0) {
            fail_next_d2d = false;
            d2d_fail_after = -1;
            throw std::runtime_error("d2d injected failure");
        }
        if (d2d_fail_after > 0) --d2d_fail_after;
        std::memcpy(dst, src, bytes);
        ++d2ds;
    }
    void sync() {
        ++syncs;
        if (fail_next_sync) {
            fail_next_sync = false;
            throw std::runtime_error("sync injected failure");
        }
    }
};

struct PreallocBackend {
    std::vector<std::vector<uint8_t>> slab;
    std::vector<void*> free_ptrs;
    size_t d2ds = 0;
    size_t syncs = 0;

    PreallocBackend(size_t max_blocks, size_t bytes) {
        slab.resize(max_blocks);
        free_ptrs.reserve(max_blocks);
        for (size_t i = 0; i < max_blocks; ++i) {
            slab[i].assign(bytes, 0);
            free_ptrs.push_back(slab[i].data());
        }
    }
    void* alloc_block(size_t) {
        if (free_ptrs.empty()) return nullptr;
        void* p = free_ptrs.back();
        free_ptrs.pop_back();
        return p;
    }
    void free_block(void* ptr, size_t) noexcept { free_ptrs.push_back(ptr); }
    void d2d(void* dst, const void* src, size_t bytes) {
        std::memcpy(dst, src, bytes);
        ++d2ds;
    }
    void sync() { ++syncs; }
};

std::vector<int32_t> seq_tokens(size_t n, int32_t base) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = base + static_cast<int32_t>(i);
    return v;
}

void test_geom_and_validation() {
    bool threw = false;
    MemBackend be;
    try {
        PagedKvTable<MemBackend> bad(be, PagedKvGeom{1000, 4, 256}, 4, 8, 8);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    threw = false;
    try {
        PagedKvTable<MemBackend> bad(be, PagedKvGeom{16, 0, 256}, 4, 8, 8);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    PagedKvGeom g{1024, 13, 1024 * 2 * 128 * 2 * 2};
    assert(g.valid());
    assert(g.block_shift() == 10);
    assert(g.block_mask() == 1023);
    assert(g.bundle_bytes() == 13ULL * 1048576ULL);
    assert(g.blocks_for_tokens(0) == 0);
    assert(g.blocks_for_tokens(1) == 1);
    assert(g.blocks_for_tokens(1024) == 1);
    assert(g.blocks_for_tokens(1025) == 2);
    std::printf("[PASS] geometry & fail-closed validation\n");
}

void test_zero_heap_alloc_hot_paths() {
    const PagedKvGeom g{64, 4, 256};
    const int kSlots = 8, kBlocks = 16, kCached = 32;
    PreallocBackend be(128, g.layer_block_bytes);
    PagedKvTable<PreallocBackend> tbl(be, g, kSlots, kBlocks, kCached);
    const auto tok_a = seq_tokens(8 * 64, 100);
    const auto tok_b = seq_tokens(8 * 64, 900);
    const PagedKvKeyContext ctx{512, 1, 0, 0xABCDULL};
    std::vector<uint64_t> ptrs(static_cast<size_t>(kSlots) * kBlocks, 0);
    std::vector<int> sids = {0, 1, 2, 3, 4, 5, 6, 7};

    // Warm up & test every hot operational method with allocation tracking armed.
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_alloc.store(true, std::memory_order_release);

    assert(tbl.prepare_slot_write(0, 0, 512));
    assert(tbl.publish_prefix_blocks(0, ctx, tok_a.data(), tok_a.size()) == 8);
    for (int s = 1; s < kSlots; ++s) {
        assert(tbl.try_attach_shared_prefix(s, ctx, tok_a.data(), tok_a.size()) == 8);
        assert(tbl.prepare_slot_write(s, 512, 576));
    }
    assert(tbl.prepare_slot_write(1, 100, 110)); // COW detach on shared block
    assert(!tbl.prepare_slot_write(1, 110, 120)); // Exclusive write (no detach/change)
    assert(!tbl.ensure_slot_blocks(1, 512));
    assert(tbl.try_attach_shared_prefix(2, ctx, tok_b.data(), tok_b.size()) == 0);
    tbl.fill_layer_ptr_table(0, sids.data(), kSlots, ptrs.data());
    (void)tbl.take_slot_dirty(0);
    (void)tbl.stats();
    for (int s = 0; s < kSlots; ++s) tbl.release_slot(s);
    assert(tbl.evict_unused_cached(32) == 8);
    assert(tbl.trim_free_blocks() > 0);

    g_track_alloc.store(false, std::memory_order_release);
    assert(g_alloc_count.load(std::memory_order_relaxed) == 0);
    std::printf("[PASS] zero heap allocations across all operational paths\n");
}

void test_backward_shift_hash_and_exception_safety() {
    const PagedKvGeom g{16, 3, 64};
    MemBackend be;
    PagedKvKeyContext ctx{16, 2, 1, 777ULL};
    {
        PagedKvTable<MemBackend> tbl(be, g, 4, 8, 8);
        // Churn 2,000 distinct prefixes through an 8-entry open-addressing table to verify zero tombstone buildup.
        for (int i = 0; i < 2000; ++i) {
            const auto toks = seq_tokens(16, i * 100 + 1);
            assert(tbl.prepare_slot_write(0, 0, 16));
            assert(tbl.publish_prefix_blocks(0, ctx, toks.data(), toks.size()) == 1);
            assert(tbl.try_attach_shared_prefix(1, ctx, toks.data(), toks.size()) == 1);
            tbl.release_slot(0);
            tbl.release_slot(1);
            assert(tbl.evict_unused_cached(1) == 1);
            assert(tbl.stats().cached_entries == 0);
        }
        // Check self-attach preserves refcount & data.
        const auto toks = seq_tokens(32, 42);
        assert(tbl.prepare_slot_write(0, 0, 32));
        assert(tbl.publish_prefix_blocks(0, ctx, toks.data(), toks.size()) == 2);
        const int32_t b0 = tbl.slot_phys_id(0, 0);
        assert(tbl.try_attach_shared_prefix(0, ctx, toks.data(), toks.size()) == 2);
        assert(tbl.slot_phys_id(0, 0) == b0);
        assert(tbl.phys_refcount(b0) == 2);

        // Injected alloc failure rolls back partial layer allocations with zero leak.
        be.fail_next_alloc = true;
        bool caught = false;
        try {
            (void)tbl.prepare_slot_write(1, 0, 16);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        assert(caught);
        // Injected d2d failure during COW keeps original block attached & frees fresh block to free list.
        assert(tbl.try_attach_shared_prefix(1, ctx, toks.data(), toks.size()) == 2);
        be.fail_next_d2d = true;
        caught = false;
        try {
            (void)tbl.prepare_slot_write(1, 0, 16);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        assert(caught);
        assert(tbl.slot_phys_id(1, 0) == b0);
        assert(tbl.phys_refcount(b0) == 3);

        // Trim free blocks and verify reallocation from trimmed_ids_ works cleanly.
        tbl.release_slot(1);
        tbl.release_slot(0);
        assert(tbl.evict_unused_cached(8) == 2);
        const size_t trimmed = tbl.trim_free_blocks();
        assert(trimmed > 0);
        assert(be.live.empty());
        assert(tbl.prepare_slot_write(2, 0, 32));
        assert(tbl.slot_num_blocks(2) == 2);
        tbl.release_slot(2);
    }
    assert(be.live.empty());
    assert(be.allocs == be.frees);
    std::printf("[PASS] backward-shift hash churn, self-attach, trim recycle & exception safety\n");
}

void test_cow_failure_drains_and_retry() {
    const PagedKvGeom g{16, 3, 64};
    MemBackend be;
    {
        PagedKvTable<MemBackend> tbl(be, g, 2, 4, 4);
        const auto toks = seq_tokens(32, 500);
        const PagedKvKeyContext ctx{16, 1, 0, 0xC0AULL};

        assert(tbl.prepare_slot_write(0, 0, 32));
        assert(tbl.publish_prefix_blocks(0, ctx, toks.data(), toks.size()) == 2);
        assert(tbl.try_attach_shared_prefix(1, ctx, toks.data(), toks.size()) == 2);
        const int32_t shared0 = tbl.slot_phys_id(1, 0);
        const int32_t shared1 = tbl.slot_phys_id(1, 1);
        assert(tbl.phys_refcount(shared0) == 3 && tbl.phys_refcount(shared1) == 3);
        for (int layer = 0; layer < 3; ++layer) {
            std::memset(tbl.block_layer_ptr(shared0, layer), 0x30 + layer, 64);
            std::memset(tbl.block_layer_ptr(shared1, layer), 0x40 + layer, 64);
        }
        (void)tbl.take_slot_dirty(1);

        // The fourth copy is the first layer of the second shared block. Growth has
        // already appended a third block, so the failed attempt must stay dirty.
        be.d2d_fail_after = 3;
        bool caught = false;
        try {
            (void)tbl.prepare_slot_write(1, 0, 48);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        assert(caught);
        assert(tbl.slot_phys_id(1, 0) == shared0);
        assert(tbl.slot_phys_id(1, 1) == shared1);
        assert(tbl.phys_refcount(shared0) == 3 && tbl.phys_refcount(shared1) == 3);
        assert(tbl.take_slot_dirty(1));

        // A post-copy sync failure follows the same drain path, but nothing was
        // published or mutated in the slot row: the unchanged row stays clean.
        be.fail_next_sync = true;
        caught = false;
        try {
            (void)tbl.prepare_slot_write(1, 0, 48);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        assert(caught);
        assert(tbl.slot_phys_id(1, 0) == shared0);
        assert(tbl.slot_phys_id(1, 1) == shared1);
        assert(!tbl.take_slot_dirty(1));

        assert(tbl.prepare_slot_write(1, 0, 48));
        const int32_t cow0 = tbl.slot_phys_id(1, 0);
        const int32_t cow1 = tbl.slot_phys_id(1, 1);
        assert(cow0 != shared0 && cow1 != shared1);
        assert(tbl.phys_refcount(cow0) == 1 && tbl.phys_refcount(cow1) == 1);
        assert(tbl.phys_refcount(shared0) == 2 && tbl.phys_refcount(shared1) == 2);
        for (int layer = 0; layer < 3; ++layer) {
            assert(static_cast<const uint8_t*>(tbl.block_layer_ptr(cow0, layer))[0] == uint8_t(0x30 + layer));
            assert(static_cast<const uint8_t*>(tbl.block_layer_ptr(cow1, layer))[0] == uint8_t(0x40 + layer));
        }
        tbl.release_slot(0);
        tbl.release_slot(1);
    }
    assert(be.live.empty());

    // A late growth allocation failure (after the first block's three layer allocations)
    // leaves the already-appended block in the row, and the slot stays dirty.
    MemBackend be2;
    {
        PagedKvTable<MemBackend> growth(be2, g, 1, 4, 4);
        (void)growth.take_slot_dirty(0);
        be2.alloc_fail_after = 3;
        bool caught = false;
        try {
            (void)growth.prepare_slot_write(0, 0, 32);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        assert(caught);
        assert(growth.slot_num_blocks(0) == 1);
        assert(growth.take_slot_dirty(0));
        assert(growth.prepare_slot_write(0, 0, 32));
        assert(growth.slot_num_blocks(0) == 2);
        growth.release_slot(0);
    }
    assert(be2.live.empty());
    std::printf("[PASS] COW copy/sync/growth failure drain, dirty state and retry\n");
}

void test_randomized_stress() {
    const PagedKvGeom g{16, 4, 64};
    constexpr int kSlots = 6;
    constexpr int kBlocks = 12;
    constexpr int kCached = 24;
    const std::vector<std::vector<int32_t>> corpus = {
        seq_tokens(12 * 16, 1000),
        seq_tokens(12 * 16, 2000),
        seq_tokens(12 * 16, 3000),
        seq_tokens(12 * 16, 4000),
    };
    std::vector<int32_t> mixed(corpus[0].begin(), corpus[0].end());
    for (size_t i = 4 * 16; i < mixed.size(); ++i) mixed[i] = 9000 + static_cast<int32_t>(i);
    const std::vector<const std::vector<int32_t>*> prompts = {&corpus[0], &corpus[1], &corpus[2], &corpus[3], &mixed};

    std::mt19937 rng(0xC0FFEE42u);
    for (int trial = 0; trial < 200; ++trial) {
        MemBackend be;
        PagedKvTable<MemBackend> tbl(be, g, kSlots, kBlocks, kCached);
        const PagedKvKeyContext ctx{64, 1, static_cast<uint8_t>(trial & 1), static_cast<uint64_t>(trial + 1)};
        // Track expected logical block bytes written per (slot, block) (-1 = unwritten).
        std::vector<std::vector<int>> expected(kSlots, std::vector<int>(kBlocks, -1));
        std::vector<int> prompt_of(kSlots, -1);

        for (int op = 0; op < 500; ++op) {
            const int s = static_cast<int>(rng() % kSlots);
            const int act = static_cast<int>(rng() % 8);
            if (act == 0) {
                const int n_tok = static_cast<int>((rng() % (kBlocks * 16)) + 1);
                tbl.ensure_slot_blocks(s, n_tok);
            } else if (act == 1 || act == 2) {
                const int start = static_cast<int>(rng() % (kBlocks * 16));
                const int end = std::min(kBlocks * 16, start + static_cast<int>((rng() % 40) + 1));
                tbl.prepare_slot_write(s, start, end);
                const uint8_t tag = static_cast<uint8_t>((s + 1) * 17 + (op & 7));
                for (size_t b = static_cast<size_t>(start) >> 4; b <= static_cast<size_t>(end - 1) >> 4; ++b) {
                    const int32_t pid = tbl.slot_phys_id(s, b);
                    assert(pid >= 0 && tbl.phys_refcount(pid) == 1);
                    std::memset(tbl.block_layer_ptr(pid, 0), tag, 16);
                    expected[static_cast<size_t>(s)][b] = static_cast<int>(tag);
                }
            } else if (act == 3) {
                const int pi = static_cast<int>(rng() % prompts.size());
                const size_t len = (static_cast<size_t>(rng() % 8) + 1u) * 16u;
                tbl.prepare_slot_write(s, 0, static_cast<int>(len));
                prompt_of[static_cast<size_t>(s)] = pi;
                (void)tbl.publish_prefix_blocks(s, ctx, prompts[static_cast<size_t>(pi)]->data(), len);
            } else if (act == 4) {
                const int pi = static_cast<int>(rng() % prompts.size());
                const size_t len = (static_cast<size_t>(rng() % kBlocks) + 1u) * 16u;
                const size_t got = tbl.try_attach_shared_prefix(s, ctx, prompts[static_cast<size_t>(pi)]->data(), len);
                if (got > 0) {
                    prompt_of[static_cast<size_t>(s)] = pi;
                    for (size_t b = 0; b < got; ++b) {
                        const auto* p = static_cast<const uint8_t*>(tbl.block_layer_ptr(tbl.slot_phys_id(s, b), 0));
                        expected[static_cast<size_t>(s)][b] = static_cast<int>(p[0]);
                    }
                    for (size_t b = got; b < kBlocks; ++b) expected[static_cast<size_t>(s)][b] = -1;
                }
            } else if (act == 5) {
                tbl.release_slot(s);
                std::fill(expected[static_cast<size_t>(s)].begin(), expected[static_cast<size_t>(s)].end(), -1);
            } else if (act == 6) {
                (void)tbl.evict_unused_cached(static_cast<size_t>((rng() % 6) + 1));
            } else {
                (void)tbl.trim_free_blocks();
            }

            // Full accounting invariant verification after every single op.
            const auto st = tbl.stats();
            size_t refs = 0;
            std::set<int32_t> distinct_slot_pids;
            for (int ss = 0; ss < kSlots; ++ss) {
                const size_t nblk = tbl.slot_num_blocks(ss);
                refs += nblk;
                for (size_t b = 0; b < nblk; ++b) {
                    const int32_t pid = tbl.slot_phys_id(ss, b);
                    assert(pid >= 0 && tbl.phys_refcount(pid) >= 1);
                    distinct_slot_pids.insert(pid);
                    const auto* p = static_cast<const uint8_t*>(tbl.block_layer_ptr(pid, 0));
                    assert(p != nullptr);
                    const int exp = expected[static_cast<size_t>(ss)][b];
                    if (exp >= 0) assert(p[0] == static_cast<uint8_t>(exp));
                }
            }
            assert(st.total_slot_refs == refs);
            assert(st.unique_slot_blocks == distinct_slot_pids.size());
            assert(st.shared_slot_refs_saved == refs - distinct_slot_pids.size());
            assert(st.unique_phys_blocks + st.free_list_blocks == st.total_allocated_blocks);
            assert(st.unique_phys_blocks >= st.unique_slot_blocks);
            assert(st.cached_entries <= static_cast<size_t>(kCached));
            assert(st.live_vram_bytes == st.unique_phys_blocks * g.bundle_bytes());
        }

        for (int s = 0; s < kSlots; ++s) tbl.release_slot(s);
        (void)tbl.evict_unused_cached(kCached);
        assert(tbl.stats().unique_phys_blocks == 0);
        assert(tbl.stats().cached_entries == 0);
        (void)tbl.trim_free_blocks();
        assert(be.live.empty());
        assert(be.allocs == be.frees);
    }
    std::printf("[PASS] randomized stress (200 x 500 ops = 100,000 ops, 0 leaks, 0 corruption)\n");
}

} // namespace

int main() {
    test_geom_and_validation();
    test_zero_heap_alloc_hot_paths();
    test_backward_shift_hash_and_exception_safety();
    test_cow_failure_drains_and_retry();
    test_randomized_stress();
    std::printf("[ALL PASS] test_paged_kv_table_asan_cpu\n");
    return 0;
}
