// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only VRAM radix-cache test. The first half uses an injectable host-memory backend; the second
// half runs the production L0Runtime VMEM leasing path against a strict GPU-free Level Zero mock.
#include "../src/qwen4_vram_radix_cache.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using xe2::GdnStateDtype;
using xe2::Q4KvLayout;
using xe2::Q4KvQuant;
using xe2::Q4VramRadixCache;

using Key = Q4VramRadixCache::Key;
using Slice = Q4VramRadixCache::Slice;

Key test_key(uint64_t chain, uint32_t block = 0,
             Q4KvLayout layout = Q4KvLayout::symmetric(Q4KvQuant::Int8),
             GdnStateDtype dtype = GdnStateDtype::F32, uint64_t model = 77) {
    return Q4VramRadixCache::key_for(chain, block, layout, dtype, model);
}

std::vector<int32_t> test_tokens(int32_t base = 1000, int32_t last = 0) {
    std::vector<int32_t> tokens(1024);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = base + static_cast<int32_t>(i);
    tokens.back() = last;
    return tokens;
}

std::vector<Slice> make_slices(std::vector<std::vector<uint8_t>>& bufs) {
    std::vector<Slice> out;
    out.reserve(bufs.size());
    for (auto& b : bufs) out.push_back({b.data(), b.size()});
    return out;
}

void fill_pattern(std::vector<std::vector<uint8_t>>& bufs, uint8_t seed = 17) {
    uint32_t x = seed;
    for (auto& b : bufs) {
        for (auto& v : b) {
            x = x * 1664525u + 1013904223u;
            v = static_cast<uint8_t>(x >> 24);
        }
    }
}

struct MockBackend final : Q4VramRadixCache::ChunkBackend {
    explicit MockBackend(size_t chunk_bytes = 64, size_t slots = 8)
        : chunk_bytes_(chunk_bytes), memory_(slots, std::vector<uint8_t>(chunk_bytes)), active_(slots, 0) {}

    struct PendingCopy {
        void* dst;
        const void* src;
        size_t bytes;
    };

    size_t chunk_bytes_;
    std::vector<std::vector<uint8_t>> memory_;
    std::vector<uint8_t> active_;
    std::vector<PendingCopy> pending_;
    xe2::L0Runtime::VmemReclaim callback_;
    size_t lease_calls = 0;
    size_t lease_refuse_after = SIZE_MAX;
    size_t release_calls = 0;
    size_t sync_calls = 0;
    size_t append_calls = 0;
    size_t throw_on_lease_call = 0;
    bool fail_next_append = false;
    bool fail_next_release = false;
    bool fail_next_sync = false;
    std::vector<int> lease_history;

    size_t active_count() const {
        return static_cast<size_t>(std::count(active_.begin(), active_.end(), uint8_t{1}));
    }

    std::optional<Q4VramRadixCache::Lease> lease(size_t reserve) override {
        ++lease_calls;
        if (throw_on_lease_call == lease_calls) {
            throw_on_lease_call = 0;
            throw std::runtime_error("injected lease failure");
        }
        const size_t free_slots = active_.size() - active_count();
        if (free_slots <= reserve || lease_calls > lease_refuse_after) return std::nullopt;
        for (size_t i = 0; i < active_.size(); ++i) {
            if (active_[i]) continue;
            active_[i] = 1;
            lease_history.push_back(static_cast<int>(i));
            return Q4VramRadixCache::Lease{static_cast<int>(i), memory_[i].data(), memory_[i].size()};
        }
        return std::nullopt;
    }

    bool release(int slot) override {
        ++release_calls;
        if (fail_next_release) {
            fail_next_release = false;
            return false;
        }
        if (slot < 0 || static_cast<size_t>(slot) >= active_.size() || active_[static_cast<size_t>(slot)] == 0) return false;
        active_[static_cast<size_t>(slot)] = 0;
        return true;
    }

    void d2d(void* dst, const void* src, size_t n) override {
        ++append_calls;
        if (fail_next_append) {
            fail_next_append = false;
            throw std::runtime_error("injected append failure");
        }
        pending_.push_back({dst, src, n});
    }

    void sync() override {
        if (fail_next_sync) {
            fail_next_sync = false;
            throw std::runtime_error("injected sync failure");
        }
        for (const auto& c : pending_) std::memcpy(c.dst, c.src, c.bytes);
        pending_.clear();
        ++sync_calls;
    }

    void set_reclaim_callback(xe2::L0Runtime::VmemReclaim cb) override { callback_ = std::move(cb); }
};

void test_mock_backend_cache() {
    {
        MockBackend backend(64, 8);
        Q4VramRadixCache cache(backend);
        assert(cache.enabled());
        assert(backend.callback_);

        const Key key = test_key(1234);
        auto tokens = test_tokens();
        std::vector<std::vector<uint8_t>> src = {
            std::vector<uint8_t>(5), std::vector<uint8_t>(61), std::vector<uint8_t>(7),
            std::vector<uint8_t>(80), std::vector<uint8_t>(3)
        };
        fill_pattern(src);
        auto src_slices = make_slices(src);
        assert(cache.store(key, tokens, src_slices, false));
        assert(cache.size() == 1);
        assert(cache.leased_chunks() == 3); // 156 bytes packed across three 64-byte whole leases
        assert(backend.active_count() == 3);

        std::vector<std::vector<uint8_t>> dst = {
            std::vector<uint8_t>(5), std::vector<uint8_t>(61), std::vector<uint8_t>(7),
            std::vector<uint8_t>(80), std::vector<uint8_t>(3)
        };
        auto dst_slices = make_slices(dst);
        assert(cache.restore(key, tokens, dst_slices));
        assert(dst == src);

        auto collision = tokens;
        collision.back() ^= 0x55;
        assert(!cache.restore(key, collision, dst_slices));
        assert(!cache.store(key, collision, src_slices));

        const std::vector<std::pair<Key, const char*>> distinct = {
            {test_key(1235), "parent chain"}, {test_key(1234, 1), "block"},
            {test_key(1234, 0, Q4KvLayout::symmetric(Q4KvQuant::Int4)), "layout"},
            {test_key(1234, 0, Q4KvLayout::symmetric(Q4KvQuant::Int8), GdnStateDtype::BF16), "dtype"},
            {test_key(1234, 0, Q4KvLayout::symmetric(Q4KvQuant::Int8), GdnStateDtype::F32, 78), "model"}
        };
        for (const auto& kv : distinct) assert(!cache.restore(kv.first, tokens, dst_slices));

        // Fragment geometry is part of the witness: even exact tokens and key do not restore into a
        // differently fragmented destination. Null and zero-byte planes are rejected before any lease.
        std::vector<std::vector<uint8_t>> wrong = {std::vector<uint8_t>(66), std::vector<uint8_t>(90)};
        auto wrong_slices = make_slices(wrong);
        assert(!cache.restore(key, tokens, wrong_slices));
        std::vector<uint8_t> one(1);
        std::vector<Slice> bad_null{{nullptr, 1}};
        std::vector<Slice> bad_zero{{one.data(), 0}};
        std::vector<Slice> bad_overflow{{one.data(), SIZE_MAX}, {one.data(), 2}};
        assert(!cache.store(test_key(9000), tokens, bad_null));
        assert(!cache.store(test_key(9001), tokens, bad_zero));
        assert(!cache.store(test_key(9002), tokens, bad_overflow));

        // A duplicate exact store is a hit: it copies no bytes and upgrades pinning without a new lease.
        const size_t leases_before = cache.leased_chunks();
        const size_t syncs_before = backend.sync_calls;
        assert(cache.store(key, tokens, src_slices, true));
        assert(cache.leased_chunks() == leases_before);
        assert(backend.sync_calls == syncs_before);
    }

    {
        MockBackend backend(64, 8);
        Q4VramRadixCache cache(backend);
        auto tokens = test_tokens(2000, 3);
        std::vector<std::vector<uint8_t>> one(1, std::vector<uint8_t>(8, 0xA5));
        auto slices = make_slices(one);
        const Key cold_a = test_key(10), cold_b = test_key(11), pinned = test_key(12);
        assert(cache.store(cold_a, tokens, slices));
        assert(cache.store(cold_b, tokens, slices));
        assert(cache.store(pinned, tokens, slices, true));

        // An exact duplicate store is also a hit and moves cold_a behind cold_b in the cold LRU.
        std::vector<std::vector<uint8_t>> out(1, std::vector<uint8_t>(8));
        auto out_slices = make_slices(out);
        assert(cache.store(cold_a, tokens, slices));
        assert(cache.reclaim(1) == 1);
        assert(!cache.restore(cold_b, tokens, out_slices));
        assert(cache.restore(cold_a, tokens, out_slices));

        // Cold victims go before pinned victims, and a large callback reclaim reaches 100% including pinned.
        assert(cache.reclaim(1) == 1);
        assert(!cache.restore(cold_a, tokens, out_slices));
        assert(cache.restore(pinned, tokens, out_slices));
        assert(backend.callback_(99) == 1);
        assert(cache.size() == 0);
        assert(cache.leased_chunks() == 0);
        assert(backend.active_count() == 0);
    }

    {
        // An unmap refusal invalidates its victim but must not strand unrelated cold pages.
        MockBackend backend(64, 3);
        Q4VramRadixCache cache(backend);
        auto tokens = test_tokens(4000, 3);
        std::vector<std::vector<uint8_t>> src(1, std::vector<uint8_t>(8, 0xA5));
        auto slices = make_slices(src);
        const Key cold_a = test_key(21), cold_b = test_key(22), pinned = test_key(23);
        assert(cache.store(cold_a, tokens, slices));
        assert(cache.store(cold_b, tokens, slices));
        assert(cache.store(pinned, tokens, slices, true));
        std::vector<std::vector<uint8_t>> out(1, std::vector<uint8_t>(8));
        auto out_slices = make_slices(out);
        backend.fail_next_release = true;
        assert(cache.reclaim(1) == 1);
        assert(!cache.restore(cold_a, tokens, out_slices));
        assert(!cache.restore(cold_b, tokens, out_slices));
        assert(cache.restore(pinned, tokens, out_slices));
        assert(backend.active_count() == 2);
        assert(cache.reclaim(1) == 1);
        assert(backend.active_count() == 1);
    }

    {
        MockBackend backend(64, 4);
        auto tokens = test_tokens(3000, 8);
        std::vector<std::vector<uint8_t>> src(1, std::vector<uint8_t>(8, 1));
        auto slices = make_slices(src);
        setenv("XE_NO_VRAM_RADIX_CACHE", "1", 1);
        Q4VramRadixCache disabled(backend);
        assert(!disabled.enabled());
        assert(!backend.callback_);
        assert(!disabled.store(test_key(44), tokens, slices));
        assert(!disabled.restore(test_key(44), tokens, slices));
        assert(backend.active_count() == 0);
        unsetenv("XE_NO_VRAM_RADIX_CACHE");
        Q4VramRadixCache enabled(backend);
        assert(enabled.enabled());
        assert(backend.callback_);
    }

    {
        MockBackend backend(64, 4);
        backend.lease_refuse_after = 1;
        Q4VramRadixCache cache(backend);
        auto tokens = test_tokens(4000, 1);
        std::vector<std::vector<uint8_t>> src(1, std::vector<uint8_t>(100, 2)); // needs two chunks
        auto slices = make_slices(src);
        assert(!cache.store(test_key(50), tokens, slices));
        assert(cache.size() == 0);
        assert(cache.leased_chunks() == 0);
        assert(backend.active_count() == 0);
    }

    {
        MockBackend backend(64, 4);
        Q4VramRadixCache cache(backend);
        auto tokens = test_tokens(5000, 1);
        std::vector<std::vector<uint8_t>> src = {std::vector<uint8_t>(70, 3), std::vector<uint8_t>(70, 4)};
        fill_pattern(src, 91);
        auto slices = make_slices(src);
        backend.fail_next_append = true;
        bool threw = false;
        try {
            (void)cache.store(test_key(60), tokens, slices);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
        assert(cache.size() == 0);
        assert(cache.leased_chunks() == 0);
        assert(backend.active_count() == 0); // successful drain permits every lease to be released

        assert(cache.store(test_key(60), tokens, slices));
        backend.fail_next_release = true;
        assert(cache.reclaim(1) == 0);
        assert(backend.active_count() == 3); // refusal cannot hand the still-mapped chunk out early
        assert(cache.leased_chunks() == 3);
        assert(!cache.restore(test_key(60), tokens, slices)); // a half-evicted/invalid victim is not a hit
        assert(cache.reclaim(1) == 3); // retryable metadata releases all chunks on the second attempt
        assert(cache.leased_chunks() == 0);
        assert(backend.active_count() == 0);
    }

    {
        MockBackend backend(64, 4);
        backend.throw_on_lease_call = 2; // first lease succeeds, second throws
        Q4VramRadixCache cache(backend);
        auto tokens = test_tokens(4500, 1);
        std::vector<std::vector<uint8_t>> src(1, std::vector<uint8_t>(100, 2)); // needs two chunks
        auto slices = make_slices(src);
        bool threw = false;
        try {
            (void)cache.store(test_key(55), tokens, slices);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
        assert(cache.size() == 0);
        assert(cache.leased_chunks() == 0);
        assert(backend.active_count() == 0); // the prior lease was released during delayed cleanup
    }

    {
        MockBackend backend(64, 4);
        {
            Q4VramRadixCache cache(backend);
            auto tokens = test_tokens(5500, 4);
            std::vector<std::vector<uint8_t>> src(1, std::vector<uint8_t>(8, 9));
            auto slices = make_slices(src);
            const Key key = test_key(65);
            assert(cache.store(key, tokens, slices));
            backend.fail_next_sync = true;
            bool threw = false;
            try {
                std::vector<std::vector<uint8_t>> dst(1, std::vector<uint8_t>(8));
                auto dst_slices = make_slices(dst);
                (void)cache.restore(key, tokens, dst_slices);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            assert(threw);
            assert(cache.size() == 0); // failed restore drain invalidates the witness
            assert(cache.leased_chunks() == 1);
            std::vector<std::vector<uint8_t>> dst(1, std::vector<uint8_t>(8));
            auto dst_slices = make_slices(dst);
            const size_t appends_after_invalidation = backend.append_calls;
            assert(!cache.restore(key, tokens, dst_slices));
            assert(!cache.store(key, tokens, slices));
            assert(backend.append_calls == appends_after_invalidation); // invalid metadata never reaches the copy path
            assert(backend.active_count() == 1);
        }
        assert(backend.active_count() == 1); // quarantined until backend/runtime teardown
    }

    {
        MockBackend backend(64, 4);
        {
            Q4VramRadixCache cache(backend);
            assert(backend.callback_);
        }
        assert(!backend.callback_); // destruction synchronously unregisters before releasing cache metadata
    }

    {
        MockBackend backend(64, 4);
        {
            Q4VramRadixCache cache(backend);
            auto tokens = test_tokens(6000, 2);
            std::vector<std::vector<uint8_t>> src(1, std::vector<uint8_t>(100, 7)); // two chunks
            auto slices = make_slices(src);
            backend.fail_next_sync = true;
            bool threw = false;
            try {
                (void)cache.store(test_key(70), tokens, slices);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            assert(threw);
            assert(cache.leased_chunks() == 2);
            assert(backend.active_count() == 2);
        }
        assert(backend.active_count() == 2); // failed-drain leases stay quarantined for backend/runtime teardown
    }

    std::puts("PASS: injectable backend scatter/gather, collisions, LRU, pinning, bypass, faults, and retry");
}

struct FakeCfg {
    bool has_mtp = false;
    int head_dim = 256;
    int indexer_head_dim = 128;
    int indexer_compress_ratio = 4;
};

struct FakeLayer {
    FakeLayer(bool linear, size_t tokens, size_t hkv, size_t krow, size_t vrow, size_t scale, size_t idx_bytes)
        : is_linear(linear) {
        if (linear) return;
        k_mem.resize(tokens * hkv * krow);
        v_mem.resize(tokens * hkv * vrow);
        ks_mem.resize(tokens * hkv * scale);
        vs_mem.resize(tokens * hkv * scale);
        idx_mem.resize(((tokens + 3) / 4) * idx_bytes);
        k_cache = k_mem.data();
        v_cache = v_mem.data();
        k_scale = ks_mem.data();
        v_scale = vs_mem.data();
        idx_k_pool = idx_mem.data();
    }
    bool is_linear = false;
    std::vector<uint8_t> k_mem, v_mem, ks_mem, vs_mem, idx_mem;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* k_scale = nullptr;
    void* v_scale = nullptr;
    void* idx_k_pool = nullptr;
};

struct FakeCopy {
    struct DmaUnwindGuard { explicit DmaUnwindGuard(FakeCopy&) {} };
    size_t uploaded = 0;
    size_t drain_calls = 0;
    size_t sync_calls = 0;
    void drain_deferred() { ++drain_calls; }
    void sync() { ++sync_calls; }
    void h2d(void* dst, const void* src, size_t n) {
        uploaded += n;
        std::memcpy(dst, src, n);
    }
};

struct FakeEngine {
    FakeCfg cfg_;
    int max_seq_ = 4096;
    int active_slot_ = 0;
    int qsa_hkv_local_ = 2;
    Q4KvLayout kv_layout_ = Q4KvLayout::symmetric(Q4KvQuant::Int8);
    GdnStateDtype gdn_state_dtype_ = GdnStateDtype::F32;
    std::vector<FakeLayer> layers;
    FakeCopy l0_;
    int flush_calls = 0;
    int capacity_calls = 0;
    int capacity_tokens = 0;
    int restore_calls = 0;
    int restored_split = -1;
    bool stripped_cows = false;
    std::vector<int32_t> restored_tokens;
    std::vector<uint8_t> restored_sstate;
    std::vector<uint8_t> restored_conv;

    xe2::Q4KvRow k_row() const { return xe2::q4_kv_row(kv_layout_.k_quant, cfg_.head_dim); }
    xe2::Q4KvRow v_row() const { return xe2::q4_kv_row(kv_layout_.v_quant, cfg_.head_dim); }
    size_t kv_scale_row() const { return k_row().scale; }
    size_t gdn_sstate_layer_bytes() const { return 32; }
    int total_state_layers() const { return static_cast<int>(layers.size()); }
    FakeLayer& state_layer(int i) { return layers.at(static_cast<size_t>(i)); }
    bool kv_unified() const { return true; }
    void flush_async_prefix_entry() { ++flush_calls; }
    void ensure_slot_kv_capacity(int slot, int tokens) {
        assert(slot == active_slot_);
        ++capacity_calls;
        capacity_tokens = tokens;
    }
    void restore_prefix_entry(const xe2::Q4PrefixEntry& entry) {
        ++restore_calls;
        restored_tokens = entry.tokens;
        restored_split = entry.split_len;
        const auto& snap = entry.ranks[0];
        restored_sstate = snap.S_state[0];
        restored_conv = snap.conv_ring[0];
        stripped_cows = true;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (layers[i].is_linear) continue;
            stripped_cows = stripped_cows && snap.k_cache[i].empty() && snap.v_cache[i].empty() &&
                            snap.k_scale[i].empty() && snap.v_scale[i].empty() && snap.idx_k_pool[i].empty();
        }
    }
    std::shared_ptr<const xe2::Q4PrefixEntry> begin_prefix_upload(std::shared_ptr<const xe2::Q4PrefixEntry> entry) {
        ++upload_calls;
        return entry;
    }

    int upload_calls = 0;
};

struct PlaneSnapshot {
    std::vector<uint8_t> k, v, ks, vs, idx;
};

PlaneSnapshot plane_snapshot(const FakeLayer& lw) {
    return {lw.k_mem, lw.v_mem, lw.ks_mem, lw.vs_mem, lw.idx_mem};
}

bool same_planes(const FakeLayer& lw, const PlaneSnapshot& expect) {
    return lw.k_mem == expect.k && lw.v_mem == expect.v && lw.ks_mem == expect.ks &&
           lw.vs_mem == expect.vs && lw.idx_mem == expect.idx;
}

void assign_cow(xe2::Q4CowBuf& cow, const std::vector<uint8_t>& flat, size_t stride) {
    cow.assign_flat(flat.data(), flat.size(), stride);
}

void assign_snapshot_cows(FakeEngine& engine, xe2::Q4RankSnapshot& snap) {
    const size_t hkv = static_cast<size_t>(engine.qsa_hkv_local_);
    const size_t k_block = 1024 * hkv * engine.k_row().data;
    const size_t v_block = 1024 * hkv * engine.v_row().data;
    const size_t sc_block = 1024 * hkv * engine.kv_scale_row();
    const size_t idx_block = (1024 / 4) * 128 * 2;
    for (size_t i = 0; i < engine.layers.size(); ++i) {
        if (engine.layers[i].is_linear) continue;
        auto& lw = engine.layers[i];
        assign_cow(snap.k_cache[i], lw.k_mem, k_block);
        assign_cow(snap.v_cache[i], lw.v_mem, v_block);
        assign_cow(snap.k_scale[i], lw.ks_mem, sc_block);
        assign_cow(snap.v_scale[i], lw.vs_mem, sc_block);
        assign_cow(snap.idx_k_pool[i], lw.idx_mem, idx_block);
    }
}

void build_fake_case(FakeEngine& engine, xe2::Q4PrefixEntry& entry, size_t len) {
    const size_t hkv = static_cast<size_t>(engine.qsa_hkv_local_);
    const size_t krow = engine.k_row().data;
    const size_t vrow = engine.v_row().data;
    const size_t scale = engine.kv_scale_row();
    constexpr size_t idx_row = 128 * 2;
    engine.layers.emplace_back(true, len, hkv, krow, vrow, scale, idx_row);
    engine.layers.emplace_back(false, len, hkv, krow, vrow, scale, idx_row);
    engine.layers.emplace_back(false, len, hkv, krow, vrow, scale, idx_row);
    uint32_t x = 29;
    for (auto& lw : engine.layers) {
        if (lw.is_linear) continue;
        for (auto* mem : {&lw.k_mem, &lw.v_mem, &lw.ks_mem, &lw.vs_mem, &lw.idx_mem}) {
            for (auto& v : *mem) {
                x = x * 1664525u + 1013904223u;
                v = static_cast<uint8_t>(x >> 24);
            }
        }
    }

    entry.tokens.resize(len);
    for (size_t i = 0; i < len; ++i) entry.tokens[i] = static_cast<int32_t>(17 + i * 3);
    entry.split_len = 64;
    entry.gdn_state_dtype = engine.gdn_state_dtype_;
    entry.ranks.emplace_back();
    auto& snap = entry.ranks[0];
    snap.len = static_cast<int>(len);
    snap.gdn_state_dtype = engine.gdn_state_dtype_;
    const size_t layers = engine.layers.size();
    snap.S_state.resize(layers);
    snap.conv_ring.resize(layers);
    snap.k_cache.resize(layers);
    snap.v_cache.resize(layers);
    snap.k_scale.resize(layers);
    snap.v_scale.resize(layers);
    snap.idx_k_pool.resize(layers);
    snap.S_state[0].resize(engine.gdn_sstate_layer_bytes());
    snap.conv_ring[0].resize(17);
    for (size_t i = 0; i < snap.S_state[0].size(); ++i) snap.S_state[0][i] = static_cast<uint8_t>(0x40 + i);
    for (size_t i = 0; i < snap.conv_ring[0].size(); ++i) snap.conv_ring[0][i] = static_cast<uint8_t>(0x70 + i);
    assign_snapshot_cows(engine, snap);
}

void zero_qsa_planes(FakeEngine& engine) {
    for (auto& lw : engine.layers) {
        if (lw.is_linear) continue;
        std::fill(lw.k_mem.begin(), lw.k_mem.end(), uint8_t{0});
        std::fill(lw.v_mem.begin(), lw.v_mem.end(), uint8_t{0});
        std::fill(lw.ks_mem.begin(), lw.ks_mem.end(), uint8_t{0});
        std::fill(lw.vs_mem.begin(), lw.vs_mem.end(), uint8_t{0});
        std::fill(lw.idx_mem.begin(), lw.idx_mem.end(), uint8_t{0});
    }
}

size_t cow_tail_bytes(const xe2::Q4CowBuf& cow, size_t full_blocks) {
    size_t n = 0;
    for (size_t b = full_blocks; b < cow.blocks.size(); ++b) n += cow.blocks[b]->size();
    return n;
}

void test_visit_vram_blocks() {
    constexpr size_t len = 2099; // two complete blocks plus an indexer-nonaligned tail
    FakeEngine engine;
    xe2::Q4PrefixEntry entry;
    build_fake_case(engine, entry, len);
    const size_t hkv = static_cast<size_t>(engine.qsa_hkv_local_);
    const size_t krow = engine.k_row().data;
    const size_t vrow = engine.v_row().data;
    const size_t scale = engine.kv_scale_row();
    constexpr size_t idx_row = 128 * 2;
    const size_t k_block = 1024 * hkv * krow;
    const size_t v_block = 1024 * hkv * vrow;
    const size_t sc_block = 1024 * hkv * scale;
    const size_t idx_block = (1024 / 4) * idx_row;

    struct Seen {
        std::vector<Key> keys;
        std::vector<std::vector<int32_t>> tokens;
        std::vector<std::vector<std::pair<void*, size_t>>> slices;
        std::vector<size_t> witnesses;
    } seen;
    auto collect = [&seen](const Key& key, std::span<const int32_t> toks, std::span<const Slice> slices) {
        seen.keys.push_back(key);
        seen.tokens.emplace_back(toks.begin(), toks.end());
        seen.slices.emplace_back();
        size_t n = 0;
        for (const auto& s : slices) {
            seen.slices.back().push_back({s.dev_ptr, s.bytes});
            n += s.witness.expired() ? 0 : 1;
        }
        seen.witnesses.push_back(n);
    };
    xe2::q4_visit_vram_blocks(engine, entry, 0xC0FFEE, collect);
    assert(seen.keys.size() == 2);
    assert(seen.tokens[0].size() == 1024 && seen.tokens[1].size() == 1024);
    assert(seen.slices[0].size() == 10 && seen.slices[1].size() == 10);
    assert(seen.witnesses[0] == 10 && seen.witnesses[1] == 10);

    for (size_t b = 0; b < 2; ++b) {
        size_t at = 0;
        for (size_t li : {size_t{1}, size_t{2}}) {
            auto& lw = engine.layers[li];
            const std::pair<void*, size_t> expect[] = {
                {static_cast<uint8_t*>(lw.k_cache) + b * k_block, k_block},
                {static_cast<uint8_t*>(lw.v_cache) + b * v_block, v_block},
                {static_cast<uint8_t*>(lw.k_scale) + b * sc_block, sc_block},
                {static_cast<uint8_t*>(lw.v_scale) + b * sc_block, sc_block},
                {static_cast<uint8_t*>(lw.idx_k_pool) + b * idx_block, idx_block},
            };
            for (const auto& e : expect) assert(seen.slices[b][at++] == e);
        }
    }

    uint64_t chain = (1469598103934665603ULL ^ static_cast<uint32_t>(entry.split_len)) * 1099511628211ULL;
    chain = xe2::q4_extend_prefix_hash(chain, std::span<const int32_t>(entry.tokens.data(), 1024));
    assert(seen.keys[0].prefix_chain_hash == chain);
    chain = xe2::q4_extend_prefix_hash(chain, std::span<const int32_t>(entry.tokens.data() + 1024, 1024));
    assert(seen.keys[1].prefix_chain_hash == chain);
    assert(seen.keys[0].block_idx == 0 && seen.keys[1].block_idx == 1);

    xe2::Q4PrefixEntry altered = entry;
    altered.tokens[0] ^= 17; // same second block, different first block: the chain must still differ
    Seen altered_seen;
    xe2::q4_visit_vram_blocks(engine, altered, 0xC0FFEE,
                              [&altered_seen](const Key& key, std::span<const int32_t>, std::span<const Slice>) {
                                  altered_seen.keys.push_back(key);
                              });
    assert(altered_seen.keys[1].prefix_chain_hash != seen.keys[1].prefix_chain_hash);

    xe2::Q4PrefixEntry split_entry = entry;
    split_entry.split_len = 128;
    Seen split_seen;
    xe2::q4_visit_vram_blocks(engine, split_entry, 0xC0FFEE,
                              [&split_seen](const Key& key, std::span<const int32_t>, std::span<const Slice>) {
                                  split_seen.keys.push_back(key);
                              });
    assert(split_seen.keys.size() == 2);
    assert(split_seen.keys[0].prefix_chain_hash != seen.keys[0].prefix_chain_hash);

    xe2::Q4PrefixEntry bad_entry = entry;
    bad_entry.ranks[0].k_cache[1].block_bytes = 1;
    size_t bad_visits = 0;
    bool rejected = false;
    try {
        xe2::q4_visit_vram_blocks(engine, bad_entry, 0xC0FFEE,
                                  [&](const Key&, std::span<const int32_t>, std::span<const Slice>) { ++bad_visits; });
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    assert(rejected && bad_visits == 0);

    // End-to-end single-slot fast path: immutable COW owners prove lineage, full blocks move D2D,
    // and only missed full blocks plus exact unpromoted tails are uploaded from host memory.
    std::vector<PlaneSnapshot> expected{plane_snapshot(engine.layers[1]), plane_snapshot(engine.layers[2])};
    MockBackend backend(1ULL << 20, 8);
    xe2::Q4PrefixCache host(true, 32, 16ULL << 30);
    host.vram = {std::make_shared<Q4VramRadixCache>(backend), 0xC0FFEE};
    auto& cache = *host.vram.blocks;
    const auto snapshot = std::make_shared<const xe2::Q4PrefixEntry>(entry);
    std::shared_ptr<const xe2::Q4PrefixEntry> pending;
    struct PagedEngine : FakeEngine {
        bool accept = false;
        bool kv_zc_enabled() const { return true; }
        bool zc_try_restore_prefix(const xe2::Q4PrefixEntry&) { return accept; }
        void zc_publish_prefix(const std::vector<int32_t>&, int) { assert(false); }
    } paged;
    xe2::Q4PrefixCache paged_host(true, 32, 16ULL << 30);
    bool paged_rejected = false;
    try { xe2::q4_restore_cached_prefix(paged_host, paged, snapshot, &pending); }
    catch (const std::runtime_error&) { paged_rejected = true; }
    assert(paged_rejected && !pending && paged.upload_calls == 0 && paged.restore_calls == 0);
    paged.accept = true;
    xe2::q4_restore_cached_prefix(paged_host, paged, snapshot, &pending);
    assert(!pending && paged.upload_calls == 0 && paged.restore_calls == 0);
    xe2::q4_restore_cached_prefix(host, engine, snapshot, &pending);
    assert(pending == snapshot && engine.upload_calls == 1 && cache.size() == 0 && engine.restore_calls == 0);
    // Simulated worker completion: the existing patterned device bytes are now ready.
    xe2::q4_remember_restored_prefix(host, engine, *pending);
    pending.reset();
    assert(cache.size() == 2);

    xe2::Q4PrefixEntry alien = entry;
    assign_snapshot_cows(engine, alien.ranks[0]); // same bytes and tokens, independently owned COW blocks
    zero_qsa_planes(engine);
    engine.l0_.uploaded = 0;
    assert(!xe2::q4_try_restore_vram_prefix(cache, engine, alien, 0xC0FFEE));
    assert(engine.l0_.uploaded == 0);
    assert(std::all_of(engine.layers[1].k_mem.begin(), engine.layers[1].k_mem.end(), [](uint8_t v) { return v == 0; }));

    xe2::q4_restore_cached_prefix(host, engine, snapshot, &pending);
    assert(!pending && engine.upload_calls == 1);
    size_t tail_bytes = 0;
    for (size_t li : {size_t{1}, size_t{2}}) {
        const auto& snap = entry.ranks[0];
        tail_bytes += cow_tail_bytes(snap.k_cache[li], 2) + cow_tail_bytes(snap.v_cache[li], 2) +
                      cow_tail_bytes(snap.k_scale[li], 2) + cow_tail_bytes(snap.v_scale[li], 2) +
                      cow_tail_bytes(snap.idx_k_pool[li], 2);
    }
    assert(engine.l0_.uploaded == tail_bytes);
    assert(engine.capacity_calls >= 1 && engine.capacity_tokens == static_cast<int>(len));
    assert(engine.restore_calls == 1 && engine.stripped_cows);
    assert(engine.restored_tokens == entry.tokens && engine.restored_split == entry.split_len);
    assert(engine.restored_sstate == entry.ranks[0].S_state[0]);
    assert(engine.restored_conv == entry.ranks[0].conv_ring[0]);
    assert(same_planes(engine.layers[1], expected[0]));
    assert(same_planes(engine.layers[2], expected[1]));

    assert(cache.reclaim(1) > 0);
    assert(cache.size() == 1); // block zero is now a host upload, block one remains a D2D hit
    zero_qsa_planes(engine);
    engine.l0_.uploaded = 0;
    assert(xe2::q4_try_restore_vram_prefix(cache, engine, entry, 0xC0FFEE));
    const size_t one_block_bytes = 2 * (k_block + v_block + 2 * sc_block + idx_block);
    assert(engine.l0_.uploaded == tail_bytes + one_block_bytes);
    assert(same_planes(engine.layers[1], expected[0]));
    assert(same_planes(engine.layers[2], expected[1]));

    struct Group {
        int n = 0;
        void restore_prefix_entry(const xe2::Q4PrefixEntry&) { ++n; }
    } group;
    xe2::q4_restore_cached_prefix(host, group, snapshot);
    assert(group.n == 1);

    std::puts("PASS: q4_visit_vram_blocks planes, witnesses, rolling chain, single-slot restore, and tail packing");
}

// ---------------------------------------------------------------------------
// Strict GPU-free Level Zero VMEM mock
// ---------------------------------------------------------------------------

constexpr ze_result_t zok = ZE_RESULT_SUCCESS;
constexpr size_t mock_chunk = 2ULL << 20;
uintptr_t next_handle = 0x1000;
uintptr_t next_va = 0x1000000000ULL;

struct PhysicalObject {
    size_t bytes = 0;
    uint8_t* backing = nullptr;
};
struct Mapping {
    size_t bytes = 0;
    ze_physical_mem_handle_t pm = nullptr;
    size_t offset = 0;
};

std::mutex zmu;
std::map<uintptr_t, size_t> reservations;
std::map<uintptr_t, Mapping> mappings;
std::map<uintptr_t, PhysicalObject> physical;
bool fail_map = false;
bool fail_unmap = false;
bool fail_sync = false;
bool bad_alias = false;
bool bad_order = false;
int physical_create_calls = 0;
int physical_destroy_calls = 0;

uintptr_t fresh_handle() { return next_handle += 0x10; }

bool overlap(uintptr_t a0, size_t an, uintptr_t b0, size_t bn) {
    return a0 < b0 + bn && b0 < a0 + an;
}

uint8_t* translate_unlocked(const void* ptr, size_t bytes) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    if (bytes == 0) return nullptr;
    for (const auto& kv : mappings) {
        const uintptr_t base = kv.first;
        if (p >= base && p - base <= kv.second.bytes && bytes <= kv.second.bytes - (p - base)) {
            auto pm = physical.find(reinterpret_cast<uintptr_t>(kv.second.pm));
            if (pm == physical.end()) return nullptr;
            return pm->second.backing + kv.second.offset + (p - base);
        }
    }
    return nullptr;
}

void reset_l0_mock() {
    std::lock_guard<std::mutex> lk(zmu);
    reservations.clear();
    mappings.clear();
    for (auto& kv : physical) delete[] kv.second.backing;
    physical.clear();
    fail_map = fail_unmap = fail_sync = false;
    bad_alias = bad_order = false;
    physical_create_calls = physical_destroy_calls = 0;
}

void mock_write_va(void* va, const std::vector<uint8_t>& bytes) {
    std::lock_guard<std::mutex> lk(zmu);
    uint8_t* p = translate_unlocked(va, bytes.size());
    assert(p != nullptr);
    std::memcpy(p, bytes.data(), bytes.size());
}

std::vector<uint8_t> mock_read_va(void* va, size_t bytes) {
    std::lock_guard<std::mutex> lk(zmu);
    uint8_t* p = translate_unlocked(va, bytes);
    assert(p != nullptr);
    return std::vector<uint8_t>(p, p + bytes);
}

} // namespace

ze_result_t zeInit(ze_init_flags_t) { return zok; }
ze_result_t zeDriverGet(uint32_t* n, ze_driver_handle_t* d) {
    *n = 1;
    if (d) d[0] = reinterpret_cast<ze_driver_handle_t>(1);
    return zok;
}
ze_result_t zeDeviceGet(ze_driver_handle_t, uint32_t* n, ze_device_handle_t* d) {
    *n = 1;
    if (d) d[0] = reinterpret_cast<ze_device_handle_t>(2);
    return zok;
}
ze_result_t zeDriverGetExtensionProperties(ze_driver_handle_t, uint32_t* n, ze_driver_extension_properties_t*) {
    *n = 0;
    return zok;
}
ze_result_t zeDeviceGetProperties(ze_device_handle_t, ze_device_properties_t* p) {
    void* next = p->pNext;
    std::memset(p, 0, sizeof(*p));
    p->pNext = next;
    p->type = ZE_DEVICE_TYPE_GPU;
    p->deviceId = 0xE220;
    p->maxMemAllocSize = 1ULL << 34;
    p->timerResolution = 1000000000ULL;
    p->kernelTimestampValidBits = 64;
    std::strncpy(p->name, "vram-radix-test-gpu", sizeof(p->name) - 1);
    auto* ip = static_cast<ze_device_ip_version_ext_t*>(p->pNext);
    if (ip && ip->stype == ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT) ip->ipVersion = (20u << 22) | (2u << 14);
    return zok;
}
ze_result_t zeDeviceGetMemoryProperties(ze_device_handle_t, uint32_t* n, ze_device_memory_properties_t* p) {
    if (!p) { *n = 1; return zok; }
    if (*n < 1) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    *n = 1;
    p[0].totalSize = 1ULL << 34;
    return zok;
}
ze_result_t zeDeviceGetCommandQueueGroupProperties(ze_device_handle_t, uint32_t* n, ze_command_queue_group_properties_t* p) {
    if (!p) { *n = 1; return zok; }
    if (*n < 1) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    *n = 1;
    p[0].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
    return zok;
}
ze_result_t zeContextCreate(ze_driver_handle_t, const ze_context_desc_t*, ze_context_handle_t* out) {
    *out = reinterpret_cast<ze_context_handle_t>(fresh_handle());
    return zok;
}
ze_result_t zeContextDestroy(ze_context_handle_t) { return zok; }
ze_result_t zeCommandListCreateImmediate(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
                                        ze_command_list_handle_t* out) {
    *out = reinterpret_cast<ze_command_list_handle_t>(fresh_handle());
    return zok;
}
ze_result_t zeCommandQueueCreate(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
                                 ze_command_queue_handle_t* out) {
    *out = reinterpret_cast<ze_command_queue_handle_t>(fresh_handle());
    return zok;
}
ze_result_t zeCommandListHostSynchronize(ze_command_list_handle_t, uint64_t) {
    return fail_sync ? ZE_RESULT_ERROR_DEVICE_LOST : zok;
}
ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t, uint64_t) { return zok; }
ze_result_t zeFenceCreate(ze_command_queue_handle_t, const ze_fence_desc_t*, ze_fence_handle_t* out) {
    *out = reinterpret_cast<ze_fence_handle_t>(fresh_handle());
    return zok;
}
ze_result_t zeFenceDestroy(ze_fence_handle_t) { return zok; }
ze_result_t zeFenceReset(ze_fence_handle_t) { return zok; }
ze_result_t zeFenceQueryStatus(ze_fence_handle_t) { return zok; }
ze_result_t zeFenceHostSynchronize(ze_fence_handle_t, uint64_t) { return zok; }
ze_result_t zeCommandListDestroy(ze_command_list_handle_t) { return zok; }
ze_result_t zeCommandQueueDestroy(ze_command_queue_handle_t) { return zok; }
ze_result_t zeKernelDestroy(ze_kernel_handle_t) { return zok; }
ze_result_t zeModuleDestroy(ze_module_handle_t) { return zok; }
ze_result_t zeEventDestroy(ze_event_handle_t) { return zok; }
ze_result_t zeEventPoolDestroy(ze_event_pool_handle_t) { return zok; }
ze_result_t zeEventPoolCreate(ze_context_handle_t, const ze_event_pool_desc_t*, uint32_t,
                              ze_device_handle_t*, ze_event_pool_handle_t* out) {
    *out = reinterpret_cast<ze_event_pool_handle_t>(fresh_handle());
    return zok;
}
ze_result_t zeEventCreate(ze_event_pool_handle_t, const ze_event_desc_t*, ze_event_handle_t* out) {
    *out = reinterpret_cast<ze_event_handle_t>(fresh_handle());
    return zok;
}
ze_result_t zeMemFree(ze_context_handle_t, void*) { return zok; }
ze_result_t zeVirtualMemQueryPageSize(ze_context_handle_t, ze_device_handle_t, size_t size, size_t* pagesize) {
    *pagesize = size;
    return zok;
}
ze_result_t zeVirtualMemReserve(ze_context_handle_t, const void*, size_t size, void** out) {
    if (size == 0) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lk(zmu);
    const uintptr_t va = (next_va + mock_chunk - 1) / mock_chunk * mock_chunk;
    next_va = va + size + mock_chunk;
    reservations[va] = size;
    *out = reinterpret_cast<void*>(va);
    return zok;
}
ze_result_t zeVirtualMemFree(ze_context_handle_t, const void* va, size_t size) {
    std::lock_guard<std::mutex> lk(zmu);
    const uintptr_t v = reinterpret_cast<uintptr_t>(va);
    auto it = reservations.find(v);
    if (it == reservations.end() || it->second != size) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    for (const auto& m : mappings) {
        if (overlap(v, size, m.first, m.second.bytes)) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    }
    reservations.erase(it);
    return zok;
}
ze_result_t zePhysicalMemCreate(ze_context_handle_t, ze_device_handle_t, ze_physical_mem_desc_t* desc,
                                ze_physical_mem_handle_t* out) {
    std::lock_guard<std::mutex> lk(zmu);
    ++physical_create_calls;
    const uintptr_t h = fresh_handle();
    PhysicalObject obj;
    obj.bytes = desc ? desc->size : 0;
    obj.backing = obj.bytes ? new uint8_t[obj.bytes]() : nullptr;
    physical[h] = obj;
    *out = reinterpret_cast<ze_physical_mem_handle_t>(h);
    return zok;
}
ze_result_t zePhysicalMemDestroy(ze_context_handle_t, ze_physical_mem_handle_t pm) {
    std::lock_guard<std::mutex> lk(zmu);
    ++physical_destroy_calls;
    const uintptr_t h = reinterpret_cast<uintptr_t>(pm);
    auto it = physical.find(h);
    if (it == physical.end()) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    if (!reservations.empty()) bad_order = true;
    for (const auto& m : mappings) {
        if (m.second.pm == pm) {
            bad_order = true;
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
    }
    delete[] it->second.backing;
    physical.erase(it);
    return zok;
}
ze_result_t zeVirtualMemMap(ze_context_handle_t, const void* va, size_t bytes, ze_physical_mem_handle_t pm,
                            size_t offset, ze_memory_access_attribute_t) {
    if (fail_map) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    std::lock_guard<std::mutex> lk(zmu);
    const uintptr_t v = reinterpret_cast<uintptr_t>(va);
    auto phys = physical.find(reinterpret_cast<uintptr_t>(pm));
    if (phys == physical.end() || offset != 0 || bytes != phys->second.bytes) {
        bad_alias = true;
        return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    }
    bool in_reservation = false;
    for (const auto& r : reservations) {
        if (v >= r.first && v - r.first <= r.second && bytes <= r.second - (v - r.first)) {
            in_reservation = true;
            break;
        }
    }
    if (!in_reservation) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    for (const auto& m : mappings) {
        if (overlap(v, bytes, m.first, m.second.bytes)) {
            bad_alias = true;
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        if (m.second.pm == pm) {
            bad_alias = true;
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
    }
    mappings[v] = Mapping{bytes, pm, offset};
    return zok;
}
ze_result_t zeVirtualMemUnmap(ze_context_handle_t, const void* va, size_t bytes) {
    if (fail_unmap) return ZE_RESULT_ERROR_DEVICE_LOST;
    std::lock_guard<std::mutex> lk(zmu);
    const uintptr_t v = reinterpret_cast<uintptr_t>(va);
    auto it = mappings.find(v);
    if (it == mappings.end() || it->second.bytes != bytes) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    mappings.erase(it);
    return zok;
}
ze_result_t zeCommandListAppendMemoryCopy(ze_command_list_handle_t, void* dst, const void* src, size_t bytes,
                                          ze_event_handle_t, uint32_t, ze_event_handle_t*) {
    std::lock_guard<std::mutex> lk(zmu);
    uint8_t* d = translate_unlocked(dst, bytes);
    uint8_t* s = translate_unlocked(src, bytes);
    if (!d || !s) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    std::memmove(d, s, bytes);
    return zok;
}

namespace {

void test_l0_vmem_radix_cache() {
    unsetenv("XE_NO_VRAM_RADIX_CACHE");
    unsetenv("XE_VMEM_MULTI_SLICE_SLAB");
    unsetenv("XE_VMEM_CHUNK_MB");
    unsetenv("XE_SERVE_TS_PROFILE");
    reset_l0_mock();

    {
        xe2::L0Runtime rt(0);
        assert(rt.vmem_init(5 * mock_chunk));
        assert(rt.vmem_slab_chunks_ == 1);
        rt.vmem_set_reclaim_callback([](size_t) { return size_t{0}; });
        bool second_callback_refused = false;
        try {
            rt.vmem_set_reclaim_callback([](size_t) { return size_t{0}; });
        } catch (const std::logic_error&) {
            second_callback_refused = true;
        }
        assert(second_callback_refused);
        rt.vmem_set_reclaim_callback({});
        void* src_va = nullptr;
        const int src_rid = rt.vmem_reserve(mock_chunk, &src_va);
        assert(rt.vmem_ensure_mapped(src_rid, mock_chunk));
        void* range_va = nullptr;
        const int rid = rt.vmem_reserve(4 * mock_chunk, &range_va);
        assert(range_va != nullptr);
        void* impossible_va = nullptr;
        const int impossible_rid = rt.vmem_reserve(5 * mock_chunk, &impossible_va);
        assert(impossible_va != nullptr);
        bool overflowing_byte_end_refused = false;
        try {
            (void)rt.vmem_ensure_mapped(rid, SIZE_MAX);
        } catch (const std::runtime_error&) {
            overflowing_byte_end_refused = true;
        }
        assert(overflowing_byte_end_refused);
        assert(rt.vmem_ensure_mapped(rid, 4 * mock_chunk));
        assert(rt.vmem_unmap_all(rid) == 4);
        assert(rt.vmem_physical_chunks() == 5);
        const int creates_after_pool_fill = physical_create_calls;

        // Reserve safety, map-refusal book-keeping, unmap refusal retry, and double-release refusal.
        assert(!rt.vmem_lease_chunk(4)); // four idle chunks, but all four would consume the reserve
        auto reserve_lease = rt.vmem_lease_chunk(3);
        assert(reserve_lease);
        fail_map = true;
        const size_t free_before_failed_map = rt.vmem_free_chunks_.size();
        assert(!rt.vmem_lease_chunk(0));
        fail_map = false;
        assert(rt.vmem_free_chunks_.size() == free_before_failed_map);
        assert(rt.vmem_leased_chunks() == 1);
        fail_unmap = true;
        assert(!rt.vmem_release_leased_chunk(reserve_lease->lease_slot));
        fail_unmap = false;
        assert(rt.vmem_leased_chunks() == 1);
        assert(rt.vmem_release_leased_chunk(reserve_lease->lease_slot));
        assert(!rt.vmem_release_leased_chunk(reserve_lease->lease_slot));
        assert(rt.vmem_leased_chunks() == 0);

        std::vector<uint8_t> plain(300);
        for (size_t i = 0; i < plain.size(); ++i) plain[i] = static_cast<uint8_t>(i * 37 + 5);
        mock_write_va(src_va, plain);
        auto tokens = test_tokens(9000, 123);

        {
            Q4VramRadixCache cache(rt);
            assert(cache.enabled());
            const Key pinned_key = test_key(101);
            std::vector<Slice> src{{src_va, plain.size()}};
            assert(cache.store(pinned_key, tokens, src, true));
            assert(cache.leased_chunks() == 1);
            assert(physical_create_calls == creates_after_pool_fill); // cache insertion never grows the pool

            // Exercise the production default backend through the mocked immediate memory copy and read back.
            std::vector<Slice> dst{{static_cast<uint8_t*>(src_va) + 4096, plain.size()}};
            assert(cache.restore(pinned_key, tokens, dst));
            assert(mock_read_va(dst[0].dev_ptr, plain.size()) == plain);

            for (uint64_t chain = 102; chain <= 104; ++chain) {
                const Key key = test_key(chain);
                assert(cache.store(key, tokens, src, false));
            }
            assert(cache.size() == 4);
            assert(cache.leased_chunks() == 4);
            assert(rt.vmem_leased_chunks() == 4);
            assert(rt.vmem_free_chunks_.empty());
            assert(physical_create_calls == creates_after_pool_fill);

            // Four of five physical chunks are cache-borrowed and one is used by src. A five-chunk
            // request is impossible even after total eviction, so preflight must preserve the hot cache.
            assert(!rt.vmem_ensure_mapped(impossible_rid, 5 * mock_chunk));
            assert(cache.size() == 4);
            assert(cache.leased_chunks() == 4);
            assert(rt.vmem_leased_chunks() == 4);

            // The ordinary KV grow reclaims every cache lease (cold entries first, then the pinned one)
            // instead of creating another physical handle or failing for capacity.
            assert(rt.vmem_ensure_mapped(rid, 4 * mock_chunk));
            assert(cache.size() == 0);
            assert(cache.leased_chunks() == 0);
            assert(rt.vmem_leased_chunks() == 0);
            assert(rt.vmem_physical_chunks() == 5);
            assert(physical_create_calls == creates_after_pool_fill);
            assert(rt.vmem_range_mapped_chunks(rid) == 4);
        }

        // Keep one direct lease live intentionally: runtime teardown must unmap the arena slot and free
        // every VA reservation before the backing physical object is destroyed.
        assert(rt.vmem_trim(rid, 3) == 1);
        auto raw = rt.vmem_lease_chunk(0);
        assert(raw);
        assert(rt.vmem_leased_chunks() == 1);
    }

    assert(!bad_alias);
    assert(!bad_order);
    {
        std::lock_guard<std::mutex> lk(zmu);
        assert(mappings.empty());
        assert(reservations.empty());
        assert(physical.empty());
    }
    assert(physical_create_calls == physical_destroy_calls);

    reset_l0_mock();
    unsetenv("XE_VMEM_MULTI_SLICE_SLAB");
    unsetenv("XE_VMEM_CHUNK_MB");
    unsetenv("XE_NO_VRAM_RADIX_CACHE");
    unsetenv("XE_VRAM_CACHE_CAP_MB");
    setenv("XE_NO_VRAM_RADIX_CACHE", "1", 1);
    {
        xe2::L0Runtime rt(0);
        assert(rt.vmem_init(2 * mock_chunk));
        const int rid = rt.vmem_reserve(mock_chunk, nullptr);
        assert(rt.vmem_ensure_mapped(rid, mock_chunk));
        assert(rt.vmem_unmap_all(rid) == 1);
        assert(!rt.vmem_cache_available() && !rt.vmem_lease_chunk());
        Q4VramRadixCache off(rt);
        assert(!off.enabled());
    }
    unsetenv("XE_NO_VRAM_RADIX_CACHE");
    assert(!bad_alias);
    assert(!bad_order);
    {
        std::lock_guard<std::mutex> lk(zmu);
        assert(mappings.empty());
        assert(reservations.empty());
        assert(physical.empty());
    }
    assert(physical_create_calls == physical_destroy_calls);
    std::puts("PASS: production L0 VMEM arena leasing, callback reclaim, strict handles, real bypass, and teardown ordering");
}

} // namespace

int main() {
    test_mock_backend_cache();
    test_visit_vram_blocks();
    test_l0_vmem_radix_cache();
    return 0;
}
