// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "l0_runtime.hpp"
#include "qwen4_prefix_cache.hpp"
#include "qwen4_kv_layout.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {

// Device-resident radix blocks for the Tier-2 Qwen4 prefix cache. Every block is packed across whole
// VMEM lease chunks without wasting one chunk per small scale/index plane. Entries are metadata-only
// collision witnesses: the complete key, all 1024 tokens, exact fragment geometry, and optional COW
// ownership witnesses must match before any device-to-device copy is made.
class Q4VramRadixCache {
public:
    static constexpr size_t kBlockTokens = Q4CowBuf::kBlockTokens;
    static_assert(kBlockTokens == 1024);
    using Lease = L0Runtime::VmemLease;

    // A backend must outlive the cache. lease() must take only idle whole chunks; release() reports
    // unmap failure as false and never throws; sync() after d2d() is mandatory before leased memory can
    // be unmapped or reused. Callback unregistration must synchronously wait for outstanding callbacks.
    // A reclaim callback may release leases, but must never recursively grow VMEM or register/unregister.
    struct ChunkBackend {
        virtual ~ChunkBackend() = default;
        virtual std::optional<Lease> lease(size_t reserve) = 0;
        virtual bool release(int slot) = 0;
        virtual void d2d(void* dst, const void* src, size_t n) = 0;
        virtual void sync() = 0;
        virtual void set_reclaim_callback(L0Runtime::VmemReclaim cb) = 0;
    };

    struct Key {
        uint64_t prefix_chain_hash;
        uint32_t block_idx, kv_layout_wire;
        uint8_t gdn_dtype;
        uint64_t model_identity_hash;
        bool operator==(const Key&) const = default;
    };

    struct Slice {
        void* dev_ptr;
        size_t bytes;
        std::weak_ptr<const Q4PageBytes> witness{};
    };

    explicit Q4VramRadixCache(L0Runtime& rt, size_t min_free_reserve_chunks = 0)
        : enabled_(!env_flag_on("XE_NO_VRAM_RADIX_CACHE") && rt.vmem_cache_available()),
          owned_backend_(std::make_unique<L0ChunkBackend>(rt)),
          backend_(owned_backend_.get()), reserve_(min_free_reserve_chunks) {
        register_callback();
    }

    explicit Q4VramRadixCache(ChunkBackend& backend, size_t min_free_reserve_chunks = 0)
        : enabled_(!env_flag_on("XE_NO_VRAM_RADIX_CACHE")),
          backend_(&backend), reserve_(min_free_reserve_chunks) {
        register_callback();
    }

    ~Q4VramRadixCache() {
        // Registration lifetime is synchronized outside the cache mutex; the runtime grow lock also
        // waits for an outstanding reclaim callback before this empty registration returns.
        if (enabled_) backend_->set_reclaim_callback({});
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : entries_) (void)release_entry_leases(kv.second);
    }

    bool enabled() const noexcept { return enabled_; }

    bool store(const Key& key, std::span<const int32_t> block_tokens, std::span<const Slice> src,
               bool pinned = false) {
        if (!enabled_) return false;
        std::lock_guard<std::mutex> lk(mu_);
        size_t total = 0;
        if (block_tokens.size() != kBlockTokens || !slice_geometry(src, &total)) return false;

        if (auto existing = entries_.find(key); existing != entries_.end()) {
            Entry& e = existing->second;
            if (!e.valid || !same_entry(e, block_tokens, src)) return false; // collision witness
            touch(e, pinned);
            return true;
        }

        auto placed = entries_.try_emplace(key);
        if (!placed.second) return false;
        std::list<Key>& lru = pinned ? pinned_lru_ : cold_lru_;
        try {
            lru.push_back(key);
        } catch (...) {
            entries_.erase(placed.first);
            throw;
        }
        Entry& e = placed.first->second;
        e.lru_it = std::prev(lru.end());
        e.pinned = pinned;
        try {
            std::memcpy(e.tokens.data(), block_tokens.data(), block_tokens.size_bytes());
            e.sizes.reserve(src.size());
            e.witnesses.reserve(src.size());
            for (const Slice& s : src) {
                e.sizes.push_back(s.bytes);
                e.witnesses.push_back(s.witness);
            }
        } catch (...) {
            (e.pinned ? pinned_lru_ : cold_lru_).erase(e.lru_it);
            entries_.erase(placed.first);
            throw;
        }
        e.valid = false; // registered before leasing so later faults cannot orphan physical pages

        auto abandon = [&]() {
            e.valid = false;
            release_entry_leases(e);
            erase_if_unowned(key, e);
        };
        try {
            size_t covered = 0;
            do {
                if (e.leases.size() == e.leases.capacity()) {
                    const size_t cap = e.leases.capacity();
                    const size_t max_cap = e.leases.max_size();
                    const size_t next = cap == 0 ? 4 : (cap > max_cap / 2 ? max_cap : cap * 2);
                    e.leases.reserve(next); // allocation happens before ownership of the next lease
                }
                auto lease = backend_->lease(reserve_);
                if (!lease || lease->lease_slot < 0) {
                    abandon();
                    return false; // a lease/map shortage never evicts an existing valid entry
                }
                e.leases.push_back(*lease); // no allocation here, so an unmap failure stays retryable
                if (lease->dev_ptr == nullptr || lease->bytes == 0 || covered > SIZE_MAX - lease->bytes) {
                    abandon();
                    return false;
                }
                covered += lease->bytes;
            } while (covered < total);
        } catch (...) {
            abandon();
            throw;
        }

        try {
            copy_packed(e.leases, src, true);
        } catch (...) {
            const std::exception_ptr copy_error = std::current_exception();
            try {
                backend_->sync(); // no lease may be unmapped while an appended copy can still read/write it
            } catch (...) {
                e.quarantined = true; // unknown in-flight DMA: only L0 teardown may unmap these leases
                throw;
            }
            abandon();
            std::rethrow_exception(copy_error);
        }

        try {
            backend_->sync();
        } catch (...) {
            e.quarantined = true; // partially copied metadata stays invalid and its leases stay quarantined
            throw;
        }
        e.valid = true;
        return true;
    }

    bool restore(const Key& key, std::span<const int32_t> block_tokens, std::span<const Slice> dst) {
        if (!enabled_ || block_tokens.size() != kBlockTokens) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(key);
        if (it == entries_.end()) return false;
        Entry& e = it->second;
        if (!e.valid || !same_entry(e, block_tokens, dst)) return false;

        try {
            copy_packed(e.leases, dst, false);
        } catch (...) {
            const std::exception_ptr copy_error = std::current_exception();
            try {
                backend_->sync();
            } catch (...) {
                e.valid = false;
                e.quarantined = true;
                throw;
            }
            std::rethrow_exception(copy_error);
        }
        try {
            backend_->sync();
        } catch (...) {
            e.valid = false;
            e.quarantined = true; // never reuse or count bytes whose drain state is unknown
            throw;
        }
        touch(e);
        return true;
    }

    // Batched store: acquires mu_ once, queues all block D2D copies, and issues a single trailing
    // backend_->sync() (128x fewer host sync stalls on 128K prefixes) while keeping exact quarantine
    // and abandon exception safety.
    template <class VisitFn>
    size_t store_many(VisitFn&& visit_blocks, bool pinned = false) {
        if (!enabled_) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Entry*> pending;
        size_t ok = 0;

        auto commit_pending = [&]() {
            if (pending.empty()) return;
            try {
                backend_->sync();
            } catch (...) {
                for (Entry* pe : pending) pe->quarantined = true;
                throw;
            }
            for (Entry* pe : pending) pe->valid = true;
            ok += pending.size();
            pending.clear();
        };

        visit_blocks([&](const Key& key, std::span<const int32_t> block_tokens, std::span<const Slice> src) {
            size_t total = 0;
            if (block_tokens.size() != kBlockTokens || !slice_geometry(src, &total)) return;

            if (auto existing = entries_.find(key); existing != entries_.end()) {
                Entry& e = existing->second;
                if (!e.valid || !same_entry(e, block_tokens, src)) return;
                touch(e, pinned);
                ++ok;
                return;
            }

            auto placed = entries_.try_emplace(key);
            if (!placed.second) return;
            std::list<Key>& lru = pinned ? pinned_lru_ : cold_lru_;
            try {
                lru.push_back(key);
            } catch (...) {
                entries_.erase(placed.first);
                commit_pending();
                throw;
            }
            Entry& e = placed.first->second;
            e.lru_it = std::prev(lru.end());
            e.pinned = pinned;
            try {
                std::memcpy(e.tokens.data(), block_tokens.data(), block_tokens.size_bytes());
                e.sizes.reserve(src.size());
                e.witnesses.reserve(src.size());
                for (const Slice& s : src) {
                    e.sizes.push_back(s.bytes);
                    e.witnesses.push_back(s.witness);
                }
            } catch (...) {
                (e.pinned ? pinned_lru_ : cold_lru_).erase(e.lru_it);
                entries_.erase(placed.first);
                commit_pending();
                throw;
            }
            e.valid = false;

            auto abandon = [&]() {
                e.valid = false;
                release_entry_leases(e);
                erase_if_unowned(key, e);
            };
            try {
                size_t covered = 0;
                do {
                    if (e.leases.size() == e.leases.capacity()) {
                        const size_t cap = e.leases.capacity();
                        const size_t max_cap = e.leases.max_size();
                        const size_t next = cap == 0 ? 4 : (cap > max_cap / 2 ? max_cap : cap * 2);
                        e.leases.reserve(next);
                    }
                    auto lease = backend_->lease(reserve_);
                    if (!lease || lease->lease_slot < 0) {
                        abandon();
                        return;
                    }
                    e.leases.push_back(*lease);
                    if (lease->dev_ptr == nullptr || lease->bytes == 0 || covered > SIZE_MAX - lease->bytes) {
                        abandon();
                        return;
                    }
                    covered += lease->bytes;
                } while (covered < total);
            } catch (...) {
                abandon();
                commit_pending();
                throw;
            }

            try {
                copy_packed(e.leases, src, true);
            } catch (...) {
                const std::exception_ptr copy_error = std::current_exception();
                try {
                    backend_->sync();
                } catch (...) {
                    e.quarantined = true;
                    for (Entry* pe : pending) pe->quarantined = true;
                    throw;
                }
                abandon();
                for (Entry* pe : pending) pe->valid = true;
                pending.clear();
                std::rethrow_exception(copy_error);
            }
            pending.push_back(&e);
        });

        commit_pending();
        return ok;
    }

    // Batched restore: acquires mu_ once, queues all matching D2D copies, and issues a single
    // trailing backend_->sync() (128x fewer host sync stalls on 128K prefixes).
    template <class VisitFn>
    bool restore_many(VisitFn&& visit_blocks, std::vector<uint8_t>& hits) {
        hits.clear();
        if (!enabled_) return false;
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Entry*> restored;
        bool any = false;

        visit_blocks([&](const Key& key, std::span<const int32_t> block_tokens, std::span<const Slice> dst) {
            if (block_tokens.size() != kBlockTokens) {
                hits.push_back(0);
                return;
            }
            auto it = entries_.find(key);
            if (it == entries_.end()) {
                hits.push_back(0);
                return;
            }
            Entry& e = it->second;
            if (!e.valid || !same_entry(e, block_tokens, dst)) {
                hits.push_back(0);
                return;
            }
            try {
                copy_packed(e.leases, dst, false);
            } catch (...) {
                const std::exception_ptr copy_error = std::current_exception();
                try {
                    backend_->sync();
                } catch (...) {
                    e.valid = false;
                    e.quarantined = true;
                    for (Entry* re : restored) {
                        re->valid = false;
                        re->quarantined = true;
                    }
                    throw;
                }
                for (Entry* re : restored) touch(*re);
                std::rethrow_exception(copy_error);
            }
            restored.push_back(&e);
            hits.push_back(1);
            any = true;
        });

        if (!restored.empty()) {
            try {
                backend_->sync();
            } catch (...) {
                for (Entry* re : restored) {
                    re->valid = false;
                    re->quarantined = true;
                }
                throw;
            }
            for (Entry* re : restored) touch(*re);
        }
        return any;
    }

    size_t reclaim(size_t needed_chunks) {
        if (!enabled_ || !needed_chunks) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        size_t released = 0;
        auto evict = [&](std::list<Key>& victims) {
            for (auto it = victims.begin(); it != victims.end() && released < needed_chunks;) {
                auto current = it++;
                auto entry = entries_.find(*current);
                Entry& e = entry->second; // each list node is owned by a registered entry under mu_
                e.valid = false;
                released += release_entry_leases(e);
                // A refused unmap stays owned for a later retry. It cannot block other reclaimable pages.
                if (!e.leases.empty()) continue;
                victims.erase(current);
                entries_.erase(entry);
            }
        };
        evict(cold_lru_);
        evict(pinned_lru_);
        return released;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : entries_) n += kv.second.valid ? 1 : 0;
        return n;
    }

    size_t leased_chunks() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : entries_) n += kv.second.leases.size();
        return n;
    }

    static Key key_for(uint64_t chain, uint32_t block_idx, Q4KvLayout layout, GdnStateDtype gdn,
                       uint64_t model_identity_hash) {
        const uint32_t wire = (static_cast<uint32_t>(q4_kv_quant_wire(layout.k_quant)) << 8) |
                              static_cast<uint32_t>(q4_kv_quant_wire(layout.v_quant));
        return Key{chain, block_idx, wire, static_cast<uint8_t>(gdn), model_identity_hash};
    }

private:
    class L0ChunkBackend final : public ChunkBackend {
    public:
        explicit L0ChunkBackend(L0Runtime& rt) : rt_(rt) {}
        std::optional<Lease> lease(size_t reserve) override { return rt_.vmem_lease_chunk(reserve); }
        bool release(int slot) override { return rt_.vmem_release_leased_chunk(slot); }
        void d2d(void* dst, const void* src, size_t n) override {
            if (rt_.active_cl_ != rt_.cmdlist_ || rt_.dma_fault_poisoned_) {
                throw std::runtime_error("VRAM radix cache copy requires the healthy immediate command list");
            }
            rt_.d2d(dst, src, n);
        }
        void sync() override {
            try {
                rt_.sync();
            } catch (...) {
                rt_.dma_fault_poisoned_ = true;
                throw;
            }
        }
        void set_reclaim_callback(L0Runtime::VmemReclaim cb) override {
            rt_.vmem_set_reclaim_callback(std::move(cb));
        }

    private:
        L0Runtime& rt_; // the engine-owned runtime outlives the cache
    };

    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            uint64_t h = k.prefix_chain_hash;
            auto mix = [&](uint64_t v) { h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2); };
            mix(k.block_idx);
            mix(k.kv_layout_wire);
            mix(k.gdn_dtype);
            mix(k.model_identity_hash);
            return static_cast<size_t>(h);
        }
    };

    struct Entry {
        std::array<int32_t, 1024> tokens{};
        std::vector<size_t> sizes;
        std::vector<std::weak_ptr<const Q4PageBytes>> witnesses;
        std::vector<Lease> leases;
        std::list<Key>::iterator lru_it;
        bool pinned = false;
        bool valid = false;
        bool quarantined = false;
    };

    const bool enabled_;
    std::unique_ptr<ChunkBackend> owned_backend_;
    ChunkBackend* backend_ = nullptr;
    size_t reserve_ = 0;
    mutable std::mutex mu_;
    std::list<Key> cold_lru_;   // front is coldest, back is most recently used
    std::list<Key> pinned_lru_; // pinned victims are reclaimed only after every cold victim
    std::unordered_map<Key, Entry, KeyHash> entries_;

    void register_callback() {
        auto setter = &ChunkBackend::set_reclaim_callback;
        if (enabled_) (backend_->*setter)([this](size_t n) { return reclaim(n); });
    }

    static bool slice_geometry(std::span<const Slice> slices, size_t* total) {
        if (slices.empty()) return false;
        size_t sum = 0;
        for (const Slice& s : slices) {
            if (s.dev_ptr == nullptr || s.bytes == 0 || sum > SIZE_MAX - s.bytes) return false;
            sum += s.bytes;
        }
        *total = sum;
        return true;
    }

    static bool same_witness(const std::weak_ptr<const Q4PageBytes>& a,
                             const std::weak_ptr<const Q4PageBytes>& b) {
        return !a.owner_before(b) && !b.owner_before(a);
    }

    static bool same_entry(const Entry& e, std::span<const int32_t> tokens, std::span<const Slice> slices) {
        if (tokens.size() != kBlockTokens ||
            std::memcmp(e.tokens.data(), tokens.data(), tokens.size_bytes()) != 0 ||
            slices.size() != e.sizes.size() || slices.size() != e.witnesses.size()) {
            return false;
        }
        for (size_t i = 0; i < slices.size(); ++i) {
            const Slice& s = slices[i];
            if (s.dev_ptr == nullptr || s.bytes == 0 || s.bytes != e.sizes[i] ||
                !same_witness(s.witness, e.witnesses[i])) {
                return false;
            }
        }
        return true;
    }

    void touch(Entry& e, bool pin = false) noexcept {
        auto& old = e.pinned ? pinned_lru_ : cold_lru_;
        e.pinned |= pin;
        auto& next = e.pinned ? pinned_lru_ : cold_lru_;
        next.splice(next.end(), old, e.lru_it);
    }

    size_t release_entry_leases(Entry& e) {
        if (e.quarantined) return 0;
        size_t n = 0;
        while (!e.leases.empty()) {
            const int slot = e.leases.back().lease_slot;
            if (!backend_->release(slot)) break; // ownership remains here for a later retry/teardown
            e.leases.pop_back();
            ++n;
        }
        return n;
    }

    void erase_if_unowned(const Key& key, Entry& e) {
        if (!e.leases.empty()) return;
        auto it = entries_.find(key);
        if (it == entries_.end()) return;
        (e.pinned ? pinned_lru_ : cold_lru_).erase(e.lru_it);
        entries_.erase(it);
    }

    void copy_packed(const std::vector<Lease>& leases, std::span<const Slice> slices, bool storing) {
        size_t i = 0, used = 0;
        for (auto s : slices) {
            auto* p = static_cast<uint8_t*>(s.dev_ptr);
            while (s.bytes) {
                if (i >= leases.size()) throw std::logic_error("VRAM radix block lease packing underrun");
                const auto& l = leases[i];
                if (used >= l.bytes) throw std::logic_error("VRAM radix block lease packing overflow");
                auto* q = static_cast<uint8_t*>(l.dev_ptr) + used;
                const size_t n = std::min(s.bytes, l.bytes - used);
                if (storing) backend_->d2d(q, p, n); else backend_->d2d(p, q, n);
                p += n;
                s.bytes -= n;
                used += n;
                if (used == l.bytes) { used = 0; ++i; }
            }
        }
    }
};

// Visit each complete 1024-token KV block of a text-only, non-draft, single-rank prefix entry. The
// caller must have the selected slot's KV mapped and idle for the entire invocation; this helper only
// forms exact device-plane spans and never performs the engine's mutable-state or asynchronous restore work.
template<class Engine, class Visit>
void q4_visit_vram_blocks(Engine& engine, const Q4PrefixEntry& entry, uint64_t model_identity_hash,
                          Visit&& visit) {
    auto fail = [](const char* what) {
        throw std::runtime_error(std::string("q4_visit_vram_blocks: ") + what);
    };
    if (entry.ranks.size() != 1) fail("requires exactly one rank");
    if (!entry.images.empty() || entry.has_mtp || entry.has_dflash) fail("requires a text-only non-draft entry");
    if (entry.split_len < 0) fail("negative split length");
    const auto& snap = entry.ranks[0];
    if (snap.has_mtp) fail("requires a non-draft rank snapshot");
    if (snap.len <= 0 || entry.tokens.size() != static_cast<size_t>(snap.len)) fail("entry/token length mismatch");
    if (engine.max_seq_ <= 0 || static_cast<size_t>(snap.len) > static_cast<size_t>(engine.max_seq_)) {
        fail("snapshot exceeds selected slot capacity");
    }
    if (entry.gdn_state_dtype != engine.gdn_state_dtype_ || snap.gdn_state_dtype != engine.gdn_state_dtype_) {
        fail("GDN dtype mismatch");
    }
    const int ratio = engine.cfg_.indexer_compress_ratio;
    if (ratio <= 0 || (1024 % ratio) != 0) fail("indexer ratio does not divide 1024");
    const int layers = engine.total_state_layers();
    if (layers <= 0 || snap.k_cache.size() != static_cast<size_t>(layers) ||
        snap.v_cache.size() != static_cast<size_t>(layers) ||
        snap.k_scale.size() != static_cast<size_t>(layers) ||
        snap.v_scale.size() != static_cast<size_t>(layers) ||
        snap.idx_k_pool.size() != static_cast<size_t>(layers)) {
        fail("snapshot layer count mismatch");
    }

    constexpr size_t tokens_per_block = 1024;
    const size_t full_blocks = static_cast<size_t>(snap.len) / tokens_per_block;
    if (full_blocks == 0) return;
    const size_t len = static_cast<size_t>(snap.len);
    if (engine.qsa_hkv_local_ <= 0 || engine.cfg_.indexer_head_dim <= 0) fail("invalid QSA dimensions");
    auto mul = [&](size_t a, size_t b, const char* what) {
        if (a != 0 && b > SIZE_MAX / a) fail(what);
        return a * b;
    };
    const size_t rows_per_block = mul(tokens_per_block, static_cast<size_t>(engine.qsa_hkv_local_), "QSA row overflow");
    const size_t k_block = mul(rows_per_block, engine.k_row().data, "K plane overflow");
    const size_t v_block = mul(rows_per_block, engine.v_row().data, "V plane overflow");
    const size_t scale_block = mul(rows_per_block, engine.kv_scale_row(), "scale plane overflow");
    const size_t index_rows = tokens_per_block / static_cast<size_t>(ratio);
    const size_t index_row_bytes = mul(static_cast<size_t>(engine.cfg_.indexer_head_dim), size_t{2}, "index plane overflow");
    const size_t index_block = mul(index_rows, index_row_bytes, "index plane overflow");
    if (k_block == 0 || v_block == 0 || index_block == 0) fail("empty QSA plane geometry");

    auto validate_cow = [&](const Q4CowBuf& cow, size_t block_bytes, size_t total_bytes, const char* what) {
        if (block_bytes == 0 || cow.block_bytes != block_bytes || cow.total_bytes != total_bytes) fail(what);
        const size_t blocks_expected = total_bytes / block_bytes + (total_bytes % block_bytes != 0 ? 1 : 0);
        if (cow.blocks.size() != blocks_expected || cow.blocks.size() < full_blocks) fail(what);
        for (size_t b = 0; b < cow.blocks.size(); ++b) {
            if (!cow.blocks[b]) fail(what);
            if (b > SIZE_MAX / block_bytes) fail(what);
            const size_t offset = b * block_bytes;
            if (offset >= total_bytes) fail(what);
            const size_t expected = std::min(block_bytes, total_bytes - offset);
            if (cow.blocks[b]->size() != expected) fail(what); // exact full blocks and unpromoted tails
        }
    };
    const size_t rows_total = mul(len, static_cast<size_t>(engine.qsa_hkv_local_), "QSA row overflow");
    const size_t k_total = mul(rows_total, engine.k_row().data, "K plane overflow");
    const size_t v_total = mul(rows_total, engine.v_row().data, "V plane overflow");
    const size_t scale_total = mul(rows_total, engine.kv_scale_row(), "scale plane overflow");
    const size_t index_groups = (len + static_cast<size_t>(ratio) - 1) / static_cast<size_t>(ratio);
    const size_t index_total = mul(index_groups, index_row_bytes, "index plane overflow");

    struct Plane {
        void* base;
        size_t block_bytes;
        const Q4CowBuf* cow;
    };
    std::vector<Plane> planes;
    for (int i = 0; i < layers; ++i) {
        auto& lw = engine.state_layer(i);
        if (lw.is_linear) continue;
        if (lw.k_cache == nullptr || lw.v_cache == nullptr || lw.idx_k_pool == nullptr) fail("missing live QSA plane");
        const size_t li = static_cast<size_t>(i);
        validate_cow(snap.k_cache[li], k_block, k_total, "invalid K COW geometry");
        validate_cow(snap.v_cache[li], v_block, v_total, "invalid V COW geometry");
        planes.push_back({lw.k_cache, k_block, &snap.k_cache[li]});
        planes.push_back({lw.v_cache, v_block, &snap.v_cache[li]});
        if (engine.kv_scale_row() != 0) {
            if (lw.k_scale == nullptr || lw.v_scale == nullptr) fail("missing live scale plane");
            validate_cow(snap.k_scale[li], scale_block, scale_total, "invalid K-scale COW geometry");
            validate_cow(snap.v_scale[li], scale_block, scale_total, "invalid V-scale COW geometry");
            planes.push_back({lw.k_scale, scale_block, &snap.k_scale[li]});
            planes.push_back({lw.v_scale, scale_block, &snap.v_scale[li]});
        }
        validate_cow(snap.idx_k_pool[li], index_block, index_total, "invalid index COW geometry");
        planes.push_back({lw.idx_k_pool, index_block, &snap.idx_k_pool[li]});
    }
    if (planes.empty()) fail("entry has no non-linear QSA layers");

    uint64_t chain = (1469598103934665603ULL ^ static_cast<uint32_t>(entry.split_len)) * 1099511628211ULL;
    std::vector<Q4VramRadixCache::Slice> slices;
    slices.reserve(planes.size());
    for (size_t b = 0; b < full_blocks; ++b) {
        if (b > SIZE_MAX / tokens_per_block) fail("token offset overflow");
        const size_t first = b * tokens_per_block;
        const std::span<const int32_t> block_tokens(entry.tokens.data() + first, tokens_per_block);
        chain = q4_extend_prefix_hash(chain, block_tokens);
        slices.clear();
        for (const Plane& plane : planes) {
            if (plane.block_bytes != 0 && b > SIZE_MAX / plane.block_bytes) fail("plane offset overflow");
            slices.push_back({static_cast<uint8_t*>(plane.base) + b * plane.block_bytes, plane.block_bytes,
                              plane.cow->blocks[b]});
        }
        const auto key = Q4VramRadixCache::key_for(chain, static_cast<uint32_t>(b), engine.kv_layout_,
                                                   engine.gdn_state_dtype_, model_identity_hash);
        visit(key, block_tokens, std::span<const Q4VramRadixCache::Slice>(slices.data(), slices.size()));
    }
}

template<class Engine>
bool q4_vram_prefix_eligible(Q4VramRadixCache& cache, Engine& engine, const Q4PrefixEntry& entry) {
    if (!cache.enabled() || !engine.kv_unified() || engine.cfg_.has_mtp) return false;
    if (entry.ranks.size() != 1 || entry.ranks[0].has_mtp || entry.has_mtp || entry.has_dflash ||
        !entry.images.empty() || entry.split_len < 0) return false;
    const auto& snap = entry.ranks[0];
    if (entry.tokens.size() < Q4VramRadixCache::kBlockTokens || engine.max_seq_ <= 0 ||
        entry.tokens.size() > static_cast<size_t>(engine.max_seq_) ||
        entry.tokens.size() != static_cast<size_t>(snap.len)) return false;
    const int ratio = engine.cfg_.indexer_compress_ratio;
    return ratio > 0 && (Q4VramRadixCache::kBlockTokens % static_cast<size_t>(ratio)) == 0;
}

// After a successful synchronous restore or completion of an asynchronous upload, the caller must have
// selected the same slot. This only publishes complete immutable KV blocks; it does not duplicate any
// mutable-state DMA or modify the shared snapshot.
template<class Engine>
void q4_remember_vram_prefix(Q4VramRadixCache& cache, Engine& engine, const Q4PrefixEntry& entry,
                             uint64_t model_identity_hash, bool pinned) {
    if (!q4_vram_prefix_eligible(cache, engine, entry)) return;
    (void)cache.store_many([&](auto&& emit) {
        q4_visit_vram_blocks(engine, entry, model_identity_hash, emit);
    }, pinned);
}

// Single-rank fast path using the same rank/COW and staging contract as restore_prefix_entry. The caller
// must already have selected the target slot and must keep it out of execution. Returns true only after
// the slot is fully restored; false means the caller runs the ordinary H2D/asynchronous fallback.
template<class Engine>
bool q4_try_restore_vram_prefix(Q4VramRadixCache& cache, Engine& engine, const Q4PrefixEntry& entry,
                                uint64_t model_identity_hash) {
    if (!q4_vram_prefix_eligible(cache, engine, entry) || !cache.size()) return false;
    const auto& snap = entry.ranks[0];
    validate_q4_rank_snapshot_gdn_dtype(snap, engine.gdn_state_dtype_, engine.gdn_sstate_layer_bytes());
    engine.flush_async_prefix_entry();
    engine.l0_.drain_deferred();
    engine.ensure_slot_kv_capacity(engine.active_slot_, snap.len); // exact slot capacity before any D2D

    std::vector<uint8_t> hits;
    hits.reserve(static_cast<size_t>(snap.len) / Q4VramRadixCache::kBlockTokens);
    const bool any = cache.restore_many([&](auto&& emit) {
        q4_visit_vram_blocks(engine, entry, model_identity_hash, emit);
    }, hits);
    if (!any) return false; // no device plane was modified, so the ordinary upload path is unaffected

    Q4PrefixEntry state;
    state.tokens = entry.tokens;
    state.gdn_state_dtype = entry.gdn_state_dtype;
    state.split_len = entry.split_len;
    state.ranks = entry.ranks; // non-COW mutable state is deep-copied; COW payloads remain shared
    auto& mutable_state = state.ranks.front();

    using L0Type = typename std::remove_reference_t<decltype(engine.l0_)>;
    const typename L0Type::DmaUnwindGuard guard(engine.l0_);
    auto missing = [&](void* dst, Q4CowBuf& cow) {
        for (size_t b = 0; b < cow.blocks.size(); ++b) {
            if (b < hits.size() && hits[b]) continue;
            const auto& blk = cow.blocks[b];
            if (!blk || blk->empty()) continue;
            // The original entry keeps the host source alive; all appended copies are synchronized once below.
            engine.l0_.h2d(static_cast<uint8_t*>(dst) + b * cow.block_bytes, blk->data(), blk->size());
        }
        cow.clear(); // strip only this temporary state view, never the shared snapshot
    };

    const int layers = engine.total_state_layers();
    for (int i = 0; i < layers; ++i) {
        auto& lw = engine.state_layer(i);
        if (lw.is_linear) continue;
        const size_t li = static_cast<size_t>(i);
        missing(lw.k_cache, mutable_state.k_cache[li]);
        missing(lw.v_cache, mutable_state.v_cache[li]);
        if (engine.kv_scale_row() != 0) {
            missing(lw.k_scale, mutable_state.k_scale[li]);
            missing(lw.v_scale, mutable_state.v_scale[li]);
        }
        missing(lw.idx_k_pool, mutable_state.idx_k_pool[li]);
    }
    engine.l0_.sync();
    engine.restore_prefix_entry(state);
    return true;
}

// Call on a successfully uploaded, reselected slot, before releasing the upload's snapshot.
template<class Engine>
void q4_remember_restored_prefix(Q4PrefixCache& host, Engine& engine, const Q4PrefixEntry& entry) {
    if constexpr (requires { engine.kv_zc_enabled(); }) {
        if (engine.kv_zc_enabled()) {
            engine.zc_publish_prefix(entry.tokens, entry.split_len);
            return;
        }
    }
    if constexpr (requires { engine.l0_; engine.state_layer(0); }) {
        const auto& [cache, identity] = host.vram;
        if (cache) q4_remember_vram_prefix(*cache, engine, entry, identity, host.is_pinned(entry));
    }
}

// Supply an empty pending handle only where the ordinary async path is allowed. Never publish
// the slot's contents until the upload has completed. TP/PP retain the original group restore.
template<class Engine, class Upload = std::nullptr_t>
void q4_restore_cached_prefix(Q4PrefixCache& host, Engine& engine,
                              const std::shared_ptr<const Q4PrefixEntry>& entry, Upload* pending = nullptr) {
    if constexpr (requires { engine.zc_try_restore_prefix(*entry); }) {
        if (engine.kv_zc_enabled()) {
            // Paged engines have no contiguous KV buffers for a fallback upload.
            if (!engine.zc_try_restore_prefix(*entry))
                throw std::runtime_error("Qwen4 paged prefix restore rejected");
            return;
        }
    }
    bool restored = false;
    if constexpr (requires { engine.l0_; engine.state_layer(0); }) {
        const auto& [cache, identity] = host.vram;
        restored = cache && q4_try_restore_vram_prefix(*cache, engine, *entry, identity);
        if constexpr (requires { *pending = engine.begin_prefix_upload(entry); }) {
            if (!restored && pending) {
                *pending = engine.begin_prefix_upload(entry);
                if (*pending) return;
            }
        }
    }
    if (!restored) engine.restore_prefix_entry(*entry);
    q4_remember_restored_prefix(host, engine, *entry);
}

} // namespace xe2
