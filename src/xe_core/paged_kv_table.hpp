// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: zero-vtable, zero-allocation-on-hot-path paged KV block table.
// Refcounted fixed-size token blocks across N layers with O(1) free-list/trim recycling,
// zero-copy prefix sharing, COW detachment on writes to shared blocks (refcount > 1),
// open-addressing hash index with backward-shift deletion (zero tombstones) + exact
// token-witness check, intrusive doubly-linked LRU eviction (skips refcount > 1), and
// flat [num_slots, max_blocks] pointer-table export. Locking lives outside xe-core.

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace xe2::core {

inline constexpr uint32_t kPagedKvNone = UINT32_MAX;

inline uint64_t paged_kv_seed_hash(int32_t split_len) noexcept { return (1469598103934665603ULL ^ static_cast<uint32_t>(split_len)) * 1099511628211ULL; }
inline uint64_t paged_kv_extend_hash(uint64_t c, const int32_t* t, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) c = (c ^ static_cast<uint64_t>(static_cast<uint32_t>(t[i]))) * 1099511628211ULL;
    return c;
}
template <class B>
concept PagedKvBackend = requires(B& b, void* dst, const void* src, size_t n) {
    { b.alloc_block(n) } -> std::same_as<void*>;
    { b.free_block(dst, n) } noexcept;
    { b.d2d(dst, src, n) };
    { b.sync() };
};
struct PagedKvGeom {
    size_t block_tokens = 1024;
    int num_layers = 0;
    size_t layer_block_bytes = 0;
    static constexpr bool is_pow2(size_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }
    unsigned block_shift() const noexcept { unsigned s = 0; for (size_t v = block_tokens; v > 1; v >>= 1) ++s; return s; }
    size_t block_mask() const noexcept { return block_tokens - 1; }
    size_t blocks_for_tokens(int t) const noexcept { return t <= 0 ? 0u : ((static_cast<size_t>(t) + block_tokens - 1u) >> block_shift()); }
    uint64_t bundle_bytes() const noexcept { return static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(layer_block_bytes); }
    bool valid() const noexcept { return block_tokens >= 16 && is_pow2(block_tokens) && num_layers > 0 && layer_block_bytes > 0; }
};
struct PagedKvKey {
    uint64_t prefix_chain_hash = 0;
    uint32_t block_idx = 0, kv_layout_wire = 0;
    uint64_t model_identity_hash = 0;
    uint8_t state_dtype = 0;
    bool operator==(const PagedKvKey&) const = default;
};
struct PagedKvKeyContext { int32_t split_len = 0; uint32_t kv_layout_wire = 0; uint8_t state_dtype = 0; uint64_t model_identity_hash = 0; };

struct PagedKvStats {
    size_t unique_phys_blocks = 0, free_list_blocks = 0, total_allocated_blocks = 0, cached_entries = 0;
    size_t total_slot_refs = 0, unique_slot_blocks = 0, shared_slot_refs_saved = 0;
    uint64_t live_vram_bytes = 0, pool_vram_bytes = 0, private_equiv_bytes = 0, bytes_saved = 0;
    uint64_t cow_detaches = 0, cow_bytes_copied = 0, zc_attach_blocks = 0, zc_attach_calls = 0, evictions = 0;
    size_t vram_allocated_blocks = 0, host_allocated_blocks = 0;
    uint64_t pool_host_bytes = 0, demotions_to_host = 0;
};

template <PagedKvBackend Backend>
class PagedKvTable {
public:
    PagedKvTable(Backend& backend, PagedKvGeom geom, int max_slots, int max_blocks,
                 size_t max_cached_blocks = 512, size_t max_phys_blocks = 0)
        : backend_(backend), geom_(geom), block_shift_(geom.block_shift()),
          max_slots_(max_slots), max_blocks_(max_blocks), max_cached_blocks_(max_cached_blocks) {
        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        if (!geom_.valid() || max_slots_ <= 0 || max_blocks_ <= 0)
            throw std::invalid_argument("PagedKvTable: invalid geometry or limits");
        const size_t sc = static_cast<size_t>(max_slots_), bc = static_cast<size_t>(max_blocks_);
        if (sc > kMax / bc) throw std::overflow_error("PagedKvTable: slot overflow");
        const size_t slot_entries = sc * bc;
        if (max_phys_blocks == 0) {
            if (slot_entries > kMax - max_cached_blocks_) throw std::overflow_error("PagedKvTable: phys overflow");
            max_phys_blocks = slot_entries + max_cached_blocks_;
        }
        const size_t n_lay = static_cast<size_t>(geom_.num_layers);
        if (max_phys_blocks == 0 || max_phys_blocks > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
            max_phys_blocks > kMax / n_lay)
            throw std::invalid_argument("PagedKvTable: max_phys_blocks out of range");
        if (max_cached_blocks_ > 0 && (max_cached_blocks_ > kMax / geom_.block_tokens || max_cached_blocks_ >= kPagedKvNone))
            throw std::overflow_error("PagedKvTable: witness overflow");
        max_phys_blocks_ = max_phys_blocks;
        phys_.resize(max_phys_blocks_);
        phys_ptrs_.assign(max_phys_blocks_ * n_lay, nullptr);
        free_ids_.reserve(max_phys_blocks_);
        trimmed_ids_.reserve(max_phys_blocks_);
        slots_.assign(slot_entries, -1);
        slot_len_.assign(sc, 0u);
        slot_dirty_.assign(sc, 1u);
        attach_scratch_.assign(bc, -1);
        if (max_cached_blocks_ > 0) {
            size_t cap = 16;
            while (cap < max_cached_blocks_ * 2u) {
                if (cap > kMax / 2u) throw std::overflow_error("PagedKvTable: hash overflow");
                cap <<= 1;
            }
            bucket_mask_ = cap - 1u;
            buckets_.assign(cap, kPagedKvNone);
            nodes_.resize(max_cached_blocks_);
            witness_.assign(max_cached_blocks_ * geom_.block_tokens, 0);
            free_entries_.reserve(max_cached_blocks_);
            for (size_t i = max_cached_blocks_; i-- > 0;) free_entries_.push_back(static_cast<uint32_t>(i));
        }
    }

    ~PagedKvTable() {
        const size_t lb = geom_.layer_block_bytes, n_lay = static_cast<size_t>(geom_.num_layers);
        for (size_t pid = 0; pid < phys_count_; ++pid) if (phys_[pid].has_mem) {
            void** ptrs = phys_ptrs_.data() + pid * n_lay;
            for (size_t l = 0; l < n_lay; ++l) {
                if (!ptrs[l]) continue;
                if (phys_[pid].on_host) free_host_or_dev(ptrs[l], lb);
                else backend_.free_block(ptrs[l], lb);
                ptrs[l] = nullptr;
            }
            phys_[pid] = PhysBlock{};
        }
    }
    PagedKvTable(const PagedKvTable&) = delete;
    PagedKvTable& operator=(const PagedKvTable&) = delete;
    const PagedKvGeom& geom() const noexcept { return geom_; }
    int max_slots() const noexcept { return max_slots_; }
    int max_blocks() const noexcept { return max_blocks_; }
    size_t max_cached_blocks() const noexcept { return max_cached_blocks_; }
    size_t max_phys_blocks() const noexcept { return max_phys_blocks_; }
    bool ensure_slot_blocks(int slot_id, int needed_tokens) {
        check_slot(slot_id);
        if (needed_tokens <= 0) return false;
        const bool grew = grow_slot_to(slot_id, blocks_for(needed_tokens));
        if (grew) slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
        return grew;
    }

    bool ensure_slot_blocks_streaming(int slot_id, int needed_tokens, int resident_blocks, int pin_head_blocks = 1) {
        check_slot(slot_id);
        if (needed_tokens <= 0) return false;
        const size_t need = blocks_for(needed_tokens);
        size_t& len = slot_len_[static_cast<size_t>(slot_id)];
        if (len >= need) return false;
        int32_t* tbl = slot_row(slot_id);
        const int tail_keep = std::max(1, resident_blocks - std::max(0, pin_head_blocks));
        const int cold_end = static_cast<int>(need) - tail_keep;
        while (len < need) {
            const int b = static_cast<int>(len);
            const bool want_host = (resident_blocks > 0) && (b >= pin_head_blocks) && (b < cold_end);
            const int32_t pid = want_host ? alloc_host_phys() : alloc_phys();
            tbl[len++] = pid;
            add_slot_ref(pid);
        }
        slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
        return true;
    }

    size_t demote_cold_blocks(int slot_id, int resident_blocks, int active_end_block, int pin_head_blocks, size_t copy_bytes) {
        check_slot(slot_id);
        if (resident_blocks <= 0 || active_end_block < 0) return 0;
        const size_t len = slot_len_[static_cast<size_t>(slot_id)];
        if (len == 0) return 0;
        const int tail_keep = std::max(1, resident_blocks - std::max(0, pin_head_blocks));
        const int cold_end = active_end_block - tail_keep + 1;
        if (cold_end <= pin_head_blocks) return 0;
        int32_t* tbl = slot_row(slot_id);
        const size_t n_lay = static_cast<size_t>(geom_.num_layers);
        const size_t max_b = std::min(len, static_cast<size_t>(cold_end));
        struct Pending { size_t b; int32_t old_pid; int32_t hpid; };
        std::vector<Pending> pending;
        try {
            for (size_t b = static_cast<size_t>(std::max(0, pin_head_blocks)); b < max_b; ++b) {
                const int32_t old_pid = tbl[b];
                if (old_pid < 0 || static_cast<size_t>(old_pid) >= phys_count_) continue;
                const auto& old_pb = phys_[static_cast<size_t>(old_pid)];
                if (old_pb.on_host || old_pb.refcount != 1u) continue;
                const int32_t hpid = alloc_host_phys();
                pending.push_back({b, old_pid, hpid});
                void* const* src = phys_ptrs_.data() + static_cast<size_t>(old_pid) * n_lay;
                void** dst = phys_ptrs_.data() + static_cast<size_t>(hpid) * n_lay;
                for (size_t l = 0; l < n_lay; ++l) copy_d2h(dst[l], src[l], copy_bytes);
            }
            if (pending.empty()) return 0;
            backend_.sync();
        } catch (...) {
            bool drained = pending.empty();
            if (!drained) {
                try { backend_.sync(); drained = true; } catch (...) {}
            }
            if (drained) {
                for (const auto& pd : pending) free_host_ids_.push_back(pd.hpid);
            }
            throw;
        }
        for (const auto& pd : pending) {
            add_slot_ref(pd.hpid);
            tbl[pd.b] = pd.hpid;
            drop_slot_ref(pd.old_pid);
            ++demotions_to_host_;
        }
        slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
        return pending.size();
    }

    bool prepare_slot_write(int slot_id, int start_pos, int end_pos) {
        check_slot(slot_id);
        if (end_pos <= 0 || start_pos >= end_pos) return false;
        if (start_pos < 0) start_pos = 0;
        bool changed = grow_slot_to(slot_id, blocks_for(end_pos));
        int32_t* tbl = slot_row(slot_id);
        const size_t b0 = static_cast<size_t>(start_pos) >> block_shift_;
        const size_t b1 = static_cast<size_t>(end_pos - 1) >> block_shift_;
        const size_t lb = geom_.layer_block_bytes, n_lay = static_cast<size_t>(geom_.num_layers);
        for (size_t b = b0; b <= b1; ++b) attach_scratch_[b] = -1;
        bool did_copy = false;
        try {
            for (size_t b = b0; b <= b1; ++b) {
                const int32_t old_pid = tbl[b];
                const auto& old_pb = phys_[static_cast<size_t>(old_pid)];
                if (old_pb.refcount <= 1u) continue;
                const bool on_host = old_pb.on_host;
                const int32_t new_pid = on_host ? alloc_host_phys() : alloc_phys();
                attach_scratch_[b] = new_pid;
                void* const* src = phys_ptrs_.data() + static_cast<size_t>(old_pid) * n_lay;
                void** dst = phys_ptrs_.data() + static_cast<size_t>(new_pid) * n_lay;
                if (on_host) {
                    for (size_t l = 0; l < n_lay; ++l) std::memcpy(dst[l], src[l], lb);
                } else {
                    for (size_t l = 0; l < n_lay; ++l) backend_.d2d(dst[l], src[l], lb);
                    did_copy = true;
                }
            }
            if (did_copy) backend_.sync();
        } catch (...) {
            bool drained = !did_copy;
            if (!drained) {
                try {
                    backend_.sync();
                    drained = true;
                } catch (...) {
                }
            }
            if (drained) {
                for (size_t b = b0; b <= b1; ++b) {
                    const int32_t pid = attach_scratch_[b];
                    if (pid < 0) continue;
                    if (phys_[static_cast<size_t>(pid)].on_host) free_host_ids_.push_back(pid);
                    else free_ids_.push_back(pid);
                }
            }
            for (size_t b = b0; b <= b1; ++b) attach_scratch_[b] = -1;
            throw;
        }
        for (size_t b = b0; b <= b1; ++b) {
            const int32_t new_pid = attach_scratch_[b];
            attach_scratch_[b] = -1;
            if (new_pid < 0) continue;
            const int32_t old_pid = tbl[b];
            add_slot_ref(new_pid);
            tbl[b] = new_pid;
            drop_slot_ref(old_pid);
            ++cow_detaches_;
            cow_bytes_copied_ += geom_.bundle_bytes();
            changed = true;
        }
        if (changed) slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
        return changed;
    }

    size_t publish_prefix_blocks(int slot_id, const PagedKvKeyContext& ctx,
                                 const int32_t* tokens, size_t token_count) {
        check_slot(slot_id);
        if (max_cached_blocks_ == 0 || !tokens) return 0;
        const size_t full = token_count >> block_shift_;
        if (full == 0 || slot_len_[static_cast<size_t>(slot_id)] < full) return 0;
        const int32_t* tbl = slot_row(slot_id);
        const size_t bt = geom_.block_tokens;
        uint64_t chain = paged_kv_seed_hash(ctx.split_len);
        size_t published = 0;
        for (size_t b = 0; b < full; ++b) {
            const int32_t* btok = tokens + b * bt;
            chain = paged_kv_extend_hash(chain, btok, bt);
            const PagedKvKey key{chain, static_cast<uint32_t>(b), ctx.kv_layout_wire, ctx.model_identity_hash, ctx.state_dtype};
            const uint32_t found = hash_find(key);
            if (found != kPagedKvNone) {
                if (std::memcmp(witness_ptr(found), btok, bt * sizeof(int32_t)) != 0) break;
                lru_touch(found);
                continue;
            }
            if (free_entries_.empty() && evict_unused_cached(1u) == 0u) break;
            const uint32_t e = free_entries_.back();
            free_entries_.pop_back();
            const int32_t pid = tbl[b];
            auto& pb = phys_[static_cast<size_t>(pid)];
            if (pb.refcount++ == 0u) ++unique_phys_blocks_;
            pb.sealed = true;
            nodes_[e] = Node{key, pid, kPagedKvNone, kPagedKvNone};
            std::memcpy(witness_ptr(e), btok, bt * sizeof(int32_t));
            hash_insert(e);
            lru_push_back(e);
            ++cached_count_;
            ++published;
        }
        return published;
    }

    size_t try_attach_shared_prefix(int slot_id, const PagedKvKeyContext& ctx,
                                    const int32_t* tokens, size_t token_count) {
        check_slot(slot_id);
        if (max_cached_blocks_ == 0 || !tokens) return 0;
        const size_t full = std::min(token_count >> block_shift_, static_cast<size_t>(max_blocks_));
        if (full == 0) return 0;
        const size_t bt = geom_.block_tokens;
        uint64_t chain = paged_kv_seed_hash(ctx.split_len);
        size_t hit_n = 0;
        for (size_t b = 0; b < full; ++b) {
            const int32_t* btok = tokens + b * bt;
            chain = paged_kv_extend_hash(chain, btok, bt);
            const PagedKvKey key{chain, static_cast<uint32_t>(b), ctx.kv_layout_wire, ctx.model_identity_hash, ctx.state_dtype};
            const uint32_t found = hash_find(key);
            if (found == kPagedKvNone || std::memcmp(witness_ptr(found), btok, bt * sizeof(int32_t)) != 0) break;
            attach_scratch_[hit_n++] = nodes_[found].phys_id;
            lru_touch(found);
        }
        if (hit_n == 0) return 0;
        // Retain incoming refs before dropping old ones so self-attach never drops refcount to 0.
        for (size_t i = 0; i < hit_n; ++i) add_slot_ref(attach_scratch_[i]);
        int32_t* tbl = slot_row(slot_id);
        size_t& len = slot_len_[static_cast<size_t>(slot_id)];
        for (size_t i = 0; i < len; ++i) drop_slot_ref(tbl[i]);
        std::memcpy(tbl, attach_scratch_.data(), hit_n * sizeof(int32_t));
        len = hit_n;
        slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
        ++zc_attach_calls_;
        zc_attach_blocks_ += hit_n;
        return hit_n;
    }

    void release_slot(int slot_id) noexcept {
        if (slot_id < 0 || slot_id >= max_slots_) return;
        size_t& len = slot_len_[static_cast<size_t>(slot_id)];
        if (len == 0) return;
        int32_t* tbl = slot_row(slot_id);
        for (size_t i = 0; i < len; ++i) drop_slot_ref(tbl[i]);
        len = 0;
        slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
    }

    size_t evict_unused_cached(size_t max_blocks) noexcept {
        size_t evicted = 0;
        for (uint32_t cur = lru_head_; cur != kPagedKvNone && evicted < max_blocks;) {
            const uint32_t next = nodes_[cur].next;
            const int32_t pid = nodes_[cur].phys_id;
            if (phys_[static_cast<size_t>(pid)].refcount <= 1u) {
                lru_unlink(cur);
                hash_erase(nodes_[cur].key);
                nodes_[cur].phys_id = -1;
                free_entries_.push_back(cur);
                --cached_count_;
                dec_ref(pid);
                ++evicted;
                ++evictions_;
            }
            cur = next;
        }
        return evicted;
    }

    size_t trim_free_blocks() noexcept {
        const size_t n = free_ids_.size(), lb = geom_.layer_block_bytes, n_lay = static_cast<size_t>(geom_.num_layers);
        for (int32_t pid : free_ids_) {
            auto& pb = phys_[static_cast<size_t>(pid)];
            if (!pb.has_mem) continue;
            void** ptrs = phys_ptrs_.data() + static_cast<size_t>(pid) * n_lay;
            for (size_t l = 0; l < n_lay; ++l) {
                if (ptrs[l]) backend_.free_block(ptrs[l], lb);
                ptrs[l] = nullptr;
            }
            pb.has_mem = false;
            --total_alloc_blocks_;
            trimmed_ids_.push_back(pid);
        }
        free_ids_.clear();
        return n;
    }

    void fill_slot_layer_ptrs(int layer_idx, int slot_id, uint64_t* out_ptrs, int stride) const {
        check_slot(slot_id);
        if (layer_idx < 0 || layer_idx >= geom_.num_layers) throw std::out_of_range("PagedKvTable: layer_idx");
        const size_t n_lay = static_cast<size_t>(geom_.num_layers);
        const int32_t* tbl = slot_row(slot_id);
        const int n = std::min<int>(static_cast<int>(slot_len_[static_cast<size_t>(slot_id)]), std::max(0, stride));
        for (int b = 0; b < n; ++b)
            out_ptrs[b] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
                phys_ptrs_[static_cast<size_t>(tbl[b]) * n_lay + static_cast<size_t>(layer_idx)]));
        if (n < stride) std::memset(out_ptrs + n, 0, static_cast<size_t>(stride - n) * sizeof(uint64_t));
    }

    void fill_layer_ptr_table(int layer_idx, const int* slot_ids, int num_slots, uint64_t* out_tbl) const {
        for (int r = 0; r < num_slots; ++r)
            fill_slot_layer_ptrs(layer_idx, slot_ids[r],
                                 out_tbl + static_cast<size_t>(r) * static_cast<size_t>(max_blocks_), max_blocks_);
    }

    bool take_slot_dirty(int s) { check_slot(s); bool d = slot_dirty_[s] != 0u; slot_dirty_[s] = 0u; return d; }
    int32_t slot_phys_id(int s, size_t b) const { check_slot(s); return b < slot_len_[s] ? slot_row(s)[b] : -1; }
    size_t slot_num_blocks(int s) const { check_slot(s); return slot_len_[s]; }
    uint32_t phys_refcount(int32_t pid) const noexcept {
        return (pid >= 0 && static_cast<size_t>(pid) < phys_count_) ? phys_[pid].refcount : 0u;
    }
    void* block_layer_ptr(int32_t pid, int l) const noexcept {
        if (pid < 0 || static_cast<size_t>(pid) >= phys_count_ || l < 0 || l >= geom_.num_layers || !phys_[pid].has_mem)
            return nullptr;
        return phys_ptrs_[static_cast<size_t>(pid) * static_cast<size_t>(geom_.num_layers) + static_cast<size_t>(l)];
    }
    bool is_host_block(int32_t pid) const noexcept {
        return pid >= 0 && static_cast<size_t>(pid) < phys_count_ && phys_[static_cast<size_t>(pid)].on_host;
    }
    size_t count_slot_host_blocks(int slot_id) const {
        check_slot(slot_id);
        const int32_t* tbl = slot_row(slot_id);
        const size_t len = slot_len_[static_cast<size_t>(slot_id)];
        size_t n = 0;
        for (size_t b = 0; b < len; ++b) if (is_host_block(tbl[b])) ++n;
        return n;
    }
    void collect_slot_layer_host_blocks(int layer_idx, int slot_id, uint64_t* out_ptrs, int stride,
                                        std::vector<std::pair<int, const void*>>& out_host_blks) const {
        check_slot(slot_id);
        if (layer_idx < 0 || layer_idx >= geom_.num_layers) throw std::out_of_range("PagedKvTable: layer_idx");
        out_host_blks.clear();
        std::memset(out_ptrs, 0, static_cast<size_t>(std::max(0, stride)) * sizeof(uint64_t));
        const size_t n_lay = static_cast<size_t>(geom_.num_layers);
        const int32_t* tbl = slot_row(slot_id);
        const int n = std::min<int>(static_cast<int>(slot_len_[static_cast<size_t>(slot_id)]), std::max(0, stride));
        for (int b = 0; b < n; ++b) {
            const int32_t pid = tbl[b];
            if (pid < 0 || static_cast<size_t>(pid) >= phys_count_) continue;
            void* p = phys_ptrs_[static_cast<size_t>(pid) * n_lay + static_cast<size_t>(layer_idx)];
            out_ptrs[b] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
            if (phys_[static_cast<size_t>(pid)].on_host && p) out_host_blks.emplace_back(b, p);
        }
    }
    PagedKvStats stats() const noexcept {
        const size_t saved = total_slot_refs_ >= unique_slot_blocks_ ? (total_slot_refs_ - unique_slot_blocks_) : 0u;
        const size_t vram_blks = total_alloc_blocks_ >= host_alloc_blocks_ ? (total_alloc_blocks_ - host_alloc_blocks_) : 0u;
        const uint64_t bb = geom_.bundle_bytes();
        return {unique_phys_blocks_, free_ids_.size(), total_alloc_blocks_, cached_count_, total_slot_refs_,
                unique_slot_blocks_, saved, unique_phys_blocks_ * bb, vram_blks * bb,
                total_slot_refs_ * bb, saved * bb, cow_detaches_, cow_bytes_copied_,
                zc_attach_blocks_, zc_attach_calls_, evictions_,
                vram_blks, host_alloc_blocks_, host_alloc_blocks_ * bb, demotions_to_host_};
    }

private:
    struct PhysBlock { uint32_t refcount = 0, slot_refs = 0; bool sealed = false, has_mem = false, on_host = false; };
    struct Node { PagedKvKey key{}; int32_t phys_id = -1; uint32_t prev = kPagedKvNone, next = kPagedKvNone; };

    static size_t hash_key(const PagedKvKey& k) noexcept {
        uint64_t h = k.prefix_chain_hash;
        auto mix = [&](uint64_t v) noexcept { h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2); };
        mix(k.block_idx); mix(k.kv_layout_wire); mix(k.state_dtype); mix(k.model_identity_hash);
        return static_cast<size_t>(h);
    }
    size_t blocks_for(int tokens) const {
        const size_t need = (static_cast<size_t>(tokens) + geom_.block_tokens - 1u) >> block_shift_;
        if (need > static_cast<size_t>(max_blocks_)) throw std::runtime_error("PagedKvTable: exceeds max_blocks");
        return need;
    }
    void check_slot(int s) const { if (s < 0 || s >= max_slots_) throw std::out_of_range("PagedKvTable: slot_id"); }
    int32_t* slot_row(int s) noexcept { return slots_.data() + static_cast<size_t>(s) * static_cast<size_t>(max_blocks_); }
    const int32_t* slot_row(int s) const noexcept { return slots_.data() + static_cast<size_t>(s) * static_cast<size_t>(max_blocks_); }
    int32_t* witness_ptr(uint32_t e) noexcept { return witness_.data() + static_cast<size_t>(e) * geom_.block_tokens; }
    bool grow_slot_to(int slot_id, size_t need) {
        size_t& len = slot_len_[static_cast<size_t>(slot_id)];
        if (len >= need) return false;
        int32_t* tbl = slot_row(slot_id);
        while (len < need) {
            const int32_t pid = alloc_phys();
            tbl[len++] = pid;
            add_slot_ref(pid);
            slot_dirty_[static_cast<size_t>(slot_id)] = 1u;
        }
        return true;
    }
    void add_slot_ref(int32_t pid) noexcept {
        auto& pb = phys_[static_cast<size_t>(pid)];
        if (pb.refcount++ == 0u) ++unique_phys_blocks_;
        if (pb.slot_refs++ == 0u) ++unique_slot_blocks_;
        ++total_slot_refs_;
    }
    void drop_slot_ref(int32_t pid) noexcept {
        auto& pb = phys_[static_cast<size_t>(pid)];
        if (pb.slot_refs > 0u) { if (--pb.slot_refs == 0u) --unique_slot_blocks_; --total_slot_refs_; }
        dec_ref(pid);
    }
    void dec_ref(int32_t pid) noexcept {
        if (pid < 0 || static_cast<size_t>(pid) >= phys_count_) return;
        auto& pb = phys_[static_cast<size_t>(pid)];
        if (pb.refcount > 0u && --pb.refcount == 0u) {
            --unique_phys_blocks_; pb.sealed = false;
            if (pb.on_host) free_host_ids_.push_back(pid); else free_ids_.push_back(pid);
        }
    }
    void* alloc_host_or_dev(size_t lb) {
        if constexpr (requires { backend_.alloc_host_block(lb); }) return backend_.alloc_host_block(lb);
        return backend_.alloc_block(lb);
    }
    void free_host_or_dev(void* p, size_t lb) noexcept {
        if constexpr (requires { backend_.free_host_block(p, lb); }) backend_.free_host_block(p, lb);
        else backend_.free_block(p, lb);
    }
    void copy_d2h(void* dst, const void* src, size_t n) {
        if constexpr (requires { backend_.d2h(dst, src, n); }) backend_.d2h(dst, src, n);
        else backend_.d2d(dst, src, n);
    }
    int32_t alloc_host_phys() {
        if (!free_host_ids_.empty()) {
            const int32_t pid = free_host_ids_.back();
            free_host_ids_.pop_back();
            phys_[static_cast<size_t>(pid)].sealed = false;
            return pid;
        }
        const bool from_trimmed = !trimmed_ids_.empty();
        int32_t pid = -1;
        if (from_trimmed) { pid = trimmed_ids_.back(); trimmed_ids_.pop_back(); }
        else if (phys_count_ < max_phys_blocks_) pid = static_cast<int32_t>(phys_count_++);
        else throw std::runtime_error("PagedKvTable: physical block pool exhausted (host)");
        const size_t n_lay = static_cast<size_t>(geom_.num_layers), lb = geom_.layer_block_bytes;
        void** ptrs = phys_ptrs_.data() + static_cast<size_t>(pid) * n_lay;
        size_t allocated = 0;
        try {
            for (; allocated < n_lay; ++allocated) {
                void* p = alloc_host_or_dev(lb);
                if (!p) throw std::runtime_error("PagedKvTable: alloc_host_block returned null");
                ptrs[allocated] = p;
            }
        } catch (...) {
            for (size_t i = 0; i < allocated; ++i) { free_host_or_dev(ptrs[i], lb); ptrs[i] = nullptr; }
            if (from_trimmed) trimmed_ids_.push_back(pid); else --phys_count_;
            throw;
        }
        phys_[static_cast<size_t>(pid)] = PhysBlock{0u, 0u, false, true, true};
        ++total_alloc_blocks_;
        ++host_alloc_blocks_;
        return pid;
    }
    int32_t pop_free() noexcept {
        const int32_t pid = free_ids_.back();
        free_ids_.pop_back();
        phys_[static_cast<size_t>(pid)].sealed = false;
        return pid;
    }
    int32_t alloc_phys() {
        if (!free_ids_.empty()) return pop_free();
        if (((max_cached_blocks_ > 0 && cached_count_ >= max_cached_blocks_) ||
             (trimmed_ids_.empty() && phys_count_ >= max_phys_blocks_)) &&
            evict_unused_cached(1u) > 0u && !free_ids_.empty()) return pop_free();
        const bool from_trimmed = !trimmed_ids_.empty();
        int32_t pid = -1;
        if (from_trimmed) { pid = trimmed_ids_.back(); trimmed_ids_.pop_back(); }
        else if (phys_count_ < max_phys_blocks_) pid = static_cast<int32_t>(phys_count_++);
        else throw std::runtime_error("PagedKvTable: physical block pool exhausted");
        const size_t n_lay = static_cast<size_t>(geom_.num_layers), lb = geom_.layer_block_bytes;
        void** ptrs = phys_ptrs_.data() + static_cast<size_t>(pid) * n_lay;
        size_t allocated = 0;
        try {
            for (; allocated < n_lay; ++allocated) {
                void* p = backend_.alloc_block(lb);
                if (!p) throw std::runtime_error("PagedKvTable: alloc_block returned null");
                ptrs[allocated] = p;
            }
        } catch (...) {
            for (size_t i = 0; i < allocated; ++i) { backend_.free_block(ptrs[i], lb); ptrs[i] = nullptr; }
            if (from_trimmed) trimmed_ids_.push_back(pid); else --phys_count_;
            throw;
        }
        phys_[static_cast<size_t>(pid)] = PhysBlock{0u, 0u, false, true, false};
        ++total_alloc_blocks_;
        return pid;
    }
    uint32_t hash_find(const PagedKvKey& key) const noexcept {
        for (size_t i = hash_key(key) & bucket_mask_; ; i = (i + 1u) & bucket_mask_)
            if (buckets_[i] == kPagedKvNone || nodes_[buckets_[i]].key == key) return buckets_[i];
    }
    void hash_insert(uint32_t e) noexcept {
        size_t i = hash_key(nodes_[e].key) & bucket_mask_;
        while (buckets_[i] != kPagedKvNone) i = (i + 1u) & bucket_mask_;
        buckets_[i] = e;
    }
    void hash_erase(const PagedKvKey& key) noexcept {
        size_t i = hash_key(key) & bucket_mask_;
        while (buckets_[i] != kPagedKvNone && !(nodes_[buckets_[i]].key == key)) i = (i + 1u) & bucket_mask_;
        if (buckets_[i] == kPagedKvNone) return;
        buckets_[i] = kPagedKvNone;
        for (size_t j = (i + 1u) & bucket_mask_; buckets_[j] != kPagedKvNone; j = (j + 1u) & bucket_mask_) {
            const size_t h = hash_key(nodes_[buckets_[j]].key) & bucket_mask_;
            if (((i - h) & bucket_mask_) < ((j - h) & bucket_mask_)) { buckets_[i] = buckets_[j]; buckets_[j] = kPagedKvNone; i = j; }
        }
    }
    void lru_unlink(uint32_t e) noexcept {
        Node& n = nodes_[e];
        if (n.prev != kPagedKvNone) nodes_[n.prev].next = n.next; else lru_head_ = n.next;
        if (n.next != kPagedKvNone) nodes_[n.next].prev = n.prev; else lru_tail_ = n.prev;
        n.prev = n.next = kPagedKvNone;
    }
    void lru_push_back(uint32_t e) noexcept {
        Node& n = nodes_[e];
        n.prev = lru_tail_; n.next = kPagedKvNone;
        if (lru_tail_ != kPagedKvNone) nodes_[lru_tail_].next = e; else lru_head_ = e;
        lru_tail_ = e;
    }
    void lru_touch(uint32_t e) noexcept { if (e != lru_tail_) { lru_unlink(e); lru_push_back(e); } }

    Backend& backend_;
    PagedKvGeom geom_;
    unsigned block_shift_ = 10;
    int max_slots_ = 0, max_blocks_ = 0;
    size_t max_cached_blocks_ = 0, max_phys_blocks_ = 0, phys_count_ = 0;
    size_t total_alloc_blocks_ = 0, unique_phys_blocks_ = 0, total_slot_refs_ = 0, unique_slot_blocks_ = 0;
    size_t cached_count_ = 0, bucket_mask_ = 0;
    uint32_t lru_head_ = kPagedKvNone, lru_tail_ = kPagedKvNone;
    uint64_t cow_detaches_ = 0, cow_bytes_copied_ = 0, zc_attach_blocks_ = 0, zc_attach_calls_ = 0, evictions_ = 0;
    std::vector<PhysBlock> phys_;
    std::vector<void*> phys_ptrs_;
    size_t host_alloc_blocks_ = 0; uint64_t demotions_to_host_ = 0;
    std::vector<int32_t> free_ids_, free_host_ids_, trimmed_ids_, slots_, attach_scratch_, witness_;
    std::vector<size_t> slot_len_;
    std::vector<uint8_t> slot_dirty_;
    std::vector<uint32_t> buckets_, free_entries_;
    std::vector<Node> nodes_;
};

} // namespace xe2::core
