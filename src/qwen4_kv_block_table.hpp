// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

// Zero-copy shared-prefix paged KV block table for Qwen4 (opt-in XE_KV_ZEROCOPY_PREFIX=1).
//
// Thin thread-safe adapter over the universal xe2::core::PagedKvTable primitive.
// Each physical block covers kBlockTokens (1024) token positions across all local QSA layers.
// Within one layer's device allocation, planes are packed contiguously at 64B-aligned offsets:
//   [ K_cache (1024 * Hkv * 256 B)
//   | V_cache (1024 * Hkv * 256 B)
//   | K_scale (1024 * Hkv * 4 B)
//   | V_scale (1024 * Hkv * 4 B)
//   | idx_k_pool (256 * 128 * 2 B) ]
// Total per QSA layer (Hkv=2, D=256, INT8): 1,104 KiB (~1.078 MiB).
// Total across 10 QSA layers: 11,040 KiB (~10.781 MiB) per 1024-token block.

#include "xe_core/paged_kv_table.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace xe2 {

inline uint64_t q4_blk_extend_hash(uint64_t chain, const int32_t* tokens, size_t n) noexcept {
    return core::paged_kv_extend_hash(chain, tokens, n);
}

// Startup compatibility gate for XE_KV_ZEROCOPY_PREFIX=1 on Qwen4.
// Fails closed before loading weights when paired with speculative paths that do
// not support zero-copy paged KV tables (--dflash, or --mtp-k > 0 with --max-concurrent > 1).
inline void q4_check_kv_zerocopy_prefix_supported(bool zc_enabled,
                                                  bool qwen4_full_type,
                                                  bool has_dflash,
                                                  int mtp_k,
                                                  int max_concurrent) {
    if (!zc_enabled || !qwen4_full_type) return;
    if (has_dflash) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_ZEROCOPY_PREFIX=1 is not compatible with --dflash "
            "(unset XE_KV_ZEROCOPY_PREFIX or omit --dflash)");
    }
    if (mtp_k > 0 && max_concurrent > 1) {
        throw std::runtime_error(
            "Fail-closed: XE_KV_ZEROCOPY_PREFIX=1 is not compatible with --mtp-k > 0 "
            "under --max-concurrent > 1 (unset XE_KV_ZEROCOPY_PREFIX, use --mtp-k 0, "
            "or use --max-concurrent 1)");
    }
}

struct Q4KvBlockGeom {
    static constexpr size_t kBlockTokens = 1024;
    static constexpr size_t kBlockShift = 10;
    static constexpr size_t kBlockMask = kBlockTokens - 1;
    static constexpr size_t kIdxCompressRatio = 4;
    static constexpr size_t kIdxGroupsPerBlock = kBlockTokens / kIdxCompressRatio; // 256
    static constexpr size_t kIdxHeadDim = 128;

    int num_qsa_layers = 0;
    int hkv = 0;
    int head_dim = 256;
    size_t k_elem_bytes = 1; // INT8 = 1
    size_t scale_bytes = 4;  // FP32 = 4

    size_t k_bytes() const noexcept { return kBlockTokens * static_cast<size_t>(hkv) * static_cast<size_t>(head_dim) * k_elem_bytes; }
    size_t v_bytes() const noexcept { return k_bytes(); }
    size_t ks_bytes() const noexcept { return kBlockTokens * static_cast<size_t>(hkv) * scale_bytes; }
    size_t vs_bytes() const noexcept { return ks_bytes(); }
    size_t pool_bytes() const noexcept { return kIdxGroupsPerBlock * kIdxHeadDim * sizeof(uint16_t); }

    size_t k_off() const noexcept { return 0; }
    size_t v_off() const noexcept { return k_bytes(); }
    size_t ks_off() const noexcept { return v_off() + v_bytes(); }
    size_t vs_off() const noexcept { return ks_off() + ks_bytes(); }
    size_t pool_off() const noexcept { return vs_off() + vs_bytes(); }
    size_t layer_block_bytes() const noexcept { return pool_off() + pool_bytes(); }
    uint64_t bundle_bytes() const noexcept {
        return static_cast<uint64_t>(num_qsa_layers) * static_cast<uint64_t>(layer_block_bytes());
    }

    bool valid() const noexcept {
        return num_qsa_layers > 0 && hkv > 0 && head_dim == 256 && k_elem_bytes == 1 && scale_bytes == 4;
    }

    core::PagedKvGeom to_core_geom() const noexcept {
        return core::PagedKvGeom{kBlockTokens, num_qsa_layers, layer_block_bytes()};
    }
};

class Q4KvBlockPool {
public:
    static constexpr size_t kBlockTokens = Q4KvBlockGeom::kBlockTokens;

    struct Backend {
        virtual ~Backend() = default;
        virtual void* alloc_block(size_t bytes) = 0;
        virtual void free_block(void* ptr, size_t bytes) noexcept = 0;
        virtual void* alloc_host_block(size_t bytes) { return alloc_block(bytes); }
        virtual void free_host_block(void* ptr, size_t bytes) noexcept { free_block(ptr, bytes); }
        virtual void d2d(void* dst, const void* src, size_t bytes) = 0;
        virtual void h2d(void* dst, const void* src, size_t bytes) = 0;
        virtual void d2h(void* dst, const void* src, size_t bytes) = 0;
        virtual void sync() = 0;
    };

    using Key = core::PagedKvKey;
    using Stats = core::PagedKvStats;

    struct KeyContext {
        int32_t split_len = 0;
        uint32_t kv_layout_wire = 0;
        uint8_t gdn_dtype = 0;
        uint64_t model_identity_hash = 0;

        core::PagedKvKeyContext to_core() const noexcept {
            return core::PagedKvKeyContext{split_len, kv_layout_wire, gdn_dtype, model_identity_hash};
        }
    };

    Q4KvBlockPool(Backend& backend, Q4KvBlockGeom geom, int max_slots, int max_blocks,
                  size_t max_cached_blocks = 512)
        : geom_(geom), adapter_{backend},
          table_(adapter_, validate_geom(geom), max_slots, max_blocks, max_cached_blocks) {}

    Q4KvBlockPool(const Q4KvBlockPool&) = delete;
    Q4KvBlockPool& operator=(const Q4KvBlockPool&) = delete;

    const Q4KvBlockGeom& geom() const noexcept { return geom_; }
    int max_slots() const noexcept { return table_.max_slots(); }
    int max_blocks() const noexcept { return table_.max_blocks(); }

    bool ensure_slot_blocks(int slot_id, int needed_tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.ensure_slot_blocks(slot_id, needed_tokens);
    }

    bool ensure_slot_blocks_streaming(int slot_id, int needed_tokens, int resident_blocks, int pin_head_blocks = 1) {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.ensure_slot_blocks_streaming(slot_id, needed_tokens, resident_blocks, pin_head_blocks);
    }

    size_t demote_cold_blocks(int slot_id, int resident_blocks, int active_end_block, int pin_head_blocks = 1) {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.demote_cold_blocks(slot_id, resident_blocks, active_end_block, pin_head_blocks, geom_.pool_off());
    }

    bool is_host_block(int32_t pid) const {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.is_host_block(pid);
    }

    size_t count_slot_host_blocks(int slot_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.count_slot_host_blocks(slot_id);
    }

    void collect_slot_layer_host_blocks(int qsa_layer_idx, int slot_id, uint64_t* out_ptrs, int max_blocks,
                                        std::vector<std::pair<int, const void*>>& out_host_blks) const {
        std::lock_guard<std::mutex> lk(mu_);
        table_.collect_slot_layer_host_blocks(qsa_layer_idx, slot_id, out_ptrs, max_blocks, out_host_blks);
    }

    bool prepare_slot_write(int slot_id, int start_pos, int end_pos) {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.prepare_slot_write(slot_id, start_pos, end_pos);
    }

    size_t publish_prefix_blocks(int slot_id, const KeyContext& ctx,
                                 const int32_t* tokens, size_t token_count) {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.publish_prefix_blocks(slot_id, ctx.to_core(), tokens, token_count);
    }

    size_t try_attach_shared_prefix(int slot_id, const KeyContext& ctx,
                                    const int32_t* tokens, size_t token_count) {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.try_attach_shared_prefix(slot_id, ctx.to_core(), tokens, token_count);
    }

    size_t prepare_restore(int slot_id, const KeyContext& ctx,
                           const int32_t* tokens, size_t count) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t attached = table_.try_attach_shared_prefix(slot_id, ctx.to_core(), tokens, count);
        if (attached == 0) table_.release_slot(slot_id);
        table_.ensure_slot_blocks(slot_id, static_cast<int>(count));
        return attached;
    }

    void release_slot(int slot_id) {
        std::lock_guard<std::mutex> lk(mu_);
        table_.release_slot(slot_id);
    }

    size_t evict_unused_cached(size_t max_blocks) {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.evict_unused_cached(max_blocks);
    }

    size_t trim_free_blocks() {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.trim_free_blocks();
    }

    void fill_slot_layer_ptrs(int qsa_layer_idx, int slot_id, uint64_t* out_ptrs, int stride) const {
        std::lock_guard<std::mutex> lk(mu_);
        table_.fill_slot_layer_ptrs(qsa_layer_idx, slot_id, out_ptrs, stride);
    }

    void fill_layer_ptr_table(int qsa_layer_idx, const int* slot_ids, int num_slots,
                              uint64_t* out_tbl) const {
        std::lock_guard<std::mutex> lk(mu_);
        table_.fill_layer_ptr_table(qsa_layer_idx, slot_ids, num_slots, out_tbl);
    }

    bool take_slot_dirty(int slot_id) {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.take_slot_dirty(slot_id);
    }

    int32_t slot_phys_id(int slot_id, size_t logical_blk) const {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.slot_phys_id(slot_id, logical_blk);
    }

    uint32_t phys_refcount(int32_t pid) const {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.phys_refcount(pid);
    }

    void* block_layer_ptr(int32_t pid, int qsa_layer_idx) const {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.block_layer_ptr(pid, qsa_layer_idx);
    }

    size_t slot_num_blocks(int slot_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.slot_num_blocks(slot_id);
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return table_.stats();
    }

private:
    struct BackendRef {
        Backend& b;
        void* alloc_block(size_t bytes) { return b.alloc_block(bytes); }
        void free_block(void* ptr, size_t bytes) noexcept { b.free_block(ptr, bytes); }
        void* alloc_host_block(size_t bytes) { return b.alloc_host_block(bytes); }
        void free_host_block(void* ptr, size_t bytes) noexcept { b.free_host_block(ptr, bytes); }
        void d2d(void* dst, const void* src, size_t bytes) { b.d2d(dst, src, bytes); }
        void d2h(void* dst, const void* src, size_t bytes) { b.d2h(dst, src, bytes); }
        void sync() { b.sync(); }
    };

    static core::PagedKvGeom validate_geom(const Q4KvBlockGeom& g) {
        if (!g.valid()) throw std::invalid_argument("Q4KvBlockPool: invalid block geometry");
        return g.to_core_geom();
    }

    Q4KvBlockGeom geom_;
    BackendRef adapter_;
    mutable std::mutex mu_;
    core::PagedKvTable<BackendRef> table_;
};

} // namespace xe2
