// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hy4.1-flash Engram: exact NumPy PCG64 hash multiplier derivation, n-gram hashing,
// and zero-VRAM O_DIRECT / pread + LRU RAM row store over the BF16 multi-head embedding tables.

#include "dsv41_engram_coalesce.hpp"
#include "hy41_config.hpp"
#include "qwen4_moe_tiers.hpp"
#include "safetensors.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace xe2 {

// Exact replica of `np.random.default_rng(seed + 10007 * layer_id).integers(0, half_bound, size=max_ngram_size)`
// followed by `drawn * 2 + 1`, where `half_bound = max(1, INT64_MAX / compressed_vocab_size / 2)`.
// Verified bit-exact against NumPy PCG64 + SeedSequence in tests/test_hy41_cpu.cpp.
std::vector<int64_t> hy41_draw_hash_multipliers(int seed, int layer_id_1based, int max_ngram_size,
                                                int64_t compressed_vocab_size);

struct Hy41EngramHash {
    int n_layers = 0;            // 4 Engram layers (0-based indices {1, 11, 21, 31})
    int max_ngram = 3;           // orders 2..3 (bigram + trigram)
    int heads_per_order = 8;     // 16 heads total per layer
    int pad_id = 120002;
    int seed = 0;

    // Per Engram layer:
    std::vector<std::vector<int32_t>> lookup_tables;   // [n_layers][vocab]
    std::vector<std::vector<int64_t>> multipliers;     // [n_layers][max_ngram]
    std::vector<std::vector<int64_t>> head_vocab_sizes;// [n_layers][cols]
    std::vector<std::vector<int64_t>> head_offsets;    // [n_layers][cols]

    // Document token history for streaming decode (raw token ids)
    std::vector<int32_t> history;

    int cols() const { return (max_ngram - 1) * heads_per_order; }

    void init_from_config(const Hy41Config& cfg, const std::vector<std::vector<int32_t>>& tables);
    void reset_history() { history.clear(); }
    void truncate_history(int new_len) {
        if (new_len < (int)history.size()) history.resize((size_t)std::max(0, new_len));
    }

    // Computes row indices for `n` tokens starting at position `start` (document-local).
    // Output layout: out[(t * n_layers + el) * cols + h] for t in [0, n), el in [0, n_layers), h in [0, cols).
    void hash(const int32_t* ids, int n, int start, std::vector<int64_t>& out);
};

class Hy41EngramStore {
public:
    struct Table {
        int layer_idx = -1;
        int64_t num_rows = 0;
        int head_dim = 96;
        size_t row_bytes = 192;      // on-disk bytes per row (192 for BF16, 2 + head_dim*K/8 for EXL3 trellis)
        size_t out_row_bytes = 192;  // decoded BF16 bytes per row (head_dim * sizeof(uint16_t))
        bool is_exl3_trellis = false;
        int exl3_k = 0;
        std::vector<float> head_bias_f32;       // [n_heads * head_dim] for EXL3 trellis
        std::vector<int64_t> head_offsets;      // [n_heads] row range starts
        std::vector<int64_t> head_vocab_sizes;  // [n_heads] row range lengths
        int fd_buf = -1;
        int fd_dir = -1;
        uint64_t base_off = 0;
        size_t align = kMoeIoAlign;
        const uint8_t* mmap_base = nullptr;
        size_t mmap_bytes = 0;
        std::string shard_path;
    };

    // Auto-sizes per-layer row cache from /proc/meminfo (MemAvailable) or XE_HY41_ENGRAM_CACHE_MB.
    // Default budget: clamp(MemAvailable / 16, 128 MiB, 2048 MiB) split across n_layers, rounded down to power-of-two rows.
    static size_t auto_cache_rows_per_layer(int n_layers, int head_dim);

    // Passing cache_rows_per_layer == 0 selects auto_cache_rows_per_layer().
    // Pass enable_ram_prefault=false on 1x host-RAM MoE offload runs to avoid competing for host RAM.
    Hy41EngramStore(const SafetensorsStore& store, const Hy41Config& cfg,
                    size_t cache_rows_per_layer = 0, bool enable_ram_prefault = true);
    ~Hy41EngramStore();
    Hy41EngramStore(const Hy41EngramStore&) = delete;
    Hy41EngramStore& operator=(const Hy41EngramStore&) = delete;

    // Fetch `count` BF16 rows for Engram layer `el` into `dst` (size >= count * head_dim uint16_t).
    void fetch_rows(int el, const int64_t* row_ids, int count, uint16_t* dst);

    // Fetches rows for all layers [first_el, last_el) across M tokens in ONE combined io_uring submission.
    // engram_rows layout: [(t * n_layers + el) * n_heads + h]
    // dst_layers[el] must have space for M * n_heads * head_dim uint16_t (for el in [first_el, last_el)).
    void fetch_all_layers(int M, int n_heads, const int64_t* engram_rows,
                          uint16_t* const* dst_layers, int first_el = 0, int last_el = -1);

    int head_dim() const { return tables_.empty() ? 0 : tables_[0].head_dim; }
    int num_layers() const { return (int)tables_.size(); }
    size_t cache_rows_per_layer() const { return caches_.empty() ? 0 : (size_t)caches_[0].cap; }
    bool direct_io() const noexcept { return use_direct_; }
    bool ram_prefault_active() const noexcept { return !mapped_shards_.empty(); }
    bool ram_prefault_done() const noexcept { return prefault_done_.load(std::memory_order_acquire); }
    bool is_exl3_trellis() const noexcept { return !tables_.empty() && tables_[0].is_exl3_trellis; }
    uint64_t cache_hits() const { return hits_.load(std::memory_order_relaxed); }
    uint64_t cache_misses() const { return misses_.load(std::memory_order_relaxed); }
    void clear_cache();

private:
    static constexpr int64_t kEmptyKey = std::numeric_limits<int64_t>::min();
    static constexpr size_t kCoalesceGapBytes = 4096;
    static constexpr size_t kMaxExtentBytes = 65536;
    static constexpr size_t kUringQueueDepth = 256;

    // Flat open-addressed hash table (power-of-two, backward-shift deletion, zero tombstones)
    // paired with Clock (second-chance) replacement.
    struct LayerCache {
        std::vector<uint16_t> data;    // [cap * head_dim]
        std::vector<int64_t> slot_row; // [cap], kEmptyKey if slot is free
        std::vector<uint8_t> ref;      // [cap]: 0=cold, 1=referenced, 2=pinned in-flight miss
        std::vector<int64_t> ht_keys;  // [ht_cap], kEmptyKey if empty
        std::vector<int> ht_slots;     // [ht_cap]
        size_t ht_mask = 0;
        int cap = 0;
        int used = 0;
        int hand = 0;

        static inline size_t hash_row(int64_t row) noexcept {
            uint64_t x = static_cast<uint64_t>(row);
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 31;
            return static_cast<size_t>(x);
        }

        void init(int capacity, int dim);
        void reset_entries();
        int ht_find(int64_t row) const noexcept;
        void ht_insert(int64_t row, int slot) noexcept;
        void ht_erase(int64_t row) noexcept;
        int alloc_or_evict(int64_t row) noexcept;
    };

    struct MissRef {
        int el = 0;
        int slot = 0;
        uint16_t* dst = nullptr;
    };

    struct UniqueRead {
        int el = 0;
        int fd = -1;
        int fd_buf = -1;
        bool direct = false;
        uint32_t align = 4096;
        int slot = 0;
        int64_t row = 0;
        uint64_t exact_off = 0;
        uint64_t aligned_off = 0;
        size_t len = 0;
        size_t row_bytes = 0;
    };

    struct CoalescedExtent {
        int fd = -1;
        int fd_buf = -1;
        bool direct = false;
        uint32_t align = 4096;
        uint64_t off = 0;
        size_t len = 0;
        size_t need = 0;
        size_t first_read = 0;
        size_t read_count = 0;
    };

    void stage_row_locked(int el, int64_t r, uint16_t* dst_row);
    void flush_misses_locked();
    void rollback_in_flight_locked() noexcept;

    std::vector<Table> tables_;
    std::vector<LayerCache> caches_;
    bool use_direct_ = false;
    mutable std::mutex io_mu_;

    // Reusable scratch buffers (0 heap allocations in steady state)
    std::vector<int> in_flight_;
    std::vector<MissRef> miss_refs_;
    std::vector<UniqueRead> ureads_;
    std::vector<CoalescedExtent> extents_;
    std::vector<Dsv41ReadTask> utasks_;
    Dsv41AlignedBuffer fallback_bounce_;
#ifdef DSV41_HAVE_LINUX_IO_URING
    std::unique_ptr<Dsv41IoUring> uring_;
    Dsv41AlignedBuffer uring_bounce_;
#endif
    struct MappedShard {
        std::string path;
        int fd = -1;
        void* base = nullptr;
        size_t size = 0;
    };

    std::vector<MappedShard> mapped_shards_;
    std::atomic<bool> stop_prefault_{false};
    std::atomic<bool> prefault_done_{false};
    std::thread prefault_thread_;
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
};

}  // namespace xe2
