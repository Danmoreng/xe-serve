// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hy4.1-flash Engram: exact NumPy PCG64 hash multiplier derivation, n-gram hashing,
// and zero-VRAM O_DIRECT / pread + LRU RAM row store over the BF16 multi-head embedding tables.

#include "dsv41_engram_coalesce.hpp"
#include "hy41_config.hpp"
#include "qwen4_moe_tiers.hpp"
#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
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
        size_t row_bytes = 192;    // head_dim * sizeof(uint16_t)
        int fd_buf = -1;
        int fd_dir = -1;
        uint64_t base_off = 0;
        size_t align = kMoeIoAlign;
        std::string shard_path;
    };

    Hy41EngramStore(const SafetensorsStore& store, const Hy41Config& cfg, size_t cache_rows_per_layer = 65536);
    ~Hy41EngramStore();
    Hy41EngramStore(const Hy41EngramStore&) = delete;
    Hy41EngramStore& operator=(const Hy41EngramStore&) = delete;

    // Fetch `count` BF16 rows for Engram layer `el` into `dst` (size >= count * head_dim uint16_t).
    void fetch_rows(int el, const int64_t* row_ids, int count, uint16_t* dst);

    int head_dim() const { return tables_.empty() ? 0 : tables_[0].head_dim; }
    int num_layers() const { return (int)tables_.size(); }
    uint64_t cache_hits() const { return hits_; }
    uint64_t cache_misses() const { return misses_; }
    void clear_cache();

private:
    struct LruNode {
        int64_t row = -1;
        int prev = -1;
        int next = -1;
    };
    struct LayerCache {
        std::vector<uint16_t> data;   // [cap * head_dim]
        std::vector<LruNode> nodes;
        std::unordered_map<int64_t, int> map;
        int head = -1;
        int tail = -1;
        int cap = 0;
        int used = 0;
        void init(int capacity, int dim);
        void touch(int slot);
        int alloc_or_evict(int64_t row);
    };

    void read_raw_row(const Table& t, int64_t row, uint16_t* dst);

    std::vector<Table> tables_;
    std::vector<LayerCache> caches_;
    std::vector<uint8_t> bounce_raw_;
    uint8_t* bounce_aligned_ = nullptr;
    size_t bounce_cap_ = 0;
#ifdef DSV41_HAVE_LINUX_IO_URING
    std::unique_ptr<Dsv41IoUring> uring_;
    Dsv41AlignedBuffer uring_bounce_;
#endif
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

}  // namespace xe2
