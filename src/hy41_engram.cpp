// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "hy41_engram.hpp"
#ifndef XE_HY41_ENGRAM_HASH_ONLY
#include "qwen4_ngram_exl3_lru.hpp"
#endif

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xe2 {

namespace {

struct U128 {
    uint64_t hi = 0;
    uint64_t lo = 0;

    static constexpr U128 make(uint64_t h, uint64_t l) noexcept { return {h, l}; }

    static U128 add(U128 a, U128 b) noexcept {
        const uint64_t lo = a.lo + b.lo;
        const uint64_t carry = (lo < a.lo) ? 1ull : 0ull;
        return {a.hi + b.hi + carry, lo};
    }

    static U128 mul_u64(uint64_t a, uint64_t b) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
        unsigned __int64 hi = 0;
        const uint64_t lo = _umul128(a, b, &hi);
        return {static_cast<uint64_t>(hi), lo};
#else
        const unsigned __int128 p = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
        return {static_cast<uint64_t>(p >> 64), static_cast<uint64_t>(p)};
#endif
    }

    static U128 mul(U128 a, U128 b) noexcept {
        const U128 p = mul_u64(a.lo, b.lo);
        return {p.hi + a.hi * b.lo + a.lo * b.hi, p.lo};
    }
};

// Exact replica of NumPy's SeedSequence(entropy).generate_state(4, dtype=uint32) + PCG64 (XSL-RR)
// and Generator.integers(0, high, dtype=int64) (Lemire's method with 64-bit rng_next).
struct NumpyPcg64 {
    U128 state{};
    U128 inc{};

    static uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
        value ^= hash_const;
        hash_const *= 0x931e8875u;
        value *= hash_const;
        value ^= value >> 16;
        return value;
    }

    static uint32_t mix(uint32_t x, uint32_t y) {
        uint32_t result = 0xca01f9ddu * x - 0x4973f715u * y;
        result ^= result >> 16;
        return result;
    }

    explicit NumpyPcg64(uint64_t seed) {
        // NumPy SeedSequence default pool_size = 4
        uint32_t pool[4] = {0, 0, 0, 0};
        uint32_t entropy[2] = {(uint32_t)(seed & 0xFFFFFFFFull), (uint32_t)(seed >> 32)};
        int n_ent = (entropy[1] != 0) ? 2 : 1;

        uint32_t hash_const = 0x43b0d7e5u;
        for (int i = 0; i < 4; ++i) {
            uint32_t v = (i < n_ent) ? entropy[i] : 0u;
            pool[i] = hashmix(v, hash_const);
        }
        for (int i_src = 0; i_src < 4; ++i_src) {
            for (int i_dst = 0; i_dst < 4; ++i_dst) {
                if (i_src != i_dst) {
                    pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], hash_const));
                }
            }
        }
        // generate_state(4, uint64) = 8 uint32 words (NumPy INIT_B = 0x8b51f9dd, MULT_B = 0x58f38ded)
        uint32_t words[8];
        uint32_t gen_const = 0x8b51f9ddu;
        for (int i = 0; i < 8; ++i) {
            uint32_t v = pool[i % 4];
            v ^= gen_const;
            gen_const *= 0x58f38dedu;
            v *= gen_const;
            v ^= v >> 16;
            words[i] = v;
        }
        auto u64 = [&](int idx) -> uint64_t {
            return (uint64_t)words[idx] | ((uint64_t)words[idx + 1] << 32);
        };
        const U128 init_state = U128::make(u64(0), u64(2));
        const U128 init_seq = U128::make(u64(4), u64(6));

        state = {0, 0};
        inc = U128::make((init_seq.hi << 1) | (init_seq.lo >> 63), (init_seq.lo << 1) | 1ull);
        step();
        state = U128::add(state, init_state);
        step();
    }

    static constexpr U128 kMult = U128::make(2549297995355413924ull, 4865540595714422341ull);

    void step() { state = U128::add(U128::mul(state, kMult), inc); }

    uint64_t next_u64() {
        step();
        uint64_t xored = state.hi ^ state.lo;
        unsigned int rot = (unsigned int)(state.hi >> 58);
        return rot == 0 ? xored : ((xored >> rot) | (xored << (64 - rot)));
    }

    // Exact NumPy random_bounded_uint64 (Lemire's 128-bit multiply-high method)
    uint64_t bounded_u64(uint64_t rng) {
        if (rng == 0) return 0;
        const uint64_t count = rng + 1;
        U128 m = U128::mul_u64(next_u64(), count);
        uint64_t leftover = m.lo;
        if (leftover < count) {
            const uint64_t threshold = (uint64_t)(0ull - count) % count;
            while (leftover < threshold) {
                m = U128::mul_u64(next_u64(), count);
                leftover = m.lo;
            }
        }
        return m.hi;
    }
};

}  // namespace

std::vector<int64_t> hy41_draw_hash_multipliers(int seed, int layer_id_1based, int max_ngram_size,
                                                int64_t compressed_vocab_size) {
    if (max_ngram_size <= 0 || compressed_vocab_size <= 0) {
        throw std::invalid_argument("hy41_draw_hash_multipliers: invalid args");
    }
    const int64_t half_bound = std::max<int64_t>(1, std::numeric_limits<int64_t>::max() / compressed_vocab_size / 2);
    const uint64_t s = (uint64_t)((int64_t)seed + 10007ll * (int64_t)layer_id_1based);
    NumpyPcg64 rng(s);
    std::vector<int64_t> out((size_t)max_ngram_size);
    for (int i = 0; i < max_ngram_size; ++i) {
        const uint64_t drawn = rng.bounded_u64((uint64_t)(half_bound - 1));
        out[(size_t)i] = (int64_t)(drawn * 2ull + 1ull);
    }
    return out;
}

void Hy41EngramHash::init_from_config(const Hy41Config& cfg, const std::vector<std::vector<int32_t>>& tables) {
    n_layers = (int)cfg.engram_layer_indices.size();
    max_ngram = cfg.engram_max_ngram_size;
    heads_per_order = cfg.engram_n_head_per_ngram;
    pad_id = cfg.engram_pad_id;
    seed = cfg.engram_seed;
    if ((int)tables.size() != n_layers) {
        throw std::runtime_error("Hy41EngramHash: lookup_tables count mismatch");
    }
    lookup_tables = tables;
    multipliers.resize((size_t)n_layers);
    head_vocab_sizes = cfg.engram_head_vocab_sizes;
    head_offsets.resize((size_t)n_layers);

    for (int el = 0; el < n_layers; ++el) {
        int32_t max_id = 0;
        for (int32_t v : lookup_tables[(size_t)el]) {
            if (v > max_id) max_id = v;
        }
        const int64_t compressed_vocab = (int64_t)max_id + 1;
        multipliers[(size_t)el] = hy41_draw_hash_multipliers(seed, cfg.engram_layer_ids_1based[(size_t)el],
                                                             max_ngram, compressed_vocab);
        const auto& sizes = head_vocab_sizes[(size_t)el];
        auto& offs = head_offsets[(size_t)el];
        offs.resize(sizes.size());
        int64_t acc = 0;
        for (size_t i = 0; i < sizes.size(); ++i) {
            offs[i] = acc;
            acc += sizes[i];
        }
    }
    history.clear();
}

void Hy41EngramHash::hash(const int32_t* ids, int n, int start, std::vector<int64_t>& out) {
    const int C = cols();
    out.resize((size_t)n * (size_t)n_layers * (size_t)C);
    if (n == 0 || n_layers == 0) return;

    if ((int)history.size() < start + n) history.resize((size_t)(start + n), pad_id);
    for (int t = 0; t < n; ++t) history[(size_t)(start + t)] = ids[t];

    std::vector<int64_t> mixed((size_t)max_ngram);
    for (int t = 0; t < n; ++t) {
        const int pos = start + t;
        for (int el = 0; el < n_layers; ++el) {
            const auto& lut = lookup_tables[(size_t)el];
            const int32_t table_sz = (int32_t)lut.size();
            const int32_t pad_comp = (pad_id >= 0 && pad_id < table_sz) ? lut[(size_t)pad_id] : 0;
            const auto& mult = multipliers[(size_t)el];
            for (int off = 0; off < max_ngram; ++off) {
                const int32_t raw = (pos >= off) ? history[(size_t)(pos - off)] : pad_id;
                const int32_t comp = (raw >= 0 && raw < table_sz) ? lut[(size_t)raw] : pad_comp;
                mixed[(size_t)off] = (int64_t)comp * mult[(size_t)off];
            }
            const auto& sizes = head_vocab_sizes[(size_t)el];
            const auto& offs = head_offsets[(size_t)el];
            int64_t* dst = out.data() + ((size_t)t * (size_t)n_layers + (size_t)el) * (size_t)C;
            for (int order = 2; order <= max_ngram; ++order) {
                int64_t mix = mixed[0];
                for (int off = 1; off < order; ++off) mix ^= mixed[(size_t)off];
                const int base = (order - 2) * heads_per_order;
                for (int h = 0; h < heads_per_order; ++h) {
                    const int idx = base + h;
                    const int64_t mod = sizes[(size_t)idx];
                    // Python/PyTorch `%` on non-negative int64; handle negative XOR just in case via Euclidean mod
                    int64_t r = mix % mod;
                    if (r < 0) r += mod;
                    dst[idx] = r + offs[(size_t)idx];
                }
            }
        }
    }
}

#ifndef XE_HY41_ENGRAM_HASH_ONLY
namespace {

inline int find_exl3_head(const Hy41EngramStore::Table& t, int64_t row) noexcept {
    const int nh = (int)t.head_offsets.size();
    for (int h = 0; h < nh; ++h) {
        if (row >= t.head_offsets[(size_t)h] &&
            row < t.head_offsets[(size_t)h] + t.head_vocab_sizes[(size_t)h]) {
            return h;
        }
    }
    return 0;
}

inline void decode_exl3_engram_row(const uint8_t* raw, const Hy41EngramStore::Table& t,
                                   int64_t row, uint16_t* dst) noexcept {
    const int h = find_exl3_head(t, row);
    const float* bias_f32 = t.head_bias_f32.data() + (size_t)h * (size_t)t.head_dim;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const Exl3NgramDecodeRawFn fn = exl3_ngram_select_decode_fn();
    fn(raw, t.head_dim, t.exl3_k, bias_f32, dst);
#else
    exl3_ngram_decode_raw_scalar(raw, t.head_dim, t.exl3_k, bias_f32, dst);
#endif
}

inline uint64_t read_mem_available_bytes() noexcept {
    uint64_t mem_avail_bytes = 0;
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            const char* p = line.c_str() + 13;
            char* endp = nullptr;
            const unsigned long long kb = std::strtoull(p, &endp, 10);
            if (endp != p && kb > 0) {
                mem_avail_bytes = (uint64_t)kb * 1024ULL;
            }
            break;
        }
    }
    return mem_avail_bytes;
}

}  // namespace

size_t Hy41EngramStore::auto_cache_rows_per_layer(int n_layers, int head_dim) {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t kMinBudget = 128ULL * kMiB;
    constexpr uint64_t kMaxBudget = 2048ULL * kMiB;
    constexpr uint64_t kFallbackBudget = 256ULL * kMiB;

    uint64_t budget_bytes = 0;
    if (const char* env_mb = std::getenv("XE_HY41_ENGRAM_CACHE_MB"); env_mb != nullptr && env_mb[0] != '\0') {
        char* endp = nullptr;
        const unsigned long long mb = std::strtoull(env_mb, &endp, 10);
        if (endp != env_mb && mb > 0) {
            budget_bytes = (uint64_t)mb * kMiB;
        }
    }
    if (budget_bytes == 0) {
        const uint64_t mem_avail_bytes = read_mem_available_bytes();
        if (mem_avail_bytes > 0) {
            budget_bytes = std::clamp<uint64_t>(mem_avail_bytes / uint64_t{16}, kMinBudget, kMaxBudget);
        } else {
            budget_bytes = kFallbackBudget;
        }
    }

    const uint64_t layers = (uint64_t)std::max(1, n_layers);
    const uint64_t row_bytes = (uint64_t)std::max(1, head_dim) * (uint64_t)sizeof(uint16_t);
    // Include payload + flat open-addressed table (2x cap * 12 B) + Clock slot arrays (~9 B)
    const uint64_t bytes_per_slot = row_bytes + 36ULL;
    const uint64_t per_layer_bytes = budget_bytes / layers;
    uint64_t rows = per_layer_bytes / bytes_per_slot;
    if (rows < 16ULL) return 16u;
    constexpr uint64_t kMaxRows = 1ULL << 26;
    if (rows > kMaxRows) rows = kMaxRows;
    uint64_t p2 = 16ULL;
    while ((p2 << 1) <= rows) p2 <<= 1;
    return (size_t)p2;
}

void Hy41EngramStore::LayerCache::init(int capacity, int dim) {
    cap = std::max(16, capacity);
    used = 0;
    hand = 0;
    data.assign((size_t)cap * (size_t)dim, 0);
    slot_row.assign((size_t)cap, kEmptyKey);
    ref.assign((size_t)cap, 0);
    size_t ht_cap = 32;
    const size_t min_ht = (size_t)cap * 2u;
    while (ht_cap < min_ht) ht_cap <<= 1;
    ht_mask = ht_cap - 1u;
    ht_keys.assign(ht_cap, kEmptyKey);
    ht_slots.assign(ht_cap, -1);
}

void Hy41EngramStore::LayerCache::reset_entries() {
    used = 0;
    hand = 0;
    std::fill(slot_row.begin(), slot_row.end(), kEmptyKey);
    std::fill(ref.begin(), ref.end(), (uint8_t)0);
    std::fill(ht_keys.begin(), ht_keys.end(), kEmptyKey);
    std::fill(ht_slots.begin(), ht_slots.end(), -1);
}

int Hy41EngramStore::LayerCache::ht_find(int64_t row) const noexcept {
    size_t idx = hash_row(row) & ht_mask;
    for (;;) {
        const int64_t k = ht_keys[idx];
        if (k == row) return ht_slots[idx];
        if (k == kEmptyKey) return -1;
        idx = (idx + 1u) & ht_mask;
    }
}

void Hy41EngramStore::LayerCache::ht_insert(int64_t row, int slot) noexcept {
    size_t idx = hash_row(row) & ht_mask;
    for (;;) {
        const int64_t k = ht_keys[idx];
        if (k == kEmptyKey || k == row) {
            ht_keys[idx] = row;
            ht_slots[idx] = slot;
            return;
        }
        idx = (idx + 1u) & ht_mask;
    }
}

void Hy41EngramStore::LayerCache::ht_erase(int64_t row) noexcept {
    size_t idx = hash_row(row) & ht_mask;
    for (;;) {
        const int64_t k = ht_keys[idx];
        if (k == kEmptyKey) return;
        if (k == row) break;
        idx = (idx + 1u) & ht_mask;
    }
    // Backward-shift deletion: zero tombstones, steady probe length forever.
    size_t hole = idx;
    size_t cur = (hole + 1u) & ht_mask;
    for (;;) {
        const int64_t k = ht_keys[cur];
        if (k == kEmptyKey) {
            ht_keys[hole] = kEmptyKey;
            ht_slots[hole] = -1;
            return;
        }
        const size_t nat = hash_row(k) & ht_mask;
        if (((hole - nat) & ht_mask) < ((cur - nat) & ht_mask)) {
            ht_keys[hole] = k;
            ht_slots[hole] = ht_slots[cur];
            hole = cur;
        }
        cur = (cur + 1u) & ht_mask;
    }
}

int Hy41EngramStore::LayerCache::alloc_or_evict(int64_t row) noexcept {
    if (used < cap) {
        const int slot = used++;
        slot_row[(size_t)slot] = row;
        ref[(size_t)slot] = 2;
        ht_insert(row, slot);
        return slot;
    }
    for (;;) {
        const int slot = hand;
        hand = (hand + 1 == cap) ? 0 : hand + 1;
        uint8_t& r = ref[(size_t)slot];
        if (r == 0) {
            if (slot_row[(size_t)slot] != kEmptyKey) {
                ht_erase(slot_row[(size_t)slot]);
            }
            slot_row[(size_t)slot] = row;
            r = 2;
            ht_insert(row, slot);
            return slot;
        }
        if (r == 1) r = 0;
        // r == 2: pinned in-flight miss in current wave; skip.
    }
}

Hy41EngramStore::Hy41EngramStore(const SafetensorsStore& store, const Hy41Config& cfg,
                                 size_t cache_rows_per_layer, bool enable_ram_prefault) {
    const int n_layers = (int)cfg.engram_layer_indices.size();
    const int hdim = cfg.engram_n_embed_per_ngram / std::max(1, cfg.engram_n_head_per_ngram);
    const size_t resolved_rows =
        (cache_rows_per_layer == 0) ? auto_cache_rows_per_layer(n_layers, hdim)
                                    : std::min<size_t>(cache_rows_per_layer, 1ULL << 26);

    const char* env_dir = std::getenv("XE_HY41_ENGRAM_DIRECT");
    use_direct_ = (env_dir != nullptr && std::strcmp(env_dir, "1") == 0);

    tables_.resize((size_t)n_layers);
    caches_.resize((size_t)n_layers);
    in_flight_.assign((size_t)n_layers, 0);
    fallback_bounce_.reset(16384, 4096);

    const int n_heads = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_head_per_ngram;
    try {
        for (size_t el = 0; el < cfg.engram_layer_indices.size(); ++el) {
            const int L = cfg.engram_layer_indices[el];
            const std::string base_name =
                "model.layers." + std::to_string(L) + ".engram_layer.multi_head_embedding.embedding";
            const std::string tname = base_name + ".weight";
            const std::string trellis_name = base_name + ".trellis";
            Table& t = tables_[el];
            t.layer_idx = L;
            t.head_dim = hdim;
            t.out_row_bytes = (size_t)hdim * sizeof(uint16_t);
            int ti_file_idx = -1;
            uint64_t ti_file_off = 0;

            if (store.has(tname)) {
                const auto& ti = store.get(tname);
                if (ti.dtype != "BF16" || ti.shape.size() != 2 || ti.shape[1] != hdim) {
                    throw std::runtime_error("Hy41EngramStore: unexpected shape/dtype for " + tname);
                }
                t.num_rows = ti.shape[0];
                t.row_bytes = t.out_row_bytes;
                t.is_exl3_trellis = false;
                ti_file_idx = ti.file_idx;
                ti_file_off = ti.file_off;
            } else if (store.has(trellis_name)) {
                const auto& md = store.metadata();
                auto req_meta = [&](const char* k) -> std::string {
                    auto it = md.find(k);
                    if (it == md.end()) {
                        throw std::runtime_error("Hy41EngramStore: exl3_ngram_trellis missing metadata key '" +
                                                 std::string(k) + "'");
                    }
                    return it->second;
                };
                if (req_meta("format") != "exl3_ngram_trellis" || req_meta("version") != "1" ||
                    req_meta("codebook") != "mul1") {
                    throw std::runtime_error("Hy41EngramStore: unsupported exl3_ngram_trellis format/version/codebook");
                }
                const int K = std::stoi(req_meta("K"));
                const int row_dim = std::stoi(req_meta("row_dim"));
                if (K < 1 || K > 8 || row_dim != hdim || row_dim > 256 || (row_dim * K) % 16 != 0) {
                    throw std::runtime_error("Hy41EngramStore: unsupported exl3_ngram_trellis K/row_dim");
                }
                const size_t disk_row_bytes = 2u + (size_t)row_dim * (size_t)K / 8u;
                const auto& ti = store.get(trellis_name);
                if ((ti.dtype != "I16" && ti.dtype != "U16") || ti.shape.size() != 2 ||
                    (size_t)ti.shape[1] * 2u != disk_row_bytes) {
                    throw std::runtime_error("Hy41EngramStore: unexpected shape/dtype for " + trellis_name);
                }
                const auto& hb = store.get(base_name + ".head_bias");
                if (hb.dtype != "F16" || hb.shape.size() != 2 || hb.shape[0] != n_heads || hb.shape[1] != hdim) {
                    throw std::runtime_error("Hy41EngramStore: head_bias shape/dtype mismatch for layer " +
                                             std::to_string(L));
                }
                std::vector<uint16_t> hb_f16((size_t)n_heads * (size_t)hdim);
                store.read_tensor(hb, hb_f16.data());
                t.head_bias_f32.resize(hb_f16.size());
                for (size_t i = 0; i < hb_f16.size(); ++i) {
                    t.head_bias_f32[i] = exl3_f16_to_f32(hb_f16[i]);
                }
                const auto& hoff = store.get(base_name + ".head_offsets");
                const auto& hvs = store.get(base_name + ".head_vocab_sizes");
                if (hoff.dtype != "I64" || hvs.dtype != "I64" ||
                    hoff.nbytes != (size_t)n_heads * sizeof(int64_t) ||
                    hvs.nbytes != (size_t)n_heads * sizeof(int64_t)) {
                    throw std::runtime_error("Hy41EngramStore: head_offsets/head_vocab_sizes mismatch for layer " +
                                             std::to_string(L));
                }
                t.head_offsets.resize((size_t)n_heads);
                t.head_vocab_sizes.resize((size_t)n_heads);
                store.read_tensor(hoff, t.head_offsets.data());
                store.read_tensor(hvs, t.head_vocab_sizes.data());
                t.num_rows = ti.shape[0];
                t.row_bytes = disk_row_bytes;
                t.is_exl3_trellis = true;
                t.exl3_k = K;
                ti_file_idx = ti.file_idx;
                ti_file_off = ti.file_off;
            } else {
                throw std::runtime_error("Hy41EngramStore: missing both " + tname + " and " + trellis_name);
            }

            t.shard_path = store.file_path(ti_file_idx);
            t.base_off = ti_file_off;
            t.fd_buf = ::open(t.shard_path.c_str(), O_RDONLY);
            if (t.fd_buf < 0) {
                throw std::runtime_error("Hy41EngramStore: cannot open " + t.shard_path);
            }
            t.fd_dir = -1;
            t.align = 4096;
            if (use_direct_) {
                t.fd_dir = ::open(t.shard_path.c_str(), O_RDONLY | O_DIRECT);
                t.align = 512;
                if (t.fd_dir >= 0) {
                    // Probe 512-byte O_DIRECT alignment; fall back to 4096 or buffered if refused
                    ssize_t r = ::pread(t.fd_dir, fallback_bounce_.data(), 512, 0);
                    if (r < 0) {
                        t.align = 4096;
                        r = ::pread(t.fd_dir, fallback_bounce_.data(), 4096, 0);
                        if (r < 0) {
                            ::close(t.fd_dir);
                            t.fd_dir = -1;
                        }
                    }
                }
            }
            caches_[el].init((int)resolved_rows, hdim);
        }
    } catch (...) {
        for (auto& t : tables_) {
            if (t.fd_buf >= 0) {
                ::close(t.fd_buf);
                t.fd_buf = -1;
            }
            if (t.fd_dir >= 0) {
                ::close(t.fd_dir);
                t.fd_dir = -1;
            }
        }
        throw;
    }

    miss_refs_.reserve(256);
    ureads_.reserve(256);
    extents_.reserve(256);
    utasks_.reserve(kUringQueueDepth);
#ifdef DSV41_HAVE_LINUX_IO_URING
    {
        auto r = std::make_unique<Dsv41IoUring>((unsigned)kUringQueueDepth);
        if (r->valid()) {
            uring_ = std::move(r);
            uring_bounce_.reset(64u * 4096u, 4096u);
        }
    }
#endif

    // Auto ram-prefault: when host RAM fits the Engram shard(s) + 8 GiB headroom,
    // map read-only (reclaimable page cache, no mlock / no MADV_HUGEPAGE) and stream
    // sequentially into Linux page cache asynchronously during model VRAM loading.
    // Eliminates 9-11 ms cold NVMe page-fault spikes on unseen T>0 n-grams.
    // Rollback: XE_HY41_NO_ENGRAM_PREFAULT=1.
    const char* no_pf = std::getenv("XE_HY41_NO_ENGRAM_PREFAULT");
    const bool allow_prefault =
        enable_ram_prefault && !use_direct_ && !(no_pf != nullptr && std::strcmp(no_pf, "1") == 0);
    if (allow_prefault && !tables_.empty()) {
        std::vector<std::pair<std::string, int>> uniq_shards;
        uint64_t total_shard_bytes = 0;
        bool stat_ok = true;
        for (const auto& t : tables_) {
            bool seen = false;
            for (const auto& p : uniq_shards) {
                if (p.first == t.shard_path) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                struct stat st{};
                if (t.fd_buf < 0 || ::fstat(t.fd_buf, &st) != 0 || st.st_size <= 0) {
                    stat_ok = false;
                    break;
                }
                uniq_shards.emplace_back(t.shard_path, t.fd_buf);
                total_shard_bytes += (uint64_t)st.st_size;
            }
        }
        const uint64_t mem_avail = read_mem_available_bytes();
        constexpr uint64_t kHeadroomBytes = 8ULL << 30;  // 8 GiB safety headroom
        if (stat_ok && total_shard_bytes > 0 && mem_avail >= total_shard_bytes + kHeadroomBytes) {
            bool map_ok = true;
            for (const auto& p : uniq_shards) {
                struct stat st{};
                if (::fstat(p.second, &st) != 0 || st.st_size <= 0) {
                    map_ok = false;
                    break;
                }
                const size_t sz = (size_t)st.st_size;
                void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_SHARED, p.second, 0);
                if (ptr == MAP_FAILED) {
                    map_ok = false;
                    break;
                }
                mapped_shards_.push_back({p.first, p.second, ptr, sz});
            }
            if (map_ok) {
                for (auto& t : tables_) {
                    for (const auto& ms : mapped_shards_) {
                        if (ms.path == t.shard_path) {
                            const uint64_t tbl_bytes = (uint64_t)std::max<int64_t>(0, t.num_rows) * (uint64_t)t.row_bytes;
                            if (t.base_off <= ms.size && tbl_bytes <= (uint64_t)ms.size - t.base_off) {
                                t.mmap_base = static_cast<const uint8_t*>(ms.base) + t.base_off;
                                t.mmap_bytes = (size_t)tbl_bytes;
                            }
                            break;
                        }
                    }
                }
                if (total_shard_bytes >= (64ULL << 20)) {
                    std::fprintf(stderr,
                                 "[Hy41-Engram] ram-prefault active (%.2f GiB mapped, %.1f GiB MemAvailable; "
                                 "XE_HY41_NO_ENGRAM_PREFAULT=1 to disable)\n",
                                 (double)total_shard_bytes / (1024.0 * 1024.0 * 1024.0),
                                 (double)mem_avail / (1024.0 * 1024.0 * 1024.0));
                }
                prefault_thread_ = std::thread([this]() {
                    // Populate both Linux page cache and PTEs in 8 MiB windows so decode
                    // never hits minor faults or 9-11 ms cold NVMe stalls on unseen n-grams.
                    constexpr size_t kAdvChunk = 8u << 20;   // 8 MiB WILLNEED window
                    constexpr size_t kCheckStep = 4u << 20;  // check stop flag every 4 MiB
                    constexpr size_t kPage = 4096u;
                    volatile uint8_t sink = 0;
                    for (const auto& ms : mapped_shards_) {
                        const uint8_t* p = static_cast<const uint8_t*>(ms.base);
                        for (size_t off = 0; off < ms.size; off += kAdvChunk) {
                            if (stop_prefault_.load(std::memory_order_relaxed)) return;
                            const size_t len = std::min(kAdvChunk, ms.size - off);
                            (void)::madvise(const_cast<uint8_t*>(p + off), len, MADV_WILLNEED);
                            for (size_t sub = 0; sub < len; sub += kCheckStep) {
                                if (stop_prefault_.load(std::memory_order_relaxed)) return;
                                const size_t sub_end = std::min(len, sub + kCheckStep);
                                uint8_t acc = 0;
                                for (size_t i = sub; i < sub_end; i += kPage) {
                                    acc ^= p[off + i];
                                }
                                sink = acc;
                            }
                        }
                    }
                    (void)sink;
                    prefault_done_.store(true, std::memory_order_release);
                });
            } else {
                for (auto& ms : mapped_shards_) {
                    if (ms.base && ms.base != MAP_FAILED) ::munmap(ms.base, ms.size);
                }
                mapped_shards_.clear();
                for (auto& t : tables_) {
                    t.mmap_base = nullptr;
                    t.mmap_bytes = 0;
                }
            }
        }
    }
}

Hy41EngramStore::~Hy41EngramStore() {
    stop_prefault_.store(true, std::memory_order_release);
    if (prefault_thread_.joinable()) {
        prefault_thread_.join();
    }
    for (auto& ms : mapped_shards_) {
        if (ms.base && ms.base != MAP_FAILED) {
            ::munmap(ms.base, ms.size);
        }
    }
    mapped_shards_.clear();
    for (auto& t : tables_) {
        if (t.fd_buf >= 0) ::close(t.fd_buf);
        if (t.fd_dir >= 0) ::close(t.fd_dir);
    }
}

void Hy41EngramStore::clear_cache() {
    std::lock_guard<std::mutex> lk(io_mu_);
    for (auto& c : caches_) {
        c.reset_entries();
    }
    hits_.store(0, std::memory_order_relaxed);
    misses_.store(0, std::memory_order_relaxed);
}

void Hy41EngramStore::rollback_in_flight_locked() noexcept {
    for (const auto& u : ureads_) {
        LayerCache& c = caches_[(size_t)u.el];
        if (c.ref[(size_t)u.slot] == 2) {
            c.ht_erase(u.row);
            c.slot_row[(size_t)u.slot] = kEmptyKey;
            c.ref[(size_t)u.slot] = 0;
        }
    }
    miss_refs_.clear();
    ureads_.clear();
    extents_.clear();
    std::fill(in_flight_.begin(), in_flight_.end(), 0);
}

void Hy41EngramStore::stage_row_locked(int el, int64_t r, uint16_t* dst_row) {
    const Table& t = tables_[(size_t)el];
    LayerCache& c = caches_[(size_t)el];
    const size_t hdim = (size_t)t.head_dim;

    if (r < 0 || r >= t.num_rows) {
        std::memset(dst_row, 0, t.out_row_bytes);
        return;
    }
    int slot = c.ht_find(r);
    if (slot >= 0) {
        if (c.ref[(size_t)slot] == 2) {
            miss_refs_.push_back({el, slot, dst_row});
        } else {
            c.ref[(size_t)slot] = 1;
            std::memcpy(dst_row, c.data.data() + (size_t)slot * hdim, t.out_row_bytes);
            hits_.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    if (t.mmap_base != nullptr) {
        const uint64_t row_off = (uint64_t)r * (uint64_t)t.row_bytes;
        if (row_off + (uint64_t)t.row_bytes <= (uint64_t)t.mmap_bytes) {
            if (in_flight_[(size_t)el] >= c.cap) {
                flush_misses_locked();
            }
            slot = c.alloc_or_evict(r);
            uint16_t* slot_ptr = c.data.data() + (size_t)slot * hdim;
            const uint8_t* raw_ptr = t.mmap_base + row_off;
            if (t.is_exl3_trellis) {
                decode_exl3_engram_row(raw_ptr, t, r, slot_ptr);
            } else {
                std::memcpy(slot_ptr, raw_ptr, t.out_row_bytes);
            }
            c.ref[(size_t)slot] = 1;
            std::memcpy(dst_row, slot_ptr, t.out_row_bytes);
            misses_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    if (in_flight_[(size_t)el] >= c.cap) {
        flush_misses_locked();
    }
    slot = c.alloc_or_evict(r);
    ++in_flight_[(size_t)el];
    const uint64_t exact_off = t.base_off + (uint64_t)r * (uint64_t)t.row_bytes;
    const bool direct = (use_direct_ && t.fd_dir >= 0);
    uint64_t aligned_off = exact_off;
    size_t len = t.row_bytes;
    if (direct) {
        aligned_off = exact_off & ~(uint64_t)(t.align - 1u);
        const size_t skew = (size_t)(exact_off - aligned_off);
        len = (skew + t.row_bytes + t.align - 1u) & ~(t.align - 1u);
    }
    ureads_.push_back({el, direct ? t.fd_dir : t.fd_buf, t.fd_buf, direct, (uint32_t)t.align,
                       slot, r, exact_off, aligned_off, len, t.row_bytes});
    miss_refs_.push_back({el, slot, dst_row});
    misses_.fetch_add(1, std::memory_order_relaxed);
}

void Hy41EngramStore::flush_misses_locked() {
    if (ureads_.empty()) {
        miss_refs_.clear();
        return;
    }

    struct RollbackGuard {
        Hy41EngramStore* self;
        bool active = true;
        ~RollbackGuard() {
            if (active) self->rollback_in_flight_locked();
        }
    } guard{this, true};

    if (ureads_.size() > 1) {
        std::sort(ureads_.begin(), ureads_.end(), [](const UniqueRead& a, const UniqueRead& b) {
            if (a.fd != b.fd) return a.fd < b.fd;
            if (a.aligned_off != b.aligned_off) return a.aligned_off < b.aligned_off;
            return a.exact_off < b.exact_off;
        });
    }

    // Coalesce adjacent reads within 4 KiB into single extents (capped at 64 KiB).
    extents_.clear();
    for (size_t i = 0; i < ureads_.size();) {
        const UniqueRead& first = ureads_[i];
        CoalescedExtent ext;
        ext.fd = first.fd;
        ext.fd_buf = first.fd_buf;
        ext.direct = first.direct;
        ext.align = first.align;
        ext.off = first.aligned_off;
        ext.first_read = i;
        ext.read_count = 1;
        uint64_t end_need = first.exact_off + first.row_bytes;
        uint64_t end_len = first.aligned_off + first.len;

        size_t j = i + 1;
        while (j < ureads_.size()) {
            const UniqueRead& nxt = ureads_[j];
            if (nxt.fd != ext.fd || nxt.direct != ext.direct || nxt.align != ext.align) break;
            if (nxt.aligned_off > end_len + kCoalesceGapBytes) break;
            const uint64_t cand_end_need = std::max(end_need, nxt.exact_off + nxt.row_bytes);
            const uint64_t cand_end_len = std::max(end_len, nxt.aligned_off + nxt.len);
            const uint64_t cand_span = ext.direct
                                           ? dsv41_align_up_u64(cand_end_need - ext.off, ext.align)
                                           : (cand_end_need - ext.off);
            if (cand_span > kMaxExtentBytes) break;
            end_need = cand_end_need;
            end_len = cand_end_len;
            ++ext.read_count;
            ++j;
        }
        ext.need = (size_t)(end_need - ext.off);
        ext.len = ext.direct ? (size_t)dsv41_align_up_u64(ext.need, ext.align) : ext.need;
        extents_.push_back(ext);
        i = j;
    }

    auto scatter_extent = [&](const CoalescedExtent& ext, const uint8_t* base) {
        for (size_t k = 0; k < ext.read_count; ++k) {
            const UniqueRead& u = ureads_[ext.first_read + k];
            const Table& t = tables_[(size_t)u.el];
            LayerCache& c = caches_[(size_t)u.el];
            const size_t hdim = (size_t)t.head_dim;
            uint16_t* slot_ptr = c.data.data() + (size_t)u.slot * hdim;
            const uint8_t* raw_ptr = base + (size_t)(u.exact_off - ext.off);
            if (t.is_exl3_trellis) {
                decode_exl3_engram_row(raw_ptr, t, u.row, slot_ptr);
            } else {
                std::memcpy(slot_ptr, raw_ptr, t.out_row_bytes);
            }
            c.ref[(size_t)u.slot] = 1;
        }
    };

    size_t done = 0;
#ifdef DSV41_HAVE_LINUX_IO_URING
    if (uring_ && uring_->valid() && extents_.size() >= 2) {
        while (done < extents_.size()) {
            const size_t end = std::min(extents_.size(), done + kUringQueueDepth);
            size_t wave_bytes = 0;
            for (size_t i = done; i < end; ++i) {
                wave_bytes += (size_t)dsv41_align_up_u64(extents_[i].len, 4096u);
            }
            if (uring_bounce_.size() < wave_bytes) uring_bounce_.reset(wave_bytes, 4096u);
            utasks_.clear();
            size_t boff = 0;
            for (size_t i = done; i < end; ++i) {
                const CoalescedExtent& ext = extents_[i];
                // Keep page cache hot in buffered mode (drop_cache = ext.direct).
                utasks_.push_back({ext.fd, ext.fd_buf, ext.direct, ext.align, ext.off, ext.len, ext.need,
                                   uring_bounce_.data() + boff, ext.direct});
                boff += (size_t)dsv41_align_up_u64(ext.len, 4096u);
            }
            std::string err;
            const bool ran = uring_->run(utasks_, {}, nullptr, err);
            if (!ran) {
                uring_.reset();
                break;
            }
            if (!err.empty()) throw std::runtime_error("Hy41EngramStore: " + err);
            for (size_t li = 0; li < utasks_.size(); ++li) {
                scatter_extent(extents_[done + li], utasks_[li].dst);
            }
            done = end;
        }
    }
#endif
    for (; done < extents_.size(); ++done) {
        const CoalescedExtent& ext = extents_[done];
        const bool single_bf16 =
            (!ext.direct && ext.read_count == 1 && !tables_[(size_t)ureads_[ext.first_read].el].is_exl3_trellis);
        if (single_bf16) {
            const UniqueRead& u = ureads_[ext.first_read];
            LayerCache& c = caches_[(size_t)u.el];
            const size_t hdim = (size_t)tables_[(size_t)u.el].head_dim;
            uint16_t* slot_ptr = c.data.data() + (size_t)u.slot * hdim;
            Dsv41ReadTask rt{ext.fd, ext.fd_buf, false, ext.align, ext.off, ext.len, ext.need,
                             reinterpret_cast<uint8_t*>(slot_ptr), false};
            dsv41_read_task(rt);
            c.ref[(size_t)u.slot] = 1;
        } else {
            const size_t need_buf = (size_t)dsv41_align_up_u64(ext.len, 4096u);
            if (fallback_bounce_.size() < need_buf) fallback_bounce_.reset(need_buf, 4096u);
            Dsv41ReadTask rt{ext.fd, ext.fd_buf, ext.direct, ext.align, ext.off, ext.len, ext.need,
                             fallback_bounce_.data(), ext.direct};
            dsv41_read_task(rt);
            scatter_extent(ext, fallback_bounce_.data());
        }
    }

    for (const auto& m : miss_refs_) {
        const Table& t = tables_[(size_t)m.el];
        const LayerCache& c = caches_[(size_t)m.el];
        std::memcpy(m.dst, c.data.data() + (size_t)m.slot * (size_t)t.head_dim, t.out_row_bytes);
    }

    guard.active = false;
    miss_refs_.clear();
    ureads_.clear();
    extents_.clear();
    std::fill(in_flight_.begin(), in_flight_.end(), 0);
}

void Hy41EngramStore::fetch_rows(int el, const int64_t* row_ids, int count, uint16_t* dst) {
    if (count <= 0) return;
    if (el < 0 || (size_t)el >= tables_.size()) {
        throw std::out_of_range("Hy41EngramStore::fetch_rows: layer index out of range");
    }
    if (!row_ids || !dst) {
        throw std::invalid_argument("Hy41EngramStore::fetch_rows: null pointer");
    }
    std::lock_guard<std::mutex> lk(io_mu_);
    const size_t hdim = (size_t)tables_[(size_t)el].head_dim;
    for (int i = 0; i < count; ++i) {
        stage_row_locked(el, row_ids[i], dst + (size_t)i * hdim);
    }
    flush_misses_locked();
}

void Hy41EngramStore::fetch_all_layers(int M, int n_heads, const int64_t* engram_rows,
                                       uint16_t* const* dst_layers, int first_el, int last_el) {
    const int n_layers = (int)tables_.size();
    if (M <= 0 || n_heads <= 0 || n_layers == 0) return;
    const int lo = std::max(0, first_el);
    const int hi = (last_el < 0) ? n_layers : std::min(last_el, n_layers);
    if (lo >= hi) return;
    if (!engram_rows || !dst_layers) {
        throw std::invalid_argument("Hy41EngramStore::fetch_all_layers: null pointer");
    }
    for (int el = lo; el < hi; ++el) {
        if (!dst_layers[el]) {
            throw std::invalid_argument("Hy41EngramStore::fetch_all_layers: null dst_layers entry");
        }
    }

    std::lock_guard<std::mutex> lk(io_mu_);
    for (int el = lo; el < hi; ++el) {
        uint16_t* base_dst = dst_layers[el];
        const size_t hdim = (size_t)tables_[(size_t)el].head_dim;
        for (int t = 0; t < M; ++t) {
            const int64_t* rptr = engram_rows + ((size_t)t * (size_t)n_layers + (size_t)el) * (size_t)n_heads;
            uint16_t* tok_dst = base_dst + (size_t)t * (size_t)n_heads * hdim;
            for (int h = 0; h < n_heads; ++h) {
                stage_row_locked(el, rptr[h], tok_dst + (size_t)h * hdim);
            }
        }
    }
    flush_misses_locked();
}
#endif  // XE_HY41_ENGRAM_HASH_ONLY

}  // namespace xe2
