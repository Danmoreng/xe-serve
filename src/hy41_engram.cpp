// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "hy41_engram.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <unistd.h>

namespace xe2 {

namespace {

// Exact replica of NumPy's SeedSequence(entropy).generate_state(4, dtype=uint32) + PCG64 (XSL-RR)
// and Generator.integers(0, high, dtype=int64) (Lemire's method with 64-bit rng_next).
struct NumpyPcg64 {
    unsigned __int128 state = 0;
    unsigned __int128 inc = 0;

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
        const unsigned __int128 init_state = ((unsigned __int128)u64(0) << 64) | (unsigned __int128)u64(2);
        const unsigned __int128 init_seq = ((unsigned __int128)u64(4) << 64) | (unsigned __int128)u64(6);

        state = 0;
        inc = (init_seq << 1) | 1u;
        step();
        state += init_state;
        step();
    }

    static constexpr unsigned __int128 kMult =
        ((unsigned __int128)2549297995355413924ull << 64) | (unsigned __int128)4865540595714422341ull;

    void step() { state = state * kMult + inc; }

    uint64_t next_u64() {
        step();
        uint64_t xored = (uint64_t)(state >> 64) ^ (uint64_t)state;
        unsigned int rot = (unsigned int)(state >> 122);
        return rot == 0 ? xored : ((xored >> rot) | (xored << (64 - rot)));
    }

    // Exact NumPy random_bounded_uint64 (Lemire's 128-bit multiply-high method)
    uint64_t bounded_u64(uint64_t rng) {
        if (rng == 0) return 0;
        const uint64_t count = rng + 1;
        unsigned __int128 m = (unsigned __int128)next_u64() * (unsigned __int128)count;
        uint64_t leftover = (uint64_t)m;
        if (leftover < count) {
            const uint64_t threshold = (uint64_t)(0ull - count) % count;
            while (leftover < threshold) {
                m = (unsigned __int128)next_u64() * (unsigned __int128)count;
                leftover = (uint64_t)m;
            }
        }
        return (uint64_t)(m >> 64);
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
void Hy41EngramStore::LayerCache::init(int capacity, int dim) {
    cap = std::max(16, capacity);
    used = 0;
    head = tail = -1;
    data.assign((size_t)cap * (size_t)dim, 0);
    nodes.assign((size_t)cap, LruNode{});
    map.clear();
    map.reserve((size_t)cap * 2);
}

void Hy41EngramStore::LayerCache::touch(int slot) {
    if (slot == head) return;
    int p = nodes[(size_t)slot].prev;
    int n = nodes[(size_t)slot].next;
    if (p >= 0) nodes[(size_t)p].next = n;
    if (n >= 0) nodes[(size_t)n].prev = p;
    if (slot == tail) tail = p;
    nodes[(size_t)slot].prev = -1;
    nodes[(size_t)slot].next = head;
    if (head >= 0) nodes[(size_t)head].prev = slot;
    head = slot;
    if (tail < 0) tail = slot;
}

int Hy41EngramStore::LayerCache::alloc_or_evict(int64_t row) {
    int slot = -1;
    if (used < cap) {
        slot = used++;
        nodes[(size_t)slot].prev = -1;
        nodes[(size_t)slot].next = head;
        if (head >= 0) nodes[(size_t)head].prev = slot;
        head = slot;
        if (tail < 0) tail = slot;
    } else {
        slot = tail;
        map.erase(nodes[(size_t)slot].row);
        touch(slot);
    }
    nodes[(size_t)slot].row = row;
    map[row] = slot;
    return slot;
}

Hy41EngramStore::Hy41EngramStore(const SafetensorsStore& store, const Hy41Config& cfg, size_t cache_rows_per_layer) {
    const int hdim = cfg.engram_n_embed_per_ngram / std::max(1, cfg.engram_n_head_per_ngram);
    tables_.resize(cfg.engram_layer_indices.size());
    caches_.resize(cfg.engram_layer_indices.size());

    bounce_cap_ = 16384;
    bounce_raw_.resize(bounce_cap_ + kMoeIoAlign);
    uintptr_t p = (uintptr_t)bounce_raw_.data();
    bounce_aligned_ = (uint8_t*)((p + kMoeIoAlign - 1) & ~(uintptr_t)(kMoeIoAlign - 1));

    for (size_t el = 0; el < cfg.engram_layer_indices.size(); ++el) {
        const int L = cfg.engram_layer_indices[el];
        const std::string tname = "model.layers." + std::to_string(L) + ".engram_layer.multi_head_embedding.embedding.weight";
        const auto& ti = store.get(tname);
        if (ti.dtype != "BF16" || ti.shape.size() != 2 || ti.shape[1] != hdim) {
            throw std::runtime_error("Hy41EngramStore: unexpected shape/dtype for " + tname);
        }
        Table& t = tables_[el];
        t.layer_idx = L;
        t.num_rows = ti.shape[0];
        t.head_dim = hdim;
        t.row_bytes = (size_t)hdim * sizeof(uint16_t);
        t.shard_path = store.file_path(ti.file_idx);
        t.base_off = ti.file_off;
        t.fd_buf = ::open(t.shard_path.c_str(), O_RDONLY);
        if (t.fd_buf < 0) {
            throw std::runtime_error("Hy41EngramStore: cannot open " + t.shard_path);
        }
        t.fd_dir = ::open(t.shard_path.c_str(), O_RDONLY | O_DIRECT);
        t.align = 512;
        if (t.fd_dir >= 0) {
            // Probe 512-byte O_DIRECT alignment; fall back to 4096 or buffered if refused
            ssize_t r = ::pread(t.fd_dir, bounce_aligned_, 512, 0);
            if (r < 0) {
                t.align = 4096;
                r = ::pread(t.fd_dir, bounce_aligned_, 4096, 0);
                if (r < 0) {
                    ::close(t.fd_dir);
                    t.fd_dir = -1;
                }
            }
        }
        caches_[el].init((int)cache_rows_per_layer, hdim);
    }
#ifdef DSV41_HAVE_LINUX_IO_URING
    {
        auto r = std::make_unique<Dsv41IoUring>(128u);
        if (r->valid()) uring_ = std::move(r);
    }
#endif
}

Hy41EngramStore::~Hy41EngramStore() {
    for (auto& t : tables_) {
        if (t.fd_buf >= 0) ::close(t.fd_buf);
        if (t.fd_dir >= 0) ::close(t.fd_dir);
    }
}

void Hy41EngramStore::clear_cache() {
    for (size_t i = 0; i < caches_.size(); ++i) {
        caches_[i].init(caches_[i].cap, tables_[i].head_dim);
    }
    hits_ = misses_ = 0;
}

void Hy41EngramStore::read_raw_row(const Table& t, int64_t row, uint16_t* dst) {
    if (row < 0 || row >= t.num_rows) {
        std::memset(dst, 0, t.row_bytes);
        return;
    }
    const uint64_t file_off = t.base_off + (uint64_t)row * (uint64_t)t.row_bytes;
    if (t.fd_dir >= 0) {
        const uint64_t a = file_off & ~(uint64_t)(t.align - 1);
        const size_t skew = (size_t)(file_off - a);
        const size_t len = (skew + t.row_bytes + t.align - 1) & ~(t.align - 1);
        if (len <= bounce_cap_) {
            const ssize_t r = ::pread(t.fd_dir, bounce_aligned_, len, (off_t)a);
            if (r >= (ssize_t)(skew + t.row_bytes)) {
                std::memcpy(dst, bounce_aligned_ + skew, t.row_bytes);
                return;
            }
        }
    }
    const ssize_t r = ::pread(t.fd_buf, dst, t.row_bytes, (off_t)file_off);
    if (r != (ssize_t)t.row_bytes) {
        throw std::runtime_error("Hy41EngramStore: short pread on " + t.shard_path);
    }
}

void Hy41EngramStore::fetch_rows(int el, const int64_t* row_ids, int count, uint16_t* dst) {
    const Table& t = tables_.at((size_t)el);
    LayerCache& c = caches_.at((size_t)el);
    const size_t hdim = (size_t)t.head_dim;

    struct MissRef {
        int out_idx;
        int64_t row;
        int slot;
    };
    std::vector<MissRef> misses;
    std::unordered_map<int64_t, int> miss_slot_map;
    misses.reserve((size_t)count);

    for (int i = 0; i < count; ++i) {
        const int64_t r = row_ids[i];
        if (r < 0 || r >= t.num_rows) {
            std::memset(dst + (size_t)i * hdim, 0, t.row_bytes);
            continue;
        }
        auto it = c.map.find(r);
        if (it != c.map.end()) {
            c.touch(it->second);
            std::memcpy(dst + (size_t)i * hdim, c.data.data() + (size_t)it->second * hdim, t.row_bytes);
            ++hits_;
        } else {
            auto mit = miss_slot_map.find(r);
            if (mit != miss_slot_map.end()) {
                misses.push_back({i, r, mit->second});
            } else {
                const int slot = c.alloc_or_evict(r);
                miss_slot_map.emplace(r, slot);
                misses.push_back({i, r, slot});
                ++misses_;
            }
        }
    }
    if (misses.empty()) return;

    // Collect unique cache-miss slots to read in parallel via 128-QD io_uring
    struct UniqueRead {
        int64_t row;
        int slot;
        uint64_t aligned_off;
        size_t skew;
        size_t len;
        size_t need;
    };
    std::vector<UniqueRead> ureads;
    ureads.reserve(miss_slot_map.size());
    for (const auto& kv : miss_slot_map) {
        const int64_t r = kv.first;
        const int slot = kv.second;
        const uint64_t exact_off = t.base_off + (uint64_t)r * (uint64_t)t.row_bytes;
        if (t.fd_dir >= 0) {
            const uint64_t a = exact_off & ~(uint64_t)(t.align - 1);
            const size_t skew = (size_t)(exact_off - a);
            const size_t len = (skew + t.row_bytes + t.align - 1) & ~(t.align - 1);
            ureads.push_back({r, slot, a, skew, len, skew + t.row_bytes});
        } else {
            ureads.push_back({r, slot, exact_off, 0, t.row_bytes, t.row_bytes});
        }
    }
    std::sort(ureads.begin(), ureads.end(), [](const UniqueRead& a, const UniqueRead& b) {
        return a.aligned_off < b.aligned_off;
    });

    size_t done = 0;
#ifdef DSV41_HAVE_LINUX_IO_URING
    if (uring_ && uring_->valid() && ureads.size() >= 2) {
        std::vector<Dsv41ReadTask> utasks;
        utasks.reserve(128);
        while (done < ureads.size()) {
            const size_t end = std::min(ureads.size(), done + (size_t)128);
            size_t wave_bytes = 0;
            for (size_t i = done; i < end; ++i) {
                wave_bytes += (size_t)dsv41_align_up_u64(ureads[i].len, 4096);
            }
            if (uring_bounce_.size() < wave_bytes) uring_bounce_.reset(wave_bytes, 4096);
            utasks.clear();
            size_t boff = 0;
            for (size_t i = done; i < end; ++i) {
                const auto& u = ureads[i];
                const bool direct = (t.fd_dir >= 0);
                utasks.push_back({direct ? t.fd_dir : t.fd_buf, t.fd_buf, direct, (uint32_t)t.align,
                                  u.aligned_off, u.len, u.need, uring_bounce_.data() + boff, true});
                boff += (size_t)dsv41_align_up_u64(u.len, 4096);
            }
            std::string err;
            const bool ran = uring_->run(
                utasks,
                [&](size_t li) {
                    const auto& u = ureads[done + li];
                    uint16_t* slot_ptr = c.data.data() + (size_t)u.slot * hdim;
                    std::memcpy(slot_ptr, utasks[li].dst + u.skew, t.row_bytes);
                },
                nullptr, err);
            if (!ran) {
                uring_.reset();
                break;
            }
            if (!err.empty()) throw std::runtime_error("Hy41EngramStore: " + err);
            done = end;
        }
    }
#endif
    for (; done < ureads.size(); ++done) {
        uint16_t* slot_ptr = c.data.data() + (size_t)ureads[done].slot * hdim;
        read_raw_row(t, ureads[done].row, slot_ptr);
    }

    for (const auto& m : misses) {
        std::memcpy(dst + (size_t)m.out_idx * hdim, c.data.data() + (size_t)m.slot * hdim, t.row_bytes);
    }
}
#endif  // XE_HY41_ENGRAM_HASH_ONLY

}  // namespace xe2
