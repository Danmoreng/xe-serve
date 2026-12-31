// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Serialize Gemma-4 / Llama / Inkling-2 / Muse Tier-2 host snapshots into the XEB1 blob store,
// promote NVMe hits back into RAM on lookup, and idle-persist RAM entries lazily write-behind.

#include "gemma4_prefix_cache.hpp"
#include "host_util.hpp"
#include "inkling2_prefix_cache.hpp"
#include "llama_prefix_cache.hpp"
#include "muse_ram_cache.hpp"
#include "nvme_host_blob_store.hpp"
#include "qwen4_nvme_idle_persist.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xe2 {

class SizeWriter {
    size_t n_ = 0;
public:
    void u8(uint8_t) { n_ += 1; }
    void u32(uint32_t) { n_ += 4; }
    void i32(int32_t) { n_ += 4; }
    void u64(uint64_t) { n_ += 8; }
    void bytes(const uint8_t*, size_t n) { n_ += 8 + n; }
    size_t size() const { return n_; }
};

class SpanWriter {
    uint8_t* dst_;
    size_t cap_;
    size_t off_ = 0;
    bool ok_ = true;
    bool take(size_t k) {
        if (!ok_ || k > cap_ - off_) {
            ok_ = false;
            return false;
        }
        return true;
    }
public:
    SpanWriter(uint8_t* dst, size_t cap) : dst_(dst), cap_(cap) {}
    bool ok() const { return ok_ && off_ == cap_; }
    void u8(uint8_t v) {
        if (take(1)) dst_[off_++] = v;
    }
    void u32(uint32_t v) {
        if (take(4)) {
            std::memcpy(dst_ + off_, &v, 4);
            off_ += 4;
        }
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void u64(uint64_t v) {
        if (take(8)) {
            std::memcpy(dst_ + off_, &v, 8);
            off_ += 8;
        }
    }
    void bytes(const uint8_t* p, size_t n) {
        u64(n);
        if (n && take(n)) {
            std::memcpy(dst_ + off_, p, n);
            off_ += n;
        }
    }
};

class ByteWriter {
    std::vector<uint8_t>& out_;
public:
    explicit ByteWriter(std::vector<uint8_t>& out) : out_(out) {}
    void u8(uint8_t v) { out_.push_back(v); }
    void u32(uint32_t v) {
        uint8_t b[4];
        std::memcpy(b, &v, 4);
        out_.insert(out_.end(), b, b + 4);
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void u64(uint64_t v) {
        uint8_t b[8];
        std::memcpy(b, &v, 8);
        out_.insert(out_.end(), b, b + 8);
    }
    void bytes(const uint8_t* p, size_t n) {
        u64(n);
        if (n) out_.insert(out_.end(), p, p + n);
    }
};

class ByteReader {
    const uint8_t* p_;
    size_t n_;
    size_t off_ = 0;
    bool ok_ = true;
public:
    ByteReader(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    bool ok() const { return ok_ && off_ == n_; }
    bool need(size_t k) {
        if (!ok_ || off_ + k > n_) {
            ok_ = false;
            return false;
        }
        return true;
    }
    uint8_t u8() {
        if (!need(1)) return 0;
        return p_[off_++];
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v = 0;
        std::memcpy(&v, p_ + off_, 4);
        off_ += 4;
        return v;
    }
    int32_t i32() { return static_cast<int32_t>(u32()); }
    uint64_t u64() {
        if (!need(8)) return 0;
        uint64_t v = 0;
        std::memcpy(&v, p_ + off_, 8);
        off_ += 8;
        return v;
    }
    bool view_bytes(const uint8_t*& out_ptr, size_t& out_len) {
        const uint64_t n = u64();
        if (!ok_ || n > n_ - off_) {
            ok_ = false;
            return false;
        }
        out_ptr = p_ + off_;
        out_len = static_cast<size_t>(n);
        off_ += out_len;
        return true;
    }
    bool bytes(std::vector<uint8_t>& out) {
        const uint8_t* ptr = nullptr;
        size_t len = 0;
        if (!view_bytes(ptr, len)) return false;
        out.assign(ptr, ptr + len);
        return true;
    }
};

inline uint64_t gemma4_nvme_identity_hash(const Gemma4T2Identity& id) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(id.format_version);
    mix(id.kv_dtype);
    mix(id.max_batch);
    mix(id.model_fingerprint);
    mix(id.drafter_fingerprint);
    mix(id.owners.size());
    for (const auto& o : id.owners) {
        mix(o.layer);
        mix(o.ring_cap);
        mix(o.window);
        mix(o.cap);
        for (uint32_t rb : o.row_bytes) mix(rb);
    }
    return h ? h : 1;
}

inline uint64_t llama_nvme_identity_hash(const LlamaT2Identity& id) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(id.format_version);
    mix(id.kv_int8);
    mix(id.num_layers);
    mix(id.num_kv_heads);
    mix(id.head_dim);
    mix(id.max_seq);
    mix(id.model_fingerprint);
    return h ? h : 1;
}

template <class Writer>
inline void write_gemma4_entry(Writer& w, const Gemma4T2Entry& e) {
    w.u32(e.id.format_version);
    w.u32(e.id.kv_dtype);
    w.u32(e.id.max_batch);
    w.u64(e.id.model_fingerprint);
    w.u64(e.id.drafter_fingerprint);
    w.u32(static_cast<uint32_t>(e.id.owners.size()));
    for (const auto& o : e.id.owners) {
        w.u32(o.layer);
        w.u32(o.ring_cap);
        w.u32(o.window);
        w.u32(o.cap);
        for (uint32_t rb : o.row_bytes) w.u32(rb);
    }
    w.u32(static_cast<uint32_t>(e.owners.size()));
    for (const auto& snap : e.owners) {
        w.i32(snap.lo);
        w.u32(static_cast<uint32_t>(snap.blocks.size()));
        for (const auto& blk : snap.blocks) {
            w.i32(blk ? blk->row0 : 0);
            w.i32(blk ? blk->rows : 0);
            w.u64(blk ? blk->checksum : 0);
            if (blk) w.bytes(blk->bytes.data(), blk->bytes.size());
            else w.bytes(nullptr, 0);
        }
    }
}

inline size_t gemma4_serialized_bytes(const Gemma4T2Entry& e) {
    SizeWriter sw;
    write_gemma4_entry(sw, e);
    return sw.size();
}

inline std::vector<uint8_t> serialize_gemma4_entry(const Gemma4T2Entry& e) {
    std::vector<uint8_t> out;
    out.reserve(gemma4_serialized_bytes(e));
    ByteWriter w(out);
    write_gemma4_entry(w, e);
    return out;
}

inline std::shared_ptr<Gemma4T2Entry> deserialize_gemma4_entry(const std::vector<int32_t>& tokens,
                                                               const std::vector<uint8_t>& payload) {
    ByteReader r(payload.data(), payload.size());
    auto e = std::make_shared<Gemma4T2Entry>();
    e->tokens.assign(tokens.begin(), tokens.end());
    e->id.format_version = r.u32();
    e->id.kv_dtype = r.u32();
    e->id.max_batch = r.u32();
    e->id.model_fingerprint = r.u64();
    e->id.drafter_fingerprint = r.u64();
    const uint32_t n_own = r.u32();
    if (n_own == 0 || n_own > 512) return nullptr;
    e->id.owners.resize(n_own);
    for (uint32_t i = 0; i < n_own; ++i) {
        auto& o = e->id.owners[i];
        o.layer = r.u32();
        o.ring_cap = r.u32();
        o.window = r.u32();
        o.cap = r.u32();
        for (int p = 0; p < kGemma4T2Planes; ++p) o.row_bytes[static_cast<size_t>(p)] = r.u32();
    }
    const uint32_t n_snap = r.u32();
    if (n_snap != n_own) return nullptr;
    e->owners.resize(n_snap);
    for (uint32_t i = 0; i < n_snap; ++i) {
        e->owners[i].lo = r.i32();
        const uint32_t nb = r.u32();
        if (nb > 100000) return nullptr;
        for (uint32_t b = 0; b < nb; ++b) {
            auto blk = std::make_shared<Gemma4T2Block>();
            blk->row0 = r.i32();
            blk->rows = r.i32();
            blk->checksum = r.u64();
            const uint8_t* ptr = nullptr;
            size_t len = 0;
            if (!r.view_bytes(ptr, len)) return nullptr;
            if (len) {
                blk->bytes = Q4PageBytes(len);
                std::memcpy(blk->bytes.data(), ptr, len);
            }
            e->owners[i].blocks.push_back(std::move(blk));
        }
    }
    if (!r.ok()) return nullptr;
    return e;
}

template <class Writer>
inline void write_llama_entry(Writer& w, const LlamaT2Entry& e) {
    w.u32(e.id.format_version);
    w.u32(e.id.kv_int8);
    w.u32(e.id.num_layers);
    w.u32(e.id.num_kv_heads);
    w.u32(e.id.head_dim);
    w.u32(e.id.max_seq);
    w.u64(e.id.model_fingerprint);
    w.u32(static_cast<uint32_t>(e.blocks.size()));
    for (const auto& blk : e.blocks) {
        w.i32(blk ? blk->row0 : 0);
        w.i32(blk ? blk->rows : 0);
        w.u64(blk ? blk->checksum : 0);
        if (blk) w.bytes(blk->bytes.data(), blk->bytes.size());
        else w.bytes(nullptr, 0);
    }
}

inline size_t llama_serialized_bytes(const LlamaT2Entry& e) {
    SizeWriter sw;
    write_llama_entry(sw, e);
    return sw.size();
}

inline std::vector<uint8_t> serialize_llama_entry(const LlamaT2Entry& e) {
    std::vector<uint8_t> out;
    out.reserve(llama_serialized_bytes(e));
    ByteWriter w(out);
    write_llama_entry(w, e);
    return out;
}

inline std::shared_ptr<LlamaT2Entry> deserialize_llama_entry(const std::vector<int32_t>& tokens,
                                                             const std::vector<uint8_t>& payload) {
    ByteReader r(payload.data(), payload.size());
    auto e = std::make_shared<LlamaT2Entry>();
    e->tokens.assign(tokens.begin(), tokens.end());
    e->id.format_version = r.u32();
    e->id.kv_int8 = r.u32();
    e->id.num_layers = r.u32();
    e->id.num_kv_heads = r.u32();
    e->id.head_dim = r.u32();
    e->id.max_seq = r.u32();
    e->id.model_fingerprint = r.u64();
    const uint32_t nb = r.u32();
    if (nb > 100000) return nullptr;
    for (uint32_t i = 0; i < nb; ++i) {
        auto blk = std::make_shared<LlamaT2Block>();
        blk->row0 = r.i32();
        blk->rows = r.i32();
        blk->checksum = r.u64();
        const uint8_t* ptr = nullptr;
        size_t len = 0;
        if (!r.view_bytes(ptr, len)) return nullptr;
        if (len) {
            blk->bytes = Q4PageBytes(len);
            std::memcpy(blk->bytes.data(), ptr, len);
        }
        e->blocks.push_back(std::move(blk));
    }
    if (!r.ok()) return nullptr;
    return e;
}

template <class Writer>
inline void write_inkling2_snap(Writer& w, const Ink2SlotPrefix& snap) {
    w.i32(snap.n_tokens);
    w.u32(static_cast<uint32_t>(snap.visits.size()));
    for (const auto& v : snap.visits) {
        w.u8(v.is_local ? 1 : 0);
        w.i32(v.rows);
        w.bytes(v.k.data(), v.k.size());
        w.bytes(v.v.data(), v.v.size());
    }
    w.u32(static_cast<uint32_t>(snap.rings.size()));
    for (const auto& rg : snap.rings) {
        w.bytes(rg.k_ring.data(), rg.k_ring.size());
        w.bytes(rg.v_ring.data(), rg.v_ring.size());
        w.bytes(rg.attn_ring.data(), rg.attn_ring.size());
        w.bytes(rg.mlp_ring.data(), rg.mlp_ring.size());
    }
}

inline size_t inkling2_serialized_bytes(const Ink2SlotPrefix& snap) {
    SizeWriter sw;
    write_inkling2_snap(sw, snap);
    return sw.size();
}

inline std::vector<uint8_t> serialize_inkling2_snap(const Ink2SlotPrefix& snap) {
    std::vector<uint8_t> out;
    out.reserve(inkling2_serialized_bytes(snap));
    ByteWriter w(out);
    write_inkling2_snap(w, snap);
    return out;
}

inline bool deserialize_inkling2_snap(const std::vector<uint8_t>& payload, Ink2SlotPrefix& snap) {
    ByteReader r(payload.data(), payload.size());
    snap = {};
    snap.n_tokens = r.i32();
    const uint32_t nv = r.u32();
    if (nv > 4096) return false;
    snap.visits.resize(nv);
    for (uint32_t i = 0; i < nv; ++i) {
        snap.visits[i].is_local = r.u8() != 0;
        snap.visits[i].rows = r.i32();
        if (!r.bytes(snap.visits[i].k) || !r.bytes(snap.visits[i].v)) return false;
    }
    const uint32_t nr = r.u32();
    if (nr > 4096) return false;
    snap.rings.resize(nr);
    for (uint32_t i = 0; i < nr; ++i) {
        if (!r.bytes(snap.rings[i].k_ring) || !r.bytes(snap.rings[i].v_ring) ||
            !r.bytes(snap.rings[i].attn_ring) || !r.bytes(snap.rings[i].mlp_ring))
            return false;
    }
    return r.ok();
}

inline bool gemma4_promote_from_nvme(Gemma4PrefixCache& cache, NvmeHostBlobStore& store,
                                     const std::vector<int>& prompt) {
    std::vector<int32_t> p32(prompt.begin(), prompt.end());
    auto blob = store.find_best(p32);
    if (!blob) return false;
    auto entry = deserialize_gemma4_entry(blob->tokens, blob->payload);
    return entry && cache.insert_loaded(std::move(entry));
}

inline bool llama_promote_from_nvme(LlamaPrefixCache& cache, NvmeHostBlobStore& store,
                                    const std::vector<int>& prompt) {
    std::vector<int32_t> p32(prompt.begin(), prompt.end());
    auto blob = store.find_best(p32);
    if (!blob) return false;
    auto entry = deserialize_llama_entry(blob->tokens, blob->payload);
    return entry && cache.insert_loaded(std::move(entry));
}

inline uint64_t muse_nvme_identity_hash(const std::string& model_dir, uint32_t quant_fmt,
                                        uint32_t kv_quant, int tp_size, int max_seq, bool has_dflash) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(1u); // Muse XEB1 payload format version
    for (unsigned char c : model_dir) mix(c);
    mix(quant_fmt);
    mix(kv_quant);
    mix(static_cast<uint64_t>(tp_size));
    mix(static_cast<uint64_t>(max_seq));
    mix(has_dflash ? 1u : 0u);
    return h ? h : 1;
}

template <class Writer>
inline void write_muse_entry(Writer& w, const MuseSlotSnapshot& s) {
    w.u32(1u); // payload version
    w.u8(s.has_dflash ? 1u : 0u);
    w.i32(s.swa_window);
    w.i32(s.df_window);
    w.u32(static_cast<uint32_t>(s.image_tags.size()));
    for (const auto& t : s.image_tags) {
        w.i32(t.prompt_pos);
        w.i32(t.num_tokens);
        w.bytes(t.digest.data(), t.digest.size());
    }
    w.u32(static_cast<uint32_t>(s.ranks.size()));
    for (const auto& rk : s.ranks) {
        w.i32(rk.lb);
        w.i32(rk.le);
        w.i32(rk.tp_rank);
        w.i32(rk.tp_size);
        w.u8(rk.has_dflash ? 1u : 0u);
        w.u32(static_cast<uint32_t>(rk.blocks.size()));
        for (const auto& blk : rk.blocks) {
            w.i32(blk ? blk->row0 : 0);
            w.i32(blk ? blk->rows : 0);
            w.u64(blk ? blk->checksum : 0);
            if (blk) w.bytes(blk->data.data(), blk->data.size());
            else w.bytes(nullptr, 0);
        }
        w.i32(rk.rings.cur_pos);
        w.i32(rk.rings.swa_lo);
        w.i32(rk.rings.swa_valid);
        w.i32(rk.rings.df_lo);
        w.i32(rk.rings.df_valid);
        w.u64(rk.rings.checksum);
        w.bytes(rk.rings.data.data(), rk.rings.data.size());
    }
}

inline size_t muse_serialized_bytes(const MuseSlotSnapshot& s) {
    SizeWriter sw;
    write_muse_entry(sw, s);
    return sw.size();
}

inline std::vector<uint8_t> serialize_muse_entry(const MuseSlotSnapshot& s) {
    std::vector<uint8_t> out;
    out.reserve(muse_serialized_bytes(s));
    ByteWriter w(out);
    write_muse_entry(w, s);
    return out;
}

inline std::shared_ptr<MuseSlotSnapshot> deserialize_muse_entry(const std::vector<int32_t>& tokens,
                                                                const std::vector<uint8_t>& payload) {
    ByteReader r(payload.data(), payload.size());
    if (r.u32() != 1u) return nullptr;
    auto s = std::make_shared<MuseSlotSnapshot>();
    s->tokens = tokens;
    s->has_dflash = (r.u8() != 0u);
    s->swa_window = r.i32();
    s->df_window = r.i32();
    const uint32_t n_img = r.u32();
    if (n_img > 4096) return nullptr;
    s->image_tags.resize(n_img);
    for (uint32_t i = 0; i < n_img; ++i) {
        s->image_tags[i].prompt_pos = r.i32();
        s->image_tags[i].num_tokens = r.i32();
        const uint8_t* dig = nullptr;
        size_t dig_len = 0;
        if (!r.view_bytes(dig, dig_len) || dig_len != s->image_tags[i].digest.size()) return nullptr;
        std::memcpy(s->image_tags[i].digest.data(), dig, dig_len);
    }
    const uint32_t n_ranks = r.u32();
    if (n_ranks == 0 || n_ranks > 16) return nullptr;
    s->ranks.resize(n_ranks);
    for (uint32_t ri = 0; ri < n_ranks; ++ri) {
        auto& rk = s->ranks[ri];
        rk.lb = r.i32();
        rk.le = r.i32();
        rk.tp_rank = r.i32();
        rk.tp_size = r.i32();
        rk.has_dflash = (r.u8() != 0u);
        const uint32_t n_blk = r.u32();
        if (n_blk > 100000) return nullptr;
        rk.blocks.reserve(n_blk);
        for (uint32_t bi = 0; bi < n_blk; ++bi) {
            auto blk = std::make_shared<MuseGlobalBlock>();
            blk->row0 = r.i32();
            blk->rows = r.i32();
            blk->checksum = r.u64();
            const uint8_t* ptr = nullptr;
            size_t len = 0;
            if (!r.view_bytes(ptr, len)) return nullptr;
            if (len) {
                if (muse_ram_checksum(ptr, len) != blk->checksum) return nullptr;
                blk->data = Q4PageBytes(len);
                std::memcpy(blk->data.data(), ptr, len);
            }
            rk.blocks.push_back(std::move(blk));
        }
        rk.rings.cur_pos = r.i32();
        rk.rings.swa_lo = r.i32();
        rk.rings.swa_valid = r.i32();
        rk.rings.df_lo = r.i32();
        rk.rings.df_valid = r.i32();
        rk.rings.checksum = r.u64();
        const uint8_t* rptr = nullptr;
        size_t rlen = 0;
        if (!r.view_bytes(rptr, rlen)) return nullptr;
        if (rlen) {
            if (muse_ram_checksum(rptr, rlen) != rk.rings.checksum) return nullptr;
            rk.rings.data = Q4PageBytes(rlen);
            std::memcpy(rk.rings.data.data(), rptr, rlen);
        }
    }
    if (!r.ok()) return nullptr;
    return s;
}

inline bool muse_promote_from_nvme(MuseRamPrefixCache& cache, NvmeHostBlobStore& store,
                                   const std::vector<int32_t>& prompt) {
    auto blob = store.find_best(prompt);
    if (!blob) return false;
    auto snap = deserialize_muse_entry(blob->tokens, blob->payload);
    return snap && cache.insert_loaded(std::move(snap));
}

inline bool inkling2_promote_from_nvme(Inkling2PrefixCache& cache, NvmeHostBlobStore& store,
                                       const std::vector<int32_t>& prompt) {
    auto blob = store.find_best(prompt);
    if (!blob) return false;
    Ink2SlotPrefix snap;
    if (!deserialize_inkling2_snap(blob->payload, snap)) return false;
    return cache.insert_loaded(blob->tokens, std::move(snap));
}

// Lazy descriptor for one RAM-resident snapshot eligible for Tier-3 NVMe persistence.
// Payload bytes are materialized only for unpersisted, quota-admitted entries, one at a time,
// directly into the store's aligned I/O buffer (avoiding O(N^2) COW-block expansion in RAM).
struct HostNvmePersistItem {
    std::vector<int32_t> tokens;
    uint64_t payload_bytes = 0;
    std::function<bool(uint8_t* dst, size_t cap)> write_payload;
};

// Idle write-behind for host-RAM snapshot caches. Collect/persist callbacks keep this
// independent of a single family type.
class HostNvmeIdlePersister {
public:
    using CollectFn = std::function<std::vector<HostNvmePersistItem>()>;

    HostNvmeIdlePersister(NvmeHostBlobStore& store, NvmeIdlePersistOptions opt, CollectFn collect,
                          std::shared_ptr<NvmeIdleActivity> activity = {})
        : store_(store), opt_(opt), collect_(std::move(collect)),
          activity_(activity ? std::move(activity) : std::make_shared<NvmeIdleActivity>()) {}

    ~HostNvmeIdlePersister() { stop(); }
    HostNvmeIdlePersister(const HostNvmeIdlePersister&) = delete;
    HostNvmeIdlePersister& operator=(const HostNvmeIdlePersister&) = delete;

    std::shared_ptr<NvmeIdleActivity> activity() const { return activity_; }

    NvmeIdlePersistStats stats() const {
        NvmeIdlePersistStats s;
        s.idle_persisted = idle_persisted_.load(std::memory_order_relaxed);
        s.idle_skipped_dedup = idle_skipped_dedup_.load(std::memory_order_relaxed);
        s.idle_write_bytes = idle_write_bytes_.load(std::memory_order_relaxed);
        return s;
    }

    uint64_t pass_count() const { return pass_count_.load(std::memory_order_relaxed); }

    void set_memory_guard(uint64_t safety_floor_bytes, uint64_t (*avail_fn)()) {
        std::lock_guard<std::mutex> lk(mu_);
        explicit_floor_ = true;
        safety_floor_bytes_ = safety_floor_bytes;
        avail_mem_fn_ = avail_fn;
    }

    void persist_now_for_test(bool require_idle) { (void)persist_pass(require_idle, false); }

    void start() {
        if (!opt_.enabled || started_) return;
        started_ = true;
        worker_ = std::thread([this] { worker_loop(); });
        std::fprintf(stderr,
                     "[prefix-cache-nvme] host idle persist ON (delay=%d ms; rollback XE_KV_NVME_IDLE_PERSIST_MS=0)\n",
                     opt_.idle_ms);
    }

    void stop() {
        stopping_.store(true, std::memory_order_release);
        activity_->notify();
        if (worker_.joinable()) worker_.join();
        started_ = false;
    }

private:
    NvmeHostBlobStore& store_;
    NvmeIdlePersistOptions opt_;
    CollectFn collect_;
    std::shared_ptr<NvmeIdleActivity> activity_;
    std::atomic<uint64_t> idle_persisted_{0};
    std::atomic<uint64_t> idle_skipped_dedup_{0};
    std::atomic<uint64_t> idle_write_bytes_{0};
    std::atomic<uint64_t> pass_count_{0};
    mutable std::mutex mu_;
    std::thread worker_;
    bool started_ = false;
    std::atomic<bool> stopping_{false};
    std::unordered_set<std::string> last_clean_keys_;
    bool explicit_floor_ = false;
    uint64_t safety_floor_bytes_ = 2ULL << 30;
    uint64_t (*avail_mem_fn_)() = &mem_available_bytes;

    bool has_mem_headroom(uint64_t disk_need) const {
        uint64_t (*avail_fn)() = nullptr;
        bool explicit_floor = false;
        uint64_t floor_cfg = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            avail_fn = avail_mem_fn_;
            explicit_floor = explicit_floor_;
            floor_cfg = safety_floor_bytes_;
        }
        if (!avail_fn) return true;
        if (!explicit_floor && disk_need < (4ULL << 20)) return true;
        const uint64_t avail = avail_fn();
        if (avail == 0) return true; // /proc/meminfo unavailable
        const uint64_t floor_b = explicit_floor
                                     ? floor_cfg
                                     : (disk_need >= (64ULL << 20) ? floor_cfg : (512ULL << 20));
        return avail > floor_b && disk_need < (avail - floor_b);
    }

    bool persist_pass(bool require_idle, bool skip_if_unchanged = false) {
        if (require_idle && (stopping_.load(std::memory_order_acquire) || activity_->busy()))
            return false;
        auto items = collect_();
        if (require_idle && (stopping_.load(std::memory_order_acquire) || activity_->busy()))
            return false;
        if (items.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            last_clean_keys_.clear();
            return true;
        }
        std::sort(items.begin(), items.end(), [](const HostNvmePersistItem& a, const HostNvmePersistItem& b) {
            if (a.tokens.size() != b.tokens.size()) return a.tokens.size() > b.tokens.size();
            const double sa = nvme_io::persist_score(static_cast<uint32_t>(a.tokens.size()), a.payload_bytes);
            const double sb = nvme_io::persist_score(static_cast<uint32_t>(b.tokens.size()), b.payload_bytes);
            return sa > sb;
        });

        std::vector<std::string> keys;
        keys.reserve(items.size());
        bool all_known = skip_if_unchanged;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& item : items) {
                std::string key = store_.make_key(item.tokens);
                if (all_known && last_clean_keys_.find(key) == last_clean_keys_.end()) all_known = false;
                keys.push_back(std::move(key));
            }
        }
        if (all_known) return true;

        pass_count_.fetch_add(1, std::memory_order_relaxed);
        std::unordered_set<std::string> completed_keys;
        completed_keys.reserve(items.size());
        std::vector<std::vector<int32_t>> kept_tokens;
        kept_tokens.reserve(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            if (require_idle && (stopping_.load(std::memory_order_acquire) || activity_->busy()))
                return false;
            auto& item = items[i];
            const std::string& key = keys[i];
            auto release_item = [&] {
                item.write_payload = nullptr;
                item.tokens.clear();
                item.tokens.shrink_to_fit();
            };
            if (nvme_io::is_superseded_by_kept(item.tokens, kept_tokens)) {
                idle_skipped_dedup_.fetch_add(1, std::memory_order_relaxed);
                completed_keys.insert(key);
                release_item();
                continue;
            }
            if (store_.has_persisted_key(key)) {
                idle_skipped_dedup_.fetch_add(1, std::memory_order_relaxed);
                completed_keys.insert(key);
                kept_tokens.push_back(std::move(item.tokens));
                release_item();
                continue;
            }
            const uint64_t disk_need = nvme_io::align_up(
                4096ULL + 8ULL + item.tokens.size() * sizeof(int32_t) + item.payload_bytes);
            if (disk_need > store_.config().max_bytes) {
                completed_keys.insert(key);
                release_item();
                continue;
            }
            if (!has_mem_headroom(disk_need)) {
                release_item();
                continue;
            }
            const uint64_t before = store_.stats().bytes_written;
            const uint64_t spills_before = store_.stats().spills;
            bool ok = false;
            try {
                ok = store_.persist_stream(item.tokens, item.payload_bytes, item.write_payload);
            } catch (const std::bad_alloc&) {
                std::fprintf(stderr, "[prefix-cache-nvme] skipping idle persist (%zu tok, %llu MiB): low host memory\n",
                             item.tokens.size(), static_cast<unsigned long long>(disk_need >> 20));
                release_item();
                continue;
            }
            completed_keys.insert(key);
            if (ok) kept_tokens.push_back(std::move(item.tokens));
            release_item();
            if (!ok) continue;
            const auto after = store_.stats();
            if (after.spills > spills_before) {
                idle_persisted_.fetch_add(1, std::memory_order_relaxed);
                idle_write_bytes_.fetch_add(after.bytes_written - before, std::memory_order_relaxed);
            } else {
                idle_skipped_dedup_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_clean_keys_ = std::move(completed_keys);
        }
        return true;
    }

    void worker_loop() {
        bool clean_idle_done = false;
        uint64_t last_clean_seq = 0;
        const int recheck_ms = std::clamp(opt_.idle_ms, 50, 5000);
        while (!stopping_.load(std::memory_order_acquire)) {
            if (clean_idle_done && activity_->seq() == last_clean_seq) {
                activity_->wait_for([&] {
                    return stopping_.load(std::memory_order_acquire) ||
                           activity_->seq() != last_clean_seq;
                }, recheck_ms);
                if (stopping_.load(std::memory_order_acquire)) break;
                if (activity_->seq() != last_clean_seq || activity_->busy()) {
                    clean_idle_done = false;
                    continue;
                }
                const uint64_t seq_before = activity_->seq();
                const bool done = persist_pass(/*require_idle=*/true, /*skip_if_unchanged=*/true);
                if (!done || activity_->busy() || activity_->seq() != seq_before) clean_idle_done = false;
                continue;
            }
            clean_idle_done = false;
            activity_->wait_until_idle([&] {
                return stopping_.load(std::memory_order_acquire) ||
                       activity_->idle_for_ms(opt_.idle_ms);
            }, opt_.idle_ms);
            if (stopping_.load(std::memory_order_acquire)) break;
            if (!activity_->idle_for_ms(opt_.idle_ms)) continue;
            const uint64_t seq_before = activity_->seq();
            const bool done = persist_pass(/*require_idle=*/true, /*skip_if_unchanged=*/false);
            if (done && !activity_->busy() && activity_->seq() == seq_before) {
                clean_idle_done = true;
                last_clean_seq = seq_before;
            }
        }
        (void)persist_pass(/*require_idle=*/false, /*skip_if_unchanged=*/false);
    }
};

inline HostNvmeIdlePersister::CollectFn gemma4_collect_fn(Gemma4PrefixCache& cache) {
    return [&cache] {
        std::vector<HostNvmePersistItem> out;
        auto entries = cache.ram_entries();
        out.reserve(entries.size());
        for (auto& e : entries) {
            if (!e || e->tokens.empty()) continue;
            HostNvmePersistItem item;
            item.tokens.assign(e->tokens.begin(), e->tokens.end());
            item.payload_bytes = gemma4_serialized_bytes(*e);
            item.write_payload = [e = std::move(e)](uint8_t* dst, size_t cap) {
                SpanWriter sw(dst, cap);
                write_gemma4_entry(sw, *e);
                return sw.ok();
            };
            out.push_back(std::move(item));
        }
        return out;
    };
}

inline HostNvmeIdlePersister::CollectFn llama_collect_fn(LlamaPrefixCache& cache) {
    return [&cache] {
        std::vector<HostNvmePersistItem> out;
        auto entries = cache.ram_entries();
        out.reserve(entries.size());
        for (auto& e : entries) {
            if (!e || e->tokens.empty()) continue;
            HostNvmePersistItem item;
            item.tokens.assign(e->tokens.begin(), e->tokens.end());
            item.payload_bytes = llama_serialized_bytes(*e);
            item.write_payload = [e = std::move(e)](uint8_t* dst, size_t cap) {
                SpanWriter sw(dst, cap);
                write_llama_entry(sw, *e);
                return sw.ok();
            };
            out.push_back(std::move(item));
        }
        return out;
    };
}

inline HostNvmeIdlePersister::CollectFn inkling2_collect_fn(Inkling2PrefixCache& cache) {
    return [&cache] {
        std::vector<HostNvmePersistItem> out;
        auto entries = cache.ram_entries();
        out.reserve(entries.size());
        for (auto& e : entries) {
            if (e.tokens.empty() || !e.snap) continue;
            HostNvmePersistItem item;
            item.tokens = std::move(e.tokens);
            item.payload_bytes = inkling2_serialized_bytes(*e.snap);
            item.write_payload = [snap = std::move(e.snap)](uint8_t* dst, size_t cap) {
                SpanWriter sw(dst, cap);
                write_inkling2_snap(sw, *snap);
                return sw.ok();
            };
            out.push_back(std::move(item));
        }
        return out;
    };
}

inline HostNvmeIdlePersister::CollectFn muse_collect_fn(MuseRamPrefixCache& cache) {
    return [&cache] {
        std::vector<HostNvmePersistItem> out;
        auto entries = cache.ram_entries();
        out.reserve(entries.size());
        for (auto& e : entries) {
            if (!e || e->tokens.empty()) continue;
            HostNvmePersistItem item;
            item.tokens = e->tokens;
            item.payload_bytes = muse_serialized_bytes(*e);
            item.write_payload = [e = std::move(e)](uint8_t* dst, size_t cap) {
                SpanWriter sw(dst, cap);
                write_muse_entry(sw, *e);
                return sw.ok();
            };
            out.push_back(std::move(item));
        }
        return out;
    };
}

} // namespace xe2
