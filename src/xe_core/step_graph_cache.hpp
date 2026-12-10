// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: bounded LRU cache of recorded step graphs (Level-Zero command lists).
//
// For new and simple call sites (Gemma-4, Llama, Inkling-2). Qwen4's [slot][M][bucket][variant]
// tables keep direct array indexing; this cache does not replace them.
//
// Contract:
//   * Keys carry shape/control-plane facts only (M, rows, depth bucket, layout mode). Data-plane
//     facts (MoE slot ids, token ids, adapter identity) must never enter a key.
//   * Capacity is a compile-time bound. A full cache whose every entry is still in flight on the
//     GPU refuses to record (Status::Full) instead of growing or evicting a live graph.
//   * Each entry remembers the submission sequence number of its last replay. An entry is evictable
//     only once retire_through(seq) has covered that number.
//   * No virtual dispatch, no heap allocation, no exceptions.

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

struct _ze_command_list_handle_t;  // ze_api.h: typedef struct _ze_command_list_handle_t* ze_command_list_handle_t

namespace xe2::core {

using XeGraphHandle = _ze_command_list_handle_t*;

template <class K>
concept XeGraphKeyContract =
    std::is_trivially_copyable_v<K> && std::equality_comparable<K> && (sizeof(K) <= 64) && (alignof(K) <= 8);

// FNV-1a over the key bytes. Padding bytes would hash garbage, so the key must have a unique
// object representation (no padding, no floats).
template <XeGraphKeyContract Key>
struct XeGraphKeyHash {
    static_assert(std::has_unique_object_representations_v<Key>,
                  "graph keys hashed by bytes must not contain padding or floating-point fields");
    uint64_t operator()(const Key& k) const noexcept {
        unsigned char b[sizeof(Key)];
        std::memcpy(b, &k, sizeof(Key));
        uint64_t h = 0xcbf29ce484222325ull;
        for (unsigned char c : b) h = (h ^ c) * 0x100000001b3ull;
        return h;
    }
};

enum class XeGraphCacheStatus : uint8_t { Hit, Recorded, Full, RecordFailed };

struct XeGraphCacheStats {
    uint64_t hits = 0, misses = 0, evictions = 0, refusals = 0;
};

template <XeGraphKeyContract Key, class Hash = XeGraphKeyHash<Key>, size_t Capacity = 64,
          class Graph = XeGraphHandle>
class StepGraphCache {
    static_assert(Capacity > 0 && Capacity <= 256, "linear-probe cache: keep Capacity small (<= 256)");
    static_assert(std::is_trivially_copyable_v<Graph>);

    struct Entry {
        Key key{};
        Graph graph{};
        uint64_t hash = 0;
        uint64_t last_use = 0;         // LRU clock
        uint64_t last_submission = 0;  // 0 = never submitted
        bool used = false;
    };

    std::array<Entry, Capacity> entries_{};
    size_t size_ = 0;
    uint64_t clock_ = 0;
    uint64_t last_seq_ = 0;     // highest submission noted
    uint64_t retired_seq_ = 0;  // every submission <= this has completed on the device
    XeGraphCacheStats stats_{};
    [[no_unique_address]] Hash hash_{};

    Entry* lookup(const Key& k, uint64_t h) noexcept {
        for (Entry& e : entries_)
            if (e.used && e.hash == h && e.key == k) return &e;
        return nullptr;
    }
    bool in_flight(const Entry& e) const noexcept { return e.last_submission > retired_seq_; }

public:
    struct Result {
        Graph graph{};
        XeGraphCacheStatus status = XeGraphCacheStatus::Full;
        bool ok() const noexcept {
            return status == XeGraphCacheStatus::Hit || status == XeGraphCacheStatus::Recorded;
        }
    };

    static constexpr size_t capacity() noexcept { return Capacity; }
    size_t size() const noexcept { return size_; }
    const XeGraphCacheStats& stats() const noexcept { return stats_; }
    uint64_t retired_seq() const noexcept { return retired_seq_; }

    // Returns the cached graph for `key`, recording it with record(key) -> Graph on a miss.
    // record returning a null/value-initialized Graph means recording failed: nothing is cached.
    // Evicting an entry calls release(Graph) first (destroy_recorded on a real runtime).
    template <class Record, class Release>
    Result get_or_record(const Key& key, Record&& record, Release&& release) {
        const uint64_t h = hash_(key);
        if (Entry* e = lookup(key, h)) {
            e->last_use = ++clock_;
            ++stats_.hits;
            return {e->graph, XeGraphCacheStatus::Hit};
        }
        Entry* slot = nullptr;
        if (size_ < Capacity) {
            for (Entry& e : entries_)
                if (!e.used) { slot = &e; break; }
        } else {
            for (Entry& e : entries_)
                if (!in_flight(e) && (!slot || e.last_use < slot->last_use)) slot = &e;
            if (!slot) {
                ++stats_.refusals;
                return {Graph{}, XeGraphCacheStatus::Full};
            }
        }
        ++stats_.misses;
        Graph g = record(key);
        if (g == Graph{}) return {Graph{}, XeGraphCacheStatus::RecordFailed};
        if (slot->used) {
            release(slot->graph);
            ++stats_.evictions;
            --size_;
        }
        *slot = Entry{key, g, h, ++clock_, 0, true};
        ++size_;
        return {g, XeGraphCacheStatus::Recorded};
    }

    // Marks `key`'s graph as submitted with queue sequence `seq`. Sequence numbers are monotone
    // (L0Runtime::submit_seq_); a regression or an unknown key returns false and changes nothing.
    bool note_submission(const Key& key, uint64_t seq) noexcept {
        if (seq == 0 || seq < last_seq_) return false;
        Entry* e = lookup(key, hash_(key));
        if (!e) return false;
        e->last_submission = seq;
        last_seq_ = seq;
        return true;
    }

    // The device finished every submission <= seq (L0Runtime::synced_seq_ after sync_queue()).
    void retire_through(uint64_t seq) noexcept {
        if (seq > retired_seq_) retired_seq_ = seq;
    }

    // Destroys every cached graph. Refuses (returns false, changes nothing) while any entry is
    // still in flight: a recorded list must not be destroyed under the GPU.
    template <class Release>
    bool clear(Release&& release) {
        for (const Entry& e : entries_)
            if (e.used && in_flight(e)) return false;
        for (Entry& e : entries_) {
            if (e.used) release(e.graph);
            e = Entry{};
        }
        size_ = 0;
        return true;
    }
};

}  // namespace xe2::core
