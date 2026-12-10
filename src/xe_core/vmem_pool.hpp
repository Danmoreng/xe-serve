// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: 64 KiB physical-page pool and refcounted page tables (control plane only).
//
// Silicon receipt DEC-029 (Battlemage, 2026-12-10): 64 KiB / 1 MiB / 2 MiB virtual-memory
// granularities all work, but a physical page mapped at two virtual addresses (zeVirtualMemMap
// double-mapping) returns success from the API and then loses the device
// (ZE_RESULT_ERROR_DEVICE_LOST) on kernel access. So sharing here is never VA aliasing:
//   * A physical page is mapped at most once (XePagePool::mark_mapped() refuses a second map).
//   * Sessions share pages through page-table entries with a refcount; kernels reach pages through
//     the page table, not through a second VA.
//   * A write to a shared page goes through XePageTable::prepare_write(): acquire a fresh page,
//     copy explicitly (the caller's copy hook, a d2d/BCS copy on device), then drop the old reference.
//
// This header only does bookkeeping; it never calls Level Zero. Storage is allocated once at
// construction / fork (cold path); acquire/retain/release/prepare_write do not allocate.
// The existing 2 MiB L0Runtime::VmemRange path (vmem_init/vmem_ensure_mapped) is untouched.

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace xe2::core {

inline constexpr size_t kXePageBytes = size_t{64} << 10;     // DEC-029 physical granularity
inline constexpr size_t kXeLegacyChunkBytes = size_t{2} << 20;  // L0Runtime vmem chunk (main.cpp kChunk)
static_assert(kXeLegacyChunkBytes % kXePageBytes == 0, "legacy 2 MiB chunks must split into 64 KiB pages");

constexpr size_t xe_pages_for_bytes(size_t bytes) { return (bytes + kXePageBytes - 1) / kXePageBytes; }

using XePageId = uint32_t;
inline constexpr XePageId kXeNoPage = UINT32_MAX;

enum class XePageOwner : uint8_t { Free, Kv, MoeSlab, CowShared, Staging, Foreign };

struct XePhysicalPage {
    XePageOwner owner = XePageOwner::Free;
    bool mapped = false;   // has its single VA mapping (DEC-029: never two)
    uint32_t refcount = 0; // page-table references
};
static_assert(std::is_trivially_copyable_v<XePhysicalPage>);
static_assert(sizeof(XePhysicalPage) <= 8);

struct XePagePoolStats {
    size_t pages = 0, free = 0, shared = 0;
    uint64_t cow_copies = 0, refused = 0;
};

class XePagePool {
    std::vector<XePhysicalPage> pages_;
    std::vector<XePageId> free_;  // LIFO free list
    uint64_t cow_copies_ = 0, refused_ = 0;

    friend class XePageTable;

public:
    explicit XePagePool(size_t n_pages) : pages_(n_pages) {
        free_.reserve(n_pages);
        for (size_t i = n_pages; i-- > 0;) free_.push_back(static_cast<XePageId>(i));
    }

    size_t page_count() const noexcept { return pages_.size(); }
    size_t free_count() const noexcept { return free_.size(); }
    const XePhysicalPage& page(XePageId id) const { return pages_.at(id); }
    bool valid(XePageId id) const noexcept { return id < pages_.size() && pages_[id].refcount > 0; }

    // Fail closed on exhaustion: returns kXeNoPage, never overcommits.
    XePageId acquire(XePageOwner owner) noexcept {
        if (free_.empty() || owner == XePageOwner::Free) {
            ++refused_;
            return kXeNoPage;
        }
        const XePageId id = free_.back();
        free_.pop_back();
        pages_[id] = XePhysicalPage{owner, false, 1};
        return id;
    }

    bool retain(XePageId id) noexcept {
        if (!valid(id) || pages_[id].refcount == UINT32_MAX) return false;
        ++pages_[id].refcount;
        return true;
    }

    // Drops one reference. Returns true when the page went back to the free list. Releasing a free
    // or unknown page returns false and changes nothing (no underflow, no double free).
    bool release(XePageId id) noexcept {
        if (!valid(id)) return false;
        if (--pages_[id].refcount > 0) return false;
        pages_[id] = XePhysicalPage{};
        free_.push_back(id);
        return true;
    }

    // Records the page's one VA mapping. A second mapping of the same physical page is the
    // DEC-029 double-map and is refused.
    bool mark_mapped(XePageId id) noexcept {
        if (!valid(id) || pages_[id].mapped) return false;
        pages_[id].mapped = true;
        return true;
    }

    XePagePoolStats stats() const noexcept {
        XePagePoolStats s{pages_.size(), free_.size(), 0, cow_copies_, refused_};
        for (const XePhysicalPage& p : pages_) s.shared += p.refcount > 1;
        return s;
    }
};

enum class XeCowStatus : uint8_t { Exclusive, Copied, OutOfPages, BadIndex };

// A logical page table: entry i holds the physical page backing logical page i.
class XePageTable {
    std::vector<XePageId> entries_;

public:
    XePageTable() = default;
    size_t size() const noexcept { return entries_.size(); }
    XePageId at(size_t i) const { return entries_.at(i); }
    const std::vector<XePageId>& entries() const noexcept { return entries_; }

    // Appends a fresh exclusive page. False (and no change) when the pool is exhausted.
    bool grow(XePagePool& pool, XePageOwner owner) {
        const XePageId id = pool.acquire(owner);
        if (id == kXeNoPage) return false;
        entries_.push_back(id);
        return true;
    }

    // Copy-on-write fork: the child references the same physical pages (refcount + 1 each).
    // No VA is mapped twice; no byte is copied until a write.
    XePageTable fork(XePagePool& pool) const {
        XePageTable child;
        child.entries_ = entries_;
        for (XePageId id : child.entries_) {
            if (!pool.retain(id)) {  // corrupt table: undo and return an empty child
                for (XePageId undo : child.entries_) {
                    if (undo == id) break;
                    pool.release(undo);
                }
                child.entries_.clear();
                break;
            }
        }
        return child;
    }

    // Makes logical page i exclusive before a write. copy(src, dst) performs the explicit page copy.
    template <class CopyPage>
    XeCowStatus prepare_write(XePagePool& pool, size_t i, CopyPage&& copy) {
        if (i >= entries_.size() || !pool.valid(entries_[i])) return XeCowStatus::BadIndex;
        const XePageId old = entries_[i];
        if (pool.pages_[old].refcount == 1) return XeCowStatus::Exclusive;
        const XePageId fresh = pool.acquire(pool.pages_[old].owner);
        if (fresh == kXeNoPage) return XeCowStatus::OutOfPages;
        copy(old, fresh);
        pool.release(old);
        entries_[i] = fresh;
        ++pool.cow_copies_;
        return XeCowStatus::Copied;
    }

    // Returns every reference to the pool. Idempotent: a second call is a no-op.
    void release_all(XePagePool& pool) noexcept {
        for (XePageId id : entries_) pool.release(id);
        entries_.clear();
    }
};

}  // namespace xe2::core
