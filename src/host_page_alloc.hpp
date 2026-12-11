// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host memory that goes back to the kernel the moment it is freed.
//
// glibc serves allocations from per-thread arenas and, once the dynamic mmap threshold has grown
// (up to 32 MiB), also serves multi-MiB blocks from them. Memory freed inside a non-main arena is
// only returned when it sits at the top of a heap, so a long-lived server that keeps allocating and
// evicting prefix-cache snapshots from several threads ends up holding many GiB of free-but-resident
// arena pages (observed: 156 x 64 MiB arena heaps, ~7 GiB released by a single malloc_trim(0)).
//
// Q4PageAllocator maps every allocation with mmap and unmaps it on free, so the RSS of the prefix
// cache tracks its accounted bytes. It also default-initialises elements on resize: fresh anonymous
// pages are already zero, and the callers overwrite the whole buffer anyway.
//
// q4_release_free_heap() asks glibc to hand back the free pages of every arena (malloc_trim), for the
// buffers that still come from malloc. XE_NO_MALLOC_TRIM=1 turns it off.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <utility>
#include <sys/mman.h>
#include <vector>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace xe2 {

template <class T>
struct Q4PageAllocator {
    using value_type = T;

    Q4PageAllocator() noexcept = default;
    template <class U>
    Q4PageAllocator(const Q4PageAllocator<U>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) throw std::bad_array_new_length();
        void* p = ::mmap(nullptr, n * sizeof(T), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        return static_cast<T*>(p);
    }

    void deallocate(T* p, std::size_t n) noexcept {
        if (p != nullptr && n != 0) ::munmap(p, n * sizeof(T));
    }

    // Default-initialise instead of value-initialise: mmap pages are zero already.
    template <class U>
    void construct(U* p) noexcept(noexcept(::new (static_cast<void*>(p)) U)) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }

    template <class U>
    bool operator==(const Q4PageAllocator<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const Q4PageAllocator<U>&) const noexcept { return false; }
};

// Byte buffer whose pages are unmapped when it is destroyed.
using Q4PageBytes = std::vector<uint8_t, Q4PageAllocator<uint8_t>>;

inline void q4_release_free_heap() {
#if defined(__GLIBC__)
    static const bool disabled = (std::getenv("XE_NO_MALLOC_TRIM") != nullptr);
    if (!disabled) ::malloc_trim(0);
#endif
}

} // namespace xe2
