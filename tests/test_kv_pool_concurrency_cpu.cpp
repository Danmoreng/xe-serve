// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unified KV-pool concurrency test. Level Zero is fault-injected below;
// no GPU or driver is required.
#include "../src/l0_runtime.hpp"
#include "../src/host_pin_budget.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
constexpr ze_result_t ok = ZE_RESULT_SUCCESS;
std::atomic<uintptr_t> next_handle{0x1000};
std::atomic<uintptr_t> next_va{0x4000000000ULL};

uintptr_t fresh_handle() {
    return next_handle.fetch_add(0x10, std::memory_order_relaxed);
}

// Driver fault injection. A countdown of N lets N calls through and fails the next one once;
// -1 means never fail.
std::atomic<int> fail_create_in{-1};
std::atomic<int> fail_map_in{-1};
std::atomic<int> fail_unmap_in{-1};
std::atomic<int> fail_sync_in{-1};
std::atomic<int> fail_host_alloc_in{-1};
std::atomic<int> fail_import_in{-1};
std::atomic<int> sync_calls{0};
std::atomic<int> phys_create_calls{0};
std::atomic<int> phys_destroy_calls{0};
std::atomic<int> map_calls{0};
std::atomic<int> multi_map_calls{0};
std::atomic<int> host_alloc_calls{0};
std::atomic<int> host_free_calls{0};
std::atomic<int> import_calls{0};
std::atomic<int> release_calls{0};
std::atomic<bool> reject_nonzero_offsets{true};

bool fault_now(std::atomic<int>& countdown) {
    int v = countdown.load(std::memory_order_relaxed);
    while (v >= 0) {
        if (countdown.compare_exchange_weak(v, v == 0 ? -1 : v - 1, std::memory_order_relaxed)) return v == 0;
    }
    return false;
}

// Every virtual mapping the mock currently has, keyed by base VA and valued in bytes. A second map overlapping
// VA space or reusing an already-mapped physical slice is a driver contract violation in this test.
constexpr size_t mock_chunk = 2ULL << 20;
struct ActivePhysicalMap {
    uintptr_t va;
    ze_physical_mem_handle_t pm;
    size_t offset;
    size_t bytes;
};
struct PhysicalObject {
    size_t bytes = 0;
    bool destroyed = false;
};
std::mutex va_mu;
std::map<uintptr_t, size_t> mapped_va;
std::map<uintptr_t, PhysicalObject> physical_objects;
std::vector<ActivePhysicalMap> active_physical_maps;
std::map<void*, char> mem_kinds;
std::atomic<int> bad_map_calls{0};
std::atomic<int> bad_unmap_calls{0};

size_t mapped_va_chunks() {
    std::lock_guard<std::mutex> lk(va_mu);
    size_t bytes = 0;
    for (const auto& r : mapped_va) bytes += r.second;
    return bytes / mock_chunk;
}

bool ranges_overlap(uintptr_t a0, size_t an, uintptr_t b0, size_t bn) {
    return a0 < b0 + bn && b0 < a0 + an;
}
}

ze_result_t zeInit(ze_init_flags_t) { return ok; }
ze_result_t zeDriverGet(uint32_t* n, ze_driver_handle_t* d) {
    *n = 1;
    if (d) *d = reinterpret_cast<ze_driver_handle_t>(1);
    return ok;
}
ze_result_t zeDeviceGet(ze_driver_handle_t, uint32_t* n, ze_device_handle_t* d) {
    *n = 2;
    if (d) for (uintptr_t i = 1; i <= 2; ++i) d[i - 1] = reinterpret_cast<ze_device_handle_t>(i);
    return ok;
}
ze_result_t zeDriverGetExtensionProperties(ze_driver_handle_t, uint32_t* n, ze_driver_extension_properties_t*) {
    *n = 0;
    return ok;
}
ze_result_t zeDeviceGetProperties(ze_device_handle_t, ze_device_properties_t* p) {
    std::memset(p, 0, sizeof(*p));
    p->type = ZE_DEVICE_TYPE_GPU;
    p->deviceId = 0xE220;
    p->maxMemAllocSize = 1ULL << 34;
    p->timerResolution = 1000000000ULL;
    p->kernelTimestampValidBits = 64;
    std::strncpy(p->name, "xe-serve-test-gpu", sizeof(p->name) - 1);
    auto* ip = static_cast<ze_device_ip_version_ext_t*>(p->pNext);
    if (ip && ip->stype == ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT) ip->ipVersion = (20u << 22) | (2u << 14);
    return ok;
}
ze_result_t zeDeviceGetMemoryProperties(ze_device_handle_t, uint32_t* n, ze_device_memory_properties_t* p) {
    if (!p) {
        *n = 1;
        return ok;
    }
    if (*n < 1) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    *n = 1;
    p[0].totalSize = 1ULL << 34;
    return ok;
}
ze_result_t zeDeviceGetCommandQueueGroupProperties(ze_device_handle_t, uint32_t* n, ze_command_queue_group_properties_t* p) {
    if (!p) {
        *n = 1;
        return ok;
    }
    if (*n < 1) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    *n = 1;
    p[0].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
    return ok;
}
ze_result_t zeContextCreate(ze_driver_handle_t, const ze_context_desc_t*, ze_context_handle_t* ctx) {
    *ctx = reinterpret_cast<ze_context_handle_t>(fresh_handle());
    return ok;
}
static bool fail_destroy = false;
ze_result_t zeContextDestroy(ze_context_handle_t) { return fail_destroy ? ZE_RESULT_ERROR_DEVICE_LOST : ok; }
ze_result_t zeCommandListCreateImmediate(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
                                        ze_command_list_handle_t* cl) {
    *cl = reinterpret_cast<ze_command_list_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zeCommandQueueCreate(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
                                 ze_command_queue_handle_t* q) {
    *q = reinterpret_cast<ze_command_queue_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zeCommandListHostSynchronize(ze_command_list_handle_t, uint64_t) {
    sync_calls.fetch_add(1, std::memory_order_relaxed);
    return fault_now(fail_sync_in) ? ZE_RESULT_ERROR_DEVICE_LOST : ok;
}
ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t, uint64_t) { return ok; }
ze_result_t zeFenceCreate(ze_command_queue_handle_t, const ze_fence_desc_t*, ze_fence_handle_t* f) {
    *f = reinterpret_cast<ze_fence_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zeFenceDestroy(ze_fence_handle_t) { return ok; }
ze_result_t zeFenceReset(ze_fence_handle_t) { return ok; }
ze_result_t zeFenceQueryStatus(ze_fence_handle_t) { return ok; }
ze_result_t zeFenceHostSynchronize(ze_fence_handle_t, uint64_t) { return ok; }
ze_result_t zeCommandListDestroy(ze_command_list_handle_t) { return ok; }
ze_result_t zeCommandQueueDestroy(ze_command_queue_handle_t) { return ok; }
ze_result_t zeKernelDestroy(ze_kernel_handle_t) { return ok; }
ze_result_t zeModuleDestroy(ze_module_handle_t) { return ok; }
ze_result_t zeMemAllocHost(ze_context_handle_t, const ze_host_mem_alloc_desc_t*, size_t size, size_t alignment, void** out) {
    host_alloc_calls.fetch_add(1, std::memory_order_relaxed);
    if (fault_now(fail_host_alloc_in)) return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
    const size_t align = std::max(alignment, sizeof(void*));
    if (::posix_memalign(out, align, std::max<size_t>(size, 1)) != 0) return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
    std::lock_guard<std::mutex> lk(va_mu);
    mem_kinds.emplace(*out, 'h');
    return ok;
}
ze_result_t zeMemAllocDevice(ze_context_handle_t, const ze_device_mem_alloc_desc_t*, size_t size, size_t alignment,
                             ze_device_handle_t, void** out) {
    const size_t align = std::max(alignment, sizeof(void*));
    if (::posix_memalign(out, align, std::max<size_t>(size, 1)) != 0) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    std::lock_guard<std::mutex> lk(va_mu);
    mem_kinds.emplace(*out, 'd');
    return ok;
}
ze_result_t zeMemFree(ze_context_handle_t, void* ptr) {
    if (!ptr) return ok;
    char kind = 0;
    {
        std::lock_guard<std::mutex> lk(va_mu);
        auto it = mem_kinds.find(ptr);
        if (it != mem_kinds.end()) {
            kind = it->second;
            mem_kinds.erase(it);
        }
    }
    if (kind == 'h') host_free_calls.fetch_add(1, std::memory_order_relaxed);
    std::free(ptr);
    return ok;
}
ze_result_t mock_import_external_pointer(ze_driver_handle_t, void*, size_t) {
    import_calls.fetch_add(1, std::memory_order_relaxed);
    return fault_now(fail_import_in) ? ZE_RESULT_ERROR_INVALID_ARGUMENT : ok;
}
ze_result_t mock_release_external_pointer(ze_driver_handle_t, void*) {
    release_calls.fetch_add(1, std::memory_order_relaxed);
    return ok;
}
ze_result_t zeDriverGetExtensionFunctionAddress(ze_driver_handle_t, const char* name, void** fn) {
    if (std::strcmp(name, "zexDriverImportExternalPointer") == 0) {
        *fn = reinterpret_cast<void*>(&mock_import_external_pointer);
        return ok;
    }
    if (std::strcmp(name, "zexDriverReleaseImportedPointer") == 0) {
        *fn = reinterpret_cast<void*>(&mock_release_external_pointer);
        return ok;
    }
    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
}
ze_result_t zeEventPoolCreate(ze_context_handle_t, const ze_event_pool_desc_t*, uint32_t,
                              ze_device_handle_t*, ze_event_pool_handle_t* pool) {
    *pool = reinterpret_cast<ze_event_pool_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zeEventPoolDestroy(ze_event_pool_handle_t) { return ok; }
ze_result_t zeEventCreate(ze_event_pool_handle_t, const ze_event_desc_t*, ze_event_handle_t* ev) {
    *ev = reinterpret_cast<ze_event_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zeEventDestroy(ze_event_handle_t) { return ok; }
ze_result_t zeEventHostSynchronize(ze_event_handle_t, uint64_t) { return ok; }
ze_result_t zeEventHostReset(ze_event_handle_t) { return ok; }
ze_result_t zeEventQueryKernelTimestamp(ze_event_handle_t, ze_kernel_timestamp_result_t* out) {
    *out = {};
    return ok;
}
ze_result_t zeVirtualMemQueryPageSize(ze_context_handle_t, ze_device_handle_t, size_t size, size_t* pagesize) {
    *pagesize = size;
    return ok;
}
ze_result_t zeVirtualMemReserve(ze_context_handle_t, const void*, size_t size, void** out) {
    *out = reinterpret_cast<void*>(next_va.fetch_add((size + 0xfff) & ~uintptr_t(0xfff), std::memory_order_relaxed));
    return ok;
}
ze_result_t zeVirtualMemFree(ze_context_handle_t, const void*, size_t) { return ok; }
ze_result_t zePhysicalMemCreate(ze_context_handle_t, ze_device_handle_t, ze_physical_mem_desc_t* desc,
                                ze_physical_mem_handle_t* pm) {
    phys_create_calls.fetch_add(1, std::memory_order_relaxed);
    if (fault_now(fail_create_in)) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    const uintptr_t h = fresh_handle();
    *pm = reinterpret_cast<ze_physical_mem_handle_t>(h);
    std::lock_guard<std::mutex> lk(va_mu);
    physical_objects[h] = PhysicalObject{desc ? desc->size : 0, false};
    return ok;
}
ze_result_t zePhysicalMemDestroy(ze_context_handle_t, ze_physical_mem_handle_t pm) {
    phys_destroy_calls.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(va_mu);
    const uintptr_t h = reinterpret_cast<uintptr_t>(pm);
    auto it = physical_objects.find(h);
    if (it == physical_objects.end() || it->second.destroyed) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    for (const auto& active : active_physical_maps) {
        if (active.pm == pm) {
            bad_unmap_calls.fetch_add(1, std::memory_order_relaxed);
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
    }
    it->second.destroyed = true;
    physical_objects.erase(it);
    return ok;
}
ze_result_t zeVirtualMemMap(ze_context_handle_t, const void* va, size_t bytes, ze_physical_mem_handle_t pm, size_t offset,
                            ze_memory_access_attribute_t) {
    if (fault_now(fail_map_in)) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    if (offset != 0 && reject_nonzero_offsets.load(std::memory_order_relaxed)) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    map_calls.fetch_add(1, std::memory_order_relaxed);
    if (bytes > mock_chunk) multi_map_calls.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(va_mu);
    const uintptr_t v = reinterpret_cast<uintptr_t>(va);
    const uintptr_t h = reinterpret_cast<uintptr_t>(pm);
    auto phys = physical_objects.find(h);
    if (phys == physical_objects.end() || offset + bytes > phys->second.bytes) {
        bad_map_calls.fetch_add(1, std::memory_order_relaxed);
        return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    }
    for (const auto& r : mapped_va) {
        if (ranges_overlap(v, bytes, r.first, r.second)) {
            bad_map_calls.fetch_add(1, std::memory_order_relaxed);
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
    }
    for (const auto& active : active_physical_maps) {
        if (active.pm == pm && ranges_overlap(offset, bytes, active.offset, active.bytes)) {
            bad_map_calls.fetch_add(1, std::memory_order_relaxed);
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
    }
    mapped_va[v] = bytes;
    active_physical_maps.push_back({v, pm, offset, bytes});
    return ok;
}
ze_result_t zeVirtualMemUnmap(ze_context_handle_t, const void* va, size_t bytes) {
    if (fault_now(fail_unmap_in)) return ZE_RESULT_ERROR_DEVICE_LOST;
    std::lock_guard<std::mutex> lk(va_mu);
    const uintptr_t v = reinterpret_cast<uintptr_t>(va);
    auto it = mapped_va.find(v);
    bool suffix = false;
    if (it == mapped_va.end() || it->second != bytes) {
        for (auto scan = mapped_va.begin(); scan != mapped_va.end(); ++scan) {
            const uintptr_t end = scan->first + scan->second;
            if (v > scan->first && v + bytes == end) {
                it = scan;
                suffix = true;
                break;
            }
        }
    }
    if (it == mapped_va.end() || (!suffix && it->second != bytes) || (suffix && (v <= it->first || v + bytes != it->first + it->second))) {
        bad_unmap_calls.fetch_add(1, std::memory_order_relaxed);
        return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    }
    bool physical_updated = false;
    for (auto active = active_physical_maps.begin(); active != active_physical_maps.end(); ++active) {
        if (active->va == it->first) {
            if (suffix) {
                active->bytes = v - it->first;
            } else {
                active_physical_maps.erase(active);
            }
            physical_updated = true;
            break;
        }
    }
    if (!physical_updated) {
        bad_unmap_calls.fetch_add(1, std::memory_order_relaxed);
        return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    }
    if (suffix) {
        it->second = v - it->first;
    } else {
        mapped_va.erase(it);
    }
    return ok;
}

static void test_concurrent_vmem() {
    unsetenv("XE_SERVE_TS_PROFILE");
    std::vector<std::unique_ptr<xe2::L0Runtime>> runtimes;
    runtimes.push_back(std::make_unique<xe2::L0Runtime>(0));
    runtimes.push_back(std::make_unique<xe2::L0Runtime>(1));
    constexpr size_t chunk = 2ULL << 20;
    constexpr size_t range_chunks = 8;
    constexpr int ranges_per_rank = 6;
    for (auto& rt : runtimes) {
        assert(rt->vmem_init(24 * chunk));
        assert(rt->vmem_chunk_bytes() == chunk);
    }

    std::vector<std::vector<int>> ranges(runtimes.size());
    for (size_t r = 0; r < runtimes.size(); ++r) {
        for (int i = 0; i < ranges_per_rank; ++i) {
            ranges[r].push_back(runtimes[r]->vmem_reserve(range_chunks * chunk, nullptr));
        }
    }

    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    for (int tid = 0; tid < 8; ++tid) {
        workers.emplace_back([&, tid] {
            try {
                for (int iter = 0; iter < 300; ++iter) {
                    const size_t ri = (size_t)((tid + iter) & 1);
                    auto& rt = *runtimes[ri];
                    const int range = ranges[ri][(size_t)((tid * 3 + iter) % ranges_per_rank)];
                    const size_t chunks = (size_t)((iter + tid) % range_chunks) + 1;
                    (void)rt.vmem_ensure_mapped(range, chunks * chunk);
                    (void)rt.vmem_available_chunks();
                    (void)rt.vmem_mapped_chunks();
                    (void)rt.vmem_range_mapped_chunks(range);
                    if ((iter % 5) == 0) {
                        const int victim = ranges[ri][(size_t)((tid + iter + 2) % ranges_per_rank)];
                        (void)rt.vmem_unmap_all(victim);
                    }
                    if ((iter % 17) == 0) (void)rt.vmem_set_max_chunks(20 + (size_t)(iter % 4));
                }
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : workers) th.join();
    assert(!failed.load(std::memory_order_relaxed));

    for (size_t ri = 0; ri < runtimes.size(); ++ri) {
        auto& rt = *runtimes[ri];
        std::vector<int> owners(rt.vmem_physical_chunks(), 0);
        size_t mapped_total = 0;
        for (int rid : ranges[ri]) {
            const auto& range = rt.vmem_ranges_[(size_t)rid];
            for (size_t c = 0; c < range.mapped_chunks; ++c) {
                const int phys = range.chunk_ids[c];
                assert(phys >= 0 && (size_t)phys < owners.size());
                assert(owners[(size_t)phys]++ == 0);
                ++mapped_total;
            }
        }
        assert(mapped_total == rt.vmem_mapped_chunks());
        assert(rt.vmem_physical_chunks() >= rt.vmem_mapped_chunks());
        assert(rt.vmem_physical_chunks() <= rt.vmem_max_chunks());
    }
}

// Book-keeping must describe the device exactly: every mapped chunk owns one distinct physical page,
// unmapped chunks own none, free pages are unowned, and the mock driver sees the same number of mapped
// virtual pages as the runtime counts.
static size_t check_pool_books(xe2::L0Runtime& rt, const std::vector<int>& ranges) {
    std::vector<int> owners(rt.vmem_physical_chunks(), 0);
    size_t mapped_total = 0;
    for (int rid : ranges) {
        const auto& range = rt.vmem_ranges_[(size_t)rid];
        for (size_t c = 0; c < range.chunk_ids.size(); ++c) {
            if (c < range.mapped_chunks) {
                const int phys = range.chunk_ids[c];
                assert(phys >= 0 && (size_t)phys < owners.size());
                assert(owners[(size_t)phys]++ == 0);
                ++mapped_total;
            } else {
                assert(range.chunk_ids[c] == -1);
            }
        }
    }
    for (int phys : rt.vmem_free_chunks_) assert(owners[(size_t)phys]++ == 0);
    assert(mapped_total == rt.vmem_mapped_chunks());
    assert(rt.vmem_free_chunks_.size() + mapped_total == rt.vmem_physical_chunks());
    assert(mapped_va_chunks() == mapped_total);
    assert(bad_map_calls.load() == 0 && bad_unmap_calls.load() == 0);
    return mapped_total;
}

struct PoolFixture {
    static constexpr size_t chunk = 2ULL << 20;
    std::unique_ptr<xe2::L0Runtime> rt;
    std::vector<int> ranges;
    PoolFixture(size_t pool_chunks, int n_ranges, size_t range_chunks) : rt(std::make_unique<xe2::L0Runtime>(0)) {
        assert(rt->vmem_init(pool_chunks * chunk));
        for (int i = 0; i < n_ranges; ++i) ranges.push_back(rt->vmem_reserve(range_chunks * chunk, nullptr));
    }
    size_t mapped(int i) const { return rt->vmem_range_mapped_chunks(ranges[(size_t)i]); }
    xe2::L0Runtime::VmemGrow grow(int i, size_t chunks) const { return {ranges[(size_t)i], chunks * chunk}; }
};

// A slot grows K, V, scale and index ranges together. A driver refusal on page N must leave every range as
// it was; before, the pages mapped for the earlier ranges stayed mapped but unaccounted.
static void test_grow_is_all_or_nothing() {
    PoolFixture f(24, 3, 8);
    const auto first = f.grow(0, 2);
    assert(f.rt->vmem_ensure_mapped_all({&first, 1}));
    assert(check_pool_books(*f.rt, f.ranges) == 2);
    const size_t avail = f.rt->vmem_available_chunks();

    // Map fault: A grows 3 pages, then B's first page is refused.
    const xe2::L0Runtime::VmemGrow req[] = {f.grow(0, 5), f.grow(1, 3), f.grow(2, 3)};
    fail_map_in = 3;
    assert(!f.rt->vmem_ensure_mapped_all(req));
    assert(f.rt->vmem_last_failure().find("zeVirtualMemMap") != std::string::npos);
    assert(f.rt->vmem_last_failure().find("0x") != std::string::npos);
    fail_map_in = -1;
    assert(f.mapped(0) == 2 && f.mapped(1) == 0 && f.mapped(2) == 0);
    assert(check_pool_books(*f.rt, f.ranges) == 2);
    assert(f.rt->vmem_available_chunks() == avail);

    // Physical-page fault on the 3rd new page.
    fail_create_in = 2;
    assert(!f.rt->vmem_ensure_mapped_all(req));
    assert(f.rt->vmem_last_failure().find("zePhysicalMemCreate") != std::string::npos);
    assert(f.rt->vmem_last_failure().find("0x") != std::string::npos);
    fail_create_in = -1;
    assert(f.mapped(0) == 2 && f.mapped(1) == 0 && f.mapped(2) == 0);
    assert(check_pool_books(*f.rt, f.ranges) == 2);
    assert(f.rt->vmem_available_chunks() == avail);

    // The same request succeeds once the driver recovers.
    assert(f.rt->vmem_ensure_mapped_all(req));
    assert(f.mapped(0) == 5 && f.mapped(1) == 3 && f.mapped(2) == 3);
    assert(check_pool_books(*f.rt, f.ranges) == 11);
}

// A request the pool cannot hold maps nothing and touches no page.
static void test_short_pool_maps_nothing() {
    PoolFixture f(8, 3, 8);
    const xe2::L0Runtime::VmemGrow req[] = {f.grow(0, 4), f.grow(1, 4), f.grow(2, 1)};
    assert(!f.rt->vmem_ensure_mapped_all(req));
    assert(f.rt->vmem_last_failure().empty());
    assert(f.mapped(0) == 0 && f.mapped(1) == 0 && f.mapped(2) == 0);
    assert(f.rt->vmem_physical_chunks() == 0);
    assert(check_pool_books(*f.rt, f.ranges) == 0);
    const xe2::L0Runtime::VmemGrow fits[] = {f.grow(0, 4), f.grow(1, 4)};
    assert(f.rt->vmem_ensure_mapped_all(fits));
    assert(check_pool_books(*f.rt, f.ranges) == 8);
}

// A refused unmap throws, and the book-keeping still matches the device: the pages already returned stay
// returned and the rest stay owned, so a retry unmaps each page exactly once. Before, the range kept its old
// mapped count and the retry unmapped pages that were already gone.
static void test_unmap_refusal_keeps_books() {
    PoolFixture f(16, 2, 8);
    const auto six = f.grow(0, 6);
    assert(f.rt->vmem_ensure_mapped_all({&six, 1}));
    fail_unmap_in = 2;
    bool threw = false;
    try {
        (void)f.rt->vmem_unmap_all(f.ranges[0]);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    fail_unmap_in = -1;
    assert(threw);
    assert(f.mapped(0) == 4);
    assert(check_pool_books(*f.rt, f.ranges) == 4);
    assert(f.rt->vmem_unmap_all(f.ranges[0]) == 4);
    assert(f.mapped(0) == 0);
    assert(check_pool_books(*f.rt, f.ranges) == 0);
    assert(f.rt->vmem_available_chunks() == 16);
}

// The rollback itself can be refused. The failed grow still reports false and the books stay exact.
static void test_rollback_refusal_keeps_books() {
    PoolFixture f(16, 2, 8);
    const xe2::L0Runtime::VmemGrow req[] = {f.grow(0, 3), f.grow(1, 3)};
    fail_map_in = 3; // A takes 3 pages, B's first page is refused
    fail_unmap_in = 0; // and the rollback's first unmap is refused too
    assert(!f.rt->vmem_ensure_mapped_all(req));
    fail_map_in = -1;
    fail_unmap_in = -1;
    assert(f.mapped(1) == 0);
    const size_t left = check_pool_books(*f.rt, f.ranges);
    assert(left == f.mapped(0) && left > 0);
    assert(f.rt->vmem_unmap_all(f.ranges[0]) == left);
    assert(check_pool_books(*f.rt, f.ranges) == 0);
}

// Multi-chunk backing objects map contiguous logical slices in as few driver calls as possible, trim exact
// suffixes, reuse them, roll back a real map refusal, and destroy every backing object exactly once.
static void test_vmem_slab_pool_success() {
    constexpr size_t chunk = 2ULL << 20;
    reject_nonzero_offsets.store(false, std::memory_order_relaxed);
    // Default must keep 1:1 whole-handle (offset == 0) physical objects for Intel NEO unmap safety,
    // and honor XE_VMEM_CHUNK_MB widening for low-VMA hosts (#139).
    {
        xe2::L0Runtime rt_default(0);
        assert(rt_default.vmem_init(64 * chunk));
        assert(rt_default.vmem_slab_chunks_ == 1);
        assert(rt_default.vmem_chunk_bytes() == chunk);
    }
    {
        setenv("XE_VMEM_CHUNK_MB", "8", 1);
        xe2::L0Runtime rt_wide(0);
        assert(rt_wide.vmem_init(64 * chunk));
        assert(rt_wide.vmem_slab_chunks_ == 1);
        assert(rt_wide.vmem_chunk_bytes() == (8ULL << 20));
        unsetenv("XE_VMEM_CHUNK_MB");
    }
    setenv("XE_VMEM_MULTI_SLICE_SLAB", "1", 1);
    phys_create_calls.store(0, std::memory_order_relaxed);
    phys_destroy_calls.store(0, std::memory_order_relaxed);
    {
        xe2::L0Runtime rt(0);
        assert(rt.vmem_init(64 * chunk));
        assert(rt.vmem_slab_chunks_ == 16);
        phys_create_calls.store(0, std::memory_order_relaxed); // the two-slice probe is already balanced
        phys_destroy_calls.store(0, std::memory_order_relaxed);
        map_calls.store(0, std::memory_order_relaxed);
        multi_map_calls.store(0, std::memory_order_relaxed);

        std::vector<int> ranges;
        for (int i = 0; i < 4; ++i) ranges.push_back(rt.vmem_reserve(20 * chunk, nullptr));
        const xe2::L0Runtime::VmemGrow req[] = {
            {ranges[0], 10 * chunk}, {ranges[1], 20 * chunk}, {ranges[2], 18 * chunk}, {ranges[3], 16 * chunk}
        };
        assert(rt.vmem_ensure_mapped_all(req));
        assert(rt.vmem_mapped_chunks() == 64);
        assert(rt.vmem_physical_chunks() == 64);
        assert(rt.vmem_physical_bytes() == 64 * chunk);
        assert(phys_create_calls.load() == 4);
        assert(map_calls.load() == 6);
        assert(multi_map_calls.load() == 6);
        assert(check_pool_books(rt, ranges) == 64);

        assert(rt.vmem_trim(ranges[3], 10) == 6);
        assert(rt.vmem_range_mapped_chunks(ranges[3]) == 10);
        const auto refill = xe2::L0Runtime::VmemGrow{ranges[3], 16 * chunk};
        assert(rt.vmem_ensure_mapped_all({&refill, 1}));
        assert(rt.vmem_range_mapped_chunks(ranges[3]) == 16);
        assert(check_pool_books(rt, ranges) == 64);

        assert(rt.vmem_unmap_all(ranges[2]) == 18);
        assert(check_pool_books(rt, ranges) == 46);
        const xe2::L0Runtime::VmemGrow reuse[] = {{ranges[2], 8 * chunk}, {ranges[0], 12 * chunk}};
        fail_map_in = 1; // the first reused contiguous run maps, the second range is refused and rolls it back
        assert(!rt.vmem_ensure_mapped_all(reuse));
        fail_map_in = -1;
        assert(rt.vmem_range_mapped_chunks(ranges[2]) == 0);
        assert(rt.vmem_range_mapped_chunks(ranges[0]) == 10);
        assert(check_pool_books(rt, ranges) == 46);
        assert(rt.vmem_ensure_mapped_all(reuse));
        assert(rt.vmem_range_mapped_chunks(ranges[2]) == 8);
        assert(rt.vmem_range_mapped_chunks(ranges[0]) == 12);
        assert(check_pool_books(rt, ranges) == 56);
    }
    assert(phys_create_calls.load() == 4);
    assert(phys_destroy_calls.load() == 4);
    assert(mapped_va_chunks() == 0);
    {
        std::lock_guard<std::mutex> lk(va_mu);
        assert(physical_objects.empty());
        assert(active_physical_maps.empty());
    }
    unsetenv("XE_VMEM_MULTI_SLICE_SLAB");
    reject_nonzero_offsets.store(true, std::memory_order_relaxed);
}

// Host/device allocation tables retain their own exact sizes, imported host allocations retain their rounded
// size, and a driver refusal repays the provisional pin reservation.
static void test_allocation_lifecycle() {
    xe2::L0Runtime rt(0);
    auto& budget = xe2::HostPinBudget::process();
    const uint64_t pin0 = budget.used();

    fail_host_alloc_in = 0;
    bool threw = false;
    try {
        (void)rt.alloc_host(1ULL << 20);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    fail_host_alloc_in = -1;
    assert(threw);
    assert(budget.used() == pin0);

    void* host = rt.alloc_host(4096);
    void* cached = rt.alloc_host_cached(8192);
    void* wc = rt.alloc_host_wc(16384);
    assert(rt.host_allocs_.find(host) != rt.host_allocs_.end() && rt.host_allocs_.find(host)->second == 4096);
    assert(rt.host_allocs_.find(cached) != rt.host_allocs_.end() && rt.host_allocs_.find(cached)->second == 8192);
    assert(rt.host_allocs_.find(wc) != rt.host_allocs_.end() && rt.host_allocs_.find(wc)->second == 16384);
    assert(budget.used() == pin0 + 4096 + 8192 + 16384);
    rt.free_host(cached);
    assert(budget.used() == pin0 + 4096 + 16384);

    const uint64_t dev0 = rt.alloc_device_bytes_.load();
    void* dev = rt.alloc_device(12345);
    assert(rt.device_allocs_.find(dev) != rt.device_allocs_.end() && rt.device_allocs_.find(dev)->second == 12345);
    assert(rt.alloc_device_bytes_.load() == dev0 + 12345);
    rt.free_device(dev, 1); // the retained allocation size, not this stale argument, balances the counter
    assert(rt.alloc_device_bytes_.load() == dev0);

    fail_import_in = 0;
    assert(rt.alloc_imported_host(5000) == nullptr);
    fail_import_in = -1;
    assert(budget.used() == pin0 + 4096 + 16384);
    void* imported = rt.alloc_imported_host(5000);
    assert(imported != nullptr);
    assert(budget.used() == pin0 + 4096 + 16384 + 8192);
    rt.free_imported_host(imported, 1);
    assert(budget.used() == pin0 + 4096 + 16384);

    rt.free_host(host);
    rt.free_host(wc);
    assert(budget.used() == pin0);
    assert(rt.host_allocs_.empty());
    assert(rt.device_allocs_.empty());
    assert(rt.imported_host_allocs_.empty());

    // Destruction is an allocation owner too: retained import, host, and device allocations are released
    // exactly once even when the caller never invokes the explicit free methods.
    const int release_before_nested = release_calls.load(std::memory_order_relaxed);
    {
        xe2::L0Runtime nested(0);
        void* nested_host = nested.alloc_host(4096);
        void* nested_device = nested.alloc_device(8192);
        void* nested_import = nested.alloc_imported_host(5000);
        assert(nested_host != nullptr && nested_device != nullptr && nested_import != nullptr);
        assert(budget.used() == pin0 + 4096 + 8192);
    }
    assert(budget.used() == pin0);
    assert(release_calls.load(std::memory_order_relaxed) == release_before_nested + 1);
    {
        std::lock_guard<std::mutex> lk(va_mu);
        assert(mem_kinds.empty());
    }
}

// Snapshot capture and restore hand host buffers to asynchronous copies. When an exception unwinds past the
// owner of those buffers (host memory pressure, a driver error), the copies must be drained first or the
// device writes into freed heap.
static void test_dma_guard_drains_on_unwind(bool& released) {
    xe2::L0Runtime rt(0);
    rt.teardown_confirmed_ = &released;
    sync_calls = 0;
    { const xe2::L0Runtime::DmaUnwindGuard quiet(rt); }
    assert(sync_calls.load() == 0); // a normal exit leaves the sync to the caller

    try {
        const xe2::L0Runtime::DmaUnwindGuard guard(rt);
        throw std::runtime_error("bad_alloc stand-in");
    } catch (const std::runtime_error&) {
    }
    assert(sync_calls.load() == 1);
    assert(!rt.dma_fault_poisoned_);

    // A guard created while another exception is already in flight does not drain for that one.
    struct Outer {
        xe2::L0Runtime& rt;
        ~Outer() { const xe2::L0Runtime::DmaUnwindGuard inner(rt); }
    };
    try {
        const Outer outer{rt};
        throw std::runtime_error("outer");
    } catch (const std::runtime_error&) {
    }
    assert(sync_calls.load() == 1);

    // A list that cannot be drained is marked poisoned so teardown never frees memory the device still uses.
    fail_sync_in = 0;
    try {
        const xe2::L0Runtime::DmaUnwindGuard guard(rt);
        throw std::runtime_error("device lost");
    } catch (const std::runtime_error&) {
    }
    fail_sync_in = -1;
    assert(rt.dma_fault_poisoned_);
}

int main() {
    test_concurrent_vmem();
    std::puts("PASS: unified KV pool concurrent VMEM ownership invariants");
    test_grow_is_all_or_nothing();
    test_short_pool_maps_nothing();
    test_unmap_refusal_keeps_books();
    test_rollback_refusal_keeps_books();
    std::puts("PASS: unified KV pool grow is all-or-nothing and the books survive driver refusals");
    test_vmem_slab_pool_success();
    std::puts("PASS: unified KV pool slabs coalesce offsets, trim exactly, reuse pages, and balance backing objects");
    test_allocation_lifecycle();
    std::puts("PASS: host, device, and imported allocation lifecycles retain sizes and repay pin reservations");
    bool released = false;
    test_dma_guard_drains_on_unwind(released);
    assert(!released);
    { xe2::L0Runtime rt(0); rt.teardown_confirmed_ = &released; }
    assert(released);
    released = false;
    fail_destroy = true;
    { xe2::L0Runtime rt(0); rt.teardown_confirmed_ = &released; }
    assert(!released);
    fail_destroy = false;
    std::puts("PASS: DMA unwind guard drains copies when an exception leaves their owner");
    return 0;
}
