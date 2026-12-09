// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unified KV-pool concurrency test. Level Zero is fault-injected below;
// no GPU or driver is required.
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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
ze_result_t zeContextDestroy(ze_context_handle_t) { return ok; }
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
ze_result_t zeCommandListHostSynchronize(ze_command_list_handle_t, uint64_t) { return ok; }
ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t, uint64_t) { return ok; }
ze_result_t zeCommandListDestroy(ze_command_list_handle_t) { return ok; }
ze_result_t zeCommandQueueDestroy(ze_command_queue_handle_t) { return ok; }
ze_result_t zeKernelDestroy(ze_kernel_handle_t) { return ok; }
ze_result_t zeModuleDestroy(ze_module_handle_t) { return ok; }
ze_result_t zeMemFree(ze_context_handle_t, void*) { return ok; }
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
ze_result_t zePhysicalMemCreate(ze_context_handle_t, ze_device_handle_t, ze_physical_mem_desc_t*,
                                ze_physical_mem_handle_t* pm) {
    *pm = reinterpret_cast<ze_physical_mem_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zePhysicalMemDestroy(ze_context_handle_t, ze_physical_mem_handle_t) { return ok; }
ze_result_t zeVirtualMemMap(ze_context_handle_t, const void*, size_t, ze_physical_mem_handle_t, size_t,
                            ze_memory_access_attribute_t) {
    return ok;
}
ze_result_t zeVirtualMemUnmap(ze_context_handle_t, const void*, size_t) { return ok; }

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
                    (void)rt.vmem_needed_chunks(range, chunks * chunk);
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

int main() {
    test_concurrent_vmem();
    std::puts("PASS: unified KV pool concurrent VMEM ownership invariants");
    return 0;
}
