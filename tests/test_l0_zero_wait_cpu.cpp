// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only fault-injected Level-Zero test for L0Runtime zero-wait foundations:
// - 128-slot direct-mapped dispatch cache + epoch invalidation on free/clear
// - Typed EventScope pools (DeviceOnly/HostVisible/CrossDevice) + XE_L0_HOST_VISIBLE_EVENTS=1 rollback + OOM cleanup
// - GPU-side event reset & signal (zero host coherence traffic)
// - Growable copy-engine event pools + unified dual/single/fallback BCS router
// - Uncached pinned host allocation (ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED)
// - Peer copy warmup + error cleanup
// - abort_record(cl) leak-free cleanup (no double-destroy in ~L0Runtime)
// - Runtime telemetry counters (rt_*, implicit drain counting)
#include "../src/adaptive_wait.hpp"
#include "../src/l0_runtime.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
constexpr ze_result_t kOk = ZE_RESULT_SUCCESS;
std::atomic<uintptr_t> g_next_handle{0x10000};

uintptr_t fresh_handle() {
    return g_next_handle.fetch_add(0x10, std::memory_order_relaxed);
}

// Configurable mock hardware topology & call recorders
int g_copy_queues = 2;  // queues per copy group (0 = no copy engine)
int g_copy_groups = 1;  // number of separate COPY-only queue groups (2 = Battlemage Main BCS0 + Link BCS1)
int g_fail_event_create_at = -1;
int g_fail_copy_at = -1;
int g_event_create_seq = 0;
int g_copy_seq = 0;

int g_group_size_calls = 0;
int g_set_arg_calls = 0;
int g_launch_calls = 0;
int g_host_sync_calls = 0;
int g_host_reset_calls = 0;
int g_queue_sync_calls = 0;
int g_fence_sync_calls = 0;
int g_fence_query_calls = 0;
int g_fence_not_ready_remaining = 0;
std::vector<uint32_t> g_exec_batch_counts;

ze_event_pool_flags_t g_last_pool_flags = 0;
uint32_t g_last_pool_ndevs = 0;
ze_event_scope_flags_t g_last_ev_signal = 0;
ze_event_scope_flags_t g_last_ev_wait = 0;
ze_host_mem_alloc_flags_t g_last_host_flags = 0;

std::vector<std::pair<ze_command_list_handle_t, ze_event_handle_t>> g_gpu_ev_resets;
std::vector<std::pair<ze_command_list_handle_t, ze_event_handle_t>> g_gpu_ev_signals;
std::vector<ze_command_list_handle_t> g_copy_lists;
std::vector<ze_command_list_handle_t> g_barrier_lists;

std::set<uintptr_t> g_live_pools;
std::set<uintptr_t> g_live_events;
std::set<uintptr_t> g_live_cls;
std::set<uintptr_t> g_live_fences;
std::set<void*> g_live_mem;
int g_double_destroy_errors = 0;

void reset_counters() {
    g_copy_groups = 1;
    g_fail_event_create_at = -1;
    g_fail_copy_at = -1;
    g_event_create_seq = 0;
    g_copy_seq = 0;
    g_group_size_calls = 0;
    g_set_arg_calls = 0;
    g_launch_calls = 0;
    g_host_sync_calls = 0;
    g_host_reset_calls = 0;
    g_queue_sync_calls = 0;
    g_fence_sync_calls = 0;
    g_fence_query_calls = 0;
    g_fence_not_ready_remaining = 0;
    g_exec_batch_counts.clear();
    g_last_pool_flags = 0;
    g_last_ev_signal = 0;
    g_last_ev_wait = 0;
    g_last_host_flags = 0;
    g_gpu_ev_resets.clear();
    g_gpu_ev_signals.clear();
    g_copy_lists.clear();
    g_barrier_lists.clear();
}
}  // namespace

extern "C" {

ze_result_t zeInit(ze_init_flags_t) { return kOk; }
ze_result_t zeDriverGet(uint32_t* n, ze_driver_handle_t* d) {
    *n = 1;
    if (d) *d = reinterpret_cast<ze_driver_handle_t>(1);
    return kOk;
}
ze_result_t zeDeviceGet(ze_driver_handle_t, uint32_t* n, ze_device_handle_t* d) {
    *n = 2;
    if (d) {
        d[0] = reinterpret_cast<ze_device_handle_t>(1);
        d[1] = reinterpret_cast<ze_device_handle_t>(2);
    }
    return kOk;
}
ze_result_t zeDriverGetExtensionProperties(ze_driver_handle_t, uint32_t* n, ze_driver_extension_properties_t*) {
    *n = 0;
    return kOk;
}
ze_result_t zeDriverGetExtensionFunctionAddress(ze_driver_handle_t, const char*, void**) {
    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
}
ze_result_t zeDeviceGetProperties(ze_device_handle_t, ze_device_properties_t* p) {
    std::memset(p, 0, sizeof(*p));
    p->type = ZE_DEVICE_TYPE_GPU;
    p->deviceId = 0xE220;
    p->maxMemAllocSize = 1ULL << 34;
    p->timerResolution = 1000000000ULL;
    p->kernelTimestampValidBits = 64;
    std::strncpy(p->name, "xe-serve-zero-wait-mock-gpu", sizeof(p->name) - 1);
    auto* ip = static_cast<ze_device_ip_version_ext_t*>(p->pNext);
    if (ip && ip->stype == ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT) ip->ipVersion = (20u << 22) | (2u << 14);
    return kOk;
}
ze_result_t zeDeviceGetMemoryProperties(ze_device_handle_t, uint32_t* n, ze_device_memory_properties_t* p) {
    if (!p) {
        *n = 1;
        return kOk;
    }
    *n = 1;
    p[0].totalSize = 1ULL << 34;
    return kOk;
}
ze_result_t zeDeviceGetCommandQueueGroupProperties(ze_device_handle_t, uint32_t* n,
                                                   ze_command_queue_group_properties_t* p) {
    const uint32_t copy_groups = (g_copy_queues > 0 && g_copy_groups > 0) ? static_cast<uint32_t>(g_copy_groups) : 0u;
    const uint32_t groups = 1u + copy_groups;
    if (!p) {
        *n = groups;
        return kOk;
    }
    *n = groups;
    p[0].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
    p[0].numQueues = 1;
    for (uint32_t g = 0; g < copy_groups; ++g) {
        p[1u + g].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
        p[1u + g].numQueues = static_cast<uint32_t>(g_copy_queues);
    }
    return kOk;
}
ze_result_t zeContextCreate(ze_driver_handle_t, const ze_context_desc_t*, ze_context_handle_t* ctx) {
    *ctx = reinterpret_cast<ze_context_handle_t>(fresh_handle());
    return kOk;
}
ze_result_t zeContextDestroy(ze_context_handle_t) { return kOk; }
ze_result_t zeCommandListCreateImmediate(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
                                         ze_command_list_handle_t* cl) {
    const uintptr_t h = fresh_handle();
    g_live_cls.insert(h);
    *cl = reinterpret_cast<ze_command_list_handle_t>(h);
    return kOk;
}
ze_result_t zeCommandListCreate(ze_context_handle_t, ze_device_handle_t, const ze_command_list_desc_t*,
                                ze_command_list_handle_t* cl) {
    const uintptr_t h = fresh_handle();
    g_live_cls.insert(h);
    *cl = reinterpret_cast<ze_command_list_handle_t>(h);
    return kOk;
}
ze_result_t zeCommandListClose(ze_command_list_handle_t) { return kOk; }
ze_result_t zeCommandListDestroy(ze_command_list_handle_t cl) {
    const uintptr_t h = reinterpret_cast<uintptr_t>(cl);
    if (!g_live_cls.erase(h)) ++g_double_destroy_errors;
    return kOk;
}
ze_result_t zeCommandQueueCreate(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
                                 ze_command_queue_handle_t* q) {
    *q = reinterpret_cast<ze_command_queue_handle_t>(fresh_handle());
    return kOk;
}
ze_result_t zeCommandQueueDestroy(ze_command_queue_handle_t) { return kOk; }
ze_result_t zeCommandQueueExecuteCommandLists(ze_command_queue_handle_t, uint32_t numCommandLists,
                                              ze_command_list_handle_t*, ze_fence_handle_t) {
    g_exec_batch_counts.push_back(numCommandLists);
    return kOk;
}
ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t, uint64_t) {
    ++g_queue_sync_calls;
    return kOk;
}
ze_result_t zeFenceCreate(ze_command_queue_handle_t, const ze_fence_desc_t*, ze_fence_handle_t* fence) {
    const uintptr_t h = fresh_handle();
    g_live_fences.insert(h);
    *fence = reinterpret_cast<ze_fence_handle_t>(h);
    return kOk;
}
ze_result_t zeFenceDestroy(ze_fence_handle_t fence) {
    const uintptr_t h = reinterpret_cast<uintptr_t>(fence);
    if (!g_live_fences.erase(h)) ++g_double_destroy_errors;
    return kOk;
}
ze_result_t zeFenceReset(ze_fence_handle_t) { return kOk; }
ze_result_t zeFenceQueryStatus(ze_fence_handle_t) {
    ++g_fence_query_calls;
    if (g_fence_not_ready_remaining > 0) {
        --g_fence_not_ready_remaining;
        return ZE_RESULT_NOT_READY;
    }
    return kOk;
}
ze_result_t zeFenceHostSynchronize(ze_fence_handle_t, uint64_t) {
    ++g_fence_sync_calls;
    return kOk;
}
ze_result_t zeCommandListHostSynchronize(ze_command_list_handle_t, uint64_t) {
    ++g_host_sync_calls;
    return kOk;
}
ze_result_t zeKernelSetGroupSize(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t) {
    ++g_group_size_calls;
    return kOk;
}
ze_result_t zeKernelSetArgumentValue(ze_kernel_handle_t, uint32_t, size_t, const void*) {
    ++g_set_arg_calls;
    return kOk;
}
ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t*,
                                            ze_event_handle_t, uint32_t, ze_event_handle_t*) {
    ++g_launch_calls;
    return kOk;
}
ze_result_t zeCommandListAppendBarrier(ze_command_list_handle_t cl, ze_event_handle_t, uint32_t, ze_event_handle_t*) {
    g_barrier_lists.push_back(cl);
    return kOk;
}
ze_result_t zeCommandListAppendMemoryCopy(ze_command_list_handle_t cl, void* dst, const void* src, size_t size,
                                          ze_event_handle_t, uint32_t, ze_event_handle_t*) {
    if (g_fail_copy_at >= 0 && g_copy_seq++ == g_fail_copy_at) return ZE_RESULT_ERROR_DEVICE_LOST;
    g_copy_lists.push_back(cl);
    if (dst && src && size > 0) std::memcpy(dst, src, size);
    return kOk;
}
ze_result_t zeCommandListAppendMemoryFill(ze_command_list_handle_t, void* ptr, const void* pattern, size_t pattern_size,
                                          size_t size, ze_event_handle_t, uint32_t, ze_event_handle_t*) {
    if (ptr && pattern && pattern_size == 1 && size > 0) {
        std::memset(ptr, *static_cast<const unsigned char*>(pattern), size);
    }
    return kOk;
}
ze_result_t zeDeviceCanAccessPeer(ze_device_handle_t, ze_device_handle_t, ze_bool_t* value) {
    if (value) *value = 1;
    return kOk;
}
ze_result_t zeCommandListAppendEventReset(ze_command_list_handle_t cl, ze_event_handle_t ev) {
    g_gpu_ev_resets.push_back({cl, ev});
    return kOk;
}
ze_result_t zeCommandListAppendSignalEvent(ze_command_list_handle_t cl, ze_event_handle_t ev) {
    g_gpu_ev_signals.push_back({cl, ev});
    return kOk;
}
ze_result_t zeCommandListAppendWaitOnEvents(ze_command_list_handle_t, uint32_t, ze_event_handle_t*) { return kOk; }
ze_result_t zeEventPoolCreate(ze_context_handle_t, const ze_event_pool_desc_t* desc, uint32_t numDevices,
                              ze_device_handle_t*, ze_event_pool_handle_t* pool) {
    g_last_pool_flags = desc ? desc->flags : 0;
    g_last_pool_ndevs = numDevices;
    const uintptr_t h = fresh_handle();
    g_live_pools.insert(h);
    *pool = reinterpret_cast<ze_event_pool_handle_t>(h);
    return kOk;
}
ze_result_t zeEventPoolDestroy(ze_event_pool_handle_t pool) {
    const uintptr_t h = reinterpret_cast<uintptr_t>(pool);
    if (!g_live_pools.erase(h)) ++g_double_destroy_errors;
    return kOk;
}
ze_result_t zeEventCreate(ze_event_pool_handle_t, const ze_event_desc_t* desc, ze_event_handle_t* ev) {
    if (g_fail_event_create_at >= 0 && g_event_create_seq++ == g_fail_event_create_at) {
        return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
    }
    if (desc) {
        g_last_ev_signal = desc->signal;
        g_last_ev_wait = desc->wait;
    }
    const uintptr_t h = fresh_handle();
    g_live_events.insert(h);
    *ev = reinterpret_cast<ze_event_handle_t>(h);
    return kOk;
}
ze_result_t zeEventDestroy(ze_event_handle_t ev) {
    const uintptr_t h = reinterpret_cast<uintptr_t>(ev);
    if (!g_live_events.erase(h)) ++g_double_destroy_errors;
    return kOk;
}
ze_result_t zeEventHostSynchronize(ze_event_handle_t, uint64_t) {
    ++g_host_sync_calls;
    return kOk;
}
ze_result_t zeEventHostReset(ze_event_handle_t) {
    ++g_host_reset_calls;
    return kOk;
}
ze_result_t zeEventQueryStatus(ze_event_handle_t) { return kOk; }
ze_result_t zeEventQueryKernelTimestamp(ze_event_handle_t, ze_kernel_timestamp_result_t* out) {
    *out = {};
    return kOk;
}
ze_result_t zeMemAllocHost(ze_context_handle_t, const ze_host_mem_alloc_desc_t* desc, size_t size, size_t alignment,
                           void** out) {
    g_last_host_flags = desc ? desc->flags : 0;
    const size_t align = std::max(alignment, sizeof(void*));
    if (::posix_memalign(out, align, std::max<size_t>(size, 1)) != 0) return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
    std::memset(*out, 0, std::max<size_t>(size, 1));
    g_live_mem.insert(*out);
    return kOk;
}
ze_result_t zeMemAllocDevice(ze_context_handle_t, const ze_device_mem_alloc_desc_t*, size_t size, size_t alignment,
                             ze_device_handle_t, void** out) {
    const size_t align = std::max(alignment, sizeof(void*));
    if (::posix_memalign(out, align, std::max<size_t>(size, 1)) != 0) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    std::memset(*out, 0, std::max<size_t>(size, 1));
    g_live_mem.insert(*out);
    return kOk;
}
ze_result_t zeMemFree(ze_context_handle_t, void* ptr) {
    if (!ptr) return kOk;
    if (!g_live_mem.erase(ptr)) ++g_double_destroy_errors;
    std::free(ptr);
    return kOk;
}
ze_result_t zeKernelDestroy(ze_kernel_handle_t) { return kOk; }
ze_result_t zeModuleDestroy(ze_module_handle_t) { return kOk; }
ze_result_t zeVirtualMemQueryPageSize(ze_context_handle_t, ze_device_handle_t, size_t size, size_t* pagesize) {
    *pagesize = size;
    return kOk;
}
ze_result_t zeVirtualMemReserve(ze_context_handle_t, const void*, size_t, void** out) {
    *out = reinterpret_cast<void*>(fresh_handle());
    return kOk;
}
ze_result_t zeVirtualMemFree(ze_context_handle_t, const void*, size_t) { return kOk; }
ze_result_t zePhysicalMemCreate(ze_context_handle_t, ze_device_handle_t, ze_physical_mem_desc_t*,
                                ze_physical_mem_handle_t* pm) {
    *pm = reinterpret_cast<ze_physical_mem_handle_t>(fresh_handle());
    return kOk;
}
ze_result_t zePhysicalMemDestroy(ze_context_handle_t, ze_physical_mem_handle_t) { return kOk; }
ze_result_t zeVirtualMemMap(ze_context_handle_t, const void*, size_t, ze_physical_mem_handle_t, size_t,
                            ze_memory_access_attribute_t) {
    return kOk;
}
ze_result_t zeVirtualMemUnmap(ze_context_handle_t, const void*, size_t) { return kOk; }
ze_result_t zeVirtualMemSetAccessAttribute(ze_context_handle_t, const void*, size_t, ze_memory_access_attribute_t) {
    return kOk;
}
}  // extern "C"

int main() {
    using namespace xe2;
    using EventScope = L0Runtime::EventScope;
    using BcsLane = L0Runtime::BcsLane;
    ::unsetenv("XE_L0_HOST_VISIBLE_EVENTS");

    // 1. Fast direct-mapped dispatch cache + epoch invalidation + telemetry
    {
        g_copy_queues = 2;
        reset_counters();
        L0Runtime rt(0);
        rt.arg_cache_enabled_ = true;

        auto k1 = reinterpret_cast<ze_kernel_handle_t>(0x5010);
        void* d_buf = rt.alloc_device(256);
        void* h_buf = rt.alloc_host_uncached(256);
        assert((g_last_host_flags & ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED) != 0);

        rt.launch(k1, 4, 1, 1, 16, 1, 1, d_buf, 128);
        assert(rt.fast_dispatch_misses_ == 1 && rt.fast_dispatch_hits_ == 0);
        assert(g_group_size_calls == 1 && g_set_arg_calls == 2 && rt.rt_launches_ == 1);

        // Repeat launch hits direct-mapped fast cache with 0 group-size & 0 set-arg calls.
        rt.launch(k1, 4, 1, 1, 16, 1, 1, d_buf, 128);
        assert(rt.fast_dispatch_hits_ == 1 && g_group_size_calls == 1 && g_set_arg_calls == 2);

        // Freeing device memory bumps dispatch_cache_epoch_ and clears kernel_dispatch_cache_.
        rt.free_device(d_buf, 256);
        rt.launch(k1, 4, 1, 1, 16, 1, 1, d_buf, 128);
        assert(rt.fast_dispatch_misses_ == 2 && g_group_size_calls == 2 && g_set_arg_calls == 4);

        // Freeing host memory also invalidates fast dispatch cache.
        rt.free_host(h_buf);
        rt.launch(k1, 4, 1, 1, 16, 1, 1, d_buf, 128);
        assert(rt.fast_dispatch_misses_ == 3 && g_group_size_calls == 3 && g_set_arg_calls == 6);

        // Explicit clear_dispatch_cache() invalidates fast dispatch cache.
        rt.clear_dispatch_cache();
        rt.launch(k1, 4, 1, 1, 16, 1, 1, d_buf, 128);
        assert(rt.fast_dispatch_misses_ == 4 && g_group_size_calls == 4 && g_set_arg_calls == 8);
    }

    // 2. Typed EventScope pools + XE_L0_HOST_VISIBLE_EVENTS=1 rollback + OOM cleanup + GPU event reset/signal
    {
        g_copy_queues = 2;
        reset_counters();
        L0Runtime rt(0);

        auto dev_pool = rt.create_event_pool(3, EventScope::DeviceOnly);
        assert(dev_pool.valid() && dev_pool.events.size() == 3);
        assert(g_last_pool_flags == 0);
        assert(g_last_ev_signal == ZE_EVENT_SCOPE_FLAG_DEVICE && g_last_ev_wait == ZE_EVENT_SCOPE_FLAG_DEVICE);

        auto host_pool = rt.create_event_pool(2, EventScope::HostVisible);
        assert(host_pool.valid() && (g_last_pool_flags & ZE_EVENT_POOL_FLAG_HOST_VISIBLE) != 0);

        auto xdev_pool = rt.create_event_pool(2, EventScope::CrossDevice);
        assert(xdev_pool.valid() && g_last_pool_ndevs == 0 &&
               (g_last_pool_flags & ZE_EVENT_POOL_FLAG_HOST_VISIBLE) != 0);
        assert(g_last_ev_signal == (ZE_EVENT_SCOPE_FLAG_HOST | ZE_EVENT_SCOPE_FLAG_DEVICE));
        assert(g_last_ev_wait == (ZE_EVENT_SCOPE_FLAG_HOST | ZE_EVENT_SCOPE_FLAG_DEVICE));

        // GPU-side event reset & signal: zero host resets/syncs!
        rt.init_copy_engine(2);
        rt.ccs_signal_event(dev_pool.events[0]);
        rt.ccs_reset_event(dev_pool.events[0]);
        rt.bcs_reset_event(dev_pool.events[1]);
        assert(g_host_sync_calls == 0 && g_host_reset_calls == 0);
        assert(g_gpu_ev_signals.size() == 1 && g_gpu_ev_signals[0].first == rt.active_cl_);
        assert(g_gpu_ev_resets.size() == 2 && g_gpu_ev_resets[0].first == rt.active_cl_ &&
               g_gpu_ev_resets[1].first == rt.copy_cl_);

        rt.destroy_event_pool(dev_pool);
        rt.destroy_event_pool(host_pool);
        rt.destroy_event_pool(xdev_pool);
        assert(!dev_pool.valid() && !host_pool.valid() && !xdev_pool.valid());

        // Rollback env var XE_L0_HOST_VISIBLE_EVENTS=1 forces HOST_VISIBLE on DeviceOnly pools.
        ::setenv("XE_L0_HOST_VISIBLE_EVENTS", "1", 1);
        {
            L0Runtime rb_rt(0);
            auto rb_pool = rb_rt.create_event_pool(2, EventScope::DeviceOnly);
            assert((g_last_pool_flags & ZE_EVENT_POOL_FLAG_HOST_VISIBLE) != 0);
            rb_rt.destroy_event_pool(rb_pool);
        }
        ::unsetenv("XE_L0_HOST_VISIBLE_EVENTS");

        // Fault injection: 3rd zeEventCreate fails -> first 2 events and pool must be destroyed (zero leaks).
        const size_t pools_before = g_live_pools.size();
        const size_t evs_before = g_live_events.size();
        g_event_create_seq = 0;
        g_fail_event_create_at = 2;
        bool threw = false;
        try {
            (void)rt.create_event_pool(4, EventScope::DeviceOnly);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        g_fail_event_create_at = -1;
        assert(threw && g_live_pools.size() == pools_before && g_live_events.size() == evs_before);
    }

    // 3. Growable copy-engine event pools + Unified multi-copy router (dual BCS, single BCS, CCS fallback)
    {
        // Dual BCS: H2D -> Bcs0, D2H -> Bcs1 for full-duplex PCIe overlap
        g_copy_queues = 2;
        reset_counters();
        L0Runtime rt(0);
        assert(rt.init_copy_engine(4));
        assert(rt.has_copy_engine() && rt.has_dual_copy_engine() && rt.copy_events_.size() == 4);
        assert(rt.init_copy_engine(12));
        assert(rt.copy_events_.size() == 12);
        assert(rt.select_bcs_lane(/*is_h2d=*/true, true) == BcsLane::Bcs0);
        assert(rt.select_bcs_lane(/*is_h2d=*/false, true) == BcsLane::Bcs1);
        assert(rt.select_bcs_lane(/*is_h2d=*/false, false) == BcsLane::Bcs0);

        char a[64]{1}, b[64]{};
        rt.copy_bcs_routed(BcsLane::Auto, /*is_h2d=*/true, b, a, 64, nullptr);
        rt.copy_bcs_routed(BcsLane::Auto, /*is_h2d=*/false, b, a, 64, nullptr);
        rt.copy_bcs_routed(BcsLane::ComputeFallback, /*is_h2d=*/true, b, a, 64, nullptr);
        assert(g_copy_lists.size() == 3);
        assert(g_copy_lists[0] == rt.copy_cl_ && g_copy_lists[1] == rt.copy_cl2_ && g_copy_lists[2] == rt.active_cl_);
        assert(rt.rt_h2d_bytes_ == 128 && rt.rt_d2h_bytes_ == 64);
        rt.bcs_barrier_signal(BcsLane::Bcs1, rt.copy_events_[0]);
        assert(!g_barrier_lists.empty() && g_barrier_lists.back() == rt.copy_cl2_);
    }
    {
        // Single BCS: D2H falls back to Bcs0
        g_copy_queues = 1;
        reset_counters();
        L0Runtime rt(0);
        assert(rt.init_copy_engine(2));
        assert(rt.has_copy_engine() && !rt.has_dual_copy_engine());
        assert(rt.select_bcs_lane(/*is_h2d=*/false, true) == BcsLane::Bcs0);
        assert(rt.resolve_bcs_list(BcsLane::Bcs1, /*is_h2d=*/false) == rt.copy_cl_);
    }
    {
        // No copy engine: Auto falls back to ComputeFallback (active_cl_)
        g_copy_queues = 0;
        reset_counters();
        L0Runtime rt(0);
        assert(!rt.init_copy_engine(2));
        assert(!rt.has_copy_engine());
        assert(rt.select_bcs_lane(/*is_h2d=*/true, true) == BcsLane::ComputeFallback);
        char a[16]{7}, b[16]{};
        rt.copy_bcs_routed(BcsLane::Auto, /*is_h2d=*/true, b, a, 16, nullptr);
        assert(g_copy_lists.size() == 1 && g_copy_lists[0] == rt.active_cl_ && b[0] == 7);
    }

    // 4. warmup_peer_copy (success + fault-injected cleanup)
    {
        g_copy_queues = 2;
        reset_counters();
        L0Runtime r0(0);
        L0Runtime r1(1, r0.context_);
        const size_t mem_before = g_live_mem.size();
        assert(r0.warmup_peer_copy(r1));
        assert(g_live_mem.size() == mem_before);

        g_copy_seq = 0;
        g_fail_copy_at = 0;
        assert(!r0.warmup_peer_copy(r1));
        g_fail_copy_at = -1;
        assert(g_live_mem.size() == mem_before);
    }

    // 5. abort_record(cl) + implicit drain telemetry
    {
        g_copy_queues = 2;
        reset_counters();
        L0Runtime rt(0);
        auto cl_bad = rt.begin_record();
        assert(rt.active_cl_ == cl_bad);
        rt.abort_record(cl_bad);
        assert(rt.active_cl_ == rt.cmdlist_);
        assert(g_live_cls.count(reinterpret_cast<uintptr_t>(cl_bad)) == 0);

        auto cl_ok = rt.begin_record();
        rt.end_record(cl_ok);
        rt.submit_recorded(cl_ok);
        rt.defer_last_submission();
        assert(rt.deferred_seq_ == 1 && rt.synced_seq_ == 0);
        // Immediate append while deferred replay is un-synced triggers drain_before_imm_append()!
        rt.barrier();
        assert(rt.rt_implicit_drains_ == 1 && rt.synced_seq_ == 1 && rt.rt_barriers_ == 1);
    }

    // 6. Multi-group Battlemage BCS discovery (ord 1 = Main BCS0 [1q], ord 2 = Link BCS1 [1q]) + XE_L0_SINGLE_BCS=1
    {
        g_copy_queues = 1;
        reset_counters();
        g_copy_groups = 2;  // 2 separate COPY-only queue groups, 1 queue each (matches Arc Pro B70 / bmg_g31!)
        L0Runtime rt(0);
        assert(rt.init_copy_engine(4));
        assert(rt.has_copy_engine() && rt.has_dual_copy_engine());
        assert(rt.copy_ord_ == 1 && rt.copy_ord2_ == 2 && rt.copy_idx2_ == 0);
        assert(rt.select_bcs_lane(/*is_h2d=*/true, true) == BcsLane::Bcs0);
        assert(rt.select_bcs_lane(/*is_h2d=*/false, true) == BcsLane::Bcs1);

        char a[32]{9}, b[32]{};
        rt.copy_bcs_routed(BcsLane::Auto, /*is_h2d=*/true, b, a, 32, nullptr);
        rt.copy_bcs_routed(BcsLane::Auto, /*is_h2d=*/false, b, a, 32, nullptr);
        assert(g_copy_lists.size() == 2 && g_copy_lists[0] == rt.copy_cl_ && g_copy_lists[1] == rt.copy_cl2_);

        // Rollback env var XE_L0_SINGLE_BCS=1 forces single-BCS mode even when 2 copy groups exist.
        ::setenv("XE_L0_SINGLE_BCS", "1", 1);
        {
            L0Runtime sb_rt(0);
            assert(sb_rt.init_copy_engine(2));
            assert(sb_rt.has_copy_engine() && !sb_rt.has_dual_copy_engine());
        }
        ::unsetenv("XE_L0_SINGLE_BCS");
    }

    // 7. 4-way 64-set Fibonacci-hashed fast_dispatch_: zero thrashing on colliding handles
    {
        g_copy_queues = 2;
        reset_counters();
        L0Runtime rt(0);
        rt.arg_cache_enabled_ = true;
        void* d_buf = rt.alloc_device(128);

        // Pick 4 kernels that would all collide under 1-way direct-mapped `(ptr >> 4) & 127`!
        ze_kernel_handle_t ks[4] = {
            reinterpret_cast<ze_kernel_handle_t>(0x10000),
            reinterpret_cast<ze_kernel_handle_t>(0x10800),
            reinterpret_cast<ze_kernel_handle_t>(0x11000),
            reinterpret_cast<ze_kernel_handle_t>(0x11800),
        };
        for (int i = 0; i < 4; ++i) rt.launch(ks[i], 2, 1, 1, 16, 1, 1, d_buf, i);
        assert(rt.fast_dispatch_misses_ == 4 && rt.fast_dispatch_hits_ == 0);
        const int set_args_after_cold = g_set_arg_calls;
        const int grp_calls_after_cold = g_group_size_calls;

        // 40 alternating launches across all 4 colliding kernels -> 100% fast-cache hits (0 extra driver arg calls)!
        for (int round = 0; round < 10; ++round) {
            for (int i = 0; i < 4; ++i) rt.launch(ks[i], 2, 1, 1, 16, 1, 1, d_buf, i);
        }
        assert(rt.fast_dispatch_hits_ == 40 && rt.fast_dispatch_misses_ == 4);
        assert(g_set_arg_calls == set_args_after_cold && g_group_size_calls == grp_calls_after_cold);
        rt.free_device(d_buf, 128);
    }

    // 8. 8-slot fence ring + submit_recorded_batch + wrap-around (>8) + wait_submission + XE_L0_NO_FENCE_SYNC=1
    {
        g_copy_queues = 2;
        reset_counters();
        ::unsetenv("XE_L0_NO_FENCE_SYNC");
        L0Runtime rt(0);

        auto cl1 = rt.begin_record();
        rt.end_record(cl1);
        auto cl2 = rt.begin_record();
        rt.end_record(cl2);
        ze_command_list_handle_t batch[2] = {cl1, cl2};

        // Single batched submit sends both CLs in 1 zeCommandQueueExecuteCommandLists call.
        const uint64_t s_batch = rt.submit_recorded_batch(batch, 2);
        assert(s_batch == 1 && g_exec_batch_counts.size() == 1 && g_exec_batch_counts[0] == 2);

        // Wrap around the 8-slot fence ring with 10 total submissions.
        uint64_t last_seq = s_batch;
        for (int i = 0; i < 9; ++i) {
            last_seq = rt.submit_recorded_async(cl1);
        }
        assert(last_seq == 10);

        // Waiting on an in-ring submission uses fence query/sync, NOT zeCommandQueueSynchronize!
        g_fence_not_ready_remaining = 1;
        rt.wait_submission(last_seq);
        assert(rt.synced_seq_ == last_seq);
        assert(g_fence_query_calls >= 2 && g_queue_sync_calls == 0);

        // Redundant sync_queue() when already synced is a zero-driver-call no-op.
        const int fq_before = g_fence_query_calls;
        rt.sync_queue();
        assert(g_fence_query_calls == fq_before && g_queue_sync_calls == 0);

        // Rollback env var XE_L0_NO_FENCE_SYNC=1 disables fence ring and uses zeCommandQueueSynchronize.
        ::setenv("XE_L0_NO_FENCE_SYNC", "1", 1);
        {
            reset_counters();
            L0Runtime nf_rt(0);
            auto nf_cl = nf_rt.begin_record();
            nf_rt.end_record(nf_cl);
            const uint64_t s = nf_rt.submit_recorded_async(nf_cl);
            nf_rt.wait_submission(s);
            assert(g_queue_sync_calls == 1 && g_fence_query_calls == 0 && g_fence_sync_calls == 0);
        }
        ::unsetenv("XE_L0_NO_FENCE_SYNC");
    }

    // 9. AdaptiveWait yield-phase poll rate: once past spin_us, must query 1x per yield (not Batch=32x per yield)
    {
        struct FakeClock {
            using duration = std::chrono::microseconds;
            using time_point = std::chrono::time_point<FakeClock, duration>;
            static int64_t& ticks() noexcept {
                static int64_t t = 0;
                return t;
            }
            static time_point now() noexcept { return time_point(duration(ticks())); }
        };
        FakeClock::ticks() = 0;
        int polls = 0;
        bool blocked = true;
        const auto st = spin_then_block_batched_status<FakeClock, 32>(
            ZE_RESULT_NOT_READY,
            std::chrono::microseconds(0),
            std::chrono::microseconds(1000),
            [&]() -> ze_result_t {
                ++polls;
                FakeClock::ticks() += 10;
                return (polls >= 3) ? ZE_RESULT_SUCCESS : ZE_RESULT_NOT_READY;
            },
            []() -> ze_result_t {
                assert(false && "should have resolved during yield phase without blocking");
                return ZE_RESULT_SUCCESS;
            },
            &blocked);
        assert(st == ZE_RESULT_SUCCESS && polls == 3 && !blocked);
    }

    // All handles and allocations destroyed cleanly with zero leaks and zero double-destroys!
    assert(g_double_destroy_errors == 0);
    assert(g_live_pools.empty());
    assert(g_live_events.empty());
    assert(g_live_cls.empty());
    assert(g_live_fences.empty());
    assert(g_live_mem.empty());

    std::puts("test_l0_zero_wait_cpu: PASS (0 leaks, 0 double-destroys)");
    return 0;
}
