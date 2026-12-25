// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU fault injection: construct two real L0Runtime objects, then fail the model
// open. The shared context must outlive all queues and lists, even on unwind.
// Build: g++ -std=c++20 -O1 -Isrc -ffunction-sections -fdata-sections tests/test_qwen4_tp_ctor.cpp src/{qwen4_model,l0_runtime,safetensors}.cpp -Wl,--gc-sections -lze_loader -pthread -o /tmp/test_qwen4_tp_ctor
#include "qwen4_model.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int lists, contexts, queues, fences;
bool lifetime_error;
std::vector<uintptr_t> destroyed_queues;
constexpr auto ok = ZE_RESULT_SUCCESS;
}

ze_result_t zeInit(ze_init_flags_t) { return ok; }
ze_result_t zeDriverGet(uint32_t* n, ze_driver_handle_t* d) {
    *n = 1;
    if (d) *d = reinterpret_cast<ze_driver_handle_t>(1);
    return ok;
}
ze_result_t zeDeviceGet(ze_driver_handle_t, uint32_t* n, ze_device_handle_t* d) {
    *n = 4;
    if (d) for (uintptr_t i = 1; i <= 4; ++i) d[i-1] = reinterpret_cast<ze_device_handle_t>(i);
    return ok;
}
ze_result_t zeDriverGetExtensionProperties(ze_driver_handle_t, uint32_t* n, ze_driver_extension_properties_t*) {
    *n = 0; return ok;
}
ze_result_t zeDeviceGetProperties(ze_device_handle_t, ze_device_properties_t* p) {
    p->type = ZE_DEVICE_TYPE_GPU; return ok;
}
ze_result_t zeDeviceGetMemoryProperties(ze_device_handle_t, uint32_t* n, ze_device_memory_properties_t*) {
    *n = 0; return ok;
}
ze_result_t zeDeviceGetCommandQueueGroupProperties(ze_device_handle_t, uint32_t* n, ze_command_queue_group_properties_t* p) {
    *n = 1;
    if (p) p->flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
    return ok;
}
ze_result_t zeDeviceCanAccessPeer(ze_device_handle_t, ze_device_handle_t, ze_bool_t* b) { *b = 1; return ok; }
ze_result_t zeContextCreate(ze_driver_handle_t, const ze_context_desc_t*, ze_context_handle_t* ctx) {
    ++contexts; *ctx = reinterpret_cast<ze_context_handle_t>(1); return ok;
}
ze_result_t zeCommandListCreateImmediate(ze_context_handle_t, ze_device_handle_t d,
                                        const ze_command_queue_desc_t*, ze_command_list_handle_t* cl) {
    ++lists; *cl = reinterpret_cast<ze_command_list_handle_t>(d); return ok;
}
ze_result_t zeCommandQueueCreate(ze_context_handle_t, ze_device_handle_t d,
                                 const ze_command_queue_desc_t*, ze_command_queue_handle_t* q) {
    ++queues; *q = reinterpret_cast<ze_command_queue_handle_t>(d); return ok;
}
ze_result_t zeFenceCreate(ze_command_queue_handle_t q, const ze_fence_desc_t*, ze_fence_handle_t* f) {
    ++fences; *f = reinterpret_cast<ze_fence_handle_t>(q); return ok;
}
ze_result_t zeFenceDestroy(ze_fence_handle_t) {
    lifetime_error |= !contexts || !queues;
    --fences; return ok;
}
ze_result_t zeFenceReset(ze_fence_handle_t) { lifetime_error |= !contexts; return ok; }
ze_result_t zeFenceQueryStatus(ze_fence_handle_t) { lifetime_error |= !contexts; return ok; }
ze_result_t zeFenceHostSynchronize(ze_fence_handle_t, uint64_t) { lifetime_error |= !contexts; return ok; }
ze_result_t zeCommandListHostSynchronize(ze_command_list_handle_t, uint64_t) { lifetime_error |= !contexts; return ok; }
ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t, uint64_t) { lifetime_error |= !contexts; return ok; }
ze_result_t zeCommandListDestroy(ze_command_list_handle_t) { --lists; return ok; }
ze_result_t zeCommandQueueDestroy(ze_command_queue_handle_t q) {
    --queues; destroyed_queues.push_back(reinterpret_cast<uintptr_t>(q)); return ok;
}
ze_result_t zeContextDestroy(ze_context_handle_t) {
    lifetime_error |= lists != 0 || queues != 0 || fences != 0;
    --contexts; return ok;
}

int main() {
    unsetenv("XE_SERVE_TS_PROFILE"); // Timestamp pools require a real driver.
    try {
        xe2::Qwen4TPGroup group({0,1}, false, "", "/dev/null");
        return 1;
    } catch (const std::runtime_error& e) {
        if (!std::string(e.what()).starts_with("Cannot open safetensors shard:")) return 1;
    }
    if (lifetime_error || lists || queues || fences || contexts || destroyed_queues != std::vector<uintptr_t>{2,1}) {
        std::puts("FAIL: shared context destroyed before peer queues");
        return 1;
    }
    // TP4 readiness: four ranks share one context; teardown drains/destroys rank 3..0 before the context.
    destroyed_queues.clear();
    try {
        xe2::Qwen4TPGroup group({0,1,2,3}, false, "", "/dev/null");
        return 1;
    } catch (const std::runtime_error& e) {
        if (!std::string(e.what()).starts_with("Cannot open safetensors shard:")) return 1;
    }
    if (lifetime_error || lists || queues || contexts ||
        destroyed_queues != std::vector<uintptr_t>{4,3,2,1}) {
        std::puts("FAIL: TP4 shared context destroyed before peer queues");
        return 1;
    }
    std::puts("PASS: model-open exception preserved; peer runtimes then owner then shared context destroyed (TP2 and TP4)");
}
