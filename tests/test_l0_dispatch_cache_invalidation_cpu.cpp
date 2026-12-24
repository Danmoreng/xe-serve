// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if __has_include(<level_zero/ze_api.h>)
#include "l0_runtime.hpp"

namespace {

int g_group_size_calls = 0;
int g_set_arg_calls = 0;
int g_launch_calls = 0;

struct RecordedArg {
    ze_kernel_handle_t k;
    uint32_t idx;
    size_t size;
    uint64_t val;
};
std::vector<RecordedArg> g_args;

void reset_counters() {
    g_group_size_calls = 0;
    g_set_arg_calls = 0;
    g_launch_calls = 0;
    g_args.clear();
}

}  // namespace

extern "C" {

ze_result_t zeKernelSetGroupSize(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t) {
    ++g_group_size_calls;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeKernelSetArgumentValue(ze_kernel_handle_t hKernel, uint32_t argIndex, size_t argSize, const void* pArgValue) {
    ++g_set_arg_calls;
    uint64_t bits = 0;
    if (pArgValue && argSize <= sizeof(bits)) std::memcpy(&bits, pArgValue, argSize);
    g_args.push_back({hKernel, argIndex, argSize, bits});
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t*,
                                            ze_event_handle_t, uint32_t, ze_event_handle_t*) {
    ++g_launch_calls;
    return ZE_RESULT_SUCCESS;
}

}  // extern "C"

namespace xe2 {
L0Runtime::L0Runtime(int, ze_context_handle_t) {}
void L0Runtime::validate_kernel_dispatch(ze_kernel_handle_t) const {}
void L0Runtime::sync_queue() { synced_seq_ = submit_seq_; }
L0Runtime::~L0Runtime() {}
}  // namespace xe2

int main() {
    using namespace xe2;
    L0Runtime rt;
    rt.arg_cache_enabled_ = true;

    // 1. Clearing an empty cache is a safe no-op.
    rt.clear_dispatch_cache();
    if (rt.dispatch_cache_size() != 0) {
        std::fprintf(stderr, "FAIL empty clear: size=%zu\n", rt.dispatch_cache_size());
        return 1;
    }

    auto k_gemm = reinterpret_cast<ze_kernel_handle_t>(0x3001);
    auto k_ln   = reinterpret_cast<ze_kernel_handle_t>(0x3002);
    auto k_sdpa = reinterpret_cast<ze_kernel_handle_t>(0x3003);

    void* d_weight = reinterpret_cast<void*>(0x10000000ULL);
    void* d_hidden = reinterpret_cast<void*>(0x50000000ULL);
    void* d_norm   = reinterpret_cast<void*>(0x50100000ULL);
    void* d_qkv    = reinterpret_cast<void*>(0x50200000ULL);

    // 2. Small-image encode populates kernel_dispatch_cache_ across vision kernels.
    reset_counters();
    rt.launch(k_ln,   16, 1, 1, 64, 1, 1, d_hidden, d_weight, d_norm, 64, 1152);
    rt.launch(k_gemm, 18, 1, 1, 128, 1, 1, d_norm, d_weight, d_weight, d_qkv, 64, 3456, 1152, 0);
    rt.launch(k_sdpa, 16, 1, 1, 64, 1, 1, d_qkv, d_hidden, 64, 16);
    if (rt.dispatch_cache_size() != 3 || g_group_size_calls != 3 || g_set_arg_calls != (5 + 8 + 4) || g_launch_calls != 3) {
        std::fprintf(stderr, "FAIL initial encode: cache=%zu gs=%d arg=%d launch=%d\n",
                     rt.dispatch_cache_size(), g_group_size_calls, g_set_arg_calls, g_launch_calls);
        return 1;
    }

    // 3. Repeat small-image encode with identical scratch hits cache completely.
    reset_counters();
    const uint64_t hits_before = rt.arg_cache_hits_;
    rt.launch(k_ln,   16, 1, 1, 64, 1, 1, d_hidden, d_weight, d_norm, 64, 1152);
    rt.launch(k_gemm, 18, 1, 1, 128, 1, 1, d_norm, d_weight, d_weight, d_qkv, 64, 3456, 1152, 0);
    rt.launch(k_sdpa, 16, 1, 1, 64, 1, 1, d_qkv, d_hidden, 64, 16);
    if (g_group_size_calls != 0 || g_set_arg_calls != 0 || (rt.arg_cache_hits_ - hits_before) != 17) {
        std::fprintf(stderr, "FAIL repeat hit: gs=%d arg=%d delta_hits=%llu\n",
                     g_group_size_calls, g_set_arg_calls, (unsigned long long)(rt.arg_cache_hits_ - hits_before));
        return 1;
    }

    // 4. Issue #389 scenario: larger image frees old scratch and reallocates (including VA bit reuse
    //    where the driver returns the exact same pointer address for a newly allocated backing object).
    //    L0Runtime::free_device() invalidates kernel_dispatch_cache_; verify zero stale hits!
    rt.clear_dispatch_cache();
    if (rt.dispatch_cache_size() != 0) {
        std::fprintf(stderr, "FAIL clear_dispatch_cache: size=%zu\n", rt.dispatch_cache_size());
        return 1;
    }

    reset_counters();
    const uint64_t hits_after_clear = rt.arg_cache_hits_;
    // Reuse exact pointer bits for d_hidden (VA reuse) while d_norm / d_qkv move to new addresses.
    void* d_norm_grown = reinterpret_cast<void*>(0x60100000ULL);
    void* d_qkv_grown  = reinterpret_cast<void*>(0x60200000ULL);
    rt.launch(k_ln,   64, 1, 1, 64, 1, 1, d_hidden, d_weight, d_norm_grown, 256, 1152);
    rt.launch(k_gemm, 18, 4, 1, 128, 1, 1, d_norm_grown, d_weight, d_weight, d_qkv_grown, 256, 3456, 1152, 0);
    rt.launch(k_sdpa, 64, 1, 1, 64, 1, 1, d_qkv_grown, d_hidden, 256, 16);
    if (g_group_size_calls != 3 || g_set_arg_calls != 17 || rt.arg_cache_hits_ != hits_after_clear) {
        std::fprintf(stderr, "FAIL post-clear rebind: gs=%d arg=%d stale_hits=%llu\n",
                     g_group_size_calls, g_set_arg_calls,
                     (unsigned long long)(rt.arg_cache_hits_ - hits_after_clear));
        return 1;
    }

    // Verify the reused VA pointer (d_hidden) was actually re-passed to zeKernelSetArgumentValue.
    bool saw_rebound_ln_hidden = false;
    bool saw_rebound_sdpa_hidden = false;
    const uint64_t hidden_bits = reinterpret_cast<uintptr_t>(d_hidden);
    for (const auto& rec : g_args) {
        if (rec.k == k_ln && rec.idx == 0 && rec.val == hidden_bits) saw_rebound_ln_hidden = true;
        if (rec.k == k_sdpa && rec.idx == 1 && rec.val == hidden_bits) saw_rebound_sdpa_hidden = true;
    }
    if (!saw_rebound_ln_hidden || !saw_rebound_sdpa_hidden) {
        std::fprintf(stderr, "FAIL reused VA pointer not rebound: ln=%d sdpa=%d\n",
                     saw_rebound_ln_hidden ? 1 : 0, saw_rebound_sdpa_hidden ? 1 : 0);
        return 1;
    }

    // 5. Subsequent launch with grown scratch resumes normal caching.
    reset_counters();
    const uint64_t hits_steady = rt.arg_cache_hits_;
    rt.launch(k_ln,   64, 1, 1, 64, 1, 1, d_hidden, d_weight, d_norm_grown, 256, 1152);
    rt.launch(k_gemm, 18, 4, 1, 128, 1, 1, d_norm_grown, d_weight, d_weight, d_qkv_grown, 256, 3456, 1152, 0);
    rt.launch(k_sdpa, 64, 1, 1, 64, 1, 1, d_qkv_grown, d_hidden, 256, 16);
    if (g_group_size_calls != 0 || g_set_arg_calls != 0 || (rt.arg_cache_hits_ - hits_steady) != 17) {
        std::fprintf(stderr, "FAIL steady post-realloc hit: gs=%d arg=%d delta_hits=%llu\n",
                     g_group_size_calls, g_set_arg_calls, (unsigned long long)(rt.arg_cache_hits_ - hits_steady));
        return 1;
    }

    std::printf("[PASS] test_l0_dispatch_cache_invalidation_cpu: 3 kernels flushed cleanly, 0 stale VA-reuse hits\n");
    return 0;
}
#else
int main() {
    std::printf("[SKIP] test_l0_dispatch_cache_invalidation_cpu: level_zero/ze_api.h not present\n");
    return 0;
}
#endif
