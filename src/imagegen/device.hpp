// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include "block.hpp"
#include "l0_runtime.hpp"
#include <chrono>

namespace xe2::imagegen {

using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

using Weights = std::map<std::string, void*>;

// A single command stream owns all device allocations until the job ends.
struct Device {
    L0Runtime l0_;
    SafetensorsStore::H2DStream stream{l0_};
    ze_module_handle_t image;
    ze_kernel_handle_t mm, wide, norm, rotate, attention, swiglu;
    int rows;
    uint16_t *a, *h, *qkv;
    size_t transferred = 0;
    bool use_wide;
    bool packed;
    bool encoder_panels, block_rope;
    ze_kernel_handle_t packed_gemm = nullptr, packed_tall = nullptr, shared_attention = nullptr;
    uint16_t* silu_values = nullptr;
    const uint16_t* silu_table();
    bool use_shared_attention(int n) const { return shared_attention && n >= (speed_attention ? 598 : 768); }
    ze_kernel_handle_t norm_bridge = nullptr, packed_swiglu = nullptr;
    // Set only by generate. Captured block and trajectory tests retain BF16.
    ze_kernel_handle_t qkv_quant = nullptr, qkv_prefill = nullptr;
    ze_kernel_handle_t gu_w8 = nullptr, down_quant = nullptr;
    ze_kernel_handle_t norm_quant = nullptr, speed_attention = nullptr;
    void* activation_codes = nullptr;
    void* activation_scales = nullptr;
    bool prepared_mods = false;
    Device(int n, const std::string& dir);
    void* upload(const SafetensorsStore& store, const TensorView& t, void* dest = nullptr);
    void block(const Weights& dev, void* x, void* modulation, void* rope,
               bool precomputed = false, const Weights* next = nullptr);
};

int render(const std::filesystem::path& manifest, const std::filesystem::path& inputs,
           const std::string& kernels, const std::filesystem::path& output,
           const std::filesystem::path& capture, bool benchmark);
int denoise(const std::filesystem::path& manifest, const std::filesystem::path& capture,
            const std::string& kernels, const std::filesystem::path& output);

} // namespace xe2::imagegen
