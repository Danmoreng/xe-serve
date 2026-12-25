// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// L2-strip dequant-once dense EXL3 prefill: Level-Zero launch wrapper for kernels/exl3_dense_prefill_l2.cl.
//
// One call runs a whole dense projection part (fused or not) for a prefill chunk:
//   1. rotate + (INT8/INT4: per-group or per-row quantize) the activations with the input-prep kernels,
//   2. for every N-strip: decode the trellis weights once into an L2-resident VNNI scratch, then run one XMX GEMM
//      whose epilogue applies H128, svh and the zero-bias term and writes BF16 straight into the fused output
//      row (ldc / col_off), so multi-part projections need no staging copy.
// Any engine with EXL3 mul1 dense projections can use it (Qwen3 hybrid, Muse Glimmer, Gemma-4, Llama, Inkling-2):
// it only needs the canonical 128-K super-tile weight pack, suh / svh vectors and BF16 activations.

#include "exl3_dense_prefill_plan.hpp"
#include "l0_runtime.hpp"

#include <array>
#include <cstdlib>
#include <string>
#include <vector>

namespace xe2 {

struct Exl3DpKernels {
    ze_module_handle_t module = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates>  strip_i4{};   // b4, b5, b6, b7, b8, b10 (opt-in 0.5 B/wt)
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates>  strip_i8{};   // b4, b5, b6, b7, b8, b10
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> strip_f16{};  // b4 .. b16
    ze_kernel_handle_t gemm_i4       = nullptr;  // Local=512 g64 (FP16 Sx)
    ze_kernel_handle_t gemm_i4_g256  = nullptr;  // Local=512 g256 (4x pure-int32 DPAS/rescale + XMX/FPU overlap)
    ze_kernel_handle_t gemm_i4_g512  = nullptr;  // Local=512 g512 (8x pure-int32 DPAS/rescale, 734 TOPS)
    ze_kernel_handle_t gemm_i4_row   = nullptr;  // Local=512 per-row (0 rescales in K-loop, 734 TOPS)
    ze_kernel_handle_t gemm_i8       = nullptr;
    ze_kernel_handle_t gemm_i8_row   = nullptr;
    ze_kernel_handle_t gemm_f16      = nullptr;
    // Input prep kernels (INT4 & row-INT8 from exl3_dense_prefill_l2, optionally upgraded to 128-GRF twins from qwen4_exl3_decode128).
    ze_kernel_handle_t prep_i4               = nullptr;  // exl3_dp_actq_i4_g64
    ze_kernel_handle_t prep_i4_g256          = nullptr;  // exl3_input_had128_actq_i4_g256 (128-GRF) or exl3_dp_actq_i4_g256
    ze_kernel_handle_t prep_i4_g256_pair     = nullptr;  // exl3_input_had128_actq_i4_g256_pair (128-GRF dual Suh)
    ze_kernel_handle_t prep_silu_i4_g256     = nullptr;  // exl3_input_had128_silu_mul_actq_i4_g256 (128-GRF) or exl3_dp_silu_mul_actq_i4_g256
    ze_kernel_handle_t prep_silu_gu_i4_g256  = nullptr;  // exl3_input_had128_silu_mul_actq_i4_g256_gu (128-GRF) or exl3_dp_silu_mul_actq_i4_g256_gu
    ze_kernel_handle_t prep_i4_g512          = nullptr;  // exl3_dp_actq_i4_g512
    ze_kernel_handle_t prep_silu_i4_g512     = nullptr;  // exl3_dp_silu_mul_actq_i4_g512 (split Gate/Up)
    ze_kernel_handle_t prep_silu_gu_i4_g512  = nullptr;  // exl3_dp_silu_mul_actq_i4_g512_gu
    ze_kernel_handle_t prep_i4_row           = nullptr;  // exl3_input_had128_actq_i4_row (128-GRF) or exl3_dp_actq_i4_row
    ze_kernel_handle_t prep_i4_row_pair      = nullptr;  // exl3_input_had128_actq_i4_row_pair (128-GRF dual Suh)
    ze_kernel_handle_t prep_silu_i4_row      = nullptr;  // exl3_input_had128_silu_mul_actq_i4_row (128-GRF, Local=512) or exl3_dp_silu_mul_actq_i4_row (Local=512)
    ze_kernel_handle_t prep_silu_gu_i4_row   = nullptr;  // exl3_dp_silu_mul_actq_i4_row_gu_reg
    ze_kernel_handle_t prep_i8_row           = nullptr;  // exl3_input_had128_actq_row (128-GRF) or exl3_dp_actq_i8_row
    ze_kernel_handle_t prep_silu_i8_row      = nullptr;  // exl3_dp_silu_mul_actq_i8_row (256-GRF fallback)
    ze_kernel_handle_t prep_silu_i8_row_128  = nullptr;  // exl3_input_had128_silu_mul_actq_row (128-GRF + Scratch_f16)
    ze_kernel_handle_t prep_silu_gu_i8_row   = nullptr;  // exl3_dp_silu_mul_actq_i8_row_gu_reg (register-cached fused [M, 2K] layout)
    ze_kernel_handle_t prep_f16              = nullptr;  // exl3_input_had128_bf16
    ze_kernel_handle_t prep_i8               = nullptr;  // exl3_input_had128_actq_g128
    bool int4_enabled   = false;                         // opt-in via --prefill-precision int4 / --exl3-prefill-dtype int4 / XE_EXL3_DP_INT4=1 / XE_PREFILL_W4A4=1
    Exl3I4Mode i4_mode  = Exl3I4Mode::G256;              // selectable via XE_EXL3_I4_MODE=g256|g512|row|g64 (alias: XE_EXL3_DP_INT4_MODE)
    bool row_i8_enabled = false;                         // default-ON when kernels present; rollback via XE_NO_EXL3_ROW_I8=1
    int cores = kExl3DpCores;                            // Xe cores of the device = work-groups per GEMM wave (strip planner input)
    size_t max_strip_bytes = kExl3DpStripBytesMax;
    bool ready() const { return module != nullptr && gemm_f16 != nullptr; }
};

inline Exl3I4Mode exl3_dp_resolve_i4_mode(const Exl3DpKernels& k, int K) noexcept {
    if (k.i4_mode == Exl3I4Mode::Row && k.prep_i4_row != nullptr && k.gemm_i4_row != nullptr && K <= 65536) {
        return Exl3I4Mode::Row;
    }
    if (k.i4_mode == Exl3I4Mode::G512 && k.prep_i4_g512 != nullptr && k.gemm_i4_g512 != nullptr && (K % 512) == 0) {
        return Exl3I4Mode::G512;
    }
    if ((k.i4_mode == Exl3I4Mode::G256 || k.i4_mode == Exl3I4Mode::G512) &&
        k.prep_i4_g256 != nullptr && k.gemm_i4_g256 != nullptr && (K % 256) == 0) {
        return Exl3I4Mode::G256;
    }
    return Exl3I4Mode::G64;
}

inline Exl3I4Mode exl3_dp_active_i4_mode(const Exl3DpKernels& k, int K) noexcept {
    return exl3_dp_resolve_i4_mode(k, K);
}

// Device buffers shared by all projections of one engine (sized by the caller for its largest M and K).
struct Exl3DpScratch {
    void* strip = nullptr;  // >= exl3_dp_scratch_bytes()
    void* a_f16 = nullptr;  // [M, K] FP16 rotated activations (StripFp16)
    void* a_i8  = nullptr;  // [M, K] INT8 rotated activations (StripInt8) / [M, K/2] packed INT4 (StripInt4)
    void* sx    = nullptr;  // [K / 128, M] FP32 per-group scales (fits g128/g256/g512/row FP32 and g64 FP16)
    void* xhat  = nullptr;  // [M] FP32 sum of the dequantized rotated activations (StripInt8 / StripInt4)
};

struct Exl3DpPart {
    const void* x      = nullptr;  // [M, K] BF16 activations (the normalized hidden state)
    const void* suh    = nullptr;  // [K] FP16
    const void* w_pack = nullptr;  // canonical 128-K super-tile layout [(K/128) * 2 * bits2, N] uint32
    const void* svh    = nullptr;  // [N] FP16
    void*       out    = nullptr;  // BF16 output base; this part writes columns [col_off, col_off + N) of every row
    int M = 0, N = 0, K = 0, bits2 = 0;
    int ldc = 0;                   // output row pitch in elements (the fused projection width)
    int col_off = 0;               // first output column of this part
    int apply_h128 = 1;            // 1 for every dense projection (output Hadamard)
    int sx_stride = 0;             // row stride of Sx [G, sx_stride] for g256/g512 slicing (0 => M)
    bool prep_done = false;        // the scratch already holds this x rotated with this suh (same M, K, path)
    bool row_prep_done = false;    // the scratch already holds per-row/super-group INT8/INT4 (e.g. from fused SwiGLU prep)
};

inline Exl3DpKernels exl3_dp_load_kernels(L0Runtime& l0, const std::string& kernel_dir, bool want_i8,
                                          ze_kernel_handle_t prep_f16, ze_kernel_handle_t prep_i8,
                                          bool want_i4 = false) {
    Exl3DpKernels k;
    const bool load_i4 = want_i4 || exl3_dp_parse_int4_env(std::getenv("XE_EXL3_DP_INT4"),
                                                           std::getenv("XE_EXL3_PREFILL_DTYPE"),
                                                           std::getenv("XE_PREFILL_W4A4"));
    k.int4_enabled = load_i4;
    if (const char* force_i4_g64 = std::getenv("XE_EXL3_I4_G64");
        force_i4_g64 != nullptr && force_i4_g64[0] == '1' && force_i4_g64[1] == '\0') {
        k.i4_mode = Exl3I4Mode::G64;
    }
    if (const char* raw_mode = std::getenv("XE_EXL3_I4_MODE"); raw_mode != nullptr && raw_mode[0] != '\0') {
        k.i4_mode = exl3_dp_parse_int4_mode_env(raw_mode);
    } else if (const char* raw_alias = std::getenv("XE_EXL3_DP_INT4_MODE"); raw_alias != nullptr && raw_alias[0] != '\0') {
        k.i4_mode = exl3_dp_parse_int4_mode_env(raw_alias);
    }
    {
        ze_device_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        const bool have_props = zeDeviceGetProperties(l0.device_, &props) == ZE_RESULT_SUCCESS;
        if (have_props && props.numSlices > 0 && props.numSubslicesPerSlice > 0) {
            k.cores = static_cast<int>(props.numSlices * props.numSubslicesPerSlice);
        }
        uint32_t count = 0;
        size_t l2 = 0;
        if (zeDeviceGetCacheProperties(l0.device_, &count, nullptr) == ZE_RESULT_SUCCESS && count) {
            std::vector<ze_device_cache_properties_t> caches(count);
            for (auto& cache : caches) cache.stype = ZE_STRUCTURE_TYPE_DEVICE_CACHE_PROPERTIES;
            if (zeDeviceGetCacheProperties(l0.device_, &count, caches.data()) == ZE_RESULT_SUCCESS) {
                // Level Zero does not label cache levels. Use the largest, not the sum.
                for (const auto& cache : caches) l2 = std::max(l2, cache.cacheSize);
            }
        }
        k.max_strip_bytes = exl3_dp_default_max_strip_bytes(have_props ? props.deviceId : 0, l2);
    }
    // XE_EXL3_DP_STRIP_MB=<1..40> overrides the strip byte budget
    // (same-binary A/B rollback: XE_EXL3_DP_STRIP_MB=12 reproduces the legacy 12 MiB launch geometry exactly).
    if (const char* raw = std::getenv("XE_EXL3_DP_STRIP_MB")) {
        if (raw[0] == '\0') throw std::runtime_error("Fail-closed: XE_EXL3_DP_STRIP_MB is empty");
        long mb = 0;
        for (const char* c = raw; *c; ++c) {
            if (*c < '0' || *c > '9') throw std::runtime_error("Fail-closed: XE_EXL3_DP_STRIP_MB must be an integer MiB (got '" + std::string(raw) + "')");
            mb = mb * 10 + (*c - '0');
        }
        if (mb < 1 || mb > 40) throw std::runtime_error("Fail-closed: XE_EXL3_DP_STRIP_MB out of range 1..40 (got '" + std::string(raw) + "')");
        k.max_strip_bytes = static_cast<size_t>(mb) << 20;
    }
    k.module = l0.load_module(kernel_dir, "exl3_dense_prefill_l2", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    auto zero_spill = [](ze_kernel_handle_t h, const std::string& name) -> ze_kernel_handle_t {
        ze_kernel_properties_t zp{};
        zp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(zeKernelGetProperties(h, &zp), name.c_str());
        if (zp.spillMemSize != 0) {
            throw std::runtime_error("Fail-closed: EXL3 strip kernel " + name + " violated the 0-spill gate (spillMemSize=" +
                                     std::to_string(zp.spillMemSize) + ")");
        }
        return h;
    };
    static constexpr const char* kBitNames[kExl3NumAllBitrates] = {"b4", "b5", "b6", "b7", "b8", "b10", "b12", "b14", "b16"};
    for (size_t i = 0; i < k.strip_f16.size(); ++i) {
        const std::string nm = std::string("exl3_dp_strip_f16_") + kBitNames[i];
        k.strip_f16[i] = zero_spill(l0.get_kernel(k.module, nm), nm);
    }
    k.gemm_f16 = zero_spill(l0.get_kernel(k.module, "exl3_dp_gemm_f16"), "exl3_dp_gemm_f16");
    k.prep_f16 = prep_f16;
    if (want_i8) {
        for (size_t i = 0; i < k.strip_i8.size(); ++i) {
            const std::string nm = std::string("exl3_dp_strip_i8_") + kBitNames[i];
            k.strip_i8[i] = zero_spill(l0.get_kernel(k.module, nm), nm);
        }
        k.gemm_i8 = zero_spill(l0.get_kernel(k.module, "exl3_dp_gemm_i8"), "exl3_dp_gemm_i8");
        k.prep_i8 = prep_i8;
        const char* no_row = std::getenv("XE_NO_EXL3_ROW_I8");
        const bool disable_row = (no_row != nullptr && no_row[0] == '1' && no_row[1] == '\0');
        if (!disable_row) {
            ze_kernel_handle_t pr = l0.try_get_kernel(k.module, "exl3_dp_actq_i8_row");
            ze_kernel_handle_t gr = l0.try_get_kernel(k.module, "exl3_dp_gemm_i8_row");
            if (pr && gr) {
                k.prep_i8_row = zero_spill(pr, "exl3_dp_actq_i8_row");
                k.gemm_i8_row = zero_spill(gr, "exl3_dp_gemm_i8_row");
                k.row_i8_enabled = true;
                if (ze_kernel_handle_t sr = l0.try_get_kernel(k.module, "exl3_dp_silu_mul_actq_i8_row")) {
                    k.prep_silu_i8_row = zero_spill(sr, "exl3_dp_silu_mul_actq_i8_row");
                }
                if (ze_kernel_handle_t sg = l0.try_get_kernel(k.module, "exl3_dp_silu_mul_actq_i8_row_gu_reg")) {
                    k.prep_silu_gu_i8_row = zero_spill(sg, "exl3_dp_silu_mul_actq_i8_row_gu_reg");
                }
            }
        }
    }
    if (load_i4) {
        for (size_t i = 0; i < k.strip_i4.size(); ++i) {
            const std::string nm = std::string("exl3_dp_strip_i4_") + kBitNames[i];
            k.strip_i4[i] = zero_spill(l0.get_kernel(k.module, nm), nm);
        }
        k.prep_i4 = zero_spill(l0.get_kernel(k.module, "exl3_dp_actq_i4_g64"), "exl3_dp_actq_i4_g64");
        k.gemm_i4 = zero_spill(l0.get_kernel(k.module, "exl3_dp_gemm_i4_k64"), "exl3_dp_gemm_i4_k64");
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_actq_i4_g256")) {
            k.prep_i4_g256 = zero_spill(h, "exl3_dp_actq_i4_g256");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_silu_mul_actq_i4_g256")) {
            k.prep_silu_i4_g256 = zero_spill(h, "exl3_dp_silu_mul_actq_i4_g256");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_silu_mul_actq_i4_g256_gu")) {
            k.prep_silu_gu_i4_g256 = zero_spill(h, "exl3_dp_silu_mul_actq_i4_g256_gu");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_gemm_i4_g256")) {
            k.gemm_i4_g256 = zero_spill(h, "exl3_dp_gemm_i4_g256");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_actq_i4_g512")) {
            k.prep_i4_g512 = zero_spill(h, "exl3_dp_actq_i4_g512");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_silu_mul_actq_i4_g512")) {
            k.prep_silu_i4_g512 = zero_spill(h, "exl3_dp_silu_mul_actq_i4_g512");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_silu_mul_actq_i4_g512_gu")) {
            k.prep_silu_gu_i4_g512 = zero_spill(h, "exl3_dp_silu_mul_actq_i4_g512_gu");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_gemm_i4_g512")) {
            k.gemm_i4_g512 = zero_spill(h, "exl3_dp_gemm_i4_g512");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_actq_i4_row")) {
            k.prep_i4_row = zero_spill(h, "exl3_dp_actq_i4_row");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_silu_mul_actq_i4_row")) {
            k.prep_silu_i4_row = zero_spill(h, "exl3_dp_silu_mul_actq_i4_row");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_silu_mul_actq_i4_row_gu_reg")) {
            k.prep_silu_gu_i4_row = zero_spill(h, "exl3_dp_silu_mul_actq_i4_row_gu_reg");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(k.module, "exl3_dp_gemm_i4_row")) {
            k.gemm_i4_row = zero_spill(h, "exl3_dp_gemm_i4_row");
        }
    }
    return k;
}

// Optionally upgrade row/SwiGLU/W4A4 prep kernels to 128-GRF twins from qwen4_exl3_decode128 (2x occupancy, 0 B spill).
inline void exl3_dp_attach_decode128_prep(L0Runtime& l0, Exl3DpKernels& k, ze_module_handle_t mod_exl3_dec128) {
    if (mod_exl3_dec128 == nullptr) return;
    auto check0 = [](ze_kernel_handle_t h, const char* name) -> ze_kernel_handle_t {
        ze_kernel_properties_t zp{};
        zp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(zeKernelGetProperties(h, &zp), name);
        if (zp.spillMemSize != 0) {
            throw std::runtime_error(std::string("Fail-closed: ") + name + " violated 0-spill gate");
        }
        return h;
    };
    if (k.row_i8_enabled) {
        if (ze_kernel_handle_t h = l0.try_get_kernel(mod_exl3_dec128, "exl3_input_had128_actq_row")) {
            k.prep_i8_row = check0(h, "exl3_input_had128_actq_row");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(mod_exl3_dec128, "exl3_input_had128_silu_mul_actq_row")) {
            k.prep_silu_i8_row_128 = check0(h, "exl3_input_had128_silu_mul_actq_row");
        }
    }
    if (k.int4_enabled) {
        if (ze_kernel_handle_t h = l0.try_get_kernel(mod_exl3_dec128, "exl3_input_had128_actq_i4_g256")) {
            k.prep_i4_g256 = check0(h, "exl3_input_had128_actq_i4_g256");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(mod_exl3_dec128, "exl3_input_had128_actq_i4_g256_pair")) {
            k.prep_i4_g256_pair = check0(h, "exl3_input_had128_actq_i4_g256_pair");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(mod_exl3_dec128, "exl3_input_had128_silu_mul_actq_i4_g256")) {
            k.prep_silu_i4_g256 = check0(h, "exl3_input_had128_silu_mul_actq_i4_g256");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(mod_exl3_dec128, "exl3_input_had128_silu_mul_actq_i4_g256_gu")) {
            k.prep_silu_gu_i4_g256 = check0(h, "exl3_input_had128_silu_mul_actq_i4_g256_gu");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(mod_exl3_dec128, "exl3_input_had128_actq_i4_row")) {
            k.prep_i4_row = check0(h, "exl3_input_had128_actq_i4_row");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(mod_exl3_dec128, "exl3_input_had128_actq_i4_row_pair")) {
            k.prep_i4_row_pair = check0(h, "exl3_input_had128_actq_i4_row_pair");
        }
        if (ze_kernel_handle_t h = l0.try_get_kernel(mod_exl3_dec128, "exl3_input_had128_silu_mul_actq_i4_row")) {
            k.prep_silu_i4_row = check0(h, "exl3_input_had128_silu_mul_actq_i4_row");
        }
    }
}

// Runs one dense part end to end. path must be StripInt4, StripInt8, or StripFp16.
inline void exl3_dp_launch_part(L0Runtime& l0, const Exl3DpKernels& k, const Exl3DpScratch& s, Exl3DpPath path,
                                const Exl3DpPart& p) {
    if (path == Exl3DpPath::Legacy || !k.ready() || !exl3_dp_shape_ok(p.N, p.K) || p.M < 1) {
        throw std::runtime_error("Fail-closed: exl3_dp_launch_part without strip kernels or on an unsupported shape");
    }
    if (path == Exl3DpPath::StripInt8 && !p.row_prep_done && k.int4_enabled && k.gemm_i4 != nullptr && p.bits2 <= 10) {
        path = Exl3DpPath::StripInt4;
    }
    const bool i4 = path == Exl3DpPath::StripInt4;
    const bool i8 = path == Exl3DpPath::StripInt8;
    const int slot = (i4 || i8) ? exl3_dp_i8_slot(p.bits2) : exl3_dp_f16_slot(p.bits2);
    if (slot < 0) throw std::runtime_error("Fail-closed: exl3_dp_launch_part invalid bits2=" + std::to_string(p.bits2));
    ze_kernel_handle_t k_strip = i4 ? k.strip_i4[static_cast<size_t>(slot)]
                                    : (i8 ? k.strip_i8[static_cast<size_t>(slot)]
                                          : k.strip_f16[static_cast<size_t>(slot)]);
    if (k_strip == nullptr ||
        (i4 && (k.gemm_i4 == nullptr || k.prep_i4 == nullptr || s.a_i8 == nullptr || s.sx == nullptr || s.xhat == nullptr)) ||
        (i8 && (k.gemm_i8 == nullptr || k.prep_i8 == nullptr || s.a_i8 == nullptr || s.sx == nullptr || s.xhat == nullptr))) {
        throw std::runtime_error("Fail-closed: exl3_dp_launch_part strip kernels or scratch were not loaded / allocated");
    }
    const Exl3DpStripPlan plan = exl3_dp_plan_strips(p.N, p.K, path, p.M, k.cores, k.max_strip_bytes);
    if (plan.strip_bytes > exl3_dp_scratch_bytes()) {
        throw std::runtime_error("Fail-closed: exl3_dp_launch_part strip does not fit the scratch");
    }

    const Exl3I4Mode i4m = i4 ? exl3_dp_resolve_i4_mode(k, p.K) : Exl3I4Mode::G64;
    const bool use_row_i8 = i8 && k.row_i8_enabled && (!p.prep_done || p.row_prep_done) && p.K <= 65536;
    if (p.prep_done || p.row_prep_done) {
    } else if (i4) {
        ze_kernel_handle_t kp = k.prep_i4;
        if (i4m == Exl3I4Mode::Row)       kp = k.prep_i4_row;
        else if (i4m == Exl3I4Mode::G512) kp = k.prep_i4_g512;
        else if (i4m == Exl3I4Mode::G256) kp = k.prep_i4_g256;
        // Reuses s.a_i8 (at half width [M, K/2]) and s.sx (<= [K/128, M] FP32): 0 extra VRAM!
        l0.launch(kp, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else if (use_row_i8) {
        l0.launch(k.prep_i8_row, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else if (i8) {
        l0.launch(k.prep_i8, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else {
        l0.launch(k.prep_f16, (uint32_t)(p.K / 128), (uint32_t)p.M, 1u, 16u, 1u, 1u, p.x, p.suh, s.a_f16, p.M, p.K);
    }
    const uint32_t blk_groups = (uint32_t)((p.K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
    const uint32_t gy = (uint32_t)((p.M + kExl3DpWgTileM - 1) / kExl3DpWgTileM);
    ze_kernel_handle_t kg_i4_13 = (i4m == Exl3I4Mode::Row) ? k.gemm_i4_row : k.gemm_i4;
    ze_kernel_handle_t kg_i4_sx = (i4m == Exl3I4Mode::G512) ? k.gemm_i4_g512 : k.gemm_i4_g256;
    for (int n_begin = 0; n_begin < p.N; n_begin += plan.strip_cols) {
        const int n_cnt = std::min(plan.strip_cols, p.N - n_begin);
        l0.launch(k_strip, (uint32_t)((n_cnt + 127) / 128), blk_groups, 1u, 128u, 1u, 1u,
                  p.w_pack, s.strip, p.N, n_begin, n_cnt, p.K, kExl3DpBlocksPerItem);
        const uint32_t gx = (uint32_t)((n_cnt + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
        if (i4) {
            if (i4m == Exl3I4Mode::G256 || i4m == Exl3I4Mode::G512) {
                const int sx_stride = (p.sx_stride > 0) ? p.sx_stride : p.M;
                l0.launch(kg_i4_sx, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                          s.a_i8, s.sx, s.xhat, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128, sx_stride);
            } else {
                l0.launch(kg_i4_13, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                          s.a_i8, s.sx, s.xhat, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128);
            }
        } else if (use_row_i8) {
            l0.launch(k.gemm_i8_row, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      s.a_i8, s.sx, s.xhat, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128);
        } else if (i8) {
            l0.launch(k.gemm_i8, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      s.a_i8, s.sx, s.xhat, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128);
        } else {
            l0.launch(k.gemm_f16, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      s.a_f16, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128);
        }
    }
}

struct Exl3DpRowSlice {
    int begin = 0;
    int count = 0;
};

// Row-sliced dense EXL3 strip projection for TP=2 CCS/BCS P2P AllReduce / ReduceScatter overlap.
// When the whole projection fits in one strip (plan.num_strips == 1 — true for ALL Muse/Qwen3.8 projections in
// StripInt4 and all attention/GDN output projections in StripInt8), the trellis weight strip is decoded ONCE into
// s.strip and reused across every row slice with ZERO redundant dequantization.
//   prep_slice_fn(m0, cnt): optional custom per-slice activation prep (e.g., fused SwiGLU into s.a_i8/s.sx/s.xhat);
//                           return true if it prepped [m0, m0+cnt) at scratch offset 0, false to use standard prep.
//   on_slice_done(idx, m0, cnt): invoked immediately after slice idx's GEMM finishes on CCS (queues BCS P2P copy).
template <typename PrepSliceFn, typename OnSliceDoneFn>
inline void exl3_dp_launch_part_sliced(L0Runtime& l0, const Exl3DpKernels& k, const Exl3DpScratch& s, Exl3DpPath path,
                                       const Exl3DpPart& p, const std::vector<Exl3DpRowSlice>& slices,
                                       PrepSliceFn&& prep_slice_fn, OnSliceDoneFn&& on_slice_done) {
    if (slices.empty()) return;
    if (path == Exl3DpPath::Legacy || !k.ready() || !exl3_dp_shape_ok(p.N, p.K) || p.M < 1) {
        throw std::runtime_error("Fail-closed: exl3_dp_launch_part_sliced without strip kernels or on an unsupported shape");
    }
    if (path == Exl3DpPath::StripInt8 && !p.row_prep_done && k.int4_enabled && k.gemm_i4 != nullptr && p.bits2 <= 10) {
        path = Exl3DpPath::StripInt4;
    }
    const bool i4 = path == Exl3DpPath::StripInt4;
    const bool i8 = path == Exl3DpPath::StripInt8;
    const int slot = (i4 || i8) ? exl3_dp_i8_slot(p.bits2) : exl3_dp_f16_slot(p.bits2);
    if (slot < 0) throw std::runtime_error("Fail-closed: exl3_dp_launch_part_sliced invalid bits2=" + std::to_string(p.bits2));
    ze_kernel_handle_t k_strip = i4 ? k.strip_i4[static_cast<size_t>(slot)]
                                    : (i8 ? k.strip_i8[static_cast<size_t>(slot)]
                                          : k.strip_f16[static_cast<size_t>(slot)]);
    if (k_strip == nullptr ||
        (i4 && (k.gemm_i4 == nullptr || k.prep_i4 == nullptr || s.a_i8 == nullptr || s.sx == nullptr || s.xhat == nullptr)) ||
        (i8 && (k.gemm_i8 == nullptr || k.prep_i8 == nullptr || s.a_i8 == nullptr || s.sx == nullptr || s.xhat == nullptr))) {
        throw std::runtime_error("Fail-closed: exl3_dp_launch_part_sliced strip kernels or scratch were not loaded / allocated");
    }
    const Exl3DpStripPlan plan = exl3_dp_plan_strips(p.N, p.K, path, p.M, k.cores, k.max_strip_bytes);
    if (plan.strip_bytes > exl3_dp_scratch_bytes()) {
        throw std::runtime_error("Fail-closed: exl3_dp_launch_part_sliced strip does not fit the scratch");
    }

    const Exl3I4Mode i4m = i4 ? exl3_dp_resolve_i4_mode(k, p.K) : Exl3I4Mode::G64;
    const bool use_row_i8 = i8 && k.row_i8_enabled && (!p.prep_done || p.row_prep_done) && p.K <= 65536;
    ze_kernel_handle_t k_prep4 = k.prep_i4;
    if (i4m == Exl3I4Mode::Row)       k_prep4 = k.prep_i4_row;
    else if (i4m == Exl3I4Mode::G512) k_prep4 = k.prep_i4_g512;
    else if (i4m == Exl3I4Mode::G256) k_prep4 = k.prep_i4_g256;
    ze_kernel_handle_t k_gemm4_13 = (i4m == Exl3I4Mode::Row) ? k.gemm_i4_row : k.gemm_i4;
    ze_kernel_handle_t k_gemm4_sx = (i4m == Exl3I4Mode::G512) ? k.gemm_i4_g512 : k.gemm_i4_g256;
    const uint32_t blk_groups = (uint32_t)((p.K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);

    // Single-strip fast path: decode trellis weights ONCE into s.strip, then run per-slice GEMM + callback.
    if (plan.num_strips == 1) {
        l0.launch(k_strip, (uint32_t)((p.N + 127) / 128), blk_groups, 1u, 128u, 1u, 1u,
                  p.w_pack, s.strip, p.N, 0, p.N, p.K, kExl3DpBlocksPerItem);
        const uint32_t gx = (uint32_t)((p.N + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
        const bool can_slice_prepped = (p.prep_done || p.row_prep_done) &&
                                       (!i4 || i4m == Exl3I4Mode::Row || i4m == Exl3I4Mode::G256 || i4m == Exl3I4Mode::G512) &&
                                       (!i8 || use_row_i8);
        for (size_t si = 0; si < slices.size(); ++si) {
            const int m0  = slices[si].begin;
            const int cnt = slices[si].count;
            if (cnt <= 0) continue;
            void* a_ptr    = nullptr;
            void* sx_ptr   = s.sx;
            void* xhat_ptr = s.xhat;
            if (can_slice_prepped) {
                if (i4) {
                    a_ptr    = static_cast<uint8_t*>(s.a_i8) + (size_t)m0 * (size_t)(p.K / 2);
                    sx_ptr   = static_cast<float*>(s.sx) + (size_t)m0;
                    xhat_ptr = static_cast<float*>(s.xhat) + (size_t)m0;
                } else if (use_row_i8) {
                    a_ptr    = static_cast<uint8_t*>(s.a_i8) + (size_t)m0 * (size_t)p.K;
                    sx_ptr   = static_cast<float*>(s.sx) + (size_t)m0;
                    xhat_ptr = static_cast<float*>(s.xhat) + (size_t)m0;
                } else {
                    a_ptr = static_cast<uint8_t*>(s.a_f16) + (size_t)m0 * (size_t)p.K * sizeof(uint16_t);
                }
            } else if (prep_slice_fn(m0, cnt)) {
                a_ptr = (i4 || i8) ? s.a_i8 : s.a_f16;
            } else {
                const void* x_s = static_cast<const uint8_t*>(p.x) + (size_t)m0 * (size_t)p.K * sizeof(uint16_t);
                if (i4) {
                    l0.launch(k_prep4, (uint32_t)cnt, 1u, 1u, 128u, 1u, 1u, x_s, p.suh, s.a_i8, s.sx, s.xhat, cnt, p.K);
                    a_ptr = s.a_i8;
                } else if (use_row_i8) {
                    l0.launch(k.prep_i8_row, (uint32_t)cnt, 1u, 1u, 128u, 1u, 1u, x_s, p.suh, s.a_i8, s.sx, s.xhat, cnt, p.K);
                    a_ptr = s.a_i8;
                } else if (i8) {
                    l0.launch(k.prep_i8, (uint32_t)cnt, 1u, 1u, 128u, 1u, 1u, x_s, p.suh, s.a_i8, s.sx, s.xhat, cnt, p.K);
                    a_ptr = s.a_i8;
                } else {
                    l0.launch(k.prep_f16, (uint32_t)(p.K / 128), (uint32_t)cnt, 1u, 16u, 1u, 1u, x_s, p.suh, s.a_f16, cnt, p.K);
                    a_ptr = s.a_f16;
                }
            }
            void* out_s = static_cast<uint8_t*>(p.out) + (size_t)m0 * (size_t)p.ldc * sizeof(uint16_t);
            const uint32_t gy = (uint32_t)((cnt + kExl3DpWgTileM - 1) / kExl3DpWgTileM);
            if (i4) {
                if (i4m == Exl3I4Mode::G256 || i4m == Exl3I4Mode::G512) {
                    const int sx_stride = can_slice_prepped ? ((p.sx_stride > 0) ? p.sx_stride : p.M) : cnt;
                    l0.launch(k_gemm4_sx, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                              a_ptr, sx_ptr, xhat_ptr, s.strip, p.svh, out_s, cnt, p.N, p.K, 0, p.ldc, p.col_off, p.apply_h128, sx_stride);
                } else {
                    l0.launch(k_gemm4_13, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                              a_ptr, sx_ptr, xhat_ptr, s.strip, p.svh, out_s, cnt, p.N, p.K, 0, p.ldc, p.col_off, p.apply_h128);
                }
            } else if (use_row_i8) {
                l0.launch(k.gemm_i8_row, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                          a_ptr, sx_ptr, xhat_ptr, s.strip, p.svh, out_s, cnt, p.N, p.K, 0, p.ldc, p.col_off, p.apply_h128);
            } else if (i8) {
                l0.launch(k.gemm_i8, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                          a_ptr, sx_ptr, xhat_ptr, s.strip, p.svh, out_s, cnt, p.N, p.K, 0, p.ldc, p.col_off, p.apply_h128);
            } else {
                l0.launch(k.gemm_f16, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                          a_ptr, s.strip, p.svh, out_s, cnt, p.N, p.K, 0, p.ldc, p.col_off, p.apply_h128);
            }
            on_slice_done(si, m0, cnt);
        }
        return;
    }

    // Multi-strip fallback: still slice along M so slice i's BCS P2P copy overlaps slice i+1's compute.
    for (size_t si = 0; si < slices.size(); ++si) {
        const int m0  = slices[si].begin;
        const int cnt = slices[si].count;
        if (cnt <= 0) continue;
        Exl3DpPart sp_part = p;
        sp_part.M = cnt;
        sp_part.out = static_cast<uint8_t*>(p.out) + (size_t)m0 * (size_t)p.ldc * sizeof(uint16_t);
        if (prep_slice_fn(m0, cnt)) {
            sp_part.x = nullptr;
            sp_part.prep_done = true;
            sp_part.row_prep_done = use_row_i8;
        } else {
            sp_part.x = static_cast<const uint8_t*>(p.x) + (size_t)m0 * (size_t)p.K * sizeof(uint16_t);
            sp_part.prep_done = false;
            sp_part.row_prep_done = false;
        }
        exl3_dp_launch_part(l0, k, s, path, sp_part);
        on_slice_done(si, m0, cnt);
    }
}

}  // namespace xe2
