// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// L2-strip dequant-once dense EXL3 prefill: Level-Zero launch wrapper for kernels/exl3_dense_prefill_l2.cl.
//
// One call runs a whole dense projection part (fused or not) for a prefill chunk:
//   1. rotate + (INT8: per-128-group quantize) the activations with the existing input-prep kernels,
//   2. for every N-strip: decode the trellis weights once into an L2-resident VNNI scratch, then run one XMX GEMM
//      whose epilogue applies H128, svh and the INT8 zero-bias term and writes BF16 straight into the fused output
//      row (ldc / col_off), so multi-part projections need no staging copy.
// Any engine with EXL3 mul1 dense projections can use it (Qwen3 hybrid today; Gemma-4 / Llama / Inkling-2 later):
// it only needs the canonical 128-K super-tile weight pack, suh / svh vectors and BF16 activations.

#include "exl3_dense_prefill_plan.hpp"
#include "l0_runtime.hpp"

#include <array>
#include <cstdlib>
#include <string>
#include <vector>

namespace xe2 {

enum class Exl3DpI4Mode : int {
    G64  = 0,
    G128 = 1,
    Row  = 2,
    G256 = 3,
};

struct Exl3DpKernels {
    ze_module_handle_t module = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates>  strip_i4{};   // b4, b5, b6, b7, b8, b10 (opt-in 0.5 B/wt)
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates>  strip_i8{};   // b4, b5, b6, b7, b8, b10
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> strip_f16{};  // b4 .. b16
    ze_kernel_handle_t gemm_i4      = nullptr;  // exl3_dp_gemm_i4_k64
    ze_kernel_handle_t gemm_i4_g128 = nullptr;  // exl3_dp_gemm_i4_g128
    ze_kernel_handle_t gemm_i4_g256 = nullptr;  // exl3_dp_gemm_i4_g256 (with sx_stride)
    ze_kernel_handle_t gemm_i4_row  = nullptr;  // exl3_dp_gemm_i4_row
    ze_kernel_handle_t gemm_i8      = nullptr;
    ze_kernel_handle_t gemm_i8_row  = nullptr;
    ze_kernel_handle_t gemm_f16     = nullptr;
    // Input prep kernels (prep_i4/prep_i8_row from exl3_dense_prefill_l2; prep_f16/prep_i8/g256 from qwen4_exl3_decode128).
    ze_kernel_handle_t prep_i4               = nullptr;  // exl3_dp_actq_i4_g64
    ze_kernel_handle_t prep_i4_g128          = nullptr;  // exl3_dp_actq_i4_g128
    ze_kernel_handle_t prep_i4_g256          = nullptr;  // exl3_input_had128_actq_i4_g256 (128-GRF 1-pass)
    ze_kernel_handle_t prep_i4_g256_pair     = nullptr;  // exl3_input_had128_actq_i4_g256_pair (128-GRF 1-pass dual)
    ze_kernel_handle_t prep_silu_i4_g256     = nullptr;  // exl3_input_had128_silu_mul_actq_i4_g256 (128-GRF 1-pass)
    ze_kernel_handle_t prep_i4_row           = nullptr;  // exl3_dp_actq_i4_row
    ze_kernel_handle_t prep_silu_i4_row      = nullptr;  // exl3_dp_silu_mul_actq_i4_row
    ze_kernel_handle_t prep_i8_row           = nullptr;  // exl3_input_had128_actq_row (128-GRF) or exl3_dp_actq_i8_row
    ze_kernel_handle_t prep_silu_i8_row      = nullptr;  // exl3_dp_silu_mul_actq_i8_row (256-GRF fallback)
    ze_kernel_handle_t prep_silu_i8_row_128  = nullptr;  // exl3_input_had128_silu_mul_actq_row (128-GRF + Scratch_f16)
    ze_kernel_handle_t prep_silu_gu_i8_row   = nullptr;  // exl3_dp_silu_mul_actq_i8_row_gu_reg (register-cached fused [M, 2K] layout)
    ze_kernel_handle_t prep_f16              = nullptr;  // exl3_input_had128_bf16
    ze_kernel_handle_t prep_i8               = nullptr;  // exl3_input_had128_actq_g128
    bool int4_enabled    = false;               // opt-in via XE_EXL3_DP_INT4=1 or want_i4
    bool auto_promote_i4 = true;                // false keeps StripInt8 unless caller explicitly selects StripInt4
    bool row_i8_enabled  = false;               // default-ON when kernels present; rollback via XE_NO_EXL3_ROW_I8=1
    bool i4_mode_pinned  = false;               // true when XE_EXL3_DP_I4_MODE explicitly set by user
    Exl3DpI4Mode i4_mode = Exl3DpI4Mode::G128;  // override via XE_EXL3_DP_I4_MODE=row|g256|g128|g64
    int cores = kExl3DpCores;                   // Xe cores of the device = work-groups per GEMM wave (strip planner input)
    size_t max_strip_bytes = kExl3DpStripBytesMax;
    bool ready() const { return module != nullptr && gemm_f16 != nullptr; }
};

// Device buffers shared by all projections of one engine (sized by the caller for its largest M and K).
struct Exl3DpScratch {
    void* strip = nullptr;  // >= exl3_dp_scratch_bytes()
    void* a_f16 = nullptr;  // [M, K] FP16 rotated activations (StripFp16)
    void* a_i8  = nullptr;  // [M, K] INT8 rotated activations (StripInt8)
    void* sx    = nullptr;  // [K / 128, M] FP32 per-group scales (StripInt8)
    void* xhat  = nullptr;  // [M] FP32 sum of the dequantized rotated activations (StripInt8)
};

struct Exl3DpPart {
    const void* x      = nullptr;  // [M, K] BF16 activations (the normalized hidden state)
    const void* suh    = nullptr;  // [K] FP16
    const void* w_pack = nullptr;  // canonical 128-K super-tile layout [(K/128) * 2 * bits2, N] uint32
    const void* svh    = nullptr;  // [N] FP16
    void*       out    = nullptr;  // BF16 output base; this part writes columns [col_off, col_off + N) of every row
    int M = 0, N = 0, K = 0, bits2 = 0;
    int ldc = 0;                    // output row pitch in elements (the fused projection width)
    int col_off = 0;                // first output column of this part
    int apply_h128 = 1;             // 1 for every dense projection (output Hadamard)
    int sx_stride = 0;              // optional Sx_h row stride for g256 (0 -> M)
    bool prep_done = false;         // the scratch already holds this x rotated with this suh (same M, K, path)
    bool row_prep_done = false;     // the scratch already holds per-row INT8 (e.g. from fused SwiGLU prep)
    bool i4_row_prep_done = false;  // the scratch already holds per-row INT4 (e.g. from fused SwiGLU/attn-gate prep)
    bool i4_g256_prep_done = false; // the scratch already holds per-256-group INT4 (from paired/fused g256 prep)
};

inline Exl3DpKernels exl3_dp_load_kernels(L0Runtime& l0, const std::string& kernel_dir, bool want_i8,
                                          ze_kernel_handle_t prep_f16, ze_kernel_handle_t prep_i8,
                                          bool want_i4 = false, bool auto_promote_i4 = true) {
    Exl3DpKernels k;
    const bool load_i4 = want_i4 || exl3_dp_parse_int4_env(std::getenv("XE_EXL3_DP_INT4"),
                                                           std::getenv("XE_EXL3_PREFILL_DTYPE"));
    k.int4_enabled = load_i4;
    k.auto_promote_i4 = auto_promote_i4 && load_i4;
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
        if (ze_kernel_handle_t pg128 = l0.try_get_kernel(k.module, "exl3_dp_actq_i4_g128")) {
            if (ze_kernel_handle_t gg128 = l0.try_get_kernel(k.module, "exl3_dp_gemm_i4_g128")) {
                k.prep_i4_g128 = zero_spill(pg128, "exl3_dp_actq_i4_g128");
                k.gemm_i4_g128 = zero_spill(gg128, "exl3_dp_gemm_i4_g128");
            }
        }
        if (ze_kernel_handle_t gg256 = l0.try_get_kernel(k.module, "exl3_dp_gemm_i4_g256")) {
            k.gemm_i4_g256 = zero_spill(gg256, "exl3_dp_gemm_i4_g256");
        }
        if (ze_kernel_handle_t pr4 = l0.try_get_kernel(k.module, "exl3_dp_actq_i4_row")) {
            if (ze_kernel_handle_t gr4 = l0.try_get_kernel(k.module, "exl3_dp_gemm_i4_row")) {
                k.prep_i4_row = zero_spill(pr4, "exl3_dp_actq_i4_row");
                k.gemm_i4_row = zero_spill(gr4, "exl3_dp_gemm_i4_row");
                if (ze_kernel_handle_t sr4 = l0.try_get_kernel(k.module, "exl3_dp_silu_mul_actq_i4_row")) {
                    k.prep_silu_i4_row = zero_spill(sr4, "exl3_dp_silu_mul_actq_i4_row");
                }
            }
        }
        k.i4_mode = (k.gemm_i4_g128 != nullptr) ? Exl3DpI4Mode::G128 : Exl3DpI4Mode::G64;
        if (const char* mraw = std::getenv("XE_EXL3_DP_I4_MODE")) {
            const std::string ms(mraw);
            k.i4_mode_pinned = true;
            if (ms == "row") {
                if (k.gemm_i4_row == nullptr) throw std::runtime_error("Fail-closed: XE_EXL3_DP_I4_MODE=row requested without exl3_dp_gemm_i4_row");
                k.i4_mode = Exl3DpI4Mode::Row;
            } else if (ms == "g256") {
                if (k.gemm_i4_g256 == nullptr) throw std::runtime_error("Fail-closed: XE_EXL3_DP_I4_MODE=g256 requested without exl3_dp_gemm_i4_g256");
                k.i4_mode = Exl3DpI4Mode::G256;
            } else if (ms == "g128") {
                if (k.gemm_i4_g128 == nullptr) throw std::runtime_error("Fail-closed: XE_EXL3_DP_I4_MODE=g128 requested without exl3_dp_gemm_i4_g128");
                k.i4_mode = Exl3DpI4Mode::G128;
            } else if (ms == "g64") {
                k.i4_mode = Exl3DpI4Mode::G64;
            } else {
                throw std::runtime_error("Fail-closed: XE_EXL3_DP_I4_MODE must be row|g256|g128|g64 (got '" + ms + "')");
            }
        }
    }
    return k;
}

// Optionally upgrade row/SwiGLU/g256 prep kernels to 128-GRF twins from qwen4_exl3_decode128 (2x occupancy, 0 B spill).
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
        if (!k.i4_mode_pinned && k.gemm_i4_g256 != nullptr && k.prep_i4_g256 != nullptr) {
            k.i4_mode = Exl3DpI4Mode::G256;
        }
    }
}

// Runs one dense part end to end. path must be StripInt4, StripInt8, or StripFp16.
inline void exl3_dp_launch_part(L0Runtime& l0, const Exl3DpKernels& k, const Exl3DpScratch& s, Exl3DpPath path,
                                const Exl3DpPart& p) {
    if (path == Exl3DpPath::Legacy || !k.ready() || !exl3_dp_shape_ok(p.N, p.K) || p.M < 1) {
        throw std::runtime_error("Fail-closed: exl3_dp_launch_part without strip kernels or on an unsupported shape");
    }
    if (path == Exl3DpPath::StripInt8 && k.int4_enabled && k.auto_promote_i4 && !p.prep_done && !p.row_prep_done && k.gemm_i4 != nullptr && p.bits2 <= 10) {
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

    const bool use_row_i4  = i4 && k.gemm_i4_row != nullptr && (p.i4_row_prep_done || (k.i4_mode == Exl3DpI4Mode::Row && !p.prep_done && !p.i4_g256_prep_done));
    const bool use_g256_i4 = i4 && !use_row_i4 && k.gemm_i4_g256 != nullptr && (p.K % 256 == 0) &&
                             (p.i4_g256_prep_done || (k.i4_mode == Exl3DpI4Mode::G256 && k.prep_i4_g256 != nullptr && !p.prep_done));
    const bool use_g128_i4 = i4 && !use_row_i4 && !use_g256_i4 && k.gemm_i4_g128 != nullptr &&
                             (k.i4_mode == Exl3DpI4Mode::G128 || k.i4_mode == Exl3DpI4Mode::G256);
    const bool use_row_i8  = i8 && k.row_i8_enabled && (!p.prep_done || p.row_prep_done) && p.K <= 65536;
    if (p.prep_done || p.row_prep_done || p.i4_row_prep_done || p.i4_g256_prep_done) {
    } else if (use_row_i4) {
        l0.launch(k.prep_i4_row, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else if (use_g256_i4) {
        l0.launch(k.prep_i4_g256, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else if (use_g128_i4) {
        l0.launch(k.prep_i4_g128, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else if (i4) {
        // Reuses s.a_i8 (at half width [M, K/2]) and s.sx (exact byte match via FP16 [K/64, M]): 0 extra VRAM!
        l0.launch(k.prep_i4, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else if (use_row_i8) {
        l0.launch(k.prep_i8_row, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else if (i8) {
        l0.launch(k.prep_i8, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else {
        l0.launch(k.prep_f16, (uint32_t)(p.K / 128), (uint32_t)p.M, 1u, 16u, 1u, 1u, p.x, p.suh, s.a_f16, p.M, p.K);
    }
    const uint32_t blk_groups = (uint32_t)((p.K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
    const uint32_t gy = (uint32_t)((p.M + kExl3DpWgTileM - 1) / kExl3DpWgTileM);
    const int sx_s = (p.sx_stride > 0) ? p.sx_stride : p.M;
    for (int n_begin = 0; n_begin < p.N; n_begin += plan.strip_cols) {
        const int n_cnt = std::min(plan.strip_cols, p.N - n_begin);
        l0.launch(k_strip, (uint32_t)((n_cnt + 127) / 128), blk_groups, 1u, 128u, 1u, 1u,
                  p.w_pack, s.strip, p.N, n_begin, n_cnt, p.K, kExl3DpBlocksPerItem);
        const uint32_t gx = (uint32_t)((n_cnt + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
        if (use_row_i4) {
            l0.launch(k.gemm_i4_row, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      s.a_i8, s.sx, s.xhat, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128);
        } else if (use_g256_i4) {
            l0.launch(k.gemm_i4_g256, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      s.a_i8, s.sx, s.xhat, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128, sx_s);
        } else if (use_g128_i4) {
            l0.launch(k.gemm_i4_g128, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      s.a_i8, s.sx, s.xhat, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128);
        } else if (i4) {
            l0.launch(k.gemm_i4, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      s.a_i8, s.sx, s.xhat, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128);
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

// Single-strip row-sliced GEMM launcher: dequantizes the weight matrix ONCE into s.strip, then runs the GEMM
// over aligned row slices [r0, r0 + nr) and invokes on_slice(r0, nr) after each slice (enabling zero-bubble
// CCS+BCS async P2P AllReduce overlap for TP=2 o_proj and mlp_down!). Returns false if the projection does not
// fit in a single strip or uses a scale layout that does not support zero-copy row slicing.
template <typename OnSlice>
inline bool exl3_dp_launch_single_strip_sliced(
    L0Runtime& l0, const Exl3DpKernels& k, const Exl3DpScratch& s, Exl3DpPath path,
    const Exl3DpPart& p, int slice_rows, OnSlice&& on_slice
) {
    if (path == Exl3DpPath::Legacy || !k.ready() || !exl3_dp_shape_ok(p.N, p.K) || p.M <= slice_rows) return false;
    if (slice_rows < kExl3DpWgTileM || (slice_rows % kExl3DpWgTileM) != 0) return false;
    if (path == Exl3DpPath::StripInt8 && k.int4_enabled && k.auto_promote_i4 && !p.prep_done && !p.row_prep_done &&
        k.gemm_i4 != nullptr && p.bits2 <= 10) {
        path = Exl3DpPath::StripInt4;
    }
    const bool i4 = path == Exl3DpPath::StripInt4;
    const bool i8 = path == Exl3DpPath::StripInt8;
    if (!i4 && !i8) return false;
    const int slot = exl3_dp_i8_slot(p.bits2);
    if (slot < 0) return false;
    ze_kernel_handle_t k_strip = i4 ? k.strip_i4[static_cast<size_t>(slot)] : k.strip_i8[static_cast<size_t>(slot)];
    if (k_strip == nullptr || s.a_i8 == nullptr || s.sx == nullptr || s.xhat == nullptr) return false;

    const Exl3DpStripPlan plan = exl3_dp_plan_strips(p.N, p.K, path, p.M, k.cores, k.max_strip_bytes);
    if (plan.num_strips != 1 || plan.strip_bytes > exl3_dp_scratch_bytes()) return false;

    const bool use_row_i4  = i4 && k.gemm_i4_row != nullptr && (p.i4_row_prep_done || (k.i4_mode == Exl3DpI4Mode::Row && !p.prep_done && !p.i4_g256_prep_done));
    const bool use_g256_i4 = i4 && !use_row_i4 && k.gemm_i4_g256 != nullptr && (p.K % 256 == 0) &&
                             (p.i4_g256_prep_done || (k.i4_mode == Exl3DpI4Mode::G256 && k.prep_i4_g256 != nullptr && !p.prep_done));
    const bool use_row_i8  = i8 && k.row_i8_enabled && (!p.prep_done || p.row_prep_done) && p.K <= 65536;
    if (!use_row_i4 && !use_g256_i4 && !use_row_i8) return false;

    if (p.prep_done || p.row_prep_done || p.i4_row_prep_done || p.i4_g256_prep_done) {
    } else if (use_row_i4) {
        l0.launch(k.prep_i4_row, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else if (use_g256_i4) {
        l0.launch(k.prep_i4_g256, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else {
        l0.launch(k.prep_i8_row, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    }

    const uint32_t blk_groups = (uint32_t)((p.K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
    l0.launch(k_strip, (uint32_t)((p.N + 127) / 128), blk_groups, 1u, 128u, 1u, 1u,
              p.w_pack, s.strip, p.N, 0, p.N, p.K, kExl3DpBlocksPerItem);

    const uint32_t gx = (uint32_t)((p.N + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
    const int sx_s = (p.sx_stride > 0) ? p.sx_stride : p.M;
    for (int r0 = 0; r0 < p.M; r0 += slice_rows) {
        const int nr = std::min(slice_rows, p.M - r0);
        const uint32_t gy = (uint32_t)((nr + kExl3DpWgTileM - 1) / kExl3DpWgTileM);
        const void* a_ptr    = static_cast<const uint8_t*>(s.a_i8) + (size_t)r0 * (size_t)(i4 ? (p.K / 2) : p.K);
        const void* sx_ptr   = static_cast<const uint8_t*>(s.sx) + (size_t)r0 * (use_g256_i4 ? sizeof(uint16_t) : sizeof(float));
        const void* xhat_ptr = static_cast<const uint8_t*>(s.xhat) + (size_t)r0 * sizeof(float);
        void*       out_ptr  = static_cast<uint8_t*>(p.out) + (size_t)r0 * (size_t)p.ldc * sizeof(uint16_t);
        if (use_g256_i4) {
            l0.launch(k.gemm_i4_g256, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      a_ptr, sx_ptr, xhat_ptr, s.strip, p.svh, out_ptr, nr, p.N, p.K, 0, p.ldc, p.col_off, p.apply_h128, sx_s);
        } else if (use_row_i4) {
            l0.launch(k.gemm_i4_row, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      a_ptr, sx_ptr, xhat_ptr, s.strip, p.svh, out_ptr, nr, p.N, p.K, 0, p.ldc, p.col_off, p.apply_h128);
        } else {
            l0.launch(k.gemm_i8_row, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      a_ptr, sx_ptr, xhat_ptr, s.strip, p.svh, out_ptr, nr, p.N, p.K, 0, p.ldc, p.col_off, p.apply_h128);
        }
        on_slice(r0, nr);
    }
    return true;
}

}  // namespace xe2
