// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstring>
#include <stdexcept>
#include <string>

namespace xe2 {

// =========================================================================
// --exl3-prefill-dtype Policy (auto | int8 | fp16)
// =========================================================================

enum class Exl3PrefillDtype {
    Auto = 0, // Routed MoE & Gemma-4: exact FP16 DPAS (Gemma-4 uses exact FP16 L2-strip at M >= 1536).
              // Dense EXL3 on Qwen3 hybrid & Llama (exl3_dense_prefill_plan.hpp): INT8 L2-strip prefill for bits2 <= 10, exact FP16 above.
    Int8 = 1, // Zero-Bias INT8 (W8 x g128 A8) for all bits2 <= 10 (K <= 5); exact FP16 for bits2 >= 12 and lm_head
    Fp16 = 2  // Exact FP16 DPAS everywhere
};

inline const char* exl3_prefill_dtype_name(Exl3PrefillDtype d) noexcept {
    switch (d) {
        case Exl3PrefillDtype::Auto: return "auto";
        case Exl3PrefillDtype::Int8: return "int8";
        case Exl3PrefillDtype::Fp16: return "fp16";
    }
    return "auto";
}

inline Exl3PrefillDtype parse_exl3_prefill_dtype(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "auto") == 0) {
        return Exl3PrefillDtype::Auto;
    }
    if (std::strcmp(raw, "int8") == 0) return Exl3PrefillDtype::Int8;
    if (std::strcmp(raw, "fp16") == 0) return Exl3PrefillDtype::Fp16;
    if (std::strcmp(raw, "int4") == 0 || std::strcmp(raw, "INT4") == 0 ||
        std::strcmp(raw, "w4a4") == 0 || std::strcmp(raw, "W4A4") == 0) {
        throw std::runtime_error(
            "Fail-closed: --exl3-prefill-dtype / XE_EXL3_PREFILL_DTYPE '" + std::string(raw) +
            "' is unsupported (lossy INT4/W4A4 activation quantization was removed; use auto, int8, or fp16)");
    }
    throw std::runtime_error(
        "Fail-closed: --exl3-prefill-dtype / XE_EXL3_PREFILL_DTYPE must be auto, int8, or fp16 (got '" +
        std::string(raw) + "')");
}

// =========================================================================
// Global --prefill-precision Policy (auto | bf16 | int8)
// =========================================================================

enum class PrefillPrecision {
    Auto = 0, // Engine default (BF16/FP16 on BF16 models; Zero-Bias INT8 on <=5 bpw EXL3)
    Bf16 = 1, // Force exact BF16/FP16 prefill everywhere
    Int8 = 2  // 367 TOPS s8 x s8 INT8 prefill (L2-strip on BF16 models, direct s8xs8 on native INT8, W8A8 on EXL3)
};

inline const char* prefill_precision_name(PrefillPrecision p) noexcept {
    switch (p) {
        case PrefillPrecision::Auto: return "auto";
        case PrefillPrecision::Bf16: return "bf16";
        case PrefillPrecision::Int8: return "int8";
    }
    return "auto";
}

inline PrefillPrecision parse_prefill_precision(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "auto") == 0) {
        return PrefillPrecision::Auto;
    }
    if (std::strcmp(raw, "bf16") == 0) return PrefillPrecision::Bf16;
    if (std::strcmp(raw, "int8") == 0) return PrefillPrecision::Int8;
    if (std::strcmp(raw, "int4") == 0 || std::strcmp(raw, "INT4") == 0 ||
        std::strcmp(raw, "w4a4") == 0 || std::strcmp(raw, "W4A4") == 0) {
        throw std::runtime_error(
            "Fail-closed: --prefill-precision / XE_PREFILL_PRECISION '" + std::string(raw) +
            "' is unsupported (lossy INT4/W4A4 activation quantization was removed; use auto, bf16, or int8)");
    }
    throw std::runtime_error(
        "Fail-closed: --prefill-precision / XE_PREFILL_PRECISION must be auto, bf16, or int8 (got '" +
        std::string(raw) + "')");
}

inline Exl3PrefillDtype prefill_precision_to_exl3_dtype(PrefillPrecision p) noexcept {
    switch (p) {
        case PrefillPrecision::Auto: return Exl3PrefillDtype::Auto;
        case PrefillPrecision::Bf16: return Exl3PrefillDtype::Fp16;
        case PrefillPrecision::Int8: return Exl3PrefillDtype::Int8;
    }
    return Exl3PrefillDtype::Auto;
}

inline constexpr bool xefitq_prefill_uses_int8(Exl3PrefillDtype policy, bool is_gemma4_12b) noexcept {
    if (policy == Exl3PrefillDtype::Fp16) return false;
    if (policy == Exl3PrefillDtype::Int8) return true;
    return !is_gemma4_12b;
}

inline bool xefitq_prefill_uses_int8(PrefillPrecision policy, bool is_gemma4_12b) noexcept {
    return xefitq_prefill_uses_int8(prefill_precision_to_exl3_dtype(policy), is_gemma4_12b);
}

}  // namespace xe2
