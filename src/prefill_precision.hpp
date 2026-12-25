// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstring>
#include <stdexcept>
#include <string>

namespace xe2 {

// =========================================================================
// --exl3-prefill-dtype Policy (auto | int8 | int4 | fp16)
// =========================================================================

enum class Exl3PrefillDtype {
    Auto = 0, // Routed MoE & Gemma-4: exact FP16 DPAS (Gemma-4 uses exact FP16 L2-strip at M >= 1536).
              // Dense EXL3 on Qwen3 hybrid & Llama (exl3_dense_prefill_plan.hpp): INT8 L2-strip prefill for bits2 <= 10, exact FP16 above.
    Int8 = 1, // Zero-Bias INT8 (W8 x g128 A8) for all bits2 <= 10 (K <= 5); exact FP16 for bits2 >= 12 and lm_head
    Fp16 = 2, // Exact FP16 DPAS everywhere
    Int4 = 3  // Opt-in 734 TOPS INT4xINT4 DPAS (K=64) L2-strip for dense projections bits2 <= 10 (falls back to Int8/Fp16 elsewhere)
};

inline const char* exl3_prefill_dtype_name(Exl3PrefillDtype d) noexcept {
    switch (d) {
        case Exl3PrefillDtype::Auto: return "auto";
        case Exl3PrefillDtype::Int8: return "int8";
        case Exl3PrefillDtype::Fp16: return "fp16";
        case Exl3PrefillDtype::Int4: return "int4";
    }
    return "auto";
}

inline Exl3PrefillDtype parse_exl3_prefill_dtype(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "auto") == 0) {
        return Exl3PrefillDtype::Auto;
    }
    if (std::strcmp(raw, "int8") == 0) return Exl3PrefillDtype::Int8;
    if (std::strcmp(raw, "int4") == 0) return Exl3PrefillDtype::Int4;
    if (std::strcmp(raw, "fp16") == 0) return Exl3PrefillDtype::Fp16;
    throw std::runtime_error(
        "Fail-closed: --exl3-prefill-dtype / XE_EXL3_PREFILL_DTYPE must be auto, int8, int4, or fp16 (got '" +
        std::string(raw) + "')");
}

// =========================================================================
// Global --prefill-precision Policy (auto | bf16 | int8 | int4)
// =========================================================================

enum class PrefillPrecision {
    Auto = 0, // Engine default (BF16/FP16 on BF16 models; Zero-Bias INT8 on <=5 bpw EXL3)
    Bf16 = 1, // Force exact BF16/FP16 prefill everywhere
    Int8 = 2, // 367 TOPS s8 x s8 INT8 prefill (L2-strip on BF16 models, direct s8xs8 on native INT8, W8A8 on EXL3)
    Int4 = 3  // 734 TOPS s4 x s4 INT4 prefill where supported (H128 EXL3 dense; falls back to INT8 where INT4 is unsupported)
};

inline const char* prefill_precision_name(PrefillPrecision p) noexcept {
    switch (p) {
        case PrefillPrecision::Auto: return "auto";
        case PrefillPrecision::Bf16: return "bf16";
        case PrefillPrecision::Int8: return "int8";
        case PrefillPrecision::Int4: return "int4";
    }
    return "auto";
}

inline PrefillPrecision parse_prefill_precision(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "auto") == 0) {
        return PrefillPrecision::Auto;
    }
    if (std::strcmp(raw, "bf16") == 0) return PrefillPrecision::Bf16;
    if (std::strcmp(raw, "int8") == 0) return PrefillPrecision::Int8;
    if (std::strcmp(raw, "int4") == 0) return PrefillPrecision::Int4;
    throw std::runtime_error(
        "Fail-closed: --prefill-precision / XE_PREFILL_PRECISION must be auto, bf16, int8, or int4 (got '" +
        std::string(raw) + "')");
}

inline Exl3PrefillDtype prefill_precision_to_exl3_dtype(PrefillPrecision p) noexcept {
    switch (p) {
        case PrefillPrecision::Auto: return Exl3PrefillDtype::Auto;
        case PrefillPrecision::Bf16: return Exl3PrefillDtype::Fp16;
        case PrefillPrecision::Int8: return Exl3PrefillDtype::Int8;
        case PrefillPrecision::Int4: return Exl3PrefillDtype::Int4;
    }
    return Exl3PrefillDtype::Auto;
}

}  // namespace xe2
