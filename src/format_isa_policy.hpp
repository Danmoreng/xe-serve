// SPDX-License-Identifier: Apache-2.0
// Wave 6 Phase-0 proposal: format/ISA-aware CPU-cold bandwidth policy.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>

namespace xe2::hwpolicy {

// Existing engine-visible model families relevant to cold-expert CPU execution.
enum class ModelFormat { Unknown, XeBit, Exl3Mul1, Fp8, Mxfp4, Bf16, Int4, Nvfp4, Kroq };

inline const char* model_format_name(ModelFormat f) noexcept {
    switch (f) {
        case ModelFormat::XeBit:    return "xebit";
        case ModelFormat::Exl3Mul1: return "exl3-mul1";
        case ModelFormat::Fp8:      return "fp8";
        case ModelFormat::Mxfp4:    return "mxfp4";
        case ModelFormat::Bf16:     return "bf16";
        case ModelFormat::Int4:     return "int4";
        case ModelFormat::Nvfp4:    return "nvfp4";
        case ModelFormat::Kroq:     return "kroq";
        default:                    return "unknown";
    }
}

enum class CpuIsa {
    Scalar = 0,
    Avx2Fma = 1,
    Avx512 = 2,
    Avx512Vnni = 3,
    Avx512Bf16 = 4,
};

inline const char* cpu_isa_name(CpuIsa isa) noexcept {
    switch (isa) {
        case CpuIsa::Avx512Vnni: return "avx512+vnni";
        case CpuIsa::Avx512Bf16: return "avx512+bf16/fp16";
        case CpuIsa::Avx512: return "avx512";
        case CpuIsa::Avx2Fma: return "avx2+fma";
        default: return "scalar";
    }
}

inline bool cpu_isa_has_avx512(CpuIsa isa) noexcept {
    return isa == CpuIsa::Avx512 || isa == CpuIsa::Avx512Vnni || isa == CpuIsa::Avx512Bf16;
}

inline bool cpu_isa_has_integer_vnni(CpuIsa isa) noexcept {
    return isa == CpuIsa::Avx512Vnni;
}

struct CpuIsaFlags {
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool avx512_vnni = false;
    bool avx512_bf16 = false;
};

// Linear engine ISA labels. For CPU-cold integer kernels, VNNI is the operationally
// important terminal class; BF16 remains distinguishable only on non-VNNI silicon.
inline CpuIsa cpu_isa_from_flags(const CpuIsaFlags& f) noexcept {
    const bool avx512_base = f.avx512f && f.avx512bw && f.avx512vl;
    if (avx512_base && f.avx512_vnni) return CpuIsa::Avx512Vnni;
    if (avx512_base && f.avx512_bf16) return CpuIsa::Avx512Bf16;
    if (avx512_base) return CpuIsa::Avx512;
    if (f.avx2 && f.fma) return CpuIsa::Avx2Fma;
    return CpuIsa::Scalar;
}

struct CpuInfo {
    CpuIsa isa = CpuIsa::Scalar;
    int logical_cores = 0;
    int physical_cores = 0;   // 0 = unknown, estimated from logical cores
    uint64_t l3_bytes = 0;
};

// Classify Linux cpuinfo flag names. Both the canonical avx512_vnni spelling and the
// underscore-free avx512vnni spelling seen in some fixtures are accepted.
inline CpuIsa classify_cpu_flags(const std::set<std::string>& flags) {
    auto has = [&](const char* f) { return flags.count(f) != 0; };
    CpuIsaFlags f;
    f.avx2 = has("avx2");
    f.fma = has("fma");
    f.avx512f = has("avx512f");
    f.avx512bw = has("avx512bw");
    f.avx512vl = has("avx512vl");
    f.avx512_vnni = has("avx512_vnni") || has("avx512vnni");
    f.avx512_bf16 = has("avx512_bf16") || has("avx512_fp16");
    return cpu_isa_from_flags(f);
}

// Multi-row means token rows routed into the same expert in one cold invocation.
// The Wave-5 uplift starts only when the packed expert stream is genuinely shared;
// below four rows it is unsafe to assume dequant amortization covers orchestration cost.
inline bool cpu_cold_multirow_eligible(int rows_per_expert) noexcept {
    return rows_per_expert >= 4;
}

struct CpuColdRate {
    double gbps_per_core = 0.0;
    bool multirow = false;
    const char* evidence = "unsupported";
};

// Conservative cold-service rates in logical payload GB/s per hardware worker core.
// XeBit's integer-VNNI cell is measured directly. EXL3 single-row is deliberately
// derated from the 1.1 GB/s/core microbenchmark to 0.95 GB/s/core: linear scaling
// through 16 cores is unproven, and 0.95 keeps 8-16 core hosts from falsely beating
// a real Gen4 x8 BCS link while still allowing large many-core hosts to win.
inline CpuColdRate cpu_cold_rate_per_core(ModelFormat format, CpuIsa isa, int rows_per_expert = 1) noexcept {
    const bool avx512 = cpu_isa_has_avx512(isa);
    const bool multirow = cpu_cold_multirow_eligible(rows_per_expert);
    switch (format) {
        case ModelFormat::XeBit:
            if (isa == CpuIsa::Scalar) return {0.12, false, "scalar reference floor"};
            if (cpu_isa_has_integer_vnni(isa))
                return {8.0, false, "production vpdpbusd XeBit cold-expert measurement"};
            return {0.6, false, "legacy AVX2 XeBit rate (no integer AVX-512 VNNI proof)"};
        case ModelFormat::Exl3Mul1:
            if (isa == CpuIsa::Scalar) return {0.12, false, "scalar reference floor"};
            if (avx512 && multirow)
                return {5.5, true, "Wave-5 weight-stationary AVX-512 multi-row logical service"};
            if (avx512)
                return {0.95, false, "conservative single-row EXL3 mul1 policy rate"};
            return {0.6, false, "legacy AVX2 single-row bound"};
        case ModelFormat::Mxfp4:
            if (isa == CpuIsa::Scalar) return {0.12, false, "scalar reference floor"};
            if (avx512 && multirow)
                return {15.0, true, "Wave-5 MXFP4 multi-row LUT-amortized logical service"};
            if (avx512 || isa == CpuIsa::Avx2Fma)
                return {1.2, false, "single-row MXFP4 LUT/FMA service"};
            return {0.6, false, "legacy vector floor"};
        default:
            return {0.0, false, "unsupported format"};
    }
}

// The hardware policy models physical workers with the same high ceiling it already used.
// Format-aware per-core rates, not a pretend worker scarcity, are what keep EXL3 single-row
// conservative on 8-16 core hosts.
inline constexpr int kCpuColdMaxWorkers = 64;
inline constexpr double kMemBandwidthUsable = 0.80;
inline constexpr double kCpuAdvantageMargin = 1.25;

inline int cpu_cold_workers(const CpuInfo& cpu) noexcept {
    const int physical = cpu.physical_cores > 0 ? cpu.physical_cores : std::max(1, cpu.logical_cores / 2);
    return std::clamp(physical, 1, kCpuColdMaxWorkers);
}

struct CpuDecodeEstimate {
    double gbps = 0.0;
    std::string source;
    CpuIsa isa = CpuIsa::Scalar;
    int workers = 0;
    double gbps_per_core = 0.0;
    bool multirow = false;
};

inline CpuDecodeEstimate estimate_cpu_cold_gbps(const CpuInfo& cpu,
                                                double measured_host_read_gbps,
                                                ModelFormat format,
                                                int rows_per_expert = 1) noexcept {
    const int workers = cpu_cold_workers(cpu);
    const CpuColdRate rate = cpu_cold_rate_per_core(format, cpu.isa, rows_per_expert);
    double total = workers * rate.gbps_per_core;
    if (measured_host_read_gbps > 0.0 && std::isfinite(measured_host_read_gbps))
        total = std::min(total, measured_host_read_gbps * kMemBandwidthUsable);
    CpuDecodeEstimate out;
    out.gbps = total;
    out.source = (measured_host_read_gbps > 0.0 && std::isfinite(measured_host_read_gbps)) ? "cores+mem" : "cores";
    out.isa = cpu.isa;
    out.workers = workers;
    out.gbps_per_core = rate.gbps_per_core;
    out.multirow = rate.multirow;
    return out;
}

struct ColdPolicyInput {
    ModelFormat format = ModelFormat::Unknown;
    CpuInfo cpu{};
    double measured_host_read_gbps = 0.0;
    double pcie_reference_gbps = 0.0;
    int rows_per_expert = 1;
};

struct ColdPolicyDecision {
    bool enabled = false;
    CpuDecodeEstimate estimate{};
    double required_gbps = 0.0;
    const char* reason = "unsupported format";
};

inline ColdPolicyDecision evaluate_cpu_cold_auto(const ColdPolicyInput& in) noexcept {
    ColdPolicyDecision d;
    if (cpu_cold_rate_per_core(in.format, in.cpu.isa, in.rows_per_expert).gbps_per_core <= 0.0) {
        d.reason = "unsupported format";
        return d;
    }
    d.estimate = estimate_cpu_cold_gbps(in.cpu, in.measured_host_read_gbps, in.format, in.rows_per_expert);
    d.required_gbps = kCpuAdvantageMargin * in.pcie_reference_gbps;
    if (!(in.pcie_reference_gbps > 0.0) || !std::isfinite(in.pcie_reference_gbps)) {
        d.reason = "unknown PCIe reference bandwidth";
        return d;
    }
    if (!(d.estimate.gbps > 0.0)) {
        d.reason = "unsupported format or zero CPU estimate";
        return d;
    }
    d.enabled = d.estimate.gbps >= d.required_gbps;
    d.reason = d.enabled ? "CPU cold service exceeds advantaged PCIe reference"
                         : "CPU cold service below advantaged PCIe reference";
    return d;
}

} // namespace xe2::hwpolicy
