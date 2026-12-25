// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free tests of the L2-strip dense EXL3 prefill engine: path policy, strip planner geometry, the env switch,
// and parity between the host constants and kernels/exl3_dense_prefill_l2.cl / src/exl3_dense_prefill.hpp.
#include "../src/exl3_dense_prefill_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

template <class Fn>
void expect_throw(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        ++g_pass;
        return;
    }
    std::fprintf(stderr, "[FAIL] expected throw: %s\n", msg);
    std::exit(1);
}

std::string slurp(const char* path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "[FAIL] cannot open %s (run from the repository root)\n", path);
        std::exit(1);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int define_value(const std::string& src, const char* name) {
    const std::regex re(std::string("#define\\s+") + name + "\\s+(\\d+)");
    std::smatch m;
    if (!std::regex_search(src, m, re)) {
        std::fprintf(stderr, "[FAIL] #define %s not found in kernels/exl3_dense_prefill_l2.cl\n", name);
        std::exit(1);
    }
    return std::stoi(m[1].str());
}

// Policy: which path every (policy, bitrate, shape) takes.
void test_path_policy() {
    constexpr int kM = 2048, kN = 17408, kK = 5120;
    for (int b2 : kExl3AllBits2) {
        const bool i8_ok = b2 <= 10;
        check(exl3_dp_choose(Exl3PrefillDtype::Fp16, false, b2, kM, kN, kK) == Exl3DpPath::StripFp16, "fp16 policy -> FP16 strips");
        check(exl3_dp_choose(Exl3PrefillDtype::Int8, false, b2, kM, kN, kK) ==
                  (i8_ok ? Exl3DpPath::StripInt8 : Exl3DpPath::StripFp16),
              "int8 policy -> INT8 for bits2 <= 10, exact FP16 above");
        check(exl3_dp_choose(Exl3PrefillDtype::Auto, true, b2, kM, kN, kK) ==
                  (i8_ok ? Exl3DpPath::StripInt8 : Exl3DpPath::StripFp16),
              "auto policy with the INT8 default -> INT8 for bits2 <= 10");
        check(exl3_dp_choose(Exl3PrefillDtype::Auto, false, b2, kM, kN, kK) == Exl3DpPath::StripFp16, "auto policy without INT8 -> FP16");
        // The shipped default for Qwen3.8-27B (4.0 bpw = bits2 8) must be INT8: the quality gate passed (docs/CHANGELOG).
        if (i8_ok) {
            check(exl3_dp_choose(Exl3PrefillDtype::Auto, kExl3DpAutoInt8, b2, kM, kN, kK) == Exl3DpPath::StripInt8,
                  "shipped auto default routes <= 5 bpw dense EXL3 to INT8 strips");
        }
    }
    check(kExl3DpAutoInt8, "kExl3DpAutoInt8 is the shipped default (the INT8 quality gate passed)");

    // Fail closed: lm_head, short M, shapes that are not whole H128 groups and unknown bitrates stay on the existing kernels.
    for (Exl3PrefillDtype p : {Exl3PrefillDtype::Auto, Exl3PrefillDtype::Int8, Exl3PrefillDtype::Fp16}) {
        check(exl3_dp_choose(p, true, 8, kM, kN, kK, /*is_lm_head=*/true) == Exl3DpPath::Legacy, "lm_head stays legacy");
        const Exl3DpPath full = exl3_dp_choose(p, true, 8, kM, kN, kK);
        check(full != Exl3DpPath::Legacy, "a full chunk takes strips");
        check(exl3_dp_choose(p, true, 8, exl3_dp_min_rows(full) - 1, kN, kK) == Exl3DpPath::Legacy, "short M stays legacy");
        check(exl3_dp_choose(p, true, 8, exl3_dp_min_rows(full), kN, kK) == full, "M at the threshold takes strips");
        check(exl3_dp_choose(p, true, 8, kM, kN + 64, kK) == Exl3DpPath::Legacy, "N not a multiple of 128 stays legacy");
        check(exl3_dp_choose(p, true, 8, kM, kN, kK + 64) == Exl3DpPath::Legacy, "K not a multiple of 128 stays legacy");
        check(exl3_dp_choose(p, true, 9, kM, kN, kK) == Exl3DpPath::Legacy, "unknown bitrate stays legacy");
        check(exl3_dp_choose(p, true, 8, kM, 0, kK) == Exl3DpPath::Legacy, "empty N stays legacy");
    }

    // The two strip paths break even at different row counts (measured, see kExl3DpMinRowsInt8 / kExl3DpMinRowsFp16).
    check(exl3_dp_min_rows(Exl3DpPath::StripInt8) == kExl3DpMinRowsInt8 && exl3_dp_min_rows(Exl3DpPath::StripFp16) == kExl3DpMinRowsFp16,
          "exl3_dp_min_rows maps each strip path to its own threshold");
    check(kExl3DpMinRowsInt8 < kExl3DpMinRowsFp16, "INT8 strips pay off at fewer rows than exact FP16 strips");
    check(exl3_dp_choose(Exl3PrefillDtype::Auto, true, 8, 1024, kN, kK) == Exl3DpPath::StripInt8, "auto: a 1024-row chunk takes INT8 strips");
    check(exl3_dp_choose(Exl3PrefillDtype::Fp16, false, 8, 1024, kN, kK) == Exl3DpPath::Legacy, "fp16 policy: 1024 rows stay on the exact per-tile kernels");
    check(exl3_dp_choose(Exl3PrefillDtype::Auto, true, 12, 1024, kN, kK) == Exl3DpPath::Legacy, "auto: bits2 12 needs FP16 strips, so 1024 rows stay legacy");
    check(exl3_dp_choose(Exl3PrefillDtype::Fp16, false, 8, kExl3DpMinRowsFp16, kN, kK) == Exl3DpPath::StripFp16, "fp16 policy: 1536 rows take FP16 strips");
}

void test_env_switch() {
    check(exl3_dp_parse_enable_env(nullptr), "unset -> strips on");
    check(exl3_dp_parse_enable_env(""), "empty -> strips on");
    check(exl3_dp_parse_enable_env("1"), "1 -> strips on");
    check(!exl3_dp_parse_enable_env("0"), "0 -> strips off (same-binary A/B control)");
    expect_throw([] { exl3_dp_parse_enable_env("2"); }, "XE_EXL3_DENSE_STRIP=2 is rejected");
    expect_throw([] { exl3_dp_parse_enable_env("yes"); }, "XE_EXL3_DENSE_STRIP=yes is rejected");
}

// Independent brute-force reference for the planner: fewest waves over every legal uniform strip width.
int brute_min_waves(int N, int cap_groups, int M, int cores) {
    const int groups = N / 128;
    const int rows = (M + kExl3DpWgTileM - 1) / kExl3DpWgTileM;
    int best = 1 << 30;
    for (int c = 1; c <= std::min(cap_groups, groups); ++c) {
        const int full = groups / c, rem = groups % c;
        const int waves = full * ((c * rows + cores - 1) / cores) + (rem ? (rem * rows + cores - 1) / cores : 0);
        best = std::min(best, waves);
    }
    return best;
}

void test_strip_plan_geometry() {
    struct Shape { int N, K; };
    // Qwen3.8-27B projections plus awkward widths.
    const Shape shapes[] = {{17408, 5120}, {5120, 17408}, {5120, 5120}, {2304, 5120}, {4608, 5120}, {1536, 17408},
                            {5120, 6144},  {128, 5120},   {256, 128},   {640, 17408}, {248320, 5120}};
    constexpr size_t MiB = 1u << 20;
    struct Device { int cores; size_t l2, budget; };
    const Device devices[] = {{8, 8, 4}, {12, 8, 4}, {16, 4, 2}, {20, 18, 9}, {32, 24, 40}};
    check(exl3_dp_default_max_strip_bytes(0xE212, 0) == 2 * MiB, "B50 fallback");
    for (auto id : {0x64A0, 0x64BF, 0xB080, 0xB08F, 0xB0BF})
        check(exl3_dp_default_max_strip_bytes(id, 0) == 4 * MiB, "LNL/PTL iGPU fallback");
    for (auto id : {0xE20B, 0xE20C, 0xE211})
        check(exl3_dp_default_max_strip_bytes(id, 0) == 9 * MiB, "18 MiB fallback");
    for (auto id : {0, 0xE220, 0xE221, 0xE222, 0xE223})
        check(exl3_dp_default_max_strip_bytes(id, 0) == kExl3DpStripBytesMax, "default fallback");
    check(exl3_dp_default_max_strip_bytes(0, 64 * MiB) == kExl3DpStripBytesMax, "scratch ceiling");
    const int rows_list[]  = {256, 512, 1024, 1536, 2048};
    for (Exl3DpPath path : {Exl3DpPath::StripInt8, Exl3DpPath::StripFp16}) {
        for (const Shape& s : shapes) {
            for (auto [cores, l2, budget] : devices) {
                const size_t bytes = exl3_dp_default_max_strip_bytes(0, l2 * MiB);
                check(bytes == budget * MiB, "device-class strip budget of reported L2");
                for (int M : rows_list) {
                    const Exl3DpStripPlan p = exl3_dp_plan_strips(s.N, s.K, path, M, cores, bytes);
                    check(p.strip_cols > 0 && p.strip_cols % kExl3DpStripAlign == 0, "strip width is a whole number of H128 groups");
                    check(p.strip_cols <= s.N, "strip width never exceeds N");
                    check(p.num_strips >= 1 && static_cast<long long>(p.num_strips) * p.strip_cols >= s.N, "strips cover N");
                    check(static_cast<long long>(p.num_strips - 1) * p.strip_cols < s.N, "no empty trailing strip");
                    const size_t per_col = static_cast<size_t>(s.K) * exl3_dp_bytes_per_weight(path);
                    check(p.strip_bytes == static_cast<size_t>(p.strip_cols) * per_col, "strip_bytes matches the width");
                    check(p.strip_bytes <= bytes || p.strip_cols == kExl3DpStripAlign, "strip fits the L2 budget");
                    check(p.strip_bytes <= exl3_dp_scratch_bytes(), "strip fits the scratch");
                    const int cap = std::max<int>(1, static_cast<int>(bytes / per_col / kExl3DpStripAlign));
                    check(p.waves == brute_min_waves(s.N, cap, M, cores), "planner reaches the minimum wave count");
                    // Lower bound: total work-groups / cores.
                    const long long wgs = static_cast<long long>(s.N / 128) * ((M + kExl3DpWgTileM - 1) / kExl3DpWgTileM);
                    check(p.waves >= (wgs + cores - 1) / cores, "waves never beat the work-group lower bound");
                }
            }
        }
    }
    // Pinned Qwen3.8-27B 2048-row plans on 32 cores (the numbers quoted in the release notes).
    {
        const Exl3DpStripPlan p = exl3_dp_plan_strips(17408, 5120, Exl3DpPath::StripInt8, 2048, 32);
        check(p.strip_cols == 8192 && p.num_strips == 3 && p.waves == 34, "gate/up INT8: 2 x 8192 + 1024, 34 waves (lower bound)");
    }
    {
        const Exl3DpStripPlan p = exl3_dp_plan_strips(5120, 17408, Exl3DpPath::StripInt8, 2048, 32);
        check(p.strip_cols == 2048 && p.num_strips == 3 && p.waves == 10, "down INT8: 2 x 2048 + 1024, 10 waves (lower bound)");
    }
    {
        const Exl3DpStripPlan p = exl3_dp_plan_strips(17408, 5120, Exl3DpPath::StripFp16, 2048, 32);
        check(p.strip_cols == 4096 && p.num_strips == 5 && p.waves == 34, "gate/up FP16: 4 x 4096 + 1024, 34 waves (lower bound)");
    }
    // The 12 MiB budget (XE_EXL3_DP_STRIP_MB=12 rollback) reproduces the legacy geometry exactly.
    {
        const Exl3DpStripPlan p = exl3_dp_plan_strips(5120, 17408, Exl3DpPath::StripInt8, 2048, 32, 12u << 20);
        check(p.strip_cols == 512 && p.num_strips == 10 && p.waves == 10, "legacy 12 MiB: down INT8 back to 10 x 512");
    }
    {
        const Exl3DpStripPlan p = exl3_dp_plan_strips(17408, 5120, Exl3DpPath::StripInt8, 2048, 32, 12u << 20);
        check(p.strip_cols == 2048 && p.num_strips == 9 && p.waves == 34, "legacy 12 MiB: gate/up INT8 back to 8 x 2048 + 1024");
    }
    // Legacy and bad shapes plan nothing.
    check(exl3_dp_plan_strips(17408, 5120, Exl3DpPath::Legacy).num_strips == 0, "legacy has no strips");
    check(exl3_dp_plan_strips(17400, 5120, Exl3DpPath::StripInt8).num_strips == 0, "N not a multiple of 128 has no strips");
    check(exl3_dp_plan_strips(17408, 5100, Exl3DpPath::StripInt8).num_strips == 0, "K not a multiple of 128 has no strips");
    check(exl3_dp_plan_strips(17408, 5120, Exl3DpPath::StripInt8, 0).num_strips == 0, "M = 0 has no strips");
    check(exl3_dp_plan_strips(17408, 5120, Exl3DpPath::StripInt8, 2048, 0).num_strips == 0, "0 cores has no strips");
}

// The strip count shapes the per-chunk launch count; the old balanced planner cost 40 waves where this one needs 34.
void test_planner_beats_balanced() {
    auto balanced_waves = [](int N, int K, Exl3DpPath path, int M, int cores) {
        const size_t per_col = static_cast<size_t>(K) * exl3_dp_bytes_per_weight(path);
        size_t cap_cols = kExl3DpStripBytes / per_col / kExl3DpStripAlign * kExl3DpStripAlign;
        if (cap_cols < 128) cap_cols = 128;
        const size_t strips = (static_cast<size_t>(N) + cap_cols - 1) / cap_cols;
        size_t width = (static_cast<size_t>(N) + strips - 1) / strips;
        width = (width + 127) / 128 * 128;
        int waves = 0;
        const int rows = (M + kExl3DpWgTileM - 1) / kExl3DpWgTileM;
        for (size_t nb = 0; nb < static_cast<size_t>(N); nb += width) {
            const int c = static_cast<int>(std::min(width, static_cast<size_t>(N) - nb) / 128);
            waves += (c * rows + cores - 1) / cores;
        }
        return waves;
    };
    check(balanced_waves(17408, 5120, Exl3DpPath::StripInt8, 2048, 32) == 40, "balanced gate/up INT8 plan needs 40 waves");
    check(balanced_waves(5120, 17408, Exl3DpPath::StripInt8, 2048, 32) == 16, "balanced down INT8 plan needs 16 waves");
    check(exl3_dp_plan_strips(17408, 5120, Exl3DpPath::StripInt8, 2048, 32).waves < 40, "wave planner beats balanced on gate/up");
    check(exl3_dp_plan_strips(5120, 17408, Exl3DpPath::StripInt8, 2048, 32).waves < 16, "wave planner beats balanced on down");
}

// U8 fits the deferred affine decode; S8 instead preserves the mean of the half-rounded LUT.
void test_mul1_bridges() {
    constexpr int count = 65536;
    double x = 0, y = 0, xx = 0, xy = 0, rounded = 0;
    for (uint32_t s = 0; s < count; ++s) {
        const uint32_t h = s * kExl3Mul1Const;
        const unsigned b = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24);
        check(exl3_f16_to_f32(uint16_t(0x6400 + b)) == 1024 + b, "exact DP4A-to-half bridge");
        const double u = b >> 2;
        const double w = (1024.0 + b) * kExl3CMul1F32 + kExl3DMul1F32;
        x += u;
        y += w;
        xx += u * u;
        xy += u * w;
        rounded += exl3_mul1_lut()[s];
    }
    const double a = (count * xy - x * y) / (count * xx - x * x);
    const double bias = (y - a * x) / count;
    const double offset = (rounded / kExl3CMul14xF32 - x) / count + 128;
    const auto cl = slurp("kernels/qwen4_exl3.cl");
    auto constant = [](const std::string& source, const char* key) {
        std::smatch m;
        const std::regex re(std::string("#define\\s+") + key + "\\s+\\(?([-0-9.]+)f");
        check(std::regex_search(source, m, re), key);
        return std::stof(m[1].str());
    };
    check(float(a) == constant(cl, "EXL3_A_U8_F32"), "U8 OLS slope");
    check(float(bias) == constant(cl, "EXL3_B_U8_F32"), "U8 OLS intercept");
    // The shipped literal has seven decimal places (one float ULP below direct binary rounding).
    const float shipped = float(std::round(offset * 1e7) / 1e7);
    check(std::abs((shipped - offset) * kExl3CMul14xF32) < 1e-9, "S8 mean error before FP32 FMA");
    check(shipped == kExl3I8ZeroBiasCOff, "S8 host fixed-slope offset");
    check(shipped == constant(cl, "EXL3_I8_ZERO_BIAS_F32"), "S8 per-tile offset");
    check(shipped == constant(slurp("kernels/exl3_dense_prefill_l2.cl"), "EXL3_I8_ZERO_BIAS_F32"),
          "S8 L2-strip offset");
}

// Host constants must match the kernel source that the GEMM geometry is launched against.
void test_kernel_source_parity() {
    const std::string cl  = slurp("kernels/exl3_dense_prefill_l2.cl");
    const std::string hdr = slurp("src/exl3_dense_prefill.hpp");
    check(define_value(cl, "EXL3_DP_SG_M") == kExl3DpSgM, "EXL3_DP_SG_M matches kExl3DpSgM");
    check(define_value(cl, "EXL3_DP_SG_N") == kExl3DpSgN, "EXL3_DP_SG_N matches kExl3DpSgN");
    check(kExl3DpWgTileM == 256 && kExl3DpWgTileN == 128 && kExl3DpWgThreads == 512, "work-group tile 256 x 128, 512 work-items");
    check(kExl3DpWgTileN == kExl3DpStripAlign, "a work-group column is exactly one aligned H128 group");
    // Every kernel the host loads by name is instantiated in the .cl by the strip generator or defined directly.
    check(cl.find("exl3_dp_gemm_i8") != std::string::npos, "kernel source defines exl3_dp_gemm_i8");
    check(cl.find("exl3_dp_gemm_f16") != std::string::npos, "kernel source defines exl3_dp_gemm_f16");
    check(cl.find("EXL3_DP_DEFINE_STRIP") != std::string::npos, "kernel source defines the strip generator");
    check(hdr.find("\"exl3_dp_gemm_i8\"") != std::string::npos && hdr.find("\"exl3_dp_gemm_f16\"") != std::string::npos,
          "wrapper loads both GEMMs by name");
    check(hdr.find("\"exl3_dp_strip_i8_\"") != std::string::npos && hdr.find("\"exl3_dp_strip_f16_\"") != std::string::npos,
          "wrapper loads the strip kernels by bitrate name");
    // Generated strip kernels: one instantiation per bitrate and dtype.
    int i8_inst = 0, f16_inst = 0;
    for (const char* name : {"b4", "b5", "b6", "b7", "b8", "b10"}) {
        const std::string key = std::string("exl3_dp_strip_i8_") + name;
        i8_inst += static_cast<int>(cl.find(key) != std::string::npos);
    }
    for (const char* name : {"b4", "b5", "b6", "b7", "b8", "b10", "b12", "b14", "b16"}) {
        const std::string key = std::string("exl3_dp_strip_f16_") + name;
        f16_inst += static_cast<int>(cl.find(key) != std::string::npos);
    }
    check(i8_inst == kExl3NumI8Bitrates, "six INT8 strip kernels are instantiated (b4..b10)");
    check(f16_inst == kExl3NumAllBitrates, "nine exact FP16 strip kernels are instantiated (b4..b16)");

    // The fused gate_up SwiGLU prep keeps one whole rotated row in registers. The C++ K gate must exactly match
    // the compile-time subgroup/iteration geometry; a larger K would index past the register cache.
    const int gu_nsg = define_value(cl, "EXL3_GU_REG_NSG");
    const int gu_iter = define_value(cl, "EXL3_GU_REG_MAXITER");
    const int gu_max_k = gu_nsg * gu_iter * 128;
    check(gu_nsg == 16 && gu_iter == 9 && gu_max_k == 18432, "fused gate_up register-cache geometry is 16 x 9 x 128");
    check(cl.find("reqd_work_group_size(256, 1, 1)") != std::string::npos, "fused gate_up prep uses 256 work-items");
    check(hdr.find("exl3_dp_silu_mul_actq_i8_row_gu_reg") != std::string::npos, "wrapper loads fused gate_up prep by name");
    const std::string q3 = slurp("src/qwen3_hybrid_model.cpp");
    check(q3.find("part.K == I && part.K <= " + std::to_string(gu_max_k) + " &&") != std::string::npos,
          "Qwen3 hybrid fused gate_up K gate matches the kernel register geometry");

    // Permanent W4A4 removal guard: zero INT4 activation-quant or i4xi4 DPAS kernels remain.
    check(cl.find("exl3_dp_strip_i4_") == std::string::npos, "no W4A4 strip kernels in exl3_dense_prefill_l2.cl");
    check(cl.find("exl3_dp_gemm_i4_") == std::string::npos,  "no W4A4 GEMM kernels in exl3_dense_prefill_l2.cl");
    check(cl.find("exl3_dp_actq_i4_") == std::string::npos,  "no W4A4 actq kernels in exl3_dense_prefill_l2.cl");
    check(hdr.find("XE_PREFILL_W4A4") == std::string::npos && hdr.find("XE_EXL3_DP_INT4") == std::string::npos,
          "no W4A4 env vars in exl3_dense_prefill.hpp");
}

}  // namespace

int main() {
    test_path_policy();
    test_env_switch();
    test_strip_plan_geometry();
    test_planner_beats_balanced();
    test_mul1_bridges();
    test_kernel_source_parity();
    std::printf("test_exl3_dense_prefill_cpu: %d checks passed\n", g_pass);
    return 0;
}
