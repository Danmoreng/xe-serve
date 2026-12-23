// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit test for L0Runtime SPIR-V JIT 256-GRF default & stem-aware flag resolution.

#include "../src/l0_module_path.hpp"

#include <cstdio>
#include <string>

using namespace xe2;

static int g_fail = 0;

static void check(bool ok, const char* what, const std::string& detail = {}) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s%s%s\n", what, detail.empty() ? "" : " -> ", detail.c_str());
        ++g_fail;
    }
}

static size_t count_substr(const std::string& s, const std::string& sub) {
    size_t n = 0, pos = 0;
    while ((pos = s.find(sub, pos)) != std::string::npos) {
        ++n;
        pos += sub.size();
    }
    return n;
}

int main() {
    const std::string kOcl256 = "-cl-intel-256-GRF-per-thread";
    const std::string kZe256  = "-ze-opt-large-register-file";

    // 1. Non-_decode128 stems with empty flags MUST receive -ze-opt-large-register-file.
    for (const char* stem : {
             "deepseek_v41_ops", "glm5_next_ops", "muse_glimmer_ops",
             "qwen4_exl3", "qwen4_vision", "xe2_ops", "qwen3_verify_shared_kv",
             "nemochonk_ops", "inkling2_ops", "lfm3_ops", "qwen4_ops",
             "qwen4_moe_kernels", "hf_int4_kernels", "xebit3_kernels",
             "exl3_dense_prefill_l2", "nemochonk_vision", "qwen4_paged_kv",
             "muse_paged_kv", "qwen3_gdn", "qwen3_dflash2", "qwen4_dflash2",
             "qwen4_kv_int4", "qwen4_kv_manifold", "qwen4_i8_tiers",
             "qwen4_loop", "inkling2_dspark",
         }) {
        const std::string r_empty = l0_resolve_spirv_build_flags(stem, "");
        check(r_empty == kZe256, "empty flags get -ze-opt-large-register-file", std::string(stem) + ": " + r_empty);

        const std::string r_base = l0_resolve_spirv_build_flags(stem, "-cl-std=CL3.0 -cl-mad-enable");
        check(r_base == "-cl-std=CL3.0 -cl-mad-enable -ze-opt-large-register-file",
              "non-256 flags append -ze-opt-large-register-file", std::string(stem) + ": " + r_base);

        const std::string r_trans = l0_resolve_spirv_build_flags(stem, "-cl-std=CL3.0 " + kOcl256);
        check(r_trans == "-cl-std=CL3.0 -ze-opt-large-register-file",
              "OpenCL 256-GRF flag translated to -ze-opt-large-register-file", std::string(stem) + ": " + r_trans);
        check(r_trans.find(kOcl256) == std::string::npos, "OpenCL 256-GRF flag removed", stem);

        const std::string r_dup = l0_resolve_spirv_build_flags(stem, "-cl-std=CL3.0 " + kOcl256 + " " + kZe256);
        check(count_substr(r_dup, kZe256) == 1 && r_dup.find(kOcl256) == std::string::npos,
              "both 256-GRF flags collapse to a single -ze-opt-large-register-file", std::string(stem) + ": " + r_dup);
    }

    // 2. *_decode128 stems MUST NOT receive 256-GRF flags (even if caller passed default 256-GRF flags).
    for (const char* stem : {
             "xe2_ops_decode128", "qwen4_ops_decode128", "qwen4_exl3_decode128",
             "qwen4_moe_kernels_decode128", "deepseek_v41_ops_decode128",
             "glm5_next_ops_decode128", "muse_glimmer_ops_decode128",
             "nemochonk_ops_decode128", "inkling2_ops_decode128",
             "qwen4_i8_tiers_decode128", "qwen4_dflash2_decode128",
         }) {
        check(l0_is_decode128_stem(stem) && l0_is_pure_128_stem(stem), "stem classified as decode128", stem);
        const std::string r1 = l0_resolve_spirv_build_flags(stem, "-cl-std=CL3.0 -cl-mad-enable " + kOcl256);
        check(r1 == "-cl-std=CL3.0 -cl-mad-enable", "decode128 strips OpenCL 256-GRF flag", std::string(stem) + ": " + r1);
        const std::string r2 = l0_resolve_spirv_build_flags(stem, "-cl-std=CL3.0 " + kZe256);
        check(r2 == "-cl-std=CL3.0", "decode128 strips ZE 256-GRF flag", std::string(stem) + ": " + r2);
        const std::string r3 = l0_resolve_spirv_build_flags(stem, kOcl256);
        check(r3.empty(), "decode128 strips standalone 256-GRF flag", std::string(stem) + ": '" + r3 + "'");
    }

    // 3. Pure 128-GRF stems (without _decode128 suffix) stay 128-GRF.
    for (const char* stem : {
             "qwen4_multislot", "qwen4_tree", "qwen4_qsa_crht2b",
             "xedraft_v2_l2_head", "dflash_xmx", "nemochonk_exl3_ops",
         }) {
        check(!l0_is_decode128_stem(stem) && l0_is_pure_128_stem(stem), "stem classified as pure 128-GRF", stem);
        const std::string r = l0_resolve_spirv_build_flags(stem, "-cl-std=CL3.0 " + kOcl256 + " -cl-mad-enable");
        check(r == "-cl-std=CL3.0 -cl-mad-enable", "pure 128-GRF strips middle 256-GRF flag", std::string(stem) + ": " + r);
    }

    // 4. Boundary checks: short stems and token boundaries.
    check(!l0_is_decode128_stem("decode128"), "bare decode128 does not match _decode128 suffix");
    check(!l0_is_decode128_stem("foo_decode128_bar"), "infix _decode128 does not match suffix");
    const std::string r_sub = l0_resolve_spirv_build_flags("qwen4_ops_decode128", "-D" + kZe256 + "=1 -cl-std=CL3.0");
    check(r_sub == "-D-ze-opt-large-register-file=1 -cl-std=CL3.0", "strip honors whitespace token boundaries", r_sub);

    if (g_fail == 0) {
        std::printf("test_l0_spirv_flags_cpu: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_l0_spirv_flags_cpu: %d check(s) FAILED\n", g_fail);
    return 1;
}
