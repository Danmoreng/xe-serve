// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Fail-closed Qwen3 quantization_config validation and sk8_wgn1 dispatch policy.
#include "gemma4_xmx_policy.hpp"
#include "qwen3_hybrid_layout.hpp"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& msg) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", msg.c_str());
    }
}

bool throws_containing(const std::function<void()>& fn, const std::string& needle, const std::string& forbid = "") {
    try {
        fn();
        return false;
    } catch (const std::runtime_error& e) {
        const std::string s(e.what());
        const bool has = s.find(needle) != std::string::npos;
        const bool clean = forbid.empty() || s.find(forbid) == std::string::npos;
        return has && clean;
    }
}

void test_q3_quant_hygiene_and_sk8_policy() {
    using namespace xe2;
    // sk8_wgn1 dispatch for Qwen3.8-27B shapes (4-bit and 3-bit)
    check(q3_use_sk8_wgn1(5120, 6144, 4) && q3_use_sk8_wgn1(5120, 17408, 4) && q3_use_sk8_wgn1(96, 5120, 4),
          "Qwen3 XeBit4 narrow-N projections select sk8_wgn1");
    check(!q3_use_sk8_wgn1(16384, 5120, 4) && !q3_use_sk8_wgn1(34816, 5120, 4) && !q3_use_sk8_wgn1(5120, 256, 4),
          "Qwen3 XeBit4 wide-N or tiny-K projections stay on sk4");
    check(q3_use_sk8_wgn1(5120, 1024, 3) && q3_use_sk8_wgn1(5120, 17408, 3) && !q3_use_sk8_wgn1(5120, 768, 3),
          "Qwen3 XeBit3 sk8_wgn1 requires K >= 1024 (8 x 128-K blocks)");

    // Raw BF16 checkpoint (no quantization_config)
    check(throws_containing([] { (void)q3_validate_quant_config(JsonParser::parse("{}")); },
                            "Missing quantization_config", "JSON missing key"),
          "raw BF16 checkpoint gives actionable missing quantization_config error");

    // Upstream FP8 / AWQ / GPTQ checkpoint (quantization_config present, NO 'layout' key!)
    check(throws_containing(
              [] {
                  (void)q3_validate_quant_config(
                      JsonParser::parse(R"({"quantization_config":{"quant_method":"fp8","activation_scheme":"dynamic"}})"));
              },
              "missing required 'layout'", "JSON missing key"),
          "upstream FP8 checkpoint without 'layout' fails closed with actionable message (never raw JSON missing key)");
    check(throws_containing(
              [] {
                  (void)q3_validate_quant_config(
                      JsonParser::parse(R"({"quantization_config":{"quant_method":"awq","bits":4,"group_size":128}})"));
              },
              "quant_method='awq'", "JSON missing key"),
          "upstream AWQ checkpoint without 'layout' names quant_method cleanly");

    // Missing group_size / rotation
    check(throws_containing(
              [] {
                  (void)q3_validate_quant_config(JsonParser::parse(
                      R"({"quantization_config":{"quant_method":"xebit4","layout":"xe2_dpas_native_v1"}})"));
              },
              "group_size", "JSON missing key"),
          "missing group_size gives clean error");
    check(throws_containing(
              [] {
                  (void)q3_validate_quant_config(JsonParser::parse(
                      R"({"quantization_config":{"quant_method":"xebit4","layout":"xe2_dpas_native_v1","group_size":16}})"));
              },
              "Missing rotation", "JSON missing key"),
          "missing rotation gives clean error");

    // Valid XeBit4, XeBit3, XeBitMixed headers
    const auto h4 = q3_validate_quant_config(JsonParser::parse(
        R"({"quantization_config":{"quant_method":"xebit4","layout":"xe2_dpas_native_v1","group_size":16,"rotation":"Had128NoPerm","had_seed":101}})"));
    check(h4.default_bits == 4 && h4.xebit_tier == "XeBit4" && h4.had_seed == 101, "valid XeBit4 config parses");
    const auto h3 = q3_validate_quant_config(JsonParser::parse(
        R"({"quantization_config":{"quant_method":"xebit3","layout":"xebit3_g16_v1","group_size":16,"rotation":"HadAutoNoPerm","sign_sha256_by_k":{},"xebit_tier":"XeBit3"}})"));
    check(h3.default_bits == 3 && h3.require_sign_sha && h3.xebit_tier == "XeBit3", "valid XeBit3 config parses");
    const auto hm = q3_validate_quant_config(JsonParser::parse(
        R"({"quantization_config":{"quant_method":"xebit","layout":"xebit_mixed_v1","group_size":16,"rotation":"HadAutoNoPerm","sign_sha256_by_k":{},"xebit_tier":"XeBit3.6m"}})"));
    check(hm.default_bits == 0 && hm.require_sign_sha && hm.xebit_tier == "XeBit3.6m", "valid XeBit3.6m config parses");
}

}  // namespace

int main() {
    test_q3_quant_hygiene_and_sk8_policy();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
