// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <fstream>
#include <string>

namespace xe2 {

inline std::string l0_select_spv_path(const std::string& kernel_dir, const std::string& stem,
                                      const std::string& arch_tag) {
    if (arch_tag == "acm_g10") {
        const std::string arch_spv = kernel_dir + "/" + stem + "_" + arch_tag + ".spv";
        if (std::ifstream(arch_spv, std::ios::binary).good()) return arch_spv;
    }
    return kernel_dir + "/" + stem + ".spv";
}

inline bool l0_is_decode128_stem(const std::string& stem) {
    static constexpr const char kSuffix[] = "_decode128";
    constexpr size_t kLen = sizeof(kSuffix) - 1;
    return stem.size() >= kLen && stem.compare(stem.size() - kLen, kLen, kSuffix) == 0;
}

inline bool l0_is_pure_128_stem(const std::string& stem) {
    return l0_is_decode128_stem(stem) ||
           stem == "qwen4_multislot" ||
           stem == "qwen4_tree" ||
           stem == "qwen4_qsa_crht2b" ||
           stem == "xedraft_v2_l2_head" ||
           stem == "dflash_xmx" ||
           stem == "nemochonk_exl3_ops";
}

inline std::string l0_strip_build_flag(std::string flags, const char* token) {
    const size_t tlen = std::char_traits<char>::length(token);
    size_t pos = 0;
    while ((pos = flags.find(token, pos)) != std::string::npos) {
        const bool left_ok = (pos == 0 || flags[pos - 1] == ' ');
        const size_t end = pos + tlen;
        const bool right_ok = (end == flags.size() || flags[end] == ' ');
        if (!left_ok || !right_ok) {
            pos = end;
            continue;
        }
        size_t erase_from = pos;
        size_t erase_to = end;
        while (erase_to < flags.size() && flags[erase_to] == ' ') ++erase_to;
        if (erase_to == flags.size()) {
            while (erase_from > 0 && flags[erase_from - 1] == ' ') --erase_from;
        }
        flags.erase(erase_from, erase_to - erase_from);
        pos = erase_from;
    }
    return flags;
}

// Resolve Level Zero SPIR-V JIT build flags for a kernel stem:
// - Pure 128-GRF and *_decode128 stems never receive 256-GRF flags (even via defaults).
// - All other stems always receive -ze-opt-large-register-file (translating OpenCL's
//   -cl-intel-256-GRF-per-thread cleanly with zero duplication).
inline std::string l0_resolve_spirv_build_flags(const std::string& stem, const std::string& raw_flags) {
    static constexpr const char kOcl256[] = "-cl-intel-256-GRF-per-thread";
    static constexpr const char kZe256[]  = "-ze-opt-large-register-file";

    std::string out = l0_strip_build_flag(raw_flags, kOcl256);
    if (l0_is_pure_128_stem(stem)) {
        return l0_strip_build_flag(std::move(out), kZe256);
    }
    if (out.find(kZe256) == std::string::npos) {
        if (!out.empty()) out.push_back(' ');
        out.append(kZe256);
    }
    return out;
}

} // namespace xe2
