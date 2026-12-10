// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "json_mini.hpp"
#include "safetensors.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline std::string sha256_file_hex(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("LoopAdapter: cannot open " + path);
    Sha256 hash;
    uint8_t buf[65536];
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf), sizeof(buf));
        hash.update(std::span(buf, static_cast<size_t>(ifs.gcount())));
    }
    return sha256_hex(hash.finish());
}

struct Q4LoopHostBundle {
    int num_passes = 1;
    int core_start = 12;
    int core_end = 28;
    bool sushi_compat = false;
    std::string sha256;
    std::array<int, 4> mixer_layers = {15, 19, 23, 27};

    // Shared weights
    std::vector<uint16_t> entry_a_t; // [16384, 128] BF16
    std::vector<uint16_t> entry_b_t; // [128, 8192]  BF16
    std::vector<float> norm_a;       // [8192] F32
    std::vector<float> norm_s;       // [8192] F32

    struct MixerShared {
        std::vector<uint16_t> mix_a_t; // [8192, 128] BF16
        std::vector<uint16_t> mix_b_t; // [128, 8192] BF16
        std::vector<float> norm;       // [8192] F32
    };
    std::array<MixerShared, 4> mixers;

    struct PassGates {
        std::vector<float> gs_tanh;                         // [8192] F32
        std::vector<float> gm_tanh;                         // [8192] F32
        std::array<std::vector<float>, 4> gamma_tanh;       // [8192] F32
        std::array<std::vector<float>, 4> one_plus_dkappa;  // [8192] F32
    };
    std::vector<PassGates> extra_passes; // size = num_passes - 1 (index 0 => pass 1)
};

inline Q4LoopHostBundle load_qwen4_loop_bundle_host(const std::string& dir, int expected_depth,
                                                    bool zero_gates_control = false) {
    if (expected_depth < 1 || expected_depth > 3) {
        throw std::runtime_error("LoopAdapter: --loop-depth must be 1, 2, or 3 (got " + std::to_string(expected_depth) + ")");
    }
    Q4LoopHostBundle b;
    b.num_passes = expected_depth;
    if (expected_depth == 1) return b;

    const std::string json_path = dir + "/loop_adapter_mlx.json";
    const std::string st_path   = dir + "/loop_adapter_mlx.safetensors";

    std::ifstream jf(json_path);
    if (!jf) throw std::runtime_error("LoopAdapter: missing metadata file " + json_path);
    std::stringstream ss;
    ss << jf.rdbuf();
    JsonVal meta = JsonParser::parse(ss.str());

    auto req_str = [&](const char* k, const std::string& exp) {
        if (!meta.has(k) || meta.at(k).type != JsonVal::String || meta.at(k).as_str() != exp) {
            throw std::runtime_error(std::string("LoopAdapter: fail-closed mismatch on ") + k + " (expected " + exp + ")");
        }
    };
    auto req_int = [&](const char* k, int64_t exp) {
        if (!meta.has(k) || meta.at(k).type != JsonVal::Number || meta.at(k).as_int(-999999) != exp) {
            throw std::runtime_error(std::string("LoopAdapter: fail-closed mismatch on ") + k + " (expected " + std::to_string(exp) + ")");
        }
    };
    auto req_bool = [&](const char* k, bool exp) {
        if (!meta.has(k) || meta.at(k).type != JsonVal::Bool || meta.at(k).as_bool(!exp) != exp) {
            throw std::runtime_error(std::string("LoopAdapter: fail-closed mismatch on ") + k);
        }
    };

    req_str("format", "mlx_serve_looped_qwen4_exp_v1");
    req_int("core_start", 12);
    req_int("core_end", 28);
    req_int("hc_count", 4);
    req_int("hidden_size", 2048);
    req_str("mixer_source", "core_exit");
    req_str("s_hat_mode", "rms_match");
    req_bool("delta_rms_match", true);
    req_int("coda_lora_layers", 0);
    req_bool("has_dflash_bridges", false);
    req_str("dtype", "bfloat16");

    if (!meta.has("loop_cd_omega") || std::fabs(meta.at("loop_cd_omega").as_double(1.0)) > 1e-12) {
        throw std::runtime_error("LoopAdapter: loop_cd_omega != 0.0 is unsupported in this build");
    }
    if (!meta.has("num_passes") || meta.at("num_passes").as_int(-1) != expected_depth) {
        throw std::runtime_error("LoopAdapter: bundle num_passes=" + std::to_string(meta.has("num_passes") ? meta.at("num_passes").as_int(-1) : -1) +
                                 " does not match --loop-depth " + std::to_string(expected_depth) +
                                 " (T=2 and T=3 bundles are not interchangeable)");
    }
    if (!meta.has("mixer_layers") || meta.at("mixer_layers").type != JsonVal::Array || meta.at("mixer_layers").arr.size() != 4) {
        throw std::runtime_error("LoopAdapter: mixer_layers must be [15, 19, 23, 27]");
    }
    for (int i = 0; i < 4; ++i) {
        if (meta.at("mixer_layers").arr[i].as_int(-1) != b.mixer_layers[i]) {
            throw std::runtime_error("LoopAdapter: mixer_layers must be [15, 19, 23, 27]");
        }
    }
    b.sushi_compat = meta.has("sushi_compat") && meta.at("sushi_compat").as_bool(false);

    if (!meta.has("sha256") || meta.at("sha256").type != JsonVal::String || meta.at("sha256").as_str().size() != 64) {
        throw std::runtime_error("LoopAdapter: missing valid 64-hex sha256 in metadata JSON");
    }
    b.sha256 = sha256_file_hex(st_path);
    if (b.sha256 != meta.at("sha256").as_str()) {
        throw std::runtime_error("LoopAdapter: SHA-256 mismatch on " + st_path +
                                 " (computed " + b.sha256 + ", expected " + meta.at("sha256").as_str() + ")");
    }

    SafetensorsStore st;
    st.open_file(st_path);
    const int64_t expected_tensors = meta.has("tensor_count") ? meta.at("tensor_count").as_int(-1) : -1;
    if (expected_tensors <= 0 || (int64_t)st.num_tensors() != expected_tensors) {
        throw std::runtime_error("LoopAdapter: tensor_count mismatch (safetensors=" + std::to_string(st.num_tensors()) +
                                 ", json=" + std::to_string(expected_tensors) + ")");
    }
    const size_t expected_exact = 16u + (size_t)(expected_depth - 1) * (b.sushi_compat ? 10u : 19u);
    if (st.num_tensors() != expected_exact) {
        throw std::runtime_error("LoopAdapter: unexpected tensor count " + std::to_string(st.num_tensors()) +
                                 " (expected " + std::to_string(expected_exact) + "; LoRA tensors are unsupported)");
    }

    auto copy_bf16 = [&](const std::string& key, int64_t r, int64_t c) -> std::vector<uint16_t> {
        if (!st.has(key)) throw std::runtime_error("LoopAdapter: missing tensor " + key);
        const auto& tv = st.get(key);
        if (tv.dtype != "BF16" || tv.shape.size() != 2 || tv.shape[0] != r || tv.shape[1] != c || tv.nbytes != (size_t)(r * c * 2)) {
            throw std::runtime_error("LoopAdapter: shape/dtype mismatch on " + key);
        }
        std::vector<uint16_t> out((size_t)(r * c));
        std::memcpy(out.data(), tv.data, tv.nbytes);
        return out;
    };
    auto copy_f32_4x2048 = [&](const std::string& key) -> std::vector<float> {
        if (!st.has(key)) throw std::runtime_error("LoopAdapter: missing tensor " + key);
        const auto& tv = st.get(key);
        if (tv.dtype != "F32" || tv.shape.size() != 2 || tv.shape[0] != 4 || tv.shape[1] != 2048 || tv.nbytes != 8192u * 4u) {
            throw std::runtime_error("LoopAdapter: shape/dtype mismatch on " + key);
        }
        std::vector<float> out(8192);
        std::memcpy(out.data(), tv.data, tv.nbytes);
        return out;
    };

    b.entry_a_t = copy_bf16("workspace_entry.entry_a_t", 16384, 128);
    b.entry_b_t = copy_bf16("workspace_entry.entry_b_t", 128, 8192);
    b.norm_a    = copy_f32_4x2048("workspace_entry.norm_a.weight");
    b.norm_s    = copy_f32_4x2048("workspace_entry.norm_s.weight");

    for (int mi = 0; mi < 4; ++mi) {
        const std::string pref = "mixer." + std::to_string(b.mixer_layers[mi]) + ".";
        b.mixers[mi].mix_a_t = copy_bf16(pref + "mix_a_t", 8192, 128);
        b.mixers[mi].mix_b_t = copy_bf16(pref + "mix_b_t", 128, 8192);
        b.mixers[mi].norm    = copy_f32_4x2048(pref + "norm.weight");
    }

    b.extra_passes.resize((size_t)(expected_depth - 1));
    for (int p = 1; p < expected_depth; ++p) {
        auto& pg = b.extra_passes[(size_t)(p - 1)];
        const std::string pp = "pass." + std::to_string(p) + ".";
        pg.gs_tanh = copy_f32_4x2048(pp + "workspace_entry.gs_tanh");
        pg.gm_tanh = copy_f32_4x2048(pp + (b.sushi_compat ? "workspace_entry.gm" : "workspace_entry.gm_tanh"));
        for (int mi = 0; mi < 4; ++mi) {
            const std::string mp = pp + "mixer." + std::to_string(b.mixer_layers[mi]) + ".";
            pg.gamma_tanh[mi]      = copy_f32_4x2048(mp + (b.sushi_compat ? "gamma" : "gamma_tanh"));
            pg.one_plus_dkappa[mi] = copy_f32_4x2048(mp + (b.sushi_compat ? "one_plus_dkappa" : "one_plus_dkappa_tanh"));
        }
        if (zero_gates_control) {
            std::fill(pg.gs_tanh.begin(), pg.gs_tanh.end(), 0.0f);
            std::fill(pg.gm_tanh.begin(), pg.gm_tanh.end(), 0.0f);
            for (int mi = 0; mi < 4; ++mi) {
                std::fill(pg.gamma_tanh[mi].begin(), pg.gamma_tanh[mi].end(), 0.0f);
                std::fill(pg.one_plus_dkappa[mi].begin(), pg.one_plus_dkappa[mi].end(), 1.0f);
            }
        }
    }
    return b;
}

struct Q4LoopGpuWeights {
    bool enabled = false;
    int num_passes = 1;
    bool zero_gates = false;
    std::string sha256;

    void* entry_a_t = nullptr; // [16384, 128] BF16
    void* entry_b_t = nullptr; // [128, 8192]  BF16
    void* norm_a    = nullptr; // [8192] F32
    void* norm_s    = nullptr; // [8192] F32

    struct MixerGpu {
        void* mix_a_t = nullptr;
        void* mix_b_t = nullptr;
        void* norm    = nullptr;
    };
    std::array<MixerGpu, 4> mixers{};

    struct PassGpu {
        void* gs_tanh = nullptr;
        void* gm_tanh = nullptr;
        std::array<void*, 4> gamma_tanh{};
        std::array<void*, 4> one_plus_dkappa{};
    };
    std::vector<PassGpu> extra_passes;

    static int mixer_index(int layer_idx) {
        switch (layer_idx) {
            case 15: return 0;
            case 19: return 1;
            case 23: return 2;
            case 27: return 3;
            default: return -1;
        }
    }
};

} // namespace xe2
