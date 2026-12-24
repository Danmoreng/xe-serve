// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>

namespace xe2 {

// The W4A8 kernels index scales and fractional offsets as [group, output].
// The KV-only view must use its own leading dimension, even when it shares
// the packed QKV matrix. Source bytes can be unaligned in a safetensors file.
inline void nc_dflash_q4_params(std::span<uint16_t> dst, size_t groups, size_t offset,
                                std::span<const uint8_t> src, bool scale) {
    if (!groups || dst.size() % groups || src.empty() || src.size() % 2 ||
        (src.size() / 2) % groups || offset > dst.size() / groups ||
        src.size() / 2 / groups > dst.size() / groups - offset)
        throw std::invalid_argument("NemoChonk DFlash2: invalid INT4 parameter shape");
    const size_t stride = dst.size() / groups;
    for (size_t i = 0; i < src.size() / 2; ++i) {
        uint16_t bits;
        std::memcpy(&bits, src.data() + 2 * i, sizeof(bits));
        if ((bits & 0x7c00u) == 0x7c00u || (scale && (bits == 0 || (bits & 0x8000u))))
            throw std::invalid_argument("NemoChonk DFlash2: invalid INT4 scale or offset");
        dst[(i % groups) * stride + offset + i / groups] = bits;
    }
}

// The Nano sidecar has a specific readout convention and a non-causal
// 16-row noise block. K limits the verified prefix, never the block size.
inline void nc_validate_dflash_config(const std::string& text) {
    auto root = JsonParser::parse_document(text, true);
    auto require = [](bool ok, const std::string& key) {
        if (!ok) throw std::invalid_argument("NemoChonk DFlash2: unsupported " + key);
    };
    auto number = [&](const JsonVal& obj, const char* key, int expected) {
        const auto& item = obj.at(key);
        require(item.is_integral_number() && item.as_int(-1) == expected, key);
    };
    auto array = [&](const JsonVal& obj, const char* key, size_t count) -> const auto& {
        const auto& a = obj.at(key);
        require(a.type == JsonVal::Array && a.arr.size() == count, key);
        return a.arr;
    };
    require(array(root, "architectures", 1)[0].as_str() == "DFlash2DraftModel", "architecture");
    require(root.at("model_type").as_str() == "qwen3" && root.at("hidden_act").as_str() == "silu", "model type");
    require(root.at("dtype").as_str() == "bfloat16" && !root.has("quantization_config"), "checkpoint format");
    require(!root.at("attention_bias").as_bool(true) && !root.at("is_causal").as_bool(true) &&
            root.at("use_sliding_window").as_bool(false) && !root.at("tie_word_embeddings").as_bool(true), "attention or embedding");
    number(root, "hidden_size", 3072);
    number(root, "intermediate_size", 12288);
    number(root, "num_hidden_layers", 5);
    number(root, "num_attention_heads", 24);
    number(root, "num_key_value_heads", 8);
    number(root, "head_dim", 128);
    number(root, "num_target_layers", 40);
    number(root, "vocab_size", 262144);
    number(root, "draft_vocab_size", 262144);
    number(root, "sliding_window", 4096);
    number(root, "rope_theta", 10000);
    number(root.at("rope_parameters"), "rope_theta", 10000);
    require(root.at("rope_parameters").at("rope_type").as_str() == "default", "rope type");
    require(root.at("rms_norm_eps").type == JsonVal::Number && root.at("rms_norm_eps").num == 1.e-6, "rms_norm_eps");
    const auto& last = array(root, "no_rope_layers", 1)[0];
    require(last.is_integral_number() && last.as_int(-1) == 4, "no_rope_layers");
    const auto& types = array(root, "layer_types", 5);
    const auto& dc = root.at("dflash_config");
    number(dc, "block_size", 16);
    number(dc, "mask_token_id", 999);
    number(dc, "conv_group_size", 16);
    number(dc, "conv_kernel_size", 4);
    number(dc, "selector_rank", 256);
    number(dc, "selector_top_k", 32);
    require(dc.at("tap_mode").as_str() == "block_readout", "tap_mode");
    const auto& ids = array(dc, "target_layer_ids", 5);
    constexpr int taps[] = {0, 10, 19, 29, 39};
    for (size_t i = 0; i < 5; ++i) {
        require(types[i].as_str() == (i == 4 ? "full_attention" : "sliding_attention"), "layer types");
        require(ids[i].is_integral_number() && ids[i].as_int(-1) == taps[i], "tap index");
    }
}
} // namespace xe2
