// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "muse_lora.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg)                                                                 \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "FAIL: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            ++g_fail;                                                                    \
        } else {                                                                         \
            ++g_pass;                                                                    \
        }                                                                                \
    } while (0)

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static void write_safetensors(const std::filesystem::path& path, const std::map<std::string, TensorEntry>& tensors) {
    std::string hdr = "{";
    size_t offset = 0;
    bool first = true;
    for (const auto& kv : tensors) {
        if (!first) hdr += ",";
        first = false;
        hdr += "\"" + kv.first + "\":{\"dtype\":\"" + kv.second.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < kv.second.shape.size(); ++i) {
            if (i) hdr += ",";
            hdr += std::to_string(kv.second.shape[i]);
        }
        const size_t end = offset + kv.second.bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
        offset = end;
    }
    hdr += "}";
    const uint64_t hlen = hdr.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize)hdr.size());
    for (const auto& kv : tensors) {
        f.write(reinterpret_cast<const char*>(kv.second.bytes.data()), (std::streamsize)kv.second.bytes.size());
    }
}

static std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

static bool throws_load(const std::filesystem::path& dir, const MuseLoraModelSpec& spec) {
    try {
        (void)load_muse_lora_adapter(dir.string(), spec, 1.0f);
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "xe_test_muse_lora_cpu";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    MuseLoraModelSpec spec;
    spec.hidden_size = 16;
    spec.num_layers = 2;
    spec.num_heads = 2;
    spec.num_kv_heads = 1;
    spec.head_dim = 4; // q_dim = 8, kv_dim = 4
    spec.intermediate_size = 32;
    spec.vocab_size = 24;

    // 1. Valid adapter covering all 8 layer modules + lm_head (with both output_gate_proj and gate_proj aliases)
    {
        const fs::path d = tmp / "valid";
        fs::create_directories(d);
        {
            std::ofstream cf(d / "adapter_config.json");
            cf << R"({"peft_type":"LORA","r":4,"lora_alpha":8,"bias":"none","target_modules":["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj","lm_head"]})";
        }
        std::map<std::string, TensorEntry> ts;
        auto add_pair = [&](const std::string& pfx, int in_d, int out_d, float va, float vb) {
            ts[pfx + ".lora_A.weight"] = {"F32", {4, in_d}, f32_bytes(std::vector<float>((size_t)4 * in_d, va))};
            ts[pfx + ".lora_B.weight"] = {"F32", {out_d, 4}, f32_bytes(std::vector<float>((size_t)out_d * 4, vb))};
        };
        add_pair("base_model.model.model.layers.0.self_attn.q_proj", 16, 8, 0.25f, 0.5f);
        add_pair("base_model.model.model.layers.0.self_attn.k_proj", 16, 4, 0.25f, 0.5f);
        add_pair("base_model.model.model.layers.0.self_attn.v_proj", 16, 4, 0.25f, 0.5f);
        add_pair("base_model.model.model.layers.0.self_attn.output_gate_proj", 16, 8, 0.25f, 0.5f);
        add_pair("base_model.model.model.layers.0.self_attn.o_proj", 8, 16, 0.25f, 0.5f);
        add_pair("base_model.model.model.layers.1.mlp.gate_proj", 16, 32, 0.25f, 0.5f);
        add_pair("base_model.model.model.layers.1.mlp.up_proj", 16, 32, 0.25f, 0.5f);
        add_pair("base_model.model.model.layers.1.mlp.down_proj", 32, 16, 0.25f, 0.5f);
        add_pair("base_model.model.lm_head", 16, 24, 0.125f, 0.25f);
        write_safetensors(d / "adapter_model.safetensors", ts);

        const auto ad = load_muse_lora_adapter(d.string(), spec, 0.5f);
        CHECK(ad.rank == 4, "rank == 4");
        CHECK(std::fabs(ad.scale - 1.0f) < 1e-6f, "scale == (8/4)*0.5 == 1.0");
        CHECK(ad.projections.size() == 8, "all 8 layer projections loaded");
        CHECK(ad.has_lm_head, "lm_head loaded");
        CHECK(ad.lm_head.in_dim == 16 && ad.lm_head.out_dim == 24, "lm_head dims match");

        // Reference math check on q_proj: x = 1.0 -> A@x = 16*0.25 = 4.0 -> B@(A@x) = 4*0.5*4.0 = 8.0
        std::vector<uint16_t> x(16, qwen4_lora_f32_to_bf16(1.0f));
        std::vector<uint16_t> y(8, qwen4_lora_f32_to_bf16(2.0f));
        qwen4_lora_reference_apply(y.data(), x.data(), ad.projections[0].a.data(), ad.projections[0].b.data(),
                                   1, 16, 4, 8, 0, 8, ad.scale);
        CHECK(std::fabs(qwen4_lora_bf16_to_f32(y[0]) - 10.0f) < 1e-3f, "reference apply 2 + 8 == 10");
    }

    // 2. Fail-closed: reject embed_tokens
    {
        const fs::path d = tmp / "bad_embed";
        fs::create_directories(d);
        std::ofstream(d / "adapter_config.json") << R"({"peft_type":"LORA","r":4,"lora_alpha":8})";
        std::map<std::string, TensorEntry> ts;
        ts["base_model.model.model.embed_tokens.lora_A.weight"] = {"F32", {4, 16}, f32_bytes(std::vector<float>(64, 0.0f))};
        ts["base_model.model.model.embed_tokens.lora_B.weight"] = {"F32", {24, 4}, f32_bytes(std::vector<float>(96, 0.0f))};
        write_safetensors(d / "adapter_model.safetensors", ts);
        CHECK(throws_load(d, spec), "rejects embed_tokens");
    }

    // 3. Fail-closed: reject bad shape
    {
        const fs::path d = tmp / "bad_shape";
        fs::create_directories(d);
        std::ofstream(d / "adapter_config.json") << R"({"peft_type":"LORA","r":4,"lora_alpha":8})";
        std::map<std::string, TensorEntry> ts;
        ts["model.layers.0.self_attn.q_proj.lora_A.weight"] = {"F32", {4, 16}, f32_bytes(std::vector<float>(64, 0.0f))};
        ts["model.layers.0.self_attn.q_proj.lora_B.weight"] = {"F32", {16, 4}, f32_bytes(std::vector<float>(64, 0.0f))};
        write_safetensors(d / "adapter_model.safetensors", ts);
        CHECK(throws_load(d, spec), "rejects wrong q_proj out_dim");
    }

    // 4. Fail-closed: reject half pair (missing lora_B)
    {
        const fs::path d = tmp / "half_pair";
        fs::create_directories(d);
        std::ofstream(d / "adapter_config.json") << R"({"peft_type":"LORA","r":4,"lora_alpha":8})";
        std::map<std::string, TensorEntry> ts;
        ts["model.layers.0.mlp.up_proj.lora_A.weight"] = {"F32", {4, 16}, f32_bytes(std::vector<float>(64, 0.0f))};
        write_safetensors(d / "adapter_model.safetensors", ts);
        CHECK(throws_load(d, spec), "rejects incomplete A/B pair");
    }

    fs::remove_all(tmp);
    std::cout << "test_muse_lora_cpu: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
