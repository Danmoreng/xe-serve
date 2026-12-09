#pragma once
// NemotronH checkpoint tensor map: the exact tensor inventory (name, dtype, shape) a nemotron_h checkpoint must hold
// for a parsed config, and a header-only validator. No tensor bytes are read; callers pass names, dtypes and shapes
// from safetensors headers. Every name maps to an engine key "<layer>.<block>.<slot>" so the future engine looks
// tensors up by role, never by guessing from a shape.
//
// Names follow the checkpoint module tree of the public model code (backbone.layers.N.mixer.*, per-expert ModuleList
// experts.E.up_proj / down_proj, gate.e_score_correction_bias):
//   https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/modeling_nemotron_h.py
// GPTQ linear layout (quant_method gptq, sym, desc_act false): qweight I32 [K/8, N], qzeros I32 [K/G, N/8],
// scales BF16 [K/G, N], g_idx I32 [K], for a linear with K inputs and N outputs and group size G.
// gptq_sym4_g64 layout (docs/QUANTIZING-MODELS.md 1.5): q_pack I32 [K/8, N] and q_scale BF16 [K/64, N] per linear;
// the routed experts of a layer are one stacked pair experts.{up,down}_proj.q_pack [E, K/8, N] / .q_scale [E, K/64, N].
// xebit4_mixed layout (docs/QUANTIZING-MODELS.md 1.7): routed experts stacked XeBit4 q_pack I32 [E, K/8, N],
// u_pack U16 [E, K/64, N], d_row F32 [E, N], with the down_proj K padded to routed_down_k_pad; every other linear
// int8_had128 i8_weight I8 [N, K] + i8_scale F32 [N].
// MTP: the public code has no MTP module, so an MTP tensor set cannot be validated. All-absent is accepted and
// reported (the engine must run without MTP); any `mtp.` tensor is rejected.
#include "nemotron_h_config.hpp"

#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace xe2 {

struct NemotronHTensorSpec {
    std::string name;   // checkpoint tensor name
    std::string dtype;  // safetensors dtype string
    std::vector<int64_t> shape;
    std::string key;    // engine key, e.g. "L0.mamba.in_proj.qweight", "embed", "lm_head"
};

struct NemotronHTensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
};

namespace nemotron_h_layout_detail {

inline void add(std::vector<NemotronHTensorSpec>& v, std::string name, const char* dtype, std::vector<int64_t> shape,
                std::string key) {
    v.push_back({std::move(name), dtype, std::move(shape), std::move(key)});
}

// One linear with K inputs and N outputs, stored as a BF16 weight [N, K] or as the four GPTQ tensors.
inline void add_linear(std::vector<NemotronHTensorSpec>& v, const NemotronHConfig& c, const std::string& name,
                       const std::string& key, int64_t K, int64_t N) {
    if (c.quant == NemotronHQuant::None) {
        add(v, name + ".weight", "BF16", {N, K}, key + ".weight");
        return;
    }
    if (c.quant == NemotronHQuant::XeBit4Mixed) {
        add(v, name + ".i8_weight", "I8", {N, K}, key + ".i8_weight");
        add(v, name + ".i8_scale", "F32", {N}, key + ".i8_scale");
        return;
    }
    const int64_t G = c.quant_group_size;
    if (c.quant == NemotronHQuant::GptqSym4G64) {
        add(v, name + ".q_pack", "I32", {K / 8, N}, key + ".q_pack");
        add(v, name + ".q_scale", "BF16", {K / G, N}, key + ".q_scale");
        return;
    }
    add(v, name + ".qweight", "I32", {K / 8, N}, key + ".qweight");
    add(v, name + ".qzeros", "I32", {K / G, N / 8}, key + ".qzeros");
    add(v, name + ".scales", "BF16", {K / G, N}, key + ".scales");
    add(v, name + ".g_idx", "I32", {K}, key + ".g_idx");
}

inline std::string shape_str(const std::vector<int64_t>& s) {
    std::string o = "[";
    for (size_t i = 0; i < s.size(); ++i) o += (i ? ", " : "") + std::to_string(s[i]);
    return o + "]";
}

} // namespace nemotron_h_layout_detail

inline std::vector<NemotronHTensorSpec> nemotron_h_expected_tensors(const NemotronHConfig& c) {
    using namespace nemotron_h_layout_detail;
    std::vector<NemotronHTensorSpec> v;
    const int64_t H = c.hidden_size, V = c.vocab_size;
    add(v, "backbone.embeddings.weight", "BF16", {V, H}, "embed");
    add(v, "backbone.norm_f.weight", "BF16", {H}, "norm_f");
    add(v, "lm_head.weight", "BF16", {V, H}, "lm_head");
    for (int l = 0; l < c.num_layers; ++l) {
        const std::string p = "backbone.layers." + std::to_string(l) + ".";
        const std::string L = "L" + std::to_string(l) + ".";
        add(v, p + "norm.weight", "BF16", {H}, L + "norm");
        switch (c.layers[(size_t)l]) {
        case NemotronHLayer::Mamba: {
            const std::string m = p + "mixer.", k = L + "mamba.";
            const int64_t heads = c.mamba_num_heads, I = c.mamba_inner(), CD = c.mamba_conv_dim();
            add_linear(v, c, m + "in_proj", k + "in_proj", H, c.mamba_in_proj_n());
            add_linear(v, c, m + "out_proj", k + "out_proj", I, H);
            add(v, m + "conv1d.weight", "BF16", {CD, 1, c.conv_kernel}, k + "conv_w");
            add(v, m + "conv1d.bias", "BF16", {CD}, k + "conv_b");
            add(v, m + "A_log", "BF16", {heads}, k + "A_log");
            add(v, m + "D", "BF16", {heads}, k + "D");
            add(v, m + "dt_bias", "BF16", {heads}, k + "dt_bias");
            add(v, m + "norm.weight", "BF16", {I}, k + "norm");
            break;
        }
        case NemotronHLayer::Attention: {
            const std::string m = p + "mixer.", k = L + "attn.";
            add_linear(v, c, m + "q_proj", k + "q", H, c.q_dim());
            add_linear(v, c, m + "k_proj", k + "k", H, c.kv_dim());
            add_linear(v, c, m + "v_proj", k + "v", H, c.kv_dim());
            add_linear(v, c, m + "o_proj", k + "o", c.q_dim(), H);
            break;
        }
        case NemotronHLayer::Moe: {
            const std::string m = p + "mixer.", k = L + "moe.";
            add(v, m + "gate.weight", "BF16", {c.n_routed_experts, H}, k + "router");
            add(v, m + "gate.e_score_correction_bias", "F32", {c.n_routed_experts}, k + "router_bias");
            add_linear(v, c, m + "shared_experts.up_proj", k + "shared.up", H, c.shared_intermediate_size);
            add_linear(v, c, m + "shared_experts.down_proj", k + "shared.down", c.shared_intermediate_size, H);
            if (c.quant == NemotronHQuant::GptqSym4G64) {
                const int64_t E = c.n_routed_experts, I = c.moe_intermediate_size, G = c.quant_group_size;
                add(v, m + "experts.up_proj.q_pack", "I32", {E, H / 8, I}, k + "experts.up.q_pack");
                add(v, m + "experts.up_proj.q_scale", "BF16", {E, H / G, I}, k + "experts.up.q_scale");
                add(v, m + "experts.down_proj.q_pack", "I32", {E, I / 8, H}, k + "experts.down.q_pack");
                add(v, m + "experts.down_proj.q_scale", "BF16", {E, I / G, H}, k + "experts.down.q_scale");
                break;
            }
            if (c.quant == NemotronHQuant::XeBit4Mixed) {
                const int64_t E = c.n_routed_experts, I = c.moe_intermediate_size, Kp = c.routed_down_k_pad;
                for (auto [proj, K, N, tag] : {std::tuple<const char*, int64_t, int64_t, const char*>{"up_proj", H, I, "up"},
                                               {"down_proj", Kp, H, "down"}}) {
                    const std::string n = m + "experts." + proj + ".", kk = k + "experts." + tag + ".";
                    add(v, n + "q_pack", "I32", {E, K / 8, N}, kk + "q_pack");
                    add(v, n + "u_pack", "U16", {E, K / 64, N}, kk + "u_pack");
                    add(v, n + "d_row", "F32", {E, N}, kk + "d_row");
                }
                break;
            }
            for (int e = 0; e < c.n_routed_experts; ++e) {
                const std::string ep = m + "experts." + std::to_string(e) + ".", ek = k + "E" + std::to_string(e) + ".";
                add_linear(v, c, ep + "up_proj", ek + "up", H, c.moe_intermediate_size);
                add_linear(v, c, ep + "down_proj", ek + "down", c.moe_intermediate_size, H);
            }
            break;
        }
        }
    }
    return v;
}

// Reference dequantization of one gptq_sym4_g64 weight W[n, k] of a linear with N outputs (row-major [K/8, N] words,
// [K/64, N] BF16 scales). K offset j of a word sits at bit 8j (j < 4) or 8(j - 4) + 4 (j >= 4), the XeBit4 order.
// Exact in FP32: a BF16 scale has 8 significant bits and |q| <= 8.
inline float gptq_sym4_g64_weight(const uint32_t* q_pack, const uint16_t* q_scale, int64_t N, int64_t k, int64_t n) {
    static constexpr int kShift[8] = {0, 8, 16, 24, 4, 12, 20, 28};
    const uint32_t w = q_pack[(k / 8) * N + n];
    const int q = (int)((w >> kShift[k % 8]) & 0xFu) - 8;
    const uint32_t bits = (uint32_t)q_scale[(k / 64) * N + n] << 16;
    float s;
    std::memcpy(&s, &bits, sizeof s);
    return s * (float)q;
}

// Reference dequantization of one xebit4_mixed XeBit4 weight W'[n, k] (rotated domain) of a linear with N outputs:
// q_pack row-major [K/8, N] words in the XeBit4 order, u_pack [K/64, N] with group k/16 at bits 4*((k/16)%4) as u - 1,
// d_row [N]. Exact in FP32: |u * q| <= 128 is an exact integer, so the only rounding is the final multiply.
inline float xebit4_weight(const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row, int64_t N, int64_t k,
                           int64_t n) {
    static constexpr int kShift[8] = {0, 8, 16, 24, 4, 12, 20, 28};
    const int q = (int)((q_pack[(k / 8) * N + n] >> kShift[k % 8]) & 0xFu) - 8;
    const int u = (int)((u_pack[(k / 64) * N + n] >> (4 * ((k / 16) % 4))) & 0xFu) + 1;
    return d_row[n] * (float)(q * u);
}

// Reference dequantization of one int8_had128 weight W'[n, k] (rotated domain): i8_weight row-major [N, K], i8_scale [N].
inline float int8_had128_weight(const int8_t* i8_weight, const float* i8_scale, int64_t K, int64_t k, int64_t n) {
    return i8_scale[n] * (float)i8_weight[n * K + k];
}

struct NemotronHLayoutReport {
    size_t expected = 0;
    size_t matched = 0;
    bool mtp_declared = false;  // config num_nextn_predict_layers == 1; on success the MTP tensors are absent
    uint64_t bytes = 0;         // sum of matched tensor sizes from dtype x shape
};

// Validates a checkpoint tensor inventory against the config. Fails closed, naming the first offending tensor, on:
// a missing tensor, a wrong dtype, a wrong shape, any tensor not in the map, and any `mtp.` tensor.
inline NemotronHLayoutReport validate_nemotron_h_tensors(const NemotronHConfig& c,
                                                         const std::map<std::string, NemotronHTensorInfo>& have) {
    using nemotron_h_layout_detail::shape_str;
    auto fail = [](const std::string& why) -> void {
        throw std::runtime_error("NemotronH checkpoint: " + why + " (fail-closed)");
    };
    auto item = [](const std::string& dt) -> uint64_t {
        if (dt == "F32" || dt == "I32") return 4;
        if (dt == "BF16" || dt == "U16") return 2;
        if (dt == "I8") return 1;
        throw std::runtime_error("NemotronH checkpoint: unexpected dtype " + dt + " (fail-closed)");
    };
    NemotronHLayoutReport r;
    r.mtp_declared = c.num_mtp_layers == 1;
    for (const auto& kv : have) {
        if (kv.first.rfind("mtp.", 0) == 0 || kv.first.find(".mtp.") != std::string::npos) {
            fail("tensor '" + kv.first + "' belongs to an MTP layer, which has no public reference to validate against");
        }
    }
    const std::vector<NemotronHTensorSpec> want = nemotron_h_expected_tensors(c);
    r.expected = want.size();
    for (const auto& s : want) {
        auto it = have.find(s.name);
        if (it == have.end()) fail("missing tensor '" + s.name + "'");
        if (it->second.dtype != s.dtype) fail("tensor '" + s.name + "' dtype " + it->second.dtype + ", expected " + s.dtype);
        if (it->second.shape != s.shape) {
            fail("tensor '" + s.name + "' shape " + shape_str(it->second.shape) + ", expected " + shape_str(s.shape));
        }
        uint64_t n = item(s.dtype);
        for (int64_t d : s.shape) n *= (uint64_t)d;
        r.bytes += n;
        ++r.matched;
    }
    if (have.size() != want.size()) {
        std::map<std::string, bool> known;
        for (const auto& s : want) known[s.name] = true;
        for (const auto& kv : have) {
            if (!known.count(kv.first)) fail("unexpected tensor '" + kv.first + "'");
        }
    }
    return r;
}

} // namespace xe2
