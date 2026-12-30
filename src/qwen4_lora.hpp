// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Runtime PEFT LoRA loader and CPU reference for the dense Qwen4 projections and mlp.moe_out.
// The loader is intentionally fail-closed: every tensor in adapter_model.safetensors must be a complete
// LoRA A/B pair on one of the thirteen supported projections, with the layer type and both matrix
// shapes checked against the model geometry. The optional lm_head pair is A [r, hidden] / B [vocab, r] and is applied
// in logits space. Routed MoE experts and embeddings are rejected.

#include "json_mini.hpp"
#include "safetensors.hpp"
#include "xefitq_v4_lora.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace xe2 {

// Maximum host-accepted LoRA rank. All q4_lora_* OpenCL kernels accept arbitrary runtime R with
// no SLM rank cap, so ranks up to 128 execute directly with exact ascending FP32 FMA order and a
// single final BF16 store (zero double-rounding).
inline constexpr int kQwen4LoraMaxRank = 128;

// The thirteen projections a Qwen4 PEFT LoRA may target (routed expert tensors are deliberately absent).
enum class Qwen4LoraModule : int {
    QProj = 0,          // self_attn.q_proj (fused q + sigmoid gate)
    KProj = 1,          // self_attn.k_proj
    VProj = 2,          // self_attn.v_proj
    OProj = 3,          // self_attn.o_proj
    InProjQKV = 4,      // linear_attn.in_proj_qkv
    InProjZ = 5,        // linear_attn.in_proj_z
    GDNOutProj = 6,     // linear_attn.out_proj
    SharedGateProj = 7, // mlp.shared_expert.gate_proj
    SharedUpProj = 8,   // mlp.shared_expert.up_proj
    SharedDownProj = 9, // mlp.shared_expert.down_proj
    InProjA = 10,       // linear_attn.in_proj_a
    InProjB = 11,       // linear_attn.in_proj_b
    MoeOut = 12,        // mlp.moe_out (combined routed + shared expert output)
    Count = 13
};

inline constexpr int qwen4_lora_module_index(Qwen4LoraModule m) { return static_cast<int>(m); }
inline constexpr size_t qwen4_lora_module_count() { return static_cast<size_t>(Qwen4LoraModule::Count); }

inline const char* qwen4_lora_module_name(Qwen4LoraModule m) {
    switch (m) {
        case Qwen4LoraModule::QProj: return "q_proj";
        case Qwen4LoraModule::KProj: return "k_proj";
        case Qwen4LoraModule::VProj: return "v_proj";
        case Qwen4LoraModule::OProj: return "o_proj";
        case Qwen4LoraModule::InProjQKV: return "in_proj_qkv";
        case Qwen4LoraModule::InProjZ: return "in_proj_z";
        case Qwen4LoraModule::InProjA: return "in_proj_a";
        case Qwen4LoraModule::InProjB: return "in_proj_b";
        case Qwen4LoraModule::GDNOutProj: return "out_proj";
        case Qwen4LoraModule::SharedGateProj: return "gate_proj";
        case Qwen4LoraModule::SharedUpProj: return "up_proj";
        case Qwen4LoraModule::SharedDownProj: return "down_proj";
        case Qwen4LoraModule::MoeOut: return "moe_out";
        case Qwen4LoraModule::Count: break;
    }
    return "unknown";
}

inline bool qwen4_lora_module_is_qsa(Qwen4LoraModule m) {
    return m == Qwen4LoraModule::QProj || m == Qwen4LoraModule::KProj ||
           m == Qwen4LoraModule::VProj || m == Qwen4LoraModule::OProj;
}
inline bool qwen4_lora_module_is_gdn(Qwen4LoraModule m) {
    return m == Qwen4LoraModule::InProjQKV || m == Qwen4LoraModule::InProjZ ||
           m == Qwen4LoraModule::InProjA || m == Qwen4LoraModule::InProjB ||
           m == Qwen4LoraModule::GDNOutProj;
}
inline bool qwen4_lora_module_is_shared(Qwen4LoraModule m) {
    return m == Qwen4LoraModule::SharedGateProj || m == Qwen4LoraModule::SharedUpProj ||
           m == Qwen4LoraModule::SharedDownProj;
}
inline bool qwen4_lora_module_is_moe_out(Qwen4LoraModule m) {
    return m == Qwen4LoraModule::MoeOut;
}

struct Qwen4LoraModelSpec {
    int hidden_size = 2048;
    int num_layers = 40;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;
    int gdn_num_k_heads = 16;
    int gdn_k_head_dim = 128;
    int gdn_num_v_heads = 32;
    int gdn_v_head_dim = 128;
    int shared_expert_intermediate_size = 512;
    int vocab_size = 248320;     // lm_head rows
    std::vector<bool> is_linear; // true = GDN linear-attention layer, false = full-attention QSA layer

    int q_proj_dim() const { return 2 * num_heads * head_dim; }     // fused query + sigmoid gate
    int kv_proj_dim() const { return num_kv_heads * head_dim; }
    int qsa_attn_dim() const { return num_heads * head_dim; }
    int gdn_k_dim() const { return gdn_num_k_heads * gdn_k_head_dim; }
    int gdn_v_dim() const { return gdn_num_v_heads * gdn_v_head_dim; }
    int gdn_qkv_dim() const { return 2 * gdn_k_dim() + gdn_v_dim(); }
    int shared_i_dim() const { return shared_expert_intermediate_size; }
};

struct Qwen4LoraProjection {
    int layer = -1;
    Qwen4LoraModule module = Qwen4LoraModule::QProj;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> a;      // [rank, in_dim], row-major FP32
    std::vector<float> b;      // [out_dim, rank], row-major FP32
};

struct Qwen4LoraAdapter {
    int rank = 0;
    double lora_alpha = 0.0;
    float scale = 0.0f;        // (lora_alpha / rank) * user scale
    std::vector<Qwen4LoraProjection> projections;
    bool has_lm_head = false;
    Qwen4LoraProjection lm_head; // layer = -1; a [rank, hidden], b [vocab, rank] (PEFT layout, row-major FP32)

    size_t param_count() const {
        size_t n = 0;
        for (const auto& p : projections) n += p.a.size() + p.b.size();
        if (has_lm_head) n += lm_head.a.size() + lm_head.b.size();
        return n;
    }
};

inline float qwen4_lora_bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t qwen4_lora_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

// Exact CPU oracle for y += scale * B @ (A @ x), with FP32 FMA accumulation and one final
// round-to-nearest-even BF16 store. B==0 must leave every destination word bit-identical.
inline void qwen4_lora_reference_apply(uint16_t* dst_bf16,
                                       const uint16_t* x_bf16,
                                       const float* A,
                                       const float* B,
                                       int M, int H, int R,
                                       int dst_stride, int col_offset, int N_out,
                                       float scale) {
    if (!dst_bf16 || !x_bf16 || !A || !B) throw std::invalid_argument("qwen4_lora_reference_apply: null input");
    if (M < 0 || H <= 0 || R < 0 || dst_stride < N_out + col_offset || col_offset < 0 || N_out < 0) {
        throw std::invalid_argument("qwen4_lora_reference_apply: invalid shape");
    }
    std::vector<float> h((size_t)M * (size_t)R, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < H; ++k) {
                acc = std::fma(qwen4_lora_bf16_to_f32(x_bf16[(size_t)m * (size_t)H + (size_t)k]),
                               A[(size_t)r * (size_t)H + (size_t)k], acc);
            }
            h[(size_t)m * (size_t)R + (size_t)r] = acc;
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N_out; ++n) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) {
                acc = std::fma(B[(size_t)n * (size_t)R + (size_t)r],
                               h[(size_t)m * (size_t)R + (size_t)r], acc);
            }
            const size_t di = (size_t)m * (size_t)dst_stride + (size_t)col_offset + (size_t)n;
            const float y = qwen4_lora_bf16_to_f32(dst_bf16[di]) + scale * acc;
            dst_bf16[di] = qwen4_lora_f32_to_bf16(y);
        }
    }
}

// Transpose PEFT B [V, R] into the device layout BT [R, V] used by q4_lora_lmhead_add_f32, so the lanes of a
// work-group read consecutive vocab rows for one rank index.
inline std::vector<float> qwen4_lora_transpose_b(const std::vector<float>& B, int V, int R) {
    if (V <= 0 || R <= 0 || B.size() != (size_t)V * (size_t)R) throw std::invalid_argument("qwen4_lora_transpose_b: invalid shape");
    std::vector<float> bt(B.size());
    for (int n = 0; n < V; ++n) {
        for (int r = 0; r < R; ++r) bt[(size_t)r * (size_t)V + (size_t)n] = B[(size_t)n * (size_t)R + (size_t)r];
    }
    return bt;
}

// Exact CPU oracle for the lm_head delta: logits[m, n] += scale * sum_r B[n, r] * (sum_k A[r, k] * h[m, k]).
// FP32 FMA accumulation in ascending k / r order, FP32 logits (no BF16 store). B == 0 leaves every logit
// bit-identical. `bt` (optional, [R, V]) is read instead of `B` when non-null; the result is bit-equal.
inline void qwen4_lora_reference_logits(float* logits,
                                        const uint16_t* h_bf16,
                                        const float* A,
                                        const float* B,
                                        const float* bt,
                                        int M, int H, int R, int V,
                                        float scale) {
    if (!logits || !h_bf16 || !A || (!B && !bt)) throw std::invalid_argument("qwen4_lora_reference_logits: null input");
    if (M < 0 || H <= 0 || R <= 0 || V <= 0) throw std::invalid_argument("qwen4_lora_reference_logits: invalid shape");
    std::vector<float> t((size_t)M * (size_t)R, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < H; ++k) {
                acc = std::fma(qwen4_lora_bf16_to_f32(h_bf16[(size_t)m * (size_t)H + (size_t)k]),
                               A[(size_t)r * (size_t)H + (size_t)k], acc);
            }
            t[(size_t)m * (size_t)R + (size_t)r] = acc;
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < V; ++n) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) {
                const float b = bt ? bt[(size_t)r * (size_t)V + (size_t)n] : B[(size_t)n * (size_t)R + (size_t)r];
                acc = std::fma(b, t[(size_t)m * (size_t)R + (size_t)r], acc);
            }
            const size_t di = (size_t)m * (size_t)V + (size_t)n;
            const float upd = scale * acc;
            logits[di] = logits[di] + upd;
        }
    }
}

namespace detail {

struct Qwen4LoraKey {
    int layer = -1;
    Qwen4LoraModule module = Qwen4LoraModule::QProj;
    bool b_matrix = false;
};

inline bool parse_decimal_int(const std::string& s, size_t& pos, int& out) {
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
    int64_t v = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        v = v * 10 + (s[pos] - '0');
        if (v > 1000000) return false;
        ++pos;
    }
    out = (int)v;
    return true;
}

inline bool parse_module_at(const std::string& key, size_t& pos,
                            const char* const* names, const Qwen4LoraModule* mods, size_t n,
                            Qwen4LoraModule& out) {
    for (size_t i = 0; i < n; ++i) {
        const std::string name = names[i];
        if (key.compare(pos, name.size(), name) == 0) {
            pos += name.size();
            out = mods[i];
            return true;
        }
    }
    return false;
}

// lm_head lives outside model.layers: PEFT writes `base_model.model.lm_head.lora_{A,B}.weight`; the bare
// `lm_head.lora_{A,B}.weight` form mirrors the stripped layer prefix. Nothing else is accepted.
inline bool parse_lm_head_key(const std::string& key, bool& b_matrix) {
    static const char* kPrefixes[] = {"base_model.model.lm_head.", "lm_head."};
    for (const char* pfx_c : kPrefixes) {
        const std::string pfx(pfx_c);
        if (key.rfind(pfx, 0) != 0) continue;
        const std::string tail = key.substr(pfx.size());
        if (tail == "lora_A.weight") { b_matrix = false; return true; }
        if (tail == "lora_B.weight") { b_matrix = true; return true; }
        return false;
    }
    return false;
}

inline bool parse_qwen4_lora_key(const std::string& key, Qwen4LoraKey& out) {
    static const char* kPrefixes[] = {
        "base_model.model.model.language_model.layers.",
        "base_model.model.model.layers.",
        "model.language_model.layers.",
    };
    static const char* kQSANames[] = {"q_proj", "k_proj", "v_proj", "o_proj"};
    static const Qwen4LoraModule kQSAMods[] = {
        Qwen4LoraModule::QProj, Qwen4LoraModule::KProj, Qwen4LoraModule::VProj, Qwen4LoraModule::OProj,
    };
    static const char* kGDNNames[] = {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"};
    static const Qwen4LoraModule kGDNMods[] = {
        Qwen4LoraModule::InProjQKV, Qwen4LoraModule::InProjZ,
        Qwen4LoraModule::InProjA, Qwen4LoraModule::InProjB,
        Qwen4LoraModule::GDNOutProj,
    };
    static const char* kSharedNames[] = {"gate_proj", "up_proj", "down_proj"};
    static const Qwen4LoraModule kSharedMods[] = {
        Qwen4LoraModule::SharedGateProj, Qwen4LoraModule::SharedUpProj, Qwen4LoraModule::SharedDownProj,
    };

    for (const char* pfx_c : kPrefixes) {
        const std::string pfx(pfx_c);
        if (key.rfind(pfx, 0) != 0) continue;
        size_t pos = pfx.size();
        int layer = -1;
        if (!parse_decimal_int(key, pos, layer)) return false;
        if (pos >= key.size() || key[pos] != '.') return false;
        ++pos;

        Qwen4LoraModule module = Qwen4LoraModule::QProj;
        bool section_ok = false;
        if (key.compare(pos, 10, "self_attn.") == 0) {
            pos += 10;
            section_ok = parse_module_at(key, pos, kQSANames, kQSAMods, 4, module);
        } else if (key.compare(pos, 12, "linear_attn.") == 0) {
            pos += 12;
            section_ok = parse_module_at(key, pos, kGDNNames, kGDNMods, 5, module);
        } else if (key.compare(pos, 18, "mlp.shared_expert.") == 0) {
            pos += 18;
            section_ok = parse_module_at(key, pos, kSharedNames, kSharedMods, 3, module);
        } else if (key.compare(pos, 11, "mlp.moe_out") == 0) {
            pos += 11;
            module = Qwen4LoraModule::MoeOut;
            section_ok = true;
        }
        if (!section_ok) return false;
        if (pos >= key.size() || key[pos] != '.') return false;
        ++pos;

        bool b_matrix = false;
        if (key.compare(pos, 13, "lora_A.weight") == 0) {
            pos += 13;
        } else if (key.compare(pos, 13, "lora_B.weight") == 0) {
            b_matrix = true;
            pos += 13;
        } else {
            return false;
        }
        if (pos != key.size()) return false;
        out = {layer, module, b_matrix};
        return true;
    }
    return false;
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = std::ldexp((float)mant / 1024.0f, -14);
    } else if (exp == 31) {
        v = mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        v = std::ldexp(1.0f + (float)mant / 1024.0f, (int)exp - 15);
    }
    if (sign) v = -v;
    return v;
}

inline std::vector<float> tensor_to_f32(const TensorView& tv, const std::string& key) {
    const size_t numel = tv.shape.empty() ? 0 : (size_t)tv.shape[0] * (tv.shape.size() > 1 ? (size_t)tv.shape[1] : 1);
    std::vector<float> out(numel);
    if (tv.dtype == "F32") {
        if (tv.nbytes != numel * sizeof(float)) throw std::runtime_error("Fail-closed: LoRA tensor byte mismatch for " + key);
        std::memcpy(out.data(), tv.data, tv.nbytes);
    } else if (tv.dtype == "BF16") {
        if (tv.nbytes != numel * sizeof(uint16_t)) throw std::runtime_error("Fail-closed: LoRA tensor byte mismatch for " + key);
        for (size_t i = 0; i < numel; ++i) {
            uint16_t u;
            std::memcpy(&u, tv.data + 2 * i, 2);
            out[i] = qwen4_lora_bf16_to_f32(u);
        }
    } else if (tv.dtype == "F16") {
        if (tv.nbytes != numel * sizeof(uint16_t)) throw std::runtime_error("Fail-closed: LoRA tensor byte mismatch for " + key);
        for (size_t i = 0; i < numel; ++i) {
            uint16_t u;
            std::memcpy(&u, tv.data + 2 * i, 2);
            out[i] = fp16_to_f32(u);
        }
    } else {
        throw std::runtime_error("Fail-closed: LoRA tensor " + key + " has unsupported dtype " + tv.dtype + " (supported: F32, BF16, F16)");
    }
    return out;
}

inline int64_t json_required_int(const JsonVal& obj, const std::string& key) {
    if (!obj.has(key) || obj.at(key).type != JsonVal::Number) {
        throw std::runtime_error("Fail-closed: LoRA adapter_config.json missing numeric key '" + key + "'");
    }
    const JsonVal& v = obj.at(key);
    if (!v.is_int && std::floor(v.num) != v.num) {
        throw std::runtime_error("Fail-closed: LoRA adapter_config.json key '" + key + "' must be an integer");
    }
    return v.is_int ? v.i64 : (int64_t)v.num;
}

inline bool is_supported_target_name(const std::string& t) {
    return t == "q_proj" || t == "k_proj" || t == "v_proj" || t == "o_proj" ||
           t == "in_proj_qkv" || t == "in_proj_z" || t == "in_proj_a" || t == "in_proj_b" || t == "out_proj" ||
           t == "gate_proj" || t == "up_proj" || t == "down_proj" || t == "moe_out" || t == "lm_head";
}

inline bool is_all_dense_target_regex(const std::string& t) {
    // PEFT may express targets as one regex rather than a leaf-module array. Validate behaviorally:
    // the regex must compile, match at least one supported dense projection or lm_head path, and match
    // none of the fail-closed expert/embedding paths. Tensor keys themselves are still strictly
    // parsed and shape-checked later, so a broad prefix such as `.*` cannot smuggle a module in.
    if (!is_supported_target_name(t)) {
        try {
            const std::regex re(t);
            static const char* supported[] = {
                "model.language_model.layers.39.self_attn.q_proj",
                "model.language_model.layers.39.self_attn.k_proj",
                "model.language_model.layers.39.self_attn.v_proj",
                "model.language_model.layers.39.self_attn.o_proj",
                "model.language_model.layers.0.linear_attn.in_proj_qkv",
                "model.language_model.layers.0.linear_attn.in_proj_z",
                "model.language_model.layers.0.linear_attn.in_proj_a",
                "model.language_model.layers.0.linear_attn.in_proj_b",
                "model.language_model.layers.0.linear_attn.out_proj",
                "model.language_model.layers.0.mlp.shared_expert.gate_proj",
                "model.language_model.layers.0.mlp.shared_expert.up_proj",
                "model.language_model.layers.0.mlp.shared_expert.down_proj",
                "model.language_model.layers.0.mlp.moe_out",
                "lm_head",
            };
            static const char* forbidden[] = {
                "model.language_model.layers.0.mlp.experts.0.gate_proj",
                "model.language_model.layers.0.mlp.gate_proj",
                "model.language_model.embed_tokens",
                "embed_tokens", "mlp.experts",
            };
            bool any = false;
            for (const char* x : supported) any = any || std::regex_search(x, re);
            if (!any) return false;
            for (const char* x : forbidden) {
                if (std::regex_search(x, re)) return false;
            }
            return true;
        } catch (const std::regex_error&) {
            return false;
        }
    }
    return false;
}

struct Qwen4LoraTargets {
    std::set<std::string> names;
    bool all_dense_regex = false;
};

inline void add_target_string(const std::string& s, Qwen4LoraTargets& out) {
    if (is_all_dense_target_regex(s)) {
        out.all_dense_regex = true;
        return;
    }
    if (!is_supported_target_name(s)) {
        throw std::runtime_error("Fail-closed: unsupported LoRA target module '" + s +
            "' (supported: q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj, gate_proj, up_proj, down_proj, moe_out, lm_head)");
    }
    out.names.insert(s);
}

inline Qwen4LoraTargets json_target_modules(const JsonVal& cfg) {
    Qwen4LoraTargets out;
    if (!cfg.has("target_modules")) return out;
    const JsonVal& tm = cfg.at("target_modules");
    if (tm.type == JsonVal::Array) {
        for (const auto& v : tm.arr) {
            if (v.type != JsonVal::String) throw std::runtime_error("Fail-closed: LoRA target_modules entries must be strings");
            add_target_string(v.str, out);
        }
    } else if (tm.type == JsonVal::Object) {
        for (const auto& kv : tm.obj) add_target_string(kv.first, out);
    } else if (tm.type == JsonVal::String) {
        add_target_string(tm.str, out);
    } else {
        throw std::runtime_error("Fail-closed: LoRA target_modules must be a string, array or object");
    }
    return out;
}

inline void expected_shape(const Qwen4LoraModelSpec& spec, Qwen4LoraModule module, int& in_dim, int& out_dim) {
    switch (module) {
        case Qwen4LoraModule::QProj: in_dim = spec.hidden_size; out_dim = spec.q_proj_dim(); return;
        case Qwen4LoraModule::KProj:
        case Qwen4LoraModule::VProj: in_dim = spec.hidden_size; out_dim = spec.kv_proj_dim(); return;
        case Qwen4LoraModule::OProj: in_dim = spec.qsa_attn_dim(); out_dim = spec.hidden_size; return;
        case Qwen4LoraModule::InProjQKV: in_dim = spec.hidden_size; out_dim = spec.gdn_qkv_dim(); return;
        case Qwen4LoraModule::InProjZ: in_dim = spec.hidden_size; out_dim = spec.gdn_v_dim(); return;
        case Qwen4LoraModule::InProjA:
        case Qwen4LoraModule::InProjB: in_dim = spec.hidden_size; out_dim = spec.gdn_num_v_heads; return;
        case Qwen4LoraModule::GDNOutProj: in_dim = spec.gdn_v_dim(); out_dim = spec.hidden_size; return;
        case Qwen4LoraModule::SharedGateProj:
        case Qwen4LoraModule::SharedUpProj: in_dim = spec.hidden_size; out_dim = spec.shared_i_dim(); return;
        case Qwen4LoraModule::SharedDownProj: in_dim = spec.shared_i_dim(); out_dim = spec.hidden_size; return;
        case Qwen4LoraModule::MoeOut: in_dim = spec.hidden_size; out_dim = spec.hidden_size; return;
        case Qwen4LoraModule::Count: break;
    }
    throw std::runtime_error("Fail-closed: invalid Qwen4 LoRA module enum");
}

} // namespace detail

inline Qwen4LoraAdapter load_qwen4_lora_adapter(const std::string& adapter_dir,
                                                const Qwen4LoraModelSpec& spec,
                                                float user_scale = 1.0f) {
    if (!std::isfinite(user_scale)) {
        throw std::runtime_error("Fail-closed: --lora-scale must be finite");
    }
    if (spec.vocab_size <= 0) throw std::runtime_error("Fail-closed: invalid Qwen4 LoRA vocab size");
    if (spec.hidden_size <= 0 || spec.num_layers <= 0 || spec.num_heads <= 0 || spec.num_kv_heads <= 0 || spec.head_dim <= 0 ||
        spec.gdn_num_k_heads <= 0 || spec.gdn_k_head_dim <= 0 || spec.gdn_num_v_heads <= 0 || spec.gdn_v_head_dim <= 0 ||
        spec.shared_expert_intermediate_size <= 0 || (int)spec.is_linear.size() != spec.num_layers) {
        throw std::runtime_error("Fail-closed: invalid Qwen4 LoRA model geometry or layer-type table");
    }

    const std::string cfg_path = adapter_dir + "/adapter_config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) throw std::runtime_error("Fail-closed: cannot open LoRA " + cfg_path);
    const std::string cfg_txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal cfg;
    if (!JsonParser::try_parse_strict(cfg_txt, cfg, true) || cfg.type != JsonVal::Object) {
        throw std::runtime_error("Fail-closed: invalid JSON in LoRA " + cfg_path);
    }
    if (!cfg.has("peft_type") || cfg.at("peft_type").type != JsonVal::String || cfg.at("peft_type").str != "LORA") {
        throw std::runtime_error("Fail-closed: LoRA adapter_config.json requires peft_type=\"LORA\"");
    }
    const int64_t rank64 = detail::json_required_int(cfg, "r");
    if (rank64 < 1 || rank64 > kQwen4LoraMaxRank) {
        throw std::runtime_error("Fail-closed: LoRA rank r must be in 1..128 (got " + std::to_string(rank64) + ")");
    }
    if (!cfg.has("lora_alpha") || cfg.at("lora_alpha").type != JsonVal::Number ||
        !std::isfinite(cfg.at("lora_alpha").num) || cfg.at("lora_alpha").num <= 0.0) {
        throw std::runtime_error("Fail-closed: LoRA lora_alpha must be a positive finite number");
    }
    const int rank = (int)rank64;
    const double alpha = cfg.at("lora_alpha").num;
    const detail::Qwen4LoraTargets targets = detail::json_target_modules(cfg);

    SafetensorsStore st;
    st.open_file(adapter_dir + "/adapter_model.safetensors");
    if (st.num_tensors() == 0) {
        throw std::runtime_error("Fail-closed: LoRA adapter_model.safetensors is empty");
    }

    struct Parts { std::string a_key, b_key; };
    std::map<std::pair<int, int>, Parts> parts;
    Parts lm_parts;
    for (const auto& kv : st.tensors()) {
        bool lm_b = false;
        if (detail::parse_lm_head_key(kv.first, lm_b)) {
            if (!targets.all_dense_regex && !targets.names.empty() && !targets.names.count("lm_head")) {
                throw std::runtime_error("Fail-closed: LoRA tensor '" + kv.first + "' is not listed in target_modules");
            }
            std::string& slot = lm_b ? lm_parts.b_key : lm_parts.a_key;
            if (!slot.empty()) throw std::runtime_error("Fail-closed: duplicate LoRA tensor '" + kv.first + "'");
            slot = kv.first;
            continue;
        }
        detail::Qwen4LoraKey parsed;
        if (!detail::parse_qwen4_lora_key(kv.first, parsed)) {
            throw std::runtime_error("Fail-closed: unrecognized LoRA tensor/target module '" + kv.first + "'");
        }
        const std::string proj = qwen4_lora_module_name(parsed.module);
        if (!targets.all_dense_regex && !targets.names.empty() && !targets.names.count(proj)) {
            throw std::runtime_error("Fail-closed: LoRA tensor '" + kv.first + "' is not listed in target_modules");
        }
        auto& p = parts[{parsed.layer, qwen4_lora_module_index(parsed.module)}];
        std::string& slot = parsed.b_matrix ? p.b_key : p.a_key;
        if (!slot.empty()) throw std::runtime_error("Fail-closed: duplicate LoRA tensor '" + kv.first + "'");
        slot = kv.first;
    }
    const bool has_lm = !lm_parts.a_key.empty() || !lm_parts.b_key.empty();
    if (parts.empty() && !has_lm) {
        throw std::runtime_error("Fail-closed: LoRA adapter has no supported dense-projection or lm_head tensors");
    }

    Qwen4LoraAdapter out;
    out.rank = rank;
    out.lora_alpha = alpha;
    out.scale = (float)((alpha / (double)rank) * (double)user_scale);
    if (!std::isfinite(out.scale)) {
        throw std::runtime_error("Fail-closed: LoRA effective scale is not finite");
    }

    for (const auto& kv : parts) {
        const int layer = kv.first.first;
        const Qwen4LoraModule module = static_cast<Qwen4LoraModule>(kv.first.second);
        const Parts& keys = kv.second;
        const std::string proj = qwen4_lora_module_name(module);
        const char* section = qwen4_lora_module_is_qsa(module) ? "self_attn" :
                              (qwen4_lora_module_is_gdn(module) ? "linear_attn" :
                              (qwen4_lora_module_is_moe_out(module) ? "mlp" : "mlp.shared_expert"));
        if (keys.a_key.empty() || keys.b_key.empty()) {
            throw std::runtime_error("Fail-closed: incomplete LoRA A/B pair for layers." + std::to_string(layer) + "." + section + "." + proj);
        }
        if (layer < 0 || layer >= spec.num_layers) {
            throw std::runtime_error("Fail-closed: LoRA layer " + std::to_string(layer) + " outside 0.." + std::to_string(spec.num_layers - 1));
        }
        const bool linear_layer = spec.is_linear[(size_t)layer];
        if (qwen4_lora_module_is_qsa(module) && linear_layer) {
            throw std::runtime_error("Fail-closed: LoRA layer " + std::to_string(layer) + " is a GDN linear-attention layer; self_attn." + proj + " is not valid there");
        }
        if (qwen4_lora_module_is_gdn(module) && !linear_layer) {
            throw std::runtime_error("Fail-closed: LoRA layer " + std::to_string(layer) + " is a full-attention QSA layer; linear_attn." + proj + " is not valid there");
        }
        int expected_in = 0, expected_out = 0;
        detail::expected_shape(spec, module, expected_in, expected_out);
        const TensorView& ta = st.get(keys.a_key);
        const TensorView& tb = st.get(keys.b_key);
        if (ta.shape.size() != 2 || ta.shape[0] != rank || ta.shape[1] != expected_in) {
            throw std::runtime_error("Fail-closed: LoRA A shape mismatch for " + keys.a_key + " (expected [" + std::to_string(rank) + ", " + std::to_string(expected_in) + "])");
        }
        if (tb.shape.size() != 2 || tb.shape[0] != expected_out || tb.shape[1] != rank) {
            throw std::runtime_error("Fail-closed: LoRA B shape mismatch for " + keys.b_key + " (expected [" + std::to_string(expected_out) + ", " + std::to_string(rank) + "])");
        }
        Qwen4LoraProjection p;
        p.layer = layer;
        p.module = module;
        p.rank = rank;
        p.in_dim = expected_in;
        p.out_dim = expected_out;
        p.a = detail::tensor_to_f32(ta, keys.a_key);
        p.b = detail::tensor_to_f32(tb, keys.b_key);
        out.projections.push_back(std::move(p));
    }

    if (has_lm) {
        if (lm_parts.a_key.empty() || lm_parts.b_key.empty()) {
            throw std::runtime_error("Fail-closed: incomplete LoRA A/B pair for lm_head");
        }
        const TensorView& ta = st.get(lm_parts.a_key);
        const TensorView& tb = st.get(lm_parts.b_key);
        if (ta.shape.size() != 2 || ta.shape[0] != rank || ta.shape[1] != spec.hidden_size) {
            throw std::runtime_error("Fail-closed: LoRA A shape mismatch for " + lm_parts.a_key + " (expected [" +
                                     std::to_string(rank) + ", " + std::to_string(spec.hidden_size) + "])");
        }
        if (tb.shape.size() != 2 || tb.shape[0] != spec.vocab_size || tb.shape[1] != rank) {
            throw std::runtime_error("Fail-closed: LoRA B shape mismatch for " + lm_parts.b_key + " (expected [" +
                                     std::to_string(spec.vocab_size) + ", " + std::to_string(rank) + "])");
        }
        Qwen4LoraProjection p;
        p.layer = -1;
        p.rank = rank;
        p.in_dim = spec.hidden_size;
        p.out_dim = spec.vocab_size;
        p.a = detail::tensor_to_f32(ta, lm_parts.a_key);
        p.b = detail::tensor_to_f32(tb, lm_parts.b_key);
        // One non-finite delta word would poison every logit of its row (and with it the argmax), so the
        // lm_head pair is checked here; the dense projections keep their existing contract.
        for (const auto* v : {&p.a, &p.b}) {
            for (float f : *v) {
                if (!std::isfinite(f)) throw std::runtime_error("Fail-closed: LoRA lm_head tensor contains a non-finite value");
            }
        }
        out.lm_head = std::move(p);
        out.has_lm_head = true;
    }
    return out;
}

// XeFITQ v4.1 LoRA bridge: selects DoubleFused vs InputOnly and precomputes rotated
// A_rot / B_rot factors for any Qwen4LoraProjection targeting an XeFITQ v4.1 weight.
struct Qwen4XeFitqLoraPlan {
    XeFitqLoraMode mode = XeFitqLoraMode::Disabled;
    int h_out_mode = 0; // 0 = post-H_out, 1 = H16, 2 = H128
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    float scale = 0.0f;
    std::vector<float> a_rot; // [rank, in_dim]
    std::vector<float> b_rot; // [out_dim, rank] (rotated when mode == DoubleFused, else raw B)
};

inline bool qwen4_xefitq_can_fuse_silu_down(bool has_down_lora,
                                            const XeFitqV4EnvFlags& env = read_xefitq_v4_env_flags()) noexcept {
    return xefitq_can_fuse_silu_down(has_down_lora, env);
}

inline Qwen4XeFitqLoraPlan qwen4_lora_prepare_xefitq(const Qwen4LoraProjection& proj,
                                                     float adapter_scale,
                                                     std::span<const float> suh_f32,
                                                     std::span<const uint8_t> suh_bit1,
                                                     std::span<const float> svh_f32,
                                                     uint32_t in_hadamard_dim,
                                                     uint8_t out_hadamard_dim,
                                                     const XeFitqV4EnvFlags& env = read_xefitq_v4_env_flags()) {
    Qwen4XeFitqLoraPlan plan;
    plan.rank = proj.rank;
    plan.in_dim = proj.in_dim;
    plan.out_dim = proj.out_dim;
    plan.scale = adapter_scale;
    bool svh_has_zero = false;
    for (float v : svh_f32) {
        if (v == 0.0f) { svh_has_zero = true; break; }
    }
    plan.mode = select_xefitq_lora_mode((uint32_t)std::max(0, proj.rank), adapter_scale,
                                        out_hadamard_dim, svh_has_zero, env);
    plan.h_out_mode = xefitq_lora_h_mode(plan.mode, out_hadamard_dim);
    if (plan.mode == XeFitqLoraMode::Disabled) return plan;

    if (!suh_bit1.empty()) {
        plan.a_rot = precompute_xefitq_lora_a_rot_bit1(proj.a, (uint32_t)proj.rank, (uint32_t)proj.in_dim,
                                                      1.0f, in_hadamard_dim, suh_bit1);
    } else if (!suh_f32.empty()) {
        plan.a_rot = precompute_xefitq_lora_a_rot(proj.a, (uint32_t)proj.rank, (uint32_t)proj.in_dim,
                                                 1.0f, in_hadamard_dim, suh_f32);
    } else {
        plan.a_rot = proj.a;
    }
    if (plan.mode == XeFitqLoraMode::DoubleFused && !svh_f32.empty()) {
        plan.b_rot = precompute_xefitq_lora_b_rot(proj.b, (uint32_t)proj.out_dim, (uint32_t)proj.rank,
                                                 (uint32_t)out_hadamard_dim, svh_f32);
    } else {
        plan.b_rot = proj.b;
    }
    return plan;
}

} // namespace xe2
