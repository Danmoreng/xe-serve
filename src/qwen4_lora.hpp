#pragma once
// Runtime PEFT LoRA loader and CPU reference for Qwen4 full-attention q_proj/v_proj adapters.
// The loader is intentionally fail-closed: every tensor in adapter_model.safetensors must be a complete
// q_proj/v_proj LoRA A/B pair on a full-attention layer, with shapes checked against the model geometry.

#include "json_mini.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace xe2 {

struct Qwen4LoraModelSpec {
    int hidden_size = 2048;
    int num_layers = 40;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;
    std::vector<bool> is_linear; // true = GDN linear-attention layer, false = full-attention QSA layer

    int q_proj_dim() const { return 2 * num_heads * head_dim; }     // fused query + sigmoid gate
    int v_proj_dim() const { return num_kv_heads * head_dim; }
};

struct Qwen4LoraProjection {
    int layer = -1;
    bool v_proj = false;       // false = q_proj (fused q+gate), true = v_proj
    int rank = 0;
    std::vector<float> a;      // [rank, hidden_size], row-major FP32
    std::vector<float> b;      // [projection_dim, rank], row-major FP32
};

struct Qwen4LoraAdapter {
    int rank = 0;
    double lora_alpha = 0.0;
    float scale = 0.0f;        // (lora_alpha / rank) * user scale
    std::vector<Qwen4LoraProjection> projections;

    size_t param_count() const {
        size_t n = 0;
        for (const auto& p : projections) n += p.a.size() + p.b.size();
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

namespace detail {

struct Qwen4LoraKey {
    int layer = -1;
    bool v_proj = false;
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

inline bool parse_qwen4_lora_key(const std::string& key, Qwen4LoraKey& out) {
    static const char* kPrefixes[] = {
        "base_model.model.model.layers.",
        "base_model.model.model.language_model.layers.",
        "model.language_model.layers.",
    };
    for (const char* pfx_c : kPrefixes) {
        const std::string pfx(pfx_c);
        if (key.rfind(pfx, 0) != 0) continue;
        size_t pos = pfx.size();
        int layer = -1;
        if (!parse_decimal_int(key, pos, layer)) return false;
        static const std::string mid = ".self_attn.";
        if (key.compare(pos, mid.size(), mid) != 0) return false;
        pos += mid.size();
        bool v_proj = false;
        if (key.compare(pos, 7, "q_proj.") == 0) {
            pos += 7;
        } else if (key.compare(pos, 7, "v_proj.") == 0) {
            v_proj = true;
            pos += 7;
        } else {
            return false;
        }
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
        out = {layer, v_proj, b_matrix};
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

inline std::set<std::string> json_target_modules(const JsonVal& cfg) {
    std::set<std::string> out;
    if (!cfg.has("target_modules")) return out;
    const JsonVal& tm = cfg.at("target_modules");
    if (tm.type == JsonVal::Array) {
        for (const auto& v : tm.arr) {
            if (v.type != JsonVal::String) throw std::runtime_error("Fail-closed: LoRA target_modules entries must be strings");
            out.insert(v.str);
        }
    } else if (tm.type == JsonVal::Object) {
        for (const auto& kv : tm.obj) out.insert(kv.first);
    } else if (tm.type == JsonVal::String) {
        out.insert(tm.str);
    } else {
        throw std::runtime_error("Fail-closed: LoRA target_modules must be a string, array or object");
    }
    return out;
}

} // namespace detail

inline Qwen4LoraAdapter load_qwen4_lora_adapter(const std::string& adapter_dir,
                                                const Qwen4LoraModelSpec& spec,
                                                float user_scale = 1.0f) {
    if (!std::isfinite(user_scale)) {
        throw std::runtime_error("Fail-closed: --lora-scale must be finite");
    }
    if (spec.hidden_size <= 0 || spec.num_layers <= 0 || spec.num_heads <= 0 || spec.num_kv_heads <= 0 || spec.head_dim <= 0 ||
        (int)spec.is_linear.size() != spec.num_layers) {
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
    if (rank64 < 1 || rank64 > 64) {
        throw std::runtime_error("Fail-closed: LoRA rank r must be in 1..64 (got " + std::to_string(rank64) + ")");
    }
    if (!cfg.has("lora_alpha") || cfg.at("lora_alpha").type != JsonVal::Number ||
        !std::isfinite(cfg.at("lora_alpha").num) || cfg.at("lora_alpha").num <= 0.0) {
        throw std::runtime_error("Fail-closed: LoRA lora_alpha must be a positive finite number");
    }
    const int rank = (int)rank64;
    const double alpha = cfg.at("lora_alpha").num;

    const std::set<std::string> targets = detail::json_target_modules(cfg);
    for (const std::string& t : targets) {
        if (t != "q_proj" && t != "v_proj") {
            throw std::runtime_error("Fail-closed: unsupported LoRA target module '" + t + "' (supported: q_proj, v_proj)");
        }
    }

    SafetensorsStore st;
    st.open_file(adapter_dir + "/adapter_model.safetensors");
    if (st.num_tensors() == 0) {
        throw std::runtime_error("Fail-closed: LoRA adapter_model.safetensors is empty");
    }

    struct Parts { std::string a_key, b_key; };
    std::map<std::pair<int, bool>, Parts> parts;
    for (const auto& kv : st.tensors()) {
        detail::Qwen4LoraKey parsed;
        if (!detail::parse_qwen4_lora_key(kv.first, parsed)) {
            throw std::runtime_error("Fail-closed: unrecognized LoRA tensor/target module '" + kv.first + "'");
        }
        const std::string proj = parsed.v_proj ? "v_proj" : "q_proj";
        if (!targets.empty() && !targets.count(proj)) {
            throw std::runtime_error("Fail-closed: LoRA tensor '" + kv.first + "' is not listed in target_modules");
        }
        auto& p = parts[{parsed.layer, parsed.v_proj}];
        std::string& slot = parsed.b_matrix ? p.b_key : p.a_key;
        if (!slot.empty()) throw std::runtime_error("Fail-closed: duplicate LoRA tensor '" + kv.first + "'");
        slot = kv.first;
    }
    if (parts.empty()) {
        throw std::runtime_error("Fail-closed: LoRA adapter has no q_proj/v_proj tensors");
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
        const bool v_proj = kv.first.second;
        const Parts& keys = kv.second;
        const std::string proj = v_proj ? "v_proj" : "q_proj";
        if (keys.a_key.empty() || keys.b_key.empty()) {
            throw std::runtime_error("Fail-closed: incomplete LoRA A/B pair for layers." + std::to_string(layer) + ".self_attn." + proj);
        }
        if (layer < 0 || layer >= spec.num_layers) {
            throw std::runtime_error("Fail-closed: LoRA layer " + std::to_string(layer) + " outside 0.." + std::to_string(spec.num_layers - 1));
        }
        if (spec.is_linear[(size_t)layer]) {
            throw std::runtime_error("Fail-closed: LoRA layer " + std::to_string(layer) + " is a GDN linear-attention layer, not a full-attention QSA layer");
        }
        const int expected_n = v_proj ? spec.v_proj_dim() : spec.q_proj_dim();
        const TensorView& ta = st.get(keys.a_key);
        const TensorView& tb = st.get(keys.b_key);
        if (ta.shape.size() != 2 || ta.shape[0] != rank || ta.shape[1] != spec.hidden_size) {
            throw std::runtime_error("Fail-closed: LoRA A shape mismatch for " + keys.a_key + " (expected [" + std::to_string(rank) + ", " + std::to_string(spec.hidden_size) + "])");
        }
        if (tb.shape.size() != 2 || tb.shape[0] != expected_n || tb.shape[1] != rank) {
            throw std::runtime_error("Fail-closed: LoRA B shape mismatch for " + keys.b_key + " (expected [" + std::to_string(expected_n) + ", " + std::to_string(rank) + "])");
        }
        Qwen4LoraProjection p;
        p.layer = layer;
        p.v_proj = v_proj;
        p.rank = rank;
        p.a = detail::tensor_to_f32(ta, keys.a_key);
        p.b = detail::tensor_to_f32(tb, keys.b_key);
        out.projections.push_back(std::move(p));
    }
    return out;
}

} // namespace xe2
