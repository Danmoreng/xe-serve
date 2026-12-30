// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "muse_glimmer_vision.hpp"
#include "vision_sidecar.hpp"
#include "env_flag.hpp"
#include "json_mini.hpp"
#include "l0_runtime.hpp"
#include "qwen4_exl3.hpp"
#include "safetensors.hpp"
#include "webp_dynload.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#define STBI_NO_STDIO
#include "../third_party/stb_image.h"
#pragma GCC diagnostic pop

namespace xe2 {

namespace {

constexpr const char* kPatchEmbKey = "vision_tower.patch_embedder.patch_embedding.weight";


inline uint32_t ceil_div_u32(int a, int b) noexcept {
    return static_cast<uint32_t>((a + b - 1) / b);
}

inline float f16_to_f32_host(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            const float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_host(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 255u) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int sh = 14 - e;
        uint32_t hm = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u);
        const uint32_t mid = 1u << (sh - 1);
        if (rem > mid || (rem == mid && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0;
            ++e;
            if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | hm);
}

inline size_t tensor_num_elems(const TensorView& tv) noexcept {
    size_t n = 1;
    for (int64_t d : tv.shape) n *= static_cast<size_t>(d);
    return n;
}

bool read_json_file(const std::filesystem::path& path, JsonVal& out) {
    if (!std::filesystem::exists(path)) return false;
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return JsonParser::try_parse_strict(txt, out) && out.type == JsonVal::Object;
}

int opt_int_field(const JsonVal& obj, const char* key, int def, const char* ctx) {
    if (!obj.has(key) || obj.at(key).type == JsonVal::Null) return def;
    if (!obj.at(key).is_integral_number()) {
        throw std::runtime_error(std::string(ctx) + ": expected integer for '" + key + "'");
    }
    return static_cast<int>(obj.at(key).as_int());
}

double opt_num_field(const JsonVal& obj, const char* key, double def, const char* ctx) {
    if (!obj.has(key) || obj.at(key).type == JsonVal::Null) return def;
    if (obj.at(key).type != JsonVal::Number || !std::isfinite(obj.at(key).num)) {
        throw std::runtime_error(std::string(ctx) + ": expected finite number for '" + key + "'");
    }
    return obj.at(key).num;
}

std::string opt_str_field(const JsonVal& obj, const char* key, const std::string& def, const char* ctx) {
    if (!obj.has(key) || obj.at(key).type == JsonVal::Null) return def;
    if (obj.at(key).type != JsonVal::String) {
        throw std::runtime_error(std::string(ctx) + ": expected string for '" + key + "'");
    }
    return obj.at(key).str;
}

struct MuseVisionConfig {
    int image_token_id = 200092;
    int adapter_in_dim = 6144;         // config.out_hidden_size
    int projector_hidden_size = 4096;  // config.projector_hidden_size
    std::string projector_act = "gelu";
    int text_hidden_size = 6656;       // text_config.hidden_size
    float perception_norm_eps = 1e-6f; // text_config.rms_norm_eps (default 1e-6 if absent)

    int hidden_size = 1536;
    int intermediate_size = 8960;
    int num_attention_heads = 16;
    int head_dim = 96;
    int num_hidden_layers = 50;
    float layer_norm_eps = 1e-5f;
    int patch_size = 14;
    int patch_temporal = 2;
    int merge_size = 2;
    int pos_emb_height = 32;
    int pos_emb_width = 32;
    float rope_theta = 10000.0f;
    std::string hidden_act = "gelu";
    std::vector<std::string> layer_types;

    // Processor defaults
    int max_image_tokens = 4096;
    std::array<float, 3> image_mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std{0.5f, 0.5f, 0.5f};

    int raw_patch_k() const noexcept { return patch_temporal * 3 * patch_size * patch_size; }
    int pad_patch_k() const noexcept { return ((raw_patch_k() + 63) / 64) * 64; }

    static MuseVisionConfig from_dir(const std::string& model_dir) {
        constexpr const char* kCtx = "MuseGlimmerVision";
        const std::filesystem::path dir(model_dir);
        JsonVal root;
        if (!read_json_file(dir / "config.json", root)) {
            throw std::runtime_error("MuseGlimmerVision: missing or malformed config.json in " + model_dir);
        }
        if (root.has("language_model_only") && root.at("language_model_only").type == JsonVal::Bool &&
            root.at("language_model_only").b) {
            throw std::runtime_error("MuseGlimmerVision: checkpoint is marked language_model_only=true");
        }
        if (!root.has("vision_config") || root.at("vision_config").type != JsonVal::Object) {
            throw std::runtime_error("MuseGlimmerVision: config.json has no vision_config object");
        }
        const JsonVal& vc = root.at("vision_config");
        const JsonVal* tc = (root.has("text_config") && root.at("text_config").type == JsonVal::Object)
                                ? &root.at("text_config")
                                : nullptr;

        MuseVisionConfig c;
        if (root.has("image_token_id") && root.at("image_token_id").type != JsonVal::Null) {
            c.image_token_id = opt_int_field(root, "image_token_id", 200092, kCtx);
        } else if (tc && tc->has("image_token_id") && tc->at("image_token_id").type != JsonVal::Null) {
            c.image_token_id = opt_int_field(*tc, "image_token_id", 200092, kCtx);
        }
        c.adapter_in_dim        = opt_int_field(root, "out_hidden_size", 6144, kCtx);
        c.projector_hidden_size = opt_int_field(root, "projector_hidden_size", 4096, kCtx);
        c.projector_act         = opt_str_field(root, "projector_hidden_act", "gelu", kCtx);
        if (tc) {
            c.text_hidden_size    = opt_int_field(*tc, "hidden_size", 6656, kCtx);
            c.perception_norm_eps = static_cast<float>(opt_num_field(*tc, "rms_norm_eps", 1e-6, kCtx));
        }

        c.hidden_size         = opt_int_field(vc, "hidden_size", 1536, kCtx);
        c.intermediate_size   = opt_int_field(vc, "intermediate_size", 8960, kCtx);
        c.num_attention_heads = opt_int_field(vc, "num_attention_heads", 16, kCtx);
        c.num_hidden_layers   = opt_int_field(vc, "num_hidden_layers", 50, kCtx);
        c.layer_norm_eps      = static_cast<float>(opt_num_field(vc, "layer_norm_eps", 1e-5, kCtx));
        c.patch_size          = opt_int_field(vc, "patch_size", 14, kCtx);
        c.patch_temporal      = opt_int_field(vc, "patch_temporal", 2, kCtx);
        c.merge_size          = opt_int_field(vc, "merge_size", 2, kCtx);
        c.pos_emb_height      = opt_int_field(vc, "pos_emb_height", 32, kCtx);
        c.pos_emb_width       = opt_int_field(vc, "pos_emb_width", 32, kCtx);
        c.hidden_act          = opt_str_field(vc, "hidden_act", "gelu", kCtx);

        if (vc.has("rope_parameters") && vc.at("rope_parameters").type == JsonVal::Object &&
            vc.at("rope_parameters").has("rope_theta")) {
            c.rope_theta = static_cast<float>(opt_num_field(vc.at("rope_parameters"), "rope_theta", 10000.0, kCtx));
        } else if (vc.has("rope_theta") && vc.at("rope_theta").type != JsonVal::Null) {
            c.rope_theta = static_cast<float>(opt_num_field(vc, "rope_theta", 10000.0, kCtx));
        }

        if (vc.has("layer_types") && vc.at("layer_types").type == JsonVal::Array) {
            c.layer_types.reserve(vc.at("layer_types").arr.size());
            for (const auto& item : vc.at("layer_types").arr) {
                if (item.type != JsonVal::String ||
                    (item.str != "window_attention" && item.str != "full_attention")) {
                    throw std::runtime_error("MuseGlimmerVision: unsupported vision_config.layer_types entry");
                }
                c.layer_types.push_back(item.str);
            }
        } else {
            c.layer_types.assign(static_cast<size_t>(std::max(0, c.num_hidden_layers)), "full_attention");
        }

        // Optional processor_config.json / preprocessor_config.json
        JsonVal proc;
        if (read_json_file(dir / "processor_config.json", proc) ||
            read_json_file(dir / "preprocessor_config.json", proc)) {
            const JsonVal& ip = (proc.has("image_processor") && proc.at("image_processor").type == JsonVal::Object)
                                    ? proc.at("image_processor")
                                    : proc;
            c.max_image_tokens = opt_int_field(ip, "max_image_tokens", c.max_image_tokens, kCtx);
            c.patch_size       = opt_int_field(ip, "patch_size", c.patch_size, kCtx);
            c.merge_size       = opt_int_field(ip, "merge_size", c.merge_size, kCtx);
            c.patch_temporal   = opt_int_field(ip, "temporal_patch_size", c.patch_temporal, kCtx);

            auto parse_vec3 = [&](const char* key, std::array<float, 3>& dst) {
                if (!ip.has(key) || ip.at(key).type == JsonVal::Null) return;
                const auto& v = ip.at(key);
                if (v.type == JsonVal::Number && std::isfinite(v.num)) {
                    dst = {static_cast<float>(v.num), static_cast<float>(v.num), static_cast<float>(v.num)};
                } else if (v.type == JsonVal::Array && v.arr.size() == 3u) {
                    for (size_t i = 0; i < 3; ++i) {
                        if (v.arr[i].type != JsonVal::Number || !std::isfinite(v.arr[i].num)) {
                            throw std::runtime_error(std::string(kCtx) + ": invalid numeric entry in " + key);
                        }
                        dst[i] = static_cast<float>(v.arr[i].num);
                    }
                } else {
                    throw std::runtime_error(std::string(kCtx) + ": expected 3-element array for " + key);
                }
            };
            parse_vec3("image_mean", c.image_mean);
            parse_vec3("image_std", c.image_std);
        }

        c.validate();
        return c;
    }

    void validate() const {
        if (hidden_size <= 0 || (hidden_size % 64) != 0) {
            throw std::runtime_error("MuseGlimmerVision: hidden_size must be a positive multiple of 64");
        }
        if (intermediate_size <= 0 || (intermediate_size % 64) != 0) {
            throw std::runtime_error("MuseGlimmerVision: intermediate_size must be a positive multiple of 64");
        }
        if (num_attention_heads <= 0 || (hidden_size % num_attention_heads) != 0) {
            throw std::runtime_error("MuseGlimmerVision: hidden_size must be divisible by num_attention_heads");
        }
        const int hd = hidden_size / num_attention_heads;
        if (hd != 96) {
            throw std::runtime_error("MuseGlimmerVision: unsupported vision head_dim=" + std::to_string(hd) +
                                     " (expected 96)");
        }
        if (num_hidden_layers <= 0 || layer_types.size() != static_cast<size_t>(num_hidden_layers)) {
            throw std::runtime_error("MuseGlimmerVision: layer_types length must equal num_hidden_layers");
        }
        if (patch_size <= 0 || patch_temporal <= 0 || merge_size != 2) {
            throw std::runtime_error("MuseGlimmerVision: requires patch_size>0, patch_temporal>0, merge_size==2");
        }
        if (pos_emb_height <= 0 || pos_emb_height != pos_emb_width) {
            throw std::runtime_error("MuseGlimmerVision: requires square positive pos_emb_height == pos_emb_width");
        }
        if (adapter_in_dim != hidden_size * merge_size * merge_size) {
            throw std::runtime_error("MuseGlimmerVision: out_hidden_size must equal hidden_size * merge_size^2");
        }
        if (projector_hidden_size <= 0 || (projector_hidden_size % 64) != 0 ||
            text_hidden_size <= 0 || (text_hidden_size % 64) != 0) {
            throw std::runtime_error("MuseGlimmerVision: projector/text hidden sizes must be positive multiples of 64");
        }
        if (hidden_act != "gelu" || projector_act != "gelu") {
            throw std::runtime_error("MuseGlimmerVision: unsupported activation (expected 'gelu')");
        }
        if (!(layer_norm_eps > 0.0f) || !(perception_norm_eps > 0.0f) || !(rope_theta > 0.0f) || max_image_tokens <= 0) {
            throw std::runtime_error("MuseGlimmerVision: eps, rope_theta, and max_image_tokens must be > 0");
        }
        for (float s : image_std) {
            if (!(s > 0.0f)) throw std::runtime_error("MuseGlimmerVision: image_std must be > 0");
        }
    }
};

enum class VisLinFmt : uint8_t {
    BF16 = 0,
    Q4_G32 = 1,
    I8_G32 = 2,
};

struct VisLinear {
    VisLinFmt fmt = VisLinFmt::BF16;
    int N = 0;
    int K = 0;
    void* w_dev = nullptr;    // BF16 [N, K] | Q4 U8 [N, K/2] | I8 [N, K]
    void* sc_dev = nullptr;   // F16 [N, K/32]
    void* mn_dev = nullptr;   // F16 [N, K/32] (Q4 only)
    void* bias_dev = nullptr; // optional BF16 [N]
    bool native_bf16 = false; // excludes unpacked EXL3 and converted weights
    bool host = false;        // w_dev is BF16 in pinned host RAM: stage it in VRAM before use

    size_t bf16_bytes() const { return static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t); }
};

struct VisLayerNorm {
    void* w_dev = nullptr; // BF16 [D]
    void* b_dev = nullptr; // BF16 [D]
};

struct VisLayerWeights {
    VisLayerNorm norm1;
    VisLayerNorm norm2;
    VisLinear q_proj;
    VisLinear k_proj;
    VisLinear v_proj;
    VisLinear proj;
    VisLinear fc1;
    VisLinear fc2;
};

struct DevBuf {
    L0Runtime* rt = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;

    DevBuf() = default;
    DevBuf(L0Runtime& r, size_t nbytes) : rt(&r), bytes(std::max<size_t>(nbytes, 64)) {
        ptr = rt->alloc_device(bytes, 64);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : rt(o.rt), ptr(o.ptr), bytes(o.bytes) {
        o.rt = nullptr;
        o.ptr = nullptr;
        o.bytes = 0;
    }
    ~DevBuf() { reset(); }
    void reset() noexcept {
        if (rt && ptr) {
            try {
                rt->free_device(ptr, bytes);
            } catch (...) {
            }
        }
        rt = nullptr;
        ptr = nullptr;
        bytes = 0;
    }
};

template <typename T>
void upload_vec_synced(L0Runtime& rt, void* dst_dev, const std::vector<T>& src) {
    if (src.empty()) return;
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.h2d(dst_dev, src.data(), src.size() * sizeof(T));
    rt.sync();
}

void read_tensor_bf16_host(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                           const TensorView& tv, std::vector<uint16_t>& out) {
    const size_t n = tensor_num_elems(tv);
    out.resize(n);
    if (tv.dtype == "BF16") {
        stream.read_host(st, tv, out.data());
    } else if (tv.dtype == "F16") {
        std::vector<uint16_t> tmp(n);
        stream.read_host(st, tv, tmp.data());
        for (size_t i = 0; i < n; ++i) out[i] = muse_vision::f32_to_bf16(f16_to_f32_host(tmp[i]));
    } else if (tv.dtype == "F32") {
        std::vector<float> tmp(n);
        stream.read_host(st, tv, tmp.data());
        for (size_t i = 0; i < n; ++i) out[i] = muse_vision::f32_to_bf16(tmp[i]);
    } else {
        throw std::runtime_error("MuseGlimmerVision: unsupported floating tensor dtype '" + tv.dtype + "'");
    }
}

void read_tensor_f16_host(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                          const TensorView& tv, std::vector<uint16_t>& out) {
    const size_t n = tensor_num_elems(tv);
    out.resize(n);
    if (tv.dtype == "F16") {
        stream.read_host(st, tv, out.data());
    } else if (tv.dtype == "BF16") {
        std::vector<uint16_t> tmp(n);
        stream.read_host(st, tv, tmp.data());
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_host(muse_vision::bf16_to_f32(tmp[i]));
    } else if (tv.dtype == "F32") {
        std::vector<float> tmp(n);
        stream.read_host(st, tv, tmp.data());
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_host(tmp[i]);
    } else {
        throw std::runtime_error("MuseGlimmerVision: unsupported scale/min dtype '" + tv.dtype + "'");
    }
}

// Fail-closed geometry check, then CPU unpack of one EXL3 mul1 linear into BF16 [N, K] (dst may be pinned host RAM).
void unpack_exl3_linear_bf16(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream, const std::string& base,
                             int N, int K, uint16_t* dst) {
    auto fail = [&](const std::string& what) {
        throw std::runtime_error("MuseGlimmerVision: EXL3 linear '" + base + "' " + what);
    };
    if (!st.has(base + ".mul1")) fail("has no .mul1 marker (only the 'mul1' codebook is supported)");
    if (!st.has(base + ".suh") || !st.has(base + ".svh")) fail("is missing .suh or .svh");
    const TensorView& tr = st.get(base + ".trellis");
    if ((tr.dtype != "I16" && tr.dtype != "U16") || tr.shape.size() != 3 || tr.shape[2] <= 0 || (tr.shape[2] % 8) != 0)
        fail("has an invalid .trellis dtype/shape");
    const int bits2 = static_cast<int>(tr.shape[2] / 8);
    if (!exl3_valid_bits2(bits2)) fail("has an unsupported bitrate (bits2=" + std::to_string(bits2) + ")");
    const int64_t full_K = (int64_t(K) + 127) / 128 * 128, full_N = (int64_t(N) + 127) / 128 * 128;
    if (tr.shape[0] * 16 != full_K || tr.shape[1] * 16 != full_N) fail("does not match the vision_config geometry");
    auto read_scale = [&](const char* suffix, int64_t n) {
        const TensorView& tv = st.get(base + suffix);
        if (tv.shape != std::vector<int64_t>{n}) fail(std::string("has an invalid ") + suffix + " shape");
        std::vector<uint16_t> f16;
        read_tensor_f16_host(st, stream, tv, f16);
        std::vector<float> out(f16.size());
        for (size_t i = 0; i < f16.size(); ++i) out[i] = f16_to_f32_host(f16[i]);
        return out;
    };
    const std::vector<float> suh = read_scale(".suh", full_K), svh = read_scale(".svh", full_N);
    exl3_unpack_matrix_bf16_crop(reinterpret_cast<const uint16_t*>(tr.data), suh.data(), svh.data(),
                                 static_cast<int>(full_K), static_cast<int>(full_N), K, N, bits2, dst);
}

} // namespace

struct MuseGlimmerVisionEncoder::Impl {
    L0Runtime* rt = nullptr;
    MuseVisionConfig cfg;
    size_t weight_bytes = 0;
    std::vector<std::pair<void*, size_t>> weight_allocs;
    // Host-RAM residency: linear weights stay BF16 in pinned host RAM and are staged in d_w_tmp one at a time.
    bool host_weights = false;
    size_t host_bytes = 0;
    std::vector<void*> host_allocs;

    // Modules & kernels
    ze_module_handle_t mod256 = nullptr;
    ze_module_handle_t mod128 = nullptr;
    ze_kernel_handle_t k_bf16_gemm_xmx = nullptr;
    ze_kernel_handle_t k_bf16_gemm_wide = nullptr; // same bytes, faster from ~100 rows; null on older kernel packs
    ze_kernel_handle_t k_vis_dequant_q4 = nullptr;
    ze_kernel_handle_t k_vis_dequant_i8 = nullptr;
    ze_kernel_handle_t k_vis_add_pos_emb = nullptr;
    ze_kernel_handle_t k_vis_norm = nullptr;
    ze_kernel_handle_t k_vis_bias_act_res = nullptr;
    ze_kernel_handle_t k_vis_gather_rows = nullptr;
    ze_kernel_handle_t k_vis_rope_2d = nullptr;
    ze_kernel_handle_t k_vis_attn = nullptr;
    ze_kernel_handle_t k_vis_attn_xmx = nullptr; // null on older kernel packs, or with XE_MUSE_VIS_XMX_ATTN=0
    ze_kernel_handle_t k_vis_fc1_gelu = nullptr; // optional on older kernel packs
    ze_kernel_handle_t k_vis_pixel_shuffle = nullptr;

    // Weights
    void* w_patch_emb = nullptr; // BF16 [D, pad_k]
    void* w_pos_table = nullptr; // BF16 [side*side, D]
    VisLayerNorm ln_pre;
    VisLayerNorm ln_post;
    std::vector<VisLayerWeights> layers;
    VisLinear adapter_fc1; // [4096, 6144]
    VisLinear adapter_fc2; // [4096, 4096]
    VisLinear vision_proj; // [6656, 4096]

    // Reusable BF16 dequant scratch (max N*K across quantized vision linears, ~26.25 MiB)
    void* d_w_tmp = nullptr;
    size_t d_w_tmp_bytes = 0;

    static constexpr int kHostMlpRows = 4096; // multiple of the 32-row GEMM work-group

    std::mutex gpu_mu;
    Qwen4ImageCache cache;
    explicit Impl(size_t cache_bytes) : cache(cache_bytes) {}

    ~Impl() {
        if (!rt) return;
        for (auto it = weight_allocs.rbegin(); it != weight_allocs.rend(); ++it) {
            try {
                rt->free_device(it->first, it->second);
            } catch (...) {
            }
        }
        weight_allocs.clear();
        for (void* p : host_allocs) {
            try {
                rt->free_host(p);
            } catch (...) {
            }
        }
    }

    uint16_t* alloc_host_weight(size_t bytes) {
        void* p = rt->alloc_host(bytes, 64);
        host_allocs.push_back(p);
        host_bytes += bytes;
        return static_cast<uint16_t*>(p);
    }

    void* alloc_weight(size_t bytes) {
        const size_t sz = std::max<size_t>(bytes, 64);
        void* p = rt->alloc_device(sz, 64);
        weight_allocs.emplace_back(p, sz);
        weight_bytes += sz;
        return p;
    }

    void* upload_bf16_tensor(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                             const std::string& name, size_t expected_elems) {
        if (!st.has(name)) {
            throw std::runtime_error("MuseGlimmerVision: missing required tensor '" + name + "'");
        }
        const TensorView& tv = st.get(name);
        if (tensor_num_elems(tv) != expected_elems) {
            throw std::runtime_error("MuseGlimmerVision: shape mismatch for '" + name + "' (expected " +
                                     std::to_string(expected_elems) + " elems, got " +
                                     std::to_string(tensor_num_elems(tv)) + ")");
        }
        void* dev = alloc_weight(expected_elems * 2u);
        if (tv.dtype == "BF16") {
            stream.upload(st, tv, dev);
        } else {
            std::vector<uint16_t> host;
            read_tensor_bf16_host(st, stream, tv, host);
            upload_vec_synced(*rt, dev, host);
        }
        return dev;
    }

    VisLayerNorm load_ln(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                         const std::string& base, int D) {
        VisLayerNorm ln;
        ln.w_dev = upload_bf16_tensor(st, stream, base + ".weight", static_cast<size_t>(D));
        ln.b_dev = upload_bf16_tensor(st, stream, base + ".bias", static_cast<size_t>(D));
        return ln;
    }

    VisLinear load_linear(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                          const std::string& base, int N, int K, bool allow_bias) {
        VisLinear lin;
        lin.N = N;
        lin.K = K;

        const std::string k_packed = base + ".weight_packed";
        const std::string k_weight = base + ".weight";
        const std::string k_scale  = base + ".weight_scale";
        const std::string k_min    = base + ".weight_min";
        const std::string k_offset = base + ".weight_offset";
        const std::string k_bias   = base + ".bias";

        if (st.has(k_offset)) {
            throw std::runtime_error("MuseGlimmerVision: unexpected weight_offset on vision linear '" + base +
                                     "' (expected int4_affine weight_min, int8_symmetric, or BF16)");
        }

        if (host_weights && (st.has(k_packed) || st.has(k_scale))) {
            throw std::runtime_error("MuseGlimmerVision: --vision-residency ram supports BF16 and EXL3 vision weights only ('" +
                                     base + "' is INT4/INT8)");
        }

        if (st.has(base + ".trellis")) {
            lin.fmt = VisLinFmt::BF16;
            if (host_weights) {
                lin.host = true;
                lin.w_dev = alloc_host_weight(lin.bf16_bytes());
                unpack_exl3_linear_bf16(st, stream, base, N, K, static_cast<uint16_t*>(lin.w_dev));
            } else {
                std::vector<uint16_t> bf16(static_cast<size_t>(N) * static_cast<size_t>(K));
                unpack_exl3_linear_bf16(st, stream, base, N, K, bf16.data());
                lin.w_dev = alloc_weight(lin.bf16_bytes());
                upload_vec_synced(*rt, lin.w_dev, bf16);
            }
        } else if (st.has(k_packed)) {
            if (!st.has(k_scale) || !st.has(k_min)) {
                throw std::runtime_error("MuseGlimmerVision: int4_affine linear '" + base +
                                         "' missing weight_scale or weight_min");
            }
            if ((K % 32) != 0) {
                throw std::runtime_error("MuseGlimmerVision: int4_affine linear '" + base + "' requires K % 32 == 0");
            }
            const TensorView& tv_p = st.get(k_packed);
            const TensorView& tv_s = st.get(k_scale);
            const TensorView& tv_m = st.get(k_min);
            const size_t exp_p = static_cast<size_t>(N) * static_cast<size_t>(K / 2);
            const size_t exp_g = static_cast<size_t>(N) * static_cast<size_t>(K / 32);
            if (tv_p.dtype != "U8" || tv_p.shape.size() != 2 || tv_p.shape[0] != N || tv_p.shape[1] != K / 2 ||
                tv_p.nbytes != exp_p) {
                throw std::runtime_error("MuseGlimmerVision: invalid weight_packed dtype/shape for '" + base + "'");
            }
            if (tv_s.shape.size() != 2 || tv_s.shape[0] != N || tv_s.shape[1] != K / 32 ||
                tv_m.shape.size() != 2 || tv_m.shape[0] != N || tv_m.shape[1] != K / 32) {
                throw std::runtime_error("MuseGlimmerVision: invalid weight_scale/weight_min shape for '" + base +
                                         "' (expected gs=32 [" + std::to_string(N) + "," + std::to_string(K / 32) + "])");
            }
            lin.fmt = VisLinFmt::Q4_G32;
            lin.w_dev  = alloc_weight(exp_p);
            lin.sc_dev = alloc_weight(exp_g * 2u);
            lin.mn_dev = alloc_weight(exp_g * 2u);
            stream.upload(st, tv_p, lin.w_dev);
            if (tv_s.dtype == "F16") {
                stream.upload(st, tv_s, lin.sc_dev);
            } else {
                std::vector<uint16_t> h;
                read_tensor_f16_host(st, stream, tv_s, h);
                upload_vec_synced(*rt, lin.sc_dev, h);
            }
            if (tv_m.dtype == "F16") {
                stream.upload(st, tv_m, lin.mn_dev);
            } else {
                std::vector<uint16_t> h;
                read_tensor_f16_host(st, stream, tv_m, h);
                upload_vec_synced(*rt, lin.mn_dev, h);
            }
        } else if (st.has(k_weight) && st.has(k_scale)) {
            if (st.has(k_min)) {
                throw std::runtime_error("MuseGlimmerVision: unexpected weight_min on int8 linear '" + base + "'");
            }
            if ((K % 32) != 0) {
                throw std::runtime_error("MuseGlimmerVision: int8_symmetric linear '" + base + "' requires K % 32 == 0");
            }
            const TensorView& tv_w = st.get(k_weight);
            const TensorView& tv_s = st.get(k_scale);
            const size_t exp_w = static_cast<size_t>(N) * static_cast<size_t>(K);
            const size_t exp_g = static_cast<size_t>(N) * static_cast<size_t>(K / 32);
            if (tv_w.dtype != "I8" || tv_w.shape.size() != 2 || tv_w.shape[0] != N || tv_w.shape[1] != K ||
                tv_w.nbytes != exp_w) {
                throw std::runtime_error("MuseGlimmerVision: invalid I8 weight dtype/shape for '" + base + "'");
            }
            if (tv_s.shape.size() != 2 || tv_s.shape[0] != N || tv_s.shape[1] != K / 32) {
                throw std::runtime_error("MuseGlimmerVision: invalid I8 weight_scale shape for '" + base + "'");
            }
            lin.fmt = VisLinFmt::I8_G32;
            lin.w_dev  = alloc_weight(exp_w);
            lin.sc_dev = alloc_weight(exp_g * 2u);
            stream.upload(st, tv_w, lin.w_dev);
            if (tv_s.dtype == "F16") {
                stream.upload(st, tv_s, lin.sc_dev);
            } else {
                std::vector<uint16_t> h;
                read_tensor_f16_host(st, stream, tv_s, h);
                upload_vec_synced(*rt, lin.sc_dev, h);
            }
        } else if (st.has(k_weight)) {
            const TensorView& tv_w = st.get(k_weight);
            if (tv_w.shape.size() != 2 || tv_w.shape[0] != N || tv_w.shape[1] != K) {
                throw std::runtime_error("MuseGlimmerVision: shape mismatch for BF16 linear '" + base + "'");
            }
            lin.fmt = VisLinFmt::BF16;
            lin.native_bf16 = tv_w.dtype == "BF16";
            if (host_weights) {
                std::vector<uint16_t> bf16;
                read_tensor_bf16_host(st, stream, tv_w, bf16);
                lin.host = true;
                lin.w_dev = alloc_host_weight(lin.bf16_bytes());
                std::memcpy(lin.w_dev, bf16.data(), lin.bf16_bytes());
            } else {
                lin.w_dev = upload_bf16_tensor(st, stream, k_weight, static_cast<size_t>(N) * static_cast<size_t>(K));
            }
        } else {
            throw std::runtime_error("MuseGlimmerVision: missing weight tensor for '" + base + "'");
        }

        if (allow_bias && st.has(k_bias)) {
            lin.bias_dev = upload_bf16_tensor(st, stream, k_bias, static_cast<size_t>(N));
        }
        return lin;
    }

    // C[M, N] = A[M, K] @ B[N, K]^T
    void launch_gemm(void* a, void* b, void* c, int M, int K, int N) {
        if (k_bf16_gemm_wide && M >= 128 && K % 32 == 0 && N % 32 == 0) {
            rt->launch(k_bf16_gemm_wide, ceil_div_u32(N, 128), ceil_div_u32(M, 256), 1, 512, 1, 1, a, b, c, M, K, N);
        } else {
            rt->launch(k_bf16_gemm_xmx, ceil_div_u32(N, 64), ceil_div_u32(M, 32), 1, 64, 1, 1, a, b, c, M, K, N);
        }
    }

    // Returns the BF16 [N, K] weight in VRAM: dequantizes or copies it into `tmp` unless it already lives there.
    // The command list is in order, so a later stage into the same `tmp` waits for the GEMM that reads this one.
    void* stage_weight(const VisLinear& lin, void* tmp) {
        if (lin.host) {
            rt->h2d(tmp, lin.w_dev, lin.bf16_bytes());
            return tmp;
        }
        if (lin.fmt == VisLinFmt::Q4_G32) {
            const int total_g = lin.N * (lin.K >> 5);
            rt->launch(k_vis_dequant_q4, ceil_div_u32(total_g, 8), 1, 1, 128, 1, 1,
                       lin.w_dev, lin.sc_dev, lin.mn_dev, tmp, lin.N, lin.K);
            return tmp;
        }
        if (lin.fmt == VisLinFmt::I8_G32) {
            const int total_g = lin.N * (lin.K >> 5);
            rt->launch(k_vis_dequant_i8, ceil_div_u32(total_g, 8), 1, 1, 128, 1, 1,
                       lin.w_dev, lin.sc_dev, tmp, lin.N, lin.K);
            return tmp;
        }
        return lin.w_dev;
    }

    void run_linear(const VisLinear& lin, void* d_in, void* d_gemm_out, int M, void* d_res_io, int act_mode) {
        run_staged(lin, stage_weight(lin, d_w_tmp), d_in, d_gemm_out, M, d_res_io, act_mode);
    }

    // Launches: BF16 XMX GEMM (A[M, K] @ W[N, K]^T) -> optional bias/GELU/residual.
    // When act_mode == 2, residual `res_io` is updated in-place: res_io = res_io + bf16(gemm_out + bias).
    void run_staged(const VisLinear& lin, void* w_bf16, void* d_in, void* d_gemm_out, int M,
                    void* d_res_io, int act_mode) {
        launch_gemm(d_in, w_bf16, d_gemm_out, M, lin.K, lin.N);

        const int has_bias = (lin.bias_dev != nullptr) ? 1 : 0;
        if (has_bias || act_mode != 0) {
            void* bias_ptr = lin.bias_dev ? lin.bias_dev : d_gemm_out;
            void* res_ptr  = (act_mode == 2 && d_res_io) ? d_res_io : d_gemm_out;
            void* out_ptr  = (act_mode == 2 && d_res_io) ? d_res_io : d_gemm_out;
            rt->launch(k_vis_bias_act_res, ceil_div_u32(lin.N, 128), static_cast<uint32_t>(M), 1, 128, 1, 1,
                       d_gemm_out, bias_ptr, res_ptr, out_ptr, M, lin.N, has_bias, act_mode);
        }
    }

    void init_kernels(const std::string& kernel_dir) {
        mod256 = rt->load_module(kernel_dir, "muse_glimmer_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        mod128 = rt->load_module(kernel_dir, "muse_glimmer_ops_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");

        k_bf16_gemm_xmx     = rt->get_kernel(mod256, "mg_bf16_gemm_xmx_bf16");
        k_bf16_gemm_wide    = rt->try_get_kernel(mod256, "mg_bf16_gemm_xmx_wide_bf16");
        k_vis_dequant_q4    = rt->get_kernel(mod128, "mg_vis_dequant_q4_g32_bf16");
        k_vis_dequant_i8    = rt->get_kernel(mod128, "mg_vis_dequant_i8_g32_bf16");
        k_vis_add_pos_emb   = rt->get_kernel(mod128, "mg_vis_add_pos_emb_bf16");
        k_vis_norm          = rt->get_kernel(mod128, "mg_vis_norm_bf16");
        k_vis_bias_act_res  = rt->get_kernel(mod128, "mg_vis_add_bias_act_res_bf16");
        k_vis_gather_rows   = rt->get_kernel(mod128, "mg_vis_gather_rows_bf16");
        k_vis_rope_2d       = rt->get_kernel(mod128, "mg_vis_rope_2d_bf16");
        k_vis_attn          = rt->get_kernel(mod128, "mg_vis_attn_bf16");
        // Match the B70 device IDs from quickstart_advisor. Keep other SKUs on the original path.
        const auto pci = rt->device_id_;
        const bool b70 = pci == 0xE220u || pci == 0xE221u || pci == 0xE223u;
        if (b70 && cfg.hidden_size == 1536 && cfg.intermediate_size == 8960 &&
            (!std::getenv("XE_MUSE_VIS_FUSED_FC1") || env_flag_on("XE_MUSE_VIS_FUSED_FC1"))) {
            k_vis_fc1_gelu = rt->try_get_kernel(mod256, "mg_vis_fc1_gelu_bf16");
        }
        const char* xa = std::getenv("XE_MUSE_VIS_XMX_ATTN");
        if (!(xa && xa[0] == '0' && xa[1] == 0) && cfg.head_dim == 96) {
            k_vis_attn_xmx = rt->try_get_kernel(mod256, "mg_vis_attn_xmx_d96_bf16");
        }
        k_vis_pixel_shuffle = rt->get_kernel(mod128, "mg_vis_pixel_shuffle_bf16");
    }

    void run_forward(int grid_h, int grid_w, int N_p, int N_tok,
                     const std::vector<uint16_t>& patches_bf16,
                     const std::vector<int32_t>& idx4, const std::vector<float>& w4,
                     const std::vector<int32_t>& win_idx, const std::vector<int32_t>& rev_idx,
                     const std::vector<int32_t>& cu_win, const std::vector<int32_t>& cu_full,
                     const std::vector<float>& cos_tbl, const std::vector<float>& sin_tbl,
                     std::vector<uint16_t>& out_embeds_bf16) {
        std::lock_guard<std::mutex> gpu_lk(gpu_mu);
        const int D = cfg.hidden_size;
        const int pad_k = cfg.pad_patch_k();

        const size_t n_d_elems = static_cast<size_t>(N_p) * static_cast<size_t>(D);
        const size_t qk_elems = std::max({
            n_d_elems,
            static_cast<size_t>(N_p) * static_cast<size_t>(pad_k),
            static_cast<size_t>(N_tok) * static_cast<size_t>(cfg.projector_hidden_size),
        });
        // Host-RAM residency targets cards with little free VRAM: run the 5.8x wide MLP over row chunks there.
        const int mlp_rows = host_weights ? std::min(N_p, kHostMlpRows) : N_p;
        const size_t mlp_elems = std::max(
            static_cast<size_t>(mlp_rows) * static_cast<size_t>(cfg.intermediate_size),
            static_cast<size_t>(N_tok) * static_cast<size_t>(cfg.text_hidden_size));

        DevBuf d_x(*rt, n_d_elems * sizeof(uint16_t));
        DevBuf d_h(*rt, n_d_elems * sizeof(uint16_t));
        DevBuf d_q(*rt, qk_elems * sizeof(uint16_t));
        DevBuf d_k(*rt, qk_elems * sizeof(uint16_t));
        DevBuf d_v(*rt, n_d_elems * sizeof(uint16_t));
        DevBuf d_mlp(*rt, mlp_elems * sizeof(uint16_t));

        DevBuf d_idx4(*rt, idx4.size() * sizeof(int32_t));
        DevBuf d_w4(*rt, w4.size() * sizeof(float));
        DevBuf d_win_idx(*rt, win_idx.size() * sizeof(int32_t));
        DevBuf d_rev_idx(*rt, rev_idx.size() * sizeof(int32_t));
        DevBuf d_cu_win(*rt, cu_win.size() * sizeof(int32_t));
        DevBuf d_cu_full(*rt, cu_full.size() * sizeof(int32_t));
        DevBuf d_cos(*rt, cos_tbl.size() * sizeof(float));
        DevBuf d_sin(*rt, sin_tbl.size() * sizeof(float));

        L0Runtime::DmaUnwindGuard guard(*rt);
        upload_vec_synced(*rt, d_q.ptr, patches_bf16);
        upload_vec_synced(*rt, d_idx4.ptr, idx4);
        upload_vec_synced(*rt, d_w4.ptr, w4);
        upload_vec_synced(*rt, d_win_idx.ptr, win_idx);
        upload_vec_synced(*rt, d_rev_idx.ptr, rev_idx);
        upload_vec_synced(*rt, d_cu_win.ptr, cu_win);
        upload_vec_synced(*rt, d_cu_full.ptr, cu_full);
        upload_vec_synced(*rt, d_cos.ptr, cos_tbl);
        upload_vec_synced(*rt, d_sin.ptr, sin_tbl);

        // 1. Patch embedding + bilinear pos embedding + ln_pre + window gather
        launch_gemm(d_q.ptr, w_patch_emb, d_x.ptr, N_p, pad_k, D);
        rt->launch(k_vis_add_pos_emb, ceil_div_u32(D, 128), static_cast<uint32_t>(N_p), 1, 128, 1, 1,
                   d_x.ptr, w_pos_table, d_idx4.ptr, d_w4.ptr, N_p, D);
        rt->launch(k_vis_norm, static_cast<uint32_t>(N_p), 1, 1, 256, 1, 1,
                   d_x.ptr, ln_pre.w_dev, ln_pre.b_dev, d_h.ptr, N_p, D, cfg.layer_norm_eps, 0);
        rt->launch(k_vis_gather_rows, ceil_div_u32(D, 128), static_cast<uint32_t>(N_p), 1, 128, 1, 1,
                   d_h.ptr, d_win_idx.ptr, d_x.ptr, N_p, D);

        // 2. 50 ViT encoder layers
        const int H = cfg.num_attention_heads;
        const int hd = cfg.head_dim;
        const int n_win_segs = static_cast<int>(cu_win.size()) - 1;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& L = layers[static_cast<size_t>(l)];
            const bool is_full = (cfg.layer_types[static_cast<size_t>(l)] == "full_attention");

            rt->launch(k_vis_norm, static_cast<uint32_t>(N_p), 1, 1, 256, 1, 1,
                       d_x.ptr, L.norm1.w_dev, L.norm1.b_dev, d_h.ptr, N_p, D, cfg.layer_norm_eps, 0);
            run_linear(L.q_proj, d_h.ptr, d_q.ptr, N_p, nullptr, 0);
            run_linear(L.k_proj, d_h.ptr, d_k.ptr, N_p, nullptr, 0);
            run_linear(L.v_proj, d_h.ptr, d_v.ptr, N_p, nullptr, 0);

            rt->launch(k_vis_rope_2d, ceil_div_u32(H * (hd / 2), 128), static_cast<uint32_t>(N_p), 1, 128, 1, 1,
                       d_q.ptr, d_k.ptr, d_cos.ptr, d_sin.ptr, N_p, H, hd);

            void* cu_ptr = is_full ? d_cu_full.ptr : d_cu_win.ptr;
            const int n_segs = is_full ? 1 : n_win_segs;
            rt->launch(k_vis_attn_xmx ? k_vis_attn_xmx : k_vis_attn, ceil_div_u32(N_p, k_vis_attn_xmx ? 128 : 8),
                       static_cast<uint32_t>(H), 1, 128, 1, 1,
                       d_q.ptr, d_k.ptr, d_v.ptr, cu_ptr, d_h.ptr, n_segs, N_p, H, hd, attn_scale);

            run_linear(L.proj, d_h.ptr, d_v.ptr, N_p, d_x.ptr, 2);

            rt->launch(k_vis_norm, static_cast<uint32_t>(N_p), 1, 1, 256, 1, 1,
                       d_x.ptr, L.norm2.w_dev, L.norm2.b_dev, d_h.ptr, N_p, D, cfg.layer_norm_eps, 0);
            if (host_weights) {
                // Both weights are staged side by side, so every chunk reuses one copy.
                void* w1 = stage_weight(L.fc1, d_w_tmp);
                void* w2 = stage_weight(L.fc2, static_cast<uint8_t*>(d_w_tmp) + L.fc1.bf16_bytes());
                for (int r0 = 0; r0 < N_p; r0 += mlp_rows) {
                    const int m = std::min(mlp_rows, N_p - r0);
                    const size_t off = static_cast<size_t>(r0) * static_cast<size_t>(D) * sizeof(uint16_t);
                    run_staged(L.fc1, w1, static_cast<uint8_t*>(d_h.ptr) + off, d_mlp.ptr, m, nullptr, 1);
                    run_staged(L.fc2, w2, d_mlp.ptr, static_cast<uint8_t*>(d_v.ptr) + off, m,
                               static_cast<uint8_t*>(d_x.ptr) + off, 2);
                }
            } else {
                if (k_vis_fc1_gelu && N_p >= 128 && L.fc1.native_bf16 && L.fc1.bias_dev) {
                    rt->launch(k_vis_fc1_gelu, ceil_div_u32(L.fc1.N, 128), ceil_div_u32(N_p, 256), 1, 512, 1, 1,
                               d_h.ptr, L.fc1.w_dev, L.fc1.bias_dev, d_mlp.ptr, N_p);
                } else {
                    run_linear(L.fc1, d_h.ptr, d_mlp.ptr, N_p, nullptr, 1);
                }
                run_linear(L.fc2, d_mlp.ptr, d_v.ptr, N_p, d_x.ptr, 2);
            }
        }

        // 3. Reverse window reorder -> ln_post -> 2x2 pixel_shuffle -> adapter -> vision_projection -> perception_emb_norm
        rt->launch(k_vis_gather_rows, ceil_div_u32(D, 128), static_cast<uint32_t>(N_p), 1, 128, 1, 1,
                   d_x.ptr, d_rev_idx.ptr, d_h.ptr, N_p, D);
        rt->launch(k_vis_norm, static_cast<uint32_t>(N_p), 1, 1, 256, 1, 1,
                   d_h.ptr, ln_post.w_dev, ln_post.b_dev, d_x.ptr, N_p, D, cfg.layer_norm_eps, 0);
        rt->launch(k_vis_pixel_shuffle, ceil_div_u32(D, 128), static_cast<uint32_t>(N_tok), 1, 128, 1, 1,
                   d_x.ptr, d_h.ptr, grid_h, grid_w, D);

        run_linear(adapter_fc1, d_h.ptr, d_q.ptr, N_tok, nullptr, 1);
        run_linear(adapter_fc2, d_q.ptr, d_k.ptr, N_tok, nullptr, 1);
        run_linear(vision_proj, d_k.ptr, d_mlp.ptr, N_tok, nullptr, 0);
        rt->launch(k_vis_norm, static_cast<uint32_t>(N_tok), 1, 1, 256, 1, 1,
                   d_mlp.ptr, d_mlp.ptr, d_mlp.ptr, d_mlp.ptr,
                   N_tok, cfg.text_hidden_size, cfg.perception_norm_eps, 1);

        rt->d2h(out_embeds_bf16.data(), d_mlp.ptr, out_embeds_bf16.size() * sizeof(uint16_t));
        rt->sync();
    }
};

bool MuseGlimmerVisionEncoder::has_vision_weights(const std::string& model_dir) {
    try {
        const std::filesystem::path dir(model_dir);
        JsonVal cfg;
        if (!read_json_file(dir / "config.json", cfg)) return false;
        if (cfg.has("language_model_only") && cfg.at("language_model_only").type == JsonVal::Bool &&
            cfg.at("language_model_only").b) {
            return false;
        }
        if (!cfg.has("vision_config") || cfg.at("vision_config").type != JsonVal::Object) {
            return false;
        }

        auto has_supported_qproj = [](auto&& has_key, const std::string& pfx) {
            const std::string qbase = pfx + "vision_tower.layers.0.attn.q_proj";
            if (has_key(qbase + ".trellis")) {
                if (has_key(qbase + ".mul1")) return true;
                std::fprintf(stderr,
                             "[MuseVision] Auto-disabled: EXL3 vision tensors use an unsupported codebook (only 'mul1'; text LLM runs normally)\n");
                return false;
            }
            return has_key(qbase + ".weight_packed") || has_key(qbase + ".weight");
        };

        JsonVal idx;
        if (read_json_file(dir / "model.safetensors.index.json", idx) &&
            idx.has("weight_map") && idx.at("weight_map").type == JsonVal::Object) {
            const auto& wm = idx.at("weight_map");
            auto has_wm = [&](const std::string& k) { return wm.has(k); };
            if (has_wm(std::string("model.") + kPatchEmbKey)) return has_supported_qproj(has_wm, "model.");
            if (has_wm(kPatchEmbKey)) return has_supported_qproj(has_wm, "");
            return false;
        }

        SafetensorsStore st;
        st.open_dir(model_dir);
        auto has_st = [&](const std::string& k) { return st.has(k); };
        if (has_st(std::string("model.") + kPatchEmbKey)) return has_supported_qproj(has_st, "model.");
        if (has_st(kPatchEmbKey)) return has_supported_qproj(has_st, "");
        return false;
    } catch (...) {
        return false;
    }
}

MuseGlimmerVisionEncoder::MuseGlimmerVisionEncoder(L0Runtime& rt, const std::string& kernel_dir,
                                                   const std::string& model_dir, size_t cache_bytes,
                                                   VisionWeightResidency residency)
    : impl_(std::make_unique<Impl>(cache_bytes)) {
    impl_->rt = &rt;
    impl_->cfg = MuseVisionConfig::from_dir(model_dir);
    const auto& cfg = impl_->cfg;

    // Load 256-GRF XMX GEMM + 128-GRF 0-spill vision kernels
    impl_->init_kernels(kernel_dir);

    SafetensorsStore st;
    st.open_dir(model_dir);
    SafetensorsStore::H2DStream stream(rt);

    std::string pfx;
    if (st.has(std::string("model.") + kPatchEmbKey)) {
        pfx = "model.";
    } else if (st.has(kPatchEmbKey)) {
        pfx = "";
    } else {
        throw std::runtime_error("MuseGlimmerVision: checkpoint has no vision_tower.patch_embedder weights");
    }
    if (residency == VisionWeightResidency::Cpu) {
        throw std::runtime_error("MuseGlimmerVision: --vision-residency cpu is not supported (use ram or vram)");
    }
    // EXL3 unpacks to 3.55 GiB of BF16, so auto keeps it in host RAM. Other formats stay in VRAM.
    impl_->host_weights = residency == VisionWeightResidency::HostRam ||
                          (residency == VisionWeightResidency::Auto &&
                           st.has(pfx + "vision_tower.layers.0.attn.q_proj.trellis"));

    // 1. Patch embedding: [D, raw_patch_k] -> zero-padded [D, pad_patch_k] BF16 for XMX GEMM
    {
        const std::string pname = pfx + kPatchEmbKey;
        const TensorView& tv = st.get(pname);
        const int raw_k = cfg.raw_patch_k();
        const int pad_k = cfg.pad_patch_k();
        const size_t exp_elems = static_cast<size_t>(cfg.hidden_size) * static_cast<size_t>(raw_k);
        if (tensor_num_elems(tv) != exp_elems) {
            throw std::runtime_error("MuseGlimmerVision: patch_embedding size mismatch (expected " +
                                     std::to_string(exp_elems) + ", got " +
                                     std::to_string(tensor_num_elems(tv)) + ")");
        }
        std::vector<uint16_t> raw_bf16;
        read_tensor_bf16_host(st, stream, tv, raw_bf16);
        std::vector<uint16_t> padded(static_cast<size_t>(cfg.hidden_size) * static_cast<size_t>(pad_k), 0u);
        for (int r = 0; r < cfg.hidden_size; ++r) {
            std::memcpy(padded.data() + static_cast<size_t>(r) * static_cast<size_t>(pad_k),
                        raw_bf16.data() + static_cast<size_t>(r) * static_cast<size_t>(raw_k),
                        static_cast<size_t>(raw_k) * sizeof(uint16_t));
        }
        impl_->w_patch_emb = impl_->alloc_weight(padded.size() * sizeof(uint16_t));
        upload_vec_synced(rt, impl_->w_patch_emb, padded);
    }

    // 2. Position embedding table + pre/post LayerNorms
    const size_t pos_elems = static_cast<size_t>(cfg.pos_emb_height) * static_cast<size_t>(cfg.pos_emb_width) *
                             static_cast<size_t>(cfg.hidden_size);
    impl_->w_pos_table = impl_->upload_bf16_tensor(
        st, stream, pfx + "vision_tower.patch_embedder.position_embedding_table.weight", pos_elems);
    impl_->ln_pre  = impl_->load_ln(st, stream, pfx + "vision_tower.ln_pre", cfg.hidden_size);
    impl_->ln_post = impl_->load_ln(st, stream, pfx + "vision_tower.ln_post", cfg.hidden_size);

    // 3. 50 ViT encoder layers
    size_t max_quant_elems = 0;
    auto track_quant = [&](const VisLinear& lin) {
        if (lin.fmt != VisLinFmt::BF16) {
            max_quant_elems = std::max(max_quant_elems, static_cast<size_t>(lin.N) * static_cast<size_t>(lin.K));
        }
    };

    impl_->layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string lp = pfx + "vision_tower.layers." + std::to_string(l) + ".";
        auto& L = impl_->layers[static_cast<size_t>(l)];
        L.norm1  = impl_->load_ln(st, stream, lp + "norm1", cfg.hidden_size);
        L.norm2  = impl_->load_ln(st, stream, lp + "norm2", cfg.hidden_size);
        L.q_proj = impl_->load_linear(st, stream, lp + "attn.q_proj", cfg.hidden_size, cfg.hidden_size, true);
        L.k_proj = impl_->load_linear(st, stream, lp + "attn.k_proj", cfg.hidden_size, cfg.hidden_size, true);
        L.v_proj = impl_->load_linear(st, stream, lp + "attn.v_proj", cfg.hidden_size, cfg.hidden_size, true);
        L.proj   = impl_->load_linear(st, stream, lp + "attn.proj",   cfg.hidden_size, cfg.hidden_size, true);
        L.fc1    = impl_->load_linear(st, stream, lp + "mlp.fc1",     cfg.intermediate_size, cfg.hidden_size, true);
        L.fc2    = impl_->load_linear(st, stream, lp + "mlp.fc2",     cfg.hidden_size, cfg.intermediate_size, true);
        track_quant(L.q_proj);
        track_quant(L.k_proj);
        track_quant(L.v_proj);
        track_quant(L.proj);
        track_quant(L.fc1);
        track_quant(L.fc2);
    }

    // 4. Adapter (fc1: 6144->4096, fc2: 4096->4096) & vision_projection (4096->6656), all bias-free
    impl_->adapter_fc1 = impl_->load_linear(st, stream, pfx + "vision_adapter.fc1",
                                            cfg.projector_hidden_size, cfg.adapter_in_dim, false);
    impl_->adapter_fc2 = impl_->load_linear(st, stream, pfx + "vision_adapter.fc2",
                                            cfg.projector_hidden_size, cfg.projector_hidden_size, false);
    impl_->vision_proj = impl_->load_linear(st, stream, pfx + "vision_projection",
                                            cfg.text_hidden_size, cfg.projector_hidden_size, false);
    track_quant(impl_->adapter_fc1);
    track_quant(impl_->adapter_fc2);
    track_quant(impl_->vision_proj);

    if (max_quant_elems > 0 || impl_->host_weights) {
        impl_->d_w_tmp_bytes = max_quant_elems * sizeof(uint16_t);
        if (impl_->host_weights) {
            const auto& L0 = impl_->layers.front();
            impl_->d_w_tmp_bytes = std::max({L0.fc1.bf16_bytes() + L0.fc2.bf16_bytes(), impl_->adapter_fc1.bf16_bytes(),
                                             impl_->adapter_fc2.bf16_bytes(), impl_->vision_proj.bf16_bytes()});
        }
        impl_->d_w_tmp = impl_->alloc_weight(impl_->d_w_tmp_bytes);
    }
    st.drop_pages();
}

MuseGlimmerVisionEncoder::~MuseGlimmerVisionEncoder() = default;

static bool valid_image_size(int w, int h) {
    return w > 0 && h > 0 && w <= 16384 && h <= 16384 && int64_t(w) * h <= 64LL * 1024 * 1024;
}

static VisionSidecar::ImageSpec muse_sidecar_spec(const MuseVisionConfig& cfg) {
    VisionSidecar::ImageSpec spec;
    spec.model = VisionSidecar::ImageSpec::Model::Muse;
    spec.patch_size = cfg.patch_size;
    spec.merge_size = cfg.merge_size;
    spec.temporal_patch_size = cfg.patch_temporal;
    spec.max_image_tokens = cfg.max_image_tokens;
    for (int i = 0; i < 3; ++i) {
        spec.mean[i] = cfg.image_mean[(size_t)i];
        spec.stddev[i] = cfg.image_std[(size_t)i];
    }
    return spec;
}

bool MuseGlimmerVisionEncoder::probe_image(const uint8_t* bytes, size_t len, int& grid_h, int& grid_w,
                                           int& num_tokens, std::string& err) const {
    if (auto sidecar = process_vision_sidecar()) {
        VisionSidecar::ProbeResult probe;
        std::string serr;
        if (!sidecar->probe(bytes, len, muse_sidecar_spec(impl_->cfg), probe, serr)) {
            err = "Vision sidecar: " + serr;
            return false;
        }
        grid_h = probe.grid_h;
        grid_w = probe.grid_w;
        num_tokens = probe.num_tokens;
        return true;
    }
    if (!bytes || len == 0 || len > static_cast<size_t>(INT32_MAX)) {
        err = "Empty or oversized image buffer";
        return false;
    }
    int w = 0, h = 0;
    bool webp_handled = false;
    if (!webp::probe_webp_info_if_magic(bytes, len, w, h, webp_handled, err)) {
        if (webp_handled) return false;
        int comp = 0;
        if (!stbi_info_from_memory(bytes, static_cast<int>(len), &w, &h, &comp)) {
            const char* reason = stbi_failure_reason();
            err = std::string("Unsupported or corrupt image: ") + (reason ? reason : "decode failed");
            return false;
        }
    }
    if (!valid_image_size(w, h)) {
        err = "Image dimensions out of safe bounds (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    const auto& cfg = impl_->cfg;
    const int factor = cfg.patch_size * cfg.merge_size;
    const auto [target_h, target_w] = muse_vision::smart_resize(h, w, factor, cfg.max_image_tokens);
    grid_h = target_h / cfg.patch_size;
    grid_w = target_w / cfg.patch_size;
    num_tokens = (grid_h / cfg.merge_size) * (grid_w / cfg.merge_size);
    return true;
}

Qwen4ImageCache::Stats MuseGlimmerVisionEncoder::image_cache_stats() const {
    return impl_->cache.stats();
}

MusePreparedImage MuseGlimmerVisionEncoder::prepare_image(const uint8_t* bytes, size_t len) const {
    MusePreparedImage image;
    std::string error;
    if (!probe_image(bytes, len, image.grid_h, image.grid_w, image.num_tokens, error))
        throw std::invalid_argument("MuseGlimmerVision: " + error);
    image.digest = sha256_bytes({bytes, len});
    image.cached = impl_->cache.find(image.digest);
    if (image.cached) return image;

    if (auto sidecar = process_vision_sidecar()) {
        VisionSidecar::PreprocessResult pre;
        std::string serr;
        if (!sidecar->preprocess(bytes, len, muse_sidecar_spec(impl_->cfg), pre, serr))
            throw std::runtime_error("MuseGlimmerVision: " + serr);
        if (pre.grid_h != image.grid_h || pre.grid_w != image.grid_w || pre.num_tokens != image.num_tokens)
            throw std::invalid_argument("MuseGlimmerVision: sidecar geometry disagrees with probe");
        image.patches = std::move(pre.patches_bf16);
        return image;
    }

    int src_w = 0, src_h = 0, src_comp = 0;
    std::vector<uint8_t> webp_rgb;
    bool webp_handled = false;
    std::string webp_err;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgb(nullptr, stbi_image_free);
    if (webp::decode_webp_rgb_if_magic(bytes, len, src_w, src_h, webp_rgb, webp_handled, webp_err)) {
        // WebP pixels decoded into webp_rgb
    } else if (webp_handled) {
        throw std::runtime_error("MuseGlimmerVision: failed to decode image: " + webp_err);
    } else {
        unsigned char* raw_rgb = stbi_load_from_memory(bytes, static_cast<int>(len), &src_w, &src_h, &src_comp, 3);
        if (!raw_rgb) {
            const char* reason = stbi_failure_reason();
            throw std::runtime_error(std::string("MuseGlimmerVision: failed to decode image: ") +
                                     (reason ? reason : "unknown error"));
        }
        rgb.reset(raw_rgb);
    }
    if (!valid_image_size(src_w, src_h))
        throw std::invalid_argument("MuseGlimmerVision: decoded dimensions out of bounds");
    const unsigned char* rgb_ptr = webp_handled ? webp_rgb.data() : rgb.get();
    const auto& cfg = impl_->cfg;
    const int factor = cfg.patch_size * cfg.merge_size;
    const auto [target_h, target_w] = muse_vision::smart_resize(src_h, src_w, factor, cfg.max_image_tokens);
    if (target_h / cfg.patch_size != image.grid_h || target_w / cfg.patch_size != image.grid_w)
        throw std::invalid_argument("MuseGlimmerVision: decoded dimensions disagree with probe");
    std::vector<float> rgb_01;
    muse_vision::resize_rgb_lanczos3(rgb_ptr, src_w, src_h, target_w, target_h, rgb_01);
    rgb.reset();
    const int pad_k = cfg.pad_patch_k();

    const float inv_std[3] = {1.0f / cfg.image_std[0], 1.0f / cfg.image_std[1], 1.0f / cfg.image_std[2]};
    muse_vision::patchify_rgb_bf16_norm(rgb_01.data(), target_h, target_w, cfg.patch_size, cfg.patch_temporal,
                                        pad_k, cfg.image_mean.data(), inv_std, image.patches);
    return image;
}

Qwen4ImageCache::Embeddings MuseGlimmerVisionEncoder::encode_prepared(const MusePreparedImage& image) {
    if (image.cached) return image.cached;
    // A previous slot may have populated the cache while this request waited.
    if (auto hit = impl_->cache.recheck(image.digest)) return hit;
    const auto& cfg = impl_->cfg;
    const int grid_h = image.grid_h, grid_w = image.grid_w;
    const int N_p = grid_h * grid_w, N_tok = image.num_tokens;
    if (N_tok <= 0 || N_tok > cfg.max_image_tokens || N_p != N_tok * cfg.merge_size * cfg.merge_size ||
        image.patches.size() != size_t(N_p) * cfg.pad_patch_k())
        throw std::invalid_argument("Invalid Muse vision patches");

    std::vector<int32_t> idx4, win_idx, rev_idx, cu_win;
    std::vector<float> w4, cos_tbl, sin_tbl;
    muse_vision::build_bilinear_pos_weights(grid_h, grid_w, cfg.pos_emb_height, idx4, w4);
    muse_vision::build_window_index(grid_h, grid_w, cfg.pos_emb_height, win_idx, rev_idx, cu_win);
    muse_vision::build_vision_rope_cos_sin(grid_h, grid_w, win_idx, cfg.head_dim, cfg.rope_theta, cos_tbl, sin_tbl);
    const std::vector<int32_t> cu_full{0, N_p};

    auto embeds = std::make_shared<std::vector<uint16_t>>(size_t(N_tok) * cfg.text_hidden_size);
    impl_->run_forward(grid_h, grid_w, N_p, N_tok, image.patches, idx4, w4,
                       win_idx, rev_idx, cu_win, cu_full, cos_tbl, sin_tbl, *embeds);
    impl_->cache.remember(image.digest, embeds);
    return embeds;
}

MuseGlimmerImageInput MuseGlimmerVisionEncoder::encode_image(const uint8_t* bytes, size_t len) {
    auto image = prepare_image(bytes, len);
    MuseGlimmerImageInput result;
    result.grid_h = image.grid_h;
    result.grid_w = image.grid_w;
    result.num_tokens = image.num_tokens;
    result.content_hash = muse_vision::fnv1a64(bytes, len);
    result.embeds_bf16 = *encode_prepared(image);
    return result;
}

MuseGlimmerImageInput MuseGlimmerVisionEncoder::encode_image_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("MuseGlimmerVision: failed to open image file '" + path + "'");
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        throw std::runtime_error("MuseGlimmerVision: empty image file '" + path + "'");
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("MuseGlimmerVision: failed to read image file '" + path + "'");
    }
    return encode_image(buf.data(), buf.size());
}

size_t MuseGlimmerVisionEncoder::weight_vram_bytes() const { return impl_->weight_bytes; }
size_t MuseGlimmerVisionEncoder::weight_host_bytes() const { return impl_->host_bytes; }
int MuseGlimmerVisionEncoder::out_hidden_size() const { return impl_->cfg.text_hidden_size; }
int MuseGlimmerVisionEncoder::image_token_id() const { return impl_->cfg.image_token_id; }

} // namespace xe2
