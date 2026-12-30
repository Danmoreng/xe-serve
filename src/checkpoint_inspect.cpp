// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "checkpoint_inspect.hpp"

#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "minicpmo55_config.hpp"
#include "minicpmo55_manifest.hpp"
#include "muse_glimmer_config.hpp"
#include "qwen4_exl3.hpp"
#include "qwen4_ngram.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

namespace xe2 {
namespace {

namespace fs = std::filesystem;
constexpr double gib = 1024.0 * 1024.0 * 1024.0;

JsonVal read_json(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    std::string text((std::istreambuf_iterator<char>(in)), {});
    JsonVal value;
    if (!JsonParser::try_parse_strict(text, value) || value.type != JsonVal::Object)
        throw std::runtime_error("Invalid JSON object in " + path.string());
    return value;
}

const JsonVal& field(const JsonVal& v, const char* name) {
    static const JsonVal unset;
    return v.has(name) ? v.at(name) : unset;
}

double size_field(const JsonVal& v, const char* name, double fallback = 0) {
    return std::max(0.0, std::min(field(v, name).as_double(fallback), 1e9));
}

struct Group {
    size_t tensors = 0;
    uint64_t bytes = 0;
    double parameters = 0;
};

double elements(const TensorView& t) {
    double n = 1;
    for (auto dim : t.shape) n *= dim;
    return n;
}

std::string plain_dtype(const TensorView& t) {
    for (const auto& [code, label] : {std::pair{"I8", "INT8"}, {"U8", "UINT8"},
                                      {"I16", "INT16"}, {"F16", "FP16"}, {"F32", "FP32"}}) {
        if (t.dtype == code) return label;
    }
    return t.dtype;
}

void add(Group& g, uint64_t bytes, double parameters, size_t count = 1) {
    g.bytes += bytes;
    g.parameters += parameters;
    g.tensors += count;
}

std::map<std::string, Group> tensor_groups(const SafetensorsStore& store) {
    std::map<std::string, Group> groups;
    std::set<std::string> components;
    for (const auto& [name, t] : store.tensors()) {
        if (!name.ends_with(".q_pack")) continue;
        const auto prefix = name.substr(0, name.size() - 7);
        if (!store.has(prefix + ".u_pack")) continue;
        const auto& u = store.get(prefix + ".u_pack");
        const double count = elements(u) * 64;
        if (count < 1) continue;
        double bits = (double)t.nbytes * 8 / count;
        std::string label = bits == 4 ? "XeBit4" : bits == 3 ? "XeBit3" : bits == 8 ? "INT8" : "packed";
        Group& g = groups[label];
        add(g, t.nbytes, count);
        components.insert(name);
        for (const auto* suffix : {".u_pack", ".d_row", ".bias_corr"}) {
            const auto part = prefix + suffix;
            if (store.has(part)) {
                add(g, store.get(part).nbytes, 0, 0);
                components.insert(part);
            }
        }
    }
    for (const auto& [name, t] : store.tensors()) {
        if (components.contains(name) || !name.ends_with(".i8_weight")) continue;
        const auto prefix = name.substr(0, name.size() - 10);
        const auto scale_name = prefix + ".i8_scale";
        Group& g = groups["INT8"];
        add(g, t.nbytes, elements(t));
        components.insert(name);
        if (store.has(scale_name)) {
            add(g, store.get(scale_name).nbytes, 0, 0);
            components.insert(scale_name);
        }
    }
    for (const auto& [name, t] : store.tensors()) {
        if (components.contains(name) || !name.ends_with(".trellis")) continue;
        const auto prefix = name.substr(0, name.size() - 8);
        double count = 0.0;
        if (t.shape.size() == 3) {
            count = (double)t.shape[0] * 16.0 * (double)t.shape[1] * 16.0;
        } else if (t.shape.size() == 2 && store.has(prefix + ".signs")) {
            count = (double)t.shape[0] * elements(store.get(prefix + ".signs"));
        } else {
            continue;
        }
        if (count < 1.0) continue;
        Group& g = groups["EXL3"];
        add(g, t.nbytes, count);
        components.insert(name);
        for (const auto* suffix : {".suh", ".svh", ".mul1", ".mcg", ".3inst", ".signs"}) {
            const auto part = prefix + suffix;
            if (store.has(part)) {
                add(g, store.get(part).nbytes, 0, 0);
                components.insert(part);
            }
        }
    }
    // ModelOpt NVFP4: packed U8 weights (2 FP4 elems/byte) + weight_scale + weight_scale_2 (+ optional input_scale).
    for (const auto& [name, t] : store.tensors()) {
        if (components.contains(name) || !name.ends_with(".weight")) continue;
        if (t.dtype != "U8" && t.dtype != "I8") continue;
        const auto prefix = name.substr(0, name.size() - 7);
        if (!store.has(prefix + ".weight_scale") || !store.has(prefix + ".weight_scale_2")) continue;
        const double count = elements(t) * 2.0;
        if (count < 1.0) continue;
        Group& g = groups["NVFP4"];
        add(g, t.nbytes, count);
        components.insert(name);
        for (const auto* suffix : {".weight_scale", ".weight_scale_2", ".input_scale"}) {
            const auto part = prefix + suffix;
            if (store.has(part)) {
                add(g, store.get(part).nbytes, 0, 0);
                components.insert(part);
            }
        }
    }
    // compressed-tensors pack-quantized INT4 (MiniCPM-o-5.5 GPTQ/AWQ):
    // three-tensor schema (.weight_packed I32 + .weight_scale BF16/F16/F32 + .weight_shape I64[2]).
    // Count weight_shape as metadata and report logical weights once; do not mislabel as fractional_q4.
    for (const auto& [name, t] : store.tensors()) {
        if (components.contains(name)) continue;
        if (!name.ends_with(".weight_packed") || (t.dtype != "I32" && t.dtype != "U32")) continue;
        const std::string prefix = name.substr(0, name.size() - 14);
        const std::string scale_key = prefix + ".weight_scale";
        const std::string shape_key = prefix + ".weight_shape";
        if (!store.has(scale_key) || !store.has(shape_key)) continue;
        const auto& sc = store.get(scale_key);
        const auto& sh = store.get(shape_key);
        if ((sc.dtype != "BF16" && sc.dtype != "F16" && sc.dtype != "F32") || sh.dtype != "I64") continue;
        const double count = elements(t) * 8.0;
        if (count < 1.0) continue;
        Group& g = groups["compressed_tensors_int4_g128"];
        add(g, t.nbytes, count);
        components.insert(name);
        add(g, sc.nbytes, 0, 0);
        components.insert(scale_key);
        add(g, sh.nbytes, 0, 0);
        components.insert(shape_key);
    }
    // Muse Glimmer fractional_q4: packed 4-bit weights + float/bf16/f16 group scales.
    for (const auto& [name, t] : store.tensors()) {
        if (components.contains(name)) continue;
        std::string prefix;
        double pack_mul = 0.0;
        if (name.ends_with(".qweight")) {
            prefix = name.substr(0, name.size() - 8);
            pack_mul = (t.dtype == "I32" || t.dtype == "U32") ? 8.0 : (t.dtype == "U8" || t.dtype == "I8") ? 2.0 : 0.0;
        } else if (name.ends_with(".weight_packed")) {
            prefix = name.substr(0, name.size() - 14);
            pack_mul = (t.dtype == "I32" || t.dtype == "U32") ? 8.0 : (t.dtype == "U8" || t.dtype == "I8") ? 2.0 : 0.0;
        } else if (name.ends_with(".weight") && (t.dtype == "U8" || t.dtype == "I8" || t.dtype == "I32" || t.dtype == "U32")) {
            prefix = name.substr(0, name.size() - 7);
            pack_mul = (t.dtype == "I32" || t.dtype == "U32") ? 8.0 : 2.0;
        } else {
            continue;
        }
        if (pack_mul <= 0.0) continue;
        const std::string s1 = prefix + ".scales";
        const std::string s2 = prefix + ".weight_scale";
        const std::string scale_key = store.has(s1) ? s1 : (store.has(s2) ? s2 : std::string());
        if (scale_key.empty()) continue;
        const auto& sc = store.get(scale_key);
        if (sc.dtype != "BF16" && sc.dtype != "F16" && sc.dtype != "F32") continue;
        const double count = elements(t) * pack_mul;
        if (count < 1.0) continue;
        Group& g = groups["fractional_q4"];
        add(g, t.nbytes, count);
        components.insert(name);
        for (const auto* suffix : {".scales", ".weight_scale", ".zeros", ".weight_zero_point"}) {
            const auto part = prefix + suffix;
            if (store.has(part)) {
                add(g, store.get(part).nbytes, 0, 0);
                components.insert(part);
            }
        }
    }
    for (const auto& [name, t] : store.tensors()) {
        if (!components.contains(name)) add(groups[plain_dtype(t)], t.nbytes, elements(t));
    }
    return groups;
}

size_t verify_manifest(const fs::path& manifest_path, const SafetensorsStore& store) {
    if (!fs::exists(manifest_path)) {
        throw std::runtime_error(
            "Cannot verify SHA-256: missing " + manifest_path.string() +
            " (upstream EXL3 checkpoints do not ship a XeBit tensor_sha256_manifest.json)");
    }
    const auto doc = read_json(manifest_path);
    const auto& entries = field(doc, "tensors");
    if (entries.type != JsonVal::Object || entries.obj.size() != store.num_tensors() ||
        (doc.has("num_tensors") && field(doc, "num_tensors").as_int(-1) != (int64_t)entries.obj.size())) {
        throw std::runtime_error("SHA-256 manifest does not cover every tensor");
    }
    for (const auto& [name, entry] : entries.obj) {
        const auto& t = store.get(name);
        std::string expected = entry.type == JsonVal::String ? entry.str : field(entry, "sha256").str;
        if (!is_valid_sha256_hex(expected)) throw std::runtime_error("Invalid SHA-256 for tensor " + name);
        std::ranges::transform(expected, expected.begin(), [](unsigned char ch) { return std::tolower(ch); });
        if (sha256_hex(t.data, t.nbytes) != expected) throw std::runtime_error("SHA-256 mismatch for tensor " + name);
    }
    return entries.obj.size();
}

struct Vram {
    unsigned context;
    double single;
    double tp2_per_gpu;
};

Vram estimate(const JsonVal& text, bool qwen4, double weights, unsigned context, const MuseGlimmerConfig* muse = nullptr) {
    if (muse) {
        const double swa_ctx = std::min<double>(context, (double)muse->sliding_window);
        const double eff_tokens = (double)muse->num_global_layers() * (double)context +
                                  (double)muse->num_swa_layers() * swa_ctx;
        const double kv = 4.0 * muse->head_dim * muse->num_key_value_heads * eff_tokens / gib;
        const double tp_kv = 4.0 * muse->head_dim * std::ceil((double)muse->num_key_value_heads / 2.0) * eff_tokens / gib;
        return {context, weights + kv + 1.0, weights * 0.60 + tp_kv + 1.0};
    }
    const double layers = size_field(text, "num_hidden_layers");
    const double heads = size_field(text, "num_attention_heads");
    const double head_dim = size_field(text, "head_dim", heads ? size_field(text, "hidden_size") / heads : 0);
    const double kv_heads = size_field(text, "num_key_value_heads", heads);
    if (!layers || !head_dim || !kv_heads) return {context, 0, 0};
    double attn_layers = qwen4 ? std::floor(layers / std::max(1.0, size_field(text, "full_attention_interval", 4))) : layers;
    if (text.has("layer_types") && text.at("layer_types").type == JsonVal::Array && !text.at("layer_types").arr.empty()) {
        double non_linear = 0;
        for (const auto& lt : text.at("layer_types").arr) {
            if (lt.type == JsonVal::String && lt.str != "linear_attention" && lt.str != "conv") non_linear += 1.0;
        }
        attn_layers = non_linear;
    }
    const double mtp = (size_field(text, "mtp_num_hidden_layers") > 0 ||
                        size_field(text, "num_nextn_predict_layers") > 0) ? 1 : 0;
    const double indexer = qwen4 ? (attn_layers + mtp) * size_field(text, "indexer_head_dim", 128) *
                                   2 / std::max(1.0, size_field(text, "indexer_compress_ratio", 4)) : 0;
    const double kv = (4 * head_dim * kv_heads * (attn_layers + mtp) + indexer) * context / gib;
    const double tp_kv = (4 * head_dim * (std::ceil(kv_heads / 2) * attn_layers + kv_heads * mtp) + indexer) *
                         context / gib;
    // Allow room for rotary/activation/graph buffers and replicated metadata.
    return {context, weights + kv + 1.0, weights * 0.60 + tp_kv + 1.0};
}

} // namespace

void inspect_checkpoint(const std::string& model_dir, bool verify_hashes, bool json, std::ostream& output) {
    const fs::path dir(model_dir);
    const auto config = read_json(dir / "config.json");
    const auto& text = config.has("text_config") ? config.at("text_config") : config;
    JsonVal exl3_quant_storage;
    const bool is_exl3 = Exl3Config::is_exl3_dir(model_dir);
    if (is_exl3) {
        const auto exl3 = Exl3Config::load_dir(model_dir);
        exl3_quant_storage.type = JsonVal::Object;
        auto mk_str = [](std::string s) {
            JsonVal v;
            v.type = JsonVal::String;
            v.str = std::move(s);
            return v;
        };
        auto mk_num = [](double n) {
            JsonVal v;
            v.type = JsonVal::Number;
            v.num = n;
            return v;
        };
        exl3_quant_storage.obj["quant_method"] = mk_str(exl3.quant_method);
        exl3_quant_storage.obj["format_version"] = mk_str(exl3.version.empty() ? "exl3" : exl3.version);
        if (exl3.bits > 0.0) {
            std::ostringstream ts;
            ts << std::fixed << std::setprecision(2) << "EXL3-" << exl3.bits;
            exl3_quant_storage.obj["tier"] = mk_str(ts.str());
        } else {
            exl3_quant_storage.obj["tier"] = mk_str("EXL3");
        }
        exl3_quant_storage.obj["had_block"] = mk_num(128.0);
    }
    const auto& type = config.has("model_type") ? config.at("model_type") : field(text, "model_type");
    const bool is_muse = (type.str == "muse_glimmer" || type.str == "muse_glimmer_text");
    MuseGlimmerConfig muse_cfg;
    JsonVal muse_quant_storage;
    if (is_muse) {
        muse_cfg = MuseGlimmerConfig::from_dir(model_dir);
        muse_quant_storage.type = JsonVal::Object;
        auto mk_str = [](std::string s) {
            JsonVal v;
            v.type = JsonVal::String;
            v.str = std::move(s);
            return v;
        };
        const std::string fmt_name = muse_quant_format_name(muse_cfg.quant_format);
        const std::string method = (muse_cfg.quant_format == MuseQuantFormat::FRACTIONAL_Q4) ? "fractional_q4"
                                 : (muse_cfg.quant_format == MuseQuantFormat::NVFP4)         ? "modelopt"
                                 : (muse_cfg.quant_format == MuseQuantFormat::EXL3_MUL1)     ? "exl3"
                                                                                              : "bf16";
        muse_quant_storage.obj["quant_method"] = mk_str(method);
        muse_quant_storage.obj["format_version"] = mk_str(fmt_name);
        muse_quant_storage.obj["tier"] = mk_str(fmt_name);
    }
    const auto& quant = is_exl3 ? exl3_quant_storage
                      : is_muse ? muse_quant_storage
                                : (config.has("quantization_config") ? config.at("quantization_config")
                                                                     : field(text, "quantization_config"));
    SafetensorsStore store;
    if (fs::exists(dir / "model.safetensors.index.json")) {
        store.open_dir(model_dir);
    } else {
        for (const auto& file : fs::directory_iterator(dir)) {
            if (file.is_regular_file() && file.path().extension() == ".safetensors") store.open_file(file.path().string());
        }
    }
    if (!store.num_tensors()) throw std::runtime_error("No safetensors tensors found");
    const auto groups = tensor_groups(store);
    uint64_t bytes = 0;
    double params = 0;
    for (const auto& [_, g] : groups) {
        bytes += g.bytes;
        params += g.parameters;
    }
    std::map<std::string, std::string> ngrams;
    for (const auto& f : fs::directory_iterator(dir)) {
        const auto name = f.path().filename().string();
        if (name.starts_with("ngram_") && name.ends_with(".bin")) {
            static const char* names[] = {"BF16", "INT8_ROW128", "INT4_HAD128_ROW128", "LM4_GLOBAL_ROW128"};
            ngrams[name] = names[(unsigned)Qwen4NgramTable::peek_format(f.path().string())];
        }
    }
    const size_t verified = verify_hashes ? verify_manifest(dir / "tensor_sha256_manifest.json", store) : 0;
    const bool is_minicpmo = (type.str == "minicpmo");
    MiniCPMO55Config mcpo_cfg;
    MiniCPMO55ManifestReport mcpo_manifest;
    std::string mcpo_err;
    bool mcpo_ok = false;
    if (is_minicpmo) {
        try {
            const std::string base_meta = resolve_minicpmo55_base_metadata_dir(model_dir);
            mcpo_cfg = load_minicpmo55_config(model_dir, base_meta);
            std::unordered_map<std::string, MiniCPMO55TensorDesc> raw_map;
            raw_map.reserve(store.tensors().size());
            for (const auto& [tname, ti] : store.tensors()) {
                MiniCPMO55TensorDesc desc{ti.dtype, ti.shape, ti.nbytes, std::nullopt};
                if (tname.ends_with(".weight_shape") && ti.dtype == "I64" && ti.nbytes == 2 * sizeof(int64_t)) {
                    std::array<int64_t, 2> ws{};
                    store.read_tensor(ti, ws.data());
                    desc.weight_shape_vals = ws;
                }
                raw_map.emplace(tname, std::move(desc));
            }
            mcpo_manifest = validate_minicpmo55_manifest(mcpo_cfg, raw_map, model_dir, base_meta);
            mcpo_ok = mcpo_manifest.valid;
        } catch (const std::exception& e) {
            mcpo_err = e.what();
        }
    }
    constexpr const char* keys[] = {"quant_method", "format_version", "tier", "had_block", "had_seed"};
    const double effective = params ? bytes * 8.0 / params : 0.0;
    std::ostringstream out;
    out << std::fixed << std::setprecision(4);
    if (json) {
        out << "{\"model_type\":" << json_stringify(type);
        for (const char* key : keys) out << ',' << json_escape(key) << ':' << json_stringify(field(quant, key));
        out << ",\"total_gib\":" << bytes / gib << ",\"effective_bpw\":" << effective
            << ",\"tensor_count\":" << store.num_tensors() << ",\"verified_tensors\":" << verified
            << ",\"has_sha256_manifest\":" << (fs::exists(dir / "tensor_sha256_manifest.json") ? "true" : "false")
            << ",\"tensors\":{";
    } else {
        out << "Architecture: " << type.str << '\n';
        for (const char* key : keys) out << key << ": " << json_stringify(field(quant, key)) << '\n';
        if (is_minicpmo) {
            out << "MiniCPM-o-5.5 manifest: " << (mcpo_ok ? "valid" : ("error: " + mcpo_err)) << '\n';
            if (mcpo_ok) {
                out << "Layers: " << mcpo_cfg.num_layers << " total ("
                    << mcpo_cfg.num_linear_layers() << " GDN, " << mcpo_cfg.num_full_layers()
                    << " Full GQA [Hq=" << mcpo_cfg.num_heads
                    << ", Hkv=" << mcpo_cfg.num_kv_heads << ", D=" << mcpo_cfg.head_dim << "])\n";
                out << "MoE: " << mcpo_cfg.num_experts << "E top-" << mcpo_cfg.num_experts_per_tok
                    << " (" << (mcpo_manifest.is_w4 ? "W4 compressed-tensors INT4 g128" : "BF16")
                    << ", projections=" << mcpo_manifest.w4_expert_projections << ")\n";
                out << "Modalities: vision=" << (mcpo_manifest.has_vision ? "yes" : "no")
                    << " audio=" << (mcpo_manifest.has_audio ? "yes" : "no")
                    << " tts=" << (mcpo_manifest.has_tts ? "yes" : "no")
                    << " vocoder_assets=" << (mcpo_manifest.has_vocoder_assets ? "yes" : "no")
                    << " mtp=" << (mcpo_manifest.has_mtp ? "yes" : "no")
                    << " (remapped=" << mcpo_manifest.remapped_count
                    << ", obsolete_discarded=" << mcpo_manifest.discarded_obsolete_tensors << ")\n";
                out << "Tokenizer check: " << mcpo_manifest.tokenizer_status << '\n';
            }
        }
        if (is_muse) {
            out << "Quant format: " << muse_quant_format_name(muse_cfg.quant_format);
            if (muse_cfg.weight_group_size > 0) out << " (group_size=" << muse_cfg.weight_group_size << ")";
            out << '\n';
            const int n_swa = muse_cfg.num_swa_layers();
            const int n_glob = muse_cfg.num_global_layers();
            const int n_nope = muse_cfg.num_nope_layers();
            out << "Layers: " << muse_cfg.num_hidden_layers << " total (" << n_swa << " SWA [window="
                << muse_cfg.sliding_window << "], " << n_glob << " Global";
            if (n_nope == n_glob && n_nope > 0) out << " NoPE";
            else if (n_nope > 0) out << ", " << n_nope << " NoPE";
            out << ")\n";
            out << "KV geometry: " << muse_cfg.num_attention_heads << " Q heads, "
                << muse_cfg.num_key_value_heads << " KV heads, head_dim=" << muse_cfg.head_dim << '\n';
            out << "Vision tower: " << (muse_cfg.has_vision ? "present" : "absent") << '\n';
        }
        if (type.str == "hy_v4_flash") {
            int dsa_layers = 0, swa_layers = 0, moe_layers = 0;
            if (text.has("layer_types") && text.at("layer_types").type == JsonVal::Array) {
                for (const auto& lt : text.at("layer_types").arr) {
                    if (lt.type != JsonVal::String) continue;
                    dsa_layers += lt.str == "deepseek_sparse_attention";
                    swa_layers += lt.str == "sliding_attention";
                }
            }
            if (text.has("mlp_layer_types") && text.at("mlp_layer_types").type == JsonVal::Array) {
                for (const auto& ml : text.at("mlp_layer_types").arr) {
                    if (ml.type == JsonVal::String && ml.str == "sparse") ++moe_layers;
                }
            }
            out << "Hy4.1-flash layers: " << size_field(text, "num_hidden_layers") << " total ("
                << dsa_layers << " DSA [topk=" << size_field(text, "index_topk") << "], "
                << swa_layers << " SWA [window=" << size_field(text, "sliding_window") << "], "
                << moe_layers << " LatentMoE [" << size_field(text, "n_routed_experts")
                << "E top-" << size_field(text, "num_experts_per_tok") << "])\n";
        }
        if (type.str == "lfm3") {
            int conv_layers = 0, full_layers = 0, sliding_layers = 0;
            if (text.has("layer_types") && text.at("layer_types").type == JsonVal::Array) {
                for (const auto& lt : text.at("layer_types").arr) {
                    if (lt.type != JsonVal::String) continue;
                    conv_layers += lt.str == "conv";
                    full_layers += lt.str == "full_attention";
                    sliding_layers += lt.str == "sliding_attention";
                }
            }
            out << "LFM3 layers: " << size_field(text, "num_hidden_layers") << " total (" << conv_layers
                << " conv, " << full_layers << " full attention, " << sliding_layers << " sliding attention [window="
                << size_field(text, "sliding_window") << "])\n";
            out << "KV geometry: " << size_field(text, "num_attention_heads") << " Q heads, "
                << size_field(text, "num_key_value_heads") << " KV heads, head_dim=" << size_field(text, "head_dim") << '\n';
        }
        out << "\nFormat\tTensors\tGiB\n";
    }
    bool comma = false;
    for (const auto& [label, g] : groups) {
        if (json) {
            if (comma) out << ',';
            out << json_escape(label) << ":{\"count\":" << g.tensors << ",\"gib\":" << g.bytes / gib << '}';
        } else out << label << '\t' << g.tensors << '\t' << g.bytes / gib << '\n';
        comma = true;
    }
    if (json) out << "},\"ngram_tables\":{";
    else out << "Total: " << bytes / gib << " GiB, " << effective << " effective bits per weight\n";
    comma = false;
    for (const auto& [name, format] : ngrams) {
        if (json) {
            if (comma) out << ',';
            out << json_escape(name) << ':' << json_escape(format);
        } else out << name << ": " << format << " (host-resident)\n";
        comma = true;
    }
    if (json) {
        out << "}";
        if (is_minicpmo) {
            out << ",\"minicpmo55\":{"
                << "\"manifest_valid\":" << (mcpo_ok ? "true" : "false")
                << ",\"is_w4\":" << (mcpo_manifest.is_w4 ? "true" : "false")
                << ",\"num_hidden_layers\":" << mcpo_cfg.num_layers
                << ",\"num_gdn_layers\":" << mcpo_cfg.num_linear_layers()
                << ",\"num_full_attention_layers\":" << mcpo_cfg.num_full_layers()
                << ",\"num_experts\":" << mcpo_cfg.num_experts
                << ",\"w4_expert_projections\":" << mcpo_manifest.w4_expert_projections
                << ",\"has_vision\":" << (mcpo_manifest.has_vision ? "true" : "false")
                << ",\"has_audio\":" << (mcpo_manifest.has_audio ? "true" : "false")
                << ",\"has_tts\":" << (mcpo_manifest.has_tts ? "true" : "false")
                << ",\"has_vocoder_assets\":" << (mcpo_manifest.has_vocoder_assets ? "true" : "false")
                << ",\"has_mtp\":" << (mcpo_manifest.has_mtp ? "true" : "false")
                << ",\"tokenizer_validated\":" << (mcpo_manifest.tokenizer_validated ? "true" : "false")
                << ",\"tokenizer_status\":" << json_escape(mcpo_manifest.tokenizer_status)
                << ",\"remapped_tensors\":" << mcpo_manifest.remapped_count
                << ",\"discarded_obsolete_tensors\":" << mcpo_manifest.discarded_obsolete_tensors;
            if (!mcpo_ok) out << ",\"error\":" << json_escape(mcpo_err);
            out << "}";
        }
        if (is_muse) {
            out << ",\"muse_glimmer\":{"
                << "\"quant_format\":" << json_escape(muse_quant_format_name(muse_cfg.quant_format))
                << ",\"weight_group_size\":" << muse_cfg.weight_group_size
                << ",\"num_hidden_layers\":" << muse_cfg.num_hidden_layers
                << ",\"num_swa_layers\":" << muse_cfg.num_swa_layers()
                << ",\"num_global_layers\":" << muse_cfg.num_global_layers()
                << ",\"num_nope_layers\":" << muse_cfg.num_nope_layers()
                << ",\"sliding_window\":" << muse_cfg.sliding_window
                << ",\"num_attention_heads\":" << muse_cfg.num_attention_heads
                << ",\"num_key_value_heads\":" << muse_cfg.num_key_value_heads
                << ",\"head_dim\":" << muse_cfg.head_dim
                << ",\"has_vision\":" << (muse_cfg.has_vision ? "true" : "false")
                << "}";
        }
        out << ",\"vram_estimates\":[";
    } else {
        out << "\nEstimated BF16 KV/weights/working VRAM\n"
            << "Context\tGiB\tB50 16\tB60 24\tB70 32\t2x B70 (GiB/GPU)\n";
    }
    comma = false;
    for (unsigned context : {8192u, 32768u, 131072u, 262144u}) {
        const bool qwen4 = type.str.starts_with("qwen4");
        const auto e = estimate(text, qwen4, bytes / gib, context, is_muse ? &muse_cfg : nullptr);
        const auto fit = [&](double used, int capacity) { return used == 0 ? "null" : used <= capacity ? "true" : "false"; };
        const auto word = [&](double used, int capacity) { return used == 0 ? "unknown" : used <= capacity ? "fits" : "over"; };
        if (json) {
            if (comma) out << ',';
            out << "{\"context\":" << e.context << ",\"single_gib\":";
            if (e.single > 0) out << e.single;
            else out << "null";
            out << ",\"tp2_gib_per_gpu\":";
            if (e.tp2_per_gpu > 0) out << e.tp2_per_gpu;
            else out << "null";
            out << ",\"fits_b50\":" << fit(e.single, 16) << ",\"fits_b60\":" << fit(e.single, 24)
                << ",\"fits_b70\":" << fit(e.single, 32) << ",\"fits_dual_b70\":" << fit(e.tp2_per_gpu, 32) << '}';
        } else {
            out << e.context / 1024 << "K\t";
            if (e.single > 0)
                out << e.single << '\t' << word(e.single, 16) << '\t' << word(e.single, 24) << '\t'
                    << word(e.single, 32) << '\t' << e.tp2_per_gpu << " (" << word(e.tp2_per_gpu, 32) << ")\n";
            else out << "unknown\n";
        }
        comma = true;
    }
    if (json) out << "]}\n";
    else if (verify_hashes) out << "SHA-256 verified for " << verified << " tensors\n";
    output << out.str();
}

int run_checkpoint_inspect(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[2]) == "--help") {
        std::cout << "Usage: xe-serve inspect <model_dir> [--verify-sha256] [--json]\n";
        return 0;
    }
    if (argc < 3 || std::string_view(argv[2]).starts_with("--"))
        throw std::runtime_error("Usage: xe-serve inspect <model_dir> [--verify-sha256] [--json]");
    bool verify = false, json = false;
    for (int i = 3; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--verify-sha256") verify = true;
        else if (arg == "--json") json = true;
        else throw std::runtime_error("Unknown inspect option: " + std::string(arg));
    }
    inspect_checkpoint(argv[2], verify, json, std::cout);
    return 0;
}

} // namespace xe2
