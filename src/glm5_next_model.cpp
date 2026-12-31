// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "glm5_next_model.hpp"
#include "json_mini.hpp"
#include "xefitq_v4_format.hpp"

#include <algorithm>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace xe2 {

namespace {

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("Fail-closed: glm5_next " + what);
}

void need(bool ok, const std::string& what) {
    if (!ok) fail(what);
}

int req_int(const JsonVal& obj, const char* key) {
    if (!obj.has(key)) fail(std::string("missing integer field '") + key + "'");
    return (int)obj.at(key).req_int(key);
}

bool req_bool(const JsonVal& obj, const char* key) {
    if (!obj.has(key) || obj.at(key).type != JsonVal::Bool) fail(std::string("missing boolean field '") + key + "'");
    return obj.at(key).b;
}

std::string req_str(const JsonVal& obj, const char* key) {
    if (!obj.has(key) || obj.at(key).type != JsonVal::String) fail(std::string("missing string field '") + key + "'");
    return obj.at(key).str;
}

std::vector<std::string> str_list(const JsonVal& obj, const char* key) {
    if (!obj.has(key) || obj.at(key).type != JsonVal::Array) fail(std::string("missing array field '") + key + "'");
    std::vector<std::string> out;
    for (const auto& x : obj.at(key).arr) {
        if (x.type != JsonVal::String) fail(std::string("array field '") + key + "' must contain strings");
        out.push_back(x.str);
    }
    return out;
}

std::vector<int> int_list(const JsonVal& v, const char* what) {
    if (v.type != JsonVal::Array) fail(std::string("field '") + what + "' must be an integer array");
    std::vector<int> out;
    for (const auto& x : v.arr) out.push_back((int)x.req_int(what));
    return out;
}

bool layer_in(const std::vector<int>& xs, int layer) {
    return std::find(xs.begin(), xs.end(), layer) != xs.end();
}

} // namespace

Glm5NextConfig Glm5NextConfig::from_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    return from_json_text(std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()));
}

Glm5NextConfig Glm5NextConfig::from_json_text(const std::string& json_text) {
    const JsonVal root = JsonParser::parse(json_text);
    const std::string root_type = root.has("model_type") ? root.at("model_type").as_str() : "";
    if (root_type != "glm5_next" && root_type != "glm5_next_text") {
        fail("not a glm5_next config (model_type=" + root_type + ")");
    }
    const JsonVal& t = root.has("text_config") ? root.at("text_config") : root;
    if (t.has("model_type")) {
        const std::string tt = t.at("model_type").as_str();
        need(tt == "glm5_next_text" || tt == "glm5_next", "text_config.model_type must be glm5_next_text");
    }

    Glm5NextConfig c;
    c.vocab = req_int(t, "vocab_size");
    c.hidden = req_int(t, "hidden_size");
    c.dense_intermediate = req_int(t, "intermediate_size");
    c.moe_intermediate = req_int(t, "moe_intermediate_size");
    c.layers = req_int(t, "num_hidden_layers");
    c.attention_heads = req_int(t, "num_attention_heads");
    c.key_value_heads = req_int(t, "num_key_value_heads");
    c.q_lora_rank = req_int(t, "q_lora_rank");
    c.kv_lora_rank = req_int(t, "kv_lora_rank");
    c.qk_rope_head_dim = req_int(t, "qk_rope_head_dim");
    c.qk_nope_head_dim = req_int(t, "qk_nope_head_dim");
    c.qk_head_dim = t.has("qk_head_dim") ? (int)t.at("qk_head_dim").req_int("qk_head_dim") : c.qk_rope_head_dim + c.qk_nope_head_dim;
    c.v_head_dim = req_int(t, "v_head_dim");
    c.mla_use_nope = req_bool(t, "mla_use_nope");
    c.max_position_embeddings = req_int(t, "max_position_embeddings");
    c.rms_norm_eps = (float)t.at("rms_norm_eps").as_double();
    c.num_nextn_predict_layers = t.has("num_nextn_predict_layers") ? (int)t.at("num_nextn_predict_layers").req_int("num_nextn_predict_layers") : 0;
    if (t.has("eos_token_id")) {
        const auto& eos = t.at("eos_token_id");
        if (eos.type == JsonVal::Array) c.eos_token_ids = int_list(eos, "eos_token_id");
        else if (eos.type == JsonVal::Number) c.eos_token_ids.push_back((int)eos.req_int("eos_token_id"));
    }

    c.layer_types = str_list(t, "layer_types");
    c.mlp_layer_types = str_list(t, "mlp_layer_types");
    c.indexer_types = str_list(t, "indexer_types");
    if (!t.has("linear_attn_config") || t.at("linear_attn_config").type != JsonVal::Object) fail("missing object field 'linear_attn_config'");
    const JsonVal& la = t.at("linear_attn_config");
    c.linear_num_heads = (int)la.at("num_heads").req_int("linear_attn_config.num_heads");
    c.linear_head_dim = (int)la.at("head_dim").req_int("linear_attn_config.head_dim");
    c.linear_conv_kernel = (int)la.at("short_conv_kernel_size").req_int("linear_attn_config.short_conv_kernel_size");
    c.linear_lower_bound = (float)la.at("gate_lower_bound").as_double();
    if (la.has("kda_layers")) c.kda_layers = int_list(la.at("kda_layers"), "linear_attn_config.kda_layers");
    if (la.has("full_attn_layers")) c.full_attention_layers = int_list(la.at("full_attn_layers"), "linear_attn_config.full_attn_layers");

    c.index_heads = req_int(t, "index_n_heads");
    c.index_head_dim = req_int(t, "index_head_dim");
    c.index_topk = req_int(t, "index_topk");
    c.index_kpool = req_int(t, "index_kpool");
    c.index_kpool_compress = req_bool(t, "index_kpool_compress");
    c.index_kpool_always_select_tail = req_bool(t, "index_kpool_always_select_tail");
    c.index_share_for_mtp_iteration = req_bool(t, "index_share_for_mtp_iteration");
    c.indexer_rope_interleave = req_bool(t, "indexer_rope_interleave");

    c.first_k_dense_replace = req_int(t, "first_k_dense_replace");
    c.shared_experts = req_int(t, "n_shared_experts");
    c.routed_experts = req_int(t, "n_routed_experts");
    c.experts_per_token = req_int(t, "num_experts_per_tok");
    c.n_group = req_int(t, "n_group");
    c.topk_group = req_int(t, "topk_group");
    c.norm_topk_prob = req_bool(t, "norm_topk_prob");
    c.routed_scaling_factor = (float)t.at("routed_scaling_factor").as_double();
    c.swiglu_limit = (float)t.at("swiglu_limit").as_double();
    c.scoring_func = req_str(t, "scoring_func");
    c.topk_method = req_str(t, "topk_method");
    c.hidden_act = req_str(t, "hidden_act");

    c.mhc = req_bool(t, "mhc");
    c.hc_mult = req_int(t, "hc_mult");
    c.hc_sinkhorn_iters = req_int(t, "hc_sinkhorn_iters");
    c.hc_eps = (float)t.at("hc_eps").as_double();

    if (root.has("quantization_config")) {
        const JsonVal& q = root.at("quantization_config");
        c.quant_method = q.has("quant_method") ? q.at("quant_method").as_str() : "";
        const std::string qfmt = q.has("format") ? q.at("format").as_str() : "";
        if (c.quant_method == "kroq" || c.quant_method == "kroq_v1" || c.quant_method == "kroq_v1.0" ||
            c.quant_method == "xefitq" || c.quant_method == "xefitq_v4" || c.quant_method == "xefitq_v4p1" ||
            qfmt == "kroq" || qfmt == "kroq_v1" || qfmt == "kroq_wire_v1" ||
            qfmt == "xefitq_v4" || qfmt == "xefitq_v4p1") {
            c.quant = Glm5QuantKind::XeFitqV4;
            c.xefitq_wire_ver = q.has("wire_ver") ? q.at("wire_ver").as_str() : "1";
            if (q.has("bpw_n16")) {
                c.xefitq_bpw_n16 = static_cast<uint32_t>(q.at("bpw_n16").req_int("quantization_config.bpw_n16"));
            } else if (q.has("avg_bits")) {
                c.exl3_avg_bits = q.at("avg_bits").as_double();
            }
        } else if (c.quant_method == "exl3") {
            c.quant = Glm5QuantKind::Exl3Mul1;
            c.exl3_codebook = q.has("codebook") ? q.at("codebook").as_str() : "";
            c.exl3_avg_bits = q.has("avg_bits") ? q.at("avg_bits").as_double()
                            : (q.has("bits") ? q.at("bits").as_double() : 0.0);
            c.exl3_head_bits = q.has("head_bits") ? (int)q.at("head_bits").req_int("quantization_config.head_bits") : 0;
        } else if (c.quant_method == "fp8" || (q.has("fmt") && q.at("fmt").as_str() == "e4m3")) {
            // zai-org's official FP8 config omits quant_method and is identified by fmt=e4m3 plus [128,128] blocks.
            c.quant = Glm5QuantKind::Fp8Block128;
            c.fp8_fmt = q.has("fmt") ? q.at("fmt").as_str() : "";
            if (q.has("weight_block_size") && q.at("weight_block_size").type == JsonVal::Array && q.at("weight_block_size").arr.size() == 2) {
                c.fp8_block_m = (int)q.at("weight_block_size").arr[0].req_int("weight_block_size[0]");
                c.fp8_block_n = (int)q.at("weight_block_size").arr[1].req_int("weight_block_size[1]");
            }
        } else {
            c.quant = Glm5QuantKind::None;
        }
    }

    c.validate();
    return c;
}

bool Glm5NextConfig::is_linear_attention(int layer) const {
    return layer >= 0 && layer < layers && layer_types[(size_t)layer] == "linear_attention";
}

bool Glm5NextConfig::is_sparse_attention(int layer) const {
    if (layer < 0 || layer >= layers) return false;
    const std::string& x = layer_types[(size_t)layer];
    return x == "deepseek_sparse_attention" || x == "indexed_attention" || x == "full_attention";
}

bool Glm5NextConfig::is_dense_mlp(int layer) const {
    return layer >= 0 && layer < layers && mlp_layer_types[(size_t)layer] == "dense";
}

bool Glm5NextConfig::is_sparse_mlp(int layer) const {
    return layer >= 0 && layer < layers && mlp_layer_types[(size_t)layer] == "sparse";
}

bool Glm5NextConfig::is_full_indexer(int layer) const {
    return layer >= 0 && layer < layers && indexer_types[(size_t)layer] == "full";
}

void Glm5NextConfig::validate() const {
    need(vocab > 0 && hidden > 0 && layers > 0, "positive vocab/hidden/layer dimensions required");
    need((int)layer_types.size() == layers, "layer_types length must equal num_hidden_layers");
    need((int)mlp_layer_types.size() == layers, "mlp_layer_types length must equal num_hidden_layers");
    need((int)indexer_types.size() == layers, "indexer_types length must equal num_hidden_layers");
    need(attention_heads == key_value_heads, "MLA requires num_attention_heads == num_key_value_heads");
    need(qk_head_dim == qk_nope_head_dim + qk_rope_head_dim, "qk_head_dim must equal nope + rope dims");
    need(mla_use_nope, "only mla_use_nope=true is supported");
    need(qk_rope_head_dim == 0, "the GLM-5.3 kernel contract is no-RoPE MLA (qk_rope_head_dim=0)");
    need(qk_nope_head_dim > 0 && v_head_dim > 0 && q_lora_rank > 0 && kv_lora_rank > 0, "positive MLA dimensions required");

    int linear_count = 0, sparse_count = 0, dense_count = 0, sparse_mlp_count = 0;
    for (int l = 0; l < layers; ++l) {
        const std::string& lt = layer_types[(size_t)l];
        need(lt == "linear_attention" || lt == "deepseek_sparse_attention" || lt == "indexed_attention" || lt == "full_attention",
             "unsupported layer_types entry '" + lt + "'");
        const std::string& mt = mlp_layer_types[(size_t)l];
        need(mt == "dense" || mt == "sparse", "unsupported mlp_layer_types entry '" + mt + "'");
        const std::string& it = indexer_types[(size_t)l];
        need(it == "full" || it == "shared", "unsupported indexer_types entry '" + it + "'");
        if (lt == "linear_attention") ++linear_count; else ++sparse_count;
        if (mt == "dense") ++dense_count; else ++sparse_mlp_count;
        if (!is_sparse_attention(l)) need(it == "full", "KDA layers must not share a sparse-attention index selection");
    }
    need(linear_count + sparse_count == layers && sparse_count > 0, "hybrid KDA/DSA schedule required");
    need(first_k_dense_replace == dense_count, "first_k_dense_replace must match the dense MLP prefix");
    need(dense_count + sparse_mlp_count == layers, "dense/sparse MLP schedule mismatch");
    if (!kda_layers.empty()) {
        need((int)kda_layers.size() == linear_count, "linear_attn_config.kda_layers length mismatch");
        for (int l = 0; l < layers; ++l) need(layer_in(kda_layers, l) == is_linear_attention(l), "linear_attn_config.kda_layers disagrees with layer_types");
    }
    if (!full_attention_layers.empty()) {
        need((int)full_attention_layers.size() == sparse_count, "linear_attn_config.full_attn_layers length mismatch");
        for (int l = 0; l < layers; ++l) need(layer_in(full_attention_layers, l) == is_sparse_attention(l), "linear_attn_config.full_attn_layers disagrees with layer_types");
    }

    need(linear_num_heads > 0 && linear_head_dim > 0, "positive linear-attention dimensions required");
    need(linear_num_heads * linear_head_dim % 128 == 0, "linear qkv width must be 128-aligned");
    need(linear_conv_kernel == 4, "KDA convolution kernels require kernel width 4");
    need(linear_lower_bound <= 0.0f, "linear_attn_config.gate_lower_bound must be non-positive");
    need(index_heads > 0 && index_head_dim > 0 && index_topk > 0, "positive indexer dimensions required");
    need(index_kpool >= 1, "index_kpool must be positive");
    need(index_topk % index_kpool == 0, "index_topk must be divisible by index_kpool");
    need(index_kpool_compress, "only index_kpool_compress=true is supported");
    need(index_kpool_always_select_tail, "only index_kpool_always_select_tail=true is supported");
    need(index_heads == 32 && index_head_dim == 128, "indexer kernels need 32 heads x dim 128");
    need(index_topk == 2048 && index_kpool == 4, "indexer kernels need topk 2048 / kpool 4");

    need(hidden_act == "silu", "hidden_act must be silu");
    need(scoring_func == "sigmoid" && topk_method == "noaux_tc", "router must be sigmoid / noaux_tc");
    need(shared_experts == 1, "exactly one shared expert is required");
    need(routed_experts >= experts_per_token && routed_experts <= 512, "router supports E <= 512");
    need(experts_per_token >= 1 && experts_per_token <= 16, "router supports top_k <= 16");
    need(n_group == 1 && topk_group == 1, "only ungrouped routing is supported");
    need(norm_topk_prob, "norm_topk_prob=true required");
    need(routed_scaling_factor > 0.0f && swiglu_limit > 0.0f, "positive routed scaling and SwiGLU clamp required");
    need(mhc && hc_mult == 4 && hc_sinkhorn_iters >= 1 && hc_eps > 0.0f, "mHC kernels require hc_mult 4 and Sinkhorn iterations");
    need(hidden % 128 == 0 && dense_intermediate % 32 == 0 && moe_intermediate % 32 == 0, "hidden/intermediate sizes must be kernel-aligned");
    need(num_nextn_predict_layers >= 0 && num_nextn_predict_layers <= 1, "at most one GLM-5.3 MTP layer is supported");
    need(max_position_embeddings > 0, "positive max_position_embeddings required");

    if (quant == Glm5QuantKind::XeFitqV4) {
        need(xefitq_bpw_n16 == 0u || xefitq_v4_valid_n16_v41(xefitq_bpw_n16),
             "unsupported XeFITQ v4.1 bpw_n16=" + std::to_string(xefitq_bpw_n16));
    } else if (quant == Glm5QuantKind::Exl3Mul1) {
        need(exl3_codebook.empty() || exl3_codebook == "mul1", "unsupported EXL3 codebook (only mul1 is supported)");
        need(exl3_avg_bits > 0.0 && exl3_avg_bits < 8.0, "EXL3 avg_bits outside the supported range");
        need(exl3_head_bits >= 4 && exl3_head_bits <= 8, "EXL3 head_bits outside the supported range");
    } else if (quant == Glm5QuantKind::Fp8Block128) {
        need(fp8_fmt == "e4m3", "only FP8 e4m3 checkpoints are supported");
        need(fp8_block_m == 128 && fp8_block_n == 128, "only FP8 weight_block_size [128,128] is supported");
    } else {
        fail("missing or unsupported quantization_config (need XeFITQ v4.1, EXL3 mul1 or FP8 e4m3 [128,128])");
    }
}


namespace {

std::string shape_str(const std::vector<int64_t>& shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

uint64_t dtype_size(const std::string& dtype) {
    if (dtype == "F8_E4M3" || dtype == "U8" || dtype == "I8") return 1;
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") return 2;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    return 0;
}

struct SchemaLookup {
    std::unordered_map<std::string, const Glm5TensorInfo*> by_name;
    explicit SchemaLookup(const std::vector<Glm5TensorInfo>& tensors) {
        for (const auto& t : tensors) {
            if (!by_name.emplace(t.name, &t).second) fail("duplicate tensor name '" + t.name + "'");
        }
    }
    const Glm5TensorInfo* find(const std::string& name) const {
        const auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : it->second;
    }
};

void expect_tensor(const SchemaLookup& lookup, Glm5SchemaReport& report, const std::string& name,
                   const std::string& dtype, std::vector<int64_t> shape) {
    const Glm5TensorInfo* t = lookup.find(name);
    if (!t) fail("missing tensor '" + name + "'");
    if (t->dtype != dtype || t->shape != shape) {
        fail("tensor '" + name + "' must be " + dtype + shape_str(shape) + ", got " + t->dtype + shape_str(t->shape));
    }
    uint64_t elems = 1;
    for (int64_t d : shape) elems *= (uint64_t)d;
    const uint64_t ds = dtype_size(dtype);
    if (ds != 0 && t->nbytes != 0 && t->nbytes != elems * ds) {
        fail("tensor '" + name + "' byte size does not match its shape/dtype");
    }
    ++report.required_tensors;
    report.required_bytes += t->nbytes ? t->nbytes : elems * ds;
}

void expect_fp8_linear(const SchemaLookup& lookup, Glm5SchemaReport& report, const std::string& base,
                       int64_t N, int64_t K, int bm, int bn) {
    expect_tensor(lookup, report, base + ".weight", "F8_E4M3", {N, K});
    expect_tensor(lookup, report, base + ".weight_scale_inv", "F32",
                  {(N + bm - 1) / bm, (K + bn - 1) / bn});
    ++report.quantized_linears;
}

void expect_exl3_linear(const SchemaLookup& lookup, Glm5SchemaReport& report, const std::string& base,
                        int64_t N, int64_t K) {
    expect_tensor(lookup, report, base + ".suh", "F16", {K});
    expect_tensor(lookup, report, base + ".svh", "F16", {N});
    expect_tensor(lookup, report, base + ".mul1", "I32", {});
    const Glm5TensorInfo* tr = lookup.find(base + ".trellis");
    if (!tr) fail("missing tensor '" + base + ".trellis'");
    if (tr->dtype != "I16" || tr->shape.size() != 3 || tr->shape[0] != K / 16 || tr->shape[1] != N / 16 ||
        tr->shape[2] <= 0 || (tr->shape[2] % 8) != 0) {
        fail("tensor '" + base + ".trellis' must be I16 [K/16,N/16,8*bits2], got " + tr->dtype + shape_str(tr->shape));
    }
    const int64_t bits2 = tr->shape[2] / 8;
    if (!(bits2 == 4 || bits2 == 5 || bits2 == 6 || bits2 == 7 || bits2 == 8 || bits2 == 10 || bits2 == 12 || bits2 == 14 || bits2 == 16)) {
        fail("tensor '" + base + ".trellis' has unsupported bits2=" + std::to_string(bits2));
    }
    expect_tensor(lookup, report, base + ".trellis", "I16", tr->shape);
    ++report.quantized_linears;
}

void expect_xefitq_linear(const SchemaLookup& lookup, Glm5SchemaReport& report, const std::string& base,
                          int64_t N, int64_t K) {
    std::string stem;
    if (lookup.find(base + ".kroq_v1.header")) stem = base + ".kroq_v1";
    else if (lookup.find(base + ".kroq.header")) stem = base + ".kroq";
    else if (lookup.find(base + ".xefitq_v4p1.header")) stem = base + ".xefitq_v4p1";
    else if (lookup.find(base + ".xefitq_v4.header")) stem = base + ".xefitq_v4";
    if (stem.empty()) {
        expect_tensor(lookup, report, base + ".weight", "BF16", {N, K});
        ++report.bf16_linears;
        return;
    }
    expect_tensor(lookup, report, stem + ".header", "U32", {static_cast<int64_t>(kXeFitqV4HeaderWords)});
    const Glm5TensorInfo* payload = lookup.find(stem + ".stream");
    if (!payload) payload = lookup.find(stem + ".packed");
    if (!payload) payload = lookup.find(stem + ".payload");
    if (!payload) payload = lookup.find(stem + ".trellis");
    if (!payload) fail("missing tensor '" + stem + ".stream/.payload'");
    if (payload->nbytes == 0) fail("tensor '" + payload->name + "' must be non-empty");
    ++report.required_tensors;
    report.required_bytes += payload->nbytes;
    expect_tensor(lookup, report, stem + ".svh", "F16", {N});
    if (const Glm5TensorInfo* suh = lookup.find(stem + ".suh_bit1")) {
        expect_tensor(lookup, report, suh->name, suh->dtype, {K / 8});
    } else if (const Glm5TensorInfo* suh_f16 = lookup.find(stem + ".suh_f16")) {
        expect_tensor(lookup, report, suh_f16->name, "F16", {K});
    } else if (const Glm5TensorInfo* suh_plain = lookup.find(stem + ".suh")) {
        if (suh_plain->dtype == "U8") expect_tensor(lookup, report, suh_plain->name, "U8", {K / 8});
        else expect_tensor(lookup, report, suh_plain->name, "F16", {K});
    } else {
        fail("missing suh tensor for '" + stem + "'");
    }
    ++report.quantized_linears;
}

void expect_model_quant_linear(const SchemaLookup& lookup, Glm5SchemaReport& report, const std::string& base,
                               int64_t N, int64_t K, Glm5QuantKind quant, int bm, int bn) {
    if (quant == Glm5QuantKind::XeFitqV4) expect_xefitq_linear(lookup, report, base, N, K);
    else if (quant == Glm5QuantKind::Exl3Mul1) expect_exl3_linear(lookup, report, base, N, K);
    else expect_fp8_linear(lookup, report, base, N, K, bm, bn);
}

void expect_exl3_or_raw_linear(const SchemaLookup& lookup, Glm5SchemaReport& report, const std::string& base,
                               int64_t N, int64_t K, Glm5QuantKind quant, const char* raw_dtype) {
    if (quant == Glm5QuantKind::XeFitqV4) expect_xefitq_linear(lookup, report, base, N, K);
    else if (quant == Glm5QuantKind::Exl3Mul1) expect_exl3_linear(lookup, report, base, N, K);
    else {
        expect_tensor(lookup, report, base + ".weight", raw_dtype, {N, K});
        ++report.bf16_linears;
    }
}

void validate_mlp_tensors(const Glm5NextConfig& cfg, const SchemaLookup& lookup, Glm5SchemaReport& report,
                         bool sparse_mlp, const std::string& lp) {
    const bool exl3 = cfg.quant == Glm5QuantKind::Exl3Mul1;
    const char* aux16 = exl3 ? "F16" : "BF16";
    const int64_t H = cfg.hidden;
    const int64_t di = cfg.dense_intermediate;
    const int64_t mi = cfg.moe_intermediate;
    if (!sparse_mlp) {
        for (const char* p : {"gate_proj", "up_proj"}) {
            expect_model_quant_linear(lookup, report, lp + "mlp." + p, di, H, cfg.quant, cfg.fp8_block_m, cfg.fp8_block_n);
        }
        expect_model_quant_linear(lookup, report, lp + "mlp.down_proj", H, di, cfg.quant, cfg.fp8_block_m, cfg.fp8_block_n);
    } else {
        expect_tensor(lookup, report, lp + "mlp.gate.weight", aux16, {cfg.routed_experts, H});
        expect_tensor(lookup, report, lp + "mlp.gate.e_score_correction_bias", "F32", {cfg.routed_experts});
        for (const char* p : {"gate_proj", "up_proj"}) {
            expect_model_quant_linear(lookup, report, lp + "mlp.shared_experts." + p, mi, H, cfg.quant, cfg.fp8_block_m, cfg.fp8_block_n);
        }
        expect_model_quant_linear(lookup, report, lp + "mlp.shared_experts.down_proj", H, mi, cfg.quant, cfg.fp8_block_m, cfg.fp8_block_n);
        for (int e = 0; e < cfg.routed_experts; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
            for (const char* p : {"gate_proj", "up_proj"}) {
                expect_model_quant_linear(lookup, report, ep + p, mi, H, cfg.quant, cfg.fp8_block_m, cfg.fp8_block_n);
            }
            expect_model_quant_linear(lookup, report, ep + "down_proj", H, mi, cfg.quant, cfg.fp8_block_m, cfg.fp8_block_n);
        }
    }
}

// Layer-N NextN draft block: eh_proj/enorm/hnorm, a sparse-attention + sparse-MoE block and the shared head.
// It is stored as FP8 + BF16 in the official checkpoint; `cfg.quant` only selects the routed-expert layout.
void validate_mtp_layer_tensors(const Glm5NextConfig& cfg, const SchemaLookup& lookup, Glm5SchemaReport& report,
                                const std::string& lp) {
    const int64_t H = cfg.hidden;
    const int64_t hq = cfg.attention_heads;
    const int64_t qk = cfg.qk_head_dim;
    const int64_t vv = cfg.v_head_dim;
    const int64_t ql = cfg.q_lora_rank;
    const int64_t kl = cfg.kv_lora_rank;
    const int64_t idxdim = cfg.index_heads * cfg.index_head_dim;
    report.has_mtp_weights = true;
    expect_tensor(lookup, report, lp + "eh_proj.weight", "BF16", {H, 2 * H});
    expect_tensor(lookup, report, lp + "enorm.weight", "BF16", {H});
    expect_tensor(lookup, report, lp + "hnorm.weight", "BF16", {H});
    expect_tensor(lookup, report, lp + "shared_head.norm.weight", "BF16", {H});
    expect_tensor(lookup, report, lp + "input_layernorm.weight", "BF16", {H});
    expect_tensor(lookup, report, lp + "post_attention_layernorm.weight", "BF16", {H});
    // The draft block is a sparse-attention + sparse-MoE block. It has no mHC tensors.
    expect_tensor(lookup, report, lp + "self_attn.q_a_proj.weight", "F8_E4M3", {ql, H});
    expect_tensor(lookup, report, lp + "self_attn.q_a_proj.weight_scale_inv", "F32", {(ql + 127) / 128, (H + 127) / 128});
    expect_tensor(lookup, report, lp + "self_attn.q_a_layernorm.weight", "BF16", {ql});
    expect_tensor(lookup, report, lp + "self_attn.q_b_proj.weight", "F8_E4M3", {hq * qk, ql});
    expect_tensor(lookup, report, lp + "self_attn.q_b_proj.weight_scale_inv", "F32", {(hq * qk + 127) / 128, (ql + 127) / 128});
    expect_tensor(lookup, report, lp + "self_attn.kv_a_proj_with_mqa.weight", "F8_E4M3", {kl, H});
    expect_tensor(lookup, report, lp + "self_attn.kv_a_proj_with_mqa.weight_scale_inv", "F32", {(kl + 127) / 128, (H + 127) / 128});
    expect_tensor(lookup, report, lp + "self_attn.kv_a_layernorm.weight", "BF16", {kl});
    expect_tensor(lookup, report, lp + "self_attn.kv_b_proj.weight", "BF16", {hq * (cfg.qk_nope_head_dim + vv), kl});
    expect_tensor(lookup, report, lp + "self_attn.o_proj.weight", "F8_E4M3", {H, hq * vv});
    expect_tensor(lookup, report, lp + "self_attn.o_proj.weight_scale_inv", "F32", {(H + 127) / 128, (hq * vv + 127) / 128});
    const std::string ip = lp + "self_attn.indexer.";
    expect_tensor(lookup, report, ip + "wq_b.weight", "BF16", {idxdim, ql});
    expect_tensor(lookup, report, ip + "wk.weight", "BF16", {cfg.index_head_dim, H});
    expect_tensor(lookup, report, ip + "k_norm.weight", "BF16", {cfg.index_head_dim});
    expect_tensor(lookup, report, ip + "k_norm.bias", "BF16", {cfg.index_head_dim});
    expect_tensor(lookup, report, ip + "weights_proj.weight", "BF16", {cfg.index_heads, H});
    expect_tensor(lookup, report, ip + "index_kpool_compress_ape", "BF16", {cfg.index_kpool, cfg.index_head_dim});
    expect_tensor(lookup, report, ip + "index_kpool_compress_gate", "BF16", {cfg.index_head_dim, H});
    validate_mlp_tensors(cfg, lookup, report, true, lp);
}

} // namespace

Glm5SchemaReport glm5_validate_text_schema(const Glm5NextConfig& cfg, const std::vector<Glm5TensorInfo>& tensors) {
    cfg.validate();
    SchemaLookup lookup(tensors);
    Glm5SchemaReport report;
    const bool exl3 = cfg.quant == Glm5QuantKind::Exl3Mul1;
    const bool xefitq = cfg.quant == Glm5QuantKind::XeFitqV4;
    const char* aux16 = exl3 ? "F16" : "BF16";
    const std::string root = "model.language_model.";
    const int64_t H = cfg.hidden;
    const int64_t qkv = cfg.linear_qkv_dim();
    const int64_t hq = cfg.attention_heads;
    const int64_t qk = cfg.qk_head_dim;
    const int64_t vv = cfg.v_head_dim;
    const int64_t ql = cfg.q_lora_rank;
    const int64_t kl = cfg.kv_lora_rank;
    const int64_t idxdim = cfg.index_heads * cfg.index_head_dim;

    expect_tensor(lookup, report, root + "embed_tokens.weight", "BF16", {cfg.vocab, H});
    expect_tensor(lookup, report, root + "norm.weight", "BF16", {H});
    if (xefitq) expect_xefitq_linear(lookup, report, "lm_head", cfg.vocab, H);
    else if (exl3) expect_exl3_linear(lookup, report, "lm_head", cfg.vocab, H);
    else {
        expect_tensor(lookup, report, "lm_head.weight", "BF16", {cfg.vocab, H});
        ++report.bf16_linears;
    }

    auto validate_attention = [&](int layer, const std::string& lp, bool fused_linear_layout) {
        if (cfg.is_linear_attention(layer)) {
            if (fused_linear_layout) {
                report.fused_kda_layout = true;
                expect_exl3_or_raw_linear(lookup, report, lp + "self_attn.qkv_proj", 3 * qkv, H, cfg.quant, aux16);
                expect_tensor(lookup, report, lp + "self_attn.conv1d.weight", "BF16", {3 * qkv, 1, cfg.linear_conv_kernel});
            } else {
                // The FP8 reference checkpoint stores unmixed q/k/v projections and depthwise convs.
                for (const char* x : {"q", "k", "v"}) {
                    expect_tensor(lookup, report, lp + "self_attn." + x + "_proj.weight", "BF16", {qkv, H});
                    expect_tensor(lookup, report, lp + "self_attn." + x + "_conv1d.weight", "BF16", {qkv, 1, cfg.linear_conv_kernel});
                    report.bf16_linears += 1;
                }
            }
            expect_tensor(lookup, report, lp + "self_attn.f_a_proj.weight", aux16, {cfg.linear_head_dim, H});
            expect_tensor(lookup, report, lp + "self_attn.f_b_proj.weight", aux16, {qkv, cfg.linear_head_dim});
            expect_tensor(lookup, report, lp + "self_attn.g_a_proj.weight", aux16, {cfg.linear_head_dim, H});
            expect_tensor(lookup, report, lp + "self_attn.g_b_proj.weight", aux16, {qkv, cfg.linear_head_dim});
            expect_tensor(lookup, report, lp + "self_attn.b_proj.weight", aux16, {cfg.linear_num_heads, H});
            expect_tensor(lookup, report, lp + "self_attn.dt_bias", "F32", {qkv});
            expect_tensor(lookup, report, lp + "self_attn.A_log", "F32", {cfg.linear_num_heads});
            expect_tensor(lookup, report, lp + "self_attn.o_norm.weight", "BF16", {cfg.linear_head_dim});
            expect_exl3_or_raw_linear(lookup, report, lp + "self_attn.o_proj", H, qkv, cfg.quant, "BF16");
        } else {
            expect_model_quant_linear(lookup, report, lp + "self_attn.q_a_proj", ql, H, cfg.quant, cfg.fp8_block_m, cfg.fp8_block_n);
            expect_tensor(lookup, report, lp + "self_attn.q_a_layernorm.weight", "BF16", {ql});
            expect_model_quant_linear(lookup, report, lp + "self_attn.q_b_proj", hq * qk, ql, cfg.quant, cfg.fp8_block_m, cfg.fp8_block_n);
            expect_model_quant_linear(lookup, report, lp + "self_attn.kv_a_proj_with_mqa", kl + cfg.qk_rope_head_dim, H, cfg.quant, cfg.fp8_block_m, cfg.fp8_block_n);
            expect_tensor(lookup, report, lp + "self_attn.kv_a_layernorm.weight", "BF16", {kl});
            expect_tensor(lookup, report, lp + "self_attn.kv_b_proj.weight", aux16, {hq * (cfg.qk_nope_head_dim + vv), kl});
            expect_model_quant_linear(lookup, report, lp + "self_attn.o_proj", H, hq * vv, cfg.quant, cfg.fp8_block_m, cfg.fp8_block_n);
            if (cfg.is_full_indexer(layer)) {
                const std::string ip = lp + "self_attn.indexer.";
                expect_exl3_or_raw_linear(lookup, report, ip + "wq_b", idxdim, ql, cfg.quant, "BF16");
                expect_tensor(lookup, report, ip + "wk.weight", aux16, {cfg.index_head_dim, H});
                expect_tensor(lookup, report, ip + "k_norm.weight", aux16, {cfg.index_head_dim});
                expect_tensor(lookup, report, ip + "k_norm.bias", aux16, {cfg.index_head_dim});
                expect_tensor(lookup, report, ip + "weights_proj.weight", aux16, {cfg.index_heads, H});
                expect_tensor(lookup, report, ip + "index_kpool_compress_ape", exl3 ? "F32" : "BF16", {cfg.index_kpool, cfg.index_head_dim});
                expect_tensor(lookup, report, ip + "index_kpool_compress_gate", aux16, {cfg.index_head_dim, H});
            }
        }
    };

    auto validate_mlp = [&](bool sparse_mlp, const std::string& lp) {
        validate_mlp_tensors(cfg, lookup, report, sparse_mlp, lp);
    };

    for (int layer = 0; layer < cfg.layers; ++layer) {
        const std::string lp = root + "layers." + std::to_string(layer) + ".";
        expect_tensor(lookup, report, lp + "input_layernorm.weight", "BF16", {H});
        expect_tensor(lookup, report, lp + "post_attention_layernorm.weight", "BF16", {H});
        const int64_t hc_rows = (2 + cfg.hc_mult) * cfg.hc_mult;
        for (const char* hc : {"attn", "ffn"}) {
            expect_tensor(lookup, report, lp + "hc_" + hc + "_base", "F32", {hc_rows});
            expect_tensor(lookup, report, lp + "hc_" + hc + "_scale", "F32", {3});
            expect_tensor(lookup, report, lp + "hc_" + hc + "_fn", exl3 ? "F32" : "BF16", {hc_rows, cfg.hc_mult * H});
        }
        const bool fused_kda = exl3 || (xefitq && (lookup.find(lp + "self_attn.qkv_proj.kroq_v1.header") != nullptr ||
                                                   lookup.find(lp + "self_attn.qkv_proj.kroq.header") != nullptr ||
                                                   lookup.find(lp + "self_attn.qkv_proj.xefitq_v4p1.header") != nullptr ||
                                                   lookup.find(lp + "self_attn.qkv_proj.xefitq_v4.header") != nullptr));
        validate_attention(layer, lp, fused_kda);
        validate_mlp(cfg.is_sparse_mlp(layer), lp);
    }

    if (cfg.has_mtp()) {
        // GLM-5.3 stores one NextN draft block as `layers.N` (N == num_hidden_layers).
        // HF's eager implementation currently ignores these tensors, but the checkpoint
        // schema is stable and the native engine can use them for self-speculation.
        const int layer = cfg.layers;
        const std::string lp = root + "layers." + std::to_string(layer) + ".";
        if (lookup.find(lp + "eh_proj.weight")) {
            validate_mtp_layer_tensors(cfg, lookup, report, lp);
        } else {
            fail("config requests num_nextn_predict_layers but checkpoint has no layers." + std::to_string(layer) + " MTP weights");
        }
    }
    return report;
}


Glm5SchemaReport glm5_validate_mtp_sidecar(const Glm5NextConfig& cfg, const std::vector<Glm5TensorInfo>& tensors) {
    cfg.validate();
    if (cfg.has_mtp()) {
        fail("MTP sidecar rejected: config already sets num_nextn_predict_layers=" +
             std::to_string(cfg.num_nextn_predict_layers) + " (the draft block belongs to the main checkpoint)");
    }
    const std::string lp = "model.language_model.layers." + std::to_string(cfg.layers) + ".";
    std::vector<Glm5TensorInfo> mine;
    for (const auto& t : tensors) {
        if (t.name.rfind(lp, 0) == 0) mine.push_back(t);
    }
    if (mine.empty()) fail("MTP sidecar has no '" + lp + "*' tensors");
    SchemaLookup lookup(mine);
    // Support both the official FP8 e4m3 [128,128] + BF16 draft block and an EXL3 (mul1) quantized sidecar.
    Glm5NextConfig sc = cfg;
    const bool sidecar_exl3 = lookup.find(lp + "mlp.experts.0.gate_proj.trellis") != nullptr;
    sc.quant = sidecar_exl3 ? Glm5QuantKind::Exl3Mul1 : Glm5QuantKind::Fp8Block128;
    sc.fp8_fmt = sidecar_exl3 ? "" : "e4m3";
    sc.fp8_block_m = sc.fp8_block_n = sidecar_exl3 ? 0 : 128;
    sc.num_nextn_predict_layers = 1;
    sc.validate();
    Glm5SchemaReport report;
    if (!lookup.find(lp + "eh_proj.weight")) fail("MTP sidecar is missing '" + lp + "eh_proj.weight'");
    validate_mtp_layer_tensors(sc, lookup, report, lp);
    return report;
}

void glm5_mtp_input_reference(const float* emb, const float* h, const float* enorm_w, const float* hnorm_w,
                              const float* eh_proj, int H, float eps, float* out) {
    if (!emb || !h || !enorm_w || !hnorm_w || !eh_proj || !out || H <= 0) fail("invalid MTP input reference arguments");
    std::vector<float> cat((size_t)2 * (size_t)H);
    auto norm_into = [&](const float* x, const float* w, float* y) {
        double ss = 0.0;
        for (int i = 0; i < H; ++i) ss += (double)x[i] * x[i];
        const float r = 1.0f / std::sqrt((float)(ss / (double)H) + eps);
        for (int i = 0; i < H; ++i) y[i] = w[i] * (x[i] * r);
    };
    norm_into(emb, enorm_w, cat.data());        // the token embedding comes first
    norm_into(h, hnorm_w, cat.data() + H);      // then the backbone hidden state
    for (int r = 0; r < H; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < 2 * H; ++c) acc += eh_proj[(size_t)r * (size_t)(2 * H) + (size_t)c] * cat[(size_t)c];
        out[r] = acc;
    }
}

void glm5_mtp_head_reference(const float* x, const float* head_norm_w, const float* lm_head, int H, int V, float eps,
                             float* logits) {
    if (!x || !head_norm_w || !lm_head || !logits || H <= 0 || V <= 0) fail("invalid MTP head reference arguments");
    std::vector<float> y((size_t)H);
    double ss = 0.0;
    for (int i = 0; i < H; ++i) ss += (double)x[i] * x[i];
    const float r = 1.0f / std::sqrt((float)(ss / (double)H) + eps);
    for (int i = 0; i < H; ++i) y[(size_t)i] = head_norm_w[i] * (x[i] * r);
    for (int v = 0; v < V; ++v) {
        float acc = 0.0f;
        for (int i = 0; i < H; ++i) acc += lm_head[(size_t)v * (size_t)H + (size_t)i] * y[(size_t)i];
        logits[v] = acc;
    }
}

void glm5_kda_step_reference(const float* q, const float* k, const float* v, const float* g,
                             float b_raw, float A_log, float lower_bound, int head_dim,
                             float* state, float* out) {
    if (!q || !k || !v || !g || !state || !out || head_dim <= 0) fail("invalid KDA reference arguments");
    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    std::vector<float> qn((size_t)head_dim), kn((size_t)head_dim);
    float qs = 0.0f, ks = 0.0f;
    for (int i = 0; i < head_dim; ++i) { qs += q[i] * q[i]; ks += k[i] * k[i]; }
    const float qi = 1.0f / std::sqrt(qs + 1e-6f) / std::sqrt((float)head_dim);
    const float ki = 1.0f / std::sqrt(ks + 1e-6f);
    for (int i = 0; i < head_dim; ++i) { qn[(size_t)i] = q[i] * qi; kn[(size_t)i] = k[i] * ki; }
    const float beta = sigmoid(b_raw);
    const float ae = std::exp(A_log);
    for (int r = 0; r < head_dim; ++r) {
        float* sr = state + (size_t)r * head_dim;
        float mem = 0.0f;
        for (int c = 0; c < head_dim; ++c) {
            const float decay = std::exp(lower_bound * sigmoid(ae * g[c]));
            sr[c] *= decay;
            mem += sr[c] * kn[(size_t)c];
        }
        const float delta = (v[r] - mem) * beta;
        float o = 0.0f;
        for (int c = 0; c < head_dim; ++c) {
            sr[c] += delta * kn[(size_t)c];
            o += sr[c] * qn[(size_t)c];
        }
        out[r] = o;
    }
}

void glm5_hc_mix_reference(const float* x, const float* fn, const float* base, const float* scale,
                           int H, int hc, int sinkhorn_iters, float norm_eps, float hc_eps,
                           float* pre, float* post, float* comb) {
    if (!x || !fn || !base || !scale || !pre || !post || !comb || H <= 0 || hc <= 0) fail("invalid mHC reference arguments");
    const int D = hc * H;
    const int rows = (2 + hc) * hc;
    double ss = 0.0;
    for (int i = 0; i < D; ++i) ss += (double)x[i] * x[i];
    const float inv = 1.0f / std::sqrt((float)(ss / (double)D) + norm_eps);
    std::vector<float> mix((size_t)rows);
    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) acc += (x[i] * inv) * fn[(size_t)r * D + i];
        mix[(size_t)r] = acc;
    }
    auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
    for (int j = 0; j < hc; ++j) {
        pre[j] = sigmoid(mix[(size_t)j] * scale[0] + base[j]) + hc_eps;
        post[j] = 2.0f * sigmoid(mix[(size_t)hc + j] * scale[1] + base[hc + j]);
    }
    for (int j = 0; j < hc; ++j) {
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < hc; ++i) {
            const float v = mix[(size_t)(2 * hc + j * hc + i)] * scale[2] + base[2 * hc + j * hc + i];
            comb[j * hc + i] = v;
            mx = std::max(mx, v);
        }
        float den = 0.0f;
        for (int i = 0; i < hc; ++i) { comb[j * hc + i] = std::exp(comb[j * hc + i] - mx); den += comb[j * hc + i]; }
        for (int i = 0; i < hc; ++i) comb[j * hc + i] = comb[j * hc + i] / den + hc_eps;
    }
    // The GPU kernel stores comb transposed relative to the torch display: row i is the output-stream
    // mixture over input streams j. Sinkhorn alternates input-column and output-row normalization.
    for (int it = 0; it < sinkhorn_iters; ++it) {
        for (int i = 0; i < hc; ++i) {
            float s = 0.0f;
            for (int j = 0; j < hc; ++j) s += comb[j * hc + i];
            for (int j = 0; j < hc; ++j) comb[j * hc + i] /= (s + hc_eps);
        }
        if (it + 1 < sinkhorn_iters) {
            for (int j = 0; j < hc; ++j) {
                float s = 0.0f;
                for (int i = 0; i < hc; ++i) s += comb[j * hc + i];
                for (int i = 0; i < hc; ++i) comb[j * hc + i] /= (s + hc_eps);
            }
        }
    }
}

void glm5_router_topk_reference(const float* logits, const float* bias, int E, int topk,
                                float route_scale, int* ids, float* weights) {
    if (!logits || !bias || !ids || !weights || E <= 0 || topk <= 0 || topk > E) fail("invalid router reference arguments");
    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    std::vector<char> used((size_t)E, 0);
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        float best = -std::numeric_limits<float>::infinity();
        int bi = 0;
        for (int e = 0; e < E; ++e) {
            if (used[(size_t)e]) continue;
            const float v = sigmoid(logits[e]) + bias[e];
            if (v > best || (v == best && e < bi)) { best = v; bi = e; }
        }
        used[(size_t)bi] = 1;
        ids[k] = bi;
        weights[k] = sigmoid(logits[bi]);
        sum += weights[k];
    }
    for (int k = 0; k < topk; ++k) weights[k] = route_scale * weights[k] / (sum + 1e-20f);
}

void glm5_index_compress4_reference(const float* keys, const float* gates, const float* ape,
                                    int index_dim, float* out_key) {
    if (!keys || !gates || !ape || !out_key || index_dim <= 0) fail("invalid index compression arguments");
    for (int d = 0; d < index_dim; ++d) {
        float w[4];
        float mx = -std::numeric_limits<float>::infinity();
        for (int r = 0; r < 4; ++r) { w[r] = gates[(size_t)r * index_dim + d] + ape[(size_t)r * index_dim + d]; mx = std::max(mx, w[r]); }
        float den = 0.0f;
        for (int r = 0; r < 4; ++r) { w[r] = std::exp(w[r] - mx); den += w[r]; }
        float acc = 0.0f;
        for (int r = 0; r < 4; ++r) acc += (w[r] / den) * keys[(size_t)r * index_dim + d];
        out_key[d] = acc;
    }
}

void glm5_index_expand_reference(const int* groups, int kg, int group, int pos, int* out) {
    if (!groups || !out || kg < 0 || group <= 0 || pos < 0) fail("invalid index expansion arguments");
    for (int g = 0; g < kg; ++g) {
        for (int r = 0; r < group; ++r) out[g * group + r] = groups[g] < 0 ? -1 : groups[g] * group + r;
    }
    const int complete = (pos + 1) / group;
    for (int r = 0; r + 1 < group; ++r) {
        const int t = complete * group + r;
        out[kg * group + r] = t <= pos ? t : -1;
    }
}

Glm5MemoryEstimate glm5_estimate_bf16_memory(const Glm5NextConfig& c) {
    Glm5MemoryEstimate m;
    const uint64_t H = (uint64_t)c.hidden;
    const uint64_t qkv = (uint64_t)c.linear_qkv_dim();
    const uint64_t hq = (uint64_t)c.attention_heads;
    const uint64_t qk = (uint64_t)c.qk_head_dim;
    const uint64_t vv = (uint64_t)c.v_head_dim;
    const uint64_t ql = (uint64_t)c.q_lora_rank;
    const uint64_t kl = (uint64_t)c.kv_lora_rank;
    const uint64_t mi = (uint64_t)c.moe_intermediate;
    const uint64_t di = (uint64_t)c.dense_intermediate;

    m.embedding_bytes = (uint64_t)c.vocab * H * 2;
    m.lm_head_bytes = m.embedding_bytes;
    for (int l = 0; l < c.layers; ++l) {
        if (c.is_linear_attention(l)) {
            uint64_t bytes = 0;
            bytes += 3 * qkv * H * 2;                    // q/k/v projections
            bytes += 3 * qkv * (uint64_t)c.linear_conv_kernel * 2; // depthwise q/k/v convs (BF16 in the reference checkpoint)
            bytes += 2 * ((uint64_t)c.linear_head_dim * H + qkv * c.linear_head_dim) * 2; // f and g low-rank pairs
            bytes += H * (uint64_t)c.linear_num_heads * 2; // beta projection
            bytes += qkv * H * 2;                        // output projection
            bytes += qkv * 4 + (uint64_t)c.linear_num_heads * 4 + (uint64_t)c.linear_head_dim * 2; // dt/A/norm
            m.dense_attention_bytes += bytes;
        } else {
            uint64_t bytes = 0;
            bytes += ql * H * 2;                         // q_a_proj
            bytes += hq * qk * ql * 2;                   // q_b_proj
            bytes += kl * H * 2;                         // kv_a_proj_with_mqa (rope dim is zero)
            bytes += hq * (qk + vv) * kl * 2;            // kv_b_proj
            bytes += hq * vv * H * 2;                    // o_proj
            bytes += (ql + kl) * 4;                      // latent RMSNorms (fp32)
            m.sparse_attention_bytes += bytes;

            uint64_t idx = 0;
            idx += (uint64_t)c.index_heads * c.index_head_dim * (uint64_t)c.q_lora_rank * 2; // wq_b after the shared q latent
            idx += (uint64_t)c.index_head_dim * H * 2;                  // wk
            idx += (uint64_t)c.index_heads * H * 2;                     // weights_proj
            idx += 2 * (uint64_t)c.index_head_dim * 2;                  // k_norm weight+bias
            idx += (uint64_t)c.index_kpool * c.index_head_dim * 2;          // kpool additive positional embedding
            idx += (uint64_t)c.index_head_dim * H * 2;                      // kpool compression gate
            m.indexer_bytes += idx;
        }
        if (c.is_dense_mlp(l)) {
            m.dense_mlp_bytes += 3 * di * H * 2;
        } else {
            m.shared_expert_bytes += 3 * mi * H * 2;
            m.routed_expert_bytes += (uint64_t)c.routed_experts * 3 * mi * H * 2;
            m.router_bytes += (uint64_t)c.routed_experts * H * 4 + (uint64_t)c.routed_experts * 4;
        }
        // input/post-attention RMSNorm + both mHC tensors. mHC fn is bf16-sized in this
        // estimate; base/scale are fp32. The checkpoint stores some of these tensors in
        // fp32, which is why the census remains authoritative for exact bytes.
        const uint64_t hc_rows = (uint64_t)(2 + c.hc_mult) * c.hc_mult;
        m.hyper_connection_bytes += 2 * hc_rows * ((uint64_t)c.hc_mult * H) * 2 + 2 * hc_rows * 4 + 2 * 3 * 4;
        m.norm_bytes += 2 * H * 4;
    }
    m.norm_bytes += H * 4;
    m.total_bytes = m.embedding_bytes + m.dense_attention_bytes + m.sparse_attention_bytes + m.dense_mlp_bytes +
                    m.shared_expert_bytes + m.routed_expert_bytes + m.router_bytes + m.hyper_connection_bytes +
                    m.norm_bytes + m.indexer_bytes + m.lm_head_bytes;
    return m;
}

} // namespace xe2
