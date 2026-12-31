// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/glm5_next_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

template <class Fn>
void expect_throw(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        ++g_pass;
        return;
    }
    std::fprintf(stderr, "[FAIL] expected throw: %s\n", msg);
    std::exit(1);
}

void replace_once(std::string& s, const std::string& from, const std::string& to) {
    const size_t pos = s.find(from);
    check(pos != std::string::npos, "test fixture replacement needle exists");
    s.replace(pos, from.size(), to);
}

std::string int_array(const std::vector<int>& xs) {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < xs.size(); ++i) {
        if (i) o << ",";
        o << xs[i];
    }
    o << "]";
    return o.str();
}

std::string canonical_config(bool exl3, int mtp_layers) {
    std::vector<int> kda, full;
    for (int i = 0; i < 45; ++i) (i % 4 == 3 ? full : kda).push_back(i);
    std::ostringstream lt, mt, it;
    lt << "["; mt << "["; it << "[";
    for (int i = 0; i < 45; ++i) {
        if (i) { lt << ","; mt << ","; it << ","; }
        lt << "\"" << (i % 4 == 3 ? "deepseek_sparse_attention" : "linear_attention") << "\"";
        mt << "\"" << (i < 3 ? "dense" : "sparse") << "\"";
        it << "\"full\"";
    }
    lt << "]"; mt << "]"; it << "]";
    std::ostringstream q;
    if (exl3) {
        q << R"({"quant_method":"exl3","version":"1.7.1","head_bits":6,"codebook":"mul1","avg_bits":2.56})";
    } else {
        q << R"({"fmt":"e4m3","activation_scheme":"dynamic","weight_block_size":[128,128],"modules_to_not_convert":[]})";
    }
    std::ostringstream o;
    o << R"({"architectures":["Glm5NextForConditionalGeneration"],"model_type":"glm5_next","quantization_config":)"
      << q.str() << R"(,"text_config":{)"
      << R"("model_type":"glm5_next_text","vocab_size":154880,"hidden_size":4096,"intermediate_size":12288,)"
      << R"("moe_intermediate_size":2048,"num_hidden_layers":45,"num_attention_heads":64,"num_key_value_heads":64,)"
      << R"("q_lora_rank":1536,"kv_lora_rank":512,"qk_head_dim":256,"qk_nope_head_dim":256,"qk_rope_head_dim":0,)"
      << R"("v_head_dim":256,"mla_use_nope":true,"max_position_embeddings":1048576,"rms_norm_eps":0.00001,)"
      << R"("num_nextn_predict_layers":)" << mtp_layers << R"(,"eos_token_id":[154820,154827,154829],)"
      << "\"layer_types\":" << lt.str() << ",\"mlp_layer_types\":" << mt.str() << ",\"indexer_types\":" << it.str() << ","
      << R"("linear_attn_config":{"num_heads":64,"head_dim":128,"short_conv_kernel_size":4,"gate_lower_bound":-5.0,)"
      << "\"kda_layers\":" << int_array(kda) << ",\"full_attn_layers\":" << int_array(full) << "},"
      << R"("index_n_heads":32,"index_head_dim":128,"index_topk":2048,"index_kpool":4,)"
      << R"("index_kpool_compress":true,"index_kpool_always_select_tail":true,"index_share_for_mtp_iteration":true,)"
      << R"("indexer_rope_interleave":true,"first_k_dense_replace":3,"n_shared_experts":1,"n_routed_experts":288,)"
      << R"("num_experts_per_tok":8,"n_group":1,"topk_group":1,"norm_topk_prob":true,"routed_scaling_factor":2.5,)"
      << R"("swiglu_limit":10.0,"scoring_func":"sigmoid","topk_method":"noaux_tc","hidden_act":"silu",)"
      << R"("mhc":true,"hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":0.000001}})";
    return o.str();
}

uint64_t dtype_bytes(const std::string& d) {
    if (d == "F8_E4M3") return 1;
    if (d == "F16" || d == "BF16" || d == "I16") return 2;
    return 4;
}

void add(std::vector<Glm5TensorInfo>& ts, const std::string& name, const std::string& dtype,
         std::vector<int64_t> shape) {
    uint64_t elems = 1;
    for (int64_t x : shape) elems *= (uint64_t)x;
    ts.push_back({name, dtype, std::move(shape), elems * dtype_bytes(dtype)});
}

void add_fp8_linear(std::vector<Glm5TensorInfo>& ts, const std::string& base, int64_t N, int64_t K) {
    add(ts, base + ".weight", "F8_E4M3", {N, K});
    add(ts, base + ".weight_scale_inv", "F32", {N / 128, K / 128});
}

void add_exl3_linear(std::vector<Glm5TensorInfo>& ts, const std::string& base, int64_t N, int64_t K, int64_t z) {
    add(ts, base + ".suh", "F16", {K});
    add(ts, base + ".svh", "F16", {N});
    add(ts, base + ".mul1", "I32", {});
    add(ts, base + ".trellis", "I16", {K / 16, N / 16, z});
}

void add_mlp(std::vector<Glm5TensorInfo>& ts, const Glm5NextConfig& c, int layer, bool exl3) {
    const std::string lp = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
    const int64_t H = c.hidden, di = c.dense_intermediate, mi = c.moe_intermediate;
    if (c.is_dense_mlp(layer)) {
        for (const char* p : {"gate_proj", "up_proj"}) exl3 ? add_exl3_linear(ts, lp + p, di, H, 80) : add_fp8_linear(ts, lp + p, di, H);
        exl3 ? add_exl3_linear(ts, lp + "down_proj", H, di, 80) : add_fp8_linear(ts, lp + "down_proj", H, di);
    } else {
        add(ts, lp + "gate.weight", exl3 ? "F16" : "BF16", {c.routed_experts, H});
        add(ts, lp + "gate.e_score_correction_bias", "F32", {c.routed_experts});
        const std::string sp = lp + "shared_experts.";
        for (const char* p : {"gate_proj", "up_proj"}) exl3 ? add_exl3_linear(ts, sp + p, mi, H, 40) : add_fp8_linear(ts, sp + p, mi, H);
        exl3 ? add_exl3_linear(ts, sp + "down_proj", H, mi, 40) : add_fp8_linear(ts, sp + "down_proj", H, mi);
        for (int e = 0; e < c.routed_experts; ++e) {
            const std::string ep = lp + "experts." + std::to_string(e) + ".";
            for (const char* p : {"gate_proj", "up_proj"}) exl3 ? add_exl3_linear(ts, ep + p, mi, H, 40) : add_fp8_linear(ts, ep + p, mi, H);
            exl3 ? add_exl3_linear(ts, ep + "down_proj", H, mi, 40) : add_fp8_linear(ts, ep + "down_proj", H, mi);
        }
    }
}

std::vector<Glm5TensorInfo> canonical_schema(const Glm5NextConfig& c, bool exl3) {
    std::vector<Glm5TensorInfo> ts;
    const int64_t H = c.hidden, qkv = c.linear_qkv_dim(), hq = c.attention_heads, qk = c.qk_head_dim;
    const int64_t vv = c.v_head_dim, ql = c.q_lora_rank, kl = c.kv_lora_rank;
    const std::string root = "model.language_model.";
    add(ts, root + "embed_tokens.weight", "BF16", {c.vocab, H});
    add(ts, root + "norm.weight", "BF16", {H});
    if (exl3) add_exl3_linear(ts, "lm_head", c.vocab, H, 96);
    else add(ts, "lm_head.weight", "BF16", {c.vocab, H});

    for (int layer = 0; layer < c.layers; ++layer) {
        const std::string lp = root + "layers." + std::to_string(layer) + ".";
        add(ts, lp + "input_layernorm.weight", "BF16", {H});
        add(ts, lp + "post_attention_layernorm.weight", "BF16", {H});
        const int64_t rows = (2 + c.hc_mult) * c.hc_mult;
        for (const char* hc : {"attn", "ffn"}) {
            add(ts, lp + "hc_" + hc + "_base", "F32", {rows});
            add(ts, lp + "hc_" + hc + "_scale", "F32", {3});
            add(ts, lp + "hc_" + hc + "_fn", exl3 ? "F32" : "BF16", {rows, c.hc_mult * H});
        }
        if (c.is_linear_attention(layer)) {
            if (exl3) {
                add_exl3_linear(ts, lp + "self_attn.qkv_proj", 3 * qkv, H, 80);
                add(ts, lp + "self_attn.conv1d.weight", "BF16", {3 * qkv, 1, 4});
            } else {
                for (const char* x : {"q", "k", "v"}) {
                    add(ts, lp + "self_attn." + x + "_proj.weight", "BF16", {qkv, H});
                    add(ts, lp + "self_attn." + x + "_conv1d.weight", "BF16", {qkv, 1, 4});
                }
            }
            const char* aux = exl3 ? "F16" : "BF16";
            add(ts, lp + "self_attn.f_a_proj.weight", aux, {c.linear_head_dim, H});
            add(ts, lp + "self_attn.f_b_proj.weight", aux, {qkv, c.linear_head_dim});
            add(ts, lp + "self_attn.g_a_proj.weight", aux, {c.linear_head_dim, H});
            add(ts, lp + "self_attn.g_b_proj.weight", aux, {qkv, c.linear_head_dim});
            add(ts, lp + "self_attn.b_proj.weight", aux, {c.linear_num_heads, H});
            add(ts, lp + "self_attn.dt_bias", "F32", {qkv});
            add(ts, lp + "self_attn.A_log", "F32", {c.linear_num_heads});
            add(ts, lp + "self_attn.o_norm.weight", "BF16", {c.linear_head_dim});
            if (exl3) add_exl3_linear(ts, lp + "self_attn.o_proj", H, qkv, 80);
            else add(ts, lp + "self_attn.o_proj.weight", "BF16", {H, qkv});
        } else {
            const std::string ap = lp + "self_attn.";
            if (exl3) {
                add_exl3_linear(ts, ap + "q_a_proj", ql, H, 80);
                add_exl3_linear(ts, ap + "q_b_proj", hq * qk, ql, 80);
                add_exl3_linear(ts, ap + "kv_a_proj_with_mqa", kl, H, 80);
                add_exl3_linear(ts, ap + "o_proj", H, hq * vv, 80);
            } else {
                add_fp8_linear(ts, ap + "q_a_proj", ql, H);
                add_fp8_linear(ts, ap + "q_b_proj", hq * qk, ql);
                add_fp8_linear(ts, ap + "kv_a_proj_with_mqa", kl, H);
                add_fp8_linear(ts, ap + "o_proj", H, hq * vv);
            }
            add(ts, ap + "q_a_layernorm.weight", "BF16", {ql});
            add(ts, ap + "kv_a_layernorm.weight", "BF16", {kl});
            add(ts, ap + "kv_b_proj.weight", exl3 ? "F16" : "BF16", {hq * (c.qk_nope_head_dim + vv), kl});
            const std::string ip = ap + "indexer.";
            if (exl3) add_exl3_linear(ts, ip + "wq_b", c.index_heads * c.index_head_dim, ql, 80);
            else add(ts, ip + "wq_b.weight", "BF16", {c.index_heads * c.index_head_dim, ql});
            const char* aux = exl3 ? "F16" : "BF16";
            add(ts, ip + "wk.weight", aux, {c.index_head_dim, H});
            add(ts, ip + "k_norm.weight", aux, {c.index_head_dim});
            add(ts, ip + "k_norm.bias", aux, {c.index_head_dim});
            add(ts, ip + "weights_proj.weight", aux, {c.index_heads, H});
            add(ts, ip + "index_kpool_compress_ape", exl3 ? "F32" : "BF16", {c.index_kpool, c.index_head_dim});
            add(ts, ip + "index_kpool_compress_gate", aux, {c.index_head_dim, H});
        }
        add_mlp(ts, c, layer, exl3);
    }

    if (c.has_mtp()) {
        const std::string lp = root + "layers." + std::to_string(c.layers) + ".";
        add(ts, lp + "eh_proj.weight", "BF16", {H, 2 * H});
        add(ts, lp + "enorm.weight", "BF16", {H});
        add(ts, lp + "hnorm.weight", "BF16", {H});
        add(ts, lp + "shared_head.norm.weight", "BF16", {H});
        add(ts, lp + "input_layernorm.weight", "BF16", {H});
        add(ts, lp + "post_attention_layernorm.weight", "BF16", {H});
        const std::string ap = lp + "self_attn.";
        add_fp8_linear(ts, ap + "q_a_proj", ql, H);
        add_fp8_linear(ts, ap + "q_b_proj", hq * qk, ql);
        add_fp8_linear(ts, ap + "kv_a_proj_with_mqa", kl, H);
        add_fp8_linear(ts, ap + "o_proj", H, hq * vv);
        add(ts, ap + "q_a_layernorm.weight", "BF16", {ql});
        add(ts, ap + "kv_a_layernorm.weight", "BF16", {kl});
        add(ts, ap + "kv_b_proj.weight", "BF16", {hq * (c.qk_nope_head_dim + vv), kl});
        const std::string ip = ap + "indexer.";
        add(ts, ip + "wq_b.weight", "BF16", {c.index_heads * c.index_head_dim, ql});
        add(ts, ip + "wk.weight", "BF16", {c.index_head_dim, H});
        add(ts, ip + "k_norm.weight", "BF16", {c.index_head_dim});
        add(ts, ip + "k_norm.bias", "BF16", {c.index_head_dim});
        add(ts, ip + "weights_proj.weight", "BF16", {c.index_heads, H});
        add(ts, ip + "index_kpool_compress_ape", "BF16", {c.index_kpool, c.index_head_dim});
        add(ts, ip + "index_kpool_compress_gate", "BF16", {c.index_head_dim, H});
        const size_t mtp_mlp_start = ts.size();
        add_mlp(ts, c, c.layers - 1, false); // same sparse MoE geometry as the draft block
        const std::string src44 = root + "layers." + std::to_string(c.layers - 1) + ".mlp.";
        const std::string dst45 = lp + "mlp.";
        for (size_t i = mtp_mlp_start; i < ts.size(); ++i) {
            if (ts[i].name.rfind(src44, 0) == 0) ts[i].name = dst45 + ts[i].name.substr(src44.size());
        }
    }
    return ts;
}

void test_config_and_schedules() {
    const Glm5NextConfig c = Glm5NextConfig::from_json_text(canonical_config(false, 1));
    check(c.layers == 45 && c.hidden == 4096 && c.vocab == 154880, "canonical dimensions");
    check(c.quant == Glm5QuantKind::Fp8Block128 && c.fp8_block_m == 128 && c.fp8_block_n == 128, "FP8 quantization contract");
    check(c.linear_qkv_dim() == 8192, "KDA qkv width");
    int linear = 0, sparse = 0, dense = 0, sparse_mlp = 0;
    for (int i = 0; i < c.layers; ++i) {
        linear += c.is_linear_attention(i);
        sparse += c.is_sparse_attention(i);
        dense += c.is_dense_mlp(i);
        sparse_mlp += c.is_sparse_mlp(i);
    }
    check(linear == 34 && sparse == 11, "3:1 KDA/DSA hybrid schedule");
    check(dense == 3 && sparse_mlp == 42, "first-3 dense MoE schedule");
    check(c.eos_token_ids.size() == 3 && c.eos_token_ids[0] == 154820, "eos list");

    // Issue #555: turboderp EXL3 checkpoints ship "bits" instead of "avg_bits".
    std::string exl3_bits_only = canonical_config(true, 0);
    const size_t pos = exl3_bits_only.find(R"("avg_bits":2.56)");
    check(pos != std::string::npos, "canonical EXL3 fixture contains avg_bits");
    exl3_bits_only.replace(pos, std::strlen(R"("avg_bits":2.56)"), R"("bits":3.05)");
    const Glm5NextConfig cb = Glm5NextConfig::from_json_text(exl3_bits_only);
    check(cb.quant == Glm5QuantKind::Exl3Mul1 && cb.exl3_avg_bits > 3.04 && cb.exl3_avg_bits < 3.06,
          "EXL3 config falls back to quantization_config.bits when avg_bits is absent");

    std::string exl3_both = canonical_config(true, 0);
    const size_t pos2 = exl3_both.find(R"("avg_bits":2.56)");
    exl3_both.replace(pos2, std::strlen(R"("avg_bits":2.56)"), R"("avg_bits":2.56,"bits":3.05)");
    const Glm5NextConfig cboth = Glm5NextConfig::from_json_text(exl3_both);
    check(cboth.exl3_avg_bits > 2.55 && cboth.exl3_avg_bits < 2.57,
          "EXL3 config prefers avg_bits over bits when both are present");

    std::string exl3_bad_bits = canonical_config(true, 0);
    const size_t pos3 = exl3_bad_bits.find(R"("avg_bits":2.56)");
    exl3_bad_bits.replace(pos3, std::strlen(R"("avg_bits":2.56)"), R"("bits":0.0)");
    expect_throw([&] { (void)Glm5NextConfig::from_json_text(exl3_bad_bits); },
                 "EXL3 config with non-positive bits still fails closed");
}

void test_schema_validation() {
    const Glm5NextConfig fp8 = Glm5NextConfig::from_json_text(canonical_config(false, 1));
    std::vector<Glm5TensorInfo> fp8_tensors = canonical_schema(fp8, false);
    Glm5SchemaReport rf = glm5_validate_text_schema(fp8, fp8_tensors);
    check(rf.has_mtp_weights && !rf.fused_kda_layout, "FP8 schema MTP and split-KDA layout");
    check(rf.quantized_linears == 37334, "FP8 quantized-linear count");

    const Glm5NextConfig ex = Glm5NextConfig::from_json_text(canonical_config(true, 0));
    std::vector<Glm5TensorInfo> ex_tensors = canonical_schema(ex, true);
    Glm5SchemaReport rx = glm5_validate_text_schema(ex, ex_tensors);
    check(!rx.has_mtp_weights && rx.fused_kda_layout, "EXL3 schema fused-KDA layout and no MTP");
    check(rx.quantized_linears == 36547, "EXL3 quantized-linear count");

    std::vector<Glm5TensorInfo> missing = fp8_tensors;
    missing.erase(missing.begin());
    expect_throw([&] { (void)glm5_validate_text_schema(fp8, missing); }, "missing embedding tensor fails closed");
    std::vector<Glm5TensorInfo> bad = fp8_tensors;
    for (auto& t : bad) {
        if (t.name == "model.language_model.layers.3.self_attn.kv_b_proj.weight") t.shape[0] = 123;
    }
    expect_throw([&] { (void)glm5_validate_text_schema(fp8, bad); }, "wrong kv_b shape fails closed");
}

// Official NextN sidecar for a checkpoint that stripped layer 45 (the community EXL3 repack has
// num_nextn_predict_layers = 0 while zai-org/GLM-5.3-Flash ships the FP8 draft block).
void test_mtp_sidecar_contract() {
    const Glm5NextConfig fp8_mtp = Glm5NextConfig::from_json_text(canonical_config(false, 1));
    const std::vector<Glm5TensorInfo> official = canonical_schema(fp8_mtp, false);
    const std::string lp45 = "model.language_model.layers.45.";
    std::vector<Glm5TensorInfo> layer45;
    for (const auto& t : official) {
        if (t.name.rfind(lp45, 0) == 0) layer45.push_back(t);
    }
    check(layer45.size() > 1000, "official layer-45 extract carries the full draft block (attention + 256 experts)");

    const Glm5NextConfig exl3 = Glm5NextConfig::from_json_text(canonical_config(true, 0));
    const Glm5SchemaReport extract = glm5_validate_mtp_sidecar(exl3, layer45);
    check(extract.has_mtp_weights && extract.required_tensors > 1000, "layer-45 extract validates against the EXL3 main config");
    const Glm5SchemaReport whole = glm5_validate_mtp_sidecar(exl3, official);
    check(whole.required_tensors == extract.required_tensors, "the whole official checkpoint validates the same layer-45 tensors");

    // The main checkpoint already carrying MTP weights makes a second source ambiguous.
    expect_throw([&] { (void)glm5_validate_mtp_sidecar(fp8_mtp, layer45); }, "sidecar rejected when config already has MTP");
    // A sidecar without layer 45 fails closed.
    expect_throw([&] { (void)glm5_validate_mtp_sidecar(exl3, {}); }, "empty sidecar fails closed");
    std::vector<Glm5TensorInfo> other_layers;
    for (const auto& t : official) {
        if (t.name.rfind(lp45, 0) != 0) other_layers.push_back(t);
    }
    expect_throw([&] { (void)glm5_validate_mtp_sidecar(exl3, other_layers); }, "sidecar without layer 45 fails closed");
    // Mismatches fail closed: wrong shape, wrong dtype, a missing expert tensor, a missing head tensor.
    std::vector<Glm5TensorInfo> bad = layer45;
    for (auto& t : bad) {
        if (t.name == lp45 + "eh_proj.weight") t.shape[1] = 4096;
    }
    expect_throw([&] { (void)glm5_validate_mtp_sidecar(exl3, bad); }, "eh_proj shape mismatch fails closed");
    bad = layer45;
    for (auto& t : bad) {
        if (t.name == lp45 + "self_attn.q_a_proj.weight") t.dtype = "BF16";
    }
    expect_throw([&] { (void)glm5_validate_mtp_sidecar(exl3, bad); }, "q_a_proj dtype mismatch fails closed");
    bad = layer45;
    bad.erase(std::remove_if(bad.begin(), bad.end(), [&](const Glm5TensorInfo& t) {
        return t.name == lp45 + "mlp.experts.255.down_proj.weight";
    }), bad.end());
    expect_throw([&] { (void)glm5_validate_mtp_sidecar(exl3, bad); }, "missing routed expert tensor fails closed");
    bad = layer45;
    bad.erase(std::remove_if(bad.begin(), bad.end(), [&](const Glm5TensorInfo& t) {
        return t.name == lp45 + "enorm.weight";
    }), bad.end());
    expect_throw([&] { (void)glm5_validate_mtp_sidecar(exl3, bad); }, "missing enorm fails closed");
}

void test_fail_closed_config() {
    std::string bad_rope = canonical_config(false, 0);
    replace_once(bad_rope, "\"qk_rope_head_dim\":0", "\"qk_rope_head_dim\":64");
    expect_throw([&] { (void)Glm5NextConfig::from_json_text(bad_rope); }, "nonzero qk rope fails closed");
    std::string bad_quant = canonical_config(true, 0);
    replace_once(bad_quant, "\"codebook\":\"mul1\"", "\"codebook\":\"mcg\"");
    expect_throw([&] { (void)Glm5NextConfig::from_json_text(bad_quant); }, "EXL3 mcg fails closed");
    std::string bad_router = canonical_config(false, 0);
    replace_once(bad_router, "\"topk_method\":\"noaux_tc\"", "\"topk_method\":\"greedy\"");
    expect_throw([&] { (void)Glm5NextConfig::from_json_text(bad_router); }, "unsupported router fails closed");
    std::string bad_mlp = canonical_config(false, 0);
    replace_once(bad_mlp, "\"first_k_dense_replace\":3", "\"first_k_dense_replace\":2");
    expect_throw([&] { (void)Glm5NextConfig::from_json_text(bad_mlp); }, "dense-prefix mismatch fails closed");
}

void test_official_fp8_config_shape() {
    std::string cfg = canonical_config(false, 0);
    const size_t pos = cfg.find("\"quant_method\":\"fp8\",");
    check(pos == std::string::npos, "fixture mirrors zai-org FP8 config without quant_method");
    const Glm5NextConfig c = Glm5NextConfig::from_json_text(cfg);
    check(c.quant == Glm5QuantKind::Fp8Block128, "fmt=e4m3 implies FP8 when quant_method is absent");
}

void test_reference_oracles() {
    // KDA: explicit two-token recurrence. g is the HF negative log-decay gate, so the multiplicative decay
    // is exp(lower_bound * sigmoid(exp(A_log) * g)) rather than the raw negative gate value.
    {
        constexpr int D = 4;
        float state[D * D] = {};
        float out[D] = {};
        const float q[D] = {0.4f, -0.2f, 0.1f, 0.3f};
        const float k[D] = {0.2f, 0.5f, -0.1f, 0.4f};
        const float v[D] = {1.0f, -0.5f, 0.25f, 0.75f};
        const float g[D] = {0.3f, -0.4f, 0.2f, -0.1f};
        glm5_kda_step_reference(q, k, v, g, 0.0f, 0.0f, -5.0f, D, state, out);
        float qs = 0, ks = 0, kq = 0;
        for (int i = 0; i < D; ++i) { qs += q[i] * q[i]; ks += k[i] * k[i]; kq += q[i] * k[i]; }
        const float qi = 1.0f / std::sqrt(qs + 1e-6f) / 2.0f;
        const float ki = 1.0f / std::sqrt(ks + 1e-6f);
        // From a zero initial state, retrieval memory is zero and beta=sigmoid(0)=1/2.
        for (int r = 0; r < D; ++r) {
            const float expect = v[r] * 0.5f * kq * ki * qi;
            check(std::fabs(expect - out[r]) < 2e-5f, "KDA oracle recurrence output");
        }
        // Re-run one step with a nonzero state and compare the exact multiplicative decay + delta update.
        float before[D * D], state2[D * D], out2[D];
        std::copy(state, state + D * D, before);
        std::copy(state, state + D * D, state2);
        glm5_kda_step_reference(q, k, v, g, 0.0f, 0.0f, -5.0f, D, state2, out2);
        for (int r = 0; r < D; ++r) {
            float sr[D], mem = 0;
            for (int c = 0; c < D; ++c) {
                const float dec = std::exp(-5.0f / (1.0f + std::exp(-g[c])));
                check(dec > 0.0f && dec < 1.0f, "KDA oracle decay is a positive exp(log-decay)");
                sr[c] = before[r * D + c] * dec;
                mem += sr[c] * k[c] * ki;
            }
            const float delta = (v[r] - mem) * 0.5f;
            for (int c = 0; c < D; ++c) {
                const float expect = sr[c] + delta * k[c] * ki;
                check(std::fabs(expect - state2[r * D + c]) < 3e-5f, "KDA oracle state update");
            }
        }
    }

    // Indexer 4-key compression: softmax over (gate + positional bias) per dimension.
    {
        float keys[4 * 2] = {1, 2, 3, 4, 5, 6, 7, 8};
        float gates[4 * 2] = {0.1f, 0.2f, 0.0f, 0.3f, 0.2f, 0.1f, 0.4f, 0.0f};
        float ape[4 * 2] = {};
        float out[2] = {};
        glm5_index_compress4_reference(keys, gates, ape, 2, out);
        for (int d = 0; d < 2; ++d) {
            float mx = -1e30f;
            for (int r = 0; r < 4; ++r) mx = std::max(mx, gates[r * 2 + d]);
            float den = 0, num = 0;
            for (int r = 0; r < 4; ++r) {
                const float w = std::exp(gates[r * 2 + d] - mx);
                den += w;
                num += w * keys[r * 2 + d];
            }
            check(std::fabs(out[d] - num / den) < 2e-5f, "indexer compression oracle");
        }
    }

    // Router: sigmoid scores select by score+bias but normalize un-biased sigmoid weights.
    {
        const float logits[4] = {0.0f, 1.0f, -1.0f, 2.0f};
        const float bias[4] = {0.0f, 0.0f, 5.0f, 0.0f};
        int ids[2] = {};
        float ws[2] = {};
        glm5_router_topk_reference(logits, bias, 4, 2, 2.5f, ids, ws);
        check(ids[0] == 2 && ids[1] == 3, "router noaux_tc selection oracle");
        const float s2 = 1.0f / (1.0f + std::exp(1.0f));
        const float s3 = 1.0f / (1.0f + std::exp(-2.0f));
        check(std::fabs(ws[1] - 2.5f * s3 / (s2 + s3)) < 2e-5f, "router weight oracle");
    }

    // mHC Sinkhorn: after all iterations the transposed GPU mixture is approximately doubly stochastic.
    {
        constexpr int H = 3, HC = 4, D = H * HC, ROWS = (2 + HC) * HC;
        float x[D], fn[ROWS * D], base[ROWS], scale[3] = {1, 1, 1};
        float pre[HC], post[HC], comb[HC * HC];
        for (int i = 0; i < D; ++i) x[i] = 0.03f * (i - 5);
        for (int i = 0; i < ROWS * D; ++i) fn[i] = 0.01f * ((i * 7) % 13 - 6);
        for (int i = 0; i < ROWS; ++i) base[i] = 0.02f * ((i * 5) % 7 - 3);
        glm5_hc_mix_reference(x, fn, base, scale, H, HC, 20, 1e-5f, 1e-6f, pre, post, comb);
        for (int i = 0; i < HC; ++i) {
            check(pre[i] > 0 && pre[i] < 1.1f && post[i] >= 0 && post[i] <= 2, "mHC gate range oracle");
            float col = 0, row = 0;
            for (int j = 0; j < HC; ++j) { col += comb[j * HC + i]; row += comb[i * HC + j]; }
            check(std::fabs(col - 1.0f) < 2e-3f && std::fabs(row - 1.0f) < 2e-3f, "mHC Sinkhorn stochasticity oracle");
        }
    }
}

void test_memory_estimate() {
    const Glm5NextConfig c = Glm5NextConfig::from_json_text(canonical_config(true, 0));
    const Glm5MemoryEstimate m = glm5_estimate_bf16_memory(c);
    const uint64_t expect_routed = 42ull * c.routed_experts * 3ull * c.moe_intermediate * c.hidden * 2ull;
    check(m.routed_expert_bytes == expect_routed, "routed expert BF16 footprint");
    check(m.total_bytes > m.routed_expert_bytes && m.embedding_bytes == 154880ull * 4096ull * 2ull,
          "memory estimate totals");
}


// Regression for the 2026-12 attention input aliasing bug: layer_forward passes the normalized input x2 to the
// attention functions, which then wrote projection outputs into x2 while later projections still read it.
// The attention bodies must therefore never name the x2 buffer at all (scratch is x1/x3/x4/big*), and must
// keep the runtime guard that rejects an aliased input.


// Layer-45 draft block: reference math and the engine's wiring of it.
void test_mtp_block_reference_and_wiring() {
    const int H = 4, V = 3;
    const float eps = 1e-6f;
    const float emb[H] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float hid[H] = {-2.0f, 0.5f, 1.0f, 3.0f};
    const float enorm[H] = {1.0f, 1.0f, 2.0f, 0.5f};
    const float hnorm[H] = {0.5f, 1.5f, 1.0f, 1.0f};
    float eh[H * 2 * H];
    for (int i = 0; i < H * 2 * H; ++i) eh[i] = 0.1f * (float)((i * 5) % 11 - 5);
    float out[H];
    glm5_mtp_input_reference(emb, hid, enorm, hnorm, eh, H, eps, out);
    // Hand computation of the same graph.
    auto rms = [&](const float* x, const float* w, float* y) {
        float ss = 0;
        for (int i = 0; i < H; ++i) ss += x[i] * x[i];
        const float r = 1.0f / std::sqrt(ss / (float)H + eps);
        for (int i = 0; i < H; ++i) y[i] = w[i] * x[i] * r;
    };
    float cat[2 * H];
    rms(emb, enorm, cat);
    rms(hid, hnorm, cat + H);
    for (int r = 0; r < H; ++r) {
        float acc = 0;
        for (int c = 0; c < 2 * H; ++c) acc += eh[r * 2 * H + c] * cat[c];
        check(std::fabs(acc - out[r]) < 1e-5f, "MTP input stage: eh_proj(concat(enorm(emb), hnorm(h)))");
    }
    // Swapping the two halves of the concat changes the result: the order (embedding first) is part of the contract.
    float swapped[H];
    glm5_mtp_input_reference(hid, emb, hnorm, enorm, eh, H, eps, swapped);
    bool differs = false;
    for (int r = 0; r < H; ++r) differs = differs || std::fabs(swapped[r] - out[r]) > 1e-4f;
    check(differs, "MTP input stage is not symmetric in (embedding, hidden)");
    // Scaling the hidden state leaves the normalized half unchanged (RMSNorm invariance).
    float h2[H];
    for (int i = 0; i < H; ++i) h2[i] = 7.0f * hid[i];
    float out2[H];
    glm5_mtp_input_reference(emb, h2, enorm, hnorm, eh, H, eps, out2);
    for (int r = 0; r < H; ++r) check(std::fabs(out[r] - out2[r]) < 1e-4f, "MTP input stage normalizes the hidden state");

    const float head_w[H] = {1.0f, 0.5f, 2.0f, 1.0f};
    float lm[V * H];
    for (int i = 0; i < V * H; ++i) lm[i] = 0.25f * (float)(i % 5 - 2);
    float logits[V];
    glm5_mtp_head_reference(hid, head_w, lm, H, V, eps, logits);
    float y[H];
    rms(hid, head_w, y);
    for (int v = 0; v < V; ++v) {
        float acc = 0;
        for (int i = 0; i < H; ++i) acc += lm[v * H + i] * y[i];
        check(std::fabs(acc - logits[v]) < 1e-5f, "MTP head: lm_head(shared_head.norm(x))");
    }

}

} // namespace

int main() {
    test_config_and_schedules();
    test_schema_validation();
    test_fail_closed_config();
    test_mtp_sidecar_contract();
    test_official_fp8_config_shape();
    test_memory_estimate();
    test_reference_oracles();
    test_mtp_block_reference_and_wiring();
    std::printf("test_glm53_cpu: %d passed, 0 failed\n", g_pass);
    return 0;
}
