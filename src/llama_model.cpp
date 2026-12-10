// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "llama_model.hpp"
#include "loader_common.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <stdexcept>

namespace xe2 {

namespace {

struct StagingBuf {
    L0Runtime& l0;
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    StagingBuf(L0Runtime& l0_, size_t init_cap) : l0(l0_), cap(init_cap) {
        ptr = static_cast<uint8_t*>(l0.alloc_host(cap, 64));
    }
    void ensure(size_t need) {
        if (need <= cap) return;
        ptr = static_cast<uint8_t*>(l0.alloc_host(need, 64));
        cap = need;
    }
};

void* upload_raw(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                 const char* expected_dtype, size_t expected_elems) {
    const auto& tv = st.get(name);
    if (expected_dtype && tv.dtype != expected_dtype) {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name +
                                 ": expected " + expected_dtype + ", got " + tv.dtype);
    }
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name +
                                 ": expected " + std::to_string(expected_elems) +
                                 ", got " + std::to_string(elems));
    }
    void* dev = l0.alloc_device(tv.nbytes, 64);
    l0.h2d(dev, tv.data, tv.nbytes);
    return dev;
}

LlamaPackedLinear load_fused_linear(L0Runtime& l0, const SafetensorsStore& st, StagingBuf& stage,
                                    const std::vector<std::string>& prefixes, int had_block,
                                    int expected_K, int expected_N) {
    int K = 0, N_tot = 0;
    bool any_bc = false;
    struct Part {
        const TensorView* q;
        const TensorView* u;
        const TensorView* d;
        const TensorView* bc;
        int N;
    };
    std::vector<Part> parts;
    for (const auto& pfx : prefixes) {
        const auto& q = st.get(pfx + ".q_pack");
        const auto& u = st.get(pfx + ".u_pack");
        const auto& d = st.get(pfx + ".d_row");
        if (q.dtype != "I32" || q.shape.size() != 2 || q.shape[0] <= 0 || q.shape[1] <= 0) {
            throw std::runtime_error("Fail-closed invalid q_pack format for " + pfx);
        }
        int pk = (int)q.shape[0] * 8;
        int pn = (int)q.shape[1];
        if (pk % had_block != 0) {
            throw std::runtime_error("Fail-closed K not divisible by had_block for " + pfx);
        }
        check_tensor(q, pfx + ".q_pack", "I32", {pk / 8, pn});
        check_tensor(u, pfx + ".u_pack", "I16", {pk / 64, pn});
        check_tensor(d, pfx + ".d_row",  "F32", {pn});
        const TensorView* bc = nullptr;
        if (st.has(pfx + ".bias_corr")) {
            bc = &st.get(pfx + ".bias_corr");
            check_tensor(*bc, pfx + ".bias_corr", "F32", {pn});
            any_bc = true;
        }
        if (K == 0) K = pk;
        else if (K != pk) throw std::runtime_error("K mismatch in fused linear " + pfx);
        N_tot += pn;
        parts.push_back({&q, &u, &d, bc, pn});
    }
    if (K != expected_K || N_tot != expected_N) {
        throw std::runtime_error("Fail-closed (K,N) mismatch in " + prefixes[0] +
                                 ": expected (" + std::to_string(expected_K) + "," + std::to_string(expected_N) +
                                 "), got (" + std::to_string(K) + "," + std::to_string(N_tot) + ")");
    }

    int q_rows = K / 8;
    int u_rows = K / 64;
    size_t q_bytes = (size_t)q_rows * N_tot * sizeof(int32_t);
    size_t u_bytes = (size_t)u_rows * N_tot * sizeof(int16_t);
    size_t d_bytes = (size_t)N_tot * sizeof(float);

    LlamaPackedLinear out;
    out.K = K;
    out.N = N_tot;
    out.had_block = had_block;
    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);
    if (any_bc) out.bias_corr = l0.alloc_device(d_bytes, 64);

    if (parts.size() == 1) {
        l0.h2d(out.q_pack, parts[0].q->data, q_bytes);
        l0.h2d(out.u_pack, parts[0].u->data, u_bytes);
        l0.h2d(out.d_row,  parts[0].d->data, d_bytes);
        if (any_bc) l0.h2d(out.bias_corr, parts[0].bc->data, d_bytes);
        return out;
    }

    size_t stage_bytes = q_bytes + u_bytes + d_bytes + (any_bc ? d_bytes : 0);
    stage.ensure(stage_bytes);
    int32_t* q_dst = reinterpret_cast<int32_t*>(stage.ptr);
    int16_t* u_dst = reinterpret_cast<int16_t*>(stage.ptr + q_bytes);
    float*   d_dst = reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes);
    float*   b_dst = any_bc ? reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes + d_bytes) : nullptr;
    if (any_bc) std::memset(b_dst, 0, d_bytes);

    int col_off = 0;
    for (const auto& pt : parts) {
        const int32_t* qs = reinterpret_cast<const int32_t*>(pt.q->data);
        for (int r = 0; r < q_rows; ++r) {
            std::memcpy(q_dst + (size_t)r * N_tot + col_off, qs + (size_t)r * pt.N, (size_t)pt.N * sizeof(int32_t));
        }
        const int16_t* us = reinterpret_cast<const int16_t*>(pt.u->data);
        for (int r = 0; r < u_rows; ++r) {
            std::memcpy(u_dst + (size_t)r * N_tot + col_off, us + (size_t)r * pt.N, (size_t)pt.N * sizeof(int16_t));
        }
        std::memcpy(d_dst + col_off, pt.d->data, (size_t)pt.N * sizeof(float));
        if (any_bc && pt.bc) {
            std::memcpy(b_dst + col_off, pt.bc->data, (size_t)pt.N * sizeof(float));
        }
        col_off += pt.N;
    }

    l0.h2d(out.q_pack, q_dst, q_bytes);
    l0.h2d(out.u_pack, u_dst, u_bytes);
    l0.h2d(out.d_row,  d_dst, d_bytes);
    if (any_bc) l0.h2d(out.bias_corr, b_dst, d_bytes);
    l0.sync();
    return out;
}

} // namespace

LlamaDenseEngine::LlamaDenseEngine(L0Runtime& l0, const std::string& kernel_dir,
                                   const std::string& model_dir, int max_seq, bool kv_int8)
    : l0_(l0), max_seq_(max_seq), kv_int8_(kv_int8) {
    auto t0 = std::chrono::steady_clock::now();
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir);
    if (kv_int8_ && cfg_.head_dim != 128) {
        throw std::runtime_error("--kv-quant int8 on Llama/Qwen dense currently requires head_dim=128 (fail-closed)");
    }
    alloc_scratch_and_kv();
    record_m1_graphs();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[llama:%s] Loaded %d layers (H=%d, I=%d, Hq=%d, Hkv=%d, D=%d, V=%d, max_seq=%d, kv=%s) in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.model_type.c_str(), cfg_.num_layers, cfg_.hidden_size, cfg_.intermediate_size,
                cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.vocab_size,
                max_seq_, kv_int8_ ? "int8" : "bf16", ms, l0_.alloc_device_bytes_ / 1073741824.0);
}

void LlamaDenseEngine::load_kernels(const std::string& kernel_dir) {
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_dec_ = l0_.load_module(kernel_dir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_xmx_ = l0_.load_module(kernel_dir, "hf_int4_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");

    k_embed_       = l0_.get_kernel(mod_xe2_, "embed_lookup_scale_bf16");
    k_rmsnorm_     = l0_.get_kernel(mod_xe2_, "rmsnorm_bf16");
    k_add_rmsnorm_ = l0_.get_kernel(mod_xe2_, "add_rmsnorm_bf16");
    k_res_add_     = l0_.get_kernel(mod_xe2_, "residual_add_bf16");
    k_qkv_rope_    = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_bf16");
    if (kv_int8_) k_qkv_rope_i8_ = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_i8");
    k_attn_s2_     = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_stage2");
    k_silu_mul_    = l0_.get_kernel(mod_xe2_, "silu_mul_bf16");
    k_lm_head_xmx_ = l0_.get_kernel(mod_xe2_, "lm_head_bf16_xmx_f32");
    k_argmax_s1_   = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_   = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_     = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_     = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");

    for (int m = 1; m <= 8; ++m) {
        k_dec128_[m] = l0_.get_kernel(mod_dec_, "hf_decode_fused_m" + std::to_string(m));
        k_dec64_[m]  = l0_.get_kernel(mod_dec_, "hf_decode_fused_had64_m" + std::to_string(m));
    }
    k_fwht128_actq_   = l0_.get_kernel(mod_dec_, "fused_fwht128_actq");
    k_fwht64_actq_    = l0_.get_kernel(mod_dec_, "fused_fwht64_actq");
    k_fwht128_actq16_ = l0_.get_kernel(mod_dec_, "fused_fwht128_actq16");
    k_fwht64_actq16_  = l0_.get_kernel(mod_dec_, "fused_fwht64_actq16");
    k_dpas_m8_sk4_128_  = l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk4");
    k_dpas_m16_sk4_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk4");
    k_dpas_m16_sk4_   = l0_.get_kernel(mod_xmx_, "hf_dpas_m16_sk4");
    k_dpas_m32_sk4_ = l0_.get_kernel(mod_xmx_, "hf_dpas_m32_sk4");
    k_dpas_m64_     = l0_.get_kernel(mod_xmx_, "hf_dpas_m64_n16_wg16");
    k_dpas_m128_wg8_ = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16_wg8");
    k_dpas_m128_    = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16");
}

void LlamaDenseEngine::load_config_and_weights(const std::string& model_dir) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);

    cfg_.model_type          = root.has("model_type") ? root.at("model_type").as_str() : "llama";
    cfg_.hidden_size         = (int)root.at("hidden_size").as_int();
    cfg_.intermediate_size   = (int)root.at("intermediate_size").as_int();
    cfg_.num_layers          = (int)root.at("num_hidden_layers").as_int();
    cfg_.num_heads           = (int)root.at("num_attention_heads").as_int();
    cfg_.num_kv_heads        = root.has("num_key_value_heads") ? (int)root.at("num_key_value_heads").as_int() : cfg_.num_heads;
    cfg_.head_dim            = root.has("head_dim") ? (int)root.at("head_dim").as_int() : (cfg_.hidden_size / cfg_.num_heads);
    cfg_.vocab_size          = (int)root.at("vocab_size").as_int();
    cfg_.rms_norm_eps        = (float)root.at("rms_norm_eps").as_double(1e-5);
    cfg_.tie_word_embeddings = root.has("tie_word_embeddings") ? root.at("tie_word_embeddings").as_bool() : false;
    if (root.has("rope_theta")) {
        cfg_.rope_theta = root.at("rope_theta").as_double(10000.0);
    } else if (root.has("rope_parameters") && root.at("rope_parameters").has("rope_theta")) {
        cfg_.rope_theta = root.at("rope_parameters").at("rope_theta").as_double(10000.0);
    }

    // Fail-closed unsupported architecture variants (DNR-014)
    if (root.has("rope_scaling") && root.at("rope_scaling").type != JsonVal::Null) {
        throw std::runtime_error("Unsupported non-null rope_scaling in LlamaDenseEngine (fail-closed)");
    }
    if (root.has("sliding_window") && root.at("sliding_window").type != JsonVal::Null) {
        throw std::runtime_error("Unsupported sliding_window in LlamaDenseEngine (fail-closed)");
    }
    if (root.has("hidden_act") && root.at("hidden_act").as_str() != "silu") {
        throw std::runtime_error("Unsupported hidden_act in LlamaDenseEngine (require silu, got " + root.at("hidden_act").as_str() + ")");
    }
    if (root.has("partial_rotary_factor") && root.at("partial_rotary_factor").type == JsonVal::Number &&
        std::abs(root.at("partial_rotary_factor").as_double(1.0) - 1.0) > 1e-6) {
        throw std::runtime_error("Unsupported partial_rotary_factor != 1.0 in LlamaDenseEngine (fail-closed)");
    }
    if (root.has("attention_bias") && root.at("attention_bias").as_bool(false)) {
        throw std::runtime_error("Unsupported attention_bias=true in LlamaDenseEngine (fail-closed)");
    }
    if (cfg_.hidden_size <= 0 || cfg_.intermediate_size <= 0 || cfg_.num_layers <= 0 ||
        cfg_.num_heads <= 0 || cfg_.num_kv_heads <= 0 || (cfg_.num_heads % cfg_.num_kv_heads) != 0 ||
        (cfg_.head_dim != 128 && cfg_.head_dim != 256) || cfg_.vocab_size <= 0) {
        throw std::runtime_error("Unsupported Llama/Qwen dense geometry (require head_dim 128 or 256, Hq % Hkv == 0)");
    }
    int gqa = cfg_.num_heads / cfg_.num_kv_heads;
    if (gqa > 16) {
        throw std::runtime_error("Unsupported GQA group ratio > 16 (" + std::to_string(gqa) + ")");
    }

    // Bind attention kernels for exact head_dim
    if (cfg_.head_dim == 128) {
        k_attn_dec_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d128");
        k_attn_pre_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_bf16_d128");
        if (kv_int8_) {
            k_attn_dec_i8_ = l0_.get_kernel(mod_xe2_, "attn_gqa_i8_d128");
            k_attn_pre_i8_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_i8_d128");
        }
    } else {
        k_attn_dec_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d256");
        k_attn_pre_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_bf16_d256");
    }

    if (!root.has("quantization_config") || root.at("quantization_config").type != JsonVal::Object) {
        throw std::runtime_error(
            "Missing quantization_config in config.json (fail-closed). "
            "xe-serve LlamaEngine runs XeBit4 (layout='xe2_dpas_native_v1') checkpoints; "
            "for raw BF16 or GGUF checkpoints, quantize to XeBit first or use vLLM / llama.cpp.");
    }
    const auto& qc = root.at("quantization_config");
    if (!qc.has("quant_method") || qc.at("quant_method").type != JsonVal::String) {
        throw std::runtime_error("Invalid quantization_config: missing string key 'quant_method' (fail-closed)");
    }
    std::string qm = qc.at("quant_method").as_str();
    if (qm != "hf_int4_g16" && qm != "xebit" && qm != "xebit4") {
        throw std::runtime_error("Unsupported quant_method (fail-closed): " + qm);
    }
    if (!qc.has("layout") || qc.at("layout").type != JsonVal::String) {
        throw std::runtime_error(
            "Unsupported quantization_config (quant_method='" + qm +
            "', missing required 'layout' key — fail-closed). "
            "xe-serve LlamaEngine requires an XeBit4 checkpoint with layout='xe2_dpas_native_v1'.");
    }
    if (qc.at("layout").as_str() != "xe2_dpas_native_v1") {
        throw std::runtime_error("Unsupported layout (require xe2_dpas_native_v1): " + qc.at("layout").as_str());
    }
    if (!qc.has("group_size") || qc.at("group_size").type != JsonVal::Number || qc.at("group_size").as_int() != 16) {
        throw std::runtime_error("Unsupported or missing group_size (require 16)");
    }
    if (!qc.has("hadamard_block") || qc.at("hadamard_block").type != JsonVal::Number) {
        throw std::runtime_error("Missing hadamard_block in quantization_config (require 64 or 128)");
    }
    cfg_.default_had_block = (int)qc.at("hadamard_block").as_int();
    if (cfg_.default_had_block != 64 && cfg_.default_had_block != 128) {
        throw std::runtime_error("Unsupported hadamard_block (require 64 or 128)");
    }
    if (!qc.has("rotation") || qc.at("rotation").type != JsonVal::String) {
        throw std::runtime_error("Missing rotation in quantization_config (require Had128NoPerm or Had64NoPerm)");
    }
    std::string rot = qc.at("rotation").as_str();
    if (rot != "Had128NoPerm" && rot != "Had64NoPerm") {
        throw std::runtime_error("Unsupported rotation (fail-closed): " + rot);
    }
    cfg_.had_seed = qc.has("had_seed") ? (uint64_t)qc.at("had_seed").as_int(101) : 101ULL;

    // Pre-upload fail-closed VRAM budget estimate (exact weights + KV + scratch)
    {
        size_t qkv_n = (size_t)(cfg_.num_heads + 2 * cfg_.num_kv_heads) * cfg_.head_dim;
        size_t o_k   = (size_t)cfg_.num_heads * cfg_.head_dim;
        auto lin_bytes = [](size_t K, size_t N) -> size_t {
            return (K / 8) * N * 4 + (K / 64) * N * 2 + N * 4;
        };
        size_t per_layer_w = lin_bytes(cfg_.hidden_size, qkv_n)
                           + lin_bytes(o_k, cfg_.hidden_size)
                           + lin_bytes(cfg_.hidden_size, 2 * cfg_.intermediate_size)
                           + lin_bytes(cfg_.intermediate_size, cfg_.hidden_size);
        size_t embed_b = (size_t)cfg_.vocab_size * cfg_.hidden_size * 2 * (cfg_.tie_word_embeddings ? 1 : 2);
        size_t est_w = (size_t)cfg_.num_layers * per_layer_w + embed_b;
        const size_t est_kv_rows = (size_t)max_seq_ * cfg_.num_kv_heads;
        const size_t est_kv_one = est_kv_rows * (size_t)cfg_.head_dim * (kv_int8_ ? 1ULL : 2ULL)
                                + (kv_int8_ ? est_kv_rows * sizeof(float) : 0ULL);
        size_t est_kv = (size_t)cfg_.num_layers * 2ULL * est_kv_one;
        size_t est_scratch = (512ULL << 20);
        l0_.check_vram_budget(est_w + est_kv + est_scratch, "Llama/Qwen-XeBit4 (weights + KV + scratch)");
    }

    upload_hadamard_signs(l0_, qc, cfg_.had_seed, signs_by_k_);

    SafetensorsStore st;
    st.open_dir(model_dir);

    const size_t H = (size_t)cfg_.hidden_size;
    const size_t V = (size_t)cfg_.vocab_size;
    embed_tokens_ = upload_raw(l0_, st, "model.embed_tokens.weight", "BF16", V * H);
    lm_head_ = cfg_.tie_word_embeddings
             ? embed_tokens_
             : upload_raw(l0_, st, "lm_head.weight", "BF16", V * H);
    final_norm_ = upload_raw(l0_, st, "model.norm.weight", "BF16", H);

    cfg_.has_qk_norm = st.has("model.layers.0.self_attn.q_norm.weight") &&
                       st.has("model.layers.0.self_attn.k_norm.weight");

    // Precompute FP64 RoPE inv_freq[D/2]
    {
        int half = cfg_.head_dim / 2;
        std::vector<float> inv_f(half);
        for (int i = 0; i < half; ++i) {
            inv_f[i] = (float)std::pow(cfg_.rope_theta, -(double)(2 * i) / (double)cfg_.head_dim);
        }
        d_inv_freq_ = l0_.alloc_device((size_t)half * sizeof(float), 64);
        l0_.h2d(d_inv_freq_, inv_f.data(), (size_t)half * sizeof(float));
        l0_.sync();
    }

    int qkv_n = (cfg_.num_heads + 2 * cfg_.num_kv_heads) * cfg_.head_dim;
    int o_k   = cfg_.num_heads * cfg_.head_dim;
    int hb_h  = (cfg_.hidden_size % 128 == 0) ? cfg_.default_had_block : 64;
    int hb_o  = (o_k % 128 == 0) ? cfg_.default_had_block : 64;
    int hb_i  = (cfg_.intermediate_size % 128 == 0) ? cfg_.default_had_block : 64;

    StagingBuf stage(l0_, 128ULL * 1024 * 1024);
    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        std::string lp = "model.layers." + std::to_string(l);
        for (const char* bname : {
                ".self_attn.q_proj.bias", ".self_attn.k_proj.bias", ".self_attn.v_proj.bias",
                ".self_attn.o_proj.bias", ".mlp.gate_proj.bias", ".mlp.up_proj.bias", ".mlp.down_proj.bias"}) {
            if (st.has(lp + bname)) {
                throw std::runtime_error("Unsupported linear bias tensor in LlamaDenseEngine (fail-closed): " + lp + bname);
            }
        }
        lw.input_layernorm          = upload_raw(l0_, st, lp + ".input_layernorm.weight", "BF16", H);
        lw.post_attention_layernorm = upload_raw(l0_, st, lp + ".post_attention_layernorm.weight", "BF16", H);
        if (cfg_.has_qk_norm) {
            lw.q_norm = upload_raw(l0_, st, lp + ".self_attn.q_norm.weight", "BF16", (size_t)cfg_.head_dim);
            lw.k_norm = upload_raw(l0_, st, lp + ".self_attn.k_norm.weight", "BF16", (size_t)cfg_.head_dim);
        }
        lw.qkv_proj = load_fused_linear(l0_, st, stage,
            {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"},
            hb_h, cfg_.hidden_size, qkv_n);
        lw.o_proj = load_fused_linear(l0_, st, stage,
            {lp + ".self_attn.o_proj"}, hb_o, o_k, cfg_.hidden_size);
        lw.mlp_gate_up = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, hb_h, cfg_.hidden_size, 2 * cfg_.intermediate_size);
        lw.mlp_down = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.down_proj"}, hb_i, cfg_.intermediate_size, cfg_.hidden_size);
    }
    l0_.sync();
    st.close_all();
}

void LlamaDenseEngine::alloc_scratch_and_kv() {
    const size_t rows = (size_t)max_seq_ * cfg_.num_kv_heads;
    size_t kv_data_per_layer = rows * (size_t)cfg_.head_dim * (kv_int8_ ? sizeof(int8_t) : sizeof(uint16_t));
    size_t kv_scale_per_layer = kv_int8_ ? rows * sizeof(float) : 0;
    size_t kv_per_layer = kv_data_per_layer + kv_scale_per_layer;
    size_t total_kv = (size_t)cfg_.num_layers * 2ULL * kv_per_layer;
    size_t M = (size_t)max_batch_;
    size_t H = (size_t)cfg_.hidden_size;
    size_t I = (size_t)cfg_.intermediate_size;
    size_t qkv_n = (size_t)(cfg_.num_heads + 2 * cfg_.num_kv_heads) * cfg_.head_dim;
    size_t q_n   = (size_t)cfg_.num_heads * cfg_.head_dim;
    size_t max_k = std::max({H, I, q_n});

    size_t est_scratch = (size_t)max_decode_batch_ * cfg_.vocab_size * sizeof(float) + (256ULL << 20);
    l0_.check_vram_budget(total_kv + est_scratch, "Llama/Qwen-XeBit4 (KV + scratch)");

    for (auto& lw : layers_) {
        lw.k_cache = l0_.alloc_device(kv_data_per_layer, 64);
        lw.v_cache = l0_.alloc_device(kv_data_per_layer, 64);
        if (kv_int8_) {
            lw.k_scale = l0_.alloc_device(kv_scale_per_layer, 64);
            lw.v_scale = l0_.alloc_device(kv_scale_per_layer, 64);
        }
    }

    d_dummy_     = l0_.alloc_device(64, 64);
    d_tok_ids_   = l0_.alloc_device(M * sizeof(int), 64);
    d_positions_ = l0_.alloc_device(M * sizeof(int), 64);
    d_hidden_    = l0_.alloc_device(M * H * 2, 64);
    d_norm_      = l0_.alloc_device(M * H * 2, 64);
    d_qkv_       = l0_.alloc_device(M * qkv_n * 2, 64);
    d_q_         = l0_.alloc_device(M * q_n * 2, 64);
    d_attn_out_  = l0_.alloc_device(M * q_n * 2, 64);
    d_mid_o_     = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.num_heads * max_splits_ * cfg_.head_dim * 4, 64);
    d_mid_ml_    = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.num_heads * max_splits_ * 2 * 4, 64);
    d_o_out_     = l0_.alloc_device(M * H * 2, 64);
    d_mlp_gu_    = l0_.alloc_device(M * 2 * I * 2, 64);
    d_mlp_act_   = l0_.alloc_device(M * I * 2, 64);
    d_mlp_out_   = l0_.alloc_device(M * H * 2, 64);

    num_lm_wg_    = (cfg_.vocab_size + 1023) / 1024;
    d_wg_max_val_ = l0_.alloc_device((size_t)max_decode_batch_ * num_lm_wg_ * sizeof(float), 64);
    d_wg_max_idx_ = l0_.alloc_device((size_t)max_decode_batch_ * num_lm_wg_ * sizeof(int), 64);
    d_out_tok_    = l0_.alloc_device((size_t)max_decode_batch_ * sizeof(int), 64);
    d_topk_part_val_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * 64 * sizeof(int), 64);
    d_topk_val_      = l0_.alloc_device((size_t)max_decode_batch_ * 64 * sizeof(float), 64);
    d_topk_idx_      = l0_.alloc_device((size_t)max_decode_batch_ * 64 * sizeof(int), 64);
    d_logits_     = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.vocab_size * sizeof(float), 64);

    d_xi8_        = l0_.alloc_device(M * max_k, 64);
    d_sx_         = l0_.alloc_device(M * sizeof(float), 64);
    d_ci32_dummy_ = l0_.alloc_device(64, 64);

    h_tok_ids_   = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host(M * sizeof(int), 64));
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(64, 64));
}

void LlamaDenseEngine::launch_dense_linear(const LlamaPackedLinear& lin, void* x, void* out, int M) {
    void* signs = signs_by_k_.at(lin.K);
    bool dpas_safe = ((int64_t)lin.K * 16384LL <= (int64_t)INT32_MAX);
    if (M == 1 || !dpas_safe) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        for (int off = 0; off < M; off += 8) {
            int mc = std::min(8, M - off);
            ze_kernel_handle_t k = (lin.had_block == 64) ? k_dec64_[mc] : k_dec128_[mc];
            void* x_ptr = (uint8_t*)x + (size_t)off * lin.K * 2;
            void* o_ptr = (uint8_t*)out + (size_t)off * lin.N * 2;
            l0_.launch(k, gx, 1, 1, 128, 1, 1,
                       x_ptr, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, o_ptr, lin.N, lin.K);
        }
        return;
    }
    if (M <= 8) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        if (verify_w4a8_) {
            ze_kernel_handle_t k_act = (lin.had_block == 64) ? k_fwht64_actq_ : k_fwht128_actq_;
            l0_.launch(k_act, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
            int dump0 = 0;
            l0_.launch(k_dpas_m8_sk4_128_, gx, 1, 1, 128, 1, 1,
                       d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                       out, d_ci32_dummy_, M, lin.N, lin.K, dump0);
        } else {
            ze_kernel_handle_t k_act16 = (lin.had_block == 64) ? k_fwht64_actq16_ : k_fwht128_actq16_;
            l0_.launch(k_act16, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
            int M2 = 2 * M, dump2 = 2;
            ze_kernel_handle_t k_d = (M2 <= 8) ? k_dpas_m8_sk4_128_ : k_dpas_m16_sk4_128_;
            l0_.launch(k_d, gx, 1, 1, 128, 1, 1,
                       d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                       out, d_ci32_dummy_, M2, lin.N, lin.K, dump2);
        }
        return;
    }
    ze_kernel_handle_t k_act = (lin.had_block == 64) ? k_fwht64_actq_ : k_fwht128_actq_;
    l0_.launch(k_act, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);

    ze_kernel_handle_t k_dpas;
    int sg_m, wg_n;
    bool small_sk4 = (M <= 32);
    if (M <= 16)       { k_dpas = k_dpas_m16_sk4_;  sg_m = 16;  wg_n = 2;  }
    else if (M <= 32)  { k_dpas = k_dpas_m32_sk4_;  sg_m = 32;  wg_n = 2;  }
    else if (M <= 64)  { k_dpas = k_dpas_m64_;      sg_m = 64;  wg_n = 16; }
    else if (lin.N <= 5120) { k_dpas = k_dpas_m128_wg8_; sg_m = 128; wg_n = 8; }
    else               { k_dpas = k_dpas_m128_;     sg_m = 128; wg_n = 16; }

    uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
    uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
    uint32_t gy = (uint32_t)((M + sg_m - 1) / sg_m);
    int dump = 0;
    l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
               d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
               out, d_ci32_dummy_, M, lin.N, lin.K, dump);
}

void LlamaDenseEngine::enqueue_step_body(int M, int num_splits, bool compute_lm_head, void* logits_ptr) {
    const int H = cfg_.hidden_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int gqa = Hq / Hkv;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const float emb_scale = 1.0f;

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_add_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }

        launch_dense_linear(lw.qkv_proj, d_norm_, d_qkv_, M);

        void* qn = cfg_.has_qk_norm ? lw.q_norm : d_dummy_;
        void* kn = cfg_.has_qk_norm ? lw.k_norm : d_dummy_;
        int has_qkn = cfg_.has_qk_norm ? 1 : 0;
        if (kv_int8_) {
            l0_.launch(k_qkv_rope_i8_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, (uint32_t)(D / 2), 1, 1,
                       d_qkv_, d_positions_, d_inv_freq_, qn, kn,
                       d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                       Hq, Hkv, D, has_qkn, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, (uint32_t)(D / 2), 1, 1,
                       d_qkv_, d_positions_, d_inv_freq_, qn, kn,
                       d_q_, lw.k_cache, lw.v_cache, Hq, Hkv, D, has_qkn, cfg_.rms_norm_eps);
        }

        if (M > max_decode_batch_) {
            if (kv_int8_) {
                l0_.launch(k_attn_pre_i8_, (uint32_t)((M + 7) / 8), (uint32_t)Hq, 1, 128, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_positions_, d_attn_out_,
                           M, Hq, Hkv, D, 0, 0, attn_scale);
            } else {
                l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hq, 1, 128, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_positions_, d_attn_out_,
                           M, Hq, Hkv, D, 0, 0, attn_scale);
            }
        } else {
            if (kv_int8_) {
                l0_.launch(k_attn_dec_i8_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_positions_,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, num_splits, 0, 0, attn_scale);
            } else {
                l0_.launch(k_attn_dec_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_positions_,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, num_splits, 0, 0, attn_scale);
            }
            if (num_splits > 1) {
                uint32_t lx_s2 = (D < 256) ? (uint32_t)D : 256u;
                l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, lx_s2, 1, 1,
                           d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, num_splits);
            }
        }

        launch_dense_linear(lw.o_proj, d_attn_out_, d_o_out_, M);

        l0_.launch(k_add_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_hidden_, d_o_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);

        launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, M);
        l0_.launch(k_silu_mul_, (uint32_t)((cfg_.intermediate_size + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
        launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, M);
    }

    if (!compute_lm_head) {
        l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_hidden_, d_mlp_out_, H);
        return;
    }

    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* lm_hid = (M <= max_decode_batch_)
                   ? d_hidden_
                   : static_cast<void*>(static_cast<uint16_t*>(d_hidden_) + (size_t)(M - 1) * H);
    void* lm_mlp = (M <= max_decode_batch_)
                   ? d_mlp_out_
                   : static_cast<void*>(static_cast<uint16_t*>(d_mlp_out_) + (size_t)(M - 1) * H);
    l0_.launch(k_add_rmsnorm_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               lm_hid, lm_mlp, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    (void)logits_ptr;
    float softcap = 0.0f;
    uint32_t gx_xmx = (uint32_t)((cfg_.vocab_size + 127) / 128);
    uint32_t gy_xmx = (uint32_t)((lm_M + 15) / 16);
    l0_.launch(k_lm_head_xmx_, gx_xmx, gy_xmx, 1, 64, 1, 1,
               d_norm_, lm_head_, d_logits_, lm_M, cfg_.vocab_size, H, softcap);
    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)lm_M, 1, 256, 1, 1,
               d_logits_, d_wg_max_val_, d_wg_max_idx_, cfg_.vocab_size, num_lm_wg_);
    l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
}

void LlamaDenseEngine::record_m1_graphs() {
    const int ns[6] = {1, 8, 16, 32, 64, 128};
    for (int b = 0; b < 6; ++b) {
        auto cl = l0_.begin_record();
        l0_.h2d(d_tok_ids_,   h_graph_tok_, sizeof(int));
        l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
        enqueue_step_body(1, ns[b], true, d_logits_);
        l0_.d2h(h_graph_out_, d_out_tok_, sizeof(int));
        l0_.end_record(cl);
        graph_m1_[b] = cl;
    }
}

void LlamaDenseEngine::forward_batch(const int* tok_ids, const int* positions, int M,
                                     int* out_next_tokens, bool compute_lm_head,
                                     float* dump_last_logits) {
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("LlamaDenseEngine::forward_batch M out of range [1..128]");
    }
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Token ID out of range [0, vocab_size)");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("Position out of range [0, max_seq)");
        }
        if (i > 0 && positions[i] != positions[i - 1] + 1) {
            throw std::runtime_error("Positions in forward_batch must be contiguous and increasing");
        }
    }

    if (use_graph_replay_ && M == 1 && compute_lm_head) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        int p = positions[0];
        int b = (p < 128) ? 0 : ((p < 2048) ? 1 : ((p < 8192) ? 2 : ((p < 32768) ? 3 : ((p < 65536) ? 4 : 5))));
        h_graph_tok_[0] = tok_ids[0];
        h_graph_pos_[0] = p;
        l0_.execute_recorded(graph_m1_[b]);
        if (out_next_tokens) out_next_tokens[0] = h_graph_out_[0];
        if (dump_last_logits != nullptr) {
            l0_.d2h(dump_last_logits, d_logits_, (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }
    if (use_graph_replay_ && M >= 2 && M <= max_decode_batch_ && compute_lm_head) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        int pmax = positions[M - 1];
        int b = (pmax < 128) ? 0 : ((pmax < 2048) ? 1 : ((pmax < 8192) ? 2 : ((pmax < 32768) ? 3 : ((pmax < 65536) ? 4 : 5))));
        ze_command_list_handle_t cl = get_or_record_verify_graph(M, b);
        for (int i = 0; i < M; ++i) {
            h_graph_tok_[i] = tok_ids[i];
            h_graph_pos_[i] = positions[i];
        }
        l0_.execute_recorded(cl);
        if (out_next_tokens) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_graph_out_[i];
        }
        if (dump_last_logits != nullptr) {
            l0_.d2h(dump_last_logits,
                    static_cast<float*>(d_logits_) + (size_t)(M - 1) * cfg_.vocab_size,
                    (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }

    int max_pos = positions[M - 1];
    int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < M; ++i) {
        ht[i] = tok_ids[i];
        hp[i] = positions[i];
    }

    l0_.h2d(d_tok_ids_,   ht, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));

    int num_splits = (max_pos < 128) ? 1 : ((max_pos < 2048) ? 8 : ((max_pos < 8192) ? 16 : ((max_pos < 32768) ? 32 : ((max_pos < 65536) ? 64 : 128))));
    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* logits_ptr = compute_lm_head ? d_logits_ : nullptr;

    imm_dirty_ = true;
    enqueue_step_body(M, num_splits, compute_lm_head, logits_ptr);

    if (!compute_lm_head) return;

    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)lm_M * sizeof(int));
    if (dump_last_logits != nullptr) {
        l0_.d2h(dump_last_logits,
                static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * cfg_.vocab_size,
                (size_t)cfg_.vocab_size * sizeof(float));
    }
    l0_.sync();
    imm_dirty_ = false;
    if (out_next_tokens) {
        if (M <= max_decode_batch_) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
        } else {
            out_next_tokens[M - 1] = h_out_tok_[0];
        }
    }
}

ze_command_list_handle_t LlamaDenseEngine::get_or_record_verify_graph(int M, int bucket) {
    if (graph_verify_[M][bucket] != nullptr) return graph_verify_[M][bucket];
    const int ns[6] = {1, 8, 16, 32, 64, 128};
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_graph_tok_, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, h_graph_pos_, (size_t)M * sizeof(int));
    enqueue_step_body(M, ns[bucket], true, d_logits_);
    l0_.d2h(h_graph_out_, d_out_tok_, (size_t)M * sizeof(int));
    l0_.end_record(cl);
    graph_verify_[M][bucket] = cl;
    return cl;
}

void LlamaDenseEngine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > max_decode_batch_ || K < 1 || K > 64) {
        throw std::runtime_error("Llama read_topk_logits invalid rows/K");
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-K supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    const int num_wg = 128;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)rows, 1, 256, 1, 1,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
    int n_cand = num_wg * K;
    l0_.launch(k_topk_s2_, 1, (uint32_t)rows, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               n_cand, K, cfg_.vocab_size);
    l0_.d2h(out_val, d_topk_val_, (size_t)rows * K * sizeof(float));
    l0_.d2h(out_idx, d_topk_idx_, (size_t)rows * K * sizeof(int));
    l0_.sync();
}

} // namespace xe2
