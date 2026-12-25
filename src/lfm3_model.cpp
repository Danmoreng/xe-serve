// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "lfm3_model.hpp"
#include "lfm3_dflash2.hpp"
#include "loader_common.hpp"
#include "int8_vnni_upload.hpp"
#include "qwen4_exl3.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace xe2 {

namespace {

std::vector<float> lfm3_inv_freq_zero_tail(int head_dim, double theta, double partial) {
    std::vector<float> inv((size_t)head_dim / 2, 0.0f);
    const int rotary = std::clamp((int)std::lround(head_dim * partial), 0, head_dim) & ~1;
    for (int i = 0; i < rotary / 2; ++i) {
        inv[(size_t)i] = (float)std::pow(theta, -2.0 * (double)i / (double)head_dim);
    }
    return inv;
}

void* upload_bf16_exact(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                        const std::vector<int64_t>& shape) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("LFM3 expected BF16 for " + name + ", got " + tv.dtype);
    }
    if (tv.shape != shape) {
        std::string got;
        for (size_t i = 0; i < tv.shape.size(); ++i) got += (i ? "x" : "") + std::to_string(tv.shape[i]);
        std::string want;
        for (size_t i = 0; i < shape.size(); ++i) want += (i ? "x" : "") + std::to_string(shape[i]);
        throw std::runtime_error("LFM3 shape mismatch for " + name + ": got " + got + ", want " + want);
    }
    size_t elems = 1;
    for (int64_t x : shape) elems *= (size_t)x;
    if (tv.nbytes != elems * 2) throw std::runtime_error("LFM3 byte-size mismatch for " + name);
    void* dev = l0.alloc_device(tv.nbytes, 64);
    if (tv.nbytes >= SafetensorsStore::H2DStream::kMinStreamBytes) {
        SafetensorsStore::H2DStream stream(l0);
        stream.upload(st, tv, dev);
    } else {
        l0.h2d(dev, tv.data, tv.nbytes);
    }
    return dev;
}

Lfm3Linear load_linear_bf16(L0Runtime& l0, const SafetensorsStore& st,
                            const std::vector<std::string>& prefixes, int K, int N,
                            bool pad_n32 = false, const std::vector<int>& part_rows = {}) {
    if (!part_rows.empty() && part_rows.size() != prefixes.size())
        throw std::runtime_error("LFM3 fused linear row-contract arity mismatch at " + prefixes[0]);
    std::vector<const TensorView*> parts;
    int n_sum = 0;
    for (size_t pi = 0; pi < prefixes.size(); ++pi) {
        const auto& p = prefixes[pi];
        const auto& tv = st.get(p + ".weight");
        if (tv.dtype != "BF16" || tv.shape.size() != 2 || tv.shape[1] != K) {
            throw std::runtime_error("LFM3 expected BF16 [N," + std::to_string(K) + "] at " + p + ".weight");
        }
        const int rows = (int)tv.shape[0];
        const int want_rows = !part_rows.empty() ? part_rows[pi] : (prefixes.size() == 1 ? N : rows);
        if (rows != want_rows || tv.nbytes != (size_t)rows * K * 2) {
            throw std::runtime_error("LFM3 matrix shape/byte mismatch at " + p + ".weight");
        }
        n_sum += rows;
        parts.push_back(&tv);
    }
    const int n_dev = pad_n32 ? 32 : N;
    if (n_sum != N || n_dev < N) {
        throw std::runtime_error("LFM3 fused linear N mismatch at " + prefixes[0]);
    }
    const size_t bytes = (size_t)n_dev * K * 2;
    void* dev = l0.alloc_device(bytes, 64);
    if (parts.size() == 1 && !pad_n32) {
        const auto& tv = *parts[0];
        if (tv.nbytes >= SafetensorsStore::H2DStream::kMinStreamBytes) {
            SafetensorsStore::H2DStream stream(l0);
            stream.upload(st, tv, dev);
        } else {
            l0.h2d(dev, tv.data, tv.nbytes);
            l0.sync();
        }
    } else {
        std::vector<uint16_t> host((size_t)n_dev * K, 0);
        int noff = 0;
        for (const auto* tv : parts) {
            const int nr = (int)tv->shape[0];
            const auto* src = reinterpret_cast<const uint16_t*>(tv->data);
            for (int r = 0; r < nr; ++r) {
                std::memcpy(host.data() + (size_t)(noff + r) * K, src + (size_t)r * K, (size_t)K * 2);
            }
            noff += nr;
        }
        l0.h2d(dev, host.data(), bytes);
        l0.sync();
    }
    return {dev, K, n_dev};
}

void check_exact_tensor_count(const SafetensorsStore& st, size_t want, const char* what) {
    if (st.num_tensors() != want) {
        throw std::runtime_error(std::string("LFM3 ") + what + " tensor count mismatch: got " +
                                 std::to_string(st.num_tensors()) + ", want " + std::to_string(want));
    }
}

} // namespace

Lfm3Engine::Lfm3Engine(L0Runtime& l0, const std::string& kernel_dir,
                       const std::string& model_dir, int max_seq,
                       const std::string& draft_dir, bool graph, bool int8_lm_head)
    : l0_(l0), max_seq_(max_seq), use_graph_replay_(graph) {
    if (max_seq_ < 16 || max_seq_ > 262144) {
        throw std::runtime_error("LFM3 max_seq must be in 16..262144");
    }
    auto t0 = std::chrono::steady_clock::now();
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir, kernel_dir, int8_lm_head);
    alloc_scratch_and_kv();
    if (!draft_dir.empty()) drafter_ = std::make_unique<Lfm3DFlash2Drafter>(*this, kernel_dir, draft_dir);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[lfm3] Loaded %d layers (BF16, H=%d, I=%d, Hq=%d, Hkv=%d, V=%d, max_seq=%d, graph=%d) in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.num_layers, cfg_.hidden_size, cfg_.intermediate_size, cfg_.num_heads, cfg_.num_kv_heads,
                cfg_.vocab_size, max_seq_, use_graph_replay_ ? 1 : 0, ms,
                l0_.alloc_device_bytes_ / 1073741824.0);
}

Lfm3Engine::~Lfm3Engine() = default;

void Lfm3Engine::load_kernels(const std::string& kernel_dir) {
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_xe2_128_ = l0_.load_module(kernel_dir, "xe2_ops_decode128",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DXE2_OPS_DECODE128_ONLY");
    mod_lfm_ = l0_.load_module(kernel_dir, "lfm3_ops",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4_ = l0_.load_module(kernel_dir, "qwen4_ops",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");

    k_embed_       = l0_.get_kernel(mod_xe2_, "embed_lookup_scale_bf16");
    k_rmsnorm_     = l0_.get_kernel(mod_xe2_, "rmsnorm_bf16");
    k_qkv_rope_    = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_bf16");
    k_attn_dec_    = l0_.get_kernel(mod_xe2_128_, "attn_gqa_slm_bf16_d128");
    k_attn_pre_    = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_bf16_d128");
    k_attn_pre_xmx_= l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_xmx_d128");
    k_attn_s2_     = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_stage2");
    k_silu_mul_    = l0_.get_kernel(mod_xe2_, "silu_mul_bf16");
    k_lm_head_xmx_ = l0_.get_kernel(mod_xe2_, "lm_head_bf16_xmx_f32");
    k_argmax_s1_   = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_   = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_     = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_     = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");
    k_mass_s1_     = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage1");
    k_mass_s2_     = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage2");
    k_linear_m16_  = l0_.get_kernel(mod_xe2_, "gemma4_ple_project_xmx_bf16");

    k_conv_prefill_       = l0_.get_kernel(mod_lfm_, "lfm_conv_prefill_bf16");
    k_conv_state_update_  = l0_.get_kernel(mod_lfm_, "lfm_conv_state_update_bf16");
    k_attn_gate_mul_      = l0_.get_kernel(mod_lfm_, "lfm_attn_gate_mul_bf16");
    k_sandwich_fused_     = l0_.get_kernel(mod_lfm_, "lfm_rmsnorm_residual_rmsnorm_bf16");
    k_copy_taps_          = l0_.get_kernel(mod_lfm_, "lfm3_copy_taps_bf16");
    k_bf16_gemm_fast_     = l0_.get_kernel(mod_q4_, "qwen4_bf16_gemm_xmx_fast");
    k_bf16_gemm_v2_       = l0_.try_get_kernel(mod_q4_, "qwen4_bf16_gemm_xmx_v2");
    k_bf16_actq_i8_       = l0_.try_get_kernel(mod_q4_, "qwen4_bf16_actq_i8_row");
    k_bf16_w_strip_i8_    = l0_.try_get_kernel(mod_q4_, "qwen4_bf16_w_strip_to_i8");
    k_i8_gemm_s8s8_       = l0_.try_get_kernel(mod_q4_, "qwen4_i8_gemm_s8s8_32x32");
    const PrefillPrecision pp = parse_prefill_precision(std::getenv("XE_PREFILL_PRECISION"));
    use_int8_prefill_ = (pp == PrefillPrecision::Int8 || pp == PrefillPrecision::Int4) &&
                        k_bf16_actq_i8_ != nullptr && k_bf16_w_strip_i8_ != nullptr && k_i8_gemm_s8s8_ != nullptr;
}

void Lfm3Engine::load_config_and_weights(const std::string& model_dir, const std::string& kernel_dir,
                                         bool int8_lm_head) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    cfg_ = parse_lfm3_config_json(txt);

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int V = cfg_.vocab_size;
    const int q_n = cfg_.num_heads * cfg_.head_dim;
    const int kv_n = cfg_.num_kv_heads * cfg_.head_dim;
    const int qkv_n = q_n + 2 * kv_n;

    const std::vector<float> inv_full = lfm3_inv_freq_zero_tail(cfg_.head_dim, cfg_.rope_theta_full, cfg_.partial_rotary_full);
    const std::vector<float> inv_slide = lfm3_inv_freq_zero_tail(cfg_.head_dim, cfg_.rope_theta_sliding, cfg_.partial_rotary_sliding);
    const size_t inv_bytes = (size_t)(cfg_.head_dim / 2) * sizeof(float);
    d_inv_freq_full_ = l0_.alloc_device(inv_bytes, 64);
    d_inv_freq_sliding_ = l0_.alloc_device(inv_bytes, 64);
    l0_.h2d(d_inv_freq_full_, inv_full.data(), inv_bytes);
    l0_.h2d(d_inv_freq_sliding_, inv_slide.data(), inv_bytes);
    l0_.sync();

    SafetensorsStore st;
    st.open_dir(model_dir);
    check_exact_tensor_count(st, 286, "target");
    embed_tokens_ = upload_bf16_exact(l0_, st, "model.embed_tokens.weight", {V, H});
    final_norm_ = upload_bf16_exact(l0_, st, "model.embedding_norm.weight", {H});

    if (int8_lm_head) {
        ze_module_handle_t mod_i8 = l0_.load_module(kernel_dir, "qwen4_i8_tiers_decode128",
            "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        k_lm_head_i8_row_ = l0_.get_kernel(mod_i8, "qwen4_i8_lm_head_row_w8a16");
        const auto& tv = st.get("model.embed_tokens.weight");
        core::XeLinear lmi = upload_bf16_rows_as_int8_vnni(l0_, reinterpret_cast<const uint16_t*>(tv.data), V, H);
        lm_head_i8_w_ = lmi.q_pack;
        lm_head_i8_sc_ = lmi.d_row;
        use_int8_lmh_ = true;
    }
    lm_head_ = embed_tokens_; // official checkpoint is tied; strict config rejects untied variants

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[(size_t)l];
        const std::string lp = "model.layers." + std::to_string(l);
        const std::string& type = cfg_.layer_types[(size_t)l];
        lw.is_attention = (type != "conv");
        lw.is_sliding = (type == "sliding_attention");
        lw.operator_norm      = upload_bf16_exact(l0_, st, lp + ".operator_norm.weight", {H});
        lw.post_operator_norm = upload_bf16_exact(l0_, st, lp + ".post_operator_norm.weight", {H});
        lw.ffn_norm           = upload_bf16_exact(l0_, st, lp + ".ffn_norm.weight", {H});
        lw.post_ffn_norm      = upload_bf16_exact(l0_, st, lp + ".post_ffn_norm.weight", {H});
        if (lw.is_attention) {
            lw.q_norm = upload_bf16_exact(l0_, st, lp + ".self_attn.q_norm.weight", {cfg_.head_dim});
            lw.k_norm = upload_bf16_exact(l0_, st, lp + ".self_attn.k_norm.weight", {cfg_.head_dim});
            lw.qkv_proj = load_linear_bf16(l0_, st, {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"}, H, qkv_n,
                                           false, {q_n, kv_n, kv_n});
            lw.attn_gate = load_linear_bf16(l0_, st, {lp + ".self_attn.gate_proj"}, H, cfg_.num_heads, true);
            lw.o_proj = load_linear_bf16(l0_, st, {lp + ".self_attn.o_proj"}, q_n, H);
        } else {
            lw.conv_w = upload_bf16_exact(l0_, st, lp + ".conv.conv.weight", {H, 1, cfg_.conv_kernel_size});
            lw.conv_in = load_linear_bf16(l0_, st, {lp + ".conv.in_proj"}, H, 3 * H);
            lw.conv_out = load_linear_bf16(l0_, st, {lp + ".conv.out_proj"}, H, H);
        }
        lw.mlp_gate_up = load_linear_bf16(l0_, st, {lp + ".feed_forward.w1", lp + ".feed_forward.w3"}, H, 2 * I,
                                          false, {I, I});
        lw.mlp_down = load_linear_bf16(l0_, st, {lp + ".feed_forward.w2"}, I, H);
    }

    int attn_layers = 0;
    for (const auto& lw : layers_) attn_layers += lw.is_attention ? 1 : 0;
    const size_t kv_one = (size_t)max_seq_ * cfg_.num_kv_heads * cfg_.head_dim * 2;
    l0_.check_vram_budget((size_t)attn_layers * 2ULL * kv_one + (320ULL << 20), "LFM3 (attention KV + scratch)");
    l0_.sync();
    st.close_all();
}

void Lfm3Engine::alloc_scratch_and_kv() {
    const size_t M = (size_t)max_batch_;
    const size_t H = (size_t)cfg_.hidden_size;
    const size_t I = (size_t)cfg_.intermediate_size;
    const size_t qkv_n = (size_t)(cfg_.num_heads + 2 * cfg_.num_kv_heads) * cfg_.head_dim;
    const size_t q_n = (size_t)cfg_.num_heads * cfg_.head_dim;
    const size_t kv_bytes = (size_t)max_seq_ * cfg_.num_kv_heads * cfg_.head_dim * sizeof(uint16_t);
    for (auto& lw : layers_) {
        if (lw.is_attention) {
            lw.k_cache = l0_.alloc_device(kv_bytes, 64);
            lw.v_cache = l0_.alloc_device(kv_bytes, 64);
        } else {
            const size_t cs = 32ULL * H * sizeof(uint16_t);
            lw.conv_state = l0_.alloc_device(cs, 64);
            l0_.memset_zero(lw.conv_state, cs);
        }
    }
    d_tok_ids_   = l0_.alloc_device(M * sizeof(int), 64);
    d_positions_ = l0_.alloc_device(M * sizeof(int), 64);
    d_hidden_    = l0_.alloc_device(M * H * 2, 64);
    d_norm_      = l0_.alloc_device(M * H * 2, 64);
    d_qkv_       = l0_.alloc_device(M * qkv_n * 2, 64);
    d_q_         = l0_.alloc_device(M * q_n * 2, 64);
    d_attn_out_  = l0_.alloc_device(M * q_n * 2, 64);
    d_mid_o_     = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.num_heads * 32 * cfg_.head_dim * 4, 64);
    d_mid_ml_    = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.num_heads * 32 * 2 * 4, 64);
    d_o_out_     = l0_.alloc_device(M * H * 2, 64);
    d_mlp_gu_    = l0_.alloc_device(M * 2 * I * 2, 64);
    d_mlp_act_   = l0_.alloc_device(M * I * 2, 64);
    d_mlp_out_   = l0_.alloc_device(M * H * 2, 64);
    d_attn_gate_ = l0_.alloc_device(M * 32 * 2, 64);
    d_conv_bcx_  = l0_.alloc_device(M * 3 * H * 2, 64);
    d_conv_y_    = l0_.alloc_device(M * H * 2, 64);
    if (use_int8_prefill_) {
        const size_t max_k = std::max(H, I);
        pre_wi8_bytes_ = std::max<size_t>(8ULL << 20, 256ULL * max_k);
        d_pre_ai8_ = l0_.alloc_device(M * max_k, 64);
        d_pre_sx_  = l0_.alloc_device(M * sizeof(float), 64);
        d_pre_wi8_ = l0_.alloc_device(pre_wi8_bytes_, 64);
        d_pre_wsc_ = l0_.alloc_device(std::max<size_t>(16384, 2 * I) * sizeof(float), 64);
    }

    num_lm_wg_ = (cfg_.vocab_size + 1023) / 1024;
    const int max_lm_wg = std::max(num_lm_wg_, (cfg_.vocab_size + 127) / 128);
    d_wg_max_val_ = l0_.alloc_device((size_t)max_logits_rows_ * max_lm_wg * sizeof(float), 64);
    d_wg_max_idx_ = l0_.alloc_device((size_t)max_logits_rows_ * max_lm_wg * sizeof(int), 64);
    d_out_tok_    = l0_.alloc_device((size_t)max_logits_rows_ * sizeof(int), 64);
    d_topk_part_val_ = l0_.alloc_device((size_t)max_logits_rows_ * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device((size_t)max_logits_rows_ * 128 * 64 * sizeof(int), 64);
    d_topk_val_      = l0_.alloc_device((size_t)max_logits_rows_ * 64 * sizeof(float), 64);
    d_topk_idx_      = l0_.alloc_device((size_t)max_logits_rows_ * 64 * sizeof(int), 64);
    d_mass_part_     = l0_.alloc_device((size_t)max_logits_rows_ * GpuTop64Mass::kMassWorkGroups * 2 * sizeof(float), 64);
    d_mass_          = l0_.alloc_device((size_t)max_logits_rows_ * 2 * sizeof(float), 64);
    d_logits_        = l0_.alloc_device((size_t)max_logits_rows_ * cfg_.vocab_size * sizeof(float), 64);

    h_tok_ids_   = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host((size_t)std::max(max_batch_, max_logits_rows_) * sizeof(int), 64));
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(16 * sizeof(int), 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(16 * sizeof(int), 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(16 * sizeof(int), 64));
    h_topk_val_  = static_cast<float*>(l0_.alloc_host((size_t)max_logits_rows_ * 64 * sizeof(float), 64));
    h_topk_idx_  = static_cast<int*>(l0_.alloc_host((size_t)max_logits_rows_ * 64 * sizeof(int), 64));
    h_mass_      = static_cast<float*>(l0_.alloc_host((size_t)max_logits_rows_ * 2 * sizeof(float), 64));
    l0_.sync();
}

void Lfm3Engine::reset_state() {
    l0_.sync();
    imm_dirty_ = false;
    graph_topk64_valid_ = false;
    graph_topk64_rows_ = 0;
    if (drafter_) drafter_->reset_state();
}

void Lfm3Engine::enable_aux_taps(const std::vector<int>& layer_ids) {
    if (layer_ids.empty()) throw std::runtime_error("LFM3 aux tap list is empty");
    for (int id : layer_ids) {
        if (id < 0 || id >= cfg_.num_layers) throw std::runtime_error("LFM3 aux tap layer out of range");
    }
    if (aux_tap_layers_ == layer_ids) return;
    aux_tap_layers_ = layer_ids;
    d_aux_taps_ = l0_.alloc_device((size_t)max_batch_ * layer_ids.size() * cfg_.hidden_size * 2, 64);
}

void Lfm3Engine::launch_dense_linear(const Lfm3Linear& lin, void* x, void* out, int M) {
    static const bool m16_fast = [] {
        const char* v = std::getenv("XE_LFM3_M16_FAST");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (M <= 16 && m16_fast) {
        // 64N x 128-thread XMX tile: 2x the active work-groups/threads of the 128N x 64-thread PLE tile for
        // M <= 16 decode/verify, same k-ascending BF16 DPAS order (M-invariant across M=1..16).
        l0_.launch(k_bf16_gemm_fast_, (uint32_t)((lin.N + 63) / 64), (uint32_t)((M + 63) / 64), 1,
                   128u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K);
        return;
    }
    if (M <= 16) {
        // One XMX reduction shape for every serial/verify row count: this is the M-invariance contract.
        l0_.launch(k_linear_m16_, (uint32_t)((lin.N + 127) / 128), (uint32_t)((M + 15) / 16), 1,
                   64u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K, 1.0f);
        return;
    }
    if (use_int8_prefill_ && M >= 128 && lin.N > 512 && (lin.K % 64) == 0 && d_pre_ai8_ != nullptr) {
        l0_.launch(k_bf16_actq_i8_, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                   x, d_pre_ai8_, d_pre_sx_, M, lin.K);
        int strip_n = (int)(pre_wi8_bytes_ / (size_t)lin.K) & ~255;
        if (strip_n < 256) strip_n = 256;
        const uint32_t gy = (uint32_t)((M + 255) / 256);
        for (int n_begin = 0; n_begin < lin.N; n_begin += strip_n) {
            const int n_cnt = std::min(strip_n, lin.N - n_begin);
            l0_.launch(k_bf16_w_strip_i8_, (uint32_t)n_cnt, 1u, 1u, 128u, 1u, 1u,
                       lin.bf16_w, d_pre_wi8_, d_pre_wsc_, n_begin, n_cnt, lin.K);
            l0_.launch(k_i8_gemm_s8s8_, (uint32_t)((n_cnt + 127) / 128), gy, 1u, 512u, 1u, 1u,
                       d_pre_ai8_, d_pre_sx_, d_pre_wi8_, d_pre_wsc_, out, M, n_cnt, lin.K, lin.N, n_begin);
        }
        return;
    }
    if (k_bf16_gemm_v2_ != nullptr && M >= 128 && lin.N > 512) {
        l0_.launch(k_bf16_gemm_v2_, (uint32_t)((lin.N + 255) / 256), (uint32_t)((M + 255) / 256), 1,
                   512u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K, 8);
    } else {
        l0_.launch(k_bf16_gemm_fast_, (uint32_t)((lin.N + 63) / 64), (uint32_t)((M + 63) / 64), 1,
                   128u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K);
    }
}

void Lfm3Engine::launch_lm_head(void* norm_in, void* logits_out, int lm_M) {
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    if (use_int8_lmh_) {
        const uint32_t nwg = (uint32_t)((V + 127) / 128);
        for (int r0 = 0; r0 < lm_M; r0 += 8) {
            const int rm = std::min(8, lm_M - r0);
            void* x_r = static_cast<uint16_t*>(norm_in) + (size_t)r0 * H;
            void* lg_r = static_cast<float*>(logits_out) + (size_t)r0 * V;
            void* mv_r = static_cast<float*>(d_wg_max_val_) + (size_t)r0 * nwg;
            void* mi_r = static_cast<int*>(d_wg_max_idx_) + (size_t)r0 * nwg;
            l0_.launch(k_lm_head_i8_row_, nwg, 1, 1, 128, 1, 1,
                       x_r, lm_head_i8_w_, lm_head_i8_sc_, lg_r, mv_r, mi_r, rm, V, H);
        }
        return;
    }
    l0_.launch(k_lm_head_xmx_, (uint32_t)((V + 127) / 128), (uint32_t)((lm_M + 15) / 16), 1,
               64u, 1, 1, norm_in, lm_head_, logits_out, lm_M, V, H, 0.0f);
}

void Lfm3Engine::enqueue_step_body(int M, bool compute_lm_head, void* logits_ptr, bool want_topk) {
    const int H = cfg_.hidden_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int gqa = Hq / Hkv;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const float emb_scale = 1.0f;

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);
    l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_hidden_, layers_[0].operator_norm, d_norm_, H, cfg_.rms_norm_eps);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[(size_t)l];
        auto project = [&](const char* name, const Lfm3Linear& lin, auto launch) {
            l0_.ts_project(M, l, name, [&] { return (size_t)lin.N * (size_t)lin.K * 2; }, launch);
        };
        if (lw.is_attention) {
            project("qkv_proj", lw.qkv_proj, [&] { launch_dense_linear(lw.qkv_proj, d_norm_, d_qkv_, M); });
            project("attn_gate", lw.attn_gate, [&] { launch_dense_linear(lw.attn_gate, d_norm_, d_attn_gate_, M); });
            void* invf = lw.is_sliding ? d_inv_freq_sliding_ : d_inv_freq_full_;
            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, (uint32_t)(D / 2), 1, 1,
                       d_qkv_, d_positions_, invf, lw.q_norm, lw.k_norm,
                       d_q_, lw.k_cache, lw.v_cache, Hq, Hkv, D, 1, cfg_.rms_norm_eps);
            const int sw = lw.is_sliding ? cfg_.sliding_window : 0;
            if (M > max_decode_batch_) {
                if (!lw.is_sliding) {
                    l0_.launch(k_attn_pre_xmx_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale);
                } else {
                    l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hq, 1, 128, 1, 1,
                               d_q_, lw.k_cache, lw.v_cache, d_positions_, d_attn_out_,
                               M, Hq, Hkv, D, sw, 0, attn_scale);
                }
            } else {
                // Fixed split geometry: full attention always 32, sliding attention always 1.
                const int ns = lw.is_sliding ? 1 : 32;
                l0_.launch(k_attn_dec_, (uint32_t)ns, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(std::max(8, gqa) * 16), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_positions_, d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, ns, sw, max_seq_, attn_scale);
                if (ns > 1) {
                    l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, (uint32_t)D, 1, 1,
                               d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, ns);
                }
            }
            const int qn = Hq * D;
            l0_.launch(k_attn_gate_mul_, (uint32_t)((qn + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_attn_out_, d_attn_gate_, d_attn_out_, Hq, D);
            project("o_proj", lw.o_proj, [&] { launch_dense_linear(lw.o_proj, d_attn_out_, d_o_out_, M); });
        } else {
            project("conv_in", lw.conv_in, [&] { launch_dense_linear(lw.conv_in, d_norm_, d_conv_bcx_, M); });
            l0_.launch(k_conv_prefill_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_conv_bcx_, lw.conv_w, lw.conv_state, d_positions_, d_conv_y_,
                       M, H, cfg_.conv_kernel_size, cfg_.conv_kernel_size - 1);
            l0_.launch(k_conv_state_update_, (uint32_t)((H + 255) / 256), 1, 1, 256, 1, 1,
                       d_conv_bcx_, lw.conv_state, d_positions_, M, H, cfg_.conv_kernel_size, cfg_.conv_kernel_size - 1);
            project("conv_out", lw.conv_out, [&] { launch_dense_linear(lw.conv_out, d_conv_y_, d_o_out_, M); });
        }

        l0_.launch(k_sandwich_fused_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_o_out_, lw.post_operator_norm, d_hidden_, lw.ffn_norm, d_norm_, H, cfg_.rms_norm_eps);
        project("mlp_gate_up", lw.mlp_gate_up, [&] { launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, M); });
        l0_.launch(k_silu_mul_, (uint32_t)((cfg_.intermediate_size + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
        project("mlp_down", lw.mlp_down, [&] { launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, M); });
        void* next_norm = (l + 1 < cfg_.num_layers) ? layers_[(size_t)l + 1].operator_norm : final_norm_;
        l0_.launch(k_sandwich_fused_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_mlp_out_, lw.post_ffn_norm, d_hidden_, next_norm, d_norm_, H, cfg_.rms_norm_eps);

        if (!aux_tap_layers_.empty()) {
            for (size_t ti = 0; ti < aux_tap_layers_.size(); ++ti) {
                if (aux_tap_layers_[ti] == l) {
                    l0_.launch(k_copy_taps_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                               d_hidden_, d_aux_taps_, H, (int)ti, (int)aux_tap_layers_.size());
                }
            }
        }
    }

    if (!compute_lm_head) return;
    const int lm_M = (M <= max_decode_batch_) ? M : 1;
    const int row0 = (M <= max_decode_batch_) ? 0 : (M - 1);
    void* lm_norm = static_cast<uint16_t*>(d_norm_) + (size_t)row0 * H;
    void* lm_out = logits_ptr ? logits_ptr : d_logits_;
    const size_t head_begin = l0_.ts_cursor_;
    launch_lm_head(lm_norm, lm_out, lm_M);
    if (M == 1 && l0_.ts_mbu_active()) {
        const size_t bytes = use_int8_lmh_
            ? size_t(cfg_.vocab_size) * (size_t(H) + sizeof(float))
            : size_t(cfg_.vocab_size) * (size_t)H * 2;
        l0_.ts_mbu_.push_back({head_begin, l0_.ts_cursor_, "lm_head", bytes});
    }
    if (!use_int8_lmh_) {
        l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)lm_M, 1, 256, 1, 1,
                   lm_out, d_wg_max_val_, d_wg_max_idx_, cfg_.vocab_size, num_lm_wg_);
    }
    const int argmax_wg = use_int8_lmh_ ? ((cfg_.vocab_size + 127) / 128) : num_lm_wg_;
    l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_out_tok_, argmax_wg);
    if (want_topk) {
        constexpr int tk_k = 64;
        constexpr int tk_wg = 128;
        l0_.launch(k_topk_s1_, (uint32_t)tk_wg, (uint32_t)lm_M, 1, 256, 1, 1,
                   lm_out, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, tk_k, tk_wg);
        l0_.launch(k_topk_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   tk_wg * tk_k, tk_k, cfg_.vocab_size);
    }
}

ze_command_list_handle_t Lfm3Engine::get_or_record_graph(int M, bool topk) {
    ze_command_list_handle_t& slot = topk ? graph_verify_topk_[M] : graph_verify_[M];
    if (slot) return slot;
    auto cl = l0_.begin_record();
    try {
        l0_.h2d(d_tok_ids_, h_graph_tok_, (size_t)M * sizeof(int));
        l0_.h2d(d_positions_, h_graph_pos_, (size_t)M * sizeof(int));
        enqueue_step_body(M, true, d_logits_, topk);
        l0_.d2h(h_graph_out_, d_out_tok_, (size_t)M * sizeof(int));
        if (topk) {
            l0_.d2h(h_topk_val_, d_topk_val_, (size_t)M * 64 * sizeof(float));
            l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)M * 64 * sizeof(int));
        }
        l0_.end_record(cl);
    } catch (...) {
        l0_.abort_record();
        try { l0_.destroy_recorded(cl); } catch (...) {}
        throw;
    }
    slot = cl;
    return cl;
}

ze_command_list_handle_t Lfm3Engine::get_or_record_mass_graph(int M, float temperature) {
    if (graph_mass_temp_ != temperature) {
        for (auto& cl : graph_verify_mass_) {
            if (cl) { l0_.destroy_recorded(cl); cl = nullptr; }
        }
        graph_mass_temp_ = temperature;
        graph_mass_ready_ = false;
        graph_mass_rows_ = 0;
    }
    ze_command_list_handle_t& slot = graph_verify_mass_[M];
    if (slot) return slot;
    auto cl = l0_.begin_record();
    try {
        l0_.h2d(d_tok_ids_, h_graph_tok_, (size_t)M * sizeof(int));
        l0_.h2d(d_positions_, h_graph_pos_, (size_t)M * sizeof(int));
        enqueue_step_body(M, true, d_logits_, true);
        l0_.d2h(h_graph_out_, d_out_tok_, (size_t)M * sizeof(int));
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)M * 64 * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)M * 64 * sizeof(int));
        constexpr int K = 64, num_wg = GpuTop64Mass::kMassWorkGroups;
        for (int r = 0; r < M; ++r) {
            void* logits_row = static_cast<float*>(d_logits_) + (size_t)r * cfg_.vocab_size;
            void* top_row = static_cast<float*>(d_topk_val_) + (size_t)r * K;
            void* mpart_row = static_cast<float*>(d_mass_part_) + (size_t)r * (2 * num_wg);
            void* mass_row = static_cast<float*>(d_mass_) + (size_t)r * 2;
            l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                       logits_row, top_row, mpart_row, cfg_.vocab_size, temperature);
            l0_.launch(k_mass_s2_, 1, 1, 1, 256, 1, 1, mpart_row, mass_row, num_wg);
        }
        l0_.d2h(h_mass_, d_mass_, (size_t)M * 2 * sizeof(float));
        l0_.end_record(cl);
    } catch (...) {
        l0_.abort_record();
        try { l0_.destroy_recorded(cl); } catch (...) {}
        throw;
    }
    slot = cl;
    return cl;
}

void Lfm3Engine::forward_batch(const int* tok_ids, const int* positions, int M,
                               int* out_next_tokens, bool compute_lm_head,
                               float* dump_last_logits, bool want_topk, float verify_mass_temp) {
    graph_topk64_valid_ = false;
    graph_topk64_rows_ = 0;
    graph_mass_ready_ = false;
    graph_mass_rows_ = 0;
    if (M < 1 || M > max_batch_) throw std::runtime_error("LFM3 forward M out of range");
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) throw std::runtime_error("LFM3 token id out of range");
        if (positions[i] < 0 || positions[i] >= max_seq_) throw std::runtime_error("LFM3 position out of range");
        if (i && positions[i] != positions[i - 1] + 1) throw std::runtime_error("LFM3 positions must be contiguous");
    }

    if (use_graph_replay_ && !l0_.ts_enabled_ && M <= max_decode_batch_ && compute_lm_head) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        for (int i = 0; i < M; ++i) {
            h_graph_tok_[i] = tok_ids[i];
            h_graph_pos_[i] = positions[i];
        }
        const bool use_mass_graph = want_topk && verify_mass_temp > 0.0f &&
                                    !xe2::env_flag_on("XE_LFM3_NO_MASS_GRAPH");
        ze_command_list_handle_t cl = use_mass_graph ? get_or_record_mass_graph(M, verify_mass_temp)
                                                     : get_or_record_graph(M, want_topk);
        l0_.execute_recorded(cl);
        if (use_mass_graph) {
            graph_mass_ready_ = true;
            graph_mass_rows_ = M;
            graph_mass_temp_ = verify_mass_temp;
            graph_topk64_valid_ = true;
            graph_topk64_rows_ = M;
        } else {
            graph_topk64_valid_ = want_topk;
            graph_topk64_rows_ = want_topk ? M : 0;
        }
        if (out_next_tokens) for (int i = 0; i < M; ++i) out_next_tokens[i] = h_graph_out_[i];
        if (dump_last_logits) {
            l0_.d2h(dump_last_logits, static_cast<float*>(d_logits_) + (size_t)(M - 1) * cfg_.vocab_size,
                    (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }

    const int rslot = (host_ring_idx_++ & 255) * max_batch_;
    auto t_ts0 = std::chrono::steady_clock::now();
    if (l0_.ts_enabled_) l0_.ts_begin();
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < M; ++i) { ht[i] = tok_ids[i]; hp[i] = positions[i]; }
    l0_.h2d(d_tok_ids_, ht, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));
    imm_dirty_ = true;
    enqueue_step_body(M, compute_lm_head, compute_lm_head ? d_logits_ : nullptr, want_topk);
    if (!compute_lm_head) {
        if (l0_.ts_enabled_) {
            l0_.sync();
            const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
            char tag[64];
            std::snprintf(tag, sizeof(tag), "lfm3 M=%d pos0=%d", M, positions[0]);
            l0_.ts_dump(tag, wms);
        }
        return;
    }
    const int lm_M = (M <= max_decode_batch_) ? M : 1;
    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)lm_M * sizeof(int));
    if (want_topk) {
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)lm_M * 64 * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)lm_M * 64 * sizeof(int));
    }
    if (dump_last_logits) {
        l0_.d2h(dump_last_logits, static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * cfg_.vocab_size,
                (size_t)cfg_.vocab_size * sizeof(float));
    }
    l0_.sync();
    imm_dirty_ = false;
    if (l0_.ts_enabled_) {
        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
        char tag[64];
        std::snprintf(tag, sizeof(tag), "lfm3 M=%d pos0=%d", M, positions[0]);
        l0_.ts_dump(tag, wms);
    }
    graph_topk64_valid_ = want_topk;
    graph_topk64_rows_ = want_topk ? lm_M : 0;
    if (out_next_tokens) {
        if (M <= max_decode_batch_) for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
        else out_next_tokens[M - 1] = h_out_tok_[0];
    }
}

void Lfm3Engine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > max_logits_rows_ || K < 1 || K > 64) throw std::runtime_error("LFM3 read_topk invalid rows/K");
    if (!graph_topk64_valid_ || rows > graph_topk64_rows_) {
        constexpr int tk_k = 64;
        constexpr int tk_wg = 128;
        l0_.launch(k_topk_s1_, (uint32_t)tk_wg, (uint32_t)rows, 1, 256, 1, 1,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, tk_k, tk_wg);
        l0_.launch(k_topk_s2_, (uint32_t)rows, 1, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   tk_wg * tk_k, tk_k, cfg_.vocab_size);
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)rows * 64 * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)rows * 64 * sizeof(int));
        l0_.sync();
    }
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < K; ++k) {
            out_val[(size_t)r * K + k] = h_topk_val_[(size_t)r * 64 + k];
            out_idx[(size_t)r * K + k] = h_topk_idx_[(size_t)r * 64 + k];
        }
    }
}

void Lfm3Engine::read_logits_row(int row, float* dst) {
    if (row < 0 || row >= max_logits_rows_) throw std::runtime_error("LFM3 read_logits_row out of range");
    l0_.d2h(dst, static_cast<const float*>(d_logits_) + (size_t)row * (size_t)cfg_.vocab_size,
            (size_t)cfg_.vocab_size * sizeof(float));
    l0_.sync();
}

void Lfm3Engine::read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out) {
    if (rows < 1 || rows > max_logits_rows_) throw std::runtime_error("LFM3 top64 rows out of range");
    constexpr int K = 64;
    if (graph_mass_ready_ && rows <= graph_mass_rows_ && temperature == graph_mass_temp_) {
        for (int r = 0; r < rows; ++r) {
            std::memcpy(out[r].val, h_topk_val_ + (size_t)r * K, K * sizeof(float));
            std::memcpy(out[r].idx, h_topk_idx_ + (size_t)r * K, K * sizeof(int));
            out[r].mass = h_mass_[(size_t)r * 2];
            out[r].row_has_nan = h_mass_[(size_t)r * 2 + 1] != 0.0f;
        }
        return;
    }
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    const bool topk_cached = graph_topk64_valid_ && rows <= graph_topk64_rows_;
    if (!topk_cached) {
        constexpr int tk_k = 64;
        constexpr int tk_wg = 128;
        l0_.launch(k_topk_s1_, (uint32_t)tk_wg, (uint32_t)rows, 1, 256, 1, 1,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, tk_k, tk_wg);
        l0_.launch(k_topk_s2_, (uint32_t)rows, 1, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   tk_wg * tk_k, tk_k, cfg_.vocab_size);
    }
    for (int r = 0; r < rows; ++r) {
        void* logits_row = static_cast<float*>(d_logits_) + (size_t)r * cfg_.vocab_size;
        void* top_row = static_cast<float*>(d_topk_val_) + (size_t)r * K;
        void* mpart_row = static_cast<float*>(d_mass_part_) + (size_t)r * (2 * num_wg);
        void* mass_row = static_cast<float*>(d_mass_) + (size_t)r * 2;
        l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                   logits_row, top_row, mpart_row, cfg_.vocab_size, temperature);
        l0_.launch(k_mass_s2_, 1, 1, 1, 256, 1, 1,
                   mpart_row, mass_row, num_wg);
    }
    if (!topk_cached) {
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)rows * K * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)rows * K * sizeof(int));
    }
    l0_.d2h(h_mass_, d_mass_, (size_t)rows * 2 * sizeof(float));
    l0_.sync();
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < K; ++k) {
            out[r].val[k] = h_topk_val_[(size_t)r * K + k];
            out[r].idx[k] = h_topk_idx_[(size_t)r * K + k];
        }
        out[r].mass = h_mass_[(size_t)r * 2];
        out[r].row_has_nan = h_mass_[(size_t)r * 2 + 1] != 0.0f;
    }
}

void Lfm3Engine::read_top64_and_mass_row(int row, float temperature, GpuTop64Mass& out) {
    if (row != 0) throw std::runtime_error("LFM3 row-wise top64 reads are row 0 only in the serial engine");
    read_top64_and_mass_batch(1, temperature, &out);
}

void Lfm3Engine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    read_top64_and_mass_row(0, temperature, out);
}

} // namespace xe2
