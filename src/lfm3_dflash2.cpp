// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "lfm3_dflash2.hpp"
#include "xefitq_v4_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <limits>
#include <span>
#include <stdexcept>

namespace xe2 {
namespace {

inline float lfm3df_bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t lfm3df_f2bf(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

void need_shape(const TensorView& tv, const char* name, std::initializer_list<int64_t> shape) {
    if (tv.dtype != "BF16" || tv.shape.size() != shape.size()) {
        throw std::runtime_error(std::string("LFM3 DFlash2 expected BF16 tensor ") + name);
    }
    size_t i = 0;
    for (int64_t d : shape) {
        if (d >= 0 && tv.shape[i] != d) {
            throw std::runtime_error(std::string("LFM3 DFlash2 shape mismatch at ") + name);
        }
        ++i;
    }
}

// Loads a candidate_selector tensor at BF16 or int8_g128 (99.02% recall contract).
// Dequantizes int8_g128 on host at load time into BF16 so chain selection remains exact.
bool load_selector_bf16_or_int8_g128(const SafetensorsStore& st, const std::string& name,
                                     int rows, int cols, std::vector<uint16_t>& out, bool& used_i8) {
    if (XeFitqV4Linear::has_layer(st, name)) {
        throw std::runtime_error("LFM3 DFlash2 fail-closed: candidate_selector '" + name +
                                 "' must remain BF16 or int8_g128 (XeFITQ forbidden on selector)");
    }
    if (st.has(name)) {
        const auto& tv = st.get(name);
        need_shape(tv, name.c_str(), {rows, cols});
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        out.assign(p, p + tv.nbytes / 2);
        used_i8 = false;
        return true;
    }
    const std::string q_key = st.has(name + ".int8") ? (name + ".int8")
                            : (st.has(name + ".qweight") ? (name + ".qweight") : std::string{});
    const std::string s_key = st.has(name + ".scale") ? (name + ".scale")
                            : (st.has(name + ".scales") ? (name + ".scales") : std::string{});
    if (q_key.empty() || s_key.empty()) return false;
    const auto& tv_q = st.get(q_key);
    const auto& tv_s = st.get(s_key);
    if (tv_q.dtype != "I8" || tv_q.nbytes != (size_t)rows * (size_t)cols) {
        throw std::runtime_error("LFM3 DFlash2 int8_g128 selector qweight mismatch at " + q_key);
    }
    constexpr int kGroup = 128;
    const int n_groups = (cols + kGroup - 1) / kGroup;
    std::vector<int8_t> q(tv_q.nbytes);
    st.read_tensor(tv_q, q.data());
    std::vector<float> scales((size_t)rows * (size_t)n_groups, 1.0f);
    if (tv_s.dtype == "F32" && tv_s.nbytes == scales.size() * sizeof(float)) {
        st.read_tensor(tv_s, scales.data());
    } else if (tv_s.dtype == "F16" && tv_s.nbytes == scales.size() * sizeof(uint16_t)) {
        std::vector<uint16_t> s16(scales.size());
        st.read_tensor(tv_s, s16.data());
        for (size_t i = 0; i < s16.size(); ++i) scales[i] = xefitq_v4_fp16_to_f32(s16[i]);
    } else if (tv_s.dtype == "BF16" && tv_s.nbytes == scales.size() * sizeof(uint16_t)) {
        std::vector<uint16_t> s16(scales.size());
        st.read_tensor(tv_s, s16.data());
        for (size_t i = 0; i < s16.size(); ++i) scales[i] = lfm3df_bf2f(s16[i]);
    } else {
        throw std::runtime_error("LFM3 DFlash2 int8_g128 selector scale mismatch at " + s_key);
    }
    out.resize((size_t)rows * (size_t)cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const float sc = scales[(size_t)r * (size_t)n_groups + (size_t)(c / kGroup)];
            out[(size_t)r * (size_t)cols + (size_t)c] = lfm3df_f2bf((float)q[(size_t)r * (size_t)cols + (size_t)c] * sc);
        }
    }
    used_i8 = true;
    return true;
}

void* upload_tensor_bf16(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                         std::initializer_list<int64_t> shape) {
    const auto& tv = st.get(name);
    need_shape(tv, name.c_str(), shape);
    void* dev = l0.alloc_device(tv.nbytes, 64);
    l0.h2d(dev, tv.data, tv.nbytes);
    return dev;
}

std::vector<uint16_t> matrix_rows(const TensorView& tv) {
    const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
    return std::vector<uint16_t>(p, p + tv.nbytes / 2);
}

// DFlash2 stores draft Q/K in interleaved rotary order. Permute output rows (and the matching
// q/k RMSNorm channels) once on load into the NeoX order consumed by q4df_qkv_norm_rope_bf16:
// [even0..even63, odd0..odd63] independently per head.
void permute_rows_interleaved_to_neox(std::vector<uint16_t>& w, int rows, int cols, int head_dim) {
    if (rows % head_dim != 0) throw std::runtime_error("LFM3 DFlash2 Q/K row count is not a head_dim multiple");
    std::vector<uint16_t> out(w.size());
    for (int base = 0; base < rows; base += head_dim) {
        for (int i = 0; i < head_dim / 2; ++i) {
            std::memcpy(out.data() + (size_t)(base + i) * cols,
                        w.data() + (size_t)(base + 2 * i) * cols, (size_t)cols * 2);
            std::memcpy(out.data() + (size_t)(base + head_dim / 2 + i) * cols,
                        w.data() + (size_t)(base + 2 * i + 1) * cols, (size_t)cols * 2);
        }
    }
    w.swap(out);
}

std::vector<uint16_t> permute_vec_interleaved_to_neox(const TensorView& tv, int head_dim) {
    if (tv.dtype != "BF16" || tv.shape.size() != 1 || tv.shape[0] != head_dim) {
        throw std::runtime_error("LFM3 DFlash2 expected per-head BF16 q/k norm [128]");
    }
    std::vector<uint16_t> x(reinterpret_cast<const uint16_t*>(tv.data),
                            reinterpret_cast<const uint16_t*>(tv.data) + head_dim);
    std::vector<uint16_t> out((size_t)head_dim);
    for (int i = 0; i < head_dim / 2; ++i) {
        out[(size_t)i] = x[(size_t)(2 * i)];
        out[(size_t)(head_dim / 2 + i)] = x[(size_t)(2 * i + 1)];
    }
    return out;
}

void* upload_host(L0Runtime& l0, const std::vector<uint16_t>& host) {
    void* dev = l0.alloc_device(host.size() * 2, 64);
    l0.h2d(dev, host.data(), host.size() * 2);
    l0.sync();
    return dev;
}

Lfm3Linear upload_matrix(L0Runtime& l0, std::vector<uint16_t> host, int N, int K) {
    if ((int64_t)host.size() != (int64_t)N * K) throw std::runtime_error("LFM3 DFlash2 fused matrix size mismatch");
    return {upload_host(l0, host), K, N};
}

std::vector<uint16_t> load_mat(const SafetensorsStore& st, const std::string& name, int N, int K, bool neox, int head_dim) {
    const auto& tv = st.get(name);
    need_shape(tv, name.c_str(), {N, K});
    auto w = matrix_rows(tv);
    if (neox) permute_rows_interleaved_to_neox(w, N, K, head_dim);
    return w;
}

void append_rows(std::vector<uint16_t>& dst, const std::vector<uint16_t>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

} // namespace

struct Lfm3DFlash2Drafter::XeFitqState {
    XeFitqDetectResult detect{};
    bool selector_int8_g128 = false;
};

Lfm3DFlash2Drafter::~Lfm3DFlash2Drafter() = default;

Lfm3DFlash2Drafter::Lfm3DFlash2Drafter(Lfm3Engine& target, const std::string& kernel_dir, const std::string& draft_dir)
    : target_(target), l0_(target.l0_), use_graph_(target.use_graph_replay_) {
    load_kernels(kernel_dir);
    // The config is needed for the trained draft cap before layer KV allocation.
    {
        std::ifstream cifs(draft_dir + "/config.json");
        if (!cifs) throw std::runtime_error("Cannot open " + draft_dir + "/config.json");
        const std::string ctxt((std::istreambuf_iterator<char>(cifs)), std::istreambuf_iterator<char>());
        cfg_ = parse_lfm3_dflash2_config_json(ctxt, target_.cfg_);
    }
    ring_cap_ = std::min(target_.max_seq_, cfg_.max_position_embeddings);
    window_ = ring_cap_ + cfg_.block_size;
    load_config_and_weights(draft_dir);
    alloc_scratch();
    target_.enable_aux_taps(cfg_.target_layer_ids);
    l0_.sync();
    std::printf("[lfm3-dflash2] Loaded BF16 drafter (selector=%s): layers=%d block=%d taps=%zu ring=%d | GPU alloc: %.2f GiB\n",
                (xefitq_ && xefitq_->selector_int8_g128) ? "int8_g128" : "BF16",
                cfg_.num_layers, cfg_.block_size, cfg_.target_layer_ids.size(), ring_cap_,
                l0_.alloc_device_bytes_ / 1073741824.0);
}

void Lfm3DFlash2Drafter::load_kernels(const std::string& kernel_dir) {
    mod_df2_ = l0_.load_module(kernel_dir, "qwen3_dflash2",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4df_ = l0_.load_module(kernel_dir, "qwen4_dflash2",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    k_rmsnorm_     = l0_.get_kernel(mod_df2_, "dflash2_rmsnorm_plain_bf16");
    k_add_rmsnorm_ = l0_.get_kernel(mod_df2_, "dflash2_add_rmsnorm_plain_bf16");
    k_gconv_       = l0_.get_kernel(mod_df2_, "dflash2_grouped_conv_bf16");
    k_ctx_kv_      = l0_.get_kernel(mod_df2_, "dflash2_ctx_kv_norm_rope_store_bf16");
    k_qkv_rope_    = l0_.get_kernel(mod_q4df_, "q4df_qkv_norm_rope_bf16");
    k_blk_attn_    = l0_.get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_bf16");
    k_attn_merge_  = l0_.get_kernel(mod_q4df_, "q4df_attn_merge_bf16");
    k_topk16_s1_   = l0_.get_kernel(mod_q4df_, "q4df_topk16_s1");
    k_topk16_s2_   = l0_.get_kernel(mod_q4df_, "q4df_topk16_s2");
}

void Lfm3DFlash2Drafter::load_config_and_weights(const std::string& draft_dir) {
    std::ifstream ifs(draft_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + draft_dir + "/config.json");
    const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    cfg_ = parse_lfm3_dflash2_config_json(txt, target_.cfg_);
    if (cfg_.mask_token_id != target_.cfg_.pad_token_id)
        throw std::runtime_error("LFM3 DFlash2 mask token mismatch");

    SafetensorsStore st;
    st.open_dir(draft_dir);
    const XeFitqDetectResult det = detect_xefitq_format_or_throw(st);
    const bool has_i8_sel = st.has("candidate_selector.predecessor_codebook.int8") ||
                            st.has("candidate_selector.predecessor_codebook.qweight") ||
                            st.has("candidate_selector.hidden_projection.weight.int8");
    if (det.tag == QuantFormatTag::XeFitqV4 || det.tag == QuantFormatTag::XeFitqV4p1) {
        throw std::runtime_error("LFM3 DFlash2 fail-closed: drafter backbone must remain BF16 with BF16/int8_g128 selector (ndiff=0)");
    }
    if (!has_i8_sel && st.num_tensors() != 81) {
        throw std::runtime_error("LFM3 DFlash2 tensor count mismatch: got " + std::to_string(st.num_tensors()) + ", want 81");
    }

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int V = cfg_.vocab_size;
    const int D = cfg_.head_dim;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int qn = Hq * D;
    const int kvn = Hkv * D;
    const int G = H / cfg_.conv_group_size;
    const int convN = 2 * cfg_.conv_kernel_size * G;
    const size_t ntap = cfg_.target_layer_ids.size();

    fc_weight_     = upload_tensor_bf16(l0_, st, "fc.weight", {H, (int64_t)ntap * H});
    hidden_norm_w_ = upload_tensor_bf16(l0_, st, "hidden_norm.weight", {H});
    final_norm_w_  = upload_tensor_bf16(l0_, st, "norm.weight", {H});
    {
        bool hp_i8 = false, pred_i8 = false, succ_i8 = false;
        std::vector<uint16_t> h_hp;
        if (!load_selector_bf16_or_int8_g128(st, "candidate_selector.hidden_projection.weight", cfg_.selector_rank, H, h_hp, hp_i8)) {
            throw std::runtime_error("LFM3 DFlash2 missing candidate_selector.hidden_projection.weight");
        }
        sel_hidden_proj_ = upload_host(l0_, h_hp);
        if (!load_selector_bf16_or_int8_g128(st, "candidate_selector.predecessor_codebook", V, cfg_.selector_rank, h_pred_cb_, pred_i8)) {
            throw std::runtime_error("LFM3 DFlash2 missing candidate_selector.predecessor_codebook");
        }
        if (!load_selector_bf16_or_int8_g128(st, "candidate_selector.successor_codebook", V, cfg_.selector_rank, h_succ_cb_, succ_i8)) {
            throw std::runtime_error("LFM3 DFlash2 missing candidate_selector.successor_codebook");
        }
        if (hp_i8 || pred_i8 || succ_i8) {
            xefitq_ = std::make_unique<XeFitqState>();
            xefitq_->detect = det;
            xefitq_->selector_int8_g128 = true;
        }
    }

    layers_.resize((size_t)cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[(size_t)l];
        const std::string lp = "layers." + std::to_string(l);
        lw.input_layernorm = upload_tensor_bf16(l0_, st, lp + ".input_layernorm.weight", {H});
        lw.post_attention_layernorm = upload_tensor_bf16(l0_, st, lp + ".post_attention_layernorm.weight", {H});
        lw.attn_base_kernel = upload_tensor_bf16(l0_, st, lp + ".attention_conv.base_kernel", {2, 2, H});
        lw.mlp_base_kernel = upload_tensor_bf16(l0_, st, lp + ".mlp_conv.base_kernel", {2, 2, H});

        lw.attn_conv_proj = upload_matrix(l0_, load_mat(st, lp + ".attention_conv.kernel_projection.weight", convN, H, false, D), convN, H);
        lw.mlp_conv_proj  = upload_matrix(l0_, load_mat(st, lp + ".mlp_conv.kernel_projection.weight", convN, H, false, D), convN, H);

        auto q = load_mat(st, lp + ".self_attn.q_proj.weight", qn, H, true, D);
        auto k = load_mat(st, lp + ".self_attn.k_proj.weight", kvn, H, true, D);
        auto v = load_mat(st, lp + ".self_attn.v_proj.weight", kvn, H, false, D);
        std::vector<uint16_t> qkv;
        qkv.reserve((size_t)(qn + 2 * kvn) * H);
        append_rows(qkv, q); append_rows(qkv, k); append_rows(qkv, v);
        lw.qkv_proj = upload_matrix(l0_, std::move(qkv), qn + 2 * kvn, H);
        std::vector<uint16_t> kv;
        kv.reserve((size_t)(2 * kvn) * H);
        append_rows(kv, k); append_rows(kv, v);
        lw.kv_proj_ctx = upload_matrix(l0_, std::move(kv), 2 * kvn, H);
        lw.o_proj = upload_matrix(l0_, load_mat(st, lp + ".self_attn.out_proj.weight", H, qn, false, D), H, qn);
        {
            auto qnw = permute_vec_interleaved_to_neox(st.get(lp + ".self_attn.q_layernorm.weight"), D);
            auto knw = permute_vec_interleaved_to_neox(st.get(lp + ".self_attn.k_layernorm.weight"), D);
            lw.q_norm = upload_host(l0_, qnw);
            lw.k_norm = upload_host(l0_, knw);
        }

        auto w1 = load_mat(st, lp + ".mlp.w1.weight", I, H, false, D);
        auto w3 = load_mat(st, lp + ".mlp.w3.weight", I, H, false, D);
        std::vector<uint16_t> gu;
        gu.reserve((size_t)2 * I * H);
        append_rows(gu, w1); append_rows(gu, w3);
        lw.mlp_gate_up = upload_matrix(l0_, std::move(gu), 2 * I, H);
        lw.mlp_down = upload_matrix(l0_, load_mat(st, lp + ".mlp.w2.weight", H, I, false, D), H, I);

        const size_t kv_bytes = (size_t)ring_cap_ * Hkv * D * 2;
        lw.k_cache = l0_.alloc_device(kv_bytes, 64);
        lw.v_cache = l0_.alloc_device(kv_bytes, 64);
    }

    std::vector<float> invf(64);
    for (int i = 0; i < 64; ++i) invf[(size_t)i] = 1.0f / std::pow((float)cfg_.rope_theta, (float)(2 * i) / 128.0f);
    d_inv_freq_ = l0_.alloc_device(64 * sizeof(float), 64);
    l0_.h2d(d_inv_freq_, invf.data(), 64 * sizeof(float));
    l0_.sync();
    st.close_all();
}

void Lfm3DFlash2Drafter::alloc_scratch() {
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int B = cfg_.block_size;
    const int V = cfg_.vocab_size;
    const int S = 32;
    const int chunk_cap = target_.max_batch_;

    d_fc_out_  = l0_.alloc_device((size_t)chunk_cap * H * 2, 64);
    d_ctx_norm_= l0_.alloc_device((size_t)chunk_cap * H * 2, 64);
    d_ctx_kv_  = l0_.alloc_device((size_t)chunk_cap * 2 * Hkv * D * 2, 64);

    d_h_          = l0_.alloc_device((size_t)B * H * 2, 64);
    d_norm_       = l0_.alloc_device((size_t)B * H * 2, 64);
    d_conv_coeff_ = l0_.alloc_device((size_t)B * 512 * 2, 64);
    d_conv_out_   = l0_.alloc_device((size_t)B * H * 2, 64);
    d_qkv_        = l0_.alloc_device((size_t)B * (Hq + 2 * Hkv) * D * 2, 64);
    d_q_          = l0_.alloc_device((size_t)B * Hq * D * 2, 64);
    d_kb_         = l0_.alloc_device((size_t)B * Hkv * D * 2, 64);
    d_vb_         = l0_.alloc_device((size_t)B * Hkv * D * 2, 64);
    d_attn_part_o_  = l0_.alloc_device((size_t)B * Hq * S * D * sizeof(float), 64);
    d_attn_part_ml_ = l0_.alloc_device((size_t)B * Hq * S * 2 * sizeof(float), 64);
    d_attn_out_   = l0_.alloc_device((size_t)B * Hq * D * 2, 64);
    d_o_out_      = l0_.alloc_device((size_t)B * H * 2, 64);
    d_mlp_gu_     = l0_.alloc_device((size_t)B * 2 * I * 2, 64);
    d_mlp_act_    = l0_.alloc_device((size_t)B * I * 2, 64);
    d_mlp_out_    = l0_.alloc_device((size_t)B * H * 2, 64);
    d_logits_     = l0_.alloc_device((size_t)(B - 1) * V * sizeof(float), 64);
    const int nchunks = (V + 1023) / 1024;
    d_topk_part_val_ = l0_.alloc_device((size_t)(B - 1) * nchunks * 16 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device((size_t)(B - 1) * nchunks * 16 * sizeof(int), 64);
    d_cand_val_ = l0_.alloc_device((size_t)(B - 1) * cfg_.selector_top_k * sizeof(float), 64);
    d_cand_idx_ = l0_.alloc_device((size_t)(B - 1) * cfg_.selector_top_k * sizeof(int), 64);
    d_sel_hproj_ = l0_.alloc_device((size_t)(B - 1) * cfg_.selector_rank * 2, 64);
    d_anchor_ = static_cast<int*>(l0_.alloc_device(2 * sizeof(int), 64));
    d_block_ids_ = static_cast<int*>(l0_.alloc_device((size_t)B * sizeof(int), 64));
    h_anchor_ = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    h_block_ids_ = static_cast<int*>(l0_.alloc_host((size_t)B * sizeof(int), 64));
    h_cand_val_ = static_cast<float*>(l0_.alloc_host((size_t)(B - 1) * cfg_.selector_top_k * sizeof(float), 64));
    h_cand_idx_ = static_cast<int*>(l0_.alloc_host((size_t)(B - 1) * cfg_.selector_top_k * sizeof(int), 64));
    h_sel_hproj_ = static_cast<uint16_t*>(l0_.alloc_host((size_t)(B - 1) * cfg_.selector_rank * 2, 64));
}

void Lfm3DFlash2Drafter::reset_state() {
    // Ring positions are write-before-read for every active sequence position. A reset only has to prevent a
    // stale proposal graph from being reused across unrelated sessions; KV bytes need not be zeroed.
    l0_.sync();
}

void Lfm3DFlash2Drafter::launch_linear(const Lfm3Linear& lin, void* x, void* out, int M) {
    static const bool m16_fast = [] {
        const char* v = std::getenv("XE_LFM3_M16_FAST");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (M <= 16 && m16_fast) {
        l0_.launch(target_.k_bf16_gemm_fast_, (uint32_t)((lin.N + 63) / 64), (uint32_t)((M + 63) / 64), 1,
                   128u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K);
    } else if (M <= 16) {
        l0_.launch(target_.k_linear_m16_, (uint32_t)((lin.N + 127) / 128), (uint32_t)((M + 15) / 16), 1,
                   64u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K, 1.0f);
    } else {
        l0_.launch(target_.k_bf16_gemm_fast_, (uint32_t)((lin.N + 63) / 64), (uint32_t)((M + 63) / 64), 1,
                   128u, 1, 1, x, lin.bf16_w, out, M, lin.N, lin.K);
    }
}

void Lfm3DFlash2Drafter::enqueue_ingest_chunk(int pos0, int n_ctx) {
    const int H = cfg_.hidden_size;
    const int Hkv = cfg_.num_kv_heads;
    const int fc_K = (int)cfg_.target_layer_ids.size() * H;

    launch_linear({fc_weight_, fc_K, H}, target_.d_aux_taps_, d_fc_out_, n_ctx);
    l0_.launch(k_rmsnorm_, (uint32_t)n_ctx, 1, 1, 256, 1, 1,
               d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, cfg_.rms_norm_eps);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[(size_t)l];
        launch_linear(lw.kv_proj_ctx, d_ctx_norm_, d_ctx_kv_, n_ctx);
        l0_.launch(k_ctx_kv_, (uint32_t)Hkv, (uint32_t)n_ctx, 1, 64, 1, 1,
                   d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                   pos0, Hkv, ring_cap_, cfg_.rms_norm_eps);
    }
}

void Lfm3DFlash2Drafter::ingest_context(int pos0, int n_ctx) {
    if (n_ctx <= 0) return;
    if (n_ctx > ring_cap_) {
        throw std::runtime_error("LFM3 DFlash2 ingest chunk exceeds draft ring capacity");
    }
    // forward() writes taps for the rows it was given. Sessions ingest every forward chunk before launching
    // the next one, so one call never exceeds the target tap plane capacity.
    if (n_ctx > target_.max_batch_) {
        throw std::runtime_error("LFM3 DFlash2 ingest chunk exceeds target tap plane capacity");
    }
    enqueue_ingest_chunk(pos0, n_ctx);
    l0_.sync();
}

void Lfm3DFlash2Drafter::enqueue_propose() {
    const int B = cfg_.block_size;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int pre_side = 0;
    const int post_side = 1;
    const int causal = 0;
    const int S = 32;
    const float scale = 1.0f / std::sqrt((float)D);

    target_.launch_embed(d_block_ids_, d_h_, B);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[(size_t)l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }

        launch_linear(lw.attn_conv_proj, d_norm_, d_conv_coeff_, B);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_norm_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_, B, H, cfg_.conv_group_size, pre_side);
        launch_linear(lw.qkv_proj, d_conv_out_, d_qkv_, B);
        l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                   d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_, d_anchor_, Hq, Hkv, cfg_.rms_norm_eps);
        l0_.launch(k_blk_attn_, 4u, (uint32_t)S, 1, 256, 1, 1,
                   d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_, d_anchor_,
                   B, Hq, Hkv, window_, ring_cap_, causal, scale);
        l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                   d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, S);
        launch_linear(lw.o_proj, d_attn_out_, d_o_out_, B);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_o_out_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_, B, H, cfg_.conv_group_size, post_side);
        l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_h_, d_conv_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);

        launch_linear(lw.mlp_conv_proj, d_norm_, d_conv_coeff_, B);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_norm_, d_conv_coeff_, lw.mlp_base_kernel, d_conv_out_, B, H, cfg_.conv_group_size, pre_side);
        launch_linear(lw.mlp_gate_up, d_conv_out_, d_mlp_gu_, B);
        l0_.launch(target_.k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)B, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, I);
        launch_linear(lw.mlp_down, d_mlp_act_, d_o_out_, B);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, d_conv_out_, B, H, cfg_.conv_group_size, post_side);

        void* next_norm = (l + 1 < cfg_.num_layers) ? layers_[(size_t)l + 1].input_layernorm : final_norm_w_;
        l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_h_, d_conv_out_, next_norm, d_norm_, H, cfg_.rms_norm_eps);
    }

    // Rows 1..15 are the fifteen prediction slots. Row zero is the verified anchor embedding.
    void* h_pred = static_cast<uint16_t*>(d_norm_) + H;
    const int rows = B - 1;
    target_.launch_lm_head(h_pred, d_logits_, rows);
    const int nchunks = (cfg_.vocab_size + 1023) / 1024;
    l0_.launch(k_topk16_s1_, (uint32_t)((nchunks + 3) / 4), (uint32_t)rows, 1, 64, 1, 1,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, nchunks);
    l0_.launch(k_topk16_s2_, 1, (uint32_t)rows, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, nchunks, cfg_.selector_top_k);
    launch_linear({sel_hidden_proj_, H, cfg_.selector_rank}, h_pred, d_sel_hproj_, rows);
}

void Lfm3DFlash2Drafter::finish_select(int* draft15_out) {
    const int rows = cfg_.block_size - 1;
    const int K = cfg_.selector_top_k;
    int prev = h_anchor_[1];
    for (int e = 0; e < rows; ++e) {
        const int tok = lfm3_select_next_candidate(
            prev, e,
            std::span<const int>(h_cand_idx_ + (size_t)e * K, (size_t)K),
            std::span<const float>(h_cand_val_ + (size_t)e * K, (size_t)K),
            h_pred_cb_.data(), h_succ_cb_.data(), h_sel_hproj_,
            cfg_.selector_rank, cfg_.vocab_size, cfg_.prediction_tokens, lfm3df_bf2f);
        if (tok < 0) throw std::runtime_error("LFM3 DFlash2 selector produced no valid candidate");
        draft15_out[e] = tok;
        prev = tok;
    }
}

void Lfm3DFlash2Drafter::propose(int anchor_tok, int anchor_pos, int* draft15_out) {
    if (anchor_tok < 0 || anchor_tok >= cfg_.vocab_size) throw std::runtime_error("LFM3 DFlash2 anchor token out of range");
    if (anchor_pos < 0 || anchor_pos + cfg_.block_size > ring_cap_) {
        throw std::runtime_error("LFM3 DFlash2 insufficient draft positions at sequence tail");
    }
    if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
    h_anchor_[0] = anchor_pos;
    h_anchor_[1] = anchor_tok;
    h_block_ids_[0] = anchor_tok;
    for (int i = 1; i < cfg_.block_size; ++i) h_block_ids_[i] = cfg_.mask_token_id;

    if (use_graph_ && !l0_.ts_enabled_) {
        if (!graph_propose_) {
            auto cl = l0_.begin_record();
            try {
                l0_.h2d(d_anchor_, h_anchor_, 2 * sizeof(int));
                l0_.h2d(d_block_ids_, h_block_ids_, (size_t)cfg_.block_size * sizeof(int));
                enqueue_propose();
                l0_.d2h(h_cand_val_, d_cand_val_, (size_t)(cfg_.block_size - 1) * cfg_.selector_top_k * sizeof(float));
                l0_.d2h(h_cand_idx_, d_cand_idx_, (size_t)(cfg_.block_size - 1) * cfg_.selector_top_k * sizeof(int));
                l0_.d2h(h_sel_hproj_, d_sel_hproj_, (size_t)(cfg_.block_size - 1) * cfg_.selector_rank * 2);
                l0_.end_record(cl);
            } catch (...) {
                l0_.abort_record();
                try { l0_.destroy_recorded(cl); } catch (...) {}
                throw;
            }
            graph_propose_ = cl;
        }
        l0_.execute_recorded(graph_propose_);
    } else {
        l0_.h2d(d_anchor_, h_anchor_, 2 * sizeof(int));
        l0_.h2d(d_block_ids_, h_block_ids_, (size_t)cfg_.block_size * sizeof(int));
        enqueue_propose();
        l0_.d2h(h_cand_val_, d_cand_val_, (size_t)(cfg_.block_size - 1) * cfg_.selector_top_k * sizeof(float));
        l0_.d2h(h_cand_idx_, d_cand_idx_, (size_t)(cfg_.block_size - 1) * cfg_.selector_top_k * sizeof(int));
        l0_.d2h(h_sel_hproj_, d_sel_hproj_, (size_t)(cfg_.block_size - 1) * cfg_.selector_rank * 2);
        l0_.sync();
    }
    finish_select(draft15_out);
}

} // namespace xe2
