#include "qwen3_hybrid_model.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <set>
#include <stdexcept>

namespace xe2 {

namespace {

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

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

void check_tensor(const TensorView& tv, const std::string& name,
                  const char* dtype, std::initializer_list<int64_t> shape) {
    if (tv.dtype != dtype) {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name +
                                 ": expected " + dtype + ", got " + tv.dtype);
    }
    if (tv.shape.size() != shape.size()) {
        throw std::runtime_error("Fail-closed rank mismatch for " + name);
    }
    size_t idx = 0, elem = 1;
    for (int64_t s : shape) {
        if (tv.shape[idx] != s) {
            throw std::runtime_error("Fail-closed shape mismatch for " + name +
                                     " dim " + std::to_string(idx) + ": expected " +
                                     std::to_string(s) + ", got " + std::to_string(tv.shape[idx]));
        }
        elem *= (size_t)s;
        ++idx;
    }
    size_t bpe = (tv.dtype == "F32" || tv.dtype == "I32") ? 4 :
                 (tv.dtype == "BF16" || tv.dtype == "F16" || tv.dtype == "I16") ? 2 : 1;
    if (tv.nbytes != elem * bpe) {
        throw std::runtime_error("Fail-closed byte-size mismatch for " + name);
    }
}

void* upload_bf16(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name + ": expected BF16, got " + tv.dtype);
    }
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems || tv.nbytes != expected_elems * 2) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name);
    }
    void* dev = l0.alloc_device(tv.nbytes, 64);
    l0.h2d(dev, tv.data, tv.nbytes);
    return dev;
}

void* upload_as_f32(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems) {
    const auto& tv = st.get(name);
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name);
    }
    std::vector<float> tmp(expected_elems);
    if (tv.dtype == "F32") {
        if (tv.nbytes != expected_elems * 4) throw std::runtime_error("Byte size mismatch for " + name);
        std::memcpy(tmp.data(), tv.data, tv.nbytes);
    } else if (tv.dtype == "BF16") {
        if (tv.nbytes != expected_elems * 2) throw std::runtime_error("Byte size mismatch for " + name);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) tmp[i] = bf16_to_f32_host(src[i]);
    } else {
        throw std::runtime_error("Fail-closed unsupported dtype for " + name + ": " + tv.dtype);
    }
    void* dev = l0.alloc_device(expected_elems * sizeof(float), 64);
    l0.h2d(dev, tmp.data(), expected_elems * sizeof(float));
    l0.sync();
    return dev;
}

Q3PackedLinear load_fused_linear(L0Runtime& l0, const SafetensorsStore& st, StagingBuf& stage,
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

    Q3PackedLinear out;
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

Qwen3HybridEngine::Qwen3HybridEngine(L0Runtime& l0, const std::string& kernel_dir,
                                     const std::string& model_dir, int max_seq)
    : l0_(l0), max_seq_(max_seq) {
    auto t0 = std::chrono::steady_clock::now();
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir);
    alloc_scratch_and_kv();
    reset_state();
    record_m1_graphs();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    int n_gdn = 0, n_full = 0;
    for (bool b : cfg_.is_linear) { if (b) ++n_gdn; else ++n_full; }
    std::printf("[qwen3_hybrid] Loaded %d layers (%d GDN + %d FullAttn, H=%d, I=%d, V=%d, max_seq=%d) in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.num_layers, n_gdn, n_full, cfg_.hidden_size, cfg_.intermediate_size,
                cfg_.vocab_size, max_seq_, ms, l0_.alloc_device_bytes_ / 1073741824.0);
}

void Qwen3HybridEngine::load_kernels(const std::string& kernel_dir) {
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_gdn_ = l0_.load_module(kernel_dir, "qwen3_gdn", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_dec_ = l0_.load_module(kernel_dir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_xmx_ = l0_.load_module(kernel_dir, "hf_int4_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");

    k_embed_           = l0_.get_kernel(mod_xe2_, "embed_lookup_scale_bf16");
    k_res_add_         = l0_.get_kernel(mod_xe2_, "residual_add_bf16");
    k_attn_dec_        = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d256");
    k_attn_pre_        = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_bf16_d256");
    k_attn_s2_         = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_stage2");
    k_silu_mul_        = l0_.get_kernel(mod_xe2_, "silu_mul_bf16");
    k_lm_head_         = l0_.get_kernel(mod_xe2_, "lm_head_bf16_gemv_softcap");
    k_argmax_s2_       = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");

    k_rmsnorm_1pw_     = l0_.get_kernel(mod_gdn_, "qwen3_rmsnorm_1pw_bf16");
    k_add_rmsnorm_1pw_ = l0_.get_kernel(mod_gdn_, "qwen3_add_rmsnorm_1pw_bf16");
    k_gdn_conv_        = l0_.get_kernel(mod_gdn_, "qwen3_gdn_conv_silu_bf16");
    k_gdn_step_        = l0_.get_kernel(mod_gdn_, "qwen3_gdn_step_f32");
    k_gdn_norm_gate_   = l0_.get_kernel(mod_gdn_, "qwen3_gdn_norm_gate_bf16");
    k_qkv_gate_rope_   = l0_.get_kernel(mod_gdn_, "qwen3_qkv_gate_norm_rope_store_bf16");
    k_attn_gate_mul_   = l0_.get_kernel(mod_gdn_, "qwen3_attn_gate_mul_bf16");

    for (int m = 1; m <= 8; ++m) {
        k_dec128_[m] = l0_.get_kernel(mod_dec_, "hf_decode_fused_m" + std::to_string(m));
        k_dec64_[m]  = l0_.get_kernel(mod_dec_, "hf_decode_fused_had64_m" + std::to_string(m));
    }
    k_fwht128_actq_ = l0_.get_kernel(mod_xmx_, "fused_fwht128_actq");
    k_fwht64_actq_  = l0_.get_kernel(mod_xmx_, "fused_fwht64_actq");
    k_dpas_m16_sk4_ = l0_.get_kernel(mod_xmx_, "hf_dpas_m16_sk4");
    k_dpas_m32_sk4_ = l0_.get_kernel(mod_xmx_, "hf_dpas_m32_sk4");
    k_dpas_m64_     = l0_.get_kernel(mod_xmx_, "hf_dpas_m64_n16_wg16");
    k_dpas_m128_wg8_ = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16_wg8");
    k_dpas_m128_    = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16");
}

void Qwen3HybridEngine::load_config_and_weights(const std::string& model_dir) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);
    const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;

    cfg_.model_type          = root.has("model_type") ? root.at("model_type").as_str() : "qwen3_5";
    cfg_.hidden_size         = (int)tc.at("hidden_size").as_int();
    cfg_.intermediate_size   = (int)tc.at("intermediate_size").as_int();
    cfg_.num_layers          = (int)tc.at("num_hidden_layers").as_int();
    cfg_.num_heads           = (int)tc.at("num_attention_heads").as_int();
    cfg_.num_kv_heads        = (int)tc.at("num_key_value_heads").as_int();
    cfg_.head_dim            = (int)tc.at("head_dim").as_int();
    cfg_.vocab_size          = (int)tc.at("vocab_size").as_int();
    cfg_.rms_norm_eps        = (float)tc.at("rms_norm_eps").as_double(1e-6);
    cfg_.tie_word_embeddings = tc.has("tie_word_embeddings") ? tc.at("tie_word_embeddings").as_bool() : false;
    cfg_.attn_output_gate    = tc.has("attn_output_gate") ? tc.at("attn_output_gate").as_bool() : true;

    double prf = tc.has("partial_rotary_factor") ? tc.at("partial_rotary_factor").as_double(0.25) : 0.25;
    if (tc.has("rope_parameters")) {
        const auto& rp = tc.at("rope_parameters");
        if (rp.has("rope_theta")) cfg_.rope_theta = rp.at("rope_theta").as_double(10000000.0);
        if (rp.has("partial_rotary_factor")) prf = rp.at("partial_rotary_factor").as_double(prf);
    } else if (tc.has("rope_theta")) {
        cfg_.rope_theta = tc.at("rope_theta").as_double(10000000.0);
    }
    cfg_.rotary_dim = (int)std::llround(cfg_.head_dim * prf);

    cfg_.gdn_num_k_heads = (int)tc.at("linear_num_key_heads").as_int();
    cfg_.gdn_k_head_dim  = (int)tc.at("linear_key_head_dim").as_int();
    cfg_.gdn_num_v_heads = (int)tc.at("linear_num_value_heads").as_int();
    cfg_.gdn_v_head_dim  = (int)tc.at("linear_value_head_dim").as_int();
    cfg_.gdn_conv_kernel = (int)tc.at("linear_conv_kernel_dim").as_int(4);

    cfg_.is_linear.clear();
    for (const auto& lt : tc.at("layer_types").arr) {
        std::string s = lt.as_str();
        if (s == "linear_attention") cfg_.is_linear.push_back(true);
        else if (s == "full_attention") cfg_.is_linear.push_back(false);
        else throw std::runtime_error("Fail-closed unknown layer_type: " + s);
    }
    if ((int)cfg_.is_linear.size() != cfg_.num_layers) {
        throw std::runtime_error("layer_types length mismatch with num_hidden_layers");
    }

    // Fail-closed compiled-kernel geometry invariants (ADR-006)
    if (cfg_.hidden_size <= 0 || cfg_.intermediate_size <= 0 || cfg_.num_layers <= 0 ||
        cfg_.head_dim != 256 || cfg_.rotary_dim != 64 || !cfg_.attn_output_gate ||
        cfg_.gdn_k_head_dim != 128 || cfg_.gdn_v_head_dim != 128 || cfg_.gdn_conv_kernel != 4 ||
        (cfg_.gdn_num_v_heads % cfg_.gdn_num_k_heads) != 0 ||
        (cfg_.num_heads % cfg_.num_kv_heads) != 0 || (cfg_.num_heads / cfg_.num_kv_heads) > 16) {
        throw std::runtime_error("Unsupported Qwen3Hybrid geometry for compiled kernels (ADR-006)");
    }

    c_qkv_ = 2 * cfg_.gdn_num_k_heads * cfg_.gdn_k_head_dim + cfg_.gdn_num_v_heads * cfg_.gdn_v_head_dim;

    // Fail-closed quantization_config validation (DNR-014 + ADR-006)
    const auto& qc = root.at("quantization_config");
    std::string qm = qc.at("quant_method").as_str();
    if (qm != "hf_int4_g16" && qm != "xebit" && qm != "xebit4") {
        throw std::runtime_error("Unsupported quant_method (fail-closed): " + qm);
    }
    if (qc.at("layout").as_str() != "xe2_dpas_native_v1") {
        throw std::runtime_error("Unsupported layout (require xe2_dpas_native_v1): " + qc.at("layout").as_str());
    }
    if (qc.at("group_size").as_int() != 16) {
        throw std::runtime_error("Unsupported group_size (require 16)");
    }
    if (qc.at("hadamard_block").as_int() != 128) {
        throw std::runtime_error("Unsupported hadamard_block (require 128)");
    }
    if (qc.at("rotation").as_str() != "Had128NoPerm") {
        throw std::runtime_error("Unsupported rotation (require Had128NoPerm)");
    }
    cfg_.had_seed = (uint64_t)qc.at("had_seed").as_int(101);

    // Pre-upload fail-closed VRAM budget check (ADR-006 §3)
    {
        int n_gdn = 0, n_full = 0;
        for (bool b : cfg_.is_linear) { if (b) ++n_gdn; else ++n_full; }
        auto lin_b = [](size_t K, size_t N) -> size_t {
            return (K / 8) * N * 4 + (K / 64) * N * 2 + N * 8; // incl optional bias_corr
        };
        size_t H = (size_t)cfg_.hidden_size, I = (size_t)cfg_.intermediate_size;
        size_t hv_d = (size_t)cfg_.gdn_num_v_heads * cfg_.gdn_v_head_dim;
        size_t gdn_l = lin_b(H, (size_t)c_qkv_ + hv_d) + lin_b(H, (size_t)2 * cfg_.gdn_num_v_heads)
                     + lin_b(hv_d, H) + lin_b(H, 2 * I) + lin_b(I, H);
        size_t qkvg_n = (size_t)cfg_.num_heads * 2 * cfg_.head_dim + (size_t)2 * cfg_.num_kv_heads * cfg_.head_dim;
        size_t full_l = lin_b(H, qkvg_n) + lin_b((size_t)cfg_.num_heads * cfg_.head_dim, H)
                      + lin_b(H, 2 * I) + lin_b(I, H);
        size_t emb_b = (size_t)cfg_.vocab_size * H * 2 * (cfg_.tie_word_embeddings ? 1 : 2);
        size_t est_w = (size_t)n_gdn * gdn_l + (size_t)n_full * full_l + emb_b;
        size_t est_gdn = (size_t)n_gdn * ((size_t)cfg_.gdn_num_v_heads * 128 * 128 * 4 + 16ULL * c_qkv_ * 2);
        size_t est_kv = (size_t)n_full * 2ULL * (size_t)max_seq_ * cfg_.num_kv_heads * cfg_.head_dim * 2ULL;
        l0_.check_vram_budget(est_w + est_gdn + est_kv + (384ULL << 20), "Qwen3Hybrid-XeBit4 (weights + GDN + KV + scratch)");
    }

    // Generate & upload Hadamard sign vectors (verify SHA-256 when sign_sha256_by_k is present)
    std::set<int> needed_k = {
        cfg_.hidden_size,
        cfg_.gdn_num_v_heads * cfg_.gdn_v_head_dim,
        cfg_.num_heads * cfg_.head_dim,
        cfg_.intermediate_size,
    };
    if (qc.has("sign_sha256_by_k")) {
        for (const auto& kv : qc.at("sign_sha256_by_k").obj) {
            size_t parsed = 0;
            int K = std::stoi(kv.first, &parsed);
            if (parsed != kv.first.size() || K <= 0 || K % 64 != 0) {
                throw std::runtime_error("Invalid sign_sha256_by_k key: " + kv.first);
            }
            auto signs = make_hadamard_signs(K, cfg_.had_seed, kv.second.as_str(), true);
            void* d_s = l0_.alloc_device(signs.size(), 64);
            l0_.h2d(d_s, signs.data(), signs.size());
            l0_.sync();
            signs_by_k_[K] = d_s;
        }
    }
    for (int K : needed_k) {
        if (signs_by_k_.count(K)) continue;
        if (K % 64 != 0) throw std::runtime_error("K not divisible by 64: " + std::to_string(K));
        auto signs = make_hadamard_signs(K, cfg_.had_seed, "", false);
        void* d_s = l0_.alloc_device(signs.size(), 64);
        l0_.h2d(d_s, signs.data(), signs.size());
        l0_.sync();
        signs_by_k_[K] = d_s;
    }

    SafetensorsStore st;
    st.open_dir(model_dir);

    std::string pfx = st.has("model.language_model.embed_tokens.weight") ? "model.language_model" : "model";
    const size_t H = (size_t)cfg_.hidden_size;
    const size_t V = (size_t)cfg_.vocab_size;
    embed_tokens_ = upload_bf16(l0_, st, pfx + ".embed_tokens.weight", V * H);
    lm_head_ = cfg_.tie_word_embeddings
             ? embed_tokens_
             : upload_bf16(l0_, st, "lm_head.weight", V * H);
    final_norm_ = upload_bf16(l0_, st, pfx + ".norm.weight", H);

    // Precompute FP32 partial RoPE inv_freq[32] matching vLLM rotary_embedding/base.py
    {
        int half_rot = cfg_.rotary_dim / 2; // 32
        std::vector<float> inv_f(half_rot);
        for (int i = 0; i < half_rot; ++i) {
            inv_f[i] = 1.0f / std::pow((float)cfg_.rope_theta, (float)(2 * i) / (float)cfg_.rotary_dim);
        }
        d_inv_freq_ = l0_.alloc_device((size_t)half_rot * sizeof(float), 64);
        l0_.h2d(d_inv_freq_, inv_f.data(), (size_t)half_rot * sizeof(float));
        l0_.sync();
    }

    int hv_d = cfg_.gdn_num_v_heads * cfg_.gdn_v_head_dim;
    int qkv_gate_n = cfg_.num_heads * 2 * cfg_.head_dim + 2 * cfg_.num_kv_heads * cfg_.head_dim;
    int o_k = cfg_.num_heads * cfg_.head_dim;

    StagingBuf stage(l0_, 128ULL * 1024 * 1024);
    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        lw.is_linear = cfg_.is_linear[l];
        std::string lp = pfx + ".layers." + std::to_string(l);
        lw.input_layernorm          = upload_bf16(l0_, st, lp + ".input_layernorm.weight", H);
        lw.post_attention_layernorm = upload_bf16(l0_, st, lp + ".post_attention_layernorm.weight", H);

        if (lw.is_linear) {
            lw.in_proj_qkvz = load_fused_linear(l0_, st, stage,
                {lp + ".linear_attn.in_proj_qkv", lp + ".linear_attn.in_proj_z"},
                128, cfg_.hidden_size, c_qkv_ + hv_d);
            lw.in_proj_ab = load_fused_linear(l0_, st, stage,
                {lp + ".linear_attn.in_proj_a", lp + ".linear_attn.in_proj_b"},
                128, cfg_.hidden_size, 2 * cfg_.gdn_num_v_heads);
            lw.gdn_out_proj = load_fused_linear(l0_, st, stage,
                {lp + ".linear_attn.out_proj"}, 128, hv_d, cfg_.hidden_size);
            {
                const auto& tc = st.get(lp + ".linear_attn.conv1d.weight");
                if (tc.shape.size() != 3 || tc.shape[0] != c_qkv_ || tc.shape[1] != 1 || tc.shape[2] != 4)
                    throw std::runtime_error("Unexpected conv1d.weight shape on " + lp);
                const auto& ta = st.get(lp + ".linear_attn.A_log");
                if (ta.shape.size() != 1 || ta.shape[0] != cfg_.gdn_num_v_heads)
                    throw std::runtime_error("Unexpected A_log shape on " + lp);
                const auto& td = st.get(lp + ".linear_attn.dt_bias");
                if (td.shape.size() != 1 || td.shape[0] != cfg_.gdn_num_v_heads)
                    throw std::runtime_error("Unexpected dt_bias shape on " + lp);
                const auto& tn = st.get(lp + ".linear_attn.norm.weight");
                if (tn.shape.size() != 1 || tn.shape[0] != cfg_.gdn_v_head_dim)
                    throw std::runtime_error("Unexpected linear_attn.norm.weight shape on " + lp);
            }
            lw.conv1d_w   = upload_bf16(l0_, st, lp + ".linear_attn.conv1d.weight", (size_t)c_qkv_ * 4);
            lw.A_log      = upload_as_f32(l0_, st, lp + ".linear_attn.A_log", (size_t)cfg_.gdn_num_v_heads);
            lw.dt_bias    = upload_as_f32(l0_, st, lp + ".linear_attn.dt_bias", (size_t)cfg_.gdn_num_v_heads);
            lw.gdn_norm_w = upload_bf16(l0_, st, lp + ".linear_attn.norm.weight", (size_t)cfg_.gdn_v_head_dim);
        } else {
            lw.q_norm = upload_bf16(l0_, st, lp + ".self_attn.q_norm.weight", (size_t)cfg_.head_dim);
            lw.k_norm = upload_bf16(l0_, st, lp + ".self_attn.k_norm.weight", (size_t)cfg_.head_dim);
            lw.qkv_gate_proj = load_fused_linear(l0_, st, stage,
                {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"},
                128, cfg_.hidden_size, qkv_gate_n);
            lw.attn_o_proj = load_fused_linear(l0_, st, stage,
                {lp + ".self_attn.o_proj"}, 128, o_k, cfg_.hidden_size);
        }

        lw.mlp_gate_up = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, 128, cfg_.hidden_size, 2 * cfg_.intermediate_size);
        lw.mlp_down = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.down_proj"}, 128, cfg_.intermediate_size, cfg_.hidden_size);
    }
    l0_.sync();
    st.close_all();
}

void Qwen3HybridEngine::alloc_scratch_and_kv() {
    size_t kv_per_full = (size_t)max_seq_ * cfg_.num_kv_heads * cfg_.head_dim * sizeof(uint16_t);
    size_t s_per_gdn   = (size_t)cfg_.gdn_num_v_heads * 128 * 128 * sizeof(float);
    size_t ring_per_gdn = 16ULL * c_qkv_ * sizeof(uint16_t);
    size_t save_per_gdn = (size_t)max_decode_batch_ * (c_qkv_ + 2 * cfg_.gdn_num_v_heads) * sizeof(uint16_t);

    size_t state_bytes = 0;
    for (const auto& lw : layers_) {
        if (lw.is_linear) state_bytes += s_per_gdn + ring_per_gdn + save_per_gdn;
        else state_bytes += 2ULL * kv_per_full;
    }
    size_t est_scratch = (size_t)max_decode_batch_ * cfg_.vocab_size * sizeof(float) + (256ULL << 20);
    l0_.check_vram_budget(state_bytes + est_scratch, "Qwen3Hybrid-XeBit4 (GDN + KV + scratch)");

    for (auto& lw : layers_) {
        if (lw.is_linear) {
            lw.S_state      = l0_.alloc_device(s_per_gdn, 64);
            lw.conv_ring    = l0_.alloc_device(ring_per_gdn, 64);
            lw.raw_qkv_save = l0_.alloc_device((size_t)max_decode_batch_ * c_qkv_ * 2, 64);
            lw.ab_save      = l0_.alloc_device((size_t)max_decode_batch_ * 2 * cfg_.gdn_num_v_heads * 2, 64);
        } else {
            lw.k_cache = l0_.alloc_device(kv_per_full, 64);
            lw.v_cache = l0_.alloc_device(kv_per_full, 64);
        }
    }

    size_t M = (size_t)max_batch_;
    size_t H = (size_t)cfg_.hidden_size;
    size_t I = (size_t)cfg_.intermediate_size;
    size_t hv_d = (size_t)cfg_.gdn_num_v_heads * cfg_.gdn_v_head_dim;
    size_t qkvg_n = (size_t)cfg_.num_heads * 2 * cfg_.head_dim + (size_t)2 * cfg_.num_kv_heads * cfg_.head_dim;
    size_t q_n = (size_t)cfg_.num_heads * cfg_.head_dim;
    size_t max_k = std::max({H, I, hv_d, q_n});

    d_dummy_     = l0_.alloc_device(64, 64);
    d_tok_ids_   = l0_.alloc_device(M * sizeof(int), 64);
    d_positions_ = l0_.alloc_device(M * sizeof(int), 64);
    d_hidden_    = l0_.alloc_device(M * H * 2, 64);
    d_norm_      = l0_.alloc_device(M * H * 2, 64);
    d_qkvz_      = l0_.alloc_device(M * (c_qkv_ + hv_d) * 2, 64);
    d_qkv_conv_  = l0_.alloc_device(M * c_qkv_ * 2, 64);
    d_ab_        = l0_.alloc_device(M * 2 * cfg_.gdn_num_v_heads * 2, 64);
    d_gdn_o_     = l0_.alloc_device(M * hv_d * 2, 64);
    d_gdn_y_     = l0_.alloc_device(M * hv_d * 2, 64);
    d_qkv_gate_  = l0_.alloc_device(M * qkvg_n * 2, 64);
    d_q_         = l0_.alloc_device(M * q_n * 2, 64);
    d_gate_      = l0_.alloc_device(M * q_n * 2, 64);
    d_attn_out_  = l0_.alloc_device(M * q_n * 2, 64);
    d_mid_o_     = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.num_heads * max_splits_ * cfg_.head_dim * 4, 64);
    d_mid_ml_    = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.num_heads * max_splits_ * 2 * 4, 64);
    d_o_out_     = l0_.alloc_device(M * H * 2, 64);
    d_mlp_gu_    = l0_.alloc_device(M * 2 * I * 2, 64);
    d_mlp_act_   = l0_.alloc_device(M * I * 2, 64);
    d_mlp_out_   = l0_.alloc_device(M * H * 2, 64);

    num_lm_wg_    = (cfg_.vocab_size + 7) / 8;
    d_wg_max_val_ = l0_.alloc_device((size_t)max_decode_batch_ * num_lm_wg_ * sizeof(float), 64);
    d_wg_max_idx_ = l0_.alloc_device((size_t)max_decode_batch_ * num_lm_wg_ * sizeof(int), 64);
    d_out_tok_    = l0_.alloc_device((size_t)max_decode_batch_ * sizeof(int), 64);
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

void Qwen3HybridEngine::reset_state() {
    size_t s_bytes = (size_t)cfg_.gdn_num_v_heads * 128 * 128 * sizeof(float);
    size_t r_bytes = 16ULL * c_qkv_ * sizeof(uint16_t);
    for (auto& lw : layers_) {
        if (lw.is_linear) {
            l0_.memset_zero(lw.S_state, s_bytes);
            l0_.memset_zero(lw.conv_ring, r_bytes);
        }
    }
    l0_.sync();
    imm_dirty_ = false;
}

void Qwen3HybridEngine::launch_dense_linear(const Q3PackedLinear& lin, void* x, void* out, int M) {
    void* signs = signs_by_k_.at(lin.K);
    // True worst-case INT32 bound for unpack_k32_s8: |w| <= 128 ((nib-8)*u, u<=16), |x_i8| <= 127
    // => max 16,256 per K element => INT32_MAX / 16,256 = 132,104. Guard at K > 131,072.
    if (M <= 8 || lin.K > 131072) {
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
    ze_kernel_handle_t k_act = (lin.had_block == 64) ? k_fwht64_actq_ : k_fwht128_actq_;
    l0_.launch(k_act, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);

    ze_kernel_handle_t k_dpas;
    int sg_m, wg_n;
    bool small_sk4 = (M <= 32);
    if (M <= 16)            { k_dpas = k_dpas_m16_sk4_;  sg_m = 16;  wg_n = 2;  }
    else if (M <= 32)       { k_dpas = k_dpas_m32_sk4_;  sg_m = 32;  wg_n = 2;  }
    else if (M <= 64)       { k_dpas = k_dpas_m64_;      sg_m = 64;  wg_n = 16; }
    else if (lin.N <= 5120) { k_dpas = k_dpas_m128_wg8_; sg_m = 128; wg_n = 8;  }
    else                    { k_dpas = k_dpas_m128_;     sg_m = 128; wg_n = 16; }

    uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
    uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
    uint32_t gy = (uint32_t)((M + sg_m - 1) / sg_m);
    int dump = 0;
    l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
               d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
               out, d_ci32_dummy_, M, lin.N, lin.K, dump);
}

void Qwen3HybridEngine::enqueue_step_body(int M, int num_splits, bool compute_lm_head,
                                          void* logits_ptr, bool is_verify) {
    const int H = cfg_.hidden_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int gqa = Hq / Hkv;
    const int Hk = cfg_.gdn_num_k_heads;
    const int Hv = cfg_.gdn_num_v_heads;
    const int hv_d = Hv * cfg_.gdn_v_head_dim;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const float emb_scale = 1.0f;

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);

    int commit_flag = is_verify ? 0 : 1;
    int save_flag   = is_verify ? 1 : 0;

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }

        if (lw.is_linear) {
            launch_dense_linear(lw.in_proj_qkvz, d_norm_, d_qkvz_, M);
            void* ab_dst = is_verify ? lw.ab_save : d_ab_;
            launch_dense_linear(lw.in_proj_ab, d_norm_, ab_dst, M);

            l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv_ + 255) / 256), 1, 1, 256, 1, 1,
                       d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_,
                       is_verify ? lw.raw_qkv_save : d_dummy_,
                       d_positions_, M, c_qkv_, c_qkv_ + hv_d, commit_flag, save_flag);

            int write_out = 1;
            l0_.launch(k_gdn_step_, (uint32_t)Hv, (uint32_t)(cfg_.gdn_v_head_dim / 8), 1, 128, 1, 1,
                       d_qkv_conv_, ab_dst, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                       M, Hk, Hv, commit_flag, write_out);

            l0_.launch(k_gdn_norm_gate_, (uint32_t)Hv, (uint32_t)M, 1, 128, 1, 1,
                       d_gdn_o_, d_qkvz_, lw.gdn_norm_w, d_gdn_y_, c_qkv_, Hv, cfg_.rms_norm_eps);

            launch_dense_linear(lw.gdn_out_proj, d_gdn_y_, d_o_out_, M);
        } else {
            launch_dense_linear(lw.qkv_gate_proj, d_norm_, d_qkv_gate_, M);

            l0_.launch(k_qkv_gate_rope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 128, 1, 1,
                       d_qkv_gate_, d_positions_, d_inv_freq_, lw.q_norm, lw.k_norm,
                       d_q_, d_gate_, lw.k_cache, lw.v_cache, Hq, Hkv, cfg_.rms_norm_eps);

            if (M > max_decode_batch_) {
                l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hq, 1, 128, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_positions_, d_attn_out_,
                           M, Hq, Hkv, D, 0, 0, attn_scale);
            } else {
                l0_.launch(k_attn_dec_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_positions_,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, num_splits, 0, 0, attn_scale);
                if (num_splits > 1) {
                    l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                               d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, num_splits);
                }
            }

            l0_.launch(k_attn_gate_mul_, (uint32_t)((Hq * D + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_attn_out_, d_gate_, Hq * D);

            launch_dense_linear(lw.attn_o_proj, d_attn_out_, d_o_out_, M);
        }

        l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_hidden_, d_o_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);

        launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, M);
        l0_.launch(k_silu_mul_, (uint32_t)((cfg_.intermediate_size + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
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
    l0_.launch(k_add_rmsnorm_1pw_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               lm_hid, lm_mlp, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    float softcap = 0.0f;
    l0_.launch(k_lm_head_, (uint32_t)num_lm_wg_, 1, 1, 128, 1, 1,
               d_norm_, lm_head_, logits_ptr, d_wg_max_val_, d_wg_max_idx_,
               lm_M, cfg_.vocab_size, H, softcap);
    l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
}

void Qwen3HybridEngine::record_m1_graphs() {
    const int ns[6] = {1, 8, 16, 32, 64, 128};
    for (int b = 0; b < 6; ++b) {
        auto cl = l0_.begin_record();
        l0_.h2d(d_tok_ids_,   h_graph_tok_, sizeof(int));
        l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
        enqueue_step_body(1, ns[b], true, d_logits_, false);
        l0_.d2h(h_graph_out_, d_out_tok_, sizeof(int));
        l0_.end_record(cl);
        graph_m1_[b] = cl;
    }
}

void Qwen3HybridEngine::commit_gdn_state(int pos0, int n_commit) {
    if (n_commit <= 0 || n_commit > max_decode_batch_) {
        throw std::runtime_error("commit_gdn_state n_commit out of range");
    }
    int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* hp = h_positions_ + rslot;
    hp[0] = pos0;
    l0_.h2d(d_positions_, hp, sizeof(int));

    const int Hk = cfg_.gdn_num_k_heads;
    const int Hv = cfg_.gdn_num_v_heads;
    int commit_ring = 1, save_raw = 0, commit_state = 1, write_out = 0;

    for (const auto& lw : layers_) {
        if (!lw.is_linear) continue;
        l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv_ + 255) / 256), 1, 1, 256, 1, 1,
                   lw.raw_qkv_save, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_dummy_,
                   d_positions_, n_commit, c_qkv_, c_qkv_, commit_ring, save_raw);
        l0_.launch(k_gdn_step_, (uint32_t)Hv, (uint32_t)(cfg_.gdn_v_head_dim / 8), 1, 128, 1, 1,
                   d_qkv_conv_, lw.ab_save, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                   n_commit, Hk, Hv, commit_state, write_out);
    }
    l0_.sync();
    imm_dirty_ = false;
}

void Qwen3HybridEngine::forward_batch(const int* tok_ids, const int* positions, int M,
                                      int* out_next_tokens, bool compute_lm_head,
                                      float* dump_last_logits, bool is_verify) {
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("Qwen3HybridEngine::forward_batch M out of range [1..128]");
    }
    if (is_verify && M > max_decode_batch_) {
        throw std::runtime_error("Qwen3HybridEngine verify requires M <= 8");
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

    if (use_graph_replay_ && M == 1 && compute_lm_head && !is_verify) {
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
    enqueue_step_body(M, num_splits, compute_lm_head, logits_ptr, is_verify);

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

} // namespace xe2
