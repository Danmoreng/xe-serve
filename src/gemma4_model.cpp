#include "gemma4_model.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace xe2 {

namespace {
inline float round_f32_to_bf16_f32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

std::string read_file_str(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open file: " + path);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

// Concatenate a list of PackedLinear projections along N (output cols) into pinned host buffer, then H2D.
struct StagingBuf {
    L0Runtime& l0;
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    StagingBuf(L0Runtime& r, size_t bytes) : l0(r), cap(bytes) {
        ptr = static_cast<uint8_t*>(l0.alloc_host(bytes, 64));
    }
    void ensure(size_t bytes) {
        if (bytes > cap) {
            cap = bytes;
            ptr = static_cast<uint8_t*>(l0.alloc_host(bytes, 64));
        }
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
    size_t idx = 0;
    size_t elem = 1;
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

PackedLinear load_fused_linear(L0Runtime& l0, const SafetensorsStore& st, StagingBuf& stage,
                               const std::vector<std::string>& prefixes, int had_block,
                               int expected_K = 0, int expected_N = 0) {
    int K = 0, N_tot = 0;
    struct Part {
        const TensorView* q;
        const TensorView* u;
        const TensorView* d;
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
        if (pk % 64 != 0) {
            throw std::runtime_error("Fail-closed K not divisible by 64 for " + pfx);
        }
        check_tensor(q, pfx + ".q_pack", "I32", {pk / 8, pn});
        check_tensor(u, pfx + ".u_pack", "I16", {pk / 64, pn});
        check_tensor(d, pfx + ".d_row",  "F32", {pn});
        if (K == 0) K = pk;
        else if (K != pk) throw std::runtime_error("K mismatch in fused linear " + pfx);
        N_tot += pn;
        parts.push_back({&q, &u, &d, pn});
    }

    if (expected_K > 0 && K != expected_K) {
        throw std::runtime_error("Fail-closed K mismatch in fused linear " + prefixes[0] +
                                 ": expected " + std::to_string(expected_K) + ", got " + std::to_string(K));
    }
    if (expected_N > 0 && N_tot != expected_N) {
        throw std::runtime_error("Fail-closed N mismatch in fused linear " + prefixes[0] +
                                 ": expected " + std::to_string(expected_N) + ", got " + std::to_string(N_tot));
    }
    int q_rows = K / 8;
    int u_rows = K / 64;
    size_t q_bytes = (size_t)q_rows * N_tot * sizeof(int32_t);
    size_t u_bytes = (size_t)u_rows * N_tot * sizeof(int16_t);
    size_t d_bytes = (size_t)N_tot * sizeof(float);

    PackedLinear out;
    out.K = K;
    out.N = N_tot;
    out.had_block = had_block;
    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);

    if (parts.size() == 1) {
        l0.h2d(out.q_pack, parts[0].q->data, q_bytes);
        l0.h2d(out.u_pack, parts[0].u->data, u_bytes);
        l0.h2d(out.d_row,  parts[0].d->data, d_bytes);
        return out;
    }

    // Interleave along N into staging buffer
    stage.ensure(q_bytes + u_bytes + d_bytes);
    int32_t* q_dst = reinterpret_cast<int32_t*>(stage.ptr);
    int16_t* u_dst = reinterpret_cast<int16_t*>(stage.ptr + q_bytes);
    float*   d_dst = reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes);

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
        col_off += pt.N;
    }

    l0.h2d(out.q_pack, q_dst, q_bytes);
    l0.h2d(out.u_pack, u_dst, u_bytes);
    l0.h2d(out.d_row,  d_dst, d_bytes);
    l0.sync(); // Must sync before reusing stage buffer!
    return out;
}

PackedMoE load_moe_experts(L0Runtime& l0, const SafetensorsStore& st, StagingBuf& stage,
                           const std::string& layer_pfx, int E, int K, int N_single,
                           bool fuse_gate_up, int had_block) {
    int N_tot = fuse_gate_up ? (2 * N_single) : N_single;
    int q_rows = K / 8;
    int u_rows = K / 64;
    size_t per_e_q = (size_t)q_rows * N_tot * sizeof(int32_t);
    size_t per_e_u = (size_t)u_rows * N_tot * sizeof(int16_t);
    size_t per_e_d = (size_t)N_tot * sizeof(float);

    size_t q_bytes = (size_t)E * per_e_q;
    size_t u_bytes = (size_t)E * per_e_u;
    size_t d_bytes = (size_t)E * per_e_d;

    PackedMoE out;
    out.E = E;
    out.K = K;
    out.N = N_tot;
    out.had_block = had_block;
    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);

    // Stage in chunks of 16 experts to keep pinned RAM bounded (~32 MiB)
    const int CHUNK = 16;
    stage.ensure((size_t)CHUNK * (per_e_q + per_e_u + per_e_d));

    for (int e0 = 0; e0 < E; e0 += CHUNK) {
        int ec = std::min(CHUNK, E - e0);
        uint8_t* sq_base = stage.ptr;
        uint8_t* su_base = sq_base + (size_t)ec * per_e_q;
        uint8_t* sd_base = su_base + (size_t)ec * per_e_u;

        for (int j = 0; j < ec; ++j) {
            int e = e0 + j;
            std::string ep = layer_pfx + ".experts." + std::to_string(e);
            int32_t* qd = reinterpret_cast<int32_t*>(sq_base + (size_t)j * per_e_q);
            int16_t* ud = reinterpret_cast<int16_t*>(su_base + (size_t)j * per_e_u);
            float*   dd = reinterpret_cast<float*>(sd_base + (size_t)j * per_e_d);

            if (fuse_gate_up) {
                const auto& gq = st.get(ep + ".gate_proj.qweight");
                const auto& gu = st.get(ep + ".gate_proj.scales");
                const auto& gd = st.get(ep + ".gate_proj.scale_super");
                const auto& uq = st.get(ep + ".up_proj.qweight");
                const auto& uu = st.get(ep + ".up_proj.scales");
                const auto& ud_t = st.get(ep + ".up_proj.scale_super");
                check_tensor(gq, ep + ".gate_proj.qweight",     "I32", {q_rows, N_single});
                check_tensor(gu, ep + ".gate_proj.scales",      "I16", {u_rows, N_single});
                check_tensor(gd, ep + ".gate_proj.scale_super", "F32", {N_single});
                check_tensor(uq, ep + ".up_proj.qweight",       "I32", {q_rows, N_single});
                check_tensor(uu, ep + ".up_proj.scales",        "I16", {u_rows, N_single});
                check_tensor(ud_t, ep + ".up_proj.scale_super", "F32", {N_single});

                const int32_t* gqs = reinterpret_cast<const int32_t*>(gq.data);
                const int32_t* uqs = reinterpret_cast<const int32_t*>(uq.data);
                for (int r = 0; r < q_rows; ++r) {
                    std::memcpy(qd + (size_t)r * N_tot,            gqs + (size_t)r * N_single, (size_t)N_single * sizeof(int32_t));
                    std::memcpy(qd + (size_t)r * N_tot + N_single, uqs + (size_t)r * N_single, (size_t)N_single * sizeof(int32_t));
                }
                const int16_t* gus = reinterpret_cast<const int16_t*>(gu.data);
                const int16_t* uus = reinterpret_cast<const int16_t*>(uu.data);
                for (int r = 0; r < u_rows; ++r) {
                    std::memcpy(ud + (size_t)r * N_tot,            gus + (size_t)r * N_single, (size_t)N_single * sizeof(int16_t));
                    std::memcpy(ud + (size_t)r * N_tot + N_single, uus + (size_t)r * N_single, (size_t)N_single * sizeof(int16_t));
                }
                std::memcpy(dd,            gd.data,   (size_t)N_single * sizeof(float));
                std::memcpy(dd + N_single, ud_t.data, (size_t)N_single * sizeof(float));
            } else {
                const auto& dq = st.get(ep + ".down_proj.qweight");
                const auto& du = st.get(ep + ".down_proj.scales");
                const auto& dd_t = st.get(ep + ".down_proj.scale_super");
                check_tensor(dq, ep + ".down_proj.qweight",     "I32", {q_rows, N_single});
                check_tensor(du, ep + ".down_proj.scales",      "I16", {u_rows, N_single});
                check_tensor(dd_t, ep + ".down_proj.scale_super", "F32", {N_single});
                std::memcpy(qd, dq.data, per_e_q);
                std::memcpy(ud, du.data, per_e_u);
                std::memcpy(dd, dd_t.data, per_e_d);
            }
        }
        l0.h2d(static_cast<uint8_t*>(out.q_pack) + (size_t)e0 * per_e_q, sq_base, (size_t)ec * per_e_q);
        l0.h2d(static_cast<uint8_t*>(out.u_pack) + (size_t)e0 * per_e_u, su_base, (size_t)ec * per_e_u);
        l0.h2d(static_cast<uint8_t*>(out.d_row)  + (size_t)e0 * per_e_d, sd_base, (size_t)ec * per_e_d);
        l0.sync();
    }
    return out;
}

void* upload_raw(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                 const char* expected_dtype = "BF16", size_t expected_elems = 0) {
    const auto& tv = st.get(name);
    if (expected_dtype && tv.dtype != expected_dtype) {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name +
                                 ": expected " + expected_dtype + ", got " + tv.dtype);
    }
    if (expected_elems > 0) {
        size_t elems = 1;
        for (int64_t s : tv.shape) elems *= (size_t)s;
        if (elems != expected_elems) {
            throw std::runtime_error("Fail-closed element count mismatch for " + name +
                                     ": expected " + std::to_string(expected_elems) +
                                     ", got " + std::to_string(elems));
        }
    }
    void* dev = l0.alloc_device(tv.nbytes, 64);
    l0.h2d(dev, tv.data, tv.nbytes);
    return dev;
}

} // namespace

Gemma4Engine::Gemma4Engine(L0Runtime& l0, const std::string& kernel_dir,
                           const std::string& model_dir, int max_seq, KvDtype kv_dtype)
    : l0_(l0), max_seq_(max_seq), kv_dtype_(kv_dtype) {
    auto t0 = std::chrono::steady_clock::now();
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir);
    alloc_scratch_and_kv();
    record_m1_graphs();
    l0_.sync();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[xe2-serve] Gemma-4-26B loaded in %.2f s | VRAM allocated: %.2f GiB / %.2f GiB (max_seq=%d)\n",
                ms / 1000.0,
                l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0),
                l0_.total_vram_bytes_ / (1024.0 * 1024.0 * 1024.0),
                max_seq_);
}

void Gemma4Engine::load_kernels(const std::string& kdir) {
    mod_ops_  = l0_.load_module(kdir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_dec_  = l0_.load_module(kdir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_dpas_ = l0_.load_module(kdir, "hf_int4_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");

    k_embed_       = l0_.get_kernel(mod_ops_, "embed_lookup_scale_bf16");
    k_rmsnorm_     = l0_.get_kernel(mod_ops_, "rmsnorm_bf16");
    k_rmsnorm_add_ = l0_.get_kernel(mod_ops_, "rmsnorm_add_bf16");
    k_qkv_rope_    = l0_.get_kernel(mod_ops_, "gemma4_qkv_norm_rope_store_bf16");
    k_attn_d256_   = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_d256");
    k_attn_d512_   = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_d512");
    k_attn_pre_d256_ = l0_.get_kernel(mod_ops_, "attn_prefill_gqa_bf16_d256");
    k_attn_pre_d512_ = l0_.get_kernel(mod_ops_, "attn_prefill_gqa_bf16_d512");
    k_attn_s2_     = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_stage2");
    k_qkv_rope_su_bf16_ = l0_.get_kernel(mod_ops_, "gemma4_qkv_norm_rope_store_shared_u_bf16");
    k_qkv_rope_su_int8_ = l0_.get_kernel(mod_ops_, "gemma4_qkv_norm_rope_store_shared_u_int8");
    k_attn_su_bf16_     = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_shared_u_d512");
    k_attn_su_int8_     = l0_.get_kernel(mod_ops_, "attn_gqa_int8_shared_u_d512");
    k_attn_pre_su_bf16_ = l0_.get_kernel(mod_ops_, "attn_prefill_gqa_bf16_shared_u_d512");
    k_attn_pre_su_int8_ = l0_.get_kernel(mod_ops_, "attn_prefill_gqa_int8_shared_u_d512");
    k_gelu_mul_    = l0_.get_kernel(mod_ops_, "gelu_tanh_mul_bf16");
    k_pre_ffn_triple_ = l0_.get_kernel(mod_ops_, "gemma4_pre_ffn_triple_norm_bf16");
    k_router_gemv_    = l0_.get_kernel(mod_ops_, "gemma4_router_gemv_bf16");
    k_router_topk_    = l0_.get_kernel(mod_ops_, "gemma4_router_topk_only");
    k_moe_reduce_  = l0_.get_kernel(mod_ops_, "moe_weighted_reduce_bf16");
    k_post_ffn_    = l0_.get_kernel(mod_ops_, "gemma4_post_ffn_combine_bf16");
    k_lm_head_     = l0_.get_kernel(mod_ops_, "lm_head_bf16_gemv_softcap");
    k_lm_head_xmx_ = l0_.get_kernel(mod_ops_, "lm_head_bf16_xmx_f32");
    k_topk_s1_     = l0_.get_kernel(mod_ops_, "topk_f32_stage1");
    k_topk_s2_     = l0_.get_kernel(mod_ops_, "topk_f32_stage2");
    k_argmax_s1_   = l0_.get_kernel(mod_ops_, "argmax_f32_stage1");
    k_argmax_s2_   = l0_.get_kernel(mod_ops_, "argmax_reduce_stage2");
    k_dpas_m8_sk4_128_  = l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk4");
    k_dpas_m16_sk4_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk4");
    k_fwht64_actq16_    = l0_.get_kernel(mod_dec_, "fused_fwht64_actq16");

    for (int m = 1; m <= 8; ++m) {
        k_dec128_[m] = l0_.get_kernel(mod_dec_, "hf_decode_fused_m" + std::to_string(m));
        k_dec64_[m]  = l0_.get_kernel(mod_dec_, "hf_decode_fused_had64_m" + std::to_string(m));
    }
    k_moe128_ = l0_.get_kernel(mod_dec_, "hf_moe_pair_had128_bf16");
    k_moe64_  = l0_.get_kernel(mod_dec_, "hf_moe_pair_had64_bf16");

    k_fwht128_actq_   = l0_.get_kernel(mod_dpas_, "fused_fwht128_actq");
    k_fwht64_actq_    = l0_.get_kernel(mod_dpas_, "fused_fwht64_actq");
    k_dpas_m16_sk4_   = l0_.get_kernel(mod_dpas_, "hf_dpas_m16_sk4");
    k_dpas_m32_sk4_   = l0_.get_kernel(mod_dpas_, "hf_dpas_m32_sk4");
    k_dpas_m64_       = l0_.get_kernel(mod_dpas_, "hf_dpas_m64_n16_wg16");
    k_dpas_m128_wg8_  = l0_.get_kernel(mod_dpas_, "hf_dpas_m128_n16_wg8");
    k_dpas_m128_      = l0_.get_kernel(mod_dpas_, "hf_dpas_m128_n16");

    k_moe_bzero_          = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_zero");
    k_moe_bcount_         = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_count");
    k_moe_bscan_          = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_scan");
    k_moe_bscatter_       = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_scatter");
    k_fwht128_actq16_     = l0_.get_kernel(mod_dpas_, "fused_fwht128_actq16");
    k_fwht64_actq16_      = l0_.get_kernel(mod_dpas_, "fused_fwht64_actq16");
    k_moe_i8_scatter_     = l0_.get_kernel(mod_dpas_, "hf_moe_i8_scatter");
    k_moe_actq16_had128_  = l0_.get_kernel(mod_dpas_, "hf_moe_actq16_scatter_had128");
    k_moe_actq16_had64_   = l0_.get_kernel(mod_dpas_, "hf_moe_actq16_scatter_had64");
    k_moe_dpas_bf16_      = l0_.get_kernel(mod_dpas_, "hf_moe_dpas_tile_bf16");
}

void Gemma4Engine::load_config_and_weights(const std::string& model_dir) {
    JsonVal root_cfg = JsonParser::parse(read_file_str(model_dir + "/config.json"));
    const JsonVal& tc = root_cfg.has("text_config") ? root_cfg.at("text_config") : root_cfg;
    cfg_.hidden_size           = (int)tc.at("hidden_size").as_int();
    cfg_.num_layers            = (int)tc.at("num_hidden_layers").as_int();
    cfg_.num_heads             = (int)tc.at("num_attention_heads").as_int();
    cfg_.num_kv_heads_sliding  = (int)tc.at("num_key_value_heads").as_int();
    cfg_.num_kv_heads_full     = (int)tc.at("num_global_key_value_heads").as_int();
    cfg_.head_dim_sliding      = (int)tc.at("head_dim").as_int();
    cfg_.head_dim_full         = (int)tc.at("global_head_dim").as_int();
    cfg_.sliding_window        = (int)tc.at("sliding_window").as_int();
    cfg_.intermediate_size     = (int)tc.at("intermediate_size").as_int();
    cfg_.moe_intermediate_size = (int)tc.at("moe_intermediate_size").as_int();
    cfg_.num_experts           = (int)tc.at("num_experts").as_int();
    cfg_.top_k                 = (int)tc.at("top_k_experts").as_int();
    cfg_.vocab_size            = (int)tc.at("vocab_size").as_int();
    cfg_.rms_norm_eps          = (float)tc.at("rms_norm_eps").as_double(1e-6);
    cfg_.final_logit_softcapping = (float)tc.at("final_logit_softcapping").as_double(30.0);
    cfg_.attention_k_eq_v      = tc.at("attention_k_eq_v").as_bool(true);
    cfg_.is_sliding.clear();
    for (const auto& lt : tc.at("layer_types").arr) {
        cfg_.is_sliding.push_back(lt.as_str() == "sliding_attention");
    }

    // Read quantization_config.json and fail-closed verify Hadamard sign SHA-256!
    JsonVal qc = JsonParser::parse(read_file_str(model_dir + "/quantization_config.json"));
    const std::string qm = qc.at("quant_method").as_str();
    if (qm != "hf_int4_g16" && qm != "xebit" && qm != "xebit4") {
        throw std::runtime_error("Unsupported quant_method (fail-closed)");
    }
    cfg_.had_seed = (uint64_t)qc.at("had_seed").as_int(101);
    // Validate architecture limits assumed by compiled kernels (P1-7)
    if ((int)cfg_.is_sliding.size() != cfg_.num_layers) {
        throw std::runtime_error("layer_types size mismatch with num_hidden_layers");
    }
    if (cfg_.hidden_size <= 0 || cfg_.hidden_size > 2816 || cfg_.num_heads != 16 ||
        cfg_.num_kv_heads_sliding <= 0 || cfg_.num_kv_heads_sliding > 8 ||
        cfg_.num_kv_heads_full <= 0 || cfg_.num_kv_heads_full > 8 ||
        cfg_.head_dim_sliding != 256 || cfg_.head_dim_full != 512 ||
        (cfg_.num_heads + 2 * cfg_.num_kv_heads_sliding) * cfg_.head_dim_sliding > 9216 ||
        (cfg_.num_heads + (cfg_.attention_k_eq_v ? 1 : 2) * cfg_.num_kv_heads_full) * cfg_.head_dim_full > 9216 ||
        cfg_.intermediate_size <= 0 || cfg_.intermediate_size > 8192 ||
        cfg_.num_experts <= 0 || cfg_.num_experts > 128 ||
        cfg_.top_k <= 0 || cfg_.top_k > 8) {
        throw std::runtime_error("Unsupported Gemma-4 geometry for compiled kernels / static scratch");
    }
    // Pre-upload fail-closed VRAM budget check (protects 16GB B50 / 24GB B60 / B65 / B70 before weight upload)
    {
        size_t est_weights = (size_t)(14.2 * 1073741824.0);
        int sliding_ring = cfg_.sliding_window + max_batch_ + 64;
        size_t est_kv = 0;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (cfg_.is_sliding[l]) {
                est_kv += 2ULL * (size_t)sliding_ring * cfg_.num_kv_heads_sliding * cfg_.head_dim_sliding * 2ULL;
            } else if (cfg_.attention_k_eq_v && kv_dtype_ == KvDtype::BF16_SHARED) {
                est_kv += (size_t)max_seq_ * cfg_.num_kv_heads_full * cfg_.head_dim_full * 2ULL;
            } else if (cfg_.attention_k_eq_v && kv_dtype_ == KvDtype::INT8_SHARED) {
                est_kv += (size_t)max_seq_ * cfg_.num_kv_heads_full * (cfg_.head_dim_full + 4ULL);
            } else {
                est_kv += 2ULL * (size_t)max_seq_ * cfg_.num_kv_heads_full * cfg_.head_dim_full * 2ULL;
            }
        }
        l0_.check_vram_budget(est_weights + est_kv + (384ULL << 20), "Gemma-4-26B-A4B (weights + KV + scratch)");
    }
    if ((int)cfg_.is_sliding.size() != cfg_.num_layers) {
        throw std::runtime_error("layer_types size mismatch with num_hidden_layers");
    }
    const auto& sha_map = qc.at("sign_sha256_by_k").obj;
    for (const auto& kv : sha_map) {
        size_t parsed = 0;
        int K = std::stoi(kv.first, &parsed);
        if (parsed != kv.first.size() || K <= 0 || K % 64 != 0) {
            throw std::runtime_error("Invalid sign_sha256_by_k key: " + kv.first);
        }
        if (kv.second.type != JsonVal::String) {
            throw std::runtime_error("Non-string Hadamard SHA-256 for K=" + kv.first);
        }
        auto signs = make_hadamard_signs(K, cfg_.had_seed, kv.second.as_str(), true);
        void* d_s = l0_.alloc_device(signs.size(), 64);
        l0_.h2d(d_s, signs.data(), signs.size());
        l0_.sync();
        signs_by_k_[K] = d_s;
    }

    SafetensorsStore st;
    st.open_dir(model_dir);

    std::string pfx = st.has("model.language_model.embed_tokens.weight") ? "model.language_model" : "model";
    embed_tokens_ = upload_raw(l0_, st, pfx + ".embed_tokens.weight", "BF16", (size_t)cfg_.vocab_size * cfg_.hidden_size);
    final_norm_   = upload_raw(l0_, st, pfx + ".norm.weight", "BF16", (size_t)cfg_.hidden_size);

    StagingBuf stage(l0_, 48ULL * 1024 * 1024);
    layers_.resize(cfg_.num_layers);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        lw.is_sliding   = cfg_.is_sliding[l];
        lw.head_dim     = lw.is_sliding ? cfg_.head_dim_sliding : cfg_.head_dim_full;
        lw.num_kv_heads = lw.is_sliding ? cfg_.num_kv_heads_sliding : cfg_.num_kv_heads_full;
        lw.rope_angles  = lw.is_sliding ? (lw.head_dim / 2) : (int)(lw.head_dim * 0.25 / 2); // 128 or 64
        lw.rope_theta   = lw.is_sliding ? 10000.0f : 1000000.0f;
        lw.k_eq_v       = (!lw.is_sliding) && cfg_.attention_k_eq_v;

        std::string lp = pfx + ".layers." + std::to_string(l);
        const size_t H = (size_t)cfg_.hidden_size;
        const size_t E = (size_t)cfg_.num_experts;
        lw.input_layernorm          = upload_raw(l0_, st, lp + ".input_layernorm.weight", "BF16", H);
        lw.post_attention_layernorm = upload_raw(l0_, st, lp + ".post_attention_layernorm.weight", "BF16", H);
        lw.pre_ffn_norm             = upload_raw(l0_, st, lp + ".pre_feedforward_layernorm.weight", "BF16", H);
        lw.post_ffn_norm            = upload_raw(l0_, st, lp + ".post_feedforward_layernorm.weight", "BF16", H);
        lw.post_ffn_norm_1          = upload_raw(l0_, st, lp + ".post_feedforward_layernorm_1.weight", "BF16", H);
        lw.pre_ffn_norm_2           = upload_raw(l0_, st, lp + ".pre_feedforward_layernorm_2.weight", "BF16", H);
        lw.post_ffn_norm_2          = upload_raw(l0_, st, lp + ".post_feedforward_layernorm_2.weight", "BF16", H);
        lw.layer_scalar             = upload_raw(l0_, st, lp + ".layer_scalar", "BF16", 1);
        lw.q_norm                   = upload_raw(l0_, st, lp + ".self_attn.q_norm.weight", "BF16", (size_t)lw.head_dim);
        lw.k_norm                   = upload_raw(l0_, st, lp + ".self_attn.k_norm.weight", "BF16", (size_t)lw.head_dim);
        lw.router_scale             = upload_raw(l0_, st, lp + ".router.scale", "BF16", H);
        lw.router_proj              = upload_raw(l0_, st, lp + ".router.proj.weight", "BF16", E * H);
        lw.router_per_expert_scale  = upload_raw(l0_, st, lp + ".router.per_expert_scale", "BF16", E);

        std::vector<std::string> qkv_names = {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj"};
        if (!lw.k_eq_v) qkv_names.push_back(lp + ".self_attn.v_proj");
        int exp_qkv_n = (cfg_.num_heads + (lw.k_eq_v ? 1 : 2) * lw.num_kv_heads) * lw.head_dim;
        int exp_o_k   = cfg_.num_heads * lw.head_dim;
        lw.qkv_proj = load_fused_linear(l0_, st, stage, qkv_names, 128, cfg_.hidden_size, exp_qkv_n);
        lw.o_proj   = load_fused_linear(l0_, st, stage, {lp + ".self_attn.o_proj"}, 128, exp_o_k, cfg_.hidden_size);

        lw.mlp_gate_up = load_fused_linear(l0_, st, stage, {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, 128, cfg_.hidden_size, 2 * cfg_.intermediate_size);
        lw.mlp_down    = load_fused_linear(l0_, st, stage, {lp + ".mlp.down_proj"}, 64, cfg_.intermediate_size, cfg_.hidden_size); // K=2112 -> Had64!

        lw.exp_gate_up = load_moe_experts(l0_, st, stage, lp, cfg_.num_experts,
                                          cfg_.hidden_size, cfg_.moe_intermediate_size, true, 128);
        lw.exp_down    = load_moe_experts(l0_, st, stage, lp, cfg_.num_experts,
                                          cfg_.moe_intermediate_size, cfg_.hidden_size, false, 64); // K=704 -> Had64!
    }
    l0_.sync();
    st.close_all(); // Release mmap pages immediately!
}

void Gemma4Engine::alloc_scratch_and_kv() {
    // 1. KV cache per layer:
    //    - 25 sliding layers: ALWAYS lossless BF16 circular ring (ring_cap >= window + max_batch_ + 64)
    //    - 5 full k_eq_v layers: BF16 (20 KiB/tok), BF16_SHARED (10 KiB/tok), or INT8_SHARED (5.02 KiB/tok)
    int sliding_ring = cfg_.sliding_window + max_batch_ + 64;
    if (sliding_ring < cfg_.sliding_window + max_batch_) {
        throw std::runtime_error("Sliding ring capacity invariant violated");
    }
    // Fail-closed VRAM precheck before allocating KV + scratch (protects B50 16GB / B60 24GB / B65 / B70)
    {
        size_t est_kv = 0;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& lw = layers_[l];
            if (lw.is_sliding) {
                est_kv += 2ULL * sliding_ring * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
            } else if (lw.k_eq_v && kv_dtype_ == KvDtype::BF16_SHARED) {
                est_kv += (size_t)max_seq_ * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
            } else if (lw.k_eq_v && kv_dtype_ == KvDtype::INT8_SHARED) {
                est_kv += (size_t)max_seq_ * lw.num_kv_heads * (lw.head_dim * sizeof(int8_t) + sizeof(float));
            } else {
                est_kv += 2ULL * max_seq_ * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
            }
        }
        size_t est_scratch = (size_t)max_decode_batch_ * cfg_.vocab_size * sizeof(float) + (384ULL << 20);
        l0_.check_vram_budget(est_kv + est_scratch, "Gemma-4-26B-A4B (KV + scratch)");
    }
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        if (lw.is_sliding) {
            lw.kv_cap = sliding_ring;
            lw.ring_cap = sliding_ring;
            size_t kv_bytes = (size_t)lw.kv_cap * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
            lw.k_cache = l0_.alloc_device(kv_bytes, 64);
            lw.v_cache = l0_.alloc_device(kv_bytes, 64);
        } else {
            lw.kv_cap = max_seq_;
            lw.ring_cap = 0;
            if (lw.k_eq_v && kv_dtype_ == KvDtype::BF16_SHARED) {
                size_t u_bytes = (size_t)lw.kv_cap * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
                lw.k_cache = l0_.alloc_device(u_bytes, 64);
                lw.v_cache = nullptr;
            } else if (lw.k_eq_v && kv_dtype_ == KvDtype::INT8_SHARED) {
                size_t u_bytes = (size_t)lw.kv_cap * lw.num_kv_heads * lw.head_dim * sizeof(int8_t);
                size_t s_bytes = (size_t)lw.kv_cap * lw.num_kv_heads * sizeof(float);
                lw.k_cache = l0_.alloc_device(u_bytes, 64);
                lw.u_scales = l0_.alloc_device(s_bytes, 64);
                lw.v_cache = nullptr;
            } else {
                size_t kv_bytes = (size_t)lw.kv_cap * lw.num_kv_heads * lw.head_dim * sizeof(uint16_t);
                lw.k_cache = l0_.alloc_device(kv_bytes, 64);
                lw.v_cache = l0_.alloc_device(kv_bytes, 64);
            }
        }
    }
    // Precompute double-precision proportional RoPE inv_freq[64] for full layers (D=512, theta=1e6)
    {
        std::vector<float> inv_f(64);
        for (int i = 0; i < 64; ++i) {
            inv_f[i] = (float)std::pow(1000000.0, -(double)(2 * i) / 512.0);
        }
        d_full_inv_freq_ = l0_.alloc_device(64 * sizeof(float), 64);
        l0_.h2d(d_full_inv_freq_, inv_f.data(), 64 * sizeof(float));
        l0_.sync();
    }

    // 2. Reusable activation scratch for M <= max_batch_ (8)
    int M = max_batch_;
    int H = cfg_.hidden_size;
    d_tok_ids_   = l0_.alloc_device((size_t)M * sizeof(int), 64);
    d_positions_ = l0_.alloc_device((size_t)M * sizeof(int), 64);
    d_hidden_    = l0_.alloc_device((size_t)M * H * 2, 64);
    d_norm_      = l0_.alloc_device((size_t)M * H * 2, 64);
    d_qkv_       = l0_.alloc_device((size_t)M * 9216 * 2, 64);
    d_q_         = l0_.alloc_device((size_t)M * 16 * 512 * 2, 64);
    d_attn_out_  = l0_.alloc_device((size_t)M * 16 * 512 * 2, 64);
    d_mid_o_     = l0_.alloc_device((size_t)max_decode_batch_ * 16 * max_splits_ * 512 * 4, 64);
    d_mid_ml_    = l0_.alloc_device((size_t)max_decode_batch_ * 16 * max_splits_ * 2 * 4, 64);
    d_o_out_     = l0_.alloc_device((size_t)M * H * 2, 64);
    d_mlp_gu_    = l0_.alloc_device((size_t)M * 2 * cfg_.intermediate_size * 2, 64);
    d_mlp_act_   = l0_.alloc_device((size_t)M * cfg_.intermediate_size * 2, 64);
    d_mlp_out_   = l0_.alloc_device((size_t)M * H * 2, 64);
    d_moe_in_    = l0_.alloc_device((size_t)M * H * 2, 64);
    d_router_in_ = l0_.alloc_device((size_t)M * H * 2, 64);
    d_router_logits_ = l0_.alloc_device((size_t)M * cfg_.num_experts * sizeof(float), 64);
    d_topk_ids_  = l0_.alloc_device((size_t)M * cfg_.top_k * sizeof(int), 64);
    d_topk_w_    = l0_.alloc_device((size_t)M * cfg_.top_k * sizeof(float), 64);
    d_exp_gu_    = l0_.alloc_device((size_t)M * cfg_.top_k * 2 * cfg_.moe_intermediate_size * 2, 64);
    d_exp_act_   = l0_.alloc_device((size_t)M * cfg_.top_k * cfg_.moe_intermediate_size * 2, 64);
    d_exp_down_  = l0_.alloc_device((size_t)M * cfg_.top_k * H * 2, 64);
    d_moe_out_   = l0_.alloc_device((size_t)M * H * 2, 64);

    num_lm_wg_     = (cfg_.vocab_size + 7) / 8;
    num_lm_wg_xmx_ = (cfg_.vocab_size + 1023) / 1024;
    d_wg_max_val_ = l0_.alloc_device((size_t)max_decode_batch_ * num_lm_wg_ * sizeof(float), 64);
    d_wg_max_idx_ = l0_.alloc_device((size_t)max_decode_batch_ * num_lm_wg_ * sizeof(int), 64);
    d_out_tok_    = l0_.alloc_device((size_t)max_decode_batch_ * sizeof(int), 64);
    d_logits_     = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.vocab_size * sizeof(float), 64);
    d_topk_part_val_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * 64 * sizeof(int), 64);
    d_topk_val_      = l0_.alloc_device((size_t)max_decode_batch_ * 64 * sizeof(float), 64);
    d_topk_idx_      = l0_.alloc_device((size_t)max_decode_batch_ * 64 * sizeof(int), 64);

    // XMX prefill (W4A8 dense + bucketed W4A16 Digit-DPAS MoE) static scratch arena
    int P_max = M * cfg_.top_k;
    int B_moe = cfg_.num_experts + 1;
    int max_tiles = std::min(P_max, P_max / 16 + std::min(B_moe, P_max));
    d_xi8_        = l0_.alloc_device((size_t)M * 8192, 64);
    d_sx_         = l0_.alloc_device((size_t)M * sizeof(float), 64);
    d_ci32_dummy_ = l0_.alloc_device(64, 64);
    d_moe_counts_ = l0_.alloc_device((size_t)B_moe * sizeof(int), 64);
    d_moe_perm_   = l0_.alloc_device((size_t)P_max * sizeof(int), 64);
    d_moe_tiles_  = l0_.alloc_device((size_t)max_tiles * 3 * sizeof(int), 64);
    d_moe_ntiles_ = l0_.alloc_device(64, 64);
    d_moe_xi8_in_ = l0_.alloc_device((size_t)2 * M * H, 64);
    d_moe_sx_in_  = l0_.alloc_device((size_t)M * sizeof(float), 64);
    d_moe_xi8_    = l0_.alloc_device((size_t)2 * P_max * H, 64);
    d_moe_sx_     = l0_.alloc_device((size_t)P_max * sizeof(float), 64);

    h_tok_ids_   = static_cast<int*>(l0_.alloc_host((size_t)M * 256 * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host((size_t)M * 256 * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host((size_t)M * sizeof(int), 64));
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(64, 64));
}

void Gemma4Engine::launch_dense_linear(const PackedLinear& lin, void* x, void* out, int M, bool force_w4a8) {
    void* signs = signs_by_k_.at(lin.K);
    if (M == 1 && !force_w4a8) {
        ze_kernel_handle_t k = (lin.had_block == 64) ? k_dec64_[1] : k_dec128_[1];
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        l0_.launch(k, gx, 1, 1, 128, 1, 1,
                   x, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
        return;
    }
    if (M <= 8 && !force_w4a8) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        ze_kernel_handle_t k_act16 = (lin.had_block == 64) ? k_fwht64_actq16_ : k_fwht128_actq16_;
        l0_.launch(k_act16, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
        int M2 = 2 * M, dump2 = 2;
        ze_kernel_handle_t k_d = (M2 <= 8) ? k_dpas_m8_sk4_128_ : k_dpas_m16_sk4_128_;
        l0_.launch(k_d, gx, 1, 1, 128, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, d_ci32_dummy_, M2, lin.N, lin.K, dump2);
        return;
    }
    // W4A8 XMX DPAS prefill path (DNR-052: 1.6x-1.7x faster than Digit-DPAS on dense!)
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

void Gemma4Engine::enqueue_step_body(int M, int ns_sliding, int ns_full,
                                     bool compute_lm_head, void* logits_ptr, bool force_w4a8) {
    int H = cfg_.hidden_size;
    float emb_scale = round_f32_to_bf16_f32(std::sqrt((float)H)); // P1-1: BF16 53.0 matching HF/vLLM!
    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);

        launch_dense_linear(lw.qkv_proj, d_norm_, d_qkv_, M, force_w4a8);

        float attn_scale = 1.0f;
        if (!lw.is_sliding && lw.k_eq_v && kv_dtype_ == KvDtype::BF16_SHARED) {
            l0_.launch(k_qkv_rope_su_bf16_, (uint32_t)(cfg_.num_heads + lw.num_kv_heads), (uint32_t)M, 1, 256, 1, 1,
                       d_qkv_, lw.q_norm, d_positions_, d_q_, lw.k_cache,
                       cfg_.num_heads, lw.num_kv_heads, lw.head_dim, lw.rope_angles, d_full_inv_freq_, cfg_.rms_norm_eps);
            if (M > max_decode_batch_) {
                uint32_t gx = (uint32_t)((M + 7) / 8);
                l0_.launch(k_attn_pre_su_bf16_, gx, (uint32_t)cfg_.num_heads, 1, 128, 1, 1,
                           d_q_, lw.k_cache, lw.k_norm, d_full_inv_freq_, d_positions_, d_attn_out_,
                           M, cfg_.num_heads, lw.num_kv_heads, attn_scale);
            } else {
                uint32_t attn_lx = (uint32_t)((cfg_.num_heads / lw.num_kv_heads) * 16);
                l0_.launch(k_attn_su_bf16_, (uint32_t)ns_full, (uint32_t)lw.num_kv_heads, (uint32_t)M, attn_lx, 1, 1,
                           d_q_, lw.k_cache, lw.k_norm, d_full_inv_freq_, d_positions_, d_mid_o_, d_mid_ml_, d_attn_out_,
                           cfg_.num_heads, lw.num_kv_heads, ns_full, attn_scale);
                if (ns_full > 1) {
                    l0_.launch(k_attn_s2_, (uint32_t)cfg_.num_heads, (uint32_t)M, 1, 256, 1, 1,
                               d_mid_o_, d_mid_ml_, d_attn_out_, cfg_.num_heads, lw.head_dim, ns_full);
                }
            }
        } else if (!lw.is_sliding && lw.k_eq_v && kv_dtype_ == KvDtype::INT8_SHARED) {
            l0_.launch(k_qkv_rope_su_int8_, (uint32_t)(cfg_.num_heads + lw.num_kv_heads), (uint32_t)M, 1, 256, 1, 1,
                       d_qkv_, lw.q_norm, d_positions_, d_q_, lw.k_cache, lw.u_scales,
                       cfg_.num_heads, lw.num_kv_heads, lw.head_dim, lw.rope_angles, d_full_inv_freq_, cfg_.rms_norm_eps);
            if (M > max_decode_batch_) {
                uint32_t gx = (uint32_t)((M + 7) / 8);
                l0_.launch(k_attn_pre_su_int8_, gx, (uint32_t)cfg_.num_heads, 1, 128, 1, 1,
                           d_q_, lw.k_cache, lw.u_scales, lw.k_norm, d_full_inv_freq_, d_positions_, d_attn_out_,
                           M, cfg_.num_heads, lw.num_kv_heads, attn_scale);
            } else {
                uint32_t attn_lx = (uint32_t)((cfg_.num_heads / lw.num_kv_heads) * 16);
                l0_.launch(k_attn_su_int8_, (uint32_t)ns_full, (uint32_t)lw.num_kv_heads, (uint32_t)M, attn_lx, 1, 1,
                           d_q_, lw.k_cache, lw.u_scales, lw.k_norm, d_full_inv_freq_, d_positions_,
                           d_mid_o_, d_mid_ml_, d_attn_out_, cfg_.num_heads, lw.num_kv_heads, ns_full, attn_scale);
                if (ns_full > 1) {
                    l0_.launch(k_attn_s2_, (uint32_t)cfg_.num_heads, (uint32_t)M, 1, 256, 1, 1,
                               d_mid_o_, d_mid_ml_, d_attn_out_, cfg_.num_heads, lw.head_dim, ns_full);
                }
            }
        } else {
            int k_eq_v_i = lw.k_eq_v ? 1 : 0;
            l0_.launch(k_qkv_rope_, (uint32_t)(cfg_.num_heads + lw.num_kv_heads), (uint32_t)M, 1, 256, 1, 1,
                       d_qkv_, lw.q_norm, lw.k_norm, d_positions_, d_q_, lw.k_cache, lw.v_cache,
                       cfg_.num_heads, lw.num_kv_heads, lw.head_dim, k_eq_v_i,
                       lw.rope_angles, lw.rope_theta, cfg_.rms_norm_eps, lw.ring_cap);
            int sw = lw.is_sliding ? cfg_.sliding_window : 0;
            if (M > max_decode_batch_) {
                ze_kernel_handle_t k_pre = (lw.head_dim == 512) ? k_attn_pre_d512_ : k_attn_pre_d256_;
                uint32_t gx = (uint32_t)((M + 7) / 8);
                l0_.launch(k_pre, gx, (uint32_t)cfg_.num_heads, 1, 128, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_positions_, d_attn_out_,
                           M, cfg_.num_heads, lw.num_kv_heads, lw.head_dim, sw, lw.ring_cap, attn_scale);
            } else {
                int num_splits = lw.is_sliding ? ns_sliding : ns_full;
                uint32_t attn_lx = (uint32_t)((cfg_.num_heads / lw.num_kv_heads) * 16);
                ze_kernel_handle_t ka = (lw.head_dim == 512) ? k_attn_d512_ : k_attn_d256_;
                l0_.launch(ka, (uint32_t)num_splits, (uint32_t)lw.num_kv_heads, (uint32_t)M, attn_lx, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_positions_, d_mid_o_, d_mid_ml_, d_attn_out_,
                           cfg_.num_heads, lw.num_kv_heads, lw.head_dim, num_splits, sw, lw.ring_cap, attn_scale);
                if (num_splits > 1) {
                    l0_.launch(k_attn_s2_, (uint32_t)cfg_.num_heads, (uint32_t)M, 1, 256, 1, 1,
                               d_mid_o_, d_mid_ml_, d_attn_out_, cfg_.num_heads, lw.head_dim, num_splits);
                }
            }
        }

        launch_dense_linear(lw.o_proj, d_attn_out_, d_o_out_, M, force_w4a8);

        l0_.launch(k_rmsnorm_add_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_o_out_, lw.post_attention_layernorm, d_hidden_, d_hidden_, H, cfg_.rms_norm_eps);

        l0_.launch(k_pre_ffn_triple_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_hidden_, lw.pre_ffn_norm, lw.pre_ffn_norm_2, lw.router_scale,
                   d_norm_, d_moe_in_, d_router_in_, H, cfg_.rms_norm_eps);

        launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, M, force_w4a8);
        l0_.launch(k_gelu_mul_, (uint32_t)((cfg_.intermediate_size + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
        launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, M, force_w4a8);

        l0_.launch(k_router_gemv_, (uint32_t)((cfg_.num_experts + 7) / 8), (uint32_t)M, 1, 128, 1, 1,
                   d_router_in_, lw.router_proj, d_router_logits_, H, cfg_.num_experts);
        l0_.launch(k_router_topk_, (uint32_t)M, 1, 1, 128, 1, 1,
                   d_router_logits_, lw.router_per_expert_scale, d_topk_ids_, d_topk_w_, cfg_.num_experts, cfg_.top_k);

        int P = M * cfg_.top_k;
        if (M <= max_decode_batch_ && !force_w4a8) {
            const auto& eg = lw.exp_gate_up;
            uint32_t gx = (uint32_t)((eg.N + 31) / 32);
            l0_.launch(k_moe128_, gx, (uint32_t)P, 1, 128, 1, 1,
                       d_moe_in_, signs_by_k_.at(eg.K), eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       d_topk_ids_, d_exp_gu_, eg.N, eg.K, eg.E, cfg_.top_k);
            l0_.launch(k_gelu_mul_, (uint32_t)((cfg_.moe_intermediate_size + 255) / 256), (uint32_t)P, 1, 256, 1, 1,
                       d_exp_gu_, d_exp_act_, cfg_.moe_intermediate_size);
            const auto& ed = lw.exp_down;
            uint32_t gx2 = (uint32_t)((ed.N + 31) / 32);
            int in_div_1 = 1;
            l0_.launch(k_moe64_, gx2, (uint32_t)P, 1, 128, 1, 1,
                       d_exp_act_, signs_by_k_.at(ed.K), ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       d_topk_ids_, d_exp_down_, ed.N, ed.K, ed.E, in_div_1);
        } else {
            // Grouped-by-expert W4A16 Digit-DPAS MoE (deduplicates expert reads for M=4..128!)
            int E = cfg_.num_experts;
            int B = E + 1;
            int rows32 = 16;
            int max_tiles = std::min(P, P / 16 + std::min(B, P));
            l0_.launch(k_moe_bzero_, (uint32_t)((B + 15) / 16), 1, 1, 16, 1, 1, d_moe_counts_, B);
            l0_.launch(k_moe_bcount_, (uint32_t)((P + 15) / 16), 1, 1, 16, 1, 1, d_topk_ids_, d_moe_counts_, E, P);
            l0_.launch(k_moe_bscan_, 1, 1, 1, 1, 1, 1, d_moe_counts_, d_moe_tiles_, d_moe_ntiles_, B, rows32);
            l0_.launch(k_moe_bscatter_, (uint32_t)((P + 15) / 16), 1, 1, 16, 1, 1,
                       d_topk_ids_, d_moe_counts_, d_moe_perm_, E, P);

            const auto& eg = lw.exp_gate_up;
            l0_.launch(k_fwht128_actq16_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_moe_in_, signs_by_k_.at(eg.K), d_moe_xi8_in_, d_moe_sx_in_, eg.K);
            l0_.launch(k_moe_i8_scatter_, (uint32_t)P, 1, 1, 128, 1, 1,
                       d_moe_xi8_in_, d_moe_sx_in_, d_moe_perm_, d_moe_xi8_, d_moe_sx_, eg.K, cfg_.top_k);
            l0_.launch(k_moe_dpas_bf16_, (uint32_t)max_tiles, (uint32_t)((eg.N + 127) / 128), 1, 128, 1, 1,
                       d_moe_xi8_, d_moe_sx_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       d_moe_perm_, d_moe_tiles_, d_moe_ntiles_, d_exp_gu_, P, eg.N, eg.K, eg.E);

            l0_.launch(k_gelu_mul_, (uint32_t)((cfg_.moe_intermediate_size + 255) / 256), (uint32_t)P, 1, 256, 1, 1,
                       d_exp_gu_, d_exp_act_, cfg_.moe_intermediate_size);

            const auto& ed = lw.exp_down;
            int in_div_1 = 1;
            l0_.launch(k_moe_actq16_had64_, (uint32_t)P, 1, 1, 256, 1, 1,
                       d_exp_act_, signs_by_k_.at(ed.K), d_moe_perm_, d_moe_xi8_, d_moe_sx_, ed.K, in_div_1);
            l0_.launch(k_moe_dpas_bf16_, (uint32_t)max_tiles, (uint32_t)((ed.N + 127) / 128), 1, 128, 1, 1,
                       d_moe_xi8_, d_moe_sx_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       d_moe_perm_, d_moe_tiles_, d_moe_ntiles_, d_exp_down_, P, ed.N, ed.K, ed.E);
        }
        l0_.launch(k_moe_reduce_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_exp_down_, d_topk_w_, d_moe_out_, H, cfg_.top_k);

        l0_.launch(k_post_ffn_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_mlp_out_, d_moe_out_, d_hidden_,
                   lw.post_ffn_norm_1, lw.post_ffn_norm_2, lw.post_ffn_norm, lw.layer_scalar,
                   d_hidden_, H, cfg_.rms_norm_eps);
    }

    if (!compute_lm_head) return;

    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* lm_hidden = (M <= max_decode_batch_)
                      ? d_hidden_
                      : static_cast<void*>(static_cast<uint16_t*>(d_hidden_) + (size_t)(M - 1) * H);
    l0_.launch(k_rmsnorm_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               lm_hidden, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    if (lm_M == 1) {
        void* lp = logits_ptr ? logits_ptr : d_logits_;
        l0_.launch(k_lm_head_, (uint32_t)num_lm_wg_, 1, 1, 128, 1, 1,
                   d_norm_, embed_tokens_, lp, d_wg_max_val_, d_wg_max_idx_,
                   lm_M, cfg_.vocab_size, H, cfg_.final_logit_softcapping);
        l0_.launch(k_argmax_s2_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
    } else {
        uint32_t gx_xmx = (uint32_t)((cfg_.vocab_size + 127) / 128);
        uint32_t gy_xmx = (uint32_t)((lm_M + 15) / 16);
        l0_.launch(k_lm_head_xmx_, gx_xmx, gy_xmx, 1, 64, 1, 1,
                   d_norm_, embed_tokens_, d_logits_, lm_M, cfg_.vocab_size, H, cfg_.final_logit_softcapping);
        l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_xmx_, (uint32_t)lm_M, 1, 256, 1, 1,
                   d_logits_, d_wg_max_val_, d_wg_max_idx_, cfg_.vocab_size, num_lm_wg_xmx_);
        l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_xmx_);
    }
}

void Gemma4Engine::record_m1_graphs() {
    const int ns_sl[6] = {1, 16, 16, 16, 16, 16};
    const int ns_fl[6] = {1, 8, 16, 32, 64, 128};
    for (int b = 0; b < 6; ++b) {
        auto cl = l0_.begin_record();
        l0_.h2d(d_tok_ids_,   h_graph_tok_, sizeof(int));
        l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
        enqueue_step_body(1, ns_sl[b], ns_fl[b], true, d_logits_, false);
        l0_.d2h(h_graph_out_, d_out_tok_, sizeof(int));
        l0_.end_record(cl);
        graph_m1_[b] = cl;
    }
}

void Gemma4Engine::forward_batch(const int* tok_ids, const int* positions, int M,
                                 int* out_next_tokens, bool compute_lm_head,
                                 float* dump_last_logits, bool force_prefill_w4a8) {
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("forward_batch M out of range [1..128]");
    }
    // P0-1: strict fail-closed bounds validation on every token ID and KV position!
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Token ID out of range [0, vocab_size)");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("Position out of range [0, max_seq)");
        }
        if (i > 0 && positions[i] != positions[i - 1] + 1) {
            throw std::runtime_error("Positions in linear forward_batch must be contiguous and increasing");
        }
    }

    // ULTRA-FAST PATH: M=1 decode via pre-recorded Level-Zero Graph Replay (ZERO CPU kernel dispatch!)
    if (use_graph_replay_ && M == 1 && compute_lm_head && !force_prefill_w4a8) {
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
    if (use_graph_replay_ && M >= 2 && M <= max_decode_batch_ && compute_lm_head && !force_prefill_w4a8) {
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

    int ns_sl = (max_pos < 128) ? 1 : 16;
    int ns_fl = (max_pos < 128) ? 1 : ((max_pos < 2048) ? 8 : ((max_pos < 8192) ? 16 : ((max_pos < 32768) ? 32 : ((max_pos < 65536) ? 64 : 128))));

    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* logits_ptr = compute_lm_head ? d_logits_ : nullptr;

    imm_dirty_ = true;
    enqueue_step_body(M, ns_sl, ns_fl, compute_lm_head, logits_ptr, force_prefill_w4a8);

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

ze_command_list_handle_t Gemma4Engine::get_or_record_verify_graph(int M, int bucket) {
    if (graph_verify_[M][bucket] != nullptr) return graph_verify_[M][bucket];
    const int ns_sl[6] = {1, 16, 16, 16, 16, 16};
    const int ns_fl[6] = {1, 8, 16, 32, 64, 128};
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_graph_tok_, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, h_graph_pos_, (size_t)M * sizeof(int));
    enqueue_step_body(M, ns_sl[bucket], ns_fl[bucket], true, d_logits_, false);
    l0_.d2h(h_graph_out_, d_out_tok_, (size_t)M * sizeof(int));
    l0_.end_record(cl);
    graph_verify_[M][bucket] = cl;
    return cl;
}

void Gemma4Engine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > max_decode_batch_ || K < 1 || K > 64) {
        throw std::runtime_error("Gemma4 read_topk_logits invalid rows/K");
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
