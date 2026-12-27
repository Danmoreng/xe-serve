// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "inkling2_model.hpp"
#include "llama_inkling2_exl3_helpers.hpp"
#include "json_mini.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace xe2 {

namespace {
constexpr int QSIDE_N = 3072 + 384 + 3072 + 24; // 6552
constexpr int QSIDE_R_OFF = 3072;
constexpr int QSIDE_G_OFF = 3072 + 384;
constexpr int QSIDE_S_OFF = 3072 + 384 + 3072;

void check_tensor(const TensorView& tv, const std::string& name,
                  const std::string& dtype, const std::vector<int64_t>& shape) {
    if (tv.dtype != dtype) {
        throw std::runtime_error("Inkling2 dtype mismatch for " + name +
                                 ": got " + tv.dtype + " expected " + dtype);
    }
    if (tv.shape != shape) {
        throw std::runtime_error("Inkling2 shape mismatch for " + name);
    }
}

void check_e4m3_no_nan(const TensorView& tv, const std::string& name) {
    for (size_t i = 0; i < tv.nbytes; ++i) {
        if ((tv.data[i] & 0x7Fu) == 0x7Fu) {
            throw std::runtime_error("Fail-closed E4M3 NaN code in " + name + " at byte " + std::to_string(i));
        }
    }
}

void check_e8m0_no_ff(const TensorView& tv, const std::string& name) {
    for (size_t i = 0; i < tv.nbytes; ++i) {
        // mxfp8_scale computes (s + 8) << 23; s >= 0xF7 overflows exponent >= 0xFF (Inf/NaN/neg)
        if (tv.data[i] >= 0xF7u) {
            throw std::runtime_error("Fail-closed E8M0 overflow/NaN scale (" + std::to_string((unsigned)tv.data[i]) +
                                     ") in " + name + " at byte " + std::to_string(i));
        }
    }
}

void h2d_chunked(L0Runtime& l0, void* dst_dev, const void* src_host, size_t nbytes) {
    constexpr size_t kChunk = 32ULL << 20;
    const uint8_t* sp = static_cast<const uint8_t*>(src_host);
    uint8_t* dp = static_cast<uint8_t*>(dst_dev);
    size_t off = 0;
    while (off < nbytes) {
        const size_t len = std::min(kChunk, nbytes - off);
        l0.h2d(dp + off, sp + off, len);
        l0.sync();
        off += len;
    }
}

void* upload_raw(L0Runtime& l0, const TensorView& tv) {
    void* p = l0.alloc_device(tv.nbytes);
    h2d_chunked(l0, p, tv.data, tv.nbytes);
    return p;
}

void* upload_bf16_or_f16(L0Runtime& l0, const TensorView& tv, const std::string& name,
                         const std::vector<int64_t>& shape) {
    if (tv.shape != shape) {
        throw std::runtime_error("Inkling2 shape mismatch for " + name);
    }
    if (tv.dtype == "BF16") {
        return upload_raw(l0, tv);
    }
    if (tv.dtype == "F16") {
        size_t elems = 1;
        for (int64_t s : shape) elems *= (size_t)s;
        std::vector<uint16_t> bf16(elems);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < elems; ++i) {
            bf16[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(src[i]));
        }
        void* p = l0.alloc_device(elems * sizeof(uint16_t));
        h2d_chunked(l0, p, bf16.data(), elems * sizeof(uint16_t));
        return p;
    }
    throw std::runtime_error("Inkling2 dtype mismatch for " + name +
                             ": got " + tv.dtype + " expected BF16 or F16");
}

void* upload_scaled_f32(L0Runtime& l0, const TensorView& tv, float scale) {
    size_t n = tv.nbytes / sizeof(float);
    std::vector<float> tmp(n);
    std::memcpy(tmp.data(), tv.data, tv.nbytes);
    for (float& v : tmp) v *= scale;
    void* p = l0.alloc_device(tv.nbytes);
    l0.h2d(p, tmp.data(), tv.nbytes);
    l0.sync();
    return p;
}

std::vector<uint16_t> ink2_read_f16_vec(const SafetensorsStore& st, const std::string& key, size_t expected_elems) {
    const auto& tv = st.get(key);
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed Inkling2 EXL3 scale mismatch for " + key);
    }
    std::vector<uint16_t> out(expected_elems);
    if (tv.dtype == "F16") {
        std::memcpy(out.data(), tv.data, expected_elems * sizeof(uint16_t));
    } else if (tv.dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) out[i] = exl3_f32_to_f16(exl3_bf16_to_f32(src[i]));
    } else if (tv.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) out[i] = exl3_f32_to_f16(src[i]);
    } else {
        throw std::runtime_error("Fail-closed Inkling2 EXL3 scale unsupported dtype '" + tv.dtype + "' at " + key);
    }
    return out;
}

void ink2_check_mul1_tensor(const SafetensorsStore& st, const std::string& pfx) {
    if (!st.has(pfx + ".mul1")) return;
    const auto& m1 = st.get(pfx + ".mul1");
    if (m1.dtype != "I32" || m1.nbytes != 4) {
        throw std::runtime_error("Fail-closed Inkling2 EXL3 invalid .mul1 tensor at " + pfx);
    }
    uint32_t mult = 0;
    std::memcpy(&mult, m1.data, 4);
    if (mult != kExl3Mul1Const) {
        throw std::runtime_error("Fail-closed Inkling2 EXL3 unsupported mul1 multiplier at " + pfx);
    }
}

Ink2Exl3Linear load_ink2_exl3_linear(L0Runtime& l0, const SafetensorsStore& st, const Exl3Config& ecfg,
                                     const std::vector<std::string>& prefixes,
                                     int expected_K, int expected_N, int num_threads,
                                     bool allow_padded_n = false) {
    std::vector<Exl3HostPart> host_parts;
    host_parts.reserve(prefixes.size());
    int col_off = 0;
    for (const auto& pfx : prefixes) {
        const auto& meta = ecfg.require_exl3_mul1(pfx);
        ink2_check_mul1_tensor(st, pfx);
        const auto& tr = st.get(pfx + ".trellis");
        if (tr.dtype != "I16" || tr.shape.size() != 3) {
            throw std::runtime_error("Fail-closed Inkling2 EXL3 invalid .trellis at " + pfx);
        }
        const int part_K = (int)tr.shape[0] * 16;
        const int part_N = (int)tr.shape[1] * 16;
        const int nw16   = (int)tr.shape[2];
        if (part_K != expected_K || (part_K & 127) != 0 || (part_N & 127) != 0 || nw16 != 8 * meta.bits2) {
            throw std::runtime_error("Fail-closed Inkling2 EXL3 geometry/bitrate mismatch at " + pfx);
        }
        Exl3HostPart hp;
        hp.bits2 = meta.bits2;
        hp.K = part_K;
        hp.N = part_N;
        hp.col_offset = col_off;
        hp.suh = ink2_read_f16_vec(st, pfx + ".suh", (size_t)part_K);
        hp.svh = ink2_read_f16_vec(st, pfx + ".svh", (size_t)part_N);
        exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tr.data), part_K, part_N, meta.bits2,
                            hp.w_pack, num_threads);
        col_off += part_N;
        host_parts.push_back(std::move(hp));
    }
    if ((!allow_padded_n && col_off != expected_N) || (allow_padded_n && col_off < expected_N)) {
        throw std::runtime_error("Fail-closed Inkling2 EXL3 N mismatch in " + prefixes[0] +
                                 ": expected " + std::to_string(expected_N) + ", got " + std::to_string(col_off));
    }

    auto fused = exl3_fuse_host_parts(std::move(host_parts));
    Ink2Exl3Linear out;
    out.is_exl3 = true;
    out.K = expected_K;
    out.N = col_off;
    out.parts.reserve(fused.size());
    for (const auto& hp : fused) {
        Ink2Exl3Part dp;
        dp.base.bits2 = hp.bits2;
        dp.base.K = hp.K;
        dp.base.N = hp.N;
        dp.base.col_offset = hp.col_offset;
        dp.reuse_prev_suh = hp.reuse_prev_suh;
        const size_t w_bytes = hp.w_pack.size() * sizeof(uint32_t);
        const size_t suh_bytes = hp.suh.size() * sizeof(uint16_t);
        const size_t svh_bytes = hp.svh.size() * sizeof(uint16_t);
        dp.base.w_pack = l0.alloc_device(w_bytes, 64);
        dp.base.suh    = l0.alloc_device(suh_bytes, 64);
        dp.base.svh    = l0.alloc_device(svh_bytes, 64);
        h2d_chunked(l0, dp.base.w_pack, hp.w_pack.data(), w_bytes);
        h2d_chunked(l0, dp.base.suh,    hp.suh.data(),    suh_bytes);
        h2d_chunked(l0, dp.base.svh,    hp.svh.data(),    svh_bytes);
        out.parts.push_back(dp);
    }
    return out;
}

void load_ink2_exl3_moe_proj(L0Runtime& l0, const SafetensorsStore& st, const Exl3Config& ecfg,
                             const std::string& layer_prefix, const std::string& proj_name,
                             int E, int K, int N, int num_threads,
                             int& out_bits2, void*& out_w, void*& out_suh, void*& out_svh) {
    int bits2 = 0;
    std::vector<const TensorView*> tr_views((size_t)E, nullptr);
    std::vector<const TensorView*> suh_views((size_t)E, nullptr);
    std::vector<const TensorView*> svh_views((size_t)E, nullptr);
    for (int e = 0; e < E; ++e) {
        const std::string pfx = layer_prefix + ".mlp.experts." + std::to_string(e) + "." + proj_name;
        const auto& meta = ecfg.require_exl3_mul1(pfx);
        ink2_check_mul1_tensor(st, pfx);
        if (e == 0) {
            bits2 = meta.bits2;
            if (!exl3_moe_valid_bits2(bits2)) {
                throw std::runtime_error("Fail-closed Inkling2 EXL3 MoE unsupported bits2=" +
                                         std::to_string(bits2) + " at " + pfx);
            }
        } else if (meta.bits2 != bits2) {
            throw std::runtime_error("Fail-closed Inkling2 EXL3 MoE mixed expert bitrates at " + pfx);
        }
        const auto& tr = st.get(pfx + ".trellis");
        if (tr.dtype != "I16" || tr.shape.size() != 3 ||
            tr.shape[0] != K / 16 || tr.shape[1] != N / 16 || tr.shape[2] != 8 * bits2) {
            throw std::runtime_error("Fail-closed Inkling2 EXL3 MoE .trellis mismatch at " + pfx);
        }
        tr_views[(size_t)e]  = &tr;
        suh_views[(size_t)e] = &st.get(pfx + ".suh");
        svh_views[(size_t)e] = &st.get(pfx + ".svh");
    }

    const size_t st_words = exl3_supertile_words(K, N, bits2);
    std::vector<uint32_t> h_w((size_t)E * st_words);
    std::vector<uint16_t> h_suh((size_t)E * (size_t)K);
    std::vector<uint16_t> h_svh((size_t)E * (size_t)N);

    auto copy_f16 = [](const TensorView& tv, uint16_t* dst, size_t cnt) {
        size_t elems = 1;
        for (int64_t s : tv.shape) elems *= (size_t)s;
        if (elems != cnt) throw std::runtime_error("Fail-closed Inkling2 EXL3 MoE scale size mismatch");
        if (tv.dtype == "F16") {
            std::memcpy(dst, tv.data, cnt * sizeof(uint16_t));
        } else if (tv.dtype == "BF16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
            for (size_t i = 0; i < cnt; ++i) dst[i] = exl3_f32_to_f16(exl3_bf16_to_f32(src[i]));
        } else if (tv.dtype == "F32") {
            const float* src = reinterpret_cast<const float*>(tv.data);
            for (size_t i = 0; i < cnt; ++i) dst[i] = exl3_f32_to_f16(src[i]);
        } else {
            throw std::runtime_error("Fail-closed Inkling2 EXL3 MoE scale dtype: " + tv.dtype);
        }
    };

    auto pack_range = [&](int e0, int e1) {
        for (int e = e0; e < e1; ++e) {
            copy_f16(*suh_views[(size_t)e], h_suh.data() + (size_t)e * (size_t)K, (size_t)K);
            copy_f16(*svh_views[(size_t)e], h_svh.data() + (size_t)e * (size_t)N, (size_t)N);
            exl3_pack_supertile_into(reinterpret_cast<const uint16_t*>(tr_views[(size_t)e]->data),
                                     K, N, bits2, h_w.data() + (size_t)e * st_words, 1);
        }
    };

    const int nt = std::max(1, std::min(num_threads, E));
    if (nt <= 1) {
        pack_range(0, E);
    } else {
        std::vector<std::thread> workers;
        workers.reserve((size_t)(nt - 1));
        for (int t = 1; t < nt; ++t) {
            const int e0 = (t * E) / nt;
            const int e1 = ((t + 1) * E) / nt;
            workers.emplace_back([&, e0, e1]() { pack_range(e0, e1); });
        }
        pack_range(0, E / nt);
        for (auto& w : workers) w.join();
    }

    out_bits2 = bits2;
    out_w   = l0.alloc_device(h_w.size() * sizeof(uint32_t), 64);
    out_suh = l0.alloc_device(h_suh.size() * sizeof(uint16_t), 64);
    out_svh = l0.alloc_device(h_svh.size() * sizeof(uint16_t), 64);
    h2d_chunked(l0, out_w,   h_w.data(),   h_w.size() * sizeof(uint32_t));
    h2d_chunked(l0, out_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t));
    h2d_chunked(l0, out_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t));
}

} // namespace

Inkling2Engine::Inkling2Engine(L0Runtime& l0,
                               const std::string& kernel_dir,
                               const std::string& model_dir,
                               int max_seq,
                               int num_slots)
    : l0_(l0), max_seq_(max_seq), num_slots_(num_slots) {
    if (num_slots_ < 1 || num_slots_ > 32) {
        throw std::runtime_error("Fail-closed: Inkling2Engine num_slots must be in [1..32] (got " +
                                 std::to_string(num_slots_) + ")");
    }
    load_config(model_dir);
    load_kernels(kernel_dir);

    SafetensorsStore st;
    st.open_dir(model_dir);
    const XeFitqDetectResult xf_det = detect_xefitq_format_or_throw(st);
    cfg_.is_xefitq_v4 = (xf_det.tag == QuantFormatTag::XeFitqV4 || xf_det.tag == QuantFormatTag::XeFitqV4p1);

    std::unique_ptr<Exl3Config> ecfg;
    if (cfg_.is_xefitq_v4) {
        cfg_.exl3_prefill_dtype = parse_exl3_prefill_dtype(std::getenv("XE_EXL3_PREFILL_DTYPE"));
        xefitq_state_ = std::make_unique<XeFitqV4EngineState>();
        xefitq_state_->info.detect = xf_det;
        xefitq_state_->info.num_layers = cfg_.num_layers;
        xefitq_state_->info.layer_end = cfg_.num_layers;
        xefitq_state_->env = read_xefitq_v4_env_flags();
        xefitq_kernels_.try_load(l0_, kernel_dir);
        xefitq_kernels_.require_loaded("Inkling2Engine");
    } else if (cfg_.is_exl3) {
        cfg_.exl3_prefill_dtype = parse_exl3_prefill_dtype(std::getenv("XE_EXL3_PREFILL_DTYPE"));
        ecfg = std::make_unique<Exl3Config>(Exl3Config::load_dir(model_dir));
        load_exl3_kernels(kernel_dir);
    }

    // Pre-upload fail-closed VRAM budget check (weights + KV + scratch)
    {
        size_t est_weights = cfg_.is_xefitq_v4
            ? (size_t)(13.5 * 1073741824.0)
            : (cfg_.is_exl3
                ? (size_t)(((ecfg && ecfg->bits > 0.0) ? ecfg->bits : 4.0) / 4.0 * 13.5 * 1073741824.0)
                : (size_t)(17.65 * 1073741824.0));
        size_t est_kv = (size_t)num_slots_ *
                        (40ULL * (size_t)ring_cap_ + 8ULL * (size_t)max_seq_) * 8ULL * 128ULL * 2ULL * 2ULL;
        size_t est_scratch = 512ULL << 20;
        l0_.check_vram_budget(est_weights + est_kv + est_scratch, "Inkling-2-Mini (weights + KV + scratch)");
    }

    const char* fmt_label = cfg_.is_xefitq_v4 ? "KroQ" : (cfg_.is_exl3 ? "EXL3-mul1" : "NVFP4/MXFP8");
    std::printf("[inkling2] Opened safetensors (%zu tensors, format=%s, slots=%d)\n",
                st.num_tensors(), fmt_label, num_slots_);
    upload_weights(st, ecfg.get());
    st.close_all();
    alloc_state_and_scratch();
    reset_state();
    if (use_graph_replay_) {
        pre_record_m1_graph();
    }
    std::printf("[inkling2] Ready: %d layers (%zu visits), max_seq=%d, slots=%d, dec128=%d, VRAM=%.2f GiB\n",
                cfg_.num_layers, visits_.size(), max_seq_, num_slots_, use_dec128_ ? 1 : 0,
                (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void Inkling2Engine::load_config(const std::string& model_dir) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);
    if (root.has("eos_token_id") && root.at("eos_token_id").type == JsonVal::Number) {
        cfg_.eos_token_id = (int)root.at("eos_token_id").as_int();
    }
    const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;
    cfg_.hidden_size = (int)tc.at("hidden_size").as_int();
    cfg_.num_layers = (int)tc.at("num_hidden_layers").as_int();
    cfg_.vocab_size = (int)tc.at("vocab_size").as_int();
    cfg_.unpadded_vocab_size = tc.has("unpadded_vocab_size")
                                   ? (int)tc.at("unpadded_vocab_size").as_int()
                                   : cfg_.vocab_size;
    cfg_.num_heads = (int)tc.at("num_attention_heads").as_int();
    cfg_.num_kv_heads = (int)tc.at("num_key_value_heads").as_int();
    cfg_.head_dim = (int)tc.at("head_dim").as_int();
    cfg_.d_rel = (int)tc.at("d_rel").as_int();
    cfg_.rel_extent = (int)tc.at("rel_extent").as_int();
    cfg_.sliding_window = (int)tc.at("sliding_window_size").as_int();
    cfg_.sconv_kernel = (int)tc.at("sconv_kernel_size").as_int();
    cfg_.n_layers_per_block = (int)tc.at("n_layers_per_attn_res_block").as_int();
    cfg_.attn_res_normalize_values = tc.at("attn_res_normalize_values").as_bool();
    cfg_.n_experts = (int)tc.at("n_routed_experts").as_int();
    cfg_.top_k = (int)tc.at("num_experts_per_tok").as_int();
    cfg_.intermediate_size = (int)tc.at("intermediate_size").as_int();
    cfg_.mlp_gate_softcap = (float)tc.at("mlp_gate_softcap").as_double();
    cfg_.mlp_up_softcap = (float)tc.at("mlp_up_softcap").as_double();
    cfg_.route_scale = (float)tc.at("route_scale").as_double();
    cfg_.final_logit_softcapping = (float)tc.at("final_logit_softcapping").as_double();
    cfg_.rms_norm_eps = (float)tc.at("rms_norm_eps").as_double();

    cfg_.is_local.assign(cfg_.num_layers, false);
    for (const auto& v : tc.at("local_layer_ids").arr) {
        int id = (int)v.as_int();
        if (id < 0 || id >= cfg_.num_layers || cfg_.is_local[id]) {
            throw std::runtime_error("Fail-closed invalid/duplicate local_layer_id " + std::to_string(id));
        }
        cfg_.is_local[id] = true;
    }
    const JsonVal& lc = tc.at("loop_config");
    cfg_.core_start = (int)lc.at("core_start").as_int();
    cfg_.core_end = (int)lc.at("core_end").as_int();
    cfg_.num_passes = (int)lc.at("num_passes").as_int();
    cfg_.gate_rank = (int)lc.at("gate_rank").as_int();

    // Fail-closed geometry check matching compiled Xe2 kernels (ADR-005 / DNR-014)
    if (cfg_.hidden_size != 2304 || cfg_.num_layers != 24 || cfg_.num_heads != 24 ||
        cfg_.num_kv_heads != 8 || cfg_.head_dim != 128 || cfg_.d_rel != 16 ||
        cfg_.rel_extent != 1024 || cfg_.sliding_window != 1024 || cfg_.sconv_kernel != 4 ||
        cfg_.n_layers_per_block != 6 || !cfg_.attn_res_normalize_values ||
        cfg_.n_experts != 128 || cfg_.top_k != 8 || cfg_.intermediate_size != 1152 ||
        cfg_.core_start != 6 || cfg_.core_end != 18 || cfg_.num_passes != 3 ||
        cfg_.gate_rank != 64) {
        throw std::runtime_error("Fail-closed Inkling2Config geometry mismatch with compiled Xe2 kernels");
    }
    for (int l = 0; l < 24; ++l) {
        bool expected_local = ((l + 1) % 6 != 0); // layers 5, 11, 17, 23 are global
        if (cfg_.is_local[l] != expected_local) {
            throw std::runtime_error("Fail-closed Inkling2Config local_layer_ids mismatch at layer " + std::to_string(l));
        }
    }

    const bool config_says_exl3 = root.has("quantization_config") &&
                                  root.at("quantization_config").type == JsonVal::Object &&
                                  root.at("quantization_config").has("quant_method") &&
                                  root.at("quantization_config").at("quant_method").type == JsonVal::String &&
                                  root.at("quantization_config").at("quant_method").as_str() == "exl3";
    cfg_.is_exl3 = Exl3Config::is_exl3_dir(model_dir);
    if (config_says_exl3 && !cfg_.is_exl3) {
        throw std::runtime_error("Fail-closed: Inkling2 EXL3 checkpoint missing quantization_config.json with 'mul1' tensor_storage");
    }
}

void Inkling2Engine::load_kernels(const std::string& kernel_dir) {
    mod_ = l0_.load_module(kernel_dir, "inkling2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    k_embed_norm_         = l0_.get_kernel(mod_, "ink2_embed_norm");
    k_rms_norm_           = l0_.get_kernel(mod_, "ink2_rms_norm");
    k_attn_res_           = l0_.get_kernel(mod_, "ink2_attn_res");
    k_pair_rms_norm_      = l0_.get_kernel(mod_, "ink2_pair_rms_norm");
    k_blend_rms_norm_     = l0_.get_kernel(mod_, "ink2_blend_rms_norm");
    k_bf16_gemv_bf16_     = l0_.get_kernel(mod_, "ink2_bf16_gemv_bf16");
    k_bf16_gemv_f32_      = l0_.get_kernel(mod_, "ink2_bf16_gemv_f32");
    k_ctrl_down_bf16_     = l0_.get_kernel(mod_, "ink2_ctrl_down_bf16");
    k_ctrl_up_f32_        = l0_.get_kernel(mod_, "ink2_ctrl_up_f32");
    k_nvfp4_w2_expert_    = l0_.get_kernel(mod_, "ink2_nvfp4_moe_w2_expert");
    k_moe_reduce_sconv_   = l0_.get_kernel(mod_, "ink2_moe_reduce_sconv");
    k_prologue_all_       = l0_.get_kernel(mod_, "ink2_attn_prologue_all");
    k_attn_local_1pass_   = l0_.get_kernel(mod_, "ink2_rel_attn_local_1pass");
    k_attn_dec_split_   = l0_.get_kernel(mod_, "ink2_attn_dec_split");
    k_ar_stats_ = l0_.get_kernel(mod_, "ink2_ar_stats");
    k_ar_mix_   = l0_.get_kernel(mod_, "ink2_ar_mix");
    k_ar_norm_  = l0_.get_kernel(mod_, "ink2_ar_norm");
    k_gemv_splitk_   = l0_.get_kernel(mod_, "ink2_gemv_splitk");
    k_blend_part_    = l0_.get_kernel(mod_, "ink2_blend_part");
    k_argmax_part_   = l0_.get_kernel(mod_, "ink2_argmax_part");
    k_argmax_final_  = l0_.get_kernel(mod_, "ink2_argmax_final");
    k_ctrl_up_lane_  = l0_.get_kernel(mod_, "ink2_ctrl_up_lane");
    k_wo_xmx_k4_     = l0_.get_kernel(mod_, "ink2_bf16_xmx_bf16_32_k4");
    k_sconv_attn_res_m1_  = l0_.get_kernel(mod_, "ink2_sconv_attn_res_m1");
    k_moe_red_sconv_ar_m1_= l0_.get_kernel(mod_, "ink2_moe_reduce_sconv_attnres_m1");
    k_msg_pair_rms_       = l0_.get_kernel(mod_, "ink2_msg_pair_rms");
    k_moe_group_routes_   = l0_.get_kernel(mod_, "ink2_moe_group_routes");
    k_nvfp4_w13_grp_      = l0_.get_kernel(mod_, "ink2_nvfp4_moe_w13_grouped");
    k_nvfp4_w2_grp_       = l0_.get_kernel(mod_, "ink2_nvfp4_moe_w2_grouped");
    k_mxfp8_w13_grp_      = l0_.get_kernel(mod_, "ink2_mxfp8_moe_w13_grouped");
    k_mxfp8_w2_grp_       = l0_.get_kernel(mod_, "ink2_mxfp8_moe_w2_grouped");
    k_bf16_xmx_bf16_      = l0_.get_kernel(mod_, "ink2_bf16_xmx_bf16");
    k_bf16_xmx_bf16_32_   = l0_.get_kernel(mod_, "ink2_bf16_xmx_bf16_32");
    k_bf16_xmx_f32_       = l0_.get_kernel(mod_, "ink2_bf16_xmx_f32");
    k_qkv_xmx_fused_      = l0_.get_kernel(mod_, "ink2_qkv_xmx_fused");
    k_copy_tap_           = l0_.get_kernel(mod_, "ink2_copy_tap");
    k_moe_sort_xmx_     = l0_.get_kernel(mod_, "ink2_moe_sort_xmx");
    k_moe_gather_rows_  = l0_.get_kernel(mod_, "ink2_moe_gather_rows");
    k_nvfp4_w13_xmx_    = l0_.get_kernel(mod_, "ink2_nvfp4_moe_w13_xmx");
    k_nvfp4_w2_xmx_     = l0_.get_kernel(mod_, "ink2_nvfp4_moe_w2_xmx");
    k_mxfp8_w13_xmx_    = l0_.get_kernel(mod_, "ink2_mxfp8_moe_w13_xmx");
    k_mxfp8_w2_xmx_     = l0_.get_kernel(mod_, "ink2_mxfp8_moe_w2_xmx");
    k_prefill_attn_xmx_ = l0_.get_kernel(mod_, "ink2_prefill_attn_xmx");
    k_xmx_gemm_nt_      = l0_.get_kernel(mod_, "ink2_xmx_gemm_nt");
    k_sconv_par_        = l0_.get_kernel(mod_, "ink2_sconv_par");
    k_ring_commit_      = l0_.get_kernel(mod_, "ink2_ring_commit");
    k_prologue_kv_par_  = l0_.get_kernel(mod_, "ink2_prologue_kv_par");
    k_router_topk_        = l0_.get_kernel(mod_, "ink2_router_topk");
    k_nvfp4_w13_          = l0_.get_kernel(mod_, "ink2_nvfp4_moe_w13_swiglu");
    k_mxfp8_w13_          = l0_.get_kernel(mod_, "ink2_mxfp8_moe_w13_swiglu");
    k_mxfp8_w2_           = l0_.get_kernel(mod_, "ink2_mxfp8_moe_w2_combine");
    k_sconv_static_       = l0_.get_kernel(mod_, "ink2_sconv_static");
    k_attn_splitkv_       = l0_.get_kernel(mod_, "ink2_rel_attn_splitkv");
    k_attn_combine_       = l0_.get_kernel(mod_, "ink2_rel_attn_combine_gate_sink");
    k_attn_pre_xmx_       = l0_.get_kernel(mod_, "ink2_rel_attn_prefill_xmx");
    k_moe_build_tiles32_  = l0_.get_kernel(mod_, "ink2_moe_build_tiles32");
    k_gather_f16_rows_    = l0_.get_kernel(mod_, "ink2_gather_f16_rows");
    k_argmax_             = l0_.get_kernel(mod_, "ink2_argmax");
    mod_xe2_              = l0_.load_module(kernel_dir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    k_topk_s1_            = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_            = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");
    k_mass_s1_            = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage1");
    k_mass_s2_            = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage2");
    if (cfg_.is_exl3) {
        k_exl3_swiglu_sc_ = l0_.get_kernel(mod_, "ink2_exl3_swiglu_softcap_had128_f16");
        k_logit_softcap_  = l0_.get_kernel(mod_, "ink2_logit_softcap_f32");
    }

    const char* dec128_env = std::getenv("XE_INK2_DEC128");
    const bool dec128_off = dec128_env != nullptr && dec128_env[0] != '\0' && std::strcmp(dec128_env, "0") == 0;
    if (!dec128_off) {
        const std::string stem = "inkling2_ops_decode128";
        const std::string aot = kernel_dir + "/" + stem + "_" + l0_.arch_tag_ + ".bin";
        const std::string spv = kernel_dir + "/" + stem + ".spv";
        const bool have_aot = !l0_.force_spirv_ && !l0_.arch_tag_.empty() && std::ifstream(aot, std::ios::binary).good();
        const bool have_spv = std::ifstream(spv, std::ios::binary).good();
        if (have_aot || have_spv) {
            mod_dec128_ = l0_.load_module(kernel_dir, "inkling2_ops_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
            k_embed_norm_128_          = l0_.get_kernel(mod_dec128_, "ink2_embed_norm");
            k_rms_norm_128_            = l0_.get_kernel(mod_dec128_, "ink2_rms_norm");
            k_attn_res_128_            = l0_.get_kernel(mod_dec128_, "ink2_attn_res");
            k_pair_rms_norm_128_       = l0_.get_kernel(mod_dec128_, "ink2_pair_rms_norm");
            k_blend_rms_norm_128_      = l0_.get_kernel(mod_dec128_, "ink2_blend_rms_norm");
            k_bf16_gemv_f32_128_       = l0_.get_kernel(mod_dec128_, "ink2_bf16_gemv_f32");
            k_ctrl_down_bf16_128_      = l0_.get_kernel(mod_dec128_, "ink2_ctrl_down_bf16");
            k_ctrl_up_f32_128_         = l0_.get_kernel(mod_dec128_, "ink2_ctrl_up_f32");
            k_nvfp4_w2_expert_128_     = l0_.get_kernel(mod_dec128_, "ink2_nvfp4_moe_w2_expert");
            k_moe_reduce_sconv_128_    = l0_.get_kernel(mod_dec128_, "ink2_moe_reduce_sconv");
            k_prologue_all_128_        = l0_.get_kernel(mod_dec128_, "ink2_attn_prologue_all");
            k_attn_local_1pass_128_    = l0_.get_kernel(mod_dec128_, "ink2_rel_attn_local_1pass");
            k_sconv_attn_res_m1_128_   = l0_.get_kernel(mod_dec128_, "ink2_sconv_attn_res_m1");
            k_moe_red_sconv_ar_m1_128_ = l0_.get_kernel(mod_dec128_, "ink2_moe_reduce_sconv_attnres_m1");
            k_msg_pair_rms_128_        = l0_.get_kernel(mod_dec128_, "ink2_msg_pair_rms");
            k_router_topk_128_         = l0_.get_kernel(mod_dec128_, "ink2_router_topk");
            k_nvfp4_w13_128_           = l0_.get_kernel(mod_dec128_, "ink2_nvfp4_moe_w13_swiglu");
            k_mxfp8_w13_128_           = l0_.get_kernel(mod_dec128_, "ink2_mxfp8_moe_w13_swiglu");
            k_mxfp8_w2_128_            = l0_.get_kernel(mod_dec128_, "ink2_mxfp8_moe_w2_combine");
            k_sconv_static_128_        = l0_.get_kernel(mod_dec128_, "ink2_sconv_static");
            k_attn_splitkv_128_        = l0_.get_kernel(mod_dec128_, "ink2_rel_attn_splitkv");
            k_attn_combine_128_        = l0_.get_kernel(mod_dec128_, "ink2_rel_attn_combine_gate_sink");
            k_argmax_128_              = l0_.get_kernel(mod_dec128_, "ink2_argmax");
            if (cfg_.is_exl3) {
                k_exl3_swiglu_sc_128_ = l0_.get_kernel(mod_dec128_, "ink2_exl3_swiglu_softcap_had128_f16");
                k_logit_softcap_128_  = l0_.get_kernel(mod_dec128_, "ink2_logit_softcap_f32");
            }
            use_dec128_ = true;
        } else {
            std::fprintf(stderr, "[inkling2] inkling2_ops_decode128 not found; using 256-GRF decode kernels\n");
        }
    }
}

void Inkling2Engine::load_exl3_kernels(const std::string& kernel_dir) {
    mod_exl3_     = l0_.load_module(kernel_dir, "qwen4_exl3",
                                    "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_exl3_128_ = l0_.load_module(kernel_dir, "qwen4_exl3_decode128",
                                    "-cl-std=CL3.0 -cl-mad-enable");
    auto assert_zero_spill = [](ze_kernel_handle_t k, const char* name) -> ze_kernel_handle_t {
        ze_kernel_properties_t zp{};
        zp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(zeKernelGetProperties(k, &zp), name);
        if (zp.spillMemSize != 0) {
            throw std::runtime_error(std::string("Fail-closed: Inkling2 EXL3 kernel ") + name +
                                     " violated 0-spill gate (spillMemSize=" + std::to_string(zp.spillMemSize) + ")");
        }
        return k;
    };

    k_exl3_in_f16_        = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_input_had128_bf16"), "exl3_input_had128_bf16");
    k_exl3_in_i8_         = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_input_had128_actq_g128"), "exl3_input_had128_actq_g128");
    k_exl3_moe_in_gu_f16_ = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_moe_input_had128_gu_bf16"), "exl3_moe_input_had128_gu_bf16");

    k_exl3_dense_dec_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b4"),  "exl3_mul1_dense_dec_b4");
    k_exl3_dense_dec_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b5"),  "exl3_mul1_dense_dec_b5");
    k_exl3_dense_dec_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b6"),  "exl3_mul1_dense_dec_b6");
    k_exl3_dense_dec_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b7"),  "exl3_mul1_dense_dec_b7");
    k_exl3_dense_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b8"),  "exl3_mul1_dense_dec_b8");
    k_exl3_dense_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b10"), "exl3_mul1_dense_dec_b10");
    k_exl3_dense_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b12"), "exl3_mul1_dense_dec_b12");
    k_exl3_dense_dec_[7] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b14"), "exl3_mul1_dense_dec_b14");
    k_exl3_dense_dec_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b16"), "exl3_mul1_dense_dec_b16");
    exl3_sk_ = exl3_dec_sk_load(l0_, mod_exl3_128_);   // Split-K narrow-N decode (XE_EXL3_NO_SK=1 disables)

    k_exl3_lmhead_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b8"),  "exl3_mul1_lmhead_dec_b8");
    k_exl3_lmhead_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b10"), "exl3_mul1_lmhead_dec_b10");
    k_exl3_lmhead_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b12"), "exl3_mul1_lmhead_dec_b12");
    k_exl3_lmhead_dec_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b16"), "exl3_mul1_lmhead_dec_b16");

    k_exl3_moe_dec_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b4"),  "exl3_mul1_moe_dec_b4");
    k_exl3_moe_dec_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b5"),  "exl3_mul1_moe_dec_b5");
    k_exl3_moe_dec_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b6"),  "exl3_mul1_moe_dec_b6");
    k_exl3_moe_dec_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b7"),  "exl3_mul1_moe_dec_b7");
    k_exl3_moe_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b8"),  "exl3_mul1_moe_dec_b8");
    k_exl3_moe_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b10"), "exl3_mul1_moe_dec_b10");
    k_exl3_moe_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b12"), "exl3_mul1_moe_dec_b12");

    k_exl3_moe_pre32_f16_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b4"),  "exl3_mul1_moe_pre32_f16_b4");
    k_exl3_moe_pre32_f16_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b5"),  "exl3_mul1_moe_pre32_f16_b5");
    k_exl3_moe_pre32_f16_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b6"),  "exl3_mul1_moe_pre32_f16_b6");
    k_exl3_moe_pre32_f16_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b7"),  "exl3_mul1_moe_pre32_f16_b7");
    k_exl3_moe_pre32_f16_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b8"),  "exl3_mul1_moe_pre32_f16_b8");
    k_exl3_moe_pre32_f16_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b10"), "exl3_mul1_moe_pre32_f16_b10");
    k_exl3_moe_pre32_f16_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_pre32_f16_b12"), "exl3_mul1_moe_pre32_f16_b12");

    k_exl3_dense_pre_i8_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b4"),  "exl3_mul1_dense_pre_i8_b4");
    k_exl3_dense_pre_i8_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b5"),  "exl3_mul1_dense_pre_i8_b5");
    k_exl3_dense_pre_i8_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b6"),  "exl3_mul1_dense_pre_i8_b6");
    k_exl3_dense_pre_i8_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b7"),  "exl3_mul1_dense_pre_i8_b7");
    k_exl3_dense_pre_i8_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b8"),  "exl3_mul1_dense_pre_i8_b8");
    k_exl3_dense_pre_i8_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b10"), "exl3_mul1_dense_pre_i8_b10");

    k_exl3_dense_pre_f16_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b4"),  "exl3_mul1_dense_pre_f16_b4");
    k_exl3_dense_pre_f16_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b5"),  "exl3_mul1_dense_pre_f16_b5");
    k_exl3_dense_pre_f16_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b6"),  "exl3_mul1_dense_pre_f16_b6");
    k_exl3_dense_pre_f16_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b7"),  "exl3_mul1_dense_pre_f16_b7");
    k_exl3_dense_pre_f16_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b8"),  "exl3_mul1_dense_pre_f16_b8");
    k_exl3_dense_pre_f16_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b10"), "exl3_mul1_dense_pre_f16_b10");
    k_exl3_dense_pre_f16_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b12"), "exl3_mul1_dense_pre_f16_b12");
    k_exl3_dense_pre_f16_[7] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b14"), "exl3_mul1_dense_pre_f16_b14");
    k_exl3_dense_pre_f16_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b16"), "exl3_mul1_dense_pre_f16_b16");

    // Qwen4 grouped EXL3 MoE prefill (raw1024 exact-FP16 + i8u8 per-row-INT8 gate/up; prefill chunks only).
    // Loaded best-effort: launch_exl3_moe falls back to the per-32-route pre32 path when absent.
    if (ze_kernel_handle_t h = l0_.try_get_kernel(mod_exl3_128_, "exl3_moe_input_had128_gu_pos_f16")) {
        k_exl3_moe_in_gu_pos_f16_ = assert_zero_spill(h, "exl3_moe_input_had128_gu_pos_f16");
    }
    if (ze_kernel_handle_t h = l0_.try_get_kernel(mod_exl3_128_, "exl3_moe_input_had128_gu_pos_i8")) {
        k_exl3_moe_in_gu_pos_i8_ = assert_zero_spill(h, "exl3_moe_input_had128_gu_pos_i8");
    }
    static constexpr const char* kMoeBitNames[kExl3NumMoeBitrates] = {"b4", "b5", "b6", "b7", "b8", "b10", "b12"};
    for (size_t i = 0; i < k_exl3_moe_pre_raw_t128_.size(); ++i) {
        const std::string n128 = std::string("exl3_mul1_moe_pre_raw_t128_") + kMoeBitNames[i];
        const std::string n256 = std::string("exl3_mul1_moe_pre_raw_t256_") + kMoeBitNames[i];
        if (ze_kernel_handle_t h = l0_.try_get_kernel(mod_exl3_, n128)) {
            k_exl3_moe_pre_raw_t128_[i] = assert_zero_spill(h, n128.c_str());
        }
        if (ze_kernel_handle_t h = l0_.try_get_kernel(mod_exl3_, n256)) {
            k_exl3_moe_pre_raw_t256_[i] = assert_zero_spill(h, n256.c_str());
        }
    }
    for (size_t i = 0; i < k_exl3_moe_pre_i8u8_t128_.size(); ++i) {
        const std::string n = std::string("exl3_mul1_moe_pre_i8u8_t128_") + kMoeBitNames[i];
        if (ze_kernel_handle_t h = l0_.try_get_kernel(mod_exl3_, n)) {
            k_exl3_moe_pre_i8u8_t128_[i] = assert_zero_spill(h, n.c_str());
        }
    }
    k_exl3_swiglu_sorted_asum_ = assert_zero_spill(
        l0_.get_kernel(mod_, "ink2_exl3_swiglu_softcap_had128_sorted_asum_f16"),
        "ink2_exl3_swiglu_softcap_had128_sorted_asum_f16");

    // L2-strip dequant-once dense EXL3 prefill (kernels/exl3_dense_prefill_l2.cl; XE_EXL3_DENSE_STRIP=0 rolls back).
    exl3_dp_enabled_ = exl3_dp_parse_enable_env(std::getenv("XE_EXL3_DENSE_STRIP"));
    exl3_dp_int8_ = (cfg_.exl3_prefill_dtype == Exl3PrefillDtype::Int8) ||
                    (cfg_.exl3_prefill_dtype == Exl3PrefillDtype::Auto && kInk2Exl3DpAutoInt8);
    if (exl3_dp_enabled_) {
        exl3_dp_ = exl3_dp_load_kernels(l0_, kernel_dir, exl3_dp_int8_, k_exl3_in_f16_, k_exl3_in_i8_);
        exl3_dp_attach_decode128_prep(l0_, exl3_dp_, mod_exl3_128_);
    }
}

void Inkling2Engine::upload_weights(const SafetensorsStore& st, const Exl3Config* ecfg) {
    const int D = cfg_.hidden_size;
    const float q_scale = 1.0f / std::sqrt((float)D);
    const int hw = (int)std::thread::hardware_concurrency();
    const int exl3_threads = std::max(1, std::min(16, hw > 0 ? hw : 4));

    // embed: EXL3 ring (.trellis + .signs) OR BF16/F16 weight
    if (cfg_.is_exl3 && st.has("model.llm.embed.trellis")) {
        const auto& tr = st.get("model.llm.embed.trellis");
        if (tr.dtype != "I16" || tr.shape.size() != 2 || tr.shape[0] != cfg_.vocab_size) {
            throw std::runtime_error("Fail-closed Inkling2 EXL3 embed.trellis mismatch");
        }
        const auto& sg = st.get("model.llm.embed.signs");
        size_t sg_elems = 1;
        for (int64_t s : sg.shape) sg_elems *= (size_t)s;
        if (sg_elems != (size_t)D) {
            throw std::runtime_error("Fail-closed Inkling2 EXL3 embed.signs size mismatch");
        }
        std::vector<float> signs_f32((size_t)D);
        if (sg.dtype == "F16") {
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(sg.data);
            for (int i = 0; i < D; ++i) signs_f32[(size_t)i] = exl3_f16_to_f32(sp[i]);
        } else if (sg.dtype == "BF16") {
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(sg.data);
            for (int i = 0; i < D; ++i) signs_f32[(size_t)i] = exl3_bf16_to_f32(sp[i]);
        } else if (sg.dtype == "F32") {
            std::memcpy(signs_f32.data(), sg.data, (size_t)D * sizeof(float));
        } else {
            throw std::runtime_error("Fail-closed Inkling2 EXL3 embed.signs dtype: " + sg.dtype);
        }
        std::vector<uint16_t> emb_bf16((size_t)cfg_.vocab_size * (size_t)D);
        exl3_unpack_embed_tokens_bf16(reinterpret_cast<const uint16_t*>(tr.data),
                                      cfg_.vocab_size, (int)tr.shape[1],
                                      signs_f32.data(), D, emb_bf16.data(), exl3_threads);
        w_embed_ = l0_.alloc_device(emb_bf16.size() * sizeof(uint16_t));
        h2d_chunked(l0_, w_embed_, emb_bf16.data(), emb_bf16.size() * sizeof(uint16_t));
    } else {
        auto& emb = st.get("model.llm.embed.weight");
        w_embed_ = upload_bf16_or_f16(l0_, emb, "model.llm.embed.weight", {cfg_.vocab_size, D});
    }

    {
        auto& en = st.get("model.llm.embed_norm.weight");
        w_embed_norm_ = upload_bf16_or_f16(l0_, en, "model.llm.embed_norm.weight", {D});
    }
    {
        auto& fn = st.get("model.llm.norm.weight");
        w_final_norm_ = upload_bf16_or_f16(l0_, fn, "model.llm.norm.weight", {D});
    }

    // unembed: EXL3 (.trellis/.suh/.svh) OR BF16/F16 weight
    if (cfg_.is_exl3 && st.has("model.llm.unembed.trellis")) {
        const auto& lm_meta = ecfg->require_exl3_mul1("model.llm.unembed");
        if (exl3_lmhead_bits2_index(lm_meta.bits2) < 0) {
            throw std::runtime_error("Fail-closed Inkling2 EXL3 unembed bits2=" +
                                     std::to_string(lm_meta.bits2) + " unsupported (supported: 8, 10, 12, 16)");
        }
        unembed_exl3_ = load_ink2_exl3_linear(l0_, st, *ecfg, {"model.llm.unembed"},
                                              D, cfg_.unpadded_vocab_size, exl3_threads,
                                              /*allow_padded_n=*/true);
    } else {
        auto& un = st.get("model.llm.unembed.weight");
        w_unembed_ = upload_bf16_or_f16(l0_, un, "model.llm.unembed.weight", {cfg_.vocab_size, D});
    }

    // AttnRes pseudo-queries (pre-scaled by D^-0.5)
    attn_queries_.resize(cfg_.num_layers - 1);
    for (int i = 1; i < cfg_.num_layers; ++i) {
        std::string name = "model.llm.attn_res.attn_queries." + std::to_string(i - 1);
        auto& t = st.get(name);
        if (cfg_.is_local[i]) check_tensor(t, name, "F32", {D});
        else                  check_tensor(t, name, "F32", {3, D});
        attn_queries_[i - 1] = upload_scaled_f32(l0_, t, q_scale);
    }
    mlp_queries_.resize(cfg_.num_layers);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        std::string name = "model.llm.attn_res.mlp_queries." + std::to_string(i);
        auto& t = st.get(name);
        check_tensor(t, name, "F32", {D});
        mlp_queries_[i] = upload_scaled_f32(l0_, t, q_scale);
    }
    {
        auto& t = st.get("model.llm.attn_res.output_query");
        check_tensor(t, "model.llm.attn_res.output_query", "F32", {D});
        output_query_ = upload_scaled_f32(l0_, t, q_scale);
    }

    // Cross-pass message queries: per core layer -> [4, D] = (attn, k, v, mlp) * D^-0.5
    int n_core = cfg_.core_end - cfg_.core_start;
    auto& mq_raw = st.get("model.llm.middle_cycle_cross_pass_queries");
    auto& mkv_raw = st.get("model.llm.middle_cycle_cross_pass_kv_queries");
    check_tensor(mq_raw, "middle_cycle_cross_pass_queries", "F32", {2 * n_core, D});
    check_tensor(mkv_raw, "middle_cycle_cross_pass_kv_queries", "F32", {2 * n_core, D});
    const float* mq_p = reinterpret_cast<const float*>(mq_raw.data);
    const float* mkv_p = reinterpret_cast<const float*>(mkv_raw.data);
    message_queries_.resize(n_core);
    for (int c = 0; c < n_core; ++c) {
        std::vector<float> buf(4 * D);
        for (int d = 0; d < D; ++d) {
            buf[0 * D + d] = mq_p[(2 * c + 0) * D + d] * q_scale;  // attn
            buf[1 * D + d] = mkv_p[(2 * c + 0) * D + d] * q_scale; // k
            buf[2 * D + d] = mkv_p[(2 * c + 1) * D + d] * q_scale; // v
            buf[3 * D + d] = mq_p[(2 * c + 1) * D + d] * q_scale;  // mlp
        }
        message_queries_[c] = l0_.alloc_device(buf.size() * sizeof(float));
        l0_.h2d(message_queries_[c], buf.data(), buf.size() * sizeof(float));
        l0_.sync();
    }

    // Per-layer weights
    layers_.resize(cfg_.num_layers);
    int n_nvfp4 = 0, n_mxfp8 = 0, n_exl3_attn = 0, n_exl3_moe = 0;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        lw.is_local = cfg_.is_local[l];
        lw.is_core = (l >= cfg_.core_start && l < cfg_.core_end);
        std::string lp_no_dot = "model.llm.layers." + std::to_string(l);
        std::string p = lp_no_dot + ".";

        // Input norms
        if (lw.is_local) {
            auto& t = st.get(p + "attn_norm.weight");
            lw.attn_norm_w = upload_bf16_or_f16(l0_, t, p + "attn_norm.weight", {D});
        } else {
            auto& tq = st.get(p + "q_input_norm.weight");
            auto& tk = st.get(p + "k_input_norm.weight");
            auto& tv = st.get(p + "v_input_norm.weight");
            auto to_bf16 = [](const TensorView& t, const std::string& nm, int n_el) {
                if (t.shape != std::vector<int64_t>{n_el}) throw std::runtime_error("Inkling2 shape mismatch for " + nm);
                std::vector<uint16_t> out((size_t)n_el);
                if (t.dtype == "BF16") {
                    std::memcpy(out.data(), t.data, (size_t)n_el * 2);
                } else if (t.dtype == "F16") {
                    const uint16_t* sp = reinterpret_cast<const uint16_t*>(t.data);
                    for (int i = 0; i < n_el; ++i) out[(size_t)i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(sp[i]));
                } else {
                    throw std::runtime_error("Inkling2 dtype mismatch for " + nm);
                }
                return out;
            };
            std::vector<uint16_t> packed(3 * (size_t)D);
            auto bq = to_bf16(tq, p + "q_input_norm.weight", D);
            auto bk = to_bf16(tk, p + "k_input_norm.weight", D);
            auto bv = to_bf16(tv, p + "v_input_norm.weight", D);
            std::memcpy(packed.data() + 0 * D, bq.data(), (size_t)D * 2);
            std::memcpy(packed.data() + 1 * D, bk.data(), (size_t)D * 2);
            std::memcpy(packed.data() + 2 * D, bv.data(), (size_t)D * 2);
            lw.attn_norm_w = l0_.alloc_device((size_t)3 * D * 2);
            l0_.h2d(lw.attn_norm_w, packed.data(), (size_t)3 * D * 2);
            l0_.sync();
        }
        {
            auto& t = st.get(p + "mlp_norm.weight");
            lw.mlp_norm_w = upload_bf16_or_f16(l0_, t, p + "mlp_norm.weight", {D});
        }

        // Attention projections: XeFITQ v4.1 OR EXL3 (mul1) OR BF16 fused w_all_qkv + wo_ud
        if (cfg_.is_xefitq_v4 && XeFitqV4Linear::has_layer(st, p + "attn.wq_du")) {
            lw.attn_is_xefitq = true;
            lw.wq_xefitq.load(l0_, st, nullptr, p + "attn.wq_du");
            lw.wr_xefitq.load(l0_, st, nullptr, p + "attn.wr_du");
            lw.wgate_attn_xefitq.load(l0_, st, nullptr, p + "attn.gate_attn");
            lw.wk_xefitq.load(l0_, st, nullptr, p + "attn.wk_dv");
            lw.wv_xefitq.load(l0_, st, nullptr, p + "attn.wv_dv");
            lw.wo_xefitq.load(l0_, st, nullptr, p + "attn.wo_ud");
            if (xefitq_state_) {
                xefitq_state_->info.total_vram_bytes +=
                    lw.wq_xefitq.total_vram_bytes() + lw.wr_xefitq.total_vram_bytes() +
                    lw.wgate_attn_xefitq.total_vram_bytes() + lw.wk_xefitq.total_vram_bytes() +
                    lw.wv_xefitq.total_vram_bytes() + lw.wo_xefitq.total_vram_bytes();
            }

            auto& ws = st.get(p + "attn.attn_sink_proj.weight");
            lw.w_sink_bf16 = upload_bf16_or_f16(l0_, ws, p + "attn.attn_sink_proj.weight", {24, D});

            if (!lw.is_local) {
                auto& ksw = st.get(p + "attn.k_sconv.static_w");
                auto& vsw = st.get(p + "attn.v_sconv.static_w");
                auto& kwp = st.get(p + "attn.k_sconv.weight_proj");
                auto& vwp = st.get(p + "attn.v_sconv.weight_proj");
                lw.k_sconv_w = upload_bf16_or_f16(l0_, ksw, p + "attn.k_sconv.static_w", {4, 1024});
                lw.v_sconv_w = upload_bf16_or_f16(l0_, vsw, p + "attn.v_sconv.static_w", {4, 1024});
                lw.w_dk_bf16 = upload_bf16_or_f16(l0_, kwp, p + "attn.k_sconv.weight_proj", {32, D});
                lw.w_dv_bf16 = upload_bf16_or_f16(l0_, vwp, p + "attn.v_sconv.weight_proj", {32, D});
            } else {
                auto& kw = st.get(p + "attn.k_sconv.weight");
                auto& vw = st.get(p + "attn.v_sconv.weight");
                lw.k_sconv_w = upload_bf16_or_f16(l0_, kw, p + "attn.k_sconv.weight", {1024, 1, 4});
                lw.v_sconv_w = upload_bf16_or_f16(l0_, vw, p + "attn.v_sconv.weight", {1024, 1, 4});
            }
        } else if (cfg_.is_exl3 && st.has(p + "attn.wq_du.trellis")) {
            lw.attn_is_exl3 = true;
            ++n_exl3_attn;
            lw.qside_exl3 = load_ink2_exl3_linear(l0_, st, *ecfg,
                {p + "attn.wq_du", p + "attn.wr_du", p + "attn.gate_attn"}, D, 6528, exl3_threads);
            lw.wk_exl3 = load_ink2_exl3_linear(l0_, st, *ecfg, {p + "attn.wk_dv"}, D, 1024, exl3_threads);
            lw.wv_exl3 = load_ink2_exl3_linear(l0_, st, *ecfg, {p + "attn.wv_dv"}, D, 1024, exl3_threads);
            lw.wo_exl3 = load_ink2_exl3_linear(l0_, st, *ecfg, {p + "attn.wo_ud"}, 3072, D, exl3_threads);

            auto& ws = st.get(p + "attn.attn_sink_proj.weight");
            lw.w_sink_bf16 = upload_bf16_or_f16(l0_, ws, p + "attn.attn_sink_proj.weight", {24, D});

            if (!lw.is_local) {
                auto& ksw = st.get(p + "attn.k_sconv.static_w");
                auto& vsw = st.get(p + "attn.v_sconv.static_w");
                auto& kwp = st.get(p + "attn.k_sconv.weight_proj");
                auto& vwp = st.get(p + "attn.v_sconv.weight_proj");
                lw.k_sconv_w = upload_bf16_or_f16(l0_, ksw, p + "attn.k_sconv.static_w", {4, 1024});
                lw.v_sconv_w = upload_bf16_or_f16(l0_, vsw, p + "attn.v_sconv.static_w", {4, 1024});
                lw.w_dk_bf16 = upload_bf16_or_f16(l0_, kwp, p + "attn.k_sconv.weight_proj", {32, D});
                lw.w_dv_bf16 = upload_bf16_or_f16(l0_, vwp, p + "attn.v_sconv.weight_proj", {32, D});
            } else {
                auto& kw = st.get(p + "attn.k_sconv.weight");
                auto& vw = st.get(p + "attn.v_sconv.weight");
                lw.k_sconv_w = upload_bf16_or_f16(l0_, kw, p + "attn.k_sconv.weight", {1024, 1, 4});
                lw.v_sconv_w = upload_bf16_or_f16(l0_, vw, p + "attn.v_sconv.weight", {1024, 1, 4});
            }
        } else {
            auto& wq = st.get(p + "attn.wq_du.weight");
            auto& wr = st.get(p + "attn.wr_du.weight");
            auto& wg = st.get(p + "attn.gate_attn.weight");
            auto& ws = st.get(p + "attn.attn_sink_proj.weight");
            auto& wk = st.get(p + "attn.wk_dv.weight");
            auto& wv = st.get(p + "attn.wv_dv.weight");
            auto& wo = st.get(p + "attn.wo_ud.weight");
            check_tensor(wq, p + "attn.wq_du.weight", "BF16", {3072, D});
            check_tensor(wr, p + "attn.wr_du.weight", "BF16", {384, D});
            check_tensor(wg, p + "attn.gate_attn.weight", "BF16", {3072, D});
            check_tensor(ws, p + "attn.attn_sink_proj.weight", "BF16", {24, D});
            check_tensor(wk, p + "attn.wk_dv.weight", "BF16", {1024, D});
            check_tensor(wv, p + "attn.wv_dv.weight", "BF16", {1024, D});
            check_tensor(wo, p + "attn.wo_ud.weight", "BF16", {D, 3072});
            lw.n_all_qkv = lw.is_local ? 8608 : 8672;
            lw.w_all_qkv = l0_.alloc_device((size_t)lw.n_all_qkv * D * 2);
            l0_.memset_zero(lw.w_all_qkv, (size_t)lw.n_all_qkv * D * 2);
            uint8_t* dst = static_cast<uint8_t*>(lw.w_all_qkv);
            l0_.h2d(dst + (size_t)0           * D * 2, wq.data, wq.nbytes);
            l0_.h2d(dst + (size_t)QSIDE_R_OFF * D * 2, wr.data, wr.nbytes);
            l0_.h2d(dst + (size_t)QSIDE_G_OFF * D * 2, wg.data, wg.nbytes);
            l0_.h2d(dst + (size_t)QSIDE_S_OFF * D * 2, ws.data, ws.nbytes);
            l0_.h2d(dst + (size_t)6560        * D * 2, wk.data, wk.nbytes);
            l0_.h2d(dst + (size_t)7584        * D * 2, wv.data, wv.nbytes);
            lw.wo_ud = upload_raw(l0_, wo);
            if (!lw.is_local) {
                auto& ksw = st.get(p + "attn.k_sconv.static_w");
                auto& vsw = st.get(p + "attn.v_sconv.static_w");
                auto& kwp = st.get(p + "attn.k_sconv.weight_proj");
                auto& vwp = st.get(p + "attn.v_sconv.weight_proj");
                check_tensor(ksw, p + "attn.k_sconv.static_w", "BF16", {4, 1024});
                check_tensor(vsw, p + "attn.v_sconv.static_w", "BF16", {4, 1024});
                check_tensor(kwp, p + "attn.k_sconv.weight_proj", "BF16", {32, D});
                check_tensor(vwp, p + "attn.v_sconv.weight_proj", "BF16", {32, D});
                lw.k_sconv_w = upload_raw(l0_, ksw);
                lw.v_sconv_w = upload_raw(l0_, vsw);
                l0_.h2d(dst + (size_t)8608 * D * 2, kwp.data, kwp.nbytes);
                l0_.h2d(dst + (size_t)8640 * D * 2, vwp.data, vwp.nbytes);
            } else {
                auto& kw = st.get(p + "attn.k_sconv.weight");
                auto& vw = st.get(p + "attn.v_sconv.weight");
                check_tensor(kw, p + "attn.k_sconv.weight", "BF16", {1024, 1, 4});
                check_tensor(vw, p + "attn.v_sconv.weight", "BF16", {1024, 1, 4});
                lw.k_sconv_w = upload_raw(l0_, kw);
                lw.v_sconv_w = upload_raw(l0_, vw);
            }
        }
        {
            auto& qs = st.get(p + "attn.q_l2_clip.scale");
            auto& rs = st.get(p + "attn.rel_l2_clip.scale");
            auto& rp = st.get(p + "attn.rel_logits_proj.proj");
            lw.q_scale  = upload_bf16_or_f16(l0_, qs, p + "attn.q_l2_clip.scale", {24, 128});
            lw.r_scale  = upload_bf16_or_f16(l0_, rs, p + "attn.rel_l2_clip.scale", {24, 16});
            lw.rel_proj = upload_bf16_or_f16(l0_, rp, p + "attn.rel_logits_proj.proj", {16, 1024});
        }
        {
            auto& asw = st.get(p + "attn_sconv.weight");
            auto& msw = st.get(p + "mlp_sconv.weight");
            lw.attn_sconv_w = upload_bf16_or_f16(l0_, asw, p + "attn_sconv.weight", {D, 1, 4});
            lw.mlp_sconv_w  = upload_bf16_or_f16(l0_, msw, p + "mlp_sconv.weight", {D, 1, 4});
        }

        // Router & MoE Experts (fail-closed format detection)
        {
            auto& gw = st.get(p + "mlp.gate.weight");
            auto& gb = st.get(p + "mlp.gate.bias");
            lw.gate_w = upload_bf16_or_f16(l0_, gw, p + "mlp.gate.weight", {128, D});
            check_tensor(gb, p + "mlp.gate.bias", "F32", {128});
            lw.gate_bias = upload_raw(l0_, gb);
        }

        const bool has_exl3_moe_hf = cfg_.is_exl3 && st.has(p + "mlp.experts.0.gate_proj.trellis");
        const bool has_exl3_moe_w1 = cfg_.is_exl3 && st.has(p + "mlp.experts.0.w1.trellis");
        if (has_exl3_moe_hf || has_exl3_moe_w1) {
            lw.moe_exl3.is_exl3 = true;
            ++n_exl3_moe;
            const std::string g_name = has_exl3_moe_hf ? "gate_proj" : "w1";
            const std::string u_name = has_exl3_moe_hf ? "up_proj"   : "w3";
            const std::string d_name = has_exl3_moe_hf ? "down_proj" : "w2";
            load_ink2_exl3_moe_proj(l0_, st, *ecfg, lp_no_dot, g_name, cfg_.n_experts, D, cfg_.intermediate_size,
                                    exl3_threads, lw.moe_exl3.bg, lw.moe_exl3.w_gate, lw.moe_exl3.suh_gate, lw.moe_exl3.svh_gate);
            load_ink2_exl3_moe_proj(l0_, st, *ecfg, lp_no_dot, u_name, cfg_.n_experts, D, cfg_.intermediate_size,
                                    exl3_threads, lw.moe_exl3.bu, lw.moe_exl3.w_up, lw.moe_exl3.suh_up, lw.moe_exl3.svh_up);
            load_ink2_exl3_moe_proj(l0_, st, *ecfg, lp_no_dot, d_name, cfg_.n_experts, cfg_.intermediate_size, D,
                                    exl3_threads, lw.moe_exl3.bd, lw.moe_exl3.w_down, lw.moe_exl3.suh_down, lw.moe_exl3.svh_down);
        } else {
            auto& w13 = st.get(p + "mlp.experts.w13_weight");
            auto& s13 = st.get(p + "mlp.experts.w13_weight_scale");
            auto& w2  = st.get(p + "mlp.experts.w2_weight");
            auto& s2  = st.get(p + "mlp.experts.w2_weight_scale");
            if (w13.dtype == "U8") {
                lw.is_mxfp8 = false;
                ++n_nvfp4;
                check_tensor(w13, p + "w13_weight", "U8", {128, 2304, 1152});
                check_tensor(s13, p + "w13_weight_scale", "F8_E4M3", {128, 2304, 144});
                check_tensor(w2,  p + "w2_weight", "U8", {128, 2304, 576});
                check_tensor(s2,  p + "w2_weight_scale", "F8_E4M3", {128, 2304, 72});
                auto& a13 = st.get(p + "mlp.experts.w13_weight_amax");
                auto& d13 = st.get(p + "mlp.experts.w13_weight_outer_scale_denominator");
                auto& a2  = st.get(p + "mlp.experts.w2_weight_amax");
                auto& d2  = st.get(p + "mlp.experts.w2_weight_outer_scale_denominator");
                check_tensor(a13, p + "w13_amax", "F32", {128});
                check_tensor(d13, p + "w13_denom", "F32", {1});
                check_tensor(a2,  p + "w2_amax", "F32", {128});
                check_tensor(d2,  p + "w2_denom", "F32", {1});
                lw.w13_w = upload_raw(l0_, w13);
                check_e4m3_no_nan(s13, p + "w13_weight_scale");
                check_e4m3_no_nan(s2, p + "w2_weight_scale");
                lw.w13_s = upload_raw(l0_, s13);
                auto make_outer = [&](const TensorView& am, const TensorView& dn) -> void* {
                    float denom_v = 0.0f;
                    std::memcpy(&denom_v, dn.data, sizeof(float));
                    if (denom_v == 0.0f) throw std::runtime_error("Zero NVFP4 outer_scale_denominator");
                    std::vector<float> out(128);
                    const float* ap = reinterpret_cast<const float*>(am.data);
                    for (int e = 0; e < 128; ++e) out[e] = (float)(((double)ap[e] / (double)denom_v) * 4194304.0);
                    void* dev = l0_.alloc_device(128 * sizeof(float));
                    l0_.h2d(dev, out.data(), 128 * sizeof(float));
                    l0_.sync();
                    return dev;
                };
                lw.w13_outer = make_outer(a13, d13);
                lw.w2_w = upload_raw(l0_, w2);
                lw.w2_s = upload_raw(l0_, s2);
                lw.w2_outer = make_outer(a2, d2);
            } else if (w13.dtype == "F8_E4M3") {
                lw.is_mxfp8 = true;
                ++n_mxfp8;
                check_tensor(w13, p + "w13_weight", "F8_E4M3", {128, 2304, 2304});
                check_tensor(s13, p + "w13_weight_scale", "U8", {128, 2304, 72});
                check_tensor(w2,  p + "w2_weight", "F8_E4M3", {128, 2304, 1152});
                check_tensor(s2,  p + "w2_weight_scale", "U8", {128, 2304, 36});
                lw.w13_w = upload_raw(l0_, w13);
                check_e4m3_no_nan(w13, p + "w13_weight");
                check_e4m3_no_nan(w2, p + "w2_weight");
                check_e8m0_no_ff(s13, p + "w13_weight_scale");
                check_e8m0_no_ff(s2, p + "w2_weight_scale");
                lw.w13_s = upload_raw(l0_, s13);
                lw.w2_w = upload_raw(l0_, w2);
                lw.w2_s = upload_raw(l0_, s2);
            } else {
                throw std::runtime_error("Unknown MoE expert dtype at layer " + std::to_string(l) +
                                         ": " + w13.dtype + " (DNR-014 fail-closed)");
            }
        }

        // Core layer loop controllers
        if (lw.is_core) {
            const char* streams[4] = {"attn", "k", "v", "mlp"};
            size_t down_bytes = (size_t)cfg_.gate_rank * (2 * D) * 2;
            size_t half_gf_bytes = (size_t)D * cfg_.gate_rank * 2;
            lw.ctrl_down = l0_.alloc_device(4 * down_bytes);
            lw.ctrl_gf   = l0_.alloc_device(4 * 2 * half_gf_bytes);
            uint8_t* dd = static_cast<uint8_t*>(lw.ctrl_down);
            uint8_t* dg = static_cast<uint8_t*>(lw.ctrl_gf);
            for (int s = 0; s < 4; ++s) {
                std::string cp = p + "controllers." + streams[s] + ".";
                auto& dw = st.get(cp + "down_weight");
                auto& gw = st.get(cp + "gain_weight");
                auto& fw = st.get(cp + "forget_weight");
                check_tensor(dw, cp + "down_weight", "BF16", {cfg_.gate_rank, 2 * D});
                check_tensor(gw, cp + "gain_weight", "BF16", {D, cfg_.gate_rank});
                check_tensor(fw, cp + "forget_weight", "BF16", {D, cfg_.gate_rank});
                l0_.h2d(dd + s * down_bytes, dw.data, dw.nbytes);
                l0_.h2d(dg + s * (2 * half_gf_bytes), gw.data, gw.nbytes);
                l0_.h2d(dg + s * (2 * half_gf_bytes) + half_gf_bytes, fw.data, fw.nbytes);
            }
        }
    }
    l0_.sync();
    std::printf("[inkling2] Uploaded weights: %d EXL3-attn, %d EXL3-MoE, %d NVFP4, %d MXFP8 (%.2f GiB)\n",
                n_exl3_attn, n_exl3_moe, n_nvfp4, n_mxfp8,
                (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void Inkling2Engine::alloc_state_and_scratch() {
    const int D = cfg_.hidden_size;
    // Build 48-visit schedule: prelude [0..5] + core [6..17] x 3 + coda [18..23]
    auto make_schedule = [&]() {
        std::vector<Inkling2Visit> sched;
        for (int i = 0; i < cfg_.core_start; ++i) sched.push_back({i, 0, cfg_.is_local[i]});
        for (int p = 0; p < cfg_.num_passes; ++p) {
            for (int i = cfg_.core_start; i < cfg_.core_end; ++i) {
                sched.push_back({i, p, cfg_.is_local[i]});
            }
        }
        for (int i = cfg_.core_end; i < cfg_.num_layers; ++i) sched.push_back({i, 0, cfg_.is_local[i]});
        return sched;
    };

    visits_by_slot_.resize((size_t)num_slots_);
    for (int s = 0; s < num_slots_; ++s) {
        visits_by_slot_[(size_t)s] = make_schedule();
    }

    {
        size_t exact_kv = 0;
        for (const auto& v : visits_by_slot_[0]) {
            size_t cap = (size_t)(v.is_local ? ring_cap_ : max_seq_);
            exact_kv += 2ULL * cap * 8ULL * 128ULL * 2ULL;
            exact_kv += 2ULL * 16ULL * 1024ULL * 2ULL + 2ULL * 16ULL * (size_t)D * 2ULL;
        }
        exact_kv *= (size_t)num_slots_;
        l0_.check_vram_budget(exact_kv + (512ULL << 20), "Inkling-2-Mini (KV + scratch)");
    }

    for (int s = 0; s < num_slots_; ++s) {
        for (auto& v : visits_by_slot_[(size_t)s]) {
            v.kv_cap = v.is_local ? ring_cap_ : max_seq_;
        }
    }
    // Contiguous per-visit slabs across all slots: the batched slot kernels index slab base +
    // slot_id * kv_bytes, so any slot set (canonical or not) replays one recorded command list.
    {
        const size_t nvis = visits_by_slot_[0].size();
        slab_k_.assign(nvis, nullptr);
        slab_v_.assign(nvis, nullptr);
        slab_kring_.assign(nvis, nullptr);
        slab_vring_.assign(nvis, nullptr);
        slab_attnring_.assign(nvis, nullptr);
        slab_mlpring_.assign(nvis, nullptr);
        for (size_t vi = 0; vi < nvis; ++vi) {
            const int cap = visits_by_slot_[0][vi].kv_cap;
            const size_t kv_bytes = (size_t)cap * 8 * 128 * 2;
            slab_k_[(size_t)vi] = l0_.alloc_device((size_t)num_slots_ * kv_bytes);
            slab_v_[(size_t)vi] = l0_.alloc_device((size_t)num_slots_ * kv_bytes);
            // Zeroed once: the prompt-chunk attention reads whole 16-key V tiles (unwritten keys get P = 0).
            l0_.memset_zero(slab_k_[(size_t)vi], (size_t)num_slots_ * kv_bytes);
            l0_.memset_zero(slab_v_[(size_t)vi], (size_t)num_slots_ * kv_bytes);
            slab_kring_[(size_t)vi]    = l0_.alloc_device((size_t)num_slots_ * 16 * 1024 * 2);
            slab_vring_[(size_t)vi]    = l0_.alloc_device((size_t)num_slots_ * 16 * 1024 * 2);
            slab_attnring_[(size_t)vi] = l0_.alloc_device((size_t)num_slots_ * 16 * (size_t)D * 2);
            slab_mlpring_[(size_t)vi]  = l0_.alloc_device((size_t)num_slots_ * 16 * (size_t)D * 2);
            for (int s = 0; s < num_slots_; ++s) {
                auto& v = visits_by_slot_[(size_t)s][vi];
                uint8_t* bk = static_cast<uint8_t*>(slab_k_[(size_t)vi]);
                uint8_t* bv = static_cast<uint8_t*>(slab_v_[(size_t)vi]);
                v.k_cache   = bk + (size_t)s * kv_bytes;
                v.v_cache   = bv + (size_t)s * kv_bytes;
                v.k_ring    = static_cast<uint16_t*>(slab_kring_[(size_t)vi]) + (size_t)s * 16 * 1024;
                v.v_ring    = static_cast<uint16_t*>(slab_vring_[(size_t)vi]) + (size_t)s * 16 * 1024;
                v.attn_ring = static_cast<uint16_t*>(slab_attnring_[(size_t)vi]) + (size_t)s * 16 * (size_t)D;
                v.mlp_ring  = static_cast<uint16_t*>(slab_mlpring_[(size_t)vi]) + (size_t)s * 16 * (size_t)D;
            }
        }
    }
    visits_ = visits_by_slot_[0];

    tok_ids_dev_  = l0_.alloc_device((size_t)max_m_ * sizeof(int));
    pos_dev_      = l0_.alloc_device(sizeof(int));
    slot_pos_dev_ = l0_.alloc_device(32 * sizeof(int));
    slot_ids_dev_ = l0_.alloc_device(32 * sizeof(int));
    out_tok_dev_  = l0_.alloc_device((size_t)max_m_ * sizeof(int));
    dummy_dev_    = l0_.alloc_device(64);

    stack_buf_       = l0_.alloc_device((size_t)5 * max_m_ * D * 2);
    prelude_partial_ = l0_.alloc_device((size_t)max_m_ * D * 2);
    bank_buf_        = l0_.alloc_device((size_t)2 * max_m_ * D * 2);
    prelude_dests_   = l0_.alloc_device((size_t)1 * max_m_ * D * 4);
    inputs_bf16_     = l0_.alloc_device((size_t)3 * max_m_ * D * 2);
    inputs_fp32_     = l0_.alloc_device((size_t)3 * max_m_ * D * 4);
    messages_fp32_   = l0_.alloc_device((size_t)4 * max_m_ * D * 4);
    pair_bf16_       = l0_.alloc_device((size_t)3 * max_m_ * (2 * D) * 2);
    ctrl_hid_        = l0_.alloc_device((size_t)3 * max_m_ * 64 * 2);
    ctrl_gf_out_     = l0_.alloc_device((size_t)3 * max_m_ * (2 * D) * 4);

    qside_buf_        = l0_.alloc_device((size_t)max_m_ * QSIDE_N * 2);
    k_buf_            = l0_.alloc_device((size_t)max_m_ * 1024 * 2);
    v_buf_            = l0_.alloc_device((size_t)max_m_ * 1024 * 2);
    dk_buf_           = l0_.alloc_device((size_t)max_m_ * 32 * 2);
    dv_buf_           = l0_.alloc_device((size_t)max_m_ * 32 * 2);
    sink_tmp_buf_     = l0_.alloc_device((size_t)max_m_ * 24 * 2);
    q_clip_buf_       = l0_.alloc_device((size_t)max_m_ * 3072 * 2);
    rel_bias_buf_     = l0_.alloc_device((size_t)max_m_ * 24 * 1024 * 2);
    o_part_buf_       = l0_.alloc_device((size_t)max_m_ * 32 * 24 * 128 * 4);
    lse_part_buf_     = l0_.alloc_device((size_t)max_m_ * 32 * 24 * 4);
    attn_gated_buf_   = l0_.alloc_device((size_t)max_m_ * 3072 * 2);
    attn_partial_buf_ = l0_.alloc_device((size_t)max_m_ * D * 2);
    attn_out_buf_     = l0_.alloc_device((size_t)max_m_ * D * 2);

    mlp_in_bf16_       = l0_.alloc_device((size_t)max_m_ * D * 2);
    mlp_in_fp32_       = l0_.alloc_device((size_t)max_m_ * D * 4);
    ar_part_       = l0_.alloc_device((size_t)3 * 16 * 6 * 9 * 2 * 4);   // ink2_ar_* (Q <= 3, M <= 16)
    ar_norm_part_  = l0_.alloc_device((size_t)3 * 16 * 9 * 4);
    ar_mix_        = l0_.alloc_device((size_t)3 * 16 * D * 4);
    argmax_pv_     = l0_.alloc_device((size_t)max_m_ * 64 * 4);
    argmax_pi_     = l0_.alloc_device((size_t)max_m_ * 64 * 4);
    router_logits_     = l0_.alloc_device((size_t)max_m_ * 128 * 4);
    router_ids_        = l0_.alloc_device((size_t)max_m_ * 8 * sizeof(int));
    router_w_          = l0_.alloc_device((size_t)max_m_ * 8 * 4);
    moe_unique_exp_    = l0_.alloc_device(128 * sizeof(int));
    moe_exp_start_     = l0_.alloc_device(128 * sizeof(int));
    moe_exp_len_       = l0_.alloc_device(128 * sizeof(int));
    moe_sorted_routes_ = l0_.alloc_device((size_t)max_m_ * 8 * sizeof(int));
    moe_num_unique_    = l0_.alloc_device(sizeof(int));
    moe_tiles_         = l0_.alloc_device((size_t)(max_m_ * 8 + 128) * 3 * sizeof(int));
    moe_ntiles_        = l0_.alloc_device(sizeof(int));
    moe_act_           = l0_.alloc_device((size_t)max_m_ * 8 * 1152 * 2);
    moe_w2_part_       = l0_.alloc_device((size_t)max_m_ * 8 * D * 2);
    moe_out_           = l0_.alloc_device((size_t)max_m_ * D * 2);
    logits_buf_        = l0_.alloc_device((size_t)32 * cfg_.unpadded_vocab_size * 4);
    d_topk_part_val_   = l0_.alloc_device((size_t)32 * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_   = l0_.alloc_device((size_t)32 * 128 * 64 * sizeof(int), 64);
    d_topk_val_        = l0_.alloc_device((size_t)32 * 64 * sizeof(float), 64);
    d_topk_idx_        = l0_.alloc_device((size_t)32 * 64 * sizeof(int), 64);
    d_mass_part_       = l0_.alloc_device((size_t)32 * GpuTop64Mass::kMassWorkGroups * 2 * sizeof(float), 64);
    d_mass_            = l0_.alloc_device((size_t)32 * 2 * sizeof(float), 64);
    target_taps_buf_   = l0_.alloc_device((size_t)max_m_ * 4 * D * 2);

    if (cfg_.is_exl3) {
        exl3_a_f16_    = l0_.alloc_device((size_t)max_m_ * 3072 * sizeof(uint16_t), 64);
        exl3_a_i8_     = l0_.alloc_device((size_t)max_m_ * 3072, 64);
        exl3_sx_       = l0_.alloc_device((size_t)(3072 / 128) * (size_t)max_m_ * sizeof(float), 64);
        exl3_xhat_     = l0_.alloc_device((size_t)max_m_ * sizeof(float), 64);
        exl3_part_out_ = l0_.alloc_device((size_t)max_m_ * 6528 * sizeof(uint16_t), 64);
        exl3_moe_ag_   = l0_.alloc_device((size_t)max_m_ * 8 * (size_t)D * sizeof(uint16_t), 64);
        exl3_moe_au_   = l0_.alloc_device((size_t)max_m_ * 8 * (size_t)D * sizeof(uint16_t), 64);
        exl3_moe_gate_ = l0_.alloc_device((size_t)max_m_ * 8 * (size_t)cfg_.intermediate_size * sizeof(uint16_t), 64);
        exl3_moe_up_   = l0_.alloc_device((size_t)max_m_ * 8 * (size_t)cfg_.intermediate_size * sizeof(uint16_t), 64);
        exl3_moe_ad_   = l0_.alloc_device((size_t)max_m_ * 8 * (size_t)cfg_.intermediate_size * sizeof(uint16_t), 64);
        exl3_moe_ad_asum_ = l0_.alloc_device((size_t)max_m_ * 8 * sizeof(float), 64);
        exl3_moe_ag_i8_   = l0_.alloc_device((size_t)max_m_ * 8 * (size_t)D, 64);
        exl3_moe_au_i8_   = l0_.alloc_device((size_t)max_m_ * 8 * (size_t)D, 64);
        exl3_moe_gu_scales_ = l0_.alloc_device((size_t)4 * (size_t)max_m_ * 8 * sizeof(float), 64);
        if (unembed_exl3_.is_exl3 && unembed_exl3_.N > cfg_.unpadded_vocab_size) {
            exl3_logits_pad_ = l0_.alloc_device((size_t)32 * (size_t)unembed_exl3_.N * sizeof(float), 64);
        }
        if (exl3_dp_enabled_) {
            exl3_dp_scratch_.strip = l0_.alloc_device(exl3_dp_scratch_bytes(), 64);
            exl3_dp_scratch_.a_f16 = exl3_a_f16_;
            exl3_dp_scratch_.a_i8  = exl3_a_i8_;
            exl3_dp_scratch_.sx    = exl3_sx_;
            exl3_dp_scratch_.xhat  = exl3_xhat_;
        }
    }
    if (cfg_.is_xefitq_v4) {
        xefitq_x_h16_    = l0_.alloc_device((size_t)max_m_ * 3072 * sizeof(uint16_t), 64);
        xefitq_a_i8_     = l0_.alloc_device((size_t)max_m_ * 3072, 64);
        xefitq_sx_       = l0_.alloc_device((size_t)max_m_ * sizeof(float), 64);
        xefitq_strip_bytes_ = 1024ULL * 3072ULL * sizeof(uint16_t);
        xefitq_strip_    = l0_.alloc_device(xefitq_strip_bytes_, 64);
        xefitq_part_out_ = l0_.alloc_device((size_t)max_m_ * 6528 * sizeof(uint16_t), 64);
    }

    h_slot_toks_     = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_slot_pos_      = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_slot_ids_      = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_slot_out_      = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_topk_val_      = static_cast<float*>(l0_.alloc_host((size_t)32 * 64 * sizeof(float), 64));
    h_topk_idx_      = static_cast<int*>(l0_.alloc_host((size_t)32 * 64 * sizeof(int), 64));
    h_mass_          = static_cast<float*>(l0_.alloc_host((size_t)32 * 2 * sizeof(float), 64));
    h_logits_pinned_ = static_cast<float*>(l0_.alloc_host((size_t)cfg_.unpadded_vocab_size * sizeof(float), 64));
    moe_xmx_sorted_  = l0_.alloc_device((size_t)max_m_ * 8 * sizeof(int));
    moe_xmx_tiles_   = l0_.alloc_device((size_t)(max_m_ * 8 / 32 + 128) * 4 * sizeof(int));
    moe_xmx_ntiles_  = l0_.alloc_device(sizeof(int));
    moe_xmx_xg_      = l0_.alloc_device((size_t)max_m_ * 8 * D * 2);
    moe_xmx_act_     = l0_.alloc_device((size_t)max_m_ * 8 * 1152 * 2);
}

void Inkling2Engine::reset_slot(int slot) {
    invalidate_m1_sample_cache();
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("Inkling2Engine::reset_slot slot out of range");
    }
    const int D = cfg_.hidden_size;
    for (auto& v : visits_by_slot_[(size_t)slot]) {
        l0_.memset_zero(v.k_ring, (size_t)16 * 1024 * 2);
        l0_.memset_zero(v.v_ring, (size_t)16 * 1024 * 2);
        l0_.memset_zero(v.attn_ring, (size_t)16 * D * 2);
        l0_.memset_zero(v.mlp_ring, (size_t)16 * D * 2);
    }
    l0_.sync();
}

void Inkling2Engine::reset_state() {
    for (int s = 0; s < num_slots_; ++s) {
        reset_slot(s);
    }
}

void Inkling2Engine::pre_record_m1_graph() {
    const int key = (1 << 5);
    if (replay_graphs_.count(key) > 0) return;
    ze_command_list_handle_t cl = l0_.begin_record();
    l0_.h2d(tok_ids_dev_, h_slot_toks_, sizeof(int));
    l0_.h2d(pos_dev_, h_slot_pos_, sizeof(int));
    encode_forward(1, false, false, 0, /*out_mode=*/0, 0.0f);
    l0_.d2h(h_slot_out_, out_tok_dev_, sizeof(int));
    l0_.end_record(cl);
    replay_graphs_.emplace(key, cl);
}

ze_command_list_handle_t Inkling2Engine::get_or_record_m1_mass_graph(bool capture_taps, float temperature) {
    if (graph_m1_mass_temp_ != temperature) {
        for (auto& cl : graph_m1_mass_) { l0_.destroy_recorded(cl); cl = nullptr; }
        graph_m1_mass_temp_ = temperature;
    }
    const int idx = capture_taps ? 1 : 0;
    if (graph_m1_mass_[idx] != nullptr) return graph_m1_mass_[idx];
    ze_command_list_handle_t cl = l0_.begin_record();
    l0_.h2d(tok_ids_dev_, h_slot_toks_, sizeof(int));
    l0_.h2d(pos_dev_, h_slot_pos_, sizeof(int));
    encode_forward(1, false, capture_taps, 0, /*out_mode=*/2, temperature);
    l0_.d2h(h_topk_val_, d_topk_val_, (size_t)GpuTop64Mass::K * sizeof(float));
    l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)GpuTop64Mass::K * sizeof(int));
    l0_.d2h(h_mass_,     d_mass_,     2 * sizeof(float));
    l0_.end_record(cl);
    graph_m1_mass_[idx] = cl;
    return cl;
}

void Inkling2Engine::launch_exl3_linear(const Ink2Exl3Linear& lin, void* x, void* out, int M, int out_stride) {
    const bool use_dec = (M <= 16);
    const int stride = (out_stride > 0) ? out_stride : lin.N;
    const bool need_pack_out = (lin.parts.size() > 1) || (stride != lin.N);
    if (M == 1 && lin.parts.size() == 2 &&
        exl3_dec_pair_m1(l0_, exl3_sk_, lin.parts[0].base, lin.parts[1].base, x, out, lin.N)) return;
    const int apply_h128 = 1;
    bool prev_used_i8 = false;

    for (size_t pi = 0; pi < lin.parts.size(); ++pi) {
        const auto& lpart = lin.parts[pi];
        const auto& part  = lpart.base;
        const int slot = exl3_bits2_index(part.bits2);
        if (slot < 0) {
            throw std::runtime_error("Fail-closed Inkling2 launch_exl3_linear invalid bits2=" + std::to_string(part.bits2));
        }
        // L2-strip dequant-once prefill (exl3_dense_prefill_l2.cl): decode each N-strip once into L2 scratch
        // and write BF16 straight into the fused output row (ldc = stride, col_off), removing part staging copies.
        if (!use_dec && exl3_dp_enabled_ && exl3_dp_.ready()) {
            const Exl3DpPath dp = exl3_dp_choose(cfg_.exl3_prefill_dtype, kInk2Exl3DpAutoInt8,
                                                 part.bits2, M, part.N, part.K);
            if (dp != Exl3DpPath::Legacy) {
                Exl3DpPart dpp;
                dpp.x = x; dpp.suh = part.suh; dpp.w_pack = part.w_pack; dpp.svh = part.svh; dpp.out = out;
                dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                dpp.ldc = stride; dpp.col_off = part.col_offset; dpp.apply_h128 = apply_h128;
                exl3_dp_launch_part(l0_, exl3_dp_, exl3_dp_scratch_, dp, dpp);
                prev_used_i8 = false;
                continue;
            }
        }
        void* dst = out;
        bool need_d2d = false;
        if (need_pack_out) {
            if (M == 1) {
                dst = static_cast<uint16_t*>(out) + part.col_offset;
            } else {
                dst = exl3_part_out_;
                need_d2d = true;
            }
        }
        const bool want_i8 = !use_dec && dense_exl3_prefill_uses_int8(cfg_.exl3_prefill_dtype, part.bits2);
        const bool can_reuse = (pi > 0) && lpart.reuse_prev_suh && (want_i8 == prev_used_i8);
        if (use_dec) {
            if (!can_reuse) {
                l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                           x, part.suh, exl3_a_f16_, M, part.K);
            }
            exl3_dense_dec_launch(l0_, exl3_sk_, k_exl3_dense_dec_[(size_t)slot], part.bits2, exl3_a_f16_, part.w_pack,
                                  part.svh, dst, M, part.N, part.K, apply_h128);
        } else if (want_i8) {
            if (!can_reuse) {
                l0_.launch(k_exl3_in_i8_, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                           x, part.suh, exl3_a_i8_, exl3_sx_, exl3_xhat_, M, part.K);
            }
            l0_.launch(k_exl3_dense_pre_i8_[(size_t)slot],
                       (uint32_t)((part.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                       exl3_a_i8_, exl3_sx_, exl3_xhat_, part.w_pack, part.svh, dst,
                       M, part.N, part.K, apply_h128);
        } else {
            if (!can_reuse) {
                l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                           x, part.suh, exl3_a_f16_, M, part.K);
            }
            l0_.launch(k_exl3_dense_pre_f16_[(size_t)slot],
                       (uint32_t)((part.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                       exl3_a_f16_, part.w_pack, part.svh, dst, M, part.N, part.K, apply_h128);
        }
        prev_used_i8 = want_i8;
        if (need_d2d) {
            l0_.d2d_2d(out, (size_t)stride * 2, (size_t)part.col_offset * 2,
                       exl3_part_out_, (size_t)part.N * 2, (size_t)part.N * 2, (size_t)M);
        }
    }
}

void Inkling2Engine::launch_xefitq_linear(const XeFitqV4Linear& lin, const void* x, void* out,
                                          int M, int out_stride, int col_off) {
    if (M <= 0 || !lin.valid()) return;
    const XeFitqV4EnvFlags env = xefitq_state_ ? xefitq_state_->env : XeFitqV4EnvFlags{};
    const int n_pad = static_cast<int>(lin.hdr.n_pad);
    const int k_pad = static_cast<int>(lin.hdr.k_pad);
    const int stride = (out_stride > 0) ? out_stride : n_pad;
    const int use_suh = (lin.d_suh_bf16 != nullptr) ? 1 : 0;
    const XeFitqV4Route route = select_xefitq_v4_route(M, lin.hdr, cfg_.exl3_prefill_dtype,
                                                       /*is_gemma4_12b=*/false, env);
    if (route == XeFitqV4Route::DecodeM1) {
        const int h_in_mode = (lin.h_in == XeFitqV4HMode::H128) ? 2 : (lin.h_in == XeFitqV4HMode::H16 ? 1 : 0);
        l0_.launch(xefitq_kernels_.k_rot_f16, 1u, 1u, 1u, 128u, 1u, 1u,
                   x, lin.d_suh_bf16, xefitq_x_h16_, 1, k_pad, use_suh, h_in_mode);
        void* dst = (col_off > 0) ? static_cast<void*>(static_cast<uint16_t*>(out) + col_off) : out;
        xefitq_v4_launch_decode_m1(l0_, xefitq_kernels_, lin, xefitq_x_h16_, dst);
        return;
    }
    if (route == XeFitqV4Route::ExactFp16) {
        xefitq_v4_launch_prefill_fp16_exact(
            l0_, xefitq_kernels_, lin, x, lin.d_suh_bf16, xefitq_x_h16_, xefitq_strip_,
            xefitq_strip_bytes_, nullptr, out, M, stride, col_off, use_suh);
        return;
    }
    const bool use_h128 = (lin.h_in == XeFitqV4HMode::H128);
    xefitq_v4_launch_prefill_actq(l0_, xefitq_kernels_, x, lin.d_suh_bf16, xefitq_a_i8_, xefitq_sx_,
                                  M, k_pad, use_h128, use_suh);
    if (route == XeFitqV4Route::VerifyXmxM2_16) {
        const bool need_d2d = (stride != n_pad) || (col_off != 0);
        void* dst = need_d2d ? xefitq_part_out_ : out;
        xefitq_v4_launch_verify_m2_16(l0_, xefitq_kernels_, lin, xefitq_a_i8_, xefitq_sx_, dst, M);
        if (need_d2d) {
            l0_.d2d_2d(out, (size_t)stride * 2, (size_t)col_off * 2,
                       xefitq_part_out_, (size_t)n_pad * 2, (size_t)n_pad * 2, (size_t)M);
        }
        return;
    }
    xefitq_v4_launch_prefill_linear(
        l0_, xefitq_kernels_, lin, xefitq_a_i8_, xefitq_sx_, xefitq_strip_, xefitq_strip_bytes_,
        nullptr, out, M, stride, col_off, cfg_.exl3_prefill_dtype, /*is_gemma4_12b=*/false, env,
        [&]() {
            xefitq_v4_launch_prefill_fp16_exact(
                l0_, xefitq_kernels_, lin, x, lin.d_suh_bf16, xefitq_x_h16_, xefitq_strip_,
                xefitq_strip_bytes_, nullptr, out, M, stride, col_off, use_suh);
        });
}

void Inkling2Engine::launch_exl3_moe(const Inkling2LayerWeights& lw, int M, bool prefill) {
    const int D = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int E = cfg_.n_experts;
    const int P = M * cfg_.top_k;
    const int in_div = cfg_.top_k;
    const int apply_h128 = 1;
    void* null_ptr = nullptr;

    const int sg = exl3_moe_bits2_index(lw.moe_exl3.bg);
    const int su = exl3_moe_bits2_index(lw.moe_exl3.bu);
    const int sd = exl3_moe_bits2_index(lw.moe_exl3.bd);
    ze_kernel_handle_t k_sc = (use_dec128_ && k_exl3_swiglu_sc_128_ != nullptr) ? k_exl3_swiglu_sc_128_ : k_exl3_swiglu_sc_;

    // Qwen4 grouped EXL3 MoE prefill (prefill chunks M > 16): 128-row expert tiles over the exact-FP16
    // raw1024 kernels, with the i8u8 (367 TOPS INT8 DPAS) per-row-INT8 gate/up under the INT8 prefill
    // policy. Verify buckets (2 <= M <= 16) and M == 1 decode keep their existing exact kernels, so the
    // speculative ndiff = 0 parity mechanics are untouched; the prefill path is shared by both arms.
    static const bool no_i8u8_gu = []() {
        const char* v = std::getenv("XE_EXL3_NO_I8U8_GU");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    if (M > 16 && k_exl3_moe_in_gu_pos_f16_ != nullptr && k_exl3_swiglu_sorted_asum_ != nullptr &&
        k_exl3_moe_pre_raw_t128_[(size_t)sg] != nullptr && k_exl3_moe_pre_raw_t128_[(size_t)su] != nullptr &&
        k_exl3_moe_pre_raw_t256_[(size_t)sd] != nullptr && (D % 256) == 0 && (I % 128) == 0) {
        const bool use_i8u8 = prefill && !no_i8u8_gu && k_exl3_moe_in_gu_pos_i8_ != nullptr && sg < 6 && su < 6 &&
                              k_exl3_moe_pre_i8u8_t128_[(size_t)sg] != nullptr &&
                              k_exl3_moe_pre_i8u8_t128_[(size_t)su] != nullptr &&
                              (cfg_.exl3_prefill_dtype == Exl3PrefillDtype::Int8 ||
                               (cfg_.exl3_prefill_dtype == Exl3PrefillDtype::Auto && kInk2MoeAutoI8u8));
        l0_.launch(k_moe_group_routes_, 1u, 1u, 1u, 128u, 1u, 1u,
                   router_ids_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                   moe_sorted_routes_, moe_num_unique_, P);
        l0_.launch(k_moe_build_tiles32_, 1u, 1u, 1u, 128u, 1u, 1u,
                   moe_unique_exp_, moe_exp_start_, moe_exp_len_, moe_num_unique_,
                   moe_tiles_, moe_ntiles_, 128);
        const int max_tiles = std::min(P, P / 128 + std::min(E, P));
        void* null_ptr = nullptr;
        float* sc = static_cast<float*>(exl3_moe_gu_scales_);
        if (use_i8u8) {
            l0_.launch(k_exl3_moe_in_gu_pos_i8_, (uint32_t)P, 1u, 1u, 256u, 1u, 1u,
                       mlp_in_bf16_, lw.moe_exl3.suh_gate, lw.moe_exl3.suh_up,
                       router_ids_, moe_sorted_routes_,
                       exl3_moe_ag_i8_, exl3_moe_au_i8_,
                       sc, sc + P, sc + 2 * P, sc + 3 * P,
                       P, D, E, cfg_.top_k);
            l0_.launch(k_exl3_moe_pre_i8u8_t128_[(size_t)sg], (uint32_t)(max_tiles * (I / 128)), 1u, 1u, 128u, 1u, 1u,
                       exl3_moe_ag_i8_, sc, sc + 2 * P, lw.moe_exl3.w_gate, lw.moe_exl3.svh_gate, null_ptr,
                       moe_tiles_, moe_ntiles_, null_ptr, null_ptr, exl3_moe_gate_, null_ptr,
                       P, I, D, E);
            l0_.launch(k_exl3_moe_pre_i8u8_t128_[(size_t)su], (uint32_t)(max_tiles * (I / 128)), 1u, 1u, 128u, 1u, 1u,
                       exl3_moe_au_i8_, sc + P, sc + 3 * P, lw.moe_exl3.w_up, lw.moe_exl3.svh_up, null_ptr,
                       moe_tiles_, moe_ntiles_, null_ptr, null_ptr, exl3_moe_up_, null_ptr,
                       P, I, D, E);
        } else {
            l0_.launch(k_exl3_moe_in_gu_pos_f16_, (uint32_t)P, 1u, 1u, 256u, 1u, 1u,
                       mlp_in_bf16_, lw.moe_exl3.suh_gate, lw.moe_exl3.suh_up,
                       router_ids_, moe_sorted_routes_,
                       exl3_moe_ag_, exl3_moe_au_, sc, sc + P,
                       P, D, E, cfg_.top_k);
            l0_.launch(k_exl3_moe_pre_raw_t128_[(size_t)sg], (uint32_t)(max_tiles * (I / 128)), 1u, 1u, 128u, 1u, 1u,
                       exl3_moe_ag_, sc, lw.moe_exl3.w_gate, lw.moe_exl3.svh_gate, null_ptr,
                       moe_tiles_, moe_ntiles_, null_ptr, null_ptr, exl3_moe_gate_, null_ptr,
                       P, I, D, E, 1);
            l0_.launch(k_exl3_moe_pre_raw_t128_[(size_t)su], (uint32_t)(max_tiles * (I / 128)), 1u, 1u, 128u, 1u, 1u,
                       exl3_moe_au_, sc + P, lw.moe_exl3.w_up, lw.moe_exl3.svh_up, null_ptr,
                       moe_tiles_, moe_ntiles_, null_ptr, null_ptr, exl3_moe_up_, null_ptr,
                       P, I, D, E, 1);
        }
        // Softcap SwiGLU (sorted order) -> FP16 + per-row sums for the raw down_proj affine cancel.
        l0_.launch(k_exl3_swiglu_sorted_asum_, (uint32_t)P, 1u, 1u, 128u, 1u, 1u,
                   exl3_moe_gate_, exl3_moe_up_, lw.moe_exl3.suh_down, router_ids_, moe_sorted_routes_,
                   exl3_moe_ad_, exl3_moe_ad_asum_, P, I, E, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
        // Down proj (128M x 256N raw1024), scattered back to the original route rows via the sorted perm.
        l0_.launch(k_exl3_moe_pre_raw_t256_[(size_t)sd], (uint32_t)(max_tiles * (D / 256)), 1u, 1u, 256u, 1u, 1u,
                   exl3_moe_ad_, exl3_moe_ad_asum_, lw.moe_exl3.w_down, lw.moe_exl3.svh_down, moe_sorted_routes_,
                   moe_tiles_, moe_ntiles_, null_ptr, null_ptr, moe_w2_part_, null_ptr,
                   P, D, I, E, 1);
        return;
    }

    if (M >= 2 && k_exl3_moe_pre32_f16_[(size_t)sg] && k_exl3_moe_pre32_f16_[(size_t)su] &&
        k_exl3_moe_pre32_f16_[(size_t)sd]) {
        // Grouped 32M FP16 XMX EXL3 MoE path (replaces ungrouped M=1 decode kernel on prefill & verify, ~10x-20x).
        l0_.launch(k_moe_group_routes_, 1u, 1u, 1u, 128u, 1u, 1u,
                   router_ids_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                   moe_sorted_routes_, moe_num_unique_, P);
        l0_.launch(k_moe_build_tiles32_, 1u, 1u, 1u, 128u, 1u, 1u,
                   moe_unique_exp_, moe_exp_start_, moe_exp_len_, moe_num_unique_,
                   moe_tiles_, moe_ntiles_, 32);
        const int max_tiles = std::min(P, P / 32 + std::min(E, P));

        l0_.launch(k_exl3_moe_in_gu_f16_, (uint32_t)(D / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                   mlp_in_bf16_, lw.moe_exl3.suh_gate, lw.moe_exl3.suh_up,
                   router_ids_, moe_sorted_routes_, exl3_moe_ag_, exl3_moe_au_,
                   P, D, E, in_div);
        l0_.launch(k_exl3_moe_pre32_f16_[(size_t)sg], (uint32_t)(max_tiles * ((I + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                   exl3_moe_ag_, lw.moe_exl3.w_gate, lw.moe_exl3.svh_gate,
                   moe_sorted_routes_, moe_tiles_, moe_ntiles_, exl3_moe_gate_, P, I, D, E, apply_h128);
        l0_.launch(k_exl3_moe_pre32_f16_[(size_t)su], (uint32_t)(max_tiles * ((I + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                   exl3_moe_au_, lw.moe_exl3.w_up, lw.moe_exl3.svh_up,
                   moe_sorted_routes_, moe_tiles_, moe_ntiles_, exl3_moe_up_, P, I, D, E, apply_h128);

        l0_.launch(k_sc, (uint32_t)(I / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                   exl3_moe_gate_, exl3_moe_up_, lw.moe_exl3.suh_down, router_ids_, exl3_moe_ad_,
                   P, I, E, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
        // Gather exl3_moe_ad_ into permuted order (reusing exl3_moe_ag_ scratch) for grouped XMX down_proj.
        l0_.launch(k_gather_f16_rows_, (uint32_t)((I + 127) / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                   exl3_moe_ad_, moe_sorted_routes_, exl3_moe_ag_, P, I);
        l0_.launch(k_exl3_moe_pre32_f16_[(size_t)sd], (uint32_t)(max_tiles * ((D + 127) / 128)), 1u, 1u, 128u, 1u, 1u,
                   exl3_moe_ag_, lw.moe_exl3.w_down, lw.moe_exl3.svh_down,
                   moe_sorted_routes_, moe_tiles_, moe_ntiles_, moe_w2_part_, P, D, I, E, apply_h128);
        return;
    }

    // 1. Fused Gate+Up input H128 (reads mlp_in_bf16_ ONCE for both gate & up!)
    l0_.launch(k_exl3_moe_in_gu_f16_, (uint32_t)(D / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
               mlp_in_bf16_, lw.moe_exl3.suh_gate, lw.moe_exl3.suh_up,
               router_ids_, null_ptr, exl3_moe_ag_, exl3_moe_au_,
               P, D, E, in_div);

    // 2. Gate & Up EXL3 projections (fused gy=2 single launch when bg == bu!)
    if (sg == su) {
        l0_.launch(k_exl3_moe_dec_[(size_t)sg], (uint32_t)(I / 128), 2u, (uint32_t)P, 512u, 1u, 1u,
                   exl3_moe_ag_, lw.moe_exl3.w_gate, lw.moe_exl3.svh_gate, exl3_moe_gate_,
                   exl3_moe_au_, lw.moe_exl3.w_up,   lw.moe_exl3.svh_up,   exl3_moe_up_,
                   router_ids_, null_ptr, P, I, D, E, cfg_.top_k, 0, 0, apply_h128);
    } else {
        l0_.launch(k_exl3_moe_dec_[(size_t)sg], (uint32_t)(I / 128), 1u, (uint32_t)P, 512u, 1u, 1u,
                   exl3_moe_ag_, lw.moe_exl3.w_gate, lw.moe_exl3.svh_gate, exl3_moe_gate_,
                   exl3_moe_ag_, lw.moe_exl3.w_gate, lw.moe_exl3.svh_gate, exl3_moe_gate_,
                   router_ids_, null_ptr, P, I, D, E, cfg_.top_k, 0, 0, apply_h128);
        l0_.launch(k_exl3_moe_dec_[(size_t)su], (uint32_t)(I / 128), 1u, (uint32_t)P, 512u, 1u, 1u,
                   exl3_moe_au_, lw.moe_exl3.w_up,   lw.moe_exl3.svh_up,   exl3_moe_up_,
                   exl3_moe_au_, lw.moe_exl3.w_up,   lw.moe_exl3.svh_up,   exl3_moe_up_,
                   router_ids_, null_ptr, P, I, D, E, cfg_.top_k, 0, 0, apply_h128);
    }

    // 3. Fused Inkling-2 Softcapped SwiGLU + Down suh + FWHT128 -> FP16 (128-GRF 0-spill)
    l0_.launch(k_sc, (uint32_t)(I / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
               exl3_moe_gate_, exl3_moe_up_, lw.moe_exl3.suh_down, router_ids_, exl3_moe_ad_,
               P, I, E, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);

    // 4. Down EXL3 projection -> moe_w2_part_ [P, D] BF16
    l0_.launch(k_exl3_moe_dec_[(size_t)sd], (uint32_t)(D / 128), 1u, (uint32_t)P, 512u, 1u, 1u,
               exl3_moe_ad_, lw.moe_exl3.w_down, lw.moe_exl3.svh_down, moe_w2_part_,
               exl3_moe_ad_, lw.moe_exl3.w_down, lw.moe_exl3.svh_down, moe_w2_part_,
               router_ids_, null_ptr, P, D, I, E, cfg_.top_k, 0, 0, apply_h128);
}

void Inkling2Engine::encode_forward(int M, bool compute_all_logits, bool capture_taps, int slot,
                                    int out_mode, float mass_temp) {
    const int D = cfg_.hidden_size;
    const float eps = cfg_.rms_norm_eps;
    const int64_t stack_stride_elems = (int64_t)M * D;
    const size_t slot_bytes = (size_t)M * D * 2;
    const uint32_t m_xmx   = (uint32_t)((M + 15) / 16);
    const uint32_t m_tiles = (uint32_t)((M + 7) / 8);   // EXL3 attention-side BF16 GEMVs
    const auto& slot_visits = visits_by_slot_[(size_t)slot];
    const uint32_t m64     = (uint32_t)((M + 63) / 64);   // ink2_xmx_gemm_nt row tiles (M > 16)
    const auto gemm_gx = [](uint32_t n32) { return (n32 + 3) / 4; };   // 4 SGs x 32 columns per WG
    const auto kd = [&](ze_kernel_handle_t k256, ze_kernel_handle_t k128) -> ze_kernel_handle_t {
        return (M == 1 && use_dec128_ && k128 != nullptr) ? k128 : k256;
    };
    // Block AttnRes. M <= 16 (decode and every verify bucket): multi-WG ink2_ar_* path, 256-GRF module for
    // all M so a row's result does not depend on M (ADR-005). M > 16: ink2_attn_res (one WG per row).
    const auto attn_res = [&](uint32_t Q, void* last, void* addend, void* queries, void* norm_w,
                              void* out_bf16, void* out_fp32, int n_stack, int has_addend, int apply_norm) {
        if (M > 16) {
            l0_.launch(kd(k_attn_res_, k_attn_res_128_), Q, (uint32_t)M, 1, 256, 1, 1,
                       stack_buf_, last, addend, queries, norm_w, out_bf16, out_fp32,
                       stack_stride_elems, M, D, n_stack, has_addend, 1, apply_norm, eps);
            return;
        }
        l0_.launch(k_ar_stats_, 9, (uint32_t)M, Q, 256, 1, 1,
                   stack_buf_, last, addend, queries, ar_part_, stack_stride_elems, M, D, n_stack, has_addend);
        l0_.launch(k_ar_mix_, 9, (uint32_t)M, Q, 256, 1, 1,
                   stack_buf_, last, addend, ar_part_, apply_norm ? ar_mix_ : out_fp32, ar_norm_part_,
                   stack_stride_elems, M, D, n_stack, has_addend, 1, apply_norm, eps);
        if (apply_norm) {
            l0_.launch(k_ar_norm_, 9, (uint32_t)M, Q, 256, 1, 1,
                       ar_mix_, ar_norm_part_, norm_w, out_bf16, M, D, (int64_t)D, eps);
        }
    };
    // Loop-controller blend + RMSNorm: M <= 16 over 9 WGs per row (ink2_blend_part + ink2_ar_norm).
    const auto blend_rms_norm = [&](uint32_t S, void* dest, void* msg, void* norm_w, void* out,
                                    int64_t dest_stride_s, int64_t norm_stride_s) {
        if (M > 16) {
            l0_.launch(kd(k_blend_rms_norm_, k_blend_rms_norm_128_), S, (uint32_t)M, 1, 256, 1, 1,
                       dest, msg, ctrl_gf_out_, norm_w, out, dest_stride_s, norm_stride_s, M, D, eps);
            return;
        }
        l0_.launch(k_blend_part_, 9, (uint32_t)M, S, 256, 1, 1,
                   dest, msg, ctrl_gf_out_, ar_mix_, ar_norm_part_, dest_stride_s, M, D);
        l0_.launch(k_ar_norm_, 9, (uint32_t)M, S, 256, 1, 1,
                   ar_mix_, ar_norm_part_, norm_w, out, M, D, norm_stride_s, eps);
    };

    auto stack_ptr = [&](int b) -> void* {
        return static_cast<uint8_t*>(stack_buf_) + (size_t)b * slot_bytes;
    };
    auto fp32_slice = [&](void* base, int s) -> void* {
        return static_cast<uint8_t*>(base) + (size_t)s * M * D * 4;
    };

    // 1. Embed + embed_norm -> stack[0]
    l0_.launch(kd(k_embed_norm_, k_embed_norm_128_), (uint32_t)M, 1, 1, 256, 1, 1,
               tok_ids_dev_, w_embed_, w_embed_norm_, stack_ptr(0), D, eps);

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool has_prelude_dests = false;
    bool inputs_is_fp32 = false;
    bool inputs_valid = false;
    void* cur_inputs_ptr = nullptr;

    for (size_t vi = 0; vi < slot_visits.size(); ++vi) {
        const auto& v = slot_visits[vi];
        const int i = v.layer_id;
        const int pass_idx = v.pass_idx;
        const bool looped = (pass_idx > 0);
        const auto& lw = layers_[i];
        auto project = [&](const char* name, const auto& weight, auto launch) {
            l0_.ts_project(M, i, name, [&] { return exl3_parts_bytes(weight.parts); }, launch);
        };

        if (i == cfg_.core_start && !looped) {
            prelude_blocks = num_blocks;
            l0_.d2d(prelude_partial_, stack_ptr(num_blocks), slot_bytes);
        } else if (i == cfg_.core_start && looped) {
            l0_.d2d(bank_buf_, stack_ptr(prelude_blocks + 1), 2 * slot_bytes);
            num_blocks = prelude_blocks;
            l0_.d2d(stack_ptr(num_blocks), prelude_partial_, slot_bytes);
            if (!has_prelude_dests) {
                attn_res(1, prelude_partial_, dummy_dev_, attn_queries_[i - 1], dummy_dev_,
                         dummy_dev_, prelude_dests_, num_blocks, 0, 0);
                has_prelude_dests = true;
            }
            cur_inputs_ptr = prelude_dests_;
            inputs_is_fp32 = true;
            inputs_valid = true;
        }

        void* partial = stack_ptr(num_blocks);
        if (capture_taps) {
            if (vi == 5) {
                l0_.launch(k_copy_tap_, (uint32_t)M, 1, 1, 256, 1, 1, partial, target_taps_buf_, 0, D);
            } else if (vi == 23) {
                l0_.launch(k_copy_tap_, (uint32_t)M, 1, 1, 256, 1, 1, partial, target_taps_buf_, 1, D);
            } else if (vi == 41) {
                l0_.launch(k_copy_tap_, (uint32_t)M, 1, 1, 256, 1, 1, partial, target_taps_buf_, 2, D);
            }
        }

        // Prepare attention inputs in inputs_bf16_ (1 or 3 streams)
        int is_3in = (!lw.is_local || looped) ? 1 : 0;
        if (looped) {
            int64_t dest_stride_s = lw.is_local ? 0 : (int64_t)M * D;
            int64_t norm_stride_s = lw.is_local ? 0 : (int64_t)D;
            l0_.launch(kd(k_msg_pair_rms_, k_msg_pair_rms_128_), 4, (uint32_t)M, 1, 256, 1, 1,
                       bank_buf_, message_queries_[i - cfg_.core_start],
                       cur_inputs_ptr, messages_fp32_, pair_bf16_,
                       dest_stride_s, M, D, eps);
            if (M > 16) {
                l0_.launch(k_xmx_gemm_nt_, gemm_gx(64 / 32), m64, 3, 64, 1, 1,
                           pair_bf16_, lw.ctrl_down, ctrl_hid_, M, 64, 2 * D, 0);
                l0_.launch(k_xmx_gemm_nt_, gemm_gx((2 * D) / 32), m64, 3, 64, 1, 1,
                           ctrl_hid_, lw.ctrl_gf, ctrl_gf_out_, M, 2 * D, 64, 1);
            } else {
                l0_.launch(k_gemv_splitk_, 64, (uint32_t)M, 3, 64, 1, 1,
                           pair_bf16_, lw.ctrl_down, ctrl_hid_, M, 64, 2 * D, 0);
                l0_.launch(k_ctrl_up_lane_, (2 * D) / 64, (uint32_t)M, 3, 64, 1, 1,
                           ctrl_hid_, lw.ctrl_gf, ctrl_gf_out_, M, 2 * D);
            }
            blend_rms_norm(3, cur_inputs_ptr, messages_fp32_, lw.attn_norm_w, inputs_bf16_,
                           dest_stride_s, norm_stride_s);
        } else if (!inputs_valid) {
            l0_.launch(kd(k_rms_norm_, k_rms_norm_128_), (uint32_t)M, 1, 1, 256, 1, 1,
                       partial, lw.attn_norm_w, inputs_bf16_, D, eps);
        }

        // Attention input projections: XeFITQ v4.1 OR EXL3 (mul1) OR BF16 XMX fused
        if (lw.attn_is_xefitq) {
            void* in_q = inputs_bf16_;
            void* in_k = is_3in ? static_cast<void*>(static_cast<uint8_t*>(inputs_bf16_) + slot_bytes) : inputs_bf16_;
            void* in_v = is_3in ? static_cast<void*>(static_cast<uint8_t*>(inputs_bf16_) + 2 * slot_bytes) : inputs_bf16_;
            launch_xefitq_linear(lw.wq_xefitq, in_q, qside_buf_, M, QSIDE_N, 0);
            launch_xefitq_linear(lw.wr_xefitq, in_q, qside_buf_, M, QSIDE_N, QSIDE_R_OFF);
            launch_xefitq_linear(lw.wgate_attn_xefitq, in_q, qside_buf_, M, QSIDE_N, QSIDE_G_OFF);
            l0_.launch(k_bf16_gemv_bf16_, 24 / 4, m_tiles, 1, 64, 1, 1,
                       in_q, lw.w_sink_bf16, sink_tmp_buf_, M, 24, D);
            l0_.d2d_2d(qside_buf_, (size_t)QSIDE_N * 2, (size_t)QSIDE_S_OFF * 2,
                       sink_tmp_buf_, (size_t)24 * 2, (size_t)24 * 2, (size_t)M);
            launch_xefitq_linear(lw.wk_xefitq, in_k, k_buf_, M);
            launch_xefitq_linear(lw.wv_xefitq, in_v, v_buf_, M);
            if (!lw.is_local) {
                l0_.launch(k_bf16_gemv_bf16_, 32 / 4, m_tiles, 1, 64, 1, 1,
                           in_k, lw.w_dk_bf16, dk_buf_, M, 32, D);
                l0_.launch(k_bf16_gemv_bf16_, 32 / 4, m_tiles, 1, 64, 1, 1,
                           in_v, lw.w_dv_bf16, dv_buf_, M, 32, D);
            }
        } else if (lw.attn_is_exl3) {
            void* in_q = inputs_bf16_;
            void* in_k = is_3in ? static_cast<void*>(static_cast<uint8_t*>(inputs_bf16_) + slot_bytes) : inputs_bf16_;
            void* in_v = is_3in ? static_cast<void*>(static_cast<uint8_t*>(inputs_bf16_) + 2 * slot_bytes) : inputs_bf16_;
            project("qside_exl3", lw.qside_exl3, [&] { launch_exl3_linear(lw.qside_exl3, in_q, qside_buf_, M, QSIDE_N); });
            l0_.launch(k_bf16_gemv_bf16_, 24 / 4, m_tiles, 1, 64, 1, 1,
                       in_q, lw.w_sink_bf16, sink_tmp_buf_, M, 24, D);
            l0_.d2d_2d(qside_buf_, (size_t)QSIDE_N * 2, (size_t)QSIDE_S_OFF * 2,
                       sink_tmp_buf_, (size_t)24 * 2, (size_t)24 * 2, (size_t)M);
            project("wk_exl3", lw.wk_exl3, [&] { launch_exl3_linear(lw.wk_exl3, in_k, k_buf_, M); });
            project("wv_exl3", lw.wv_exl3, [&] { launch_exl3_linear(lw.wv_exl3, in_v, v_buf_, M); });
            if (!lw.is_local) {
                l0_.launch(k_bf16_gemv_bf16_, 32 / 4, m_tiles, 1, 64, 1, 1,
                           in_k, lw.w_dk_bf16, dk_buf_, M, 32, D);
                l0_.launch(k_bf16_gemv_bf16_, 32 / 4, m_tiles, 1, 64, 1, 1,
                           in_v, lw.w_dv_bf16, dv_buf_, M, 32, D);
            }
        } else if (M > 16) {
            auto wrows = [&](int r0) { return static_cast<void*>(static_cast<uint8_t*>(lw.w_all_qkv) + (size_t)r0 * D * 2); };
            auto stream = [&](int st) { return static_cast<void*>(static_cast<uint8_t*>(inputs_bf16_) + (size_t)(is_3in ? st : 0) * M * D * 2); };
            l0_.launch(k_xmx_gemm_nt_, gemm_gx((uint32_t)((QSIDE_N + 31) / 32)), m64, 1, 64, 1, 1,
                       stream(0), wrows(0), qside_buf_, M, QSIDE_N, D, 0);
            l0_.launch(k_xmx_gemm_nt_, gemm_gx(1024 / 32), m64, 1, 64, 1, 1,
                       stream(1), wrows(6560), k_buf_, M, 1024, D, 0);
            l0_.launch(k_xmx_gemm_nt_, gemm_gx(1024 / 32), m64, 1, 64, 1, 1,
                       stream(2), wrows(7584), v_buf_, M, 1024, D, 0);
            if (!lw.is_local) {
                l0_.launch(k_xmx_gemm_nt_, gemm_gx(1), m64, 1, 64, 1, 1, stream(1), wrows(8608), dk_buf_, M, 32, D, 0);
                l0_.launch(k_xmx_gemm_nt_, gemm_gx(1), m64, 1, 64, 1, 1, stream(2), wrows(8640), dv_buf_, M, 32, D, 0);
            }
        } else {
            l0_.launch(k_qkv_xmx_fused_, (uint32_t)((lw.n_all_qkv + 127) / 128), m_xmx, 1, 64, 1, 1,
                       inputs_bf16_, lw.w_all_qkv,
                       qside_buf_, k_buf_, v_buf_,
                       lw.is_local ? dummy_dev_ : dk_buf_,
                       lw.is_local ? dummy_dev_ : dv_buf_,
                       M, lw.n_all_qkv, D, is_3in);
            l0_.ts_last_bf16(M, i, "qkv.bf16", lw.n_all_qkv, D);
        }

        // KV conv/clip/norm/cache + Q clip + R clip + rel_bias
        int is_local_i = lw.is_local ? 1 : 0;
        // Prompt chunks: K/V branch in blocks of 16 rows (+ ring refresh), Q/R branches in the same kernel.
        const int kv_wgs = (M > 16) ? 0 : 16;
        if (M > 16) {
            l0_.launch(k_prologue_kv_par_, 16, (uint32_t)((M + 15) / 16), 1, 128, 1, 1,
                       k_buf_, v_buf_, lw.k_sconv_w, lw.v_sconv_w,
                       lw.is_local ? dummy_dev_ : dk_buf_,
                       lw.is_local ? dummy_dev_ : dv_buf_,
                       v.k_ring, v.v_ring, v.k_cache, v.v_cache,
                       pos_dev_, M, v.kv_cap, is_local_i);
            l0_.launch(k_ring_commit_, 1024 / 256, 1, 1, 256, 1, 1,
                       k_buf_, dummy_dev_, dummy_dev_, v.k_ring, pos_dev_, M, 1024, 0);
            l0_.launch(k_ring_commit_, 1024 / 256, 1, 1, 256, 1, 1,
                       v_buf_, dummy_dev_, dummy_dev_, v.v_ring, pos_dev_, M, 1024, 0);
        }
        l0_.launch(kd(k_prologue_all_, k_prologue_all_128_), (uint32_t)(kv_wgs + 48 * M), 1, 1, 128, 1, 1,
                   qside_buf_, k_buf_, v_buf_,
                   lw.k_sconv_w, lw.v_sconv_w,
                   lw.is_local ? dummy_dev_ : dk_buf_,
                   lw.is_local ? dummy_dev_ : dv_buf_,
                   lw.q_scale, lw.r_scale, lw.rel_proj,
                   v.k_ring, v.v_ring, v.k_cache, v.v_cache,
                   q_clip_buf_, rel_bias_buf_, pos_dev_,
                   M, v.kv_cap, is_local_i, kv_wgs, nullptr, (long)0, (long)0);

        // Attention: prompt chunks (M > 16) use the XMX flash-attention kernel (one SG per GQA head);
        // M == 16 keeps the BF16 XMX prefill kernel; low-latency decode/verify keeps exact 1pass/splitkv.
        if (M > 16 && k_prefill_attn_xmx_ != nullptr) {
            l0_.launch(k_prefill_attn_xmx_, (uint32_t)((M + 7) / 8), 8, 1, 48, 1, 1,
                       q_clip_buf_, v.k_cache, v.v_cache, rel_bias_buf_,
                       qside_buf_, attn_gated_buf_, pos_dev_, M, v.kv_cap, is_local_i);
        } else if (M >= 16 && k_attn_pre_xmx_ != nullptr) {
            l0_.launch(k_attn_pre_xmx_, (uint32_t)((M + 7) / 8), 8u, 1u, 64u, 1u, 1u,
                       q_clip_buf_, v.k_cache, v.v_cache, rel_bias_buf_,
                       qside_buf_, attn_gated_buf_, pos_dev_, M, v.kv_cap, is_local_i);
        } else if (lw.is_local) {
            // 4 splits of the 1024-key window: 32 WGs (one WG per KV head used only 8 Xe cores; 8 splits is slower).
            const int n_splits = 4;
            l0_.launch(k_attn_dec_split_, 8, (uint32_t)n_splits, (uint32_t)M, 256, 1, 1,
                       q_clip_buf_, v.k_cache, v.v_cache, rel_bias_buf_,
                       o_part_buf_, lse_part_buf_, pos_dev_, n_splits, v.kv_cap, 1);
            l0_.launch(kd(k_attn_combine_, k_attn_combine_128_), 24, (uint32_t)M, 1, 128, 1, 1,
                       o_part_buf_, lse_part_buf_, qside_buf_, attn_gated_buf_,
                       n_splits, QSIDE_N, QSIDE_G_OFF, QSIDE_S_OFF);
        } else {
            const int n_splits = 32;
            l0_.launch(k_attn_dec_split_, 8, (uint32_t)n_splits, (uint32_t)M, 256, 1, 1,
                       q_clip_buf_, v.k_cache, v.v_cache, rel_bias_buf_,
                       o_part_buf_, lse_part_buf_, pos_dev_, n_splits, v.kv_cap, 0);
            l0_.launch(kd(k_attn_combine_, k_attn_combine_128_), 24, (uint32_t)M, 1, 128, 1, 1,
                       o_part_buf_, lse_part_buf_, qside_buf_, attn_gated_buf_,
                       n_splits, QSIDE_N, QSIDE_G_OFF, QSIDE_S_OFF);
        }

        // wo_ud: XeFITQ v4.1 OR EXL3 OR BF16 XMX
        if (lw.attn_is_xefitq) {
            launch_xefitq_linear(lw.wo_xefitq, attn_gated_buf_, attn_partial_buf_, M);
        } else if (lw.attn_is_exl3) {
            project("wo_exl3", lw.wo_exl3, [&] { launch_exl3_linear(lw.wo_exl3, attn_gated_buf_, attn_partial_buf_, M); });
        } else if (M > 16) {
            l0_.launch(k_xmx_gemm_nt_, gemm_gx((uint32_t)(D / 32)), m64, 1, 64, 1, 1,
                       attn_gated_buf_, lw.wo_ud, attn_partial_buf_, M, D, 3072, 0);
        } else {
            l0_.launch(k_wo_xmx_k4_, (uint32_t)((D + 31) / 32), m_xmx, 1, 64, 1, 1,
                       attn_gated_buf_, lw.wo_ud, attn_partial_buf_, M, D, 3072);
            l0_.ts_last_bf16(M, i, "wo.bf16", D, 3072);
        }

        // Attention short conv, then the MLP AttnRes mix.
        bool first = (i % cfg_.n_layers_per_block == 0);
        int mlp_n_stack = num_blocks + (first ? 1 : 0);
        int mlp_apply_norm = looped ? 0 : 1;
        if (M > 16) {
            l0_.launch(k_sconv_par_, (uint32_t)((D + 255) / 256), (uint32_t)((M + 15) / 16), 1, 256, 1, 1,
                       attn_partial_buf_, dummy_dev_, dummy_dev_, lw.attn_sconv_w, v.attn_ring, attn_out_buf_,
                       dummy_dev_, dummy_dev_, pos_dev_, M, D, 0, 0, 0);
            l0_.launch(k_ring_commit_, (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                       attn_partial_buf_, dummy_dev_, dummy_dev_, v.attn_ring, pos_dev_, M, D, 0);
        } else {
            l0_.launch(kd(k_sconv_static_, k_sconv_static_128_), (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                       attn_partial_buf_, lw.attn_sconv_w, v.attn_ring, attn_out_buf_,
                       dummy_dev_, dummy_dev_, pos_dev_, M, D, 0, 0, nullptr, (long)0);
        }
        attn_res(1, first ? attn_out_buf_ : partial, first ? dummy_dev_ : attn_out_buf_,
                 mlp_queries_[i], lw.mlp_norm_w, mlp_in_bf16_, mlp_in_fp32_,
                 mlp_n_stack, first ? 0 : 1, mlp_apply_norm);

        if (looped) {
            void* msg_mlp = fp32_slice(messages_fp32_, 3);
            void* down_mlp = static_cast<uint8_t*>(lw.ctrl_down) + (size_t)3 * 64 * (2 * D) * 2;
            void* gf_mlp   = static_cast<uint8_t*>(lw.ctrl_gf)   + (size_t)3 * (2 * D) * 64 * 2;
            int64_t zero_s = 0;
            l0_.launch(kd(k_pair_rms_norm_, k_pair_rms_norm_128_), 1, (uint32_t)M, 1, 256, 1, 1,
                       mlp_in_fp32_, msg_mlp, pair_bf16_, zero_s, M, D, eps);
            if (M > 16) {
                l0_.launch(k_xmx_gemm_nt_, gemm_gx(64 / 32), m64, 1, 64, 1, 1,
                           pair_bf16_, down_mlp, ctrl_hid_, M, 64, 2 * D, 0);
                l0_.launch(k_xmx_gemm_nt_, gemm_gx((2 * D) / 32), m64, 1, 64, 1, 1,
                           ctrl_hid_, gf_mlp, ctrl_gf_out_, M, 2 * D, 64, 1);
            } else {
                l0_.launch(k_gemv_splitk_, 64, (uint32_t)M, 1, 64, 1, 1,
                           pair_bf16_, down_mlp, ctrl_hid_, M, 64, 2 * D, 0);
                l0_.launch(k_ctrl_up_lane_, (2 * D) / 64, (uint32_t)M, 1, 64, 1, 1,
                           ctrl_hid_, gf_mlp, ctrl_gf_out_, M, 2 * D);
            }
            blend_rms_norm(1, mlp_in_fp32_, msg_mlp, lw.mlp_norm_w, mlp_in_bf16_, zero_s, zero_s);
        }

        // MoE Router (32 WGs of 64 threads -> 100% Xe2 core fill; 128-row XMX would be 1 WG!)
        if (M > 16) {
            l0_.launch(k_xmx_gemm_nt_, gemm_gx(128 / 32), m64, 1, 64, 1, 1,
                       mlp_in_bf16_, lw.gate_w, router_logits_, M, 128, D, 1);
        } else {
            l0_.launch(k_gemv_splitk_, 128, (uint32_t)M, 1, 64, 1, 1,
                       mlp_in_bf16_, lw.gate_w, router_logits_, M, 128, D, 1);
            l0_.ts_last_bf16(M, i, "router.bf16", 128, D);
        }
        l0_.launch(kd(k_router_topk_, k_router_topk_128_), (uint32_t)M, 1, 1, 128, 1, 1,
                   router_logits_, lw.gate_bias, router_ids_, router_w_, cfg_.route_scale);

        void* residual_ptr = first ? dummy_dev_ : partial;
        int has_res = first ? 0 : 1;
        if (first) num_blocks += 1;
        void* next_partial = stack_ptr(num_blocks);

        // Determine next visit AttnRes parameters
        bool is_last_visit = (vi + 1 == slot_visits.size());
        bool next_restarts = (!is_last_visit &&
                              slot_visits[vi + 1].layer_id == cfg_.core_start &&
                              slot_visits[vi + 1].pass_idx > 0);
        int next_q = 1;
        int next_apply_norm = 1;
        void* next_query_ptr = output_query_;
        void* next_norm_ptr = w_final_norm_;
        if (!is_last_visit && !next_restarts) {
            const auto& nv = slot_visits[vi + 1];
            next_q = layers_[nv.layer_id].is_local ? 1 : 3;
            next_apply_norm = (nv.pass_idx > 0) ? 0 : 1;
            next_query_ptr = attn_queries_[nv.layer_id - 1];
            next_norm_ptr = layers_[nv.layer_id].attn_norm_w;
        }

        if (lw.moe_exl3.is_exl3) {
            l0_.ts_project(M, i, "routed.exl3", [&] {
                const int I = cfg_.intermediate_size;
                const auto& e = lw.moe_exl3;
                return cfg_.top_k * (exl3_weight_bytes(D, I, e.bg) + exl3_weight_bytes(D, I, e.bu)
                                     + exl3_weight_bytes(I, D, e.bd));
            }, [&] { launch_exl3_moe(lw, M); });
            if (M == 1 && (next_restarts || next_q == 1)) {
                int do_ar = next_restarts ? 0 : 1;
                l0_.launch(kd(k_moe_red_sconv_ar_m1_, k_moe_red_sconv_ar_m1_128_), (uint32_t)(do_ar ? next_q : 1), 1, 1, 256, 1, 1,
                           moe_w2_part_, router_w_, lw.mlp_sconv_w, v.mlp_ring, stack_buf_,
                           attn_out_buf_, residual_ptr, next_query_ptr, next_norm_ptr,
                           inputs_bf16_, inputs_fp32_, pos_dev_,
                           D, num_blocks, has_res, do_ar, next_apply_norm, eps);
                if (!is_last_visit && !next_restarts) {
                    inputs_is_fp32 = (next_apply_norm == 0);
                    cur_inputs_ptr = inputs_is_fp32 ? inputs_fp32_ : inputs_bf16_;
                    inputs_valid = true;
                }
            } else {
                l0_.launch(kd(k_moe_reduce_sconv_, k_moe_reduce_sconv_128_), (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                           moe_w2_part_, router_w_, lw.mlp_sconv_w, v.mlp_ring, next_partial,
                           attn_out_buf_, residual_ptr, pos_dev_, M, D, has_res, nullptr, (long)0);
                if (!next_restarts) {
                    l0_.launch(kd(k_attn_res_, k_attn_res_128_), (uint32_t)next_q, (uint32_t)M, 1, 256, 1, 1,
                               stack_buf_, next_partial, dummy_dev_,
                               next_query_ptr, next_norm_ptr,
                               inputs_bf16_, inputs_fp32_,
                               stack_stride_elems, M, D,
                               num_blocks, 0, 1, next_apply_norm, eps);
                    if (!is_last_visit) {
                        inputs_is_fp32 = (next_apply_norm == 0);
                        cur_inputs_ptr = inputs_is_fp32 ? inputs_fp32_ : inputs_bf16_;
                        inputs_valid = true;
                    }
                }
            }
        } else {
        bool use_grouped = (M >= 2 && M <= 16);
        uint32_t max_u = (uint32_t)std::min(128, M * 8);
        if (use_grouped) {
            l0_.launch(k_moe_group_routes_, 1, 1, 1, 128, 1, 1,
                       router_ids_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                       moe_sorted_routes_, moe_num_unique_, M * 8);
        }

        if (M > 16) {
            // Prompt chunk: routes sorted by expert, XMX grouped GEMMs (each expert read once per 32-route tile).
            const int n_routes = M * 8;
            const uint32_t max_tiles = (uint32_t)(n_routes / 32 + 128);
            const bool nv = !lw.is_mxfp8;
            l0_.launch(k_moe_sort_xmx_, 1, 1, 1, 512, 1, 1,
                       router_ids_, moe_xmx_sorted_, moe_xmx_tiles_, moe_xmx_ntiles_, n_routes);
            l0_.launch(k_moe_gather_rows_, (uint32_t)n_routes, 1, 1, 32, 1, 1,
                       mlp_in_bf16_, moe_xmx_sorted_, moe_xmx_xg_, D, nv ? 1 : 0);   // NVFP4: FP16 A operand
            l0_.launch(nv ? k_nvfp4_w13_xmx_ : k_mxfp8_w13_xmx_, (uint32_t)(1152 / 64), max_tiles, 1, 64, 1, 1,
                       moe_xmx_xg_, moe_xmx_tiles_, moe_xmx_ntiles_,
                       lw.w13_w, lw.w13_s, nv ? lw.w13_outer : dummy_dev_, moe_xmx_act_,
                       n_routes, 1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
            l0_.launch(nv ? k_nvfp4_w2_xmx_ : k_mxfp8_w2_xmx_, (uint32_t)(D / 128), max_tiles, 1, 64, 1, 1,
                       moe_xmx_act_, moe_xmx_tiles_, moe_xmx_ntiles_, moe_xmx_sorted_,
                       lw.w2_w, lw.w2_s, nv ? lw.w2_outer : dummy_dev_, moe_w2_part_,
                       n_routes, D, 1152);
            l0_.launch(k_sconv_par_, (uint32_t)((D + 255) / 256), (uint32_t)((M + 15) / 16), 1, 256, 1, 1,
                       dummy_dev_, moe_w2_part_, router_w_, lw.mlp_sconv_w, v.mlp_ring, next_partial,
                       attn_out_buf_, residual_ptr, pos_dev_, M, D, 1, has_res, 1);
            l0_.launch(k_ring_commit_, (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                       dummy_dev_, moe_w2_part_, router_w_, v.mlp_ring, pos_dev_, M, D, 1);
            if (!next_restarts) {
                attn_res((uint32_t)next_q, next_partial, dummy_dev_, next_query_ptr, next_norm_ptr,
                         inputs_bf16_, inputs_fp32_, num_blocks, 0, next_apply_norm);
                if (!is_last_visit) {
                    inputs_is_fp32 = (next_apply_norm == 0);
                    cur_inputs_ptr = inputs_is_fp32 ? inputs_fp32_ : inputs_bf16_;
                    inputs_valid = true;
                }
            }
        } else if (!lw.is_mxfp8) {
            if (use_grouped) {
                l0_.launch(k_nvfp4_w13_grp_, 1152 / 4, max_u, 1, 64, 1, 1,
                           mlp_in_bf16_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                           moe_sorted_routes_, moe_num_unique_,
                           lw.w13_w, lw.w13_s, lw.w13_outer, moe_act_,
                           1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
                l0_.launch(k_nvfp4_w2_grp_, (uint32_t)(D / 8), max_u, 1, 64, 1, 1,
                           moe_act_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                           moe_sorted_routes_, moe_num_unique_,
                           lw.w2_w, lw.w2_s, lw.w2_outer, moe_w2_part_, D, 1152);
            } else {
                l0_.launch(kd(k_nvfp4_w13_, k_nvfp4_w13_128_), 1152 / 4, (uint32_t)(M * 8), 1, 64, 1, 1,
                           mlp_in_bf16_, router_ids_, lw.w13_w, lw.w13_s,
                           lw.w13_outer, moe_act_,
                           1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
                l0_.launch(kd(k_nvfp4_w2_expert_, k_nvfp4_w2_expert_128_), (uint32_t)(D / 8), (uint32_t)(M * 8), 1, 64, 1, 1,
                           moe_act_, router_ids_, lw.w2_w, lw.w2_s,
                           lw.w2_outer, moe_w2_part_, D, 1152);
            }
            l0_.launch(kd(k_moe_reduce_sconv_, k_moe_reduce_sconv_128_), (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                       moe_w2_part_, router_w_, lw.mlp_sconv_w, v.mlp_ring, next_partial,
                       attn_out_buf_, residual_ptr, pos_dev_, M, D, has_res, nullptr, (long)0);
            if (!next_restarts) {
                attn_res((uint32_t)next_q, next_partial, dummy_dev_, next_query_ptr, next_norm_ptr,
                         inputs_bf16_, inputs_fp32_, num_blocks, 0, next_apply_norm);
                if (!is_last_visit) {
                    inputs_is_fp32 = (next_apply_norm == 0);
                    cur_inputs_ptr = inputs_is_fp32 ? inputs_fp32_ : inputs_bf16_;
                    inputs_valid = true;
                }
            }
        } else {
            if (use_grouped) {
                l0_.launch(k_mxfp8_w13_grp_, 1152 / 4, max_u, 1, 64, 1, 1,
                           mlp_in_bf16_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                           moe_sorted_routes_, moe_num_unique_,
                           lw.w13_w, lw.w13_s, moe_act_,
                           1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
                l0_.launch(k_mxfp8_w2_grp_, (uint32_t)(D / 4), max_u, 1, 64, 1, 1,
                           moe_act_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                           moe_sorted_routes_, moe_num_unique_,
                           lw.w2_w, lw.w2_s, moe_w2_part_, D, 1152);
                l0_.launch(kd(k_moe_reduce_sconv_, k_moe_reduce_sconv_128_), (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                           moe_w2_part_, router_w_, lw.mlp_sconv_w, v.mlp_ring, next_partial,
                           attn_out_buf_, residual_ptr, pos_dev_, M, D, has_res, nullptr, (long)0);
            } else {
                l0_.launch(kd(k_mxfp8_w13_, k_mxfp8_w13_128_), 1152 / 4, (uint32_t)(M * 8), 1, 64, 1, 1,
                           mlp_in_bf16_, router_ids_, lw.w13_w, lw.w13_s, moe_act_,
                           1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
                l0_.launch(kd(k_mxfp8_w2_, k_mxfp8_w2_128_), (uint32_t)(D / 4), (uint32_t)M, 1, 64, 1, 1,
                           moe_act_, router_ids_, router_w_, lw.w2_w, lw.w2_s,
                           moe_out_, D, 1152);
                l0_.launch(kd(k_sconv_static_, k_sconv_static_128_), (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                           moe_out_, lw.mlp_sconv_w, v.mlp_ring, next_partial,
                           attn_out_buf_, residual_ptr, pos_dev_, M, D, 1, has_res, nullptr, (long)0);
            }
            if (!next_restarts) {
                attn_res((uint32_t)next_q, next_partial, dummy_dev_, next_query_ptr, next_norm_ptr,
                         inputs_bf16_, inputs_fp32_, num_blocks, 0, next_apply_norm);
                if (!is_last_visit) {
                    inputs_is_fp32 = (next_apply_norm == 0);
                    cur_inputs_ptr = inputs_is_fp32 ? inputs_fp32_ : inputs_bf16_;
                    inputs_valid = true;
                }
            }
        }
        }
    }
    if (capture_taps) {
        l0_.launch(k_copy_tap_, (uint32_t)M, 1, 1, 256, 1, 1, inputs_bf16_, target_taps_buf_, 3, D);
    }

    int lm_M = compute_all_logits ? M : 1;
    void* lm_in = compute_all_logits
                      ? inputs_bf16_
                      : static_cast<uint8_t*>(inputs_bf16_) + (size_t)(M - 1) * D * 2;
    const size_t head_begin = l0_.ts_cursor_;
    if (unembed_exl3_.is_exl3) {
        const auto& part = unembed_exl3_.parts[0].base;
        const int bslot = exl3_bits2_index(part.bits2);
        const int apply_h128 = 1;
        void* raw_logits = (part.N == cfg_.unpadded_vocab_size) ? logits_buf_ : exl3_logits_pad_;
        l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)lm_M, 1u, 16u, 1u, 1u,
                   lm_in, part.suh, exl3_a_f16_, lm_M, part.K);
        l0_.launch(k_exl3_lmhead_dec_[(size_t)bslot], (uint32_t)((part.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                   exl3_a_f16_, part.w_pack, part.svh, raw_logits, lm_M, part.N, part.K, apply_h128);
        if (part.N != cfg_.unpadded_vocab_size) {
            l0_.d2d_2d(logits_buf_, (size_t)cfg_.unpadded_vocab_size * sizeof(float), 0,
                       exl3_logits_pad_, (size_t)part.N * sizeof(float),
                       (size_t)cfg_.unpadded_vocab_size * sizeof(float), (size_t)lm_M);
        }
        if (cfg_.final_logit_softcapping > 0.0f) {
            l0_.launch(kd(k_logit_softcap_, k_logit_softcap_128_),
                       (uint32_t)((cfg_.unpadded_vocab_size + 255) / 256), (uint32_t)lm_M, 1u, 256u, 1u, 1u,
                       logits_buf_, lm_M, cfg_.unpadded_vocab_size, cfg_.unpadded_vocab_size,
                       cfg_.final_logit_softcapping);
        }
    } else {
        uint32_t lm_xmx = (uint32_t)((lm_M + 15) / 16);
        l0_.launch(k_bf16_xmx_f32_,
                   (uint32_t)((cfg_.unpadded_vocab_size + 127) / 128), lm_xmx, 1,
                   64, 1, 1,
                   lm_in, w_unembed_, logits_buf_,
                   lm_M, cfg_.unpadded_vocab_size, D, cfg_.final_logit_softcapping);
    }
    if (M == 1 && l0_.ts_mbu_active()) {
        const size_t bytes = unembed_exl3_.is_exl3 ? exl3_parts_bytes(unembed_exl3_.parts) : size_t(cfg_.unpadded_vocab_size) * D * 2;
        l0_.ts_mbu_.push_back({head_begin, l0_.ts_cursor_, "lm_head", bytes});
    }
    if (out_mode == 1 || out_mode == 2) {
        constexpr int K = GpuTop64Mass::K;
        constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
        const int V = cfg_.unpadded_vocab_size;
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)lm_M, 1u, 256u, 1u, 1u,
                   logits_buf_, d_topk_part_val_, d_topk_part_idx_, V, K, num_wg);
        l0_.launch(k_topk_s2_, 1u, (uint32_t)lm_M, 1u, 256u, 1u, 1u,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   num_wg * K, K, V);
        if (out_mode == 2) {
            for (int r = 0; r < lm_M; ++r) {
                void* logits_row = static_cast<float*>(logits_buf_) + (size_t)r * (size_t)V;
                void* top_row    = static_cast<float*>(d_topk_val_) + (size_t)r * K;
                void* mpart_row  = static_cast<float*>(d_mass_part_) + (size_t)r * (size_t)(2 * num_wg);
                void* mass_row   = static_cast<float*>(d_mass_) + (size_t)r * 2;
                l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
                           logits_row, top_row, mpart_row, V, mass_temp);
                l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
                           mpart_row, mass_row, num_wg);
            }
        }
    } else {
        l0_.launch(k_argmax_part_, 64, (uint32_t)lm_M, 1, 256, 1, 1,
                   logits_buf_, argmax_pv_, argmax_pi_, cfg_.unpadded_vocab_size);
        l0_.launch(k_argmax_final_, (uint32_t)lm_M, 1, 1, 64, 1, 1, argmax_pv_, argmax_pi_, out_tok_dev_);
    }
}

void Inkling2Engine::encode_slots_forward(int C) {
    const int D = cfg_.hidden_size;
    const float eps = cfg_.rms_norm_eps;
    const int64_t stack_stride_elems = (int64_t)C * D;
    const size_t slot_bytes = (size_t)C * D * 2;
    const uint32_t m_tiles = (uint32_t)((C + 7) / 8);
    const uint32_t m_xmx   = (uint32_t)((C + 15) / 16);
    const uint32_t m64     = (uint32_t)((C + 63) / 64);   // ink2_xmx_gemm_nt row tiles (C > 16)
    const auto gemm_gx = [](uint32_t n32) { return (n32 + 3) / 4; };   // 4 SGs x 32 columns per WG
    const size_t n_visits = visits_by_slot_[0].size();
    const auto kd = [&](ze_kernel_handle_t k256, ze_kernel_handle_t k128) -> ze_kernel_handle_t {
        return (use_dec128_ && C <= 16 && k128 != nullptr) ? k128 : k256;
    };
    // The fused AttnRes kernels are row-per-work-group, but keep the 256-GRF module above the
    // decode batch size so a row's result never depends on C (ADR-005).
    const auto kd_res = [&](ze_kernel_handle_t k256, ze_kernel_handle_t k128) -> ze_kernel_handle_t {
        return (C <= 16 && k128 != nullptr) ? k128 : k256;
    };

    auto stack_ptr = [&](int b) -> void* {
        return static_cast<uint8_t*>(stack_buf_) + (size_t)b * slot_bytes;
    };
    auto fp32_slice = [&](void* base, int s) -> void* {
        return static_cast<uint8_t*>(base) + (size_t)s * C * D * 4;
    };

    l0_.launch(kd(k_embed_norm_, k_embed_norm_128_), (uint32_t)C, 1, 1, 256, 1, 1,
               tok_ids_dev_, w_embed_, w_embed_norm_, stack_ptr(0), D, eps);

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool has_prelude_dests = false;
    bool inputs_is_fp32 = false;
    bool inputs_valid = false;
    void* cur_inputs_ptr = nullptr;

    for (size_t vi = 0; vi < n_visits; ++vi) {
        const auto& v0 = visits_by_slot_[0][vi];
        const int i = v0.layer_id;
        const int pass_idx = v0.pass_idx;
        const bool looped = (pass_idx > 0);
        const auto& lw = layers_[i];

        if (i == cfg_.core_start && !looped) {
            prelude_blocks = num_blocks;
            l0_.d2d(prelude_partial_, stack_ptr(num_blocks), slot_bytes);
        } else if (i == cfg_.core_start && looped) {
            l0_.d2d(bank_buf_, stack_ptr(prelude_blocks + 1), 2 * slot_bytes);
            num_blocks = prelude_blocks;
            l0_.d2d(stack_ptr(num_blocks), prelude_partial_, slot_bytes);
            if (!has_prelude_dests) {
                l0_.launch(kd_res(k_attn_res_, k_attn_res_128_), 1, (uint32_t)C, 1, 256, 1, 1,
                           stack_buf_, prelude_partial_, dummy_dev_,
                           attn_queries_[i - 1], dummy_dev_,
                           dummy_dev_, prelude_dests_,
                           stack_stride_elems, C, D,
                           num_blocks, 0, 1, 0, eps);
                has_prelude_dests = true;
            }
            cur_inputs_ptr = prelude_dests_;
            inputs_is_fp32 = true;
            inputs_valid = true;
        }

        void* partial = stack_ptr(num_blocks);
        int is_3in = (!lw.is_local || looped) ? 1 : 0;
        if (looped) {
            int64_t dest_stride_s = lw.is_local ? 0 : (int64_t)C * D;
            int64_t norm_stride_s = lw.is_local ? 0 : (int64_t)D;
            l0_.launch(kd(k_msg_pair_rms_, k_msg_pair_rms_128_), 4, (uint32_t)C, 1, 256, 1, 1,
                       bank_buf_, message_queries_[i - cfg_.core_start],
                       cur_inputs_ptr, messages_fp32_, pair_bf16_,
                       dest_stride_s, C, D, eps);
            if (C > 16) {
                l0_.launch(k_xmx_gemm_nt_, gemm_gx(64 / 32), m64, 3, 64, 1, 1,
                           pair_bf16_, lw.ctrl_down, ctrl_hid_, C, 64, 2 * D, 0);
                l0_.launch(k_xmx_gemm_nt_, gemm_gx((2 * D) / 32), m64, 3, 64, 1, 1,
                           ctrl_hid_, lw.ctrl_gf, ctrl_gf_out_, C, 2 * D, 64, 1);
            } else {
                l0_.launch(k_gemv_splitk_, 64, (uint32_t)C, 3, 64, 1, 1,
                           pair_bf16_, lw.ctrl_down, ctrl_hid_, C, 64, 2 * D, 0);
                l0_.launch(k_ctrl_up_lane_, (2 * D) / 64, (uint32_t)C, 3, 64, 1, 1,
                           ctrl_hid_, lw.ctrl_gf, ctrl_gf_out_, C, 2 * D);
            }
            l0_.launch(kd(k_blend_rms_norm_, k_blend_rms_norm_128_), 3, (uint32_t)C, 1, 256, 1, 1,
                       cur_inputs_ptr, messages_fp32_, ctrl_gf_out_,
                       lw.attn_norm_w, inputs_bf16_,
                       dest_stride_s, norm_stride_s, C, D, eps);
        } else if (!inputs_valid) {
            l0_.launch(kd(k_rms_norm_, k_rms_norm_128_), (uint32_t)C, 1, 1, 256, 1, 1,
                       partial, lw.attn_norm_w, inputs_bf16_, D, eps);
        }

        // Batched QKV across all C slots (reads weights ONCE!)
        if (lw.attn_is_xefitq) {
            void* in_q = inputs_bf16_;
            void* in_k = is_3in ? static_cast<void*>(static_cast<uint8_t*>(inputs_bf16_) + slot_bytes) : inputs_bf16_;
            void* in_v = is_3in ? static_cast<void*>(static_cast<uint8_t*>(inputs_bf16_) + 2 * slot_bytes) : inputs_bf16_;
            launch_xefitq_linear(lw.wq_xefitq, in_q, qside_buf_, C, QSIDE_N, 0);
            launch_xefitq_linear(lw.wr_xefitq, in_q, qside_buf_, C, QSIDE_N, QSIDE_R_OFF);
            launch_xefitq_linear(lw.wgate_attn_xefitq, in_q, qside_buf_, C, QSIDE_N, QSIDE_G_OFF);
            l0_.launch(k_bf16_gemv_bf16_, 24 / 4, m_tiles, 1, 64, 1, 1,
                       in_q, lw.w_sink_bf16, sink_tmp_buf_, C, 24, D);
            l0_.d2d_2d(qside_buf_, (size_t)QSIDE_N * 2, (size_t)QSIDE_S_OFF * 2,
                       sink_tmp_buf_, (size_t)24 * 2, (size_t)24 * 2, (size_t)C);
            launch_xefitq_linear(lw.wk_xefitq, in_k, k_buf_, C);
            launch_xefitq_linear(lw.wv_xefitq, in_v, v_buf_, C);
            if (!lw.is_local) {
                l0_.launch(k_bf16_gemv_bf16_, 32 / 4, m_tiles, 1, 64, 1, 1,
                           in_k, lw.w_dk_bf16, dk_buf_, C, 32, D);
                l0_.launch(k_bf16_gemv_bf16_, 32 / 4, m_tiles, 1, 64, 1, 1,
                           in_v, lw.w_dv_bf16, dv_buf_, C, 32, D);
            }
        } else if (lw.attn_is_exl3) {
            void* in_q = inputs_bf16_;
            void* in_k = is_3in ? static_cast<void*>(static_cast<uint8_t*>(inputs_bf16_) + slot_bytes) : inputs_bf16_;
            void* in_v = is_3in ? static_cast<void*>(static_cast<uint8_t*>(inputs_bf16_) + 2 * slot_bytes) : inputs_bf16_;
            launch_exl3_linear(lw.qside_exl3, in_q, qside_buf_, C, QSIDE_N);
            l0_.launch(k_bf16_gemv_bf16_, 24 / 4, m_tiles, 1, 64, 1, 1,
                       in_q, lw.w_sink_bf16, sink_tmp_buf_, C, 24, D);
            l0_.d2d_2d(qside_buf_, (size_t)QSIDE_N * 2, (size_t)QSIDE_S_OFF * 2,
                       sink_tmp_buf_, (size_t)24 * 2, (size_t)24 * 2, (size_t)C);
            launch_exl3_linear(lw.wk_exl3, in_k, k_buf_, C);
            launch_exl3_linear(lw.wv_exl3, in_v, v_buf_, C);
            if (!lw.is_local) {
                l0_.launch(k_bf16_gemv_bf16_, 32 / 4, m_tiles, 1, 64, 1, 1,
                           in_k, lw.w_dk_bf16, dk_buf_, C, 32, D);
                l0_.launch(k_bf16_gemv_bf16_, 32 / 4, m_tiles, 1, 64, 1, 1,
                           in_v, lw.w_dv_bf16, dv_buf_, C, 32, D);
            }
        } else if (C > 16) {
            auto wrows = [&](int r0) { return static_cast<void*>(static_cast<uint8_t*>(lw.w_all_qkv) + (size_t)r0 * D * 2); };
            auto stream = [&](int st) { return static_cast<void*>(static_cast<uint8_t*>(inputs_bf16_) + (size_t)(is_3in ? st : 0) * C * D * 2); };
            l0_.launch(k_xmx_gemm_nt_, gemm_gx((uint32_t)((QSIDE_N + 31) / 32)), m64, 1, 64, 1, 1,
                       stream(0), wrows(0), qside_buf_, C, QSIDE_N, D, 0);
            l0_.launch(k_xmx_gemm_nt_, gemm_gx(1024 / 32), m64, 1, 64, 1, 1,
                       stream(1), wrows(6560), k_buf_, C, 1024, D, 0);
            l0_.launch(k_xmx_gemm_nt_, gemm_gx(1024 / 32), m64, 1, 64, 1, 1,
                       stream(2), wrows(7584), v_buf_, C, 1024, D, 0);
            if (!lw.is_local) {
                l0_.launch(k_xmx_gemm_nt_, gemm_gx(1), m64, 1, 64, 1, 1, stream(1), wrows(8608), dk_buf_, C, 32, D, 0);
                l0_.launch(k_xmx_gemm_nt_, gemm_gx(1), m64, 1, 64, 1, 1, stream(2), wrows(8640), dv_buf_, C, 32, D, 0);
            }
        } else {
            l0_.launch(k_qkv_xmx_fused_, (uint32_t)((lw.n_all_qkv + 127) / 128), m_xmx, 1, 64, 1, 1,
                       inputs_bf16_, lw.w_all_qkv,
                       qside_buf_, k_buf_, v_buf_,
                       lw.is_local ? dummy_dev_ : dk_buf_,
                       lw.is_local ? dummy_dev_ : dv_buf_,
                       C, lw.n_all_qkv, D, is_3in);
        }

        // Batched per-slot KV prologue + attention: slot assignment is data (slot_ids_dev_),
        // so this one launch sequence serves any slot set and replays as a recorded graph.
        int is_local_i = lw.is_local ? 1 : 0;
        {
            const long kv_stride = (long)v0.kv_cap * 8 * 128;   // ushort elements per slot cache
            l0_.launch(kd(k_prologue_all_, k_prologue_all_128_), (uint32_t)(16 * C + 48 * C), 1, 1, 128, 1, 1,
                       qside_buf_, k_buf_, v_buf_,
                       lw.k_sconv_w, lw.v_sconv_w,
                       lw.is_local ? dummy_dev_ : dk_buf_,
                       lw.is_local ? dummy_dev_ : dv_buf_,
                       lw.q_scale, lw.r_scale, lw.rel_proj,
                       slab_kring_[(size_t)vi], slab_vring_[(size_t)vi],
                       slab_k_[(size_t)vi], slab_v_[(size_t)vi],
                       q_clip_buf_, rel_bias_buf_, slot_pos_dev_,
                       C, v0.kv_cap, is_local_i, 16 * C, slot_ids_dev_, kv_stride, (long)(16 * 1024));
            if (lw.is_local) {
                l0_.launch(kd(k_attn_local_1pass_, k_attn_local_1pass_128_), 24, (uint32_t)C, 1, 128, 1, 1,
                           q_clip_buf_, slab_k_[(size_t)vi], slab_v_[(size_t)vi], rel_bias_buf_,
                           qside_buf_, attn_gated_buf_, slot_pos_dev_, v0.kv_cap,
                           slot_ids_dev_, kv_stride);
            } else {
                const int n_splits = 32;
                l0_.launch(kd(k_attn_splitkv_, k_attn_splitkv_128_), 8, (uint32_t)n_splits, (uint32_t)C, 48, 1, 1,
                           q_clip_buf_, slab_k_[(size_t)vi], slab_v_[(size_t)vi], rel_bias_buf_,
                           o_part_buf_, lse_part_buf_, slot_pos_dev_, n_splits, v0.kv_cap, 0,
                           slot_ids_dev_, kv_stride);
                l0_.launch(kd(k_attn_combine_, k_attn_combine_128_), 24, (uint32_t)C, 1, 128, 1, 1,
                           o_part_buf_, lse_part_buf_, qside_buf_, attn_gated_buf_,
                           n_splits, QSIDE_N, QSIDE_G_OFF, QSIDE_S_OFF);
            }
        }

        // Batched wo_ud across all C slots
        if (lw.attn_is_xefitq) {
            launch_xefitq_linear(lw.wo_xefitq, attn_gated_buf_, attn_partial_buf_, C);
        } else if (lw.attn_is_exl3) {
            launch_exl3_linear(lw.wo_exl3, attn_gated_buf_, attn_partial_buf_, C);
        } else if (C > 16) {
            l0_.launch(k_xmx_gemm_nt_, gemm_gx((uint32_t)(D / 32)), m64, 1, 64, 1, 1,
                       attn_gated_buf_, lw.wo_ud, attn_partial_buf_, C, D, 3072, 0);
        } else {
            l0_.launch(k_wo_xmx_k4_, (uint32_t)((D + 31) / 32), m_xmx, 1, 64, 1, 1,
                       attn_gated_buf_, lw.wo_ud, attn_partial_buf_, C, D, 3072);
        }

        // Batched attn_sconv (one WG per channel block per slot) + MLP AttnRes mix
        bool first = (i % cfg_.n_layers_per_block == 0);
        int mlp_n_stack = num_blocks + (first ? 1 : 0);
        int mlp_apply_norm = looped ? 0 : 1;
        {
            const long attn_ring_stride = (long)16 * D;
            l0_.launch(kd(k_sconv_static_, k_sconv_static_128_), (uint32_t)((D + 255) / 256), (uint32_t)C, 1, 256, 1, 1,
                       attn_partial_buf_, lw.attn_sconv_w, slab_attnring_[(size_t)vi], attn_out_buf_,
                       dummy_dev_, dummy_dev_, slot_pos_dev_, C, D, 0, 0, slot_ids_dev_, attn_ring_stride);
        }
        void* mlp_last = first ? attn_out_buf_ : partial;
        void* mlp_addend = first ? dummy_dev_ : attn_out_buf_;
        l0_.launch(kd_res(k_attn_res_, k_attn_res_128_), 1, (uint32_t)C, 1, 256, 1, 1,
                   stack_buf_, mlp_last, mlp_addend,
                   mlp_queries_[i], lw.mlp_norm_w,
                   mlp_in_bf16_, mlp_in_fp32_,
                   stack_stride_elems, C, D,
                   mlp_n_stack, first ? 0 : 1, 1, mlp_apply_norm, eps);

        if (looped) {
            void* msg_mlp = fp32_slice(messages_fp32_, 3);
            void* down_mlp = static_cast<uint8_t*>(lw.ctrl_down) + (size_t)3 * 64 * (2 * D) * 2;
            void* gf_mlp   = static_cast<uint8_t*>(lw.ctrl_gf)   + (size_t)3 * (2 * D) * 64 * 2;
            int64_t zero_s = 0;
            l0_.launch(kd(k_pair_rms_norm_, k_pair_rms_norm_128_), 1, (uint32_t)C, 1, 256, 1, 1,
                       mlp_in_fp32_, msg_mlp, pair_bf16_, zero_s, C, D, eps);
            if (C > 16) {
                l0_.launch(k_xmx_gemm_nt_, gemm_gx(64 / 32), m64, 1, 64, 1, 1,
                           pair_bf16_, down_mlp, ctrl_hid_, C, 64, 2 * D, 0);
                l0_.launch(k_xmx_gemm_nt_, gemm_gx((2 * D) / 32), m64, 1, 64, 1, 1,
                           ctrl_hid_, gf_mlp, ctrl_gf_out_, C, 2 * D, 64, 1);
            } else {
                l0_.launch(k_gemv_splitk_, 64, (uint32_t)C, 1, 64, 1, 1,
                           pair_bf16_, down_mlp, ctrl_hid_, C, 64, 2 * D, 0);
                l0_.launch(k_ctrl_up_lane_, (2 * D) / 64, (uint32_t)C, 1, 64, 1, 1,
                           ctrl_hid_, gf_mlp, ctrl_gf_out_, C, 2 * D);
            }
            l0_.launch(kd(k_blend_rms_norm_, k_blend_rms_norm_128_), 1, (uint32_t)C, 1, 256, 1, 1,
                       mlp_in_fp32_, msg_mlp, ctrl_gf_out_,
                       lw.mlp_norm_w, mlp_in_bf16_, zero_s, zero_s, C, D, eps);
        }

        // Batched MoE Router (split-K GEMV for the decode batch, XMX GEMM above it) + GPU top-k
        if (C > 16) {
            l0_.launch(k_xmx_gemm_nt_, gemm_gx(128 / 32), m64, 1, 64, 1, 1,
                       mlp_in_bf16_, lw.gate_w, router_logits_, C, 128, D, 1);
        } else {
            l0_.launch(k_gemv_splitk_, 128, (uint32_t)C, 1, 64, 1, 1,
                       mlp_in_bf16_, lw.gate_w, router_logits_, C, 128, D, 1);
        }
        l0_.launch(kd(k_router_topk_, k_router_topk_128_), (uint32_t)C, 1, 1, 128, 1, 1,
                   router_logits_, lw.gate_bias, router_ids_, router_w_, cfg_.route_scale);

        int has_res = first ? 0 : 1;
        if (first) num_blocks += 1;
        void* next_partial = stack_ptr(num_blocks);

        bool is_last_visit = (vi + 1 == n_visits);
        bool next_restarts = (!is_last_visit &&
                              visits_by_slot_[0][vi + 1].layer_id == cfg_.core_start &&
                              visits_by_slot_[0][vi + 1].pass_idx > 0);
        int next_q = 1;
        int next_apply_norm = 1;
        void* next_query_ptr = output_query_;
        void* next_norm_ptr = w_final_norm_;
        if (!is_last_visit && !next_restarts) {
            const auto& nv = visits_by_slot_[0][vi + 1];
            next_q = layers_[nv.layer_id].is_local ? 1 : 3;
            next_apply_norm = (nv.pass_idx > 0) ? 0 : 1;
            next_query_ptr = attn_queries_[nv.layer_id - 1];
            next_norm_ptr = layers_[nv.layer_id].attn_norm_w;
        }

        if (lw.moe_exl3.is_exl3) {
            launch_exl3_moe(lw, C, false);
        } else if (!lw.is_mxfp8) {
            // Grouped NVFP4 MoE: expert-sorted routes, one launch per projection (was C*8 per-route WGs).
            l0_.launch(k_moe_group_routes_, 1, 1, 1, 128, 1, 1,
                       router_ids_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                       moe_sorted_routes_, moe_num_unique_, C * 8);
            l0_.launch(k_nvfp4_w13_grp_, 1152 / 4, (uint32_t)std::min(128, C * 8), 1, 64, 1, 1,
                       mlp_in_bf16_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                       moe_sorted_routes_, moe_num_unique_,
                       lw.w13_w, lw.w13_s, lw.w13_outer, moe_act_,
                       1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
            l0_.launch(k_nvfp4_w2_grp_, (uint32_t)(D / 8), (uint32_t)std::min(128, C * 8), 1, 64, 1, 1,
                       moe_act_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                       moe_sorted_routes_, moe_num_unique_,
                       lw.w2_w, lw.w2_s, lw.w2_outer, moe_w2_part_, D, 1152);
        } else {
            uint32_t max_u = (uint32_t)std::min(128, C * 8);
            l0_.launch(k_moe_group_routes_, 1, 1, 1, 128, 1, 1,
                       router_ids_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                       moe_sorted_routes_, moe_num_unique_, C * 8);
            l0_.launch(k_mxfp8_w13_grp_, 1152 / 4, max_u, 1, 64, 1, 1,
                       mlp_in_bf16_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                       moe_sorted_routes_, moe_num_unique_,
                       lw.w13_w, lw.w13_s, moe_act_,
                       1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
            l0_.launch(k_mxfp8_w2_grp_, (uint32_t)(D / 4), max_u, 1, 64, 1, 1,
                       moe_act_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                       moe_sorted_routes_, moe_num_unique_,
                       lw.w2_w, lw.w2_s, moe_w2_part_, D, 1152);
        }

        // Batched mlp_reduce_sconv (one WG per channel block per slot) + next-visit AttnRes
        {
            const long mlp_ring_stride = (long)16 * D;
            void* res_ptr = first ? dummy_dev_ : partial;
            l0_.launch(kd(k_moe_reduce_sconv_, k_moe_reduce_sconv_128_), (uint32_t)((D + 255) / 256), (uint32_t)C, 1, 256, 1, 1,
                       moe_w2_part_, router_w_, lw.mlp_sconv_w, slab_mlpring_[(size_t)vi], next_partial,
                       attn_out_buf_, res_ptr, slot_pos_dev_, C, D, has_res, slot_ids_dev_, mlp_ring_stride);
        }
        if (!next_restarts) {
            l0_.launch(kd_res(k_attn_res_, k_attn_res_128_), (uint32_t)next_q, (uint32_t)C, 1, 256, 1, 1,
                       stack_buf_, next_partial, dummy_dev_,
                       next_query_ptr, next_norm_ptr,
                       inputs_bf16_, inputs_fp32_,
                       stack_stride_elems, C, D,
                       num_blocks, 0, 1, next_apply_norm, eps);
            if (!is_last_visit) {
                inputs_is_fp32 = (next_apply_norm == 0);
                cur_inputs_ptr = inputs_is_fp32 ? inputs_fp32_ : inputs_bf16_;
                inputs_valid = true;
            }
        }
    }

    // Batched unembed + argmax across all C slots
    if (unembed_exl3_.is_exl3) {
        const auto& part = unembed_exl3_.parts[0].base;
        const int bslot = exl3_bits2_index(part.bits2);
        const int apply_h128 = 1;
        void* raw_logits = (part.N == cfg_.unpadded_vocab_size) ? logits_buf_ : exl3_logits_pad_;
        l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)C, 1u, 16u, 1u, 1u,
                   inputs_bf16_, part.suh, exl3_a_f16_, C, part.K);
        l0_.launch(k_exl3_lmhead_dec_[(size_t)bslot], (uint32_t)((part.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                   exl3_a_f16_, part.w_pack, part.svh, raw_logits, C, part.N, part.K, apply_h128);
        if (part.N != cfg_.unpadded_vocab_size) {
            l0_.d2d_2d(logits_buf_, (size_t)cfg_.unpadded_vocab_size * sizeof(float), 0,
                       exl3_logits_pad_, (size_t)part.N * sizeof(float),
                       (size_t)cfg_.unpadded_vocab_size * sizeof(float), (size_t)C);
        }
        if (cfg_.final_logit_softcapping > 0.0f) {
            l0_.launch(kd(k_logit_softcap_, k_logit_softcap_128_),
                       (uint32_t)((cfg_.unpadded_vocab_size + 255) / 256), (uint32_t)C, 1u, 256u, 1u, 1u,
                       logits_buf_, C, cfg_.unpadded_vocab_size, cfg_.unpadded_vocab_size,
                       cfg_.final_logit_softcapping);
        }
    } else {
        uint32_t lm_xmx = (uint32_t)((C + 15) / 16);
        l0_.launch(k_bf16_xmx_f32_,
                   (uint32_t)((cfg_.unpadded_vocab_size + 127) / 128), lm_xmx, 1,
                   64, 1, 1,
                   inputs_bf16_, w_unembed_, logits_buf_,
                   C, cfg_.unpadded_vocab_size, D, cfg_.final_logit_softcapping);
    }
    l0_.launch(kd(k_argmax_, k_argmax_128_), (uint32_t)C, 1, 1, 256, 1, 1,
               logits_buf_, out_tok_dev_, cfg_.unpadded_vocab_size);
}

void Inkling2Engine::forward_batch(const int* tok_ids, const int* positions, int M,
                                   int* next_toks_out, bool all_logits,
                                   float* logits_out, bool is_verify,
                                   bool capture_taps, bool compute_topk) {
    invalidate_m1_sample_cache();
    if (M <= 0 || M > max_m_) {
        throw std::runtime_error("Inkling2Engine::forward_batch invalid M=" + std::to_string(M));
    }
    int pos = positions[0];
    if (pos < 0 || pos + M > max_seq_) {
        throw std::runtime_error("Inkling2Engine::forward_batch pos out of range");
    }
    for (int i = 0; i < M; ++i) {
        if (positions[i] != pos + i) {
            throw std::runtime_error("Inkling2Engine::forward_batch Phase I-0 requires contiguous positions");
        }
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Inkling2Engine::forward_batch invalid token id " + std::to_string(tok_ids[i]));
        }
    }
    if ((all_logits || is_verify) && M > 14) {
        throw std::runtime_error("Inkling2Engine::forward_batch verify/all_logits requires M <= 14 (16-slot sconv ring rollback bound)");
    }

    int lm_M = all_logits ? M : 1;
    const bool profile = l0_.ts_enabled_ || l0_.ts_mbu_decode(M);
    if (use_graph_replay_ && M <= 16 && !profile) {
        std::memcpy(h_slot_toks_, tok_ids, (size_t)M * sizeof(int));
        h_slot_pos_[0] = pos;
        const bool topk_ok = (M == 1) && !all_logits && (logits_out == nullptr) &&
                             (cfg_.unpadded_vocab_size <= 128 * 256 * 12);
        int out_mode = 0;
        if (logits_out != nullptr) {
            out_mode = 3; // single-sync in-graph pinned full-logits D2H for legacy logits_out callers
        } else if (topk_ok) {
            if (m1_sample_hint_ == 2 && m1_mass_hint_temp_ > 0.0f) out_mode = 2;
            else if (compute_topk || m1_sample_hint_ == 1) out_mode = 1;
        }
        if (out_mode == 2) {
            l0_.execute_recorded(get_or_record_m1_mass_graph(capture_taps, m1_mass_hint_temp_));
            if (next_toks_out) next_toks_out[0] = h_topk_idx_[0];
            m1_topk_ready_ = true;
            m1_mass_ready_ = true;
            m1_mass_ready_temp_ = m1_mass_hint_temp_;
            m1_topk_consumed_ = compute_topk;
            return;
        }
        const int graph_key = (M << 5) | (all_logits ? 16 : 0) | (capture_taps ? 8 : 0) | (out_mode & 7);
        auto it = replay_graphs_.find(graph_key);
        if (it == replay_graphs_.end()) {
            ze_command_list_handle_t cl = l0_.begin_record();
            l0_.h2d(tok_ids_dev_, h_slot_toks_, (size_t)M * sizeof(int));
            l0_.h2d(pos_dev_, h_slot_pos_, sizeof(int));
            encode_forward(M, all_logits, capture_taps, 0, (out_mode == 1) ? 1 : 0, 0.0f);
            if (out_mode == 1) {
                l0_.d2h(h_topk_val_, d_topk_val_, (size_t)GpuTop64Mass::K * sizeof(float));
                l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)GpuTop64Mass::K * sizeof(int));
            } else {
                l0_.d2h(h_slot_out_, out_tok_dev_, (size_t)lm_M * sizeof(int));
                if (out_mode == 3) {
                    const float* src = static_cast<const float*>(logits_buf_) +
                                       (size_t)(lm_M - 1) * cfg_.unpadded_vocab_size;
                    l0_.d2h(h_logits_pinned_, src, (size_t)cfg_.unpadded_vocab_size * sizeof(float));
                }
            }
            l0_.end_record(cl);
            it = replay_graphs_.emplace(graph_key, cl).first;
        }
        l0_.execute_recorded(it->second);
        if (out_mode == 1) {
            if (next_toks_out) next_toks_out[0] = h_topk_idx_[0];
            m1_topk_ready_ = true;
            m1_topk_consumed_ = compute_topk;
            return;
        }
        if (next_toks_out) {
            std::memcpy(next_toks_out, h_slot_out_, (size_t)lm_M * sizeof(int));
        }
        if (logits_out) {
            std::memcpy(logits_out, h_logits_pinned_, (size_t)cfg_.unpadded_vocab_size * sizeof(float));
        }
        return;
    }

    l0_.h2d(tok_ids_dev_, tok_ids, (size_t)M * sizeof(int));
    l0_.h2d(pos_dev_, &pos, sizeof(int));
    std::chrono::steady_clock::time_point start;
    if (profile) {
        l0_.sync();
        l0_.ts_begin();
        start = std::chrono::steady_clock::now();
    }
    encode_forward(M, all_logits, capture_taps, 0);
    if (next_toks_out) {
        l0_.d2h(next_toks_out, out_tok_dev_, (size_t)lm_M * sizeof(int));
    }
    if (logits_out) {
        const float* src = static_cast<const float*>(logits_buf_) +
                           (size_t)(lm_M - 1) * cfg_.unpadded_vocab_size;
        l0_.d2h(logits_out, src, (size_t)cfg_.unpadded_vocab_size * sizeof(float));
    }
    l0_.sync();
    if (profile) {
        std::string tag = "inkling2 M=" + std::to_string(M) + " pos=" + std::to_string(pos);
        l0_.ts_dump(tag.c_str(), std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count());
    }
}

void Inkling2Engine::prefill_slot(int slot, const int* tok_ids, const int* positions, int M,
                                  int* next_toks_out, bool all_logits, float* logits_out) {
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("Inkling2Engine::prefill_slot slot out of range");
    }
    if (slot == 0) {
        forward_batch(tok_ids, positions, M, next_toks_out, all_logits, logits_out, false, false);
        return;
    }
    invalidate_m1_sample_cache();
    if (M <= 0 || M > max_m_) {
        throw std::runtime_error("Inkling2Engine::prefill_slot invalid M=" + std::to_string(M));
    }
    int pos = positions[0];
    if (pos < 0 || pos + M > max_seq_) {
        throw std::runtime_error("Inkling2Engine::prefill_slot pos out of range");
    }
    for (int i = 0; i < M; ++i) {
        if (positions[i] != pos + i) {
            throw std::runtime_error("Inkling2Engine::prefill_slot requires contiguous positions");
        }
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Inkling2Engine::prefill_slot invalid token id");
        }
    }
    l0_.h2d(tok_ids_dev_, tok_ids, (size_t)M * sizeof(int));
    l0_.h2d(pos_dev_, &pos, sizeof(int));
    encode_forward(M, all_logits, false, slot);
    // The output copies append to the same in-order immediate list: one final sync covers the forward and both
    // D2H copies (the earlier sync before the copies only added a host round-trip).
    int lm_M = all_logits ? M : 1;
    if (next_toks_out) {
        l0_.d2h(next_toks_out, out_tok_dev_, (size_t)lm_M * sizeof(int));
    }
    if (logits_out) {
        const float* src = static_cast<const float*>(logits_buf_) +
                           (size_t)(lm_M - 1) * cfg_.unpadded_vocab_size;
        l0_.d2h(logits_out, src, (size_t)cfg_.unpadded_vocab_size * sizeof(float));
    }
    l0_.sync();
}

void Inkling2Engine::decode_slots(int num_active, const int* slot_ids, const int* tok_ids,
                                  const int* positions, int* next_toks_out, float* logits_out) {
    if (num_active < 1 || num_active > 32 || num_active > num_slots_) {
        throw std::runtime_error("Inkling2Engine::decode_slots num_active out of range");
    }
    for (int i = 0; i < num_active; ++i) {
        if (slot_ids[i] < 0 || slot_ids[i] >= num_slots_) {
            throw std::runtime_error("Inkling2Engine::decode_slots invalid slot_id");
        }
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Inkling2Engine::decode_slots invalid token id");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("Inkling2Engine::decode_slots pos out of range");
        }
    }

    if (num_active == 1 && slot_ids[0] == 0) {
        forward_batch(tok_ids, positions, 1, next_toks_out, false, logits_out, false, false);
        return;
    }
    invalidate_m1_sample_cache();

    if (use_graph_replay_) {
        // Slot assignment is data (slot_ids_dev_), so one recorded command list per num_active
        // replays any slot set — canonical or not.
        auto it = slot_graphs_.find(num_active);
        if (it == slot_graphs_.end()) {
            ze_command_list_handle_t cl = l0_.begin_record();
            l0_.h2d(tok_ids_dev_,   h_slot_toks_, (size_t)num_active * sizeof(int));
            l0_.h2d(slot_pos_dev_,  h_slot_pos_,  (size_t)num_active * sizeof(int));
            l0_.h2d(slot_ids_dev_,  h_slot_ids_,  (size_t)num_active * sizeof(int));
            encode_slots_forward(num_active);
            l0_.d2h(h_slot_out_,   out_tok_dev_, (size_t)num_active * sizeof(int));
            l0_.end_record(cl);
            it = slot_graphs_.emplace(num_active, cl).first;
        }
        for (int i = 0; i < num_active; ++i) {
            h_slot_toks_[i] = tok_ids[i];
            h_slot_pos_[i]  = positions[i];
            h_slot_ids_[i]  = slot_ids[i];
        }
        l0_.execute_recorded(it->second);
        if (next_toks_out) {
            for (int i = 0; i < num_active; ++i) next_toks_out[i] = h_slot_out_[i];
        }
        if (logits_out) {
            l0_.d2h(logits_out, logits_buf_, (size_t)num_active * (size_t)cfg_.unpadded_vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }

    l0_.h2d(tok_ids_dev_,   tok_ids,   (size_t)num_active * sizeof(int));
    l0_.h2d(slot_pos_dev_,  positions, (size_t)num_active * sizeof(int));
    l0_.h2d(slot_ids_dev_,  slot_ids,  (size_t)num_active * sizeof(int));
    encode_slots_forward(num_active);
    if (next_toks_out) {
        l0_.d2h(next_toks_out, out_tok_dev_, (size_t)num_active * sizeof(int));
    }
    if (logits_out) {
        l0_.d2h(logits_out, logits_buf_, (size_t)num_active * (size_t)cfg_.unpadded_vocab_size * sizeof(float));
    }
    l0_.sync();
}

void Inkling2Engine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > 32 || K < 1 || K > 64) {
        throw std::runtime_error("Inkling2 read_topk_logits invalid rows/K");
    }
    const int V = cfg_.unpadded_vocab_size;
    if (V > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-K supports vocab_size <= 393216 (got " + std::to_string(V) + ")");
    }
    if (rows == 1 && m1_topk_ready_) {
        m1_topk_consumed_ = true;
        std::memcpy(out_val, h_topk_val_, (size_t)K * sizeof(float));
        std::memcpy(out_idx, h_topk_idx_, (size_t)K * sizeof(int));
        return;
    }
    if (rows == 1 && use_graph_replay_) {
        m1_sample_hint_ = 1;
    }
    const int num_wg = 128;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)rows, 1u, 256u, 1u, 1u,
               logits_buf_, d_topk_part_val_, d_topk_part_idx_, V, K, num_wg);
    l0_.launch(k_topk_s2_, 1u, (uint32_t)rows, 1u, 256u, 1u, 1u,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               num_wg * K, K, V);
    l0_.d2h(out_val, d_topk_val_, (size_t)rows * (size_t)K * sizeof(float));
    l0_.d2h(out_idx, d_topk_idx_, (size_t)rows * (size_t)K * sizeof(int));
    l0_.sync();
}

void Inkling2Engine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    const int V = cfg_.unpadded_vocab_size;
    if (V > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-64 supports vocab_size <= 393216 (got " + std::to_string(V) + ")");
    }
    constexpr int K = GpuTop64Mass::K;
    if (m1_mass_ready_ && m1_mass_ready_temp_ == temperature) {
        m1_topk_consumed_ = true;
        std::memcpy(out.val, h_topk_val_, K * sizeof(float));
        std::memcpy(out.idx, h_topk_idx_, K * sizeof(int));
        out.mass        = h_mass_[0];
        out.row_has_nan = h_mass_[1] != 0.0f;
        return;
    }
    if (use_graph_replay_ && temperature > 0.0f) {
        m1_sample_hint_ = 2;
        m1_mass_hint_temp_ = temperature;
    }
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    const bool reuse_topk = m1_topk_ready_;
    if (!reuse_topk) {
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
                   logits_buf_, d_topk_part_val_, d_topk_part_idx_, V, K, num_wg);
        l0_.launch(k_topk_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
                   d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
                   num_wg * K, K, V);
    } else {
        m1_topk_consumed_ = true;
    }
    l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
               logits_buf_, d_topk_val_, d_mass_part_, V, temperature);
    l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
               d_mass_part_, d_mass_, num_wg);
    if (!reuse_topk) {
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)K * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)K * sizeof(int));
    }
    l0_.d2h(h_mass_, d_mass_, 2 * sizeof(float));
    l0_.sync();
    std::memcpy(out.val, h_topk_val_, K * sizeof(float));
    std::memcpy(out.idx, h_topk_idx_, K * sizeof(int));
    out.mass        = h_mass_[0];
    out.row_has_nan = h_mass_[1] != 0.0f;
}

void Inkling2Engine::capture_slot_prefix(int slot, int n_tokens, Ink2SlotPrefix& out) {
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("Inkling2Engine::capture_slot_prefix slot out of range");
    }
    if (n_tokens < 0 || n_tokens > max_seq_) {
        throw std::runtime_error("Inkling2Engine::capture_slot_prefix n_tokens out of range");
    }
    const int D = cfg_.hidden_size;
    l0_.sync();   // drain every in-flight write before snapshotting device state
    out.n_tokens = n_tokens;
    const size_t nvis = visits_by_slot_[(size_t)slot].size();
    out.visits.assign(nvis, Ink2VisitPrefixBlob{});
    out.rings.assign(nvis, Ink2VisitRingBlob{});
    constexpr size_t kPosBytes = (size_t)128 * 2;   // one position in one KV head, BF16
    for (size_t vi = 0; vi < nvis; ++vi) {
        const auto& v = visits_by_slot_[(size_t)slot][vi];
        // Local attention only reads the sliding window. The device cache is head-major
        // [8, kv_cap, 128] with local positions stored modulo kv_cap, so snapshots are packed
        // as [head][position-order row][128] and copied in contiguous per-head ring segments.
        const int rows = v.is_local
            ? std::min(n_tokens, std::min(v.kv_cap, cfg_.sliding_window))
            : n_tokens;
        const int w0 = n_tokens - rows;
        auto& blob = out.visits[vi];
        blob.is_local = v.is_local;
        blob.rows = rows;
        const size_t head_bytes = (size_t)rows * kPosBytes;
        blob.k.resize((size_t)8 * head_bytes);
        blob.v.resize((size_t)8 * head_bytes);
        if (rows > 0) {
            const int start = v.is_local ? (w0 % v.kv_cap) : w0;
            const int first = v.is_local ? std::min(rows, v.kv_cap - start) : rows;
            for (int h = 0; h < 8; ++h) {
                const size_t head_off = (size_t)h * (size_t)v.kv_cap * kPosBytes;
                uint8_t* dk = blob.k.data() + (size_t)h * head_bytes;
                uint8_t* dv = blob.v.data() + (size_t)h * head_bytes;
                const uint8_t* sk = static_cast<const uint8_t*>(v.k_cache) + head_off;
                const uint8_t* sv = static_cast<const uint8_t*>(v.v_cache) + head_off;
                l0_.d2h(dk, sk + (size_t)start * kPosBytes, (size_t)first * kPosBytes);
                l0_.d2h(dv, sv + (size_t)start * kPosBytes, (size_t)first * kPosBytes);
                if (first < rows) {
                    const size_t tail = (size_t)(rows - first) * kPosBytes;
                    l0_.d2h(dk + (size_t)first * kPosBytes, sk, tail);
                    l0_.d2h(dv + (size_t)first * kPosBytes, sv, tail);
                }
            }
        }
        auto& r = out.rings[vi];
        r.k_ring.resize((size_t)16 * 1024 * 2);
        r.v_ring.resize((size_t)16 * 1024 * 2);
        r.attn_ring.resize((size_t)16 * (size_t)D * 2);
        r.mlp_ring.resize((size_t)16 * (size_t)D * 2);
        l0_.d2h(r.k_ring.data(), v.k_ring, r.k_ring.size());
        l0_.d2h(r.v_ring.data(), v.v_ring, r.v_ring.size());
        l0_.d2h(r.attn_ring.data(), v.attn_ring, r.attn_ring.size());
        l0_.d2h(r.mlp_ring.data(), v.mlp_ring, r.mlp_ring.size());
    }
    l0_.sync();   // one sync covers the whole snapshot (host buffers safe to use afterwards)
}

void Inkling2Engine::restore_slot_prefix(int slot, const Ink2SlotPrefix& snap) {
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("Inkling2Engine::restore_slot_prefix slot out of range");
    }
    if (snap.n_tokens < 0 || snap.n_tokens > max_seq_) {
        throw std::runtime_error("Inkling2Engine::restore_slot_prefix n_tokens out of range");
    }
    if (snap.visits.size() != visits_by_slot_[(size_t)slot].size() ||
        snap.rings.size() != visits_by_slot_[(size_t)slot].size()) {
        throw std::runtime_error("Fail-closed Inkling-2 prefix snapshot visit count mismatch");
    }
    const int D = cfg_.hidden_size;
    invalidate_m1_sample_cache();
    reset_slot(slot);   // zero the short-conv rings; caches are written before ever read
    constexpr size_t kPosBytes = (size_t)128 * 2;
    for (size_t vi = 0; vi < snap.visits.size(); ++vi) {
        const auto& v = visits_by_slot_[(size_t)slot][vi];
        const auto& blob = snap.visits[vi];
        const int expected_rows = v.is_local
            ? std::min(snap.n_tokens, std::min(v.kv_cap, cfg_.sliding_window))
            : snap.n_tokens;
        const int w0 = snap.n_tokens - expected_rows;
        const size_t head_bytes = (size_t)expected_rows * kPosBytes;
        if (blob.is_local != v.is_local || blob.rows != expected_rows ||
            blob.k.size() != (size_t)8 * head_bytes ||
            blob.v.size() != (size_t)8 * head_bytes) {
            throw std::runtime_error("Fail-closed Inkling-2 prefix snapshot size mismatch");
        }
        if (blob.rows > 0) {
            const int start = v.is_local ? (w0 % v.kv_cap) : w0;
            const int first = v.is_local ? std::min(blob.rows, v.kv_cap - start) : blob.rows;
            for (int h = 0; h < 8; ++h) {
                const size_t head_off = (size_t)h * (size_t)v.kv_cap * kPosBytes;
                const uint8_t* sk = blob.k.data() + (size_t)h * head_bytes;
                const uint8_t* sv = blob.v.data() + (size_t)h * head_bytes;
                uint8_t* dk = static_cast<uint8_t*>(v.k_cache) + head_off;
                uint8_t* dv = static_cast<uint8_t*>(v.v_cache) + head_off;
                l0_.h2d(dk + (size_t)start * kPosBytes, sk, (size_t)first * kPosBytes);
                l0_.h2d(dv + (size_t)start * kPosBytes, sv, (size_t)first * kPosBytes);
                if (first < blob.rows) {
                    const size_t tail = (size_t)(blob.rows - first) * kPosBytes;
                    l0_.h2d(dk, sk + (size_t)first * kPosBytes, tail);
                    l0_.h2d(dv, sv + (size_t)first * kPosBytes, tail);
                }
            }
        }
        const auto& r = snap.rings[vi];
        if (r.k_ring.size() != (size_t)16 * 1024 * 2 || r.v_ring.size() != (size_t)16 * 1024 * 2 ||
            r.attn_ring.size() != (size_t)16 * (size_t)D * 2 || r.mlp_ring.size() != (size_t)16 * (size_t)D * 2) {
            throw std::runtime_error("Fail-closed Inkling-2 prefix snapshot ring size mismatch");
        }
        l0_.h2d(v.k_ring, r.k_ring.data(), r.k_ring.size());  // h2d-batch-synced
        l0_.h2d(v.v_ring, r.v_ring.data(), r.v_ring.size());  // h2d-batch-synced
        l0_.h2d(v.attn_ring, r.attn_ring.data(), r.attn_ring.size());  // h2d-batch-synced
        l0_.h2d(v.mlp_ring, r.mlp_ring.data(), r.mlp_ring.size());  // h2d-batch-synced
    }
    l0_.sync();   // snapshot host buffers stay alive until this final sync (h2d-batch-synced)

}

} // namespace xe2
