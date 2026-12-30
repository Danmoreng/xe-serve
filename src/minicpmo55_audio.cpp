// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_audio.hpp"
#include "host_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace xe2 {

namespace {

inline float mcpo_aud_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float gelu_exact_f32(float x) noexcept {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
}

void read_tensor_as_f32(const SafetensorsStore& st, const std::string& name, std::vector<float>& dst) {
    const TensorView& tv = st.get(name);
    if (tv.dtype == "F32") {
        dst.resize(tv.nbytes / sizeof(float));
        st.read_tensor(tv, dst.data());
    } else if (tv.dtype == "BF16") {
        std::vector<uint16_t> tmp(tv.nbytes / sizeof(uint16_t));
        st.read_tensor(tv, tmp.data());
        dst.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) dst[i] = mcpo_aud_bf16_to_f32(tmp[i]);
    } else {
        throw std::runtime_error("MiniCPMO55AudioEncoder: unsupported dtype " + tv.dtype + " for " + name);
    }
}

} // namespace

void* MiniCPMO55AudioEncoder::alloc_dev(size_t bytes) {
    void* p = l0_.alloc_device(bytes);
    dev_allocs_.push_back({p, bytes});
    vram_bytes_ += bytes;
    return p;
}

void* MiniCPMO55AudioEncoder::upload_bf16(const SafetensorsStore& st, const std::string& name) {
    const TensorView& tv = st.get(name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("MiniCPMO55AudioEncoder: expected BF16 for " + name);
    }
    void* d = alloc_dev(tv.nbytes);
    st.h2d_from_tensor(l0_, tv, d);
    return d;
}

MiniCPMO55AudioEncoder::MiniCPMO55AudioEncoder(L0Runtime& l0,
                                               const MiniCPMO55Config& cfg,
                                               const SafetensorsStore& st,
                                               const MiniCPMO55Manifest& /*manifest*/,
                                               ze_module_handle_t mod_vis,
                                               ze_module_handle_t mod_mcpo,
                                               ze_module_handle_t mod_ops)
    : l0_(l0), cfg_(cfg) {
    k_gemm_      = l0_.get_kernel(mod_vis,  "vis_gemm_bf16_bias");
    k_gemm_2d_   = l0_.get_kernel(mod_vis,  "vis_gemm_bf16_bias_2d");
    k_layernorm_ = l0_.get_kernel(mod_mcpo, "mcpo_layernorm_bf16");
    k_kv_store_  = l0_.get_kernel(mod_mcpo, "mcpo_kv_store_d64_bf16");
    k_sdpa_d64_  = l0_.get_kernel(mod_mcpo, "mcpo_sdpa_bf16_d64");
    k_res_add_   = l0_.get_kernel(mod_ops,  "residual_add_bf16");

    read_tensor_as_f32(st, "apm.conv1.weight", conv1_w_);
    read_tensor_as_f32(st, "apm.conv1.bias", conv1_b_);
    read_tensor_as_f32(st, "apm.conv2.weight", conv2_w_);
    read_tensor_as_f32(st, "apm.conv2.bias", conv2_b_);

    {
        const TensorView& ep = st.get("apm.embed_positions.weight");
        embed_pos_bf16_.resize(ep.nbytes / sizeof(uint16_t));
        st.read_tensor(ep, embed_pos_bf16_.data());
    }

    const int D = cfg_.audio.d_model; // 1024
    const int max_pos = cfg_.audio.max_source_positions; // 1500
    const int n_layers = cfg_.audio.encoder_layers; // 24
    layers_.resize(static_cast<size_t>(n_layers));

    std::vector<uint16_t> zero_bias(static_cast<size_t>(D), 0);
    for (int i = 0; i < n_layers; ++i) {
        const std::string p = "apm.layers." + std::to_string(i) + ".";
        auto& lw = layers_[static_cast<size_t>(i)];
        lw.ln1_w = upload_bf16(st, p + "self_attn_layer_norm.weight");
        lw.ln1_b = upload_bf16(st, p + "self_attn_layer_norm.bias");

        const TensorView& qw = st.get(p + "self_attn.q_proj.weight");
        const TensorView& kw = st.get(p + "self_attn.k_proj.weight");
        const TensorView& vw = st.get(p + "self_attn.v_proj.weight");
        lw.qkv_w = alloc_dev(qw.nbytes + kw.nbytes + vw.nbytes);
        auto* bw = static_cast<uint8_t*>(lw.qkv_w);
        st.h2d_from_tensor(l0_, qw, bw);
        st.h2d_from_tensor(l0_, kw, bw + qw.nbytes);
        st.h2d_from_tensor(l0_, vw, bw + qw.nbytes + kw.nbytes);

        const TensorView& qb = st.get(p + "self_attn.q_proj.bias");
        const TensorView& vb = st.get(p + "self_attn.v_proj.bias");
        const size_t b_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
        lw.qkv_b = alloc_dev(3u * b_bytes);
        auto* bb = static_cast<uint8_t*>(lw.qkv_b);
        st.h2d_from_tensor(l0_, qb, bb);
        {
            L0Runtime::DmaUnwindGuard guard(l0_);
            l0_.h2d(bb + b_bytes, zero_bias.data(), b_bytes);
            l0_.sync();
        }
        st.h2d_from_tensor(l0_, vb, bb + 2u * b_bytes);

        lw.out_w = upload_bf16(st, p + "self_attn.out_proj.weight");
        lw.out_b = upload_bf16(st, p + "self_attn.out_proj.bias");
        lw.ln2_w = upload_bf16(st, p + "final_layer_norm.weight");
        lw.ln2_b = upload_bf16(st, p + "final_layer_norm.bias");
        lw.fc1_w = upload_bf16(st, p + "fc1.weight");
        lw.fc1_b = upload_bf16(st, p + "fc1.bias");
        lw.fc2_w = upload_bf16(st, p + "fc2.weight");
        lw.fc2_b = upload_bf16(st, p + "fc2.bias");

        const size_t kv_bytes = static_cast<size_t>(max_pos) * static_cast<size_t>(D) * sizeof(uint16_t);
        lw.k_cache = alloc_dev(kv_bytes);
        lw.v_cache = alloc_dev(kv_bytes);
    }

    d_final_ln_w_ = upload_bf16(st, "apm.layer_norm.weight");
    d_final_ln_b_ = upload_bf16(st, "apm.layer_norm.bias");
    d_proj1_w_    = upload_bf16(st, "audio_projection_layer.linear1.weight");
    d_proj1_b_    = upload_bf16(st, "audio_projection_layer.linear1.bias");
    d_proj2_w_    = upload_bf16(st, "audio_projection_layer.linear2.weight");
    d_proj2_b_    = upload_bf16(st, "audio_projection_layer.linear2.bias");

    const int F = cfg_.audio.encoder_ffn_dim; // 4096
    const int H_llm = cfg_.hidden_size;       // 2048
    d_hidden_   = alloc_dev(static_cast<size_t>(max_pos) * D * sizeof(uint16_t));
    d_norm_     = alloc_dev(static_cast<size_t>(max_pos) * D * sizeof(uint16_t));
    d_qkv_      = alloc_dev(static_cast<size_t>(max_pos) * 3u * D * sizeof(uint16_t));
    d_q_        = alloc_dev(static_cast<size_t>(max_pos) * D * sizeof(uint16_t));
    d_attn_out_ = alloc_dev(static_cast<size_t>(max_pos) * D * sizeof(uint16_t));
    d_ffn_      = alloc_dev(static_cast<size_t>(max_pos) * F * sizeof(uint16_t));
    d_proj_mid_ = alloc_dev(static_cast<size_t>(max_pos) * H_llm * sizeof(uint16_t));
    d_proj_out_ = alloc_dev(static_cast<size_t>(max_pos) * H_llm * sizeof(uint16_t));
}

MiniCPMO55AudioEncoder::~MiniCPMO55AudioEncoder() {
    for (auto it = dev_allocs_.rbegin(); it != dev_allocs_.rend(); ++it) {
        l0_.free_device(it->first, it->second);
    }
}

void MiniCPMO55AudioEncoder::reset_stream() {
    mel_.reset();
    cached_pos_ = 0;
}

void MiniCPMO55AudioEncoder::launch_gemm(void* A, void* W, void* bias, void* Y,
                                         int M, int N, int K, int epilogue) {
    if (M >= 32 && (K & 15) == 0) {
        l0_.launch(k_gemm_2d_,
                   static_cast<uint32_t>((N + 127) / 128),
                   static_cast<uint32_t>((M + 127) / 128), 1u,
                   128u, 1u, 1u,
                   A, W, bias, Y, M, N, K, epilogue);
    } else {
        l0_.launch(k_gemm_,
                   static_cast<uint32_t>((N + 63) / 64),
                   static_cast<uint32_t>((M + 63) / 64), 1u,
                   128u, 1u, 1u,
                   A, W, bias, Y, M, N, K, epilogue);
    }
}

MiniCPMO55EncodedAudio MiniCPMO55AudioEncoder::encode_pcm_chunk(const float* pcm_16k, size_t count) {
    const auto chunk = mel_.push_pcm(pcm_16k, static_cast<int>(count));
    if (chunk.num_mel_frames == 0) {
        MiniCPMO55EncodedAudio empty;
        empty.whisper_cache_reset = chunk.whisper_cache_reset;
        if (chunk.whisper_cache_reset) {
            cached_pos_ = 0;
        }
        return empty;
    }
    return encode_mel_frames(chunk.mel_80xT.data(),
                             chunk.num_mel_frames,
                             chunk.whisper_cache_reset,
                             chunk.left_trim_cnn,
                             chunk.right_trim_cnn);
}

MiniCPMO55EncodedAudio MiniCPMO55AudioEncoder::encode_mel_frames(const float* mel_80xT,
                                                                 int mel_frames,
                                                                 bool reset_before,
                                                                 int left_trim_cnn,
                                                                 int right_trim_cnn) {
    MiniCPMO55EncodedAudio out;
    if (!mel_80xT || mel_frames <= 0) {
        if (reset_before) {
            cached_pos_ = 0;
            out.whisper_cache_reset = true;
        }
        return out;
    }
    const int D = cfg_.audio.d_model; // 1024
    const int F = cfg_.audio.encoder_ffn_dim; // 4096
    const int heads = cfg_.audio.encoder_attention_heads; // 16
    const int max_pos = cfg_.audio.max_source_positions;  // 1500
    const int mel_bins = cfg_.audio.num_mel_bins;         // 80
    const int step = std::max(1, cfg_.audio.pool_step);   // 5

    const auto plan = plan_minicpmo55_whisper_chunk(
        cached_pos_, mel_frames, left_trim_cnn, right_trim_cnn, reset_before, max_pos, step);
    if (plan.whisper_cache_reset) {
        cached_pos_ = 0;
        out.whisper_cache_reset = true;
    }
    const int T2_valid = plan.valid_cnn_frames;
    if (T2_valid <= 0) {
        return out;
    }

    // 1. Whisper Conv1d(80 -> 1024, k=3, pad=1, stride=1) + GELU over all mel_frames
    // (including boundary redundancy frames so Conv2's receptive field matches OpenBMB).
    std::vector<float> c1(static_cast<size_t>(mel_frames) * D, 0.0f);
    for (int t = 0; t < mel_frames; ++t) {
        for (int o = 0; o < D; ++o) {
            float acc = conv1_b_[static_cast<size_t>(o)];
            const float* w_o = conv1_w_.data() + static_cast<size_t>(o) * static_cast<size_t>(mel_bins) * 3u;
            for (int k = 0; k < 3; ++k) {
                const int it = t + k - 1;
                if (it < 0 || it >= mel_frames) continue;
                for (int m = 0; m < mel_bins; ++m) {
                    acc += w_o[static_cast<size_t>(m) * 3u + static_cast<size_t>(k)] *
                           mel_80xT[static_cast<size_t>(m) * static_cast<size_t>(mel_frames) + static_cast<size_t>(it)];
                }
            }
            c1[static_cast<size_t>(t) * D + static_cast<size_t>(o)] = gelu_exact_f32(acc);
        }
    }

    // 2. Whisper Conv1d(1024 -> 1024, k=3, pad=1, stride=2) + GELU, trimmed post-Conv2 to
    // [left_trim_cnn .. pre_trim_cnn - right_trim_cnn), then add positional embeddings at [cached_pos_ .. +T2_valid).
    std::vector<uint16_t> h0_bf16(static_cast<size_t>(T2_valid) * D, 0);
    for (int t_out = 0; t_out < T2_valid; ++t_out) {
        const int t2_pre = left_trim_cnn + t_out;
        const int t_center = t2_pre * 2;
        const int pos_idx = cached_pos_ + t_out;
        const uint16_t* pos_row = embed_pos_bf16_.data() + static_cast<size_t>(pos_idx) * D;
        for (int o = 0; o < D; ++o) {
            float acc = conv2_b_[static_cast<size_t>(o)];
            const float* w_o = conv2_w_.data() + static_cast<size_t>(o) * static_cast<size_t>(D) * 3u;
            for (int k = 0; k < 3; ++k) {
                const int it = t_center + k - 1;
                if (it < 0 || it >= mel_frames) continue;
                const float* c1_row = c1.data() + static_cast<size_t>(it) * D;
                for (int ic = 0; ic < D; ++ic) {
                    acc += w_o[static_cast<size_t>(ic) * 3u + static_cast<size_t>(k)] * c1_row[ic];
                }
            }
            const float v = gelu_exact_f32(acc) + mcpo_aud_bf16_to_f32(pos_row[o]);
            h0_bf16[static_cast<size_t>(t_out) * D + static_cast<size_t>(o)] = f32_to_bf16_rn(v);
        }
    }

    const int kv_start = plan.kv_start;
    const int kv_total = plan.kv_total;
    const int H_llm = cfg_.hidden_size; // 2048
    std::vector<uint16_t> proj_out(static_cast<size_t>(T2_valid) * H_llm);

    {
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(d_hidden_, h0_bf16.data(), h0_bf16.size() * sizeof(uint16_t));
        l0_.sync();

        constexpr float kLnEps = 1e-5f;
        for (int i = 0; i < cfg_.audio.encoder_layers; ++i) {
            const auto& lw = layers_[static_cast<size_t>(i)];
            l0_.launch(k_layernorm_, static_cast<uint32_t>(T2_valid), 1u, 1u, 256u, 1u, 1u,
                       d_hidden_, lw.ln1_w, lw.ln1_b, d_norm_, T2_valid, D, kLnEps);
            launch_gemm(d_norm_, lw.qkv_w, lw.qkv_b, d_qkv_, T2_valid, 3 * D, D, 0);
            l0_.launch(k_kv_store_, static_cast<uint32_t>(heads), static_cast<uint32_t>(T2_valid), 1u,
                       64u, 1u, 1u,
                       d_qkv_, d_q_, lw.k_cache, lw.v_cache, T2_valid, kv_start, heads);
            l0_.launch(k_sdpa_d64_, static_cast<uint32_t>(heads), static_cast<uint32_t>(T2_valid), 1u,
                       16u, 1u, 1u,
                       d_q_, lw.k_cache, lw.v_cache, d_attn_out_, T2_valid, kv_start, kv_total, heads, 0);
            launch_gemm(d_attn_out_, lw.out_w, lw.out_b, d_hidden_, T2_valid, D, D, 3);

            l0_.launch(k_layernorm_, static_cast<uint32_t>(T2_valid), 1u, 1u, 256u, 1u, 1u,
                       d_hidden_, lw.ln2_w, lw.ln2_b, d_norm_, T2_valid, D, kLnEps);
            launch_gemm(d_norm_, lw.fc1_w, lw.fc1_b, d_ffn_, T2_valid, F, D, 2); // exact GELU
            launch_gemm(d_ffn_, lw.fc2_w, lw.fc2_b, d_hidden_, T2_valid, D, F, 3);
        }

        // Final LayerNorm + audio_projection_layer (linear1 -> ReLU -> linear2)
        l0_.launch(k_layernorm_, static_cast<uint32_t>(T2_valid), 1u, 1u, 256u, 1u, 1u,
                   d_hidden_, d_final_ln_w_, d_final_ln_b_, d_norm_, T2_valid, D, kLnEps);
        launch_gemm(d_norm_, d_proj1_w_, d_proj1_b_, d_proj_mid_, T2_valid, H_llm, D, 0);
        std::vector<uint16_t> mid_h(static_cast<size_t>(T2_valid) * H_llm);
        l0_.d2h(mid_h.data(), d_proj_mid_, mid_h.size() * sizeof(uint16_t));
        l0_.sync();
        for (uint16_t& v : mid_h) {
            if (v & 0x8000u) v = 0; // BF16 negative -> 0 (exact ReLU)
        }
        l0_.h2d(d_proj_mid_, mid_h.data(), mid_h.size() * sizeof(uint16_t));
        launch_gemm(d_proj_mid_, d_proj2_w_, d_proj2_b_, d_proj_out_, T2_valid, H_llm, H_llm, 0);
        l0_.d2h(proj_out.data(), d_proj_out_, proj_out.size() * sizeof(uint16_t));
        l0_.sync();
    }

    cached_pos_ = kv_total;

    // 3. AvgPool1d(audio_pool_step = 5, stride = 5, ceil_mode = false) -> floor(T2_valid / 5) rows.
    const int n_tok = plan.num_audio_tokens;
    out.whisper_frames = T2_valid;
    out.num_tokens = n_tok;
    out.embeds_bf16.resize(static_cast<size_t>(n_tok) * H_llm);
    const float inv = 1.0f / static_cast<float>(step);
    for (int p = 0; p < n_tok; ++p) {
        const int f0 = p * step;
        const int f1 = f0 + step;
        uint16_t* dst = out.embeds_bf16.data() + static_cast<size_t>(p) * H_llm;
        for (int d = 0; d < H_llm; ++d) {
            float s = 0.0f;
            for (int f = f0; f < f1; ++f) {
                s += mcpo_aud_bf16_to_f32(proj_out[static_cast<size_t>(f) * H_llm + static_cast<size_t>(d)]);
            }
            dst[d] = f32_to_bf16_rn(s * inv);
        }
    }
    return out;
}

} // namespace xe2
