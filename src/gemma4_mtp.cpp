// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "gemma4_mtp.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace xe2 {
namespace {

constexpr int hidden = 256;
constexpr int backbone = 2560;
constexpr int intermediate = 2048;
constexpr int query_heads = 4;
constexpr int vocab = 262144;
constexpr int n_centroids = 2048;
constexpr int top_centroids = 32;
constexpr int cluster_size = vocab / n_centroids;
constexpr int centroid_wg = n_centroids / 256;
constexpr int vocab_wg = top_centroids * cluster_size / 8;

TensorView expect_weight(const SafetensorsStore& store, const std::string& name,
                         const std::vector<int64_t>& shape, const char* dtype = "BF16") {
    const auto& tensor = store.get(name);
    if (tensor.dtype != dtype || tensor.shape != shape) {
        throw std::runtime_error("Gemma-4 E4B MTP: unexpected dtype or shape for " + name);
    }
    return tensor;
}

} // namespace

Gemma4MtpDrafter::Gemma4MtpDrafter(Gemma4Engine& target, const std::string& model_dir)
    : target_(target), l0_(target.l0_) {
    const auto& cfg = target_.cfg_;
    if (cfg.enable_moe) {
        load_26b(model_dir);
        return;
    }
    if (cfg.per_layer_input != hidden || cfg.hidden_size != backbone || cfg.vocab_size != vocab ||
        cfg.sliding_window != 512 || target_.kv_dtype_ != KvDtype::BF16) {
        throw std::runtime_error("--mtp-model requires the XeBit4 Gemma-4 E4B target with BF16 KV");
    }

    std::ifstream config_file(model_dir + "/config.json");
    if (!config_file) throw std::runtime_error("Gemma-4 E4B MTP: assistant config.json not found");
    const std::string config_text{std::istreambuf_iterator<char>(config_file), std::istreambuf_iterator<char>()};
    const auto config = JsonParser::parse(config_text);
    if (config.at("model_type").as_str() != "gemma4_assistant" ||
        config.at("backbone_hidden_size").as_int() != backbone ||
        config.at("num_centroids").as_int() != n_centroids ||
        config.at("centroid_intermediate_top_k").as_int() != top_centroids ||
        !config.at("use_ordered_embeddings").as_bool()) {
        throw std::runtime_error("Gemma-4 E4B MTP: unsupported assistant config");
    }
    const auto& text = config.at("text_config");
    if (text.at("vocab_size").as_int() != vocab || text.at("hidden_size").as_int() != hidden ||
        text.at("intermediate_size").as_int() != intermediate || text.at("num_attention_heads").as_int() != query_heads ||
        text.at("num_hidden_layers").as_int() != (int)layers_.size() ||
        text.at("num_kv_shared_layers").as_int() != (int)layers_.size() ||
        text.at("head_dim").as_int() != cfg.head_dim_sliding ||
        text.at("global_head_dim").as_int() != cfg.head_dim_full ||
        text.at("num_key_value_heads").as_int() != cfg.num_kv_heads_sliding ||
        text.at("sliding_window").as_int() != cfg.sliding_window ||
        text.at("hidden_activation").as_str() != "gelu_pytorch_tanh") {
        throw std::runtime_error("Gemma-4 E4B MTP: unsupported assistant text geometry");
    }
    eps_ = (float)text.at("rms_norm_eps").as_double();
    const auto& types = text.at("layer_types").arr;
    if (types.size() != layers_.size() || !std::isfinite(eps_) || eps_ <= 0.0f) {
        throw std::runtime_error("Gemma-4 E4B MTP: invalid assistant layer types or RMS epsilon");
    }
    const Gemma4LayerWeights* owners[2]{};
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (cfg.kv_source[l] == l) owners[cfg.is_sliding[l] ? 1 : 0] = &target_.layers_[l];
    }
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto type = types[i].as_str();
        if (type != "sliding_attention" && type != "full_attention") {
            throw std::runtime_error("Gemma-4 E4B MTP: unsupported assistant attention type " + type);
        }
        layers_[i].owner = owners[type == "sliding_attention" ? 1 : 0];
        if (!layers_[i].owner) throw std::runtime_error("Gemma-4 E4B MTP: missing target KV cache");
    }
    k_centroids_ = l0_.get_kernel(target_.mod_ops_, "gemma4_mtp_centroids");
    k_ordered_argmax_ = l0_.get_kernel(target_.mod_ops_, "gemma4_mtp_ordered_argmax");

    SafetensorsStore store;
    store.open_dir(model_dir);
    auto upload = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const auto& tensor = expect_weight(store, name, shape);
        void* device = l0_.alloc_device(tensor.nbytes, 64);
        l0_.h2d(device, tensor.data, tensor.nbytes);
        return device;
    };
    pre_projection_ = upload("pre_projection.weight", {hidden, 2 * backbone});
    post_projection_ = upload("post_projection.weight", {backbone, hidden});
    final_norm_ = upload("model.norm.weight", {hidden});
    centroids_ = upload("masked_embedding.centroids.weight", {n_centroids, hidden});
    embedding_ = upload("model.embed_tokens.weight", {vocab, hidden});
    const auto& order = expect_weight(store, "masked_embedding.token_ordering", {vocab}, "I64");
    std::vector<int> token_order(vocab);
    std::vector<bool> seen(vocab);
    for (int i = 0; i < vocab; ++i) {
        int64_t token;
        std::memcpy(&token, order.data + (size_t)i * sizeof(token), sizeof(token));
        if (token < 0 || token >= vocab || seen[token]) {
            throw std::runtime_error("Gemma-4 E4B MTP: token ordering must be a vocabulary permutation");
        }
        seen[token] = true;
        token_order[i] = (int)token;
    }
    ordering_ = l0_.alloc_device(vocab * sizeof(int), 64);
    l0_.h2d(ordering_, token_order.data(), vocab * sizeof(int));
    l0_.sync();

    for (size_t i = 0; i < layers_.size(); ++i) {
        auto& layer = layers_[i];
        const int dim = layer.owner->head_dim;
        const std::string prefix = "model.layers." + std::to_string(i);
        layer.input_norm = upload(prefix + ".input_layernorm.weight", {hidden});
        layer.q_proj = upload(prefix + ".self_attn.q_proj.weight", {query_heads * dim, hidden});
        layer.q_norm = upload(prefix + ".self_attn.q_norm.weight", {dim});
        layer.o_proj = upload(prefix + ".self_attn.o_proj.weight", {hidden, query_heads * dim});
        layer.post_attention_norm = upload(prefix + ".post_attention_layernorm.weight", {hidden});
        layer.pre_ffn_norm = upload(prefix + ".pre_feedforward_layernorm.weight", {hidden});
        const auto& gate = expect_weight(store, prefix + ".mlp.gate_proj.weight", {intermediate, hidden});
        const auto& up = expect_weight(store, prefix + ".mlp.up_proj.weight", {intermediate, hidden});
        layer.gate_up = l0_.alloc_device(gate.nbytes + up.nbytes, 64);
        l0_.h2d(layer.gate_up, gate.data, gate.nbytes);
        l0_.h2d(static_cast<uint8_t*>(layer.gate_up) + gate.nbytes, up.data, up.nbytes);
        layer.down = upload(prefix + ".mlp.down_proj.weight", {hidden, intermediate});
        layer.post_ffn_norm = upload(prefix + ".post_feedforward_layernorm.weight", {hidden});
        layer.scalar = upload(prefix + ".layer_scalar", {1});
    }
    l0_.sync();

    auto bf16 = [&](size_t count) { return l0_.alloc_device(count * sizeof(uint16_t), 64); };
    auto scratch = [&](size_t count) { return l0_.alloc_device(count * sizeof(uint32_t), 64); };
    h_token_ = static_cast<int*>(l0_.alloc_host((1 + max_draft()) * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    d_token_ = scratch(1);
    d_positions_ = scratch(2);
    d_input_ = bf16(2 * backbone);
    d_hidden_ = bf16(hidden);
    d_norm_ = bf16(hidden);
    d_linear_ = bf16(2 * intermediate);
    d_q_ = bf16(query_heads * cfg.head_dim_full);
    d_attn_ = bf16(query_heads * cfg.head_dim_full);
    d_mlp_activation_ = bf16(intermediate);
    d_centroid_scores_ = scratch(n_centroids);
    d_cluster_values_ = scratch(centroid_wg * top_centroids);
    d_cluster_ids_ = scratch(centroid_wg * top_centroids);
    d_top_values_ = scratch(top_centroids);
    d_top_ids_ = scratch(top_centroids);
    d_wg_max_ = scratch(vocab_wg);
    d_wg_ids_ = scratch(vocab_wg);
    std::printf("[mtp-g4] E4B Assistant: %zu BF16 layers, %d query heads, %d selected vocabulary rows per draft\n",
                layers_.size(), query_heads, top_centroids * cluster_size);
}

void Gemma4MtpDrafter::project(void* input, void* weight, void* output, int K, int N) {
    if (full_head_) {
        // 26B-A4B: BF16 XMX projection (proposal only; the target verifies every draft).
        l0_.launch(target_.k_ple_project_xmx_, (uint32_t)((N + 127) / 128), 1, 1, 64, 1, 1,
                   input, weight, output, 1, N, K, 1.0f);
        return;
    }
    l0_.launch(target_.k_ple_project_, (uint32_t)((N + 7) / 8), 1, 1, 128, 1, 1, input, weight, output, K, N, 1.0f);
}

void Gemma4MtpDrafter::load_26b(const std::string& model_dir) {
    const auto& cfg = target_.cfg_;
    constexpr int h26 = 1024, bb26 = 2816, i26 = 8192, q26 = 16;
    if (cfg.hidden_size != bb26 || cfg.vocab_size != vocab || cfg.sliding_window != 1024 ||
        cfg.per_layer_input != 0 || target_.kv_dtype_ != KvDtype::BF16) {
        throw std::runtime_error("--mtp-model on a Gemma-4 MoE target requires the 26B-A4B target with BF16 KV");
    }
    if (!target_.k_ple_project_xmx_ || !target_.k_lm_head_xmx_) {
        throw std::runtime_error("Gemma-4 26B-A4B MTP: missing XMX projection kernels");
    }
    std::ifstream config_file(model_dir + "/config.json");
    if (!config_file) throw std::runtime_error("Gemma-4 26B-A4B MTP: assistant config.json not found");
    const std::string config_text{std::istreambuf_iterator<char>(config_file), std::istreambuf_iterator<char>()};
    const auto config = JsonParser::parse(config_text);
    if (config.at("model_type").as_str() != "gemma4_assistant" ||
        config.at("backbone_hidden_size").as_int() != bb26 ||
        config.at("use_ordered_embeddings").as_bool()) {
        throw std::runtime_error("Gemma-4 26B-A4B MTP: unsupported assistant config");
    }
    const auto& text = config.at("text_config");
    if (text.at("vocab_size").as_int() != vocab || text.at("hidden_size").as_int() != h26 ||
        text.at("intermediate_size").as_int() != i26 || text.at("num_attention_heads").as_int() != q26 ||
        text.at("num_hidden_layers").as_int() != (int)layers_.size() ||
        text.at("num_kv_shared_layers").as_int() != (int)layers_.size() ||
        text.at("head_dim").as_int() != cfg.head_dim_sliding ||
        text.at("global_head_dim").as_int() != cfg.head_dim_full ||
        text.at("num_key_value_heads").as_int() != cfg.num_kv_heads_sliding ||
        text.at("sliding_window").as_int() != cfg.sliding_window ||
        text.at("hidden_activation").as_str() != "gelu_pytorch_tanh" ||
        text.at("final_logit_softcapping").type != JsonVal::Null ||
        !config.at("tie_word_embeddings").as_bool()) {
        throw std::runtime_error("Gemma-4 26B-A4B MTP: unsupported assistant text geometry");
    }
    eps_ = (float)text.at("rms_norm_eps").as_double();
    const auto& types = text.at("layer_types").arr;
    if (types.size() != layers_.size() || !std::isfinite(eps_) || eps_ <= 0.0f) {
        throw std::runtime_error("Gemma-4 26B-A4B MTP: invalid assistant layer types or RMS epsilon");
    }
    full_head_ = true;
    hidden_ = h26;
    backbone_ = bb26;
    intermediate_ = i26;
    query_heads_ = q26;
    // sqrt(2816) rounded to BF16 (53.0), matching the target's token-embedding scale.
    {
        float s = std::sqrt((float)bb26);
        uint32_t u;
        std::memcpy(&u, &s, sizeof(u));
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        std::memcpy(&embed_scale_, &u, sizeof(u));
    }
    // KV sharing: each assistant layer reads the KV cache of the target's last layer of the same type.
    const Gemma4LayerWeights* owners[2]{};
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (cfg.kv_source[l] == l) owners[cfg.is_sliding[l] ? 1 : 0] = &target_.layers_[l];
    }
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto type = types[i].as_str();
        if (type != "sliding_attention" && type != "full_attention") {
            throw std::runtime_error("Gemma-4 26B-A4B MTP: unsupported assistant attention type " + type);
        }
        layers_[i].owner = owners[type == "sliding_attention" ? 1 : 0];
        if (!layers_[i].owner) throw std::runtime_error("Gemma-4 26B-A4B MTP: missing target KV cache");
        if (!layers_[i].owner->is_sliding && !layers_[i].owner->v_cache) {
            throw std::runtime_error("Gemma-4 26B-A4B MTP: the full-attention owner needs separate BF16 K/V");
        }
    }

    SafetensorsStore store;
    store.open_dir(model_dir);
    auto upload = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const auto& tensor = expect_weight(store, name, shape);
        void* device = l0_.alloc_device(tensor.nbytes, 64);
        l0_.h2d(device, tensor.data, tensor.nbytes);
        return device;
    };
    pre_projection_ = upload("pre_projection.weight", {h26, 2 * bb26});
    post_projection_ = upload("post_projection.weight", {bb26, h26});
    final_norm_ = upload("model.norm.weight", {h26});
    embedding_ = upload("model.embed_tokens.weight", {vocab, h26});
    l0_.sync();
    for (size_t i = 0; i < layers_.size(); ++i) {
        auto& layer = layers_[i];
        const int dim = layer.owner->head_dim;
        const std::string prefix = "model.layers." + std::to_string(i);
        layer.input_norm = upload(prefix + ".input_layernorm.weight", {h26});
        layer.q_proj = upload(prefix + ".self_attn.q_proj.weight", {q26 * dim, h26});
        layer.q_norm = upload(prefix + ".self_attn.q_norm.weight", {dim});
        layer.o_proj = upload(prefix + ".self_attn.o_proj.weight", {h26, q26 * dim});
        layer.post_attention_norm = upload(prefix + ".post_attention_layernorm.weight", {h26});
        layer.pre_ffn_norm = upload(prefix + ".pre_feedforward_layernorm.weight", {h26});
        const auto& gate = expect_weight(store, prefix + ".mlp.gate_proj.weight", {i26, h26});
        const auto& up = expect_weight(store, prefix + ".mlp.up_proj.weight", {i26, h26});
        layer.gate_up = l0_.alloc_device(gate.nbytes + up.nbytes, 64);
        l0_.h2d(layer.gate_up, gate.data, gate.nbytes);
        l0_.h2d(static_cast<uint8_t*>(layer.gate_up) + gate.nbytes, up.data, up.nbytes);
        layer.down = upload(prefix + ".mlp.down_proj.weight", {h26, i26});
        layer.post_ffn_norm = upload(prefix + ".post_feedforward_layernorm.weight", {h26});
        layer.scalar = upload(prefix + ".layer_scalar", {1});
        l0_.sync();
    }

    auto bf16 = [&](size_t count) { return l0_.alloc_device(count * sizeof(uint16_t), 64); };
    auto scratch = [&](size_t count) { return l0_.alloc_device(count * sizeof(uint32_t), 64); };
    h_token_ = static_cast<int*>(l0_.alloc_host((1 + max_draft()) * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    d_token_ = scratch(1);
    d_positions_ = scratch(2);
    d_input_ = bf16(2 * bb26);
    d_hidden_ = bf16(h26);
    d_norm_ = bf16(h26);
    d_linear_ = bf16(std::max(2 * i26, q26 * cfg.head_dim_full));
    d_q_ = bf16(q26 * cfg.head_dim_full);
    d_attn_ = bf16(q26 * cfg.head_dim_full);
    d_mlp_activation_ = bf16(i26);
    d_logits_ = scratch(vocab);
    d_wg_max_ = scratch(target_.num_lm_wg_xmx_);
    d_wg_ids_ = scratch(target_.num_lm_wg_xmx_);
    std::printf("[mtp-g4] 26B-A4B Assistant: %zu BF16 layers, %d query heads, full %d-token head\n",
                layers_.size(), q26, vocab);
}

void Gemma4MtpDrafter::propose(int token, int anchor_pos, int count, int* out) {
    if (anchor_pos < 1 || anchor_pos >= target_.max_seq_ || count < 1 || count > max_draft() ||
        target_hidden_row_ < 0 || target_hidden_row_ >= target_.max_decode_batch_) {
        throw std::runtime_error("Gemma-4 E4B MTP: invalid draft anchor, target row or depth");
    }
    // The last committed KV entry precedes the anchor. RoPE uses the anchor position for every proposal.
    h_positions_[0] = anchor_pos;
    h_positions_[1] = anchor_pos - 1;
    h_token_[0] = token;
    const int bucket = Gemma4Engine::decode_bucket(anchor_pos - 1);
    {
        // XE_SERVE_TS_PROFILE=1 XE_G4_TS_DECODE=1: per-kernel GPU time of each draft.
        const bool ts_prof = l0_.ts_enabled_ && target_.ts_decode_;
        if (ts_prof) { l0_.sync(); l0_.ts_begin(); }
        const auto t0 = std::chrono::steady_clock::now();
        enqueue_propose(bucket, target_hidden_row_, count);
        l0_.sync();
        if (ts_prof) {
            char tag[64];
            std::snprintf(tag, sizeof(tag), "mtp-g4 draft count=%d pos=%d", count, anchor_pos);
            l0_.ts_dump(tag, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
    }
    std::copy_n(h_token_ + 1, count, out);
}

void Gemma4MtpDrafter::enqueue_propose(int bucket, int row, int count) {
    l0_.h2d(d_positions_, h_positions_, 2 * sizeof(int));
    auto* cache_pos = static_cast<int*>(d_positions_) + 1;
    auto* input_state = static_cast<uint16_t*>(d_input_) + backbone_;
    auto* target_state = static_cast<uint16_t*>(target_.d_norm_) + row * backbone_;
    l0_.d2d(input_state, target_state, backbone_ * sizeof(uint16_t));
    l0_.h2d(d_token_, h_token_, sizeof(int));

    const int full_splits[]{1, 8, 16, 32, 64, 128};
    for (int step = 0; step < count; ++step) {
        // sqrt(backbone_) rounded to BF16, matching the target token embedding (50.5 on E4B, 53.0 on 26B-A4B).
        l0_.launch(target_.k_embed_, (uint32_t)(backbone_ / 256), 1, 1, 256, 1, 1,
                   target_.embed_tokens_, d_token_, d_input_, backbone_, embed_scale_);
        project(d_input_, pre_projection_, d_hidden_, 2 * backbone_, hidden_);
        for (const auto& layer : layers_) {
            const auto& owner = *layer.owner;
            const int dim = owner.head_dim;
            const int heads_kv = owner.num_kv_heads;
            l0_.launch(target_.k_rmsnorm_, 1, 1, 1, 256, 1, 1, d_hidden_, layer.input_norm, d_norm_, hidden_, eps_);
            project(d_norm_, layer.q_proj, d_linear_, hidden_, query_heads_ * dim);
            // With zero projected KV heads, the norm/RoPE kernel only writes Q.
            l0_.launch(target_.k_qkv_rope_, query_heads_, 1, 1, 256, 1, 1,
                       d_linear_, layer.q_norm, layer.q_norm, d_positions_, d_q_, owner.k_cache, owner.v_cache,
                       query_heads_, 0, dim, 0, owner.rope_angles, owner.rope_theta, eps_, owner.ring_cap);
            if (!owner.is_sliding) {
                target_.launch_full_attn_decode(owner, d_q_, cache_pos, d_attn_, 1, query_heads_, full_splits[bucket]);
            } else {
            const int splits = owner.is_sliding ? (bucket ? 16 : 1) : full_splits[bucket];
            const int window = owner.is_sliding ? target_.cfg_.sliding_window : 0;
            const auto attn = owner.is_sliding ? target_.k_attn_d256_ : target_.k_attn_d512_;
            l0_.launch(attn, (uint32_t)splits, (uint32_t)heads_kv, 1, (uint32_t)(query_heads_ / heads_kv * 16), 1, 1,
                       d_q_, owner.k_cache, owner.v_cache, cache_pos, target_.d_mid_o_, target_.d_mid_ml_, d_attn_,
                       query_heads_, heads_kv, dim, splits, window, owner.ring_cap, 1.0f);
            if (splits > 1) {
                l0_.launch(target_.k_attn_s2_, query_heads_, 1, 1, 256, 1, 1,
                           target_.d_mid_o_, target_.d_mid_ml_, d_attn_, query_heads_, dim, splits);
            }
            }
            project(d_attn_, layer.o_proj, d_linear_, query_heads_ * dim, hidden_);
            l0_.launch(target_.k_rmsnorm_add_, 1, 1, 1, 256, 1, 1,
                       d_linear_, layer.post_attention_norm, d_hidden_, d_hidden_, hidden_, eps_);
            l0_.launch(target_.k_rmsnorm_, 1, 1, 1, 256, 1, 1, d_hidden_, layer.pre_ffn_norm, d_norm_, hidden_, eps_);
            project(d_norm_, layer.gate_up, d_linear_, hidden_, 2 * intermediate_);
            l0_.launch(target_.k_gelu_mul_, intermediate_ / 256, 1, 1, 256, 1, 1, d_linear_, d_mlp_activation_, intermediate_);
            project(d_mlp_activation_, layer.down, d_linear_, intermediate_, hidden_);
            l0_.launch(target_.k_dense_post_ffn_, 1, 1, 1, 256, 1, 1,
                       d_linear_, layer.post_ffn_norm, d_hidden_, layer.scalar, d_hidden_, hidden_, eps_);
        }
        l0_.launch(target_.k_rmsnorm_, 1, 1, 1, 256, 1, 1, d_hidden_, final_norm_, d_norm_, hidden_, eps_);
        if (step + 1 < count) project(d_norm_, post_projection_, input_state, hidden_, backbone_);
        if (full_head_) {
            // 26B-A4B: full-vocabulary tied head on XMX, then the target's two-stage argmax.
            l0_.launch(target_.k_lm_head_xmx_, (uint32_t)((vocab + 127) / 128), 1, 1, 64, 1, 1,
                       d_norm_, embedding_, d_logits_, 1, vocab, hidden_, 0.0f);
            l0_.launch(target_.k_argmax_s1_, (uint32_t)target_.num_lm_wg_xmx_, 1, 1, 256, 1, 1,
                       d_logits_, d_wg_max_, d_wg_ids_, vocab, target_.num_lm_wg_xmx_);
            l0_.launch(target_.k_argmax_s2_, 1, 1, 1, 256, 1, 1, d_wg_max_, d_wg_ids_, d_token_, target_.num_lm_wg_xmx_);
        } else {
            l0_.launch(k_centroids_, n_centroids / 8, 1, 1, 128, 1, 1, d_norm_, centroids_, d_centroid_scores_, hidden_);
            l0_.launch(target_.k_topk_s1_, centroid_wg, 1, 1, 256, 1, 1,
                       d_centroid_scores_, d_cluster_values_, d_cluster_ids_, n_centroids, top_centroids, centroid_wg);
            l0_.launch(target_.k_topk_s2_, 1, 1, 1, 256, 1, 1,
                       d_cluster_values_, d_cluster_ids_, d_top_values_, d_top_ids_,
                       centroid_wg * top_centroids, top_centroids, n_centroids);
            l0_.launch(k_ordered_argmax_, vocab_wg, 1, 1, 128, 1, 1,
                       d_norm_, embedding_, ordering_, d_top_ids_, d_wg_max_, d_wg_ids_, hidden_, cluster_size);
            l0_.launch(target_.k_argmax_s2_, 1, 1, 1, 256, 1, 1, d_wg_max_, d_wg_ids_, d_token_, vocab_wg);
        }
        l0_.d2h(h_token_ + 1 + step, d_token_, sizeof(int));
    }
}

} // namespace xe2
