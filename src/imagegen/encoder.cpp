// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "convrot.hpp"
#include "device.hpp"
#include <string_view>

namespace xe2::imagegen {
namespace {

constexpr int width = 4096, kv = 1024, inner = 12288;
constexpr int vocab = 151936, depth = 36;

const TensorView& required(const SafetensorsStore& source, const std::string& key,
                           const char* dtype, const Shape& dims) {
    const auto& t = source.get(key);
    if (t.dtype != dtype || t.shape != dims || (t.dtype == "F32" && t.file_off % 4) ||
        (t.dtype == "BF16" && t.file_off % 2))
        throw std::invalid_argument("invalid Qwen3-VL tensor " + key);
    return t;
}

struct Matrix {
    const TensorView& codes;
    const TensorView& scales;
    const float* scale_data() const { return reinterpret_cast<const float*>(scales.data); }
};

Matrix matrix(const SafetensorsStore& encoder, const std::string& key, int n, int k) {
    const auto config = required(encoder, key + ".comfy_quant", "U8", {72});
    const auto layout = ConvRot::parse({reinterpret_cast<const char*>(config.data), config.nbytes});
    if (layout.group_size() != 256 || k % 256)
        throw std::invalid_argument("expected Qwen3-VL H256 ConvRot for " + key);
    Matrix m{required(encoder, key + ".weight", "I8", {n, k}),
             required(encoder, key + ".weight_scale", "F32", {n, 1})};
    for (int i = 0; i < n; ++i) {
        const float scale = m.scale_data()[i];
        if (!(scale > 0) || !std::isfinite(scale)) throw std::invalid_argument("invalid scale for " + key);
    }
    return m;
}

} // namespace

// Qwen3-VL text-only pass. The caller has already verified the checkpoint
// identity and supplied the rendered token IDs. Never load the vision tower,
// LM head or final norm. Only the requested embedding rows cross the bus.
std::vector<float> encode(Device& gpu, const SafetensorsStore& encoder, std::span<const int64_t> ids,
                          Weights* cache, std::string_view mode) {
    check_text_rows(ids.size());
    const int tokens = int(ids.size());
    for (auto id : ids)
        if (id < 0 || id >= vocab || id == 151643)
            throw std::invalid_argument("invalid or padded Qwen3-VL token");

    auto& l0_ = gpu.l0_;
    const auto convert = l0_.get_kernel(gpu.image, "id46_convrot");
    const auto init = l0_.get_kernel(gpu.image, "id46_enc_init");
    const auto rotate = l0_.get_kernel(gpu.image, "id46_enc_rotate");
    // The FP32 tiled path shares each activation across several output
    // channels. The split-BF16 XMX path changes the reduction and is only
    // used in Speed for long prompts or by explicit request. All three read the
    // same cached or streamed INT8 matrices and use the same scratch.
    static_assert(width % 256 == 0 && kv % 256 == 0 && inner % 256 == 0);
    // Keep eight adjacent 32-channel tiles together while traversing all
    // token rows. This preserves the row-major INT8 cache and FP32 order.
    const bool panel = mode == "tiled" && gpu.encoder_panels;
    ze_kernel_handle_t linear;
    int tile_n, tile_m;
    if (mode == "tiled") {
        linear = panel ? l0_.get_kernel(gpu.image, "id46_enc_linear_panel")
                       : l0_.get_kernel(gpu.image, "id46_enc_linear_tiled");
        tile_n = panel ? 256 : 32;
        tile_m = 4;
    } else if (mode == "xmx") {
        linear = l0_.get_kernel(gpu.image, "id46_enc_linear_xmx");
        tile_n = 128;
        tile_m = 32;
    } else if (mode == "reference") {
        linear = l0_.get_kernel(gpu.image, "id46_enc_linear");
        tile_n = 1;
        tile_m = 32;
    } else {
        throw std::invalid_argument("encoder_mode must be reference, tiled or xmx");
    }
    const auto rms = l0_.get_kernel(gpu.image, "id46_enc_rms");
    const auto rope = l0_.get_kernel(gpu.image, "id46_enc_rope");
    const auto attention = l0_.get_kernel(gpu.image, "id46_enc_attention");
    const auto swiglu = l0_.get_kernel(gpu.image, "id46_enc_swiglu");

    // The denoiser's three arenas are idle. Stream one matrix at a time
    // through qkv unless the full language tower fits in cache. Keep the FP32 residual in h and the activations in a.
    const size_t state = tokens * width, max_codes = inner * width;
    constexpr size_t section = size_t(image_rows) * hidden * sizeof(uint16_t);
    static_assert(max_codes + (inner + 2048*128)*sizeof(float) + width*2 <= 3*section);
    const size_t scratch = size_t(tokens)*(2*width + 2*kv + 2*inner)*sizeof(float);
    static_assert(2048*width*sizeof(float) <= section);
    auto* codes = reinterpret_cast<int8_t*>(gpu.qkv);
    auto* scales = reinterpret_cast<float*>(codes + max_codes);
    auto* angles = scales + inner;
    auto* gain = reinterpret_cast<uint16_t*>(angles + tokens*128);
    auto* h = reinterpret_cast<float*>(gpu.h);
    auto* x = reinterpret_cast<float*>(scratch > section ? l0_.alloc_device(scratch) : gpu.a);
    auto* q = x + state;
    auto* k = q + state;
    auto* v = k + tokens*kv;
    auto* gate = v + tokens*kv;
    auto* up = gate + tokens*inner;

    const auto embedding = matrix(encoder, "model.embed_tokens", vocab, width);
    std::vector<std::uint8_t> selected(state);
    std::vector<float> factors(tokens);
    std::vector<float> table(tokens*128);
    for (int row = 0; row < tokens; ++row) {
        std::memcpy(selected.data() + row*width, embedding.codes.data + ids[row]*width, width);
        factors[row] = embedding.scale_data()[ids[row]];
        for (int i = 0; i < 64; ++i) {
            const auto [c,s] = qwen_rotary({row,row,row},i);
            table[row*128 + i*2] = c;
            table[row*128 + i*2 + 1] = s;
        }
    }
    std::vector<float> captured(encoder_tap_layers.size() * state);
    std::array<EncoderTap, encoder_tap_layers.size()> taps{};
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(codes, selected.data(), selected.size());
    l0_.h2d(scales, factors.data(), factors.size()*4);
    l0_.h2d(angles, table.data(), table.size()*4);
    l0_.sync();
    gpu.transferred += selected.size() + factors.size()*4 + table.size()*4;
    l0_.launch(convert, width/256,tokens,1, 16,1,1, codes, scales, gpu.a, width);
    l0_.launch(init, state/256,1,1, 256,1,1, gpu.a, h);

    auto staged = [&](const std::string& name, const TensorView& t, void* scratch) {
        if (!cache) return gpu.upload(encoder,t,scratch);
        auto [it,load] = cache->try_emplace(name,nullptr);
        if (load) it->second = gpu.upload(encoder,t);
        return it->second;
    };
    auto norm_weight = [&](const std::string& key, int count) {
        const auto g = required(encoder, key + ".weight", "BF16", {count});
        for (int i = 0; i < count; ++i)
            if (!std::isfinite(from_bf16(reinterpret_cast<const uint16_t*>(g.data)[i])))
                throw std::invalid_argument("nonfinite Qwen3-VL norm " + key);
        return staged(key+".weight",g,gain);
    };
    auto pre_norm = [&](const std::string& key) {
        auto* scale = norm_weight(key, width);
        l0_.launch(rms, tokens,1,1, 256,1,1, h, scale, x);
        l0_.launch(rotate, state/256,1,1, 16,1,1, x);
    };
    // x H256 is shared by Q/K/V and by gate/up. Restore each output
    // scale once after the complete dot product.
    auto project = [&](const std::string& key, float* input, float* output, int n, int cols) {
        const auto m = matrix(encoder, key, n, cols);
        if (m.codes.nbytes > max_codes || n > inner)
            throw std::invalid_argument("Qwen3-VL matrix exceeds staging budget");
        auto* w = staged(key+".weight",m.codes,codes);
        auto* s = staged(key+".weight_scale",m.scales,scales);
        const int rows = (tokens+tile_m-1)/tile_m;
        const int gx = panel ? 8*rows : n/tile_n;
        const int gy = panel ? n/tile_n : rows;
        l0_.launch(linear, gx,gy,1, 64,1,1,
                   input, w, s, output, cols, int(output == h), tokens);
    };
    size_t tap = 0;
    for (int layer = 0; layer < depth; ++layer) {
        const auto prefix = "model.layers." + std::to_string(layer) + ".";
        const auto attn = prefix + "self_attn.";
        const auto mlp = prefix + "mlp.";
        pre_norm(prefix + "input_layernorm");
        project(attn + "q_proj", x, q, width, width);
        project(attn + "k_proj", x, k, kv, width);
        project(attn + "v_proj", x, v, kv, width);
        auto* q_norm = norm_weight(attn + "q_norm", 128);
        l0_.launch(rope, 32,tokens,1, 16,1,1, q, q_norm, angles);
        auto* k_norm = norm_weight(attn + "k_norm", 128);
        l0_.launch(rope, 8,tokens,1, 16,1,1, k, k_norm, angles);
        l0_.launch(attention, 32,tokens,1, 16,1,1, q, k, v, x, 0);
        l0_.launch(rotate, state/256,1,1, 16,1,1, x);
        project(attn + "o_proj", x, h, width, width);

        pre_norm(prefix + "post_attention_layernorm");
        project(mlp + "gate_proj", x, gate, inner, width);
        project(mlp + "up_proj", x, up, inner, width);
        l0_.launch(swiglu, tokens*inner/256,1,1, 256,1,1, gate, up);
        l0_.launch(rotate, tokens*inner/256,1,1, 16,1,1, gate);
        project(mlp + "down_proj", gate, h, width, inner);
        if (tap < taps.size() && layer == encoder_tap_layers[tap]) {
            auto rows = std::span(captured).subspan(tap * state, state);
            l0_.d2h(rows.data(), h, rows.size_bytes());
            taps[tap++] = {layer, rows};
        }
    }
    l0_.sync();
    if (scratch > section) l0_.free_device(x, scratch);
    return interleave_encoder_taps(tokens, taps);
}

} // namespace xe2::imagegen
