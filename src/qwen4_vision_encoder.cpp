#include "qwen4_vision.hpp"

#include "l0_runtime.hpp"
#include "qwen4_vision_preprocess.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <unordered_map>

namespace xe2 {
namespace {

using namespace qwen4_vision;
constexpr int merged_width = tokens_per_merge * hidden;
constexpr int padded_head_dim = 96;
constexpr int attention_batch = 96;

unsigned blocks(int n, int tile) { return (n + tile - 1) / tile; }

struct WeightBias {
    const uint16_t* weight;
    const uint16_t* bias;
};

struct VisionBlock {
    WeightBias norm1, qkv, projection, norm2, fc1, fc2;
};

enum class Epilogue { Projection = 0, GeluTanh = 1, GeluErf = 2, Residual = 3 };

} // namespace

struct Qwen4VisionEncoder::Impl {
    L0Runtime& l0;
    WeightBias patch_embed{}, merger_norm{}, merger_fc1{}, merger_fc2{};
    const uint16_t* position_table = nullptr;
    std::array<VisionBlock, depth> tower{};
    ze_kernel_handle_t k_linear, k_pos, k_norm, k_qkv, k_qk, k_softmax, k_pv;
    uint16_t *state, *norm, *wide, *q, *k, *v, *probabilities;
    float *scores, *reciprocals;
    void *positions, *interp_weights, *rope;
    uint16_t *host_patches, *host_output;
    std::array<int, 4>* host_positions;
    std::array<float, 4>* host_weights;
    std::array<float, 2>* host_rope;
    size_t weight_bytes = 0, scratch_bytes = 0;

    Impl(L0Runtime& runtime, const std::string& kernels, const std::string& checkpoint) : l0(runtime) {
        auto module = l0.load_module(kernels, "qwen4_vision_encoder");
        k_linear = l0.get_kernel(module, "vision_bf16_gemm_xmx_fast");
        k_pos = l0.get_kernel(module, "vision_add_position");
        k_norm = l0.get_kernel(module, "vision_norm");
        k_qkv = l0.get_kernel(module, "vision_qkv");
        k_qk = l0.get_kernel(module, "vision_qk");
        k_softmax = l0.get_kernel(module, "vision_softmax");
        k_pv = l0.get_kernel(module, "vision_pv");

        const size_t initial_bytes = l0.alloc_device_bytes_;
        std::unordered_map<std::string, const uint16_t*> weights;
        load_weights(checkpoint, [&](const std::string& name, std::span<const uint16_t> tensor) {
            l0.check_vram_budget(tensor.size_bytes(), "Qwen4 vision weights");
            auto* device = static_cast<uint16_t*>(l0.alloc_device(tensor.size_bytes()));
            l0.h2d(device, tensor.data(), tensor.size_bytes());
            l0.sync(); // The checkpoint loader can release the host tensor after this callback.
            weights.emplace(name, device);
        });
        auto parameter = [&](const std::string& name) -> WeightBias {
            return {weights.at(name + ".weight"), weights.at(name + ".bias")};
        };
        patch_embed = parameter("patch_embed.proj");
        position_table = weights.at("pos_embed.weight");
        for (int i = 0; i < depth; ++i) {
            const std::string block = "blocks." + std::to_string(i) + ".";
            tower[i] = {parameter(block + "norm1"), parameter(block + "attn.qkv"),
                        parameter(block + "attn.proj"), parameter(block + "norm2"),
                        parameter(block + "mlp.linear_fc1"), parameter(block + "mlp.linear_fc2")};
        }
        merger_norm = parameter("merger.norm");
        merger_fc1 = parameter("merger.linear_fc1");
        merger_fc2 = parameter("merger.linear_fc2");
        weight_bytes = l0.alloc_device_bytes_ - initial_bytes;
        const auto allocate = [&]<class T>(T*& ptr, size_t count) {
            l0.check_vram_budget(count * sizeof(T), "Qwen4 vision scratch");
            ptr = static_cast<T*>(l0.alloc_device(count * sizeof(T)));
        };
        allocate(state, size_t(max_patches) * hidden);
        allocate(norm, size_t(max_patches) * hidden);
        // Share the widest buffer between patch inputs, QKV and FFN intermediates.
        allocate(wide, size_t(max_patches) * padded_intermediate);
        allocate(q, size_t(max_patches) * heads * padded_head_dim);
        allocate(k, size_t(max_patches) * heads * padded_head_dim);
        allocate(v, size_t(max_patches) * heads * padded_head_dim);
        allocate(scores, size_t(attention_batch) * max_patches * heads);
        allocate(reciprocals, size_t(attention_batch) * heads);
        allocate(probabilities, size_t(2) * attention_batch * max_patches * heads);
        positions = l0.alloc_device(size_t(max_patches) * sizeof(std::array<int, 4>));
        interp_weights = l0.alloc_device(size_t(max_patches) * sizeof(std::array<float, 4>));
        rope = l0.alloc_device(size_t(max_patches) * (head_dim / 2) * sizeof(std::array<float, 2>));
        host_patches = static_cast<uint16_t*>(l0.alloc_host(size_t(max_patches) * patch_width * sizeof(uint16_t)));
        host_output = static_cast<uint16_t*>(l0.alloc_host(size_t(max_image_rows) * output * sizeof(uint16_t)));
        host_positions = static_cast<decltype(host_positions)>(l0.alloc_host(size_t(max_patches) * sizeof(*host_positions)));
        host_weights = static_cast<decltype(host_weights)>(l0.alloc_host(size_t(max_patches) * sizeof(*host_weights)));
        host_rope = static_cast<decltype(host_rope)>(l0.alloc_host(size_t(max_patches) * (head_dim / 2) * sizeof(*host_rope)));
        scratch_bytes = l0.alloc_device_bytes_ - initial_bytes - weight_bytes;
        std::fprintf(stderr, "[vision] %s BF16 weights=%zu B scratch=%zu B total=%zu B\n",
                     l0.device_name_.c_str(), weight_bytes, scratch_bytes, weight_bytes + scratch_bytes);
    }

    void linear(const uint16_t* input, WeightBias w, uint16_t* out, int rows, int cols, int width,
                Epilogue epilogue = Epilogue::Projection) {
        const int residual = epilogue == Epilogue::Residual;
        const int activation = residual ? 0 : static_cast<int>(epilogue);
        l0.launch(k_linear, blocks(cols, 64), blocks(rows, 64), 1, 128, 1, 1,
                  input, w.weight, w.bias, out, rows, cols, width, activation, residual);
    }

    void normalize(WeightBias w, int rows) {
        l0.launch(k_norm, rows, 1, 1, 256, 1, 1, state, w.weight, w.bias, norm, hidden);
    }

    Qwen4Image encode(const ImageInput& image) {
        auto geometry = make_positions(image.grid_h, image.grid_w);
        const int rows = image.grid_h * image.grid_w;
        const int padded_rows = 32 * blocks(rows, 32);
        Qwen4Image result;
        result.grid_h = image.grid_h / merge;
        result.grid_w = image.grid_w / merge;
        result.rows = rows / tokens_per_merge;
        result.digest = image.digest;
        result.embeddings.resize(size_t(result.rows) * output);

        // The text path can leave a deferred graph submission on the same
        // queue. Complete it before using the shared runtime from this request.
        l0.drain_deferred();
        l0.sync();
        std::ranges::copy(image.patches, host_patches);
        std::ranges::copy(geometry.indices, host_positions);
        std::ranges::copy(geometry.weights, host_weights);
        std::ranges::copy(geometry.rope, host_rope);
        auto list = l0.begin_record();
        struct ListGuard {
            L0Runtime& l0;
            ze_command_list_handle_t list;
            ~ListGuard() {
                l0.active_cl_ = l0.cmdlist_;
                l0.destroy_recorded(list);
            }
        } guard{l0, list};

        l0.h2d(wide, host_patches, image.patches.size() * sizeof(*host_patches));
        l0.h2d(positions, host_positions, geometry.indices.size() * sizeof(*host_positions));
        l0.h2d(interp_weights, host_weights, geometry.weights.size() * sizeof(*host_weights));
        l0.h2d(rope, host_rope, geometry.rope.size() * sizeof(*host_rope));
        // QKV overwrites real V columns each layer. Clear the stride tail once
        // per image so XMX never multiplies a zero probability by stale NaNs.
        l0.memset_zero(v, size_t(padded_rows) * padded_head_dim * heads * sizeof(uint16_t));
        l0.barrier();
        linear(wide, patch_embed, state, rows, hidden, patch_width);
        l0.launch(k_pos, blocks(hidden, 128), rows, 1, 128, 1, 1,
                  state, position_table, positions, interp_weights, hidden);

        for (const auto& layer : tower) {
            normalize(layer.norm1, rows);
            linear(norm, layer.qkv, wide, rows, 3 * hidden, hidden);
            l0.launch(k_qkv, 1, rows, heads, 64, 1, 1, wide, rope, q, k, v, rows, padded_rows, heads);
            for (int start = 0; start < rows; start += attention_batch) {
                const int count = std::min(attention_batch, rows - start);
                l0.launch(k_qk, blocks(rows, 128), blocks(count, 16), heads, 64, 1, 1,
                          q, k, scores, rows, padded_rows, start, count);
                l0.launch(k_softmax, count, heads, 1, 128, 1, 1, scores, probabilities, reciprocals, rows, padded_rows);
                l0.launch(k_pv, 1, blocks(count, 16), heads, 64, 1, 1,
                          probabilities, v, norm, reciprocals, padded_rows, start, count, heads);
            }
            linear(norm, layer.projection, state, rows, hidden, hidden, Epilogue::Residual);
            normalize(layer.norm2, rows);
            linear(norm, layer.fc1, wide, rows, padded_intermediate, hidden, Epilogue::GeluTanh);
            linear(wide, layer.fc2, state, rows, hidden, padded_intermediate, Epilogue::Residual);
        }

        normalize(merger_norm, rows);
        linear(norm, merger_fc1, wide, result.rows, merged_width, merged_width, Epilogue::GeluErf);
        linear(wide, merger_fc2, norm, result.rows, output, merged_width);
        l0.barrier();
        l0.d2h(host_output, norm, result.embeddings.size() * sizeof(*host_output));
        l0.end_record(list);
        l0.execute_recorded(list);
        std::copy_n(host_output, result.embeddings.size(), result.embeddings.data());
        if (std::ranges::any_of(result.embeddings, [](uint16_t b) { return (b & 0x7f80) == 0x7f80; }))
            throw std::runtime_error("Qwen4 native vision produced non-finite embeddings");
        return result;
    }
};

Qwen4VisionEncoder::Qwen4VisionEncoder(L0Runtime& l0, const std::string& kernels, const std::string& checkpoint)
    : impl_(std::make_unique<Impl>(l0, kernels, checkpoint)) {}

Qwen4VisionEncoder::~Qwen4VisionEncoder() = default;

Qwen4Image Qwen4VisionEncoder::encode(std::string_view data_url) {
    const auto start = std::chrono::steady_clock::now();
    auto input = qwen4_vision::preprocess_image(data_url);
    const auto preprocessed = std::chrono::steady_clock::now();
    auto result = impl_->encode(input);
    const auto end = std::chrono::steady_clock::now();
    using Milliseconds = std::chrono::duration<double, std::milli>;
    std::fprintf(stderr, "[vision] %dx%d image grid, %d tokens, preprocess=%.3f ms gpu_path=%.3f ms total=%.3f ms\n",
                 result.grid_w, result.grid_h, result.rows, Milliseconds(preprocessed - start).count(),
                 Milliseconds(end - preprocessed).count(), Milliseconds(end - start).count());
    return result;
}

} // namespace xe2
