#include "qwen4_vision_preprocess.hpp"

#include "json_mini.hpp"
#include "qwen4_vision.hpp"
#include "safetensors.hpp"
#include "torchvision_resize.hpp"

#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#include <openssl/evp.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <stdexcept>

namespace xe2::qwen4_vision {
namespace {

constexpr int factor = patch * merge;
constexpr int min_pixels = 65536;
constexpr int max_pixels = max_image_rows * factor * factor;
constexpr int max_source_pixels = 16777216;
constexpr size_t max_image_url = 12 * 1024 * 1024;
constexpr std::string_view visual_prefix = "model.visual.";

uint16_t bf16(float x) {
    auto u = std::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

void check_source_size(int h, int w) {
    if (h <= 0 || w <= 0 || h > 32768 || w > 32768 ||
        int64_t(h) * w > max_source_pixels || std::max(h, w) > 200 * std::min(h, w))
        throw std::invalid_argument("Image dimensions, aspect ratio or pixel count are out of range");
}

// Qwen spatial-merge order as in vllm.cpp's qwen3vl_processor.cpp.
std::array<int, 2> patch_coordinate(int row, int width) {
    const int block = row / tokens_per_merge;
    const int across = width / merge;
    return {merge * (block / across) + (row / merge) % merge,
            merge * (block % across) + row % merge};
}

std::vector<uint8_t> decode_data_url(std::string_view url) {
    const size_t comma = url.find(',');
    const auto type = url.substr(0, comma);
    if (comma == url.npos || url.size() > max_image_url || !type.starts_with("data:image/") ||
        !type.ends_with(";base64"))
        throw std::invalid_argument("Vision requires a base64 image data URL of at most 12 MiB");
    const auto encoded = url.substr(comma + 1);
    const int pad = encoded.ends_with("==") ? 2 : encoded.ends_with("=") ? 1 : 0;
    const auto valid_char = [](unsigned char ch) {
        return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
               (ch >= '0' && ch <= '9') || ch == '+' || ch == '/';
    };
    if (encoded.empty() || encoded.size() % 4 ||
        !std::ranges::all_of(encoded.substr(0, encoded.size() - pad), valid_char))
        throw std::invalid_argument("Invalid base64 image data");
    std::vector<uint8_t> bytes(encoded.size() / 4 * 3);
    const int count = EVP_DecodeBlock(bytes.data(),
        reinterpret_cast<const unsigned char*>(encoded.data()), static_cast<int>(encoded.size()));
    if (count < pad) throw std::invalid_argument("Invalid base64 image data");
    bytes.resize(count - pad);
    return bytes;
}

JsonVal read_json(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open " + path.string());
    return JsonParser::parse(std::string(std::istreambuf_iterator<char>(input), {}));
}

} // namespace

std::array<int, 2> smart_resize(int height, int width) {
    check_source_size(height, width);
    auto round = [](int v) { return factor * static_cast<int>(std::nearbyint(double(v) / factor)); };
    int h = round(height), w = round(width);
    const double area = double(height) * width;
    if (h * w > max_pixels) {
        const double scale = std::sqrt(max_pixels / area);
        h = std::max(factor, factor * int(std::floor(height * scale / factor)));
        w = std::max(factor, factor * int(std::floor(width * scale / factor)));
    } else if (h * w < min_pixels) {
        const double scale = std::sqrt(min_pixels / area);
        h = factor * int(std::ceil(height * scale / factor));
        w = factor * int(std::ceil(width * scale / factor));
    }
    if (h <= 0 || w <= 0 || h * w > max_pixels)
        throw std::invalid_argument("Resized image exceeds the Qwen4 vision token budget");
    return {h, w};
}

ImageInput preprocess_rgb(const uint8_t* rgb, int height, int width) {
    if (!rgb) throw std::invalid_argument("Missing RGB pixels");
    const auto [h, w] = smart_resize(height, width);
    std::vector<uint8_t> resized;
    if (h != height || w != width) {
        resized = TorchvisionResizeBicubicRgb(rgb, height, width, h, w);
        rgb = resized.data();
    }
    ImageInput result{h / patch, w / patch, {}, {}};
    const int rows = result.grid_h * result.grid_w;
    result.patches.resize(size_t(rows) * patch_width);
    std::array<uint16_t, 256> normalize{};
    for (size_t i = 0; i < normalize.size(); ++i)
        normalize[i] = bf16((float(i) - 127.5f) / 127.5f);

    for (int row = 0; row < rows; ++row) {
        const auto [y, x] = patch_coordinate(row, result.grid_w);
        for (int c = 0; c < 3; ++c) {
            auto* channel = result.patches.data() + row * patch_width + c * temporal * patch * patch;
            for (int dy = 0; dy < patch; ++dy)
                for (int dx = 0; dx < patch; ++dx)
                    channel[dy * patch + dx] = normalize[rgb[((y * patch + dy) * w + x * patch + dx) * 3 + c]];
            // Conv3d expects [channel, temporal, y, x]. Repeat the still frame.
            std::copy_n(channel, patch * patch, channel + patch * patch);
        }
    }
    return result;
}

ImageInput preprocess_image(std::string_view data_url) {
    const auto bytes = decode_data_url(data_url);
    int w, h, channels;
    if (!stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels))
        throw std::invalid_argument("Unsupported or damaged image");
    check_source_size(h, w);
    const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgb(
        stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels, STBI_rgb),
        stbi_image_free);
    if (!rgb) throw std::invalid_argument("Could not decode image pixels");
    auto result = preprocess_rgb(rgb.get(), h, w);
    unsigned int length = 0;
    if (EVP_Digest(bytes.data(), bytes.size(), result.digest.data(), &length, EVP_sha256(), nullptr) != 1 ||
        length != result.digest.size())
        throw std::runtime_error("Could not calculate image SHA-256");
    return result;
}

VisionPositions make_positions(int grid_h, int grid_w) {
    if (grid_h <= 0 || grid_w <= 0 || grid_h % merge || grid_w % merge ||
        int64_t(grid_h) * grid_w > max_patches)
        throw std::invalid_argument("Invalid Qwen4 vision patch grid");
    const int rows = grid_h * grid_w;
    VisionPositions result;
    result.indices.resize(rows);
    result.weights.resize(rows);
    result.rope.resize(size_t(rows) * head_dim / 2);
    std::array<float, head_dim / 4> inv_freq{};
    for (size_t i = 0; i < inv_freq.size(); ++i)
        inv_freq[i] = 1.0f / std::pow(10000.0f, float(i) / float(inv_freq.size()));

    for (int row = 0; row < rows; ++row) {
        const auto [y, x] = patch_coordinate(row, grid_w);
        const float h = float(y) * (position_side - 1) / (grid_h - 1);
        const float w = float(x) * (position_side - 1) / (grid_w - 1);
        const int h0 = int(h), w0 = int(w);
        const int h1 = std::min(h0 + 1, position_side - 1);
        const int w1 = std::min(w0 + 1, position_side - 1);
        const float dh = h - h0, dw = w - w0;
        result.indices[row] = {h0 * position_side + w0, h0 * position_side + w1,
                               h1 * position_side + w0, h1 * position_side + w1};
        result.weights[row] = {(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw};
        for (size_t i = 0; i < inv_freq.size(); ++i) {
            const size_t base = size_t(row) * head_dim / 2 + i;
            const float ry = float(y) * inv_freq[i], rx = float(x) * inv_freq[i];
            result.rope[base] = {std::cos(ry), std::sin(ry)};
            result.rope[base + inv_freq.size()] = {std::cos(rx), std::sin(rx)};
        }
    }
    return result;
}

void load_weights(const std::string& checkpoint, const WeightSink& upload) {
    const auto root = std::filesystem::path(checkpoint);
    const auto config = read_json(root / "config.json");
    const auto& vision = config.at("vision_config");
    const std::pair<const char*, int> dimensions[] = {
        {"depth", depth}, {"hidden_size", hidden}, {"intermediate_size", intermediate},
        {"out_hidden_size", output}, {"patch_size", patch}, {"temporal_patch_size", temporal},
        {"spatial_merge_size", merge}, {"in_channels", 3}, {"num_heads", heads},
        {"num_position_embeddings", position_side * position_side},
    };
    for (auto [key, count] : dimensions)
        if (vision.at(key).as_int() != count)
            throw std::runtime_error(std::string("Unsupported Qwen4 vision dimension: ") + key);
    if (vision.at("hidden_act").as_str() != "gelu_pytorch_tanh" ||
        !vision.at("deepstack_visual_indexes").arr.empty() ||
        config.at("image_token_id").as_int() != Qwen4VisionPrompt::image_token ||
        config.at("vision_start_token_id").as_int() != Qwen4VisionPrompt::vision_start ||
        config.at("vision_end_token_id").as_int() != Qwen4VisionPrompt::vision_end ||
        config.at("text_config").at("hidden_size").as_int() != output)
        throw std::runtime_error("Unsupported Qwen4 vision configuration");

    SafetensorsStore store;
    const auto index = root / "model.safetensors.index.json";
    if (std::filesystem::exists(index)) {
        const auto weights = read_json(index);
        std::set<std::string> files;
        for (const auto& [key, shard] : weights.at("weight_map").obj)
            if (key.starts_with(visual_prefix)) files.insert(shard.as_str());
        for (const auto& shard : files) {
            if (shard.empty() || std::filesystem::path(shard).filename() != shard ||
                !shard.ends_with(".safetensors"))
                throw std::runtime_error("Invalid Qwen4 vision shard name");
            store.open_file((root / shard).string());
        }
    } else {
        store.open_file((root / "model.safetensors").string());
    }

    auto load = [&](const std::string& key, const std::vector<int64_t>& shape,
                    int padded_rows = 0, int padded_width = 0) {
        const auto& t = store.get(std::string(visual_prefix) + key);
        if (t.dtype != "BF16" || t.shape != shape)
            throw std::runtime_error("Expected BF16 Qwen4 vision tensor with checkpoint shape: " + key);
        const auto* data = reinterpret_cast<const uint16_t*>(t.data);
        if (!padded_rows && !padded_width) {
            upload(key, {data, t.nbytes / sizeof(uint16_t)});
            return;
        }
        const int rows = int(shape[0]), width = shape.size() == 1 ? 1 : int(shape[1]);
        std::vector<uint16_t> padded(size_t(padded_rows) * padded_width, 0);
        for (int row = 0; row < rows; ++row)
            std::copy_n(data + row * width, width, padded.data() + row * padded_width);
        upload(key, padded);
    };
    load("patch_embed.proj.weight", {hidden, 3, temporal, patch, patch});
    load("patch_embed.proj.bias", {hidden});
    load("pos_embed.weight", {position_side * position_side, hidden});
    for (int layer = 0; layer < depth; ++layer) {
        const std::string block = "blocks." + std::to_string(layer) + ".";
        for (const char* norm : {"norm1", "norm2"}) {
            load(block + norm + ".weight", {hidden});
            load(block + norm + ".bias", {hidden});
        }
        load(block + "attn.qkv.weight", {3 * hidden, hidden});
        load(block + "attn.qkv.bias", {3 * hidden});
        load(block + "attn.proj.weight", {hidden, hidden});
        load(block + "attn.proj.bias", {hidden});
        load(block + "mlp.linear_fc1.weight", {intermediate, hidden}, padded_intermediate, hidden);
        load(block + "mlp.linear_fc1.bias", {intermediate}, padded_intermediate, 1);
        load(block + "mlp.linear_fc2.weight", {hidden, intermediate}, hidden, padded_intermediate);
        load(block + "mlp.linear_fc2.bias", {hidden});
    }
    constexpr int merged = tokens_per_merge * hidden;
    load("merger.norm.weight", {hidden});
    load("merger.norm.bias", {hidden});
    load("merger.linear_fc1.weight", {merged, merged});
    load("merger.linear_fc1.bias", {merged});
    load("merger.linear_fc2.weight", {output, merged});
    load("merger.linear_fc2.bias", {output});
    store.drop_pages();
}

} // namespace xe2::qwen4_vision
