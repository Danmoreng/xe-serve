// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include "geometry.hpp"
#include "json_mini.hpp"
#include "safetensors.hpp"
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

namespace xe2::imagegen {

inline constexpr int hidden = 4608, ffn = 12288;
inline constexpr int image_rows = 4096;
using Shape = std::vector<int64_t>;

inline std::map<std::string, Shape> block_weights() {
    return {
        {"attention.qkv.weight", {3*hidden, hidden}}, {"attention.o.weight", {hidden, hidden}},
        {"feed_forward.w1.weight", {ffn, hidden}}, {"feed_forward.w3.weight", {ffn, hidden}},
        {"feed_forward.w2.weight", {hidden, ffn}}, {"attention.norm_q.weight", {256}},
        {"attention.norm_k.weight", {256}}, {"attention_norm1.weight", {hidden}},
        {"attention_norm2.weight", {hidden}}, {"ffn_norm1.weight", {hidden}},
        {"ffn_norm2.weight", {hidden}}
    };
}

// BF16 element offset within an XMX panel, shared by fixture import
// and the independent post-conversion check. One panel spans 32 rows.
inline constexpr size_t packed_offset(int row, int col, int k) {
    return size_t(row & ~31)*k + (col & ~15)*32 + (row & 16)*16 +
           (col & 14)*16 + (row & 15)*2 + (col & 1);
}

inline float from_bf16(uint16_t u) { return std::bit_cast<float>(uint32_t(u) << 16); }

// Time owns all bins except the first 20 interleaved height/width pairs.
// Use the actual captured FP32 table for replay to avoid vendor pow/sincos drift.
inline std::array<float, 2> rotary(const IdeogramGeometry::Position& pos, int bin) {
    const int axis = bin < 60 ? bin % 3 : 0;
    const float angle = pos[axis] * (1.0f / std::pow(5000000.0f, bin / 128.0f));
    return {std::cos(angle), std::sin(angle)};
}

struct BlockFixture {
    SafetensorsStore store;
    int rows;
    bool synthetic;
    explicit BlockFixture(const std::filesystem::path& path) {
        static_assert(std::endian::native == std::endian::little);
        std::ifstream in(path, std::ios::binary);
        uint64_t len = 0;
        if (!in.read(reinterpret_cast<char*>(&len), 8) || !len || len > 65536 || len % 8)
            throw std::invalid_argument("invalid block fixture header");
        std::string header(len, ' ');
        if (!in.read(header.data(), len)) throw std::invalid_argument("truncated block fixture");
        auto metadata = JsonParser::parse_document(header, true).at("__metadata__");
        if (metadata.at("format").as_str() != "xe-ideogram46-block-v1")
            throw std::invalid_argument("expected xe-ideogram46-block-v1");
        synthetic = metadata.has("source") && metadata.at("source").as_str() == "synthetic";
        store.open_file(path.string());
        const auto& shape = store.get("block0_input").shape;
        if (shape.size() != 2 || shape[0] <= image_rows || shape[0] > image_rows + 2048)
            throw std::invalid_argument("expected 1024 x 1024 plus compact text");
        rows = int(shape[0]);
        auto shapes = block_weights();
        shapes["block0_input"] = shapes["block0_output"] = {rows, hidden};
        shapes["block0_mod"] = {4, hidden};
        shapes["positions"] = {rows, 3};
        shapes["rope"] = {rows, 128, 2};
        if (store.num_tensors() != shapes.size()) throw std::invalid_argument("unexpected tensor count");
        std::map<size_t, size_t> spans;
        for (const auto& [name, dims] : shapes) {
            const auto& t = store.get(name);
            const auto dtype = name == "rope" ? "F32" : name == "positions" ? "I32" : "BF16";
            if (t.dtype != dtype || t.shape != dims || t.file_off % (t.dtype == "BF16" ? 2 : 4))
                throw std::invalid_argument("invalid block layout for " + name);
            if (!spans.emplace(t.file_off, t.nbytes).second)
                throw std::invalid_argument("duplicate offset for " + name);
        }
        size_t end = len + 8;
        for (const auto& [off, n] : spans) {
            if (end != off) throw std::invalid_argument("overlap or gap in block fixture");
            end += n;
        }
        if (end != std::filesystem::file_size(path)) throw std::invalid_argument("invalid payload size");
        const auto pos = IdeogramGeometry(1024, 1024).positions(rows - image_rows);
        const auto& captured = store.get("positions");
        if (std::memcmp(captured.data, pos.data(), captured.nbytes) != 0)
            throw std::invalid_argument("incorrect position ids or packed token order");
        auto* rope = reinterpret_cast<const float*>(store.get("rope").data);
        for (const auto& p : pos) {
            for (int j = 0; j < 128; ++j) {
                for (auto v : rotary(p, j)) {
                    if (!(std::abs(v - *rope++) <= 0.016f))
                        throw std::invalid_argument("rotary table does not match positions");
                }
            }
        }
    }
};

struct ErrorMetrics {
    double relative_l2, cosine, max_abs;
    size_t different;
    // Bring-up thresholds for one block, no implication for image quality.
    bool passes() const { return relative_l2 <= 0.02 && cosine >= 0.9998; }
};
inline ErrorMetrics compare(std::span<const uint16_t> result, std::span<const uint16_t> target) {
    if (result.empty() || target.size() != result.size()) throw std::invalid_argument("size mismatch");
    double xx = 0, yy = 0, xy = 0, diff = 0, max_abs = 0;
    size_t different = 0;
    for (size_t i = 0; i < result.size(); ++i) {
        const double x = from_bf16(result[i]), y = from_bf16(target[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("nonfinite block output");
        xx += x*x; yy += y*y; xy += x*y; diff += (x-y)*(x-y);
        max_abs = std::max(max_abs, std::abs(x-y));
        different += x != y;
    }
    if (!xx || !yy) throw std::runtime_error("degenerate block output");
    return {std::sqrt(diff/yy), xy/std::sqrt(xx*yy), max_abs, different};
}

} // namespace xe2::imagegen
