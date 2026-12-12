// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include "host_util.hpp"
#include "json_mini.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace xe2::imagegen {

// CPU import of the Ideogram Comfy INT8 format for BF16 reference execution.
// Format: stable-diffusion.cpp at 626a336, docs/guides/int8_convrot.md.
// Each matrix has independent U8 JSON metadata. The row-wise scales are
// distinct from the rotation group size and from xe-serve's INT8 layouts.
class ConvRot {
public:
    static ConvRot parse(std::string_view encoded) {
        if (encoded.empty() || encoded.size() > 4096)
            throw std::invalid_argument("invalid ConvRot configuration size");
        const auto config = JsonParser::parse_document(std::string(encoded), true);
        if (config.obj.size() != 3 || config.at("format").as_str() != "int8_tensorwise" ||
            !config.at("convrot").as_bool())
            throw std::invalid_argument("expected explicit INT8 ConvRot configuration");
        const auto& g = config.at("convrot_groupsize");
        if (!g.is_int || (g.i64 != 64 && g.i64 != 256))
            throw std::invalid_argument("expected ConvRot H64 or H256");
        return ConvRot(static_cast<unsigned>(g.i64));
    }

    unsigned group_size() const { return group_; }

    // Accept any number of complete rows of the source I8[N,K] matrix and
    // its F32[N,1] scales. The caller owns a separate BF16[N,K] staging buffer.
    void dequantize(std::span<const std::int8_t> weight, std::span<const float> row_scales,
                    std::size_t in_features, std::span<std::uint16_t> bf16_out) const {
        if (!in_features || in_features % group_ || weight.empty() ||
            weight.size() % in_features || weight.size() / in_features != row_scales.size() ||
            weight.size() != bf16_out.size())
            throw std::invalid_argument("invalid ConvRot weight, scale or output dimensions");
        for (const float scale : row_scales)
            if (!std::isfinite(scale) || scale <= 0.0f)
                throw std::invalid_argument("invalid ConvRot row scale");
        if (group_ == 256) convert<256>(weight, row_scales, in_features, bf16_out);
        else convert<64>(weight, row_scales, in_features, bf16_out);
    }

private:
    explicit ConvRot(unsigned group) : group_(group) {}
    unsigned group_;

    template <unsigned G>
    static void convert(std::span<const std::int8_t> weight, std::span<const float> row_scales,
                        std::size_t in_features, std::span<std::uint16_t> out) {
        // The regular 4x4 Hadamard has one negative antidiagonal. Each
        // radix-4 digit where row XOR column is 3 flips the Kronecker sign.
        // This normalized matrix is symmetric and is its own inverse.
        alignas(64) static const auto h = [] {
            std::array<std::array<float, G>, G> table{};
            constexpr float norm = G == 256 ? 1.0f / 16 : 1.0f / 8;
            for (unsigned i = 0; i < G; ++i) {
                for (unsigned j = 0; j < G; ++j) {
                    const unsigned x = i ^ j;
                    const int flips = std::popcount(x & (x >> 1) & 0x55u);
                    table[i][j] = flips % 2 ? -norm : norm;
                }
            }
            return table;
        }();

        // Match the FP32 reduction order seen with CPU torch 2.15 / oneMKL
        // on the target matrices. A fast integer butterfly followed by
        // scaling can round differently, especially on near-zero outputs.
        constexpr unsigned terms = G == 256 ? 128 : 64;
        constexpr unsigned tile = 32;
        for (std::size_t base = 0; base < weight.size(); base += G) {
            const float scale = row_scales[base / in_features];
            std::array<float, G> scaled;
            for (unsigned i = 0; i < G; ++i) scaled[i] = weight[base + i] * scale;
            for (unsigned j = 0; j < G; j += tile) {
                std::array<float, tile> sum{};
                for (unsigned k = 0; k < G; k += terms) {
                    std::array<float, tile> partial{};
                    for (unsigned i = k; i < k + terms; ++i)
                        for (unsigned lane = 0; lane < tile; ++lane)
                            partial[lane] += scaled[i] * h[i][j + lane];
                    for (unsigned lane = 0; lane < tile; ++lane) sum[lane] += partial[lane];
                }
                for (unsigned lane = 0; lane < tile; ++lane) {
                    const auto bits = f32_to_bf16_rn(sum[lane]);
                    if (!std::isfinite(sum[lane]) || (bits & 0x7f80u) == 0x7f80u)
                        throw std::invalid_argument("non-finite ConvRot weight");
                    out[base + j + lane] = bits;
                }
            }
        }
    }
};

} // namespace xe2::imagegen
