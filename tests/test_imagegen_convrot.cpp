// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "imagegen/convrot.hpp"
#include "sha256.hpp"
#include <cstdio>
#include <limits>
#include <vector>

namespace {
using xe2::imagegen::ConvRot;

constexpr auto config = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Fn>
void rejects(Fn fn, const char* message) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error(message);
}

void test_config() {
    check(ConvRot::parse(config).group_size() == 256, "H256");
    for (const auto* encoded : {
        R"({"format":"int8_tensorwise","convrot":true})",
        R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})",
        R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256.0})",
        R"({"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256})",
        R"({"format":"int8_tensorwise","convrot":1,"convrot_groupsize":64})",
        R"({"format":"convrot_w4a4","convrot":true,"convrot_groupsize":256})",
        R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256,"tiled":true})",
        R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256,"convrot":true})"
    }) rejects([&] { ConvRot::parse(encoded); }, "accepted malformed or unsupported metadata");
    rejects([] { ConvRot::parse(std::string(config) + "[]"); }, "trailing JSON");
    rejects([] { ConvRot::parse(std::string(4096, ' ') + config); }, "oversized configuration");
}

void test_basis() {
    const auto rot = ConvRot::parse(config);
    std::array<std::int8_t, 1024> q{};
    std::array<std::uint16_t, 1024> out{};
    const std::array scales{1.0f, 0.25f};
    q[0] = 16;
    std::fill(q.begin() + 512, q.end(), 1);
    rot.dequantize(q, scales, 512, out);
    for (unsigned i = 0; i < 256; ++i) {
        // The H4 first row has signs + + + -. Raise by Kronecker products.
        int sign = 1;
        for (auto j = i; j; j /= 4) if (j % 4 == 3) sign = -sign;
        check(out[i] == (sign == 1 ? 0x3f80 : 0xbf80), "regular Hadamard basis");
        check(out[i + 256] == 0, "neighbor group was modified");
        check(out[i + 512] == 0x3e80 && out[i + 768] == 0x3e80, "constant row or per-row scale");
    }
}

void test_reference(const ConvRot& rot, std::string_view expected) {
    // CPU torch 2.15, oneMKL, comfy-kitchen 0.2.43. Digest the little-endian
    // BF16 bytes of TensorWiseINT8Layout.dequantize(q, params) with the
    // indicated rotation, [3,1] FP32 scales and orig_dtype=torch.bfloat16.
    constexpr std::size_t k = 4608;
    const std::array scales{0.00123f, 0.023456f, 0.00789f};
    std::vector<std::int8_t> q(3 * k);
    for (std::size_t i = 0; i < q.size(); ++i)
        q[i] = static_cast<std::int8_t>(int(((i * 1103515245u + 12345u) >> 23) & 255) - 128);
    std::vector<std::uint16_t> out(q.size()), chunked(q.size());
    rot.dequantize(q, scales, k, out);
    std::vector<std::uint8_t> bytes;
    for (auto value : out) {
        bytes.push_back(static_cast<std::uint8_t>(value));
        bytes.push_back(static_cast<std::uint8_t>(value >> 8));
    }
    check(xe2::sha256_hex(xe2::sha256_bytes(bytes)) == expected, "BF16 CPU reference mismatch");
    for (std::size_t r = 0; r < scales.size(); ++r)
        rot.dequantize(std::span(q).subspan(r * k, k), std::span(scales).subspan(r, 1),
                       k, std::span(chunked).subspan(r * k, k));
    check(chunked == out, "row streaming changed the result");
}

void test_invalid() {
    const auto rot = ConvRot::parse(config);
    std::array<std::int8_t, 256> q{};
    std::array<std::uint16_t, 256> out{};
    std::array scales{1.0f};
    rejects([&] { rot.dequantize(q, scales, 0, out); }, "zero width");
    rejects([&] { rot.dequantize(q, scales, 128, out); }, "partial rotation");
    rejects([&] { rot.dequantize(q, {}, 256, out); }, "missing scales");
    rejects([&] { rot.dequantize(std::span(q).first(255), scales, 256, out); }, "truncated input");
    rejects([&] { rot.dequantize(q, scales, 256, std::span(out).first(255)); }, "short output");
    q.fill(127);
    for (float scale : {-1.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(), std::numeric_limits<float>::max()}) {
        scales[0] = scale;
        rejects([&] { rot.dequantize(q, scales, 256, out); }, "invalid scale or overflow");
    }
}
} // namespace

int main() {
    try {
        test_config();
        test_basis();
        test_reference(ConvRot::parse(config),
                       "0978acbdaddacdf71d9d75d939dcd25f78f1d32c80df7af6a8ecc1b2fc6d828d");
        test_reference(ConvRot::parse(R"({"convrot_groupsize":64,"format":"int8_tensorwise","convrot":true})"),
                       "31e85c4f6c723b42eb3345838249fcfa553992e0663e876d48d4fd1fd6d2c631");
        test_invalid();
        std::puts("PASS imagegen ConvRot import");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL imagegen ConvRot import: %s\n", e.what());
        return 1;
    }
}
