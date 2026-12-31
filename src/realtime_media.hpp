// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "realtime_socket.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <span>
#include <string_view>

namespace xe2::realtime {

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

inline std::string base64(std::span<const uint8_t> in) {
    std::string output;
    output.reserve((in.size() + 2) / 3 * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t word = uint32_t(in[i]) << 16;
        if (i + 1 < in.size()) word |= uint32_t(in[i + 1]) << 8;
        if (i + 2 < in.size()) word |= in[i + 2];
        output += alphabet[word >> 18];
        output += alphabet[(word >> 12) & 63];
        output += i + 1 < in.size() ? alphabet[(word >> 6) & 63] : '=';
        output += i + 2 < in.size() ? alphabet[word & 63] : '=';
    }
    return output;
}

inline std::vector<uint8_t> unbase64(std::string_view raw, size_t max_bytes) {
    static constexpr auto table = [] {
        std::array<int, 256> values;
        values.fill(-1);
        for (int i = 0; i < 64; i++) values[static_cast<size_t>(alphabet[i])] = i;
        return values;
    }();
    auto invalid = [] { return ProtocolError{"invalid_media", "Invalid or oversized base64 media"}; };
    if (raw.empty() || raw.size() % 4 || raw.size() > (max_bytes + 2) / 3 * 4) throw invalid();
    const auto pad = raw.ends_with("==") ? 2u : raw.ends_with("=") ? 1u : 0u;
    if (raw.size() / 4 * 3 - pad > max_bytes) throw invalid();
    raw.remove_suffix(pad);
    std::vector<uint8_t> bytes;
    bytes.reserve(raw.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : raw) {
        int val = table[c];
        if (val < 0) throw invalid();
        acc = (acc << 6) | static_cast<unsigned>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back(static_cast<uint8_t>(acc >> bits));
        }
    }
    if (acc & ((1u << bits) - 1)) throw invalid();
    return bytes;
}

inline std::string encode_pcm(std::span<const float> pcm) {
    return base64({reinterpret_cast<const uint8_t*>(pcm.data()), pcm.size_bytes()});
}

// One second of raw f32le, or a RIFF file with one mono 16 kHz PCM16 /
// IEEE float32 data chunk. Bound and check all chunk sizes before reading.
inline std::vector<float> decode_pcm(std::string_view encoded) {
    auto bytes = unbase64(encoded, 96 * 1024);
    std::span<const uint8_t> data = bytes;
    auto invalid = [] {
        return ProtocolError{"invalid_media", "Expected one second of normalized mono 16 kHz audio"};
    };
    bool s16 = false;
    if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0) {
        auto u16 = [&](size_t i) -> uint16_t { return uint16_t(bytes[i]) | (uint16_t(bytes[i + 1]) << 8); };
        auto u32 = [&](size_t i) { return uint32_t(u16(i)) | (uint32_t(u16(i + 2)) << 16); };
        if (u32(4) != bytes.size() - 8 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) throw invalid();
        bool format = false, found = false;
        for (size_t i = 12; i < bytes.size();) {
            if (bytes.size() - i < 8) throw invalid();
            size_t n = u32(i + 4);
            size_t begin = i + 8;
            if (uint64_t(n) + (n % 2) > bytes.size() - begin) throw invalid();
            if (std::memcmp(bytes.data() + i, "fmt ", 4) == 0) {
                if (format || n < 16 || u16(begin + 2) != 1 || u32(begin + 4) != 16000) throw invalid();
                const int code = u16(begin), bits = u16(begin + 14);
                s16 = code == 1 && bits == 16;
                if (!s16 && !(code == 3 && bits == 32)) throw invalid();
                if (u16(begin + 12) != bits / 8 || u32(begin + 8) != 16000u * unsigned(bits / 8))
                    throw invalid();
                format = true;
            } else if (std::memcmp(bytes.data() + i, "data", 4) == 0) {
                if (found || !format) throw invalid();
                data = std::span<const uint8_t>(bytes).subspan(begin, n);
                found = true;
            }
            i = begin + n + n % 2;
        }
        if (!found || !format) throw invalid();
    }
    if (data.size() != (s16 ? 32000u : 64000u)) throw invalid();
    std::vector<float> pcm(16000);
    if (s16) {
        for (size_t i = 0; i < pcm.size(); i++) {
            int16_t v;
            std::memcpy(&v, data.data() + 2 * i, 2);
            pcm[i] = v / 32768.f;
        }
    } else
        std::memcpy(pcm.data(), data.data(), data.size());
    if (!std::all_of(pcm.begin(), pcm.end(), [](float v) { return v >= -1 && v <= 1; })) throw invalid();
    return pcm;
}
} // namespace xe2::realtime
