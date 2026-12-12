// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include "convrot.hpp"
#include "device.hpp"
#include "trajectory.hpp"
#include <string_view>

namespace xe2::imagegen {
constexpr int text_rows = 29;
constexpr int layers = 34, steps = 12, elements = 128*image_rows;
constexpr size_t latent_bytes = elements * sizeof(float);

inline void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

inline TensorView tensor(const SafetensorsStore& store, const std::string& name,
                         const char* dtype, const Shape& shape) {
    const auto& t = store.get(name);
    if ((t.dtype == "I64" && t.file_off % 8) || t.dtype != dtype || t.shape != shape || (t.dtype == "F32" && t.file_off % 4) ||
        (t.dtype == "BF16" && t.file_off % 2))
        throw std::runtime_error("incompatible denoiser tensor " + name);
    return t;
}

template<class T>
std::span<const T> view(const TensorView& t) {
    return {reinterpret_cast<const T*>(t.data), t.nbytes/sizeof(T)};
}

struct Condition {
    uint16_t *mods, *last;
    void* caption;
    double mod_error = 0, final_error = 0, caption_error = 0;
};

// Prepare once per prompt and schedule, before the first block. The encoder
// provides [token, hidden, tap]. Optional captures are only used for checks
// unless no external encoder features were supplied. The caller retains
// either matching projection independently. Adaptive stepping overwrites
// its three existing time rows in place and preserves the caption.
Condition condition(Device& gpu, const SafetensorsStore& source,
                    const SafetensorsStore* refs, const BlockFixture* f,
                    std::span<const float> sigma, std::span<const float> encoded = {},
                    std::span<const uint16_t> reference = {},
                    Condition retained = {}, bool adaptive = false);
std::vector<float> encode(Device& gpu, const SafetensorsStore& encoder, std::span<const int64_t> ids,
                          Weights* cache = nullptr, std::string_view mode = "tiled");

} // namespace xe2::imagegen
