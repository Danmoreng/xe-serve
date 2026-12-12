// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include "pixel_math.hpp"
#include "snapback.hpp"
#include <cstring>

namespace xe2::imagegen {

// One entry per model session. Key by the exact cropped or resized input
// consumed by the VAE, including dimensions. Reopening the same filename
// after its contents change must never yield a stale reference latent.
struct LastVaeInput {
    int width = 0, height = 0;
    std::vector<float> pixels, latent;
    size_t hits = 0;

    template<class Encode>
    const std::vector<float>& get(const Image& image, Encode encode) {
        if (width == image.width && height == image.height && !pixels.empty() &&
            pixels.size() == image.rgb.size() &&
            std::memcmp(pixels.data(), image.rgb.data(), pixels.size()*sizeof(float)) == 0) {
            ++hits;
            return latent;
        }
        auto value = encode(image);
        pixels = image.rgb;
        latent = std::move(value);
        width = image.width;
        height = image.height;
        return latent;
    }
};

inline Image center_crop(const Image& image) {
    const int w = image.width/16*16, h = image.height/16*16;
    (void)IdeogramGeometry(w,h);
    const int x = (image.width-w)/2, y = (image.height-h)/2;
    Image crop{h,w,std::vector<float>(h*w*3)};
    for (int i = 0; i < h; ++i)
        std::copy_n(image.rgb.data()+((y+i)*image.width+x)*3,w*3,crop.rgb.data()+i*w*3);
    return crop;
}

// Flux2 VAE packs channels before batch normalization. Comfy's model
// adapter then applies the Ideogram affine in FP32, before patch packing.
inline std::vector<float> pack_vae(std::span<const uint16_t> means, const SafetensorsStore& vae,
                                  std::span<const float> scale, std::span<const float> shift,
                                  int width, int height) {
    const IdeogramGeometry shape(width,height);
    if (means.size() != shape.latent_elements() || scale.size() != 128 || shift.size() != 128)
        throw std::invalid_argument("invalid VAE encoder dimensions");
    auto stats = [&](const char* name) {
        const auto& t = vae.get(name);
        std::array<float,128> result;
        if (t.dtype != "F32" || t.shape != Shape{128} || t.nbytes != sizeof(result))
            throw std::invalid_argument("invalid VAE batch statistics");
        std::memcpy(result.data(),t.data,sizeof(result));
        for (auto& value : result) value = from_bf16(f32_to_bf16_rn(value));
        return result;
    };
    const auto mean = stats("bn.running_mean"), var = stats("bn.running_var");
    std::array<float,128> inv;
    for (int k = 0; k < 128; ++k) inv[k] = 1/std::sqrt(var[k] + 1e-4f);
    std::vector<float> result(means.size());
    const int w = width/16;
    for (int y = 0; y < height/8; ++y)
        for (int x = 0; x < width/8; ++x) {
            const int row = (y/2)*w+x/2, patch = (y%2)*2+x%2;
            for (int c = 0; c < 32; ++c) {
                const int k = c*4+patch;
                const float v = from_bf16(means[(y*2*w+x)*32+c]);
                const float z = from_bf16(f32_to_bf16_rn((v-mean[k])*inv[k]));
                const float value = std::fma(z,scale[k],shift[k]);
                if (!std::isfinite(value)) throw std::invalid_argument("nonfinite reference latent");
                result[row*128+patch*32+c] = value;
            }
        }
    return result;
}

struct ReferenceTokens {
    std::vector<std::array<int,2>> grids;
    std::vector<uint16_t> features;
    int rows() const { return int(features.size()/512); }

    // One /32 reference token joins four /16 cells. The reference
    // implementation pads the last cell of an odd grid circularly.
    void append(std::span<const float> latent, int width, int height) {
        const int w = width/16, h = height/16, rw = (w+1)/2, rh = (h+1)/2;
        if (latent.size() != IdeogramGeometry(width,height).latent_elements() || rows()+rw*rh > 20480)
            throw std::invalid_argument("invalid reference layout or over 20480 reference tokens");
        grids.push_back({rh,rw});
        features.reserve(features.size()+rh*rw*512);
        for (int gy = 0; gy < rh; ++gy)
            for (int gx = 0; gx < rw; ++gx)
                for (int y = 0; y < 4; ++y)
                    for (int x = 0; x < 4; ++x) {
                        const int cell = ((gy*2+y/2)%h)*w+(gx*2+x/2)%w;
                        const int patch = (y%2)*2+x%2;
                        for (int c = 0; c < 32; ++c)
                            features.push_back(f32_to_bf16_rn(latent[cell*128+patch*32+c]));
                    }
    }
};

inline std::vector<IdeogramGeometry::Position> positions(const IdeogramGeometry& shape, int text,
                                                         const ReferenceTokens& refs) {
    auto output = shape.positions(text);
    std::vector<IdeogramGeometry::Position> ref;
    int start = text;
    for (const auto& [h,w] : refs.grids) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                ref.push_back({start,start+y,start+x});
        start += std::max(h,w)+1;
    }
    output.insert(output.begin()+text,ref.begin(),ref.end());
    return output;
}
} // namespace xe2::imagegen
