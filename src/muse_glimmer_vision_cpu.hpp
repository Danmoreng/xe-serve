// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace xe2 {
namespace muse_vision {

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint64_t fnv1a64(const uint8_t* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::pair<int, int> smart_resize(int height, int width, int factor, int max_tokens) {
    if (height <= 0 || width <= 0 || factor <= 0 || max_tokens <= 0) {
        throw std::invalid_argument("muse_vision::smart_resize: dimensions, factor, and max_tokens must be > 0");
    }
    double ideal_h = static_cast<double>(height) / factor;
    double ideal_w = static_cast<double>(width) / factor;
    const double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
    if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
        ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }
    std::vector<std::pair<int, int>> cands;
    cands.reserve(4);
    for (int ph : {static_cast<int>(std::floor(ideal_h)), static_cast<int>(std::ceil(ideal_h))}) {
        for (int pw : {static_cast<int>(std::floor(ideal_w)), static_cast<int>(std::ceil(ideal_w))}) {
            if (ph < 1 || pw < 1 || static_cast<int64_t>(ph) * pw > max_tokens) continue;
            const std::pair<int, int> p{ph, pw};
            if (std::find(cands.begin(), cands.end(), p) == cands.end()) cands.push_back(p);
        }
    }
    if (cands.empty()) {
        cands.emplace_back(std::max(1, static_cast<int>(std::lround(ideal_h))),
                           std::max(1, static_cast<int>(std::lround(ideal_w))));
    }
    const double orig_ar = static_cast<double>(height) / width;
    std::pair<int, int> best = cands[0];
    double best_err = std::fabs(static_cast<double>(best.first) / best.second - orig_ar);
    for (size_t i = 1; i < cands.size(); ++i) {
        const double err = std::fabs(static_cast<double>(cands[i].first) / cands[i].second - orig_ar);
        if (err < best_err) { best_err = err; best = cands[i]; }
    }
    return {best.first * factor, best.second * factor};
}

namespace detail {
inline double lanczos3_kernel(double x) noexcept {
    constexpr double kPi = 3.14159265358979323846;
    const double ax = std::fabs(x);
    if (ax < 1e-7) return 1.0;
    if (ax >= 3.0) return 0.0;
    const double pix = kPi * ax, pix3 = pix / 3.0;
    return (std::sin(pix) / pix) * (std::sin(pix3) / pix3);
}

struct LanczosAxis {
    int ksize = 0;
    std::vector<int> bounds;    // [dst_len * 2] = (xmin, count)
    std::vector<float> weights; // [dst_len * ksize]
};

inline LanczosAxis build_lanczos3_axis(int src_len, int dst_len) {
    LanczosAxis ax;
    const double scale = static_cast<double>(src_len) / dst_len;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 3.0 * filter_scale;
    ax.ksize = static_cast<int>(std::ceil(support)) * 2 + 2;
    ax.bounds.resize(static_cast<size_t>(dst_len) * 2u);
    ax.weights.assign(static_cast<size_t>(dst_len) * ax.ksize, 0.0f);
    for (int i = 0; i < dst_len; ++i) {
        const double center = (i + 0.5) * scale;
        const int xmin = std::max(0, static_cast<int>(std::floor(center - support)));
        const int xmax = std::min(src_len, static_cast<int>(std::ceil(center + support)));
        const int count = std::min(ax.ksize, std::max(1, xmax - xmin));
        ax.bounds[static_cast<size_t>(i) * 2u + 0u] = xmin;
        ax.bounds[static_cast<size_t>(i) * 2u + 1u] = count;
        double wsum = 0.0;
        float* wrow = ax.weights.data() + static_cast<size_t>(i) * ax.ksize;
        for (int j = 0; j < count; ++j) {
            const double w = lanczos3_kernel(((xmin + j + 0.5) - center) / filter_scale);
            wrow[j] = static_cast<float>(w);
            wsum += w;
        }
        if (wsum != 0.0) {
            const float inv = static_cast<float>(1.0 / wsum);
            for (int j = 0; j < count; ++j) wrow[j] *= inv;
        } else {
            wrow[0] = 1.0f;
        }
    }
    return ax;
}
} // namespace detail

inline void resize_rgb_lanczos3(const uint8_t* src, int src_w, int src_h, int dst_w, int dst_h,
                                std::vector<float>& dst_rgb_01) {
    if (!src || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        throw std::invalid_argument("muse_vision::resize_rgb_lanczos3: invalid dimensions or null source");
    }
    const size_t dst_elems = static_cast<size_t>(dst_h) * dst_w * 3u;
    dst_rgb_01.resize(dst_elems);
    constexpr float kInv255 = 1.0f / 255.0f;
    if (src_w == dst_w && src_h == dst_h) {
        for (size_t i = 0; i < dst_elems; ++i) dst_rgb_01[i] = static_cast<float>(src[i]) * kInv255;
        return;
    }
    const detail::LanczosAxis ax_x = detail::build_lanczos3_axis(src_w, dst_w);
    const detail::LanczosAxis ax_y = detail::build_lanczos3_axis(src_h, dst_h);
    std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3u);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3u;
        float* trow = tmp.data() + static_cast<size_t>(y) * dst_w * 3u;
        for (int x = 0; x < dst_w; ++x) {
            const int xmin = ax_x.bounds[static_cast<size_t>(x) * 2u], cnt = ax_x.bounds[static_cast<size_t>(x) * 2u + 1u];
            const float* w = ax_x.weights.data() + static_cast<size_t>(x) * ax_x.ksize;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int j = 0; j < cnt; ++j) {
                const uint8_t* px = srow + static_cast<size_t>(xmin + j) * 3u;
                const float wj = w[j];
                r += wj * px[0]; g += wj * px[1]; b += wj * px[2];
            }
            trow[static_cast<size_t>(x) * 3u + 0u] = r;
            trow[static_cast<size_t>(x) * 3u + 1u] = g;
            trow[static_cast<size_t>(x) * 3u + 2u] = b;
        }
    }
    for (int y = 0; y < dst_h; ++y) {
        const int ymin = ax_y.bounds[static_cast<size_t>(y) * 2u], cnt = ax_y.bounds[static_cast<size_t>(y) * 2u + 1u];
        const float* w = ax_y.weights.data() + static_cast<size_t>(y) * ax_y.ksize;
        float* drow = dst_rgb_01.data() + static_cast<size_t>(y) * dst_w * 3u;
        for (int x = 0; x < dst_w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int j = 0; j < cnt; ++j) {
                const float* tpx = tmp.data() + (static_cast<size_t>(ymin + j) * dst_w + x) * 3u;
                const float wj = w[j];
                r += wj * tpx[0]; g += wj * tpx[1]; b += wj * tpx[2];
            }
            drow[static_cast<size_t>(x) * 3u + 0u] = std::clamp(r * kInv255, 0.0f, 1.0f);
            drow[static_cast<size_t>(x) * 3u + 1u] = std::clamp(g * kInv255, 0.0f, 1.0f);
            drow[static_cast<size_t>(x) * 3u + 2u] = std::clamp(b * kInv255, 0.0f, 1.0f);
        }
    }
}

inline void patchify_rgb_bf16_norm(const float* rgb_01, int target_h, int target_w, int patch_size,
                                   int temporal_patch_size, int pad_k_to,
                                   const float mean[3], const float inv_std[3],
                                   std::vector<uint16_t>& out_patches_bf16) {
    if (!rgb_01 || target_h <= 0 || target_w <= 0 || patch_size <= 0 || temporal_patch_size <= 0 ||
        (target_h % patch_size) != 0 || (target_w % patch_size) != 0) {
        throw std::invalid_argument("muse_vision::patchify_rgb_bf16: invalid image or patch dimensions");
    }
    const int grid_h = target_h / patch_size, grid_w = target_w / patch_size;
    const int frame_k = 3 * patch_size * patch_size;
    const int row_k = std::max(temporal_patch_size * frame_k, pad_k_to);
    out_patches_bf16.assign(static_cast<size_t>(grid_h) * grid_w * row_k, static_cast<uint16_t>(0));
    for (int gh = 0; gh < grid_h; ++gh) {
        for (int gw = 0; gw < grid_w; ++gw) {
            uint16_t* dst = out_patches_bf16.data() + static_cast<size_t>(gh * grid_w + gw) * row_k;
            for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < patch_size; ++py) {
                    const int sy = gh * patch_size + py;
                    for (int px = 0; px < patch_size; ++px) {
                        const float v = rgb_01[(static_cast<size_t>(sy) * target_w + gw * patch_size + px) * 3u + c];
                        dst[(c * patch_size + py) * patch_size + px] = f32_to_bf16((v - mean[c]) * inv_std[c]);
                    }
                }
            }
            for (int t = 1; t < temporal_patch_size; ++t) {
                std::memcpy(dst + static_cast<size_t>(t) * frame_k, dst, static_cast<size_t>(frame_k) * 2u);
            }
        }
    }
}

inline void patchify_rgb_bf16(const float* rgb_01, int target_h, int target_w, int patch_size,
                              int temporal_patch_size, int pad_k_to, std::vector<uint16_t>& out_patches_bf16) {
    const float mean[3] = {0.5f, 0.5f, 0.5f}, inv_std[3] = {2.0f, 2.0f, 2.0f};
    patchify_rgb_bf16_norm(rgb_01, target_h, target_w, patch_size, temporal_patch_size, pad_k_to,
                           mean, inv_std, out_patches_bf16);
}

// Matches transformers 5.15 MuseGlimmerVisionPatchEmbedder.forward:
// get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]], side, bilinear, align_corners=False, zeros).
inline void build_bilinear_pos_weights(int grid_h, int grid_w, int side,
                                       std::vector<int32_t>& idx4, std::vector<float>& w4) {
    if (grid_h <= 0 || grid_w <= 0 || side <= 0) {
        throw std::invalid_argument("muse_vision::build_bilinear_pos_weights: invalid grid or side");
    }
    const int eff_h = grid_w, eff_w = grid_h, n_patches = eff_h * eff_w;
    idx4.resize(static_cast<size_t>(n_patches) * 4u);
    w4.resize(static_cast<size_t>(n_patches) * 4u);
    const float scale_h = static_cast<float>(side) / eff_h, scale_w = static_cast<float>(side) / eff_w;
    for (int p = 0; p < n_patches; ++p) {
        const float h_src = (static_cast<float>(p / eff_w) + 0.5f) * scale_h - 0.5f;
        const float w_src = (static_cast<float>(p % eff_w) + 0.5f) * scale_w - 0.5f;
        const int hf = static_cast<int>(std::floor(h_src)), hc = hf + 1;
        const int wf = static_cast<int>(std::floor(w_src)), wc = wf + 1;
        const float hfrac = h_src - hf, wfrac = w_src - wf;
        const float wh0 = (hf >= 0 && hf < side) ? (1.0f - hfrac) : 0.0f;
        const float wh1 = (hc >= 0 && hc < side) ? hfrac : 0.0f;
        const float ww0 = (wf >= 0 && wf < side) ? (1.0f - wfrac) : 0.0f;
        const float ww1 = (wc >= 0 && wc < side) ? wfrac : 0.0f;
        const int ch0 = std::clamp(hf, 0, side - 1), ch1 = std::clamp(hc, 0, side - 1);
        const int cw0 = std::clamp(wf, 0, side - 1), cw1 = std::clamp(wc, 0, side - 1);
        const size_t b = static_cast<size_t>(p) * 4u;
        idx4[b + 0u] = ch0 * side + cw0; w4[b + 0u] = wh0 * ww0;
        idx4[b + 1u] = ch0 * side + cw1; w4[b + 1u] = wh0 * ww1;
        idx4[b + 2u] = ch1 * side + cw0; w4[b + 2u] = wh1 * ww0;
        idx4[b + 3u] = ch1 * side + cw1; w4[b + 3u] = wh1 * ww1;
    }
}

inline void build_window_index(int grid_h, int grid_w, int window_patches,
                               std::vector<int32_t>& window_index, std::vector<int32_t>& reverse_index,
                               std::vector<int32_t>& cu_window_seqlens) {
    if (grid_h <= 0 || grid_w <= 0 || window_patches <= 0) {
        throw std::invalid_argument("muse_vision::build_window_index: invalid grid or window_patches");
    }
    const int n_patches = grid_h * grid_w;
    window_index.clear(); window_index.reserve(static_cast<size_t>(n_patches));
    cu_window_seqlens.clear(); cu_window_seqlens.push_back(0);
    const int num_wh = (grid_h + window_patches - 1) / window_patches;
    const int num_ww = (grid_w + window_patches - 1) / window_patches;
    for (int wh = 0; wh < num_wh; ++wh) {
        const int r0 = wh * window_patches, r1 = std::min(grid_h, r0 + window_patches);
        for (int ww = 0; ww < num_ww; ++ww) {
            const int c0 = ww * window_patches, c1 = std::min(grid_w, c0 + window_patches);
            for (int r = r0; r < r1; ++r)
                for (int c = c0; c < c1; ++c) window_index.push_back(r * grid_w + c);
            cu_window_seqlens.push_back(static_cast<int32_t>(window_index.size()));
        }
    }
    reverse_index.assign(static_cast<size_t>(n_patches), 0);
    for (int i = 0; i < n_patches; ++i) reverse_index[static_cast<size_t>(window_index[i])] = i;
}

inline void build_vision_rope_cos_sin(int grid_h, int grid_w, const std::vector<int32_t>& window_index,
                                      int head_dim, float rope_theta,
                                      std::vector<float>& cos_out, std::vector<float>& sin_out) {
    if (grid_h <= 0 || grid_w <= 0 || head_dim <= 0 || (head_dim % 4) != 0 || !(rope_theta > 0.0f) ||
        static_cast<int>(window_index.size()) != grid_h * grid_w) {
        throw std::invalid_argument("muse_vision::build_vision_rope_cos_sin: invalid dimensions");
    }
    const int spatial_dim = head_dim / 2, n_freq = spatial_dim / 2;
    std::vector<float> inv_freq(static_cast<size_t>(n_freq));
    for (int k = 0; k < n_freq; ++k) {
        inv_freq[k] = static_cast<float>(1.0 / std::pow(static_cast<double>(rope_theta),
                                                        static_cast<double>(2 * k) / spatial_dim));
    }
    const size_t n_patches = window_index.size();
    cos_out.resize(n_patches * head_dim);
    sin_out.resize(n_patches * head_dim);
    for (size_t i = 0; i < n_patches; ++i) {
        const int orig = window_index[i];
        const float h_id = static_cast<float>(orig / grid_w + 1);
        const float w_id = static_cast<float>(orig % grid_w + 1);
        float* cp = cos_out.data() + i * head_dim;
        float* sp = sin_out.data() + i * head_dim;
        for (int k = 0; k < n_freq; ++k) {
            const float aw = w_id * inv_freq[k], ah = h_id * inv_freq[k];
            const float cw = std::cos(aw), sw = std::sin(aw), ch = std::cos(ah), sh = std::sin(ah);
            cp[k] = cp[spatial_dim + k] = cw;
            sp[k] = sp[spatial_dim + k] = sw;
            cp[n_freq + k] = cp[spatial_dim + n_freq + k] = ch;
            sp[n_freq + k] = sp[spatial_dim + n_freq + k] = sh;
        }
    }
}

// Prefix-cache key: replaces each image's <|patch|> run with negative IDs from its digest and patch index.
// spans[i] = {prompt_pos, num_tokens}.
inline std::vector<int> cache_key_prompt(const std::vector<int>& prompt,
                                         const std::vector<std::pair<int, int>>& spans,
                                         const std::vector<uint64_t>& image_digests) {
    if (spans.size() != image_digests.size()) {
        throw std::invalid_argument("muse_vision::cache_key_prompt: span/digest count mismatch");
    }
    std::vector<int> key = prompt;
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto [pos, count] = spans[i];
        if (pos < 0 || count < 0 || (size_t)pos + (size_t)count > prompt.size()) {
            throw std::invalid_argument("muse_vision::cache_key_prompt: image span outside prompt");
        }
        for (int k = 0; k < count; ++k) {
            uint64_t x = image_digests[i] ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(k + 1));
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33;
            key[(size_t)pos + (size_t)k] = -1 - (int)(x & 0x3FFFFFFFULL);
        }
    }
    return key;
}

} // namespace muse_vision
} // namespace xe2
