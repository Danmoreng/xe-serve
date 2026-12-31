// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen4_vision.hpp"
#include "host_util.hpp"
#include "platform_compat.hpp"
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "env_num.hpp"
#include "json_mini.hpp"
#include "qwen4_exl3.hpp"
#include "webp_dynload.hpp"
#include "vision_sidecar.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <sys/stat.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "../third_party/stb_image.h"
#pragma GCC diagnostic pop

namespace xe2 {

namespace vision {

uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u); // quiet NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

VisionSidecar::ImageSpec qwen4_sidecar_spec(const Qwen4VisionConfig& cfg) {
    VisionSidecar::ImageSpec spec;
    spec.model = VisionSidecar::ImageSpec::Model::Qwen4;
    spec.patch_size = cfg.patch_size;
    spec.merge_size = cfg.spatial_merge_size;
    spec.temporal_patch_size = cfg.temporal_patch_size;
    spec.min_pixels = cfg.min_pixels;
    spec.max_pixels = cfg.max_pixels;
    return spec;
}

bool decode_image_rgb(const uint8_t* bytes, size_t len, int& out_w, int& out_h,
                      std::vector<uint8_t>& out_rgb, std::string& err) {
    if (!bytes || len == 0 || len > (size_t)INT32_MAX) {
        err = "Empty or oversized image buffer";
        return false;
    }
    bool webp_handled = false;
    if (webp::decode_webp_rgb_if_magic(bytes, len, out_w, out_h, out_rgb, webp_handled, err)) {
        return true;
    }
    if (webp_handled) {
        return false;
    }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(bytes, (int)len, &w, &h, &comp)) {
        const char* reason = stbi_failure_reason();
        err = std::string("Unsupported or corrupt image: ") + (reason ? reason : "decode failed");
        return false;
    }
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || (int64_t)w * (int64_t)h > 64LL * 1024LL * 1024LL) {
        err = "Image dimensions out of safe bounds (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    int dec_w = 0, dec_h = 0, dec_comp = 0;
    unsigned char* rgb = stbi_load_from_memory(bytes, (int)len, &dec_w, &dec_h, &dec_comp, 3);
    if (!rgb) {
        const char* reason = stbi_failure_reason();
        err = std::string("Failed to decode image: ") + (reason ? reason : "unknown error");
        return false;
    }
    out_w = dec_w;
    out_h = dec_h;
    out_rgb.assign(rgb, rgb + (size_t)dec_w * (size_t)dec_h * 3u);
    stbi_image_free(rgb);
    return true;
}

bool smart_resize(int height, int width, int factor, int min_pixels, int max_pixels,
                  int& out_h, int& out_w, std::string& err) {
    if (height <= 0 || width <= 0 || factor <= 0) {
        err = "Invalid image dimensions for smart_resize";
        return false;
    }
    double aspect = (double)std::max(height, width) / (double)std::min(height, width);
    if (aspect > 200.0) {
        err = "Image aspect ratio exceeds 200:1 limit";
        return false;
    }
    // std::nearbyint uses round-half-to-even under default FE_TONEAREST, matching Python round().
    int64_t h_bar = (int64_t)std::nearbyint((double)height / (double)factor) * factor;
    int64_t w_bar = (int64_t)std::nearbyint((double)width / (double)factor) * factor;
    if (h_bar * w_bar > (int64_t)max_pixels) {
        double beta = std::sqrt(((double)height * (double)width) / (double)max_pixels);
        h_bar = std::max<int64_t>(factor, (int64_t)std::floor((double)height / beta / (double)factor) * factor);
        w_bar = std::max<int64_t>(factor, (int64_t)std::floor((double)width / beta / (double)factor) * factor);
    } else if (h_bar * w_bar < (int64_t)min_pixels) {
        double beta = std::sqrt((double)min_pixels / ((double)height * (double)width));
        h_bar = (int64_t)std::ceil((double)height * beta / (double)factor) * factor;
        w_bar = (int64_t)std::ceil((double)width * beta / (double)factor) * factor;
    }
    if (h_bar < factor) h_bar = factor;
    if (w_bar < factor) w_bar = factor;
    out_h = (int)h_bar;
    out_w = (int)w_bar;
    return true;
}

namespace {
inline float cubic_weight_keys(float x) {
    // Keys bicubic filter (a = -0.75, matching torchvision / PIL bicubic)
    constexpr float a = -0.75f;
    float ax = std::fabs(x);
    if (ax <= 1.0f) {
        return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
    }
    if (ax < 2.0f) {
        return ((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a;
    }
    return 0.0f;
}

struct AxisCoeffs {
    int ksize = 0;
    std::vector<int> bounds;  // [dst_len * 2] = (xmin, count)
    std::vector<float> weights; // [dst_len * ksize]
};

AxisCoeffs build_bicubic_axis(int src_len, int dst_len) {
    AxisCoeffs ac;
    float scale = (float)src_len / (float)dst_len;
    float filter_scale = std::max(scale, 1.0f);
    float support = 2.0f * filter_scale;
    int ksize = (int)std::ceil(support) * 2 + 1;
    ac.ksize = ksize;
    ac.bounds.resize((size_t)dst_len * 2u);
    ac.weights.assign((size_t)dst_len * (size_t)ksize, 0.0f);

    for (int i = 0; i < dst_len; ++i) {
        float center = ((float)i + 0.5f) * scale;
        int xmin = std::max(0, (int)std::floor(center - support + 0.5f));
        int xmax = std::min(src_len, (int)std::ceil(center + support + 0.5f));
        int count = std::max(1, xmax - xmin);
        if (count > ksize) count = ksize;
        ac.bounds[(size_t)i * 2u + 0] = xmin;
        ac.bounds[(size_t)i * 2u + 1] = count;

        float wsum = 0.0f;
        float* wrow = ac.weights.data() + (size_t)i * (size_t)ksize;
        for (int j = 0; j < count; ++j) {
            float dist = (((float)(xmin + j) + 0.5f) - center) / filter_scale;
            float w = cubic_weight_keys(dist);
            wrow[j] = w;
            wsum += w;
        }
        if (wsum != 0.0f) {
            float inv = 1.0f / wsum;
            for (int j = 0; j < count; ++j) wrow[j] *= inv;
        } else {
            wrow[0] = 1.0f;
        }
    }
    return ac;
}
} // namespace

void resize_rgb_bicubic(const uint8_t* src, int src_w, int src_h,
                        int dst_w, int dst_h, std::vector<uint8_t>& dst) {
    dst.resize((size_t)dst_w * (size_t)dst_h * 3u);
    if (src_w == dst_w && src_h == dst_h) {
        std::memcpy(dst.data(), src, dst.size());
        return;
    }
    // Separable horizontal -> vertical Keys bicubic with antialias on downsample
    AxisCoeffs ax_x = build_bicubic_axis(src_w, dst_w);
    AxisCoeffs ax_y = build_bicubic_axis(src_h, dst_h);

    std::vector<float> tmp((size_t)src_h * (size_t)dst_w * 3u);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* srow = src + (size_t)y * (size_t)src_w * 3u;
        float* trow = tmp.data() + (size_t)y * (size_t)dst_w * 3u;
        for (int x = 0; x < dst_w; ++x) {
            int xmin = ax_x.bounds[(size_t)x * 2u + 0];
            int cnt  = ax_x.bounds[(size_t)x * 2u + 1];
            const float* w = ax_x.weights.data() + (size_t)x * (size_t)ax_x.ksize;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int j = 0; j < cnt; ++j) {
                const uint8_t* px = srow + (size_t)(xmin + j) * 3u;
                float wj = w[j];
                r += wj * (float)px[0];
                g += wj * (float)px[1];
                b += wj * (float)px[2];
            }
            trow[(size_t)x * 3u + 0] = r;
            trow[(size_t)x * 3u + 1] = g;
            trow[(size_t)x * 3u + 2] = b;
        }
    }
    for (int y = 0; y < dst_h; ++y) {
        int ymin = ax_y.bounds[(size_t)y * 2u + 0];
        int cnt  = ax_y.bounds[(size_t)y * 2u + 1];
        const float* w = ax_y.weights.data() + (size_t)y * (size_t)ax_y.ksize;
        uint8_t* drow = dst.data() + (size_t)y * (size_t)dst_w * 3u;
        for (int x = 0; x < dst_w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int j = 0; j < cnt; ++j) {
                const float* tpx = tmp.data() + ((size_t)(ymin + j) * (size_t)dst_w + (size_t)x) * 3u;
                float wj = w[j];
                r += wj * tpx[0];
                g += wj * tpx[1];
                b += wj * tpx[2];
            }
            auto clamp_u8 = [](float v) -> uint8_t {
                int iv = (int)std::lround(v);
                if (iv < 0) return 0;
                if (iv > 255) return 255;
                return (uint8_t)iv;
            };
            drow[(size_t)x * 3u + 0] = clamp_u8(r);
            drow[(size_t)x * 3u + 1] = clamp_u8(g);
            drow[(size_t)x * 3u + 2] = clamp_u8(b);
        }
    }
}

void build_vision_patches_bf16(const uint8_t* rgb, int h, int w, const Qwen4VisionConfig& cfg,
                               int& out_grid_h, int& out_grid_w,
                               std::vector<uint16_t>& out_patches_bf16,
                               std::vector<float>* out_patches_f32) {
    const int ps = cfg.patch_size;
    const int ms = cfg.spatial_merge_size;
    const int tp = cfg.temporal_patch_size;
    const int ch = cfg.in_channels;
    if ((h % (ps * ms)) != 0 || (w % (ps * ms)) != 0) {
        throw std::runtime_error("build_vision_patches_bf16: image dimensions must be multiples of patch_size*merge_size");
    }
    const int grid_h = h / ps;
    const int grid_w = w / ps;
    const int blocks_h = grid_h / ms;
    const int blocks_w = grid_w / ms;
    const int n_patches = grid_h * grid_w;
    const int patch_dim = ch * tp * ps * ps; // 3 * 2 * 16 * 16 = 1536

    out_grid_h = grid_h;
    out_grid_w = grid_w;
    out_patches_bf16.resize((size_t)n_patches * (size_t)patch_dim);
    if (out_patches_f32) out_patches_f32->resize((size_t)n_patches * (size_t)patch_dim);

    // Exact match to Qwen2VLImageProcessorFast.patchify:
    //   [bh, bw, mh, mw, C, T, py, px]
    // Normalized: (px / 255.0 - 0.5) / 0.5 = px * (1/255 * 2) - 1.0
    const float inv255 = 1.0f / 255.0f;
    int p_idx = 0;
    for (int bh = 0; bh < blocks_h; ++bh) {
        for (int bw = 0; bw < blocks_w; ++bw) {
            for (int mh = 0; mh < ms; ++mh) {
                for (int mw = 0; mw < ms; ++mw) {
                    const int y0 = (bh * ms + mh) * ps;
                    const int x0 = (bw * ms + mw) * ps;
                    uint16_t* dst_b = out_patches_bf16.data() + (size_t)p_idx * (size_t)patch_dim;
                    float* dst_f = out_patches_f32 ? (out_patches_f32->data() + (size_t)p_idx * (size_t)patch_dim) : nullptr;
                    for (int c = 0; c < ch; ++c) {
                        for (int py = 0; py < ps; ++py) {
                            const uint8_t* row_ptr = rgb + ((size_t)(y0 + py) * (size_t)w + (size_t)x0) * 3u;
                            for (int px = 0; px < ps; ++px) {
                                float norm = (row_ptr[px * 3 + c] * inv255 - 0.5f) * 2.0f;
                                uint16_t bf = f32_to_bf16_host(norm);
                                for (int t = 0; t < tp; ++t) {
                                    int k = (((c * tp + t) * ps + py) * ps) + px;
                                    dst_b[k] = bf;
                                    if (dst_f) dst_f[k] = norm;
                                }
                            }
                        }
                    }
                    ++p_idx;
                }
            }
        }
    }
}

bool compute_mrope_positions_sparse(const std::vector<int32_t>& prompt_ids,
                                    const std::vector<std::pair<int, int>>& image_grids_hw,
                                    const std::vector<std::vector<int32_t>>& sparse_tile_ids,
                                    Qwen4MRoPEPlan& out_plan,
                                    std::string& err,
                                    int32_t image_token_id,
                                    int spatial_merge_size) {
    const size_t n = prompt_ids.size();
    out_plan.pos_t.assign(n, 0);
    out_plan.pos_h.assign(n, 0);
    out_plan.pos_w.assign(n, 0);
    out_plan.mrope_delta = 0;
    if (n == 0) return true;

    size_t img_idx = 0;
    int32_t current_pos = 0;
    int32_t max_pos = 0;
    size_t i = 0;
    while (i < n) {
        if (prompt_ids[i] != image_token_id) {
            size_t j = i;
            while (j < n && prompt_ids[j] != image_token_id) {
                out_plan.pos_t[j] = current_pos;
                out_plan.pos_h[j] = current_pos;
                out_plan.pos_w[j] = current_pos;
                if (current_pos > max_pos) max_pos = current_pos;
                ++current_pos;
                ++j;
            }
            i = j;
        } else {
            size_t j = i;
            while (j < n && prompt_ids[j] == image_token_id) ++j;
            const size_t run_len = j - i;
            if (img_idx >= image_grids_hw.size()) {
                err = "Prompt contains more <|image_pad|> spans than provided images";
                return false;
            }
            const int gh = image_grids_hw[img_idx].first;
            const int gw = image_grids_hw[img_idx].second;
            if (gh <= 0 || gw <= 0 || (gh % spatial_merge_size) != 0 || (gw % spatial_merge_size) != 0) {
                err = "Invalid image grid_hw for M-RoPE";
                return false;
            }
            const int llm_h = gh / spatial_merge_size;
            const int llm_w = gw / spatial_merge_size;
            const int total_tiles = llm_h * llm_w;
            const bool is_sparse = (img_idx < sparse_tile_ids.size() && !sparse_tile_ids[img_idx].empty());
            if (!is_sparse) {
                const size_t expected = (size_t)total_tiles;
                if (run_len != expected) {
                    err = "Image pad token count (" + std::to_string(run_len) +
                          ") does not match merged grid (" + std::to_string(expected) + ")";
                    return false;
                }
                for (int r = 0; r < llm_h; ++r) {
                    for (int c = 0; c < llm_w; ++c) {
                        size_t idx = i + (size_t)r * (size_t)llm_w + (size_t)c;
                        int32_t pt = current_pos;
                        int32_t ph = current_pos + r;
                        int32_t pw = current_pos + c;
                        out_plan.pos_t[idx] = pt;
                        out_plan.pos_h[idx] = ph;
                        out_plan.pos_w[idx] = pw;
                        max_pos = std::max({max_pos, pt, ph, pw});
                    }
                }
            } else {
                const auto& tids = sparse_tile_ids[img_idx];
                if (run_len != tids.size()) {
                    err = "Sparse image pad token count (" + std::to_string(run_len) +
                          ") does not match sparse tile list (" + std::to_string(tids.size()) + ")";
                    return false;
                }
                for (size_t k = 0; k < tids.size(); ++k) {
                    const int tid = tids[k];
                    if (tid < 0 || tid >= total_tiles) {
                        err = "Sparse tile ID out of bounds (" + std::to_string(tid) +
                              " vs " + std::to_string(total_tiles) + ")";
                        return false;
                    }
                    const int r = tid / llm_w;
                    const int c = tid % llm_w;
                    const size_t idx = i + k;
                    const int32_t pt = current_pos;
                    const int32_t ph = current_pos + r;
                    const int32_t pw = current_pos + c;
                    out_plan.pos_t[idx] = pt;
                    out_plan.pos_h[idx] = ph;
                    out_plan.pos_w[idx] = pw;
                    max_pos = std::max({max_pos, pt, ph, pw});
                }
                // Preserve exact full-frame spatial coordinate extent for subsequent text/frames.
                max_pos = std::max(max_pos, current_pos + std::max(llm_h, llm_w) - 1);
            }
            current_pos += std::max(llm_h, llm_w);
            ++img_idx;
            i = j;
        }
    }
    if (img_idx != image_grids_hw.size()) {
        err = "Provided image count (" + std::to_string(image_grids_hw.size()) +
              ") does not match <|image_pad|> spans in prompt (" + std::to_string(img_idx) + ")";
        return false;
    }
    out_plan.mrope_delta = max_pos + 1 - (int32_t)n;
    return true;
}

bool compute_mrope_positions(const std::vector<int32_t>& prompt_ids,
                             const std::vector<std::pair<int, int>>& image_grids_hw,
                             Qwen4MRoPEPlan& out_plan,
                             std::string& err,
                             int32_t image_token_id,
                             int spatial_merge_size) {
    static const std::vector<std::vector<int32_t>> kEmptySparse;
    return compute_mrope_positions_sparse(prompt_ids, image_grids_hw, kEmptySparse,
                                          out_plan, err, image_token_id, spatial_merge_size);
}

namespace {
bool path_exists(const std::string& p, bool& is_dir) {
    struct stat st{};
    if (stat(p.c_str(), &st) != 0) return false;
    is_dir = S_ISDIR(st.st_mode);
    return true;
}
} // namespace

std::string discover_vision_weights_path(const std::string& model_dir,
                                         const std::string& explicit_vision_path) {
    bool is_dir = false;
    if (!explicit_vision_path.empty()) {
        if (!path_exists(explicit_vision_path, is_dir)) {
            throw std::runtime_error("Fail-closed: --vision path does not exist: " + explicit_vision_path);
        }
        return explicit_vision_path;
    }
    if (model_dir.empty()) return "";
    // 1. Standalone qwen4_vision.safetensors inside model_dir
    std::string sidecar = model_dir + "/qwen4_vision.safetensors";
    if (path_exists(sidecar, is_dir) && !is_dir) {
        return sidecar;
    }
    // 2. Check model.safetensors.index.json for model.visual.* tensors
    std::ifstream idx_in(model_dir + "/model.safetensors.index.json");
    if (idx_in) {
        std::string txt((std::istreambuf_iterator<char>(idx_in)), std::istreambuf_iterator<char>());
        if (txt.find("\"model.visual.patch_embed.proj.weight\"") != std::string::npos) {
            return model_dir;
        }
    }
    // 3. Single-file model.safetensors containing model.visual.*
    std::string single = model_dir + "/model.safetensors";
    if (path_exists(single, is_dir) && !is_dir) {
        try {
            SafetensorsStore probe;
            probe.open_file(single);
            if (probe.has("model.visual.patch_embed.proj.weight")) return single;
        } catch (...) {
        }
    }
    return "";
}

void open_vision_safetensors(SafetensorsStore& st, const std::string& vision_path) {
    bool is_dir = false;
    if (!path_exists(vision_path, is_dir)) {
        throw std::runtime_error("Fail-closed: vision weights path not found: " + vision_path);
    }
    if (!is_dir) {
        st.open_file(vision_path);
        return;
    }
    bool sub_dir = false;
    std::string sidecar = vision_path + "/qwen4_vision.safetensors";
    if (path_exists(sidecar, sub_dir) && !sub_dir) {
        st.open_file(sidecar);
        return;
    }
    st.open_dir(vision_path);
}

namespace {

inline int64_t vis_pad128(int64_t x) noexcept {
    return (x + 127) & ~int64_t{127};
}

inline bool vis_is_float_dtype(const std::string& dt) noexcept {
    return dt == "BF16" || dt == "F16" || dt == "F32";
}

inline bool vis_shape_matches_or_pad(const std::vector<int64_t>& actual,
                                     const std::vector<int64_t>& expected,
                                     bool allow_1d_pad128,
                                     bool allow_2d_pad128) {
    if (actual == expected) return true;
    if (allow_1d_pad128 && expected.size() == 1 && actual.size() == 1 &&
        actual[0] == vis_pad128(expected[0])) {
        return true;
    }
    if (allow_2d_pad128 && expected.size() == 2 && actual.size() == 2 &&
        actual[0] == vis_pad128(expected[0]) && actual[1] == vis_pad128(expected[1])) {
        return true;
    }
    return false;
}

void vis_read_f32_vec(const TensorView& tv, size_t n, std::vector<float>& out) {
    out.resize(n);
    if (tv.dtype == "F16") {
        const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = exl3_f16_to_f32(src[i]);
    } else if (tv.dtype == "BF16") {
        const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_host(src[i]);
    } else if (tv.dtype == "F32") {
        std::memcpy(out.data(), tv.data, n * sizeof(float));
    } else {
        throw std::runtime_error("Fail-closed: unsupported float tensor dtype " + tv.dtype);
    }
}

void vis_convert_row_to_bf16(const TensorView& tv, size_t src_off, size_t count, uint16_t* dst) {
    if (tv.dtype == "BF16") {
        const auto* src = reinterpret_cast<const uint16_t*>(tv.data) + src_off;
        std::memcpy(dst, src, count * sizeof(uint16_t));
    } else if (tv.dtype == "F16") {
        const auto* src = reinterpret_cast<const uint16_t*>(tv.data) + src_off;
        for (size_t i = 0; i < count; ++i) dst[i] = f32_to_bf16_host(exl3_f16_to_f32(src[i]));
    } else if (tv.dtype == "F32") {
        const auto* src = reinterpret_cast<const float*>(tv.data) + src_off;
        for (size_t i = 0; i < count; ++i) dst[i] = f32_to_bf16_host(src[i]);
    } else {
        throw std::runtime_error("Fail-closed: unsupported vision tensor dtype " + tv.dtype);
    }
}

bool vis_validate_exl3_linear(const SafetensorsStore& st, const std::string& base,
                              int64_t N, int64_t K, std::string& err) {
    if (st.has(base + ".mcg") || st.has(base + ".3inst")) {
        err = "Vision EXL3 tensor " + base + " uses unsupported codebook (only 'mul1' is supported)";
        return false;
    }
    if (!st.has(base + ".mul1")) {
        err = "Vision EXL3 tensor " + base + " missing .mul1 codebook marker (only 'mul1' is supported)";
        return false;
    }
    const TensorView& mul1 = st.get(base + ".mul1");
    if (mul1.dtype != "I32" || !(mul1.shape.empty() || (mul1.shape.size() == 1 && mul1.shape[0] == 1))) {
        err = "Vision EXL3 tensor " + base + ".mul1 invalid dtype/shape";
        return false;
    }
    const TensorView& tr = st.get(base + ".trellis");
    if (tr.dtype != "I16" && tr.dtype != "U16") {
        err = "Vision EXL3 tensor " + base + ".trellis expected I16/U16, got " + tr.dtype;
        return false;
    }
    if (tr.shape.size() != 3 || tr.shape[0] <= 0 || tr.shape[1] <= 0 || tr.shape[2] <= 0 || (tr.shape[2] % 8) != 0) {
        err = "Vision EXL3 tensor " + base + ".trellis invalid shape";
        return false;
    }
    const int bits2 = static_cast<int>(tr.shape[2] / 8);
    if (!exl3_valid_bits2(bits2)) {
        err = "Vision EXL3 tensor " + base + ".trellis unsupported bitrate (bits2=" + std::to_string(bits2) + ")";
        return false;
    }
    const int64_t full_K = tr.shape[0] * 16;
    const int64_t full_N = tr.shape[1] * 16;
    if (full_K != vis_pad128(K) || full_N != vis_pad128(N)) {
        err = "Vision EXL3 tensor " + base + ".trellis geometry mismatch (got " +
              std::to_string(full_K) + "x" + std::to_string(full_N) + ", expected " +
              std::to_string(vis_pad128(K)) + "x" + std::to_string(vis_pad128(N)) + ")";
        return false;
    }
    if (!st.has(base + ".suh") || !st.has(base + ".svh")) {
        err = "Vision EXL3 tensor " + base + " missing .suh or .svh";
        return false;
    }
    const TensorView& suh = st.get(base + ".suh");
    const TensorView& svh = st.get(base + ".svh");
    if (!vis_is_float_dtype(suh.dtype) || suh.shape != std::vector<int64_t>{full_K}) {
        err = "Vision EXL3 tensor " + base + ".suh invalid dtype/shape";
        return false;
    }
    if (!vis_is_float_dtype(svh.dtype) || svh.shape != std::vector<int64_t>{full_N}) {
        err = "Vision EXL3 tensor " + base + ".svh invalid dtype/shape";
        return false;
    }
    return true;
}

void vis_unpack_exl3_linear_bf16(const SafetensorsStore& st, const std::string& base,
                                 int64_t N, int64_t K, uint16_t* dst) {
    const TensorView& tr = st.get(base + ".trellis");
    const int bits2 = static_cast<int>(tr.shape[2] / 8);
    const int full_K = static_cast<int>(tr.shape[0] * 16);
    const int full_N = static_cast<int>(tr.shape[1] * 16);
    std::vector<float> suh, svh;
    vis_read_f32_vec(st.get(base + ".suh"), static_cast<size_t>(full_K), suh);
    vis_read_f32_vec(st.get(base + ".svh"), static_cast<size_t>(full_N), svh);
    exl3_unpack_matrix_bf16_crop(reinterpret_cast<const uint16_t*>(tr.data),
                                 suh.data(), svh.data(),
                                 full_K, full_N,
                                 static_cast<int>(K), static_cast<int>(N),
                                 bits2, dst);
}

struct VisionTensorSpec {
    std::vector<int64_t> shape;
    bool is_linear_weight = false;
    bool allow_1d_pad128 = false;
    bool allow_split_qkv = false;
    std::string block_prefix;
};

bool vis_lookup_spec(const Qwen4VisionConfig& cfg, const std::string& name, VisionTensorSpec& out) {
    const int64_t D = cfg.hidden_size;
    const int64_t I = cfg.intermediate_size;
    const int64_t M_in = D * cfg.spatial_merge_size * cfg.spatial_merge_size;
    out = {};
    if (name == "model.visual.patch_embed.proj.weight") {
        out.shape = {D, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size};
        return true;
    }
    if (name == "model.visual.patch_embed.proj.bias") { out.shape = {D}; return true; }
    if (name == "model.visual.pos_embed.weight") { out.shape = {cfg.num_position_embeddings, D}; return true; }
    if (name == "model.visual.merger.norm.weight" || name == "model.visual.merger.norm.bias") {
        out.shape = {D}; return true;
    }
    if (name == "model.visual.merger.linear_fc1.weight") {
        out.shape = {M_in, M_in}; out.is_linear_weight = true; return true;
    }
    if (name == "model.visual.merger.linear_fc1.bias") { out.shape = {M_in}; return true; }
    if (name == "model.visual.merger.linear_fc2.weight") {
        out.shape = {cfg.out_hidden_size, M_in}; out.is_linear_weight = true; return true;
    }
    if (name == "model.visual.merger.linear_fc2.bias") { out.shape = {cfg.out_hidden_size}; return true; }

    constexpr const char* kBlk = "model.visual.blocks.";
    if (name.rfind(kBlk, 0) != 0) return false;
    const size_t dot = name.find('.', std::strlen(kBlk));
    if (dot == std::string::npos) return false;
    const std::string idx_s = name.substr(std::strlen(kBlk), dot - std::strlen(kBlk));
    if (idx_s.empty()) return false;
    for (char c : idx_s) if (c < '0' || c > '9') return false;
    const int b = std::atoi(idx_s.c_str());
    if (b < 0 || b >= cfg.depth) return false;
    const std::string suffix = name.substr(dot + 1);
    out.block_prefix = name.substr(0, dot + 1);
    if (suffix == "norm1.weight" || suffix == "norm1.bias" ||
        suffix == "norm2.weight" || suffix == "norm2.bias" ||
        suffix == "attn.proj.bias" || suffix == "mlp.linear_fc2.bias") {
        out.shape = {D}; return true;
    }
    if (suffix == "attn.qkv.weight") {
        out.shape = {3 * D, D}; out.is_linear_weight = true; out.allow_split_qkv = true; return true;
    }
    if (suffix == "attn.qkv.bias") {
        out.shape = {3 * D}; out.allow_split_qkv = true; return true;
    }
    if (suffix == "attn.proj.weight") {
        out.shape = {D, D}; out.is_linear_weight = true; return true;
    }
    if (suffix == "mlp.linear_fc1.weight") {
        out.shape = {I, D}; out.is_linear_weight = true; return true;
    }
    if (suffix == "mlp.linear_fc1.bias") {
        out.shape = {I}; out.allow_1d_pad128 = true; return true;
    }
    if (suffix == "mlp.linear_fc2.weight") {
        out.shape = {D, I}; out.is_linear_weight = true; return true;
    }
    return false;
}

bool vis_validate_one_linear(const SafetensorsStore& st, const std::string& weight_name,
                             int64_t N, int64_t K, std::string& err) {
    if (st.has(weight_name)) {
        const TensorView& tv = st.get(weight_name);
        if (!vis_is_float_dtype(tv.dtype)) {
            err = "Vision tensor " + weight_name + " expected BF16/F16/F32, got " + tv.dtype;
            return false;
        }
        if (!vis_shape_matches_or_pad(tv.shape, {N, K}, false, true)) {
            err = "Vision tensor " + weight_name + " shape mismatch";
            return false;
        }
        return true;
    }
    constexpr const char* kWSuf = ".weight";
    if (weight_name.size() > 7 && weight_name.compare(weight_name.size() - 7, 7, kWSuf) == 0) {
        const std::string base = weight_name.substr(0, weight_name.size() - 7);
        if (st.has(base + ".trellis")) {
            return vis_validate_exl3_linear(st, base, N, K, err);
        }
    }
    err = "Missing required vision tensor: " + weight_name;
    return false;
}

void vis_materialize_one_linear(const SafetensorsStore& st, const std::string& weight_name,
                                int64_t N, int64_t K, uint16_t* dst, bool* out_converted) {
    if (st.has(weight_name)) {
        const TensorView& tv = st.get(weight_name);
        if (tv.dtype == "BF16" && tv.shape == std::vector<int64_t>{N, K}) {
            std::memcpy(dst, tv.data, tv.nbytes);
            return;
        }
        if (out_converted) *out_converted = true;
        const size_t full_K = static_cast<size_t>(tv.shape[1]);
        for (int64_t r = 0; r < N; ++r) {
            vis_convert_row_to_bf16(tv, static_cast<size_t>(r) * full_K, static_cast<size_t>(K),
                                    dst + static_cast<size_t>(r) * static_cast<size_t>(K));
        }
        return;
    }
    const std::string base = weight_name.substr(0, weight_name.size() - 7);
    if (out_converted) *out_converted = true;
    vis_unpack_exl3_linear_bf16(st, base, N, K, dst);
}

bool vis_validate_tensor(const SafetensorsStore& st, const Qwen4VisionConfig& cfg,
                         const std::string& name, std::string& err) {
    VisionTensorSpec spec;
    if (!vis_lookup_spec(cfg, name, spec)) {
        err = "Unknown vision tensor name: " + name;
        return false;
    }
    if (spec.is_linear_weight) {
        const int64_t N = spec.shape[0], K = spec.shape[1];
        if (st.has(name) ||
            (name.size() > 7 && st.has(name.substr(0, name.size() - 7) + ".trellis"))) {
            return vis_validate_one_linear(st, name, N, K, err);
        }
        if (spec.allow_split_qkv) {
            const int64_t D = cfg.hidden_size;
            for (const char* part : {"attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight"}) {
                if (!vis_validate_one_linear(st, spec.block_prefix + part, D, D, err)) return false;
            }
            return true;
        }
        err = "Missing required vision tensor: " + name;
        return false;
    }
    if (st.has(name)) {
        const TensorView& tv = st.get(name);
        if (!vis_is_float_dtype(tv.dtype)) {
            err = "Vision tensor " + name + " expected BF16/F16/F32, got " + tv.dtype;
            return false;
        }
        if (!vis_shape_matches_or_pad(tv.shape, spec.shape, spec.allow_1d_pad128, false)) {
            err = "Vision tensor " + name + " shape mismatch";
            return false;
        }
        return true;
    }
    if (spec.allow_split_qkv) {
        const int64_t D = cfg.hidden_size;
        for (const char* part : {"attn.q_proj.bias", "attn.k_proj.bias", "attn.v_proj.bias"}) {
            const std::string pn = spec.block_prefix + part;
            if (!st.has(pn)) { err = "Missing required vision tensor: " + name; return false; }
            const TensorView& tv = st.get(pn);
            if (!vis_is_float_dtype(tv.dtype)) {
                err = "Vision tensor " + pn + " expected BF16/F16/F32, got " + tv.dtype;
                return false;
            }
            if (tv.shape != std::vector<int64_t>{D}) {
                err = "Vision tensor " + pn + " shape mismatch";
                return false;
            }
        }
        return true;
    }
    err = "Missing required vision tensor: " + name;
    return false;
}

} // namespace

size_t vision_tensor_bf16_bytes(const Qwen4VisionConfig& cfg, const std::string& name) {
    VisionTensorSpec spec;
    if (!vis_lookup_spec(cfg, name, spec)) return 0;
    size_t elems = 1;
    for (int64_t d : spec.shape) elems *= static_cast<size_t>(d);
    return elems * sizeof(uint16_t);
}

void materialize_vision_tensor_bf16(const SafetensorsStore& st,
                                    const Qwen4VisionConfig& cfg,
                                    const std::string& name,
                                    uint16_t* dst,
                                    size_t expected_elems,
                                    bool* out_converted) {
    VisionTensorSpec spec;
    if (!vis_lookup_spec(cfg, name, spec)) {
        throw std::runtime_error("Fail-closed: unknown vision tensor " + name);
    }
    size_t elems = 1;
    for (int64_t d : spec.shape) elems *= static_cast<size_t>(d);
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed: vision tensor " + name + " element count mismatch");
    }
    if (spec.is_linear_weight) {
        const int64_t N = spec.shape[0], K = spec.shape[1];
        if (st.has(name) ||
            (name.size() > 7 && st.has(name.substr(0, name.size() - 7) + ".trellis"))) {
            vis_materialize_one_linear(st, name, N, K, dst, out_converted);
            return;
        }
        if (spec.allow_split_qkv) {
            const int64_t D = cfg.hidden_size;
            const size_t part_elems = static_cast<size_t>(D) * static_cast<size_t>(D);
            if (out_converted) *out_converted = true;
            vis_materialize_one_linear(st, spec.block_prefix + "attn.q_proj.weight", D, D, dst, out_converted);
            vis_materialize_one_linear(st, spec.block_prefix + "attn.k_proj.weight", D, D, dst + part_elems, out_converted);
            vis_materialize_one_linear(st, spec.block_prefix + "attn.v_proj.weight", D, D, dst + 2 * part_elems, out_converted);
            return;
        }
        throw std::runtime_error("Fail-closed: missing vision tensor " + name);
    }
    if (st.has(name)) {
        const TensorView& tv = st.get(name);
        if (tv.dtype == "BF16" && tv.shape == spec.shape) {
            std::memcpy(dst, tv.data, tv.nbytes);
            return;
        }
        if (out_converted) *out_converted = true;
        vis_convert_row_to_bf16(tv, 0, expected_elems, dst);
        return;
    }
    if (spec.allow_split_qkv) {
        const size_t D = static_cast<size_t>(cfg.hidden_size);
        if (out_converted) *out_converted = true;
        vis_convert_row_to_bf16(st.get(spec.block_prefix + "attn.q_proj.bias"), 0, D, dst);
        vis_convert_row_to_bf16(st.get(spec.block_prefix + "attn.k_proj.bias"), 0, D, dst + D);
        vis_convert_row_to_bf16(st.get(spec.block_prefix + "attn.v_proj.bias"), 0, D, dst + 2 * D);
        return;
    }
    throw std::runtime_error("Fail-closed: missing vision tensor " + name);
}

bool validate_vision_safetensors(const SafetensorsStore& st, const Qwen4VisionConfig& cfg, std::string& err) {
    auto check = [&](const std::string& name) -> bool {
        return vis_validate_tensor(st, cfg, name, err);
    };

    if (!check("model.visual.patch_embed.proj.weight")) return false;
    if (!check("model.visual.patch_embed.proj.bias")) return false;
    if (!check("model.visual.pos_embed.weight")) return false;

    for (int b = 0; b < cfg.depth; ++b) {
        const std::string p = "model.visual.blocks." + std::to_string(b) + ".";
        if (!check(p + "norm1.weight")) return false;
        if (!check(p + "norm1.bias")) return false;
        if (!check(p + "attn.qkv.weight")) return false;
        if (!check(p + "attn.qkv.bias")) return false;
        if (!check(p + "attn.proj.weight")) return false;
        if (!check(p + "attn.proj.bias")) return false;
        if (!check(p + "norm2.weight")) return false;
        if (!check(p + "norm2.bias")) return false;
        if (!check(p + "mlp.linear_fc1.weight")) return false;
        if (!check(p + "mlp.linear_fc1.bias")) return false;
        if (!check(p + "mlp.linear_fc2.weight")) return false;
        if (!check(p + "mlp.linear_fc2.bias")) return false;
    }

    if (!check("model.visual.merger.norm.weight")) return false;
    if (!check("model.visual.merger.norm.bias")) return false;
    if (!check("model.visual.merger.linear_fc1.weight")) return false;
    if (!check("model.visual.merger.linear_fc1.bias")) return false;
    if (!check("model.visual.merger.linear_fc2.weight")) return false;
    if (!check("model.visual.merger.linear_fc2.bias")) return false;
    return true;
}

void load_vision_config_from_dir(const std::string& dir, Qwen4VisionConfig& cfg) {
    if (dir.empty()) return;
    std::ifstream ifs(dir + "/config.json");
    if (ifs) {
        // Fail closed: a config.json that exists but cannot be used must stop the load. It used to be wrapped in
        // `catch (...) { }`, so a corrupt or wrong-typed vision_config silently became the built-in defaults.
        // `cfg.hidden_size / cfg.num_heads` is also an integer division on values read from the file: a
        // `"num_heads": 0` raised SIGFPE, which `catch (...)` cannot intercept.
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        JsonVal j;
        try {
            j = JsonParser::parse(txt);
        } catch (const std::exception& e) {
            throw std::runtime_error("Fail-closed: cannot parse " + dir + "/config.json: " + e.what());
        }
        if (j.type != JsonVal::Object) {
            throw std::runtime_error("Fail-closed: " + dir + "/config.json is not a JSON object");
        }
        if (j.has("vision_start_token_id")) cfg.vision_start_token_id = (int32_t)j.at("vision_start_token_id").req_int("vision_start_token_id");
        if (j.has("vision_end_token_id"))   cfg.vision_end_token_id   = (int32_t)j.at("vision_end_token_id").req_int("vision_end_token_id");
        if (j.has("image_token_id"))        cfg.image_token_id        = (int32_t)j.at("image_token_id").req_int("image_token_id");
        if (j.has("video_token_id"))        cfg.video_token_id        = (int32_t)j.at("video_token_id").req_int("video_token_id");
        if (j.has("vision_config") && j.at("vision_config").type == JsonVal::Object) {
            const auto& vc = j.at("vision_config");
            if (vc.has("depth")) cfg.depth = (int)vc.at("depth").req_int("depth");
            if (vc.has("hidden_size")) cfg.hidden_size = (int)vc.at("hidden_size").req_int("hidden_size");
            if (vc.has("intermediate_size")) cfg.intermediate_size = (int)vc.at("intermediate_size").req_int("intermediate_size");
            if (vc.has("num_heads")) cfg.num_heads = (int)vc.at("num_heads").req_int("num_heads");
            if (vc.has("in_channels")) cfg.in_channels = (int)vc.at("in_channels").req_int("in_channels");
            if (vc.has("patch_size")) cfg.patch_size = (int)vc.at("patch_size").req_int("patch_size");
            if (vc.has("spatial_merge_size")) cfg.spatial_merge_size = (int)vc.at("spatial_merge_size").req_int("spatial_merge_size");
            if (vc.has("temporal_patch_size")) cfg.temporal_patch_size = (int)vc.at("temporal_patch_size").req_int("temporal_patch_size");
            if (vc.has("out_hidden_size")) cfg.out_hidden_size = (int)vc.at("out_hidden_size").req_int("out_hidden_size");
            if (vc.has("num_position_embeddings")) {
                cfg.num_position_embeddings = (int)vc.at("num_position_embeddings").req_int("num_position_embeddings");
                if (cfg.num_position_embeddings <= 0) {
                    throw std::runtime_error("Fail-closed: vision_config.num_position_embeddings must be > 0 in " + dir + "/config.json");
                }
                cfg.pos_grid_side = (int)std::lround(std::sqrt((double)cfg.num_position_embeddings));
            }
            if (cfg.num_heads <= 0) {
                throw std::runtime_error("Fail-closed: vision_config.num_heads must be > 0 in " + dir + "/config.json (got " +
                                         std::to_string(cfg.num_heads) + ")");
            }
            if (cfg.hidden_size <= 0) {
                throw std::runtime_error("Fail-closed: vision_config.hidden_size must be > 0 in " + dir + "/config.json (got " +
                                         std::to_string(cfg.hidden_size) + ")");
            }
            cfg.head_dim = cfg.hidden_size / cfg.num_heads;
        }
    }
    if (std::getenv("XE_VISION_MAX_PIXELS") != nullptr) {
        cfg.max_pixels = (int)env_int("XE_VISION_MAX_PIXELS", cfg.max_pixels, 65536, 16777216);
    }
}

} // namespace vision

using vision::kVisionHeadWidth;
using vision::kVisionQueryBatch;

// =========================================================================
// GPU Qwen4VisionEncoder Implementation
// =========================================================================
void* Qwen4VisionEncoder::upload_bf16_tensor(const SafetensorsStore& st, const std::string& name,
                                             std::vector<uint16_t>& stage_buf, size_t& stage_used) {
    const size_t expected_bytes = vision::vision_tensor_bf16_bytes(cfg_, name);
    if (expected_bytes == 0) {
        throw std::runtime_error("Fail-closed: unknown vision tensor " + name);
    }
    void* dev = l0_.alloc_device(expected_bytes, 64);
    weight_allocs_.push_back(dev);
    if (st.has(name)) {
        const TensorView& tv = st.get(name);
        if (tv.dtype == "BF16" && tv.nbytes == expected_bytes) {
            // Safe: SafetensorsStore mmap stays live until upload_device_weights() finishes its final sync.
            l0_.h2d(dev, tv.data, tv.nbytes); // h2d-batch-synced
            return dev;
        }
    }
    constexpr size_t kStageElems = (64ULL << 20) / sizeof(uint16_t); // 64 MiB bounded staging buffer
    const size_t elems = expected_bytes / sizeof(uint16_t);
    if (stage_buf.empty()) {
        stage_buf.resize(std::max(kStageElems, elems));
    } else if (stage_used + elems > stage_buf.size()) {
        l0_.sync();
        stage_used = 0;
        if (elems > stage_buf.size()) stage_buf.resize(elems);
    }
    uint16_t* dst = stage_buf.data() + stage_used;
    vision::materialize_vision_tensor_bf16(st, cfg_, name, dst, elems, &converted_weights_);
    l0_.h2d(dev, dst, expected_bytes); // h2d-batch-synced
    stage_used += elems;
    return dev;
}

// vram residency: every tensor is uploaded once and stays in VRAM for the encoder's lifetime.
// Batches all 333 tensor uploads into a bounded 64 MiB host staging buffer + single final sync.
void Qwen4VisionEncoder::upload_device_weights(const SafetensorsStore& st) {
    std::vector<uint16_t> stage_buf;
    size_t stage_used = 0;
    L0Runtime::DmaUnwindGuard guard(l0_);

    d_patch_w_ = upload_bf16_tensor(st, "model.visual.patch_embed.proj.weight", stage_buf, stage_used);
    d_patch_b_ = upload_bf16_tensor(st, "model.visual.patch_embed.proj.bias", stage_buf, stage_used);
    d_pos_emb_ = upload_bf16_tensor(st, "model.visual.pos_embed.weight", stage_buf, stage_used);

    for (int b = 0; b < cfg_.depth; ++b) {
        const std::string p = "model.visual.blocks." + std::to_string(b) + ".";
        auto& bw = blocks_[(size_t)b];
        bw.norm1_w = upload_bf16_tensor(st, p + "norm1.weight", stage_buf, stage_used);
        bw.norm1_b = upload_bf16_tensor(st, p + "norm1.bias", stage_buf, stage_used);
        bw.qkv_w   = upload_bf16_tensor(st, p + "attn.qkv.weight", stage_buf, stage_used);
        bw.qkv_b   = upload_bf16_tensor(st, p + "attn.qkv.bias", stage_buf, stage_used);
        bw.proj_w  = upload_bf16_tensor(st, p + "attn.proj.weight", stage_buf, stage_used);
        bw.proj_b  = upload_bf16_tensor(st, p + "attn.proj.bias", stage_buf, stage_used);
        bw.norm2_w = upload_bf16_tensor(st, p + "norm2.weight", stage_buf, stage_used);
        bw.norm2_b = upload_bf16_tensor(st, p + "norm2.bias", stage_buf, stage_used);
        bw.fc1_w   = upload_bf16_tensor(st, p + "mlp.linear_fc1.weight", stage_buf, stage_used);
        bw.fc1_b   = upload_bf16_tensor(st, p + "mlp.linear_fc1.bias", stage_buf, stage_used);
        bw.fc2_w   = upload_bf16_tensor(st, p + "mlp.linear_fc2.weight", stage_buf, stage_used);
        bw.fc2_b   = upload_bf16_tensor(st, p + "mlp.linear_fc2.bias", stage_buf, stage_used);
    }

    d_merger_norm_w_ = upload_bf16_tensor(st, "model.visual.merger.norm.weight", stage_buf, stage_used);
    d_merger_norm_b_ = upload_bf16_tensor(st, "model.visual.merger.norm.bias", stage_buf, stage_used);
    d_merger_fc1_w_  = upload_bf16_tensor(st, "model.visual.merger.linear_fc1.weight", stage_buf, stage_used);
    d_merger_fc1_b_  = upload_bf16_tensor(st, "model.visual.merger.linear_fc1.bias", stage_buf, stage_used);
    d_merger_fc2_w_  = upload_bf16_tensor(st, "model.visual.merger.linear_fc2.weight", stage_buf, stage_used);
    d_merger_fc2_b_  = upload_bf16_tensor(st, "model.visual.merger.linear_fc2.bias", stage_buf, stage_used);
    l0_.sync();
}

Qwen4VisionEncoder::Qwen4VisionEncoder(L0Runtime& l0,
                                       const std::string& kernel_dir,
                                       const std::string& vision_path,
                                       const std::string& model_dir,
                                       VisionWeightResidency residency,
                                       size_t image_cache_bytes)
    : image_cache_(image_cache_bytes), l0_(l0), residency_(residency) {
    vision::load_vision_config_from_dir(model_dir, cfg_);
    vision::check_supported_geometry(cfg_);

    if (residency_ != VisionWeightResidency::Cpu) {
        mod_vis_   = l0_.load_module(kernel_dir, "qwen4_vision",
                                     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        k_pos_add_ = l0_.get_kernel(mod_vis_, "vis_pos_embed_add_bf16");
        k_ln_      = l0_.get_kernel(mod_vis_, "vis_layernorm_bf16");
        k_gemm_    = l0_.get_kernel(mod_vis_, "vis_gemm_bf16_bias");
        k_rope_2d_ = l0_.get_kernel(mod_vis_, "vis_rope_2d_bf16");
        k_qk_      = l0_.get_kernel(mod_vis_, "vis_qk_xmx");
        // A previous experimental pack used a second probability plane.
        // Version the matching pair so it cannot load against one-plane scratch.
        k_softmax_ = l0_.get_kernel(mod_vis_, "vis_softmax_bf16_single");
        k_pv_      = l0_.get_kernel(mod_vis_, "vis_pv_xmx_bf16_single");
        const char* leg_env = std::getenv("XE_VISION_LEGACY_ATTN");
        const bool force_legacy = (leg_env != nullptr && std::strcmp(leg_env, "1") == 0);
        if (!force_legacy) {
            k_sdpa_ = l0_.try_get_kernel(mod_vis_, "vis_sdpa_xmx_bf16");
            k_sdpa_q128_ = l0_.try_get_kernel(mod_vis_, "vis_sdpa_xmx_q128_bf16");
        }
        if (!env_flag_on("XE_VISION_NO_GEMM2D")) {
            k_gemm_2d_ = l0_.try_get_kernel(mod_vis_, "vis_gemm_bf16_bias_2d");
        }
        k_rgb_to_patches_        = l0_.try_get_kernel(mod_vis_, "vis_rgb_to_patches_bf16");
        k_diff_tiles_            = l0_.try_get_kernel(mod_vis_, "vis_diff_tiles_32x32");
        k_rgb_to_sparse_patches_ = l0_.try_get_kernel(mod_vis_, "vis_rgb_to_sparse_patches_bf16");
        k_pos_add_sparse_        = l0_.try_get_kernel(mod_vis_, "vis_pos_embed_add_sparse_bf16");
        k_rope_2d_sparse_        = l0_.try_get_kernel(mod_vis_, "vis_rope_2d_sparse_bf16");
    }

    SafetensorsStore st;
    vision::open_vision_safetensors(st, vision_path);
    std::string verr;
    if (!vision::validate_vision_safetensors(st, cfg_, verr)) {
        throw std::runtime_error("Fail-closed vision weight validation failed: " + verr);
    }

    blocks_.resize((size_t)cfg_.depth);
    if (residency_ == VisionWeightResidency::HostRam || residency_ == VisionWeightResidency::Cpu) {
        load_host_weights(st);
    } else {
        upload_device_weights(st);
    }

    // Axial 2D RoPE inverse frequencies: spatial_dim = head_dim / 2 = 36 -> 18 pairs
    const int n_pairs = cfg_.head_dim / 4; // 18
    inv_freq_.resize((size_t)n_pairs);
    for (int j = 0; j < n_pairs; ++j) {
        inv_freq_[(size_t)j] = (float)(1.0 / std::pow(cfg_.rope_theta, (double)(2 * j) / (double)(cfg_.head_dim / 2)));
    }
    if (residency_ == VisionWeightResidency::Device) upload_inv_freq();
    st.drop_pages();
    std::fprintf(stderr, "[vision] Loaded Qwen4 ViT (%dL, D=%d, out=%d, max_pixels=%d%s) from %s\n",
                 cfg_.depth, cfg_.hidden_size, cfg_.out_hidden_size, cfg_.max_pixels,
                 converted_weights_ ? ", converted F16/EXL3->BF16" : "",
                 vision_path.c_str());
    if (residency_ == VisionWeightResidency::Cpu) {
        const double weights_mib = (double)host_layout_.total_bytes / 1048576.0;
        const unsigned nthr = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const char* cpu_kern = "scalar";
#if defined(__x86_64__) && defined(__GNUC__)
        if (__builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512f")) cpu_kern = "avx512bf16";
        else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) cpu_kern = "avx2";
#endif
        if (env_flag_on("XE_VISION_CPU_SCALAR")) cpu_kern = "scalar";
        std::fprintf(stderr, "[vision] residency=cpu: %.1f MiB of weights in host RAM, 0.0 MiB VRAM (CPU encoder, %u threads, %s)\n",
                     weights_mib, nthr, cpu_kern);
    } else if (residency_ == VisionWeightResidency::HostRam) {
        const double weights_mib = (double)host_layout_.total_bytes / 1048576.0;
        const double arena_mib = (double)host_layout_.arena_bytes / 1048576.0;
        const char* pages = host_weights_imported_ ? "imported pages" : "Level Zero host allocation";
        std::fprintf(stderr, "[vision] residency=ram: %.1f MiB of weights in host RAM and none in VRAM; one group at a time goes through a %.1f MiB arena per encode (%s)\n", weights_mib, arena_mib, pages);
    }
}

Qwen4VisionEncoder::~Qwen4VisionEncoder() {
    try {
        free_frame_buffers();
        free_scratch();
    } catch (...) {
    }
    destroy_bcs_events();
    free_host_weights();
}

bool Qwen4VisionEncoder::init_bcs_events() {
    if (bcs_ev_pool_ != nullptr) return true;
    ze_event_pool_desc_t epd{};
    epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    epd.count = 4;
    if (zeEventPoolCreate(l0_.context_, &epd, 1, &l0_.device_, &bcs_ev_pool_) != ZE_RESULT_SUCCESS) {
        bcs_ev_pool_ = nullptr;
        return false;
    }
    ze_event_desc_t ed{};
    ed.stype  = ZE_STRUCTURE_TYPE_EVENT_DESC;
    ed.signal = ZE_EVENT_SCOPE_FLAG_DEVICE;
    ed.wait   = ZE_EVENT_SCOPE_FLAG_DEVICE;
    ze_event_handle_t* dsts[4] = {&ev_copy_done_[0], &ev_copy_done_[1], &ev_ccs_done_[0], &ev_ccs_done_[1]};
    for (uint32_t i = 0; i < 4; ++i) {
        ed.index = i;
        if (zeEventCreate(bcs_ev_pool_, &ed, dsts[i]) != ZE_RESULT_SUCCESS) {
            destroy_bcs_events();
            return false;
        }
    }
    return true;
}

void Qwen4VisionEncoder::destroy_bcs_events() noexcept {
    for (int i = 0; i < 2; ++i) {
        if (ev_copy_done_[i]) { zeEventDestroy(ev_copy_done_[i]); ev_copy_done_[i] = nullptr; }
        if (ev_ccs_done_[i])  { zeEventDestroy(ev_ccs_done_[i]);  ev_ccs_done_[i]  = nullptr; }
    }
    if (bcs_ev_pool_) { zeEventPoolDestroy(bcs_ev_pool_); bcs_ev_pool_ = nullptr; }
}

// MemAvailable in bytes from /proc/meminfo, 0 when the host does not report it.
static uint64_t host_mem_available_bytes() {
    return xe2::mem_available_bytes();
}

void Qwen4VisionEncoder::load_host_weights(const SafetensorsStore& st) {
    host_layout_ = vision::plan_host_weights(cfg_);
    vision::check_host_ram_available(host_layout_, host_mem_available_bytes());
    const size_t bytes = host_layout_.total_bytes;
    if (residency_ == VisionWeightResidency::Cpu) {
        const size_t aligned_bytes = (bytes + 63u) & ~size_t(63u);
#if defined(_WIN32)
        host_weights_ = static_cast<uint8_t*>(_aligned_malloc(aligned_bytes ? aligned_bytes : 64u, 64u));
#else
        host_weights_ = static_cast<uint8_t*>(std::aligned_alloc(64u, aligned_bytes));
#endif
        if (!host_weights_) {
            throw std::runtime_error("Fail-closed: --vision-residency cpu could not allocate " +
                                     std::to_string(bytes >> 20) + " MiB of host RAM for vision weights");
        }
        host_weights_malloc_ = true;
    } else {
        // Ordinary imported pages DMA without the first-touch and bounce cost of a zeMemAllocHost mapping. The import
        // entry point is private to the Intel driver, so fall back to a Level Zero host allocation where it is missing.
        host_weights_ = static_cast<uint8_t*>(l0_.alloc_imported_host(bytes));
        host_weights_imported_ = host_weights_ != nullptr;
        if (!host_weights_) {
            try {
                host_weights_ = static_cast<uint8_t*>(l0_.alloc_host(bytes, 4096));
            } catch (const std::exception& e) {
                throw std::runtime_error("Fail-closed: --vision-residency ram could not reserve " +
                                         std::to_string(bytes >> 20) + " MiB of host RAM for the vision weights: " +
                                         std::string(e.what()));
            }
            std::fprintf(stderr, "[vision] residency=ram: imported host pages are unavailable, using a Level Zero host allocation\n");
        }
    }
    std::memset(host_weights_, 0, bytes); // define the alignment padding once
    // The planner measures every tensor against its slot before this copies/converts the planned number of bytes into it.
    vision::copy_host_weights(
        cfg_, host_weights_,
        [this](const std::string& name) { return vision::vision_tensor_bf16_bytes(cfg_, name); },
        [this, &st](const std::string& name, uint8_t* dst, size_t tensor_bytes) {
            vision::materialize_vision_tensor_bf16(st, cfg_, name, reinterpret_cast<uint16_t*>(dst),
                                                   tensor_bytes / sizeof(uint16_t), &converted_weights_);
            return tensor_bytes;
        });
}

void Qwen4VisionEncoder::free_host_weights() noexcept {
    if (!host_weights_) return;
    // Same drain rule as SafetensorsStore::H2DStream: after a failed sync the buffer stays with L0Runtime's teardown.
    try {
        if (host_weights_malloc_) xe_aligned_free(host_weights_);
        else if (host_weights_imported_) l0_.free_imported_host(host_weights_);
        else l0_.free_host(host_weights_);
        host_weights_ = nullptr;
        host_weights_malloc_ = false;
    } catch (...) {
    }
}

void Qwen4VisionEncoder::account_transient() {
    transient_vram_bytes_ = scratch_bytes_;
    if (residency_ == VisionWeightResidency::HostRam) {
        transient_vram_bytes_ += arena_bytes_ + arena_alt_bytes_;
        if (d_inv_freq_) transient_vram_bytes_ += inv_freq_.size() * sizeof(float);
    }
    transient_vram_peak_ = std::max(transient_vram_peak_, transient_vram_bytes_);
}

void Qwen4VisionEncoder::free_scratch() {
    std::vector<void*> allocs;
    allocs.swap(scratch_allocs_);
    scratch_cap_patches_ = 0;
    scratch_bytes_ = 0;
    d_hidden_ = d_norm_ = d_qkv_ = nullptr;
    d_q_ = d_k_ = d_v_ = d_mlp_mid_ = nullptr;
    d_scores_ = d_probs_ = d_reciprocals_ = nullptr;
    account_transient();
    for (void* p : allocs) {
        if (p) l0_.free_device(p);
    }
}

// One tracked allocation plus its copy. The sync returns when the copy has landed, so the table outlives the DMA
// and the command list is idle before the first staged group is queued.
void Qwen4VisionEncoder::upload_inv_freq() {
    d_inv_freq_ = l0_.alloc_device(inv_freq_.size() * sizeof(float), vision::kWeightAlign);
    l0_.h2d(d_inv_freq_, inv_freq_.data(), inv_freq_.size() * sizeof(float));
    l0_.sync();
}

void Qwen4VisionEncoder::ensure_transient() {
    // The arena is a regular tracked allocation, so it passes the VRAM budget check with the usual remedy list.
    d_arena_ = l0_.alloc_device(host_layout_.arena_bytes, vision::kWeightAlign);
    arena_bytes_ = host_layout_.arena_bytes;
    // Try allocating a 2nd arena for lock-free BCS1/CCS double-buffered overlap (gracefully falls back if VRAM tight).
    const char* pref_env = std::getenv("XE_VISION_BCS_PREFETCH");
    const bool prefetch_off = (pref_env != nullptr && std::strcmp(pref_env, "0") == 0);
    if (!prefetch_off) {
        if (!l0_.has_copy_engine()) (void)l0_.init_copy_engine(4);
        if (l0_.has_copy_engine() && init_bcs_events()) {
            try {
                d_arena_alt_ = l0_.alloc_device(host_layout_.arena_bytes, vision::kWeightAlign);
                arena_alt_bytes_ = host_layout_.arena_bytes;
            } catch (...) {
                d_arena_alt_ = nullptr;
                arena_alt_bytes_ = 0;
            }
        }
    }
    account_transient();
    upload_inv_freq();
    account_transient();
}

void Qwen4VisionEncoder::stage_group(size_t group_offset, size_t group_bytes) {
    // Fallback single-buffered synchronous staging when BCS double-buffering is unavailable.
    l0_.h2d(d_arena_, host_weights_ + group_offset, group_bytes);
    l0_.sync();
}

void Qwen4VisionEncoder::ensure_frame_buf(void*& ptr, size_t& cap_bytes, size_t need_bytes) {
    if (need_bytes <= cap_bytes && ptr != nullptr) return;
    if (ptr != nullptr) {
        l0_.sync();
        l0_.free_device(ptr, cap_bytes);
        ptr = nullptr;
        cap_bytes = 0;
    }
    const size_t alloc_sz = (need_bytes + 4095u) & ~size_t{4095u};
    ptr = l0_.alloc_device(alloc_sz, 64);
    cap_bytes = alloc_sz;
}

void Qwen4VisionEncoder::free_frame_buffers() {
    auto release = [&](void*& ptr, size_t& cap) {
        if (ptr != nullptr) {
            void* p = ptr;
            const size_t c = cap;
            ptr = nullptr;
            cap = 0;
            l0_.free_device(p, c);
        }
    };
    release(d_frame_cur_, d_frame_cur_bytes_);
    release(d_frame_prev_, d_frame_prev_bytes_);
    release(d_tile_dirty_, d_tile_dirty_bytes_);
    release(d_tile_ids_, d_tile_ids_bytes_);
    release(d_patch_coords_, d_patch_coords_bytes_);
}

void Qwen4VisionEncoder::release_transient() {
    // Drain both BCS copy queues and CCS compute queue before releasing transient arenas and scratch.
    try {
        if (l0_.has_copy_engine()) l0_.sync_bcs();
        l0_.sync();
    } catch (...) {
        return;
    }
    free_frame_buffers();
    free_scratch();
    if (d_inv_freq_) {
        void* table = d_inv_freq_;
        d_inv_freq_ = nullptr;
        l0_.free_device(table, inv_freq_.size() * sizeof(float));
    }
    if (d_arena_alt_) {
        void* arena = d_arena_alt_;
        d_arena_alt_ = nullptr;
        const size_t bytes = arena_alt_bytes_;
        arena_alt_bytes_ = 0;
        l0_.free_device(arena, bytes);
    }
    if (d_arena_) {
        void* arena = d_arena_;
        d_arena_ = nullptr;
        const size_t bytes = arena_bytes_;
        arena_bytes_ = 0;
        l0_.free_device(arena, bytes); // syncs, so nothing queued still reads it
    }
    account_transient();
}

void Qwen4VisionEncoder::ensure_scratch(int n_patches) {
    if (n_patches <= scratch_cap_patches_) return;
    if (!scratch_allocs_.empty()) free_scratch();
    const vision::ScratchPlan plan = vision::plan_scratch(cfg_, n_patches);
    const int cap = plan.cap;

    auto alloc_s = [&](size_t bytes) -> void* {
        void* ptr = l0_.alloc_device(bytes, 64);
        scratch_allocs_.push_back(ptr);
        scratch_bytes_ += bytes;
        return ptr;
    };

    try {
        d_hidden_      = alloc_s(plan.hidden);
        d_norm_        = alloc_s(plan.norm);
        d_qkv_         = alloc_s(plan.qkv);
        d_q_           = alloc_s(plan.q);
        d_k_           = alloc_s(plan.k);
        d_v_           = alloc_s(plan.v);
        d_mlp_mid_     = alloc_s(plan.mlp_mid);
        d_scores_      = alloc_s(plan.scores);
        d_probs_       = alloc_s(plan.probs);
        d_reciprocals_ = alloc_s(plan.reciprocals);
    } catch (...) {
        try {
            free_scratch();
        } catch (...) {
        }
        throw;
    }
    scratch_cap_patches_ = cap;
    account_transient();
}

void Qwen4VisionEncoder::launch_gemm(void* A, void* W, void* bias, void* Y, int M, int N, int K,
                                     Epilogue epilogue) {
    if (k_gemm_2d_ != nullptr && (K & 15) == 0 && M >= 32) {
        l0_.launch(k_gemm_2d_, (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1, 128, 1, 1,
                   A, W, bias, Y, M, N, K, static_cast<int>(epilogue));
        return;
    }
    l0_.launch(k_gemm_, (uint32_t)((N + 63) / 64), (uint32_t)((M + 63) / 64), 1, 128, 1, 1,
               A, W, bias, Y, M, N, K, static_cast<int>(epilogue));
}

void Qwen4VisionEncoder::encode_patches(const uint16_t* patches_bf16, int grid_h, int grid_w,
                                        std::vector<uint16_t>& out_embeds_bf16,
                                        std::vector<float>* dbg_after_pe,
                                        std::vector<float>* dbg_after_b0) {
    if (residency_ == VisionWeightResidency::Cpu) {
        encode_patches_cpu(patches_bf16, grid_h, grid_w, out_embeds_bf16, dbg_after_pe, dbg_after_b0);
        return;
    }
    if (residency_ == VisionWeightResidency::Device) {
        encode_patches_impl(patches_bf16, grid_h, grid_w, out_embeds_bf16, dbg_after_pe, dbg_after_b0);
        return;
    }
    // The arena and the scratch live only for this call. A throw mid-encode must not strand VRAM.
    try {
        encode_patches_impl(patches_bf16, grid_h, grid_w, out_embeds_bf16, dbg_after_pe, dbg_after_b0);
    } catch (...) {
        try {
            release_transient();
        } catch (...) {
        }
        throw;
    }
    release_transient();
}

void Qwen4VisionEncoder::encode_patches_impl(const uint16_t* patches_bf16, int grid_h, int grid_w,
                                             std::vector<uint16_t>& out_embeds_bf16,
                                             std::vector<float>* dbg_after_pe,
                                             std::vector<float>* dbg_after_b0) {
    if (grid_h <= 0 || grid_w <= 0 || (grid_h % 2) != 0 || (grid_w % 2) != 0) {
        throw std::runtime_error("encode_patches: grid_h and grid_w must be positive even integers");
    }
    const int N = grid_h * grid_w;
    const int P = cfg_.in_channels * cfg_.temporal_patch_size * cfg_.patch_size * cfg_.patch_size; // 1536
    ensure_scratch(N);
    // The QKV scratch can hold the patch input until the first transformer block.
    l0_.h2d(d_qkv_, patches_bf16, (size_t)N * P * 2u);
    l0_.sync();
    encode_d_qkv_impl(N, grid_h, grid_w, nullptr, out_embeds_bf16, dbg_after_pe, dbg_after_b0);
}

void Qwen4VisionEncoder::encode_d_qkv_impl(int N, int grid_h, int grid_w, void* d_patch_coords,
                                           std::vector<uint16_t>& out_embeds_bf16,
                                           std::vector<float>* dbg_after_pe,
                                           std::vector<float>* dbg_after_b0) {
    if (N <= 0 || (N % 4) != 0 || grid_h <= 0 || grid_w <= 0 || (grid_h % 2) != 0 || (grid_w % 2) != 0) {
        throw std::runtime_error("encode_d_qkv_impl: invalid patch count or grid geometry");
    }
    const int N_merged = N / 4;
    const int D = cfg_.hidden_size;       // 1152
    const int I = cfg_.intermediate_size; // 4304
    const int P = cfg_.in_channels * cfg_.temporal_patch_size * cfg_.patch_size * cfg_.patch_size; // 1536
    const int M_in = D * 4;               // 4608
    const int O = cfg_.out_hidden_size;   // 2048
    const float eps = cfg_.layernorm_eps;
    const int heads = cfg_.num_heads;
    const int padded_n = (N + 31) & ~31;

    const bool streamed = residency_ == VisionWeightResidency::HostRam;
    bool bcs_double_buf = false;
    const int total_groups = 1 + cfg_.depth + 1; // stem + depth blocks + merger
    auto group_span = [&](int g, size_t& off, size_t& bytes) {
        if (g == 0) {
            off = host_layout_.stem_offset;
            bytes = host_layout_.stem.bytes;
        } else if (g <= cfg_.depth) {
            off = host_layout_.blocks_offset + host_layout_.block.bytes * (size_t)(g - 1);
            bytes = host_layout_.block.bytes;
        } else {
            off = host_layout_.merger_offset;
            bytes = host_layout_.merger.bytes;
        }
    };
    void* arenas[2] = {nullptr, nullptr};
    auto begin_streamed_group = [&](int g) -> uint8_t* {
        if (!bcs_double_buf) {
            size_t off = 0, bytes = 0;
            group_span(g, off, bytes);
            stage_group(off, bytes);
            return static_cast<uint8_t*>(d_arena_);
        }
        const int cur = g & 1;
        const int nxt = cur ^ 1;
        l0_.ccs_wait(ev_copy_done_[cur]);
        ze_check(zeCommandListAppendEventReset(l0_.active_cl_, ev_copy_done_[cur]), "EventReset(ccs,vis_copy)");
        l0_.barrier(); // Invalidate CCS L1/L2 caches after BCS1 DMA wrote arenas[cur]
        if (g + 1 < total_groups) {
            if (g >= 1) {
                l0_.bcs2_wait(ev_ccs_done_[nxt]);
                ze_command_list_handle_t bcl = l0_.copy_cl2_ ? l0_.copy_cl2_ : l0_.copy_cl_;
                ze_check(zeCommandListAppendEventReset(bcl, ev_ccs_done_[nxt]), "EventReset(bcs,vis_ccs)");
            }
            size_t noff = 0, nbytes = 0;
            group_span(g + 1, noff, nbytes);
            l0_.h2d_bcs2(arenas[nxt], host_weights_ + noff, nbytes, ev_copy_done_[nxt]);
        }
        return static_cast<uint8_t*>(arenas[cur]);
    };
    auto end_streamed_group = [&](int g) {
        if (bcs_double_buf && g + 2 < total_groups) {
            l0_.ccs_barrier_signal(ev_ccs_done_[g & 1]);
        }
    };

    if (streamed) {
        ensure_transient();
        arenas[0] = d_arena_;
        arenas[1] = d_arena_alt_;
        bcs_double_buf = (d_arena_alt_ != nullptr && bcs_ev_pool_ != nullptr && l0_.has_copy_engine());
        if (bcs_double_buf) {
            l0_.event_host_reset(ev_copy_done_[0]);
            l0_.event_host_reset(ev_copy_done_[1]);
            l0_.event_host_reset(ev_ccs_done_[0]);
            l0_.event_host_reset(ev_ccs_done_[1]);
            size_t off0 = 0, bytes0 = 0;
            group_span(0, off0, bytes0);
            l0_.h2d_bcs2(arenas[0], host_weights_ + off0, bytes0, ev_copy_done_[0]);
        }
    }

    l0_.memset_zero(d_v_, static_cast<size_t>(heads) * kVisionHeadWidth * padded_n * 2u);

    if (streamed) {
        uint8_t* arena = begin_streamed_group(0);
        d_patch_w_ = arena + host_layout_.stem.offset[0];
        d_patch_b_ = arena + host_layout_.stem.offset[1];
        d_pos_emb_ = arena + host_layout_.stem.offset[2];
    }

    launch_gemm(d_qkv_, d_patch_w_, d_patch_b_, d_hidden_, N, D, P);
    if (d_patch_coords != nullptr) {
        l0_.launch(k_pos_add_sparse_, (uint32_t)((D + 127) / 128), (uint32_t)N, 1, 128, 1, 1,
                   d_hidden_, d_pos_emb_, d_patch_coords, N, D, grid_h, grid_w, cfg_.pos_grid_side);
    } else {
        l0_.launch(k_pos_add_, (uint32_t)((D + 127) / 128), (uint32_t)N, 1, 128, 1, 1,
                   d_hidden_, d_pos_emb_, N, D, grid_h, grid_w, cfg_.pos_grid_side);
    }
    if (streamed) end_streamed_group(0);

    if (dbg_after_pe) {
        std::vector<uint16_t> tmp((size_t)N * D);
        l0_.d2h(tmp.data(), d_hidden_, tmp.size() * 2u);
        l0_.sync();
        dbg_after_pe->resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) (*dbg_after_pe)[i] = vision::bf16_to_f32_host(tmp[i]);
    }

    // 2. 27 Vision Transformer blocks
    for (int b = 0; b < cfg_.depth; ++b) {
        if (streamed) {
            uint8_t* arena = begin_streamed_group(1 + b);
            const std::vector<size_t>& o = host_layout_.block.offset;
            BlockWeights& staged = blocks_[(size_t)b];
            staged.norm1_w = arena + o[0];
            staged.norm1_b = arena + o[1];
            staged.qkv_w   = arena + o[2];
            staged.qkv_b   = arena + o[3];
            staged.proj_w  = arena + o[4];
            staged.proj_b  = arena + o[5];
            staged.norm2_w = arena + o[6];
            staged.norm2_b = arena + o[7];
            staged.fc1_w   = arena + o[8];
            staged.fc1_b   = arena + o[9];
            staged.fc2_w   = arena + o[10];
            staged.fc2_b   = arena + o[11];
        }
        const auto& bw = blocks_[(size_t)b];
        // Pre-attention LayerNorm -> QKV -> 2D Axial RoPE -> Full Bidirectional SDPA -> Proj -> Residual
        l0_.launch(k_ln_, (uint32_t)N, 1, 1, 256, 1, 1,
                   d_hidden_, bw.norm1_w, bw.norm1_b, d_norm_, D, eps);
        launch_gemm(d_norm_, bw.qkv_w, bw.qkv_b, d_qkv_, N, 3 * D, D);
        if (d_patch_coords != nullptr) {
            l0_.launch(k_rope_2d_sparse_, (uint32_t)cfg_.num_heads, (uint32_t)N, 1, 64, 1, 1,
                       d_qkv_, d_inv_freq_, d_patch_coords, d_q_, d_k_, d_v_, N, padded_n);
        } else {
            l0_.launch(k_rope_2d_, (uint32_t)cfg_.num_heads, (uint32_t)N, 1, 64, 1, 1,
                       d_qkv_, d_inv_freq_, d_q_, d_k_, d_v_, N, grid_h, grid_w, padded_n);
        }
        if (k_sdpa_q128_ != nullptr) {
            // Single-launch fused online-softmax XMX FlashAttention (128 queries/WG, 2x K/V reuse).
            l0_.launch(k_sdpa_q128_, (uint32_t)((N + 127) / 128), (uint32_t)heads, 1, 128, 1, 1,
                       d_q_, d_k_, d_v_, d_norm_, N, padded_n, heads);
        } else if (k_sdpa_ != nullptr) {
            // Backward-compatible 64 queries/WG fused online-softmax XMX FlashAttention.
            l0_.launch(k_sdpa_, (uint32_t)((N + 63) / 64), (uint32_t)heads, 1, 128, 1, 1,
                       d_q_, d_k_, d_v_, d_norm_, N, padded_n, heads);
        } else {
            for (int start = 0; start < N; start += kVisionQueryBatch) {
                const int count = std::min(kVisionQueryBatch, N - start);
                l0_.launch(k_qk_, (uint32_t)((N + 127) / 128), (uint32_t)((count + 15) / 16),
                           (uint32_t)heads, 64, 1, 1, d_q_, d_k_, d_scores_, N, padded_n, start, count);
                l0_.launch(k_softmax_, (uint32_t)count, (uint32_t)heads, 1, 128, 1, 1,
                           d_scores_, d_probs_, d_reciprocals_, N, padded_n);
                l0_.launch(k_pv_, 1, (uint32_t)((count + 15) / 16), (uint32_t)heads, 64, 1, 1,
                           d_probs_, d_v_, d_norm_, d_reciprocals_, padded_n, start, count, heads);
            }
        }
        launch_gemm(d_norm_, bw.proj_w, bw.proj_b, d_hidden_, N, D, D, Epilogue::Residual);

        // Pre-MLP LayerNorm -> fc1+GELU -> fc2+residual
        l0_.launch(k_ln_, (uint32_t)N, 1, 1, 256, 1, 1,
                   d_hidden_, bw.norm2_w, bw.norm2_b, d_norm_, D, eps);
        launch_gemm(d_norm_, bw.fc1_w, bw.fc1_b, d_mlp_mid_, N, I, D, Epilogue::GeluTanh);
        launch_gemm(d_mlp_mid_, bw.fc2_w, bw.fc2_b, d_hidden_, N, D, I, Epilogue::Residual);
        if (streamed) end_streamed_group(1 + b);

        if (b == 0 && dbg_after_b0) {
            std::vector<uint16_t> tmp((size_t)N * D);
            l0_.d2h(tmp.data(), d_hidden_, tmp.size() * 2u);
            l0_.sync();
            dbg_after_b0->resize(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) (*dbg_after_b0)[i] = vision::bf16_to_f32_host(tmp[i]);
        }
    }

    // 3. PatchMerger: LayerNorm(1152) -> reinterpret [N/4, 4608] -> fc1 -> exact GELU -> fc2 -> [N/4, 2048]
    if (streamed) {
        uint8_t* arena = begin_streamed_group(1 + cfg_.depth);
        const std::vector<size_t>& o = host_layout_.merger.offset;
        d_merger_norm_w_ = arena + o[0];
        d_merger_norm_b_ = arena + o[1];
        d_merger_fc1_w_  = arena + o[2];
        d_merger_fc1_b_  = arena + o[3];
        d_merger_fc2_w_  = arena + o[4];
        d_merger_fc2_b_  = arena + o[5];
    }
    l0_.launch(k_ln_, (uint32_t)N, 1, 1, 256, 1, 1,
               d_hidden_, d_merger_norm_w_, d_merger_norm_b_, d_norm_, D, eps);
    launch_gemm(d_norm_, d_merger_fc1_w_, d_merger_fc1_b_, d_mlp_mid_, N_merged, M_in, M_in, Epilogue::GeluErf);
    launch_gemm(d_mlp_mid_, d_merger_fc2_w_, d_merger_fc2_b_, d_norm_, N_merged, O, M_in);
    if (streamed) end_streamed_group(1 + cfg_.depth);

    out_embeds_bf16.resize((size_t)N_merged * (size_t)O);
    l0_.d2h(out_embeds_bf16.data(), d_norm_, out_embeds_bf16.size() * 2u);
    l0_.sync();
}


namespace {

inline float cpu_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t cpu_f32_to_bf16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float cpu_vis_gelu_tanh(float x) noexcept {
    const float inner = 0.7978845608028654f * x * std::fma(0.044715f * x, x, 1.0f);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float cpu_vis_gelu_exact(float x) noexcept {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
}

template <class Fn>
void cpu_parallel_for(int count, int n_threads, Fn&& fn) {
    if (count <= 0) return;
    const int nt = std::max(1, std::min(n_threads, count));
    if (nt == 1) {
        fn(0, count);
        return;
    }
    std::atomic<int> next{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::exception_ptr first_err;
    const int chunk = std::max(1, count / (nt * 4));
    std::vector<std::thread> pool;
    pool.reserve((size_t)(nt - 1));
    auto worker = [&]() {
        try {
            while (!failed.load(std::memory_order_relaxed)) {
                int start = next.fetch_add(chunk, std::memory_order_relaxed);
                if (start >= count) break;
                int end = std::min(count, start + chunk);
                fn(start, end);
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_err) first_err = std::current_exception();
        }
    };
    for (int t = 1; t < nt; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
    if (first_err) std::rethrow_exception(first_err);
}

inline void cpu_store_epilogue(uint16_t* dst, float val, int epilogue) noexcept {
    const uint16_t rounded = cpu_f32_to_bf16(val);
    const float x = cpu_bf16_to_f32(rounded);
    switch (epilogue) {
    case 1: *dst = cpu_f32_to_bf16(cpu_vis_gelu_tanh(x)); break;
    case 2: *dst = cpu_f32_to_bf16(cpu_vis_gelu_exact(x)); break;
    case 3: *dst = cpu_f32_to_bf16(cpu_bf16_to_f32(*dst) + x); break;
    default: *dst = rounded; break;
    }
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx512bf16,avx512f,avx512vl")))
void cpu_gemm_bf16_rows_avx512bf16(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
                                    uint16_t* Y, int m0, int m1, int N, int K, int epilogue) {
    const int k32 = K & ~31;
    int m = m0;
    for (; m + 3 < m1; m += 4) {
        const uint16_t* a0 = A + (size_t)(m + 0) * K;
        const uint16_t* a1 = A + (size_t)(m + 1) * K;
        const uint16_t* a2 = A + (size_t)(m + 2) * K;
        const uint16_t* a3 = A + (size_t)(m + 3) * K;
        uint16_t* y0 = Y + (size_t)(m + 0) * N;
        uint16_t* y1 = Y + (size_t)(m + 1) * N;
        uint16_t* y2 = Y + (size_t)(m + 2) * N;
        uint16_t* y3 = Y + (size_t)(m + 3) * N;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const uint16_t* w0 = W + (size_t)(n + 0) * K;
            const uint16_t* w1 = W + (size_t)(n + 1) * K;
            const uint16_t* w2 = W + (size_t)(n + 2) * K;
            const uint16_t* w3 = W + (size_t)(n + 3) * K;
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
            for (int k = 0; k < k32; k += 32) {
                __m512bh va0 = (__m512bh)_mm512_loadu_si512(a0 + k);
                __m512bh va1 = (__m512bh)_mm512_loadu_si512(a1 + k);
                __m512bh va2 = (__m512bh)_mm512_loadu_si512(a2 + k);
                __m512bh va3 = (__m512bh)_mm512_loadu_si512(a3 + k);
                __m512bh vw0 = (__m512bh)_mm512_loadu_si512(w0 + k);
                __m512bh vw1 = (__m512bh)_mm512_loadu_si512(w1 + k);
                __m512bh vw2 = (__m512bh)_mm512_loadu_si512(w2 + k);
                __m512bh vw3 = (__m512bh)_mm512_loadu_si512(w3 + k);
                c00 = _mm512_dpbf16_ps(c00, va0, vw0); c01 = _mm512_dpbf16_ps(c01, va0, vw1);
                c02 = _mm512_dpbf16_ps(c02, va0, vw2); c03 = _mm512_dpbf16_ps(c03, va0, vw3);
                c10 = _mm512_dpbf16_ps(c10, va1, vw0); c11 = _mm512_dpbf16_ps(c11, va1, vw1);
                c12 = _mm512_dpbf16_ps(c12, va1, vw2); c13 = _mm512_dpbf16_ps(c13, va1, vw3);
                c20 = _mm512_dpbf16_ps(c20, va2, vw0); c21 = _mm512_dpbf16_ps(c21, va2, vw1);
                c22 = _mm512_dpbf16_ps(c22, va2, vw2); c23 = _mm512_dpbf16_ps(c23, va2, vw3);
                c30 = _mm512_dpbf16_ps(c30, va3, vw0); c31 = _mm512_dpbf16_ps(c31, va3, vw1);
                c32 = _mm512_dpbf16_ps(c32, va3, vw2); c33 = _mm512_dpbf16_ps(c33, va3, vw3);
            }
            float s[4][4] = {
                {_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)},
                {_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)},
                {_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)},
                {_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)},
            };
            const uint16_t* ap[4] = {a0, a1, a2, a3};
            const uint16_t* wp[4] = {w0, w1, w2, w3};
            for (int k = k32; k < K; ++k) {
                float fa[4] = {cpu_bf16_to_f32(ap[0][k]), cpu_bf16_to_f32(ap[1][k]), cpu_bf16_to_f32(ap[2][k]), cpu_bf16_to_f32(ap[3][k])};
                float fw[4] = {cpu_bf16_to_f32(wp[0][k]), cpu_bf16_to_f32(wp[1][k]), cpu_bf16_to_f32(wp[2][k]), cpu_bf16_to_f32(wp[3][k])};
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c) s[r][c] += fa[r] * fw[c];
            }
            float b[4] = {cpu_bf16_to_f32(bias[n+0]), cpu_bf16_to_f32(bias[n+1]), cpu_bf16_to_f32(bias[n+2]), cpu_bf16_to_f32(bias[n+3])};
            uint16_t* yp[4] = {y0, y1, y2, y3};
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) cpu_store_epilogue(&yp[r][n + c], s[r][c] + b[c], epilogue);
        }
        for (; n < N; ++n) {
            const uint16_t* wn = W + (size_t)n * K;
            float bv = cpu_bf16_to_f32(bias[n]);
            const uint16_t* ap[4] = {a0, a1, a2, a3};
            uint16_t* yp[4] = {y0, y1, y2, y3};
            for (int r = 0; r < 4; ++r) {
                __m512 acc = _mm512_setzero_ps();
                for (int k = 0; k < k32; k += 32) {
                    acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(ap[r] + k), (__m512bh)_mm512_loadu_si512(wn + k));
                }
                float sum = _mm512_reduce_add_ps(acc);
                for (int k = k32; k < K; ++k) sum += cpu_bf16_to_f32(ap[r][k]) * cpu_bf16_to_f32(wn[k]);
                cpu_store_epilogue(&yp[r][n], sum + bv, epilogue);
            }
        }
    }
    for (; m < m1; ++m) {
        const uint16_t* am = A + (size_t)m * K;
        uint16_t* ym = Y + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            const uint16_t* wn = W + (size_t)n * K;
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < k32; k += 32) {
                acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(am + k), (__m512bh)_mm512_loadu_si512(wn + k));
            }
            float sum = _mm512_reduce_add_ps(acc);
            for (int k = k32; k < K; ++k) sum += cpu_bf16_to_f32(am[k]) * cpu_bf16_to_f32(wn[k]);
            cpu_store_epilogue(&ym[n], sum + cpu_bf16_to_f32(bias[n]), epilogue);
        }
    }
}
#endif


#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma")))
inline __m256 cpu_load_bf16x8(const uint16_t* p) noexcept {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m256i w = _mm256_cvtepu16_epi32(b);
    return _mm256_castsi256_ps(_mm256_slli_epi32(w, 16));
}

__attribute__((target("avx2,fma")))
inline float cpu_hsum256(__m256 v) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
void cpu_gemm_bf16_rows_avx2(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
                             uint16_t* Y, int m0, int m1, int N, int K, int epilogue) {
    const int k8 = K & ~7;
    int m = m0;
    for (; m + 3 < m1; m += 4) {
        const uint16_t* ap[4] = {
            A + (size_t)(m + 0) * K, A + (size_t)(m + 1) * K,
            A + (size_t)(m + 2) * K, A + (size_t)(m + 3) * K};
        uint16_t* yp[4] = {
            Y + (size_t)(m + 0) * N, Y + (size_t)(m + 1) * N,
            Y + (size_t)(m + 2) * N, Y + (size_t)(m + 3) * N};
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const uint16_t* wp[4] = {
                W + (size_t)(n + 0) * K, W + (size_t)(n + 1) * K,
                W + (size_t)(n + 2) * K, W + (size_t)(n + 3) * K};
            __m256 c[4][4];
            for (int r = 0; r < 4; ++r)
                for (int col = 0; col < 4; ++col) c[r][col] = _mm256_setzero_ps();
            for (int k = 0; k < k8; k += 8) {
                const __m256 va0 = cpu_load_bf16x8(ap[0] + k);
                const __m256 va1 = cpu_load_bf16x8(ap[1] + k);
                const __m256 va2 = cpu_load_bf16x8(ap[2] + k);
                const __m256 va3 = cpu_load_bf16x8(ap[3] + k);
                const __m256 vw0 = cpu_load_bf16x8(wp[0] + k);
                const __m256 vw1 = cpu_load_bf16x8(wp[1] + k);
                const __m256 vw2 = cpu_load_bf16x8(wp[2] + k);
                const __m256 vw3 = cpu_load_bf16x8(wp[3] + k);
                c[0][0] = _mm256_fmadd_ps(va0, vw0, c[0][0]);
                c[0][1] = _mm256_fmadd_ps(va0, vw1, c[0][1]);
                c[0][2] = _mm256_fmadd_ps(va0, vw2, c[0][2]);
                c[0][3] = _mm256_fmadd_ps(va0, vw3, c[0][3]);
                c[1][0] = _mm256_fmadd_ps(va1, vw0, c[1][0]);
                c[1][1] = _mm256_fmadd_ps(va1, vw1, c[1][1]);
                c[1][2] = _mm256_fmadd_ps(va1, vw2, c[1][2]);
                c[1][3] = _mm256_fmadd_ps(va1, vw3, c[1][3]);
                c[2][0] = _mm256_fmadd_ps(va2, vw0, c[2][0]);
                c[2][1] = _mm256_fmadd_ps(va2, vw1, c[2][1]);
                c[2][2] = _mm256_fmadd_ps(va2, vw2, c[2][2]);
                c[2][3] = _mm256_fmadd_ps(va2, vw3, c[2][3]);
                c[3][0] = _mm256_fmadd_ps(va3, vw0, c[3][0]);
                c[3][1] = _mm256_fmadd_ps(va3, vw1, c[3][1]);
                c[3][2] = _mm256_fmadd_ps(va3, vw2, c[3][2]);
                c[3][3] = _mm256_fmadd_ps(va3, vw3, c[3][3]);
            }
            float s[4][4];
            for (int r = 0; r < 4; ++r)
                for (int col = 0; col < 4; ++col) s[r][col] = cpu_hsum256(c[r][col]);
            for (int k = k8; k < K; ++k) {
                const float fa[4] = {cpu_bf16_to_f32(ap[0][k]), cpu_bf16_to_f32(ap[1][k]),
                                     cpu_bf16_to_f32(ap[2][k]), cpu_bf16_to_f32(ap[3][k])};
                const float fw[4] = {cpu_bf16_to_f32(wp[0][k]), cpu_bf16_to_f32(wp[1][k]),
                                     cpu_bf16_to_f32(wp[2][k]), cpu_bf16_to_f32(wp[3][k])};
                for (int r = 0; r < 4; ++r)
                    for (int col = 0; col < 4; ++col) s[r][col] += fa[r] * fw[col];
            }
            const float b[4] = {cpu_bf16_to_f32(bias[n + 0]), cpu_bf16_to_f32(bias[n + 1]),
                                cpu_bf16_to_f32(bias[n + 2]), cpu_bf16_to_f32(bias[n + 3])};
            for (int r = 0; r < 4; ++r)
                for (int col = 0; col < 4; ++col)
                    cpu_store_epilogue(&yp[r][n + col], s[r][col] + b[col], epilogue);
        }
        for (; n < N; ++n) {
            const uint16_t* wn = W + (size_t)n * K;
            const float bv = cpu_bf16_to_f32(bias[n]);
            for (int r = 0; r < 4; ++r) {
                __m256 acc = _mm256_setzero_ps();
                for (int k = 0; k < k8; k += 8)
                    acc = _mm256_fmadd_ps(cpu_load_bf16x8(ap[r] + k), cpu_load_bf16x8(wn + k), acc);
                float sum = cpu_hsum256(acc);
                for (int k = k8; k < K; ++k)
                    sum += cpu_bf16_to_f32(ap[r][k]) * cpu_bf16_to_f32(wn[k]);
                cpu_store_epilogue(&yp[r][n], sum + bv, epilogue);
            }
        }
    }
    for (; m < m1; ++m) {
        const uint16_t* am = A + (size_t)m * K;
        uint16_t* ym = Y + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            const uint16_t* wn = W + (size_t)n * K;
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < k8; k += 8)
                acc = _mm256_fmadd_ps(cpu_load_bf16x8(am + k), cpu_load_bf16x8(wn + k), acc);
            float sum = cpu_hsum256(acc);
            for (int k = k8; k < K; ++k)
                sum += cpu_bf16_to_f32(am[k]) * cpu_bf16_to_f32(wn[k]);
            cpu_store_epilogue(&ym[n], sum + cpu_bf16_to_f32(bias[n]), epilogue);
        }
    }
}
#endif

void cpu_gemm_bf16_rows_scalar(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
                               uint16_t* Y, int m0, int m1, int N, int K, int epilogue) {
    for (int m = m0; m < m1; ++m) {
        const uint16_t* am = A + (size_t)m * K;
        uint16_t* ym = Y + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            const uint16_t* wn = W + (size_t)n * K;
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum += cpu_bf16_to_f32(am[k]) * cpu_bf16_to_f32(wn[k]);
            cpu_store_epilogue(&ym[n], sum + cpu_bf16_to_f32(bias[n]), epilogue);
        }
    }
}

void cpu_gemm_bf16(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
                   uint16_t* Y, int M, int N, int K, int epilogue, int n_threads) {
#if defined(__x86_64__) && defined(__GNUC__)
    static const bool has_avx512bf16 = __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512f");
    static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    static const bool has_avx512bf16 = false;
    static const bool has_avx2 = false;
#endif
    static const bool force_scalar = env_flag_on("XE_VISION_CPU_SCALAR");
    cpu_parallel_for(M, n_threads, [&](int m0, int m1) {
#if defined(__x86_64__) && defined(__GNUC__)
        if (!force_scalar && has_avx512bf16) {
            cpu_gemm_bf16_rows_avx512bf16(A, W, bias, Y, m0, m1, N, K, epilogue);
            return;
        }
        if (!force_scalar && has_avx2) {
            cpu_gemm_bf16_rows_avx2(A, W, bias, Y, m0, m1, N, K, epilogue);
            return;
        }
#endif
        cpu_gemm_bf16_rows_scalar(A, W, bias, Y, m0, m1, N, K, epilogue);
    });
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx512f")))
inline __m512 cpu_fast_exp16_avx512(__m512 x) {
    const __m512 v_min   = _mm512_set1_ps(-87.33654475f);
    const __m512 v_max   = _mm512_set1_ps(88.72283905f);
    const __m512 v_log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 v_ln2hi = _mm512_set1_ps(0.693359375f);
    const __m512 v_ln2lo = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 v_c1    = _mm512_set1_ps(1.0f);
    const __m512 v_c2    = _mm512_set1_ps(0.5f);
    const __m512 v_c3    = _mm512_set1_ps(0.1666666716337204f);
    const __m512 v_c4    = _mm512_set1_ps(0.0416666679084301f);
    const __m512 v_c5    = _mm512_set1_ps(0.008333333767950535f);
    x = _mm512_max_ps(v_min, _mm512_min_ps(v_max, x));
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, v_ln2hi, x);
    r = _mm512_fnmadd_ps(n, v_ln2lo, r);
    __m512 poly = _mm512_fmadd_ps(v_c5, r, v_c4);
    poly = _mm512_fmadd_ps(poly, r, v_c3);
    poly = _mm512_fmadd_ps(poly, r, v_c2);
    poly = _mm512_fmadd_ps(poly, r, v_c1);
    poly = _mm512_fmadd_ps(poly, r, v_c1);
    return _mm512_scalef_ps(poly, n);
}

__attribute__((target("avx512bf16,avx512f,avx512vl")))
void cpu_attn_qblock_avx512bf16(const uint16_t* qh, const uint16_t* kh, const float* vh,
                                uint16_t* norm_out, int h, int N, int D, int hd, int hd_bf16, int hd_f32,
                                int q0, int q1, float attn_scale, float* scores4) {
    const int n16 = N & ~15;
    int i = q0;
    for (; i + 3 < q1; i += 4) {
        const uint16_t* qr0 = qh + (size_t)(i + 0) * hd_bf16;
        const uint16_t* qr1 = qh + (size_t)(i + 1) * hd_bf16;
        const uint16_t* qr2 = qh + (size_t)(i + 2) * hd_bf16;
        const uint16_t* qr3 = qh + (size_t)(i + 3) * hd_bf16;
        float* s0 = scores4 + (size_t)0 * N;
        float* s1 = scores4 + (size_t)1 * N;
        float* s2 = scores4 + (size_t)2 * N;
        float* s3 = scores4 + (size_t)3 * N;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;

        int j = 0;
        if (hd_bf16 == 96) {
            // Fast path for Qwen4 ViT (hd=72, padded to 96 BF16 = 3 ZMM vectors per token).
            __m512bh vq00 = (__m512bh)_mm512_loadu_si512(qr0 + 0);
            __m512bh vq01 = (__m512bh)_mm512_loadu_si512(qr0 + 32);
            __m512bh vq02 = (__m512bh)_mm512_loadu_si512(qr0 + 64);
            __m512bh vq10 = (__m512bh)_mm512_loadu_si512(qr1 + 0);
            __m512bh vq11 = (__m512bh)_mm512_loadu_si512(qr1 + 32);
            __m512bh vq12 = (__m512bh)_mm512_loadu_si512(qr1 + 64);
            __m512bh vq20 = (__m512bh)_mm512_loadu_si512(qr2 + 0);
            __m512bh vq21 = (__m512bh)_mm512_loadu_si512(qr2 + 32);
            __m512bh vq22 = (__m512bh)_mm512_loadu_si512(qr2 + 64);
            __m512bh vq30 = (__m512bh)_mm512_loadu_si512(qr3 + 0);
            __m512bh vq31 = (__m512bh)_mm512_loadu_si512(qr3 + 32);
            __m512bh vq32 = (__m512bh)_mm512_loadu_si512(qr3 + 64);
            for (; j + 3 < N; j += 4) {
                const uint16_t* k0 = kh + (size_t)(j + 0) * 96;
                const uint16_t* k1 = kh + (size_t)(j + 1) * 96;
                const uint16_t* k2 = kh + (size_t)(j + 2) * 96;
                const uint16_t* k3 = kh + (size_t)(j + 3) * 96;
                __m512 c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33;
                {
                    __m512bh vk0 = (__m512bh)_mm512_loadu_si512(k0 + 0);
                    __m512bh vk1 = (__m512bh)_mm512_loadu_si512(k1 + 0);
                    __m512bh vk2 = (__m512bh)_mm512_loadu_si512(k2 + 0);
                    __m512bh vk3 = (__m512bh)_mm512_loadu_si512(k3 + 0);
                    c00 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq00, vk0);
                    c01 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq00, vk1);
                    c02 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq00, vk2);
                    c03 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq00, vk3);
                    c10 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq10, vk0);
                    c11 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq10, vk1);
                    c12 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq10, vk2);
                    c13 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq10, vk3);
                    c20 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq20, vk0);
                    c21 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq20, vk1);
                    c22 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq20, vk2);
                    c23 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq20, vk3);
                    c30 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq30, vk0);
                    c31 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq30, vk1);
                    c32 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq30, vk2);
                    c33 = _mm512_dpbf16_ps(_mm512_setzero_ps(), vq30, vk3);
                }
                {
                    __m512bh vk0 = (__m512bh)_mm512_loadu_si512(k0 + 32);
                    __m512bh vk1 = (__m512bh)_mm512_loadu_si512(k1 + 32);
                    __m512bh vk2 = (__m512bh)_mm512_loadu_si512(k2 + 32);
                    __m512bh vk3 = (__m512bh)_mm512_loadu_si512(k3 + 32);
                    c00 = _mm512_dpbf16_ps(c00, vq01, vk0); c01 = _mm512_dpbf16_ps(c01, vq01, vk1);
                    c02 = _mm512_dpbf16_ps(c02, vq01, vk2); c03 = _mm512_dpbf16_ps(c03, vq01, vk3);
                    c10 = _mm512_dpbf16_ps(c10, vq11, vk0); c11 = _mm512_dpbf16_ps(c11, vq11, vk1);
                    c12 = _mm512_dpbf16_ps(c12, vq11, vk2); c13 = _mm512_dpbf16_ps(c13, vq11, vk3);
                    c20 = _mm512_dpbf16_ps(c20, vq21, vk0); c21 = _mm512_dpbf16_ps(c21, vq21, vk1);
                    c22 = _mm512_dpbf16_ps(c22, vq21, vk2); c23 = _mm512_dpbf16_ps(c23, vq21, vk3);
                    c30 = _mm512_dpbf16_ps(c30, vq31, vk0); c31 = _mm512_dpbf16_ps(c31, vq31, vk1);
                    c32 = _mm512_dpbf16_ps(c32, vq31, vk2); c33 = _mm512_dpbf16_ps(c33, vq31, vk3);
                }
                {
                    __m512bh vk0 = (__m512bh)_mm512_loadu_si512(k0 + 64);
                    __m512bh vk1 = (__m512bh)_mm512_loadu_si512(k1 + 64);
                    __m512bh vk2 = (__m512bh)_mm512_loadu_si512(k2 + 64);
                    __m512bh vk3 = (__m512bh)_mm512_loadu_si512(k3 + 64);
                    c00 = _mm512_dpbf16_ps(c00, vq02, vk0); c01 = _mm512_dpbf16_ps(c01, vq02, vk1);
                    c02 = _mm512_dpbf16_ps(c02, vq02, vk2); c03 = _mm512_dpbf16_ps(c03, vq02, vk3);
                    c10 = _mm512_dpbf16_ps(c10, vq12, vk0); c11 = _mm512_dpbf16_ps(c11, vq12, vk1);
                    c12 = _mm512_dpbf16_ps(c12, vq12, vk2); c13 = _mm512_dpbf16_ps(c13, vq12, vk3);
                    c20 = _mm512_dpbf16_ps(c20, vq22, vk0); c21 = _mm512_dpbf16_ps(c21, vq22, vk1);
                    c22 = _mm512_dpbf16_ps(c22, vq22, vk2); c23 = _mm512_dpbf16_ps(c23, vq22, vk3);
                    c30 = _mm512_dpbf16_ps(c30, vq32, vk0); c31 = _mm512_dpbf16_ps(c31, vq32, vk1);
                    c32 = _mm512_dpbf16_ps(c32, vq32, vk2); c33 = _mm512_dpbf16_ps(c33, vq32, vk3);
                }
                const float d00 = _mm512_reduce_add_ps(c00) * attn_scale, d01 = _mm512_reduce_add_ps(c01) * attn_scale;
                const float d02 = _mm512_reduce_add_ps(c02) * attn_scale, d03 = _mm512_reduce_add_ps(c03) * attn_scale;
                const float d10 = _mm512_reduce_add_ps(c10) * attn_scale, d11 = _mm512_reduce_add_ps(c11) * attn_scale;
                const float d12 = _mm512_reduce_add_ps(c12) * attn_scale, d13 = _mm512_reduce_add_ps(c13) * attn_scale;
                const float d20 = _mm512_reduce_add_ps(c20) * attn_scale, d21 = _mm512_reduce_add_ps(c21) * attn_scale;
                const float d22 = _mm512_reduce_add_ps(c22) * attn_scale, d23 = _mm512_reduce_add_ps(c23) * attn_scale;
                const float d30 = _mm512_reduce_add_ps(c30) * attn_scale, d31 = _mm512_reduce_add_ps(c31) * attn_scale;
                const float d32 = _mm512_reduce_add_ps(c32) * attn_scale, d33 = _mm512_reduce_add_ps(c33) * attn_scale;
                s0[j+0] = d00; s0[j+1] = d01; s0[j+2] = d02; s0[j+3] = d03;
                s1[j+0] = d10; s1[j+1] = d11; s1[j+2] = d12; s1[j+3] = d13;
                s2[j+0] = d20; s2[j+1] = d21; s2[j+2] = d22; s2[j+3] = d23;
                s3[j+0] = d30; s3[j+1] = d31; s3[j+2] = d32; s3[j+3] = d33;
                m0 = std::max(m0, std::max(std::max(d00, d01), std::max(d02, d03)));
                m1 = std::max(m1, std::max(std::max(d10, d11), std::max(d12, d13)));
                m2 = std::max(m2, std::max(std::max(d20, d21), std::max(d22, d23)));
                m3 = std::max(m3, std::max(std::max(d30, d31), std::max(d32, d33)));
            }
        }
        for (; j < N; ++j) {
            const uint16_t* kj = kh + (size_t)j * hd_bf16;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int k = 0; k < hd_bf16; k += 32) {
                __m512bh vk = (__m512bh)_mm512_loadu_si512(kj + k);
                a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_loadu_si512(qr0 + k), vk);
                a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_loadu_si512(qr1 + k), vk);
                a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_loadu_si512(qr2 + k), vk);
                a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_loadu_si512(qr3 + k), vk);
            }
            const float d0 = _mm512_reduce_add_ps(a0) * attn_scale;
            const float d1 = _mm512_reduce_add_ps(a1) * attn_scale;
            const float d2 = _mm512_reduce_add_ps(a2) * attn_scale;
            const float d3 = _mm512_reduce_add_ps(a3) * attn_scale;
            s0[j] = d0; s1[j] = d1; s2[j] = d2; s3[j] = d3;
            if (d0 > m0) m0 = d0;
            if (d1 > m1) m1 = d1;
            if (d2 > m2) m2 = d2;
            if (d3 > m3) m3 = d3;
        }

        // Vectorized 16-wide softmax for all 4 rows
        float* s_ptrs[4] = {s0, s1, s2, s3};
        const float max_v[4] = {m0, m1, m2, m3};
        for (int r = 0; r < 4; ++r) {
            float* sr = s_ptrs[r];
            const __m512 vmax = _mm512_set1_ps(max_v[r]);
            __m512 vsum = _mm512_setzero_ps();
            int jj = 0;
            for (; jj < n16; jj += 16) {
                __m512 e = cpu_fast_exp16_avx512(_mm512_sub_ps(_mm512_loadu_ps(sr + jj), vmax));
                _mm512_storeu_ps(sr + jj, e);
                vsum = _mm512_add_ps(vsum, e);
            }
            float sum_e = _mm512_reduce_add_ps(vsum);
            for (; jj < N; ++jj) {
                float e = std::exp(sr[jj] - max_v[r]);
                sr[jj] = e;
                sum_e += e;
            }
            const float inv_s = 1.0f / sum_e;
            const __m512 vinv = _mm512_set1_ps(inv_s);
            jj = 0;
            for (; jj < n16; jj += 16) {
                _mm512_storeu_ps(sr + jj, _mm512_mul_ps(_mm512_loadu_ps(sr + jj), vinv));
            }
            for (; jj < N; ++jj) sr[jj] *= inv_s;
        }

        // Phase 3: P @ V (register-blocked 4 queries x 5 ZMM = 80 FP32 lanes for hd=72)
        if (hd_f32 == 80) {
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps(), a04 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps(), a14 = _mm512_setzero_ps();
            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps(), a24 = _mm512_setzero_ps();
            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps(), a34 = _mm512_setzero_ps();
            for (int jj = 0; jj < N; ++jj) {
                const float* vj = vh + (size_t)jj * 80;
                const __m512 v0 = _mm512_loadu_ps(vj + 0);
                const __m512 v1 = _mm512_loadu_ps(vj + 16);
                const __m512 v2 = _mm512_loadu_ps(vj + 32);
                const __m512 v3 = _mm512_loadu_ps(vj + 48);
                const __m512 v4 = _mm512_loadu_ps(vj + 64);
                const __m512 w0 = _mm512_set1_ps(s0[jj]);
                const __m512 w1 = _mm512_set1_ps(s1[jj]);
                const __m512 w2 = _mm512_set1_ps(s2[jj]);
                const __m512 w3 = _mm512_set1_ps(s3[jj]);
                a00 = _mm512_fmadd_ps(w0, v0, a00); a01 = _mm512_fmadd_ps(w0, v1, a01); a02 = _mm512_fmadd_ps(w0, v2, a02); a03 = _mm512_fmadd_ps(w0, v3, a03); a04 = _mm512_fmadd_ps(w0, v4, a04);
                a10 = _mm512_fmadd_ps(w1, v0, a10); a11 = _mm512_fmadd_ps(w1, v1, a11); a12 = _mm512_fmadd_ps(w1, v2, a12); a13 = _mm512_fmadd_ps(w1, v3, a13); a14 = _mm512_fmadd_ps(w1, v4, a14);
                a20 = _mm512_fmadd_ps(w2, v0, a20); a21 = _mm512_fmadd_ps(w2, v1, a21); a22 = _mm512_fmadd_ps(w2, v2, a22); a23 = _mm512_fmadd_ps(w2, v3, a23); a24 = _mm512_fmadd_ps(w2, v4, a24);
                a30 = _mm512_fmadd_ps(w3, v0, a30); a31 = _mm512_fmadd_ps(w3, v1, a31); a32 = _mm512_fmadd_ps(w3, v2, a32); a33 = _mm512_fmadd_ps(w3, v3, a33); a34 = _mm512_fmadd_ps(w3, v4, a34);
            }
            alignas(64) float tmp[4][80];
            _mm512_store_ps(tmp[0] + 0, a00); _mm512_store_ps(tmp[0] + 16, a01); _mm512_store_ps(tmp[0] + 32, a02); _mm512_store_ps(tmp[0] + 48, a03); _mm512_store_ps(tmp[0] + 64, a04);
            _mm512_store_ps(tmp[1] + 0, a10); _mm512_store_ps(tmp[1] + 16, a11); _mm512_store_ps(tmp[1] + 32, a12); _mm512_store_ps(tmp[1] + 48, a13); _mm512_store_ps(tmp[1] + 64, a14);
            _mm512_store_ps(tmp[2] + 0, a20); _mm512_store_ps(tmp[2] + 16, a21); _mm512_store_ps(tmp[2] + 32, a22); _mm512_store_ps(tmp[2] + 48, a23); _mm512_store_ps(tmp[2] + 64, a24);
            _mm512_store_ps(tmp[3] + 0, a30); _mm512_store_ps(tmp[3] + 16, a31); _mm512_store_ps(tmp[3] + 32, a32); _mm512_store_ps(tmp[3] + 48, a33); _mm512_store_ps(tmp[3] + 64, a34);
            for (int r = 0; r < 4; ++r) {
                uint16_t* dst = norm_out + (size_t)(i + r) * D + (size_t)h * hd;
                for (int d = 0; d < hd; ++d) dst[d] = cpu_f32_to_bf16(tmp[r][d]);
            }
        } else {
            std::vector<float> acc((size_t)4 * hd_f32, 0.0f);
            for (int jj = 0; jj < N; ++jj) {
                const float* vj = vh + (size_t)jj * hd_f32;
                const __m512 w0 = _mm512_set1_ps(s0[jj]), w1 = _mm512_set1_ps(s1[jj]);
                const __m512 w2 = _mm512_set1_ps(s2[jj]), w3 = _mm512_set1_ps(s3[jj]);
                for (int d = 0; d < hd_f32; d += 16) {
                    const __m512 vv = _mm512_loadu_ps(vj + d);
                    _mm512_storeu_ps(acc.data() + 0 * hd_f32 + d, _mm512_fmadd_ps(w0, vv, _mm512_loadu_ps(acc.data() + 0 * hd_f32 + d)));
                    _mm512_storeu_ps(acc.data() + 1 * hd_f32 + d, _mm512_fmadd_ps(w1, vv, _mm512_loadu_ps(acc.data() + 1 * hd_f32 + d)));
                    _mm512_storeu_ps(acc.data() + 2 * hd_f32 + d, _mm512_fmadd_ps(w2, vv, _mm512_loadu_ps(acc.data() + 2 * hd_f32 + d)));
                    _mm512_storeu_ps(acc.data() + 3 * hd_f32 + d, _mm512_fmadd_ps(w3, vv, _mm512_loadu_ps(acc.data() + 3 * hd_f32 + d)));
                }
            }
            for (int r = 0; r < 4; ++r) {
                uint16_t* dst = norm_out + (size_t)(i + r) * D + (size_t)h * hd;
                for (int d = 0; d < hd; ++d) dst[d] = cpu_f32_to_bf16(acc[(size_t)r * hd_f32 + d]);
            }
        }
    }

    // Remainder queries (< 4)
    for (; i < q1; ++i) {
        const uint16_t* qi = qh + (size_t)i * hd_bf16;
        float* sr = scores4;
        float max_s = -1e30f;
        for (int j = 0; j < N; ++j) {
            const uint16_t* kj = kh + (size_t)j * hd_bf16;
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < hd_bf16; k += 32) {
                acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(qi + k), (__m512bh)_mm512_loadu_si512(kj + k));
            }
            const float s = _mm512_reduce_add_ps(acc) * attn_scale;
            sr[j] = s;
            if (s > max_s) max_s = s;
        }
        const __m512 vmax = _mm512_set1_ps(max_s);
        __m512 vsum = _mm512_setzero_ps();
        int jj = 0;
        for (; jj < n16; jj += 16) {
            __m512 e = cpu_fast_exp16_avx512(_mm512_sub_ps(_mm512_loadu_ps(sr + jj), vmax));
            _mm512_storeu_ps(sr + jj, e);
            vsum = _mm512_add_ps(vsum, e);
        }
        float sum_e = _mm512_reduce_add_ps(vsum);
        for (; jj < N; ++jj) {
            float e = std::exp(sr[jj] - max_s);
            sr[jj] = e;
            sum_e += e;
        }
        const float inv_s = 1.0f / sum_e;
        std::vector<float> acc((size_t)hd_f32, 0.0f);
        for (jj = 0; jj < N; ++jj) {
            const __m512 w = _mm512_set1_ps(sr[jj] * inv_s);
            const float* vj = vh + (size_t)jj * hd_f32;
            for (int d = 0; d < hd_f32; d += 16) {
                _mm512_storeu_ps(acc.data() + d, _mm512_fmadd_ps(w, _mm512_loadu_ps(vj + d), _mm512_loadu_ps(acc.data() + d)));
            }
        }
        uint16_t* dst = norm_out + (size_t)i * D + (size_t)h * hd;
        for (int d = 0; d < hd; ++d) dst[d] = cpu_f32_to_bf16(acc[(size_t)d]);
    }
}
#endif


#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma")))
inline float cpu_dot_bf16_avx2(const uint16_t* a, const uint16_t* b, int n) noexcept {
    __m256 acc = _mm256_setzero_ps();
    int k = 0;
    for (; k + 7 < n; k += 8)
        acc = _mm256_fmadd_ps(cpu_load_bf16x8(a + k), cpu_load_bf16x8(b + k), acc);
    float sum = cpu_hsum256(acc);
    for (; k < n; ++k) sum += cpu_bf16_to_f32(a[k]) * cpu_bf16_to_f32(b[k]);
    return sum;
}

__attribute__((target("avx2,fma")))
inline __m256 cpu_fast_exp8_avx2(__m256 x) noexcept {
    const __m256 v_min   = _mm256_set1_ps(-87.33654475f);
    const __m256 v_max   = _mm256_set1_ps(88.72283905f);
    const __m256 v_log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_ln2hi = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 v_c1    = _mm256_set1_ps(1.0f);
    const __m256 v_c2    = _mm256_set1_ps(0.5f);
    const __m256 v_c3    = _mm256_set1_ps(0.1666666716337204f);
    const __m256 v_c4    = _mm256_set1_ps(0.0416666679084301f);
    const __m256 v_c5    = _mm256_set1_ps(0.008333333767950535f);
    x = _mm256_max_ps(v_min, _mm256_min_ps(v_max, x));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, v_ln2hi, x);
    r = _mm256_fnmadd_ps(n, v_ln2lo, r);
    __m256 poly = _mm256_fmadd_ps(v_c5, r, v_c4);
    poly = _mm256_fmadd_ps(poly, r, v_c3);
    poly = _mm256_fmadd_ps(poly, r, v_c2);
    poly = _mm256_fmadd_ps(poly, r, v_c1);
    poly = _mm256_fmadd_ps(poly, r, v_c1);
    const __m256i ni = _mm256_cvtps_epi32(n);
    const __m256i bits = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(poly, _mm256_castsi256_ps(bits));
}

__attribute__((target("avx2,fma")))
void cpu_attn_qblock_avx2(const uint16_t* qh, const uint16_t* kh, const float* vh,
                          uint16_t* norm_out, int h, int N, int D, int hd, int hd_bf16, int hd_f32,
                          int q0, int q1, float attn_scale, float* scores4) {
    const int n8 = N & ~7;
    const int d8 = hd_f32 & ~7;
    for (int i = q0; i < q1; ++i) {
        const uint16_t* qi = qh + (size_t)i * hd_bf16;
        float* sr = scores4;
        float max_s = -1e30f;
        for (int j = 0; j < N; ++j) {
            const uint16_t* kj = kh + (size_t)j * hd_bf16;
            const float s = cpu_dot_bf16_avx2(qi, kj, hd_bf16) * attn_scale;
            sr[j] = s;
            if (s > max_s) max_s = s;
        }
        const __m256 vmax = _mm256_set1_ps(max_s);
        __m256 vsum = _mm256_setzero_ps();
        int jj = 0;
        for (; jj < n8; jj += 8) {
            const __m256 e = cpu_fast_exp8_avx2(_mm256_sub_ps(_mm256_loadu_ps(sr + jj), vmax));
            _mm256_storeu_ps(sr + jj, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        float sum_e = cpu_hsum256(vsum);
        for (; jj < N; ++jj) {
            const float e = std::exp(sr[jj] - max_s);
            sr[jj] = e;
            sum_e += e;
        }
        const float inv_s = 1.0f / sum_e;
        alignas(32) float acc[256];
        const int acc_n = hd_f32 < 256 ? hd_f32 : 256;
        for (int d = 0; d < acc_n; d += 8) _mm256_store_ps(acc + d, _mm256_setzero_ps());
        for (jj = 0; jj < N; ++jj) {
            const __m256 w = _mm256_set1_ps(sr[jj] * inv_s);
            const float* vj = vh + (size_t)jj * hd_f32;
            for (int d = 0; d < d8; d += 8) {
                const __m256 vv = _mm256_loadu_ps(vj + d);
                _mm256_store_ps(acc + d, _mm256_fmadd_ps(w, vv, _mm256_load_ps(acc + d)));
            }
            for (int d = d8; d < hd_f32; ++d) acc[d] += (sr[jj] * inv_s) * vj[d];
        }
        uint16_t* dst = norm_out + (size_t)i * D + (size_t)h * hd;
        for (int d = 0; d < hd; ++d) dst[d] = cpu_f32_to_bf16(acc[d]);
    }
}
#endif

void cpu_attn_qblock_scalar(const uint16_t* qh, const uint16_t* kh, const float* vh,
                            uint16_t* norm_out, int h, int N, int D, int hd, int hd_bf16, int hd_f32,
                            int q0, int q1, float attn_scale, float* scores) {
    std::vector<float> acc((size_t)hd);
    for (int i = q0; i < q1; ++i) {
        const uint16_t* qi = qh + (size_t)i * hd_bf16;
        float max_s = -1e30f;
        for (int j = 0; j < N; ++j) {
            const uint16_t* kj = kh + (size_t)j * hd_bf16;
            float dot = 0.0f;
            for (int d = 0; d < hd; ++d) dot += cpu_bf16_to_f32(qi[d]) * cpu_bf16_to_f32(kj[d]);
            float s = dot * attn_scale;
            scores[j] = s;
            if (s > max_s) max_s = s;
        }
        float sum_e = 0.0f;
        for (int j = 0; j < N; ++j) {
            float e = std::exp(scores[j] - max_s);
            scores[j] = e;
            sum_e += e;
        }
        const float inv_sum = 1.0f / sum_e;
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (int j = 0; j < N; ++j) {
            const float w = scores[j] * inv_sum;
            const float* vj = vh + (size_t)j * hd_f32;
            for (int d = 0; d < hd; ++d) acc[(size_t)d] += w * vj[d];
        }
        uint16_t* dst = norm_out + (size_t)i * D + (size_t)h * hd;
        for (int d = 0; d < hd; ++d) dst[d] = cpu_f32_to_bf16(acc[(size_t)d]);
    }
}

void cpu_layernorm_bf16(const uint16_t* X, const uint16_t* W, const uint16_t* B,
                        uint16_t* Y, int N, int D, float eps, int n_threads) {
    cpu_parallel_for(N, n_threads, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* xr = X + (size_t)r * D;
            uint16_t* yr = Y + (size_t)r * D;
            float sum = 0.0f;
            for (int i = 0; i < D; ++i) sum += cpu_bf16_to_f32(xr[i]);
            const float mean = sum / (float)D;
            float var_sum = 0.0f;
            for (int i = 0; i < D; ++i) {
                float d = cpu_bf16_to_f32(xr[i]) - mean;
                var_sum = std::fma(d, d, var_sum);
            }
            const float inv_std = 1.0f / std::sqrt(var_sum / (float)D + eps);
            for (int i = 0; i < D; ++i) {
                float norm = (cpu_bf16_to_f32(xr[i]) - mean) * inv_std;
                yr[i] = cpu_f32_to_bf16(std::fma(norm, cpu_bf16_to_f32(W[i]), cpu_bf16_to_f32(B[i])));
            }
        }
    });
}

} // namespace

void Qwen4VisionEncoder::encode_patches_cpu(const uint16_t* patches_bf16, int grid_h, int grid_w,
                                            std::vector<uint16_t>& out_embeds_bf16,
                                            std::vector<float>* dbg_after_pe,
                                            std::vector<float>* dbg_after_b0) {
    if (grid_h <= 0 || grid_w <= 0 || (grid_h % 2) != 0 || (grid_w % 2) != 0) {
        throw std::runtime_error("encode_patches_cpu: grid_h and grid_w must be positive even integers");
    }
    const int N = grid_h * grid_w;
    const int N_merged = N / 4;
    const int D = cfg_.hidden_size;       // 1152
    const int I = cfg_.intermediate_size; // 4304
    const int P = cfg_.in_channels * cfg_.temporal_patch_size * cfg_.patch_size * cfg_.patch_size; // 1536
    const int M_in = D * 4;               // 4608
    const int O = cfg_.out_hidden_size;   // 2048
    const float eps = cfg_.layernorm_eps;
    const int heads = cfg_.num_heads;     // 16
    const int hd = cfg_.head_dim;         // 72
    const int half_hd = hd / 2;           // 36
    const int n_threads = (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));

    auto ptr_at = [&](size_t off) -> const uint16_t* {
        return reinterpret_cast<const uint16_t*>(host_weights_ + off);
    };

    std::vector<uint16_t> hidden((size_t)N * D);
    std::vector<uint16_t> norm((size_t)N * D);
    std::vector<uint16_t> qkv((size_t)N * 3 * D);
    std::vector<uint16_t> mlp_mid((size_t)std::max((size_t)N * I, (size_t)N_merged * M_in));
    const int hd_bf16 = (hd + 31) & ~31;
    const int hd_f32  = (hd + 15) & ~15;
    std::vector<uint16_t> q_hm((size_t)heads * N * hd_bf16, 0);
    std::vector<uint16_t> k_hm((size_t)heads * N * hd_bf16, 0);
    std::vector<float>    v_hm((size_t)heads * N * hd_f32, 0.0f);

    // 1. Stem: PatchEmbed GEMM + bilinear pos_embed add
    const size_t sbase = host_layout_.stem_offset;
    const uint16_t* patch_w = ptr_at(sbase + host_layout_.stem.offset[0]);
    const uint16_t* patch_b = ptr_at(sbase + host_layout_.stem.offset[1]);
    const uint16_t* pos_emb = ptr_at(sbase + host_layout_.stem.offset[2]);
    cpu_gemm_bf16(patches_bf16, patch_w, patch_b, hidden.data(), N, D, P, 0, n_threads);

    const int side = cfg_.pos_grid_side;
    const int blocks_w = grid_w >> 1;
    cpu_parallel_for(N, n_threads, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const int mw = p & 1;
            const int mh = (p >> 1) & 1;
            const int blk = p >> 2;
            const int bw = blk % blocks_w;
            const int bh = blk / blocks_w;
            const int row = (bh << 1) + mh;
            const int col = (bw << 1) + mw;

            const float src_h = (grid_h > 1) ? ((float)row * (float)(side - 1) / (float)(grid_h - 1)) : 0.0f;
            const float src_w = (grid_w > 1) ? ((float)col * (float)(side - 1) / (float)(grid_w - 1)) : 0.0f;
            const float fh = std::floor(src_h), fw = std::floor(src_w);
            const float dh = src_h - fh, dw = src_w - fw;
            const int h0 = std::clamp((int)fh, 0, side - 1);
            const int h1 = std::clamp(h0 + 1, 0, side - 1);
            const int w0 = std::clamp((int)fw, 0, side - 1);
            const int w1 = std::clamp(w0 + 1, 0, side - 1);
            const float w00 = (1.0f - dh) * (1.0f - dw);
            const float w01 = (1.0f - dh) * dw;
            const float w10 = dh * (1.0f - dw);
            const float w11 = dh * dw;

            const uint16_t* r00 = pos_emb + (size_t)(h0 * side + w0) * D;
            const uint16_t* r01 = pos_emb + (size_t)(h0 * side + w1) * D;
            const uint16_t* r10 = pos_emb + (size_t)(h1 * side + w0) * D;
            const uint16_t* r11 = pos_emb + (size_t)(h1 * side + w1) * D;
            uint16_t* dst = hidden.data() + (size_t)p * D;
            for (int d = 0; d < D; ++d) {
                float pe = std::fma(w00, cpu_bf16_to_f32(r00[d]),
                           std::fma(w01, cpu_bf16_to_f32(r01[d]),
                           std::fma(w10, cpu_bf16_to_f32(r10[d]), w11 * cpu_bf16_to_f32(r11[d]))));
                float pe_bf = cpu_bf16_to_f32(cpu_f32_to_bf16(pe));
                dst[d] = cpu_f32_to_bf16(cpu_bf16_to_f32(dst[d]) + pe_bf);
            }
        }
    });

    if (dbg_after_pe) {
        dbg_after_pe->resize(hidden.size());
        for (size_t i = 0; i < hidden.size(); ++i) (*dbg_after_pe)[i] = cpu_bf16_to_f32(hidden[i]);
    }

    std::vector<float> rope_cos((size_t)N * half_hd);
    std::vector<float> rope_sin((size_t)N * half_hd);
    for (int p = 0; p < N; ++p) {
        const int mw = p & 1;
        const int mh = (p >> 1) & 1;
        const int blk = p >> 2;
        const int bw = blk % blocks_w;
        const int bh = blk / blocks_w;
        const int row = (bh << 1) + mh;
        const int col = (bw << 1) + mw;
        float* cp = rope_cos.data() + (size_t)p * half_hd;
        float* sp = rope_sin.data() + (size_t)p * half_hd;
        for (int j = 0; j < half_hd; ++j) {
            const int pos = (j < 18) ? row : col;
            const int fi  = (j < 18) ? j : (j - 18);
            const float angle = (float)pos * inv_freq_[(size_t)fi];
            cp[j] = std::cos(angle);
            sp[j] = std::sin(angle);
        }
    }

    const float attn_scale = 1.0f / std::sqrt((float)hd);

    // 2. 27 Vision Transformer blocks
    for (int b = 0; b < cfg_.depth; ++b) {
        const size_t bbase = host_layout_.blocks_offset + host_layout_.block.bytes * (size_t)b;
        const auto& o = host_layout_.block.offset;
        const uint16_t* norm1_w = ptr_at(bbase + o[0]);
        const uint16_t* norm1_b = ptr_at(bbase + o[1]);
        const uint16_t* qkv_w   = ptr_at(bbase + o[2]);
        const uint16_t* qkv_b   = ptr_at(bbase + o[3]);
        const uint16_t* proj_w  = ptr_at(bbase + o[4]);
        const uint16_t* proj_b  = ptr_at(bbase + o[5]);
        const uint16_t* norm2_w = ptr_at(bbase + o[6]);
        const uint16_t* norm2_b = ptr_at(bbase + o[7]);
        const uint16_t* fc1_w   = ptr_at(bbase + o[8]);
        const uint16_t* fc1_b   = ptr_at(bbase + o[9]);
        const uint16_t* fc2_w   = ptr_at(bbase + o[10]);
        const uint16_t* fc2_b   = ptr_at(bbase + o[11]);

        cpu_layernorm_bf16(hidden.data(), norm1_w, norm1_b, norm.data(), N, D, eps, n_threads);
        cpu_gemm_bf16(norm.data(), qkv_w, qkv_b, qkv.data(), N, 3 * D, D, 0, n_threads);

        cpu_parallel_for(heads, n_threads, [&](int h0, int h1) {
            for (int h = h0; h < h1; ++h) {
                uint16_t* qh = q_hm.data() + (size_t)h * N * hd_bf16;
                uint16_t* kh = k_hm.data() + (size_t)h * N * hd_bf16;
                float*    vh = v_hm.data() + (size_t)h * N * hd_f32;
                for (int p = 0; p < N; ++p) {
                    const uint16_t* qkv_p = qkv.data() + (size_t)p * 3 * D;
                    const uint16_t* qs = qkv_p + (size_t)(0 * heads + h) * hd;
                    const uint16_t* ks = qkv_p + (size_t)(1 * heads + h) * hd;
                    const uint16_t* vs = qkv_p + (size_t)(2 * heads + h) * hd;
                    const float* cp = rope_cos.data() + (size_t)p * half_hd;
                    const float* sp = rope_sin.data() + (size_t)p * half_hd;
                    uint16_t* qd = qh + (size_t)p * hd_bf16;
                    uint16_t* kd = kh + (size_t)p * hd_bf16;
                    float*    vd = vh + (size_t)p * hd_f32;
                    for (int j = 0; j < half_hd; ++j) {
                        const float cs = cp[j], sn = sp[j];
                        const float q0 = cpu_bf16_to_f32(qs[j]);
                        const float q1 = cpu_bf16_to_f32(qs[j + half_hd]);
                        const float k0 = cpu_bf16_to_f32(ks[j]);
                        const float k1 = cpu_bf16_to_f32(ks[j + half_hd]);
                        qd[j]           = cpu_f32_to_bf16(std::fma(q0, cs, -q1 * sn));
                        qd[j + half_hd] = cpu_f32_to_bf16(std::fma(q1, cs,  q0 * sn));
                        kd[j]           = cpu_f32_to_bf16(std::fma(k0, cs, -k1 * sn));
                        kd[j + half_hd] = cpu_f32_to_bf16(std::fma(k1, cs,  k0 * sn));
                        vd[j]           = cpu_bf16_to_f32(vs[j]);
                        vd[j + half_hd] = cpu_bf16_to_f32(vs[j + half_hd]);
                    }
                }
            }
        });

#if defined(__x86_64__) && defined(__GNUC__)
        static const bool attn_avx512bf16 = __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512f");
        static const bool attn_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
        static const bool attn_avx512bf16 = false;
        static const bool attn_avx2 = false;
#endif
        static const bool attn_force_scalar = env_flag_on("XE_VISION_CPU_SCALAR");
        constexpr int kQBlock = 64;
        const int n_qblocks = (N + kQBlock - 1) / kQBlock;
        const int total_tiles = heads * n_qblocks;
        cpu_parallel_for(total_tiles, n_threads, [&](int t0, int t1) {
            std::vector<float> scores4((size_t)4 * (size_t)N);
            for (int t = t0; t < t1; ++t) {
                const int h = t / n_qblocks;
                const int qb = t % n_qblocks;
                const int q0 = qb * kQBlock;
                const int q1 = std::min(N, q0 + kQBlock);
                const uint16_t* qh = q_hm.data() + (size_t)h * N * hd_bf16;
                const uint16_t* kh = k_hm.data() + (size_t)h * N * hd_bf16;
                const float*    vh = v_hm.data() + (size_t)h * N * hd_f32;
#if defined(__x86_64__) && defined(__GNUC__)
                if (!attn_force_scalar && attn_avx512bf16) {
                    cpu_attn_qblock_avx512bf16(qh, kh, vh, norm.data(), h, N, D, hd, hd_bf16, hd_f32,
                                               q0, q1, attn_scale, scores4.data());
                    continue;
                }
                if (!attn_force_scalar && attn_avx2 && hd_f32 <= 256) {
                    cpu_attn_qblock_avx2(qh, kh, vh, norm.data(), h, N, D, hd, hd_bf16, hd_f32,
                                         q0, q1, attn_scale, scores4.data());
                    continue;
                }
#endif
                cpu_attn_qblock_scalar(qh, kh, vh, norm.data(), h, N, D, hd, hd_bf16, hd_f32,
                                       q0, q1, attn_scale, scores4.data());
            }
        });

        cpu_gemm_bf16(norm.data(), proj_w, proj_b, hidden.data(), N, D, D, 3, n_threads);
        cpu_layernorm_bf16(hidden.data(), norm2_w, norm2_b, norm.data(), N, D, eps, n_threads);
        cpu_gemm_bf16(norm.data(), fc1_w, fc1_b, mlp_mid.data(), N, I, D, 1, n_threads);
        cpu_gemm_bf16(mlp_mid.data(), fc2_w, fc2_b, hidden.data(), N, D, I, 3, n_threads);

        if (b == 0 && dbg_after_b0) {
            dbg_after_b0->resize(hidden.size());
            for (size_t i = 0; i < hidden.size(); ++i) (*dbg_after_b0)[i] = cpu_bf16_to_f32(hidden[i]);
        }
    }

    // 3. PatchMerger: LayerNorm(1152) -> reinterpret [N/4, 4608] -> fc1+GeluErf -> fc2 -> [N/4, 2048]
    const size_t mbase = host_layout_.merger_offset;
    const auto& mo = host_layout_.merger.offset;
    cpu_layernorm_bf16(hidden.data(), ptr_at(mbase + mo[0]), ptr_at(mbase + mo[1]), norm.data(), N, D, eps, n_threads);
    cpu_gemm_bf16(norm.data(), ptr_at(mbase + mo[2]), ptr_at(mbase + mo[3]), mlp_mid.data(), N_merged, M_in, M_in, 2, n_threads);
    out_embeds_bf16.resize((size_t)N_merged * (size_t)O);
    cpu_gemm_bf16(mlp_mid.data(), ptr_at(mbase + mo[4]), ptr_at(mbase + mo[5]), out_embeds_bf16.data(), N_merged, O, M_in, 0, n_threads);
}

bool Qwen4VisionEncoder::probe_image_tokens(const uint8_t* bytes, size_t len,
                                            int& out_grid_h, int& out_grid_w, int& out_num_tokens,
                                            std::string& err) const {
    if (auto sidecar = process_vision_sidecar()) {
        VisionSidecar::ProbeResult probe;
        std::string sidecar_err;
        if (!sidecar->probe(bytes, len, vision::qwen4_sidecar_spec(cfg_), probe, sidecar_err)) {
            err = "Vision sidecar: " + sidecar_err;
            return false;
        }
        out_grid_h = probe.grid_h;
        out_grid_w = probe.grid_w;
        out_num_tokens = probe.num_tokens;
        return true;
    }
    if (!bytes || len == 0 || len > (size_t)INT32_MAX) {
        err = "Empty or oversized image buffer";
        return false;
    }
    int w = 0, h = 0, comp = 0;
    bool webp_handled = false;
    if (!webp::probe_webp_info_if_magic(bytes, len, w, h, webp_handled, err)) {
        if (webp_handled) return false;
        if (!stbi_info_from_memory(bytes, (int)len, &w, &h, &comp)) {
            const char* reason = stbi_failure_reason();
            err = std::string("Unsupported or corrupt image: ") + (reason ? reason : "decode failed");
            return false;
        }
    }
    int rh = 0, rw = 0;
    if (!vision::smart_resize(h, w, cfg_.patch_size * cfg_.spatial_merge_size,
                              cfg_.min_pixels, cfg_.max_pixels, rh, rw, err)) {
        return false;
    }
    out_grid_h = rh / cfg_.patch_size;
    out_grid_w = rw / cfg_.patch_size;
    out_num_tokens = (out_grid_h / cfg_.spatial_merge_size) * (out_grid_w / cfg_.spatial_merge_size);
    return true;
}

bool Qwen4VisionEncoder::encode_image(const uint8_t* bytes, size_t len,
                                      int& out_grid_h, int& out_grid_w,
                                      std::vector<uint16_t>& out_embeds_bf16,
                                      std::string& err,
                                      Qwen4VisionTiming* out_timing) {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = Clock::now();
    Qwen4VisionTiming tm{};

    if (auto sidecar = process_vision_sidecar()) {
        VisionSidecar::PreprocessResult pre;
        std::string sidecar_err;
        if (!sidecar->preprocess(bytes, len, vision::qwen4_sidecar_spec(cfg_), pre, sidecar_err)) {
            err = "Vision sidecar: " + sidecar_err;
            return false;
        }
        if (pre.patches_bf16.empty() || pre.grid_h <= 0 || pre.grid_w <= 0) {
            err = "Vision sidecar: empty patch payload";
            return false;
        }
        const auto t_pre = Clock::now();
        tm.decode_img_ms = ms_since(t0, t_pre);
        out_grid_h = pre.grid_h;
        out_grid_w = pre.grid_w;
        try {
            encode_patches(pre.patches_bf16.data(), pre.grid_h, pre.grid_w, out_embeds_bf16);
        } catch (const std::exception& ex) {
            err = std::string("Vision sidecar encode failed: ") + ex.what();
            return false;
        }
        const auto t_end = Clock::now();
        tm.vit_ms = ms_since(t_pre, t_end);
        tm.total_ms = ms_since(t0, t_end);
        tm.grid_h = out_grid_h;
        tm.grid_w = out_grid_w;
        tm.num_tokens = (out_grid_h / cfg_.spatial_merge_size) * (out_grid_w / cfg_.spatial_merge_size);
        tm.dirty_tokens = tm.num_tokens;
        last_timing_ = tm;
        if (out_timing) *out_timing = tm;
        return true;
    }
    int src_w = 0, src_h = 0;
    std::vector<uint8_t> rgb;
    if (!vision::decode_image_rgb(bytes, len, src_w, src_h, rgb, err)) return false;
    const auto t1 = Clock::now();
    tm.decode_img_ms = ms_since(t0, t1);

    int dst_h = 0, dst_w = 0;
    if (!vision::smart_resize(src_h, src_w, cfg_.patch_size * cfg_.spatial_merge_size,
                              cfg_.min_pixels, cfg_.max_pixels, dst_h, dst_w, err)) {
        return false;
    }
    std::vector<uint8_t> resized;
    const uint8_t* final_rgb = rgb.data();
    if (src_w != dst_w || src_h != dst_h) {
        vision::resize_rgb_bicubic(rgb.data(), src_w, src_h, dst_w, dst_h, resized);
        final_rgb = resized.data();
    }
    const auto t2 = Clock::now();
    tm.resize_ms = ms_since(t1, t2);

    out_grid_h = dst_h / cfg_.patch_size;
    out_grid_w = dst_w / cfg_.patch_size;
    const int N = out_grid_h * out_grid_w;
    const bool use_gpu_patch = (residency_ != VisionWeightResidency::Cpu && k_rgb_to_patches_ != nullptr &&
                                !env_flag_on("XE_VISION_CPU_PATCHIFY"));
    if (use_gpu_patch) {
        const size_t img_bytes = (size_t)dst_h * (size_t)dst_w * 3u;
        const auto run_gpu = [&]() {
            ensure_scratch(N);
            ensure_frame_buf(d_frame_cur_, d_frame_cur_bytes_, img_bytes);
            l0_.h2d(d_frame_cur_, final_rgb, img_bytes);
            l0_.sync();
            l0_.launch(k_rgb_to_patches_, (uint32_t)N, 1, 1, 256, 1, 1,
                       d_frame_cur_, d_qkv_, N, out_grid_w, dst_w * 3, static_cast<int>(RawPixelFormat::Rgb24));
            const auto t3 = Clock::now();
            tm.patchify_ms = ms_since(t2, t3);
            tm.gpu_patchify = true;
            encode_d_qkv_impl(N, out_grid_h, out_grid_w, nullptr, out_embeds_bf16, nullptr, nullptr);
            const auto t4 = Clock::now();
            tm.vit_ms = ms_since(t3, t4);
        };
        if (residency_ == VisionWeightResidency::HostRam) {
            try { run_gpu(); } catch (...) { try { release_transient(); } catch (...) {} throw; }
            release_transient();
        } else {
            run_gpu();
        }
    } else {
        std::vector<uint16_t> patches_bf16;
        vision::build_vision_patches_bf16(final_rgb, dst_h, dst_w, cfg_,
                                          out_grid_h, out_grid_w, patches_bf16, nullptr);
        const auto t3 = Clock::now();
        tm.patchify_ms = ms_since(t2, t3);
        encode_patches(patches_bf16.data(), out_grid_h, out_grid_w, out_embeds_bf16);
        const auto t4 = Clock::now();
        tm.vit_ms = ms_since(t3, t4);
    }

    const auto t_end = Clock::now();
    tm.total_ms = ms_since(t0, t_end);
    tm.grid_h = out_grid_h;
    tm.grid_w = out_grid_w;
    tm.num_tokens = (out_grid_h / cfg_.spatial_merge_size) * (out_grid_w / cfg_.spatial_merge_size);
    tm.dirty_tokens = tm.num_tokens;
    last_timing_ = tm;
    if (out_timing) *out_timing = tm;
    if (env_flag_on("XE_VISION_PROFILE")) {
        std::fprintf(stderr,
                     "[vision-profile] %dx%d -> grid=%dx%d (%d tok, %s) decode=%.2fms resize=%.2fms "
                     "patchify=%.2fms vit=%.2fms total=%.2fms\n",
                     src_w, src_h, tm.grid_h, tm.grid_w, tm.num_tokens,
                     tm.gpu_patchify ? "gpu-patch" : "cpu-patch",
                     tm.decode_img_ms, tm.resize_ms, tm.patchify_ms, tm.vit_ms, tm.total_ms);
    }
    return true;
}

bool Qwen4VisionEncoder::encode_raw_frame(const uint8_t* pixels, int width, int height, int stride_bytes,
                                          RawPixelFormat fmt,
                                          int& out_grid_h, int& out_grid_w,
                                          std::vector<uint16_t>& out_embeds_bf16,
                                          std::string& err,
                                          Qwen4VisionTiming* out_timing) {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = Clock::now();
    if (!pixels || width <= 0 || height <= 0) {
        err = "encode_raw_frame: empty pixel buffer or invalid dimensions";
        return false;
    }
    const int ch = raw_pixel_bytes(fmt);
    const int min_stride = width * ch;
    if (stride_bytes <= 0) stride_bytes = min_stride;
    if (stride_bytes < min_stride) {
        err = "encode_raw_frame: stride_bytes smaller than width * channels";
        return false;
    }
    const int factor = cfg_.patch_size * cfg_.spatial_merge_size; // 32
    int dst_h = 0, dst_w = 0;
    if (!vision::smart_resize(height, width, factor, cfg_.min_pixels, cfg_.max_pixels, dst_h, dst_w, err)) {
        return false;
    }
    Qwen4VisionTiming tm{};
    out_grid_h = dst_h / cfg_.patch_size;
    out_grid_w = dst_w / cfg_.patch_size;
    const int N = out_grid_h * out_grid_w;

    const bool fast_aligned = (dst_w == width && dst_h == height);
    const bool use_gpu = (residency_ != VisionWeightResidency::Cpu && k_rgb_to_patches_ != nullptr &&
                          !env_flag_on("XE_VISION_CPU_PATCHIFY"));
    if (fast_aligned && use_gpu) {
        const size_t raw_bytes = (size_t)height * (size_t)stride_bytes;
        const auto run_gpu = [&]() {
            ensure_scratch(N);
            ensure_frame_buf(d_frame_cur_, d_frame_cur_bytes_, raw_bytes);
            l0_.h2d(d_frame_cur_, pixels, raw_bytes);
            l0_.sync();
            const auto t_up = Clock::now();
            l0_.launch(k_rgb_to_patches_, (uint32_t)N, 1, 1, 256, 1, 1,
                       d_frame_cur_, d_qkv_, N, out_grid_w, stride_bytes, static_cast<int>(fmt));
            tm.patchify_ms = ms_since(t0, t_up);
            tm.gpu_patchify = true;
            encode_d_qkv_impl(N, out_grid_h, out_grid_w, nullptr, out_embeds_bf16, nullptr, nullptr);
            tm.vit_ms = ms_since(t_up, Clock::now());
        };
        if (residency_ == VisionWeightResidency::HostRam) {
            try { run_gpu(); } catch (...) { try { release_transient(); } catch (...) {} throw; }
            release_transient();
        } else {
            run_gpu();
        }
    } else {
        // Convert to packed RGB24 and resize if unaligned or CPU residency.
        std::vector<uint8_t> rgb((size_t)width * (size_t)height * 3u);
        for (int y = 0; y < height; ++y) {
            const uint8_t* sr = pixels + (size_t)y * (size_t)stride_bytes;
            uint8_t* dr = rgb.data() + (size_t)y * (size_t)width * 3u;
            if (fmt == RawPixelFormat::Rgb24) {
                std::memcpy(dr, sr, (size_t)width * 3u);
            } else if (fmt == RawPixelFormat::Rgbx32) {
                for (int x = 0; x < width; ++x) {
                    dr[x * 3 + 0] = sr[x * 4 + 0];
                    dr[x * 3 + 1] = sr[x * 4 + 1];
                    dr[x * 3 + 2] = sr[x * 4 + 2];
                }
            } else {
                for (int x = 0; x < width; ++x) {
                    dr[x * 3 + 0] = sr[x * 4 + 2];
                    dr[x * 3 + 1] = sr[x * 4 + 1];
                    dr[x * 3 + 2] = sr[x * 4 + 0];
                }
            }
        }
        std::vector<uint8_t> resized;
        const uint8_t* src_rgb = rgb.data();
        if (dst_w != width || dst_h != height) {
            vision::resize_rgb_bicubic(rgb.data(), width, height, dst_w, dst_h, resized);
            src_rgb = resized.data();
        }
        const auto t_res = Clock::now();
        tm.resize_ms = ms_since(t0, t_res);
        if (use_gpu) {
            const size_t rgb_bytes = (size_t)dst_h * (size_t)dst_w * 3u;
            const auto run_gpu = [&]() {
                ensure_scratch(N);
                ensure_frame_buf(d_frame_cur_, d_frame_cur_bytes_, rgb_bytes);
                l0_.h2d(d_frame_cur_, src_rgb, rgb_bytes);
                l0_.sync();
                l0_.launch(k_rgb_to_patches_, (uint32_t)N, 1, 1, 256, 1, 1,
                           d_frame_cur_, d_qkv_, N, out_grid_w, dst_w * 3, static_cast<int>(RawPixelFormat::Rgb24));
                const auto t_p = Clock::now();
                tm.patchify_ms = ms_since(t_res, t_p);
                tm.gpu_patchify = true;
                encode_d_qkv_impl(N, out_grid_h, out_grid_w, nullptr, out_embeds_bf16, nullptr, nullptr);
                tm.vit_ms = ms_since(t_p, Clock::now());
            };
            if (residency_ == VisionWeightResidency::HostRam) {
                try { run_gpu(); } catch (...) { try { release_transient(); } catch (...) {} throw; }
                release_transient();
            } else {
                run_gpu();
            }
        } else {
            std::vector<uint16_t> patches_bf16;
            vision::build_vision_patches_bf16(src_rgb, dst_h, dst_w, cfg_, out_grid_h, out_grid_w, patches_bf16, nullptr);
            const auto t_p = Clock::now();
            tm.patchify_ms = ms_since(t_res, t_p);
            encode_patches(patches_bf16.data(), out_grid_h, out_grid_w, out_embeds_bf16);
            tm.vit_ms = ms_since(t_p, Clock::now());
        }
    }
    tm.total_ms = ms_since(t0, Clock::now());
    tm.grid_h = out_grid_h;
    tm.grid_w = out_grid_w;
    tm.num_tokens = (out_grid_h / cfg_.spatial_merge_size) * (out_grid_w / cfg_.spatial_merge_size);
    tm.dirty_tokens = tm.num_tokens;
    last_timing_ = tm;
    if (out_timing) *out_timing = tm;
    return true;
}

bool Qwen4VisionEncoder::diff_raw_frames_32x32(const uint8_t* cur_pixels, const uint8_t* prev_pixels,
                                               int width, int height, int stride_bytes, RawPixelFormat fmt,
                                               int thresh_l1_sum, std::vector<uint8_t>& out_tile_dirty) {
    const int factor = cfg_.patch_size * cfg_.spatial_merge_size; // 32
    if (!cur_pixels || !prev_pixels || width <= 0 || height <= 0 ||
        (width % factor) != 0 || (height % factor) != 0) {
        return false;
    }
    const int ch = raw_pixel_bytes(fmt);
    if (stride_bytes <= 0) stride_bytes = width * ch;
    const int blocks_w = width / factor;
    const int blocks_h = height / factor;
    const size_t n_tiles = (size_t)blocks_w * (size_t)blocks_h;
    out_tile_dirty.resize(n_tiles);

    if (residency_ == VisionWeightResidency::Cpu || k_diff_tiles_ == nullptr) {
        for (int bh = 0; bh < blocks_h; ++bh) {
            for (int bw = 0; bw < blocks_w; ++bw) {
                uint32_t sum = 0;
                const int y0 = bh * factor, x0 = bw * factor;
                for (int py = 0; py < factor; ++py) {
                    const uint8_t* cp = cur_pixels + (size_t)(y0 + py) * (size_t)stride_bytes + (size_t)x0 * (size_t)ch;
                    const uint8_t* pp = prev_pixels + (size_t)(y0 + py) * (size_t)stride_bytes + (size_t)x0 * (size_t)ch;
                    for (int px = 0; px < factor; ++px) {
                        const int o = px * ch;
                        sum += (uint32_t)std::abs((int)cp[o + 0] - (int)pp[o + 0]) +
                               (uint32_t)std::abs((int)cp[o + 1] - (int)pp[o + 1]) +
                               (uint32_t)std::abs((int)cp[o + 2] - (int)pp[o + 2]);
                    }
                }
                out_tile_dirty[(size_t)bh * (size_t)blocks_w + (size_t)bw] = (sum > (uint32_t)thresh_l1_sum) ? 1u : 0u;
            }
        }
        return false;
    }

    const size_t raw_bytes = (size_t)height * (size_t)stride_bytes;
    ensure_frame_buf(d_frame_cur_, d_frame_cur_bytes_, raw_bytes);
    ensure_frame_buf(d_frame_prev_, d_frame_prev_bytes_, raw_bytes);
    ensure_frame_buf(d_tile_dirty_, d_tile_dirty_bytes_, n_tiles);
    l0_.h2d(d_frame_cur_, cur_pixels, raw_bytes);   // h2d-batch-synced
    l0_.h2d(d_frame_prev_, prev_pixels, raw_bytes); // h2d-batch-synced
    l0_.sync();
    l0_.launch(k_diff_tiles_, (uint32_t)blocks_w, (uint32_t)blocks_h, 1, 256, 1, 1,
               d_frame_cur_, d_frame_prev_, d_tile_dirty_, blocks_w, blocks_h,
               stride_bytes, static_cast<int>(fmt), thresh_l1_sum);
    l0_.d2h(out_tile_dirty.data(), d_tile_dirty_, n_tiles);
    l0_.sync();
    return true;
}

bool Qwen4VisionEncoder::encode_raw_frame_sparse_tiles(const uint8_t* pixels, int width, int height,
                                                       int stride_bytes, RawPixelFormat fmt,
                                                       const std::vector<int32_t>& tile_ids,
                                                       std::vector<uint16_t>& out_embeds_bf16,
                                                       std::string& err,
                                                       Qwen4VisionTiming* out_timing) {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = Clock::now();
    const int factor = cfg_.patch_size * cfg_.spatial_merge_size; // 32
    if (!pixels || width <= 0 || height <= 0 || (width % factor) != 0 || (height % factor) != 0) {
        err = "encode_raw_frame_sparse_tiles: frame dimensions must be positive multiples of 32";
        return false;
    }
    if (tile_ids.empty()) {
        out_embeds_bf16.clear();
        return true;
    }
    if (residency_ == VisionWeightResidency::Cpu || !has_sparse_kernels()) {
        err = "encode_raw_frame_sparse_tiles: GPU sparse vision kernels unavailable";
        return false;
    }
    const int ch = raw_pixel_bytes(fmt);
    if (stride_bytes <= 0) stride_bytes = width * ch;
    const int grid_h = height / cfg_.patch_size;
    const int grid_w = width / cfg_.patch_size;
    const int blocks_h = grid_h / cfg_.spatial_merge_size;
    const int blocks_w = grid_w / cfg_.spatial_merge_size;
    const int total_tiles = blocks_h * blocks_w;
    for (int32_t tid : tile_ids) {
        if (tid < 0 || tid >= total_tiles) {
            err = "encode_raw_frame_sparse_tiles: tile ID out of range";
            return false;
        }
    }

    const int num_tiles = static_cast<int>(tile_ids.size());
    const int N_sparse = num_tiles * 4;
    const size_t raw_bytes = (size_t)height * (size_t)stride_bytes;
    Qwen4VisionTiming tm{};

    const auto run_gpu = [&]() {
        ensure_scratch(N_sparse);
        ensure_frame_buf(d_frame_cur_, d_frame_cur_bytes_, raw_bytes);
        ensure_frame_buf(d_tile_ids_, d_tile_ids_bytes_, (size_t)num_tiles * sizeof(int32_t));
        ensure_frame_buf(d_patch_coords_, d_patch_coords_bytes_, (size_t)N_sparse * sizeof(int32_t));
        l0_.h2d(d_frame_cur_, pixels, raw_bytes);                                // h2d-batch-synced
        l0_.h2d(d_tile_ids_, tile_ids.data(), (size_t)num_tiles * sizeof(int32_t)); // h2d-batch-synced
        l0_.sync();
        const auto t_up = Clock::now();
        l0_.launch(k_rgb_to_sparse_patches_, (uint32_t)N_sparse, 1, 1, 256, 1, 1,
                   d_frame_cur_, d_tile_ids_, d_qkv_, d_patch_coords_,
                   num_tiles, blocks_w, stride_bytes, static_cast<int>(fmt));
        tm.patchify_ms = ms_since(t0, t_up);
        tm.gpu_patchify = true;
        tm.sparse_vit = true;
        encode_d_qkv_impl(N_sparse, grid_h, grid_w, d_patch_coords_, out_embeds_bf16, nullptr, nullptr);
        tm.vit_ms = ms_since(t_up, Clock::now());
    };
    if (residency_ == VisionWeightResidency::HostRam) {
        try { run_gpu(); } catch (...) { try { release_transient(); } catch (...) {} throw; }
        release_transient();
    } else {
        run_gpu();
    }

    tm.total_ms = ms_since(t0, Clock::now());
    tm.grid_h = grid_h;
    tm.grid_w = grid_w;
    tm.num_tokens = total_tiles;
    tm.dirty_tokens = num_tiles;
    last_timing_ = tm;
    if (out_timing) *out_timing = tm;
    return true;
}

Qwen4ImageCache::Embeddings Qwen4VisionEncoder::prompt_embeddings(
    const Sha256Digest& digest, const uint8_t* bytes, size_t len,
    int grid_h, int grid_w, int tokens, std::string& err,
    Qwen4VisionTiming* out_timing) {
    if (auto cached = image_cache_.find(digest)) {
        Qwen4VisionTiming tm{};
        tm.grid_h = grid_h;
        tm.grid_w = grid_w;
        tm.num_tokens = tokens;
        tm.cache_hit = true;
        last_timing_ = tm;
        if (out_timing) *out_timing = tm;
        return cached;
    }

    auto embeds = std::make_shared<std::vector<uint16_t>>();
    int actual_h = 0, actual_w = 0;
    if (!encode_image(bytes, len, actual_h, actual_w, *embeds, err, out_timing)) return {};
    if (actual_h != grid_h || actual_w != grid_w ||
        embeds->size() != static_cast<size_t>(tokens) * cfg_.out_hidden_size) {
        err = "Image embedding token span mismatch";
        return {};
    }
    image_cache_.remember(digest, embeds);
    return embeds;
}


void qwen4_cpu_vision_gemm_scalar(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
                                  uint16_t* Y, int M, int N, int K, int epilogue) {
    cpu_gemm_bf16_rows_scalar(A, W, bias, Y, 0, M, N, K, epilogue);
}

bool qwen4_cpu_vision_avx2_available() {
#if defined(__x86_64__) && defined(__GNUC__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

void qwen4_cpu_vision_gemm_avx2(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
                                uint16_t* Y, int M, int N, int K, int epilogue) {
#if defined(__x86_64__) && defined(__GNUC__)
    cpu_gemm_bf16_rows_avx2(A, W, bias, Y, 0, M, N, K, epilogue);
#else
    cpu_gemm_bf16_rows_scalar(A, W, bias, Y, 0, M, N, K, epilogue);
#endif
}

void qwen4_cpu_vision_attn_scalar(const uint16_t* qh, const uint16_t* kh, const float* vh,
                                  uint16_t* norm_out, int h, int N, int D, int hd, int hd_bf16,
                                  int hd_f32, int q0, int q1, float attn_scale, float* scores) {
    cpu_attn_qblock_scalar(qh, kh, vh, norm_out, h, N, D, hd, hd_bf16, hd_f32, q0, q1, attn_scale, scores);
}

void qwen4_cpu_vision_attn_avx2(const uint16_t* qh, const uint16_t* kh, const float* vh,
                                uint16_t* norm_out, int h, int N, int D, int hd, int hd_bf16,
                                int hd_f32, int q0, int q1, float attn_scale, float* scores) {
#if defined(__x86_64__) && defined(__GNUC__)
    cpu_attn_qblock_avx2(qh, kh, vh, norm_out, h, N, D, hd, hd_bf16, hd_f32, q0, q1, attn_scale, scores);
#else
    cpu_attn_qblock_scalar(qh, kh, vh, norm_out, h, N, D, hd, hd_bf16, hd_f32, q0, q1, attn_scale, scores);
#endif
}

} // namespace xe2
