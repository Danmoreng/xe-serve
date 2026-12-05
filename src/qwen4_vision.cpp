#include "qwen4_vision.hpp"
#include "json_mini.hpp"

#include <algorithm>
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

uint64_t hash_bytes_fnv1a64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

bool decode_base64(const std::string& b64, std::vector<uint8_t>& out, std::string& err) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((b64.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    int pad = 0;
    for (size_t i = 0; i < b64.size(); ++i) {
        unsigned char c = (unsigned char)b64[i];
        int8_t v = kDec[c];
        if (v == -2) continue; // whitespace
        if (v == -3) {         // = padding
            ++pad;
            if (pad > 2) {
                err = "Invalid base64 padding";
                return false;
            }
            continue;
        }
        if (v < 0 || pad > 0) {
            err = "Invalid base64 character";
            return false;
        }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)((acc >> bits) & 0xFFu));
        }
    }
    if (out.empty()) {
        err = "Empty base64 image payload";
        return false;
    }
    return true;
}

bool parse_image_data_uri(const std::string& url, std::vector<uint8_t>& out_bytes, std::string& err) {
    // Expect: data:image/<subtype>;base64,<payload> (case-insensitive prefix)
    if (url.size() < 18) {
        err = "Invalid image_url: expected a data:image/...;base64,... URI";
        return false;
    }
    auto lower_prefix = [&](size_t n) {
        std::string s = url.substr(0, std::min(n, url.size()));
        for (char& ch : s) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
        return s;
    };
    if (lower_prefix(11) != "data:image/") {
        err = "Unsupported image_url scheme (only inline data:image/...;base64,... URIs are accepted)";
        return false;
    }
    size_t comma = url.find(',');
    if (comma == std::string::npos) {
        err = "Malformed image data URI (missing comma separator)";
        return false;
    }
    std::string meta = lower_prefix(comma);
    if (meta.find(";base64") == std::string::npos) {
        err = "Unsupported image data URI encoding (only ;base64 is supported)";
        return false;
    }
    return decode_base64(url.substr(comma + 1), out_bytes, err);
}

bool decode_image_rgb(const uint8_t* bytes, size_t len, int& out_w, int& out_h,
                      std::vector<uint8_t>& out_rgb, std::string& err) {
    if (!bytes || len == 0 || len > (size_t)INT32_MAX) {
        err = "Empty or oversized image buffer";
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

bool compute_mrope_positions(const std::vector<int32_t>& prompt_ids,
                             const std::vector<std::pair<int, int>>& image_grids_hw,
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
            const size_t expected = (size_t)llm_h * (size_t)llm_w;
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

bool validate_vision_safetensors(const SafetensorsStore& st, const Qwen4VisionConfig& cfg, std::string& err) {
    auto check_bf16 = [&](const std::string& name, const std::vector<int64_t>& shape) -> bool {
        if (!st.has(name)) {
            err = "Missing required vision tensor: " + name;
            return false;
        }
        const TensorView& tv = st.get(name);
        if (tv.dtype != "BF16") {
            err = "Vision tensor " + name + " expected BF16, got " + tv.dtype;
            return false;
        }
        if (tv.shape != shape) {
            err = "Vision tensor " + name + " shape mismatch";
            return false;
        }
        return true;
    };

    const int D = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int M_in = D * cfg.spatial_merge_size * cfg.spatial_merge_size;

    if (!check_bf16("model.visual.patch_embed.proj.weight",
                    {D, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size})) return false;
    if (!check_bf16("model.visual.patch_embed.proj.bias", {D})) return false;
    if (!check_bf16("model.visual.pos_embed.weight", {cfg.num_position_embeddings, D})) return false;

    for (int b = 0; b < cfg.depth; ++b) {
        const std::string p = "model.visual.blocks." + std::to_string(b) + ".";
        if (!check_bf16(p + "norm1.weight", {D})) return false;
        if (!check_bf16(p + "norm1.bias", {D})) return false;
        if (!check_bf16(p + "attn.qkv.weight", {3 * D, D})) return false;
        if (!check_bf16(p + "attn.qkv.bias", {3 * D})) return false;
        if (!check_bf16(p + "attn.proj.weight", {D, D})) return false;
        if (!check_bf16(p + "attn.proj.bias", {D})) return false;
        if (!check_bf16(p + "norm2.weight", {D})) return false;
        if (!check_bf16(p + "norm2.bias", {D})) return false;
        if (!check_bf16(p + "mlp.linear_fc1.weight", {I, D})) return false;
        if (!check_bf16(p + "mlp.linear_fc1.bias", {I})) return false;
        if (!check_bf16(p + "mlp.linear_fc2.weight", {D, I})) return false;
        if (!check_bf16(p + "mlp.linear_fc2.bias", {D})) return false;
    }

    if (!check_bf16("model.visual.merger.norm.weight", {D})) return false;
    if (!check_bf16("model.visual.merger.norm.bias", {D})) return false;
    if (!check_bf16("model.visual.merger.linear_fc1.weight", {M_in, M_in})) return false;
    if (!check_bf16("model.visual.merger.linear_fc1.bias", {M_in})) return false;
    if (!check_bf16("model.visual.merger.linear_fc2.weight", {cfg.out_hidden_size, M_in})) return false;
    if (!check_bf16("model.visual.merger.linear_fc2.bias", {cfg.out_hidden_size})) return false;
    return true;
}

void load_vision_config_from_dir(const std::string& dir, Qwen4VisionConfig& cfg) {
    if (dir.empty()) return;
    std::ifstream ifs(dir + "/config.json");
    if (ifs) {
        try {
            std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            JsonVal j = JsonParser::parse(txt);
            if (j.has("vision_start_token_id")) cfg.vision_start_token_id = (int32_t)j.at("vision_start_token_id").as_int(cfg.vision_start_token_id);
            if (j.has("vision_end_token_id"))   cfg.vision_end_token_id   = (int32_t)j.at("vision_end_token_id").as_int(cfg.vision_end_token_id);
            if (j.has("image_token_id"))        cfg.image_token_id        = (int32_t)j.at("image_token_id").as_int(cfg.image_token_id);
            if (j.has("video_token_id"))        cfg.video_token_id        = (int32_t)j.at("video_token_id").as_int(cfg.video_token_id);
            if (j.has("vision_config") && j.at("vision_config").type == JsonVal::Object) {
                const auto& vc = j.at("vision_config");
                if (vc.has("depth")) cfg.depth = (int)vc.at("depth").as_int(cfg.depth);
                if (vc.has("hidden_size")) cfg.hidden_size = (int)vc.at("hidden_size").as_int(cfg.hidden_size);
                if (vc.has("intermediate_size")) cfg.intermediate_size = (int)vc.at("intermediate_size").as_int(cfg.intermediate_size);
                if (vc.has("num_heads")) cfg.num_heads = (int)vc.at("num_heads").as_int(cfg.num_heads);
                if (vc.has("in_channels")) cfg.in_channels = (int)vc.at("in_channels").as_int(cfg.in_channels);
                if (vc.has("patch_size")) cfg.patch_size = (int)vc.at("patch_size").as_int(cfg.patch_size);
                if (vc.has("spatial_merge_size")) cfg.spatial_merge_size = (int)vc.at("spatial_merge_size").as_int(cfg.spatial_merge_size);
                if (vc.has("temporal_patch_size")) cfg.temporal_patch_size = (int)vc.at("temporal_patch_size").as_int(cfg.temporal_patch_size);
                if (vc.has("out_hidden_size")) cfg.out_hidden_size = (int)vc.at("out_hidden_size").as_int(cfg.out_hidden_size);
                if (vc.has("num_position_embeddings")) {
                    cfg.num_position_embeddings = (int)vc.at("num_position_embeddings").as_int(cfg.num_position_embeddings);
                    cfg.pos_grid_side = (int)std::lround(std::sqrt((double)cfg.num_position_embeddings));
                }
                cfg.head_dim = cfg.hidden_size / cfg.num_heads;
            }
        } catch (...) {
        }
    }
    if (const char* env_mp = std::getenv("XE_VISION_MAX_PIXELS")) {
        int mp = std::atoi(env_mp);
        if (mp >= 65536 && mp <= 16777216) cfg.max_pixels = mp;
    }
}

} // namespace vision

// =========================================================================
// GPU Qwen4VisionEncoder Implementation
// =========================================================================
void* Qwen4VisionEncoder::upload_bf16_tensor(const SafetensorsStore& st, const std::string& name) {
    const TensorView& tv = st.get(name);
    void* dev = l0_.alloc_device(tv.nbytes, 64);
    l0_.h2d(dev, tv.data, tv.nbytes);
    weight_allocs_.push_back(dev);
    return dev;
}

Qwen4VisionEncoder::Qwen4VisionEncoder(L0Runtime& l0,
                                       const std::string& kernel_dir,
                                       const std::string& vision_path,
                                       const std::string& model_dir)
    : l0_(l0) {
    vision::load_vision_config_from_dir(model_dir, cfg_);
    if (cfg_.hidden_size != 1152 || cfg_.num_heads != 16 || cfg_.head_dim != 72 ||
        cfg_.patch_size != 16 || cfg_.spatial_merge_size != 2 || cfg_.temporal_patch_size != 2 ||
        cfg_.out_hidden_size != 2048 || cfg_.pos_grid_side * cfg_.pos_grid_side != cfg_.num_position_embeddings) {
        throw std::runtime_error("Fail-closed: unsupported Qwen4 vision_config geometry");
    }

    mod_vis_   = l0_.load_module(kernel_dir, "qwen4_vision");
    k_pos_add_ = l0_.get_kernel(mod_vis_, "vis_pos_embed_add_bf16");
    k_ln_      = l0_.get_kernel(mod_vis_, "vis_layernorm_bf16");
    k_gemm_    = l0_.get_kernel(mod_vis_, "vis_gemm_bf16_bias");
    k_act_add_ = l0_.get_kernel(mod_vis_, "vis_act_or_add_bf16");
    k_rope_2d_ = l0_.get_kernel(mod_vis_, "vis_rope_2d_bf16");
    k_sdpa_    = l0_.get_kernel(mod_vis_, "vis_sdpa_bf16");

    SafetensorsStore st;
    vision::open_vision_safetensors(st, vision_path);
    std::string verr;
    if (!vision::validate_vision_safetensors(st, cfg_, verr)) {
        throw std::runtime_error("Fail-closed vision weight validation failed: " + verr);
    }

    d_patch_w_ = upload_bf16_tensor(st, "model.visual.patch_embed.proj.weight");
    d_patch_b_ = upload_bf16_tensor(st, "model.visual.patch_embed.proj.bias");
    d_pos_emb_ = upload_bf16_tensor(st, "model.visual.pos_embed.weight");

    blocks_.resize((size_t)cfg_.depth);
    for (int b = 0; b < cfg_.depth; ++b) {
        const std::string p = "model.visual.blocks." + std::to_string(b) + ".";
        auto& bw = blocks_[(size_t)b];
        bw.norm1_w = upload_bf16_tensor(st, p + "norm1.weight");
        bw.norm1_b = upload_bf16_tensor(st, p + "norm1.bias");
        bw.qkv_w   = upload_bf16_tensor(st, p + "attn.qkv.weight");
        bw.qkv_b   = upload_bf16_tensor(st, p + "attn.qkv.bias");
        bw.proj_w  = upload_bf16_tensor(st, p + "attn.proj.weight");
        bw.proj_b  = upload_bf16_tensor(st, p + "attn.proj.bias");
        bw.norm2_w = upload_bf16_tensor(st, p + "norm2.weight");
        bw.norm2_b = upload_bf16_tensor(st, p + "norm2.bias");
        bw.fc1_w   = upload_bf16_tensor(st, p + "mlp.linear_fc1.weight");
        bw.fc1_b   = upload_bf16_tensor(st, p + "mlp.linear_fc1.bias");
        bw.fc2_w   = upload_bf16_tensor(st, p + "mlp.linear_fc2.weight");
        bw.fc2_b   = upload_bf16_tensor(st, p + "mlp.linear_fc2.bias");
    }

    d_merger_norm_w_ = upload_bf16_tensor(st, "model.visual.merger.norm.weight");
    d_merger_norm_b_ = upload_bf16_tensor(st, "model.visual.merger.norm.bias");
    d_merger_fc1_w_  = upload_bf16_tensor(st, "model.visual.merger.linear_fc1.weight");
    d_merger_fc1_b_  = upload_bf16_tensor(st, "model.visual.merger.linear_fc1.bias");
    d_merger_fc2_w_  = upload_bf16_tensor(st, "model.visual.merger.linear_fc2.weight");
    d_merger_fc2_b_  = upload_bf16_tensor(st, "model.visual.merger.linear_fc2.bias");

    // Axial 2D RoPE inverse frequencies: spatial_dim = head_dim / 2 = 36 -> 18 pairs
    const int n_pairs = cfg_.head_dim / 4; // 18
    std::vector<float> inv_freq((size_t)n_pairs);
    for (int j = 0; j < n_pairs; ++j) {
        inv_freq[(size_t)j] = (float)(1.0 / std::pow(cfg_.rope_theta, (double)(2 * j) / (double)(cfg_.head_dim / 2)));
    }
    d_inv_freq_ = l0_.alloc_device((size_t)n_pairs * sizeof(float), 64);
    l0_.h2d(d_inv_freq_, inv_freq.data(), inv_freq.size() * sizeof(float));
    l0_.sync();
    st.drop_pages();
    std::fprintf(stderr, "[vision] Loaded Qwen4 ViT (%dL, D=%d, out=%d, max_pixels=%d) from %s\n",
                 cfg_.depth, cfg_.hidden_size, cfg_.out_hidden_size, cfg_.max_pixels, vision_path.c_str());
}

Qwen4VisionEncoder::~Qwen4VisionEncoder() {
    free_scratch();
}

void Qwen4VisionEncoder::free_scratch() {
    for (void* p : scratch_allocs_) {
        if (p) zeMemFree(l0_.context_, p);
    }
    scratch_allocs_.clear();
    scratch_cap_patches_ = 0;
    d_patches_ = d_hidden_ = d_norm_ = d_qkv_ = nullptr;
    d_q_ = d_k_ = d_v_ = d_attn_out_ = d_proj_out_ = nullptr;
    d_mlp_mid_ = d_merger_mid_ = d_merger_out_ = nullptr;
}

void Qwen4VisionEncoder::ensure_scratch(int n_patches) {
    if (n_patches <= scratch_cap_patches_) return;
    l0_.sync();
    free_scratch();
    const int cap = std::max(n_patches, 1024);
    const int cap_m = cap / 4;
    const int D = cfg_.hidden_size;      // 1152
    const int I = cfg_.intermediate_size;// 4304
    const int P = cfg_.in_channels * cfg_.temporal_patch_size * cfg_.patch_size * cfg_.patch_size; // 1536
    const int M_in = D * 4;              // 4608
    const int O = cfg_.out_hidden_size;  // 2048

    auto alloc_s = [&](size_t bytes) -> void* {
        ze_device_mem_alloc_desc_t desc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
        void* ptr = nullptr;
        ze_check(zeMemAllocDevice(l0_.context_, &desc, bytes, 64, l0_.device_, &ptr),
                 "zeMemAllocDevice(vision_scratch)");
        scratch_allocs_.push_back(ptr);
        return ptr;
    };

    d_patches_    = alloc_s((size_t)cap * P * 2u);
    d_hidden_     = alloc_s((size_t)cap * D * 2u);
    d_norm_       = alloc_s((size_t)cap * D * 2u);
    d_qkv_        = alloc_s((size_t)cap * (3 * D) * 2u);
    d_q_          = alloc_s((size_t)cap * D * 2u);
    d_k_          = alloc_s((size_t)cap * D * 2u);
    d_v_          = alloc_s((size_t)cap * D * 2u);
    d_attn_out_   = alloc_s((size_t)cap * D * 2u);
    d_proj_out_   = alloc_s((size_t)cap * D * 2u);
    d_mlp_mid_    = alloc_s((size_t)cap * I * 2u);
    d_merger_mid_ = alloc_s((size_t)cap_m * M_in * 2u);
    d_merger_out_ = alloc_s((size_t)cap_m * O * 2u);
    scratch_cap_patches_ = cap;
}

void Qwen4VisionEncoder::launch_gemm(void* A, void* W, void* bias, void* Y, int M, int N, int K) {
    l0_.launch(k_gemm_, (uint32_t)((N + 63) / 64), (uint32_t)((M + 63) / 64), 1, 128, 1, 1,
               A, W, bias, Y, M, N, K);
}

void Qwen4VisionEncoder::encode_patches(const uint16_t* patches_bf16, int grid_h, int grid_w,
                                        std::vector<uint16_t>& out_embeds_bf16,
                                        std::vector<float>* dbg_after_pe,
                                        std::vector<float>* dbg_after_b0) {
    if (grid_h <= 0 || grid_w <= 0 || (grid_h % 2) != 0 || (grid_w % 2) != 0) {
        throw std::runtime_error("encode_patches: grid_h and grid_w must be positive even integers");
    }
    const int N = grid_h * grid_w;
    const int N_merged = N / 4;
    const int D = cfg_.hidden_size;       // 1152
    const int I = cfg_.intermediate_size; // 4304
    const int P = cfg_.in_channels * cfg_.temporal_patch_size * cfg_.patch_size * cfg_.patch_size; // 1536
    const int M_in = D * 4;               // 4608
    const int O = cfg_.out_hidden_size;   // 2048
    const float eps = cfg_.layernorm_eps;
    const float scale = 1.0f / std::sqrt((float)cfg_.head_dim);

    ensure_scratch(N);

    // 1. Upload patch tensor [N, 1536] BF16 -> patch_embed linear -> pos_embed add
    l0_.h2d(d_patches_, patches_bf16, (size_t)N * P * 2u);
    l0_.sync();

    launch_gemm(d_patches_, d_patch_w_, d_patch_b_, d_hidden_, N, D, P);
    l0_.launch(k_pos_add_, (uint32_t)((D + 127) / 128), (uint32_t)N, 1, 128, 1, 1,
               d_hidden_, d_pos_emb_, N, D, grid_h, grid_w, cfg_.pos_grid_side);

    if (dbg_after_pe) {
        std::vector<uint16_t> tmp((size_t)N * D);
        l0_.d2h(tmp.data(), d_hidden_, tmp.size() * 2u);
        l0_.sync();
        dbg_after_pe->resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) (*dbg_after_pe)[i] = vision::bf16_to_f32_host(tmp[i]);
    }

    // 2. 27 Vision Transformer blocks
    const int mode_gelu_tanh = 0;
    const int mode_gelu_exact = 1;
    const int mode_add = 2;
    const int nd_elems = N * D;
    const int ni_elems = N * I;

    for (int b = 0; b < cfg_.depth; ++b) {
        const auto& bw = blocks_[(size_t)b];
        // Pre-attention LayerNorm -> QKV -> 2D Axial RoPE -> Full Bidirectional SDPA -> Proj -> Residual
        l0_.launch(k_ln_, (uint32_t)N, 1, 1, 256, 1, 1,
                   d_hidden_, bw.norm1_w, bw.norm1_b, d_norm_, D, eps);
        launch_gemm(d_norm_, bw.qkv_w, bw.qkv_b, d_qkv_, N, 3 * D, D);
        l0_.launch(k_rope_2d_, (uint32_t)cfg_.num_heads, (uint32_t)N, 1, 64, 1, 1,
                   d_qkv_, d_inv_freq_, d_q_, d_k_, d_v_, N, grid_h, grid_w);
        l0_.launch(k_sdpa_, (uint32_t)((N + 7) / 8), (uint32_t)cfg_.num_heads, 1, 128, 1, 1,
                   d_q_, d_k_, d_v_, d_attn_out_, N, scale);
        launch_gemm(d_attn_out_, bw.proj_w, bw.proj_b, d_proj_out_, N, D, D);
        l0_.launch(k_act_add_, (uint32_t)((nd_elems + 255) / 256), 1, 1, 256, 1, 1,
                   d_hidden_, d_proj_out_, nd_elems, mode_add);

        // Pre-MLP LayerNorm -> fc1 -> gelu_pytorch_tanh -> fc2 -> Residual
        l0_.launch(k_ln_, (uint32_t)N, 1, 1, 256, 1, 1,
                   d_hidden_, bw.norm2_w, bw.norm2_b, d_norm_, D, eps);
        launch_gemm(d_norm_, bw.fc1_w, bw.fc1_b, d_mlp_mid_, N, I, D);
        l0_.launch(k_act_add_, (uint32_t)((ni_elems + 255) / 256), 1, 1, 256, 1, 1,
                   d_mlp_mid_, d_mlp_mid_, ni_elems, mode_gelu_tanh);
        launch_gemm(d_mlp_mid_, bw.fc2_w, bw.fc2_b, d_proj_out_, N, D, I);
        l0_.launch(k_act_add_, (uint32_t)((nd_elems + 255) / 256), 1, 1, 256, 1, 1,
                   d_hidden_, d_proj_out_, nd_elems, mode_add);

        if (b == 0 && dbg_after_b0) {
            std::vector<uint16_t> tmp((size_t)N * D);
            l0_.d2h(tmp.data(), d_hidden_, tmp.size() * 2u);
            l0_.sync();
            dbg_after_b0->resize(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) (*dbg_after_b0)[i] = vision::bf16_to_f32_host(tmp[i]);
        }
    }

    // 3. PatchMerger: LayerNorm(1152) -> reinterpret [N/4, 4608] -> fc1 -> exact GELU -> fc2 -> [N/4, 2048]
    l0_.launch(k_ln_, (uint32_t)N, 1, 1, 256, 1, 1,
               d_hidden_, d_merger_norm_w_, d_merger_norm_b_, d_norm_, D, eps);
    launch_gemm(d_norm_, d_merger_fc1_w_, d_merger_fc1_b_, d_merger_mid_, N_merged, M_in, M_in);
    const int nm_elems = N_merged * M_in;
    l0_.launch(k_act_add_, (uint32_t)((nm_elems + 255) / 256), 1, 1, 256, 1, 1,
               d_merger_mid_, d_merger_mid_, nm_elems, mode_gelu_exact);
    launch_gemm(d_merger_mid_, d_merger_fc2_w_, d_merger_fc2_b_, d_merger_out_, N_merged, O, M_in);

    out_embeds_bf16.resize((size_t)N_merged * (size_t)O);
    l0_.d2h(out_embeds_bf16.data(), d_merger_out_, out_embeds_bf16.size() * 2u);
    l0_.sync();
}

bool Qwen4VisionEncoder::probe_image_tokens(const uint8_t* bytes, size_t len,
                                            int& out_grid_h, int& out_grid_w, int& out_num_tokens,
                                            std::string& err) const {
    if (!bytes || len == 0 || len > (size_t)INT32_MAX) {
        err = "Empty or oversized image buffer";
        return false;
    }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(bytes, (int)len, &w, &h, &comp)) {
        const char* reason = stbi_failure_reason();
        err = std::string("Unsupported or corrupt image: ") + (reason ? reason : "decode failed");
        return false;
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
                                      std::string& err) {
    int src_w = 0, src_h = 0;
    std::vector<uint8_t> rgb;
    if (!vision::decode_image_rgb(bytes, len, src_w, src_h, rgb, err)) return false;

    int dst_h = 0, dst_w = 0;
    if (!vision::smart_resize(src_h, src_w, cfg_.patch_size * cfg_.spatial_merge_size,
                              cfg_.min_pixels, cfg_.max_pixels, dst_h, dst_w, err)) {
        return false;
    }
    std::vector<uint8_t> resized;
    vision::resize_rgb_bicubic(rgb.data(), src_w, src_h, dst_w, dst_h, resized);

    std::vector<uint16_t> patches_bf16;
    vision::build_vision_patches_bf16(resized.data(), dst_h, dst_w, cfg_,
                                      out_grid_h, out_grid_w, patches_bf16, nullptr);
    encode_patches(patches_bf16.data(), out_grid_h, out_grid_w, out_embeds_bf16);
    return true;
}

} // namespace xe2
