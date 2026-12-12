// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "magic_vision.hpp"
#include "host_util.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>
#ifdef XE_IMAGEGEN_JPEG
#include <csetjmp>
#include <cstdlib>
#include <jpeglib.h>
#endif
#ifndef XE_SAFETENSORS_CPU_ONLY
#include "device.hpp"
#endif

namespace xe2::imagegen {
namespace {

constexpr int patch_dim = 3 * 2 * 16 * 16;
constexpr int rank = 128, merged = 4608, max_patches = 4096;

#ifdef XE_IMAGEGEN_JPEG
// The pinned node makes a Pillow RGB8 thumbnail and round-trips it
// through JPEG quality 90 only when the long side exceeds 1024 pixels.
using Bytes = std::vector<uint8_t>;

struct JpegRoundTrip {
    jpeg_compress_struct encoder{};
    jpeg_decompress_struct decoder{};
    jpeg_error_mgr errors{};
    std::jmp_buf recovery;
    unsigned char* compressed = nullptr;
    unsigned long length = 0;

    ~JpegRoundTrip() {
        jpeg_destroy_compress(&encoder);
        jpeg_destroy_decompress(&decoder);
        std::free(compressed);
    }

    void apply(Bytes& pixels, int width, int height) {
        encoder.err = decoder.err = jpeg_std_error(&errors);
        encoder.client_data = decoder.client_data = this;
        errors.error_exit = [](j_common_ptr ctx) {
            std::longjmp(static_cast<JpegRoundTrip*>(ctx->client_data)->recovery, 1);
        };
        if (setjmp(recovery)) throw std::runtime_error("Magic Prompt thumbnail JPEG conversion failed");
        jpeg_create_compress(&encoder);
        jpeg_mem_dest(&encoder, &compressed, &length);
        encoder.image_width = width;
        encoder.image_height = height;
        encoder.input_components = 3;
        encoder.in_color_space = JCS_RGB;
        jpeg_set_defaults(&encoder);
        jpeg_set_quality(&encoder, 90, TRUE);
        jpeg_start_compress(&encoder, TRUE);
        while (encoder.next_scanline < encoder.image_height) {
            auto* row = pixels.data() + encoder.next_scanline * width * 3;
            if (jpeg_write_scanlines(&encoder, &row, 1) != 1)
                throw std::runtime_error("incomplete Magic Prompt JPEG encoding");
        }
        jpeg_finish_compress(&encoder);
        jpeg_create_decompress(&decoder);
        jpeg_mem_src(&decoder, compressed, length);
        jpeg_read_header(&decoder, TRUE);
        decoder.out_color_space = JCS_RGB;
        jpeg_start_decompress(&decoder);
        if (int(decoder.output_width) != width || int(decoder.output_height) != height ||
            decoder.output_components != 3)
            throw std::runtime_error("unexpected Magic Prompt JPEG shape");
        while (decoder.output_scanline < decoder.output_height) {
            auto* row = pixels.data() + decoder.output_scanline * width * 3;
            if (jpeg_read_scanlines(&decoder, &row, 1) != 1)
                throw std::runtime_error("incomplete Magic Prompt JPEG decoding");
        }
        jpeg_finish_decompress(&decoder);
    }
};

// Antialiased Catmull-Rom. Unlike torch's floating bicubic resize, this
// filter widens when reducing and rounds after each of the two RGB8 passes.
struct Filter {
    int first;
    std::vector<int> coeff;
};

std::vector<Filter> thumbnail_filter(int count, float extent, int output) {
    std::vector<Filter> table(output);
    const double scale = double(extent) / output;
    const double support = std::max(1., scale);
    for (int i = 0; i < output; ++i) {
        const double center = (i + .5) * scale;
        auto& row = table[i];
        row.first = std::max(0, int(center - 2 * support + .5));
        const int end = std::min(count, int(center + 2 * support + .5));
        auto coefficient = [&](int j) {
            const double x = std::abs((j + .5 - center) / support);
            return x < 1 ? ((1.5 * x - 2.5) * x) * x + 1 :
                   x < 2 ? ((-.5 * x + 2.5) * x - 4.) * x + 2. : 0.;
        };
        double sum = 0;
        for (int j = row.first; j < end; ++j) sum += coefficient(j);
        for (int j = row.first; j < end; ++j)
            row.coeff.push_back(int(std::round(coefficient(j) / sum * (1 << 22))));
    }
    return table;
}

Image thumbnail(const Image& src) {
    // Match Image.thumbnail's closest aspect ratio, with reducing_gap=2.
    const double ratio = double(src.width) / src.height;
    int w = 1024, h = 1024;
    if (ratio <= 1.) {
        const int lo = int(h * ratio), hi = int(std::ceil(h * ratio));
        w = std::max(1, std::abs(ratio - double(lo) / h) <= std::abs(ratio - double(hi) / h) ? lo : hi);
    } else {
        const int lo = int(w / ratio), hi = int(std::ceil(w / ratio));
        h = std::max(1, !lo || std::abs(ratio - double(w) / lo) <= std::abs(ratio - double(w) / hi) ? lo : hi);
    }
    const int fx = std::max(1, src.width / (2 * w)), fy = std::max(1, src.height / (2 * h));
    const int sw = (src.width + fx - 1) / fx, sh = (src.height + fy - 1) / fy;
    Bytes reduced(sw * sh * 3), result(w * h * 3);
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < sw; ++x) {
            const int dx = std::min(fx, src.width - x * fx), dy = std::min(fy, src.height - y * fy);
            for (int c = 0; c < 3; ++c) {
                int sum = 0;
                for (int j = 0; j < dy; ++j)
                    for (int i = 0; i < dx; ++i)
                        sum += int(std::nearbyint(src.rgb[3 * ((y * fy + j) * src.width + x * fx + i) + c] * 255.f));
                reduced[3 * (y * sw + x) + c] = uint8_t((sum + dx * dy / 2) / (dx * dy));
            }
        }
    auto apply = [](const Filter& filter, const uint8_t* src, int step) {
        int acc = 1 << 21;
        for (int j = 0; j < int(filter.coeff.size()); ++j)
            acc += filter.coeff[j] * src[(filter.first + j) * step];
        return uint8_t(std::clamp(acc >> 22, 0, 255));
    };
    const auto xs = thumbnail_filter(sw, float(src.width) / fx, w);
    const auto ys = thumbnail_filter(sh, float(src.height) / fy, h);
    auto horizontal = [&](const Bytes& in, Bytes& out, int rows) {
        for (int y = 0; y < rows; ++y)
            for (int i = 0; i < w * 3; ++i)
                out[y * w * 3 + i] = apply(xs[i / 3], in.data() + y * sw * 3 + i % 3, 3);
    };
    auto vertical = [&](const Bytes& in, Bytes& out, int cols) {
        for (int y = 0; y < h; ++y)
            for (int i = 0; i < cols * 3; ++i)
                out[y * cols * 3 + i] = apply(ys[y], in.data() + i, 3 * cols);
    };
    // Pillow 13 reverses the order on tall inputs. Each pass rounds.
    if (sh > 2 * sw) {
        Bytes tmp(sw * h * 3);
        vertical(reduced, tmp, sw);
        horizontal(tmp, result, h);
    } else {
        Bytes tmp(w * sh * 3);
        horizontal(reduced, tmp, sh);
        vertical(tmp, result, w);
    }
    JpegRoundTrip{}.apply(result, w, h);
    Image out{h, w, std::vector<float>(result.size())};
    std::transform(result.begin(), result.end(), out.rgb.begin(), [](uint8_t v) { return v / 255.f; });
    return out;
}
#endif

} // namespace

namespace magic_detail {

int context_capacity(std::size_t prefill, int max_length) {
    if (!prefill || max_length < 1 || max_length > context_limit)
        throw std::invalid_argument("invalid Magic Prompt prefill or generation length");
    if (prefill >= context_limit)
        throw std::invalid_argument("Magic Prompt text and image tokens leave no generation space "
                                    "in the 32768-token context");
    // max_length is a ceiling. Short answers remain possible even if the
    // requested ceiling exceeds the available slots.
    return std::min(context_limit, int(prefill) + max_length);
}

bool emit_token(int id, int past) {
    // EOS is never embedded, so it is valid just after the last KV slot.
    if (id == 151643 || id == 151645) return false;
    if (past >= context_limit)
        throw std::invalid_argument("Magic Prompt reached the 32768-token context limit during generation. "
                                    "Shorten the prompt or use fewer reference images");
    return true;
}

Patches patches(const Image& image) {
    if (image.width < 1 || image.height < 1 || image.width > 16384 || image.height > 16384 ||
        image.rgb.size() != size_t(image.width) * image.height * 3 ||
        !std::all_of(image.rgb.begin(), image.rgb.end(), [](float x) { return x >= 0.f && x <= 1.f; }))
        throw std::invalid_argument("invalid Magic Prompt RGB input");
    Image reduced;
    const Image* source = &image;
    if (std::max(image.height, image.width) > 1024) {
#ifdef XE_IMAGEGEN_JPEG
        reduced = thumbnail(image);
        source = &reduced;
#else
        throw std::invalid_argument("Magic Prompt references over 1024 pixels require libjpeg");
#endif
    }

    // Qwen3-VL uses Qwen2-VL smart_resize with factor 32 and 3136
    // minimum pixels. Its upper limit cannot be reached after thumbnailing.
    const int h = source->height, w = source->width;
    int height = int(std::nearbyint(h / 32.)) * 32;
    int width = int(std::nearbyint(w / 32.)) * 32;
    if (height * width < 3136) {
        const double scale = std::sqrt(3136. / (h * w));
        height = int(std::ceil(h * scale / 32)) * 32;
        width = int(std::ceil(w * scale / 32)) * 32;
    }
    if (height * width > max_patches * 256)
        throw std::invalid_argument("Magic Prompt ViT patch budget exceeded");
    // Interpolate directly into the packed tensor. For channels-last RGB,
    // Torch's bilinear CPU path forms all four weights before summation.
    // A horizontal then vertical filter changes values near BF16 ties.
    struct Coord { int lo, hi; float t; };
    auto axis = [](int in, int out, int stride) {
        std::vector<Coord> indices(out);
        for (int i = 0; i < out; ++i) {
            const float p = std::max(0.f, std::fma(float(in) / out, i + .5f, -.5f));
            const int j = std::min(int(p), in - 1);
            indices[i] = {j * stride, std::min(j + 1, in - 1) * stride, p - j};
        }
        return indices;
    };
    const auto xs = axis(w, width, 3), ys = axis(h, height, 3 * w);
    auto sample = [&](int x, int y, int c) {
        const auto sx = xs[x], sy = ys[y];
        const float* rgb = source->rgb.data() + c;
        if (w == width && h == height) return rgb[sy.lo + sx.lo];
        float v = rgb[sy.lo + sx.hi] * ((1.f - sy.t) * sx.t);
        v = std::fma(rgb[sy.lo + sx.lo], (1.f - sy.t) * (1.f - sx.t), v);
        v = std::fma(rgb[sy.hi + sx.lo], sy.t * (1.f - sx.t), v);
        return std::fma(rgb[sy.hi + sx.hi], sy.t * sx.t, v);
    };
    Patches out{width / 16, height / 16, std::vector<uint16_t>(height * width * 6),
                image.width, image.height};
    // [block_y, block_x, dy, dx, channel, time, pixel_y, pixel_x].
    // Each still frame occupies both temporal slices of the 3D convolution.
    for (int p = 0; p < out.width * out.height; ++p) {
        const int py = ((p / 4) / (out.width / 2) * 2 + p / 2 % 2) * 16;
        const int px = ((p / 4) % (out.width / 2) * 2 + p % 2) * 16;
        for (int c = 0; c < 3; ++c) {
            auto* dst = out.data.data() + p * patch_dim + c * 512;
            for (int i = 0; i < 256; ++i) {
                const float v = sample(px + i % 16, py + i / 16, c);
                dst[i] = dst[256 + i] = f32_to_bf16_rn((v - .5f) * 2.f);
            }
        }
    }
    return out;
}

std::vector<uint16_t> transpose_adapter(std::span<const uint16_t> a, int cols, float alpha) {
    if (cols <= 0 || cols > merged || a.size() != size_t(cols) * rank || alpha != 32.f)
        throw std::invalid_argument("expected BF16 Magic Prompt vision LoRA rank 128, alpha 32");
    std::vector<uint16_t> at(a.size());
    for (int c = 0; c < cols; ++c)
        for (int r = 0; r < rank; ++r) {
            const float v = std::bit_cast<float>(uint32_t(a[r * cols + c]) << 16);
            if (!std::isfinite(v)) throw std::invalid_argument("nonfinite vision LoRA");
            at[c * rank + r] = f32_to_bf16_rn(v * (alpha / rank));
        }
    return at;
}

} // namespace magic_detail

#ifndef XE_SAFETENSORS_CPU_ONLY
namespace {

constexpr int vit_dim = 1152, vit_ff = 4304, language_dim = 4096, heads = 16;
constexpr int head_stride = 96, query_tile = 64;
constexpr std::array<int, 3> taps{8, 16, 24};

// All 351 BF16 tensors including the three DeepStack mergers fit in
// 1,152,776,672 bytes before alignment. Use a single bounded allocation for
// these and the scratch. Do not retain it during language model generation.
class Arena {
    static constexpr size_t capacity = 1280ull << 20;
    L0Runtime& rt;
    uint8_t* base;
    size_t cursor = 0;
public:
    explicit Arena(L0Runtime& runtime) : rt(runtime), base(static_cast<uint8_t*>(rt.alloc_device(capacity))) {}
    Arena(const Arena&) = delete;
    ~Arena() {
        if (base && !rt.dma_fault_poisoned_) {
            try { release(); } catch (...) {} // runtime owns a failed release
        }
    }
    void release() {
        rt.free_device(base, capacity);
        base = nullptr;
    }
    template<class T = uint16_t>
    T* take(size_t elements) {
        const size_t bytes = elements * sizeof(T);
        if (bytes > capacity - cursor) throw std::runtime_error("Magic Prompt vision arena exhausted");
        T* result = reinterpret_cast<T*>(base + cursor);
        cursor += (bytes + 63) & ~size_t(63);
        return result;
    }
};

struct Affine { uint16_t *weight, *bias; };
struct ViTBlock { Affine ln1, qkv, proj, ln2, up, down; };
struct Merger { Affine norm, fc1, fc2; };

TensorView required(const SafetensorsStore& source, const std::string& key, const Shape& dims,
                    const std::string& dtype = "BF16") {
    const auto& tensor = source.get(key);
    size_t size = dtype == "BF16" ? 2 : 4;
    for (auto extent : dims) size *= extent;
    if (tensor.shape != dims || tensor.dtype != dtype || tensor.nbytes != size || tensor.file_off % 2)
        throw std::invalid_argument("invalid Magic Prompt vision tensor " + key);
    return tensor;
}

// The existing qwen4_vision XMX kernels accept arbitrary projection sizes
// (including FFN 4304). This loader owns the Qwen3-specific 4096 output
// shape, LoRA matrices and tap order independently of Qwen4's loader.
struct Vision {
    Device& gpu;
    L0Runtime& l0_;
    Arena arena;
    ze_kernel_handle_t pos_add, ln, mm, rope, qk, softmax, pv;
    uint16_t *state, *norm, *tmp, *q, *k, *v, *probs;
    float *scores, *reciprocals, *frequencies;
    Affine patch;
    uint16_t* positions;
    std::array<ViTBlock, 27> blocks;
    std::array<Merger, 3> deep;
    Merger main;

    // Correspond to vis_gemm_store in qwen4_vision.cl.
    enum Epilogue { Plain = 0, GeluTanh = 1, GeluExact = 2, Residual = 3 };
    void multiply(const uint16_t* x, Affine layer, uint16_t* y, int rows, int cols, int width,
                  Epilogue mode = Plain) {
        l0_.launch(mm, (cols + 63) / 64, (rows + 63) / 64, 1, 128, 1, 1,
                   x, layer.weight, layer.bias, y, rows, cols, width, int(mode));
    }
    void normalize(Affine layer, int rows, int width) {
        l0_.launch(ln, rows, 1, 1, 256, 1, 1, state, layer.weight, layer.bias, norm, width, 1.e-6f);
    }

    Vision(Device& device, const SafetensorsStore& encoder, const SafetensorsStore& lora,
           const std::string& kernel_dir) : gpu(device), l0_(device.l0_), arena(l0_) {
        auto module = l0_.load_module(kernel_dir, "qwen4_vision");
        pos_add = l0_.get_kernel(module, "vis_pos_embed_add_bf16");
        ln = l0_.get_kernel(module, "vis_layernorm_bf16");
        mm = l0_.get_kernel(module, "vis_gemm_bf16_bias");
        rope = l0_.get_kernel(module, "vis_rope_2d_bf16");
        qk = l0_.get_kernel(module, "vis_qk_xmx");
        softmax = l0_.get_kernel(module, "vis_softmax_bf16_single");
        pv = l0_.get_kernel(module, "vis_pv_xmx_bf16_single");

        state = arena.take(max_patches * vit_dim);
        norm = arena.take(max_patches * vit_dim);
        // Input patch, fused QKV projection and the GELU activations
        // have disjoint lifetimes. The final FC output fits in norm.
        static_assert(vit_ff > 3 * vit_dim && vit_ff >= patch_dim && language_dim <= 4 * vit_dim);
        tmp = arena.take(max_patches * vit_ff);
        q = arena.take(max_patches * heads * head_stride);
        k = arena.take(max_patches * heads * head_stride);
        v = arena.take(max_patches * heads * head_stride);
        scores = arena.take<float>(max_patches * heads * query_tile);
        probs = arena.take(max_patches * heads * query_tile);
        reciprocals = arena.take<float>(heads * query_tile);
        frequencies = arena.take<float>(18);
        std::array<float, 18> inv;
        for (int j = 0; j < 18; ++j) inv[j] = 1.f / std::pow(10000.f, j / 18.f);
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(frequencies, inv.data(), sizeof(inv));
        l0_.sync();
        gpu.transferred += sizeof(inv);
        auto* zero = arena.take(merged);
        l0_.memset_zero(zero, merged * 2);
        auto parameter = [&](const std::string& key, Shape dims) {
            const auto tensor = required(encoder, "model.visual." + key, dims);
            auto* dst = arena.take(tensor.nbytes / 2);
            gpu.upload(encoder, tensor, dst);
            return dst;
        };
        auto layernorm = [&](const std::string& name, int dim) {
            return Affine{parameter(name + ".weight", {dim}), parameter(name + ".bias", {dim})};
        };

        // Merge each of the 116 adapters exactly once. The resident matrix
        // is [out,in]. XMX computes B[out,128] @ (A.T[in,128]).T and adds
        // the scaled update to it. Q and K are idle until encoding begins.
        static_assert(max_patches * heads * head_stride >= merged * rank);
        auto patched = [&](const std::string& key, int out, int in) {
            Affine result{parameter(key + ".weight", {out, in}), parameter(key + ".bias", {out})};
            const auto prefix = "text_encoders.transformer.visual." + key;
            const auto a = required(lora, prefix + ".lora_A.weight", {rank, in});
            const auto b = required(lora, prefix + ".lora_B.weight", {out, rank});
            const auto alpha = required(lora, prefix + ".alpha", {}, "F32");
            float scale;
            std::memcpy(&scale, alpha.data, sizeof(scale));
            const auto at = magic_detail::transpose_adapter(
                {reinterpret_cast<const uint16_t*>(a.data), a.nbytes / 2}, in, scale);
            L0Runtime::DmaUnwindGuard upload_guard(l0_);
            gpu.upload(lora, b, q);
            l0_.h2d(k, at.data(), a.nbytes);
            gpu.transferred += a.nbytes;
            multiply(q, {k, zero}, result.weight, out, in, rank, Residual);
            l0_.sync();
            return result;
        };
        patch = {parameter("patch_embed.proj.weight", {vit_dim, 3, 2, 16, 16}),
                 parameter("patch_embed.proj.bias", {vit_dim})};
        positions = parameter("pos_embed.weight", {48 * 48, vit_dim});
        for (size_t i = 0; i < blocks.size(); ++i) {
            const auto key = "blocks." + std::to_string(i) + ".";
            blocks[i] = {layernorm(key + "norm1", vit_dim),
                         patched(key + "attn.qkv", 3 * vit_dim, vit_dim),
                         patched(key + "attn.proj", vit_dim, vit_dim),
                         layernorm(key + "norm2", vit_dim),
                         patched(key + "mlp.linear_fc1", vit_ff, vit_dim),
                         patched(key + "mlp.linear_fc2", vit_dim, vit_ff)};
        }
        auto merger = [&](const std::string& key, int dim) {
            return Merger{layernorm(key + ".norm", dim),
                          patched(key + ".linear_fc1", merged, merged),
                          patched(key + ".linear_fc2", language_dim, merged)};
        };
        main = merger("merger", vit_dim);
        for (size_t i = 0; i < deep.size(); ++i)
            deep[i] = merger("deepstack_merger_list." + std::to_string(i), merged);
    }

    std::vector<float> extract(const Merger& merger, int rows, int group) {
        // Main merger normalizes before grouping. DeepStack normalizes
        // the concatenated 2x2 patches after grouping.
        normalize(merger.norm, rows / group, group * vit_dim);
        multiply(norm, merger.fc1, tmp, rows / 4, merged, merged, GeluExact);
        multiply(tmp, merger.fc2, norm, rows / 4, language_dim, merged);
        std::vector<uint16_t> bf((rows / 4) * language_dim);
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.d2h(bf.data(), norm, bf.size() * 2);
        l0_.sync();
        std::vector<float> result(bf.size());
        for (size_t j = 0; j < bf.size(); ++j) {
            result[j] = from_bf16(bf[j]);
            if (!std::isfinite(result[j])) throw std::runtime_error("nonfinite vision feature");
        }
        return result;
    }

    VisionInput run(const magic_detail::Patches& input) {
        const int rows = input.height * input.width, padded = (rows + 31) & ~31;
        VisionInput result;
        result.width = input.width / 2;
        result.height = input.height / 2;
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(tmp, input.data.data(), input.data.size() * 2);
        l0_.sync();
        gpu.transferred += input.data.size() * 2;
        l0_.memset_zero(v, heads * head_stride * padded * 2);
        multiply(tmp, patch, state, rows, vit_dim, patch_dim);
        l0_.launch(pos_add, (vit_dim + 127) / 128, rows, 1, 128, 1, 1,
                   state, positions, rows, vit_dim, input.height, input.width, 48);
        size_t tap = 0;
        for (int i = 0; i < int(blocks.size()); ++i) {
            const auto& layer = blocks[i];
            normalize(layer.ln1, rows, vit_dim);
            multiply(norm, layer.qkv, tmp, rows, 3 * vit_dim, vit_dim);
            l0_.launch(rope, heads, rows, 1, 64, 1, 1,
                       tmp, frequencies, q, k, v, rows, input.height, input.width, padded);
            for (int start = 0; start < rows; start += query_tile) {
                const int count = std::min(query_tile, rows - start);
                l0_.launch(qk, (rows + 127) / 128, (count + 15) / 16, heads, 64, 1, 1,
                           q, k, scores, rows, padded, start, count);
                l0_.launch(softmax, count, heads, 1, 128, 1, 1,
                           scores, probs, reciprocals, rows, padded);
                l0_.launch(pv, 1, (count + 15) / 16, heads, 64, 1, 1,
                           probs, v, norm, reciprocals, padded, start, count, heads);
            }
            multiply(norm, layer.proj, state, rows, vit_dim, vit_dim, Residual);
            normalize(layer.ln2, rows, vit_dim);
            multiply(norm, layer.up, tmp, rows, vit_ff, vit_dim, GeluTanh);
            multiply(tmp, layer.down, state, rows, vit_dim, vit_ff, Residual);
            if (tap < taps.size() && taps[tap] == i) {
                result.deep[tap] = extract(deep[tap], rows, 4);
                ++tap;
            }
        }
        result.main = extract(main, rows, 1);
        return result;
    }
};

} // namespace

MagicReferences magic_vision(Device& gpu, const SafetensorsStore& encoder,
                             const SafetensorsStore& lora, const std::string& kernel_dir,
                             std::span<const std::filesystem::path> paths) {
    if (paths.empty()) return {};
    if (paths.size() > 50) throw std::invalid_argument("Magic Prompt supports up to 50 references");
    MagicReferences result;
    result.dimensions.reserve(paths.size());
    result.features.reserve(paths.size());
    Vision vision(gpu, encoder, lora, kernel_dir);
    int merged_tokens = 0;
    for (const auto& path : paths) {
        // The temporary full-resolution image dies before the vision pass.
        const auto input = magic_detail::patches(load_image(path));
        merged_tokens += input.width * input.height / 4;
        if (merged_tokens >= magic_detail::context_limit)
            throw std::invalid_argument("Magic Prompt references alone fill the 32768-token context");
        result.dimensions.push_back({input.source_height, input.source_width, {}});
        result.features.push_back(vision.run(input));
    }
    vision.arena.release();
    return result;
}

#endif // XE_SAFETENSORS_CPU_ONLY

} // namespace xe2::imagegen
