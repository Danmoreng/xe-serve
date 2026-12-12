// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "snapback.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <csetjmp>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <png.h>
#include <zlib.h>
#ifdef XE_IMAGEGEN_JPEG
#include <jpeglib.h>
#endif

namespace xe2::imagegen {
namespace {

size_t pixel_count(int h, int w) {
    // Limit host allocations before asking an image codec to decode.
    if (h < 1 || w < 1 || h > 16384 || w > 16384 || size_t(h) * w > (64u << 20))
        throw std::invalid_argument("invalid image dimensions or over 64 megapixels");
    return size_t(h) * w;
}

void validate(std::span<const float> data, size_t expected) {
    if (data.size() != expected ||
        !std::all_of(data.begin(), data.end(), [](float x) { return x >= 0.f && x <= 1.f; }))
        throw std::invalid_argument("expected image or mask samples in [0,1] with matching dimensions");
}

size_t validate(const Image& image) {
    const auto n = pixel_count(image.height, image.width);
    validate(image.rgb, 3 * n);
    if (!image.alpha.empty()) validate(image.alpha, n);
    return n;
}

float unit(float v) { return std::clamp(v, 0.f, 1.f); }

// Keep libpng's allocations and all C++ objects outside its jump target.
// Decode raw channel values, without applying display gamma or compositing.
struct PngReader {
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    std::vector<png_byte> pixels;
    std::vector<png_bytep> rows;

    ~PngReader() { if (png) png_destroy_read_struct(&png, &info, nullptr); }

    Image read(FILE* file) {
        if (!info) throw std::runtime_error("cannot initialize PNG reader");
        if (setjmp(png_jmpbuf(png))) throw std::runtime_error("invalid PNG image");
        png_init_io(png, file);
        png_set_user_limits(png, 16384, 16384);
        png_read_info(png, info);
        const int h = int(png_get_image_height(png, info)), w = int(png_get_image_width(png, info));
        const size_t n = pixel_count(h, w);
        png_set_expand(png);  // palette, low-bit grayscale and tRNS
        png_set_gray_to_rgb(png);
        png_set_interlace_handling(png);
        png_read_update_info(png, info);
        const int channels = png_get_channels(png, info), bits = png_get_bit_depth(png, info);
        if ((channels != 3 && channels != 4) || (bits != 8 && bits != 16))
            throw std::runtime_error("unsupported PNG channel layout");
        const size_t stride = png_get_rowbytes(png, info);
        if (stride != size_t(w) * channels * (bits / 8))
            throw std::runtime_error("invalid PNG row stride");
        pixels.resize(stride * h);
        rows.resize(h);
        for (int y = 0; y < h; ++y) rows[y] = pixels.data() + y * stride;
        png_read_image(png, rows.data());
        png_read_end(png, nullptr);

        Image out{h, w, std::vector<float>(3 * n)};
        if (channels == 4) out.alpha.resize(n);
        auto sample = [&](size_t i) {
            if (bits == 8) return pixels[i] / 255.f;
            return (pixels[2 * i] * 256 + pixels[2 * i + 1]) / 65535.f;
        };
        for (size_t i = 0; i < n; ++i) {
            for (int c = 0; c < 3; ++c) out.rgb[i * 3 + c] = sample(i * channels + c);
            if (channels == 4) out.alpha[i] = sample(i * 4 + 3);
        }
        return out;
    }
};

struct PngWriter {
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;

    ~PngWriter() { if (png) png_destroy_write_struct(&png, &info); }

    bool write(FILE* file, int w, int h, int channels, const uint8_t* bytes) {
        if (setjmp(png_jmpbuf(png))) return false;
        png_init_io(png, file);
        png_set_IHDR(png, info, w, h, 8, channels == 4 ? PNG_COLOR_TYPE_RGBA : PNG_COLOR_TYPE_RGB,
                     PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_BASE, PNG_FILTER_TYPE_BASE);
        png_set_sRGB(png, info, PNG_sRGB_INTENT_PERCEPTUAL);
        // Paeth predicts neighboring pixels well on renders. RLE compresses
        // flat regions without an expensive search for matching strings.
        png_set_filter(png, PNG_FILTER_TYPE_BASE, PNG_FILTER_PAETH);
        png_set_compression_level(png, Z_BEST_SPEED);
        png_set_compression_strategy(png, Z_RLE);
        png_write_info(png, info);
        for (int y = 0; y < h; ++y) png_write_row(png, bytes + size_t(y) * w * channels);
        png_write_end(png, info);
        return true;
    }
};

#ifdef XE_IMAGEGEN_JPEG
struct JpegReader {
    jpeg_decompress_struct decoder{};
    jpeg_error_mgr errors{};
    std::jmp_buf jump;
    Image image;
    std::vector<JSAMPLE> row;

    ~JpegReader() { jpeg_destroy_decompress(&decoder); }

    Image read(FILE* file) {
        decoder.err = jpeg_std_error(&errors);
        decoder.client_data = this;
        errors.error_exit = [](j_common_ptr ctx) {
            std::longjmp(static_cast<JpegReader*>(ctx->client_data)->jump, 1);
        };
        if (setjmp(jump)) throw std::runtime_error("invalid JPEG image");
        jpeg_create_decompress(&decoder);
        jpeg_stdio_src(&decoder, file);
        jpeg_read_header(&decoder, TRUE);
        const int h = int(decoder.image_height), w = int(decoder.image_width);
        const size_t n = pixel_count(h, w);
        decoder.out_color_space = JCS_RGB;
        jpeg_start_decompress(&decoder);
        if (decoder.output_components != 3) throw std::runtime_error("unsupported JPEG layout");
        image = {h, w, std::vector<float>(3 * n)};
        row.resize(w * 3);
        while (decoder.output_scanline < decoder.output_height) {
            const size_t first = decoder.output_scanline * row.size();
            JSAMPROW ptr = row.data();
            if (jpeg_read_scanlines(&decoder, &ptr, 1) != 1)
                throw std::runtime_error("truncated JPEG scanline");
            for (size_t i = 0; i < row.size(); ++i) image.rgb[first + i] = row[i] / 255.f;
        }
        if (!jpeg_finish_decompress(&decoder) || errors.num_warnings)
            throw std::runtime_error("incomplete JPEG image");
        return std::move(image);
    }
};
#endif

Image read_bmp(FILE* file) {
    // Windows BITMAPINFOHEADER or later, uncompressed BGR or BGRX.
    std::array<uint8_t, 54> header;
    if (std::fread(header.data(), 1, header.size(), file) != header.size())
        throw std::runtime_error("truncated BMP header");
    auto u16 = [&](int i) { return header[i] + header[i + 1] * 256u; };
    auto u32 = [&](int i) { return u16(i) | (u16(i + 2) << 16); };
    const int w = int(u32(18)), signed_h = int(u32(22));
    const auto bits = u16(28);
    if (u32(14) < 40 || u32(10) < 14ull + u32(14) || u16(26) != 1 || u32(30) != 0 ||
        (bits != 24 && bits != 32) || signed_h < -16384 || std::fseek(file, u32(10), SEEK_SET))
        throw std::runtime_error("expected uncompressed 24 or 32 bit BMP");
    const int h = std::abs(signed_h);
    Image out{h, w, std::vector<float>(3 * pixel_count(h, w))};
    const int bytes = int(bits / 8);
    std::vector<uint8_t> row((w * bytes + 3) & ~3);
    for (int i = 0; i < h; ++i) {
        if (std::fread(row.data(), 1, row.size(), file) != row.size())
            throw std::runtime_error("truncated BMP pixels");
        const int y = signed_h < 0 ? i : h - 1 - i;
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                out.rgb[3 * (y * w + x) + c] = row[x * bytes + 2 - c] / 255.f;
    }
    return out;
}

} // namespace

Image load_image(const std::filesystem::path& path) {
    auto close = [](FILE* stream) { std::fclose(stream); };
    std::unique_ptr<FILE, decltype(close)> file(std::fopen(path.c_str(), "rb"), close);
    if (!file) throw std::system_error(errno, std::generic_category(), "open image " + path.string());
    std::array<uint8_t, 8> magic{};
    if (std::fread(magic.data(), 1, magic.size(), file.get()) != magic.size() ||
        std::fseek(file.get(), 0, SEEK_SET))
        throw std::runtime_error("cannot read image signature");
    if (png_sig_cmp(magic.data(), 0, 8) == 0) return PngReader{}.read(file.get());
    if (magic[0] == 'B' && magic[1] == 'M') return read_bmp(file.get());
    if (magic[0] == 0xff && magic[1] == 0xd8) {
#ifdef XE_IMAGEGEN_JPEG
        return JpegReader{}.read(file.get());
#else
        throw std::runtime_error("JPEG input requires a build with libjpeg");
#endif
    }
    throw std::invalid_argument("unsupported image format");
}

void save_png(const std::filesystem::path& path, const Image& image) {
    const auto n = validate(image);
    const int channels = image.alpha.empty() ? 3 : 4;
    std::vector<uint8_t> bytes(n * channels);
    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) bytes[i * channels + c] = uint8_t(255.f * image.rgb[3 * i + c]);
        if (channels == 4) bytes[i * 4 + 3] = uint8_t(255.f * image.alpha[i]);
    }
    PngWriter writer;
    if (!writer.info) throw std::runtime_error("cannot initialize PNG writer");
    auto* out = std::fopen(path.c_str(), "wbx");
    if (!out) throw std::system_error(errno, std::generic_category(), "create PNG " + path.string());
    const bool written = writer.write(out, image.width, image.height, channels, bytes.data());
    const bool closed = std::fclose(out) == 0;
    if (!written || !closed) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        throw std::runtime_error(written ? "failed to flush PNG" : "failed to write PNG");
    }
}

Image decoder_image(std::span<const uint16_t> bf16_hwc, int height, int width) {
    if (bf16_hwc.size() != pixel_count(height, width) * 3)
        throw std::invalid_argument("expected HWC BF16 decoder output");
    Image out{height, width, std::vector<float>(bf16_hwc.size())};
    for (size_t i = 0; i < bf16_hwc.size(); ++i) {
        const float value = std::bit_cast<float>(uint32_t(bf16_hwc[i]) << 16);
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite RGB");
        out.rgb[i] = unit((value + 1.f) * 0.5f);
    }
    return out;
}

Mask image_mask(const Image& image, MaskChannel channel) {
    const auto n = validate(image);
    Mask mask{image.height, image.width, std::vector<float>(n)};
    if (channel == MaskChannel::Alpha) {
        for (size_t i = 0; i < image.alpha.size(); ++i) mask.values[i] = 1.f - image.alpha[i];
    } else {
        const int c = int(channel) - int(MaskChannel::Red);
        if (c < 0 || c > 2) throw std::invalid_argument("invalid mask channel");
        for (size_t i = 0; i < n; ++i) mask.values[i] = image.rgb[3 * i + c];
    }
    return mask;
}

namespace {

int nearest(int dst, int src_size, int dst_size) {
    return std::min(int(dst * (float(src_size) / dst_size)), src_size - 1);
}

struct Samples {
    std::array<int, 4> index{};
    std::array<float, 4> weight{};
    int count = 0;
};

// PyTorch align_corners=false. Bicubic uses Keys' kernel with a = -0.75
// and repeats border pixels, including at the negative half-pixel edges.
std::vector<Samples> sampling(int in, int out, Resize mode) {
    std::vector<Samples> table(out);
    for (int i = 0; i < out; ++i) {
        auto& s = table[i];
        if (mode == Resize::Nearest || in == out) {
            s.count = 1;
            s.index[0] = nearest(i, in, out);
            s.weight[0] = 1.f;
            continue;
        }
        const float scale = float(in) / out;
        const float u = mode == Resize::Bicubic ? std::fma(scale, i + 0.5f, -0.5f)
                                                 : scale * (i + 0.5f) - 0.5f;
        const int base = int(std::floor(u));
        const float t = u - base;
        if (mode == Resize::Bilinear) {
            s.count = 2;
            s.weight = {1.f - t, t};
        } else if (mode == Resize::Bicubic) {
            auto inner = [](float x) { return std::fma(1.25f, x, -2.25f) * x * x + 1.f; };
            auto outer = [](float x) { return std::fma(std::fma(-0.75f, x, 3.75f), x, -6.f) * x + 3.f; };
            s.count = 4;
            s.weight = {outer(1.f + t), inner(t), inner(1.f - t), outer(1.f + (1.f - t))};
        } else throw std::invalid_argument("unsupported resize method");
        for (int j = 0; j < s.count; ++j)
            s.index[j] = std::clamp(base + j - (s.count == 4), 0, in - 1);
        // The pinned Torch CPU interpolation kernel accumulates the first
        // pair as fma(sample0, weight0, sample1 * weight1), then taps 2,3.
        std::swap(s.index[0], s.index[1]);
        std::swap(s.weight[0], s.weight[1]);
    }
    return table;
}

template <int C>
void resize_plane(const std::vector<float>& src, int h, int w, std::vector<float>& dst,
                  int dh, int dw, Resize mode) {
    dst.resize(size_t(dh) * dw * C);
    if (mode == Resize::Area) {
        // Torch area is adaptive average pooling. The integer bins can
        // overlap when the input is not a multiple of the requested size.
        for (int y = 0; y < dh; ++y) {
            const int y0 = y * h / dh, y1 = ((y + 1) * h + dh - 1) / dh;
            for (int x = 0; x < dw; ++x) {
                const int x0 = x * w / dw, x1 = ((x + 1) * w + dw - 1) / dw;
                float* out = dst.data() + (y * dw + x) * C;
                for (int yy = y0; yy < y1; ++yy)
                    for (int xx = x0; xx < x1; ++xx)
                        for (int c = 0; c < C; ++c) out[c] += src[(yy * w + xx) * C + c];
                for (int c = 0; c < C; ++c) out[c] = unit(out[c] / (y1 - y0) / (x1 - x0));
            }
        }
        return;
    }
    const auto xs = sampling(w, dw, mode), ys = sampling(h, dh, mode);
    for (int y = 0; y < dh; ++y) {
        const auto& row = ys[y];
        for (int x = 0; x < dw; ++x) {
            const auto& col = xs[x];
            for (int c = 0; c < C; ++c) {
                float value = 0;
                for (int j = 0; j < row.count; ++j) {
                    const auto* line = src.data() + row.index[j] * w * C;
                    float partial = 0;
                    for (int i = 0; i < col.count; ++i)
                        partial = std::fma(line[col.index[i] * C + c], col.weight[i], partial);
                    value = std::fma(partial, row.weight[j], value);
                }
                dst[(y * dw + x) * C + c] = unit(value);
            }
        }
    }
}

void gaussian(std::vector<float>& plane, int h, int w, float sigma) {
    const int radius = int(std::nearbyint(8. * sigma + 1.)) / 2;
    if (radius == 0) return;
    if (radius >= std::min(h, w))
        throw std::invalid_argument("Snapback reflection padding must be smaller than image dimensions");
    std::vector<float> taps(2 * radius + 1);
    double sum = 0;
    for (int i = -radius; i <= radius; ++i) {
        taps[i + radius] = std::exp(-(i * i) / (2.f * (sigma * sigma)));
        sum += taps[i + radius];
    }
    for (float& tap : taps) tap /= float(sum);

    // Separable convolution. Reflection excludes the edge sample.
    auto reflect = [](int x, int n) { return x < 0 ? -x : x >= n ? 2 * n - 2 - x : x; };
    std::vector<float> tmp(plane.size()), padded(w + 2 * radius);
    for (int y = 0; y < h; ++y) {
        for (int x = -radius; x < w + radius; ++x)
            padded[x + radius] = plane[y * w + reflect(x, w)];
        auto* dst = tmp.data() + y * w;
        for (int k = 0; k <= 2 * radius; ++k)
            for (int x = 0; x < w; ++x) dst[x] += padded[x + k] * taps[k];
    }
    std::fill(plane.begin(), plane.end(), 0.f);
    for (int y = 0; y < h; ++y) {
        auto* dst = plane.data() + y * w;
        for (int k = 0; k <= 2 * radius; ++k) {
            const auto* src = tmp.data() + reflect(y + k - radius, h) * w;
            for (int x = 0; x < w; ++x) dst[x] += src[x] * taps[k];
        }
    }
}

// Exact Euclidean distance to the closest changed pixel in linear time.
// Horizontal sweeps find squared costs. The minimum over all source rows
// is the lower envelope of parabolas cost[row] + (y - row)^2.
void distances(std::vector<float>& plane, int h, int w) {
    constexpr int absent = 1 << 30;
    std::vector<int> costs(plane.size(), absent);
    for (int y = 0; y < h; ++y) {
        int near = -1;
        for (int x = 0; x < w; ++x) {
            const int i = y * w + x;
            if (plane[i] != 0.f) near = x;
            if (near != -1) costs[i] = (x - near) * (x - near);
        }
        near = -1;
        for (int x = w - 1; x >= 0; --x) {
            const int i = y * w + x;
            if (plane[i] != 0.f) near = x;
            if (near != -1) costs[i] = std::min(costs[i], (x - near) * (x - near));
        }
    }
    std::vector<int> rows(h);
    std::vector<double> starts(h);
    for (int x = 0; x < w; ++x) {
        int size = 0;
        for (int y = 0; y < h; ++y) {
            const int cost = costs[y * w + x];
            if (cost == absent) continue;
            double start = 0;
            while (size > 0) {
                const int prev = rows[size - 1];
                start = (cost + y * y - costs[prev * w + x] - prev * prev) / (2. * (y - prev));
                if (size == 1 || start > starts[size - 1]) break;
                --size;
            }
            starts[size] = start;
            rows[size++] = y;
        }
        // The caller handles the all-unchanged image before this pass.
        int j = 0;
        for (int y = 0; y < h; ++y) {
            while (j + 1 < size && starts[j + 1] < y) ++j;
            const int r = rows[j];
            plane[y * w + x] = float(std::sqrt(double(costs[r * w + x] + (y - r) * (y - r))));
        }
    }
}

using Color = std::array<float, 3>;

// CIE Lab, D65 2-degree observer and the same sRGB matrices and
// piecewise transfer functions as the pinned Kornia color conversions.
Color to_lab(const float* rgb) {
    auto linear = [](float v) { return v > 0.04045f ? std::pow((v + 0.055f) / 1.055f, 2.4f) : v / 12.92f; };
    auto f = [](float v) { return v > 0.008856f ? std::pow(v, 1.f / 3.f) : 7.787f * v + 4.f / 29.f; };
    const float r = linear(rgb[0]), g = linear(rgb[1]), b = linear(rgb[2]);
    const float x = f((0.412453f * r + 0.357580f * g + 0.180423f * b) / 0.95047f);
    const float y = f(0.212671f * r + 0.715160f * g + 0.072169f * b);
    const float z = f((0.019334f * r + 0.119193f * g + 0.950227f * b) / 1.08883f);
    return {116.f * y - 16.f, 500.f * (x - y), 200.f * (y - z)};
}

Color from_lab(const Color& lab) {
    auto f = [](float v) { return v > 0.2068966f ? v * v * v : (v - 4.f / 29.f) / 7.787f; };
    auto srgb = [](float v) { return unit(v > 0.0031308f ? 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f : 12.92f * v); };
    const float t = (lab[0] + 16.f) / 116.f;
    const float x = f(t + lab[1] / 500.f) * 0.95047f;
    const float y = f(t);
    const float z = f(std::max(0.f, t - lab[2] / 200.f)) * 1.08883f;
    return {
        srgb(3.2404813432f * x - 1.5371515163f * y - 0.4985363262f * z),
        srgb(-0.9692549500f * x + 1.8759900015f * y + 0.0415559266f * z),
        srgb(0.0556466391f * x - 0.2040413384f * y + 1.0573110696f * z),
    };
}

} // namespace

Image resize_image(const Image& image, int height, int width, Resize mode) {
    validate(image);
    pixel_count(height, width);
    if (image.height == height && image.width == width) return image;
    Image out{height, width, {}};
    resize_plane<3>(image.rgb, image.height, image.width, out.rgb, height, width, mode);
    if (!image.alpha.empty())
        resize_plane<1>(image.alpha, image.height, image.width, out.alpha, height, width, mode);
    return out;
}

Image snapback(const Image& image, const Image& reference, const SnapbackOptions& options, const Mask* mask) {
    validate(image);
    const auto n = validate(reference);
    const int h = reference.height, w = reference.width;
    const auto [threshold, blur, feather, shade] = options;
    if (!(threshold >= 0 && threshold <= 255 && blur >= 0 && blur <= 64 && feather >= 0 && feather <= 512))
        throw std::invalid_argument("invalid Snapback options");
    Image out;
    if (image.height == h && image.width == w) {
        out = {h, w, image.rgb};
    } else if (image.height == (h / 32) * 32 && image.width == (w / 32) * 32) {
        out = resize_image(image, h, w, Resize::Bicubic);
        out.alpha.clear();
    } else {
        return {image.height, image.width, image.rgb};
    }
    if (mask) validate(mask->values, pixel_count(mask->height, mask->width));

    std::vector<float> dist(n);
    for (size_t i = 0; i < n; ++i) {
        float total = 0;
        for (int c = 0; c < 3; ++c)
            total += std::abs(out.rgb[3 * i + c] - reference.rgb[3 * i + c]);
        dist[i] = (total / 3.f) * 255.f;
    }
    if (blur > 0.f) gaussian(dist, h, w, blur);
    size_t changed = 0;
    for (int y = 0; y < h; ++y) {
        const int row = mask ? nearest(y, mask->height, h) * mask->width : 0;
        for (int x = 0; x < w; ++x) {
            float& d = dist[y * w + x];
            const bool keep = mask && mask->values[row + nearest(x, mask->width, w)] > 0.5f;
            d = (d >= threshold || keep) ? 1.f : 0.f;
            changed += d != 0.f;
        }
    }
    if (changed == 0) return {h, w, reference.rgb};
    if (changed == n) return out;
    distances(dist, h, w);

    Color shift{};
    size_t ring = 0;
    if (shade) {
        const float radius = std::max(std::nearbyint(feather), 1.f);
        std::array<double, 3> sum{};
        for (size_t i = 0; i < n; ++i) {
            if (dist[i] == 0.f || dist[i] > radius) continue;
            const auto ref = to_lab(reference.rgb.data() + 3 * i);
            const auto edit = to_lab(out.rgb.data() + 3 * i);
            for (int c = 0; c < 3; ++c) sum[c] += ref[c] - edit[c];
            ++ring;
        }
        if (ring > 50)
            for (int c = 0; c < 3; ++c) shift[c] = float(sum[c] / ring);
    }
    for (size_t i = 0; i < n; ++i) {
        float a = dist[i] == 0.f ? 1.f : 0.f;
        if (feather > 0) {
            const float t = unit(1.f - dist[i] / feather);
            a = t * t * (3.f - 2.f * t);
        }
        auto* pixel = out.rgb.data() + i * 3;
        const auto* ref = reference.rgb.data() + i * 3;
        if (a == 0.f) {
            std::copy_n(ref, 3, pixel);
            continue;
        }
        if (ring > 50) {
            auto lab = to_lab(pixel);
            for (int c = 0; c < 3; ++c) lab[c] += shift[c];
            const auto color = from_lab(lab);
            std::copy(color.begin(), color.end(), pixel);
        }
        for (int c = 0; c < 3; ++c) {
            const float delta = pixel[c] - ref[c];
            pixel[c] = a < .5f ? ref[c] + a * delta : pixel[c] - (1.f - a) * delta;
        }
    }
    return out;
}

} // namespace xe2::imagegen
