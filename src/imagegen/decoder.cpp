// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "decoder.hpp"
#include "host_util.hpp"

namespace xe2::imagegen {
namespace {
constexpr int tile_pixels = 128*128;
constexpr int tile_elements = tile_pixels*9*512;
}

Decoder::Decoder(Device& device, const SafetensorsStore& vae, int max_pixels)
    : gpu(device), l0_(device.l0_), source(vae), capacity(max_pixels) {
    if (max_pixels < 256*256 || max_pixels > 2048*2048)
        throw std::invalid_argument("invalid VAE workspace dimensions");
    const size_t frame_bytes = size_t(max_pixels)*256*2;
    columns = l0_.get_kernel(gpu.image, "id46_columns");
    spatial = l0_.get_kernel(gpu.image, "id46_spatial");
    statistics = l0_.get_kernel(gpu.image, "id46_statistics");
    normalize = l0_.get_kernel(gpu.image, "id46_group_norm");
    bias = l0_.get_kernel(gpu.image, "id46_bias");
    transpose = l0_.get_kernel(gpu.image, "id46_transpose_v");
    softmax = l0_.get_kernel(gpu.image, "id46_vae_softmax");
    auto alloc = [&](size_t bytes) { return static_cast<Word*>(l0_.alloc_device(bytes)); };
    h = alloc(frame_bytes);
    a = alloc(frame_bytes);
    b = alloc(frame_bytes);
    tile = alloc(tile_elements*2);
    sums = alloc((max_pixels+512)*2*sizeof(float));
    stats = alloc(32*2*sizeof(float));
}

// Checkpoint OIHW -> row-major [out, kernel_y, kernel_x, in]. Convert
// only the requested tensors. Encoder and decoder cache keys are disjoint.
void* Decoder::weight(const std::string& suffix, const Shape& dims) {
    const auto name = branch + suffix;
    if (auto it = weights.find(name); it != weights.end()) return it->second;
    const auto& t = source.get(name);
    if (t.dtype != "F32" || t.shape != dims || t.file_off % 4)
        throw std::invalid_argument("invalid VAE tensor " + name);
    auto* data = reinterpret_cast<const float*>(t.data);
    const int taps = dims.size() == 1 ? 1 : int(dims[2] * dims[3]);
    const int channels = dims.size() == 1 ? 1 : int(dims[1]);
    const int stride = channels == 3 && taps == 9 ? 32 : taps*channels;
    std::vector<Word> w(dims[0]*stride);
    for (int n = 0; n < dims[0]; ++n)
        for (int i = 0; i < taps; ++i)
            for (int c = 0; c < channels; ++c) {
                const auto x = f32_to_bf16_rn(data[(n*channels+c)*taps+i]);
                if (!std::isfinite(from_bf16(x))) throw std::runtime_error("nonfinite VAE tensor");
                w[n*stride + i*channels+c] = x;
            }
    void* dst = l0_.alloc_device(w.size()*2);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(dst, w.data(), w.size()*2);
    l0_.sync();
    gpu.transferred += w.size()*2;
    return weights[name] = dst;
}

void Decoder::gemm(Word* x, void* w, Word* y, int rows, int cols, int k) {
    if ((cols != 128 && cols%256 != 0) || !gpu.use_wide)
        l0_.launch(gpu.mm, (cols+63)/64, (rows+63)/64,1, 128,1,1, x,w,y,rows,cols,k);
    else {
        const int n = cols == 128 ? 4 : 8;
        l0_.launch(gpu.wide, cols/(n*32),(rows+255)/256,1, n*64,1,1, x,w,y,rows,cols,k,n);
    }
}

void Decoder::conv(const std::string& name, Word* x, Word* y, Grid grid, int in, int out,
                   int kernel, int mode, Word* residual) {
    auto* w = weight(name+".weight", {out,in,kernel,kernel});
    auto* offset = weight(name+".bias", {out});
    const int k = in == 3 ? 32 : kernel*kernel*in;
    const int n = grid.size();
    for (int start = 0; start < n; start += tile_pixels) {
        const int count = std::min(tile_pixels, n-start);
        auto* src = x;
        if (kernel == 3) {
            const int work = in == 3 ? count : count*k/8;
            l0_.launch(columns, (work+255)/256,1,1, 256,1,1, x,tile,start,grid.w,grid.h,in,mode,count);
            src = tile;
        } else src += start*in;
        gemm(src, w, y + start*out, count, out, k);
    }
    l0_.launch(bias, (n*out+255)/256,1,1, 256,1,1, y,offset,residual ? residual : y,out,
               int(residual != nullptr),n*out);
}

void Decoder::norm(const std::string& name, Word* src, Word* dst, Grid grid, int channels, int silu) {
    auto* gain = weight(name+".weight", {channels});
    auto* offset = weight(name+".bias", {channels});
    const int n = grid.size(), parts = (n+255)/256;
    l0_.launch(spatial, channels/64,parts,1, 64,1,1, src,sums,channels,n);
    l0_.launch(statistics, 32,1,1, 256,1,1, sums,stats,parts,channels,n);
    // The /8 grid is always even on both axes. All group-norm widths
    // are multiples of 128, including the final encoder stage.
    l0_.launch(normalize, n*channels/256,1,1, 256,1,1, src,dst,stats,gain,offset,channels,silu);
}

void Decoder::residual(const std::string& name, Grid grid, int in, int out) {
    norm(name+".norm1", h, a, grid, in);
    conv(name+".conv1", a, b, grid, in, out, 3);
    norm(name+".norm2", b, a, grid, out);
    if (in == out) {
        conv(name+".conv2", a, b, grid, out, out, 3, 0, h);
        std::swap(h,b);
    } else {
        conv(name+".nin_shortcut", h, b, grid, in, out, 1);
        conv(name+".conv2", a, h, grid, out, out, 3, 0, b);
    }
}

void Decoder::attention(Grid grid) {
    constexpr int width = 512;
    const int count = grid.size(), stride = (count+31)/32*32;
    const int batch = std::min(2048, tile_elements/stride);
    Word *q=b, *k=q+stride*width, *v=k+stride*width, *vt=v+stride*width;
    norm("mid.attn_1.norm", h, a, grid, width, 0);
    conv("mid.attn_1.q", a, q, grid, width, width, 1);
    conv("mid.attn_1.k", a, k, grid, width, width, 1);
    conv("mid.attn_1.v", a, v, grid, width, width, 1);
    l0_.launch(transpose, width/64,stride,1, 64,1,1, v,vt,count,stride);
    for (int i = 0; i < count; i += batch) {
        const int rows = std::min(count-i, batch);
        gemm(q+i*width, k, tile, rows, stride, width);
        l0_.launch(softmax, rows,1,1, 256,1,1, tile,count,stride);
        gemm(tile, vt, a+i*width, rows, width, stride);
    }
    conv("mid.attn_1.proj_out", a, b, grid, width, width, 1, 0, h);
    std::swap(h,b);
}

std::vector<uint16_t> Decoder::decode(std::span<const Word> input, int w, int height) {
    IdeogramGeometry shape(w,height);
    if (input.size() != shape.latent_elements() || w*height > capacity)
        throw std::invalid_argument("invalid VAE decode size");
    branch = "decoder.";
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(h, input.data(), input.size_bytes());
    l0_.sync();
    gpu.transferred += input.size_bytes();
    Grid grid{w/8, height/8};
    conv("post_quant_conv", h, a, grid, 32, 32, 1);
    conv("conv_in", a, h, grid, 32, 512, 3);
    residual("mid.block_1", grid, 512, 512);
    attention(grid);
    residual("mid.block_2", grid, 512, 512);
    int channels = 512;
    for (int level = 3; level >= 0; --level) {
        const auto prefix = "up." + std::to_string(level) + ".";
        const int out = std::min(512, 128 << level);
        for (int i = 0; i < 3; ++i) {
            residual(prefix+"block."+std::to_string(i), grid, channels, out);
            channels = out;
        }
        if (level) {
            grid = {grid.w*2, grid.h*2};
            conv(prefix+"upsample.conv", h, a, grid, channels, channels, 3, 1);
            std::swap(h,a);
        }
    }
    norm("norm_out", h, a, grid, channels);
    conv("conv_out", a, b, grid, channels, 3, 3);
    std::vector<Word> rgb(w*height*3);
    L0Runtime::DmaUnwindGuard readback(l0_);
    l0_.d2h(rgb.data(), b, rgb.size()*2);
    l0_.sync();
    return rgb;
}

std::vector<uint16_t> Decoder::encode_rgb(std::span<const float> rgb, int w, int height) {
    IdeogramGeometry shape(w,height);
    if (w*height > capacity || rgb.size() != size_t(w)*height*3)
        throw std::invalid_argument("invalid VAE encode size");
    branch = "encoder.";
    std::vector<Word> input(rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i)
        input[i] = f32_to_bf16_rn(rgb[i]*2-1);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(a, input.data(), input.size()*2);
    l0_.sync();
    gpu.transferred += input.size()*2;
    Grid grid{w,height};
    conv("conv_in", a, h, grid, 3, 128, 3);
    int channels = 128;
    for (int level = 0; level < 4; ++level) {
        const auto prefix = "down." + std::to_string(level) + ".";
        const int out = std::min(512, 128 << level);
        for (int i = 0; i < 2; ++i) {
            residual(prefix+"block."+std::to_string(i), grid, channels, out);
            channels = out;
        }
        if (level < 3) {
            grid = {grid.w/2,grid.h/2};
            conv(prefix+"downsample.conv", h, a, grid, channels, channels, 3, -1);
            std::swap(h,a);
        }
    }
    residual("mid.block_1", grid, 512, 512);
    attention(grid);
    residual("mid.block_2", grid, 512, 512);
    norm("norm_out", h, a, grid, channels);
    conv("conv_out", a, h, grid, channels, 64, 3);
    conv("quant_conv", h, b, grid, 64, 64, 1);
    std::vector<Word> moments(grid.size()*64), mean(shape.latent_elements());
    L0Runtime::DmaUnwindGuard readback(l0_);
    l0_.d2h(moments.data(), b, moments.size()*2);
    l0_.sync();
    for (int i = 0; i < grid.size(); ++i)
        std::copy_n(moments.data()+i*64,32,mean.data()+i*32);
    return mean;
}
} // namespace xe2::imagegen
