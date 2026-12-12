// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "device.hpp"
#include <cstdlib>

namespace xe2::imagegen {

Device::Device(int n, const std::string& dir) : rows(n) {
    if (l0_.allow_kernel_spills_ || (l0_.arch_tag_ != "bmg_g21" && l0_.arch_tag_ != "bmg_g31"))
        throw std::runtime_error("need a Battlemage device with the spill gate enabled");
    auto ops = l0_.load_module(dir, "qwen4_ops");
    image = l0_.load_module(dir, "ideogram46");
    mm = l0_.get_kernel(ops, "qwen4_bf16_gemm_xmx_fast");
    norm = l0_.get_kernel(image, "id46_norm");
    rotate = l0_.get_kernel(image, "id46_qk_rope");
    attention = l0_.get_kernel(image, "id46_attention");
    swiglu = l0_.get_kernel(image, "id46_swiglu");

    wide = l0_.get_kernel(ops, "qwen4_bf16_gemm_xmx_v2");
    const auto* disable = std::getenv("XE_NO_BF16_V2");
    use_wide = !disable || std::atoi(disable) == 0;
    packed = use_wide && l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_ROW_MAJOR");
    if (packed) packed_gemm = l0_.get_kernel(image, "id46_packed_gemm");
    if (l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_NO_SLM"))
        shared_attention = l0_.get_kernel(image, "id46_attention_slm");
    n = std::max(n, image_rows); // minimum staging and tiled feed-forward workspace
    a = static_cast<uint16_t*>(l0_.alloc_device(2ULL*n*hidden));
    h = static_cast<uint16_t*>(l0_.alloc_device(2ULL*n*hidden));
    qkv = static_cast<uint16_t*>(l0_.alloc_device(6ULL*n*hidden));
}

void* Device::upload(const SafetensorsStore& store, const TensorView& t, void* dest) {
    if (!dest) dest = l0_.alloc_device(t.nbytes);
    stream.upload(store, t, dest);
    transferred += t.nbytes;
    return dest;
}

void Device::block(const Weights& dev, void* x, void* modulation, void* rope) {
    constexpr int d = hidden, m = ffn;
    const int n = rows;
    // QKV is idle during FFN. After SwiGLU, up is dead and down fits
    // in the same space. At most two balanced tiles, each 128-row aligned.
    constexpr int min_capacity = image_rows * 3 * hidden / (2 * ffn);
    static_assert(hidden <= ffn && min_capacity % 128 == 0);
    const int tile = n <= min_capacity ? min_capacity : ((n+255)/256)*128;
    if (tile * 2 * m > std::max(n,image_rows) * 3 * d)
        throw std::logic_error("FFN exceeds the QKV arena");
    auto* gate = qkv;
    auto* up = gate + tile*m;
    auto* down = up;
    auto gemm = [&](const void* input, const char* weight, void* output, int rows, int cols, int k) {
        if (packed) {
            static_assert(d%512 == 0 && m%512 == 0);
            l0_.launch(packed_gemm, cols/512, (rows+127)/128, 1, 512, 1, 1,
                       input, dev.at(weight), output, rows, cols, k);
        } else if (use_wide && rows >= 128) {
            // B70 sweep at 4125 rows selected 16 subgroups across channels.
            constexpr int mm_sg = 32, mm_nsg = 16, tm = 128, tn = 512;
            l0_.launch(wide, (cols+tn-1)/tn, (rows+tm-1)/tm, 1, mm_sg*16, 1, 1,
                       input, dev.at(weight), output, rows, cols, k, mm_nsg);
        } else
            l0_.launch(mm, cols/64, (rows+63)/64, 1, 128, 1, 1, input, dev.at(weight), output, rows, cols, k);
    };
    auto rms = [&](const void* input, const char* weight, void* output, const void* residual, int mode, int rows) {
        l0_.launch(norm, rows, 1, 1, 256, 1, 1,
                   input, dev.at(weight), modulation, residual, output, mode + (prepared_mods ? 4 : 0));
    };
    rms(x, "attention_norm1.weight", a, x, 0, n);
    gemm(a, "attention.qkv.weight", qkv, n, 3*d, d);
    l0_.launch(rotate, n, 18, 2, 16, 1, 1, qkv,
               dev.at("attention.norm_q.weight"), dev.at("attention.norm_k.weight"), rope);
    constexpr int attn_sg = 16, queries = attn_sg * 8;
    if (use_shared_attention(n))
        l0_.launch(shared_attention, (n+queries-1)/queries, 18, 1, attn_sg*16, 1, 1, qkv, a, n);
    else
        l0_.launch(attention, (n+queries-1)/queries, 18, 1, attn_sg*16, 1, 1, qkv, a, n);
    gemm(a, "attention.o.weight", qkv, n, d, d);
    rms(qkv, "attention_norm2.weight", h, x, 1, n);
    rms(h, "ffn_norm1.weight", a, h, 2, n);
    for (int offset = 0; offset < n; offset += tile) {
        const int count = std::min(tile, n-offset);
        gemm(a + offset*d, "feed_forward.w1.weight", gate, count, m, d);
        gemm(a + offset*d, "feed_forward.w3.weight", up, count, m, d);
        l0_.launch(swiglu, count*m/256, 1, 1, 256, 1, 1, gate, up);
        gemm(gate, "feed_forward.w2.weight", down, count, d, m);
        rms(down, "ffn_norm2.weight", h + offset*d, h + offset*d, 3, count);
    }
}

} // namespace xe2::imagegen
