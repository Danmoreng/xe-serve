// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "device.hpp"
#include "plan.hpp"
#include <cstdlib>

namespace xe2::imagegen {

Device::Device(int n, const std::string& dir) : rows(n) {
    if (l0_.allow_kernel_spills_ || (l0_.arch_tag_ != "bmg_g21" && l0_.arch_tag_ != "bmg_g31"))
        throw std::runtime_error("need a Battlemage device with the spill gate enabled");
    auto ops = l0_.load_module(dir, "qwen4_ops");
    image = l0_.load_module(dir, "ideogram46");
    mm = l0_.get_kernel(ops, "qwen4_bf16_gemm_xmx_fast");
    norm = l0_.get_kernel(image, "id46_norm");
    if (l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_NO_FUSED_NORM"))
        norm_bridge = l0_.get_kernel(image, "id46_norm_bridge");
    block_rope = l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_NO_BLOCK_ROPE");
    rotate = block_rope ? l0_.get_kernel(image, "id46_qk_rope_block")
                        : l0_.get_kernel(image, "id46_qk_rope");
    attention = l0_.get_kernel(image, "id46_attention");
    swiglu = l0_.get_kernel(image, "id46_swiglu");

    wide = l0_.get_kernel(ops, "qwen4_bf16_gemm_xmx_v2");
    const auto* disable = std::getenv("XE_NO_BF16_V2");
    use_wide = !disable || std::atoi(disable) == 0;
    encoder_panels = l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_NO_ENC_PANEL");
    packed = use_wide && l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_ROW_MAJOR");
    if (packed) {
        packed_gemm = l0_.get_kernel(image, "id46_packed_gemm");
        packed_tall = l0_.get_kernel(image, "id46_packed_tall");
        if (!std::getenv("XE_IMAGEGEN_NO_FUSED_FFN"))
            packed_swiglu = l0_.get_kernel(image, "id46_packed_swiglu");
    }
    if (l0_.arch_tag_ == "bmg_g31" && !std::getenv("XE_IMAGEGEN_NO_SLM"))
        shared_attention = l0_.get_kernel(image, "id46_attention_slm");
    n = std::max(n, image_rows); // minimum staging and tiled feed-forward workspace
    a = static_cast<uint16_t*>(l0_.alloc_device(2ULL*n*hidden));
    h = static_cast<uint16_t*>(l0_.alloc_device(2ULL*n*hidden));
    qkv = static_cast<uint16_t*>(l0_.alloc_device(6ULL*n*hidden));
}

// Enqueue once on the same in-order stream as the consumers. Generate on
// device to preserve the original exp, division and BF16 rounding.
const uint16_t* Device::silu_table() {
    if (!silu_values) {
        auto init = l0_.get_kernel(image, "id46_gu_table");
        auto* table = static_cast<uint16_t*>(l0_.alloc_device(silu_table_bytes));
        l0_.launch(init, 256, 1, 1, 256, 1, 1, table);
        silu_values = table;
    }
    return silu_values;
}

void* Device::upload(const SafetensorsStore& store, const TensorView& t, void* dest) {
    if (!dest) dest = l0_.alloc_device(t.nbytes);
    stream.upload(store, t, dest);
    transferred += t.nbytes;
    return dest;
}

void Device::block(const Weights& dev, void* x, void* modulation, void* rope,
                   bool precomputed, const Weights* next) {
    constexpr int d = hidden, m = ffn;
    const int n = rows;
    auto gemm = [&](const void* input, const char* weight, void* output, int rows, int cols, int k) {
        if (packed) {
            static_assert(d%512 == 0 && m%512 == 0);
            const bool tall = rows >= 4096 && cols == hidden;
            const int tile = tall ? 256 : 128;
            l0_.launch(tall ? packed_tall : packed_gemm, cols/(tall ? 256 : 512),
                       (rows+tile-1)/tile, 1, 512, 1, 1, input, dev.at(weight), output, rows, cols, k);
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
    // A previous FFN can leave the next input in a, or in the INT8
    // scratch when norm_quant is active. Each prediction starts fresh.
    const auto* mod = static_cast<const uint16_t*>(modulation);
    if (!norm_bridge || !precomputed) rms(x, "attention_norm1.weight", a, x, 0, n);
    // The row quantizer is shared by QKV, attention output and gate/up.
    // The down projection spans 48 H256 panels instead of 18.
    auto quantize = [&](const uint16_t* input, bool down) {
        static_assert(d == 18*256 && m == 48*256);
        l0_.launch(down ? down_quant : qkv_quant, n, 1, 1, down ? 384 : 288, 1, 1,
                   input, activation_codes, activation_scales);
    };
    auto project_i8 = [&](const char* key, uint16_t* output, int cols, int k) {
        // On long rows the 12,288-wide down projection amortizes its
        // weight reads over twice as many positions per workgroup.
        const int rows = k == ffn && n >= 4096 ? 256 : 128;
        l0_.launch(qkv_prefill, cols/256, (n+rows-1)/rows, 1, 2*rows, 1, 1, activation_codes, activation_scales,
                   dev.at(key), dev.at(std::string(key)+"_scale"), output, n, cols, k);
    };
    if (qkv_prefill) {
        if (!norm_quant || !precomputed) quantize(a, false);
        project_i8("attention.qkv.weight", qkv, 3*d, d);
    } else {
        gemm(a, "attention.qkv.weight", qkv, n, 3*d, d);
    }
    l0_.launch(rotate, block_rope ? n*36 : n, block_rope ? 1 : 18, block_rope ? 1 : 2, 16, 1, 1, qkv,
               dev.at("attention.norm_q.weight"), dev.at("attention.norm_k.weight"), rope);
    constexpr int attn_sg = 16, queries = attn_sg * 8;
    if (use_shared_attention(n))
        l0_.launch(speed_attention ? speed_attention : shared_attention,
                   (n+queries-1)/queries, 18, 1, attn_sg*16, 1, 1, qkv, a, n);
    else
        l0_.launch(attention, (n+queries-1)/queries, 18, 1, attn_sg*16, 1, 1, qkv, a, n);
    if (gu_w8) {
        quantize(a, false);
        project_i8("attention.o.weight", qkv, d, d);
    } else {
        gemm(a, "attention.o.weight", qkv, n, d, d);
    }
    if (norm_quant)
        l0_.launch(norm_quant, n, 1, 1, 288, 1, 1, qkv, dev.at("attention_norm2.weight"),
                   mod+d, x, h, dev.at("ffn_norm1.weight"), activation_codes, activation_scales);
    else if (norm_bridge)
        l0_.launch(norm_bridge, n, 1, 1, 256, 1, 1, qkv, dev.at("attention_norm2.weight"),
                   mod+d, x, h, dev.at("ffn_norm1.weight"), a, int(prepared_mods));
    else {
        rms(qkv, "attention_norm2.weight", h, x, 1, n);
        rms(h, "ffn_norm1.weight", a, h, 2, n);
    }
    auto finish = [&](const uint16_t* down, int offset, int count) {
        // mod + 4*d starts the next block's scale. Never read past the final gate.
        // This tile of a has been consumed and may alias down.
        if (norm_quant && next)
            l0_.launch(norm_quant, count, 1, 1, 288, 1, 1, down, dev.at("ffn_norm2.weight"),
                       mod+3*d, h, h, next->at("attention_norm1.weight"), activation_codes, activation_scales);
        else if (norm_bridge && next)
            l0_.launch(norm_bridge, count, 1, 1, 256, 1, 1, down, dev.at("ffn_norm2.weight"),
                       mod+3*d, h + offset*d, h + offset*d, next->at("attention_norm1.weight"),
                       a + offset*d, int(prepared_mods));
        else
            rms(down, "ffn_norm2.weight", h + offset*d, h + offset*d, 3, count);
    };

    // The fused projection writes one FFN activation matrix in the QKV
    // arena. Once all input rows have been consumed, a can hold the down
    // projection and then the next attention input, with no extra workspace.
    if (gu_w8 || packed_swiglu) {
        static_assert(m <= 3*d);
        if (gu_w8) {
            if (!norm_quant) quantize(a, false);
            l0_.launch(gu_w8, m/128, (n+127)/128, 1, 256, 1, 1, activation_codes, activation_scales,
                       dev.at("feed_forward.w1.weight"), dev.at("feed_forward.w1.weight_scale"),
                       dev.at("feed_forward.w3.weight"), dev.at("feed_forward.w3.weight_scale"), qkv, n, m, d, silu_table());
            quantize(qkv, true);
            project_i8("feed_forward.w2.weight", a, d, m);
        } else {
            l0_.launch(packed_swiglu, m/256, (n+127)/128, 1, 512, 1, 1, a,
                       dev.at("feed_forward.w1.weight"), dev.at("feed_forward.w3.weight"), qkv, n, m, d, silu_table());
            gemm(qkv, "feed_forward.w2.weight", a, n, d, m);
        }
        finish(a, 0, n);
        return;
    }
    // Separate projections need two matrices. Balance up to two tiles,
    // reusing up for down as soon as SwiGLU finishes.
    constexpr int min_capacity = image_rows * 3 * hidden / (2 * ffn);
    static_assert(hidden <= ffn && min_capacity % 128 == 0);
    const int tile = n <= min_capacity ? min_capacity : ((n+255)/256)*128;
    if (tile * 2 * m > std::max(n,image_rows) * 3 * d)
        throw std::logic_error("FFN exceeds the QKV arena");
    auto* gate = qkv;
    auto* up = gate + tile*m;
    for (int offset = 0; offset < n; offset += tile) {
        const int count = std::min(tile, n-offset);
        gemm(a + offset*d, "feed_forward.w1.weight", gate, count, m, d);
        gemm(a + offset*d, "feed_forward.w3.weight", up, count, m, d);
        l0_.launch(swiglu, count*m/256, 1, 1, 256, 1, 1, gate, up);
        gemm(gate, "feed_forward.w2.weight", up, count, d, m);
        finish(up, offset, count);
    }
}

} // namespace xe2::imagegen
