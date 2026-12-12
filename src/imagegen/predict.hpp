// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include "condition.hpp"
#include "packed_cache.hpp"

namespace xe2::imagegen {

struct Resident {
    std::array<Weights, layers> blocks;
    void *in_w, *in_b, *image_role, *ref_role, *out_w, *out_b;
    double conversion_error = 0;

    Resident(Device& gpu, const SafetensorsStore& source, const BlockFixture* fixture,
             PackedCache* cache = nullptr) {
        auto& l0_ = gpu.l0_;
        auto convert = l0_.get_kernel(gpu.image, "id46_convrot");
        auto pack = gpu.qkv_prefill ? l0_.get_kernel(gpu.image, "id46_qkv_pack") : nullptr;
        // The largest matrix is fused QKV. Reuse staging across layers.
        constexpr size_t codes_size = size_t(3)*hidden*hidden, scales_size = size_t(3)*hidden*sizeof(float);
        auto* codes = l0_.alloc_device(codes_size);
        auto* scales = l0_.alloc_device(scales_size);
        for (int i = 0; i < layers; ++i) {
            const std::string prefix = "layers." + std::to_string(i) + ".";
            for (const auto& [key, shape] : block_weights()) {
                const auto name = prefix + key;
                if (shape.size() == 1) {
                    blocks[i][key] = gpu.upload(source, tensor(source, name, "BF16", shape));
                    continue;
                }
                const int n = int(shape[0]), k = int(shape[1]);
                const auto& w = tensor(source, name, "I8", shape);
                const auto& s = tensor(source, name+"_scale", "F32", {n,1});
                const auto& meta = tensor(source, name.substr(0, name.size()-6)+"comfy_quant", "U8", {72});
                auto format = ConvRot::parse({reinterpret_cast<const char*>(meta.data), meta.nbytes});
                check(format.group_size() == 256 && k % 256 == 0 && w.nbytes <= codes_size &&
                      s.nbytes <= scales_size, "unsupported matrix layout");
                for (auto v : view<float>(s))
                    check(v > 0 && std::isfinite(v), "invalid ConvRot scale");
                if (pack && (gpu.gu_w8 || key == "attention.qkv.weight")) {
                    // Preserve the original H256 codes and per-output scales.
                    auto* packed = l0_.alloc_device(w.nbytes);
                    blocks[i][key] = packed;
                    blocks[i][key+"_scale"] = gpu.upload(source, s);
                    if (cache) {
                        // get() unmaps the preceding entry. Drain DMA while
                        // this mapping is still live, including error paths.
                        const auto bytes = cache->get(name,n,k,{w.data,w.nbytes});
                        L0Runtime::DmaUnwindGuard guard(l0_);
                        l0_.h2d(packed,bytes.data(),bytes.size());
                        l0_.sync();
                        gpu.transferred += bytes.size();
                    } else {
                        gpu.upload(source, w, codes);
                        l0_.launch(pack, k/256, n, 1, 64, 1, 1, codes, packed, k);
                    }
                    continue;
                }
                auto* out = l0_.alloc_device(2*w.nbytes);
                blocks[i][key] = out;
                gpu.upload(source, w, codes);
                gpu.upload(source, s, scales);
                const int group = gpu.packed ? 16 : 1;
                l0_.launch(convert, k/256, n/group, 1, group*16, 1, 1, codes, scales, out, k);
                if (i == 0 && fixture) {
                    // Inspect a complete row sample against the independently
                    // dequantized reference. Detect wrong basis or scaling early.
                    std::vector<uint16_t> first(16*k);
                    L0Runtime::DmaUnwindGuard guard(l0_);
                    if (gpu.packed) {
                        std::vector<uint16_t> panel(32*k);
                        L0Runtime::DmaUnwindGuard read_guard(l0_);
                        l0_.d2h(panel.data(), out, panel.size()*2);
                        l0_.sync();
                        for (int r = 0; r < 16; ++r)
                            for (int c = 0; c < k; ++c) first[r*k+c] = panel[packed_offset(r,c,k)];
                    } else {
                        l0_.d2h(first.data(), out, first.size()*2);
                        l0_.sync();
                    }
                    auto target = view<uint16_t>(fixture->store.get(key)).first(first.size());
                    conversion_error = std::max(conversion_error, compare(first,target).relative_l2);
                }
            }
        }
        check(conversion_error < 0.01, "mismatched ConvRot import vs captured weights");
        l0_.sync();
        l0_.free_device(codes, codes_size);
        l0_.free_device(scales, scales_size);
        auto load = [&](const char* key, Shape dims) {
            return gpu.upload(source, tensor(source, key, "BF16", dims));
        };
        in_w = load("input_proj.weight", {hidden,128});
        in_b = load("input_proj.bias", {hidden});
        image_role = load("embed_image_indicator.weight", {2,hidden});
        ref_role = load("reference_latent_indicator.weight", {2,hidden});
        out_w = load("final_layer.linear.weight", {128,hidden});
        out_b = load("final_layer.linear.bias", {128});
    }
};

// One raw velocity prediction. Conditioning precedes the output grid.
// Each evaluation starts with a fresh copy since joint attention updates it.
struct Predict {
    Device& gpu;
    const Resident& weights;
    ze_kernel_handle_t embed, finish, velocity, euler;
    Predict(Device& device, const Resident& w) : gpu(device), weights(w) {
        auto& l0_ = gpu.l0_;
        embed = l0_.get_kernel(gpu.image, "id46_embed");
        finish = l0_.get_kernel(gpu.image, "id46_final_norm");
        velocity = l0_.get_kernel(gpu.image, "id46_velocity");
        euler = l0_.get_kernel(gpu.image, "id46_euler");
    }
    void run(const Condition& cond, int i, int prefix, int patches, void* rope, void* latent, void* v) {
        auto& l0_ = gpu.l0_;
        gpu.rows = prefix + patches;
        l0_.d2d(gpu.h, cond.caption, prefix*hidden*2);
        l0_.launch(embed, 72,(patches+31)/32,1, 64,1,1, latent, weights.in_w, weights.in_b,
                   weights.image_role, weights.ref_role, gpu.h, prefix, patches);
        for (int j = 0; j < layers; ++j)
            gpu.block(weights.blocks[j], gpu.h, cond.mods+(i*layers+j)*4*hidden, rope,
                      j != 0, j+1 < layers ? &weights.blocks[j+1] : nullptr);
        l0_.launch(finish, patches,1,1, 256,1,1, gpu.h, cond.last+i*hidden, gpu.a, prefix);
        l0_.launch(velocity, 2,(patches+31)/32,1, 64,1,1, gpu.a, weights.out_w, weights.out_b, v, patches);
    }
    void advance(int count, void* latent, void* v, float sigma, float next) {
        auto& l0_ = gpu.l0_;
        l0_.launch(euler, (count+255)/256,1,1, 256,1,1, latent,v,sigma,next,count);
    }
};
} // namespace xe2::imagegen
