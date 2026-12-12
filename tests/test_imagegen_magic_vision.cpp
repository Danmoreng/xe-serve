// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/magic_vision.hpp"
#include "host_util.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
using xe2::imagegen::Image;
using namespace xe2::imagegen::magic_detail;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class F>
void rejects(F fn, const char* message) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(message);
}

Image example(int h, int w) {
    Image im{h, w, std::vector<float>(h * w * 3)};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                im.rgb[(y * w + x) * 3 + c] = ((x * 29 + y * 13 + c * 61 + x * y % 37) % 256) / 255.f;
    return im;
}

void test_layout() {
    auto im = example(96, 64);
    const auto packed = patches(im);
    check(packed.width == 4 && packed.height == 6 && packed.data.size() == 24 * 1536, "patch grid");
    // Pinned Comfy 35415ae, torch CPU 2.15: magic_prompt_reference,
    // process_qwen2vl_images(patch_size=16, image_mean=image_std=[.5]*3)
    // on example(96,64), then contiguous BF16 little-endian bytes.
    auto digest = [](const Patches& p) {
        const std::span data(reinterpret_cast<const uint8_t*>(p.data.data()), p.data.size() * 2);
        return xe2::sha256_hex(xe2::sha256_bytes(data));
    };
    check(digest(packed) ==
          "54e6edb825e6d826778aec2fb537344e4b3089d3283b822d6fc572d54dff570f",
          "Comfy patch axes, temporal duplication or scaling");
    const auto small = patches(example(16, 32));
    check(small.width == 6 && small.height == 4, "Qwen minimum pixel count");
    const auto irregular = patches(example(151, 199));
    check(irregular.width == 12 && irregular.height == 10, "Qwen smart resize");
    check(irregular.source_width == 199 && irregular.source_height == 151,
          "reference dimensions were replaced by the patch grid");
    check(digest(irregular) ==
          "a89e5ed74960541224eb2a1aaee2ad61a8818189d888daf39c58780367b15b5c",
          "Comfy RGB bilinear interpolation rounding");
    const auto halfway = patches(example(80, 112));
    check(halfway.width == 8 && halfway.height == 4, "nearest even grid");
    im.rgb.back() = NAN;
    rejects([&] { patches(im); }, "nonfinite image");
    im.rgb.pop_back();
    rejects([&] { patches(im); }, "truncated image");
    rejects([] { patches({}); }, "empty image");
}

void test_thumbnail() {
    Image image{4096, 160, std::vector<float>(4096 * 160 * 3, 64 / 255.f)};
#ifdef XE_IMAGEGEN_JPEG
    const auto tall = patches(image);
    const auto expected = xe2::f32_to_bf16_rn(2.f * (64 / 255.f) - 1.f);
    check(tall.width == 2 && tall.height == 64 &&
          std::all_of(tall.data.begin(), tall.data.end(), [&](uint16_t v) { return v == expected; }),
          "portrait reduction + JPEG 90 round trip");
    const auto wide = patches(example(67, 1031));
    check(wide.height == 4 && wide.width == 64, "landscape thumbnail dimensions");
    check(wide.source_width == 1031 && wide.source_height == 67,
          "reference dimensions were replaced by the thumbnail");
#else
    rejects([&] { patches(image); }, "oversized reference accepted without JPEG support");
#endif
}

void test_context() {
    check(context_capacity(544, 32) == 576, "small prompt allocation");
    check(context_capacity(544, 32768) == 32768, "large ceiling must allow early EOS");
    check(context_capacity(32767, 2048) == 32768, "last context slot");
    check(emit_token(12, 32767), "last content token");
    check(!emit_token(151643, 32768) && !emit_token(151645, 32768), "EOS after last content token");
    rejects([] { emit_token(12, 32768); }, "silently truncated context overflow");
    rejects([] { context_capacity(32768, 1); }, "full context accepted");
    rejects([] { context_capacity(51200, 2048); }, "excessive merged patch count accepted");
}

void test_adapter() {
    // MLP widths include a non-32-aligned K. Check the transposed
    // orientation required by vis_gemm_bf16_bias, including its tail.
    constexpr int width = 4304;
    std::vector<uint16_t> a(128 * width);
    a[1] = 0x3f80;
    a[11 * width + 3] = 0xbf80;
    a.back() = 0x4000;
    const auto at = transpose_adapter(a, width, 32);
    check(at[128] == 0x3e80 && at[3 * 128 + 11] == 0xbe80 && at.back() == 0x3f00,
          "LoRA rank, alpha or orientation");
    rejects([&] { transpose_adapter(a, width, 128); }, "unexpected alpha");
    rejects([&] { transpose_adapter({}, width, 32); }, "malformed adapter");
    a[0] = 0x7f80;
    rejects([&] { transpose_adapter(a, width, 32); }, "nonfinite adapter");
}
} // namespace

int main() {
    try {
        test_layout();
        test_thumbnail();
        test_context();
        test_adapter();
        std::puts("PASS Magic Prompt Qwen3-VL preprocessing and LoRA layout");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL Magic Prompt vision: %s\n", e.what());
        return 1;
    }
}
