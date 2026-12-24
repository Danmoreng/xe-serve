// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "muse_glimmer_vision.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <unistd.h>

using namespace xe2;

namespace {

static bool near_f(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

static void test_public_types_and_fnv1a() {
    MuseGlimmerImageInput img;
    assert(img.grid_h == 0 && img.grid_w == 0 && img.num_tokens == 0 && img.content_hash == 0);
    assert(img.embeds_bf16.empty());

    MuseGlimmerVisionContext ctx;
    assert(!ctx.active());
    ctx.spans.push_back({10, 4, nullptr});
    assert(ctx.active());

    const uint8_t a[4] = {1, 2, 3, 4};
    const uint8_t b[4] = {1, 2, 3, 5};
    const uint64_t ha = muse_vision::fnv1a64(a, 4);
    const uint64_t ha2 = muse_vision::fnv1a64(a, 4);
    const uint64_t hb = muse_vision::fnv1a64(b, 4);
    assert(ha == ha2);
    assert(ha != hb);
    assert(ha != 0);

    // BF16 round-trip sanity
    for (float v : {0.0f, 1.0f, -1.0f, 0.5f, -0.25f, 3.1415926f}) {
        const uint16_t bf = muse_vision::f32_to_bf16(v);
        const float rt = muse_vision::bf16_to_f32(bf);
        assert(std::fabs(rt - v) <= std::max(1e-6f, std::fabs(v) * 0.01f));
    }
    std::printf("[PASS] public types, FNV-1a, and BF16 conversion\n");
}

static void test_smart_resize() {
    // Exact multiples within token budget stay unchanged
    assert((muse_vision::smart_resize(28, 28) == std::pair<int, int>{28, 28}));
    assert((muse_vision::smart_resize(448, 448) == std::pair<int, int>{448, 448}));
    assert((muse_vision::smart_resize(448, 896) == std::pair<int, int>{448, 896}));
    assert((muse_vision::smart_resize(1792, 1792) == std::pair<int, int>{1792, 1792}));

    // Tiny images clamp up to at least factor x factor
    assert((muse_vision::smart_resize(1, 1) == std::pair<int, int>{28, 28}));
    assert((muse_vision::smart_resize(10, 14) == std::pair<int, int>{28, 28}));
    assert((muse_vision::smart_resize(14, 56) == std::pair<int, int>{28, 56}));

    // Oversized square image capped at max_tokens = 4096 (64x64 * 28 = 1792x1792)
    assert((muse_vision::smart_resize(4096, 4096, 28, 4096) == std::pair<int, int>{1792, 1792}));
    // Small max_tokens cap
    assert((muse_vision::smart_resize(2000, 2000, 28, 16) == std::pair<int, int>{112, 112}));

    // Cross-check diverse aspect ratios & resolutions against independent oracle
    const std::vector<std::pair<int, int>> cases = {
        {1080, 1920}, {1920, 1080}, {480, 640}, {333, 1000}, {2000, 3000},
        {3000, 2000}, {6000, 8000}, {100, 5000}, {5000, 100}, {720, 1280},
        {512, 512},   {768, 1024},  {1024, 768}, {300, 400},  {2560, 1440},
    };
    for (const auto& [h, w] : cases) {
        const auto [th, tw] = muse_vision::smart_resize(h, w, 28, 4096);
        assert(th >= 28 && tw >= 28);
        assert(th % 28 == 0 && tw % 28 == 0);
        const int ph = th / 28;
        const int pw = tw / 28;
        assert(static_cast<int64_t>(ph) * pw <= 4096);
        // Check grid_h/grid_w and merged token count
        const int grid_h = th / 14;
        const int grid_w = tw / 14;
        assert(grid_h % 2 == 0 && grid_w % 2 == 0);
        assert((grid_h / 2) * (grid_w / 2) == ph * pw);
    }

    // Specific known aspect-ratio checks matching HF smart_resize
    // 1080x1920: ideal_h = 38.571, ideal_w = 68.571 -> 38*68=2584, 39*69=2691 (<=4096)
    // 38/68 = 0.5588, 38/69 = 0.5507, 39/68 = 0.5735, 39/69 = 0.5652; 1080/1920 = 0.5625 -> 39/69 closest (err 0.0027)
    assert((muse_vision::smart_resize(1080, 1920, 28, 4096) == std::pair<int, int>{39 * 28, 69 * 28}));
    assert((muse_vision::smart_resize(1920, 1080, 28, 4096) == std::pair<int, int>{69 * 28, 39 * 28}));

    // Fail-closed on invalid inputs
    bool threw = false;
    try { (void)muse_vision::smart_resize(0, 100); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)muse_vision::smart_resize(100, -5); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    std::printf("[PASS] smart_resize (exact, aspect-ratio, token cap, fail-closed)\n");
}

static void test_resize_rgb_lanczos3() {
    // 1. Identity resize
    {
        std::vector<uint8_t> src(28 * 28 * 3);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i % 256);
        std::vector<float> dst;
        muse_vision::resize_rgb_lanczos3(src.data(), 28, 28, 28, 28, dst);
        assert(dst.size() == src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            assert(near_f(dst[i], static_cast<float>(src[i]) / 255.0f, 1e-6f));
        }
    }

    // 2. Constant color partition-of-unity across downsample, upsample, and non-square
    for (const auto& cfg : std::vector<std::pair<std::pair<int, int>, std::pair<int, int>>>{
             {{64, 48}, {28, 28}},
             {{16, 16}, {56, 56}},
             {{100, 50}, {28, 56}},
             {{33, 77}, {56, 28}},
         }) {
        const int sw = cfg.first.first, sh = cfg.first.second;
        const int dw = cfg.second.first, dh = cfg.second.second;
        std::vector<uint8_t> src(static_cast<size_t>(sw) * sh * 3u);
        for (int i = 0; i < sw * sh; ++i) {
            src[i * 3 + 0] = 51;
            src[i * 3 + 1] = 153;
            src[i * 3 + 2] = 204;
        }
        std::vector<float> dst;
        muse_vision::resize_rgb_lanczos3(src.data(), sw, sh, dw, dh, dst);
        assert(dst.size() == static_cast<size_t>(dw) * dh * 3u);
        for (int i = 0; i < dw * dh; ++i) {
            assert(near_f(dst[i * 3 + 0], 51.0f / 255.0f, 1e-5f));
            assert(near_f(dst[i * 3 + 1], 153.0f / 255.0f, 1e-5f));
            assert(near_f(dst[i * 3 + 2], 204.0f / 255.0f, 1e-5f));
        }
    }

    // 3. Sharp step edge stays clamped within [0, 1] (no Lanczos ringing outside bounds)
    {
        const int sw = 64, sh = 64;
        std::vector<uint8_t> src(sw * sh * 3, 0);
        for (int y = 0; y < sh; ++y) {
            for (int x = sw / 2; x < sw; ++x) {
                src[(y * sw + x) * 3 + 0] = 255;
                src[(y * sw + x) * 3 + 1] = 255;
                src[(y * sw + x) * 3 + 2] = 255;
            }
        }
        std::vector<float> dst;
        muse_vision::resize_rgb_lanczos3(src.data(), sw, sh, 28, 28, dst);
        for (float v : dst) {
            assert(std::isfinite(v) && v >= 0.0f && v <= 1.0f);
        }
        // Left side near 0, right side near 1
        assert(dst[0] < 0.05f);
        assert(dst[(14 * 28 + 27) * 3] > 0.95f);
    }

    // 4. Horizontal ramp monotonicity
    {
        const int sw = 128, sh = 32;
        std::vector<uint8_t> src(sw * sh * 3);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const uint8_t v = static_cast<uint8_t>((x * 255) / (sw - 1));
                src[(y * sw + x) * 3 + 0] = v;
                src[(y * sw + x) * 3 + 1] = v;
                src[(y * sw + x) * 3 + 2] = v;
            }
        }
        std::vector<float> dst;
        muse_vision::resize_rgb_lanczos3(src.data(), sw, sh, 28, 28, dst);
        for (int x = 1; x < 28; ++x) {
            assert(dst[(14 * 28 + x) * 3] >= dst[(14 * 28 + x - 1) * 3] - 1e-4f);
        }
    }

    std::printf("[PASS] resize_rgb_lanczos3 (identity, constant, edge clamping, ramp)\n");
}

static void test_patchify_rgb_bf16() {
    const int target_h = 28; // grid_h = 2
    const int target_w = 42; // grid_w = 3
    const int ps = 14;
    const int tp = 2;
    const int pad_k = 1216;
    const int raw_k = tp * 3 * ps * ps; // 1176
    const int frame_k = 3 * ps * ps;    // 588

    std::vector<float> rgb(static_cast<size_t>(target_h) * target_w * 3u);
    for (int y = 0; y < target_h; ++y) {
        for (int x = 0; x < target_w; ++x) {
            const size_t base = (static_cast<size_t>(y) * target_w + x) * 3u;
            rgb[base + 0] = static_cast<float>(y) / static_cast<float>(target_h);
            rgb[base + 1] = static_cast<float>(x) / static_cast<float>(target_w);
            rgb[base + 2] = static_cast<float>((y + x) % 17) / 16.0f;
        }
    }

    std::vector<uint16_t> patches;
    muse_vision::patchify_rgb_bf16(rgb.data(), target_h, target_w, ps, tp, pad_k, patches);
    const int n_patches = (target_h / ps) * (target_w / ps);
    assert(n_patches == 6);
    assert(patches.size() == static_cast<size_t>(n_patches) * pad_k);

    for (int gh = 0; gh < target_h / ps; ++gh) {
        for (int gw = 0; gw < target_w / ps; ++gw) {
            const int p = gh * (target_w / ps) + gw;
            const uint16_t* row = patches.data() + static_cast<size_t>(p) * pad_k;
            // Verify temporal slice 0 matches exact normalized [C][py][px]
            for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < ps; ++py) {
                    for (int px = 0; px < ps; ++px) {
                        const int sy = gh * ps + py;
                        const int sx = gw * ps + px;
                        const float v = rgb[(static_cast<size_t>(sy) * target_w + sx) * 3u + c];
                        const uint16_t exp_bf = muse_vision::f32_to_bf16((v - 0.5f) * 2.0f);
                        const int idx = (c * ps + py) * ps + px;
                        assert(row[idx] == exp_bf);
                        // Temporal slice 1 is identical to slice 0
                        assert(row[frame_k + idx] == exp_bf);
                    }
                }
            }
            // Padding [1176..1215] must be exact zero
            for (int k = raw_k; k < pad_k; ++k) {
                assert(row[k] == 0u);
            }
        }
    }

    // Fail-closed on non-divisible dims
    bool threw = false;
    try { muse_vision::patchify_rgb_bf16(rgb.data(), 27, 42, 14, 2, 1216, patches); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    std::printf("[PASS] patchify_rgb_bf16 (layout, temporal copy, normalization, zero-padding)\n");
}

static void test_bilinear_pos_weights() {
    std::vector<int32_t> idx4;
    std::vector<float> w4;

    // 1. Exact identity for 32x32 with side=32
    muse_vision::build_bilinear_pos_weights(32, 32, 32, idx4, w4);
    assert(idx4.size() == 32u * 32u * 4u);
    assert(w4.size() == 32u * 32u * 4u);
    for (int p = 0; p < 1024; ++p) {
        assert(idx4[p * 4 + 0] == p);
        assert(near_f(w4[p * 4 + 0], 1.0f, 1e-6f));
        assert(near_f(w4[p * 4 + 1], 0.0f, 1e-6f));
        assert(near_f(w4[p * 4 + 2], 0.0f, 1e-6f));
        assert(near_f(w4[p * 4 + 3], 0.0f, 1e-6f));
    }

    // 2. Upsample 64x64 from side=32 with padding="zeros": corner (0,0) has h_src=w_src=-0.25 -> sum = 0.75*0.75 = 0.5625
    muse_vision::build_bilinear_pos_weights(64, 64, 32, idx4, w4);
    assert(idx4.size() == 64u * 64u * 4u);
    {
        const float sum0 = w4[0] + w4[1] + w4[2] + w4[3];
        assert(near_f(sum0, 0.5625f, 1e-6f));
        assert(idx4[3] == 0 && near_f(w4[3], 0.5625f, 1e-6f));
        assert(near_f(w4[0], 0.0f) && near_f(w4[1], 0.0f) && near_f(w4[2], 0.0f));
    }
    // Interior point (r=10, c=10) sums to 1.0
    {
        const int p = 10 * 64 + 10;
        const float s = w4[p * 4 + 0] + w4[p * 4 + 1] + w4[p * 4 + 2] + w4[p * 4 + 3];
        assert(near_f(s, 1.0f, 1e-6f));
    }

    // 3. Downsample 16x16 from side=32: every patch lands at half-integer -> all 4 weights == 0.25
    muse_vision::build_bilinear_pos_weights(16, 16, 32, idx4, w4);
    for (int p = 0; p < 256; ++p) {
        for (int t = 0; t < 4; ++t) {
            assert(idx4[p * 4 + t] >= 0 && idx4[p * 4 + t] < 1024);
            assert(near_f(w4[p * 4 + t], 0.25f, 1e-6f));
        }
    }

    // 4. Non-square 20x30 matches HF grid_thw[:, [0, 2, 1]] (eff_h=30, eff_w=20)
    muse_vision::build_bilinear_pos_weights(20, 30, 32, idx4, w4);
    assert(idx4.size() == 600u * 4u);
    for (int p = 0; p < 600; ++p) {
        float s = 0.0f;
        for (int t = 0; t < 4; ++t) {
            assert(idx4[p * 4 + t] >= 0 && idx4[p * 4 + t] < 1024);
            assert(w4[p * 4 + t] >= 0.0f);
            s += w4[p * 4 + t];
        }
        assert(s > 0.0f && s <= 1.0f + 1e-5f);
    }
    // Verify patch p=1 corresponds to (r=0, c=1) on (eff_h=30, eff_w=20):
    // h_src = 0.5*32/30 - 0.5 = 0.033333, w_src = 1.5*32/20 - 0.5 = 1.9
    {
        const float h_src = 0.5f * (32.0f / 30.0f) - 0.5f;
        const float w_src = 1.5f * (32.0f / 20.0f) - 0.5f;
        const float hf = std::floor(h_src), wf = std::floor(w_src);
        const float dh = h_src - hf, dw = w_src - wf;
        assert(idx4[4 + 0] == static_cast<int>(hf) * 32 + static_cast<int>(wf));
        assert(near_f(w4[4 + 0], (1.0f - dh) * (1.0f - dw), 1e-6f));
        assert(near_f(w4[4 + 1], (1.0f - dh) * dw, 1e-6f));
        assert(near_f(w4[4 + 2], dh * (1.0f - dw), 1e-6f));
        assert(near_f(w4[4 + 3], dh * dw, 1e-6f));
    }

    std::printf("[PASS] build_bilinear_pos_weights (identity, upsample zero-pad, downsample, non-square)\n");
}

static void test_window_index() {
    std::vector<int32_t> win, rev, cu;

    // 1. Single window (<= 32x32)
    for (const auto& [gh, gw] : std::vector<std::pair<int, int>>{{4, 6}, {16, 24}, {32, 32}}) {
        muse_vision::build_window_index(gh, gw, 32, win, rev, cu);
        const int N = gh * gw;
        assert(static_cast<int>(win.size()) == N);
        assert(static_cast<int>(rev.size()) == N);
        assert((cu == std::vector<int32_t>{0, N}));
        for (int i = 0; i < N; ++i) {
            assert(win[i] == i && rev[i] == i);
        }
    }

    // 2. Partial edge tiles: 34x36 -> tiles 32x32=1024, 32x4=128, 2x32=64, 2x4=8
    muse_vision::build_window_index(34, 36, 32, win, rev, cu);
    assert((cu == std::vector<int32_t>{0, 1024, 1152, 1216, 1224}));
    assert(win.size() == 1224u && rev.size() == 1224u);
    std::vector<int> seen(1224, 0);
    for (int i = 0; i < 1224; ++i) {
        assert(win[i] >= 0 && win[i] < 1224);
        seen[win[i]]++;
        assert(rev[win[i]] == i);
        assert(win[rev[i]] == i);
    }
    for (int c : seen) assert(c == 1);
    // Tile 1 starts at row=0, col=32 -> orig index 32
    assert(win[1024] == 32);
    // Tile 2 starts at row=32, col=0 -> orig index 32*36
    assert(win[1152] == 32 * 36);
    // Tile 3 starts at row=32, col=32 -> orig index 32*36 + 32
    assert(win[1216] == 32 * 36 + 32);

    // 3. Exact multiple > 32: 64x64 -> 4 tiles of 1024 (no empty windows!)
    muse_vision::build_window_index(64, 64, 32, win, rev, cu);
    assert((cu == std::vector<int32_t>{0, 1024, 2048, 3072, 4096}));
    for (int i = 0; i < 4096; ++i) assert(rev[win[i]] == i);

    std::printf("[PASS] build_window_index (single, exact-multiple, partial-edge, bijection)\n");
}

static void test_vision_rope_cos_sin() {
    const int gh = 34, gw = 36, hd = 96;
    const float theta = 10000.0f;
    std::vector<int32_t> win, rev, cu;
    muse_vision::build_window_index(gh, gw, 32, win, rev, cu);

    std::vector<float> cos_v, sin_v;
    muse_vision::build_vision_rope_cos_sin(gh, gw, win, hd, theta, cos_v, sin_v);
    const size_t N = static_cast<size_t>(gh) * gw;
    assert(cos_v.size() == N * hd && sin_v.size() == N * hd);

    // Check unit-circle + half-duplication + exact flipped 1-based angles
    const int spatial = hd / 2; // 48
    const int n_freq = spatial / 2; // 24
    for (size_t i = 0; i < N; ++i) {
        const float* cp = cos_v.data() + i * hd;
        const float* sp = sin_v.data() + i * hd;
        for (int d = 0; d < spatial; ++d) {
            assert(near_f(cp[d], cp[d + spatial], 1e-7f));
            assert(near_f(sp[d], sp[d + spatial], 1e-7f));
            assert(near_f(cp[d] * cp[d] + sp[d] * sp[d], 1.0f, 1e-5f));
        }
    }

    // Check specific patch (r=2, c=5) via rev[2*gw + 5]
    const int target_orig = 2 * gw + 5;
    const int win_pos = rev[target_orig];
    const float* cp = cos_v.data() + static_cast<size_t>(win_pos) * hd;
    const float* sp = sin_v.data() + static_cast<size_t>(win_pos) * hd;
    for (int k = 0; k < n_freq; ++k) {
        const float inv_f = static_cast<float>(1.0 / std::pow(10000.0, static_cast<double>(2 * k) / 48.0));
        const float ang_w = 6.0f * inv_f; // c + 1 = 6
        const float ang_h = 3.0f * inv_f; // r + 1 = 3
        assert(near_f(cp[k], std::cos(ang_w), 1e-5f));
        assert(near_f(sp[k], std::sin(ang_w), 1e-5f));
        assert(near_f(cp[n_freq + k], std::cos(ang_h), 1e-5f));
        assert(near_f(sp[n_freq + k], std::sin(ang_h), 1e-5f));
    }

    // Verify rotate_half norm preservation
    std::vector<float> q(hd);
    float norm2_in = 0.0f;
    for (int d = 0; d < hd; ++d) {
        q[d] = std::sin(static_cast<float>(d + 1) * 0.37f);
        norm2_in += q[d] * q[d];
    }
    float norm2_out = 0.0f;
    for (int d = 0; d < spatial; ++d) {
        const float q0 = q[d], q1 = q[d + spatial];
        const float r0 = q0 * cp[d] - q1 * sp[d];
        const float r1 = q1 * cp[d + spatial] + q0 * sp[d + spatial];
        norm2_out += r0 * r0 + r1 * r1;
    }
    assert(near_f(norm2_in, norm2_out, 1e-4f));

    std::printf("[PASS] build_vision_rope_cos_sin (1-based flip, window reorder, rotate_half norm)\n");
}

static void test_reference_dequant_and_pixel_shuffle() {
    // 1. int4_affine gs=32 dequant reference: low nibble = even col, high nibble = odd col
    const uint8_t packed = static_cast<uint8_t>(3u | (11u << 4));
    const float sc = 0.125f, mn = -1.0f;
    const float v_even = static_cast<float>(packed & 0xFu) * sc + mn;
    const float v_odd  = static_cast<float>(packed >> 4) * sc + mn;
    assert(near_f(v_even, -0.625f, 1e-6f));
    assert(near_f(v_odd,   0.375f, 1e-6f));

    // 2. int8_symmetric gs=32 dequant reference
    const int8_t qi8 = -42;
    assert(near_f(static_cast<float>(qi8) * 0.05f, -2.1f, 1e-6f));

    // 3. 2x2 pixel_shuffle permutation matches HF view(-1, 4, D).permute(0, 2, 1).reshape(-1, D*4)
    const int gh = 4, gw = 6, D = 8;
    const int N_p = gh * gw;
    const int N_tok = (gh / 2) * (gw / 2);
    std::vector<int> src(N_p * D);
    for (int i = 0; i < N_p * D; ++i) src[i] = i;

    std::vector<int> out_kernel(N_tok * D * 4, -1);
    for (int tok = 0; tok < N_tok; ++tok) {
        const int bw = gw / 2;
        const int by = tok / bw;
        const int bx = tok % bw;
        for (int c = 0; c < D; ++c) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const int r = (by * 2 + dy) * gw + (bx * 2 + dx);
                    out_kernel[tok * (D * 4) + c * 4 + (dy * 2 + dx)] = src[r * D + c];
                }
            }
        }
    }
    // Independent HF oracle: gather shuffle_index -> view(N_tok, 4, D) -> permute(0, 2, 1) -> reshape(N_tok, D*4)
    std::vector<int> gathered;
    for (int by = 0; by < gh / 2; ++by)
        for (int bx = 0; bx < gw / 2; ++bx)
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const int r = (by * 2 + dy) * gw + (bx * 2 + dx);
                    for (int c = 0; c < D; ++c) gathered.push_back(src[r * D + c]);
                }
    for (int tok = 0; tok < N_tok; ++tok) {
        for (int c = 0; c < D; ++c) {
            for (int p = 0; p < 4; ++p) {
                const int exp_val = gathered[(tok * 4 + p) * D + c];
                assert(out_kernel[tok * (D * 4) + c * 4 + p] == exp_val);
            }
        }
    }

    std::printf("[PASS] reference int4_affine / int8_symmetric dequant & 2x2 pixel_shuffle\n");
}

static void test_cache_key_prompt() {
    using xe2::muse_vision::cache_key_prompt;
    constexpr int P = 7;  // <|patch|>
    // text(3) + image A(4 patches) + text(2) + image B(3 patches) + text(1)
    const std::vector<int> prompt = {11, 12, 13, P, P, P, P, 21, 22, P, P, P, 31};
    const std::vector<std::pair<int, int>> spans = {{3, 4}, {9, 3}};
    const uint64_t hA = 0x0123456789abcdefULL, hB = 0xfedcba9876543210ULL, hC = 0x0123456789abcdeeULL;

    const auto k1 = cache_key_prompt(prompt, spans, {hA, hB});
    const auto k2 = cache_key_prompt(prompt, spans, {hA, hB});
    assert(k1 == k2);  // deterministic
    assert(k1.size() == prompt.size());
    // Text IDs kept, image IDs negative.
    for (int i : {0, 1, 2, 7, 8, 12}) assert(k1[(size_t)i] == prompt[(size_t)i]);
    for (int i : {3, 4, 5, 6, 9, 10, 11}) assert(k1[(size_t)i] < 0);
    // Patch index is part of the key.
    assert(k1[3] != k1[4] && k1[4] != k1[5] && k1[5] != k1[6]);

    // A different image diverges at its first patch.
    const auto k3 = cache_key_prompt(prompt, spans, {hC, hB});
    size_t lcp = 0;
    while (lcp < k1.size() && k1[lcp] == k3[lcp]) ++lcp;
    assert(lcp == 3);
    // Changing the second image keeps the first reusable.
    const auto k4 = cache_key_prompt(prompt, spans, {hA, hC});
    lcp = 0;
    while (lcp < k1.size() && k1[lcp] == k4[lcp]) ++lcp;
    assert(lcp == 9);
    // Swapped images give a different key.
    assert(cache_key_prompt(prompt, spans, {hB, hA}) != k1);

    // No images: key == prompt.
    assert(cache_key_prompt({1, 2, 3}, {}, {}) == std::vector<int>({1, 2, 3}));

    // Fail closed on bad inputs.
    bool threw = false;
    try { (void)cache_key_prompt(prompt, spans, {hA}); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)cache_key_prompt(prompt, {{11, 4}}, {hA}); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    std::printf("[PASS] image-keyed prefix-cache identity (cache_key_prompt)\n");
}

} // namespace

static void test_vision_weight_formats() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("xe_muse_vision_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const std::string q = "model.vision_tower.layers.0.attn.q_proj";
    auto detected = [&](const std::vector<std::string>& qproj_suffixes, bool text_only = false) {
        std::ofstream(dir / "config.json") << "{\"language_model_only\": " << (text_only ? "true" : "false")
                                           << ", \"vision_config\": {}}";
        std::string map = "\"model.vision_tower.patch_embedder.patch_embedding.weight\": \"a.safetensors\"";
        for (const auto& x : qproj_suffixes) map += ", \"" + q + x + "\": \"a.safetensors\"";
        std::ofstream(dir / "model.safetensors.index.json") << "{\"weight_map\": {" << map << "}}";
        return MuseGlimmerVisionEncoder::has_vision_weights(dir.string());
    };
    const bool ok = detected({".weight"}) && detected({".weight_packed"}) &&
                    detected({".trellis", ".suh", ".svh", ".mul1"}) &&
                    !detected({".trellis", ".suh", ".svh", ".mcg"}) && // unsupported codebook: text-only
                    !detected({}) && !detected({".weight"}, /*text_only=*/true);
    fs::remove_all(dir);
    if (!ok) throw std::runtime_error("vision weight format detection");

    VisionResidencyInput in;
    in.weights_found = in.model_supports_vision = true;
    in.model_type = "muse_glimmer";
    if (resolve_vision_residency(in) != VisionWeightResidency::Auto) throw std::runtime_error("default residency");
    in.flag_given = true;
    in.flag_value = "ram";
    if (resolve_vision_residency(in) != VisionWeightResidency::HostRam) throw std::runtime_error("ram residency");
    std::printf("[PASS] vision weight formats (BF16, INT4, EXL3 mul1) & residency\n");
}

int main() {
    test_public_types_and_fnv1a();
    test_smart_resize();
    test_resize_rgb_lanczos3();
    test_patchify_rgb_bf16();
    test_bilinear_pos_weights();
    test_window_index();
    test_vision_rope_cos_sin();
    test_reference_dequant_and_pixel_shuffle();
    test_cache_key_prompt();
    test_vision_weight_formats();
    std::printf("ALL MUSE GLIMMER VISION CPU TESTS PASSED!\n");
    return 0;
}
