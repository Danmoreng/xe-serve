// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/imagegen/geometry.hpp"

#include <bit>
#include <cstdio>
#include <limits>
#include <numeric>

namespace {
using namespace xe2::imagegen;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Fn>
void rejects(Fn fn, const char* message) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(message);
}

void test_geometry() {
    using P = IdeogramGeometry::Position;
    const P mixed{1,100,2000};
    const auto [c,s] = qwen_rotary(mixed,32);
    check(std::abs(c - std::cos(2000.0/std::sqrt(5000000.0))) < 1e-6 &&
          std::abs(s - std::sin(2000.0/std::sqrt(5000000.0))) < 1e-6, "Qwen3-VL frequency and width");
    check(qwen_rotary(mixed,58) == qwen_rotary({100,100,100},58) &&
          qwen_rotary(mixed,59) == qwen_rotary({2000,2000,2000},59) &&
          qwen_rotary(mixed,61) == qwen_rotary({1,1,1},61), "Qwen3-VL interleaved axis boundary");
    const IdeogramGeometry g(320, 256);
    check(g.image_rows() == 320 && g.latent_elements() == 40960, "rectangular latent shape");
    const auto p = g.positions(3);
    check(p.size() == 323 && p[0] == P{0, 0, 0} && p[2] == P{2, 2, 2}, "text positions");
    check(p[3] == P{65536, 65536, 65536} && p[22] == P{65536, 65536, 65555} &&
          p[23] == P{65536, 65537, 65536} && p.back() == P{65536, 65551, 65555}, "image positions");
    check(IdeogramGeometry(8192, 2048).image_rows() == 65536, "area limit");
    check(IdeogramGeometry(256, 1536).positions(2048).size() == 3584, "aspect and caption limits");
    rejects([] { IdeogramGeometry(256, 1552); }, "aspect ratio");
    rejects([] { IdeogramGeometry(1552, 256); }, "inverse aspect ratio");
    rejects([] { IdeogramGeometry(4112, 4096); }, "pixel count");
    rejects([] { IdeogramGeometry(272, 273); }, "unaligned size");
    rejects([] { IdeogramGeometry(240, 256); }, "small width");
    rejects([] { IdeogramGeometry(2048, std::numeric_limits<int>::max()); }, "oversized height");
    rejects([&] { g.positions(0); }, "missing prompt");
    rejects([&] { g.positions(2049); }, "long prompt");
}

void test_schedule() {
    // Independent CPU PyTorch 2.15 reference results using the 8d4685d
    // schedule, including FP32 linspace and the two log-SNR limits.
    constexpr std::array<std::uint32_t, 13> expected{
        0x3901637b, 0x3c12766f, 0x3cb7ff7a, 0x3d2e300f, 0x3d922eb5,
        0x3de576f8, 0x3e2c810e, 0x3e7b5349, 0x3eb23919, 0x3ef5e59a,
        0x3f241ee0, 0x3f51e00f, 0x3f7fdbc6
    };
    const auto grid = IdeogramGeometry(1024, 1024).times();
    for (std::size_t i = 0; i < grid.size(); ++i)
        check(std::bit_cast<std::uint32_t>(grid[i]) == expected[i], "1024 model time bits");

    const IdeogramGeometry g(320, 256);
    const auto t = g.times();
    check(t == IdeogramGeometry(256, 320).times() && t[6] > grid[6], "resolution shift");
    std::vector<float> z(g.latent_elements()), v(g.latent_elements());
    z[0] = 0.125f; z[1] = -1.25f; z[2] = 1.0f; z.back() = -0.75f;
    v[0] = 1.0f; v[1] = -1.0f; v[2] = -1.75f;
    for (std::size_t step = 0; step < 12; ++step) {
        v.back() = step * 0.375f;
        z = g.euler_step(z, v, step);
    }
    check(std::bit_cast<std::uint32_t>(z[0]) == 0x3f8fe9d8 &&
          std::bit_cast<std::uint32_t>(z[1]) == 0xc00ff4eb &&
          std::bit_cast<std::uint32_t>(z[2]) == 0xbf3fb272 &&
          std::bit_cast<std::uint32_t>(z.back()) == 0x3ff391c0, "12 FP32 Euler updates");
    rejects([&] { g.euler_step(z, v, 12); }, "thirteenth step");
    rejects([&] { g.euler_step(z, {}, 0); }, "missing velocity");
    v.back() = std::numeric_limits<float>::infinity();
    rejects([&] { g.euler_step(z, v, 0); }, "non-finite Euler result");
}

void test_latent() {
    const IdeogramGeometry g(320, 256);
    std::vector<float> chw(g.latent_elements());
    std::iota(chw.begin(), chw.end(), 0.0f);
    const auto packed = g.pack_latent(chw);
    check(g.unpack_latent(packed) == chw, "latent round trip");
    std::array<float, 128> scale{}, shift{};
    for (int i = 0; i < 128; ++i) {
        scale[i] = i + 1;
        shift[i] = -i;
    }
    const auto decoded = g.unpack_latent(packed, scale, shift);
    // Enumerate the CHW tensor independently to catch mutually inverse
    // layout errors that a round trip alone would miss.
    for (int i = 0; i < 32 * 32 * 40; ++i) {
        const int x = i % 40, y = i / 40 % 32, channel = i / (40 * 32);
        const int token = (y / 2) * 20 + x / 2;
        const int feature = 64 * (y % 2) + 32 * (x % 2) + channel;
        check(packed[token * 128 + feature] == chw[i], "patch axes");
        check(decoded[i] == chw[i] * scale[feature] + shift[feature], "packed denormalization");
    }
    rejects([&] { g.unpack_latent(packed, scale, {}); }, "missing shifts");
    scale[127] = 0.0f;
    rejects([&] { g.unpack_latent(packed, scale, shift); }, "invalid scale");
    rejects([&] { g.unpack_latent({}); }, "missing latent");
    chw.back() = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { g.pack_latent(chw); }, "non-finite latent");
    chw.pop_back();
    rejects([&] { g.pack_latent(chw); }, "truncated latent");
}

void test_encoder() {
    std::array<std::vector<float>, 13> hidden;
    std::array<EncoderTap, 13> taps{};
    for (int k = 0; k < 13; ++k) {
        hidden[k].resize(2 * 4096);
        std::iota(hidden[k].begin(), hidden[k].end(), static_cast<float>(k * 10000));
        taps[k] = {k == 12 ? 35 : k * 3, hidden[k]};
    }
    const auto features = interleave_encoder_taps(2, taps);
    check(features.size() == 2 * 53248, "compact feature count");
    for (std::size_t i = 0; i < features.size(); ++i)
        check(features[i] == (i % 13) * 10000 + i / 13, "per-hidden-index tap order");
    rejects([&] { interleave_encoder_taps(2, {}); }, "missing taps");
    rejects([&] { interleave_encoder_taps(1, taps); }, "wrong token count");
    std::swap(taps[10], taps[11]);
    rejects([&] { interleave_encoder_taps(2, taps); }, "swapped taps");
    std::swap(taps[10], taps[11]);
    hidden.back().back() = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { interleave_encoder_taps(2, taps); }, "non-finite encoder feature");
}
} // namespace

int main() {
    try {
        test_geometry();
        test_schedule();
        test_latent();
        test_encoder();
        std::puts("PASS imagegen geometry, schedule, latent layout and encoder taps");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL imagegen geometry: %s\n", e.what());
        return 1;
    }
}
