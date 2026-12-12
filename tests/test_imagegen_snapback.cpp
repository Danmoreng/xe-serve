// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/snapback.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using namespace xe2::imagegen;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class F>
void rejects(F fn, const char* message) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

struct Scratch {
    fs::path dir = fs::temp_directory_path() / ("xe-snapback-" + std::to_string(getpid()));
    fs::path path = dir / "test.png";
    Scratch() { check(fs::create_directory(dir), "create temporary directory"); }
    ~Scratch() { std::error_code ec; fs::remove(path, ec); fs::remove(dir, ec); }
};

Image solid(int h, int w, float value) {
    return {h, w, std::vector<float>(h * w * 3, value)};
}

void test_io() {
    Scratch tmp;
    const std::array<uint16_t, 6> decoded{0xc000, 0x0000, 0x4000, 0xbf00, 0x3f00, 0xbf80};
    auto im = decoder_image(decoded, 1, 2);
    check(im.rgb == std::vector<float>{0, .5f, 1, .25f, .75f, 0}, "decoder clipping");
    check(image_mask(im).values == std::vector<float>{0, 0}, "opaque mask");
    im.alpha = {0, 1};
    save_png(tmp.path, im);
    rejects([&] { save_png(tmp.path, im); }, "overwrote PNG");
    const auto loaded = load_image(tmp.path);
    check(loaded.height == 1 && loaded.width == 2 && loaded.alpha == im.alpha &&
          loaded.rgb == std::vector<float>{0, 127/255.f, 1, 63/255.f, 191/255.f, 0}, "RGBA round trip");
    check(image_mask(loaded).values == std::vector<float>{1, 0}, "alpha inversion");
    check(image_mask(loaded, MaskChannel::Red).values == std::vector<float>{0, 63/255.f}, "red mask");
    check(image_mask(loaded, MaskChannel::Green).values == std::vector<float>{127/255.f, 191/255.f}, "green mask");
    check(image_mask(loaded, MaskChannel::Blue).values == std::vector<float>{1, 0}, "blue mask");
    std::ofstream(tmp.path, std::ios::binary) << "bad";
    rejects([&] { load_image(tmp.path); }, "accepted invalid file");
    rejects([&] { decoder_image(decoded, 2, 1 << 20); }, "oversized image");
    auto bad = decoded;
    bad[0] = 0xff80;
    rejects([&] { decoder_image(bad, 1, 2); }, "nonfinite decoder RGB");
}

void test_resize() {
    auto im = solid(1, 3, 0.f);
    im.rgb[3] = 1.f;
    im.alpha = {0.f, 1.f, 0.f};
    const auto area = resize_image(im, 1, 2, Resize::Area);
    check(area.rgb[0] == .5f && area.rgb[3] == .5f && area.alpha[1] == .5f, "area pooling");
    const auto linear = resize_image(im, 3, 2, Resize::Bilinear);
    check(linear.rgb[6] == .25f && linear.rgb[9] == .25f, "bilinear centers");
    const auto cubic = resize_image(im, 1, 2);
    check(cubic.rgb[0] == .26171875f && cubic.rgb[3] == .26171875f, "bicubic kernel");
    const auto nearest = resize_image(im, 1, 5, Resize::Nearest);
    check(nearest.alpha == std::vector<float>{0, 0, 1, 1, 0}, "nearest coordinates");
    rejects([&] { resize_image(im, 0, 128); }, "zero height");

    const auto reference = solid(69, 97, 0.f);
    const auto grid = solid(64, 96, 1.f);
    const auto resized = snapback(grid, reference, {0, 0, 0, false});
    check(resized.height == 69 && resized.width == 97 && resized.rgb == resize_image(grid, 69, 97).rgb,
          "32-pixel reference grid");
    const auto pass = solid(63, 96, .5f);
    check(snapback(pass, reference).rgb == pass.rgb, "size mismatch must pass through");
}

void test_threshold() {
    const auto reference = solid(64, 80, 0.f);
    auto edit = solid(64, 80, .125f);
    check(snapback(edit, reference, {32, 0, 0, true}).rgb == reference.rgb, "empty core");
    check(snapback(edit, reference, {31.875f, 0, 0, true}).rgb == edit.rgb, "inclusive threshold");
    const Mask mask{1, 2, {.5f, .501f}};
    const auto kept = snapback(edit, reference, {255, 0, 0, false}, &mask);
    for (int i = 0; i < 64 * 80; ++i)
        check(kept.rgb[3 * i] == (i % 80 < 40 ? 0.f : .125f), "strict mask threshold or resize");
    edit.rgb[0] = edit.rgb[1] = edit.rgb[2] = 1.f;
    const auto blurred = snapback(edit, reference, {80, 2, 0, false});
    check(blurred.rgb == reference.rgb, "reflected Gaussian suppression");
    rejects([&] { snapback(edit, reference, {0, 16, 0, false}); }, "oversized reflection");
    for (const auto& opt : {SnapbackOptions{-1}, SnapbackOptions{256}, SnapbackOptions{0, -1},
                            SnapbackOptions{0, 65}, SnapbackOptions{0, 0, NAN}, SnapbackOptions{0, 0, 513}})
        rejects([&] { snapback(edit, reference, opt); }, "invalid settings");
    const Mask empty{2, 2, {}};
    rejects([&] { snapback(edit, reference, {}, &empty); }, "empty mask");
    edit.rgb[42] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { snapback(edit, reference); }, "nonfinite image");
}

void test_feather() {
    constexpr int h = 47, w = 53;
    const auto reference = solid(h, w, .4f);
    const auto edit = solid(h, w, .5f);
    Mask mask{h, w, std::vector<float>(h * w)};
    constexpr int points[][2] = {{8, 2}, {13, 30}, {45, 50}, {20, 35}, {17, 26}, {3, 0}};
    for (const auto& [y, x] : points) mask.values[y * w + x] = 1.f;
    const auto smooth = snapback(edit, reference, {255, 0, 18.5f, false}, &mask);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double dist = 1000;
            for (const auto& [yy, xx] : points) dist = std::min(dist, std::hypot(y - yy, x - xx));
            const double a = std::max(1. - dist / 18.5, 0.);
            const double want = .4 + .1 * a * a * (3 - 2 * a);
            check(std::abs(smooth.rgb[(y * w + x) * 3] - want) < 1e-6, "Euclidean smoothstep feather");
        }
    }
    const auto matched = snapback(edit, reference, {255, 0, 18.5f, true}, &mask);
    for (float v : matched.rgb) check(std::abs(v - .4f) < 1e-5f, "Lab ring correction");
    const auto small_ring = snapback(edit, reference, {255, 0, 0, true}, &mask);
    check(small_ring.rgb[3 * (8 * w + 2)] == .5f, "small ring incorrectly applied color match");
}

// The independent pinned-node comparison runs this probe to inspect
// floating-point output before the SaveImage conversion to RGB8.
void probe(int argc, char** argv) {
    const auto edit = load_image(argv[2]);
    Image out;
    if (argc == 3) out = edit;
    else if (argc == 6)
        out = resize_image(edit, std::stoi(argv[3]), std::stoi(argv[4]), Resize(std::stoi(argv[5])));
    else if (argc == 10) {
        const auto ref = load_image(argv[3]);
        const bool masked = std::string(argv[4]) != "-";
        Mask mask;
        if (masked) mask = image_mask(load_image(argv[4]), MaskChannel(std::stoi(argv[5])));
        out = snapback(edit, ref, {std::stof(argv[6]), std::stof(argv[7]), std::stof(argv[8]),
                                   bool(std::stoi(argv[9]))}, masked ? &mask : nullptr);
    } else throw std::invalid_argument("invalid probe arguments");
    check(std::fwrite(out.rgb.data(), sizeof(float), out.rgb.size(), stdout) == out.rgb.size(), "write RGB");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 3 && std::string(argv[1]) == "--probe") {
            probe(argc, argv);
            return 0;
        }
        test_io();
        test_resize();
        test_threshold();
        test_feather();
        std::puts("PASS imagegen Snapback");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL imagegen Snapback: %s\n", e.what());
        return 1;
    }
}
