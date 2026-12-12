// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "imagegen/edit.hpp"
#include "sha256.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unistd.h>

namespace {
using namespace xe2::imagegen;
namespace fs = std::filesystem;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Fn>
void rejects(Fn fn, const char* message) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(message);
}

struct Scratch {
    fs::path dir = fs::temp_directory_path() / ("xe-image-pixels-" + std::to_string(getpid()));
    fs::path path = dir / "stats.safetensors";
    Scratch() { check(fs::create_directory(dir), "create statistics test directory"); }
    ~Scratch() { std::error_code ec; fs::remove(path, ec); fs::remove(dir, ec); }
};

void test_vae_cache() {
    LastVaeInput cache;
    int calls = 0;
    auto calc = [&](const Image&) { return std::vector<float>{float(++calls)}; };
    Image a{1,2,{0,0,0,1,1,1}};
    check(cache.get(a,calc).front() == 1, "cold reference");
    check(cache.get(a,calc).front() == 1 && cache.hits == 1, "repeat reference");
    a.rgb.back() = 0.5f;
    check(cache.get(a,calc).front() == 2, "changed pixel");
    std::swap(a.width,a.height);
    check(cache.get(a,calc).front() == 3 && cache.hits == 1, "changed shape");
    a.rgb[0] = 0.25f;
    rejects([&] { cache.get(a, [](const Image&) -> std::vector<float> {
        throw std::invalid_argument("failed encode"); }); }, "cache propagates encoder failure");
    a.rgb[0] = 0.f;
    check(cache.get(a,calc).front() == 3 && cache.hits == 2, "last successful encode");
}

void test_unpack() {
    Scratch tmp;
    std::array<float, 128> scale, shift, mean, var;
    for (int k = 0; k < 128; ++k) {
        scale[k] = (k + 77) / 128.f;
        shift[k] = (k - 64) / 32.f;
        mean[k] = (k - 20) / 256.f;
        var[k] = k / 64.f;
    }
    std::vector<float> packed(4096 * 128);
    for (int i = 0; i < int(packed.size()); ++i) packed[i] = (i * 19 % 383 - 191) / 32.f;

    xe2::SafetensorsStore vae;
    auto reopen = [&](std::string shape = "[128]") {
        vae.close_all();
        std::string header = R"({"bn.running_mean":{"dtype":"F32","shape":[128],"data_offsets":[0,512]},)"
                             R"("bn.running_var":{"dtype":"F32","shape":)" + shape +
                             R"(,"data_offsets":[512,1024]}})";
        constexpr uint64_t len = 256;
        header.resize(len, ' ');
        std::ofstream out(tmp.path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&len), 8).write(header.data(), len);
        out.write(reinterpret_cast<const char*>(mean.data()), sizeof(mean));
        out.write(reinterpret_cast<const char*>(var.data()), sizeof(var));
        out.close();
        check(bool(out), "write synthetic statistics");
        vae.open_file(tmp.path.string());
    };
    reopen();
    const auto decoded = unpack_vae(packed, vae, scale, shift);
    check(decoded.size() == 128 * 128 * 32, "VAE input size");
    // Pinned Comfy 35415ae, torch CPU 2.15. Reshape the synthetic packed
    // input as [64,64,2,2,32], permute [4,2,3,0,1] and flatten patch axes
    // into channels. Apply Ideogram46.process_out with the above statistics,
    // then AutoencodingEngineLegacy.decode in BF16 (identity post_quant_conv
    // and decoder). Digest the contiguous little-endian NHWC result.
    const std::span bytes(reinterpret_cast<const uint8_t*>(decoded.data()), decoded.size() * 2);
    check(xe2::sha256_hex(xe2::sha256_bytes(bytes)) ==
          "58846b8e662624f2c677e6d01b143c3a16e23c8b32b1b7aab05e01d859ccae6f",
          "Comfy latent axes, statistics or BF16 rounding");

    // 17 x 19 output cells stress both circular tails. The first
    // reference token walks a 4x4 grid in row-major patch order.
    constexpr int w = 17*16, h = 19*16;
    const auto rectangle = std::span(packed).first(w*h/2);
    const auto means = unpack_vae(rectangle,vae,scale,shift,w,h);
    const auto input = pack_vae(means,vae,scale,shift,w,h);
    for (size_t i = 0; i < input.size(); ++i)
        check(std::abs(input[i]-rectangle[i]) < 0.1f,"non-square VAE round trip");
    ReferenceTokens refs;
    refs.append(input,w,h);
    check(refs.rows()==90 && refs.grids[0][0]==10 && refs.grids[0][1]==9,"padded reference grid");
    auto at = [&](int row,int y,int x) { return refs.features[row*512+(y*4+x)*32]; };
    check(at(0,0,2)==xe2::f32_to_bf16_rn(input[128]) &&
          at(0,2,0)==xe2::f32_to_bf16_rn(input[17*128]) &&
          at(89,2,2)==at(0,0,0), "reference layout or circular padding");
    refs.append(input,w,h);
    const auto pos = positions(IdeogramGeometry(w,h),13,refs);
    check(pos[13]==IdeogramGeometry::Position{13,13,13} &&
          pos[102]==IdeogramGeometry::Position{13,22,21} &&
          pos[103]==IdeogramGeometry::Position{24,24,24} &&
          pos[193]==IdeogramGeometry::Position{65536,65536,65536}, "multi-reference positions");

    auto run = [&] { unpack_vae(packed, vae, scale, shift); };
    rejects([&] { unpack_vae({}, vae, scale, shift); }, "empty latent");
    rejects([&] { unpack_vae(packed, vae, {}, shift); }, "missing scales");
    rejects([&] { unpack_vae(packed, vae, scale, {}); }, "missing shifts");
    for (float v : {0.f, -1.f, INFINITY, NAN}) {
        scale[0] = v;
        rejects(run, "invalid latent scale");
    }
    scale[0] = 1.f;
    shift[0] = NAN;
    rejects(run, "invalid latent shift");
    shift[0] = 0.f;
    for (float v : {INFINITY, NAN, std::numeric_limits<float>::max()}) {
        packed[0] = v;
        rejects(run, "nonfinite or overflowing packed latent");
    }
    packed[0] = 0.f;
    var[0] = -1.f;
    reopen();
    rejects(run, "negative running variance");
    var[0] = 1.f;
    reopen("[1,128]");
    rejects(run, "wrong statistics rank");
}

void test_rgb() {
    std::vector<uint16_t> rgb(1024 * 1024 * 3);
    constexpr std::array values{-2.f, -1.f, -0.5f, 0.f, 0.5f, 1.f, 2.f};
    constexpr std::array expected{0, 0, 63, 127, 191, 255, 255};
    std::transform(values.begin(), values.end(), rgb.begin(), xe2::f32_to_bf16_rn);
    rgb.back() = 0x3f7f; // immediately below 1.0 in BF16
    const auto pixels = rgb8(rgb);
    check(pixels.size() == rgb.size() && pixels.back() == 254 &&
          std::equal(expected.begin(), expected.end(), pixels.begin()), "RGB clamping or truncation");
    rgb.back() = 0x7fc0;
    rejects([&] { rgb8(rgb); }, "RGB NaN");
    rgb.back() = 0xff80;
    rejects([&] { rgb8(rgb); }, "RGB infinity");
    rgb.pop_back();
    rejects([&] { rgb8(rgb); }, "truncated RGB");
}
} // namespace

int main() {
    try {
        test_unpack();
        test_vae_cache();
        test_rgb();
        std::puts("PASS imagegen VAE input and RGB8");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL imagegen VAE input and RGB8: %s\n", e.what());
        return 1;
    }
}
