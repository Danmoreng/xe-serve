// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "imagegen/trajectory.hpp"
#include <cstdio>
#include <limits>
#include <numeric>
#include <sstream>
#include <unistd.h>

namespace {
using namespace xe2::imagegen;
namespace fs = std::filesystem;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Fn>
void rejects(Fn fn, const std::string& reason) {
    try { fn(); }
    catch (const std::exception& e) {
        if (std::string(e.what()).find(reason) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("expected rejection: " + reason);
}

// Independently enumerate the packed memory dimensions. Every valid
// index must occur once, including boundaries between adjacent panels.
void test_packed() {
    for (int k : {256,hidden,ffn}) {
        size_t expected = 0;
        for (int panel = 0; panel < 64; panel += 32)
            for (int tile = 0; tile < k; tile += 16)
                for (int side : {0,16})
                    for (int pair = 0; pair < 8; ++pair)
                        for (int lane = 0; lane < 16; ++lane)
                            for (int half = 0; half < 2; ++half)
                                check(packed_offset(panel+side+lane,tile+2*pair+half,k) == expected++,
                                      "packed BF16 tile order");
        check(expected == 64u*k, "packed element count");
    }
}

void test_metrics() {
    using Pair = std::array<std::uint16_t, 2>;
    const Pair target{0x4040, 0x4080}; // [3,4]
    const auto exact = compare(target, target);
    check(exact.passes() && exact.relative_l2 == 0 && exact.cosine == 1 &&
          exact.max_abs == 0 && exact.different == 0, "identical BF16 vectors");
    const auto m = compare(Pair{0x4040, 0}, target);
    check(!m.passes() && std::abs(m.relative_l2 - 0.8) < 1e-12 && std::abs(m.cosine - 0.6) < 1e-12 &&
          m.max_abs == 4 && m.different == 1, "BF16 metrics and reference denominator");
    check(ErrorMetrics{0.02, 0.9998, 0, 0}.passes() &&
          !ErrorMetrics{0.0201, 1, 0, 0}.passes() && !ErrorMetrics{0, 0.9997, 0, 0}.passes(),
          "independent block error thresholds");
    rejects([&] { compare({}, target); }, "size mismatch");
    rejects([&] { compare(target, Pair{}); }, "degenerate");
    rejects([&] { compare(Pair{0x7f80, 1}, target); }, "nonfinite");
    rejects([&] { compare(target, Pair{0x7fc0, 1}); }, "nonfinite");

    const std::array ref{3.0f, 4.0f};
    check(std::abs(relative_error(std::array{3.0f, 0.0f}, ref) - 0.8) < 1e-12, "latent error");
    rejects([&] { relative_error({}, ref); }, "shape");
    rejects([&] { relative_error(ref, std::array{0.0f, 0.0f}); }, "invalid reference");
    rejects([&] { relative_error(std::array{NAN, 4.0f}, ref); }, "nonfinite");
}

void test_trajectory() {
    std::vector<float> input(128 * 64 * 64);
    std::iota(input.begin(), input.end(), 0.0f);
    const auto packed = pack_comfy(input);
    check(packed.size() == input.size(), "latent size");
    for (int i = 0; i < int(input.size()); ++i) {
        const int row = i % 4096, patch = (i / 4096) % 4, channel = i / 16384;
        check(packed[row * 128 + patch * 32 + channel] == input[i], "Comfy latent axes");
    }
    input.back() = std::numeric_limits<float>::infinity();
    rejects([&] { pack_comfy(input); }, "nonfinite");
    input.pop_back();
    rejects([&] { pack_comfy(input); }, "invalid Comfy latent");

    // ComfyUI 35415ae, 1024 square, 12 Euler steps, mu=1.25, std=2.25, alpha=0.25.
    // The final sigma is exactly zero, unlike the vendor's clamped model time.
    std::array sigmas{0.999876618f, 0.991060615f, 0.977539301f, 0.957473695f, 0.928621888f,
                      0.887956679f, 0.831538975f, 0.754565060f, 0.651908100f, 0.519732654f,
                      0.358903855f, 0.180174872f, 0.0f};
    validate_sigmas(sigmas);
    rejects([&] { validate_sigmas(std::span(sigmas).first(12)); }, "intervals");
    sigmas.back() = 0.00055f;
    rejects([&] { validate_sigmas(sigmas); }, "ending at zero");
    sigmas.back() = 0;
    sigmas[3] += 1e-4f;
    rejects([&] { validate_sigmas(sigmas); }, "schedule");
    sigmas[3] = sigmas[4];
    rejects([&] { validate_sigmas(sigmas); }, "schedule");
    sigmas[3] = NAN;
    rejects([&] { validate_sigmas(sigmas); }, "schedule");
}

void test_rotary() {
    // Independent FP64 oracle. Bins 58/59 are the last height/width pair.
    const IdeogramGeometry::Position p{1, 7, 29};
    for (int bin = 0; bin < 128; ++bin) {
        const auto cs = rotary(p, bin);
        const int axis = bin <= 59 ? bin % 3 : 0;
        const double angle = p[axis] * std::pow(5000000.0, -bin / 128.0);
        check(std::abs(cs[0] - std::cos(angle)) < 3e-6 &&
              std::abs(cs[1] - std::sin(angle)) < 3e-6, "3-axis rotary frequencies");
    }
}

struct Scratch {
    fs::path dir = fs::temp_directory_path() / ("xe-image-block-" + std::to_string(getpid()));
    fs::path path = dir / "block.safetensors";
    Scratch() { check(fs::create_directory(dir), "cannot make block test directory"); }
    ~Scratch() { std::error_code ec; fs::remove(path, ec); fs::remove(dir, ec); }
};

void test_fixture() {
    // A sparse file exercises the actual mapping and shape checks. Only the
    // header, positions and rotary table occupy space. No model data is used.
    Scratch tmp;
    constexpr std::uint64_t header_size = 4096, start = 8 + header_size;
    constexpr int rows = 4098;
    auto dims = block_weights();
    dims["block0_input"] = dims["block0_output"] = {rows, 4608};
    dims["block0_mod"] = {4, 4608};
    dims["positions"] = {rows, 3};
    dims["rope"] = {rows, 128, 2};
    std::map<std::string, std::uint64_t> offsets;
    std::uint64_t end = 0;
    std::ostringstream json;
    json << R"({"__metadata__":{"format":"xe-ideogram46-block-v1","source":"synthetic"})";
    for (const auto& [name, shape] : dims) {
        const std::string dtype = name == "positions" ? "I32" : name == "rope" ? "F32" : "BF16";
        json << ",\"" << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
        std::uint64_t bytes = dtype == "BF16" ? 2 : 4;
        for (std::size_t i = 0; i < shape.size(); ++i) {
            json << (i ? "," : "") << shape[i];
            bytes *= shape[i];
        }
        offsets[name] = start + end;
        json << "],\"data_offsets\":[" << end << ',' << end + bytes << "]}";
        end += bytes;
    }
    const auto header = json.str() + "}";
    auto write_header = [&](std::string text) {
        check(text.size() <= header_size, "test header too large");
        text.resize(header_size, ' ');
        std::fstream f(tmp.path, std::ios::in | std::ios::out | std::ios::binary);
        f.write(reinterpret_cast<const char*>(&header_size), 8).write(text.data(), text.size());
        check(bool(f), "write block header");
    };
    const auto pos = IdeogramGeometry(1024, 1024).positions(2);
    std::vector<float> rope;
    rope.reserve(rows * 256);
    for (const auto& p : pos) {
        for (int i = 0; i < 128; ++i) {
            const auto cs = rotary(p, i);
            rope.insert(rope.end(), cs.begin(), cs.end());
        }
    }
    {
        std::ofstream out(tmp.path, std::ios::binary);
        out.seekp(offsets.at("positions")).write(reinterpret_cast<const char*>(pos.data()), rows * 12);
        out.seekp(offsets.at("rope")).write(reinterpret_cast<const char*>(rope.data()), rope.size() * 4);
        check(bool(out), "write sparse block payload");
    }
    write_header(header);
    {
        const BlockFixture fixture(tmp.path);
        check(fixture.rows == rows && fixture.synthetic, "synthetic block fixture");
    }
    auto read = [&] { BlockFixture fixture(tmp.path); };
    auto corrupt = [&](const std::string& before, const std::string& after, const char* reason) {
        write_header(std::string(header).replace(header.find(before), before.size(), after));
        rejects(read, reason);
    };
    corrupt("block-v1", "block-v2", "expected xe-ideogram46");
    corrupt("BF16", "F16", "invalid block layout");
    corrupt("[4,4608]", "[2,9216]", "invalid block layout");
    corrupt("[4098,4608]", "[4096,4608]", "Byte size mismatch");
    corrupt("[0,512]", "[2,514]", "overlap or gap");
    corrupt("[512,1024]", "[0,512]", "duplicate offset");
    write_header(header);
    auto patch = [&](std::uint64_t offset, const auto& value) {
        std::fstream out(tmp.path, std::ios::in | std::ios::out | std::ios::binary);
        out.seekp(offset).write(reinterpret_cast<const char*>(&value), sizeof(value));
        check(bool(out), "patch fixture");
    };
    patch(offsets.at("positions"), std::int32_t{1});
    rejects(read, "incorrect position");
    patch(offsets.at("positions"), std::int32_t{0});
    patch(offsets.at("rope"), std::numeric_limits<float>::quiet_NaN());
    rejects(read, "rotary table");
    patch(offsets.at("rope"), 1.0f);
    fs::resize_file(tmp.path, start + end + 1);
    rejects(read, "payload size");
    patch(0, std::uint64_t{65544});
    rejects(read, "invalid block fixture header");
    fs::resize_file(tmp.path, 16);
    patch(0, header_size);
    rejects(read, "truncated block fixture");
}
} // namespace

int main() {
    try {
        // An entirely new relative path still lies in this checkout.
        if (fs::exists(".git"))
            rejects([] { check_output("new-run/seed-42"); }, "outside Git");
        test_packed();
        test_metrics();
        test_trajectory();
        test_rotary();
        test_fixture();
        std::puts("PASS imagegen block and trajectory");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL imagegen block: %s\n", e.what());
        return 1;
    }
}
