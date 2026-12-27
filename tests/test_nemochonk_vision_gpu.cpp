// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU check of the Mistral 5 / NemoChonk Pixtral vision encoder against a reference (no text model loaded).
//
//   cmake --build build --target test_nemochonk_vision_gpu
//   build/test_nemochonk_vision_gpu <model_dir> <kernel_dir> <image> [ref_f32.bin] [--vram] [--repeat N] [--expect-bf16 FILE]
//
// --expect-bf16 FILE requires packed execution and compares all outputs against
// the .xe_embeds.bin from an earlier XE_NC_VISION_EXL3=0 run on the same image.
// --repeat N bypasses the image cache for N encodes and checks bitwise repeatability,
// exercising staging buffer reuse. Omit it to check concurrent cold callers and a warm hit.
// ref_f32.bin: raw FP32 [n_tokens, text_dim] embeddings from an independent FP32 Pixtral forward (e.g. a numpy port).
// Passes when the median per-token cosine similarity is >= 0.995 and the mean is >= 0.95. The 30-layer ViT is
// sensitive to BF16 activations on a few outlier tokens: a BF16 torch-style forward of a 448x336 image scores
// median 0.9983 / mean 0.966 / min 0.11 against the FP32 forward, and this encoder scores 0.9984 / 0.971 / 0.12.

#include "l0_runtime.hpp"
#include "nemochonk_vision.hpp"

#include <algorithm>
#include <barrier>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <future>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model_dir> <kernel_dir> <image> [ref_f32.bin] [--vram] [--repeat N] [--expect-bf16 FILE]\n", argv[0]);
        return 2;
    }
    std::string ref_path, expected;
    bool vram = false;
    int repeat = 0;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--vram") {
            vram = true;
        } else if (a == "--expect-bf16") {
            if (++i == argc) return 2;
            expected = argv[i];
        } else if (a == "--repeat") {
            if (++i == argc) return 2;
            const std::string n = argv[i];
            const auto [end, ec] = std::from_chars(n.data(), n.data() + n.size(), repeat);
            if (ec != std::errc{} || end != n.data() + n.size() || repeat < 1) {
                std::fprintf(stderr, "--repeat requires a positive integer\n");
                return 2;
            }
        } else if (ref_path.empty() && !a.starts_with("--")) {
            ref_path = a;
        } else {
            std::fprintf(stderr, "unexpected argument: %s\n", a.c_str());
            return 2;
        }
    }
    std::ifstream ifs(argv[3], std::ios::binary);
    std::vector<uint8_t> img((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (img.empty()) {
        std::fprintf(stderr, "cannot read %s\n", argv[3]);
        return 2;
    }

    xe2::L0Runtime rt(0);
    auto t0 = std::chrono::steady_clock::now();
    xe2::NemoChonkVisionEncoder enc(rt, argv[2], argv[1], vram,
                                     repeat ? 0 : xe2::Qwen4ImageCache::default_capacity_bytes);
    auto t1 = std::chrono::steady_clock::now();
    std::printf("load: %.1f s | residency=%s | device %.2f GiB | host %.2f GiB\n",
                std::chrono::duration<double>(t1 - t0).count(), vram ? "vram" : "ram",
                enc.device_weight_bytes() / 1073741824.0, enc.host_weight_bytes() / 1073741824.0);

    const auto planned = xe2::NemoChonkVisionEncoder::planned_vram_bytes(enc.config(), vram, enc.packed_weights());
    constexpr double mib = 1048576.0;
    std::printf("weights=%s prefetch=%s planned=%.2f MiB device=%.2f MiB host=%.2f MiB\n",
                enc.packed_weights() ? "exl3-6" : "bf16", enc.async_prefetch() ? "bcs" : "off",
                planned / mib, enc.device_weight_bytes() / mib, enc.host_weight_bytes() / mib);
    if (planned < enc.device_weight_bytes() || (vram && (enc.host_weight_bytes() || enc.async_prefetch()))) {
        std::fprintf(stderr, "FAIL: vision residency or capacity mismatch\n");
        return 1;
    }
    int gh = 0, gw = 0, nt = 0;
    std::string err;
    if (!enc.probe_image(img.data(), img.size(), gh, gw, nt, err)) {
        std::fprintf(stderr, "probe failed: %s\n", err.c_str());
        return 1;
    }
    auto encode = [&] { return enc.encode_image(img.data(), img.size()); };
    std::barrier start(2);
    std::future<xe2::NcImageEmbeds> peer;
    if (!repeat) {
        peer = std::async(std::launch::async, [&] {
            start.arrive_and_wait();
            return encode();
        });
        start.arrive_and_wait();
    }
    t0 = std::chrono::steady_clock::now();
    const auto e = encode();
    t1 = std::chrono::steady_clock::now();
    std::printf("encode: %dx%d tokens (%d patches) in %.1f ms\n", e.cols, e.rows, gh * gw,
                std::chrono::duration<double, std::milli>(t1 - t0).count());
    if (!e.embeds_bf16) return 1;
    const auto& embeds = *e.embeds_bf16;
    if (repeat) {
        for (int i = 1; i < repeat; ++i) {
            t0 = std::chrono::steady_clock::now();
            const auto again = encode();
            t1 = std::chrono::steady_clock::now();
            std::printf("encode #%d: %.1f ms\n", i + 1, std::chrono::duration<double, std::milli>(t1 - t0).count());
            if (!again.embeds_bf16 || again.embeds_bf16 == e.embeds_bf16 || *again.embeds_bf16 != embeds) {
                std::fprintf(stderr, "FAIL: uncached encode %d did not reproduce embeddings independently\n", i + 1);
                return 1;
            }
        }
        const auto stats = enc.image_cache_stats();
        if (stats.entries || stats.bytes || stats.hits || stats.misses || stats.evictions) {
            std::fprintf(stderr, "FAIL: disabled image cache retained data or counted lookups\n");
            return 1;
        }
    } else {
        auto same = [&](const xe2::NcImageEmbeds& other) {
            return e.embeds_bf16 == other.embeds_bf16 && e.rows == other.rows &&
                   e.cols == other.cols;
        };
        const auto other = peer.get();
        const auto cold = enc.image_cache_stats();
        // Both callers can initially miss. The lock recheck must not count another lookup.
        if (!same(other) || cold.misses == 0 || cold.hits + cold.misses != 2 || cold.entries != 1 ||
            cold.bytes != embeds.capacity() * sizeof(uint16_t) || cold.evictions != 0) {
            std::fprintf(stderr, "FAIL: concurrent image requests did not share one cache entry\n");
            return 1;
        }
        const auto hit = encode();
        const auto warm = enc.image_cache_stats();
        if (!same(hit) || warm.hits != cold.hits + 1 || warm.misses != cold.misses) {
            std::fprintf(stderr, "FAIL: image cache did not reuse the original embeddings\n");
            return 1;
        }
    }
    const int T = enc.config().text_dim;
    if (e.rows * e.cols != nt || (int)embeds.size() != nt * T) {
        std::fprintf(stderr, "FAIL: probe/encode token count mismatch\n");
        return 1;
    }
    double mabs = 0;
    bool finite = true;
    for (uint16_t b : embeds) {
        const float v = xe2::ncv::bf16_to_f32(b);
        finite = finite && std::isfinite(v);
        mabs += std::fabs(v);
    }
    std::printf("mean|x| = %.5f finite=%d\n", mabs / embeds.size(), (int)finite);
    if (!finite) return 1;
    if (!expected.empty()) {
        // Read before writing the dump, even when both paths are the same.
        std::ifstream input(expected, std::ios::binary);
        std::vector<uint16_t> ref(embeds.size());
        if (!enc.packed_weights() || !input.read(reinterpret_cast<char*>(ref.data()), ref.size() * sizeof(uint16_t)) ||
            input.peek() != std::char_traits<char>::eof() || ref != embeds) {
            std::fprintf(stderr, "FAIL: packed execution and an exact BF16 reference match are required\n");
            return 1;
        }
        std::printf("packed vs expanded: %zu BF16 elements identical\n", ref.size());
    }
    {
        std::ofstream o(std::string(argv[3]) + ".xe_embeds.bin", std::ios::binary);
        o.write(reinterpret_cast<const char*>(embeds.data()), (std::streamsize)(embeds.size() * 2));
    }
    if (ref_path.empty()) return 0;

    std::ifstream rf(ref_path, std::ios::binary);
    std::vector<float> ref((size_t)nt * T);
    if (!rf.read(reinterpret_cast<char*>(ref.data()), (std::streamsize)(ref.size() * 4))) {
        std::fprintf(stderr, "cannot read %zu floats from %s\n", ref.size(), ref_path.c_str());
        return 2;
    }
    double min_cos = 1.0, sum_cos = 0.0, max_rel = 0.0;
    std::vector<double> all_cos;
    for (int t = 0; t < nt; ++t) {
        double dot = 0, na = 0, nb = 0, nd = 0;
        for (int d = 0; d < T; ++d) {
            const double a = xe2::ncv::bf16_to_f32(embeds[(size_t)t * T + d]), b = ref[(size_t)t * T + d];
            dot += a * b;
            na += a * a;
            nb += b * b;
            nd += (a - b) * (a - b);
        }
        const double cs = dot / std::sqrt(na * nb + 1e-30);
        min_cos = std::min(min_cos, cs);
        all_cos.push_back(cs);
        sum_cos += cs;
        max_rel = std::max(max_rel, std::sqrt(nd / (nb + 1e-30)));
    }
    const double mean_cos = sum_cos / nt;
    std::nth_element(all_cos.begin(), all_cos.begin() + nt / 2, all_cos.end());
    const double median_cos = all_cos[(size_t)nt / 2];
    std::printf("vs reference: cos median %.5f mean %.5f min %.5f | max rel L2 err %.4f\n", median_cos, mean_cos,
                min_cos, max_rel);
    const bool ok = median_cos >= 0.995 && mean_cos >= 0.95;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
