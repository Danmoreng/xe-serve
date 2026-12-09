// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU A/B test for --vision-residency (Issue #81).
//
// On one device it checks that:
//   1. the default (vram) and the ram encoder give bit-identical merger outputs and debug activations for the same
//      weights and input, over three seeds and six patch grids, including grids that are not multiples of a kernel tile;
//   2. the ram encoder allocates no VRAM for its weights and holds no VRAM between encodes, and that its VRAM during
//      an encode reaches exactly the planner's number;
//   3. the ram encoder gives the same output for the same input before and after every other encode, so no encode
//      wrote into the host copy of the weights;
//   4. a file that differs in one weight gives a different output (the comparison of check 1 can fail);
//   5. both residencies agree on a real image file through encode_image();
//   6. host-to-device bandwidth of imported pages against a Level Zero host allocation;
//   7. the encode time of both residencies, interleaved A,B / B,A six times.
//
// It needs the 333-tensor BF16 vision file that tests/make_synth_vision_weights.py writes (or a real one).
//   cmake --build build -j4 --target test_qwen4_vision_residency_gpu
//   build/test_qwen4_vision_residency_gpu <kernel_dir> <vision.safetensors> <device> <pci_bdf> <perturbed.safetensors> [image.png fixture_out]
// The last two arguments write the reference fixture that `xe-serve --verify-vision <image.png> <fixture_out>`
// reads. The test stops before it allocates anything unless the device reports the given PCI address.
#include "l0_runtime.hpp"
#include "qwen4_vision.hpp"
#include "qwen4_vision_residency.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const std::string& name) {
    if (ok) std::printf("[PASS] %s\n", name.c_str());
    else {
        std::printf("[FAIL] %s\n", name.c_str());
        ++g_failures;
    }
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

struct Outputs {
    std::vector<uint16_t> merged_bf16; // [tokens * out_hidden_size]: the bits the decoder scatters into the prompt
    std::vector<float> after_pe;       // [patches * hidden] after the position embedding, before block 0
    std::vector<float> after_b0;       // [patches * hidden] after block 0
};

Outputs encode(xe2::Qwen4VisionEncoder& enc, const std::vector<uint16_t>& patches, int grid_h, int grid_w) {
    Outputs out;
    enc.encode_patches(patches.data(), grid_h, grid_w, out.merged_bf16, &out.after_pe, &out.after_b0);
    return out;
}

// Deterministic input in [-1, 1): the range of the normalized pixels the encoder sees for a real image.
std::vector<uint16_t> make_patches(int grid_h, int grid_w, uint32_t seed) {
    const size_t n = (size_t)grid_h * (size_t)grid_w * 1536u;
    std::vector<uint16_t> patches(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) patches[i] = xe2::vision::f32_to_bf16_host(uniform(rng));
    return patches;
}

template <class T>
size_t count_diff(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size()) + 1;
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++n;
    }
    return n;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// Mean and standard deviation of BF16 values, to show the activations are neither zero nor saturated.
void print_stats(const char* what, const std::vector<uint16_t>& bf16) {
    double sum = 0.0, sum_sq = 0.0;
    for (uint16_t b : bf16) {
        const double x = xe2::vision::bf16_to_f32_host(b);
        sum += x;
        sum_sq += x * x;
    }
    const double n = (double)bf16.size();
    const double mean = sum / n;
    std::printf("  %s: %zu values, mean %.5f, std %.5f\n", what, bf16.size(), mean, std::sqrt(std::max(0.0, sum_sq / n - mean * mean)));
}

struct Shape {
    int gh, gw;
    const char* what;
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 6 || argc > 8) {
        std::printf("usage: %s <kernel_dir> <vision.safetensors> <device> <pci_bdf> <perturbed.safetensors> [image.png fixture_out]\n", argv[0]);
        return 2;
    }
    const std::string kernel_dir = argv[1];
    const std::string weights = argv[2];
    const std::string want_bdf = argv[4];
    const std::string perturbed = argv[5];

    // The device must be the one the caller named: nothing is allocated before this check passes.
    xe2::L0Runtime l0(std::atoi(argv[3]));
    ze_pci_ext_properties_t pci{};
    pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
    char bdf[32] = "unknown";
    if (zeDevicePciGetPropertiesExt(l0.device_, &pci) == ZE_RESULT_SUCCESS) {
        std::snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.%x", pci.address.domain, pci.address.bus, pci.address.device, pci.address.function);
    }
    std::printf("[vision-residency-gpu] device %s: %s (%s, %.2f GiB)\n", bdf, l0.device_name_.c_str(), l0.arch_tag_.c_str(),
                (double)l0.total_vram_bytes_ / 1073741824.0);
    if (want_bdf != bdf) {
        std::printf("[FAIL] device %s reports PCI %s, not %s: stopping before any allocation\n", argv[3], bdf, want_bdf.c_str());
        return 1;
    }

    const xe2::Qwen4VisionConfig cfg; // the default values are the geometry of the 333-tensor file
    const xe2::vision::HostWeightLayout layout = xe2::vision::plan_host_weights(cfg);
    const uint64_t base_bytes = l0.alloc_device_bytes_;
    const auto mib = [](uint64_t bytes) { return (double)bytes / 1048576.0; };

    // ---- Construction ----
    const double t0 = now_ms();
    xe2::Qwen4VisionEncoder dev(l0, kernel_dir, weights, "", xe2::VisionWeightResidency::Device);
    const double dev_load_ms = now_ms() - t0;
    const uint64_t dev_weight_vram = l0.alloc_device_bytes_ - base_bytes;
    const auto sum = [](const std::vector<size_t>& v) { return std::accumulate(v.begin(), v.end(), size_t{0}); };
    const uint64_t tensor_bytes = sum(xe2::vision::stem_tensor_bytes(cfg)) + (uint64_t)cfg.depth * sum(xe2::vision::block_tensor_bytes(cfg)) +
                                  sum(xe2::vision::merger_tensor_bytes(cfg));
    const uint64_t rope_table_bytes = (uint64_t)(cfg.head_dim / 4) * sizeof(float);
    std::printf("[vram] load %.0f ms: %.1f MiB of weight VRAM (%llu B), %.1f MiB in host RAM\n", dev_load_ms, mib(dev_weight_vram),
                (unsigned long long)dev_weight_vram, mib(dev.host_weight_bytes()));
    check(dev.residency() == xe2::VisionWeightResidency::Device && dev.host_weight_bytes() == 0, "vram: default encoder keeps no host copy");
    check(dev_weight_vram == tensor_bytes + rope_table_bytes, "vram: weight VRAM equals the 333 tensors plus the RoPE table");

    const double t1 = now_ms();
    xe2::Qwen4VisionEncoder ram(l0, kernel_dir, weights, "", xe2::VisionWeightResidency::HostRam);
    const double ram_load_ms = now_ms() - t1;
    const uint64_t ram_weight_vram = l0.alloc_device_bytes_ - base_bytes - dev_weight_vram;
    std::printf("[ram]  load %.0f ms: %.1f MiB of weight VRAM (%llu B), %.1f MiB in host RAM (%llu B), arena %.1f MiB\n", ram_load_ms,
                mib(ram_weight_vram), (unsigned long long)ram_weight_vram, mib(ram.host_weight_bytes()),
                (unsigned long long)ram.host_weight_bytes(), mib(layout.arena_bytes));
    check(ram.residency() == xe2::VisionWeightResidency::HostRam && ram_weight_vram == 0, "ram: construction puts no weight VRAM on the device");
    check(ram.host_weight_bytes() == layout.total_bytes, "ram: host copy has the planned size");
    check(ram.transient_vram_bytes() == 0 && ram.transient_vram_peak_bytes() == 0, "ram: nothing transient before the first encode");
    std::printf("VRAM before/after: %.1f MiB -> %.1f MiB of weight VRAM\n", mib(dev_weight_vram), mib(ram_weight_vram));

    // ---- Bit-exact A/B over seeds and grids ----
    const Shape shapes[] = {{16, 16, "256 patches"}, {32, 32, "1024 patches"}, {64, 64, "4096 patches"},
                            {18, 30, "540 patches, not tile aligned"}, {128, 86, "11008 patches, not tile aligned"},
                            {128, 128, "16384 patches, the largest default image"}};
    uint64_t expected_peak = 0;
    Outputs first_dev, first_ram;
    for (const Shape& s : shapes) {
        for (uint32_t seed : {1u, 2u, 3u}) {
            const std::vector<uint16_t> patches = make_patches(s.gh, s.gw, seed);
            const Outputs a = encode(dev, patches, s.gh, s.gw);
            const uint64_t before = l0.alloc_device_bytes_;
            const Outputs b = encode(ram, patches, s.gh, s.gw);
            const size_t tokens = (size_t)(s.gh / 2) * (size_t)(s.gw / 2);
            const size_t n = (size_t)s.gh * (size_t)s.gw;
            const bool sized = a.merged_bf16.size() == tokens * (size_t)cfg.out_hidden_size && b.merged_bf16.size() == a.merged_bf16.size() &&
                               a.after_pe.size() == n * (size_t)cfg.hidden_size && a.after_b0.size() == a.after_pe.size() &&
                               b.after_pe.size() == a.after_pe.size() && b.after_b0.size() == a.after_b0.size();
            const size_t d_m = count_diff(a.merged_bf16, b.merged_bf16);
            const size_t d_pe = count_diff(a.after_pe, b.after_pe);
            const size_t d_b0 = count_diff(a.after_b0, b.after_b0);
            const std::string tag = std::string(s.what) + ", seed " + std::to_string(seed);
            check(sized && d_m == 0 && d_pe == 0 && d_b0 == 0, "bit-exact vram against ram: " + tag);
            if (!sized || d_m || d_pe || d_b0) {
                std::printf("  sizes %zu %zu %zu %zu %zu %zu, differing: merged %zu, after_pe %zu, after_b0 %zu\n",
                            a.merged_bf16.size(), b.merged_bf16.size(), a.after_pe.size(), b.after_pe.size(), a.after_b0.size(), b.after_b0.size(),
                            d_m, d_pe, d_b0);
            }
            check(all_finite(a.after_pe) && all_finite(a.after_b0), "activations are finite: " + tag);
            check(l0.alloc_device_bytes_ == before && ram.transient_vram_bytes() == 0, "ram: no VRAM held after the encode: " + tag);
            expected_peak = std::max(expected_peak, (uint64_t)layout.arena_bytes + rope_table_bytes +
                                                   xe2::vision::plan_scratch(cfg, s.gh * s.gw).total_bytes());
            check(ram.transient_vram_peak_bytes() == expected_peak, "ram: transient peak equals arena + RoPE table + scratch: " + tag);
            if (seed == 1) {
                std::printf("[A/B] %s: %zu merged tokens\n", s.what, tokens);
                print_stats("merged", a.merged_bf16);
            }
            if (seed == 1 && s.gh == 32 && s.gw == 32) {
                first_dev = a;
                first_ram = b;
            }
        }
    }
    std::printf("transient VRAM of the ram encode at the largest image: %.1f MiB (reserve for the auto-sizers %.1f MiB)\n",
                mib(ram.transient_vram_peak_bytes()), mib(xe2::vision::vision_transient_vram_bytes(cfg)));
    check(ram.transient_vram_peak_bytes() < dev_weight_vram, "ram: even the peak needs less VRAM than the resident weights");

    // ---- The host copy is never written: the first input still gives the first output ----
    {
        const Outputs again = encode(ram, make_patches(32, 32, 1), 32, 32);
        check(count_diff(again.merged_bf16, first_ram.merged_bf16) == 0 && count_diff(again.after_b0, first_ram.after_b0) == 0,
              "ram: the same input gives the same output after every other encode (host copy intact)");
    }

    // ---- Negative control: one changed weight must change the output ----
    {
        const std::vector<uint16_t> patches = make_patches(32, 32, 1);
        xe2::Qwen4VisionEncoder bad_ram(l0, kernel_dir, perturbed, "", xe2::VisionWeightResidency::HostRam);
        xe2::Qwen4VisionEncoder bad_dev(l0, kernel_dir, perturbed, "", xe2::VisionWeightResidency::Device);
        const Outputs br = encode(bad_ram, patches, 32, 32);
        const Outputs bd = encode(bad_dev, patches, 32, 32);
        const size_t pe = count_diff(br.after_pe, first_dev.after_pe);
        const size_t b0 = count_diff(br.after_b0, first_dev.after_b0);
        const size_t m = count_diff(br.merged_bf16, first_dev.merged_bf16);
        std::printf("negative control: differing values after the change: after_pe %zu, after_b0 %zu of %zu, merged %zu of %zu\n",
                    pe, b0, br.after_b0.size(), m, br.merged_bf16.size());
        check(pe == 0, "negative control: block 0's MLP weight cannot change the activation before block 0");
        check(b0 > 0 && m > 0, "negative control: the changed weight changes the output, so the bit-exact comparison can fail");
        check(count_diff(br.merged_bf16, bd.merged_bf16) == 0 && count_diff(br.after_b0, bd.after_b0) == 0,
              "bit-exact vram against ram: the changed weights too");
    }

    // ---- Image path and the --verify-vision fixture ----
    if (argc >= 7) {
        std::ifstream ifs(argv[6], std::ios::binary);
        if (!ifs) {
            std::printf("[FAIL] cannot open %s\n", argv[6]);
            return 1;
        }
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        int gh_a = 0, gw_a = 0, gh_b = 0, gw_b = 0;
        std::vector<uint16_t> embeds_a, embeds_b;
        std::string err;
        const double ti = now_ms();
        const bool ok_a = dev.encode_image(bytes.data(), bytes.size(), gh_a, gw_a, embeds_a, err);
        const double dev_image_ms = now_ms() - ti;
        const double tj = now_ms();
        const bool ok_b = ram.encode_image(bytes.data(), bytes.size(), gh_b, gw_b, embeds_b, err);
        const double ram_image_ms = now_ms() - tj;
        const size_t d = count_diff(embeds_a, embeds_b);
        std::printf("[image] %s: grid %dx%d, %zu values, encode_image first call vram %.1f ms, ram %.1f ms\n", argv[6], gh_a, gw_a,
                    embeds_a.size(), dev_image_ms, ram_image_ms);
        check(ok_a && ok_b && gh_a == gh_b && gw_a == gw_b && d == 0, "bit-exact vram against ram: encode_image on the PNG");
        if (argc == 8) {
            // Same layout as run_verify_vision_ref() in src/main.cpp reads.
            int src_w = 0, src_h = 0, dst_h = 0, dst_w = 0, gh = 0, gw = 0;
            std::vector<uint8_t> rgb, resized;
            std::vector<uint16_t> patches_bf16;
            std::vector<float> patches_f32;
            std::ofstream ofs(argv[7], std::ios::binary | std::ios::trunc);
            if (!ofs || !xe2::vision::decode_image_rgb(bytes.data(), bytes.size(), src_w, src_h, rgb, err) ||
                !xe2::vision::smart_resize(src_h, src_w, dev.cfg_.patch_size * dev.cfg_.spatial_merge_size,
                                           dev.cfg_.min_pixels, dev.cfg_.max_pixels, dst_h, dst_w, err)) {
                std::printf("[FAIL] fixture: %s\n", err.c_str());
                return 1;
            }
            xe2::vision::resize_rgb_bicubic(rgb.data(), src_w, src_h, dst_w, dst_h, resized);
            xe2::vision::build_vision_patches_bf16(resized.data(), dst_h, dst_w, dev.cfg_, gh, gw, patches_bf16, &patches_f32);
            const Outputs o = encode(dev, patches_bf16, gh, gw);
            std::vector<float> merged(o.merged_bf16.size());
            for (size_t i = 0; i < merged.size(); ++i) merged[i] = xe2::vision::bf16_to_f32_host(o.merged_bf16[i]);
            const int32_t hdr[5] = {gh, gw, gh * gw, (gh / 2) * (gw / 2), dev.cfg_.out_hidden_size};
            ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            const std::vector<const std::vector<float>*> arrays{&patches_f32, &o.after_pe, &o.after_b0, &merged};
            for (const std::vector<float>* v : arrays) {
                ofs.write(reinterpret_cast<const char*>(v->data()), (std::streamsize)(v->size() * sizeof(float)));
            }
            std::printf("wrote %s: grid %dx%d\n", argv[7], gh, gw);
            if (!ofs) {
                std::printf("[FAIL] fixture: could not write %s\n", argv[7]);
                return 1;
            }
        }
    }

    // ---- Host-to-device bandwidth of the two host memory kinds ----
    {
        const size_t bytes = layout.arena_bytes;
        void* dst = l0.alloc_device(bytes, 4096);
        auto probe = [&](const char* what, void* src) {
            std::memset(src, 0x5A, bytes);
            std::vector<double> ms;
            for (int i = 0; i < 24; ++i) {
                const double t = now_ms();
                l0.h2d(dst, src, bytes);
                l0.sync();
                ms.push_back(now_ms() - t);
            }
            std::printf("[h2d] %s: %.1f MiB in %.3f ms median (%.3f..%.3f ms), %.1f GB/s\n", what, mib(bytes), median(ms),
                        *std::min_element(ms.begin(), ms.end()), *std::max_element(ms.begin(), ms.end()),
                        (double)bytes / (median(ms) * 1e6));
        };
        if (void* imported = l0.alloc_imported_host(bytes)) {
            probe("imported pages      ", imported);
            l0.free_imported_host(imported);
        } else {
            std::printf("[h2d] imported host pages are unavailable on this driver\n");
        }
        void* host = l0.alloc_host(bytes, 4096);
        probe("Level Zero host mem ", host);
        l0.free_host(host);
        l0.free_device(dst, bytes);
    }

    // ---- Interleaved timing: A = vram, B = ram, order A,B / B,A six times ----
    for (const Shape& s : {Shape{32, 32, "1024 patches"}, Shape{64, 64, "4096 patches"}}) {
        const std::vector<uint16_t> patches = make_patches(s.gh, s.gw, 7);
        std::vector<uint16_t> sink;
        for (int i = 0; i < 3; ++i) {
            dev.encode_patches(patches.data(), s.gh, s.gw, sink);
            ram.encode_patches(patches.data(), s.gh, s.gw, sink);
        }
        std::vector<double> a_ms, b_ms;
        for (int round = 0; round < 6; ++round) {
            for (int k = 0; k < 2; ++k) {
                const bool is_a = (k == 0) == (round % 2 == 0);
                const double t = now_ms();
                if (is_a) dev.encode_patches(patches.data(), s.gh, s.gw, sink);
                else ram.encode_patches(patches.data(), s.gh, s.gw, sink);
                (is_a ? a_ms : b_ms).push_back(now_ms() - t);
            }
        }
        // Change between the first and the last six samples of one residency.
        const auto drift = [](const std::vector<double>& v) {
            const double first = median(std::vector<double>(v.begin(), v.begin() + 6));
            return 100.0 * (median(std::vector<double>(v.end() - 6, v.end())) - first) / first;
        };
        std::printf("[time] %s, 12 samples each: vram %.2f ms median (%.2f..%.2f), ram %.2f ms median (%.2f..%.2f), ram/vram %.2fx, drift vram %+.1f%% ram %+.1f%%\n",
                    s.what, median(a_ms), *std::min_element(a_ms.begin(), a_ms.end()), *std::max_element(a_ms.begin(), a_ms.end()),
                    median(b_ms), *std::min_element(b_ms.begin(), b_ms.end()), *std::max_element(b_ms.begin(), b_ms.end()),
                    median(b_ms) / median(a_ms), drift(a_ms), drift(b_ms));
    }

    std::printf(g_failures ? "vision residency GPU test: %d FAILED check(s)\n" : "vision residency GPU test: all checks passed\n", g_failures);
    return g_failures ? 1 : 0;
}
