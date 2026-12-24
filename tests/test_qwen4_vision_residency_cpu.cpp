// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only validation for the Qwen4 vision weight-residency planner (--vision-residency vram|ram).
// No GPU, no Level Zero headers: the planner is pure arithmetic over Qwen4VisionConfig.
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_vision_residency_cpu.cpp -o /tmp/test_vision_residency_cpu
//   /tmp/test_vision_residency_cpu
#include "qwen4_vision_residency.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& name) {
    if (ok) std::printf("[PASS] %s\n", name.c_str());
    else {
        std::printf("[FAIL] %s\n", name.c_str());
        ++failures;
    }
}

// True when `fn` throws std::runtime_error (or a subclass) whose text contains `needle`.
template <class Fn>
bool throws_saying(Fn&& fn, const std::string& needle) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    } catch (...) {
        return false;
    }
}

xe2::VisionResidencyInput supported() {
    xe2::VisionResidencyInput in;
    in.weights_found = true;
    in.model_supports_vision = true;
    in.model_type = "qwen4_moe";
    return in;
}

void test_parser() {
    using xe2::VisionWeightResidency;
    check(xe2::parse_vision_residency("auto", "--vision-residency") == VisionWeightResidency::Auto,
          "parser: auto selects automatic residency");
    check(xe2::parse_vision_residency("vram", "--vision-residency") == VisionWeightResidency::Device,
          "parser: vram selects device residency");
    check(xe2::parse_vision_residency("ram", "--vision-residency") == VisionWeightResidency::HostRam,
          "parser: ram selects host-RAM residency");
    check(xe2::parse_vision_residency("cpu", "--vision-residency") == VisionWeightResidency::Cpu,
          "parser: cpu selects CPU residency");
    check(std::string(xe2::vision_residency_name(VisionWeightResidency::Cpu)) == "cpu",
          "parser: cpu name round-trip");
    check(std::string(xe2::vision_residency_name(VisionWeightResidency::Device)) == "vram" &&
              std::string(xe2::vision_residency_name(VisionWeightResidency::HostRam)) == "ram" &&
              std::string(xe2::vision_residency_name(VisionWeightResidency::Auto)) == "auto",
          "parser: residency names round-trip to the accepted spellings");
    for (const char* bad : {"", "VRAM", "RAM", "AUTO", " ram", "ram ", "host", "pinned", "nvme", "vram,ram"}) {
        check(throws_saying([&] { xe2::parse_vision_residency(bad, "--vision-residency"); }, "--vision-residency must be auto, vram, ram or cpu"),
              std::string("parser fail-closed: rejects '") + bad + "'");
    }
    check(throws_saying([] { xe2::parse_vision_residency("nvme", "--vision-residency"); }, "(got 'nvme')"),
          "parser fail-closed: the error names the rejected value");
}

void test_resolver() {
    using xe2::VisionWeightResidency;
    // A value check reports an unexpected throw as a failure instead of aborting the rest of the suite;
    // the fail-closed checks call the resolver directly so they can observe the throw.
    const auto resolve_raw = [](const xe2::VisionResidencyInput& in) { return xe2::resolve_vision_residency(in); };
    const auto resolve = [&](const xe2::VisionResidencyInput& in) {
        try {
            return resolve_raw(in);
        } catch (const std::exception& e) {
            std::printf("[FAIL] resolver threw on a supported request: %s\n", e.what());
            ++failures;
            return VisionWeightResidency::Device;
        }
    };
    {
        check(resolve({}) == VisionWeightResidency::Device, "resolver: no vision weights leaves residency moot");
        xe2::VisionResidencyInput in = supported();
        check(resolve(in) == VisionWeightResidency::Auto, "resolver: supported auto-discovered vision defaults to auto");
        in.env = "ram";
        check(resolve(in) == VisionWeightResidency::HostRam, "resolver: XE_VISION_RESIDENCY=ram applies when the flag is absent");
        in.env = "vram";
        check(resolve(in) == VisionWeightResidency::Device, "resolver: XE_VISION_RESIDENCY=vram applies when the flag is absent");
        in.env = "";
        check(resolve(in) == VisionWeightResidency::Auto, "resolver: an empty XE_VISION_RESIDENCY means auto");
        in.env = nullptr;
        check(resolve(in) == VisionWeightResidency::Auto, "resolver: an unset XE_VISION_RESIDENCY means auto");
        in.env = "vram";
        in.flag_given = true;
        in.flag_value = "ram";
        in.env = "vram";
        check(resolve(in) == VisionWeightResidency::HostRam, "resolver: the flag wins over the environment (ram over vram)");
        in.flag_value = "vram";
        in.env = "ram";
        check(resolve(in) == VisionWeightResidency::Device, "resolver: the flag wins over the environment (vram over ram)");
    }
    {
        xe2::VisionResidencyInput in = supported();
        in.flag_given = true;
        in.flag_value = "ram";
        check(resolve(in) == VisionWeightResidency::HostRam, "resolver: --vision-residency ram on a Qwen4 model with weights is accepted");
        in.flag_value = "vram";
        check(resolve(in) == VisionWeightResidency::Device, "resolver: --vision-residency vram is accepted");
        in.flag_value = "auto";
        check(resolve(in) == VisionWeightResidency::Auto, "resolver: --vision-residency auto is accepted");
    }
    {
        xe2::VisionResidencyInput in = supported();
        in.flag_given = true;
        in.flag_value = "ram";
        in.no_vision = true;
        check(throws_saying([&] { resolve_raw(in); }, "cannot combine with --no-vision"),
              "resolver fail-closed: --vision-residency with --no-vision is rejected");
        in.flag_value = "vram";
        check(throws_saying([&] { resolve_raw(in); }, "cannot combine with --no-vision"),
              "resolver fail-closed: --vision-residency vram with --no-vision is rejected too");
    }
    {
        xe2::VisionResidencyInput in = supported();
        in.flag_given = true;
        in.flag_value = "ram";
        in.model_supports_vision = false;
        in.model_type = "gemma4";
        check(throws_saying([&] { resolve_raw(in); }, "needs a Qwen4, NemoChonk or Muse Glimmer vision checkpoint (got model_type=gemma4)"),
              "resolver fail-closed: the flag on a model that cannot host vision names the model type");
        in.weights_found = false;
        check(throws_saying([&] { resolve_raw(in); }, "needs a Qwen4, NemoChonk or Muse Glimmer vision checkpoint"),
              "resolver fail-closed: an unsupported model is reported before missing weights");
    }
    {
        xe2::VisionResidencyInput in = supported();
        in.flag_given = true;
        in.flag_value = "ram";
        in.weights_found = false;
        check(throws_saying([&] { resolve_raw(in); }, "needs vision weights"),
              "resolver fail-closed: the flag without vision weights is rejected");
    }
    {
        xe2::VisionResidencyInput in = supported();
        in.flag_given = true;
        in.flag_value = "nvme";
        check(throws_saying([&] { resolve_raw(in); }, "--vision-residency must be auto, vram, ram or cpu (got 'nvme')"),
              "resolver fail-closed: an unknown flag value is rejected");
    }
    {
        // The environment is a default, not a request: it is ignored where vision cannot load.
        xe2::VisionResidencyInput in = supported();
        in.env = "nvme";
        check(throws_saying([&] { resolve_raw(in); }, "XE_VISION_RESIDENCY must be auto, vram, ram or cpu (got 'nvme')"),
              "resolver fail-closed: an unknown environment value is rejected when vision is on");
        in.no_vision = true;
        check(resolve(in) == VisionWeightResidency::Device,
              "resolver: --no-vision turns vision off without reading the environment");
        in.no_vision = false;
        in.weights_found = false;
        check(resolve(in) == VisionWeightResidency::Device,
              "resolver: a bad environment value is moot when no weights can be loaded");
        in.weights_found = true;
        in.model_supports_vision = false;
        in.model_type = "llama";
        check(resolve(in) == VisionWeightResidency::Device,
              "resolver: a bad environment value is moot on a model without vision");
        in.model_supports_vision = true;
        in.env = "ram";
        in.weights_found = false;
        check(resolve(in) == VisionWeightResidency::Device,
              "resolver: XE_VISION_RESIDENCY=ram configures nothing when no weights are found");
        in.flag_given = true;
        in.flag_value = "ram";
        check(throws_saying([&] { resolve_raw(in); }, "needs vision weights"),
              "resolver fail-closed: the flag is a request and needs weights");
    }
}

void test_geometry_gate() {
    const xe2::Qwen4VisionConfig ok;
    bool accepted = true;
    try { xe2::vision::check_supported_geometry(ok); } catch (...) { accepted = false; }
    check(accepted, "geometry: the default Qwen4 vision_config is supported");
    struct Variant { const char* name; xe2::Qwen4VisionConfig cfg; };
    std::vector<Variant> bad;
    auto add = [&](const char* name, auto mutate) { xe2::Qwen4VisionConfig c; mutate(c); bad.push_back({name, c}); };
    add("hidden_size 1153", [](auto& c) { c.hidden_size = 1153; });
    add("num_heads 8", [](auto& c) { c.num_heads = 8; c.head_dim = 144; });
    add("head_dim 64", [](auto& c) { c.head_dim = 64; });
    add("patch_size 14", [](auto& c) { c.patch_size = 14; });
    add("spatial_merge_size 1", [](auto& c) { c.spatial_merge_size = 1; });
    add("temporal_patch_size 1", [](auto& c) { c.temporal_patch_size = 1; });
    add("out_hidden_size 1024", [](auto& c) { c.out_hidden_size = 1024; });
    add("num_position_embeddings 2305", [](auto& c) { c.num_position_embeddings = 2305; });
    for (const auto& v : bad) {
        const std::string label = std::string("geometry fail-closed: rejects ") + v.name;
        check(throws_saying([&] { xe2::vision::check_supported_geometry(v.cfg); }, "unsupported Qwen4 vision_config geometry"), label);
        check(throws_saying([&] { xe2::vision::plan_host_weights(v.cfg); }, "unsupported Qwen4 vision_config geometry"),
              label + " (host layout)");
        check(throws_saying([&] { xe2::vision::plan_scratch(v.cfg, 256); }, "unsupported Qwen4 vision_config geometry"),
              label + " (scratch plan)");
        check(throws_saying([&] { xe2::vision::vision_transient_vram_bytes(v.cfg); }, "unsupported Qwen4 vision_config geometry"),
              label + " (transient VRAM)");
    }
    xe2::Qwen4VisionConfig wide;
    wide.out_hidden_size = 2560; // Qwen3.8-Flash-Next vision head
    bool wide_ok = true;
    try { (void)xe2::vision::plan_host_weights(wide); } catch (...) { wide_ok = false; }
    check(wide_ok, "geometry: out_hidden_size 2560 is supported");
}

void test_host_layout() {
    using xe2::vision::HostWeightLayout;
    const xe2::Qwen4VisionConfig cfg;
    const HostWeightLayout l = xe2::vision::plan_host_weights(cfg);
    constexpr size_t D = 1152, I = 4304, E = 2304, O = 2048, P = 3 * 2 * 16 * 16;

    // Tensor bytes follow validate_vision_safetensors(): BF16 = 2 bytes per element.
    const size_t patch_w = D * P * 2;
    const size_t pos_emb = E * D * 2;
    const size_t block_weights = (3 * D * D + D * D + 2 * I * D) * 2;
    const size_t merger_fc1 = (4 * D) * (4 * D) * 2;
    const size_t merger_fc2 = O * (4 * D) * 2;
    check(patch_w == 3538944 && pos_emb == 5308416, "layout: stem tensor sizes are D*P*2 and E*D*2");
    check(block_weights == 30449664, "layout: one block holds (3DD + DD + 2ID)*2 weight bytes");
    check(merger_fc1 == 42467328 && merger_fc2 == 18874368, "layout: merger sizes are (4D)^2*2 and O*4D*2");

    check(l.stem.count() == 3 && l.block.count() == 12 && l.merger.count() == 6, "layout: 3 + 12 + 6 tensors per group");
    check(l.stem.bytes == 8849664, "layout: stem group is 8,849,664 B");
    check(l.block.bytes == 30479040, "layout: block group is 30,479,040 B (8,608 B fc1 bias padded to 8,640 B)");
    check(l.merger.bytes == 61359616, "layout: merger group is 61,359,616 B");
    check(l.blocks_offset == l.stem.bytes && l.merger_offset == l.blocks_offset + 27 * l.block.bytes &&
              l.merger_offset == 831783744,
          "layout: buffer is [stem | 27 blocks | merger]");
    check(l.total_bytes == 893143360, "layout: default host buffer is 893,143,360 B (851.8 MiB)");
    check(l.total_bytes - (patch_w + D * 2 + pos_emb) - 27 * (block_weights + 29344) -
                      (merger_fc1 + merger_fc2 + 2304 * 2 + 9216 + O * 2) == 27 * 32,
          "layout: the buffer exceeds the tensor bytes by exactly the fc1-bias padding");

    struct Off { size_t offset, bytes; };
    const Off stem[] = {{0, 3538944}, {3538944, 2304}, {3541248, 5308416}};
    const Off block[] = {{0, 2304}, {2304, 2304}, {4608, 7962624}, {7967232, 6912}, {7974144, 2654208}, {10628352, 2304},
                         {10630656, 2304}, {10632960, 2304}, {10635264, 9916416}, {20551680, 8608}, {20560320, 9916416},
                         {30476736, 2304}};
    const Off merger[] = {{0, 2304}, {2304, 2304}, {4608, 42467328}, {42471936, 9216}, {42481152, 18874368}, {61355520, 4096}};
    bool offsets_ok = true;
    auto same = [&](const xe2::vision::GroupLayout& g, const Off* want, size_t n) {
        if (g.count() != n) { offsets_ok = false; return; }
        for (size_t i = 0; i < n; ++i) {
            if (g.offset[i] != want[i].offset) offsets_ok = false;
            // Tensor i starts where tensor i-1 ends, rounded up to 64 B.
            if (i > 0 && g.offset[i] != (want[i - 1].offset + want[i - 1].bytes + 63) / 64 * 64) offsets_ok = false;
        }
    };
    same(l.stem, stem, 3);
    same(l.block, block, 12);
    same(l.merger, merger, 6);
    check(offsets_ok, "layout: tensor offsets follow the 64-byte-aligned stem/block/merger order");

    bool aligned = true;
    for (const auto* g : {&l.stem, &l.block, &l.merger})
        for (size_t o : g->offset) if (o % 64 != 0) aligned = false;
    check(aligned && l.stem_offset % 64 == 0 && l.blocks_offset % 64 == 0 && l.merger_offset % 64 == 0 &&
              l.total_bytes % 64 == 0,
          "layout: every tensor and group offset is 64-byte aligned");

    check(l.arena_bytes == l.merger.bytes && l.arena_bytes >= l.block.bytes && l.arena_bytes >= l.stem.bytes,
          "layout: the VRAM arena is the largest group (the merger)");

    check(xe2::vision::stem_tensor_names().size() == l.stem.count() &&
              xe2::vision::block_tensor_names(0).size() == l.block.count() &&
              xe2::vision::merger_tensor_names().size() == l.merger.count(),
          "layout: every planned tensor has a name");
    check(xe2::vision::block_tensor_names(0).front() == "model.visual.blocks.0.norm1.weight" &&
              xe2::vision::block_tensor_names(26).back() == "model.visual.blocks.26.mlp.linear_fc2.bias" &&
              xe2::vision::stem_tensor_names().front() == "model.visual.patch_embed.proj.weight" &&
              xe2::vision::merger_tensor_names().back() == "model.visual.merger.linear_fc2.bias",
          "layout: tensor names match the checkpoint's model.visual.* keys");

    xe2::Qwen4VisionConfig wide;
    wide.out_hidden_size = 2560;
    const HostWeightLayout wl = xe2::vision::plan_host_weights(wide);
    check(wl.merger.bytes == 66079232 && wl.total_bytes == 897862976 && wl.arena_bytes == wl.merger.bytes,
          "layout: out_hidden_size 2560 grows the merger to 66,079,232 B");
    xe2::Qwen4VisionConfig deep = cfg;
    deep.depth = 30;
    const HostWeightLayout dl = xe2::vision::plan_host_weights(deep);
    check(dl.total_bytes == l.stem.bytes + 30 * l.block.bytes + l.merger.bytes && dl.merger_offset == 923220864 &&
              dl.total_bytes == 984580480,
          "layout: depth 30 adds three block groups (merger at 923,220,864 B)");
}

void test_scratch_plan() {
    using xe2::vision::ScratchPlan;
    const xe2::Qwen4VisionConfig cfg;
    const ScratchPlan small = xe2::vision::plan_scratch(cfg, 256);
    check(small.cap == 1024 && small.total_bytes() == 36343808, "scratch: 256 patches allocate the 1,024-row floor (36,343,808 B)");
    const ScratchPlan floor = xe2::vision::plan_scratch(cfg, 1024);
    check(floor.cap == 1024 && floor.total_bytes() == small.total_bytes(), "scratch: 1,024 patches use the same plan as the floor");
    const ScratchPlan q = xe2::vision::plan_scratch(cfg, 4096);
    check(q.cap == 4096 && q.total_bytes() == 145362944, "scratch: 4,096 patches (1024x1024 image) need 145,362,944 B");
    const ScratchPlan big = xe2::vision::plan_scratch(cfg, 16384);
    check(big.cap == 16384 && big.total_bytes() == 581439488, "scratch: 16,384 patches (2048x2048 image) need 581,439,488 B");

    // 1,100 rows: the V rows and the score tiles cover the 32-row padded count, the rest 1,100 rows.
    const ScratchPlan odd = xe2::vision::plan_scratch(cfg, 1100);
    check(odd.cap == 1100 && odd.hidden == 2534400 && odd.qkv == 7603200 && odd.q == 3379200 && odd.k == 3379200 &&
              odd.mlp_mid == 9468800,
          "scratch: row-sized buffers hold exactly cap rows");
    check(odd.v == 1120 * 16 * 96 * 2 && odd.scores == 1120 * 16 * 64 * 4 && odd.probs == 1120 * 16 * 64 * 2 &&
              odd.reciprocals == 64 * 16 * 4 && odd.total_bytes() == 39225216,
          "scratch: V and the score tiles are sized by the 32-row padded count (39,225,216 B)");

    check(xe2::vision::plan_scratch(cfg, 16384).total_bytes() >
              xe2::vision::plan_scratch(cfg, 4096).total_bytes(),
          "scratch: the plan never shrinks when the image grows");
    for (int n : {0, -1, -4096}) {
        bool rejected = false;
        try { (void)xe2::vision::plan_scratch(cfg, n); } catch (const std::invalid_argument&) { rejected = true; } catch (...) {}
        check(rejected, "scratch fail-closed: rejects patch count " + std::to_string(n));
    }
}

void test_reserve() {
    using xe2::VisionWeightResidency;
    const xe2::Qwen4VisionConfig cfg;
    check(xe2::vision::max_image_patches(cfg) == 16384, "reserve: max_pixels 4,194,304 caps an image at 16,384 patches");
    check(xe2::vision::max_image_patches(cfg) * cfg.patch_size * cfg.patch_size <= cfg.max_pixels,
          "reserve: the patch cap respects max_pixels");

    // vram keeps the historical fixed reserve the auto-sizers used before the residency flag existed.
    check(xe2::vision::vision_vram_reserve_bytes(cfg, VisionWeightResidency::Device) == (1ULL << 30),
          "reserve: vram keeps the historical fixed 1 GiB");
    check(xe2::vision::vision_vram_reserve_bytes(cfg, VisionWeightResidency::Auto) == 0,
          "reserve: unresolved auto used for lazy mode reserves no startup VRAM");
    xe2::Qwen4VisionConfig small = cfg;
    small.max_pixels = 1024 * 1024;
    check(xe2::vision::vision_vram_reserve_bytes(small, VisionWeightResidency::Device) == (1ULL << 30),
          "reserve: the vram reserve does not depend on the image cap");

    const uint64_t ram = xe2::vision::vision_vram_reserve_bytes(cfg, VisionWeightResidency::HostRam);
    check(ram == 650117120 && ram == xe2::vision::vision_transient_vram_bytes(cfg),
          "reserve: ram at the default image cap reserves 650,117,120 B (620.0 MiB)");
    const uint64_t ram_small = xe2::vision::vision_vram_reserve_bytes(small, VisionWeightResidency::HostRam);
    check(ram_small == 216006656, "reserve: ram at max_pixels 1,048,576 reserves 216,006,656 B (206.0 MiB)");

    const xe2::vision::HostWeightLayout l = xe2::vision::plan_host_weights(cfg);
    const uint64_t raw = l.arena_bytes + 18 * sizeof(float) +
                         xe2::vision::plan_scratch(cfg, xe2::vision::max_image_patches(cfg)).total_bytes();
    check(ram >= raw && ram - raw < (12ULL << 21), "reserve: ram covers the unpadded arena, RoPE table and scratch");
    check(ram < (1ULL << 30) && ram_small < ram, "reserve: ram reserves less than vram, and less again for smaller images");
    check(ram % (2ULL << 20) == 0 && ram_small % (2ULL << 20) == 0, "reserve: the transient is page-rounded");
    check((1ULL << 30) - ram == 404 * (1ULL << 20) && (1ULL << 30) - ram_small == 818 * (1ULL << 20),
          "reserve: ram hands 404 MiB (default) or 818 MiB (1M pixels) back to the auto-sizers");

    bool monotone = true;
    uint64_t previous = 0;
    for (int mp = 65536; mp <= 16777216; mp *= 2) {
        xe2::Qwen4VisionConfig c = cfg;
        c.max_pixels = mp;
        const uint64_t r = xe2::vision::vision_transient_vram_bytes(c);
        if (r < previous) monotone = false;
        previous = r;
    }
    check(monotone, "reserve: the transient never shrinks when XE_VISION_MAX_PIXELS grows");
}


void test_auto_lazy_policy() {
    using xe2::VisionWeightResidency;
    constexpr uint64_t gib = 1ULL << 30;
    check(xe2::vision_lazy(VisionWeightResidency::Auto, false, 16 * gib), "lazy policy: exactly 16 GiB is lazy");
    check(xe2::vision_lazy(VisionWeightResidency::Auto, false, 16 * gib - 1), "lazy policy: below 16 GiB is lazy");
    check(!xe2::vision_lazy(VisionWeightResidency::Auto, false, 16 * gib + 1), "lazy policy: above 16 GiB resolves to device");
    check(!xe2::vision_lazy(VisionWeightResidency::Auto, false, 0), "lazy policy: unknown VRAM resolves to device");
    check(!xe2::vision_lazy(VisionWeightResidency::Auto, true, 12 * gib), "lazy policy: explicit vision/image resolves to device");
    check(!xe2::vision_lazy(VisionWeightResidency::Device, false, 12 * gib) &&
              !xe2::vision_lazy(VisionWeightResidency::HostRam, false, 12 * gib),
          "lazy policy: explicit vram/ram residency is unchanged");
}

void test_lazy_on_demand() {
    int constructed = 0;
    int object = 7;
    int* ready = nullptr;
    auto factory = [&] {
        ++constructed;
        ready = &object;
        return ready;
    };
    check(xe2::lazy_on_demand<int>(ready, false, factory) == nullptr && constructed == 0,
          "lazy helper: a text-only session creates no encoder");
    check(xe2::lazy_on_demand<int>(ready, true, factory) == &object && constructed == 1,
          "lazy helper: the first image creates the encoder");
    check(xe2::lazy_on_demand<int>(ready, true, factory) == &object && constructed == 1,
          "lazy helper: the second image reuses the one encoder");
}

void test_copy_host_weights() {
    const xe2::Qwen4VisionConfig cfg;
    const xe2::vision::HostWeightLayout l = xe2::vision::plan_host_weights(cfg);

    // A fake checkpoint: tensor i is filled with the tag byte i, so the buffer shows where each tensor landed.
    std::vector<std::string> names = xe2::vision::stem_tensor_names();
    std::vector<size_t> sizes = xe2::vision::stem_tensor_bytes(cfg);
    const std::vector<size_t> block_sizes = xe2::vision::block_tensor_bytes(cfg);
    for (int b = 0; b < cfg.depth; ++b) {
        const auto n = xe2::vision::block_tensor_names(b);
        names.insert(names.end(), n.begin(), n.end());
        sizes.insert(sizes.end(), block_sizes.begin(), block_sizes.end());
    }
    const auto mn = xe2::vision::merger_tensor_names();
    names.insert(names.end(), mn.begin(), mn.end());
    const auto ms = xe2::vision::merger_tensor_bytes(cfg);
    sizes.insert(sizes.end(), ms.begin(), ms.end());
    check(names.size() == 333 && names.front() == "model.visual.patch_embed.proj.weight" &&
              names[2] == "model.visual.pos_embed.weight" && names[3] == "model.visual.blocks.0.norm1.weight" &&
              names[12] == "model.visual.blocks.0.mlp.linear_fc1.bias" && names[14] == "model.visual.blocks.0.mlp.linear_fc2.bias" &&
              names[15] == "model.visual.blocks.1.norm1.weight" &&
              names[3 + 26 * 12 + 11] == "model.visual.blocks.26.mlp.linear_fc2.bias" &&
              names[3 + 27 * 12] == "model.visual.merger.norm.weight" && names.back() == "model.visual.merger.linear_fc2.bias",
          "copy: the plan names all 333 tensors in checkpoint order (3 stem, 12 per block, 6 merger)");
    check(std::accumulate(sizes.begin(), sizes.end(), size_t{0}) == 893142496, "copy: the named tensors are 893,142,496 B of BF16");

    std::vector<std::string> sized, written;
    std::vector<size_t> capacity;
    // size_of: short_name measures 32 B too small and missing_name throws like SafetensorsStore::get() does for an
    // absent key. copy: tensor i is filled with the tag byte i; lying_name is written 32 B short.
    const auto index_of = [&](const std::string& name) -> size_t {
        const auto it = std::find(names.begin(), names.end(), name);
        if (it == names.end()) throw std::runtime_error("Missing tensor in safetensors: " + name);
        return (size_t)(it - names.begin());
    };
    const auto size_of = [&](const char* short_name, const char* missing_name) {
        return [&, short_name, missing_name](const std::string& name) -> size_t {
            sized.push_back(name);
            if (missing_name && name == missing_name) throw std::runtime_error("Missing tensor in safetensors: " + name);
            return sizes[index_of(name)] - (short_name && name == short_name ? 32 : 0);
        };
    };
    const auto copy = [&](const char* lying_name) {
        return [&, lying_name](const std::string& name, uint8_t* dst, size_t bytes) -> size_t {
            written.push_back(name);
            capacity.push_back(bytes);
            const size_t count = bytes - (lying_name && name == lying_name ? 32 : 0);
            std::memset(dst, (int)(index_of(name) & 0xFF), count);
            return count;
        };
    };

    // 64 poison bytes on each side of the buffer must stay untouched.
    std::vector<uint8_t> buffer(l.total_bytes + 128, 0xEE);
    uint8_t* dst = buffer.data() + 64;
    const size_t copied = xe2::vision::copy_host_weights(cfg, dst, size_of("", ""), copy(""));
    bool placed = copied == 333 && sized == names && written == names && capacity == sizes;
    auto landed = [&](size_t base, const xe2::vision::GroupLayout& g, size_t first_index) {
        for (size_t i = 0; i < g.count(); ++i) {
            const uint8_t* tensor = dst + base + g.offset[i];
            const uint8_t tag = (uint8_t)((first_index + i) & 0xFF);
            for (size_t b = 0; placed && b < sizes[first_index + i]; ++b) if (tensor[b] != tag) placed = false;
        }
    };
    landed(l.stem_offset, l.stem, 0);
    for (int b = 0; b < cfg.depth; ++b) landed(l.blocks_offset + l.block.bytes * (size_t)b, l.block, 3 + (size_t)b * 12);
    landed(l.merger_offset, l.merger, 3 + (size_t)cfg.depth * 12);
    check(placed, "copy: every tensor is measured, then written at its planned offset with the planned length, in layout order");
    bool guards_intact = true;
    for (size_t i = 0; i < 64; ++i) if (buffer[i] != 0xEE || buffer[64 + l.total_bytes + i] != 0xEE) guards_intact = false;
    check(guards_intact, "copy: nothing is written before or after the planned buffer");
    const size_t fc1_bias = 3 + 9; // block 0, mlp.linear_fc1.bias: the one tensor whose size is not a multiple of 64
    check(sizes[fc1_bias] == 8608 && l.block.offset[10] - l.block.offset[9] == 8640 &&
              dst[l.blocks_offset + l.block.offset[9] + 8608] == 0xEE,
          "copy: the alignment padding after the 8,608 B fc1 bias is left alone");

    std::fill(buffer.begin(), buffer.end(), 0xEE);
    sized.clear();
    written.clear();
    check(throws_saying([&] { xe2::vision::copy_host_weights(cfg, dst, size_of("model.visual.patch_embed.proj.bias", ""), copy("")); },
                        "model.visual.patch_embed.proj.bias holds 2272 B but the residency plan reserved 2304 B"),
          "copy fail-closed: a tensor that measures different from the plan is rejected by name");
    check(sized.size() == 2 && written.size() == 1, "copy fail-closed: a tensor that fails the size check is never written");

    std::fill(buffer.begin(), buffer.end(), 0xEE);
    sized.clear();
    written.clear();
    check(throws_saying([&] { xe2::vision::copy_host_weights(cfg, dst, size_of("", "model.visual.blocks.13.mlp.linear_fc2.bias"), copy("")); },
                        "Missing tensor in safetensors: model.visual.blocks.13.mlp.linear_fc2.bias"),
          "copy fail-closed: a missing tensor propagates the loader's error");
    check(sized.size() == 3 + 13 * 12 + 12 && written.size() == 3 + 13 * 12 + 11,
          "copy fail-closed: nothing after the missing tensor is measured or written");

    std::fill(buffer.begin(), buffer.end(), 0xEE);
    sized.clear();
    written.clear();
    check(throws_saying([&] { xe2::vision::copy_host_weights(cfg, dst, size_of("", ""), copy("model.visual.merger.linear_fc2.bias")); },
                        "model.visual.merger.linear_fc2.bias copied 4064 B of 4096 B"),
          "copy fail-closed: a copy that writes fewer bytes than planned is rejected");
    check(sized.size() == 333 && written.size() == 333, "copy fail-closed: a short copy is reported after the last tensor");
}

void test_host_ram_check() {
    const xe2::Qwen4VisionConfig cfg;
    const xe2::vision::HostWeightLayout layout = xe2::vision::plan_host_weights(cfg);
    const uint64_t need = (uint64_t)layout.total_bytes + xe2::vision::kHostRamHeadroomBytes;
    check(!throws_saying([&] { xe2::vision::check_host_ram_available(layout, need); }, ""),
          "host RAM: exactly the weights plus 1 GiB headroom is enough");
    check(throws_saying([&] { xe2::vision::check_host_ram_available(layout, need - 1); }, "Fail-closed: --vision-residency ram needs"),
          "host RAM fail-closed: one byte short is rejected");
    check(throws_saying([&] { xe2::vision::check_host_ram_available(layout, 512ULL << 20); }, "use --vision-residency vram"),
          "host RAM fail-closed: the error names the vram fallback");
    check(throws_saying([&] { xe2::vision::check_host_ram_available(layout, 512ULL << 20); },
                        "MemAvailable is 512 MiB"),
          "host RAM fail-closed: the error reports MemAvailable in MiB");
    check(!throws_saying([&] { xe2::vision::check_host_ram_available(layout, 0); }, ""),
          "host RAM: an unreported MemAvailable skips the check");
}

} // namespace

int main() {
    test_parser();
    test_resolver();
    test_geometry_gate();
    test_host_layout();
    test_copy_host_weights();
    test_host_ram_check();
    test_scratch_plan();
    test_reserve();
    test_auto_lazy_policy();
    test_lazy_on_demand();
    if (failures == 0) std::printf("all vision residency CPU checks passed\n");
    else std::fprintf(stderr, "FAILED: %d vision residency CPU check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
