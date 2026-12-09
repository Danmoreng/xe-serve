// CPU-only validation for the Qwen4 vision weight-residency planner (--vision-residency vram|ram).
// No GPU, no Level Zero headers: the planner is pure arithmetic over Qwen4VisionConfig.
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_vision_residency_cpu.cpp -o /tmp/test_vision_residency_cpu
//   /tmp/test_vision_residency_cpu
#include "qwen4_vision_residency.hpp"

#include <cstdio>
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
    check(xe2::parse_vision_residency("vram", "--vision-residency") == VisionWeightResidency::Device,
          "parser: vram selects device residency");
    check(xe2::parse_vision_residency("ram", "--vision-residency") == VisionWeightResidency::HostRam,
          "parser: ram selects host-RAM residency");
    check(std::string(xe2::vision_residency_name(VisionWeightResidency::Device)) == "vram" &&
              std::string(xe2::vision_residency_name(VisionWeightResidency::HostRam)) == "ram",
          "parser: residency names round-trip to the accepted spellings");
    for (const char* bad : {"", "VRAM", "RAM", " ram", "ram ", "host", "pinned", "nvme", "auto", "vram,ram"}) {
        check(throws_saying([&] { xe2::parse_vision_residency(bad, "--vision-residency"); }, "--vision-residency must be vram or ram"),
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
        check(resolve({}) == VisionWeightResidency::Device, "resolver: no flag and no environment keeps vram");
        xe2::VisionResidencyInput in = supported();
        in.env = "ram";
        check(resolve(in) == VisionWeightResidency::HostRam, "resolver: XE_VISION_RESIDENCY=ram applies when the flag is absent");
        in.env = "vram";
        check(resolve(in) == VisionWeightResidency::Device, "resolver: XE_VISION_RESIDENCY=vram applies when the flag is absent");
        in.env = "";
        check(resolve(in) == VisionWeightResidency::Device, "resolver: an empty XE_VISION_RESIDENCY means vram");
        in.env = nullptr;
        check(resolve(in) == VisionWeightResidency::Device, "resolver: an unset XE_VISION_RESIDENCY means vram");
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
        check(throws_saying([&] { resolve_raw(in); }, "Qwen4 MoE only (got model_type=gemma4)"),
              "resolver fail-closed: the flag on a model that cannot host vision names the model type");
        in.weights_found = false;
        check(throws_saying([&] { resolve_raw(in); }, "Qwen4 MoE only"),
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
        check(throws_saying([&] { resolve_raw(in); }, "--vision-residency must be vram or ram (got 'nvme')"),
              "resolver fail-closed: an unknown flag value is rejected");
    }
    {
        // The environment is a default, not a request: it is ignored where vision cannot load.
        xe2::VisionResidencyInput in = supported();
        in.env = "nvme";
        check(throws_saying([&] { resolve_raw(in); }, "XE_VISION_RESIDENCY must be vram or ram (got 'nvme')"),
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

} // namespace

int main() {
    test_parser();
    test_resolver();
    test_geometry_gate();
    test_host_layout();
    test_scratch_plan();
    test_reserve();
    if (failures == 0) std::printf("all vision residency CPU checks passed\n");
    else std::fprintf(stderr, "FAILED: %d vision residency CPU check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
