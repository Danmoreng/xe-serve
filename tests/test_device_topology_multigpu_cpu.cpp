// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free multi-GPU topology tests: automatic TP subset choice, explicit ordering and
// validation, bandwidth-aware pipeline placement, and the mixed-rig doctor recipe.
//
//   g++ -std=c++20 -O2 -Isrc tests/test_device_topology_multigpu_cpu.cpp -o /tmp/xe-track1-topology && /tmp/xe-track1-topology

#include "../src/device_topology.hpp"
#include "../src/hardware_doctor.hpp"
#include "../src/qwen4_pp_split.hpp"
#include "../src/qwen4_mlp_geometry.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static bool throws_with(const std::string& needle, auto&& fn) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

int main() {
    using namespace xe2;
    constexpr uint64_t GiB = 1ULL << 30;
    auto gpu = [](int index, uint64_t gib, int bw, bool display = false, std::vector<int> peers = {}) {
        return TopologyGpu{index, gib * GiB, bw, display, std::move(peers)};
    };

    CHECK(gpu_bandwidth_gbps(0xE20C) == 380, "B570 bandwidth");
    CHECK(gpu_bandwidth_gbps(0xE20B) == 456 && gpu_bandwidth_gbps(0xE211) == 456, "B580/B60 bandwidth");
    CHECK(gpu_bandwidth_gbps(0xE212) == 224, "B50 bandwidth");
    CHECK(gpu_bandwidth_gbps(0xE220) == 608 && gpu_bandwidth_gbps(0xE223) == 608, "B65/B70 bandwidth");
    CHECK(gpu_bandwidth_gbps(0x64A0) == 136 && gpu_bandwidth_gbps(0xB08F) == 136, "LNL/PTL UMA bandwidth");
    CHECK(gpu_bandwidth_gbps(0x1234) == 0, "unknown PCI ID bandwidth");

    CHECK(parse_device_ids("2,01") == (std::vector<int>{2, 1}), "leading zero parses as its numeric ordinal");
    for (const char* bad : {"", "1,", ",1", "1,,2", "1,01", "-1", "0x1", "2147483648"}) {
        CHECK(throws_with("--devices", [&] { (void)parse_device_ids(bad); }), "invalid --devices token '%s' rejected", bad);
    }

    // 12/32/32 mixed rig: automatic TP2 chooses the matched 32 GiB pair, preserving L0 ordinals.
    const std::vector<TopologyGpu> mixed{gpu(0, 12, 456), gpu(1, 32, 608), gpu(2, 32, 608)};
    CHECK(select_devices(mixed, {}, 2, true) == (std::vector<int>{1, 2}), "12/32/32 TP2 picks 1,2");
    CHECK(select_devices(mixed, {}, 0, false) == (std::vector<int>{1, 2, 0}), "whole-pool automatic order ranks strongest first");
    CHECK(select_devices(mixed, {2}, 1, false) == (std::vector<int>{2}), "explicit GPU 2 singleton");
    CHECK(select_devices(mixed, {2, 1}, 2, false) == (std::vector<int>{2, 1}), "explicit order is preserved");
    CHECK(select_devices(mixed, {2, 1}, 2, true) == (std::vector<int>{2, 1}), "explicit matched TP order is preserved");

    CHECK(throws_with("does not match", [&] { (void)select_devices(mixed, {1}, 2, false); }), "count mismatch rejected");
    CHECK(throws_with("twice", [&] { (void)select_devices(mixed, {1, 1}, 2, false); }), "duplicate rejected");
    CHECK(throws_with("no such Level Zero GPU", [&] { (void)select_devices(mixed, {9}, 1, false); }), "out-of-range ordinal rejected");
    CHECK(throws_with("empty device pool", [&] { (void)select_devices({}, {}, 1, false); }), "empty pool rejected");
    CHECK(throws_with("--tp count", [&] { (void)select_devices(mixed, {}, 0, true); }), "nonpositive TP count rejected");
    CHECK(throws_with("--pp auto --devices all", [&] { (void)select_devices(mixed, {0, 1}, 2, true); }), "explicit heterogeneous TP rejected with pipeline hint");
    const std::vector<TopologyGpu> unknown_mem{gpu(0, 0, 608), gpu(1, 32, 608)};
    CHECK(throws_with("known VRAM", [&] { (void)select_devices(unknown_mem, {}, 2, true); }), "unknown memory rejected for TP");

    // A full mutual P2P clique outranks a display-free non-clique pair; without any clique the
    // host-USM fallback still leaves a valid matched pair instead of failing closed.
    const std::vector<TopologyGpu> clique_pool{
        gpu(0, 32, 608, true, {1}),
        gpu(1, 32, 608, true, {0}),
        gpu(2, 32, 608, false, {}),
    };
    CHECK(select_devices(clique_pool, {}, 2, true) == (std::vector<int>{0, 1}), "mutual P2P clique beats display-free fallback");
    const std::vector<TopologyGpu> no_clique{gpu(0, 32, 608), gpu(1, 32, 608)};
    CHECK(select_devices(no_clique, {}, 2, true) == (std::vector<int>{0, 1}), "host-USM fallback permits a non-clique pair");

    const std::vector<TopologyGpu> four{
        gpu(0, 32, 608, false, {1, 2, 3}), gpu(1, 32, 608, false, {0, 2, 3}),
        gpu(2, 32, 608, false, {0, 1, 3}), gpu(3, 32, 608, false, {0, 1, 2}),
    };
    CHECK(select_devices(four, {}, 4, true) == (std::vector<int>{0, 1, 2, 3}), "TP4 recursive enumeration selects the full clique");

    // Mixed 12/32/32 pipeline: a model too large for the two large cards uses all three;
    // both pipeline endpoints are the 32 GiB cards and every stage fits.
    PPCensus c;
    c.layer_bytes.assign(48, (uint64_t)(1.2 * 1073741824.0));
    c.expert_bytes.assign(48, 0);
    c.back_extra = 2ULL * GiB;
    std::vector<PPDevice> ppdevs;
    for (const auto& g : mixed) ppdevs.push_back({g.index, g.vram_bytes, g.bandwidth_gbps});
    const PPPlan mixed_plan = pp_auto_plan(c, ppdevs, PPCacheMode::Auto);
    CHECK(mixed_plan.pp() == 3, "mixed pipeline uses three stages (got %d)", mixed_plan.pp());
    CHECK(mixed_plan.devices.size() == 3 && mixed_plan.devices.front() != 0 && mixed_plan.devices.back() != 0,
          "small card is inside the pipeline: order %s", topology_ids(mixed_plan.devices).c_str());
    CHECK(mixed_plan.devices.size() == 3 && mixed_plan.devices.front() != mixed_plan.devices.back(), "two distinct 32 GiB endpoint cards");
    bool mixed_fits = true;
    for (size_t s = 0; s < mixed_plan.stage_bytes.size(); ++s) mixed_fits = mixed_fits && mixed_plan.stage_bytes[s] <= mixed_plan.stage_usable[s];
    CHECK(mixed_fits, "all mixed pipeline stages fit");

    // Equal VRAM but unequal memory bandwidth: the bandwidth-aware objective moves layers
    // away from the slower first card compared with the capacity-only equal split.
    const std::vector<uint64_t> layers(10, 100);
    const std::vector<uint64_t> equal_usable(2, 1000);
    const auto legacy = pp_capacity_bounds(layers, 0, 0, equal_usable);
    const auto bandwidth_aware = pp_capacity_bounds(layers, 0, 0, equal_usable, {300, 600});
    CHECK(legacy == (std::vector<int>{0, 5, 10}), "equal capacity without bandwidth stays balanced");
    CHECK(bandwidth_aware[1] < legacy[1], "unequal bandwidth changes the split toward the faster card (got cut %d)", bandwidth_aware[1]);
    CHECK(throws_with("bandwidth vector size", [&] { (void)pp_capacity_bounds(layers, 0, 0, equal_usable, {300}); }), "bandwidth size mismatch rejected");
    const auto unknown_bw = pp_capacity_bounds(layers, 0, 0, equal_usable, {300, 0});
    CHECK(unknown_bw == legacy, "missing bandwidth preserves the legacy split");

    // Doctor's mixed-host recipe uses real L0 ordinals and appears in both output renderers.
    xe2::doctor::Report dr;
    xe2::doctor::add_mixed_topology_check(dr, mixed);
    CHECK(dr.checks.size() == 1, "doctor adds exactly one mixed topology check for 12/32/32");
    if (!dr.checks.empty()) {
        const std::string human = xe2::doctor::report_human(dr, false);
        const std::string json = xe2::doctor::report_json(dr);
        const std::string detail = dr.checks[0].detail;
        CHECK(detail.find("76 GB") != std::string::npos, "doctor reports nominal pooled 76 GB");
        CHECK(detail.find("--pp auto --devices all") != std::string::npos, "doctor includes pooled launch recipe");
        CHECK(detail.find("--tp 2 --devices 1,2 --port 8000") != std::string::npos, "doctor includes real matched-pair ordinals");
        CHECK(detail.find("--devices 0 --port 8001") != std::string::npos, "doctor includes real auxiliary ordinal");
        CHECK(human.find("--tp 2 --devices 1,2") != std::string::npos, "doctor human output contains topology recipe");
        CHECK(json.find("--tp 2 --devices 1,2") != std::string::npos && json.find("76 GB") != std::string::npos,
              "doctor JSON output contains topology recipe and pooled capacity");
    }

    // Flash-Next TP2 exception: a 640-wide MoE shard alternates 384/256 rows by layer so both
    // ranks read the same total weight bytes over the 48-layer stack while every slice stays 128-aligned.
    const Q4MlpGeometry flash_next{512, 10, 640, 640};
    CHECK(q4_mlp_geometry_errors(flash_next, 2).empty(), "640-wide Flash-Next MoE on --tp 2");
    int total0 = 0, total1 = 0;
    for (int layer = 0; layer < 48; ++layer) {
        const auto s0 = q4_mlp_slice(640, 0, 2, layer);
        const auto s1 = q4_mlp_slice(640, 1, 2, layer);
        CHECK(s0.begin == 0 && s1.begin == s0.width && s0.width + s1.width == 640,
              "TP2 640 slices cover [0,640) on layer %d: r0=(%d,%d) r1=(%d,%d)",
              layer, s0.begin, s0.width, s1.begin, s1.width);
        CHECK(s0.width == ((layer & 1) ? 256 : 384) && s1.width == 640 - s0.width,
              "TP2 640 alternating widths on layer %d", layer);
        total0 += s0.width;
        total1 += s1.width;
    }
    CHECK(total0 == 48 * 320 && total1 == 48 * 320, "48-layer TP2 640 totals balance: %d/%d", total0, total1);
    for (int rank = 0; rank < 4; ++rank) {
        const auto s = q4_mlp_slice(512, rank, 4, 0);
        CHECK(s.begin == rank * 128 && s.width == 128, "TP4 512 rank %d slice", rank);
    }
    bool threw = false;
    try { (void)q4_mlp_slice(640, 0, 4, 0); } catch (const std::exception&) { threw = true; }
    CHECK(threw && !q4_mlp_geometry_errors(flash_next, 4).empty(), "640-wide MoE rejects --tp 4");
    CHECK(q4_mlp_geometry_errors({512, 10, 640, 1280}, 2).empty(), "640 routed / 1280 shared MoE passes --tp 2");


    std::printf("[device-topology] %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
