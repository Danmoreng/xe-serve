// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit test for startup [mem-summary] resource tree formatting and
// `xe-serve quickstart` hardware auto-advisor across all 7 Battlemage profiles.

#include "../src/json_mini.hpp"
#include "../src/mem_summary.hpp"
#include "../src/quickstart_advisor.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace xe2;
using namespace xe2::quickstart;

static int g_fail = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

static uint64_t gib(double g) {
    return static_cast<uint64_t>(std::llround(g * 1073741824.0));
}

static int run_qs(std::vector<std::string> args, const ProbeDevicesFn& probe,
                  std::string& out, std::string& err) {
    out.clear();
    err.clear();
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& s : args) argv.push_back(s.data());
    return run_quickstart_subcommand(static_cast<int>(argv.size()), argv.data(), probe, &out, &err);
}

static void test_mem_summary_canonical_tree() {
    MemSummary ms;
    VramBreakdown d0;
    d0.device_idx = 0;
    d0.usable_bytes = gib(30.30);
    d0.weights_bytes = gib(18.74);
    d0.moe_cache_bytes = 0;
    d0.moe_cache_note = "resident";
    d0.kv_pool_bytes = gib(9.41);
    d0.kv_note = "k8v4, max_seq=1048576";
    d0.scratch_bytes = gib(0.42);
    d0.reserve_bytes = gib(1.00);
    ms.devices.push_back(d0);

    ms.ram.available_bytes = gib(31.4);
    ms.ram.ple_table_bytes = gib(19.37);
    ms.ram.ple_mode = "mmap-fast";
    ms.ram.moe_host_bytes = 0;
    ms.ram.vision_ram_bytes = 0;
    ms.ram.prefix_cache_bytes = gib(4.00);

    const std::string got = format_mem_summary(ms);
    const std::string want =
        "[mem-summary] Resource allocation breakdown:\n"
        "  VRAM (device 0, 30.30 GiB usable):\n"
        "    |- weights:      18.74 GiB\n"
        "    |- moe-cache:     0.00 GiB (resident)\n"
        "    |- kv-pool:       9.41 GiB (k8v4, max_seq=1048576)\n"
        "    |- scratch:       0.42 GiB\n"
        "    |- reserve:       1.00 GiB\n"
        "    = total:         29.57 GiB / 30.30 GiB\n"
        "  RAM (host, 31.4 GiB available):\n"
        "    |- ple-table:    19.37 GiB (mmap-fast)\n"
        "    |- moe-host:      0.00 GiB\n"
        "    |- vision-ram:    0.00 GiB\n"
        "    |- prefix-cache:  4.00 GiB budget\n"
        "    = total budget:   4.00 GiB (+ mmap-fast PLE)\n";
    if (got != want) {
        std::fprintf(stderr, "GOT:\n%s\nWANT:\n%s\n", got.c_str(), want.c_str());
    }
    check(got == want, "canonical [mem-summary] tree matches expected format verbatim");
}

static void test_mem_summary_offload_and_multigpu() {
    // Low-VRAM MoE cache + NVMe PLE + Vision RAM + Tier-3 NVMe prefix cache
    MemSummary ms;
    VramBreakdown d0;
    d0.device_idx = 0;
    d0.usable_bytes = gib(11.20);
    d0.weights_bytes = gib(2.70);
    d0.moe_cache_bytes = gib(6.20);
    d0.moe_cache_note = "119 slots, global";
    d0.kv_pool_bytes = gib(1.10);
    d0.kv_note = "int8, max_seq=131072";
    d0.scratch_bytes = gib(0.35);
    d0.reserve_bytes = gib(0.50);
    ms.devices.push_back(d0);

    ms.ram.available_bytes = gib(14.2);
    ms.ram.ple_table_bytes = gib(9.54);
    ms.ram.ple_mode = "nvme";
    ms.ram.ple_nvme_cache_bytes = gib(0.25);
    ms.ram.moe_host_bytes = gib(4.00);
    ms.ram.vision_ram_bytes = gib(0.83);
    ms.ram.prefix_cache_bytes = gib(1.00);
    ms.ram.prefix_nvme_quota_bytes = gib(32.0);

    const std::string out = format_mem_summary(ms);
    check(out.find("6.20 GiB (119 slots, global)") != std::string::npos, "moe-cache note shown");
    check(out.find("9.54 GiB (nvme, 0.25 GiB cache)") != std::string::npos, "nvme PLE cache shown");
    check(out.find("1.00 GiB budget (+ 32 GiB NVMe)") != std::string::npos, "tier-3 NVMe prefix quota shown");
    check(out.find("6.08 GiB (+ nvme PLE)") != std::string::npos, "RAM budget sums moe-host + vision-ram + prefix + nvme cache");

    // Committed ram-pinned PLE + optional vision-vram and drafter rows + 2 GPUs
    MemSummary tp;
    VramBreakdown r0, r1;
    r0.device_idx = 0;
    r0.usable_bytes = gib(30.30);
    r0.weights_bytes = gib(12.50);
    r0.kv_pool_bytes = gib(10.00);
    r0.scratch_bytes = gib(0.50);
    r0.vision_vram_bytes = gib(0.85);
    r0.drafter_vram_bytes = gib(1.20);
    r0.reserve_bytes = gib(1.00);
    r1.device_idx = 1;
    r1.usable_bytes = gib(30.30);
    r1.weights_bytes = gib(12.00);
    r1.kv_pool_bytes = gib(10.00);
    r1.scratch_bytes = gib(0.50);
    r1.reserve_bytes = gib(1.00);
    tp.devices.push_back(r0);
    tp.devices.push_back(r1);
    tp.ram.available_bytes = gib(60.0);
    tp.ram.ple_table_bytes = gib(19.37);
    tp.ram.ple_mode = "ram-pinned";
    tp.ram.prefix_cache_bytes = gib(4.00);

    const std::string tp_out = format_mem_summary(tp);
    check(tp_out.find("VRAM (device 0, 30.30 GiB usable):") != std::string::npos, "TP device 0 header present");
    check(tp_out.find("VRAM (device 1, 30.30 GiB usable):") != std::string::npos, "TP device 1 header present");
    check(tp_out.find("|- vision-vram:") != std::string::npos, "vision-vram line present when > 0");
    check(tp_out.find("|- drafter:") != std::string::npos, "drafter line present when > 0");
    check(tp_out.find("26.05 GiB / 30.30 GiB") != std::string::npos, "device 0 total includes vision-vram and drafter");
    check(tp_out.find("23.37 GiB\n") != std::string::npos, "ram-pinned PLE included in total RAM budget");
    check(tp_out.find("(+ ram-pinned PLE)") == std::string::npos, "ram-pinned PLE does not append (+ ...) suffix");

    // Host meminfo parser
    const HostMemInfo mi = read_host_meminfo_from_text(
        "MemTotal:       32768000 kB\n"
        "MemFree:         2048000 kB\n"
        "MemAvailable:   24576000 kB\n");
    check(mi.total_bytes == 32768000ULL * 1024ULL, "MemTotal parsed accurately");
    check(mi.available_bytes == 24576000ULL * 1024ULL, "MemAvailable parsed accurately");
}

static void test_quickstart_all_7_profiles() {
    auto empty_probe = []() -> std::vector<DetectedGpu> { return {}; };
    std::string out, err;

    // Profile 1: Arc B570 10G (32 GB RAM)
    {
        const int rc = run_qs({"xe-serve", "quickstart", "--vram-gb", "10", "--ram-gb", "32", "--json"}, empty_probe, out, err);
        check(rc == 0 && err.empty(), "B570 10G quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j) && j.type == JsonVal::Object, "B570 JSON parses strictly");
        check(j.at("hardware").at("tier_id").as_str() == "b570_10g", "B570 tier_id");
        check(j.at("recommendation").at("model_tier").as_str() == "XeBit4.3", "B570 recommends XeBit4.3");
        check(j.at("recommendation").at("moe_cache").as_bool() == true, "B570 enables moe_cache");
        check(j.at("steps").at("serve").as_str().find("--moe-cache-slots auto") != std::string::npos, "B570 serve uses auto moe cache");
        check(j.at("steps").at("serve").as_str().find("--no-mtp") != std::string::npos, "B570 serve disables MTP for headroom");
        check(j.at("steps").at("agents").at("claude").as_str().find("xe-serve agent claude") != std::string::npos, "B570 agent claude");
    }

    // Profile 2: Arc B580 12G (32 GB RAM)
    {
        const int rc = run_qs({"xe-serve", "quickstart", "--vram-gb", "12", "--ram-gb", "32", "--json"}, empty_probe, out, err);
        check(rc == 0, "B580 12G quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "B580 JSON parses strictly");
        check(j.at("hardware").at("tier_id").as_str() == "b580_12g", "B580 tier_id");
        check(j.at("recommendation").at("model_tier").as_str() == "XeBit4.3", "B580 recommends XeBit4.3");
        check(j.at("recommendation").at("max_seq").as_int() == 131072, "B580 max_seq 128K");
        check(j.at("steps").at("serve").as_str().find("--mtp-k 2") != std::string::npos, "B580 serve enables 1207 MTP K=2");
        check(j.at("steps").at("serve").as_str().find("--kv-quant int8") != std::string::npos, "B580 serve enables INT8 KV");
    }

    // Profile 3: Arc Pro B50 16G (32 GB RAM)
    {
        const int rc = run_qs({"xe-serve", "quickstart", "--vram-gb", "16", "--ram-gb", "32", "--json"}, empty_probe, out, err);
        check(rc == 0, "B50 16G quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "B50 JSON parses strictly");
        check(j.at("hardware").at("tier_id").as_str() == "b50_16g", "B50 tier_id");
        check(j.at("hardware").at("bandwidth_gbs").as_int() == 224, "B50 bandwidth 224 GB/s");
        check(j.at("recommendation").at("ple_file").as_str() == "ngram_lm4_row128.bin", "B50 uses LM4 PLE alongside 14 GiB host mirror");
        check(j.at("steps").at("serve").as_str().find("--moe-host-gb 14") != std::string::npos, "B50 serve sets --moe-host-gb 14");
        check(j.at("steps").at("serve").as_str().find("--mtp-k 2") != std::string::npos, "B50 serve enables MTP K=2");
    }

    // Profile 4: Arc Pro B60 24G (32 GB RAM)
    {
        const int rc = run_qs({"xe-serve", "quickstart", "--vram-gb", "24", "--ram-gb", "32", "--json"}, empty_probe, out, err);
        check(rc == 0, "B60 24G quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "B60 JSON parses strictly");
        check(j.at("hardware").at("tier_id").as_str() == "b60_24g", "B60 tier_id");
        check(j.at("recommendation").at("moe_cache").as_bool() == false, "B60 runs 100% VRAM-resident");
        check(j.at("recommendation").at("max_seq").as_int() == 262144, "B60 max_seq 256K with INT8 KV");
        check(j.at("steps").at("serve").as_str().find("--mtp-k 3") != std::string::npos, "B60 serve enables MTP K=3");
        check(j.at("steps").at("serve").as_str().find("--prefill-layer-slice 2") != std::string::npos, "B60 serve enables layer slice 2");
    }

    // Profile 5: Arc Pro B65 / B70 32G (32 GB RAM)
    {
        const int rc = run_qs({"xe-serve", "quickstart", "--vram-gb", "32", "--ram-gb", "32", "--json"}, empty_probe, out, err);
        check(rc == 0, "B65/B70 32G quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "B65/B70 JSON parses strictly");
        check(j.at("hardware").at("tier_id").as_str() == "b70_32g", "B65/B70 tier_id");
        check(j.at("hardware").at("arch").as_str() == "bmg_g31", "B65/B70 arch bmg_g31");
        check(j.at("recommendation").at("model_tier").as_str() == "XeBit4.9", "B65/B70 recommends XeBit4.9");
        check(j.at("recommendation").at("drafter_addon").as_str() == "dflash", "B65/B70 includes dflash addon");
        check(j.at("steps").at("serve").as_str().find("--dflash --dflash-k 7") != std::string::npos, "B65/B70 serve enables DFlash-2");
        check(j.at("steps").at("serve").as_str().find("--prefill-layer-slice 2") != std::string::npos, "B65/B70 serve enables layer slice 2");
        check(j.at("steps").at("download").arr.size() == 3, "B65/B70 has 3 download commands (model + PLE + dflash addon)");
    }

    // Profile 6: 2x Arc Pro B70 (64 GB, TP=2)
    {
        const int rc = run_qs({"xe-serve", "quickstart", "--vram-gb", "32", "--ram-gb", "64", "--gpus", "2", "--json"}, empty_probe, out, err);
        check(rc == 0, "2x B70 quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "2x B70 JSON parses strictly");
        check(j.at("hardware").at("tier_id").as_str() == "tp2_b70_64g", "2x B70 tier_id");
        check(j.at("hardware").at("gpus").as_int() == 2, "2x B70 gpus=2");
        check(j.at("recommendation").at("model_tier").as_str() == "XeBit6.1", "2x B70 recommends XeBit6.1 Ultra");
        check(j.at("recommendation").at("tp").as_int() == 2, "2x B70 tp=2");
        check(j.at("recommendation").at("max_seq").as_int() == 1048576, "2x B70 max_seq 1M");
        check(j.at("steps").at("serve").as_str().find("--tp 2 --tp-collective-dtype int8") != std::string::npos, "2x B70 serve uses TP=2 INT8 collectives");
    }

    // Profile 7: 16 GB Host RAM PC (12 GB B580 + 16 GB RAM)
    {
        const int rc = run_qs({"xe-serve", "quickstart", "--vram-gb", "12", "--ram-gb", "16", "--json"}, empty_probe, out, err);
        check(rc == 0, "16 GB RAM PC quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "16 GB RAM PC JSON parses strictly");
        check(j.at("hardware").at("low_ram").as_bool() == true, "16 GB RAM PC sets low_ram=true");
        check(j.at("recommendation").at("ple_file").as_str() == "ngram_lm4_row128.bin", "16 GB RAM PC selects LM4 PLE");
        const std::string serve = j.at("steps").at("serve").as_str();
        check(serve.find("--moe-host-gb 4") != std::string::npos, "16 GB RAM PC caps --moe-host-gb 4");
        check(serve.find("--prefix-cache-nvme-dir") != std::string::npos, "16 GB RAM PC enables Tier-3 NVMe prefix cache");
        check(serve.find("--prefix-cache-mb 1024") != std::string::npos, "16 GB RAM PC bounds Tier-2 prefix cache to 1024 MiB");
    }

    // Human-readable text output checks (3-step recipe)
    {
        const int rc = run_qs({"xe-serve", "quickstart", "--vram-gb", "32", "--ram-gb", "64"}, empty_probe, out, err);
        check(rc == 0 && err.empty(), "text quickstart succeeds");
        check(out.find("Step 1") != std::string::npos && out.find("hf download") != std::string::npos, "Step 1 download present");
        check(out.find("Step 2") != std::string::npos && out.find("xe-serve serve") != std::string::npos, "Step 2 serve present");
        check(out.find("Step 3") != std::string::npos && out.find("xe-serve agent claude") != std::string::npos &&
                  out.find("xe-serve agent codex") != std::string::npos &&
                  out.find("xe-serve agent pi") != std::string::npos &&
                  out.find("xe-serve agent opencode") != std::string::npos,
              "Step 3 agent commands present for claude, codex, pi, opencode");
    }
}

static void test_quickstart_probe_and_fail_closed() {
    // Auto-detection filters out iGPU and picks discrete Arc Pro B65 (PCI 0xE222, 30.30 GiB)
    auto probe_mixed = []() -> std::vector<DetectedGpu> {
        return {
            {"Intel UHD Graphics (iGPU)", gib(4.0), 0xA780u, "spirv-jit"},
            {"Intel Arc Pro B65", gib(30.30), 0xE222u, "bmg_g31"},
        };
    };
    std::string out, err;
    {
        const int rc = run_qs({"xe-serve", "quickstart", "--ram-gb", "64", "--json"}, probe_mixed, out, err);
        check(rc == 0, "auto-probe with iGPU + B65 succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "auto-probe JSON parses");
        check(j.at("hardware").at("gpus").as_int() == 1, "iGPU filtered out; 1 discrete GPU selected");
        check(j.at("hardware").at("tier_label").as_str().find("B65") != std::string::npos, "PCI 0xE222 identifies Arc Pro B65");
        check(j.at("hardware").at("detected_devices").arr.size() == 1, "detected_devices contains discrete card");
    }

    // Auto-detection of 2x Arc Pro B70 (PCI 0xE220)
    auto probe_2xb70 = []() -> std::vector<DetectedGpu> {
        return {
            {"Intel Arc Pro B70", gib(30.30), 0xE220u, "bmg_g31"},
            {"Intel Arc Pro B70", gib(30.30), 0xE220u, "bmg_g31"},
        };
    };
    {
        const int rc = run_qs({"xe-serve", "quickstart", "--ram-gb", "64", "--json"}, probe_2xb70, out, err);
        check(rc == 0, "auto-probe 2x B70 succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "auto-probe 2x B70 JSON parses");
        check(j.at("hardware").at("tier_id").as_str() == "tp2_b70_64g", "2x B70 auto-selects tp2_b70_64g");
        check(j.at("hardware").at("gpus").as_int() == 2, "2x B70 reports 2 GPUs");
    }

    // Fail-closed cases
    auto empty_probe = []() -> std::vector<DetectedGpu> { return {}; };
    check(run_qs({"xe-serve", "quickstart"}, empty_probe, out, err) != 0 && !err.empty(),
          "no GPU without --vram-gb fails closed");
    check(run_qs({"xe-serve", "quickstart", "--vram-gb", "0"}, empty_probe, out, err) != 0,
          "--vram-gb 0 fails closed");
    check(run_qs({"xe-serve", "quickstart", "--vram-gb", "12", "--ram-gb", "-4"}, empty_probe, out, err) != 0,
          "--ram-gb negative fails closed");
    check(run_qs({"xe-serve", "quickstart", "--vram-gb", "12", "--gpus", "0"}, empty_probe, out, err) != 0,
          "--gpus 0 fails closed");
    check(run_qs({"xe-serve", "quickstart", "--vram-gb", "12", "--gpus", "99"}, empty_probe, out, err) != 0,
          "--gpus 99 fails closed");
    check(run_qs({"xe-serve", "quickstart", "--bogus"}, empty_probe, out, err) != 0,
          "unknown flag fails closed");
    check(run_qs({"xe-serve", "quickstart", "--vram-gb"}, empty_probe, out, err) != 0,
          "missing flag value fails closed");
    check(run_qs({"xe-serve", "quickstart", "--help"}, empty_probe, out, err) == 0,
          "--help succeeds");
}

static void test_quickstart_igpu_laptop_profiles() {
    std::string out, err;

    // Lunar Lake 16 GB laptop (Arc 130V / 140V, PCI 0x64A0)
    {
        auto probe_lnl16 = []() -> std::vector<DetectedGpu> {
            return {{"Intel Arc 140V (LNL)", gib(12.0), 0x64A0u, "lnl_m"}};
        };
        const int rc = run_qs({"xe-serve", "quickstart", "--ram-gb", "16", "--json"}, probe_lnl16, out, err);
        check(rc == 0 && err.empty(), "lnl_m 16G quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "lnl_m 16G JSON parses strictly");
        check(j.at("hardware").at("tier_id").as_str() == "lnl_m_16g", "lnl_m 16G tier_id");
        check(j.at("hardware").at("arch").as_str() == "lnl_m", "lnl_m 16G arch");
        check(j.at("hardware").at("bandwidth_gbs").as_int() == 136, "lnl_m 16G bandwidth 136 GB/s");
        check(j.at("hardware").at("low_ram").as_bool() == true, "lnl_m 16G low_ram=true");
        check(j.at("recommendation").at("model_repo").as_str() == "turboderp/gemma-4-12B-it-exl3", "lnl_m 16G recommends Gemma-4 12B EXL3");
        check(j.at("recommendation").at("ple_file").as_str().empty(), "lnl_m 16G Gemma-4 omits PLE");
        check(j.at("steps").at("download").arr.size() == 1, "lnl_m 16G emits 1 download cmd (no PLE)");
        check(j.at("steps").at("serve").as_str().find("--kv-dtype int8-shared") != std::string::npos, "lnl_m 16G Gemma-4 uses --kv-dtype int8-shared");
        check(j.at("steps").at("serve").as_str().find("--kv-quant") == std::string::npos, "lnl_m 16G Gemma-4 omits unsupported --kv-quant");
        check(j.at("steps").at("serve").as_str().find("--prefill-chunk 512") != std::string::npos, "lnl_m 16G uses --prefill-chunk 512");
        check(j.at("notes").arr.size() >= 2, "lnl_m 16G includes alternative/UMA notes");

        // Human-readable output check
        const int trc = run_qs({"xe-serve", "quickstart", "--ram-gb", "16"}, probe_lnl16, out, err);
        check(trc == 0 && err.empty(), "lnl_m 16G text quickstart succeeds");
        check(out.find("Intel Arc Hardware Quickstart Advisor") != std::string::npos, "text header covers Arc iGPUs");
        check(out.find("PLE=none") != std::string::npos, "text output renders PLE=none when empty");
        check(out.find("Inkling-2-Mini") != std::string::npos, "lnl_m 16G text mentions Inkling-2-Mini alternative");
        check(out.find("keep desktop monitors on your iGPU") == std::string::npos, "lnl_m omits discrete display tip");
    }

    // Lunar Lake 32 GB laptop (Arc 140V, PCI 0x64AF, even if UMA reports < 6 GiB)
    {
        auto probe_lnl32 = []() -> std::vector<DetectedGpu> {
            return {{"Intel Arc 140V (LNL)", gib(4.0), 0x64AFu, "lnl_m"}};
        };
        const int rc = run_qs({"xe-serve", "quickstart", "--ram-gb", "32", "--json"}, probe_lnl32, out, err);
        check(rc == 0 && err.empty(), "lnl_m 32G quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "lnl_m 32G JSON parses strictly");
        check(j.at("hardware").at("tier_id").as_str() == "lnl_m_32g", "lnl_m 32G tier_id");
        check(j.at("recommendation").at("model_tier").as_str() == "EXL3 3.17", "lnl_m 32G recommends EXL3 3.17");
        check(j.at("recommendation").at("ple_file").as_str() == "ngram_lm4_row128.bin", "lnl_m 32G uses LM4 PLE");
        const std::string serve = j.at("steps").at("serve").as_str();
        check(serve.find("--ngram-residency nvme") != std::string::npos, "lnl_m 32G keeps LM4 PLE on NVMe");
        check(serve.find("--mtp-k 2") != std::string::npos, "lnl_m 32G enables 1207 MTP-K2");
        check(serve.find("qwen4_mtp_1207_xebit4.safetensors") != std::string::npos, "lnl_m 32G references 1207 MTP weights");
    }

    // Panther Lake 32 GB laptop (Arc B390, PCI 0xB08F)
    {
        auto probe_ptl32 = []() -> std::vector<DetectedGpu> {
            return {{"Intel Arc B390 (PTL)", gib(20.0), 0xB08Fu, "ptl"}};
        };
        const int rc = run_qs({"xe-serve", "quickstart", "--ram-gb", "32", "--json"}, probe_ptl32, out, err);
        check(rc == 0 && err.empty(), "ptl 32G quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "ptl 32G JSON parses strictly");
        check(j.at("hardware").at("tier_id").as_str() == "ptl_32g", "ptl 32G tier_id");
        check(j.at("hardware").at("arch").as_str() == "ptl", "ptl 32G arch");
        check(j.at("recommendation").at("model_tier").as_str() == "EXL3 3.65", "ptl 32G recommends EXL3 3.65");
        check(j.at("recommendation").at("ple_file").as_str() == "ngram_lm4_row128.bin", "ptl 32G uses LM4 PLE");
        const std::string serve = j.at("steps").at("serve").as_str();
        check(serve.find("--prefill-chunk 8") == std::string::npos, "ptl 32G omits obsolete --prefill-chunk 8");
        check(serve.find("--ngram-residency nvme") != std::string::npos, "ptl 32G keeps LM4 PLE on NVMe");
        check(serve.find("--mtp-k 2") != std::string::npos, "ptl 32G enables 1207 MTP-K2");
    }

    // Panther Lake 64 GB laptop (Arc B390, PCI 0xB080)
    {
        auto probe_ptl64 = []() -> std::vector<DetectedGpu> {
            return {{"Intel Arc B390 (PTL)", gib(48.0), 0xB080u, "ptl"}};
        };
        const int rc = run_qs({"xe-serve", "quickstart", "--ram-gb", "64", "--json"}, probe_ptl64, out, err);
        check(rc == 0 && err.empty(), "ptl 64G quickstart --json succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "ptl 64G JSON parses strictly");
        check(j.at("hardware").at("tier_id").as_str() == "ptl_64g", "ptl 64G tier_id");
        check(j.at("recommendation").at("model_tier").as_str() == "EXL3 4.17", "ptl 64G recommends EXL3 4.17");
        check(j.at("recommendation").at("max_seq").as_int() == 262144, "ptl 64G max_seq 256K");
        const std::string serve = j.at("steps").at("serve").as_str();
        check(serve.find("--prefill-chunk 8") == std::string::npos, "ptl 64G omits obsolete --prefill-chunk 8");
        check(serve.find("--mtp-k 2") != std::string::npos, "ptl 64G enables 1207 MTP-K2");
    }

    // Mixed probe: discrete Battlemage still wins over lnl_m/ptl iGPU
    {
        auto probe_mixed = []() -> std::vector<DetectedGpu> {
            return {
                {"Intel Arc B390 (PTL)", gib(30.0), 0xB08Fu, "ptl"},
                {"Intel Arc Pro B70", gib(30.30), 0xE220u, "bmg_g31"},
            };
        };
        const int rc = run_qs({"xe-serve", "quickstart", "--ram-gb", "64", "--json"}, probe_mixed, out, err);
        check(rc == 0, "mixed ptl + B70 quickstart succeeds");
        JsonVal j;
        check(JsonParser::try_parse_strict(out, j), "mixed ptl + B70 JSON parses");
        check(j.at("hardware").at("tier_id").as_str() == "b70_32g", "discrete B70 preferred over ptl iGPU");
    }
}

int main() {
    test_mem_summary_canonical_tree();
    test_mem_summary_offload_and_multigpu();
    test_quickstart_all_7_profiles();
    test_quickstart_probe_and_fail_closed();
    test_quickstart_igpu_laptop_profiles();
    if (g_fail == 0) {
        std::printf("ALL QUICKSTART + MEM-SUMMARY CPU TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "%d test(s) FAILED\n", g_fail);
    return 1;
}
