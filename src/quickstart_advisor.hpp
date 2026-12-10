// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hardware Auto-Advisor (`xe-serve quickstart`):
// Detects Intel Arc Battlemage GPUs (PCI ID / VRAM via callback) and host RAM
// (`/proc/meminfo`) or accepts explicit `--vram-gb`, `--ram-gb`, `--gpus` overrides,
// then emits a copy-paste 3-step ready-to-run recipe (or `--json`).
// Pure GPU-free header so every hardware profile and CLI branch is unit-tested on CPU.

#include "json_mini.hpp"
#include "mem_summary.hpp"
#include "proto_common.hpp"
#include "version.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2::quickstart {

struct DetectedGpu {
    std::string name;
    uint64_t vram_bytes = 0;
    uint32_t device_id = 0;
    std::string arch_tag; // "bmg_g21", "bmg_g31", or "spirv-jit"
};

using ProbeDevicesFn = std::function<std::vector<DetectedGpu>()>;

struct HardwareInput {
    int gpus = 1;
    double per_gpu_vram_gb = 0.0;
    double host_ram_gb = 32.0;
    uint32_t primary_device_id = 0;
    std::string primary_device_name;
    std::vector<DetectedGpu> detected_devices;
    bool overrides_used = false;
};

struct QuickstartPlan {
    std::string tier_id;
    std::string tier_label;
    std::string arch;
    int bandwidth_gbs = 0;
    int gpus = 1;
    double per_gpu_vram_gb = 0.0;
    double total_vram_gb = 0.0;
    double host_ram_gb = 0.0;
    bool low_ram = false;
    std::string ram_tier_label;

    std::string model_repo;
    std::string model_tier;
    std::string model_dir;
    std::string ple_repo = "SergiioB/Qwen4-35B-A3B-PLE";
    std::string ple_file;
    std::string drafter_addon;
    int max_seq = 32768;
    std::string kv_quant = "int8";
    int tp = 1;
    bool moe_cache = false;

    std::vector<std::string> download_cmds;
    std::string serve_cmd;
    std::string agent_claude_cmd;
    std::string agent_codex_cmd;
    std::string agent_pi_cmd;
    std::string agent_opencode_cmd;
    std::vector<std::string> notes;
    std::vector<DetectedGpu> detected_devices;
};

struct SingleCardClass {
    std::string id;          // "b570_10g", "b580_12g", "b50_16g", "b60_24g", "b70_32g"
    std::string card_name;   // "Intel Arc B570 (10 GB)", etc.
    std::string arch;        // "bmg_g21" or "bmg_g31"
    int bandwidth_gbs = 0;
};

inline SingleCardClass classify_single_card(double vram_gb, uint32_t pci_id = 0) {
    // Prefer exact known Battlemage PCI IDs when VRAM is consistent with the SKU.
    if (pci_id == 0xE20Cu && vram_gb < 11.5) {
        return {"b570_10g", "Intel Arc B570 (10 GB)", "bmg_g21", 380};
    }
    if (pci_id == 0xE20Bu && vram_gb >= 10.0 && vram_gb < 14.5) {
        return {"b580_12g", "Intel Arc B580 (12 GB)", "bmg_g21", 456};
    }
    if (pci_id == 0xE212u && vram_gb >= 13.5 && vram_gb < 20.0) {
        return {"b50_16g", "Intel Arc Pro B50 (16 GB)", "bmg_g21", 224};
    }
    if (pci_id == 0xE211u && vram_gb >= 20.0 && vram_gb < 28.0) {
        return {"b60_24g", "Intel Arc Pro B60 (24 GB)", "bmg_g21", 456};
    }
    if (pci_id == 0xE222u && vram_gb >= 28.0) {
        return {"b70_32g", "Intel Arc Pro B65 (32 GB)", "bmg_g31", 608};
    }
    if ((pci_id == 0xE220u || pci_id == 0xE221u) && vram_gb >= 28.0) {
        return {"b70_32g", "Intel Arc Pro B70 (32 GB)", "bmg_g31", 608};
    }

    // VRAM-based Battlemage bucketing (handles both nominal GB and Linux usable GiB).
    if (vram_gb < 10.7) {
        return {"b570_10g", "Intel Arc B570 (10 GB)", "bmg_g21", 380};
    }
    if (vram_gb < 14.0) {
        return {"b580_12g", "Intel Arc B580 (12 GB)", "bmg_g21", 456};
    }
    if (vram_gb < 20.0) {
        return {"b50_16g", "Intel Arc Pro B50 (16 GB)", "bmg_g21", 224};
    }
    if (vram_gb < 28.0) {
        return {"b60_24g", "Intel Arc Pro B60 (24 GB)", "bmg_g21", 456};
    }
    return {"b70_32g", "Intel Arc Pro B65 / B70 (32 GB)", "bmg_g31", 608};
}

inline QuickstartPlan build_quickstart_plan(const HardwareInput& in) {
    QuickstartPlan p;
    p.gpus = std::max(1, in.gpus);
    p.per_gpu_vram_gb = in.per_gpu_vram_gb;
    p.total_vram_gb = p.per_gpu_vram_gb * static_cast<double>(p.gpus);
    p.host_ram_gb = in.host_ram_gb;
    p.low_ram = (p.host_ram_gb > 0.0 && p.host_ram_gb <= 20.0);
    p.ram_tier_label = p.low_ram ? "16 GB host RAM (3-tier NVMe)" : "32+ GB host RAM";
    p.detected_devices = in.detected_devices;

    const SingleCardClass card = classify_single_card(p.per_gpu_vram_gb, in.primary_device_id);
    p.arch = card.arch;
    p.bandwidth_gbs = card.bandwidth_gbs;

    const std::string nvme_prefix_flags =
        " --prefix-cache-mb 1024 --prefix-cache-nvme-dir ~/cache/xe-nvme --prefix-cache-nvme-gb 32";

    if (p.gpus >= 2) {
        p.tp = 2;
        p.moe_cache = false;
        p.ple_file = p.low_ram ? "ngram_lm4_row128.bin" : "ngram_int8_row128.bin";
        if (card.id == "b70_32g") {
            p.tier_id = "tp2_b70_64g";
            p.tier_label = "2x " + card.card_name + " (64 GB, TP=2)";
            p.model_tier = "XeBit6.1";
            p.model_repo = "SergiioB/Qwen4-35B-A3B-XeBit6.1";
            p.model_dir = "~/models/Qwen4-35B-A3B-XeBit6.1";
            p.drafter_addon = "dflash";
            p.kv_quant = "bf16";
            p.max_seq = 1048576;
            p.serve_cmd =
                "xe-serve serve"
                " --model " + p.model_dir +
                " --ngram-table ~/models/Qwen4-35B-A3B-PLE/" + p.ple_file +
                " --tp 2 --tp-collective-dtype int8"
                " --dflash --dflash-k 7 --max-seq 1048576" +
                (p.low_ram ? nvme_prefix_flags : std::string()) +
                " --port 8000";
            p.notes.push_back("For near-lossless all-W8A16 INT8, swap to SergiioB/Qwen4-35B-A3B-XeBit8.6 (896K context fit).");
            p.notes.push_back("For multi-user serving, swap --dflash for --max-concurrent 4 --mtp-k 3.");
        } else if (card.id == "b60_24g") {
            p.tier_id = "tp2_b60_48g";
            p.tier_label = "2x " + card.card_name + " (48 GB, TP=2)";
            p.model_tier = "XeBit6.1";
            p.model_repo = "SergiioB/Qwen4-35B-A3B-XeBit6.1";
            p.model_dir = "~/models/Qwen4-35B-A3B-XeBit6.1";
            p.drafter_addon = "dflash";
            p.kv_quant = "bf16";
            p.max_seq = 786432;
            p.serve_cmd =
                "xe-serve serve"
                " --model " + p.model_dir +
                " --ngram-table ~/models/Qwen4-35B-A3B-PLE/" + p.ple_file +
                " --tp 2 --tp-collective-dtype int8"
                " --dflash --dflash-k 7 --max-seq 786432" +
                (p.low_ram ? nvme_prefix_flags : std::string()) +
                " --port 8000";
            p.notes.push_back("XeBit4.9 fits up to 960K BF16 KV on 2x Pro B60; XeBit8.6 Max fits 256K.");
        } else if (card.id == "b50_16g") {
            p.tier_id = "tp2_b50_32g";
            p.tier_label = "2x " + card.card_name + " (32 GB, TP=2)";
            p.model_tier = "XeBit4.9";
            p.model_repo = "SergiioB/Qwen4-35B-A3B-XeBit4.9";
            p.model_dir = "~/models/Qwen4-35B-A3B-XeBit4.9";
            p.kv_quant = "bf16";
            p.max_seq = 262144;
            p.serve_cmd =
                "xe-serve serve"
                " --model " + p.model_dir +
                " --ngram-table ~/models/Qwen4-35B-A3B-PLE/" + p.ple_file +
                " --tp 2 --tp-collective-dtype int8"
                " --max-concurrent 4 --mtp-k 3 --max-seq 262144" +
                (p.low_ram ? nvme_prefix_flags : std::string()) +
                " --port 8000";
            p.notes.push_back("XeBit4.9 runs 100% VRAM-resident across 2x Pro B50 with 256K BF16 KV.");
        } else {
            p.tier_id = "tp2_b580_24g";
            p.tier_label = "2x " + card.card_name + " (TP=2)";
            p.model_tier = "XeBit4.3";
            p.model_repo = "SergiioB/Qwen4-35B-A3B-XeBit4.3";
            p.model_dir = "~/models/Qwen4-35B-A3B-XeBit4.3";
            p.kv_quant = "int8";
            p.max_seq = 131072;
            p.serve_cmd =
                "xe-serve serve"
                " --model " + p.model_dir +
                " --ngram-table ~/models/Qwen4-35B-A3B-PLE/" + p.ple_file +
                " --tp 2 --tp-collective-dtype int8"
                " --kv-quant int8 --max-seq 131072 --no-mtp" +
                (p.low_ram ? nvme_prefix_flags : std::string()) +
                " --port 8000";
            p.notes.push_back("XeBit4.3 runs 100% resident across 2x 10-12 GB cards without MoE offload.");
        }
    } else if (card.id == "b70_32g") {
        p.tier_id = "b70_32g";
        p.tier_label = "1x " + card.card_name;
        p.model_tier = "XeBit4.9";
        p.model_repo = "SergiioB/Qwen4-35B-A3B-XeBit4.9";
        p.model_dir = "~/models/Qwen4-35B-A3B-XeBit4.9";
        p.ple_file = p.low_ram ? "ngram_lm4_row128.bin" : "ngram_int8_row128.bin";
        p.drafter_addon = "dflash";
        p.kv_quant = "int8";
        p.max_seq = 262144;
        p.moe_cache = false;
        p.serve_cmd =
            "xe-serve serve"
            " --model " + p.model_dir +
            " --ngram-table ~/models/Qwen4-35B-A3B-PLE/" + p.ple_file +
            " --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144"
            " --prefill-layer-slice 2" +
            (p.low_ram ? nvme_prefix_flags : std::string()) +
            " --port 8000";
        p.notes.push_back("For peak aggregate throughput at C=16/32 (515-536 tok/s), omit --dflash and run plain --max-concurrent 16 (or 32) with XE_GDN_SSTATE=bf16 (halves GDN state VRAM 60 -> 30 MiB/slot).");
        p.notes.push_back("Full 1M (1,048,576) single-card allocation fit (measured live to 505K): add --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1.");
    } else if (card.id == "b60_24g") {
        p.tier_id = "b60_24g";
        p.tier_label = "1x " + card.card_name;
        p.model_tier = "XeBit4.3";
        p.model_repo = "SergiioB/Qwen4-35B-A3B-XeBit4.3";
        p.model_dir = "~/models/Qwen4-35B-A3B-XeBit4.3";
        p.ple_file = p.low_ram ? "ngram_lm4_row128.bin" : "ngram_int8_row128.bin";
        p.kv_quant = "int8";
        p.max_seq = 262144;
        p.moe_cache = false;
        p.serve_cmd =
            "xe-serve serve"
            " --model " + p.model_dir +
            " --ngram-table ~/models/Qwen4-35B-A3B-PLE/" + p.ple_file +
            " --max-concurrent 4 --mtp-k 3 --kv-quant int8 --max-seq 262144"
            " --prefill-layer-slice 2" +
            (p.low_ram ? nvme_prefix_flags : std::string()) +
            " --port 8000";
        p.notes.push_back("100% VRAM-resident on 24 GB Pro B60. For code-heavy DFlash-2, install `xe-serve addon install dflash` and use --dflash --dflash-k 7 --max-concurrent 2.");
    } else if (p.low_ram) {
        // 16 GB Host RAM PC paired with any 10-16 GB Arc card (B570 / B580 / Pro B50):
        // 3-tier VRAM -> 4 GiB RAM -> O_DIRECT NVMe + 9.54 GiB LM4 PLE + Tier-3 NVMe prefix cache.
        p.tier_id = card.id;
        p.tier_label = "1x " + card.card_name + " (16 GB RAM PC)";
        p.model_tier = "XeBit4.3";
        p.model_repo = "SergiioB/Qwen4-35B-A3B-XeBit4.3";
        p.model_dir = "~/models/Qwen4-35B-A3B-XeBit4.3";
        p.ple_file = "ngram_lm4_row128.bin";
        p.kv_quant = "int8";
        p.max_seq = 32768;
        p.moe_cache = true;
        p.serve_cmd =
            "xe-serve serve"
            " --model " + p.model_dir +
            " --ngram-table ~/models/Qwen4-35B-A3B-PLE/" + p.ple_file +
            " --moe-cache-slots auto --moe-host-gb 4 --kv-quant int8 --max-seq 32768" +
            nvme_prefix_flags +
            " --no-vision --no-mtp --port 8000";
        p.notes.push_back("3-tier VRAM -> 4 GiB RAM -> O_DIRECT NVMe keeps RAM bounded on 16 GB PCs; store models and ~/cache/xe-nvme on local NVMe.");
    } else if (card.id == "b50_16g") {
        p.tier_id = "b50_16g";
        p.tier_label = "1x " + card.card_name;
        p.model_tier = "XeBit4.3";
        p.model_repo = "SergiioB/Qwen4-35B-A3B-XeBit4.3";
        p.model_dir = "~/models/Qwen4-35B-A3B-XeBit4.3";
        p.ple_file = "ngram_lm4_row128.bin";
        p.kv_quant = "int8";
        p.max_seq = 131072;
        p.moe_cache = true;
        p.serve_cmd =
            "xe-serve serve"
            " --model " + p.model_dir +
            " --ngram-table ~/models/Qwen4-35B-A3B-PLE/" + p.ple_file +
            " --moe-cache-slots auto --moe-host-gb 14 --mtp-k 2 --kv-quant int8 --max-seq 131072"
            " --prefill-layer-slice 2 --port 8000";
        p.notes.push_back("--moe-host-gb 14 mirrors all XeBit4.3 routed experts in pinned host RAM (zero NVMe expert reads) while LM4 PLE stays compact at 9.54 GiB.");
    } else if (card.id == "b580_12g") {
        p.tier_id = "b580_12g";
        p.tier_label = "1x " + card.card_name;
        p.model_tier = "XeBit4.3";
        p.model_repo = "SergiioB/Qwen4-35B-A3B-XeBit4.3";
        p.model_dir = "~/models/Qwen4-35B-A3B-XeBit4.3";
        p.ple_file = "ngram_int8_row128.bin";
        p.kv_quant = "int8";
        p.max_seq = 131072;
        p.moe_cache = true;
        p.serve_cmd =
            "xe-serve serve"
            " --model " + p.model_dir +
            " --ngram-table ~/models/Qwen4-35B-A3B-PLE/" + p.ple_file +
            " --moe-cache-slots auto --mtp-k 2 --kv-quant int8 --max-seq 131072"
            " --prefill-layer-slice 2 --no-vision --port 8000";
        p.notes.push_back("Built-in 1207 MTP K=2 uses only 11 MoE slots (~0.5 GiB). Use --mtp-k 3 for code-heavy tasks or --no-mtp for maximum cache slots.");
    } else {
        // B570 10G + 32+ GB RAM
        p.tier_id = "b570_10g";
        p.tier_label = "1x " + card.card_name;
        p.model_tier = "XeBit4.3";
        p.model_repo = "SergiioB/Qwen4-35B-A3B-XeBit4.3";
        p.model_dir = "~/models/Qwen4-35B-A3B-XeBit4.3";
        p.ple_file = "ngram_int8_row128.bin";
        p.kv_quant = "int8";
        p.max_seq = 32768;
        p.moe_cache = true;
        p.serve_cmd =
            "xe-serve serve"
            " --model " + p.model_dir +
            " --ngram-table ~/models/Qwen4-35B-A3B-PLE/" + p.ple_file +
            " --moe-cache-slots auto --kv-quant int8 --max-seq 32768"
            " --prefill-layer-slice 2 --no-vision --no-mtp --port 8000";
        p.notes.push_back("Alternative 100% VRAM-resident model on 10 GB B570: Gemma-4 12B Dense XeBit4 (8.82 GiB @ 32K with --kv-dtype bf16-shared).");
    }

    p.download_cmds.push_back("hf download " + p.model_repo + " --local-dir " + p.model_dir);
    p.download_cmds.push_back("hf download " + p.ple_repo + " --include " + p.ple_file + " --local-dir ~/models/Qwen4-35B-A3B-PLE");
    if (!p.drafter_addon.empty()) {
        p.download_cmds.push_back("xe-serve addon install " + p.drafter_addon);
    }

    p.agent_claude_cmd   = "xe-serve agent claude --model " + p.model_dir;
    p.agent_codex_cmd    = "xe-serve agent codex --model " + p.model_dir;
    p.agent_pi_cmd       = "xe-serve agent pi --model " + p.model_dir;
    p.agent_opencode_cmd = "xe-serve agent opencode --model " + p.model_dir;

    p.notes.push_back("Tip: keep desktop monitors on your iGPU when possible (compositor load on the inference Arc card can reduce decode speed).");
    return p;
}

inline std::string format_quickstart_text(const QuickstartPlan& p) {
    std::ostringstream oss;
    char hw_line[512];
    std::snprintf(hw_line, sizeof(hw_line),
                  "  Tier:     %s (%s, %d GB/s)\n"
                  "  VRAM:     %dx %.1f GiB (%.1f GiB total)\n"
                  "  Host RAM: %.1f GiB (%s)\n"
                  "  Model:    %s (%s, PLE=%s, max_seq=%d, kv=%s)\n",
                  p.tier_label.c_str(), p.arch.c_str(), p.bandwidth_gbs,
                  p.gpus, p.per_gpu_vram_gb, p.total_vram_gb,
                  p.host_ram_gb, p.ram_tier_label.c_str(),
                  p.model_repo.c_str(), p.model_tier.c_str(), p.ple_file.c_str(),
                  p.max_seq, p.kv_quant.c_str());

    oss << "xe-serve " << XE_SERVE_VERSION << " — Battlemage Hardware Quickstart Advisor\n\n"
        << "Detected profile:\n" << hw_line << "\n"
        << "Step 1 — Download optimal model & PLE table:\n";
    for (const auto& cmd : p.download_cmds) {
        oss << "  " << cmd << "\n";
    }
    oss << "\nStep 2 — Start tuned server:\n"
        << "  " << p.serve_cmd << "\n"
        << "\nStep 3 — Launch a coding harness against the running server (pick one):\n"
        << "  " << p.agent_claude_cmd << "\n"
        << "  " << p.agent_codex_cmd << "\n"
        << "  " << p.agent_pi_cmd << "\n"
        << "  " << p.agent_opencode_cmd << "\n";
    if (!p.notes.empty()) {
        oss << "\nNotes:\n";
        for (const auto& n : p.notes) {
            oss << "  - " << n << "\n";
        }
    }
    return oss.str();
}

inline JsonVal jv_num(double v) {
    JsonVal j;
    j.type = JsonVal::Number;
    j.num = v;
    j.is_int = false;
    return j;
}

inline std::string format_quickstart_json(const QuickstartPlan& p) {
    JsonVal root = proto::jv_obj();
    root.obj["schema_version"] = proto::jv_int(1);
    root.obj["xe_serve_version"] = proto::jv_str(XE_SERVE_VERSION);

    JsonVal hw = proto::jv_obj();
    hw.obj["tier_id"] = proto::jv_str(p.tier_id);
    hw.obj["tier_label"] = proto::jv_str(p.tier_label);
    hw.obj["arch"] = proto::jv_str(p.arch);
    hw.obj["bandwidth_gbs"] = proto::jv_int(p.bandwidth_gbs);
    hw.obj["gpus"] = proto::jv_int(p.gpus);
    hw.obj["per_gpu_vram_gb"] = jv_num(std::round(p.per_gpu_vram_gb * 100.0) / 100.0);
    hw.obj["total_vram_gb"] = jv_num(std::round(p.total_vram_gb * 100.0) / 100.0);
    hw.obj["ram_gb"] = jv_num(std::round(p.host_ram_gb * 100.0) / 100.0);
    hw.obj["low_ram"] = proto::jv_bool(p.low_ram);
    hw.obj["ram_tier"] = proto::jv_str(p.ram_tier_label);

    JsonVal devs = proto::jv_arr();
    for (const auto& d : p.detected_devices) {
        JsonVal dj = proto::jv_obj();
        dj.obj["name"] = proto::jv_str(d.name);
        dj.obj["vram_gb"] = jv_num(std::round(((double)d.vram_bytes / 1073741824.0) * 100.0) / 100.0);
        char pci_hex[16];
        std::snprintf(pci_hex, sizeof(pci_hex), "0x%04x", d.device_id);
        dj.obj["pci_id"] = proto::jv_str(pci_hex);
        dj.obj["arch"] = proto::jv_str(d.arch_tag);
        devs.arr.push_back(std::move(dj));
    }
    hw.obj["detected_devices"] = std::move(devs);
    root.obj["hardware"] = std::move(hw);

    JsonVal rec = proto::jv_obj();
    rec.obj["model_repo"] = proto::jv_str(p.model_repo);
    rec.obj["model_tier"] = proto::jv_str(p.model_tier);
    rec.obj["model_dir"] = proto::jv_str(p.model_dir);
    rec.obj["ple_repo"] = proto::jv_str(p.ple_repo);
    rec.obj["ple_file"] = proto::jv_str(p.ple_file);
    rec.obj["drafter_addon"] = proto::jv_str(p.drafter_addon);
    rec.obj["max_seq"] = proto::jv_int(p.max_seq);
    rec.obj["kv_quant"] = proto::jv_str(p.kv_quant);
    rec.obj["tp"] = proto::jv_int(p.tp);
    rec.obj["moe_cache"] = proto::jv_bool(p.moe_cache);
    root.obj["recommendation"] = std::move(rec);

    JsonVal steps = proto::jv_obj();
    JsonVal dl = proto::jv_arr();
    for (const auto& cmd : p.download_cmds) dl.arr.push_back(proto::jv_str(cmd));
    steps.obj["download"] = std::move(dl);
    steps.obj["serve"] = proto::jv_str(p.serve_cmd);
    JsonVal agents = proto::jv_obj();
    agents.obj["claude"] = proto::jv_str(p.agent_claude_cmd);
    agents.obj["codex"] = proto::jv_str(p.agent_codex_cmd);
    agents.obj["pi"] = proto::jv_str(p.agent_pi_cmd);
    agents.obj["opencode"] = proto::jv_str(p.agent_opencode_cmd);
    steps.obj["agents"] = std::move(agents);
    root.obj["steps"] = std::move(steps);

    JsonVal notes = proto::jv_arr();
    for (const auto& n : p.notes) notes.arr.push_back(proto::jv_str(n));
    root.obj["notes"] = std::move(notes);

    return json_stringify(root) + "\n";
}

// Select discrete Battlemage GPUs over integrated GPUs when multiple devices are visible.
inline std::vector<DetectedGpu> select_primary_gpus(const std::vector<DetectedGpu>& all) {
    std::vector<DetectedGpu> bmg;
    for (const auto& d : all) {
        if (d.arch_tag == "bmg_g21" || d.arch_tag == "bmg_g31") {
            bmg.push_back(d);
        }
    }
    if (!bmg.empty()) return bmg;
    std::vector<DetectedGpu> discrete;
    for (const auto& d : all) {
        if (d.vram_bytes >= (6ULL << 30)) discrete.push_back(d);
    }
    if (!discrete.empty()) return discrete;
    return all;
}

inline void print_quickstart_usage() {
    std::fprintf(stderr,
        "Usage: xe-serve quickstart [--json] [--ram-gb N] [--vram-gb N] [--gpus N]\n\n"
        "Auto-detects Intel Arc Battlemage GPUs (Level-Zero PCI ID / VRAM) and host RAM\n"
        "(/proc/meminfo) and prints a copy-paste 3-step recipe (download, serve, agent).\n\n"
        "Options:\n"
        "  --json        Emit machine-readable JSON to stdout\n"
        "  --vram-gb N   Override per-GPU VRAM in GiB/GB (e.g. 10, 12, 16, 24, 32)\n"
        "  --ram-gb N    Override host RAM in GiB/GB (e.g. 16, 32, 64)\n"
        "  --gpus N      Override GPU count (1..16, e.g. 2 for TP=2)\n"
        "  -h, --help    Show this help message\n");
}

inline int run_quickstart_subcommand(int argc, char** argv, const ProbeDevicesFn& probe_devices,
                                     std::string* captured_out = nullptr,
                                     std::string* captured_err = nullptr) {
    auto emit_out = [&](const std::string& s) {
        if (captured_out) *captured_out += s;
        else { std::fputs(s.c_str(), stdout); std::fflush(stdout); }
    };
    auto emit_err = [&](const std::string& s) {
        if (captured_err) *captured_err += s;
        else { std::fputs(s.c_str(), stderr); std::fflush(stderr); }
    };

    bool as_json = false;
    bool has_vram_override = false;
    bool has_ram_override = false;
    bool has_gpus_override = false;
    double vram_gb_override = 0.0;
    double ram_gb_override = 0.0;
    int gpus_override = 1;

    auto parse_pos_double = [](const std::string& flag, const std::string& raw, double max_val) -> double {
        size_t idx = 0;
        double v = 0.0;
        try {
            v = std::stod(raw, &idx);
        } catch (const std::exception&) {
            throw std::runtime_error("Invalid number for " + flag + ": " + raw);
        }
        if (idx != raw.size() || !std::isfinite(v) || v <= 0.0 || v > max_val) {
            throw std::runtime_error(flag + " must be a finite number in (0, " + std::to_string((int)max_val) + "] (got '" + raw + "')");
        }
        return v;
    };
    auto parse_pos_int = [](const std::string& flag, const std::string& raw, int min_v, int max_v) -> int {
        size_t idx = 0;
        int v = 0;
        try {
            v = std::stoi(raw, &idx);
        } catch (const std::exception&) {
            throw std::runtime_error("Invalid integer for " + flag + ": " + raw);
        }
        if (idx != raw.size() || v < min_v || v > max_v) {
            throw std::runtime_error(flag + " must be an integer in " + std::to_string(min_v) + ".." +
                                     std::to_string(max_v) + " (got '" + raw + "')");
        }
        return v;
    };

    try {
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                if (captured_err) {
                    *captured_err += "Usage: xe-serve quickstart [--json] [--ram-gb N] [--vram-gb N] [--gpus N]\n";
                } else {
                    print_quickstart_usage();
                }
                return 0;
            } else if (a == "--json") {
                as_json = true;
            } else if (a == "--vram-gb") {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for --vram-gb");
                vram_gb_override = parse_pos_double("--vram-gb", argv[++i], 1024.0);
                has_vram_override = true;
            } else if (a == "--ram-gb") {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for --ram-gb");
                ram_gb_override = parse_pos_double("--ram-gb", argv[++i], 16384.0);
                has_ram_override = true;
            } else if (a == "--gpus") {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for --gpus");
                gpus_override = parse_pos_int("--gpus", argv[++i], 1, 16);
                has_gpus_override = true;
            } else {
                throw std::runtime_error("Unknown option for quickstart: " + a);
            }
        }
    } catch (const std::exception& e) {
        emit_err(std::string("Error: ") + e.what() + "\n");
        return 1;
    }

    HardwareInput hw;
    hw.overrides_used = has_vram_override || has_ram_override || has_gpus_override;

    if (!has_vram_override) {
        std::vector<DetectedGpu> probed = probe_devices ? probe_devices() : std::vector<DetectedGpu>{};
        std::vector<DetectedGpu> selected = select_primary_gpus(probed);
        if (selected.empty()) {
            emit_err("Error: No Intel Level-Zero GPU detected. Pass --vram-gb <10|12|16|24|32> [--ram-gb <16|32>] [--gpus <1|2>] "
                     "to generate a recipe for target hardware.\n");
            return 1;
        }
        hw.detected_devices = selected;
        hw.gpus = has_gpus_override ? gpus_override : (int)selected.size();
        // Use the minimum per-GPU VRAM across selected cards so recipes never overflow the smallest card.
        uint64_t min_vram = selected[0].vram_bytes;
        for (const auto& d : selected) {
            if (d.vram_bytes > 0 && (min_vram == 0 || d.vram_bytes < min_vram)) min_vram = d.vram_bytes;
        }
        hw.per_gpu_vram_gb = (double)min_vram / 1073741824.0;
        hw.primary_device_id = selected[0].device_id;
        hw.primary_device_name = selected[0].name;
    } else {
        hw.gpus = has_gpus_override ? gpus_override : 1;
        hw.per_gpu_vram_gb = vram_gb_override;
    }

    if (has_ram_override) {
        hw.host_ram_gb = ram_gb_override;
    } else {
        const HostMemInfo mi = read_host_meminfo();
        hw.host_ram_gb = (mi.total_bytes > 0) ? ((double)mi.total_bytes / 1073741824.0) : 32.0;
    }

    const QuickstartPlan plan = build_quickstart_plan(hw);
    emit_out(as_json ? format_quickstart_json(plan) : format_quickstart_text(plan));
    return 0;
}

} // namespace xe2::quickstart
