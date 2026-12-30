// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Engine-family-aware zero-flag launch recommendations (included by hardware_policy.hpp).

#include "hardware_policy.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace xe2::hwpolicy {

// ---- recommendation --------------------------------------------------------------------------------

struct Recommendation {
    std::string profile;                // stable id of the matrix row
    std::string model;
    std::string quant;
    std::string command;                // copy-paste `xe-serve serve ...`
    std::vector<std::string> notes;
};

inline uint64_t gib(uint64_t bytes) { return bytes >> 30; }

inline std::string host_cache_gb(const HostMemory& mem) {
    const uint64_t total_gib = gib(mem.total ? mem.total : mem.budget);
    return std::to_string(total_gib > 32 ? total_gib - 24 : std::max<uint64_t>(8, total_gib / 2));
}

// Exact raw routed-expert bytes from safetensors headers, without mapping shard payloads. The headers
// are flat JSON objects; every expert tensor entry carries data_offsets. Malformed/truncated headers
// make the advisory value unknown (0), while engine loading remains fail-closed elsewhere.
inline uint64_t scan_safetensors_expert_bytes(const std::string& dir) {
    uint64_t total = 0;
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (ent.path().extension() != ".safetensors") continue;
        std::ifstream f(ent.path(), std::ios::binary);
        unsigned char le[8]{};
        if (!f.read(reinterpret_cast<char*>(le), 8)) continue;
        uint64_t n = 0;
        for (int i = 0; i < 8; ++i) n |= uint64_t(le[i]) << (i * 8);
        if (n == 0 || n > (256ULL << 20)) continue;
        std::string h(n, '\0');
        if (!f.read(h.data(), static_cast<std::streamsize>(n))) continue;
        size_t pos = 0;
        while ((pos = h.find("\"model.language_model.layers.", pos)) != std::string::npos) {
            const size_t end = h.find('}', pos);
            const size_t expert = h.find(".mlp.experts.", pos);
            const size_t off = h.find("\"data_offsets\"", pos);
            unsigned long long a = 0, b = 0;
            if (expert != std::string::npos && (end == std::string::npos || expert < end) &&
                off != std::string::npos && (end == std::string::npos || off < end) &&
                std::sscanf(h.c_str() + off, "\"data_offsets\":[%llu,%llu]", &a, &b) == 2 && b > a) {
                total += b - a;
            }
            if (end == std::string::npos) break;
            pos = end + 1;
        }
    }
    return total;
}

inline bool is_kroq_quant_metadata(const std::string& quant, const std::string& quant_fmt) noexcept {
    return quant == "kroq" || quant == "kroq_v1" || quant == "kroq_v1.0" ||
           quant == "xefitq" || quant == "xefitq_v4" || quant == "xefitq_v4p1" ||
           quant_fmt.find("kroq") != std::string::npos ||
           quant_fmt.find("xefitq") != std::string::npos;
}

// Header-only safetensors probe for canonical KRQ1/KRZ1 and legacy XEV4/XEZ4 checkpoints.
inline bool dir_has_kroq_safetensors_header(const std::string& dir) {
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (ent.path().extension() != ".safetensors") continue;
        std::ifstream sf(ent.path(), std::ios::binary);
        unsigned char le[8]{};
        if (!sf.read(reinterpret_cast<char*>(le), 8)) continue;
        uint64_t hn = 0;
        for (int i = 0; i < 8; ++i) hn |= uint64_t(le[i]) << (i * 8);
        if (hn == 0 || hn > (256ULL << 20)) continue;
        std::string hdr(hn, '\0');
        if (!sf.read(hdr.data(), static_cast<std::streamsize>(hn))) continue;
        if (hdr.find(".kroq_v1.header\"") != std::string::npos ||
            hdr.find(".kroq.header\"") != std::string::npos ||
            hdr.find(".kroq_v1_zipf.header\"") != std::string::npos ||
            hdr.find(".kroq_zipf.header\"") != std::string::npos ||
            hdr.find(".kroq.zipf.header\"") != std::string::npos ||
            hdr.find(".krz1.header\"") != std::string::npos ||
            hdr.find(".xefitq_v4p1.header\"") != std::string::npos ||
            hdr.find(".xefitq_v4.header\"") != std::string::npos ||
            hdr.find(".xefitq.header\"") != std::string::npos ||
            hdr.find(".xefitq_v4p1_zipf.header\"") != std::string::npos ||
            hdr.find(".xefitq_zipf.header\"") != std::string::npos ||
            hdr.find(".xez4.header\"") != std::string::npos) return true;
    }
    return false;
}

inline uint64_t ngram_sidecar_file_bytes(const std::string& dir) {
    static const char* names[] = {"ngram_embedding.safetensors", "ngram_lm4_row160.bin", "ngram_int8_row160.bin",
                                  "ngram_lm4.bin", "ngram_int8_row128.bin", "ngram_lm4_row128.bin", "ngram_bf16.bin",
                                  "ngram_int4_had128.bin"};
    std::error_code ec;
    for (const char* n : names) {
        const uint64_t z = fs::file_size(fs::path(dir) / n, ec);
        if (!ec && z > 0) return z;
        ec.clear();
    }
    return 0;
}

inline double ceil_tenth(double v) { return std::ceil(v * 10.0 - 1e-9) / 10.0; }

// Host expert-tier ceiling for Flash-Next: 4 GiB on 16 GB-class machines, 16 GiB on 32 GB-class,
// then total RAM minus max(12 GiB, 22%) so the OS and serving runtime keep real headroom.
inline double flash180_host_cap_gib(uint64_t ram_gib) {
    if (ram_gib <= 20) return 4.0;
    if (ram_gib <= 40) return 16.0;
    const double reserve = std::max(12.0, std::floor((double)ram_gib * 0.22));
    return std::min(44.0, std::max(16.0, std::floor((double)ram_gib - reserve)));
}

// Rows follow the Quick Card Picker (Qwen4-35B-A3B) and the giant-MoE matrix in
// skills/xe-serve-model-playbooks/large-moe-shared.md. VRAM is per card.
inline Recommendation recommend(const Topology& t, const ModelProfile& m, const Decision& cold) {
    Recommendation r;
    const uint64_t ram_gib = gib(t.mem.total ? t.mem.total : t.mem.budget);
    const bool is_igpu = (t.gpu.arch == "lnl_m" || t.gpu.arch == "ptl");
    const uint64_t vram = is_igpu ? ram_gib : gib(t.gpu.vram_bytes);
    const int gpus = is_igpu ? 1 : std::max(1, t.gpu.count);
    const Engine eng = engine_from_model_type(m.model_type);
    const std::string canon_type = canonical_model_family(m.model_type);
    const std::string fmt_label = m.format == ModelFormat::Unknown ? std::string("checkpoint format")
                                                                    : std::string(model_format_name(m.format));
    std::string cc;
    if (cold.requested != CpuColdRequest::Off && cold.enabled) cc = " --moe-cpu-cold on";

    // Generic glm* aliases are not the GLM-5.3-Flash engine that main.cpp validates; never
    // auto-inject family flags for an unrecognized GLM variant.
    if (eng == Engine::GlmFlash && canon_type != "glm5_next") {
        r.profile = "generic-failsafe";
        r.model = m.model_type.empty() ? std::string("unknown model_type") : m.model_type;
        r.quant = fmt_label;
        r.command = "xe-serve serve --model <model-dir>";
        r.notes.push_back("Unrecognized GLM model_type '" + (m.model_type.empty() ? std::string("<empty>") : m.model_type) +
                          "': no auto-tuned flags are injected; pass engine flags explicitly.");
        return r;
    }

    if (eng == Engine::MuseGlimmer) {
        const uint64_t total_vram = vram * static_cast<uint64_t>(gpus);
        const bool is_bf16 = (m.format == ModelFormat::Bf16) ||
                             (m.format == ModelFormat::Unknown && m.weights_bytes > (40ULL << 30));
        const bool is_nvfp4 = (m.format == ModelFormat::Nvfp4);
        if (is_bf16) {
            r.model = "Muse-Glimmer-1.5-30B";
            r.quant = "BF16 (~56 GiB LLM)";
        } else if (is_nvfp4) {
            r.model = "Muse-Glimmer-1.5-30B-NVFP4";
            r.quant = "NVFP4 (~16 GiB)";
        } else {
            r.model = "Muse-Glimmer-1.5-30B-INT4";
            r.quant = "INT4 QAT fractional_q4 gs=256 (~14.1 GiB LLM, 16.0 GB w/ vision)";
        }
        std::string cmd = "xe-serve serve --model <model-dir>";
        if (gpus >= 3) {
            r.profile = "muse-glimmer-15-multi-pp";
            cmd += " --pp auto --devices all --max-seq 1048576";
            if (is_bf16 && total_vram < 72) cmd += " --kv-quant int4 --no-vision";
            else if (!is_bf16 && total_vram < 36) cmd += " --kv-quant int4";
        } else if (gpus == 2) {
            if (is_bf16 && total_vram < 72) {
                r.profile = "muse-glimmer-15-2gpu-pp-bf16";
                cmd += " --pp auto --devices all --kv-quant int4 --max-seq 262144 --no-vision";
                if (total_vram < 60) {
                    r.notes.push_back("BF16 30B (~56 GiB) needs at least 2x 32 GB (64 GB total) VRAM; prefer INT4 QAT or EXL3 on smaller rigs.");
                }
            } else {
                r.profile = "muse-glimmer-15-2gpu-tp";
                cmd += " --tp 2 --dflash <assistant-dir> --dflash-k 15 --max-seq 1048576";
                if (total_vram < 36 || is_bf16) cmd += " --kv-quant int4";
                if (vram < 15) cmd += " --no-vision";
                if (total_vram < 22) {
                    r.notes.push_back("Dense INT4 + DFlash-2 needs at least 2x 12 GB (24 GB total) for --tp 2.");
                }
            }
        } else if (vram >= 28) {
            r.profile = "muse-glimmer-15-32gb";
            cmd += " --dflash <assistant-dir> --dflash-k 15 --kv-quant int4 --max-seq 262144";
            r.notes.push_back("100% resident (~14.1 GiB INT4 LLM + ~1.8 GiB DFlash-2 + ~1.0 GiB Q4 KV @ 256K). For 1M single-card context, raise --max-seq 1048576 (~3.9 GiB Q4 KV).");
        } else if (vram >= 20) {
            r.profile = "muse-glimmer-15-24gb";
            cmd += " --dflash <assistant-dir> --dflash-k 15 --kv-quant int4 --max-seq 262144";
            r.notes.push_back("100% resident (~14.1 GiB INT4 LLM + ~1.8 GiB DFlash-2 + ~1.0 GiB Q4 KV @ 256K).");
        } else if (vram >= 14) {
            r.profile = "muse-glimmer-15-16gb";
            cmd += " --kv-quant int4 --max-seq 65536 --no-vision";
            r.notes.push_back("100% resident on 16 GB (~14.1 GiB INT4 LLM + ~0.25 GiB Q4 KV @ 64K; vision and DFlash-2 omitted for 16 GB headroom).");
            if (is_nvfp4) {
                r.notes.push_back("NVFP4 (~16 GiB) is tight on 16 GB VRAM; prefer Muse-Glimmer-1.5-30B-INT4 (~14.1 GiB LLM) with --no-vision.");
            }
        } else {
            r.profile = "muse-glimmer-15-insufficient-vram";
            cmd += " --kv-quant int4 --max-seq 65536 --no-vision";
            r.notes.push_back("Dense checkpoint (~14.1 GiB INT4 LLM, no MoE offload) exceeds a single 10-12 GB card; use 1x 16 GB (Pro B50) or 2x 12 GB (2x B580 --tp 2).");
        }
        r.command = cmd;
        if (is_bf16 && total_vram < 56) {
            r.notes.push_back("BF16 checkpoint (~56 GiB LLM) exceeds available VRAM; use Muse-Glimmer-1.5-30B-INT4 (~14.1 GiB), NVFP4 (~16 GiB), or 2x 32 GB / 4x GPUs.");
        }
        r.notes.push_back("KV cache uses only 13 global NoPE layers (2 KV heads x 128; 39 SWA-2048 layers = fixed ~40 MiB): BF16 ~13.0 GiB @ 1M (~3.25 GiB @ 256K), Q4 int4 ~3.9 GiB @ 1M (~1.0 GiB @ 256K).");
        r.notes.push_back("Dense model (no MoE offload): CPU-cold stays off.");
        return r;
    }

    if (eng == Engine::NemoChonk) {
        const bool is_flash = (m.weights_bytes > (120ULL << 30));
        const uint64_t total_vram = vram * static_cast<uint64_t>(gpus);
        r.profile = is_flash ? "nemochonk-flash-422b" : "nemochonk-nano-95b";
        r.model = is_flash ? "Mistral 5 / NemoChonk Flash 422B-A24B MXFP4" : "Mistral 5 / NemoChonk Nano 95B-A7B MXFP4";
        r.quant = "Native MXFP4 + FP8 dense";
        std::string cmd = "xe-serve serve --model <model-dir>";
        if (is_flash) {
            if (total_vram >= 248) {
                cmd += " --pp auto --devices all --mtp-k 3 --max-seq 262144";
            } else if (gpus >= 4) {
                cmd += " --pp auto --devices all --moe-host-gb " + host_cache_gb(t.mem) +
                       " --mtp-k 3 --moe-hot-profile ~/.cache/xe-serve/flash422b.nchp --max-seq 131072";
            } else if (gpus == 2 && total_vram >= 56) {
                const uint64_t safe_h = (ram_gib <= 68)
                    ? std::min<uint64_t>(42, ram_gib > 22 ? ram_gib - 20 : 16)
                    : std::min<uint64_t>(190, ram_gib > 24 ? (uint64_t)(ram_gib * 78ULL / 100ULL) : 42);
                cmd += " --tp 2 --moe-host-gb " + std::to_string(safe_h) +
                       " --mtp-k 3 --moe-hot-profile ~/.cache/xe-serve/flash422b.nchp --max-seq 65536";
            } else {
                if (gpus > 1) cmd += " --pp auto --devices all";
                cmd += " --moe-host-gb " + host_cache_gb(t.mem) +
                       " --mtp-k 3 --moe-hot-profile ~/.cache/xe-serve/flash422b.nchp --max-seq 65536";
            }
        } else {
            if (gpus == 2 && total_vram >= 56) {
                cmd += " --tp 2 --mtp-k 3 --max-seq 262144";
            } else if (gpus >= 3 && total_vram >= 66) {
                cmd += " --pp auto --devices all --mtp-k 3 --max-seq 262144";
            } else {
                if (gpus > 1) cmd += " --pp auto --devices all";
                cmd += " --moe-host-gb " + host_cache_gb(t.mem) +
                       " --mtp-k 3 --moe-hot-profile ~/.cache/xe-serve/nano95b.nchp --max-seq 131072";
            }
        }
        if (m.expert_offload && !cc.empty()) cmd += cc;
        r.command = cmd;
        if (m.expert_offload && !cold.enabled) {
            r.notes.push_back("CPU-cold stays off by default; opt in with --moe-cpu-cold on (or XE_MOE_CPU_COLD=1) only on fast AVX2+FMA CPUs if 3-tier RAM-bound.");
        }
        if (t.storage.kind == StorageKind::Nvme && t.storage.nvme_gen == 3) r.notes.push_back("NVMe Gen3 reads about 2.4 GB/s; Gen4 reads about 6.5 GB/s.");
        if (t.storage.kind == StorageKind::Ssd || t.storage.kind == StorageKind::Hdd) r.notes.push_back("Cold experts stream from the models directory; SATA and HDD are several times slower than NVMe.");
        return r;
    }

    const bool giant = eng == Engine::DeepSeekV41 || eng == Engine::GlmFlash;
    if (giant) {
        r.profile = eng == Engine::DeepSeekV41 ? "giant-moe-deepseek-v41" : "giant-moe-glm-flash";
        r.model = eng == Engine::DeepSeekV41 ? "DeepSeek-V4.1-Flash 1214 EXL3 2.5bpw + matching Engram" : "GLM-5.3-Flash EXL3 2.5bpw";
        r.quant = "EXL3 mul1 2.5 bpw";
        std::string cmd = "xe-serve serve --model <model-dir>";
        if (eng == Engine::DeepSeekV41) cmd += " --engram-dir <engram-dir>";
        if (gpus > 1) cmd += " --pp auto --devices all";
        cmd += " --moe-host-gb " + host_cache_gb(t.mem);
        if (eng == Engine::DeepSeekV41) {
            cmd += std::string(" --max-seq ") + (gpus > 1 ? "131072" : "65536");
            if (m.embedded_mtp) cmd += " --dspark 5";
            cmd += " --compact-threshold 0.85";
        }
        r.command = cmd;
        if (t.storage.kind == StorageKind::Nvme && t.storage.nvme_gen == 3) r.notes.push_back("NVMe Gen3 reads about 2.4 GB/s; Gen4 reads about 6.5 GB/s. Keep more experts in RAM or move the models to a Gen4 drive.");
        if (t.storage.kind == StorageKind::Ssd || t.storage.kind == StorageKind::Hdd) r.notes.push_back("Cold experts stream from the models directory; SATA and HDD are several times slower than NVMe.");
        if (ram_gib < 64) r.notes.push_back("Below 64 GiB RAM the host expert tier is small; expect most cold experts to stream from NVMe.");
        return r;
    }

    const auto conservative_max_seq = [](uint64_t vram_budget_gib) -> int {
        if (vram_budget_gib >= 24) return 131072;
        if (vram_budget_gib >= 12) return 65536;
        return 32768;
    };
    const auto clamp_max_seq = [&](int seq) -> int {
        if (m.max_position_embeddings > 0 && seq > m.max_position_embeddings) return m.max_position_embeddings;
        return seq;
    };
    const std::string max_seq_flag =
        " --max-seq " + std::to_string(clamp_max_seq(conservative_max_seq(vram * static_cast<uint64_t>(gpus))));
    // NemotronH / LFM3 / Hy4.1 run on a single GPU: size their context from one card's VRAM.
    const std::string single_gpu_max_seq_flag =
        " --max-seq " + std::to_string(clamp_max_seq(conservative_max_seq(vram)));

    // Families without a tuned VRAM matrix still get safe, engine-compatible zero-flag defaults:
    // only flags the target engine's fail-closed validator accepts for that family.
    if (eng == Engine::Qwen4Dense) {
        r.profile = "qwen4-dense-default";
        r.model = "Qwen4-Dense";
        r.quant = fmt_label;
        r.command = "xe-serve serve --model <model-dir>" + max_seq_flag;
        r.notes.push_back("Dense Qwen4 has no routed experts: no --moe-cache-slots, --mtp-k, --dflash, --max-concurrent or --prefill-layer-slice injection.");
        return r;
    }
    if (eng == Engine::Qwen3Hybrid) {
        r.profile = "qwen3-hybrid-default";
        r.model = "Qwen3.5/3.8 Hybrid";
        r.quant = fmt_label;
        const bool kv_int8_ok = (canon_type == "qwen3_5" || canon_type == "qwen3_5_text");
        r.command = std::string("xe-serve serve --model <model-dir>") +
                    (kv_int8_ok ? " --kv-quant int8" : "") + max_seq_flag;
        if (kv_int8_ok)
            r.notes.push_back("Qwen3.5/3.8 hybrid accepts BF16 or INT8 KV only; no --mtp-k, --prefill-layer-slice, --moe-cache-slots or --dflash flags are injected.");
        else
            r.notes.push_back("This hybrid alias is not mapped to the Qwen3.5/3.8 KV-int8 validator; BF16 KV stays the safe default and no engine-specific flags are injected.");
        return r;
    }
    if (eng == Engine::LlamaDense) {
        r.profile = "llama-dense-default";
        r.model = (m.model_type == "qwen3") ? "Qwen3-Dense" : "Llama-Dense";
        r.quant = fmt_label;
        r.command = "xe-serve serve --model <model-dir> --kv-quant int8" + max_seq_flag;
        r.notes.push_back("Dense Llama/Qwen3 accepts BF16 or INT8 KV only; no --mtp-k, --prefill-layer-slice or --moe-cache-slots flags are injected.");
        return r;
    }
    if (eng == Engine::Gemma4) {
        r.profile = "gemma4-default";
        r.model = "Gemma-4";
        r.quant = fmt_label;
        r.command = "xe-serve serve --model <model-dir>" + max_seq_flag;
        r.notes.push_back("Gemma-4 uses BF16 KV only; no --kv-quant, --mtp-k, --prefill-layer-slice or --moe-cache-slots flags are injected.");
        return r;
    }
    if (eng == Engine::NemotronH) {
        r.profile = "nemotron-h-default";
        r.model = "NemotronH";
        r.quant = fmt_label;
        r.command = "xe-serve serve --model <model-dir>" + single_gpu_max_seq_flag;
        r.notes.push_back("NemotronH uses BF16 KV on one GPU; no --kv-quant, --tp, --pp, --mtp-k, --max-concurrent or --prefill-layer-slice flags are injected.");
        return r;
    }
    if (eng == Engine::Lfm3) {
        r.profile = "lfm3-single-gpu";
        r.model = "LFM3";
        r.quant = fmt_label;
        r.command = "xe-serve serve --model <model-dir>" + single_gpu_max_seq_flag;
        r.notes.push_back("LFM3 is a single-GPU C1 BF16 engine: no --kv-quant, --max-concurrent, --mtp-k, --prefill-layer-slice, --tp or --pp flags are injected.");
        return r;
    }
    if (eng == Engine::Hy41) {
        r.profile = "hy41-default";
        r.model = "Hy4.1-Flash";
        r.quant = fmt_label;
        r.command = "xe-serve serve --model <model-dir>" + single_gpu_max_seq_flag;
        r.notes.push_back("Hy4.1-flash uses BF16 KV with batch 1: no --kv-quant, --max-concurrent, --mtp-k or --prefill-layer-slice flags are injected.");
        return r;
    }
    if (eng == Engine::Inkling2) {
        r.profile = "inkling2-default";
        r.model = "Inkling-2";
        r.quant = fmt_label;
        r.command = "xe-serve serve --model <model-dir>" + max_seq_flag;
        r.notes.push_back("Inkling-2 uses BF16 KV; no --kv-quant, --mtp-k or --prefill-layer-slice flags are injected.");
        return r;
    }
    if (eng == Engine::Other) {
        r.profile = "generic-failsafe";
        r.model = m.model_type.empty() ? std::string("unknown model_type") : m.model_type;
        r.quant = fmt_label;
        r.command = "xe-serve serve --model <model-dir>";
        r.notes.push_back("Unrecognized model_type '" + (m.model_type.empty() ? std::string("<empty>") : m.model_type) +
                          "': no auto-tuned flags are injected; pass engine flags explicitly.");
        return r;
    }

    // Qwen3.8-Flash-Next 180B: v0.19.0 zero-NVMe-stall recipes. Homogeneous 2x32 GB
    // uses EP for decode; mixed cards stay on the capacity-aware pipeline planner.
    const bool flash180 = (m.model_type == "qwen4_exp" || m.model_type == "qwen4_exp_text");
    if (flash180) {
        r.model = "Qwen3.8-Flash-Next 180B";
        r.quant = m.format == ModelFormat::Exl3Mul1 ? "EXL3 mul1" : (m.format == ModelFormat::XeBit ? "XeBit3" : model_format_name(m.format));
        const bool large_ple = m.format == ModelFormat::Exl3Mul1 || m.ngram_sidecar_bytes >= (4ULL << 30);
        const std::string nvme = large_ple ? " --ngram-residency nvme" : "";
        const std::string mtp = m.embedded_mtp ? (gpus >= 2 ? " --mtp-k 2" : " --mtp-k 3") : "";
        const std::string base = std::string(" --kv-quant k8v4 --max-seq 262144 --no-vision") + nvme;
        auto gbstr = [](double v) { return v == std::floor(v) ? std::to_string((uint64_t)v) : fmt1(v); };
        std::string flags;
        bool full_mirror1 = false;
        if (gpus >= 2) {
            const bool homogeneous_32 = gpus == 2 && vram >= 28;
            r.profile = homogeneous_32 ? "qwen38-flashnext-180b-2gpu-ep" : "qwen38-flashnext-180b-2gpu-pp";
            flags = homogeneous_32 ? " --ep 2 --devices all" : " --pp auto --devices all";
            flags += mtp + base;
            if (ram_gib >= 48) flags += " --prefix-cache-mb 2048";
            if (homogeneous_32) {
                r.notes.push_back("2x 32 GB is 100% VRAM-resident: --ep 2 is the max-decode default, --tp 2 is the max-prefill alternative, and --pp 2 / --pp auto is the max-context / mixed-rig alternative.");
            } else {
                r.notes.push_back("Heterogeneous or 3+ GPU rigs stay strictly on --pp auto --devices all; it capacity-weights uneven cards instead of symmetric EP/TP.");
            }
        } else {
            r.profile = "qwen38-flashnext-180b-32gb-cache";
            double host = flash180_host_cap_gib(ram_gib);
            double mirror = 0.0;
            if (m.routed_expert_bytes) mirror = ceil_tenth((double)m.routed_expert_bytes / (double)(1ULL << 30));
            const bool full_mirror = mirror > 0.0 && ram_gib >= 48 && mirror <= host + 1e-9;
            full_mirror1 = full_mirror;
            if (full_mirror) host = mirror;
            flags = " --moe-cache-slots auto --moe-host-gb " + gbstr(host) + mtp + base;
            if (full_mirror) flags += " --prefix-cache-mb 2048";
            if (full_mirror) {
                r.notes.push_back("NVMe PLE residency frees 18.23 GiB RAM, so --moe-host-gb " + gbstr(host) +
                                  " pins the full routed-expert mirror; XE_MOE_CPU_COLD=1 is intentionally not recommended on this full-mirror recipe.");
            } else {
                r.notes.push_back("Tight-RAM zero-.xepk 3-tier streaming works out of the box: the capped host mirror stays in RAM and cold misses use direct raw-safetensors NVMe reads.");
                if (ram_gib <= 20) r.notes.push_back("16 GB-class RAM caps --moe-host-gb at 4; 32 GB-class RAM caps it at 16.");
                else if (ram_gib <= 40) r.notes.push_back("32 GB-class RAM caps --moe-host-gb at 16.");
            }
        }
        if (!cc.empty() && cold.requested == CpuColdRequest::On && !full_mirror1 && flags.find("--moe-cache-slots") != std::string::npos) flags += cc;
        r.command = "xe-serve serve --model <model-dir>" + flags;
        if (large_ple) r.notes.push_back("--ngram-residency nvme keeps the EXL3 PLE table out of pinned RAM, freeing 18.23 GiB for the expert mirror and OS headroom.");
        r.notes.push_back("Optional serving throughput: XE_GDN_SSTATE=bf16 halves 180B GDN state (108 -> 54 MiB/slot, saving 54 MiB/slot) and measured about +6.5% decode.");
        return r;
    }

    // Qwen4-35B-A3B EXL3 (default family).
    r.model = "Qwen4-35B-A3B";
    std::string flags;
    if (is_igpu && t.gpu.arch == "lnl_m") {
        if (ram_gib <= 20) {
            r.profile = "lnl-m-16gb";
            r.quant = "EXL3 3.17 (tight; prefer Gemma-4 12B EXL3 4.00)";
            flags = " --moe-cache-slots auto --moe-host-gb 2 --ngram-residency nvme --kv-quant int8 --max-seq 32768 --no-vision --no-mtp --prefill-chunk 512";
            r.notes.push_back("16 GB Lunar Lake UMA is tight for Qwen4-35B-A3B; prefer Gemma-4 12B EXL3 4.00 bpw or Inkling-2-Mini EXL3.");
        } else {
            r.profile = "lnl-m-32gb";
            r.quant = "EXL3 3.17";
            flags = " --ngram-residency nvme --mtp-k 2 --kv-quant int8 --max-seq 65536 --no-vision --mtp-weights <mtp_1207_xebit4.safetensors>";
            r.notes.push_back("Lunar Lake 32 GB UMA uses EXL3 3.17 + LM4 PLE (--ngram-residency nvme) + 1207 MTP-K2 via portable SPIR-V JIT.");
        }
    } else if (is_igpu && t.gpu.arch == "ptl") {
        if (ram_gib <= 40) {
            r.profile = "ptl-32gb";
            r.quant = "EXL3 3.65";
            flags = " --ngram-residency nvme --mtp-k 2 --kv-quant int8 --max-seq 65536 --prefill-chunk 8 --no-vision --mtp-weights <mtp_1207_xebit4.safetensors>";
            r.notes.push_back("Panther Lake 32 GB UMA uses --prefill-chunk 8 for exact output under SPIR-V JIT.");
        } else {
            r.profile = "ptl-64gb";
            r.quant = "EXL3 4.17";
            flags = " --mtp-k 2 --kv-quant int8 --max-seq 262144 --prefill-chunk 8 --mtp-weights <mtp_1207_xebit4.safetensors>";
            r.notes.push_back("Panther Lake 64 GB UMA uses EXL3 4.17 + LM4 PLE + 1207 MTP-K2 and --prefill-chunk 8 for exact output under SPIR-V JIT.");
        }
    } else if (gpus >= 2) {
        r.profile = "qwen4-2gpu-tp";
        r.quant = "EXL3 4.17";
        flags = " --tp 2 --tp-collective-dtype int8 --max-concurrent 4 --mtp-k 3 --max-seq 1048576";
    } else if (vram >= 28) {
        r.profile = "qwen4-32gb";
        r.quant = "EXL3 4.17";
        flags = " --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2";
    } else if (vram >= 20) {
        r.profile = "qwen4-24gb";
        r.quant = "EXL3 4.17";
        flags = " --max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072";
    } else if (vram >= 14) {
        r.profile = "qwen4-16gb";
        r.quant = "EXL3 4.17 (3.65 on 16 GiB RAM)";
        flags = " --moe-cache-slots auto --moe-host-gb " + std::string(ram_gib >= 32 ? "16" : "14") +
                " --mtp-k 2 --kv-quant int8 --max-seq 131072 --mtp-weights <mtp_1207_xebit4.safetensors>";
    } else if (vram >= 11) {
        r.profile = "qwen4-12gb";
        r.quant = "EXL3 3.65";
        flags = " --moe-cache-slots auto --moe-host-gb 14 --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --mtp-weights <mtp_1207_xebit4.safetensors>";
    } else {
        r.profile = "qwen4-10gb";
        r.quant = "EXL3 3.17";
        flags = " --moe-cache-slots auto --moe-host-gb 14 --mtp-k 2 --kv-quant int8 --max-seq 32768 --no-vision --mtp-weights <mtp_1207_xebit4.safetensors>";
    }
    if (vram > 0 && vram < 14 && ram_gib > 0 && ram_gib < 20) {
        flags += " --ngram-table <ngram_lm4_row128.bin> --prefix-cache-mb 1024";
        r.notes.push_back("16 GB-class RAM: LM4 PLE table keeps the N-gram engram at 9.54 GiB.");
    }
    if (!is_igpu && flags.find("--moe-cache-slots") != std::string::npos) flags += cc;
    r.command = "xe-serve serve --model <model-dir>" + flags;
    if (t.cpu.isa == CpuIsa::Scalar && t.cpu.logical_cores > 0) r.notes.push_back("No AVX2+FMA detected: CPU-cold stays off and cold experts use PCIe BCS.");
    return r;
}

}  // namespace xe2::hwpolicy
