// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/auto_profile.hpp"
#include "../src/qwen4_prefill_checkpoint.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

static bool contains_arg(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

static bool contains_pair(const std::vector<std::string>& v, const std::string& k, const std::string& val) {
    for (size_t i = 0; i + 1 < v.size(); ++i) {
        if (v[i] == k && v[i + 1] == val) return true;
    }
    return false;
}

int main() {
    using namespace xe2::hwpolicy;
    using namespace xe2::autoprofile;

    // 1. NemoChonk Nano 95B on 2x 32 GiB B70 -> applies --tp 2 --mtp-k 3 --max-seq 262144
    {
        Topology t;
        t.gpu.count = 2;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        t.mem.budget = 56ULL << 30;
        ModelProfile m;
        m.model_type = "nemochonk";
        m.weights_bytes = 58ULL << 30;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "serve", "--model", "/models/nano"});
        assert(plan.profile == "nemochonk-nano-95b");
        assert(contains_pair(plan.applied_args, "--tp", "2"));
        assert(contains_pair(plan.applied_args, "--mtp-k", "3"));
        assert(contains_pair(plan.applied_args, "--max-seq", "262144"));
        assert(!contains_arg(plan.applied_args, "--model"));
    }

    // 2. Explicit user overrides ALWAYS win (--pp auto, --max-seq 65536, --mtp-k 0)
    {
        Topology t;
        t.gpu.count = 2;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "nemochonk";
        m.weights_bytes = 58ULL << 30;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(
            rec, {"xe-serve", "serve", "--model", "/models/nano", "--pp", "auto", "--max-seq", "65536", "--mtp-k", "0"});
        assert(!contains_arg(plan.applied_args, "--tp"));
        assert(!contains_arg(plan.applied_args, "--max-seq"));
        assert(!contains_arg(plan.applied_args, "--mtp-k"));
    }

    // 3. Muse Glimmer 1.5 on 1x 32 GiB B70 skips placeholder --dflash <assistant-dir> cleanly
    {
        Topology t;
        t.gpu.count = 1;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "muse_glimmer";
        m.format = ModelFormat::Int4;
        m.weights_bytes = 15ULL << 30;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "serve", "--model", "/models/muse"});
        assert(plan.profile == "muse-glimmer-15-32gb");
        assert(!contains_arg(plan.applied_args, "--dflash"));
        assert(!contains_arg(plan.applied_args, "--dflash-k"));
        assert(contains_pair(plan.applied_args, "--kv-quant", "int4"));
        assert(contains_pair(plan.applied_args, "--max-seq", "262144"));
    }

    // 4. Qwen4 on 1x 32 GiB B70 skips --dflash when no local drafter sidecar exists, keeps KV/max-seq/slice
    {
        Topology t;
        t.gpu.count = 1;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "qwen4_moe";
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "serve", "--model", "/models/qwen4"}, false);
        assert(plan.profile == "qwen4-32gb");
        assert(!contains_arg(plan.applied_args, "--dflash"));
        assert(!contains_arg(plan.applied_args, "--dflash-k"));
        assert(contains_pair(plan.applied_args, "--kv-quant", "int8"));
        assert(contains_pair(plan.applied_args, "--max-seq", "262144"));
        assert(contains_pair(plan.applied_args, "--prefill-layer-slice", "2"));
    }

    // 5. NemoChonk Flash 422B expands ~ in --moe-hot-profile using home_env
    {
        Topology t;
        t.gpu.count = 2;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        t.mem.budget = 56ULL << 30;
        ModelProfile m;
        m.model_type = "nemochonk";
        m.weights_bytes = 241ULL << 30;
        m.expert_offload = true;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "serve", "--model", "/models/flash"}, false, "/tmp/testhome");
        assert(plan.profile == "nemochonk-flash-422b");
        assert(contains_pair(plan.applied_args, "--moe-hot-profile", "/tmp/testhome/.cache/xe-serve/flash422b.nchp"));
        assert(!contains_arg(plan.applied_args, "--moe-cpu-cold"));
    }

    // 6. Qwen3.8-Flash-Next 180B flows through the same policy: EP on homogeneous 2x B70,
    //    with explicit user topology still taking precedence.
    {
        Topology t;
        t.gpu.count = 2;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "qwen4_exp";
        m.format = ModelFormat::Exl3Mul1;
        m.moe = true;
        m.expert_offload = true;
        m.weights_bytes = 44ULL << 30;
        m.routed_expert_bytes = 37906317312ULL;
        m.ngram_sidecar_bytes = 19840121896ULL;
        m.embedded_mtp = true;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "run", "--model", "/models/q38"});
        assert(plan.profile == "qwen38-flashnext-180b-2gpu-ep");
        assert(contains_pair(plan.applied_args, "--ep", "2"));
        assert(contains_pair(plan.applied_args, "--devices", "all"));
        assert(contains_pair(plan.applied_args, "--ngram-residency", "nvme"));
        assert(contains_pair(plan.applied_args, "--kv-quant", "k8v4"));
        assert(contains_pair(plan.applied_args, "--mtp-k", "2"));
        const AutoPlan override_plan = plan_from_recommendation(
            rec, {"xe-serve", "run", "--model", "/models/q38", "--pp", "auto"});
        assert(!contains_arg(override_plan.applied_args, "--ep"));
        assert(!contains_arg(override_plan.applied_args, "--devices"));
        const AutoPlan no_mtp_plan = plan_from_recommendation(
            rec, {"xe-serve", "run", "--model", "/models/q38", "--no-mtp"});
        assert(!contains_arg(no_mtp_plan.applied_args, "--mtp-k"));
    }

    // 7. Lunar Lake (lnl_m) and Panther Lake (ptl) UMA laptop profiles in run --auto
    {
        ModelProfile m;
        m.model_type = "qwen4_moe";
        m.moe = true;
        m.expert_offload = true;

        Topology lnl16;
        lnl16.gpu.count = 1;
        lnl16.gpu.arch = "lnl_m";
        lnl16.mem.total = 16ULL << 30;
        const auto r16 = recommend(lnl16, m, resolve_cpu_cold(CpuColdRequest::Off, lnl16, m));
        const auto p16 = plan_from_recommendation(r16, {"xe-serve", "run", "--model", "/models/qwen4"});
        assert(p16.profile == "lnl-m-16gb");
        assert(contains_pair(p16.applied_args, "--moe-host-gb", "2"));
        assert(contains_pair(p16.applied_args, "--ngram-residency", "nvme"));
        assert(contains_pair(p16.applied_args, "--prefill-chunk", "512"));
        assert(!contains_arg(p16.applied_args, "--moe-cpu-cold"));

        Topology lnl32;
        lnl32.gpu.count = 1;
        lnl32.gpu.arch = "lnl_m";
        lnl32.mem.total = 32ULL << 30;
        const auto r32 = recommend(lnl32, m, resolve_cpu_cold(CpuColdRequest::Off, lnl32, m));
        const auto p32 = plan_from_recommendation(r32, {"xe-serve", "run", "--model", "/models/qwen4"});
        assert(p32.profile == "lnl-m-32gb");
        assert(contains_pair(p32.applied_args, "--ngram-residency", "nvme"));
        assert(contains_pair(p32.applied_args, "--mtp-k", "2"));

        Topology ptl32;
        ptl32.gpu.count = 1;
        ptl32.gpu.arch = "ptl";
        ptl32.mem.total = 32ULL << 30;
        const auto rp32 = recommend(ptl32, m, resolve_cpu_cold(CpuColdRequest::Off, ptl32, m));
        const auto pp32 = plan_from_recommendation(rp32, {"xe-serve", "run", "--model", "/models/qwen4"});
        assert(pp32.profile == "ptl-32gb");
        assert(!contains_pair(pp32.applied_args, "--prefill-chunk", "8"));
        assert(contains_pair(pp32.applied_args, "--ngram-residency", "nvme"));

        Topology ptl64;
        ptl64.gpu.count = 1;
        ptl64.gpu.arch = "ptl";
        ptl64.mem.total = 64ULL << 30;
        const auto rp64 = recommend(ptl64, m, resolve_cpu_cold(CpuColdRequest::Off, ptl64, m));
        const auto pp64 = plan_from_recommendation(rp64, {"xe-serve", "run", "--model", "/models/qwen4"});
        assert(pp64.profile == "ptl-64gb");
        assert(!contains_pair(pp64.applied_args, "--prefill-chunk", "8"));
        assert(contains_pair(pp64.applied_args, "--max-seq", "262144"));
    }

    // 8. Bare `serve --model <dir>` applies the same auto plan by default,
    //    while any explicit tuning flag (or --no-auto) keeps manual control.
    {
        assert(is_bare_serve_command({"xe-serve", "serve", "--model", "/models/qwen4"}));
        assert(is_bare_serve_command({"xe-serve", "serve", "--model", "/models/qwen4", "--port", "8000"}));
        assert(is_bare_serve_command({"xe-serve", "serve", "--host=127.0.0.1", "--model=/models/qwen4", "--api-key", "k"}));
        assert(is_bare_serve_command({"xe-serve", "serve", "--model", "/models/qwen4", "--device", "0"}));
        assert(is_bare_serve_command({"xe-serve", "serve", "--model", "/models/qwen4", "--devices=0"}));
        assert(!is_bare_serve_command({"xe-serve", "run", "--model", "/models/qwen4"}));
        assert(!is_bare_serve_command({"xe-serve", "serve", "--model", "/models/qwen4", "--max-seq", "32768"}));
        assert(!is_bare_serve_command({"xe-serve", "serve", "--model", "/models/qwen4", "--auto"}));
        assert(!is_bare_serve_command({"xe-serve", "serve", "--model", "/models/qwen4", "--no-auto"}));
        assert(!is_bare_serve_command({"xe-serve", "serve", "--model"}));
        assert(!is_bare_serve_command({"xe-serve", "serve", "--model", "--port", "1"}));
        assert(!is_bare_serve_command({"xe-serve", "serve", "--model", "/m", "--prompt", "hi"}));
        assert(!is_bare_serve_command({"xe-serve", "serve", "--port", "8000"}));
    }

    // 9. Device-count awareness: --device/--devices/--tp size the policy to the selected cards.
    {
        std::vector<xe2::TopologyGpu> devs(2);
        devs[0].index = 0; devs[0].vram_bytes = 32ULL << 30;
        devs[1].index = 1; devs[1].vram_bytes = 32ULL << 30;
        auto sel = select_topology({"xe-serve", "serve", "--model", "/m", "--device", "0"}, devs);
        assert(sel.explicit_selection && sel.count == 1 && sel.vram_bytes == (32ULL << 30));
        sel = select_topology({"xe-serve", "serve", "--model", "/m", "--devices", "0,1"}, devs);
        assert(sel.explicit_selection && sel.count == 2);
        sel = select_topology({"xe-serve", "serve", "--model", "/m", "--devices=1"}, devs);
        assert(sel.explicit_selection && sel.count == 1 && sel.vram_bytes == (32ULL << 30));
        sel = select_topology({"xe-serve", "serve", "--model", "/m", "--tp", "2"}, devs);
        assert(sel.explicit_selection && sel.count == 2);
        sel = select_topology({"xe-serve", "serve", "--model", "/m"}, devs);
        assert(!sel.explicit_selection && sel.count == 0);
    }

    // 10. Sidecar discovery: matching assistant dir (same quant family) and 1207 MTP weights.
    {
        const std::filesystem::path root = std::filesystem::temp_directory_path() /
            ("xe-auto-sidecar-" + std::to_string((long long)::getpid()));
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
        const auto model = root / "Muse-Glimmer-1.5-30B-EXL3-4.0bpw";
        const auto asst_good = root / "Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw";
        const auto asst_wrong = root / "Muse-Glimmer-1.5-30B-INT4-assistant";
        std::filesystem::create_directories(model, ec);
        std::filesystem::create_directories(asst_good, ec);
        std::filesystem::create_directories(asst_wrong, ec);
        { std::ofstream(model / "config.json") << "{}"; }
        { std::ofstream(asst_good / "config.json") << "{}"; }
        { std::ofstream(asst_wrong / "config.json") << "{}"; }
        auto sc = discover_sidecars(model.string());
        assert(sc.dflash_dir == asst_good.string());
        const auto qmodel = root / "Qwen4-35B-A3B-EXL3-4.17bpw";
        const auto side = root / "Qwen4-35B-A3B-sidecars";
        std::filesystem::create_directories(qmodel, ec);
        std::filesystem::create_directories(side, ec);
        { std::ofstream(side / "qwen4_mtp_1207_xebit4.safetensors") << "x"; }
        sc = discover_sidecars(qmodel.string());
        assert(sc.dflash_dir.empty());
        assert(sc.mtp_weights == (side / "qwen4_mtp_1207_xebit4.safetensors").string());
        std::filesystem::remove_all(root, ec);
    }

    // 11. Single-card Qwen4 plan picks qwen4-32gb (INT8 KV, 256K, slice 2), and applies
    //     a discovered MTP sidecar when no DFlash assistant directory exists.
    {
        Topology t;
        t.gpu.count = 1;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "qwen4_moe";
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "serve", "--model", "/m"}, false, nullptr,
                                                       "", "/models/qwen4_mtp_1207_xebit4.safetensors");
        assert(plan.profile == "qwen4-32gb");
        assert(contains_pair(plan.applied_args, "--kv-quant", "int8"));
        assert(contains_pair(plan.applied_args, "--max-seq", "262144"));
        assert(contains_pair(plan.applied_args, "--prefill-layer-slice", "2"));
        assert(!contains_arg(plan.applied_args, "--mtp-weights"));
        assert(!contains_arg(plan.applied_args, "--mtp-k"));
        assert(!contains_arg(plan.applied_args, "--dflash"));
        // 128K cold fit on one 32 GiB card: single-card INT8 KV @ 262144 must keep prefix-cache
        // ON (no --no-prefix-cache / --prefix-cache 0 override) and must not inherit 2-GPU 1M BF16.
        assert(!contains_arg(plan.applied_args, "--no-prefix-cache"));
        assert(!contains_pair(plan.applied_args, "--kv-quant", "bf16"));
        assert(!contains_pair(plan.applied_args, "--max-seq", "1048576"));
    }

    // 11c. Bare `serve --model <dir> --devices 0,1` keeps the recommended 2-GPU --tp 2 plan
    //      instead of silently stripping it and leaving single-GPU max-concurrent 4 / max-seq 1M.
    {
        Topology t;
        t.gpu.count = 2;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "qwen4_moe";
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        assert(rec.profile == "qwen4-2gpu-tp");
        const AutoPlan plan = plan_from_recommendation(
            rec, {"xe-serve", "serve", "--model", "/m", "--devices", "0,1"});
        assert(plan.profile == "qwen4-2gpu-tp");
        assert(contains_pair(plan.applied_args, "--tp", "2"));
        assert(contains_pair(plan.applied_args, "--tp-collective-dtype", "int8"));
        assert(contains_pair(plan.applied_args, "--max-concurrent", "4"));
        assert(contains_pair(plan.applied_args, "--max-seq", "1048576"));
        assert(!contains_arg(plan.applied_args, "--devices"));
    }

    // 11b. Long-prompt mid-prefill host snapshots are capped so cold 128K prefill does not serialise
    //      multiple large snapshot copies; small system/ladder checkpoints stay enabled.
    {
        assert(xe2::q4_allow_midprompt_snapshot(8192));
        assert(xe2::q4_allow_midprompt_snapshot(16384));
        assert(!xe2::q4_allow_midprompt_snapshot(32768));
        assert(!xe2::q4_allow_midprompt_snapshot(65536));
        assert(!xe2::q4_allow_midprompt_snapshot(0));
    }

    // 12. Muse plan substitutes the discovered assistant directory for <assistant-dir>.
    {
        Topology t;
        t.gpu.count = 1;
        t.gpu.vram_bytes = 32ULL << 30;
        t.mem.total = 64ULL << 30;
        ModelProfile m;
        m.model_type = "muse_glimmer";
        m.format = ModelFormat::Exl3Mul1;
        m.weights_bytes = 17ULL << 30;
        const Decision cold = resolve_cpu_cold(CpuColdRequest::Off, t, m);
        const Recommendation rec = recommend(t, m, cold);
        const AutoPlan plan = plan_from_recommendation(rec, {"xe-serve", "serve", "--model", "/m"}, true, nullptr,
                                                       "/models/muse-assistant-EXL3", "");
        assert(plan.profile == "muse-glimmer-15-32gb");
        assert(contains_pair(plan.applied_args, "--dflash", "/models/muse-assistant-EXL3"));
        assert(contains_pair(plan.applied_args, "--dflash-k", "15"));
        assert(contains_pair(plan.applied_args, "--kv-quant", "int4"));
        assert(contains_pair(plan.applied_args, "--max-seq", "262144"));
    }

    std::printf("test_auto_profile_cpu: ALL PASS\n");
    return 0;
}
