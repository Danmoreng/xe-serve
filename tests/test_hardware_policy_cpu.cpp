// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only tests for src/hardware_policy.hpp and its `xe-serve doctor` integration.
// Synthetic /proc and /sys fixtures cover AVX2/DDR4 and AVX-512/server hosts, B570..2x B70 GPU
// tiers, unsupported-format fail-closed rejection, the strict --moe-cpu-cold parser, deterministic
// decisions, and the additive `doctor --json` objects. No GPU, root, or Level Zero is needed.

#include "../src/cli_config.hpp"
#include "../src/hardware_doctor.hpp"
#include "../src/hardware_policy.hpp"
#include "../src/json_mini.hpp"

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace xe2::hwpolicy;
namespace fs = std::filesystem;

static int g_fail = 0;
static int g_checks = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

static void write_file(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f << text;
}

struct Fixture {
    fs::path root, sys, proc, models, model_dir;
    explicit Fixture(const std::string& name) {
        root = fs::temp_directory_path() / ("xe-hwpolicy-" + name + "-" + std::to_string(static_cast<long long>(::getpid())));
        sys = root / "sys";
        proc = root / "proc";
        models = root / "models";
        model_dir = root / "model";
        for (const fs::path& p : {sys / "class" / "drm", proc / "sys" / "vm", models, model_dir}) fs::create_directories(p);
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
};

// x86 /proc/cpuinfo with `cores` physical cores and `threads_per_core` threads each.
static void make_cpu(Fixture& f, const std::string& flags, int cores, int threads_per_core, const std::string& l3_size,
                     int l3_instances = 1) {
    std::ostringstream cpuinfo;
    const int logical = cores * threads_per_core;
    for (int i = 0; i < logical; ++i) {
        cpuinfo << "processor\t: " << i << "\nmodel name\t: Synthetic CPU\nphysical id\t: 0\ncpu cores\t: " << cores
                << "\nflags\t\t: " << flags << "\n\n";
    }
    write_file(f.proc / "cpuinfo", cpuinfo.str());
    for (int i = 0; i < logical; ++i) {
        const fs::path c = f.sys / "devices" / "system" / "cpu" / ("cpu" + std::to_string(i));
        write_file(c / "topology" / "core_id", std::to_string(i % cores) + "\n");
        write_file(c / "topology" / "physical_package_id", "0\n");
        const int inst = (i % cores) * l3_instances / cores;
        write_file(c / "cache" / "index3" / "level", "3\n");
        write_file(c / "cache" / "index3" / "type", "Unified\n");
        write_file(c / "cache" / "index3" / "size", l3_size + "\n");
        write_file(c / "cache" / "index3" / "shared_cpu_list", "inst" + std::to_string(inst) + "\n");
        write_file(c / "cache" / "index0" / "level", "1\n");   // L1 must not count as L3
        write_file(c / "cache" / "index0" / "type", "Data\n");
        write_file(c / "cache" / "index0" / "size", "32K\n");
    }
}

static const char* kAvx2 = "fpu sse4_2 avx avx2 fma f16c bmi2";
static const char* kAvx512 = "fpu avx avx2 fma avx512f avx512bw avx512vl avx512dq avx512_vnni";
static const char* kAvx512Bf16 = "fpu avx avx2 fma avx512f avx512bw avx512vl avx512_bf16";
static const char* kScalar = "fpu sse2";

static void make_meminfo(Fixture& f, uint64_t total_gib, uint64_t avail_gib) {
    write_file(f.proc / "meminfo", "MemTotal: " + std::to_string(total_gib * 1048576ULL) + " kB\nMemFree: 1048576 kB\nMemAvailable: " +
                                       std::to_string(avail_gib * 1048576ULL) + " kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n");
    write_file(f.proc / "sys" / "vm" / "max_map_count", "1048576\n");
}

static void make_gpu(Fixture& f, const std::string& card, uint32_t device_id, uint64_t vram_gib_x10, const std::string& speed, int width) {
    char id[16];
    std::snprintf(id, sizeof(id), "0x%04x", device_id);
    const fs::path d = f.sys / "class" / "drm" / card / "device";
    write_file(d / "vendor", "0x8086\n");
    write_file(d / "device", std::string(id) + "\n");
    write_file(d / "current_link_speed", speed + "\n");
    write_file(d / "max_link_speed", speed + "\n");
    write_file(d / "current_link_width", "x" + std::to_string(width) + "\n");
    write_file(d / "max_link_width", "x" + std::to_string(width) + "\n");
    write_file(d / "mem_info_vram_total", std::to_string(vram_gib_x10 * (1ULL << 30) / 10ULL) + "\n");
}

static Topology topo(CpuIsa isa, int phys, double mem_gbps, int gpus, uint64_t vram_gib, double gt_s, int width, uint64_t ram_gib = 64) {
    Topology t;
    t.cpu.isa = isa;
    t.cpu.physical_cores = phys;
    t.cpu.logical_cores = phys * 2;
    t.mem.total = ram_gib << 30;
    t.mem.available = (ram_gib - 8) << 30;
    t.mem.budget = t.mem.available;
    t.gpu.count = gpus;
    t.gpu.arch = vram_gib >= 28 ? "bmg_g31" : "bmg_g21";
    t.gpu.vram_bytes = vram_gib << 30;
    t.gpu.pcie_gt_s = gt_s;
    t.gpu.pcie_width = width;
    t.gpu.bcs_copy_engine = true;
    t.measured_host_read_gbps = mem_gbps;
    return t;
}

static ModelProfile qwen4(ModelFormat fmt = ModelFormat::Exl3Mul1, int bits2 = 0) {
    ModelProfile m;
    m.model_type = "qwen4_moe";
    m.format = fmt;
    m.moe = true;
    m.expert_offload = true;
    m.cold_expert_bytes = 8ULL << 30;
    m.exl3_expert_bits2 = bits2;
    return m;
}

static ModelProfile giant(const char* type, ModelFormat fmt = ModelFormat::Exl3Mul1, int bits2 = 0) {
    ModelProfile m;
    m.model_type = type;
    m.format = fmt;
    m.moe = true;
    m.expert_offload = true;
    m.cold_expert_bytes = 120ULL << 30;
    m.exl3_expert_bits2 = bits2;
    return m;
}

// ---- detection --------------------------------------------------------------------------------------

static void test_detect_cpu_and_memory() {
    {
        Fixture f("avx2");
        make_cpu(f, kAvx2, 8, 2, "96M");
        const CpuInfo c = detect_cpu(f.proc.string(), f.sys.string());
        check(c.isa == CpuIsa::Avx2Fma, "AVX2+FMA flags classify as avx2+fma");
        check(c.logical_cores == 16 && c.physical_cores == 8, "8 cores / 16 threads detected");
        check(c.l3_bytes == (96ULL << 20), "one shared 96M L3 counted once, L1 ignored");
    }
    {
        Fixture f("avx512");
        make_cpu(f, kAvx512, 32, 2, "32M", 4);
        const CpuInfo c = detect_cpu(f.proc.string(), f.sys.string());
        check(c.isa == CpuIsa::Avx512Vnni, "AVX-512 F/BW/VL+VNNI classifies as avx512+vnni");
        check(c.physical_cores == 32 && c.logical_cores == 64, "32 cores / 64 threads detected");
        check(c.l3_bytes == (4 * (32ULL << 20)), "four distinct L3 instances are summed");
    }
    {
        Fixture f("bf16");
        make_cpu(f, kAvx512Bf16, 16, 1, "64M");
        check(detect_cpu(f.proc.string(), f.sys.string()).isa == CpuIsa::Avx512Bf16, "avx512_bf16 classifies as avx512+bf16");
    }
    {
        Fixture f("scalar");
        make_cpu(f, kScalar, 4, 1, "8M");
        check(detect_cpu(f.proc.string(), f.sys.string()).isa == CpuIsa::Scalar, "no AVX2 classifies as scalar");
        const CpuInfo none = detect_cpu((f.root / "missing").string(), (f.root / "missing").string());
        check(none.isa == CpuIsa::Scalar && none.logical_cores == 0, "missing /proc and /sys degrade to scalar, zero cores");
    }
    {
        Fixture f("cgroup");
        make_meminfo(f, 128, 100);
        write_file(f.sys / "fs" / "cgroup" / "memory.max", std::to_string(48ULL << 30) + "\n");
        write_file(f.sys / "fs" / "cgroup" / "memory.current", std::to_string(8ULL << 30) + "\n");
        const HostMemory m = detect_host_memory(f.proc.string(), f.sys.string());
        check(m.total == (128ULL << 30) && m.available == (100ULL << 30), "meminfo totals");
        check(m.cgroup_limit == (48ULL << 30) && m.budget == (40ULL << 30), "cgroup v2 limit minus usage caps the budget");
        write_file(f.sys / "fs" / "cgroup" / "memory.max", "max\n");
        check(detect_host_memory(f.proc.string(), f.sys.string()).budget == (100ULL << 30), "cgroup 'max' leaves MemAvailable as the budget");
        write_file(f.proc / "meminfo", "MemTotal: 33554432 kB\nMemAvailable: 8388608 kB\nGPUReclaim: 15728640 kB\n");
        check(detect_host_memory(f.proc.string(), f.sys.string()).available == (23ULL << 30), "the reclaimable GPU page pool counts as available");
    }
}

// ---- bandwidth model --------------------------------------------------------------------------------

static void test_bandwidth_model() {
    check(pcie_gen_from_gt_s(8.0) == 3 && pcie_gen_from_gt_s(16.0) == 4 && pcie_gen_from_gt_s(32.0) == 5, "GT/s maps to PCIe generation");
    check(std::abs(pcie_link_raw_gbps(16.0, 16) - 31.5) < 0.1, "Gen4 x16 raw is about 31.5 GB/s");
    check(std::abs(pcie_bcs_gbps(topo(CpuIsa::Avx2Fma, 8, 0, 1, 32, 32.0, 16).gpu) - kMeasuredBcsCeilingGbps) < 1e-9,
          "Gen5 x16 BCS is capped at the measured ceiling");
    check(pcie_bcs_gbps(topo(CpuIsa::Avx2Fma, 8, 0, 1, 12, 16.0, 8).gpu) < 13.0,
          "Gen4 x8 BCS is link-limited below the ceiling by line coding plus framing efficiency");
    check(std::abs(nvme_read_roof_gbps(3, 4) - 2.4) < 1e-9 && std::abs(nvme_read_roof_gbps(4, 4) - 6.5) < 1e-9, "NVMe Gen3/Gen4 read roofs");
    check(nvme_read_roof_gbps(4, 2) < nvme_read_roof_gbps(4, 4), "narrower NVMe link lowers the roof");

    CpuInfo avx2;
    avx2.isa = CpuIsa::Avx2Fma;
    avx2.physical_cores = 8;
    avx2.logical_cores = 16;
    const double e8 = estimate_cpu_cold_gbps(avx2, 0.0, ModelFormat::Exl3Mul1).gbps;
    check(e8 > 4.0 && e8 < 6.0, "8-core AVX2 estimate matches the measured ~5 GB/s");
    CpuInfo big;
    big.isa = CpuIsa::Avx512;
    big.physical_cores = 64;
    check(estimate_cpu_cold_gbps(big, 0.0, ModelFormat::Exl3Mul1).gbps > 60.0, "64-core AVX-512 host uses the format-aware EXL3 rate");
    check(std::abs(estimate_cpu_cold_gbps(big, 0.0, ModelFormat::Exl3Mul1).gbps - 64.0 * 0.95) < 1e-9,
          "AVX-512 EXL3 single-row policy rate is a conservative 0.95 GB/s per core");
    const CpuDecodeEstimate capped = estimate_cpu_cold_gbps(big, 20.0, ModelFormat::Exl3Mul1);
    check(std::abs(capped.gbps - 16.0) < 1e-9 && capped.source == "cores+mem", "measured memory bandwidth caps the estimate at 80%");
    CpuInfo scalar;
    scalar.isa = CpuIsa::Scalar;
    scalar.physical_cores = 8;
    check(estimate_cpu_cold_gbps(scalar, 0.0, ModelFormat::Exl3Mul1).gbps < 1.5, "scalar CPU estimate is far below PCIe");

    check(std::abs(cpu_cold_rate_per_core(ModelFormat::XeBit, CpuIsa::Avx512Vnni, 1).gbps_per_core - 8.0) < 1e-12,
          "XeBit + AVX-512 VNNI table rate is 8.0 GB/s/core");
    check(std::abs(cpu_cold_rate_per_core(ModelFormat::Exl3Mul1, CpuIsa::Avx512, 1).gbps_per_core - 0.95) < 1e-12 &&
          std::abs(cpu_cold_rate_per_core(ModelFormat::Exl3Mul1, CpuIsa::Avx512, 4).gbps_per_core - 5.5) < 1e-12,
          "EXL3 AVX-512 table rates are 0.95 single-row and 5.5 multi-row");
    check(std::abs(cpu_cold_rate_per_core(ModelFormat::Mxfp4, CpuIsa::Avx512, 1).gbps_per_core - 1.2) < 1e-12 &&
          std::abs(cpu_cold_rate_per_core(ModelFormat::Mxfp4, CpuIsa::Avx512, 4).gbps_per_core - 15.0) < 1e-12,
          "MXFP4 AVX-512 table rates are 1.2 single-row and 15.0 multi-row");
    for (int cores : {8, 16}) {
        const Topology texl3 = topo(CpuIsa::Avx512, cores, 0.0, 1, 12, 16.0, 8, 64);
        check(!resolve_cpu_cold(CpuColdRequest::Auto, texl3, qwen4(ModelFormat::Exl3Mul1)).enabled,
              "single-row EXL3 auto stays off on " + std::to_string(cores) + "-core Gen4 x8 host");
        const Topology txnni = topo(CpuIsa::Avx512Vnni, cores, 0.0, 1, 12, 16.0, 8, 64);
        check(resolve_cpu_cold(CpuColdRequest::Auto, txnni, qwen4(ModelFormat::XeBit)).enabled,
              "XeBit auto turns on on " + std::to_string(cores) + "-core AVX-512 VNNI Gen4 x8 host");
    }

    for (ModelFormat bad : {ModelFormat::Unknown, ModelFormat::Fp8, ModelFormat::Bf16, ModelFormat::Int4, ModelFormat::Nvfp4}) {
        check(cpu_cold_rate_per_core(bad, CpuIsa::Scalar, 1).gbps_per_core == 0.0,
              std::string("unsupported format fails closed on scalar CPUs: ") + model_format_name(bad));
        ColdPolicyInput in;
        in.format = bad;
        in.cpu = scalar;
        in.pcie_reference_gbps = 1.0;
        check(!evaluate_cpu_cold_auto(in).enabled, std::string("auto rejects unsupported format: ") + model_format_name(bad));
    }
}

// ---- --moe-cpu-cold policy --------------------------------------------------------------------------

static void test_request_parser() {
    CpuColdRequest r{};
    check(parse_cpu_cold_request("auto", r) && r == CpuColdRequest::Auto, "auto parses");
    check(parse_cpu_cold_request("on", r) && r == CpuColdRequest::On, "on parses");
    check(parse_cpu_cold_request("off", r) && r == CpuColdRequest::Off, "off parses");
    check(xe2::cli_value("moe-cpu-cold") == xe2::CliValue::String, "--config accepts moe_cpu_cold as a string option");
    for (const char* bad : {"", "ON", "Auto", "1", "0", "fast", "true", " on", "on ", "yes"}) {
        check(!parse_cpu_cold_request(bad, r), std::string("rejects '") + bad + "'");
    }
}

static void test_policy_matrix() {
    // AVX2 desktop (8 cores, DDR4-class memory) + Pro B70 Gen5 x16: PCIe BCS stays primary.
    {
        const Topology t = topo(CpuIsa::Avx2Fma, 8, 35.0, 1, 32, 32.0, 16);
        const Decision d = resolve_cpu_cold(CpuColdRequest::Auto, t, qwen4());
        check(!d.enabled && !d.error && d.policy == "pcie-bcs" && d.env_value == "0", "AVX2/DDR4 auto keeps PCIe BCS");
        check(d.reason.find("PCIe BCS") != std::string::npos && d.reason.find("GB/s") != std::string::npos, "reason carries both bandwidths");
        check(!d.rejected.empty() && d.rejected[0].policy == "cpu-cold", "rejected alternative is cpu-cold");
        check(d.format.support == Support::PerLayer, "Qwen4 EXL3 with unknown bits is per-layer supported");
    }
    // AVX-512 / DDR5 / multi-channel server host: CPU-cold wins.
    {
        const Topology t = topo(CpuIsa::Avx512, 64, 250.0, 1, 32, 32.0, 16, 256);
        const Decision d = resolve_cpu_cold(CpuColdRequest::Auto, t, qwen4());
        check(d.enabled && d.policy == "cpu-cold" && d.env_value == "1", "many-core AVX-512 host auto picks CPU-cold");
        check(d.cpu_gbps >= 20.0 && d.cpu_gbps <= 80.0, "estimate lands in the format-aware 20-80 GB/s class");
        check(!d.rejected.empty() && d.rejected[0].policy == "pcie-bcs", "rejected alternative is pcie-bcs");
    }
    // Many cores but starved memory bandwidth: auto stays on PCIe.
    {
        const Topology t = topo(CpuIsa::Avx512, 64, 20.0, 1, 32, 32.0, 16);
        check(!resolve_cpu_cold(CpuColdRequest::Auto, t, qwen4()).enabled, "memory-bandwidth-capped many-core host stays on PCIe");
    }
    // Slow link (B580 Gen4 x8) lowers the bar: a mid-size CPU can win there.
    {
        const Topology slow = topo(CpuIsa::Avx2Fma, 24, 0.0, 1, 12, 16.0, 8, 64);
        const Topology fast = topo(CpuIsa::Avx2Fma, 24, 0.0, 1, 12, 32.0, 16, 64);
        check(resolve_cpu_cold(CpuColdRequest::Auto, slow, qwen4()).pcie_bcs_gbps < resolve_cpu_cold(CpuColdRequest::Auto, fast, qwen4()).pcie_bcs_gbps,
              "B580-class Gen4 x8 link has a lower BCS estimate");
    }
    // Scalar-only CPU never wins.
    {
        const Topology t = topo(CpuIsa::Scalar, 64, 200.0, 1, 32, 32.0, 16);
        check(!resolve_cpu_cold(CpuColdRequest::Auto, t, qwen4()).enabled, "scalar CPU stays on PCIe");
    }
    // off is always off, on forces a supported format.
    {
        const Topology big = topo(CpuIsa::Avx512, 64, 250.0, 1, 32, 32.0, 16, 256);
        const Decision off = resolve_cpu_cold(CpuColdRequest::Off, big, qwen4());
        check(!off.enabled && !off.error && off.env_value == "0", "off disables even on a fast host");
        const Topology weak = topo(CpuIsa::Avx2Fma, 8, 35.0, 1, 32, 32.0, 16);
        const Decision on = resolve_cpu_cold(CpuColdRequest::On, weak, qwen4(ModelFormat::XeBit));
        check(on.enabled && !on.error && on.env_value == "1", "on forces a supported format");
        check(on.reason.find("forced although the CPU is slower") != std::string::npos, "forced-on warns when the CPU is slower");
    }
    // Unsupported formats fail closed: on errors, auto explains and keeps PCIe.
    {
        const Topology big = topo(CpuIsa::Avx512, 64, 250.0, 1, 32, 32.0, 16, 256);
        const ModelProfile fp8 = qwen4(ModelFormat::Fp8);
        const Decision on = resolve_cpu_cold(CpuColdRequest::On, big, fp8);
        check(on.error && !on.enabled && on.reason.find("cannot run") != std::string::npos, "on + FP8 Qwen4 fails closed");
        const Decision au = resolve_cpu_cold(CpuColdRequest::Auto, big, fp8);
        check(!au.error && !au.enabled && au.policy == "pcie-bcs" && au.reason.find("auto keeps PCIe BCS") != std::string::npos,
              "auto + FP8 Qwen4 keeps PCIe and says why");

        ModelProfile dense = qwen4();
        dense.moe = false;
        check(resolve_cpu_cold(CpuColdRequest::On, big, dense).error, "dense checkpoints cannot use CPU-cold");
        ModelProfile resident = qwen4();
        resident.expert_offload = false;
        check(resolve_cpu_cold(CpuColdRequest::On, big, resident).error && !resolve_cpu_cold(CpuColdRequest::Auto, big, resident).enabled,
              "nothing cold means nothing to run on the CPU");
        ModelProfile other = qwen4();
        other.model_type = "gemma4";
        check(resolve_cpu_cold(CpuColdRequest::On, big, other).error, "engines without a CPU-cold path are refused");
    }
    // DeepSeek/GLM EXL3: module bits are checked, and the engine must be wired before the policy claims it.
    {
        const Topology big = topo(CpuIsa::Avx512, 64, 250.0, 2, 32, 32.0, 16, 256);
        for (int b : {4, 5, 6, 7, 8, 10, 12}) {
            check(kExl3CpuColdModuleBits2[b], "module supports bits2=" + std::to_string(b));
        }
        for (int b : {1, 2, 3, 9, 11}) check(!kExl3CpuColdModuleBits2[b], "module rejects bits2=" + std::to_string(b));
        const Decision bad = resolve_cpu_cold(CpuColdRequest::On, big, giant("deepseek_v41", ModelFormat::Exl3Mul1, 3));
        check(bad.error && bad.format.reason.find("outside the CPU-cold module") != std::string::npos, "unsupported EXL3 bits2 on DeepSeek fails closed");
        const Decision fp8 = resolve_cpu_cold(CpuColdRequest::On, big, giant("deepseek_v41", ModelFormat::Fp8));
        check(fp8.error && fp8.format.reason.find("EXL3 mul1 experts only") != std::string::npos, "DeepSeek FP8 experts are refused");
        const Decision glm = resolve_cpu_cold(CpuColdRequest::Auto, big, giant("glm5_next", ModelFormat::Exl3Mul1, 5));
        check(glm.enabled == kDeepSeekGlmCpuColdWired, "GLM EXL3 follows the engine-wired switch");
        if (!kDeepSeekGlmCpuColdWired) {
            check(glm.format.reason.find("does not call it yet") != std::string::npos, "unwired engine is reported honestly, never as CPU-cold");
            check(resolve_cpu_cold(CpuColdRequest::On, big, giant("deepseek_v41", ModelFormat::Exl3Mul1, 5)).error, "on is refused while the engine is unwired");
        }
    }
    // Qwen4 per-layer rules.
    {
        const Topology big = topo(CpuIsa::Avx512, 64, 250.0, 1, 32, 32.0, 16, 256);
        check(cpu_cold_format_support(qwen4(ModelFormat::Exl3Mul1, 4)).support == Support::Yes, "Qwen4 EXL3 bits2=4 supported");
        check(cpu_cold_format_support(qwen4(ModelFormat::Exl3Mul1, 5)).support == Support::No, "Qwen4 EXL3 bits2=5 refused");
        check(resolve_cpu_cold(CpuColdRequest::On, big, qwen4(ModelFormat::Exl3Mul1, 5)).error, "on + Qwen4 bits2=5 fails closed");
    }
    // No RAM left for cold experts.
    {
        Topology starved = topo(CpuIsa::Avx512, 64, 250.0, 1, 32, 32.0, 16, 16);
        starved.mem.budget = 3ULL << 30;
        check(!resolve_cpu_cold(CpuColdRequest::Auto, starved, qwen4()).enabled, "auto stays on PCIe when RAM cannot hold cold experts");
    }
    // Determinism: identical input, identical output.
    {
        const Topology t = topo(CpuIsa::Avx512, 48, 120.0, 1, 24, 32.0, 16, 128);
        const Decision a = resolve_cpu_cold(CpuColdRequest::Auto, t, qwen4());
        const Decision b = resolve_cpu_cold(CpuColdRequest::Auto, t, qwen4());
        check(a.enabled == b.enabled && a.reason == b.reason && a.cpu_gbps == b.cpu_gbps, "decisions are deterministic");
        check(cpu_cold_wants_bandwidth_probe(topo(CpuIsa::Avx512, 64, 0.0, 1, 32, 32.0, 16, 256), qwen4()) &&
                  !cpu_cold_wants_bandwidth_probe(topo(CpuIsa::Avx2Fma, 8, 0.0, 1, 32, 32.0, 16), qwen4()),
              "bandwidth probe runs only when the core model says CPU-cold could win");
    }
}

// ---- recommendation ---------------------------------------------------------------------------------

static void test_recommendations() {
    struct Row { const char* name; int gpus; uint64_t vram_gib; double gt; int w; uint64_t ram; const char* profile; const char* must; };
    const Row rows[] = {
        {"B570 10 GB", 1, 9, 16.0, 8, 32, "qwen4-10gb", "--max-seq 32768"},
        {"B580 12 GB", 1, 11, 16.0, 8, 32, "qwen4-12gb", "--moe-cache-slots auto"},
        {"Pro B50 16 GB", 1, 15, 16.0, 8, 64, "qwen4-16gb", "--moe-host-gb 16"},
        {"Pro B60 24 GB", 1, 23, 16.0, 8, 64, "qwen4-24gb", "--prefill-layer-slice 2"},
        {"Pro B70 32 GB", 1, 31, 32.0, 16, 64, "qwen4-32gb", "--dflash --dflash-k 7"},
        {"2x Pro B70", 2, 31, 32.0, 16, 128, "qwen4-2gpu-tp", "--tp 2"},
    };
    for (const Row& r : rows) {
        const Topology t = topo(CpuIsa::Avx2Fma, 8, 35.0, r.gpus, r.vram_gib, r.gt, r.w, r.ram);
        const Decision d = resolve_cpu_cold(CpuColdRequest::Auto, t, qwen4());
        const Recommendation rec = recommend(t, qwen4(), d);
        check(rec.profile == r.profile, std::string(r.name) + " picks " + r.profile + " (got " + rec.profile + ")");
        check(rec.command.rfind("xe-serve serve --model <model-dir>", 0) == 0 && rec.command.find(r.must) != std::string::npos,
              std::string(r.name) + " command contains " + r.must);
        check(rec.command.find("/home/") == std::string::npos, std::string(r.name) + " command has no host paths");
    }
    {   // 16 GB RAM PC gets the LM4 PLE recipe.
        const Topology t = topo(CpuIsa::Avx2Fma, 6, 0.0, 1, 11, 16.0, 8, 16);
        check(recommend(t, qwen4(), resolve_cpu_cold(CpuColdRequest::Auto, t, qwen4())).command.find("--ngram-table") != std::string::npos,
              "16 GB RAM recipe adds the LM4 N-gram table");
    }
    {   // A forced/auto CPU-cold win shows up in the command; PCIe-primary does not.
        const Topology big = topo(CpuIsa::Avx512, 64, 250.0, 1, 12, 16.0, 8, 256);
        const Decision on = resolve_cpu_cold(CpuColdRequest::Auto, big, qwen4());
        check(on.enabled && recommend(big, qwen4(), on).command.find("--moe-cpu-cold on") != std::string::npos, "winning CPU-cold appears in the command");
        const Topology weak = topo(CpuIsa::Avx2Fma, 8, 35.0, 1, 12, 16.0, 8, 64);
        check(recommend(weak, qwen4(), resolve_cpu_cold(CpuColdRequest::Auto, weak, qwen4())).command.find("--moe-cpu-cold") == std::string::npos,
              "PCIe-primary command omits --moe-cpu-cold");
    }
    {   // Giant MoE matrix: RAM minus 24 GiB, pp auto on 2 cards.
        const Topology t = topo(CpuIsa::Avx2Fma, 8, 35.0, 2, 31, 32.0, 16, 64);
        const ModelProfile ds = giant("deepseek_v41");
        const Recommendation rec = recommend(t, ds, resolve_cpu_cold(CpuColdRequest::Auto, t, ds));
        check(rec.profile == "giant-moe-deepseek-v41" && rec.command.find("--pp auto --devices all") != std::string::npos &&
                  rec.command.find("--moe-host-gb 40") != std::string::npos && rec.command.find("--engram-dir <engram-dir>") != std::string::npos,
              "2x B70 + 64 GiB DeepSeek command: pp auto, host 40, engram dir");
        Topology gen3 = t;
        gen3.storage.kind = StorageKind::Nvme;
        gen3.storage.nvme_gen = 3;
        check(!recommend(gen3, ds, resolve_cpu_cold(CpuColdRequest::Auto, gen3, ds)).notes.empty(), "Gen3 NVMe adds a roofline note");
        const ModelProfile glm = giant("glm5_next");
        check(recommend(t, glm, resolve_cpu_cold(CpuColdRequest::Auto, t, glm)).profile == "giant-moe-glm-flash", "GLM picks its own giant profile");
    }
}

static xe2::doctor::Options doctor_opts(Fixture& f);

static void test_muse_glimmer_policy_and_doctor() {
    check(engine_from_model_type("muse_glimmer") == Engine::MuseGlimmer, "muse_glimmer maps to Engine::MuseGlimmer");
    check(engine_from_model_type("muse_glimmer_text") == Engine::MuseGlimmer, "muse_glimmer_text maps to Engine::MuseGlimmer");
    check(std::string(model_format_name(ModelFormat::Int4)) == "int4", "ModelFormat::Int4 name");
    check(std::string(model_format_name(ModelFormat::Nvfp4)) == "nvfp4", "ModelFormat::Nvfp4 name");

    ModelProfile muse;
    muse.model_type = "muse_glimmer";
    muse.format = ModelFormat::Int4;
    muse.moe = false;
    muse.weights_bytes = 16ULL << 30;

    // Dense model: CPU-cold is ALWAYS off and forced-on fails closed even on a 64-core AVX-512 host.
    {
        const Topology big = topo(CpuIsa::Avx512, 64, 250.0, 1, 32, 32.0, 16, 256);
        const Decision au = resolve_cpu_cold(CpuColdRequest::Auto, big, muse);
        check(!au.enabled && !au.error && au.policy == "pcie-bcs", "Muse Glimmer auto keeps CPU-cold off");
        const Decision on = resolve_cpu_cold(CpuColdRequest::On, big, muse);
        check(on.error && !on.enabled, "Muse Glimmer forced --moe-cpu-cold on fails closed");
        ModelProfile forced_moe = muse;
        forced_moe.moe = true;
        check(cpu_cold_format_support(forced_moe).support == Support::No, "Engine::MuseGlimmer refuses CPU-cold even if moe bit set");
    }

    // Hardware-mapped recommendations across 1x B50/B60/B70, 2x B580/B50/B60/B70, and 4x/8x GPUs.
    struct MuseRow { const char* name; int gpus; uint64_t vram; const char* profile; const char* must; const char* must_not; };
    const MuseRow rows[] = {
        {"1x B580 12 GB",    1, 12, "muse-glimmer-15-insufficient-vram", "--kv-quant int4 --max-seq 65536 --no-vision", "--moe-cpu-cold"},
        {"1x Pro B50 16 GB", 1, 16, "muse-glimmer-15-16gb",              "--kv-quant int4 --max-seq 65536 --no-vision", "--dflash"},
        {"1x Pro B60 24 GB", 1, 24, "muse-glimmer-15-24gb",              "--dflash <assistant-dir> --dflash-k 15 --kv-quant int4 --max-seq 262144", "--moe-cpu-cold"},
        {"1x Pro B70 32 GB", 1, 32, "muse-glimmer-15-32gb",              "--dflash <assistant-dir> --dflash-k 15 --kv-quant int4 --max-seq 262144", "--moe-cpu-cold"},
        {"2x B580 24 GB",    2, 12, "muse-glimmer-15-2gpu-tp",           "--tp 2 --dflash <assistant-dir> --dflash-k 15 --max-seq 1048576 --kv-quant int4", "--moe-cpu-cold"},
        {"2x Pro B50 32 GB", 2, 16, "muse-glimmer-15-2gpu-tp",           "--tp 2 --dflash <assistant-dir> --dflash-k 15 --max-seq 1048576 --kv-quant int4", "--moe-cpu-cold"},
        {"2x Pro B60 48 GB", 2, 24, "muse-glimmer-15-2gpu-tp",           "--tp 2 --dflash <assistant-dir> --dflash-k 15 --max-seq 1048576", "--kv-quant int4"},
        {"2x Pro B70 64 GB", 2, 32, "muse-glimmer-15-2gpu-tp",           "--tp 2 --dflash <assistant-dir> --dflash-k 15 --max-seq 1048576", "--kv-quant int4"},
        {"4x Pro B70",       4, 32, "muse-glimmer-15-multi-pp",          "--pp auto --devices all --max-seq 1048576", "--moe-cpu-cold"},
        {"8x Pro B70",       8, 32, "muse-glimmer-15-multi-pp",          "--pp auto --devices all --max-seq 1048576", "--moe-cpu-cold"},
    };
    for (const MuseRow& r : rows) {
        const Topology t = topo(CpuIsa::Avx512, 64, 250.0, r.gpus, r.vram, 32.0, 16, 128);
        const Decision d = resolve_cpu_cold(CpuColdRequest::Auto, t, muse);
        const Recommendation rec = recommend(t, muse, d);
        check(rec.profile == r.profile, std::string("Muse ") + r.name + " picks " + r.profile + " (got " + rec.profile + ")");
        check(rec.command.find(r.must) != std::string::npos, std::string("Muse ") + r.name + " command contains " + r.must);
        check(rec.command.find(r.must_not) == std::string::npos, std::string("Muse ") + r.name + " command omits " + r.must_not);
        check(rec.command.find("/home/") == std::string::npos, std::string("Muse ") + r.name + " command has no host paths");
    }

    // Format variants: NVFP4 and BF16.
    {
        const Topology t32 = topo(CpuIsa::Avx2Fma, 8, 35.0, 1, 32, 32.0, 16, 64);
        ModelProfile nvfp4 = muse;
        nvfp4.format = ModelFormat::Nvfp4;
        const Recommendation rnv = recommend(t32, nvfp4, resolve_cpu_cold(CpuColdRequest::Auto, t32, nvfp4));
        check(rnv.model == "Muse-Glimmer-1.5-30B-NVFP4", "NVFP4 variant sets model name");

        ModelProfile bf16 = muse;
        bf16.format = ModelFormat::Bf16;
        bf16.weights_bytes = 56ULL << 30;
        const Recommendation rbf = recommend(t32, bf16, resolve_cpu_cold(CpuColdRequest::Auto, t32, bf16));
        check(rbf.model == "Muse-Glimmer-1.5-30B" && rbf.quant.find("BF16") != std::string::npos, "BF16 variant sets model and quant");
    }

    // Doctor integration: load_model_profile detects INT4 (fractional_q4), NVFP4 (nested text_config), and BF16 as dense.
    {
        Fixture f("muse_doc");
        make_cpu(f, kAvx512, 32, 2, "64M");
        make_meminfo(f, 128, 100);
        make_gpu(f, "card0", 0xE223, 320, "32.0 GT/s PCIe", 16);
        write_file(f.model_dir / "config.json",
                   "{\"model_type\": \"muse_glimmer\", \"quantization_config\": {\"quant_method\": \"fractional_q4\", \"group_size\": 256}}");
        write_file(f.model_dir / "model-00001.safetensors", "weights");

        xe2::doctor::Options o = doctor_opts(f);
        o.model_dir = f.model_dir.string();
        const xe2::doctor::Report rep = xe2::doctor::collect_report(o);
        check(rep.policy.model_known && rep.policy.model.model_type == "muse_glimmer", "doctor detects muse_glimmer");
        check(rep.policy.model.format == ModelFormat::Int4, "doctor detects fractional_q4 as Int4");
        check(!rep.policy.model.moe && !rep.policy.model.expert_offload, "doctor marks muse_glimmer dense (no expert offload)");
        check(!rep.policy.cpu_cold.enabled && rep.policy.recommendation.profile == "muse-glimmer-15-32gb",
              "doctor keeps CPU-cold off and picks 32 GB Muse recommendation");
        JsonVal j;
        check(JsonParser::try_parse_strict(xe2::doctor::report_json(rep), j), "doctor JSON for Muse Glimmer is strictly valid");
        check(j.at("model").at("format").as_str() == "int4", "doctor JSON reports int4 format");

        // Nested text_config + NVFP4.
        write_file(f.model_dir / "config.json",
                   "{\"text_config\": {\"model_type\": \"muse_glimmer_text\", \"quantization_config\": {\"quant_method\": \"nvfp4\"}}}");
        bool known_nv = false;
        const ModelProfile pnv = xe2::doctor::load_model_profile(f.model_dir.string(), rep.policy.topology.gpu, known_nv);
        check(known_nv && pnv.model_type == "muse_glimmer_text" && pnv.format == ModelFormat::Nvfp4 && !pnv.moe,
              "doctor load_model_profile detects nested muse_glimmer_text NVFP4 as dense");

        // BF16 without quantization_config.
        write_file(f.model_dir / "config.json", "{\"model_type\": \"muse_glimmer\", \"torch_dtype\": \"bfloat16\"}");
        bool known_bf = false;
        const ModelProfile pbf = xe2::doctor::load_model_profile(f.model_dir.string(), rep.policy.topology.gpu, known_bf);
        check(known_bf && pbf.format == ModelFormat::Bf16 && !pbf.moe, "doctor load_model_profile detects Muse BF16 as dense");

        // Official Meta INT4 schema: config.json keeps dtype=bfloat16 while packed_quant_config.json specifies fractional_q4.
        write_file(f.model_dir / "config.json", "{\"model_type\": \"muse_glimmer\", \"dtype\": \"bfloat16\"}");
        write_file(f.model_dir / "packed_quant_config.json",
                   "{\"language_model\": {\"scheme\": \"fractional_q4 (gs=256)\"}}");
        bool known_pq = false;
        const ModelProfile ppq = xe2::doctor::load_model_profile(f.model_dir.string(), rep.policy.topology.gpu, known_pq);
        check(known_pq && ppq.format == ModelFormat::Int4, "doctor detects packed_quant_config.json fractional_q4 as Int4");
        fs::remove(f.model_dir / "packed_quant_config.json");

        // Official NVFP4 schema: hf_quant_config.json specifies quantization.quant_algo = NVFP4.
        write_file(f.model_dir / "hf_quant_config.json",
                   "{\"producer\": {\"name\": \"modelopt\"}, \"quantization\": {\"quant_algo\": \"NVFP4\"}}");
        bool known_hfq = false;
        const ModelProfile phfq = xe2::doctor::load_model_profile(f.model_dir.string(), rep.policy.topology.gpu, known_hfq);
        check(known_hfq && phfq.format == ModelFormat::Nvfp4, "doctor detects hf_quant_config.json NVFP4 as Nvfp4");
        fs::remove(f.model_dir / "hf_quant_config.json");
    }
}

// ---- doctor integration -----------------------------------------------------------------------------

static xe2::doctor::Options doctor_opts(Fixture& f) {
    xe2::doctor::Options o;
    o.roots.sys_root = f.sys.string();
    o.roots.proc_root = f.proc.string();
    o.roots.dev_root = (f.root / "dev").string();
    o.roots.etc_root = (f.root / "etc").string();
    o.models_dir = f.models.string();
    o.group_probe = [] { return std::vector<int>{}; };
    o.memlock_probe = [] { return UINT64_MAX; };
    o.level_zero_probe = [] { return 1; };
    o.storage_free_probe = [](const std::string&) { return 40ULL << 30; };
    o.storage_total_probe = [](const std::string&) { return 1000ULL << 30; };
    o.odirect_probe = [](const std::string&, std::string&) { return true; };
    o.access_probe = [](const std::string&) { return true; };
    o.host_read_probe = [](int) { return 35.0; };
    return o;
}

static const xe2::doctor::Check* find_check(const xe2::doctor::Report& r, const std::string& id) {
    for (const auto& c : r.checks) if (c.id == id) return &c;
    return nullptr;
}

static void test_doctor_json_and_storage() {
    Fixture f("doctor");
    make_cpu(f, kAvx2, 8, 2, "96M");
    make_meminfo(f, 64, 56);
    make_gpu(f, "card0", 0xE223, 320, "32.0 GT/s PCIe", 16);
    write_file(f.proc / "mounts", "/dev/nvme0n1p2 " + f.models.string() + " ext4 rw 0 0\n");
    write_file(f.sys / "block" / "nvme0n1" / "device" / "device" / "current_link_speed", "8.0 GT/s PCIe\n");
    write_file(f.sys / "block" / "nvme0n1" / "device" / "device" / "current_link_width", "x4\n");
    // DeepSeek-V4.1 EXL3 checkpoint: three sparse 100 GiB shards.
    write_file(f.model_dir / "config.json", "{\"model_type\": \"deepseek_v41\"}");
    write_file(f.model_dir / "quantization_config.json", "{\"quant_method\": \"exl3\", \"bits\": 2.5}");
    bool sparse_ok = true;
    for (int i = 0; i < 3 && sparse_ok; ++i) {
        const fs::path p = f.model_dir / ("model-0000" + std::to_string(i) + ".safetensors");
        write_file(p, "x");
        std::error_code ec;
        fs::resize_file(p, 100ULL << 30, ec);
        sparse_ok = !ec;
    }
    if (!sparse_ok) {
        std::fprintf(stderr, "SKIP: filesystem cannot create 100 GiB sparse files; doctor storage checks not run\n");
        return;
    }

    xe2::doctor::Options o = doctor_opts(f);
    o.model_dir = f.model_dir.string();
    const xe2::doctor::Report r = xe2::doctor::collect_report(o);
    const auto* isa = find_check(r, "cpu.isa");
    check(isa && isa->status == xe2::doctor::Status::Pass && isa->summary.find("avx2+fma") != std::string::npos &&
              isa->summary.find("8 physical cores") != std::string::npos && isa->summary.find("L3 96 MiB") != std::string::npos,
          "doctor reports CPU ISA, physical cores and L3");
    const auto* nv = find_check(r, "storage.nvme_link");
    check(nv && nv->status == xe2::doctor::Status::Warn && nv->summary.find("Gen3") != std::string::npos, "Gen3 NVMe + >100 GiB offload warns");
    const auto* full = find_check(r, "storage.fullness");
    check(full && full->status == xe2::doctor::Status::Warn && full->summary.find("96%") != std::string::npos, "96%-full drive + >100 GiB offload warns");
    const auto* pol = find_check(r, "cpu_cold.policy");
    check(pol && pol->status == xe2::doctor::Status::Pass && pol->summary.find("pcie-bcs") != std::string::npos, "auto policy is reported as pcie-bcs");
    check(pol && pol->detail.find("does not call it yet") != std::string::npos, "unwired DeepSeek engine is never claimed as CPU-cold");
    const auto* rec = find_check(r, "recommend.command");
    check(rec && rec->detail.find("--pp auto") == std::string::npos && rec->detail.rfind("xe-serve serve --model", 0) == 0,
          "single-GPU DeepSeek command has no --pp auto");

    const std::string json = xe2::doctor::report_json(r);
    JsonVal j;
    check(JsonParser::try_parse_strict(json, j), "doctor --json stays strictly valid JSON");
    check(j.at("schema").as_str() == "xe-serve.doctor.v1", "schema marker is unchanged (additive fields only)");
    const JsonVal& hw = j.at("hardware");
    check(hw.at("cpu").at("isa").as_str() == "avx2+fma" && hw.at("cpu").at("physical_cores").as_int() == 8 &&
              hw.at("cpu").at("l3_mib").as_int() == 96, "json hardware.cpu");
    check(hw.at("memory").at("tier").as_str().find("desktop-class") != std::string::npos, "json hardware.memory tier from the injected probe");
    check(hw.at("gpu").at("arch").as_str() == "bmg_g31" && hw.at("gpu").at("count").as_int() == 1 &&
              hw.at("gpu").at("pcie_gen").as_int() == 5 && hw.at("gpu").at("p2p").as_str() == "unverified", "json hardware.gpu");
    check(hw.at("storage").at("kind").as_str() == "nvme" && hw.at("storage").at("nvme_gen").as_int() == 3, "json hardware.storage");
    const JsonVal& cc = j.at("cpu_cold");
    check(cc.at("requested").as_str() == "auto" && cc.at("policy").as_str() == "pcie-bcs" && cc.at("enabled").type == JsonVal::Bool &&
              cc.at("format_support").as_str() == "no" && cc.at("rejected").type == JsonVal::Array, "json cpu_cold decision");
    check(j.at("recommendation").at("command").as_str().rfind("xe-serve serve --model", 0) == 0 &&
              j.at("recommendation").at("notes").type == JsonVal::Array, "json recommendation");
    check(j.at("model").at("model_type").as_str() == "deepseek_v41" && j.at("model").at("known").type == JsonVal::Bool, "json model profile");

    // Forced on with an unwired/unsupported engine: the doctor fails closed.
    xe2::doctor::Options forced = doctor_opts(f);
    forced.model_dir = f.model_dir.string();
    forced.cpu_cold_request = "on";
    const xe2::doctor::Report rf = xe2::doctor::collect_report(forced);
    const auto* pf = find_check(rf, "cpu_cold.policy");
    check(pf && pf->status == xe2::doctor::Status::Fail && rf.policy.cpu_cold.error, "--moe-cpu-cold on + unsupported engine is a FAIL");
    check(xe2::doctor::report_human(rf, false).find("recommended command:\n  xe-serve serve") != std::string::npos, "human output prints the recommended command");

    // Default model (no --model) reports the assumed Qwen4 pick and still recommends.
    xe2::doctor::Options dflt = doctor_opts(f);
    const xe2::doctor::Report rd = xe2::doctor::collect_report(dflt);
    check(!rd.policy.model_known && rd.policy.recommendation.profile == "qwen4-32gb", "no --model assumes Qwen4-35B-A3B and picks the 32 GB row");
}

// ---- real-Linux layouts caught on live dual-B70 hardware -------------------------------------------

// Battlemage endpoint 0b:00.0 and its internal port 0a:01.0 both read 2.5 GT/s x1; the slot link is on 09:00.0.
static void make_bridged_gpu(Fixture& f, uint32_t device_id, bool with_vram_file) {
    const fs::path top = f.sys / "devices" / "pci0000:00" / "0000:00:03.1";
    const fs::path up = top / "0000:09:00.0";
    const fs::path mid = up / "0000:0a:01.0";
    const fs::path ep = mid / "0000:0b:00.0";
    auto link = [&](const fs::path& d, const std::string& cur, int cw, const std::string& mx, int mw) {
        write_file(d / "current_link_speed", cur + "\n");
        write_file(d / "current_link_width", "x" + std::to_string(cw) + "\n");
        write_file(d / "max_link_speed", mx + "\n");
        write_file(d / "max_link_width", "x" + std::to_string(mw) + "\n");
    };
    link(up, "16.0 GT/s PCIe", 8, "32.0 GT/s PCIe", 16);
    link(mid, "2.5 GT/s PCIe", 1, "2.5 GT/s PCIe", 1);
    link(ep, "2.5 GT/s PCIe", 1, "2.5 GT/s PCIe", 1);
    char id[16];
    std::snprintf(id, sizeof(id), "0x%04x", device_id);
    write_file(ep / "vendor", "0x8086\n");
    write_file(ep / "device", std::string(id) + "\n");
    if (with_vram_file) write_file(ep / "mem_info_vram_total", std::to_string(32ULL << 30) + "\n");
    const fs::path card = ep / "drm" / "card0";
    fs::create_directories(card);
    fs::create_directory_symlink(ep, card / "device");
    fs::create_directory_symlink(card, f.sys / "class" / "drm" / "card0");
}

static void test_battlemage_internal_bridge_link() {
    check(is_virtual_bridge_link(2.5, 1) && !is_virtual_bridge_link(8.0, 1) && !is_virtual_bridge_link(2.5, 4) && !is_virtual_bridge_link(0.0, 0),
          "only 2.5 GT/s x1 counts as the virtual bridge");
    GpuTopology fake;
    fake.pcie_gt_s = 2.5;
    fake.pcie_width = 1;
    check(std::abs(pcie_bcs_gbps(fake) - kMeasuredBcsCeilingGbps) < 1e-9, "a bridge-only reading is treated as unknown, never 0.2 GB/s");

    Fixture f("bridge");
    make_cpu(f, kAvx2, 8, 2, "96M");
    make_meminfo(f, 64, 56);
    make_bridged_gpu(f, 0xE223, false);
    const auto gpus = xe2::doctor::scan_intel_gpus(f.sys.string());
    check(gpus.size() == 1, "bridged fixture exposes one Battlemage card");
    const xe2::doctor::PcieLink l = xe2::doctor::read_pcie_link(gpus[0].device_path);
    check(l.via_bridge && l.cur_speed_s == "16.0 GT/s PCIe" && l.cur_width == 8 && l.max_width == 16 && l.max_speed_s == "32.0 GT/s PCIe",
          "walks two parents up to the real switch port (Gen4 x8 of Gen5 x16)");
    const GpuTopology t = xe2::doctor::gpu_topology(gpus);
    check(pcie_gen_from_gt_s(t.pcie_gt_s) == 4 && t.pcie_width == 8, "topology reports the slot link, not gen1 x1");
    check(std::abs(pcie_bcs_gbps(t) - 12.6) < 0.1, "BCS estimate follows the Gen4 x8 slot with link efficiency (about 12.6 GB/s)");
    check(t.vram_bytes == (32ULL << 30), "xe driver without mem_info_vram_total: PCI ID table gives 32 GiB");

    xe2::doctor::Options o = doctor_opts(f);
    const xe2::doctor::Report r = xe2::doctor::collect_report(o);
    const auto* pc = find_check(r, "gpu.card0.pcie");
    check(pc && pc->status == xe2::doctor::Status::Warn && pc->detail.find("16.0 GT/s PCIe x8") != std::string::npos,
          "doctor PCIe check judges the slot link and warns about the x8 / Gen4 downgrade");
    const std::string json = xe2::doctor::report_json(r);
    JsonVal j;
    check(JsonParser::try_parse_strict(json, j), "bridged doctor JSON is valid");
    const JsonVal& gpu = j.at("hardware").at("gpu");
    check(gpu.at("pcie_gen").as_int() == 4 && gpu.at("pcie_width").as_int() == 8 && gpu.at("pcie_bcs_gbps").as_double() > 12.0 &&
              std::abs(gpu.at("vram_gib").as_double() - 32.0) < 0.01, "json gpu: gen4 x8, 12.6 GB/s BCS, 32 GiB");
    check(find_check(r, "recommend.command") && find_check(r, "recommend.command")->summary.find("1x bmg_g31 32 GiB") != std::string::npos,
          "recommendation line names the 32 GiB card");
}

static void test_vram_fallback_order() {
    Fixture f("vram");
    make_gpu(f, "card0", 0xE20B, 120, "16.0 GT/s PCIe", 8);   // B580: mem_info_vram_total says 12.0 GiB
    fs::remove(f.sys / "class" / "drm" / "card0" / "device" / "mem_info_vram_total");
    write_file(f.sys / "class" / "drm" / "card0" / "device" / "resource",
               "0x0000000000001000 0x0000000000fffff 0x0\n0x0 0x0 0x0\n0x0000004000000000 0x00000040ffffffff 0x0\n");   // 4 GiB aperture
    check(xe2::doctor::known_vram_bytes(0xE20B) == (12ULL << 30) && xe2::doctor::known_vram_bytes(0xE211) == (24ULL << 30) &&
              xe2::doctor::known_vram_bytes(0xE20C) == (10ULL << 30) && xe2::doctor::known_vram_bytes(0xE212) == (16ULL << 30) &&
              xe2::doctor::known_vram_bytes(0xE220) == (32ULL << 30), "known PCI IDs map to their VRAM size");
    const auto b580 = xe2::doctor::gpu_topology(xe2::doctor::scan_intel_gpus(f.sys.string()));
    check(b580.vram_bytes == (12ULL << 30), "B580 uses the ID table, not a larger BAR2 aperture");
    // Unknown ID falls back to BAR2 when it is at least 4 GiB.
    make_gpu(f, "card1", 0xE224, 0, "16.0 GT/s PCIe", 8);
    fs::remove(f.sys / "class" / "drm" / "card1" / "device" / "mem_info_vram_total");
    write_file(f.sys / "class" / "drm" / "card1" / "device" / "resource",
               "0x0000000000001000 0x0000000000fffff 0x0\n0x0 0x0 0x0\n0x0000004000000000 0x00000041ffffffff 0x0\n");   // 8 GiB aperture
    const auto both = xe2::doctor::gpu_topology(xe2::doctor::scan_intel_gpus(f.sys.string()));
    check(both.count == 2 && both.vram_bytes == (8ULL << 30), "unknown PCI ID falls back to its 8 GiB BAR2 aperture; the smaller card sets per-card VRAM");
}

static void test_nvme_real_layout_and_model_dir_default() {
    Fixture f("nvme");
    make_cpu(f, kAvx2, 8, 2, "96M");
    make_meminfo(f, 64, 56);
    make_gpu(f, "card0", 0xE223, 320, "32.0 GT/s PCIe", 16);
    // /sys/block/nvme1n1/device -> controller (no link files); controller/device -> PCI function (link files).
    const fs::path pci = f.sys / "devices" / "pci0000:00" / "0000:04:00.0";
    write_file(pci / "current_link_speed", "8.0 GT/s PCIe\n");
    write_file(pci / "current_link_width", "x4\n");
    const fs::path ctl = f.sys / "devices" / "virtual" / "nvme" / "nvme1";
    fs::create_directories(ctl);
    fs::create_directory_symlink(pci, ctl / "device");
    fs::create_directories(f.sys / "block" / "nvme1n1");
    fs::create_directory_symlink(ctl, f.sys / "block" / "nvme1n1" / "device");
    int gen = 0, width = 0;
    xe2::doctor::read_nvme_link("/dev/nvme1n1p1", f.sys.string(), gen, width);
    check(gen == 3 && width == 4, "controller -> PCI function link files give Gen3 x4");
    check(xe2::doctor::classify_block_device("/dev/nvme1n1p1", f.sys.string()) == "nvme", "p1 partition resolves to nvme1n1");

    // The mount point is an ancestor of the models directory; two 100 GiB shards live in a subdirectory.
    write_file(f.proc / "mounts", "/dev/nvme1n1p1 " + f.root.string() + " ext4 rw 0 0\n");
    write_file(f.model_dir / "config.json", "{\"model_type\": \"deepseek_v41\"}");
    write_file(f.model_dir / "quantization_config.json", "{\"quant_method\": \"exl3\"}");
    for (int i = 0; i < 2; ++i) {
        const fs::path sh = f.model_dir / ("model-0000" + std::to_string(i) + ".safetensors");
        write_file(sh, "x");
        std::error_code ec;
        fs::resize_file(sh, 100ULL << 30, ec);
        if (ec) { std::fprintf(stderr, "SKIP: no sparse files for the NVMe layout test\n"); return; }
    }
    xe2::doctor::Options o = doctor_opts(f);
    o.models_dir.clear();                     // only --model: its directory decides the storage tier
    o.model_dir = f.model_dir.string();
    const xe2::doctor::Report r = xe2::doctor::collect_report(o);
    const auto* link = find_check(r, "storage.nvme_link");
    check(link && link->status == xe2::doctor::Status::Warn && link->summary.find("Gen3 x4") != std::string::npos,
          "Gen3 NVMe + 200 GiB checkpoint warns when only --model is given");
    const auto* full = find_check(r, "storage.fullness");
    check(full && full->status == xe2::doctor::Status::Warn && full->summary.find("96%") != std::string::npos, "96%-full drive warns");
    const std::string json = xe2::doctor::report_json(r);
    JsonVal j;
    check(JsonParser::try_parse_strict(json, j), "nvme doctor JSON is valid");
    const JsonVal& st = j.at("hardware").at("storage");
    check(st.at("kind").as_str() == "nvme" && st.at("nvme_gen").as_int() == 3 && st.at("used_percent").as_double() > 95.0,
          "json storage: nvme, Gen3, 96% used");
    check(j.at("model").at("cold_expert_gib").as_double() > 100.0, "cold_expert_gib uses the detected 32 GiB card (weights minus 85% of VRAM)");
}

static void test_doctor_cli_validation() {
    std::string out, err;
    char a0[] = "xe-serve", a1[] = "doctor", a2[] = "--moe-cpu-cold", a3[] = "maybe";
    char* argv[] = {a0, a1, a2, a3, nullptr};
    const int rc = xe2::doctor::run_doctor_subcommand(4, argv, [] { return -1; }, &out, &err);
    check(rc == 1 && err.find("--moe-cpu-cold must be auto, on, or off (got 'maybe')") != std::string::npos, "doctor rejects an invalid --moe-cpu-cold value");
    char b3[] = "ON";
    char* argv2[] = {a0, a1, a2, b3, nullptr};
    std::string out2, err2;
    check(xe2::doctor::run_doctor_subcommand(4, argv2, [] { return -1; }, &out2, &err2) == 1, "values are case-sensitive");
    char c2[] = "--moe-cpu-cold";
    char* argv3[] = {a0, a1, c2, nullptr};
    std::string out3, err3;
    check(xe2::doctor::run_doctor_subcommand(3, argv3, [] { return -1; }, &out3, &err3) == 1 && err3.find("Missing value") != std::string::npos,
          "missing value is an error");
}


static void write_safetensors_header(const fs::path& pth, const std::string& hdr) {
    std::ofstream f(pth, std::ios::binary);
    const uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
}

static void test_flashnext180_recommendations() {
    const uint64_t routed = 37906317312ULL;   // 35.303 GiB: full mirror rounds up to 35.4
    auto prof = [&](bool mtp = true) {
        ModelProfile m;
        m.model_type = "qwen4_exp";
        m.format = ModelFormat::Exl3Mul1;
        m.moe = true;
        m.expert_offload = true;
        m.weights_bytes = 44ULL << 30;
        m.routed_expert_bytes = routed;
        m.ngram_sidecar_bytes = 19840121896ULL;
        m.embedded_mtp = mtp;
        return m;
    };
    auto cold_on = [](const Topology& t, const ModelProfile& m) {
        Decision d = resolve_cpu_cold(CpuColdRequest::Auto, t, m);
        d.enabled = true;
        d.requested = CpuColdRequest::Auto;
        return d;
    };
    {   // 1x B70 + 64 GB RAM: NVMe PLE makes the complete 35.4 GiB expert mirror fit.
        const Topology t = topo(CpuIsa::Avx512, 32, 160.0, 1, 32, 32.0, 16, 64);
        const Recommendation r = recommend(t, prof(), cold_on(t, prof()));
        check(r.profile == "qwen38-flashnext-180b-32gb-cache", "1x B70 64 GB picks the single-card 180B cache profile");
        for (const char* x : {"--moe-cache-slots auto", "--moe-host-gb 35.4", "--ngram-residency nvme", "--kv-quant k8v4",
                              "--max-seq 262144", "--mtp-k 3", "--prefix-cache-mb 2048"}) {
            check(r.command.find(x) != std::string::npos, std::string("1x B70 64 GB command contains ") + x);
        }
        check(r.command.find("--moe-cpu-cold") == std::string::npos, "full-mirror 180B never recommends CPU-cold");
        bool mirror_note = false, gdn_note = false;
        for (const auto& n : r.notes) {
            mirror_note = mirror_note || n.find("pins the full routed-expert mirror") != std::string::npos;
            gdn_note = gdn_note || (n.find("XE_GDN_SSTATE=bf16") != std::string::npos && n.find("54 MiB/slot") != std::string::npos);
        }
        check(mirror_note && gdn_note, "1x B70 64 GB notes full-mirror RAM win and BF16 GDN hint");
    }
    {   // Tight RAM rows cap the host tier and keep raw-safetensors NVMe streaming.
        const Topology t32 = topo(CpuIsa::Avx2Fma, 8, 35.0, 1, 32, 32.0, 16, 32);
        const Recommendation r32 = recommend(t32, prof(), resolve_cpu_cold(CpuColdRequest::Off, t32, prof()));
        check(r32.command.find("--moe-host-gb 16") != std::string::npos && r32.command.find("--ngram-residency nvme") != std::string::npos,
              "1x B70 32 GB RAM caps host experts at 16 with NVMe PLE");
        check(r32.command.find("--prefix-cache-mb 2048") == std::string::npos, "32 GB RAM does not spend a fixed 2 GiB prefix budget");
        bool streaming_note = false;
        for (const auto& n : r32.notes) streaming_note = streaming_note || n.find("zero-.xepk 3-tier streaming") != std::string::npos;
        check(streaming_note, "32 GB RAM notes zero-.xepk NVMe streaming");
        const Recommendation r32auto = recommend(t32, prof(), cold_on(t32, prof()));
        check(r32auto.command.find("--moe-cpu-cold") == std::string::npos, "automatic CPU-cold stays out of tight-RAM raw NVMe streaming recipes");
        const Topology t16 = topo(CpuIsa::Avx2Fma, 8, 35.0, 1, 32, 32.0, 16, 16);
        const Recommendation r16 = recommend(t16, prof(), resolve_cpu_cold(CpuColdRequest::Off, t16, prof()));
        check(r16.command.find("--moe-host-gb 4") != std::string::npos, "1x B70 16 GB RAM caps host experts at 4");
    }
    {   // Homogeneous 2x32 GB defaults to EP; heterogeneous cards stay on PP.
        const Topology t2 = topo(CpuIsa::Avx2Fma, 8, 35.0, 2, 32, 32.0, 16, 64);
        const Recommendation r2 = recommend(t2, prof(), resolve_cpu_cold(CpuColdRequest::Off, t2, prof()));
        check(r2.profile == "qwen38-flashnext-180b-2gpu-ep" && r2.command.find("--ep 2 --devices all") != std::string::npos,
              "2x B70 defaults to --ep 2");
        check(r2.command.find("--pp auto") == std::string::npos && r2.command.find("--moe-cache-slots") == std::string::npos,
              "2x B70 EP omits PP and host expert streaming");
        for (const char* x : {"--mtp-k 2", "--kv-quant k8v4", "--max-seq 262144", "--ngram-residency nvme", "--prefix-cache-mb 2048"}) {
            check(r2.command.find(x) != std::string::npos, std::string("2x B70 command contains ") + x);
        }
        bool modes = false;
        for (const auto& n : r2.notes) modes = modes || (n.find("--tp 2") != std::string::npos && n.find("--pp auto") != std::string::npos);
        check(modes, "2x B70 note names EP decode, TP prefill, PP context alternatives");
        const Topology het = topo(CpuIsa::Avx2Fma, 8, 35.0, 2, 12, 32.0, 16, 64);   // B70 + B580 exposes 12 GiB as the smaller card
        const Recommendation rh = recommend(het, prof(), resolve_cpu_cold(CpuColdRequest::Off, het, prof()));
        check(rh.profile == "qwen38-flashnext-180b-2gpu-pp" && rh.command.find("--pp auto --devices all") != std::string::npos &&
                  rh.command.find("--ep 2") == std::string::npos,
              "heterogeneous B70+B580 stays strictly on --pp auto --devices all");
    }
    {   // No embedded MTP means no fail-closed --mtp-k injection.
        const Topology t = topo(CpuIsa::Avx2Fma, 8, 35.0, 1, 32, 32.0, 16, 64);
        const Recommendation r = recommend(t, prof(false), resolve_cpu_cold(CpuColdRequest::Off, t, prof(false)));
        check(r.command.find("--mtp-k") == std::string::npos, "180B without embedded MTP omits --mtp-k");
    }
    {   // Header scan is exact and excludes the resident MTP expert block from the host mirror census.
        Fixture f("flash180scan");
        const std::string hdr = std::string("{\"model.language_model.layers.0.mlp.experts.0.down_proj.trellis\":{\"dtype\":\"I16\",\"shape\":[1],\"data_offsets\":[0,100]},") +
            "\"mtp.layers.0.mlp.experts.0.down_proj.trellis\":{\"dtype\":\"I16\",\"shape\":[1],\"data_offsets\":[100,300]}," +
            "\"model.language_model.layers.0.self_attn.q_proj.trellis\":{\"dtype\":\"I16\",\"shape\":[1],\"data_offsets\":[300,500]}}";
        write_safetensors_header(f.model_dir / "model-00001-of-00001.safetensors", hdr);
        write_file(f.model_dir / "ngram_embedding.safetensors", "x");
        check(scan_safetensors_expert_bytes(f.model_dir.string()) == 100, "expert header scan counts base routed experts only, not MTP or dense tensors");
        check(ngram_sidecar_file_bytes(f.model_dir.string()) == 1, "PLE sidecar detection sees ngram_embedding.safetensors");
        write_file(f.model_dir / "config.json", "{\"model_type\":\"qwen4_exp\",\"text_config\":{\"model_type\":\"qwen4_exp_text\",\"mtp_num_hidden_layers\":1}}");
        bool known = false;
        const ModelProfile m = xe2::doctor::load_model_profile(f.model_dir.string(), GpuTopology{}, known);
        check(known && m.embedded_mtp && m.routed_expert_bytes == 100 && m.ngram_sidecar_bytes == 1,
              "doctor model profile carries exact routed bytes, PLE sidecar size, and embedded-MTP detection");
        write_file(f.model_dir / "config.json", R"({"model_type":"qwen4_exp_text","mtp_num_hidden_layers":1})");
        bool known_text = false;
        check(xe2::doctor::load_model_profile(f.model_dir.string(), GpuTopology{}, known_text).embedded_mtp && known_text,
              "flattened qwen4_exp_text config root also detects embedded MTP");
    }
}

static void test_device_budget_override() {
    Fixture f("gpubudget");
    make_cpu(f, kAvx512, 32, 2, "64M");
    make_meminfo(f, 128, 100);
    make_gpu(f, "card0", 0xE223, 320, "16.0 GT/s PCIe", 8);
    make_gpu(f, "card1", 0xE223, 320, "16.0 GT/s PCIe", 8);
    write_file(f.model_dir / "config.json",
               R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"exl3"}})");
    write_file(f.model_dir / "model.safetensors", "weights");
    xe2::doctor::Options o = doctor_opts(f);
    o.model_dir = f.model_dir.string();
    const xe2::doctor::Report two = xe2::doctor::collect_report(o);
    check(two.policy.topology.gpu.count == 2 && two.policy.recommendation.profile == "qwen4-2gpu-tp",
          "two cards pick the 2-GPU Qwen4 recipe");
    o.topology_gpu_count_override = 1;
    o.topology_vram_bytes_override = 32ULL << 30;
    const xe2::doctor::Report one = xe2::doctor::collect_report(o);
    check(one.policy.topology.gpu.count == 1, "device budget override reduces the policy GPU count to 1");
    check(one.policy.recommendation.profile == "qwen4-32gb", "single-card budget picks qwen4-32gb");
    check(one.policy.recommendation.command.find("--kv-quant int8") != std::string::npos &&
          one.policy.recommendation.command.find("--max-seq 262144") != std::string::npos &&
          one.policy.recommendation.command.find("--prefill-layer-slice 2") != std::string::npos,
          "single-card recipe carries INT8 KV, 262144 context and layer-slice 2");
    check(one.policy.recommendation.command.find("--max-seq 1048576") == std::string::npos,
          "single-card recipe does not inherit the 2-GPU 1M context");
}

static void test_no_hardcoded_cpu_sku() {
    const fs::path hdr = fs::path(__FILE__).parent_path().parent_path() / "src" / "hardware_policy.hpp";
    std::ifstream f(hdr);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    check(!text.empty(), "policy header is readable");
    for (const char* sku : {"Ryzen", "EPYC", "Xeon", "Threadripper", "5700X3D", "Core i", "Raptor", "Zen"}) {
        check(text.find(sku) == std::string::npos, std::string("policy header names no CPU SKU: ") + sku);
    }
    check(text.find("/home/") == std::string::npos, "policy header has no private host paths");
}

int main() {
    test_detect_cpu_and_memory();
    test_bandwidth_model();
    test_request_parser();
    test_policy_matrix();
    test_recommendations();
    test_muse_glimmer_policy_and_doctor();
    test_doctor_json_and_storage();
    test_battlemage_internal_bridge_link();
    test_vram_fallback_order();
    test_nvme_real_layout_and_model_dir_default();
    test_flashnext180_recommendations();
    test_doctor_cli_validation();
    test_device_budget_override();
    test_no_hardcoded_cpu_sku();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_hardware_policy_cpu: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("test_hardware_policy_cpu: all %d checks passed\n", g_checks);
    return 0;
}
