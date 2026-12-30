// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include <algorithm>
#include "l0_runtime.hpp"
#include "platform_compat.hpp"
#include "l0_module_path.hpp"
#include "env_num.hpp"
#include "host_pin_budget.hpp"
#include "vram_reserve.hpp"
#include "spin_wait.hpp"
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace xe2 {

// Ensure Intel NEO/IGC persistent on-disk compiler cache is enabled (without overriding explicit user
// env vars) so 2nd-boot portable SPIR-V JIT on LNL/PTL iGPUs and --force-spirv runs is fast.
static void ensure_neo_shader_cache_env() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* persist_env = std::getenv("NEO_CACHE_PERSISTENT");
        if (persist_env != nullptr && persist_env[0] == '0' && persist_env[1] == '\0') {
            return;
        }
        if (persist_env == nullptr) {
            ::setenv("NEO_CACHE_PERSISTENT", "1", 0);
        }
        if (std::getenv("NEO_CACHE_DIR") == nullptr) {
            const char* xdg = std::getenv("XDG_CACHE_HOME");
            const char* home = std::getenv("HOME");
#if defined(_WIN32)
            if (!home || !home[0]) home = std::getenv("USERPROFILE");
#endif
            std::filesystem::path dir;
            if (xdg != nullptr && xdg[0] != '\0' && std::filesystem::path(xdg).is_absolute()) {
                dir = std::filesystem::path(xdg) / "neo_compiler_cache";
            } else if (home != nullptr && home[0] != '\0' && std::filesystem::path(home).is_absolute()) {
                dir = std::filesystem::path(home) / ".cache" / "neo_compiler_cache";
            }
            if (!dir.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(dir, ec);
                if (!ec) {
                    ::setenv("NEO_CACHE_DIR", dir.string().c_str(), 0);
                } else if (std::getenv("XE_SERVE_L0_DEBUG") != nullptr) {
                    std::fprintf(stderr, "[L0] debug: cannot create NEO shader cache dir %s: %s\n",
                                 dir.string().c_str(), ec.message().c_str());
                }
            }
        }
    });
}

static uint64_t query_device_vram_bytes(ze_device_handle_t dev, uint64_t* out_kmd_usable = nullptr,
                                        uint32_t* out_mem_cnt = nullptr) {
    if (out_kmd_usable) *out_kmd_usable = 0;
    if (out_mem_cnt) *out_mem_cnt = 0;
    uint32_t mc = 0;
    ze_result_t zr = zeDeviceGetMemoryProperties(dev, &mc, nullptr);
    if (zr != ZE_RESULT_SUCCESS || mc == 0) {
        if (zr != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[L0] Warning: zeDeviceGetMemoryProperties(count) failed (code 0x%x)\n",
                         static_cast<unsigned>(zr));
        }
        return 0;
    }
    std::vector<ze_device_memory_properties_t> mp(mc);
#ifdef ZE_STRUCTURE_TYPE_DEVICE_MEMORY_EXT_PROPERTIES
    std::vector<ze_device_memory_ext_properties_t> ext(mc);
    for (uint32_t i = 0; i < mc; ++i) {
        mp[i] = {};
        mp[i].stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
        ext[i] = {};
        ext[i].stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_EXT_PROPERTIES;
        mp[i].pNext = &ext[i];
    }
#else
    for (uint32_t i = 0; i < mc; ++i) {
        mp[i] = {};
        mp[i].stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
    }
#endif
    zr = zeDeviceGetMemoryProperties(dev, &mc, mp.data());
    if (zr != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "[L0] Warning: zeDeviceGetMemoryProperties failed (code 0x%x)\n",
                     static_cast<unsigned>(zr));
        return 0;
    }
    uint64_t total = 0;
    uint64_t kmd_usable = 0;
    for (uint32_t i = 0; i < mc; ++i) {
        total += mp[i].totalSize;
#ifdef ZE_STRUCTURE_TYPE_DEVICE_MEMORY_EXT_PROPERTIES
        kmd_usable += ext[i].physicalSize;
#endif
    }
    if (out_kmd_usable) *out_kmd_usable = kmd_usable;
    if (out_mem_cnt) *out_mem_cnt = mc;
    return total;
}

static std::string classify_intel_gpu_arch(uint32_t ip_major, uint32_t ip_minor, uint32_t device_id) {
    if ((ip_major == 20 && ip_minor == 1) || (device_id & 0xFFF0u) == 0xE200u || (device_id & 0xFFF0u) == 0xE210u) {
        return "bmg_g21"; // Intel Arc Pro B50 / B60 / Arc B580 / B570
    }
    if ((ip_major == 20 && ip_minor == 2) || (device_id & 0xFFF0u) == 0xE220u) {
        return "bmg_g31"; // Intel Arc Pro B65 / B70
    }
    if ((ip_major == 20 && ip_minor == 4) || (device_id & 0xFFE0u) == 0x64A0u) {
        return "lnl_m"; // Intel Lunar Lake Xe2-LPG iGPU (Arc 130V / 140V)
    }
    if (ip_major == 30 || (device_id & 0xFFC0u) == 0xB080u) {
        return "ptl"; // Intel Panther Lake Xe3-LPG iGPU (Arc B390)
    }
    if (ip_major == 12 && (ip_minor == 55 || ip_minor == 56 || ip_minor == 57)) {
        return "acm_g10"; // DG2 / Xe1: A770, A770M, A750, A580 (DG2 fork target)
    }
    return {};
}

static bool is_supported_xe_igpu_arch(const std::string& arch) {
    return arch == "lnl_m" || arch == "ptl";
}

void L0Runtime::list_devices() {
    ze_result_t zr = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (zr != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(
            "Level Zero zeInit failed (code " + std::to_string((int)zr) + "). "
            "Check that Intel compute runtime (intel-level-zero-gpu) is installed and your user can access /dev/dri/renderD* "
            "(try: sudo usermod -aG render,video $USER && newgrp render).");
    }
    uint32_t drv_count = 0;
    ze_check(zeDriverGet(&drv_count, nullptr), "zeDriverGet(count)");
    if (drv_count == 0) {
        std::printf("No Level Zero GPU drivers found.\n");
        return;
    }
    std::vector<ze_driver_handle_t> drivers(drv_count);
    ze_check(zeDriverGet(&drv_count, drivers.data()), "zeDriverGet");
    int idx = 0;
    for (auto drv : drivers) {
        uint32_t dc = 0;
        if (zeDeviceGet(drv, &dc, nullptr) != ZE_RESULT_SUCCESS || dc == 0) continue;
        std::vector<ze_device_handle_t> devs(dc);
        ze_check(zeDeviceGet(drv, &dc, devs.data()), "zeDeviceGet");
        for (auto dev : devs) {
            ze_device_ip_version_ext_t ip_ext{}; ip_ext.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
            ze_device_properties_t props{}; props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            props.pNext = &ip_ext;
            ze_check(zeDeviceGetProperties(dev, &props), "zeDeviceGetProperties");
            if (props.type != ZE_DEVICE_TYPE_GPU) continue;
            uint32_t ip_major = (ip_ext.ipVersion >> 22) & 0x3FFu;
            uint32_t ip_minor = (ip_ext.ipVersion >> 14) & 0xFFu;
            const std::string arch_str = classify_intel_gpu_arch(ip_major, ip_minor, props.deviceId);
            const char* arch = arch_str.empty() ? "spirv-jit" : arch_str.c_str();
            const bool integrated = (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0;
            uint64_t kmd_usable = 0;
            uint64_t vram = query_device_vram_bytes(dev, &kmd_usable);
            if (integrated) {
                const uint64_t avail = mem_available_bytes();
                std::printf("  [%d] %s | pci=0x%04x | ip=%u.%u.%u | arch=%s | UMA=%.2f GiB (host MemAvailable=%.2f GiB)\n",
                            idx++, props.name, props.deviceId,
                            ip_major, ip_minor, ip_ext.ipVersion & 0x3FFFu,
                            arch, vram / 1073741824.0, avail / 1073741824.0);
            } else if (kmd_usable > vram) {
                std::printf("  [%d] %s | pci=0x%04x | ip=%u.%u.%u | arch=%s | VRAM=%.2f GiB (KMD usable=%.2f GiB)\n",
                            idx++, props.name, props.deviceId,
                            ip_major, ip_minor, ip_ext.ipVersion & 0x3FFFu,
                            arch, vram / 1073741824.0, kmd_usable / 1073741824.0);
            } else {
                std::printf("  [%d] %s | pci=0x%04x | ip=%u.%u.%u | arch=%s | VRAM=%.2f GiB\n",
                            idx++, props.name, props.deviceId,
                            ip_major, ip_minor, ip_ext.ipVersion & 0x3FFFu,
                            arch, vram / 1073741824.0);
            }
            if (!integrated && is_legacy_95pct_neo_runtime(vram, kmd_usable, props.deviceId)) {
                const uint64_t rec = estimated_98pct_recovery_bytes(vram, kmd_usable);
                std::printf("      Hint: Level Zero reports ~95%% of VRAM (Intel compute-runtime < 26.44). "
                            "Upgrade intel-compute-runtime >= 26.44.40734.8 to recover ~%.2f GiB.\n",
                            rec / 1073741824.0);
            }
        }
    }
    if (idx == 0) {
        std::printf("No Intel GPU devices found. Check /dev/dri/renderD* permissions (sudo usermod -aG render,video $USER).\n");
    }
}

std::vector<L0Runtime::GpuDeviceInfo> L0Runtime::probe_devices() {
    std::vector<GpuDeviceInfo> out;
    if (zeInit(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS) return out;
    uint32_t drv_count = 0;
    if (zeDriverGet(&drv_count, nullptr) != ZE_RESULT_SUCCESS || drv_count == 0) return out;
    std::vector<ze_driver_handle_t> drivers(drv_count);
    if (zeDriverGet(&drv_count, drivers.data()) != ZE_RESULT_SUCCESS) return out;
    for (auto drv : drivers) {
        uint32_t dc = 0;
        if (zeDeviceGet(drv, &dc, nullptr) != ZE_RESULT_SUCCESS || dc == 0) continue;
        std::vector<ze_device_handle_t> devs(dc);
        if (zeDeviceGet(drv, &dc, devs.data()) != ZE_RESULT_SUCCESS) continue;
        for (auto dev : devs) {
            ze_device_ip_version_ext_t ip_ext{};
            ip_ext.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
            ze_device_properties_t props{};
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            props.pNext = &ip_ext;
            if (zeDeviceGetProperties(dev, &props) != ZE_RESULT_SUCCESS) continue;
            if (props.type != ZE_DEVICE_TYPE_GPU) continue;
            uint32_t ip_major = (ip_ext.ipVersion >> 22) & 0x3FFu;
            uint32_t ip_minor = (ip_ext.ipVersion >> 14) & 0xFFu;
            std::string arch = classify_intel_gpu_arch(ip_major, ip_minor, props.deviceId);
            if (arch.empty()) arch = "spirv-jit";
            uint64_t vram = query_device_vram_bytes(dev);
            out.push_back(GpuDeviceInfo{props.name, vram, props.deviceId, arch});
        }
    }
    return out;
}

bool L0Runtime::can_access_peer(const L0Runtime& a, const L0Runtime& b) {
    if (a.device_ == b.device_) return true;
    ze_bool_t can = 0;
    ze_result_t r = zeDeviceCanAccessPeer(a.device_, b.device_, &can);
    return (r == ZE_RESULT_SUCCESS && can != 0);
}

L0Runtime::L0Runtime(int device_idx, ze_context_handle_t shared_ctx) {
    allow_kernel_spills_ = kernel_spill_override_enabled(std::getenv("XE_ALLOW_KERNEL_SPILLS"));
    ensure_neo_shader_cache_env();
    ze_result_t zr = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (zr != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(
            "Level Zero zeInit failed (code " + std::to_string((int)zr) + "). "
            "Ensure Intel compute runtime (intel-level-zero-gpu) is installed and /dev/dri/renderD* is accessible "
            "(try: sudo usermod -aG render,video $USER && newgrp render).");
    }
    uint32_t drv_count = 0;
    ze_check(zeDriverGet(&drv_count, nullptr), "zeDriverGet(count)");
    if (drv_count == 0) {
        throw std::runtime_error(
            "No Level Zero GPU drivers found. Install Intel compute runtime (intel-level-zero-gpu) "
            "and ensure your user is in the render/video groups.");
    }
    std::vector<ze_driver_handle_t> drivers(drv_count);
    ze_check(zeDriverGet(&drv_count, drivers.data()), "zeDriverGet");

    std::vector<std::pair<ze_driver_handle_t, ze_device_handle_t>> all_gpus;
    for (auto drv : drivers) {
        uint32_t dc = 0;
        if (zeDeviceGet(drv, &dc, nullptr) != ZE_RESULT_SUCCESS || dc == 0) continue;
        std::vector<ze_device_handle_t> devs(dc);
        ze_check(zeDeviceGet(drv, &dc, devs.data()), "zeDeviceGet");
        for (auto dev : devs) {
            ze_device_properties_t props{}; props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            ze_check(zeDeviceGetProperties(dev, &props), "zeDeviceGetProperties");
            if (props.type == ZE_DEVICE_TYPE_GPU) {
                all_gpus.emplace_back(drv, dev);
            }
        }
    }
    if (all_gpus.empty()) throw std::runtime_error("No Level Zero GPU devices found");
    if (device_idx < 0 || device_idx >= (int)all_gpus.size()) {
        throw std::runtime_error("Invalid device_idx " + std::to_string(device_idx) +
                                 " (found " + std::to_string(all_gpus.size()) + " GPUs)");
    }
    driver_ = all_gpus[device_idx].first;
    device_ = all_gpus[device_idx].second;

    if (const char* up = std::getenv("XE_UNCOMPRESSED")) {
        const std::string v(up);
        if (v == "peer")      uncompressed_policy_ = UncompressedPolicy::Peer;
        else if (v == "all")  uncompressed_policy_ = UncompressedPolicy::All;
        else if (v == "none") uncompressed_policy_ = UncompressedPolicy::None;
        else throw std::runtime_error("XE_UNCOMPRESSED must be peer, all or none (got '" + v + "')");
    }
    {
        uint32_t ext_cnt = 0;
        if (zeDriverGetExtensionProperties(driver_, &ext_cnt, nullptr) == ZE_RESULT_SUCCESS && ext_cnt > 0) {
            std::vector<ze_driver_extension_properties_t> exts(ext_cnt);
            if (zeDriverGetExtensionProperties(driver_, &ext_cnt, exts.data()) == ZE_RESULT_SUCCESS) {
                for (uint32_t i = 0; i < ext_cnt; ++i) {
                    if (std::strcmp(exts[i].name, ZE_MEMORY_COMPRESSION_HINTS_EXT_NAME) == 0) {
                        has_compression_hints_ext_ = true;
                    }
                }
            }
        }
    }

    ze_device_ip_version_ext_t ip_ext{};
    ip_ext.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
    ze_device_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    props.pNext = &ip_ext;
    ze_check(zeDeviceGetProperties(device_, &props), "zeDeviceGetProperties");
    device_name_ = props.name;
    device_id_ = props.deviceId;
    max_alloc_bytes_ = props.maxMemAllocSize;
    // Level Zero 1.2+: timerResolution is clock frequency in Hz when >= 1e5, else ns/tick
    if (props.timerResolution >= 100000ULL) {
        ts_ns_per_tick_ = 1e9 / static_cast<double>(props.timerResolution);
    } else if (props.timerResolution > 0) {
        ts_ns_per_tick_ = static_cast<double>(props.timerResolution);
    } else {
        ts_ns_per_tick_ = 1.0;
    }
    ts_mask_ = (props.kernelTimestampValidBits >= 64) ? UINT64_MAX : ((1ULL << props.kernelTimestampValidBits) - 1ULL);

    ip_version_ = ip_ext.ipVersion;
    uint32_t ip_major = (ip_version_ >> 22) & 0x3FFu;
    uint32_t ip_minor = (ip_version_ >> 14) & 0xFFu;
    arch_tag_ = classify_intel_gpu_arch(ip_major, ip_minor, device_id_);

    // Allow Xe2/Xe3 integrated GPUs (Lunar Lake lnl_m, Panther Lake ptl) via portable
    // SPIR-V JIT while still refusing legacy non-Xe2 iGPUs (e.g. Alder Lake Iris Xe
    // sitting at index 0 next to a discrete Arc card).
    is_integrated_ = (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0;
    if (is_integrated_ && !is_supported_xe_igpu_arch(arch_tag_)) {
        throw std::runtime_error(
            "device " + std::to_string(device_idx) + " (" + std::string(props.name) +
            ") is an unsupported integrated GPU; xe-serve supports discrete Intel Arc cards "
            "and Lunar Lake / Panther Lake Xe2/Xe3 iGPUs "
            "(use --list-devices and pass --device <index>)");
    }

    total_vram_bytes_ = query_device_vram_bytes(device_, &kmd_usable_vram_bytes_);
    uint64_t uma_mem_avail = 0;
    if (is_integrated_) {
        set_vram_reserve_uma(true);
        (void)HostPinBudget::process().apply_uma_default();
        uma_mem_avail = mem_available_bytes();
        const uint64_t reserve = vram_reserve_bytes();
        const uint64_t l0_reported = total_vram_bytes_;
        const uint64_t uma_cap = uma_safe_total_vram_bytes(l0_reported, uma_mem_avail, reserve, kUmaOsHeadroomBytes);
        if (uma_mem_avail > 0 && (l0_reported == 0 || uma_cap < l0_reported)) {
            const uint64_t allocatable = vram_allocatable_bytes(uma_cap, reserve);
            std::printf("[L0] Device %d: UMA integrated GPU -> capping allocatable memory to %.2f GiB "
                        "(cap=%.2f GiB, reserve=%.2f GiB, L0 reported %.2f GiB, host MemAvailable %.2f GiB, OS headroom %.2f GiB)\n",
                        device_idx, allocatable / 1073741824.0, uma_cap / 1073741824.0,
                        reserve / 1073741824.0, l0_reported / 1073741824.0,
                        uma_mem_avail / 1073741824.0, kUmaOsHeadroomBytes / 1073741824.0);
            total_vram_bytes_ = uma_cap;
        }
    }
    // Strict cap parsing: a set-but-empty or unparsable XE_VRAM_CAP_GIB stops startup instead of silently
    // leaving VRAM uncapped (the old atof() turned "", "abc" and "nan" into 0.0 and "8x" into 8.0, and
    // an out-of-range value such as "1e30" was an out-of-range float->uint64 conversion).
    {
        const double cap_gib = env_double("XE_VRAM_CAP_GIB", 0.0, 0.0, 1048576.0, EmptyIs::Error);
        if (cap_gib > 0.0) {
            uint64_t cap_bytes = (uint64_t)(cap_gib * 1073741824.0);
            if (total_vram_bytes_ == 0 || cap_bytes < total_vram_bytes_) {
                total_vram_bytes_ = cap_bytes;
                vram_capped_ = true;
                std::printf("[L0] Device %d: simulated VRAM cap active -> %.2f GiB (hard-enforced)\n",
                            device_idx, total_vram_bytes_ / 1073741824.0);
            }
        }
    }
    std::printf("[L0] Device %d: %s (pci=0x%04x, ip=%u.%u.%u, arch=%s, VRAM=%.2f GiB)\n",
                device_idx, device_name_.c_str(), device_id_,
                (ip_version_ >> 22) & 0x3FFu, (ip_version_ >> 14) & 0xFFu, ip_version_ & 0x3FFFu,
                arch_tag_.empty() ? "spirv-jit" : arch_tag_.c_str(),
                total_vram_bytes_ / 1073741824.0);
    if (!vram_capped_ && total_vram_bytes_ > 0) {
        const uint64_t reserve = vram_reserve_bytes();
        const uint64_t allocatable = vram_allocatable_bytes(total_vram_bytes_, reserve);
        if (is_integrated_ && uma_mem_avail > 0) {
            std::printf("[L0] Device %d: UMA accounting: cap=%.2f GiB, host MemAvailable=%.2f GiB, "
                        "maxAlloc=%.2f GiB, xe-serve reserve=%.2f GiB -> %.2f GiB allocatable\n",
                        device_idx,
                        total_vram_bytes_ / 1073741824.0,
                        uma_mem_avail / 1073741824.0,
                        max_alloc_bytes_ / 1073741824.0,
                        reserve / 1073741824.0,
                        allocatable / 1073741824.0);
        } else if (kmd_usable_vram_bytes_ > total_vram_bytes_) {
            const double pct = 100.0 * static_cast<double>(total_vram_bytes_) /
                               static_cast<double>(kmd_usable_vram_bytes_);
            std::printf("[L0] Device %d: VRAM accounting: KMD usable=%.2f GiB, L0 reported=%.2f GiB (%.1f%%), "
                        "maxAlloc=%.2f GiB, xe-serve reserve=%.2f GiB -> %.2f GiB allocatable\n",
                        device_idx,
                        kmd_usable_vram_bytes_ / 1073741824.0,
                        total_vram_bytes_ / 1073741824.0,
                        pct,
                        max_alloc_bytes_ / 1073741824.0,
                        reserve / 1073741824.0,
                        allocatable / 1073741824.0);
        }
        if (!is_integrated_ && is_legacy_95pct_neo_runtime(total_vram_bytes_, kmd_usable_vram_bytes_, device_id_)) {
            const uint64_t rec = estimated_98pct_recovery_bytes(total_vram_bytes_, kmd_usable_vram_bytes_);
            std::printf("[L0] Device %d: Hint: Level Zero reports ~95%% of VRAM (Intel compute-runtime < 26.44). "
                        "Upgrade intel-compute-runtime >= 26.44.40734.8 to recover ~%.2f GiB.\n",
                        device_idx, rec / 1073741824.0);
        }
    }
    std::printf("[L0] Device %d: uncompressed policy=%s, compression-hints extension=%s\n", device_idx,
                uncompressed_policy_ == UncompressedPolicy::Peer ? "peer" :
                (uncompressed_policy_ == UncompressedPolicy::All ? "all" : "none"),
                has_compression_hints_ext_ ? "yes" : "NO (hint not applied)");

    if (shared_ctx != nullptr) {
        context_ = shared_ctx;
        owns_context_ = false;
    } else {
        ze_context_desc_t cdesc{}; cdesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
        ze_check(zeContextCreate(driver_, &cdesc, &context_), "zeContextCreate");
        owns_context_ = true;
    }

    // Pick compute queue group
    uint32_t qg_cnt = 0;
    ze_check(zeDeviceGetCommandQueueGroupProperties(device_, &qg_cnt, nullptr), "zeDeviceGetCommandQueueGroupProperties");
    std::vector<ze_command_queue_group_properties_t> qgp(qg_cnt);
    for (auto& p : qgp) p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    ze_check(zeDeviceGetCommandQueueGroupProperties(device_, &qg_cnt, qgp.data()), "zeDeviceGetCommandQueueGroupProperties");
    uint32_t compute_ord = 0;
    for (uint32_t i = 0; i < qg_cnt; ++i) {
        if (qgp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) {
            compute_ord = i;
            break;
        }
    }

    ze_command_queue_desc_t qdesc{}; qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    compute_ord_ = compute_ord;
    qdesc.ordinal = compute_ord;
    qdesc.index = 0;
    qdesc.flags = 0;
    qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;

    // Fail-closed: every kernel dependency relies on IN_ORDER execution without explicit barriers!
    qdesc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    ze_check(zeCommandListCreateImmediate(context_, device_, &qdesc, &cmdlist_),
             "zeCommandListCreateImmediate(IN_ORDER required)");
    active_cl_ = cmdlist_;
    // Also create a regular command queue for recorded graph replay!
    ze_command_queue_desc_t rq{}; rq.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    rq.ordinal = compute_ord_;
    rq.index = 0;
    rq.flags = 0;
    rq.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    rq.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ze_check(zeCommandQueueCreate(context_, device_, &rq, &queue_), "zeCommandQueueCreate");
    use_queue_fences_ = !env_flag_on("XE_L0_NO_FENCE_SYNC");
    if (use_queue_fences_) {
        bool fences_ok = true;
        for (size_t i = 0; i < kQueueFences; ++i) {
            ze_fence_desc_t fd{};
            fd.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
            fd.flags = ZE_FENCE_FLAG_SIGNALED;
            if (zeFenceCreate(queue_, &fd, &queue_fences_[i]) != ZE_RESULT_SUCCESS) {
                fences_ok = false;
                break;
            }
        }
        if (!fences_ok) {
            for (auto& f : queue_fences_) {
                if (f) { (void)zeFenceDestroy(f); f = nullptr; }
            }
            use_queue_fences_ = false;
        }
    }
    if (const char* e = std::getenv("XE_SERVE_TS_PROFILE")) {
        if (e[0] == '1') {
            ts_mbu_gbps_ = env_double("XE_SERVE_TS_MBU_GBPS", 0, 0, 100000);
            ts_init(16384);
        }
    }
    if (const char* e = std::getenv("XE_L0_SPIN_SYNC")) spin_sync_ = !(e[0] == '0' && e[1] == '\0');
    spin_us_ = parse_wait_us_env("XE_L0_SPIN_US", std::getenv("XE_L0_SPIN_US"), 200u, 20000u);
    yield_limit_us_ = parse_wait_us_env("XE_L0_YIELD_LIMIT_US", std::getenv("XE_L0_YIELD_LIMIT_US"), 2000u, 50000u);
    force_host_visible_events_ = env_flag_on("XE_L0_HOST_VISIBLE_EVENTS");
    ccs_signal_barrier_ = env_flag_on("XE_L0_CCS_SIGNAL_BARRIER");
    init_imm_append_ext();
}

bool L0Runtime::try_drain_for_teardown() noexcept {
    if (dma_fault_poisoned_) return false;
    bool drained = true;
    if (cmdlist_ && zeCommandListHostSynchronize(cmdlist_, UINT64_MAX) != ZE_RESULT_SUCCESS) drained = false;
    if (queue_ && zeCommandQueueSynchronize(queue_, UINT64_MAX) != ZE_RESULT_SUCCESS) drained = false;
    if (copy_cl_ && zeCommandListHostSynchronize(copy_cl_, UINT64_MAX) != ZE_RESULT_SUCCESS) drained = false;
    if (copy_cl2_ && zeCommandListHostSynchronize(copy_cl2_, UINT64_MAX) != ZE_RESULT_SUCCESS) drained = false;
    if (copy_queue_ && zeCommandQueueSynchronize(copy_queue_, UINT64_MAX) != ZE_RESULT_SUCCESS) drained = false;
    if (copy_queue2_ && zeCommandQueueSynchronize(copy_queue2_, UINT64_MAX) != ZE_RESULT_SUCCESS) drained = false;
    if (!drained) dma_fault_poisoned_ = true;
    return drained;
}

L0Runtime::~L0Runtime() {
    if (!try_drain_for_teardown()) {
        std::fprintf(stderr, "[L0] warning: skipping destruction of unconfirmed GPU command lists and buffers after DMA drain fault\n");
        return;
    }
    bool ok = true;
    auto record = [&](ze_result_t status) {
        if (status != ZE_RESULT_SUCCESS) ok = false;
        return status;
    };
    // Command lists, fences, and queues first: they may still refer to events, kernels, and backing memory.
    for (auto rc : recorded_bcs_cls_) record(zeCommandListDestroy(rc));
    for (auto& f : copy_queue_fences_) {
        if (f) { record(zeFenceDestroy(f)); f = nullptr; }
    }
    if (copy_queue2_) record(zeCommandQueueDestroy(copy_queue2_));
    if (copy_queue_) record(zeCommandQueueDestroy(copy_queue_));
    if (copy_cl2_) record(zeCommandListDestroy(copy_cl2_));
    if (copy_cl_) record(zeCommandListDestroy(copy_cl_));
    for (auto rc : recorded_cls_) record(zeCommandListDestroy(rc));
    for (auto& f : queue_fences_) {
        if (f) { record(zeFenceDestroy(f)); f = nullptr; }
    }
    if (queue_) record(zeCommandQueueDestroy(queue_));
    if (cmdlist_) record(zeCommandListDestroy(cmdlist_));
    for (auto ev : ts_events_) record(zeEventDestroy(ev));
    if (ts_pool_) record(zeEventPoolDestroy(ts_pool_));
    for (auto ev : copy_events_) record(zeEventDestroy(ev));
    if (copy_pool_) record(zeEventPoolDestroy(copy_pool_));
    for (auto ep : extra_copy_pools_) {
        if (ep) record(zeEventPoolDestroy(ep));
    }
    extra_copy_pools_.clear();
    for (auto& gp : copy_gpu_pools_) destroy_event_pool(gp);
    copy_gpu_pools_.clear();
    copy_gpu_events_.clear();
    device_only_events_.clear();
    for (auto k : cloned_kernels_) record(zeKernelDestroy(k));
    cloned_kernels_.clear();
    for (auto& kv : kernels_) record(zeKernelDestroy(kv.second));
    for (auto m : modules_) record(zeModuleDestroy(m));
    {
        std::lock_guard<std::mutex> lk(vmem_mu_);
        // Cache arena leases are exact whole-handle mappings at slot == physical id. Unmap every live
        // slot and release the arena VA before any backing physical object is destroyed.
        if (vmem_cache_arena_ && vmem_chunk_bytes_ > 0) {
            const size_t arena_chunks = vmem_lease_active_.size();
            const size_t arena_bytes = arena_chunks * vmem_chunk_bytes_;
            for (size_t id = 0; id < arena_chunks; ++id) {
                if (vmem_lease_active_[id] == 0) continue;
                record(vmem_result("zeVirtualMemUnmap(cache-teardown)",
                    zeVirtualMemUnmap(context_, static_cast<uint8_t*>(vmem_cache_arena_) + id * vmem_chunk_bytes_,
                                      vmem_chunk_bytes_)));
            }
            record(vmem_result("zeVirtualMemFree(cache-teardown)",
                               zeVirtualMemFree(context_, vmem_cache_arena_, arena_bytes)));
            vmem_cache_arena_ = nullptr;
            vmem_lease_active_.clear();
            vmem_leased_ = 0;
        }
        // First pass: unmap pooled pages and free every virtual reservation. Fixed physical handles are
        // deliberately untouched here so no physical destroy can precede any VA free.
        for (auto& r : vmem_ranges_) {
            if (r.va_base && vmem_chunk_bytes_ > 0) {
                size_t end = r.mapped_chunks;
                while (end > 0) {
                    const size_t len = end <= r.map_lengths.size() ? r.map_lengths[end - 1] : 0;
                    if (len == 0 || len > end) break;
                    const size_t start = end - len;
                    const ze_result_t res = record(vmem_result("zeVirtualMemUnmap(teardown)",
                        zeVirtualMemUnmap(context_, static_cast<uint8_t*>(r.va_base) + start * vmem_chunk_bytes_,
                                          len * vmem_chunk_bytes_)));
                    if (res == ZE_RESULT_SUCCESS) r.mapped_chunks = start;
                    end = start; // a refused run is left owned, but later runs are still visited
                }
                record(vmem_result("zeVirtualMemFree(teardown)", zeVirtualMemFree(context_, r.va_base, r.reserved_bytes)));
            }
        }
        // Second pass: elastic fixed backing objects, only after all virtual reservations above are freed.
        for (auto& r : vmem_ranges_) {
            for (auto pm : r.fixed_phys) {
                if (pm) record(vmem_result("zePhysicalMemDestroy(fixed teardown)", zePhysicalMemDestroy(context_, pm)));
            }
        }
        vmem_ranges_.clear();
        for (const auto& pc : vmem_phys_) {
            if (pc.handle && pc.offset == 0)
                record(vmem_result("zePhysicalMemDestroy(pool teardown)", zePhysicalMemDestroy(context_, pc.handle)));
        }
        vmem_phys_.clear();
        vmem_free_chunks_.clear();
        vmem_reclaim_ = {};
        vmem_reclaiming_ = false;
        vmem_ready_ = false;
        vmem_max_chunks_ = 0;
        vmem_chunk_bytes_ = 0;
        vmem_slab_chunks_ = 1;
    }
    for (const auto& ip : imported_host_allocs_) {
        bool released = true;
        if (zex_release_ext_ptr_ && driver_) {
            ze_result_t r = zex_release_ext_ptr_(driver_, ip.first);
            if (r != ZE_RESULT_SUCCESS) {
                ok = false;
                std::fprintf(stderr, "[L0] warning: zexDriverReleaseImportedPointer failed (0x%x)\n", (unsigned)r);
                released = false;
            }
        }
        if (released) {
            xe_aligned_free(ip.first);
            HostPinBudget::process().release(ip.second);
        }
    }
    imported_host_allocs_.clear();
    for (const auto& hp : host_allocs_) {
        if (record(zeMemFree(context_, hp.first)) == ZE_RESULT_SUCCESS) HostPinBudget::process().release(hp.second);
    }
    host_allocs_.clear();
    xefitq_h128_dots_ = nullptr;
    xefitq_h128_dots_bytes_ = 0;
    for (const auto& dp : device_allocs_) record(zeMemFree(context_, dp.first));
    device_allocs_.clear();
    if (owns_context_ && context_) record(zeContextDestroy(context_));
    if (teardown_confirmed_) *teardown_confirmed_ = ok;
}

namespace {

// Level Zero returns an anonymous enum; print it as hex plus the build log so a
// failed zeModuleCreate is diagnosable instead of just "failed with empty log".
std::string module_build_log_text(ze_module_build_log_handle_t log) {
    if (!log) return "<no build log handle>";
    size_t lsz = 0;
    if (zeModuleBuildLogGetString(log, &lsz, nullptr) != ZE_RESULT_SUCCESS || lsz == 0) {
        return "<empty build log>";
    }
    std::string s(lsz, '\0');
    if (zeModuleBuildLogGetString(log, &lsz, s.data()) != ZE_RESULT_SUCCESS) {
        return "<build log unreadable>";
    }
    s.resize(std::char_traits<char>::length(s.c_str()));
    return s;
}

std::string describe_module_failure(const char* what, const std::string& path,
                                    ze_result_t r, ze_module_build_log_handle_t log) {
    char hex[16];
    std::snprintf(hex, sizeof(hex), "0x%08x", (unsigned)r);
    std::string msg = what + (" failed for " + path) + " (ze_result_t=" + hex + "): ";
    msg += module_build_log_text(log);
    return msg;
}

}  // namespace

ze_module_handle_t L0Runtime::load_zebin(const std::string& path) {
    const bool prof = (std::getenv("XE_LOAD_PROFILE") != nullptr && std::getenv("XE_LOAD_PROFILE")[0] == '1');
    const auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open zebin: " + path);
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0);
    std::vector<uint8_t> bin(sz);
    ifs.read(reinterpret_cast<char*>(bin.data()), (std::streamsize)sz);

    ze_module_desc_t mdesc{}; mdesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    mdesc.format = ZE_MODULE_FORMAT_NATIVE;
    mdesc.inputSize = bin.size();
    mdesc.pInputModule = bin.data();
    ze_module_handle_t mod = nullptr;
    ze_module_build_log_handle_t log = nullptr;
    const auto t1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    ze_result_t r = zeModuleCreate(context_, device_, &mdesc, &mod, &log);
    const auto t2 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) {
        const auto sl = path.rfind('/');
        const char* base = (sl == std::string::npos) ? path.c_str() : path.c_str() + sl + 1;
        std::fprintf(stderr, "[load-prof] zeModuleCreate %s sz=%.2fMiB read=%.1fms create=%.1fms\n",
                     base, sz / 1048576.0,
                     std::chrono::duration<double, std::milli>(t1 - t0).count(),
                     std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
    if (r != ZE_RESULT_SUCCESS) {
        std::string msg = describe_module_failure("zeModuleCreate(native)", path, r, log);
        if (log) zeModuleBuildLogDestroy(log);
        throw std::runtime_error(msg);
    }
    if (log) zeModuleBuildLogDestroy(log);
    modules_.push_back(mod);
    return mod;
}


ze_module_handle_t L0Runtime::load_spirv(const std::string& path, const std::string& build_flags) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open SPIR-V module: " + path);
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0);
    std::vector<uint8_t> spv(sz);
    ifs.read(reinterpret_cast<char*>(spv.data()), (std::streamsize)sz);

    // Level Zero zeModuleCreate(IL_SPIRV) uses -ze-opt-large-register-file for 256-GRF mode,
    // whereas ocloc OpenCL C callers pass -cl-intel-256-GRF-per-thread. Translate it so
    // SPIR-V JIT modules on Xe2/Xe3 GPUs (e.g. LNL/PTL) compile with 256 GRF and 0 spills.
    std::string effective_flags = build_flags;
    {
        const std::string ocl_256 = "-cl-intel-256-GRF-per-thread";
        const std::string ze_256 = "-ze-opt-large-register-file";
        size_t pos = effective_flags.find(ocl_256);
        while (pos != std::string::npos) {
            effective_flags.replace(pos, ocl_256.size(), ze_256);
            pos = effective_flags.find(ocl_256, pos + ze_256.size());
        }
    }

    ze_module_desc_t mdesc{};
    mdesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    mdesc.format = ZE_MODULE_FORMAT_IL_SPIRV;
    mdesc.inputSize = spv.size();
    mdesc.pInputModule = spv.data();
    mdesc.pBuildFlags = effective_flags.empty() ? nullptr : effective_flags.c_str();
    ze_module_handle_t mod = nullptr;
    ze_module_build_log_handle_t log = nullptr;
    ze_result_t r = zeModuleCreate(context_, device_, &mdesc, &mod, &log);
    if (r != ZE_RESULT_SUCCESS) {
        std::string msg = describe_module_failure("zeModuleCreate(SPIR-V)", path, r, log);
        if (log) zeModuleBuildLogDestroy(log);
        throw std::runtime_error(msg);
    }
    if (log) zeModuleBuildLogDestroy(log);
    modules_.push_back(mod);
    return mod;
}

ze_module_handle_t L0Runtime::load_module(const std::string& kernel_dir, const std::string& stem,
                                          const std::string& jit_build_flags) {
    const bool l0_debug = std::getenv("XE_SERVE_L0_DEBUG") != nullptr;
    if (!force_spirv_ && !arch_tag_.empty()) {
        std::string aot = kernel_dir + "/" + stem + "_" + arch_tag_ + ".bin";
        std::ifstream test(aot, std::ios::binary);
        if (test.good()) {
            try {
                ze_module_handle_t mod = load_zebin(aot);
                if (l0_debug) std::fprintf(stderr, "[L0] loaded native module %s\n", aot.c_str());
                return mod;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[L0] AOT load failed for %s (%s); falling back to SPIR-V JIT\n",
                             aot.c_str(), e.what());
            }
        } else if (l0_debug) {
            std::fprintf(stderr, "[L0] no native module %s\n", aot.c_str());
        }
    }
    // DG2/Xe1 is the only arch-specific SPIR-V consumer. Battlemage uses the
    // validated portable SPIR-V rather than a stale arch-specific artifact.
    std::string spv = l0_select_spv_path(kernel_dir, stem, arch_tag_);
    {
        std::ifstream test(spv, std::ios::binary);
        if (test.good()) {
            if (!spirv_notified_) {
                const char* persist_env = std::getenv("NEO_CACHE_PERSISTENT");
                const bool cache_on = !(persist_env != nullptr && persist_env[0] == '0' && persist_env[1] == '\0');
                const char* cache_dir = std::getenv("NEO_CACHE_DIR");
                if (cache_on) {
                    std::printf("[L0] Notice: using portable SPIR-V JIT (%s); first compile takes a few seconds "
                                "(persistent NEO cache enabled%s%s).\n",
                                force_spirv_ ? "--force-spirv requested" : "no prebuilt AOT for this GPU arch",
                                (cache_dir && cache_dir[0] != '\0') ? ": " : "",
                                (cache_dir && cache_dir[0] != '\0') ? cache_dir : "");
                } else {
                    std::printf("[L0] Notice: using portable SPIR-V JIT (%s); first compile takes a few seconds "
                                "(persistent NEO cache disabled).\n",
                                force_spirv_ ? "--force-spirv requested" : "no prebuilt AOT for this GPU arch");
                }
                spirv_notified_ = true;
            }
            const std::string spv_flags = l0_resolve_spirv_build_flags(stem, jit_build_flags);
            ze_module_handle_t mod = load_spirv(spv, spv_flags);
            if (l0_debug) std::fprintf(stderr, "[L0] loaded SPIR-V module %s\n", spv.c_str());
            return mod;
        }
    }
    throw std::runtime_error("No compatible AOT (.bin) or SPIR-V (.spv) kernel module found for " + stem + " in " + kernel_dir);
}

void L0Runtime::check_vram_budget(size_t extra_bytes, const char* what) const {
    if (total_vram_bytes_ == 0) return;
    const uint64_t kMargin = vram_reserve_bytes();
    uint64_t projected = alloc_device_bytes_ + extra_bytes;
    if (projected + kMargin > total_vram_bytes_) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
                      "VRAM budget exceeded for %s: need %.2f GiB (+%.2f GiB driver reserve) > %.2f GiB %s on %s. "
                      "To make it fit, try in this order: "
                      "--moe-cache-slots auto (Qwen4 MoE / Gemma-4-26B-A4B: keep a GPU LRU cache of routed experts, stream the rest from pinned host RAM), "
                      "--no-vision (saves ~1.0 GiB), --no-mtp, --prefill-chunk 1024 (or 512: shrinks the prefill arena), "
                      "a smaller --max-seq, or --tp 2 on two cards. "
                      "To split the model across machines instead, see docs/CASCADIA.md.",
                      what, projected / 1073741824.0, kMargin / 1073741824.0, total_vram_bytes_ / 1073741824.0,
                      vram_capped_ ? "available under --vram-cap" : "of device memory", device_name_.c_str());
        throw std::runtime_error(buf);
    }
}

void L0Runtime::register_kernel_props(ze_kernel_handle_t k, const std::string& name, bool optional_kernel) {
    ze_kernel_properties_t zprops{};
    zprops.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    ze_result_t zr = zeKernelGetProperties(k, &zprops);
    if (zr != ZE_RESULT_SUCCESS) {
        zeKernelDestroy(k);
        ze_check(zr, ("zeKernelGetProperties(" + name + ")").c_str());
    }
    KernelMemoryProps props{zprops.spillMemSize, zprops.privateMemSize, zprops.maxSubgroupSize};
    kernel_mem_props_[k] = props;

    const KernelSpillCreateAction action = kernel_spill_create_action(props.spill_mem_size, optional_kernel,
                                                                      allow_kernel_spills_);
    if (props.spill_mem_size != 0) {
        const char* policy = allow_kernel_spills_ ? "allowed by XE_ALLOW_KERNEL_SPILLS=1"
                             : action == KernelSpillCreateAction::FailAtCreate ? "failing closed now"
                             : "optional probe; failing closed before first dispatch";
        std::fprintf(stderr,
                     "[L0] kernel %s: spillMemSize=%u privateMemSize=%u maxSubgroupSize=%u "
                     "(zero-spill contract violated; %s)\n",
                     name.c_str(), props.spill_mem_size, props.private_mem_size, props.max_subgroup_size, policy);
        if (action == KernelSpillCreateAction::FailAtCreate) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "zero-spill kernel contract violated for required kernel %s: spillMemSize=%u "
                          "privateMemSize=%u maxSubgroupSize=%u (set XE_ALLOW_KERNEL_SPILLS=1 only for diagnostics)",
                          name.c_str(), props.spill_mem_size, props.private_mem_size, props.max_subgroup_size);
            zeKernelDestroy(k);
            throw std::runtime_error(buf);
        }
        if (action == KernelSpillCreateAction::FailAtFirstDispatch) ++spilling_kernel_count_;
    } else if (env_flag_on("XE_L0_KERNEL_PROPS")) {
        std::printf("[L0] kernel %s: spillMemSize=0 privateMemSize=%u maxSubgroupSize=%u\n",
                    name.c_str(), props.private_mem_size, props.max_subgroup_size);
    }
}

void L0Runtime::validate_kernel_dispatch(ze_kernel_handle_t k) const {
    if (allow_kernel_spills_ || spilling_kernel_count_ == 0) return;
    const auto it = kernel_mem_props_.find(k);
    if (it == kernel_mem_props_.end() || !kernel_spill_blocks_dispatch(it->second.spill_mem_size, false)) return;
    const auto ni = kernel_names_.find(k);
    const std::string name = ni != kernel_names_.end() ? ni->second : "unknown";
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "zero-spill kernel contract violated before dispatching optional kernel %s: spillMemSize=%u "
                  "privateMemSize=%u maxSubgroupSize=%u (set XE_ALLOW_KERNEL_SPILLS=1 only for diagnostics)",
                  name.c_str(), it->second.spill_mem_size, it->second.private_mem_size, it->second.max_subgroup_size);
    throw std::runtime_error(buf);
}

ze_kernel_handle_t L0Runtime::get_kernel(ze_module_handle_t mod, const std::string& name) {
    std::string key = std::to_string(reinterpret_cast<uintptr_t>(mod)) + ":" + name;
    auto it = kernels_.find(key);
    if (it != kernels_.end()) {
        const auto pi = kernel_mem_props_.find(it->second);
        if (!allow_kernel_spills_ && pi != kernel_mem_props_.end() && pi->second.spill_mem_size != 0) {
            throw std::runtime_error("zero-spill kernel contract violated for required kernel " + name +
                                     " (kernel was first obtained through an optional probe)");
        }
        return it->second;
    }
    ze_kernel_desc_t kdesc{}; kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kdesc.pKernelName = name.c_str();
    ze_kernel_handle_t k = nullptr;
    ze_result_t r = zeKernelCreate(mod, &kdesc, &k);
    if (r != ZE_RESULT_SUCCESS) {
        char hex[16];
        std::snprintf(hex, sizeof(hex), "0x%08x", (unsigned)r);
        throw std::runtime_error("zeKernelCreate failed for " + name + " (ze_result_t=" + hex + ")");
    }
    register_kernel_props(k, name, false);
    kernels_[key] = k;
    kernel_names_[k] = name;
    return k;
}

ze_kernel_handle_t L0Runtime::try_get_kernel(ze_module_handle_t mod, const std::string& name) {
    std::string key = std::to_string(reinterpret_cast<uintptr_t>(mod)) + ":" + name;
    auto it = kernels_.find(key);
    if (it != kernels_.end()) return it->second;
    ze_kernel_desc_t kdesc{}; kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kdesc.pKernelName = name.c_str();
    ze_kernel_handle_t k = nullptr;
    ze_result_t r = zeKernelCreate(mod, &kdesc, &k);
    if (r == ZE_RESULT_ERROR_INVALID_KERNEL_NAME) return nullptr;
    if (r != ZE_RESULT_SUCCESS) ze_check(r, ("zeKernelCreate(" + name + ")").c_str());
    register_kernel_props(k, name, true);
    kernels_[key] = k;
    kernel_names_[k] = name;
    return k;
}

ze_kernel_handle_t L0Runtime::clone_kernel(ze_module_handle_t mod, const std::string& name) {
    ze_kernel_desc_t kdesc{}; kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kdesc.pKernelName = name.c_str();
    ze_kernel_handle_t k = nullptr;
    ze_result_t r = zeKernelCreate(mod, &kdesc, &k);
    if (r != ZE_RESULT_SUCCESS) {
        char hex[16];
        std::snprintf(hex, sizeof(hex), "0x%08x", (unsigned)r);
        throw std::runtime_error("zeKernelCreate(clone) failed for " + name + " (ze_result_t=" + hex + ")");
    }
    register_kernel_props(k, name, false);
    cloned_kernels_.push_back(k);
    kernel_names_[k] = name;
    return k;
}

void* L0Runtime::alloc_device(size_t bytes, size_t align) {
    return alloc_device_impl(bytes, align, uncompressed_policy_ == UncompressedPolicy::All);
}

void* L0Runtime::ensure_xefitq_h128_dots(int n_rows) {
    if (n_rows <= 0) return xefitq_h128_dots_;
    const size_t need = static_cast<size_t>(n_rows) * sizeof(float);
    if (xefitq_h128_dots_ != nullptr && xefitq_h128_dots_bytes_ >= need) return xefitq_h128_dots_;
    if (xefitq_h128_dots_ != nullptr) {
        throw std::runtime_error("KroQ H_128 decode scratch is too small for n_rows=" + std::to_string(n_rows));
    }
    // 1 Mi floats covers every dense KroQ linear (and 128K-vocab heads) without relocating.
    const size_t cap = std::max(need, static_cast<size_t>(1u << 20) * sizeof(float));
    xefitq_h128_dots_ = alloc_device(cap, 64);
    xefitq_h128_dots_bytes_ = cap;
    return xefitq_h128_dots_;
}

void* L0Runtime::alloc_device_peer(size_t bytes, size_t align) {
    return alloc_device_impl(bytes, align, uncompressed_policy_ != UncompressedPolicy::None);
}

namespace {
class HostPinReservation {
public:
    explicit HostPinReservation(uint64_t bytes) : bytes_(bytes) {}
    HostPinReservation(const HostPinReservation&) = delete;
    HostPinReservation& operator=(const HostPinReservation&) = delete;
    ~HostPinReservation() {
        if (active_) HostPinBudget::process().release(bytes_);
    }
    void disarm() { active_ = false; }
private:
    uint64_t bytes_;
    bool active_ = true;
};

inline uint64_t pin_current_available(uint64_t bytes) {
    return bytes >= (1ULL << 20) ? mem_available_bytes() : 0;
}
} // namespace

void* L0Runtime::alloc_device_impl(size_t bytes, size_t align, bool uncompressed) {
    if (bytes == 0) bytes = 64;
    check_vram_budget(bytes, vram_capped_ ? "simulated --vram-cap" : "device allocation");
    if (max_alloc_bytes_ > 0 && bytes > max_alloc_bytes_) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "Single GPU allocation %.2f GiB exceeds device maxMemAllocSize (%.2f GiB) on %s. Reduce --max-seq.",
                      bytes / 1073741824.0, max_alloc_bytes_ / 1073741824.0, device_name_.c_str());
        throw std::runtime_error(buf);
    }
    ze_memory_compression_hints_ext_desc_t hint{};
    hint.stype = ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC;
    hint.flags = ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED;
    ze_device_mem_alloc_desc_t ddesc{}; ddesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    ddesc.pNext = (uncompressed && has_compression_hints_ext_) ? &hint : nullptr;
    ddesc.flags = 0;
    ddesc.ordinal = 0;
    void* ptr = nullptr;
    ze_check(zeMemAllocDevice(context_, &ddesc, bytes, align, device_, &ptr), "zeMemAllocDevice");
    try {
        device_allocs_.emplace(ptr, bytes);
    } catch (...) {
        (void)zeMemFree(context_, ptr);
        throw;
    }
    alloc_device_bytes_ += bytes;
    return ptr;
}

void L0Runtime::free_device(void* ptr, size_t bytes) {
    (void)bytes; // the allocation table keeps the exact size requested at allocation time
    if (ptr == nullptr) return;
    auto it = device_allocs_.find(ptr);
    if (it == device_allocs_.end()) throw std::runtime_error("free_device: pointer was not allocated by alloc_device*");
    const size_t alloc_bytes = it->second;
    sync(); // nothing queued may still read the allocation
    if (copy_cl_) sync_bcs();
    if (queue_) sync_queue();
    ze_check(zeMemFree(context_, ptr), "zeMemFree");
    kernel_dispatch_cache_.clear(); // prevent stale pointer-bit reuse across zeMemAlloc/zeMemFree
    ++dispatch_cache_epoch_;
    device_allocs_.erase(it);
    alloc_device_bytes_ = alloc_device_bytes_ >= alloc_bytes ? alloc_device_bytes_ - alloc_bytes : 0;
}

void* L0Runtime::alloc_host_impl(size_t bytes, size_t align, uint32_t flags) {
    if (bytes == 0) bytes = 64;
    if (!HostPinBudget::process().try_acquire(bytes, pin_current_available(bytes))) {
        const uint64_t hr = HostPinBudget::process().headroom_bytes();
        char hr_buf[64];
        std::snprintf(hr_buf, sizeof(hr_buf), "%.0f MiB (%.2f GiB)", hr / 1048576.0, hr / 1073741824.0);
        throw std::runtime_error("pinned host allocation of " + std::to_string(bytes) +
                                 " bytes refused: host memory budget requires " + std::string(hr_buf) +
                                 " of MemAvailable headroom (override with XE_HOST_PIN_HEADROOM_MB=<MiB>)");
    }
    HostPinReservation pin(bytes);
    ze_host_mem_alloc_desc_t hdesc{}; hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    hdesc.flags = flags;
    void* ptr = nullptr;
    ze_result_t res = zeMemAllocHost(context_, &hdesc, bytes, align, &ptr);
    if (res != ZE_RESULT_SUCCESS && flags != 0) {
        hdesc.flags = 0;
        res = zeMemAllocHost(context_, &hdesc, bytes, align, &ptr);
    }
    ze_check(res, "zeMemAllocHost");
    try {
        host_allocs_.emplace(ptr, bytes);
    } catch (...) {
        (void)zeMemFree(context_, ptr);
        throw;
    }
    pin.disarm();
    return ptr;
}

void* L0Runtime::alloc_host(size_t bytes, size_t align) {
    return alloc_host_impl(bytes, align, 0);
}

void* L0Runtime::alloc_host_cached(size_t bytes, size_t align) {
    return alloc_host_impl(bytes, align, ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED);
}

void* L0Runtime::alloc_host_wc(size_t bytes, size_t align) {
    return alloc_host_impl(bytes, align, ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED);
}

void* L0Runtime::alloc_host_uncached(size_t bytes, size_t align) {
    return alloc_host_impl(bytes, align, ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED);
}

void L0Runtime::free_host(void* ptr) {
    if (ptr == nullptr) return;
    auto it = host_allocs_.find(ptr);
    if (it == host_allocs_.end()) throw std::runtime_error("free_host: pointer was not allocated by alloc_host");
    const size_t alloc_bytes = it->second;
    sync();
    if (copy_cl_) sync_bcs();
    if (queue_) sync_queue();
    ze_check(zeMemFree(context_, ptr), "zeMemFree(host)");
    kernel_dispatch_cache_.clear(); // prevent stale pointer-bit reuse across zeMemAlloc/zeMemFree
    ++dispatch_cache_epoch_;
    host_allocs_.erase(it);
    HostPinBudget::process().release(alloc_bytes);
}

void* L0Runtime::alloc_imported_host(size_t bytes) {
    if (!zex_import_probed_) {
        zex_import_probed_ = true;
        ZexImportExtPtrFn imp = nullptr;
        ZexReleaseExtPtrFn rel = nullptr;
        const ze_result_t ri = zeDriverGetExtensionFunctionAddress(driver_, "zexDriverImportExternalPointer", reinterpret_cast<void**>(&imp));
        const ze_result_t rr = zeDriverGetExtensionFunctionAddress(driver_, "zexDriverReleaseImportedPointer", reinterpret_cast<void**>(&rel));
        if (ri == ZE_RESULT_SUCCESS && rr == ZE_RESULT_SUCCESS && imp != nullptr && rel != nullptr) {
            zex_import_ext_ptr_ = imp;
            zex_release_ext_ptr_ = rel;
        }
    }
    if (!zex_import_ext_ptr_ || !zex_release_ext_ptr_) return nullptr;

    const size_t alloc_bytes = ((bytes == 0 ? 4096u : bytes) + 4095u) & ~size_t(4095u);
    if (!HostPinBudget::process().try_acquire(alloc_bytes, pin_current_available(alloc_bytes))) return nullptr;
    HostPinReservation pin(alloc_bytes);
    imported_host_allocs_.reserve(imported_host_allocs_.size() + 1);
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, 4096, alloc_bytes) != 0 || ptr == nullptr) return nullptr;
    uint8_t* p = static_cast<uint8_t*>(ptr);
    for (size_t off = 0; off < alloc_bytes; off += 4096) p[off] = 0;
    const ze_result_t r = zex_import_ext_ptr_(driver_, ptr, alloc_bytes);
    if (r != ZE_RESULT_SUCCESS) {
        xe_aligned_free(ptr);
        return nullptr;
    }
    try { imported_host_allocs_.push_back({ptr, alloc_bytes}); } catch (...) {
        if (zex_release_ext_ptr_(driver_, ptr) == ZE_RESULT_SUCCESS) xe_aligned_free(ptr);
        throw;
    }
    pin.disarm();
    return ptr;
}

void L0Runtime::free_imported_host(void* ptr, size_t bytes) {
    (void)bytes;
    if (ptr == nullptr) return;
    auto it = std::find_if(imported_host_allocs_.begin(), imported_host_allocs_.end(),
                           [ptr](const auto& ip) { return ip.first == ptr; });
    if (it == imported_host_allocs_.end()) throw std::runtime_error("free_imported_host: pointer was not allocated by alloc_imported_host");
    const size_t alloc_bytes = it->second;
    sync();
    if (copy_cl_) sync_bcs();
    if (queue_) sync_queue();
    ze_check(zex_release_ext_ptr_(driver_, ptr), "zexDriverReleaseImportedPointer");
    kernel_dispatch_cache_.clear(); // prevent stale pointer-bit reuse across imported-host release
    ++dispatch_cache_epoch_;
    imported_host_allocs_.erase(it);
    xe_aligned_free(ptr);
    HostPinBudget::process().release(alloc_bytes);
}

bool L0Runtime::warmup_peer_copy(L0Runtime& peer) {
    if (device_ == nullptr || peer.device_ == nullptr || device_ == peer.device_) return false;
    if (!can_access_peer(*this, peer)) return false;
    void* dst = nullptr;
    void* src = nullptr;
    try {
        dst = alloc_device_peer(64, 64);
        src = peer.alloc_device_peer(64, 64);
        memset_zero(dst, 64);
        peer.memset_zero(src, 64);
        peer.sync();
        d2d(dst, src, 64);
        sync();
        free_device(dst);
        dst = nullptr;
        peer.free_device(src);
        src = nullptr;
        return true;
    } catch (...) {
        if (dst) { try { free_device(dst); } catch (...) {} }
        if (src) { try { peer.free_device(src); } catch (...) {} }
        return false;
    }
}

ze_command_list_handle_t L0Runtime::make_copy_list() {
    uint32_t n = 0;
    if (zeDeviceGetCommandQueueGroupProperties(device_, &n, nullptr) != ZE_RESULT_SUCCESS || n == 0) return nullptr;
    std::vector<ze_command_queue_group_properties_t> qgp(n);
    for (auto& p : qgp) p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    if (zeDeviceGetCommandQueueGroupProperties(device_, &n, qgp.data()) != ZE_RESULT_SUCCESS) return nullptr;
    std::vector<uint32_t> copy_ords;
    for (uint32_t i = 0; i < n; ++i) {
        if ((qgp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
            !(qgp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
            copy_ords.push_back(i);
        }
    }
    if (copy_ords.empty()) return nullptr;
    auto try_create = [&](uint32_t ord, uint32_t idx) -> ze_command_list_handle_t {
        ze_command_queue_desc_t qd{}; qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qd.ordinal = ord; qd.index = idx;
        qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        ze_command_list_handle_t cl = nullptr;
        return zeCommandListCreateImmediate(context_, device_, &qd, &cl) == ZE_RESULT_SUCCESS ? cl : nullptr;
    };
    // Prefer a separate copy-only queue group (Link Copy Engine beside Main Copy Engine on Battlemage),
    // else a second queue in the first copy group, else primary queue 0.
    if (copy_ords.size() >= 2) {
        if (auto cl = try_create(copy_ords[1], 0u)) return cl;
    }
    const uint32_t primary_ord = copy_ords[0];
    if (qgp[primary_ord].numQueues > 1) {
        if (auto cl = try_create(primary_ord, 1u)) return cl;
    }
    return try_create(primary_ord, 0u);
}

bool L0Runtime::create_copy_event_bank(uint32_t count, bool all_devices, ze_event_pool_handle_t& pool_out,
                                       std::vector<ze_event_handle_t>& events_out) {
    pool_out = nullptr;
    events_out.clear();
    if (count == 0) return false;
    ze_event_pool_desc_t pd{}; pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE; pd.count = count;
    const uint32_t n_pool_devices = all_devices ? 0u : 1u;
    ze_device_handle_t* pool_devices = all_devices ? nullptr : &device_;
    ze_event_pool_handle_t pool = nullptr;
    if (zeEventPoolCreate(context_, &pd, n_pool_devices, pool_devices, &pool) != ZE_RESULT_SUCCESS) return false;
    std::vector<ze_event_handle_t> evs;
    evs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        ze_event_desc_t ed{}; ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        ed.index = i;
        ed.signal = ed.wait = all_devices ? (ZE_EVENT_SCOPE_FLAG_HOST | ZE_EVENT_SCOPE_FLAG_DEVICE) : ZE_EVENT_SCOPE_FLAG_HOST;
        ze_event_handle_t ev = nullptr;
        if (zeEventCreate(pool, &ed, &ev) != ZE_RESULT_SUCCESS) {
            for (auto e : evs) zeEventDestroy(e);
            zeEventPoolDestroy(pool);
            return false;
        }
        evs.push_back(ev);
    }
    pool_out = pool;
    events_out = std::move(evs);
    return true;
}

bool L0Runtime::init_copy_gpu_events(uint32_t n_events) {
    if (n_events == 0) throw std::runtime_error("init_copy_gpu_events needs at least one event");
    if (n_events <= copy_gpu_events_.size()) return true;
    const size_t prev_n = copy_gpu_events_.size();
    const uint32_t extra = n_events - static_cast<uint32_t>(prev_n);
    EventPoolHandle bank = create_event_pool(extra, EventScope::DeviceOnly);
    try {
        copy_gpu_events_.reserve(prev_n + bank.events.size());
        copy_gpu_pools_.reserve(copy_gpu_pools_.size() + 1);
        if (bank.scope == EventScope::DeviceOnly) {
            device_only_events_.add_range(bank.events.begin(), bank.events.end());
        }
        copy_gpu_events_.insert(copy_gpu_events_.end(), bank.events.begin(), bank.events.end());
        copy_gpu_pools_.push_back(std::move(bank));
    } catch (...) {
        copy_gpu_events_.resize(prev_n);
        device_only_events_.clear();
        for (const auto& p : copy_gpu_pools_) {
            if (p.scope == EventScope::DeviceOnly) {
                device_only_events_.add_range(p.events.begin(), p.events.end());
            }
        }
        destroy_event_pool(bank);
        throw;
    }
    return true;
}

void L0Runtime::init_imm_append_ext() {
    imm_append_fn_ = nullptr;
    imm_append_caps_ = {};
    recorded_on_imm_ = false;
    if (driver_ == nullptr || cmdlist_ == nullptr) return;
#ifdef ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_NAME
    const char* ext_name = ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_NAME;
#else
    const char* ext_name = "ZE_experimental_immediate_command_list_append";
#endif
    uint32_t n_ext = 0;
    if (zeDriverGetExtensionProperties(driver_, &n_ext, nullptr) == ZE_RESULT_SUCCESS && n_ext > 0) {
        std::vector<ze_driver_extension_properties_t> props(n_ext);
        if (zeDriverGetExtensionProperties(driver_, &n_ext, props.data()) == ZE_RESULT_SUCCESS) {
            for (uint32_t i = 0; i < n_ext && i < props.size(); ++i) {
                if (std::strncmp(props[i].name, ext_name, ZE_MAX_EXTENSION_NAME) == 0) {
                    imm_append_caps_.ext_advertised = true;
                    break;
                }
            }
        }
    }
    // Routing needs both the advertisement and the entry point; never ask a driver for a symbol it did not list.
    void* fn = nullptr;
    if (imm_append_caps_.ext_advertised &&
        zeDriverGetExtensionFunctionAddress(driver_, "zeCommandListImmediateAppendCommandListsExp", &fn) ==
            ZE_RESULT_SUCCESS &&
        fn != nullptr) {
        imm_append_fn_ = reinterpret_cast<ImmAppendCommandListsFn>(fn);
        imm_append_caps_.fn_resolved = true;
    }
    // Opt-in until every engine has a live AB/BA receipt; without the extension this stays the replay queue.
    recorded_on_imm_ = core::imm_append_route_enabled(imm_append_caps_, env_flag_on("XE_L0_IMM_APPEND"));
}

uint64_t L0Runtime::append_recorded_to_imm(const ze_command_list_handle_t* cls, uint32_t count) {
    if (!cls || count == 0u) return submit_seq_;
    if (recorded_on_imm_ || !imm_append_available()) return submit_recorded_batch(cls, count);
    const HostScope prof(HostPhase::Submit);
    // Replay-queue work is not ordered with the immediate list: retire it before joining the stream.
    if (submit_seq_ > synced_seq_) sync_queue();
    ze_check(imm_append_fn_(cmdlist_, count, const_cast<ze_command_list_handle_t*>(cls), nullptr, 0, nullptr),
             "zeCommandListImmediateAppendCommandListsExp");
    // A one-off append is part of the immediate stream: the next sync() retires it, no queue sequence used.
    return submit_seq_;
}

void L0Runtime::sync_imm_routed() {
    const HostScope prof(HostPhase::Sync);
    ++rt_syncs_;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_queue();
    ze_check(host_wait([this](uint64_t ns) { return zeCommandListHostSynchronize(cmdlist_, ns); }),
             "zeCommandListHostSynchronize(imm-append)");
    synced_seq_ = submit_seq_;
}

bool L0Runtime::init_copy_engine(uint32_t n_events, bool all_devices) {
    if (n_events == 0) throw std::runtime_error("init_copy_engine needs at least one event");
    if (copy_cl_ != nullptr) {
        if (all_devices && !copy_pool_all_devices_) return false;
        if (n_events <= copy_events_.size()) return true;
        // Grow copy_events_ via an overflow pool instead of failing when multiple subsystems share BCS.
        const uint32_t extra = n_events - static_cast<uint32_t>(copy_events_.size());
        ze_event_pool_handle_t ep = nullptr;
        std::vector<ze_event_handle_t> more;
        if (!create_copy_event_bank(extra, copy_pool_all_devices_, ep, more)) return false;
        try {
            extra_copy_pools_.push_back(ep);
            copy_events_.insert(copy_events_.end(), more.begin(), more.end());
        } catch (...) {
            if (!extra_copy_pools_.empty() && extra_copy_pools_.back() == ep) extra_copy_pools_.pop_back();
            for (auto e : more) zeEventDestroy(e);
            zeEventPoolDestroy(ep);
            throw;
        }
        return true;
    }
    if (copy_probed_) return false;
    copy_probed_ = true;
    uint32_t qg_cnt = 0;
    if (zeDeviceGetCommandQueueGroupProperties(device_, &qg_cnt, nullptr) != ZE_RESULT_SUCCESS || qg_cnt == 0) return false;
    std::vector<ze_command_queue_group_properties_t> qgp(qg_cnt);
    for (auto& p : qgp) p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    if (zeDeviceGetCommandQueueGroupProperties(device_, &qg_cnt, qgp.data()) != ZE_RESULT_SUCCESS) return false;
    std::vector<uint32_t> copy_ords;
    for (uint32_t i = 0; i < qg_cnt; ++i) {
        const auto f = qgp[i].flags;
        if ((f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) && !(f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
            copy_ords.push_back(i);
        }
    }
    if (copy_ords.empty()) return false;
    const uint32_t copy_ord = copy_ords[0];
    ze_command_queue_desc_t qd{}; qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    qd.ordinal = copy_ord; qd.index = 0;
    qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    ze_command_list_handle_t cl = nullptr;
    if (zeCommandListCreateImmediate(context_, device_, &qd, &cl) != ZE_RESULT_SUCCESS) return false;
    ze_event_pool_handle_t pool = nullptr;
    std::vector<ze_event_handle_t> evs;
    if (!create_copy_event_bank(n_events, all_devices, pool, evs)) { zeCommandListDestroy(cl); return false; }
    copy_cl_ = cl; copy_ord_ = copy_ord; copy_idx_ = 0; copy_pool_ = pool; copy_events_ = std::move(evs); copy_pool_all_devices_ = all_devices;
    if (!env_flag_on("XE_L0_SINGLE_BCS")) {
        auto try_bind_bcs1 = [&](uint32_t ord2, uint32_t idx2) -> bool {
            ze_command_queue_desc_t qd2 = qd;
            qd2.ordinal = ord2;
            qd2.index = idx2;
            ze_command_list_handle_t cl2 = nullptr;
            if (zeCommandListCreateImmediate(context_, device_, &qd2, &cl2) != ZE_RESULT_SUCCESS) return false;
            copy_cl2_ = cl2;
            copy_ord2_ = ord2;
            copy_idx2_ = idx2;
            return true;
        };
        // Prefer a separate copy-only queue group first (Battlemage exposes Main Copy Engine in one group
        // with numQueues=1 and Link Copy Engines in a second copy-only group), then fall back to index 1.
        bool bound_dual = false;
        for (size_t gi = 1; gi < copy_ords.size() && !bound_dual; ++gi) {
            bound_dual = try_bind_bcs1(copy_ords[gi], 0u);
        }
        if (!bound_dual && qgp[(size_t)copy_ord].numQueues >= 2) {
            (void)try_bind_bcs1(copy_ord, 1u);
        }
    }
    ze_command_queue_desc_t rqd{}; rqd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    rqd.ordinal = copy_ord_; rqd.index = copy_idx_;
    rqd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    rqd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    rqd.flags = 0;
    ze_command_queue_handle_t cq = nullptr;
    if (zeCommandQueueCreate(context_, device_, &rqd, &cq) == ZE_RESULT_SUCCESS) {
        copy_queue_ = cq;
        if (use_queue_fences_) {
            bool cf_ok = true;
            for (size_t i = 0; i < kQueueFences; ++i) {
                ze_fence_desc_t fd{};
                fd.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
                fd.flags = ZE_FENCE_FLAG_SIGNALED;
                if (zeFenceCreate(copy_queue_, &fd, &copy_queue_fences_[i]) != ZE_RESULT_SUCCESS) {
                    cf_ok = false;
                    break;
                }
            }
            if (!cf_ok) {
                for (auto& f : copy_queue_fences_) {
                    if (f) { (void)zeFenceDestroy(f); f = nullptr; }
                }
                use_copy_queue_fences_ = false;
            } else {
                use_copy_queue_fences_ = true;
            }
        }
    }
    if (copy_cl2_ != nullptr && copy_ord2_ != UINT32_MAX) {
        ze_command_queue_desc_t rqd2 = rqd;
        rqd2.ordinal = copy_ord2_;
        rqd2.index = copy_idx2_;
        ze_command_queue_handle_t cq2 = nullptr;
        if (zeCommandQueueCreate(context_, device_, &rqd2, &cq2) == ZE_RESULT_SUCCESS) {
            copy_queue2_ = cq2;
        }
    }
    return true;
}

L0Runtime::BcsLane L0Runtime::select_bcs_lane(bool is_h2d, bool dual_requested) const noexcept {
    if (!copy_cl_) return BcsLane::ComputeFallback;
    if (dual_requested && copy_cl2_ != nullptr) {
        return is_h2d ? BcsLane::Bcs0 : BcsLane::Bcs1;
    }
    return BcsLane::Bcs0;
}

ze_command_list_handle_t L0Runtime::resolve_bcs_list(BcsLane lane, bool is_h2d) const noexcept {
    if (lane == BcsLane::Auto) lane = select_bcs_lane(is_h2d, true);
    switch (lane) {
        case BcsLane::Bcs1:
            return copy_cl2_ ? copy_cl2_ : (copy_cl_ ? copy_cl_ : active_cl_);
        case BcsLane::Bcs0:
            return copy_cl_ ? copy_cl_ : active_cl_;
        case BcsLane::ComputeFallback:
        case BcsLane::Auto:
        default:
            return active_cl_;
    }
}

void L0Runtime::copy_bcs_routed(BcsLane lane, bool is_h2d, void* dst, const void* src, size_t bytes,
                                ze_event_handle_t signal, uint32_t wait_count, ze_event_handle_t* waits) {
    if (bytes == 0) {
        if (signal != nullptr) throw std::runtime_error("copy_bcs_routed of zero bytes cannot signal its event");
        return;
    }
    ze_command_list_handle_t cl = resolve_bcs_list(lane, is_h2d);
    if (cl == active_cl_) drain_before_imm_append();
    if (is_h2d) {
        rt_h2d_bytes_ += bytes;
        if (host_profile_enabled_) [[unlikely]] HostProfile::note_h2d(bytes);
    } else {
        rt_d2h_bytes_ += bytes;
        if (host_profile_enabled_) [[unlikely]] HostProfile::note_d2h(bytes);
    }
    ze_check(zeCommandListAppendMemoryCopy(cl, dst, src, bytes, signal, wait_count, waits), "copy_bcs_routed");
}

void L0Runtime::bcs_wait_lane(BcsLane lane, ze_event_handle_t ev) {
    ze_command_list_handle_t cl = resolve_bcs_list(lane, true);
    if (cl == active_cl_) drain_before_imm_append();
    ze_check(zeCommandListAppendWaitOnEvents(cl, 1, &ev), "bcs_wait_lane");
}

void L0Runtime::bcs_barrier_signal(BcsLane lane, ze_event_handle_t ev) {
    ze_command_list_handle_t cl = resolve_bcs_list(lane, true);
    if (cl == active_cl_) drain_before_imm_append();
    ++rt_barriers_;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_barrier();
    ze_check(zeCommandListAppendBarrier(cl, ev, 0, nullptr), "bcs_barrier_signal");
}

L0Runtime::EventPoolHandle L0Runtime::create_event_pool(uint32_t count, EventScope scope) {
    if (count == 0) throw std::runtime_error("create_event_pool needs count > 0");
    EventScope eff = scope;
    if (eff == EventScope::DeviceOnly && force_host_visible_events_) {
        eff = EventScope::HostVisible;
    }
    ze_event_pool_desc_t pd{};
    pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    pd.count = count;
    pd.flags = (eff == EventScope::DeviceOnly) ? 0u : static_cast<uint32_t>(ZE_EVENT_POOL_FLAG_HOST_VISIBLE);
    const uint32_t n_devs = (eff == EventScope::CrossDevice) ? 0u : 1u;
    ze_device_handle_t* devs = (eff == EventScope::CrossDevice) ? nullptr : &device_;
    EventPoolHandle out{};
    out.scope = eff;
    ze_check(zeEventPoolCreate(context_, &pd, n_devs, devs, &out.pool), "zeEventPoolCreate(scoped)");
    out.events.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        ze_event_desc_t ed{};
        ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        ed.index = i;
        if (eff == EventScope::DeviceOnly) {
            ed.signal = ZE_EVENT_SCOPE_FLAG_DEVICE;
            ed.wait = ZE_EVENT_SCOPE_FLAG_DEVICE;
        } else if (eff == EventScope::HostVisible) {
            ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
            ed.wait = ZE_EVENT_SCOPE_FLAG_DEVICE | ZE_EVENT_SCOPE_FLAG_HOST;
        } else {
            ed.signal = ZE_EVENT_SCOPE_FLAG_HOST | ZE_EVENT_SCOPE_FLAG_DEVICE;
            ed.wait = ZE_EVENT_SCOPE_FLAG_HOST | ZE_EVENT_SCOPE_FLAG_DEVICE;
        }
        ze_event_handle_t ev = nullptr;
        const ze_result_t r = zeEventCreate(out.pool, &ed, &ev);
        if (r != ZE_RESULT_SUCCESS) {
            destroy_event_pool(out);
            ze_check(r, "zeEventCreate(scoped)");
        }
        out.events.push_back(ev);
    }
    return out;
}

void L0Runtime::destroy_event_pool(EventPoolHandle& handle) noexcept {
    for (auto ev : handle.events) {
        if (ev) (void)zeEventDestroy(ev);
    }
    handle.events.clear();
    if (handle.pool) (void)zeEventPoolDestroy(handle.pool);
    handle.pool = nullptr;
}

void L0Runtime::event_reset_on(ze_command_list_handle_t cl, ze_event_handle_t ev) {
    if (cl == active_cl_) drain_before_imm_append();
    ze_check(zeCommandListAppendEventReset(cl, ev), "zeCommandListAppendEventReset");
}

void L0Runtime::ccs_reset_event(ze_event_handle_t ev) {
    drain_before_imm_append();
    ze_check(zeCommandListAppendEventReset(active_cl_, ev), "ccs_reset_event");
}

void L0Runtime::bcs_reset_event(ze_event_handle_t ev, BcsLane lane) {
    ze_command_list_handle_t cl = resolve_bcs_list(lane, true);
    if (cl == active_cl_) drain_before_imm_append();
    ze_check(zeCommandListAppendEventReset(cl, ev), "bcs_reset_event");
}

void L0Runtime::ccs_signal_event(ze_event_handle_t ev) {
    drain_before_imm_append();
    ze_check(zeCommandListAppendSignalEvent(active_cl_, ev), "ccs_signal_event");
}

ze_command_list_handle_t L0Runtime::begin_record_bcs() {
    if (!has_bcs_replay()) throw std::runtime_error("begin_record_bcs without BCS replay queue");
    ze_command_list_desc_t desc{}; desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    desc.commandQueueGroupOrdinal = copy_ord_;
    desc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(context_, device_, &desc, &cl), "zeCommandListCreate(bcs_record)");
    ++records_;
    HostProfile::note_record();
    recorded_bcs_cls_.push_back(cl);
    return cl;
}

void L0Runtime::append_bcs_copy(ze_command_list_handle_t cl, void* dst, const void* src, size_t bytes,
                                ze_event_handle_t signal, uint32_t wait_count, ze_event_handle_t* waits) {
    if (bytes == 0) throw std::runtime_error("append_bcs_copy of zero bytes cannot signal its event");
    ze_check(zeCommandListAppendMemoryCopy(cl, dst, src, bytes, signal, wait_count, waits), "append_bcs_copy");
}

void L0Runtime::end_record_bcs(ze_command_list_handle_t cl) {
    ze_check(zeCommandListClose(cl), "zeCommandListClose(bcs)");
}

void L0Runtime::submit_recorded_bcs(ze_command_list_handle_t cl) {
    const HostScope prof(HostPhase::Submit);
    ze_fence_handle_t fence = nullptr;
    size_t slot = 0;
    if (use_copy_queue_fences_) {
        slot = static_cast<size_t>(copy_submit_seq_ % kQueueFences);
        const uint64_t prev_seq = copy_fence_seq_[slot];
        if (prev_seq > copy_synced_seq_ && copy_queue_fences_[slot] != nullptr) {
            wait_bcs_submission(prev_seq);
        }
        fence = copy_queue_fences_[slot];
        if (fence != nullptr) {
            ze_check(zeFenceReset(fence), "zeFenceReset(bcs)");
        }
    }
    ze_check(zeCommandQueueExecuteCommandLists(copy_queue_, 1, &cl, fence), "zeCommandQueueExecuteCommandLists(bcs)");
    ++copy_submit_seq_;
    if (fence != nullptr) {
        copy_fence_seq_[slot] = copy_submit_seq_;
    }
    bcs_replay_submitted_ = true;
}

void L0Runtime::destroy_recorded_bcs(ze_command_list_handle_t cl) {
    if (!cl) return;
    ze_check(zeCommandListDestroy(cl), "zeCommandListDestroy(bcs_recorded)");
    for (auto it = recorded_bcs_cls_.begin(); it != recorded_bcs_cls_.end(); ++it) {
        if (*it == cl) { recorded_bcs_cls_.erase(it); break; }
    }
}

void L0Runtime::require_host_visible(ze_event_handle_t ev, const char* op) const {
    if (is_device_only_event(ev)) [[unlikely]] {
        throw std::logic_error(std::string(op) + ": event belongs to the device-only copy bank (GPU-side waits only)");
    }
}

void L0Runtime::event_host_reset(ze_event_handle_t ev) {
    require_host_visible(ev, "event_host_reset");
    ze_check(zeEventHostReset(ev), "zeEventHostReset");
}

void L0Runtime::event_host_sync(ze_event_handle_t ev) {
    require_host_visible(ev, "event_host_sync");
    const HostScope prof(HostPhase::Sync);
    ++rt_syncs_;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_event();
    ze_check(host_wait([ev] { return zeEventQueryStatus(ev); },
                       [ev](uint64_t ns) { return zeEventHostSynchronize(ev, ns); }),
             "zeEventHostSynchronize");
}

void L0Runtime::event_host_sync_spin(ze_event_handle_t ev, uint32_t spin_us) {
    require_host_visible(ev, "event_host_sync_spin");
    const HostScope prof(HostPhase::Sync);
    ++rt_syncs_;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_event();
    if (!spin_sync_ || spin_us == 0) {
        if (host_profile_enabled_) [[unlikely]] HostProfile::note_wait_outcome(true);
        ze_check(zeEventHostSynchronize(ev, UINT64_MAX), "zeEventHostSynchronize");
        return;
    }
    const ze_result_t r0 = zeEventQueryStatus(ev);
    if (r0 != ZE_RESULT_NOT_READY) {
        if (host_profile_enabled_) [[unlikely]] HostProfile::note_wait_outcome(false);
        ze_check(r0, "zeEventHostSynchronize");
        return;
    }
    using std::chrono::microseconds;
    const uint32_t yield_us = std::max(spin_us, yield_limit_us_);
    bool blocked = false;
    const ze_result_t r = spin_then_block_batched_status(
        ZE_RESULT_NOT_READY, microseconds(spin_us), microseconds(yield_us),
        [ev] { return zeEventQueryStatus(ev); },
        [ev] { return zeEventHostSynchronize(ev, UINT64_MAX); },
        &blocked);
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_wait_outcome(blocked);
    ze_check(r, "zeEventHostSynchronize");
}

void L0Runtime::copy_bcs(void* dst, const void* src, size_t bytes, ze_event_handle_t signal,
                         uint32_t wait_count, ze_event_handle_t* waits) {
    if (bytes == 0) throw std::runtime_error("copy_bcs of zero bytes cannot signal its event");
    if (!copy_cl_) throw std::runtime_error("copy_bcs without a copy engine (call init_copy_engine first)");
    ze_check(zeCommandListAppendMemoryCopy(copy_cl_, dst, src, bytes, signal, wait_count, waits), "copy_bcs");
}

void L0Runtime::h2d_bcs(void* dst_dev, const void* src_host, size_t bytes, ze_event_handle_t signal_or_null) {
    if (bytes == 0) throw std::runtime_error("h2d_bcs of zero bytes cannot signal its event");
    if (!copy_cl_) throw std::runtime_error("h2d_bcs without a copy engine (call init_copy_engine first)");
    rt_h2d_bytes_ += bytes;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_h2d(bytes);
    ze_check(zeCommandListAppendMemoryCopy(copy_cl_, dst_dev, src_host, bytes, signal_or_null, 0, nullptr), "h2d_bcs");
}

void L0Runtime::d2h_bcs(void* dst_host, const void* src_dev, size_t bytes, ze_event_handle_t signal_or_null) {
    if (bytes == 0) return;
    if (!copy_cl_) throw std::runtime_error("d2h_bcs without a copy engine (call init_copy_engine first)");
    rt_d2h_bytes_ += bytes;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_d2h(bytes);
    ze_check(zeCommandListAppendMemoryCopy(copy_cl_, dst_host, src_dev, bytes, signal_or_null, 0, nullptr), "d2h_bcs");
}

void L0Runtime::h2d_bcs2(void* dst_dev, const void* src_host, size_t bytes, ze_event_handle_t signal_or_null,
                         uint32_t wait_count, ze_event_handle_t* waits) {
    if (bytes == 0) {
        if (signal_or_null != nullptr) throw std::runtime_error("h2d_bcs2 of zero bytes cannot signal its event");
        return;
    }
    ze_command_list_handle_t cl = copy_cl2_ ? copy_cl2_ : copy_cl_;
    if (!cl) throw std::runtime_error("h2d_bcs2 without a copy engine (call init_copy_engine first)");
    rt_h2d_bytes_ += bytes;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_h2d(bytes);
    ze_check(zeCommandListAppendMemoryCopy(cl, dst_dev, src_host, bytes, signal_or_null, wait_count, waits), "h2d_bcs2");
}

void L0Runtime::d2h_bcs2(void* dst_host, const void* src_dev, size_t bytes, ze_event_handle_t signal_or_null,
                         uint32_t wait_count, ze_event_handle_t* waits) {
    if (bytes == 0) {
        if (signal_or_null != nullptr) throw std::runtime_error("d2h_bcs2 of zero bytes cannot signal its event");
        return;
    }
    ze_command_list_handle_t cl = copy_cl2_ ? copy_cl2_ : copy_cl_;
    if (!cl) throw std::runtime_error("d2h_bcs2 without a copy engine (call init_copy_engine first)");
    rt_d2h_bytes_ += bytes;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_d2h(bytes);
    ze_check(zeCommandListAppendMemoryCopy(cl, dst_host, src_dev, bytes, signal_or_null, wait_count, waits), "d2h_bcs2");
}

void L0Runtime::bcs2_wait(ze_event_handle_t ev) {
    ze_command_list_handle_t cl = copy_cl2_ ? copy_cl2_ : copy_cl_;
    if (!cl) throw std::runtime_error("bcs2_wait without a copy engine (call init_copy_engine first)");
    ze_check(zeCommandListAppendWaitOnEvents(cl, 1, &ev), "bcs2_wait");
}

bool L0Runtime::create_host_event_pair(ze_event_pool_handle_t& pool, ze_event_handle_t& ev0, ze_event_handle_t& ev1) {
    pool = nullptr; ev0 = nullptr; ev1 = nullptr;
    ze_event_pool_desc_t epd{}; epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    epd.count = 2;
    if (zeEventPoolCreate(context_, &epd, 1, &device_, &pool) != ZE_RESULT_SUCCESS) return false;
    ze_event_desc_t ed{}; ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
    ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
    ed.wait   = ZE_EVENT_SCOPE_FLAG_DEVICE | ZE_EVENT_SCOPE_FLAG_HOST;
    ed.index = 0;
    if (zeEventCreate(pool, &ed, &ev0) != ZE_RESULT_SUCCESS) { zeEventPoolDestroy(pool); pool = nullptr; return false; }
    ed.index = 1;
    if (zeEventCreate(pool, &ed, &ev1) != ZE_RESULT_SUCCESS) { zeEventDestroy(ev0); zeEventPoolDestroy(pool); pool = nullptr; ev0 = nullptr; return false; }
    return true;
}

void L0Runtime::destroy_host_event_pair(ze_event_pool_handle_t& pool, ze_event_handle_t& ev0, ze_event_handle_t& ev1) noexcept {
    if (ev0) zeEventDestroy(ev0);
    if (ev1) zeEventDestroy(ev1);
    if (pool) zeEventPoolDestroy(pool);
    pool = nullptr; ev0 = nullptr; ev1 = nullptr;
}

void L0Runtime::bcs_wait(ze_event_handle_t ev) {
    if (!copy_cl_) throw std::runtime_error("bcs_wait without a copy engine (call init_copy_engine first)");
    ze_check(zeCommandListAppendWaitOnEvents(copy_cl_, 1, &ev), "bcs_wait");
}

void L0Runtime::ccs_wait(ze_event_handle_t ev) {
    drain_before_imm_append();
    ze_check(zeCommandListAppendWaitOnEvents(active_cl_, 1, &ev), "ccs_wait");
}

void L0Runtime::ccs_wait_many(const ze_event_handle_t* evs, uint32_t count) {
    if (count == 0u) return;
    drain_before_imm_append();
    ze_check(zeCommandListAppendWaitOnEvents(active_cl_, count, const_cast<ze_event_handle_t*>(evs)), "ccs_wait_many");
}

void L0Runtime::ccs_barrier_signal(ze_event_handle_t ev) {
    drain_before_imm_append();
    ++rt_barriers_;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_barrier();
    // Both immediate (cmdlist_) and recorded (begin_record()) CCS command lists are created with
    // ZE_COMMAND_LIST_FLAG_IN_ORDER, so AppendSignalEvent strictly orders after prior CCS work and
    // honors ev's signal coherency scope without the redundant full-pipeline AppendBarrier stall.
    if (ccs_signal_barrier_) [[unlikely]] {
        ze_check(zeCommandListAppendBarrier(active_cl_, ev, 0, nullptr), "ccs_barrier_signal");
        return;
    }
    ze_check(zeCommandListAppendSignalEvent(active_cl_, ev), "ccs_barrier_signal");
}

void L0Runtime::wait_bcs_submission(uint64_t seq) {
    if (seq <= copy_synced_seq_) return;
    if (use_copy_queue_fences_ && seq <= copy_submit_seq_) {
        const size_t slot = static_cast<size_t>((seq - 1u) % kQueueFences);
        ze_fence_handle_t fence = copy_queue_fences_[slot];
        if (fence != nullptr && copy_fence_seq_[slot] == seq) {
            const HostScope prof(HostPhase::Sync);
            ++rt_syncs_;
            if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_bcs0();
            ze_check(host_wait([fence]() { return zeFenceQueryStatus(fence); },
                               [fence](uint64_t ns) { return zeFenceHostSynchronize(fence, ns); }),
                     "zeFenceHostSynchronize(bcs)");
            if (seq > copy_synced_seq_) copy_synced_seq_ = seq;
            if (copy_synced_seq_ >= copy_submit_seq_) bcs_replay_submitted_ = false;
            return;
        }
    }
    if (copy_queue_) {
        bcs_replay_submitted_ = true;
        sync_bcs();
    }
}

void L0Runtime::sync_bcs() {
    const HostScope prof(HostPhase::Sync);
    if (copy_cl_) {
        ++rt_syncs_;
        if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_bcs0();
        ze_check(host_wait([this](uint64_t ns) { return zeCommandListHostSynchronize(copy_cl_, ns); }), "sync_bcs");
    }
    if (copy_cl2_) {
        ++rt_syncs_;
        if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_bcs1();
        ze_check(host_wait([this](uint64_t ns) { return zeCommandListHostSynchronize(copy_cl2_, ns); }), "sync_bcs2");
    }
    if (copy_queue_ && bcs_replay_submitted_) {
        const uint64_t seq = copy_submit_seq_;
        if (use_copy_queue_fences_ && seq > copy_synced_seq_) {
            const size_t slot = static_cast<size_t>((seq - 1u) % kQueueFences);
            ze_fence_handle_t fence = copy_queue_fences_[slot];
            if (fence != nullptr && copy_fence_seq_[slot] == seq) {
                ++rt_syncs_;
                if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_bcs0();
                ze_check(host_wait([fence]() { return zeFenceQueryStatus(fence); },
                                   [fence](uint64_t ns) { return zeFenceHostSynchronize(fence, ns); }),
                         "sync_bcs(fence)");
                copy_synced_seq_ = seq;
                bcs_replay_submitted_ = false;
                return;
            }
        }
        ++rt_syncs_;
        if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_bcs0();
        ze_check(host_wait([this](uint64_t ns) { return zeCommandQueueSynchronize(copy_queue_, ns); }), "sync_bcs(queue)");
        copy_synced_seq_ = seq;
        bcs_replay_submitted_ = false;
    }
}

void L0Runtime::h2d(void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    rt_h2d_bytes_ += bytes;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_h2d(bytes);
    ze_check(zeCommandListAppendMemoryCopy(active_cl_, dst_dev, src_host, bytes, nullptr, 0, nullptr), "h2d");
}

void L0Runtime::d2h(void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    rt_d2h_bytes_ += bytes;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_d2h(bytes);
    ze_check(zeCommandListAppendMemoryCopy(active_cl_, dst_host, src_dev, bytes, nullptr, 0, nullptr), "d2h");
}

void L0Runtime::d2d(void* dst_dev, const void* src_dev, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_d2d(bytes);
    ze_check(zeCommandListAppendMemoryCopy(active_cl_, dst_dev, src_dev, bytes, nullptr, 0, nullptr), "d2d");
}

void L0Runtime::d2d_2d(void* dst_dev, size_t dst_pitch_bytes, size_t dst_col_bytes,
                       const void* src_dev, size_t src_pitch_bytes,
                       size_t width_bytes, size_t height_rows) {
    if (width_bytes == 0 || height_rows == 0) return;
    drain_before_imm_append();
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_d2d(width_bytes * height_rows);
    const ze_copy_region_t dst_reg{
        static_cast<uint32_t>(dst_col_bytes), 0u, 0u,
        static_cast<uint32_t>(width_bytes), static_cast<uint32_t>(height_rows), 0u
    };
    const ze_copy_region_t src_reg{
        0u, 0u, 0u,
        static_cast<uint32_t>(width_bytes), static_cast<uint32_t>(height_rows), 0u
    };
    ze_check(zeCommandListAppendMemoryCopyRegion(
        active_cl_, dst_dev, &dst_reg,
        static_cast<uint32_t>(dst_pitch_bytes), 0u,
        src_dev, &src_reg,
        static_cast<uint32_t>(src_pitch_bytes), 0u,
        nullptr, 0, nullptr), "d2d_2d");
}

void L0Runtime::memset_zero(void* dst_dev, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    uint8_t zero = 0;
    ze_check(zeCommandListAppendMemoryFill(active_cl_, dst_dev, &zero, 1, bytes, nullptr, 0, nullptr), "memset_zero");
}

void L0Runtime::barrier() {
    drain_before_imm_append();
    ++rt_barriers_;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_barrier();
    ze_check(zeCommandListAppendBarrier(active_cl_, nullptr, 0, nullptr), "barrier");
}

template <class Poll, class Wait> ze_result_t L0Runtime::host_wait(Poll&& poll, Wait&& wait) {
    if (!spin_sync_ || yield_limit_us_ == 0) {
        if (host_profile_enabled_) [[unlikely]] HostProfile::note_wait_outcome(true);
        return wait(UINT64_MAX);
    }
    // Zero-clock fast path when the GPU work / fence / idle BCS list is already complete
    // (common on rank-1 sync after rank-0 and post-CCS sync_bcs()).
    const ze_result_t r0 = poll();
    if (r0 != ZE_RESULT_NOT_READY) {
        if (host_profile_enabled_) [[unlikely]] HostProfile::note_wait_outcome(false);
        return r0;
    }
    using std::chrono::microseconds;
    const uint32_t spin_us = std::min(spin_us_, yield_limit_us_);
    bool blocked = false;
    const ze_result_t r = spin_then_block_batched_status(
        ZE_RESULT_NOT_READY, microseconds(spin_us), microseconds(yield_limit_us_),
        std::forward<Poll>(poll), [&] { return wait(UINT64_MAX); }, &blocked);
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_wait_outcome(blocked);
    return r;
}

template <class Wait> ze_result_t L0Runtime::host_wait(Wait&& wait) {
    return host_wait([&] { return wait(0); }, wait);
}

void L0Runtime::sync() {
    const HostScope prof(HostPhase::Sync);
    ++rt_syncs_;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_ccs();
    ze_check(host_wait([this](uint64_t ns) { return zeCommandListHostSynchronize(cmdlist_, ns); }), "sync");
    if (recorded_on_imm_) synced_seq_ = submit_seq_;
}

ze_command_list_handle_t L0Runtime::begin_record() {
    record_phase_.emplace(HostPhase::Record);
    ze_command_list_desc_t desc{}; desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    desc.commandQueueGroupOrdinal = compute_ord_;
    desc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(context_, device_, &desc, &cl), "zeCommandListCreate(record)");
    ++records_;
    HostProfile::note_record();
    recorded_cls_.push_back(cl);
    active_cl_ = cl;
    return cl;
}

void L0Runtime::abort_record(ze_command_list_handle_t cl) noexcept {
    active_cl_ = cmdlist_;
    record_phase_.reset();
    if (!cl) return;
    (void)zeCommandListDestroy(cl);
    for (auto it = recorded_cls_.begin(); it != recorded_cls_.end(); ++it) {
        if (*it == cl) { recorded_cls_.erase(it); break; }
    }
}

void L0Runtime::end_record(ze_command_list_handle_t cl) {
    ze_check(zeCommandListClose(cl), "zeCommandListClose");
    active_cl_ = cmdlist_;
    record_phase_.reset();
}

uint64_t L0Runtime::submit_recorded_batch(const ze_command_list_handle_t* cls, uint32_t count) {
    if (!cls || count == 0u) return submit_seq_;
    const HostScope prof(HostPhase::Submit);
    if (recorded_on_imm_) {
        // One ordered stream: the graph runs after everything already on the immediate list.
        ze_check(imm_append_fn_(cmdlist_, count, const_cast<ze_command_list_handle_t*>(cls), nullptr, 0, nullptr),
                 "zeCommandListImmediateAppendCommandListsExp");
        return ++submit_seq_;
    }
    ze_fence_handle_t fence = nullptr;
    size_t slot = 0;
    if (use_queue_fences_) {
        slot = static_cast<size_t>(submit_seq_ % kQueueFences);
        // If this ring slot is still bound to an unsynced earlier submission, retire that fence first
        // before resetting it so we never reset a live in-flight fence.
        const uint64_t prev_seq = fence_seq_[slot];
        if (prev_seq > synced_seq_ && queue_fences_[slot] != nullptr) {
            wait_submission(prev_seq);
        }
        fence = queue_fences_[slot];
        if (fence != nullptr) {
            ze_check(zeFenceReset(fence), "zeFenceReset");
        }
    }
    ze_check(zeCommandQueueExecuteCommandLists(
                 queue_, count, const_cast<ze_command_list_handle_t*>(cls), fence),
             "zeCommandQueueExecuteCommandLists");
    ++submit_seq_;
    if (fence != nullptr) {
        fence_seq_[slot] = submit_seq_;
    }
    return submit_seq_;
}

void L0Runtime::submit_recorded(ze_command_list_handle_t cl) {
    (void)submit_recorded_batch(&cl, 1u);
}

void L0Runtime::wait_submission(uint64_t seq) {
    if (seq <= synced_seq_) return;
    if (recorded_on_imm_) { sync_imm_routed(); return; }
    if (use_queue_fences_ && seq <= submit_seq_) {
        const size_t slot = static_cast<size_t>((seq - 1u) % kQueueFences);
        ze_fence_handle_t fence = queue_fences_[slot];
        if (fence != nullptr && fence_seq_[slot] == seq) {
            const HostScope prof(HostPhase::Sync);
            ++rt_syncs_;
            if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_queue();
            ze_check(host_wait([fence]() { return zeFenceQueryStatus(fence); },
                               [fence](uint64_t ns) { return zeFenceHostSynchronize(fence, ns); }),
                     "zeFenceHostSynchronize");
            if (seq > synced_seq_) synced_seq_ = seq;
            return;
        }
    }
    sync_queue();
}

void L0Runtime::sync_queue() {
    const uint64_t seq = submit_seq_;
    if (synced_seq_ >= seq) return;
    if (recorded_on_imm_) { sync_imm_routed(); return; }
    if (use_queue_fences_) {
        const size_t slot = static_cast<size_t>((seq - 1u) % kQueueFences);
        ze_fence_handle_t fence = queue_fences_[slot];
        if (fence != nullptr && fence_seq_[slot] == seq) {
            const HostScope prof(HostPhase::Sync);
            ++rt_syncs_;
            if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_queue();
            ze_check(host_wait([fence]() { return zeFenceQueryStatus(fence); },
                               [fence](uint64_t ns) { return zeFenceHostSynchronize(fence, ns); }),
                     "zeFenceHostSynchronize(sync_queue)");
            synced_seq_ = seq;
            return;
        }
    }
    const HostScope prof(HostPhase::Sync);
    ++rt_syncs_;
    if (host_profile_enabled_) [[unlikely]] HostProfile::note_sync_queue();
    ze_check(host_wait([this](uint64_t ns) { return zeCommandQueueSynchronize(queue_, ns); }), "zeCommandQueueSynchronize");
    synced_seq_ = seq;
}

void L0Runtime::destroy_recorded(ze_command_list_handle_t cl) {
    if (!cl) return;
    ze_check(zeCommandListDestroy(cl), "zeCommandListDestroy(recorded)");
    for (auto it = recorded_cls_.begin(); it != recorded_cls_.end(); ++it) {
        if (*it == cl) { recorded_cls_.erase(it); break; }
    }
}

void L0Runtime::execute_recorded(ze_command_list_handle_t cl) {
    submit_recorded(cl);
    sync_queue();
}


void L0Runtime::ts_init(size_t max_events) {
    if (ts_pool_) return;
    ze_event_pool_desc_t pdesc{};
    pdesc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    pdesc.flags = ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP | ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pdesc.count = (uint32_t)max_events;
    ze_check(zeEventPoolCreate(context_, &pdesc, 1, &device_, &ts_pool_), "zeEventPoolCreate(ts)");
    ts_events_.resize(max_events, nullptr);
    ts_launch_kernels_.reserve(max_events);
    for (size_t i = 0; i < max_events; ++i) {
        ze_event_desc_t edesc{};
        edesc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        edesc.index = (uint32_t)i;
        edesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        edesc.wait = 0;
        ze_check(zeEventCreate(ts_pool_, &edesc, &ts_events_[i]), "zeEventCreate(ts)");
    }
    ts_enabled_ = true;
}

void L0Runtime::ts_begin() {
    if (!ts_enabled_) return;
    for (size_t i = 0; i < ts_cursor_; ++i) {
        zeEventHostReset(ts_events_[i]);
    }
    ts_cursor_ = 0;
    ts_launch_kernels_.clear();
    ts_mbu_.clear();
    ts_runtime_snapshot_ = runtime_summary_snapshot();
    ts_recording_ = true;
}

void L0Runtime::ts_dump(const char* tag, double wall_ms) {
    if (!ts_enabled_ || !ts_recording_) return;
    ts_recording_ = false;
    struct Stat { int count = 0; double ms = 0.0; };
    std::unordered_map<std::string, Stat> agg;
    double total_gpu_ms = 0.0;
    uint64_t min_start = UINT64_MAX, max_end = 0;
    std::vector<double> launch_us(ts_mbu_.empty() ? 0 : ts_cursor_);
    const bool dump_gaps = env_flag_on("XE_SERVE_TS_GAPS");
    struct TsTicks { uint64_t start = 0; uint64_t end = 0; bool ok = false; };
    std::vector<TsTicks> saved_ticks(dump_gaps ? ts_cursor_ : 0);
    auto resolve_name = [&](ze_kernel_handle_t k) -> const std::string& {
        static const std::string kUnknown = "unknown";
        auto it = kernel_names_.find(k);
        return it != kernel_names_.end() ? it->second : kUnknown;
    };
    for (size_t i = 0; i < ts_cursor_; ++i) {
        ze_kernel_timestamp_result_t tr{};
        if (zeEventQueryKernelTimestamp(ts_events_[i], &tr) == ZE_RESULT_SUCCESS) {
            uint64_t dt = (tr.global.kernelEnd - tr.global.kernelStart) & ts_mask_;
            double ms = static_cast<double>(dt) * ts_ns_per_tick_ * 1e-6;
            if (!launch_us.empty()) launch_us[i] = ms * 1000.0;
            if (dump_gaps) saved_ticks[i] = {tr.global.kernelStart, tr.global.kernelEnd, true};
            auto& st = agg[resolve_name(ts_launch_kernels_[i])];
            st.count += 1;
            st.ms += ms;
            total_gpu_ms += ms;
            if (tr.global.kernelStart < min_start) min_start = tr.global.kernelStart;
            if (tr.global.kernelEnd > max_end) max_end = tr.global.kernelEnd;
        }
    }
    double span_ms = (max_end > min_start) ? static_cast<double>((max_end - min_start) & ts_mask_) * ts_ns_per_tick_ * 1e-6 : 0.0;
    std::vector<std::pair<std::string, Stat>> rows(agg.begin(), agg.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    std::fprintf(stderr, "\n[TS-PROFILE %s] launches=%zu | gpu_active=%.3fms | gpu_span=%.3fms | gaps=%.3fms | host_wall=%.3fms\n",
                 tag, ts_cursor_, total_gpu_ms, span_ms, span_ms - total_gpu_ms, wall_ms);
    {
        const TsStepRuntimeSummary now = runtime_summary_snapshot();
        const TsStepRuntimeSummary delta{
            now.syncs - ts_runtime_snapshot_.syncs,
            now.implicit_drains - ts_runtime_snapshot_.implicit_drains,
            now.launches - ts_runtime_snapshot_.launches,
            now.barriers - ts_runtime_snapshot_.barriers,
            now.arg_hits - ts_runtime_snapshot_.arg_hits,
            now.arg_misses - ts_runtime_snapshot_.arg_misses,
            now.fast_cache_hits - ts_runtime_snapshot_.fast_cache_hits,
            now.h2d_bytes - ts_runtime_snapshot_.h2d_bytes,
            now.d2h_bytes - ts_runtime_snapshot_.d2h_bytes};
        delta.print(stderr, tag);
    }
    for (const auto& kv : rows) {
        std::fprintf(stderr, "  %-42s x%4d  %8.3f ms  (%5.1f%%)  avg=%6.1f us\n",
                     kv.first.c_str(), kv.second.count, kv.second.ms,
                     total_gpu_ms > 0 ? 100.0 * kv.second.ms / total_gpu_ms : 0.0,
                     kv.second.count > 0 ? kv.second.ms * 1000.0 / kv.second.count : 0.0);
    }
    if (!ts_mbu_.empty() && ts_cursor_ == ts_events_.size()) {
        std::fprintf(stderr, "[TS-MBU] event pool full; omitting potentially truncated ranges\n");
    } else {
        for (const auto& r : ts_mbu_) r.print(stderr, launch_us, ts_mbu_gbps_);
    }
    if (dump_gaps) {
        std::unordered_map<std::string, Stat> gagg;
        uint64_t prev_end = 0;
        const std::string* prev_name = nullptr;
        for (size_t i = 0; i < ts_cursor_; ++i) {
            if (saved_ticks[i].ok) {
                const std::string& cur_name = resolve_name(ts_launch_kernels_[i]);
                if (prev_end != 0 && prev_name != nullptr && saved_ticks[i].start > prev_end) {
                    const uint64_t gdt = (saved_ticks[i].start - prev_end) & ts_mask_;
                    const double gms = static_cast<double>(gdt) * ts_ns_per_tick_ * 1e-6;
                    if (gms < 50.0) {
                        auto& gs = gagg[*prev_name + " -> " + cur_name];
                        gs.count += 1;
                        gs.ms += gms;
                    }
                }
                prev_end = saved_ticks[i].end;
                prev_name = &cur_name;
            }
        }
        std::vector<std::pair<std::string, Stat>> grows(gagg.begin(), gagg.end());
        std::sort(grows.begin(), grows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
        std::fprintf(stderr, "  --- TOP GAPS ---\n");
        for (size_t i = 0; i < std::min<size_t>(18, grows.size()); ++i) {
            std::fprintf(stderr, "  GAP %-66s x%4d  %8.3f ms  avg=%6.1f us\n",
                         grows[i].first.c_str(), grows[i].second.count, grows[i].second.ms,
                         grows[i].second.ms * 1000.0 / grows[i].second.count);
        }
    }
}

ze_result_t L0Runtime::vmem_result(const char* op, ze_result_t result) noexcept {
    if (result == ZE_RESULT_SUCCESS) return result;
    last_vmem_op_ = op;
    last_vmem_result_ = result;
    std::fprintf(stderr,
                 "[L0] VMEM %s failed: 0x%08x (chunk=%zu bytes, mapped=%zu chunks, free=%zu chunks, "
                 "physical=%zu chunks, max=%zu chunks, ranges=%zu)\n",
                 op, static_cast<unsigned>(result), vmem_chunk_bytes_, vmem_used_chunks_unlocked(),
                 vmem_free_chunks_.size(), vmem_phys_.size(), vmem_max_chunks_, vmem_ranges_.size());
    return result;
}

bool L0Runtime::vmem_init(size_t pool_bytes) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (vmem_ready_) {
        size_t new_max = pool_bytes / vmem_chunk_bytes_;
        if (new_max > vmem_max_chunks_) vmem_max_chunks_ = new_max;
        return true;
    }
    size_t target_chunk = 2ULL << 20; // 2 MiB: matches Xe2 2 MiB PPGTT pages & keeps handle count small
    const long long env_chunk_mb = env_int("XE_VMEM_CHUNK_MB", 0, 0, 64);
    if (env_chunk_mb > 0) {
        target_chunk = static_cast<size_t>(env_chunk_mb) << 20;
    } else if (pool_bytes > (4ULL << 30)) {
        // Issue #139: stock Linux distros ship vm.max_map_count=65530. Widen 1:1 physical chunks on
        // low-VMA hosts so multi-GiB KV pools stay well under the kernel VMA ceiling without slicing
        // a single ze_physical_mem_handle_t across multiple mappings (which segfaults Intel NEO on unmap).
        unsigned long long max_map_count = 0;
        std::ifstream f("/proc/sys/vm/max_map_count");
        if ((f >> max_map_count) && max_map_count > 0 && max_map_count < 131072ULL) {
            target_chunk = (pool_bytes > (8ULL << 30)) ? (8ULL << 20) : (4ULL << 20);
            std::fprintf(stderr,
                         "[L0] VMEM auto-widened chunk 2 -> %zu MiB (vm.max_map_count=%llu; "
                         "raise sysctl vm.max_map_count=1048576 for 2 MiB granularity)\n",
                         target_chunk >> 20, max_map_count);
        }
    }
    size_t ps = 0;
    const ze_result_t qr = vmem_result("zeVirtualMemQueryPageSize", zeVirtualMemQueryPageSize(context_, device_, target_chunk, &ps));
    if (qr != ZE_RESULT_SUCCESS || ps == 0) return false;
    const size_t chunk = ((target_chunk + ps - 1) / ps) * ps;
    if (pool_bytes < chunk) return false;
    const size_t max_chunks = pool_bytes / chunk;
    size_t slab_chunks = 1;
    struct InitBookkeeping {
        L0Runtime& rt;
        bool keep = false;
        ~InitBookkeeping() {
            if (!keep) {
                rt.vmem_chunk_bytes_ = 0;
                rt.vmem_max_chunks_ = 0;
            }
        }
    } init_bookkeeping{*this};
    vmem_chunk_bytes_ = chunk;
    vmem_max_chunks_ = max_chunks;

    // Intel NEO libze_intel_gpu.so.1 returns ZE_RESULT_SUCCESS when mapping sub-offsets of a single
    // ze_physical_mem_handle_t, then segfaults inside zeVirtualMemUnmap on the remaining slice.
    // Keep 1:1 whole-handle (offset == 0) backing objects by default; multi-slice slabs are opt-in only.
    const bool allow_multi_slice_slab = env_bool("XE_VMEM_MULTI_SLICE_SLAB");
    bool probe_cleanup_failed = false;
    auto probe = [&](size_t pages) -> bool {
        const bool slab = pages == 2;
        const char* reserve_op = slab ? "zeVirtualMemReserve(probe-slab)" : "zeVirtualMemReserve(probe)";
        const char* create_op = slab ? "zePhysicalMemCreate(probe-slab)" : "zePhysicalMemCreate(probe)";
        const char* destroy_op = slab ? "zePhysicalMemDestroy(probe-slab)" : "zePhysicalMemDestroy(probe)";
        const char* free_op = slab ? "zeVirtualMemFree(probe-slab)" : "zeVirtualMemFree(probe)";
        void* test_va = nullptr;
        ze_physical_mem_handle_t test_pm = nullptr;
        size_t mapped = 0;
        bool driver_ok = false;
        ze_result_t res = vmem_result(reserve_op, zeVirtualMemReserve(context_, nullptr, pages * chunk, &test_va));
        if (res == ZE_RESULT_SUCCESS && test_va) {
            ze_physical_mem_desc_t pd{};
            pd.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
            pd.size = pages * chunk;
            res = vmem_result(create_op, zePhysicalMemCreate(context_, device_, &pd, &test_pm));
            if (res == ZE_RESULT_SUCCESS && test_pm) {
                driver_ok = true;
                for (size_t i = 0; i < pages; ++i) {
                    const char* map_op = slab ? (i == 0 ? "zeVirtualMemMap(probe-slab-offset0)" : "zeVirtualMemMap(probe-slab-offset1)")
                                              : "zeVirtualMemMap(probe)";
                    res = vmem_result(map_op,
                        zeVirtualMemMap(context_, static_cast<uint8_t*>(test_va) + i * chunk, chunk, test_pm, i * chunk,
                                        ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE));
                    if (res != ZE_RESULT_SUCCESS) {
                        driver_ok = false;
                        break;
                    }
                    ++mapped;
                }
            }
        }

        bool cleanup_ok = true;
        while (mapped > 0) {
            --mapped;
            const char* unmap_op = slab ? (mapped == 0 ? "zeVirtualMemUnmap(probe-slab-offset0)" : "zeVirtualMemUnmap(probe-slab-offset1)")
                                        : "zeVirtualMemUnmap(probe)";
            if (vmem_result(unmap_op,
                            zeVirtualMemUnmap(context_, static_cast<uint8_t*>(test_va) + mapped * chunk, chunk)) != ZE_RESULT_SUCCESS)
                cleanup_ok = false;
        }
        if (test_va && vmem_result(free_op, zeVirtualMemFree(context_, test_va, pages * chunk)) != ZE_RESULT_SUCCESS) cleanup_ok = false;
        if (test_pm && vmem_result(destroy_op, zePhysicalMemDestroy(context_, test_pm)) != ZE_RESULT_SUCCESS) cleanup_ok = false;
        if (!cleanup_ok) {
            probe_cleanup_failed = true;
            return false;
        }
        return driver_ok;
    };

    if (allow_multi_slice_slab && max_chunks >= 16) {
        if (probe(2)) slab_chunks = 16;
        else if (probe_cleanup_failed) return false;
    }
    if (slab_chunks == 1) {
        if (!probe(1)) return false;
        last_vmem_op_ = nullptr;
        last_vmem_result_ = ZE_RESULT_SUCCESS;
    }

    vmem_chunk_bytes_ = chunk;
    vmem_max_chunks_ = max_chunks;
    vmem_slab_chunks_ = slab_chunks;

    // The radix-cache arena is only a virtual-address reservation. Physical pages remain owned by the
    // ordinary pool until they are leased; a reservation refusal must not disable ordinary KV paging.
    if (slab_chunks == 1 && !env_flag_on("XE_NO_VRAM_RADIX_CACHE")) {
        std::vector<uint8_t> inactive(max_chunks, uint8_t{0}); // allocated before the contiguous VA reservation
        void* arena = nullptr;
        const size_t arena_bytes = max_chunks * chunk;
        const ze_result_t ar = vmem_result("zeVirtualMemReserve(cache-arena)",
                                           zeVirtualMemReserve(context_, nullptr, arena_bytes, &arena));
        if (ar == ZE_RESULT_SUCCESS && arena != nullptr) {
            vmem_cache_arena_ = arena;
            vmem_lease_active_ = std::move(inactive);
        }
    }

    init_bookkeeping.keep = true;
    vmem_ready_ = true;
    return true;
}

int L0Runtime::vmem_reserve(size_t bytes, void** out_va) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (!vmem_ready_ || vmem_chunk_bytes_ == 0) {
        throw std::runtime_error("vmem_reserve called before vmem_init");
    }
    const size_t aligned = ((std::max<size_t>(bytes, 1) + vmem_chunk_bytes_ - 1) / vmem_chunk_bytes_) * vmem_chunk_bytes_;
    VmemRange r;
    r.mapped_chunks = 0;
    r.chunk_ids.assign(aligned / vmem_chunk_bytes_, -1);
    r.map_lengths.assign(aligned / vmem_chunk_bytes_, 0);
    void* va = nullptr;
    ze_check(vmem_result("zeVirtualMemReserve", zeVirtualMemReserve(context_, nullptr, aligned, &va)), "zeVirtualMemReserve");
    r.va_base = va;
    r.reserved_bytes = aligned;
    const int id = static_cast<int>(vmem_ranges_.size());
    try {
        vmem_ranges_.push_back(std::move(r));
    } catch (...) {
        (void)vmem_result("zeVirtualMemFree(reserve-rollback)", zeVirtualMemFree(context_, va, aligned));
        throw;
    }
    if (out_va) *out_va = va;
    return id;
}

void L0Runtime::vmem_set_reclaim_callback(VmemReclaim cb) {
    // vmem_grow_mu_ is held across every user reclaim invocation, so returning here after registering
    // an empty callback also means no outstanding callback can still touch the unregistered owner.
    std::lock_guard<std::mutex> grow(vmem_grow_mu_);
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (cb && vmem_reclaim_) throw std::logic_error("vmem reclaim callback is already registered");
    vmem_reclaim_ = std::move(cb);
}

std::optional<L0Runtime::VmemLease> L0Runtime::vmem_lease_chunk(size_t min_free_reserve_chunks) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (!vmem_ready_ || vmem_cache_arena_ == nullptr || vmem_reclaiming_ || vmem_slab_chunks_ != 1 ||
        vmem_chunk_bytes_ == 0 || vmem_free_chunks_.size() <= min_free_reserve_chunks) {
        return std::nullopt;
    }
    const int id = vmem_free_chunks_.back();
    if (id < 0 || static_cast<size_t>(id) >= vmem_phys_.size() ||
        static_cast<size_t>(id) >= vmem_lease_active_.size() || vmem_lease_active_[static_cast<size_t>(id)] != 0) {
        return std::nullopt;
    }
    const auto& pc = vmem_phys_[static_cast<size_t>(id)];
    if (pc.handle == nullptr || pc.offset != 0) return std::nullopt;
    void* va = static_cast<uint8_t*>(vmem_cache_arena_) + static_cast<size_t>(id) * vmem_chunk_bytes_;
    const ze_result_t res = vmem_result("zeVirtualMemMap(cache-lease)",
        zeVirtualMemMap(context_, va, vmem_chunk_bytes_, pc.handle, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE));
    if (res != ZE_RESULT_SUCCESS) return std::nullopt;

    // Publish ownership only after the driver accepted the exact whole-handle mapping; a refusal leaves
    // the chunk idle in the ordinary pool and leaves no arena bit behind.
    vmem_free_chunks_.pop_back();
    vmem_lease_active_[static_cast<size_t>(id)] = 1;
    ++vmem_leased_;
    return VmemLease{id, va, vmem_chunk_bytes_};
}

bool L0Runtime::vmem_release_leased_chunk(int lease_slot) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (!vmem_ready_ || vmem_cache_arena_ == nullptr || lease_slot < 0 ||
        static_cast<size_t>(lease_slot) >= vmem_lease_active_.size() ||
        static_cast<size_t>(lease_slot) >= vmem_phys_.size() ||
        vmem_lease_active_[static_cast<size_t>(lease_slot)] == 0 || vmem_chunk_bytes_ == 0) {
        return false;
    }
    void* va = static_cast<uint8_t*>(vmem_cache_arena_) + static_cast<size_t>(lease_slot) * vmem_chunk_bytes_;
    const ze_result_t res = vmem_result("zeVirtualMemUnmap(cache-lease)",
                                        zeVirtualMemUnmap(context_, va, vmem_chunk_bytes_));
    if (res != ZE_RESULT_SUCCESS) return false; // ownership stays with the caller for a later retry

    vmem_lease_active_[static_cast<size_t>(lease_slot)] = 0;
    --vmem_leased_;
    vmem_free_chunks_.push_back(lease_slot);
    return true;
}

ze_result_t L0Runtime::vmem_trim_unlocked(VmemRange& r, size_t keep_chunks) {
    keep_chunks = std::max(keep_chunks, r.fixed_chunks);
    while (r.mapped_chunks > keep_chunks) {
        const size_t end = r.mapped_chunks;
        const size_t len = end <= r.map_lengths.size() ? r.map_lengths[end - 1] : 0;
        if (len == 0 || len > end) return ZE_RESULT_ERROR_UNKNOWN;
        const size_t start = end - len;
        const size_t unmap_start = std::max(keep_chunks, start);
        const size_t unmap_len = end - unmap_start;
        const ze_result_t res = vmem_result("zeVirtualMemUnmap",
            zeVirtualMemUnmap(context_, static_cast<uint8_t*>(r.va_base) + unmap_start * vmem_chunk_bytes_,
                              unmap_len * vmem_chunk_bytes_));
        if (res != ZE_RESULT_SUCCESS) return res; // no pages are freed and the exact run is left intact

        for (size_t c = end; c-- > unmap_start;) {
            if (r.chunk_ids[c] >= 0) vmem_free_chunks_.push_back(r.chunk_ids[c]);
            r.chunk_ids[c] = -1;
        }
        if (unmap_len == len) {
            r.map_lengths[end - 1] = 0;
        } else {
            const size_t remaining_len = unmap_start - start;
            r.map_lengths[unmap_start - 1] = remaining_len;
            r.map_lengths[end - 1] = 0;
        }
        r.mapped_chunks = unmap_start;
    }
    return ZE_RESULT_SUCCESS;
}

bool L0Runtime::vmem_map_next_unlocked(VmemRange& r, size_t want) {
    const size_t c = r.mapped_chunks;
    if (c >= want || c >= r.chunk_ids.size()) return false;
    size_t max_len = want - c;
    if (r.elastic) max_len = 1; // elastic fixed/pooled mappings stay splittable at chunk granularity

    if (vmem_free_chunks_.empty()) {
        if (vmem_phys_.size() >= vmem_max_chunks_) return false;
        const size_t add = std::min(vmem_slab_chunks_, vmem_max_chunks_ - vmem_phys_.size());
        if (add == 0) return false;
        ze_physical_mem_desc_t pd{};
        pd.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
        pd.size = add * vmem_chunk_bytes_;
        ze_physical_mem_handle_t pm = nullptr;
        ze_result_t res = zePhysicalMemCreate(context_, device_, &pd, &pm);
        if (res == ZE_RESULT_SUCCESS && pm == nullptr) res = ZE_RESULT_ERROR_UNKNOWN;
        if (vmem_result("zePhysicalMemCreate", res) != ZE_RESULT_SUCCESS) return false;
        const size_t base = vmem_phys_.size();
        for (size_t i = 0; i < add; ++i) vmem_phys_.push_back({pm, i * vmem_chunk_bytes_});
        for (size_t i = add; i-- > 0;) vmem_free_chunks_.push_back(static_cast<int>(base + i)); // reversed: back() is ascending
        alloc_device_bytes_ += add * vmem_chunk_bytes_;
    }

    size_t count = 0;
    size_t scan = vmem_free_chunks_.size();
    int previous_id = -1;
    while (count < max_len && scan > 0) {
        const int id = vmem_free_chunks_[scan - 1];
        if (id < 0 || static_cast<size_t>(id) >= vmem_phys_.size()) break;
        if (count != 0) {
            const auto& prev = vmem_phys_[static_cast<size_t>(previous_id)];
            const auto& cur = vmem_phys_[static_cast<size_t>(id)];
            if (cur.handle != prev.handle || cur.offset != prev.offset + vmem_chunk_bytes_) break;
        }
        previous_id = id;
        --scan;
        ++count;
    }
    if (count == 0) return false;

    const int first_id = vmem_free_chunks_.back();
    const auto& first = vmem_phys_[static_cast<size_t>(first_id)];
    void* map_va = static_cast<uint8_t*>(r.va_base) + c * vmem_chunk_bytes_;
    const ze_result_t map_res = vmem_result("zeVirtualMemMap",
        zeVirtualMemMap(context_, map_va, count * vmem_chunk_bytes_, first.handle, first.offset,
                        ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE));
    if (map_res == ZE_RESULT_SUCCESS) {
        // Pop the free ids and publish the exact run only after the driver has accepted the whole mapping.
        for (size_t i = 0; i < count; ++i) {
            const int id = vmem_free_chunks_.back();
            vmem_free_chunks_.pop_back();
            r.chunk_ids[c + i] = id;
        }
        r.map_lengths[c + count - 1] = count;
        r.mapped_chunks = c + count;
        return true;
    }
    return false;
}

bool L0Runtime::vmem_ensure_mapped_all(std::span<const VmemGrow> grows) {
    std::lock_guard<std::mutex> grow(vmem_grow_mu_);
    std::unique_lock lk(vmem_mu_);
    if (!vmem_ready_) return false;
    last_vmem_op_ = nullptr;
    last_vmem_result_ = ZE_RESULT_SUCCESS;

    // Recompute the checked plan after every reclaim unlock: another thread may trim a range while the
    // user callback runs, and a stale preflight must never drive physical growth or rollback.
    auto checked_need = [&](size_t& out) {
        out = 0;
        for (const VmemGrow& g : grows) {
            if (g.range_id < 0 || static_cast<size_t>(g.range_id) >= vmem_ranges_.size()) return false;
            if (g.byte_end == 0) continue;
            const auto& r = vmem_ranges_[static_cast<size_t>(g.range_id)];
            const size_t want = g.byte_end / vmem_chunk_bytes_ + (g.byte_end % vmem_chunk_bytes_ != 0 ? 1 : 0);
            if (want > r.chunk_ids.size()) {
                throw std::runtime_error("vmem_ensure_mapped: byte_end exceeds reserved virtual range");
            }
            if (want > r.mapped_chunks) out += want - r.mapped_chunks;
        }
        return true;
    };

    size_t need = 0;
    if (!checked_need(need)) return false;
    if (need > vmem_available_chunks_unlocked() + vmem_leased_) return false; // impossible: preserve hot cache entries

    // Ordinary KV must not raise the physical high-water mark just because idle pages are parked in the
    // radix cache. Ask the cache for whole leased pages before rejecting for capacity or creating memory;
    // the callback's return is telemetry only, with the physical free list as the source of truth.
    while (need > vmem_free_chunks_.size() && vmem_leased_ && vmem_reclaim_) {
        const size_t before = vmem_leased_;
        const size_t ask = std::min(before, need - vmem_free_chunks_.size());
        vmem_reclaiming_ = true;
        lk.unlock();
        try {
            (void)vmem_reclaim_(ask);
        } catch (...) {
            lk.lock();
            vmem_reclaiming_ = false;
            throw;
        }
        lk.lock();
        vmem_reclaiming_ = false;
        if (!checked_need(need)) return false;
        if (vmem_leased_ >= before) break;
    }

    if (need > vmem_available_chunks_unlocked()) return false;
    if (!need) return true;
    vmem_phys_.reserve(vmem_max_chunks_);
    vmem_free_chunks_.reserve(vmem_max_chunks_);

    // Range id and page count before this call, in first-touch order, so a refusal can undo exactly what
    // this call mapped.
    std::vector<std::pair<int, size_t>> before;
    before.reserve(grows.size());
    for (const VmemGrow& g : grows) {
        if (g.byte_end == 0) continue;
        auto& r = vmem_ranges_[static_cast<size_t>(g.range_id)];
        const size_t want = g.byte_end / vmem_chunk_bytes_ + (g.byte_end % vmem_chunk_bytes_ != 0 ? 1 : 0);
        if (want <= r.mapped_chunks) continue;
        before.emplace_back(g.range_id, r.mapped_chunks);
        while (r.mapped_chunks < want) {
            if (vmem_map_next_unlocked(r, want)) continue;
            const char* failed_op = last_vmem_op_;
            const ze_result_t failed_result = last_vmem_result_;
            for (auto it = before.rbegin(); it != before.rend(); ++it) {
                (void)vmem_trim_unlocked(vmem_ranges_[static_cast<size_t>(it->first)], it->second);
            }
            last_vmem_op_ = failed_op;
            last_vmem_result_ = failed_result;
            return false;
        }
    }
    return true;
}

size_t L0Runtime::vmem_unmap_all(int range_id) {
    return vmem_trim(range_id, 0);
}

size_t L0Runtime::vmem_trim(int range_id, size_t keep_chunks) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (!vmem_ready_ || range_id < 0 || static_cast<size_t>(range_id) >= vmem_ranges_.size()) return 0;
    auto& r = vmem_ranges_[static_cast<size_t>(range_id)];
    const size_t before = r.mapped_chunks;
    ze_check(vmem_trim_unlocked(r, keep_chunks), "zeVirtualMemUnmap");
    return before - r.mapped_chunks;
}

int L0Runtime::vmem_reserve_elastic(size_t reserved_bytes, size_t fixed_bytes, void** out_va) {
    std::lock_guard<std::mutex> lk(vmem_mu_);
    if (!vmem_ready_ || vmem_chunk_bytes_ == 0) throw std::runtime_error("vmem_reserve_elastic called before vmem_init");
    const size_t chunk = vmem_chunk_bytes_;
    const size_t aligned = ((std::max<size_t>(reserved_bytes, 1) + chunk - 1) / chunk) * chunk;
    const size_t fixed = (fixed_bytes + chunk - 1) / chunk;
    if (fixed * chunk > aligned) throw std::invalid_argument("vmem_reserve_elastic: fixed part exceeds the reservation");
    check_vram_budget(fixed * chunk, vram_capped_ ? "simulated --vram-cap" : "device allocation");
    VmemRange r;
    r.elastic = true;
    r.chunk_ids.assign(aligned / chunk, -1);
    r.map_lengths.assign(aligned / chunk, 0);
    r.fixed_phys.reserve(fixed);
    void* va = nullptr;
    ze_check(vmem_result("zeVirtualMemReserve(elastic)", zeVirtualMemReserve(context_, nullptr, aligned, &va)), "zeVirtualMemReserve");
    r.va_base = va;
    r.reserved_bytes = aligned;
    auto undo = [&]() {
        while (r.mapped_chunks > 0) {
            const size_t end = r.mapped_chunks;
            const size_t len = end <= r.map_lengths.size() ? r.map_lengths[end - 1] : 1;
            const size_t start = len <= end ? end - len : 0;
            (void)vmem_result("zeVirtualMemUnmap(elastic-rollback)",
                              zeVirtualMemUnmap(context_, static_cast<uint8_t*>(va) + start * chunk, len * chunk));
            r.mapped_chunks = start;
        }
        (void)vmem_result("zeVirtualMemFree(elastic-rollback)", zeVirtualMemFree(context_, va, aligned));
        for (auto pm : r.fixed_phys) (void)vmem_result("zePhysicalMemDestroy(elastic-rollback)", zePhysicalMemDestroy(context_, pm));
    };
    for (size_t c = 0; c < fixed; ++c) {
        ze_physical_mem_desc_t pd{};
        pd.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
        pd.size = chunk;
        ze_physical_mem_handle_t pm = nullptr;
        ze_result_t res = zePhysicalMemCreate(context_, device_, &pd, &pm);
        if (res == ZE_RESULT_SUCCESS && pm == nullptr) res = ZE_RESULT_ERROR_UNKNOWN;
        (void)vmem_result("zePhysicalMemCreate(fixed)", res);
        if (res == ZE_RESULT_SUCCESS) {
            r.fixed_phys.push_back(pm);
            res = zeVirtualMemMap(context_, static_cast<uint8_t*>(va) + c * chunk, chunk, pm, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
            (void)vmem_result("zeVirtualMemMap(fixed)", res);
        }
        if (res != ZE_RESULT_SUCCESS) {
            undo();
            ze_check(res, "vmem_reserve_elastic: fixed page");
        }
        r.map_lengths[c] = 1;
        r.mapped_chunks = c + 1;
    }
    r.fixed_chunks = fixed;
    alloc_device_bytes_ += fixed * chunk;
    const int id = static_cast<int>(vmem_ranges_.size());
    try {
        vmem_ranges_.push_back(std::move(r));
    } catch (...) {
        undo();
        alloc_device_bytes_ -= fixed * chunk;
        throw;
    }
    if (out_va) *out_va = va;
    return id;
}

} // namespace xe2
