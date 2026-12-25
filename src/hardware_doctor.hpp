// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Built-in hardware and host setup diagnostics (`xe-serve doctor`).
// Every Linux input root is injectable, so the complete diagnostic matrix is CPU-testable
// against synthetic sysfs/procfs/dev fixtures without root, a GPU, or Level Zero.

#include "platform_compat.hpp"
#include "device_topology.hpp"
#include "hardware_policy.hpp"
#include "pcie_root_port_reader.hpp"
#include "json_mini.hpp"
#include "version.hpp"

#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2::doctor {

namespace fs = std::filesystem;

enum class Status { Pass, Warn, Fail };

struct Check {
    std::string id;
    std::string category;
    Status status = Status::Pass;
    std::string summary;
    std::string detail;
    std::string fix;
};

// Hardware facts, the --moe-cpu-cold decision and the recommended launch command (see hardware_policy.hpp).
struct PolicyReport {
    hwpolicy::Topology topology;
    hwpolicy::ModelProfile model;
    bool model_known = false;          // false: the default Qwen4-35B-A3B EXL3 pick was assumed
    hwpolicy::Decision cpu_cold;
    hwpolicy::Recommendation recommendation;
    std::string storage_advice;        // empty when nothing to say
};

struct Report {
    PolicyReport policy;
    std::vector<Check> checks;
    int pass_count = 0;
    int warn_count = 0;
    int fail_count = 0;
    int exit_code = 0;
};

struct FsRoots {
    std::string sys_root = "/sys";
    std::string proc_root = "/proc";
    std::string dev_root = "/dev";
    std::string etc_root = "/etc";
};

using EnvLookup = std::function<const char*(const char*)>;
using MemlockProbe = std::function<uint64_t()>;       // bytes; UINT64_MAX means unlimited
using GroupProbe = std::function<std::vector<int>()>; // effective primary and supplementary group IDs
using LevelZeroProbe = std::function<int()>;          // visible Level-Zero GPU count, -1 = unknown
using StorageFreeProbe = std::function<uint64_t(const std::string&)>; // bytes available at a path
using ODirectProbe = std::function<bool(const std::string&, std::string&)>;
using AccessProbe = std::function<bool(const std::string&)>; // read+write access to one device node
using StorageTotalProbe = std::function<uint64_t(const std::string&)>; // total bytes of the filesystem at a path
using HostReadProbe = std::function<double(int)>;             // measured host read GB/s with N threads, 0 = unavailable
using TopologyProbe = std::function<std::vector<TopologyGpu>()>; // Level Zero ordinals, VRAM, bandwidth, displays and peers

struct Options {
    FsRoots roots;
    std::string kernel_dir;
    std::string models_dir;
    std::string model_dir;                  // optional checkpoint dir: model type, format and size drive the policy
    std::string cpu_cold_request = "auto";  // --moe-cpu-cold auto|on|off
    bool json = false;
    bool color = false;
    EnvLookup env_lookup;
    MemlockProbe memlock_probe;
    GroupProbe group_probe;
    LevelZeroProbe level_zero_probe;
    StorageFreeProbe storage_free_probe;
    ODirectProbe odirect_probe;
    AccessProbe access_probe;
    StorageTotalProbe storage_total_probe;
    HostReadProbe host_read_probe;
    TopologyProbe topology_probe; int topology_gpu_count_override = 0; uint64_t topology_vram_bytes_override = 0; // selected-card budget (0 = all)
    std::string ngram_table;
    std::function<uint64_t(const std::string&)> block_size_probe;  // st_blksize, zero if unavailable
};

inline uint64_t default_memlock_probe() {
    struct rlimit rl {};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return 0;
    return rl.rlim_cur == RLIM_INFINITY ? UINT64_MAX : static_cast<uint64_t>(rl.rlim_cur);
}

inline std::vector<int> default_group_probe() {
    const int n = ::getgroups(0, nullptr);
    if (n <= 0) return {};
    std::vector<gid_t> gids(static_cast<size_t>(n));
    if (::getgroups(n, gids.data()) < 0) return {};
    std::vector<int> out;
    out.reserve(gids.size() + 1);
    for (gid_t g : gids) out.push_back(static_cast<int>(g));
    const gid_t egid = ::getegid();
    if (std::find(out.begin(), out.end(), static_cast<int>(egid)) == out.end()) out.push_back(static_cast<int>(egid));
    return out;
}

inline std::string trim(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

inline std::string read_trimmed(const fs::path& p) {
    std::ifstream f(p);
    if (!f) return {};
    std::string line;
    std::getline(f, line);
    return trim(line);
}

inline bool read_hex_file(const fs::path& p, uint32_t& value) {
    const std::string s = read_trimmed(p);
    if (s.empty()) return false;
    try {
        size_t idx = 0;
        const unsigned long v = std::stoul(s, &idx, 0);
        if (idx != s.size()) return false;
        value = static_cast<uint32_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

inline std::string fmt_gib(uint64_t bytes, int precision = 2) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(precision) << static_cast<double>(bytes) / 1073741824.0 << " GiB";
    return os.str();
}

inline const char* status_name(Status s) {
    switch (s) {
        case Status::Pass: return "pass";
        case Status::Warn: return "warn";
        case Status::Fail: return "fail";
    }
    return "unknown";
}

inline void add_check(Report& r, std::string id, std::string category, Status status,
                      std::string summary, std::string detail = {}, std::string fix = {}) {
    r.checks.push_back(Check{std::move(id), std::move(category), status, std::move(summary),
                             std::move(detail), std::move(fix)});
    if (status == Status::Pass) ++r.pass_count;
    else if (status == Status::Warn) ++r.warn_count;
    else ++r.fail_count;
}

// ---- SHA-256 (zero external dependencies; used only when a release SHA256SUMS manifest is present) ----

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_ = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                  0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
        bit_len_ = 0;
        buffered_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        bit_len_ += static_cast<uint64_t>(len) * 8ULL;
        while (len > 0) {
            const size_t take = std::min(len, buffer_.size() - buffered_);
            std::memcpy(buffer_.data() + buffered_, data, take);
            buffered_ += take;
            data += take;
            len -= take;
            if (buffered_ == buffer_.size()) {
                compress(buffer_.data());
                buffered_ = 0;
            }
        }
    }

    std::array<uint8_t, 32> final() {
        buffer_[buffered_++] = 0x80;
        if (buffered_ > 56) {
            while (buffered_ < 64) buffer_[buffered_++] = 0;
            compress(buffer_.data());
            buffered_ = 0;
        }
        while (buffered_ < 56) buffer_[buffered_++] = 0;
        for (int i = 7; i >= 0; --i) buffer_[buffered_++] = static_cast<uint8_t>(bit_len_ >> (i * 8));
        compress(buffer_.data());
        std::array<uint8_t, 32> out{};
        for (size_t i = 0; i < state_.size(); ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>(state_[i] >> 24);
            out[i * 4 + 1] = static_cast<uint8_t>(state_[i] >> 16);
            out[i * 4 + 2] = static_cast<uint8_t>(state_[i] >> 8);
            out[i * 4 + 3] = static_cast<uint8_t>(state_[i]);
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32U - n)); }

    void compress(const uint8_t* block) {
        static constexpr uint32_t k[64] = {
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
            0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
            0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
            0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
            0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
            0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buffer_{};
    uint64_t bit_len_ = 0;
    size_t buffered_ = 0;
};

inline std::string sha256_hex_file(const fs::path& path, bool* ok = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (ok) *ok = false;
        return {};
    }
    Sha256 h;
    std::array<char, 65536> buf{};
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize n = f.gcount();
        if (n > 0) h.update(reinterpret_cast<const uint8_t*>(buf.data()), static_cast<size_t>(n));
    }
    const auto digest = h.final();
    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (uint8_t b : digest) os << std::setw(2) << static_cast<unsigned>(b);
    if (ok) *ok = true;
    return os.str();
}

inline std::string sha256_hex_text(const std::string& text) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    const auto digest = h.final();
    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (uint8_t b : digest) os << std::setw(2) << static_cast<unsigned>(b);
    return os.str();
}

// ---- sysfs / procfs helpers -------------------------------------------------------------------------

inline bool is_card_name(const std::string& name) {
    if (name.rfind("card", 0) != 0 || name.size() <= 4) return false;
    return std::all_of(name.begin() + 4, name.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}

inline std::string card_of_connector(const std::string& name) {
    const size_t dash = name.find('-');
    if (dash == std::string::npos) return {};
    const std::string card = name.substr(0, dash);
    return is_card_name(card) ? card : std::string();
}

struct GpuSysInfo {
    std::string card;
    fs::path card_path;
    fs::path device_path;
    std::string bdf;                 // PCI domain:bus:device.function when sysfs resolves it
    uint32_t vendor = 0;
    uint32_t device = 0;
    std::string driver;
    std::string arch;
    bool battlemage = false;
    bool xe_igpu = false;
};

using xe2::battlemage_arch;
using xe2::integrated_xe_arch;

inline std::vector<GpuSysInfo> scan_intel_gpus(const std::string& sys_root) {
    std::vector<GpuSysInfo> out;
    std::error_code ec;
    const fs::path drm = fs::path(sys_root) / "class" / "drm";
    if (!fs::is_directory(drm, ec)) return out;
    for (const auto& ent : fs::directory_iterator(drm, ec)) {
        const std::string name = ent.path().filename().string();
        if (!is_card_name(name)) continue;
        GpuSysInfo g;
        g.card = name;
        g.card_path = ent.path();
        g.device_path = ent.path() / "device";
        std::error_code canon_ec;
        const fs::path canonical_device = fs::canonical(g.device_path, canon_ec);
        if (!canon_ec) g.bdf = canonical_device.filename().string();
        if (!read_hex_file(g.device_path / "vendor", g.vendor)) continue;
        if (g.vendor != 0x8086U) continue;
        (void)read_hex_file(g.device_path / "device", g.device);
        std::error_code sl_ec;
        const fs::path driver = fs::read_symlink(g.device_path / "driver", sl_ec);
        if (!sl_ec) g.driver = driver.filename().string();
        g.arch = battlemage_arch(g.device);
        g.battlemage = !g.arch.empty();
        if (!g.battlemage) {
            g.arch = integrated_xe_arch(g.device);
            g.xe_igpu = !g.arch.empty();
        }
        out.push_back(std::move(g));
    }
    std::sort(out.begin(), out.end(), [](const GpuSysInfo& a, const GpuSysInfo& b) { return a.card < b.card; });
    return out;
}

inline std::vector<std::string> connected_connectors(const std::string& sys_root, const std::string& card) {
    std::vector<std::string> connected;
    std::error_code ec;
    const fs::path drm = fs::path(sys_root) / "class" / "drm";
    for (const auto& ent : fs::directory_iterator(drm, ec)) {
        const std::string name = ent.path().filename().string();
        if (card_of_connector(name) != card) continue;
        if (read_trimmed(ent.path() / "status") == "connected") connected.push_back(name);
    }
    std::sort(connected.begin(), connected.end());
    return connected;
}

inline bool connector_state_known(const std::string& sys_root, const std::string& card) {
    std::error_code ec;
    const fs::path drm = fs::path(sys_root) / "class" / "drm";
    for (const auto& ent : fs::directory_iterator(drm, ec)) {
        const std::string name = ent.path().filename().string();
        if (card_of_connector(name) == card && fs::exists(ent.path() / "status", ec)) return true;
    }
    return false;
}

inline double parse_link_speed(const std::string& s) {
    double v = 0.0;
    return xe2::pcie::parse_link_speed_gtps(s, v) ? v : 0.0;
}

inline int parse_link_width(const std::string& s) {
    std::string t = trim(s);
    if (!t.empty() && t[0] == 'x') t.erase(t.begin());
    try {
        size_t idx = 0;
        const int v = std::stoi(t, &idx);
        return idx == t.size() ? v : 0;
    } catch (...) {
        return 0;
    }
}

// PCIe link of a GPU. Battlemage cards sit behind an internal Intel PCIe switch: the endpoint and its
// internal downstream port both report 2.5 GT/s x1, and the real slot link is on the upstream switch
// port two directories up. When the endpoint looks like that virtual bridge, walk up to three parents
// and report the first ancestor with a real link (wider than x1 or faster than 2.5 GT/s).
struct PcieLink {
    std::string cur_speed_s, max_speed_s;
    int cur_width = 0, max_width = 0;
    bool via_bridge = false;   // the values come from an upstream port, not the endpoint
};

inline void read_pcie_max_link_at(const fs::path& dir, PcieLink& l) {
    l.max_speed_s = read_trimmed(dir / "max_link_speed");
    l.max_width = parse_link_width(read_trimmed(dir / "max_link_width"));
}

inline PcieLink read_pcie_link(const fs::path& device_path) {
    // Select the directory by negotiated *current* link state. The endpoint can expose the
    // Battlemage low-power 2.5 GT/s x1 sentinel even when max_link_* truthfully describes the
    // physical slot; judging the sentinel from max_link_* therefore misses exactly the case that
    // needs the parent root/upstream port. pcie_root_port_reader walks PCI-function ancestors and
    // fails closed if no non-sentinel current link exists.
    const xe2::pcie::LinkTelemetry telemetry = xe2::pcie::read_pcie_link_telemetry(device_path);
    const fs::path selected = telemetry.selected_path.empty() ? device_path : telemetry.selected_path;
    PcieLink l;
    read_pcie_max_link_at(selected, l);
    if (telemetry.valid() && telemetry.source != xe2::pcie::LinkSource::EndpointSentinelUnresolved) {
        l.cur_speed_s = telemetry.speed_text;
        l.cur_width = telemetry.lanes;
        l.via_bridge = telemetry.source == xe2::pcie::LinkSource::ParentBridge;
    }
    return l;
}

// VRAM per card for PCI IDs the repo already classifies (src/quickstart_advisor.hpp). Used when the xe
// driver does not expose mem_info_vram_total. Preferred over the BAR2 aperture, which is a power of two
// and overstates 10, 12 and 24 GB cards (a 12 GB card reports a 16 GiB BAR with Resizable BAR on).
inline uint64_t known_vram_bytes(uint32_t device) {
    switch (device) {
        case 0xE20Cu: return 10ULL << 30;                 // Arc B570
        case 0xE20Bu: return 12ULL << 30;                 // Arc B580
        case 0xE212u: return 16ULL << 30;                 // Arc Pro B50
        case 0xE211u: return 24ULL << 30;                 // Arc Pro B60
        case 0xE220u: case 0xE221u: case 0xE222u: case 0xE223u: return 32ULL << 30;   // Pro B65 / B65 Super / B70
        default: return 0;
    }
}

inline uint64_t parse_hex_u64(const std::string& s, bool* ok = nullptr) {
    try {
        size_t idx = 0;
        const uint64_t v = std::stoull(trim(s), &idx, 0);
        if (idx != trim(s).size()) {
            if (ok) *ok = false;
            return 0;
        }
        if (ok) *ok = true;
        return v;
    } catch (...) {
        if (ok) *ok = false;
        return 0;
    }
}

inline bool read_bar_size(const fs::path& resource, int bar_index, uint64_t& size) {
    std::ifstream f(resource);
    if (!f) return false;
    std::string line;
    for (int i = 0; i <= bar_index && std::getline(f, line); ++i) {
        if (i != bar_index) continue;
        std::istringstream is(line);
        std::string a, b, flags;
        if (!(is >> a >> b >> flags)) return false;
        bool oka = false, okb = false;
        const uint64_t start = parse_hex_u64(a, &oka);
        const uint64_t end = parse_hex_u64(b, &okb);
        if (!oka || !okb || end < start) return false;
        size = end - start + 1;
        return true;
    }
    return false;
}

inline uint64_t read_u64_file(const fs::path& p) {
    bool ok = false;
    const uint64_t v = parse_hex_u64(read_trimmed(p), &ok);
    return ok ? v : 0;
}

inline std::string unescape_mount_field(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        auto octal = [&](size_t k) { return s[k] >= '0' && s[k] <= '7'; };
        if (s[i] == '\\' && i + 3 < s.size() && octal(i + 1) && octal(i + 2) && octal(i + 3)) {
            out.push_back(static_cast<char>((s[i + 1] - '0') * 64 + (s[i + 2] - '0') * 8 + (s[i + 3] - '0')));
            i += 3;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

inline fs::path existing_ancestor(const std::string& path) {
    std::error_code ec;
    fs::path p = fs::absolute(fs::path(path.empty() ? "." : path), ec);
    if (ec) return {};
    while (!p.empty()) {
        if (fs::exists(p, ec)) {
            fs::path c = fs::canonical(p, ec);
            return ec ? p : c;
        }
        if (p == p.parent_path()) break;
        p = p.parent_path();
    }
    return {};
}

inline bool path_under(const std::string& path, const std::string& mount_point) {
    if (mount_point == "/") return true;
    if (path.compare(0, mount_point.size(), mount_point) != 0) return false;
    return path.size() == mount_point.size() || path[mount_point.size()] == '/';
}

inline std::string mount_source_for_path(const std::string& path, const std::string& proc_mounts,
                                         std::string* fs_type = nullptr) {
    if (fs_type) fs_type->clear();
    const fs::path anc = existing_ancestor(path);
    if (anc.empty()) return {};
    const std::string target = anc.string();
    std::ifstream f(proc_mounts);
    if (!f) return {};
    std::string line, best_dev, best_mp;
    while (std::getline(f, line)) {
        std::istringstream ls(line);
        std::string dev, mp, type;
        if (!(ls >> dev >> mp >> type)) continue;
        mp = unescape_mount_field(mp);
        dev = unescape_mount_field(dev);
        if (!path_under(target, mp)) continue;
        if (mp.size() >= best_mp.size()) {
            best_mp = mp;
            best_dev = dev;
            if (fs_type) *fs_type = type;
        }
    }
    return best_dev.rfind("/dev/", 0) == 0 ? best_dev : std::string();
}

inline std::string base_block_name(std::string name) {
    if (name.rfind("dm-", 0) == 0) return name; // device-mapper: resolve through /sys/block/dm-N/slaves first
    const size_t p = name.rfind('p');
    if ((name.rfind("nvme", 0) == 0 || name.rfind("mmcblk", 0) == 0) && p != std::string::npos &&
        p + 1 < name.size() && std::all_of(name.begin() + static_cast<long>(p) + 1, name.end(),
                                           [](unsigned char c) { return std::isdigit(c) != 0; })) {
        return name.substr(0, p);
    }
    while (!name.empty() && std::isdigit(static_cast<unsigned char>(name.back()))) name.pop_back();
    return name;
}

// Follows device-mapper/md slaves down to the first physical disk name (e.g. "nvme0n1"); empty when unknown.
inline std::string resolve_base_disk(const std::string& source, const std::string& sys_root, int depth = 0) {
    if (source.empty() || depth > 8) return {};
    std::error_code ec;
    const fs::path real = fs::is_symlink(source, ec) ? fs::canonical(source, ec) : fs::path();   // /dev/disk/by-uuid/..., /dev/mapper/...
    const std::string disk = base_block_name((real.empty() || ec ? fs::path(source) : real).filename().string());
    const fs::path slaves = fs::path(sys_root) / "block" / disk / "slaves";
    if (fs::is_directory(slaves, ec)) {
        for (const auto& e : fs::directory_iterator(slaves, ec)) {
            return resolve_base_disk("/dev/" + e.path().filename().string(), sys_root, depth + 1);
        }
    }
    return disk;
}

inline std::string classify_block_device(const std::string& source, const std::string& sys_root) {
    const std::string disk = resolve_base_disk(source, sys_root);
    if (disk.empty()) return "unknown";
    if (disk.rfind("nvme", 0) == 0) return "nvme";
    const std::string rot = read_trimmed(fs::path(sys_root) / "block" / disk / "queue" / "rotational");
    if (rot == "0") return "ssd";
    if (rot == "1") return "hdd";
    return "unknown";
}

// PCIe link of the NVMe controller behind a block device: /sys/block/<disk>/device/device/current_link_*.
inline void read_nvme_link(const std::string& source, const std::string& sys_root, int& gen, int& width) {
    gen = 0;
    width = 0;
    const std::string disk = resolve_base_disk(source, sys_root);
    if (disk.rfind("nvme", 0) != 0) return;
    // /sys/block/<disk>/device is the NVMe controller (no link files); its `device` is the PCI function.
    for (const fs::path& pci : {fs::path(sys_root) / "block" / disk / "device" / "device", fs::path(sys_root) / "block" / disk / "device"}) {
        const double speed = parse_link_speed(read_trimmed(pci / "current_link_speed"));
        if (speed <= 0.0) continue;
        gen = hwpolicy::pcie_gen_from_gt_s(speed);
        width = parse_link_width(read_trimmed(pci / "current_link_width"));
        return;
    }
}

struct Meminfo {
    uint64_t total = 0;
    uint64_t available = 0;
    uint64_t swap_total = 0;
    uint64_t swap_free = 0;
};

inline Meminfo read_meminfo(const fs::path& path) {
    std::ifstream f(path);
    Meminfo mi;
    std::string key, unit;
    uint64_t kb = 0;
    while (f >> key >> kb) {
        std::getline(f, unit);
        if (key == "MemTotal:") mi.total = kb * 1024ULL;
        else if (key == "MemAvailable:") mi.available = kb * 1024ULL;
        else if (key == "SwapTotal:") mi.swap_total = kb * 1024ULL;
        else if (key == "SwapFree:") mi.swap_free = kb * 1024ULL;
    }
    return mi;
}

inline std::vector<int> render_video_gids(const std::string& etc_root) {
    std::ifstream f(fs::path(etc_root) / "group");
    std::vector<int> out;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string name, x;
        int gid = -1;
        if (std::getline(is, name, ':') && std::getline(is, x, ':') && is >> gid &&
            (name == "render" || name == "video")) {
            out.push_back(gid);
        }
    }
    return out;
}

inline const std::vector<std::string>& required_kernel_stems() {
    static const std::vector<std::string> stems = {
        "xe2_ops", "inkling2_ops", "inkling2_ops_decode128", "qwen3_gdn", "qwen3_dflash2",
        "qwen4_dflash2", "qwen4_dflash2_decode128", "dflash_xmx", "inkling2_dspark",
        "xebit3_kernels", "xebit3_kernels_decode128", "hf_int4_kernels", "hf_int4_kernels_decode128",
        "qwen4_ops", "qwen4_ops_decode128", "qwen4_kv_int4", "qwen4_kv_int4_decode128",
        "qwen4_kv_manifold", "qwen4_kv_manifold_decode128", "qwen4_loop", "qwen4_vision",
        "qwen4_moe_kernels", "qwen4_moe_kernels_decode128", "qwen4_i8_tiers", "qwen4_i8_tiers_decode128",
        "qwen4_multislot", "qwen4_exl3", "qwen4_exl3_decode128", "exl3_dense_prefill_l2",
        "glm5_next_ops", "glm5_next_ops_decode128", "deepseek_v41_ops", "deepseek_v41_ops_decode128",
        "nemochonk_ops", "nemochonk_ops_decode128", "nemochonk_exl3_ops",
        "muse_glimmer_ops", "muse_glimmer_ops_decode128",
    };
    return stems;
}

inline std::vector<std::string> required_kernel_files() {
    std::vector<std::string> out;
    for (const std::string& stem : required_kernel_stems()) {
        out.push_back(stem + ".spv");
        out.push_back(stem + "_bmg_g21.bin");
        out.push_back(stem + "_bmg_g31.bin");
    }
    return out;
}

inline bool probe_odirect(const fs::path& dir, std::string& error) {
    const fs::path probe = dir / (".xe-serve-doctor-odirect-" + std::to_string(static_cast<long long>(::getpid())));
    void* aligned = nullptr;
    if (::posix_memalign(&aligned, 4096, 4096) != 0) {
        error = "posix_memalign failed";
        return false;
    }
    std::memset(aligned, 0, 4096);
    const int fd = ::open(probe.string().c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_DIRECT, 0600);
    if (fd < 0) {
        error = std::strerror(errno);
        xe_aligned_free(aligned);
        return false;
    }
    ::unlink(probe.string().c_str());
    const ssize_t n = ::write(fd, aligned, 4096);
    const int write_errno = errno;
    ::close(fd);
    xe_aligned_free(aligned);
    if (n != 4096) {
        error = n < 0 ? std::strerror(write_errno) : "short O_DIRECT write";
        return false;
    }
    return true;
}

// ---- report collection --------------------------------------------------------------------------------

// ---- hardware policy inputs ----------------------------------------------------------------------------

inline hwpolicy::GpuTopology gpu_topology(const std::vector<GpuSysInfo>& gpus) {
    hwpolicy::GpuTopology t;
    for (const auto& g : gpus) {
        if (!g.battlemage && !g.xe_igpu) continue;
        uint64_t vram = read_u64_file(g.device_path / "mem_info_vram_total");
        if (vram == 0) vram = read_u64_file(g.card_path / "mem_info_vram_total");
        if (vram == 0) vram = known_vram_bytes(g.device);   // the xe driver does not expose mem_info_vram_total
        if (vram == 0) {                                    // unknown PCI ID: BAR2 aperture is an upper bound
            uint64_t bar2 = 0;
            if (read_bar_size(g.device_path / "resource", 2, bar2) && bar2 >= (4ULL << 30)) vram = bar2;
        }
        if (t.count == 0) {
            t.arch = g.arch;
            if (!g.xe_igpu) { const PcieLink l = read_pcie_link(g.device_path); t.pcie_gt_s = parse_link_speed(l.cur_speed_s); t.pcie_width = l.cur_width; }
        }
        ++t.count;
        if (vram > 0 && (t.vram_bytes == 0 || vram < t.vram_bytes)) t.vram_bytes = vram;
    }
    t.bcs_copy_engine = t.count > 0;   // every Xe2 part has the blitter copy engine
    return t;
}

// Reads model type, format and checkpoint size. `known` is false when no usable config.json exists.
inline hwpolicy::ModelProfile load_model_profile(const std::string& dir, const hwpolicy::GpuTopology& gpu, bool& known) {
    hwpolicy::ModelProfile m;
    known = false;
    std::error_code ec;
    std::ifstream cf(fs::path(dir) / "config.json");
    std::stringstream buf;
    buf << cf.rdbuf();
    JsonVal cfg;
    if (!cf || !JsonParser::try_parse_strict(buf.str(), cfg) || cfg.type != JsonVal::Object) {
        // Mistral 5 / NemoChonk uses params.json + tekken.json instead of config.json.
        std::ifstream pf(fs::path(dir) / "params.json");
        std::stringstream pbuf;
        pbuf << pf.rdbuf();
        JsonVal pcfg;
        if (!pf || !JsonParser::try_parse_strict(pbuf.str(), pcfg) || pcfg.type != JsonVal::Object) return m;
        if (!pcfg.has("hybrid_layer_pattern") || !pcfg.has("moe")) return m;
        m.model_type = "nemochonk";
        m.format = hwpolicy::ModelFormat::Mxfp4;
        m.moe = true;
        known = true;
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
            if (ent.path().extension() == ".safetensors") m.weights_bytes += fs::file_size(ent.path(), ec);
        }
        const uint64_t vram_total = gpu.vram_bytes * static_cast<uint64_t>(std::max(0, gpu.count));
        const uint64_t usable = vram_total / 100ULL * 85ULL;
        if (vram_total > 0 && m.weights_bytes > usable) {
            m.expert_offload = true;
            m.cold_expert_bytes = m.weights_bytes - usable;
        }
        return m;
    }
    auto str_of = [](const JsonVal& v, const char* k) -> std::string {
        return v.has(k) && v.at(k).type == JsonVal::String ? v.at(k).as_str() : std::string();
    };
    m.model_type = str_of(cfg, "model_type");
    if (m.model_type.empty() && cfg.has("text_config") && cfg.at("text_config").type == JsonVal::Object) {
        m.model_type = str_of(cfg.at("text_config"), "model_type");
    }
    if (m.model_type.empty()) return m;
    known = true;

    std::string quant, quant_fmt, quant_algo;
    auto inspect_quant_obj = [&](const JsonVal& q) {
        if (q.type != JsonVal::Object) return;
        if (quant.empty()) quant = str_of(q, "quant_method");
        if (quant.empty()) quant = str_of(q, "quant_type");
        if (quant.empty() && q.has("language_model") && q.at("language_model").type == JsonVal::Object)
            quant = str_of(q.at("language_model"), "scheme");
        if (quant_algo.empty()) quant_algo = str_of(q, "quant_algo");
        if (quant_algo.empty() && q.has("quantization") && q.at("quantization").type == JsonVal::Object)
            quant_algo = str_of(q.at("quantization"), "quant_algo");
        if (quant_fmt.empty()) quant_fmt = str_of(q, "format");
    };
    for (const char* qname : {"quantization_config.json", "packed_quant_config.json", "hf_quant_config.json"}) {
        std::ifstream qf(fs::path(dir) / qname);
        if (!qf) continue;
        std::stringstream qb; qb << qf.rdbuf(); JsonVal q;
        if (JsonParser::try_parse_strict(qb.str(), q)) inspect_quant_obj(q);
    }
    if (cfg.has("quantization_config")) inspect_quant_obj(cfg.at("quantization_config"));
    if (cfg.has("text_config") && cfg.at("text_config").type == JsonVal::Object &&
        cfg.at("text_config").has("quantization_config")) {
        inspect_quant_obj(cfg.at("text_config").at("quantization_config"));
    }
    const hwpolicy::Engine eng = hwpolicy::engine_from_model_type(m.model_type);
    if (quant == "exl3") m.format = hwpolicy::ModelFormat::Exl3Mul1;
    else if (quant == "fp8") m.format = hwpolicy::ModelFormat::Fp8;
    else if (quant == "mxfp4") m.format = hwpolicy::ModelFormat::Mxfp4;
    else if (quant == "nvfp4" || quant_fmt.find("nvfp4") != std::string::npos ||
             quant_algo.find("NVFP4") != std::string::npos || quant_algo.find("nvfp4") != std::string::npos)
        m.format = hwpolicy::ModelFormat::Nvfp4;
    else if (quant == "fractional_q4" || quant.rfind("fractional_q4 ", 0) == 0 || quant == "int4" || quant == "qat_int4" ||
             (quant == "compressed-tensors" &&
              (quant_fmt.find("int") != std::string::npos || quant_fmt.find("pack-quantized") != std::string::npos))) {
        m.format = hwpolicy::ModelFormat::Int4;
    } else if (eng == hwpolicy::Engine::Qwen4Moe) {
        m.format = hwpolicy::ModelFormat::XeBit;   // non-EXL3 Qwen4 checkpoints are XeBit
    } else if (eng == hwpolicy::Engine::MuseGlimmer && quant.empty() && quant_algo.empty()) {
        std::string dt = str_of(cfg, "torch_dtype");
        if (dt.empty()) dt = str_of(cfg, "dtype");
        if (dt.empty() && cfg.has("text_config") && cfg.at("text_config").type == JsonVal::Object) {
            dt = str_of(cfg.at("text_config"), "torch_dtype");
            if (dt.empty()) dt = str_of(cfg.at("text_config"), "dtype");
        }
        if (dt == "bfloat16" || dt == "bf16") m.format = hwpolicy::ModelFormat::Bf16;
    }
    const bool moe_engine = (eng == hwpolicy::Engine::Qwen4Moe || eng == hwpolicy::Engine::DeepSeekV41 ||
                             eng == hwpolicy::Engine::GlmFlash || eng == hwpolicy::Engine::NemoChonk);
    m.moe = moe_engine || cfg.has("num_experts") || cfg.has("n_routed_experts") || cfg.has("num_local_experts");

    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (ent.path().extension() == ".safetensors") m.weights_bytes += fs::file_size(ent.path(), ec);
    }
    m.routed_expert_bytes = hwpolicy::scan_safetensors_expert_bytes(dir); m.ngram_sidecar_bytes = hwpolicy::ngram_sidecar_file_bytes(dir);
    const auto has_mtp = [](const JsonVal& v) {
        return v.type == JsonVal::Object && (v.has("mtp") || (v.has("mtp_num_hidden_layers") && v.at("mtp_num_hidden_layers").as_int() > 0));
    };
    m.embedded_mtp = has_mtp(cfg) || (cfg.has("text_config") && has_mtp(cfg.at("text_config")));
    const uint64_t vram_total = gpu.vram_bytes * static_cast<uint64_t>(std::max(0, gpu.count));
    const uint64_t usable = vram_total / 100ULL * 85ULL;   // keep ~15% of VRAM for KV, scratch and activations
    if (m.moe && vram_total > 0 && m.weights_bytes > usable) {
        m.expert_offload = true;
        m.cold_expert_bytes = m.weights_bytes - usable;
    }
    return m;
}

inline int nominal_gpu_gb(uint64_t vram_bytes) {
    if (vram_bytes == 0) return 0;
    static constexpr int sizes[] = {10, 12, 16, 24, 32, 48, 64};
    const double gib = (double)vram_bytes / 1073741824.0;
    int best = 0;
    double best_dist = 1e100;
    for (int s : sizes) {
        const double d = std::abs((double)s - gib);
        if (d < best_dist) { best_dist = d; best = s; }
    }
    return best;
}

// Informational mixed-rig topology recipe. `cards` uses Level Zero ordinals supplied by main;
// it deliberately does not infer anything from DRM card numbering.
inline void add_mixed_topology_check(Report& r, const std::vector<TopologyGpu>& cards) {
    if (cards.size() < 3) return;
    std::vector<TopologyGpu> ranked = topology_ranked(cards);
    const int strongest = nominal_gpu_gb(ranked[0].vram_bytes);
    const int weakest = nominal_gpu_gb(ranked.back().vram_bytes);
    if (strongest == 0 || weakest == 0 || strongest == weakest) return;
    size_t pair_end = 1;
    while (pair_end < ranked.size() && nominal_gpu_gb(ranked[pair_end].vram_bytes) == strongest) ++pair_end;
    if (pair_end < 2 || pair_end >= ranked.size()) return;   // need one matched pair plus at least one auxiliary card
    std::vector<int> pair;
    try {
        pair = select_devices(cards, {}, 2, true);   // prefer the matched mutual-P2P pair, not merely the first two ranked cards
    } catch (...) {
        return;
    }
    if (pair.size() != 2) return;
    const TopologyGpu& aux = ranked.back();
    uint64_t nominal = 0;
    for (const auto& g : cards) if (g.vram_bytes > 0) nominal += (uint64_t)nominal_gpu_gb(g.vram_bytes);
    const std::string pair_ids = topology_ids(pair);
    std::ostringstream detail;
    detail << "Nominal pooled capacity: " << nominal << " GB across " << cards.size() << " GPUs. "
           << "Keep the matched pair on the tensor-parallel endpoint and the auxiliary card free for a second serving lane.\n"
           << "A. Unified heterogeneous pipeline\n"
           << "  xe-serve serve --model \"$POOLED_MODEL\" --pp auto --devices all\n"
           << "B. Dual-server split fleet (run separately)\n"
           << "  xe-serve serve --model \"$FLAGSHIP_MODEL\" --tp 2 --devices " << pair_ids << " --port 8000\n"
           << "  xe-serve serve --model \"$CODING_MODEL\" --devices " << aux.index << " --port 8001";
    add_check(r, "gpu.mixed_topology", "gpu", Status::Pass,
              "Mixed GPU host: matched pair " + pair_ids + " plus auxiliary GPU " + std::to_string(aux.index),
              detail.str());
}

// Host topology for `serve --moe-cpu-cold auto`: CPU, memory and GPU facts from real /proc and /sys.
// The bandwidth probe runs only when `measure` is set, which the caller does when auto needs it.
inline hwpolicy::Topology detect_host_topology(bool measure_bandwidth, const std::string& sys_root = "/sys",
                                               const std::string& proc_root = "/proc") {
    hwpolicy::Topology t;
    t.cpu = hwpolicy::detect_cpu(proc_root, sys_root);
    t.mem = hwpolicy::detect_host_memory(proc_root, sys_root);
    t.gpu = gpu_topology(scan_intel_gpus(sys_root));
    if (measure_bandwidth && t.cpu.isa != hwpolicy::CpuIsa::Scalar && t.mem.budget > (3ULL << 30)) {
        t.measured_host_read_gbps = hwpolicy::measure_host_read_gbps(std::min(hwpolicy::cpu_cold_workers(t.cpu), 16));
    }
    return t;
}

inline Report collect_report(const Options& input_opts) {
    Options opt = input_opts;
    if (!opt.env_lookup) opt.env_lookup = [](const char* name) { return std::getenv(name); };
    if (!opt.memlock_probe) opt.memlock_probe = default_memlock_probe;
    if (!opt.group_probe) opt.group_probe = default_group_probe;
    if (!opt.level_zero_probe) opt.level_zero_probe = [] { return -1; };
    if (!opt.odirect_probe) {
        opt.odirect_probe = [](const std::string& dir, std::string& error) { return probe_odirect(fs::path(dir), error); };
    }
    if (!opt.access_probe) {
        opt.access_probe = [](const std::string& path) { return ::access(path.c_str(), R_OK | W_OK) == 0; };
    }

    // Without --models-dir the checkpoint's own directory decides the storage tier, link and fullness.
    if (opt.models_dir.empty() && !opt.model_dir.empty()) opt.models_dir = opt.model_dir;

    Report r;
    const std::string& sys = opt.roots.sys_root;
    const std::string& proc = opt.roots.proc_root;
    const std::string& dev = opt.roots.dev_root;

    std::error_code ec;
    const bool sysfs_drm = fs::is_directory(fs::path(sys) / "class" / "drm", ec);
    if (!sysfs_drm) {
        add_check(r, "drm.sysfs", "driver", Status::Fail,
                  "Linux DRM sysfs is not visible",
                  sys + "/class/drm is missing or unreadable; xe-serve cannot inspect GPU driver state here.",
                  "Run on the Linux host (not an unprivileged container), or bind-mount /sys and /dev/dri into the container.");
    }

    const std::vector<GpuSysInfo> gpus = scan_intel_gpus(sys);
    int battlemage_count = 0;
    int xe_igpu_count = 0;
    for (const auto& g : gpus) {
        if (g.battlemage) ++battlemage_count;
        if (g.xe_igpu) ++xe_igpu_count;
    }
    if (gpus.empty()) {
        add_check(r, "gpu.intel", "gpu", Status::Fail,
                  "No Intel GPU found in sysfs",
                  "No PCI device with vendor 0x8086 was found under " + sys + "/class/drm.",
                  "Check `lspci -nnk | grep -A3 -E 'VGA|3D|Display'` and enable the Arc GPU in BIOS/firmware.");
    } else if (battlemage_count == 0 && xe_igpu_count == 0) {
        add_check(r, "gpu.battlemage", "gpu", Status::Fail,
                  "Intel display hardware is present, but no supported Arc GPU was detected",
                  "xe-serve supports Arc B570/B580, Arc Pro B50/B60/B65/B70 (Xe2), and Lunar Lake / Panther Lake Xe2/Xe3 iGPUs.",
                  "Use a supported Intel Arc GPU, or run xe-serve on the host that has it installed.");
    } else if (battlemage_count == 0) {
        add_check(r, "gpu.xe_igpu", "gpu", Status::Pass,
                  std::to_string(xe_igpu_count) + " Intel Arc Xe2/Xe3 integrated GPU" + (xe_igpu_count == 1 ? "" : "s") + " detected (SPIR-V JIT / UMA)",
                  "Lunar Lake (lnl_m) / Panther Lake (ptl) PCI IDs are visible in sysfs; kernels compile via portable SPIR-V JIT.");
    } else {
        add_check(r, "gpu.battlemage", "gpu", Status::Pass,
                  std::to_string(battlemage_count) + " Intel Arc Battlemage GPU" + (battlemage_count == 1 ? "" : "s") + " detected",
                  "Battlemage PCI IDs are visible in sysfs.");
    }

    if (opt.topology_probe) {
        try {
            add_mixed_topology_check(r, opt.topology_probe());
        } catch (...) {
            // Topology recipes are informational; the hard Level Zero visibility check below remains authoritative.
        }
    }

    for (const auto& g : gpus) {
        if (!g.battlemage && !g.xe_igpu) continue;
        const std::string prefix = "gpu." + g.card;
        if (g.driver == "xe") {
            add_check(r, prefix + ".driver", "driver", Status::Pass,
                      g.card + " uses the xe kernel driver",
                      "The modern Intel xe DRM driver is bound to this Battlemage GPU.");
        } else if (g.driver == "i915") {
            add_check(r, prefix + ".driver", "driver", Status::Fail,
                      g.card + " is bound to i915 instead of xe",
                      "xe-serve expects the xe driver for Battlemage; i915 can leave compute/runtime behavior broken or degraded.",
                      "Boot Linux with the xe driver for this PCI ID, then verify `readlink /sys/class/drm/" + g.card + "/device/driver` ends in `/xe`.");
        } else {
            add_check(r, prefix + ".driver", "driver", Status::Fail,
                      g.card + " has no xe driver binding",
                      "Driver symlink missing or unexpected under " + (g.device_path / "driver").string() + ".",
                      "Install a current Linux kernel and Intel xe driver, reboot, then verify `readlink /sys/class/drm/" + g.card + "/device/driver`.");
        }

        const std::vector<std::string> connected = connected_connectors(sys, g.card);
        if (!connected.empty()) {
            std::string names;
            for (size_t i = 0; i < connected.size(); ++i) names += (i ? ", " : "") + connected[i];
            add_check(r, prefix + ".display", "performance", Status::Warn,
                      g.card + " has a display attached (" + names + ")",
                      "A desktop compositor on the inference Arc card can cut decode throughput nearly in half (issue #29).",
                      "Move the monitor cable to the iGPU/mainboard output, restart the compositor, then verify `cat /sys/class/drm/card*-*/status`.");
        } else if (!connector_state_known(sys, g.card)) {
            add_check(r, prefix + ".display", "performance", Status::Warn,
                      g.card + " display connector state is unavailable",
                      "No readable DRM connector status files were found for this card.",
                      "Run doctor on the host sysfs, or bind-mount /sys read-only into the container.");
        } else {
            add_check(r, prefix + ".display", "performance", Status::Pass,
                      g.card + " has no connected display output",
                      "The inference GPU is not driving a monitor.");
        }

        if (g.xe_igpu) continue;

        const PcieLink link = read_pcie_link(g.device_path);
        const std::string& cur_speed_s = link.cur_speed_s;
        const std::string& max_speed_s = link.max_speed_s;
        const int cur_width = link.cur_width;
        const int max_width = link.max_width;
        const double cur_speed = parse_link_speed(cur_speed_s);
        const double max_speed = parse_link_speed(max_speed_s);
        if (cur_speed <= 0.0 || max_speed <= 0.0 || cur_width <= 0 || max_width <= 0) {
            add_check(r, prefix + ".pcie", "pcie", Status::Warn,
                      g.card + " PCIe link state is unavailable",
                      "Missing current/max PCIe link speed or width in sysfs.",
                      "Run on the host and check `lspci -vv` for the Arc GPU's LnkCap versus LnkSta fields.");
        } else if (cur_speed < max_speed || cur_width < max_width) {
            std::ostringstream d;
            d << "Link is " << cur_speed_s << " x" << cur_width << " but the device supports "
              << max_speed_s << " x" << max_width << ".";
            add_check(r, prefix + ".pcie", "pcie", Status::Warn,
                      g.card + " is running below its maximum PCIe link rate",
                      d.str(),
                      "Move the card to the CPU x16 slot and enable the highest PCIe generation in BIOS, then compare LnkCap/LnkSta with `sudo lspci -vv`.");
        } else {
            std::ostringstream d;
            d << "Link is at maximum: " << cur_speed_s << " x" << cur_width << ".";
            add_check(r, prefix + ".pcie", "pcie", Status::Pass,
                      g.card + " PCIe link is at full speed and width", d.str());
        }

        uint64_t bar2 = 0;
        const bool have_bar2 = read_bar_size(g.device_path / "resource", 2, bar2);
        uint64_t vram_total = read_u64_file(g.device_path / "mem_info_vram_total");
        if (vram_total == 0) vram_total = read_u64_file(g.card_path / "mem_info_vram_total");
        constexpr uint64_t kRebarTrap = 256ULL * 1024ULL * 1024ULL;
        if (!have_bar2) {
            add_check(r, prefix + ".rebar", "pcie", Status::Warn,
                      g.card + " BAR size is unavailable",
                      "Could not read BAR2 from the PCI resource file.",
                      "Run on the host and inspect `cat /sys/class/drm/" + g.card + "/device/resource`.");
        } else if (bar2 <= kRebarTrap && (vram_total == 0 || vram_total > bar2)) {
            add_check(r, prefix + ".rebar", "pcie", Status::Warn,
                      g.card + " appears to have Resizable BAR disabled",
                      "BAR2 is only " + fmt_gib(bar2) + ", the classic <= 256 MiB ReBAR-off aperture.",
                      "Enable Above 4G Decoding and Resizable BAR in BIOS, then verify BAR2 covers VRAM with `cat /sys/class/drm/" + g.card + "/device/resource`.");
        } else {
            add_check(r, prefix + ".rebar", "pcie", Status::Pass,
                      g.card + " has a large Resizable BAR aperture",
                      "BAR2 exposes " + fmt_gib(bar2) + (vram_total ? (" of " + fmt_gib(vram_total) + " VRAM") : "") + ".");
        }

        uint64_t power_cap = 0;
        uint64_t power_max = 0;
        uint64_t max_temp_milli = 0;
        bool hwmon_seen = false;
        const fs::path hwmon_root = g.device_path / "hwmon";
        if (fs::is_directory(hwmon_root, ec)) {
            for (const auto& hm : fs::directory_iterator(hwmon_root, ec)) {
                const uint64_t cap = read_u64_file(hm.path() / "power1_cap");
                const uint64_t mx = read_u64_file(hm.path() / "power1_max");
                if (cap || mx) {
                    hwmon_seen = true;
                    power_cap = std::max(power_cap, cap);
                    power_max = std::max(power_max, mx);
                }
                for (const auto& f : fs::directory_iterator(hm.path(), ec)) {
                    const std::string fn = f.path().filename().string();
                    if (fn.rfind("temp", 0) == 0 && fn.size() > 6 && fn.compare(fn.size() - 6, 6, "_input") == 0) {
                        max_temp_milli = std::max(max_temp_milli, read_u64_file(f.path()));
                    }
                }
            }
        }
        if (!hwmon_seen) {
            add_check(r, prefix + ".power", "thermal", Status::Warn,
                      g.card + " power-cap telemetry is unavailable",
                      "No hwmon power1_cap/power1_max files were readable.",
                      "Run on the host and inspect `sensors` plus the GPU hwmon directory.");
        } else if (power_cap > 0 && power_max > 0 && power_cap * 100ULL < power_max * 90ULL) {
            add_check(r, prefix + ".power", "thermal", Status::Warn,
                      g.card + " power cap is below the rated maximum",
                      "power1_cap is " + std::to_string(power_cap / 1000000ULL) + " W while power1_max is " +
                          std::to_string(power_max / 1000000ULL) + " W.",
                      "Restore the rated power limit in your GPU/vendor utility or BIOS, then verify `cat /sys/class/drm/" + g.card + "/device/hwmon/hwmon*/power1_cap`.");
        } else {
            add_check(r, prefix + ".power", "thermal", Status::Pass,
                      g.card + " power cap is not throttled",
                      power_max ? ("power1_cap is at the rated maximum (" + std::to_string(power_max / 1000000ULL) + " W).")
                                : "Power telemetry is readable.");
        }
        if (max_temp_milli >= 85000) {
            add_check(r, prefix + ".temperature", "thermal", max_temp_milli >= 100000 ? Status::Fail : Status::Warn,
                      g.card + " is hot (" + std::to_string(max_temp_milli / 1000ULL) + " C)",
                      "High temperature can trigger clocks/power throttling before a benchmark even starts.",
                      "Improve case/GPU airflow or lower the power limit, then verify temperature with `sensors`.");
        } else if (max_temp_milli > 0) {
            add_check(r, prefix + ".temperature", "thermal", Status::Pass,
                      g.card + " temperature is below the throttling warning zone",
                      "Highest readable temperature input is " + std::to_string(max_temp_milli / 1000ULL) + " C.");
        }
    }

    // Render-node visibility and Linux group/permission trap.
    std::vector<fs::path> render_nodes;
    const fs::path dri = fs::path(dev) / "dri";
    if (fs::is_directory(dri, ec)) {
        for (const auto& ent : fs::directory_iterator(dri, ec)) {
            if (ent.path().filename().string().rfind("renderD", 0) == 0) render_nodes.push_back(ent.path());
        }
    }
    std::sort(render_nodes.begin(), render_nodes.end());
    int accessible_nodes = 0;
    std::string first_inaccessible;
    for (const auto& node : render_nodes) {
        if (opt.access_probe(node.string())) ++accessible_nodes;
        else if (first_inaccessible.empty()) first_inaccessible = node.string();
    }
    const std::vector<int> process_groups = opt.group_probe();
    const std::vector<int> rv_gids = render_video_gids(opt.roots.etc_root);
    bool in_render_video = false;
    for (int gid : rv_gids) {
        if (std::find(process_groups.begin(), process_groups.end(), gid) != process_groups.end()) in_render_video = true;
    }
    if (render_nodes.empty()) {
        add_check(r, "drm.render_nodes", "permissions", Status::Fail,
                  "No /dev/dri/renderD* nodes are visible",
                  "Level Zero cannot use an Intel GPU without a render node.",
                  "Expose the device with `--device /dev/dri` in containers, or install/enable the Intel xe driver on the host.");
    } else if (accessible_nodes == 0) {
        add_check(r, "drm.render_nodes", "permissions", Status::Fail,
                  "Render nodes exist but this user cannot read/write them",
                  "First inaccessible node: " + first_inaccessible +
                      (in_render_video ? "." : "; the current process is not in the render or video group."),
                  "sudo usermod -aG render,video $USER && newgrp render");
    } else if (accessible_nodes < static_cast<int>(render_nodes.size())) {
        add_check(r, "drm.render_nodes", "permissions", Status::Warn,
                  "Only some render nodes are accessible",
                  std::to_string(accessible_nodes) + " of " + std::to_string(render_nodes.size()) +
                      " render nodes are read/write accessible; first inaccessible node: " + first_inaccessible + ".",
                  "sudo usermod -aG render,video $USER && newgrp render");
    } else {
        add_check(r, "drm.render_nodes", "permissions", Status::Pass,
                  "All visible render nodes are read/write accessible",
                  std::to_string(render_nodes.size()) + " render node" + (render_nodes.size() == 1 ? "" : "s") +
                      (in_render_video ? " accessible through render/video group membership or ACLs." : " accessible (via ACLs, ownership, or group membership)."));
    }

    const int l0_count = opt.level_zero_probe();
    if (battlemage_count > 0 && l0_count >= 0) {
        if (l0_count == 0) {
            add_check(r, "level_zero.visibility", "runtime", Status::Fail,
                      "Level Zero sees no GPU although sysfs sees Battlemage hardware",
                      "This is usually a missing intel-level-zero-gpu/compute runtime or a render-node permission problem.",
                      "sudo apt-get install -y libze1 intel-level-zero-gpu intel-opencl-icd && sudo usermod -aG render,video $USER && newgrp render");
        } else if (l0_count < battlemage_count) {
            add_check(r, "level_zero.visibility", "runtime", Status::Warn,
                      "Level Zero sees fewer GPUs than sysfs",
                      "sysfs sees " + std::to_string(battlemage_count) + " Battlemage GPUs but Level Zero reports only " +
                          std::to_string(l0_count) + " GPU devices.",
                      "Check `xe-serve --list-devices`, render-node permissions, and container `/dev/dri` device exposure.");
        } else {
            add_check(r, "level_zero.visibility", "runtime", Status::Pass,
                      "Level Zero sees the Battlemage GPU inventory",
                      std::to_string(l0_count) + " Level-Zero GPU device" + (l0_count == 1 ? "" : "s") + " visible.");
        }
    }

    // Host memory and kernel virtual-memory limits.
    const Meminfo mi = read_meminfo(fs::path(proc) / "meminfo");
    if (mi.total == 0) {
        add_check(r, "host.meminfo", "memory", Status::Warn,
                  "Host memory information is unavailable",
                  proc + "/meminfo is missing or unreadable.",
                  "Run on the host or bind-mount /proc into the container.");
    } else {
        constexpr uint64_t k20Gib = 20ULL << 30;
        constexpr uint64_t k2Gib = 2ULL << 30;
        const Status st = mi.available < k2Gib ? Status::Fail : (mi.total < k20Gib ? Status::Warn : Status::Pass);
        std::string summary = "Host RAM inventory is healthy";
        if (st == Status::Warn) summary = "Host RAM is below the recommended 20 GiB floor";
        if (st == Status::Fail) summary = "Almost no host RAM is available";
        add_check(r, "host.memory", "memory", st, summary,
                  "MemTotal " + fmt_gib(mi.total, 1) + ", MemAvailable " + fmt_gib(mi.available, 1) +
                      ", SwapTotal " + fmt_gib(mi.swap_total, 1) + ". Large MoE/PLE setups need host RAM headroom.",
                  st == Status::Pass ? "" : "Close memory-heavy apps or add RAM; for 16 GB systems use the xe-serve quickstart 3-tier NVMe recipe.");
    }
    const uint64_t max_map_count = read_u64_file(fs::path(proc) / "sys" / "vm" / "max_map_count");
    if (max_map_count == 0) {
        add_check(r, "host.max_map_count", "memory", Status::Warn,
                  "vm.max_map_count is unavailable",
                  proc + "/sys/vm/max_map_count is missing or unreadable.",
                  "Run on the host or bind-mount /proc/sys into the container.");
    } else if (max_map_count < 262144) {
        add_check(r, "host.max_map_count", "memory", Status::Warn,
                  "vm.max_map_count is low for large mmap-heavy model serving",
                  "Current value is " + std::to_string(max_map_count) + "; large PLE/Engram/checkpoint mappings can exhaust the default 65530.",
                  "echo 'vm.max_map_count=1048576' | sudo tee /etc/sysctl.d/99-xe-serve.conf && sudo sysctl --system");
    } else {
        add_check(r, "host.max_map_count", "memory", Status::Pass,
                  "vm.max_map_count is sufficient",
                  "Current value is " + std::to_string(max_map_count) + ".");
    }
    const uint64_t memlock = opt.memlock_probe();
    constexpr uint64_t k1Gib = 1ULL << 30;
    if (memlock != UINT64_MAX && memlock < k1Gib) {
        add_check(r, "host.memlock", "memory", Status::Warn,
                  "RLIMIT_MEMLOCK is low for pinned host-memory tiers",
                  "Current memlock limit is " + fmt_gib(memlock) + "; pinned MoE host tiers and Level-Zero host allocations may fail or fall back.",
                  "ulimit -l unlimited");
    } else {
        add_check(r, "host.memlock", "memory", Status::Pass,
                  "memlock limit is sufficient",
                  memlock == UINT64_MAX ? "RLIMIT_MEMLOCK is unlimited." : "RLIMIT_MEMLOCK is " + fmt_gib(memlock) + ".");
    }
    if (mi.total > 0 && mi.total < (32ULL << 30) && mi.swap_total == 0) {
        add_check(r, "host.swap", "memory", Status::Warn,
                  "Low-RAM host has no swap safety net",
                  "A 16 GB-class host streaming experts/PLE tables has little protection against transient allocation spikes.",
                  "Configure a small swapfile or zram device in your distribution, then verify `swapon --show`.");
    }

    // Model storage tier, free space, and O_DIRECT capability.
    auto check_mount = [&](const std::string& path, const std::string& id) {
        std::string type;
        const auto source = mount_source_for_path(path, proc + "/mounts", &type);
        if (type != "zfs") return source;
        // st_blksize is an I/O hint, not a query of the dataset property.
        struct stat st {}; uint64_t bytes = 0;
        if (opt.block_size_probe) bytes = opt.block_size_probe(path);
#if !defined(_WIN32)
        else if (::stat(path.c_str(), &st) == 0 && st.st_blksize > 0) bytes = st.st_blksize;
#endif
        if (!bytes) return source;
        const bool large = bytes > 16384;
        add_check(r, id, "storage", large ? Status::Warn : Status::Pass,
                  large ? "Large ZFS blocks can amplify random PLE/Engram reads" : "ZFS block size is at most 16 KiB",
                  path + ": st_blksize=" + std::to_string(bytes) + " bytes.",
                  large ? "Check recordsize. Create a dedicated dataset with `zfs create -o recordsize=4K pool/ple` "
                          "and copy the table into it." : "");
        return source;
    };
    if (!opt.ngram_table.empty()) check_mount(opt.ngram_table, "storage.zfs_ngram");
    if (!opt.model_dir.empty() && opt.model_dir != opt.models_dir)
        check_mount(opt.model_dir, "storage.zfs_model");
    hwpolicy::StorageInfo storage_info;
    if (!opt.models_dir.empty()) {
        const fs::path anc = existing_ancestor(opt.models_dir);
        if (anc.empty()) {
            add_check(r, "storage.path", "storage", Status::Fail,
                      "Models directory has no existing ancestor",
                      "Cannot stat or classify " + opt.models_dir + ".",
                      "mkdir -p '" + opt.models_dir + "'");
        } else {
            struct statvfs vfs {};
            double free_gib = 0.0;
            if (opt.storage_free_probe) {
                free_gib = static_cast<double>(opt.storage_free_probe(anc.string())) / 1073741824.0;
            } else if (::statvfs(anc.string().c_str(), &vfs) == 0) {
                free_gib = static_cast<double>(vfs.f_bavail) * static_cast<double>(vfs.f_frsize) / 1073741824.0;
            }
            const std::string source = check_mount(anc.string(), "storage.zfs_recordsize");
            const std::string kind = classify_block_device(source, sys);
            storage_info.kind = kind == "nvme" ? hwpolicy::StorageKind::Nvme : kind == "ssd" ? hwpolicy::StorageKind::Ssd
                              : kind == "hdd" ? hwpolicy::StorageKind::Hdd : hwpolicy::StorageKind::Unknown;
            storage_info.free_gib = free_gib;
            read_nvme_link(source, sys, storage_info.nvme_gen, storage_info.nvme_width);
            if (opt.storage_total_probe) {
                const double total = static_cast<double>(opt.storage_total_probe(anc.string()));
                if (total > 0.0) storage_info.used_fraction = std::max(0.0, 1.0 - free_gib * 1073741824.0 / total);
            } else if (!opt.storage_free_probe && vfs.f_blocks > 0) {
                storage_info.used_fraction = 1.0 - static_cast<double>(vfs.f_bavail) / static_cast<double>(vfs.f_blocks);
            }
            std::ostringstream detail;
            detail << "Backing device " << (source.empty() ? "unknown" : source) << " classified as " << kind
                   << "; free space " << std::fixed << std::setprecision(1) << free_gib << " GiB.";
            if (kind == "hdd") {
                add_check(r, "storage.tier", "storage", Status::Warn,
                          "Models directory is on a rotational HDD",
                          detail.str() + " Expert/PLE streaming and first-token latency will be severely seek-bound.",
                          "Move the models directory to local NVMe storage and rerun `xe-serve doctor --models-dir <dir>`.");
            } else if (kind == "ssd") {
                add_check(r, "storage.tier", "storage", Status::Warn,
                          "Models directory is on SATA/SAS SSD rather than NVMe",
                          detail.str() + " SATA is a bottleneck for DeepSeek-V4.1 and 16 GB RAM MoE streaming.",
                          "Move the models directory to local NVMe storage, or keep more experts resident with `--moe-host-gb` after freeing RAM.");
            } else if (kind == "unknown") {
                add_check(r, "storage.tier", "storage", Status::Warn,
                          "Models directory storage tier is unknown",
                          detail.str(),
                          "Run on the host, or check the mount with `findmnt -T '" + opt.models_dir + "' -o SOURCE,FSTYPE,OPTIONS`.");
            } else {
                add_check(r, "storage.tier", "storage", Status::Pass,
                          "Models directory is on NVMe storage", detail.str());
            }
            if (free_gib > 0.0 && free_gib < 16.0) {
                add_check(r, "storage.free", "storage", Status::Fail,
                          "Models filesystem has less than 16 GiB free",
                          detail.str(),
                          "Free disk space or move the models directory, then verify with `df -h '" + opt.models_dir + "'`.");
            } else if (free_gib > 0.0 && free_gib < 64.0) {
                add_check(r, "storage.free", "storage", Status::Warn,
                          "Models filesystem has limited free space",
                          detail.str() + " Large EXL3/FP8 checkpoints, pack caches, and PLE tables can require tens of GiB.",
                          "Free disk space or move the models directory, then verify with `df -h '" + opt.models_dir + "'`.");
            } else if (free_gib >= 64.0) {
                add_check(r, "storage.free", "storage", Status::Pass,
                          "Models filesystem has ample free space", detail.str());
            } else {
                add_check(r, "storage.free", "storage", Status::Warn,
                          "Models filesystem free space is unavailable",
                          detail.str(),
                          "Verify free space with `df -h '" + opt.models_dir + "'`.");
            }
            if (fs::is_directory(fs::path(opt.models_dir), ec)) {
                std::string od_error;
                if (opt.odirect_probe(opt.models_dir, od_error)) {
                    add_check(r, "storage.odirect", "storage", Status::Pass,
                              "O_DIRECT aligned I/O works on the models filesystem",
                              "A 4096-byte aligned probe write succeeded and the temporary probe file was removed.");
                } else {
                    add_check(r, "storage.odirect", "storage", Status::Warn,
                              "O_DIRECT aligned I/O probe failed",
                              "Probe error: " + od_error + ". xe-serve has buffered fallbacks, but cold expert/PLE streaming loses the zero-bounce path.",
                              "Use ext4/xfs/btrfs on local NVMe for the models directory, then rerun `xe-serve doctor --models-dir '" + opt.models_dir + "'`.");
                }
            }
        }
    }

    // Kernel pack completeness and integrity.
    const std::vector<std::string> required = required_kernel_files();
    if (opt.kernel_dir.empty()) {
        add_check(r, "kernels.path", "kernels", Status::Warn,
                  "No kernel directory was resolved",
                  "Pass --kernels <dir> or run from an xe-serve checkout/installation.",
                  "xe-serve doctor --kernels /path/to/kernels");
    } else if (!fs::is_directory(opt.kernel_dir, ec)) {
        add_check(r, "kernels.path", "kernels", Status::Fail,
                  "Kernel directory does not exist",
                  opt.kernel_dir,
                  "./install.sh --install-bin");
    } else {
        std::vector<std::string> missing;
        std::vector<std::string> empty;
        for (const std::string& file : required) {
            const fs::path p = fs::path(opt.kernel_dir) / file;
            if (!fs::is_regular_file(p, ec)) missing.push_back(file);
            else if (fs::file_size(p, ec) == 0) empty.push_back(file);
        }
        if (!missing.empty() || !empty.empty()) {
            std::string what;
            if (!missing.empty()) what += std::to_string(missing.size()) + " missing (first " + missing[0] + ")";
            if (!empty.empty()) what += (what.empty() ? "" : ", ") + std::to_string(empty.size()) + " empty/corrupt (first " + empty[0] + ")";
            add_check(r, "kernels.pack", "kernels", Status::Fail,
                      "Kernel pack is incomplete or corrupted",
                      what + "; this checkout requires " + std::to_string(required.size()) + " files across " +
                          std::to_string(required_kernel_stems().size()) + " modules (bmg_g21, bmg_g31, SPIR-V).",
                      "./install.sh --install-bin");
        } else {
            fs::path manifest = fs::path(opt.kernel_dir) / "SHA256SUMS";
            fs::path manifest_base = opt.kernel_dir;
            bool strip_kernels_prefix = false;
            if (!fs::is_regular_file(manifest, ec)) {
                manifest = fs::path(opt.kernel_dir).parent_path() / "SHA256SUMS";
                manifest_base = fs::path(opt.kernel_dir).parent_path();
                strip_kernels_prefix = true;
            }
            if (!fs::is_regular_file(manifest, ec)) {
                add_check(r, "kernels.pack", "kernels", Status::Pass,
                          "All " + std::to_string(required.size()) + " required kernel-pack files are present and non-empty",
                          "No SHA256SUMS manifest is installed next to this kernel directory, so integrity verification is limited to presence and non-zero size.");
            } else {
                std::ifstream mf(manifest);
                std::vector<std::string> mismatched;
                std::vector<std::string> absent_manifest_entries;
                std::vector<std::string> unreadable;
                std::string line;
                int verified = 0;
                std::vector<std::string> entries;
                while (std::getline(mf, line)) entries.push_back(line);
                for (const std::string& file : required) {
                    std::string want;
                    const std::string release_rel = "kernels/" + file;
                    for (const std::string& entry : entries) {
                        if (entry.size() < 66) continue;
                        std::string ep = trim(entry.substr(64));
                        if (!ep.empty() && ep[0] == '*') ep.erase(ep.begin());
                        if (ep == file || (strip_kernels_prefix && ep == release_rel)) {
                            want = entry.substr(0, 64);
                            break;
                        }
                    }
                    if (want.empty()) {
                        absent_manifest_entries.push_back(file);
                        continue;
                    }
                    bool ok = false;
                    const std::string got = sha256_hex_file(fs::path(opt.kernel_dir) / file, &ok);
                    if (!ok) unreadable.push_back(file);
                    else if (got != want) mismatched.push_back(file);
                    else ++verified;
                }
                if (!mismatched.empty() || !absent_manifest_entries.empty() || !unreadable.empty()) {
                    std::string d;
                    if (!mismatched.empty()) d += std::to_string(mismatched.size()) + " SHA-256 mismatches (first " + mismatched[0] + ")";
                    if (!absent_manifest_entries.empty()) d += (d.empty() ? "" : ", ") + std::to_string(absent_manifest_entries.size()) + " entries missing from SHA256SUMS";
                    if (!unreadable.empty()) d += (d.empty() ? "" : ", ") + std::to_string(unreadable.size()) + " unreadable files";
                    add_check(r, "kernels.pack", "kernels", Status::Fail,
                              "Kernel pack SHA-256 integrity check failed",
                              d + ".",
                              "./install.sh --install-bin");
                } else {
                    add_check(r, "kernels.pack", "kernels", Status::Pass,
                              "All " + std::to_string(required.size()) + " required kernel-pack files match SHA256SUMS",
                              "Verified " + std::to_string(verified) + " files (bmg_g21, bmg_g31, SPIR-V) against " + manifest.string() + ".");
                }
            }
        }
    }

    // Hardware policy: CPU, host memory tier, storage link, --moe-cpu-cold decision, recommended command.
    {
        hwpolicy::Topology& topo = r.policy.topology;
        topo.cpu = hwpolicy::detect_cpu(proc, sys);
        topo.mem = hwpolicy::detect_host_memory(proc, sys);
        topo.gpu = gpu_topology(gpus);
        topo.gpu.count = (opt.topology_gpu_count_override > 0 && topo.gpu.count > opt.topology_gpu_count_override) ? opt.topology_gpu_count_override : topo.gpu.count; topo.gpu.vram_bytes = opt.topology_vram_bytes_override > 0 ? opt.topology_vram_bytes_override : topo.gpu.vram_bytes;
        topo.storage = storage_info;

        std::ostringstream cpu_line;
        cpu_line << hwpolicy::cpu_isa_name(topo.cpu.isa) << ", " << hwpolicy::cpu_cold_workers(topo.cpu) << " physical cores"
                 << " (" << topo.cpu.logical_cores << " threads)";
        if (topo.cpu.l3_bytes) cpu_line << ", L3 " << (topo.cpu.l3_bytes >> 20) << " MiB";
        if (topo.cpu.logical_cores == 0) {
            add_check(r, "cpu.isa", "cpu", Status::Pass, "CPU details are not visible",
                      proc + "/cpuinfo is missing or unreadable; --moe-cpu-cold auto keeps PCIe BCS.");
        } else if (topo.cpu.isa == hwpolicy::CpuIsa::Scalar) {
            add_check(r, "cpu.isa", "cpu", Status::Warn, "CPU has no AVX2+FMA (" + cpu_line.str() + ")",
                      "CPU-cold expert decode needs AVX2+FMA to beat PCIe; cold experts stay on PCIe BCS.",
                      "Run on an AVX2-or-newer x86-64 host to use --moe-cpu-cold.");
        } else {
            add_check(r, "cpu.isa", "cpu", Status::Pass, "CPU: " + cpu_line.str(),
                      std::string("CPU-cold kernels run the ") + hwpolicy::cpu_isa_name(topo.cpu.isa) + " path.");
        }

        if (topo.cpu.logical_cores > 0 && topo.cpu.isa != hwpolicy::CpuIsa::Scalar && topo.mem.budget > (3ULL << 30)) {
            HostReadProbe probe = opt.host_read_probe ? opt.host_read_probe : HostReadProbe([](int n) { return hwpolicy::measure_host_read_gbps(n); });
            topo.measured_host_read_gbps = probe(std::min(hwpolicy::cpu_cold_workers(topo.cpu), 16));
        }
        if (topo.measured_host_read_gbps > 0.0) {
            add_check(r, "host.memory_tier", "memory", Status::Pass,
                      "Host memory reads at " + hwpolicy::fmt1(topo.measured_host_read_gbps) + " GB/s (" +
                          hwpolicy::host_memory_tier_name(topo.measured_host_read_gbps) + ")",
                      "Measured with a short streaming read; bounds how fast the CPU can serve cold experts."
                      + (topo.mem.cgroup_limit ? " cgroup limit " + fmt_gib(topo.mem.cgroup_limit, 1) + " caps the usable budget at " + fmt_gib(topo.mem.budget, 1) + "." : std::string()));
        }

        bool profile_known = false;
        hwpolicy::ModelProfile profile;
        if (!opt.model_dir.empty()) {
            profile = load_model_profile(opt.model_dir, topo.gpu, profile_known);
            if (!profile_known) {
                add_check(r, "model.profile", "policy", Status::Warn, "Model directory has no readable config.json model_type",
                          opt.model_dir + "; the default Qwen4-35B-A3B EXL3 pick is assumed.",
                          "Pass --model <dir> with a Hugging Face style config.json.");
            }
        }
        if (!profile_known) {
            profile = hwpolicy::ModelProfile{};
            profile.model_type = "qwen4_moe";
            profile.format = hwpolicy::ModelFormat::Exl3Mul1;
            profile.moe = true;
            profile.weights_bytes = 18457868329ULL;   // Qwen4-35B-A3B EXL3 4.17, 17.19 GiB
            const uint64_t vram_total = topo.gpu.vram_bytes * static_cast<uint64_t>(std::max(0, topo.gpu.count));
            const uint64_t usable = vram_total / 100ULL * 85ULL;
            if (vram_total > 0 && profile.weights_bytes > usable) {
                profile.expert_offload = true;
                profile.cold_expert_bytes = profile.weights_bytes - usable;
            }
        }
        r.policy.model = profile;
        r.policy.model_known = profile_known;

        hwpolicy::CpuColdRequest req = hwpolicy::CpuColdRequest::Auto;
        (void)hwpolicy::parse_cpu_cold_request(opt.cpu_cold_request, req);
        r.policy.cpu_cold = hwpolicy::resolve_cpu_cold(req, topo, profile);
        const hwpolicy::Decision& dec = r.policy.cpu_cold;
        {
            std::ostringstream d;
            d << dec.reason << " Format support: " << hwpolicy::support_name(dec.format.support) << " (" << dec.format.reason << ").";
            for (const auto& a : dec.rejected) d << " Rejected " << a.policy << ": " << a.rejected_because << ".";
            if (dec.error) {
                add_check(r, "cpu_cold.policy", "policy", Status::Fail, "--moe-cpu-cold on cannot run on this model/hardware",
                          d.str(), "Use --moe-cpu-cold auto (keeps PCIe BCS) or off.");
            } else {
                add_check(r, "cpu_cold.policy", "policy", Status::Pass,
                          std::string("--moe-cpu-cold ") + hwpolicy::cpu_cold_request_name(req) + " -> " + dec.policy +
                              (profile_known ? "" : " (default Qwen4-35B-A3B EXL3 assumed)"),
                          d.str());
            }
        }

        const double weights_gib = static_cast<double>(profile.weights_bytes) / 1073741824.0;
        const double cold_gib = static_cast<double>(profile.cold_expert_bytes) / 1073741824.0;
        // The storage advisories matter once the checkpoint or its offloaded experts exceed 100 GiB.
        const double offload_gib = (cold_gib > 100.0 || weights_gib <= 100.0) ? cold_gib : weights_gib;
        if (storage_info.kind == hwpolicy::StorageKind::Nvme && storage_info.nvme_gen > 0) {
            const double roof = hwpolicy::nvme_read_roof_gbps(storage_info.nvme_gen, storage_info.nvme_width);
            const std::string link = "PCIe Gen" + std::to_string(storage_info.nvme_gen) + " x" + std::to_string(storage_info.nvme_width);
            if (storage_info.nvme_gen <= 3 && offload_gib > 100.0) {
                add_check(r, "storage.nvme_link", "storage", Status::Warn,
                          "Models NVMe link is " + link + " (about " + hwpolicy::fmt1(roof) + " GB/s reads)",
                          "This model offloads about " + std::to_string(static_cast<int>(offload_gib)) +
                              " GiB of experts, so cold-expert misses are NVMe-bound; a Gen4 drive reads about 6.5 GB/s.",
                          "Move the models directory to a Gen4 NVMe drive, or raise --moe-host-gb to keep more experts in RAM.");
            } else {
                add_check(r, "storage.nvme_link", "storage", Status::Pass,
                          "Models NVMe link is " + link + " (about " + hwpolicy::fmt1(roof) + " GB/s reads)",
                          "Read roofline for cold-expert misses.");
            }
        }
        if (storage_info.used_fraction > 0.0) {
            const int pct = static_cast<int>(std::lround(storage_info.used_fraction * 100.0));
            if (storage_info.used_fraction > 0.90 && offload_gib > 100.0) {
                add_check(r, "storage.fullness", "storage", Status::Warn,
                          "Models filesystem is " + std::to_string(pct) + "% full",
                          "A nearly full SSD slows sustained random reads, and this model offloads about " +
                              std::to_string(static_cast<int>(offload_gib)) + " GiB of experts.",
                          "Free space until the drive is below 90% used, then rerun `xe-serve doctor --models-dir '" + opt.models_dir + "'`.");
            } else {
                add_check(r, "storage.fullness", "storage", Status::Pass,
                          "Models filesystem is " + std::to_string(pct) + "% full", "Enough headroom for sustained reads.");
            }
        }

        if (topo.gpu.count > 0) {
            r.policy.recommendation = hwpolicy::recommend(topo, profile, dec);
            const hwpolicy::Recommendation& rec = r.policy.recommendation;
            std::ostringstream d;
            d << rec.command;
            for (const auto& n : rec.notes) d << " Note: " << n;
            add_check(r, "recommend.command", "recommend", Status::Pass,
                      "Recommended: " + rec.model + " " + rec.quant + " on " + std::to_string(topo.gpu.count) + "x " + topo.gpu.arch +
                          " " + std::to_string(hwpolicy::gib(topo.gpu.vram_bytes)) + " GiB, " +
                          std::to_string(hwpolicy::gib(topo.mem.total)) + " GiB RAM",
                      d.str());
        }
    }

    r.exit_code = r.fail_count > 0 ? 1 : 0;
    return r;
}

// ---- output --------------------------------------------------------------------------------------------

inline std::string jnum(double v) {
    char b[48];
    std::snprintf(b, sizeof(b), "%.2f", v);
    return b;
}

inline std::string json_str_array(const std::vector<std::string>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) out += (i ? ", " : "") + json_escape(v[i]);
    return out + "]";
}

// Additive objects next to the v1 checks: hardware facts, the --moe-cpu-cold decision, the launch command.
inline std::string policy_json(const PolicyReport& p) {
    const hwpolicy::Topology& t = p.topology;
    const hwpolicy::Decision& d = p.cpu_cold;
    const hwpolicy::Recommendation& rec = p.recommendation;
    auto gib_d = [](uint64_t b) { return jnum(static_cast<double>(b) / 1073741824.0); };
    std::string o;
    o += "  \"hardware\": {\n";
    o += "    \"cpu\": {\"isa\": " + json_escape(hwpolicy::cpu_isa_name(t.cpu.isa)) +
         ", \"cpu_cold_kernel_isa\": " + json_escape(hwpolicy::cpu_isa_name(t.cpu.isa)) +
         ", \"logical_cores\": " + std::to_string(t.cpu.logical_cores) +
         ", \"physical_cores\": " + std::to_string(t.cpu.physical_cores) +
         ", \"l3_mib\": " + std::to_string(t.cpu.l3_bytes >> 20) + "},\n";
    o += "    \"memory\": {\"total_gib\": " + gib_d(t.mem.total) + ", \"available_gib\": " + gib_d(t.mem.available) +
         ", \"cgroup_limit_gib\": " + gib_d(t.mem.cgroup_limit) + ", \"budget_gib\": " + gib_d(t.mem.budget) +
         ", \"measured_read_gbps\": " + jnum(t.measured_host_read_gbps) +
         ", \"tier\": " + json_escape(hwpolicy::host_memory_tier_name(t.measured_host_read_gbps)) + "},\n";
    o += "    \"gpu\": {\"count\": " + std::to_string(t.gpu.count) + ", \"arch\": " + json_escape(t.gpu.arch) +
         ", \"vram_gib\": " + gib_d(t.gpu.vram_bytes) +
         ", \"pcie_gen\": " + std::to_string(hwpolicy::pcie_gen_from_gt_s(t.gpu.pcie_gt_s)) +
         ", \"pcie_width\": " + std::to_string(t.gpu.pcie_width) +
         ", \"pcie_bcs_gbps\": " + jnum(hwpolicy::pcie_bcs_gbps(t.gpu)) +
         ", \"bcs_copy_engine\": " + (t.gpu.bcs_copy_engine ? "true" : "false") +
         ", \"p2p\": " + (t.gpu.p2p_verified ? "\"verified\"" : "\"unverified\"") + "},\n";
    o += "    \"storage\": {\"kind\": " + json_escape(hwpolicy::storage_kind_name(t.storage.kind)) +
         ", \"nvme_gen\": " + std::to_string(t.storage.nvme_gen) + ", \"nvme_width\": " + std::to_string(t.storage.nvme_width) +
         ", \"read_roof_gbps\": " + jnum(hwpolicy::nvme_read_roof_gbps(t.storage.nvme_gen, t.storage.nvme_width)) +
         ", \"used_percent\": " + jnum(t.storage.used_fraction * 100.0) + ", \"free_gib\": " + jnum(t.storage.free_gib) + "}\n";
    o += "  },\n";
    o += "  \"model\": {\"known\": " + std::string(p.model_known ? "true" : "false") +
         ", \"model_type\": " + json_escape(p.model.model_type) +
         ", \"format\": " + json_escape(hwpolicy::model_format_name(p.model.format)) +
         ", \"weights_gib\": " + gib_d(p.model.weights_bytes) +
         ", \"cold_expert_gib\": " + gib_d(p.model.cold_expert_bytes) + "},\n";
    o += "  \"cpu_cold\": {\"requested\": " + json_escape(hwpolicy::cpu_cold_request_name(d.requested)) +
         ", \"enabled\": " + (d.enabled ? "true" : "false") +
         ", \"error\": " + (d.error ? "true" : "false") +
         ", \"policy\": " + json_escape(d.policy) +
         ", \"reason\": " + json_escape(d.reason) +
         ", \"env\": " + json_escape(d.env_value) +
         ", \"format_support\": " + json_escape(hwpolicy::support_name(d.format.support)) +
         ", \"format_reason\": " + json_escape(d.format.reason) +
         ", \"cpu_gbps\": " + jnum(d.cpu_gbps) + ", \"pcie_bcs_gbps\": " + jnum(d.pcie_bcs_gbps) +
         ", \"bandwidth_source\": " + json_escape(d.bandwidth_source) + ", \"rejected\": [";
    for (size_t i = 0; i < d.rejected.size(); ++i) {
        o += std::string(i ? ", " : "") + "{\"policy\": " + json_escape(d.rejected[i].policy) +
             ", \"because\": " + json_escape(d.rejected[i].rejected_because) + "}";
    }
    o += "]},\n";
    o += "  \"recommendation\": {\"profile\": " + json_escape(rec.profile) + ", \"model\": " + json_escape(rec.model) +
         ", \"quant\": " + json_escape(rec.quant) + ", \"command\": " + json_escape(rec.command) +
         ", \"notes\": " + json_str_array(rec.notes) + "},\n";
    return o;
}

inline std::string report_json(const Report& r) {
    std::string out;
    out.reserve(4096 + r.checks.size() * 384);
    out += "{\n";
    out += "  \"schema\": \"xe-serve.doctor.v1\",\n";
    out += "  \"version\": \"" XE_SERVE_VERSION "\",\n";
    out += "  \"summary\": {\"pass\": " + std::to_string(r.pass_count) +
           ", \"warn\": " + std::to_string(r.warn_count) +
           ", \"fail\": " + std::to_string(r.fail_count) +
           ", \"exit_code\": " + std::to_string(r.exit_code) + "},\n";
    out += policy_json(r.policy);
    out += "  \"checks\": [\n";
    for (size_t i = 0; i < r.checks.size(); ++i) {
        const Check& c = r.checks[i];
        out += "    {\"id\": " + json_escape(c.id) +
               ", \"category\": " + json_escape(c.category) +
               ", \"status\": \"" + std::string(status_name(c.status)) + "\"" +
               ", \"summary\": " + json_escape(c.summary) +
               ", \"detail\": " + json_escape(c.detail) +
               ", \"fix\": " + json_escape(c.fix) + "}";
        out += (i + 1 == r.checks.size()) ? "\n" : ",\n";
    }
    out += "  ]\n";
    out += "}\n";
    return out;
}

inline std::string report_human(const Report& r, bool color) {
    auto badge = [&](Status s) -> std::string {
        const char* plain = s == Status::Pass ? "PASS" : s == Status::Warn ? "WARN" : "FAIL";
        if (!color) return plain;
        const char* code = s == Status::Pass ? "\033[32m" : s == Status::Warn ? "\033[33m" : "\033[31m";
        return std::string(code) + plain + "\033[0m";
    };
    std::string out;
    out += "xe-serve doctor " XE_SERVE_VERSION " — Intel Arc Battlemage setup diagnostics\n\n";
    std::vector<std::string> categories;
    for (const Check& c : r.checks) {
        if (std::find(categories.begin(), categories.end(), c.category) == categories.end()) categories.push_back(c.category);
    }
    bool first = true;
    for (const std::string& cat : categories) {
        if (!first) out.push_back('\n');
        first = false;
        out += cat;
        out += "\n";
        for (const Check& c : r.checks) {
            if (c.category != cat) continue;
            out += "  [" + badge(c.status) + "] " + c.summary + "\n";
            if (!c.detail.empty()) out += "       " + c.detail + "\n";
            if (!c.fix.empty() && c.status != Status::Pass) out += "       fix: " + c.fix + "\n";
        }
    }
    if (!r.policy.recommendation.command.empty()) {
        out += "\nrecommended command:\n  " + r.policy.recommendation.command + "\n";
    }
    out += "\nsummary: " + std::to_string(r.pass_count) + " pass, " +
           std::to_string(r.warn_count) + " warn, " + std::to_string(r.fail_count) +
           " fail; exit " + std::to_string(r.exit_code) + "\n";
    return out;
}

inline std::string usage() {
    return "Usage: xe-serve doctor [--json] [--kernels <dir>] [--models-dir <dir>] [--model <dir>] [--ngram-table <path>]\n"
           "                       [--moe-cpu-cold auto|on|off] [--no-color]\n"
           "\n"
           "Diagnoses Intel Arc Battlemage Linux setup pitfalls: xe/i915 driver binding,\n"
           "render-node permissions, displays attached to the inference GPU (#29), PCIe link\n"
           "and Resizable BAR, power/thermal caps, host RAM/mmap/memlock hazards, model-disk\n"
           "tier/free space/O_DIRECT, and the xe-serve kernel pack. It also reports CPU ISA,\n"
           "cores, L3, host memory bandwidth, NVMe link generation, the --moe-cpu-cold decision and the\n"
           "recommended launch command for this GPU x RAM x CPU (--model <dir> tailors it to a checkpoint).\n"
           "Exit code is 1 when any check fails, otherwise 0 (warnings included).\n";
}

inline std::string resolve_kernel_dir(const std::string& requested) {
    if (!requested.empty()) return requested;
    std::error_code ec;
    if (fs::is_directory("kernels", ec)) return "kernels";
    char exe_buf[4096];
    const ssize_t len = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (len > 0) {
        exe_buf[len] = '\0';
        const fs::path exe_dir = fs::path(exe_buf).parent_path();
        if (fs::is_directory(exe_dir / "kernels", ec)) return (exe_dir / "kernels").string();
        if (fs::is_directory(exe_dir.parent_path() / "kernels", ec)) return (exe_dir.parent_path() / "kernels").string();
    }
    return {};
}

inline bool env_no_color(const EnvLookup& env) {
    const char* no_color = env ? env("NO_COLOR") : std::getenv("NO_COLOR");
    return no_color != nullptr;
}

inline int run_doctor_subcommand(int argc, char** argv, const LevelZeroProbe& level_zero_probe,
                                 std::string* captured_out = nullptr, std::string* captured_err = nullptr,
                                 const TopologyProbe& topology_probe = {}) {
    auto emit_out = [&](const std::string& s) {
        if (captured_out) *captured_out += s;
        else { std::fputs(s.c_str(), stdout); std::fflush(stdout); }
    };
    auto emit_err = [&](const std::string& s) {
        if (captured_err) *captured_err += s;
        else { std::fputs(s.c_str(), stderr); std::fflush(stderr); }
    };

    Options opt;
    bool no_color = false;
    std::string kernel_arg;
    try {
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                emit_out(usage());
                return 0;
            } else if (a == "--json") {
                opt.json = true;
            } else if (a == "--no-color") {
                no_color = true;
            } else if (a == "--kernels") {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for --kernels");
                kernel_arg = argv[++i];
            } else if (a == "--models-dir") {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for --models-dir");
                opt.models_dir = argv[++i];
            } else if (a == "--ngram-table") {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for --ngram-table");
                opt.ngram_table = argv[++i];
            } else if (a == "--model") {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for --model");
                opt.model_dir = argv[++i];
            } else if (a == "--moe-cpu-cold") {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for --moe-cpu-cold");
                opt.cpu_cold_request = argv[++i];
                hwpolicy::CpuColdRequest parsed;
                if (!hwpolicy::parse_cpu_cold_request(opt.cpu_cold_request, parsed)) {
                    throw std::runtime_error("--moe-cpu-cold must be auto, on, or off (got '" + opt.cpu_cold_request + "')");
                }
            } else {
                throw std::runtime_error("Unknown option for doctor: " + a);
            }
        }
    } catch (const std::exception& e) {
        emit_err(std::string("Error: ") + e.what() + "\n\n" + usage());
        return 1;
    }

    opt.kernel_dir = resolve_kernel_dir(kernel_arg);
    opt.level_zero_probe = level_zero_probe;
    opt.topology_probe = topology_probe;
    opt.color = !no_color && !env_no_color(opt.env_lookup) && ::isatty(STDOUT_FILENO) != 0;
    const Report report = collect_report(opt);
    emit_out(opt.json ? report_json(report) : report_human(report, opt.color));
    return report.exit_code;
}

} // namespace xe2::doctor
