// SPDX-License-Identifier: Apache-2.0
// Wave 6 Phase-0 proposal: truthful PCIe link telemetry through parent root ports.
#pragma once

#include <cerrno>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace xe2::pcie {

namespace fs = std::filesystem;

enum class LinkSource {
    Missing = 0,
    Endpoint = 1,
    ParentBridge = 2,
    EndpointSentinelUnresolved = 3,
};

struct LinkTelemetry {
    fs::path device_path;
    fs::path selected_path;
    LinkSource source = LinkSource::Missing;
    std::string speed_text;
    std::string width_text;
    double gt_per_s = 0.0;
    int lanes = 0;
    int generation = 0;
    double payload_gbps_per_direction = 0.0;
    double payload_gbps_bidirectional = 0.0;
    bool endpoint_sentinel_seen = false;
    int parent_depth = 0;

    bool valid() const noexcept { return gt_per_s > 0.0 && lanes > 0 && generation > 0; }
};

inline std::string trim_copy(std::string s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

inline std::optional<std::string> read_one_line_file(const fs::path& file) {
    std::ifstream in(file, std::ios::in | std::ios::binary);
    if (!in) return std::nullopt;
    std::string line;
    if (!std::getline(in, line)) return std::nullopt;
    line = trim_copy(line);
    if (line.empty()) return std::nullopt;
    return line;
}

inline bool parse_link_speed_gtps(std::string_view text, double& out) noexcept {
    out = 0.0;
    if (text.empty()) return false;
    const auto pos = text.find(" GT/s");
    if (pos == std::string_view::npos || pos == 0) return false;
    // Linux sysfs commonly prints "16.0 GT/s PCIe"; accept exactly that optional suffix.
    // Every other byte after the unit is malformed telemetry and must fail closed.
    const size_t unit_end = pos + 5;
    if (unit_end != text.size() && text.substr(unit_end) != " PCIe") return false;
    const std::string num(text.substr(0, pos));
    double v = 0.0;
    const char* b = num.data();
    const char* e = num.data() + num.size();
    const auto r = std::from_chars(b, e, v);
    if (r.ec != std::errc{} || r.ptr != e || !(v > 0.0) || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool parse_link_width_lanes(std::string_view text, int& out) noexcept {
    out = 0;
    // Linux sysfs normally writes a bare integer ("8"), while a few test fixtures and
    // human-authored dumps use the conventional "x8" spelling. Accept both, reject suffixes.
    if (text.empty()) return false;
    size_t offset = 0;
    if (text[0] == 'x' || text[0] == 'X') offset = 1;
    if (offset >= text.size()) return false;
    int v = 0;
    const char* b = text.data() + offset;
    const char* e = text.data() + text.size();
    const auto r = std::from_chars(b, e, v);
    if (r.ec != std::errc{} || r.ptr != e || v < 1 || v > 64) return false;
    out = v;
    return true;
}

// The childless Battlemage endpoint commonly exposes this power-management stub while
// the parent root port exposes the negotiated physical link. It is not a valid x1 link.
inline bool is_battlemage_endpoint_sentinel(double gtps, int lanes) noexcept {
    return lanes == 1 && gtps > 0.0 && gtps <= 2.55;
}

inline int pcie_generation_from_gtps(double gtps) noexcept {
    if (gtps >= 31.5 && gtps < 63.0) return 5;
    if (gtps >= 15.5 && gtps < 31.5) return 4;
    if (gtps >= 7.5 && gtps < 15.5) return 3;
    if (gtps >= 4.5 && gtps < 7.5) return 2;
    if (gtps > 0.0 && gtps < 4.5) return 1;
    if (gtps >= 63.0) return 6;
    return 0;
}

// One-direction payload bandwidth in decimal GB/s. PCIe generations up to 5 use
// 128b/130b or 8b/10b line encoding; 2.5/5.0/8.0 GT/s use 8/10 and 16/32 GT/s use 128/130.
inline double pcie_payload_gbps_per_direction(double gtps, int lanes) noexcept {
    if (!(gtps > 0.0) || lanes <= 0) return 0.0;
    const double coding = (gtps >= 7.5) ? (128.0 / 130.0) : 0.8;
    return gtps * static_cast<double>(lanes) * coding / 8.0;
}

inline double pcie_payload_gbps_bidirectional(double gtps, int lanes) noexcept {
    return 2.0 * pcie_payload_gbps_per_direction(gtps, lanes);
}

inline bool looks_like_pci_function_dir(const fs::path& p) {
    const std::string n = p.filename().string();
    // 0000:00:00.0 (or domain-prefixed equivalent): 4 hex, colon, 2 hex, colon, 2 hex, dot, 1 hex.
    if (n.size() != 12) return false;
    auto hex = [](char c) noexcept {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    };
    for (size_t i = 0; i < n.size(); ++i) {
        if (i == 4 || i == 7) {
            if (n[i] != ':') return false;
        } else if (i == 10) {
            if (n[i] != '.') return false;
        } else if (!hex(n[i])) return false;
    }
    return true;
}

struct NodeRead {
    bool has_speed = false;
    bool has_width = false;
    double gtps = 0.0;
    int lanes = 0;
    std::string speed_text;
    std::string width_text;
};

inline NodeRead read_link_node(const fs::path& dir) {
    NodeRead n;
    if (const auto s = read_one_line_file(dir / "current_link_speed")) {
        n.speed_text = *s;
        n.has_speed = parse_link_speed_gtps(*s, n.gtps);
    }
    if (const auto w = read_one_line_file(dir / "current_link_width")) {
        n.width_text = *w;
        n.has_width = parse_link_width_lanes(*w, n.lanes);
    }
    n.has_speed = n.has_speed && n.has_width;
    n.has_width = n.has_width && n.has_speed;
    return n;
}

inline void fill_numeric_fields(LinkTelemetry& t, double gtps, int lanes,
                                const std::string& speed_text, const std::string& width_text,
                                LinkSource source, const fs::path& selected, int parent_depth) {
    t.speed_text = speed_text;
    t.width_text = width_text;
    t.gt_per_s = gtps;
    t.lanes = lanes;
    t.generation = pcie_generation_from_gtps(gtps);
    t.payload_gbps_per_direction = pcie_payload_gbps_per_direction(gtps, lanes);
    t.payload_gbps_bidirectional = pcie_payload_gbps_bidirectional(gtps, lanes);
    t.source = source;
    t.selected_path = selected;
    t.parent_depth = parent_depth;
}

inline fs::path normalize_device_path(const fs::path& input) {
    std::error_code ec;
    fs::path p = fs::canonical(input, ec);
    if (!ec) return p;
    p = fs::absolute(input, ec);
    if (ec) return input.lexically_normal();
    return p.lexically_normal();
}

// Read truthful PCIe telemetry for a PCI endpoint. A childless endpoint's own
// current_link_* values are used only when they are not the known low-power sentinel.
// Otherwise this walks PCI-function ancestors until a bridge/root port exposes the
// negotiated link. It never synthesizes a capability/max-link fallback: capability is
// not negotiated link state.
inline LinkTelemetry read_pcie_link_telemetry(const fs::path& endpoint, int max_parent_depth = 4) {
    LinkTelemetry out;
    const fs::path ep = normalize_device_path(endpoint);
    out.device_path = ep;
    const NodeRead e = read_link_node(ep);
    const bool endpoint_pair = e.has_speed && e.has_width;
    if (endpoint_pair) out.endpoint_sentinel_seen = is_battlemage_endpoint_sentinel(e.gtps, e.lanes);

    if (endpoint_pair && !out.endpoint_sentinel_seen) {
        fill_numeric_fields(out, e.gtps, e.lanes, e.speed_text, e.width_text,
                            LinkSource::Endpoint, ep, 0);
        return out;
    }

    fs::path cur = ep;
    for (int depth = 1; depth <= max_parent_depth; ++depth) {
        const fs::path parent = cur.parent_path();
        if (parent.empty() || parent == cur) break;
        cur = parent;
        if (!looks_like_pci_function_dir(cur)) break;
        const NodeRead n = read_link_node(cur);
        if (!(n.has_speed && n.has_width)) continue;
        if (is_battlemage_endpoint_sentinel(n.gtps, n.lanes)) continue;
        fill_numeric_fields(out, n.gtps, n.lanes, n.speed_text, n.width_text,
                            LinkSource::ParentBridge, cur, depth);
        return out;
    }

    if (endpoint_pair) {
        fill_numeric_fields(out, e.gtps, e.lanes, e.speed_text, e.width_text,
                            out.endpoint_sentinel_seen ? LinkSource::EndpointSentinelUnresolved
                                                       : LinkSource::Endpoint,
                            ep, 0);
    }
    return out;
}

} // namespace xe2::pcie
