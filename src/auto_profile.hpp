// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Zero-flag hardware-mapped auto-profile resolver (`xe-serve serve --auto` / `xe-serve run`).
// Reuses `xe2::hwpolicy::recommend(...)` as the single source of truth, never overrides explicit
// user CLI flags, never injects placeholder paths or unavailable optional sidecars, and prints the
// exact resolved flags so runs remain 100% transparent and reproducible.

#include "hardware_doctor.hpp"
#include "hardware_policy.hpp"
#include "platform_compat.hpp"

#include <cstdlib>
#include <filesystem>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace xe2::autoprofile {

struct AutoPlan {
    std::string profile;
    std::string model_label;
    std::vector<std::string> applied_args;
    std::vector<std::string> skipped_notes;
};

inline bool has_any_flag(const std::set<std::string>& present, std::initializer_list<const char*> flags) {
    for (const char* f : flags) {
        if (present.count(f) != 0) return true;
    }
    return false;
}

inline std::set<std::string> collect_cli_flags(const std::vector<std::string>& args) {
    std::set<std::string> out;
    for (const auto& a : args) {
        if (a.size() >= 2 && a[0] == '-' && a[1] == '-') {
            const size_t eq = a.find('=');
            out.insert(eq == std::string::npos ? a : a.substr(0, eq));
        }
    }
    return out;
}

// True only for a bare zero-flag server invocation: `xe-serve serve --model <dir>`
// with at most transport/auth flags (`--model`, `--port`, `--host`, `--api-key`).
// Any explicit tuning flag (or `--auto` / `--no-auto`) makes it false, so
// power users keep exact control while the plain launch maps the host policy.
inline bool is_bare_serve_command(const std::vector<std::string>& argv) {
    if (argv.size() < 3 || argv[1] != "serve") return false;
    bool have_model = false;
    for (size_t i = 2; i < argv.size(); ++i) {
        const std::string& a = argv[i];
        const size_t eq = a.find('=');
        const std::string flag = eq == std::string::npos ? a : a.substr(0, eq);
        if (flag == "--model") {
            std::string val;
            if (eq != std::string::npos) val = a.substr(eq + 1);
            else if (i + 1 < argv.size()) val = argv[++i];
            else return false;
            if (val.empty() || val.rfind("--", 0) == 0) return false;
            have_model = true;
            continue;
        }
        if (flag == "--port" || flag == "--host" || flag == "--served-model-name" || flag == "--api-key" ||
            flag == "--device" || flag == "--devices") {
            if (eq == std::string::npos) {
                if (i + 1 >= argv.size()) return false;
                ++i;
            }
            continue;
        }
        return false;
    }
    return have_model;
}

inline bool is_placeholder(const std::string& v) {
    return v.size() >= 2 && v.front() == '<' && v.back() == '>';
}

inline std::string lower_ascii(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

inline bool flag_value(const std::vector<std::string>& args, const char* name, std::string& out) {
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        const std::string key = std::string(name);
        if (a == key && i + 1 < args.size()) { out = args[i + 1]; return true; }
        if (a.size() > key.size() && a.compare(0, key.size(), key) == 0 && a[key.size()] == '=') {
            out = a.substr(key.size() + 1);
            return true;
        }
    }
    return false;
}

struct TopologySelection {
    bool explicit_selection = false;
    int count = 0;               // 0 = use every detected card
    uint64_t vram_bytes = 0;     // 0 = leave detected card size
};

// Map `--device`, `--devices`, `--tp`, `--pp`, `--ep` onto the selected GPU count so the
// hardware policy sizes VRAM/KV/topology for the cards the command will actually use.
inline TopologySelection select_topology(const std::vector<std::string>& args,
                                         const std::vector<xe2::TopologyGpu>& devices) {
    TopologySelection sel;
    std::string val;
    auto apply_subset = [&](const std::vector<int>& ids) {
        sel.explicit_selection = true;
        int matched = 0;
        uint64_t min_vram = 0;
        for (const auto& d : devices) {
            bool want = ids.empty();
            for (int id : ids) if (id == d.index) { want = true; break; }
            if (!want) continue;
            ++matched;
            if (d.vram_bytes > 0 && (min_vram == 0 || d.vram_bytes < min_vram)) min_vram = d.vram_bytes;
        }
        sel.count = matched > 0 ? matched : std::max<int>(1, (int)ids.size());
        sel.vram_bytes = min_vram;
    };
    auto apply_first_n = [&](int n) {
        sel.explicit_selection = true;
        sel.count = std::max(1, n);
        uint64_t min_vram = 0;
        int seen = 0;
        for (const auto& d : devices) {
            if (seen >= sel.count) break;
            ++seen;
            if (d.vram_bytes > 0 && (min_vram == 0 || d.vram_bytes < min_vram)) min_vram = d.vram_bytes;
        }
        if (min_vram > 0) sel.vram_bytes = min_vram;
    };
    auto parse_positive = [](const std::string& s) -> int {
        if (s.empty()) return 0;
        for (char c : s) if (c < '0' || c > '9') return 0;
        try { return std::stoi(s); } catch (...) { return 0; }
    };
    if (flag_value(args, "--devices", val)) {
        const std::string v = lower_ascii(val);
        if (v == "all" || v == "auto") {
            sel.explicit_selection = true;
            sel.count = std::max(1, (int)devices.size());
            uint64_t min_vram = 0;
            for (const auto& d : devices)
                if (d.vram_bytes > 0 && (min_vram == 0 || d.vram_bytes < min_vram)) min_vram = d.vram_bytes;
            sel.vram_bytes = min_vram;
        } else {
            std::vector<int> ids;
            size_t start = 0;
            while (start <= v.size()) {
                size_t comma = v.find(',', start);
                const std::string part = v.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                const int id = parse_positive(part);
                if (part.empty() || id < 0 || (part != "0" && id == 0)) {
                    ids.clear();
                    break;
                }
                ids.push_back(id);
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            if (!ids.empty()) apply_subset(ids);
        }
        return sel;
    }
    if (flag_value(args, "--device", val)) {
        const int id = parse_positive(val);
        if (val == "0" || id > 0) apply_subset({id});
        return sel;
    }
    if (flag_value(args, "--tp", val)) {
        const int n = parse_positive(val);
        if (n > 0) apply_first_n(n);
        return sel;
    }
    if (flag_value(args, "--ep", val)) {
        const int n = parse_positive(val);
        if (n > 0) apply_first_n(n);
        return sel;
    }
    if (flag_value(args, "--pp", val)) {
        const std::string v = lower_ascii(val);
        if (v == "auto") {
            sel.explicit_selection = true;
            sel.count = std::max(1, (int)devices.size());
        } else {
            const int n = parse_positive(v);
            if (n > 0) apply_first_n(n);
        }
        return sel;
    }
    // Respect Level Zero ZE_AFFINITY_MASK (e.g. ZE_AFFINITY_MASK=0 or 0,1) so sysfs GPU counts
    // never over-provision --tp / VRAM budgets when the caller pins a card via the environment.
    if (const char* mask_env = xe_env_first({"ZE_AFFINITY_MASK"}); mask_env && mask_env[0] != '\0') {
        std::string mask(mask_env);
        std::vector<int> ids;
        size_t start = 0;
        while (start <= mask.size()) {
            size_t comma = mask.find(',', start);
            std::string part = mask.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
            // Strip leading/trailing spaces and optional sub-device suffix (e.g. "0.0" -> "0")
            while (!part.empty() && (part.front() == ' ' || part.front() == '	')) part.erase(part.begin());
            while (!part.empty() && (part.back() == ' ' || part.back() == '	')) part.pop_back();
            size_t dot = part.find('.');
            if (dot != std::string::npos) part = part.substr(0, dot);
            const int id = parse_positive(part);
            if (!part.empty() && (part == "0" || id > 0)) {
                bool seen = false;
                for (int x : ids) if (x == id) { seen = true; break; }
                if (!seen) ids.push_back(id);
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        if (!ids.empty()) apply_subset(ids);
    }
    return sel;
}

struct Sidecars {
    std::string dflash_dir;     // optional DFlash / assistant / drafter directory beside the model
    std::string mtp_weights;    // optional MTP / 1207 safetensors beside the model
};

inline std::string model_family_key(const std::string& basename_lower) {
    size_t first = basename_lower.find('-');
    if (first == std::string::npos) return basename_lower;
    size_t second = basename_lower.find('-', first + 1);
    return second == std::string::npos ? basename_lower : basename_lower.substr(0, second);
}

// Auto-discover local drafter sidecars in the model's own directory and sibling dirs:
// a matching assistant/dflash/drafter directory (same quant family when named) and an MTP
// `*mtp*.safetensors` file. Never invents paths; absent sidecars stay absent.
inline Sidecars discover_sidecars(const std::string& model_dir) {
    Sidecars out;
    std::error_code ec;
    const std::filesystem::path mdir = std::filesystem::path(model_dir).lexically_normal();
    if (!std::filesystem::is_directory(mdir, ec)) return out;
    const std::string base_lower = lower_ascii(mdir.filename().string());
    const std::string family = model_family_key(base_lower);
    std::string quant;
    for (const char* q : {"exl3", "nvfp4", "mxfp4", "int4", "xebit"}) {
        if (base_lower.find(q) != std::string::npos) { quant = q; break; }
    }
    auto loadable_dir = [](const std::filesystem::path& p) {
        std::error_code e;
        if (!std::filesystem::is_directory(p, e)) return false;
        if (std::filesystem::exists(p / "config.json", e)) return true;
        for (const auto& ent : std::filesystem::directory_iterator(p, e)) {
            if (e) return false;
            const std::string name = lower_ascii(ent.path().filename().string());
            if (name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0) return true;
        }
        return false;
    };
    auto consider_dir = [&](const std::filesystem::path& dir) {
        const std::string n = lower_ascii(dir.filename().string());
        if (dir == mdir) return;
        if (n.find("assistant") == std::string::npos && n.find("dflash") == std::string::npos &&
            n.find("drafter") == std::string::npos) return;
        if (n.rfind(family, 0) != 0 && n.find(family) == std::string::npos) return;
        if (!quant.empty() && n.find(quant) == std::string::npos) return;
        if (!loadable_dir(dir)) return;
        if (out.dflash_dir.empty() || dir.filename().string() < out.dflash_dir) out.dflash_dir = dir.string();
    };
    consider_dir(mdir);
    const std::filesystem::path parent = mdir.parent_path();
    if (!parent.empty()) {
        for (const auto& ent : std::filesystem::directory_iterator(parent, ec)) {
            if (ec) break;
            consider_dir(ent.path());
        }
    }
    // MTP sidecar: prefer `1207`, then shortest/first matching filename, in the model dir or
    // sibling sidecar dirs sharing the model's family prefix.
    auto scan_mtp = [&](const std::filesystem::path& dir) {
        std::error_code e;
        if (!std::filesystem::is_directory(dir, e)) return;
        for (const auto& ent : std::filesystem::directory_iterator(dir, e)) {
            if (e) break;
            if (!ent.is_regular_file(e)) continue;
            const std::string name = lower_ascii(ent.path().filename().string());
            if (name.find("mtp") == std::string::npos) continue;
            if (name.size() <= 12 || name.compare(name.size() - 12, 12, ".safetensors") != 0) continue;
            const std::string cand = ent.path().string();
            if (out.mtp_weights.empty() ||
                (name.find("1207") != std::string::npos && lower_ascii(std::filesystem::path(out.mtp_weights).filename().string()).find("1207") == std::string::npos) ||
                (cand < out.mtp_weights && name.find("1207") != std::string::npos &&
                 lower_ascii(std::filesystem::path(out.mtp_weights).filename().string()).find("1207") == std::string::npos)) {
                out.mtp_weights = cand;
            }
        }
    };
    scan_mtp(mdir);
    if (!parent.empty()) {
        for (const auto& ent : std::filesystem::directory_iterator(parent, ec)) {
            if (ec) break;
            const std::string n = lower_ascii(ent.path().filename().string());
            if (n.rfind(family, 0) != 0) continue;
            scan_mtp(ent.path());
        }
    }
    return out;
}

inline std::string expand_tilde(const std::string& path, const char* home_env = nullptr) {
    if (path.size() >= 2 && path[0] == '~' && path[1] == '/') {
        const char* home = home_env;
        if (!home || home[0] == '\0') {
#if defined(_WIN32)
            home = xe_env_first({"USERPROFILE", "HOME"});
#else
            home = xe_env_first({"HOME"});
#endif
        }
        if (home && home[0] != '\0') return std::string(home) + path.substr(1);
        return {};
    }
    return path;
}

// Parse `rec.command` (`xe-serve serve --model <model-dir> ...`) into safe, non-conflicting CLI args.
inline AutoPlan plan_from_recommendation(const hwpolicy::Recommendation& rec,
                                         const std::vector<std::string>& user_args,
                                         bool has_optional_dflash_sidecar = false,
                                         const char* home_env = nullptr,
                                         const std::string& optional_dflash_dir = std::string(),
                                         const std::string& optional_mtp_weights = std::string()) {
    AutoPlan plan;
    plan.profile = rec.profile;
    plan.model_label = rec.model;

    const std::set<std::string> user_flags = collect_cli_flags(user_args);
    const bool user_set_topology = has_any_flag(user_flags, {"--tp", "--pp", "--ep", "--device", "--devices"});
    const bool user_set_topology_mode = has_any_flag(user_flags, {"--tp", "--pp", "--ep"});
    const bool user_set_drafter = has_any_flag(user_flags, {"--dflash", "--dflash-model", "--dflash-k", "--mtp-k", "--mtp-model", "--mtp-weights", "--no-mtp", "--dspark", "--solospec"});
    const bool user_set_kv = has_any_flag(user_flags, {"--kv-quant", "--kv-dtype"});
    const bool user_set_vision = has_any_flag(user_flags, {"--vision", "--no-vision"});
    const bool have_dflash_dir = !optional_dflash_dir.empty();
    bool dflash_added = false;
    bool mtp_added = false;

    std::istringstream is(rec.command);
    std::vector<std::string> toks;
    std::string tok;
    while (is >> tok) toks.push_back(tok);

    size_t i = 0;
    while (i < toks.size() && (toks[i] == "xe-serve" || toks[i] == "serve")) ++i;

    while (i < toks.size()) {
        const std::string& f = toks[i];
        if (f.size() < 2 || f[0] != '-' || f[1] != '-') { ++i; continue; }

        const bool has_val = (i + 1 < toks.size()) && !(toks[i + 1].size() >= 2 && toks[i + 1][0] == '-' && toks[i + 1][1] == '-');
        const std::string val = has_val ? toks[i + 1] : std::string{};
        const size_t step = has_val ? 2 : 1;

        if (f == "--model") { i += step; continue; }

        // Drafter sidecar: use a discovered local assistant/dflash dir, else skip cleanly.
        if (f == "--dflash") {
            if (!user_set_drafter) {
                const bool use_dir = have_dflash_dir || (has_optional_dflash_sidecar && has_val && !is_placeholder(val) && !val.empty());
                if (use_dir) {
                    plan.applied_args.push_back("--dflash");
                    plan.applied_args.push_back(have_dflash_dir ? optional_dflash_dir : val);
                    dflash_added = true;
                } else {
                    plan.skipped_notes.push_back("optional --dflash skipped (no local drafter sidecar detected)");
                }
            }
            i += step;
            continue;
        }
        if (f == "--dflash-k") {
            if (!user_set_drafter && (dflash_added || have_dflash_dir || has_optional_dflash_sidecar)) {
                plan.applied_args.push_back(f);
                if (has_val) plan.applied_args.push_back(val);
            }
            i += step;
            continue;
        }

        // Never inject placeholder paths (<assistant-dir>, <engram-dir>, <mtp_1207...>, etc.).
        if (has_val && is_placeholder(val)) {
            plan.skipped_notes.push_back("optional sidecar flag " + f + " skipped (pass explicitly if downloaded)");
            i += step;
            continue;
        }

        // Explicit user topology selection wins over the recommendation. A bare --device/--devices
        // only selects cards; the recommended parallel mode (--tp/--ep/--pp) still applies to them.
        if ((f == "--tp" || f == "--pp" || f == "--ep" || f == "--tp-collective-dtype") && user_set_topology_mode) {
            i += step;
            continue;
        }
        if ((f == "--device" || f == "--devices") && user_set_topology) {
            i += step;
            continue;
        }
        if ((f == "--mtp-k" || f == "--dspark") && user_set_drafter) {
            i += step;
            continue;
        }
        if ((f == "--kv-quant" || f == "--kv-dtype") && user_set_kv) {
            i += step;
            continue;
        }
        if ((f == "--no-vision" || f == "--vision") && user_set_vision) {
            i += step;
            continue;
        }
        if (user_flags.count(f) != 0) {
            i += step;
            continue;
        }

        // Expand ~ for cache profile paths; drop if HOME is unavailable.
        if (f == "--moe-hot-profile" && has_val) {
            const std::string expanded = expand_tilde(val, home_env);
            if (expanded.empty()) { i += step; continue; }
            plan.applied_args.push_back(f);
            plan.applied_args.push_back(expanded);
            i += step;
            continue;
        }

        plan.applied_args.push_back(f);
        if (has_val) plan.applied_args.push_back(val);
        i += step;
    }

    // A discovered MTP sidecar is recorded for diagnostics but is not injected on its own:
    // measured on 128K cold contexts it regressed Qwen4 decode 114.7 -> 13.7 tok/s vs plain
    // INT8 KV, so auto-profile only applies neural drafters the recommendation explicitly asked for.
    if (!optional_mtp_weights.empty() && !user_set_drafter) {
        plan.skipped_notes.push_back("optional MTP sidecar skipped by default (pass --mtp-weights explicitly)");
    }
    (void)mtp_added;
    return plan;
}

inline std::string format_applied_args(const std::vector<std::string>& args) {
    std::string out;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) out += ' ';
        out += args[i];
    }
    return out;
}

// Probe the live host + model directory using `xe2::doctor` and produce the exact AutoPlan.
inline AutoPlan resolve_for_model(const std::string& model_dir,
                                  const std::vector<std::string>& user_args,
                                  doctor::TopologyProbe topology_probe = nullptr,
                                  const doctor::FsRoots& roots = {}) {
    doctor::Options dopts;
    dopts.roots = roots;
    dopts.model_dir = model_dir;
    dopts.cpu_cold_request = "off"; // Hardware-mapping-first baseline: never silently force CPU-cold.
    // Device-count awareness: size the hardware policy for the cards this command selects
    // (--device 0 = a one-card VRAM/KV budget, --devices 0,1 / --tp 2 = two cards, etc.).
    std::vector<xe2::TopologyGpu> detected;
    if (topology_probe) {
        try { detected = topology_probe(); } catch (...) { detected.clear(); }
    }
    const TopologySelection sel = select_topology(user_args, detected);
    if (sel.explicit_selection && sel.count > 0) {
        dopts.topology_gpu_count_override = sel.count;
        if (sel.vram_bytes > 0) dopts.topology_vram_bytes_override = sel.vram_bytes;
    }
    dopts.topology_probe = std::move(topology_probe);
    const doctor::Report rep = doctor::collect_report(dopts);
    const Sidecars sidecars = discover_sidecars(model_dir);
    return plan_from_recommendation(rep.policy.recommendation, user_args,
                                    /*has_optional_dflash_sidecar=*/!sidecars.dflash_dir.empty(),
                                    nullptr, sidecars.dflash_dir, sidecars.mtp_weights);
}

}  // namespace xe2::autoprofile
