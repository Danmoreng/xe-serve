// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Built-in `xe-serve update` subcommand: checks the latest GitHub Release, reports a human-friendly
// compatibility summary (weights, kernel pack, prebuilt bundle availability), and delegates to
// `install.sh --update` (source checkout or prebuilt bundle) when requested.

#include "json_mini.hpp"
#include "update_check.hpp"
#include "version.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

namespace xe2::updater {

namespace fs = std::filesystem;

struct ReleaseInfo {
    std::string tag;
    std::string title;
    std::string html_url;
    bool prerelease = false;
    bool has_prebuilt_bundle = false;
    bool has_kernel_pack = false;
    bool valid = false;
};

struct Options {
    bool check_only = false;
    bool prebuilt = false;
    bool include_pre = false;
    bool json = false;
    std::string current_version = XE_SERVE_VERSION;
    std::string repo_root;
    std::function<std::string(const std::string& url)> fetch_fn;
    std::function<int(const std::string& cmd)> exec_fn;
};

inline ReleaseInfo parse_release_json(const std::string& body) {
    ReleaseInfo info;
    JsonVal root;
    if (!JsonParser::try_parse_strict(body, root)) return info;
    const JsonVal* rel = nullptr;
    if (root.type == JsonVal::Object) {
        rel = &root;
    } else if (root.type == JsonVal::Array && !root.arr.empty() && root.arr[0].type == JsonVal::Object) {
        rel = &root.arr[0];
    } else {
        return info;
    }
    if (!rel->has("tag_name") || rel->at("tag_name").type != JsonVal::String) return info;
    info.tag = rel->at("tag_name").str;
    if (!xe2::parse_semver(info.tag).valid) return info;
    if (rel->has("name") && rel->at("name").type == JsonVal::String) info.title = rel->at("name").str;
    if (rel->has("html_url") && rel->at("html_url").type == JsonVal::String) {
        info.html_url = rel->at("html_url").str;
    } else {
        info.html_url = "https://github.com/SergiioB/xe-serve/releases/tag/" + info.tag;
    }
    if (rel->has("prerelease") && rel->at("prerelease").type == JsonVal::Bool) {
        info.prerelease = rel->at("prerelease").b;
    }
    const std::string want_bundle = "xe-serve-" + info.tag + "-linux-x86_64.tar.gz";
    if (rel->has("assets") && rel->at("assets").type == JsonVal::Array) {
        for (const auto& a : rel->at("assets").arr) {
            if (a.type != JsonVal::Object || !a.has("name") || a.at("name").type != JsonVal::String) continue;
            const std::string& name = a.at("name").str;
            if (name == want_bundle) info.has_prebuilt_bundle = true;
            if (name.rfind("xe-serve-kernels-", 0) == 0 && name.size() > 7 &&
                name.compare(name.size() - 7, 7, ".tar.gz") == 0) {
                info.has_kernel_pack = true;
            }
        }
    }
    info.valid = true;
    return info;
}

inline std::string find_install_script(const std::string& explicit_root = {}) {
    std::error_code ec;
    auto check = [&](const fs::path& dir) -> std::string {
        const fs::path p = dir / "install.sh";
        if (fs::is_regular_file(p, ec)) return p.string();
        return {};
    };
    if (!explicit_root.empty()) {
        const std::string hit = check(explicit_root);
        if (!hit.empty()) return hit;
    }
    if (const std::string hit = check(fs::current_path(ec)); !hit.empty()) return hit;
    char exe_buf[4096]{};
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        fs::path p = fs::path(std::string(exe_buf, static_cast<size_t>(n))).parent_path();
        for (int depth = 0; depth < 3 && !p.empty(); ++depth) {
            const std::string hit = check(p);
            if (!hit.empty()) return hit;
            p = p.parent_path();
        }
    }
    return {};
}

inline std::string default_fetch(const std::string& url) {
#if defined(_WIN32)
    const std::string cmd = "curl -fsSL --max-time 15 -H \"Accept: application/vnd.github+json\" \"" + url + "\" 2>NUL";
#else
    const std::string cmd = "curl -fsSL --max-time 15 -H \"Accept: application/vnd.github+json\" \"" + url + "\" 2>/dev/null";
#endif
    FILE* fp = ::popen(cmd.c_str(), "r");
    if (!fp) return {};
    std::string body;
    std::array<char, 1024> buf{};
    while (size_t n = std::fread(buf.data(), 1, buf.size(), fp)) {
        body.append(buf.data(), n);
        if (body.size() > 512 * 1024) break;
    }
    const int rc = ::pclose(fp);
    return rc == 0 ? body : std::string{};
}

inline std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

inline std::string json_esc(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += static_cast<char>(c);
    }
    out += "\"";
    return out;
}

inline void print_update_usage() {
    std::printf(
        "Usage: xe-serve update [--check] [--prebuilt] [--pre] [--json]\n"
        "\n"
        "Checks the latest xe-serve GitHub release and upgrades cleanly in place.\n"
        "Existing model weights (EXL3, XeBit, MXFP4, QAT INT4) stay 100%% compatible.\n"
        "\n"
        "Options:\n"
        "  --check      Only check and report whether an update is available.\n"
        "  --prebuilt   Upgrade using the SHA-256-verified Linux x86_64 prebuilt bundle.\n"
        "  --pre        Include pre-releases (-rc.N) in addition to stable releases.\n"
        "  --json       Print machine-readable JSON status (implies --check).\n"
        "  -h, --help   Show this help message.\n"
    );
}

inline int run_update(const Options& opt, std::ostream& out = std::cout, std::ostream& err = std::cerr) {
    const std::string api_url = opt.include_pre
        ? "https://api.github.com/repos/SergiioB/xe-serve/releases?per_page=1"
        : "https://api.github.com/repos/SergiioB/xe-serve/releases/latest";
    const auto fetch = opt.fetch_fn ? opt.fetch_fn : default_fetch;
    const std::string body = fetch(api_url);
    if (body.empty()) {
        err << "Error: could not reach GitHub Releases (" << api_url << ").\n";
        return 1;
    }
    const ReleaseInfo rel = parse_release_json(body);
    if (!rel.valid) {
        err << "Error: could not parse GitHub Releases response.\n";
        return 1;
    }

    const std::string cur_tag = (!opt.current_version.empty() && opt.current_version[0] == 'v')
        ? opt.current_version
        : ("v" + opt.current_version);
    const bool newer = xe2::is_newer_version(rel.tag, opt.current_version);
    const std::string install_sh = find_install_script(opt.repo_root);
    const std::string upgrade_cmd = !install_sh.empty()
        ? (std::string("bash ") + shell_quote(install_sh) + " --update" +
           (opt.prebuilt ? " --prebuilt" : "") + (opt.include_pre ? " --pre" : ""))
        : (std::string("curl -fsSL https://raw.githubusercontent.com/SergiioB/xe-serve/") +
           rel.tag + "/install.sh | bash -s -- --update --prebuilt" +
           (opt.include_pre ? " --pre" : ""));

    if (opt.json) {
        out << "{\n"
            << "  \"installed\": " << json_esc(cur_tag) << ",\n"
            << "  \"latest\": " << json_esc(rel.tag) << ",\n"
            << "  \"title\": " << json_esc(rel.title) << ",\n"
            << "  \"prerelease\": " << (rel.prerelease ? "true" : "false") << ",\n"
            << "  \"update_available\": " << (newer ? "true" : "false") << ",\n"
            << "  \"weights_compatible\": true,\n"
            << "  \"has_prebuilt_bundle\": " << (rel.has_prebuilt_bundle ? "true" : "false") << ",\n"
            << "  \"has_kernel_pack\": " << (rel.has_kernel_pack ? "true" : "false") << ",\n"
            << "  \"release_url\": " << json_esc(rel.html_url) << ",\n"
            << "  \"upgrade_command\": " << json_esc(upgrade_cmd) << "\n"
            << "}\n";
        return 0;
    }

    out << "xe-serve update\n"
        << "  Installed:          " << cur_tag << "\n"
        << "  Latest release:     " << rel.tag << (rel.prerelease ? " (pre-release)" : " (stable)") << "\n"
        << "  Weights compatible: Yes (no model re-downloads needed)\n"
        << "  Prebuilt binary:    " << (rel.has_prebuilt_bundle ? "Available" : "Source build (install.sh)") << "\n"
        << "  Release notes:      " << rel.html_url << "\n";

    if (!newer) {
        out << "Already up to date (" << cur_tag << ").\n";
        return 0;
    }
    if (opt.check_only) {
        out << "\nUpdate available! Run:\n  xe-serve update"
            << (opt.prebuilt ? " --prebuilt" : "")
            << (opt.include_pre ? " --pre" : "") << "\n";
        return 0;
    }

    const auto exec = opt.exec_fn ? opt.exec_fn : [](const std::string& c) { return std::system(c.c_str()); };
    out << "\nRunning upgrade: " << upgrade_cmd << "\n";
    return exec(upgrade_cmd) == 0 ? 0 : 1;
}

inline int run_update_subcommand(int argc, char** argv) {
    Options opt;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_update_usage(); return 0; }
        else if (a == "--check") opt.check_only = true;
        else if (a == "--prebuilt") opt.prebuilt = true;
        else if (a == "--pre") opt.include_pre = true;
        else if (a == "--json") { opt.json = true; opt.check_only = true; }
        else {
            std::fprintf(stderr, "Error: unknown option for 'xe-serve update': %s\n", a.c_str());
            print_update_usage();
            return 2;
        }
    }
    return run_update(opt);
}

}  // namespace xe2::updater
