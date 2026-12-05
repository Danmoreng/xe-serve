#pragma once
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <thread>

namespace xe2 {

struct SemVer {
    int major = 0, minor = 0, patch = 0;
    bool valid = false;
};

inline SemVer parse_semver(const std::string& raw) {
    SemVer v;
    const char* s = raw.c_str();
    while (*s == ' ' || *s == '\t' || *s == 'v' || *s == 'V') ++s;
    if (std::sscanf(s, "%d.%d.%d", &v.major, &v.minor, &v.patch) == 3) {
        v.valid = true;
    }
    return v;
}

inline bool is_newer_version(const std::string& latest, const std::string& current) {
    SemVer a = parse_semver(latest);
    SemVer b = parse_semver(current);
    if (!a.valid || !b.valid) return false;
    if (a.major != b.major) return a.major > b.major;
    if (a.minor != b.minor) return a.minor > b.minor;
    return a.patch > b.patch;
}

inline void print_update_banner_if_newer(const std::string& current_ver, const std::string& latest_tag) {
    if (!is_newer_version(latest_tag, current_ver)) return;
    std::string tag = (!latest_tag.empty() && latest_tag[0] == 'v') ? latest_tag : ("v" + latest_tag);
    std::fprintf(stderr,
        "\n======================================================================\n"
        "  [xe-serve] Update available: v%s -> %s\n"
        "  Upgrade:  git pull && ./install.sh\n"
        "  Release:  https://github.com/SergiioB/xe-serve/releases/tag/%s\n"
        "  (Disable with --no-update-check or XE_NO_UPDATE_CHECK=1)\n"
        "======================================================================\n\n",
        current_ver.c_str(), tag.c_str(), tag.c_str());
}

inline std::string update_cache_path() {
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    std::string base;
    if (xdg && xdg[0] != '\0') {
        base = std::string(xdg) + "/xe-serve";
    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        base = std::string(home) + "/.cache/xe-serve";
    } else {
        return "";
    }
    ::mkdir(base.c_str(), 0755);
    return base + "/latest_version";
}

// Non-blocking, 24h-cached GitHub release version check.
// - Never blocks startup on network I/O; never fails offline.
// - Silenced automatically when XE_NO_UPDATE_CHECK=1 or disabled via --no-update-check.
inline void check_for_updates_async(const std::string& current_ver, bool enabled) {
    if (!enabled) return;
    if (const char* no = std::getenv("XE_NO_UPDATE_CHECK"); no && no[0] != '\0' && no[0] != '0') return;

    const std::string cache_file = update_cache_path();
    const std::time_t now = std::time(nullptr);
    static constexpr std::time_t kTtlSeconds = 86400; // 24 hours

    std::string cached_tag;
    std::time_t cached_ts = 0;
    if (!cache_file.empty()) {
        std::ifstream ifs(cache_file);
        if (ifs >> cached_ts >> cached_tag) {
            if (!cached_tag.empty()) {
                print_update_banner_if_newer(current_ver, cached_tag);
            }
            if (now >= cached_ts && (now - cached_ts) < kTtlSeconds) {
                return;
            }
        }
    }

    std::thread([current_ver, cache_file, cached_tag, now]() {
        FILE* fp = popen(
            "curl -fsSL --max-time 2 -H \"Accept: application/vnd.github+json\" "
            "\"https://api.github.com/repos/SergiioB/xe-serve/releases/latest\" 2>/dev/null",
            "r");
        if (!fp) return;
        std::string body;
        std::array<char, 512> buf{};
        while (size_t n = std::fread(buf.data(), 1, buf.size(), fp)) {
            body.append(buf.data(), n);
            if (body.size() > 65536) break;
        }
        int rc = pclose(fp);
        if (rc != 0 || body.empty()) return;

        size_t pos = body.find("\"tag_name\"");
        if (pos == std::string::npos) return;
        size_t colon = body.find(':', pos + 10);
        if (colon == std::string::npos) return;
        size_t q1 = body.find('"', colon + 1);
        if (q1 == std::string::npos) return;
        size_t q2 = body.find('"', q1 + 1);
        if (q2 == std::string::npos || q2 <= q1 + 1 || (q2 - q1) > 32) return;
        std::string tag = body.substr(q1 + 1, q2 - q1 - 1);
        if (!parse_semver(tag).valid) return;

        if (!cache_file.empty()) {
            std::string tmp = cache_file + ".tmp";
            std::ofstream ofs(tmp, std::ios::trunc);
            if (ofs) {
                ofs << now << " " << tag << "\n";
                ofs.close();
                ::rename(tmp.c_str(), cache_file.c_str());
            }
        }
        if (tag != cached_tag) {
            print_update_banner_if_newer(current_ver, tag);
        }
    }).detach();
}

} // namespace xe2
