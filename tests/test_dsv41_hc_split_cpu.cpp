// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Kernel ABI check for the split-D DeepSeek-V4.1 mHC mixes.
#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\n' || s[a] == '\t' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

std::string param_name(const std::string& decl) {
    const std::string t = trim(decl);
    size_t e = t.size();
    while (e > 0 && (std::isalnum((unsigned char)t[e - 1]) || t[e - 1] == '_')) --e;
    return t.substr(e);
}

void test_kernel_abi() {
    std::string src;
    for (const char* cand : {"kernels/deepseek_v41_ops.cl", "../kernels/deepseek_v41_ops.cl",
                             "../../kernels/deepseek_v41_ops.cl"}) {
        src = read_text(cand);
        if (!src.empty()) break;
    }
    CHECK(!src.empty(), "K1: kernels/deepseek_v41_ops.cl not found");
    if (src.empty()) return;

    struct Expect { const char* name; const char* wg; std::vector<std::string> params; };
    const Expect wants[] = {
        {"dsv41_hc_mix_split_p1", "reqd_work_group_size(256, 1, 1)",
         {"x", "fn", "partials", "D", "G"}},
        {"dsv41_hc_mix_split_p2", "reqd_work_group_size(32, 1, 1)",
         {"partials", "hc_scale", "hc_base", "pre", "post", "comb", "D", "norm_eps", "hc_eps", "iters", "G"}},
    };
    for (const Expect& w : wants) {
        const std::string pat = std::string("kernel void ") + w.name + "(";
        const size_t pos = src.find(pat);
        CHECK(pos != std::string::npos, "K1: kernel %s missing", w.name);
        if (pos == std::string::npos) continue;
        const size_t close = src.find(')', pos + pat.size());
        CHECK(close != std::string::npos, "K1: %s has no closing parenthesis", w.name);
        if (close == std::string::npos) continue;
        const std::string plist = src.substr(pos + pat.size(), close - pos - pat.size());
        std::vector<std::string> names;
        size_t start = 0;
        for (;;) {
            const size_t comma = plist.find(',', start);
            names.push_back(param_name(plist.substr(start, comma == std::string::npos ? std::string::npos : comma - start)));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        CHECK(names == w.params, "K1: %s parameter list has %zu entries, expected %zu", w.name, names.size(), w.params.size());
        const size_t back = pos > 200 ? pos - 200 : 0;
        CHECK(src.find(w.wg, back) != std::string::npos && src.find(w.wg, back) < pos,
              "K1: %s is not declared with %s", w.name, w.wg);
    }
}

}  // namespace

int main() {
    std::printf("=== DeepSeek-V4.1 split-D mHC kernel ABI check ===\n");
    test_kernel_abi();
    std::printf("test_dsv41_hc_split_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
