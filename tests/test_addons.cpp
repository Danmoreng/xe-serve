// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free tests for add-on resolution (bare --loop / --dflash), the registry pins and the --loop VRAM formula.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_addons.cpp src/safetensors.cpp -o /tmp/test_addons && /tmp/test_addons
#include "addons.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;
using namespace xe2::addons;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

static void bundle(const fs::path& dir, int passes, const std::string& sha) {
    fs::create_directories(dir);
    std::ofstream(dir / "loop_adapter_mlx.json") << "{\"num_passes\": " << passes << ", \"sha256\": \"" << sha << "\"}";
}

template <class F>
static std::string error_of(F f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

static const std::string T3 = "524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a";
static const std::string T2 = "28aa4d1c8d8d84ed565f085655266cd8eec67f3443075084d631f21185e227ee";
static const std::string UNKNOWN(64, 'f');

int main() {
    const fs::path tmp = fs::temp_directory_path() / ("xe_addons_test_" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    const fs::path models = tmp / "models", addons = tmp / "addons";
    fs::create_directories(models / "Qwen4-35B-A3B-XeBit4.9");
    setenv("XE_SERVE_ADDONS", addons.c_str(), 1);

    // 1. Registry pins are complete.
    for (const auto& a : registry()) {
        check(std::string(a.revision).size() == 40, std::string(a.name) + ": revision is a full 40-hex commit");
        for (const auto& f : a.files) {
            if (f.sha256) check(std::string(f.sha256).size() == 64, std::string(a.name) + ": " + f.path + " sha256 is 64-hex");
        }
    }

    // 2. Explicit repo root: depth picks the bundle; default is 3.
    const fs::path root = tmp / "dl" / "Looped-Qwen4-35B-A3B";
    bundle(root / "mlx/default_t3", 3, T3);
    bundle(root / "mlx/default_t2", 2, T2);
    auto c = resolve_loop(root.string(), 0, "");
    check(c.dir == (root / "mlx/default_t3").string() && c.depth == 3, "repo root + no depth -> mlx/default_t3, T=3");
    c = resolve_loop(root.string(), 2, "");
    check(c.dir == (root / "mlx/default_t2").string() && c.depth == 2, "repo root + --loop-depth 2 -> mlx/default_t2");

    // 3. Explicit bundle folder sets its own depth; an explicit mismatch is left to the fail-closed loader.
    c = resolve_loop((root / "mlx/default_t2").string(), 0, "");
    check(c.depth == 2, "bundle folder t2 + no depth -> T=2 (was: hard error at default 3)");
    c = resolve_loop((root / "mlx/default_t2").string(), 3, "");
    check(c.depth == 3, "bundle t2 + --loop-depth 3 -> passes 3 through; loader rejects num_passes mismatch");

    // 4. Repo layouts beyond mlx/: sushi/ and the author's loop/ alias (T=3 only).
    const fs::path sushi = tmp / "sushi_only";
    bundle(sushi / "sushi/default_t3", 3, UNKNOWN);
    check(resolve_loop(sushi.string(), 0, "").dir == (sushi / "sushi/default_t3").string(), "sushi/default_t3 found");
    const fs::path alias = tmp / "alias_only";
    bundle(alias / "loop", 3, UNKNOWN);
    check(resolve_loop(alias.string(), 0, "").dir == (alias / "loop").string(), "loop/ alias found for T=3");
    check(error_of([&] { resolve_loop(alias.string(), 2, ""); }).find("default_t2") != std::string::npos,
          "loop/ alias is not used for T=2");

    // 5. Bare --loop: not installed -> error names the install command.
    const std::string model = (models / "Qwen4-35B-A3B-XeBit4.9").string() + "/"; // trailing slash on purpose
    check(error_of([&] { resolve_loop("", 0, model); }).find("xe-serve addon install loop") != std::string::npos,
          "bare --loop, nothing installed -> error names `xe-serve addon install loop`");

    // 6. Bare --loop: sibling of --model (trailing slash handled), allowlist enforced.
    bundle(models / "Looped-Qwen4-35B-A3B/mlx/default_t3", 3, T3);
    c = resolve_loop("", 0, model);
    check(c.dir == (models / "Looped-Qwen4-35B-A3B/mlx/default_t3").string() && c.sha256 == T3,
          "bare --loop finds the copy beside the checkpoint");
    bundle(models / "Looped-Qwen4-35B-A3B/mlx/default_t2", 2, UNKNOWN);
    check(error_of([&] { resolve_loop("", 2, model); }).find("does not know") != std::string::npos,
          "bare --loop refuses an unknown adapter sha256");

    // 7. Bare --loop: the install folder wins over the sibling.
    bundle(addons / "Looped-Qwen4-35B-A3B/mlx/default_t3", 3, T3);
    c = resolve_loop("", 0, model);
    check(c.dir == (addons / "Looped-Qwen4-35B-A3B/mlx/default_t3").string(), "install folder is searched first");

    // 8. Bare --dflash.
    check(error_of([&] { resolve_dir("dflash", model); }).find("xe-serve addon install dflash") != std::string::npos,
          "bare --dflash, nothing installed -> install hint");
    fs::create_directories(models / "Qwen4-35B-A3B-Dflash2");
    std::ofstream(models / "Qwen4-35B-A3B-Dflash2/config.json") << "{}";
    check(resolve_dir("dflash", model) == (models / "Qwen4-35B-A3B-Dflash2").string(), "bare --dflash finds the sibling drafter");

    // 9. VRAM formula vs the measured T=3 delta: XeBit4.9, 1x B70, --max-seq 131072, M=1024 arena:
    //    [Qwen4] total 22.11 GiB -> [loop] total 24.38 GiB = +2.27 GiB (srv_T3_looped.log, 2026-12-05).
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const double t3 = (loop_fixed_bytes(3, 1024) + 131072.0 * loop_kv_bytes_per_token(3)) / gib;
    std::printf("      predicted T=3 delta @131072: %.3f GiB (measured 2.27)\n", t3);
    check(t3 > 2.25 && t3 < 2.29, "loop VRAM formula matches the measured +2.27 GiB within 0.02 GiB");
    check(loop_kv_bytes_per_token(3) == 16896 && loop_kv_bytes_per_token(2) == 8448 && loop_kv_bytes_per_token(3, 2) == 8704,
          "KV per token: T=3 16896 B, T=2 8448 B, T=3 TP=2 8704 B per rank");
    std::printf("      T=2 @131072: %.3f GiB; T=3 @458752 (XeBit4.3 1x B70 recipe ctx, M=2048): %.3f GiB\n",
                (loop_fixed_bytes(2, 1024) + 131072.0 * loop_kv_bytes_per_token(2)) / gib,
                (loop_fixed_bytes(3, 2048) + 458752.0 * loop_kv_bytes_per_token(3)) / gib);

    fs::remove_all(tmp);
    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
