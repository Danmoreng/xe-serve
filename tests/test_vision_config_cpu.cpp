// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression test: vision::load_vision_config_from_dir() must fail closed on a config.json it cannot
// use, and must never divide by a geometry field it read from that file.
//
// Before the fix the whole body sat inside `try { ... } catch (...) { }`, so a corrupt or wrong-typed
// vision_config silently became the built-in defaults, and `cfg.head_dim = cfg.hidden_size / cfg.num_heads`
// raised SIGFPE for `"num_heads": 0` (a signal, not an exception: `catch (...)` cannot intercept it, so the
// process died with no message).
//
// Build & run (no GPU needed; Level Zero is linked but never initialised):
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_vision_config_cpu.cpp src/qwen4_vision.cpp
//       src/l0_runtime.cpp src/safetensors.cpp -lze_loader -lpthread -o /tmp/test_vision_config_cpu
//   /tmp/test_vision_config_cpu
#include "qwen4_vision.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const std::string& label) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", label.c_str());
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", label.c_str());
    }
}

std::string write_dir(const std::string& name, const std::string& config_json) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "xe-vision-config" / name;
    std::filesystem::create_directories(dir);
    std::ofstream out(dir / "config.json", std::ios::binary | std::ios::trunc);
    out << config_json;
    out.close();
    return dir.string();
}

// "" when the loader accepted the config, else its rejection message.
std::string try_load(const std::string& dir) {
    xe2::Qwen4VisionConfig cfg;
    try {
        xe2::vision::load_vision_config_from_dir(dir, cfg);
    } catch (const std::exception& e) {
        return e.what();
    } catch (...) {
        return "non-std exception";
    }
    return "";
}

void expect_reject(const std::string& label, const std::string& json) {
    static int n = 0;
    const std::string dir = write_dir("bad_" + std::to_string(n++), json);
    const std::string err = try_load(dir);
    check(!err.empty(), label + " is rejected");
    if (!err.empty()) std::printf("       -> %s\n", err.c_str());
}

// Runs the loader in a child process so a fatal signal is reported instead of killing the test.
void expect_no_crash(const std::string& label, const std::string& json) {
    static int n = 0;
    const std::string dir = write_dir("crash_" + std::to_string(n++), json);
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        xe2::Qwen4VisionConfig cfg;
        try {
            xe2::vision::load_vision_config_from_dir(dir, cfg);
        } catch (...) {
            _exit(1); // rejected: acceptable
        }
        _exit(0);
    }
    int status = 0;
    if (pid < 0 || waitpid(pid, &status, 0) != pid) {
        check(false, label + ": could not fork/wait");
        return;
    }
    if (WIFSIGNALED(status)) {
        check(false, label + ": loader died on signal " + std::to_string(WTERMSIG(status)) +
                         " (SIGFPE = 8 means the integer division by num_heads)");
    } else {
        check(true, label + ": loader neither crashed nor hung (exit " + std::to_string(WEXITSTATUS(status)) + ")");
    }
}

void test_num_heads_zero_does_not_crash() {
    // Pre-fix: hidden_size / 0 -> SIGFPE.
    expect_no_crash("num_heads: 0", R"({"vision_config":{"num_heads":0}})");
    expect_reject("num_heads: 0", R"({"vision_config":{"num_heads":0}})");
    expect_no_crash("num_heads: -16", R"({"vision_config":{"num_heads":-16}})");
}

void test_geometry_must_be_positive() {
    expect_reject("hidden_size: 0", R"({"vision_config":{"hidden_size":0}})");
    expect_reject("num_position_embeddings: 0", R"({"vision_config":{"num_position_embeddings":0}})");
    expect_reject("num_position_embeddings: negative", R"({"vision_config":{"num_position_embeddings":-2304}})");
}

void test_malformed_json_is_reported() {
    // Pre-fix: every one of these was swallowed and the defaults were used.
    expect_reject("truncated JSON", R"({"vision_config":)");
    expect_reject("empty file", "");
    expect_reject("array root", R"([])");
    expect_reject("bare number", R"(5)");
}

void test_wrong_types_are_rejected() {
    expect_reject("string num_heads", R"({"vision_config":{"num_heads":"16"}})");
    expect_reject("fractional depth", R"({"vision_config":{"depth":27.5}})");
    expect_reject("string token id", R"({"vision_start_token_id":"248053"})");
}

void test_valid_config_still_loads() {
    const std::string dir = write_dir("valid", R"({
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_config": {
            "depth": 27, "hidden_size": 1152, "intermediate_size": 4304, "num_heads": 16,
            "in_channels": 3, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
            "out_hidden_size": 2048, "num_position_embeddings": 2304
        }})");
    xe2::Qwen4VisionConfig cfg;
    std::string err;
    try {
        xe2::vision::load_vision_config_from_dir(dir, cfg);
    } catch (const std::exception& e) {
        err = e.what();
    }
    check(err.empty(), "a complete Qwen4 vision config loads: " + err);
    check(cfg.head_dim == 72, "head_dim is hidden_size / num_heads (1152 / 16 = 72), got " + std::to_string(cfg.head_dim));
    check(cfg.pos_grid_side == 48, "pos_grid_side is sqrt(num_position_embeddings) = 48, got " + std::to_string(cfg.pos_grid_side));
    check(cfg.image_token_id == 248056, "image_token_id read from config.json");
}

void test_missing_config_keeps_defaults() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "xe-vision-config" / "absent";
    std::filesystem::create_directories(dir);
    xe2::Qwen4VisionConfig cfg;
    std::string err;
    try {
        xe2::vision::load_vision_config_from_dir(dir.string(), cfg);
    } catch (const std::exception& e) {
        err = e.what();
    }
    check(err.empty(), "an absent config.json is not an error (defaults are used): " + err);
    check(cfg.head_dim == 72, "absent config.json leaves the default geometry");
}

} // namespace

int main() {
    test_num_heads_zero_does_not_crash();
    test_geometry_must_be_positive();
    test_malformed_json_is_reported();
    test_wrong_types_are_rejected();
    test_valid_config_still_loads();
    test_missing_config_keeps_defaults();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
