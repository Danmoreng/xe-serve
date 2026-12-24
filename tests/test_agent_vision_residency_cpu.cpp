// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only validation of the agent launcher's --vision-residency wiring.
//
// `xe-serve agent <harness> --dry-run` runs through its public entry point with a fake GPU probe and a loopback
// port that was closed a moment earlier, so it touches no GPU, server or harness. It only prints the server
// command it would spawn.
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Wl,--gc-sections -Isrc
//        tests/test_agent_vision_residency_cpu.cpp src/qwen4_vision.cpp -lpthread -o /tmp/t_avres
// Run:   /tmp/t_avres
#include "agent_launcher.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

int failures = 0;

void check(bool ok, const std::string& name) {
    if (ok) std::printf("[PASS] %s\n", name.c_str());
    else {
        std::printf("[FAIL] %s\n", name.c_str());
        ++failures;
    }
}

// A loopback port that was free a moment ago: the launcher's /health probe to it is refused at once.
int closed_loopback_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return 0;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(addr);
    int port = 0;
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), len) == 0 &&
        ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
        port = (int)::ntohs(addr.sin_port);
    }
    ::close(fd);
    return port;
}

struct Captured {
    bool threw = false;
    std::string error;
    int rc = -1;
    std::string out;
    std::string err;
};

fs::path g_dir;

// One `xe-serve agent <args...>` run. stdout and stderr go to files and come back with the exit code.
Captured run_agent(const std::vector<std::string>& args, uint64_t fake_vram_bytes) {
    std::vector<std::string> argv_str{"xe-serve", "agent"};
    argv_str.insert(argv_str.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (auto& s : argv_str) argv.push_back(s.data());
    auto probe = [fake_vram_bytes]() -> std::vector<xe2::agent::GpuInfo> {
        return {{std::string("Fake GPU"), fake_vram_bytes}};
    };
    const std::string out_path = (g_dir / "stdout.txt").string();
    const std::string err_path = (g_dir / "stderr.txt").string();
    Captured cap;
    std::fflush(stdout);
    std::fflush(stderr);
    const int saved_out = ::dup(STDOUT_FILENO);
    const int saved_err = ::dup(STDERR_FILENO);
    const int fd_out = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    const int fd_err = ::open(err_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (saved_out >= 0 && saved_err >= 0 && fd_out >= 0 && fd_err >= 0) {
        ::dup2(fd_out, STDOUT_FILENO);
        ::dup2(fd_err, STDERR_FILENO);
        try {
            cap.rc = xe2::agent::run_agent_subcommand((int)argv.size(), argv.data(), probe);
        } catch (const std::exception& e) {
            cap.threw = true;
            cap.error = e.what();
        }
        std::fflush(stdout);
        std::fflush(stderr);
        ::dup2(saved_out, STDOUT_FILENO);
        ::dup2(saved_err, STDERR_FILENO);
    } else {
        cap.threw = true;
        cap.error = "could not redirect stdout and stderr";
    }
    for (int fd : {saved_out, saved_err, fd_out, fd_err}) {
        if (fd >= 0) ::close(fd);
    }
    auto slurp = [](const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    cap.out = slurp(out_path);
    cap.err = slurp(err_path);
    return cap;
}

// The `xe-serve serve ...` command the dry run prints under "# Would spawn detached server:".
std::string server_command(const std::string& out) {
    const std::string marker = "# Would spawn detached server:\n#  ";
    const size_t at = out.find(marker);
    if (at == std::string::npos) return std::string();
    const size_t start = at + marker.size();
    return out.substr(start, out.find('\n', start) - start);
}

// The token that follows ` <flag> ` in a command line, or "" when the flag is absent.
std::string option_value(const std::string& cmdline, const std::string& flag) {
    const size_t at = cmdline.find(" " + flag + " ");
    if (at == std::string::npos) return std::string();
    const size_t start = at + flag.size() + 2;
    return cmdline.substr(start, cmdline.find(' ', start) - start);
}

std::string g_model_dir;
constexpr uint64_t kFakeVram = 3ULL << 30;
constexpr uint64_t kWeights = 8; // bytes of the dummy weight file inspect_model_dir() sums
// Qwen4-35B-A3B layout: 10 full-attention layers of 2 KV heads x 256 = 21248 B of KV per token, 1M context.
constexpr const char* kConfig =
    R"({"model_type":"qwen4_moe","num_hidden_layers":40,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":256,)"
    R"("full_attention_interval":4,"max_position_embeddings":1048576})";

// What the launcher's auto max-seq must be: compute_auto_max_seq() with the planner's vision reserve.
int expected_max_seq(xe2::VisionWeightResidency residency) {
    xe2::Qwen4VisionConfig vcfg;
    xe2::vision::load_vision_config_from_dir(g_model_dir, vcfg);
    xe2::agent::ContextSizingInput in{kFakeVram, /*tp=*/1, /*slots=*/1, kWeights,
                                      xe2::agent::parse_model_kv_spec(JsonParser::parse(kConfig))};
    in.vision_vram_bytes = xe2::vision::vision_vram_reserve_bytes(vcfg, residency);
    return xe2::agent::compute_auto_max_seq(in).max_seq;
}

std::string throws_saying(const std::vector<std::string>& args, const std::string& needle) {
    const Captured cap = run_agent(args, kFakeVram);
    if (!cap.threw) return "no exception (rc=" + std::to_string(cap.rc) + ")";
    if (cap.error.find(needle) == std::string::npos) return "threw \"" + cap.error + "\"";
    return std::string();
}

} // namespace

int main() {
    ::unsetenv("XE_VISION_RESIDENCY");
    ::unsetenv("XE_VISION_MAX_PIXELS");
    ::unsetenv("XE_SERVE_MODEL");
    ::unsetenv("XE_SERVE_API_KEY");
    const int port = closed_loopback_port();
    g_dir = fs::temp_directory_path() / ("xe-agent-vision-residency-" + std::to_string((long)::getpid()));
    const bool made = fs::create_directories(g_dir / "vision") && fs::create_directories(g_dir / "no-vision");
    if (port <= 0 || !made) {
        std::printf("[FAIL] setup: free loopback port %d, fresh temp dir %d\n", port, (int)made);
        return 1;
    }
    std::ofstream(g_dir / "vision" / "config.json") << kConfig;
    std::ofstream(g_dir / "no-vision" / "config.json") << kConfig;
    { std::ofstream f(g_dir / "vision" / "qwen4_vision.safetensors", std::ios::binary); f << "00000000"; }
    { std::ofstream f(g_dir / "explicit-vision.safetensors", std::ios::binary); f << "00000000"; }
    { std::ofstream f(g_dir / "no-vision" / "model-00001-of-00001.safetensors", std::ios::binary); f << "00000000"; }
    g_model_dir = (g_dir / "vision").string();
    const std::string p = std::to_string(port);
    const std::string harness = xe2::agent::harness_registry().front().name;

    const int vram_seq = expected_max_seq(xe2::VisionWeightResidency::Device);
    const int ram_seq = expected_max_seq(xe2::VisionWeightResidency::HostRam);
    const int auto_seq = expected_max_seq(xe2::VisionWeightResidency::Auto);
    // (3 GiB - 8 B - 1.25 GiB - reserve) / 21248 B per token, snapped down to a multiple of 8192.
    check(vram_seq == 32768 && ram_seq == 57344 && auto_seq == 65536,
          "sizing: a 3 GiB GPU fits 32768 (vram), 57344 (ram) or 65536 (lazy auto) tokens");
    check(ram_seq > vram_seq && auto_seq > ram_seq, "sizing: ram leaves more KV room than vram; lazy auto leaves the most");

    const Captured ram = run_agent({"claude", "--model", g_model_dir, "--dry-run", "--port", p, "--vision-residency", "ram"}, kFakeVram);
    const std::string ram_cmd = server_command(ram.out);
    check(!ram.threw && ram.rc == 0, "launcher: --vision-residency ram dry run succeeds");
    check(option_value(ram_cmd, "--vision-residency") == "ram", "launcher: the server command carries --vision-residency ram");
    check(option_value(ram_cmd, "--max-seq") == std::to_string(ram_seq), "launcher: ram sizes --max-seq with the encode's transient");
    check(ram.out.find("--vision-residency ram") != std::string::npos, "launcher: stdout captured the server command");

    const Captured vram = run_agent({"claude", "--model", g_model_dir, "--dry-run", "--port", p, "--vision-residency", "vram"}, kFakeVram);
    const std::string vram_cmd = server_command(vram.out);
    check(!vram.threw && vram.rc == 0 && option_value(vram_cmd, "--vision-residency") == "vram", "launcher: --vision-residency vram is forwarded");
    check(option_value(vram_cmd, "--max-seq") == std::to_string(vram_seq), "launcher: vram keeps the historical 1 GiB allowance");

    const Captured dflt = run_agent({"claude", "--model", g_model_dir, "--dry-run", "--port", p}, kFakeVram);
    check(!dflt.threw && dflt.rc == 0 && option_value(server_command(dflt.out), "--vision-residency").empty() &&
              option_value(server_command(dflt.out), "--max-seq") == std::to_string(auto_seq),
          "launcher: no flag defaults to lazy auto on the <=16 GiB discovery path");
    const Captured automatic = run_agent({harness, "--model", g_model_dir, "--dry-run", "--port", p, "--vision-residency", "auto"}, kFakeVram);
    check(!automatic.threw && automatic.rc == 0 &&
              option_value(server_command(automatic.out), "--vision-residency") == "auto" &&
              option_value(server_command(automatic.out), "--max-seq") == std::to_string(auto_seq),
          "launcher: explicit --vision-residency auto is forwarded and keeps the lazy reserve");

    const std::string explicit_weights = (g_dir / "explicit-vision.safetensors").string();
    const Captured explicit_auto = run_agent({harness, "--model", g_model_dir, "--dry-run", "--port", p,
                                             "--vision", explicit_weights, "--vision-residency", "auto"}, kFakeVram);
    check(!explicit_auto.threw && explicit_auto.rc == 0 &&
              option_value(server_command(explicit_auto.out), "--max-seq") == std::to_string(vram_seq),
          "launcher: an explicit --vision path resolves auto to eager vram sizing");

    ::setenv("XE_VISION_RESIDENCY", "ram", 1);
    const Captured env_ram = run_agent({"claude", "--model", g_model_dir, "--dry-run", "--port", p}, kFakeVram);
    ::unsetenv("XE_VISION_RESIDENCY");
    check(!env_ram.threw && env_ram.rc == 0 && option_value(server_command(env_ram.out), "--max-seq") == std::to_string(ram_seq),
          "launcher: XE_VISION_RESIDENCY=ram sizes like the flag; the server reads the environment itself");
    check(option_value(server_command(env_ram.out), "--vision-residency").empty(), "launcher: the environment default is not forwarded as a flag");

    const std::string nv = (g_dir / "no-vision").string();
    const Captured conflict = run_agent({"claude", "--model", g_model_dir, "--dry-run", "--port", p, "--vision-residency", "ram", "--no-vision"}, kFakeVram);
    check(!conflict.threw && conflict.rc == 1 &&
              conflict.err.find("--vision-residency and --no-vision cannot both be specified") != std::string::npos,
          "launcher fail-closed: --vision-residency next to --no-vision is rejected");
    // An explicit --max-seq skips the sizing step, so these two must be caught by the argument checks alone.
    check(throws_saying({"claude", "--model", g_model_dir, "--dry-run", "--port", p, "--max-seq", "4096", "--vision-residency", "nvme"},
                        "--vision-residency must be auto, vram, ram or cpu (got 'nvme')").empty(),
          "launcher fail-closed: an unknown value is rejected");
    check(throws_saying({"claude", "--model", g_model_dir, "--dry-run", "--port", p, "--vision-residency"},
                        "Missing value for --vision-residency").empty(), "launcher fail-closed: a missing value is rejected");
    check(throws_saying({"claude", "--model", nv, "--dry-run", "--port", p, "--vision-residency", "ram"}, "needs vision weights").empty(),
          "launcher fail-closed: the flag on a checkpoint without vision weights is rejected");
    ::setenv("XE_VISION_RESIDENCY", "nvme", 1);
    const Captured env_ignored = run_agent({"claude", "--model", nv, "--dry-run", "--port", p}, kFakeVram);
    check(!env_ignored.threw && env_ignored.rc == 0, "launcher: a bad environment value is ignored without vision weights");
    const Captured env_bad = run_agent({"claude", "--model", g_model_dir, "--dry-run", "--port", p}, kFakeVram);
    ::unsetenv("XE_VISION_RESIDENCY");
    check(env_bad.threw && env_bad.error.find("XE_VISION_RESIDENCY must be auto, vram, ram or cpu (got 'nvme')") != std::string::npos,
          "launcher fail-closed: a bad environment value is rejected with vision weights");
    ::setenv("XE_VISION_RESIDENCY", "ram", 1);
    const Captured flag_wins = run_agent({"claude", "--model", g_model_dir, "--dry-run", "--port", p, "--vision-residency", "vram"}, kFakeVram);
    ::unsetenv("XE_VISION_RESIDENCY");
    check(!flag_wins.threw && option_value(server_command(flag_wins.out), "--max-seq") == std::to_string(vram_seq),
          "launcher: the flag wins over the environment");

    ::setenv("XE_VISION_MAX_PIXELS", "1048576", 1);
    const int small_seq = expected_max_seq(xe2::VisionWeightResidency::HostRam);
    const Captured small = run_agent({"claude", "--model", g_model_dir, "--dry-run", "--port", p, "--vision-residency", "ram"}, kFakeVram);
    ::unsetenv("XE_VISION_MAX_PIXELS");
    check(!small.threw && small_seq != ram_seq && option_value(server_command(small.out), "--max-seq") == std::to_string(small_seq),
          "launcher: a smaller XE_VISION_MAX_PIXELS needs less transient VRAM and fits more context");

    fs::remove_all(g_dir);
    if (failures == 0) std::printf("all agent vision residency checks passed\n");
    return failures == 0 ? 0 : 1;
}
