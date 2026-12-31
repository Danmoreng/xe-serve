#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Verifies src/secret_args.hpp hides --api-key / --hf-token values from /proc/<pid>/cmdline.

Compiles a small driver that masks its own argv right after parsing, then asserts the kernel-visible
command line (/proc/self/cmdline, what ps shows) no longer contains the raw secrets, the masked
placeholders keep the original byte lengths, and non-secret arguments are untouched.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DRIVER_SRC = r"""
#include "secret_args.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

static std::string read_self_cmdline() {
    std::ifstream in("/proc/self/cmdline", std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    std::string key;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--api-key") == 0) key = argv[i + 1];
    if (key.empty()) { std::fprintf(stderr, "driver: missing --api-key\n"); return 2; }
    const std::string inline_token = "hf_inline_token";   // fixed length, checked below
    xe2::mask_secret_argv(argc, argv);

    const std::string cmdline = read_self_cmdline();
    const std::string masked(key.size(), '*');
    bool ok = true;
    const auto check = [&](bool cond, const char* what) {
        if (!cond) { std::fprintf(stderr, "FAIL: %s\n", what); ok = false; }
    };
    check(cmdline.find(key) == std::string::npos, "raw --api-key value visible in /proc/self/cmdline");
    // Build needles with explicit '\0' appends: std::string(const char*) would truncate at the NUL.
    const std::string sep("\0", 1);
    check(cmdline.find(std::string("--api-key") + sep + masked + sep) != std::string::npos,
          "--api-key value not masked with the original length");
    check(cmdline.find(std::string("--hf-token=") + std::string(inline_token.size(), '*') + sep) != std::string::npos,
          "inline --hf-token=value not masked");
    check(cmdline.find(inline_token) == std::string::npos, "raw --hf-token value visible in /proc/self/cmdline");
    check(cmdline.find("router_split") == std::string::npos &&
          cmdline.find("router_inline") == std::string::npos, "raw controller key visible in cmdline");
    check(cmdline.find(std::string("--control-api-key") + sep + std::string(12, '*') + sep) != std::string::npos &&
          cmdline.find(std::string("--control-api-key=") + std::string(13, '*') + sep) != std::string::npos,
          "controller key not masked with original length");
    check(cmdline.find(std::string("--model") + sep + "/keep/me" + sep) != std::string::npos,
          "non-secret --model value was modified");
    check(cmdline.find(std::string("--port") + sep + "8000" + sep) != std::string::npos,
          "non-secret --port value was modified");
    // The parsed copy taken before masking must still hold the real key.
    check(key == "SUPERSECRET123", "pre-parse copy of the key was corrupted");
    std::printf(ok ? "OK\n" : "");
    return ok ? 0 : 1;
}
"""


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        src = td_path / "driver.cpp"
        src.write_text(DRIVER_SRC, encoding="utf-8")
        exe = td_path / "driver"
        cxx = os.environ.get("CXX", "g++")
        build = subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "src"),
             str(src), "-o", str(exe)],
            capture_output=True, text=True,
        )
        if build.returncode != 0:
            print(build.stdout + build.stderr)
            return 1
        run = subprocess.run(
            [str(exe), "serve", "--api-key", "SUPERSECRET123", "--model", "/keep/me",
             "--hf-token=hf_inline_token", "--port", "8000",
             "--control-api-key", "router_split", "--control-api-key=router_inline"],
            capture_output=True, text=True,
        )
        print(run.stdout, end="")
        print(run.stderr, end="", file=sys.stderr)
        return run.returncode


if __name__ == "__main__":
    sys.exit(main())