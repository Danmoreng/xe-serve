// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only policy checks for the Level-Zero zero-spill load/dispatch gate.
// Build from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_kernel_spill_gate_cpu.cpp -o /tmp/test_kernel_spill_gate_cpu
#include "kernel_spill_gate.hpp"
#include <cstdio>
#include <string>

namespace {
int g_pass = 0;
int g_fail = 0;
void check(bool ok, const char* what) {
    if (ok) ++g_pass;
    else {
        ++g_fail;
        std::printf("[FAIL] %s\n", what);
    }
}
}  // namespace

int main() {
    using xe2::KernelSpillCreateAction;
    check(!xe2::kernel_spill_override_enabled(nullptr), "unset override must not allow spills");
    check(!xe2::kernel_spill_override_enabled(""), "empty override must not allow spills");
    check(!xe2::kernel_spill_override_enabled("0"), "override 0 must not allow spills");
    check(!xe2::kernel_spill_override_enabled("true"), "non-exact override must not allow spills");
    check(!xe2::kernel_spill_override_enabled("10"), "prefix override must not allow spills");
    check(xe2::kernel_spill_override_enabled("1"), "override 1 must allow spills");

    check(xe2::kernel_spill_create_action(0, false, false) == KernelSpillCreateAction::None,
          "zero-spill required kernel must load");
    check(xe2::kernel_spill_create_action(0, true, false) == KernelSpillCreateAction::None,
          "zero-spill optional kernel must load");
    check(xe2::kernel_spill_create_action(32, false, false) == KernelSpillCreateAction::FailAtCreate,
          "spilling required kernel must fail at creation");
    check(xe2::kernel_spill_create_action(32, true, false) == KernelSpillCreateAction::FailAtFirstDispatch,
          "spilling optional probe must fail only when dispatched");
    check(xe2::kernel_spill_create_action(32, false, true) == KernelSpillCreateAction::None,
          "override must allow required kernel creation");
    check(xe2::kernel_spill_create_action(32, true, true) == KernelSpillCreateAction::None,
          "override must allow optional kernel creation");

    check(!xe2::kernel_spill_blocks_dispatch(0, false), "zero-spill kernel must dispatch");
    check(xe2::kernel_spill_blocks_dispatch(1, false), "spilling kernel must not dispatch without override");
    check(!xe2::kernel_spill_blocks_dispatch(1, true), "override must permit dispatch");

    std::printf("%s (%d checks)\n", g_fail ? "FAILED" : "ALL PASS", g_pass + g_fail);
    return g_fail ? 1 : 0;
}
