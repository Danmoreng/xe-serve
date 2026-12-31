// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "version.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>

int main() {
    const char* commit = xe_serve_build_commit();
    assert(commit != nullptr);
    assert(std::strcmp(commit, XE_SERVE_BUILD_COMMIT) == 0);
    assert(std::strlen(commit) > 0);
    std::printf("test_version_commit_cpu: PASS (commit=%s)\n", commit);
    return 0;
}
