// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Single source of the release version shown by --version, /health, /v1/capabilities and the
// update check. Keep in sync with project(VERSION) in CMakeLists.txt.
#define XE_SERVE_VERSION "0.14.0"

// Kernel pack this binary is built for. Keep equal to KERNEL_PACK_VERSION / KERNELS_SHA256 in
// install.sh (tests/audit_static.py enforces it). The binary does not verify the pack at runtime;
// these values describe the compatible pack, not the files on disk.
#define XE_SERVE_KERNEL_PACK_VERSION "v0.14.0"
#define XE_SERVE_KERNEL_PACK_SHA256 "3406a1f5c9430c8cf550ee67672eff83edd66be2342a4e0fdff2991fcb977f6d"
#define XE_SERVE_KERNEL_PACK_SCHEMA 1

// Frozen HTTP API major version and the feature bits --version reports. Removing or renaming an
// existing /v1/capabilities key is an api v2 event; adding keys is not.
#define XE_SERVE_API_VERSION "v1"
#define XE_SERVE_CAPABILITIES_SCHEMA 1
#define XE_SERVE_FEATURES "dflash,mtp,vision,loop,tp,lora,responses-beta"

// Git commit of the build, set by CMake at configure time (12 hex). "unknown" outside a git
// checkout (release tarballs, Docker build context).
#ifndef XE_SERVE_BUILD_COMMIT
#define XE_SERVE_BUILD_COMMIT "unknown"
#endif
