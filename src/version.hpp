// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Single source of the release version shown by --version, /health, /v1/capabilities and the
// update check. Keep in sync with project(VERSION) in CMakeLists.txt.
#define XE_SERVE_VERSION "0.13.0"

// Kernel pack this binary is built for. Keep equal to KERNEL_PACK_VERSION / KERNELS_SHA256 in
// install.sh (tests/audit_static.py enforces it). The binary does not verify the pack at runtime;
// these values describe the compatible pack, not the files on disk.
#define XE_SERVE_KERNEL_PACK_VERSION "v0.13.0"
#define XE_SERVE_KERNEL_PACK_SHA256 "bac8ed05589c986cc3af49465ce07518d579d123d595ac60506c1f350af26e2b"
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
