// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Single source of the release version shown by --version, /health, /v1/capabilities and the
// update check. Keep in sync with project(VERSION) in CMakeLists.txt.
#define XE_SERVE_VERSION "0.20.1"

// Kernel pack this binary is built for. Keep equal to KERNEL_PACK_VERSION / KERNELS_SHA256 in
// install.sh (tests/audit_static.py enforces it). The binary does not verify the pack at runtime;
// these values describe the compatible pack, not the files on disk.
#define XE_SERVE_KERNEL_PACK_VERSION "v0.20.0"
#define XE_SERVE_KERNEL_PACK_SHA256 "540c9ff88a05590ef2cb5538a01248bca97d2278a07caa190256472df3fee684"
#define XE_SERVE_KERNEL_PACK_SCHEMA 1

// Frozen HTTP API major version and the feature bits --version reports. Removing or renaming an
// existing /v1/capabilities key is an api v2 event; adding keys is not.
#define XE_SERVE_API_VERSION "v1"
#define XE_SERVE_CAPABILITIES_SCHEMA 1
#define XE_SERVE_FEATURES "dflash,mtp,vision,loop,tp,lora,responses-beta"

// Git commit of the build (12 hex). "unknown" outside a git checkout (release tarballs, Docker
// build context). CMake defines XE_SERVE_BUILD_COMMIT_EXTERN on consumers and supplies the string
// from a tiny generated TU so commits/rebases never invalidate PCHs or engine object caches.
#ifndef XE_SERVE_BUILD_COMMIT
#define XE_SERVE_BUILD_COMMIT "unknown"
#endif

#ifdef XE_SERVE_BUILD_COMMIT_EXTERN
const char* xe_serve_build_commit() noexcept;
#else
inline const char* xe_serve_build_commit() noexcept {
    return XE_SERVE_BUILD_COMMIT;
}
#endif
