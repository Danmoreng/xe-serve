#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

# Rebuild the pre-port kernel binaries that tests/test_qwen38_kernels_gpu.cpp compares against.
# Builds from `git archive <rev>`, never from the working tree, so the baseline cannot pick up edits.
#   tests/build_prior_kernels.sh [REV=cae1aad] [OUT=.baseline_bins]
set -euo pipefail
REV="${1:-cae1aad}"
OUT="${2:-.baseline_bins}"
ROOT="$(git rev-parse --show-toplevel)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git -C "$ROOT" archive "$REV" kernels | tar -x -C "$TMP"
STEMS=(qwen4_moe_kernels qwen4_moe_kernels_decode128 qwen4_i8_tiers_decode128 qwen4_ops_decode128 qwen4_ops)
ONLY_STEMS="$(IFS=,; echo "${STEMS[*]}")" bash "$TMP/kernels/build_all.sh"
mkdir -p "$ROOT/$OUT"
for s in "${STEMS[@]}"; do cp "$TMP/kernels/${s}_bmg_g31.bin" "$ROOT/$OUT/"; done
echo "baseline ($REV) bmg_g31 binaries in $OUT:"; sha256sum "$ROOT/$OUT"/*.bin
