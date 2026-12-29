#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

# 1-command local PR pre-flight (no GPU required).
# Runs the exact static gates, manifest checks, and CPU unit suites executed by GitHub CI.
set -euo pipefail

cd "$(dirname "$0")/.."

FAST=0
for arg in "$@"; do
  case "$arg" in
    --fast) FAST=1 ;;
    -h|--help)
      echo "Usage: ./scripts/check-pr.sh [--fast]"
      echo "  Default: runs all 19 static gates, manifest/parity gates, and all C++ & Python CPU test suites."
      echo "  --fast:  runs only the static, manifest, parity, and pack-pin gates (~3 seconds)."
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

echo "==> [1/4] Static gates (audit_static.py)..."
python3 tests/audit_static.py

echo "==> [2/4] Kernel manifest, parity matrix, spill & pack-pin gates..."
python3 tests/test_kernel_manifest.py
python3 tests/test_async_prefix_snapshot_protocol.py
python3 tests/test_kernel_spill_gate.py
python3 tests/test_install_pack_pin.py
python3 tests/test_engine_parity_matrix.py
python3 tests/test_ratchet.py
python3 scripts/perf/scorecard.py --validate

if [ "$FAST" -eq 1 ]; then
  echo ""
  echo "ALL FAST PR GATES PASSED! Run './scripts/check-pr.sh' without --fast before pushing."
  exit 0
fi

echo "==> [3/4] C++20 CPU unit suites (-Werror)..."
python3 tests/cpu_suites.py --group cpp --jobs "$(nproc)"

echo "==> [4/4] Python CPU suites..."
python3 tests/cpu_suites.py --group py

echo ""
echo "ALL PR PRE-FLIGHT GATES PASSED!"
