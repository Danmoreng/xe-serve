#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Unit checks for audit_static.py parallel gcc -E caching and C++ warning gate ordering."""
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import audit_static  # noqa: E402


def main():
    # 1. Shared gcc -E cache executes each (path, defs) pair only once.
    audit_static._GCC_E_CACHE.clear()
    calls = []

    def fake_run(cmd, capture_output=True, text=True):
        calls.append(tuple(cmd))
        return mock.Mock(returncode=0, stdout=f"/* {cmd[-1]} */", stderr="")

    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, "a.cl")
        p2 = os.path.join(td, "b.cl")
        Path(p1).write_text("")
        Path(p2).write_text("")
        with mock.patch.object(audit_static.subprocess, "run", side_effect=fake_run):
            audit_static._warm_gcc_e([(p1, ()), (p1, ()), (p2, ("-DFOO=1",)), (p1, ())], jobs=2)
            rc, out, _err = audit_static._gcc_e(p1, ())
            assert rc == 0 and p1 in out
            rc2, out2, _err2 = audit_static._gcc_e(p2, ("-DFOO=1",))
            assert rc2 == 0 and p2 in out2
            assert len(calls) == 2, f"expected 2 unique gcc -E calls, got {len(calls)}: {calls}"

    # 2. _default_jobs respects explicit _AUDIT_JOBS override and stays >= 1.
    prev = audit_static._AUDIT_JOBS
    try:
        audit_static._AUDIT_JOBS = 3
        assert audit_static._default_jobs() == 3
        audit_static._AUDIT_JOBS = None
        assert audit_static._default_jobs() >= 1
    finally:
        audit_static._AUDIT_JOBS = prev

    # 3. check_cpp_warnings reports errors in deterministic sorted path order even in parallel.
    fake_files = ["/tmp/b.cpp", "/tmp/a.cpp"]

    def fake_check(path):
        return path, 1, [f"{path}:1: error: boom"]

    with mock.patch.object(audit_static.glob, "glob", return_value=fake_files), \
         mock.patch.object(audit_static.os.path, "getsize", side_effect=lambda p: 10 if p.endswith("b.cpp") else 100), \
         mock.patch.object(audit_static, "_check_single_cpp_warnings", side_effect=fake_check):
        try:
            audit_static.check_cpp_warnings(jobs=2)
            raise AssertionError("expected AssertionError for failing fake files")
        except AssertionError as e:
            msg = str(e)
            assert msg.index("/tmp/a.cpp") < msg.index("/tmp/b.cpp"), msg

    print("test_audit_static_parallel: PASS")


if __name__ == "__main__":
    main()
