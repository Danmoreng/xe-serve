#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Unit tests for scripts/xe-exec and scripts/check-pr.sh."""

import fcntl
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
XE_EXEC = ROOT / "scripts/xe-exec"
CHECK_PR = ROOT / "scripts/check-pr.sh"


class XeExecAndCheckPrTests(unittest.TestCase):
    def test_bash_syntax(self):
        for script in (XE_EXEC, CHECK_PR):
            r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"bash -n failed for {script}: {r.stderr}")

    def test_gpu_lock_uses_unhyphenated_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "TMPDIR": tmp, "XE_GPU_LOCK_DIR": tmp, "XE_EXEC_MIN_FREE_MB": "0"}
            r = subprocess.run(
                [str(XE_EXEC), "--gpu-lock", "0", "--", "bash", "-c", "echo $ZE_AFFINITY_MASK"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("0", r.stdout)
            self.assertTrue((Path(tmp) / "xe-gpu0.lock").exists())
            self.assertFalse((Path(tmp) / "xe-gpu-0.lock").exists())

    def test_gpu_lock_blocks_when_held(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "xe-gpu1.lock"
            with lock_path.open("w") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                env = {**os.environ, "TMPDIR": tmp, "XE_GPU_LOCK_DIR": tmp, "XE_EXEC_MIN_FREE_MB": "0"}
                r = subprocess.run(
                    [str(XE_EXEC), "--gpu-lock", "1,0", "--", "true"],
                    env=env, capture_output=True, text=True,
                )
            self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            self.assertIn("xe-gpu1.lock", r.stderr)

    def test_multi_gpu_lock_acquires_both_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "TMPDIR": tmp, "XE_GPU_LOCK_DIR": tmp, "XE_EXEC_MIN_FREE_MB": "0"}
            r = subprocess.run(
                [str(XE_EXEC), "--gpu-lock", "1,0", "--", "bash", "-c", "echo mask=$ZE_AFFINITY_MASK"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("mask=1,0", r.stdout)
            self.assertTrue((Path(tmp) / "xe-gpu0.lock").exists())
            self.assertTrue((Path(tmp) / "xe-gpu1.lock").exists())

    def test_invalid_gpu_lock_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "TMPDIR": tmp, "XE_GPU_LOCK_DIR": tmp, "XE_EXEC_MIN_FREE_MB": "0"}
            r = subprocess.run(
                [str(XE_EXEC), "--gpu-lock", "0;id", "--", "true"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_free_disk_preflight_blocks_low_space(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "TMPDIR": tmp, "XE_EXEC_MIN_FREE_MB": "999999999"}
            r = subprocess.run(
                [str(XE_EXEC), "--", "true"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 5, r.stdout + r.stderr)
            self.assertIn("XE_EXEC_MIN_FREE_MB", r.stderr)

    def test_check_pr_help_text(self):
        r = subprocess.run([str(CHECK_PR), "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("XE_JOBS", r.stdout)
        self.assertNotIn("~3 seconds", r.stdout)
        self.assertNotIn("all 19 static gates", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
