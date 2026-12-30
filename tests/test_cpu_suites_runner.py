#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Unit tests for tests/cpu_suites.py runner helpers (compute-win optimizations)."""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
import cpu_suites  # noqa: E402


class CpuSuitesRunnerTests(unittest.TestCase):
    def test_default_jobs_caps_by_mem_avail(self):
        with mock.patch.object(cpu_suites, "_mem_avail_gb", return_value=6.0), \
             mock.patch("os.cpu_count", return_value=16):
            self.assertEqual(cpu_suites._default_jobs(mem_gb_per_job=2.0), 3)

    def test_default_jobs_caps_by_cpu_count(self):
        with mock.patch.object(cpu_suites, "_mem_avail_gb", return_value=128.0), \
             mock.patch("os.cpu_count", return_value=8):
            self.assertEqual(cpu_suites._default_jobs(mem_gb_per_job=2.0), 8)

    def test_default_jobs_minimum_one_on_low_mem(self):
        with mock.patch.object(cpu_suites, "_mem_avail_gb", return_value=0.5), \
             mock.patch("os.cpu_count", return_value=16):
            self.assertEqual(cpu_suites._default_jobs(mem_gb_per_job=2.0), 1)

    def test_default_jobs_fallback_when_mem_unknown(self):
        with mock.patch.object(cpu_suites, "_mem_avail_gb", return_value=0.0), \
             mock.patch("os.cpu_count", return_value=12):
            self.assertEqual(cpu_suites._default_jobs(mem_gb_per_job=2.0), 12)

    def test_shared_obj_key_folds_wuninitialized_with_wall(self):
        k1 = cpu_suites._shared_obj_key(
            "src/tokenizer.cpp",
            ("-O2", "-Wall", "-Wextra", "-Werror"),
            ("-ffunction-sections", "-fdata-sections", "-pthread"),
        )
        k2 = cpu_suites._shared_obj_key(
            "src/tokenizer.cpp",
            ("-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"),
            ("-DXE_SAFETENSORS_CPU_ONLY", "-Wl,--gc-sections", "-lpthread"),
        )
        self.assertEqual(k1, k2)

    def test_shared_obj_key_keeps_wuninitialized_without_wall(self):
        k1 = cpu_suites._shared_obj_key("src/tokenizer.cpp", ("-O2", "-Werror"), ())
        k2 = cpu_suites._shared_obj_key("src/tokenizer.cpp", ("-O2", "-Wuninitialized", "-Werror"), ())
        self.assertNotEqual(k1, k2)

    def test_shared_obj_key_scopes_cpu_only_to_safetensors(self):
        k1 = cpu_suites._shared_obj_key("src/safetensors.cpp", ("-O2", "-Wall"), ())
        k2 = cpu_suites._shared_obj_key("src/safetensors.cpp", ("-O2", "-Wall"), ("-DXE_SAFETENSORS_CPU_ONLY",))
        self.assertNotEqual(k1, k2)

    def test_changed_suite_names_maps_tests_and_srcs(self):
        fake_suites = [
            cpu_suites.cpp("test_a", srcs=("src/tokenizer.cpp",)),
            cpu_suites.cpp("test_b", srcs=("src/safetensors.cpp",)),
            cpu_suites.py("test_c"),
        ]
        cp = subprocess.CompletedProcess(
            args=["git", "diff", "--name-only", "origin/main"],
            returncode=0,
            stdout="src/tokenizer.cpp\ntests/test_c.py\n",
            stderr="",
        )
        with mock.patch("subprocess.run", return_value=cp):
            names = cpu_suites._changed_suite_names("origin/main", fake_suites)
        self.assertEqual(names, {"test_a", "test_c"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
