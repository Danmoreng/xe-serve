#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""`changes` job of ci.yml: decide which jobs a pull request needs.

Reads the changed paths (one per line) on stdin and appends `kernels=<true|false>` and
`docs_only=<true|false>` to `$GITHUB_OUTPUT` (or stdout when the variable is not set, for tests).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from xe_pr_status import classify_changes  # noqa: E402


def main():
    paths = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
    outputs = classify_changes(paths)
    text = "".join(f"{key}={value}\n" for key, value in outputs.items())
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
