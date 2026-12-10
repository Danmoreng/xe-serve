#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Add (or check) the SPDX license header on every tracked source file.

Covers git-tracked C++, OpenCL, Rust, Python and shell files under src/,
kernels/, tests/ and tools/. The header goes after a shebang line and before
everything else. The script is idempotent: a file that already carries an
`SPDX-License-Identifier:` line in its first lines is left untouched.

  python3 tests/add_spdx_headers.py          # write headers
  python3 tests/add_spdx_headers.py --check  # exit 1 if any file lacks one

tests/audit_static.py imports `missing_headers()` as a gate.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIRS = ("src/", "kernels/", "tests/", "tools/")
SLASH_EXTS = {".cpp", ".hpp", ".cl", ".rs"}
HASH_EXTS = {".py", ".sh"}
SPDX = "SPDX-License-Identifier: Apache-2.0"
COPYRIGHT = "Copyright 2026 xe-serve contributors"
SCAN_LINES = 5


def tracked_sources():
    r = subprocess.run(["git", "-C", ROOT, "ls-files", "-z", *SOURCE_DIRS], capture_output=True, text=True, check=True)
    return [p for p in r.stdout.split("\0") if p and os.path.splitext(p)[1] in SLASH_EXTS | HASH_EXTS]


def has_header(text):
    return any("SPDX-License-Identifier:" in line for line in text.split("\n", SCAN_LINES)[:SCAN_LINES])


def with_header(text, ext):
    """Return text with the header inserted after an optional shebang; unchanged if present."""
    if has_header(text):
        return text
    prefix = "//" if ext in SLASH_EXTS else "#"
    header = f"{prefix} {SPDX}\n{prefix} {COPYRIGHT}\n"
    shebang = ""
    if text.startswith("#!"):
        shebang, _, text = text.partition("\n")
        shebang += "\n"
    # A separating blank line keeps the header from fusing with the first statement or comment.
    sep = "" if text.startswith("\n") or not text else "\n"
    return shebang + header + sep + text


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8", newline="") as f:
        return f.read()


def missing_headers():
    return [p for p in tracked_sources() if not has_header(read(p))]


def main(argv):
    if argv[1:] == ["--check"]:
        missing = missing_headers()
        for p in missing:
            print(f"missing SPDX header: {p}")
        return 1 if missing else 0
    if argv[1:]:
        print(__doc__)
        return 2
    changed = 0
    for rel in tracked_sources():
        text = read(rel)
        new = with_header(text, os.path.splitext(rel)[1])
        if new != text:
            with open(os.path.join(ROOT, rel), "w", encoding="utf-8", newline="") as f:
                f.write(new)
            changed += 1
    print(f"added SPDX header to {changed} file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
