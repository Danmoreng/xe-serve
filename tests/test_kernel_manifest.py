#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Keeps hand-written kernel lists in step with the code. No GPU or ocloc needed.

1. install.sh lists exactly the required and optional modules kernels/build_all.sh builds.
2. In a module whose 0-spill gate checks only a prefix list, every kernel that src/ loads is on the list.
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
build = (ROOT / "kernels/build_all.sh").read_text()
targets = ast.literal_eval(build[build.index("TARGETS = ["):build.index("def ze_info_text")].split("=", 1)[1].strip())
installed = re.search(r'^KERNEL_STEMS="([^"]*)"', (ROOT / "install.sh").read_text(), re.M).group(1).split()
optional = re.search(r'^OPTIONAL_KERNEL_STEMS="([^"]*)"', (ROOT / "install.sh").read_text(), re.M).group(1).split()

failures = [f"install.sh and build_all.sh differ on module {s}"
            for s in sorted({t[0] for t in targets} ^ set(installed + optional))]

gated = {t[0]: t[5] for t in targets if not t[4]}
load = re.compile(r'\b(\w+)\s*=\s*[\w.\->]*load_module\(\s*[^,]+,\s*"(\w+)"')
lookup = re.compile(r'(?:try_)?get_kernel\(\s*([^,;]+?)\s*,\s*"(\w+)"')
sources = {p: p.read_text() for p in sorted((ROOT / "src").rglob("*.[ch]pp"))}
# A module handle may be declared in one file and used through another (target_.mod_q4_128_).
shared = {}
for text in sources.values():
    for var, stem in load.findall(text):
        shared.setdefault(var, set()).add(stem)
checked = 0
for path, text in sources.items():
    local = {}
    for var, stem in load.findall(text):
        local.setdefault(var, set()).add(stem)
    for expr, kernel in lookup.findall(text):
        var = re.findall(r"\w+", expr)[-1]
        for stem in local.get(var, shared.get(var, set())) & gated.keys():
            checked += 1
            # A name built at run time ("hf_decode_fused_m" + ...) is checked by its literal prefix.
            if not kernel.startswith(gated[stem]):
                failures.append(f"{path.name}: {kernel} is loaded from {stem} but its 0-spill gate skips it")

if checked == 0:
    failures.append("no kernel lookups found: the source patterns no longer match")
for f in sorted(set(failures)):
    print(f"[FAIL] {f}")
if not failures:
    print(f"[PASS] {len(installed)} required and {len(optional)} optional modules listed, "
          f"{checked} gated kernel lookups covered")
sys.exit(1 if failures else 0)
