#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Keeps the `// @parity-family:` annotations in `kernels/` load-bearing (GPU-free).

`audit_static.check_math_family_consistency()` can only catch math/contract drift inside a
family that has at least two tagged members, and it says nothing when an annotation is dropped
or misspelled: the kernel simply stops being checked. Both failure modes are silent, so this
test pins the tag set and the checker's coverage instead of trusting the `0 mismatches` line.
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import audit_static  # noqa: E402

TAG_RE = re.compile(r"//\s*@parity-family:\s*([A-Za-z0-9_.-]+)")

# Families that must stay tagged. A decode/prefill/verify family that loses its tags stops
# being drift-checked, so removing one is a silent loss of the gate and has to be a code change
# to this list, not an accident in a comment edit.
EXPECTED_FAMILIES = {
    "hy41_decode_prefill_verify": 4,
    "inkling2_decode_verify": 2,
    "qwen3_hybrid_decode_verify": 3,
    "dflash_xmx_verify": 3,
    "kroq_decode_verify": 2,
}


def collect_families():
    families = {}
    for path in sorted((ROOT / "kernels").glob("*.cl")):
        m = TAG_RE.search(path.read_text(encoding="utf-8", errors="ignore"))
        if m:
            families.setdefault(m.group(1), []).append(path.name)
    return families


def main() -> int:
    families = collect_families()

    for fam, want in EXPECTED_FAMILIES.items():
        assert fam in families, f"missing // @parity-family: {fam} annotation (family lost its drift gate)"
        assert len(families[fam]) == want, (
            f"parity-family '{fam}' has {len(families[fam])} tagged files, expected {want}: "
            f"{sorted(families[fam])}"
        )

    # A one-member family is skipped by the checker, so its tag buys nothing. Fail instead of
    # letting a typo produce a family of one that reports as tagged-but-unchecked.
    lonely = {fam: files for fam, files in families.items() if len(files) < 2}
    assert not lonely, f"single-file parity families are never checked: {lonely}"

    # The real kernel tree must pass the gate it is annotated for (positive control).
    audit_static.check_math_family_consistency(str(ROOT / "kernels"))

    print(f"[PASS] test_parity_family_tags ({len(families)} families, all checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
