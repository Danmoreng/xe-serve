#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU-free checks of the NemotronH logit-parity gate: its manifest is complete, and each of its three rules
fails when, and only when, it should."""
import array
import importlib.util
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gate", HERE / "test_nemotron_h_logit_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

fails = 0


def check(cond, msg):
    global fails
    print(("ok   " if cond else "FAIL ") + msg)
    fails += 0 if cond else 1


man = gate.load_manifest()
names = [p["name"] for p in man["prompts"]]
check(len(names) >= 5 and len(set(names)) == len(names), f"manifest holds {len(names)} distinct prompts")
check(all(p["ids"] and all(isinstance(i, int) and 0 <= i < 131072 for i in p["ids"]) for p in man["prompts"]),
      "prompt ids are non-empty and inside the vocabulary")
check(all(len(p["ref_sha256"]) == 64 and int(p["ref_sha256"], 16) >= 0 for p in man["prompts"]),
      "every prompt pins its reference by SHA-256")
th = man["thresholds"]
check(th["argmax_must_match"] is True and 0 < th["mean_of_means_max"] < th["worst_max_abs_max"], "thresholds present")

# The scalar path's measured rows sit inside the gate.
rows = [("tf5", 0.0550, 0.3940, 1044, 1044), ("par0", 0.1078, 0.7755, 2000, 2000), ("par1", 0.1877, 1.2478, 15085, 15085),
        ("par2", 0.0560, 0.3698, 1095, 1095), ("par3", 0.0924, 0.9430, 1095, 1095)]
check(gate.decide(rows, th)[0], "scalar-path rows pass")
# A single prompt over the old 0.055 line does not fail the gate on its own.
one = [rows[0][:1] + (0.104,) + rows[0][2:]] + rows[1:]
check(gate.decide(one, th)[0], "one prompt at 0.104 alone does not fail (noise on one prompt)")
# Each rule fails by itself.
hi = [(n, m * 1.2, x, g, r) for n, m, x, g, r in rows]
ok, why = gate.decide(hi, th)
check(not ok and "mean of means" in why[0], "mean of means 1.2x the scalar path fails")
big = rows[:1] + [rows[1][:2] + (1.30,) + rows[1][3:]] + rows[2:]
ok, why = gate.decide(big, th)
check(not ok and "worst max" in why[0], "one max of 1.30 fails")
flip = rows[:4] + [("par3", 0.0924, 0.9430, 7, 1095)]
ok, why = gate.decide(flip, th)
check(not ok and "first token" in why[0], "a first-token mismatch fails")

# score() on a known row, through the same little-endian file format the engine writes.
with tempfile.TemporaryDirectory() as td:
    g, r = array.array("f", [1.0, 4.0, -2.0, 0.5]), array.array("f", [1.5, 3.0, -2.0, 0.5])
    for a, f in ((g, "g.f32"), (r, "r.f32")):
        b = array.array("f", a)
        if sys.byteorder != "little":
            b.byteswap()
        (Path(td) / f).write_bytes(b.tobytes())
    m, x, ag, ar = gate.score(gate.read_f32(Path(td) / "g.f32"), gate.read_f32(Path(td) / "r.f32"))
    check(abs(m - 0.375) < 1e-9 and abs(x - 1.0) < 1e-9 and ag == 1 and ar == 1, f"score: mean {m} max {x} argmax {ag}/{ar}")
try:
    gate.score(array.array("f", [1.0]), array.array("f", [1.0, 2.0]))
    check(False, "rows of different length are rejected")
except ValueError:
    check(True, "rows of different length are rejected")

print(f"{'FAIL' if fails else 'PASS'}: {fails} failed")
sys.exit(1 if fails else 0)
