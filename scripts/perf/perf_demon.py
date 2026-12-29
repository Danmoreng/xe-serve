#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Perf Demon: continuous roofline, scaling, and stagnation triage against perf/goals.json.

Reads one or more chronological benchmark receipts (JSON) and emits a ranked
optimization backlog plus stagnation alarms whenever consecutive runs plateau
below target. Runs 100% CPU-side (zero GPU access).

Usage:
  python3 scripts/perf/perf_demon.py --dry-run
  python3 scripts/perf/perf_demon.py --history r1.json r2.json r3.json [--format md|json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "perf"))

from scorecard import DEFAULT_GOALS, evaluate_receipt, load_goals  # noqa: E402


def analyze_history(goals: dict[str, Any], receipts: list[dict[str, Any]]) -> dict[str, Any]:
    if not receipts:
        raise ValueError("Need at least one receipt")

    pol = goals["stagnation_policy"]
    max_flat = int(pol["max_flat_runs"])
    min_delta_pct = float(pol["min_meaningful_delta_pct"])

    reports = [evaluate_receipt(goals, r) for r in receipts]
    latest = reports[-1]

    # Collect per-subsystem value series across chronological receipts.
    series: dict[str, list[float]] = {}
    for rep in reports:
        for row in rep["rows"]:
            series.setdefault(row["id"], []).append(float(row["value"]))

    findings: list[dict[str, Any]] = []
    for row in latest["rows"]:
        sid = row["id"]
        vals = series.get(sid, [row["value"]])
        stagnant = False
        flat_run_count = 0
        if len(vals) >= max_flat and row["status"] != "GREEN":
            tail = vals[-max_flat:]
            base = tail[0] if tail[0] > 0 else 1e-9
            max_move_pct = max(abs(v - tail[0]) / base * 100.0 for v in tail[1:])
            if max_move_pct < min_delta_pct:
                stagnant = True
                flat_run_count = max_flat

        rel_gap = (row["gap_to_target"] / row["target"]) if row["target"] > 0 else 0.0
        severity_mult = 2.0 if row["status"] == "RED" else (1.0 if row["status"] == "AMBER" else 0.0)
        stagnation_bonus = 0.5 if stagnant else 0.0
        score = round((rel_gap * row["priority_weight"] * severity_mult) + stagnation_bonus, 4)

        if row["status"] != "GREEN" or stagnant:
            action = (
                pol["action_on_stagnation"]
                if stagnant
                else (
                    "Investigate hard floor/correctness breach before any new tuning."
                    if row["status"] == "RED"
                    else "Profile bottleneck (TS-MBU / roofline) and propose one falsifiable kernel or schedule hypothesis."
                )
            )
            findings.append(
                {
                    "id": sid,
                    "status": row["status"],
                    "value": row["value"],
                    "floor": row["floor"],
                    "target": row["target"],
                    "unit": row["unit"],
                    "roofline_pct": row["roofline_pct"],
                    "stagnant": stagnant,
                    "flat_runs": flat_run_count,
                    "priority_score": score,
                    "reasons": row["reasons"],
                    "recommended_action": action,
                }
            )

    findings.sort(key=lambda x: (-x["priority_score"], x["id"]))
    return {
        "latest_commit": latest["commit"],
        "receipts_analyzed": len(receipts),
        "overall": latest["overall"],
        "alarms": findings,
    }


def synthetic_dry_run_receipts() -> list[dict[str, Any]]:
    """Deterministic self-check receipts modeling a flat 10k prefill + low TP2 scaling."""
    return [
        {
            "commit": "sim-1",
            "measurements": [
                {"id": "qwen4_35b_exl3_b70_decode", "value": 112.0, "vram_mb": 29100, "ndiff": 0, "spill_bytes": 0},
                {"id": "qwen4_35b_exl3_b70_prefill", "value": 10100.0, "vram_mb": 29500, "ndiff": 0, "spill_bytes": 0},
                {"id": "qwen4_35b_tp2_scaling", "value": 1.23, "vram_mb": 28000, "ndiff": 0, "spill_bytes": 0},
            ],
        },
        {
            "commit": "sim-2",
            "measurements": [
                {"id": "qwen4_35b_exl3_b70_decode", "value": 114.0, "vram_mb": 29100, "ndiff": 0, "spill_bytes": 0},
                {"id": "qwen4_35b_exl3_b70_prefill", "value": 10140.0, "vram_mb": 29500, "ndiff": 0, "spill_bytes": 0},
                {"id": "qwen4_35b_tp2_scaling", "value": 1.24, "vram_mb": 28000, "ndiff": 0, "spill_bytes": 0},
            ],
        },
        {
            "commit": "sim-3",
            "measurements": [
                {"id": "qwen4_35b_exl3_b70_decode", "value": 115.0, "vram_mb": 29100, "ndiff": 0, "spill_bytes": 0},
                {"id": "qwen4_35b_exl3_b70_prefill", "value": 10180.0, "vram_mb": 29500, "ndiff": 0, "spill_bytes": 0},
                {"id": "qwen4_35b_tp2_scaling", "value": 1.23, "vram_mb": 28000, "ndiff": 0, "spill_bytes": 0},
            ],
        },
    ]


def render_markdown(res: dict[str, Any]) -> str:
    lines = [
        f"### Perf Demon Triage (`{res['latest_commit']}`, {res['receipts_analyzed']} run(s)) — **{res['overall']}**",
        "",
    ]
    if not res["alarms"]:
        lines.append("All measured subsystems are GREEN and on target. No action needed.")
        return "\n".join(lines)
    lines.append("| Rank | Subsystem | Status | Value / Target | Roofline % | Stagnant | Score | Recommended Action |")
    lines.append("| ---: | --- | :---: | --- | ---: | :---: | ---: | --- |")
    for idx, a in enumerate(res["alarms"], 1):
        stag = f"YES ({a['flat_runs']}x)" if a["stagnant"] else "no"
        lines.append(
            f"| {idx} | `{a['id']}` | **{a['status']}** | {a['value']:g} / {a['target']:g} {a['unit']} "
            f"| {a['roofline_pct']:.1f}% | {stag} | {a['priority_score']:.3f} | {a['recommended_action']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goals", type=Path, default=DEFAULT_GOALS)
    ap.add_argument("--history", type=Path, nargs="*", help="chronological receipt JSON files")
    ap.add_argument("--dry-run", action="store_true", help="run deterministic self-test on synthetic history")
    ap.add_argument("--format", choices=("md", "json"), default="md")
    args = ap.parse_args(argv)

    goals = load_goals(args.goals)
    if args.dry_run:
        receipts = synthetic_dry_run_receipts()
    elif args.history:
        receipts = [json.loads(p.read_text(encoding="utf-8")) for p in args.history]
    else:
        ap.error("pass --dry-run or --history <receipt1.json> [...]")

    res = analyze_history(goals, receipts)
    if args.format == "json":
        print(json.dumps(res, indent=2))
    else:
        print(render_markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
