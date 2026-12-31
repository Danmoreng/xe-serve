#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Evaluate benchmark receipts against perf/goals.json.

Usage:
  python3 scripts/perf/scorecard.py --validate
  python3 scripts/perf/scorecard.py --check <receipt.json> [--format md|json] [--fail-on-red]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_GOALS = ROOT / "perf" / "goals.json"


def load_goals(path: Path = DEFAULT_GOALS) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_goals(data)
    return data


def validate_goals(data: dict[str, Any]) -> None:
    if data.get("schema_version") != 1:
        raise ValueError(f"Unsupported schema_version: {data.get('schema_version')!r}")
    inv = data.get("global_invariants")
    if not isinstance(inv, dict):
        raise ValueError("Missing global_invariants")
    if inv.get("greedy_ndiff_max") != 0:
        raise ValueError("global_invariants.greedy_ndiff_max must be 0")
    if inv.get("kernel_grf_spill_bytes_max") != 0:
        raise ValueError("global_invariants.kernel_grf_spill_bytes_max must be 0")
    if float(inv.get("skills_markdown_budget_kb", 0)) <= 0:
        raise ValueError("global_invariants.skills_markdown_budget_kb must be > 0")

    skus = data.get("sku_vram_budgets_mb")
    if not isinstance(skus, dict) or not skus:
        raise ValueError("sku_vram_budgets_mb must be a non-empty object")
    for sku_name, sku in skus.items():
        if sku["reserve_mb"] <= 0 or sku["reserve_mb"] >= sku["total_mb"]:
            raise ValueError(f"Invalid reserve_mb for SKU {sku_name}")
        if sku["max_strip_scratch_mb"] <= 0 or sku["max_strip_scratch_mb"] > 64:
            raise ValueError(f"Invalid max_strip_scratch_mb for SKU {sku_name}")

    subs = data.get("subsystems")
    if not isinstance(subs, list) or not subs:
        raise ValueError("subsystems must be a non-empty list")
    seen: set[str] = set()
    for sub in subs:
        sid = sub.get("id")
        if not sid or sid in seen:
            raise ValueError(f"Missing or duplicate subsystem id: {sid!r}")
        seen.add(sid)
        floor = float(sub["floor"])
        target = float(sub["target"])
        ceil = float(sub["roofline_ceiling"])
        if not (0 < floor <= target <= ceil):
            raise ValueError(
                f"Subsystem {sid}: require 0 < floor ({floor}) <= target ({target}) <= roofline_ceiling ({ceil})"
            )
        if float(sub["max_vram_mb"]) <= 0:
            raise ValueError(f"Subsystem {sid}: max_vram_mb must be > 0")
        if float(sub.get("priority_weight", 0)) <= 0:
            raise ValueError(f"Subsystem {sid}: priority_weight must be > 0")


def evaluate_receipt(goals: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    """Score a benchmark receipt dict against perf/goals.json.

    Receipt format:
    {
      "commit": "abc1234",
      "measurements": [
        {"id": "qwen4_35b_exl3_b70_prefill", "value": 10200.0, "vram_mb": 29800, "ndiff": 0, "spill_bytes": 0}
      ]
    }
    """
    sub_by_id = {s["id"]: s for s in goals["subsystems"]}
    inv = goals["global_invariants"]
    rows: list[dict[str, Any]] = []
    worst = "GREEN"
    order = {"GREEN": 0, "AMBER": 1, "RED": 2}

    measurements = receipt.get("measurements", [])
    if not isinstance(measurements, list) or not measurements:
        raise ValueError("Receipt must contain a non-empty 'measurements' list")

    for m in measurements:
        sid = m["id"]
        if sid not in sub_by_id:
            raise ValueError(f"Unknown subsystem id in receipt: {sid!r}")
        spec = sub_by_id[sid]
        val = float(m["value"])
        vram_mb = float(m.get("vram_mb", 0.0))
        ndiff = int(m.get("ndiff", 0))
        spill_bytes = int(m.get("spill_bytes", 0))

        reasons: list[str] = []
        status = "GREEN"

        if ndiff > inv["greedy_ndiff_max"]:
            status = "RED"
            reasons.append(f"ndiff={ndiff} > {inv['greedy_ndiff_max']}")
        if spill_bytes > inv["kernel_grf_spill_bytes_max"]:
            status = "RED"
            reasons.append(f"spill_bytes={spill_bytes} > 0")
        if vram_mb > float(spec["max_vram_mb"]):
            status = "RED"
            reasons.append(f"vram_mb={vram_mb:.0f} > max_vram_mb={spec['max_vram_mb']}")
        if val < float(spec["floor"]):
            status = "RED"
            reasons.append(f"{val:g} < floor {spec['floor']:g} {spec['unit']}")
        elif val < float(spec["target"]):
            if status != "RED":
                status = "AMBER"
            reasons.append(f"{val:g} < target {spec['target']:g} {spec['unit']}")

        roofline_pct = (val / float(spec["roofline_ceiling"])) * 100.0
        target_pct = (val / float(spec["target"])) * 100.0
        gap_to_target = max(0.0, float(spec["target"]) - val)

        if order[status] > order[worst]:
            worst = status

        rows.append(
            {
                "id": sid,
                "metric": spec["metric"],
                "unit": spec["unit"],
                "value": val,
                "floor": float(spec["floor"]),
                "target": float(spec["target"]),
                "roofline_ceiling": float(spec["roofline_ceiling"]),
                "roofline_pct": round(roofline_pct, 1),
                "target_pct": round(target_pct, 1),
                "gap_to_target": round(gap_to_target, 3),
                "vram_mb": vram_mb,
                "max_vram_mb": float(spec["max_vram_mb"]),
                "ndiff": ndiff,
                "spill_bytes": spill_bytes,
                "status": status,
                "reasons": reasons,
                "priority_weight": float(spec["priority_weight"]),
            }
        )

    return {
        "commit": receipt.get("commit", "unknown"),
        "overall": worst,
        "rows": rows,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"### xe-serve Perf Scorecard (`{report['commit']}`) — **{report['overall']}**",
        "",
        "| Subsystem | Value | Floor | Target | Roofline % | VRAM (MiB) | ndiff | Status | Notes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
    ]
    for r in report["rows"]:
        notes = "; ".join(r["reasons"]) if r["reasons"] else "on target"
        lines.append(
            f"| `{r['id']}` | {r['value']:g} {r['unit']} | {r['floor']:g} | {r['target']:g} "
            f"| {r['roofline_pct']:.1f}% | {r['vram_mb']:.0f}/{r['max_vram_mb']:.0f} "
            f"| {r['ndiff']} | **{r['status']}** | {notes} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goals", type=Path, default=DEFAULT_GOALS)
    ap.add_argument("--validate", action="store_true", help="validate perf/goals.json schema and invariants")
    ap.add_argument("--check", type=Path, help="evaluate a JSON benchmark receipt against goals.json")
    ap.add_argument("--format", choices=("md", "json"), default="md")
    ap.add_argument("--fail-on-red", action="store_true", help="exit 1 if overall scorecard is RED")
    args = ap.parse_args(argv)

    goals = load_goals(args.goals)
    if args.validate and not args.check:
        print(
            f"[PASS] {args.goals.name}: {len(goals['subsystems'])} subsystems, "
            f"{len(goals['sku_vram_budgets_mb'])} SKU budgets valid"
        )
        return 0

    if not args.check:
        ap.error("pass --validate and/or --check <receipt.json>")

    receipt = json.loads(args.check.read_text(encoding="utf-8"))
    report = evaluate_receipt(goals, receipt)
    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report))
    if args.fail_on_red and report["overall"] == "RED":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
