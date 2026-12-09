#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""
B70 next-release benchmark + bit-exact greedy parity harness.

Runs one GPU job at a time (never overlaps). Extracts [prefill], [decode],
[dflash-adaptive-k], [moe-cache], and [tokens]; asserts ndiff == 0 on every
parity pair. Emits a Markdown summary table and optional JSON receipt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class RunMetrics:
    name: str
    rc: int
    prefill_tps: float = 0.0
    decode_tps: float = 0.0
    dflash_adaptive_k: str = ""
    moe_cache: str = ""
    tokens: list[int] = field(default_factory=list)
    sec: float = 0.0
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.rc == 0 and len(self.tokens) > 0

    def to_row(self) -> dict[str, Any]:
        return {
            "scenario": self.name,
            "pass": self.ok,
            "prefill_tok_s": round(self.prefill_tps, 1),
            "decode_tok_s": round(self.decode_tps, 2),
            "tokens": len(self.tokens),
            "sec": round(self.sec, 1),
            "dflash_adaptive_k": self.dflash_adaptive_k,
            "moe_cache": self.moe_cache,
            "error": self.error,
        }


def ndiff(a: list[int], b: list[int]) -> int:
    n = max(len(a), len(b))
    return sum(1 for i in range(n) if (a[i] if i < len(a) else None) != (b[i] if i < len(b) else None))


def extract_metrics(text: str) -> dict[str, Any]:
    pre_m = re.search(r"\[prefill\].*?\(([0-9.]+)\s+tok/s\)", text)
    dec_m = re.search(r"\[decode\].*?->\s*([0-9.]+)\s+tok/s", text)
    tok_m = re.search(r"\[tokens\]([^\n]*)", text)
    dflash_m = re.search(r"(\[dflash-adaptive-k\][^\n]*)", text)
    moe_m = re.search(r"(\[moe-cache\][^\n]*)", text)
    tokens: list[int] = []
    if tok_m:
        tokens = [int(x) for x in tok_m.group(1).strip().split() if x.lstrip("-").isdigit()]
    return {
        "prefill_tps": float(pre_m.group(1)) if pre_m else 0.0,
        "decode_tps": float(dec_m.group(1)) if dec_m else 0.0,
        "tokens": tokens,
        "dflash_adaptive_k": (dflash_m.group(1).strip() if dflash_m else ""),
        "moe_cache": (moe_m.group(1).strip() if moe_m else ""),
    }


def prompt_args(prompt_8k: Path) -> list[str]:
    if not prompt_8k.is_file():
        raise FileNotFoundError(f"--prompt-8k not found: {prompt_8k}")
    raw = prompt_8k.read_text(encoding="utf-8", errors="replace").strip()
    if prompt_8k.suffix.lower() in {".csv", ".ids", ".txt"} and raw and all(
        p.strip().lstrip("-").isdigit() for p in raw.replace(",", " ").split()[:8]
    ):
        return ["--prompt-file", str(prompt_8k)]
    return ["--prompt", raw]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="B70 next-release benchmark matrix (serial GPU jobs, greedy parity)."
    )
    ap.add_argument("--xe-serve", type=Path, required=False, help="Path to xe-serve binary")
    ap.add_argument("--kernels", type=Path, default=ROOT / "kernels", help="Kernel pack directory")
    ap.add_argument("--qwen4", type=Path, default=None, help="Qwen4 MoE checkpoint directory")
    ap.add_argument("--dflash", type=Path, default=None, help="DFlash-2 drafter directory (Qwen4)")
    ap.add_argument("--qwen38", type=Path, default=None, help="Qwen3.8-27B hybrid checkpoint directory")
    ap.add_argument("--flash180b", type=Path, default=None, help="Qwen3.8-Flash-Next 180B checkpoint directory")
    ap.add_argument("--prompt-8k", type=Path, default=None, help="~8K prompt text or token-id file")
    ap.add_argument("--suite", choices=["all", "qwen4", "qwen38", "flash"], default="all")
    ap.add_argument("--json-out", type=Path, default=None, help="Write structured JSON receipt")
    ap.add_argument("--devices", default="0,1", help="Comma-separated GPU indices for TP/PP (default 0,1)")
    ap.add_argument("--max-seq", type=int, default=131072)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--device", type=int, default=0, help="Single-GPU device index")
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands only (no GPU)")
    ap.add_argument("--test-parser", action="store_true", help="Validate argparse wiring and exit")
    return ap


def require_paths(args: argparse.Namespace) -> None:
    suites = {"qwen4", "qwen38", "flash"} if args.suite == "all" else {args.suite}
    if not args.xe_serve and not args.dry_run and not args.test_parser:
        ap = build_parser()
        ap.error("--xe-serve is required unless --dry-run or --test-parser")
    if "qwen4" in suites:
        for flag, val in (("--qwen4", args.qwen4), ("--dflash", args.dflash), ("--prompt-8k", args.prompt_8k)):
            if val is None:
                raise SystemExit(f"error: {flag} is required for suite qwen4 (or suite all)")
        if not args.qwen4.is_dir():
            raise SystemExit(f"error: --qwen4 is not a directory: {args.qwen4}")
        if not args.dflash.is_dir():
            raise SystemExit(f"error: --dflash is not a directory: {args.dflash}")
    if "qwen38" in suites:
        if args.qwen38 is None:
            raise SystemExit("error: --qwen38 is required for suite qwen38 (or suite all)")
        if not args.qwen38.is_dir():
            raise SystemExit(f"error: --qwen38 is not a directory: {args.qwen38}")
        if args.prompt_8k is None:
            raise SystemExit("error: --prompt-8k is required for suite qwen38 (or suite all)")
    if "flash" in suites:
        if args.flash180b is None:
            raise SystemExit("error: --flash180b is required for suite flash (or suite all)")
        if not args.flash180b.is_dir():
            raise SystemExit(f"error: --flash180b is not a directory: {args.flash180b}")
        if args.prompt_8k is None:
            raise SystemExit("error: --prompt-8k is required for suite flash (or suite all)")


@dataclass
class Scenario:
    name: str
    cmd: list[str]
    env: dict[str, str] = field(default_factory=dict)
    parity_ref: str | None = None


class MatrixRunner:
    def __init__(self, bin_path: Path, kernels: Path, dry_run: bool):
        self.bin = bin_path
        self.kernels = kernels
        self.dry_run = dry_run
        self.results: dict[str, RunMetrics] = {}
        self.parity: list[dict[str, Any]] = []

    def run_one(self, sc: Scenario) -> RunMetrics:
        cmd = [str(self.bin)] + sc.cmd
        if self.dry_run:
            env_s = " ".join(f"{k}={v}" for k, v in sc.env.items())
            print(f"[dry-run] {env_s + ' ' if env_s else ''}{' '.join(cmd)}")
            return RunMetrics(name=sc.name, rc=0, tokens=[0], sec=0.0)

        env = os.environ.copy()
        env.update(sc.env)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
        except subprocess.TimeoutExpired:
            return RunMetrics(name=sc.name, rc=124, sec=time.time() - t0, error="timeout")
        out = p.stdout + "\n" + p.stderr
        m = extract_metrics(out)
        err = ""
        if p.returncode != 0:
            err = (p.stderr or p.stdout)[-400:]
        return RunMetrics(
            name=sc.name,
            rc=p.returncode,
            prefill_tps=m["prefill_tps"],
            decode_tps=m["decode_tps"],
            dflash_adaptive_k=m["dflash_adaptive_k"],
            moe_cache=m["moe_cache"],
            tokens=m["tokens"],
            sec=time.time() - t0,
            error=err,
        )

    def record_parity(self, name: str, ref_name: str) -> None:
        a = self.results.get(name)
        b = self.results.get(ref_name)
        if not a or not b:
            self.parity.append({"pair": f"{name} vs {ref_name}", "pass": False, "ndiff": -1, "detail": "missing run"})
            return
        d = ndiff(a.tokens, b.tokens)
        ok = a.ok and b.ok and d == 0
        self.parity.append(
            {
                "pair": f"{name} vs {ref_name}",
                "pass": ok,
                "ndiff": d,
                "detail": f"toks {len(a.tokens)} vs {len(b.tokens)}",
            }
        )

    def run_serial(self, scenarios: list[Scenario]) -> None:
        for sc in scenarios:
            print(f"[run] {sc.name}...", flush=True)
            self.results[sc.name] = self.run_one(sc)
        for sc in scenarios:
            if sc.parity_ref:
                self.record_parity(sc.name, sc.parity_ref)


def qwen4_base(bin_p: Path, kernels: Path, model: Path, prompt_8k: Path, device: int, max_seq: int, max_tokens: int) -> list[str]:
    return (
        ["--kernels", str(kernels), "--model", str(model), "--device", str(device)]
        + prompt_args(prompt_8k)
        + [
            "--max-seq",
            str(max_seq),
            "--max-tokens",
            str(max_tokens),
            "--temp",
            "0",
            "--mtp-k",
            "0",
            "--no-vision",
            "--no-prefix-cache",
            "--no-mtp",
            "--prefill-chunk",
            "2048",
            "--print-tokens",
        ]
    )


def build_scenarios(args: argparse.Namespace) -> list[Scenario]:
    out: list[Scenario] = []
    suites = {"qwen4", "qwen38", "flash"} if args.suite == "all" else {args.suite}
    bin_p = args.xe_serve or Path("build/xe-serve")
    dev_pair = args.devices.replace(" ", "").split(",")

    if "qwen4" in suites:
        base = qwen4_base(
            bin_p, args.kernels, args.qwen4, args.prompt_8k, args.device, args.max_seq, args.max_tokens
        )
        out.append(Scenario("qwen4.1x_serial", base))
        out.append(
            Scenario(
                "qwen4.1x_dflash2",
                base + ["--dflash", str(args.dflash), "--dflash-k", "7"],
                parity_ref="qwen4.1x_serial",
            )
        )
        tp2 = (
            ["--kernels", str(args.kernels), "--model", str(args.qwen4), "--tp", "2", "--devices", ",".join(dev_pair)]
            + prompt_args(args.prompt_8k)
            + [
                "--max-seq",
                str(args.max_seq),
                "--max-tokens",
                str(args.max_tokens),
                "--temp",
                "0",
                "--mtp-k",
                "0",
                "--no-vision",
                "--no-prefix-cache",
                "--no-mtp",
                "--prefill-chunk",
                "2048",
                "--print-tokens",
            ]
        )
        out.append(Scenario("qwen4.tp2_p2p_serial", tp2))
        out.append(
            Scenario(
                "qwen4.tp2_no_p2p_serial",
                tp2,
                env={"XE_TP_NO_P2P": "1"},
                parity_ref="qwen4.tp2_p2p_serial",
            )
        )
        tp2_overlap = list(tp2)
        for i, tok in enumerate(tp2_overlap):
            if tok == "--prefill-chunk" and i + 1 < len(tp2_overlap):
                tp2_overlap[i + 1] = "4096"
                break
        out.append(
            Scenario(
                "qwen4.tp2_bcs_overlap_serial",
                tp2_overlap,
                env={"XE_TP_OVERLAP": "1"},
                parity_ref="qwen4.tp2_p2p_serial",
            )
        )
        out.append(
            Scenario(
                "qwen4.tp2_dflash2",
                tp2 + ["--dflash", str(args.dflash), "--dflash-k", "7"],
                parity_ref="qwen4.tp2_p2p_serial",
            )
        )

    if "qwen38" in suites:
        q3_base = (
            ["--kernels", str(args.kernels), "--model", str(args.qwen38), "--tp", "2", "--devices", ",".join(dev_pair)]
            + prompt_args(args.prompt_8k)
            + [
                "--max-seq",
                str(min(args.max_seq, 65536)),
                "--max-tokens",
                str(args.max_tokens),
                "--temp",
                "0",
                "--no-vision",
                "--no-prefix-cache",
                "--prefill-chunk",
                "4096",
                "--print-tokens",
            ]
        )
        out.append(Scenario("qwen38.tp2_p2p", q3_base))
        out.append(
            Scenario(
                "qwen38.tp2_no_p2p",
                q3_base,
                env={"XE_TP_NO_P2P": "1"},
                parity_ref="qwen38.tp2_p2p",
            )
        )

    if "flash" in suites:
        flash_common = (
            ["--kernels", str(args.kernels), "--model", str(args.flash180b)]
            + prompt_args(args.prompt_8k)
            + [
                "--max-seq",
                str(args.max_seq),
                "--max-tokens",
                str(args.max_tokens),
                "--temp",
                "0",
                "--no-vision",
                "--no-prefix-cache",
                "--no-mtp",
                "--moe-cache-slots",
                "auto",
                "--print-tokens",
            ]
        )
        out.append(
            Scenario(
                "flash.1x_mirror",
                flash_common + ["--device", str(args.device), "--moe-host-gb", "auto"],
            )
        )
        out.append(
            Scenario(
                "flash.1x_odirect",
                flash_common
                + ["--device", str(args.device), "--moe-host-gb", "4", "--ngram-residency", "nvme"],
                parity_ref="flash.1x_mirror",
            )
        )
        out.append(
            Scenario(
                "flash.pp2",
                flash_common + ["--pp", "2", "--devices", ",".join(dev_pair), "--moe-host-gb", "auto"],
                parity_ref="flash.1x_mirror",
            )
        )

    return out


def markdown_table(rows: list[RunMetrics], parity: list[dict[str, Any]]) -> str:
    lines = [
        "| Scenario | Prefill tok/s | Decode tok/s | Tokens | Parity | Time (s) |",
        "|---|---:|---:|---:|---|---:|",
    ]
    parity_by: dict[str, str] = {}
    for p in parity:
        left = p["pair"].split(" vs ", 1)[0]
        parity_by[left] = "PASS" if p["pass"] else f"FAIL ndiff={p['ndiff']}"

    for r in rows:
        par = parity_by.get(r.name, "—")
        if r.name.endswith("_serial") or r.name.endswith(".1x_mirror") or r.name == "qwen38.tp2_p2p":
            par = "baseline"
        lines.append(
            f"| `{r.name}` | {r.prefill_tps:.1f} | {r.decode_tps:.2f} | {len(r.tokens)} | {par} | {r.sec:.1f} |"
        )
    lines.append("")
    lines.append("### Greedy parity pairs")
    for p in parity:
        tag = "PASS" if p["pass"] else "FAIL"
        lines.append(f"- **{tag}** `{p['pair']}` — ndiff={p['ndiff']} ({p['detail']})")
    return "\n".join(lines)


def test_parser_smoke() -> None:
    p = build_parser()
    ns = p.parse_args(
        [
            "--test-parser",
            "--xe-serve",
            "/tmp/xe-serve",
            "--qwen4",
            "/models/q4",
            "--dflash",
            "/models/df",
            "--qwen38",
            "/models/q38",
            "--flash180b",
            "/models/flash",
            "--prompt-8k",
            "/tmp/prompt.txt",
            "--suite",
            "all",
        ]
    )
    assert ns.suite == "all"
    assert ns.qwen4 == Path("/models/q4")
    print("[PASS] bench_next_release_matrix parser smoke")


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.test_parser:
        test_parser_smoke()
        return 0
    require_paths(args)
    scenarios = build_scenarios(args)
    runner = MatrixRunner(args.xe_serve, args.kernels, args.dry_run)
    runner.run_serial(scenarios)

    rows = [runner.results[s.name] for s in scenarios if s.name in runner.results]
    md = markdown_table(rows, runner.parity)
    print("\n## Next-release benchmark matrix\n")
    print(md)

    all_ok = all(r.ok for r in rows) and all(p["pass"] for p in runner.parity)
    receipt = {
        "pass": all_ok,
        "runs": [r.to_row() for r in rows],
        "parity": runner.parity,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON receipt to {args.json_out}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())