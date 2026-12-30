---
name: project-goals
description: Priority order, verification bars, and machine-readable roofline/scaling targets for xe-serve. Load when choosing what to work on next, auditing an optimization wave, or deciding whether a subsystem is truly done.
---

# xe-serve Project Goals

Success is measured against `perf/goals.json` (checked by `scripts/perf/scorecard.py`), not by commit count or subjective impressions.

## 1. Strict Priority Order

1. **P0 — Lossless correctness & zero regressions on `main`:**
   - `CI Verdict` green (`static-and-cpu`, `sanitizers`, `Kernel 0-spill gate`, `7` ratchets).
   - `ndiff = 0` across `8K -> 128K+` (`spec_vs_serial`, `graph_vs_eager`, `batch_vs_solo`, `C=1` vs `C=2`).
   - Zero silent decode/VRAM regressions on 12–16 GiB cards (`bmg_g21` B580 / B50) or 32 GiB cards (`bmg_g31` B70).
2. **P1 — Physical silicon roofline & linear multi-card scaling:**
   - **Decode (`M=1`):** `>= 88–92%` of measured STREAM bandwidth (`bmg_g31` ~`593 GB/s`, `bmg_g21` ~`456 GB/s`).
   - **Prefill (`pp4096`):** push dense + MoE + recurrent paths toward achievable Xe2 XMX TOPS (e.g., Qwen4-35B `>= 17,000 tok/s` on `1x` B70), never settle at `~55%` of roofline.
   - **Multi-card scaling (`--tp 2` / `--pp auto`):** target `>= 1.75x` throughput scaling per `2x` card count on prefill/decode; treat `< 1.50x` scaling as a P1 blocker (hunt serialized collectives, duplicate work, or host waits).
   - **Speculative verify at long context (`9K -> 256K`):** no cliff between dense (`<= 8K`) and sparse (`> 8K`) verify latency.
3. **P2 — Model & native format coverage:** Day-0 roofline bar (`>= 70%` achievable roofline, `[TS-MBU] >= 80%` decode, `8K/64K/256K` NIAH, `ndiff = 0`).
4. **P3 — Contributor velocity & docs hygiene:** fast local pre-flight (`./scripts/check-pr.sh --fast`), concise evergreen docs, lean skills.

## 2. Anti-Complacency Rule

- **Never declare an optimization wave complete (`GREEN`) while any active P0 or P1 goal in `perf/goals.json` is `RED`.**
- Run `python3 scripts/perf/scorecard.py --evaluate <receipts.json>` after every hardware wave to rank remaining gaps by recoverable milliseconds/speedup.
- Any regression `> 3%` in throughput, `> +50 MiB` fixed VRAM on 12–16 GiB SKUs, or `ndiff > 0` fails the gate and triggers `git bisect`.
