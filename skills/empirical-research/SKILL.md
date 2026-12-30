---
name: empirical-research
description: How to investigate new optimization ideas, regressions, or skill edits empirically in xe-serve — primary sources, falsifying micro-probes, interleaved AB/BA hardware profiling, and blinded A/B skill evals.
---

# xe-serve Empirical Research

Never guess what the GPU, IGC compiler, or an agent will do when a 60-second experiment can falsify the hypothesis.

## 1. Before Writing > 100 LOC of Kernel or Runtime Code

1. **Measure share first:** Run `XE_SERVE_TS_PROFILE=1` and `XE_SERVE_HOST_PROFILE=1` (with `TS_PROFILE` OFF to see real graph-replay host syncs). Identify the exact kernel/wait eating wall time (`ms` and `%` of step).
2. **Compute the physical floor:** Compare measured `ms` against bytes moved / STREAM BW (memory-bound) or FLOPs / XMX TOPS (compute-bound) or bytes / PCIe P2P BW (multi-GPU). If a kernel is already at `>= 93%` of its physical ceiling, look elsewhere.
3. **Run a falsifying micro-probe:** Test the risky assumption in isolation first (small kernel or `ocloc` spill/disasm check) before wiring a full engine refactor. Revert dead ends immediately (e.g., strided small-`M` XMX kernels that run slower than GEMV).

## 2. Hardware Measurement Protocol

- **Host safety:** Always invoke hardware/build runs through `scripts/xe-exec` (enforces RAM/GPU lock ordering, root disk floor, and bounded parallel builds).
- **Interleaved `AB/BA` (`A1, B1, B2, A2`):** Never compare yesterday's number to today's binary. Run baseline and candidate interleaved on the same locked device, real model-card `T>0` sampling, `prefix_cache_hits == 0`, reporting median and spread.
- **Correctness proof:** Run `tests/xe_exact_parity_harness.py --long-context` (`8K -> 128K+`, greedy + `T>0`, thinking OFF & ON). For single-kernel parity, check raw FP32/BF16 bit diffs (`max |delta| == 0.0` or explicit ULP budget) across `M = 1, 2, 4, 8, 16`.
- **Inspect IGC output when logits drift:** Check `ocloc` `.ze_info` spills and SPIR-V/ISA for `fpext(fptrunc)` folding, `native_recip`/`native_exp` mismatches across kernel twins, or missing `#pragma OPENCL FP_CONTRACT OFF`.

## 3. Evolving Skills Empirically (No Unverified Prose)

- Turn recurring review/session friction into a **mechanical check** first.
- Only add a judgment rule to `skills/` when mechanics cannot express it, and gate the edit with `python3 tests/eval_skills_ab.py` (blinded A/B on real regression cases). Delete rules with zero measured lift.
