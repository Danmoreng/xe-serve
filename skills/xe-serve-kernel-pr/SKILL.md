---
name: xe-serve-kernel-pr
description: Step-by-step recipe for contributing a verified Xe2 OpenCL kernel optimization PR to xe-serve, including measurement, launch geometry, zero-spill builds, differential correctness, AB/BA benchmarking, live greedy parity, static gates, and changelog evidence.
---

# xe-serve kernel PR recipe

Use this sequence for any OpenCL kernel, kernel launch geometry, command-list replay, or compiler-flag optimization. Do not skip ahead: most rejected kernel ideas fail before the kernel edit.

## 1. Measure the real step-time share

1. Capture a production-like baseline with the exact model, quantization tier, context depth, concurrency, speculative mode, and sampling mode you intend to improve.
2. Use `XE_SERVE_TS_PROFILE=1` for per-kernel GPU time and `XE_SERVE_HOST_PROFILE=1` for host phases. Read `docs/optimization_playbook.md` first: timestamp profiling disables graph replay/deferral, so it explains kernel placement but does not reproduce production wall time.
3. Compute bytes and arithmetic floor for the candidate kernel. If the kernel is only a tiny share of end-to-end step time, or already near its memory/XMX floor, stop and document the arithmetic.
4. State the expected end-to-end ceiling before editing: `step_ms_without_kernel / step_ms_total`, not isolated kernel speedup.

## 2. Inspect launch geometry and exactness constraints

Before writing code, record:

- `gws`/`lws` in work-items and groups, waves per Xe core, subgroup count, SLM bytes, and whether the shape starves or oversubscribes the GPU;
- register budget: decode/small-`M` kernels generally target 128 GRF; large prefill tiles target 256 GRF;
- memory layout, coalescing, alignment, L2 reuse, and whether multiple workgroups reread the same bytes;
- reduction order. If output must be bit-exact, the order must be fixed and independent of batch size `M`, depth bucket, slot count, and TP mode;
- subgroup-size attributes and kernel signature. They are ABI, not style;
- whether the kernel enters a recorded command list. Scalar arguments are frozen at record time; dynamic values need buffers.

Use `skills/intel-xpu-inference-optimisation/scripts/diagnose_kernel.py` for a first occupancy/bandwidth hypothesis, then prove the hypothesis with a targeted probe.

## 3. Implement behind a clean switch when appropriate

- Preserve the old path for A/B when the optimization is nontrivial (`XE_NO_<FEATURE>=1` or an opt-in switch, following existing naming).
- Fail closed on unsupported geometry rather than silently falling back after partial state mutation.
- Keep one concern in the PR. Do not combine a kernel change, quantization change, and scheduler change unless they are inseparable.
- Do not add fast-math pragmas or change compile flags to force a win. If exact division/sqrt or ordered reduction is required, preserve it.

## 4. Build and pass the zero-spill gate

```bash
./kernels/build_all.sh
python3 tests/test_kernel_manifest.py
```

Required outcomes:

- 0 spills for every dispatched kernel on both `bmg_g21` and `bmg_g31`;
- exact kernel counts updated when kernels are added or removed;
- every decode-dispatched prefix covered by the `_decode128` filter;
- `install.sh` module list remains aligned.

If the new kernel spills, fix the kernel. Widening the filter, removing the kernel from the gate, or moving the spill to another module is not a fix.

## 5. Prove correctness before benchmarking speed

Build a differential harness that compares old vs new or exact reference vs new:

- at least three seeds;
- normal, small, large, and adversarial distributions;
- NaN/Inf/signed-zero/subnormal cases where representable inputs can reach the kernel;
- edge shapes: tails, non-aligned sizes, minimum/maximum `M`, depth boundaries (`128`, `2051`, `8K`, `32K`, `64K` when relevant), odd expert/head counts supported by the contract, and empty/single-row cases;
- bit equality when the path feeds greedy/speculative decode; use a predeclared tolerance only for an explicitly approximate arm;
- batch invariance: row `r` alone must equal row `r` in every legal batch size.

Run relevant CPU unit tests first, then OpenCL-level tests when available. `tests/test_qwen3_verify_kernels_ocl.py` is the model for comparing shipped kernel source bit-for-bit across serial and batched paths.

## 6. Benchmark without fooling yourself

1. Microbenchmark interleaved `AB/BA` blocks in one session, same inputs, same clocks/power state, several repetitions. Report median and spread, not the best block.
2. Include a canary kernel or unchanged control when possible; reject sessions with thermal/clock drift.
3. Then measure live `xe-serve` end-to-end. A kernel win that disappears in graph replay, increases launch count, or hurts neighboring kernels is not a win.
4. Report hardware, card count, driver/runtime if relevant, model, tier, context, concurrency, speculative mode, command, input shape, units, and sample count.
5. Include the rollback toggle result or explain why none exists.

## 7. Prove live parity and throughput

For greedy/speculative paths, compare token IDs directly:

```bash
python3 tests/release_smoke_matrix.py --model <model-dir> [--dflash <drafter-dir>] [--tp2]
```

Required evidence depends on blast radius:

- serial greedy vs optimized greedy: `ndiff = 0`;
- `--mtp-k`, `--dflash`, `--dspark`, or `--suffix-draft` when touched: drafted vs serial `ndiff = 0`;
- kernel/command-list/collective changes: one GPU, TP direct-P2P, and TP host relay (`XE_TP_NO_P2P=1`) when the path can run under TP;
- real decode/prefill tok/s delta under the claimed operating point.

## 8. Final patch gate

Before committing:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
# compile and run the relevant tests/test_*_cpu.cpp or Python CPU tests
```

Then:

- update `CHANGELOG.md` for user-visible changes;
- review the complete diff for private paths, network addresses, credentials, and attribution;
- make the PR evidence self-contained: exact commands, correctness result, performance table, regressions checked, and rollback switch;
- mention remaining unmeasured cells explicitly instead of extrapolating them.
