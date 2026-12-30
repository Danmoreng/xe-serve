# Xe2 Agent Compact Skill — first-principles kernel playbook

Token count: compact card. Treat xe-serve `v0.16–v0.17` (`35+` zero-spill dual-SKU modules, `-D*_DECODE128_ONLY` lean 128-GRF twins, `KernelDispatchCache`, dual-BCS DMA) as the primitive floor, not the ceiling.

## 1. Hardware model

- B70/`bmg_g31`: 32 Xe2 cores, 24 MiB L2 (`src/qwen4_model.cpp` comment), 128 KiB SLM/Xe-core, 608 GB/s pin GDDR6; use ~590 GB/s sustained Level-Zero read roof (`564 GB/s = 95.6%` achieved on `EXL3 mul1 lm_head`) and 525 GB/s conservative copy floor (`docs/BENCHMARKS.md`).
- XMX (@ ~2.80 GHz): BF16/FP16 (`K=16`) peak ~183.5 TFLOPS (practical large-GEMM floor ~75–85 TFLOPS @ 230 W); INT8 `s8×s8`/`s8×u8` (`K=32`) **367 TOPS** (2× matrix path); INT4 `s4×s4`/`u4×u4` (`K=64`) **734 TOPS** (4× BF16 / 2× INT8 when activations are `H128` group-64 rotated, $M \gtrsim 453$ GDDR6 or $M \gtrsim 64$ L2 strip). No native FP4/FP8 DPAS: sub-byte/FP8 is storage plus register/L2-strip unpack.
- SIMD16 is the working default; use SIMD32 only after measuring fewer, wider subgroups against occupancy. Mark kernels `intel_reqd_sub_group_size(16)` when operand layout assumes it.
- GRF: 128 mode gives more threads; 256 mode halves threads/Xe-core (64→32) but holds tall DPAS tiles (`docs/optimization_playbook.md`). Build decode/verify 128-GRF, prefill GEMM 256-GRF, both `0 B` spill on `bmg_g21`+`bmg_g31` (`kernels/build_all.sh`).
- Arithmetic before edits: `achieved_GB_s = bytes / median_us / 1e3`; `pct_of_525 = achieved_GB_s / 525 * 100`; `tok_s <= active_bytes_per_tok / BW`. For compute: `achieved_TFLOPS = flops / median_us / 1e6`.

## 2. Bottleneck decision tree → transformations

### Memory-bound (`pct_of_525` high or bytes dominate)
- Coalesce global IO: aligned `uint4` (16 B = 8 BF16) and `ushort8`; row strides 16-B aligned before casting.
- Use value-returning 2-D block reads for XMX tiles; avoid private-array forms that force register copies (`docs/optimization_playbook.md`).
- Fuse producer→transform→quant→consumer chains to remove DRAM round-trips. v0.10 MoE fusion removed 10.24 GB `gate_up` traffic and 10.74 GB random scatter per 8K chunk (`CHANGELOG.md`).
- Keep hot recurrence/score slices inside L2: subrange pipelines (`sub=512`) and `PANEL_N=8` swizzles improve reuse (`CHANGELOG.md`).
- Stream independent weight rows in parallel for MLP/GEMV; prefetch one K-step into alternate registers without copying.

### Latency/launch-bound (`M=1..16` decode/verify)
- Launch diet: fuse adjacent norm, gate, activation, FWHT, ActQ, router, top-k, gather, and small all-reduce only when launch cost is real; command-list replay already hides many launches.
- Remove SLM/barriers where a subgroup owns the reduction: 1-SG/head `Local=16`, 256-B block IO, `sub_group_reduce_add/max`, `sub_group_shuffle*`.
- Split-K when small-N or small-M under-occupies 32 cores; keep reduction order M-invariant.
- v0.11 primitive: single-pass `M=9..16` grouped MoE + Split-K4 HC verify reaches 535.3 tok/s `C=1`, peak 16-token step ~973 tok/s (`CHANGELOG.md`).

### Register/occupancy-bound
- Read `.ze_info`: `grf_count`, `spill_size`, SIMD width. Zero spill is mandatory, not a target.
- Cut live accumulators; hoist loop invariants; load tiles in the iteration that consumes them; avoid cross-iteration tile copies.
- Select 128 vs 256 GRF by kernel class. Watch local-size product: oversized `lws` multiplies register demand and destroys waves.
- If IGC spills only on one target, first reduce unrolling/accumulators; then split kernel variants. Do not accept target-specific spills.

### Compute/XMX frontier
- Primitives: `intel_sub_group_bf16_bf16_matrix_mad_k16`, `intel_sub_group_i8_i8_matrix_mad_k32`, value-returning block reads, prefetch, double-buffered SLM, SWAR unpack.
- v0.11 floor: `256M×256N` `Local=512`, `64M×32N`/SG, 4× L1 weight sharing, `PANEL_N=8`, 3-op 16-bit-scale SWAR unpack (`CHANGELOG.md`).
- Open axes: wider N sharing, persistent tiles without global barriers, deeper prefetch, fewer epilogue loads, activation/weight layouts that skip unpack entirely.

## 3. Correctness traps — check these first

1. `gws` is total work-items, never group count. `gws=4096, lws=64` means 64 groups; `gws=64` silently processes only 64 blocks.
2. Use `vloadN(offset, scalar_ptr)` when the base type differs; casting to `uintN*` causes ambiguous `vload`/alignment failures.
3. These kernels are BF16-without-`half`: use exact float overloads for `max`/`fmax`; `half` is unavailable.
4. Cast to `uint4` only after proving 16-B row alignment.
5. Reductions inside one subgroup belong in shuffle/reduce registers, not SLM trees.
6. Pad or swizzle 2-D SLM tiles; bank conflicts can erase the benefit of fusion.
7. Preserve M-invariance: no M-dependent split-K order, batch activation scales, or precision switches inside `M=1..8/16`.
8. `ZE_AFFINITY_MASK=1` renumbers OpenCL devices; an OpenCL harness then needs index 0 and `--device 1` can fail “Device index out of range”. Prefer no mask and pin PCI BDF (example placeholder: second B70 `<pci-bdf>`).

## 4. Kernel-family checklist

- MoE gather/reduce: stable bucketing, token-major gather, coalesced expert rows, fused SiLU+FWHT+ActQ, inverse-permutation reduce; never atomic-order-dependent output.
- Norm/elementwise/RoPE/quant: one pass, 8 BF16/thread, register cache, subgroup reductions, exact BF16 rounding where producer/consumer parity requires it.
- Conv/recurrent reductions: chunk state in L2, pin operand order in SLM, prefetch next chunk, preserve FP32 state across chunks.
- Attention/KV: online softmax, split-KV only with fixed reduction order, INT8/INT4/ManifoldKV as storage formats, exact BF16 attention sinks, sparse-index prefetch.

## 5. Acceptance gates

Self-enforce all gates before claiming speed:
1. `0 B` spill on `bmg_g21` and `bmg_g31`; exact kernel count updated in `kernels/build_all.sh`.
2. `ndiff == 0` vs the reference on 3 seeds/shapes; for speculative paths, serial greedy equals verify.
3. Controlled AB/BA sequence `AB,BA,AB,BA,AB,BA` plus canary kernel; reject runs with >5% canary drift. Single-shot timing is unusable: consecutive identical invocations showed 43% spread on an idle GPU.
4. Report `median_us`, bytes, achieved GB/s, `%` of 525 GB/s, GRF, SIMD, spill, workgroups, occupancy, hardware, concurrency, seed count, and command/env.
5. Speed without bit parity is a reject, not a trade-off, unless the experiment is predeclared lossy.

## 6. Fast experiment loop

1. Count bytes and choose the bottleneck class before opening the kernel.
2. Make one structural change; compile both targets; inspect `.ze_info` before benchmark time.
3. If correct but slow, do not random-tune constants: reclassify the bottleneck from telemetry and undo the last structural assumption.
4. Prefer independent global loads over serial dependent loads; use SLM only when reuse exceeds barrier cost.
5. Keep rollback switches for every new dispatch path, and record exact launch shape (`gws`, `lws`, subgroup count) beside the result.
