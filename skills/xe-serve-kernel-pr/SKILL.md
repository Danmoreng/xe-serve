---
name: xe-serve-kernel-pr
description: Write, modify, or benchmark OpenCL C kernels in kernels/*.cl — step-share measurement, GRF and work-group limits, IGC traps, -D*_DECODE128_ONLY twins, 0-spill .ze_info gates, ONLY_STEMS scratch builds, byte-parity checks, and AB/BA benchmarking.
---

# xe-serve kernel PR recipe

> **Jump:** §1 Measure share · §2 Write · §3 Build and gate · §4 Prove equality · §5 Benchmark · §6 Ship

Which optimization to try, and which already failed: `xe-serve-xe2-xmx-playbooks`. Pre-merge rules: `xe-serve-contracts`. Rebasing an old kernel PR: `xe-serve-catch-up`.

## 1. Measure the kernel's share first

1. Take a baseline on the exact model, quant, depth, concurrency and drafter.
2. Attribute GPU time and MBU with `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>` (also emits `[TS-RUNTIME]` with syncs, implicit drains, launches, barriers, arg-cache hit %, fast-cache hit %, and H2D/D2H bytes), and host time + wait outcomes with `XE_SERVE_HOST_PROFILE=1` (`sync(ccs/q/b0/b1/ev)`, `spin%`, `block`, `drain`, `arg_hit%`). TS profiling turns graph replay off, so its wall time is not production wall time. `XE_SERVE_PROFILE=1` adds `sync()` calls: do not time with it.
3. State the ceiling: `step_ms / (step_ms - kernel_ms)`. For Qwen4, `scripts/qwen4_flops_bytes.py <dir>/config.json --mode prefill|decode` in this skill counts FLOPs and bytes.

Done when you can name the kernel's ms per step and the largest end-to-end gain it can give. A 15% faster kernel that takes 20% of the step gives about 3%.

## 2. Write the kernel

- **GRF:** 128-GRF runs `64` threads per Xe-core, 256-GRF runs `32`. Start decode and verify at 128, tall DPAS tiles at 256, then let the profile decide per kernel.
- **Work-group size & SLM boundary:** at SIMD16 keep 256-GRF groups at `<= 512` work-items (larger builds cleanly, fails `zeKernelCreate` `0x78000013`). Fail AOT pack if `.ze_info` `slm_size > 65536` on `bmg_g21`/`bmg_g31`; prefer `< 61,440 B` (e.g. 1 KiB packed `lut256` vs 16 KiB unpacked LUT) and require dual-SKU `zeKernelCreate` + launch receipt if `slm_size == 65536`.
- **Order is part of the contract:** keep subgroup size, reduction order and FP32 accumulation order. Keep the module's build flags, `-cl-fp32-correctly-rounded-divide-sqrt` included.
- **Shared helpers** go in `kernels/xe2_common.h`. Before you write a decoder or converter, look there; before you change one, list every module that includes it and rebuild them all.
- **IGC & subgroup convergence traps** (gates 18 and 19 in `tests/audit_static.py`, plus `#460`):
  - `dot_acc_sat` with a non-uniform `uchar4` constant, and vector-pointer casts passed to `intel_sub_group_2d_block_{read,write}*`, are miscompiled without a warning. Pass a scalar `ushort arr[]`. Do not read one base pointer through casts of different widths in one function.
  - **Converged subgroup collectives (`#460`):** every lane must execute `sub_group_broadcast` / subgroup shuffles unconditionally before lane-dependent selection (never wrap a `sub_group_broadcast` inside `lane < 8 ? ... : ...`).
  - **Long-context FP16 softmax underflow & V prescale overflow (`#460`, `#523`):** in FP16 DPAS `P×V`, small weights (`p < 2^-14`) vanish over `32K+` keys unless scaled (e.g. `p * 2^14`), **but** folding raw per-(pos, head) `V_sc` into `p * 2^14` overflows FP16 (`> 65504 -> +Inf -> NaN`) when `|v| > 508` — guard/rescale `vs` (e.g. `2^8` + `min(..., 65504.0f)`) and test `32K` long-tail + `|v| = 1024, 4096`.
  - **Pair-loop → masked-tail SLM barrier (`#523`):** transitioning from a double-buffered pair loop (`if (n_fp > 0)`) into a single-tile masked tail writing `k_slm[0]` requires `if (n_fp > 0) barrier(CLK_LOCAL_MEM_FENCE);` before the tail store.
  - **Accumulator spill & dual-SKU hangs (`#617`, `#542`, `#520`):** extra live `float8` accumulators spill 256-GRF kernels (e.g. `1b23d84f` spilled 256 B on `qwen3_gdn` pre-CI-gate) — rebuild under `Kernel 0-spill gate` on both SKUs. Verify sampled DFlash changes on `bmg_g21` too (`#520` hit `ccs` timeout `0x70000001`).
- **FP32 reduction & GPU sampling numerics:**
  - Initialize float max-reduction sentinels to `-INFINITY` (never `-1e30f`) and guard comparisons with `isfinite(v)` so extreme logits or NaNs never corrupt argmax.
  - For deterministic Coupled Gumbel-Max (`xe2_sample_gumbel_argmax_*`), clamp the 24-bit uniform `u = (k + 0.5f) * 2^-24` with `fmin(u, 0x1.fffffep-1f)` before `-log(-log(u))` so the top code (`k = 2^24 - 1`) never rounds to `1.0f` and produces `+inf`.
  - Keep pure-FP32 GPU sampling kernels (`xe2_sample_*`) outside `#ifndef XE2_OPS_DECODE128_ONLY` and prefix-covered in `kernels/build_all.sh` so both 128-GRF and 256-GRF twins stay `0 B` spill and `0` FP64.
  - For full-vocab Top-K (`topk_f32_stage1` + `topk_f32_stage2`), avoid `K`-pass global scans: in stage-1 (`K <= 64`), run a 2-pass 256-bin SLM radix histogram (`top8`, then `mid8` on the boundary bucket) + 128-element SLM bitonic sort (`5.87×–7.09×` faster on B70 at `M=1..4, V=151,936, K=64`, `ndiff=0`, `0 B` spill) to emit sorted per-WG chunks; in stage-2, merge those sorted chunks with a K-way frontier cursor (zero global writes, zero `CLK_GLOBAL_MEM_FENCE`, keep generic scan fallback) and re-reduce only the winning subgroup on `r > 0` while keeping every `barrier(CLK_LOCAL_MEM_FENCE)` uniform.
  - On low-WG `M <= 16` BF16 XMX projections (`lm_head_bf16_xmx_f32`), splitting `!have_band1` from `M > 16` halves live accumulators, but do **not** add `intel_sub_group_2d_block_prefetch_16b_32r16x2c` on `M <= 32` (`lm_head_bf16_xmx_f32` already hits `97.2%` B70 pin BW, regressed `-2%` to `-5%`; `gemma4_ple_project_xmx_bf16` regressed `-9%` to `-12%` at `M=1..4`).
- **Alignment, `restrict`, barriers & trig:** Guard every `vload4/8`/`vstore4/8` on non-POT/odd-TP pointers with `(((uintptr_t)p) & 15u) == 0u` + scalar fallback (and `(base & 7) == 0` BF16×8, `(base & 3) == 0` INT32×4, plus both `(ldc & 7) == 0` & `(colx0 & 7) == 0` for 16 B epilogue stores, `(colx0 & 3) == 0` for 8 B). Drop `restrict` whenever `dst == local_src` in-place is permitted. Never put `barrier(CLK_GLOBAL_MEM_FENCE)` inside read-only KV loops (`lfm3_ops.cl:630`) or inner-loop `cos()`/`sin()` when `rope_table_f32` exists (`xe2_ops.cl:4699`).
- **P2P ring/mailbox hygiene:** Use 128 B-aligned per-slot ring flags (never false-shared `uint[2]` lines). Cap ring grids to co-resident WGs (fail closed on host). Never let spin timeout skip done-arrival or desync `my_epoch` — poison + surface `err_flag`. Keep deterministic ascending-rank BF16 reduction for `ndiff=0` (INT32 ring != BF16 AR).
- **Pointer tables:** kernels dereferencing device pointers need `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE`.

## 3. Build and gate

```bash
cp <full-pack>/* "$SCRATCH"/ && cp kernels/*.cl kernels/*.h kernels/build_all.sh "$SCRATCH"/
chmod u+w "$SCRATCH"/* && (cd "$SCRATCH" && ONLY_STEMS=qwen4_ops,qwen4_ops_decode128 ./build_all.sh)
xe-serve ... --kernels "$SCRATCH"
```

- Build **every** module that compiles the changed code, both GRF twins included. A helper change that is only built in the 128-GRF twin is unproven in the 256-GRF one.
- `build_all.sh` fails on a wrong kernel count, on spill for `bmg_g21` or `bmg_g31`, and on `Float64` in the SPIR-V. `L0Runtime` checks spill again at load.
- In a `*_decode128` twin the spill check covers only the prefixes listed in `build_all.sh`. List every kernel that decode dispatches, and prune prefill-only kernels with `-D<MOD>_DECODE128_ONLY`.
- Module lists live in `install.sh` (`KERNEL_STEMS`, `OPTIONAL_KERNEL_STEMS`) and must match `src/hardware_doctor.hpp`. `python3 tests/test_kernel_manifest.py` checks both and prints the current counts. When loading optional modules, **log clearly on fallback** and never silently drop off XMX to scalar (`XS-FBK-01`); `tests/test_ratchet.py` pins `try_get_kernel(` counts.
- Search `src/` and `tests/` before you delete a kernel. Add every new test to `tests/cpu_suites.py`.

## 4. Prove equality

- **CPU header model ≠ OpenCL kernel oracle:** C++ arithmetic models prove algebra only — every new `.cl` kernel requires GPU byte-compare against its reference + dual-sentinel OOB (`0xDEAD`/`0xBABE`) + `M ∈ {1,2,3,4,5,7,8,13,16}` + edge codes (`-128` signed INT8), cancellation impulses (`#462`), partial tiles, `pos0 % 16` boundaries, `>= 3` seeds, and every decoder code in every lane.
- **Shared-KV verify & split-K `M`-invariance:** Constant split *count* does NOT ensure `M=1` vs `M>1` invariance when splits are carved from an `M`-dependent union; keep `M=1` on proven per-row kernels unless reduction is order-free (`int64`), and verify `Mid_o` rotation pairing (`stage2_mf` vs non-MF).
- **Lossy change:** KL or `rel_l2` against BF16, plus `ndiff = 0` against a CPU reference of the same format.
- **Model level (20-case + long-context ladder, rule `XS-PAR-01`):** **never claim `ndiff = 0` from 1–4 short 64-token greedy prompts alone.** Run BOTH the 20-case adversarial bank and the **long-context depth ladder** (`8K -> 128K+`, greedy + real `T>0` sampled, thinking OFF & ON, anti-vacuous depth gate):
  ```bash
  python3 tests/xe_exact_parity_harness.py --family <fam> --model <dir> \
    --long-context --context-depths 8192,32768,65536,131072 \
    --axes spec_vs_serial,graph_vs_eager,batch_vs_solo --thinking both
  ```
  Plus `base_vs_candidate` against `main` when replacing an existing kernel. Paste the receipt under `## Long-Context Lossless Parity (ndiff = 0)` in the PR.

## 5. Benchmark

- **Kernel timing:** interleaved `AB/BA` GPU timestamps (`zeEventQueryKernelTimestamp`), weights that are not in L2 (rotate through more data than the cache holds), old and new alternating in one process, median and range.
- **Model timing:** real model-card sampling, TS profiling off, same seed in both arms so both generate the same tokens. Run `A B B A` per seed for at least 3 seeds, under the GPU lock.
- **Discard one run per seed first.** On one host the second run of a seed was about 2% faster in serial decode and 6% faster with MTP, whichever arm it was. That is larger than many kernel gains.
- **Report both levels.** Microbenchmarks overstate: a `b8` expert gain of `4 us` alone was about `1 us` in a live step. If the ranges overlap, say so.
- Label `--vram-cap` runs `VRAM-cap sim on B70`. A compile on `bmg_g21` is not a `bmg_g21` measurement.
- Stop test servers by recorded PID.

## 6. Ship

Keep a rollback: an env toggle when the host chooses between kernels, `git revert` when a bit-exact rewrite replaces one in place. In the PR, give the measurement shape, medians with ranges, long-context `ndiff = 0` receipt (`XS-PAR-01`), spill result on both SKUs under the pinned release `ocloc`, and an explicit "not tested" line. Then run the `xe-serve-contracts` Verification Ladder (`./scripts/check-pr.sh`).
