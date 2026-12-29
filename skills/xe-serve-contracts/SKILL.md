---
name: xe-serve-contracts
description: Load before editing src/, kernels/, CI, or releases — rule-ID contract covering 0-spill kernels, long-context ndiff=0 parity, DMA/VMEM/RAII safety, ratchets, hygiene, and PR policy.
---

# xe-serve contracts (Rulebook)

> **Canonical rulebook.** Other skills link here by rule ID instead of restating rules. Pack counts and SHA live in `install.sh` (`KERNEL_STEMS` / `OPTIONAL_KERNEL_STEMS` / `KERNELS_SHA256`) and `src/version.hpp`. Review tiers and recurring issues live in [`REVIEW.md`](../../REVIEW.md).

## Rule Index

| ID | Rule | Enforced By |
|---|---|---|
| `XS-KRN-01` | Dual-SKU `0 B` spill (`bmg_g21` + `bmg_g31`) under pinned release `ocloc`, zero-FP64 `.spv`, load-time `spillMemSize == 0` | `kernels/build_all.sh`, `Kernel 0-spill gate` CI, `l0_runtime.cpp` |
| `XS-PAR-01` | **Long-context lossless parity (`ndiff = 0`)**: `8K -> 128K+`, greedy + real `T>0` sampled, thinking OFF & ON, anti-vacuous depth gate | `tests/xe_exact_parity_harness.py --long-context`, `pr-triage.yml`, `REVIEW.md` |
| `XS-PAR-02` | Hardened 20-case E2E parity + `M=1` vs `M>1` raw-bit invariance + accepted-draft-EOS contract | `tests/xe_exact_parity_harness.py`, `tests/test_spec_eos_contract_cpu.cpp` |
| `XS-FBK-01` | No silent `try_get_kernel` fallback off XMX / fail-closed formats & config allowlists | `tests/test_ratchet.py`, `REVIEW.md` |
| `XS-ENV-01` | No new raw fail-open `getenv(...)` parsing; document every new CLI flag / `XE_*` env var | `tests/test_ratchet.py`, `audit_static.py` Gate 15 |
| `XS-DMA-01` | Async `h2d()` lifetime, `abort_record(cl)`, device-only events, `BCS0/BCS1` drain, `0` unguarded sync in decode | `audit_static.py` Gates 8–9 |
| `XS-VMEM-01` | Intel NEO `offset == 0` VMEM chunks (`zeVirtualMemFree` before `zePhysicalMemDestroy`), `<= 2 GiB` `alloc_host` slabs | `src/l0_runtime.*`, `REVIEW.md` |
| `XS-RAII-01` | `~Guard() noexcept(false)` if throwing/dispatching; partial-ctor cleanup; `std::span` bounds; `dlopen`/`FILE*`/C-heap RAII | ASan/UBSan + TSan CI |
| `XS-WIRE-01` | `XEP3 v1` / `P4DX v1` / `PDQ1` framing, CRC32C, vision-sidecar isolation, strict JSON Schema (`maxLength <= 8192` grammar) | `tests/cpu_suites.py` |
| `XS-TOOL-01` | Native tool calling ships whole (token-for-token `chat_template.jinja` + stream/non-stream on Chat/Anthropic/Responses) | `tests/test_*_tokenizer.py` |
| `XS-BENCH-01` | Real model-card `T>0` sampling across full context curve (`4K -> 256K+`), no greedy headlines, no `W4A4` cheats, no opt-in breakthroughs, label `--vram-cap` | `docs/RELEASE-CONDITIONS.md`, `audit_static.py` Gate 16 |
| `XS-HYG-01` | Zero private paths/IPs/creds/AI attribution, SPDX headers, `<= 900` LOC new headers, `cpu_suites.py` wiring, purple-merge community PRs | `audit_static.py` Gates 7, 10, 12, 13, 17 |
| `XS-ROOF-01` | New-family Day-0 roofline gate (`>= 70%` achievable roofline, `[TS-MBU] >= 80%` decode, `8K/64K/256K` NIAH, `ndiff = 0`) | `skills/xe-serve-adding-a-model/SKILL.md` |

## `XS-KRN-01` — Zero-spill & portable SPIR-V

- Every dispatched kernel compiles with `0 B` spill on both `bmg_g21` and `bmg_g31` under the pinned release `ocloc` toolchain (`docker build --target kernels --build-arg BUILD_KERNELS=local`).
- Every `.spv` declares zero `OpCapability Float64` (guard AOT-only `double` paths with `#ifndef XE2_PORTABLE_SPV`). `parse_stats()` fails closed on `.ze_info` schema drift.
- Lean `_decode128` twins prune prefill-only kernels with `-D<MOD>_DECODE128_ONLY`; never narrow a filter to hide a spill.
- Keep `install.sh` synced with `src/hardware_doctor.hpp` (`tests/test_kernel_manifest.py` is the canonical source for module/file counts). Keep runtime `zeKernelGetProperties().spillMemSize == 0` active (`XE_ALLOW_KERNEL_SPILLS=1` is diagnostic-only).

## `XS-PAR-01` & `XS-PAR-02` — Long-context lossless parity (`ndiff = 0`)

- **Non-negotiable rule:** Never claim lossless inference or `ndiff = 0` from short 64-token greedy prompts alone. Any PR touching `src/` or `kernels/` that can affect logits, tokens, KV cache, attention, MoE routing, speculation, or batch/TP execution MUST include a receipt from the long-context depth ladder (or an explicit `N/A: <reason>`):
  ```bash
  python3 tests/xe_exact_parity_harness.py --family <fam> --model <dir> \
    --long-context --context-depths 8192,32768,65536,131072 \
    --axes spec_vs_serial,graph_vs_eager,batch_vs_solo --thinking both
  ```
- The ladder verifies non-repetitive filler + embedded passkey at 50% depth across `pos0 % 16` offsets, **both greedy and real model-card `T>0` coupled sampling**, **both thinking OFF and ON**, and fails vacuously if `prompt_tokens < 0.65 * target_depth` or `ref.prompt_tokens != cand.prompt_tokens`.
- **Linear rejection-sampling (`XS-PAR-01` clarification):** Trajectory `ndiff = 0` at `T > 0` applies to position-keyed Coupled Gumbel-Max (`src/xe_core/coupled_gumbel.hpp`) and deterministic fixed-seed paths. For uncoupled Leviathan/Chen rejection sampling (`min(1, p/q)`) when a change alters proposal `q` or adaptive-`K` draw counts, `T > 0` `spec_vs_serial` `ndiff = 0` is waived iff: (1) greedy `8K -> 128K+` (thinking OFF & ON) passes `100%` `ndiff = 0` on all axes, (2) the exact rejection/residual law and KV/state rollback invariants are verified unchanged, and (3) the full `8K -> 128K+` `T > 0` receipts (all mismatches published, zero hangs/corruption, plus real `T > 0` acceptance & AB/BA `tok/s` vs `main`) are attached.
- For `M==1` vs `M>1` or split-KV/tree-mask kernels, prove raw FP32/BF16 bit invariance across `M=1,2,4,8,16`, cancellation impulses, and dual-sentinel OOB guards (`0xdead`/`0xbabe`).
- Every speculative loop must call `clamp_spec_accepted_tokens()` before committing KV/state/taps, break immediately on accepted draft EOS, check `eos.count(drafts[d])` before `++acc`, and keep `SpecAdaptiveBackoff` history-only (`XE_G4DF_BATCH_VERIFY=1` and `XE_MOE_CPU_COLD=1|fast` sit outside the greedy parity guarantee).
- Lossy weight/KV format changes must also pass multi-domain KL/PPL vs BF16 (`tests/quality_gate_suite.py` + `--nc2-known-bad`). Discard out-of-distribution activation quant (e.g. uncalibrated `W4A4`) outright.

## `XS-FBK-01`, `XS-ENV-01`, `XS-DMA-01`, `XS-VMEM-01`, `XS-RAII-01`

- **Fail closed (`XS-FBK-01`):** Never infer tensor quant format from filenames/shapes; unknown/missing/mistyped keys in config allowlists (`src/xedraft_contract.hpp`, `src/dspine_b16.hpp`, `src/gemma4_config.hpp`, `src/nemochonk_config.hpp`, `src/muse_glimmer_config.hpp`) fail closed. Audit every `switch`/`==` across all 12 engines when adding a shared policy enum value.
- **Debt ratchet (`XS-ENV-01`, `XS-DMA-01`, `XS-KRN-01`):** `tests/test_ratchet.py` pins comment-stripped counts for `try_get_kernel(`, `getenv(`, `barrier(`, `ZE_EVENT_POOL_FLAG_HOST_VISIBLE`, `zeEventHostReset(`, and `zeCommandQueueSynchronize(` in `src/`, plus `0` unguarded `double` in `kernels/*.cl` (`tests/ratchet_baseline.json`). The baseline may only shrink.
- **DMA & queues (`XS-DMA-01`):** Never free/return/overwrite host buffers before `l0_.sync()` after `l0_.h2d()` (batch restores mark `// h2d-batch-synced`). Route launches through `L0Runtime::launch()`. Use `EventScope::DeviceOnly` events reset on GPU. Call `abort_record(cl)` on any failing `begin_record()` path. Drain `BCS1` in `sync_bcs()`/`~L0Runtime()`. Zero `sync()` inside the 7 recorded decode step bodies.
- **Driver memory cliffs (`XS-VMEM-01`):** Never pass `> 4 GiB` to `alloc_imported_host()` (`DEVICE_LOST`). Intel NEO segfaults on sub-offset (`offset > 0`) `zeVirtualMemMap` slices inside `zeVirtualMemUnmap` — keep 1:1 `offset == 0` physical chunks and call `zeVirtualMemFree` before `zePhysicalMemDestroy`.
- **RAII & hooks (`XS-RAII-01`):** Post-hooks in multi-exit dispatchers must cover every leaf exit once (skip recursive delegators). Gate fused kernels that skip intermediates against downstream hooks (e.g. LoRA). Audit every lazy scratch writer with `ensure_*()`. Pass `std::span<const T>` across dynamic-capacity boundaries. Release holds on completed async-I/O items before throwing.

## `XS-WIRE-01`, `XS-BENCH-01`, `XS-HYG-01`

- **Boundaries (`XS-WIRE-01`):** `XEP3 v1` uses 4096-aligned atomic temp+rename + dual CRC32C. `P4DX v1` requires bearer auth on non-loopback binds. `--vision-sidecar` isolates untrusted image decoding in a forked worker. User JSON Schemas fail closed HTTP `400` on cyclic/unresolved `$ref`, depth `> 64`, negative/non-int `maxLength`, and `response_format` `maxLength > 8192`.
- **Benchmarks (`XS-BENCH-01`):** Real model-card `T>0` sampling (`n >= 3` median) across `4K -> 256K+` (`prefix_cache_hits == 0`) via `tools/xe_release_bench.py`. `--greedy` is for `ndiff = 0` only. Label `--vram-cap` runs `VRAM-cap sim on B70`. Ship lossless speed wins ON by default; reserve `XE_*` flags for emergency rollback/diagnostics. Track fixed staging/scratch VRAM on 12–16 GB cards.
- **PRs & channels (`XS-HYG-01`):** Merge external contributor PRs via `pull_request_merge` (preserve `refs/pull/<N>/head` ancestry for purple `Merged` badges — never cherry-pick and close). Pre-releases (`-rc.N`/`-alpha.N`) move `:v0.X.Y-<pre>` only, never `:latest`. Every release ships **both** `linux-x86_64.tar.gz` and `windows-x86_64.zip` prebuilt bundles (`release-bundle.yml` + `windows-msvc-build` CI gate, enforced by `tests/test_install_pack_pin.py`). Run `scripts/check-pr.sh` before pushing.

## Verification Ladder

```bash
./scripts/check-pr.sh --fast
./scripts/check-pr.sh
./tools/sync_xpu_skill.sh --check
./kernels/build_all.sh                                       # when .cl / flags / manifest changed
python3 tests/xe_exact_parity_harness.py --family <fam> --model <dir> --long-context --axes spec_vs_serial,graph_vs_eager,batch_vs_solo --thinking both
python3 tests/release_smoke_matrix.py --model <dir> [--dflash <dir>] [--tp2]
```
