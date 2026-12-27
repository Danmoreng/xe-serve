---
name: xe-serve-contracts
description: Mandatory pre-edit and pre-release rules for any xe-serve code, kernel, runtime, or doc change — covering 0-spill & portable SPIR-V gates, DMA/VMEM/RAII safety, ndiff=0 parity, 19 static gates (G1-G8), privacy, roofline floors, and purple-merge PR policy.
---

# xe-serve contracts

> **Jump:** §1 Zero-spill & portable SPIR-V · §2 Wire & format contracts · §3 DMA, VMEM & C++ RAII safety · §4 Exactness & spec parity · §5 19 static gates (`G1–G8`) · §6 Release & PR rules · §7 New-family roofline gate · §8 Verification ladder

Core philosophy: **fail closed** (never guess quant/geometry from filenames or shapes), **own the ABI** (`.cl` signatures, C++ launch arity, `KERNEL_STEMS`, and counts move together), **exactness before speed**, **public-clean by default** (zero private paths/hostnames/IPs/BDFs/attribution), and **`1× → N×` `--pp auto` baseline** with strictly opt-in `--moe-cpu-cold`.

## 1. Zero-spill & portable SPIR-V kernel gate (build-time + load-time)

- **Dual-SKU `0 B` spill & zero-FP64 SPIR-V (`./kernels/build_all.sh`):** every dispatched kernel must compile with `0 B` spill on both `bmg_g21` and `bmg_g31`, and every `.spv` (`47/47`) must declare zero `OpCapability Float64` (guard AOT-only `double` paths behind `#ifndef XE2_PORTABLE_SPV`). `parse_stats()` fails closed directly on `.ze_info` schema drift (`per_thread_scratch_size` without `spill_size:` or missing `execution_environment`/`simd_size`).
- **Lean `_decode128` twins (`VER-019`):** prune prefill-only kernels with `-D<MOD>_DECODE128_ONLY`; list every decode-dispatched prefix in `build_all.sh` (never narrow a filter to hide a spill).
- **Manifest & load-time gate:** keep `install.sh` (`KERNEL_STEMS` `38` required / `OPTIONAL_KERNEL_STEMS` `9` optional = `47` modules, `114` required / `141` total files, `1,302` unique kernels) synced with `src/hardware_doctor.hpp` (`tests/test_kernel_manifest.py`), grep `src/` + `tests/` before pruning kernels, and keep `L0Runtime` `zeKernelGetProperties().spillMemSize == 0` active (`XE_ALLOW_KERNEL_SPILLS=1` is diagnostic-only).

## 2. Strict wire, cache, and manifest contracts

- **`XEP3 v1` (`src/qwen4_nvme_prefix_cache.hpp`):** 4096-aligned files, atomic temp+rename, dual SSE4.2 CRC32C, strict `kv_layout` / `gdn_state_dtype` / `model_identity_hash`.
- **`P4DX v1` & `PDQ1` (`src/qwen4_pd_protocol.hpp`, `src/pd_http_bridge.hpp`):** 32 B header, per-frame CRC32C, canonical SHA-256 on `PrefillDone`, mandatory `--pd-key-env` / `XE_PD_KEY` bearer token on non-loopback binds.
- **Config allowlists (`src/xedraft_contract.hpp`, `src/dspine_b16.hpp`, `src/gemma4_config.hpp`, `src/nemochonk_config.hpp`, `src/muse_glimmer_config.hpp`):** unknown, missing, or mistyped keys fail closed.
- **Serving boundary invariants (`--vision-sidecar`, strict schemas, Anthropic blocks, queue cancellation):** `--vision-sidecar` isolates untrusted image decode/resize/patch extraction in a forked worker with pipes + POSIX shared memory, bounded timeout, `SIGKILL` cleanup, and one transparent respawn on unexpected crash; shared-memory names are cleaned on every fail path. User JSON Schemas (`response_format` and tool parameters) fail closed with HTTP `400` on unresolved/cyclic `$ref`, schema nesting depth `> 64`, negative/non-integer `maxLength`, and unsupported `response_format` keywords; `response_format` grammar schemas still fail closed with HTTP `400` on `maxLength > 8192`, while `tools[].function.parameters` (non-grammar) allow `maxLength > 8192` (`maxLength <= 8192` stays in tool grammars and is enforced by both DFA and `matches` in Unicode code points). `JsonVal::num_raw` preserves arbitrary-length integers through parse/stringify/Python output/const equality; empty and raw text tool arguments round-trip without coercion to `{}`. Anthropic `translate_request` keeps exact ordered `_xe_content_blocks` (`thinking`/`text`/`tool_use`) and `MessageAssembler` emits distinct blocks in chronological order. `GpuRequestGate` drops disconnected queued waiters immediately and multi-slot scheduler queues reap cancelled jobs without wedging later requests.


## 3. DMA lifetime, VMEM, C++ multi-exit dispatch & FFI RAII safety

- **Async `h2d()` lifetime:** never free, return, resize, or overwrite host buffers before `l0_.sync()` (batch restores annotate `// h2d-batch-synced` with one final `sync()`; multi-chunk prefill must size pinned `h_tok_ids` to `max_seq_len` and index by `+ start_pos`).
- **Dispatch, queues & zero-wait event hygiene:**
  - Route all launches through `L0Runtime::launch()` (`KernelDispatchCache` + 4-way 64-set Fibonacci-hashed fast cache, both invalidated via `dispatch_cache_epoch_` on `free_device()`/`free_host()`/`free_imported_host()`/`clear_dispatch_cache()`).
  - Discover copy engines across all copy-only queue groups (`dual=0` is hardware-native on `bmg_g31` / Arc Pro B70, which exposes 1 physical copy-only group `ord=1`, while multi-BCS Intel GPUs unlock `BCS0`+`BCS1` automatically; rollback `XE_L0_SINGLE_BCS=1`), drain `BCS1` (`copy_cl2_`) in `sync_bcs()` and `~L0Runtime()`; use the 8-slot `zeFence` ring (`submit_recorded_batch`/`wait_submission`/`sync_queue`, rollback `XE_L0_NO_FENCE_SYNC=1`) while keeping unconditional `zeCommandQueueSynchronize` inside `try_drain_for_teardown()`; emit zero explicit `barrier()` calls between sequential kernels on `IN_ORDER` lists; construct multi-rank TP/PP engines sequentially when sharing one `ze_context_handle_t`.
  - **Device-only event chains:** allocate GPU-to-GPU (CCS↔BCS or intra-step) events with `L0Runtime::create_event_pool(n, EventScope::DeviceOnly)` (`flags = 0`, `DEVICE` scope) and reset them on the GPU via `ccs_reset_event`/`bcs_reset_event` (`zeCommandListAppendEventReset`), never `ZE_EVENT_POOL_FLAG_HOST_VISIBLE` or `zeEventHostReset` in hot loops (`XE_L0_HOST_VISIBLE_EVENTS=1` stays rollback-only).
  - **Recorded command-list abort & zero implicit drains:** any failing capture path after `begin_record()` must call `abort_record(cl)` (restoring `active_cl_ = cmdlist_` and erasing `cl` from `recorded_cls_` so `~L0Runtime()` never double-destroys); avoid mixing immediate-list appends with un-synced `defer_last_submission()` replays (`implicit_drains == 0` in `[TS-RUNTIME]` / `[HOST-PROFILE]`).
- **Level-Zero driver memory cliffs:**
  - Never pass `> 4 GiB` to `alloc_imported_host()` (`DEVICE_LOST 0x70000001` on `xe`); split host MoE tiers into `<= 2 GiB` `alloc_host(..., 4096)` chunks under `HostPinBudget`.
  - **Intel NEO VMEM `offset == 0` law (`#139`):** never default VMEM pools to sub-offset (`offset > 0`) `zeVirtualMemMap` slices of one `zePhysicalMemCreate` handle — Intel NEO `libze_intel_gpu.so.1` segfaults (use-after-free) inside `zeVirtualMemUnmap`! Keep 1:1 `offset == 0` physical chunks (`2 -> 4/8 MiB` auto-widening when `vm.max_map_count < 131072`) and call `zeVirtualMemFree` **before** `zePhysicalMemDestroy`.
- **Multi-exit dispatchers, `noexcept(false)` & FFI RAII:**
  - Post-hooks in multi-tier dispatchers (e.g. `launch_lora_moe_out` across 17 `launch_moe` exits) must cover **every** leaf return while skipping recursive delegators so hooks run **exactly once**.
  - Any scope-exit destructor that dispatches GPU work or can throw (guarded by `std::uncaught_exceptions() == entry`) **MUST** be `~Guard() noexcept(false)` (implicit `noexcept(true)` crashes the server via `std::terminate()`).
  - **Constructor partial-allocation RAII:** multi-buffer GPU device wrappers (`GpuLogitFilterDevice`, `GpuZeroWaitSamplerDevice`, `create_event_pool`) must catch exceptions during construction and free all already-allocated device/host buffers or Level-Zero handles before rethrowing (C++ never invokes `~T()` if `T()` throws).
  - Wrap `dlopen`, `FILE*`, and C heap allocations (e.g. `WebPDecodeRGB`) in RAII *before* any throwing call or early return.
- **Fused-path hook guard, lazy scratch & error-path holds:**
  - **Fused-kernel bypass vs intermediate-buffer hooks (`#431`/`#435`):** whenever a fused kernel skips writing an intermediate activation buffer (e.g., `exl3_silu_down_b8_launch` skipping `d_mlp_act`), gate it against every downstream hook that reads that buffer (e.g., `!has_down_lora` before `launch_lora_apply(MlpDownProj, d_mlp_act, ...)`).
  - **Shrunk/lazy scratch audit (`#453`):** when reducing an initial scratch allocation (e.g., `d_exl3_a_f16`), audit **every** launch site that writes that buffer—including fallback branches like `launch_lm_head_f32` (`!use_lmh_ha`)—to call `ensure_*()` before launch.
  - **Bounds & error-path hold safety (`#441`/`#428`):** pass `std::span<const T>` (never raw `const T*` with an assumed capacity like `k_cap`) across policy/scheduler boundaries where per-slot vectors can shrink dynamically, run new CPU tests under `--sanitizer asan`, and in batch async-I/O reapers (`MoeBackfill::reap`) commit/release holds on completed items **before** throwing on a failed item.
- **Cross-engine enum audit:** adding a value to a shared policy enum (`Exl3PrefillDtype::Int4`, `Q4KvFormat::ManifoldS4d2b`) requires auditing every `switch`/`==` across all 10 engines (`src/*_{model,engine}.cpp`) so scratch + kernels are allocated everywhere accepted, or rejected fail-closed.
- **EXL3 Multi-GPU Parity Rule:** any new EXL3 engine or loader must wire `--pp` stage slicing and `--tp`/`--ep` sharding (matching the engine's non-EXL3 multi-GPU topology) or document an explicit architectural waiver in `tests/test_engine_parity_matrix.py` instead of leaving a silent or forgotten single-GPU guard.

## 4. Differential exactness & speculative parity

- **Exact kernels & `M=1` vs `M>1` raw-bit invariance:** verify `>= 3` seeds, NaN/Inf/signed-zero/subnormals, unaligned tails, `M` and depth boundaries, and unchanged subgroup/reduction order. Whenever a `.cl` kernel has `M==1` vs `M>1` or split-KV/tree-mask branches, prove raw FP32 partials / BF16 store bit-equality across `M=1,2,4,8,16`, cancellation impulses (`#462`), and dual-sentinel OOB guards (`0xdead`/`0xbabe`). Audit `M`-dependent split-K/chunk thresholds (e.g., `exl3_dec_sk_max_part_bytes` on 16 GB B50 `#455`, 512-row prefill caps during concurrent decode `#349`, MLA/MoE `M`-thresholds `#199`) so serial `M=1` and verify `M=K+1` keep identical reduction order.
- **Hardened E2E 20-case parity & anti-vacuous coherence gate (HARD RULE):** **never claim `ndiff = 0` or correctness from 1–4 short 64-token greedy prompts, first-token-only checks, or self-determinism (`run1 == run2` on one binary)** (`#471`/`#462` diverged at chars `325–434`, and a wrong quant tile layout or `H_in` mode can be 100% deterministic while emitting gibberish). Always run:
  1. **Cross-engine real-checkpoint parity (NOT synthetic-only):** verify multi-domain (`prose`, `code`, `math`, `structured_json`, `128–256` tokens + `pos0 % 16` boundaries) full-sequence generation and logits against a Python/CPU reconstructed-`W_q` reference (`kl_mean`, `kl_p99`, `first_divergence_tok`), plus fail-closed anti-gibberish/anti-loop coherence (strip `[tokenizer]`/`[L0]`/`[sampling]` diagnostics first; reject consecutive substring/n-gram loops, mojibake, and low lexical diversity).
  2. **20-case `xe_exact_parity_harness.py`:** `python3 tests/xe_exact_parity_harness.py` (`9` greedy + `11` real model-card `T>0` coupled-sampling cases across `>= 4` seeds, `96–256` tokens, tile-boundary `pos0 % 16` offsets, **both thinking OFF & thinking ON**), enforcing strict 5-field anti-vacuous parity (`reasoning_content`, `content`, `completion_tokens > 0`, `finish_reason`, cold `cached_tokens == 0`) across `spec_vs_serial`, `graph_vs_eager`, and `batch_vs_solo`.
  3. **Across-context X-Ray & Needle-in-a-Haystack:** run `XE_SERVE_TS_PROFILE=1` across `4K/16K/32K+` prefill & decode (catch `>15%` hotspots, `<80%` MBU projections, and hidden syncs) and `8K`/`32K+` NIAH exact passkey recall (catch multi-chunk `M>1` vs `M=1` drift, `h_tok_ids` clobber, and KV/conv state corruption).
- **Lossy formats, QAT contract & ZERO W4A4 cheats (HARD RULE):** prove (a) KL/`rel_l2`/PPL vs BF16 (`tests/quality_gate_suite.py` + `--nc2-known-bad`) and (b) `ndiff = 0` vs CPU/FP32 reference of the same format. **NEVER** lower activation precision below a checkpoint's quality/QAT contract to chase speed: uncalibrated `W4A4` (`int4` prefill activations on BF16/W4A8/EXL3 weights) severely degrades real-logit quality (`Qwen3.8-27B` vs FP16: `g256` `KL=7.98e-2, PPL +6.76%, top1=88.5%`; `g512` `KL=7.92e-2, PPL +3.90%`; `row` `KL=1.29, PPL +230.6%, SQNR 2.7 dB` vs lossless `INT8` `KL=1.84e-3, PPL +0.33%, top1=98.4%`) and is **strictly banned** from defaults, benchmarks, and breakthrough claims. Always pursue **highest quality AND highest speed** simultaneously — discard any path that trades quality for speed.
- **Speculative greedy parity (`ndiff = 0`):** `--mtp-k`, `--dflash`, `--dspark`, `--suffix-draft`, `qwen4_tree`, and SoloSpec must match serial greedy (`XE_G4DF_BATCH_VERIFY=1` and `XE_MOE_CPU_COLD=1|fast` sit outside). Always call `clamp_spec_accepted_tokens()` BEFORE committing KV/state/taps (`#189`), check `eos.count(drafts[d])` **before** `++acc` in sampled loops, and keep `SpecAdaptiveBackoff` history-only.
- **Speculative Accepted-Draft-EOS Contract:** every speculative loop MUST break immediately on an accepted draft EOS (never emit a trailing draft or phantom bonus token), keep KV `pos` and prefix-cache `history` strictly equal to committed KV tokens (never record an uncommitted bonus EOS), and invalidate live prefix-cache state cleanly on any mid-span non-EOS callback/stop-string/guard stop (`tests/test_spec_eos_contract_cpu.cpp`).

## 5. Static audit (`19` gates) & `G1–G8` matrix

`tests/audit_static.py` enforces **19 static gates**: (1) OpenCL macro self-shadowing; (2) **G1** OpenCL ↔ C++ ABI (`>= 90%` launches, strict `any()` multi-candidate arity, dynamic prefix & literal lookup check); (3) **G7** duplicate `__kernel` symbol check; (4) `VER-019` `_decode128` spill coverage; (5) C++ `-Wall -Wextra -Wuninitialized`; (6) `install.sh` syntax; (7) public privacy scan; (8) async `h2d(.data())` lifetimes; (9) **G2** zero unguarded `sync()` in all `7` recorded decode bodies; (10) **G6** `<= 900` LOC new-header budget + `qwen4_model.hpp` containment; (11) Docker/LICENSE/kernel-count/version parity; (12) `tests/cpu_suites.py` CI wiring; (13) SPDX headers; (14) `xe-core v2` contract; (15) doc CLI/env parity; (16) release claim & kernel SHA parity; (17) `README.md <= 200` lines & structure; (18) IGC `dot_acc_sat` hazard; (19) IGC `intel_sub_group_2d_block_{write,read}` vector-pointer cast hazard (`libigc2 2.28.4 / ze_info 1.73`).

| Gate | Requirement | Enforced in |
|---|---|---|
| **G1** | `>= 90%` ABI-verified launches, strict multi-candidate `0` arity mismatches, `KERNEL_STEMS` parity | `audit_static.py`, `test_kernel_manifest.py` |
| **G2** | `0` unguarded host `sync()` across all `7` recorded decode step bodies | `audit_static.py` |
| **G3** | `0` heap allocations per warm decode/sampler/grammar/backoff step | `test_hot_path_zero_alloc_cpu.cpp` |
| **G4** | Fail-closed `.ze_info` schema + `0 B` spill (`80/80` `.bin`) + zero-FP64 `.spv` (`40/40`) + runtime `spillMemSize == 0` | `build_all.sh`, `test_kernel_spill_gate.py`, `l0_runtime.cpp` |
| **G5** | Universal 10-engine × 7-contract feature parity matrix | `test_engine_parity_matrix.py` |
| **G6** | `<= 900` LOC new headers + `qwen4_model.hpp` `.cpp` include containment | `audit_static.py` |
| **G7** | Unique preprocessed `__kernel` symbols & `-D*_DECODE128_ONLY` pruning (`15` pairs) | `audit_static.py`, `test_kernel_manifest.py` |
| **G8** | DMA safety, `ndiff = 0`, `[TS-MBU]`, privacy/SPDX, `cpu_suites.py` + ASan/TSan, XPU sync, `README <= 200` | `audit_static.py`, `.github/workflows/ci.yml` |

## 6. Release hygiene, channels & purple-merge PR rule

Per `docs/RELEASE-CONDITIONS.md`:
- **Zero `--greedy` speed headlines (HARD RULE):** `--greedy` (`temp=0`) is strictly for `ndiff = 0`. Publish real model-card sampling (`n >= 3` median) across full context curves (`4K -> 256K+`, `prefix_cache_hits == 0`) via `tools/xe_release_bench.py`.
- **Provenance, VRAM budget & channels:** label `--vram-cap` runs `VRAM-cap sim on B70` (never native `bmg_g21`). Track baseline fixed scratch/staging VRAM on `12–16 GB` cards (`B580`/`B50`, `#425`): unbudgeted `+0.3 GiB` staging growth silently shrinks MoE cache slots and causes `>20%` decode regressions. Stable `v0.X.0` moves `:latest`/`:0.X`; patches `v0.X.1..N` reuse unchanged kernel packs; `-rc.N`/`-alpha.N` tag `:v0.X.Y-<pre>` only.
- **Highest-Quality Default-Only & Zero Opt-In Breakthroughs (HARD RULE):** every speed win MUST preserve highest quality (real-logit KL/PPL parity + hardened `ndiff = 0`) AND be **ON by default** out of the box (`xe-serve run` / `xe-serve quickstart`). **NEVER** ship quality-degraded opt-in modes (e.g., `W4A4` / `--prefill-precision int4` or hidden `XE_*` knobs) to fabricate headline throughput numbers — reserve `XE_*` env flags strictly for emergency rollback or diagnostics.
- **Purple `Merged` PR rule (HARD RULE):** never close an included community PR as `closed` after cherry-picking; merge via `pull_request_merge` or preserve its exact `refs/pull/<N>/head` parent so GitHub marks it purple `Merged`.

## 7. Peak-silicon roofline gate (new model families)

No new family ships without all 8 gates: (1) FP8 `1×32 UE8M0` or exact QAT/EXL3 on all KL-passing dense projections (`<= 25%` BF16 decode bytes); (2) chunkwise WY XMX DPAS linear-attention prefill (never scalar `for t`); (3) zero-sync GPU MoE grouping (`step >= 4096`); (4) hardware 2D block reads in XMX prefill; (5) default-ON verify grouping & hot fusions; (6) 1-sweep `16K–32K` prefill + Slab Loans + `io_uring` `128-QD` `PRE_COLD` (`>= 1,000 tok/s` @ `32K`) on `> VRAM` MoE; (7) `[TS-MBU] >= 80%` on major decode projections (`0` per-layer syncs) + Day-0 GPU vision on multimodal checkpoints; (8) independent adversarial pass confirming `ndiff = 0`, `8K`/`64K`/`256K` NIAH, **`>= 70%` achievable roofline**, and `100%`-quadrant media verification (reasoning ON).

## 8. Canonical verification ladder

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/test_engine_parity_matrix.py
python3 tests/test_kernel_spill_gate.py
python3 tests/cpu_suites.py --group cpp,py   # includes test_vision_sidecar_cpu, test_structured_hardening_cpu, queue/schema/Anthropic regressions
./tools/sync_xpu_skill.sh --check
./kernels/build_all.sh                                                       # when .cl, flags, counts, or dispatch changed
python3 tests/xe_exact_parity_harness.py --family <fam> --model <dir> --axes spec_vs_serial,graph_vs_eager,batch_vs_solo --thinking both # 20-case hardened parity gate
python3 tests/release_smoke_matrix.py --model <dir> [--dflash <dir>] [--tp2] # live 1-GPU + P2P / XE_TP_NO_P2P=1 parity
```
