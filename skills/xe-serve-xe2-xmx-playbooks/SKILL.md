---
name: xe-serve-xe2-xmx-playbooks
description: Use when diagnosing slow prefill/decode or choosing an Xe2/XMX optimization in xe-serve — covering 4 roofline regimes, launch-size MBU expectations, subgroup-unpack/prefetch/wave laws, MXFP4 and EXL3 decode, DPAS break-evens, and verified dead ends.
---

# Xe2/XMX performance playbook

> **Jump:** §1 Regimes · §2 Silicon constants · §3 Decode laws · §4 Prefill laws · §5 Shipped primitives · §6 Dead ends · §7 Host wait-hunter · **KroQ / Wave 8–11 deep notes:** [`docs/reference/xe2-xmx-kroq-playbooks.md`](../../docs/reference/xe2-xmx-kroq-playbooks.md)

Applies to Battlemage (`bmg_g21`: B570/B580/B50/B60; `bmg_g31`: Pro B65/B70). Build, spill gate and AB/BA workflow: `xe-serve-kernel-pr`. TP/PP/replay: `xe-serve-multi-gpu-and-graphs`.

Kernel numbers below are native `1x Arc Pro B70` unless a line says otherwise. A kernel gain is a **hypothesis** for another shape or SKU: re-measure it there.

## 1. Four regimes (classify before editing)

| Regime | Workload | Ceiling (`B70 / B60 / B580 / B570 / B50`) | First lever |
|---|---|---|---|
| **1. Weight/KV-read decode** | `M = 1..16` | `bmg_g31` B70: `608 GB/s` pin / `~593` STREAM (`97.5–97.9%`); `bmg_g21` B60/B580: `456`; B570: `380`; B50: `224` | Fewer bytes; §3 for launches `< ~20 MB` |
| **2. XMX prefill** | `M >= 64`, resident | B70: `183.5 TF` BF16 · `367 TOPS` INT8 · `734 TOPS` INT4 | 256-GRF `Local=512` (`8×4` SGs) DPAS, 2D block reads, L2-Strip, grouped MoE |
| **3. Offload-bound MoE** | weights `> VRAM` | PCIe and NVMe of the host | Tiering and async I/O (`xe-serve-quantization-and-moe-offload`). Kernel gains usually vanish end to end |
| **4. Host / launch-bound** | small models, eager loops | host syncs, about `2 us` saved per launch removed at `M = 1` | Graph replay, `KernelDispatchCache`, launch fusion |

Attribute with `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>` (`src/ts_mbu.hpp`), then time end to end with it OFF. Regime 3 or 4 means the kernel is the wrong place to work.

## 2. Silicon constants

| Fact | Value |
|---|---|
| Xe-core & BW | `8` XVEs/core. `bmg_g31` B70: `32` Xe-cores, `608 GB/s` pin (`~593` STREAM). `bmg_g21` B60/B580: `20` Xe-cores, `456 GB/s` |
| Hardware threads | **`64` per Xe-core at 128-GRF, `32` at 256-GRF** (B70 total: `2,048` / `1,024`) |
| Work-group limit at SIMD16 | `1,024` work-items at 128-GRF, **`512` at 256-GRF**. `ocloc` compiles a larger 256-GRF group with `0 B` spill, then `zeKernelCreate` fails with `0x78000013` |
| WG SLM limit | `<= 65,536 B` on `bmg_g21`/`bmg_g31` (prefer `< 61,440 B`); exact `65,536 B` needs dual-SKU `zeKernelCreate` + launch receipt |
| Work-group slots per wave | `Xe-cores x threads per Xe-core / subgroups per group` |
| Integer budget at the pin rate | `XVEs x 16 x clock / (weights/s)`: `4.72` ops per weight at 2 bpw on B70, `3.37` on B60. Double it at 4 bpw |
| Low-bit float DPAS | None. FP8 and MXFP4 weights are decoded in registers first |

## 3. Decode laws

**Launch size decides what is slow.** On Qwen4-35B-A3B EXL3 4.17, `M = 1`, the same kernel family ran at:

| Launch | Bytes | MBU |
|---|---:|---:|
| `lm_head` | `318 MB` | `94.7%` |
| `gdn.qkvz` pair | `15.8 MB` | `69.3%` |
| routed gate+up / down | `8.5 MB` / half of it | `59.4%` / `50.8%` |

Large launches are bandwidth-bound: cut bytes. Short launches also pay for occupancy and instruction count, so the four laws below apply to them.

1. **A branch on the lane is not uniform.** `if (ch == 0)`, where `ch` comes from the subgroup lane, runs both sides in every thread. Use `select`, or shift by a per-lane count. In the `b6` expert kernels this gave `+2` to `+9.6%` MBU. A branch on `M`, rank or a tile count *is* uniform and has no divergence to remove: leave it.
2. **A prefetch must cover the block it announces.** `8r16x1c` prefetches covered 8 of the 12 rows in a `b6` block; removing them gave `+7` to `+11%` MBU, and prefetching all 12 rows was `10-18%` slower than none. For `b10` experts the sign changed with `M`. Test "no prefetch" first and measure every `M`.
3. **Fill whole waves.** 96 work-groups on 64 slots take two waves, the second half empty. Give each subgroup two K-slices **in separate accumulators**: half the threads, the same FP32 order. The `qkv + z` pair went from `33.7` to about `29 us` (`#394`). Select this shape at run time from the core count, because 20-core cards have a different wave boundary.
4. **Unpack codes with signed shifts.** Move the code to the top of a 16-bit lane, shift right arithmetically (this keeps the sign), mask once: `E2M1 = (t >> 3) & 0x8E00`, `E4M3 = (t >> 1) & 0xBF80`, read as FP16. Exact for every code, signed zero and subnormals included. Against widening each code on its own this gave `1.11-1.17x` on NemoChonk MXFP4 experts, `1.06-1.13x` on Muse NVFP4 and `1.01-1.11x` on Inkling-2 MXFP8, and only about `1.01x` on a FP8 GEMV already near 90% MBU. The whole NemoChonk Nano step at `--tp 2` gained 3.4%. Unpackers that already mask **two codes per 32-bit operation** (Inkling-2 NVFP4, DeepSeek-V4.1 MXFP4) gained nothing or lost up to 4%: leave those.

Bit-exact rewrites keep the FP32 reduction order. Hoisting an activation sum out of a K-slice, or merging accumulators, changes it.

**QAT W4A8 dense (Muse Glimmer, `gs = 256`)** uses three exact paths that share the `int32` group dot: `M = 1` two-row GEMV, `M = 2..16` `mg_q4_xmx_m16_i8_*` (weights unpacked in registers, no SLM or barriers), `M > 16` L2-Strip `mg_dp_gemm_sc_i8`. Store linear scales as `[G, N]`, `embed_tokens` scales as `[V, G]`.

## 4. Prefill laws

- **`Local=512` (`8×4` SGs = `32M×32N/SG`, 64 acc GRFs) beats `Local=256` (`4×4` SGs = `64M×32N/SG`, 128 acc GRFs)** across every L2-strip DPAS precision on B70 because 8 M-subgroups share each L1 B-tile and cut register pressure in half (`+4.5%` FP16, `+16.3%` INT8 row).
- **Highest-Quality Default-Only Rule for Prefill:** Always pursue **highest quality AND highest speed out of the box**. Lossless `INT8` (`s8×s8`, `367 TOPS` on B70, `Qwen3.8-27B` real-logit audit vs FP16: `KL = 1.84e-3`, `PPL +0.33%`, `SQNR 21.8 dB`, `top1 = 98.4%`, `32/32` greedy exact) and BF16 are the ONLY valid default/headline precision tiers. **NEVER** drop activations to `W4A4` (`int4`) on BF16/W4A8/EXL3 checkpoints or hide speed claims behind opt-in flags (see §6: `W4A4 g256/g512/row` degrade real-logit PPL by `+3.9%` to `+230.6%` and are strictly banned).
- **Zero-Repack `367 TOPS` `s8 × s8` for BF16 & Native INT8 Models** (`qwen4_bf16_actq_i8_row`, `qwen4_bf16_w_strip_to_i8`, `qwen4_i8_gemm_s8s8_32x32`): `intel_sub_group_2d_block_read_transpose_32b_16r8x1c` reads row-major `[n_cnt, K]` `char` weights (`x = k0 >> 2`, `pitch = K`) straight into the VNNI B-operand for `intel_sub_group_i8_i8_matrix_mad_k32` — zero VNNI repack, zero SLM, zero permanent weight VRAM (`0 B` extra VRAM when `auto`/`bf16`). Measured `+19.04%` E2E on `LFM3-1.7B` 4K (`20,865 -> 24,837 tok/s`, `ndiff = 0` on `bf16`).
- **Multi-row FP8 XMX** (`glm5_fp8w128_xmx_bf16`, `dsv41_fp8_xmx_gemm`): `18.6–20.9 TF` at `M >= 17` (`~11%` BF16 peak) — `GLM-5.3` `Local=128` `32M×64N` trap; upgrade to `Local=512` DPAS.
- **Verified math regimes:**
  - *Exact 2-stage certified `lm_head` (BF16/FP16 heads only, greedy/top-K):* **INT6-g128 + 2-bit residual plane + BF16 rescore (`2.37–2.56×` lossless)**; do NOT add to `2.5 bpw` EXL3 heads, and fall back to full BF16 for flat Gumbel-Max tail mass. INT2/3/4 and SVD-64/128 fail Cauchy-Schwarz (`~100%` survivors).
  - *Chunkwise GDN WY:* single-BF16 DPAS WY has `50.5–60.6%` BF16 mismatch vs serial `M=1` (use **2×BF16 split-2 DPAS WY** + chunk-resident fusion for prefill; verify logit-level `ndiff=0`). Keep verify/decode (`M=1..16`) serial `m8`/`m1`.
- **Read tiles with 2D block reads** inside the consuming iteration (tiles carried across iterations copy).
- **Bounds:** map `chunk <= 0` to `kMaxPrefill` before clamping; fail closed unless `M * K` fits scratch (`v_head` included); run `lm_head` on last row only.

## 5. Shipped primitives to reuse

| Primitive | Where | Rollback |
|---|---|---|
| Cooperative SLM attention, 128-GRF | `attn_gqa_slm_{bf16,i8}_d*`, `mg_gqa_splitkv_*` | `XE_NO_SLM_ATTN=1` |
| Single-launch ViT XMX attention | `vis_sdpa_xmx_bf16` (`20,736 -> 27` launches per image) | `XE_VISION_LEGACY_ATTN=1` |
| Row-invariant `M = 1..16` MLA XMX | `glm5_mla_*_xmx_bf16` | `XE_GLM5_MLA_XMX=0` |
| Paired EXL3 projections | `exl3_pair_dec_*` (one launch for two matrices) | `XE_EXL3_NO_PAIR_B8=1` (`b8`) |
| 32-row multi-slot `lm_head`, 64-group router | `qwen4_ms_lm_head_row_w8a16`, `qwen4_router_gemv_topk8_m1` | — |
| GPU grammar mask & sparse penalties (graph-recordable) | `xe2_logit_bitmask_f32`, `xe2_logit_sparse_penalties_f32`, `GpuLogitFilterDevice` | — |
| Zero-wait in-graph GPU sampler (`64 B/row` readback) | `xe2_sample_mass_rows_s1/s2`, `xe2_sample_gumbel_argmax_s1/s2`, `xe2_sample_top64_draw`, `GpuZeroWaitSamplerDevice` | `XE_GPU_SAMPLE_DRAW=0` |
| Device-only GPU event rings & staging rings | `EventScope::DeviceOnly`, `ccs_reset_event`/`bcs_reset_event`, `xe_core/{event_ring,host_staging_ring}.hpp` | `XE_L0_HOST_VISIBLE_EVENTS=1` |
| Multi-copy BCS0/BCS1 router & uncached host writes | `L0Runtime::copy_bcs_routed`, `select_bcs_lane`, `alloc_host_uncached`, `warmup_peer_copy` | `XE_L0_SINGLE_BCS=1` |
| Fence-ring async/batched replay & 4-way 64-set cache | `submit_recorded_batch`, `submit_recorded_async`, `wait_submission`, `fast_dispatch_` | `XE_L0_NO_FENCE_SYNC=1` |
| 2-pass SLM radix+bitonic Top-K + K-way merge (`5.87–7.09×`) | `topk_f32_stage1`/`topk_f32_stage2`, single-band `M <= 16` `lm_head_bf16_xmx_f32` | — |
| `S=4` CCS/BCS TP=2 P2P AR overlap + fused INT8 unpack-norm (`+12.5%` Muse `2×B70 TP=2` 4K) | `exl3_dp_launch_part_sliced`, `mg_tp2_ar_unpack_add_i8_post_pre_norm_bf16` | `XE_MUSE_TP_OVERLAP=0`, `XE_MUSE_TP2_FUSED_UNPACK_NORM=0`, `XE_Q3_RS_OVERLAP=0` |
| Zero-repack `367 TOPS` `s8×s8` BF16 L2-strip & INT8 prefill (`Local=512`) | `qwen4_bf16_actq_i8_row`, `qwen4_bf16_w_strip_to_i8`, `qwen4_i8_gemm_s8s8_32x32` | `--prefill-precision bf16` |

## 6. Verified dead ends & serving/DMA traps

- **Memory / DMA / driver:** GPU cold-expert reads from host USM (`-31%`); `> 4 GiB` `alloc_imported_host()` (`DEVICE_LOST`); `offset > 0` `zeVirtualMemMap` slice (driver `SIGSEGV`); reusing pinned token buffer across chunks; `HOST_VISIBLE` events / `zeEventHostReset` in hot GPU-to-GPU chains (use `DeviceOnly`); un-synced deferred replays + imm-list appends (`drain_before_imm_append()`); `bmg_g31` exposes only 2 queue groups (`ord=0 COMPUTE|COPY|COOP`, `ord=1 COPY`, so `dual=0` is hardware-native); 1-way direct-mapped dispatch cache (`< 2%` hit rate -> 4-way 64-set Fibonacci); `Batch=32` driver polling during yield phase (1 poll/yield after `waited >= spin`).
- **Hypercare DMA & serving traps:** **NEVER `O_DIRECT` into `zeMemAllocHost` (`4.05×` slower on Xe DRM: `8.2 → 2.02 GB/s`; use `zeDriverImportExternalPointer`)**; `L0Runtime::h2d()` hits CCS (`active_cl_`) instead of BCS0/BCS1 & `alloc_imported_host()` prefaults single-threaded (`4–8` vs `40–80 GB/s`); never hardcode `12.0 GiB/s` PCIe H2D (use live EMA); `exl3_exact16` `C>8` speculation cliff; `kBlockTokens=1024` tail waste vs 64-tok logical pages inside 1:1 `offset==0` `2 MiB` VMEM chunks.
- **Unpack / registers:** SLM LUTs for low-bit codes (`236–441 GB/s`, bank conflicts); `ushort2` packing vs `b0 | (b1 << 16)` (`2–9%` slower); +1 live reg across `EXL3_I8_STEP_K64` (`2.8 KiB` spill); SLM transpose of 16-row Q4 (`+57%` verify).
- **Prefetch:** pipelined conditional prefetch in `mg_q4_xmx_m16_i8_*` (GPU hang `0x70000001`); Split-KV key-row prefetch (`-10%`); `32r16x2c` prefetch on `lm_head_bf16_xmx_f32` (`-2%` to `-5%`, already `97.2%` pin BW) and `gemma4_ple_project_xmx_bf16` (`-9%` to `-12%`).
- **GRF / tiling:** blanket 128-GRF; `Local=256` L2-strip DPAS (`-4.5%` FP16, `-16.3%` INT8 row vs `Local=512`); L2-Strip at `M <= 16`; `WY_SUB=512` on 1 GPU; tile-order MoE Hadamard; strip-mined MoE `down_proj + reduce`.
- **Numerics (BANNED):** **uncalibrated `W4A4` (`int4` prefill activations)** (`Qwen3.8-27B` real-logit vs FP16: `g256` `KL=7.98e-2, PPL +6.76%`, `row` `KL=1.29, PPL +230.6%, SQNR 2.66 dB` vs lossless `INT8` `KL=1.84e-3, PPL +0.33%, SQNR 21.8 dB`). Also: single-BF16 DPAS WY vs `M=1` (`50.5–60.6%` mismatch); SLM-tree->subgroup exact reduce (`11.9 -> 66.5 us`); unclamped 24-bit Gumbel uniform (clamp `0x1.fffffep-1f`).
- **Multi-GPU:** BF16 VNNI HC weights / `hc_m_sub=512` at `--tp 2`; `5 ms` P2P spin cap at `--ep 2`; PP micro-chunking on NVMe MoE; expecting `>6K tok/s` TP=2 prefill on dual-x8 Gen4 P2P (`~9 GB/s` bidir, `~315 ms` floor on 52L Muse 4K -> use wave-pipelined `--pp 2`).

## 7. Hunting `100×–1000×` host waits

1. **Static grep (`src/`):** `grep -rnE "sleep_for|usleep|nanosleep|sched_yield|this_thread::yield|wait_for|->sync\(|\.sync\(|zeEventHostSynchronize|zeCommandQueueSynchronize|zeFenceHostSynchronize" src/` inside per-token/layer/chunk/batch loops.
2. **Attribute:** run `XE_SERVE_TS_PROFILE=1` (`[TS-RUNTIME]`: `syncs`, `implicit_drains`, `arg_hit%`, `fast_hit%`, `h2d_B`/`d2h_B`) and `XE_SERVE_HOST_PROFILE=1` (cross-check with `TS_PROFILE` OFF because it disables graph replay). Gap `> 5%`, `implicit_drains > 0`, or high `d2h_B` = host/wait bound.
3. **Classify:** *Decode-critical:* `sleep_for(1ms)` polling (`549×` slower than CV `Notifier`), bare futex/yield barriers (`154×` vs adaptive Dekker `src/spin_wait.hpp`), unbatched `clock_gettime` (`32×`), router `d2h()+sync()`, `20 ms` yield storms (cap `<= 2 ms`), full-vocab D2H (use `GpuZeroWaitSamplerDevice`), un-cached dispatch, serialized queue drains (`zeFence` ring). *Prefill/TTFT-critical:* per-chunk `rt->sync()`, `5 ms` batch rendezvous timers (`-> 500 µs`, `10×`), cold peer DMA page tables (`warmup_peer_copy()`), blocking `pread` vs `io_uring` `PRE_COLD` + `DeviceOnly` `BCS1`/`CCS` ping-pong.
4. **Fix:** CV `Notifier`, adaptive Dekker, in-graph sampling/masking, `DeviceOnly` event chains; verify with TSan + ASan + AB/BA (`ndiff = 0`).

Report the regime, MBU or TOPS, AB/BA with spread, `ndiff`, spill on both SKUs and what was not tested. Then pass `xe-serve-contracts` §8.
