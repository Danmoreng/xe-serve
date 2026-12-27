---
name: xe-serve-xe2-xmx-playbooks
description: Use when diagnosing slow prefill/decode or choosing an Xe2/XMX optimization in xe-serve — covering 4 roofline regimes, launch-size MBU expectations, subgroup-unpack/prefetch/wave laws, MXFP4 and EXL3 decode, DPAS break-evens, and verified dead ends.
---

# Xe2/XMX performance playbook

> **Jump:** §1 Regimes · §2 Silicon constants · §3 Decode laws · §4 Prefill laws · §5 Shipped primitives · §6 Dead ends · §7 Host wait-hunter

Applies to Battlemage (`bmg_g21`: B570/B580/B50/B60; `bmg_g31`: Pro B65/B70). Build, spill gate and AB/BA workflow: `xe-serve-kernel-pr`. TP/PP/replay: `xe-serve-multi-gpu-and-graphs`.

Kernel numbers below are native `1x Arc Pro B70` unless a line says otherwise. A kernel gain is a **hypothesis** for another shape or SKU: re-measure it there.

## 1. Four regimes (classify before editing)

| Regime | Workload | Ceiling (`B70 / B60 / B580 / B570 / B50`) | First lever |
|---|---|---|---|
| **1. Weight/KV-read decode** | `M = 1..16` | `608 / 456 / 456 / 380 / 224 GB/s` pin; about `590` of `608` is readable on B70 | Fewer bytes; then §3 for launches below about `20 MB` |
| **2. XMX prefill** | `M >= 64`, resident | B70: `183.5 TF` BF16 · `367 TOPS` INT8 · `734 TOPS` INT4 | 256-GRF `Local=512` (`8×4` SGs) DPAS, 2D block reads, L2-Strip, grouped MoE |
| **3. Offload-bound MoE** | weights `> VRAM` | PCIe and NVMe of the host | Tiering and async I/O (`xe-serve-quantization-and-moe-offload`). Kernel gains usually vanish end to end |
| **4. Host / launch-bound** | small models, eager loops | host syncs, about `2 us` saved per launch removed at `M = 1` | Graph replay, `KernelDispatchCache`, launch fusion |

Attribute with `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>` (`src/ts_mbu.hpp`), then time end to end with it OFF. Regime 3 or 4 means the kernel is the wrong place to work.

## 2. Silicon constants

| Fact | Value |
|---|---|
| Xe-core | `8` XVEs. B70 has `32` Xe-cores, B60/B580 `20` |
| Hardware threads | **`64` per Xe-core at 128-GRF, `32` at 256-GRF** (B70 total: `2,048` / `1,024`) |
| Work-group limit at SIMD16 | `1,024` work-items at 128-GRF, **`512` at 256-GRF**. `ocloc` compiles a larger 256-GRF group with `0 B` spill, then `zeKernelCreate` fails with `0x78000013` |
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
5. **`KroQ` (`KRQ1`/`KRZ1`, legacy `XEV4`/`XEZ4` compat) `0x3600` zero-SLM decode & fused projections (`kernels/xefitq_v4_decode.cl`, pure 128-GRF; `ocloc` `0 B` spill verified, all 12 engines wired, live Xe2 E2E silicon pending):** decode `mul1` + Horner `cubic_warp(0.02)` in registers (`1.0 dp4a/w + 3.0 mad:hf/w ≈ 2.50` INT32-eq ops/w — `1.89×` ALU headroom at `2 bpw` on B70, `1.35×` on B580). Share adjacent big-endian trellis words across `SIMD16` lanes with `sub_group_shuffle_up(w, 1u)` + `sub_group_broadcast(w, 15u)` (never lane-varying `sub_group_shuffle(w, (lane-1)&15)`, which triggers IGC `a0` indirect addressing). Keep dual-K-slice accumulators (`acc0`, `acc1`) separate; fuse `pair_dec_gateup_silu` (`757` insns, `a0=0`) and `triple_dec_qkv` (`1,056` insns, `a0=0`) with a linear `512 B` `slm_x[256]` input tile (**not** a LUT), cutting per-layer launches `7 → 4`. Use separate `slm_red[8]` and `slm_amax[8]` arrays in `xefitq_v4_rmsnorm_had16_fuse` to avoid SLM WAR races without extra barriers. `M=2..16` speculative verify (`xefitq_v4_xmx_m16_i8_verify[_k2]`) feeds `0x3600` `int8x4` directly into `intel_sub_group_i8_i8_matrix_mad_k32` (`0 B` SLM, `0` barriers, `0` `a0`).

Bit-exact rewrites keep the FP32 reduction order. Hoisting an activation sum out of a K-slice, or merging accumulators, changes it.

**QAT W4A8 dense (Muse Glimmer, `gs = 256`)** uses three exact paths that share the `int32` group dot: `M = 1` two-row GEMV, `M = 2..16` `mg_q4_xmx_m16_i8_*` (weights unpacked in registers, no SLM or barriers), `M > 16` L2-Strip `mg_dp_gemm_i8`. Store linear scales as `[G, N]`, `embed_tokens` scales as `[V, G]`.

## 4. Prefill laws

- **`Local=512` (`8×4` SGs = `32M×32N/SG`, 64 acc GRFs) beats `Local=256` (`4×4` SGs = `64M×32N/SG`, 128 acc GRFs)** across every L2-strip DPAS precision on B70 because 8 M-subgroups share each L1 B-tile and cut register pressure in half (`+4.5%` FP16, `+16.3%` INT8 row).
- **Highest-Quality Default-Only Rule for Prefill:** Always pursue **highest quality AND highest speed out of the box**. Lossless `INT8` (`s8×s8`, `367 TOPS` on B70, `Qwen3.8-27B` real-logit audit vs FP16: `KL = 1.84e-3`, `PPL +0.33%`, `SQNR 21.8 dB`, `top1 = 98.4%`, `32/32` greedy exact) and BF16 are the ONLY valid default/headline precision tiers. **NEVER** drop activations to `W4A4` (`int4`) on BF16/W4A8/EXL3 checkpoints or hide speed claims behind opt-in flags (see §6: `W4A4 g256/g512/row` degrade real-logit PPL by `+3.9%` to `+230.6%` and are strictly banned).
- **Zero-Repack `367 TOPS` `s8 × s8` for BF16 & Native INT8 Models** (`qwen4_bf16_actq_i8_row`, `qwen4_bf16_w_strip_to_i8`, `qwen4_i8_gemm_s8s8_32x32`): `intel_sub_group_2d_block_read_transpose_32b_16r8x1c` reads row-major `[n_cnt, K]` `char` weights (`x = k0 >> 2`, `pitch = K`) straight into the VNNI B-operand for `intel_sub_group_i8_i8_matrix_mad_k32` — zero VNNI repack, zero SLM, zero permanent weight VRAM (`0 B` extra VRAM when `auto`/`bf16`). Measured `+19.04%` E2E on `LFM3-1.7B` 4K (`20,865 -> 24,837 tok/s`, `ndiff = 0` on `bf16`).
- **`KroQ` (`KRQ1`/`KRZ1`, legacy `XEV4`/`XEZ4` compat) `367 TOPS` `s8 × s8` prefill (`kernels/xefitq_v4_prefill.cl`, 256-GRF; `ocloc` `0 B` spill verified, all 12 engines wired, live Xe2 E2E silicon pending):** (1) `0x3600` zero-SLM strip (`xefitq_v4_strip_s8_zeroslm_{k2,k3,k4,generic,b18_k4}`) emits row-major `[n_cnt, K]` `char` weights with `0 B` SLM, `0` barriers, `6–7` sends (`-73%` vs `256 B` SLM LUT), `+2.325 dB` SQNR (`40.716 dB`), consumed directly by `intel_sub_group_2d_block_read_transpose_32b_16r8x1c`; (2) `0x4B400000` `A8` magic-bias (`x * inv_sx + 12582912.0f`, `1.5 × 2²³`, even, strictly inside `[2²³, 2²⁴)` — never `0x4B000000`) cuts `a8_row_quant` `313 → 199` insns (`-36.4%`) and `kv_pack_k8v4` `357 → 241` (`-32.5%`); (3) **crossover dispatch (`bmg_g31`):** `M <= 32` → `xefitq_v4_direct_reg_s8s8_m32_k4` (`128-GRF`, `0 B` L2-strip, constant-distance `xor 3/6/12` butterfly for `a0=0`, `1.10–1.15×` modeled), `M > 32` → `L2-Strip` + `xefitq_v4_gemm_s8s8_32x32_h128_epilogue` (`Local=512` `8×4` SGs, `51`-insn hot K-loop with `16 × dpas.8x8`, `31.4%` DPAS density; uniform branch skips epilogue SLM/barriers when `apply_out_h128 == 0`). *Honesty note:* on `GLM-5.3` MoE at 4K (`288E`, mean `M_e ≈ 114`), strip ALU cost limits isolated gain vs `EXL3-FP16` (`~1.08×` roofline) until multi-prompt batching raises `M_e >= 256`.
- **Multi-row FP8 XMX** (`glm5_fp8w128_xmx_bf16`, `dsv41_fp8_xmx_gemm`) reaches `18.6-20.9 TF` at `M >= 17`, about 11% of the BF16 peak: exact, but far from the DPAS roof.
- **Read tiles with 2D block reads** inside the iteration that consumes them. A tile carried across iterations is copied.
- **Bounds:** map `chunk <= 0` to `kMaxPrefill` before clamping; fail closed unless `M * K` fits the scratch buffer, `v_head` projections included; run `lm_head` on the last row only.

## 5. Shipped primitives to reuse

| Primitive | Where | Rollback |
|---|---|---|
| Cooperative SLM attention, 128-GRF | `attn_gqa_slm_{bf16,i8}_d*`, `mg_gqa_splitkv_*` | `XE_NO_SLM_ATTN=1` |
| Single-launch ViT XMX attention | `vis_sdpa_xmx_bf16` (`20,736 -> 27` launches per image) | `XE_VISION_LEGACY_ATTN=1` |
| Row-invariant `M = 1..16` MLA XMX | `glm5_mla_*_xmx_bf16` | `XE_GLM5_MLA_XMX=0` |
| Paired EXL3 projections | `exl3_pair_dec_*` (one launch for two matrices) | `XE_EXL3_NO_PAIR_B8=1` (`b8`) |
| 32-row multi-slot `lm_head`, 64-group router | `qwen4_ms_lm_head_row_w8a16`, `qwen4_router_gemv_topk8_m1` | — |
| GPU grammar mask and sparse penalties (double-buffered, graph-recordable) | `xe2_logit_bitmask_f32`, `xe2_logit_sparse_penalties_f32`, `GpuLogitFilterDevice::prepare_upload_slot`/`launch_slot` | — |
| Zero-wait in-graph GPU sampler (`64 B/row` readback) | `xe2_sample_mass_rows_s1/s2`, `xe2_sample_gumbel_argmax_s1/s2`, `xe2_sample_top64_draw`, `GpuZeroWaitSamplerDevice` | `XE_GPU_SAMPLE_DRAW=0` |
| Device-only GPU event rings & staging rings | `L0Runtime::create_event_pool(n, EventScope::DeviceOnly)`, `ccs_reset_event`/`bcs_reset_event`, `xe_core/event_ring.hpp`, `xe_core/host_staging_ring.hpp` | `XE_L0_HOST_VISIBLE_EVENTS=1` |
| Unified multi-copy BCS0/BCS1 router (multi-group discovery) & uncached host writes | `L0Runtime::copy_bcs_routed`, `select_bcs_lane`, `alloc_host_uncached`, `warmup_peer_copy` | `XE_L0_SINGLE_BCS=1` |
| Fence-ring async/batched replay & 4-way 64-set dispatch cache | `L0Runtime::submit_recorded_batch`, `submit_recorded_async`, `wait_submission`, `fast_dispatch_` | `XE_L0_NO_FENCE_SYNC=1` |
| 2-pass SLM radix+bitonic Top-K + K-way sorted-frontier merge (`5.87×–7.09×` faster, `ndiff=0`, `0 B` spill) & single-band `M <= 16` `lm_head` | `topk_f32_stage1`/`topk_f32_stage2`, `lm_head_bf16_xmx_f32` | — |
| Sub-tile `S=4` CCS/BCS TP=2 P2P AllReduce overlap + bit-exact fused INT8 unpack-add+sandwich-norm (`+12.5%` default lossless `ndiff=0` on Muse `2× B70 TP=2` 4K: `3,925 -> 4,416 tok/s`) | `exl3_dp_launch_part_sliced`, `mg_tp2_ar_unpack_add_i8_post_pre_norm_bf16`, `mg_post_norm_add_pre_norm_bf16` | `XE_MUSE_TP_OVERLAP=0`, `XE_MUSE_TP2_FUSED_UNPACK_NORM=0`, `XE_Q3_RS_OVERLAP=0` |
| Zero-repack `367 TOPS` `s8 × s8` BF16 L2-strip & native INT8 prefill (`Local=512`, `transpose_32b_16r8x1c`) | `qwen4_bf16_actq_i8_row`, `qwen4_bf16_w_strip_to_i8`, `qwen4_i8_gemm_s8s8_32x32` | `--prefill-precision bf16` (`auto` default) |
| `KroQ` (`KRQ1`/`KRZ1`, legacy `XEV4`/`XEZ4`) `0x3600` zero-SLM decode + `367T` `s8×s8` prefill *(all 12 engines wired; `ocloc` `0 B` spill verified)* | `kernels/xefitq_v4_decode.cl`, `kernels/xefitq_v4_prefill.cl` | `XE_KROQ_PREFILL_FP16=1`, `XE_KROQ_NO_FUSE=1`, `XE_KROQ_NO_VERIFY_XMX=1` (legacy `XE_XEFITQ_*` aliases kept) |

## 6. Verified dead ends

Each entry names the setup that failed. A different shape can justify one new measurement.

- **Memory / driver:** GPU reads of cold experts straight from host USM (`-31%`); one `> 4 GiB` `alloc_imported_host()` (`DEVICE_LOST`); `zeVirtualMemMap` at a non-zero offset into one physical allocation (driver `SIGSEGV` on unmap); reusing a pinned token buffer across prefill chunks without a sync; marking pure GPU-to-GPU (CCS↔BCS) events `ZE_EVENT_POOL_FLAG_HOST_VISIBLE` or calling `zeEventHostReset` in hot loops (unnecessary host-coherence traffic — use `EventScope::DeviceOnly` + GPU-side `zeCommandListAppendEventReset`); mixing un-synced deferred graph replays (`submit_recorded`) with immediate-list appends (triggers silent `drain_before_imm_append()` stalls); expecting a second physical copy-only engine on `bmg_g31` / Arc Pro B70 (live `zeDeviceGetCommandQueueGroupProperties` exposes only 2 groups: `ord=0 COMPUTE|COPY|COOP numQueues=1` and `ord=1 COPY numQueues=1`, so `dual=0` is hardware-native on `bmg_g31` — still enumerate all copy-only groups so multi-BCS Intel GPUs unlock `BCS0+BCS1` automatically); 1-way direct-mapped dispatch cache (colliding alternating kernel pairs drop hit rate to `< 2%` — use 4-way 64-set Fibonacci hashing); polling `Batch=32` driver queries per yield once `spin_then_block_batched_status` enters its yield phase (poll once per yield after `waited >= spin`).
- **Unpack / registers:** SLM lookup tables for low-bit codes (`236-441 GB/s`, bank conflicts); staging `56–128 B` `KroQ` `1/8`-bpw tiles through SLM with `2× sub_group_barrier()` per tile + unfused per-layer `H_128` global `DotScratch` roundtrips (measured `69.5 GB/s` = `11.4%` MBU on B70 `mlp_gate_up` with `6` launches/layer — keep `16×16` register-only decode with `16×` activation reuse and fuse `gate+up`/`qkv`/`H_128` across all `1/8`-bpw rungs); `ushort2` packing of the EXL3 FP16 pair instead of `b0 | (b1 << 16)` (`2-9%` slower on experts); one more live register across `EXL3_I8_STEP_K64` (`2.8 KiB` spill); SLM transpose of 16-row Q4 weights (`+57%` verify time); dynamic `sub_group_shuffle` / `intel_sub_group_shuffle` with lane-varying index (`a0` indirect GRF bloat).
- **Prefetch:** software-pipelined conditional prefetch in `mg_q4_xmx_m16_i8_*` (GPU hang, `0x70000001`); key-row prefetch in Split-KV attention (`-10%`); 3-step `intel_sub_group_2d_block_prefetch_16b_32r16x2c` on `lm_head_bf16_xmx_f32` (`-2%` to `-5%` at `M=1..32`, already `97.2%` B70 pin BW without prefetch) and `gemma4_ple_project_xmx_bf16` (`-9%` to `-12%` at `M=1..4`).
- **GRF / tiling:** 128-GRF for every kernel without a per-kernel profile; `Local=256` (`4×4` SGs = `64M×32N/SG`, 128 acc GRFs) for L2-strip DPAS GEMMs (`-4.5%` FP16, `-16.3%` INT8 row vs `Local=512` `8×4` SGs on B70); L2-Strip at `M <= 16` (`3,608` launches per step on Muse); `WY_SUB=512` on one GPU; tile-order MoE Hadamard; strip-mined MoE `down_proj + reduce`.
- **Numerics (BANNED QUALITY-DEGRADING PATHS):** **uncalibrated `W4A4` (`int4` prefill activations) on BF16/W4A8/EXL3 checkpoints — STRICTLY BANNED for defaults, benchmarks, and breakthrough claims** (`Qwen3.8-27B` `1,022`-token real-logit audit vs FP16: `g64` `KL=6.13e-2, PPL +2.74%, 11.4 dB`; `g256` `KL=7.98e-2, PPL +6.76%, top1=88.5%, 10.7 dB`; `g512` `KL=7.92e-2, PPL +3.90%, top1=88.1%, 10.5 dB`; `row` `KL=1.29, PPL +230.6%, top1=59.5%, SQNR 2.66 dB` — complete collapse; caused false refusals on Muse; compare against lossless `INT8` `KL=1.84e-3, PPL +0.33%, top1=98.4%, SQNR 21.8 dB`). Also: `0x4B000000` (`1.0 × 2²³`) FP32 magic-bias (crosses binade at `q = -1`, ULP halves to `0.5` — use `0x4B400000`); `int4_g128` `DFlash-2` `candidate_selector` (`82.71%` top-16 recall vs `99.02%` `int8_g128`); cross-expert shared mean/low-rank delta coding on `GLM-5.3` (`cos <= 0.0029`, use router-weighted DP-MCKP); verify-only BF16 WY GDN (not exact); SLM-tree to subgroup exact reduction (`11.9 -> 66.5 us`); unclamped 24-bit uniform `(k + 0.5f) * 2^-24` in Coupled Gumbel-Max (`k = 2^24 - 1` rounds to `1.0f` -> `+inf` spurious win on ~1.5% of 248K-vocab steps; clamp to `0x1.fffffep-1f`).
- **Multi-GPU:** BF16 VNNI hyper-connection weights and `hc_m_sub=512` at `--tp 2`; a `5 ms` P2P spin cap at `--ep 2`; PP micro-chunking on NVMe-backed MoE; expecting `>6K tok/s` lossless TP=2 prefill on dual-x8 Gen4 root-port P2P (`~9 GB/s` bidirectional): 52L Muse 4K TP=2 transfers `2.84 GB` (`~315 ms` hard PCIe floor even with `S=4` overlap) — use wave-pipelined `--pp 2` (`52×` less PCIe) with default lossless `INT8` when prefill throughput beats decode latency.

## 7. Hunting `100×–1000×` host waits & decode vs prefill impact

Before assuming a model is GPU-bound, run this **4-step wait-hunter pass** on every new or slow engine (`#363` found `549×` & `154×` waits hiding in plain sight):
1. **Static grep scan (`src/`):** `grep -rnE "sleep_for|usleep|nanosleep|sched_yield|this_thread::yield|wait_for|->sync\(|\.sync\(|zeEventHostSynchronize|zeCommandQueueSynchronize|zeFenceHostSynchronize" src/` — flag every hit inside a per-token, per-layer, per-chunk, or multi-GPU/batch loop.
2. **Attribute wall vs GPU time & runtime counters:** run `XE_SERVE_TS_PROFILE=1` (check `[TS-RUNTIME]` for `syncs`, `implicit_drains`, `arg_hit%`, `fast_hit%`, `h2d_B`/`d2h_B`) and `XE_SERVE_HOST_PROFILE=1` (check `sync(ccs/q/b0/b1/ev)`, `spin%`, `block`, `drain`). Remember `XE_SERVE_TS_PROFILE=1` disables graph replay on engines like Qwen4, so always cross-check `[HOST-PROFILE]` with `TS_PROFILE` OFF to see true production `sync(ccs/q)`. Compare `sum(GPU kernel time)` vs wall time: any gap `> 5%`, `implicit_drains > 0`, or high `d2h_B` per step is host dispatch, sync/sleep polling, full-vocab `d2h()+sync()`, or un-overlapped DMA/NVMe wait.
3. **Classify impact (Decode vs Prefill):**
   - **Decode-critical (`10–100×` per-token/per-layer sensitivity):** fixed `sleep_for(1ms)` polling (`1,060 → 1.9 µs` via CV `Notifier`, **`549×`**), bare futex/unbounded yield multi-GPU barriers (`3,965 → 25.7 ns` via 3-phase adaptive Dekker in `src/spin_wait.hpp`, **`154×`**), unbatched `clock_gettime` in `L0Runtime::host_wait` (**`32×`** fewer syscalls with `Batch=32`, 1 poll/yield in yield phase), per-layer router `d2h()+sync()`, `20 ms` yield storms (cap `<= 2 ms`), per-step full-vocab logits D2H (`~1 MB/step` → `64 B/row` via `GpuZeroWaitSamplerDevice`), un-cached or 1-way direct-mapped dispatch lookups (4-way 64-set Fibonacci-hashed `fast_dispatch_` in `L0Runtime::launch`), and serialized `zeCommandQueueSynchronize` drains (8-slot `zeFence` ring + `submit_recorded_batch`).
   - **Prefill / Multi-turn TTFT-critical:** per-chunk `rt->sync()` between prefill chunks, synchronous `Q4PrefixUpload` / snapshot capture sleeps, fixed multi-ms batch rendezvous timers (`5,000 → 500 µs`, **`10×`**), first-use peer DMA page-table warmup (call `warmup_peer_copy()` at idle init), and per-stripe blocking `pread`/`rt->sync()` instead of async `io_uring` `PRE_COLD` + `DeviceOnly` event-chained `BCS1`/`CCS` ping-pong (full-duplex H2D on `Bcs0` vs D2H on `Bcs1` via multi-group `copy_bcs_routed`).
4. **Fix rule:** replace polling sleeps with CV `Notifier`, replace bare barriers with adaptive Dekker, move per-step sampling/masking into recorded command lists (`GpuZeroWaitSamplerDevice` + double-buffered `GpuLogitFilterDevice`), use `EventScope::DeviceOnly` + GPU-side event resets for device chains, and verify with TSan + ASan + live AB/BA (`ndiff = 0`).

Report the regime, MBU or TOPS, AB/BA with spread, `ndiff`, spill on both SKUs and what was not tested. Then pass `xe-serve-contracts` §8.
