---
name: xe-serve-multi-gpu-and-graphs
description: Use when touching --devices, --tp 2, heterogeneous --pp auto, --ep 2, P2P/Host-USM collectives, multi-slot batching, or Level-Zero recorded command-list graph replay and cache keys.
---

# xe-serve multi-GPU and graphs

> **Jump:** §1 Topology modes (`1× → N×`) · §2 Homogeneous `--tp 2` · §3 Heterogeneous `--pp auto` & `--ep 2` · §4 Recorded graph replay & multi-slot

Every multi-GPU collective and recorded graph must preserve `ndiff = 0` greedy parity across both direct P2P and non-P2P Host-USM relay (`XE_TP_NO_P2P=1` / `XE_PP_NO_P2P=1`).

## 1. Universal `1× → N×` topology modes (`--devices <csv|all|auto>`)

`src/device_topology.hpp` selects physical Level-Zero ordinals, discovers highest-VRAM P2P homogeneous cliques for `--tp` (`auto`), and rejects `> 15%` VRAM mismatch fail-closed. Never hardcode a 2-GPU cap.

| Mode | Supported engines (`v0.17.0`+) | Primary files | When it wins |
|---|---|---|---|
| **Homogeneous `--tp 2`** | Muse Glimmer 1.5 (`30B`), Qwen4 (`qwen4_moe`, `qwen4_exp` / `180B`), Qwen3.5/3.8 Hybrid, NemoChonk | `src/qwen4_tp_*.hpp`, `src/qwen4_mlp_geometry.hpp` | Matched fast GPUs (`2× B580/B60/B70`) holding model resident (`2×` GDDR6 BW). |
| **Heterogeneous `--pp auto`** (`2..8+` GPUs) | Muse Glimmer 1.5, Qwen4 MoE, DeepSeek-V4.1, GLM-5.3, NemoChonk | `src/qwen4_pp_split.hpp`, `src/hardware_policy.hpp` | Mixed VRAM or narrow PCIe4 `x4` slots (`2× B70 + 1× B580 = 76 GB`): transfers only **`~8–16 KiB/tok`** per stage boundary! |
| **Pure `--ep 2`** | DeepSeek-V4.1, GLM-5.3, NemoChonk | `src/dsv41_ep.hpp` | Disjoint `e % 2 == rank` routed experts; eliminates PP bubble on `16K–32K` prefill (excludes `--pp > 1`). |
| **Dual-server split fleet** | Any model pair | `src/hardware_doctor.hpp` | Independent servers (`--devices 0,1` + `--devices 2`) serving flagship + fast coding model with zero cross-GPU stall. |

## 2. Homogeneous `--tp 2` invariants

- **Transport, slab parity & prefill INT8 (`#439`):** direct P2P VRAM when all peers pass `zeDeviceCanAccessPeer`, else zero-sync Host-USM write-combining relay. Any stride or padding change to double-buffered all-reduce epoch slots (`tp_epoch_bytes` vs `tp_slot_bytes`) must keep **both** P2P device slabs (`recv_slab`/`tp_recv_dev[1]`/`tp_peer_recv[1]`) AND non-P2P host slabs (`host_slab`/`tp_host_buf[1]`/`tp_peer_host[1]`) identically sized and offset (INT8 packs are `1 B/elem + 4 B/row` scale, ~half BF16). `--tp-collective-dtype int8` (`1.94×` fewer wire bytes) is strictly gated to **`M > 32` prefill**; `M <= 32` decode/verify stays exact BF16. Fused `qwen4_moe_reduce_add_shared_inv_w_rs_i8_bf16` must live in `-cl-fp32-correctly-rounded-divide-sqrt` (`qwen4_ops.cl`, `XE_NO_TP_RS_FUSE=1` rollback).
- **Per-rank TP2 snapshot isolation (`#441`):** `capture_slot_prefix_snapshot` / `restore_slot_prefix_snapshot` under `--tp 2` must store and restore each rank's own sharded KV heads — never discard rank 1's capture or restore rank 0's snapshot onto rank 1.
- **2-phase recording & overlap:** record **all** ranks before submitting any rank; compute `nk.qsa0` from `next_end1` before swapping `active_stage_bank_` when `!use_full_overlap`; use `std::jthread` + RAII `StateGuard` (`XE_NO_BCS_REPLAY=1`, `XE_NO_TP_GATHER_OVERLAP=1`, `XE_NO_TP_PRERECORD=1`).
- **TP2 MTP (`#159`) & default-ON batched DFlash-2/Glimpse swarm (`#114`):** MTP-capable checkpoints run identical all-reduce prefill schedules regardless of `--mtp-k` (`ndiff = 0`; `XE_EXL3_DENSE_I8=0` restores 1-GPU ↔ TP2 long-run token identity). Resident `--tp 2 --dflash` swarm (`2..16` slots, shared-weight per-slot drafters) is **ON by default** (`XE_NO_TP2_SWARM=1` rollback) with no unconditional `1 GiB` `--no-vision` prefill charge; optional `XE_DFLASH_TP=1` shards drafter weights (`B=16` fails closed on 8-row AR). Symmetric `1:1` `--tp-ratio` only (asymmetric fails closed).

## 3. Heterogeneous `--pp auto` & `--ep 2` safety

- **VRAM × Bandwidth × Endpoint stage weighting (`src/qwen4_pp_split.hpp`):** reserves `3 GiB`/stage (`kPPStageReserveBytes`) + `1 GiB` slot headroom, anchors heavy endpoints (`embed_tokens`, `lm_head`, MTP/DSpark) on the strongest `32 GB / 608 GB/s` cards, and assigns narrower/smaller cards proportional interior slices.
- **Direct P2P `M >= 1` hand-off & wave prefill:** adjacent pairs `s -> s+1` use GPU-Direct P2P (`ccs_barrier_signal` / `ccs_wait`, `event_host_reset()` before signal; pinned-host fallback across root complexes) across GLM-5.3 (`XE_GLM5_PP_HOST_BOUNCE=1` rollback), DeepSeek-V4.1 (`140 -> 24 µs`), and NemoChonk, carrying full HC/wide-residual streams. Prefill runs `2*(S-1)` double-buffered waves on `S` persistent threads; gate micro-chunking `C = 4/8` on `!nvme_expert_offloading()` (`C = 1/2` on NVMe).
- **`--ep 2` cold-stall safety:** widen GPU P2P spin cap (`0x3FFFFFFFu`) + host-barrier ranks immediately before P2P AllReduce; check zero-copy `d_tp_err_` after sync.

## 4. Level-Zero command-list replay, in-graph top-K & multi-slot

- **Fixed pointers & cache keys:** recorded lists freeze pointers/scalars; dynamic state lives in device/staging buffers. `Q4StepGraphKey` (`src/qwen4_step_graph.hpp`) keys on `(M, slot, depth_bucket, flags, q4_qsa_replay_shape, gdn_state_dtype, stage_bank)`; index per-slot graphs by `[slot]`. Keep `Qwen4DFlash2::use_graph_` decoupled from target `use_graph_replay_`.
- **Single-sync in-graph sampled top-K replay (`v0.17.0`):** `M == 1` recorded graphs include `topk_s1/s2` (+ `mass_s1/s2`) and compact `512 B` pinned D2H across Qwen4, Llama, Gemma-4, and Inkling-2 (`2 → 1` syncs/tok, zero full-vocab D2H).
- **Eviction, bypasses & multi-slot XMX:** retire in-flight submissions before destroying evicted lists; clean up partial recordings on throw; bypass replay on `ts_enabled_`, image MRoPE, host MoE routing, or `imm_dirty_` (sync first). `qwen4_ms_attn_gqa_xmx_d256_s1` stays in `256-GRF` (`xe2_ops`) with `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE` (`MultiSlotGraphKey` encodes `M`, flags, all slot IDs, and all depth buckets). Bound all `spin_wait.hpp` loops (`pause -> yield -> block`).

**CPU tests:** `test_device_topology_multigpu_cpu`, `test_qwen4_pp_split_cpu`, `test_dsv41_pp_plan`, `test_qwen4_tp_ctor`, `test_non_p2p_tp_host`, `test_qwen4_tp_int8_ratio_cpu`, `test_qwen4_multi_slot_graph_cache`, `test_qwen4_multislot_exactness_cpu`, plus **`xe-serve-contracts §8`**.
