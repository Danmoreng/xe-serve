---
name: xe-serve-architecture
description: Orient in src/ and kernels/, map all 12 model engines, or find which subsystem owns a change. Load first when navigating the codebase or routing to a deep xe-serve skill.
---

# xe-serve architecture

> **Jump:** §1 Runtime shell · §2 All 12 engine families · §3 Core invariants & dead ends · §4 Skill router

## 1. Runtime shell

| File(s) | Ownership |
|---|---|
| `src/l0_runtime.*`, `src/kernel_spill_gate.hpp`, `src/ts_mbu.hpp` | Level-Zero device/context/queues, immediate & recorded command lists, `KernelDispatchCache` (`L0Runtime::launch()`, cleared on `free_*()`), full-duplex `BCS0` + `BCS1` (`copy_cl2_`), AOT loading + `spillMemSize == 0` gate, `[TS-MBU]` timestamps, 1:1 `offset == 0` `2 MiB` (`4/8 MiB` low-VMA) VMEM pool (`VmemRange`). |
| `src/xe_core/` (`5` headers), `src/host_pin_budget.hpp` | Engine-agnostic `command_pipeline`, `draft_pipeline` (sole vtable `IDraftPipeline`), `manifest_v2`, `step_graph_cache`, `vmem_pool` (zero `*_model.hpp` includes), plus process-wide `HostPinBudget`. |
| `src/device_topology.hpp`, `src/hardware_policy.hpp`, `src/hardware_doctor.hpp` | `--devices <csv\|all\|auto>` clique/ordinal selection, `xe-serve doctor --model <dir>` (GPU × RAM × CPU × NVMe × ZFS `recordsize`, kernel stems, opt-in `--moe-cpu-cold` decision). |
| `src/main.cpp`, `src/dense_batch_scheduler.hpp`, `src/pd_http_bridge.hpp` | CLI dispatch, fail-closed `model_type` detection, `--tp`/`--pp`/`--ep` validation, `Qwen4BatchScheduler`, `DenseBatchScheduler v2` (`Llama`/`Qwen3 C=2..32` w/ live prefix, `Inkling-2 C=2..16`), live `P4DX v1` PD bridge, speculative loops. |
| `src/http_server.*`, `src/http_worker_pool.hpp`, `src/anthropic_api.hpp`, `src/responses_api.hpp`, `src/proto_common.hpp`, `src/gpu_sampler_filter.hpp`, `src/tool_loop_guard.hpp` | Zero-Python OpenAI Chat/Completions (`reasoning_tokens` `#357`), Anthropic `/v1/messages` (incremental Qwen XML tool streaming `#253`), OpenAI `/v1/responses`, zero-D2H GPU grammar bitmask + sparse penalties + `logit_bias`, `ToolLoopGuard` (`#167`), `/v1/capabilities` (`v1`), `/v1/models`, `/tokenize`, `/health`, `/metrics` (incl. MoE cache counters `#388`), strict FIFO `GpuRequestGate`, clean `SIGINT`/`SIGTERM` teardown. |
| `src/safetensors.*` | Streaming `H2DStream` (`O_DIRECT` + double-buffered 16 MiB aligned banks); fail-closed declared formats/geometry incl. `detect_xefitq_format()` (**`KroQ`** canonical `KRQ1`/`KRZ1` `wire_ver=1` + legacy `XEV4`/`XEZ4` `wire_ver=4.0/4.1` compat; rejects broken `0x34564558`). |

## 2. All 12 engine families

Engines stay separate where recurrent state, attention cadence, quant layout, and speculative rollback genuinely differ; shared Xe2 primitives (`kernels/xe2_common.h`, `qwen4_exl3*.cl`, `exl3_dense_prefill_l2.cl`, `xe2_ops.cl` SLM FlashDecoding & GPU logit filter, `LineagePrefixCache`, `SpecAdaptiveBackoff`, `KernelDispatchCache`, and **`KroQ`** `kernels/xefitq_v4_{decode,prefill}.cl` + `src/xefitq_v4_{format,loader,dispatch,zipf_lmhead,moe_slab,lora}.hpp` wired across all 12 engines) live once for all families.

| Engine | Primary files | Architecture & shipped capabilities |
|---|---|---|
| **Meta Muse Glimmer 1.5** (`MuseGlimmerEngine` / `MuseGlimmerPipeline`) | `src/muse_glimmer_model.*`, `src/muse_glimmer_config.hpp`, `kernels/muse_glimmer_ops.cl` | `30B` dense hybrid (`13` Global-NoPE + `39` `SWA-2048`), **`KroQ`** (`KRQ1`/`KRZ1` + legacy `XEV4`/`XEZ4`) + native `INT4` QAT `W4A8` (`gs=256`) + EXL3 `mul1` (`XE_EMBED_HOST=1` `-2.50 GiB`) + BF16, 50L GPU Vision + image prefix cache (`#384`), `DFlash-2 K=11..15`, `C=1..16` batching, opt-in `XE_MUSE_KV_ZEROCOPY=1`, `1M` Q4 KV (`4.33 GiB`), 5-tier reasoning (`to=self` off-with-tools `#358`) + ATEM tools, `--tp 2` / `--pp auto`. |
| **Qwen4** (`Qwen4Engine`) | `src/qwen4_model.*`, `src/qwen4_*` | `hc_count=4` + 30 GDN + 10 QSA + 256E MoE + PLE + **`KroQ`** + Vision (`27`-launch ViT, `--vision-residency cpu` `#333`, dynamic WebP) + `--loop` + 13-module/r128 `--lora` + `1207` MTP / DFlash-2 / Glimpse v1 / `qwen4_tree` / SoloSpec + GDDR6 `Q4VramRadixCache` + mixed-bitrate `--moe-kv-lend` (`#380`) + opt-in `XE_KV_ZEROCOPY_PREFIX=1` & `XE_QSA_INDEX=crht2b` + `k8v4` `1M` + `--tp 2` / `--pp auto`. Includes `qwen4_exp` (`Qwen3.8-180B --tp 2`). |
| **Mistral 5 / NemoChonk** (`NemoChonkPipeline`) | `src/nemochonk_model.*`, `src/nemochonk_config.hpp`, `kernels/nemochonk_ops.cl` | `Nano 95B-A7B` & `Flash 422B-A24B`: GDP `H=3` + DSA Sparse MQA (`528 B` FP8 KV, `1M`) + Wide Residual `R=3` + Shortcut Latent MXFP4 MoE (`512E top-10`) + FP8 `1×32 UE8M0` + **`KroQ`** / EXL3 `--pp auto`/`--tp 2` + Adaptive Depth-3 MTP (`#392`) + Tekken v15 + Pixtral XMX & EXL3 Vision + 4-slot multimodal (`#360`) + `C=1..16` batching + `--tp 2` / N-stage `--pp auto` / `--ep 2`. |
| **DeepSeek-V4.1-Flash** (`DeepseekV41Pipeline`) | `src/deepseek_v41_model.*`, `src/deepseek_v41_engram.*`, `kernels/deepseek_v41_ops.cl` | `748B 1017` & `763B 1214`: MLA + sparse indexer, blocked BF16 XMX (`#382`), mHC×4, CED/YOCO, external FP8 Engram, 3-tier **`KroQ`**/EXL3/FP8/MXFP4 MoE + `io_uring` `PRE_COLD`, `M`-invariant DSpark (`#174`), `--pp auto` / `--ep 2`, `LineagePrefixCache`. |
| **GLM-5.3-Flash** (`Glm5NextPipeline`) | `src/glm5_next_engine.*`, `kernels/glm5_next_ops.cl` | `318B`: 34 KDA + 11 absorbed MLA (`M=1..16` XMX `#199`), grouped FP8 MoE XMX (`#379`), Sinkhorn HC, GPU top-64, exclusive 3-tier **`KroQ`** (`0 B` `4 KiB` slab pad) / EXL3 MoE slab + `io_uring` + `XEH1`, Compact Arena, Layer-45 MTP + SoloSpec, P2P `--pp auto` / `--ep 2`, `LineagePrefixCache`. |
| **Qwen3.5 / 3.8 Hybrid** (`Qwen3HybridEngine`) | `src/qwen3_hybrid_model.*`, `src/qwen3_hybrid_layout.hpp` | Hybrid GDN + full-attention **`KroQ`** / XeBit / EXL3 (`27B`), native MTP/DFlash-2 (`#159` TP2 parity), `--tp 2`. |
| **Gemma-4** (`Gemma4Engine`) | `src/gemma4_model.*`, `src/gemma4_mtp.*`, `src/gemma4_dflash.*` | `E2B`/`E4B`/`12B`/`26B-A4B`/`31B`, **`KroQ`** (exact FP16 prefill auto on `12B`) + EXL3 + `XeBit4`, `bf16-shared`/`int8-shared` KV, `gemma4_t2_v1` COW cache, `C=1..16` batching, DFlash + `26B-A4B` Assistant MTP, EXL3 FP16 L2-Strip auto, single-sync top-K replay. |
| **NemotronH / Cascade-3** (`NemotronHEngine`) | `src/nemotron_h_model.*`, `src/nemotron_h_dflash.*`, `src/nemotron_h_prefix_cache.hpp` | `30B-A3B` Mamba-2 + MoE, **`KroQ`** / EXL3 / `xebit4_mixed`, Cascade-3 native XML tool calling, GPU top-64, XMX DFlash (`serve` + CLI), `~46.8 MiB` SSM `LineagePrefixCache` in serial `serve` (with or without DFlash), `[num_slots]` Mamba-2 state and K/V with slot-indexed step kernels for `--max-concurrent 2..16`, fixed FP32 router sum order. |
| **LiquidAI LFM3** (`Lfm3Engine`) | `src/lfm3_model.*`, `src/lfm3_dflash.*`, `kernels/lfm3_ops.cl` | `LFM3-1.7B` conv/sliding/full hybrid + sandwich RMSNorm + per-head sigmoid gates, **`KroQ`** (`KRQ1`/`KRZ1` Zipf `lm_head`) + native BF16 + lossless `DFlash-2` (`#385`, `ndiff = 0`), native tool calling. |
| **Llama / Dense** (`LlamaDenseEngine`) | `src/llama_model.*`, `src/dense_batch_scheduler.hpp` | Llama-3.1/3.3, Qwen2/3, Nanbeige, Mistral **`KroQ`** / XeBit4 / EXL3, `d128` INT8 KV, live-slot cache (`C=1`), `DenseBatchScheduler v2` (`Llama`/`Qwen3 serve C=2..32` w/ idle-slot prefix reuse), single-sync top-K replay. |
| **Tencent Hy4.1-flash** (`Hy41Pipeline` / `Hy41Engine`) | `src/hy41_model.*`, `src/hy41_dfly.*`, `src/hy41_engram.*`, `kernels/hy41_*` | 42L Hybrid MLA (`30` SWA-2048 + `12` DSA-2048) + iHC×4 + `256E top-8` **`KroQ`** / EXL3 2-slab global-LRU (`phase_arena` + zero-sync `bcs_ring_` waves + 4 XMX prefill kernels), zero-VRAM `io_uring` Engram, built-in/sidecar DFly2.1 (`K=8`, `fuse012`, TP2 sharded), `--tp 2` / `--pp auto`. |
| **Inkling-2** (`Inkling2Engine`) | `src/inkling2_model.*`, `src/inkling2_dspark.*`, `src/dense_batch_scheduler.hpp` | **`KroQ`** + native NVFP4/MXFP8 & EXL3, XMX prefill/decode (`#126`), 3-layer DSpark (`C=1`), `DenseBatchScheduler v2` (`serve C=2..16`), single-sync top-K replay. |

## 3. Core invariants & top dead ends

- **AOT pack (`install.sh`):** **`56` modules (`38` required + `18` optional, including `xefitq_v4_decode` and `xefitq_v4_prefill`; `114` required / `168` total files across `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`)**; `0 B` spill build-time + `0` Float64 `.spv` + load-time `spillMemSize == 0`.
- **Hybrid boundaries:** Qwen4 QSA dense `< 2051` / sparse `>= 2051`; Muse Glimmer `13` Global-NoPE + `39` `SWA-2048`; GDN `60 MiB` FP32 (`30 MiB` `XE_GDN_SSTATE=bf16`); `--prefill-layer-slice N` cuts `1×` decode `p99 TBT` `~9×`. Never split an uncommitted recurrent pass.
- **Memory & prefix ladder:** `VRAM (1:1 offset==0 VMEM chunks + GDDR6 Q4VramRadixCache + exclusive MoE slabs) -> <= 2 GiB pinned RAM slabs (HostPinBudget) -> O_DIRECT / io_uring NVMe`. Default-ON prefix reuse across Qwen4 Tier-1/2 COW (+ opt-in Tier-3 `XEP3 v1` NVMe), `LineagePrefixCache` (`DeepSeek`, `GLM`, `NemoChonk`, plain `NemotronH`/`Cascade-3`), Gemma-4 `gemma4_t2_v1`, and `Llama`/`Qwen3` live slots (`C=1..32`).
- **Closed dead ends (never retry):** uncalibrated `W4A4` on `W4A8`/BF16 QAT models; direct Host-USM GPU reads for cold MoE (`-31%`); single `> 4 GiB` `alloc_imported_host()` (`DEVICE_LOST`); sub-offset (`offset > 0`) `zeVirtualMemMap` VMEM slicing on Intel NEO (`SIGSEGV` in `zeVirtualMemUnmap`); SLM LUT low-bit (`QuIP#`/`HYB-256`); Ozaki INT8 BF16 (`3–8×` slower); Blelloch GDN; cross-layer megakernels; `XE_SERVE_PROFILE=1` as wall time; coupling drafter replay to target `use_graph_replay_`; reordering NemotronH `add_rmsnorm_bf16`.

## 4. Skill router (load only what your task touches)

| Task | Load next |
|---|---|
| Pre-edit rules, `0-spill`, DMA/VMEM/RAII traps, `G1–G8` gates, PR/release policy | `xe-serve-contracts` |
| Catching up on a stale thread/worktree or modernizing/rebasing an old PR | `xe-serve-catch-up` |
| New model architecture, variant, or sidecar | `xe-serve-adding-a-model` (+ `xe-serve-model-playbooks`) |
| Writing/benchmarking OpenCL `.cl` kernels | `xe-serve-kernel-pr` + `xe-serve-xe2-xmx-playbooks` |
| `--devices`, `--tp 2`, `--pp auto`, `--ep 2`, or recorded graph replay | `xe-serve-multi-gpu-and-graphs` |
| VMEM KV pool, rolling admission, KV quant (`k8v4`/Manifold/Q4), or prefix cache | `xe-serve-kv-and-prefix-cache` |
| `KroQ` (`KRQ1`/`KRZ1` + legacy `XEV4`/`XEZ4`), EXL3, XeBit, QAT, FP8/MXFP4 loaders, 3-tier MoE offload, `--moe-cpu-cold`, PLE | `xe-serve-quantization-and-moe-offload` |
| Quantizing, healing, exporting, or publishing `KroQ` checkpoints | `xe-serve-xefitq-quantizer` |
| MTP, DFlash-2, Glimpse, `qwen4_tree`, DSpark, SoloSpec, or `SuffixDrafter` | `xe-serve-speculative-decoding` |
| HTTP endpoints, tools, reasoning/budgets, GPU grammar/penalties, schedulers, PD | `xe-serve-serving-and-protocols` |
| Picking a model/flags for a user's GPU rig or inspecting an HF quant repo | `xe-serve-rig-advisor` / `xe-serve-quant-finder` |
| Release charts, social cards, demo videos, or plain-text announcements | `xe-serve-release-visuals` |
