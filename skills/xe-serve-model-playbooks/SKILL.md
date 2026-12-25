---
name: xe-serve-model-playbooks
description: Use when optimizing, debugging, or configuring a specific model family (Large MoE 100B-1T+, Meta Muse Glimmer 1.5 30B, Qwen4-35B/27B/180B, Mistral 5 NemoChonk, DeepSeek-V4.1, GLM-5.3, Gemma-4, Cascade-3/NemotronH, LFM3, GPT-OSS). Index to focused per-model playbooks.
---

# Per-model focused playbooks

Load **only** the playbook matching your checkpoint (`config.json` `model_type` or NemoChonk `params.json`), paired with the relevant subsystem skill (`xe-serve-xe2-xmx-playbooks`, `xe-serve-quantization-and-moe-offload`, `xe-serve-kv-and-prefix-cache`, `xe-serve-multi-gpu-and-graphs`, or `xe-serve-rig-advisor`).

| Model family / variant | Focused playbook | Load when working on |
|---|---|---|
| **Large MoE Shared (`100B–1T+`)** | `large-moe-shared.md` | **Read FIRST for any `> VRAM` MoE:** 7 Day-0 Xe2 pillars (exclusive 3-tier slab, BCS wave split, GPU EXL3 repack, 5-launch slab MoE, grouped prefill, `128-GRF`, `1× → N×` `--pp auto`/`--ep 2`) |
| **Meta Muse Glimmer 1.5** (`30B` Dense) | `meta/muse-glimmer-15.md` | Dense `30B` `INT4` QAT `W4A8` (`gs=256`) + EXL3 `mul1` (`DFlash-2 K=11` `1.89×`, `C=16` `9.82×`, `XE_EMBED_HOST=1` `-2.50 GiB`, `XE_MUSE_KV_ZEROCOPY=1`) + `BF16`, 50L GPU Vision + image prefix cache, `1M` Q4 KV, `to=self` off-with-tools, `--tp 2`/`--pp auto` |
| **Qwen4-35B-A3B** | `qwen4/35b-a3b.md` | `hc_count=4` + GDN/QSA (`C-RHT-2b` `4M` index) + PLE + `--vision-residency cpu` + mixed-bitrate `--moe-kv-lend` + `XEH1` warm profile + Zero-Copy `kv_block_table` (`XE_KV_ZEROCOPY_PREFIX=1`) + `1207` MTP / DFlash-2 / Glimpse + `1M` `k8v4` + `--tp 2`/`--pp auto` |
| **Qwen4-27B / Qwen3.8-180B** (`qwen4_exp`) | `qwen4/27b.md` | Dense/hybrid bring-up, EXL3 L2-Strip prefill, `XE_GDN_SSTATE=bf16` fused GDN, KV/VRAM fit, `180B` `--tp 2` & SoloSpec |
| **Mistral 5 / NemoChonk** (`95B` & `422B`) | `mistral/nemochonk.md` | GDP `H=3` + DSA Sparse MQA (`1M`), Shortcut Latent MXFP4 (`C=16` `244.75 tok/s`, `2.70×`) + EXL3 `--pp auto`/`--tp 2`, `256-GRF` Pixtral XMX & EXL3 Vision + 4-slot multimodal, Adaptive Depth-3 MTP, Tekken v15 |
| **DeepSeek-V4.1-Flash** (`763B` / `748B`) | `deepseek/v41-flash.md` | CED/YOCO, shared KV, matching `1214`/`1017` Engram, 32-WG radix top-K, blocked BF16 XMX, EXL3/FP8/MXFP4, `--dspark 5`, `io_uring` `PRE_COLD`, `--pp auto`/`--ep 2`, `LineagePrefixCache` |
| **Z.AI GLM-5.3-Flash** (`318B` `Glm5Next`) | `glm/glm53-flash.md` | 34 KDA + 11 absorbed MLA (`M=1..16` XMX, opt-in `XE_GLM5_MLA_VNNI=1`), grouped FP8 MoE XMX, Sinkhorn HC, Compact Arena, `io_uring` + `XEH1`, Layer-45 MTP `--mtp-k 2` + SoloSpec, P2P `--pp auto`/`--ep 2`, `LineagePrefixCache` |
| **Gemma-4** (`E2B/E4B/12B/26B/31B`) | `gemma4/gemma4.md` | Shared-KV dtype, `--max-concurrent 2..16` batching, `4×` split-K `D=512` SLM (`+13.4%` @ `32K` DFlash), exact FP16 L2-Strip auto (`12B`), `XE_G4_PLE_DTYPE=int8`, DFlash + `26B-A4B` Assistant MTP, `gemma4_t2_v1` COW cache |
| **NemotronH / Cascade-3** (`30B-A3B`) | `nemotronh/cascade-3.md` | Batched Mamba-2 `--max-concurrent 1..16` (`C=16` `438.8 tok/s` aggregate wall, `0/16` solo mismatches; `C=8` `361.07 tok/s`, `2.89×`, `8/8` exact), `6,791 tok/s` `16K` zero-SLM GQA prefill, DFlash + SSM `LineagePrefixCache`, GPU top-64 + mass nucleus sampling, Cascade-3 XML tools |
| **LiquidAI LFM3** / **OpenAI GPT-OSS** | `lfm/lfm3.md` · `gpt-oss/gpt-oss.md` | Day-0 `LFM3-1.7B` + lossless `DFlash-2` (`20,429.9` prefill, `134.87 → 182.16 tok/s`, `4.14 GiB`, `ndiff = 0`); GPT-OSS MXFP4 + learned sinks + YaRN + Harmony tools |
| **Tencent Hy4.1-flash** (`hy_v4_flash`) | `hy41/hy41-flash.md` | 42L Hybrid MLA (`30` SWA-2048 + `12` DSA-2048) + iHC×4 + `256E top-8` EXL3 2-slab global-LRU + `phase_arena` + 4 XMX prefill kernels + Engram + DFly2.1 `K=8` (`--tp 2`/`--pp auto`) |
| **Llama · Inkling-2** | `xe-serve-architecture` + `xe-serve-rig-advisor` | `DenseBatchScheduler v2` (`Llama`/`Qwen3` `C=2..32`, `Inkling-2` `C=2..16`); NVFP4/MXFP8 XMX + DSpark |

Treat every speed number inside a playbook as scoped to its stated hardware/quant/sampling tuple, and verify flags/kernels in `src/` before citing them.
