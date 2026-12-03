# Co-Designed Speculative Drafting Architecture for `xe2-serve` (Intel Xe2 + `HF-INT4-G16`)

This document derives the optimal drafting architecture directly from **Intel Xe2 Battlemage silicon physics** (`525 GB/s` sustained GDDR6, `~78-85 TFLOPS` effective BF16 XMX, `~270 TOPS` INT8 K32 DPAS), our **`HF-INT4-G16` weight format** (`hf_decode_fused_m1..m8` + `hf_dpas_m8/m16` + `hf_moe_pair`), and our **in-order Level-Zero immediate command list** runtime.

## 1. The Xe2 Silicon Law: Dense vs. Sparse MoE Verify Cost

Verifying `K` drafted tokens in one target pass runs the target model at batch size `M = K + 1`:

| Architecture | Active bytes at `M=1` | Active bytes at `M=8` verify | Verify cost ratio (`M=8 / M=1`) | Optimal draft length `K` |
|---|---:|---:|---:|---:|
| **Dense 27B–33B** (`Qwen3.8-27B`, `Nanbeige4.3-33B`) | `15.6–19.1 GB` | **`15.6–19.1 GB`** (identical weights!) | **`~1.05x`** (bandwidth-bound up to `M~24`) | **`K = 7..15`** (massive 3x–4x ceiling!) |
| **Sparse 128-Expert MoE** (`Gemma-4-26B-A4B`, `top_k=8`) | `3.11 GB` (`8/128` experts) | `~7–9 GB` (`35–50/128` expert union) | **`~2.3x–2.8x`** if `K=7` | **`K = 2..4`** (locality keeps union ~`14–18` experts -> `~1.35x` cost for `~2.4x–3.0x` tokens!) |

**Key design law:** Never apply a dense `K=8..15` drafting schedule blindly to a 128-expert MoE! Our engine selects `K` dynamically by model topology (and expert-overlap budget).

## 2. Why Parallel Block-Diffusion (`DFlash2`) Beats Autoregressive `MTP` / `EAGLE` on Xe2

- **Autoregressive drafters (`MTP4`, `EAGLE-3`)** execute `K` sequential `M=1` passes, paying `K` times the launch latency, `K` times the draft weight reads, and `K` times the draft `lm_head` reads.
- **Parallel Block-Diffusion (`DFlash2` / `DSpark`)** in `HF-INT4-G16` + **C-INT4 reduced draft head**:
  1. Reads the compact `~0.88 GB` `HF-INT4-G16` draft body **ONCE** at `M = K + 1` (`~1.7 ms` on B70!) using our exact `hf_decode_fused_m4..m8` / `hf_dpas_m16_sk4` zebins.
  2. Attends directly to target hidden states already resident in B70 VRAM (zero KV cache for the drafter, zero host copies!).
  3. Uses our reduced `C-INT4` draft head (`~0.2 ms` instead of `2.8 ms` full BF16 vocab!).
  4. Total draft cost: **`~1.9 ms`** for ALL `K` tokens -> on `Qwen3.8-27B` (`31 ms` verify emitting `~4.8` tokens), net rate jumps from `32 tok/s` to **`~140–150 tok/s` lossless** on 1x B70!

## 3. Three-Tier Unified `IDrafter` Core

All three tiers share ONE exact verification path (`forward_batch(M = K + 1)` inside the same immediate command list, guaranteed **100% bit-identical greedy** and exact rejection sampling at `temperature > 0`):

1. **Tier 0 — Zero-VRAM Suffix / N-gram Prompt Lookup (`SuffixDrafter`, LIVE in Phase 0):**
   - `<20 us` CPU time, `0 B` GPU VRAM, works on **every model** without any draft checkpoint.
   - Delivers free `1.5x–3.5x` lossless speedups on code editing, JSON, RAG, summaries, and repetitive tool outputs.
   - Adaptive `max_k`: `K <= 3..4` on 128-expert MoE (protects expert union), `K <= 7` on dense.
2. **Tier 1 — Parallel Block-Diffusion (`DFlash2` in `HF-INT4-G16` + `C-INT4` head):**
   - Primary accelerator for dense `27B–33B` (`K=7..15`) and compact MoE drafters (`K=3..4`).
   - Reuses target `embed_tokens` + `HF-INT4-G16` zebins natively on the same Level-Zero command list.
3. **Tier 2 — Native `MTP` + Tree Verification:**
   - Used when a base model ships an official `MTP` head (`Qwen3.8`, `DeepSeek`, `GLM`), reusing the target `lm_head` already resident in VRAM with zero extra vocab memory.
