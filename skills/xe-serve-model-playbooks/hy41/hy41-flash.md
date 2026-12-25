# Tencent Hy4.1-flash (`hy_v4_flash`) focused playbook

> **Jump:** §1 Architecture invariants · §2 Checkpoints, sidecars & launch recipes · §3 Shipped Xe2 levers & Wave-14 lessons · §4 Dead ends & verification

Read `large-moe-shared.md` first for the 7 shared `> VRAM` MoE pillars.

## 1. Architecture invariants

- **42-layer Hybrid MLA + Sparse DSA + SWA + iHC + 256E MoE:**
  - `30` Sliding-Window MLA layers (`swa_window = 2048`) + `12` Dynamic Sparse Attention (DSA) MLA layers (`index_topk = 2048`, `index_n_heads = 32`, `index_head_dim = 128`, `kv_lora = 512`, `qk_rope = 64`, `v_head_dim = 256`, `64` Q heads).
  - Layer `0` is dense SwiGLU; layers `1..41` are `256`-expert MoE (`top-8` + `1` shared expert, `sigmoid` routing with `e_score_correction_bias`).
  - `iHC` 4-stream hyper-connections (`hc_attn`, `hc_mlp`) with `post_proj_norm` / `combine_output_norm`.
  - **Engram (`layers {1, 11, 21, 31}`):** exact NumPy PCG64 hash multiplier derivation (`hy41_draw_hash_multipliers`), 16 heads × `96` dim, zero-VRAM `O_DIRECT`/`io_uring` + Clock LRU row cache (`src/hy41_engram.*`). Automatically loads BOTH BF16 `embedding.weight` AND EXL3 `exl3_ngram_trellis` (`K=3`, `mul1`, `38 B/row` = `5.05×` less I/O, AVX-512/AVX2/scalar decode) from `<model_dir>/ngram_embedding.safetensors` (or `XE_HY41_ENGRAM_DIR`), immediately unmapping the safetensors file after header parse so `0 B` stays mmapped. L0 `target_graph_` replay remains active even with Engram ON via `prepare_engram_for_graph()` pre-populating fixed pinned host buffers before replay.
  - **DFly2.1 built-in drafter (`0.85B`, `5` layers, `K=8` propose `7`, `fuse012`, INT4 `g128` logit correction, private FP8 `lm_head`):** reuses target DSA KV caches of layers `[25, 29, 33, 37, 41]`, supports external sidecar (`XE_HY41_DFLY_DIR`) and `--tp 2` sharding (`~667 MiB/GPU`).

## 2. EXL3 (`mul1`) checkpoint picker & sidecar recipes

Inspect before download: `python3 tools/xe_check_hf_quant.py <repo> --vram-gb 32 --gpus 2 --ram-gb 64`.

| Checkpoint (`mul1` only) | Decoder size | `2× 32 GB` residency | Notes |
|---|---:|---|---|
| `Xylolabs/Hy4.1-flash-EXL3-2.25bpw` | `~45.95 GiB` (+ `25.1 GB` trellis `ngram_embedding`) | **100% Pure-VRAM** (`~23 GiB/GPU`) | Zero PCIe expert offload on `2× B70` + full EXL3 trellis Engram; pair with `XE_HY41_DFLY_DIR` (`model-00132-of-00132.safetensors`, `1.28 GB`). |
| `Hy4.1-flash-exl3-3.0bpw` (`avg 3.17 bpw`) | `~59 GiB` (+ `24 GB` trellis `ngram_embedding`) | **`93.5–95.4%` VRAM** + `4.6–6.5%` exclusive pinned RAM | High-quality EXL3 + full EXL3 trellis Engram; fits `2× B70` with minimal RAM tail and runs on `1× B70` with exclusive 3-tier offload. |
| `tencent/Hy4.1-flash-INT4` | `~201 GB` | Offload | Official INT4; shard `model-00132-of-00132.safetensors` (`1.28 GB`) contains all `131` `model.dfly_layers.*` tensors for sidecar use. |

```bash
# 2x Arc Pro B70 (--tp 2 + EP=2 + P2P + DFly2.1 sidecar)
XE_HY41_DFLY_DIR=/path/to/dfly21-sidecar \
xe-serve serve --model /path/to/Hy4.1-flash-exl3 --devices 0,1 --tp 2 \
  --max-seq 131072 --port 8000

# 1x Arc Pro B70 (single-card global-LRU slab + exclusive pinned Host RAM)
XE_HY41_DFLY_DIR=/path/to/dfly21-sidecar \
xe-serve serve --model /path/to/Hy4.1-flash-exl3 --devices 0 \
  --max-seq 32768 --port 8000
```

## 3. Shipped Xe2 levers & Wave-14/15 architectural lessons

1. **Disjoint `phase_arena` + tiled `d_idx_scores_` (`<= 32 MiB`):** aliasing disjoint Engram / Attention / MLP scratch inside one 256 B-aligned arena reclaims `~500 MiB/GPU`, lifting `3.0bpw` VRAM slab residency to **`93.8–95.4%` (`9,846–10,009 / 10,496` slots)** on `2× B70` and eliminating `O(M × S)` indexer VRAM blowup at `128K`.
2. **4 Xe2 XMX prefill kernels (`kernels/hy41_xmx_ops.cl`, `0 B` spill on `bmg_g21` & `bmg_g31`):**
   - `hy41_router_logits_xmx_prefill_f32` (`32M × 64N` XMX router; rollback `XE_HY41_NO_ROUTER_XMX_PREFILL=1`).
   - `hy41_idx_score_groups_xmx_f32` (tiled XMX indexer scoring with causal skip; rollback `XE_HY41_NO_IDX_XMX=1`).
   - `hy41_mla_attn_prefill_swa_m4_bf16` (`Br=4` multi-Q shared-KV SWA XMX prefill; rollback `XE_HY41_NO_MLA_SWA_M4=1`).
   - `hy41_mla_attn_prefill_dsa_h32_bf16` (`32`-head shared-gather DSA sparse prefill; rollback `XE_HY41_NO_MLA_DSA_H32=1`).
   - Together with zero-sync wave pipelining, lifted `2× B70 --tp 2` `4K–16K` prefill **`>2.3×`** (`~792 → 1,755–1,827 tok/s`, GPU active **`90%`**).
3. **Zero-host-wait MoE wave loop (`M > 16`):** pre-build ONE merged `ptab` H2D per layer, keep `ev_topk` shared-MLP overlap active for ALL `M` (not just `M <= 16`), and chain both `bcs_ring_` banks via GPU-side events (`16..95`) with **`0` `event_host_sync()` inside the wave loop**.
4. **GPU `top64 + logit_mass` DFly2.1 `T > 0` verifier:** replaces the `4.19 MiB` (`8 × 131K × fp32`) per-step D2H + `1.05M` CPU `expf` loop with `~4.2 KiB` (`1,000×` smaller D2H) bit-exact GPU `top64 + mass` verification (exact single-row fallback when a draft token falls outside top-64 or nucleus mass `< top_p`; rollback `XE_HY41_NO_GPU_SAMPLED_VERIFY=1`).
5. **EXL3 `exl3_ngram_trellis` Engram + L0 `target_graph_` replay with Engram ON:** decodes `38 B/row` `mul1` trellis sidecars directly inside `Hy41EngramStore` (`AVX-512`/`AVX2`/scalar) and pre-populates pinned host buffers before `target_graph_.replay()` so pure-VRAM EXL3 checkpoints keep graph replay active with full Engram quality.
6. **Skip non-final DFly D2H during multi-chunk prefill:** guard `capture_dfly_idx` to the final prefill chunk only.
7. **2-slab mixed-bitrate EXL3 packing + `bcs_ring_`:** packs `6`-bit (`2.55 MiB`) and `7`-bit experts without padding waste; GPU-side `hy41_exl3_plan_slab_small` keeps `M <= 16` verify steps sync-free.
8. **Hardened `M=1..16` & `T > 0` bit-exact parity (`40/40 ndiff = 0`):** route `XMX_M8` from `M >= 1` across all linear/LM-head/MLA/router dispatches (eliminating `M=1` GEMV vs `M>=2` DPAS 1-ULP drift), hold MLA split count constant at `8` across all `kv_len` (eliminating 128/512 bucket re-records and split-reduction drift), and share one `xe2::Sampler&` with certified TP2 `top64 + mass` + full-logits fallback across serial decode and DFly2.1 verify.

## 4. Dead ends & verification

- **Dead ends:** static layer-by-layer VRAM/RAM split (`0%` hit rate on cold layers); `event_host_sync()` per MoE prefill wave (`50%+` GPU idle); `1024`-WI `256-GRF` kernels (`zeKernelCreate` `0x78000013` despite `0 B` spill); full-`M × S` static `d_idx_scores_` allocation (`OOM` at `128K`); `M=1` scalar GEMV mixed with `M>=2` `XMX_M8` verify (breaks long-horizon `ndiff=0`); reporting `--greedy` `tok/s` as a headline (use real model-card `T=0.7, top_p=0.8, top_k=20` across multiple seeds for headlines, and `--greedy` strictly for parity checks).
- **Verification:** `test_hy41_cpu`, `test_hy41_async_cpu`, `test_hy41_cpu_cold_cpu`, `test_hy41_exl3_cpu`, `test_hy41_tp_cpu`, plus `audit_static.py`, `test_kernel_manifest.py`, `test_engine_parity_matrix.py`, `test_kernel_spill_gate.py`, and `tests/xe_exact_parity_harness.py --family hy41 --tp 2 --full` (**`40/40 PASS`**, `18/18` greedy + `22/22` real `T=0.7 P=0.8 K=20`, thinking OFF & ON; warm `2× B70 --tp 2` `EXL3 2.25bpw` + `DFly2.1` E2E `58.02 → 89.39 tok/s` `1.54×` pooled, `92.54 tok/s` `1.60×` think=OFF, coding peaks `108–140.7 tok/s`).

