# Meta Muse Glimmer 1.5 (`30B` Dense) focused playbook

Scope: Native bring-up, memory sizing, speculative drafting (`DFlash-2`), and multi-GPU scaling for **Muse Glimmer 1.5 30B** (`model_type: "muse_glimmer"` / `"muse_glimmer_text"`) across Intel Arc Battlemage GPUs (`1× Pro B50/B60/B65/B70`, `2× B580/B50/B60/B70 --tp 2`, `4×/8× --pp auto`).

Always start on a new rig with:

```bash
xe-serve doctor --model <model-dir>
```

---

## 1. Architecture & checkpoint formats

Muse Glimmer 1.5 is a **52-layer dense hybrid-attention model** (`13` global NoPE layers + `39` SWA-2048 layers). Because it is dense, there is **no MoE offload** and **CPU-cold stays OFF**.

| Checkpoint | Format | Footprint | Notes |
|---|---|---:|---|
| `meta-models/Muse-Glimmer-1.5-30B-INT4` | `INT4` QAT (`fractional_q4`, `gs=256`, exact `W4A8`) | `13.38 GiB` LLM + `1.57 GiB` 50L Vision | Compact official QAT (`100%` resident from `1× Pro B50 (16 GB)` upward; native 50L Vision + `1M` Q4 KV on `1× B70`) |
| `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw` | `EXL3` (`mul1`, `4.0 bpw` + `6 bpw` head) + BF16 Vision | `15.18 GiB` LLM + `3.58 GiB` 50L Vision | **Live-verified EXL3 + Vision** (`1×` & `2× B70 --tp 2`, `ndiff = 0` with EXL3 `DFlash-2` assistant) |
| `SharkQuant/Muse-Glimmer-1.5-30B-EXL3-5.0bpw` | `EXL3` (`mul1`, `5.0 bpw` + `6 bpw` padded `lm_head`) | `20.89 GiB` LLM (+ `1.55 GiB` EXL3 assistant) | Higher-bpw EXL3 (EXL3 `mul1` vision runs from host RAM, `3.57 GiB`; `--no-vision` skips it; exact FP16 L2-Strip prefill default, 128-aligned `--tp 2`) |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `NVFP4` | `~16 GiB` | 100% resident on `1× 24–32 GB` or `2×+` GPUs |
| `meta-models/Muse-Glimmer-1.5-30B` | `BF16` | `~56 GiB` LLM | Fits `2× 32 GB` (`--tp 2`) or `4×/8×` (`--pp auto`) |
| `SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw` / `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` | `DFlash-2` drafter (`EXL3` `mul1` or `fractional_q4`) | `1.55 GiB` EXL3 / `1.44 GiB` INT4 | Paired via `--dflash <assistant-dir> --dflash-k 11` (`1×`) or `--dflash-k 15` (`--tp 2`, `ndiff = 0`). Use `--dflash`, not `--dflash2`. Must be a `1.5` assistant with `dflash_config` |

---

## 2. Compact `1M` KV cache math

Only **13 global NoPE layers** grow with sequence length (`2` KV heads × `128` head_dim); the remaining **39 SWA-2048 layers** stay bounded at a fixed **`~40 MiB`**:

| Context (`--max-seq`) | Global KV (`BF16`) | Global KV (`--kv-quant int4`) | Fixed SWA-2048 (`39` layers) |
|---|---:|---:|---:|
| `64K` (`65,536`) | `~0.81 GiB` | `~0.25 GiB` | `~40 MiB` |
| `256K` (`262,144`) | `~3.25 GiB` | `~1.0 GiB` | `~40 MiB` |
| `1M` (`1,048,576`) | `~13.0 GiB` | `~3.9 GiB` | `~40 MiB` |

This compact global KV footprint enables **`1M` context on a single `32 GB` card** (`1× Pro B65/B70` with `INT4` + `--kv-quant int4`) and **`1M` BF16 KV on `2× Pro B60/B70`**.

---

## 3. Sampling, reasoning & serving contract

- **Model-card real sampling:** `T=1.0, P=0.95, K=64` (never publish `--greedy` `tok/s` headlines; reserve `--greedy` strictly for `ndiff = 0` parity checks).
- **Reasoning effort & tools (`#358`):** Per-request `reasoning_effort` supports **`off`**, **`low`**, **`medium`**, **`high`**, and **`xhigh`**. With `reasoning_effort="off"` and tools enabled, the prompt closes an empty `to=self` block (`#358`) so the model emits `0` reasoning tokens while still invoking tools normally. Cap runaway chains with `--thinking-token-budget <N>` and `--thinking-budget-message <text|default|none>`.
- **Image-aware prefix cache (`#384`):** Keep `--prefix-cache` ON (lineage-safe, `ndiff = 0`). Requests carrying images now key each image's `<|patch|>` span by SHA-256 of the image bytes, so multi-turn screenshot loops reuse prior KV instead of re-prefilling (`10K` turn 2 `9.7 s → 0.3 s` on `1× Pro B60`).
- **Opt-in `XE_EMBED_HOST=1` (`#371`):** Keeps a BF16 `embed_tokens` table (EXL3 / BF16 checkpoints) in pinned host RAM, freeing **`2.50 GiB` VRAM** (`ndiff = 0`; unlocks EXL3 `3.0 bpw` + DFlash-2 at `128K` on `1× Pro B50`). Packed INT4 QAT tables stay in VRAM.

---

## 4. Hardware-mapped recipes (`1× / 2× / 4× / 8×` GPUs)

CPU-cold is always **OFF** (dense model, no routed experts).

```bash
# 0. Audit rig & print tailored command first
xe-serve doctor --model ~/models/Muse-Glimmer-1.5-30B-INT4

# 1x Arc Pro B50 (16 GB) — 100% resident (~14.1 GiB INT4 LLM + ~0.25 GiB Q4 KV @ 64K)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --kv-quant int4 --max-seq 65536 --no-vision --prefix-cache --port 8000

# 1x Arc Pro B60 (24 GB) — 100% resident + DFlash-2 K=15
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
  --kv-quant int4 --max-seq 262144 --prefix-cache --port 8000

# 1x Arc Pro B65 / B65 Super / B70 (32 GB) — 100% resident + DFlash-2 K=15
# (For 1M single-card context, raise --max-seq 1048576 — ~3.9 GiB Q4 KV)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
  --kv-quant int4 --max-seq 262144 --prefix-cache --port 8000

# 2x Arc B580 (24 GB) / 2x Pro B50 (32 GB) / 2x Pro B60 (48 GB) / 2x Pro B70 (64 GB) — TP=2 + DFlash-2 + 1M
# (Add --kv-quant int4 on 2x B580 / 2x Pro B50 so 1M KV stays ~3.9 GiB)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --tp 2 --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
  --max-seq 1048576 --prefix-cache --port 8000

# 4x / 8x GPUs — multi-GPU PP + 1M ctx
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --pp auto --devices all --max-seq 1048576 --prefix-cache --port 8000
```

---

## 5. Verified Live Receipts (`1×` & `2× Arc Pro B70`, `v0.17.0-rc.1`)

All speed figures below use **real model-card sampling (`T=1.0, P=0.95, K=64, seed=42`)**, exact QAT `W4A8` (zero lossy `W4A4`), native 50L Vision loaded (`1.57 GiB`), and `--kv-quant int4` on `meta-models/Muse-Glimmer-1.5-30B-INT4` + `INT4-assistant`:

| Depth | `1× B70` Prefill | `1× B70` Serial | `1× B70` `DFlash-2 K=11` | `2× B70 --tp 2` Prefill | `2× B70 --tp 2` Serial | `2× B70 --tp 2` `DFlash-2 K=15` |
|---:|---:|---:|---:|---:|---:|---:|
| Short coding | `855.5` | `35.58` | **`70.13–137.49`** (`3.23–6.30 t/s`) | `1,560.8` | `58.43` | **`87.10`** (`63/63` `ndiff = 0`) |
| `4K` | **`2,810.8`** (`1.46 s`) | `33.92` | **`58.53`** (`3.10 t/s`) | **`3,771.6`** (`1.09 s`) | `55.16` | **`108.84`** (`4.06 t/s`) |
| `16K` | **`2,502.4`** (`6.55 s`) | `32.72` | **`66.63`** (`4.10 t/s`) | **`3,501.1`** (`4.68 s`) | `50.90` | **`95.51`** (`4.10 t/s`) |
| `32K` | **`2,193.9`** (`14.94 s`) | `31.10` | **`114.31`** (`8.47 t/s`) | **`3,223.6`** (`10.16 s`) | `46.76` | **`186.53`** (`9.77 t/s`) |
| `64K` | **`1,760.8`** (`37.22 s`) | `28.36` | **`94.83`** (`9.07 t/s`) | **`2,769.1`** (`23.67 s`) | `42.16` | **`71.66`** (`4.34 t/s`) |
| `128K` | **`1,202.2`** | `24.21` | **`59.60`** (`8.47 t/s`) | **`2,122.3`** | `35.27` | **`112.81`** (`9.77 t/s`) |
| `256K` | **`724.9`** | — | **`36.25`** (`8.47 t/s`) | **`1,381.8`** (`189.7 s`) | — | **`77.54`** (`10.58 t/s`) |
| `1M` fit (`4K` prompt) | **`2,787.9`** | — | **`69.28`** (`19.15 GiB` total, `--no-vision`) | **`3,781.9`** (`BF16 KV`) | — | **`124.45`** (`15.10 GiB`/GPU) |

- **`--pp 2` (`2× Arc Pro B70`, zero AllReduce prefill waves):** `4K` `3,581.9` · `16K` **`3,834.2 tok/s`** (`4.27 s`) · `64K` **`2,922.8 tok/s`** (`22.42 s`).
- **`[TS-MBU]` (`1× B70`, `608 GB/s` peak):** `lm_head` **`572.47 GB/s` (`94.16% MBU`)**, fused `mlp_gu` **`554–560 GB/s` (`91.2–92.2% MBU`)**, `mlp_down` **`535–550 GB/s` (`88.1–90.5% MBU`)**; full 52-layer `M=12` verify = **`35.37 ms` GPU active** (`0.121 ms` gaps across `637` launches = **`99.66%` busy**).
- **`v0.19.0` EXL3, batching & zero-copy updates (`1× B70`, `n=3` real sampling `T=1.0, P=0.95, K=64`):**
  - **EXL3 `4.0bpw` + `DFlash-2 K=11` (`5.0bpw` assistant):** `C=1` plain **`35.11` → `66.36 tok/s` (`1.89×`, `tau=3.05`, `18.8%` acc; greedy `ndiff = 0`, `128/128`, `drafted=412`)**.
  - **Continuous batching (`C=8 / C=16`):** **`221.70 tok/s` (`C=8`, `6.31×`)** / **`344.65 tok/s` (`C=16`, `9.82×`)**.
  - **Opt-in `XE_MUSE_KV_ZEROCOPY=1` (`#383`, `C=8`, `max_seq=8192`, `3,941`-tok shared prefix, BF16 KV, no `--dflash`):** `2.03 GiB` KV → **`1.22 GiB` static + `0.09 GiB` paged pool** (`-35.5%` KV VRAM, `2.50×` dedup), TTFT `20.89 → 12.02 s` (`-42.5%`, `1.74×`), agg `35.43 → 50.95 tok/s` (`1.44×`); greedy `8/8` serial exact (`7/8` concurrent `C=8`, `1` BF16 paged-vs-contiguous tie-break).
  - **Opt-in `XE_MUSE_DFLASH_L2_HEAD=1` (`55.25 MiB` L2 16K-shortlist head) & `--dump-eats64`:** enable L2 head only when paired with a corpus-frequency vocabulary map (`>= 92%` hit); keep OFF on cold prose.
  - **Shared kernel upgrades (`#394`, `#397`):** Muse NVFP4 inherits the 3-op signed-shift `E2M1` SWAR unpack in `xe2_common.h` (`1.06–1.13×` kernel-level, byte-identical, `0 B` spill); Muse EXL3 `mul1` inherits the branchless `b8`/`b10` decode unpack improvements (`ndiff = 0`).
- **Parity & 0-spill verification:**
  1. `0 B` register spill on BOTH `bmg_g21` and `bmg_g31` across every dispatched kernel (`muse_glimmer_ops` 256-GRF + `muse_glimmer_ops_decode128` 128-GRF, enforced at build time and load time via `spillMemSize == 0`, zero `OpCapability Float64` in portable `.spv`).
  2. Bit-exact greedy speculative parity (`ndiff = 0`): `1×` serial vs `DFlash-2 K=11` **`63/63`**, `2× --tp 2` serial vs `DFlash-2 K=15` **`63/63`**, native 50L Vision serial vs `DFlash-2 K=11` **`25/25`** + verbatim OCR on non-square shapes & bar charts; Needle-in-a-Haystack **`4/4` (`100%`)** exact recall (`8K` `int4`, `64K` `int4` & `bf16`, `256K` `2× --tp 2` `int4`).
  3. **Hard precision rule:** `W4A4` activation quantization on `W4A8`/BF16 QAT checkpoints is permanently banned (caused false refusal on a benign coding prompt) and completely absent from the codebase.

---

## 6. Tree Verification, Lossless Coupled Gumbel-Max & L0 Graph Replay

- **Position-invariant L0 graph replay (`XE_MUSE_NO_GRAPH=1` to disable):**
  - Target decode/verify (`M <= 32`), DFlash-2 draft proposal (`df_propose_graphs`), and post-verify commit (`post_verify_graphs`) all record reusable Level Zero command lists using device-side metadata (`MuseStepMeta` `264 B`: `pos0`, `is_tree`, `depths[32]`, `anc_mask[32]`; `MusePostMeta` `144 B`: `pos0`, `n_commit`, `do_compact`, `path_nodes[32]`) and precomputed RoPE `inv_freq` tables.
  - Because `n_splits` is fixed per layer type (`32` global / `16` SWA), a single recorded graph per `(M, all_logits)` serves all context positions `0..max_seq` and both linear and branching tree topologies with zero re-recording.
  - `post_verify_commit` fuses multi-layer KV compaction (`mg_kv_compact_{bf16,q4}_all_meta`), indexed tap gather (`mg_pack_taps_indexed_meta_bf16`), draft context projection, and direct SWA ring KV write (`mg_dflash_ctx_kv_write_meta_bf16`) into one async recorded graph submitted via `defer_last_submission()` on the same in-order replay queue (zero host stall between verify and next propose; always `drain_deferred()` before prefix snapshots or rewind).
  - Cross-queue safety invariant: any immediate-list mutation (`prefill`, `dflash_ingest_*`) sets `imm_dirty = true` and drains once before `execute_recorded()`; `tp_ar_seq` is saved/restored across recording and advanced by `2 * layers.size()` per TP2 replay so host and GPU `sync[0]` stay lockstep.
- **DFlash-2 best-first tree speculation & the `M <= 16` cliff (`XE_MUSE_TREE_WIDTH`):**
  - Default tree width is quant-aware: **`15` (`M = 16` total nodes) on EXL3 `mul1` and INT4 (`fractional_q4`)**, **`23` (`M = 24`) on NVFP4 / BF16**, **`0`** for linear chain baseline.
  - **Why `15` (`M = 16`) on EXL3:** fused EXL3 decode kernels (`exl3_pair_b8_launch`, `exl3_pair_kv_sk_b8_launch`, `exl3_silu_down_b8_launch`, and `use_dec = (M <= 16)` in `launch_exl3_linear_bf16`) only trigger for `M <= 16`. Exceeding `M = 16` on EXL3 drops onto prefill kernels (`exl3_dp` / `dense_pre_f16`), hurting latency at `M = 24` and breaking `M = 1` bit-exactness.
  - **Why `15` on INT4:** 1x Arc Pro B70, INT4 target and drafter, `--dflash-k 11`, BF16 KV, `T = 1.0, top_p = 0.95, top_k = 64`, 16 short prompts x 2 seeds, 384 tokens each: width `23` **63.3**, `0` **75.3**, `15` **83.4** tok/s (mean of the two per-seed aggregates).
  - Ancestor-bitmask Split-KV XMX (`mg_gqa_splitkv*_xmx*_meta_d128`, `r8` for `M <= 8` and `r16` for `M > 8`) writes physical slots `pos0 + m` and masks intra-block attention via `anc_mask[m]`.
- **Prefill chunk (`XE_MG_PREFILL_CHUNK` overrides):** one slot on a 24 GB+ card uses 8192-row chunks. The first prompt above 4096 tokens reserves that scratch; if it does not fit next to the KV cache with 512 MiB to spare (long `--max-seq` with BF16 KV), the model stays at 4096 rows and logs it, instead of failing the request.
- **Lossless coupled Gumbel-Max at `T > 0` (`XE_MUSE_COUPLED_GUMBEL=1`, `XE_MUSE_TREE_NOISE=1`, `XE_MUSE_TREE_TEMP=1.0`, `XE_MUSE_TREE_SLOPE=0.0`):**
  - Under real model-card sampling (`T = 1.0, top_p = 0.95, top_k = 64`), stateless `G_t(v) = -log(-log(U_t(v)))` keyed by `(seed_key, abs_pos, tok_id)` (via SplitMix64) gives exact target marginal `Pr[argmax(log p + G) = v] == p(v)` (zero bias, verified `50K/50K` topk-vs-full bit-exact in `test_muse_tree_spec_cpu`).
  - Sharing `G_t(v)` in the best-first tree frontier concentrates branches on the exact realizations favored at verification, while guaranteeing **bit-exact `ndiff = 0`** between `M = 1` serial (`XE_MUSE_DFLASH_SERIAL=1`) and branching tree verification at the same seed on both `1×` and `2× --tp 2`.
  - Keep `XE_MUSE_SPEC_POLICY=0` (copy lookup OFF) for honest headline reporting; report copy-lookup-ON and GSM8K-only runs in separate labeled tables.
- **TP2 P2P AllReduce + sandwich norm fusion, strided EXL3 top-64 & DFlash QKV split:**
  - `mg_tp2_ar_p2p_post_pre_norm_bf16` (with `pre_centered` flag) fuses cross-GPU P2P BF16 AllReduce directly with post-sublayer residual add + next-sublayer pre-norm across all 52 layers including Layer-51 (`post_ffn_ln` + `final_norm`, `104` fused transitions per step; `XE_MUSE_NO_TP_FUSE=1` to ablate; opt-in `XE_MUSE_TP_WIRE_I8=1` enables coalesced `uint4` SLM-staged INT8-g32 wire transport).
  - `mg_top64_s1_strided_f32` + `mg_top64_s2_scaled_f32` fuse EXL3 `lm_head` padded-stride (`202,112` vs `202,048` vocab) top-64 extraction with `umult`/`ucap` logit scaling, eliminating the `12.9 MiB` full-vocab logit copy and intermediate scratch pass.
  - `mg_dflash_qkv_norm_rope_split_bf16` eliminates `3 × d2d_2d` per draft layer (15 device copies per propose step) and fuses QK-norm + RoPE with QKV slicing.
  - `mg_logit_scale_softcap_f32` is `float4`-vectorized across the `202,048` vocab logits.

---

## 7. Verified EXL3 Tree / Graph Receipts, Roofline Ceilings & Dead Ends

Measured live on `1×` & `2× Intel Arc Pro B70` (`bmg_g31`, `Muse-Glimmer-1.5-30B-EXL3-4.0bpw` + `Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw`, `--kv-quant int4 --dflash-k 15`, **real `T = 1.0, top_p = 0.95, top_k = 64`**, thinking ON, `XE_MUSE_SPEC_POLICY=0` copy OFF):

| Setup | Suite / Output | Baseline | Tree + L0 Graph + TP2 Fuse | Parity (`ndiff`) |
|---|---|---:|---:|---|
| `1× B70` | 10-prompt `mixed` `512-tok` (`xe_matched_bench.py`) | `85.16` med / `84.76` pool | **`95.15–96.95` med / `93.99–97.43` pool** (`+11.7%` to `+14.9%`; `Math 127–144`, `Tool 126–143`) | `ndiff = 0` (`96/96` `T=1.0`, `64/64` greedy) |
| `2× B70 --tp 2` | 10-prompt `mixed` `512-tok` (`xe_matched_bench.py`) | `123.78` med / `120.27` pool | **`163.89` med / `151.45` pool** (`+32.4%` / `+25.9%`; `Math 195.4`, `Tool 201.5`, prefill `1,382`, TTFT `203 ms`) | `ndiff = 0` (`96/96` `T=1.0`, `64/64` greedy) |
| `1× B70` (CLI) | Short coding `96-tok` (`T=1.0`, seed=42) | — | **`168.8 tok/s`** (`7.92 tok/step`) | `ndiff = 0` vs serial (`M = 1`) |
| `2× B70 --tp 2` (CLI) | Short coding `96-tok` (`T=1.0`, seed=42) | — | **`194.0 tok/s`** (`6.33 tok/step`) | `ndiff = 0` vs serial (`M = 1`) |

- **Roofline ceiling math:** Full 52-layer `M = 16` EXL3 verify + 5-layer DFlash-2 propose already runs near hardware floor (`~36–41 ms/step` on `1× B70`, `~22–24 ms/step` on `2× B70`), sustaining `168–202 tok/s` when `tok/step >= 6.3`. On `512-tok` `T = 1.0` `Chat`/`Prose`/`Code`, average accepted `tok/step` is `~3.5–4.0`, bounding `1×` to `~95–100 tok/s` and `2×` to `~160–170 tok/s`. Pushing `512-tok` mixed past `150` (`1×`) / `300` (`2×`) requires either an `M = 24..32` fast EXL3 decode kernel (removing the `M <= 16` cliff) or cutting `M = 16` EXL3 52L verify + TP2 AR latency further.
- **Verified dead ends (keep OFF by default):**
  1. **TP-sharding the 5-layer DFlash-2 assistant (`use_df_tp`):** adds 10 cross-GPU P2P barriers per draft call on a tiny `1.55 GiB` model, broke `2×` greedy parity at token 51, and regressed `-33.4 tok/s` (`214.9 -> 181.5`, `7.00 -> 5.73 t/s`). Keep the 5L assistant replicated on `--tp 2` while sharding only the `202K` `lm_head`.
  2. **Sharpened tree temperature (`XE_MUSE_TREE_TEMP=0.45, XE_MUSE_TREE_SLOPE=0.025`) at `T = 1.0`:** over-sharpening starves entropy-matched branches under coupled Gumbel-Max, regressing `1×` 512-tok mixed by **`-12.2%`** (`97.43 -> 85.56` pooled) and CLI 96-tok from `7.92 -> 6.79 t/s`. Always keep `XE_MUSE_TREE_TEMP=1.0, XE_MUSE_TREE_SLOPE=0.0`.
  3. **Default-ON INT4-g128 draft LM head (`XE_MUSE_DFLASH_W4_HEAD=1`, `681 MiB` `1×` / `341 MiB`/card `2×`):** INT4-g128 head quantization degrades draft logit ranking (`-0.61 t/s` CLI 96-tok, `-3.4%` `1×` median, `-6.5%` `2×` pooled vs exact 6-bpw EXL3 head) more than the `~1 ms` head speedup saves. Keep strictly opt-in (`OFF` by default).
  4. **Naive scalar INT8-g32 P2P wire transport (`XE_MUSE_TP_WIRE_I8=1`):** scalar byte pack/unpack overhead exceeded PCIe BF16 transfer savings (`-3.1%`); coalesced `uint4` SLM-staged variant remains opt-in only.
  5. **Lossy W4A4 / INT4 / `i6_g64` opt-in prefill shortcuts:** permanently banned under the repo-wide **Always Highest Quality + Highest Speed Out of the Box** law (`W4A4 row` collapses real-logit quality with `KL=1.29, PPL +230.6%`; `W4A4 g256/g512` still degrade `PPL +3.9%..+6.76%`). Keep all prefill optimizations strictly on the default highest-quality `INT8` path (`exl3_dp_gemm_i8_row` bit-exact staggered B-tile load + `c0..c3`/`d0..d3` DPAS scheduling + prologue prefetch, `r64_h4` 32/32-SG XMX attention, fused INT8 prep & BCS P2P overlap).
  6. **Concurrent cross-queue async P2P prefill (`XE_MG_PP_ASYNC_P2P=1`):** cyclic cross-queue `ccs_wait`/`ccs_reset_event` between GPUs can stall on compute-runtime `< 26.44`; keep opt-in (`OFF` by default) while `WAVE_HOST` pinned relay (`<0.8%` on 16K) handles `PP >= 2` prefill and sequential `CrossDevice` P2P handles `PP >= 2` decode.

---

## 8. Wave-2 Default Out-of-the-Box Receipts (`1×` & `2× Arc Pro B70`)

Measured live on `Muse-Glimmer-1.5-30B-EXL3-4.0bpw` (`25.16B` dense = `50.33 GFLOP/tok`) across `1×` and `2× Intel Arc Pro B70` (`bmg_g31`, `230 W` TDP/GPU), **100% default highest-quality `INT8` prefill (zero opt-in env flags, zero W4A4/INT4 shortcuts)**:

### Default Out-of-the-Box `INT8` Prefill (`1×` / `--tp 2` / `--pp 2`, exact passkey `XE2-MUSE-994218`, `first_tok=178878` on `4K`/`16K`)

| Topology | Prompt | Default `INT8` Prefill | Latency | Recall / Verification |
|---|---:|---:|---:|---|
| `1× B70` | `4,605` tok (`4K`) | **`2,946.7 tok/s`** | `1.56 s` | Exact `XE2-MUSE-994218` (`first_tok=178878`) |
| `1× B70` | `17,889` tok (`16K`) | **`2,858.4 tok/s`** | `6.26 s` | Exact `XE2-MUSE-994218` (`first_tok=178878`) |
| `2× B70 --tp 2` | `4,605` tok (`4K`) | **`3,909.7 tok/s`** | `1.18 s` | Exact `XE2-MUSE-994218` (`first_tok=178878`) |
| `2× B70 --tp 2` | `17,889` tok (`16K`) | **`3,909.4 tok/s`** | `4.58 s` | Exact `XE2-MUSE-994218` (`first_tok=178878`) |
| `2× B70 --pp 2` | `4,605` tok (`4K`) | **`4,151.0 tok/s`** | `1.11 s` | Exact `XE2-MUSE-994218` (`first_tok=178878`) |
| `2× B70 --pp 2` | `17,889` tok (`16K`) | **`4,793.2 tok/s`** | `3.73 s` | Exact `XE2-MUSE-994218` (`first_tok=178878`) |
| `2× B70 --pp 2` | `32,768` tok (`--bench-depth`) | **`4,756.6 tok/s`** | `6.89 s` | Clean `32K` sweep (`first_tok=153675`) |

- **Key Wave-2 default out-of-the-box optimizations:** `mg_gqa_prefill_xmx_r64_h4_bc32_d128` (`Local=512`, `32/32` SGs, `-20.8%` attention time on 4K chunk-0), bit-exact staggered B-tile load + `c0..c3`/`d0..d3` DPAS scheduling + prologue prefetch in default `exl3_dp_gemm_i8_row`, fused `mg_attn_sigmoid_gate_had128_actq_row` (default INT8 `o_proj` prep), hoisted `native_exp2`+`sincos` in `mg_qk_norm_rope_kv_bf16` (`-22%`), default INT8 g128 TP2 P2P AllReduce + CCS/BCS sliced overlap (`mg_tp2_ar_pack_i8_g128_p2p` + `mg_tp2_ar_unpack_add_i8_g128_post_pre_norm_bf16`), balanced uniform `PP=2` micro-batch chunk sizing + `CrossDevice` event pool fix for `PP=2` P2P decode, and `exl3_quad_dec_b{6,8,10}` + fused decode norm+EXL3-rot+asum (`mg_post_norm_add_pre_norm_exl3_rot_asum_bf16`, `mg_tp2_ar_p2p_post_pre_norm_exl3_rot_asum_bf16`, `mg_gqa_splitkv_s2_gate_exl3_rot_sum_bf16`).

### Real Model-Card Decode (`T=1.0, top_p=0.95, top_k=64`, `--no-think`, `XE_MUSE_SPEC_POLICY=0`, `512` tok)

| Topology | Assistant (`--dflash-k 15`) | Code (`512` tok) | Math (`512` tok) | Prose (`512` tok) |
|---|---|---:|---:|---:|
| `1× B70` | `EXL3-5.0bpw` | `90.73 tok/s` (`3.99 t/s`) | **`188.20 tok/s`** (`8.24 t/s`) | `76.47 tok/s` (`3.36 t/s`) |
| `1× B70` | `INT4` (`fractional_q4`) | `87.12 tok/s` (`3.83 t/s`) | **`183.30 tok/s`** (`7.98 t/s`) | `77.53 tok/s` (`3.41 t/s`) |
| `2× B70 --tp 2` | `EXL3-5.0bpw` | **`185.10 tok/s`** (`5.49 t/s`) | **`299.31 tok/s`** (`8.81 t/s`) | **`132.33 tok/s`** (`3.95 t/s`) |
| `2× B70 --tp 2` | `INT4` (`fractional_q4`) | `174.70 tok/s` (`5.16 t/s`) | **`311.18 tok/s`** (`9.12 t/s`) | `125.64 tok/s` (`3.75 t/s`) |

### Hardened Parity & Production Matrix
- **Hardened parity (`tests/xe_exact_parity_harness.py --family muse --full --axes spec_vs_serial`):** **`80/80` PASS (`ndiff = 0`)** — `40/40` on `1× B70` + `40/40` on `2× B70 --tp 2` (`36/36` Greedy + `44/44` real `T=1.0` sampled across both Thinking OFF and Thinking ON, 0 vacuous responses).
- **`TP=2 C=8` HTTP Continuous Batching (`--tp 2 --max-concurrent 8 --kv-quant int4`):** **`352.94 agg tok/s`** (`8/8` valid completions, `1,024` tokens in `2.90 s`, `8.85 GiB` weights + `0.74 GiB` KV/GPU).
- **`256K` Q4 KV fit (`1× B70 --max-seq 262144 --kv-quant int4`):** PASS (`15.18 GiB` weights + `1.24 GiB` Q4 KV, `3,009.3 tok/s` INT8 prefill, `XE2-MUSE-994218` exact).
- **Day-0 Native 50L Vision (`1× B70`):** PASS (`3.58 GiB` VRAM, `4,239` tokens in `1,472.2 ms` = `2,879.4 tok/s`, verbatim OCR).

---

## 9. Wave-3 Silicon-Max Default `INT8` Prefill Receipts (`1×` & `2× Arc Pro B70`)

Measured live on `Muse-Glimmer-1.5-30B-EXL3-4.0bpw` (`25.16B` dense = `50.33 GFLOP/tok`) across `1×` and `2× Intel Arc Pro B70` (`bmg_g31`, `230 W` TDP/GPU), **100% default lossless `INT8` prefill out of the box** (zero opt-in flags, zero `W4A4`/INT4 shortcuts, `ndiff = 0` bit-exact `16/16` parity across all topologies):

| Topology | Prompt | Wave-2 Default `INT8` | **Wave-3 Default `INT8`** | Gain | GPU Busy (`TS-PROFILE`) | Parity (`ndiff`) |
|---|---:|---:|---:|---:|---:|---|
| `1× B70` | `4,757` tok (`4K`) | `2,946.7 tok/s` | **`3,409.8 tok/s`** (`1,395.11 ms`) | **`+15.7%`** | **`99.90%`** (`1.33 ms` gaps) | `ndiff = 0` (`16/16`) |
| `1× B70` | `15,029` tok (`16K`) | `2,858.4 tok/s` | **`3,246.4 tok/s`** (`4,629.43 ms`) | **`+13.6%`** | `99.9%` | `ndiff = 0` (`16/16`) |
| `2× B70 --tp 2` | `4,757` tok (`4K`) | `3,909.7 tok/s` | **`5,808.7 tok/s`** (`818.95 ms`; r1 `821.32 ms / 5,791.9`) | **`+48.6%`** | **`99.06%`** (`7.68 ms` gaps) | `ndiff = 0` (`16/16`) |
| `2× B70 --tp 2` | `15,029` tok (`16K`) | `3,909.4 tok/s` | **`5,494.3 tok/s`** (`2,735.37 ms`) | **`+40.5%`** | `>99%` | `ndiff = 0` (`16/16`) |
| `2× B70 --pp 2` | `4,757` tok (`4K`) | `4,151.0 tok/s` | **`4,548.1 tok/s`** (`1,045.92 ms`) | **`+9.6%`** | — | `ndiff = 0` (`16/16`) |
| `2× B70 --pp 2` | `15,029` tok (`16K`) | `4,793.2 tok/s` | **`5,127.2 tok/s`** (`2,931.20 ms`) | **`+7.0%`** | — | `ndiff = 0` (`16/16`) |

- **Key Wave-3 default out-of-the-box optimizations:**
  1. **256-GRF row-wide QK-norm + RoPE + KV-store (`mg_qk_norm_rope_kv_bf16_row_d128`):** `0 B` SLM, `0` WG barriers, single-pass register-cached Q/K, hoisted `sincos` reused across heads (`37.8 ms -> 13.6 ms` on `1× 4K`, `0.4 us` gap — eliminates `128<->256` `STATE_COMPUTE_MODE` pipeline flushes).
  2. **2-stage early-slice overlapped TP2 AllReduce unpack + zero-wait Attn taper (`[1536, 1536, 1024, 661]` on `4K`):** early slices (`[0..3072)` Attn / `[0..3584)` MLP) unpack/norm/quantize on CCS while the final slices' BCS P2P DMA drains in parallel, collapsing MLP BCS wait to **`0.19 ms`** (`3.7 us` avg) and Attention BCS wait to **`0.70 ms`** (`13.5 us` avg), driving total TP2 GPU busy to **`99.06%`** (`7.68 ms` gaps across `3,435` launches and `104` AllReduces).
  3. **Full-strip zero-re-dequant sliced TP2 Attention & MLP + BCS-overlapped strip pre-decode:** 64B row-interleaved INT8-g128 P2P wire format (`mg_tp2_ar_pack_i8_g128_p2p` + `mg_tp2_ar_unpack_add_i8_g128_{post_pre_norm_had128_actq2,cols_post_pre_norm_had128_actq4}_bf16`), deferred `q_proj`/`gate_proj` causal slice, Layer-51 sliced MLP, and `256-GRF` `mg_attn_sigmoid_gate_had128_actq_row` & `mg_tp2_ar_pack_i8_g128_p2p` prefill launches.
  4. **EXL3 GEMM `Xhat_sum` guard (`exl3_dp_gemm_i8_row`):** restricts `exl3_load_sx8(Xhat_sum)` to `_sp == 0 && lane == 0` where it is consumed (`-6.4 ms` on `1× 4K`, bit-exact `0-ULP`, `0 B` spill dual-SKU).
- **Physical 230 W silicon roofline (`Muse-Glimmer-1.5-30B`, `50.33 GFLOP/tok`):**
  - Under sustained 230 W INT8 prefill, `Arc Pro B70` (`32` Xe2 cores) sustains **`2,083–2,200 MHz`** (`273–288 TOPS` live INT8 XMX ceiling).
  - `exl3_dp_gemm_i8_row` sustains **`229.4 TOPS` (`84.0%` of live 230 W XMX peak, including H128 + BF16 epilogue)** on `1×` and **`224 TOPS`/card (`82%`)** on `TP=2`. **Superseding `R153` + Wave 8 ceilings:** single-GEMM **`261.2 TOPS`** (`KroQ 4.0` `6656×19968 @ M=8192`), full-layer **`214–217 TOPS` = `4,575–4,644 tok/s`** @4.0 and **`193–200 TOPS` = `4,130–4,277 tok/s`** @3.0 (Wave 8 tall-K INT32 K-slicing; earlier `212.2 TOPS` / `4,537 tok/s` full-layer and `229.4 TOPS` EXL3 readings are superseded as ceilings). Empirical `bmg_g31` read-only STREAM is **`592.6–595.0 GB/s`** (`97.5–97.9%` of the `608 GB/s` pin) — use alongside `608 GB/s` as the true `M=1` denominator. Every non-GEMM prep/norm/SwiGLU/strip kernel runs at **`93–113%` of `608 GB/s` GDDR6 peak**.
  - On `16K`, `TP=2` (`5,494.3 tok/s`) now beats `PP=2` (`5,127.2 tok/s`) by **`+367 tok/s`** while simultaneously delivering **`55 tok/s`** serial decode vs `35 tok/s`.

---

## 10. Lyapunov Mixed-BPW EXL3, KV Sensitivity, Host-RAM Suffix Pool & Tier-3 NVMe

- **Lyapunov-guided mixed-BPW EXL3 quantization (`L34-L51 + L07` protection):**
  - Empirical perturbation sweeps on `Muse-Glimmer-1.5-30B` show that quantization error amplification is strongly **late-heavy** across layers `L34-L51` plus global layer `L07` (the second global NoPE layer).
  - Protecting `L34-L51` and `L07` at `5-6 bpw` while allocating `3-4 bpw` to early/mid SWA layers achieves `10-19x` lower logit KL than uniform `4.0 bpw` at the same `~4.0 bpw` average model size, with zero change to runtime kernels (`exl3_quad_dec_b{6,8,10}`).
- **Asymmetric Q4 global KV (`--kv-quant int4`) vs `L07` sensitivity:**
  - `xe-serve` stores global KV using asymmetric per-32-element scale + offset (`Q4_0_asym`), keeping `4K`/`16K` logit KL vs BF16 KV at `0.0052` / `0.0077` with `5/5` exact `64K` needle recall.
  - Empirically, holding only `L07` in BF16 cuts `16K` KL by `2.25x` (`0.00771 -> 0.00342`), confirming `L07` as the most KV-sensitive global layer, at a cost of `+0.69 GiB/card` VRAM at `524K x 4` slots and `~3%` `200K` decode overhead. Default `--kv-quant int4` keeps all 13 global layers Q4 for maximum context capacity (`524K-1M`).
- **Host-RAM shared suffix/n-gram pool & lossless tree branch fusion (`--ngram-ram-mb`, `--ngram-seed-dir`, `XE_RAM_NGRAM_PERSIST`):**
  - Default `256 MiB` lazy-grown host-RAM pool (`< 2 MiB` cold RSS; `--ngram-ram-mb 0` disables) indexes prior completed sessions and optional `--ngram-seed-dir <repo>` directories with dual 6-gram + 3-gram hash chains (`kSep` document isolation, `XENG v1` CRC32C persistence via `XE_RAM_NGRAM_PERSIST=<path>`).
  - High-confidence (`>= 8`-token) matches bypass DFlash-2 completely (`ndiff = 0`, `615-664 tok/s` across restarts on `2x B70 --tp 2` at real `T=1.0, P=0.95, K=64`); `C=5..8` continuous batching applies wave-capped copy staying within `M <= 16` L0 batch graph replay (`355+ agg tok/s` on `C=8` code-edit).
- **Vision RAM residency (`--vision-residency ram`) & Tier-3 NVMe prefix cache (`--prefix-cache-nvme-dir`):**
  - `--vision-residency ram` keeps the 50L BF16 ViT weights in pinned host RAM (`3.58 -> 0.06 GiB` VRAM on card 0, `-3.52 GiB` saved) with identical OCR output (`ndiff = 0`) and only `+~300 ms` latency on image prompts (0 ms impact on text prompts).
  - `--prefix-cache-nvme-dir <dir>` on Muse `--tp 2` multi-slot serves checkpoints `MuseRamPrefixCache` snapshots to NVMe (`XEB1` family 4, CRC32C fail-closed, image-SHA256 aware) when idle, restoring `15K` prompts across a cold server restart in **`77 ms` (`37x` TTFT reduction)** with `ndiff = 0`.
  - Run `xe-serve doctor --tp-probe` on multi-GPU hosts to verify mutual Level Zero P2P cliques, NUMA affinity, `numQueues` / BCS copy queues, and live `64 KiB` / `4 MiB` P2P latency and bandwidth.

---

## 11. Wave 7 Rocket C — `KroQ` roofline push (`R153`, commit `927ca686`; all `ndiff = 0`)

**New measured `1× Arc Pro B70` ceiling (`608 GB/s` HBM, `230 W` / `2.8 GHz`):** `KroQ 4.0` `6656×19968 @ M=8192` hit **`261.2 TOPS` sustained single-GEMM** and, after Wave 8 tall-K K-slicing, full-layer **`214–217 TOPS` = `4,575–4,644 tok/s`** @4.0 and **`193–200 TOPS` = `4,130–4,277 tok/s`** @3.0 on `Muse-30B` (`367 TOPS` nominal; supersedes the earlier `229.4 TOPS` EXL3 and `212.2 TOPS` / `4,537 tok/s` full-layer readings). Every roofline/percentage calculation on this model must use `261.2 TOPS` (single-GEMM) / `214–217 TOPS` (`4,575–4,644 tok/s`, full-layer).

### 11.1 How to spot the bottlenecks (diagnostics)

- **Big-`M` scratch-cap cliff:** sweep `M = 512, 2048, 4096, 8192`. If `tok/s` **drops** from `M=4096` (`4,056`) to `M=8192` (`2,770`), you hit a scratch cap — `a8_max_rows = 4096` < `max_prefill_chunk = 8192` — forcing repeated `ActQ` per N-strip (`xefitq_v4_launch_prefill_actq` re-runs inside the strip callback: ~`72` calls/layer instead of ~`8`) and disabling fused `silu+down` (`~19.8 GB` extra reads per 4K prompt).
- **K-dimension 2-pass fallback:** `xefitq_v4_prefill_silu_mul_had128_actq_s8` covered only `n128 = K/128 <= 16 SGs × 9 × 128 = 18,432`; Muse `I = 19,968` (`n128 = 156`) fell into the 2-pass global reread/recompute path.
- **Launch / barrier / epilogue count:** count standalone kernels + `zeCommandListAppendBarrier` per layer/chunk. `Muse` TP2 had `8` host L0 barriers/layer × `52` layers = `416` barriers/chunk; `AttnGate`, `PostAdd`, `PreNorm`, and `ActQ{2,4}` ran as separate tiny launches; `M=16` BF16 `lm_head` ran scalar `mg_bf16_gemv_f32`.

### 11.2 How they were fixed (measured wins)

| Bottleneck | Fix / symbol | Measured result (`1× B70`) |
|---|---|---|
| Big-`M` repeated `ActQ` per N-strip | `XeFitqV4RowScratch::a8_max_rows` sized to `max_prefill_chunk` (`8192`, `effective_a8_rows = min(max_rows, 8192)` on `>= 24 GiB` VRAM); hoist `ActQ` once; above cap choose strip-outer vs row-chunk-outer by traffic (`(n_strips-1)*M*2 > (n_rchunks-1)*n_tot` in `xefitq_v4_launch_linear_rows_ext`) | `down_proj` **`2.70×`** (`15.50 → 5.75 ms`) |
| `K=19,968` 2-pass `SiLU+H128+ActQ` | `XF_SILU_ACTQ_MAX10 = 10` (`16 SGs × 10 × 128 = 20,480`), 0-spill register-only 1-pass, `0 B` row SLM; 2-pass fallback only for `K > 20,480` | **`1.63×`**, `509.5 GB/s` = **`83.8%` HBM** |
| Standalone `AttnGate` + `ActQ` | `xefitq_v4_prefill_attn_sigmoid_gate_had128_actq_s8` (`A7`) | **`1.94×`** |
| Standalone `PostAdd` + `PreNorm` + `ActQ{2,4}` | `xefitq_v4_prefill_post_add_pre_norm_actq2_s8` (`A8`), `xefitq_v4_prefill_post_add_pre_norm_actq4_s8` (`A9`) | **`1.49–1.55×`**, **`-364` launches/chunk** |
| TP2 barriers + unpack/norm/ActQ | TP2 `S=2` slicing default on KroQ `M <= 4096`; `xefitq_v4_prefill_tp2_unpack_add_i8_post_pre_norm_actq2_s8` (`A10`) / `...actq4_s8` (`A11`) | `416 → 208` barriers/chunk (**`-50%`**) |
| `M=1` separate projections | Pair-fused decode `xefitq_v4_pair_dec_m1_k4` / `_k3` for `(Q,Gate)`, `(K,V)`, `(G,Up)` — **superseded as ceiling by Wave 8 packed 4-way Quad + mid-word trellis unpack (§12)** | `1.23×`, `512.2 GB/s` = `84.2%` HBM → Wave 8 **`556.5–595.4 GB/s`** (`94–100%` STREAM / `97.9%` pin) @4.0, **`420.5–456.5 GB/s`** @3.0 |
| `M=16` scalar BF16 `lm_head` | `lm_head_bf16_xmx_f32` for `M >= 2` (`M >= 2 && K % 32 == 0`) | **`28.51 → 5.14 ms` = `5.55×`**, `521.2 GB/s` = **`85.7%` HBM** |

- **Parity:** `tests/test_xefitq_v4_batch_xmx_gpu.cpp` Wave 7 Rocket C suite passes `ndiff = 0` on `K=19968` `SiLU+ActQ`, `M=5120/8192` hoist, `A7–A11`, and `M=1` pair decode; `0 B` spill on `bmg_g21` and `bmg_g31` (`kernels/build_all.sh` `xefitq_v4_prefill` kernel count `42 → 47`).
- **Rollback / A/B env flags:** `XE_MUSE_NO_BIGM_ACTQ_HOIST=1`, `XE_XF_NO_BIGM_HOIST=1`, `XE_MUSE_NO_KROQ_FUSION=1`, `XE_MUSE_NO_PAIR_TRIPLE=1`, `XE_MUSE_NO_BF16_LMHEAD_XMX=1`, `XE_MUSE_TP2_SLICES`.

---

## 12. Wave 8 — empirical STREAM ceiling, `M=1` Quad decode & tall-K INT32 K-slicing (`80adfbb9`; all `ndiff = 0`)

- **Empirical `bmg_g31` read-only STREAM ceiling:** **`592.6–595.0 GB/s`** (`256 MiB` `uint4` sweep = **`97.5–97.9%`** of the `608 GB/s` GDDR6 pin). Use this alongside `608 GB/s` as the true `M = 1` denominator (not `84.2%` of pin).
- **`M=1` decode ceiling:** mid-word 32-bit trellis unpack + 3-op folded `cubic02` (`fma(t, fma(t, c3, c1), s)`) pushes `4.0 bpw` `G+Up` to **`556.5–595.4 GB/s`** (**`94–100%` STREAM / `97.9%` of pin**) and `3.0 bpw` to **`420.5–456.5 GB/s`**, with `0` spills in 128-GRF. **Packed 4-way `M=1` Quad `Q+Gate+K+V`** (`192 WGs` = `3.0` exact waves on `bmg_g31`) + single `quad_splitk_epilogue` is **`1.12–1.13×`** faster than `2×Pair + 4×epilogues` (`76.7 → 68.5 µs` @4.0, `69.2 → 61.3 µs` @3.0). Apply whenever a layer runs multiple medium/small projections sharing 1 input.
- **Tall-K AM-GM L2 cliff law:** 32 concurrent `256×128` WGs have a wave working-set floor `>= 2048K` bytes → cliff at **`K > 13,312` on 32-core B70** (`27.3 MB` vs `24 MiB` L2) and **`K > 8,192` on 20-core B580**. Diagnosed with `K = 2048..19968` + `panel_n = {1..8}` sweep: `K = 19968` needs `39 MiB` (`> 24 MiB` B70 L2), collapsing **`248–259 TOPS` → `165–188 TOPS`**.
- **Exact INT32 tile-major K-slicing:** split `K` into `2 × 9984` slices with tile-major INT32 partials, reusing dead `d_mlp_g` (**0 extra VRAM**) and skipping the `H_128` SLM barrier on non-final slices. Recovers **`1.27×–1.53×`** on `MLP_D` (`ndiff = 0`) and lifts full 48L Muse-30B prefill to **`4,575–4,644 tok/s` (`214–217 TOPS`, `4.0 bpw`)** and **`4,130–4,277 tok/s` (`193–200 TOPS`, `3.0 bpw`)**.
- **Verified dead ends:** `panel_n = {1..8}` cannot fix the `2048K > L2` cliff; `XF_DP_STEP128` / `PF_DIST=2` regresses `-10–15%`; BF16-residual K-slicing is both less accurate AND slower than INT32 tile-major K-slicing. Earlier claims that `4.0 bpw` `M=1` tops out at `84.2%` (`512 GB/s`) or that Muse-30B prefill tops out at `4,537 tok/s` / `K=19,968` cannot be fixed without `panel_n` are superseded.


