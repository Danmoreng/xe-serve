# ADR-001: Co-Designed Speculative Drafting Architecture for `xe2-serve`

- **Status:** Accepted — Agreed with Opus 5.5
- **Date:** 2026-12-03
- **Scope:** Intel Xe2 Battlemage (`bmg_g31`, Arc Pro B60/B70), `HF-INT4-G16` checkpoints, `xe2-serve` native C++20 / Level-Zero Graph Replay runtime.
- **Labeling Convention:** Every numeric claim is tagged `[measured]` (live B70 receipt), `[arithmetic]` (exact byte/FLOP/model-config formula), `[inferred]` (derived from measured anchors), or `[guess]` (projected target prior to measurement).

---

## 1. Context, Hardware Laws & Measured Incumbents

Speculative decoding is the primary lossless throughput multiplier above Intel Arc Pro B70's sustained GDDR6 ceiling (`525 GB/s` `[measured]`). Any drafting design for `xe2-serve` must satisfy four empirical hardware & model constraints:

1. **Large-vocabulary `lm_head` tax (`DNR-003`):**
   - Gemma-4-26B-A4B (`V=262,144`, `H=2816`): BF16 `lm_head` is `1,476 MB` (`2.81 ms` `[measured]`, 30.2% of our `9.31 ms` `M=1` step at 100.0% BW).
   - Qwen3.8-27B (`V=248,320`, `H=5120`): BF16 `lm_head` is `2,543 MB` (`4.84 ms` `[arithmetic]`).
   - **Rule (`DNR-003`):** The *target* verifier `lm_head` is NEVER quantized or modified. Only the *draft* head may be quantized/vocab-trimmed because it affects proposal acceptance, never output distribution.
2. **Dense vs. Sparse-MoE verify cost & in-house incumbents:**
   - **Qwen3.8-27B (Dense/Hybrid GDN + Full Attention, `~15.6 GB` active `HF-INT4-G16`):**
     - `M=1..16` dense weight reads are bandwidth-bound (`M_ridge ~= 42` for BF16 W4A16 at `78 TFLOPS` `[arithmetic]`).
     - **In-house measured incumbents (must be cited, not ignored):**
       - `TensorFold` (1x B70, 180 W, greedy, 68-tok prompt, DFlash2 tree-15): **`115.9 tok/s` `[measured]`** (`DNR-018` control; `~5.1 tok/round` at `42 ms/round`, `docs/qwen38-27b/TENSORFOLD-B70.md`).
       - `vLLM XPU v0.31.0` + `HF-INT4-G16` target (1x B70, 230 W, model-card sampling, `results/qwen38-27b/hf-int4-g16-v2-drafters-20261130/SUMMARY.md`): native **MTP2 `57.09 tok/s` `[measured]`** beat linear DFlash2 INT4-body `K=3/5/7` (`54.52 / 53.79 / 43.31 tok/s`, chain acceptance `a = 3.35` at `K=7` `[measured]`).
   - **Gemma-4-26B-A4B (Sparse 128-Expert MoE, `top_k=8`, 25 SWA + 5 global `k_eq_v`):**
     - `xe2-serve` Phase-0 `M=1` serial decode: **`9.31 ms` (`107.41 tok/s`) `[measured]`** = `7.69 ms` fixed base (`lm_head 2.81` + `dense INT4 2.10` + `attn/norms/router/L0 2.78`) + `1.62 ms` MoE (`8` experts -> `0.2025 ms/expert`).
     - Verify cost ratio `t_verify(M) / t_verify(1)` depends strongly on unique experts `E_unique(M)` (assuming bucketed MoE deduplication `hf_moe_bucket_*` + `hf_moe_dpas_tile_bf16`):

| `M` (`B+1`) | Uniform `E_unique` (`128*(1-(15/16)^M)`) `[arithmetic]` | Uniform `t_verify` ratio `[arithmetic]` | Locality-discounted `E_unique` `[unmeasured guess]` | Locality `t_verify` ratio `[unmeasured guess]` |
|---:|---:|---:|---:|---:|
| `4` | `29.1` | `1.46x` | `18-22` | `1.25x` |
| `6` | `41.1` | `1.72x` | `26-32` | `1.44x` |
| `8` | `51.7` | `1.95x` | `34-42` | `1.64x` |
| `16` | `82.5` | `2.62x` | `60-75` | `2.32x` |

     - At deep context (`L >= 32K`), full-attention KV read grows and amortizes across all `M` verify rows, reducing `t_verify(M) / t_verify(1)` with `L`.
3. **BF16 draft bodies fail single-card capacity (`DNR-048`):** A `3.33 GB` BF16 `DFlash2` body OOMed 1x B70 across 131K/65K/36K rungs, whereas the `0.885 GB` `HF-INT4-G16` body fits (`DNR-048`).
4. **Target layer heterogeneity (per-model state contract):**

| Model Family | Layer Types | Recurrent State? | KV Layout |
|---|---|---|---|
| **Gemma-4-26B-A4B** | 25 SWA (`W=1024, D=256, Hkv=8`) + 5 Global (`D=512, Hkv=2, k_eq_v` raw) | No | 25 BF16 rings + 5 full KV |
| **Qwen3.8-27B** | Hybrid **Gated DeltaNet (GDN)** recurrent + Full Attention | **Yes (GDN)** | Recurrent state per GDN layer + full KV (`32 KiB/tok` fp8 `[measured]`) |
| **Nanbeige4.3-33B** | Pure Full Attention Dense | No | Full KV on all layers |

---

## 2. Evaluated Drafting Paradigms & Measured-Peer Policy

Rather than assuming one neural drafter wins across all models, `xe2-serve` defines a **universal zero-VRAM Tier 0** plus **measured neural peers** behind one unified `IDrafter` interface. The winning neural drafter for each model family is selected strictly by measured `a / t_step` on the frozen prompt battery:

| Paradigm | Draft Latency (1x B70) | Extra VRAM | True Conditionals? | Role in `xe2-serve` |
|---|---|---|---|---|
| **Small AR Draft LLM** (0.6B-2B) | `8-18 ms` `[inferred]` | `1.5-3.0 GiB` | Yes | **Reject** — own KV cache + `K` full steps kill B70 ROI. |
| **Tier 0: `SuffixDrafter`** (exact n-gram match) | **`<20 us` CPU `[measured]`** | **`0 B`** | Exact match | **LIVE today** (`153.2 tok/s`, `+52.2%` on Python `code_edit` `[measured]`). Token Recycling (`arXiv:2408.08696`) is a **planned** Tier-0 extension (NOT yet implemented). |
| **Peer A: Parallel Block-Diffusion (`DFlash` / `DFlash2`) + Bucketed Cost-Aware Tree** | Gemma-4: `~1.0-1.3 ms` `[guess, pending census]`; Qwen3.8 DFlash2: `~2.44 ms` BW floor `[arithmetic]`, `~2.6-2.9 ms` `[inferred]` | Qwen3.8: **`~1.54 GB`** `[arithmetic from BUILD.json]` | DFlash v1: marginals; **DFlash2: first-order transition lattice `q(c\|parent)`** | **Primary target for Qwen3.8 & Gemma-4** (checkpoints exist today: `dflash2_hfg16`, `z-lab/gemma-4-26B-A4B-it-DFlash`). |
| **Peer B: `EAGLE-3`** (`arXiv:2503.04398`) | 1-layer H=2816 + 49 MB head: `~0.2-0.3 ms/step -> ~1.0-1.5 ms` for `K=5` `[inferred]` | `~0.3-0.5 GiB` | **Yes (full conditional tree)** | **Measured peer** — comparable draft latency to DFlash on Gemma-4 with true conditional probabilities; benchmark head-to-head whenever a checkpoint exists. |
| **Peer C: Native `MTP`** (`MTP1..4`) | `~2-4 ms` `[inferred]` | `~0.2-0.5 GiB` | Yes | **Measured peer** — already beat linear DFlash2 on vLLM Qwen3.8 sampled (`57.09` vs `54.52 tok/s` `[measured]`); watch `DNR-001` on MoE short prompts. |
| **Peer D: Target-Independent Parallel (`PARD`-class)** | Low | Moderate | Partial | Candidate fallback for models lacking DFlash/EAGLE-3/MTP (exact PARD-2 mechanics to be verified from source before implementation). |
| **`MoE-Spec` expert dropping** | N/A | N/A | N/A | **REJECT** — dropping target experts during verification is lossy and violates `DNR-003`. |

---

## 3. Core Architectural Decisions (R1-R10)

### 3.1 Exact Lossless Verification Rule (R1)
1. **Trees at `T > 0` MUST use Target-Sample Matching with Position-Keyed Gumbel Noise (NOT Leviathan `min(1, p/q)`):**
   - Because best-first trees built from marginals or transition-lattice scores are *selected* rather than *sampled from `q`*, applying Leviathan/Chen `min(1, p/q)` on a fixed tree biases the output distribution!
   - Instead, at every node along the verified path:
     1. Compute the final target distribution `p(. | path)` in fp32 (applying temperature, top-k/top-p/min-p, and any history-dependent penalties using **this branch's own path history**).
     2. Draw `y ~ p(. | path)` using deterministic **position-keyed Gumbel noise** `G(seed, absolute_pos)` (matching vLLM's `gumbel_sample` with `positions + 1`, `speculator.py:338`; serial decode MUST use the identical `G(seed, absolute_pos)`!).
     3. If `y` equals one of the node's draft children `c in S`, accept `c` and descend; otherwise emit `y` and terminate the round.
   - **Properties:** (a) **100% lossless** without needing `q` at all; (b) achieves acceptance `P_p(S)`, the theoretical maximum for any fixed child set `S`; (c) guarantees **token-for-token `drafted == serial` at `T > 0` with a fixed seed**!
2. **Sampled Linear Chains (`min(1, p/q)` only when explicitly sampling chains):**
   - Permitted ONLY when draft tokens are genuinely sampled from `q`, where `q` is the exact post-`id_map`, post-top-16, post-temperature, post-softcap distribution, and residual `max(0, p - q)` is computed in fp32 with fallback to `p` on underflow.
   - Reduced 32K draft vocab (`q(x) = 0` outside `id_map`) is mathematically lossless under BOTH rules (for target-sample matching `q` is unused; for chain `min(1, p/q)`, the residual supplies `p(x)`).

### 3.2 Batch-Invariant Numerics & Greedy Parity (`DNR-017`, R2)
- Per `DNR-017`, speculative verification can diverge from serial greedy if batch padding changes GEMM or attention reduction order.
- **Contract:** Every target decode/verify kernel (`M in {1, 2, 4, 6, 8, 12, 16}`) MUST keep per-row K-reduction and attention accumulation order invariant to `M` (row-independent slicing, as in TensorFold), OR serial baseline is explicitly validated against the identical verify kernel at `M=1`. Both greedy (`T=0`) and fixed-seed sampled (`T>0`) parity are mandatory release gates.

### 3.3 Scratch-Staged Tree KV, Depth-Based Positions, Race-Free Compaction & GDN Rollback (R3)
1. **Scratch-Staged Tree K/V (prevents Gemma-4 SWA ring corruption):**
   - Never write speculative tree nodes directly into Gemma-4's `W=1024` sliding ring! Writing node `i` to `(base_pos + i) % W` would evict `base_pos + i - W`, which is still live for shallower tree nodes in the same round and for the next query after rejection.
   - **Design:** Every attention layer maintains a tiny **`16`-slot tree KV scratch buffer** (`16 * Hkv * D * 2 B * 2` for separate K and V, or `16 * Hkv * D * 2 B` single-tensor `u` on `k_eq_v` global layers per ADR-003). During tree verify, all `M <= 16` nodes write K/V into scratch slots `0..M-1`; verify attention reads `(committed ring/linear KV)` union `(scratch slots selected by uint16_t ancestor_mask[node])`.
2. **Depth-Based Positions & Windows:**
   - Each tree node `i` has `depth[i]` (`depth[0] = 0` for root anchor; siblings share `depth`). Its RoPE position is `pos = base_pos + depth[i]` and its SWA window start is `max(0, base_pos + depth[i] + 1 - W)`, NEVER `base_pos + node_index`.
3. **Race-Free KV Commit & Target Feature Tap Gathering:**
   - After verification accepts `a` nodes `[n_0, n_1, ..., n_{a-1}]` (where `n_0 = 0` and `depth = 0..a-1`), a dedicated commit kernel copies ONLY scratch slots `n_0..n_{a-1}` into committed KV slots `(base_pos + d)` (mod `ring_cap` on SWA) — **zero read/write overlap, 100% race-free!**
   - Target hidden-state taps for DFlash/DFlash2 are **gathered by accepted node indices `[n_0..n_{a-1}]`** (never "first `a` rows"). Draft-block K/V is never committed into the drafter's 2,048-entry sliding ring.
4. **Qwen3.8-27B GDN Recurrent Tree State & Rollback (Zero-2.4 GB-Write On-Chip / Recompute Design):**
   - For hybrid GDN layers, an attention ancestor mask does NOT branch recurrent state.
   - **Exact GDN state cost (`Qwen3.8-27B-HF-INT4-G16-BC/config.json`: 48 GDN layers, 48 value heads, `128x128` head dims, `mamba_ssm_dtype=float32`):**
     - One full GDN state across 48 layers = `48 * 48 * 128 * 128 * 4 B ~= 151 MB` `[arithmetic]`.
     - Materializing `state_scratch[0..15]` in GDDR6 would write `~2.4 GB` (`~4.6 ms` write + `~4.6 ms` parent reads = `~9 ms`, ~30% of a Qwen3.8 step `[arithmetic]`). **Therefore, we explicitly REJECT full GDDR6 `state_scratch[0..15]`!**
   - **Adopted Design (On-Chip SLM Tree Walk + Accepted-Path Recompute Commit):**
     1. Each head's GDN state is `128 * 128 * 4 B = 64 KB` `[arithmetic]`, which fits inside **half of one Xe2 core's `128 KB` SLM**!
     2. During tree verify, 1 WG per `(layer, head)` loads the committed `64 KB` head state ONCE into SLM, walks the `<= 16`-node tree (computing per-node outputs `y[node]` using on-chip rank-1 / chunkwise updates and lightweight saved `(q, k, v, g, beta)` per node — `<1 MB` total), and writes ONLY `y[node]` to GDDR6 (**zero intermediate state traffic to GDDR6!**).
     3. After verification commits the accepted path `[n_0 .. n_{a-1}]`, a single commit kernel updates the committed `151 MB` GDN state ONCE along the accepted path using the saved `(q, k, v, g, beta)` (`151 MB` read + `151 MB` write ~= **`~0.6 ms` `[arithmetic]`**, `15x` cheaper than materializing 16 states!).

### 3.4 DFlash2 Actual Architecture, Byte Budget & Cheap Wins (R4, R10)
Verified directly against `dflash2_hfg16/config.json`, `BUILD.json`, `qwen3_dflash2.py`, and `speculator.py`:
- **Transition lattice (not independent marginals!):** DFlash2 computes `score[i, prev, c] = unary[i, c] + (pred[prev] (x) W*h[i]) . succ[c]` over top-16 candidates per position, walked by `_selector_walk_kernel`. This provides **first-order conditional scores `q(c | parent)`** directly!
- **Structural bounds:** `block_size = 8` -> max draft depth = `block_size - 1 = 7`, branching `<= 16` per node (`B = 8..15` is **tree width + depth <= 7**, not depth 15!). Includes `conv_kernel_size = 2` with `block_size = 8` positional resets and a 5-layer sliding draft KV (`window = 2048`, `41.9 MB`).
- **Exact Qwen3.8-27B DFlash2 byte & VRAM accounting `[arithmetic from BUILD.json]`:**
  - Per-round read: `885.4 MB` INT4 body + `262.1 MB` BF16 `fc` + `89.3 MB` reduced INT4 head + `41.9 MB` draft sliding KV + `2.6 MB` hidden_proj = **`~1,281 MB` -> `2.44 ms` at 100% BW `[arithmetic]`** (`~2.6-2.9 ms` realistic `[inferred]`).
  - Total drafter VRAM: `885.4 + 519.6 (BF16 rest: fc + codebooks) + 89.5 (head) + 41.9 (draft KV)` = **`~1.54 GB` `[arithmetic]`**.
- **Two mandatory cheap optimizations:**
  1. **Quantize `fc` (`25,600 -> 5,120`, Hadamard-compatible) to `HF-INT4-G16`:** cuts `262.1 MB -> ~70 MB`, saving **`~0.37 ms/round` `[arithmetic]`** and `~192 MB` VRAM.
  2. **Trim `successor_codebook` to `id_map` rows** (while keeping `predecessor_codebook` full-vocab because the anchor token can be any committed token!).
- **Gemma-4 reduced INT4 draft head (`32,768` rows, `H=2816`):** `q 46.14 + u 2.88 + d 0.13` = **`49.15 MB -> 0.094 ms` `[arithmetic]`** (apply Gemma-4 `final_logit_softcapping = 30.0` in the draft head whenever `q` probabilities are used).
- **`z-lab/gemma-4-26B-A4B-it-DFlash` verified `DNR-014` tensor census (pulled live from `config.json` + `model.safetensors` header on 2026-12-03):**
  - 58 tensors total, **`429,689,088` params (`859.38 MB` BF16)**; `429,654,016` quantizable linear params (**99.992%**, ALL `K in {2816, 4096, 5632, 16896}` are multiples of 128 -> `Had128`!).
  - Architecture: `DFlashDraftModel`, 5 layers (`4` sliding `W=2048` + `1` full), `H=2816`, `I=5632` (`silu`), `32Q / 8KV`, `D=128`, `rope_theta=1e6`, `block_size=16`, `mask_token_id=4`, `final_logit_softcapping=30.0`, **`target_layer_ids = [1, 6, 11, 17, 22, 27]`** (6 taps -> `fc.weight [2816, 16896]`).
  - Exact `HF-INT4-G16` footprint (body + `fc` quantized): **`241.68 MB` (`0.46 ms` BW floor `[arithmetic]`)** + `49.15 MB` 32K reduced draft head (`0.094 ms`) = **`290.8 MB` total (`0.55 ms` weight read floor `[arithmetic]`)**!

### 3.5 Bucketed Cost-Aware Tree Selection (`CaDDTree` Adapted for Level-Zero Graph Replay, R5)
Because Level-Zero Graph Replay uses **7 discrete canonical verify buckets** `M = B + 1 in {1, 2, 4, 6, 8, 12, 16}`, the verification cost `C_verify(M)` is a **step function**, NOT affine — therefore `E[acc(B)] / (t_draft + C_verify(B+1))` is **NOT unimodal**!
- **Exact 7-bucket selection (replaces unimodal early stop):**
  1. Run the best-first heap (using DFlash2 transition-lattice conditional scores, or DFlash v1 marginals scaled by an online per-depth/per-tier calibration EWMA) up to `B_max = 15`.
  2. Evaluate the candidate sizes across the **7 canonical buckets** (`M_bucket in {1, 2, 4, 6, 8, 12, 16}`): for dense targets where weight reads are flat inside a bucket, fill the bucket to capacity; for Sparse MoE targets where padded rows route to the inert sentinel expert so `E_unique` scales with `M_live` (not `M_bucket`), key `C_verify_ewma` on `(M_bucket, M_live, shape, L)` (evaluating all `B in [0..15]` in `<20 us` CPU and picking `B* = argmax_B E_cal[acc(Tree_B)] / (t_draft + C_verify_ewma(M_bucket(B+1), B+1, shape, L))`).
  3. **Online EWMA cost & acceptance calibration (replaces synthetic startup probing):** Continuously track (a) empirical acceptance ratio per `(depth, tier)` to correct marginal miscalibration, and (b) empirical verify latency (and unique MoE experts) per `(bucket, tree_shape)` on real traffic!
- **Inert Padding Rows (mandatory for Graph Replay safety):**
  - If a tree has fewer live nodes than its graph bucket `M`, padded rows MUST be 100% inert:
    - Attention: self-only key mask (or explicit zero output) -> **never NaN softmax**.
    - MoE router: forced sentinel expert ID `-1` (routed to out-of-range bucket `E` and skipped by `hf_moe_dpas_tile`!) -> **zero wasted expert reads, zero garbage IDs**.
    - KV scratch write & `lm_head` sampling: masked out by live-node count `M_live` passed via device buffer.
  - All dynamic per-round parameters (`L`, `base_pos`, `M_live`, `depth[16]`, `ancestor_mask[16]`, `parent[16]`) live in **device buffers updated via pinned H2D inside the recorded Graph Replay command list** — never baked as kernel arguments!

### 3.6 Clean `IDrafter` Interface (R8, R9)
- Rewrite `src/drafter.hpp` so `IDrafter` owns single-source-of-truth state via `ingest(committed_tokens)` (removing duplicate `history` param), returns a structured `DraftTree` (`tokens[16]`, `parent[16]`, `depth[16]`, `score[16]`, `num_nodes`, `tier_id`), and exposes `on_verify_result(const VerifyFeedback&)` (for online EWMA updates and future `DFlow`/`DFly` rejected-state reuse). Verify exact token equality on 64-bit suffix hash hits.

---

## 4. Honest Targets vs. Measured Incumbents (1x B70, 230 W, Lossless)

| Target Model & Mode | Undrafted `xe2-serve` | Incumbent Baseline | Drafter Configuration | Target Speed (Greedy `T=0`) | Target Speed (Card Sampling `T>0`) |
|---|---|---|---|---|---|
| **Gemma-4-26B-A4B** (`0K`, `code_edit`) | `100.7 tok/s` `[measured]` | vLLM BF16 `92.2` `[measured]` | Tier-0 `Suffix4` (live) | **`153.2 tok/s` `[measured]`** (`+52.2%`; bucketed-MoE delta TBD) | TBD `[measured after sampling]` |
| **Gemma-4-26B-A4B** (`0K`, general) | `107.4 tok/s` `[measured]` | vLLM BF16 `92.2` `[measured]` | DFlash (`DNR-014` census TBD) + 7-bucket tree (`M=4..8`) | `160-210 tok/s` `[guess]` | `140-185 tok/s` `[guess]` |
| **Qwen3.8-27B** (`0K`, Dense/GDN) | `~32-34 tok/s` `[inferred]` | TensorFold greedy tree-15 **`115.9` @ 180W** `[measured]`; vLLM MTP2 sampled **`57.09`** `[measured]` | `dflash2_hfg16` + INT4 `fc` + 7-bucket tree (`M<=16`) vs Native MTP peer | `125-155 tok/s` `[guess]` (`a~=4.5-5.5`) | `105-125 tok/s` `[guess]` (`a~=3.8-4.2`) |

---

## 5. Mandatory Release Gates

1. **Exact greedy parity (`T=0`):** 100% token-for-token `drafted == serial` across factual, math, `code_edit`, JSON, and long-context prompts with `--stop-on-eos`.
2. **Exact fixed-seed sampled parity (`T>0`):** 100% token-for-token `drafted == serial` under target-sample matching with identical position-keyed Gumbel seed!
3. **Model-card sampling qualification (`n >= 3` seeds, `>= 128` out tokens):** Report `a`, `t_draft`, `t_verify`, `E_unique` (for MoE), 3-way precision `(W/A/KV)`, and sustained `tok/s` against undrafted `xe2-serve` and the named incumbent.
4. **Zero-spill `ocloc` gate:** `Spills found: []` on `bmg_g31` for every tree-attention, GDN-tree, and draft kernel.
5. **Graceful degradation:** If a drafter fails to beat `M=1` at any cell, the 7-bucket selector automatically picks `B=0` (`M=1` Graph Replay, zero regression) and closed arms are logged in `DO-NOT-REPEAT.md`.
