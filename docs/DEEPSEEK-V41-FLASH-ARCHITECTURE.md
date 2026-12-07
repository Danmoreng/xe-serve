# DeepSeek-V4.1-Flash on xe-serve: architecture, memory budget and plan

Status: design blueprint. No DeepSeek-V4.1-Flash code exists in xe-serve yet. Every number below is labeled **given** (published by the model authors), **derived** (computed here from the published config), **assumed** (an input we chose), **measured** (a receipt exists) or **not measured**.

## 1. Readiness

| Goal | Ready today | Still missing |
|---|---|---|
| Blog or study post | Parameter, memory and bandwidth model below (derived; it reproduces the published 552B / 196B / 16B figures) | Any run of the real checkpoint |
| Upstream PR | MoE pieces: router for E ≤ 512 / top_k ≤ 16, bucket histogram for E = 512, top_k-parameterized reducers (all in this branch, 0-spill on `bmg_g21` and `bmg_g31`) | mHC, CSA2 attention, Engram, MXFP4 tile, loader |
| Production route | None | Everything in section 6; about 280 engineer-hours (assumed, items A to J) before a first end-to-end token |
| Paper | Closed-form tier model (section 5) | Measured hit rates on real routing traces; a stranger-reproducible run |

Immediate wins (usable now): the budget calculator numbers in section 3 tell you what hardware fits the model before anyone downloads 466 GiB. The E = 512 bucket fix and the generic router also serve Qwen3.8-Flash-Next.
Strategic wins (months): TP=2 expert sharding, layer-major prefill and CPU-in-place experts decide whether a 552B model is usable (5-15 tok/s class) or not (1-3 tok/s class) on one or two 32 GB cards.

## 2. What the model is (premise corrections)

The task brief called the model "MLA + DSA + mHC". The released config says otherwise. Read from the published `config.json` (**given**) and the tensor shapes in a local llama.cpp `deepseek41` implementation (**given**, second source):

| Item | Value | Consequence |
|---|---|---|
| Layers | 40 (2 SWA-only, 18 with compress ratio 2, 20 with ratio 1) | KV source layers are 2, 8, 14, 20 only |
| Hidden size H | 5120; 4 mHC streams (`hc_mult`), Sinkhorn 20 iterations | mHC state is 20,480 wide per token |
| Attention | 64 query heads, **1 KV head, head_dim 512**, `q_lora_rank` 1280, grouped output (8 groups, `o_lora_rank` 1024), sliding window 128, attention sinks | **Not MLA.** There is no `kv_b` up-projection, so no "absorbed matmul" kernel is needed. It is MQA with a 512-wide shared K/V vector |
| Sparse selection | Indexer with 32 heads x 128 dim, `index_topk` 512, candidate pre-selection (blocks of 8, top 2048) on layer 20 | **Not DSA's Lightning Indexer.** Closer to the existing QSA indexer path (`qwen4_qsa_*`), at head_dim 512 |
| MoE | 384 routed experts, top 6, 1 shared expert, `moe_intermediate_size` 2304, `sqrtsoftplus` score, `noaux_tc` bias, scale 1.5, `swiglu_limit` 10 | New score function; experts are 35.39M params each |
| Engram | Layers 1 and 14; 8 heads x head_dim 256; n-gram orders 2, 3, 4; 384.0M rows per layer; compressed vocab 99,092 | 196.61B params of pure lookup tables; hash is the Qwen-style PLE n-gram hash with `ngram_size` 4 |
| Weights as released | FP8 e4m3 dense (32x32 ue8m0 blocks), FP4 experts, FP8 Engram rows (e8m0 per 32) | Xe2 has no FP8/FP4 DPAS: decode in registers |
| Context | 1,048,576, YaRN factor 16 from 65,536 | KV is tiny (section 3) |
| Drafter | `dspark` block size 5, 128 routed experts, top 3 | Later phase |

Cross-check (**derived**, `dsv41_budget` arithmetic from the tensor shapes): routed experts 543.58B + dense 8.43B = **552.01B** (published 552B); Engram 384,006,168 + 384,016,682 rows x 256 = **196.61B** (published 196B); active per decoded token 7.77B dense + 8.49B routed = **16.26B** (published 16B). The match is the evidence that the shapes above are read correctly.

## 3. Memory budget

### 3.1 Weights

| Component | Params | As released | After conversion (assumed target) |
|---|---:|---:|---:|
| Routed experts (15,360 experts) | 543.58B | 268.9 GiB (MXFP4, 17.93 MiB/expert) | 206.0 GiB at 3.255 bpw (XeBit3 class, 13.73 MiB/expert); 229.1 GiB at 3.62 bpw |
| Dense (attention, shared expert, HC, indexer, heads, embeddings) | 8.43B | 7.86 GiB (FP8) | 7.86 GiB (keep FP8, decode in registers) |
| Engram tables (2 layers) | 196.61B | 188.8 GiB (FP8) | 91.6 GiB (4-bit codebook, `LM4` class) |
| **Total on disk** | | **465.6 GiB** | **305.5 GiB** |

The native release does not fit a 400 GB disk. The converted set does. Converting FP4 experts to a 3.255-bpw format is a second quantization of already-quantized weights: quality is **not measured** and needs the per-item KL gate in `docs/BENCHMARK-FORMAT.md` section 11 before any claim. Keeping native MXFP4 costs 4.25 bpw and gives exact weights.

### 3.2 KV cache: MQA-512 with compression versus GQA

Only four layers own growing global KV (2, 8, 14 at ratio 2; 20 at ratio 1). The other layers read those caches. Every layer also keeps a 128-token sliding window.

| Item | Per token | At 262,144 ctx | At 1,048,576 ctx |
|---|---:|---:|---:|
| Global KV, BF16 (3 x 512/2 + 512 = 1,280 elements) | 2.50 KiB | 0.62 GiB | 2.50 GiB |
| Indexer keys, BF16 (3 x 128/2 + 5 x 128 = 832 elements) | 1.63 KiB | 0.41 GiB | 1.63 GiB |
| Sliding windows (40 layers x 128 x 512, BF16) | 5.00 MiB per sequence | same | same |
| Reference: GQA, 8 KV heads x 128, 40 layers, BF16 | 160 KiB | 40 GiB | 160 GiB |

A public calculator lists 3.125 KiB per token for the growing cache (given). Our 2.50 to 4.13 KiB band contains it; the exact split (indexer dtype) is **not verified**. KV is about 1 percent of the weight budget even at 1M context (4.1 GiB against 305 GiB), so the memory fight is entirely about experts.

### 3.3 Per-card VRAM plan (assumed; usable 30.3 GiB per B70)

| Item | 1x B70 | 2x B70 (TP=2, per card) |
|---|---:|---:|
| Dense weights, FP8 | 7.86 GiB | 3.93 GiB |
| KV (256K) + scratch + Engram projections (0.3 GiB each) | 3.0 GiB | 2.25 GiB |
| **Expert pool** | **19.4 GiB** (1,447 experts at 13.73 MiB) | **24.1 GiB** (48.2 GiB pooled, 3,595 experts) |

### 3.4 Engram versus routed experts: where the bytes go

| Per decoded token | Bytes | Pattern |
|---|---:|---|
| Engram: 2 layers x 3 orders x 8 heads = 48 rows x 264 B | 12.4 KiB useful, 192 KiB at 4 KiB `O_DIRECT` granularity | random reads, **depend only on token ids** (prefetchable the moment the token is sampled) |
| Routed experts: 40 layers x 6 = 240 expert reads | 3.22 GiB (3.255 bpw), 4.20 GiB (MXFP4) | large sequential reads |
| Dense weights, FP8 | 7.24 GiB | always resident |

Engram carries 26 percent of all parameters (196.6B of 748.6B) and costs about 17,500 times fewer bytes per token than the experts (**derived**, 3.22 GiB versus 192 KiB). It streams from NVMe with a small RAM row cache and never needs RAM residency: 960 random 4 KiB reads per second at 20 tok/s. Experts are the whole problem.

## 4. Kernel inventory

### 4.1 Reused as is

| Piece | Where | Note |
|---|---|---|
| MoE W4A8 / W3A8 / INT8 DPAS tiles, bucket scan, scatter, gather | `qwen4_moe_kernels.cl` | `qwen4_moe_bucket_slm` now safe to E = 512 (this branch); E = 384 fits |
| Generic router `qwen4_router_topk_from_logits_gen` | `qwen4_ops.cl` | E ≤ 512, top_k ≤ 16, so E = 384 / top_k = 6 fits; needs a score-function prologue (below) |
| top_k-parameterized reducers (`x4/x3_down_red_prerot(_sh)`, `qwen4_i8_moe_decode`, `qwen4_moe_reduce_add_shared_bf16`) | this branch | one subgroup per routed expert: top_k = 6 is 96 threads |
| `MoeResidency`, `MoeHostTier`, `--moe-cache-policy global` | host code (Track B v2) | 3-tier planner: GPU slots, pinned host mirror, checkpoint pread |
| INT8 / FP8-in-register linear kernels pattern, L0 runtime, graph recording, HTTP and sampler stack | `qwen4_i8_tiers.cl`, `src/` | FP8 e4m3 needs a decode variant |
| n-gram table reader with `O_DIRECT` and row cache, header v2 | `src/qwen4_ngram.hpp` | head_dim 128 and orders 2-3 only today |

One limit to know: `qwen4_moe_silu_actq8_had128` handles at most 16 subgroups, so I = 2304 (18 blocks of 128) takes the unfused path on one card. Under TP=2 the shard is I = 1152 (9 blocks) and fits.

### 4.2 Extended

| Piece | Change |
|---|---|
| Router | add `sqrtsoftplus` scoring, `noaux_tc` selection by score + bias but weights from raw score, `norm_topk_prob`, scale 1.5, no sigmoid gate on the shared expert |
| Engram table | row = 256 wide: store each head as two adjacent 128-wide rows (existing format, one 260-byte contiguous read); orders 2, 3, 4 (`ngram_size` 4); compressed-token map and per-layer primes from the converter; header v3 |
| `qwen4_qsa_*` indexer, top-512, sparse attention | head_dim 256 to 512 specialization; 0-spill is the risk (q tile is 64 heads x 512) |
| HC chain | mix width 24 (`(2 + 4) x 4`, assumed from the mHC definition, not read from a tensor) instead of the Qwen low-rank form; reuse the generic combine kernel from this branch for the 4 x 5120 state |

### 4.3 New Xe2 kernels

| Kernel | What it does |
|---|---|
| mHC Sinkhorn mix | linear 20,480 to 24, exp, 20 Sinkhorn iterations on the 4x4 residual matrix, pre/post/residual combine. Small, latency-bound |
| CSA2 compressors | ratio 2: gated pairwise compression of K/V with learned positional bias and a carried partial-block state; ratio 1: pass-through |
| Sparse MQA-512 attention | 64 heads share one KV head; per token reads (512 selected + 128 window) x 512 x 2 B = 0.66 MB per layer (26 MB per token total): attention is not bandwidth-bound; correctness and register pressure are the work |
| Grouped output projection | 8 groups, 4096 to 1024 each, then 8192 to 5120 |
| MXFP4 W4A8 tile | 4-bit index to int8 (value x 2, exact: e2m1 values {0, 1, 2, 3, 4, 6, 8, 12} / 2) via a 16-entry lookup in registers, s8 x s8 DPAS, one e8m0 scale per 32 along K applied to the int32 partial sum. Exact weights at 0.53 B per parameter |
| FP8 e4m3 linear | in-register decode feeding the W8A16 path |
| Engram forward | `engram_kv` GEMM (6144 to 25,600), gate (H to 4), injection into the four streams |
| `swiglu_limit` clamp | 10.0 clamp in the SiLU-and-multiply of experts and shared expert |

**Not needed:** MLA absorbed matmul and a DSA Lightning Indexer. The brief's list assumed a different model.

## 5. Head-to-head against XeStrata

### 5.1 What is known about XeStrata

- Layer-split pipeline (`--layer-split`, `--pipeline-windows`), an expert pool that can place experts in the second card's VRAM over peer access (`--peer-vram-experts-gb`), CPU experts on AVX2 for RAM-resident misses, a host synchronization per MoE layer (cookbook `docs/hy4-flash/HY4-FLASH-STRATA-SYCL.md`, the patched build).
- **Measured, resident:** Qwen3.8-Flash-Next IQ3: 86.7 tok/s C1, every expert VRAM-resident (24,576 of 24,576 slots). This says nothing about out-of-core behavior.
- **Measured, out-of-core analog:** Hy4-Flash on two B70: 12,151 of 21,504 experts on GPU, the rest in RAM, decode 17.5 to 18.6 tok/s and prefill 240 to 253 tok/s at C1. The cookbook traces the decode gap to a host wait on every MoE layer (DNR-043/044: the expert GEMM and the CPU-expert path are bandwidth-bound, not math-bound).
- **XeStrata cannot serve DeepSeek-V4.1-Flash today** (**not verified**: no pack, no CSA2/mHC kernels in anything we have seen). All XeStrata rows below are a projection of its architecture onto this model, not a measurement. DNR-012 shows it refusing unported geometries.

### 5.2 Inputs (all assumed unless marked)

PCIe H2D pinned 14.3 GB/s per card (measured, Gen4 x8 link); HBM 521 GB/s sustained (measured class); NVMe 3.5 / 7 / 12 GB/s by generation (spec, not measured); DDR4-3200 dual channel 51.2 GB/s peak with 70 percent sustained for CPU experts (assumed); routing uniform over experts (pessimistic: real routing is skewed and raises hit rates; the "2x skew" column halves the cold-miss rate as a sensitivity, not a measurement); 2 ms per-token launch and sync allowance (assumed). Experts at 3.255 bpw. Tier hit fractions equal capacity fractions: VRAM pool, then RAM (host RAM minus 16 GiB), then NVMe.

Model: `t_token = t_dense + t_vram + t_ram + t_nvme`, each term bytes over bandwidth. Plain reading: a decoded token needs 240 expert reads; each one comes from the fastest tier that holds it, and the slowest tier dominates.

### 5.3 Executive table (decode, C1, 3.255-bpw experts, uniform routing, serial-sum model)

| Hardware | Tier hits VRAM / RAM / NVMe | xe-serve | XeStrata (projected) | Reading |
|---|---|---:|---:|---|
| 1x B70, 64 GB RAM, NVMe 3.5 | 9.4 / 23.3 / 67.3 % | 1.36 tok/s (2.63 skew 2x) | 1.43 (CPU-in-place) | NVMe-bound; both engines about the same |
| 1x B70, 128 GB RAM, NVMe 7 | 9.4 / 54.4 / 36.2 % | 3.05 (5.70) | 4.28 | CPU-in-place wins: RAM-resident misses at DDR speed beat one PCIe link |
| 2x B70 TP=2, 128 GB RAM, NVMe 7 | 23.4 / 54.4 / 22.2 % | **5.39** (10.08) | 3.85 PCIe only; 6.04 with CPU experts | TP=2 beats a pipeline that uses one link at a time; CPU experts then pass it |
| 2x B70 TP=2, 256 GB RAM, NVMe 12 | 23.4 / 76.6 / 0 % | **9.73** (17.31) | 4.91 PCIe only; 14.03 with CPU experts | same ordering; all misses are RAM-resident |

Native MXFP4 experts (269 GiB) cut every row by 25 to 45 percent: 2.97 tok/s on 2x B70 / 128 GB and 7.16 tok/s on 2x B70 / 256 GB (serial model).

What the arithmetic supports:

1. **TP=2 expert sharding beats a layer-split pipeline on decode when both move experts over PCIe.** Splitting every expert across both cards keeps both links busy at once (28.6 GB/s) and halves the dense read per card. A layer split at C1 keeps one card, one link, active at a time (14.3 GB/s). Result: 5.39 versus 3.85 tok/s on 128 GB, 9.73 versus 4.91 on 256 GB.
2. **That advantage disappears if XeStrata executes RAM-resident experts on the CPU.** CPU-in-place reads DDR (about 36 GB/s assumed) in parallel with one PCIe link, which exceeds two PCIe links. The projection gives XeStrata 6.04 and 14.03 tok/s in the same rows. xe-serve has no CPU-expert path today. Closing this is roadmap item I (section 6). The 70 percent DDR figure is an assumption and the AVX2 kernel speed is **not measured**; if the CPU path reaches only 50 percent of DDR peak the 256 GB row falls to about 12 tok/s, still above xe-serve's 9.73.
3. **Prefill is where xe-serve has a structural option XeStrata is not known to have: layer-major prefill.** Any prompt of 512 or more tokens touches essentially every expert in every layer (384 x (1 - (1 - 6/384)^512) is 99.9 percent of experts). Chunked prefill therefore re-reads the entire cold expert set once per chunk. Layer-major prefill runs all prompt tokens through layer l before layer l + 1, so the cold set is read once per prompt.

| 2x B70, 3.255-bpw experts, compute 76 TFLOPS effective per card (assumed) | Tokens | Chunked (1024) | Layer-major | Ratio |
|---|---:|---:|---:|---:|
| 128 GB RAM, NVMe 7 | 32,768 | 359 s (91 tok/s) | 11.2 s (2,920 tok/s) | 32x |
| 256 GB RAM, NVMe 12 | 32,768 | 190 s (173 tok/s) | 7.0 s (4,674 tok/s) | 27x |
| 256 GB RAM, NVMe 12 | 131,072 | 758 s | 28.0 s (compute-bound) | 27x |

   Layer-major prefill is **proposed, not implemented** (it is the spec'd "best new idea" from the 2026-12 design review). It needs all prompt activations at each layer boundary: 4 streams x 5120 x 2 B = 40 KiB per token, 1.25 GiB at 32K tokens. The chunked column is xe-serve's own current behavior class, not XeStrata's; XeStrata's out-of-core prefill on this geometry is **not measured**.
4. **Global decode LRU** (shipped as `--moe-cache-policy global`, single card) lets hot experts of any layer occupy the pool. It raises the VRAM hit rate above the capacity fraction used in the table. The table does not credit it (uniform routing), so every xe-serve row is conservative by that amount.

What would falsify this section: a measured per-layer routing trace showing hit rates near the capacity fraction (then skew gives no help and only bandwidth matters); a CPU-expert kernel in xe-serve that reaches DDR speed (then the xe-serve rows rise to the XeStrata CPU rows); a measured XeStrata out-of-core prefill that is not chunk-bound.

## 6. Roadmap (estimates are guesses, in engineer-hours)

The milestones are ordered by dependency and carry no release number or date. An item counts as done only when its check passes.

| Item | Work | Hours | Milestone |
|---|---|---:|---|
| A | Loader and `inspect` support, fail-closed on every unported feature; tensor-format census (DNR-014); FP8 block scales; budget planner CLI | 12 | M1 Groundwork |
| B | Engram table builder and reader: row width 256, orders 2-4, token map, primes, header v3, LM4 conversion; golden test against the llama.cpp hash | 20 | M1 Groundwork |
| C | Engram forward kernels (`engram_kv`, gate, injection) | 10 | M2 Kernels |
| D | mHC Sinkhorn kernels with 0-spill gate on both targets | 14 | M2 Kernels |
| F | Router scoring variant (6), MXFP4 exact W4A8 tile for decode and prefill (30), `swiglu_limit` (2), subgroup limit for I = 2304 (4) | 42 | M2 Kernels |
| E | CSA2: compressors, indexer, candidate selection, sparse MQA-512, SWA ring, sinks, YaRN | 60 | M3 Attention |
| G | TP=2 expert sharding (half-expert slabs, balanced links); `MoeResidency` for L = 40, E = 384 with NVMe tier | 24 | M4 Systems |
| H | Layer-major prefill | 30 | M4 Systems |
| J | Per-layer parity against the llama.cpp CPU reference, per-item KL gate, soak | 40 | M4 Systems |
| I | CPU-in-place experts (AVX2 GEMV on MXFP4 and XeBit3) | 30 | Later |
| K | DSpark drafter (block 5) | 40 | Later |

- **M1 to M3** together produce the first end-to-end token.
- **M4** produces the first usable speed number (G), with H and J alongside.
- **Later** items (I, K) do not block the first token.

Items A to H and J total 252 hours; with I the total is 282 (K excluded). Each item ends in a check: 0-spill on `bmg_g21` and `bmg_g31`, `audit_static.py`, a CPU or GPU golden test, and a same-session control. First token needs A to F plus E; first usable speed number needs G.

## 7. Not verified

- The checkpoint was not downloaded. All shapes come from the published config and a local llama.cpp tree.
- KV dtype split behind the 3.125 KiB figure.
- Routing skew, CPU-expert kernel speed, XeStrata behavior on this model, quality after FP4 to 3.255-bpw conversion.
- Whether `index_topk` selection is exact top-k or block-approximate on ratio-1 layers (the candidate stage suggests approximate).

## Sources

- Model config: `deepseek-ai/DeepSeek-V4.1-Flash` `config.json` on Hugging Face (every dimension in section 2).
- NVIDIA NeMo AutoModel model page for DeepSeek-V4.1-Flash (layer count, mHC, Engram layers, FP8/FP4 weights).
- Raschka LLM architecture gallery entry for DeepSeek-V4.1-Flash (552B + 196B, 3.125 KiB KV figure).
- Cookbook: `docs/qwen38-flash-next/QWEN38-FLASH-NEXT-XESTRATA.md`, `docs/hy4-flash/HY4-FLASH-STRATA-SYCL.md`, `docs/DO-NOT-REPEAT.md` (DNR-012, 043, 044).
