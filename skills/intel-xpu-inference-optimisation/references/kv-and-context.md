# KV Cache Quantization, Long-Context Capacity & Session Stability (Intel Arc Pro B60/B70)

Long-context serving on a 24–32 GB Intel Arc Pro B60/B70 is governed by three separate physics walls: **KV quality (K vs V asymmetry)**, **KV kernel coverage**, and **allocator reservation (SWA `mbt` & hybrid state slots)**.

---

## 1. Why K Needs More Precision Than V (`softmax(Q * K^T / sqrt(d_k)) * V`)

- **K (Keys)** determine *which tokens receive attention* — quantization noise in K corrupts attention routing and compounds across layers.
- **V (Values)** are *weighted-averaged* across tokens — quantization noise averages out cleanly.
- **Rule:** Spend bits on K, save bits on V.

### Measured llama.cpp KV KL-Divergence Table (`#23470` + B70 Validation)

| K Cache | V Cache | Mean KL-Divergence | Same Top-p % | VRAM vs FP16 | B70 Verdict |
|---|---|---:|---:|---:|---|
| `f16` / `bf16` | `f16` / `bf16` | `0.000` | `100%` | `100%` | Reference baseline |
| **`q8_0`** | **`q8_0`** | **`~0.003`** | `~97%` | `~75%` | **DEFAULT on `llama.cpp >= 2026-10-29` (`#31125`):** 2.1x faster at 64K (`22.3` vs `10.5 tok/s`) AND near-lossless! |
| **`q8_0`** | **`q4_1`** | **`~0.003`** | `~97%` | **`~50%`** | **Best VRAM-to-quality trade on pre-`#31125` builds** (near-lossless, half VRAM) |
| `q8_0` | `q4_0` | `~0.0048` | `~96.7%` | `~44%` | Near-lossless, slightly tighter VRAM |
| `q5_0` / `q5_1` | `q4_1` | `~0.006–0.008` | `~93%` | `~44%` | Acceptable quality, **but bypasses `#31125` DPAS flash-attn (`10.5 tok/s` at 64K, `DNR-019`)** |
| **`q4_0`** | *any* | **`~5.5`** | **`~11.6%`** | `~25%` | **CATASTROPHIC QUALITY CLIFF — NEVER USE `q4_0` FOR K!** Output is destroyed regardless of V precision (`q4_0 K + f16 V = 5.49` KLD). Even though `#31125` decodes `q4_0/q4_0` at `23.9 tok/s`, it is prohibited as a default! |

---

## 2. KV Scales with Attention Geometry, NOT Total Parameters

A huge architectural insight measured on B70 (`q8_0 K / q4_1 V`):

| Context | Dense 27B KV | MoE 35B-A3B KV | Ratio |
|---|---:|---:|---:|
| `32K` | `~1.7 GB` | `~0.5 GB` | **3.8x smaller** |
| `128K` | `~6.96 GB` | `~1.85 GB` | **3.8x smaller** |
| `256K` | `~13.6 GB` | `~3.6 GB` | **3.8x smaller** |
| `512K` | `~27.2 GB` | `~7.2 GB` | **3.8x smaller** |

**Consequence:** A 25 GB MoE model with small attention/hybrid-GDN layers can fit **256K–512K** on one 32 GB B70, while a 16 GB dense 27B model hits the wall around **256K** (`exl3xpu` fp8 KV = `287K` pool, `245K` real prompt; `TensorFold` bf16 KV = `131K` on 1 card / `250K` on 2 cards `--tp 2`, or `250K` on 1 card with `int8` KV leaving no room for a prompt cache, `DNR-023`).

---

## 3. Engine-Specific KV & SWA Tuning

### vLLM XPU (Sliding Window Attention `mbt` Knob)
- vLLM's `SlidingWindowManager` reserves SWA in-flight blocks proportional to `--max-num-batched-tokens` across **every SWA visit** (40 visits in Inkling 2 Mini).
- **Measured on Inkling 2 Mini (1x B70, BF16 vs FP8 E4M3 KV):**
  - `BF16 KV`, `mbt=4096 / 8192`: SWA demands `10.2–17.4 GiB` -> max context collapses to **`~7K`**.
  - `BF16 KV`, `mbt=2048`: **`81.9K`** (`84.8K` KV w/ Vision+DSpark), **`106,496`** DSpark (`u=0.93`), **`200,000`** no-spec (`u=0.95`).
  - `BF16 KV`, `mbt=1024, u=0.95`: **`163,840`** DSpark (`194.1K` KV) and **`262,144` (256K)** no-spec (`273.8K` KV; **`308,696`** KV at `mbt=512`).
  - **`FP8 E4M3 KV` (`--kv-cache-dtype fp8`)** halves BOTH full-attention KV (`32,768 -> 16,384 B/tok`) AND all 40 SWA reservations:
    - `mbt=2048, u=0.92` w/ DSpark + Vision: **`177,637` KV (`163K` ctx, `2.1x` vs BF16)** — OCR `107 tok/s`, **64K exact retrieval PASS** (`68.0 tok/s`).
    - `mbt=1024, u=0.95` w/ DSpark + Vision: **`323,439` KV (`256K` ctx, `1.23x`)** WITH Vision Tower + DSpark `k=7` BOTH ON!
    - `mbt=1024, u=0.95` no-spec text: **`569,497` KV (`512K` ctx, `1.09x`)** on ONE 32 GB B70!
  - **FP8 KV Speed & Long-Context Quality on Xe2 (Measured 4K -> 496K!):**
    - Inline FP8 `tl.make_tensor_descriptor` loads in Triton XPU are **5.4x–11x slower** at prefill (`256.6 ms` vs `46.8 ms` BF16 at 64K; `~510 ms` at 128K). Casting active pages into **ONE fixed-size reusable `256 MiB` BF16 scratch + exact FP32 online FlashAttention LSE chunking across 64K key windows** recovers **91%–97% of native BF16 prefill speed ALL THE WAY TO 512K** (`1,822 tok/s` @ 128K, `1,378 tok/s` @ 245K, `1,055 tok/s` @ 384K, **`905 tok/s` @ 496K**, `46.4 ms` vs `510 ms` at 128K = **11x speedup**!).
    - **Measured BF16 vs FP8 Held-Out Perplexity & 496K Dual-Needle Recall (Inkling 2 Mini, `model_max_length=1M`, L2-clipped K + RMSNormed V):**
      - `4K`–`245K` matched vs BF16: **`-0.48%` to `+0.41%`** (`+0.07%` at `245,760` tokens: `3.4536` vs `3.4512`, token logprob MAE `0.066` nats — **does not grow with depth!**).
      - `384K` (`393,216`): **`3.4557`** (`+0.06%` vs `245K`); `496K` (`496,000`): **`3.5833`** (`+3.7%` vs `245K`, zero collapse).
      - **Dual-needle exact retrieval (`15%` oldest KV + `55%` mid KV):** **`2/2` EXACT PASS at BOTH `245,726` tokens (`181.8 s`) AND `495,964` tokens (`542.7 s`)!**
    - Decode `<= 104K` stays `~12–18%` faster on BF16 (`80.4->55.3` vs `67.1->43.6 tok/s`); use BF16 KV for peak `<=104K` speed and FP8 KV for `163K–512K` or Vision + DSpark!
- **Hybrid Mamba / GDN models:** State slots and block alignment cap concurrency, not KV tokens. Keep exact block alignment (e.g. `1,600` vs rounded `2,048` lifted C16 by `+17%`).

### `llama.cpp SYCL`
- Always pass `-fa on` for quantized KV (except models with additive attention bias `kq_b != nullptr` like Inkling, where llama.cpp disables FA automatically, `DNR-036`).
- On builds `>= 2026-10-29` (`#31125`): default to `-ctk q8_0 -ctv q8_0` (`22.3 tok/s` at 64K vs `10.5` for `q5_0/q4_1`).

### `exl3xpu` & `TensorFold XPU`
- **`exl3xpu`:** `fp8` KV only (`bf16` rejected); `287K` KV pool on 27B 4bpw; measured **`5.4x` prefix-cache win** (requires zero-hit-delta & leading-entropy guard for cold cells).
- **`TensorFold`:** `bf16` KV default (`131K` on 1 card, `250K` on 2 cards `--tp 2` at `63.3 tok/s`); `int8` KV for 1-card `250K` (`20.7 tok/s`). Size `--prompt-cache-gib` to hold one full state for **`0.3–1.1 s` warm follow-ups up to 131K**.

---

## 4. Prefix Caching & 11-Turn Session Stability

- **Prefix caching policy (never assume safe!):**
  - `vLLM XPU` W4A16 / speculative stacks: **OFF (`--no-enable-prefix-caching`)** until upstream `#53912`-class cache corruption is fixed and proven clean with a multi-turn corruption check.
  - `exl3xpu` & `TensorFold`: **ON** for interactive chat; explicitly declared and verified `0` cache-hit delta for cold prefill benchmarks.
- **One decode cell is NOT a long-context verdict (`SESSION-STABILITY.md`):** Run a multi-turn session trace (e.g. 11 turns seeded at `118K–131K`) and measure decode sag across turns (`Ripple-65B` 2-card 118K: `0.0%` sag; `Qwen3.8-27B` `q8_0` KV 131K: `-0.5%` sag; cached TTFT `0.6–9 s`). Flag any memory growth (e.g. OpenVINO INT4 `>= 196K` `CL_OUT_OF_RESOURCES`).

---

## 5. Plain Hadamard-Rotated 3-Bit KV vs TurboQuant 1-Bit QJL & `8K -> 128K` End-to-End Turn Scaling (v3.9.0)

### 5.1 Plain Rotated Scalar `K3V4 / K3V3` Beats TurboQuant-Style 1-Bit QJL by `3.13x / 2.65x` (`Exp 19A`)
- **Measured on `Qwen3.8-27B` (`head_dim = 256`, 256-dim FWHT rotation, matched bit budget):**
  - Spending 1 bit on a random 1-bit QJL residual sketch **worsened** combined KL by **`3.13x`** at 3.5 bits (`0.0529` QJL vs `0.0169` plain rotated `K3V4`) and **`2.65x`** at 3.0 bits (`0.0640` vs `0.0242` plain rotated `K3V3`), even after the QJL sketch passed its own unbiasedness self-test!
  - **Mechanism:** At `3–4` bits, the random projection injects far more estimator variance than its bias removal saves. Put every available bit into plain Hadamard-rotated scalar quantization instead.
  - **Additive weight + KV stacking:** Stacking rotated `K3V4 / K3V3` on top of `HF-INT4-G16 + BiasCorr` weights produces `93%–98%` of the sum of separate errors (near-perfect additivity). By memory arithmetic (calculated projection excluding runtime work buffers, not a live 256K run yet), `256K` `Qwen3.8-27B` context drops from `33.0 GiB` BF16 KV (OOM on 32 GiB) to **`3.06–3.56 GiB` KV (`20.0–20.5 GiB` total)** on 1x B70.

### 5.2 Why Decode `tok/s` Alone Misleads: Live `8K -> 128K` End-to-End Turn Scaling (`Exp 22`)
- Measured live on 1x quiet B70 (`vllm/vllm-openai-xpu:v0.31.0`, `FP8` KV, `230 W / 2,800 MHz`, `<= 55 C`, `ABABAB`, `n=3`, `256` output tokens, `6/6` hidden-needle PASS at `64K` and `128K`):
  - **`8K`:** `HF-G16-BC` `12.77 s` vs `GPTQ` `12.64 s` (`0.990x`, TTFT is `28.6%` of turn; break-even `~225` out tokens).
  - **`32K`:** **`HF-G16-BC` `28.92 s` vs `GPTQ` `31.18 s`** (`1.078x`, **`+2.25 s` faster, `-7.0%` energy**, TTFT `66.4%`; break-even `~791` out tokens).
  - **`64K`:** **`HF-G16-BC` `61.38 s` vs `GPTQ` `65.89 s`** (`1.073x`, **`+4.51 s` faster, `-6.7%` energy**, TTFT `82.9%`; break-even `~1,292` out tokens).
  - **`128K`:** **`HF-G16-BC` `163.87 s` vs `GPTQ` `169.23 s`** (`1.033x`, **`+5.36 s` faster, `-3.0%` energy**, TTFT `92.7%`; break-even `~1,455` out tokens).
- **Two critical scaling lessons:**
  1. **Evaluate cold long-context routes on end-to-end turn time (`TTFT + reply`) and `J/turn`, not decode `tok/s` alone.** A controlled `~10%` decode cost is paid back with interest on every cold `32K–128K` RAG/coding/agent turn up to `~791–1,455` output tokens.
  2. **Prefill speedup narrows at `128K` (`+25.1%` at `8K` -> `+4.2%` at `128K`)** as quadratic `O(L^2)` attention overtakes linear `O(L)` weight GEMMs — and on *warm prefix-cached* multi-turn agents (short delta prefill), decode speed dominates again so `GPTQ` retains its `~10%` decode edge.

### 5.3 Gemma-4 Heterogeneous Head-Dim `fp8` vs `auto` KV Cliff (`DNR-049`, v3.15.0)
- **Measured on `Gemma-4-26B-A4B-it` (`1x B70`, `230 W`, `vllm/vllm-openai-xpu:v0.31.0`, `TRITON_ATTN`):**
  - `--kv-cache-dtype fp8`: `78.49 / 24.18 / 10.90 tok/s` at `0 / 8K / 32K`, `202.2 J/tok` at 32K.
  - `--kv-cache-dtype auto`: **`86.04 / 58.24 / 40.49 tok/s`** at `0 / 8K / 32K` (**`2.41x` at 8K, `3.71x` at 32K**), **`112.45 J/tok`** at 32K (**`-44%` energy**), with `187,123` tokens of KV capacity (`5.7x` concurrent 32K requests).
- **Rule:** Never assume `fp8` KV is a free win on heterogeneous head-dim / sliding+full attention models; always run a same-session `auto` vs `fp8` KV A/B at `8K` and `32K` before choosing a default.

### 5.4 Compressed KV on Xe2: what it buys depends on the model (`vllm-hf-int4-g16-xpu@v0.5.0`, v3.16.0)

vLLM 0.31's TurboQuant KV (`turboquant_k8v4`, `turboquant_4bit_nc`) needs an attention backend that handles the model's attention shape. The v0.5.0 plugin registers one for XPU: sliding window, `head_dim` 512, softcap, multimodal prefix, chunked log-sum-exp prefill over the compressed cache, a native XMX decode kernel, and V stored multiplied by TurboQuant's Hadamard matrix.

Measured on one B70 at 230 W, 1 request, greedy, 256 output tokens, `n=3` medians, `n=1` for the 128K and longer arms (2026-12-02). The cookbook publishes this generation as a **candidate**, not an accepted route: release gates R4 (no mean and tail KLD, no long-context battery item) and R6 (no per-cell telemetry, greedy rates) are partial on all three models, and R3 (boot-to-boot repeatability) is partial on Qwen3.8-27B and Nanbeige4.3-33B. Treat the rules below as provisional campaign findings until those gates pass.

| Model | KV tokens, BF16 → `k8v4` | Decode at 32K, BF16 → `k8v4` | What compressed KV buys |
|---|---|---|---|
| Gemma-4-26B-A4B (SWA + 5 full layers) | 447,574 → 278,859 at 262,144 max | 40.58 → 68.69 tok/s | Speed at depth only. Fewer tokens fit. |
| Qwen3.8-27B (hybrid, 16 full layers) | 96,779 → 227,651 at 32K max | 28.19 → 26.01 tok/s | Capacity (2.35×), 262,144 on one card with `4bit_nc`. |
| Nanbeige4.3-33B (dense) | BF16 does not fit 32K (limit 22,720) | n/a → 18.25 tok/s | 32K at all on one card; `4bit_nc` serves 65,536 (needle found at 65,342). |

Rules:

1. **Measure capacity per model before claiming "max context".** Read vLLM's own `KV cache size` line for BF16 and the compressed dtype at the *same* `--max-model-len`. The reported token count is concurrency × max length, so it is not comparable across max lengths.
2. **vLLM keeps TurboQuant boundary layers at BF16** (first 2 and last 2 attention layers, non-hybrid models only; no flag turns it off in 0.31). On Gemma-4 the last layer is full attention, and compressed KV ends up holding *fewer* tokens than BF16. Why the total shrinks was not isolated.
3. **Score KV quality only where KV is read back.** With `--max-num-batched-tokens 2048`, a 512-token PPL row is one prefill chunk and never reads the cache: it came out identical at every position across BF16 and `k8v4` on Qwen (per-token NLL recorded to 1e-5 nats). Score 4,096-token rows at positions ≥ 2,048 (`long4k_cached`). PPL never exercises the decode kernel; cover decode with needle tests and a greedy per-item battery.
4. **Rotate V before 4-bit V quantization.** Storing `V·H` (H = TurboQuant's symmetric orthonormal Hadamard) and multiplying the output by H is exact in real arithmetic. Measured at cached positions (`long4k_cached`): Gemma `k8v4` rotated against unrotated, −1.09% PPL (paired CI upper bound −0.004%, so it barely excludes 0). Nanbeige `4bit_nc` has no paired rotated-against-unrotated CI; against BF16, unrotated is +0.71% [+0.29%, +1.14%] and fails the 1% gate, rotated is +0.26% [−0.16%, +0.68%] and passes. Cost: 4.5–5.6% of decode on Gemma (one extra FP32 matmul per layer and step; not profiled).
5. **The native XMX decode kernel is the speed lever at depth:** Gemma `k8v4`, same V layout, the plugin backend's XMX decode against its Triton decode (`HF_INT4_G16_XMX_TQ_DECODE=0`): 71.94 vs 47.17 tok/s at 32K (+52.5%), 48.86 vs 20.13 at 128K (2.4×, `n=1`). At 0K it is level (95.38 vs 95.71).
6. **Provisional: prefer `k8v4` unless only `4bit_nc` fits.** `4bit_nc` decodes 18–24% slower at 32K on Qwen and Nanbeige.
7. **Repeat boots before reading sub-0.2% PPL gaps (`DNR-053`).** Inside one boot, served scores repeat at every position at the recorded precision (per-token NLL to 1e-5 nats). Across boots they changed at every position, including positions that never read the cache: Qwen `4bit_nc` gave five WT2 values in five boots (7.88349 to 7.89234), on the plugin and on vLLM's own TurboQuant backend; two Qwen `k8v4` boots differed at 41 of 32,760 positions and one of two Nanbeige `k8v4` boots at almost every position; Gemma repeat boots matched exactly. Cause unexplained. Use paired CIs over several boots, and check that two KV arms agree on positions that never read the cache before blaming the KV format.
8. **Cover decode with a per-item battery.** 26 greedy items, short prompts, model's tool parser on: Qwen 22/26 under BF16, `k8v4` and `4bit_nc` alike; Nanbeige 21 → 20 → 21 (the one break is `1,330.12` against a required `1330.12`); Gemma 20 → 19 → 18 (two tool follow-up texts drop a required value; on Gemma the BF16 arm also runs a different attention backend). The four logprob probes agreed on the top token at all eight token positions in every pair.

### 5.5 Sparse / DSA Native-FP8 KV Long-Context Prefill (`4K -> 256K -> 1M`, Battlemage Xe2)

On hybrid sparse-attention architectures with compact native-FP8 MQA KV caches (e.g. `528 B/tok` KV + `132 B/tok` FP8 indexer = `660 B/tok`, fitting `1M` context in `5.16–7.73 GiB`), **KV capacity is not the wall — prefill quadratic indexer/top-K overhead, BF16 KV dequant cliffs, and chunk-size L2/MoE balance are:**

1. **Use the `<= 80K` vs `> 80K` KV dequant crossover law.** Below the `~80 MiB` (`seq_len <= ~80K`) BF16 scratch cap, a single amortized KV dequant pass into BF16 beats inline FP8 unpacking inside the `M × 2048` sparse attention loop (measured `-730 ms` at `36K`). Strictly **above** the cap (`seq_len > ~80K`), read the packed `528 B/row` FP8 KV directly inside an 8-SG (`32` keys/iter, double-buffered `pos_slm[2][32]`, branchless `nc_fp8_u32x2_to_bf16x8`, zero `K_slm`) XMX MQA kernel to eliminate the `80K` fallback cliff.
2. **Use mathematically exact 2-stage block-max radix top-K strictly above `seq_len > 8 * topk` (`> 16,384`).** Emitting an 8-key causal `block_max` inside a branchless FP16 XMX FP8 indexer scorer (zero extra global reads) shrinks the Stage-1 radix scan by `8×` and prunes `> 85%` of blocks at `128K–256K` before Stage 2 runs over surviving blocks with 8-bank SLM histograms — bit-exact tie-breaking (`ndiff = 0`) with an exact fallback if `> 4,096` blocks survive. A replay-safe `128-GRF` variant applies the same 8-key `block_max` pruning to single/verify decode steps (`M <= 16`) at long context.
3. **Size resident indexer score scratch dynamically up to `128 MiB` + gate TP2 sharding on `seq_len > 8 * topk`.** Raising the resident (`!tier.active`) score buffer to `128 MiB` sustains `128` query rows per indexer batch at `256K` (`4×` Wave-0 occupancy) while keeping `32 MiB` on 3-tier offload rigs so VRAM expert slots stay untouched. Sharding replicated `K_idx` query rows `50/50` across `--tp 2` ranks strictly above `seq_len > 8 * topk` halves long-context indexer + top-K latency without taxing `4K` prefill with cross-rank exchange overhead.
4. **Pair `step=6144` resident chunking with `512`-row WY L2 slicing and understand drafter KV scaling.** On `512E` MoE models, raising the resident prefill chunk from `4096` to `6144` lifts pairs/expert `~80 -> ~120` while slicing recurrent WY linear-attention scratch into `512`-row tiles keeps it L2-resident. Verified live on `2× B70` (`Nano 95B` MXFP4, `--tp 2 --mtp-k 3`, `T=1.0, P=1.0, min_p=0.005`, cold `cache_n=0`): **`4K` `5,837 -> 7,005.1 tok/s` (`+20.0%`)**, **`36K` `6,165 -> 6,828.8 tok/s` (`+10.8%`, `160.4 tok/s` decode, `ndiff = 0`)**, **`128K` (`136.7K`) `3,705 -> 6,137.6 tok/s` (`+65.7%` / `1.66×`)**, **`256K` (`262.0K`) `2,529 -> 5,540.1 tok/s` (`+119.1%` / `2.19×`, `-56.3 s`)**, with exact passkey retrieval across all 4 depths. When pairing speculative drafters with sparse-attention targets at `128K–256K`, note that a full-attention drafter layer (`O(L)` KV) decays with context (`137.9` @ `4K` → `75.2 tok/s` @ `256K`), whereas native sparse `MTP-K3` (`O(2048)` DSA) holds `124.7 tok/s` at `256K`.

