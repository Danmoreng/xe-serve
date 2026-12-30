# Quantization & Drafters on Intel Arc Pro B60/B70 (Battlemage Xe2)

There is no single "best quant" across Intel XPU engines and model architectures. Quantization controls four independent outcomes — **kernel dispatch**, **task quality**, **VRAM/context capacity**, and **decode throughput** — across **six completely independent axes**:

1. Target routed/dense weights
2. Draft model body
3. Draft LM head
4. Target verify LM head
5. Activations (BF16/FP16 vs INT8 `s8 x s8`)
6. KV cache (see `references/kv-and-context.md`)

**A verdict on one axis NEVER transfers to another.**

---

## 1. Format Showdown on Battlemage Xe2 (`bmg_g31`)

Because Xe2 has **no native FP4 or FP8 DPAS hardware** (only FP16/BF16 XMX `2048 ops`, INT8 `s8 x s8` XMX `4096 ops / 367 TOPS`, INT4 ESIMD `8192 ops`, and DP4A `1024 ops`), every W4A16/W8A16 format saves GDDR6 bandwidth and unpacks to FP16/BF16 in registers.

| Format | Primary Engine(s) | Measured B70 Behavior | Strengths & Traps |
|---|---|---|---|
| **Native NVFP4 / MXFP8** | `vLLM XPU` (model plugins + opt-in CUTLASS Xe2) | Inkling 2 Mini: `80.4->55.3 tok/s` (`0–104K`, DSpark), `3,920 tok/s` prefill, **8/8 PASS** | **Never double-quantize native NVFP4/MXFP8** to GPTQ, EXL3, Q8_0, or BF16 GGUF (`DNR-035`, `DNR-040`, `DNR-041`). Preserve native storage and write/use native Xe2 dequant+DPAS kernels. |
| **EXL3 Trellis (4bpw / mixed-K SC5)** | `exl3xpu` (isolated dockerd) | Qwen3.8-27B: `63.25 tok/s` w/ MTP3 (`230 W`), **245K real prompt** (`287K` fp8 KV pool), clean 6/6 exact battery | **Dense only** (`DNR-011`: `exl3xpu` has no `FusedMoE` quant method). Passes the in-head arithmetic canary (`"14"`) where symmetric W4A16 failed! MTP3 alters 27% of greedy outputs (`DNR-017`). |
| **MLX Affine 4-bit (`g64`)** | `TensorFold XPU` | Qwen3.8-27B: **127 / 115 / 90 / 51 tok/s** (`0 / 8K / 32K / 131K`), **532–549 GB/s** (`87–90%` of 608 GB/s pin!), **`drafted == serial`** | Asymmetric affine `g64` preserves dense 27B quality AND streams near pin bandwidth. Repacking MLX affine -> symmetric GPTQ is lossy dequant/requant (`Decision 3`). |
| **AutoRound / GPTQ INT4 (sym `G128` / `G64`, W4A16)** | `vLLM XPU` | Nemotron-30B-A3B: **186.6 tok/s** (`G64` + DFlash); Ornith-35B-A3B (`ADR-0007`); Bolt-74B TP2 | **CRITICAL QUALITY TRAP (`DNR-009`):** On dense `Qwen3.8-27B`, every symmetric INT4 W4A16 export (GPTQModel + 2x AutoRound) answered `"30"` instead of `"14"` on in-head arithmetic while passing coherence & PPL! Always run exact-answer batteries first. **Converter rule (`ADR-0007`):** AutoRound (signSGD) tuned `30,720/30,720` projections with **0% RTN fallback** vs GPTQModel's `10.4–24.8%` untuned (better Δlogprob `0.2006 vs 0.2025`, top-1 `91.4% vs 90.5%`, KL `0.277 vs 0.319`). Note `DNR-027`: `vllm v0.31.0` AutoRound library crashes with AVX-512 SIGILL on Zen 3 CPUs. |
| **GGUF `Q4_K_M` / `UD-Q4_K_XL`** | `llama.cpp SYCL` | Same-source Qwen3.8-27B showdown: `Q4_K_M` **20.01 tok/s** (~336 GB/s) vs `Q5_K_M` `16.97` vs `Q8_0` `13.62` (~396 GB/s eff.) | `Q4_K_M` is the llama.cpp workhorse. **Blanket mixed-precision "rescue" of GDN/attn tensors loses on BOTH axes** (`+10.7%` bytes -> `-5.8%` decode, zero measurable quality gain). **Never trust filename labels (`DNR-014`):** Unsloth UD GGUFs contain mixed per-tensor types not in the filename; read tensor headers and fail closed! |
| **GGUF `IQ3_XXS` / `IQ3_S` / `IQ4_XS` (16B-aligned packs)** | `Strata / XeStrata SYCL`, `llama.cpp SYCL` | Flash-Next 125B-A6B Strata 1x B70: **48.03 tok/s** decode / `989 tok/s` 8K prefill (`2.22x` decode vs llama.cpp) | Raw GGUF `IQ3_XXS` (98 B), `IQ4_XS` (136 B), and `Q8_0` (34 B) are **not 16-byte aligned** — Xe2 splits unaligned loads (`2.3x–4.7x` speedup from 16-byte aligned native repacking in Strata!). |
| **Block FP8 (W8A16)** | `vLLM XPU` | Qwen3.8-27B-FP8 TP2: `48.08 tok/s` research route | Needs 2 cards for 27B; no native FP8 DPAS on Xe2. |
| **OpenVINO NNCF INT4 / INT8** | `OpenVINO GenAI` | Qwen3.8-27B `INT4-GDN8`: clean battery, `28.5 tok/s @ 150W` (up to `79 tok/s` w/ grafted MTP5) | Fails `CL_OUT_OF_RESOURCES` at `>= 196K` (`openvino.genai#4483`). |

---

## 2. Converting a Model Yourself (AutoRound W4A16 Baseline, `ADR-0007`)

Only convert when no high-quality native packed artifact (`NVFP4/MXFP8`, `EXL3`, `MLX 4-bit`, `GGUF`) fits your target engine:
1. **Default converter:** **AutoRound (signSGD)** with mixed-domain calibration (code, reasoning, tool calls, technical prose, general instruction). GPTQModel is fallback only when autograd/host RAM blocks AutoRound.
2. **Scope order:** Quantize routed MoE experts first. Keep attention, routers, shared experts, embeddings, `lm_head`, vision encoders, and MTP/draft tensors at source BF16 until each additional scope passes its own quality & speed gate.
3. **Never substitute `G64` and `G128` interchangeably** without verifying exact XPU kernel dispatch (`moe_wna16` / `LinearBase` / `ParallelLMHead`).
4. **Record in conversion manifest:** sample count, token count, seed, source revision, excluded tensors, and every quantizer RTN fallback.

---

## 3. Critical Quality Evaluation Rules for Quantization

1. **NEVER rank formats by `llama-perplexity` on hybrid linear-attention (GDN) models (`llama.cpp#28879`):** On `qwen3_5`/GDN architectures, full F16 scored *worse* than `Q4_K_M` on 7/8 chunks and PPL grew with chunk length due to recurrent-state accumulation. Require **per-position logit parity (KL / top-1 agreement) against F16/BF16**, plus exact-answer batteries!
2. **Exact-answer canaries catch silent quant corruption:** Coherence, replay, and perplexity all passed the fluent wrong `"30"` answer on Qwen3.8-27B W4A16 (`DNR-009`). Always include exact in-head arithmetic, code state-trace, JSON schema, and multi-depth needle retrieval.
3. **Activation quantization (`W4A8` vs `s8 x s8` INT8 prefill):** `W4A8` prefill is closed (`<= 1.27x` attribution ceiling + historical quality divergence). True `s8 x s8` INT8 prefill (`367 TOPS`, e.g. `exl3xpu` int8 prefill) is a valid labelled lossy prefill trade when decode stays bit-exact/lossless.

---

## 4. Quantization × Drafter Economics (`DFlash` / `DSpark` / `MTP`)

Measured on B70 (`QUANTIZATION-AND-DRAFTERS.md`):
1. **Drafter acceptance depends on matching the target's quantized hidden states:** A heavy BF16-trained external drafter (`DFlash2`, 5 layers, `3.85 GB`) running against a quantized GPTQ-INT4 27B target collapsed to `~2.0` accepted tokens vs `~3.5` for the native 1-layer BF16 MTP head (`25.2 vs 50.8 tok/s` — **2x slower**!).
2. **Cycle-cost asymmetry:** At `C1` on one B70, a native 1-layer MTP head shares embeddings/`lm_head` (~near-zero marginal bytes), whereas a multi-layer external drafter streams gigabytes per cycle and needs `>= 1.5x–2x` the native head's acceptance just to break even.
3. **Where block drafters DO win:**
   - **Native bundled drafters** trained with the target (`Inkling` DSpark `k=7`: `80.4–99.2 tok/s` w/ CUTLASS Xe2; `Nemotron` DFlash `n=7`: `186.6 tok/s`).
   - **Matched high-fidelity target formats** (`TensorFold` MLX 4-bit + DFlash2: `127 tok/s` lossless `drafted == serial`).
4. **Draft-head quantization & vocab pruning:** Quantizing the native MTP head separately (`Draft INT4 overlay`) saved `+39.6% / +48.6%` on the GPTQ stack; pruning the draft LM head vocabulary leaves target verification lossless while cutting draft head bytes up to 8x.
5. **Sweep draft depth `k` per workload:** Per-position acceptance decays sharply past positions 4–5 on natural text (`~0.1–0.3`); depth `k=4` beat `k=6` by `10–20%` on dense 27B. Always report both accepted tokens/round AND per-position marginal survival.


---

## 5. 12-Family Quantization Study, `HF-INT4-G16` (`/1` & `/2`), `BiasCorr` & Ultra-Low-Bit Laws (v3.9.0)

Full 12-family empirical study (`Qwen3.8-27B`, `Gemma-4-26B-A4B`, `Qwen3.6-35B-A3B`, `Gemma-4-E4B`, `Granite-4.0-h-tiny`, `Qwen3-8B`, `OLMo-2-7B`, `OLMoE-1B-7B`, `Llama-3.2-3B`, `Phi-4-mini`, `Qwen2.5-1.5B`, `SmolLM2-1.7B`; 49 sanitized receipts, Cookbook `v1.24.0` + `vllm-hf-int4-g16-xpu v0.2.0`) proved the following reusable engineering laws:

### 5.1 12-Family Data-Free Format Hierarchy & Trellis vs Scalar Boundary
- **`Had128NoPerm + HF-INT4-G16` (`4.25–4.26 bpw`):** Symmetric INT4 weights with progressive group-16 scales (`W_hat = D_row * (q * u_g)`, `q in [-8..+7]`, `u_g in [1..16]`, so `q * u_g in [-128..+112] subset INT8` natively — zero zero-point plane, exact `INT8` XMX DPAS, safe `INT32` accumulator bound for `K <= 65,536`).
- **12-family sweep result (data-free, causal next-token KL vs BF16, `pos 0` excluded):**
  - Beats `MLX-4bit` (`asym G64`, `4.50 bpw`) in **`12/12`** tested model families.
  - Beats `SymINT4-G128 RTN` in **`11/11`** families with that arm, and beats shipped calibrated `GPTQ-Int4-sym-G128` on `Qwen3.8-27B` (`0.0904` vs `0.1757` combined KL; code KL `0.149` data-free / `0.129` with BiasCorr vs `0.302` GPTQ — less than half).
  - **Weight sensitivity (`V` vs `K`):** `v_proj` quantization hurts more than `k_proj` in **`11/12`** families (only `Qwen2.5-1.5B` reversed).
  - **Format-by-rotation interaction:** Contiguous block Hadamard rotation (`Had128NoPerm`, zero online permutation scatter, `24.3x` faster than naive online gather) strongly helps uniform INT4, while hurting logarithmic `NVFP4-4/6`.
  - **Trellis (`TFQ3-4b`) vs scalar (`HF-INT4-G16`) boundary:** Trellis coding (`4.00 bpw`) still wins pure rate-distortion per bit (`0.0253 / 0.1104` vs `0.0318 / 0.1480` on matched 400 matrices). Scalar `HF-INT4-G16` wins on simple live Xe2 serving (`W4A8-INT8` prefill + `W4A16` decode from one packed buffer) and unmodified BF16 embeddings/`lm_head`.

### 5.2 Format Contracts: `hf_int4_g16/1` (Dense `Had128`) vs `hf_int4_g16/2` (MoE Uniform `Had64`)
- **`hf_int4_g16/1`:** Dense `Had128` contract (`K % 128 == 0`). Backward-compatible byte-for-byte between `v0.1.0` and `v0.2.0` (`308/308` kernel outputs bit-identical SHA-256).
- **`hf_int4_g16/2`:** Uniform `Had64` contract for MoE and modern architectures whose expert projections satisfy `K % 64 == 0` but NOT `K % 128 == 0` (e.g., `Gemma-4-26B` `K = 704, 2112`).
- **Rule:** Never mix `Had128` and `Had64` blocks ad hoc inside one checkpoint without enforcing an explicit `had_block_rule` at load/admission time. Uniform `Had64` passed both 3-check and 4-check OOD gates on Gemma-4 offline, while the earlier mixed `Had128/Had64` layout failed OOD chat for both calibration variants.
- **Live serving trade-offs on 1x B70 (`vllm/vllm-openai-xpu:v0.31.0`):**
  - Dense `Qwen3.8-27B`: `1.28x` faster 8K prefill (`2,364` vs `1,849 tok/s`), `1.26x` faster 32K prefill (`2,054` vs `1,634 tok/s`), `-10.7%` energy at 32K, flat 329-item live battery (`287` vs `283`, `p=0.48`), trading off `10% to 12%` slower single-user decode. Under `Exp 22` (`FP8` KV, `8K -> 128K`), faster prefill wins full cold turns in wall clock AND energy from `32K` through `128K` (see `kv-and-context.md` §5).
  - Multimodal MoE `Gemma-4-26B-A4B-it` (`14.64 GiB` weights, `Exp 21` quiet host `230 W / 2,800 MHz`, `52–55 C`, `n=3`, model-card sampling): **`84.76 tok/s`** (51 tok, `1.987 J/tok`), **`70.80 tok/s`** (2K, `1,252 tok/s` prefill), **`55.60 tok/s`** (8K), `8/8` canaries + vision PASS, live vs offline WT2 PPL `25.983` vs `25.982`.

### 5.3 `BiasCorr` (`b = -ΔW · E[x]`): Scaling Laws, Ultra-Low-Bit Split & Mandatory Negative Controls
- **Mechanism & Pos0 exclusion:** Weight rounding shifts per-channel output means by `(W - W_hat) * E[x]`. Always exclude token position `0` (`X[:, 1:, :]`, attention-sink outlier; including `pos 0` degraded `NVFP4` OOD KL by `+29%`). Fuse FP32 bias into the GEMM/SwiGLU/GeGLU epilogue immediately after DPAS before FP16 rounding — never ship a standalone bias kernel (`-9.5%` tax -> **`<= +0.30%` TTFT overhead `0–128K`** on quiet-host TensorFold patch v5, with **`11/11` `drafted == serial`** on GPU0 and `--tp 2`).
- **All-496-linear `mean_x` cosine mechanism:** Post-RMSNorm input projections have universal means across domains (`cos = 0.913–0.931`), whereas post-SwiGLU output projections (`mlp.down_proj`, `cos = 0.153–0.191`) are strongly domain-specific. Calibrate on disjoint general prose + code (and chat-formatted mix for instruct models) with logged token-ID SHA-256 and `0/0` 6-gram overlap.
- **MoE `shared_only` scaling law:** On 128E–256E MoEs (`Gemma-4-26B`, `Qwen3.6-35B`), a **`2.0–2.54 MiB` `shared_only`** sidecar matches a `122.5 MiB` `all_experts` sidecar (`48x` smaller; `-36.7% / -22.2% / -29.4%` WT2/Code/OOD on `Qwen3.6-35B`) because routed experts see too few tokens under small calibration sets.
- **Mandatory 4-check gate ON SERVED GPU KERNELS (never trust simulated math alone!):** Require (1) WikiText-2 KL 95% block-bootstrap CI `< 0`, (2) Code KL CI `< 0`, (3) held-out OOD chat KL CI `< 0` for instruct models, and (4) reversed-sign `-b` control strictly worse. **`Exp 21` proof:** converter `--cal-chat-template` default passed simulated math on Code (`[-0.05385, -0.00723]`) yet missed on actual served GPU kernels (`[-0.04884, +0.00073]`) -> rejected (`publishable: false`). Always gate on the exact served kernel path!
- **Regime split across bit widths (`Exp 18` & `Exp 20`):**
  - **4-bit & 3-bit:** Cuts KL drift (`-14%` to `-37%` across Qwen3.8 / Qwen3.6 / Gemma-4; transfers zero-shot to Spanish Wikipedia `-17.1% / -19.0%`, Don Quixote `-12.7% / -22.6%`, and `2,048 / 4,096` context `-14.5%` to `-20.6%`), while **total binary task scores stay flat** (at 3-bit `1,024`-token cap, plain GSM8K scores `58/60` vs `57/60` corrected, `p=1.0`, exposing an earlier 384-cap `41 -> 48` reading as a truncation artifact!).
  - **2-bit (`2.26 bpw` `had_int2_g16`):** Genuine statistically decisive task rescue — a single `14.89 MiB` open-loop `BC_open` vector lifted `Qwen3.8-27B` from **`31 -> 93/160` (`72/10`, `p = 1.0e-12`)**, GSM8K **`8 -> 50/60` (`42/0`, `p = 4.5e-13`)**, untruncated GSM8K `6/17 -> 15/17` (`p = 0.0039`), and WT2 PPL `65.2 -> 20.3` (still well below 3-bit `122/160`). Simple open-loop `BC_open` beat sequential closed-loop `BC_closed` in **`6/6`** ultra-low-bit formats.
- **Mandatory Negative Controls (NEVER apply `BiasCorr` blindly!):** Open-loop `BiasCorr` actively **HURTS** models whose weights already compensate for quantization or use post-norm / incompatible scaling:
  - Calibrated `GPTQ-Int4` (`+5.7%` WT2 KL)
  - Trained/QAT ternary `prism-ml/Ternary-Bonsai-2-27B` (`0.653 -> 1.507` weight-diff, `2.112` open act, `9.317` closed act — note Bonsai-2 itself crushes PTQ ternary `2.689` and corrected 2-bit `1.138`, while trailing corrected 3-bit `0.271`)
  - Post-norm `OLMo-2-7B` (`+92%` to `+211%`), `Llama-3.2-3B` (`+17%` to `+43%`), `SmolLM2-1.7B` (`+18%` to `+51%`), `Phi-4-mini` (`+3%` to `+24%`), and `Granite-4.0-h-tiny` `HF-G16` arm.

### 5.4 Cross-Hardware Generality Boundary (Portable Math vs Xe2-Specific Speed)
- **100% Universal (NVIDIA, AMD, Intel, Apple MLX, CPU/NPU):** Pos0-excluded `BiasCorr` + fused epilogue (`~0%` cost), `shared_only` MoE sidecars, 2-bit open-loop rescue, `HF-INT4-G16` quality-per-bit, `V > K` sensitivity (`11/12`), and plain rotated 3-bit KV beating 1-bit QJL (`3.13x`).
- **Uniquely Valuable on Xe2 (Arc Pro B70), Ampere (SM80), RDNA3 & INT8-Only NPUs/CPUs:** Zero-unpack `W4A8-INT8` unlocks the *only* `2x` hardware prefill multiplier on silicon that has `2x` INT8 matrix throughput and **no native FP8/FP4 matrix units**.
### 5.5 `HF-INT4-G16/1` Mathematical Bounds, Killed Dead Ends, Full-$H$ GPTQ & Weights-vs-vLLM Ranking (v3.10.0)

Deep mathematical and real-shard verification of `Had128NoPerm + HF-INT4-G16` (`4.2603 bpw` with `BiasCorr`, `4.2551 bpw` without; `q in [-8..+7]`, `u in {1..16}`, `125` unique integer levels in `[-128..+112]`, all `125` realized on `Qwen3.8-27B`) proved that **the V1 bit container already sits within `0.01 dB` of its weight-MSE optimum** — meaning both the largest quality gains and the largest speed gains live **inside the existing V1 format**, not in inventing a new format:

#### Proven Format Theorems & Real-Weight Bounds
- **Gaussian equivalence after `Had128NoPerm` (`[MEASURED]` + `[THEOREM]`):** Real `Qwen3.8-27B` weights quantize to **`22.12–22.14 dB`** after `Had128`, matching i.i.d. $\mathcal{N}(0,1)$ noise (`22.11–22.13 dB`) under the exact same quantizer. Because any orthogonal rotation of an isotropic Gaussian remains Gaussian, **no larger, global, complex, or learned rotation can materially improve W4A16 weight MSE**.
- **Uniquely forced integer scale set (`[THEOREM]`):** Native Xe2 INT8 DPAS requires $q \cdot u \in [-128, 127]$. With $q \in [-8, 7]$, $-8u \ge -128 \implies u \le 16$. The 16 integers $\{1..16\}$ are the **only** distinct positive integers that fit; a non-uniform scale mapping can only exist as a full 256-byte 2D int8 LUT `T[u][q]` (`+0.30 dB` weight SQNR in 6 Lloyd iterations — Format V3 trade-off).
- **Row-coupling `u` panic falsified on real shards (`[MEASURED]`):** Even on `mlp.down_proj` (`K=17,408`, 1,088 groups/row), `u_mean = 9.40–9.44`, `u <= 3` occurs in only **`0.009%`** of groups (`0.0014%` of total error), and the entire cost of 4-bit row-coupled `u` vs ideal continuous G16 scales is just **`0.37–0.39 dB`** (whereas ideal continuous G32 / FP8-G32 loses **`-0.76 to -0.81 dB`**).
- **True INT32 accumulator bound (`[THEOREM]`):** With $|a| \le 127$ and $|q \cdot u| \le 128$, worst-case dot product is $16{,}256 K < 2^{31}-1$ for **`K <= 132,104`** (not `17,408` or `65,536`).
- **Why Hadamard blinds diagonal weighting (`[THEOREM]`):** Hadamard rotation flattens the **diagonal** of the activation Hessian $H = X^T X$ toward $\operatorname{tr}(H)/K$ while preserving **100% of its eigenvalues**. That explains why diagonal-weighted `ActMSE-CD` (`Exp 15C`) gained almost nothing, whereas **full-$H$ GPTQ/LDLQ** retains the entire eigenvalue spectrum.

#### 7 Attractive Dead Ends Killed (Do Not Spend GPU Hours)

| Proposed Idea | Verdict | Evidence / Proof |
|---|---|---|
| Bigger / global / `R1` / SpinQuant / FlatQuant rotation for W4A16 | **KILLED** | `-0.12` to `+0.005 dB` weights, `<= +0.14 dB` held-out outputs (`[MEASURED]` + Gaussian invariance `[THEOREM]`). Only helps W4A8 activation crest (`+2.0% / +4.5%` KL ceiling — low ROI). |
| Complex unitary / DFT / FFT / phase-butterfly rotation | **KILLED** | Welch / $\ell_\infty$ optimality `[THEOREM]`: real Sylvester $H_B$ already achieves global minimum coherence $1/\sqrt{B}$; real embedding $\Phi(U)$ doubles storage without lowering coherence. |
| Per-head `R2` (V–O) rotation on gated-attention / GDN models | **KILLED** | Models with `attn_output_gate=true` apply elementwise $\sigma(\text{gate})$ right before `o_proj`, breaking $R_2$ commutativity (`[THEOREM]` + `[SOURCE-VERIFIED]`). |
| Optimized sign vectors $s^* \in \{-1,+1\}^K$ | **KILLED** | Layer MSE spread is `0.237%` (`~0.005 dB` ceiling `[MEASURED]`). |
| Harder `d_row` clipping or joint `(d, u, q)` coordinate descent | **KILLED** | Already uses 6 clipped ratios (`0.76..1.06`); extending to `0.40` gains `+0.006–0.014 dB`; `Exp 15C` `MSECD` KL unchanged (`0.03193` vs `0.03196`). |
| `FP8-E4M3` G32 scales | **KILLED** | Even ideal continuous G32 scales lose **`-0.80 dB`** vs G16 (`[MEASURED]`). |
| "Centered-Hessian GPTQ + BiasCorr is orthogonal" | **FALSIFIED OOD** | In-sample gain is `<= 0.06 dB`; **out-of-sample, uncentered GPTQ beats or ties centered+BC in `11/12` held-out cells** (up to `+1.17 dB`) because `BiasCorr` is a constant vector while uncentered GPTQ suppresses per-token mean scaling error $\Delta W \hat{\mu} a_t$ (`[THEOREM]` + `[MEASURED]`). |

#### Highest-ROI Quality Lever (Zero Format Change, Zero Runtime Cost): Full-$H$ Uncentered GPTQ Inside V1
- **Algorithm:** Keep exact V1 container (`d_row` from RTN, `u` lazily selected at each group start, `q in [-8,7]` placed sequentially via full-$H$ GPTQ error feedback with uncentered $H$, sequential closed-loop inputs).
- **Measured L0 signal (`[MEASURED]`):** On held-out WikiText-2 + disjoint Python stdlib with `65,536` calibration tokens, `L0 in_proj_qkv` and `in_proj_z` gained **`+3.41 to +4.28 dB`** output SNR over `RTN + BiasCorr` (projected **`-25% to -45%` 64L KL** `[HYPOTHESIS-UNTESTED]`, enough to challenge or beat `TFQ3-4b` data-free inside V1!).
- **Mandatory sample-size law (`n >> K`):** At `1,024` calibration tokens on `mlp.down_proj` (`K=17,408`), GPTQ overfits catastrophically (`44.7 dB` train SNR, **`-0.17 to -1.39 dB` held-out**). Use **`>= 256K` mixed calibration tokens** and always gate on a cheap 2-layer pilot (`L3` + `L40` `down_proj`, pass gate `>= +1.0 dB` held-out SNR over `RTN+BiasCorr`) before paying for a full 64-layer conversion.
- **Interaction with `BiasCorr`:** After uncentered GPTQ, mean error drops to `0.2–0.3%` of total error and `BiasCorr` adds `<= 0.01 dB` per layer; re-run the 4-check served-kernel `BiasCorr` gate after GPTQ lands rather than assuming they stack.

#### Deep-Layer GPU1 Verification of Full-$H$ Uncentered GPTQ Inside V1 (`Exp 19-Pilot` & `Exp 19-Pilot-B`, v3.11.0)
Measured on GPU1 (`Qwen3.8-27B` BF16 streamed across `L0..L40`, exact `xe2_dpas_native_v1` pack/unpack round-trip `max_abs == 0.0` on every tensor, `261,632` pos0-excluded tokens with `0/0` 6-gram overlap against frozen WT2 & Code eval windows):
- **Deep-layer gains hold across all 17 tested projections (`L0`, `L3`, `L39`, `L40`) — zero regressions, zero format/kernel changes:**
  - `L0` (`261K`, `damp=0.01`): `+4.12` to **`+4.86 dB`** across all 5 projections (`down_proj +4.86 dB`, `gate_proj +4.71 dB`, `in_proj_qkv/z +4.52 dB`, `out_proj +4.12 dB`).
  - `L3` (first full-attention): `self_attn.o_proj` **`+5.45 dB`** (`~3.5x` lower MSE!), `q_proj` **`+2.85 dB`**, `mlp.gate_proj` **`+2.14 dB`**, `mlp.down_proj` (`K=17,408`) **`+1.19 dB`** (`+1.25 WT2 / +1.13 Code` at `damp=0.35`).
  - `L39` (deep full-attention): `self_attn.o_proj` **`+3.35 dB`** (`20.41 -> 23.76 dB`), `q_proj` **`+2.42 dB`**, `mlp.gate_proj` **`+1.39 dB`**, `mlp.down_proj` **`+0.69 dB`** (at `damp=0.05`).
  - `L40` (deep GatedDeltaNet, full-alphabet stdlib): `in_proj_qkv` **`+2.26 dB`**, `out_proj` **`+1.64 dB`**, `mlp.gate_proj` **`+1.52 dB`**, `mlp.down_proj` **`+0.86 dB`** (`+1.22 WT2 / +0.50 Code` at `damp=0.35`).
- **Empirical `n >> K` overfitting curve on `mlp.down_proj` (`K=17,408`):**
  - `L3.down_proj`: `16K` = `-2.12 dB` -> `65K` = `-0.79 dB` -> `261K (d=0.01)` = `+0.53 dB` -> `261K (d=0.05)` = `+0.78 dB` -> `261K (d=0.20)` = `+1.11 dB` -> **`261K (d=0.35)` = `+1.19 dB`**.
  - `L40.down_proj`: `16K` = `-2.47 dB` -> `65K` = `-0.22 dB` -> `261K (d=0.01)` = `+0.48 dB` -> `261K (d=0.05)` = `+0.69 dB` -> **`261K (d=0.35)` = `+0.86 dB`**.
- **Per-Projection Marchenko–Pastur Shrinkage Damping Rule (do NOT use one global `damp=0.01`):**
  - Dense RMSNorm-fed attention inputs (`q/k/v/o`, `in_proj_qkv/z/a/b`, `out_proj`, `K=5120–6144`): **`damp = 0.05`** (preserves `+2.2` to `+5.45 dB` without deep-layer overfitting).
  - `mlp.gate_proj` / `up_proj` (`K=5120`): **`damp = 0.10`** (`+1.50` to `+2.14 dB`).
  - Sparse-SwiGLU `mlp.down_proj` (`K=17,408`, lower effective active-neuron sample count): **`damp = 0.35`** (`+0.3` to `+0.66 dB` better held-out than `damp=0.01`!).
- **Un-normalized SwiGLU Hessian energy imbalance (`[MEASURED]`):** After RMSNorm (`attn_in`, `attn_out`), `tr(H_prose) / tr(H_code)` is `0.92–1.01`, but directly after un-normalized SwiGLU (`mlp.down_proj`), `tr_prose / tr_code` swings from **`2.86x`** at `L3` (silently weighting unweighted `H` 74% prose / 26% code; trace-balancing boosted L3 Code by `+0.39 dB`) to **`0.75x`** at `L40`. Always audit domain Hessian trace ratios on mixed calibration corpora.
- **Three confirmed V1-GPTQ implementation invariants:**
  1. **Uncentered GPTQ absorbs `BiasCorr`:** across all 17 tested projections, adding post-GPTQ `BiasCorr` changed held-out SNR by **`0.00 to +0.01 dB`**.
  2. **`d_row` from RTN strictly beats unclipped `amax/112`:** across all 17 projections, keeping RTN's `d_row` beat `amax/112` by **`+0.07 to +0.10 dB`** with saturation fraction `< 0.0008`.
  3. **Xe2 Hybrid CPU/XPU GPTQ Execution:** accumulate `H = X_rot^T X_rot` on XPU in FP32 (flushing every 8 mini-batches to CPU FP64), compute `torch.linalg.cholesky` **once per shared input group** in CPU FP64 (`1.1 s` for `K=5120`, `31.3 s` for `K=17,408` — XPU falls back to CPU anyway), then run the `bs=128` GPTQ block update on XPU in FP32 (`< 2 s`). Only **4 Choleskys/layer** cover all 7–8 decoder linears (`~53 min` for full 64-layer sequential closed-loop 27B conversion).

#### Full 64-Layer Closed-Loop True-Causal Breakthrough (`Exp 19-Full`, v3.12.0 — ZERO Format/Kernel Change)
Quantizing all **496 decoder linears** of `Qwen3.8-27B` sequentially (closed-loop quantized calibration inputs, `261,632` pos0-excluded tokens across 256 WT2-train + 256 full-alphabet Python stdlib sequences with `0/0` 6-gram eval overlap, `d_row` from RTN, per-projection shrinkage `0.05 / 0.10 / 0.35`, `max_abs == 0.0` V1 pack/unpack parity on all 496 modules; `90.4 min`, `331.7 kJ` on 1× B70) and scoring on the exact `Exp 15A` 64-layer true-causal `2 × 2,044`-token WT2/Code harness (`max_abs_diff == 0.0` against BF16 cache):

| 64-Layer True-Causal Arm | WT2 KL | WT2 PPL | WT2 Top-1 | Code KL | Code PPL | Code Top-1 | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `BF16_reference` | `0.000000` | `7.798` | `100.00%` | `0.000000` | `2.374` | `100.00%` | Exact frozen cache parity (`0.0`) |
| `shipped_HF_G16_W4A16_BC` (`RTN+BC`, `496` mods) | `0.027078` | `7.947` | `94.32%` | `0.128974` | `2.541` | `91.73%` | Shipped V1 baseline (`4.260 bpw`) |
| `shipped_HF_G16_W4A8_BC` (`RTN+BC`, `496` mods) | `0.027611` | `7.942` | `94.47%` | `0.134799` | `2.555` | `91.68%` | Shipped V1 live INT8 DPAS |
| `TFQ3-4b matched400 DF` (trellis, Exp 15A) | `0.025285` | — | — | `0.110420` | — | — | 400 mods, Viterbi trellis |
| `TFQ3-4b matched400 +BC` (trellis+BC, Exp 15A) | `0.018522` | — | — | `0.088788` | — | — | 400 mods + BiasCorr |
| **`V1_GPTQ_W4A16_DF` (exact V1, ZERO BiasCorr!)** | **`0.016430`** | **`7.891`** | **`95.01%`** | **`0.089716`** | **`2.515`** | **`93.10%`** | **`-39.32%` WT2 / `-30.44%` Code KL** (`p=1.00000`, `4.255 bpw`) |
| **`V1_GPTQ_W4A8_DF` (exact V1, INT8 DPAS!)** | **`0.017249`** | **`7.879`** | **`94.96%`** | **`0.094046`** | **`2.517`** | **`93.05%`** | **`-37.53%` WT2 / `-30.23%` Code KL** (`p=1.00000`) |
| `V1_GPTQ_W4A16_plusBC` / `_minusBC` (control) | `0.016412` / `0.016225` | `7.892` | `95.16%` | `0.089672` / `0.089544` | `2.521` | `93.30%` | **4-check BC gate FAILS (`p=0.59/0.52`, `-BC` ties `+BC`) — drop BC!** |

- **Landmark result (`[MEASURED-RECEIPT]`):** A pure-scalar, DPAS-native V1 checkpoint (`xe2_dpas_native_v1`, zero runtime overhead, zero format/kernel changes) with closed-loop Full-$H$ uncentered GPTQ **beats TensorFold's Viterbi-trellis `TFQ3-4b` DF by `-35.0%` WT2 KL and `-18.8%` Code KL**, and even **beats `TFQ3-4b + BiasCorr` on WT2 KL (`0.01643` vs `0.01852`, `-11.3%`)** while tying on Code (`0.0897` vs `0.0888`) despite quantizing 96 more tensors.
- **Paired 32-token within-window block bootstrap (`10,000` draws):** `V1_GPTQ_W4A16_DF - shipped_HF_G16_W4A16_BC` = **`-0.010648` WT2** (95% CI `[-0.01458, -0.00718]`, `p = 1.00000`) and **`-0.039258` Code** (95% CI `[-0.05002, -0.02937]`, `p = 1.00000`).
- **4-Check `BiasCorr` Gate Post-GPTQ:** `V1_GPTQ_W4A16_plusBC - DF` is statistically null (`-0.000018` WT2 `p=0.587`, `-0.000044` Code `p=0.516`) and the sign-flip negative control `-BC` (`0.016225 / 0.089544`) is indistinguishable. **Rule:** omit `bias_corr` on uncentered V1-GPTQ checkpoints (saves `14.9 MiB` and keeps the epilogue branch-free).

#### Master Decision Ranking: Weights/Converter vs. vLLM/Kernel Upgrades (All Inside V1)

| Domain | Rank | Change | Status & Expected Impact | Pass / Kill Gate |
|---|---:|---|---|---|
| **vLLM / Kernel** | **1** | **Dual-zebin GRF split:** compile decode/sk4/actq at **128 GRF**, tall prefill at **256 GRF** | `[HYPOTHESIS]` **`+1.0 tok/s` (`C=1`), `+1.0–1.5 tok/s/req` (`C=4/8`)**; fixes 1.25-wave EU stall on `N=5120` | **Bit-exact** greedy SHA-256; check `m4` spill report |
| **vLLM / Kernel** | **2** | **Small-M DPAS decode (`M=1..32` W4A16-on-DPAS or Digit-DPAS) + real `m3` + bisect `exp8a` `M=4` regression** | `[HYPOTHESIS]` **`C=4`: `+45–50%` (`20 -> ~29–30 tok/s/req`)**, **`C=8`: `+22–26%` (`21.4 -> ~26–27`)**, halves `M=3`, kills `M=4->5` precision cliff, unlocks **MTP** | Flat `M=1..32` curve + full KL & exact-answer parity gate (`DNR-009`) |
| **Weights / Converter** | **3 (DONE — SHIPPED RECEIPT)** | **Full-$H$ Uncentered GPTQ into V1 (`261K` full-alpha corpus, `0.05/0.10/0.35` shrinkage, closed-loop)** | `[MEASURED-RECEIPT]` **64L WT2 KL `-39.32%` (`0.0271 -> 0.01643`), Code KL `-30.44%` (`0.1290 -> 0.08972`)**, `p=1.00000`, **beats TFQ3-4b DF by `-35% / -19%`**, 0 runtime cost, drops `BiasCorr` (`4.255 bpw`) | **PASSED ALL GATES** (`0.0` V1 pack parity on 496/496 modules; `-BC` null confirmed) |
| **vLLM / Kernel** | **4** | **Fix `v0.2.0` default `w4a16 -> Triton` fallback at `M>=5`, log all fallbacks, fix false `K<=17408` guard** | `[SOURCE-VERIFIED]` Hygiene bugfixes preventing silent multi-× slowdowns | Zero silent Triton fallbacks under `HF_INT4_G16_BACKEND=native` |
| **vLLM / Kernel** | **5** | **Single-pass in-register `actq` (`+2%` prefill) + `A8` pre-expanded int8 prefill diagnostic (`16x` A-tile re-read)** | `[HYPOTHESIS]` Up to **`+28–30%` prefill (`1.28x -> ~1.7–1.8x` vs GPTQ)** if A-tile re-reads are the limiter | If pre-expanded int8 hits `>= 250 TOPS`, fix unpack; if `~170 TOPS`, add SLM-shared A / 32-col tile |
| **Weights (V3 opt.)** | **6** | **2D int8 LUT `T[u][q]` (`256 B/tensor`)** or **per-projection `BiasCorr` shrinkage** | `[MEASURED]` `+0.30 dB` (`T[u][q]`) or `-2% to -4%` KL (shrinkage — only if GPTQ is not adopted) | Kill `T[u][q]` if `M=1` decode regresses `> 2%` or KL win `< 3%` |

- **Live served-kernel `vllm serve` A/B (`Exp 19-Live`, v3.13.0 — `vllm/vllm-openai-xpu:v0.31.0`, `HF_INT4_G16_BACKEND=native`, `HF_INT4_G16_MODE=auto`, `0` Triton fallbacks):**
  - Drop-in `V1_GPTQ_DF` (`496/496` linears, `0` `bias_corr`, `18.45 GiB`) vs shipped `V1_BC` (`496/496` linears + `bias_corr`, `18.47 GiB`) on identical `2 x 2,044`-token served echo-logprob windows:
    - **WT2 served PPL:** `7.95599` (NLL `2.07393`) -> **`7.88621`** (NLL `2.06512`, delta `-0.06978` PPL / `-0.00881` NLL, `bootstrap P(Δ<0)=0.952`, n.s. at `n=2,044`; matches offline W4A8 `7.879` to **`+0.09%`**).
    - **Code served PPL:** `2.55646` (NLL `0.93862`) -> **`2.51799`** (NLL `0.92346`, delta `-0.03847` PPL / `-0.01516` NLL, `bootstrap P(Δ<0)=0.834`, n.s. at `n=2,044`; matches offline W4A8 `2.517` to **`+0.05%`**).
    - **Throughput parity:** `C=1` decode (256-tok 3-rep median) `29.92 tok/s` vs `29.69 tok/s`, 2K prefill `2,533.3 tok/s` vs `2,496.5 tok/s` (note: `v2` reused a warm server at `72 C`; treat as speed parity, not a cooled speedup); `8/8` DNR-009 any-case canaries (`7/8` exact, `prime="No"`, `sumsq=14`) and `3/3` greedy sanity prompts PASS.

- **V12 7-domain OOD + 2K long-context + W4A8 3-arm `BiasCorr` gate (`Exp 23-OOD`, v3.14.0 — `500.4 s`, `57.6 kJ` GPU1, cool `39->58 C`, `BF16` cache `max_abs=0.0`):**
  - **Quality default for dense `Qwen3.8-27B`:** `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` (`v2`, `2,191/2,191` per-tensor byte-SHA256 verified, `0` `bias_corr`, `90.4 min` one-time conversion); keep `SergiioB/Qwen3.8-27B-HF-INT4-G16-BC` on immutable `v1` RTN+BC (`11.5 min` streaming CLI path) so all V10/V11/Exp22 citations remain exact.
  - **7/7 domain wins (W4A16 KL vs BF16, zero OOD regression):** `wt2_512` `0.02708->0.01643` (`-39.3%`, `P=1.000`, sig), `code_512` `0.12897->0.08972` (`-30.4%`, `P=1.000`, sig), `ood_chat_512` `0.05389->0.04754` (`-11.8%`, `P=0.964`, directional), `es_wiki_512` `0.01639->0.01432` (`-12.6%`, `P=0.999`, sig), `es_quixote_512` `0.16220->0.15938` (`-1.7%`, `P=0.633`, neutral/pos), `wt2_2048` `0.02141->0.01408` (`-34.3%`, `P=1.000`, sig), `code_2048` `0.12215->0.08904` (`-27.1%`, `P=1.000`, sig). Combined V11 all-3 (`WT2+Code+OOD-chat`): `0.06998->0.05123` (`-26.8%`, CI `[-0.02333, -0.01447]`, `P=1.000`).
  - **Post-GPTQ `BiasCorr` fails gate on BOTH W4A16 AND W4A8:** W4A16 delta `-0.000018` (`P=0.587`) is below the `~2e-4` noise floor (`-BC` moved `-0.000206`); W4A8 3-arm gate (`DF` vs `+BC` vs `-BC`, `8,176` closed-loop cal tokens) returns `pass_4check_ood: false` — sign-flipped `-BC` beats `+BC` on OOD-chat (`0.04651` vs `0.04840`, `P(+BC < -BC)=0.0363`), and `+BC` degrades 2K long-context W4A8 (`+3.7%` WT2, `+4.7%` Code).

---

### v3.15.0 Addendum: Multi-Family V2 Full-H GPTQ (`Nanbeige4.3-33B` + `Gemma-4-26B-A4B-it` MoE), `--chat-template` Calibration Law, `V2_GPTQ_AUTO` Parity Arm, & Bit-Budget Math (`vllm-hf-int4-g16-xpu@v0.4.1`)

All receipts below were measured on **1x Intel Arc Pro B70 (`32 GB`, `230 W`)** on stock `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` with [`vllm-hf-int4-g16-xpu@v0.4.1`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/releases/tag/v0.4.1) (`f24153d`, GPU pytest **`970 passed, 1 skipped, 0 failed`**, `0` plugin Triton fallbacks) and published in Cookbook `v1.27.0`:

1. **Second Dense Family Confirmed (`Nanbeige4.3-33B`, `hf_int4_g16/1`, `SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ`):**
   - `364/364` decoder linears quantized (`1,199` tensor payloads + `11/11` non-weight files SHA-256 bit-verified, zero `bias_corr`).
   - Offline causal KL vs RTN W4A16: **`-62.6%` WT2 (`0.0477` vs `0.1277`) / `-61.7%` Code (`0.0458` vs `0.1195`)** at W4A16, and **`-49.6%` / `-55.0%`** at W4A8 (`0.0644 / 0.0538`); all paired 95% CIs exclude zero.
   - Served-vs-offline PPL parity (`HF_INT4_G16_MODE=auto`): **PASS** (`WT2 34.42` vs `34.62 = 0.58%`, `Code 6.797` vs `6.780 = 0.26%`).
   - Speed (`fp8` KV, reasoning, 512 out, n=3): **`27.63 / 26.35 / 23.19 tok/s`** at `0 / 8K / 32K`; deterministic 26-item battery `20/26` (no same-session BF16 ref; disclosed honestly).

2. **First Verified MoE Full-H GPTQ (`Gemma-4-26B-A4B-it`, `hf_int4_g16/2`, `SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`):**
   - `205` dense linears + `11,520` routed expert matrices (`Had128 + Had64`, `--min-expert-tokens auto = max(64, hidden_size) = 2816`, `9,919` GPTQ-solved, `602/3,840` cold experts on RTN, `0` stability-guard fallbacks, `35,923/35,923` tensors + `10/10` non-weight files bit-verified).
   - **Law (Instruction-Tuned `-it` Calibration):** Raw prose/code rows — even prefixed with `<bos>` — put `google/gemma-4-26B-A4B-it` severely off-distribution (`BF16 WT2 PPL = 29,406.8`, `Code = 279.6`), breaking served PPL parity (`5.10%` Code) and regressing eval (`19/26`). Wrapping rows with `--chat-template` (`apply_chat_template([{"role":"user","content":"Write out the following document."}], add_generation_prompt=True)`) and scoring from `eval_start_pos = 19` restores normal BF16 PPL (`25.49` WT2, `12.17` Code).
   - **Law (`ood_chat` Rendering):** Calling `apply_chat_template([user, assistant], tokenize=False)` omits Gemma-4's `<|channel>thought\n<channel|>` header, and concatenating conversations injects mid-sequence `<bos>` tokens (exploding BF16 PPL to `36,130`). Render single-turn prompts with `add_generation_prompt=True` + assistant reply and strip any mid-sequence `<bos>`.
   - **Law (MoE Mixed-Precision Parity Arm `V2_GPTQ_AUTO`):** Live `HF_INT4_G16_MODE=auto` runs dense=W4A8 + experts=W4A16 (refusing expert W4A8). Comparing live serving to offline `V2_GPTQ_W4A8` fails Code parity (`1.041%`); comparing to **`V2_GPTQ_AUTO`** (dense W4A8 + experts W4A16) passes cleanly and identically to 4 decimals across two independent fresh boots (`GPTQ_1` & `GPTQ_2`: **`WT2 24.7174` vs `24.9014 = 0.739%`**, **`Code 12.2540` vs `12.1614 = 0.761%`**; `RTN_ctrl`: `0.323% / 0.983%`).
   - **Interleaved Same-Session Receipt (`GPTQ_1 -> RTN_ctrl -> GPTQ_2`, `--kv-cache-dtype auto`, `230 W`):**
     - Offline causal KL (`V2_GPTQ_AUTO` vs `RTN_W4A16`): **`-68.0%` WT2 (`0.0460`)**, **`-69.9%` Code (`0.0561`)**, **`-66.7%` OOD Chat (`0.4512`)**, all paired 95% CIs exclude zero (`P(A < B) = 1.000`). Dense W4A8 vs W4A16 overhead is statistically zero on WT2 (`p = 0.275`) and Code (`p = 0.350`).
     - Paired 26-item greedy battery (`seed 4242`): **`17/26` (RTN) -> `20/26` (`GPTQ_1` == `GPTQ_2`)**, **`3 fixed, 0 broken`** (`exact.string.transform`, `tool.email.arrays_and_body`, `tool.refusal.no_applicable_tool`), `0/0` diff across fresh boots.
     - Depth throughput (`0 / 8K / 32K`, 256 out, n=3 medians): **`86.04 / 58.24 / 40.49 tok/s`** (`GPTQ_2`: `86.02 / 58.24 / 40.56`; `RTN_ctrl`: `85.83 / 58.23 / 40.62`), energy **`2.04 / 11.81 / 112.45 J/tok`** (zero throughput penalty vs RTN).

3. **Bit-Budget Law (`HF-INT4-G16` vs `MLX-4bit G64`):**
   - `HF-INT4-G16` uses **`4.26 bpw`** (`4b` weight + `4b` hierarchical micro-scale per 16 + FP32 row scale) — strictly **fewer bits per weight** than default asymmetric `MLX-4bit G64` (`4.50 bpw`: `4b` + FP16 scale + FP16 bias per 64). Both `G32 -> G16` (`+1.03 dB` weight SQNR) and `Had128/64` (`-15%` OOD chat KL vs no-rotation control `1.167` vs `1.346` on Gemma-4) contribute independently.

4. **Native-Format Fine-Tune Drop-In Rule (`Caveling 2 Mini` / `Inkling 2 Mini`, `DNR-040`/`DNR-041`):**
   - Never convert already-4-bit native NVFP4/MXFP8 checkpoints to `HF-INT4-G16`. Run a per-tensor SHA-256 census against the base model first (`caveman-so/caveling-2-mini@682ec7d2`: only 168 BF16 attention tensors changed; all NVFP4/MXFP8 experts & DSpark `mtp.safetensors` are byte-identical -> instant drop-in on `vllm-inkling2-xpu` + CUTLASS Xe2 + ESIMD + Hybrid SDPA + DSpark `k=7`, achieving **`92.7 / 86.0 / 67.2 / 71.2 tok/s`** @ `0/8/32/64K` `effort=0.9` and **`102.1 tok/s`** @ 8K `effort=0.2`).

5. **Reduced-Vocab Opt-In INT4 Draft Head (`build_draft_head.py`) & `1-ULP` FP32 `d_row` Reduction (`a8851b2`):**
   - Multi-thread FP32 reduction for `d_row` can drift by 1 ULP across CPU thread counts while keeping `q_pack`/`u_pack` bit-exact; test exactness on `q_pack`/`u_pack` and 1-ULP tolerance on FP32 `d_row`. Note that `build_draft_head.py` ships the builder/verifier only (no vLLM engine hook).


---

### Host-Resident PLE / N-gram Table Compression Law (`Qwen4-35B-A3B`)

- **Empirical Gaussian rate-distortion limit (`6.02 dB/bit/dim`):** Per-layer embedding (PLE) n-gram tables have near-isotropic Gaussian rows (`kurtosis ≈ 3`, flat eigenspectrum across `D=128`). Sub-4-bit schemes (2-bit scalar, 2–3 bit product quantization) hit the Shannon rate-distortion wall and collapse table SNR (`< 12 dB`).
- **Optimal operating point (`LM4`, `9.54 GiB`):** Row-wise **4-bit Lloyd-Max (`LM4`)** achieves **`20.09 dB` SNR** at half the footprint of INT8 (`9.54 GiB` vs `19.37 GiB`), preserving full model quality while cutting disk and host RAM usage by `9.83 GiB`.
- **Low-RAM host serving (`8–16 GB` RAM):** Pair either `INT8` or `LM4` tables with **`O_DIRECT` NVMe row streaming + a bounded host row cache** (`--ngram-residency auto`, `~4.15 GiB` total RSS) so hosts without `32–64 GB` RAM can still run full 35B-A3B models without OS page-cache thrashing or OOM.

---

### `xe-serve v0.5.0` Qwen4-35B-A3B XeBit 4-Tier Ladder & Sub-4-Bit Xe2 Physics (2026-12-06)

#### Verified `Qwen4-35B-A3B` 4-Tier Runtime-Faithful KL Ladder (`[MEASURED-RECEIPT]`)
Measured directly via `xe-serve v0.5.0 --eval-seq-logits` on **`n = 2,048 (4×512)`/domain (WT2 + Code)** vs unquantized BF16 gold, with default **lossless per-row W8A16 VNNI Hyper-Connections** and **per-row W8A16 `lm_head`** (`0` extra VRAM, `-84%` RMSE vs W8A8 `actq8`, `100%` DFlash-2 compatible):

| Tier | Eff. bpw | Weight VRAM (`12K` Alloc) | Recipe (0-Spill Native Xe2) | WT2 Mean KL ↓ | Code Mean KL ↓ |
|---|---:|---:|---|---:|---:|
| **`XeBit4.3`** | `4.293` | `16.24 GiB` (`16.98`) | W8A16 dense+shared, XeBit3 MoE `gate_up`, XeBit4 MoE `down_proj` | `0.11106` | `0.18396` |
| **`XeBit4.9`** | `4.906` | `18.74 GiB` (`19.48`) | W8A16 dense+shared, XeBit4 all MoE | `0.06581` | `0.11622` |
| **`XeBit6.1`** | `6.113` | `23.66 GiB` (`24.40`) | W8A16 dense+shared + all 40 MoE `down_proj`, XeBit4 `gate_up` | `0.05206` | `0.10755` |
| **`XeBit8.6`** | `8.555` | `32.22 GiB` (`17.84/GPU TP2`) | All-W8A16 INT8 across dense, shared & all 256 routed MoE experts | `0.03194` | `0.06848` |

#### Key Sub-4-Bit & MoE Rules Learned (Do Not Repeat)
1. **Per-row W8A16 VNNI beats W8A8 `actq8` on high-kurtosis anchors (`lm_head`, 4-way Hyper-Connections):** `-84%` RMSE at `0` extra VRAM and preserves `ndiff == 0` DFlash-2 parity. Never drop `hc` or `lm_head` to destructive low bits before exhausting routed MoE (`93.5%` of GPU text weights on Qwen4-35B-A3B).
2. **`DNR-055` (PLE isotropic Gaussian floor):** Never attempt sub-4-bit scalar/PQ compression of the `20.5B` Layer-1 PLE n-gram table (`D=128` flat eigenspectrum collapses `< 12 dB` SNR). Use shipped 4-bit Lloyd-Max (`LM4`, `9.54 GiB`, `20.09 dB` SNR) streamed via `O_DIRECT` NVMe (`~4.15 GiB` bounded RSS).
3. **Sub-4-bit Xe2 Scalar-ALU Roofline Gate (`bmg_g21` & `bmg_g31`):**
   - Xe2 has **no native FP4/FP8 DPAS**; INT8 DPAS (`K=32`) is **2.0× BF16 TFLOPS** (`367 INT8 TOPS` vs `183.5 FP16 TFLOPS` on B70).
   - At `2.0 bpw` on `608 GB/s` B70 (`2.43e12` weights/s), total scalar ALU budget is only **`~4.7 ops/weight`**. Multi-instruction FP16-output trellises (`EXL3 mcg` / `Q4NX` at `~5.25 ops/wt`) saturate scalar ALUs before reaching GDDR6 roofline (`DNR-029`: DPAS-free EXL3 probe was `28.7×–62×` slower).
   - **Rule for `< 3.0 bpw` Xe2 kernels:** Decode MUST be **lookup-free, register-only, `<= ~1.5 ops/weight`**, and land **directly as packed `uint8`/`int8`** for native INT8 XMX DPAS (e.g., `FITQ` `t2`/`t2p5`/`t3` 3-op/4-weight `u32 -> 4×u8` decoder, or integer-grid Lloyd-Max INT8-DPAS).
4. **Keep `gate_up` vs `down_proj` asymmetric:** On SwiGLU MoE (`down_proj` has `K=512` post-SiLU outliers feeding directly into the residual / Hyper-Connections), give `down_proj` more bits than `gate_up` and protect early/late layers + GDN/full-attn projections (`BiasCorr` / `UD` finding: dense attention + shared MLP dominate KL error).


---

## 6. `xe-serve v0.10.0` / `v0.11.0` Quantization & Compression Update

### 6.1 Qwen4-35B-A3B XeBit ladder (source: `docs/QUANTIZATION-TIERS.md`)

| Tier | Effective bpw | Weight VRAM (`12K` alloc) | Runtime recipe | WT2 / Code mean KL | Fit guidance |
|---|---:|---:|---|---|---|
| `XeBit4.3` Compact | `4.293` | `16.24 GiB` (`16.98 GiB`) | W8A16 dense+shared, XeBit3 MoE `gate_up`, XeBit4 `down_proj` | `0.11106` / `0.18396` | 10–16 GB cards with MoE offload; `224K` on B60 |
| `XeBit4.9` Standard | `4.906` | `18.74 GiB` (`19.48 GiB`) | W8A16 dense+shared, XeBit4 all MoE | `0.06581` / `0.11622` | default on B65/B70; `384K` BF16 KV |
| `XeBit6.1` Ultra | `6.113` | `23.66 GiB` (`24.40 GiB`) | W8A16 dense+shared + all 40 MoE `down_proj`, XeBit4 `gate_up` | `0.05206` / `0.10755` | `192K–224K` on B70; `768K` on 2×B60; `1M+Vision` on 2×B70 |
| `XeBit8.6` Max | `8.555` | `32.22 GiB` (`17.84 GiB/GPU` TP2) | all-W8A16 INT8 dense, shared, and 256 routed experts | `0.03194` / `0.06848` | `896K` on 2×B70; near-lossless quality rung |

The quality figures are runtime-faithful `--eval-seq-logits` results on `n = 2,048 (4×512)` windows per domain against BF16 gold, not cross-harness perplexity numbers (`docs/QUANTIZATION-TIERS.md`).

### 6.2 KV-cache compression ladder (sources: `CHANGELOG.md`, `docs/AGENT-UPGRADE-v0.10.0.md`, `docs/AGENT-UPGRADE-v0.11.0.md`)

- **INT8 QSA KV:** about `2x` KV VRAM reduction and the established long-context default.
- **Packed INT4 QSA KV (`--kv-quant int4`, v0.10.0):** about **`3.4x`** KV VRAM reduction with XMX prefill and 128-GRF sparse decode (`qwen4_kv_int4` / `_decode128`, `0 B` spill).
- **ManifoldKV (`--kv-quant manifold_2b|3b|4b|5b`, v0.11.0):** **`3.12x–7.53x`** KV compression using zero-byte Cauchy-Schwarz preconditioning, orthonormal in-register FWHT-256, exact `N(0,1)` Lloyd-Max codebooks, asymmetric optimal scaling, and exact 4-token BF16 attention sinks. This is a different design point from scalar INT4: rotation + vector quantization rather than per-element integer quantization.
- **Hardware-MMU unified paged KV + COW Tier-2 dedup:** capacity and reuse systems, not quantization. They change residency economics without changing attention numerics (`docs/AGENT-UPGRADE-v0.9.0.md`).

### 6.3 Weight/activation quantization rules reinforced by v0.10/v0.11

- **W8A16 remains the decode correctness anchor:** dense, shared expert, Hyper-Connections, and `lm_head` use row-wise INT8 weights with BF16 activations; large-batch prefill may use W8A8/XMX as a measured lossy speed arm (`docs/QUANTIZATION-TIERS.md`; `CHANGELOG.md`).
- **Fused FWHT+ActQ is a memory-structure optimization, not a license to change math:** preserve bit-exact rounding/order wherever decode and verify must be M-invariant (`docs/optimization_playbook.md`).
- **W3A8/W4A8 prefill DPAS is now a primitive:** value-returning 2-D block reads, 3-op 16-bit-scale SWAR unpack, and panel swizzles are the correct implementation substrate (`CHANGELOG.md`).
- **DFlash-2 W4A16 is opt-in:** `XE_DFLASH_W4=1` plus a `32K` vocab map reduces draft latency **`1.06 -> 0.92 ms`** while preserving `ndiff = 0/127` in the reported configuration (`CHANGELOG.md`).
- **Sub-4-bit routed weights still face the scalar-ALU unpack roofline:** register-only, few-ops-per-weight decode remains mandatory; ManifoldKV applies the vector-quantization idea to KV, not a blanket proof that 2-bit weights are now free.
