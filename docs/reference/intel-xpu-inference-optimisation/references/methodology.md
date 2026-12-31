# Measurement Methodology, Correctness Lanes & Guardrails (Intel Arc Pro B60/B70)

Most apparent speedups or regressions in local LLM tuning are observer bugs, warm-cache leakage, mixed metric classes, or silently relaxed correctness gates. Every publishable B70 measurement obeys these rules.

## 1. Metric Definitions (Never Mix Classes — `DNR-015`)

| Metric | Exact Definition | Never Confuse With |
|---|---|---|
| **Cold prefill rate (`cold_input_tok_s`)** | `actual_prompt_tokens / TTFT_s` on a unique entropy-first prompt (`>= 64` chars leading entropy) with verified `prefix_cache_hits_total` delta `== 0.0` | Engine-native `pp` rate or warm/cache-hit TTFT |
| **Post-first-token decode (`decode_tok_s`)** | `(completion_tokens - 1) / (t_end - t_first_token)` counted with tokenizer/server `usage`, NOT SSE chunks (speculation emits `~3` tok/chunk — the stale `24.6` EXL3 figure was chunk rate!) | SSE chunk rate or `e2e_tok_s` |
| **Decode energy (`decode_j_per_tok`)** | `(energy_end_J - energy_start_J) / (completion_tokens - 1)` from hardware `energy1_input` counter over monotonic seconds | Configured TDP (`230 W`) divided by tok/s |
| **Concurrent throughput (`cN`)** | Total completion tokens across all `N` concurrent streams divided by wall time from first start to last finish | Single-stream `C1` speed (`153 tok/s` was `C16`!) |

## 2. Three-Class Correctness-Lane Framework (Freeze BEFORE Inspecting Outputs!)

Declare the change class in `PLAN.md` **before** running the candidate. Never promote Class 1 -> Class 2 to salvage a failed run, nor demote Class 2 -> Class 1 to kill a near-miss:

| Class | Definition | Terminal Gate | On Divergence |
|---|---|---|---|
| **Class 1 — Bit-identical by construction** | Accessor/layout/precision-preserving rewrites | **Output token IDs `sha256` AND full layer-norm `sha256`** | **REJECT.** No semantic appeal. |
| **Class 2 — Same math, different association / libm** | `sycl::exp` vs `std::exp`, FMA contraction, sum order, fp16 round-trip, CUTLASS tile order | **FP64/FP32 kernel oracle** (`rel-Fro <= 1e-3` or `rel_l2 <= 5e-5`, divergence ratio `<= 10`) + **zero answer-carrying-span token flips** (including special tokens like `<|im_end|> -> <|im_start|>`) + deterministic replay + `>= 1,024`-token coverage | Adjudicated by kernel oracle + answer-carrying span; never gate on accumulated layer-N scalar RMS alone (`RL-222`). |
| **Class 3 — Approximate / precision reduction** | Quantization, INT8 prefill, dropped terms | Separate predeclared quality objective (exact-answer battery + task suite), stricter than Class 2 | Not eligible for Class-2 lane. |

**Libm-vs-logic control:** If recomputing one op the host's way restores norm identity, libm/reassociation is the whole difference; if it does not, there is a logic bug — stop before running the full battery.

## 3. Sampling, Depth & Reproducibility Discipline

- **Public headline speed:** Use the **model card's realistic sampling** (`temperature`, `top_p`, default `reasoning_effort`, fixed output budget e.g. `2,048` tokens, `n >= 3` seeds) across all reachable standard depths (`0`, `8k`, `32k`, `64k`, `128k`, `max`). Label unreachable depths explicitly (`does not fit (largest: N)`).
- **Greedy diagnostics (`temperature=0`, `top_p=1`):** Exactness, attribution, and speculation parity only — never headline greedy speed as realistic serving speed.
- **Reproducibility is a selection criterion:** Verify whether an engine repeats greedy outputs deterministically (`exl3xpu` repeated 78% of items across runs and needed `n=5` to see a 1-item delta).
- **Thinking models (`--reasoning-parser`):** Capture **both** `delta.reasoning` and `delta.content` (plus `delta.reasoning_content`). Record `empty_answer` explicitly; pair high-effort cells that saturate `max_tokens` inside `<think>` with finished-answer cells (e.g. `effort=0.2`).
- **Capacity probes vs speed ladders:** Different `--max-num-batched-tokens` (`1024`/`512` vs `2048`) or output lengths (`128` vs `2048`) belong in separate capacity tables, never merged into the speed ladder.

## 4. Noise Control, Energy & Hardware Safety

1. **Measure on the engine of record:** Always benchmark a candidate against the current fastest adopted route, not a slow fallback arm.
2. **One variable per arm, interleaved controls:** `control -> candidate -> control`, `n >= 3` pairs for screen, `n >= 5` fresh pairs for confirmation. Discard one same-shape warmup after cold JIT.
3. **Thermal & power discipline:** Record as-found `power1_cap` (never alter caps to fake a pass) and restore them at cleanup. Gate non-display cards `<= 55 C`, display cards against their own idle (`<= 68 C`, `DNR-024`), and declare the sustained thermal regime.
4. **Live VRAM tiers (`vram_mm`):**
   - `< 500 MiB`: hard abort.
   - `500–1,023 MiB`: isolated capacity observation only.
   - `1,024–2,047 MiB`: staged C1 / max-context profile.
   - `>= 2,048 MiB`: preferred C1 performance.
   - `>= 3,072 MiB`: concurrency.
   - Diagnostics/arena probes: never allocate beyond `free - 4 GiB` and never stress the display card.
5. **Post-run cleanliness proof:** Verify `min_vram_mib`, `vram_after_mib` restored to baseline, `caps_after_uw` unchanged, and `dmesg_ok` (zero `xe` resets or PCIe AER drops).
6. **Mandatory quality & retrieval battery:** Always include exact in-head arithmetic (the `"14" not "30"` canary that caught `DNR-009`), structured JSON, code state-trace, boundary logic, multi-turn correction, and multi-depth needle retrieval (`1.4K`, `8.5K`, `33.8K`, `135K+`). Six canaries prove only smoke health, never general quality.

## 5. Long-Context Quantized / FP8 KV Quality Gate

Never ship a 256K–512K quantized KV pool on capacity alone — verify that quantization noise does NOT accumulate across the full context window:

1. **Matched BF16 vs quantized KV held-out perplexity:** Build a strictly held-out natural technical prose evaluation slice (`256` tokens, excluded from the prefix corpus) conditioned on `4K, 32K, 64K, 128K, 245K` (and ultra-deep `384K, 496K` beyond BF16's VRAM ceiling). Score via `/v1/completions` with `echo=True, logprobs=1, max_tokens=1, temperature=0` and report `NLL`, `PPL`, `ΔPPL (%)`, and per-token `logprob MAE`.
2. **Dual-needle recall spanning oldest + middle KV:** Bury two unique keys at **`~15%` depth (oldest KV entries)** and **`~55%` depth (middle KV)** inside real prose/code up to the maximum usable context (`245K` and `496K`) and verify **`2/2` exact recall**. For reasoning models, set `max_tokens >= 384` (never `128`, which can saturate `<thinking>` and return empty `content=""`).
3. **Check architecture-level KV bounds:** Check whether the model normalizes/clips K & V before KV storage (e.g., Inkling 2 L2-clips K and RMSNorms V right before KV write, which kept FP8 KV within `-0.48%..+0.41%` PPL of BF16 through `245K`, `3.58` PPL at `496K`, and `2/2` exact recall at `495,964` tokens). Never generalize that result blindly to standard unclipped transformers without re-measuring!


## 6. Adversarial Forensic Review Posture & 13-Point Audit Checklist (v3.9.0)

Before declaring any quantization study, kernel patch, or benchmark ready for publication or upstream PR, run an independent adversarial review (or self-audit) with **this exact forensic attitude** — distilled from 10 rounds of cross-model peer review on the B70 27B quantization study:

### Forensic Review Attitude
1. **Treat every prose claim as guilty until verified against raw JSON receipts, tensor headers, and live `file:line` source.** Never trust a previous pass's summary table.
2. **Zero cheerleading, zero softening.** Lead with the exact verdict and a numbered table of concrete defects (`file:line`, receipt key, severity `HIGH/MEDIUM/LOW`).
3. **Tag provenance strictly and write `unexplained` when a cause is unmeasured.** Separate `[THEOREM]`, `[LIVE]`, `[HISTORICAL]`, `[INFERRED]`, and `[UNTESTED]`. Never invent a plausible story for an anomalous dip (e.g., `mlp_down M=512` `0.92x` stayed `unexplained` even after 8 kernel variants failed to beat oneDNN).
4. **Hunt two-variable confounds relentlessly.** If a prototype changed two things at once (e.g. separate bias kernel + disabling fused `ngen_swiglu`, or `bf16` bias on W4A16 vs `fp32` bias on W4A8), reject attribution immediately.
5. **Demand adversarial null controls, not just positive wins:**
   - **Sign-flipped control (`-b`):** must catastrophically *worsen* KL (verified: `+84.0%` WT2, `+68.7%` Code, DNR drops `8/8 -> 5/8`).
   - **Matched-L2 random-direction control (`>= 3` seeds):** must *worsen* KL (verified: `+28.5–35.0%`).
   - **IEEE `-0.0f` zero-bias path control:** must match `NULL` **`100%` SHA-256 bit-for-bit** across every depth and prompt.
   - **Disjoint calibration corpora:** log exact corpus file list, token-ID SHA-256, and measured 6-gram overlap (`0/0`).
6. **Audit silent fail-open paths and whole-repo blast radius.** Grep every caller of every modified kernel across other model families, reference verifiers, quantization loaders, and argument binders.

### 13 Real Failure Classes Caught by Adversarial Audit (Check Every Time)

| # | Failure Class Caught | Mandatory Prevention Rule |
|---|---|---|
| 1 | **Silent fail-open sidecar load** (printed "loaded" before checking if any key matched) | Track every loaded key (`BiasTracker`); fail closed (`rc != 0`) on any unused/missing key + add a negative test. |
| 2 | **Reference oracle silently dropping new math** (`fp64_ref` overwrote output without bias) | Update FP64/FP32 verification oracles in the exact same patch as the GPU kernel. |
| 3 | **Unsupported quant paths silently ignoring opt-in state** (`W4A8`/`W4A4`/`GPTQ`) | Assert `bias == null` or return an explicit error on every path that does not implement the feature. |
| 4 | **Stale OpenCL kernel args on trailing signature change** (`Dev.launch` sets args by index) | Enforce `CL_KERNEL_NUM_ARGS` arity assertions (`kernelArgs`) at kernel init time. |
| 5 | **Cross-family blast radius** (shared zebins/macros broke another model family's callers) | Grep the entire repo for every touched kernel/macro symbol and update all callers (e.g. Gemma 4). |
| 6 | **Two-variable prototype confound** (`add_bias_f16` also disabled fused `ngen_swiglu`) | Fuse into the epilogue so only one variable changes; never publish prototype speed as feature cost. |
| 7 | **Proxy-vs-shipped checkpoint gap** (re-quantized proxy showed `-12.9%` Code KL while shipped checkpoint was a `-2.77%` null) | Never transfer proxy CIs onto shipped checkpoints; re-measure on the exact shipped artifact. |
| 8 | **Rank-1 DC Mean Trap in uncentered SQNR** (`91–95%` energy in a constant DC vector inflated total SQNR to `34 dB`) | Retire uncentered SQNR; require centered SQNR + full-depth `KL(P_ref || P_Q)` + `blk32` 95% CIs. |
| 9 | **Clock drift & impossible timer algebra** (`2050 vs 2750 MHz` across sessions; `core + FWHT > e2e` by `38–76 us`) | Log `act_mhz`, `temp`, `power_w` per cell; run alternating `b1 -> cand -> b2`; reject runs where `parts > total`. |
| 10 | **Marginal vs wall-clock cost confusion** (`+10.5 s` in-harness vs `229 s` real standalone export) | Report both marginal compute and end-to-end wall-clock artifact generation time. |
| 11 | **Constant/citation drift** (`456` B580 vs `608 GB/s` B70; `0.004` vs `0.0051 bpw`; wrong DNR ID) | Recompute every constant directly from hardware specs, safetensors headers, and ledger files. |
| 12 | **Calibration provenance & shingle overlap** (unpinned 2.6 KB docs slice overlapped eval prompt) | Pin calibration corpus with token-ID SHA-256 and verified 6-gram overlap; use disjoint general text/code. |
| 13 | **Local host hacks & private leaks in diffs** (`build/xpu.zig` compiler workaround, host-specific data mounts, PCI IDs) | Keep host workarounds out of feature patches; scrub all private paths/PCI IDs before publishing. |
| 14 | **Token-cap truncation artifacts** (`384`-tok GSM8K looked like `41 -> 48`, vanished at `1,024` tok `58 -> 57`) | Always run math/reasoning checks at `>= 1,024` tokens and report untruncated subsets separately. |
| 15 | **Simulated-math vs served-kernel gating gap** (`Exp 21` passed simulated math, failed served kernel by `+0.00073`) | Pre-register that the actual served GPU kernels decide pass/fail; never ship a sidecar gated only on simulated math. |
| 16 | **Decode-only metric distortion** (judging a `-10%` decode format without `TTFT + decode` turn time) | Report end-to-end turn wall clock (`TTFT + reply`), `J/turn`, and break-even output length across `8K -> 128K`, and separate cold vs warm prefix-cached regimes. |
| 17 | **Overstating internal AI audits as peer review** | Explicitly disclose single-author single-workstation scope; never call AI-agent audits "human peer review", and never rewrite frozen receipt evidence to satisfy prose-hygiene filters. |
| 18 | **Trusting clean theorems without a 20-line real-shard check** (both "`u <= 4` row-coupling collapse" and "centered GPTQ + BiasCorr is orthogonal" sounded airtight in prose yet failed on real weights/held-out activations) | Before proposing a new format or kernel rewrite, run a read-only Python probe on real checkpoint shards and held-out activations. |
| 19 | **Global 256-GRF compilation on memory-bound decode kernels** (forcing `-ze-opt-large-register-file` onto every kernel halved EU occupancy and turned `N=5120` decode into 1.25 waves) | Compile decode/GEMV/actq kernels in a separate **128-GRF** zebin; reserve 256 GRF strictly for tall DPAS prefill tiles. |
| 20 | **Silent fallback swallowing & default-mode cliff** (`v0.2.0` default `w4a16` silently sent all `M >= 5` batches to Triton with zero logs) | Log every backend fallback once, test with forced `BACKEND=native`, and ensure default mode matches the published benchmark table. |
| 21 | **Hidden double-work dispatch** (`M=3` launching `M=2 + M=1` sequentially and reading weights twice; `actq` reading and rotating `x` twice) | Audit every `M` branch in the C++/Level-Zero launcher and verify exact byte/pass counts per dispatch. |
| 22 | **Calibration sample-size overfitting cliff (`n <= K`)** (`1,024` tokens on `K=17,408` `down_proj` hit `44.7 dB` in-sample and `-1.39 dB` held-out) | Require `n_tokens >> K` (`>= 256K` mixed tokens for `K=17,408`) and always report held-out SNR/KL, never calibration-set SNR. |
| 23 | **Host-environment calibration drift** (reading code calibration from the host's local Python stdlib changes the sidecar across Python versions) | Pin calibration corpora as immutable versioned snapshots with logged SHA-256; never read live system libraries. |
| 24 | **First-shape TTFT stalls hiding inside concurrency aggregate rates** (an `8 s` first-shape stall masked clean `C=4` per-request `-34.7%` as `-29%` aggregate) | Always report per-request steady-state `ms/step` and clean post-warmup reps alongside aggregate tok/s. |

---

## 7. Adversarial Investigation & Multi-Model Swarm Protocol (How to Falsify Before Building — v3.10.0)

This playbook distills the exact mindset and workflow that turned a broad "should we design a better format/rotation?" inquiry into concrete, zero-format-change V1 breakthroughs:

### 7.1 The Investigation Attitude (6 Rules That Beat Guesswork)
1. **Challenge the user's and your own brief first.** Start every report with a "Corrections to the Brief" table (`[SOURCE-VERIFIED]` / `[MEASURED]`). If a suspected bottleneck (`u <= 4` row-coupling, `K <= 17,408` overflow, `M=8` using a 64-row prefill tile, or `G16` scale bytes explaining `C=1` decode) is false in the code or real shards, say so immediately before designing fixes for phantom problems.
2. **Never trust prose theory over a 20-line real-weight probe.** Pure math can prove in-sample bounds (e.g., centered GPTQ minimizes `E||DeltaW x - b||^2` in sample) while completely missing the out-of-sample dominant effect (per-token mean scaling shift `DeltaW * mu_hat * a_t`, where uncentered GPTQ beat centered+BC in `11/12` held-out cells!). Always validate mathematical conjectures on real checkpoint tensors + held-out activations before proposing a new format.
3. **Price the silicon ceiling BEFORE proposing format changes.** Count exact safetensors header bytes per token, divide by measured copy bandwidth (`540.8 GB/s`), and decompose the live `ms/step` gap into (a) irreducible format bytes vs (b) kernel/occupancy/dispatch inefficiency. Only consider a new format (Format V3) if the existing bit container has provably exhausted both converter optimization and kernel efficiency.
4. **Enforce strict provenance tags on every number:**
   - `[THEOREM]` — algebraic/bit-level proof (e.g., `K <= 132,104` int32 bound, Welch $\ell_\infty$ optimality of $H_B$, forced `u in {1..16}`).
   - `[SOURCE-VERIFIED]` — directly read from exact `file:line` or safetensors header.
   - `[MEASURED-RECEIPT]` — reproduced from a pinned JSON receipt.
   - `[MEASURED]` — run live in a read-only probe script (with exact sample size, layers, and seed disclosed).
   - `[HYPOTHESIS-UNTESTED]` — any projected tok/s or end-to-end KL gain not yet measured on the target GPU.
   - Always include an explicit **"Limits / Not Tested / Confounds"** section naming every untested assumption (`GPU0` vs `GPU1`, clock drift, eager vs graph dispatch).
5. **Kill your darlings fast with explicit numeric Kill Criteria.** Every proposed experiment must state its **Pass Gate** AND **Kill Gate** upfront (e.g., *"Test Full-$H$ GPTQ on `L3` + `L40` `down_proj` at `256K` tokens first; kill if held-out SNR over `RTN+BiasCorr` is `< +1.0 dB`"* or *"Test pre-expanded int8 weights in the tall prefill kernel for 1 hour to separate unpack ALU from 16x A-tile re-reads"*).
6. **Always separate Improvements in Weights/Converter vs. Improvements in vLLM/Kernels.** Never mix a converter change and a kernel change in the same A/B arm; ship bit-exact kernel wins first (zero quality risk), then quality-changing kernel/converter wins behind full KL + exact-answer gates.

### 7.2 Multi-Model Adversarial Swarm Pattern (Zero-Overlap Partitioning)
When auditing a complex quantization + kernel stack, partition the problem into orthogonal read-only tracks with complementary roles and cross-examine contradictions:
- **Fast/Free Forensics Workers (line-by-line code, header & ledger census):** Partition cleanly by subsystem (quantizer/converter, decode kernels, prefill DPAS/Triton, layer-by-layer receipt anatomy, full `Exp`/`DNR` chronicle continuity, vLLM plugin/graph dispatch). Keeps zero dead ends repeated and grounds every `file:line`.
- **Pure-Math Specialists (bounds & transforms):** Derive exact rate-distortion, coherence/Welch bounds, orthogonal/complex transform limits, and algebraic foldability across hybrid blocks (e.g., Gated DeltaNet + gated attention).
- **Systems & Microarchitecture Architects (rooflines & kernel designs):** Build per-op `ms/step` budgets, spot hidden routing/fallback cliffs, and propose concrete XMX/DPAS/GRF kernel architectures.
- **Adversarial Empirical Reviewers (ruthless refutation):** Explicitly tasked to **attack every claim in the brief and other tracks** using real-shard Python probes, raw safetensors headers, and raw JSON receipts — killing every attractive idea whose measured delta is `< 0.2 dB` or physically capped by silicon bandwidth.

### 7.3 Interleaved `A -> B -> A` Repeatability & Community Hardware Intake (v3.15.0)
- **Always bracket an incumbent A/B with a second fresh boot (`GPTQ_1 -> RTN_ctrl -> GPTQ_2`):** One pass proves improvement over the baseline (`17/26 -> 20/26`, `3 fixed, 0 broken`); the second fresh boot proves zero thermal drift and bit-exact determinism (`GPTQ_1 == GPTQ_2` to 4 decimal places on served PPL and `0/0` diff on the 26-item greedy battery).
- **External hardware intake without lowering rigor:** When your lab only holds one GPU SKU (e.g. `2x B70`), ship a `docs/COMMUNITY-TESTING.md` guide, a structured `community-reports/TEMPLATE.md`, a PR checklist, and a 1-click GitHub Issue template requiring exact hardware shape, `ocloc` target, image digest, plugin commit, `pytest` summary, and verbatim errors — welcoming failures and partial runs equally with passes.
### 7.4 Harness Integrity & Anti-Reward-Hacking Audit

When the same agent or optimization loop writes the kernel change, runs the benchmark, and reports the headline, it can silently optimize the test instead of the engine. Audit four items before accepting or publishing any speedup:

1. **Freeze the harness before touching code:** Pin the prompt file (`sha256`), output budget (`>= 128` output tokens for sustained decode; never headline 20-token bursts), sampling settings, and timing script before tuning. Baseline and candidate arms must receive the exact same treatment; never count a gain achieved by relaxing a test constraint.
2. **Workload representativeness (no predictability inflation):** Repetitive filler prompts (e.g. synthetic NIAH haystacks or low-entropy strings) artificially inflate speculative-decoding acceptance and distort long-context timings. Label NIAH cells strictly as retrieval/capacity probes; back public decode and speculative-acceptance rates with non-repetitive real text or code under model-card sampling.
3. **Explicit three-way precision disclosure:** State **weights, activations, and KV cache precision** (`auto`/BF16, `fp8`, `k8v4`, `4bit_nc`, etc.) beside every published rate and flag any change between arms. Lowering KV precision is valid only when disclosed next to the speed number and paired with a served quality/perplexity delta against the BF16/`auto` KV reference.
4. **No flattering numerator/denominator arithmetic:** Keep **TTFT**, **cold input rate**, **per-request post-first decode**, and **multi-stream aggregate throughput (`C > 1`)** in separate columns. Never fold prefill and decode into one headline, never count unverified/rejected draft tokens, and never present batch throughput as single-user latency.
