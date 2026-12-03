# ADR-004: Modular Multi-Model Engine, OpenAI HTTP/SSE Server, and Native L0 Peer-Store TP2

- **Status:** Accepted — Agreed with Opus 5.5
- **Date:** 2026-12-03
- **Scope:** `xe2-serve` architecture beyond Phase-0 Gemma-4 CLI.

---

## 1. Context

Phase-0 proved our native C++20 / Intel Level-Zero Xe2 substrate on `Gemma-4-26B-A4B` (`3.46 s` boot, `107.4 tok/s` 0K, `18.79 GiB` at 262K `[measured]`). Extending `xe2-serve` to our full published `HF-INT4-G16` lineup (`Gemma-4-26B-A4B`, `Qwen3.8-27B`, `Nanbeige4.3-33B`, plus `DFlash`/`DFlash2`/MTP/EAGLE-3 drafters) requires clean layer composition, recurrent-state rollback, a real sampler, and production HTTP serving — without hot-path overhead.

---

## 2. Decision

### 2.1 Composable Layer & Model Architecture (Single Virtual Call per Step)
- Hot GPU execution pays **at most ONE virtual call per forward step** (`IModel::prefill`, `IModel::forward_decode_m1`, `IModel::forward_verify_tree`, `IModel::commit_accepted`). Inside a step, layer dispatch is flat and non-virtual.
- **Explicit Layer Composition (`LayerKind { SlidingAttn, FullAttn, GatedDeltaNet }`):**
  - Do NOT lump `Qwen3.8-27B` and `Nanbeige4.3-33B` into one undifferentiated dense engine!
  - `Gemma4Engine`: 25 `SlidingAttn` + 5 `FullAttn` (`k_eq_v`) + parallel Dense + 128-MoE.
  - `Qwen3HybridEngine` (`Qwen3.8-27B`): **48 `GatedDeltaNet` (GDN) recurrent layers + 16 `FullAttn` layers** (supports native MTP head as a first-class drafter peer alongside `DFlash2`).
  - `DenseAttnEngine` (`Nanbeige4.3-33B`, pure Llama/Qwen dense): 100% `FullAttn` layers.
  - `DFlashDraftEngine`: 5-layer `HF-INT4-G16` block-diffusion drafter (`conv_kernel_size=2`, sliding KV, transition lattice, INT4 `fc`, reduced INT4 `draft_head`).

### 2.2 First-Class `SequenceState` Abstraction (KV + Tree Scratch + GDN Recurrent Rollback)
Every active sequence owns a `SequenceState` object holding:
1. **Attention KV storage:** SWA BF16 circular rings (`ring_cap >= W + M_chunk + spec_slack`), full-attention KV (`bf16` / `bf16-shared` / `int8-shared` / `k8v4`), and a **16-slot per-layer Tree-Verify KV scratch buffer** (prevents sibling position collisions and ring overwrites during tree verification!).
2. **Gated DeltaNet (GDN) recurrent state:** per-layer FP32 recurrent state (`128x128` per head, `~151 MB` across 48 layers `[arithmetic]`) + per-layer `conv1d` state (with lightweight `<= 16`-slot per-node `conv1d` scratch). Per ADR-001 §3.3.4, speculative tree verify does **NOT** materialize 16 full GDN states in GDDR6 (`~2.4 GiB`); instead it walks the tree on-chip inside Xe2's `128 KB` SLM (`64 KB`/head) and commits the accepted path once via recompute (`~0.6 ms` `[arithmetic]`).
3. **Explicit State Lifecycle API:**
   - `commit_accepted(accepted_node_indices)` for tree verification (commits accepted scratch KV & recomputes GDN state along the accepted path), and `snapshot(step)` / `rollback(accepted_len)` for linear-chain verification.
   - Commits ONLY the accepted path's KV slots (race-free copy from scratch to committed KV) AND copies `gdn_state_scratch[accepted_leaf]` into the committed GDN state — preventing the recurrent-state snapshot corruption observed in `TENSORFOLD-TWO-CARDS-20261119.md:158` and matching OpenVINO's `num_linear_attention_blocks` requirement!

### 2.3 Sampler, Logprobs, Tokenizer & OpenAI HTTP/SSE Server
- **GPU Sampler Kernel (required by ADR-001 R1!):** Replace argmax-only tail with a deterministic GPU sampler supporting greedy (`T=0`), temperature, top-k, top-p, min-p, repetition/presence penalties, **position-keyed Gumbel noise** (enabling exact `drafted == serial` at `T > 0`!), and top-k/chosen **logprobs** (required for served PPL gates!).
- **Single-Binary OpenAI HTTP/1.1 + SSE Server (`server/`):**
  - Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`.
  - Native `tokenizer.json` BPE/SentencePiece loader + **per-model chat templates** (minimal Jinja subset or compiled template registry) + **reasoning/tool-call output parsers** (`delta.reasoning` + `delta.content`) + **multi-EOS stop sets** loaded directly from `generation_config.json` (e.g. Gemma-4 `[1, 106, 50]`).
  - Exact server-side token usage counts (`DNR-015`).
  - **Concurrency model (explicit):** Phase-1/2 targets **single-stream low-latency (`C=1`) with queued requests** (matching 1-server-per-GPU multi-user topology); continuous batching (`C > 1`) is an explicit Phase-3 milestone.

### 2.4 Native Level-Zero Peer-Store TP2 (Linux Only, Zero oneCCL)
Respecting `DNR-004`, `DNR-020`, `DNR-021`, `DNR-022`, and `DNR-032`:
- **Scope:** **Linux only** (Windows dGPU P2P peer access is unverified and out of scope for TP2; single-GPU Windows `.exe` remains supported via `ze_loader.lib`).
- **Multi-user default:** 1 independent `xe2-serve` process per B70 (2x aggregate, zero collective tax).
- **Single-stream `--tp 2` protocol (DNR-032 mode 2 / TensorFold PR #3586 pattern):**
  - Direct Level-Zero peer memory (`zeDeviceCanAccessPeer` + `zeContextMakeMemoryResident`) with **one dedicated host submission thread per card** and **Intel NEO direct submission ON** (`DNR-020`).
  - **Zero cross-device host-reset/timestamped events** (`DNR-022`).
  - **Memory ordering & safety:** Producer executes a **system-scope release fence** before writing the monotonic completion flag to peer memory; consumer performs an **uncached acquire poll** with a **bounded spin timeout** that sets an explicit device error flag on stall (so a stalled peer can never hang a replayed Level-Zero command list!).
- **Honest TP2 Targets (matching `DNR-004` & `DNR-021`):**
  - Exchange latency targets: **`<= 5 us` at `M=1` decode size (`5.6 KiB` on Gemma-4)** (meeting `DNR-004`'s revisit condition!) and **`<= 20 us` at `160 KiB`** (matching TensorFold's `19.87 us` `[measured]`).
  - End-to-end single-stream speedup target: **`1.25x-1.50x` `[target]`** on Qwen3.8 dense (matching TensorFold's `1.25-1.5x` `[measured]`), and **TBD `[unmeasured target]`** on Gemma-4 MoE (where non-halving kernels, rank-0 drafter work, and expert-parallel vs tensor-split choice dominate over exchange payload per `DNR-021`).

---

## 3. Non-Goals

- Do NOT fork vLLM or add a Python binding layer (`vllm-hf-int4-g16-xpu` remains our upstream vLLM plugin).
- Do NOT ship any new KV format, drafter, or TP2 mode without passing the bit-exact / PPL / NIAH release gates in `BENCHMARK-FORMAT.md` §11.
