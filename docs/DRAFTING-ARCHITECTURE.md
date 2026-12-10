# Xe2 Drafting & Inference Architecture Playbook (`xe-serve`)

This document captures the architectural principles, Xe2 (Battlemage) silicon physics, speculative drafting designs, and memory/serving primitives of `xe-serve` (`v0.14.0+`) so that whenever a new model drops — **`Qwen4-27B Dense`**, a larger MoE, a new hybrid GDN/Mamba family, or a new dense Gemma/Llama model — contributors can apply the right optimizations on Day 0 instead of rediscovering them.

---

## 1. Intel Xe2 Silicon Laws (`bmg_g21` & `bmg_g31`)

Every design choice in `xe-serve` follows three hardware realities of Intel Arc Battlemage GPUs (`~400–456 GB/s` sustained GDDR6, high BF16/INT8 XMX DPAS throughput, 256-GRF vs 128-GRF register files with strict **0-spill** discipline, and separate CCS compute + BCS copy engines):

1. **Single-token decode (`M = 1`) is overwhelmingly memory-bandwidth bound.** Adding small XMX compute per loaded weight byte is nearly free; adding extra weight reads or extra eager Level-Zero launches hurts immediately.
2. **Verify cost ratio `V(M) / V(1)` separates Dense from Sparse MoE completely:**

| Model Topology | Active bytes at `M = 1` | Active bytes at `M = 8` verify | Verify cost ratio `V(8) / V(1)` | Optimal Speculative Regime |
|---|---|---|---|---|
| **Dense 12B–33B** *(e.g. `Gemma-4 12B`, future `Qwen4-27B Dense`, `Qwen3.8-27B`)* | Full model weights once | **Same weights once!** (`M <= 16` stays bandwidth-bound on XMX) | **`~1.05x–1.15x`** | **Wide parallel block drafters (`DSpine B=16`, `XeDraft`, `DFlash-2`, `K = 7..15`)** — massive `3x–5x` speedup ceiling! |
| **Sparse MoE** *(e.g. `Qwen4-35B-A3B`, `256` experts, `top_k = 8`)* | `8` routed experts/layer (`~2.0 GB` active) | **`U(8) = 28–35` unique experts/layer** *(measured live on B70: locality `ρ ≈ 0.54`, nearly `2x` tighter than random `57.4`!)* | **`~1.45x`** (`7.81 ms -> 11.3 ms` live on B70!) | **Locality-aware `K = 2..7` (`1207 MTP` on 10–16 GB VRAM, `DFlash-2 / XeDraft` on 24–32 GB & TP=2)**; `B=16` pays off on high-acceptance code/JSON (`p >= 0.8`) or `TP=2`. |
| **Linear-RNN / GDN Hybrid** *(e.g. `Qwen4` 30L GDN + 10L QSA, `Qwen3.5/3.8`, `Nemotron-H`)* | Fixed recurrent state `S_state` (`60 MiB` FP32 / `30 MiB` BF16 per slot) + thin full-attn KV | GDN recurrence walks rows sequentially (`M` steps on `S_state`) | Linear in `M` on GDN, flat on dense projections | **Chain drafting + leading-prefix grammar forced runs + suffix hints** (avoid arbitrary branching trees that require expensive `S_state` snapshots). |

3. **Zero-spill discipline + graph replay (`zeCommandList`) are multiplicative.** A single spilling kernel or an unnecessary eager fallback (`~80` launches per drafter propose = `0.3–0.5 ms` wasted) can wipe out an entire kernel optimization.

---

## 2. Speculative Drafting Stack: Where Every Drafter Shines

`xe-serve` supports six complementary drafting mechanisms sharing one bit-exact verification path (`ndiff = 0` greedy, exact Leviathan rejection sampling at `temperature > 0`):

| Drafter | Extra VRAM | Draft Latency (1× B70) | Best Model Topology | Best Hardware Tier | When It Shines |
|---|---:|---:|---|---|---|
| **Suffix / N-gram (`--suffix-draft`)** | `0 B` | `< 0.02 ms` (CPU) | **All** (Dense & MoE) | **All** (`10–32 GB`) | Code edits, refactoring, RAG, JSON/tool repetition — completely free, zero checkpoint needed. |
| **Built-in / `1207` MTP (`--mtp-k 2..3`)** | `~0 B` (reuses target `lm_head`; ~`0.5 GiB` MoE cache slots) | `~0.4 ms / draft` (AR) | **MoE (`Qwen4`)**, **Hybrid (`Qwen3.5/3.8`)**, **Dense (`Gemma-4 E4B`)** | **10–16 GB (`B570/B580/B50`)** & `2× TP=2` | **Undisputed king on 10–16 GB cards** (beats DFlash-2 because it leaves `~0.7–1.2 GiB` more VRAM for MoE expert cache slots!) and strong low-overhead baseline on prose. |
| **DFlash-2 (`--dflash`, `B=8`)** | `~0.6–0.9 GiB` | `~0.9–1.3 ms` (parallel, 1 pass) | **MoE (`Qwen4`)**, **Dense (`Gemma-4 12B`)**, **Hybrid (`Qwen3.5`)** | **24–32 GB (`B60/B65/B70`)** & `2× TP=2` | Parallel 1-pass drafting; reaches **`365–403 tok/s`** greedy (`183.5 tok/s` real model-card sampling) on 1× B70 and **`353–387 tok/s`** aggregate at `C=16` swarm. |
| **DSpine (`B=16`, single-pass `m16`)** | `~0.6–0.9 GiB` | `~1.0–1.5 ms` body (`5.68 ms` Gemma-4 full-head) | **Dense 12B–33B** & high-`p` code (`p >= 0.8`) | **24–32 GB** & `2× TP=2` | Single-pass `q4df_i8_dpas_m16_*` eliminates 2× weight reads (`-12.5%` draft latency); `XE_DF_KV_INT8=1` halves drafter KV bandwidth. Ideal Day-0 drafter for **`Qwen4-27B Dense`**! |
| **XeDraft (`tools/xedraft/`, Apache-2.0)** | `~0.20–0.25 GiB` (`0 B` head copy when block-aligned in-place) | `~0.55 ms` (`5L` INT8 + 32K in-place head) | **Both Dense & MoE** (custom-trained per target) | **16–32 GB** & `C=16` Swarm | Combines DSpine low-rank transfer + leading-prefix grammar slots + suffix-matcher `hint_tok`/`hint_len` fusion + per-depth calibrated temperature + zero-copy in-place 32K `lm_head`. |
| **DSpark (`--dspark 1..7`)** | Built-in | `< 1.0 ms` | **Inkling-2-Mini** (NVFP4/MXFP8) | **12–32 GB** | Native architecture-specific block drafter paired with `inkling2_ops_decode128`. |

### Critical Engineering Lessons for Custom Drafters (`XeDraft` & Future `Qwen4-27B` Drafters)

From our multi-model hardware, math, and training audits (`v0.14.0`):

1. **Tap alignment (`F10`) must be numerically verified before any training run.**
   - `Qwen4` layers have **no `input_layernorm`**: `xe-serve` taps `d_mixed_` — the attention input of layer `L + 1` *after* the 4-stream hyper-connection mixer (`src/qwen4_model.cpp:8090`).
   - Always dump real engine taps on a reference prompt and verify cosine similarity `> 0.999` and argmax agreement against the PyTorch hook before spending GPU training hours.
2. **Capacity beats tiny parameter counts on Xe2.**
   - At `456 GB/s` (B70), each extra INT8 drafter layer costs only **`~0.075 ms`** (`0.6%` of an `11.9 ms` step), while breaking even at just `+0.006` acceptance `p`!
   - Prefer **`5L × I=4096` (`173M`, W8A16)** or **`4L–5L × I=6144` (`189–236M`, W8A16)** over an under-parameterized `4L 138M` body. Keep the drafter body in **W8A16** (W4 saves only `~0.15 ms` and risks acceptance loss).
3. **Training must match serving geometry 1:1.**
   - **Known spans:** leading prefix only (`slot 0 = anchor`, optional forced prefix `1..nk`, `P(nk > 0) ≈ 0.15`). Never train random middle-of-block spans (wastes ~74% of gradients on fill-in-the-middle that never occurs during serving).
   - **Aux loss:** apply the same depth decay (`0.9^i`) as the main KL loss and keep `aux_weight ≈ 0.03` (an undecayed `0.1` aux loss across 3–4 layers silently becomes `0.63x` of the main loss and starves the final layer!).
   - **Training throughput:** sample many blocks per target forward (`128–256` blocks/sequence) so target forward cost amortizes (`~5.7x` more drafter learning per GPU-hour).
4. **Compact / In-Place `lm_head` Rules:**
   - Reading a full `248K–262K` BF16 `lm_head` on every draft step costs `2.0 GB` (`~3.3 ms`, dominating the entire drafter!). Always use a compact `32K` INT8 head.
   - For **in-place** reading from the target's INT8 DPAS `lm_head` (`0 B` extra VRAM — saves `1.07–2.15 GB` at `C=16` Swarm!), Xe2 DPAS stores **16 vocab rows interleaved per 32 KB block**. Therefore the `vocab_map` **must be 16-row-block-aligned** (`read_amplification <= 1.25x`, enforced fail-closed in `src/xedraft_contract.hpp`); a scattered map amplifies reads up to `6.8x`.
5. **Never couple drafter graph replay to target graph replay.**
   - The drafter does not depend on target MoE router outputs. Decoupling `Qwen4DFlash2::use_graph_` from `target_.use_graph_replay_` keeps recorded drafter graphs active on **every 10–16 GB MoE-cache card**, `--pp`, and `XE_ADAPTIVE_K_U=1`, eliminating `~83` eager launches (`0.3–0.5 ms/propose`).
6. **When `B=16` beats `B=8`:**
   - At `p = 0.60` (typical MoE prose), expected accepted tokens `tau` is `2.46` at `K=7` vs `2.50` at `K=15` — depth `> 7` barely helps; accuracy on slots `1..7` is everything.
   - At `p >= 0.80` (code, structured JSON, or **Dense 27B–33B** models with `V(16)/V(1) ≈ 1.1x`), `tau` jumps from `4.16` (`K=7`) to `4.86–8.15` (`K=15`), where `B=16` shines!

---

## 3. Core `v0.14.0` Architectural Primitives (Where Each Shines)

Every major primitive landed in `v0.14.0` solves a specific Xe2 hardware bottleneck and generalizes cleanly across model families:

| Primitive | Mechanism & Key Files | Shines On | Not Needed / Skip When |
|---|---|---|---|
| **Asymmetric KV `k8v4` + Native XMX Prefill** | K=INT8 (exact attention dot products, no sink), V=Manifold4b (FWHT-256 + 4 BF16 sink rows), fused `qwen4_qsa_xmx_prefill_v2_ki8_vmf4` (`src/qwen4_kv_layout.hpp`, `kernels/qwen4_kv_manifold.cl`). | **Any model with large full-attention KV** (`head_dim = 256`, long context `256K–1M` on 1 GPU; unlocks `1M` on 1× B70 at `10.3K tok/s` prefill). | Models with tiny KV or short `< 32K` context where BF16/INT8 already fits easily. |
| **BF16 Recurrent State (`XE_GDN_SSTATE=bf16`)** | Stores recurrent `S_state` in BF16 (RTNE at boundary), keeps all internal recurrence/WY DPAS strictly FP32; dtype-tagged snapshots & graph keys (`src/qwen4_gdn_state.hpp`). | **Every GDN / Mamba / Linear-RNN hybrid** (`Qwen4`, `Qwen3.5/3.8`, `Nemotron-H`, future hybrids): `2.0x` less state VRAM (`60 -> 30 MiB/slot`, `-480 MiB` at `C=16`) & `+5.1%` at `65K`. | Pure full-attention Dense models (no recurrent `S_state`). |
| **Zero-Stall Layer-Sliced Prefill (`--prefill-layer-slice N`)** | Splits prefill across layer ranges with lazy device stash (`src/qwen4_layer_slice.hpp`) so concurrent decode slots interleave between slices. | **All deep models (`>= 32L`) serving mixed long-prefill + streaming decode**: cuts `p99 TBT` **`9.0x–9.8x`** (`118.5 -> 12.8 ms`, max `280 -> 18 ms`, exact!). | Pure batch offline throughput with zero interactive latency SLO. |
| **Tier-3 NVMe Prefix Cache (`XEP3 v1`)** | 4096-aligned `O_DIRECT` + dual CRC32C spillover from Tier-2 RAM (`src/qwen4_nvme_prefix_cache.hpp`). | **16–32 GB host RAM PCs** & multi-session coding agents switching between large `32K–128K` contexts (`3.11x` return E2E, `0` extra RAM). | Single-session usage where all prefixes fit comfortably in Tier-2 RAM. |
| **Tier-2 COW Block Prefix Cache (`gemma4_t2_v1`)** | Copy-on-write 1024-pos immutable KV blocks covering sliding-window rings + shared-KV owners (`src/gemma4_prefix_cache.hpp`). | **Dense & hybrid sliding-window models** (`Gemma-4`, future Gemma/Qwen dense) with shared system prompts (`4.96x` restore after Tier-1 eviction). | Already handled by `qwen4_prefix_cache.hpp` for Qwen4 MoE. |
| **Multi-Slot XMX Attention + `C=16` Swarm** | Pointer-table XMX `qwen4_ms_attn_gqa_xmx_d256_s1` (`kernels/xe2_ops.cl`) + row-budgeted `plan_swarm_round` (`src/qwen4_swarm_scheduler.hpp`). | **High-concurrency serving (`C=4..32`)**: `593.37 tok/s` `C=32` plain (`32/32` exact) and `353–387 tok/s` `C=16` DFlash-2 swarm. | Pure single-user `C=1` CLI. |
| **INT8 SP RS/AG TP=2 Prefill Collectives** | Per-128-block INT8 + FP32 scale P2P / Host-USM collectives for `M > 32`, hard-forced exact BF16 for `M <= 32` (`src/qwen4_tp_int8.hpp`). | **All multi-GPU `--tp 2` models** (both Dense and MoE!): `1.94x` fewer interconnect bytes (`+9.4%` P2P / `+14.3%` Host-USM prefill). | Single-GPU `--tp 1`. |
| **Agentic Turbo (`XE_STRUCTURED_SPEC=1`)** | Exact jump-forward over grammar-forced runs (`p = 1.0`) in `M <= 8` chunks with exact RNG sync (`src/structured_speculative.hpp`). | **All models** running strict JSON Schema / tool-call grammars where multi-token syntax tokens are deterministic. | Free-form prose with no grammar constraints. |
| **Hybrid CPU-GPU Cold-Expert MoE (`L1`, research branch)** | Evaluates uncached cold experts on write-back pinned RAM with AVX2/VNNI K-split instead of evicting warm VRAM experts (`src/qwen4_moe_cpu_cold.hpp`). | **Tight-VRAM MoE (`10–12 GB` B570/B580) + MTP** (`>= 15–20` misses/step): `-4%` to `-10%` true `ms/step`, `-46%` to `-57%` PCIe H2D. | Dense models, or VRAM-resident MoE (`>= 24 GB` B60/B70). |

---

## 4. Day-0 Bring-Up Checklist for Future Models (e.g. `Qwen4-27B Dense`)

When a new model arrives, apply this checklist in order:

### Case A: New Dense Model (e.g. `Qwen4-27B Dense`, `Gemma-4`, `Llama`)
1. **Quantize with XeBit4 / XeBit4.9** (`tools/xe_census.py` + `tools/quantize_*`, verify `long acc64` exactness if `K > 1024`).
2. **Enable `decode128` twin + XMX BF16 decode attention** (default ON; verify `0 B` spills on both `bmg_g21` & `bmg_g31` + runtime `spillMemSize` gate).
3. **Wire KV quantization ladder:** `bf16` -> `int8` (`2x` capacity) -> `k8v4` (`2.6x` capacity + native XMX prefill if `head_dim = 256` and `1M` target).
4. **Priority #1 Accelerator — `DSpine B=16` / `XeDraft 5L` (`K = 7..15`):** Because Dense verify ratio `V(16)/V(1)` is only `~1.1x`, a `5L` INT8 block drafter with a **compact block-aligned 32K INT8 head** unlocks **`3x–4.5x` lossless decode speedups** (never use a full-vocab BF16 draft head!).
5. **Prefix cache & serving:** Enable Tier-2 COW prefix cache (default ON) + Layer-Sliced Prefill (`--prefill-layer-slice 2`) for zero-stall streaming + `INT8` TP=2 prefill collectives for `2×` setups.

### Case B: New Sparse MoE or Hybrid GDN/Mamba Model (e.g. `Qwen4-Next`, `Qwen3.8`, `Nemotron-H`)
1. **Run `XE_LOG_UNIQUE_EXPERTS=1` on Day 0** to measure real silicon `U(M)` and `V(M)` at `M = 1, 4, 8, 16` before picking `K` or drafter depth.
2. **Memory & capacity first:** wire unified 2 MiB paged KV + `k8v4` (if full-attn `D=256`) + **`BF16` recurrent state** (`2x` less state VRAM for every linear/GDN/SSM layer!) + 3-tier MoE cache (`VRAM -> pinned RAM -> O_DIRECT NVMe`) for `10–16 GB` cards.
3. **Tiered drafting by card VRAM:**
   - **10–16 GB (`B570/B580/B50`):** prioritize **MTP (`K=2..3`)** + **Suffix** (zero extra VRAM, leaves max slots for MoE cache!).
   - **24–32 GB (`B60/B70`) & `2× TP=2`:** prioritize **DFlash-2 / XeDraft (`5L` W8A16, independent drafter graph replay, `K = 4..7` prose / `7..15` code)** + **`C=16` Swarm**!
4. **Verification gates (mandatory before shipping):**
   - `0 B` register spills on both `bmg_g21` & `bmg_g31` + load-time `spillMemSize` gate.
   - `ndiff = 0` greedy parity across `Serial == MTP == DFlash == C=8/16/32 == 3-tier MoE`.
   - Full-vocab KL divergence + NC2 known-bad control via `--eval-prefill-logits` & `quality_gate_suite.py`.
   - Cross-release real-sampling benchmark via `tools/xe_release_bench.py` (`before.json` vs `after.json`).
