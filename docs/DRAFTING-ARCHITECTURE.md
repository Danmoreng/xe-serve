# Xe2 Drafting & Inference Architecture Playbook (`xe-serve`)

This document captures the architectural principles, Xe2 (Battlemage) silicon physics, speculative drafting designs, and memory/serving primitives of `xe-serve` (`v0.14.0+`) so that whenever a new model drops — **`Qwen4-27B Dense`**, a larger MoE, a new hybrid GDN/Mamba family, or a new dense Gemma/Llama model — contributors can apply the right optimizations on Day 0 instead of rediscovering them.

---

## 1. Intel Xe2 Silicon Laws (`bmg_g21` & `bmg_g31`)

Every design choice in `xe-serve` follows three hardware realities of Intel Arc Battlemage GPUs (peak GDDR6 bandwidth: **`608 GB/s` on B70**, **`456 GB/s` on B60/B580**, **`224 GB/s` on B50**, high BF16/INT8 XMX DPAS throughput, 256-GRF vs 128-GRF register files with strict **0-spill** discipline, and separate CCS compute + BCS copy engines):

1. **Single-token decode (`M = 1`) is overwhelmingly memory-bandwidth bound.** Adding small XMX compute per loaded weight byte is nearly free; adding extra weight reads or extra eager Level-Zero launches hurts immediately.
2. **Verify cost ratio `V(M) / V(1)` determines the real speedup ceiling for Dense vs Sparse MoE:**

| Model Topology | Active bytes at `M = 1` | Active bytes at `M = 8` verify | Verify cost ratio `V(8) / V(1)` | Optimal Speculative Regime |
|---|---|---|---|---|
| **Dense 12B–33B** *(e.g. `Gemma-4 12B`, future `Qwen4-27B Dense`, `Qwen3.8-27B`)* | Full model weights once | Same weights once *when verify uses XMX GEMM* | **Theoretical XMX GEMM:** `~1.1x–1.2x` · **Current `Gemma-4 12B` receipt:** **`2.22x`** (`V(5)/V(1) = 1.58x`) | **Verify-kernel first!** `K = 4..7` (`B=8`) wins on Gemma-4 today (`68.9` vs `55.2 tok/s`); `B=16` (`K = 7..15`) only pays off *after* dense verify scales flat (`V(16)/V(8) < 1.2x`) AND a compact INT8 draft head replaces the `2.01 GB` full-vocab BF16 head! |
| **Sparse MoE** *(e.g. `Qwen4-35B-A3B`, `256` experts, `top_k = 8`)* | `8` routed experts/layer (`~2.0 GB` active) | **`U(8) = 28–35` unique experts/layer** *(live B70 locality `ρ ≈ 0.54` vs random `57.4`)* | **`~1.60x`** (`7.81 ms -> 12.52 ms` per-`M` live on B70; `~0.575 ms/row` marginal!) | **Locality-aware `K = 2..7` (`1207 MTP` default on 10–16 GB VRAM, `DFlash-2` on 24–32 GB & TP=2)**; `B=16` (`K=15`) needs `p >= 0.87` (`V(9..16)` must be measured before building `K=15` serving!). |
| **Linear-RNN / GDN Hybrid** *(e.g. `Qwen4` 30L GDN + 10L QSA, `Qwen3.5/3.8`, `Nemotron-H`)* | Fixed recurrent state `S_state` (`60 MiB` FP32 / `30 MiB` BF16 per slot) + thin full-attn KV | GDN recurrence walks rows sequentially (`M` steps on `S_state`) | Linear in `M` on GDN | **Adaptive chain (`K <= 7`) + leading-prefix grammar jump-forward + suffix hints** (keep tree drafting unwired — adaptive chains beat 16-row GDN trees by `12–37%` at every `p`!). |

3. **Zero-spill discipline + graph replay (`zeCommandList`) are multiplicative.** A single spilling kernel or an unnecessary eager fallback (`~80` launches per drafter propose = `0.3–0.5 ms` wasted) can wipe out an entire kernel optimization.

---

## 2. Speculative Drafting Stack: Where Every Drafter Shines

`xe-serve` supports six complementary drafting mechanisms sharing one bit-exact verification path (`ndiff = 0` greedy, exact Leviathan rejection sampling at `temperature > 0`):

| Drafter | Extra VRAM | Draft Latency (1× B70) | Best Model Topology | Best Hardware Tier | When It Shines |
|---|---:|---:|---|---|---|
| **Suffix / N-gram (`--suffix-draft`)** | `0 B` | `< 0.02 ms` (CPU) | **All** (Dense & MoE) | **All** (`10–32 GB`) | Code edits, refactoring, RAG, JSON/tool repetition — completely free, zero checkpoint needed. |
| **Built-in / `1207` MTP (`--mtp-k 2..3`)** | `~0 B` (reuses target `lm_head`; ~`0.5 GiB` MoE cache slots) | `~0.4 ms / draft` (AR) | **MoE (`Qwen4`)**, **Hybrid (`Qwen3.5/3.8`)**, **Dense (`Gemma-4 E4B`)** | **10–16 GB (`B570/B580/B50`)** & `2× TP=2` | **Undisputed king on 10–16 GB cards** (beats DFlash-2 because it leaves `~0.7–1.2 GiB` more VRAM for MoE expert cache slots!) and strong low-overhead baseline on prose. |
| **DFlash-2 (`--dflash`, `B=8`)** | `~0.6–0.9 GiB` | `~0.9–1.3 ms` (parallel, 1 pass) | **MoE (`Qwen4`)**, **Dense (`Gemma-4 12B`)**, **Hybrid (`Qwen3.5`)** | **24–32 GB (`B60/B65/B70`)** & `2× TP=2` | Parallel 1-pass drafting; reaches **`183.5 tok/s`** (`C=1`, `+7.5%`) and **`329.7 tok/s`** aggregate at `C=16` swarm (`+16.6%` vs `v0.13.0` `C=4` cap) under real model-card sampling (`T=1.0, P=0.95, K=20`) on 1× B70, with `ndiff = 0` on greedy parity. |
| **DSpine (`B=16`, single-pass `m16`, in-tree `dspine_config`)** | `~0.6–0.9 GiB` | `5.68 ms` Gemma-4 (`-12.5%` draft step vs 2-pass) | **Dense 12B–33B** *(once verify is flat)* & high-`p` code (`p >= 0.87`) | **24–32 GB** & `2× TP=2` | Single-pass `q4df_i8_dpas_m16_*` eliminates 2× weight reads; `XE_DF_KV_INT8=1` halves drafter KV bandwidth. *(Note: upstream `DSpineDraftModel` checkpoints are `2.2–4.8 GB` BF16 and fail closed; on Gemma-4 `B=16` currently trails `B=8` by 5–6% E2E because verify scales `2.22x`.)* |
| **XeDraft (`tools/xedraft/`, Apache-2.0, training/contract only)** | `~0.18–0.25 GiB` (`0 B` head copy if block-aligned in-place) | `~0.45–0.55 ms` *(bandwidth lower bound, unmeasured)* | **Qwen4 MoE & Dense** (custom-trained per target, `K <= 7` first) | **16–32 GB** & `C=1..16` | Current trainer is `4L 155M` (post-audit recommendation: `5L 173M` W8A16 + **engine-as-teacher** to remove both the `113.65 GB` BF16 teacher OOM and the `89–93%` XeBit4.9-vs-BF16 top-1 ceiling!). No serving loader yet. |
| **DSpark (`--dspark 1..7`)** | Built-in | `< 1.0 ms` | **Inkling-2-Mini** (NVFP4/MXFP8) | **12–32 GB** | Native architecture-specific block drafter paired with `inkling2_ops_decode128`. |

### Critical Engineering Lessons for Custom Drafters (`XeDraft` & Future `Qwen4-27B` Drafters)

From our multi-model hardware, math, and training audits (`v0.14.0`):

1. **Tap alignment (`F10`) must be numerically verified before any training run.**
   - `Qwen4` layers have **no `input_layernorm`**: `xe-serve` taps `d_mixed_` — the attention input of layer `L + 1` *after* the 4-stream hyper-connection mixer (`src/qwen4_model.cpp:8090`).
   - Always dump real engine taps on a reference prompt and verify cosine similarity `> 0.999` and argmax agreement against the PyTorch hook before spending GPU training hours.
2. **Capacity & engine-as-teacher beat tiny BF16-taught drafters on Xe2.**
   - At `~456–608 GB/s` (B60/B70), each extra INT8 drafter layer costs only **`~0.06–0.08 ms`** (`~0.6%` of a verify step), breaking even at just `+0.006` acceptance `p`! Prefer `5L × I=4096` (`173M`, W8A16) over an under-parameterized `4L 138M` body.
   - **Teacher = verifier:** `Qwen4-35B-A3B` BF16 is `113.65 GB` (exceeds 1× 80 GB GPU), and `XeBit4.9` agrees with BF16 top-1 only `89–93%` of the time (`86–91%` on `XeBit4.3`). Distilling from `xe-serve` itself (engine-as-teacher) solves both the `113.65 GB` OOM and the acceptance ceiling simultaneously!
3. **Training must match serving geometry 1:1.**
   - **Known spans:** leading prefix only (`slot 0 = anchor`, optional forced prefix `1..nk`, `P(nk > 0) ≈ 0.15`). Never train random middle-of-block spans (wastes ~74% of gradients on fill-in-the-middle that never occurs during serving).
   - **Aux loss & streaming calibration:** apply the same depth decay (`0.9^i`) as the main KL loss with `aux_weight ≈ 0.03`, and stream held-out calibration batches (`O(1 batch)` memory) instead of caching all logits on GPU.
   - **Training throughput & sampling:** sample `128–256` blocks/sequence (`~5.7x` more learning per GPU-hour) and include model-card-sampled completions (`T=1.0, P=0.95, K=20`) so the drafter does not overfit to greedy text.
4. **Compact / In-Place `lm_head` Rules:**
   - Reading a full `248K–262K` BF16 `lm_head` on every draft step costs `2.01 GB` (`~3.3 ms`, dominating the entire Gemma-4 drafter!). Always use a compact `32K` INT8 head.
   - For **in-place** reading from the target's INT8 DPAS `lm_head` (`0 B` extra VRAM — saves `1.07–2.15 GB` at `C=16` Swarm!), Xe2 DPAS stores **16 vocab rows interleaved per 32 KB block**. Therefore the `vocab_map` **must be 16-row-block-aligned** (`read_amplification <= 1.25x`, supported as an optional fail-closed bound in `src/xedraft_contract.hpp` for the future loader); a scattered map amplifies reads up to `6.8x`.
5. **Never couple drafter graph replay to target graph replay.**
   - The drafter does not depend on target MoE router outputs. Decoupling `Qwen4DFlash2::use_graph_` from `target_.use_graph_replay_` keeps recorded drafter graphs active on **every 10–16 GB MoE-cache card**, `--pp`, and `XE_ADAPTIVE_K_U=1`, eliminating `~83` eager launches (`0.3–0.5 ms/propose`).
6. **When `B=16` beats `B=8`:**
   - At `p = 0.60` (typical MoE prose), expected accepted tokens `tau` is `2.46` at `K=7` vs `2.50` at `K=15` — depth `> 7` barely helps; accuracy on slots `1..7` is everything.
   - At `p >= 0.80` (code, structured JSON, or **Dense 27B–33B** models with `V(16)/V(1) ≈ 1.1x`), `tau` jumps from `4.16` (`K=7`) to `4.86–8.15` (`K=15`), where `B=16` shines!

---

## Qwen3.5-4B single-request native MTP

### Sampled long-context decode

Try K=2 first on long prompts. On one Arc Pro B70 at 180 W, the combined settings below improved sampled decode for both text and code at 32,768 tokens. At K=2 the defaults were faster on 256- and 4,096-token prompts. Results at intermediate lengths varied by prompt and draft depth. The engine keeps the defaults unless you opt in.

Use a native Qwen3.5-4B XeBit4 checkpoint (4-bit projections, tied BF16 embedding and target head, about 6.04 effective bits per weight) and the official one-layer MTP sidecar. Use a fresh Bash shell and a complete local kernel directory with matching sources. From the repository root, rebuild the four modules below. For `--prompt-file`, supply comma-separated token IDs without a trailing newline. For a synthetic smoke test, replace `--prompt-file ./prompt-32768.csv` with `--prompt "Explain binary search." --bench-depth 32768` to repeat the input.

```bash
ONLY_STEMS=qwen3_gdn,qwen3_verify_shared_kv,hf_int4_kernels,hf_int4_kernels_decode128 \
    ./kernels/build_all.sh

q35=(./build/xe-serve --kernels ./kernels --model ./qwen35-xebit4
     --mtp-weights ./qwen35-mtp.safetensors --kv-quant bf16 --prefill-chunk 1024
     --max-seq 262144 --max-tokens 128 --prompt-file ./prompt-32768.csv)
q35_long=(XE_Q3_VERIFY_EXACT=1 XE_Q3_VERIFY_PREROT_MIN_COLS=1
          XE_Q3_VERIFY_FUSE_NORM_ROT=1 XE_Q3_VERIFY_M3_SAVED_SUMS=1
          XE_Q3_VERIFY_M4_NARROW=1 XE_Q3_VERIFY_SHARED_KV_2X2=1
          XE_Q3_MTP_PRUNE_CATCHUP=1)
text=(--mtp-k 2 --temp 1 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --seed 42)

"${q35[@]}" "${text[@]}"                       # control
env "${q35_long[@]}" "${q35[@]}" "${text[@]}"   # one invocation only
```

For code use `--temp 0.6 --presence-penalty 0` with the same top-p, top-k and seed. The text penalty makes draft proposals greedy while the target still samples. Code samples both proposals and target tokens. Compare the same input IDs and target head at each depth. The B70 comparison used warm runs against stock v0.14.1. The commands above compare switches on one build. The combined result does not isolate individual kernel gains.

- **Verify.** K=2 gives three rows in a full round and K=3 gives four. Exact Verify keeps the serial FP32 dot-product order. Pre-rotation reuses Hadamard activations on eligible W4 projections. Fused normalization, saved three-row sums and narrow four-row tiles all require exact Verify and a positive column threshold. The narrow kernel needs a threshold of 2,560 or less.
- **Attention.** `XE_Q3_VERIFY_SHARED_KV_2X2=1` enables shared BF16 K/V reads on one GPU for two to four rows. The paired-head variant starts at 64 splits (the bucket beginning at position 32,768). Shorter buckets use the regular shared-KV kernel.
- **Catchup.** The official sidecar uses runtime INT8 output and MLP projections. Pruning keeps every row's K/V write and completes the draft layer only for the final row in eligible catchup batches. Leave pruning off with a W4 drafter.

### Greedy parity checks

The B70 sampling runs set `XE_Q3_GPU_MTP_COMMIT=1`, but only unstructured greedy decoding can enter that chain. The draft vocabulary limit was unset for sampling. Neither greedy feature explains the sampled speedup. To compare token IDs against serial decoding with the same input, run the following in the same shell.

```bash
"${q35[@]}" --mtp-k 0 --greedy --print-tokens
env "${q35_long[@]}" XE_Q3_GPU_MTP_COMMIT=1 XE_Q3_MTP_DRAFT_VOCAB=65536 \
    "${q35[@]}" --mtp-k 2 --greedy --print-tokens
```

GPU commit requires native MTP and uses graph replay for eligible rounds. The vocabulary prefix requires an INT8 draft head and a multiple of 128 within the vocabulary. It limits greedy proposals only. The target still verifies against the full vocabulary.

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
| **Multi-Slot XMX Attention + `C=16` Swarm** | Pointer-table XMX `qwen4_ms_attn_gqa_xmx_d256_s1` (`kernels/xe2_ops.cl`) + row-budgeted `plan_swarm_round` (`src/qwen4_swarm_scheduler.hpp`). | **High-concurrency serving (`C=4..32`)** under real sampling (`T=1.0, P=0.95, K=20`): **`515.2 tok/s`** `C=16` (`+13.7%`), **`536.1 tok/s`** `C=32` (`+12.1%`, `32/32` greedy `ndiff = 0`), and **`329.7 tok/s`** `C=16` DFlash-2 swarm (`+16.6%`). | Pure single-user `C=1` CLI. |
| **INT8 SP RS/AG TP=2 Prefill Collectives** | Per-128-block INT8 + FP32 scale P2P / Host-USM collectives for `M > 32`, hard-forced exact BF16 for `M <= 32` (`src/qwen4_tp_int8.hpp`). | **All multi-GPU `--tp 2` models** (both Dense and MoE!): `1.94x` fewer interconnect bytes (`+9.4%` P2P / `+14.3%` Host-USM prefill). | Single-GPU `--tp 1`. |
| **Agentic Turbo (`XE_STRUCTURED_SPEC=1`)** | Exact jump-forward over grammar-forced runs (`p = 1.0`) in `M <= 8` chunks with exact RNG sync (`src/structured_speculative.hpp`). | **All models** running strict JSON Schema / tool-call grammars where multi-token syntax tokens are deterministic. | Free-form prose with no grammar constraints. |
| **Hybrid CPU-GPU Cold-Expert MoE (`XE_MOE_CPU_COLD=1\|fast`, opt-in)** | Evaluates uncached host-RAM cold experts (`XeBit4` `4b/4b` & `XeBit3` `3b/4b`, `3b/3b`) on AVX2/AVX-512-VNNI while hot experts run on GPU without evicting warm VRAM slots (`src/qwen4_moe_cpu_cold.hpp`; explicitly outside strict `ndiff = 0`, default OFF). | **Tight-VRAM MoE (`10–12 GB` B570/B580) + MTP** (`>= 15–20` misses/step): `-4%` to `-10%` true `ms/step`, `-46%` to `-57%` PCIe H2D. | Dense models, VRAM-resident MoE (`>= 24 GB` B60/B70), or workloads requiring strict `ndiff = 0`. |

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

### Case C: Nemotron-H & Nemotron-3.5-Lightning-30B-A3B DFlash (`v0.14.0` Foundation -> `v0.15.0` Engine)

`v0.14.0` ships the full **offline contract, reference math, and quantizer foundation** for NVIDIA's Mamba-2 + MoE + Attention hybrid family (`NemotronH`), verified by 4 CI suites (`test_nemotron_h_config_cpu`, `test_nemotron_h_layout_cpu`, `test_nemotron_h_ref_cpu`, `test_quantize_nemotron_h_xebit4`):
- **Checkpoint contracts (`src/nemotron_h_config.hpp`, `src/nemotron_h_layout.hpp`, `src/nemotron_h_ref.hpp`):** parses both NVIDIA's official `nvfp4_modelopt` `MIXED_PRECISION` release (`18,487` tensors) and `xe-serve`'s native **`xebit4_mixed`** format (`tools/quantize_nemotron_h_xebit4.py`, routed experts `XeBit4` Hadamard-128 with `down_proj` padded `1856 -> 1920`, shared expert / Mamba / attention `int8_had128`).
- **Nemotron-3.5-Lightning-30B-A3B DFlash Drafter Blueprint (`DFlashDraftModel`):**
  - Architecture: `model_type = "qwen3"`, **`6` full-attention layers**, `H = 2688`, `I = 6144`, `Hq = 32`, `Hkv = 2` (**`G = 16`**), **`head_dim = 128`**, `vocab_size = 131072`, `max_position_embeddings = 1,048,576` (YARN RoPE `factor = 128`, `orig = 8192`, `theta = 10000`), **`6` target hidden taps** (`target_layer_ids = [1, 5, 19, 29, 41, 51]`), `mask_token_id = 990`, `has_embed_tokens = true`, `has_lm_head = false` (shares target `lm_head`).
  - **Day-0 Xe2 kernel reuse:** Because `head_dim = 128` and `G = 16`, this drafter maps **directly onto `xe-serve`'s existing 0-spill `q4df_block_attn_xmx[_m16]_bf16` and `_i8kv` XMX attention kernels** (no new attention kernel needed!) plus `q4df_i8_dpas_m16_*` single-pass projections once quantized to `int8_had128` / `XeBit4` — avoiding the `2.01 GB` full-vocab BF16 head bottleneck if paired with a block-aligned compact 32K head (`src/xedraft_contract.hpp`).
  - **Remaining work for `v0.15.0` serving:** GPU Mamba-2 SSD scan + selective state kernel (`0 B` spills on `bmg_g21` & `bmg_g31`, BF16 SSM state option via the same pattern as `XE_GDN_SSTATE=bf16`), `NemotronHEngine` runtime wiring, and hooking the 6 target tap layers into `DFlashDraftModel`. No NemotronH inference engine or speed claim is made in `v0.14.0`.

---

## 5. `v0.14.0` Architecture & Drafter Readiness Matrix

| Family / Mechanism | `v0.14.0` Status | Exact Serving Contract |
|---|---|---|
| **Qwen4-35B-A3B (`XeBit4.3`–`8.6`) + MTP / DFlash-2 / Swarm `C=16` / `1M k8v4` / Tier-3 NVMe** | **Shipped & live-verified** | `ndiff = 0` (`XE_MOE_CPU_COLD=1\|fast` opt-in approximate) |
| **Gemma-4 12B Dense + E4B + 26B-A4B + DFlash (`B=8/16`, `m16`, XMX BF16 KV attn, Tier-2 COW)** | **Shipped & live-verified** | `ndiff = 0` (`XE_G4DF_BATCH_VERIFY=1` opt-in approximate) |
| **Qwen3.5/3.8 Hybrid + DFlash-2 / `DSpine B=16` (`dspine_config`) + `Qwen3.8-Flash-Next` Quantizer** | **Shipped (hybrid + `dspine_config` + quantizer)** | `ndiff = 0`; upstream BF16 `DSpineDraftModel` fails closed |
| **Inkling-2-Mini (`decode128` + DSpark) & Dense Llama/Qwen (`d128` INT8 KV)** | **Shipped & live-verified** | `ndiff = 0` |
| **XeDraft (`src/xedraft_contract.hpp`, `tools/xedraft/` Apache-2.0)** | **Contract & trainer shipped (pre-pilot)** | Host contract + trainer verified (`163` CPU/PyTorch checks); engine loader waits for `V(9..16)` + engine-as-teacher pilot |
| **Nemotron-H + Nemotron-3.5-Lightning DFlash (`src/nemotron_h_*`, `tools/quantize_nemotron_h_xebit4.py`)** | **Offline foundation & quantizer shipped** | `nvfp4_modelopt` + `xebit4_mixed` contracts verified (`4` CI suites); GPU Mamba-2 + DFlash serving planned for `v0.15.0` |
