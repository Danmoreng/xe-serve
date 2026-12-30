# KroQ Guide: Picking a Tier, Verified Quality & Full Conversion

**KroQ** (*Kronecker-Fisher Quantization*) is `xe-serve`'s flagship open-source, Apache-2.0 clean-room, cross-vendor (`Intel Xe2` + `NVIDIA CUDA` + portable `C11`) sub-4-bit weight format wired across all **12 `xe-serve` model engines**.

- **Canonical wire format:** **`KRQ1`** (`0x3151524B` LE) for linear matrices and **`KRZ1`** (`0x315A524B` LE) for Zipf-MCKP tied `embed_tokens` / `lm_head` tables.
- **Backward compatibility:** `xe-serve` transparently loads both canonical **`KRQ1`/`KRZ1`** (`.kroq_v1.*` / `.kroq.*`, `kroq_version`) and legacy **`XEV4`/`XEZ4`** (`.xefitq_v4p1.*` / `.xefitq_v4.*`) checkpoints with zero conversion.
- **Standalone codec & formal proofs:** the reference C11 library, CUDA kernels, wire specification (`SPEC.md`), and **`334` Lean 4 theorems** (`0 sorry`, `0` custom axioms) live in the standalone Apache-2.0 **[`kroq`](https://github.com/SergiioB/kroq)** repository.

---

## 1. What Makes KroQ Different

| Mechanism | What it does | Why it matters on GPU |
|---|---|---|
| **2-sided Kronecker-Fisher + `H_128`/`svh` polish** | Rotates both input (`H_in`) and output (`H_out`) subspaces weighted by 2-sided Fisher curvature and polishes per-row `svh` scales | `+4.40..+5.22 dB` OOD SQNR across `2–4 bpw` without extra runtime bytes |
| **`1/8 bpw` Bresenham MCKP grid** | `37` fractional bitrates from `1.500` to `6.000 bpw` (`n16 ∈ [24..96]` step `2`, `G=4` aligned) | Allocates bits cleanly across sensitive vs insensitive layers at exact VRAM targets |
| **`Lever F` sign refinement** | Optimizes Hadamard sign flips (`bpw >= 3.5` default, optional lower rungs) | Further reduces quantization KL at `+0 B` runtime overhead |
| **`Zipf-MCKP` (`KRZ1`)** | Packs tied `embed_tokens` / `lm_head` rows by token-frequency tiers with `O(1)` block-prefix lookup | Frees large vocab VRAM (e.g. `~343 MiB` on `LFM3-1.7B`, `~1.72 GiB` on `Muse-30B`) to reinvest into linear layers at iso-total-model-bytes |
| **`+0 B` Forward-KL healing** | Short forward-KL pass folded directly into `svh` / scales / norms before export | Recovers multi-layer drift with zero extra parameters or latency |
| **`0x3600` zero-SLM transcoding + `0x4B400000` `A8`** | Folded-bias Horner FP16 FMA (`0x3600 = 0.375h`) emits exact `int8 ∈ [-127, +127]` in registers (`0 B` SLM LUT, `0 B` `warped_lut_s8`) | Eliminates SLM bank conflicts, cuts memory sends, adds `+2.325 dB` strip SQNR (`40.716` vs `38.391 dB`), feeds `367 TOPS` Xe2 `s8×s8` DPAS & CUDA `IMMA.16832.S8.S8` |
| **`4 KiB` NVMe MoE slabs** | Separates raw expert payloads from RAM metadata (`suh`/`svh`/`s_row`/`g_scale`/headers) | **`0 B` `O_DIRECT` pad waste** across all `37` rungs for `256`-aligned MoE experts (e.g. `GLM-5.3`: `48 × 4096 × n16`) |

---

## 2. Which Tier Should I Pick & Why?

Start with the highest KroQ rung that leaves room for your target KV cache (`--kv-quant int8` or `k8v4` / `int4`) and optional drafter (`MTP` / `DFlash-2`). For a quick card recommendation across all formats, also check [`docs/QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md) and [`docs/HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md).

| KroQ Tier | Target VRAM / Rig | Best Model Families | Workload & Why Pick It |
|---|---|---|---|
| **`KroQ 4.0 bpw`** (`n16 = 64`) | `1× Pro B60 (24 GB)` · `1× Pro B65/B70 (32 GB)` · `2× B70` | `LFM3-1.7B`, `Gemma-4-12B/31B`, `Qwen3.8-27B`, `Muse-30B`, `Qwen4-35B-A3B` | **Default quality flagship.** Beats `EXL3-mul1 (KF-calib)` by `-13.2%` KL (`23.22` vs `26.75 mnat`) and `FITQ 2.0` by `-38.2%` on `LFM3-1.7B` `sealed6` across all 6/6 domains. Near-BF16 coding, math, and tool calling. |
| **`KroQ 3.5 bpw`** (`n16 = 56`, or mixed `3.375–3.625`) | `1× Arc B580 (12 GB)` · `1× Pro B50 (16 GB)` · `1× Pro B60 (24 GB)` | `Qwen4-35B-A3B`, `Muse-30B` (`24 GB`), `Qwen3.8-27B` (`24 GB`), `Gemma-4-26B/31B` | **Sweet spot for long context (`128K–256K+`) or `12–16 GB` cards.** Reclaims `~12–15%` weight VRAM over `4.0 bpw` for KV cache or DFlash-2 with minimal quality drop. |
| **`KroQ 3.0 bpw`** (`n16 = 48`) | `1× B570 (10 GB)` · `1× B580 (12 GB)` · `1× Pro B50 (16 GB)` · `2× B70` (`95B–180B`) | `LFM3-1.7B`, `Muse-30B` (`16 GB` w/ `XE_EMBED_HOST=1`), `NemoChonk-95B`, `Qwen3.8-180B` | **High-compression production rung.** Beats `EXL3-mul1 (KF-calib)` by `-14.26%` KL (`85.57` vs `99.80 mnat`) and `FITQ 2.0` by `-30.20%` (`122.60 mnat`) across 6/6 domains with `+0 B` post-healing. |
| **`KroQ 2.5 bpw`** (`n16 = 40`, MoE `4 KiB` slab) | `1×–2× Pro B70 (32–64 GB)` + `64–128 GB` RAM + NVMe | `DeepSeek-V4.1-Flash (748B/763B)`, `GLM-5.3-Flash (318B)`, `NemoChonk-Flash (422B)` | **Giant-MoE sweet spot.** Keeps hot routed experts resident in VRAM + pinned RAM (`--moe-host-gb`) and streams cold experts via `0 B`-pad `4 KiB` `O_DIRECT` / `io_uring` NVMe slabs. |
| **`KroQ 2.0 bpw`** (`n16 = 32`, `1/8 bpw` + `Lever F` + `KRZ1`) | Extreme VRAM constraints only (`10–12 GB` trying to fit `30B+` dense or `300B+` MoE) | Large MoE routed experts; dense models only when `2.5–3.0 bpw` cannot fit | **Emergency fit rung.** Expect visible KL rise vs `3.0 bpw`; use `iso-Zipf` (`KRZ1`) + `1/8 bpw` MCKP so sensitive attention/output layers stay `>= 2.5–3.0 bpw`. See honest status note in §3. |
| **`iso-Zipf` (`KRZ1`)** | Any model with large tied vocab (`>= 65K–262K` tokens) on `10–24 GB` VRAM | `LFM3`, `Gemma-4`, `Muse-30B`, `Llama-3.x`, `Qwen3.8` | **Free quality upgrade at identical total checkpoint bytes.** Compresses tail vocab rows and reinvests the saved bytes into higher `1/8 bpw` linear rungs. |

### Per-Family Runtime Defaults (Automatic — Zero Extra Flags)

- **`Gemma-4-12B`:** `xe-serve` automatically selects **exact FP16 prefill** (`--exl3-prefill-dtype auto`), because 48-layer residual chains + logit softcap amplify INT8 activation quantization error.
- **All other 11 engines (`Qwen4`, `Muse-30B`, `LFM3`, `Qwen3.8`, `Llama`, `GLM-5.3`, `NemotronH`, `NemoChonk`, `DeepSeek-V4.1`, `Hy4.1`, `Inkling-2`):** `auto` uses zero-SLM `0x3600` decode + `367 TOPS` `s8×s8` XMX prefill (`~0.5 mnat` A8 delta vs A16).
- **Speculative `candidate_selector` / routers / norms:** stay BF16 or `int8_g128` (never 4-bit).

---

## 3. Verified Quality & Cross-Vendor Silicon Numbers

All numbers below are direct measurements. We never invent or extrapolate missing rungs, and we separate offline/compile verification from live GPU silicon runs.

### 3.1 `LFM3-1.7B` `sealed6` Held-Out 6-Domain Quality (`wiki`, `code`, `math`, `stru`, `mult`, `chat`)

Measured at **iso-total-model-bytes** (counting every header, scale, and safetensors metadata byte) against exact BF16 logits. Here `EXL3-mul1 (KF-calib)` is our own ExLlamaV3 `mul1` trellis ablation baseline calibrated and healed on the exact same Kronecker-Fisher corpus and splits (not `@spiritbuun`'s closed-source `EXL3-KFC` quantizer):

| Rung & Method | Exact `eff_bpw` | Act | Macro Mean KL ↓ | Med KL ↓ | QuantMark ↑ | Flips `p>=0.90` ↓ | Top-1 ↑ | ΔPPL ↓ | Domains Won |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`4.0 bpw` — KroQ** *(pre-heal)* | **`4.01262`** | `A16` | **`23.22 mnat`** | **`9.95m`** | **`97.705%`** | `0.0061%` | **`93.47%`** | **`+1.28%`** | **6 / 6** |
| **`4.0 bpw` — KroQ** *(pre-heal)* | **`4.01262`** | `A8` | **`23.88 mnat`** | **`10.21m`** | **`97.640%`** | `0.0061%` | **`93.33%`** | **`+1.31%`** | **6 / 6** |
| `4.0 bpw` — `EXL3-mul1 (KF-calib)` *(post-heal)* | `4.01813` | `A16` | `26.75 mnat` | `11.20m` | `97.361%` | `0.0041%` | `92.96%` | `+1.56%` | 0 / 6 |
| `4.0 bpw` — `FITQ 2.0` *(post-heal)* | `4.01298` | `A16` | `37.60 mnat` | `16.05m` | `96.310%` | `0.0081%` | `91.72%` | `+2.15%` | 0 / 6 |
| **`3.0 bpw` — KroQ** *(post-heal `+0 B`)* | **`3.01277`** | `A16` | **`85.57 mnat`** | **`37.61m`** | **`91.799%`** | **`0.0794%`** | **`87.79%`** | **`+4.33%`** | **6 / 6** |
| **`3.0 bpw` — KroQ** *(post-heal `+0 B`)* | **`3.01277`** | `A8` | **`86.09 mnat`** | **`37.82m`** | **`91.751%`** | **`0.0733%`** | **`87.78%`** | **`+4.38%`** | **6 / 6** |
| `3.0 bpw` — `EXL3-mul1 (KF-calib)` *(post-heal `+0 B`)* | `3.01641` | `A16` | `99.80 mnat` | `43.18m` | `90.502%` | `0.1100%` | `86.91%` | `+5.58%` | 0 / 6 |
| `3.0 bpw` — `FITQ 2.0` *(post-heal `+0 B`)* | `3.01298` | `A16` | `122.60 mnat` | `55.25m` | `88.462%` | `0.1344%` | `85.42%` | `+7.31%` | 0 / 6 |

Per-domain KroQ (`A16`) KL breakdown (mnat):
- **`4.0 bpw`:** `wiki 27.70` (`-10.8%` vs `EXL3-mul1 (KF-calib)`) · `code 20.06` (`-15.1%`) · `math 14.64` (`-11.8%`) · `stru 19.39` (`-8.5%`) · `mult 38.51` (`-19.5%`) · `chat 19.01` (`-5.8%`).
- **`3.0 bpw`:** `wiki 104.06` (`-10.1%`) · `code 71.54` (`-18.3%`) · `math 57.28` (`-3.9%`) · `stru 67.00` (`-8.5%`) · `mult 137.84` (`-23.9%`) · `chat 75.72` (`-7.2%`).

> **Honest note on `2.0 bpw`:** The earlier coarse `0.5 bpw`-grid `v3.3b` baseline (`2.01299 bpw`, before `1/8 bpw` Bresenham MCKP, `Lever F`, and `Zipf-MCKP`) scored `396.33 mnat` vs `EXL3-mul1 (KF-calib)` `391.30 mnat` (`+5.03 mnat` / `+1.29%`, winning `code` `331.26` and `mult` `699.81` but trailing on `wiki`/`math`/`stru`/`chat`). KroQ v1.0 adds `1/8 bpw` Bresenham allocation + `Lever F` (`-20.96%` linear-only KL in ablation) + `Zipf-MCKP` (`-54.5%..-89.5%` iso-bytes) specifically for sub-`2.5 bpw` models; the full-model `2.0 bpw` `sealed6` measurement is queued and will be published here once complete.

### 3.2 Cross-Vendor Silicon Verification (`Intel Xe2` + `NVIDIA CUDA` + `C11`)

| Target Platform | Verification Status | Measured Result |
|---|---|---|
| **Intel Arc Battlemage (`bmg_g31` / `bmg_g21`)** | `ocloc` dual-SKU AOT + C++20 engine parity (`12` engines × `7` contracts); live E2E B70 AB/BA pending final silicon run | **`0 B` register spill** (`xefitq_v4_decode.cl` & `xefitq_v4_prefill.cl`), **`0` Float64 SPIR-V**, `0-ULP` `65,536` (`B=16`) + `262,144` (`B=18`) LUT SHA-256 parity, `51`-insn `16× dpas.8x8` K-loop |
| **NVIDIA L4 (`SM89`, `300 GB/s` GDDR6, `242 TOPS` IMMA)** | **Live silicon verified** (`CUDA 13.0`, cold-DRAM ring `>= 384 MiB`, `>= 8× L2`) | **`225.9 GB/s`** `M=1` decode at `K=4.0` (**`75.3%` of pin BW**; `210.3 GB/s` / `4.12×` at `K=3.0`), **`61.92 TOPS`** `IMMA.16832.S8.S8` prefill (`GLM-5.3 M=4096`, `pft128x128`; `3.80×–4.29×` on non-`K=4.0` rungs), **`0` parity mismatches**, **`0 B` spill** (`STL=0`, `LDL=0`) on both `sm_89` and `sm_75` |
| **Portable C11 Reference + Lean 4 Proofs (`kroq` repo)** | Verified CPU (`gcc -Wall -Wextra -Werror`, ASan+UBSan) & Lean 4 | `0-bit` roundtrip across all `37` `1/8 bpw` rungs, `334` Lean 4 theorems (`0 sorry`, `0` custom axioms) |

---

## 4. Full End-to-End Conversion & Serving Guide

The quantization and export pipeline lives in the standalone Apache-2.0 **[`kroq`](https://github.com/SergiioB/kroq)** repository (and uses `xe-serve` directly for serving and inspection).

### Step 1 — Plan & Check Fit (Dry Run, `0` GPU Time)

Always check exact `total_model_bytes`, host RAM budget, and `4 KiB` MoE slab alignment before starting a multi-hour GPU job:

```bash
# In the standalone kroq repository:
python3 -m kroq.cli quantize \
  --model ~/models/MyModel-BF16 \
  --out ~/models/MyModel-KroQ-3.5bpw \
  --bpw 3.5 --frac-grid-step 0.125 \
  --zipf-lmhead-bpw 5.0 --iso-total-bytes-anchor 3.5 \
  --zeroslm-3600 --lever-f auto \
  --dry-run-plan
```

### Step 2 — Collect Calibration Hessians & Quantize (`1×` or `2× B70`)

1. **Calibration (`-cc 4096` on hybrid/sparse models):** collect 6-domain balanced activations (`wiki`, `code`, `math`, `stru`, `mult`, `chat`). Packed upper-triangular (`triu`) Hessian caching cuts Hessian disk usage by `~50%` and allows multi-rung reuse from a single pass.
2. **Pre-heal + 2-sided Kronecker-Fisher + `1/8 bpw` Bresenham + `Lever F` + Turbo Trellis (`beam_circ_k1024` / `beam_circ_k512`):**
   - **Always use the Turbo circular-beam trellis solver:** **`beam_circ_k1024`** (`KROQ_TRELLIS_MODE=auto` / `KROQ_RUN_TRELLIS_MODE=5`) is **`6×–11×` faster AND `+0.08..+0.14 dB` higher SQNR** than brute-force `exact W=16` (`mode=3`) with `0 B` wire change; **`beam_circ_k512`** (`mode=6`) is **`10×–20×` faster** (`16,951 / 10,812 / 4,702 tiles/s` at `2/3/4 bpw` on Intel Arc Pro B70 OpenCL, `0` spills, `0-ULP`). Reserve `mode=-1` (`fp32_exact`) strictly for the 2-second startup self-test.
   - Set `KROQ_CPU_FP64_LDL_MIN_K=12288` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` so wide matrices (`K >= 12288`, e.g. `Muse-30B` `mlp.down_proj` `K=19,968`) run FP64 OAS/Cholesky/LDL on CPU (`0 B` GPU VRAM, keeping `24 GB`-class GPUs under `~10 GiB` peak).
   - On `2×` GPUs, use LPT-balanced dual-GPU scheduling (`--devices 0,1`) with atomic per-layer resume checkpoints (`tmp -> os.replace`) so interrupted runs never lose completed layers.
   - Keep `candidate_selector` (DFlash-2 drafters) at `int8_g128`, never 4-bit.
   - On MoE models (`>= 64` experts), enable router-frequency-weighted DP-MCKP (never cross-expert shared mean/low-rank delta coding) and `4 KiB`-aligned raw expert slabs (`raw_payload % 4096 == 0`).
3. **Optional Dual Forward-KL heal (`+0 B` folded — No-Heal vs Healed):**
   - **No-Heal (fast / data-free or calib-only):** skips post-healing for the quickest turnaround. At **`>= 4.0 bpw`**, KroQ already delivers near-BF16 accuracy (e.g., data-free uniform `Qwen4-35B 4.0 bpw` statistically ties Hessian-calibrated `EXL3-4.17`).
   - **With Dual Forward-KL heal (`--heal-lr-scale 1e-3`, recommended for publication & `<= 3.5 bpw`):** runs micro-batched per-layer post-heal plus short end-to-end forward-KL healing folded directly into FP16 `svh` / `suh` / `g_scale` / norms. Adds **`0` extra bytes and `0` runtime latency**, while cutting held-out KL by **`-10%` to `-25%`** and preventing long-generation drift and thinking-token bloat at `2.0–3.5 bpw`.

```bash
# Full Turbo conversion (1x or 2x GPU, beam_circ_k1024 default, resumable):
KROQ_TRELLIS_MODE=auto KROQ_RUN_TRELLIS_MODE=5 KROQ_CPU_FP64_LDL_MIN_K=12288 \
python3 -m kroq.cli quantize \
  --model ~/models/MyModel-BF16 \
  --out ~/models/MyModel-KroQ-3.5bpw \
  --bpw 3.5 --frac-grid-step 0.125 --frac-min-bpw 1.5 --frac-max-bpw 6.0 \
  --calib-ctx 4096 --zeroslm-3600 --a8-bias-fp32 --lever-f auto \
  --zipf-lmhead-bpw 5.0 --iso-total-bytes-anchor 3.5 \
  --heal-lr-scale 1e-3 --devices 0,1
```

### Step 3 — CPU-Only `KRQ1`/`KRZ1` Export & Mandatory `0-ULP` Disk Verification

Run export and verification strictly CPU-only so GPU memory stays free:

```bash
CUDA_VISIBLE_DEVICES="" ZE_AFFINITY_MASK="" python3 -m kroq.cli verify \
  --checkpoint ~/models/MyModel-KroQ-3.5bpw \
  --check-disk-reconstruction --check-sha256
```

Every exported KroQ checkpoint MUST satisfy:
- Canonical `KRQ1` (`0x3151524B` LE) `uint32[12]` linear headers and (when enabled) `KRZ1` (`0x315A524B` LE) `uint32[12]` Zipf headers — never reversed `0x34564558` (`4VEX`).
- **Input-scale preservation (`FLAG_SUH_IS_FP16`, bit 10):** whenever non-unit `in_scales` are folded into `suh`, `suh` is exported as exact FP16 `(su_full / g_scale).fp16()` with `FLAG_SUH_IS_FP16` set so disk reconstruction matches the quantized weight matrix (`max rel err < 1e-4` / exact FP16 parity) rather than dropping `in_scales`.
- Streaming SHA-256 manifest (`<= 4.5 GB` safetensors shards + `model.safetensors.index.json`) and honest `README.md` model card populated strictly from measured JSONL rows.

### Step 4 — Inspect & Serve in `xe-serve` (Zero Extra Flags)

```bash
# 1. Zero-shard metadata + hardware fit check
python3 tools/xe_check_hf_quant.py ~/models/MyModel-KroQ-3.5bpw --vram-gb 32 --ram-gb 64

# 2. Serve with automatic KRQ1/KRZ1 (or legacy XEV4/XEZ4) detection and GPU profiling
xe-serve serve --model ~/models/MyModel-KroQ-3.5bpw --port 8000
```

Diagnostic rollback environment variables (all OFF by default; see [`docs/CLI-REFERENCE.md`](CLI-REFERENCE.md)):
- `XE_KROQ_PREFILL_FP16=1` (alias `XE_XEFITQ_PREFILL_FP16=1`): force exact FP16 prefill instead of `s8×s8` XMX.
- `XE_KROQ_NO_FUSE=1` (alias `XE_XEFITQ_NO_FUSE=1`): disable fused decode projections (`gate/up`, `Q/K/V`).
- `XE_KROQ_NO_VERIFY_XMX=1` (alias `XE_XEFITQ_NO_VERIFY_XMX=1`): bypass `M=2..16` INT8 XMX verify.
- `XE_KROQ_LORA_NO_DOUBLE=1` (alias `XE_XEFITQ_LORA_NO_DOUBLE=1`): disable rotated LoRA output double-fusion.

---

## Related Docs

- [`docs/QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md) — Format & card picker (`KroQ`, `EXL3`, `MXFP4`, `XeBit`)
- [`docs/QUANTIZATION-ROOFLINE.md`](QUANTIZATION-ROOFLINE.md) — Xe2 bandwidth roofline, power (`W` / `J/tok`), and KroQ vs EXL3/MXFP4 physics
- [`docs/QUANTIZING-MODELS.md`](QUANTIZING-MODELS.md) — Offline conversion pipelines (`KroQ`, `EXL3`, `XeBit`, PLE N-gram tables)
- [`docs/CLI-REFERENCE.md`](CLI-REFERENCE.md) — Complete CLI flags and `XE_KROQ_*` / `XE_XEFITQ_*` environment variables
