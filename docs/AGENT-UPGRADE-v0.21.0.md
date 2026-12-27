# Agent Upgrade Guide — `xe-serve v0.21.0` *(Pre-Release Draft — KroQ Flagship)*

> **Mandatory 0-spill `v0.21.0` kernel pack (pre-tag status):** **`56` modules** (`38` required + `18` optional, including **`xefitq_v4_decode`** [`12` kernels, `128`-GRF] and **`xefitq_v4_prefill`** [`15` kernels, `256`-GRF]), **`1,498` unique `__kernel` symbols**, **`0 B` register spill / `0 B` private / `0 B` scratch** on both `bmg_g21` and `bmg_g31`, and **`0` `OpCapability Float64`** across all `.spv` artifacts.
> Release tarball SHA-256: `[TBD — computed at v0.21.0 tag time after final kernels/build_all.sh pack]`. Until `v0.21.0` is tagged, build locally with `ONLY_STEMS=xefitq_v4_decode,xefitq_v4_prefill ./kernels/build_all.sh` (or full `./kernels/build_all.sh`) and `cmake --build build -j`.

---

## Start Here (95% of Users Need 1 Command)

Most users do **not** need to memorize flags or `XE_*` environment variables. Every lossless `v0.21.0` KroQ (`KRQ1`/`KRZ1` + legacy `XEV4`/`XEZ4` compat) kernel path, Zipf-MCKP `embed_tokens`/`lm_head` decoder, `4 KiB` NVMe MoE slab loader, and rotated LoRA double-fusion path is **ON automatically** when loading a KroQ checkpoint:

```bash
xe-serve quickstart                 # detect Arc GPUs + RAM, print exact download & serve commands
xe-serve run --model ~/models/<dir> # zero-flag serve (--auto via xe-serve doctor; auto-detects KRQ1/KRZ1)
```

---

## What This Means for Your Hardware

| Your Rig | What you actually get in `v0.21.0` | Copy-Paste Starting Point |
|---|---|---|
| **`1× B570 / B580` (`10–12 GB`)** | **KroQ `3.0–3.5 bpw` (`KRQ1`/`KRZ1`) across all 12 engines** — `-14.26%` lower KL than `EXL3-KFC` and `-30.20%` lower KL than `FITQ 2.0` at `3.0 bpw` (`LFM3-1.7B` `sealed6`, `6/6` domains), `1/8 bpw` Bresenham MCKP bit allocation for tight VRAM targets, `KRZ1` Zipf-MCKP tied `embed_tokens`/`lm_head` compression (`~343 MiB` reclaimed on `LFM3-1.7B`), and `0 B` spill `bmg_g21` AOT kernels. | `xe-serve run --model ~/models/Qwen4-35B-A3B-KroQ-3.5bpw` *(auto-wires `--moe-cache-slots` and KV quant)* |
| **`1× Pro B50` (`16 GB`)** | Everything above plus **`Muse Glimmer 1.5 30B` KroQ `3.0–3.5 bpw`** with `KRZ1` Zipf-MCKP vocab compression (`~1.72 GiB` saved at iso-total-model-bytes) or `XE_EMBED_HOST=1` (`-2.50 GiB` VRAM) and `4 KiB` aligned MoE offload for `Qwen4-35B-A3B`. | `xe-serve run --model ~/models/Muse-Glimmer-1.5-30B-KroQ-3.0bpw --kv-quant int4 --max-seq 65536` |
| **`1× Pro B60` (`24 GB`)** | Full-resident **`KroQ 3.5–4.0 bpw`** on `Muse-30B`, `Qwen3.8-27B`, `Gemma-4-12B/26B`, and `Qwen4-35B-A3B` with zero-SLM `0x3600` register transcoding, `M=2..16` INT8 XMX speculative verification, and rotated LoRA output double-fusion (`+0` extra GEMM). | `xe-serve run --model ~/models/Muse-Glimmer-1.5-30B-KroQ-3.5bpw --max-concurrent 4` |
| **`1× Pro B65 / B70` (`32 GB`)** | **Flagship `KroQ 4.0 bpw` (`KRQ1`/`KRZ1`)** (`-13.2%` KL vs `EXL3-KFC`, `-38.2%` vs `FITQ 2.0`, `6/6` domains), `367 TOPS` Xe2 `s8×s8` L2-strip XMX prefill (with automatic exact FP16 prefill on `Gemma-4-12B`), dual-K-slice `128`-GRF `M=1` decode (`0 B` SLM LUT), and `0 B`-pad `4 KiB` `O_DIRECT`/`io_uring` MoE slabs on `180B–763B` models. | `xe-serve run --model ~/models/Muse-Glimmer-1.5-30B-KroQ-4.0bpw --max-seq 131072` |
| **`2× Pro B50 / B60 / B70` (`32–64 GB`)** | Multi-GPU **`--tp 2` / `--pp auto` / `--ep 2`** across KroQ MoE and dense engines (`NemoChonk-95B/422B`, `Qwen3.8-180B`, `GLM-5.3-318B`, `DeepSeek-V4.1-748B/763B`) with `4 KiB`-aligned raw expert slabs separated from RAM metadata (`suh`/`svh`/`s_row`/`g_scale`). | `xe-serve serve --model ~/models/NemoChonk-Nano-95B-KroQ-3.0bpw --tp 2 --max-seq 131072` |

---

## 1. Verified `v0.21.0` KroQ Quality, Compiler & Silicon Readiness

Every quality and compiler figure below is a direct measurement. Pending live `1× B70` end-to-end throughput numbers are marked `[TBD — overnight B70 silicon bench]` and will be filled from real model-card sampling (`T > 0`, `n=3` median after warmup, cold `--no-prefix-cache`) before tagging `v0.21.0`.

### 1.1 Verified `LFM3-1.7B` `sealed6` Held-Out 6-Domain Quality (Iso-Total-Model-Bytes vs BF16)

| Rung & Format | Exact `eff_bpw` | Act | Macro Mean KL ↓ | QuantMark ↑ | Top-1 ↑ | ΔPPL ↓ | Domains Won |
|---|---:|---|---:|---:|---:|---:|---|
| **`4.0 bpw` — KroQ** *(pre-heal)* | **`4.01262`** | `A16` | **`23.22 mnat`** (`-13.2%` vs EXL3-KFC) | **`97.705%`** | **`93.47%`** | **`+1.28%`** | **6 / 6** |
| **`4.0 bpw` — KroQ** *(pre-heal)* | **`4.01262`** | `A8` | **`23.88 mnat`** (`+0.66m` A8 delta) | **`97.640%`** | **`93.33%`** | **`+1.31%`** | **6 / 6** |
| `4.0 bpw` — `EXL3-KFC` *(post-heal)* | `4.01813` | `A16` | `26.75 mnat` | `97.361%` | `92.96%` | `+1.56%` | 0 / 6 |
| `4.0 bpw` — `FITQ 2.0` *(post-heal)* | `4.01298` | `A16` | `37.60 mnat` | `96.310%` | `91.72%` | `+2.15%` | 0 / 6 |
| **`3.0 bpw` — KroQ** *(post-heal `+0 B`)* | **`3.01277`** | `A16` | **`85.57 mnat`** (`-14.26%` vs EXL3-KFC) | **`91.799%`** | **`87.79%`** | **`+4.33%`** | **6 / 6** |
| **`3.0 bpw` — KroQ** *(post-heal `+0 B`)* | **`3.01277`** | `A8` | **`86.09 mnat`** (`+0.52m` A8 delta) | **`91.751%`** | **`87.78%`** | **`+4.38%`** | **6 / 6** |
| `3.0 bpw` — `EXL3-KFC` *(post-heal `+0 B`)* | `3.01641` | `A16` | `99.80 mnat` | `90.502%` | `86.91%` | `+5.58%` | 0 / 6 |
| `3.0 bpw` — `FITQ 2.0` *(post-heal `+0 B`)* | `3.01298` | `A16` | `122.60 mnat` | `88.462%` | `85.42%` | `+7.31%` | 0 / 6 |

> **Honest note on `2.0 bpw`:** The earlier coarse `0.5 bpw`-grid `v3.3b` baseline (`2.01299 bpw`, before `1/8 bpw` Bresenham MCKP, `Lever F`, and `Zipf-MCKP`) scored `396.33 mnat` vs `EXL3-KFC` `391.30 mnat` (`+5.03 mnat` / `+1.29%`, winning `code` `331.26` and `mult` `699.81` but trailing on `wiki`/`math`/`stru`/`chat`). KroQ v1.0 adds `1/8 bpw` Bresenham allocation + `Lever F` (`-20.96%` linear-only KL in ablation) + `Zipf-MCKP` (`-54.5%..-89.5%` iso-bytes) specifically for sub-`2.5 bpw` models; the full-model `2.0 bpw` `sealed6` measurement is queued and will be published once complete.

### 1.2 Verified `ocloc` Dual-SKU Xe2 Kernel Compilation (`bmg_g21` & `bmg_g31` + Portable SPIR-V)

| Kernel Module | GRF / SIMD | Kernels | `bmg_g21` Spill / Priv / Scratch | `bmg_g31` Spill / Priv / Scratch | Warnings | SPIR-V `Float64` | Binary Size |
|---|---|---:|---|---|---:|---:|---:|
| **`xefitq_v4_decode`** (`kernels/xefitq_v4_decode.cl`) | `128` / `SIMD16` | `12 / 12` | **`0 B` / `0 B` / `0 B`** | **`0 B` / `0 B` / `0 B`** | `0` | **`0`** (`156 KiB` `.spv`) | `430 KiB` |
| **`xefitq_v4_prefill`** (`kernels/xefitq_v4_prefill.cl`) | `256` / `SIMD16` | `15 / 15` | **`0 B` / `0 B` / `0 B`** | **`0 B` / `0 B` / `0 B`** | `0` | **`0`** (`285 KiB` `.spv`) | `704 KiB` |

### 1.3 End-to-End `1× Arc Pro B70` Real-Silicon Comparison (`KroQ` vs `EXL3` vs `BF16`)

| Model / Format (`1× B70`, Real Sampling `T=1.0, P=0.95, K=20`, `n=3` Median) | `pp512` (tok/s) | `pp2048` (tok/s) | `pp4096` (tok/s) | `tg128 @ 512` (tok/s) | `tg128 @ 4096` (tok/s) | Eff BW (GB/s) | Peak VRAM (MiB) | Greedy `ndiff=0` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`LFM3-1.7B` — KroQ `4.0 bpw` (`KRQ1`/`KRZ1`)** | `[TBD — overnight B70 silicon bench]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `LFM3-1.7B` — `EXL3 4.0 bpw` | `[TBD — overnight B70 silicon bench]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `LFM3-1.7B` — `BF16` reference | `[TBD — overnight B70 silicon bench]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`Muse-30B` — KroQ `4.0 bpw` (`KRQ1`/`KRZ1`)** | `[TBD — overnight B70 silicon bench]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `Muse-30B` — `EXL3 4.0 bpw` | `[TBD — overnight B70 silicon bench]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

### 1.4 All 12 `xe-serve` Engines Wired for KroQ (`KRQ1`/`KRZ1` + Legacy `XEV4`/`XEZ4`)

- **5 Dense / Hybrid Engines:** `LFM3` (+ `DFlash-2`), `Muse Glimmer 1.5` (+ `MuseLora`), `Llama / Qwen3 Dense`, `Qwen3.5 / Qwen3.8 Hybrid`, `Gemma-4` (auto exact FP16 prefill on `12B`).
- **7 MoE Engines:** `Qwen4-35B-A3B` / `Qwen3.8-180B` (+ `Qwen4Lora`), `NemotronH / Cascade-3`, `Mistral 5 / NemoChonk (95B / 422B)`, `DeepSeek-V4.1-Flash (748B / 763B)`, `GLM-5.3-Flash (318B)` (`4 KiB` cold read pool), `Hy4.1-Flash`, `Inkling-2-Mini`.
- **Format & Wire Features:** Canonical `KRQ1` (`0x3151524B` LE) linear matrices, `KRZ1` (`0x315A524B` LE) Zipf-MCKP tied `embed_tokens`/`lm_head`, transparent legacy `XEV4`/`XEZ4` compatibility, `37` fractional `1/8 bpw` rungs (`1.500..6.000 bpw`), `0x3600` zero-SLM register transcoding, `4 KiB`-aligned NVMe MoE slabs, and rotated LoRA output double-fusion.

---

## 2. 3-Tier Flag Guide (Anti-Flag-Sprawl)

### Tier 1 — Zero-Config Auto (95% of Users)
Run **`xe-serve quickstart`** or **`xe-serve run --model <dir>`** (`serve --auto`). Canonical `KRQ1`/`KRZ1` and legacy `XEV4`/`XEZ4` detection, zero-SLM decode, `367 TOPS` `s8×s8` prefill (or automatic exact FP16 prefill on `Gemma-4-12B`), and `M=2..16` XMX speculative verification are **ON automatically**.

### Tier 2 — Top 5 Power Flags (When Tuning Manually)

| Flag | Default | Turn ON when... | Keep OFF / Default when... |
|---|---|---|---|
| **`--max-concurrent <2..16>`** | `1` | Serving multiple users or agents on `24–32 GB` cards. | Single-user local chat (keeps minimum VRAM). |
| **`--kv-quant <v>` + `--max-seq <N>`** | `bf16`, `32768` | Pushing `64K–1M` context (`int8`/`k8v4` on Qwen4, `int4` on Muse; LFM3 stays `bf16`). | Short `<= 32K` sessions with ample VRAM. |
| **`--dflash` / `--mtp-k` / `--dspark`** | off / auto | Boosting single-user decode (`M=2..16` KroQ INT8 XMX verify keeps `ndiff = 0`). | High concurrency (`C >= 8`) where batching saturates compute. |
| **`--moe-host-gb <GiB>` + `--moe-cache-slots <N\|auto>`** | `auto` / `off` | Offloading KroQ MoE models via `4 KiB`-aligned NVMe/RAM slabs on `10–32 GB` GPUs. | Fully resident single-GPU runs. |
| **`--prefill-precision <auto\|bf16\|int8>`** | `auto` | Forcing exact BF16/FP16 prefill (`bf16`) for diagnostic A/B checks. | Normal serving (`auto` selects exact FP16 on `Gemma-4-12B`, `s8×s8` elsewhere). |

### Tier 3 — Opt-in Diagnostic & Rollback `XE_*` Env Vars (Ignore for Normal Use)

| Env Var (Legacy Alias) | Default | Use ONLY when... | Safe Rollback |
|---|---|---|---|
| **`XE_KROQ_PREFILL_FP16=1`** (`XE_XEFITQ_PREFILL_FP16=1`) | `0` | Forcing exact FP16 prefill instead of `s8×s8` XMX on a KroQ checkpoint for A/B KL debugging. | Unset (`0`) |
| **`XE_KROQ_NO_FUSE=1`** (`XE_XEFITQ_NO_FUSE=1`) | `0` | Disabling fused decode projections (`gate/up+SiLU`, `Q/K/V`) during kernel isolation. | Unset (`0`) |
| **`XE_KROQ_NO_VERIFY_XMX=1`** (`XE_XEFITQ_NO_VERIFY_XMX=1`) | `0` | Bypassing `M=2..16` INT8 XMX verify to isolate speculative verify paths. | Unset (`0`) |
| **`XE_KROQ_LORA_NO_DOUBLE=1`** (`XE_XEFITQ_LORA_NO_DOUBLE=1`) | `0` | Disabling rotated LoRA output double-fusion for LoRA parity diagnostics. | Unset (`0`) |

---

## 3. Exact Recommended Flags Per Model (`v0.21.0`)

| Model | Recommended Launch Flags | Key `v0.21.0` KroQ Rule |
|---|---|---|
| **`LFM3-1.7B` KroQ** | `--model <lfm3-kroq> --kv-quant bf16 --max-seq 32768 [--dflash <dflash2-dir> --dflash-k 15]` | LFM3 uses `--kv-quant bf16` only; `KRZ1` Zipf-MCKP tied vocab is detected automatically. |
| **`Muse Glimmer 1.5 30B` KroQ** | `--model <muse-kroq> --kv-quant int4 --max-seq 131072 [--dflash <assistant> --dflash-k 11]` | `KRZ1` reclaims `~1.72 GiB` VRAM; add `XE_EMBED_HOST=1` on `16 GB` cards if un-Zipf'd. |
| **`Qwen4-35B-A3B` KroQ** | `--model <qwen4-kroq> --kv-quant int8 --max-seq 262144 [--moe-cache-slots auto --moe-host-gb 14]` | `4 KiB`-aligned raw MoE slabs yield `0 B` `O_DIRECT` pad waste across all `37` `1/8 bpw` rungs. |
| **`Gemma-4-12B` KroQ** | `--model <gemma4-kroq> --kv-dtype bf16-shared --max-seq 32768` | Automatic exact FP16 prefill (`auto`) prevents logit-softcap activation drift. |
| **Giant MoE (`95B–763B`) KroQ** | `--model <moe-kroq> --pp auto --devices all --moe-host-gb 42 --max-seq 131072` | Keep `--moe-host-gb <= 42` on `64 GB` RAM hosts (`XE_HOST_PIN_HEADROOM_MB=4096` safety floor). |

See [`docs/KROQ-GUIDE.md`](KROQ-GUIDE.md) for conversion steps, tier selection, and full `sealed6` methodology.

---

## 4. `v0.21.0` Release Readiness Checklist

- [x] **Dual-SKU `0 B` spill & `0` FP64 SPIR-V kernels (`ocloc`):** `xefitq_v4_decode` (`12/12`, `128`-GRF) & `xefitq_v4_prefill` (`15/15`, `256`-GRF) verified with `0` warnings, `0 B` spill/private/scratch on `bmg_g21` & `bmg_g31`, and `0` `OpCapability Float64`.
- [x] **Static stability & manifest gates:** `python3 tests/test_kernel_manifest.py` (`38` required + `18` optional = `56` modules, `1,498` unique `__kernel` symbols) and `python3 tests/audit_static.py` (`ALL STATIC STABILITY GATES PASSED!`).
- [x] **All 12 model engines wired:** canonical `KRQ1`/`KRZ1` + legacy `XEV4`/`XEZ4` compatibility + `tests/test_xefitq_v4_cpu.cpp` unit & ASan coverage.
- [x] **Documentation & skills synced:** `docs/KROQ-GUIDE.md`, `docs/QUANTIZATION-TIERS.md`, `docs/QUANTIZATION-ROOFLINE.md`, `docs/QUANTIZING-MODELS.md`, `docs/CLI-REFERENCE.md`, `docs/AGENT-UPGRADE-v0.21.0.md`.
- [ ] **Real-silicon `1× B70` benchmark sweep (`bench_kroq_b70.py`):** fill `[TBD — overnight B70 silicon bench]` tables for `LFM3-1.7B` and `Muse-30B` (`KroQ` vs `EXL3` vs `BF16`) under real sampling (`T=1.0, P=0.95, K=20`, `n=3` median).
- [ ] **Hardened 20-case E2E parity gate (`tests/xe_exact_parity_harness.py`):** confirm `ndiff = 0` across `spec_vs_serial`, `graph_vs_eager`, `batch_vs_solo` (thinking OFF & ON) on real KroQ checkpoints.
- [ ] **Version & kernel pack tag bump:** bump `src/version.hpp`, `CMakeLists.txt`, `install.sh` (`XE_SERVE_VERSION`, `KERNEL_PACK_VERSION`, `KERNELS_SHA256`), `CHANGELOG.md`, and `README.md` together at release cut.

---

## 5. Hardware Scope & Honesty Notes

- All published `LFM3-1.7B` `sealed6` KL/PPL numbers are direct measurements at iso-total-model-bytes against exact BF16 logits (`docs/KROQ-GUIDE.md` §3.1).
- Cross-vendor live silicon parity (`NVIDIA L4 SM89`, `225.9 GB/s` `M=1` decode, `61.92 TOPS` `IMMA.16832.S8.S8` prefill, `0` mismatches, `0 B` spill) and `334` Lean 4 theorems (`0 sorry`) are verified in the companion Apache-2.0 `kroq` repository.
- Native `1×` and `2× Intel Arc Pro B70` end-to-end KroQ `tok/s`, effective bandwidth, VRAM, and hardened 20-case parity receipts are explicitly marked `[TBD — overnight B70 silicon bench]` until the real-silicon sweep completes — no placeholder numbers are fabricated.
- Greedy (`--greedy`) is reserved strictly for deterministic `ndiff = 0` verification and is never published as headline throughput (`docs/RELEASE-CONDITIONS.md`).
