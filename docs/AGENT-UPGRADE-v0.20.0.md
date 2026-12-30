# Agent Upgrade Guide — `xe-serve v0.20.0` *(KroQ Flagship + Wave 10B–11C)*

> **Mandatory 0-spill `v0.20.0` kernel pack:** **`59` modules** (`38` required + `21` optional, including **`xefitq_v4_decode`** [`128`-GRF], **`xefitq_v4_prefill`** [`256`-GRF], **`xefitq_v4_batch_xmx`**, **`xefitq_v4_moe`** [`256`-GRF], and **`xefitq_v4_moe_decode128`** [`128`-GRF]), **`177` files** (`59` `bmg_g21` + `59` `bmg_g31` + `59` `.spv`), **`1,719` unique `__kernel` symbols**, **`0 B` register spill / `0 B` private / `0 B` scratch** on both `bmg_g21` and `bmg_g31`, and **`0 / 59` `OpCapability Float64`** across all `.spv` artifacts.
> Pinned release kernel pack `xe-serve-kernels-v0.20.0.tar.gz`, SHA-256 **`540c9ff88a05590ef2cb5538a01248bca97d2278a07caa190256472df3fee684`**. Run `xe-serve update` (or `git pull --ff-only && ./install.sh --install-bin`, or `bash kernels/build_all.sh` locally with `ocloc`).

---

## Start Here (95% of Users Need 1 Command)

Most users do **not** need to memorize flags or `XE_*` environment variables. Every lossless `v0.20.0` KroQ (`KRQ1`/`KRZ1` + legacy `XEV4`/`XEZ4` compat) kernel path, Zipf-MCKP `embed_tokens`/`lm_head` decoder, `4 KiB` NVMe MoE slab loader, rotated LoRA double-fusion path, built-in `/ui` chat page, and bare `xe-serve serve --model <dir>` auto-profile is **ON automatically**:

```bash
xe-serve quickstart                 # detect Arc GPUs + RAM, print exact download & serve commands
xe-serve run --model ~/models/<dir> # zero-flag serve (--auto via xe-serve doctor; auto-detects KRQ1/KRZ1)
```

---

## What This Means for Your Hardware

| Your Rig | What you actually get in `v0.20.0` | Copy-Paste Starting Point |
|---|---|---|
| **`1× B570 / B580` (`10–12 GB`)** | **KroQ `3.0–3.5 bpw` (`KRQ1`/`KRZ1`) across all 12 engines** — `-14.26%` lower KL than `EXL3-mul1 (KF-calib)` and `-30.20%` lower KL than `FITQ 2.0` at `3.0 bpw` (`LFM3-1.7B` `sealed6`, `6/6` domains), `1/8 bpw` Bresenham MCKP bit allocation, `KRZ1` Zipf-MCKP tied `embed_tokens`/`lm_head` compression, and `0 B` spill `bmg_g21` AOT kernels. | `xe-serve run --model ~/models/Qwen4-35B-A3B-KroQ-3.5bpw` *(auto-wires `--moe-cache-slots` and KV quant)* |
| **`1× Pro B50` (`16 GB`)** | Everything above plus **`Muse Glimmer 1.5 30B` KroQ `3.0–3.5 bpw`** with `KRZ1` Zipf-MCKP vocab compression, Muse XMX INT4 KV attention (`30.5 -> 3.8 ms` @ 27K), context-copy drafting (`55 -> 136 tok/s` on edits), and `4 KiB` aligned MoE offload for `Qwen4-35B-A3B`. | `xe-serve run --model ~/models/Muse-Glimmer-1.5-30B-KroQ-3.0bpw --kv-quant int4 --max-seq 65536` |
| **`1× Pro B60` (`24 GB`)** | Full-resident **`KroQ 3.5–4.0 bpw`** on `Muse-30B`, `Qwen3.8-27B`, `Gemma-4-12B/26B`, and `Qwen4-35B-A3B` with zero-SLM `0x3600` register transcoding, `M=2..16` INT8 XMX speculative verification, and rotated LoRA output double-fusion (`+0` extra GEMM). | `xe-serve run --model ~/models/Muse-Glimmer-1.5-30B-KroQ-3.5bpw --max-concurrent 4` |
| **`1× Pro B65 / B70` (`32 GB`)** | **Flagship `KroQ 4.0 bpw` (`KRQ1`/`KRZ1`)** (`-13.2%` KL vs `EXL3-mul1 (KF-calib)`, `-38.2%` vs `FITQ 2.0`, `6/6` domains), **`Qwen4-35B-A3B` KroQ `9,670.6 tok/s` `4K` prefill / `117.11 tok/s` decode** (`EXL3 4.17`: `11,949.2` / `134.09 tok/s`), `Muse-30B` EXL3 `87.94 tok/s` median (`106.85` peak) DFlash-2, and `0 B`-pad `4 KiB` `O_DIRECT`/`io_uring` MoE slabs on `180B–763B` models. | `xe-serve run --model ~/models/Qwen4-35B-A3B-KroQ-v1-4.0bpw --kv-quant int8 --max-seq 262144` |
| **`2× Pro B50 / B60 / B70` (`32–64 GB`)** | Multi-GPU **`--tp 2` / `--pp auto` / `--ep 2`** with Wave 11C `--tp 2` prefill overlap: **`Muse-30B` EXL3 `4,004.7 -> 5,593.0 tok/s` (`+39.7%`)**, **`Hy4.1-Flash` EXL3 `1,154.7 -> 1,229.8 tok/s` (`+6.5%`)**, **`Qwen4-35B-A3B` `12,622.7` KroQ / `13,919.8` EXL3 `4K` prefill**, and `NemoChonk-95B` EXL3 `--tp 2` `--max-concurrent 16` (`286 tok/s`, `ndiff = 0`). | `xe-serve serve --model ~/models/Qwen4-35B-A3B-KroQ-v1-4.0bpw --tp 2 --max-seq 262144` |

---

## 1. Verified `v0.20.0` KroQ Quality, Compiler & Live B70 Silicon Receipts

Every figure below is a direct measurement (`T > 0` real model-card sampling for throughput; `--greedy` strictly for deterministic `ndiff = 0` parity).

### 1.1 Verified `LFM3-1.7B` `sealed6` Held-Out 6-Domain Quality (Iso-Total-Model-Bytes vs BF16)

| Rung & Format | Exact `eff_bpw` | Act | Macro Mean KL ↓ | QuantMark ↑ | Top-1 ↑ | ΔPPL ↓ | Domains Won |
|---|---:|---|---:|---:|---:|---:|---|
| **`4.0 bpw` — KroQ** *(pre-heal)* | **`4.01262`** | `A16` | **`23.22 mnat`** (`-13.2%` vs `EXL3-mul1 (KF-calib)`) | **`97.705%`** | **`93.47%`** | **`+1.28%`** | **6 / 6** |
| **`4.0 bpw` — KroQ** *(pre-heal)* | **`4.01262`** | `A8` | **`23.88 mnat`** (`+0.66m` A8 delta) | **`97.640%`** | **`93.33%`** | **`+1.31%`** | **6 / 6** |
| `4.0 bpw` — `EXL3-mul1 (KF-calib)` *(post-heal)* | `4.01813` | `A16` | `26.75 mnat` | `97.361%` | `92.96%` | `+1.56%` | 0 / 6 |
| `4.0 bpw` — `FITQ 2.0` *(post-heal)* | `4.01298` | `A16` | `37.60 mnat` | `96.310%` | `91.72%` | `+2.15%` | 0 / 6 |
| **`3.0 bpw` — KroQ** *(post-heal `+0 B`)* | **`3.01277`** | `A16` | **`85.57 mnat`** (`-14.26%` vs `EXL3-mul1 (KF-calib)`) | **`91.799%`** | **`87.79%`** | **`+4.33%`** | **6 / 6** |
| **`3.0 bpw` — KroQ** *(post-heal `+0 B`)* | **`3.01277`** | `A8` | **`86.09 mnat`** (`+0.52m` A8 delta) | **`91.751%`** | **`87.78%`** | **`+4.38%`** | **6 / 6** |
| `3.0 bpw` — `EXL3-mul1 (KF-calib)` *(post-heal `+0 B`)* | `3.01641` | `A16` | `99.80 mnat` | `90.502%` | `86.91%` | `+5.58%` | 0 / 6 |
| `3.0 bpw` — `FITQ 2.0` *(post-heal `+0 B`)* | `3.01298` | `A16` | `122.60 mnat` | `88.462%` | `85.42%` | `+7.31%` | 0 / 6 |

### 1.2 Verified `1×` & `2× Arc Pro B70` Real-Silicon Throughput (`v0.20.0`, `ndiff = 0`)

| Model / Format | Topology | `pp4096` Prefill (tok/s) | Decode (tok/s, real `T>0` sampling) | Greedy Parity |
|---|---|---:|---:|---|
| **`Qwen4-35B-A3B` — KroQ `4.0 bpw`** | `1× B70` | **`9,670.6`** | **`117.11`** (`T=1.0, P=0.95, K=20`) | `ndiff = 0` |
| **`Qwen4-35B-A3B` — KroQ `3.0 bpw`** | `1× B70` | — | **`109.69`** (`T=1.0, P=0.95, K=20`) | `ndiff = 0` |
| **`Qwen4-35B-A3B` — KroQ `4.0 bpw`** | `2× B70 --tp 2` | **`12,622.7`** | — | `ndiff = 0` |
| `Qwen4-35B-A3B` — `EXL3 4.17 bpw` | `1× / 2× B70` | **`11,949.2 / 13,919.8`** | **`134.09`** (`1×`, `T=1.0, P=0.95, K=20`) | `ndiff = 0` |
| **`LFM3-1.7B` — KroQ `4.0 bpw`** | `1× B70` | — | **`229.71`** (sampled median) | `ndiff = 0` |
| **`Muse-Glimmer-1.5-30B` — `EXL3 4.0 bpw`** | `2× B70 --tp 2` | **`5,593.0`** (`+39.7%` vs `4,004.7`) | **`87.94`** (`1×` DFlash-2 `K=11`, peak `106.85`) | `ndiff = 0` |
| **`Hy4.1-Flash` — `EXL3 3.0 bpw`** | `2× B70 --tp 2` | **`1,229.8`** (`+6.5%` default INT8 overlap) | — | `ndiff = 0` |
| **`NemoChonk-Nano-95B` — `EXL3 4.12 bpw`** | `2× B70 --tp 2` | **`6,681`** | **`112 / 200 / 244 / 286`** (`C=1/4/8/16`) | `ndiff = 0` |

### 1.3 All 12 `xe-serve` Engines Wired for KroQ (`KRQ1`/`KRZ1` + Legacy `XEV4`/`XEZ4`)

- **5 Dense / Hybrid Engines:** `LFM3` (+ `DFlash-2`), `Muse Glimmer 1.5` (+ `MuseLora`), `Llama / Qwen3 Dense`, `Qwen3.5 / Qwen3.8 Hybrid`, `Gemma-4` (auto exact FP16 prefill on `12B`).
- **7 MoE Engines:** `Qwen4-35B-A3B` / `Qwen3.8-180B` (+ `Qwen4Lora`), `NemotronH / Cascade-3`, `Mistral 5 / NemoChonk (95B / 422B)`, `DeepSeek-V4.1-Flash (748B / 763B)`, `GLM-5.3-Flash (318B)` (`4 KiB` cold read pool), `Hy4.1-Flash`, `Inkling-2-Mini`.
- **Format & Wire Features:** Canonical `KRQ1` (`0x3151524B` LE) linear matrices, `KRZ1` (`0x315A524B` LE) Zipf-MCKP tied `embed_tokens`/`lm_head`, transparent legacy `XEV4`/`XEZ4` compatibility, `37` fractional `1/8 bpw` rungs (`1.500..6.000 bpw`), `0x3600` zero-SLM register transcoding, `4 KiB`-aligned NVMe MoE slabs, and rotated LoRA output double-fusion.

---

## 2. 3-Tier Flag Guide (Anti-Flag-Sprawl)

### Tier 1 — Zero-Config Auto (95% of Users)
Run **`xe-serve quickstart`**, **`xe-serve run --model <dir>`**, or bare **`xe-serve serve --model <dir>`** (`--auto`). Canonical `KRQ1`/`KRZ1` detection, zero-SLM decode, `367 TOPS` `s8×s8` prefill, `M=2..16` XMX speculative verification, and the built-in `/ui` chat page are **ON automatically**.

### Tier 2 — Top 5 Power Flags (When Tuning Manually)

| Flag | Default | Turn ON when... | Keep OFF / Default when... |
|---|---|---|---|
| **`--max-concurrent <2..16>`** | `1` | Serving multiple users or agents on `24–32 GB` cards. | Single-user local chat (keeps minimum VRAM). |
| **`--kv-quant <v>` + `--max-seq <N>`** | `bf16`, `32768` | Pushing `64K–1M` context (`int8`/`k8v4` on Qwen4, `int4` on Muse; LFM3 stays `bf16`). | Short `<= 32K` sessions with ample VRAM. |
| **`--dflash` / `--mtp-k` / `--dspark`** | off / auto | Boosting single-user decode (`M=2..16` KroQ INT8 XMX verify keeps `ndiff = 0`). | High concurrency (`C >= 8`) where batching saturates compute. |
| **`--moe-host-gb <GiB>` + `--moe-cache-slots <N\|auto>`** | `auto` / `off` | Offloading KroQ/EXL3 MoE models via `4 KiB`-aligned NVMe/RAM slabs on `10–32 GB` GPUs. | Fully resident single-GPU runs. |
| **`--prefill-precision <auto\|bf16\|int8>`** | `auto` | Forcing exact BF16/FP16 prefill (`bf16`) for diagnostic A/B checks. | Normal serving (`auto` selects exact FP16 on `Gemma-4-12B`, `s8×s8` elsewhere). |

### Tier 3 — Opt-in Diagnostic & Rollback `XE_*` Env Vars (Ignore for Normal Use)

| Env Var (Legacy Alias) | Default | Use ONLY when... | Safe Rollback |
|---|---|---|---|
| **`XE_KROQ_PREFILL_FP16=1`** (`XE_XEFITQ_PREFILL_FP16=1`) | `0` | Forcing exact FP16 prefill instead of `s8×s8` XMX on a KroQ checkpoint for A/B KL debugging. | Unset (`0`) |
| **`XE_KROQ_NO_FUSE=1`** (`XE_XEFITQ_NO_FUSE=1`) | `0` | Disabling fused decode projections (`gate/up+SiLU`, `Q/K/V`) during kernel isolation. | Unset (`0`) |
| **`XE_KROQ_NO_VERIFY_XMX=1`** (`XE_XEFITQ_NO_VERIFY_XMX=1`) | `0` | Bypassing `M=2..16` INT8 XMX verify to isolate speculative verify paths. | Unset (`0`) |
| **`XE_KROQ_LORA_NO_DOUBLE=1`** (`XE_XEFITQ_LORA_NO_DOUBLE=1`) | `0` | Disabling rotated LoRA output double-fusion for LoRA parity diagnostics. | Unset (`0`) |

---

## 3. Exact Recommended Flags Per Model (`v0.20.0`)

| Model | Recommended Launch Flags | Key `v0.20.0` KroQ Rule |
|---|---|---|
| **`LFM3-1.7B` KroQ** | `--model <lfm3-kroq> --kv-quant bf16 --max-seq 32768 [--dflash <dflash2-dir> --dflash-k 15]` | LFM3 uses `--kv-quant bf16` only; `KRZ1` Zipf-MCKP tied vocab is detected automatically. |
| **`Muse Glimmer 1.5 30B` KroQ** | `--model <muse-kroq> --kv-quant int4 --max-seq 131072 [--dflash <assistant> --dflash-k 11]` | `KRZ1` reclaims `~1.72 GiB` VRAM; add `XE_EMBED_HOST=1` on `16 GB` cards if un-Zipf'd. |
| **`Qwen4-35B-A3B` KroQ** | `--model <qwen4-kroq> --kv-quant int8 --max-seq 262144 [--moe-cache-slots auto --moe-host-gb 14]` | `4 KiB`-aligned raw MoE slabs yield `0 B` `O_DIRECT` pad waste across all `37` `1/8 bpw` rungs. |
| **`Gemma-4-12B` KroQ** | `--model <gemma4-kroq> --kv-dtype bf16-shared --max-seq 32768` | Automatic exact FP16 prefill (`auto`) prevents logit-softcap activation drift. |
| **Giant MoE (`95B–763B`) KroQ** | `--model <moe-kroq> --pp auto --devices all --moe-host-gb 42 --max-seq 131072` | Keep `--moe-host-gb <= 42` on `64 GB` RAM hosts (`XE_HOST_PIN_HEADROOM_MB=4096` safety floor). |

See [`docs/KROQ-GUIDE.md`](KROQ-GUIDE.md) for conversion steps, tier selection, and full `sealed6` methodology.

---

## 4. `v0.20.0` Release Verification Summary

- [x] **Dual-SKU `0 B` spill & `0` FP64 SPIR-V kernel pack (`ocloc`):** **`59` modules** (`38` required + `21` optional, **`177` files**, **`1,719` unique `__kernel` symbols**), **`0 B` spill / private / scratch** on `bmg_g21` & `bmg_g31`, **`0 / 59` `OpCapability Float64`**, SHA-256 `540c9ff88a05590ef2cb5538a01248bca97d2278a07caa190256472df3fee684`.
- [x] **CI & static stability gates:** `CI Verdict` green on PR #562 (`269/269` CPU unit suites, sanitizers, runtime smoke, `Kernel 0-spill gate`, `audit_static.py`, `test_ratchet.py`, `test_kernel_manifest.py`).
- [x] **All 12 model engines wired:** canonical `KRQ1`/`KRZ1` + legacy `XEV4`/`XEZ4` compatibility + Wave 10B/11A/11C Xe2 prefill & `--tp 2` overlap verified on live `1×` and `2× Arc Pro B70` (`ndiff = 0`).
- [x] **Version & kernel pack tag bump:** `src/version.hpp`, `CMakeLists.txt`, `install.sh`, `CHANGELOG.md`, `README*.md`, `docs/HARDWARE-SETUP-GUIDE.md`, and `docs/AGENT-UPGRADE-v0.20.0.md` synced to `v0.20.0`.

