# xe-serve

**Native Level-Zero C++20 LLM inference engine for Intel Arc Xe2 GPUs.**
Single binary · zero Python runtime · zero PyTorch · Docker optional · OpenAI-compatible HTTP/SSE server · 3.6–9 s warm NVMe model load.

<p align="center">
  <img src="assets/v014-b70-before-after.png" alt="xe-serve v0.13.0 vs v0.14.0 benchmarks on 1x Intel Arc Pro B70 (100% real model-card sampling)" width="100%">
</p>

<p align="center">
  <img src="assets/v014-context-scaling-curve.png" alt="xe-serve v0.14.0 full context-depth scaling curve (4K to 505K live on 1x Arc Pro B70: DFlash-7, k8v4 MTP-K2, and serial decode under real sampling)" width="100%">
</p>

<p align="center">
  <img src="assets/v014-quality-vs-efficiency.png" alt="xe-serve v0.14.0 quality vs memory trade-off across KV/state quantization and XeBit weight tiers" width="100%">
</p>

<p align="center">
  <img src="assets/v014-xedraft-architecture.png" alt="xe-serve v0.14.0 XeDraft open Apache-2.0 drafter architecture and DSpine B=16 speculative stack" width="100%">
</p>

<p align="center">
  <img src="assets/v014-all-cards-v013-vs-v014.png" alt="xe-serve v0.13.0 vs v0.14.0 across Battlemage VRAM profiles (real sampling; VRAM-cap sims vs native B70)" width="100%">
</p>

<p align="center">
  <img src="assets/v014-cross-model-breakthroughs.png" alt="xe-serve v0.14.0 cross-model and production serving breakthroughs" width="100%">
</p>

---

## Quick Start (3 Commands)

**Requirements:** Linux with Intel GPU compute runtime (`intel-level-zero-gpu` / `libze-dev`), `cmake >= 3.20`, and `g++` (C++20). `./install.sh` compiles all 26 required Xe2 kernel modules (78 files) locally with `ocloc` + `python3` (0-spill verified) or automatically downloads the SHA-256-verified prebuilt kernel pack (`bmg_g21`, `bmg_g31`, and portable `.spv`) from the GitHub Release.

```bash
# 1. Clone and build (checks dependencies, prepares kernels, builds Release binary, checks GPUs)
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh

# 2. Download a published XeBit checkpoint (example: Gemma-4-26B-A4B)
hf download SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ --local-dir ./models/gemma-4-26b

# 3. Start the OpenAI-compatible API server
./build/xe-serve serve --model ./models/gemma-4-26b --suffix-draft 4 --port 8000
```

Test it immediately with `curl` (or point **Open WebUI**, **Cline**, **Continue**, or the **OpenAI SDK** at `http://127.0.0.1:8000/v1`):

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","stream":true,"max_tokens":256,"messages":[{"role":"user","content":"Write a Python binary search function."}]}'
```

Or run a quick single-turn CLI chat without starting a server:

```bash
./build/xe-serve --model ./models/gemma-4-26b --suffix-draft 4 --chat "Explain TCP slow start in 5 bullets."
```

> **Linux GPU permissions:** If `./install.sh` warns about `/dev/dri/renderD128`, run `sudo usermod -aG render,video $USER && newgrp render`.

---

> **Receipt key & archive boundary:** This file is an archival benchmark ledger, not a current-release matrix. Tags below use `xe-serve vX.Y.Z @ hardware`; external incumbent numbers are cookbook controls, not xe-serve measurements. `v0.6.0`-through-`v0.14.0` per-card receipts are maintained in [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md) and [`AGENT-UPGRADE-v0.14.0.md`](AGENT-UPGRADE-v0.14.0.md) instead of being backfilled here without the original benchmark shapes. To measure before/after real-sampling performance on your own GPU, run `python3 tools/xe_release_bench.py`.

---

## `v0.5.0` Quiet-Host `n=3` Verified Matrix (`Qwen4-35B-A3B` 4-Tier + `Looped T=3`)

> These numbers were measured on `v0.5.0`. **Upgrading?** See [`docs/AGENT-UPGRADE-v0.14.0.md`](AGENT-UPGRADE-v0.14.0.md). Newer native per-card receipts are in [`docs/HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md). For GPU fit & context limits across `B570 → 2× B70`, see [`docs/QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md).

### Benchmark Shape (Exact)
- **Hardware:** `1×` or `2× Intel Arc Pro B70` (`bmg_g31`, 32 GB, 230 W), quiet host.
- **Engine & Flags:** `xe-serve v0.5.0` (lossless W8A16 VNNI Hyper-Connections + per-row W8A16 `lm_head` default, Turbo Waves 1/2A/2B), `--max-seq 12288`, `--prefill-chunk 2048` (`chunk=2048`), `--no-vision`, `--no-prefix-cache`, warm **`n=3` median** (`spread% = (max - min) / med × 100`).
- **Prompts:**
  - `0K` decode (`Serial` / `DFlash-K7`): Python A* prompt (`54` prompt tokens, `512` completion tokens)
  - `2K` prefill: `1,999` prompt tokens, `16` completion tokens
  - `8K` context (`Serial` / `DFlash-K7`): `8,075` prompt tokens, `128` completion tokens
- **Greedy Parity Gate:** All 5 base configs verified **`96/96` bit-exact** (`Serial == MTP-2 == DFlash-2`, `ndiff_mtp2 = 0`, `ndiff_dflash = 0`); `Looped T=3` verified bit-exact with `--dflash` (`ndiff = 0`).
- **Cold CLI Load:** **`~6.86s`** with `mmap-fast` PLE (no `mlock` rlimit, `XeBit4.9 TP=1`), plus **32 pre-recorded Level-Zero replay graphs** in **`~37 ms`**.

### Quiet-Host `n=3` Throughput Table (`v0.5.0 @ 1×/2× B70`, `tok/s`, Median & Spread%)

| Config | Weight VRAM (`12K` Alloc) | `2K` Prefill (`spread%`) | `8K` Prefill (`spread%`) | Serial `0K` Dec (`spread%`) | Serial `8K` Dec (`spread%`) | DFlash-K7 `0K` Dec (`spread%`) | DFlash-K7 `8K` Dec (`spread%`) | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`XeBit4.3`** (`1× B70 TP=1`) | `16.24` (`16.98 GiB`) | `7,392.0` (`0.18%`) | `6,175.7` (`0.16%`) | `115.59` (`3.62%`) | `104.11` (`2.21%`) | **`224.67`** (`3.07%`) | **`189.72`** (`3.86%`) | `96/96 ndiff=0` |
| **`XeBit4.9`** (`1× B70 TP=1`) | `18.74` (`19.48 GiB`) | **`7,728.6`** (`0.03%`) | **`6,419.8`** (`0.08%`) | **`116.93`** (`2.44%`) | **`106.08`** (`3.70%`) | `199.23` (`4.50%`) | `165.76` (`3.37%`) | `96/96 ndiff=0` |
| **`XeBit6.1`** (`1× B70 TP=1`) | `23.66` (`24.40 GiB`) | `7,504.7` (`0.07%`) | `6,256.9` (`0.24%`) | `114.12` (`3.23%`) | `103.20` (`3.25%`) | `197.83` (`1.22%`) | `158.17` (`7.42%`) | `96/96 ndiff=0` |
| **`XeBit4.9`** (`2× B70 TP=2`) | `18.74` (`10.44 GiB/GPU`) | **`8,642.6`** (`0.30%`) | **`7,775.0`** (`4.09%`) | **`140.64`** (`3.26%`) | **`124.84`** (`4.73%`) | **`221.87`** (`2.54%`) | **`205.26`** (`3.40%`) | `96/96 ndiff=0` |
| **`XeBit8.6`** (`2× B70 TP=2`) | `32.22` (`17.84 GiB/GPU`) | `7,943.1` (`0.17%`) | `7,253.2` (`0.02%`) | `134.40` (`2.28%`) | `121.43` (`2.56%`) | `218.20` (`3.02%`) | `183.62` (`0.56%`) | `96/96 ndiff=0` |
| **`Looped T=3`** (`XeBit4.9`, `1× B70`) | `+0.2 GiB + 16.5 KiB/tok`* | `695.7` (`0.03%`, 54-tok) | — | `60.19` (`2.72%`) | — | **`123.90`** (`2.36%`) | — | `ndiff=0` |

*\*`Looped T=3` (`sliderforthewin/Looped-Qwen4-35B-A3B`, experimental third-party add-on) adds `+0.2 GiB weights/buffers + 16.5 KiB/tok` KV on `TP=1` (`+2.27 GiB` at `128K`). DFlash-2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0) is an optional third-party add-on and is not bundled with `xe-serve`.*

### Runtime-Faithful 4-Tier Quality (`v0.5.0` W8A16-HC + W8A16 `lm_head` Default)

Measured directly via `xe-serve v0.5.0 --eval-seq-logits` on **`n = 2,048 (4×512 windows)` per domain** (`4,096` tokens total across WikiText-2 + Code) against the unquantized **BF16 gold reference**. Do not rank raw KL figures directly against other harnesses/token slices (e.g., `4×512` vs `80×4096`); quantization approximates BF16 and never claims to beat it.

| Tier | Rung | Weight VRAM | WT2 Mean KL ↓ | WT2 Top-1 / 5 / 10 | Code Mean KL ↓ | Code Top-1 / 5 / 10 |
|---|---|---:|---:|---|---:|---|
| **`XeBit4.3`** | Compact | `16.24 GiB` | `0.11106` | `85.99% / 98.93% / 99.56%` | `0.18396` | `90.82% / 98.73% / 99.37%` |
| **`XeBit4.9`** | **Standard** | `18.74 GiB` | **`0.06581`** | **`89.16% / 99.66% / 99.95%`** | **`0.11622`** | **`92.58% / 99.46% / 99.76%`** |
| **`XeBit6.1`** | Ultra | `23.66 GiB` | **`0.05206`** | **`90.53% / 99.71% / 99.90%`** | **`0.10755`** | **`92.38% / 99.56% / 99.76%`** |
| **`XeBit8.6`** | Max (`TP=2`) | `32.22 GiB` | **`0.03194`** | **`91.55% / 99.80% / 99.95%`** | **`0.06848`** | **`94.09% / 99.51% / 99.85%`** |

### Community Hardware Receipts (`Arc Pro B65` 32K Hybrid Prefix Cache)

- **`1× Arc Pro B65 (bmg_g31, 32 GB)` (`v0.4.2`, Issue `#7`, `@timnevits`):** 32K hybrid prefix-cache TTFT dropped **`10,410.7 ms → 61.3 ms`** (**`~170×`** immediate hit) and **`153.2 ms`** (**`~68×`** revisit), with **`15/15` byte-identical** outputs and **`6/6` exact code revisits** (building on `@timnevits`'s earlier `v0.3.4` `43K–262K` sweep with `15/15` retrieval).

---

## Qwen4-35B-A3B Native Xe2 Engine Archive (`v0.3.0`-`v0.4.2`) — `1× B70`, `2× B70 (--tp 2)`, & Continuous Batching

`xe-serve` includes day-0 native Intel Xe2 support for **`Qwen/Qwen4-35B-A3B`** (40L hybrid Gated DeltaNet + native Query-Aware Sparse Attention + 256-expert MoE + Hyper-Connections + 160M-row PLE N-gram table + built-in MTP speculative decoding), multi-GPU **`--tp N`**, OpenAI HTTP/SSE **`--max-concurrent C`** continuous batching (with automatic single-user MTP), and **Low-RAM `--ngram-residency auto`** (`O_DIRECT` NVMe streaming + bounded row cache so **8–16 GB RAM hosts** run at full INT8 N-gram fidelity with only **`4.15 GiB` peak host RAM**).

### Published `Qwen4-35B-A3B` XeBit Checkpoints (Apache 2.0)

| Tier | Hugging Face Checkpoint | Safetensors | VRAM (`0K` → `128K`, `1× B70`) | VRAM/GPU (`0K` → `128K`, `TP=2`) |
|---|---|---:|---:|---:|
| **`XeBit4`** (Quality) | [`SergiioB/Qwen4-35B-A3B-XeBit4`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4) | `20.08 GiB` | `19.77 → 22.00 GiB` | `10.31 → 11.36 GiB` |
| **`XeBit3.6m`** (Balanced) | [`SergiioB/Qwen4-35B-A3B-XeBit3.6m`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit3.6m) | `17.49 GiB` | `17.17 → 19.40 GiB` | `9.06 → 10.11 GiB` |
| **`XeBit3`** (Compact) | [`SergiioB/Qwen4-35B-A3B-XeBit3`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit3) | `16.24 GiB` | `15.92 → 18.15 GiB` | `8.44 → 9.49 GiB` |

```bash
# Download & serve on 1× B60/B70 (8–16 GB RAM hosts automatically use O_DIRECT NVMe streaming!)
hf download SergiioB/Qwen4-35B-A3B-XeBit4 --local-dir ./models/qwen4-xebit4
./build/xe-serve serve --model ./models/qwen4-xebit4 --mtp-k 1 --prefill-chunk 2048 --max-seq 16384 --max-concurrent 8 --port 8000

# Or serve on 2× B70 with Tensor Parallelism (--tp 2)
./build/xe-serve serve --model ./models/qwen4-xebit4 --tp 2 --mtp-k 1 --prefill-chunk 2048 --max-seq 32768 --max-concurrent 8 --port 8000
```

### Full Context-Length Sweep (`v0.3.0 @ 1×/2× B70`; `0K` → `128K`, Official Sampling `T=1.0, top_p=0.95, top_k=20`, Cold Prefill `ch=2048`)

All rates measured live on **Intel Arc Pro B70 (`bmg_g31`, 230 W / 2,800 MHz)** with same-session serial (`--mtp-k 0`) controls. Greedy `MTP K=2` vs serial passes **`64/64 ndiff=0`** across all 3 tiers on both `TP=1` and `TP=2`.

| Setup | Tier | `0K` Decode (`K1` / `K0`) | `2K` Prefill / Dec | `8K` Prefill / Dec (`K1` / `K0`) | `32K` Prefill / Dec (`K1` / `K0`) | `64K` Prefill / Dec | `128K` Prefill / Dec (`K1` / `K0`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **1× B70** | **`XeBit4`** | `171.8` / `127.0` | **`7,771`** / `160.2` | **`7,174`** / `162.0` (`113.8`) | `6,338` / `154.7` (`107.8`) | `5,782` / `146.0` | **`5,168`** / **`130.7`** (`89.5`) |
| **1× B70** | **`XeBit3.6m`** | `173.1` / `124.8` | — | `6,088` / `155.8` (`113.0`) | `6,256` / `146.3` (`100.0`) | — | **`5,156`** / **`129.2`** (`88.9`) |
| **1× B70** | **`XeBit3`** | **`179.8`** / `125.0` | — | `7,010` / `162.9` (`112.7`) | `6,240` / `155.7` (`106.7`) | — | **`5,132`** / **`129.3`** (`88.3`) |
| **2× B70 (`TP=2`)** | **`XeBit4`** | **`201.1`** / `148.5` | `5,654` / `192.4` | `6,704` / **`191.2`** (`131.3`) | `6,590` / **`178.9`** (`123.3`) | `6,214` / `163.9` | **`5,629`** / **`146.9`** (`99.3`) |
| **2× B70 (`TP=2`)** | **`XeBit3.6m`** | `186.1` / `139.8` | — | **`7,010`** / `186.9` (`127.2`) | **`6,679`** / `176.8` (`119.7`) | — | **`5,612`** / **`143.4`** (`96.9`) |
| **2× B70 (`TP=2`)** | **`XeBit3`** | `186.2` / `143.1` | — | `6,816` / `185.2` (`126.6`) | `6,570` / `175.9` (`118.9`) | — | **`5,609`** / **`145.2`** (`96.6`) |

### Live OpenAI HTTP/SSE Continuous Batching (`v0.3.0 @ 1×/2× B70`; `XeBit4`, `T=1.0, top_p=0.95, top_k=20`, `--mtp-k 1`)

| Setup | `C=1` (Single User + MTP) | `C=2` Aggregate | `C=4` Aggregate | `C=8` Aggregate |
|---|---:|---:|---:|---:|
| **1× B70 (`--max-seq 16384`)** | **`176.6 tok/s` (`v0.3.0`)** (`40 ms` TTFT) | `185.7 tok/s` (`97.0`/user) | `251.0 tok/s` (`66.5`/user) | **`295.3 tok/s`** (`39.8`/user) |
| **2× B70 `TP=2` (`--max-seq 32768`)** | **`139.7–201.5 tok/s` (`v0.3.0`)** | `173.3 tok/s` (`86.2`/user) | `226.0 tok/s` (`56.5`/user) | **`335.8 tok/s`** (`42.4`/user) |

### Low-RAM Host Support (`--ngram-residency auto|ram|nvme|mmap`)

`Qwen4-35B-A3B` includes a 160M-row (`19.37 GiB` INT8) PLE N-gram table. `--ngram-residency auto` (the default) automatically selects:
- **`ram`** when `MemAvailable >= table + 4 GiB` (`mmap` + THP + prefault + `mlock`), or
- **`nvme`** (`O_DIRECT` aligned `pread` + bounded sharded row cache, `--ngram-cache-mb 256`) on **8–16 GB RAM hosts** — verified **`64/64 ndiff=0`** bit-exact vs `ram`, **`4.15 GiB` peak host RSS** (vs `26.35 GiB` in `ram` mode), **`7,005 tok/s`** cold 8K prefill, and **`171.9 tok/s`** decode (`v0.3.0 @ 1× B70`) (`98.7%` of full-RAM speed!).
- Compact **Format 3 (`LM4_GLOBAL_ROW128`, `9.54 GiB`, `64 B/row`, `20.09 dB` SQNR)** is published standalone at [`SergiioB/Qwen4-35B-A3B-PLE-Table`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE-Table) and supported natively (`tools/convert_ngram_lm4.py`), cutting table download size in half with zero weight folding.

### `v0.4.0` Xe2 Drafting, BF16 XMX Dense, Fast GDN & Adaptive `K` (`1×` & `2× B70`)

Same-session head-to-head on **Intel Arc Pro B70 (`bmg_g31`, 230 W)** (`Qwen4-35B-A3B-XeBit4` + `RadixArk/Qwen4-35B-A3B-Dflash2`, zero environment flags, official sampling `T=1.0, top_p=0.95, top_k=20`, `256` output tokens, greedy parity **`8/8` bit-exact `0` diffs** across both `1×` and `TP=2`, logit drift **`max_abs=0.000e+00`, `KL=0.000e+00`** vs `v0.3.4`):

| Benchmark Suite (`Qwen4-35B-A3B-XeBit4`) | `1× B70` `v0.3.4` | `1× B70` **`v0.4.0`** | Gain | `2× B70 (TP=2)` `v0.3.4` | `2× B70 (TP=2)` **`v0.4.0`** | Gain |
|---|---:|---:|---:|---:|---:|---:|
| **Serial (`K=0`, 4-domain mean)** (`v0.3.4`/`v0.4.0` @ B70) | `141.7 tok/s` | **`143.4 tok/s`** | `+1.2%` | `170.7 tok/s` | **`175.9 tok/s`** | `+3.0%` |
| **MTP (`--mtp-k 1`, 4-domain mean)** (`v0.3.4`/`v0.4.0` @ B70) | `185.3 tok/s` | **`195.9 tok/s`** | **`+5.7%`** | `248.1 tok/s` | **`254.4 tok/s`** | `+2.5%` |
| **DFlash-2 — 4-Domain Gate Mean** (`v0.3.4`/`v0.4.0` @ B70) | `188.1 tok/s` | **`246.9 tok/s`** | **`+31.3%`** | `280.1 tok/s` | **`315.4 tok/s`** | **`+12.6%`** |
| ↳ DFlash-2 **Code** (`v0.3.4`/`v0.4.0` @ B70) | `232.1 tok/s` | **`277.8 tok/s`** | **`+19.7%`** | `317.8 tok/s` | `308.8 tok/s` | `-2.8%` |
| ↳ DFlash-2 **Edit / Refactor** (`v0.3.4`/`v0.4.0` @ B70) | `172.1 tok/s` | **`253.9 tok/s`** | **`+47.5%`** | `276.4 tok/s` | **`360.9 tok/s`** | **`+30.6%`** |
| ↳ DFlash-2 **Math** (`v0.3.4`/`v0.4.0` @ B70) | `212.2 tok/s` | **`248.4 tok/s`** | **`+17.1%`** | `312.6 tok/s` | **`346.3 tok/s`** | **`+10.8%`** |
| ↳ DFlash-2 **Prose** (`v0.3.4`/`v0.4.0` @ B70) | `135.9 tok/s` | **`207.4 tok/s`** | **`+52.7%`** | `213.8 tok/s` | **`245.6 tok/s`** | **`+14.9%`** |
| **DFlash-2 — 6-Prompt Suite (`1,536 tok`)** (`v0.3.4`/`v0.4.0` @ B70) | `153.9 tok/s` | **`227.4 tok/s`** | **`+47.8%`** | `243.9 tok/s` | **`284.2 tok/s`** | **`+16.5%`** |
| ↳ 6-Prompt **Peak** (`Code` / `Edit`) (`v0.3.4`/`v0.4.0` @ B70) | `206.7 tok/s` | **`295.4 tok/s`** | **`+42.9%`** | `295.0 tok/s` | **`352.5 tok/s`** | **`+19.5%`** |

- **What shipped in `v0.4.0`:**
  - **DFlash-2 Ultra Drafting (`2.60 → 1.38 ms`):** Level-Zero command-list graph replay for both `propose()` and INT8 `ingest_context()`, fused `q4df_topk16`, 128-GRF pipelined INT8 DPAS kernels (`qwen4_dflash2_decode128`), zero-copy `kv_i8`, and a **Compact INT8 Draft Head + 4,096-Token LRU Context Ring** (`69,632` rows default when target uses INT8 `lm_head`; set `XE_DFLASH_COMPACT_V=0` for full 248K head). Under `--tp 2`, rank 0 allocates `~254 MB` for far-row compact-head lookup.
  - **Native 128-GRF BF16 XMX Dense XeBit4 + Fast GDN + Fused Router:** Branchless BF16 XMX DPAS (`M=1..16`, `XE_QWEN4_XMX_DENSE=1`), bit-exact `2.14×` faster `M=2..16` GDN recurrence + 2D Conv (`XE_GDN_FAST_M8=1`), fused router Top-8 + MoE `group_m8` (`-40` launches/verify), fast Top-64 witness scan (`XE_TOPK_FAST=1`), decode K/V prefetch (`XE_ATTN_PF=1`), and fast PLE BF16 GEMV routing (`XE_PLE_FAST_GEMV=1`). Opt-in uniform 128-GRF BF16 XMX Grouped MoE available via `XE_MOE_BF16_XMX=2`.
  - **Async Single-Sync Pipeline & Exact Adaptive `K`:** Level-Zero queue-ordered `commit_verify + ingest_context + propose` (`XE_ASYNC_COMMIT=1`) overlaps Rank 1 commit with Rank 0 drafting under `--tp 2`. Confidence-calibrated Adaptive `K` (`XE_DFLASH_ADAPTIVE_K=1`, pre-draw `max(q_probs)` + EMA acceptance + online `verify(M)` cost curve) preserves exact target distributions (`chi2/df = 0.928`) while delivering **`+52.7%` Prose** speedup on `1× B70`.
  - **Sampler & Speculative Correctness Guards:** Denormal-temperature guard in `sample_small_logits` (`T <= 1e-39` argmax fallback); CLI `--dflash` fails closed if sampled `--top-k` is outside `1..64` (OpenAI HTTP server transparently falls back to non-speculative decode when clients omit `top_k`).
  - **Verified End-to-End:** All **15/15 kernel modules** pass 0-spill AOT compilation on `bmg_g21` + `bmg_g31` + SPIR-V; `tests/audit_static.py` `6/6`; `tests/test_wave3_cpu.cpp` `33/33`; `tests/test_tool_calling.py` `10/10` on both `1×` and `TP=2 + DFlash-2`; long-context needle retrieval (`OMEGA-4917`) pass at `8K`/`32K`/`64K` (`1×` & `TP=2`) and `128K` (`TP=2`, `5,478 tok/s` prefill, `162.3 tok/s` decode, `v0.4.0` @ `2× B70`); `10/10` cold-start SHA-256 determinism.

### `v0.4.2` Dynamic Hybrid Prefix Caching (`140×` Multi-Turn TTFT), `mlock` Hardening & Update Banner

- **Dynamic Hybrid Prefix Caching (`--prefix-cache-mb N`, `--no-prefix-cache`):** Cross-request prefix caching is now **ON by default** across all `Qwen4-35B-A3B` `serve` modes (`1× B70`, `2× B70 --tp 2`, Serial, MTP, DFlash-2, and `--max-concurrent C`):
  - **Tier 1 (Zero-Copy Live GPU Slot Reuse, 0 bytes extra RAM):** Keeps committed GDN recurrent state (`30 × S_state` + `conv_ring`), PLE conv1d ring, QSA KV + indexer state, MTP KV, and DFlash-2 sliding KV live in-place across consecutive turns (`0 ms` restore).
  - **Tier 2 (Host-RAM LRU Hybrid State Snapshots):** Automatically snapshots complete hybrid states (`--prefix-cache-mb auto` uses `min(4096 MiB, 25% MemAvailable)` when `>= 8 GiB` RAM free, `0` on low-RAM hosts) at prefill boundaries so stripped `<think>` turns, regenerated turns, and multi-conversation switching restore in milliseconds instead of re-prefilling.
  - **OpenAI API Reporting:** Returns standard `usage.prompt_tokens_details.cached_tokens` on both JSON and SSE streaming responses.
  - **Verified Live on Intel Arc Pro B70 (`Qwen4-35B-A3B-XeBit4`, `--prefill-chunk 2048`):**
    - Chunk-aligned Tier-2 restore vs `--no-prefix-cache` cold control: **100% bit-exact identical output** on `1× B70`, `2× B70 TP=2 + DFlash-2`, and `C=4 + MTP-1`.
    - `1× B70` @ `12K` (`12,029` tok): Cold `1,917.7 ms` → **`38.6 ms` (`49.6×`)** Tier-1 live / **`38.8 ms` (`49.4×`)** Tier-2 snapshot.
    - `1× B70` @ `32K` (`31,830` tok): Cold `5,685.1 ms` → **`41.4 ms` (`137.5×`)** Tier-1 live / **`40.5 ms` (`140.5×`)** Tier-2 snapshot.
    - `2× B70 TP=2` + `DFlash-2` @ `32K`: Cold `4,774.6 ms` → **`39.6 ms` (`120.5×`, `393.5 tok/s` decode)** Tier-1 / **`40.3 ms` (`118.4×`, `298.3 tok/s` decode)** Tier-2 (`v0.4.2` @ `2× B70`).
    - `1× B70` Concurrent `--max-concurrent 4 --mtp-k 1`: **`10/10`** official tool-calling suite PASS with prefix caching active.
- **`residency=ram` `RLIMIT_MEMLOCK` Hardening (Issue #6, thanks `@jds1-ai`!):** Opportunistically raises soft `RLIMIT_MEMLOCK` up to hard limit, falls back to 2 MiB-aligned **partial `mlock()`** when `RLIMIT_MEMLOCK < table_size` (leaving 64 MiB headroom for Level-Zero staging), and logs an actionable `[WARNING]` recommending `prlimit --memlock=unlimited:unlimited`, `ulimit -l unlimited`, or systemd `LimitMEMLOCK=infinity` for flat cold-start decode from token 0.
- **Non-Blocking Startup Update Banner (`--no-update-check` / `XE_NO_UPDATE_CHECK=1`):** 24h-cached async GitHub release check in `serve` mode notifies users when a newer `xe-serve` release is available without slowing startup or touching automated CLI benchmarks.

### `v0.4.1` Community Audit Fixes, `--bf16-head`, B60 Receipts & Quantization Fidelity

- **Correctness & Fail-Closed Fixes (Issue #5, thanks `@Danmoreng`!):**
  - **Multi-GPU (`--tp > 1`) `INT4_HAD128_ROW128` PLE folding:** Non-zero TP ranks now probe the 32-byte N-gram header (`Qwen4NgramTable::peek_format()`) so every rank agrees on `fold_had128` without mapping the 10–20 GiB table.
  - **`bias_corr` loader support across Qwen4:** All Qwen4 quantized linear & MoE loaders (single-GPU, sliced, and TP col/row-parallel) now validate and load optional `.bias_corr` tensors (`F32`, rank-0-only on row-parallel all-reduce layers).
  - **Fail-closed per-module validation (Qwen3):** Rejects unsupported per-module `had_block` (require `64|128`) and `bits` (require `3|4`) in `config.json`.
  - **Fail-closed HTTP sampling penalties:** OpenAI `/v1/chat/completions` now returns HTTP `400` when non-default `presence_penalty`, `frequency_penalty`, or `repetition_penalty` are requested instead of silently ignoring them (default `0.0` / `1.0` pass through as `200`).
  - **Exact BF16 Head & Hyper-Connections (`--bf16-head`):** New CLI flag enables exact BF16 `lm_head` + BF16 Hyper-Connections (`XE_BF16_LMH=1 XE_BF16_HC=1`) with no env vars. Measured trade-off on `Qwen4-35B-A3B-XeBit4`: default per-row INT8 `lm_head` adds only **`+0.00013` WT2 KL** (`0.07072 → 0.07084`) and **`-0.00026` Code KL** (`0.13780 → 0.13754`) vs BF16 `lm_head` (`143.4` vs `107.2 tok/s` serial, `v0.4.1` @ `1× B70`); INT8 HC improves WT2 KL from `0.07944 → 0.07072` vs 4-bit HC.
  - **Precision disclosure:** Decode/verify activations are `A16`/`BF16` (`W4A16` / BF16 XMX); large-batch prefill (`M > 8` on Qwen4, `M >= 16` on Qwen3) uses `A8` activation quantization for XMX throughput. On `Qwen3.8`, `--dpas-m1` aligns `M=1` with `M=2..8` digit-split DPAS for greedy M-invariance (`ndiff=0`).
- **Community `Arc Pro B60 (bmg_g21)` Receipts (Issue #3, thanks `@jds1-ai`!):**
  - `1× Arc Pro B60` (`v0.4.1`, Issue #3, `Qwen4-35B-A3B-XeBit3.6m`, `--max-seq 65536`): **`94.75 tok/s`** serial (`--mtp-k 0`, `0.76×` of B70 matching `456/608 = 0.75` bandwidth ratio), **`119.85 tok/s`** (`--mtp-k 2`), `3,922 / 3,312 tok/s` prefill at `4K / 32K`, and **`3/3` 32K 3-needle retrieval** on both `1× B60` and `2× B60 (--tp 2)`.
  - `1× & 2× Arc Pro B60` (`v0.4.1/v0.4.2`, Issue #3, `@jds1-ai` & `@maxious`): **`105.1 / 170.6 tok/s`** (`1× B60`), **`126.3 / 219.8 tok/s`** (`2× B60 TP=2 + DFlash-2`, 32K warm TTFT `10.65 s → 87 ms / 197 ms`), and **`142.3 / 211.1 tok/s`** (`2× B60 XeBit4`, `@maxious`).
- **Community `Arc Pro B65 (bmg_g31, 32 GB)` Receipt (Issue #7, thanks `@timnevits`!):**
  - `1× Arc Pro B65` (`v0.3.4`, `Qwen4-35B-A3B-XeBit3.6m` & `XeBit4`): **`115.3 / 156.2 tok/s`** (serial / MTP-1), **`124.8 → 63.4 tok/s`** across `43K–262K` context sweep with **`15/15` retrieval** and `24.91 GiB` peak VRAM.
  - `1× Arc Pro B65` (`v0.4.2`, 32K hybrid prefix cache, `@timnevits`): **`10,410.7 ms → 61.3 ms`** (**`~170×`** immediate) and **`153.2 ms`** (**`~68×`** revisit), **`15/15` byte-identical** + **`6/6` exact code revisits**.

### `Qwen4-35B-A3B` Quantization Fidelity (`XeBit4` vs `BF16` vs `UD-Q4_K_XL`)

All `XeBit` KL/PPL numbers below were measured true-causally against the exact `BF16` reference (`WT2 PPL = 7.3107`, `Code PPL = 2.1167`). `UD-Q4_K_XL` tensor sizes were read directly from `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL-00001-of-00002.gguf` + `engram-IQ4_NL`):

| Quantization | Decoder + MTP Size / `bpw` | PLE Engram | MoE Experts (`32.2B`) | Dense GDN/QSA/Shared (`1.3B`) | `embed` / `lm_head` / HC | WT2 KL ↓ (`PPL` / `Top-1`) | Code KL ↓ (`PPL` / `Top-1`) |
|---|---:|---:|---|---|---|---|---|
| **`BF16` Reference** | `~70 GiB` (`16.0 bpw`) | `38.15 GiB` (`BF16`) | `BF16` | `BF16` | `BF16` / `BF16` / `BF16` | `0.0000` (`7.311` / `100%`) | `0.0000` (`2.117` / `100%`) |
| **`XeBit4` (Shipped)** | **`20.08 GiB`** (`4.67 bpw`) | **`19.37 GiB` (`INT8`)** *(or `9.54 GiB` LM4)* | `4.26 bpw` Had128 G16 | `4.26 bpw` Had128 G16 | `BF16` / `INT8`† / `INT8`† | **`0.0708`** (`7.306` / `88.7%`) | **`0.1375`** (`2.210` / `91.5%`) |
| **`XeBit4` MoE + `BF16` Dense** *(ablation `R0`)* | `~21.9 GiB` (`~5.1 bpw`) | `19.37 GiB` (`INT8`) | `4.26 bpw` Had128 G16 | **`BF16`** | `BF16` / `BF16` / `BF16` | **`0.0584`** (`7.317` / `90.1%`) | **`0.1075`** (`2.146` / `92.6%`) |
| **`XeBit3.6m`** | `17.49 GiB` (`4.07 bpw`) | `19.37 GiB` (`INT8`) | `3.60 bpw` mixed 4/3b | `4.26 bpw` | `BF16` / `INT8`† / `INT8`† | `0.1225` (`7.397` / `86.7%`) | `0.2036` (`2.308` / `89.9%`) |
| **`XeBit3`** | `16.24 GiB` (`3.78 bpw`) | `19.37 GiB` (`INT8`) | `3.26 bpw` Had128 G16 | `4.26 bpw` | `BF16` / `INT8`† / `INT8`† | `0.1525` (`7.422` / `84.7%`) | `0.2573` (`2.418` / `89.5%`) |
| **Unsloth `UD-Q4_K_XL`** *(header audit)* | `23.01 GiB` (`5.51 bpw`, excl. MTP) | `10.73 GiB` (`IQ4_NL` 4-bit) | `5.45 bpw` (`Q4_K`/`Q5_K`/`Q6_K`) | **`Q8_0`** (8-bit) | `IQ4_NL` (4b) / `Q6_K` / `Q8_0` | — *(external GGUF)* | — *(external GGUF)* |

*† Pass `--bf16-head` to keep `lm_head` and Hyper-Connections in exact `BF16` at runtime.*  
*Higher-precision roadmap: `XeBit4-HiFi` (`INT8` dense GDN/QSA/Shared + `XeBit4` MoE, `~20.8 GiB`, `-22%` Code KL, fits `1× B70` + 128K + DFlash-2), `XeBit6` (`~27.5 GiB`, fits `1× B70` 32 GB), and `XeBit8` (`INT8` VNNI DPAS MoE + dense, `~36.5 GiB` -> `18.8 GiB/GPU` on `2× B70 --tp 2`, near-lossless vs BF16).*

### What Shipped in `v0.3.0` → `v0.3.4` (Wave 4, DFlash-2, Stability Hardening & Native Tool Calling)
- **QSA Prefill Macro Fix + Cross-IGC 0-Spill Gate:** Fixed the `uint am = am` macro self-shadowing bug in `qwen4_qsa_xmx_prefill` / `qwen4_qsa_xmx_prefill_v2` (restoring deterministic prefill and **`3/3` 80K 3-code NIAH** retrieval across Intel compute-runtime `26.05`, `26.18`, and `26.44`) and added `opencl_unroll_hint(1)` so **all 13/13 kernel packs pass 0-spill on both `ocloc 26.05 (IGC 2.28)` and `ocloc 26.44 (IGC 2.43.9)`**.
- **Wave 4 Decode & Prefill Kernels (Bit-Exact Verified):**
  - Folded shared-expert MoE decode (`D1-a`, `-160` launches/step, `KL=0.000000`), producer-fused Had128 (`D1-b`, `-40` launches/step, `KL=0.000000`), high-occupancy `s16`/`s8` `dec_prerot` + branchless `bf16_gemv` (`D3`): pushes `1× B70` `XeBit4` (`v0.3.0`, `T=1.0, top_p=0.95, top_k=20`) from `125.4 → 143.1 tok/s` (`K=0`) / `168.2 → 186.1 tok/s` (`K=1`), and **`2× B70 TP=2` `XeBit4`** (with `D2` fused decode AR, `-78` launches/step, bit-exact) to **`172.9 tok/s` (`K=0`) / `236.8 tok/s` (`K=1`)**!
  - N-slice-fastest MoE tile dispatch (`P1-a`), 1-WG parallel bucket scan (`P1-b`), contiguous `Perm==NULL` `gate_up` (`-2.68 GiB`/chunk scatter/gather), and `TP=2` sequence-parallel Hyper-Connections (`T1`, bit-exact, `6,253 → 6,578 tok/s` @ 16K, `v0.3.0 @ 2× B70`).
- **Community Fixes & Speculative Defaults (`v0.3.4`):** Fixed QSA `idx_raw_k_ring` overwrite on non-4-aligned chunk boundaries (`k_idx_pool_` before `k_idx_qk_prep_`, PR #4), switched Qwen4 MTP to `vLLM qwen4_exp` single `4*H` RMSNorm + unshifted RoPE (`+4.1–5.6 pp` code acceptance, `204–208 tok/s` `1× B70` MTP `K=2`), and enabled full-vocab `lm_head` by default for Qwen4 DFlash-2 (`+10–22.5%` sampled tok/s, opt-out via `XE_DFLASH_SHADOW_HEAD=1`).
- **Native OpenAI Tool Calling (`v0.3.3`):** Full OpenAI `tools`, `tool_choice` (`"auto"`, `"none"`, `"required"`, and forced `{"type":"function","function":{"name":"..."}}`), multi-turn `assistant.tool_calls` + `role: "tool"` (`tool_call_id` reordering), parallel tool calls, schema-typed argument coercion (`integer`, `number`, `boolean`, `array`, `object`, `string`), and both JSON & SSE streaming (`delta.tool_calls` + `finish_reason: "tool_calls"`). Matches Qwen4's official `encoding_qwen4.py` segment-for-segment (209/209 bit-exact tokens, anti-injection span-isolated) and also supports Qwen3/ChatML JSON `<tool_call>` models. Verified `10/10` live across `1× B70`, `2× B70 --tp 2`, `2× B70 --tp 2 + DFlash-2 K=7`, and `6/6` concurrent isolated tool-calling slots (`tests/test_tool_calling.py`).
- **Deep Stability & Production Hardening (`v0.3.2`):** Fixed full-vocab `topk_f32_stage1` coverage (`nwg=64/128` so tokens `>= 98,304` including `</think>` and `<|im_end|>` are always sampled cleanly in normal sampling and `TP=2`), per-slot recorded graph caches (`8` isolated slots for `--max-concurrent`), fail-closed `d_tp_err_` host check + 2-phase TP record-then-submit + bounded prefill CL cache, async `h2d()` lifetime audit gate, OpenAI `max_tokens` default + `ReasoningSplitter`-before-`StopStringFilter` + `reasoning_effort` + decoupled SSE queue + `POLLRDHUP` disconnect abort + `tests/audit_static.py` 6/6 static gates.
- **Standalone Shared PLE Table Repo:** Published [`SergiioB/Qwen4-35B-A3B-PLE-Table`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE-Table) (`ngram_lm4_row128.bin`, `9.54 GiB`) so users switching tiers never re-download the PLE table.

### `v0.3`-Era Roadmap Follow-Up
- **Serving & Memory:** The shared paged KV pool shipped as `--kv-pool-mb` (with `--kv-unified` enabled automatically where supported), alongside dynamic prefix caching, live hybrid state snapshots, compressed `INT8` KV cache for `Qwen4-35B-A3B`, and `TP=2` VRAM-sharded PLE.

## Performance on 1× Intel Arc Pro B70 (32 GB, 230 W)

All `xe-serve v0.2.0` rates below were measured live on **1× Intel Arc Pro B70 (`bmg_g31`, 230 W)** on the same frozen `Code` / `Math` / `Explain` prompts (`512 tok`, `seed=42`, `n=1` per prompt; harness in [`tests/bench_suite.py`](../tests/bench_suite.py)). Incumbent baselines are the **strongest like-for-like 1× B70 records** from the [Intel Arc Pro B60/B70 Inference Cookbook](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook) (`data/benchmarks.v1.json` at commit `a2ff0ea`).

| Model | `(W / A / KV)` | Sampling | Warm Load (NVMe) | `xe-serve v0.2.0` Serial | `xe-serve v0.2.0` Peak (Speculative) | Strongest 1× B70 Incumbent (`cookbook@a2ff0ea`) | Comparison Notes |
|---|---|---|---:|---:|---:|---:|---|
| **Qwen3.8-27B** ([`XeBit3.6m`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3.6m)) | `XeBit3.6m / A16 / BF16` | `T=1.0, p=0.95, k=20`‡ | ~5 s | `31.1 tok/s` (`v0.2.0 @ B70`) | **`152.2 tok/s`** Code (`--no-think`) · **`107.1`** Math ([`+ DFlash-2`](https://huggingface.co/SergiioB/Qwen3.8-27B-DFlash2-XeBit4)) | **`73.4 tok/s`** `vLLM XPU` MTP4 (`GPTQ-G128`, `qwen38-27-draft-int4-p512-g128-c1`, *official-lab*) · `31.5` `vLLM` BF16-KV serial (`qwen38-27b-vllm-hf-int4-g16-v050-k8v4-sampled-32k-20261203` BF16-KV control, *provisional*) | **2.07×** vs MTP4 on Code, **1.46×** on Math; serial matches `vLLM` BF16-KV (`0.99×`) |
| **Qwen3.8-27B** ([`XeBit4`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ)) | `XeBit4 / A16 / BF16` | `T=1.0, p=0.95, k=20`‡ | ~5–9 s | `30.5 tok/s` (`v0.2.0 @ B70`) | **`145.2 tok/s`** Code (`--no-think`) · **`109.6`** Math ([`+ DFlash-2`](https://huggingface.co/SergiioB/Qwen3.8-27B-DFlash2-XeBit4)) | **`73.4 tok/s`** `vLLM XPU` MTP4 (*official-lab*) · `31.5` `vLLM` BF16-KV serial (`qwen38-27b-vllm-hf-int4-g16-v050-k8v4-sampled-32k-20261203` BF16-KV control, *provisional*) | **1.98×** vs MTP4 on Code, **1.49×** on Math; ~10× faster load |
| **Qwen3.8-27B** ([`XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3)) | `XeBit3 / A16 / BF16` | `T=1.0, p=0.95, k=20`‡ | ~4.4 s | `30.5 tok/s` (`v0.2.0 @ B70`) | **`145.6 tok/s`** Code (`--no-think`) · **`109.2`** Math ([`+ DFlash-2`](https://huggingface.co/SergiioB/Qwen3.8-27B-DFlash2-XeBit4)) | **`73.4 tok/s`** `vLLM XPU` MTP4 (*official-lab*) · `31.5` `vLLM` BF16-KV serial (`qwen38-27b-vllm-hf-int4-g16-v050-k8v4-sampled-32k-20261203` BF16-KV control, *provisional*) | **1.98×** vs MTP4 on Code, **1.49×** on Math; smallest 27B footprint |
| **Gemma-4-26B-A4B** (`XeBit4`) | `XeBit4 / A16 / BF16` | `T=1.0, p=0.95, k=64` | **3.6 s** | **`98.1 tok/s`** (`v0.2.0 @ B70`) | **`118.9 tok/s`** Math · **`108.4`** Code (`+ Suffix-4`) | **`88.1 tok/s`** `vLLM XPU` BF16-KV serial (`gemma4-26b-a4b-vllm-hf-int4-g16-v050-k8v4-sampled-32k-20261203` BF16-KV control, *provisional*) | **1.11×** serial, **1.35×** peak Math (`+ Suffix-4`); 3.6 s warm NVMe load |
| **Inkling-2-Mini**† | `NVFP4+MXFP8 / BF16 / BF16` | `T=1.0, p=1.0` *(exact `generation_config.json`)* | ~4 s | `52.2 tok/s` (`v0.2.0 @ B70`) | **`68.5 tok/s`** Code · **`68.3`** Math (`+ DSpark K=5`) | **`80.4 tok/s`** `vLLM XPU` DSpark k=7 (`inkling2-mini-vllm-xpu-cutlass-dspark-106k-20261122`, *validated*) · `54.5` serial (`inkling2-mini-vllm-xpu-pr69186-90k-20261122`, *validated*) · `29.1` `llama.cpp SYCL` `UD-Q4_K_XL` (`inkling2-mini-llamacpp-p0001-0006-decode-cardsampling-20261121`, *provisional*) | **0.85×–0.96×** of `vLLM XPU` native (with zero Python stack & ~4 s warm NVMe load); **2.35×** vs `llama.cpp SYCL` `UD-Q4_K_XL` |
| **Nanbeige4.3-33B** (`XeBit4`) | `XeBit4 / A16 / BF16` | `T=0.6, p=0.95` | **6.3 s** | `26.3 tok/s` (`v0.2.0 @ B70`) | **`29.8 tok/s`** Explain · **`27.7`** Code (`+ Suffix-4`) | **`28.1 tok/s`** `vLLM XPU` BF16-KV serial (`nanbeige43-33b-vllm-hf-int4-g16-v050-k8v4-sampled-16k-20261203` BF16-KV control, *provisional*, ~70 s load) | **0.94×** serial, **1.06×** peak Explain (`+ Suffix-4`); ~11× faster load |

- **† Artifact status:** All XeBit checkpoints (`XeBit4`, `XeBit3.6m`, `XeBit3`) and the `DFlash-2` + `C-INT4` 32K draft `lm_head` bundle ([`SergiioB/Qwen3.8-27B-DFlash2-XeBit4`](https://huggingface.co/SergiioB/Qwen3.8-27B-DFlash2-XeBit4)) are published on Hugging Face (links below). Only the native `Inkling-2-Mini` checkpoint is not redistributed here.
- **‡ Sampling disclosure:** Qwen3.8 Code rows run with `--no-think` and thinking-mode sampling (`T=1.0, top_p=0.95, top_k=20`) with **no presence/repetition penalty** (a historical comparison shape; current CLI and HTTP sampling do implement `min_p`, presence/frequency penalties, and repetition penalty). The `vLLM XPU` MTP4 incumbent (`73.4 tok/s`, `qwen38-27-draft-int4-p512-g128-c1`) ran at `T=0.7, top_p=0.8, presence_penalty=1.5` with `128` output tokens. `Explain` (thinking ON) rates: `63.4 tok/s` (`XeBit4`), `56.7 tok/s` (`XeBit3.6m`), `64.4 tok/s` (`XeBit3`), `103.8 tok/s` (`Gemma-4`), `52.4 tok/s` (`Inkling-2`).
- **Long-context depth (`v0.2.0 @ 1× B70`, `Gemma-4-26B-A4B`, serial, `max_seq=32768`, model-card sampling):** `98.1 tok/s` (0K) → `87.6 tok/s` (8K) → `74.5 tok/s` (28K fill via `--bench-depth 28000`).

### Why use `xe-serve`?

1. **Zero host dispatch overhead:** Every decode (`M=1`) and speculative verify (`M=2..8`) step replays a pre-recorded **Level-Zero command list (Graph Replay)** directly on the GPU — no Python interpreter, no PyTorch dispatcher, no Triton JIT stalls.
2. **0-spill AOT Xe2 kernels (`bmg_g21` & `bmg_g31`):** All 9 kernel modules compile with **0 bytes of register spill** across every dispatched kernel. `M=1` sustains **~560–574 GB/s** on GDDR6 (~94% of raw pin bandwidth); `M=2..8` verify uses **128-GRF fused digit-split XMX DPAS** (`W4A16` / `W3A16`, cutting 64-layer dense verify from `49.1 ms` → `27.6 ms`) plus **BF16 XMX `lm_head`** (`11.6 ms` → `4.4 ms` at `M=8`).
3. **Lossless speculative decoding built in:**
   - **Qwen3.8-27B + DFlash-2 (`K=7`) + C-INT4 32K draft `lm_head`:** 5-layer parallel block drafter runs in `4.2 ms`, verified in `35–40 ms` with **exact Leviathan/Chen rejection sampling** (`ndiff=0` bit-exact under greedy).
   - **Inkling-2-Mini + DSpark (`K=5`):** Built-in 3-layer DFlare + folded INT8 Markov RNN drafter with lossless Leviathan/Chen rejection sampling (`52.2` → `68.5 tok/s`, `v0.2.0 @ 1× B70`, exact `T=1.0, top_p=1.0`).
   - **Gemma-4-26B & Nanbeige4.3-33B + Suffix Drafting (`--suffix-draft 4`):** Zero-VRAM n-gram suffix drafter giving +10–21% speedup on code, math, and structured text.
4. **GPU Top-K sampling:** When `0 < top_k <= 64`, two-stage GPU Top-K copies `<= 512 bytes` instead of `~1 MB` of full-vocab FP32 logits per step (saving `~7.4 ms/step` on 248K–262K vocabularies).

---

## Understanding XeBit Tiers & Picking for Your Intel Arc GPU

**What is XeBit?**
XeBit (`XeBit4`, `XeBit3.6m`, `XeBit3`) is a family of **Hadamard-rotated, group-size-16 (`G16`)** weight formats packed specifically for Intel Xe2 2D block reads and XMX DPAS instructions. Instead of dequantizing weights into a temporary BF16 buffer in VRAM, `xe-serve` unpacks weights directly inside registers via bit-exact SWAR arithmetic and feeds them straight into XMX systolic arrays.

<p align="center">
  <img src="assets/v014-vram-and-context.png" alt="xe-serve v0.14.0 VRAM reductions and 1M single-card context leap" width="100%">
</p>

### Tier Comparison (`Qwen3.8-27B`, 64-layer true-causal evaluation vs BF16)

> **Important VRAM note on `Qwen3.8-27B`:** Qwen3.8-27B has untied BF16 `embed_tokens` + `lm_head` (`4.74 GiB` combined) in addition to the quantized decoder weights, and `xe-serve` enforces a **1.00 GiB driver residency reserve** (`check_vram_budget`) before loading. As a result, all three `Qwen3.8-27B` tiers are recommended for **24–32 GB GPUs (`Arc Pro B60 / B65 / B70`)**; on a **16 GB `Arc Pro B50`**, **`Gemma-4-26B-A4B` (`--kv-dtype int8-shared`, `13.91 GiB` @ 8K)** fits cleanly, while standalone `Qwen3.8-27B-XeBit3` (`14.45 GiB` @ 4K + `1.00 GiB` reserve = `15.45 GiB`) is borderline depending on OS-reported usable VRAM.

| Tier | Bits / Weight | Decoder Weights | Measured Total GPU Alloc (`@4K` / `@32K`) | WT2 KL ↓ | WT2 Top-1 ↑ | Code KL ↓ | Code + DFlash-2 (`1× B70`) | When to Choose |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| [**`XeBit4`**](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ) (Tier 1 · Quality) | `4.26 bpw` | `12.06 GiB` | `17.3` / `19.05 GiB` (`20.52` @ 32K + DF2) | **`0.0164`** | **95.0%** | **`0.0897`** | `145.2 tok/s` (`v0.2.0 @ B70`) | **24–32 GB GPUs (`B60` / `B65` / `B70`)** for near-BF16 fidelity. |
| [**`XeBit3.6m`**](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3.6m) (Tier 2 · Sweet Spot) | `3.60 bpw` | `10.19 GiB` | `15.41` / `17.16 GiB` (`18.64` @ 32K + DF2) | **`0.0436`** *(beats 4-bit GPTQ-G128 `0.0494`)* | **91.5%** | **`0.2370`** *(beats GPTQ-G128 `0.3020`)* | **`152.2 tok/s`** (`v0.2.0 @ B70`) | **24–32 GB GPUs (`B60` / `B65` / `B70`)** — beats 4-bit GPTQ-G128 in quality, fastest 27B speed, saves ~1.9 GiB vs `XeBit4`. |
| [**`XeBit3`**](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3) (Tier 3 · Compact) | `3.26 bpw` | `9.23 GiB` | `14.45` / `16.20 GiB` (`17.67` @ 32K + DF2) | `0.0652` | 89.4% | `0.3245` | `145.6 tok/s` (`v0.2.0 @ B70`) | **24 GB `B60` maximum KV headroom** (`16 GB B50` @ 4K standalone is borderline at `14.45 + 1.00 = 15.45 GiB`). |

*Note: `XeBit3.6m` keeps the highest-sensitivity layers (`L00, L01, L62, L63`, `mlp.down_proj`, `linear_attn.out_proj`) in `XeBit4` (136 modules) and packs the remaining 360 modules in `XeBit3`, keeping every fused projection homogeneous.*

---

## What Models Can `xe-serve` Run? (XeBit vs Non-XeBit)

`xe-serve` is **intentionally strict and fail-closed (`DNR-014`)**. It rejects unknown architectures, missing metadata, or mismatched tensor layouts at load time rather than silently producing corrupted output.

### Supported Today

| Family | `model_type` | Formats Accepted | Checkpoints |
|---|---|---|---|
| **Qwen4-35B-A3B** (GDN + QSA + 256E MoE + PLE + MTP) | `qwen4_moe` | `XeBit4`, `XeBit3.6m`, `XeBit3` (+ `--tp N`, `--max-concurrent C`, `--ngram-residency auto\|nvme`) | [`XeBit4`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4), [`XeBit3.6m`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit3.6m), [`XeBit3`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit3) |
| **Qwen3.5 / Qwen3.8 Hybrid** (GDN + FullAttn) | `qwen3_5`, `qwen3_5_text` | `XeBit4`, `XeBit3.6m`, `XeBit3` (+ optional `DFlash-2`) | [`XeBit4-GPTQ`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ), [`XeBit4-BC`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-BC), [`XeBit3.6m`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3.6m), [`XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3), and [`DFlash-2 + C-INT4`](https://huggingface.co/SergiioB/Qwen3.8-27B-DFlash2-XeBit4) (format & `vLLM` plugin in [`vllm-hf-int4-g16-xpu@v0.8.0`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/releases/tag/v0.8.0)). |
| **Gemma-4-26B-A4B** (MoE, 4B active) | `gemma4` | `XeBit4` (`bf16`, `bf16-shared`, `int8-shared` KV) | Published: [`SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ) |
| **Nanbeige4.3-33B / Llama Dense** | `llama` *(no RoPE scaling, no sliding window, `silu`, no biases)* | `XeBit4` | Published: [`SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ) |
| **Inkling-2-Mini** *(Non-XeBit)* | `inkling2_loop` | **Native `NVFP4` + `MXFP8`** (unmodified official weights + built-in `DSpark`) | Native Inkling-2-Mini checkpoint (author-measured; not redistributed here) |

### What `xe-serve` Does NOT Run (Use Another Engine)

| Format / Workload | Supported in `xe-serve`? | Use Instead |
|---|---|---|
| **GGUF** (`Q4_K_M`, `UD-Q4_K_XL`, `IQ4_XS`, etc.) | **No** (rejected fail-closed at load time) | [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (SYCL / Vulkan) |
| **Unquantized BF16 / FP16 / FP8 / AWQ / EXL2 / GPTQ-G128** | **No** (except Inkling-2-Mini's native `NVFP4/MXFP8`) | [`vLLM XPU`](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook) |
| **Multi-GPU Tensor Parallelism (`TP >= 2`) & Concurrent Batching** | **Yes for `Qwen4-35B-A3B`** (`--tp N`, `--max-concurrent 1..32`); single-GPU for older families | `xe-serve` (`Qwen4-35B-A3B`) or [`vLLM XPU`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu) |
| **Vision / Multimodal image inputs** | **Yes when the checkpoint bundles a supported Qwen4 vision tower** (`--vision` / `--no-vision`); other vision towers are not supported | `vLLM XPU` for unsupported multimodal checkpoints |

> **Summary:** Use `llama.cpp` for community GGUFs. Use `vLLM XPU` for general BF16/FP8/AWQ, multi-GPU TP=2, high-batch serving, or peak Inkling-2-Mini throughput. Use `xe-serve` for a **single-binary, zero-Python, 3.6–9 s warm NVMe load Intel Arc Xe2 engine** with native `XeBit4`/`XeBit3.6m`/`XeBit3` + `DFlash-2` / `Suffix-4` / `DSpark` serving.

---

## Model Launch Recipes

### 1. Qwen3.8-27B (`XeBit4` / `XeBit3.6m` / `XeBit3`) + DFlash-2

```bash
# Download Qwen3.8-27B-XeBit3.6m (or XeBit4 / XeBit3) + DFlash-2 bundle (includes C-INT4 32K lm_head)
hf download SergiioB/Qwen3.8-27B-XeBit3.6m --local-dir ./models/qwen38-xebit3.6m
hf download SergiioB/Qwen3.8-27B-DFlash2-XeBit4 --local-dir ./models/qwen38-dflash2

# Serve with DFlash-2 + C-INT4 32K draft head (v0.2.0 @ 1× B70: 145-152 tok/s Code --no-think, 107-110 tok/s Math)
./build/xe-serve serve \
  --model ./models/qwen38-xebit3.6m \
  --dflash2 ./models/qwen38-dflash2 \
  --dflash2-lmhead ./models/qwen38-dflash2/lm_head_hfg16_int4_k32768.safetensors \
  --port 8000

# Standalone (no drafter — v0.2.0 @ 1× B70: 30.5-31.1 tok/s serial)
./build/xe-serve serve --model ./models/qwen38-xebit3.6m --max-seq 32768 --port 8000
```

*Tip:* Thinking mode (`<think>...</think>`) is ON by default and exposed via `reasoning_content` in OpenAI responses. Pass `--no-think` (CLI) or `"chat_template_kwargs": {"enable_thinking": false}` (HTTP API) for direct-answer mode.

### 2. Gemma-4-26B-A4B (`XeBit4`)

```bash
# 24-32 GB setup (v0.2.0 @ 1× B70: 98.1 tok/s serial, 108.4-118.9 tok/s with Suffix-4)
./build/xe-serve serve --model /path/to/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ --suffix-draft 4 --port 8000

# 16 GB Arc Pro B50 compact KV mode (13.91 GiB @ 8K + 1.00 GiB reserve)
./build/xe-serve serve --model /path/to/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ --kv-dtype int8-shared --max-seq 8192 --suffix-draft 4 --port 8000
```

### 3. Inkling-2-Mini (Native `NVFP4/MXFP8`) + Built-in DSpark

```bash
# Lossless Leviathan/Chen speculative decoding with built-in DSpark (v0.2.0 @ 1× B70, K=5: 68.3-68.5 tok/s @ T=1.0, p=1.0)
./build/xe-serve serve --model /path/to/Inkling-2-Mini --dspark 5 --port 8000
```

### 4. Nanbeige4.3-33B (`XeBit4`)

```bash
./build/xe-serve serve --model /path/to/Nanbeige4.3-33B-HF-INT4-G16-GPTQ --suffix-draft 4 --port 8000
```

---

## Built-in Guards, CLI Reference & Verification

- **Hardware discovery:** `./build/xe-serve --list-devices` prints every detected Level-Zero Intel GPU, PCI ID, IP version, AOT arch (`bmg_g21` / `bmg_g31` / `spirv-jit`), and VRAM.
- **Pre-load VRAM budget check:** Fails closed before partial allocation (`alloc + 1.00 GiB reserve <= VRAM`) with concrete `--max-seq`, `--kv-dtype`, and tier suggestions.
- **Fail-closed format & flag validation:** Rejects `.gguf` (case-insensitive), missing `config.json`, unsupported `model_type`, unknown tensor formats (`DNR-014`), missing `sign_sha256_by_k` coverage, duplicate C-INT4 `id_map` entries, non-multiple-of-16 `N`, conflicting flags (`--dflash2` + `--suffix-draft`, `serve` + CLI prompt flags, `--draft-k` without `--dflash2`, `--prefill-chunk > 128`), and INT32 accumulator overflows (`K <= 131,071` for 4-bit, `K <= 262,143` for 3-bit).
- **Hardened HTTP/SSE server:** Binds `127.0.0.1` by default, zero CORS headers unless `--cors-origin` is explicitly set, bounded JSON depth (128), `max_tokens < 1` returns `400`, chunked transfer overflow guards (`413`), and clean `SIGTERM` shutdown (`rc=0`).

### Verification Evidence (`v0.2.0`)

- **Kernels (`kernels/build_all.sh`):** 9 kernel artifacts compiled for `bmg_g21`, `bmg_g31`, and portable `.spv` — **0 bytes of register spill** across every dispatched kernel.
- **AOT vs SPIR-V parity (`XeBit3`, `n = 248,320` logits):** `max_abs_diff = 0.00000000`, `argmax_match = True`.
- **Greedy speculative exactness:**
  - `Qwen3.8-27B-XeBit4` & `XeBit3` (128 tok): Serial `--dpas-m1 --greedy` vs `--dflash2 --greedy` **identical (`ndiff = 0`)**.
  - `Nanbeige4.3-33B` (64 & 128 tok): Serial `--greedy` vs `--suffix-draft 4 --greedy` **identical (`ndiff = 0`)**.
- **Reproducible harnesses:** [`tests/bench_suite.py`](../tests/bench_suite.py) (standardized Code/Math/Explain benchmark runner) and [`tests/test_http_server.py`](../tests/test_http_server.py) (end-to-end OpenAI HTTP/SSE, UTF-8, state reset, stop-string holdback, crash resistance `413`/`400`/`404`, and `SIGTERM rc=0`).
- **Claim boundary:** All throughput numbers were measured live on **1× Intel Arc Pro B70 (`bmg_g31`, 32 GB, 230 W)**. Arc Pro B50 (`16 GB`, `bmg_g21`) and B60 (`24 GB`, `bmg_g21`) entries reflect 0-spill AOT `bmg_g21` compilation plus measured GPU allocations and the 1.00 GiB reserve guard, not live B50/B60 silicon runs.

---

## Rebuilding Kernels (Optional — Only If Editing `kernels/*.cl`)

Kernel binaries (`.bin` and `.spv`) are gitignored and distributed via GitHub Releases (tarball name, version and SHA-256 are pinned by `KERNEL_PACK_VERSION` / `KERNELS_SHA256` in `install.sh`, which verifies the download) or built locally with Intel `ocloc` + `python3`:

```bash
bash kernels/build_all.sh
```

## License

Apache 2.0 — see [LICENSE](../LICENSE).
