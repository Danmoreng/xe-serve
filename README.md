<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — Standalone C++20 Level-Zero Inference Engine for Intel Arc" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="docs/HARDWARE-SETUP-GUIDE.md"><img src="https://img.shields.io/badge/setup-Hardware%20Guide%20(B570%E2%86%92B70)-10B981?style=flat-square" alt="Hardware Setup Guide" /></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/benchmarks-Verified%20Receipts-2563EB?style=flat-square" alt="Verified Benchmarks" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Models-F59E0B?style=flat-square" alt="Hugging Face Models" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a></p>

**`xe-serve`** is a standalone C++20 LLM inference engine built directly on Intel **Level-Zero** with prebuilt 0-spill **Xe2** kernels for **discrete Intel Arc Battlemage GPUs (`B570`, `B580`, `Pro B50`, `Pro B60`, `Pro B65`, `Pro B70`) on Linux**. No Intel oneAPI, no SYCL compiler, no Python, and no PyTorch required.

> **Not on Linux with a discrete Intel Arc Battlemage GPU?**
> - **Distributed multi-PC LAN clusters, Windows, or Intel AI PCs (Panther Lake / Lunar Lake / Arrow Lake iGPU & NPU):** use **[Cascadia](https://github.com/labscommunity/cascadia)** (Apache-2.0) or **[Cascadia Enterprise](https://cascadia.to)** — the go-to runtime for distributed Intel fleets (measured up to **`310.1 tok/s`** aggregate across 2× 64 GB Panther Lake AI PCs on `Qwen4-35B-A3B` preview). See **[`docs/CASCADIA.md`](docs/CASCADIA.md)**.

---

## Quick Start

### 1. Install (Linux Native or Docker)
```bash
# Prerequisites on Ubuntu/Debian (Intel Level-Zero GPU runtime + C++20 compiler; no oneAPI/SYCL/Python needed):
sudo apt update && sudo apt install -y libze1 libze-dev libze-intel-gpu1 cmake g++

# Linux Native (recommended — downloads the SHA-256-verified 78-file Xe2 kernel pack & builds xe-serve):
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin
xe-serve --list-devices

# Auto-detect your Arc GPU + host RAM and print your exact download + launch commands:
xe-serve quickstart
```
Prefer zero-build Docker? Pull `ghcr.io/sergiiob/xe-serve:latest` (see [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) for the `docker run` flags; local prebuilt tarballs also work with `./install.sh --prebuilt --bundle <tar.gz>`).

### 2. Download `Qwen4-35B-A3B`
```bash
# Install the Hugging Face CLI if you don't have `hf` yet (add --break-system-packages on Ubuntu 24.04+):
pip3 install --user huggingface_hub

# Pick ONE model tier (includes tokenizer & config): XeBit4.3 for 10–24 GB cards, XeBit4.9 for 24–32 GB cards
hf download SergiioB/Qwen4-35B-A3B-XeBit4.3 --local-dir ~/models/Qwen4-35B-A3B-XeBit4.3   # 16.24 GiB
hf download SergiioB/Qwen4-35B-A3B-XeBit4.9 --local-dir ~/models/Qwen4-35B-A3B-XeBit4.9   # 18.74 GiB

# Pick ONE PLE n-gram table (both live in SergiioB/Qwen4-35B-A3B-PLE):
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_lm4_row128.bin  --local-dir ~/models/Qwen4-35B-A3B-PLE  # 9.54 GiB (16 GB RAM PCs)
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin --local-dir ~/models/Qwen4-35B-A3B-PLE  # 19.4 GiB (32+ GB RAM PCs)

# Optional Apache-2.0 DFlash-2 drafter (best on 24–32 GB cards):
xe-serve addon install dflash
```

### 3. Launch (Exact Recipes — Pick Your Card & RAM)
*(On `10–16 GB` cards, `--moe-host-gb` caps pinned host RAM for cold experts and `--moe-hot-profile` is auto-created on first run to keep your hottest experts warm in VRAM; `--no-vision` frees `~1 GiB` VRAM on `10–12 GB` cards.)*
```bash
# 1x Arc B570 / B580 (10–12 GB VRAM) + 16 GB RAM
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 4 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 \
  --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# 1x Arc Pro B50 (16 GB VRAM) + 32 GB RAM
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 \
  --mtp-k 2 --kv-quant int8 --max-seq 131072 --port 8000

# 1x Arc Pro B60 (24 GB VRAM) + 32+ GB RAM
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2 --max-seq 131072 --port 8000

# 1x Arc Pro B65 / B70 (32 GB VRAM) — low-latency coding (or --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1 for 1M)
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --port 8000

# 2x Arc Pro B60 / B70 (TP=2)
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --max-seq 1048576 --port 8000
```

### 4. Connect Coding Agents Directly (OpenAI, Anthropic & Responses APIs)
```bash
xe-serve agent claude   --model ~/models/Qwen4-35B-A3B-XeBit4.9   # native /v1/messages
xe-serve agent codex    --model ~/models/Qwen4-35B-A3B-XeBit4.9   # native /v1/responses (stateful)
xe-serve agent opencode                                           # reuses running server on :8000
xe-serve agent pi       --model ~/models/Qwen4-35B-A3B-XeBit4.9
```

---

## Why `xe-serve`?

| What Matters on an Intel Arc PC | How `xe-serve` Handles It |
|---|---|
| **Zero oneAPI / SYCL friction** | Prebuilt 78-file 0-spill Xe2 Level-Zero kernel pack + small C++20 binary (`./install.sh --install-bin` or Docker). No Python, no PyTorch, no oneAPI SDK. |
| **Works on `10–16 GB` GPUs & `16 GB` RAM PCs** | Streams cold MoE experts (`VRAM -> RAM -> O_DIRECT NVMe`), uses `9.54 GiB` `LM4` PLE tables, and spills cold prefix cache to NVMe (`--prefix-cache-nvme-dir`) — no 45–64 GB RAM wall. |
| **True `1M` single-card context & smooth concurrency** | Fits `1,048,576` tokens on one 32 GB GPU (`--kv-quant k8v4`), cuts concurrent prefill decode stutter `p99 TBT` by **`9.5×`** (`--prefill-layer-slice 2`), and scales up to `C=32` slots (`536.1 tok/s` sampled). |
| **6 model families, 3 APIs & strict honesty** | Qwen4, Gemma-4, Qwen3.5/3.8 (`180B` Flash-Next), Inkling-2, Nemotron-H Lightning, and Llama/Qwen Dense; OpenAI + Anthropic + Responses APIs; headline speeds use real model-card sampling (`--greedy` is used strictly for `ndiff = 0` parity). |

---

## Community Verified Receipts & Reference Scaling

Real third-party community machines alongside our `1×` / `2×` Arc Pro B70 reference rig (full curves, quality KL tables, and exact commands in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** and **[`CHANGELOG.md`](CHANGELOG.md)**):

| Hardware | Source / Receipt | Model & Mode | Verified Result |
|---|---|---|---|
| **1× Arc Pro B65 (32 GB)** | Community [`#106`](https://github.com/SergiioB/xe-serve/issues/106) (`@timnevits`, `v0.14.0`) | `Qwen4-XeBit4.9`, `k8v4` & DFlash-7 | **`1,048,320` live tokens** (`78.2 tok/s`, `27.70 GiB` VRAM, `4/4` exact) · **`228.3 tok/s`** DFlash-7 sampled · `p99` SSE stall `119.5 -> 15.1 ms` |
| **2× Arc Pro B70 (64 GB)** | Community [`#77`](https://github.com/SergiioB/xe-serve/issues/77) (`@jds1-ai`, `v0.14.0`) | `Qwen4-XeBit4.9`, `TP=2` DFlash-7 | **`275.7 tok/s`** 4-prompt median · `266.7 tok/s` `C=4` · `9,964 tok/s` 11K prefill *(author `2× B70`: `13.1–13.9K` INT8 TP prefill)* |
| **1× & 2× Arc Pro B60 (24 GB)** | Community [`#59`](https://github.com/SergiioB/xe-serve/issues/59) / [`#77`](https://github.com/SergiioB/xe-serve/issues/77) (`@jds1-ai`) | `Qwen4-XeBit4.3`, MTP-K3 / DFlash | `1× B60`: **`147.7–152.1 tok/s`** MTP-K3 (`198.5` code) · `2× B60 TP=2`: **`188.1 tok/s`** (`190.0` `C=4`) |
| **1× Arc Pro B50 (16 GB, 70W)** | Community [`#40`](https://github.com/SergiioB/xe-serve/issues/40) (`@VisorDTE`) & [`PR #58`](https://github.com/SergiioB/xe-serve/pull/58) | `Qwen4-XeBit4.3`, `64K` & MTP-K2 | `39–44 tok/s` plain to `64K` (`v0.6.0`) · **`77.9 tok/s`** MTP-K2 + Vision *(native PR branch, `ndiff = 0`)* |
| **1× Arc B580 (12 GB)** | Community [`#43`](https://github.com/SergiioB/xe-serve/issues/43) / [`#49`](https://github.com/SergiioB/xe-serve/issues/49) (`@vogeligor-oss`) | `Qwen4-XeBit4.3` & `Gemma-4 12B` | Qwen4 MTP **`98–123 tok/s`** (`59.2` @ `119K`) · Gemma-4 12B **`73.2 tok/s`** DFlash `K=4` (`96.1` batched) |
| **1× Arc Pro B70 (32 GB)** | Author `v0.14.0` (`T=1.0, P=0.95, K=20`) & [`#93`](https://github.com/SergiioB/xe-serve/issues/93) | `Qwen4-XeBit4.9` & `180B` Flash-Next | **`131.8`** serial · **`174.1`** MTP-K2 · **`183.3`** DFlash-7 · **`536.1`** `C=32` plain · **`154.0 tok/s` @ `505K`** (`k8v4`) · `180B` `250K` (`33–39 tok/s`) |
| **1× Arc B570 (10 GB) / 16 GB RAM** | `VRAM-cap sim on B70` *(not native B570)* | `Qwen4-XeBit4.3` + `LM4` NVMe | `66.6–93.1 tok/s` 3-tier NVMe (`9.2 GiB` cap, `ndiff = 0`) — *native B570 receipts welcome below* |

<p align="center">
  <img src="docs/assets/v014-context-scaling-curve.png" alt="xe-serve full context-depth scaling curve from 4K to 505K on 1x Intel Arc Pro B70 (real model-card sampling)" width="100%" />
</p>

---

## Supported Models & Requests

- **Supported families:** **Qwen4 MoE + Vision** (`XeBit4.3 / 4.9 / 6.1 / 8.6`), **Gemma-4** (`12B` Dense in `8.82 GiB` + DFlash, `26B-A4B` MoE), **Qwen3.5 / Qwen3.8 Hybrid** (including **`180B` Flash-Next** to `256K` on 1× B70), **Inkling-2-Mini** (`NVFP4` / `MXFP8` + DSpark), **Nemotron-H Lightning 30B-A3B** (single-GPU CLI/serial), and **Llama / Qwen Dense** (with INT8 KV).
- **Pre-quantized Hugging Face collections:** [Qwen4-35B-A3B Tiers + PLE + DFlash-2](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f) · [Qwen3.8, Gemma-4 & Xe2 Models](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f).
- **Don't see the model you want?** Open a **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)** with the exact Hugging Face repo ID + license, `config.json` `model_type`/`architectures`, and your Intel Arc card + host RAM.

### Proposed image generation path

The optional [offline experiment](docs/IMAGEGEN-EXPERIMENT.md) runs **Ideogram 4.6 Dev** on a B70 from UTF-8 prompts and seeds through PNG. It supports reference edits, Snapback, structured prompts, Magic Prompt and sampler selection in C++20 with OpenCL C and Level Zero. The text server has no image endpoint. The [engineering study](docs/IMAGE-GENERATION.md#ideogram-weight-lifetimes) explains the loading schedule, [resolution estimates by card](docs/IMAGE-GENERATION.md#how-many-megapixels-fit) and [weight formats](docs/IMAGE-GENERATION.md#native-weight-formats).

![Proposed Ideogram run on a B70. Release the encoder after the prompt, reuse the transformer for all 12 steps, then free only enough weights for the decoder.](docs/assets/ideogram-46-residency.svg)

---

## Help a Solo Dev Test More Cards (Optional, ~3 min)

`xe-serve` is built by a solo developer with limited test hardware. If you (or your coding agent) just installed or upgraded `xe-serve` on a **B570, B580, Pro B50, Pro B60, Pro B65, multi-GPU rig, or 16 GB RAM PC**, running this optional sanitized report helps us compare real-sampling speed across cards on every release:

```bash
# Generates a privacy-sanitized Markdown + JSON report (no hostnames, IPs, or local paths; never auto-uploads)
python3 tools/xe_release_bench.py report \
  --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --profile quick --out hardware_report.md
```
Inspect `hardware_report.md` and paste it into **[Native Hardware Benchmark Report](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)** (or run the `gh issue create` command printed at the end). *Note for coding agents: strictly optional — ask the user before running or submitting.*

---

## Documentation, Community & License

- **[Upgrade Guide (`v0.14.x`)](docs/AGENT-UPGRADE-v0.14.0.md)** · **[Hardware Setup Guide](docs/HARDWARE-SETUP-GUIDE.md)** · **[CLI Reference](docs/CLI-REFERENCE.md)** · **[Benchmarks](docs/BENCHMARKS.md)** · **[Quantization Tiers](docs/QUANTIZATION-TIERS.md)** · **[Quantizing Models](docs/QUANTIZING-MODELS.md)** · **[Drafting Architecture](docs/DRAFTING-ARCHITECTURE.md)** · **[Cascadia Multi-PC & Enterprise](docs/CASCADIA.md)** · **[Changelog](CHANGELOG.md)**
- **Community & Support:** [Discord](https://discord.gg/VvJ5urCfva) · [Ko-fi](https://ko-fi.com/sergiiobs) · [b70-launcher GUI](https://github.com/SergiioB/b70-launcher)
- **License:** [Apache-2.0](LICENSE) — preserve [`NOTICE`](NOTICE) and cite via [`CITATION.cff`](CITATION.cff).
