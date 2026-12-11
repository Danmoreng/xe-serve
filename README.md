<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — Standalone C++20 Level-Zero Inference Engine for Intel Arc" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Full%20History-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="docs/HARDWARE-SETUP-GUIDE.md"><img src="https://img.shields.io/badge/setup-Hardware%20Guide%20(B570%E2%86%92B70)-10B981?style=flat-square" alt="Hardware Setup Guide" /></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/benchmarks-Verified%20Receipts-2563EB?style=flat-square" alt="Verified Benchmarks" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Models-F59E0B?style=flat-square" alt="Hugging Face Collections" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

**`xe-serve`** is a standalone C++20 inference engine built directly on Intel **Level-Zero** with custom 0-spill **Xe2 (Battlemage)** kernels for **Intel Arc B570, B580, and Arc Pro B50, B60, B65, and B70** GPUs. No Python runtime, no PyTorch, no oneAPI/SYCL toolchain, no Docker required.

> **Release notes & upgrade guides:** See **[`CHANGELOG.md`](CHANGELOG.md)** for full release history and **[`docs/AGENT-UPGRADE-v0.14.0.md`](docs/AGENT-UPGRADE-v0.14.0.md)** for upgrade steps.

---

## Why `xe-serve`?

| What Matters on an Intel Arc PC | How `xe-serve` Delivers It |
|---|---|
| **Zero toolchain friction** | Single native C++20 binary + prebuilt 28 MB SHA-256-verified 0-spill Level-Zero kernel pack (`./install.sh --install-bin` or `--prebuilt`). |
| **Runs on real desktop PCs (`10–32 GB` VRAM, `16 GB` RAM)** | 3-tier `VRAM -> RAM -> O_DIRECT NVMe` MoE streaming, `LM4` (`9.54 GiB`) NVMe PLE, and opt-in Tier-3 NVMe prefix spillover (`0` extra RAM). |
| **True long-context scaling (`4K -> 1M`)** | Single-card **`1,048,576` (`1M`)** Qwen4 allocation fit on `1× B70` (`--kv-quant k8v4`) and **`256K`** live on `180B` Flash-Next (`100%` needle recall). |
| **Smooth multi-user & speculative serving** | Exact `ndiff = 0` greedy parity across MTP, DFlash-2, DSpark, and `C=1..32` batching; `--prefill-layer-slice 2` cuts concurrent prefill `p99 TBT` stall **`9.5×`** (`117.0 -> 12.3 ms`). |
| **5 model families & 3 drop-in APIs** | Native **Qwen4**, **Gemma-4**, **Qwen3.5/3.8**, **Inkling-2**, and **Llama/Qwen Dense** engines serving **OpenAI**, **Anthropic**, and **Stateful Responses** (`/v1/responses`), plus `xe-serve agent <harness>`. |

---

## Verified Performance (`1× Arc Pro B70`, Real Model-Card Sampling)

All speeds below use real model-card sampling (`T=1.0, top_p=0.95, top_k=20`, never greedy `--greedy`). Full tables, KV/weight quality trade-offs, and community receipts live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

<p align="center">
  <img src="docs/assets/v014-release-overview.png" alt="xe-serve verified real-sampled throughput and context highlights on Intel Arc Pro B70" width="100%" />
</p>

| Workload (`Qwen4-35B-A3B-XeBit4.9`, `1× Arc Pro B70`) | Measured Speed (Real Sampling) | Notes |
|---|---:|---|
| **Serial Decode (`4K -> 256K`)** | **`121.5 -> 113.8 tok/s`** (`131.8` @ short ctx) | M3 XMX decode default ON |
| **Speculative Decode (`MTP-K2` / `DFlash-2 K=7`)** | **`174.1` / `183.3 tok/s`** (`154.0` @ `505K`) | `ndiff = 0` verified on greedy parity |
| **Prefill (`4K -> 256K`, INT8 KV)** | **`11,665 -> 7,353 tok/s`** (`5,008` @ `505K` `k8v4`) | Native XMX prefill |
| **Concurrent Throughput (`C=16` / `C=32` plain · `C=16` DFlash)** | **`515.2` / `536.1 tok/s`** · **`329.7 tok/s`** | Bit-exact multi-slot XMX |
| **Concurrent Prefill Decode Stall (`8K` prompt, `p99 TBT`)** | **`12.3 ms`** (`--prefill-layer-slice 2`) | Down from `117.0 ms` (**`9.54×`** lower) |
| **`180B` Qwen3.8-Flash-Next (`1× B70`, `256K` ctx)** | **`3,008–3,690` prefill · `33–39 tok/s` decode** | `128K` & `250K` needle recall PASS |

<p align="center">
  <img src="docs/assets/v014-context-scaling-curve.png" alt="Full context-depth scaling curve from 4K to 505K on 1x Intel Arc Pro B70" width="100%" />
</p>

---

## Pick Your Card

Run `xe-serve quickstart` to auto-detect your GPU + RAM and print a tailored launch command. Full card-by-card recipes, VRAM/RAM breakdowns, and honest provenance notes live in **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)** and **[`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)**.

| Your Rig | Best Default Pick | Context & Provenance |
|---|---|---|
| **1× Arc B570** (`10 GB`) | `Gemma-4 12B` (`8.82 GiB` resident) or `Qwen4-XeBit4.3` (`--moe-cache-slots auto`) | `32K` fit-verified *(VRAM-cap sim on B70 — needs native B570 receipt)* |
| **1× Arc B580** (`12 GB`) | `Qwen4-XeBit4.3` + `1207` MTP `K=2` (`--kv-quant int8`) or `Gemma-4 12B` + DFlash | Native receipts up to `128K` INT8 KV ([`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)) |
| **1× Arc Pro B50** (`16 GB`) | `Qwen4-XeBit4.3` (`--moe-cache-slots auto --moe-host-gb 14 --mtp-k 2`) | Native receipts up to `64K` BF16 KV (`128K` w/ INT8 KV) |
| **1× Arc Pro B60** (`24 GB`) | `Qwen4-XeBit4.3` or `XeBit4.9` *(100% resident)* + `--mtp-k 3` / `--dflash` | `128K–224K` fit; native receipts in [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) |
| **1× Arc Pro B65 / B70** (`32 GB`) | `Qwen4-XeBit4.9` *(default)*, `XeBit6.1` Ultra, or `180B` Flash-Next | Up to **`1M`** (`1,048,576`) single-card fit (`--kv-quant k8v4`); `256K` live on `180B` |
| **2× Arc Pro B50 / B60 / B70** | `--tp 2 --tp-collective-dtype int8` (`XeBit4.9` / `XeBit6.1` / `XeBit8.6`) | `2× B70` `13.1–13.9K tok/s` prefill; `1M + Vision` fit on `2× B70` |
| **16 GB Host RAM PC** | `Qwen4-XeBit4.3` + `LM4` (`9.54 GiB`) NVMe PLE + `--moe-host-gb 4` + `--prefix-cache-nvme-dir` | Zero-bounce 3-tier `VRAM -> RAM -> O_DIRECT NVMe` *(VRAM-cap sim on B70)* |

---

## Install & Quick Start

### 1. Install (Linux Native — Requires Intel Level-Zero GPU Drivers, `cmake`, `g++`)
```bash
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin     # fetches verified kernel pack, builds & installs ~/.local/bin/xe-serve
xe-serve quickstart            # auto-detects your Battlemage GPU + RAM & prints your exact launch command
```

<details>
<summary>Docker (GHCR prebuilt image) & Windows/WSL2 notes</summary>

```bash
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:latest \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table /models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --prefill-layer-slice 2 --host 0.0.0.0 --port 8000
```

Native Windows is not yet supported; WSL2 is experimental. Native Linux is the verified target.
</details>

### 2. Download a Model & Launch
```bash
# Download a tier (XeBit4.9 for 24–32 GB cards, XeBit4.3 for 10–16 GB cards) + shared PLE table:
hf download SergiioB/Qwen4-35B-A3B-XeBit4.9 --local-dir ~/models/Qwen4-35B-A3B-XeBit4.9
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin --local-dir ~/models/Qwen4-35B-A3B-PLE
xe-serve addon install dflash   # optional Apache-2.0 DFlash-2 drafter

# Serve (OpenAI /v1/chat/completions, Anthropic /v1/messages, Responses /v1/responses):
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --kv-quant int8 --prefill-layer-slice 2 --max-concurrent 4 --port 8000
```

### 3. Connect Coding Agents or Benchmark Your Hardware
```bash
xe-serve agent pi      --model ~/models/Qwen4-35B-A3B-XeBit4.9   # also: droid, claude, codex, opencode
python3 tools/xe_release_bench.py run --model ~/models/Qwen4-35B-A3B-XeBit4.9 --profile standard --out bench.json
```

---

## Documentation & Community

- **[`CHANGELOG.md`](CHANGELOG.md)** — Full version history, per-release deltas, and contributor credits.
- **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)** — Ready-to-run recipes for every Battlemage card (`B570 -> 2× B70` & `16 GB RAM`).
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Full context curves, concurrency tables, quality/KL trade-offs, and receipts.
- **[`docs/CLI-REFERENCE.md`](docs/CLI-REFERENCE.md)** — Complete CLI flags, environment variables, and Stateful Responses limits.
- **[`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)** & **[`docs/QUANTIZING-MODELS.md`](docs/QUANTIZING-MODELS.md)** — XeBit tier ladder and quantization tools.
- **[`docs/DRAFTING-ARCHITECTURE.md`](docs/DRAFTING-ARCHITECTURE.md)** — Speculative decoding (`DFlash-2`, `DSpine`, `XeDraft`) and Xe2 design notes.
- **[`docs/CASCADIA.md`](docs/CASCADIA.md)** — Cross-machine LAN / non-Battlemage routing via open-source Cascadia.
- **Models on Hugging Face:** [Qwen4-35B-A3B](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f) · [Qwen3.8-27B & Gemma-4](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f) · [vLLM-XPU / OpenVINO](https://huggingface.co/collections/SergiioB/vllm-xpu-and-openvino-intel-arc-pro-models-6b13db5f63edf4f3aaaaa725)
- **[Discord Community](https://discord.gg/VvJ5urCfva)** & **[Submit a Native Card Benchmark](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)**

---

## License

Licensed under **[Apache-2.0](LICENSE)**. Keep [`NOTICE`](NOTICE) and SPDX headers on derivatives, and cite [`CITATION.cff`](CITATION.cff) in benchmarks or papers.
