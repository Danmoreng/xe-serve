<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve: Standalone C++20 Level-Zero Inference Engine for Intel Arc" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="docs/AGENT-UPGRADE-v0.20.0.md"><img src="https://img.shields.io/badge/upgrade-v0.20.0%20Guide-6366F1?style=flat-square" alt="v0.20.0 Upgrade Guide" /></a>
  <a href="docs/HARDWARE-SETUP-GUIDE.md"><img src="https://img.shields.io/badge/setup-Hardware%20Guide-10B981?style=flat-square" alt="Hardware Setup Guide" /></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/benchmarks-Verified%20Receipts-2563EB?style=flat-square" alt="Verified Benchmarks" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Models-F59E0B?style=flat-square" alt="Hugging Face Models" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="https://discord.gg/VvJ5urCfva">Join the Discord community</a></p>

`xe-serve` is a standalone C++20 LLM inference engine built directly on Intel Level-Zero with prebuilt, 0-spill Xe2 kernels for discrete Intel Arc Battlemage GPUs (`B570`, `B580`, `Pro B50`, `Pro B60`, `Pro B65`, `Pro B65 Super`, `Pro B70`) on Linux.

- **No oneAPI, SYCL, Python, or PyTorch:** builds with `g++` + `libze1` and a SHA-256-verified AOT kernel pack (`bmg_g21`, `bmg_g31`, SPIR-V), or installs via prebuilt tarball or Docker.
- **Open weights & flagship `KroQ`:** natively executes **`KroQ`** (*Kronecker-Fisher Quantization*, Apache-2.0, `KRQ1`/`KRZ1` + legacy `XEV4`/`XEZ4` compat; see [`docs/KROQ-GUIDE.md`](docs/KROQ-GUIDE.md)) across all 12 engines, alongside zero-conversion public **EXL3 (`mul1`)**, INT4 QAT, FP8, MXFP4, and XeBit tiers. Inspect compatible Hugging Face repos before downloading via [`skills/xe-serve-quant-finder/SKILL.md`](skills/xe-serve-quant-finder/SKILL.md) (`tools/xe_check_hf_quant.py`).
- **Every Battlemage card (`10–32 GB` VRAM) and `16 GB` RAM PCs:** streams cold MoE experts (`VRAM -> RAM -> O_DIRECT NVMe`), supports `9.54 GiB` `LM4` PLE tables, fits `1M` single-card context (`k8v4` / `int4`), and scales across GPUs (`--tp 2`, `--pp auto`, `--ep 2`).
- **Quality-first serving:** exposes OpenAI Chat, Anthropic Messages (`/v1/messages`), and OpenAI Responses (`/v1/responses`) APIs with lossless speculative decoding (`ndiff = 0`) and real model-card sampling benchmarks (`T > 0`).

## What Sets `xe-serve` Apart

| Dimension | Typical GPU / Local Serving Stacks | `xe-serve` |
|---|---|---|
| **Weights & Quants** | Proprietary offline bakes, engine-locked repacks, or multi-100 GB prep pipelines | **Open Apache-2.0 [`KroQ`](docs/KROQ-GUIDE.md) (`KRQ1`/`KRZ1`) + zero-conversion public Hugging Face weights** — **EXL3 (`mul1`)**, MXFP4, FP8, INT4 QAT, and BF16 |
| **Toolchain & Kernels** | Multi-GB oneAPI / SYCL / PyTorch runtimes, JIT stalls, or unverified register spills | **Pure C++20 + Level-Zero** with a SHA-256-verified **`0 B`-spill AOT pack** (`bmg_g21`, `bmg_g31`, zero-FP64 SPIR-V) |
| **Speculative Decoding** | Approximate drafting or greedy-only speedups that can drift from the base model | **Bit-exact lossless drafting (`ndiff = 0`, `drafts > 0` verified)** across MTP, DFlash-2, Glimpse, and SoloSpec |
| **Benchmarks & Quality** | Deterministic `T=0` speed headlines, short-prompt cherries, or unmeasured quant drift | **Real model-card sampling (`T > 0`, `n=3` medians)** across `4K -> 256K+` (never greedy speed headlines), multi-domain **KL vs BF16**, **NIAH recall**, and 200+ CI/sanitizer suites |
| **Hardware & Context** | VRAM-only limits (`32 GB`-only assumptions or `128K` context caps) | **Full `10–32 GB` Arc + `16 GB` RAM coverage** via 3-tier `VRAM -> RAM -> NVMe` MoE, zero-copy paged KV, `1M` single-card context, and `--tp 2` / `--pp auto` |

> **When to use Cascadia instead:** if you run Windows, multi-PC LAN clusters, or Intel AI PCs (Panther Lake, Lunar Lake, or Arrow Lake iGPU/NPU), use **[Cascadia](https://github.com/labscommunity/cascadia)** (Apache-2.0) or **[Cascadia Enterprise](https://cascadia.to)**. See [`docs/CASCADIA.md`](docs/CASCADIA.md).

---

## Quick Start

### 1. Install (Linux Native or Docker)
```bash
# Ubuntu/Debian prerequisites (Level-Zero GPU runtime + C++20 compiler)
sudo apt update && sudo apt install -y libze1 libze-dev libze-intel-gpu1 cmake g++

# Build from source with the SHA-256-verified Xe2 kernel pack
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin

# Everyday commands
xe-serve quickstart                 # detect your Arc GPU + RAM and print download + launch flags
xe-serve serve --model ~/models/... # zero-flag auto-profiled server + built-in chat UI at /ui
xe-serve launcher --open            # local Web UI on http://127.0.0.1:8080
xe-serve run --model ~/models/...   # auto-profile launch (explicit flags override)
xe-serve update                     # upgrade from source (add --prebuilt for zero-build install)
```
Docker images are published at `ghcr.io/sergiiob/xe-serve:stable` (`:edge` for pre-releases). See [`docs/UPGRADING.md`](docs/UPGRADING.md) for upgrade details.

### 2. Download and Run `Qwen4-35B-A3B`
```bash
pip3 install --user huggingface_hub  # add --break-system-packages on Ubuntu 24.04+

# Pick ONE EXL3 quant (zero conversion; --exclude skips the duplicate 19.37 GiB ngram shard)
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17  # 17.19 GiB (16-32 GB VRAM)
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.65  # 15.33 GiB (10-16 GB VRAM)

# Pick ONE PLE table + optional 1207 MTP sidecar (0 extra VRAM)
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_lm4_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE   # 9.54 GiB (16 GB RAM)
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE  # 19.37 GiB (32+ GB RAM)

# Launch with auto-detected flags for your GPU and RAM
xe-serve run --model ~/models/Qwen4-35B-A3B-exl3-4.17 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin --port 8000
```
For card-specific recipes (`B570` to `2x B70`, `16 GB` RAM, DFlash-2, `1M` context, and DeepSeek-V4.1-Flash), see [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md).

### 3. Connect Coding Agents
```bash
xe-serve agent claude   --model ~/models/Qwen4-35B-A3B-exl3-4.17   # native /v1/messages
xe-serve agent codex    --model ~/models/Qwen4-35B-A3B-exl3-4.17   # native /v1/responses
xe-serve agent opencode                                            # reuses server on :8000
xe-serve agent pi       --model ~/models/Qwen4-35B-A3B-exl3-4.17
```

---

## Verified Performance (Real Sampling, `T > 0`)

All figures below use real model-card sampling (`T > 0`, thinking on); speculative paths are verified bit-exact (`ndiff = 0`) under greedy controls per [`docs/RELEASE-CONDITIONS.md`](docs/RELEASE-CONDITIONS.md). We never publish greedy (`temp=0`) decode speeds as headlines. Browse live community results across Arc rigs on **[xecores.com/results](https://xecores.com/results)**, or check full tables and `4K` to `256K+` context curves in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`CHANGELOG.md`](CHANGELOG.md).

| Hardware | Provenance | Model & Quant | Real-Sampling Result |
|---|---|---|---|
| **1x Arc B570 (10 GB)** | `VRAM-cap sim on B70` (`9.2 GiB`, not native) | `Qwen4-35B-A3B` EXL3 `3.17` / `XeBit4.3` | `94.2` serial / `123.7` MTP-K2 (`EXL3 3.17` sim); `66.6–93.1 tok/s` 3-tier NVMe (`XeBit4.3`, `ndiff = 0`) |
| **1x Arc B580 (12 GB)** | Native ([`#151`](https://github.com/SergiioB/xe-serve/issues/151), [`#148`](https://github.com/SergiioB/xe-serve/issues/148)) | `Qwen4-35B-A3B` EXL3 `3.65` / `XeBit4.3` | `83.0` serial, `108–120` MTP-K2/K3 + Vision (`EXL3 3.65`); `85.2` / `114.2` MTP-K2 (`XeBit4.3`) |
| **1x Arc Pro B50 (16 GB)** | Native ([`#187`](https://github.com/SergiioB/xe-serve/issues/187), [`#175`](https://github.com/SergiioB/xe-serve/issues/175)) | `Qwen4-35B-A3B` EXL3 `3.65` / `4.17` | `81.2` MTP-K2 / `101.0` DFlash-K7 warm decode, `62.3 tok/s @ 512K` live (`EXL3 3.65` + `LM4`); `47.6` / `61.7` (`4.17`, Gen3 x8) |
| **1x Arc Pro B60 (24 GB)** | Native ([`#181`](https://github.com/SergiioB/xe-serve/issues/181), [`#133`](https://github.com/SergiioB/xe-serve/issues/133)) | `Qwen4-35B-A3B` EXL3 `4.17` | `97.9` serial, `142.6` MTP-K2, `287.0` at `C=8`, `p99 TBT` `137.5 -> 16.8 ms` (`--prefill-layer-slice 2`) |
| **1x Arc Pro B65 / B70 (32 GB)** | Native (`v0.15.0`, [`#106`](https://github.com/SergiioB/xe-serve/issues/106), [`#165`](https://github.com/SergiioB/xe-serve/issues/165)) | `Qwen4-35B-A3B` EXL3 `4.17` / `XeBit4.9` | `125.1` serial, `219.4` MTP-K2, `298.2` DFlash-7, `562.9` at `C=16`; `1,048,320` (`1M`) live `k8v4` on B65 (`78.2 tok/s`) |
| **2x Arc B580 / B60 / B70** | Native ([`#164`](https://github.com/SergiioB/xe-serve/issues/164), [`#132`](https://github.com/SergiioB/xe-serve/issues/132), `v0.16.1`) | `Qwen4` / `NemoChonk 95B` (`--tp 2`), `DeepSeek 748B` (`--pp auto` / `--ep 2`) | `2x B580` `183.0` MTP-K3; `2x B60` `217.0 @ 256K`; `2x B70` `374.9` Glimpse v1, `NemoChonk 95B` `163–172` MTP-K3, `DeepSeek 748B` `21.1` |

### Quantization, Bandwidth Roofline & Power (`1×` / `2× B70`)

Autoregressive decode (`M = 1..8`) on Intel Arc Battlemage is **memory-bandwidth bound** (`~4 FLOP/byte` vs `~311 FLOP/byte` FP16 XMX ridge). `xe-serve` streams compressed `2–4 bit` payloads across GDDR6 once and unpacks in registers (`0 B` spill) inside memory latency, supporting **7 native formats** (**`KroQ`**, `EXL3 mul1`, `MXFP4`, `INT4 QAT`, `XeBit4`, `FP8`, `BF16`):

- **Flagship `KroQ` (`KRQ1`/`KRZ1`, Apache-2.0):** wired across all 12 engines (`0 B` Xe2 spill; `225.9 GB/s` M=1 & `61.92 TOPS` IMMA on live NVIDIA L4), cutting `LFM3-1.7B` `sealed6` KL **`-13.2%` at `4.0 bpw`** (`23.22` vs `26.75 mnat`) and **`-14.26%` at `3.0 bpw`** (`85.57` vs `99.80 mnat`, 6/6 domains) via 2-sided Kronecker-Fisher + `1/8 bpw` Bresenham + `Zipf-MCKP` + `0x3600` zero-SLM. Guide: **[`docs/KROQ-GUIDE.md`](docs/KROQ-GUIDE.md)**.
- **4-bit EXL3 near physical GDDR6 ceiling:** On `1× B70` (`608 GB/s` pin / `~590 GB/s` STREAM), dense `Muse-30B EXL3 4.00 bpw` reaches **`36.05 tok/s` = `490.5 GB/s` end-to-end (`80.7%` of pin)** with zero speculative decoding (`558–574 GB/s` = `92–94%` kernel MBU).
- **Fewer GDDR6 bytes save electricity (measured via Linux `xe` `hwmon`):** On `NemoChonk-Nano-95B` (`2× B70 --tp 2`, `mtp_k=3`, `T=0.7`), `EXL3 3.12 bpw` runs **`+13.6%` faster** (`132.4` vs `116.6 tok/s`), **`57 W` cooler** (`380.9` vs `437.8 W`), and uses **`23.5%` fewer Joules/token** (`2.93` vs `3.83 J/tok`) than native `MXFP4`. Lossless `DFlash-2` on `Muse-30B` (`2× B70`) cuts energy **`50%` (`8.26 -> 4.17 J/tok`)** at flat board power (`458 W`).

Full tables, roofline proofs, and reproducible `hwmon` scripts: **[`docs/QUANTIZATION-ROOFLINE.md`](docs/QUANTIZATION-ROOFLINE.md)** · **[`docs/KROQ-GUIDE.md`](docs/KROQ-GUIDE.md)**.

---

## Supported Models

`xe-serve` supports **12** model engines (all `KroQ`-capable): **Qwen4-35B-A3B** (text, vision, `--loop`, `--lora`, KroQ / EXL3 / XeBit), **Meta Muse Glimmer 1.5** (`30B` INT4 QAT / KroQ / EXL3, 50L vision, `DFlash-2`, `1M` Q4 KV), **Mistral 5 / NemoChonk** (`Nano 95B` & `Flash 422B` MXFP4 / KroQ / EXL3, Depth-3 MTP, Pixtral vision), **DeepSeek-V4.1-Flash** (`748B`/`763B` KroQ / EXL3 / FP8 / MXFP4, DSpark), **GLM-5.3-Flash** (`318B` KroQ / EXL3, Layer-45 MTP), **Tencent Hy4.1-flash**, **Gemma-4** (`E2B`–`31B`), **Qwen3.8 / 3.5** (`27B` & `180B`), **NemotronH / Cascade-3** (`30B-A3B`, XML tools), **LiquidAI LFM3** (`1.7B` KroQ / BF16 + `DFlash-2`), **Llama-3.1 / 3.3**, and **Inkling-2**.

- Guides & collections: [KroQ Guide](docs/KROQ-GUIDE.md) · [Qwen4-35B-A3B Tiers + PLE + DFlash-2](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f) · [Qwen3.8, Gemma-4 & Xe2 Models](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f) · [EXL3 Conversion Guide](docs/EXL3-CONVERSION-GUIDE.md).
- Missing a model? Open a [Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml).

---

## Where to Start (Humans & Coding Agents)

| If you want to... | Read this |
|---|---|
| Orient in the repo, build rules, and engineering invariants | [`AGENTS.md`](AGENTS.md) · [`docs/INDEX.md`](docs/INDEX.md) |
| Pick a `KroQ` / EXL3 / XeBit tier or convert BF16 → `KroQ` | [`docs/KROQ-GUIDE.md`](docs/KROQ-GUIDE.md) · [`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md) |
| Pick the right model, quant, and launch flags for an Arc rig | [`skills/xe-serve-rig-advisor/SKILL.md`](skills/xe-serve-rig-advisor/SKILL.md) |
| Follow card-by-card setup guides (B570 to 2x B70, 16 GB RAM, DeepSeek) | [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) |
| Run on a Lunar Lake / Panther Lake Linux laptop iGPU (UMA) | [`docs/LAPTOP-IGPU-GUIDE.md`](docs/LAPTOP-IGPU-GUIDE.md) |
| Talk to MiniCPM-o 5.5 with a microphone, camera and optional browser Linux | [MiniCPM Live](examples/minicpm-live/README.md) |
| Look up every CLI flag, environment variable, and HTTP endpoint | [`docs/CLI-REFERENCE.md`](docs/CLI-REFERENCE.md) |
| Check full benchmark tables, roofline/power receipts, and quality gates | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`docs/QUANTIZATION-ROOFLINE.md`](docs/QUANTIZATION-ROOFLINE.md) · [`docs/RELEASE-CONDITIONS.md`](docs/RELEASE-CONDITIONS.md) |
| Map `src/` engines, kernels, and subsystem ownership | [`skills/xe-serve-architecture/SKILL.md`](skills/xe-serve-architecture/SKILL.md) |
| Check model-specific playbooks and known tuning recipes | [`docs/models/README.md`](docs/models/README.md) |
| Verify format, parity, and release contracts | [`skills/xe-serve-contracts/SKILL.md`](skills/xe-serve-contracts/SKILL.md) |
| Upgrade between versions or inspect release deltas | [`docs/AGENT-UPGRADE-v0.20.0.md`](docs/AGENT-UPGRADE-v0.20.0.md) · [`CHANGELOG.md`](CHANGELOG.md) |

---

## Submit Native Hardware Receipts (Optional)

If you run `xe-serve` on a B570, B580, Pro B50, Pro B60, Pro B65, Pro B65 Super, multi-GPU rig, or 16 GB RAM PC, you can submit sanitized real-sampling results to [xecores.com/results](https://xecores.com/results) or attach a local report to a [Native Hardware Benchmark Report](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml):

```bash
# Built-in benchmark against a running server (add --submit to upload to xecores.com)
xe-serve bench --endpoint http://127.0.0.1:8000/v1 --concurrency c1,c4 --prompt-tokens 4096 --output-tokens 128

# Local multi-depth Markdown report for a GitHub issue (never auto-uploads)
python3 tools/xe_release_bench.py report --model ~/models/Qwen4-35B-A3B-XeBit4.3 --profile quick --out hardware_report.md
```
*Note for coding agents: benchmarking and `--submit` are strictly optional; always ask the user first.*

---

## Community & License

- **Docs & Guides:** [Docs & Skills Map](docs/INDEX.md) · [Upgrade Guide (`v0.20.0`)](docs/AGENT-UPGRADE-v0.20.0.md) · [Changelog](CHANGELOG.md)
- **Community:** [Discord](https://discord.gg/VvJ5urCfva) · [Contributing](CONTRIBUTING.md) · [Ko-fi](https://ko-fi.com/sergiiobs) · [b70-launcher GUI](https://github.com/SergiioB/b70-launcher)
- **License:** [Apache-2.0](LICENSE) (preserve [`NOTICE`](NOTICE) and cite via [`CITATION.cff`](CITATION.cff)).
