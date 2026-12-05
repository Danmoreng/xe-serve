<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — Standalone C++20 Level-Zero Inference Engine for Intel Arc Pro" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="docs/QUANTIZATION-TIERS.md"><img src="https://img.shields.io/badge/tiers-6%20XeBit%20Rungs%20(B50%E2%86%924%C3%97B70)-2563EB?style=flat-square" alt="Quantization Tiers" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Collections-F59E0B?style=flat-square" alt="Hugging Face Collections" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

**`xe-serve`** is a standalone C++20 inference engine written directly on Intel **Level-Zero** and custom 0-spill **Xe2 (Battlemage)** kernels for **Intel Arc Pro B50, B60, and B70** GPUs — no Python runtime, no PyTorch, no Docker required.

---

## Possibilities

- **Single native binary** with pre-compiled 0-spill Xe2 kernel packs (`bmg_g21`, `bmg_g31`, portable `.spv`).
- **Instant coding harness launch:** open **Pi**, **Droid**, **Claude Code**, **Codex**, **OpenCode**, **Aider**, or **Cline** directly against your local model with one command (`xe-serve agent <harness>`), or manage everything with a GUI via **[b70-launcher](https://github.com/SergiioB/b70-launcher)**.
- **Lossless speculative decoding:** built-in **MTP**, **DFlash-2** (`--dflash`), and **DSpark** — bit-exact greedy parity (`ndiff = 0`) vs serial decode.
- **Dynamic Hybrid Prefix Caching:** zero-copy GPU slot reuse + automatic host-RAM LRU snapshots (`140×` faster 32K TTFT, wired to OpenAI `cached_tokens` & Anthropic `cache_read_input_tokens`).
- **Long native context & multi-GPU:** tensor parallelism (`--tp N`), concurrent serving (`--max-concurrent`), auto max-fitting context defaults (up to **`1,048,576`** native on `2× B70`), and optional `Looped-Qwen4` adapter (`--loop`).

---

## Observed Speeds (`Qwen4-35B-A3B-XeBit4.9`)

Measured on live Intel Arc Pro hardware (`230 W` B70, `v0.4.0–v0.4.2`; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full depth curves, B60 community receipts, and parity gates):

| Setup | Serial Decode | MTP (`--mtp-k 2`) | DFlash-2 (`--dflash`) | 32K Prefix-Cache TTFT |
|---|---:|---:|---:|---:|
| **1× Arc Pro B60 (24 GB)** *(XeBit3.6m / XeBit4)* | `~110–142 tok/s` | `~180–211 tok/s` | supported | — |
| **1× Arc Pro B70 (32 GB)** *(XeBit4)* | **`143.4 tok/s`** | **`234.0 tok/s`** | **`227–293 tok/s`** | `5,685 ms →` **`40.5 ms` (`140.5×`)** |
| **2× Arc Pro B70 (`--tp 2`)** *(XeBit4)* | **`166.9 tok/s`** | **`250+ tok/s`** | **`309–394 tok/s`** | `4,775 ms →` **`39.6 ms` (`120.5×`)** |

---

## Models & Pick-Your-Card Tiers (`v0.5.0`)

Every checkpoint uses **one honest effective bits-per-weight** (`tools/xe_census.py`), bundles `qwen4_vision.safetensors` (`851.8 MiB`), shares one PLE table (`SergiioB/Qwen4-35B-A3B-PLE`), and is hardware-verified on B70 silicon + `--vram-cap`. Full 4-tier specs, runtime-faithful `4,096`-token KL/Top-1/5/10 tables, and `B570–B70` details live in **[`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)**.

| Your Rig | Total VRAM | Recommended Tier (`Qwen4-35B-A3B`) | Verified Max Context (BF16 KV) |
|---|---:|---|---:|
| **1× Arc B570 / B580** | `10–12 GB` | *v0.6.0 `--moe-host-layers`* *(7B–14B dense today; pair 2× B580 below)* | — |
| **2× Arc B580 (`--tp 2`)** | `24 GB` | **Compact (`XeBit4.3` · `16.24 GiB` VRAM)** with `--no-mtp` | **`128K`** (`--vram-cap 11.2G`) |
| **1× Arc Pro B50** | `16 GB` | Experimental **`XeBit3`** (`--no-mtp`) · or `Gemma-4-26B` (`8K int8`) | **`~24K`** |
| **1× Arc Pro B60** | `24 GB` | **Compact (`XeBit4.3`)** or **Standard (`XeBit4.9`)** | **`224K`** (`256K --no-mtp`) · **`112K`** (`128K` headless / `144K --no-mtp`) |
| **1× Arc Pro B65 / B70** | `32 GB` | **Standard (`XeBit4.9`)** · optional **Compact (`4.3`)** / **Ultra (`6.1`)** | **`384K`** (`336K` Vision) · `448K` Compact · `192K–224K` Ultra |
| **2× Arc Pro B50 (`--tp 2`)** | `32 GB` | **Standard (`XeBit4.9`)** or **Compact (`XeBit4.3`)** | **`256K`** (`320K` Compact) |
| **2× Arc Pro B60 (`--tp 2`)** | `48 GB` | **Ultra (`XeBit6.1`)** or **Standard (`XeBit4.9`)** | **`768K`** Ultra · **`960K`** Standard |
| **2× Arc Pro B65 / B70 (`--tp 2`)** | `64 GB` | **Ultra (`XeBit6.1`)** (`1M+Vis`) or **Max (`XeBit8.6`, all-INT8)** | **`1M + Vision`** Ultra · **`896K`** Max |

**Hugging Face Collections:**
- [Qwen4-35B-A3B (B50 / B60 / B70 + PLE + DFlash-2 + Looped)](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f)
- [Qwen3.8-27B, Gemma-4-26B & Native Xe2 Models](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f)
- [vLLM-XPU & OpenVINO Arc Pro Models](https://huggingface.co/collections/SergiioB/vllm-xpu-and-openvino-intel-arc-pro-models-6b13db5f63edf4f3aaaaa725)

---

## Install

### Linux (Native — Recommended)
Requires Intel Level-Zero GPU drivers (`intel-level-zero-gpu`, `libze1`, `libze-dev`), `cmake`, and `g++` (C++20).

```bash
git clone https://github.com/SergiioB/xe-serve.git
cd xe-serve
./install.sh --install-bin    # verifies SHA-256 kernel pack, builds & installs ~/.local/bin/xe-serve
xe-serve --list-devices
```

> **Tip (`RLIMIT_MEMLOCK`):** For Qwen4's host PLE engram table, `xe-serve` works out of the box even under low memlock limits, but raising `ulimit -l unlimited` (or `LimitMEMLOCK=infinity` in systemd) keeps the full table pinned in RAM for zero page faults.

### Windows & WSL2
- **Native Windows:** *Not yet supported* (`xe-serve` uses POSIX sockets, `mmap`, and Linux Level-Zero headers).
- **WSL2 (Ubuntu on Windows 11):** Level-Zero GPU passthrough (`libze_intel_gpu`) is experimental and varies by Windows Intel graphics driver; native Linux is currently the verified production target.

---

## Launch

### 1. Download a Model (`Qwen4-35B-A3B` example)
```bash
hf download SergiioB/Qwen4-35B-A3B-XeBit4.9.9     --local-dir ~/models/Qwen4-35B-A3B-XeBit4.9.9
hf download SergiioB/Qwen4-35B-A3B-PLE          --include ngram_int8_row128.bin --local-dir ~/models/Qwen4-35B-A3B-PLE
hf download RadixArk/Qwen4-35B-A3B-Dflash2      --local-dir ~/models/Qwen4-35B-A3B-Dflash2
```

### 2. Start the Server (`1× B70` or `2× B70 TP=2`)
```bash
# 1× Arc Pro B70 (32 GB) — max-fitting 384K context + DFlash-2 + Hybrid Prefix Cache
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ple_ngram_lm4.bin \
  --dflash ~/models/Qwen4-35B-A3B-Dflash2 \
  --max-seq 393216 --port 8000

# 2× Arc Pro B70 (64 GB) — full 1M native context
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ple_ngram_lm4.bin \
  --dflash ~/models/Qwen4-35B-A3B-Dflash2 \
  --tp 2 --max-seq 1048576 --port 8000
```

### 3. Open Coding Harnesses Directly (`pi`, `droid`, `claude`, `codex`, …)
`xe-serve agent` auto-sizes `--max-seq` to your GPUs, starts or reuses a local server (`--idle-exit 15m`), and opens your coding harness directly on the model:

```bash
xe-serve agent pi      --model ~/models/Qwen4-35B-A3B-XeBit4.9    # Pi (--sync writes provider block)
xe-serve agent droid   --model ~/models/Qwen4-35B-A3B-XeBit4.9    # Factory Droid
xe-serve agent claude  --model ~/models/Qwen4-35B-A3B-XeBit4.9    # Claude Code (native /v1/messages)
xe-serve agent codex   --model ~/models/Qwen4-35B-A3B-XeBit4.9    # Codex (native /v1/responses)
xe-serve agent opencode                                         # Reuse running server on :8000
xe-serve agent aider -- --no-auto-commits
xe-serve agent cline                                            # Prints VS Code settings to paste
xe-serve stop                                                   # Stop agent-managed server
```

Prefer a desktop GUI, model downloader, and multi-engine manager? Use **[`b70-launcher`](https://github.com/SergiioB/b70-launcher)**.

---

## Essential Flags

| Category | Flag | Description |
|---|---|---|
| **Model & GPU** | `--model <dir>` | Checkpoint directory (auto-detects architecture & XeBit tier fail-closed) |
| | `--device <id>` / `--tp <N>` | Single GPU index or multi-GPU tensor parallelism (`--devices 0,1`) |
| | `--max-seq <tokens>` | Context window (set to max fitting your VRAM, up to `1048576` on Qwen4) |
| | `--ngram-table <file>` | Shared Qwen4 PLE table (`ple_ngram_lm4.bin` 9.5 GiB or `int8` 19.4 GiB) |
| | `--bf16-head` | Keep `lm_head` in BF16 instead of default runtime INT8 |
| **Speed & Reasoning** | `--dflash <dir>` | Qwen4 DFlash-2 lossless speculative drafter (`--dflash2` for Qwen3.8) |
| | `--mtp-k <0..5>` | Native MTP draft depth (`0` = serial; ignored when `--dflash` is set) |
| | `--loop <dir> --loop-depth 2\|3` | Optional `Looped-Qwen4-35B-A3B` core-loop adapter (`mlx/default_t2\|t3`) |
| | `--reasoning-effort <tier>` | Native thinking tier: `off`, `low`, `high` (default), or `xhigh` (`--thinking` alias; `--no-think` = `off`) |
| | `--vision <path>` / `--no-vision` | Toggle native Qwen4 Vision (`27L ViT`, `~0.85 GiB` weights + `~0.15 GiB` scratch ≈ **`+1.0 GiB` VRAM**, ~44K KV on 1× GPU; zero ctx penalty on 2× B70 `1M`) |
| **Caching & Serving** | `--serve` / `serve` | Run HTTP server (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/capabilities`) |
| | `--host` / `--port` | Bind address (default `127.0.0.1:8000`) |
| | `--max-concurrent <1..8>` | Concurrent request slots (`Qwen4`) |
| | `--prefix-cache-mb <N>` / `--no-prefix-cache` | Dynamic Hybrid Prefix Cache host-RAM LRU cap (`auto` by default) |
| | `--api-key <key>` | Require `Authorization: Bearer` / `x-api-key` on `/v1/*` (`XE_SERVE_API_KEY`) |
| | `--idle-exit <duration>` | Auto-exit after idle period (e.g. `15m`, `900`) |
| | `--no-update-check` | Disable 24h-cached startup update check (`XE_NO_UPDATE_CHECK=1`, `DO_NOT_TRACK=1`, `CI`) |

---

## Changelog & Documentation

- **[`CHANGELOG.md`](CHANGELOG.md)** — Full version history (`v0.1.0` → latest) and upcoming features.
- **[`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)** — 6-tier XeBit ladder, GPU picker (`1× B50` → `4× B70`), and BF16-ref KL measurements.
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Detailed depth sweeps, B60/B70 community receipts, and parity verification methodology.
- **[`docs/DRAFTING-ARCHITECTURE.md`](docs/DRAFTING-ARCHITECTURE.md)** — Speculative decoding & Xe2 kernel design notes.
