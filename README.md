<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — Standalone C++20 Level-Zero Inference Engine for Intel Arc Pro" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="docs/AGENT-UPGRADE-v0.6.0.md"><img src="https://img.shields.io/badge/upgrade-v0.6.0%20Agent%20%26%20Operator%20Guide-10B981?style=flat-square" alt="v0.6.0 Upgrade Guide" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="docs/QUANTIZATION-TIERS.md"><img src="https://img.shields.io/badge/tiers-4%20XeBit%20Tiers%20(B50%E2%86%922%C3%97B70)-2563EB?style=flat-square" alt="Quantization Tiers" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Collections-F59E0B?style=flat-square" alt="Hugging Face Collections" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Join%20Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

**`xe-serve`** is a standalone C++20 inference engine written directly on Intel **Level-Zero** and custom 0-spill **Xe2 (Battlemage)** kernels for **Intel Arc B570, B580, and Arc Pro B50, B60, B65, and B70** GPUs — no Python runtime, no PyTorch, no Docker required.

> **Upgrading from `v0.5.0` to `v0.6.0` (or setting up a `10–16 GB` B570/B580/B50 or `16 GB RAM` PC)?** Start with **[`docs/AGENT-UPGRADE-v0.6.0.md`](docs/AGENT-UPGRADE-v0.6.0.md)** and **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)** for the mandatory kernel pack rebuild, card-by-card launch commands, and 60-second verification checklist.

---

## Possibilities

- **Single native binary** with 19 pre-compiled 0-spill Xe2 kernel packs (`bmg_g21`, `bmg_g31`, portable `.spv`), **`~6.86s`** cold CLI load (`mmap-fast` PLE on `XeBit4.9 TP=1`), and 32 pre-recorded Level-Zero replay graphs (`~37 ms`).
- **Instant coding harness launch:** open **Pi**, **Droid**, **Codex**, **OpenCode**, **Aider**, **Cline**, or **Anthropic Messages API** coding harnesses directly against your local model with one command (`xe-serve agent <harness>`), or manage everything with a GUI via **[b70-launcher](https://github.com/SergiioB/b70-launcher)**.
- **Lossless speculative decoding:** built-in **MTP**, optional **DFlash-2** (`xe-serve addon install dflash` / `--dflash`), and **DSpark** — bit-exact greedy parity (`96/96`, `ndiff = 0`) vs serial decode.
- **Dynamic Hybrid Prefix Caching:** zero-copy GPU slot reuse + automatic host-RAM LRU snapshots (`140.5×` faster 32K TTFT on `1× B70`, `120.5×` on `2× B70`, and **`~170×` immediate / `~68×` revisit** on `1× B65`, wired to OpenAI `cached_tokens` & Anthropic `cache_read_input_tokens`).
- **Long native context, Vision & multi-GPU:** bundled native Qwen4 Vision (`--vision` / `--no-vision`), tensor parallelism (`--tp N`), concurrent serving (`--max-concurrent`), up to **`1,048,576`** native context on `2× B65/B70`, and optional experimental `Looped-Qwen4` add-on (`--loop`).

---

## Verified `v0.5.0` Performance & Quality (`Qwen4-35B-A3B`)

Quiet-host `n=3` medians on **Intel Arc Pro B70 (`bmg_g31`, 32 GB, 230 W)** (`xe-serve v0.5.0`, `--max-seq 12288`, `chunk=2048`, `--no-vision`, `--no-prefix-cache`; prompts: Python A* `54/512` at `0K`, `1,999/16` at `2K`, `8,075/128` at `8K`). All 5 configs pass `96/96` bit-exact greedy parity (`Serial == MTP-2 == DFlash-2`, `ndiff = 0`). KL is runtime-faithful `--eval-seq-logits` mean KL on `n = 2,048 (4×512 windows)` per domain (`4,096` total across WikiText-2 + Code) vs unquantized BF16 gold reference (not directly comparable across different eval harnesses).

| Tier & Placement | Weight VRAM (`12K` Alloc) | `2K / 8K` Prefill (`tok/s`) | Serial `0K / 8K` (`tok/s`) | DFlash-K7 `0K / 8K` (`tok/s`) | WT2 / Code KL ↓ |
|---|---:|---:|---:|---:|---:|
| **`XeBit4.3`** (`1× B70 TP=1`) | `16.24` (`16.98 GiB`) | `7,392.0 / 6,175.7` | `115.59 / 104.11` | **`224.67 / 189.72`** | `0.11106 / 0.18396` |
| **`XeBit4.9`** (`1× B70 TP=1`) *(Default)* | `18.74` (`19.48 GiB`) | **`7,728.6 / 6,419.8`** | **`116.93 / 106.08`** | **`199.23 / 165.76`** | **`0.06581 / 0.11622`** |
| **`XeBit6.1`** (`1× B70 TP=1`) | `23.66` (`24.40 GiB`) | `7,504.7 / 6,256.9` | `114.12 / 103.20` | `197.83 / 158.17` | `0.05206 / 0.10755` |
| **`XeBit4.9`** (`2× B70 TP=2`) | `18.74` (`10.44 GiB/GPU`) | **`8,642.6 / 7,775.0`** | **`140.64 / 124.84`** | **`221.87 / 205.26`** | **`0.06581 / 0.11622`** |
| **`XeBit8.6`** (`2× B70 TP=2`) | `32.22` (`17.84 GiB/GPU`) | `7,943.1 / 7,253.2` | `134.40 / 121.43` | `218.20 / 183.62` | **`0.03194 / 0.06848`** |
| **`Looped T=3`** (`XeBit4.9`, `1× B70`) | `+0.2 GiB + 16.5 KiB/tok` | `695.7` *(54-tok)* | `60.19` *(0K)* | `123.90` *(0K)* | *experimental add-on* |

*32K Dynamic Hybrid Prefix-Cache receipts: `1× B70` `5,685.1 ms → 40.5 ms` (**`140.5×`**), `2× B70 TP=2` `4,774.6 ms → 39.6 ms` (**`120.5×`**), and community `1× Arc Pro B65` (`@timnevits`, `#7`) `10,410.7 ms → 61.3 ms` (**`~170×`** immediate) / `153.2 ms` (**`~68×`** revisit, `15/15` byte-identical + `6/6` exact code revisits). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full `n=3` spreads, depth sweeps, and B60/B65/B70 receipts.*

---

## Models & Pick-Your-Card Tiers (`v0.5.0`)

Every checkpoint uses **one honest effective bits-per-weight** (`tools/xe_census.py`), bundles `qwen4_vision.safetensors` (`851.8 MiB`), shares one PLE table (`SergiioB/Qwen4-35B-A3B-PLE`), and is hardware-verified on B70 silicon + `--vram-cap`. Full 4-tier specs, runtime-faithful `n = 2,048 (4×512)`/domain KL & Top-1/5/10 tables, and `B570–B70` details live in **[`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)**. Want to quantize and cut checkpoints yourself from upstream BF16? See **[`docs/QUANTIZING-MODELS.md`](docs/QUANTIZING-MODELS.md)** and [`tools/`](tools/).

| Your Rig | Total VRAM | Recommended Tier (`Qwen4-35B-A3B`) | Verified Max Context (BF16 KV) |
|---|---:|---|---:|
| **1× Arc B570 / B580** | `10–12 GB` | *In development: `--moe-cache-slots auto` (≥32 GB host RAM)* *(7B–14B dense today; pair 2× B580 below)* | — |
| **2× Arc B580 (`--tp 2`)** | `24 GB` | **Compact (`XeBit4.3` · `16.24 GiB` VRAM)** with `--no-mtp` | **`128K`** (`--vram-cap 11.2G`) |
| **1× Arc Pro B50** | `16 GB` | Experimental **`XeBit3`** (`--no-mtp`) · or `Gemma-4-26B` (`8K int8`) | **`~24K`** |
| **1× Arc Pro B60** | `24 GB` | **Compact (`XeBit4.3`)** or **Standard (`XeBit4.9`)** | **`224K`** (`256K --no-mtp`) · **`112K`** (`128K` headless / `144K --no-mtp`) |
| **1× Arc Pro B65 / B70** | `32 GB` | **Standard (`XeBit4.9`)** · optional **Compact (`4.3`)** / **Ultra (`6.1`)** | **`384K`** (`336K` Vision) · `448K` Compact · `192K–224K` Ultra |
| **2× Arc Pro B50 (`--tp 2`)** | `32 GB` | **Standard (`XeBit4.9`)** or **Compact (`XeBit4.3`)** | **`256K`** (`320K` Compact) |
| **2× Arc Pro B60 (`--tp 2`)** | `48 GB` | **Ultra (`XeBit6.1`)** or **Standard (`XeBit4.9`)** | **`768K`** Ultra · **`960K`** Standard |
| **2× Arc Pro B65 / B70 (`--tp 2`)** | `64 GB` | **Ultra (`XeBit6.1`)** (`1M+Vis`) or **Max (`XeBit8.6`, `32.22 GiB` all-INT8)** | **`1M + Vision`** Ultra · **`896K`** Max |

**Hugging Face Collections:**
- [Qwen4-35B-A3B (B50 / B60 / B65 / B70 + PLE + DFlash-2 + Looped)](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f)
- [Qwen3.8-27B, Gemma-4-26B & Native Xe2 Models](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f)
- [vLLM-XPU & OpenVINO Arc Pro Models](https://huggingface.co/collections/SergiioB/vllm-xpu-and-openvino-intel-arc-pro-models-6b13db5f63edf4f3aaaaa725)

### Model too big for your card?

1. **Two matching Arc GPUs in one host:** add `--tp 2`. On `2× B70` it beats one card for a single stream (`140.64` vs `116.93 tok/s`, table above).
2. **One 10–16 GB card (B570, B580, B50) with at least 32 GB host RAM:** `--moe-cache-slots auto` keeps the most-used MoE experts in VRAM and the rest in host RAM; `--moe-host-gb <GiB>` caps that RAM and reads the remainder from the checkpoint. Experimental and not in a release yet.
3. **No Battlemage GPU, Windows, or several PCs on one LAN:** use open-source [Cascadia](https://github.com/labscommunity/cascadia). It adds reach and capacity, not single-stream speed.

Route flowchart, shared files, and the LAN-only security note: **[`docs/CASCADIA.md`](docs/CASCADIA.md)**.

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

> **Tip (`RLIMIT_MEMLOCK`):** For Qwen4's host PLE engram table, `xe-serve` works out of the box even under low memlock limits (`~6.86s` cold CLI load with `mmap-fast` PLE), and raising `ulimit -l unlimited` (or `LimitMEMLOCK=infinity` in systemd) keeps the full table pinned in RAM for zero page faults.

### Windows & WSL2
- **Native Windows:** *Not yet supported* (`xe-serve` uses POSIX sockets, `mmap`, and Linux Level-Zero headers).
- **WSL2 (Ubuntu on Windows 11):** Level-Zero GPU passthrough (`libze_intel_gpu`) is experimental and varies by Windows Intel graphics driver; native Linux is currently the verified production target.

---

## Launch

### 1. Download a Model & Optional Add-Ons (`Qwen4-35B-A3B` example)
```bash
hf download SergiioB/Qwen4-35B-A3B-XeBit4.9     --local-dir ~/models/Qwen4-35B-A3B-XeBit4.9
hf download SergiioB/Qwen4-35B-A3B-PLE          --include ngram_int8_row128.bin --local-dir ~/models/Qwen4-35B-A3B-PLE
# Optional half-size 9.54 GiB PLE table for low-RAM / smaller-NVMe hosts:
# hf download SergiioB/Qwen4-35B-A3B-PLE        --include ngram_lm4_row128.bin --local-dir ~/models/Qwen4-35B-A3B-PLE

# Optional pinned third-party add-ons (SHA-256 verified, not bundled):
xe-serve addon install dflash   # RadixArk/Qwen4-35B-A3B-Dflash2 (no upstream license file)
xe-serve addon install loop     # sliderforthewin/Looped-Qwen4-35B-A3B (MIT, experimental)
```

### 2. Start the Server (`1× B70` or `2× B70 TP=2`)
```bash
# 1× Arc Pro B70 (32 GB) — max-fitting 384K context + DFlash-2 + Hybrid Prefix Cache
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 \
  --max-seq 393216 --port 8000

# 2× Arc Pro B70 (64 GB) — full 1M native context
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 \
  --tp 2 --max-seq 1048576 --port 8000
```

### 3. Open Coding Harnesses Directly (`pi`, `droid`, `claude`, `codex`, …)
`xe-serve agent` auto-sizes `--max-seq` to your GPUs, starts or reuses a local server (`--idle-exit 15m`), and opens your coding harness directly on the model:

```bash
xe-serve agent pi      --model ~/models/Qwen4-35B-A3B-XeBit4.9    # Pi (--sync writes provider block)
xe-serve agent droid   --model ~/models/Qwen4-35B-A3B-XeBit4.9    # Factory Droid
xe-serve agent claude  --model ~/models/Qwen4-35B-A3B-XeBit4.9    # Anthropic Messages API (/v1/messages)
xe-serve agent codex   --model ~/models/Qwen4-35B-A3B-XeBit4.9    # OpenAI Responses API (/v1/responses)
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
| | `--ngram-table <file>` | Shared Qwen4 PLE table (`ngram_int8_row128.bin` 19.4 GiB or `ngram_lm4_row128.bin` 9.54 GiB) |
| | `--bf16-head` / `--bf16-hc` | Keep `lm_head` or Hyper-Connections in BF16 instead of default lossless W8A16 VNNI |
| **Speed & Reasoning** | `--dflash [dir]` | Optional third-party Qwen4 DFlash-2 lossless drafter (resolves `addon install dflash`; upstream has no license file, not bundled) |
| | `--mtp-k <0..5>` | Native MTP draft depth (`0` = serial; ignored when `--dflash` is set) |
| | `--loop [dir] --loop-depth 2\|3` | Optional experimental `Looped-Qwen4-35B-A3B` add-on (`+0.2 GiB + 16.5 KiB/tok` KV for `T=3` on `TP=1`, `+2.27 GiB` @ `128K`) |
| | `--reasoning-effort <tier>` | Native thinking tier: `off`, `low`, `high` (default), or `xhigh` (`--thinking` alias; `--no-think` = `off`) |
| | `--vision <path>` / `--no-vision` | Toggle native Qwen4 Vision (`27L ViT`, `~0.85 GiB` weights + `~0.15 GiB` scratch ≈ **`+1.0 GiB` VRAM**, ~44K KV on 1× GPU; zero ctx penalty on 2× B70 `1M`) |
| **Caching & Serving** | `--serve` / `serve` | Run HTTP server (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/capabilities`) with 5 s SSE/Anthropic keep-alives & fail-closed sampling validation |
| | `--host` / `--port` | Bind address (default `127.0.0.1:8000`) |
| | `--max-concurrent <1..8>` | Concurrent request slots (`Qwen4`) |
| | `--prefix-cache-mb <N>` / `--no-prefix-cache` | Dynamic Hybrid Prefix Cache host-RAM LRU cap (`auto` by default) |
| | `--api-key <key>` | Require `Authorization: Bearer` / `x-api-key` on all non-health routes (`XE_API_KEY` or `XE_SERVE_API_KEY`) |
| | `--idle-exit <duration>` | Auto-exit after idle period (e.g. `15m`, `900`) |
| | `--no-update-check` | Disable 24h-cached startup update check (`XE_NO_UPDATE_CHECK=1`, `DO_NOT_TRACK=1`, `CI`) |

---

## Community Credits

Built with hardware receipts, bug reports, tests, and upstream artifacts from **`@jds1-ai`**, **`@maxious`**, **`@timnevits`**, **`@Danmoreng`**, **`@CDC6600`**, **`@VisorDTE`**, **`@Captain-Tripps`**, **`@onzaro`**, **`@hnasheralneam`**, **`@harpsychord`**, **`RadixArk`**, and **`sliderforthewin`**. See [`CHANGELOG.md`](CHANGELOG.md) and [`docs/AGENT-UPGRADE-v0.5.0.md`](docs/AGENT-UPGRADE-v0.5.0.md) for per-issue attributions.

---

## Changelog & Documentation

- **[`docs/AGENT-UPGRADE-v0.6.0.md`](docs/AGENT-UPGRADE-v0.6.0.md)** — Fast-path `v0.6.0` agent & operator upgrade guide, card-by-card setup matrix (`B570` → `B70`), behavioral delta, and 60-second verification checklist.
- **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)** — Copy-paste setup commands and measured/derived expectations per Arc card tier & RAM budget.
- **[`docs/CASCADIA.md`](docs/CASCADIA.md)** — Open-source `labscommunity/cascadia` integration route guide.
- **[`docs/AGENT-UPGRADE-v0.5.0.md`](docs/AGENT-UPGRADE-v0.5.0.md)** — Archived `v0.5.0` upgrade guide.
- **[`CHANGELOG.md`](CHANGELOG.md)** — Full version history (`v0.1.0` → `v0.6.0`) and upcoming features.
- **[`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)** — 4-tier XeBit ladder, GPU picker (`1× B50` → `2× B70`), and `4×512` BF16-ref KL measurements.
- **[`docs/QUANTIZING-MODELS.md`](docs/QUANTIZING-MODELS.md)** — End-to-end XeBit quantization, 4-tier cutting, PLE N-gram export (`INT8`/`LM4`), Vision bundling, and SHA-256 verification pipeline (`tools/`).
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Quiet-host `n=3` `v0.5.0` matrix, historical depth sweeps, B60/B65/B70 community receipts, and parity methodology.
- **[`docs/DRAFTING-ARCHITECTURE.md`](docs/DRAFTING-ARCHITECTURE.md)** — Speculative decoding & Xe2 kernel design notes.
- **[`docs/CASCADIA.md`](docs/CASCADIA.md)** — When to split a model across machines with open-source Cascadia, what the two engines share, and the planned Cascadia-side adapter.
