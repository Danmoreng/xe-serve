<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — Standalone C++20 Level-Zero Inference Engine for Intel Arc" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="docs/HARDWARE-SETUP-GUIDE.md"><img src="https://img.shields.io/badge/setup-Hardware%20Guide%20(B570%E2%86%92B70)-10B981?style=flat-square" alt="Hardware Setup Guide" /></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/benchmarks-Verified%20Receipts-2563EB?style=flat-square" alt="Verified Benchmarks" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Collections-F59E0B?style=flat-square" alt="Hugging Face Collections" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Join%20Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

**`xe-serve`** is a standalone C++20 inference engine written directly on Intel **Level-Zero** and custom 0-spill **Xe2 (Battlemage)** kernels for **Intel Arc B570, B580, and Arc Pro B50, B60, B65, and B70** GPUs. No Python runtime, no PyTorch, no Docker required.

> **New here or upgrading?** Start with **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)** for card-by-card launch commands (`10–32 GB` VRAM & `16 GB RAM` PCs), **[`CHANGELOG.md`](CHANGELOG.md)** for release deltas and upgrade notes, or join the **[Discord](https://discord.gg/VvJ5urCfva)**.

---

## Highlights

- **Single native binary** with pre-compiled 0-spill Xe2 kernel packs (`bmg_g21`, `bmg_g31`, portable `.spv`), fast `mmap` PLE loading, and pre-recorded Level-Zero replay graphs.
- **Auto Low-VRAM & 16 GB RAM Offload (`--moe-cache-slots auto`, `--moe-host-gb`):** Run `Qwen4-35B-A3B` (`XeBit4.3`) and `Gemma-4-26B-A4B` (`INT4-G16`) on `10–16 GB` Arc cards (`B570`, `B580`, `Pro B50`) and `16 GB RAM` PCs via 3-tier `VRAM -> RAM -> Direct NVMe` streaming with bit-exact output (`ndiff = 0` vs resident).
- **Long native context & INT8/INT4 KV cache (`--kv-quant int8|int4`):** `128K` on a `12 GB` B580 has a native receipt (`v0.6.0`, Issue `#43`, `--kv-quant int8`); `--kv-quant int4` gives `~3.4×` KV compression (`v0.10.0`, measured B70). `1,048,576` is the Qwen4 architecture maximum; `1M + Vision` on `2× B65/B70` is a `v0.5.0` XeBit6.1 fit calculation, not a full-context speed receipt.
- **Bit-exact speculative decoding:** Built-in **MTP**, optional **DFlash-2** (`xe-serve addon install dflash`, XMX block attention + async `--serve` pipeline), and **DSpark** with `ndiff = 0` greedy parity vs serial decode.
- **Gemma-4 12B Dense in `8.82 GiB` VRAM:** quantize `google/gemma-4-12B-it` to `XeBit4` with `tools/quantize_gemma4_12b_xebit4.py` and add the [`z-lab/gemma4-12B-it-DFlash`](https://huggingface.co/z-lab/gemma4-12B-it-DFlash) drafter. Measured on `v0.8.0` / `1× Arc Pro B70` (`bmg_g31`): `53.9 -> 77.3 tok/s` with identical greedy output ([setup](docs/HARDWARE-SETUP-GUIDE.md)).
- **Multi-GPU, High-Concurrency (`C=32`) & Vision:** Native Qwen4 Vision (`--vision` / `--no-vision`), tensor parallelism (`--tp N`), continuous batching up to `--max-concurrent 32` (`v0.10.0` measured `688.3 tok/s` on `1× B70` with non-exact `M > 8` kernels, so that figure did not meet `ndiff = 0` and is retracted; `v0.13.0` decodes every width above 8 rows on the exact-row path, `C=16` `-5.3%` / `C=32` `-12.7%` aggregate, see [`CHANGELOG.md`](CHANGELOG.md)), Dynamic Hybrid Prefix Caching, and optional `Looped-Qwen4` (`--loop`).
- **Instant coding harness launch:** Connect **Pi**, **Droid**, **Claude Code**, **Codex**, **OpenCode**, **Aider**, or **Cline** with one command (`xe-serve agent <harness>`), or use the **[b70-launcher](https://github.com/SergiioB/b70-launcher)** GUI.

---

## Pick Your Card

Full measured tables, multi-context scaling, and honest hardware claim boundaries live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** and **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)**.

| Your Rig | VRAM | Best Default Pick (`v0.13.0`) | Verified Context & Speed *(Measured Version & Receipt)* |
|---|---:|---|---|
| **1× Arc B570** | `10 GB` | `Gemma-4 12B Dense` (`8.82 GiB` resident, `v0.8.0` B70 fit) or `Qwen4-XeBit4.3` (`--moe-cache-slots auto`) | `32K` fit-verified (`v0.6.0`, B70 `--vram-cap 9.2 GiB`, not native B570); `64K–128K` Qwen4 is fit-derived and unverified; add `--moe-host-gb 4` on `16 GB RAM` PCs |
| **1× Arc B580** | `12 GB` | `Qwen4-35B-A3B-XeBit4.3` (`--moe-cache-slots auto --mtp-k 2`) or `Gemma-4 12B Dense` + DFlash `K=4` | **Native (`v0.8.0/v0.8.1`, `#43`/`#49`, `@vogeligor-oss`):** Qwen4 `1207` MTP **`98–123 tok/s`** (`0–32K`, `ndiff=0`, beats DFlash-2) · **`59.2`** @ `119K` (`128K` INT8 KV) · Gemma-4 12B **`40.8 → 73.2 tok/s`** DFlash `K=4` (`96.1` batched) |
| **1× Arc Pro B50** | `16 GB` | `Qwen4-35B-A3B-XeBit4.3` (`--moe-cache-slots auto --moe-host-gb 14 --mtp-k 2`) or `Gemma-4 12B Dense` | **Native (`v0.6.0`, `#40`, `@VisorDTE`):** `39–44 tok/s` plain to a measured `64K` (`4,017` eff. prefill) · **Native PR branch (post-`v0.9.0`, `PR #58`, `@arryndoestech`):** **`77.9 tok/s`** `1207` MTP `K=2` + Vision (`51.4` plain, `ndiff=0`); its `128K` launch was configured, not filled end-to-end |
| **1× Arc Pro B60** | `24 GB` | `Qwen4-XeBit4.3` or `XeBit4.9` *(100% VRAM-resident, no cache needed)* | **`224K` / `112–128K` are `v0.5.0` `--vram-cap` fit checks, not native max-context receipts.** **Native (`v0.9.0`, `#59`, `@jds1-ai`):** **`98.9 tok/s`** plain · **`147.7–152.1 tok/s`** median `1207` MTP `K=3` (**`198.5`** code) · **`170 tok/s`** DFlash-2 (`v0.4.2`, `#3`) |
| **1× Arc Pro B65 / B70** | `32 GB` | `Qwen4-XeBit4.9` *(default)* or `XeBit6.1` Ultra + `--dflash --dflash-k 7 --max-concurrent 2` (or `--mtp-k 3`) | **`384K` / `192–224K` are `v0.5.0` fit calculations; measured receipts reach `131K` decode on B65 (`v0.9.0`, `#55`) and `128K` prefill on B70 (`v0.10.0`).** **Native B65 (`v0.9.0`, `#55`, `@timnevits`):** `118.6` serial · `169.5` `C=1` / `192.6` `C=2` / `273.5` `C=4` MTP *(`C=4` ran 16 verify rows on the pre-`v0.13.0` kernels; not re-measured)* · **Native B70 (`v0.10.0`):** **`11,850.5 tok/s`** `8K` (`+83%`) / **`8,789.3`** `128K` prefill · **`125.1`** serial · **`341.7–403.7`** `C=1` / **`438.4`** `C=2` DFlash-2 *(`C=2` ran 16 verify rows on the pre-`v0.13.0` kernels; not re-measured)* · ~~`688.3 tok/s`~~ `C=32` *(`v0.10.0`, non-exact `M > 8` kernels, not `ndiff = 0`; retracted)* · **Native B70 (`v0.13.0` exact-row, `ndiff = 0`):** **`563.3 tok/s`** `C=32` / **`579.6`** `C=16` aggregate (256 tok/request, median of 14 / 6) |
| **2× Arc B50 / B60 / B70** | `32–64 GB` | Multi-GPU `--tp 2` (`XeBit4.9` / `XeBit6.1` Ultra / `XeBit8.6` Max) | **`256K` (`2× B50`), `768K` (`2× B60`), and `1M + Vision` (`2× B65/B70`) are `v0.5.0` fit calculations, not full-context speed receipts.** `2× B70` speed (`v0.8.1`, measured): **`143`** serial · **`256.0`** `1207` MTP `K=3` · **`222–315 tok/s`** DFlash-2 |

**Hugging Face Collections:**
- [Qwen4-35B-A3B (XeBit Tiers + PLE + DFlash-2 + Looped)](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f)
- [Qwen3.8-27B, Gemma-4-26B & Native Xe2 Models](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f)
- [vLLM-XPU & OpenVINO Arc Pro Models](https://huggingface.co/collections/SergiioB/vllm-xpu-and-openvino-intel-arc-pro-models-6b13db5f63edf4f3aaaaa725)

Want to split models across multiple PCs on a LAN or run on non-Battlemage / Windows hardware? See **[`docs/CASCADIA.md`](docs/CASCADIA.md)**.

---

## Install

### Linux (Native, Recommended)
Requires Intel Level-Zero GPU drivers (`intel-level-zero-gpu`, `libze1`, `libze-dev`), `cmake`, and `g++` (C++20).

```bash
git clone https://github.com/SergiioB/xe-serve.git
cd xe-serve
./install.sh --install-bin    # verifies SHA-256 kernel pack, builds & installs ~/.local/bin/xe-serve
xe-serve --list-devices
```

> **Tip (`RLIMIT_MEMLOCK`):** `xe-serve` runs out of the box even under default memlock limits (`mmap-fast` PLE). Raising `ulimit -l unlimited` (or `LimitMEMLOCK=infinity` in systemd) pins the full table in RAM for zero page faults.

### Docker (GHCR, Prebuilt Intel Level Zero Runtime)
Pull the official multi-stage container (Ubuntu 26.04 LTS + Intel Level Zero + all 75 Xe2 AOT & SPIR-V kernel binaries across 25 modules — zero Python, zero PyTorch):

```bash
docker pull ghcr.io/sergiiob/xe-serve:latest

docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:latest \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table /models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --host 0.0.0.0 --port 8000
```

### Windows & WSL2
- **Native Windows:** Not yet supported (`xe-serve` uses POSIX sockets, `mmap`, and Linux Level-Zero headers).
- **WSL2 (Ubuntu on Windows 11):** Experimental and dependent on Windows Intel GPU driver support; native Linux is the verified target.

---

## Quick Launch

### 1. Download a Model (`Qwen4-35B-A3B` example)
```bash
# For 24-32 GB cards (Arc Pro B60/B65/B70):
hf download SergiioB/Qwen4-35B-A3B-XeBit4.9 --local-dir ~/models/Qwen4-35B-A3B-XeBit4.9

# For 10-16 GB cards (Arc B570/B580/Pro B50):
hf download SergiioB/Qwen4-35B-A3B-XeBit4.3 --local-dir ~/models/Qwen4-35B-A3B-XeBit4.3

# Shared PLE table (choose 19.4 GiB INT8 or 9.54 GiB LM4 for low-RAM hosts):
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin --local-dir ~/models/Qwen4-35B-A3B-PLE

# Optional pinned third-party add-ons (SHA-256 verified):
xe-serve addon install dflash
xe-serve addon install loop
```

### 2. Start the Server
```bash
# 10-16 GB Arc (B570 / B580 / Pro B50) — auto MoE expert cache (add --moe-host-gb 4 on 16 GB RAM PCs)
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --moe-cache-slots auto --kv-quant int8 --max-seq 32768 --port 8000

# 1x Arc Pro B70 (32 GB) — resident XeBit4.9 + DFlash-2
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-seq 393216 --port 8000

# 2x Arc Pro B70 (64 GB) — 1M-capable fit configuration (v0.5.0 fit calculation, not a speed receipt)
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --tp 2 --max-seq 1048576 --port 8000
```

### 3. Connect Coding Harnesses Directly (`pi`, `droid`, `claude`, `codex`, ...)
```bash
xe-serve agent pi      --model ~/models/Qwen4-35B-A3B-XeBit4.9
xe-serve agent droid   --model ~/models/Qwen4-35B-A3B-XeBit4.9
xe-serve agent claude  --model ~/models/Qwen4-35B-A3B-XeBit4.9    # /v1/messages
xe-serve agent codex   --model ~/models/Qwen4-35B-A3B-XeBit4.9    # /v1/responses
xe-serve agent opencode                                           # reuse running server on :8000
xe-serve stop
```

---

## Essential Flags

| Category | Flag | Description |
|---|---|---|
| **Model & GPU** | `--model <dir>` | Checkpoint directory (auto-detects architecture & XeBit tier fail-closed) |
| | `--device <id>` / `--tp <N>` / `--pp <N\|auto>` | Single GPU, tensor parallelism, or VRAM-weighted pipeline parallelism (`--devices all`) |
| | `--max-seq <tokens>` | Context window (up to `1048576` on Qwen4) |
| | `--ngram-table <file>` | Shared Qwen4 PLE table (`ngram_int8_row128.bin` or `ngram_lm4_row128.bin`) |
| **Low-VRAM & KV** | `--moe-cache-slots <N\|auto\|off>` | Cache hot MoE experts in VRAM; stream misses from RAM or NVMe (`ndiff = 0`) |
| | `--moe-host-gb <GiB\|auto>` | Cap pinned host RAM tier (enables direct zero-bounce NVMe reads on 16 GB RAM PCs) |
| | `--kv-quant <bf16\|int8\|int4\|manifold_2b..5b>` | Quantize Qwen4 full-attention KV cache (`int8` halves KV VRAM; `int4` cuts KV VRAM `~3.4×`; exact Manifold values are `manifold_2b`, `manifold_3b`, `manifold_4b`, `manifold_5b`) |
| **Speed & Reasoning** | `--dflash [dir]` | Optional third-party lossless drafter: Qwen4 DFlash-2 (`--dflash-k 7`; on a single GPU, `--max-concurrent 2` shares target verification across two requests; auto-skips unused MTP weights) or Gemma-4 12B Dense DFlash (`dir` required). |
| | `--mtp-k <0..7>` | Native MTP draft depth (`0` = serial; cannot be combined with `--dflash`) |
| | `--loop [dir] --loop-depth 2\|3` | Optional experimental `Looped-Qwen4-35B-A3B` add-on |
| | `--reasoning-effort <tier>` | Native thinking tier: `off`, `low`, `high` (default), `xhigh`; aliases include `none`, `minimal`, `medium` (= `high`), `max`/`ultra` (= `xhigh`) (`--no-think` = `off`) |
| | `--thinking-token-budget <N>` | Hard cap on reasoning tokens before forcing `</think>` (`-1` unlimited, `0` disable; also via HTTP `thinking_token_budget` / Anthropic `thinking.budget_tokens`) |
| | `--vision <path>` / `--no-vision` | Toggle native Qwen4 Vision (`27L ViT`) |
| | `--vision-residency vram\|ram` | Keep the `851.8 MiB` ViT weights in VRAM (default) or in host RAM, copied through a `58.5 MiB` arena per image |
| **Serving** | `--serve` / `serve` | HTTP/SSE server (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/capabilities`) |
| | `--host` / `--port` | Bind address (default `127.0.0.1:8000`) |
| | `--max-concurrent <1..32>` | Concurrent request slots (Qwen4 scales up to `32` with pointer-table multi-slot decode) |
| | `--decode-steps-per-prefill <1..64>` | Decode steps interleaved per prefill chunk under concurrency (default `1`) |
| | `--prefix-cache-mb <N>` / `--no-prefix-cache` | Dynamic Hybrid Prefix Cache cap (`--no-prefix-cache` for strict bit-exact serving) |
| | `--api-key <key>` | Require Bearer / `x-api-key` auth (`XE_API_KEY` or `XE_SERVE_API_KEY`) |
| | `--idle-exit <duration>` | Auto-exit after idle period (e.g. `15m`, `900`) |
| | `--no-update-check` | Disable startup update check (`XE_NO_UPDATE_CHECK=1`, `DO_NOT_TRACK=1`, `CI`) |

---

## Stateful Responses

On `POST /v1/responses`, xe-serve defaults `store` to `false`. This is a deliberate deviation from OpenAI's default of `true`. Set `"store": true` on each turn you want to continue from. Use the final response's `id` as `previous_response_id` and send just the new input items. For streams, use the terminal event's `store` value to check whether the response was retained. Supply request-level options such as `instructions` and `tools` on each request.

An unavailable ID returns HTTP 404 with `previous_response_not_found`. This includes IDs from requests that omitted `store`, expired or evicted IDs, and IDs from before a server restart. Clients can replay the full history to seed a new chain. The model context window and HTTP body limit still apply. A continuation can read a retained ID with `store: false` and leave its own response unretained.

### Serving limits

| Flag | Environment variable | Default |
|---|---|---:|
| `--response-history-mb` | `XE_SERVE_RESPONSE_HISTORY_MB` | 512 MiB |
| `--response-history-max-responses` | `XE_SERVE_RESPONSE_HISTORY_MAX_RESPONSES` | 128 IDs |
| `--response-history-max-expanded-mb` | `XE_SERVE_RESPONSE_HISTORY_MAX_EXPANDED_MB` | 128 MiB per stateful request |
| `--response-history-in-flight-mb` | `XE_SERVE_RESPONSE_HISTORY_IN_FLIGHT_MB` | 1,024 MiB total |
| `--response-history-ttl` | `XE_SERVE_RESPONSE_HISTORY_TTL` | 3,600 seconds |
| `--vision-image-cache-mb` | `XE_SERVE_VISION_IMAGE_CACHE_MB` | 512 MiB of embeddings |

Set any history capacity to zero to disable history, set TTL to zero to disable expiration, or set the vision cache capacity to zero to disable embedding reuse while keeping vision available. Flags override the corresponding environment values. Invalid values stop startup. The server prints the effective limits and exposes aggregate occupancy, hits, misses, evictions, and rejections on `/metrics`.

The [CLI reference](docs/CLI-REFERENCE.md#stateful-responses) lists the accepted ranges for these settings.

The server uses up to `max(8, 4 × --max-concurrent)` HTTP workers. Before translating a stateful request, it reserves four times the estimated JSON size of the expanded input and current request options. That estimate includes headroom for chat translation, image decoding, and history pinned by the request. The reservation lasts through queueing and generation. For example, two stateful inputs at the default 128 MiB cap nearly fill the default 1,024 MiB workspace budget, even with eight workers. HTTP 413 `request_too_large` means the request exceeds a size limit. HTTP 503 `response_history_busy` means other requests currently hold the available budget. These are accounting limits. Request parsing, stateless requests, unrelated caches, and backend allocations also affect process RSS.

### Privacy and lifetime

Responses history is single-tenant. All callers of the same server instance share the response-ID namespace, including callers using the same API key. Treat response IDs as sensitive. The history store holds input items and generated output items in memory only, including text, reasoning items, tool calls and results, and inline image JSON. It does not write those items to disk or log them. Restarting clears the store.

TTL starts when a response is retained. Expiring or evicting an ID removes its lookup entry. Input items can remain available through a newer stored response in the same chain or a request already in flight. The prefix cache and vision embedding cache have separate controls and lifetimes.

## Documentation & Community

- **[`docs/CLI-REFERENCE.md`](docs/CLI-REFERENCE.md)** — Complete user-facing command-line flags, subcommands, defaults, accepted values, and supported environment variables.
- **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)** — Card-by-card launch commands (`B570 -> B70` & `16 GB RAM`), honest claim boundaries, and how to submit native benchmarks.
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Verified quiet-host performance tables, depth sweeps, and community receipts.
- **[`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)** — XeBit quantization ladder, GPU picker, and BF16-ref KL measurements.
- **[`docs/QUANTIZING-MODELS.md`](docs/QUANTIZING-MODELS.md)** — End-to-end quantization, PLE export, Vision bundling, and SHA-256 verification (`tools/`).
- **[`docs/DRAFTING-ARCHITECTURE.md`](docs/DRAFTING-ARCHITECTURE.md)** — Speculative decoding & Xe2 kernel design notes.
- **[`docs/CASCADIA.md`](docs/CASCADIA.md)** — Open-source `labscommunity/cascadia` LAN/cross-machine route guide.
- **[`CHANGELOG.md`](CHANGELOG.md)** — Full version history, per-release upgrade guides, and contributor credits.
- **[Discord](https://discord.gg/VvJ5urCfva)** — Discussion, native Intel Arc benchmark sharing, and contributor coordination.
- **[Report Native Benchmarks](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)** — Have a B570, B580, Pro B50, Pro B60, or B65? Share your real numbers.

---

## License and attribution

`xe-serve` is licensed under the [Apache License 2.0](LICENSE). You may use, modify, and redistribute it, including commercially.

1. **Keep the [`NOTICE`](NOTICE) text.** If you distribute a derivative work, Apache-2.0 section 4(d) requires you to carry the attribution notices from `NOTICE` (a `NOTICE` file, your documentation, or a display in your product) and to keep the copyright and license headers in the source files you reuse.
2. **Say what you changed.** Section 4(b) asks for prominent notices on files you modified.
3. **Cite it.** Use [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button) when you reference `xe-serve` in a paper, post, or benchmark: `SergiioB and xe-serve contributors, xe-serve, https://github.com/SergiioB/xe-serve`.

Every source file under `src/`, `kernels/`, `tests/`, and `tools/` carries an `SPDX-License-Identifier: Apache-2.0` header; `tests/audit_static.py` fails when one is missing.
