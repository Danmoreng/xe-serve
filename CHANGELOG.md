# Changelog

All notable changes to `xe-serve` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added
- `--moe-cache-policy global|per-layer` (env `XE_MOE_CACHE_POLICY`, default `global`) for the experimental `--moe-cache-slots` expert cache. `global` keeps one slot pool for every layer that shares an expert shape, so decode evicts the least recently used expert of any layer. `per-layer` keeps the previous layout. Prefill stays per-layer in both. `--moe-cache-slots N` now counts slots per layer-equivalent (S = N × layers); `auto` spends all free VRAM.
- Start-up canary for expert slabs above 4 GiB: the real decode, verify and prefill kernels must read an expert at the top of the slab bit-identically to the bottom, otherwise the layers are regrouped into slabs below 4 GiB (`XE_MOE_FORCE_LAYER_GROUPS=1` forces the fallback). A slab larger than the device's `maxMemAllocSize` is refused with a cache-specific message.
- Expert-cache prefill copies run on the copy engine one wave ahead of the compute list, ordered by per-wave events (the copy engine waits for the last wave that still reads a victim slot; the compute list waits for the wave's last copy). `XE_MOE_DEBUG=1` drains both engines after every wave as a serialised control run. `L0Runtime` now exposes the event API (`init_copy_engine(n)`, `copy_event`, `h2d_bcs`, `bcs_wait`, `ccs_wait`, `ccs_barrier_signal`, `event_host_reset`) in place of `bcs_begin` / `wait_bcs_on_ccs`.

- `--moe-host-gb <GiB|auto>` (env `XE_MOE_HOST_GB`, default `auto`) sizes the pinned host RAM of the expert cache. `auto` keeps the full routed set when MemAvailable covers it plus 4 GiB, otherwise all the RAM that is free. A smaller value caps tier 2, an LRU of whole experts in pinned RAM filled by decode misses; a missing expert is read from the checkpoint shards (tier 3) by an 8-thread pread pool, with O_DIRECT where the file system and the pinned memory allow it (probe: direct, else an aligned bounce buffer, else buffered preads). Prefill misses use a bounce ring and never enter tier 2. Fails closed below 320 host experts. Output is bit-exact against the full mirror.
- With the cache on, `--ngram-residency auto` keeps the PLE n-gram table in RAM only when MemAvailable covers the table, the routed-expert mirror and 8 GiB; otherwise the table runs from NVMe so the experts get the RAM.

### Docs
- New [`docs/CASCADIA.md`](docs/CASCADIA.md): when to use open-source Cascadia (`labscommunity/cascadia`) with `xe-serve` and when not to, a route flowchart, which files the two engines share (`tokenizer.json`, `chat_template.jinja`, the `ngram_int8_row128.bin` PLE table) and which they do not (weights, KV and prefix caches), a LAN-only security note, and the planned Cascadia-side `--engine xe-serve` adapter with its 3 Cascadia-side fixes.
- README: new "Model too big for your card?" section and a docs link to `docs/CASCADIA.md`.
- The single-card low-VRAM route in README, `docs/QUANTIZATION-TIERS.md` and the plan below now names the experimental `--moe-cache-slots auto` instead of `--moe-host-layers`.

### Planned for v0.6.0
- Host-RAM MoE expert cache (`--moe-cache-slots auto`) for single-card `1× Arc B570 (10 GB)`, `1× Arc B580 (12 GB)` and `1× Arc Pro B50 (16 GB)` 35B MoE serving with ≥32 GB host RAM.
- Async GPU→GPU Tier-2 snapshot staging + post-`[DONE]` `d2h` drain (#3).
- LoopCD-Hidden (`--loop-cd-omega`) & looped speculative acceptance calibration (#8).
- Dynamic/paged KV pool (#5).
- IGC `26.35/26.40` `bmg_g21` register-pressure tuning for `qwen4_qsa_xmx_prefill` (#3).

---

## [0.5.0] - 2026-12-05

> **Upgrading from `v0.4.x`?** Follow [`docs/AGENT-UPGRADE-v0.5.0.md`](docs/AGENT-UPGRADE-v0.5.0.md) (mandatory `bash kernels/build_all.sh` kernel pack rebuild + 60-second verification checklist).

### Added
- **4-Tier Verified Qwen4-35B-A3B W8A16 INT8 Ladder (`XeBit4.3`, `XeBit4.9`, `XeBit6.1`, `XeBit8.6`)** + unified shared PLE repository ([`SergiioB/Qwen4-35B-A3B-PLE`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE), `19.4 GiB` INT8 + `9.54 GiB` LM4):
  - New 0-spill W8A16 coalesced VNNI INT8 kernels (`kernels/qwen4_i8_tiers.cl`, 19/19 AOT modules 0-spill on `bmg_g21` & `bmg_g31`), hardware `intel_sub_group_2d_block_read_16b_8r16x2c` for `M=2..16`, and 3 fused Had128 paths (`-120` launches/step).
  - **Lossless W8A16 VNNI Hyper-Connections (HC) & Per-Row W8A16 `lm_head` by default** (`qwen4_i8_lm_head_row_w8a16`): keeps activations in BF16 against per-row INT8 VNNI weights (`-84%` RMSE vs W8A8 `actq8`, `0` extra VRAM, `100%` DFlash-2 compatible; legacy `--bf16-head` and `--bf16-hc` flags remain available).
  - Runtime-faithful `--eval-seq-logits` mean KL & Top-1 / Top-5 / Top-10 on **`n = 2,048 (4×512 windows)` per domain** (`4,096` tokens total across WikiText-2 + Code) vs unquantized **BF16 gold reference** (not directly comparable across different eval harnesses):
    - **`XeBit4.3` Compact** (`16.24 GiB` weight VRAM, `16.98 GiB` @ 12K): WT2 KL `0.11106` (`85.99% / 98.93% / 99.56%`), Code KL `0.18396` (`90.82% / 98.73% / 99.37%`)
    - **`XeBit4.9` Standard** (`18.74 GiB` weight VRAM, `19.48 GiB` @ 12K `TP=1` / `10.44 GiB/GPU` `TP=2`, recommended): WT2 KL `0.06581` (`89.16% / 99.66% / 99.95%`), Code KL `0.11622` (`92.58% / 99.46% / 99.76%`)
    - **`XeBit6.1` Ultra** (`23.66 GiB` weight VRAM, `24.40 GiB` @ 12K): WT2 KL `0.05206` (`90.53% / 99.71% / 99.90%`), Code KL `0.10755` (`92.38% / 99.56% / 99.76%`), fits **`1M + Vision`** on `2× B65/B70`
    - **`XeBit8.6` Max** (`32.22 GiB` weight VRAM `TP=2`, `17.84 GiB/GPU` @ 12K): WT2 KL `0.03194` (`91.55% / 99.80% / 99.95%`), Code KL `0.06848` (`94.09% / 99.51% / 99.85%`), fits **`896K`** on `2× B65/B70`
- **Turbo Kernel & Systems Pack (Waves 1, 2A, 2B)**:
  - `mmap-fast` PLE startup (`~6.86s` cold CLI load on `XeBit4.9 TP=1` without `mlock` rlimit; probes `mlock()` before `MADV_HUGEPAGE` to avoid Linux 7.0 THP collapse), persistent 8-thread `NgramWorkerPool` (`0.76 ms → 0.06–0.07 ms`, `11×`), and 32 pre-recorded Level-Zero replay graphs (`warmup_graphs` in `~37 ms`).
  - `2.2–2.6×` Prefill Pack: auto `prefill_chunk=2048` (`+0.43 GiB` arena), `tile128` MoE prefill (`qwen4_moe_w4a8_dpas_tile128_bf16`, `qwen4_i8_moe_prefill_tile128`), fused SLM MoE bucketing (`qwen4_moe_bucket_slm`), native W8A8 INT8 DPAS dense prefill (`qwen4_i8_row_w8a8_prefill`, opt-out `XE_I8_PREFILL_BF16=1`), 128-GRF 0-spill `qwen4_qsa_sparse_attn_stage1`, `routed_grp_x4` for INT8-shared tiers, and `TP=2` standalone `M > 1` all-reduce.
  - **Quiet-host `n=3` verified speeds** (`1×`/`2× Arc Pro B70`, `--max-seq 12288`, `chunk=2048`, `--no-vision`, `--no-prefix-cache`, warm `n=3` median, prompts: Python A* `54/512` `0K`, `1,999/16` `2K`, `8,075/128` `8K`, all 5 configs `96/96` bit-exact `Serial == MTP-2 == DFlash-2`, `ndiff = 0`):
    - **`2K / 8K` Prefill:** up to **`7,728.6 / 6,419.8 tok/s`** (`1× B70`, `XeBit4.9`) and **`8,642.6 / 7,775.0 tok/s`** (`2× B70 TP=2`, `XeBit4.9`); `XeBit8.6 TP=2` reaches `7,943.1 / 7,253.2 tok/s`.
    - **Serial `0K` (`8K`) Decode:** **`116.93 tok/s`** (`106.08`) on `1× B70 XeBit4.9` (`115.59` `XeBit4.3`, `114.12` `XeBit6.1`) and **`140.64 tok/s`** (`124.84`) on `2× B70 TP=2 XeBit4.9` (`134.40` on `XeBit8.6`).
    - **DFlash-K7 `0K` (`8K`) Decode:** **`199.23–224.67 tok/s`** on `1× B70` (`224.67` `XeBit4.3`, `199.23` `XeBit4.9`, `197.83` `XeBit6.1`) and **`218.20–221.87 tok/s`** on `2× B70 TP=2` (`221.87` `XeBit4.9`, `218.20` `XeBit8.6`).
    - **Looped `T=3` (`XeBit4.9`, `1× B70 TP=1`, `54/512`):** **`60.19 tok/s`** Serial / **`123.90 tok/s`** DFlash-K7 (`695.7 tok/s` prefill, `ndiff = 0`).
- **First-Class Add-On Manager (`xe-serve addon list | install | path | remove`)**: Pinned commit + SHA-256 verification for optional third-party add-ons (`dflash`, `loop`), plus fixed bare `--dflash --dflash-k 7` CLI resolution. Upstream `RadixArk/Qwen4-35B-A3B-Dflash2` declares no license file, is strictly an optional third-party add-on, and is **not bundled** with `xe-serve`.
- **Native Qwen4 Vision (`--vision` / `--no-vision`)**: 27-layer BF16 ViT + merger in native Level Zero (`kernels/qwen4_vision.cl`, `851.8 MiB` bundled `qwen4_vision.safetensors` inside every tier), OpenAI `image_url` & Anthropic `image` blocks, and live-verified two-different-images same-text prefix-cache isolation.
- **Native Multi-Protocol APIs & Agent Launcher**: `POST /v1/messages` + `POST /v1/messages/count_tokens` (Anthropic Messages API), `POST /v1/responses` (OpenAI Responses API), `GET /v1/capabilities`, `GET /v1/models/<id>`, `max_model_len` on `GET /v1/models`, and `xe-serve agent <harness>` / `env` / `stop`.
- **Hardware-Cap Simulation & Smaller-GPU Controls (`--vram-cap <GiB>`, `--no-mtp`)**: Hard Level-Zero allocator cap (`--vram-cap`) used to verify `1× B60` (`224K` Compact / `112K` Standard / `256K` Compact `--no-mtp`), `2× B580` (`128K` Compact `--no-mtp`), and `2× B50` (`256K` Standard) before release.
- **Experimental Recurrent-Depth Looping (`--loop [--loop-depth 1|2|3]`)** (`kernels/qwen4_loop.cl`, Issue `#8`): Opt-in third-party add-on runtime for `sliderforthewin/Looped-Qwen4-35B-A3B` (MIT). Exact VRAM overhead for `T=3` on `TP=1`: **`+0.2 GiB weights/buffers + 16.5 KiB/tok` KV** (`+2.27 GiB` at `128K`). Bit-exact with `--dflash` (`ndiff = 0`); `T=1` stays default.
- **HTTP / Serving, Observability & CLI Upgrades (Community PRs `#10`, `#13`, `#15`–`#21` + Issue `#22`)**:
  - **API key authentication (PR `#21`, `@vogeligor-oss`):** `--api-key <key>` / `XE_API_KEY` (with `XE_SERVE_API_KEY` alias), constant-time comparison, `WWW-Authenticate: Bearer` on `401`, fail-closed empty/whitespace key checks, non-loopback `[WARNING]`, and `tests/test_http_auth.py`.
  - **Sampling penalties & `min_p` (PR `#15`, `@Danmoreng`; Issue `#11`, `@onzaro`):** Full `min_p`, `presence_penalty`, `frequency_penalty`, and `repetition_penalty` in CLI & HTTP (including speculative verification history); `typical_p != 1.0` stays fail-closed HTTP `400`.
  - **Structured JSON outputs (PR `#16`, `@Danmoreng`):** `response_format` for `json_object` and `json_schema` with reasoning-to-JSON handoff across `/v1/chat/completions`, `/v1/completions`, and `/v1/responses`.
  - **Offline checkpoint inspection & Gemma 4 tool calling (PR `#17`, `@Danmoreng`):** `xe-serve inspect <model_dir> [--verify-sha256] [--json]` (recognizing `v0.5.0` W8A16 `.i8_weight`/`.i8_scale` tensors) and Gemma 4 OpenAI tool calling.
  - **Prometheus `/metrics`, `/tokenize`, `/detokenize` & `logprobs` (PR `#18`, `@Danmoreng`):** `GET /metrics` (`xe_serve_*` counters & gauges), `POST /tokenize` & `/detokenize` (`skip_special_tokens`), token-ID array prompts on `/v1/completions`, and full-vocabulary `logprobs` / `top_logprobs`.
  - **HTTP/1.1 keep-alive, bounded worker pool & streaming heartbeats (PR `#19`, `@Danmoreng`; Issue `#14`, `@onzaro`):** Persistent HTTP/1.1 connections, bounded worker pool, disconnect-aware GPU request gating, and configurable `--sse-keep-alive-interval <N>` (default `30s`, `0` disables) emitting `: keep-alive` (OpenAI/Responses) and `event: ping` (Anthropic `/v1/messages`).
  - **Exact-repeat prefix restore, CLI chat REPL & JSON config (PR `#20`, `@Danmoreng`):** Last-1 prefix checkpointing for exact repeats, `xe-serve repl` interactive multi-turn CLI, and `--config <file.json>` (CLI flags override config).
  - **Pre-capture host prefix snapshot budgeting & parity suite (PR `#10`, `@hnasheralneam`; PR `#13`, `@harpsychord`):** Checks exact snapshot byte payload before GPU→Host D2H copy, clamps `--prefix-cache-mb` to available host RAM, adds `tests/test_prefix_cache_parity.py`, plus `Tier2CheckpointPlan` 64-row boundary alignment and clamped `Qwen4DFlash2Drafter::capture_kv_snapshot()`.
  - **`--max-body-mb <N>`** (default raised `16 MiB → 64 MiB` for Vision & 256K+ prompts), `--host localhost` / `getaddrinfo()` binding, and clearer `install.sh` fallback message for IGC 0-spill gate failures such as IGC `2.42.6` (Issue `#22`, `@vogeligor-oss`).

### Community Credits
Huge thanks to everyone who contributed real hardware receipts, bug reports, tests, and architecture feedback for `v0.5.0`:
- **`@jds1-ai`** (`#2`, `#3`, `#6`): `1×` & `2× Arc Pro B60` (`bmg_g21`) receipts + `RLIMIT_MEMLOCK`, Tier-2 prefix-cache boundary & DFlash KV snapshot diagnostics.
- **`@maxious`** (`#3`, `vllm-hf-int4-g16-xpu#21`): `2× Arc Pro B60` `TP=2` validation (`142.3 / 211.1 tok/s`) and IGC `bmg_g21` spill diagnostics.
- **`@timnevits`** (`#7`): First `1× Arc Pro B65` (`bmg_g31`, 32 GB) `262K` validation sweep (`115.3 / 156.2 tok/s`, `15/15` retrieval) and `v0.4.2` 32K hybrid prefix-cache receipt (`10,410.7 ms → 61.3 ms` ~170× immediate, `153.2 ms` ~68× revisit, `15/15` byte-identical + `6/6` exact code revisits).
- **`@Danmoreng`** (`#5`, PRs `#15`–`#20`): Sampling penalties & `min_p`, JSON structured outputs, `xe-serve inspect` & Gemma 4 tool calling, Prometheus `/metrics` + `/tokenize`/`/detokenize` + `logprobs`, HTTP/1.1 keep-alive & bounded worker pool, exact-repeat prefix restore, CLI REPL & `--config`.
- **`@CDC6600`** (`#8`): `Looped-Qwen4-35B-A3B` recurrent-depth feature proposal & architecture notes.
- **`@VisorDTE`** (`vllm-hf-int4-g16-xpu#15`) & **`@Captain-Tripps`** (`vllm-hf-int4-g16-xpu#8`): `1× Arc Pro B50 (16 GB)` hardware report and `4× B70` multi-GPU Level-Zero exchange guardrails.
- **`@onzaro`** (`#11`, `#14`): Fail-closed `min_p`/`typical_p` validation and streaming heartbeat reports across queue-wait, prefill, and tool-call buffering.
- **`@hnasheralneam`** (`#9`, PR `#10`/`#12`): Qwen4 host RAM startup accounting, bounded prefix-cache snapshots, and metrics proposals.
- **`@harpsychord`** (PR `#13`): Dynamic hybrid prefix-cache bit-exactness test suite and verification feedback.
- **`@vogeligor-oss`** (PR `#21`, Issue `#22`): Constant-time `--api-key` / `XE_API_KEY` authentication with `tests/test_http_auth.py` and IGC `2.42.6` (`ocloc 26.40`) 0-spill diagnostics + `install.sh` notice.
- Upstream/community artifacts: **`RadixArk`** (`Qwen4-35B-A3B-Dflash2`, optional third-party add-on with no license file, not bundled) and **`@jasontitus` (`sliderforthewin`)** (`Looped-Qwen4-35B-A3B`, MIT).

---

## [0.4.2] - 2026-12-05

### Added
- **Dynamic Hybrid Prefix Caching** (`src/qwen4_prefix_cache.hpp`, enabled by default; `--prefix-cache-mb N`, `--no-prefix-cache`):
  - **Tier 1 (zero-copy GPU slot reuse):** In-place rollback & suffix prefill across GDN `S_state` + `conv_ring`, PLE ring, QSA KV + indexer pool, MTP KV, and DFlash-2 KV.
  - **Tier 2 (host-RAM LRU hybrid snapshots):** Automatic budget `min(4096 MiB, 25% MemAvailable)` when `>= 8 GiB` host RAM is free (`0` otherwise), supporting multi-turn switching, `TP=2`, `--max-concurrent`, MTP, and DFlash-2.
  - Reports OpenAI `usage.prompt_tokens_details.cached_tokens`.
  - Measured on `1× Arc Pro B70` (`Qwen4-35B-A3B-XeBit4`): **12K TTFT** `1,917.7 ms → 38.6 ms` (**49.6×** Tier-1 / **49.4×** Tier-2); **32K TTFT** `5,685.1 ms → 41.4 ms` (**137.5×** Tier-1 / **140.5×** Tier-2); **2× B70 TP=2 + DFlash-2 @ 32K** `4,774.6 ms → 39.6 ms` (**120.5×**, `393.5 tok/s` decode). Chunk-aligned Tier-2 restore verified **100% bit-exact** vs cold prefill.
- **Non-blocking startup update banner** (`src/update_check.hpp`, `--no-update-check` / `XE_NO_UPDATE_CHECK=1`): 24h-cached async release check on `serve` startup (zero latency impact, no telemetry).

### Fixed
- **Low `RLIMIT_MEMLOCK` hardening** (`src/qwen4_ngram.hpp`, Issue #6 reported by `@jds1-ai`): Opportunistically raises soft `RLIMIT_MEMLOCK` to hard limit, falls back to 2 MiB-aligned partial `mlock()` (reserving 64 MiB headroom for Level-Zero USM pinning), and emits an actionable `[WARNING]` with `prlimit` / `ulimit` / systemd `LimitMEMLOCK` instructions when locked memory is constrained.

---

## [0.4.1] - 2026-12-05

### Added
- **`--bf16-head` CLI flag**: Keeps `lm_head` in BF16 instead of runtime INT8 (`107.2 tok/s` serial on `1× B70`, `< 0.0003` KL delta vs default INT8 head).
- **Arc Pro B60 (`bmg_g21`) community benchmark receipts** (Issue #3, `@jds1-ai`) and precision / `XeBit4` vs `BF16` vs `UD-Q4_K_XL` disclosures in `README.md`.

### Fixed
- **Multi-GPU TP PLE format probe** (Issue #5, `@Danmoreng`): `Qwen4NgramTable::peek_format()` correctly detects `INT4_HAD128_ROW128` across `TP>1` ranks so Hadamard folding stays enabled.
- **Qwen4 `bias_corr` loader support** across all 6 loaders (applied on rank 0 only before row-parallel all-reduce).
- **Qwen3 per-module `had_block`/`bits` fail-closed validation** (Issue #5, `@Danmoreng`).
- **Fail-closed HTTP 400** on non-default `presence_penalty`, `frequency_penalty`, or `repetition_penalty` (default `0` / `1.0` returns `200`).

---

## [0.4.0] - 2026-12-05

### Added
- **DFlash-2 Ultra Drafting** (`2.60 ms → 1.38 ms` per draft round): L0-graphed `propose` and INT8 `ingest`, dedicated 15th kernel module (`qwen4_dflash2_decode128`), and `64K+4K` LRU Compact Head (`--dflash`).
- **BF16 XMX Dense Projections (`M=1..16`)**, **2.14× Fast GDN + Conv (`M≤8`)**, **Fused Router Top-8 + MoE `group_m8`**, and **Async Speculative Commit**.
- **Confidence-Calibrated Adaptive K** (`src/qwen4_adaptive_k.hpp`): Pre-draw `max(q_probs)` stopping rule verified unbiased (`chi2/df = 0.928`, 33/33 CPU tests).

### Fixed
- Sampler temperature / `top_k` edge-case fixes (`B1`/`B2`), preserving `8/8` bit-exact greedy parity (`TP=1` & `TP=2`), bit-exact `R3` logit parity (`max_abs=0.000`), and `15/15` 0-spill AOT binaries across `bmg_g21` and `bmg_g31`.

---

## [0.3.4] - 2026-12-04

### Fixed
- **QSA indexer pool ordering fix** (#4) for long-context retrieval accuracy.
- vLLM-compatible MTP norm/shift defaults and full-head DFlash-2 default.

---

## [0.3.3] - 2026-12-04

### Added
- **Native OpenAI tool calling** (JSON + SSE streaming, parallel calls, `tool_choice`, Qwen4 & ChatML templates).

---

## [0.3.2] - 2026-12-04

### Added
- **Qwen4 DFlash-2 Turbo (`--dflash`)** speculative decoding support.

### Fixed
- Async H2D DMA lifetime safety fixes and 142/142 session/injection/TSan hardening suite.

---

## [0.3.1] - 2026-12-04

### Fixed
- Deep stability audit fixes: full-vocab GPU Top-K, per-slot Level-Zero command-list graphs, and TP/HTTP/NVMe hardening.

---

## [0.3.0] - 2026-12-04

### Added
- **Native `Qwen4-35B-A3B` Xe2 engine** (`XeBit4`, `XeBit3.6m`, `XeBit3`), `--tp N` multi-GPU tensor parallelism, and `--max-concurrent` batched serving.
- Low-RAM auto NVMe PLE residency and **LM4** (`9.54 GiB`) compressed PLE format (`tools/convert_ngram_lm4.py`).
- Cross-IGC 0-spill kernel builds (`bmg_g21` + `bmg_g31` + `.spv`) and QSA XMX prefill fix.

---

## [0.2.0] - 2026-12-03

### Added
- Native **XeBit3 / XeBit3.6m**, **DFlash-2**, XMX verify kernels, Leviathan/Chen DSpark speculative sampling, GPU Top-K, and `./install.sh` automated installer.

---

## [0.1.0] - 2026-12-02

### Added
- Initial release of `xe-serve`: standalone C++20 Level-Zero Xe2 inference engine for Intel Arc Pro B50 / B60 / B70 GPUs.
