# Changelog

All notable changes to `xe-serve` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Planned for v0.6.0
- Host-RAM MoE layer split (`--moe-host-layers`) for single-card `1× Arc B570 (10 GB)` and `1× Arc B580 (12 GB)` 35B MoE serving.
- Async GPU→GPU Tier-2 snapshot staging + post-`[DONE]` `d2h` drain (#3).
- LoopCD-Hidden (`--loop-cd-omega`) & looped speculative acceptance calibration (#8).
- `GET /metrics` (Prometheus), `POST /tokenize` & `/detokenize`, `presence_penalty`/`min_p`, structured outputs (`json_schema`), HTTP/1.1 keep-alive + bounded worker pool, and dynamic/paged KV pool (#5).
- IGC `26.35/26.40` `bmg_g21` register-pressure tuning for `qwen4_qsa_xmx_prefill` (#3).

---

## [0.5.0] - 2026-12-05

### Added
- **4-Tier Opus-Audited Qwen4-35B-A3B W8A16 INT8 Ladder (`XeBit4.3`, `XeBit4.9`, `XeBit6.1`, `XeBit8.6`)** + unified shared PLE repository (`SergiioB/Qwen4-35B-A3B-PLE`, 19.4 GiB INT8 + 9.54 GiB LM4):
  - New 0-spill W8A16 coalesced VNNI INT8 kernels (`kernels/qwen4_i8_tiers.cl`, 19/19 AOT modules 0-spill on `bmg_g21` & `bmg_g31`), hardware `intel_sub_group_2d_block_read_16b_8r16x2c` for `M=2..16`, and 3 fused Had128 paths (`-120` launches/step).
  - **Per-row W8A16 `lm_head`** (`qwen4_i8_lm_head_row_w8a16`): keeps activations in lossless BF16 while sharing standard per-row INT8 VNNI weights (`-84%` RMSE vs W8A8 `actq8`, `0` extra VRAM, `100%` DFlash-2 compatible).
  - Runtime-faithful `4,096`-token KL / Top-1 / Top-5 / Top-10 vs BF16 reference (`--eval-seq-logits`, 1,000-resample paired bootstrap 95% CIs):
    - **`XeBit4.3` Compact** (`16.24 GiB` VRAM): WT2 KL `0.1165` (`85.5% / 98.9% / 99.5%`), Code KL `0.1915` (`90.6% / 98.7% / 99.4%`)
    - **`XeBit4.9` Standard** (`18.74 GiB` VRAM, recommended): WT2 KL `0.0749` (`88.1% / 99.5% / 99.8%`), Code KL `0.1351` (`91.9% / 99.4% / 99.8%`), `221.5 tok/s` MTP-2 / `214.8 tok/s` DFlash-2 (`2× B70 TP=2`, `ndiff=0`)
    - **`XeBit6.1` Ultra** (`23.66 GiB` VRAM): WT2 KL `0.0660` (`89.5% / 99.3% / 99.7%`), Code KL `0.1208` (`92.6% / 99.2% / 99.6%`), fits **`1M + Vision`** on `2× B65/B70`
    - **`XeBit8.6` Max** (`33.58 GiB` VRAM, `TP=2`): WT2 KL `0.0455` (`0.0318` / `99.95%` Top-10 with `--bf16-head`), Code KL `0.0930` (`0.0683` / `94.3%` Top-1 with `--bf16-head`), fits **`896K`** on `2× B65/B70`
- **Native Qwen4 Vision (`--vision` / `--no-vision`)**: 27-layer BF16 ViT + merger in native Level Zero (`kernels/qwen4_vision.cl`, `851.8 MiB` bundled `qwen4_vision.safetensors` inside every tier), OpenAI `image_url` & Anthropic `image` blocks, and live-verified two-different-images same-text prefix-cache isolation.
- **Native Multi-Protocol APIs**: `POST /v1/messages` + `POST /v1/messages/count_tokens` (Anthropic Messages API for Claude Code), `POST /v1/responses` (OpenAI Responses API for Codex), `GET /v1/capabilities`, `GET /v1/models/<id>`, and `max_model_len` on `GET /v1/models`.
- **Hardware-Cap Simulation & Smaller-GPU Controls (`--vram-cap <GiB>`, `--no-mtp`)**: Hard Level-Zero allocator cap (`--vram-cap`) used to verify `1× B60` (`224K` Compact / `112K` Standard / `256K` Compact `--no-mtp`), `2× B580` (`128K` Compact `--no-mtp`), and `2× B50` (`256K` Standard) before release.
- **Experimental Recurrent-Depth Looping (`--loop <dir> --loop-depth 1|2|3`)** (`kernels/qwen4_loop.cl`, Issue #8): Opt-in runtime for `sliderforthewin/Looped-Qwen4-35B-A3B` (`+22.8 MiB` VRAM, 0-spill). Honest claim boundary: 4,096-token WT2/Code KL deltas vs `T=1` are within benchmark noise; `T=1` stays default.
- **HTTP / Serving Hardening**: `--api-key` / `XE_SERVE_API_KEY`, `--max-body-mb <N>` (default raised `16 MiB → 64 MiB` for Vision & 256K+ prompts), `--host localhost` / `getaddrinfo()` binding, 5s SSE `: keep-alive` & Anthropic `ping` during cold prefills, and `POLLRDHUP` prefill disconnect abort.
- **Tier-2 Prefix-Cache Upgrades**: `Tier2CheckpointPlan` (64-row natural boundary alignment + system+tools boundary mid-prompt snapshots) and clamped `Qwen4DFlash2Drafter::capture_kv_snapshot()` (`min(valid_tokens, ring_cap_)`).

### Community Credits
Huge thanks to everyone who contributed real hardware receipts, bug reports, and architecture feedback for `v0.5.0`:
- **`@jds1-ai`** (#3): `1×` & `2× Arc Pro B60` (`bmg_g21`) receipts + Tier-2 prefix-cache boundary & DFlash KV snapshot diagnostics.
- **`@maxious`** (#3, `vllm-hf-int4-g16-xpu#21`): `2× Arc Pro B60` TP=2 validation (`142.3 / 211.1 tok/s`) and IGC `bmg_g21` spill diagnostics.
- **`@timnevits`** (#7): First `1× Arc Pro B65` (`bmg_g31`, 32 GB) 262K validation sweep (`115.3 / 156.2 tok/s`, `15/15` retrieval).
- **`@Danmoreng`** (#5): Static audit items, HTTP API parity quick wins (`--max-body-mb`, `max_model_len`, `--host localhost`), and `v0.6.0` serving roadmap proposals.
- **`@CDC6600`** (#8): `Looped-Qwen4-35B-A3B` recurrent-depth feature proposal & architecture notes.
- **`@VisorDTE`** (`vllm-hf-int4-g16-xpu#15`) & **`@Captain-Tripps`** (`vllm-hf-int4-g16-xpu#8`): `1× Arc Pro B50 (16 GB)` hardware report and `4× B70` multi-GPU Level Zero exchange guardrails.
- Upstream/community artifacts: **`RadixArk`** (`Qwen4-35B-A3B-Dflash2`) and **`sliderforthewin`** (`Looped-Qwen4-35B-A3B`).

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
