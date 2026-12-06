# `xe-serve v0.5.0` Agent & Operator Upgrade Guide

> Fast-path upgrade, behavioral delta, and 60-second verification guide for coding agents and operators upgrading from `v0.4.x` to `v0.5.0`.

---

## 1. TL;DR Upgrade Checklist (3 Commands + Static Audit)

Run from the `xe-serve` repository root:

```bash
git pull
bash kernels/build_all.sh        # MANDATORY: recompiles all 19 AOT (bmg_g21/bmg_g31) + SPIR-V kernel packs
cmake --build build -j           # rebuilds build/xe-serve (C++20 Release)
python3 tests/audit_static.py    # 6/6 static, kernel ABI, -Wall/-Wextra, DMA & public-hygiene gates
```

> **Why `bash kernels/build_all.sh` is MANDATORY (do not skip):**
> `v0.5.0` introduces new AOT kernel symbols — including `qwen4_i8_row_w8a8_prefill`, `qwen4_moe_w4a8_dpas_tile128_bf16`, `qwen4_i8_moe_prefill_tile128`, `qwen4_moe_bucket_slm`, `qwen4_moe_x4_down_red_prerot_grp_routed`, and the 128-GRF `qwen4_qsa_sparse_attn_stage1`. Running a `v0.5.0` binary against stale `v0.4.x` `.bin` files will fail kernel symbol lookup at model load.
>
> No local `ocloc`? Run `./install.sh --install-bin` instead — it detects the `kernels/.src_sha256` change and pulls the SHA-256-verified `v0.5.0` prebuilt kernel pack automatically, builds `build/xe-serve`, and updates `~/.local/bin/xe-serve`.

---

## 2. What Improved in `v0.5.0`

### 2.1 Lossless W8A16 Hyper-Connections & Per-Row W8A16 `lm_head` (Default)

- **Lossless W8A16 VNNI Hyper-Connections (HC) by default:** Compresses Hyper-Connections at load time with **0 extra VRAM**, eliminating the runtime-vs-simulation KL gap. Legacy BF16 HC remains available via `--bf16-hc` (sets `XE_BF16_HC=1`).
- **Per-row W8A16 `lm_head` by default:** Keeps activations in BF16 against per-row INT8 VNNI weights (`-84%` RMSE vs W8A8 `actq8`, `0` extra VRAM, `100%` DFlash-2 compatible). Legacy BF16 head remains available via `--bf16-head`.

### 2.2 4-Tier `Qwen4-35B-A3B` XeBit Matrix (Verified Quiet-Host `n=3`)

All four tiers share **one** PLE table ([`SergiioB/Qwen4-35B-A3B-PLE`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE)) and bundle `qwen4_vision.safetensors` (`851.8 MiB`) inside each checkpoint.

- **Hugging Face Collection:** [`SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f`](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f)
- **Reproduce / Build Checkpoints from BF16:** [`docs/QUANTIZING-MODELS.md`](QUANTIZING-MODELS.md) + [`tools/`](../tools/)

| Tier (Placement) | Rung | Weight VRAM (`12K` Alloc) | Hugging Face Repo | `2K / 8K` Prefill (`tok/s`) | Serial `0K / 8K` (`tok/s`) | DFlash-K7 `0K / 8K` (`tok/s`) | WT2 / Code KL ↓ |
|---|---|---:|---|---:|---:|---:|---:|
| **`XeBit4.3`** (`1× B70`) | Compact | `16.24 GiB` (`16.98 GiB`) | `SergiioB/Qwen4-35B-A3B-XeBit4.3` | `7,392.0 / 6,175.7` | `115.59 / 104.11` | `224.67 / 189.72` | `0.11106 / 0.18396` |
| **`XeBit4.9`** (`1× B70`) | **Standard** *(Default)* | `18.74 GiB` (`19.48 GiB`) | `SergiioB/Qwen4-35B-A3B-XeBit4.9` | `7,728.6 / 6,419.8` | `116.93 / 106.08` | `199.23 / 165.76` | `0.06581 / 0.11622` |
| **`XeBit4.9`** (`2× B70 TP=2`) | **Standard** (`TP=2`) | `18.74 GiB` (`10.44 GiB/GPU`) | `SergiioB/Qwen4-35B-A3B-XeBit4.9` | `8,642.6 / 7,775.0` | `140.64 / 124.84` | `221.87 / 205.26` | `0.06581 / 0.11622` |
| **`XeBit6.1`** (`1× B70`) | Ultra | `23.66 GiB` (`24.40 GiB`) | `SergiioB/Qwen4-35B-A3B-XeBit6.1` | `7,504.7 / 6,256.9` | `114.12 / 103.20` | `197.83 / 158.17` | `0.05206 / 0.10755` |
| **`XeBit8.6`** (`2× B70 TP=2`) | Max (`TP=2`) | `32.22 GiB` (`17.84 GiB/GPU`) | `SergiioB/Qwen4-35B-A3B-XeBit8.6` | `7,943.1 / 7,253.2` | `134.40 / 121.43` | `218.20 / 183.62` | `0.03194 / 0.06848` |

*Speed shape: `1×` / `2× Arc Pro B70` (`bmg_g31`, 32 GB, 230 W), `xe-serve v0.5.0`, `--max-seq 12288`, `--prefill-chunk 2048` (`chunk=2048`), `--no-vision`, `--no-prefix-cache`, warm `n=3` median (prompts: Python A* `54` prompt / `512` completion at `0K`, `1,999` / `16` at `2K`, `8,075` / `128` at `8K`). All 5 configs pass `96/96` bit-exact greedy parity (`Serial == MTP-2 == DFlash-2`, `ndiff = 0`). Quality shape: `--eval-seq-logits` mean KL on `n = 2,048 (4×512 windows)` per domain (`4,096` total across WikiText-2 + Code) vs unquantized BF16 gold reference. See [`docs/QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md) for the full `B570 → 2× B70` card picker and Top-1/5/10 tables, and [`docs/BENCHMARKS.md`](BENCHMARKS.md) for full `n=3` spread% tables.*

### 2.3 Turbo Kernel & Systems Pack (Waves 1, 2A, 2B)

- **Startup & PLE (`mmap-fast` + persistent 8-thread `NgramWorkerPool`):**
  - Probes `mlock()` **before** issuing `MADV_HUGEPAGE`, avoiding the Linux 7.0 `MADV_RANDOM + MADV_HUGEPAGE` unpinned THP collapse trap (`+48 ms/step`).
  - Drops cold CLI model load with `mmap-fast` PLE (no `mlock` rlimit) from **`~37s → ~6.86s`** (`XeBit4.9 TP=1`).
  - Replaces per-step thread spawns with a persistent 8-thread `NgramWorkerPool`, cutting PLE `commit+ingest` latency from **`0.76 ms → 0.06–0.07 ms` (`11×` faster)**.
  - To enable full pinned host PLE (`mlock=yes`) when desired, raise the memlock ceiling before launch (`ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in a systemd unit).
- **Pre-recorded Replay Graphs (`warmup_graphs`):**
  - Pre-records **32 Level-Zero replay graphs** (`M=1..8`, buckets `0..2`) in **`~37 ms`** during startup, eliminating the **`238 ms`** first-step `TP=2` stall.
  - Opt out with `XE_NO_WARMUP_GRAPHS=1`.
- **Decode & Speculation Upgrades:**
  - `routed_grp_x4` (`will_group` via `qwen4_moe_x4_down_red_prerot_grp_routed`) unlocked for all INT8-shared tiers (`XeBit4.9`, `XeBit6.1`).
  - Vectorized `uint4` single-pass `comb_norm`.
  - **128-GRF 0-spill `qwen4_qsa_sparse_attn_stage1`** with double-buffered coalesced `uint2` loads — **`2.25×` faster at `8K+` context**.
  - `TP=2` standalone all-reduce path for `M > 1` (fused AR at `M=8` remains opt-in via `XE_TP_FUSED_AR_M8=1`; disable fused AR completely via `XE_NO_TP_FUSED_AR=1`).
  - `adaptive_k` linear extrapolation fix removing the `TP=2` `k=3` cap.
  - **Verified quiet-host `n=3` decode** (`--max-seq 12288`, `chunk=2048`, `--no-vision`, `--no-prefix-cache`, Python A* `54/512` `0K` and `8,075/128` `8K`, `96/96 ndiff=0`):
    - **`1× B70` (`TP=1`):** Serial `114.12–116.93 tok/s` (`0K`) / `103.20–106.08 tok/s` (`8K`); DFlash-K7 `197.83–224.67 tok/s` (`0K`) / `158.17–189.72 tok/s` (`8K`).
    - **`2× B70` (`TP=2`):** Serial `140.64 tok/s` (`XeBit4.9`) / `134.40 tok/s` (`XeBit8.6`) at `0K` (`124.84` / `121.43 tok/s` at `8K`); DFlash-K7 `221.87 tok/s` (`XeBit4.9`) / `218.20 tok/s` (`XeBit8.6`) at `0K` (`205.26` / `183.62 tok/s` at `8K`).
    - **`Looped T=3` (`XeBit4.9`, `1× B70 TP=1`, `54/512`):** `60.19 tok/s` Serial / `123.90 tok/s` DFlash-K7 (`ndiff = 0`).
- **Prefill `2.2–2.6×` Pack:**
  - Auto-selects `prefill_chunk=2048` whenever `max_seq >= 2048` (`+0.43 GiB` scratch arena; override with `--prefill-chunk 1024`).
  - Expert-stationary **`tile128` MoE prefill** (`qwen4_moe_w4a8_dpas_tile128_bf16` + zero-SLM `qwen4_i8_moe_prefill_tile128`).
  - Fused 4-in-1 SLM MoE bucketing (`qwen4_moe_bucket_slm`).
  - Single-barrier 32 KiB SLM `hc_down_w8a16_pre` + `64M×64N` `hc_up_w8a16_pre` + `M_sub=1024` L2 sub-tiling.
  - Native **W8A8 INT8 DPAS (`314 TOPS`)** via `qwen4_i8_row_w8a8_prefill` on already-FWHT128-rotated `int8_had128` dense prefill (opt out to BF16 via `XE_I8_PREFILL_BF16=1`).
  - QSA prefill `native_exp2` + transposed `v_slm_t` `vload8`.
  - GDN `wy_recur` L2 `(vblk, hv)` tile swap + `wy_prep` `native_exp`.
  - Uncapped `had128` producer fusions.
  - **Verified quiet-host `n=3` prefill** (`--max-seq 12288`, `chunk=2048`, `--no-vision`, `--no-prefix-cache`, `1,999/16` `2K` & `8,075/128` `8K`):
    - **`1× B70` (`TP=1`):** `7,392.0–7,728.6 tok/s` (`2K`) and `6,175.7–6,419.8 tok/s` (`8K`) across `XeBit4.3` / `XeBit4.9` / `XeBit6.1`.
    - **`2× B70` (`TP=2`):** `8,642.6 tok/s` (`2K`) / `7,775.0 tok/s` (`8K`) on `XeBit4.9`; `7,943.1 tok/s` (`2K`) / `7,253.2 tok/s` (`8K`) on `XeBit8.6`.

### 2.4 First-Class Add-Ons (`xe-serve addon`)

Manage optional pinned third-party artifacts via `xe-serve addon list | install <loop|dflash> | path <loop|dflash> | remove <loop|dflash>` (never fetched during serving; verified by pinned commit revision and file SHA-256):

```bash
xe-serve addon install dflash    # RadixArk/Qwen4-35B-A3B-Dflash2 (pinned commit + SHA-256)
xe-serve addon install loop      # sliderforthewin/Looped-Qwen4-35B-A3B (MIT, pinned commit + SHA-256)
xe-serve addon list              # verify resolved install paths
```

- **DFlash-2 (`--dflash [--dflash-k 1..7]`):**
  - Fixed bare `--dflash --dflash-k 7` CLI parsing bug; bare `--dflash` now resolves automatically from `${XE_SERVE_ADDONS:-~/.local/share/xe-serve/addons}` or the sibling folder next to `--model`.
  - HTTP server emits a one-time `stderr` notice when a request sets `top_k == 0` and falls back from DFlash.
  - **License note:** Upstream `RadixArk/Qwen4-35B-A3B-Dflash2` declares no license file; it is strictly an optional third-party add-on and is **not bundled** with `xe-serve`.
- **Experimental Looped-Qwen4 (`--loop [--loop-depth 2|3]`):**
  - Runs layers `12–27` for `T` passes per token (`+0.2 GiB weights/buffers + 16.5 KiB/tok` KV for `T=3` on `TP=1`, `+2.27 GiB` at `128K`).
  - Quiet-host `n=3` (`XeBit4.9`, `1× B70`, `54/512`): `695.7 tok/s` prefill, **`60.19 tok/s`** Serial decode, **`123.90 tok/s`** DFlash-K7 decode.
  - Verified **bit-exact** with `--dflash` (`ndiff = 0`). `T=1` remains default.

### 2.5 Native Vision, Multi-Protocol APIs, Serving Hardening & Coding Agent Launcher

- **Native Qwen4 Vision (`--vision` / `--no-vision`):** Native Level-Zero 27-layer BF16 ViT + merger (`851.8 MiB` `qwen4_vision.safetensors` bundled in all 4 tiers; `~+1.0 GiB` total VRAM), accepting OpenAI `image_url` and Anthropic `image` blocks with isolated per-image prefix caching.
- **Multi-Protocol HTTP Server:** Native Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`), OpenAI Responses API (`POST /v1/responses`), OpenAI Chat Completions (`POST /v1/chat/completions`), plus `GET /v1/capabilities` (reports `loop_depth`, `drafter`, `vision`, `prefix_cache`) and `GET /v1/models/<id>`.
- **Fail-Closed Sampling Validation (Issue `#11`, `@onzaro`):** Returns HTTP `400` instead of silently ignoring non-default `min_p != 0` or `typical_p != 1.0` (matching the existing fail-closed guards for `presence_penalty`, `frequency_penalty`, and `repetition_penalty`; defaults pass through as `200`).
- **End-to-End Streaming Heartbeats & Disconnect Abort (Issue `#14`, `@onzaro`):** Emits 5 s SSE `: keep-alive` comments (and Anthropic `event: ping` frames) across queue-wait (`submit()`), cold prefill, and tool-call buffering so proxies and coding clients do not drop long-context requests at idle timeouts, paired with `POLLRDHUP` client disconnect abort.
- **Coding Agent Launcher:** `xe-serve agent <harness>` (alias `xe-serve launch <harness>`), `xe-serve env <harness>`, and `xe-serve stop` auto-size `--max-seq`, start or reuse a managed local server, export protocol-matched environment variables without mutating user configs, and stop the server cleanly.

---

## 3. What to Expect & Behavioral Changes (Zero-Surprise Matrix)

| Area | `v0.4.x` Behavior | `v0.5.0` Behavior | Action / Override |
|---|---|---|---|
| **Cold CLI load time (`mmap-fast`)** | `~37s` | **`~6.86s`** (`XeBit4.9 TP=1`, `+~37 ms` for 32-graph warmup) | Automatic; disable graph warmup with `XE_NO_WARMUP_GRAPHS=1` |
| **Prefill chunk & VRAM** | Default smaller chunk | Auto `prefill_chunk=2048` when `max_seq >= 2048` (**`+0.43 GiB`** arena) | On tight `24 GiB` cards (`1× B60` / `2× B580`), pass `--prefill-chunk 1024` if VRAM headroom is tight |
| **PLE `mlock` & THP** | `MADV_HUGEPAGE` could trigger unpinned THP collapse on Linux 7.0 | Checks `mlock()` first; falls back safely without THP stall | Raise `ulimit -l unlimited` (or `LimitMEMLOCK=infinity`) for `mlock=yes` |
| **Hyper-Connections** | BF16 HC | Lossless **W8A16 VNNI HC** by default (`0` extra VRAM) | Pass `--bf16-hc` (`XE_BF16_HC=1`) for legacy BF16 HC |
| **Dense `int8_had128` prefill** | BF16 dequant | Native **W8A8 INT8 DPAS** (`314 TOPS`) | Set `XE_I8_PREFILL_BF16=1` to force BF16 prefill |
| **`TP=2` all-reduce (`M > 1`)** | Fused AR across batch sizes | Standalone AR for `M > 1` by default | `XE_TP_FUSED_AR_M8=1` to opt into fused AR at `M=8`; `XE_NO_TP_FUSED_AR=1` to disable fused AR completely |
| **HTTP body limit** | `16 MiB` | `64 MiB` (for Vision + `256K+` prompts) | Override with `--max-body-mb <N>` |
| **`min_p` / penalties / `typical_p` (PR `#15`, `#11`)** | Silently ignored / 400 | **`min_p`, `presence/frequency/repetition_penalty` work end-to-end**; `typical_p != 1.0` stays fail-closed HTTP `400` | Pass `--min-p` / penalties freely in CLI & HTTP |
| **Streaming keep-alive & HTTP/1.1 (PR `#19`, `#14`)** | Silent during queue-wait / prefill / tool buffering | **HTTP/1.1 keep-alive, bounded worker pool & SSE/Anthropic heartbeats** (`--sse-keep-alive-interval`, default `30s`) | Set `--sse-keep-alive-interval 5` for aggressive proxies or `0` to disable |
| **Serving APIs, CLI & Auth (PRs `#10`, `#16`–`#21`)** | Basic OpenAI chat/completions only | **`response_format` (`json_object`/`json_schema`), `GET /metrics`, `/tokenize`, `/detokenize`, `logprobs`, `--api-key`/`XE_API_KEY`, `xe-serve inspect`, `xe-serve repl`, `--config`, pre-capture prefix-cache RAM guard** | See `xe-serve --help` and `CHANGELOG.md` for full flags |
| **DFlash + `top_k=0` (HTTP)** | Silent fallback | One-time `stderr` notice on fallback | Pass `top_k > 0` (or omit `top_k`) to keep DFlash active |
| **Add-ons (`--dflash` / `--loop`)** | Manual directory path | Bare flags resolve via `xe-serve addon install <name>` | Explicit `--dflash <dir>` / `--loop <dir>` still supported |

### Honest Quality Claim Rules

- **Never compare raw KL values across different evaluation harnesses, tokenizers, or token slices** (e.g. `4×512` windows vs `80×4096` windows are not directly comparable).
- **Never claim a quantized checkpoint beats BF16.**
- All `v0.5.0` tier quality numbers (`KL`, `Top-1`, `Top-5`, `Top-10`) are runtime-faithful `--eval-seq-logits` mean measurements on **`n = 2,048 (4×512 windows)` per domain** (`4,096` tokens total across WikiText-2 + Code) against the unquantized **BF16 gold reference**.
- Always pair every speed number with its full shape: tier, card count & placement (`TP=1` vs `TP=2`), `--max-seq`, `--prefill-chunk`, vision/prefix-cache flags, prompt/completion lengths, warm `n=3` median, drafter (`serial` / `mtp-k` / `dflash-k`), and parity (`ndiff = 0`).

---

## 4. Post-Upgrade Verification Commands (~60 Seconds)

Run these commands after upgrading to verify the install, 19/19 AOT kernels, static gates, bit-exact greedy parity, and speed:

```bash
# 1. Confirm binary version, GPU visibility, and all 19 kernel packs (bmg_g21 + bmg_g31 + .spv)
./build/xe-serve --version
./build/xe-serve --list-devices
ls kernels/*_bmg_g21.bin kernels/*_bmg_g31.bin kernels/*.spv | wc -l   # expect 57 (19 x 3)

# 2. Run all 6 static, kernel ABI, warning, DMA & public-hygiene gates (CPU-only)
python3 tests/audit_static.py

# 3. Verify optional add-ons (if installed)
./build/xe-serve addon list

# 4. Quick CLI speed & load-time check (verifies mmap-fast ~6.86s load, 32-graph warmup & W8A16 HC)
./build/xe-serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-seq 32768 --max-tokens 64 \
  --prompt "Summarize the key steps to upgrade a Level-Zero inference server safely."

# 5. End-to-end greedy parity (Serial == MTP == DFlash-2, ndiff = 0), prefix cache & HTTP smoke
python3 tests/release_smoke_matrix.py \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --dflash ~/models/Qwen4-35B-A3B-Dflash2
# Add --tp2 on 2x GPU systems (and optional --loop-t3 <dir> for Looped-Qwen4 Gate G2)
```

---

## 5. Community Credits

Thanks to everyone whose hardware receipts, bug reports, tests, and upstream artifacts shaped `v0.5.0`:

- **`@jds1-ai`** (`#2`, `#3`, `#6`) — `1×` & `2× Arc Pro B60` (`bmg_g21`) receipts, `RLIMIT_MEMLOCK` edge case, Tier-2 prefix-cache boundary & DFlash KV snapshot diagnostics.
- **`@maxious`** (`#3`) — `2× Arc Pro B60` `TP=2` validation and IGC `bmg_g21` spill diagnostics.
- **`@timnevits`** (`#7`) — `1× Arc Pro B65` (`bmg_g31`) `262K` validation sweep and `v0.4.2` 32K hybrid prefix-cache receipt (`10,410.7 ms → 61.3 ms` ~170× immediate, `153.2 ms` ~68× revisit, `15/15` byte-identical + `6/6` exact code revisits).
- **`@Danmoreng`** (`#5`, PRs `#15`–`#20`) — Sampling penalties & `min_p`, JSON structured outputs, `xe-serve inspect` & Gemma 4 tool calling, `/metrics` + `/tokenize`/`/detokenize` + `logprobs`, HTTP/1.1 keep-alive & bounded worker pool, exact-repeat prefix restore, CLI REPL & `--config`.
- **`@CDC6600`** (`#8`) — `Looped-Qwen4-35B-A3B` recurrent-depth feature proposal and hardware validation feedback.
- **`@VisorDTE`** — `1× Arc Pro B50` (`16 GB`) hardware report.
- **`@Captain-Tripps`** — `4× B70` multi-GPU Level-Zero guardrails feedback.
- **`@onzaro`** (`#11`, `#14`) — Fail-closed HTTP `400` validation for `min_p`/`typical_p` and 5 s streaming SSE/Anthropic heartbeat + disconnect abort reports.
- **`@hnasheralneam`** (`#9`, PR `#10`/`#12`) — Host RAM startup accounting, bounded prefix-cache snapshots, and observability feedback.
- **`@harpsychord`** (PR `#13`) — Dynamic hybrid prefix-cache bit-exactness test suite and verification feedback.
- **`RadixArk`** — `Qwen4-35B-A3B-Dflash2` speculative drafter artifact (optional third-party add-on; upstream repo has no license file and is not bundled).
- **`@vogeligor-oss`** (PR `#21`, Issue `#22`) — Constant-time `--api-key` / `XE_API_KEY` authentication + `tests/test_http_auth.py` and IGC `2.42.6` 0-spill diagnostics.
- **`@jasontitus` (`sliderforthewin`)** — `Looped-Qwen4-35B-A3B` recurrent-depth adapter artifact (MIT).
