<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — Standalone C++20 Level-Zero Inference Engine for Intel Arc" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="docs/AGENT-UPGRADE-v0.14.0.md"><img src="https://img.shields.io/badge/upgrade-v0.14.0%20Guide-6366F1?style=flat-square" alt="v0.14.0 Upgrade Guide" /></a>
  <a href="docs/HARDWARE-SETUP-GUIDE.md"><img src="https://img.shields.io/badge/setup-Hardware%20Guide%20(B570%E2%86%92B70)-10B981?style=flat-square" alt="Hardware Setup Guide" /></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/benchmarks-Verified%20Receipts-2563EB?style=flat-square" alt="Verified Benchmarks" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Collections-F59E0B?style=flat-square" alt="Hugging Face Collections" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Join%20Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

**`xe-serve`** is a standalone C++20 inference engine written directly on Intel **Level-Zero** and custom 0-spill **Xe2 (Battlemage)** kernels for **Intel Arc B570, B580, and Arc Pro B50, B60, B65, and B70** GPUs. No Python runtime, no PyTorch, no Docker required.

> **New here or upgrading to `v0.14.0`?** Start with **[`docs/AGENT-UPGRADE-v0.14.0.md`](docs/AGENT-UPGRADE-v0.14.0.md)** (requires the new 26-module / 78-file `v0.14.0` kernel pack), **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)** for card-by-card recipes (`10–32 GB` VRAM & `16 GB RAM` PCs), **[`CHANGELOG.md`](CHANGELOG.md)** for full release deltas, or join the **[Discord](https://discord.gg/VvJ5urCfva)**.

---

## Why `xe-serve`?

General-purpose inference stacks are built to cover dozens of GPU vendors and backends. **`xe-serve` is purpose-built for Intel Arc Battlemage (`B570` → `Pro B70`)** — trading cross-vendor breadth for zero setup friction, desktop-friendly RAM requirements, and custom 0-spill Xe2 silicon efficiency:

| What Matters on an Intel Arc PC | How `xe-serve` Delivers It Out of the Box |
|---|---|
| **Zero toolchain pain** | **1 native C++20 binary + 28 MB prebuilt 0-spill Level-Zero AOT kernel pack** (`78` binaries, SHA-256 verified) — **no Intel oneAPI, no SYCL compiler, no Python, no PyTorch**. Install in seconds, run right away. |
| **Built for real desktop PCs (`10–32 GB` VRAM & `16 GB` RAM)** | Runs `Qwen4-35B-A3B` smoothly even on **16 GB host RAM PCs** (no 45–64 GB RAM requirement) using 3-tier `VRAM -> RAM -> O_DIRECT NVMe` MoE streaming, `LM4` (`9.54 GiB`) NVMe PLE, and opt-in **Tier-3 NVMe `XEP3 v1` prefix spillover** (`0` extra host RAM, `3.11×` faster `61K` return). |
| **Single-card `1M` fit & full-depth scaling** | Fits **`1,048,576` (`1M`) tokens** (allocation fit vs `991K` INT8) on one 32 GB GPU (`--kv-quant k8v4`) with native XMX prefill (real-sampled `4K → 256K` curve: `11.2K tok/s` @ `4K` INT8, `+24%` vs `v0.13.0` at `4K`, flat `16K–256K`) and stays fast at extreme depth: **`154.0 tok/s`** (`MTP-K2` @ `505,431` tok) / **`109.3 tok/s`** (serial @ `505,411` tok) under real model-card sampling. |
| **Zero-stall multi-user streaming** | Layer-sliced prefill (`--prefill-layer-slice 2`) keeps active streams smooth during concurrent prompt ingestion — cutting **`p99 TBT` by `9.25×`** (`118.5 -> 12.8 ms`, worst stall `15.2×` lower), alongside exact multi-slot XMX (`515.2 tok/s` `C=16`, `536.1 tok/s` `C=32` plain throughput) and `C=16` DFlash-2 Swarm (`329.7 tok/s`). |
| **5 model families, 3 APIs & open drafting** | Native engines for **Qwen4**, **Gemma-4**, **Qwen3.5/3.8**, **Inkling-2**, and **Llama/Qwen Dense**; drop-in **OpenAI** (`/v1/chat/completions`), **Anthropic** (`/v1/messages`), and **Stateful Responses** (`/v1/responses` with `previous_response_id`); one-command harness launcher (`xe-serve agent ...`); and **`XeDraft`** (open Apache-2.0 single-pass drafter contract + trainer in `tools/xedraft/`, engine loader & weights coming next). |

---

## What's New in `v0.14.0`

- **Turnkey UX (`xe-serve quickstart`, `[mem-summary]` Issue `#94`, `install.sh --prebuilt`), Elastic KV↔MoE Lending & Hot-Expert Profiles (`--moe-kv-lend 1`, `--moe-hot-profile`):** Auto-detect your Battlemage GPU + RAM for a 3-step copy-paste recipe (`xe-serve quickstart`), inspect exact per-GPU VRAM & host RAM allocation at startup (`[mem-summary]`), install zero-build prebuilt Linux bundles (`./install.sh --prebuilt`), and warm-start low-VRAM MoE cards (`3.72×` faster warm-start prefill & `3.4×` less H2D on `VRAM-cap sim on B70 (11.2 GiB)` for `B580` capacity, `ndiff = 0`, with `-3.4%` decode trade-off when KV lending is active).
- **180B `Qwen3.8-Flash-Next` (`256K` live on `1× B70`), Gemma-4 12B Dense (`+62.5%` DFlash `ndiff = 0`), & Bandwidth-Breaking Drafting:** First-class `G=12`/`E=512`/`top_k=10` `k8v4` single-pass XMX + fused W3A8 MoE + unified layer-major waves bring **`Qwen3.8-Flash-Next 180B`** (`XeBit3`, `48L`) to **`256K` (`262,144`) context** on one `32 GB` Arc Pro B70 (`4K: 2,412`, `8K: 3,230`, `16K: 3,690`, **`32K: 3,619`**, **`64K: 3,649`**, **`128K: 3,496 tok/s`**, **`250K: 3,008 tok/s`** prefill, `33–39 tok/s` decode, `100%` needle recall at `128K` & `250K`, `ndiff = 0` parity, real sampling); unified XMX + `sk8_wgn1` + DFlash graph replay lifts dense `Gemma-4 12B` (`8.82 GiB` VRAM) from `54.3` serial to **`88.3 tok/s`** DFlash `K=4` (`+62.5%`, `n=2` real sampling, `ndiff = 0` by default); and block-indexed in-place INT8 draft head (`XE_DFLASH_HEAD_INPLACE=1`) + suffix cascade (`--suffix-draft 8 --dflash`) lift Qwen4 code-edit DFlash-2 from `267.0 ->` **`279.1 tok/s`** (`+4.5%`, `ndiff = 0`).
- **1M (`1,048,576`) Single-Card Qwen4 Allocation Fit (`--kv-quant k8v4`) + Native XMX Prefill:** Asymmetric INT8-K / Manifold4b-V KV fits the full `1M` context in `30.30 GiB` VRAM on a single `32 GB` Arc Pro B70 (vs `991K` INT8), with **`4.11×` faster** native XMX prefill vs `v0.14.0`'s scalar fallback (`6–7%` below INT8 prefill across `4K–256K`) and live real-sampled decode of **`154.0 tok/s` (`MTP-K2` @ `505,431` tok) / `109.3 tok/s` (serial @ `505,411` tok)** (`--tp 1 --pp 1 --max-concurrent 1 --no-vision`).
- **Introducing `XeDraft` (Apache-2.0) + `DSpine B=16` & `m16` Single-Pass Drafting:** Ships the complete open **XeDraft** engine contract (`src/xedraft_contract.hpp`), PyTorch self-distillation trainer & exporter (`tools/xedraft/`, Apache-2.0, block-aligned in-place 32K `lm_head` = `0 B` extra VRAM, engine-as-teacher blueprint), standardized **`DSpine B=16` + single-pass `M = 9..16` XMX projections** across Qwen4, Qwen3.5/3.8, and Gemma-4 (`-12.5%` opt-in `XE_DF_B16=1` draft latency, `+2.3%` E2E), locality-aware **`XE_ADAPTIVE_K_U=1`** with 16-byte device popcount keeping target graph replay ON, independent drafter graph replay on `10–16 GB` cards, HTTP `top_k` cliff fix, and the Day-0 **Nemotron-H + Nemotron-3.5-Lightning DFlash** architecture playbook ([`docs/DRAFTING-ARCHITECTURE.md`](docs/DRAFTING-ARCHITECTURE.md)). *(Trained XeDraft weights are planned next; no XeDraft serving speed is claimed yet.)*
- **Tier-3 NVMe `XEP3 v1` (`O_DIRECT`) Prefix Cache Spillover (`--prefix-cache-nvme-dir`):** Opt-in bounded-quota NVMe spillover with dual CRC32C checksums and fail-closed identity validation delivers **`3.11×` faster `61K` alternating-session return** vs full re-prefill (`7,848.9 -> 2,521.1 ms`, `99.92%` cached, `exact = True`) at **zero extra host RAM**.
- **Zero-Stall Layer-Sliced Prefill (`--prefill-layer-slice 2`):** Single-GPU Qwen4 prefill yields at N-layer boundaries so active decode streams interleave cleanly — cutting concurrent prefill decode stall **`p99 TBT` by `9.25×`** (`118.5 -> 12.8 ms`) and **worst stall by `15.2×`** (`280.5 -> 18.4 ms`, `exact = True`; `10K` `--prefill-chunk 4096`: `p99 136.2 -> 15.2 ms`, `9.0×`).
- **Exact Multi-Slot XMX (`536.1 tok/s` sampled `C=32`), `C=16` DFlash-2 Swarm & Fast MoE Fix:** Under real model-card sampling (`T=1.0, P=0.95, K=20, seed=42`) on 1× Arc Pro B70, pointer-table XMX multi-slot decode climbs **`453.2 -> 515.2 tok/s`** at `C=16` (**`+13.7%`**) and **`478.4 -> 536.1 tok/s`** at `C=32` (**`+12.1%`**), with bit-exact greedy parity (`32/32` `ndiff = 0`); row-budgeted **`C=16` DFlash-2 Swarm** reaches **`329.7 tok/s`** aggregate (`4×` concurrency over `v0.13`'s `C=4` cap; use DFlash for `C=1..4` latency `183.5 tok/s` and plain multi-slot for `C=16..32` throughput `515–536 tok/s`); and restoring the fast grouped MoE decode/verify lookup keeps `ndiff = 0` parity (guarded by a permanent static literal-kernel-name gate).
- **Default-ON Decode & Speculative Wins:** M3 XMX BF16 decode attention `d256` is default ON for `pos <= 2048` (`ndiff = 0`), single-pass `M = 9..16` DSpine drafter projections are default ON, independent DFlash-2 drafter graph replay stays active on `10–16 GB` MoE-cache cards (`VRAM-cap sim on B70 (11.2 GiB)`), Gemma-4 BF16 KV drafter attention dispatches XMX (`q4df_block_attn_xmx[_m16]_bf16`), OpenAI HTTP requests omitting `top_k` no longer drop DFlash-2 to serial (preserving `model_card_top_k` and exact full-vocab Leviathan verification for `top_k=0`), and Gemma-4 Tier-2 COW host prefix cache is default ON without a drafter (**`4.96×`** faster `4.8K` restore, `exact = True`).
- **Opt-In Capacity & Multi-GPU Accelerators:**
  - **BF16 GDN `S_state` (`XE_GDN_SSTATE=bf16`):** **`2.0×` less recurrent state VRAM** (`60 -> 30 MiB/slot`, `-480 MiB` @ `C=16`, `-960 MiB` @ `C=32`, `4/4` depths `ndiff = 0` parity & KL pass).
  - **INT8 `TP=2` Prefill Collectives (`--tp-collective-dtype int8`):** `1.94×` computed wire-byte reduction on `M > 32` prefill (`+9.4%` P2P / `+14.3%` Host-USM prefill, `M <= 32` exact BF16, cross-exact).
  - **Low-VRAM Hybrid CPU+GPU Cold MoE (`XE_MOE_CPU_COLD=1|fast`, opt-in):** Evaluates cold host-RAM routed experts (`XeBit4` & `XeBit3` `3b/4b`, `3b/3b`) on AVX2/AVX-512-VNNI while hot experts run on GPU without evicting warm VRAM slots (explicitly outside strict `ndiff = 0`; default OFF).
  - **Locality-Aware Adaptive-K (`XE_ADAPTIVE_K_U=1`, opt-in):** Device-side 16-byte unique-expert popcount keeps target Level-Zero graph replay ON while adapting speculative depth `K` to routed expert locality.
  - **Stateful Responses API & Qwen4 Vision Embedding Cache (`PR #87`, `@Danmoreng`):** `POST /v1/responses` now supports `store: true` and `previous_response_id` continuations with bounded history/TTL/metrics, plus a 512 MiB content-addressed vision embedding cache skipping ViT re-encoding across cold KV prefix misses.
  - **Inkling-2 `decode128` (`+5.1%`, `ndiff = 0`), Llama/Qwen dense INT8 KV (`2.0×` less KV VRAM), Agentic Turbo (`XE_STRUCTURED_SPEC=1`), QSA compress-ratio geometry (`PR #95`), deterministic host tests (`PR #91`), native B65 receipts (`PR #92`), load-time `spillMemSize` gate, and `xe-core v2` / frozen HTTP API v1** (`/v1/capabilities` `schema_version: 1`, `X-Xe-Exact` headers).
  - **Architecture & Drafting Playbook (`docs/DRAFTING-ARCHITECTURE.md`):** complete Day-0 Xe2 blueprint covering `DSpine B=16`, `XeDraft` (`tools/xedraft/`, Apache-2.0 contract + trainer), `Qwen4-27B Dense` readiness, and **`Nemotron-H` + `Nemotron-3.5-Lightning-30B-A3B` DFlash** (`nvfp4_modelopt` + `xebit4_mixed` offline foundation & quantizer).

---

## Upgrade & Benchmark Before / After (`tools/xe_release_bench.py`)

Measure your own before-and-after upgrade gains with **real model-card sampling** (`temp=1.0, top_p=0.95, top_k=20, seed=42`) across serial, MTP, DFlash-2, long-context `k8v4`/BF16 `S_state`, concurrent HTTP serving, `8K` prefill `p99 TBT` stall, and VRAM/context capacity:

```bash
# 1. BEFORE upgrading (fetch the bench script while your v0.13.0 binary is still installed)
git fetch origin
git show origin/main:tools/xe_release_bench.py > /tmp/xe_release_bench.py
python3 /tmp/xe_release_bench.py run \
  --bin ./build/xe-serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  [--dflash ~/models/Qwen4-35B-A3B-Dflash2] \
  --profile standard --out before_v013.json

# 2. Upgrade to v0.14.0 (fetches the SHA-256-verified 26-module / 78-file kernel pack)
git pull --ff-only && ./install.sh --install-bin

# 3. AFTER upgrading (on v0.14.0)
python3 tools/xe_release_bench.py run \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  [--dflash ~/models/Qwen4-35B-A3B-Dflash2] \
  --profile standard --out after_v014.json

# 4. Print the side-by-side comparison report
python3 tools/xe_release_bench.py compare before_v013.json after_v014.json
```

### Reference `v0.13.0 -> v0.14.0` Receipt (`1× Arc Pro B70`, `Qwen4-35B-A3B-XeBit4.9`, Real Sampling `T=1.0, P=0.95, K=20, seed=42`)

<p align="center">
  <img src="docs/assets/v014-release-overview.png" alt="xe-serve v0.14.0 release highlights on Intel Arc Battlemage (real model-card sampling)" width="100%" />
</p>

| Scenario | `v0.13.0` | `v0.14.0` | Delta | Notes |
|---|---:|---:|---:|---|
| **Serial Decode (sampled)** | `128.94 tok/s` | **`131.82 tok/s`** | **`+2.23%`** | M3 XMX default ON + fast MoE fix |
| **MTP-K2 Speculative (sampled)** | `173.82 tok/s` | **`174.12 tok/s`** | `+0.17%` | real sampled trajectory (`avg 1.93 tok/step`) |
| **DFlash-2 K=7 Speculative (sampled)** | `170.80 tok/s` | **`183.34 tok/s`** | **`+7.34%`** | real sampled trajectory (`avg 2.41 tok/step`) |
| **Long-Ctx INT8 (19K)** | `9,480.0 tok/s` | **`9,479.1 tok/s`** | `0.00%` | zero regression; `4K→256K` curve rises to **`11,665 → 7,353 tok/s`** |
| **Long-Ctx `k8v4` (`1M`-fit)** | unsupported | **`8,997.1` pre / `116.84` dec** | **new** | `18.82 GiB` VRAM (`-440 MiB` vs INT8 @ 8K) |
| **Long-Ctx BF16 GDN `S_state`** | unsupported | **`9,631.7` pre / `124.32` dec** | **new** | `2.0×` less GDN state VRAM (`60 -> 30 MiB/slot`) |
| **Concurrent Serve Plain (`C=16`, sampled)** | `453.20 tok/s` | **`515.18 tok/s`** | **`+13.68%`** | exact pointer-table XMX (`16/16` `ndiff=0` on parity check) |
| **Concurrent Serve Plain (`C=32`, sampled)** | `478.42 tok/s` | **`536.14 tok/s`** | **`+12.06%`** | exact pointer-table XMX (`32/32` `ndiff=0` on parity check) |
| **Concurrent Serve DFlash Swarm (sampled)** | `282.89 tok/s` (`C=4` max) | **`329.72 tok/s`** (`C=16`) | **`+16.55%`** | unlocks `C=5..16` DFlash swarm (`4×` concurrent slots) |
| **8K Prefill Decode Stall (`p99 TBT`)** | `117.0 ms` (no slice) | **`12.3 ms`** (`--prefill-layer-slice 2`) | **`9.54×` lower** | worst stall `278.3 -> 18.8 ms` (**`14.84×` lower**) |

### Full Context-Depth Scaling Curve (`4K -> 505K` Live on `1× Arc Pro B70`, Real Sampling `T=1.0, P=0.95, K=20`)

<p align="center">
  <img src="docs/assets/v014-context-scaling-curve.png" alt="xe-serve v0.14.0 full context-depth scaling curve from 4K to 505K on 1x Intel Arc Pro B70 (Qwen4-35B and 180B Flash-Next prefill and real-sampled decode)" width="100%" />
</p>

| Prompt Depth | `v0.14.0` INT8 + **DFlash-7** *(Prefill / Spec Decode)* | `v0.14.0` `k8v4` `1M`-fit + **MTP-K2** *(Prefill / Spec Decode)* | `v0.14.0` INT8 **Serial** *(no drafter)* | `180B` **Flash-Next** `k8v4` *(Prefill / Decode)* |
|---:|---:|---:|---:|---:|
| **`~4K` tok** | **`11,665`** / **`171.8 tok/s`** | **`11,051`** / **`171.8 tok/s`** | `11,525` / `121.5 tok/s` | `2,412` / `35.4 tok/s` |
| **`~16K` tok** | **`10,203`** / **`141.1 tok/s`** | **`9,552`** / **`169.9 tok/s`** | `10,199` / `119.4 tok/s` | `3,690` / `33.8 tok/s` |
| **`~32K` tok** | **`9,525`** / **`159.6 tok/s`** | **`8,891`** / **`158.2 tok/s`** | `9,544` / `118.4 tok/s` | `3,619` / `34.4 tok/s` |
| **`~64K` tok** | **`8,941`** / **`146.9 tok/s`** | **`8,308`** / **`163.0 tok/s`** | `8,955` / `116.8 tok/s` | `3,649` / `33.2 tok/s` |
| **`~128K` tok** | **`8,357`** / **`170.7 tok/s`** | **`7,742`** / **`151.7 tok/s`** | `8,375` / `116.3 tok/s` | `3,496` / `39.0 tok/s` *(needle ✓)* |
| **`~256K` tok** | **`7,353`** / **`171.3 tok/s`** | **`6,770`** / **`170.5 tok/s`** | `7,350` / `113.8 tok/s` | `3,008` / `38.9 tok/s` *(250K needle ✓)* |
| **`~505K` tok** | — *(needs `k8v4` for `1M` fit)* | **`5,008`** / **`154.0 tok/s`** *(live on 1× 32 GB GPU)* | — | — |

### Quality vs Memory & Pick Your Battlemage Card (`v0.14.0`)

<p align="center">
  <img src="docs/assets/v014-cards-and-quality.png" alt="xe-serve v0.14.0 Battlemage card picker (B570 to 2x B70), VRAM reductions, and KV/weight quality trade-offs" width="100%" />
</p>

| Precision Setting (`Qwen4-35B-A3B`) | What You WIN | What You LOSE (Full-Vocab KL ↓ vs Exact BF16/FP32) | Top-5 Ref Argmax Hit ↑ | Gate |
|---|---|---:|---:|---|
| **`BF16 KV` + `FP32 S_state`** | Zero KV/state quantization loss (`526K` max 1× B70) | `0.0000` (exact reference) | `100.0%` | Reference |
| **`XE_GDN_SSTATE=bf16`** (opt-in) | **`2.0×` less GDN state VRAM** (`60 -> 30 MiB/slot`, `-960 MiB` @ `C=32`) | `0.0154` mean / `0.0950` `p99` | **`99.02%`** | **PASS** (`4/4` depths exact) |
| **`--kv-quant int8`** | **`2.0×` less KV VRAM** (`991K` max 1× B70) | `0.0288` dec / `0.2198` `p99` | **`99.02%`** | **PASS** |
| **`--kv-quant k8v4`** (`v0.14.0`) | **Full `1M` (`1,048,576`) on 1 GPU** (`-60%` KV bytes vs BF16) | `0.0337` dec / **`0.2066` `p99`** *(lower than INT8 on decode split)* | **`98.43%`** | **PASS** (`+0.0048` paired prefill KL vs INT8) |
| *`manifold_2b` (NC2 control)* | *(Not shipped — negative control)* | `0.0757` mean / `0.4607` `p99` (`2.4×` worse) | `94.62%` | **REJECTED** |

| Weight Tier (`Qwen4-35B-A3B`) | `bpw` / Weight VRAM | Best Cards | WT2 KL ↓ (`Top-1 / Top-5`) | Code KL ↓ (`Top-1 / Top-5`) |
|---|---:|---|---:|---:|
| **`XeBit4.3` Compact** | `4.29 bpw` / `16.24 GiB` | `B570` / `B580` / `Pro B50` / `B60` | `0.1111` (`86.0% / 98.9%`) | `0.1840` (`90.8% / 98.7%`) |
| **`XeBit4.9` Standard** | `4.91 bpw` / `18.74 GiB` | **`1× B60/B65/B70` default** / `2× B50` | **`0.0658`** (`89.2% / 99.7%`) | **`0.1162`** (`92.6% / 99.5%`) |
| **`XeBit6.1` Ultra** | `6.11 bpw` / `23.66 GiB` | `1× B70` max quality / `2× B60/B70` | **`0.0521`** (`90.5% / 99.7%`) | **`0.1076`** (`92.4% / 99.6%`) |
| **`XeBit8.6` Max** | `8.56 bpw` / `32.22 GiB` | `2× B60` / `2× B70` (`--tp 2`) | **`0.0319`** (`91.6% / 99.8%`) | **`0.0685`** (`94.1% / 99.5%`) |

### Zero-Stall Prefill Streaming (`--prefill-layer-slice 2`)

<p align="center">
  <img src="docs/assets/v014-layer-slice-demo.gif" alt="Zero-stall layer-sliced prefill animation: 117.0 ms p99 freeze vs 12.3 ms smooth streaming (9.54x lower stall)" width="100%" />
</p>

### VRAM, Memory & Context Capacity Reductions (`v0.14.0`)

| Area | Before (`v0.13.0`) | After (`v0.14.0`) | Benefit |
|---|---|---|---|
| **Single-card Qwen4 max context** (`32 GB` B70, `XeBit4.9`) | `526K` (BF16) / `991K` (INT8) | **`1,048,576` (`1M`)** via `--kv-quant k8v4` | Full `1M` fit on 1 GPU (`11,051 -> 6,770 tok/s` across `4K->256K`, measured live to `505K`) |
| **GDN recurrent `S_state` VRAM** (`Qwen4`) | `60.0 MiB / slot` (FP32) | **`30.0 MiB / slot`** (`XE_GDN_SSTATE=bf16`) | **`2.0×` reduction** (`-480 MiB` @ `C=16`, `-960 MiB` @ `C=32`, `4/4` depths exact) |
| **Cold session prefix retention** (`Qwen4`) | Evicted once Tier-2 RAM fills | **Tier-3 NVMe `XEP3 v1` (`O_DIRECT`)** | Zero extra host RAM; `3.11×` faster `61K` return E2E |
| **Gemma-4 prefix cache** (dense, no drafter) | Re-prefill after Tier-1 eviction | **Tier-2 COW 1024-pos blocks (default ON)** | Shared immutable blocks; `4.96×` faster `4.8K` restore |
| **Llama / Qwen dense KV VRAM** (`d128`) | BF16 KV only | **Zero-spill `--kv-quant int8`** | **`2.0×` KV VRAM reduction** on dense Llama/Qwen models |
| **`TP=2` prefill collective wire bytes** | BF16 (`2 B / elem`) | **INT8 + per-128 scale (`--tp-collective-dtype int8`)** | **`1.94×` less interconnect traffic** (`+9.4%` P2P / `+14.3%` Host-USM) |

---

## Pick Your Card (`v0.14.0`)

Full measured tables, copy-paste recipes, and honest claim boundaries live in **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)**, **[`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)**, and **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**. Peak GDDR6 bandwidths: **B70/B65 `608 GB/s` · B60 & B580 `456 GB/s` · B570 `380 GB/s` · Pro B50 `224 GB/s`**.

| Your Rig | VRAM & BW | Best Default Pick (`v0.14.0`) | Verified Context & Speed *(Native Card Receipts vs `--vram-cap` Simulations)* |
|---|---:|---|---|
| **1× Arc B570** | `10 GB` · `380 GB/s` | `Gemma-4 12B Dense` (`8.82 GiB` resident, `v0.8.0` B70 fit) or `Qwen4-XeBit4.3` (`--moe-cache-slots auto --kv-quant int8`) | **`[capped-B70 simulation, not native B570]`:** `32K` fit-verified (`v0.6.0`, B70 `--vram-cap 9.2 GiB`: `101.4` capped / `~60–75 tok/s` derived `32 GB` RAM, `~45–60` `16 GB` RAM); `64K–128K` Qwen4 is fit-derived/unverified |
| **1× Arc B580** | `12 GB` · `456 GB/s` | `Qwen4-35B-A3B-XeBit4.3` (`--moe-cache-slots auto --mtp-k 2 --kv-quant int8`) or `Gemma-4 12B Dense` + DFlash `K=4` | **Native (`v0.8.0/v0.8.1`, `#43`/`#49`, `@vogeligor-oss`):** Qwen4 `1207` MTP **`98–123 tok/s`** (`0–32K`, `ndiff=0`, beats DFlash-2) · **`59.2`** @ `119K` (`128K` INT8 KV) · Gemma-4 12B **`40.8 -> 73.2 tok/s`** DFlash `K=4` (`96.1` batched) · **`[capped-B70, v0.14.0]`** fast-MoE fix: `98.7 -> 101.4` serial (`+2.7%`, `ndiff=0`) |
| **1× Arc Pro B50** | `16 GB` · `224 GB/s` | `Qwen4-35B-A3B-XeBit4.3` (`--moe-cache-slots auto --moe-host-gb 14 --mtp-k 2 --kv-quant int8`) or `Gemma-4 12B Dense` | **Native (`v0.6.0`, `#40`, `@VisorDTE`):** `39–44 tok/s` plain to measured `64K` (`4,017` eff. prefill) · **Native PR branch (post-`v0.9.0`, `PR #58`, `@arryndoestech`):** **`77.9 tok/s`** `1207` MTP `K=2` + Vision (`51.4` plain, `ndiff=0`); `128K` configured, not filled end-to-end |
| **1× Arc Pro B60** | `24 GB` · `456 GB/s` | `Qwen4-XeBit4.3` or `XeBit4.9` *(100% resident)* + `--mtp-k 3` or `--dflash --dflash-k 7` + `--prefill-layer-slice 2` | **`224K` / `112–128K` are `v0.5.0` `--vram-cap` fit checks, not native max-context receipts.** **Native (`v0.9.0`, `#59`, `@jds1-ai`):** **`98.9 tok/s`** plain · **`147.7–152.1 tok/s`** median `1207` MTP `K=3` (**`198.5`** code) · **`170 tok/s`** DFlash-2 (`v0.4.2`, `#3`) |
| **1× Arc Pro B65 / B70** | `32 GB` · `608 GB/s` | `Qwen4-XeBit4.9` *(default)* or `XeBit6.1` Ultra + `--dflash --dflash-k 7` (`--max-concurrent 2..16`) · **`1M`** via `--kv-quant k8v4` | **Native B70 (`v0.14.0`, real sampling `T=1.0, P=0.95, K=20`):** **`1,048,576` (`1M`)** live via `k8v4` · **`132.1 tok/s`** serial · **`174.9`** MTP-K2 · **`183.5`** DFlash-2 · **`515.2`** `C=16` / **`536.1 tok/s`** `C=32` plain XMX · **`329.7 tok/s`** `C=16` DFlash-2 swarm · **`9.25×` lower `p99 TBT`** (`slice=2`; greedy `ndiff = 0` verified across all modes) · **Native B65 (`v0.9.0/v0.13.0`, `#55`/`#92`, `@timnevits`):** `118.6` serial · `169.5` `C=1` / `193.9` `C=2` / `218.5` `C=4` MTP |
| **2× Arc Pro B50 / B60 / B70** | `32–64 GB` | `--tp 2 --tp-collective-dtype int8` (`XeBit4.9` / `XeBit6.1` Ultra / `XeBit8.6` Max) | **`2× B70` (`v0.14.0`):** **`13,145–13,899 tok/s`** P2P (`+9.4%`) / **`13,066`** Host-USM (`+14.3%`) INT8 prefill collectives (cross-exact) · **`2× B70` (`v0.8.1`):** `143` serial · **`256.0`** `1207` MTP `K=3` · `222–315` DFlash-2 · **Native `2× B60` (`v0.4.2`, `#3`):** `126–142` / `211–220 tok/s` · *`256K` (`2× B50`), `768K` (`2× B60`), `1M+Vis` (`2× B70`) are `v0.5.0` fit calculations* |
| **16 GB Host RAM PC** | Any `10–16 GB` Arc | `Qwen4-XeBit4.3` + `LM4` (`9.54 GiB`) NVMe PLE + `--moe-host-gb 4` + `--prefix-cache-nvme-dir` | **`[capped-B70 simulation, v0.6.0, @ 9.2 GiB + 4 GiB RAM + NVMe]`:** `66.6–93.1 tok/s` zero-bounce 3-tier `VRAM -> RAM -> O_DIRECT NVMe` (`ndiff = 0`); add `v0.14.0` Tier-3 NVMe prefix spillover (`3.11×` `61K` return at `0` extra RAM on `1× B70`) |

> **Core Architecture Highlights:**
> - **Single native binary** with 0-spill prebuilt Xe2 kernel packs (`26` required modules / `78` files across `bmg_g21`, `bmg_g31`, `.spv`), load-time `spillMemSize` gate, fast `mmap` PLE loading, and pre-recorded Level-Zero replay graphs.
> - **Bit-exact speculative decoding:** Built-in **MTP**, optional **DFlash-2** (`xe-serve addon install dflash`, Apache-2.0 re-pinned), **DSpine `B=16` / `m16`**, and **DSpark** with `ndiff = 0` greedy parity vs serial decode.
> - **Gemma-4 12B Dense in `8.82 GiB` VRAM:** Quantize `google/gemma-4-12B-it` to `XeBit4` (`tools/quantize_gemma4_12b_xebit4.py`), add [`z-lab/gemma4-12B-it-DFlash`](https://huggingface.co/z-lab/gemma4-12B-it-DFlash), or run standalone with default-ON Tier-2 COW prefix cache (`4.96×` restore).
> - **Instant coding harness launch:** Connect **Pi**, **Droid**, **Claude Code**, **Codex**, **OpenCode**, **Aider**, or **Cline** with one command (`xe-serve agent <harness>`), or use the **[b70-launcher](https://github.com/SergiioB/b70-launcher)** GUI.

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
./install.sh --install-bin    # verifies SHA-256 v0.14.0 kernel pack, builds & installs ~/.local/bin/xe-serve
xe-serve --list-devices
```

> **Tip (`RLIMIT_MEMLOCK`):** `xe-serve` runs out of the box even under default memlock limits (`mmap-fast` PLE). Raising `ulimit -l unlimited` (or `LimitMEMLOCK=infinity` in systemd) pins the full table in RAM for zero page faults.

### Docker (GHCR, Prebuilt Intel Level Zero Runtime)
Pull the official multi-stage container (Ubuntu 26.04 LTS + Intel Level Zero + all 78 Xe2 AOT & SPIR-V kernel binaries across 26 required modules — zero Python, zero PyTorch):

```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.14.0   # or :latest

docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:v0.14.0 \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table /models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --prefill-layer-slice 2 --host 0.0.0.0 --port 8000
```

### Windows & WSL2
- **Native Windows:** Not yet supported (`xe-serve` uses POSIX sockets, `mmap`, and Linux Level-Zero headers).
- **WSL2 (Ubuntu on Windows 11):** Experimental and dependent on Windows Intel GPU driver support; native Linux is the verified target.

---

## Quick Launch (`v0.14.0` Ready-to-Run Recipes)

### 1. Download a Model (`Qwen4-35B-A3B` example)
```bash
# For 24–32 GB cards (Arc Pro B60 / B65 / B70):
hf download SergiioB/Qwen4-35B-A3B-XeBit4.9 --local-dir ~/models/Qwen4-35B-A3B-XeBit4.9

# For 10–16 GB cards (Arc B570 / B580 / Pro B50):
hf download SergiioB/Qwen4-35B-A3B-XeBit4.3 --local-dir ~/models/Qwen4-35B-A3B-XeBit4.3

# Shared PLE table (choose 19.4 GiB INT8 or 9.54 GiB LM4 for 16 GB RAM hosts):
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin --local-dir ~/models/Qwen4-35B-A3B-PLE

# Optional pinned third-party add-ons (SHA-256 verified):
xe-serve addon install dflash   # RadixArk/Qwen4-35B-A3B-Dflash2 (Apache-2.0)
xe-serve addon install loop
```

### 2. Start the Server (Pick Your Hardware Tier)
```bash
# 10–16 GB Arc (B570 / B580 / Pro B50) — auto MoE cache + warm hot-expert profile + 1207 MTP
# (add --moe-host-gb 4 and use ngram_lm4_row128.bin on 16 GB RAM PCs)
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --moe-cache-slots auto --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 \
  --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# 1x Arc Pro B60 (24 GB) — resident XeBit4.3 + 1207 MTP K=3 + zero-stall layer-sliced prefill
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2 --max-seq 131072 --port 8000

# 1x Arc Pro B70 (32 GB) — low-latency coding (C=1..4): DFlash-2 + zero-stall prefill + NVMe spillover
# (for peak C=16..32 aggregate throughput, drop --dflash and use --max-concurrent 16 or 32)
XE_GDN_SSTATE=bf16 xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 \
  --prefill-layer-slice 2 --prefix-cache-nvme-dir ~/cache/xe-nvme --prefix-cache-nvme-gb 64 --port 8000

# 1x Arc Pro B70 (32 GB) — full 1M (1,048,576) single-card context fit with native XMX k8v4 prefill
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1 --port 8000

# 1x Arc Pro B70 (32 GB, 64 GB host RAM) — 180B Qwen3.8-Flash-Next at 256K context (3.0K–3.7K prefill)
xe-serve serve \
  --model ~/models/Qwen3.8-Flash-Next-XeBit3 \
  --moe-cache-slots auto --moe-host-gb 46.1 --moe-hot-profile ~/.cache/xe-serve/fn180.xeh1 \
  --kv-quant k8v4 --max-seq 262144 --no-vision --no-mtp --prefill-chunk 4096 --port 8000

# 2x Arc Pro B70 (64 GB) — TP=2 + INT8 prefill collectives (+9.4% P2P / +14.3% Host-USM)
xe-serve serve \
  --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --max-seq 1048576 --port 8000
```

> Copy-paste recipes for every single card (`B570`, `B580`, `Pro B50`, `Pro B60`, `Pro B65`, `Pro B70`, `2× TP=2`, `16 GB RAM PC`, `Gemma-4 12B`, and `Qwen3.8-Flash-Next 180B`) live in **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)**.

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

| Category | Flag / Env | Description |
|---|---|---|
| **Model & GPU** | `--model <dir>` | Checkpoint directory (auto-detects architecture & XeBit tier fail-closed) |
| | `--device <id>` / `--tp <N>` / `--pp <N\|auto>` | Single GPU, tensor parallelism, or VRAM-weighted pipeline parallelism (`--devices all`) |
| | `--tp-collective-dtype bf16\|int8` | Opt-in INT8 `TP=2` prefill collectives (`M > 32`, `1.94×` less traffic; `M <= 32` stays exact BF16) |
| | `--max-seq <tokens>` | Context window (up to `1048576` on Qwen4 — fits on `1× B70` with `--kv-quant k8v4`) |
| | `--ngram-table <file>` | Shared Qwen4 PLE table (`ngram_int8_row128.bin` or `ngram_lm4_row128.bin`) |
| **Low-VRAM & KV** | `--moe-cache-slots <N\|auto\|off>` | Cache hot MoE experts in VRAM; stream misses from RAM or NVMe (`ndiff = 0`) |
| | `--moe-host-gb <GiB\|auto>` | Cap pinned host RAM tier (enables direct zero-bounce NVMe reads on `16 GB RAM` PCs) |
| | `--kv-quant <bf16\|int8\|k8v4\|int4\|manifold_2b..5b>` | Quantize full-attention KV cache (`int8` `~2.0×` on Qwen4/Qwen3/Llama; `k8v4` `~2.6×` unlocks `1M` single-card Qwen4 with native XMX prefill; `int4` `~3.6×`) |
| | `XE_GDN_SSTATE=bf16` | Opt-in BF16 Qwen4 GDN `S_state` (`2.0×` less recurrent state VRAM: `60 -> 30 MiB/slot`, `+5.1%` @ 65K) |
| **Speed & Reasoning** | `--dflash [dir]` | Optional Apache-2.0 drafter: Qwen4 DFlash-2 (`--dflash-k 7`, scales up to `--max-concurrent 16` swarm) or Gemma-4 12B Dense DFlash (`dir` required) |
| | `--mtp-k <0..7>` | Native MTP draft depth (`0` = serial; best default on `10–16 GB` cards; cannot combine with `--dflash`) |
| | `XE_STRUCTURED_SPEC=1` | Opt-in Agentic Turbo exact jump-forward over grammar-forced structured-output runs |
| | `--loop [dir] --loop-depth 2\|3` | Optional experimental `Looped-Qwen4-35B-A3B` add-on |
| | `--reasoning-effort <tier>` | Native thinking tier: `off`, `low`, `high` (default), `xhigh` (`--no-think` = `off`) |
| | `--thinking-token-budget <N>` | Hard cap on reasoning tokens before forcing `</think>` (`-1` unlimited, `0` disable) |
| | `--vision <path>` / `--no-vision` | Toggle native Qwen4 Vision (`27L ViT`) |
| | `--vision-residency vram\|ram` | Keep `851.8 MiB` ViT weights in VRAM (default) or host RAM (`58.5 MiB` VRAM arena per image) |
| **Serving** | `--serve` / `serve` | HTTP/SSE server (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/capabilities` v1) |
| | `--host` / `--port` | Bind address (default `127.0.0.1:8000`) |
| | `--max-concurrent <1..32>` | Concurrent slots (`C=32` exact multi-slot XMX `536.1 tok/s` sampled; `C=16` DFlash-2 swarm `329.7 tok/s` sampled) |
| | `--prefill-layer-slice <1..40>` | Single-GPU Qwen4 layer-sliced prefill (`9.25×` lower `p99 TBT` decode stall at slice `2`, exact) |
| | `--decode-steps-per-prefill <1..64>` | Decode steps interleaved per prefill chunk under concurrency (default `1`) |
| | `--prefix-cache-mb <N>` / `--no-prefix-cache` | Dynamic Hybrid Prefix Cache cap (`--no-prefix-cache` disables Tier-2/Tier-3 caching) |
| | `--prefix-cache-nvme-dir <dir>` | Opt-in Tier-3 NVMe `XEP3 v1` (`O_DIRECT`) prefix cache spillover (`--prefix-cache-nvme-gb 1..4096`, default `32`) |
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

- **[`docs/AGENT-UPGRADE-v0.14.0.md`](docs/AGENT-UPGRADE-v0.14.0.md)** — `v0.14.0` upgrade guide, kernel-pack SHA-256, behavior changes, and verification checklist.
- **[`docs/CLI-REFERENCE.md`](docs/CLI-REFERENCE.md)** — Complete user-facing command-line flags, subcommands, defaults, accepted values, and supported environment variables.
- **[`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)** — Card-by-card launch commands (`B570 -> B70` & `16 GB RAM`), honest claim boundaries, and how to submit native benchmarks.
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Verified quiet-host performance tables, depth sweeps, and community receipts.
- **[`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)** — XeBit quantization ladder, GPU picker, and BF16-ref KL measurements.
- **[`docs/QUANTIZING-MODELS.md`](docs/QUANTIZING-MODELS.md)** — End-to-end quantization, PLE export, Vision bundling, and SHA-256 verification (`tools/`).
- **[`docs/DRAFTING-ARCHITECTURE.md`](docs/DRAFTING-ARCHITECTURE.md)** — Speculative decoding & Xe2 kernel design playbook.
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
