<p align="center">
  <img src="docs/assets/xe-serve-social-card.png" alt="xe-serve — Bare-metal Intel Arc Xe2 LLM Engine & OpenAI Server" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-0284c7?style=flat-square" alt="Release v0.1.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-22c55e?style=flat-square" alt="Apache-2.0 License" /></a>
  <img src="https://img.shields.io/badge/C%2B%2B20-Intel%20Level%20Zero-6366f1?style=flat-square" alt="C++20 Intel Level Zero" />
  <img src="https://img.shields.io/badge/runtime-Zero%20Python%20%7C%20Zero%20Docker-0f172a?style=flat-square" alt="Zero Python Zero Docker" />
</p>

# xe-serve

**Bare-metal C++20 / Intel Level Zero LLM inference engine & OpenAI-compatible HTTP/SSE server for Intel Arc Xe2 GPUs (Arc B570 / B580, Arc Pro B50 / B60 / B65 / B70).**

- **891 KiB standalone executable** (`+ ~28 MiB` AOT Xe2 kernel bundle built by `kernels/build_all.sh`) — **zero Python, zero PyTorch, zero vLLM, zero Docker**, only `libze_loader` + POSIX threads.
- **3.5–12.7 s warm model boot** (vs `4+ min` cold Triton/SYCL JIT in `vLLM-XPU`): precompiled 0-spill Xe2 AOT binaries load in `<50 ms` and stream `.safetensors` straight into GDDR6.
- **Native C++20 Tokenizer + OpenAI HTTP/SSE Server (`xe-serve serve`)**: `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE & non-streaming, automatic `reasoning_content` / `content` split, holdback stop-strings), `/v1/completions`, plus direct CLI `--chat`.
- **4 verified model architectures** out of the box, strictly fail-closed on unsupported variants (`DNR-014`).

<p align="center">
  <img src="docs/assets/xe-serve-hero-benchmarks.png" alt="xe-serve v0.1.0 Benchmarks on 1x Intel Arc Pro B70" width="100%" />
</p>

---

## What is XeBit? (Tiers & Formats Explained Simply)

Most quantization formats (GPTQ, AWQ, GGUF) were designed around NVIDIA CUDA or CPU SIMD. On Intel Arc Xe2 GPUs, the **XMX DPAS** matrix engines want clean power-of-two tiles, compact integer micro-scales, and zero extra scratch passes.

**XeBit** is a quantization family co-designed directly for Intel Xe2 silicon:
1. **128-wide Hadamard rotation (`Had128NoPerm`)** spreads activation outliers evenly before quantization — removing the need for expensive FP16 outlier channels.
2. **Group-16 4-bit integer micro-scales (`u ∈ [1, 16]`)** pack 4 group scales into a single `int16`, so weights unpack straight into Xe2 XMX DPAS registers with **0 register spills** and no dequantized intermediate buffer in VRAM.
3. **Closed-loop Full-Hessian GPTQ** preserves near-BF16 accuracy across coding, math, and long-context reasoning.

<p align="center">
  <img src="docs/assets/xebit-tiers-and-gpus.png" alt="XeBit Quantization Family & Intel Arc GPU VRAM Fit Guide" width="100%" />
</p>

### XeBit & Precision Tiers

| Tier | Bits / Weight | Format ID | Status | How it works | When to choose it |
|---|---:|---|---|---|---|
| **`XeBit4`** | **`4.255 bpw`** | `hf_int4_g16/1` (`xebit4`) | **Shipped (`v0.1.0`)** | 4-bit Had128 rotated weights + 4-bit G16 integer scales + FP32 row scale (`+ optional bias_corr`). Native 0-spill Xe2 DPAS. | **Default daily driver.** Best balance of near-BF16 quality, speed, and VRAM across dense, MoE, and hybrid GDN models. |
| **`Native NVFP4 + MXFP8`** | Mixed `4 / 8 / 16` | Unmodified upstream checkpoint | **Shipped (`v0.1.0`)** | Loads official upstream FP4/FP8 checkpoints (like `Inkling-2-Mini` + `DSpark`) directly with zero offline conversion (`A=BF16` on Xe2). | When an official native FP4/FP8 model + drafter already exists and you want zero conversion step. |
| **`XeBit3`** | **`3.255 bpw`** (`-24%` VRAM) | `xebit3` (32w → 3×u32) | **Next (`v0.2.0`)** | Same `u_pack`/`d_row` layout as `XeBit4` at 3 bits. 64-layer causal validation complete on `Qwen3.8-27B` (`WT2 PPL 8.33` vs `7.80` BF16). | Fitting 27B–33B models comfortably into 16–24 GB cards or gaining extra memory-bandwidth decode speed. |
| **`XeBit<X.Y>m`** | Mixed `2 / 3 / 4 bpw` | Per-projection mixed | **R&D Roadmap** | Exploits the `+17 dB` SNR gap between Full-Attention projections and MLP/GDN layers to mix bitwidths per layer/projection. | Squeezing 30B+ models into 12–16 GB VRAM budgets without collapsing attention quality. |

---

## Which Model Should I Pick?

| If your priority is… | Pick this model | Architecture | Ready-to-run Checkpoint | Highlight on 1× B70 (Model-Card Sampling) |
|---|---|---|---|---|
| **Fastest all-around chat & coding** | **Gemma-4-26B-A4B-XeBit4** | 128-expert MoE + shared KV | [`SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ) | **`96.6 → 116.9 tok/s`** (`0K`), **`78.3 tok/s`** at `32K` in just **`15.4 GiB`** |
| **Fastest lossless reasoning & English code** | **Inkling-2-Mini** (native + DSpark) | 24L looped NVFP4/MXFP8 + DSpark | Upstream unmodified checkpoint (`model` + `mtp.safetensors`) | **`52.6 → 100.5 tok/s`** (`DSpark K=5`, **14/14 bit-exact** at `T=1.0`) |
| **Deep reasoning & very long context (32K–198K)** | **Qwen3.8-27B-XeBit4** | 48 Gated DeltaNet + 16 FullAttn | [`SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ) *(or [`-BC`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-BC))* | **`29.4 → 32.7 tok/s`** (**4/4 bit-exact**), **`21.6 tok/s`** at `32K` in **`19.2 GiB`** |
| **Maximum dense 33B knowledge (short/mid ctx)** | **Nanbeige4.3-33B-XeBit4** | 64-layer dense Llama GQA | [`SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ) | **`25.6 → 29.5 tok/s`** (`0K`, ~98% GDDR6 roofline), **`20.6 GiB`** @ 4K |

> **Tip on `Qwen3.8-27B` checkpoints:** Both `-BC` (`v1` RTN + BiasCorr, benchmarked below) and `-GPTQ` (`v2` Full-H GPTQ, higher quality, identical `hf_int4_g16/1` binary format) load identically in `xe-serve`.

---

## Which Intel Arc GPU Fits What?

Every kernel module in `xe-serve` is compiled and **0-spill verified** via `.ze_info` for both **`bmg_g21`** and **`bmg_g31`**, plus portable **SPIR-V (`.spv`)** fallback (`--force-spirv`, verified `max_abs_logit = 0.00000000` vs AOT on `bmg_g31`).

| Intel Arc GPU | Architecture | Usable VRAM | Verification Status | What Fits Comfortably (with `1.00 GiB` safety reserve) |
|---|---|---:|---|---|
| **Arc B570 / B580** (10–12 GB) | `bmg_g21` | `~9.5–11.4 GiB` | AOT built & 0-spill verified *(live run pending)* | 7B–14B `XeBit4` models (`Llama`, `Qwen3` dense, `Qwen3.5-9B`). |
| **Arc Pro B50** (16 GB) | `bmg_g21` | `~15.1 GiB` | AOT built & 0-spill verified *(live run pending)* | **`Gemma-4-26B-A4B-XeBit4`** @ 4K (`13.91 GiB`, `bf16-shared`), plus 9B–14B models at long context. |
| **Arc Pro B60** (24 GB) | `bmg_g21` | `~22.8 GiB` | AOT built & 0-spill verified *(live run pending)* | **`Gemma-4-26B`** (`32K`, `15.4 GiB`), **`Qwen3.8-27B`** (`32K`, `19.2 GiB`), **`Inkling-2 + DSpark`** (`8K–32K`, `19.2–21.2 GiB`), **`Nanbeige4.3-33B`** (`4K`, `20.6 GiB`). |
| **Arc Pro B65** (24 GB) | `bmg_g31` | `~22.8 GiB` | Same `bmg_g31` AOT as B70 *(live run pending)* | Same 24 GB lineup as Arc Pro B60 above. |
| **Arc Pro B70** (32 GB) | `bmg_g31` | `~30.3 GiB` | **Live-verified across 4/4 models up to 32K** | All 4 models up to `32K+`. Upper-context headroom (`[untested arithmetic]`): `Qwen3.8-27B` `~198K` tokens (`(30.30 − 1.0 − 17.18) GiB / 64 KiB`); `Gemma-4` `256K` w/ `int8-shared`. |
| **Other Intel Xe2 / Xe3 GPUs** | `.spv` | Any | Portable SPIR-V JIT *(verified forced on `bmg_g31`; untested on other GPUs)* | Automatic fallback when no matching `.bin` exists. |

---

## Verified Performance (1× Intel Arc Pro B70 32 GB, Model-Card Default Sampling)

All rates below were measured live on a single **Intel Arc Pro B70 (`0xe223`, `bmg_g31`, `30.30 GiB` usable VRAM, 230 W cap)** on Linux `7.0.0-29-generic` (`intel-opencl-icd 26.05.37020.3-1`, `intel-ocloc 26.05.37020.3-1`, `libigc2 2.28.4-4`, `C=1`, isolated `card0`). All public `tok/s` numbers use **model-card default sampling** (`--greedy` is used for exactness and cross-engine parity checks only).

### 0K Decode & Speculative Acceleration (`seed=42`, `max_tokens=256`, `--stop-on-eos`)

| Model | Precision `(W / A / KV)` | Sampling (Model Card) | VRAM @ 4K | Serial Decode (`tok/s`) | Speculative Decode (`tok/s`) | Exactness (`drafted == serial`) |
|---|---|---|---:|---:|---:|---|
| **Inkling-2-Mini** (native unmodified) | `L0–L19 NVFP4 / L20–L23 MXFP8 / rest BF16` / `A=BF16`¹ / `KV=BF16` | `T=1.0, top_p=1.0` | `18.64 GiB` (w/ DSpark) | `52.61` (`code`/`math`), `52.74` (`reasoning`) | **`95.97`** (`DSpark K=3`, `code`) / **`100.45`** (`K=5`, `code`) / **`80.41`** (`K=3`, `math`) / **`59.05`** (`K=3`, `reasoning`) | **14 / 14 `EXACT=True`** bit-for-bit (`T=1.0`, `M=1..14` M-invariant) |
| **Gemma-4-26B-A4B-XeBit4** | `XeBit4` (`hf_int4_g16`) / `A=BF16` (`W4A8` prefill) / `KV=bf16-shared` | `T=1.0, top_p=0.95, top_k=64` | `13.91 GiB` | **`96.64`** (`code`), `96.45` (`math`), `96.09` (`reasoning`), `96.40` (`spanish`) | **`101.23`** (`Suffix-4`, `code`) / **`116.94`** (`Suffix-4`, `math`) | Target-Sample Matching (lossless distribution; greedy `160`-tok `EXACT=True`) |
| **Qwen3.8-27B-XeBit4** | `XeBit4` (`hf_int4_g16` + `bias_corr`) / `A=BF16` (`W4A8` prefill) / `KV=BF16` + `FP32 GDN` | `T=1.0, top_p=0.95, top_k=20` | `17.30 GiB` | **`29.02`** (`code`), `29.42` (`math`), `28.71` (`reasoning`), `28.82` (`spanish`) | **`31.68`** (`code`) / **`32.73`** (`math`) / **`32.06`** (`reasoning`) / **`32.45`** (`spanish`) (`Suffix-4`) | **4 / 4 `EXACT=True`** bit-for-bit at `T=1.0` (`255/255` tokens, `R1(a)` GDN rollback) |
| **Nanbeige4.3-33B-XeBit4** | `XeBit4` (`hf_int4_g16`) / `A=BF16` (`W4A8` prefill²) / `KV=BF16` | `T=0.6, top_p=0.95` | `20.55 GiB` | **`25.62`** (`code`/`math`), `25.74` (`spanish`), `26.22` (`capital`) | **`26.61`** (`code`) / **`29.54`** (`math`, `40.5%` accept) / **`27.28`** (`spanish`) (`Suffix-4`) | Target-Sample Matching (lossless distribution; `4/4` boundary greedy `EXACT=True`) |

> ¹ **Inkling-2-Mini Numeric Disclosure (`ADR-005`):** The upstream checkpoint's `hf_quant_config.json` specifies per-token activation quantization (NVFP4 on L0–L19, MXFP8 on L20–L23) for NVIDIA hardware. Both `vllm-inkling2-xpu` and `xe-serve` compute MoE matmuls with **BF16 activations (`A=BF16`)**. On non-English Spanish prompts, Inkling-2-Mini's bundled `mtp.safetensors` drafter acceptance drops to `~7.8–9%` in both `xe-serve` (`52.67 -> 37.99 tok/s`) and `vllm-inkling2-xpu` (`24.22 -> 12.56 tok/s`); omit `--dspark` for Spanish-heavy workloads.
> ² **W4A8 INT32 Accumulator Bound:** `unpack_k32_s8` decodes `(nib − 8) · u` (`u ∈ [1, 16]`, `|w| <= 128`) against INT8 activations (`|x| <= 127`), bounding each K-element product to `<= 16,256` (`INT32_MAX / 16,256 = 132,104`). Layers with `K > 131,072` fall back to FP32-accumulating `W4A16` slices.

### Long-Context Depth Scaling (`8K` & `32K`, Model-Card Default Sampling)

| Model | `8K` VRAM | `8K` Prefill (`tok/s`) | `8K` Decode (`tok/s`) | `32K` VRAM | `32K` Prefill (`tok/s`) | `32K` Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| **Inkling-2-Mini** (serial / `DSpark K=3`) | `19.22 GiB` | `~141` (SIMT I-0) | `45.57` / **`56.38`** (`EXACT=True`) | `21.18 GiB` | `~141` (SIMT I-0) | `40.93` / **`44.12`** (`EXACT=True`) |
| **Gemma-4-26B-A4B-XeBit4** (`bf16-shared`) | `14.12 GiB` | **`1915.5`** (`4.28 s`) | **`86.31`** | `15.42 GiB` | **`1003.4`** (`32.66 s`) | **`78.27`** |
| **Qwen3.8-27B-XeBit4** (48 GDN + 16 FullAttn) | **`17.68 GiB`** | **`782.6`** (`10.47 s`) | **`27.61`** | **`19.18 GiB`** | **`370.6`** (`88.43 s`) | **`21.62`** |
| **Nanbeige4.3-33B-XeBit4** (64 FullAttn) | `21.77 GiB` | `304.1` (`26.94 s`) | **`17.74`** | `26.64 GiB` | `87.0` (`376.84 s`) | **`10.04`** |

---

## Verification, Parity & Hardening Summary

| Check | Result |
|---|---|
| **Zero-Spill Kernel Gate (`.ze_info` on `bmg_g21` & `bmg_g31`)** | **0 register spills** across 100% of kernels in `xe2_ops` (30/30), `inkling2_ops` (41/41), `qwen3_gdn` (7/7), `inkling2_dspark` (14/14), `hf_int4_kernels` (71/71), and all **60/60 dispatched kernels** in `hf_int4_kernels_decode128` (7 unused `m128_n16` variants are never instantiated). |
| **AOT (`bmg_g31`) vs `--force-spirv` JIT** | **`max_abs_logit = 0.00000000`**, `tokens_exact = True` on all 4 models (`Inkling-2`, `Gemma-4`, `Nanbeige4.3`, `Qwen3.8`). |
| **Cross-Engine Parity vs vLLM (`Inkling-2-Mini`)** | `7/7` top-1 match (`mean_lp_diff = 0.014–0.016`), `4/6` full greedy sequence exact (`kl20 = 0.000008–0.000383`, including SWA 1024 crossing) vs `vllm-inkling2-xpu`. |
| **Cross-Engine Parity vs vLLM (`Qwen3.8-27B-XeBit4`)** | `4/4` top-1 match (`capital`, `code`, `math`, `spanish`), `2/4` full `32/32` greedy exact (`code` `kl20=0.000132`, `spanish` `kl20=0.004297`, `math` `22/32` `kl20=0.000569`) vs `vllm/vllm-openai-xpu:v0.31.0`. |
| **Native C++20 Tokenizer vs `transformers.AutoTokenizer`** | **12 / 12 prompts (3/model) `exact=True` & `roundtrip=1`** across all 4 models (`215–636 ms` load; covers ASCII, Latin-1/Extended, Greek, Cyrillic, Arabic, Hebrew, CJK, Kana, Hangul; scripts like Thai/Armenian/Georgian use basic splitting). |
| **Boundary & Speculative Rollback Exactness** | `Gemma-4` 5/5 (`1, 127, 128, 129, SWA 1024`); `Nanbeige4.3` 4/4 (`1, 127, 128, 129`); `Qwen3.8` 7/7 (`1, 3, 4, 5, 127, 128, 129` GDN `R1(a)` rollback); `Inkling-2` 14/14 (`serial == DSpark`). |
| **OpenAI HTTP/SSE Server (`tests/test_http_server.py`)** | **4 / 4 models PASS**: `/health`, `/v1/models`, non-stream + SSE (`include_usage`), Spanish UTF-8 (`ñ`, `á`, `¿`, `U+FFFD` validation), `reasoning_content` split, back-to-back state reset (`exact_repeat_after_req2=True`), UTF-8-aligned stop-string holdback, chunked-overflow (`413`) + 200 KiB JSON nesting (`400`) crash-resistance, opt-in `--cors-origin` (disabled by default), `SO_RCVTIMEO`/`SO_SNDTIMEO`, 16-connection cap (`503`), clean `SIGTERM` drain (`rc=0`). |
| **Fail-Closed Loader & VRAM OOM Guard (`DNR-014`)** | Enforces per-tensor dtype/shape checks, rejects `*.bias`, `rope_scaling`, `sliding_window`, `hidden_act != silu`, unknown `model_type`, invalid `--kernels`, `maxMemAllocSize`, and `1.00 GiB` VRAM headroom reserve. |

---

## Quick Start

### 1. Prerequisites (Linux)
- **Runtime:** Intel Level Zero loader (`libze-dev` / `libze1`) and Intel Compute Runtime (`intel-level-zero-gpu`).
- **Build:** `cmake >= 3.20`, `g++` (C++20), `intel-ocloc`, and `python3` (used by `kernels/build_all.sh` to enforce the `.ze_info` 0-spill gate).
- **Optional test scripts only:** `python3` with `numpy` and `transformers`/`tokenizers` (not required to build or run `xe-serve`).

### 2. Build Kernels & `xe-serve`
```bash
git clone https://github.com/SergiioB/xe-serve.git
cd xe-serve

# Compile AOT kernels for bmg_g21 + bmg_g31 + portable SPIR-V (enforces 0-spill gate)
./kernels/build_all.sh

# Build standalone C++20 binary (zero Python/PyTorch)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/xe-serve --version
```

### 3. Serve via OpenAI-Compatible HTTP/SSE API
```bash
# Gemma-4-26B-A4B-XeBit4 (fastest all-around, 13.9 GiB @ 4K, 15.4 GiB @ 32K)
./build/xe-serve serve --model /path/to/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ \
  --kv-dtype bf16-shared --suffix-draft 4 --max-seq 32768 --port 8000

# Inkling-2-Mini (native unmodified NVFP4+MXFP8 + DSpark K=3 lossless drafting)
./build/xe-serve serve --model /path/to/Inkling-2-Mini \
  --dspark 3 --max-seq 32768 --port 8000

# Qwen3.8-27B-XeBit4 (48 GDN + 16 FullAttn, 19.2 GiB @ 32K)
./build/xe-serve serve --model /path/to/Qwen3.8-27B-HF-INT4-G16-GPTQ \
  --suffix-draft 4 --max-seq 32768 --port 8000

# Nanbeige4.3-33B-XeBit4 (dense no-bias Llama/Qwen3 XeBit4)
./build/xe-serve serve --model /path/to/Nanbeige4.3-33B-HF-INT4-G16-GPTQ \
  --suffix-draft 4 --max-seq 8192 --port 8000
```

Query with any OpenAI SDK, Open WebUI, or `curl` (pass `--cors-origin http://localhost:3000` if calling directly from a browser app):
```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Explain Gated DeltaNet in two sentences."}],
    "max_tokens": 256,
    "stream": true
  }'
```

### 4. Direct CLI Chat (Zero Python)
```bash
./build/xe-serve --model /path/to/Qwen3.8-27B-HF-INT4-G16-GPTQ --suffix-draft 4 \
  --chat "Write a clean C++20 LRU cache." --max-tokens 512
```

### 5. Verification Suites
```bash
# AOT vs SPIR-V logit & token bit-exactness
python3 tests/test_parity.py --model /path/to/model --check-logits

# OpenAI HTTP/SSE server end-to-end & crash-resistance verification
python3 tests/test_http_server.py --model /path/to/model -- --suffix-draft 4
```

---

## Architecture & Design Records

Hardware roofline math, kernel contracts, and peer-reviewed design decisions live in [`docs/adr/`](docs/adr/README.md):
- [`ADR-001`](docs/adr/ADR-001-drafting-architecture.md) — Speculative drafting architecture & Target-Sample Matching
- [`ADR-002`](docs/adr/ADR-002-prefill-m128-xmx.md) — `M=128` XMX prefill kernels
- [`ADR-003`](docs/adr/ADR-003-compressed-kv-k8v4-no-dnr051.md) — Compressed KV cache design
- [`ADR-004`](docs/adr/ADR-004-engine-abstraction-multimodel-http-tp2.md) — Multi-model engine, OpenAI HTTP/SSE server & TP2 roadmap
- [`ADR-005`](docs/adr/ADR-005-inkling2-mini-native-nvfp4-mxfp8-dspark.md) — Inkling-2-Mini native NVFP4 + MXFP8 + DSpark
- [`ADR-006`](docs/adr/ADR-006-qwen3-hybrid-gdn-dflash2.md) — Qwen3.5 / Qwen3.8 Hybrid GDN + FullAttn & `R1(a)` rollback

Related project: [Intel Arc Pro B70 Inference Cookbook](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook).

## License

Licensed under the [Apache License 2.0](LICENSE).
