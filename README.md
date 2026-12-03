# xe-serve

**Standalone C++20 / Intel Level Zero LLM inference engine & OpenAI-compatible HTTP/SSE server for Intel Arc Xe2 GPUs (Arc Pro B50 / B60 / B65 / B70, Arc B570 / B580).**

- **Compact standalone C++20 binary (`~890 KiB` executable + `~28 MiB` compiled OpenCL/Level-Zero kernel bundle built by `kernels/build_all.sh`)** — **zero Python, zero PyTorch, zero vLLM, zero Docker, zero external runtime dependencies** beyond `libze_loader` and POSIX threads.
- **4 verified model architectures** out of the box (strictly fail-closed on unsupported variants):
  1. **`Inkling-2-Mini`** (`inkling2_loop`) — native unmodified **NVFP4 + MXFP8 + BF16** checkpoint + native **DSpark** speculative drafter (`mtp.safetensors`).
  2. **`Gemma-4-26B-A4B-XeBit4`** (`gemma4` / `gemma4_text`) — `XeBit4` (`hf_int4_g16` / `xebit4`) 128-expert MoE + `Suffix-4` drafting + `bf16` / `bf16-shared` / `int8-shared` KV.
  3. **`Qwen3.8-27B-XeBit4`** (`Qwen3HybridEngine`: dense `qwen3_5` / `qwen3_5_text`) — 48 **Gated DeltaNet (GDN)** recurrent layers + 16 FullAttn + `attn_output_gate` + exact `R1(a)` GDN state rollback for speculative verification.
  4. **`Nanbeige4.3-33B-XeBit4`** (`LlamaDenseEngine`: dense no-bias SiLU RoPE `llama` / `qwen3`, `head_dim ∈ {128, 256}`, `rope_scaling = null`, `sliding_window = null`) — `XeBit4` dense GQA (`q_norm`/`k_norm` optional).
- **Native C++20 `Tokenizer`** (`src/tokenizer.{hpp,cpp}`) — reads HuggingFace `tokenizer.json` directly (`o200k_base`, `qwen2`, `Metaspace`, `ReplaceSpace` + `<0xNN>` byte fallback), **12/12 prompts (3 per model) bit-exact vs `transformers.AutoTokenizer`** across English, Spanish, and C++ code (covers ASCII, Latin-1/Extended, Greek, Cyrillic, Arabic, Hebrew, CJK, Kana, Hangul; some other scripts such as Thai, Armenian, and Georgian fall back to basic splitting). Includes strict UTF-8 streaming validation (`U+FFFD` replacement) and `reasoning_content` / `content` splitting (`<think>`, `<|content_thinking|>`, `<|channel>thought`).
- **OpenAI HTTP/1.1 + SSE server** (`xe-serve serve`) — `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE + non-streaming, `reasoning_content` + `content`, exact `usage` and `timings`, holdback stop-string filtering), `/v1/completions`. Binds `127.0.0.1` with CORS disabled by default (opt-in via `--cors-origin`), bounded JSON nesting depth (`128`), overflow-safe chunked decoding, `SO_RCVTIMEO`/`SO_SNDTIMEO`, connection cap (`16`), and clean worker-thread drain on `SIGTERM`.
- **Portable across Intel Xe2 GPUs**:
  - `./kernels/build_all.sh` compiles AOT binaries for both **`bmg_g21`** (Arc Pro B50 / B60, Arc B570 / B580) and **`bmg_g31`** (Arc Pro B65 / B70), plus portable **SPIR-V (`.spv`)** fallback (`--force-spirv`, verified **`max_abs_logit = 0.00000000`** vs AOT on `bmg_g31`; untested on non-B70 GPUs).
  - Hard `.ze_info` register-spill gate in [`kernels/build_all.sh`](kernels/build_all.sh): **0 register spills** across **100% of kernels** in `xe2_ops` (30/30), `inkling2_ops` (41/41), `qwen3_gdn` (7/7), `inkling2_dspark` (14/14), and `hf_int4_kernels` (71/71) on both `bmg_g21` and `bmg_g31`, and **0 register spills across all 60 dispatched kernels** in `hf_int4_kernels_decode128` (7 unused tall `m128_n16` variants in that module are never instantiated or dispatched).

---

## Verified Performance (1× Intel Arc Pro B70 32 GB, Model-Card Default Sampling)

All rates below were measured live on a single **Intel Arc Pro B70 (`0xe223`, `bmg_g31`, `30.30 GiB` usable VRAM, 230 W cap)** on Linux `7.0.0-29-generic` (`intel-opencl-icd 26.05.37020.3-1`, `intel-ocloc 26.05.37020.3-1`, `libigc2 2.28.4-4`, `C=1`, isolated `card0`). All public `tok/s` numbers use **model-card default sampling** (`--greedy` is used for exactness and cross-engine parity checks only).

### 0K Decode & Speculative Acceleration (Model-Card Default Sampling, `seed=42`, `max_tokens=256`, `--stop-on-eos`)

| Model | Precision `(W / A / KV)` | Sampling (Model Card) | VRAM @ 4K | Serial Decode (`tok/s`) | Speculative Decode (`tok/s`) | Exactness (`drafted == serial`) |
|---|---|---|---:|---:|---:|---|
| **Inkling-2-Mini** (native unmodified) | `L0–L19 NVFP4 / L20–L23 MXFP8 / rest BF16` / `A=BF16`¹ / `KV=BF16` | `T=1.0, top_p=1.0` | `18.64 GiB` (w/ DSpark) | `52.61` (`code`/`math`), `52.74` (`reasoning`) | **`95.97`** (`DSpark K=3`, `code`) / **`100.45`** (`K=5`, `code`) / **`80.41`** (`K=3`, `math`) / **`59.05`** (`K=3`, `reasoning`) | **14 / 14 `EXACT=True`** bit-for-bit (`T=1.0`, `M=1..14` M-invariant) |
| **Gemma-4-26B-A4B-XeBit4** | `XeBit4` (`hf_int4_g16`) / `A=BF16` (`W4A8` prefill) / `KV=bf16-shared` | `T=1.0, top_p=0.95, top_k=64` | `13.91 GiB` | **`96.64`** (`code`), `96.45` (`math`), `96.09` (`reasoning`), `96.40` (`spanish`) | **`101.23`** (`Suffix-4`, `code`) / **`116.94`** (`Suffix-4`, `math`) | Target-Sample Matching (lossless distribution; greedy `160`-tok `EXACT=True`) |
| **Qwen3.8-27B-XeBit4** | `XeBit4` (`hf_int4_g16` + `bias_corr`) / `A=BF16` (`W4A8` prefill) / `KV=BF16` + `FP32 GDN` | `T=1.0, top_p=0.95, top_k=20` | `17.30 GiB` | **`29.02`** (`code`), `29.42` (`math`), `28.71` (`reasoning`), `28.82` (`spanish`) | **`31.68`** (`code`) / **`32.73`** (`math`) / **`32.06`** (`reasoning`) / **`32.45`** (`spanish`) (`Suffix-4`) | **4 / 4 `EXACT=True`** bit-for-bit at `T=1.0` (`255/255` tokens, `R1(a)` GDN rollback) |
| **Nanbeige4.3-33B-XeBit4** | `XeBit4` (`hf_int4_g16`) / `A=BF16` (`W4A8` prefill²) / `KV=BF16` | `T=0.6, top_p=0.95` | `20.55 GiB` | **`25.62`** (`code`/`math`), `25.74` (`spanish`), `26.22` (`capital`) | **`26.61`** (`code`) / **`29.54`** (`math`, `40.5%` accept) / **`27.28`** (`spanish`) (`Suffix-4`) | Target-Sample Matching (lossless distribution; `4/4` boundary greedy `EXACT=True`) |

> ¹ **Inkling-2-Mini Numeric Disclosure (`ADR-005`):** The upstream checkpoint's `hf_quant_config.json` specifies per-token activation quantization (NVFP4 on L0–L19, MXFP8 on L20–L23) for NVIDIA hardware. Both `vllm-inkling2-xpu` and `xe-serve` compute MoE matmuls with **BF16 activations (`A=BF16`)**. On non-English Spanish prompts, Inkling-2-Mini's bundled `mtp.safetensors` drafter acceptance drops to `~7.8–9%` in both `xe-serve` (`52.67 -> 37.99 tok/s`) and `vllm-inkling2-xpu` (`24.22 -> 12.56 tok/s`); omit `--dspark` for Spanish-heavy workloads.
> ² **W4A8 INT32 Accumulator Bound:** `unpack_k32_s8` decodes `(nib - 8) * u` (`u ∈ [1, 16]`, `|w| <= 128`) against INT8 activations (`|x| <= 127`), bounding each K-element product to `<= 16,256` (`INT32_MAX / 16,256 = 132,104`). Layers with `K > 131,072` fall back to FP32-accumulating `W4A16` slices.

### Long-Context Depth Scaling (`8K` & `32K`, Model-Card Default Sampling)

| Model | `8K` VRAM | `8K` Prefill (`tok/s`) | `8K` Decode (`tok/s`) | `32K` VRAM | `32K` Prefill (`tok/s`) | `32K` Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| **Inkling-2-Mini** (serial / `DSpark K=3`) | `19.22 GiB` | `~141` (SIMT I-0) | `45.57` / **`56.38`** (`EXACT=True`) | `21.18 GiB` | `~141` (SIMT I-0) | `40.93` / **`44.12`** (`EXACT=True`) |
| **Gemma-4-26B-A4B-XeBit4** (`bf16-shared`) | `14.12 GiB` | **`1915.5`** (`4.28 s`) | **`86.31`** | `15.42 GiB` | **`1003.4`** (`32.66 s`) | **`78.27`** |
| **Qwen3.8-27B-XeBit4** (48 GDN + 16 FullAttn) | **`17.68 GiB`** | **`782.6`** (`10.47 s`) | **`27.61`** | **`19.18 GiB`** | **`370.6`** (`88.43 s`) | **`21.62`** |
| **Nanbeige4.3-33B-XeBit4** (64 FullAttn) | `21.77 GiB` | `304.1` (`26.94 s`) | **`17.74`** | `26.64 GiB` | `87.0` (`376.84 s`) | **`10.04`** |

---

## Verification & Parity Summary

| Check | Result |
|---|---|
| **AOT (`bmg_g31`) vs `--force-spirv` JIT** | **`max_abs_logit = 0.00000000`**, `tokens_exact = True` on all 4 models (`Inkling-2`, `Gemma-4`, `Nanbeige4.3`, `Qwen3.8`) |
| **Cross-Engine Parity vs vLLM (`Inkling-2-Mini` vs `vllm-inkling2-xpu`)** | `7/7` top-1 match (`mean_lp_diff = 0.014–0.016`), `4/6` full greedy sequence exact (`kl20 = 0.000008–0.000383`, including SWA 1024 crossing) |
| **Cross-Engine Parity vs vLLM (`Qwen3.8-27B-XeBit4` vs `vllm/vllm-openai-xpu:v0.31.0`)** | `4/4` top-1 match (`capital`, `code`, `math`, `spanish`), `2/4` full `32/32` greedy sequence exact (`code` `kl20=0.000132`, `spanish` `kl20=0.004297`, `math` `22/32` `kl20=0.000569`) |
| **Native C++20 Tokenizer vs `transformers.AutoTokenizer`** | **12 / 12 prompts (3/model) `exact=True` & `roundtrip=1`** across all 4 models (`215–636 ms` load time) |
| **Boundary & Speculative Rollback Exactness** | `Gemma-4` 5/5 (`1, 127, 128, 129, SWA 1024`); `Nanbeige4.3` 4/4 (`1, 127, 128, 129`); `Qwen3.8` 7/7 (`1, 3, 4, 5, 127, 128, 129` GDN `R1(a)` rollback); `Inkling-2` 14/14 (`serial == DSpark`) |
| **Live OpenAI HTTP/SSE Server (`tests/test_http_server.py`)** | **4 / 4 models PASS**: `/health`, `/v1/models`, non-stream + SSE stream (`include_usage`), Spanish UTF-8 (`ñ`, `á`, `¿`), `reasoning_content` split, back-to-back state reset (`exact_repeat_after_req2=True`), stop-string holdback, chunked-overflow (`413`) + 200 KiB JSON nesting (`400`) crash-resistance, HTTP `404`/`400`, clean `SIGTERM` (`rc=0`) |
| **Fail-Closed Loader & VRAM OOM Guard** | Enforces `DNR-014` per-tensor dtype/shape checks, rejects `*.bias`, `rope_scaling`, `sliding_window`, unknown `model_type`, invalid `--kernels`, `maxMemAllocSize`, and `1.00 GiB` VRAM reserve (clean `rc=1` before GPU upload on oversized `--max-seq`) |

---

## Hardware Portability & Claim Boundaries

| GPU | Target | Usable VRAM | Status & Supported Models |
|---|---|---:|---|
| **Intel Arc Pro B70** | `bmg_g31` | `~30.3 GiB` | **Live-verified** on all 4 models up to `32K`. Upper-context headroom (`[untested arithmetic]`): `Qwen3.8-27B` `~198K` tokens (`(30.30 - 1.0 - 17.18) GiB / 64 KiB`); `Gemma-4` `256K` w/ `int8-shared`. |
| **Intel Arc Pro B65** | `bmg_g31` | `~22.8 GiB` | Same `bmg_g31` AOT binaries; **VRAM arithmetic** fits `Gemma-4` (`32K`), `Qwen3.8-27B` (`32K`, `19.18 GiB`), `Inkling-2-Mini + DSpark` (`8K`, `19.22 GiB`), `Nanbeige4.3` (`4K`, `20.55 GiB`). Live B65 hardware run pending. |
| **Intel Arc Pro B60** | `bmg_g21` | `~22.8 GiB` | `bmg_g21` AOT binaries compiled & 0-spill verified via `.ze_info`; same VRAM envelope as B65. Live B60 hardware run pending. |
| **Intel Arc Pro B50 / Arc B580** | `bmg_g21` | `~15.1 / 11.4 GiB` | `bmg_g21` AOT binaries compiled & 0-spill verified. Fits `Gemma-4-26B` (`13.91 GiB` on B50 16 GB at 4K) and smaller `XeBit4` models (e.g. `Qwen3.5-9B`, Llama/Qwen3 7B–14B). Live hardware run pending. |
| **Other Intel Xe2 / Xe3 GPUs** | `.spv` | Any | Portable SPIR-V JIT fallback (`--force-spirv` verified bit-exact against AOT on `bmg_g31`; untested on other GPU families). |

---

## Quick Start

### 1. Prerequisites (Linux)
- **Runtime:** Intel Level Zero loader (`libze-dev` / `libze1`) and Intel Compute Runtime (`intel-level-zero-gpu`).
- **Build:** `cmake >= 3.20`, `g++` (C++20), `intel-ocloc`, and `python3` (used by `kernels/build_all.sh` to enforce the `.ze_info` 0-spill gate).
- **Optional test scripts only:** `python3` with `numpy` and `transformers`/`tokenizers` (not required by `xe-serve` itself).

### 2. Build Kernels & `xe-serve`
```bash
# Compile AOT kernels for bmg_g21 + bmg_g31 + portable SPIR-V (enforces 0-spill gate)
./kernels/build_all.sh

# Build standalone C++20 binary (zero Python/PyTorch)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/xe-serve --version
```

### 3. Serve via OpenAI-Compatible HTTP/SSE API
```bash
# Inkling-2-Mini (native NVFP4+MXFP8) with DSpark K=3 speculative decoding
./build/xe-serve serve --model /path/to/Inkling-2-Mini --dspark 3 --max-seq 32768 --port 8000

# Gemma-4-26B-A4B-XeBit4 with shared BF16 KV and Suffix-4 drafting
./build/xe-serve serve --model /path/to/gemma-4-26B-A4B-XeBit4 --kv-dtype bf16-shared --suffix-draft 4 --max-seq 32768 --port 8000

# Qwen3.8-27B-XeBit4 (48 GDN + 16 FullAttn) with Suffix-4 drafting
./build/xe-serve serve --model /path/to/Qwen3.8-27B-XeBit4 --suffix-draft 4 --max-seq 32768 --port 8000

# Nanbeige4.3-33B-XeBit4 (dense no-bias Llama/Qwen3 XeBit4)
./build/xe-serve serve --model /path/to/Nanbeige4.3-33B-XeBit4 --suffix-draft 4 --max-seq 8192 --port 8000
```

Query with any OpenAI client or `curl` (pass `--cors-origin http://localhost:3000` if calling from a browser app):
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
./build/xe-serve --model /path/to/Qwen3.8-27B-XeBit4 --suffix-draft 4 \
  --chat "Write a C++20 LRU cache." --max-tokens 512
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

Detailed hardware roofline math, kernel contracts, and peer-reviewed design decisions live in [`docs/adr/`](docs/adr/README.md):
- [`ADR-001`](docs/adr/ADR-001-drafting-architecture.md) — Speculative drafting architecture & Target-Sample Matching
- [`ADR-002`](docs/adr/ADR-002-prefill-m128-xmx.md) — `M=128` XMX prefill kernels
- [`ADR-003`](docs/adr/ADR-003-compressed-kv-k8v4-no-dnr051.md) — Compressed KV cache design
- [`ADR-004`](docs/adr/ADR-004-engine-abstraction-multimodel-http-tp2.md) — Multi-model engine, OpenAI HTTP/SSE server & TP2 roadmap
- [`ADR-005`](docs/adr/ADR-005-inkling2-mini-native-nvfp4-mxfp8-dspark.md) — Inkling-2-Mini native NVFP4 + MXFP8 + DSpark
- [`ADR-006`](docs/adr/ADR-006-qwen3-hybrid-gdn-dflash2.md) — Qwen3.5 / Qwen3.8 Hybrid GDN + FullAttn & `R1(a)` rollback

## License

Licensed under the [Apache License 2.0](LICENSE).
