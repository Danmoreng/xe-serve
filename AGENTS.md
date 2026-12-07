# AGENTS.md — `xe-serve`

Standalone C++20 Level-Zero inference engine with custom 0-spill Xe2 (Battlemage) OpenCL kernels for Intel Arc Pro B50 / B60 / B70 GPUs. Native C++20 binary: no Python runtime or PyTorch required; an optional official Docker image is published at `ghcr.io/sergiiob/xe-serve` (since `v0.7.1`).

> **Upgrading to `v0.8.0`?** Start with [`docs/AGENT-UPGRADE-v0.8.0.md`](docs/AGENT-UPGRADE-v0.8.0.md). For the `v0.7.x` hop, see [`docs/AGENT-UPGRADE-v0.7.1.md`](docs/AGENT-UPGRADE-v0.7.1.md) (native or GHCR Docker upgrade commands, ready-to-run `v0.7.1` commands, control switches). Coming from `v0.6.0`, follow [`docs/AGENT-UPGRADE-v0.7.0.md`](docs/AGENT-UPGRADE-v0.7.0.md) first (mandatory `kernels/build_all.sh` kernel-pack rebuild — `v0.6.0` packs are ABI-incompatible — zero-surprise behavioral delta, and verification checklist). Older hops: [`docs/AGENT-UPGRADE-v0.6.0.md`](docs/AGENT-UPGRADE-v0.6.0.md) (`v0.5.0` -> `v0.6.0`) and [`docs/AGENT-UPGRADE-v0.5.0.md`](docs/AGENT-UPGRADE-v0.5.0.md) (`v0.4.x` -> `v0.5.0`).

## Repo map

- `src/` — Engine, Level-Zero runtime (`l0_runtime.*`), model engines (`qwen4_model.*`, `qwen3_hybrid_model.*`, `gemma4_model.*`, `inkling2_model.*`, `llama_model.*`), HTTP protocols (`http_server.*`, `anthropic_api.hpp`, `responses_api.hpp`, `proto_common.hpp`), prefix cache (`qwen4_prefix_cache.hpp`), loop adapter (`qwen4_loop_adapter.hpp`), harness launcher (`agent_launcher.hpp`).
- `kernels/` — OpenCL C sources + AOT packs (`*_bmg_g21.bin`, `*_bmg_g31.bin`, `*.spv`) built via `kernels/build_all.sh`.
- `tools/` — `xe_census.py` (unified safetensors/GGUF effective-bpw census & fit table), `convert_ngram_lm4.py`, `quantize_gemma4_12b_xebit4.py` (dense `gemma-4-12B-it` BF16 -> `XeBit4`).
- `docs/` — `AGENT-UPGRADE-v0.5.0.md` to `AGENT-UPGRADE-v0.8.0.md` (per-version upgrade guides & checklists), `QUANTIZATION-TIERS.md` (4-tier ladder & GPU picker), `BENCHMARKS.md`, `DRAFTING-ARCHITECTURE.md`, `CASCADIA.md` (when to use open-source Cascadia, shared vs separate files, planned Cascadia-side adapter; OSS `labscommunity/cascadia` only).
- `tests/` — `audit_static.py` (6 static gates), `release_smoke_matrix.py`, unit tests (`test_*.cpp`), `test_tool_calling.py`.
- `CHANGELOG.md` — Keep-a-Changelog release history. Update on every user-visible change.

## Setup & build (Linux native)

Requires `intel-level-zero-gpu`, `libze1`, `libze-dev`, `cmake`, `g++` (C++20).

```bash
./install.sh --install-bin          # verify SHA-256 kernel pack, build & install ~/.local/bin/xe-serve
cmake --build build -j              # incremental C++ rebuild
./kernels/build_all.sh              # rebuild all AOT kernel packs + enforce 0-spill gate (needs ocloc)
```

## Quantization tiers & context defaults

One unified metric computed by `python3 tools/xe_census.py <dir|gguf> --int8-runtime-head`:
`effective_bpw = 8 * decoder_weight_bytes / decoder_params` (host/NVMe PLE engram and MTP/shadow heads reported separately).

6 final tiers (`docs/QUANTIZATION-TIERS.md`), zero overlap:
- **Mini (`~2.8 bpw`)** — `1× B50 (16 GB)` (35B MoE; smaller models run Compact/Standard on B50).
- **Compact (`4.1 bpw`)** — `1× B60 (24 GB)` (`192K` BF16 KV).
- **Standard (`4.9 bpw`)** — `1× B70 (32 GB)` daily driver (`384K–448K`) / `2× B50` (`320K`).
- **High (`5.5 bpw`)** — byte-matched to `UD-Q4_K_XL`; `1× B70` (`256K–320K`) / `2× B50` (`256K`).
- **Ultra (`6.2 bpw`)** — max `1× B70` quality (`192K`) / `2× B60` (`768K`) / `2× B70` (`1M`).
- **Max (`8.3 bpw`)** — all-INT8 near-lossless (`2× B60` `320K`, `2× B70` `768K–1M`).

**Context rule:** Never default recipes or auto-sizers to `128K` or low contexts when GPU VRAM fits more. Default to the largest practical context window up to `max_position_embeddings` (`1,048,576` on Qwen4).

## Invariants & verification

- **0-spill kernel gate:** Every dispatched OpenCL kernel must compile with 0 spills on both `bmg_g21` and `bmg_g31`.
- **Fail closed:** Never infer tensor quant format from filenames or shapes; reject unknown formats, mismatched loop depths, or unsupported penalties cleanly.
- **DMA safety:** Never return or free a host vector before `l0_.sync()` after `l0_.h2d()`.
- **Public hygiene:** No private host paths, LAN IPs, credentials, or tool/agent attribution in commits, code, or docs.
- **Bit-exact speculative parity:** Greedy `--mtp-k > 0` and `--dflash` must match serial greedy (`ndiff = 0`). Opt-in `XE_G4DF_BATCH_VERIFY=1` (Gemma-4 dense) is outside this guarantee.

Run before every commit or release:

```bash
python3 tests/audit_static.py       # 6/6 static, ABI, warning, DMA & hygiene gates
python3 tests/release_smoke_matrix.py --model <dir> [--dflash <dir>] [--tp2]
```

## Community

- **Discord:** https://discord.gg/VvJ5urCfva (discussion, support, native B570/B580/B50/B60/B65 benchmarks, and contributor coordination for `xe-serve`).
