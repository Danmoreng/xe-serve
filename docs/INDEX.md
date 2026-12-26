# `xe-serve` Documentation & Skills Map

Fastest way for humans and coding agents to find the exact doc or skill without reading the whole repo.

## 1. Start Here (Pick Your Goal)

| I want to... | Open this |
|---|---|
| **Copy-paste the exact command for my GPU + RAM** | [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md#0-quick-copy-paste-i-have-x-gpu--y-ram--run-this) |
| **See what's new in `v0.19.0` & when to turn on each flag** | [`AGENT-UPGRADE-v0.19.0.md`](AGENT-UPGRADE-v0.19.0.md) *(prior: [`AGENT-UPGRADE-v0.18.0.md`](AGENT-UPGRADE-v0.18.0.md))* |
| **Look up a CLI flag or `XE_*` environment variable** | [`CLI-REFERENCE.md`](CLI-REFERENCE.md) |
| **Pick a quant tier (`KroQ` / EXL3 / XeBit), check roofline physics, or convert** | [`KROQ-GUIDE.md`](KROQ-GUIDE.md) · [`QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md) · [`QUANTIZATION-ROOFLINE.md`](QUANTIZATION-ROOFLINE.md) · [`EXL3-CONVERSION-GUIDE.md`](EXL3-CONVERSION-GUIDE.md) |
| **Check real-sampling benchmarks or release measurement rules** | [`BENCHMARKS.md`](BENCHMARKS.md) · [`RELEASE-CONDITIONS.md`](RELEASE-CONDITIONS.md) |
| **Understand speculative decoding (MTP, DFlash-2, Glimpse, DSpark, SoloSpec)** | [`DRAFTING-ARCHITECTURE.md`](DRAFTING-ARCHITECTURE.md) · [`GLIMPSE-TRAINING-GUIDE.md`](GLIMPSE-TRAINING-GUIDE.md) |
| **Run on a Lunar Lake / Panther Lake Linux laptop iGPU (UMA)** | [`LAPTOP-IGPU-GUIDE.md`](LAPTOP-IGPU-GUIDE.md) |
| **Run multi-PC distributed inference or Windows / AI PC** | [`CASCADIA.md`](CASCADIA.md) |

---

## 2. Full `docs/` Reference

| Document | Scope | Skip if... |
|---|---|---|
| [`KROQ-GUIDE.md`](KROQ-GUIDE.md) | **Flagship `KroQ` guide (`KRQ1`/`KRZ1`, Apache-2.0):** tier picker, verified `LFM3-1.7B` & `NVIDIA L4`/`Intel Xe2` numbers, and full BF16 → KroQ conversion & serving guide. | Not using or building KroQ checkpoints. |
| [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md) | GPU × RAM recipes (`B570`–`2× B70`), `v0.19.0` flag decision guide, community receipts, DeepSeek & GLM setup. | You already have a working launch command. |
| [`AGENT-UPGRADE-v0.19.0.md`](AGENT-UPGRADE-v0.19.0.md) | `v0.19.0` E2E Before/After table, opt-in flag rules, per-model flags, hardware caveats. | Looking for older releases (see `AGENT-UPGRADE-v0.5.0.md`–`v0.18.0.md`). |
| [`CLI-REFERENCE.md`](CLI-REFERENCE.md) | Exhaustive reference for every CLI command, flag, HTTP limit, and `XE_*` env var (incl. `XE_KROQ_*`). | You only need a quick card recipe. |
| [`EXL3-CONVERSION-GUIDE.md`](EXL3-CONVERSION-GUIDE.md) | Native EXL3 (`mul1`) conversion, compatibility checks (`xe_check_hf_quant.py`), and recipes across 9 families. | Using pre-quantized HF checkpoints directly. |
| [`QUANTIZATION-ROOFLINE.md`](QUANTIZATION-ROOFLINE.md) | Xe2 GDDR6 roofline math, `KroQ` & `4 bpw` EXL3 MBU/quality, and live Linux `hwmon` Watt / `J/tok` comparisons (EXL3 vs MXFP4, speculative energy). | Not auditing quant bandwidth or power. |
| [`QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md) | Unified `effective_bpw` census (`xe_census.py`) and `KroQ`/EXL3/MXFP4/XeBit quality-vs-VRAM ladders. | Already picked a checkpoint. |
| [`QUANTIZING-MODELS.md`](QUANTIZING-MODELS.md) | Offline conversion overview (`KroQ`, `EXL3`, `XeBit`, `gptq_sym4_g64`, PLE tables, sidecar extractors). | Not building custom quant packs. |
| [`BENCHMARKS.md`](BENCHMARKS.md) | Full real-sampling `4K–256K` curves, community submissions, and `xe-serve bench` / `xecores.com` schema. | Not auditing or submitting benchmark numbers. |
| [`RELEASE-CONDITIONS.md`](RELEASE-CONDITIONS.md) | Mandatory quality, MBU, parity (`ndiff = 0`), KL, and disclosure gates for every release. | Not cutting or verifying a release. |
| [`DRAFTING-ARCHITECTURE.md`](DRAFTING-ARCHITECTURE.md) | How `1207` MTP, DFlash-2, Glimpse v1, Depth-3 MTP, DSpark, and SoloSpec work under the hood. | Not tuning or developing drafters. |
| [`MUSE-BATCHING.md`](MUSE-BATCHING.md) | Meta Muse Glimmer 1.5 continuous batching (`C=2..4`) and joint DFlash-2 + Vision cache. | Not serving Muse Glimmer concurrently. |
| [`DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md`](DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md) | Exact `1017` vs `1214` tensor layout, Engram schema, and YOCO/CED layer map. | Not debugging DeepSeek-V4.1 loaders. |
| [`UPGRADING.md`](UPGRADING.md) | General native & Docker upgrade instructions and rollback steps. | Using `xe-serve update` directly. |
| [`docs/adr/`](adr/) | Architecture Decision Records (ADRs) for long-term engine design choices. | Not changing core architecture. |

---

## 3. Coding Agent Skills Map (`skills/`)

Load **only** the skill(s) matching your current task:

| Task | Load Skill |
|---|---|
| **Orient in `src/` & `kernels/` or route a change** | `skills/xe-serve-architecture/SKILL.md` |
| **Mandatory pre-edit / pre-release gates (0-spill, DMA, `ndiff = 0`, 19 static gates)** | `skills/xe-serve-contracts/SKILL.md` |
| **Recommend GPU × RAM × model × launch flags** | `skills/xe-serve-rig-advisor/SKILL.md` |
| **Inspect HF checkpoints before downloading (`KroQ`, `EXL3 mul1` vs `mcg`)** | `skills/xe-serve-quant-finder/SKILL.md` |
| **Quantize, heal, export, or verify `KroQ` (`KRQ1`/`KRZ1`) checkpoints** | `skills/xe-serve-xefitq-quantizer/SKILL.md` |
| **Optimize or debug a specific model family** | `skills/xe-serve-model-playbooks/SKILL.md` → load **one** focused playbook (`qwen4/35b-a3b.md`, `qwen4/27b.md`, `meta/muse-glimmer-15.md`, `mistral/nemochonk.md`, `deepseek/v41-flash.md`, `glm/glm53-flash.md`, `gemma4/gemma4.md`, `nemotronh/cascade-3.md`, `lfm/lfm3.md`, `gpt-oss/gpt-oss.md`, `large-moe-shared.md`) |
| **Add a new model architecture or checkpoint variant** | `skills/xe-serve-adding-a-model/SKILL.md` |
| **Write, modify, or benchmark OpenCL C kernels (`kernels/*.cl`)** | `skills/xe-serve-kernel-pr/SKILL.md` · `skills/xe-serve-xe2-xmx-playbooks/SKILL.md` |
| **Work on KV pools, KV quantization, or prefix caching** | `skills/xe-serve-kv-and-prefix-cache/SKILL.md` |
| **Work on speculative drafters or verify loops** | `skills/xe-serve-speculative-decoding/SKILL.md` |
| **Work on `KroQ`/EXL3/XeBit/FP8/MXFP4 loaders or 3-tier MoE offload** | `skills/xe-serve-quantization-and-moe-offload/SKILL.md` |
| **Work on `--tp 2`, `--pp auto`, `--ep 2`, or L0 graph replay** | `skills/xe-serve-multi-gpu-and-graphs/SKILL.md` |
| **Work on HTTP APIs (OpenAI / Anthropic / Responses), tools, or schedulers** | `skills/xe-serve-serving-and-protocols/SKILL.md` |
| **Create or review release charts & social cards** | `skills/xe-serve-release-visuals/SKILL.md` |
