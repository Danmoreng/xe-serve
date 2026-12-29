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

## 3. Coding Agent Skills & Reference Map

Active skills in `skills/` stay short and judgment-focused; deeper subsystem and per-model references live on demand under `docs/reference/` and `docs/models/` (see [`WORKFLOW-AND-SHIFT-LEFT.md`](WORKFLOW-AND-SHIFT-LEFT.md)).

### Active Skills (`skills/`)

| Task | Load Skill |
|---|---|
| **Design tradeoffs, fail-closed defaults, strong types, dual-SKU rules** | `skills/design-principles/SKILL.md` |
| **Priority order, roofline & linear multi-card scaling targets (`perf/goals.json`)** | `skills/project-goals/SKILL.md` |
| **Falsifying micro-probes, AB/BA hardware profiling, blinded skill evals** | `skills/empirical-research/SKILL.md` |
| **Mandatory pre-edit / pre-release gates (`XS-*`, 0-spill, DMA, `ndiff = 0`)** | `skills/xe-serve-contracts/SKILL.md` |
| **Orient in `src/` & `kernels/` or map the 12 engine families** | `skills/xe-serve-architecture/SKILL.md` |
| **Write, modify, or benchmark OpenCL C kernels (`kernels/*.cl`, Xe2/XMX)** | `skills/xe-serve-kernel-pr/SKILL.md` · `skills/xe-serve-xe2-xmx-playbooks/SKILL.md` |
| **Add a new model architecture or checkpoint variant** | `skills/xe-serve-adding-a-model/SKILL.md` |
| **Recommend GPU × RAM × model × launch flags** | `skills/xe-serve-rig-advisor/SKILL.md` |
| **Inspect HF checkpoints before downloading (`KroQ`, `EXL3 mul1` vs `mcg`)** | `skills/xe-serve-quant-finder/SKILL.md` |

### On-Demand Technical References (`docs/reference/` & `docs/models/`)

| Subsystem / Topic | Reference |
|---|---|
| **Workflow, Shift Left gates, serialized queue & Perf Demon** | [`docs/WORKFLOW-AND-SHIFT-LEFT.md`](WORKFLOW-AND-SHIFT-LEFT.md) |
| **KroQ (`KRQ1`/`KRZ1`) format, quantizer & runtime guide** | [`docs/KROQ-GUIDE.md`](KROQ-GUIDE.md) |
| **Per-model playbooks & tuning recipes (11 families)** | [`docs/models/README.md`](models/README.md) |
| **KV pools, KV quantization (`k8v4`/Manifold/Q4) & prefix cache** | [`docs/reference/kv-and-prefix-cache.md`](reference/kv-and-prefix-cache.md) |
| **Multi-GPU (`--tp 2`, `--pp auto`, `--ep 2`) & L0 graph replay** | [`docs/reference/multi-gpu-and-graphs.md`](reference/multi-gpu-and-graphs.md) |
| **KroQ/EXL3/XeBit/FP8/MXFP4 loaders, 3-tier MoE offload & PLE** | [`docs/reference/quantization-and-moe-offload.md`](reference/quantization-and-moe-offload.md) |
| **Speculative decoding (MTP, DFlash-2, Glimpse, DSpark, SoloSpec)** | [`docs/reference/speculative-decoding.md`](reference/speculative-decoding.md) |
| **HTTP APIs (OpenAI / Anthropic / Responses), tools, grammar & PD** | [`docs/reference/serving-and-protocols.md`](reference/serving-and-protocols.md) |
| **Release charts, social cards & demo visuals** | [`docs/reference/release-visuals.md`](reference/release-visuals.md) |
| **Upstream Intel XPU/Xe2 optimization & kernel-doctor reference** | [`docs/reference/intel-xpu-inference-optimisation/SKILL.md`](reference/intel-xpu-inference-optimisation/SKILL.md) |
