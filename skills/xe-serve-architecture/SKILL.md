---
name: xe-serve-architecture
description: Architectural map of xe-serve engines, Qwen4 hybrid attention, unified KV/prefix cache, speculative decoding, XeBit quantization, and measured optimization dead ends. Use when navigating src/, choosing where a feature belongs, or explaining why a subsystem exists.
---

# xe-serve architecture

This map reflects the real `src/`, `kernels/`, and `docs/` tree. Treat it as a routing layer: open the named source file before editing.

## Runtime shell

- `src/l0_runtime.*` owns Level-Zero device/context/queues, immediate and recorded command lists, copy-engine (BCS) overlap, module loading, timestamp profiling, device/host allocations, and the hardware-MMU virtual-memory pool. The central performance reason for the runtime is to keep GPU work queue-ordered while the host submits as little as possible.
- `src/main.cpp` wires CLI flags, model-family dispatch, decoding loops, acceptance/rejection logic, server mode, and speculative orchestration.
- `src/http_server.*`, the API-protocol adapter headers, and `proto_common.hpp` implement the serving protocols without a Python runtime.
- `src/safetensors.*` parses checkpoint metadata and tensors directly. Loaders validate declared formats and geometry rather than guessing from filenames or shapes.

## Engine families

| Engine | Primary files | Why it exists |
|---|---|---|
| `Qwen4Engine` | `src/qwen4_model.*` plus many `qwen4_*` helpers | Qwen4-35B-A3B and related hybrid MoE checkpoints: Hyper-Connections, GDN linear attention, QSA sparse attention, PLE n-gram embeddings, routed-expert offload, MTP, DFlash-2, TP/PP, vision, and compressed KV. |
| `Qwen3HybridEngine` | `src/qwen3_hybrid_model.*`, `qwen3_hybrid_layout.hpp` | Qwen3.5/3.6/3.8 hybrid GDN + full-attention XeBit checkpoints, with native MTP/DFlash-2 and TP support. |
| `Gemma4Engine` | `src/gemma4_model.*`, `gemma4_mtp.*`, `gemma4_dflash.*` | Gemma-4 sparse/dense variants, sliding/full attention KV layouts, MoE residency, and model-specific speculative drafters. |
| `Inkling2Engine` | `src/inkling2_model.*`, `inkling2_dspark.*` | Inkling-style native NVFP4/MXFP8 checkpoints and DSpark drafting without offline requantization. |
| `LlamaDenseEngine` | `src/llama_model.*` | Generic dense Llama/Qwen2/Qwen3/Nanbeige/Mistral-family XeBit4 checkpoints. |

The families are separate because their persistent state, attention cadence, quantization contracts, speculative state rollback, and kernel geometry differ. Shared utilities are extracted only when the contract is genuinely shared.

## Qwen4 execution model

`src/qwen4_model.hpp` documents the target architecture directly: `hc_count = 4` Hyper-Connections, 30 sigmoid-GDN linear-attention layers, 10 QSA sparse-attention layers, a 256-expert MoE plus gated shared expert across 40 layers, host-resident n-gram PLE, and optional native MTP/shadow head.

- **Hyper-Connections:** four parallel hidden streams (`hc_count=4`) are mixed by low-rank projections. They exist in the model architecture, so every attention/MLP boundary must preserve stream order, scaling, and reduction order. TP collectives are fused around these streams where profitable.
- **Layer cadence:** the checkpoint's `layer_types` declare linear vs full attention. For Qwen4-35B-A3B the schedule is 30 GDN layers and 10 QSA full/sparse-attention layers in an every-fourth-layer cadence; the engine reads the declaration and then fail-closes on kernel-specialized geometry.
- **GDN:** linear recurrence state and convolution rings persist per slot. Chunked prefill uses 64-row WY blocks; uncommitted speculative passes must leave state untouched until accepted tokens are committed.
- **QSA:** full attention uses an indexer with a 2,048-token budget compressed by 4. Positions below `2051` take the dense path; positions at or above `2051` use sparse QSA, with chunks straddling the boundary split into dense-leading and sparse rows (`src/qwen4_step_graph.hpp`). The depth buckets in `Qwen4Engine::depth_bucket` distinguish `<128`, `<2051`, `<8K`, `<32K`, `<64K`, and deeper shapes for recorded graphs and split-KV geometry.
- **PLE:** the large n-gram embedding table is host/NVMe-resident because putting it in VRAM would displace weights and KV. `src/qwen4_ngram.hpp` supports BF16, INT8-row128, and LM4 layouts with explicit binary headers.

## Memory, KV, and prefix reuse

### Hardware-MMU unified paged KV

`L0Runtime::VmemRange` reserves fixed virtual addresses while physical 2 MiB pages are mapped and unmapped dynamically (`zeVirtualMemReserve`, `zePhysicalMemCreate`, `zeVirtualMemMap`). This exists so recorded replay graphs can keep fixed kernel pointers while concurrent serving slots share one physical KV pool. `Qwen4Engine` uses it for the unified pool (`--kv-unified`, `--kv-pool-mb`); exhaustion fails the requesting slot rather than corrupting or stopping unrelated slots.

### Tier-2 prefix cache

`src/qwen4_prefix_cache.hpp` snapshots every mutable structure needed to resume a prefix: PLE convolution ring, GDN recurrent state and convolution rings, QSA K/V/indexer state, optional MTP state, and optional DFlash rings. It is not a text cache; it is a bit-exact hybrid-state checkpoint system.

- QSA KV and indexer blocks use copy-on-write `Q4CowBuf` chunks of 1,024 tokens so identical prefixes share immutable host blocks (`#50`).
- Restore compatibility is constrained by GDN 64-row block alignment, system-prefix splits, image boundaries, and MTP ingestion. Those constraints are correctness requirements, not cache policy accidents.
- The cache is bounded and LRU-evicted; capture can be refused when a snapshot cannot fit.

### KV compression

`Q4KvQuant` supports BF16, per-row INT8, packed INT4, and ManifoldKV 2–5 bit formats. Row byte layouts are explicit in `q4_kv_row`. Compression exists to buy context capacity, but each format has separate storage, scale, sink, kernel, snapshot, and parity contracts; it is never just a smaller type cast.

## MoE residency

`src/qwen4_moe_tiers.hpp` implements the three-tier routed-expert path: VRAM slots, pinned host slots, then checkpoint files (with aligned direct-I/O where possible). The design exists because Qwen4's routed experts are too large for small cards, while a decode step touches only `top_k` of 256 experts per layer. Correct pinning and copy-engine upload matter as much as hit rate: a queued copy must never lose its source page.

## Speculative decoding

`src/drafter.hpp` defines the common draft-tree interface. The live engines use several proposal mechanisms but one exact target verification principle:

- **DFlash-2** (`qwen4_dflash2.*`, `qwen3_dflash2.*`, Gemma variants): parallel block drafting; reads draft weights once for a block instead of paying one autoregressive draft pass per token.
- **Native MTP / `1207 MTP`:** uses checkpoint MTP weights or sidecar weights where available, reusing target-head machinery and recorded MTP graphs.
- **DSpark** (`inkling2_dspark.*`): Inkling-specific speculative drafting.
- **Suffix draft** (`SuffixDrafter` in `src/drafter.hpp`): zero-VRAM n-gram prompt lookup, effective on repetitive code/editing/tool output.

Verification compares target outputs against drafts and emits the target replacement on mismatch. Greedy mode must be token-for-token identical to serial decoding; sampled verification has its own distribution-preserving rejection path. Drafting affects proposal quality only; it must not change the target distribution.

## XeBit and INT8 weight tiers

`docs/QUANTIZING-MODELS.md` and `docs/QUANTIZATION-TIERS.md` define the shipped Qwen4 ladder:

| Tier | Contract |
|---|---|
| `XeBit4.3` Compact | W8A16 INT8 dense/shared, XeBit3 MoE `gate_up`, XeBit4 MoE `down_proj` |
| `XeBit4.9` Standard | W8A16 INT8 dense/shared, XeBit4 MoE `gate_up` and `down_proj` |
| `XeBit6.1` Ultra | W8A16 INT8 dense/shared, XeBit4 MoE `gate_up`, all-layer INT8-g128 MoE `down_proj` |
| `XeBit8.6` Max | all-W8A16 INT8 across dense, shared, and routed experts |
| `XeBit3.6m` | mixed 3/4-bit XeBit format superseded in the Qwen4 ladder but still shipped for supported Qwen3.5/3.8-family checkpoints |

`XeBit` sub-byte weights use blockwise Hadamard-128 rotation and group-16 two-stage scales. W8A16 checkpoint modules are declared as either `int8_g128` or `int8_had128` in `quantization_config`; `src/qwen4_i8_tiers.hpp` validates dtype, shape, scale shape, group size, Hadamard block, and module declarations before launch.

Small adapter-like tensors are a separate contract. The loop adapter loader (`src/qwen4_loop_adapter.hpp`) requires exact BF16 low-rank matrices and FP32 gate/norm vectors, validates tensor count and SHA-256, requires `coda_lora_layers = 0`, and rejects unexpected LoRA tensors. Those tensors are tiny, dynamically applied runtime operands; requantizing them to INT8 is not a drop-in optimization and would need a separate quality plus parity experiment. Large bandwidth-bound projections are the quantization targets.

## Measured traps and dead ends

These are documented in `docs/optimization_playbook.md` and source comments so contributors do not rediscover them:

- Speed work before serial-vs-verify `ndiff = 0` is wasted.
- Do not compile memory-bound decode kernels only for 256 GRF; decode/small-`M` kernels use 128 GRF for occupancy while large prefill tiles use 256 GRF.
- Private-array forms of Intel 2D block reads can copy through staging registers; prefer value-returning block-read builtins where the kernel contract uses them.
- A tile carried across iterations into DPAS can be copied by the compiler; load inside the consuming iteration and double-buffer deliberately.
- Do not split an uncommitted GDN pass; speculative state must remain untouched until commit.
- Recorded command lists freeze scalar kernel arguments. Per-step values belong in device buffers or carefully lifetime-managed host staging.
- GPU timestamp profiling disables graph replay and deferral, so profiled wall time is not production wall time.
- Adaptive-K must learn verify cost online. A stale cost table once overcharged a verify row and cut the selected draft depth from 7 to 3.
- Tensor parallelism must work without peer-to-peer. Host-USM relay is a supported path, not a debug hack.
- `O_DIRECT` expert offload currently depends on aligned expert sizing; otherwise tier 3 falls back to buffered reads.

## Focused deep dives

Once the broad subsystem is clear, switch to the narrow contributor playbook instead of re-reading this map: speculative decoding (`skills/xe-serve-speculative-decoding/SKILL.md`), KV/prefix cache (`skills/xe-serve-kv-and-prefix-cache/SKILL.md`), quantization/MoE offload (`skills/xe-serve-quantization-and-moe-offload/SKILL.md`), serving protocols (`skills/xe-serve-serving-and-protocols/SKILL.md`), multi-GPU/graph replay (`skills/xe-serve-multi-gpu-and-graphs/SKILL.md`), or adding a model (`skills/xe-serve-adding-a-model/SKILL.md`).
