---
name: xe-serve-kv-and-prefix-cache
description: Deep contributor guide to xe-serve KV memory and prefix reuse: hardware-MMU unified paged KV, fail-one-request exhaustion, Tier-1/Tier-2 prefix cache, COW snapshots, QSA dense/sparse boundary, KV quantization formats, and CPU/live verification. Use for PRs touching KV allocation, paging, context length, prefix restore, snapshots, cache metrics, or kv-quant kernels.
---

# xe-serve KV and prefix cache

KV work is memory-consistency work. A fast cache that restores the wrong state, frees pages early, or kills unrelated requests is a correctness regression. Preserve fixed device pointers, exact hybrid state, and failure isolation before optimizing capacity or hit rate.

## Subsystem map

| Component | Main files | Contract |
|---|---|---|
| Hardware-MMU KV pool | `src/l0_runtime.hpp`, `src/l0_runtime.cpp`, `src/qwen4_model.hpp`, `src/qwen4_model.cpp` | fixed virtual addresses, physical pages mapped on demand in 2 MiB chunks |
| VRAM reserve | `src/vram_reserve.hpp` | `--vram-reserve-mb` / `XE_VRAM_RESERVE_MB`, fail-closed `128..16384 MiB` |
| Tier-2 prefix cache | `src/qwen4_prefix_cache.hpp`, snapshot/restore code in `src/qwen4_model.cpp` | bit-exact host snapshots of all mutable hybrid state |
| QSA shape and indexer rows | `src/qwen4_step_graph.hpp`, `src/qwen4_idx_rows.hpp`, `src/qwen4_qsa_score_stride.hpp` | dense below 2051, sparse at/after 2051, deterministic graph keys |
| KV compression | `src/qwen4_model.hpp`, `kernels/qwen4_kv_int4.cl`, `kernels/qwen4_kv_manifold.cl` | BF16, INT8, INT4, ManifoldKV 2–5 bit layouts |
| Cache observability | `src/http_metrics.hpp`, `src/http_observability.hpp` | hit/miss/refusal and KV-pool metrics must mean what they say |

## Hardware-MMU unified paged KV

`L0Runtime::vmem_init` chooses a target chunk of 2 MiB to match Xe2 large pages. `vmem_reserve` reserves a fixed virtual range; `vmem_ensure_mapped_all` grows every range of a slot in one all-or-nothing call (a refusal rolls back to the state before the call, and `vmem_unmap_all` keeps its books exact when the driver refuses an unmap), reusing or allocating physical chunks; `vmem_unmap_all` returns physical chunks to the shared free list. Recorded command lists can therefore keep fixed device pointers while slots share one physical pool.

`Qwen4Engine` uses this for `--kv-unified` / `--kv-pool-mb`. Each QSA layer reserves K/V and indexer pool ranges; INT8/INT4/ManifoldKV also reserve scale rows. Rank 0 additionally reserves MTP ranges when native MTP is present. The startup log reports slots, virtual `max_seq`, physical pool bytes, page count, approximate pooled tokens, KV format, and base VRAM.

Exhaustion semantics are deliberate:

- Admission is chunk-exact: `src/kv_pool_admission.hpp` holds the per-range table (`kv_slot_ranges`) that `ensure_slot_kv_capacity` grows slots with, and the scheduler admits a job only when the sum of every running job's lifetime commit (`max(mapped, ceil(bytes(prompt + max_tokens) / chunk))` per range) plus its own fits the pool. Never estimate capacity as pool bytes / bytes per token: each of a slot's ~33 ranges rounds up to a whole chunk.
- `kv_pool_capacity_tokens()` is the largest prompt + generation one request can hold alone; the HTTP layer refuses past it with 400 before any header. A job that fits only after others finish waits in the queue.
- `Q4KvPoolExhausted` carries slot id, needed tokens, and the chunks needed, free, and in the pool. Admission makes it unreachable; it stays as the invariant guard.
- The message tells the operator to use `--kv-quant int8 or int4`, reduce `--max-concurrent`, or increase `--kv-pool-mb`.
- Under TP, rank capacities differ because rank 0 can hold MTP KV. `Qwen4TPGroup::init_slot_pool` computes the group limit as the minimum rank capacity; surplus pages on another rank are not a group resource.
- The scheduler fails the request that needed the pages and lets unrelated slots continue. Do not requeue forever, poison the engine, or silently truncate the prompt.
- Pool accounting is serialized through VMEM mutexes. New concurrency code must not map/unmap outside the owning lifetime contract.
- A new pool path must be exercised with the driver fault injection in `tests/test_kv_pool_concurrency_cpu.cpp` (refused page, refused map, refused unmap, double-map/double-unmap counters). Host buffers handed to async `h2d`/`d2h` must outlive the copies on the exception path too: hold `L0Runtime::DmaUnwindGuard`.
- CPU check: `tests/test_kv_pool_admission_cpu.cpp` (mock pool + scheduler; no admitted job may meet an exhausted pool).
- Live check: `tests/stress_kv_pool_prefix.py` (small `--kv-pool-mb`, shared prefixes, cancels mid-prefill, then a pool-sized prompt once idle).

`src/vram_reserve.hpp` reserves driver/runtime headroom before auto-sizing. On unconfigured small cards, `vram_reserve_kv_pool_bytes` clamps the default reserve for KV sizing; explicit user configuration wins.

## QSA dense/sparse boundary and graph keys

Qwen4 full attention is not one uniform sparse path:

- `Qwen4Engine::depth_bucket` buckets positions as `<128`, `<2051`, `<8192`, `<32768`, `<65536`, and deeper.
- Position `2051` is the first sparse position. `q4_qsa_chunk_shape` in `src/qwen4_step_graph.hpp` computes `m_dense` for leading rows of a chunk that straddles that boundary and computes the exact score stride.
- `q4_qsa_replay_shape` widens score stride to a power of two for replayed graphs. Widening changes storage location, not values, because score kernels stop at each query's own position.
- `qwen4_qsa_score_stride` in `src/qwen4_qsa_score_stride.hpp` supplies bucket-stable caps `{512, 512, 2048, 8192, 16384, 262144}`; prefill chunks take `q4_qsa_chunk_shape` (exact) or `q4_qsa_replay_shape` (power-of-two, recorded lists) from `src/qwen4_step_graph.hpp`.
- `qwen4_idx_q_tile` in `src/qwen4_idx_rows.hpp` sizes indexer query tiles so `[rows, score_stride]` FP32 scores fit a 12 MiB L2 target while retaining the old fixed tile floors at large strides.

A chunk-boundary, depth-bucket, or stride change can invalidate recorded command lists. Include `M`, slot, bucket, lm-head/verify mode, QSA shape, and staging bank in graph keys exactly as `Q4StepGraphKey` does; never key only by depth.

## Tier-1 and Tier-2 prefix reuse

Tier-1 reuse is the exact committed token state already resident in a live slot. `Q4LiveSlotState::match_strict_prefix` requires a strict prefix, matching MTP/DFlash modes, and matching image boundaries. It never reuses a prefix equal to the full prompt because at least one fresh token must run to produce logits.

Tier-2 is much stronger than a text cache. `Q4RankSnapshot` captures:

- the layer-1 PLE convolution ring;
- every GDN recurrent `S_state` and convolution ring;
- every QSA K/V row, scale row when quantized, ManifoldKV sink rows, raw indexer ring, and compressed indexer pool;
- optional rank-0 MTP state;
- optional DFlash sliding-window K/V in `Q4PrefixEntry`.

The restore is bit-exact only under the documented row grouping. `Tier2CheckpointPlan` in `src/qwen4_prefix_cache.hpp` encodes:

1. **system checkpoint** — aligned 64-row boundary at or below system+tool prefix, active only when at least 256 tokens;
2. **ladder checkpoint** — natural boundaries at or past rungs starting at 8192 and doubling;
3. **tail checkpoint** — last natural boundary at least 64 tokens before prompt end;
4. **end checkpoint** — prompt ending exactly on a natural boundary.

“Natural” means 64-row aligned relative to the applicable system split. A run that started from a non-natural live/snapshot length cannot take reproducible mid-prompt snapshots. Image boundaries further constrain restore: `q4_image_prefix_boundary` and `q4_vision_chunk_tokens` prevent cutting through an image or an MTP image-token dependency.

### Copy-on-write host blocks

`Q4CowBuf` stores QSA KV/indexer data in immutable shared 1024-token blocks. `Q4PrefixCache::deduplicate_cow_locked` shares blocks between entries when tokens, image boundaries, split compatibility, layer layout, and block byte layout match. Accounting is per shared block through `block_refs_`; do not charge one shared block multiple times or free it while any entry references it.

The cache budget comes from host `MemAvailable`: disabled below 8 GiB, auto `min(4096 MiB, 25%)`, explicit `--prefix-cache-mb` clamped to 25%. Capture refusal is not a lookup miss. `capture_refused`, `capture_refused_max_bytes`, and `capture_refused_max_tokens` feed metrics so operators can size the budget.

## KV quantization formats

`Q4KvQuant` in `src/qwen4_model.hpp` is the single source of truth: `Bf16`, `Int8`, `Int4`, and `Manifold2b..5b`. `q4_kv_row` defines exact per-token/per-head row bytes and scale bytes; never infer them from tensor shape or filename.

Current fail-closed constraints include:

- INT4 and ManifoldKV Qwen4 kernels require `head_dim == 256`;
- INT8 uses one FP32 scale per head row;
- INT4 packs two values per byte and one FP16 scale per 32 dimensions;
- ManifoldKV stores packed 2/3/4/5-bit rows plus one FP32 scale and keeps four exact BF16 attention sink tokens per K/V head;
- some batched multi-slot and graph paths exclude INT4/ManifoldKV until their kernels are wired; follow the runtime fail-closed checks rather than forcing replay.

The kernels live in `kernels/qwen4_kv_int4.cl` and `kernels/qwen4_kv_manifold.cl`. Any kernel edit must pass the zero-spill gate and bit-exact differential tests; compression is approximate only where the format is explicitly approximate. For a lossy format, bit equality with the old kernel is not the gate: use KL / `rel_l2` versus BF16 plus `ndiff = 0` versus a CPU/FP32 reference of the same format (`xe-serve-contracts`, contract 3). Snapshot and restore must cover data rows, scale rows, and sink rows together.

## CPU-first tests

Use the narrowest relevant test before any GPU run:

- `tests/test_kv_pool_concurrency_cpu.cpp` — VMEM/pool concurrency and exhaustion behavior;
- `tests/test_kv_int4_cpu.cpp` — INT4 row layout, packing, scales, and reference math;
- `tests/test_manifold_kv_cpu.cpp` — ManifoldKV codebooks/layout/sink accounting;
- `tests/test_async_prefix_snapshot_protocol.py` — asynchronous snapshot ordering and completion protocol;
- `tests/test_prefix_cache_parity.py` — prefix restore parity expectations;
- `tests/test_tier2_split_parity.py` — split-boundary compatibility;
- `tests/test_qwen4_idx_rows_cpu.cpp` — indexer row tiling and score-buffer sizing;
- `tests/test_qwen4_qsa_score_stride_cpu.cpp` — stride and bucket behavior;
- `tests/test_vram_reserve_cpu.cpp` — reserve parsing and sizing.
- `tests/test_i8_tiers_and_prefix.cpp` — Tier-2 plan, COW dedup, budget and the Cache-Miss Inspector (including `evicted_by_budget` / `capture_refused`).

Then run:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/release_smoke_matrix.py --model <model-dir> [--tp2]
```

## PR review checklist

1. State whether the change touches virtual reservation, physical mapping, slot lifetime, snapshot capture/restore, indexer geometry, or a KV kernel.
2. Prove pool exhaustion fails only the requesting slot and unrelated slots continue.
3. Prove live-slot, system, ladder, tail, and end snapshot behavior at 64-row and non-64-row boundaries.
4. Include image-boundary and MTP-enabled cases when touching prefix restore.
5. Include BF16 plus the affected quantized format; for ManifoldKV include sink rows across snapshot/restore.
6. Check graph invalidation: depth bucket, dense-leading row count, score stride, staging bank, slot, and `M`.
7. Report effective prefix-cache budget and capture-refusal metrics when changing sizing.
8. Keep `/metrics` semantics precise: cache hits by tier, misses, saved tokens, bytes, capture refusals, and `xe_serve_kv_pool_exhausted_total` are different signals.
