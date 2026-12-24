---
name: xe-serve-kv-and-prefix-cache
description: Use when working on VMEM paged KV pools (#139/#140), rolling KV admission (#103), KV quantization (int8/int4/ManifoldKV/k8v4 1M), LineagePrefixCache, Tier-2 COW snapshots, or Tier-3 XEP3 NVMe spillover.
---

# xe-serve KV and prefix cache

> **Jump:** §1 Subsystem map · §2 VMEM pool (`#139`/`#140`) & rolling admission (`#103`) · §3 Prefix caching (all 10 families) · §4 Hybrid KV boundaries & `1M` compression

## 1. Subsystem map

| Component | Primary files | Contract |
|---|---|---|
| Hardware-MMU KV pool | `src/l0_runtime.*`, `src/qwen4_model.*`, `src/kv_pool_admission.hpp`, `src/vram_reserve.hpp` | Fixed VAs (`VmemRange`), 1:1 `offset == 0` `2 MiB` (`4/8 MiB` low-VMA) chunks, rolling `2,048`-tok admission, `--vram-reserve-mb` (`128..16384`). |
| `LineagePrefixCache` | `src/lineage_prefix_cache.hpp`, `src/nemotron_h_prefix_cache.hpp`, `src/main.cpp` | Default ON (`512 MiB`) for **DeepSeek-V4.1** (`~5.5 MiB`), **GLM-5.3** (`~85 MiB`), **NemoChonk**, and serial **`NemotronH`** (`~46.8 MiB` SSM, with or without `--dflash`). |
| Qwen4 Tier-1/2/3 cache | `src/qwen4_vram_radix_cache.hpp`, `src/qwen4_prefix_cache.hpp`, `src/host_page_alloc.hpp`, `src/qwen4_nvme_prefix_cache.hpp` | Elastic GDDR6 `Q4VramRadixCache` (idle `offset == 0` VMEM leases, O(1) KV reclaim, `XE_NO_VRAM_RADIX_CACHE=1` rollback) + live slot + `Q4CowBuf` 1,024-tok COW blocks in `8 MiB` `Q4PageSlabPool` (async capture `#179` & BCS restore `#180`, `--prefix-cache-system-map` `#176`) + opt-in `XEP3 v1` NVMe (`#124`). |
| Gemma-4 & Dense caches | `src/gemma4_prefix_cache.hpp`, `src/dense_batch_scheduler.hpp`, `src/main.cpp` | Gemma-4 `gemma4_t2_v1` 1,024-pos COW (default ON without drafter); `Llama`/`Qwen3` live-slot prefix reuse (`C=1` and `DenseBatchScheduler v2` `C=2..32`). |
| KV compression | `src/qwen4_kv_layout.hpp`, `src/qwen4_gdn_state.hpp`, `kernels/qwen4_kv_*.cl`, `kernels/xe2_ops.cl` | Muse Glimmer `int4` (`13` Global-NoPE + `39` `SWA-2048` ring, `4.33 GiB` @ `1M`), Qwen4 `bf16`/`int8`/`int4`/`manifold_2b..5b`/`manifold_s4d2b` (`#99` wire=7)/`k8v4` (`1M`), `XE_GDN_SSTATE=bf16`, Llama `d128` INT8, NemoChonk `528 B` FP8 DSA. |

## 2. Hardware-MMU VMEM pool (`#139`/`#140`) & rolling admission (`#103`)

- **Intel NEO `offset == 0` VMEM law (`#139`):** NEVER default VMEM pools to sub-offset (`offset > 0`) `zeVirtualMemMap` slices of one multi-chunk `zePhysicalMemCreate` handle — Intel NEO `libze_intel_gpu.so.1` returns `ZE_RESULT_SUCCESS` on map and **`SIGSEGV`s (use-after-free) inside `zeVirtualMemUnmap`**! Keep 1:1 whole-handle (`offset == 0`) physical chunks by default, auto-widening `2 -> 4/8 MiB` when `/proc/sys/vm/max_map_count < 131072` on multi-GiB pools (or via `XE_VMEM_CHUNK_MB`; `XE_VMEM_MULTI_SLICE_SLAB=1` is opt-in only). `vmem_ensure_mapped_all` rolls back atomically and reports exact L0 op + hex `ze_result_t` via `Q4KvPoolExhausted` (failing **only** the requesting slot).
- **Clean `SIGINT`/`SIGTERM` teardown (`#140`):** shared lock-free signal flag across load + HTTP, `GpuRequestGate::shutdown()` before worker stop, `DmaUnwindGuard` BCS/CCS drain, command lists/queues destroyed before backing memory, **`zeVirtualMemFree` before `zePhysicalMemDestroy`**, and `HostPinBudget` release.
- **Chunk-exact rolling admission + async-upload invariant (`#103`, `#180`):** each slot's `~33` ranges round up to whole chunks (refuse prompts `> kv_pool_capacity_tokens()` with HTTP 400; TP = min rank). Rolling `2,048`-tok window reservation + decoder parking/restore is default ON (`XE_KV_ADMIT_STRICT=1` full-horizon fallback). **Hard invariant:** initial admit, `+2,048` step growth, and slot unpark MUST all reserve **in-flight async worker prefix uploads (`kv_active_targets(uploads)`)** alongside active decoders (and defer unpark while `uploads` is non-empty), preventing active decoders from stealing chunks promised to an upload.

## 3. Prefix caching rules (all families)

- **`LineagePrefixCache`:** checkpoints at **(1)** system+tools (`>= 1024` tok), **(2)** pre-`<think>` (`prompt_len - 1`, giving `99.9%+` `<think>`-stripped Turn-2 hits), and **(3)** turn end (`0 B` live). Batch restore `h2d()` uploads with `// h2d-batch-synced` + **one** final `sync()` (`79 → 1` GLM, `70 → 1` DeepSeek, `1`-sync NemoChonk). Call `invalidate_live()` on any aborted forward. `NemotronHCache` checkpoints and the live lineage carry a `has_spec` flag: a `--dflash` request only continues a lineage whose drafter context is in sync (`restore_for_dflash` in `src/nemotron_h_prefix_cache.hpp` rewinds the drafter with `rewind_to()` on a snapshot restore and fails closed otherwise), so serial `serve --dflash` keeps the default-ON cache; `--max-concurrent > 1` refuses the cache because a slot's Mamba state cannot rewind.
- **`LineageParkingLot` (`src/lineage_parking.hpp`, single-slot Muse Glimmer):** keeps other conversations next to the active lineage. Global-KV rows stay in VRAM until the active request overwrites them; `before_write()` must run before every write to rows the active conversation does not own yet (prefill and each decode step), `select()` before `match_and_prepare()`, `settle()` after new checkpoints. A failed copy drops every parked conversation. Rollback `XE_MG_NO_PARKING=1`.
- **Multi-slot, orphan-pool & TP2 snapshot invariants (`#356`, `#441`, `#457`):**
  - **Capture bytes before move/steal:** when moving a lineage out of an orphan/parking pool, read `cur_bytes()` **before** `steal_from()` zeroes it so pool accounting never leaks; do not park `0`-byte live-only entries into an unbounded deque.
  - **Total host RAM ceiling:** `--prefix-cache-mb` bounds **total** host RAM across active slots + orphan/parking pools combined (never silently multiply by `2 * max_concurrent`).
  - **Complete companion & per-rank restore:** restoring a snapshot must update **both** target `positions[slot]` AND drafter `df_positions[slot]` (plus drafter KV rings); on `--tp 2`, capture and restore each rank's sharded KV independently (never overwrite rank 1 with rank 0's snapshot). Fail closed at startup on incompatible KV/drafter flags (e.g., `XE_KV_ZEROCOPY_PREFIX=1` + `--dflash`, `#457`).
- **Qwen4 Tier-1/2/3 & `gdn_state_dtype`:** preserve tool-call argument key order for Tier-1 hits; never `::mmap()` per 1,024-tok block (use `8 MiB` `Q4PageSlabPool` + `MADV_DONTNEED` + `32 MiB` pinned staging); `--prefix-cache-system-map <0..256>` pins system bases across Tier-2/Tier-3; `XEP3 v1` NVMe (`--prefix-cache-nvme-dir`, default OFF) enforces `O_DIRECT`, atomic rename, dual SSE4.2 CRC32C, isolated locked subdir/quota (`#124`), and strict identity/HC/LoRA/PLE/`gdn_state_dtype` matching. Tag every snapshot, COW block, Tier-3 file, and graph key with `gdn_state_dtype`.

## 4. QSA boundary & KV compression

- **Qwen4 QSA (`first_sparse_pos = 2051`):** `depth_bucket` splits `<128`, `<2051`, `<8192`, `<32768`, `<65536`, deeper. **`k8v4`** (`qwen4_qsa_xmx_prefill_v2_ki8_vmf4`, INT8 rotated K + Manifold4b V + 4 BF16 V sinks) fits `1,048,576` (`1M`) tokens on `1× 32 GB` B65/B70 (`--tp 1 --pp 1 --max-concurrent 1 --no-vision`). **`ManifoldKV v2`** (`#99`) adds zero-SLM shuffle decoders, `--kv-quant manifold_s4d2b` (`wire = 7`, fail-closed `try_get_kernel`), and multi-slot decode.
- **Lossy-format gates:** prove KL/`rel_l2` vs BF16 (`quality_gate_suite.py --nc2-known-bad`) + `ndiff = 0` vs CPU format reference, carrying data, scale, and sink rows together across snapshot/restore.

**CPU tests:** `test_kv_pool_concurrency_cpu`, `test_kv_pool_admission_cpu`, `test_kv_int4_cpu`, `test_manifold_kv_cpu`, `test_q4_asymmetric_kv_cpu`, `test_nvme_prefix_cache_cpu`, `test_lineage_prefix_cache_cpu`, `test_lineage_parking_cpu`, `test_gemma4_prefix_cache_cpu`, `test_gdn_bf16_sstate_cpu`, `test_llama_kv_i8_cpu`, `test_i8_tiers_and_prefix`, plus **`xe-serve-contracts §8`**.
