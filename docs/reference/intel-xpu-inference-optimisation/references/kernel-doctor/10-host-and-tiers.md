# 10 Host overhead, allocators, and memory tiers

**You see:** GPU kernels near floor, yet end-to-end tok/s, TTFT, or load lags (`host_wall >> gpu_span`), OOM hits with GiBs of free VRAM, or offload/TP stalls.

**Why:** time waits outside the shader — on host syncs, allocator fragmentation, page faults, uncached pinned reads, thread-pool wakeups, CL recording, or serialized copy/compute queues.

**Prove it:**
1. Run `XE_SERVE_HOST_PROFILE=1` (replay stays ON; breaks wall into `gather, record, submit, sync, topk_merge, accept, commit, idle, other`). `record > 0` in steady decode proves uncached list recording.
2. Check `/proc/self/io` and startup `io=direct` logs for silent buffered NVMe fallback.
3. Log allocator fragmentation across changing shapes on OOM.

**Attack (IF / THEN):**
- IF dynamic shapes fragment VRAM -> allocate ONE fixed persistent scratch buffer and slice `buf[:n_active]`.
- IF `O_DIRECT` NVMe offload stalls near ~2 ms/read -> read into aligned ordinary pages imported via `zexDriverImportExternalPointer` instead of `zeMemAllocHost` (`VM_IO|VM_PFNMAP` first-touch faults + bounce copies). Align per-expert sizes to 4 KiB.
- IF CPU reads GPU-written pinned RAM (async prefix capture) -> use `ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED` + 2x geometric growth; avoid write-combined host reads and per-rung `free_host`/`alloc_host`.
- IF TP=2 or offload serializes copies with compute -> overlap CCS compute with BCS copy engine (2-microbatch TP prefill overlap; copy-engine routing/H2D events).
- IF steady decode shows `record > 0` or first-step stall -> pre-warm recorded lists and lazy quantized heads at startup; gate adaptive-K recording past startup buckets.
- IF tiny RAM host gathers (2-8 rows) wake a thread pool -> run on calling thread.
- IF tight `10-12 GB` VRAM MoE + MTP hits `>= 15-20` cold expert misses/step -> evaluate cold experts on CPU AVX2/VNNI over write-back pinned RAM (`L1`, opt-in approximate) rather than direct Host-USM GPU reads (`L2 Design F`, `-31%` PCIe stall).
- IF long prefill stalls concurrent streaming decode -> slice prefill at layer boundaries (`--prefill-layer-slice 2`: `9.25x` lower `p99 TBT`, `118.5 -> 12.8 ms`, exact).
- IF multi-session long prefixes overflow Tier-2 host RAM -> spill cold snapshots to 4096-aligned `O_DIRECT` + dual-CRC32C NVMe files (`XEP3 v1`, `3.11x` faster `61K` return E2E, exact).
- IF target disables graph replay (MoE cache, `--pp`, router readback) -> keep drafter command-list replay independent (`~83` eager launches = `0.3-0.5 ms/propose` saved).
- IF a pinned host slab is `> 4 GiB` via `alloc_imported_host()` -> `DEVICE_LOST (0x70000001)` on `xe` (`18.35 GiB` slab crashed `sync()`); split into `256`-slot (`<= 2 GiB`) `alloc_host(..., 4096)` chunks and keep `alloc_imported_host()` for small (`<= 128 MiB`) staging only.
- IF large-MoE experts exceed VRAM -> exclusive 3-tier slab (`VRAM -> pinned host -> O_DIRECT NVMe`), fixed-stride VRAM slab, BCS victim demotion through `d_demote_stage`, GPU EXL3 repack on cold misses, 5-launch batched slab-indexed decode, hit-first Wave 0 / miss-second Wave 1 split; never an inclusive host cache or per-expert `std::vector`/`memcpy`.
- IF prefill `M >= 32` streams clean RAM-resident experts -> double-buffered `2×8` tail slots over BCS, zero D2H demotion (`H2D + D2H` becomes H2D-only, overlapped with CCS).
- IF `--prefill-chunk 0` (`auto`) -> map `chunk <= 0` to `kMaxPrefill` before clamping; `std::max(1, std::min(chunk, kMaxPrefill))` runs prefill at decode speed (`14.8 tok/s` observed).
- IF `M >= 32` prefill activation scratch -> assert `(size_t)M * K <= scratch_elems` fail-closed, with `max_exl3_k` covering `attention_heads * v_head_dim` (`64 * 256 = 16,384`), not only `dense_intermediate` (`12,288`).
- IF prefill `lm_head` on `M > 1` -> compute the last row only; tile indexer scores in `64`-row blocks (`logits_dev 317 -> 9.9 MiB` at `M = 512`).
- IF sparse attention `M <= 16` -> dispatch Split-KV `dsv41_sparse_attn_split` + `_s2` (`4.4–4.7×` at `M = 1`, `2.8–3.1×` at `M = 6`); do not add explicit key-row prefetch (hurt `~10%` at `M = 6/16`).

**Do not:**
- Do not read cold MoE experts directly from Host-USM inside Xe2 GPU warps (`L2 Design F`: `-31%` vs BCS copy + VRAM due to PCIe latency stalling warps).
- Do not build a custom file container (`.xec`) before profiling `/proc/self/io` (`DEC-002`: `.xec` + `zeMemAllocHost` slowed 20.33 -> 24.91 ms). Revisit only if syscall rate saturates Gen5 NVMe (`io_uring` over imported pages).
- Do not add user-space spin-polling on L0 waits when already bandwidth-bound (noise on small dense models); on launch/sync-heavy large-MoE decode (`~1,900` launches/step + speculative rounds), bounded spin-sync + cached group-size + GPU argmax/conf-dot cut warm draft latency `20–30 -> 5.76 ms`.
- Do not free a host vector after `h2d()` before `sync()` (DMA UAF).
- Do not block prefill host-slot population while free host RAM slots exist (`l2 = 0` after prefill), and do not permanently pin host RAM for an auxiliary layer whose experts fit 100% in VRAM (`0x70000003` TTM OOM).
- Do not use a short (`~5 ms`) GPU P2P spin timeout under asymmetric `--ep 2` offload; widen the cap and run a host barrier before P2P AllReduce (`ndiff = 0`).

**Measured evidence:**
- Persistent scratch: cured 64K OOM w/ 2.5 GiB free in vLLM XPU FP8 Chunked-LSE (11x prefill to 512K); chunked oneDNN SDPA +12.7%/+19.9%/+27.6% (Inkling, 1x B70).
- `zexDriverImportExternalPointer` + `O_DIRECT` (`DEC-002`, `xe-serve` v0.6.0, 1x B70 + 4 GiB RAM): 2.4 -> 0.734 ms/read (3.27x, 2.77 GB/s), decode 39.6 -> 93.1 tok/s (`ndiff = 0`).
- `BIAS_CACHED` + 2x growth (`DEC-015`, `xe-serve` v0.7.1, 1x B70): fixed +605 ms regression; cut capture stall -44% at 8K, -56% at 15K.
- BCS/CCS overlap (`xe-serve` v0.11.0, 2x B70): Qwen4 8,820-tok prefill +35.7% (9,659 -> 13,110 tok/s); Qwen3 +18.4% (2,699 -> 3,197); Flash-180B 1x B70 route -47.4% (3,035 -> 1,597 ms).
- Pre-warmed INT8 `lm_head` (`xe-serve` v0.11.0, Qwen3 2x B70 MTP-3): 40.1 -> 104.5 tok/s. Calling-thread PLE (Ryzen 7 255): 61 -> 12 us (2 rows).
- Exclusive 3-tier slab (`97 GiB` `318B` hybrid MoE, 2x B70, real sampling `T = 1.0, P = 0.95`): naive `384`-slot alloc/free `0.88` -> fixed VRAM slab `1.20` -> exclusive VRAM+RAM `4.45` (`h2d_sync 51.8 s`) -> full stack **`9.09 -> 11.99 tok/s`** (`13.6×`, `h2d_sync 13.2 s`, `97.1%` resident in `49.05 GiB` VRAM + `37.35 GiB` pinned RAM).
- Split-KV sparse attention (`64` heads, `640` indices, `4K–128K` pools): `4.4–4.7×` at `M = 1` (`62.8–87.5 -> 14.1–20.0 us`), `2.8–3.1×` at `M = 6`, `0 B` spills; end-to-end 2x B70 `763B` `2.5bpw`: `+11.4%` warm decode, `+22.1%` at `23.7K` decode, `+11.8%` at `47.3K` decode.
- Prefill traps: auto-chunk clamp ran `14.8 tok/s`; last-row `lm_head` + `64`-row `ix_score` tiling cut `logits_dev` `317 -> 9.9 MiB` at `M = 512`.
