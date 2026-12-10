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

**Do not:**
- Do not read cold MoE experts directly from Host-USM inside Xe2 GPU warps (`L2 Design F`: `-31%` vs BCS copy + VRAM due to PCIe latency stalling warps).
- Do not build a custom file container (`.xec`) before profiling `/proc/self/io` (`DEC-002`: `.xec` + `zeMemAllocHost` slowed 20.33 -> 24.91 ms). Revisit only if syscall rate saturates Gen5 NVMe (`io_uring` over imported pages).
- Do not add user-space spin-polling on L0 waits (`XE_L0_SPIN_SYNC=1`: compute-runtime already polls).
- Do not free a host vector after `h2d()` before `sync()` (DMA UAF).

**Measured evidence:**
- Persistent scratch: cured 64K OOM w/ 2.5 GiB free in vLLM XPU FP8 Chunked-LSE (11x prefill to 512K); chunked oneDNN SDPA +12.7%/+19.9%/+27.6% (Inkling, 1x B70).
- `zexDriverImportExternalPointer` + `O_DIRECT` (`DEC-002`, `xe-serve` v0.6.0, 1x B70 + 4 GiB RAM): 2.4 -> 0.734 ms/read (3.27x, 2.77 GB/s), decode 39.6 -> 93.1 tok/s (`ndiff = 0`).
- `BIAS_CACHED` + 2x growth (`DEC-015`, `xe-serve` v0.7.1, 1x B70): fixed +605 ms regression; cut capture stall -44% at 8K, -56% at 15K.
- BCS/CCS overlap (`xe-serve` v0.11.0, 2x B70): Qwen4 8,820-tok prefill +35.7% (9,659 -> 13,110 tok/s); Qwen3 +18.4% (2,699 -> 3,197); Flash-180B 1x B70 route -47.4% (3,035 -> 1,597 ms).
- Pre-warmed INT8 `lm_head` (`xe-serve` v0.11.0, Qwen3 2x B70 MTP-3): 40.1 -> 104.5 tok/s. Calling-thread PLE (Ryzen 7 255): 61 -> 12 us (2 rows).
