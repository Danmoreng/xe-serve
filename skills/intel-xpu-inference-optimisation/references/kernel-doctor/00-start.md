# Xe2 kernel doctor: find what time is waiting on

Write down three things before editing: what the kernel waits on, its floor in us, and the gain your change predicts.

## Think in this order

1. **Check leverage.** Continue only if the removable share of end-to-end time is >= 10%.
2. **Declare correctness.** Bit-exact (`ndiff = 0`) or declared precision trade-off (`08-wrong-output.md`).
3. **Count work.** Unique bytes (`bytes`), total bytes loaded across all WGs (`loaded_bytes`), and FLOPs (`flops`).
4. **Price SKU floors.**

| SKU | Target | Cores | Pin BW | Sust. BW | 128-GRF thr | 256-GRF thr |
|---|---|---:|---:|---:|---:|---:|
| B70 | `bmg_g31` | 32 | 608 GB/s | 525 GB/s | 2048 | 1024 |
| B580 | `bmg_g21` | 20 | 456 GB/s | 392 GB/s | 1280 | 640 |
| B570 | `bmg_g21` | 18 | 380 GB/s | 327 GB/s | 1152 | 576 |
| B50 | `bmg_g21` | 16 | 224 GB/s | 193 GB/s | 1024 | 512 |

- `memory_us = bytes / (sust_GB_s * 1e3)`
- `xmx_us = flops / (80e6 * cores / 32)` (BF16 DPAS practical ~75-85 TFLOPS on B70; `bmg_g21` scaled by core count, derived; DPAS kernels only).
- `waves = workgroups * sg_per_wg / hw_threads`.
- `bytes / measured_us` is modeled unique BW, not a DRAM counter; L2-cached kernels can exceed pin BW.

5. **Open ONE page** (first match wins). `scripts/diagnose_kernel.py --sku <sku>` runs steps 4-5.

| IF you observe | Waiting on | Open |
|---|---|---|
| Output differs, or oracle unverified | correctness bug | [08-wrong-output.md](08-wrong-output.md) |
| `spill_size > 0` on `bmg_g31` OR `bmg_g21` | loop scratch spills | [04-registers.md](04-registers.md) |
| Canary drifts > 5%, or GPU shared | measurement noise | [09-measurement.md](09-measurement.md) |
| `host_wall >> gpu_span`, OOM w/ free VRAM, offload stall | host, allocator, tier I/O | [10-host-and-tiers.md](10-host-and-tiers.md) |
| `loaded_bytes / bytes > 1.1`, repeated transform, sliced batch | redundant work | [07-redundant-work.md](07-redundant-work.md) |
| Measured <= 1.25x `memory_us` (memory dominates) | GDDR6 bandwidth | [01-bandwidth.md](01-bandwidth.md) |
| Under ~20 us, or hundreds of tiny launches/step | launch, tail, or replay | [03-launch.md](03-launch.md) |
| `waves < 1`, tail wave (`1 < waves < 4` fractional), 1-WG atomic | idle or tail threads | [02-occupancy.md](02-occupancy.md) |
| Barriers, SLM staging, bank conflicts, cross-rank sync | slowest thread or sync | [05-sync.md](05-sync.md) |
| Large matmul/attn far above `xmx_us`, or scalar unpack | arithmetic or unpack | [06-compute.md](06-compute.md) |

Reference pages:
- Contradictory advice resolved: [11-contradictions.md](11-contradictions.md)
- Closed dead ends + reopen triggers: [12-dead-ends.md](12-dead-ends.md)
- Wrong first diagnoses: [13-cases-wrong-first-a.md](13-cases-wrong-first-a.md), [14-cases-wrong-first-b.md](14-cases-wrong-first-b.md)
- End-to-end wins: [15-cases-end-to-end.md](15-cases-end-to-end.md)

6. **Write a hypothesis:** "It waits on X because Y. Changing Z moves it from A us to B us."
7. **Prove X with the page's probe** before optimizing.
8. **Change one thing and check against B.** Missing B means the diagnosis was wrong: return to step 3. Do not tune constants to rescue a wrong guess.

## Why a kernel is slow

Threads loading GDDR6 stall until data returns; the core hides stalls by switching threads, so you need enough waves (02). When the bus is full, only fewer bytes help (01, 07). Register overflow spills inside the loop (04). Barriers hold fast threads for slow ones (05). Every launch pays a start and tail where cores sit partly empty (03).
