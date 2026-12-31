# 02 Occupancy (idle or tail threads)

**You see:** achieved GB/s far below SKU sustained BW, AND `waves < 1`, a tail wave (`1 < waves < 4` fractional), or 1 workgroup running all rows.

**Why:** threads stall on global loads. Xe2 hides stalls with concurrent hardware threads: 64/Xe-core at 128 GRF, 32 at 256 GRF. Below 1 wave, cores sit empty. At 1.25 waves, the last 0.25 wave runs while 75% of the GPU waits. One atomic WG uses 1 of 32 Xe-cores.

**Prove it:**
1. Compute `waves = workgroups * sg_per_wg / hw_threads` for your SKU and GRF mode (`00-start.md`).
2. Compare the same source at 128 GRF vs 256 GRF (both 0 spill), OR double workgroups and run AB/BA.

**Attack (IF / THEN):**
- IF memory-bound decode runs at 256 GRF -> move to 128-GRF module (if 0 spill on `bmg_g31` and `bmg_g21`).
- IF small-N or small-M under-occupies cores -> split-K or split-KV with a **parallel** combine.
- IF small-N decode GEMV (`N <= 2048`) uses 32 SG/WG -> drop to 8 or 16 SG/WG (`lws = 128` or `256`).
- IF 1 WG serializes atomics -> replace with multi-WG histogram + atomic-free stable scatter (`ceil(P / 2048)` WGs).
- IF decode all-reduce uses 1 WG for all M rows -> dispatch 1 WG/row.
- IF loads chain serially -> issue independent loads before consuming the first.

**Keep:** reduction order must stay independent of `M`, or speculative verify diverges from `M = 1` serial greedy (`08-wrong-output.md`).

**Do not:**
- Do not pick split-KV from a 1-layer microbench. Static Triton split-KV (80/128) looked 1.4x-3.3x faster alone and lost -10% to -12% live in vLLM XPU (sequential combine + L2 pressure). Revisit with runtime splits + parallel combine (ESIMD won +3.7% to +4.5% at 64K-128K; `11-contradictions.md`).
- Do not ban 256 GRF blindly in decode. If total grid `<= 32` small WGs, all fit in 1 wave at 256 GRF (`q4df_block_attn_xmx_bf16`, `xe-serve` v0.11.0; ESIMD `PagedXmx<M>`, vLLM XPU).

**Measured evidence:**
- 160 WG x 8 SG = 0.625 waves at 128 GRF vs 1.25 at 256 GRF; `mlp_down` 445 vs `mlp_up` 518 GB/s (`xe-serve`, Qwen4, B70; observational across 2 shapes).
- Single-WG `qwen4_moe_bucket_slm`: 6.29 ms/8K chunk on 1/32 cores -> 32-WG stable counting sort (`xe-serve` v0.11.0, Qwen4-35B-A3B, B70, 0 spill, bit-exact).
- Zero-atomic Split-K4 HC (4 KiB SLM + 32 KiB L2 partials): -14.4% M=8 HC (`xe-serve` v0.10.0, 1x B70).
- Small-N decode GEMVs at 32 SG/WG stalled near ~300 GB/s (`xe-serve` Wave 4, B70; single observation).
