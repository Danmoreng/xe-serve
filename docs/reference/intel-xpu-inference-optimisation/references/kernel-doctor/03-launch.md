# 03 Launch overhead, replay, and kernel fusion

**You see:** a kernel under ~20 us, or hundreds of tiny launches per step with low effective GB/s on tiny buffers.

**Why:** four separate costs hide behind "launch overhead":
1. **Host submit** (ioctl / queue submit).
2. **Device start/tail** (~0.97 us/launch inside a recorded command list on B70; 5-7 us on unfused small-N GEMVs).
3. **Dependency drains** (barrier between producer and consumer).
4. **Intermediate DRAM round-trips** (write then re-read).

Graph or command-list replay hides (1), NOT (2)-(4).

**Prove it:**
1. Double input size. If runtime barely moves, launch/tail dominates.
2. Check replay mode: `XE_SERVE_HOST_PROFILE=1` with `record > 0` in steady decode proves missing replay.
3. Count launches/step and price intermediate DRAM bytes between neighbours.

**Attack (IF / THEN):**
- IF running eager -> enable command-list or XPU graph replay FIRST (~1,000 host submits -> 1). Keep NEO direct submission ON.
- IF fusion removes a **large DRAM intermediate** (prefill MoE `gate_up`, ActQ) -> fuse producer, transform, and quantizer.
- IF replay is ON and kernels are tiny decode ops -> fuse ONLY IF GRF stays flat, NO SLM barrier is added, and live A/B wins.
- IF launch count is inflated by a tiny fixed tile -> enlarge rows per launch to fit L2 (QSA indexer 128 -> 1,536 rows/launch inside 12 MiB L2 = 12x fewer launches, `xe-serve` v0.11.0).

**Keep:** fused kernels must match intermediate BF16 rounding and `exp`. Skipping rounding shifted KL by 0.023-0.040; keeping it gave KL = 0 (`xe-serve` v0.3.1).

**Do not:**
- Do not fuse decode kernels blindly under replay. Live 2x B70 A/B (`xe-serve` v0.11.0): `XE_HC_ROT_FUSE` lost -6.1 tok/s M=1 / +0.84 ms M=8; `XE_MOE_GU_HAD_FUSE` lost -3.0 tok/s / +0.24 ms; `XE_SILU_ROW_FUSE` lost -3.2 tok/s; fused `sk4_m8` lost via added SLM barrier. Revisit only with <= same GRF and 0 added barriers.
- Do not fuse tiny kernels under vLLM XPU graph replay for launch savings (0% live). Revisit only when DRAM bytes drop.
- Do not add speculative drafting to a launch-bound engine (`DNR-034`: -31% on unpatched `llama.cpp` SYCL Inkling). Revisit after baseline nears byte floor.
- Do not disable NEO direct submission (`DNR-020`: -6% 1x, -17%..-23% TP2, TensorFold B70).

**Measured evidence:**
- Graph replay: +34.1% short / +26.6% 8K decode, 5/5 greedy identical (`llama.cpp` SYCL, Inkling 2 Mini, 1x B70).
- `xe-serve` v0.11.0 2x B70: M=1 776-854 launches = 0.75-0.83 ms gaps; M=8 1,085 = 1.05 ms.
- Host-USM 4-WG fused AR+HC (`xe-serve` v0.11.0, 2x B70): won M=2..8 (-0.11 ms), lost M=1 (-1.8 tok/s).
- `qwen4_moe_gather_bf16` standalone (`xe-serve` v0.11.0, 1x B70): 6-block AB/BA 0.998 (CI95 [0.992, 1.008]) — at launch floor.
