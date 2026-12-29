# Intel Arc Pro B60/B70 (Battlemage Xe2) Theoretical Ceilings & Silicon Datapaths

Always compute the Intel Xe2 silicon roofline before running multi-hour sweeps or writing GPU kernels. Spec-sheet peaks overstate real throughput; use measured B70 datapath and bandwidth anchors from the cookbook & B70-DOCS campaigns.

## 1. Intel Xe2 (`bmg_g31`) Silicon Datapaths & Measured Anchors

| Hardware Path (per Xe-core per clock) | Peak Rate | Practical Role on Arc Pro B60/B70 |
|---|---:|---|
| **XMX FP16 / BF16 (`DPAS K=16`)** | 2,048 ops (**~183.5 TFLOPS** @ 2.8 GHz) | Where W4A16/W8A16/FP8 decode & prefill land after register/SLM unpack (~75–85 TFLOPS conservative sustained floor at 230 W) |
| **XMX INT8 (`s8 x s8` / `s8 x u8`, `K=32`)** | 4,096 ops (**367 TOPS**) | **2x prefill & exact 2-nibble `W4A8` compute path on Xe2** (`exl3_dense_prefill_l2` INT8 strips, `W8×U8` zero-bias EXL3 MoE prefill) |
| **XMX INT4 (`s4 x s4` / `u4 x u4`, `K=64`)** | 8,192 ops (**734 TOPS**) | **4x BF16 / 2x INT8 systolic peak** (`intel_sub_group_i4_i4_matrix_mad_k64` & ESIMD); pairs naturally with `H128` Hadamard group-64 rotated 4-bit activations (`W4A4` drafters with `ndiff = 0` verify & `StripInt4` L2-Strip prefill doubling L2 column capacity) |
| **FP8 / MXFP4 / NVFP4** | **No DPAS on Xe2** | Bandwidth-saving byte-storage formats only; unpacked in registers to FP16/BF16 |
| **DP4A (vector)** | 1,024 ops | `llama.cpp` SYCL MMVQ decode with `Q8_1` activations (`M <= 8`) |

| Memory & Interconnect Fact | Measured / Real Anchor | Notes |
|---|---|---|
| Pin GDDR6 bandwidth (B70 32 GB) | 608 GB/s spec -> **521–528 GB/s** sustained copy | Use **525 GB/s** for practical decode rooflines; `~532–549 GB/s` achieved by TensorFold MLX INT4 (`87–90%` of pin), `493 GB/s` aligned `Q6_K` (Strata), `381 GB/s` EXL3 `M=4` verify (`63%`) |
| Visible VRAM (`vram_mm`) | ~32,615–32,656 MiB per B70 | Keep `>= 1,500–2,048 MiB` free on C1; `< 500 MiB` hard abort; never allocate beyond `free - 4 GiB` in diagnostics |
| **16-byte block alignment** | **2.3x–4.7x** measured impact (Strata) | Xe2 splits misaligned 16-byte loads! `IQ4_XS` (136 B), `IQ3_XXS` (98 B), `Q8_0` (34 B) are NOT 16-byte aligned; aligned native packs win big |
| SLM & GRF per Xe-core | **128 KB SLM**; `128` or `256` GRF (`-ze-opt-large-register-file`), SG `16/32` | Always compile AOT CUTLASS Xe2 with `-Xs "-device bmg_g31 -options -ze-opt-large-register-file"` |
| Dual-card PCIe (x8/x8) | **11.1–11.9 GB/s copy-only P2P, NO peer atomics** | Stock oneCCL TP2 loses `-45%..-71%`; peer-store collectives without atomics (`TensorFold --tp 2` PR `#3586`, `GGML_SYCL_TP_P2P=2`) win `1.25x–1.5x` (`~19.9 us` per 160 KiB exchange) |

*(For Arc Pro B60 24 GiB, scale VRAM to 24 GiB and measure device-copy bandwidth live before pricing.)*

## 2. Decode Ceiling (Memory-Bandwidth Bound)

Bytes read from GDDR6 per generated token at context length `L`:

```text
B_token(L) = B_dense_visits
           + B_active_experts_visits
           + B_lm_head
           + B_kv_read(L)
           + B_recurrent_state
```

Watch four common counting errors across real B70 model families:
1. **Looped architectures (`Inkling 2 Mini`):** count *visits*, not stored layers (24 stored layers, layers 6–17 run 3 passes -> **48 visits**, `5.4B` effective active vs `3.4B` physical).
2. **Large-vocabulary `lm_head`:** `vocab=201K–248K` in BF16 is `0.93–1.2 GB` (`15–20%` of the entire decode step!). Recasting it to FP32 per step reads/writes an extra `1.72 GB` (why vLLM PR `#69186` gained `+39–42%`).
3. **Hybrid / SWA / Mamba / GDN KV reads:** only full-attention visits grow linearly with `L` (`32–38 KiB/tok` fp8 on Qwen3.8-27B — co-dominant with weights past `~100K`; `32 KiB/tok` BF16 on Inkling's 8 full visits while 40 SWA visits cap at `1,024`).
4. **MoE residency vs PCIe streaming (`Qwen3.8-Flash-Next 125B-A6B`, `Ornith-1.5-122B`):** compare total expert bytes to available 1-card or 2-card VRAM first. A PCIe miss stream at `11.5 GB/s` costs a third of a Flash-Next round (`residency before streaming`).

```text
decode_ceiling_tok_s(L) = BW_sustained_B_s / B_token(L)
```

### Speculative Decoding Ceiling (`DFlash` / `DSpark` / `MTP`)

With draft length `k` and mean accepted tokens per verify step `a` (`1 <= a <= k + 1`):

```text
t_verify = max(B_token(L) / BW_sustained,  (k + 1) * FLOPs_per_tok / Compute_practical)
t_step   = t_draft(k) + t_verify
tok_s    = a / t_step
```

Key empirical rules:
- **Verify kernel must scale cleanly at `M = k + 1`:** Replacing Triton `M=8` MoE verify with native NVFP4/MXFP8 CUTLASS Xe2 cut Inkling's 44-visit MoE verify from ~93 ms to ~25 ms (`57.2 -> 80.4 tok/s` card sampling, `71.6 -> 95.1` greedy).
- **Drafting fails when undrafted decode is launch-bound:** On unpatched llama.cpp SYCL Inkling (running at only 15% of byte ceiling), DSpark `n=3` *lost* `-31%` (`DNR-034`).
- **Draft-side quantization is independent of target:** On quantized dense targets, external drafters trained on BF16 hidden states lose (`DFlash2` on quantized 27B: `25 vs 51 tok/s`); use native MTP/DFlash trained on the target's actual representation.

## 3. Cold Prefill Ceiling (Compute Bound)

```text
FLOPs_prefill(L) = 2 * active_params_per_tok * L
                 + 2 * n_full_attn_visits * attn_hidden * L^2
                 + 2 * n_swa_visits * attn_hidden * L * min(L, window)
```

Divide by practical BF16 XMX (`~78 TFLOPS`) — or `~180 TFLOPS` only when **true `s8 x s8` INT8 prefill GEMMs** are active (`exl3xpu` int8 prefill). If a requested prefill target exceeds `~50–65%` of raw BF16 XMX peak on 1x B70 (e.g. `10,000 tok/s` on a `5.4B`-active model requires `108 TFLOPS` sustained across every op), state early that it requires 2x B70 or INT8 `s8 x s8` prefill.

## 4. KV Cache & vLLM SWA `--max-num-batched-tokens` Ceiling

- **Full-attention KV bytes/token:** `2 * N_full * H_kv * D * b_kv` (`b_kv = 2` BF16, `1` FP8/Q8_0, `~0.56` Q4_0).
- **vLLM SWA in-flight reservation:** `SlidingWindowManager` scales SWA block reservation with `--max-num-batched-tokens` across all SWA visits. On Inkling (40 SWA visits):
  - `mbt=4096/8192` -> SWA demands `10.2–17.4 GiB`, collapsing max context to `~7K`.
  - `mbt=2048` -> `106K` DSpark / `200K` no-spec.
  - `mbt=1024, u=0.95` -> **`163K` DSpark (`194.1K` KV)** / **`256K` no-spec (`273.8K` KV)**.
  - `mbt=512, u=0.95` -> **`308,696` KV tokens** no-spec.
- **Dense 27B at 250K–262K:** On 1x B70, `exl3xpu` fp8 KV holds `287K` KV tokens (`245K` real prompt); TensorFold fits `250K` on 1 card with `int8` KV (`20.7 tok/s`, no prompt cache left over — `DNR-023`) or `250K` with `bf16` KV on 2 cards `--tp 2` (`63.3 tok/s`).

Run `python3 skills/intel-xpu-inference-optimisation/scripts/b70_ceiling.py --spec examples/<model>.json` on the worked examples (`inkling2-mini-b70.json`, `qwen38-27b-dense-b70.json`, `nemotron35-30a3-b70.json`).

---

## 5. Single-Card Battlemage SKU Roofline Table (`B50` / `B570` / `B580` / `B60` / `B70`)

| SKU | Arch / Target | Xe-cores | VRAM (Usable Cap) | Pin BW | Practical Decode BW (~86%) | Target `Qwen4-35B-A3B` Weight Budget (`--no-mtp`) |
|---|---|---:|---|---:|---:|---|
| **Arc Pro B50** | `bmg_g21` | `16` | `16 GB` (`~15.0 GiB`) | `224 GB/s` | `~193 GB/s` | `<= 12.0–13.5 GiB` (fits `64K–128K` KV + DFlash-2) |
| **Arc B570** | `bmg_g21` | `18` | `10 GB` (`~9.2 GiB`) | `380 GB/s` | `~327 GB/s` | `<= 7.5–8.3 GiB` or hybrid host-RAM MoE (`--moe-host-layers` / cache) |
| **Arc B580** | `bmg_g21` | `20` | `12 GB` (`~11.2 GiB`) | `456 GB/s` | `~392 GB/s` | `<= 9.0–10.2 GiB` (fits `32K–64K` KV) or hybrid host-RAM MoE |
| **Arc Pro B60** | `bmg_g21` | `20` | `24 GB` (`~22.5 GiB`) | `456 GB/s` | `~392 GB/s` | `16.24–18.74 GiB` (`XeBit4.3` / `XeBit4.9` 100% resident) |
| **Arc Pro B70** | `bmg_g31` | `32` | `32 GB` (`~30.5 GiB`) | `608 GB/s` | `~525 GB/s` | `16.24–23.66 GiB` (`XeBit4.3` / `4.9` / `6.1`), simulate `bmg_g21` via `--vram-cap` |

*Always simulate `bmg_g21` capacity limits on B70 using `--vram-cap 15.0 / 11.2 / 9.2` AND compile kernels for `bmg_g21` explicitly (`0 B` spill required on both `bmg_g21` and `bmg_g31`). Scale B70 bandwidth-bound decode projections proportionally by pin BW (`224/608`, `380/608`, `456/608`), clearly labeled as derived until measured live on `bmg_g21` silicon (`R8`).*


---

## 6. `xe-serve v0.14.0` Battlemage Systems Ceiling Update

All figures below cite the `xe-serve` release checkout (`docs/AGENT-UPGRADE-v0.14.0.md`, `docs/DRAFTING-ARCHITECTURE.md`, `CHANGELOG.md`, `kernels/build_all.sh`).

- **Kernel-pack & load-time zero-spill gate (`v0.14.0`):** ships **26 required AOT modules / 78 files** (`bmg_g21` + `bmg_g31` + SPIR-V; `27` modules / `81` files with optional `qwen3_verify_shared_kv`) with **`0 B` register spills** (`SHA-256: bf2708b37bb85fe5dec639e72528fc4a7d181d0c701989f335736b4847f13133`). Enforced at three layers: (1) `kernels/build_all.sh` `.ze_info` exact counts + `0 B` spill across both SKUs; (2) `tests/audit_static.py` `VER-019` `_decode128` spill-coverage gate and literal `get_kernel`/`try_get_kernel` existence gate; (3) runtime `zeKernelGetProperties().spillMemSize` fail-closed gate (`src/kernel_spill_gate.hpp`, failing required kernels at create and optional kernels before first dispatch).
- **B70 physics used by the kernels:** 32 Xe2 cores, 24 MiB L2 (QSA row tiler keeps score tiles `<= 12 MiB`), 128 KiB SLM per Xe-core, and **608 GB/s** pin bandwidth (**456 GB/s** on B60/B580, **224 GB/s** on B50). Use **525 GB/s** as the conservative sustained-copy roofline on B70, while optimized `M=1` decode streams reach **560–574 GB/s**.
- **GRF occupancy arithmetic:** 256-GRF mode doubles per-thread registers but halves hardware threads per Xe-core (`64 -> 32`). Keep latency-bound decode/verify kernels in 128-GRF twins (`*_decode128`, including `inkling2_ops_decode128` `+5.1%`) and large prefill or wide XMX attention kernels (e.g. `qwen4_ms_attn_gqa_xmx_d256_s1`, 0 B spill at 256-GRF vs `7,296 B` spill at 128-GRF) in 256-GRF modules.
- **Single-card 1M context & asymmetric `k8v4` frontier (`v0.14.0`):** `--kv-quant k8v4` (K=INT8 + V=Manifold4b + 4 BF16 V sinks) fits `1,048,576` tokens on one 32 GB B70 (`30.30 GiB` VRAM) with native XMX prefill (`qwen4_qsa_xmx_prefill_v2_ki8_vmf4`, single-pass `G=12` variant `_g12`, FWHT-256 unrotation fused in SLM epilogue) reaching **`10,260.7 tok/s`** (`8K`), **`9,916.7 tok/s`** (`32K`), and **`9,365.7 tok/s`** (`64K`) (`3.95x–4.11x` vs fallback, exact).
- **Recurrent state & dense KV frontiers (`v0.14.0`):** `XE_GDN_SSTATE=bf16` halves GDN `S_state` (`60 -> 30 MiB/slot`, `-960 MiB` at `C=32`, FP32 accumulators, `4/4` depths exact); dense Llama/Qwen `d128` gains zero-spill `--kv-quant int8` (`2.0x` KV VRAM savings).
- **Verify scaling `V(M)/V(1)` & MoE locality ceiling (`v0.14.0`):**
  - Sparse MoE (`Qwen4-35B-A3B`, 256E top-8): live B70 locality measures **`U(8) = 28–35`** unique experts/layer (`ρ ≈ 0.54` vs uniform-random `57.4`) and **`V(8)/V(1) ≈ 1.60x`** (`7.81 -> 12.52 ms`, `~0.575 ms/row` marginal).
  - Dense 12B (`Gemma-4 12B`): current verify scales `2.22x` at `M=8` (`1.58x` at `M=5`), so `B=16` (`K=7..15`) only beats `B=8` once dense verify scales near-flat (`V(16)/V(8) < 1.2x`) AND a compact INT8 draft head replaces the `2.01 GB` full-vocab BF16 head.
- **Multi-slot exact & TP=2 prefill frontiers (`v0.14.0`):** under real model-card sampling (`T=1.0, P=0.95, K=20, seed=42`), exact pointer-table XMX multi-slot decode reaches **`515.2 tok/s` (`C=16`) and `536.1 tok/s` (`C=32`)** (`ndiff = 0` vs `C=1` on greedy parity); `C=16` DFlash-2 swarm reaches **`329.7 tok/s`** aggregate (`4x` concurrency vs `v0.13`); INT8 SP RS/AG TP=2 prefill collectives (`M > 32` only, `1.94x` computed wire reduction) lift 2× B70 prefill **`+9.36%`** P2P (`12,021 -> 13,145 tok/s` @ 11.1K) and **`+14.28%`** Host-USM (`11,433 -> 13,066 tok/s`).
- **Prefill-stall latency frontier (`v0.14.0`):** `--prefill-layer-slice 2` drops concurrent decode `p99 TBT` **`9.25x`** (`118.5 -> 12.8 ms`, worst `280.5 -> 18.4 ms`) with exact output.
- **Measurement arithmetic:** report `achieved_GB_s = bytes / median_us / 1e3`, `pct_of_peak = achieved_GB_s / 525 * 100`, and compare kernel medians only under controlled interleaving. Single-shot invocation order is not evidence (see `references/kernels-xe2.md` measurement protocol).

## 7. Host-side ceilings: PCIe BCS, CPU-cold decode, NVMe (`xe-serve v0.15.0`)

Cold experts cost whichever of these three paths is slowest for the bytes they must cross. Compute each before blaming a kernel.

| Path | Ceiling | Source |
|---|---:|---|
| PCIe BCS host->device copy engine (Gen5 x16 Pro B70) | about `15 GB/s` | measured |
| PCIe link, per direction (`GT/s * 128/130 / 8 * width`) | Gen3 x16 `15.8`, Gen4 x16 `31.5`, Gen5 x16 `63` GB/s | arithmetic |
| CPU EXL3 `mul1` expert decode, AVX2+F16C, 8 physical cores | about `5 GB/s` (`0.6 GB/s` per core) | measured |
| CPU EXL3 decode, many-core host | `0.6 GB/s x cores`, capped at `0.8 x` measured streaming read | estimate (`20–60 GB/s` class) |
| NVMe Gen3 x4 sequential model reads | `2.4 GB/s` | measured |
| NVMe Gen4 x4 sequential model reads | `6.5 GB/s` | measured |

- **Decision rule:** CPU-cold on when `cpu_GB_s >= 1.25 x pcie_bcs_GB_s`, the model format supports it, and cold experts are RAM-resident. Otherwise PCIe BCS stays primary.
- **Miss-bound decode:** `tok/s <= read_GB_s / cold_GB_per_token`. Compare against the measured `tok/s` before touching kernels; a gap to this ceiling is tier policy, a result at the ceiling needs a faster drive or more RAM.
- **`2× Arc Pro B70` receipts (real sampling `T = 1.0, P = 0.95`):** DeepSeek-V4.1-Flash `1214` `2.5bpw`: `1,426.4 tok/s` prefill at `45.4K` with `--yoco-prefill-keep 128 --yoco-prefill-mode exact` (`+73.5%` over `822`), `15.85 tok/s` warm decode (Split-KV). `Glm5Next` `318B` `2.5bpw`: `15.20 tok/s` pure serial decode (`17.3x` over the first working build at `0.88`), `719.5 tok/s` prefill at `32K` (`48.6x` over the `14.8 tok/s` auto-chunk trap).


## 8. `xe-serve v0.16–v0.17` Closed-Form Battlemage Xe2 Laws & Multi-GPU Ceilings

1. **EXL3 `mul1` Is Bandwidth-Bound (`95.6%` MBU), Never ALU-Bound:**
   - Lookup-free shift-register `mul1` (`uw*ud` `0x83DCD12Du` + `dot_acc_sat(..., 0x6400u)` deferred affine, `0 B` SLM LUT, `0` indirect `a0.0` shuffles) executes in `3.63–4.00 ALU1 ops/wt` — strictly below even Arc Pro B60's tightest `3.92–4.90 ops/wt` decode ALU budget (`20 Xe @ 2.40 GHz`, `456 GB/s`). On `1× B70`, `exl3_mul1_lmhead_dec_b10` sustains **`564.0 GB/s` (`95.6%` of the `590 GB/s` Level-Zero read roof)**. Any sub-85% MBU EXL3 kernel is occupancy-, Split-K-, or launch-bound, never `mul1`-ALU-bound.
2. **Level-Zero In-Order Launch Boundary Law (`~1.93 µs/launch`) & `KernelDispatchCache`:**
   - On `M=1` decode (`1× B70`), eliminating `114` projection launches (`931 -> 817` via paired Split-K) saved **`220.0 µs/tok`** = **`~1.93 µs/launch`** of GPU command-streamer boundary overhead; a second wave (`1,179 -> 1,029` launches/tok) lifted `4K/16K/32K` serial decode `+4.0–4.5%` (`ndiff = 0`).
   - Host-side `KernelDispatchCache` (dirty-argument tracking across up to 32 kernel arguments, cleared automatically on USM `free_*`) cuts `zeKernelSetArgumentValue` driver calls by **`75%` (`4.0×`)**.
3. **Little's Law Dual-GRF Occupancy (`128-GRF` `4.3×` vs `256-GRF` `2.15×`):**
   - `bmg_g31` supports `2,048` resident threads (`32,768` lanes) at `128-GRF` vs `1,024` threads at `256-GRF`. Covering GDDR6 load latency requires `~475` in-flight cache lines (`128-GRF` provides `4.3×` latency hiding vs `2.15×` at `256-GRF`). Compile `M <= 16` decode/verify kernels into `-D<MOD>_DECODE128_ONLY`-guarded `_decode128` twins (`-35.4 MiB` leaner AOT pack) and apply per-kernel `[TS-PROFILE]` Pareto filtering so wide-register `256-GRF` XMX/HC/router winners remain on `256-GRF`.
4. **`734 TOPS` `INT4×INT4` (`K=64`) vs `367 TOPS` `INT8×INT8` (`K=32`) Break-Even Law (Opt-In Dense Regime):**
   - `INT8×INT4` mixed-input DPAS executes at `K=32` (`367 TOPS`), NEVER `734 TOPS`. Reaching `734 TOPS` requires true 4-bit activations (`s4×s4` / `u4×u4`, `K=64`). With 4-bit weights from `608 GB/s` GDDR6, compute-bound break-even occurs around $M \gtrsim 300\text{–}453$ rows on **large-`(K,N)` dense GEMMs** — or **$M \gtrsim 50\text{–}75$ rows** once weights sit inside `24 MiB` L2 (`~3 TB/s`) via `exl3_dp_strip_i4` (`0.5 B/wt`, doubling L2 strip width on Pro B50 `2 MiB` / B580 `9 MiB` / B70 `12 MiB` caps). Keep `StripInt4` **strictly opt-in** (`--exl3-prefill-dtype int4` / `XE_EXL3_DP_INT4=1`): on sparse MoE models (`Qwen4-35B-A3B` at `4K`, `8,520.7 tok/s` vs `~9,617 tok/s` `StripInt8` on `1× B70`), routed MoE dominates prefill and two-stage `BF16 -> Had128 -> INT8 -> INT4` activation quant adds launch/precision overhead.
5. **Dual-BCS Full-Duplex DMA (`BCS0` + `BCS1`):**
   - Exposing a secondary Level-Zero copy queue (`copy_cl2_`, `BCS1`) separates H2D promotions/prefetches from D2H demotions/captures, unlocking full-duplex PCIe overlap without blocking `BCS0`'s `IN_ORDER` stream.
6. **Homogeneous `--tp` vs Heterogeneous `1..N` `--pp auto` Multi-GPU Law:**
   - **Homogeneous `2×` / `4×` cards (`--tp 2` / `--tp 4`):** Requires matched VRAM and bandwidth; auto-select the highest-VRAM P2P clique (`--devices auto`) so an auxiliary `12 GB` card at `device 0` never throttles two `32 GB` cards at `devices 1, 2`.
   - **Heterogeneous `2..N` cards (e.g. `2× 32 GB B70 [608 GB/s] + 1× 12 GB B580 [456 GB/s @ PCIe4 x4] = 76 GB`):** Never run symmetric TP across asymmetric VRAM or narrow `PCIe4 x4` links (`80+` collectives/tok throttle to the weakest link). Use **VRAM × Bandwidth × Head-Weighted `--pp auto`**: pin `front_extra` / `back_extra` (`lm_head` + `MTP`/`DSpark`) on the `32 GB / 608 GB/s` cards, assign the `12 GB` card its proportional layer slice (`~12–15%`), and transfer only **one activation vector (`8–16 KiB/tok` = `< 3 µs` on PCIe4 `x4`!)** per stage boundary (or partition into a dual-server fleet via `--devices 0,1` + `--devices 2`).
