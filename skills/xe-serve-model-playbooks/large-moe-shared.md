# Large MoE (`100B–1T+`) Shared Optimization Playbook & Architecture Matrix

> **Jump:** §1 Seven Day-0 Xe2 pillars · §2 Shared vs model-specific matrix · §3 Verified `2× B70` receipts · §4 Diagnostic & hardware fit

Load this playbook first whenever bringing up, profiling, or optimizing any `> VRAM` MoE (`DeepSeek-V4.1 748B/763B`, `GLM-5.3 318B`, `Mistral 5 / NemoChonk 95B/422B`, `Qwen3.8-180B`, `GPT-OSS 120B`).

## 1. Seven Mandatory Day-0 Pillars on Xe2

1. **Exclusive 3-tier slab (`VRAM -> pinned RAM -> O_DIRECT / io_uring NVMe`):** never build an inclusive host cache (`55%` vs `96%` coverage on `318B`). Allocate one fixed-stride `256 B`-aligned VRAM slab + `256`-slot (`<= 2 GiB`) `rt.alloc_host(..., 4096)` chunks under `HostPinBudget` (never `> 4 GiB` `alloc_imported_host()` — `DEVICE_LOST 0x70000001`). Reserve `alloc_imported_host()` strictly for small (`<= 128 MiB`) `h_raw_stage` buffers; size fixed scratch + KV/state + `d_raw_stage`/`d_demote_stage` first.
2. **Full-duplex BCS (`BCS0` + `BCS1`) + `d_demote_stage` + Hit-First Wave 0/1:** copy evicted VRAM victims to `d_demote_stage` (`608 GB/s` VRAM→VRAM, `~12 µs`), overwrite the freed slot immediately, and drain `d_demote_stage -> host_slab` asynchronously while CCS executes **Wave 0 (VRAM hits)** overlapped with **Wave 1 (`io_uring` `PRE_COLD` + BCS misses)**.
3. **GPU-side cold EXL3 repack (`dsv41_exl3_repack_expert`):** read raw `trellis`/`suh`/`svh` in parallel `O_DIRECT` / `io_uring` (`128-QD`) into `h_raw_stage`, `h2d_bcs` to `d_raw_stage`, and repack `gate+up+down` on GPU in one launch (`~50 µs` vs `~5 ms` CPU).
4. **Batched 5-launch slab-indexed EXL3 MoE decode (`M <= 16`):** `exl3_moe_input_had128_slab_bf16` → `exl3_mul1_moe_dec_slab_b*` (`z=2`) → `dsv41_moe_swiglu_rot_slab` (fuses clamped SwiGLU + routing weight `w` + `down` Had128) → `exl3_mul1_moe_dec_slab_b*` (`z=1`) → `dsv41_moe_combine` (`13×` fewer launches than per-expert GEMV loops).
5. **1-sweep strip-layered `16K–32K` prefill (`M > 16`):** gather active rows per expert (or `dsv41_moe_prefill.hpp` grouped INT8 XMX + Prefill Slab Loans + `2×8`/`2×16` zero-D2H ping-pong ring streaming where Miss Wave `k+1` is submitted on `bcs_ring_[bank^1]` *before* Wave `k` computes + `take_free_unpinned(host_epoch)` per miss wave while keeping `vram_lru_` pinned on the layer epoch). **Five lethal traps:** map `chunk <= 0` (`auto`) to `kMaxPrefill` (never clamp to `1`); assert `(size_t)M * l.K <= scratch_elems` covering `attention_heads * v_head_dim`; run `lm_head` on the **last row only**; tile `ix_score` in `64`-row blocks; and never start a second `> 30 GiB` pinned-host process while a prior run is still unpinning in `D`-state on `60–64 GB` RAM hosts.
6. **`128-GRF` decode twins & Split-KV sparse attention:** load all `M <= 16` decode/verify kernels from `*_decode128` (`dsv41_bf16_linear_r4` for `M < 8`, FP32-output `exl3_mul1_lmhead_dec_b*` for `lm_head`) and dispatch Split-KV `dsv41_sparse_attn_split` + `_s2` (`4.4–4.7×` at `M=1`, `0 B` spill, no key-row prefetch).
7. **VRAM × Bandwidth × Endpoint `1× → N×` `--pp auto` & `--ep 2`:** allocate `embed_tokens` (`XE_EMBED_HOST=1` host-gather on offload) only on Stage `0` and `final_norm + lm_head + MTP/DSpark` only on the last stage; use direct P2P `M >= 1` stage hand-offs and gate PP micro-chunking `C=4/8` on `!nvme_expert_offloading()`. Under `--ep 2`, widen P2P spin cap (`0x3FFFFFFFu`) + `host_barrier` before AllReduce.

## 2. Shared vs Model-Specific Architecture Matrix

| Dimension | DeepSeek-V4.1 (`748B`/`763B`) | GLM-5.3 (`318B`) | NemoChonk (`95B`/`422B`) | Qwen4 (`35B`/`180B`) | Shared Primitive |
|---|---|---|---|---|---|
| **Quant formats** | EXL3 **`mul1`**, native FP8/MXFP4 | EXL3 **`mul1`** (`2.5`), FP8 | Shortcut **MXFP4** + **FP8 `1×32`** | EXL3 **`mul1`**, XeBit | `qwen4_exl3*.cl`, `dsv41_repack.hpp`, `*_fp8*_xmx` |
| **Residual** | `mHC×4` (Sinkhorn-20) | `mHC×4` (Sinkhorn-20) | Wide Residual (`R=3`) | `hc_count=4` | `dsv41_hc_mix_split_p1/p2`, `glm5_hc_mix_xmx` |
| **Attention / Mixer** | Absorbed MLA + CED/YOCO | 34 KDA + 11 Absorbed MLA | 32/40 GDP `H=3` + 8/12 DSA MQA | 30 GDN + 10 QSA | `dsv41_sparse_attn_split`, chunkwise WY XMX |
| **MoE geometry** | `384E top-6` + shared + Engram | `288E top-8` + shared | `512E top-10` + shared (latent) | `256E/384E top-8` + PLE | Exclusive 3-tier slab + `io_uring` `PRE_COLD` |
| **Speculation** | DSpark (`--dspark 5`) + SoloSpec | Layer-45 MTP (`K=2`) + SoloSpec | Depth-3 MoE MTP (`K=3`) | `1207` MTP, DFlash-2, Glimpse | `clamp_spec_accepted_tokens`, `SpecAdaptiveBackoff` |
| **Multi-GPU & Cache** | `--pp auto`, `--ep 2`, Lineage | `--pp auto`, `--ep 2`, Lineage | `--tp 2`, `--pp auto`, `--ep 2`, Lineage | `--tp 2`, `--pp auto`, COW/XEP3 | `device_topology.hpp`, `qwen4_pp_split.hpp`, `lineage_prefix_cache.hpp` |

## 3. Verified `2× Arc Pro B70` (`+ 64 GB` RAM + Gen4 NVMe) Receipts (Real Sampling)

- **DeepSeek-V4.1 `1214` EXL3 `2.5 bpw` (`T=1.0, P=0.95`, `--moe-host-gb 42`, `--dspark 5`):** `--pp 2` **`33.06 tok/s`** warm code decode (`0.58 s` warm TTFT, `99.22%` VRAM+RAM hit), `40K` prefill **`1,182.9 tok/s`** (`--ep 2`: **`1,314.5 tok/s`**, `15.92 tok/s` @ `40K`), `34.3K` `LineagePrefixCache` Turn 2 **`1.65 s` TTFT (`15.4×`)**, `ndiff = 0`.
- **GLM-5.3 `318B` EXL3 `2.5 bpw` (`T=1.0, P=0.95`, `--moe-host-gb 44`, `--mtp-k 2`):** `--pp 2` **`22.50 tok/s`** warm code decode (`17.90 tok/s` @ `32K`, **`1,253.5 tok/s`** wide prefill; `0.88 -> 15.30 -> 22.50 tok/s` bring-up ladder), `--ep 2` `20.27 tok/s` (`1,310.4 tok/s` `32K` prefill), `19.0K` `LineagePrefixCache` Turn 2 **`0.94 s` TTFT (`17.5×`)**, `1M` native MLA KV = `11.97 GiB` BF16, `ndiff = 0`.
- **NemoChonk `95B` / `422B` MXFP4 (`T=1.0, P=1.0, min_p=0.005`, `--mtp-k 3`):** Nano `95B --tp 2` (resident): **`6,791 -> 1,912 tok/s`** prefill (`4K -> 256K`), **`163.3–172.2 tok/s`** decode; Flash `422B --tp 2 --moe-host-gb 42`: **`1,010.5 tok/s`** `64K` 1-sweep prefill, `7.60` GPU-only / `11.34 tok/s` opt-in `XE_MOE_CPU_COLD=1`, `16K` warm TTFT **`26.8×`**, `ndiff = 0`.

## 4. Quick Diagnostic Checklist & Hardware Fit

- **Shared multi-GPU contract (Thread 5):** `src/tp_collective.hpp` owns the N-rank recv/flag/all-gather geometry (TP2 sizes byte-identical); Qwen4 `--tp 4` runs only the generic non-overlap core and fails closed for `--dflash`, `--loop`, `--solospec`, `--suffix-draft`, `--tp-ratio`, `--tp-collective-dtype int8`, `XE_TP_OVERLAP` and `XE_DFLASH_TP=1`. `--ep 2` is exact 2-rank on all large-MoE families (`e % 2 == ep_rank`); do not assume `--ep 4`/`--tp 4` on DeepSeek-V4.1, GLM-5.3, NemoChonk (TP2 max) or Qwen3.5/3.8 hybrid (TP2 only). `[TS-MBU]` must attribute M=1 linears and `lm_head` in every engine (Qwen4 now covers EXL3, INT8 tiers, XeBit4/3, BF16, runtime INT8 and BF16/INT8/shadow-draft heads; LFM3 records `lm_head`). On every family, keep top-K + mass on one in-order list with one `sync()` and validate `rows <= cached_rows` before reusing graph/eager top-K caches (LFM3 fixed).
- Run `xe-serve doctor --model <dir> [--json]` first (`--moe-host-gb <= min(missing_gb, floor(ram_gb - max(12, ram_gb * 0.22)))`; `--moe-cpu-cold auto` stays on PCIe BCS `~15 GB/s` unless measured CPU rate `>= 1.25×` BCS; Gen4 NVMe `6.5 GB/s` vs Gen3 `2.4 GB/s` sets `tok/s <= read_GB_s / cold_GB_per_tok`):
1. **`cold_reads > 10%` after Turn 1:** verify exclusive (not inclusive) host slab, `DEC_PROMOTE=2`, and `--moe-hot-profile`.
2. **`cold_io > 5 ms/expert`:** verify GPU `dsv41_exl3_repack_expert` + `io_uring` `128-QD` `PRE_COLD` (no CPU `exl3_pack_supertile`).
3. **`h2d > 0.5 ms/expert`:** verify `<= 2 GiB` `alloc_host` chunks (zero CPU `memcpy`) + Wave 0/1 BCS overlap.
4. **GPU compute `> 40 ms/tok`:** verify `*_decode128` module handles, 5-launch batched slab MoE, `r4` small-M BF16, and Split-KV sparse attention (zero host syncs).
