# DeepSeek-V4.1-Flash (`763B 1214` & `748B 1017`) focused playbook

> **Jump:** §1 Architecture & `1214`/`1017` Engram rule · §2 Checkpoints & launch recipes · §3 Shipped Xe2 levers & receipts · §4 Dead ends & verification

Read `large-moe-shared.md` first for the 7 shared `> VRAM` MoE pillars.

## 1. Architecture invariants & `1214` vs `1017` Engram rule

- **CED / YOCO cadence:** layers `0..19` are encoder/compressor layers; layers `20..39` are decoder sparse-attention layers reading shared compressed KV from `[2, 8, 14, 20]` plus a `128`-token sliding window.
- **`mHC×4` + `384E top-6` MoE:** 4-stream Sinkhorn-20 hyper-connections (`G=32` Split-D `dsv41_hc_mix_split_p1/p2`), `384` routed experts (`top-6` + `1` shared, `sqrtsoftplus`/`noaux_tc`).
- **External Engram (`~189 GiB` FP8, `model-00047/00048-of-00048.safetensors`):** **NEVER mix `1214` and `1017`** checkpoints, tokenizers, or Engram shards (fail-closed hash/row/dtype checks; generate missing `engram_meta.safetensors` once via `tools/dsv41_engram_meta.py`). Keep Engram on NVMe (`O_DIRECT` / `io_uring`), never in host RAM.
- **DSpark (`mtp.*` + confidence head):** `--dspark 5` is optimal on offloaded `64 GB` RAM hosts (**never `--dspark 10`** on `64 GB` RAM); omit `--dspark` if `mtp.*` is absent.

## 2. EXL3 (`mul1`) checkpoint picker & launch recipes

Inspect before download: `python3 tools/xe_check_hf_quant.py <repo> --vram-gb 32 --gpus 2 --ram-gb 64`.

| Checkpoint (`mul1` only; `mcg` rejected) | Decoder GiB (+ `189 GiB` Engram) | `mtp.*` | Best fit |
|---|---:|---|---|
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000` | `171.4 GiB` (`2.5 bpw`) | **`3 bpw` incl.** | Default sweet spot for `1×/2×/4× 32 GB` + `64–128 GB` RAM (`~365 GiB` disk). |
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | `199 GiB` (`2.9 bpw`) | Included | Max quality for `128+ GB` RAM or `2×–4× 32 GB`. |
| `joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw` | `150 GiB` (`2.25 bpw`) | **Absent** | Small `1214` (`~340 GiB` disk); omit `--dspark`. |
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` | `108.5 GiB` (`1.55 bpw`, mixed `1.0–2.5` experts + `5–6` spine) | **`1.5 bpw` incl.** | Smallest `1214` (`~298 GiB` disk); uses `1.0`/`1.5 bpw` EXL3 kernels. |
| `turboderp/DeepSeek-V4.1-Flash-1017-exl3` (`2.25bpw`) | `~145 GiB` | Included | Fast `1017` option with matching `1017` Engram. |

Safe host budget: `--moe-host-gb <= Total_RAM - 24` (`36–40` desktop / **`42` headless** on `64 GB`; **`96`** on `128 GB`; never `> 44` on `64 GB`):

```bash
# 2x 32 GB GPUs (or heterogeneous 3+ GPUs via --pp auto --devices all), 64 GB headless RAM, Gen4 NVMe
xe-serve serve --model <dsv41-dir> --engram-dir <engram-dir> \
  --pp auto --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 \
  --yoco-prefill-keep auto --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 \
  --compact-threshold 0.85 --port 8000
```
*(For `1× 32 GB`: drop `--pp auto --devices all`, use `--moe-host-gb 36 --max-seq 65536`. For pure Expert Parallelism on `2×`: replace `--pp auto --devices all` with `--ep 2`.)*

## 3. Shipped Xe2 levers & verified `2× Arc Pro B70` receipts (`T=1.0, P=0.95`, `ndiff = 0`)

- **Non-blocking `io_uring` `PRE_COLD` (`XE_DSV41_PRE_COLD=1` default) + probation ring + `--moe-hot-profile` (`v0.16.0`):** submits cold NVMe reads at `t=0` before VRAM+RAM GPU waves and streams arrival-order `BCS -> repack -> CCS`: **`33.06 tok/s`** warm `--pp 2` code decode (`93.0%` VRAM / `99.22%` VRAM+RAM hits, **`0.58 s` warm TTFT**), `40K` prefill **`1,182.9 tok/s`**.
- **Default-ON `LineagePrefixCache` (`~5.5 MiB`/checkpoint, `v0.16.1`):** `34,266`-tok Turn 1 (`25.36 s`) → `<think>`-stripped Turn 2 (`34,265/34,289` cached = `99.93%`) in **`1.65 s` TTFT (`15.4×` faster)** (`70 → 1` batched restore `sync()`).
- **`128-GRF` decode (`53/58` kernels), `v0.19.0` 32-WG radix top-K (`1× B70` `49.2K` prompt DSpark `K=5`: `7.82 → 8.58 tok/s` `+9.7%`, prompt wait `85.2 → 78.4 s`, `+0.00 GiB` VRAM, `ndiff = 0`), `v0.19.0` blocked BF16 XMX linear (`dsv41_bf16_linear_xmx_blk`, `#382`, bit-identical `ndiff = 0`, lifts tall-N BF16 shapes to `88–95%` MBU across `M=1..512`), `dsv41_fp8_xmx_gemm` (`18.55 TF`, `M >= 4` via `XE_DSV41_FP8_XMX_MIN_M`), MXFP4 pair-unpack (`#200`), heterogeneous `--pp auto` (`v0.17.0`), Split-KV sparse attention (`4.4–4.7×` @ `M=1`), coalesced `128-QD` Engram I/O (`6,260 -> 123 ms`, `50.8×`), `--yoco-prefill-keep auto` (`+73.5%` @ `45.4K`), `XE_EMBED_HOST=1` (`+118` Stage-0 slots), and `--ep 2` (`1,314.5 tok/s` warm `40K` prefill, `24.98 tok/s` warm / `15.92 tok/s` @ `40K` decode).**

## 4. Dead ends & verification

- **Multi-GPU & graph audit (Thread 5):** DeepSeek-V4.1 supports `--pp N|auto` (direct P2P `M>=1` stage hand-off) and pure `--ep 2`; it does **not** support `--tp`, `--moe-cache-slots`, `--loop`, `--dflash`, `--max-concurrent` with PP/EP/`--dspark > 0`, and `Qwen4EPGroup`/`--ep 2` is exact 2-rank (`e % 2 == ep_rank`) — `--tp 4` must not be assumed for EP. `[TS-MBU]` covers layer linears, routed EXL3 MoE, and `lm_head` (`rt_->ts_project` + `head_begin`/`lm_head` pushback); the graph replay path opens lists with `l0_.barrier()` only where deferral/overlap requires it. Keep `--pp auto` host-bounce hops and `--ep 2` P2P barrier widening (`0x3FFFFFFF`) intact when touching collectives.
- **Dead ends:** `--dspark 10` on `64 GB` RAM (`0x70000001` @ `40K`); `DEC_PROMOTE=4` + `XE_DSPARK_PIN_VRAM=1` (`+247` NVMe misses; keep `DEC_PROMOTE=2`); `XE_DSV41_DEC_LOOKAHEAD=1` (`6.8%` hit rate); explicit Split-KV prefetch (`-10%`); blocking free-slot host population (`take_free_unpinned()`); short `--ep 2` P2P spin cap without `host_barrier`.
- **Whole DSML tool calling:** rendered via `encode_spans_joined` (preserving `string="true"` as string, `tests/test_dsv41_tokenizer.py`, `test_dsv41_tools_cpu.cpp`) across Chat, Messages, and Responses. Verify changes with `test_dsv41_pp_plan` and **`xe-serve-contracts §8`**.
