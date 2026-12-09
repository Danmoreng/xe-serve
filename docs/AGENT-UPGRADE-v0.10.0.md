# Agent & Operator Upgrade Guide — `xe-serve v0.10.0`

> **Kernel Pack Upgrade (`v0.9.0` -> `v0.10.0`):** `v0.10.0` ships a new 0-spill Xe2 kernel pack (`KERNEL_PACK_VERSION="v0.10.0"`, SHA-256 `b94520c26ef425455b89e23312c6fbc671241f606d974a81d50cf4310b03bd9d`, **66 files across 22 modules** — adding `qwen4_kv_int4`, `qwen4_kv_int4_decode128`, and `qwen4_multislot`, `0 B` spill on `bmg_g21` and `bmg_g31` + SPIR-V). `./install.sh --install-bin` automatically fetches or rebuilds the pack.

---

## 1. Upgrade Commands

### Native Linux (Recommended)
```bash
cd /path/to/xe-serve
git pull --ff-only
./install.sh --install-bin          # fetches verified v0.10.0 kernel pack (66 files / 22 modules) & installs binary
xe-serve --version                  # xe-serve 0.10.0
```

### Docker (Official GHCR Image)
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.10.0   # or :latest
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:v0.10.0 \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table /models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-concurrent 2 --kv-quant int8 --max-seq 131072 --host 0.0.0.0 --port 8000
```

---

## 2. What Changed in `v0.10.0`

### A. Qwen4 Xe2 Prefill Overhaul (`1.83×–1.90×` Faster, `11,850.5 tok/s` at `8K`)
- **8192-Token Prefill Chunks & VRAM-Aware Auto-Sizing:** `--prefill-chunk` now supports up to `8192` (auto-upgrading to `4096` when resident VRAM headroom is `>= 3.5 GiB`), backed by a shared phase scratch arena (`PLE` / `HC` / `GDN` / `QSA` / `MoE` aliased into one transient pool).
- **Fused 32-SG W4A8 MoE + 256×256 Dense W8A8/BF16 + QSA XMX v3 + GDN L2 Pipeline (`sub=512`):** Eliminates `~21 GB` of intermediate BF16 MoE DRAM traffic per 8K chunk while maintaining `0 B` register spills across all 22 modules on both `bmg_g21` and `bmg_g31` (`ndiff = 0/64`, `KL = 0.000e+00`).

| Workload (`1× Arc Pro B70`, real code corpus) | `v0.9.0` | **`v0.10.0`** | Gain |
|---|---:|---:|---:|
| `XeBit4.9` `8K` warm prefill (`chunk=8192`) | `6,466 tok/s` | **`11,850.5 tok/s`** | **`+83.3%` (`1.83×`)** |
| `XeBit4.9` `32K` warm prefill | `5,666 tok/s` | **`10,782.7 tok/s`** | **`+90.3%` (`1.90×`)** |
| `XeBit4.9` `128K` INT8-KV prefill | `5,056 tok/s` | **`8,789.3 tok/s`** | **`+73.8%`** |
| `XeBit4.3` `8K` prefill | `6,178 tok/s` | **`9,721.7 tok/s`** | **`+57.4%`** |

### B. DFlash-2 XMX Block Attention, Async `--serve` Pipeline, & Target Decode Speedups
- **DFlash-2 `128-GRF` XMX Block Attention (`q4df_block_attn_xmx_bf16`) + Vectorized `us8`/`uc8` GConv:** Processes all `B <= 8` draft queries per 8-head GQA tile in `32 KiB` double-buffered SLM (`8× dpas.8x8`), eliminating `8×` redundant sliding-window K/V reads (`+9.1%` `8K` CLI decode, `+15.3%` `C=2` short HTTP, `+28.8%` `C=2` 6.4K HTTP, bit-exact `ndiff_vs_M1 = 0/128`).
- **Async `--serve` DFlash-2 Replay Queue & Batched `C=2` Propose:** Replaces per-round `drain_deferred()` with pipelined replay-queue submission + `8×` per-slot commit staging slices (`graph_commit_[8][32][9]`) and monotonic 2-param `Qwen4AdaptiveK`. Also auto-skips unused MTP weights when `--dflash` is active (`-0.46 GiB` VRAM returned to the unified KV pool).
- **Target `M=1..8` W8A16 Nosplit & Zero-Atomic Split-K4 HC:** `qwen4_i8_row_decode_nosplit` (`N >= 4096`), `qwen4_hc_down_w8a16_dec_sk4` + `qwen4_hc_up_w8a16_dec_fast` (`-14.4%` HC @ `M=8`) + fused `sk4_m1` (`-5.5%` HC @ `M=1`), and sparse QSA `sc > m_max` `exp2` skip.

| Speculative & Concurrent Decode (`1× Arc Pro B70`, `XeBit4.9`, `ndiff = 0`) | Speed | Notes |
|---|---:|---|
| CLI `DFlash-2 K=7` (`8K` context) | **`382.2–403.7 tok/s`** | `+9.1%` vs non-XMX, `ndiff_vs_M1 = 0/128` |
| Warm HTTP `C=1` `DFlash-2 K=7` (`code / json / math / 6.4K`) | **`353.9 / 396.8 / 284.8 / 263.2 tok/s`** | 3-short e2e mean `341.7 tok/s`, bit-exact |
| Warm HTTP `C=2` `DFlash-2 K=7` (short agg / `6.4K` agg) | **`438.4 / 205.7 tok/s`** | `+15.3%` short / `+28.8%` `6.4K` vs non-XMX |
| Warm HTTP `C=32` Continuous Batching (`4,096` tok) | ~~`688.3 tok/s`~~ *(retracted)* | `+33.4%` vs pre-B2 (`515.8 tok/s`), `13` multislot kernels. Measured with non-exact `M > 8` kernels and did not meet `ndiff = 0`; superseded in `v0.13.0` by the exact-row decode path (`C=16` `-5.3%`, `C=32` `-12.7%` aggregate, `1× B70`, `XeBit4.9`; see `CHANGELOG.md`). |

### C. Packed INT4 KV Cache (`--kv-quant int4`), `--max-concurrent 32`, & Runtime AVX-512/AVX2 PLE
- **Packed INT4 QSA KV (`--kv-quant int4`):** 2 new 0-spill modules (`qwen4_kv_int4` / `_decode128`) deliver `~3.4×` KV VRAM savings; single-GPU Qwen4 now defaults to unified paged KV with exact VRAM reservation and auto `--kv-quant int8` under MoE offload.
- **Bit-Exact Portable x86-64 Host PLE SIMD (`src/qwen4_ngram.hpp`):** Runtime CPUID dispatch (`AVX-512` / `AVX2` / scalar, identical round-to-nearest-even BF16 math, `0` bit diffs across `16.78M` scale×code pairs) delivers `7.26×` faster row decode (`124.4 → 17.1 ns/row`) and coalesced `gather_multi_positions()` (`8.39×` faster at `M=8`).
- **Small-`M` Multi-Slot Kernels:** `qwen4_hc_down_w8a16_pre_s16` (`9 <= M <= 192`, `2.48×` faster HC-down at `M=18`, `KL = 0`) + small-`N` (`<= 512`) BF16 GEMV slicing for `9 <= M <= 16`.

### D. Community Bugfixes & Native Silicon Receipts
- **PR #61 (`@vogeligor-oss`, fixes #60):** `std::partial_sort` `top_k` sampling cuts full-vocabulary penalty sampling from `~16 ms` → `< 1 ms` per row with identical RNG draws.
- **PR #58 (`@arryndoestech`):** Fixes `d_sx_` activation-scale buffer overflow during MTP prefill (`hc_count * M` rows + fail-closed `launch_linear` guard) that corrupted neighbouring device buffers (e.g., Vision patch-embed bias on Arc Pro B50 with `--vision --mtp-k 2`).
- **Native Community Receipts Added:** Arc Pro B65 (`#55`, `@timnevits`), Arc Pro B60 (`#59`, `@jds1-ai`), and Arc Pro B50 `1207` MTP + Vision (`#58`, `@arryndoestech`).

### E. Rollback / Diagnostic Environment Toggles
- `XE_DFLASH_NO_XMX_ATTN=1` — revert DFlash-2 attention to scalar split kernel
- `XE_NO_I8_FAST_DEC=1` — revert `N >= 4096` W8A16 decode to `qwen4_i8_row_decode`
- `XE_HC_SK8=1` — revert `M=1..8` decode HC to Split-K8 path
- `XE_DFLASH_SERVE_ASYNC=0` — disable async `--serve` DFlash-2 replay pipelining
- `XE_PLE_SCALAR=1` — force scalar `INT8_ROW128` host PLE decoding
- `XE_HC_PRE_S16_MAX_M=0` / `XE_BF16_SMALLN_MAX_M=0` — disable small-`M` HC / BF16 GEMV dispatch

---

## 3. Quick Card Picker (`v0.10.0`)

| If You Own... | Best Default Model | Context Window | Observed / Expected Speed *(Measured On)* | Ready-to-Run Flags (`xe-serve serve ...`) |
|---|---|---|---|---|
| **1× Arc B570** (`10 GB`) | `Gemma-4 12B Dense (XeBit4)` + DFlash *(100% resident, `8.82 GiB` @ `32K`)* or `Qwen4-35B-A3B-XeBit4.3` | `32K` (`64K–128K` Qwen4 w/ `--kv-quant int8\|int4`) | `~60–75 tok/s` derived (32 GB RAM) / `~45–60` (16 GB RAM) *(B70 `--vram-cap 9.2 GiB`, `v0.6.0`; needs native B570 test)* | `--moe-cache-slots auto --kv-quant int8 --max-seq 32768 --no-vision --no-mtp` |
| **1× Arc B580** (`12 GB`) | `Qwen4-35B-A3B-XeBit4.3` *(w/ `1207` MTP)* or `Gemma-4 12B Dense` + DFlash `K=4` | **`32K`** BF16 KV · **`128K`** w/ `--kv-quant int8\|int4` | **Native (`v0.8.0/v0.8.1`, `#43`/`#49`, `@vogeligor-oss`):** Qwen4 `1207` MTP **`98–123 tok/s`** (`0–32K`, `ndiff=0`, beats DFlash-2); Gemma-4 12B **`40.8 -> 73.2 tok/s`** DFlash `K=4` (`96.1` batched) | `--moe-cache-slots auto --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision` *(use `--mtp-k 3` for code)* |
| **1× Arc Pro B50** (`16 GB`, 70W LP) | `Qwen4-35B-A3B-XeBit4.3` *(w/ `1207` MTP)* or `Gemma-4 12B Dense` | **`64K`** BF16 KV (`128K+` w/ `--kv-quant int8\|int4`) | **Native (`v0.6.0`, `#40`, `@VisorDTE`):** `39–44 tok/s` plain (`1.5K–64K`), `4,017 tok/s` eff. prefill · **Native (`v0.9.0+PR #58`, `@arryndoestech`):** **`77.9 tok/s`** `1207` MTP `K=2` + Vision (`51.4` plain, `ndiff=0`) | `--moe-cache-slots auto --moe-host-gb 14 --mtp-k 2 --kv-quant int8 --max-seq 131072` |
| **1× Arc Pro B60** (`24 GB`) | `Qwen4-35B-A3B-XeBit4.3` or `XeBit4.9` *(100% resident)* | **`224K`** (`4.3`) / **`112–128K`** (`4.9`) | **Native (`v0.9.0`, `#59`, `@jds1-ai`):** **`98.9 tok/s`** plain · **`147.7–152.1 tok/s`** median `1207` MTP `K=3` (**`198.5 tok/s`** code) · **`170 tok/s`** DFlash-2 (`v0.4.2`, `#3`) | `--max-concurrent 4 --mtp-k 3 --max-seq 131072` *(or `--dflash --dflash-k 7 --max-concurrent 2`)* |
| **1× Arc Pro B65 / B70** (`32 GB`) | `Qwen4-35B-A3B-XeBit4.9` *(default)* or `XeBit6.1` Ultra | **`384K`** (`4.9`) / **`192–224K`** (`6.1`) | **Native B65 (`v0.9.0`, `#55`, `@timnevits`):** `118.6` serial · `169.5` `C=1` / `192.6` `C=2` / `273.5` `C=4` MTP · **Native B70 (`v0.10.0`):** **`11,850.5 tok/s`** `8K` / **`8,789.3`** `128K` prefill · **`125.1`** serial · **`341.7–403.7`** `C=1` / **`438.4`** `C=2` DFlash-2 · ~~`688.3 tok/s`~~ `C=32` *(`v0.10.0`, non-exact `M > 8` kernels, not `ndiff = 0`; retracted, superseded in `v0.13.0` by exact-row decode at `-12.7%` `C=32`)* | `--dflash --dflash-k 7 --max-concurrent 2 --kv-quant int8 --max-seq 262144` *(or `--max-concurrent 4 --mtp-k 3`, or `--max-concurrent 32` for batch serving)* |
| **2× Arc Pro B50 / B60 / B70** (`--tp 2`) | `XeBit4.9` (`2× B50`) · `XeBit6.1` Ultra (`2× B60/B70`) · `XeBit8.6` Max | **`256K`** (`2× B50`) · **`768K`** (`2× B60`) · **`1M + Vision`** (`2× B70`) | **Native `2× B60` (`v0.4.2`, `#3`):** `126–142` / `211–220 tok/s` · **`2× B70` (`v0.8.1`):** `143` serial · **`256.0`** `1207` MTP `K=3` · **`222–315 tok/s`** DFlash-2 | `--tp 2 --max-concurrent 4 --mtp-k 3 --max-seq 1048576` *(or `--tp 2 --dflash --dflash-k 7`)* |
| **16 GB Host RAM PC** (any 10–16 GB Arc) | `Qwen4-35B-A3B-XeBit4.3` + `LM4` (`9.54 GiB`) NVMe PLE | `32K` (`64K–128K` w/ `--kv-quant int8\|int4`) | Zero-bounce 3-tier `VRAM -> RAM -> O_DIRECT NVMe` (`ndiff = 0`, verified `v0.10.0`) | Add `--moe-host-gb 4 --ngram-table .../ngram_lm4_row128.bin` |
