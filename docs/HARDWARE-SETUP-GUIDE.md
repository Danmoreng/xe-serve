# Hardware Setup & Expectations Guide (`xe-serve v0.7.0`)

Quick-start routes, exact launch commands, and honest performance expectations for every Intel Arc Battlemage (`bmg_g21` / `bmg_g31`) card tier and host RAM budget.

> **Measurement & Claim Boundary:**
> - **`[measured B70]`**: Measured directly on `1× Intel Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable VRAM, `608 GB/s` HBM/GDDR, PCIe 4.0 x8).
> - **`[measured capped-B70]`**: Measured on B70 using `--vram-cap` to enforce `15.0 / 11.2 / 9.2 GiB` VRAM budgets (validates VRAM residency, MoE slot count `K`, LRU hit rate, PCIe/NVMe transfer overhead, and `ndiff = 0` parity).
> - **`[derived bmg_g21]`**: Bandwidth-scaled estimate for native `Arc B570` (`380 GB/s`), `Arc B580` (`456 GB/s`), `Arc Pro B50` (`224 GB/s`), and `Arc Pro B60` (`456 GB/s`) until measured on native `bmg_g21` hardware. All **19/19** AOT kernel modules compile with **0 B register spill** for both `bmg_g21` and `bmg_g31`.

---

## 1. Prerequisites & Upgrading from `v0.5.0`

1. **Driver & permissions:** Linux `xe` DRM + Intel Level Zero runtime; user in `render` and `video` groups (`/dev/dri/renderD128` readable).
2. **Kernel ABI rebuild required (CRITICAL when upgrading from `v0.5.0`):**
   `v0.7.0` changes kernel ABIs (including `qwen4_moe_reduce_add_shared_bf16`) and adds 5 `--kv-quant int8` kernels plus Wave-5 fast MoE decode kernels. Old `v0.5.0` kernel packs are **ABI-incompatible** and `install.sh` now fails closed rather than mixing them. Build kernels locally with `intel-ocloc` (or install the matching `v0.7.0` kernel pack once published):
   ```bash
   bash kernels/build_all.sh
   cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
   ./build/xe-serve --version   # xe-serve 0.6.0
   ```
3. **Bit-exact serving note:** Default `--serve` enables the prefix cache (known pre-existing PR #20 divergence on exact-repeat checkpoints and `<64`-token restores). Pass `--no-prefix-cache` whenever strict bit-exact output vs serial is required.

---

## 2. Card-by-Card Setup Matrix (`v0.7.0`)

### A. `1× Intel Arc B570` (`10 GB` VRAM, `bmg_g21`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` (lossless MoE quality via 3-tier streaming), `Gemma-4-26B-A4B`, `Qwen3.8-27B-XeBit3`.
- **Recommended host RAM:** `32 GB` (holds full host mirror in RAM → zero NVMe decode reads) or `16 GB` RAM + fast NVMe (`--moe-host-gb auto` uses zero-bounce `zexDriverImportExternalPointer` + `O_DIRECT`).
- **Copy-paste launch (`Qwen4-35B-A3B-XeBit4.3`, `32K` context):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --moe-cache-slots auto --max-seq 32768 --no-vision --no-mtp --serve
  ```
  - For **`64K–128K` context**, add `--kv-quant int8` (halves full-attention KV cache and frees MoE slots).
  - For **`Gemma-4-26B-A4B`**:
    ```bash
    ./build/xe-serve --model /path/to/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ       --moe-cache-slots auto --max-seq 32768 --serve
    ```
- **What to expect:**
  - `Qwen4-35B-A3B-XeBit4.3`: **`101.4 tok/s`** `[measured capped-B70 @ 9.2 GiB, K=93, 97.0% hit, ndiff=0]`; **`~60–75 tok/s`** `[derived bmg_g21, 32 GB RAM]` or **`~45–60 tok/s`** `[derived bmg_g21, 16 GB RAM + fast NVMe]`.
  - `Gemma-4-26B-A4B`: **`80.0 tok/s`** `[measured capped-B70 @ 9.2 GiB, K=62, 96.4% hit, ndiff=0]`; **`~50–60 tok/s`** `[derived bmg_g21]`.

### B. `1× Intel Arc B580` (`12 GB` VRAM, `bmg_g21`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` **+ DFlash-2 speculative drafter**, `Gemma-4-26B-A4B`, `Looped-Qwen4-35B-A3B`.
- **Copy-paste launch (`Qwen4-35B-A3B-XeBit4.3` + DFlash-2):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --dflash /path/to/Qwen4-35B-A3B-Dflash2 --dflash-k 7     --moe-cache-slots auto --max-seq 32768 --no-vision --no-mtp --serve
  ```
- **Copy-paste launch (`128K` long context with `--kv-quant int8`):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --moe-cache-slots auto --kv-quant int8 --max-seq 131072 --no-vision --no-mtp --serve
  ```
- **What to expect:**
  - Plain decode (`32K`): **`101.1 tok/s`** `[measured capped-B70 @ 11.2 GiB, K=128, 97.3% hit]` → **`~75–85 tok/s`** `[derived bmg_g21]`.
  - With DFlash-2 (`32K`): **`174.6 tok/s`** (`3.85 tok/step`) `[measured capped-B70 @ 11.2 GiB, K=104]` → **`~125–145 tok/s`** `[derived bmg_g21]`.
  - `128K` with `--kv-quant int8`: **`97.7 tok/s`** (`+920` extra MoE slots vs BF16 KV, `ndiff=0`) `[measured capped-B70 @ 11.2 GiB]`.
  - `8K` prefill (prefix cache off, T3 layer-major automatic): **`3,538 tok/s`** (`1.91×` vs chunk-major, `-65.5%` H2D) `[measured capped-B70]`.

### C. `1× Intel Arc Pro B50` (`16 GB` VRAM, `bmg_g21`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` (`64K` BF16 KV or `128K+` with `--kv-quant int8`, + DFlash-2), `Gemma-4-26B-A4B` (nearly resident).
- **Copy-paste launch:**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --moe-cache-slots auto --max-seq 65536 --no-vision --no-mtp --serve
  ```
- **What to expect:**
  - `Qwen4-35B-A3B-XeBit4.3`: **`104.5 tok/s`** (`K=187`, `97.8%` hit, `ndiff=0`) `[measured capped-B70 @ 15.0 GiB]`. Note: Pro B50 has narrower memory bandwidth (`224 GB/s`) than B580 (`456 GB/s`) / B70 (`608 GB/s`), so native decode is bandwidth-proportional (`~40–50 tok/s` plain, `~65–85 tok/s` with DFlash-2 `[derived bmg_g21]`) while holding far larger context and higher VRAM hit rates.

### D. `1× Intel Arc Pro B60` (`24 GB` VRAM, `bmg_g21`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` and `Gemma-4-26B-A4B` fit **100% VRAM-resident** (no `--moe-cache-slots` needed!).
- **Copy-paste launch:**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --dflash /path/to/Qwen4-35B-A3B-Dflash2 --dflash-k 7 --max-seq 65536 --serve
  ```
- **What to expect:** Full VRAM residency (`0` PCIe misses); `~85–95 tok/s` plain / `~140–160 tok/s` DFlash-2 `[derived bmg_g21 @ 456 GB/s]`.

### E. `1× Intel Arc Pro B70` (`32 GB` VRAM, `bmg_g31`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.9` or `XeBit4.3` (100% resident) + DFlash-2, `Looped-Qwen4-35B-A3B` (`--max-concurrent 4`), `Gemma-4-26B-A4B`.
- **Copy-paste launch (`XeBit4.9` + DFlash-K7):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.9     --dflash /path/to/Qwen4-35B-A3B-Dflash2 --dflash-k 7 --max-seq 65536 --serve
  ```
- **Copy-paste launch (`Looped-Qwen4`, `C=4` concurrent serving):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --loop /path/to/Looped-Qwen4-35B-A3B --loop-depth 2 --max-concurrent 4 --serve
  ```
- **What to expect (`[measured B70]`):**
  - `XeBit4.9`: **`117.4 tok/s`** serial / **`182.9 tok/s`** DFlash-K7 (`ndiff=0`).
  - `XeBit4.3`: **`118.7 tok/s`** greedy / **`119.6 tok/s`** sampled.
  - `Looped-Qwen4`: **`126.6 tok/s`** (`T=2, C=4`, `1.89×` vs `C=1`) · **`104.0 tok/s`** (`T=3, C=4`, `1.98×` vs `C=1`).

### F. `16 GB Host RAM` PCs (Any 10–16 GB Arc Card + NVMe)
- When `MemAvailable` cannot hold the full routed-expert set, `xe-serve` automatically activates **3-tier `VRAM → RAM → NVMe`** with zero-bounce `zexDriverImportExternalPointer` + `O_DIRECT` (verify `[MoE-Tier] ... io=direct` in startup log).
- Force or tune RAM cap explicitly with `--moe-host-gb <GiB>` (e.g. `--moe-host-gb 4` leaves ~12 GB for OS + browser):
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --moe-cache-slots auto --moe-host-gb 4 --max-seq 32768 --no-vision --no-mtp --serve
  ```
- **What to expect (`[measured capped-B70 @ 9.2 GiB + 4 GiB RAM + NVMe]`):** **`66.6 tok/s`** (`code64`) to **`93.1 tok/s`** (`p2k`, `98.7%` hit), **`1,055 tok/s`** 8K prefill (`2.02×` vs chunk-major). Ensure the model directory lives on a fast local NVMe (not a slow HDD/network mount).

---

### G. Running `Qwen3.8-Flash-Next (180B, XeBit3)` Across Every Card Tier

Checkpoint: [`SergiioB/Qwen3.8-Flash-Next-XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-Flash-Next-XeBit3) (`77.03 GiB` total: `53.2 GiB` GPU decoder + `23.8 GiB` NVMe PLE). Always pass `--no-vision` in `v0.7.0`.

- **`2× Intel Arc Pro B70` (`64 GB` VRAM, 100% resident up to full `256K`):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen3.8-Flash-Next-XeBit3 \
    --pp auto --devices all --max-seq 262144 --no-vision --serve
  ```
  `[measured B70]`: **`70.89 tok/s`** (`0K`) -> **`61.96`** (`2K`) -> **`60.80`** (`8K`) -> **`60.11`** (`32K`) -> **`57.42`** (`64K`) -> **`53.87`** (`128K`) -> **`44.00 tok/s`** (`256K MAX` BF16 KV, `28.45 / 28.98 GiB`); prefill **`1,476–2,286 tok/s`** (`1,831.6 tok/s` at `256K`). With `--kv-quant int8` at `256K`: `42.97 tok/s`, `26.97 / 27.51 GiB`, **`ndiff = 0 / 64`** vs BF16.
- **`1× Intel Arc Pro B70` (`32 GB` VRAM, 3-tier `VRAM -> RAM -> NVMe`):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen3.8-Flash-Next-XeBit3 \
    --moe-cache-slots auto --moe-host-gb 28 --max-seq 32768 --no-vision --serve
  ```
  `[measured B70]`: **`30.15 tok/s`** (`2K`, `98.1%` hit), **`15.85 tok/s`** (`8K`, `89.3%` hit), **`14.40 tok/s`** (`0K`, `93.3%` hit), all **`ndiff = 0`** vs `2× B70`. Also fits full `max_seq = 262144` (`14.57 tok/s` at `8K` BF16 KV `ndiff = 0`, or `8.79 tok/s` at `32K` INT8 KV).
- **`1× Arc B570 (10 GB) / B580 (12 GB) / Pro B50 (16 GB)` + `16 GB RAM` PC:**
  ```bash
  ./build/xe-serve --model /path/to/Qwen3.8-Flash-Next-XeBit3 \
    --moe-cache-slots auto --moe-host-gb 4 --max-seq 4096 --no-vision --serve
  ```
  `[fit-verified]` via B70 `--vram-cap` (`9.2 / 11.2 / 15.0 GiB` + `4 GiB` RAM): `63.0–86.0%` GPU cache hit, **`ndiff = 0 / 64`** vs `2× B70` resident. Native `bmg_g21` tok/s: **Needs native test** (please submit via the form below!).

---

## 3. Agent Quick-Reference Flags (`v0.7.0`)

| Goal | Exact Flags | Notes |
|---|---|---|
| Zero-config multi-GPU topology | `--pp auto --devices all` | Picks minimum resident cards or auto-enables 3-tier offload |
| Explicit pipeline parallelism | `--pp <N> [--pp-split i,j,...]` | P2P hop (`~9.5 us` `M=1`) with pinned-host fallback |
| Keep short requests snappy during long prefill | `--decode-steps-per-prefill <N>` | Interleaves decode steps during prefill in `--serve` (PR #32) |
| Low-VRAM auto MoE cache (`10–16 GB` cards) | `--moe-cache-slots auto` | Global cross-layer LRU default; bit-exact (`ndiff=0`) |
| Cap host RAM usage (16 GB PCs) | `--moe-host-gb <GiB\|auto>` | Enables Tier-3 NVMe offload (`O_DIRECT` when 4 KiB-aligned) |
| Long context (`64K–256K`) VRAM savings | `--kv-quant int8` | `~2×` KV compression on Qwen4 / Flash-Next full-attention layers |
| Run `Qwen3.8-Flash-Next (180B)` | `--no-vision` | Required in `v0.7.0` (`out_hidden_size=2560` vision fails closed) |
| Speculative decode boost (Qwen4-35B) | `--dflash <dir> --dflash-k 7` | `XE_DFLASH_DEFER_CTX=1` is default (`-14.6%` `p8` TTFT) |
| Looped-Qwen4 concurrent serving | `--loop [dir] --loop-depth 2\|3 --max-concurrent 4` | Rejects `--tp > 1` fail-closed |
| Opt-in RRIP-FP cache policy | `--moe-cache-policy rrip` | `-8%` trace misses on synthetic replay; `global` remains default |
| Disable Wave-5 fast MoE decode (control) | `XE_NO_MOE_DEC_FAST=1` | Reverts greedy decode output to pre-Wave-5 path |

---

## 4. Submit Your Native Hardware Results (B570 / B580 / Pro B50 / Pro B60 / B65)

Because we currently only own Arc Pro B70s, all `10-16 GB` and `B60` entries above are either `--vram-cap` fit verifications or bandwidth-scaled estimates until measured natively.

If you run `xe-serve v0.7.0` on a real **Arc B570, B580, Pro B50, Pro B60, Pro B65**, multi-GPU setup, or **16 GB RAM PC**, please share your measured prefill and decode speeds across multiple context lengths (for example `0K`, `2K`, `8K`, `32K`) plus the `[MoE-Cache]` / `[MoE-Tier]` startup lines:

- **Submit via Issue Form:** https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml
- **Or open a PR** updating this guide using the repository PR template (`.github/pull_request_template.md`).

All verified submissions are credited by GitHub handle.
