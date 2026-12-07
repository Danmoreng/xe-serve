# Hardware Setup & Expectations Guide (`xe-serve v0.8.1`)

Quick-start routes, exact launch commands, and honest performance expectations for every Intel Arc Battlemage (`bmg_g21` / `bmg_g31`) card tier and host RAM budget.

> **Measurement & Claim Boundary:**
> - **`[measured B70]`**: Measured directly on `1× Intel Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable VRAM, `608 GB/s` HBM/GDDR, PCIe 4.0 x8).
> - **`[measured capped-B70]`**: Measured on B70 using `--vram-cap` to enforce `15.0 / 11.2 / 9.2 GiB` VRAM budgets (validates VRAM residency, MoE slot count `K`, LRU hit rate, PCIe/NVMe transfer overhead, and `ndiff = 0` parity).
> - **`[measured native B50]`**: Measured by the community on a real `1× Intel Arc Pro B50` (`bmg_g21`, PCI `8086:e212`) — `@VisorDTE`, Issue #40, `v0.6.0`. See Section C.
> - **`[measured native B580]`**: Measured by the community on a real `1× Intel Arc B580` (`bmg_g21`, `12 GB`) — `@vogeligor-oss`, Issues `#43` (`v0.6.0`) and `#49` (`v0.8.0` / `v0.8.1`). See Section B.
> - **`[measured native B65]`**: Measured by the community on a real `1× Intel Arc Pro B65` (`bmg_g31`, `0xe222`) — `@timnevits`, Issue #36, `v0.6.0`. See Section D2.
> - **`[derived bmg_g21]`**: Bandwidth-scaled estimate for native `Arc B570` (`380 GB/s`), `Arc B580` (`456 GB/s`), `Arc Pro B50` (`224 GB/s`), and `Arc Pro B60` (`456 GB/s`). A native receipt replaces the estimate for the model and shape it covers. All **19/19** AOT kernel modules compile with **0 B register spill** for both `bmg_g21` and `bmg_g31`.

---

## 1. Prerequisites & Upgrading

1. **Driver & permissions:** Linux `xe` DRM + Intel Level Zero runtime; user in `render` and `video` groups (`/dev/dri/renderD128` readable).
2. **Kernel pack compatibility:**
   - **From `v0.8.0` -> `v0.8.1`:** **Zero kernel changes.** `v0.8.1` reuses the `v0.8.0` kernel pack (`KERNEL_PACK_VERSION="v0.8.0"`); only the C++ binary rebuilds.
   - **From `v0.7.1` -> `v0.8.0+`:** **New kernel pack.** `kernels/xe2_ops.cl` adds `gemma4_dense_post_ffn_bf16` (`35 -> 36` kernels, `0 B` spill on `bmg_g21` and `bmg_g31`; still `19` modules and `57` files).
   - **From `v0.6.0` or earlier:** Kernel packs are **ABI-incompatible** (`install.sh` fails closed rather than mixing them).
   - Refresh via `./install.sh --install-bin` or rebuild locally with `intel-ocloc`:
     ```bash
     bash kernels/build_all.sh
     cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
     ./build/xe-serve --version   # xe-serve 0.8.1
     ```
3. **Bit-exact serving note:** Default `--serve` enables the Tier-2 hybrid prefix cache (aligned to natural 64-row GDN boundaries since PR #30, with async GPU D2D+BCS capture in `v0.7.1`). Pass `--no-prefix-cache` if you need to disable caching altogether.
4. **Keep the display off the inference GPU (Issue #29):** A desktop compositor (or browser) rendering on the same Arc card throttles decode. Reported symptom on `1× Arc Pro B70` (`Qwen4-35B-A3B-XeBit4.9`): GPU utilization stuck at `43–55%` and serial decode at about half speed. Fix: move all monitors to the iGPU (or run the card headless). Community result on `v0.7.1`: serial decode **`75.5 tok/s`** with the desktop on the card → **`107.8 tok/s`** after moving the display off it. One CPU core at `100%` during decode is normal (`L0Runtime::sync()` busy-waits on `zeCommandListHostSynchronize` for low-latency completion).

---

## 2. Card-by-Card Setup Matrix (`v0.8.0`)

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

### B. `1× Intel Arc B580` (`12 GB` VRAM, `bmg_g21`) — Native Community Verified (`@vogeligor-oss`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` (add the DFlash-2 drafter when outputs are predictable), `Gemma-4-26B-A4B`, `Looped-Qwen4-35B-A3B`.
- **Copy-paste launch (`Qwen4-35B-A3B-XeBit4.3`, `32K`, plain):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --moe-cache-slots auto --max-seq 32768 --no-vision --no-mtp --serve
  ```
- **Copy-paste launch (DFlash-2, for code edits and other predictable output):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --dflash /path/to/Qwen4-35B-A3B-Dflash2 --dflash-k 7     --moe-cache-slots auto --max-seq 32768 --no-vision --no-mtp --serve
  ```
- **Copy-paste launch (`128K` long context with `--kv-quant int8`):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --moe-cache-slots auto --kv-quant int8 --max-seq 131072 --no-vision --no-mtp --serve
  ```

#### First native B580 receipt `[measured native B580]` (`@vogeligor-oss`, Issue #43)

**Shape:** `1× Arc B580 12 GB` (PCIe 4.0 x8), `32 GB` RAM + NVMe, `xe-serve v0.6.0`, Ubuntu 26.04.1 (Linux 7.0.0-44), Level Zero loader `1.28.2`. `Qwen4-35B-A3B-XeBit4.3` with `ngram_int8_row128.bin`, `--moe-cache-slots auto --no-vision --no-mtp`. One-shot CLI (prefix cache off), real-text prompts, greedy, `128` new tokens, single run (`n=1`), desktop running on the same card. DFlash-2 ran with fixed `K=7` (`XE_DFLASH_ADAPTIVE_K=0`); the default adaptive `K` was not measured.

**Plain, `--max-seq 32768`** (`K=130`, `6.92 GiB` of experts in VRAM):

| Prompt tokens | Prefill tok/s | Decode tok/s | Decode cache hit |
|---|---:|---:|---:|
| `24` | `73` | **`69.8`** | `92.7%` |
| `2,349` | `1,052` | **`72.2`** | `96.3%` |
| `9,005` | `1,505` | **`68.0`** | `93.6%` |
| `30,874` | `1,689` | **`68.8`** | `95.4%` |

**DFlash-2 `K=7`, `--max-seq 32768`** (`K=107`, `5.68 GiB` of experts in VRAM; output tokens identical to plain at every length, `ndiff = 0`):

| Prompt tokens | Prefill tok/s | Decode tok/s | vs plain decode | Acceptance | Tokens per step |
|---|---:|---:|---:|---:|---:|
| `24` | — | **`97.5`** | `+40%` | `45.5%` | `4.10` |
| `2,349` | `855` | **`66.9`** | `-7%` | `21.0%` | `2.40` |
| `9,005` | `1,099` | **`94.2`** | `+39%` | `48.3%` | `4.38` |
| `30,874` | `1,147` | **`62.2`** | `-10%` | `17.9%` | `2.23` |

The drafter takes about `1.2 GiB` of VRAM from the expert cache (`K` `130` → `107`), so prefill is `19–32%` slower. Use it when the output is predictable. At about `18–21%` acceptance it decodes slower than plain.

**`--kv-quant int8`, `--max-seq 131072`** (`K=117`, `6.20 GiB` of experts in VRAM):

| Prompt tokens | Prefill tok/s | Decode tok/s | Decode cache hit |
|---|---:|---:|---:|
| `24` | — | **`69.4`** | `92.4%` |
| `30,874` | `1,591` | **`67.1`** | `94.7%` |
| `67,786` | `1,602` | **`57.7`** | `89.7%` |
| `118,704` | `1,548` | **`59.2`** | `94.1%` |

**Host layout chosen automatically at `32 GB` RAM:** PLE table streamed from NVMe (`residency=nvme, o_direct=yes`), routed experts fully mirrored in pinned host RAM (`13.55 GiB`, no Tier-3 reads). Model load `3.7 s` with a warm page cache.

> **Do not benchmark MoE offload with `--bench-depth` (found by `@vogeligor-oss`).** It repeats the short prompt, and the model keeps repeating it, so the same experts stay hot. On this B580 that reported `3,115–3,207 tok/s` prefill (`8K–32K`), `79–84 tok/s` decode at `99.9–100%` hit, and `189–273 tok/s` DFlash-2 at `71–87%` acceptance. Real text gave about half the prefill rate (decode hit `92.7–96.3%`, prefill hit `28–52%`). Use real-text prompts via `--prompt-file`.
>
> The desktop was rendering on the same card during these runs. That can lower decode speed (see Section 1, item 4); the size of the effect on a B580 was not measured.

#### Native B580 `1207` MTP & `Gemma-4-12B-it-XeBit4 + DFlash` receipts `[measured native B580]` (`@vogeligor-oss`, Issue #49)

**1. `Qwen4-35B-A3B-XeBit4.3` + `1207` MTP (`xe-serve v0.8.1`, `--moe-cache-slots auto --max-seq 32768 --no-vision`, greedy 256 tok, desktop on card, `n=1`):**
All five variants produced identical tokens at every length (`ndiff = 0`). Decode `tok/s` (acceptance in parentheses):

| Prompt | Plain (`K=130`) | DFlash-2 `K=7` (`K=107`) | Old MTP `K=3` (`K=119`) | **`1207` MTP `K=2`** (`K=119`) | **`1207` MTP `K=3`** (`K=119`) |
|---|---:|---:|---:|---:|---:|
| Code (`47` tok) | `74.3` | **`131.8`** (`65%`) | `99.0` (`52%`) | `109.7` (`70%`) | `113.2` (`63%`) |
| Prose (`45` tok) | `78.7` | `92.2` (`24%`) | `98.8` (`35%`) | **`113.4`** (`55%`) | `112.0` (`43%`) |
| `2K` real text | `74.4` | `77.0` (`25%`) | `90.6` (`37%`) | **`99.3`** (`52%`) | **`99.3`** (`42%`) |
| `8K` real text | `70.2` | `100.6` (`46%`) | `100.5` (`54%`) | `113.3` (`83%`) | **`123.4`** (`77%`) |
| `32K` real text | `71.5` | `69.8` (`21%`) | `84.6` (`37%`) | `97.3` (`56%`) | **`98.4`** (`46%`) |

*(Note: in `v0.9.0`, layer-major prefill now runs with `--mtp-k > 0` under `--moe-cache-slots`, closing the `v0.8.1` MTP prefill chunk overhead observed in `#49` — verified `360 → 200` chunks, `-31.4%` H2D, `+27.8%` prefill speed with `ndiff = 0`.)*

**2. `Gemma-4-12B-it-XeBit4` + DFlash (`xe-serve v0.8.0`, `--max-seq 32768 --kv-dtype bf16-shared`, `7.96 + 0.86 = 8.82 GiB` VRAM 100% resident, greedy 256 tok, desktop on card, `n=1`):**

| Prompt length | Serial prefill | Serial decode | DFlash `K=4` (`ndiff = 0`) | DFlash `K=4` `XE_G4DF_BATCH_VERIFY=1` *(non-bit-exact)* |
|---|---:|---:|---:|---:|
| `0K` (`37` tok) | `954 tok/s` | `40.8 tok/s` | **`73.2 tok/s`** (`57.8%`, `3.27 tok/step`) | **`96.1 tok/s`** (`58.9%`) |
| `2K` (`2,351`) | `1,290 tok/s` | `38.7 tok/s` | **`47.4 tok/s`** (`33.9%`, `2.34 tok/step`) | **`62.7 tok/s`** (`36.3%`) |
| `8K` (`9,010`) | `862 tok/s` | `38.0 tok/s` | **`40.5 tok/s`** (`29.3%`, `2.16 tok/step`) | **`48.7 tok/s`** (`27.7%`) |
| `32K` (`30,876`) | `423 tok/s` | `33.3 tok/s` | `28.3 tok/s` (`26.6%`, `2.06 tok/step`) | `33.2 tok/s` (`26.8%`) |

`K=4` beats `K=7` at every length on native B580; at `32K`, serial decode (`33.3 tok/s`) edges out default `m_invariant` DFlash `K=4` (`28.3 tok/s`) because verify step latency grows to `59 ms`.

#### Capped-B70 reference (not native B580 speeds)

These ran on a B70 limited to `11.2 GiB` and are faster than the native card. This guide does not record their prompt text, so do not compare them with the native tables above.

- Plain decode (`32K`): `101.1 tok/s` `[measured capped-B70 @ 11.2 GiB, K=128, 97.3% hit]`.
- DFlash-2 (`32K`): `174.6 tok/s` (`3.85 tok/step`) `[measured capped-B70 @ 11.2 GiB, K=104]`.
- `128K` with `--kv-quant int8`: `97.7 tok/s` (`+920` extra MoE slots vs BF16 KV, `ndiff=0`) `[measured capped-B70 @ 11.2 GiB]`.
- `8K` prefill (prefix cache off, T3 layer-major automatic): `3,538 tok/s` (`1.91×` vs chunk-major, `-65.5%` H2D) `[measured capped-B70]`.

### C. `1× Intel Arc Pro B50` (`16 GB` VRAM, `bmg_g21`) — Native Community Verified (`@VisorDTE`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` (`64K` BF16 KV or `128K+` with `--kv-quant int8`, + DFlash-2), `Gemma-4-26B-A4B` (nearly resident).
- **Copy-paste launch:**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --moe-cache-slots auto --max-seq 65536 --no-vision --no-mtp --serve
  ```
- **What to expect:**
  - `Qwen4-35B-A3B-XeBit4.3`: **`104.5 tok/s`** (`K=187`, `97.8%` hit, `ndiff=0`) `[measured capped-B70 @ 15.0 GiB]`. Note: Pro B50 has narrower memory bandwidth (`224 GB/s`) than B580 (`456 GB/s`) / B70 (`608 GB/s`), so native decode is bandwidth-proportional (`~40–50 tok/s` plain, `~65–85 tok/s` with DFlash-2 `[derived bmg_g21]`; DFlash-2 not yet tested natively on B50) while holding far larger context and higher VRAM hit rates.
  - **First native B50 receipt `[measured native B50]`** (`@VisorDTE`, Issue #40, `v0.6.0`). Measured launch (`64K` BF16 KV, `LM4` PLE table streamed from NVMe; `--host/--port` bindings omitted):
    ```bash
    ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin     --moe-cache-slots auto --moe-host-gb 12 --max-seq 65536 --no-vision --no-mtp --serve
    ```
    - **Synthetic sweep** (single request, greedy, `64–128` new tokens; `prefill / decode tok/s`): `421` → `320.5 / 33.9` (prefill includes the one-time first-request warmup) · `1,534` → `1,023.3 / 43.6` · `5,970` → `1,797.5 / 39.6` · `23,728` → `1,714.1 / 39.3` · `42,957` → `1,634.3 / 42.5` · `63,851` → `1,603.5 / 41.7`. Setting that first row aside, decode holds at **`39.3–43.6 tok/s`** and prefill at **`1,603–1,797 tok/s`** from `6K` to `64K` prompts (**`41.7 tok/s`** decode at `64K`), matching the `~40–50 tok/s` derived band at its lower edge.
    - **Real workload** (`82` requests from an accounting/RAG extraction job; avg `19,345`-token prompt, `124`-token output, `84.9%` prefix-cache reuse): **`42.3 tok/s`** decode, **`608 tok/s`** real prefill (**`4,017 tok/s`** effective with the prefix cache), **`7.8 s`** per request on average (`71` of `82` requests hit the cache).
    - **Residency lines:** `K=190 of 256 slots/layer × 40 layers` (`10.06 GiB` VRAM), **`12.09 GiB` pinned host**, Tier-3 `O_DIRECT`; `device total 14.06 GiB of 15.13 GiB`; PLE `LM4_GLOBAL_ROW128, 9.54 GiB, residency=nvme, o_direct=yes`. Load `24.96 s`, health in ~`35 s` (warm page cache).
    - **`--moe-host-gb` is the decisive knob on this card.** `12 GiB` vs `8 GiB`: decode `41.5–42.2` vs `34.2 tok/s`, cold prefill `702–847` vs `128–256 tok/s`, and a prefill-heavy 7-case run took `164.5–195.7 s` vs `361.0 s` (about **`2.2×`**). `8 GiB` pushes experts onto the NVMe tier.
    - **Go further — pin the full mirror:** the routed-expert set of `XeBit4.3` is `~13.6 GiB` (`13.55 GiB` full pinned mirror reported on B65, Issue #36). `--moe-host-gb 12` caps Tier 2 below that, so the coldest experts still come from NVMe. Raise it to `--moe-host-gb 14` (or leave `auto`, which pins the full set whenever `MemAvailable` covers it plus `4 GiB`) to hold every routed expert in pinned host RAM and remove Tier-3 expert reads entirely (startup prints `[moe-cache] tiers: full pinned mirror (...), no tier-3 reads`; the PLE table keeps streaming from NVMe under `residency=nvme`). It fails closed with an actionable message when host RAM cannot hold the mirror.

### D. `1× Intel Arc Pro B60` (`24 GB` VRAM, `bmg_g21`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` and `Gemma-4-26B-A4B` fit **100% VRAM-resident** (no `--moe-cache-slots` needed!).
- **Copy-paste launch:**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --dflash /path/to/Qwen4-35B-A3B-Dflash2 --dflash-k 7 --max-seq 65536 --serve
  ```
- **What to expect:** Full VRAM residency (`0` PCIe misses); `~85–95 tok/s` plain / `~140–160 tok/s` DFlash-2 `[derived bmg_g21 @ 456 GB/s]`.

### D2. `1× Intel Arc Pro B65` (`32 GB` VRAM, `bmg_g31`, `0xe222`, `200 W`) — Native Community Verified (`@timnevits`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.9` or `XeBit4.3` (100% resident) + DFlash-2, `Gemma-4-26B-A4B`, `Qwen3.8-Flash-Next-XeBit3` (via `--moe-cache-slots auto`).
- **What to expect (`[measured native B65]` by `@timnevits`, Issue #36, `v0.6.0` baseline — `v0.7.1` adds async prefix capture & XMX vision):**
  - `Qwen4-35B-A3B-XeBit4.9` (uncapped, BF16 KV, serial): **`109.2 tok/s`** (`0K`) · **`98.2 tok/s`** (`2K`, `4,864 tok/s` prefill) · **`97.4 tok/s`** (`8K`, `3,981 tok/s` prefill).
  - `Qwen4-35B-A3B-XeBit4.3` (uncapped): **`97.7 tok/s`** (`8K`, `3,779 tok/s` prefill) · **`92.0 tok/s`** (`32K`, `3,059 tok/s` prefill); capped `11.2 GiB`: `78.8 / 76.3 tok/s` (`11/11` exact); capped `9.2 GiB` + `--moe-host-gb 4` NVMe `O_DIRECT`: `27.1 / 30.9 tok/s` (`11/11` exact).
  - `Gemma-4-26B-A4B` (uncapped): **`73.2 tok/s`** (`2K`) · **`67.8 tok/s`** (`8K`); capped `9.2 GiB`: `59.0 / 55.8 tok/s` (`11/11` exact).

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

Checkpoint: [`SergiioB/Qwen3.8-Flash-Next-XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-Flash-Next-XeBit3) (`77.03 GiB` total: `53.2 GiB` GPU decoder + `23.8 GiB` NVMe PLE). **Native Vision (`out_hidden_size=2560`, `856.3 MiB` on stage 0) works out of the box in `v0.7.1`** (`64.3 tok/s` decode, `1,384–1,848 tok/s` prefill on `2× B70`). Add `--no-vision` only if you want to reclaim `~0.85 GiB` VRAM for full `256K` BF16 KV or tight low-VRAM caps.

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

### H. `Gemma-4 12B Dense (XeBit4)` + DFlash

Uses **`8.82 GiB`** of VRAM (`7.96 GiB` model + `0.86 GiB` drafter) at `32K` context, measured on a B70. That is under the capacity of every card from the `10 GB` B570 up to the `32 GB` B65/B70.

Make the checkpoint with `tools/quantize_gemma4_12b_xebit4.py` (steps in [`AGENT-UPGRADE-v0.8.0.md`](AGENT-UPGRADE-v0.8.0.md), Section 3), then:

```bash
./build/xe-serve --model /path/to/gemma-4-12B-it-XeBit4 \
  --dflash /path/to/gemma4-12B-it-DFlash --dflash-k 4 \
  --max-seq 32768 --kv-dtype bf16-shared --serve
```

- **`[measured B70]`** (OpenCL 512-token prompt): `53.9 tok/s` serial, `77.3 tok/s` DFlash `K=4`; greedy `ndiff = 0` (`3/3` short/medium prompts × `256` tokens at `K=7/4/1`, plus live sliding-window wrap past `2,048` tokens at `2,119`, `2,738`, and `4,784` prompt tokens).
- **Opt-in `XE_G4DF_BATCH_VERIFY=1`:** `104.4 tok/s` sampled (`T=0.7`), `125.5 tok/s` greedy. Bit-exact parity is not verified on this path.
- **Needs native test:** B570, B580, Pro B50, Pro B60 and B65. No speed or fit has been measured on them. The B570 has the least headroom, so keep the display off that card (Section 1, item 4).

---

## 3. Agent Quick-Reference Flags (`v0.8.1`)

| Goal | Exact Flags | Notes |
|---|---|---|
| Drop-in `1207` MTP head upgrade (`v0.8.1`) | `--mtp-weights <file.safetensors> --mtp-k 3` | Standalone `440.9 MiB` upgrade for existing Qwen4 XeBit checkpoints (`SergiioB/Qwen4-35B-A3B-PLE`); fresh HF downloads already bundle it |
| Dual concurrent `100K+` chats w/ DFlash-2 (`v0.8.1`) | `--dflash <dir> --dflash-k 7 --max-concurrent 2 --kv-quant int8` | `v0.8.1` fixes Tier-2 snapshots past `2,048` tok (`4/4` hits in `5.1 s` with default `4 GiB` cache); for BF16 KV + `--prefix-cache-mb 8192`, check the effective budget in the startup log (`25% MemAvailable` cap) |
| Zero-config multi-GPU topology | `--pp auto --devices all` | Picks minimum resident cards or auto-enables 3-tier offload |
| Explicit pipeline parallelism | `--pp <N> [--pp-split i,j,...]` | P2P hop (`~9.5 us` `M=1`) with pinned-host fallback |
| Keep short requests snappy during long prefill | `--decode-steps-per-prefill <N>` | Interleaves decode steps during prefill in `--serve` (PR #32) |
| Low-VRAM auto MoE cache (`10–16 GB` cards) | `--moe-cache-slots auto` | Global cross-layer LRU default; bit-exact (`ndiff=0`) |
| Cap host RAM usage (16 GB PCs) | `--moe-host-gb <GiB\|auto>` | Enables Tier-3 NVMe offload (`O_DIRECT` when 4 KiB-aligned) |
| Long context (`64K–256K`) VRAM savings | `--kv-quant int8` | `~2×` KV compression on Qwen4 / Flash-Next full-attention layers |
| Run `Qwen3.8-Flash-Next (180B)` multimodal | `--pp auto --devices all --max-seq 131072` | Native `out_hidden_size=2560` vision auto-loads in `v0.7.1` (add `--no-vision` to save `~0.85 GiB` for `256K` BF16 KV) |
| Hard cap thinking tokens (RFC #24) | `--thinking-token-budget <N>` | Forces `</think>` after `N` reasoning tokens (`0` disables, `-1` unlimited); works in Serial, MTP, DFlash-2, and HTTP APIs |
| Disable async BCS prefix capture (control) | `XE_NO_ASYNC_PREFIX_CAPTURE=1` | Reverts to synchronous `d2h` snapshot capture for A/B debugging (Issue #34) |
| Run via official GHCR container | `ghcr.io/sergiiob/xe-serve:latest` | `--device /dev/dri --group-add $(stat -c %g /dev/dri/renderD128) --ulimit memlock=-1:-1` |
| Speculative decode boost (Qwen4-35B) | `--dflash <dir> --dflash-k 7` | `XE_DFLASH_DEFER_CTX=1` is default (`-14.6%` `p8` TTFT) |
| Speculative decode boost (Gemma-4 12B Dense) | `--dflash <dir> --dflash-k 4` | Drafter directory is required; `XE_G4DF_BATCH_VERIFY=1` is faster but not verified bit-exact |
| Looped-Qwen4 concurrent serving | `--loop [dir] --loop-depth 2\|3 --max-concurrent 4` | Rejects `--tp > 1` fail-closed |
| Opt-in RRIP-FP cache policy | `--moe-cache-policy rrip` | `-8%` trace misses on synthetic replay; `global` remains default |
| Disable Wave-5 fast MoE decode (control) | `XE_NO_MOE_DEC_FAST=1` | Reverts greedy decode output to pre-Wave-5 path |

---

## 4. Submit Your Native Hardware Results (B570 / B580 / Pro B50 / Pro B60 / B65)

Because we currently only own Arc Pro B70s, the `10-16 GB` and `B60` entries above are `--vram-cap` fit verifications or bandwidth-scaled estimates until measured natively — except where a `[measured native B50]` (Issue #40), `[measured native B580]` (Issue #43) or `[measured native B65]` (Issue #36) receipt is cited.

If you run `xe-serve v0.7.1` on a real **Arc B570, B580, Pro B50, Pro B60, Pro B65**, multi-GPU setup, or **16 GB RAM PC**, please share your measured prefill and decode speeds across multiple context lengths (for example `0K`, `2K`, `8K`, `32K`) plus the `[MoE-Cache]` / `[MoE-Tier]` startup lines. Use real-text prompts, not `--bench-depth` (see Section B):

- **Submit via Issue Form:** https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml
- **Or open a PR** updating this guide using the repository PR template (`.github/pull_request_template.md`).

All verified submissions are credited by GitHub handle.
