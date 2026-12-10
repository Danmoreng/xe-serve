# Hardware Setup & Expectations Guide (`xe-serve v0.13.1`)

Quick-start routes, exact launch commands, and honest performance expectations for every Intel Arc Battlemage (`bmg_g21` / `bmg_g31`) card tier and host RAM budget.

> **Measurement & Claim Boundary:**
> - **`[measured B70]`**: Measured directly on `1× Intel Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable VRAM, `608 GB/s` HBM/GDDR, PCIe 4.0 x8).
> - **`[measured capped-B70, vX.Y.Z]`**: Measured on B70 using `--vram-cap` to enforce `15.0 / 11.2 / 9.2 GiB` VRAM budgets (validates VRAM residency, MoE slot count `K`, LRU hit rate, PCIe/NVMe transfer overhead, and `ndiff = 0` parity).
> - **`[measured native B50]`**: Measured by the community on a real `1× Intel Arc Pro B50` (`bmg_g21`, PCI `8086:e212`) — `@VisorDTE` (Issue `#40`, `v0.6.0`) & `@arryndoestech` (PR `#58`, `1207` MTP + Vision). See Section C.
> - **`[measured native B580]`**: Measured by the community on a real `1× Intel Arc B580` (`bmg_g21`, `12 GB`) — `@vogeligor-oss`, Issues `#43` (`v0.6.0`) and `#49` (`v0.8.0` / `v0.8.1`). See Section B.
> - **`[measured native B60]`**: Measured by the community on a real `1× Intel Arc Pro B60` (`bmg_g21`, `24 GB`) — `@jds1-ai`, Issues `#3` (`v0.4.2`) and `#59` (`v0.8.1` / `v0.9.0`). See Section D.
> - **`[measured native B65]`**: Measured by the community on a real `1× Intel Arc Pro B65` (`bmg_g31`, `0xe222`) — `@timnevits`, Issues `#36` (`v0.6.0`) and `#55` (`v0.9.0`). See Section D2.
> - **`[derived bmg_g21]`**: Bandwidth-scaled estimate for native `Arc B570` (`380 GB/s`), `Arc B580` (`456 GB/s`), `Arc Pro B50` (`224 GB/s`), and `Arc Pro B60` (`456 GB/s`). A native receipt replaces the estimate for the model and shape it covers. All **25/25** AOT kernel modules compile with **0 B register spill** for both `bmg_g21` and `bmg_g31`.

---

## 1. Prerequisites & Upgrading

1. **Driver & permissions:** Linux `xe` DRM + Intel Level Zero runtime; user in `render` and `video` groups (`/dev/dri/renderD128` readable).
2. **Kernel pack compatibility:**
   - **From `v0.13.0` -> `v0.13.1`:** **New kernel pack** (same `25` modules and `75` files; adds the NemotronH Mamba, router, MoE and prompt-attention kernels and the top-p softmax-mass kernels). A `v0.13.0` pack fails closed with a rebuild message. Also read [`AGENT-UPGRADE-v0.13.1.md`](AGENT-UPGRADE-v0.13.1.md): positive thinking budgets that an engine cannot apply now return HTTP 400.
   - **From `v0.12.0` -> `v0.13.0`:** **New kernel pack** (split QSA top-512 kernels, changed `qwen4_qsa_topk512_select` arguments, `lm_head` LoRA kernel). A `v0.12.0` pack fails closed with a rebuild message. Also read [`AGENT-UPGRADE-v0.13.0.md`](AGENT-UPGRADE-v0.13.0.md): strict `XE_*` parsing, stricter HTTP validation and speculative depth caps change behaviour.
   - **From `v0.11.x` -> `v0.12.0`:** **New kernel pack.** `v0.12.0` ships **`25` modules (`75` files)** — `.spv`, `_bmg_g21.bin`, and `_bmg_g31.bin` — all with `0 B` register spills on both Battlemage targets.
   - **From `v0.6.0` or earlier:** Kernel packs are **ABI-incompatible** (`install.sh` fails closed rather than mixing them).
   - Refresh via `./install.sh --install-bin` or rebuild locally with `intel-ocloc`:
     ```bash
     bash kernels/build_all.sh
     cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
     ./build/xe-serve --version   # xe-serve 0.13.0
     ```
3. **Bit-exact serving note:** Default `--serve` enables the Tier-2 hybrid prefix cache (aligned to natural 64-row GDN boundaries since PR #30, with async GPU D2D+BCS capture in `v0.7.1` and COW block deduplication in `v0.9.0`). Pass `--no-prefix-cache` if you need to disable caching altogether.
4. **Keep the display off the inference GPU (Issue #29):** A desktop compositor (or browser) rendering on the same Arc card throttles decode. Reported symptom on `1× Arc Pro B70` (`Qwen4-35B-A3B-XeBit4.9`): GPU utilization stuck at `43–55%` and serial decode at about half speed. Fix: move all monitors to the iGPU (or run the card headless). Community result on `v0.7.1`: serial decode **`75.5 tok/s`** with the desktop on the card → **`107.8 tok/s`** after moving the display off it. One CPU core at `100%` during decode is normal (`L0Runtime::sync()` busy-waits on `zeCommandListHostSynchronize` for low-latency completion).

---

## 2. Card-by-Card Setup Matrix (`v0.13.1`)

> Only the `1× B70` exact-row batched decode figures (Section E and Section 3) were re-measured on `v0.13.0`; `v0.13.1` changes no Qwen4 or Gemma-4 figure (Qwen4 greedy output identical to `v0.13.0`). Every other figure keeps the version and receipt it was measured on. NemotronH (`v0.13.1`, `1x B70` only) is in [`AGENT-UPGRADE-v0.13.1.md`](AGENT-UPGRADE-v0.13.1.md).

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
  - `Qwen4-35B-A3B-XeBit4.3`: **`101.4 tok/s`** `[measured capped-B70, v0.6.0, @ 9.2 GiB, K=93, 97.0% hit, ndiff=0]`; **`~60–75 tok/s`** `[derived bmg_g21 from v0.6.0 capped-B70, 32 GB RAM]` or **`~45–60 tok/s`** `[derived bmg_g21 from v0.6.0 capped-B70, 16 GB RAM + fast NVMe]`.
  - `Gemma-4-26B-A4B`: **`80.0 tok/s`** `[measured capped-B70, v0.6.0, @ 9.2 GiB, K=62, 96.4% hit, ndiff=0]`; **`~50–60 tok/s`** `[derived bmg_g21 from v0.6.0 capped-B70]`.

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

| Prompt tokens | Prefill tok/s (`v0.6.0`, B580 `#43`) | Decode tok/s (`v0.6.0`, B580 `#43`) | Decode cache hit |
|---|---:|---:|---:|
| `24` | `73` | **`69.8`** | `92.7%` |
| `2,349` | `1,052` | **`72.2`** | `96.3%` |
| `9,005` | `1,505` | **`68.0`** | `93.6%` |
| `30,874` | `1,689` | **`68.8`** | `95.4%` |

**DFlash-2 `K=7`, `--max-seq 32768`** (`K=107`, `5.68 GiB` of experts in VRAM; output tokens identical to plain at every length, `ndiff = 0`):

| Prompt tokens | Prefill tok/s (`v0.6.0`, B580 `#43`) | Decode tok/s (`v0.6.0`, B580 `#43`) | vs plain decode | Acceptance | Tokens per step |
|---|---:|---:|---:|---:|---:|
| `24` | — | **`97.5`** | `+40%` | `45.5%` | `4.10` |
| `2,349` | `855` | **`66.9`** | `-7%` | `21.0%` | `2.40` |
| `9,005` | `1,099` | **`94.2`** | `+39%` | `48.3%` | `4.38` |
| `30,874` | `1,147` | **`62.2`** | `-10%` | `17.9%` | `2.23` |

The drafter takes about `1.2 GiB` of VRAM from the expert cache (`K` `130` → `107`), so prefill is `19–32%` slower. Use it when the output is predictable. At about `18–21%` acceptance it decodes slower than plain.

**`--kv-quant int8`, `--max-seq 131072`** (`K=117`, `6.20 GiB` of experts in VRAM):

| Prompt tokens | Prefill tok/s (`v0.6.0`, B580 `#43`) | Decode tok/s (`v0.6.0`, B580 `#43`) | Decode cache hit |
|---|---:|---:|---:|
| `24` | — | **`69.4`** | `92.4%` |
| `30,874` | `1,591` | **`67.1`** | `94.7%` |
| `67,786` | `1,602` | **`57.7`** | `89.7%` |
| `118,704` | `1,548` | **`59.2`** | `94.1%` |

**Host layout chosen automatically at `32 GB` RAM:** PLE table streamed from NVMe (`residency=nvme, o_direct=yes`), routed experts fully mirrored in pinned host RAM (`13.55 GiB`, no Tier-3 reads). Model load `3.7 s` with a warm page cache.

> **Do not benchmark MoE offload with `--bench-depth` (found by `@vogeligor-oss`).** It repeats the short prompt, and the model keeps repeating it, so the same experts stay hot. On this B580 (`v0.6.0`, Issue `#43`) that reported `3,115–3,207 tok/s` prefill (`8K–32K`), `79–84 tok/s` decode at `99.9–100%` hit, and `189–273 tok/s` DFlash-2 at `71–87%` acceptance. Real text gave about half the prefill rate (decode hit `92.7–96.3%`, prefill hit `28–52%`). Use real-text prompts via `--prompt-file`.
>
> The desktop was rendering on the same card during these runs. That can lower decode speed (see Section 1, item 4); the size of the effect on a B580 was not measured.

#### Native B580 `1207` MTP & `Gemma-4-12B-it-XeBit4 + DFlash` receipts `[measured native B580]` (`@vogeligor-oss`, Issue #49)

**1. `Qwen4-35B-A3B-XeBit4.3` + `1207` MTP (`xe-serve v0.8.1`, `--moe-cache-slots auto --max-seq 32768 --no-vision`, greedy 256 tok, desktop on card, `n=1`):**
All five variants produced identical tokens at every length (`ndiff = 0`). Decode `tok/s` (`v0.8.1`, native B580 `#49`) (acceptance in parentheses):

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
| `0K` (`37` tok; `v0.8.0` B580 `#49`) | `954 tok/s` | `40.8 tok/s` | **`73.2 tok/s`** (`57.8%`, `3.27 tok/step`) | **`96.1 tok/s`** (`58.9%`) |
| `2K` (`2,351`; `v0.8.0` B580 `#49`) | `1,290 tok/s` | `38.7 tok/s` | **`47.4 tok/s`** (`33.9%`, `2.34 tok/step`) | **`62.7 tok/s`** (`36.3%`) |
| `8K` (`9,010`; `v0.8.0` B580 `#49`) | `862 tok/s` | `38.0 tok/s` | **`40.5 tok/s`** (`29.3%`, `2.16 tok/step`) | **`48.7 tok/s`** (`27.7%`) |
| `32K` (`30,876`; `v0.8.0` B580 `#49`) | `423 tok/s` | `33.3 tok/s` | `28.3 tok/s` (`26.6%`, `2.06 tok/step`) | `33.2 tok/s` (`26.8%`) |

`K=4` beats `K=7` at every length on native B580 in the `v0.8.0` `#49` receipt; at `32K`, serial decode (`33.3 tok/s`) edges out default `m_invariant` DFlash `K=4` (`28.3 tok/s`) because verify step latency grows to `59 ms`.

#### Capped-B70 reference (not native B580 speeds)

These ran on a B70 limited to `11.2 GiB` and are faster than the native card. This guide does not record their prompt text, so do not compare them with the native tables above.

- Plain decode (`32K`): `101.1 tok/s` `[measured capped-B70, v0.6.0, @ 11.2 GiB, K=128, 97.3% hit]`.
- DFlash-2 (`32K`): `174.6 tok/s` (`3.85 tok/step`) `[measured capped-B70, v0.6.0, @ 11.2 GiB, K=104]`.
- `128K` with `--kv-quant int8`: `97.7 tok/s` (`+920` extra MoE slots vs BF16 KV, `ndiff=0`) `[measured capped-B70, v0.6.0, @ 11.2 GiB]`.
- `8K` prefill (prefix cache off, T3 layer-major automatic): `3,538 tok/s` (`1.91×` vs chunk-major, `-65.5%` H2D) `[measured capped-B70, v0.6.0]`.

### C. `1× Intel Arc Pro B50` (`16 GB` VRAM, `bmg_g21`) — Native Community Verified (`@VisorDTE`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` (`64K` BF16 KV measured natively; `128K` INT8 KV was configured but not filled in the PR `#58` receipt), `Gemma-4-26B-A4B` (nearly resident).
- **Copy-paste launch:**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --moe-cache-slots auto --max-seq 65536 --no-vision --no-mtp --serve
  ```
- **What to expect:**
  - `Qwen4-35B-A3B-XeBit4.3`: **`104.5 tok/s`** (`K=187`, `97.8%` hit, `ndiff=0`) `[measured capped-B70, v0.6.0, @ 15.0 GiB]`. Note: Pro B50 has narrower memory bandwidth (`224 GB/s`) than B580 (`456 GB/s`) / B70 (`608 GB/s`), so native decode is bandwidth-proportional (`~40–50 tok/s` plain, `~65–85 tok/s` with DFlash-2 `[derived bmg_g21 from v0.6.0 capped-B70]`; DFlash-2 not yet tested natively on B50) while holding far larger context and higher VRAM hit rates.
  - **First native B50 receipt `[measured native B50]`** (`@VisorDTE`, Issue #40, `v0.6.0`). Measured launch (`64K` BF16 KV, `LM4` PLE table streamed from NVMe; `--host/--port` bindings omitted):
    ```bash
    ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin     --moe-cache-slots auto --moe-host-gb 12 --max-seq 65536 --no-vision --no-mtp --serve
    ```
    - **Synthetic sweep** (`v0.6.0`, native B50 `#40`; single request, greedy, `64–128` new tokens; `prefill / decode tok/s`): `421` → `320.5 / 33.9` (prefill includes the one-time first-request warmup) · `1,534` → `1,023.3 / 43.6` · `5,970` → `1,797.5 / 39.6` · `23,728` → `1,714.1 / 39.3` · `42,957` → `1,634.3 / 42.5` · `63,851` → `1,603.5 / 41.7`. Setting that first row aside, decode holds at **`39.3–43.6 tok/s`** and prefill at **`1,603–1,797 tok/s`** from `6K` to `64K` prompts (**`41.7 tok/s`** decode at `64K`), matching the `~40–50 tok/s` derived band at its lower edge.
    - **Real workload** (`v0.6.0`, native B50 `#40`; `82` requests from an accounting/RAG extraction job; avg `19,345`-token prompt, `124`-token output, `84.9%` prefix-cache reuse): **`42.3 tok/s`** decode, **`608 tok/s`** real prefill (**`4,017 tok/s`** effective with the prefix cache), **`7.8 s`** per request on average (`71` of `82` requests hit the cache).
    - **Residency lines:** `K=190 of 256 slots/layer × 40 layers` (`10.06 GiB` VRAM), **`12.09 GiB` pinned host**, Tier-3 `O_DIRECT`; `device total 14.06 GiB of 15.13 GiB`; PLE `LM4_GLOBAL_ROW128, 9.54 GiB, residency=nvme, o_direct=yes`. Load `24.96 s`, health in ~`35 s` (warm page cache).
    - **`--moe-host-gb` is the decisive knob on this card.** `12 GiB` vs `8 GiB` (`v0.6.0`, native B50 `#40`): decode `41.5–42.2` vs `34.2 tok/s`, cold prefill `702–847` vs `128–256 tok/s`, and a prefill-heavy 7-case run took `164.5–195.7 s` vs `361.0 s` (about **`2.2×`**). `8 GiB` pushes experts onto the NVMe tier.
    - **Go further — pin the full mirror:** the routed-expert set of `XeBit4.3` is `~13.6 GiB` (`13.55 GiB` full pinned mirror reported on B65, Issue #36). `--moe-host-gb 12` caps Tier 2 below that, so the coldest experts still come from NVMe. Raise it to `--moe-host-gb 14` (or leave `auto`, which pins the full set whenever `MemAvailable` covers it plus `4 GiB`) to hold every routed expert in pinned host RAM and remove Tier-3 expert reads entirely (startup prints `[moe-cache] tiers: full pinned mirror (...), no tier-3 reads`; the PLE table keeps streaming from NVMe under `residency=nvme`). It fails closed with an actionable message when host RAM cannot hold the mirror.
  - **Native B50 `1207` MTP + Vision receipt `[measured native B50]`** (`@arryndoestech`, post-`v0.9.0` PR `#58` branch, `Qwen4-35B-A3B-XeBit4.3`, `--moe-cache-slots auto --moe-host-gb auto --kv-quant int8 --max-seq 131072 --vision ... --mtp-k 2`): **`77.9 tok/s`** with `1207` MTP `K=2` + Vision vs **`51.4 tok/s`** plain (`+51.6%`, `ndiff = 0`, verified across `3k–88k` char prompts followed by image requests). The `131072` token context was configured but not filled end-to-end in this receipt, and the measurement is not a tagged-release run.

### D. `1× Intel Arc Pro B60` (`24 GB` VRAM, `bmg_g21`) — Native Community Verified (`@jds1-ai`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` or `XeBit4.9` and `Gemma-4-26B-A4B` fit **100% VRAM-resident** (no `--moe-cache-slots` needed!).
- **Copy-paste launch:**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
    --max-concurrent 4 --mtp-k 3 --max-seq 131072 --serve
  ```
- **What to expect (`[measured native B60]` by `@jds1-ai`, Issues `#3` & `#59`):**
  - **`v0.9.0` `XeBit4.3` + `1207` MTP `K=3` (`#59`, 4 exllamav3 prompts, 512 greedy tok, rp0 2400 MHz):** **`98.9 tok/s`** median plain → **`147.7–152.1 tok/s`** median with `1207` MTP `K=3` (**`198.5 tok/s`** on `id_code`, `+18.5%` over old MTP head).
  - **`v0.4.2` DFlash-2 (`#3`):** **`170 tok/s`** DFlash-2.

### D2. `1× Intel Arc Pro B65` (`32 GB` VRAM, `bmg_g31`, `0xe222`, `200 W`) — Native Community Verified (`@timnevits`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.9` or `XeBit4.3` (100% resident) + DFlash-2 / `1207` MTP, `Gemma-4-26B-A4B`, `Qwen3.8-Flash-Next-XeBit3` (via `--moe-cache-slots auto`).
- **What to expect (`[measured native B65]` by `@timnevits`, Issues `#36` & `#55`):**
  - **`v0.9.0` `XeBit4.9` (`#55`, real-text prompts, 256 greedy tok, unified paged KV):**
    - Serial decode (`v0.9.0`, `#55`): **`118.6 tok/s`** (`0K`) · **`112.0`** (`8.2K`, `4,344 tok/s` prefill) · **`109.4`** (`32.8K`, `3,736` prefill) · **`100.8 tok/s`** (`131K`, `3,212` prefill).
    - `1207` MTP `K=3` (`v0.9.0`, `#55`): **`169.5 tok/s`** (`C=1` short) · **`165.4`** (`8.2K`) · **`156.4`** (`32.8K`) · **`136.0`** (`131K`) · **`192.6 agg`** (`C=2`) · **`273.5 agg`** (`C=4`, `76.3/user`, `20.98 GiB` peak VRAM, `12/12` exact vs serial). *`C=4` at `K=3` verifies 16 rows; this ran on the pre-`v0.13.0` kernels, which were not exact above 8 rows. Not re-measured on `v0.13.0`.*
    - Priority preemption (`#25`): short TTFT arriving `200 ms` into `28.7K` cold prefill dropped **`778 ms → 252 ms`**.
    - Dual `124K` DFlash-2 INT8-KV chats (`#50`, 4 GiB cache): `4/4` follow-up hits in **`0.73–1.52 s`** (`23.82 GiB` peak VRAM, byte-identical); alternating two `256K` BF16 chats (16 GiB cache): `4/4` hits in **`0.82–0.84 s`**.
  - **`v0.6.0` baseline (`#36`):** `XeBit4.3` uncapped `97.7` (`8K`) / `92.0` (`32K`); `Gemma-4-26B-A4B` uncapped `73.2` (`2K`) / `67.8` (`8K`).

### E. `1× Intel Arc Pro B70` (`32 GB` VRAM, `bmg_g31`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.9` (default) or `XeBit6.1` Ultra + DFlash-2 (`C=1..2`) or `1207` MTP (`C=1..4`), high-concurrency `C=32` batch serving, `Looped-Qwen4-35B-A3B`, `Gemma-4-26B-A4B`.
- **Copy-paste launch (`XeBit4.9` + DFlash-2 `K=7`, `C=2`, `128K` INT8 KV):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.9 \
    --dflash /path/to/Qwen4-35B-A3B-Dflash2 --dflash-k 7 \
    --max-concurrent 2 --kv-quant int8 --max-seq 131072 --no-vision --serve
  ```
- **Copy-paste launch (`Looped-Qwen4`, `C=4` concurrent serving):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
    --loop /path/to/Looped-Qwen4-35B-A3B --loop-depth 2 --max-concurrent 4 --serve
  ```
- **What to expect (`[measured B70]`, `xe-serve v0.10.0`):**
  - `XeBit4.9` prefill (real code corpus): **`11,850.5 tok/s`** (`8K` warm, `+83.3%` vs `v0.9.0`) · **`10,782.7 tok/s`** (`32K`, `+90.3%`) · **`8,789.3 tok/s`** (`128K` INT8 KV, `+73.8%`).
  - `XeBit4.9` decode (`v0.10.0`, `ndiff = 0`): **`125.1 tok/s`** serial (`8K`) · **`382.2–403.7 tok/s`** CLI `DFlash-2 K=7` (`8K`, `ndiff_vs_M1 = 0/128`) · warm HTTP `C=1` `DFlash-2` **`341.7 tok/s`** short mean (`353.9` code / `396.8` json / `284.8` math / `263.2` `6.4K`) · warm HTTP `C=2` `DFlash-2` **`438.4 tok/s`** short agg / **`205.7 tok/s`** `6.4K` agg *(16 verify rows on the pre-`v0.13.0` kernels; not re-measured)* · warm HTTP `C=32` continuous batching ~~`688.3 tok/s`~~ *(`v0.10.0`, non-exact `M > 8` kernels, did not meet `ndiff = 0`; retracted, superseded in `v0.13.0` by exact-row decode at `-12.7%` `C=32`, `-5.3%` `C=16`)* · `v0.13.0` exact-row aggregate (`ndiff = 0`, 256 tok/request, distinct prompts, A/B/A/B): **`509.4`** `C=8` · **`450.5`** `C=9` · **`579.6`** `C=16` · **`563.3 tok/s`** `C=32` (median of 6, 14 at `C=32`).
  - `XeBit4.3`: **`9,721.7 tok/s`** `8K` prefill (`+57.4%` vs `v0.9.0`), **`125.9 tok/s`** serial decode (`17.65 GiB` VRAM).
  - `Looped-Qwen4` (`v0.6.0`, measured B70; not a `v0.10.0` re-measurement): **`126.6 tok/s`** (`T=2, C=4`, `1.89×` vs `C=1`) · **`104.0 tok/s`** (`T=3, C=4`, `1.98×` vs `C=1`).

### F. `16 GB Host RAM` PCs (Any 10–16 GB Arc Card + NVMe)
- When `MemAvailable` cannot hold the full routed-expert set, `xe-serve` automatically activates **3-tier `VRAM → RAM → NVMe`** with zero-bounce `zexDriverImportExternalPointer` + `O_DIRECT` (verify `[MoE-Tier] ... io=direct` in startup log).
- Force or tune RAM cap explicitly with `--moe-host-gb <GiB>` (e.g. `--moe-host-gb 4` leaves ~12 GB for OS + browser):
  ```bash
  ./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3     --moe-cache-slots auto --moe-host-gb 4 --max-seq 32768 --no-vision --no-mtp --serve
  ```
- **What to expect (`[measured capped-B70, v0.6.0, @ 9.2 GiB + 4 GiB RAM + NVMe]`):** **`66.6 tok/s`** (`code64`) to **`93.1 tok/s`** (`p2k`, `98.7%` hit), **`1,055 tok/s`** 8K prefill (`2.02×` vs chunk-major). Ensure the model directory lives on a fast local NVMe (not a slow HDD/network mount).

---

### G. Running `Qwen3.8-Flash-Next (180B, XeBit3)` Across Every Card Tier

Checkpoint: [`SergiioB/Qwen3.8-Flash-Next-XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-Flash-Next-XeBit3) (`77.03 GiB` total: `53.2 GiB` GPU decoder + `23.8 GiB` NVMe PLE). **Native Vision (`out_hidden_size=2560`, `856.3 MiB` on stage 0) works out of the box in `v0.7.1`** (`64.3 tok/s` decode, `1,384–1,848 tok/s` prefill, measured `2× B70` `bmg_g31`). Add `--no-vision` only if you want to reclaim `~0.85 GiB` VRAM for full `256K` BF16 KV or tight low-VRAM caps.

- **`2× Intel Arc Pro B70` (`64 GB` VRAM, 100% resident up to full `256K`):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen3.8-Flash-Next-XeBit3 \
    --pp auto --devices all --max-seq 262144 --no-vision --serve
  ```
  `[measured B70, v0.7.0]`: **`70.89 tok/s`** (`0K`) -> **`61.96`** (`2K`) -> **`60.80`** (`8K`) -> **`60.11`** (`32K`) -> **`57.42`** (`64K`) -> **`53.87`** (`128K`) -> **`44.00 tok/s`** (`256K MAX` BF16 KV, `28.45 / 28.98 GiB`); prefill **`1,476–2,286 tok/s`** (`1,831.6 tok/s` at `256K`). With `--kv-quant int8` at `256K`: `42.97 tok/s`, `26.97 / 27.51 GiB`, **`ndiff = 0 / 64`** vs BF16.
- **`1× Intel Arc Pro B70` (`32 GB` VRAM, 3-tier `VRAM -> RAM -> NVMe`):**
  ```bash
  ./build/xe-serve --model /path/to/Qwen3.8-Flash-Next-XeBit3 \
    --moe-cache-slots auto --moe-host-gb 28 --max-seq 32768 --no-vision --serve
  ```
  `[measured B70, v0.7.0]`: **`30.15 tok/s`** (`2K`, `98.1%` hit), **`15.85 tok/s`** (`8K`, `89.3%` hit), **`14.40 tok/s`** (`0K`, `93.3%` hit), all **`ndiff = 0`** vs `2× B70`. Also fits full `max_seq = 262144` (`14.57 tok/s` at `8K` BF16 KV `ndiff = 0`, or `8.79 tok/s` at `32K` INT8 KV).
- **`1× Arc B570 (10 GB) / B580 (12 GB) / Pro B50 (16 GB)` + `16 GB RAM` PC:**
  ```bash
  ./build/xe-serve --model /path/to/Qwen3.8-Flash-Next-XeBit3 \
    --moe-cache-slots auto --moe-host-gb 4 --max-seq 4096 --no-vision --serve
  ```
  `[fit-verified, v0.7.0]` via B70 `--vram-cap` (`9.2 / 11.2 / 15.0 GiB` + `4 GiB` RAM): `63.0–86.0%` GPU cache hit, **`ndiff = 0 / 64`** vs `2× B70` resident. Native `bmg_g21` tok/s: **Needs native test** (please submit via the form below!).

---

### H. `Gemma-4 12B Dense (XeBit4)` + DFlash

Uses **`8.82 GiB`** of VRAM (`7.96 GiB` model + `0.86 GiB` drafter) at `32K` context, measured on a B70 (`bmg_g31`) in `v0.8.0`. That is under the capacity of every card from the `10 GB` B570 up to the `32 GB` B65/B70.

Make the checkpoint with `tools/quantize_gemma4_12b_xebit4.py` (steps in [`AGENT-UPGRADE-v0.8.0.md`](AGENT-UPGRADE-v0.8.0.md), Section 3), then:

```bash
./build/xe-serve --model /path/to/gemma-4-12B-it-XeBit4 \
  --dflash /path/to/gemma4-12B-it-DFlash --dflash-k 4 \
  --max-seq 32768 --kv-dtype bf16-shared --serve
```

- **`[measured B70, v0.8.0]`** (OpenCL 512-token prompt): `53.9 tok/s` serial, `77.3 tok/s` DFlash `K=4`; greedy `ndiff = 0` (`3/3` short/medium prompts × `256` tokens at `K=7/4/1`, plus live sliding-window wrap past `2,048` tokens at `2,119`, `2,738`, and `4,784` prompt tokens).
- **Opt-in `XE_G4DF_BATCH_VERIFY=1` (`v0.8.0`, measured B70):** `104.4 tok/s` sampled (`T=0.7`), `125.5 tok/s` greedy. Bit-exact parity is not verified on this path.
- **Native coverage:** B580 has the Issue `#49` receipt in Section B. B570, Pro B50, Pro B60, and B65 still need native speed/fit tests. The B570 has the least headroom, so keep the display off that card (Section 1, item 4).

---

## 3. Agent Quick-Reference Flags (`v0.13.1`)

| Goal | Exact Flags | Notes |
|---|---|---|
| High-throughput `C=32` continuous batching (`v0.13.0` exact-row: `563.3 tok/s` agg on `1× B70`) | `--max-concurrent 32 --kv-quant int8` | Pointer-table multi-slot kernels (`qwen4_multislot`) + small-`M` HC + SIMD PLE (`v0.10.0` measured `688.3 tok/s` on `1× B70` with non-exact `M > 8` kernels and did not meet `ndiff = 0`; retracted. `v0.13.0` decodes above 8 rows on the exact-row path: `C=16` `-5.3%`, `C=32` `-12.7%` aggregate) |
| Packed 4-bit QSA KV cache (`v0.10.0`) | `--kv-quant int4` | `~3.4×` KV VRAM compression vs BF16 (`qwen4_kv_int4` / `_decode128`, `0 B` spill) |
| Max prefill throughput on 32 GB cards (`v0.10.0`) | `--prefill-chunk 8192` | Auto-upgrades to `4096` when `>= 3.5 GiB` VRAM headroom; `8192` reaches `11,850.5 tok/s` (`8K`) on `1× B70` |
| Drop-in `1207` MTP head upgrade (`v0.8.1+`) | `--mtp-weights <file.safetensors> --mtp-k 3` | Standalone `440.9 MiB` upgrade for existing Qwen4 XeBit checkpoints (`SergiioB/Qwen4-35B-A3B-PLE`); fresh HF downloads already bundle it |
| Dual concurrent `100K+` chats w/ DFlash-2 (`v0.10.0`) | `--dflash <dir> --dflash-k 7 --max-concurrent 2 --kv-quant int8` | XMX block attention + async `--serve` replay pipeline (`438.4 tok/s` short / `205.7 tok/s` `6.4K` agg on `1× B70`); auto-skips unused MTP weights (`-0.46 GiB` VRAM) |
| Zero-config multi-GPU topology | `--pp auto --devices all` | Picks minimum resident cards or auto-enables 3-tier offload |
| Explicit pipeline parallelism | `--pp <N> [--pp-split i,j,...]` | P2P hop (`~9.5 us` `M=1`, `v0.7.0`, measured B70) with pinned-host fallback |
| Keep short requests snappy during long prefill | `--decode-steps-per-prefill <N>` | Interleaves decode steps during prefill in `--serve` (PR #32) |
| Low-VRAM auto MoE cache (`10–16 GB` cards) | `--moe-cache-slots auto` | Global cross-layer LRU default + auto `--kv-quant int8`; bit-exact (`ndiff=0`) |
| Cap host RAM usage (16 GB PCs) | `--moe-host-gb <GiB\|auto>` | Enables Tier-3 NVMe offload (`O_DIRECT` when 4 KiB-aligned) |
| Long context (`64K–256K`) VRAM savings | `--kv-quant int8` | `~2×` KV compression on Qwen4 / Flash-Next full-attention layers |
| Run `Qwen3.8-Flash-Next (180B)` multimodal | `--pp auto --devices all --max-seq 131072` | Native `out_hidden_size=2560` vision auto-loads (add `--no-vision` to save `~0.85 GiB` for `256K` BF16 KV) |
| Hard cap thinking tokens (RFC #24) | `--thinking-token-budget <N>` | Forces `</think>` after `N` reasoning tokens (`0` disables, `-1` unlimited); works in Serial, MTP, DFlash-2, and HTTP APIs |
| Disable async BCS prefix capture (control) | `XE_NO_ASYNC_PREFIX_CAPTURE=1` | Reverts to synchronous `d2h` snapshot capture for A/B debugging (Issue #34) |
| Run via official GHCR container | `ghcr.io/sergiiob/xe-serve:v0.13.1` | `--device /dev/dri --group-add $(stat -c %g /dev/dri/renderD128) --ulimit memlock=-1:-1` |
| Speculative decode boost (Qwen4-35B) | `--dflash <dir> --dflash-k 7` | `XE_DFLASH_DEFER_CTX=1` is default (`-14.6%` `p8` TTFT) |
| Speculative decode boost (Gemma-4 12B Dense) | `--dflash <dir> --dflash-k 4` | Drafter directory is required; `XE_G4DF_BATCH_VERIFY=1` is faster but not verified bit-exact |
| Looped-Qwen4 concurrent serving | `--loop [dir] --loop-depth 2\|3 --max-concurrent 4` | Rejects `--tp > 1` fail-closed |
| Opt-in RRIP-FP cache policy | `--moe-cache-policy rrip` | Measured higher decode H2D on real text at `160` slots/layer; `global` remains default (Section 3A) |
| Rollback toggles (`v0.10.0` diagnostics) | `XE_DFLASH_NO_XMX_ATTN=1`, `XE_NO_I8_FAST_DEC=1`, `XE_HC_SK8=1`, `XE_PLE_SCALAR=1` | Toggle individual `v0.10.0` paths for A/B comparison |

---

## 3A. Qwen4 MoE Cache-Policy Evidence (`v0.12.0`, Native Arc Pro B70)

**`global` cross-layer LRU remains the default.** RRIP-FP remains opt-in through `--moe-cache-policy rrip`.

Controlled measurement, one native **Arc Pro B70** (`bmg_g31`, device 1, no `--vram-cap`): `xe-serve v0.12.0` source build, official `v0.12.0` kernel pack, `Qwen4-35B-A3B-Pi070-XeBit4.9`, `--moe-cache-slots 160` (`160` slots/layer-equivalent, `S=6400`), `--max-seq 8192`, `--kv-quant int8`, `--no-vision`, `--no-mtp`, greedy, `128` maximum generated tokens. Every row is the median of `n=3` fresh cold boots in strict `A B A B A B` order; brackets show the range. The control arm is explicit `--moe-cache-policy global`. No `--bench-depth` rows are used.

| Real-text prompt (input tokens) | Policy | Decode tok/s, median [range] | Decode H2D GiB, median [range] | Greedy ndiff |
|---|---:|---:|---:|---:|
| Code review (`2,750`) | global LRU | `88.98 [84.37–91.27]` | `3.40 [3.40–3.40]` | `0` in `3/3` runs |
| Code review (`2,750`) | RRIP-FP | `89.05 [87.72–91.10]` | `3.92 [3.92–3.92]` | `0` in `3/3` runs |
| Prose continuation (`3,497`) | global LRU | `105.28 [104.75–105.46]` | `1.29 [1.29–1.29]` | `0` in `3/3` runs |
| Prose continuation (`3,497`) | RRIP-FP | `105.80 [89.56–106.21]` | `1.49 [1.49–1.49]` | `0` in `3/3` runs |
| Copy/edit (`3,991`) | global LRU | `108.61 [107.48–109.34]` | `1.06 [1.06–1.06]` | `0` in `3/3` runs |
| Copy/edit (`3,991`) | RRIP-FP | `105.65 [98.54–108.53]` | `1.14 [1.14–1.14]` | `0` in `3/3` runs |

RRIP-FP increased decode H2D traffic by **`+15.3%`** on code, **`+15.5%`** on prose, and **`+7.5%`** on copy/edit. It did not win any prompt kind on H2D, and copy/edit lost **`2.96 tok/s`** at the median. The default therefore stays `global`; this table is evidence for that decision, not a recommendation to enable RRIP.

Reproduce with frozen prompt fixtures (`tests/fixtures/moe_policy_prompts/`):

```bash
python3 tools/bench_moe_policy.py --xe-serve <xe-serve-binary> --model <model_dir> \
  --kernels <kernel_pack_dir> --out results.jsonl --device 0 \
  --slots 160 --max-seq 8192 --max-tokens 128 --repeats 3
```

---

## 4. Submit Your Native Hardware Results (B570 / B580 / Pro B50 / Pro B60 / B65)

Because we currently only own Arc Pro B70s, the `10 GB` B570 entry above is a `--vram-cap` fit verification until measured natively; native community receipts now cover `[measured native B50]` (`#40`, `#58`), `[measured native B580]` (`#43`, `#49`), `[measured native B60]` (`#3`, `#59`), and `[measured native B65]` (`#36`, `#55`).

If you run `xe-serve v0.10.0` on a real **Arc B570, B580, Pro B50, Pro B60, Pro B65**, multi-GPU setup, or **16 GB RAM PC**, please share your measured prefill and decode speeds across multiple context lengths (for example `0K`, `2K`, `8K`, `32K`) plus the `[MoE-Cache]` / `[MoE-Tier]` startup lines. Use real-text prompts, not `--bench-depth` (see Section B):

- **Submit via Issue Form:** https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml
- **Or open a PR** updating this guide using the repository PR template (`.github/pull_request_template.md`).

All verified submissions are credited by GitHub handle.
