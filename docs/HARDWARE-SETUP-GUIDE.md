# Hardware Setup & Expectations Guide (`xe-serve v0.14.0`)

Quick-start routes, copy-paste `xe-serve serve` recipes, and honest performance expectations for every Intel Arc Battlemage (`bmg_g21` / `bmg_g31`) card tier and host RAM budget.

> **Measurement & Claim Boundary:**
> - **`[measured B70]`**: Measured directly on `1×` or `2× Intel Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable VRAM, `608 GB/s` GDDR6, PCIe 4.0 x8).
> - **`[measured capped-B70, vX.Y.Z]`**: Measured on B70 using `--vram-cap` to enforce `15.0 / 11.2 / 9.2 GiB` VRAM budgets (validates VRAM residency, MoE slot count `K`, LRU hit rate, PCIe/NVMe transfer overhead, and `ndiff = 0` parity). These are **simulations**, not native card speeds.
> - **`[measured native B50]`**: Measured by the community on a real `1× Intel Arc Pro B50` (`bmg_g21`, `16 GB`, `224 GB/s`, PCI `8086:e212`) — `@VisorDTE` (Issue `#40`, `v0.6.0`) & `@arryndoestech` (PR `#58`, `1207` MTP + Vision). See Section C.
> - **`[measured native B580]`**: Measured by the community on a real `1× Intel Arc B580` (`bmg_g21`, `12 GB`, `456 GB/s`) — `@vogeligor-oss`, Issues `#43` (`v0.6.0`) and `#49` (`v0.8.0` / `v0.8.1`). See Section B.
> - **`[measured native B60]`**: Measured by the community on a real `1× Intel Arc Pro B60` (`bmg_g21`, `24 GB`, `456 GB/s`) — `@jds1-ai`, Issues `#3` (`v0.4.2`) and `#59` (`v0.8.1` / `v0.9.0`). See Section D.
> - **`[measured native B65]`**: Measured by the community on a real `1× Intel Arc Pro B65` (`bmg_g31`, `32 GB`, `608 GB/s`, `0xe222`) — `@timnevits`, Issues `#36` (`v0.6.0`) and `#55` (`v0.9.0`). See Section D2.
> - **`[derived bmg_g21]`**: Bandwidth-scaled estimate for native `Arc B570` (`380 GB/s`), `Arc B580` (`456 GB/s`), `Arc Pro B50` (`224 GB/s`), and `Arc Pro B60` (`456 GB/s`). A native receipt replaces the estimate for the model and shape it covers. All **`26` required AOT kernel modules (`78` files)** compile with **`0 B` register spill** on both `bmg_g21` and `bmg_g31`, and `v0.14.0` enforces a runtime `zeKernelGetProperties().spillMemSize == 0` load-time gate.

---

## 1. Prerequisites & Upgrading

1. **Driver & permissions:** Linux `xe` DRM + Intel Level Zero runtime; user in `render` and `video` groups (`/dev/dri/renderD128` readable).
2. **Kernel pack compatibility:**
   - **From `v0.13.x` -> `v0.14.0`:** **New kernel pack required** (`26` required modules / `78` files across `bmg_g21`, `bmg_g31`, and `.spv`, SHA-256 `bf2708b37bb85fe5dec639e72528fc4a7d181d0c701989f335736b4847f13133`; `27` modules / `81` files when optional `qwen3_verify_shared_kv` is built). Includes all `v0.13.1` NemotronH Mamba/router/MoE/XMX kernels and GPU top-p mass kernels, plus `k8v4` asymmetric KV + native XMX prefill (including single-pass `G=12`), Qwen4 bit-exact prefill v2/v3 + fused W3A8/W4A8 MoE + `n64` HC down + `nb4` indexer kernels, `sk8_wgn1` & unified XMX dense verify for Gemma-4 12B / Qwen3Hybrid, block-indexed in-place INT8 draft heads, single-pass `M=9..16` DSpine projections, pointer-table XMX multi-slot decode, BF16 GDN `S_state`, INT8 `TP=2` prefill collectives, Inkling-2 `decode128`, Llama INT8 KV, and load-time `spillMemSize` fail-closed gating. A `v0.13.x` pack fails closed with a rebuild message. Read [`AGENT-UPGRADE-v0.14.0.md`](AGENT-UPGRADE-v0.14.0.md), run `xe-serve quickstart` for an auto-detected recipe, and run `python3 tools/xe_release_bench.py` before and after upgrading to capture your own real-sampling delta.
   - **From `v0.13.0` -> `v0.13.1`:** New kernel pack (NemotronH Mamba/router/MoE/XMX kernels + GPU top-p softmax-mass kernels; [`AGENT-UPGRADE-v0.13.1.md`](AGENT-UPGRADE-v0.13.1.md)).
   - **From `v0.12.0` -> `v0.13.0`:** New kernel pack (split QSA top-512 kernels, `lm_head` LoRA kernel), strict `XE_*` parsing, stricter HTTP validation, and speculative depth caps ([`AGENT-UPGRADE-v0.13.0.md`](AGENT-UPGRADE-v0.13.0.md)).
   - **From `v0.6.0` or earlier:** Kernel packs are **ABI-incompatible** (`install.sh` fails closed rather than mixing them).
   - Refresh via `./install.sh --install-bin` or rebuild locally with `intel-ocloc`:
     ```bash
     bash kernels/build_all.sh
     cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
     ./build/xe-serve --version   # xe-serve 0.14.0
     ```
3. **Prefix caching & bit-exact serving:** Default `--serve` enables the Tier-2 hybrid prefix cache on Qwen4 (aligned to natural 64-row GDN boundaries, async GPU D2D+BCS capture, COW block deduplication) and, in `v0.14.0`, enables the Gemma-4 Tier-2 COW host prefix cache by default when no drafter is active (`4.96×` faster restore, `exact = True`). On Qwen4 hosts with tight RAM, add opt-in Tier-3 NVMe `XEP3 v1` spillover (`--prefix-cache-nvme-dir <dir>`). Pass `--no-prefix-cache` to disable Tier-2/Tier-3 caching altogether.
4. **Keep the display off the inference GPU (Issue #29):** A desktop compositor (or browser) rendering on the same Arc card throttles decode. Reported symptom on `1× Arc Pro B70` (`Qwen4-35B-A3B-XeBit4.9`): GPU utilization stuck at `43–55%` and serial decode at about half speed. Fix: move all monitors to the iGPU (or run the card headless). Community result on `v0.7.1`: serial decode **`75.5 tok/s`** with the desktop on the card -> **`107.8 tok/s`** after moving the display off it. One CPU core at `100%` during decode is normal (`L0Runtime::sync()` busy-waits on `zeCommandListHostSynchronize` for low-latency completion).

---

## 2. Card-by-Card Setup Matrix (`v0.14.0`)

> `v0.14.0` re-measured `1× B70`, `2× B70`, and `11.2 GiB` capped-B70 receipts (Sections B, E, E2, F, H, and 3). Every other card figure keeps the exact version and receipt it was measured on; capped-B70 entries remain simulations, not native-card receipts. NemotronH (`v0.13.1+`, `1x B70` only) is documented in [`AGENT-UPGRADE-v0.13.1.md`](AGENT-UPGRADE-v0.13.1.md).

### A. `1× Intel Arc B570` (`10 GB` VRAM, `380 GB/s`, `bmg_g21`)
- **Best models:** `Gemma-4 12B Dense (XeBit4)` (`8.82 GiB` 100% resident @ `32K`), `Qwen4-35B-A3B-XeBit4.3` (lossless MoE quality via 3-tier streaming), `Gemma-4-26B-A4B`.
- **Recommended host RAM:** `32 GB` (holds full host mirror in RAM -> zero NVMe decode reads) or `16 GB` RAM + fast NVMe (`--moe-host-gb 4` uses zero-bounce `zexDriverImportExternalPointer` + `O_DIRECT`).
- **Copy-paste launch (`Qwen4-35B-A3B-XeBit4.3`, `32K` context, INT8 KV):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --moe-cache-slots auto --kv-quant int8 --max-seq 32768 --no-vision --no-mtp --port 8000
  ```
  - On **`16 GB` RAM PCs**, swap to `ngram_lm4_row128.bin` and add `--moe-host-gb 4` (see Section F).
  - For **`Gemma-4 12B Dense`** (`100%` VRAM-resident; standalone serving enables Tier-2 COW prefix cache automatically in `v0.14.0`):
    ```bash
    xe-serve serve \
      --model /path/to/gemma-4-12B-it-XeBit4 \
      --max-seq 32768 --kv-dtype bf16-shared --port 8000
    ```
  - For **`Gemma-4-26B-A4B`**:
    ```bash
    xe-serve serve \
      --model /path/to/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ \
      --moe-cache-slots auto --max-seq 32768 --port 8000
    ```
- **What to expect:**
  - `Qwen4-35B-A3B-XeBit4.3`: **`101.4 tok/s`** `[measured capped-B70, v0.6.0, @ 9.2 GiB, K=93, 97.0% hit, ndiff=0]`; **`~60–75 tok/s`** `[derived bmg_g21 from v0.6.0 capped-B70, 32 GB RAM]` or **`~45–60 tok/s`** `[derived bmg_g21 from v0.6.0 capped-B70, 16 GB RAM + fast NVMe]`. Native B570 speed: **needs native test**.
  - `Gemma-4-26B-A4B`: **`80.0 tok/s`** `[measured capped-B70, v0.6.0, @ 9.2 GiB, K=62, 96.4% hit, ndiff=0]`; **`~50–60 tok/s`** `[derived bmg_g21 from v0.6.0 capped-B70]`.

### B. `1× Intel Arc B580` (`12 GB` VRAM, `456 GB/s`, `bmg_g21`) — Native Community Verified (`@vogeligor-oss`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` with **`1207` MTP `K=2`** (default recommendation — uses only `11` MoE cache slots vs `24` for DFlash-2 and beats both plain and DFlash-2 on prose/general text), `Gemma-4 12B Dense` + DFlash `K=4`, `Gemma-4-26B-A4B`.
- **Copy-paste launch (`Qwen4-35B-A3B-XeBit4.3` + `1207` MTP `K=2`, `128K` INT8 KV — Recommended):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --moe-cache-slots auto --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000
  ```
  *(Use `--mtp-k 3` for code-heavy workloads; add `--prefill-layer-slice 2` when serving concurrent requests; use `--no-mtp` for maximum VRAM expert cache slots.)*
- **Copy-paste launch (DFlash-2, for high-acceptance code edits — `v0.14.0` keeps independent drafter graph replay active under `--moe-cache-slots`):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --dflash /path/to/Qwen4-35B-A3B-Dflash2 --dflash-k 7 \
    --moe-cache-slots auto --kv-quant int8 --max-seq 32768 --no-vision --no-mtp --port 8000
  ```

#### First native B580 receipt `[measured native B580]` (`@vogeligor-oss`, Issue #43)

**Shape:** `1× Arc B580 12 GB` (`456 GB/s`, PCIe 4.0 x8), `32 GB` RAM + NVMe, `xe-serve v0.6.0`, Ubuntu 26.04.1 (Linux 7.0.0-44), Level Zero loader `1.28.2`. `Qwen4-35B-A3B-XeBit4.3` with `ngram_int8_row128.bin`, `--moe-cache-slots auto --no-vision --no-mtp`. One-shot CLI (prefix cache off), real-text prompts, greedy, `128` new tokens, single run (`n=1`), desktop running on the same card. DFlash-2 ran with fixed `K=7` (`XE_DFLASH_ADAPTIVE_K=0`); the default adaptive `K` was not measured.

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

The drafter takes about `1.2 GiB` of VRAM from the expert cache (`K` `130` -> `107`), so prefill is `19–32%` slower. Use it when the output is predictable. At about `18–21%` acceptance it decodes slower than plain.

**`--kv-quant int8`, `--max-seq 131072`** (`K=117`, `6.20 GiB` of experts in VRAM):

| Prompt tokens | Prefill tok/s (`v0.6.0`, B580 `#43`) | Decode tok/s (`v0.6.0`, B580 `#43`) | Decode cache hit |
|---|---:|---:|---:|
| `24` | — | **`69.4`** | `92.4%` |
| `30,874` | `1,591` | **`67.1`** | `94.7%` |
| `67,786` | `1,602` | **`57.7`** | `89.7%` |
| `118,704` | `1,548` | **`59.2`** | `94.1%` |

**Host layout chosen automatically at `32 GB` RAM:** PLE table streamed from NVMe (`residency=nvme, o_direct=yes`), routed experts fully mirrored in pinned host RAM (`13.55 GiB`, no Tier-3 reads). Model load `3.7 s` with a warm page cache.

> **Do not benchmark MoE offload with `--bench-depth` (found by `@vogeligor-oss`).** It repeats the short prompt, and the model keeps repeating it, so the same experts stay hot. On this B580 (`v0.6.0`, Issue `#43`) that reported `3,115–3,207 tok/s` prefill (`8K–32K`), `79–84 tok/s` decode at `99.9–100%` hit, and `189–273 tok/s` DFlash-2 at `71–87%` acceptance. Real text gave about half the prefill rate (decode hit `92.7–96.3%`, prefill hit `28–52%`). Use real-text prompts via `--prompt-file` or `tools/xe_release_bench.py`.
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

*(Note: since `v0.9.0`, layer-major prefill runs with `--mtp-k > 0` under `--moe-cache-slots`, closing the `v0.8.1` MTP prefill chunk overhead observed in `#49` — verified `360 -> 200` chunks, `-31.4%` H2D, `+27.8%` prefill speed with `ndiff = 0`.)*

**2. `Gemma-4-12B-it-XeBit4` + DFlash (`xe-serve v0.8.0`, `--max-seq 32768 --kv-dtype bf16-shared`, `7.96 + 0.86 = 8.82 GiB` VRAM 100% resident, greedy 256 tok, desktop on card, `n=1`):**

| Prompt length | Serial prefill | Serial decode | DFlash `K=4` (`ndiff = 0`) | DFlash `K=4` `XE_G4DF_BATCH_VERIFY=1` *(non-bit-exact)* |
|---|---:|---:|---:|---:|
| `0K` (`37` tok; `v0.8.0` B580 `#49`) | `954 tok/s` | `40.8 tok/s` | **`73.2 tok/s`** (`57.8%`, `3.27 tok/step`) | **`96.1 tok/s`** (`58.9%`) |
| `2K` (`2,351`; `v0.8.0` B580 `#49`) | `1,290 tok/s` | `38.7 tok/s` | **`47.4 tok/s`** (`33.9%`, `2.34 tok/step`) | **`62.7 tok/s`** (`36.3%`) |
| `8K` (`9,010`; `v0.8.0` B580 `#49`) | `862 tok/s` | `38.0 tok/s` | **`40.5 tok/s`** (`29.3%`, `2.16 tok/step`) | **`48.7 tok/s`** (`27.7%`) |
| `32K` (`30,876`; `v0.8.0` B580 `#49`) | `423 tok/s` | `33.3 tok/s` | `28.3 tok/s` (`26.6%`, `2.06 tok/step`) | `33.2 tok/s` (`26.8%`) |

`K=4` beats `K=7` at every length on native B580 in the `v0.8.0` `#49` receipt; at `32K`, serial decode (`33.3 tok/s`) edges out default `m_invariant` DFlash `K=4` (`28.3 tok/s`) because verify step latency grows to `59 ms`.

#### Capped-B70 reference (not native B580 speeds)

These ran on a B70 limited to `11.2 GiB` and are faster than the native `456 GB/s` B580 card. Do not compare them directly with the native tables above.

- Fast MoE decode/verify fix (`v0.14.0`, `[measured capped-B70, v0.14.0, @ 11.2 GiB]`): `98.72 -> 101.38 tok/s` serial (`+2.69%`, `ndiff = 0`).
- Plain decode (`32K`): `101.1 tok/s` `[measured capped-B70, v0.6.0, @ 11.2 GiB, K=128, 97.3% hit]`.
- DFlash-2 (`32K`): `174.6 tok/s` (`3.85 tok/step`) `[measured capped-B70, v0.6.0, @ 11.2 GiB, K=104]`.
- `128K` with `--kv-quant int8`: `97.7 tok/s` (`+920` extra MoE slots vs BF16 KV, `ndiff=0`) `[measured capped-B70, v0.6.0, @ 11.2 GiB]`.
- `8K` prefill (prefix cache off, T3 layer-major automatic): `3,538 tok/s` (`1.91×` vs chunk-major, `-65.5%` H2D) `[measured capped-B70, v0.6.0]`.

### C. `1× Intel Arc Pro B50` (`16 GB` VRAM, `224 GB/s`, `bmg_g21`, 70W LP) — Native Community Verified (`@VisorDTE`, `@arryndoestech`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` + `1207` MTP `K=2` (`64K` BF16 KV measured natively; `128K` INT8 KV configured in PR `#58`), `Gemma-4 12B Dense`, `Gemma-4-26B-A4B`.
- **Copy-paste launch (`Qwen4-35B-A3B-XeBit4.3` + `1207` MTP `K=2`, `128K` INT8 KV, full RAM mirror):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin \
    --moe-cache-slots auto --moe-host-gb 14 --mtp-k 2 \
    --kv-quant int8 --max-seq 131072 --port 8000
  ```
- **What to expect:**
  - `Qwen4-35B-A3B-XeBit4.3`: **`104.5 tok/s`** (`K=187`, `97.8%` hit, `ndiff=0`) `[measured capped-B70, v0.6.0, @ 15.0 GiB]`. Note: Pro B50 has narrower memory bandwidth (`224 GB/s`) than B580/B60 (`456 GB/s`) / B70 (`608 GB/s`), so native decode is bandwidth-proportional (`~40–50 tok/s` plain, `~65–85 tok/s` speculative `[derived bmg_g21 from v0.6.0 capped-B70]`) while holding far larger context and higher VRAM hit rates.
  - **First native B50 receipt `[measured native B50]`** (`@VisorDTE`, Issue #40, `v0.6.0`). Measured launch (`64K` BF16 KV, `LM4` PLE table streamed from NVMe):
    ```bash
    xe-serve serve \
      --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
      --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin \
      --moe-cache-slots auto --moe-host-gb 12 --max-seq 65536 --no-vision --no-mtp --port 8000
    ```
    - **Synthetic sweep** (`v0.6.0`, native B50 `#40`; single request, greedy, `64–128` new tokens; `prefill / decode tok/s`): `421` -> `320.5 / 33.9` (prefill includes one-time first-request warmup) · `1,534` -> `1,023.3 / 43.6` · `5,970` -> `1,797.5 / 39.6` · `23,728` -> `1,714.1 / 39.3` · `42,957` -> `1,634.3 / 42.5` · `63,851` -> `1,603.5 / 41.7`. Setting that first row aside, decode holds at **`39.3–43.6 tok/s`** and prefill at **`1,603–1,797 tok/s`** from `6K` to `64K` prompts (**`41.7 tok/s`** decode at `64K`).
    - **Real workload** (`v0.6.0`, native B50 `#40`; `82` requests from an accounting/RAG extraction job; avg `19,345`-token prompt, `124`-token output, `84.9%` prefix-cache reuse): **`42.3 tok/s`** decode, **`608 tok/s`** real prefill (**`4,017 tok/s`** effective with the prefix cache), **`7.8 s`** per request on average (`71` of `82` requests hit the cache).
    - **Residency lines:** `K=190 of 256 slots/layer × 40 layers` (`10.06 GiB` VRAM), **`12.09 GiB` pinned host**, Tier-3 `O_DIRECT`; `device total 14.06 GiB of 15.13 GiB`; PLE `LM4_GLOBAL_ROW128, 9.54 GiB, residency=nvme, o_direct=yes`. Load `24.96 s`, health in ~`35 s` (warm page cache).
    - **`--moe-host-gb` is the decisive knob on this card.** `12 GiB` vs `8 GiB` (`v0.6.0`, native B50 `#40`): decode `41.5–42.2` vs `34.2 tok/s`, cold prefill `702–847` vs `128–256 tok/s`, and a prefill-heavy 7-case run took `164.5–195.7 s` vs `361.0 s` (about **`2.2×`**). Raise to `--moe-host-gb 14` (or leave `auto` on `32+ GB` RAM hosts) to hold every routed expert of `XeBit4.3` (`~13.55 GiB`) in pinned host RAM and remove Tier-3 expert reads entirely.
  - **Native B50 `1207` MTP + Vision receipt `[measured native B50]`** (`@arryndoestech`, post-`v0.9.0` PR `#58` branch, `Qwen4-35B-A3B-XeBit4.3`, `--moe-cache-slots auto --moe-host-gb auto --kv-quant int8 --max-seq 131072 --vision ... --mtp-k 2`): **`77.9 tok/s`** with `1207` MTP `K=2` + Vision vs **`51.4 tok/s`** plain (`+51.6%`, `ndiff = 0`, verified across `3k–88k` char prompts followed by image requests). The `131072` token context was configured but not filled end-to-end in this receipt, and the measurement is not a tagged-release run.

### D. `1× Intel Arc Pro B60` (`24 GB` VRAM, `456 GB/s`, `bmg_g21`) — Native Community Verified (`@jds1-ai`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.3` or `XeBit4.9` and `Gemma-4-26B-A4B` fit **100% VRAM-resident** (no `--moe-cache-slots` needed).
- **Copy-paste launch (`XeBit4.3` + `1207` MTP `K=3` + zero-stall layer-sliced prefill):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2 \
    --kv-quant int8 --max-seq 131072 --port 8000
  ```
- **Copy-paste launch (`XeBit4.3` + DFlash-2 `K=7`):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --dflash --dflash-k 7 --max-concurrent 2 --prefill-layer-slice 2 \
    --kv-quant int8 --max-seq 131072 --port 8000
  ```
- **What to expect (`[measured native B60]` by `@jds1-ai`, Issues `#3` & `#59`):**
  - **`v0.9.0` `XeBit4.3` + `1207` MTP `K=3` (`#59`, 4 exllamav3 prompts, 512 greedy tok, rp0 2400 MHz):** **`98.9 tok/s`** median plain -> **`147.7–152.1 tok/s`** median with `1207` MTP `K=3` (**`198.5 tok/s`** on `id_code`, `+18.5%` over old MTP head).
  - **`v0.4.2` DFlash-2 (`#3`):** **`170 tok/s`** DFlash-2.

### D2. `1× Intel Arc Pro B65` (`32 GB` VRAM, `608 GB/s`, `bmg_g31`, `0xe222`, `200 W`) — Native Community Verified (`@timnevits`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.9` or `XeBit6.1` Ultra (100% resident) + DFlash-2 / `1207` MTP, `1M` single-card via `--kv-quant k8v4`, `Gemma-4-26B-A4B`, `Qwen3.8-Flash-Next-XeBit3` (via `--moe-cache-slots auto`).
- **Copy-paste launch (`XeBit4.9` + `1207` MTP `K=3` + zero-stall layer-sliced prefill):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.9 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2 \
    --kv-quant int8 --max-seq 262144 --port 8000
  ```
- **What to expect (`[measured native B65]` by `@timnevits`, Issues `#36` & `#55`):**
  - **`v0.13.0` `XeBit4.9` + `1207` MTP (`K=3`, INT8 KV, prefix cache disabled):** at `C=4`, **`218.5 / 149.1 / 140.5 tok/s` aggregate** from short / 8.2K / 32.8K populated prompts, with **`36/36`** HTTP replies matching their one-slot target-only references (visible and reasoning output, completion length, and finish reason). The four-slot run peaked at **`21.88 GiB`** sampled VRAM. At `C=2`, the same inputs reached **`193.9 / 154.8 / 141.6 tok/s` aggregate**, with **`36/36`** replies matching. At 32.8K, median cold TTFT was **`11.61 s`** at `C=2` and **`24.00 s`** at `C=4`. Each request generated up to 256 tokens. The aggregate window runs from the first output on any stream through the last output on any stream and can include other requests' prompt work.
  - **`v0.13.0` `XeBit4.9` + DFlash-2 (`K=7`, `C=2`, INT8 KV):** **`20/20`** concurrent HTTP replies matched their solo references in visible output, reasoning output, and completion length, across 8K, 16K, 32K and 128K prompts. Both copies matched in all five identical-input pairs. [Parity and measured throughput, Issue #83](https://github.com/SergiioB/xe-serve/issues/83#issuecomment-7571757215)
  - **`v0.13.0` `XeBit4.9` + ManifoldKV (`C=2`, 16 GiB host prefix cache):** two populated 262,144-token chats with exact structured retrieval in each format. Manifold 4-bit peaked at **`22.94 GiB`** VRAM and restored through first token in **`0.369–0.868 s`**. Manifold 5-bit peaked at **`23.63 GiB`** with **`0.515–0.860 s`** restores. Both formats hit RAM snapshots on both post-displacement requests. [Run and correctness details, PR #80](https://github.com/SergiioB/xe-serve/pull/80#issuecomment-7571758654)
  - **`v0.9.0` `XeBit4.9` (`#55`, real-text prompts, 256 greedy tok, unified paged KV):**
    - Serial decode (`v0.9.0`, `#55`): **`118.6 tok/s`** (`0K`) · **`112.0`** (`8.2K`, `4,344 tok/s` prefill) · **`109.4`** (`32.8K`, `3,736` prefill) · **`100.8 tok/s`** (`131K`, `3,212` prefill).
    - `1207` MTP with `K=3` configured (`v0.9.0`, `#55`): **`169.5 tok/s`** (`C=1` short) · **`165.4`** (`8.2K`) · **`156.4`** (`32.8K`) · **`136.0`** (`131K`) · **`192.6 agg`** (`C=2`) · **`273.5 agg`** (`C=4`, `76.3/user`, `20.98 GiB` peak VRAM, `12/12` exact vs serial). The stock v0.9.0 scheduler capped verification at eight rows, allowing one draft per slot when all four slots were drafting. The same launch setting on v0.13.0 allows three drafts per slot within 16 rows.
    - Priority preemption (`#25`): short TTFT arriving `200 ms` into `28.7K` cold prefill dropped **`778 ms -> 252 ms`**.
    - Dual `124K` DFlash-2 INT8-KV chats (`#50`, 4 GiB cache): `4/4` follow-up hits in **`0.73–1.52 s`** (`23.82 GiB` peak VRAM, byte-identical); alternating two `256K` BF16 chats (16 GiB cache): `4/4` hits in **`0.82–0.84 s`**.
  - **`v0.6.0` baseline (`#36`):** `XeBit4.3` uncapped `97.7` (`8K`) / `92.0` (`32K`); `Gemma-4-26B-A4B` uncapped `73.2` (`2K`) / `67.8` (`8K`).

### E. `1× Intel Arc Pro B70` (`32 GB` VRAM, `608 GB/s`, `bmg_g31`, `230 W`)
- **Best models:** `Qwen4-35B-A3B-XeBit4.9` (default) or `XeBit6.1` Ultra + DFlash-2 (`C=1..16` swarm) or `1207` MTP (`C=1..4`), **`1M` single-card context (`--kv-quant k8v4`)**, exact `C=32` multi-slot batch serving, `Looped-Qwen4-35B-A3B`, `Gemma-4-26B-A4B`.
- **Copy-paste launch 1 — Daily driver (`XeBit4.9` + `C=16` DFlash-2 Swarm + zero-stall prefill + BF16 GDN `S_state` + Tier-3 NVMe spillover):**
  ```bash
  XE_GDN_SSTATE=bf16 xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.9 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --dflash /path/to/Qwen4-35B-A3B-Dflash2 --dflash-k 7 \
    --max-concurrent 16 --kv-quant int8 --max-seq 262144 \
    --prefill-layer-slice 2 \
    --prefix-cache-nvme-dir /path/to/nvme/prefix-cache --prefix-cache-nvme-gb 64 \
    --no-vision --port 8000
  ```
- **Copy-paste launch 2 — Full `1M` (`1,048,576`) single-card context (`--kv-quant k8v4` native XMX prefill):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.9 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1 --port 8000
  ```
- **Copy-paste launch 3 — Exact `C=32` high-concurrency batch serving (`536.1 tok/s` real sampling `T=1.0, P=0.95, K=20`, `32/32` greedy `ndiff = 0`):**
  ```bash
  XE_GDN_SSTATE=bf16 xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.9 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --max-concurrent 32 --kv-quant int8 --prefill-layer-slice 2 --no-mtp --no-vision --port 8000
  ```
- **Copy-paste launch 4 — `Looped-Qwen4`, `C=4` concurrent serving:**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
    --loop /path/to/Looped-Qwen4-35B-A3B --loop-depth 2 --max-concurrent 4 --port 8000
  ```
- **What to expect (`[measured B70]`, `xe-serve v0.14.0`, `XeBit4.9`):**
  - **`1M` single-card `k8v4` (`1,048,576` tokens in `30.30 GiB` VRAM):** native XMX prefill **`10,260.7 tok/s`** (`8K`, `4.07×`), **`9,916.7 tok/s`** (`32K`, `4.11×`), **`9,365.7 tok/s`** (`64K`, `3.95×`); `120.91` serial / `165.58–165.97` MTP-K2 decode @ `8K` (`exact = True`, `P-dec kl_p99 = 0.2066 < int8 0.2198`, `NC2` rejected).
  - **Real model-card sampling (`T=1.0, P=0.95, K=20, seed=42`, `v0.13.0 -> v0.14.0`):** **`132.09 tok/s`** serial (`+2.44%`) · **`174.85 tok/s`** MTP-K2 · **`183.54 tok/s`** DFlash-2 `K=7` (`+7.46%`) · **`515.18 tok/s`** `C=16` plain XMX (`+13.68%` vs `v0.13.0` `453.20`) · **`536.14 tok/s`** `C=32` plain XMX (`+12.06%` vs `v0.13.0` `478.42`) · **`329.72 tok/s`** `C=16` DFlash-2 swarm (`+16.55%` vs `v0.13.0` `C=4` cap `282.89`; greedy parity verified `ndiff = 0` at `C=1/8/16/32`).
  - **Zero-stall Layer-Sliced Prefill (`--prefill-layer-slice 2`, `exact = True`):** `8K` release-bench stall **`p99 TBT` `118.5 -> 12.8 ms`** (**`9.25×` lower**), worst stall **`280.5 -> 18.4 ms`** (**`15.2×` lower**); `10K` `--prefill-chunk 4096` receipt: `p95 89.5 -> 12.1 ms`, **`p99 136.2 -> 15.2 ms` (`9.0×` lower)**, worst `253.7 -> 71.7 ms`.
  - **Tier-3 NVMe `XEP3 v1` Prefix Spillover (`--prefix-cache-mb 1024`, `io=direct`, `exact = True`):** alternating two `61K` sessions drops return E2E from `7,848.9 ms` (`0` cached) to **`2,521.1 ms`** (`61,184/61,236` cached = `99.92%`, **`3.11×`**); `9.6K` tight-RAM sessions drop `1,430.6 -> 842.5 ms` (**`1.70×`**).
  - **Opt-in BF16 GDN `S_state` (`XE_GDN_SSTATE=bf16`):** **`30 MiB/slot`** (`2.0×` less vs `60 MiB` FP32: `-480 MiB` @ `C=16`, `-960 MiB` @ `C=32`), **`+5.1%`** decode @ `65K` (`115.16 -> 120.98 tok/s`), `4/4` depths exact (`4K/16K/32K/65K`), `P-dec KL=0.0154, p99=0.0950, top5=99.0%`.
  - **Historical `v0.10.0` / `v0.6.0` B70 receipts (not re-measured in `v0.14.0`):** `XeBit4.9` BF16/INT8 prefill `11,850.5 tok/s` (`8K`) / `10,782.7` (`32K`) / `8,789.3` (`128K` INT8); `XeBit4.3` `9,721.7` `8K` prefill, `125.9` serial (`17.65 GiB`); `Looped-Qwen4` (`v0.6.0`) `126.6 tok/s` (`T=2, C=4`) / `104.0` (`T=3, C=4`).

### E2. `2× Intel Arc Pro B50 / B60 / B70` (`--tp 2`, `32–64 GB` VRAM)
- **Best models:** `XeBit4.9` (`2× B50`, `256K` fit), `XeBit6.1` Ultra (`2× B60` `768K` / `2× B70` `1M + Vision` fit), `XeBit8.6` Max (`2× B60` `256K` / `2× B70` `896K` fit).
- **Copy-paste launch (`2× B70` `TP=2` + opt-in INT8 prefill collectives + DFlash-2 or `1207` MTP):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit6.1 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --tp 2 --tp-collective-dtype int8 \
    --dflash /path/to/Qwen4-35B-A3B-Dflash2 --dflash-k 7 \
    --max-seq 1048576 --port 8000
  ```
  *(Swap `--dflash ...` for `--max-concurrent 4 --mtp-k 3` for concurrent multi-user `1207` MTP serving.)*
- **What to expect:**
  - **`[measured 2× B70, v0.14.0]` INT8 prefill collectives (`--tp-collective-dtype int8`, `M > 32` prefill only; `M <= 32` hard-forced exact BF16, cross-exact `bf16 == int8`, `XeBit4.9`):**
    - P2P `11.1K`: `12,020.7 -> 13,145.3 tok/s` (**`+9.36%`**)
    - P2P `16.7K`: `13,044.6 -> 13,898.5 tok/s` (**`+6.55%`**)
    - Host-USM `11.1K`: `11,433.0 -> 13,065.5 tok/s` (**`+14.28%`**)
  - **`[measured 2× B70, v0.8.1]` decode:** `143 tok/s` serial · **`256.0 tok/s`** `1207` MTP `K=3` · **`222–315 tok/s`** DFlash-2.
  - **`[measured native 2× B60, v0.4.2, #3]`:** `126–142 tok/s` serial / `211–220 tok/s` DFlash-2.

### F. `16 GB Host RAM` PCs (Any `10–16 GB` Arc Card + NVMe)
- When `MemAvailable` cannot hold the full routed-expert set, `xe-serve` automatically activates **3-tier `VRAM -> RAM -> NVMe`** with zero-bounce `zexDriverImportExternalPointer` + `O_DIRECT` (verify `[MoE-Tier] ... io=direct` in startup log).
- Pair `--moe-host-gb 4` and the `9.54 GiB` `LM4` PLE table with **`v0.14.0` Tier-3 NVMe `XEP3 v1` prefix spillover** (`--prefix-cache-nvme-dir`) so multi-session chats stay cached on NVMe instead of burning host RAM:
  ```bash
  xe-serve serve \
    --model /path/to/Qwen4-35B-A3B-XeBit4.3 \
    --ngram-table /path/to/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin \
    --moe-cache-slots auto --moe-host-gb 4 --kv-quant int8 --max-seq 32768 \
    --prefix-cache-mb 1024 \
    --prefix-cache-nvme-dir /path/to/nvme/prefix-cache --prefix-cache-nvme-gb 32 \
    --no-vision --no-mtp --port 8000
  ```
- **What to expect:**
  - **`[measured capped-B70, v0.6.0, @ 9.2 GiB + 4 GiB RAM + NVMe]`:** **`66.6 tok/s`** (`code64`) to **`93.1 tok/s`** (`p2k`, `98.7%` hit), **`1,055 tok/s`** 8K prefill (`2.02×` vs chunk-major, `ndiff = 0`). Ensure the model and NVMe cache directories live on a fast local NVMe (not a slow HDD/network mount).
  - **`[measured B70, v0.14.0]` Tier-3 NVMe `XEP3 v1` spillover (`--prefix-cache-mb 1024`, `io=direct`, `exact = True`):** `61K` alternating-session return **`7,848.9 -> 2,521.1 ms` (`3.11×`)**; `9.6K` tight-RAM return **`1,430.6 -> 842.5 ms` (`1.70×`)** at zero extra host RAM.

---

### G. Running `Qwen3.8-Flash-Next (180B, XeBit3)` Across Every Card Tier

Checkpoint: [`SergiioB/Qwen3.8-Flash-Next-XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-Flash-Next-XeBit3) (`77.03 GiB` total: `53.2 GiB` GPU decoder + `23.8 GiB` NVMe PLE). **Native Vision (`out_hidden_size=2560`, `856.3 MiB` on stage 0) works out of the box** (`64.3 tok/s` decode, `1,384–1,848 tok/s` prefill, measured `2× B70` `bmg_g31`, `v0.7.1`). Add `--no-vision` only if you want to reclaim `~0.85 GiB` VRAM for full `256K` BF16 KV or tight low-VRAM caps.

- **`2× Intel Arc Pro B70` (`64 GB` VRAM, 100% resident up to full `256K`):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen3.8-Flash-Next-XeBit3 \
    --pp auto --devices all --max-seq 262144 --no-vision --port 8000
  ```
  `[measured B70, v0.7.0]`: **`70.89 tok/s`** (`0K`) -> **`61.96`** (`2K`) -> **`60.80`** (`8K`) -> **`60.11`** (`32K`) -> **`57.42`** (`64K`) -> **`53.87`** (`128K`) -> **`44.00 tok/s`** (`256K MAX` BF16 KV, `28.45 / 28.98 GiB`); prefill **`1,476–2,286 tok/s`** (`1,831.6 tok/s` at `256K`). With `--kv-quant int8` at `256K`: `42.97 tok/s`, `26.97 / 27.51 GiB`, **`ndiff = 0 / 64`** vs BF16.
- **`1× Intel Arc Pro B70` (`32 GB` VRAM, 3-tier `VRAM -> RAM -> NVMe`):**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen3.8-Flash-Next-XeBit3 \
    --moe-cache-slots auto --moe-host-gb 28 --max-seq 32768 --no-vision --port 8000
  ```
  `[measured B70, v0.7.0]`: **`30.15 tok/s`** (`2K`, `98.1%` hit), **`15.85 tok/s`** (`8K`, `89.3%` hit), **`14.40 tok/s`** (`0K`, `93.3%` hit), all **`ndiff = 0`** vs `2× B70`. Also fits full `max_seq = 262144` (`14.57 tok/s` at `8K` BF16 KV `ndiff = 0`, or `8.79 tok/s` at `32K` INT8 KV).
- **`1× Arc B570 (10 GB) / B580 (12 GB) / Pro B50 (16 GB)` + `16 GB RAM` PC:**
  ```bash
  xe-serve serve \
    --model /path/to/Qwen3.8-Flash-Next-XeBit3 \
    --moe-cache-slots auto --moe-host-gb 4 --max-seq 4096 --no-vision --port 8000
  ```
  `[fit-verified, v0.7.0]` via B70 `--vram-cap` (`9.2 / 11.2 / 15.0 GiB` + `4 GiB` RAM): `63.0–86.0%` GPU cache hit, **`ndiff = 0 / 64`** vs `2× B70` resident. Native `bmg_g21` tok/s: **Needs native test** (please submit via the form below!).

---

### H. `Gemma-4 12B Dense (XeBit4)` + DFlash

Uses **`8.82 GiB`** of VRAM (`7.96 GiB` model + `0.86 GiB` drafter) at `32K` context, measured on a B70 (`bmg_g31`) in `v0.8.0`. That is under the capacity of every card from the `10 GB` B570 up to the `32 GB` B65/B70.

Make the checkpoint with `tools/quantize_gemma4_12b_xebit4.py` (supports `--gptq --calib-dir` and `manifest_schema: 2` in `v0.14.0`; base steps in [`AGENT-UPGRADE-v0.8.0.md`](AGENT-UPGRADE-v0.8.0.md), Section 3), then:

```bash
# With DFlash K=4 drafter (best single-turn throughput):
xe-serve serve \
  --model /path/to/gemma-4-12B-it-XeBit4 \
  --dflash /path/to/gemma4-12B-it-DFlash --dflash-k 4 \
  --max-seq 32768 --kv-dtype bf16-shared --port 8000

# Standalone without drafter (v0.14.0 enables Tier-2 COW host prefix cache automatically: 4.96x faster 4.8K restore):
xe-serve serve \
  --model /path/to/gemma-4-12B-it-XeBit4 \
  --max-seq 32768 --kv-dtype bf16-shared --port 8000
```

- **`[measured B70, v0.8.0]`** (OpenCL 512-token prompt): `53.9 tok/s` serial, `77.3 tok/s` DFlash `K=4`; greedy `ndiff = 0` (`3/3` short/medium prompts × `256` tokens at `K=7/4/1`, plus live sliding-window wrap past `2,048` tokens at `2,119`, `2,738`, and `4,784` prompt tokens).
- **`[measured B70, v0.14.0]` Tier-2 COW Prefix Cache (default ON without a drafter):** post-Tier-1-eviction `4,774`-token serve restore drops **`3,542.1 -> 714.3 ms`** (**`4.96×`**, `4,773/4,774` cached, `exact = True`). Disable with `XE_GEMMA4_PREFIX_CACHE=0` or `--no-prefix-cache`.
- **`[measured B70, v0.14.0]` DSpine `B=16` single-pass `m16` projections (default ON):** cuts INT8-KV `B=16` draft latency **`6.49 -> 5.68 ms`** (`-12.5%`, faster than `B=5` `5.85 ms`, `exact = True`). Note that on Gemma-4 12B, `B=8` (`K=4`) still wins end-to-end on chat prompts because dense target verify scales `~2.2×` at `M=8`.
- **Opt-in `XE_G4DF_BATCH_VERIFY=1` (`v0.8.0`, measured B70):** `104.4 tok/s` sampled (`T=0.7`), `125.5 tok/s` greedy. Bit-exact parity is not verified on this path.
- **Native coverage:** B580 has the Issue `#49` receipt in Section B. B570, Pro B50, Pro B60, and B65 still need native speed/fit tests. The B570 has the least headroom, so keep the display off that card (Section 1, item 4).

---

## 3. Agent Quick-Reference Flags (`v0.14.0`)

| Goal | Exact Flags / Env | Notes |
|---|---|---|
| **`1M` single-card Qwen4 context (`v0.14.0`)** | `--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1` | Fits `1,048,576` tokens in `30.30 GiB` on `1× B70` with native XMX prefill (`11,051 -> 6,770 tok/s` across `4K->256K`, live to `505K`); `--tp 1 --pp 1` text-only |
| **Tier-3 NVMe `XEP3 v1` prefix spillover (`v0.14.0`)** | `--prefix-cache-nvme-dir <dir> --prefix-cache-nvme-gb 64` | Opt-in `O_DIRECT` + dual CRC32C NVMe tier (`3.11×` `61K` return at `0` extra RAM, `exact = True`); default OFF |
| **Zero-stall Layer-Sliced Prefill (`v0.14.0`)** | `--prefill-layer-slice 2` | Single-GPU Qwen4 yields every `N` layers (`1..40`): **`9.25×` lower `p99 TBT`** (`118.5 -> 12.8 ms`), worst stall `15.2×` lower (`exact = True`) |
| **`C=16` DFlash-2 Swarm (`v0.14.0`)** | `--dflash <dir> --dflash-k 7 --max-concurrent 16 --kv-quant int8` | Row-budgeted `C=1..16` DFlash-2 scheduler (**`329.7 tok/s`** agg under real sampling on `1× B70`, `+16.6%` vs `v0.13.0` `C=4` cap, greedy `ndiff = 0`); independent drafter graph replay stays active on `10–16 GB` MoE-cache cards |
| **Exact `C=32` continuous batching (`v0.14.0`)** | `--max-concurrent 32 --kv-quant int8` | Pointer-table XMX multi-slot decode (`qwen4_ms_attn_gqa_xmx_d256_s1`): **`536.1 tok/s`** `C=32` (`+12.1%`) / **`515.2`** `C=16` (`+13.7%`) under real sampling (`32/32` greedy `ndiff = 0` vs `C=1`) |
| **Halve Qwen4 GDN recurrent state VRAM (`v0.14.0`, opt-in)** | `XE_GDN_SSTATE=bf16` | `60 -> 30 MiB/slot` (`-480 MiB` @ `C=16`, `-960 MiB` @ `C=32`), `+5.1%` decode @ `65K`, `4/4` depths exact |
| **Faster `TP=2` prefill collectives (`v0.14.0`, opt-in)** | `--tp 2 --tp-collective-dtype int8` | `1.94×` less interconnect traffic on `M > 32` prefill (`+9.36%` P2P / `+14.28%` Host-USM on `2× B70`, cross-exact; `M <= 32` stays exact BF16) |
| **Agentic Turbo structured jump-forward (`v0.14.0`, opt-in)** | `XE_STRUCTURED_SPEC=1` | Exact jump-forward over grammar-forced token runs with exact RNG sync (`1.013×` on JSON schema, `exact = True`) |
| **Llama / Qwen dense INT8 KV (`v0.14.0`)** | `--kv-quant int8` | `2.0×` KV VRAM reduction on `d128` Llama/Qwen dense models (`XE_LLAMA_KV_INT8=0` rollback) |
| **Before / after upgrade benchmark (`v0.14.0`)** | `python3 tools/xe_release_bench.py run ...` | Measures real model-card sampling (`T=1.0, P=0.95, K=20, seed=42`), `p99 TBT`, and VRAM/capacity before and after upgrading |
| **Packed 4-bit QSA KV cache (`v0.10.0`)** | `--kv-quant int4` | `~3.4–3.6×` KV VRAM compression vs BF16 (`qwen4_kv_int4` / `_decode128`, `0 B` spill) |
| **Max prefill throughput on 32 GB cards (`v0.10.0`)** | `--prefill-chunk 8192` | Auto-upgrades to `4096` when `>= 3.5 GiB` VRAM headroom; `8192` reaches `11,850.5 tok/s` (`8K` BF16/INT8) on `1× B70` |
| **Drop-in `1207` MTP head upgrade (`v0.8.1+`)** | `--mtp-weights <file.safetensors> --mtp-k 3` | Standalone `440.9 MiB` upgrade for existing Qwen4 XeBit checkpoints (`SergiioB/Qwen4-35B-A3B-PLE`); fresh HF downloads already bundle it |
| **Zero-config multi-GPU topology** | `--pp auto --devices all` | Picks minimum resident cards or auto-enables 3-tier offload |
| **Explicit pipeline parallelism** | `--pp <N> [--pp-split i,j,...]` | P2P hop (`~9.5 us` `M=1`, `v0.7.0`, measured B70) with pinned-host fallback |
| **Keep short requests snappy during long prefill** | `--decode-steps-per-prefill <N>` | Interleaves decode steps per prefill chunk in `--serve` (combine with `--prefill-layer-slice 2` on `1×` Qwen4) |
| **Low-VRAM auto MoE cache (`10–16 GB` cards)** | `--moe-cache-slots auto` | Global cross-layer LRU default + auto `--kv-quant int8`; bit-exact (`ndiff=0`); opt-in `XE_MOE_ROUTE_OVERLAP=1` overlaps shared expert with router D2H |
| **Cap host RAM usage (`16 GB` PCs)** | `--moe-host-gb <GiB\|auto>` | Enables Tier-3 NVMe offload (`O_DIRECT` when 4 KiB-aligned) |
| **Long context (`64K–256K`) VRAM savings** | `--kv-quant int8` | `~2×` KV compression on Qwen4 / Flash-Next / Qwen3 hybrid / Llama dense |
| **Run `Qwen3.8-Flash-Next (180B)` multimodal** | `--pp auto --devices all --max-seq 131072` | Native `out_hidden_size=2560` vision auto-loads (add `--no-vision` to save `~0.85 GiB` for `256K` BF16 KV) |
| **Hard cap thinking tokens (RFC #24)** | `--thinking-token-budget <N>` | Forces `</think>` after `N` reasoning tokens (`0` disables, `-1` unlimited); works in Serial, MTP, DFlash-2, and HTTP APIs |
| **Run via official GHCR container** | `ghcr.io/sergiiob/xe-serve:v0.14.0` | `--device /dev/dri --group-add $(stat -c %g /dev/dri/renderD128) --ulimit memlock=-1:-1` |
| **Speculative decode boost (`Gemma-4 12B Dense`)** | `--dflash <dir> --dflash-k 4` | Drafter directory is required; `XE_G4DF_BATCH_VERIFY=1` is faster but not verified bit-exact |
| **Looped-Qwen4 concurrent serving** | `--loop [dir] --loop-depth 2\|3 --max-concurrent 4` | Rejects `--tp > 1` and `--prefill-layer-slice` fail-closed |
| **Opt-in RRIP-FP cache policy** | `--moe-cache-policy rrip` | Measured higher decode H2D on real text at `160` slots/layer; `global` remains default (Section 3A) |
| **Rollback toggles (`v0.14.0` diagnostics)** | `XE_ATTN_XMX=0`, `XE_K8V4_XMX_PREFILL=0`, `XE_DF_M16_PROJ=0`, `XE_GEMMA4_PREFIX_CACHE=0`, `XE_INK2_DEC128=0`, `XE_LLAMA_KV_INT8=0` | Diagnostic A/B rollback switches for `v0.14.0` default-ON paths; not recommended defaults |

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

If you run `xe-serve v0.14.0` on a real **Arc B570, B580, Pro B50, Pro B60, Pro B65**, multi-GPU setup, or **16 GB RAM PC**, please share your `tools/xe_release_bench.py` report (or real-text prefill/decode speeds across `0K`, `2K`, `8K`, `32K` plus `[MoE-Cache]` / `[MoE-Tier]` startup lines). Use real-text prompts, not `--bench-depth` (see Section B):

- **Submit via Issue Form:** https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml
- **Or open a PR** updating this guide using the repository PR template (`.github/pull_request_template.md`).

All verified submissions are credited by GitHub handle.
