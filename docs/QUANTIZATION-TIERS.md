# XeBit Quantization Tiers & Intel Arc Battlemage Picker (`B570` to `4× B70`)

`xe-serve` has **4 verified, one-variable Qwen4-35B-A3B tiers** (`Compact → Standard → Ultra → Max`), all sharing **one** host/NVMe PLE table ([`SergiioB/Qwen4-35B-A3B-PLE`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE)) and bundling `qwen4_vision.safetensors` (`851.8 MiB`) inside every checkpoint. The tiers and their quality numbers date from `v0.5.0`.

> **Upgrading?** See [`docs/AGENT-UPGRADE-v0.13.0.md`](AGENT-UPGRADE-v0.13.0.md). Native speeds per card are in [`docs/HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md). The `v0.5.0` quiet-host `n=3` speed tables live in [`docs/BENCHMARKS.md`](BENCHMARKS.md). To reproduce or build these checkpoints yourself from upstream BF16, see **[`docs/QUANTIZING-MODELS.md`](QUANTIZING-MODELS.md)** and [`tools/`](../tools/).

---

## 1. Full Intel Arc Battlemage GPU Matrix (`--vram-cap` Fits vs Native Receipts)

| GPU Configuration | VRAM & Bus | Arch | Recommended Qwen4 Tier | Max Context Fit / Receipt Boundary (BF16 KV) | Notes |
|---|---|---|---:|---|---|
| **1× Arc B570** | `10 GB` · `380 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** (`--moe-cache-slots auto`) | `32K` | `32K` fit-verified (`v0.6.0`, capped B70); `64K–128K` is fit-derived/unverified; pair **2× B570** for experimental `XeBit3` (~110K) |
| **1× Arc B580** | `12 GB` · `456 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** (`--moe-cache-slots auto`) | `32K` (`128K` with `--kv-quant int8`) | Native receipt (`v0.6.0`, `#43`): `68–72 tok/s` decode up to `32K` |
| **2× Arc B580 (`--tp 2`)** | `24 GB` · `2× 456 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** (`--no-mtp`) | **`128K`** | Verified fail-closed via `--vram-cap 11.2` per GPU |
| **1× Arc Pro B50** | `16 GB` · `224 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** (`--moe-cache-slots auto`) | `64K` | Native receipt (`v0.6.0`, `#40`): `39.3–43.6 tok/s` decode from `1.5K` to `64K` |
| **2× Arc Pro B50 (`--tp 2`)** | `32 GB` · `2× 224 GB/s` | `bmg_g21` | **`XeBit4.9` Standard** | **`256K`** (`320K` Compact) | `v0.5.0` `--vram-cap 15.0` per-GPU fit calculation, not a full-context speed receipt |
| **1× Arc Pro B60** | `24 GB` · `456 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** / **`XeBit4.9` Standard** | **`224K`** (`256K --no-mtp`) / **`112K`** (`128K` headless / `144K --no-mtp`) | `v0.5.0` `--vram-cap 23.0` / `23.5` fit calculations; live B60 speed receipts are `v0.4.2`/`v0.9.0` (`#3`/`#59`) and do not establish these max windows |
| **1× Arc Pro B65** | `32 GB` · `608 GB/s` | `bmg_g31` | **`XeBit4.9` Standard** (or `4.3` / `6.1`) | **`384K`** (`336K` Vision) · `448K` Compact · `192K–224K` Ultra | Large windows are `v0.5.0` fit calculations; measured B65 receipts are `v0.6.0`/`v0.9.0` (`#36`/`#55`), with `131K` decode in `#55` |
| **1× Arc Pro B70** | `32 GB` · `608 GB/s` | `bmg_g31` | **`XeBit4.9` Standard** (or `4.3` / `6.1`) | **`384K`** (`336K` Vision) · `448K` Compact · `192K–224K` Ultra | Large windows are `v0.5.0` fit calculations; measured B70 receipts reach `128K` prefill in `v0.10.0` |
| **2× Arc Pro B60 (`--tp 2`)** | `48 GB` · `2× 456 GB/s` | `bmg_g21` | **`XeBit6.1` Ultra** / **`XeBit4.9` Standard** | **`768K`** Ultra · **`960K`** Standard · `256K` Max | Large windows are `v0.5.0` fit calculations; live `2× B60` speed receipts are `v0.4.2` (`#3`) at shorter context |
| **2× Arc Pro B65 / B70 (`--tp 2`)** | `64 GB` · `2× 608 GB/s` | `bmg_g31` | **`XeBit6.1` Ultra** (`1M+Vis`) / **`XeBit8.6` Max** (`896K`) | **`1M + Vision`** Ultra · **`896K`** Max | `1M + Vision`/`896K` are `v0.5.0` fit calculations, not full-context speed receipts; Max puts all 256 experts in INT8 |

---

## 2. Final 4-Tier Lineup (`Qwen4-35B-A3B`, Runtime-Faithful Eval vs BF16)

All quality metrics below were measured directly from `xe-serve v0.5.0 --eval-seq-logits` on **`n = 2,048 (4×512 windows)` per domain** (`4,096` tokens total across WikiText-2 + Code) against the unquantized **BF16 gold reference**, using the default **lossless W8A16 VNNI Hyper-Connections** and **per-row W8A16 `lm_head`** (`0` extra VRAM, `-84%` RMSE vs W8A8 `actq8`, `100%` DFlash-2 compatible; legacy `--bf16-head` and `--bf16-hc` flags remain available).

| Tier | Rung | Eff. bpw | Disk / Weight VRAM (`12K` Alloc) | Recipe (0-Spill Native Xe2) | WT2 Mean KL ↓ | WT2 Top-1 / 5 / 10 | Code Mean KL ↓ | Code Top-1 / 5 / 10 |
|---|---|---:|---:|---|---:|---|---:|---|
| **`XeBit4.3`** | Compact | `4.293` | `17.5 / 16.24 GiB` (`16.98 GiB`) | W8A16 INT8 dense+shared, XeBit3 MoE `gate_up`, XeBit4 MoE `down_proj` | `0.11106` | `85.99% / 98.93% / 99.56%` | `0.18396` | `90.82% / 98.73% / 99.37%` |
| **`XeBit4.9`** | **Standard** *(Default)* | `4.906` | `20.0 / 18.74 GiB` (`19.48 GiB`) | W8A16 INT8 dense+shared, XeBit4 MoE (`gate_up` + `down_proj`) | **`0.06581`** | **`89.16% / 99.66% / 99.95%`** | **`0.11622`** | **`92.58% / 99.46% / 99.76%`** |
| **`XeBit6.1`** | Ultra | `6.113` | `24.9 / 23.66 GiB` (`24.40 GiB`) | W8A16 INT8 dense+shared + **ALL 40 MoE `down_proj`**, XeBit4 `gate_up` | **`0.05206`** | **`90.53% / 99.71% / 99.90%`** | **`0.10755`** | **`92.38% / 99.56% / 99.76%`** |
| **`XeBit8.6`** | Max *(TP=2)* | `8.555` | `34.9 / 32.22 GiB` (`17.84 GiB/GPU`) | **All-W8A16 INT8** across every dense, shared & all 256 routed MoE experts | **`0.03194`** | **`91.55% / 99.80% / 99.95%`** | **`0.06848`** | **`94.09% / 99.51% / 99.85%`** |

*Notes:*
- *Runtime GPU weight VRAM is ~1.3–2.7 GiB smaller than disk shard size because `embed_tokens` (`0.95 GiB`) stays host-resident and `lm_head` + Hyper-Connections compress to per-row W8A16 VNNI at load time. `12K Alloc` is total GPU VRAM (`weights + KV@12288 + M=2048 prefill arena`, `--no-vision`).*
- *`n = 2,048 (4×512 windows)` per domain against unquantized BF16 gold reference. Do not rank these KL figures directly against other quantization formats or eval harnesses using different token slices (e.g. `4×512` vs `80×4096`). Quantization approximates BF16 and never claims to beat it.*

---

## 3. Why Legacy Tiers & Draft Rungs Were Consolidated

- **Dropped `High (Edge20 / XeBit5.5)`:** Upgrading only 20 of 40 MoE `down_proj` layers bought ~6% of the all-40 WT2 KL gain for 50% of the bytes; consolidating directly to `XeBit6.1` Ultra gives clean non-overlapping spacing.
- **Kept `XeBit3` strictly as Experimental `1× B50 (16 GB)` Mini (`--no-mtp`):** Existing `SergiioB/Qwen4-35B-A3B-XeBit3` (`~13.95 GiB` GPU VRAM without MTP) fits `~24K` BF16 KV on 16 GB B50. Single-card `B570 (10 GB)` / `B580 (12 GB)` / `B50 (16 GB)` run 35B MoE with `--moe-cache-slots auto` (since `v0.6.0`): the most-used experts stay in VRAM and the rest in host RAM or NVMe, rather than destructive 2-bit quantization. See [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md).
- **No Battlemage GPU, Windows, or several PCs on one LAN:** see [`CASCADIA.md`](CASCADIA.md) for when open-source Cascadia fits, why it adds capacity but not single-stream speed, and which files the two engines share (`ngram_int8_row128.bin` works in both; the `LM4` table is `xe-serve` only).
- **Superseded `XeBit4`, `XeBit3.6m`, and `PLE-Table`:** Preserved on Hugging Face with top upgrade banners pointing to `XeBit4.9`, `XeBit4.3`, and unified `SergiioB/Qwen4-35B-A3B-PLE`.

---

## 4. Bundled Vision (`--vision` / `--no-vision`), DFlash-2 & Experimental Looping (`--loop`)

- **Vision (`qwen4_vision.safetensors`, `851.8 MiB` bundled in all 4 tiers):** Adding `--vision` costs **`+1.0 GiB` VRAM** (`~44K` KV tokens on 1× GPU, `0` penalty at `1M` on 2× B65/B70). Two-different-images same-text prefix-cache isolation is verified live on B70.
- **DFlash-2 Drafter (`--dflash [--dflash-k 1..7]`):** Install via `xe-serve addon install dflash` (pinned commit + SHA-256). Upstream `RadixArk/Qwen4-35B-A3B-Dflash2` declares no license file; it is strictly an optional third-party add-on and is **not bundled** with `xe-serve`.
- **Looped Adapter (`--loop [--loop-depth 1|2|3]`):** Opt-in experimental third-party add-on for `sliderforthewin/Looped-Qwen4-35B-A3B` (MIT; install via `xe-serve addon install loop`). Exact VRAM overhead for `T=3` on `TP=1`: **`+0.2 GiB weights/buffers + 16.5 KiB/tok` KV** (**`+2.27 GiB`** at `128K`). Quiet-host `n=3` (`v0.5.0`, measured `1× B70`; `XeBit4.9`, `--max-seq 12288`, `chunk=2048`, `--no-vision`, `--no-prefix-cache`, `54/512`): `60.19 tok/s` Serial / `123.90 tok/s` DFlash-K7 (`ndiff = 0`). `T=1` stays default.
