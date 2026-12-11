# XeBit Quantization Tiers & Intel Arc Battlemage Picker (`B570` to `2× B70`)

`xe-serve` has **4 verified, one-variable Qwen4-35B-A3B tiers** (`Compact -> Standard -> Ultra -> Max`), all sharing **one** host/NVMe PLE table ([`SergiioB/Qwen4-35B-A3B-PLE`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE)) and bundling `qwen4_vision.safetensors` (`851.8 MiB`) inside every checkpoint. The 4-tier quality table dates from `v0.5.0`; `v0.14.0` adds `1M` single-card asymmetric `k8v4` KV with native XMX prefill, opt-in `BF16` GDN `S_state`, Tier-3 NVMe prefix spillover, and declared-format / MXFP4 census checks in `tools/xe_census.py`.

> **Upgrading to `v0.14.0`?** See [`docs/AGENT-UPGRADE-v0.14.0.md`](AGENT-UPGRADE-v0.14.0.md). Copy-paste card-by-card recipes and native speeds live in [`docs/HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md). The `v0.5.0` quiet-host `n=3` speed tables live in [`docs/BENCHMARKS.md`](BENCHMARKS.md). To reproduce or build these checkpoints yourself from upstream BF16, see **[`docs/QUANTIZING-MODELS.md`](QUANTIZING-MODELS.md)** and [`tools/`](../tools/).

---

## 1. Full Intel Arc Battlemage GPU Matrix (`--vram-cap` Fits vs Native Receipts)

Peak GDDR6 memory bandwidths: **B70 / B65 = `608 GB/s` · B60 & B580 = `456 GB/s` · B570 = `380 GB/s` · Pro B50 = `224 GB/s`**.

| GPU Configuration | VRAM & Bus | Arch | Recommended Qwen4 Tier | Max Context Fit / Receipt Boundary | Notes |
|---|---|---|---:|---|---|
| **1× Arc B570** | `10 GB` · `380 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** (`--moe-cache-slots auto`) | `32K` (BF16/INT8 KV) | `32K` fit-verified (`v0.6.0`, capped B70 `--vram-cap 9.2 GiB`, not native); `64K–128K` is fit-derived/unverified; `Gemma-4 12B Dense` (`8.82 GiB`) fits 100% resident |
| **1× Arc B580** | `12 GB` · `456 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** (`--moe-cache-slots auto --mtp-k 2`) | `32K` BF16 · **`128K`** (`--kv-quant int8`) | Native receipts: `v0.6.0` `#43` (`68–72 tok/s` plain, `59.2` @ `119K`) & `v0.8.1` `#49` (`98–123 tok/s` `1207` MTP `K=2/3`, `ndiff=0`) |
| **2× Arc B580 (`--tp 2`)** | `24 GB` · `2× 456 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** (`--no-mtp`) | **`128K`** BF16 | Verified fail-closed via `--vram-cap 11.2` per GPU (`v0.5.0`) |
| **1× Arc Pro B50** | `16 GB` · `224 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** (`--moe-cache-slots auto --moe-host-gb 14 --mtp-k 2`) | **`64K`** native BF16 (`128K` INT8 configured in `PR #58`) | Native receipts: `v0.6.0` `#40` (`39.3–43.6 tok/s` plain `1.5K–64K`, `4,017` eff. prefill) & post-`v0.9.0` `PR #58` (`77.9 tok/s` `1207` MTP `K=2` + Vision) |
| **2× Arc Pro B50 (`--tp 2`)** | `32 GB` · `2× 224 GB/s` | `bmg_g21` | **`XeBit4.9` Standard** (`--tp-collective-dtype int8`) | **`256K`** (`320K` Compact) | `v0.5.0` `--vram-cap 15.0` per-GPU fit calculation, not a full-context speed receipt |
| **1× Arc Pro B60** | `24 GB` · `456 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** / **`XeBit4.9` Standard** *(100% resident)* | **`224K`** (`256K --no-mtp`) / **`112K`** (`128K` headless) BF16 | `v0.5.0` `--vram-cap 23.0` / `23.5` fit calculations; native B60 receipts are `v0.4.2` `#3` (`170` DFlash-2) & `v0.9.0` `#59` (`98.9` plain, `147.7–152.1` median / `198.5` code `1207` MTP `K=3`) |
| **1× Arc Pro B65** | `32 GB` · `608 GB/s` | `bmg_g31` | **`XeBit4.9` Standard** (or `4.3` / `6.1`) | **`1,048,320` (`1M`) LIVE** (`k8v4`, `#106`) · `384K` BF16 (`v0.5.0` fit) | Native B65 `v0.14.0` receipt (`#106`, `@timnevits`): `1,048,320`-tok populated `k8v4` (`2,960` prefill, `78.2` dec, `27.70 GiB` peak VRAM, `317 ms` live follow-up, `4/4` exact fields); `v0.6.0`/`v0.9.0`/`v0.13.0` (`#36`/`#55`/`#92`) |
| **1× Arc Pro B70** | `32 GB` · `608 GB/s` | `bmg_g31` | **`XeBit4.9` Standard** (or `4.3` / `6.1`) | **`1,048,576` (`1M`) LIVE** (`--kv-quant k8v4`, `v0.14.0`) · `384K` BF16 (`v0.5.0` fit) | **`v0.14.0` native B70:** `1M` live in `30.30 GiB` with native XMX `k8v4` prefill (`10,261` @ 8K, `9,366` @ 64K, `exact = True`), `593.37` `C=32` exact plain, `353–387` `C=16` DFlash-2 swarm, `9.25×` lower `p99 TBT` (`slice=2`) |
| **2× Arc Pro B60 (`--tp 2`)** | `48 GB` · `2× 456 GB/s` | `bmg_g21` | **`XeBit6.1` Ultra** / **`XeBit4.9` Standard** (`--tp-collective-dtype int8`) | **`768K`** Ultra · **`960K`** Standard · `256K` Max | Large windows are `v0.5.0` fit calculations; native `2× B60` receipts are `v0.4.2` (`#3`: `126–142` serial / `211–220` DFlash-2) at shorter context |
| **2× Arc Pro B65 / B70 (`--tp 2`)** | `64 GB` · `2× 608 GB/s` | `bmg_g31` | **`XeBit6.1` Ultra** (`1M+Vis`) / **`XeBit8.6` Max** (`896K`) | **`1M + Vision`** Ultra · **`896K`** Max (`v0.5.0` fit) | **`v0.14.0` native `2× B70`:** `--tp-collective-dtype int8` prefill `13,145–13,899 tok/s` P2P (`+9.4%`) / `13,066` Host-USM (`+14.3%`, cross-exact); `XeBit8.6` puts all 256 experts in INT8 |

### 1b. `v0.14.0` KV-Cache & Recurrent-State Compression Ladder (`Qwen4-35B-A3B`)

| Knob | Compression | Memory Impact | Measured Quality / Speed Notes (`1× B70`, `v0.14.0`) |
|---|---:|---|---|
| `--kv-quant bf16` *(default)* | `1.0×` | Baseline full-attention KV | Exact reference (`526K–549K` fit on `1× B70` `XeBit4.9`) |
| `--kv-quant int8` | `~2.0×` | Halves full-attention KV VRAM | Default recommendation for `64K–256K` multi-slot serving & `10–16 GB` cards (`P-dec kl_p99 = 0.2198`); also supported on Qwen3.5/3.8 hybrid and Llama/Qwen dense (`d128`) |
| `--kv-quant k8v4` *(new `v0.14.0`)* | `~2.6×` | Asymmetric INT8-K + Manifold4b-V; unlocks **`1,048,576` (`1M`)** on `1× B70` (`30.30 GiB`) | Native XMX prefill **`10,261 tok/s`** (`8K`, `4.07×`), **`9,917`** (`32K`, `4.11×`), **`9,366`** (`64K`, `3.95×`); `P-dec kl_p99 = 0.2066 < int8`; Qwen4 `--tp 1 --pp 1 --max-concurrent 1 --no-vision` |
| `--kv-quant int4` / `manifold_2b..5b` | `~3.1×–7.5×` | Packed 4-bit / Manifold 2–5 bit KV | Extreme KV compression (`int4` `~3.6×`, `manifold_4b` `~3.9×`, `manifold_2b` `~7.5×`) |
| `XE_GDN_SSTATE=bf16` *(opt-in `v0.14.0`)* | `2.0×` state | Halves Qwen4 GDN recurrent state (`60 -> 30 MiB/slot`) | Saves `-480 MiB` @ `C=16`, `-960 MiB` @ `C=32`; **`+5.1%`** decode @ `65K`, `4/4` depths exact (`P-dec KL = 0.0154, top5 = 99.0%`) |

---

## 2. Final 4-Tier Lineup (`Qwen4-35B-A3B`, Runtime-Faithful Eval vs BF16)

All quality metrics below were measured directly from `xe-serve v0.5.0 --eval-seq-logits` on **`n = 2,048 (4×512 windows)` per domain** (`4,096` tokens total across WikiText-2 + Code) against the unquantized **BF16 gold reference**, using the default **lossless W8A16 VNNI Hyper-Connections** and **per-row W8A16 `lm_head`** (`0` extra VRAM, `-84%` RMSE vs W8A8 `actq8`, `100%` DFlash-2 compatible; legacy `--bf16-head` and `--bf16-hc` flags remain available). Audit any checkpoint with `python3 tools/xe_census.py <dir|gguf> --int8-runtime-head` (or `--mxfp4-census` in `v0.14.0`).

| Tier | Rung | Eff. bpw | Disk / Weight VRAM (`12K` Alloc) | Recipe (0-Spill Native Xe2) | WT2 Mean KL ↓ | WT2 Top-1 / 5 / 10 | Code Mean KL ↓ | Code Top-1 / 5 / 10 |
|---|---|---:|---:|---|---:|---|---:|---|
| **`XeBit4.3`** | Compact | `4.293` | `17.5 / 16.24 GiB` (`16.98 GiB`) | W8A16 INT8 dense+shared, XeBit3 MoE `gate_up`, XeBit4 MoE `down_proj` | `0.11106` | `85.99% / 98.93% / 99.56%` | `0.18396` | `90.82% / 98.73% / 99.37%` |
| **`XeBit4.9`** | **Standard** *(Default)* | `4.906` | `20.0 / 18.74 GiB` (`19.48 GiB`) | W8A16 INT8 dense+shared, XeBit4 MoE (`gate_up` + `down_proj`) | **`0.06581`** | **`89.16% / 99.66% / 99.95%`** | **`0.11622`** | **`92.58% / 99.46% / 99.76%`** |
| **`XeBit6.1`** | Ultra | `6.113` | `24.9 / 23.66 GiB` (`24.40 GiB`) | W8A16 INT8 dense+shared + **ALL 40 MoE `down_proj`**, XeBit4 `gate_up` | **`0.05206`** | **`90.53% / 99.71% / 99.90%`** | **`0.10755`** | **`92.38% / 99.56% / 99.76%`** |
| **`XeBit8.6`** | Max *(TP=2)* | `8.555` | `34.9 / 32.22 GiB` (`17.84 GiB/GPU`) | **All-W8A16 INT8** across every dense, shared & all 256 routed MoE experts | **`0.03194`** | **`91.55% / 99.80% / 99.95%`** | **`0.06848`** | **`94.09% / 99.51% / 99.85%`** |

*Notes:*
- *Runtime GPU weight VRAM is ~1.3–2.7 GiB smaller than disk shard size because `embed_tokens` (`0.95 GiB`) stays host-resident and `lm_head` + Hyper-Connections compress to per-row W8A16 VNNI at load time. `12K Alloc` is total GPU VRAM (`weights + KV@12288 + M=2048 prefill arena`, `--no-vision`).*
- *`n = 2,048 (4×512 windows)` per domain against unquantized BF16 gold reference. Do not rank these KL figures directly against other quantization formats or eval harnesses using different token slices (e.g. `4×512` vs `80×4096`). Quantization approximates BF16 and never claims to beat it. On `XeBit8.6`, passing `--bf16-hc` keeps Hyper-Connections in BF16 (`+162 MiB` total / `+81 MiB/GPU` on `TP=2`, zero format change) for users prioritizing minimum KL over TP=2 HC overlap.*

---

## 3. Why Legacy Tiers & Draft Rungs Were Consolidated

- **Dropped `High (Edge20 / XeBit5.5)`:** Upgrading only 20 of 40 MoE `down_proj` layers bought ~6% of the all-40 WT2 KL gain for 50% of the bytes; consolidating directly to `XeBit6.1` Ultra gives clean non-overlapping spacing.
- **Kept `XeBit3` strictly as Experimental `1× B50 (16 GB)` Mini (`--no-mtp`):** Existing `SergiioB/Qwen4-35B-A3B-XeBit3` (`~13.95 GiB` GPU VRAM without MTP) fits `~24K` BF16 KV on 16 GB B50. Single-card `B570 (10 GB)` / `B580 (12 GB)` / `B50 (16 GB)` run 35B MoE with `--moe-cache-slots auto` (since `v0.6.0`): the most-used experts stay in VRAM and the rest in host RAM or NVMe, rather than destructive 2-bit quantization. See [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md).
- **No Battlemage GPU, Windows, or several PCs on one LAN:** see [`CASCADIA.md`](CASCADIA.md) for when open-source Cascadia fits, why it adds capacity but not single-stream speed, and which files the two engines share (`ngram_int8_row128.bin` works in both; the `LM4` table is `xe-serve` only).
- **Superseded `XeBit4`, `XeBit3.6m`, and `PLE-Table`:** Preserved on Hugging Face with top upgrade banners pointing to `XeBit4.9`, `XeBit4.3`, and unified `SergiioB/Qwen4-35B-A3B-PLE`.

---

## 4. Bundled Vision (`--vision` / `--no-vision`), DFlash-2 & Experimental Looping (`--loop`)

- **Vision (`qwen4_vision.safetensors`, `851.8 MiB` bundled in all 4 tiers):** Adding `--vision` costs **`+1.0 GiB` VRAM** (`~44K` KV tokens on 1× GPU, `0` penalty at `1M` on 2× B65/B70), or pass `--vision-residency ram` (`v0.13.0+`) to keep ViT weights in host RAM and stream through a `58.5 MiB` VRAM arena per image (`795 MiB` more free VRAM, `+72 ms/image`, `ndiff = 0`). Two-different-images same-text prefix-cache isolation is verified live on B70.
- **DFlash-2 Drafter (`--dflash [--dflash-k 1..7]`):** Install via `xe-serve addon install dflash` (pinned Apache-2.0 commit `162f0a55` + SHA-256). Upstream `RadixArk/Qwen4-35B-A3B-Dflash2` is licensed under Apache-2.0 and stays an optional third-party add-on (**not bundled** with `xe-serve`). Scales up to **`--max-concurrent 16`** swarm in `v0.14.0` (`353–387 tok/s` agg on `1× B70`, `ndiff = 0`), with independent drafter graph replay active even on `10–16 GB` MoE-cache cards.
- **Looped Adapter (`--loop [--loop-depth 1|2|3]`):** Opt-in experimental third-party add-on for `sliderforthewin/Looped-Qwen4-35B-A3B` (MIT; install via `xe-serve addon install loop`). Exact VRAM overhead for `T=3` on `TP=1`: **`+0.2 GiB weights/buffers + 16.5 KiB/tok` KV** (**`+2.27 GiB`** at `128K`). Quiet-host `n=3` (`v0.5.0`, measured `1× B70`; `XeBit4.9`, `--max-seq 12288`, `chunk=2048`, `--no-vision`, `--no-prefix-cache`, `54/512`): `60.19 tok/s` Serial / `123.90 tok/s` DFlash-K7 (`ndiff = 0`). `T=1` stays default.
