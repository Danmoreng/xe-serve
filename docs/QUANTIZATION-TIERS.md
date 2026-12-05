# XeBit Quantization Tiers & Intel Arc Battlemage Picker (`B570` to `4× B70`)

`xe-serve v0.5.0` ships **4 Opus-audited, one-variable Qwen4-35B-A3B tiers** (`Compact → Standard → Ultra → Max`), all sharing **one** host/NVMe PLE table ([`SergiioB/Qwen4-35B-A3B-PLE`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE)) and bundling `qwen4_vision.safetensors` (`851.8 MiB`) inside every checkpoint.

---

## 1. Full Intel Arc Battlemage GPU Matrix (`--vram-cap` & Silicon Verified)

| GPU Configuration | VRAM & Bus | Arch | Recommended Qwen4 Tier | Verified Max Context (BF16 KV) | Notes |
|---|---|---|---:|---|---|
| **1× Arc B570** | `10 GB` · `380 GB/s` | `bmg_g21` | *v0.6.0 (`--moe-host-layers`)* | — | 7B–14B dense today; pair **2× B570** for experimental `XeBit3` (~110K) |
| **1× Arc B580** | `12 GB` · `456 GB/s` | `bmg_g21` | *v0.6.0 (`--moe-host-layers`)* | — | 7B–14B dense today; pair **2× B580** below |
| **2× Arc B580 (`--tp 2`)** | `24 GB` · `2× 456 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** (`--no-mtp`) | **`128K`** | Verified fail-closed via `--vram-cap 11.2` per GPU |
| **1× Arc Pro B50** | `16 GB` · `224 GB/s` | `bmg_g21` | Experimental **`XeBit3`** (`--no-mtp`) | `~24K` BF16 KV | Best 16 GB daily driver: `Gemma-4-26B-A4B XeBit4` (`--kv-dtype int8-shared`, `8K`) |
| **2× Arc Pro B50 (`--tp 2`)** | `32 GB` · `2× 224 GB/s` | `bmg_g21` | **`XeBit4.9` Standard** | **`256K`** (`320K` Compact) | Verified via `--vram-cap 15.0` per GPU |
| **1× Arc Pro B60** | `24 GB` · `456 GB/s` | `bmg_g21` | **`XeBit4.3` Compact** / **`XeBit4.9` Standard** | **`224K`** (`256K --no-mtp`) / **`112K`** (`128K` headless / `144K --no-mtp`) | Verified via `--vram-cap 23.0` / `23.5`; live community B60 receipts (`#3`) |
| **1× Arc Pro B65** | `32 GB` · `608 GB/s` | `bmg_g31` | **`XeBit4.9` Standard** (or `4.3` / `6.1`) | **`384K`** (`336K` Vision) · `448K` Compact · `192K–224K` Ultra | Exact same `bmg_g31` kernels & `608 GB/s` bus as B70 (20 vs 32 Xe-cores: decode ~0.85–0.95× B70; live B65 receipt `#7`) |
| **1× Arc Pro B70** | `32 GB` · `608 GB/s` | `bmg_g31` | **`XeBit4.9` Standard** (or `4.3` / `6.1`) | **`384K`** (`336K` Vision) · `448K` Compact · `192K–224K` Ultra | Flagship reference card |
| **2× Arc Pro B60 (`--tp 2`)** | `48 GB` · `2× 456 GB/s` | `bmg_g21` | **`XeBit6.1` Ultra** / **`XeBit4.9` Standard** | **`768K`** Ultra · **`960K`** Standard · `256K` Max | Live `2× B60` TP=2 community receipts (`#3`) |
| **2× Arc Pro B65 / B70 (`--tp 2`)** | `64 GB` · `2× 608 GB/s` | `bmg_g31` | **`XeBit6.1` Ultra** (`1M+Vis`) / **`XeBit8.6` Max** (`896K`) | **`1M + Vision`** Ultra · **`896K`** Max | Ultra is the highest tier fitting native `1M + Vision`; Max puts all 256 experts in INT8 |

---

## 2. Final 4-Tier Lineup (`Qwen4-35B-A3B`, Runtime-Faithful `4,096`-Token Eval vs BF16)

All quality metrics below were measured directly from `xe-serve v0.5.0 --eval-seq-logits` (`4×512` WikiText-2 + `4×512` Code = `4,096` tokens) against the unquantized BF16 reference with 1,000-resample paired bootstrap 95% CIs, using the default **per-row W8A16 `lm_head`** (`0` extra VRAM, `-84%` RMSE vs W8A8 `actq8`, `100%` DFlash-2 compatible).

| Tier | Rung | Eff. bpw | Disk / GPU VRAM | Recipe (0-Spill Native Xe2) | WT2 KL ↓ (95% CI) | WT2 Top-1 / 5 / 10 | Code KL ↓ (95% CI) | Code Top-1 / 5 / 10 |
|---|---|---:|---:|---|---:|---|---:|---|
| **`XeBit4.3`** | Compact | `4.293` | `17.5 / 16.24 GiB` | W8A16 INT8 dense+shared, XeBit3 MoE `gate_up`, XeBit4 MoE `down_proj` | `0.1165` `[.105,.128]` | `85.5% / 98.9% / 99.5%` | `0.1915` `[.167,.218]` | `90.6% / 98.7% / 99.4%` |
| **`XeBit4.9`** | **Standard** *(Default)* | `4.906` | `20.0 / 18.74 GiB` | W8A16 INT8 dense+shared, XeBit4 MoE (`gate_up` + `down_proj`) | **`0.0749`** `[.067,.084]` | **`88.1% / 99.5% / 99.8%`** | **`0.1351`** `[.118,.154]` | **`91.9% / 99.4% / 99.8%`** |
| **`XeBit6.1`** | Ultra | `6.113` | `24.9 / 23.66 GiB` | W8A16 INT8 dense+shared + **ALL 40 MoE `down_proj`**, XeBit4 `gate_up` | **`0.0660`** `[.058,.074]` | **`89.5% / 99.3% / 99.7%`** | **`0.1208`** `[.104,.139]` | **`92.6% / 99.2% / 99.6%`** |
| **`XeBit8.6`** | Max *(TP=2)* | `8.555` | `34.9 / 33.58 GiB` | **All-W8A16 INT8** across every dense, shared & all 256 routed MoE experts | **`0.0455`** `[.041,.051]` | **`90.6% / 99.7% / 99.9%`** | **`0.0930`** `[.080,.107]` | **`93.6% / 99.5% / 99.7%`** |
| **`XeBit8.6` + `--bf16-head`** | Max Reference | `8.555` | `34.9 / 34.4 GiB` | Same + BF16 `lm_head` & BF16 Hyper-Connections (`XE_BF16_LMH=1 XE_BF16_HC=1`) | **`0.0318`** `[.028,.037]` | **`92.2% / 99.9% / 99.95%`** | **`0.0683`** `[.055,.083]` | **`94.3% / 99.6% / 99.9%`** |

*Runtime GPU VRAM is ~1.3–1.9 GiB smaller than disk shard size because `embed_tokens` (`0.95 GiB`) stays host-resident and `lm_head` + Hyper-Connections compress to per-row INT8 VNNI at load time.*

---

## 3. Why Legacy Tiers & Draft Rungs Were Consolidated

- **Dropped `High (Edge20 / XeBit5.5)`:** Upgrading only 20 of 40 MoE `down_proj` layers bought ~6% of the all-40 WT2 KL gain for 50% of the bytes; consolidating directly to `XeBit6.1` Ultra gives clean non-overlapping spacing.
- **Kept `XeBit3` strictly as Experimental `1× B50 (16 GB)` Mini (`--no-mtp`):** Existing `SergiioB/Qwen4-35B-A3B-XeBit3` (`~13.95 GiB` GPU VRAM without MTP) fits `~24K` BF16 KV on 16 GB B50. Single-card `B570 (10 GB)` / `B580 (12 GB)` 35B MoE support will arrive in `v0.6.0` via static host-RAM MoE layers (`--moe-host-layers`), rather than destructive 2-bit quantization.
- **Superseded `XeBit4`, `XeBit3.6m`, and `PLE-Table`:** Preserved on Hugging Face with top upgrade banners pointing to `XeBit4.9`, `XeBit4.3`, and unified `SergiioB/Qwen4-35B-A3B-PLE`.

---

## 4. Bundled Vision (`--vision` / `--no-vision`) & Experimental Looping (`--loop`)

- **Vision (`qwen4_vision.safetensors`, `851.8 MiB` bundled in all 4 tiers):** Adding `--vision` costs **`+1.0 GiB` VRAM** (`~44K` KV tokens on 1× GPU, `0` penalty at `1M` on 2× B65/B70). Two-different-images same-text prefix-cache isolation is verified live on B70.
- **Looped Adapter (`--loop <dir> --loop-depth 1|2|3`):** Opt-in experimental runtime for `sliderforthewin/Looped-Qwen4-35B-A3B` (`+22.8 MiB` VRAM). 4,096-token WT2/Code KL deltas vs `T=1` are within benchmark noise; `T=1` stays default.
