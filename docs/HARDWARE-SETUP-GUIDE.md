# Hardware Setup Guide (`xe-serve v0.19.0`)

Pick your card and RAM, copy one recipe. Every number carries its provenance tag. For the full universal GPU × RAM × CPU × storage decision engine (including `--moe-host-gb` safety formulas, Meta Muse Glimmer 1.5, Mistral 5 / NemoChonk, DeepSeek-V4.1-Flash, GLM-5.3-Flash PP2 vs EP2, LiquidAI LFM3, and all 11 model families), see **[`skills/xe-serve-rig-advisor/SKILL.md`](../skills/xe-serve-rig-advisor/SKILL.md)**.

## 0. Quick Copy-Paste: "I have X GPU + Y RAM → Run This"

> **Start with 1 command:** 95% of users can just run **`xe-serve quickstart`** or **`xe-serve run --model <dir>`** — the table below shows the exact tuned `xe-serve serve` recipes when you want full manual control.

| If you own... | Best Model | Copy-Paste Launch Command (`xe-serve serve ...`) | Why these exact flags |
|---|---|---|---|
| **`1× B570 / B580` (`10–12 GB`) + `16 GB RAM`** | `Qwen4-35B EXL3 3.65` *(or `Gemma-4 12B` / `LFM3-1.7B`)* | `XE_HC_G32=0 xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin --moe-cache-slots auto --moe-host-gb 4 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 --mtp-weights ~/models/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 32768 --prefix-cache --no-vision` | `--moe-host-gb 4` prevents OOM on `16 GB` RAM (`XE_HOST_PIN_HEADROOM_MB` defaults to `4096` MiB); `LM4` fits `9.54 GiB`; `.xeh1` hot profile cuts repeat NVMe reads; replace `--no-vision` with `--vision-residency cpu` (`#333`) for `0.0 MiB` VRAM Qwen4 images; `--moe-kv-lend` now works on mixed-bitrate checkpoints (`#380`). |
| **`1× B580` (`12 GB`) + `32 GB RAM`** | `Qwen4-35B EXL3 3.65` *(or `3.17`)* | `XE_HC_G32=0 xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 --mtp-weights ~/models/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision` | `--moe-host-gb 14` pins every routed expert in RAM (`0` NVMe expert reads, `~23 GiB` total RAM) and unlocks `131K` INT8 KV; use `--vision-residency cpu` (`#333`) if you need images without sacrificing VRAM. |
| **`1× Pro B50` (`16 GB`) + `32+ GB RAM`** | `Qwen4-35B EXL3 4.17` *(or `Muse 30B INT4/EXL3`)* | `xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin --moe-cache-slots auto --moe-host-gb 16 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 --mtp-weights ~/models/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision` | `--moe-host-gb 16` holds the full `15.15 GiB` expert mirror in RAM (never drop to `14` on `4.17`). For **Muse Glimmer 1.5 EXL3 `3.0 bpw` + DFlash-2** at `128K`, add **`XE_EMBED_HOST=1`** (`#371`, `-2.50 GiB` VRAM). |
| **`1× Pro B60` (`24 GB`) + `32+ GB RAM`** | `Qwen4-35B EXL3 4.17` *(or `Muse 30B INT4/EXL3`)* | `xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin --max-concurrent 4 --mtp-weights ~/models/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 3 --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision` | `100%` VRAM-resident (no `--moe-cache-slots` needed); `--prefill-layer-slice 2` keeps concurrent decode smooth. On **Muse EXL3**, `XE_EMBED_HOST=1` (`-2.50 GiB` VRAM) leaves extra KV/batching headroom and image prefix cache (`#384`) is ON by default. |
| **`1× Pro B65 / B70` (`32 GB`) + `32–64 GB RAM`** | `Qwen4-35B EXL3 4.17` *(daily driver)* | `xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --prefix-cache` | For `C=2..8` multi-agent swarms sharing a long prefix without `--dflash`, add **`XE_KV_ZEROCOPY_PREFIX=1`** (`9.45×` lower KV VRAM, `-18.1%` TTFT; fails closed with `--dflash`); for `1M–4M` single-user use `--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1` + **`XE_QSA_INDEX=crht2b`**. |
| **`1× Pro B65 / B70` (`32 GB`) + `32+ GB RAM`** | `Muse Glimmer 1.5 30B` *(dense + Vision)* | `xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 11 --kv-quant int4 --max-seq 262144` | Fits `30B` dense + 50L Vision + `DFlash-2` + `256K` Q4 KV on one `32 GB` card (`--max-seq 1048576 --no-vision` for `1M`); image prefix cache (`#384`) is ON by default; for `C=2..8` shared-prefix BF16 KV without `--dflash`, add `XE_MUSE_KV_ZEROCOPY=1` (`-35.5%` KV VRAM, `-42.5%` TTFT). |
| **`1× Pro B65 / B70` (`32 GB`) + `32+ GB RAM`** | `NemotronH / Cascade-3 30B` | **Multi-user (`C=8`):** `xe-serve serve --model ~/models/Nemotron-Labs-Cascade-3-30B-A3B-XeBit4 --max-concurrent 8` · **Single-user fast:** `... --dflash <drafter> --dflash-k 7` | **`2.18×` INT8 DPAS prefill (`16,381` `4K` / `14,121` `16K`, `#396`)** + `--max-concurrent 8` `361.07 tok/s` (`2.89×`, `8/8` exact); `--dflash` keeps SSM prefix cache ON by default. |
| **`1× B580 / B50 / B60 / B70` + `16+ GB RAM`** | `Gemma-4 12B` *(compact dense)* | `xe-serve serve --model ~/models/gemma-4-12B-it-XeBit4 --dflash ~/models/gemma4-12B-it-DFlash --dflash-k 4 --kv-dtype bf16-shared --max-seq 32768` | Fits in `7.96–8.82 GiB` VRAM; `v0.19.0` adds `4×` split-K `D=512` SLM (`+13.4%` at `32K` DFlash on B70) and `--max-concurrent 2..16` batching. |
| **`2× Pro B70` (`64 GB`) + `64 GB RAM`** | `NemoChonk 95B` / `Qwen4` / `DeepSeek-V4.1` / `GLM-5.3` | **NemoChonk 95B MXFP4:** `--tp 2 --max-concurrent 16 --max-seq 262144` *(or `--mtp-k 3` for `C=1`)* · **NemoChonk 95B EXL3:** `--tp 2 --mtp-k 2` (`#399`, `+72.2%` prefill / `+52.4%` `4K` MTP-K2) or `--pp auto --devices all --mtp-k 2` · **Qwen4:** `--tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --max-seq 1048576` · **DeepSeek-V4.1:** `--pp auto --devices all --moe-host-gb 42 --dspark 5 --yoco-prefill-keep auto --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1` · **GLM-5.3:** `--pp auto --devices all --moe-host-gb 44 --mtp-k 2` | On `64 GB` RAM, **never** exceed `--moe-host-gb 42` (DeepSeek) / `44` (GLM-5.3); use `36–40` if running a desktop. On `128 GB` RAM, raise `--moe-host-gb` to `96` (DeepSeek) / `60` (GLM-5.3). |

> **Pre-warm `.xeh1` once on 10–16 GB cards:** `python3 tools/xe_moe_profile_xeh1.py --help` (or let `--moe-hot-profile <file.xeh1>` populate automatically on your first session).

> **Provenance tags.** **Native B70**: `1×` / `2× Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable, `608 GB/s`). **`VRAM-cap sim on B70`**: a B70 limited with `--vram-cap` (`15.0` / `11.2` / `9.2 GiB`). It checks VRAM residency, expert slots, hit rate, PCIe/NVMe cost and `ndiff = 0`, **not native card speed**. **Native community**: a real card, credited by issue. Real sampling (`T=1.0, P=0.95, K=20`) unless noted; `--greedy` is used only for `ndiff = 0` parity.

## 1. Prerequisites and upgrade

1. Linux `xe` DRM driver + Intel Level Zero runtime. Your user is in `render` and `video` (`/dev/dri/renderD128` readable). For full usable VRAM on 32 GB Arc Pro B70 cards, use Intel Compute Runtime `>= 26.44` (`libze-intel-gpu1` `26.44.40734.8`) and Level Zero loader `>= 1.37` (`libze1` `1.37.0`); Ubuntu 26.04 `apt` defaults to `26.05.37020.3`, which exposes `30.3 GiB` instead of `31.25 GiB` (`+0.95 GiB`, reported by `@WizardlyBump17`). The official Docker image pins these versions.
2. **Kernel pack `v0.19.0`**: **`47` modules** (`38` required + `9` optional), **`141` files** (`47` `bmg_g21` + `47` `bmg_g31` + `47` `.spv`), **`1,281` unique kernels**, `0 B` spill on both SKUs, and `0/47` Float64 `.spv` (SHA-256 `b2ced98dc736582aec7a0e07528d64bea842a2da56b3eec087e724fb8ff6af39`). Refresh: `xe-serve update` or `./install.sh --install-bin`, or build locally with `bash kernels/build_all.sh` (`48.75×` incremental `ocloc` cache in `v0.19.0`, `#347`, needs `intel-ocloc`). Steps: [`AGENT-UPGRADE-v0.19.0.md`](AGENT-UPGRADE-v0.19.0.md).
3. `xe-serve quickstart` detects your GPU and RAM and prints the exact download and launch commands.
4. **Docker (`#335`, `4.2×` faster dep stage, non-root `xe` user):** the image runs as the non-root `xe` user; pass the host render node's numeric group with `--group-add` so `/dev/dri/renderD*` stays readable without running as root: `docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro ghcr.io/sergiiob/xe-serve:v0.19.0 serve --model /models/Qwen4-35B-A3B-exl3-4.17 --host 0.0.0.0 --port 8000`

## 2. Card x RAM picker (Qwen4-35B-A3B)

| Card | RAM | Model | PLE table | Key flags | Measured |
|---|---|---|---|---|---|
| **B570** (10 GB) | 16–32 GB | **EXL3 3.65** / **3.17** or XeBit4.3 | `LM4` / `INT8` | `--moe-cache-slots auto --moe-host-gb 4\|14 --no-vision` | `VRAM-cap sim on B70` (`9.2 GiB`, `host 14`): `EXL3 3.17` `94.18` / `123.66` MTP-K2; `EXL3 3.65` `88.12` / `101.89`; XeBit4.3 `66.6–101.4` (`v0.6.0`); native B570 untested |
| **B580** (12 GB) | 16 GB | **EXL3 3.65** / XeBit4.3 | `LM4` | `--moe-host-gb 4 --mtp-k 2` | Same flags as B570 16 GB; `VRAM-cap sim on B70` (16 GB RAM PC row below) |
| **B580** | 32 GB | **EXL3 3.65** (quality), **EXL3 3.17** (smallest), or XeBit4.3 (fastest native MTP) | `LM4` | `--moe-host-gb 14 --mtp-k 2` (`~23 GiB` RAM, `0` NVMe expert reads) | **Native `#151` (`@Pipshag`, display attached, EXL3 `3.65`):** `83.0` serial, **`108–120`** MTP-K2/K3 + Vision (`192K` INT4 KV), `94–114` @ `66K` · Native `#148` (`rc.1/rc.2`): XeBit4.3 `85.2` / `114.2` MTP-K2, EXL3 `3.17` `85.7` / `107.1` · Native `#49` XeBit4.3: `98–123` MTP · `VRAM-cap sim on B70` (`11.2 GiB`): **`EXL3 3.17`** `94.32` / **`122.13`** MTP-K2 (beats XeBit4.3 `91.92` / `119.66` in the sim only); `EXL3 3.65` `89.51` / `110.57` (`-40%` coding KL) |
| **Pro B50** (16 GB) | 32 GB | **EXL3 3.65** / **3.17** or XeBit4.3 | `INT8` | `--moe-host-gb 14 --mtp-k 2` | `VRAM-cap sim on B70` (`15.0 GiB`): `EXL3 3.17` `95.03` / `125.24`, `EXL3 3.65` `89.63` / `115.65`, XeBit4.3 `98.34` / `143.68`. Native `#74`: `103.7` DFlash-2 |
| **Pro B50** | 32 GB+ | **EXL3 4.17** | `INT8` | `--moe-host-gb 16 --mtp-k 2` (full `15.15 GiB` mirror) | `VRAM-cap sim on B70`: `92.97` serial, `123.49` MTP-K2. At `14`: `43.40` / `51.20` (Tier-3 NVMe) |
| **Pro B60** (24 GB) | 32 GB+ | **EXL3 4.17**, 100% resident | `INT8` | `--max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2` | `VRAM-cap sim on B70` (`22.8 GiB`): `124.53` serial, `175.21` MTP-K2, `18.32 GiB`, `+0.51 GiB` KV vs XeBit4.9. Native `#157` (`rc.3`): EXL3 `3.65` `92.6` / `126.4` MTP-K2. Native `#133`: XeBit4.9 `105.1` |
| **1× B65 / B70** (32 GB) | 32 GB+ | **EXL3 4.17** or XeBit4.9 | `INT8` or `BF16` | `--dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8` | Native B70: EXL3 `125.14` serial, `219.39` MTP-K2, `298.19` DFlash-7; XeBit4.9 `125.41` / `233.17` / `272.69` |
| **2× B60 / B70** | 64 GB | EXL3 4.17 `--tp 2` or XeBit6.1 | `INT8` | `--tp 2 --tp-collective-dtype int8` | Native `2× B70`: `148.97` serial, `241.31` MTP-K2. Native `2× B60` `#132` (XeBit6.1): `137.3` / `217.0` DFlash-7 at `256K` |

Speeds are decode `tok/s`, `n=3` median, `--kv-quant int8`, real sampling, `v0.15.0` unless a `#` receipt names another version. B580 and Pro B50 cap rows use `11.2` and `15.0 GiB`.

**PLE table (0 extra VRAM):**

| Table | Size | Host | Use when |
|---|---:|---|---|
| `ngram_lm4_row128.bin` | `9.54 GiB` | 16–32 GB RAM | 16 GB RAM PCs |
| `ngram_int8_row128.bin` | `19.37 GiB` | 32–48 GB RAM | Default |
| `ngram_bf16.bin` | `38.15 GiB` | 64+ GB RAM, or `--ngram-residency nvme` | Lossless; `python3 tools/export_qwen4_ngrams.py --bf16-dir <dir> --out-dir <dir> --formats bf16` |

On a 16 GB RAM PC, `--moe-host-gb 4` streams experts `VRAM → RAM → O_DIRECT NVMe` (check `[MoE-Tier] ... io=direct` at startup). `VRAM-cap sim on B70` (`15.0 GiB` cap, `32K`, `v0.15.0`): EXL3 `44.13`, XeBit4.3 `46.51 tok/s`, both `ndiff = 0` vs resident.

## 3. Recipes (copy, set paths)

```bash
# One-time downloads (pick ONE Qwen4 EXL3 revision; --exclude skips the duplicate 19.37 GiB ngram shard)
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17  # 16-32 GB cards
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.65  # 10-16 GB quality
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.17bpw_h4_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.17  # 10-12 GB smallest
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin ngram_lm4_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE
PLE=~/models/Qwen4-35B-A3B-PLE; MTP=$PLE/qwen4_mtp_1207_xebit4.safetensors
E417=~/models/Qwen4-35B-A3B-exl3-4.17; E365=~/models/Qwen4-35B-A3B-exl3-3.65; E317=~/models/Qwen4-35B-A3B-exl3-3.17

# B570 / B580 (10-12 GB), 16 GB RAM (NVMe 3-tier spillover; swap $E365 for $E317 for max speed)
xe-serve serve --model $E365 --ngram-table $PLE/ngram_lm4_row128.bin --moe-cache-slots auto --moe-host-gb 4 \
  --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 32768 --prefix-cache --no-vision --port 8000

# B580 (12 GB), 32 GB RAM (full pinned RAM mirror, 0 NVMe expert reads; use $E365 for quality or $E317 for speed)
xe-serve serve --model $E365 --ngram-table $PLE/ngram_lm4_row128.bin --moe-cache-slots auto --moe-host-gb 14 \
  --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision --port 8000

# Pro B50 (16 GB), 32+ GB RAM: EXL3 4.17 (--moe-host-gb 16)  |  EXL3 3.65 / 3.17 (use $E365 / $E317 + --moe-host-gb 14)
xe-serve serve --model $E417 --ngram-table $PLE/ngram_int8_row128.bin --moe-cache-slots auto --moe-host-gb 16 \
  --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision --port 8000

# Pro B60 (24 GB), 32+ GB RAM (100% resident; swap $E417 for $E365 for +54% KV headroom)
xe-serve serve --model $E417 --ngram-table $PLE/ngram_int8_row128.bin --max-concurrent 4 --mtp-weights $MTP --mtp-k 3 \
  --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision --port 8000

# B65 / B70 (32 GB) daily driver (add XE_GDN_SSTATE=bf16 and --max-concurrent 16..32 for many users)
xe-serve serve --model $E417 --ngram-table $PLE/ngram_int8_row128.bin --dflash --dflash-k 7 \
  --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --prefix-cache --port 8000
# B65 / B70, full 1M context on one card
xe-serve serve --model $E417 --ngram-table $PLE/ngram_int8_row128.bin \
  --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1 --prefix-cache --port 8000
# 2x B60 / B70
xe-serve serve --model $E417 --ngram-table $PLE/ngram_int8_row128.bin --tp 2 --tp-collective-dtype int8 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 1048576 --prefix-cache --no-vision --port 8000
```

Notes: `--moe-hot-profile` is created on first run and keeps your hottest experts in VRAM. `--no-vision` frees `~1 GiB` on 10–12 GB cards. Add `--prefix-cache-nvme-dir <dir> --prefix-cache-nvme-gb 64` (Qwen4 only) to spill cold prefix snapshots to `O_DIRECT` NVMe (`3.11×` faster `61K` return at `0` extra RAM, `exact = True`). `--tp 2` does not combine with `--moe-cache-slots`.

## 4. Tips that change speed

1. **Keep the display off the inference GPU (`#29`).** A compositor on the same Arc card cut decode `107.8 → 75.5 tok/s` (`1× B70`, `v0.7.1`) and held utilization near `43–55%`. Move monitors to the iGPU. One CPU core at `100%` during decode is normal.
2. **ZFS PLE tables (`#93`, `@dtarkent2-sys`, PR `#138`).** `recordsize=1M` causes `~256–306×` read amplification on random `O_DIRECT` PLE reads. A child dataset cut NVMe reads `165×` (`57.97 GiB → 359.8 MiB`), decode `+25%` to `+46%`, `8K` prefill `+64%`:
   `sudo zfs create -o recordsize=4K -o compression=off -o atime=off <pool>/models/ple`
3. **Benchmark MoE offload with real text, not `--bench-depth`.** It repeats a short prompt, keeps the same experts hot, and read `3,115–3,207 tok/s` prefill on a B580 where real text gave about half (`@vogeligor-oss`, `#43`). Use `tools/xe_release_bench.py`.
4. **`--moe-host-gb` is the knob on 16 GB cards.** `12` vs `8` GiB on a native B50 gave `2.2×` faster prefill-heavy runs (`#40`). Use `auto` on 32+ GB RAM hosts, or `14` / `16` to hold every routed expert pinned.
5. **B580: try `XE_HC_G32=0` with MTP (`#148`, `#151`) and `--prefill-chunk 4096` for `256K` (`#290`).** The default INT8 group-32 HC weights cost `~5%` MTP-K2 decode on a native B580 (`114.2 → 119.2 tok/s`, XeBit4.3, real sampling); `XE_HC_G32=0` restores `v0.14.1` speed. On the same card `XE_GDN_SSTATE=bf16` was `~18%` slower at `15K–66K` (`#151`); keep it for many-user B70 serving only. For `256K` on a 12 GB B580, `--prefill-chunk 4096` reclaims `+1.15 GiB` VRAM (`+1,031` MoE slots vs default `8192`) and unlocks `100%` needle recall at `244K` (`@xlwang1188`, `#290`).
6. **Two cards on separate PCIe root complexes (`#153`, `#155`):** `--tp 2` then uses host-staged collectives. Two independent single-GPU servers can serve more users than one `--tp 2` pair; measure both.
7. **Prebuilt binary needs GLIBC `2.43` (`#151`, `#153`).** On Ubuntu 24.04 (GLIBC `2.39`) build the release tag from source (`cmake`, `g++` 13, `~2 min`) and keep the prebuilt kernel pack, or use the Docker image.
8. **Prefix cache:** on by default across all supported families — DeepSeek-V4.1-Flash & GLM-5.3-Flash (lineage live-slot + pre-think & system-prefix host checkpoints, `0` extra VRAM, `ndiff = 0`), Qwen4 (live-slot + Tier-2 RAM + optional Tier-3 NVMe), Qwen3.5/3.8, Gemma-4 (`4.96×` faster `4.8K` restore, `exact = True`), and Llama/Qwen3 dense. `--no-prefix-cache` turns it off.

## 5. Native community receipts

| Card | Issue / PR, author, version | Result |
|---|---|---|
| **1× B70** | `#226` `@florianhoffmann305`, `v0.17.1 + EXL3`, `64 GB` RAM (PCIe 4.0 x4) | **NemoChonk Nano `95B-A7B` EXL3 `3.12 bpw`** (real sampling `T=1.0, P=0.95, K=20`): `4K → 64K` prefill **`2,079 → 2,968` (`32K`) → `2,719`** · serial **`80.4 / 77.9 / 79.9 / 80.0`** · MTP `K=2` **`99.1` (`4K`) / `109.5` (`16K`) / `117.3` (`32K`) / `106.1` (`64K`, `80–87%` accept)** · `C=4` MTP-K2 (`2K` prompt) **`90.4 tok/s`** aggregate (passkey & coherence PASS) |
| **1× B70** | `#163` `@dtarkent2-sys`, `v0.15.0-rc.4`, `46 GiB` RAM | Swift EXL3 `4.17` + `XE_GDN_SSTATE=bf16` (`C=16`, `2 × 16 × 1,024`): **`667.4 tok/s`** combined (repeat `653.4`, `42.0` median/client, `~0.40 J/tok`, `16/16` mock tools) |
| **1× B70** | `#147`, `v0.14.1`, `125.6 GiB` RAM | XeBit4.9: **`135.16`** serial · **`188.93`** MTP-K2 (`2.15` tok/step) · **`10,755.6`** `9.5K` prefill (INT8 KV) · `10,161.1` (`k8v4`) |
| **1× B70** | `#143` `@dtarkent2-sys`, `v0.14.1`, `46 GiB` RAM | XeBit4.9 + NVMe PLE: **`131.80`** serial · **`179.44`** MTP-K2 (`+36.1%`) · **`9,574.6`** `9.5K` prefill (INT8 KV) · `9,638.8` (`k8v4`) |
| **1× B70** | `#77` `@jds1-ai`, `v0.14.0`; `#93` `@dtarkent2-sys` | `1M` `k8v4` `3/3` needles, `256K` prefill `6,603`; `502K` needles, `0.11 s` Vision-in-RAM |
| **2× B70** | `#155` `@sneakyjoe-agent`, `v0.15.0-rc.3`; `#77` `@jds1-ai`, `v0.14.0` | EXL3 `5.13` (`#155`): **`159.28`** `--tp 2` serial (`16,648` 4K prefill), `305.6–327.8` dual-card serve (`356K` live) · `#77`: **`275.69`** DFlash-7 median · `266.7` `C=4` · `9,964` `11K` prefill |
| **1× B65** | `#216` `@timnevits`, `v0.17.0`, `123 GiB` RAM | **Muse Glimmer 1.5 `30B` INT4** + Vision + INT4 KV (`T=1.0, P=0.95, K=64`): short **`32.53`** serial / **`54.00`** `K=11` / **`66.89`** `K=15` (`16.18 / 18.06 GiB` VRAM, `3/3` greedy parity, OCR + tools PASS) · `4K` `1,764` prefill, **`40.18`** `K=11` · `32K` `1,403` prefill, `28.55` `K=11` · **`250,012` cold tokens** `3/3` exact (`459.49` prefill, `19.28 GiB`) · **`1,039,931` (`1M`)** `--no-vision` `3/3` exact (`135.46` prefill, `20.56 GiB` peak, live follow-up **`2.254 s`**) |
| **1× B65** | `#217` `@timnevits`, `v0.17.0`, `123 GiB` RAM (`--moe-host-gb 42`) | **NemoChonk Nano `95B-A7B` MXFP4** (`T=1.0, P=1.0, min_p=0.005`): `64K` alloc (`28.33 GiB` peak) `4K / 16K / 32K` prefill **`2,010 / 2,487 / 2,488`**, decode **`57.00 / 55.53 / 58.67`** target · **`56.70 / 58.85 / 60.57`** MTP `K=3` (`67.3–72.0%` accept) · `32K` alloc `K=3` **`66.88`** short code / **`65.09`** `16K` · system-archive cache `8,161/8,581` (`4.36 s → 0.907 s`) |
| **1× B65** | `#219` `@timnevits`, `v0.17.0`, `123 GiB` RAM | **Gemma-4 suite** (`T=1.0, P=0.95, K=64`, `short / 4K / 32K`): `12B` EXL3 `4.00` **`50.14 / 47.16 / 40.51`** target (`7.35 GiB`) → **`71.18 / 58.64 / 40.28`** DFlash `K=4` (`10.24 GiB`, `8.2K` cache `6.28 s → 76 ms`) · `26B-A4B` HF-INT4 **`97.44 / 88.71 / 68.06`** target (`2,944 / 2,308` prefill, `15.04 GiB`, `8.2K` cache `38 ms`) · `E4B` XeBit4 **`81.54 / 76.64 / 65.80`** → **`116.30 / 85.88 / 71.01`** Assistant `K=4` (`8,863 / 6,578` prefill) · `31B` EXL3 **`21.05 / 19.39 / 14.97`** (`18.64 GiB`) |
| **1× B65** | `#220` `@timnevits`, `v0.17.0`, `123 GiB` RAM | **Cascade-3 `30B-A3B` XeBit4** (`T=1.0, P=0.95`, `C=1`, `18.53 GiB` peak): **`105.96`** short / **`97.34`** `4K` / **`60.59`** `32K` · prefill **`4,648`** (`4K`) / **`4,112`** (`32K`) · SSM cache `32K` **`7.79 s → 68 ms`** (`32,035/32,055` reused) · all 3 tool APIs (OpenAI Chat, Anthropic Messages, OpenAI Responses) PASS streaming & non-streaming |
| **1× B65** | `#222` `@timnevits`, `v0.17.0`, `123 GiB` RAM | **Qwen3.8 / Llama-3.1 / Inkling-2** (`T=1.0, P=0.95`): `Qwen3.8-27B` EXL3 `4.00` **`27.85 / 26.92 / 23.30`** (`1,567 / 1,153` prefill, `16.51 GiB`) · `Llama-3.1-8B` EXL3 `4.00` **`83.47 / 70.41 / 34.07`** (`7.42 GiB`, `8.2K` cache `3.82 s → 69 ms`, `C=4` `4K` **`52.08 → 86.06 tok/s`** `+65%`) · `Inkling-2-Mini` NVFP4 **`62.79 / 60.53 / 55.20`** target (`2,041 / 1,711` prefill, `20.78 GiB`) vs DSpark `K=5` `54.40 / 50.78 / 40.66` (`3/3` greedy parity) |
| **1× B65** | `#223` `@timnevits`, `v0.17.0`, `123 GiB` RAM (`--moe-host-gb 60`) | **GLM-5.3-Flash EXL3 `2.5 bpw`** (`96.83 GiB`, `2,966` GPU + `8,153` RAM + disk slots, `29.21 GiB` peak, cold `4K`, `T=1.0, P=0.95`): **`12.28 tok/s`** (`584.95` prefill, `6.98 s` TTFT) SoloSpec off · `11.24 tok/s` (`577.46` prefill, `13.0%` accept) default SoloSpec `K=7` |
| **1× B65** | `#165` & `#106` `@timnevits`, `v0.15.0-rc.4` / `v0.14.0` | `#165` (EXL3 `4.17`, 918 sampled reqs): Glimpse v1 **`216.9`** code / **`199.7`** EN mean (`+3.7%` vs DFlash-2, **`181.9` @ `157K`**, `36/36` HTTP + `192/192` CLI `ndiff = 0`, 2-chat `256K` RAM-cache `49.2 s → 0.41 s`) · `#106`: **`1,048,320`** live `k8v4` (`78.2` decode, `27.70 GiB`) |
| **2× B60** | `#224` `@g-manp`, `v0.17.1`, `128 GB` ECC RAM (`--pp 2 --moe-host-gb 96`) | **NemoChonk Nano `95B-A7B` MXFP4 `PP=2` `1M` alloc** (`T=1.0, P=0.95, K=20`): **`39.07`** serial · **`42.10`** MTP-K3 (`78.3%` accept) · `7.9K` live serve `1,401` prefill, warm TTFT **`87.6 ms` (`64.51×`)** · real `1M` coding session (`15.10M` prompt tok, `94.07%` cached, `76.12%` spec accept, `0` errors): **`56.21 tok/s`** cumulative decode / `934.50` prefill over `93,821` decode tokens |
| **1× B60** | `#162` & `#157`, `v0.15.0-rc.3`, `39.1 GiB` RAM | **Native B60 EXL3 (`100%` resident):** `#162` (`4.17`, `17.21 GiB`): **`94.48`** serial · **`132.36`** MTP (`2.43` tok/step) · **`5,250`** 19K INT8 prefill (`89.9` decode) · `169.9` `C=8` · `slice=2` `165 → 27.5 ms` · `13.9×` prefix cache · `#157` (`3.65`, `15.33 GiB`): **`92.61`** / **`126.35`** MTP-K2 · **`6,495`** 9.5K prefill |
| **1× & 2× B60** | `#133` / `#132` `@maxious`, `v0.14.1`; `#59`, `#3` `@jds1-ai` | `1× B60` XeBit4.9: `105.1` serial, `141.5` MTP-K2, `144.2` DFlash-7, `348.3` `C=8`, `slice=2` `p99` TBT `130.9 → 15.9 ms`. `2× B60` XeBit6.1: `137.3` serial, `209.1` MTP-K2, `217.0` DFlash-7 at `256K`, `359.2` `C=8` |
| **1× B50** | `#40`, `#74` `@VisorDTE`; `PR #58` `@arryndoestech` | `64K` BF16: `41.7` decode (`#40`, `v0.6.0`); `XeBit3` + DFlash-2 + `slice=2`: **`103.7`** (`95.5%` cache hit, `v0.14.0`); `480K` INT8 `38.5`; MTP-K2 + Vision `77.9` vs `51.4` plain |
| **2× B580** | `#218` & `#164` `@PBCOnGit`, `v0.17.0` / `v0.15.0-rc.4`, `91.2 GiB` RAM | **`2× B580 TP=2` EXL3 `3.65` (`7.95 GiB`/GPU):** `#218` (`v0.17.0`): **`135.65`** serial · **`183.67`** MTP-K3 (`2.3` tok/step, `44.2%` accept) · **`191.09`** DFlash-2 (`2.38` tok/step) · **`8,305.8`** `19K` INT8 prefill (`126.8` dec, `129.97` `bf16` sstate) · **`251.94`** `C=4` (`p95` SSE `15.71 ms`) · **`192.23`** `C=2` DFlash · **`6.82×`** prefix cache · `#164` (`rc.4`): `139.41` / `183.02` / `259.71` `C=4` |
| **1× B580** | `#290` `@xlwang1188`, `v0.18.0`, `32 GiB` RAM (headless, `--prefill-chunk 4096`) | **Qwen4-35B `256K` (`244K` actual, `0` NVMe reads, `100%` needle @ 25% PASS, `MTP-K2` + `XE_HC_G32=0`):** `EXL3 3.17` `manifold_4b` **`109.4`** short / `3,565` prefill / **`80.5`** `244K` dec (`int4` **`81.8`**, `k8v4` `77.6`, `int8` `75.4`) · `EXL3 3.65` `manifold_4b` **`91.3`** short / `2,934` prefill / **`66.3`** `244K` dec (`k8v4` `56.6`) · `XeBit4.3` `int8` **`4,645`** `244K` prefill (`52.5 s`) / `manifold_4b` `102.8` short / `50.7` `244K` dec |
| **1× B580** | `#148` `@vogeligor-oss`, `v0.15.0-rc.1/rc.2` | XeBit4.3: **`85.23`** serial · **`114.17`** MTP-K2 · **`3,509.2`** `9.5K` prefill (`0.14.1`: `86.80` / `120.57` / `3,399.5`; rc.1 `XE_HC_G32=0`: `86.23` / `119.19`). EXL3 `3.17` (rc.2): `85.72` serial · `107.08` MTP-K2 (`114.75` with `XE_HC_G32=0`) · `2,714.3` prefill (`-22%`). MTP vs serial `ndiff = 0` |
| **1× B580** | `#151` `@Pipshag`, `v0.15.0-rc.2`; `#43`, `#49` `@vogeligor-oss` | **EXL3 `3.65`** (`#151`, display attached): **`83.0`** serial (`2,199` 9.5K prefill), **`108–120`** `1207` MTP `K=2/3` + Vision (`192K` INT4 KV), **`94–114` @ `66K`** · XeBit4.3 (`#43/#49`): `68–72` plain, `98–123` MTP (`ndiff = 0`); Gemma-4 12B `40.8 → 73.2` DFlash `K=4` |

Capped-B70 reference (not native B580, `11.2 GiB`): `98.72 → 101.38 tok/s` serial after the `v0.14.0` fast-MoE fix (`+2.69%`, `ndiff = 0`).

## 6. DeepSeek-V4.1-Flash Setup Guide (VRAM, RAM and NVMe)

Or skip manual flags completely: run **`xe-serve launcher --open`** (`http://127.0.0.1:8080`) to auto-detect your GPUs, RAM, and NVMe/SATA disk and get 1-click download + launch cards.

### How Memory & Disk Split (3 Simple Tiers)
1. **GPU VRAM (automatic via `--pp auto --devices all`, or `--ep 2 --devices all` on 2 GPUs):** Dense backbone + KV cache + hottest routed experts across all selected Arc GPUs.
2. **Host RAM (`--moe-host-gb <GiB>`):** Pinned RAM cache for warm routed experts. **Hard safety formula: `min(model_missing_gb, floor(host_ram_gb - max(12, host_ram_gb * 0.22)))`** — on `64 GB` (`~60.7 GiB` usable) RAM **never exceed `44`** (`36–40` desktop, `42` headless for DeepSeek, `44` for GLM-5.3); `96` on `128 GB` RAM; `112–208` on `256 GB` RAM. Run `xe-serve doctor --model <dir>` first so `RLIMIT_MEMLOCK` and Level-Zero `alloc_imported_host` stay healthy.
3. **Storage (`--engram-dir <dir>` + cold experts, automatic `O_DIRECT` + `XE_DSV41_COLD_URING=1` + `XE_DSV41_PREFILL_STREAM=1`):** Holds cold experts + the external FP8 Engram shards (`~189 GiB`). Keep Engram on NVMe (never host RAM). Repeat `--engram-dir /nvme1 --engram-dir /nvme2` to split across two drives.

> **Storage & `500 GB` disk guide (NVMe vs SATA SSD):**
> - **Total disk needed:** `2.25 bpw` + Engram = **`~340 GiB`** (fits `500 GB` with `~160 GiB` spare) · `2.5 bpw` + Engram = **`~365 GiB`** · `2.9 bpw` + Engram = **`~390 GiB`** (fits `500 GB` tightly — pass `--local-dir` and keep `HF_HOME` on the same drive or clear cache so HF doesn't double-store shards).
> - **SATA SSD (`~0.5 GB/s`) vs NVMe (`3–7 GB/s`):** Cold expert/Engram `O_DIRECT` misses are **`6–14×` slower** on SATA SSD. If you only have a SATA SSD: **(a)** always choose **`2.25` or `2.5 bpw`** + **`--moe-hot-profile`** (and `--dspark 0` on short cold prompts to avoid extra disk reads on rejected drafts) so warm experts stay in VRAM + RAM, or **(b)** run **`Qwen4-35B-A3B EXL3 4.17`** (`17 GiB`, 100% VRAM resident, zero disk streaming, `149–375 tok/s` on `2× B70`).

### Step 1: Pick ONE Checkpoint & Its Matching Engram (Never Mix `1214` and `1017`!)

**Option A — Latest `1214` (`763B`) — Sweet Spot (`2.5 bpw`, bundles `3 bpw` DSpark `mtp.*`), Best Quality (`2.9 bpw`), or Smallest (`2.25 bpw`, no `mtp.*`):**
```bash
# Pick ONE 1214 model:
#   Sweet spot (171.4 GiB, ~365 GiB total with Engram, mul1, bundles 3 bpw DSpark --dspark 5; best all-around on 1x/2x/4x 32 GB Arc Pro + 64-128 GB RAM):
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000 --local-dir ~/models/dsv41-1214-2.5
#   OR best quality (199 GiB, ~390 GiB total with Engram, bundles DSpark --dspark 5; best on 128+ GB RAM or 4x B70):
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw --local-dir ~/models/dsv41-1214-2.9
#   OR smallest 1214 (150 GiB, ~340 GiB total with Engram; omits mtp.* so run WITHOUT --dspark):
hf download joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw --local-dir ~/models/dsv41-1214-2.25

# Matching 1214 external FP8 Engram shards + inference/engram.py (~189 GiB, required for every 1214 upload above):
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --include "model-00047-of-00048.safetensors" --include "model-00048-of-00048.safetensors" --include "config.json" --include "inference/*" \
  --local-dir ~/models/dsv41-1214-engram

# One-time metadata helper (required if the EXL3 folder has no inline engram_meta.safetensors).
# Set EXL3_DIR to the one checkpoint directory you downloaded above:
EXL3_DIR=~/models/dsv41-1214-2.5
python3 tools/dsv41_engram_meta.py --inference-dir ~/models/dsv41-1214-engram/inference \
  --config ~/models/dsv41-1214-engram/config.json --tokenizer "$EXL3_DIR" \
  --out "$EXL3_DIR/engram_meta.safetensors"
```

**Option B — `1017` (`748B`) `2.25 bpw` — Fastest Out-of-the-Box with DSpark on `64 GB` RAM (`145 GiB`, bundles `mtp.*`):**
```bash
# 1017 EXL3 2.25bpw (~145 GiB, bundles DSpark --dspark 5):
hf download turboderp/DeepSeek-V4.1-Flash-1017-exl3 --revision 2.25bpw --local-dir ~/models/dsv41-1017-2.25
# Matching 1017 Engram shards ONLY (never mix 1214 Engram shards with a 1017 model!):
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --include "model-00047-of-00048.safetensors" "model-00048-of-00048.safetensors" \
  --local-dir ~/models/dsv41-1017-engram
```
*(Incompatible uploads rejected fail-closed: `mcg` codebooks, hybrid FP8-dense+`.mcg`, and Apple `SiOQ`.)*

### Inspect Before Downloading (Optional, No Model Shards)

```bash
python3 tools/xe_check_hf_quant.py Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000 --vram-gb 32 --gpus 2 --ram-gb 64 --disk-gb 500
```

### Step 2: Pick Your Exact VRAM × RAM Launch Row

| GPU VRAM | Host RAM | Best Quant | Exact Flags (`xe-serve serve --model <dir> --engram-dir <engram> ...`) |
|---|---|---|---|
| **1× 32 GB** (`B65`/`B70`) | `64 GB` | **`2.5 bpw` sweet spot** (`~365 GiB` disk) or `2.25 bpw` (`~340 GiB`) | `--moe-host-gb 36 --max-seq 65536 --dspark 5 --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85` |
| **1× 32 GB** (`B65`/`B70`) | `128 GB` | **`2.5 bpw` sweet spot** or `2.9 bpw` quality | `--moe-host-gb 96 --max-seq 65536 --dspark 5 --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85` |
| **2× 32 GB** (`64 GB` VRAM) | `64 GB` (DDR4/DDR5) | **`2.5 bpw` sweet spot** (`~365 GiB` disk) or `2.25 bpw` | `--pp auto --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 --yoco-prefill-keep auto --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85` *(use `36` on desktop; NEVER `> 44` on `64 GB` RAM)* |
| **2× 32 GB** (`64 GB` VRAM) | `128 GB` | `2.9 bpw` (quality) or **`2.5 bpw` sweet spot** (high residency) | `--pp auto --devices all --moe-host-gb 96 --max-seq 131072 --dspark 5 --yoco-prefill-keep auto --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85` |
| **4× 32 GB** (`128 GB` VRAM) | `64 GB` | `2.25`/`2.5 bpw` (high VRAM+RAM residency) or `2.9 bpw` (~80% VRAM+RAM) | `--pp auto --devices all --moe-host-gb 36 --max-seq 131072 --dspark 5 --yoco-prefill-keep auto --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85` *(NEVER `> 42` on `64 GB` RAM!)* |
| **4× 32 GB** (`128 GB` VRAM) | `128–256 GB` | `2.9 bpw` (100% resident) or official `FP8/MXFP4` | `--pp auto --devices all --moe-host-gb 96\|208 --max-seq 131072 --dspark 5 --yoco-prefill-keep auto --prefix-cache --compact-threshold 0.85` |

> **DSpark (`--dspark`) & YOCO:** Omit `--dspark 5` if your checkpoint omits `mtp.*` (such as `joaosump` `1214 2.25bpw`). **Never use `--dspark 10` on `64 GB` RAM offload** — rejected drafts pull extra cold experts over NVMe. Among speculative depths (`K = 1..5`), `--dspark 5` is fastest (`2× B70`, real sampling `T=1.0, P=0.95`, 100% bit-exact `ndiff = 0`: **`33.06 tok/s`** peak PP2 decode / `27.8–33.06` warm, `0.58 s` warm TTFT, `15.92 tok/s` at `40K` EP2, **`1,183–1,271 tok/s`** `40K` PP2 prefill with `--yoco-prefill-keep auto`). Many-core (`>= 16c`, 4–8 ch) hosts can also test opt-in `XE_DSV41_CPU_COLD=1..8`. On short cold prompts or SATA SSDs, `--dspark 0` can be faster. `--moe-hot-profile` speeds up restarts **`2.0–2.8×`** (`15.30 → 5.51 s` TTFT).

### GLM-5.3-Flash (`318B` EXL3 `2.5 bpw` + Layer-45 MTP): PP2 vs EP2

| GPU VRAM | Host RAM | Best Mode | Exact Flags (`xe-serve serve --model <dir> ...`) | Verified (`2× B70`, Real Sampling) |
|---|---|---|---|---|
| **2× 32 GB** (`64 GB` VRAM) | `64 GB` | **PP2 (`--pp auto`) — Decode Winner** | `--pp auto --devices all --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072` *(use `40` desktop)* | **`22.50 tok/s`** `Code` / **`17.90`** `32K` / **`16.99`** `16K` (100% VRAM+RAM fit, `0` repeat NVMe) |
| **2× 32 GB** (`64 GB` VRAM) | `64 GB` | **EP2 (`--ep 2`) — `16K–32K` Prefill Winner** | `--ep 2 --devices all --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072` | **`1,230–1,283 tok/s`** `16K–32K` prefill · **`20.27 tok/s`** decode (`144` experts/rank) |
| **2× 32 GB** (`64 GB` VRAM) | `128+ GB` | **PP2 or EP2** (both 100% VRAM+RAM fit) | `--pp auto` or `--ep 2` + `--devices all --moe-host-gb 60 --mtp-k 2 --prefix-cache --max-seq 131072` | Zero repeat NVMe reads in both modes |

> **GLM-5.3-Flash speculative rule:** Use **`--mtp-k 2`** — it beats `--mtp-k 3` by **`+16.3%`** under real sampling on PCIe offload (and stacks with default `XE_GLM5_SOLOSPEC=auto`). **Never set `XE_GLM5_MTP_CONF=0.35` at `T=1.0`** (keep default `0.0`). If your repack stripped layer 45, extract it with `tools/extract_glm5_mtp_sidecar.py` and pass `--mtp-weights <dir>`.

## 7. Other models

| Model | Command | Evidence |
|---|---|---|
| **Gemma-4 12B** (XeBit4 or EXL3), `8.82 GiB` at `32K` | `xe-serve serve --model <dir> --dflash <drafter> --dflash-k 4 --prefix-cache --max-seq 32768 --kv-dtype bf16-shared` | `v0.19.0`: `4×` split-K `D=512` SLM `32K` DFlash **`56.21 → 63.76 tok/s` (`+13.43%`, `+0.00 GiB` VRAM)** + `--max-concurrent 2..16` batching. EXL3 `4K`: `56.82` decode / `2,423` prefill / `88.53` DFlash (`6.95 GiB`) |
| **LiquidAI `LFM3-1.7B` + `DFlash-2`** (`#385`, `4.14 GiB`) | `xe-serve serve --model <lfm3-dir> --dflash <lfm3-dflash2-dir> --dflash-k 15 --max-seq 32768` | `v0.19.0` (`1× B70`, `T=0.1, K=50, rep=1.1`): `4K` prefill **`20,429.9 tok/s`** · plain **`134.87`** → `DFlash-2 K=15` **`182.16 tok/s` (`1.35×`)** · `3.50 → 4.14 GiB` VRAM · greedy `ndiff = 0` (`128/128`, `drafted=450`) |
| **Qwen3.8-27B** EXL3, Llama-3.1 8B EXL3 | see [`EXL3-CONVERSION-GUIDE.md`](EXL3-CONVERSION-GUIDE.md) (prefix cache ON by default) | Qwen3.8 `2,561` prefill / `28.99` decode at `4K` (`XE_GDN_SSTATE=bf16` fused core `0-ULP` verified); Llama `4,734` / `94.66` |
| **NemotronH / Cascade-3 `30B-A3B`** (`1× B70`) | `xe-serve serve --model <dir> --max-concurrent 8` *(or `--dflash <drafter> --dflash-k 7`, SSM prefix cache ON by default)* | `v0.19.0` (`1× B70`, `T=1.0, P=0.95, K=0`): **`2.18×` INT8 DPAS prefill (`#396`: `16,381` `4K` / `14,121` `16K` / `9,081` `64K`, `XE_NO_NH_W8A8_PREFILL=1` rollback)** + **`C=1` `125.11` → `C=8` `361.07 tok/s` (`2.89×`, `0.177 s` med TTFT, `8/8` exact)** |
| **Muse Glimmer 1.5 `30B`** (EXL3 / INT4 QAT + `DFlash-2`) | `xe-serve serve --model <dir> --dflash <drafter> --dflash-k 11 --kv-quant int4 --max-seq 262144` | `v0.19.0` (`1× B70`, EXL3 `4.0bpw`, `T=1.0, P=0.95, K=64`): `C=1` plain **`35.11` → `DFlash-2 K=11` `66.36 tok/s` (`1.89×`, `ndiff = 0`)** · **`C=8` `221.70` (`6.31×`) / `C=16` `344.65 tok/s` (`9.82×`)** · `XE_MUSE_KV_ZEROCOPY=1` (`C=8`, BF16 KV, no DFlash): `-35.5%` KV VRAM, `-42.5%` TTFT |
| **Qwen3.8-Flash-Next 180B** XeBit3 / EXL3 | `xe-serve serve --model <dir> --moe-cache-slots auto --moe-host-gb 16 --prefix-cache --max-seq 262144 --no-vision` *(or `--pp auto --devices all` on `2×`)* | `v0.19.0` **Union VRAM+RAM residency (`#400`, `XE_MOE_UNION=1` default ON, `ndiff = 0`):** native `1× B70` (`--moe-host-gb 16`, EXL3 `2.50 bpw`) **`70.53`** plain (`2.18×`) / **`87.06`** MTP-K3 (`2.21×`) / **`2,534.6`** `5.4K` prefill (`5.45×`, `11.90×` short); `VRAM-cap sim on B70` (`15 GiB`): `1.67×–2.72×` prefill / `1.03×–1.14×` decode |
| **NemoChonk Nano `95B` EXL3 / MXFP4** (`2× B70`) | EXL3: `--tp 2 --mtp-k 2` or `--pp auto --devices all --mtp-k 2` · MXFP4: `--tp 2 --max-concurrent 16` | `v0.19.0` (`2× B70`): EXL3 (`#399`, `T=1.0, P=0.95, K=0`) `--tp 2` **`6,681` `4K` prefill (`+72.2%`)** / **`136.09`** (`127.39` @ `4K`, **`+52.4%`**) MTP-K2 · `--pp auto` **`5,048`** `4K` prefill (`+52.5%`, `2,048` chunk) / **`118.67`** MTP-K2; MXFP4 (`#397` SWAR) **`+3.4%`** serial (`105.88`) + `C=16` `244.75` (`ndiff = 0`) |
| **Gemma-4-26B-A4B** | `xe-serve serve --model <dir> --moe-cache-slots auto --prefix-cache --max-seq 32768` | `VRAM-cap sim on B70` (`9.2 GiB`): `80.0 tok/s` (`v0.6.0`) |

## 8. Agent quick flags & `v0.19.0` flag decision guide

> **Most users:** skip manual tuning and run `xe-serve quickstart` or `xe-serve run --model <dir>`. Use the table below only for targeted overrides.

| Goal | Flags / env | When to use (and when NOT to) |
|---|---|---|
| **Zero-VRAM Qwen4 Vision (`10–12 GB` cards)** | `--vision-residency cpu` (`#333`) | **Use** on tight `B570`/`B580` rigs that need Qwen4 image inputs at `0.0 MiB` VRAM (AVX-512BF16 + scalar fallback). **Skip** on `24–32 GB` cards where GPU ViT fits. |
| **Free `2.50 GiB` VRAM on Muse EXL3 (`16–24 GB` cards)** | `XE_EMBED_HOST=1` (`#371`) | **Use** on Muse Glimmer 1.5 EXL3/BF16 checkpoints to keep BF16 `embed_tokens` in pinned host RAM (`ndiff = 0`; fits EXL3 `3.0 bpw` + DFlash-2 at `128K` on `1× Pro B50`). **Skip** on packed INT4 QAT checkpoints. |
| **Multi-agent shared prefix (`C=2..8`, Qwen4)** | `XE_KV_ZEROCOPY_PREFIX=1` | **Use** when 2–8 agents share a long repo/system prompt without `--dflash` (`9.45×` lower KV VRAM / `-89.4%` and `-18.1%` TTFT on `1× B70`, `8/8` serial & `8/8` `C=8` exact). **Skip** for single-user (`C=1`) or with `--dflash` (fails closed). |
| **Multi-agent shared prefix (`C=2..8`, Muse)** | `XE_MUSE_KV_ZEROCOPY=1` | **Use** on single-GPU BF16 KV Muse without `--dflash` (`-35.5%` KV VRAM, `-42.5%` TTFT, `1.44×` agg, `8/8` serial exact). **Skip** with `--dflash` (fails closed). |
| **Pinned-host RAM headroom (`16–32 GB` PCs)** | `XE_HOST_PIN_HEADROOM_MB=<MiB>` | Default `4096` (`4 GiB` `MemAvailable` floor, `#376`). Override only if needed; lowering below `4096` warns because pinned DMA cannot be swapped. |
| **`10–16 GB` Arc cards (`B570`/`B580`/`Pro B50`)** | `--moe-hot-profile <file.xeh1>` *(pre-build with `tools/xe_moe_profile_xeh1.py`)* | **Use** whenever MoE experts spill to RAM/NVMe. **Skip** on `100%`-resident `24–32 GB` cards. |
| **NemotronH multi-user (`C=2..8`)** | `--max-concurrent 8` | **Use** for multi-user/agent serving (`361.07 tok/s`, `2.89×`, `8/8` exact). **Skip** for single-user local chat (`--max-concurrent 1`). |
| **`1M–4M` context on one card** | `--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1` + `XE_QSA_INDEX=crht2b` | **Use** `XE_QSA_INDEX=crht2b` at `256K–4M` (`7.53×` smaller QSA index: `2.50 GiB → 340 MiB` @ `4M`, `20/20` NIAH @ `131K`). **Skip** at `<= 64K`. |
| **L2-resident compact draft head** | `XE_DFLASH_L2_HEAD=1` (Qwen4) / `XE_MUSE_DFLASH_L2_HEAD=1` (Muse) | **Use** only with a corpus-frequency vocab map (`>= 92%` hit). **Keep OFF** on cold prose without a vocab map. |
| **Stable latency during long prefill** | `--prefill-layer-slice 2` | Cuts concurrent decode stutter `p99` TBT by `9.25×` (`exact = True`). |
| **`C=16..32` serving (`24–32 GB` cards)** | `--max-concurrent 32 --kv-quant int8`, `XE_GDN_SSTATE=bf16` | Halves GDN recurrent state VRAM (`60 → 30 MiB/slot`). **Skip** on native B580 `15K–66K` single-stream (`#151`). |
| **Faster `--tp 2` prefill** | `--tp-collective-dtype int8` | `M > 32` only; halves collective bandwidth. |
| **Cap host RAM (`16 GB` PCs)** | `--moe-host-gb 4` | Prevents OOM on `16 GB` RAM hosts (`LM4` PLE + NVMe spillover). |
| **Cap thinking tokens / compaction** | `--thinking-token-budget <N>`, `--compact-threshold 0.85` | Bounds runaway reasoning and exposes `X-Xe-Context-*` pre-overflow headers. |
| **EXL3 prefill precision** | `--exl3-prefill-dtype auto\|fp16\|int8` | `auto` uses lossless INT8 L2-Strip on `<= 5 bpw` Qwen3.5/3.8 & Llama, exact FP16 on Gemma-4 12B & `>= 6 bpw`; `fp16` forces exact FP16 everywhere. |
| **Rollback switches (`v0.19.0`)** | `XE_MOE_UNION=0`, `XE_NO_NH_W8A8_PREFILL=1`, `XE_NC_X3_TIER=1` | Leave unset (all ON by default). Use only to A/B or roll back Union VRAM+RAM residency (`#400`), Cascade-3 INT8 DPAS prefill (`#396`), or NemoChonk GPU-resident EXL3 slabs (`#399`). |

Full flag list: [`CLI-REFERENCE.md`](CLI-REFERENCE.md) · Upgrade summary: [`AGENT-UPGRADE-v0.19.0.md`](AGENT-UPGRADE-v0.19.0.md).

## 9. Submit native results (B570 / B580 / Pro B50 / Pro B60 / B65)

We own Arc Pro B70s only, so every other card's rows above are `VRAM-cap sim on B70` or community receipts. Run `python3 tools/xe_release_bench.py report` (sanitized, never auto-uploads) and use the [Native Hardware Benchmark](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml) form, or open a PR on this guide. Submissions are credited by GitHub handle.
---

## Troubleshooting: Stopping Reasoning Loops & Overthinking

Local reasoning models (Qwen4, Muse, Cascade-3, DeepSeek, GLM-5) can occasionally get stuck repeating phrases or second-guessing inside `<think>` blocks. We intentionally do **not** force-close thinking by default because aggressive automatic closing reduces math and coding accuracy. Use these built-in controls instead:

1. **Always use real model-card sampling** (for example `T=1.0, top_p=0.95, top_k=20` on Qwen4) — never run interactive chat with `--greedy` (`T=0`), which strongly amplifies loops.
2. **Hard-stop degenerate repetition loops:** pass **`--repetition-guard`** (or `"repetition_guard": true` per request) to abort any 2..8-token block repeated 8 times in a row with `finish_reason: "repetition"` and immediately free the GPU slot (leave off for intentionally repetitive JSON/tables).
3. **Cap runaway thinking gracefully:** add **`--thinking-token-budget 2048 --thinking-budget-message default`** (or `--reasoning-effort low|off` / `--no-think` when you want direct answers).
4. **Mild repetition damping:** if a specific quant loops on long prose, add a gentle `--presence-penalty 0.2..0.5` (avoid large penalties that degrade code).
