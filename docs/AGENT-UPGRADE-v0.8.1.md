# Agent & Operator Upgrade Guide — `xe-serve v0.8.1`

> **Upgrading from `v0.8.0`?** **Zero kernel changes!** `v0.8.1` reuses the exact `v0.8.0` kernel pack (`KERNEL_PACK_VERSION="v0.8.0"`, SHA-256 `fab5e69a73f725eb7a039cb37e28818496f356c5b293d3f882f38e23350c04e8`). Only the C++ binary rebuilds (or pull the new GHCR Docker tag).
> Coming from `v0.7.x`? See [`docs/AGENT-UPGRADE-v0.8.0.md`](AGENT-UPGRADE-v0.8.0.md) — `./install.sh` automatically fetches the verified `v0.8.0` kernel pack.

---

## 1. Upgrade Commands

### Native Linux (Recommended)
```bash
cd /path/to/xe-serve
git pull --ff-only
./install.sh --install-bin          # reuses existing v0.8.0 kernels/, rebuilds C++ binary only
xe-serve --version                  # xe-serve 0.8.1
```

### Docker (Official GHCR Image)
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.8.1   # or :latest
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:v0.8.1 \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table /models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --host 0.0.0.0 --port 8000
```

---

## 2. What Changed in `v0.8.1`

### A. Updated Upstream `1207` Qwen4 MTP Head + `--mtp-weights <file>` Override
Upstream `Qwen/Qwen4-35B-A3B` refreshed its 65-tensor MTP head (`1207` weights), raising multi-step acceptance dramatically (`d1: ~51% -> 77–84%`, `d2: ~30–44% -> 64–86%`) so `--mtp-k 3` is now strictly faster than `K=2` across every domain while remaining bit-exact (`ndiff = 0`).

- **Fresh Hugging Face downloads already include it:** All four published tiers (`SergiioB/Qwen4-35B-A3B-XeBit4.3`, `XeBit4.9`, `XeBit6.1`, `XeBit8.6`) have the quantized `XeBit4` `1207` MTP head baked directly into their single MTP shard + updated `tensor_sha256_manifest.json`.
- **Existing users (no need to re-download 4.3 GB shards):** Download the `440.9 MiB` standalone file once and pass `--mtp-weights`:
  ```bash
  hf download SergiioB/Qwen4-35B-A3B-PLE qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE
  # SHA-256: 99c4643aded8363e8eaaf9c011ad9464730ca402bc4c99ece86346ee2e1a9229

  xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
    --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
    --mtp-weights ~/models/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors \
    --mtp-k 3 --max-seq 393216
  ```
- **Fail-closed guards:** `--mtp-weights` rejects non-Qwen4 models, `--no-mtp`, `--dflash`, `--pp > 1`, missing files, and files containing any non-`mtp.*` tensor or missing required MTP keys.

**Measured `1207` MTP vs Old MTP (`xe-serve v0.8.1`, greedy 256 tok, `ndiff = 0`):**

| Setup *(Measurement Receipt)* | Plain / Serial | DFlash-2 `K=7` | Old MTP `K=3` | **New `1207` MTP `K=2`** | **New `1207` MTP `K=3`** |
|---|---:|---:|---:|---:|---:|
| **`1× Arc Pro B70`** (`XeBit4.9`, 4-domain mean, native `v0.8.1`) | `117.1` | `183–247` | `173.9` | **`189.6`** (`+6.1%`) | **`202.2`** (`+16.3%`, peak **`223.4`** edit) |
| **`2× Arc Pro B70 --tp 2`** (`XeBit4.9`, code, native `v0.8.1`) | `142.7` | `222–315` | `204.9` | **`240.5`** (`+10.5%`) | **`256.0`** (**`+24.9%`**, `2.93 tok/step`) |
| **`B580-cap 11.2 GiB`** (`XeBit4.3`, code / prose, capped-B70 `v0.8.1`) | `92.0 / 97.3` (`K=128`) | `131.2 / 117.4` (`K=104`) | `117.8 / 109.6` (`K=117`) | **`135.5 / 131.3`** (`K=117`) | **`141.7 / 128.5`** (`K=117`, beats DFlash-2!) |
| **`B50-cap 15.0 GiB`** (`XeBit4.3`, code / prose, capped-B70 `v0.8.1`) | `94.3 / 97.3` (`K=199`) | `163.2 / 135.3` (`K=176`) | `137.6 / 120.6` (`K=189`) | **`150.2 / 136.7`** (`K=189`) | **`160.5 / 136.0`** (`K=189`) |

> **Low-VRAM (`12–16 GB` B580 / Pro B50) takeaway:** Because `1207` MTP uses only `11` MoE cache slots (`~0.5 GiB`, zero extra drafter repo) vs `24` slots (`~1.2 GiB`) for DFlash-2, `--mtp-k 2` (general) or `--mtp-k 3` (coding) beats both plain `--no-mtp` and DFlash-2 on `11.2 GiB` B580-cap across both code and prose (`B70 --vram-cap` fit; native `bmg_g21` runs welcome on Discord/Issues). Keep `--no-mtp` only for ultra-tight `10 GB` B570 or max-KV fits.

### B. DFlash-2 Tier-2 Prefix Cache Fixed for Prompts `> 2,048` Tokens
Previously (`v0.8.0`), Qwen4 DFlash-2 (both single-slot and `--max-concurrent 2`) skipped all Tier-2 mid-prompt checkpoints whenever `n_prompt > 2,048` (`sliding_window`). In long coding sessions (e.g. `124K`-token chats where the harness strips `<think>` on follow-up, forcing Tier-2 restore), DFlash-2 reused **0%** of prior turns while MTP reused `~124K`.

- `v0.8.1` adds `Q4DFlashIngestTracker` (`src/qwen4_prefix_cache.hpp`): DFlash-2 ingests only the `2,048`-token window immediately preceding each active Tier-2 checkpoint (**system split**, **ladder rungs**, and **tail checkpoint**) plus the prompt end — skipping unused middle tokens while capturing bit-exact (`ndiff = 0`) snapshots at any context length (`8K` to `1M`).
- **Dual 124K+ chat tip:** Prefer **`--kv-quant int8`** with the default `4096 MiB` cache (verified `4/4` follow-up hits on two concurrent `124K` chats in `5.1 s`, `0.16 s / 1.27 s` TTFT, `23.7 GiB` VRAM, `10.3 GiB` RAM). If you stay on BF16 KV and pass `--prefix-cache-mb 8192`, **check the effective cache budget in the startup log** — explicit budgets are capped at `25%` of `MemAvailable` at startup, so host page-cache variation can clamp `8192 MiB` below the `~7.7 GiB` needed to hold both `124K` chats plus ladder checkpoints without eviction.

---

## 3. Quick Card Picker (`v0.8.1`)

| If You Own... | Best Default Model | Context Window | Observed / Expected Speed *(Measured On)* | Ready-to-Run Flags (`xe-serve serve ...`) |
|---|---|---|---|---|
| **1× Arc B570** (`10 GB`) | `Gemma-4 12B Dense (XeBit4)` + DFlash *(100% resident, `8.82 GiB` @ `32K`, `v0.8.0`)* or `Qwen4-35B-A3B-XeBit4.3` | `32K` (`64K–128K` Qwen4 w/ `--kv-quant int8`) | `~60–75 tok/s` derived (32 GB RAM) / `~45–60` (16 GB RAM) *(B70 `--vram-cap 9.2 GiB`, `v0.6.0`; needs native B570 test)* | `--moe-cache-slots auto --max-seq 32768 --no-vision --no-mtp` |
| **1× Arc B580** (`12 GB`) | `Qwen4-35B-A3B-XeBit4.3` *(with `1207` MTP)* or `Gemma-4 12B Dense` | **`32K`** BF16 KV · **`128K`** w/ `--kv-quant int8` | **Native plain (`v0.6.0`, `#43`):** **`68–72 tok/s`** (`0–32K`), **`59.2`** @ `119K` · **Capped-B70 `11.2 GiB` (`v0.8.1`):** **`1207` MTP `K=2/3` beats DFlash-2 (`+35–54%` vs plain)** *(needs native B580 `1207` MTP test)* | `--moe-cache-slots auto --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision` *(use `--mtp-k 3` for code; `--no-mtp` for max cache slots)* |
| **1× Arc Pro B50** (`16 GB`, 70W LP) | `Qwen4-35B-A3B-XeBit4.3` *(with `1207` MTP)* or `Gemma-4 12B Dense` | **`64K`** BF16 KV (`128K+` w/ `--kv-quant int8`) | **Native plain (`v0.6.0`, `#40`):** **`39–44 tok/s`** flat (`1.5K–64K`), **`4,017 tok/s`** eff. prefill · **Capped-B70 `15.0 GiB` (`v0.8.1`):** **`1207` MTP `K=2/3` (`+40–70%` vs plain)** *(needs native B50 `1207` MTP test)* | `--moe-cache-slots auto --moe-host-gb 14 --mtp-k 2 --max-seq 65536 --no-vision` |
| **1× Arc Pro B60** (`24 GB`) | `Qwen4-35B-A3B-XeBit4.3` or `XeBit4.9` *(100% resident)* | **`224K`** (`4.3`) / **`112–128K`** (`4.9`) | **Native (`v0.4.1/v0.4.2`, `#3`):** **`95–105 tok/s`** plain · **`170 tok/s`** DFlash-2 · built-in `1207` MTP `K=3` requires no extra drafter | `--dflash --dflash-k 7 --max-seq 131072` *(or `--mtp-k 3` with zero drafter download)* |
| **1× Arc Pro B65 / B70** (`32 GB`) | `Qwen4-35B-A3B-XeBit4.9` *(default)* or `XeBit6.1` Ultra | **`384K`** (`4.9`) / **`192–224K`** (`6.1`) | **Native B65 (`v0.6.0`, `#36`):** `109 tok/s` · **B70 (`v0.8.1`):** `117 tok/s` serial · **`202.2 tok/s`** mean (`223.4` edit) **`1207` MTP `K=3`** · **`183–247 tok/s`** DFlash-2 (`--max-concurrent 2` + `>2048` Tier-2 cache fixed) | `--dflash --dflash-k 7 --max-concurrent 2 --prefix-cache-mb 8192 --max-seq 393216` *(or `--mtp-k 3` without DFlash)* |
| **2× Arc Pro B50 / B60 / B70** (`--tp 2`) | `XeBit4.9` (`2× B50`) · `XeBit6.1` Ultra (`2× B60/B70`) · `XeBit8.6` Max | **`256K`** (`2× B50`) · **`768K`** (`2× B60`) · **`1M + Vision`** (`2× B70`) | **Native `2× B60` (`v0.4.2`, `#3`):** `126–142` / `211–220 tok/s` · **`2× B70` (`v0.8.1`):** `143 tok/s` serial · **`256.0 tok/s`** **`1207` MTP `K=3`** · **`222–315 tok/s`** DFlash-2 | `--tp 2 --dflash --dflash-k 7 --max-seq 1048576` *(or `--tp 2 --mtp-k 3`)* |
| **16 GB Host RAM PC** (any 10–16 GB Arc) | `Qwen4-35B-A3B-XeBit4.3` + `LM4` (`9.54 GiB`) NVMe PLE | `32K` (`64K–128K` w/ `--kv-quant int8`) | Zero-bounce 3-tier `VRAM → RAM → O_DIRECT NVMe` (`ndiff = 0`, verified `v0.6.0/v0.8.0`) | Add `--moe-host-gb 4 --ngram-table .../ngram_lm4_row128.bin` |
