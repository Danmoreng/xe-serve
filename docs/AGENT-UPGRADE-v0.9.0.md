# Agent & Operator Upgrade Guide — `xe-serve v0.9.0`

> **Kernel Pack Upgrade (`v0.8.x` -> `v0.9.0`):** `v0.9.0` ships a new 0-spill Xe2 kernel pack (`KERNEL_PACK_VERSION="v0.9.0"`, SHA-256 `3887ef0ce9f699bc9cbf836acd9efef8095e518862a6da2b95a762de9cfdaff2`, 57 files across 19 modules, `0 B` spill on `bmg_g21` and `bmg_g31`) with PR `#53`'s Qwen4 prefill & decode optimizations. `./install.sh --install-bin` automatically fetches or rebuilds the pack.

---

## 1. Upgrade Commands

### Native Linux (Recommended)
```bash
cd /path/to/xe-serve
git pull --ff-only
./install.sh --install-bin          # fetches verified v0.9.0 kernel pack (or builds w/ ocloc) & installs binary
xe-serve --version                  # xe-serve 0.9.0
```

### Docker (Official GHCR Image)
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.9.0   # or :latest
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:v0.9.0 \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table /models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --max-concurrent 4 --mtp-k 3 --max-seq 262144 --host 0.0.0.0 --port 8000
```

---

## 2. What Changed in `v0.9.0`

### A. Unified Paged KV Pool (`#25`, `--kv-unified` / `--kv-pool-mb`) + Priority Prefill Preemption
- **Hardware-MMU 2 MiB Paged KV Pool:** Automatically enabled when `--max-concurrent > 1` on resident Qwen4 (`TP=1`, `TP=2`, `PP`). Slots reserve virtual address ranges while sharing one physical VRAM pool — `8 × 262,144` virtual slots (`2.1M` virtual tokens) boot in `20.23 GiB` base VRAM + one `9.07 GiB` (`~409K` pooled BF16 tokens) pool, and dual-slot DFlash-2 (`C=2`) uses `20.56 GiB` (less than static `C=1`'s `21.71 GiB`). Pass `--kv-pool-mb <N>` to cap pool VRAM or `--no-kv-unified` for static per-slot KV.
- **Priority Prefill Preemption:** Short prompts (`<= 4,096` remaining tokens) preempt long prefills (`> 16,384` tokens) at chunk boundaries (`2 s` anti-starvation). Verified on `1× B70`: a short prompt arriving `200 ms` into a `28K` cold prefill finishes in **`0.28 s` vs `8.15 s`** (`29×` faster TTFT).

### B. Batched Multi-Slot `1207` MTP (`C = 1..4`) + PR `#53` Kernel Speedups (`@Danmoreng`)
- Concurrent requests no longer drop MTP when `active.size() > 1`: `C=2` runs batched `K=3` (`8` verify rows) and `C=3..4` runs batched `K=1` (`6..8` rows) in one GPU pass (`ndiff = 0` vs `C=1` across `C=1, 2, 4, 8`).
- **Measured on `1× Arc Pro B70` (`XeBit4.9`, `8 × 256K` unified KV, `1207` MTP `K=3`, greedy `ndiff = 0`):**

| Concurrency | `v0.8.1` Aggregate | **`v0.9.0` Aggregate** | Per-User Speed | Delta |
|---|---:|---:|---:|---:|
| `C=1` (serial / `1207` MTP `K=3`) | `117.3` / `202.2` | **`124.1` / `211.2 tok/s`** | `211.2 tok/s` | **`+5.8%`** serial / `+4.5%` MTP |
| `C=2` (`1207` MTP `K=3`) | `172.2` *(MTP dropped)* | **`288.3 tok/s`** | **`144–158 tok/s`** | **`+67.5%`** |
| `C=4` (`1207` MTP `K=1`) | `250.5` *(MTP dropped)* | **`312.9 tok/s`** | **`78–85 tok/s`** | **`+24.9%`** |
| `C=8` (non-MTP + fused Hadamard fix) | `319.1` | **`334.9 tok/s`** | **`42–44 tok/s`** | **`+5.0%` + `ndiff = 0`** |

- **PR `#53` long-context & kernel wins (`1× B70`, `XeBit4.9`, `ndiff = 0`):** `128K` `qwen4_qsa_topk512_select` `2.193 -> 0.459 ms` (`4.78×` faster), `8K` DFlash-2 `K=7` `395.8 tok/s`, `128K` `1207` MTP `K=3` `218.1 tok/s`.

### C. COW Tier-2 KV Deduplication (`#50`), Cache-Miss Inspector & Anthropic `cache_control`
- **COW Tier-2 KV Blocks (`#50`):** Overlapping `1,024`-token QSA KV / indexer blocks are shared via immutable `shared_ptr` across ladder rungs (`8K / 16K / 32K / 64K`) and multi-turn turns (`20.8K` restore in `0.43 s` vs `4.10 s` cold = `9.62×` speedup, `ndiff = 0`). Explicit `[WARNING]` is now logged whenever `--prefix-cache-mb` is clamped by `25% MemAvailable`.
- **Cache-Miss Inspector:** Responses include `X-Xe-Cache-Status`, `X-Xe-Cache-Matched`, `X-Xe-Cache-Miss-Pos`, `X-Xe-Cache-Miss-Reason` headers (plus `timings.cache_miss_*` JSON).
- **Anthropic `cache_control`:** `"cache_control": {"type": "ephemeral"}` on `/v1/messages` pins exact Tier-2 snapshot boundaries across `system`, `user`, `tool_result`, and `assistant` blocks.

### D. `#49` MTP Layer-Major Prefill + Gemma-4 / Qwen3 Cross-Architecture Wins
- **Layer-Major Prefill with `--mtp-k > 0` (`#49`):** Under `--moe-cache-slots`, MTP prefill now uses layer-major superchunks instead of chunk-major (`360 -> 200` chunks `-44%`, H2D `36.23 -> 24.84 GiB` `-31.4%`, `B580`-cap `8.5K` prefill `1,867 -> 2,386 tok/s` `+27.8%`, `ndiff = 0`).
- **Gemma-4 & Qwen3 Hybrid:** Wired `attn_gqa_bf16_d256_pf` (default ON) and zero-copy Tier-1 live-slot prefix reuse (`cached_tokens` + `X-Xe-Cache-Status: live`). Verified on Gemma-4 12B Dense + DFlash `K=4`: `3,864` cached tokens (`3.09 s -> 0.60 s` = `5.15×` faster, `ndiff = 0`).
- **Correction (2026-12-10):** the `ndiff = 0` statement above does not hold for repeated greedy requests served from the live prefix cache; they can differ from a cold run. Measured 2026-12-10 on Gemma-4 12B XeBit4: budget-32 run, `265` cold vs `349` live tokens; with `--no-prefix-cache`, `3/3` runs were identical; `v0.13.0` without a budget, `~616` cold vs `~533` live tokens. Use `--no-prefix-cache` when greedy repetitions must match until this is fixed.

---

## 3. Quick Card Picker (`v0.9.0`)

| If You Own... | Best Default Model | Context Window | Observed / Expected Speed *(Measured On)* | Ready-to-Run Flags (`xe-serve serve ...`) |
|---|---|---|---|---|
| **1× Arc B570** (`10 GB`) | `Gemma-4 12B Dense (XeBit4)` + DFlash *(100% resident, `8.82 GiB` @ `32K`)* or `Qwen4-35B-A3B-XeBit4.3` | `32K` (`64K–128K` Qwen4 w/ `--kv-quant int8`) | `~60–75 tok/s` derived (32 GB RAM) / `~45–60` (16 GB RAM) *(B70 `--vram-cap 9.2`, `v0.6.0`; needs native B570 test)* | `--moe-cache-slots auto --max-seq 32768 --no-vision --no-mtp` |
| **1× Arc B580** (`12 GB`) | `Qwen4-35B-A3B-XeBit4.3` *(w/ `1207` MTP)* or `Gemma-4 12B Dense` + DFlash `K=4` | **`32K`** BF16 KV · **`128K`** w/ `--kv-quant int8` | **Native (`v0.8.0/v0.8.1`, `#43`/`#49`, `@vogeligor-oss`):** Qwen4 `1207` MTP **`98–123 tok/s`** (`0–32K`, `ndiff=0`, beats DFlash-2); Gemma-4 12B **`40.8 -> 73.2 tok/s`** DFlash `K=4` (`96.1` batched) · `v0.9.0` adds `+27.8%` MTP prefill | `--moe-cache-slots auto --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision` *(use `--mtp-k 3` for code)* |
| **1× Arc Pro B50** (`16 GB`, 70W LP) | `Qwen4-35B-A3B-XeBit4.3` *(w/ `1207` MTP)* or `Gemma-4 12B Dense` | **`64K`** BF16 KV (`128K+` w/ `--kv-quant int8`) | **Native plain (`v0.6.0`, `#40`, `@VisorDTE`):** **`39–44 tok/s`** flat (`1.5K–64K`), **`4,017 tok/s`** eff. prefill · **Capped-B70 `15.0 GiB` (`v0.8.1`):** **`1207` MTP `K=2/3` (`+40–70%` vs plain)** | `--moe-cache-slots auto --moe-host-gb 14 --mtp-k 2 --max-seq 65536 --no-vision` |
| **1× Arc Pro B60** (`24 GB`) | `Qwen4-35B-A3B-XeBit4.3` or `XeBit4.9` *(100% resident)* | **`224K`** (`4.3`) / **`112–128K`** (`4.9`) | **Native (`v0.4.1/v0.4.2`, `#3`):** **`95–105 tok/s`** plain · **`170 tok/s`** DFlash-2 · `v0.9.0` unified paged KV + batched `1207` MTP `C=1..4` | `--max-concurrent 4 --mtp-k 3 --max-seq 131072` *(or `--dflash --dflash-k 7 --max-concurrent 2`)* |
| **1× Arc Pro B65 / B70** (`32 GB`) | `Qwen4-35B-A3B-XeBit4.9` *(default)* or `XeBit6.1` Ultra | **`384K`** (`4.9`) / **`192–224K`** (`6.1`) | **Native B70 (`v0.9.0`):** `124.1` serial · **`211.2`** `C=1` / **`288.3`** `C=2` / **`312.9`** `C=4` batched `1207` MTP · **`334.9`** `C=8` · **`212–396 tok/s`** DFlash-2 (`8K–128K`) | `--max-concurrent 4 --mtp-k 3 --max-seq 262144` *(unified paged KV auto-ON; or `--dflash --dflash-k 7 --max-concurrent 2`)* |
| **2× Arc Pro B50 / B60 / B70** (`--tp 2`) | `XeBit4.9` (`2× B50`) · `XeBit6.1` Ultra (`2× B60/B70`) · `XeBit8.6` Max | **`256K`** (`2× B50`) · **`768K`** (`2× B60`) · **`1M + Vision`** (`2× B70`) | **Native `2× B60` (`v0.4.2`, `#3`):** `126–142` / `211–220 tok/s` · **`2× B70` (`v0.8.1`):** `143` serial · **`256.0`** `1207` MTP `K=3` · **`222–315 tok/s`** DFlash-2 | `--tp 2 --max-concurrent 4 --mtp-k 3 --max-seq 1048576` *(or `--tp 2 --dflash --dflash-k 7`)* |
| **16 GB Host RAM PC** (any 10–16 GB Arc) | `Qwen4-35B-A3B-XeBit4.3` + `LM4` (`9.54 GiB`) NVMe PLE | `32K` (`64K–128K` w/ `--kv-quant int8`) | Zero-bounce 3-tier `VRAM -> RAM -> O_DIRECT NVMe` (`ndiff = 0`, verified `v0.9.0`) | Add `--moe-host-gb 4 --ngram-table .../ngram_lm4_row128.bin` |
