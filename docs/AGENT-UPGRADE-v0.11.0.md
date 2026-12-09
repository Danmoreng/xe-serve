# Agent & Operator Upgrade Guide — `xe-serve v0.11.0`

> **Next patch hop:** [`docs/AGENT-UPGRADE-v0.11.1.md`](AGENT-UPGRADE-v0.11.1.md) (code-only; same kernel pack).

> **Kernel Pack Upgrade (`v0.10.0` -> `v0.11.0`):** `v0.11.0` ships a new 0-spill Xe2 kernel pack (`KERNEL_PACK_VERSION="v0.11.0"`, SHA-256 `7711397612c437dd0d87be8d84e9e5bed87747efa1ed213fb3b7ed8ea43b879f`, **75 files across 25 modules** — adding `dflash_xmx`, `qwen4_kv_manifold`, `qwen4_kv_manifold_decode128`, Gemma 4 E4B `xe2_ops` kernels, single-pass `M = 9..16` verify kernels, and updated Qwen3/XeBit3/HF-INT4 prefill kernels, **`0 B` spill** on both `bmg_g21` and `bmg_g31` + SPIR-V). `./install.sh --install-bin` automatically fetches or rebuilds the pack.

---

## 1. Upgrade Commands

### Native Linux (Recommended)
```bash
cd /path/to/xe-serve
git pull --ff-only
./install.sh --install-bin          # fetches verified v0.11.0 kernel pack (75 files / 25 modules) & installs binary
xe-serve --version                  # xe-serve 0.11.0
```

### Docker (Official GHCR Image)
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.11.0   # or :latest
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:v0.11.0 \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table /models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --tp 2 --dflash --dflash-k 7 --max-concurrent 2 --kv-quant int8 --max-seq 262144 --host 0.0.0.0 --port 8000
```

---

## 2. What Changed in `v0.11.0`

### A. Full-Layer TP=2 BCS/CCS Prefill Overlap & Non-P2P GPU-Direct Host-USM (`+35.7%` Qwen4 / `+18.4%` Qwen3)
- **Qwen4 `--tp 2` Full-Layer 2-Microbatch BCS/CCS Overlap (Default ON; `XE_TP_OVERLAP=0` / `XE_TP_FULL_OVERLAP=0` opt-out):** Pipelines half-chunk attention/GDN/MoE compute on CCS with Hyper-Connection reduce-scatter/all-gather transfers on BCS across `M = 4096..8192` (step `1024`), automatically falling back when `--bf16-hc` / `--bf16-head` is selected.
- **Non-P2P GPU-Direct Host-USM TP (`--tp 2` / `--tp N`, `XE_TP_NO_P2P=1`):** Zero-CPU-sync posted PCIe Write-Combined collectives automatically activate on boards without P2P access (IOMMU / ACS / dual-socket).
- **Generalized Fused MoE Prefill (`I = 128..512`), Token-Major Gather & Multi-WG Stable Bucketing:** Eliminates single-WG atomic bucketing and extends fused GU+SiLU+FWHT128+ActQ8 across all MoE widths (`0/0` spills).

| Workload (`2× Arc Pro B70`, `Qwen4-35B-A3B-XeBit4.9`, `ndiff = 0`) | `v0.10.0` | **`v0.11.0`** | Gain |
|---|---:|---:|---:|
| `8,820`-tok prefill (P2P overlap) | `9,659.0 tok/s` | **`13,109.5 tok/s`** | **`+35.7%`** |
| Pure `8,192`-tok full-chunk prefill (bit-exact `max_abs_logit = 0`) | — | **`14,744.7 tok/s`** | `6/6` P2P+staged exact |
| Non-P2P host-staged `8,192`-tok overlap (`XE_TP_NO_P2P=1`) | — | **`13,242.0 tok/s`** | `max_abs_logit = 0` |
| Opt-in `XE_HC_W8A8=1` `16,384`-tok prefill | — | **`15,095.9 tok/s`** | Opt-in (lossy HC) |
| `Qwen3.8-27B` `2× B70` `8,820`-tok prefill (BCS AG+RS overlap) | `2,699.2 tok/s` | **`3,196.8 tok/s`** | **`+18.4%`** (`0.0 ms` RS) |

### B. Single-Pass `M = 9..16` Verify (`535 tok/s C=1`) & DFlash-2 W4 / Vocab-Map / TP Sharding
- **9 New 128-GRF Single-Pass `M = 9..16` Grouped MoE & Decode HC Kernels (`XE_NO_M16_SINGLE_PASS=1` fallback):** Eliminates the `2×` 8-row weight-read cliff on `K = 15 / M = 16` speculative verify (`0/0` spills on `bmg_g21` & `bmg_g31`, `ndiff = 0/255` vs `M = 1`).
  - Live `2× B70 C=1` (`XE_DFLASH_W4=1` + `32K` vocab map): fresh C++20 code **`335.7 → 379.8 tok/s` (`+13.1%`)**, code refactor **`502.1 → 535.3 tok/s`** (`3.35×` serial `159.3 tok/s`, peak 16-tok step `~973 tok/s`).
- **Opt-In DFlash-2 W4A16 (`XE_DFLASH_W4=1`), `--dflash-vocab-map`, & TP=2 Sharding (`XE_DFLASH_TP=1`):** `32K` vocab map cuts draft **`1.06 → 0.92 ms` (`-13.2%`)** and load `-28%`; `XE_DFLASH_TP=1` saves **`665 MiB`** VRAM on Rank 0 (`ndiff = 0/127`).

### C. Qwen3.8-27B `--tp 2` Overhaul (`106 tok/s` MTP-3) & Flash-180B NVMe Pipeline
- **Qwen3.8-27B `2× B70`:** Pre-warmed INT8 `lm_head` + `M > 8` verify fixes (`merged_val_` sizing + `<= 8`-row `lm_head` slicing) + `--kv-quant int8` + 256×256 W3A8/W4A8 XMX prefill + fused FWHT128+ActQ glue:
  - `--mtp-k 3`: **`40.1` (unwarmed) / `55.5` (serial) → `105.98 tok/s` (`+90.9%` over serial, `ndiff = 0/127`)**
  - `--suffix-draft 15`: **`97.69 tok/s` (`ndiff = 0/159`)** · `--kv-quant int8`: **`55.56 tok/s` (`ndiff = 0/127`)**
- **Flash-180B (`1× B70`):** Unaligned `O_DIRECT`, async NVMe/BCS overlap, and overlapped MoE prefill routing cut routing **`3,035 → 1,597 ms` (`-47.4%`)**, `6.5 s` load, `45.9–66.3 tok/s` decode.

### D. Community PRs & Issue Fixes Included in `v0.11.0`
- **PR `#68` (`@riceharvest`) — ManifoldKV (`--kv-quant manifold_2b|3b|4b|5b`):** `3.12×`–`7.53×` QSA KV compression with 0-byte Cauchy-Schwarz preconditioning, in-register FWHT-256, Lloyd-Max codebooks, and exact 4-token BF16 attention sinks (`qwen4_kv_manifold` / `_decode128`, `0/0` spills). Live `2× B70` Track 1B `M=8192` + `manifold_4b`: **`12,366.4 tok/s`** prefill, **`136.1–157.7 tok/s`** decode.
- **PR `#64` (`@jonasrodrigues93`) — Gemma 4 E4B-it Text + Official Assistant MTP + Rust/OpenCL RTN Converter:** Adds per-layer embeddings, shared KV, `--mtp-model` / `--mtp-k`, and optional `--rtn-lib` / `--rtn-opencl-device` solver (`xe2_ops` 41/41 0-spill).
- **PR `#62` (`@Danmoreng`, fixes `#56`) + Issue `#65`:** Stable bucket QSA score strides for cached TP prefill + hardened `qwen4_qsa_topk512_select` against sign-bit-poisoned scratch and candidate SLM overflow (`0/0` spills).
- **PR `#63` (`@harpsychord`):** Per-key Tier-2 prefix-cache budget refusal (removed non-monotonic length floor) + `/metrics` refusal counters.
- **PR `#69` (`@harpsychord`):** Documented & pinned `ReasoningSplitter` second-block contract (`docs/REASONING-SPLITTER-MULTI-BLOCK.md`).
- **Issue `#66`:** Fixed `libze-intel-gpu1 26.31` async Tier-2 prefix-snapshot hang by removing the cross-engine `snap_ccs_ev_ → snap_bcs_ev_` event chain.
- **Issue `#57`:** Added configurable `--vram-reserve-mb N` / `XE_VRAM_RESERVE_MB` (`128..16384 MiB`, default `1024`).
- **Issue `#70`:** OpenAI `logit_bias` now fails closed with HTTP 400 (`logit_bias is not supported`) instead of silently returning HTTP 200.
- **Safety & Hygiene Fixes:** RAII DMA guard on DFlash KV snapshots, staged kernel-pack extraction in `install.sh`, strict `XE_*=0` boolean env parsing, and reverse-rank shared-L0 teardown.

---

## 3. Rollback / Diagnostic Environment Toggles
- `XE_TP_OVERLAP=0` / `XE_TP_FULL_OVERLAP=0` — disable Qwen4 TP=2 full-layer BCS/CCS prefill overlap
- `XE_TP_NO_P2P=1` — force GPU-direct Host-USM WC staged TP collectives
- `XE_NO_M16_SINGLE_PASS=1` — revert `M = 9..16` verify to 8-row slicing
- `XE_DFLASH_W4=1` / `XE_DFLASH_TP=1` — opt-in W4A16 DFlash-2 projections / TP=2 drafter sharding (`-665 MiB` Rank 0)
- `XE_Q3_TP_SP=0` / `XE_Q3_RS_OVERLAP=0` — disable Qwen3 TP=2 BCS AG+RS prefill overlap
- `XE_HC_W8A8=1` — opt-in lossy W8A8 HC prefill (`15,095.9 tok/s` @ 16K)
