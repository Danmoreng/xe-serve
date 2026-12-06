# `xe-serve v0.6.0` Agent & Operator Upgrade Guide

> Fast-path upgrade, card-by-card setup matrix (`Arc B570 10 GB` → `Arc Pro B70 32 GB` + `16 GB RAM` PCs), behavioral delta, and 60-second verification guide for coding agents and operators upgrading from `v0.5.0` to `v0.6.0`.

---

## 1. TL;DR Upgrade Checklist (3 Commands + Static Audit)

Run from the `xe-serve` repository root:

```bash
git pull
bash kernels/build_all.sh        # MANDATORY: recompiles all 19 AOT (bmg_g21/bmg_g31) + SPIR-V packs (0 B spill)
cmake --build build -j           # rebuilds build/xe-serve (C++20 Release -> xe-serve 0.6.0)
python3 tests/audit_static.py    # 6/6 static, kernel ABI (469 launches/393 kernels), -Wall/-Wextra & DMA gates
```

> **Why `bash kernels/build_all.sh` (or `./install.sh`) is MANDATORY — do NOT skip:**
> `v0.6.0` changes the kernel ABI of `qwen4_moe_reduce_add_shared_bf16` (6 → 7 arguments for runtime `top_k`) and adds 5 `--kv-quant int8` kernels, T1a/T1b fused GDN & MoE router kernels, and 7 Wave-5 `dpas.8x1` fast MoE decode kernels. **Old `v0.5.0` kernel packs are ABI-incompatible.**
>
> No local `intel-ocloc`? Run `./install.sh --install-bin` — the versioned `v0.6.0-abi2:` stamp invalidates any `v0.5.0` pack and downloads the SHA-256-verified `xe-serve-kernels-v0.6.0.tar.gz` (`f84615b84094b174…`) automatically.

---

## 2. Card-by-Card Setup & Expectations (`10 GB B570` → `32 GB B70` + `16 GB RAM` PCs)

> **Honest Claim Boundary:** All `v0.6.0` runtime rates were measured on `1× Intel Arc Pro B70` (`bmg_g31`, `30.30 GiB`, `608 GB/s`, PCIe 4.0 x8). Low-VRAM rows use `--vram-cap` (`15.0 / 11.2 / 9.2 GiB`) on B70 to validate VRAM residency, MoE slot count `K`, LRU hit rate, PCIe/NVMe transfer overhead, and `ndiff = 0` parity; native `bmg_g21` speeds are bandwidth-derived until measured on native `B570/B580/B50/B60` silicon. All **19/19** AOT packs compile with **0 B register spill** for both `bmg_g21` and `bmg_g31`.

| Card / Rig | RAM | Exact Launch Command (`v0.6.0`) | What to Expect |
|---|---|---|---|
| **1× Arc B570 (`10 GB`)** | 16–32+ GB | `xe-serve --model Qwen4-35B-A3B-XeBit4.3 --moe-cache-slots auto --max-seq 32768 --no-vision --no-mtp --serve` *(add `--kv-quant int8` for `64K–128K`)* | Capped-B70 (`9.2 GiB`, `K=93`): **`101.4 tok/s`** (`97.0%` hit, `ndiff=0`), `8K` prefill **`3,083 tok/s`** (`2.06×`). Native `bmg_g21` (`380 GB/s`) derived `~60–75 tok/s` (`32 GB` RAM) / `~45–60 tok/s` (`16 GB` RAM + NVMe). `Gemma-4-26B`: **`80.0 tok/s`** capped-B70 (`~50–60` derived). |
| **1× Arc B580 (`12 GB`)** | 16–32+ GB | Add **`--dflash Qwen4-35B-A3B-Dflash2 --dflash-k 7`** to the B570 command (or `--kv-quant int8 --max-seq 131072` for 128K!) | Capped-B70 (`11.2 GiB`, `K=128`): **`101.1 tok/s`** plain, **`174.6 tok/s`** DFlash-2 (`3.85 tok/step`), **`97.7 tok/s`** @ 128K (`--kv-quant int8`, `+920` extra slots), `8K` prefill **`3,538 tok/s`** (`1.91×`). Native `bmg_g21` (`456 GB/s`) derived `~75–85` plain / `~125–145 tok/s` DFlash-2. |
| **1× Arc Pro B50 (`16 GB`)** | 32+ GB | `xe-serve --model Qwen4-35B-A3B-XeBit4.3 --moe-cache-slots auto --max-seq 65536 --no-vision --no-mtp --serve` | Capped-B70 (`15.0 GiB`, `K=187`): **`104.5 tok/s`** (`97.8%` hit, `ndiff=0`). Native Pro B50 (`224 GB/s`) derived `~40–50 tok/s` plain / `~65–85 tok/s` DFlash-2 with generous context headroom. |
| **1× Arc Pro B60 (`24 GB`)** | 32–64 GB | `xe-serve --model Qwen4-35B-A3B-XeBit4.3 --dflash Qwen4-35B-A3B-Dflash2 --dflash-k 7 --max-seq 65536 --serve` *(no `--moe-cache-slots` needed — 100% VRAM-resident!)* | Full VRAM residency (`0` PCIe misses); native `bmg_g21` (`456 GB/s`) derived `~85–95 tok/s` plain / `~140–160 tok/s` DFlash-2. |
| **1× Arc Pro B70 (`32 GB`)** | 32–64 GB | `xe-serve --model Qwen4-35B-A3B-XeBit4.9 --dflash Qwen4-35B-A3B-Dflash2 --dflash-k 7 --max-seq 65536 --serve` | **Measured B70:** **`117.4 tok/s`** serial / **`182.9 tok/s`** DFlash-K7 (`ndiff=0`, WT2 KL `0.06609` / Code KL `0.11360`). `XeBit4.3` uncapped: **`119.6 tok/s`** sampled. `Looped-Qwen4`: **`126.6 tok/s`** (`T=2, C=4`, `1.89×`) / **`104.0 tok/s`** (`T=3, C=4`, `1.98×`). |
| **16 GB RAM PC (any 10–16 GB Arc + NVMe)** | **16 GB** | Add **`--moe-host-gb 4`** (or leave `auto`) to `--moe-cache-slots auto` | Capped-B70 (`9.2 GiB` + `4 GiB` RAM + NVMe): zero-bounce `zexDriverImportExternalPointer` + `O_DIRECT` (`io=direct`) → **`66.6 tok/s`** (`code64`) to **`93.1 tok/s`** (`p2k`, `98.7%` hit), **`1,055 tok/s`** 8K prefill (`2.02×`). |

See [`docs/HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md) for the complete card-by-card breakdown including `Gemma-4-26B-A4B` and `Looped-Qwen4` commands.

---

## 3. Behavioral Delta (`v0.5.0` → `v0.6.0`, Zero-Surprise Matrix)

| Area | `v0.5.0` Behavior | `v0.6.0` Behavior | Override / Action |
|---|---|---|---|
| **Kernel pack ABI** | `v0.5.0` pack | Versioned `v0.6.0-abi2:` stamp; rejects stale `v0.5.0` packs | Run `bash kernels/build_all.sh` or `./install.sh` |
| **Wave-5 fast MoE decode** | Scalar unpack (`~300 GB/s`) | **`dpas.8x1` + `bitselect`** on by default (`513 GB/s` isolated); greedy output differs from `v0.5.0` within 95% KL CI (`XeBit4.9` Code KL improved `-0.00262`) | Set `XE_NO_MOE_DEC_FAST=1` to revert to pre-Wave-5 path |
| **DFlash-2 context pass** | Always synchronous | **Deferred by default** (`XE_DFLASH_DEFER_CTX=1`, `-14.6%` `p8` TTFT, `ndiff=0`) | Set `XE_DFLASH_DEFER_CTX=0` to disable |
| **Low-VRAM prefill** | Chunk-major (`~1.5–1.9K tok/s`) | **T3 Layer-Major Super-Chunk** automatic when `--moe-cache-slots` is active & prefix cache is off (`1.91–2.06×` faster, `-65% to -74%` H2D) | Disable with `XE_MOE_PREFILL_LAYER_MAJOR=0` |
| **Tier-3 NVMe offload** | Bounce buffer / `VM_PFNMAP` faults (`2.4 ms/read`) | **Zero-bounce `zexDriverImportExternalPointer` + `O_DIRECT`** (`io=direct`, `0.734 ms/read`, `3.27×` faster) | Check startup log for `io=direct` |
| **Prefix cache (`--serve`)** | Enabled by default | Fixed `q4_request_split` 64-row GDN alignment for unaligned system prompts (`8/8` exact when suffix `>= 64`). **Known pre-existing issue:** PR #20 exact-repeat checkpoint (`n_prompt-1`) and `<64`-tok suffix restores can diverge from `--no-prefix-cache` | Pass **`--no-prefix-cache`** for strict bit-exact serving |
| **Looped-Qwen4 (`--loop`)** | Forced `C=1` | Multi-slot concurrent serving (`--max-concurrent 2..4`, `1.89–1.98×` aggregate, `ndiff=0`); `--tp > 1 --loop` rejected fail-closed | Works automatically with `--max-concurrent` |
| **DMA / TP error recovery** | Partial rollback | Fail-closed `fatal_dma_fault_` engine poisoning, engine-owned logits staging, group TP teardown drain across all ranks | Restart process if an unrecoverable GPU DMA fault occurs |

---

## 4. 60-Second Verification Checklist (Post-Upgrade)

```bash
# 1. Confirm binary version and static gates
./build/xe-serve --version
python3 tests/audit_static.py

# 2. Quick 1-GPU smoke (adjust --moe-cache-slots auto for 10-16 GB cards)
./build/xe-serve --model /path/to/Qwen4-35B-A3B-XeBit4.3   --moe-cache-slots auto --max-seq 32768 --no-vision --no-mtp   --prompt "Write a Python palindrome check." --max-tokens 64 --greedy
```

Expected on 10–16 GB cards / 16 GB RAM: startup log prints `[MoE-Cache]` (and `[MoE-Tier] ... io=direct` if Tier-3 NVMe is active), zero warnings/errors, coherent output.

---

## 5. Help Us Add Native B570 / B580 / Pro B50 / Pro B60 / B65 Results

Right now we only own Intel Arc Pro B70s (32 GB), so all 10-16 GB numbers in this release come from B70 `--vram-cap` runs (which verify VRAM fit, cache hit rates, and `ndiff = 0` parity, not native `bmg_g21` tok/s).

**If you (or your coding agent) run `xe-serve v0.6.0` on a native Arc B570, B580, Pro B50, Pro B60, Pro B65, multi-card rig, or 16 GB RAM PC, please report your real results!**

1. Run a quick multi-context check (short prompt + an 8K or 32K prompt if your VRAM/RAM allows) with `--moe-cache-slots auto` (and `--kv-quant int8` / `--dflash` if used).
2. Capture the `[MoE-Cache]`, `[MoE-Tier]`, `[prefill]`, and `[decode]` lines from the output.
3. Submit them using the native hardware issue form (or open a PR):
   - **Issue form:** https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml

Verified community results will be added directly to `docs/HARDWARE-SETUP-GUIDE.md` and credited in future release cards.
