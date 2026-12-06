# Agent & Operator Upgrade Guide — `xe-serve v0.7.0`

Fast-path reference for coding agents and operators upgrading from `v0.6.0` (or setting up `v0.7.0` fresh) on Intel Arc Battlemage GPUs (`bmg_g21` / `bmg_g31`), including **`Qwen3.8-Flash-Next (180B)`** with zero-config multi-GPU pipeline parallelism (`--pp auto --devices all`).

---

## 1. Mandatory Upgrade Action (`v0.6.0` -> `v0.7.0`)

`v0.7.0` updates the Qwen4 QSA (`GQA > 8`), PLE (`2560`), and i8-tier kernels and removes the dead unused v1 `qwen4_qsa_xmx_prefill` kernel (`101 -> 100` kernels in `qwen4_ops.cl`, `57` total files across `19` modules). **`v0.6.0` kernel packs are ABI-incompatible with `v0.7.0`.**

```bash
git pull --ff-only
./install.sh
```

`./install.sh` automatically rebuilds all 19 kernel modules locally if `intel-ocloc` is present (and verifies `0 B` register spill on both `bmg_g21` and `bmg_g31`), or downloads the SHA-256-verified `xe-serve-kernels-v0.7.0.tar.gz` pack if `ocloc` is unavailable.

---

## 2. Quickstart: `Qwen3.8-Flash-Next (180B)` (`SergiioB/Qwen3.8-Flash-Next-XeBit3`)

Download the verified public checkpoint (`77.03 GiB`: `53.2 GiB` GPU decoder + `23.8 GiB` NVMe PLE):

```bash
huggingface-cli download SergiioB/Qwen3.8-Flash-Next-XeBit3 --local-dir /path/to/Qwen3.8-Flash-Next-XeBit3
```

> **Important:** Pass `--no-vision` on `Qwen3.8-Flash-Next` in `v0.7.0` (Flash-Next vision `out_hidden_size=2560` fails closed until `v0.7.1`).

| Your Hardware | Exact Copy-Paste Command | Verified Behavior (`[measured B70]` / `[fit-verified]`) |
|---|---|---|
| **`2× Arc Pro B70` (`64 GB` VRAM)** | `./build/xe-serve --model /path/to/Qwen3.8-Flash-Next-XeBit3 --pp auto --devices all --max-seq 262144 --no-vision --serve` | **100% resident** up to full native **`256K` (`262,144`)** context! `[measured B70]`: **`70.9 tok/s`** (`0K`) -> **`60.1 tok/s`** (`32K`) -> **`53.9 tok/s`** (`128K`) -> **`44.0 tok/s`** (`256K MAX`), prefill **`1,476–2,286 tok/s`** (`1,832 tok/s` at `256K`). Add `--kv-quant int8` to save `2.95 GiB` VRAM (`43.0 tok/s`, `ndiff=0`). |
| **`1× Arc Pro B70` (`32 GB` VRAM, `32–64 GB` RAM)** | `./build/xe-serve --model /path/to/Qwen3.8-Flash-Next-XeBit3 --moe-cache-slots auto --moe-host-gb 28 --max-seq 32768 --no-vision --serve` | 3-tier `VRAM -> RAM -> NVMe`, bit-exact **`ndiff=0`** vs `2× B70`. `[measured B70]`: **`30.15 tok/s`** (`2K`, `98.1%` hit), **`15.85 tok/s`** (`8K`, `89.3%` hit). Also fits full `max_seq=262144` (`14.57 tok/s` @ `8K` BF16, `ndiff=0`). |
| **`1× Arc B570 / B580 / Pro B50` (`10–16 GB` VRAM) + `16 GB RAM` PC** | `./build/xe-serve --model /path/to/Qwen3.8-Flash-Next-XeBit3 --moe-cache-slots auto --moe-host-gb 4 --max-seq 4096 --no-vision --serve` | `[fit-verified]` via B70 `--vram-cap` (`9.2 / 11.2 / 15.0 GiB` + `4 GiB` RAM): `63.0%–86.0%` GPU cache hit, **`ndiff = 0 / 64`** vs `2× B70` resident. Native `bmg_g21` tok/s: **Needs native test**. |

See [`docs/HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md) for `Qwen4-35B-A3B`, `Gemma-4-26B-A4B`, and `Looped-Qwen4` commands.

---

## 3. Behavioral Delta (`v0.6.0` -> `v0.7.0`, Zero-Surprise Matrix)

| Area | `v0.6.0` Behavior | `v0.7.0` Behavior | Action / Override |
|---|---|---|---|
| **Kernel pack ABI** | `v0.6.0` pack (`101` kernels in `qwen4_ops.cl`) | `v0.7.0` pack (`100` kernels; dead v1 `qwen4_qsa_xmx_prefill` removed, Issue #22) | Run `./install.sh` or `bash kernels/build_all.sh` |
| **Multi-GPU topology** | Manual `--tp` only | **`--pp N\|auto`** + **`--devices all`** + `--pp-split` (P2P hop with pinned-host fallback) | Use `--pp auto --devices all` for zero-config multi-card |
| **Prefix cache (`--serve`)** | PR #20 cold-run / Tier-2 perturbation | Fixed (PR #30 remaining half / Issue #34): `test_tier2_split_parity.py` `4/4` bit-exact | Default `--serve` prefix cache is now parity-clean |
| **Concurrent prefill + decode** | Long prefill could stall active decodes | **`--decode-steps-per-prefill N`** (PR #32) interleaves decode steps during long prefills | Works via CLI and `--config` JSON |
| **Small Qwen3.5 / EOS check** | Assumed BF16 GDN norm & single EOS | F32 GDN norm + `generation_config.json` EOS fallback (PR #23); `--serve` fails closed if no EOS found | Ensure `config.json` or `generation_config.json` has an EOS id |
| **`/v1/responses` API** | Partial `text` handling | Enforces `text.format`, shared sampling validator, rejects non-object `text` with HTTP `400` (PR #26) | Pass `"text": {"format": ...}` object |
| **Flash-Next vision** | Not supported | Fails closed on `out_hidden_size=2560` | Pass `--no-vision` on Flash-Next |

---

## 4. Verification Checklist (Post-Upgrade)

```bash
# 1. Confirm binary version and static gates (6/6 PASS)
./build/xe-serve --version
python3 tests/audit_static.py

# 2. CPU sampler + adaptive-K unit checks (ALL PASSED)
g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_wave3_cpu.cpp -o /tmp/test_wave3_cpu && /tmp/test_wave3_cpu && rm -f /tmp/test_wave3_cpu

# 3. Quick Flash-Next 2x B70 smoke (adjust flags for 1x B70 or 10-16 GB cards)
./build/xe-serve --model /path/to/Qwen3.8-Flash-Next-XeBit3 \
  --pp auto --devices all --max-seq 8192 --no-vision \
  --prompt "Write a Python palindrome check." --max-tokens 64 --greedy
```

---

## 5. Submit Your Native Hardware Results (B570 / B580 / Pro B50 / Pro B60 / B65)

Right now we only own Intel Arc Pro B70s (`32 GB`), so all `10–16 GB` and `B60` entries are `--vram-cap` fit/parity verifications (`ndiff = 0`), not native `bmg_g21` tok/s.

If you run `xe-serve v0.7.0` on a native **Arc B570, B580, Pro B50, Pro B60, Pro B65**, heterogeneous multi-GPU rig, or **16 GB RAM PC**, please submit your measured prefill and decode speeds across multiple contexts up to your max fitting context:

- **Issue form:** https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml
- **Discord:** https://discord.gg/VvJ5urCfva
