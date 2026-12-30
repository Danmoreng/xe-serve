# Quantization, Bandwidth Roofline & Power on Intel Xe2

This note answers four recurring engineering questions about `xe-serve` on Intel Arc Battlemage (`bmg_g21` / `bmg_g31`) using first-principles roofline math and direct hardware measurements (`tok/s`, active `GB/s`, Linux `xe` `hwmon` board/die Watts, and `Joules/token`):

1. **Does on-the-fly weight unpacking waste electricity?**
2. **Does EXL3 still win at `4 bpw`, or only at `<= 3 bpw`?**
3. **How do `KroQ` (`KRQ1`/`KRZ1`) and public `EXL3 (mul1)`, `MXFP4`, `INT4 QAT`, `FP8`, and `XeBit` compare against physical bandwidth and Shannon bounds?**
4. **How close is `xe-serve` to the physical Intel Arc Pro B70 hardware ceiling?**

All B70 power/bandwidth measurements below were taken on `1×` and `2×` **Intel Arc Pro B70** (`bmg_g31`, 32 Xe2 cores, `32 GB` GDDR6, **`608 GB/s` peak pin bandwidth**, `~590 GB/s` sustained STREAM, `230 W` TDP/card) with **real sampling (`T=0.7, top_p=0.95, top_k=40`, `512` output tokens, `n=2` warm runs after warmup)** and hardware microjoule counters (`/sys/class/drm/card*/device/hwmon/hwmon*/energy1_input` board `card` and `energy2_input` GPU die `pkg`).

---

## 1. Executive Summary (Measured on Intel Arc Pro B70 + Cross-Vendor `KroQ`)

| Question | Hardware Reality |
|---|---|
| **"On-the-fly unpacking wastes electricity"** | **False — fewer GDDR6 bytes save power.** On the exact same `95B-A7B` model (`NemoChonk-Nano-95B`, `2× B70 --tp 2`, `mtp_k=3`), public `EXL3 3.12 bpw` with register `mul1` unpacking runs **`+13.6%` faster** (`132.4` vs `116.6 tok/s`), draws **`57 W` less board power** (`380.9` vs `437.8 W`), and uses **`23.5%` fewer Joules/token** (`2.93` vs `3.83 J/tok`) than native `MXFP4 4.25 bpw`. |
| **"Trellis quants only work at <= 3 bits; 4-bit numbers don't hold up"** | **False on both bandwidth and quality.** On `1× B70`, dense `Muse-Glimmer-1.5-30B EXL3 4.00 bpw` reaches **`36.05 tok/s` = `490.5 GB/s` end-to-end (`80.7%` of `608 GB/s` pin / `83.1%` of `590 GB/s` STREAM)** with zero speculative decoding, and isolated dense linear kernels hit **`558–574 GB/s` (`92–94%` of pin)**. On quality, **`KroQ`** pushes further past `EXL3-mul1 (KF-calib)` by **`-13.2%` KL at `4.0 bpw`** (`23.22` vs `26.75 mnat`) and **`-14.26%` KL at `3.0 bpw`** (`85.57` vs `99.80 mnat`, 6/6 domains on `LFM3-1.7B` `sealed6`; see [`KROQ-GUIDE.md`](KROQ-GUIDE.md)). |
| **"Why add `KroQ` (`KRQ1`/`KRZ1`) when `EXL3` is near Shannon?"** | **2-sided Fisher geometry, `1/8 bpw` allocation, `Zipf-MCKP`, and `0x3600` zero-SLM `s8×s8` prefill.** Rather than fighting the 1D scalar Shannon ceiling with a private engine-only format, **KroQ** is an open, Apache-2.0 clean-room, cross-vendor format (`Intel Xe2` `0 B` spill + `NVIDIA L4 SM89` `225.9 GB/s` M=1 = `75.3%` pin BW & `61.92 TOPS` IMMA prefill + portable `C11` + `334` Lean 4 theorems) that keeps `0 B` SLM LUTs and adds `0 B`-pad `4 KiB` MoE slabs. |
| **"Is `xe-serve` locked to one format or slow?"** | **No.** `xe-serve` natively executes **7 zero-spill weight formats** (**`KroQ` (`KRQ1`/`KRZ1` + legacy `XEV4`/`XEZ4`)**, `EXL3 mul1`, `MXFP4`, `INT4 QAT W4A8`, `XeBit4`, `FP8 1×32`, `BF16`) plus Xe2 `INT8` / `BF16` XMX prefill — reaching `80.7%` end-to-end GDDR6 roofline on plain 30B dense decode, `114.2 tok/s` lossless DFlash-2 on 30B dense, `131.2 tok/s` on `1× B70` Qwen4-35B (`10,946 tok/s` prefill), and `132.4 tok/s` on `2× B70` NemoChonk-95B. |

---

## 2. Roofline Physics: Why Decode Is Memory-Bound, Not ALU-Bound

On Intel Arc Pro B70 (`bmg_g31`):

- **Peak GDDR6 pin bandwidth:** `608 GB/s` (`~590 GB/s` sustained STREAM copy; `B60`/`B580` `456 GB/s`; `B570` `380 GB/s`; `Pro B50` `224 GB/s`).
- **XMX matrix throughput:** `~189 TFLOPS` FP16/BF16, `~378 TOPS` INT8 (see [`docs/adr/ADR-001-drafting-architecture.md`](adr/ADR-001-drafting-architecture.md) and [`docs/QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md)).
- **Compute-to-bandwidth ridge point:** `~311 FLOP/byte` (FP16/BF16) / `~622 OP/byte` (INT8) — corresponding to batch size `M_ridge >= 42` for `W4A16` matmuls.
- **Autoregressive decode (`M = 1`) arithmetic intensity:** `2 FLOPs / weight = 4 FLOP/byte` at `4 bpw` (`0.5 B/wt`), roughly **`75×` below the compute ridge**.

Two direct engineering consequences follow from this ratio:

1. **No VRAM dequantization buffers exist during decode.** Compressed `2–4 bit` weights cross GDDR6 **once** and unpack **in registers** inside the GDDR6 memory-latency shadow, with **`0 B` register spill** verified across every decode kernel via `.ze_info`.
2. **Board energy per token is dominated by GDDR6 traffic, not register ALU ops.** For `1× B70` idle (`44.5 W` card, `24.9 W` die) vs full-bandwidth dense decode (`230.4 W` card, `142.6 W` die), `~88 W` sits outside the GPU die (GDDR6 channels, memory PHY, and VRMs). Cutting active weight bytes read per token directly lowers both **Watts** and **Joules/token**; adding speculative decoding (`M = 4..16`) amortizes the same weight read across multiple emitted tokens and cuts **Joules/token** even further at constant board power.

For **prefill** (`M >= 256`, compute-bound), `xe-serve` does **not** run scalar decode kernels: it unpacks compact tiles once into L2/SLM (**L2-Strip**) and dispatches native Intel Xe2 **XMX DPAS** (`INT8` / `BF16` matrix engines), sustaining `2,550–10,946 tok/s` at `4.5K–5.8K` prompt depth.

---

## 3. Live B70 Hardware Measurements (Throughput, MBU, Watts & Joules/Token)

Measured directly on `1×` and `2×` Intel Arc Pro B70 (`bmg_g31`, `T=0.7, top_p=0.95, top_k=40`, `512` generated tokens per run, mean of `2` consecutive warm runs; `4.5K–5.8K` prompt prefill run on the same server instance).

- **Idle baseline (hwmon):** `1× B70` = `44.5 W` card (`24.9 W` pkg) · `2× B70` = `88.4 W` card (`49.3 W` pkg).
- **Active GB/tok:** Exact sum of text-decode weight bytes read from the checkpoint safetensors headers per token (excluding vision encoders, MTP sidecars, and single-row embedding/PLE table lookups).

| Model & Weight Format | Setup | Active GB/tok | Real `T=0.7` Decode | End-to-End BW (% of Pin) | Board Power (`card` / `pkg`) | Energy / Token (`card` / `pkg`) | `~4.5–5.8K` Prefill |
|---|---|---:|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B** (`EXL3 4.00 bpw`, dense 30B) | `1× B70`, plain `M=1` | `13.61 GB` | **`36.05 tok/s`** | **`490.5 GB/s`** (**`80.7%`** of `608`) | `230.4 W` / `142.6 W` | `6.47 J/tok` (`4.01` die) | `2,550 tok/s` (`5.8K`) |
| **Qwen3.8-27B** (`EXL3 4.00 bpw`, dense 27B hybrid GDN) | `1× B70`, `--no-mtp` | `13.18 GB` | **`31.02 tok/s`** | **`409.0 GB/s`** (`67.3%` of `608`) | `230.0 W` / `144.8 W` | `7.48 J/tok` (`4.71` die) | `2,617 tok/s` (`4.5K`) |
| **Qwen4-35B-A3B** (`EXL3 4.17 bpw`, MoE 35B-A3B) | `1× B70`, `--no-mtp` | `2.55 GB` | **`84.56 tok/s`** | `215.2 GB/s` *(MoE launch-bound)* | **`155.3 W`** / `101.5 W` (`75 W` under TDP) | `1.87 J/tok` (`1.22` die) | `9,298 tok/s` (`4.5K`) |
| **Qwen4-35B-A3B** (`EXL3 4.17 bpw`, MoE 35B-A3B) | `1× B70`, lossless MTP | `2.55 GB` | **`131.15 tok/s`** | *past `M=1` wall* (`ndiff = 0`) | `204.6 W` / `133.1 W` | **`1.58 J/tok`** (`1.03` die, **`-16%`**) | **`10,946 tok/s`** (`4.5K`) |
| **Muse-Glimmer-1.5-30B** (`EXL3 4.00 bpw`, dense 30B) | `2× B70 --tp 2`, plain | `13.61 GB` | **`56.44 tok/s`** | **`768.0 GB/s`** (`63.2%` of `1,216` + P2P) | `459.2 W` / `299.7 W` | `8.26 J/tok` (`5.39` die) | `3,511 tok/s` (`4.6K`) |
| **Muse-Glimmer-1.5-30B** (`EXL3 4.00 bpw`, dense 30B) | `2× B70 --tp 2`, lossless DFlash-2 | `13.61 GB` | **`114.18 tok/s`** (`104.6–123.8`) | *past `M=1` wall* (`1,554 GB/s` eff.) | `457.7 W` / `303.0 W` | **`4.17 J/tok`** (`2.76` die, **`-50%`**) | `3,460 tok/s` (`4.6K`) |
| **NemoChonk-Nano-95B-A7B** (`MXFP4 4.25 bpw` + `FP8` dense) | `2× B70 --tp 2`, `mtp_k=3` | `7.87 GB` | `116.57 tok/s` (`113.4–119.8`) | *past `M=1` wall* (`ndiff = 0`) | `437.8 W` / `293.9 W` | `3.83 J/tok` (`2.57` die) | `6,244 tok/s` (`4.8K`) |
| **NemoChonk-Nano-95B-A7B** (`EXL3 3.12 bpw`, `mul1`) | `2× B70 --tp 2`, `--no-mtp` | `3.87 GB` | `108.07 tok/s` | `417.9 GB/s` *(plain `M=1`)* | **`370.1 W`** / `245.4 W` (`-68 W`) | `3.47 J/tok` (`2.30` die, **`-9.4%`**) | `5,366 tok/s` (`4.8K`) |
| **NemoChonk-Nano-95B-A7B** (`EXL3 3.12 bpw`, `mul1`) | `2× B70 --tp 2`, `mtp_k=3` | `3.87 GB` | **`132.37 tok/s`** (`129.3–135.5`) | *past `M=1` wall* (`ndiff = 0`) | **`380.9 W`** / `253.8 W` (`-57 W`) | **`2.93 J/tok`** (`1.95` die, **`-23.5%`**) | `5,358 tok/s` (`4.8K`) |

### What the Energy & Bandwidth Data Proves

1. **Same-model head-to-head (`NemoChonk-Nano-95B-A7B`, `2× B70 --tp 2`, `mtp_k=3`):**
   - Comparing native `MXFP4` (`50.98 GiB` VRAM, `437.8 W`, `3.83 J/tok`) against public `EXL3 3.12 bpw` (`37.7 GiB` VRAM, `380.9 W`, `2.93 J/tok`): on-the-fly register `mul1` unpacking is **`+13.6%` faster**, **`57 W` cooler**, and **`23.5%` more energy-efficient per token**.
   - Even with MTP turned completely **off** (`--no-mtp`), `EXL3 3.12 bpw` (`3.47 J/tok`, `370.1 W`) still consumes `9.4%` less energy per token than `MXFP4` **with** `mtp_k=3` (`3.83 J/tok`, `437.8 W`).
2. **Speculative decoding cuts energy per token in half at constant power:**
   - On `Muse-Glimmer-1.5-30B EXL3 4.00 bpw` (`2× B70 --tp 2`), enabling lossless `DFlash-2` leaves board power flat (`457.7 W` vs `459.2 W`) while doubling decode speed (`56.44 -> 114.18 tok/s`) and slashing energy per token by **`50%` (`8.26 -> 4.17 J/tok`)**.
   - On `Qwen4-35B-A3B EXL3 4.17 bpw` (`1× B70`), plain decode runs `75 W` below B70's `230 W` TDP (`155.3 W`), and lossless MTP drops energy from `1.87` to `1.58 J/tok` (`-16%`) while lifting decode to `131.15 tok/s`.

---

## 4. Why EXL3 Wins at 4 Bits (Not Only <= 3 Bits)

A common misconception is that trellis quantization only helps at `2–3 bpw` and loses its edge at `4 bpw`. Both the measured bandwidth and quality data show the opposite:

1. **Zero per-group scale overhead at `4.00 bpw`:**
   - Uniform scalar `INT4` (`GPTQ` / `AWQ` / `Q4_K_M` / `XeBit4`) must store per-group scales (and often zero-points) every `32–128` weights, pushing effective size to `4.25–4.85 bpw` while still quantizing onto an axis-aligned scalar grid.
   - `EXL3 4.00 bpw` (`b4` trellis) has `< 0.01 bpw` metadata overhead (one Hadamard sign vector per matrix, zero per-group scales), applies an incoherent Hadamard rotation to suppress outliers, and maps `16`-weight tiles onto a Gaussian-matched trellis codebook.
2. **Measured 4-bit quality advantage ([`docs/QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md)):**
   - Across `27` Qwen4 checkpoints from `6` families (token-by-token KL vs BF16 across prose and code), **all `11` points on the quality-per-GiB Pareto frontier between `10.2` and `25.05 GiB` are trellis checkpoints**.
   - On real expert weights at `~4 bits`, `EXL3` reaches **`23.67–23.70 dB` SQNR at `4.07–4.09 bpw`** vs scalar `INT4` (`XeBit`) at **`22.17–22.22 dB` at `4.27–4.31 bpw`** (`+1.5 dB` higher SQNR at `~0.20 bpw` fewer bits — **`~0.45 bpw` net advantage**).
   - `EXL3 3.65 bpw` achieves **`-40%` lower Code KL** than `XeBit4.3` (`0.07236` vs `0.120+`), and `EXL3 4.17 bpw` reaches `0.03225` WikiText-2 KL / `0.04732` Code KL.
3. **Measured 4-bit bandwidth:**
   - On `1× B70`, `Muse-Glimmer-1.5-30B EXL3 4.00 bpw` sustains **`490.5 GB/s` end-to-end (`80.7%` of `608 GB/s` pin / `83.1%` of `590 GB/s` STREAM)** across all 52 layers, attention, KV, norms, Hadamard transforms, and `lm_head`.
   - Isolated dense linear EXL3 kernels reach **`558–574 GB/s` (`92–94%` of `608 GB/s` pin)** ([`docs/adr/ADR-007-all-models-ceiling-dflash2-xebit3.md`](adr/ADR-007-all-models-ceiling-dflash2-xebit3.md)).

---

## 5. Open Multi-Format Support: `KroQ` (`KRQ1`/`KRZ1`) + `EXL3 (mul1)` vs Closed Private Codecs

`EXL3 mul1` decodes each weight in registers with a single 32-bit integer multiply and shift (zero LUT fetches, zero SLM bank conflicts, `0 B` register spill). At `558–574 GB/s` kernel MBU on a `608 GB/s` pin (`~590 GB/s` STREAM) GPU, replacing `mul1` with a proprietary, engine-locked 1D codec has a hard physical ceiling of `<= 3–6%` kernel bandwidth while breaking ecosystem portability.

That is why `xe-serve` supports **both** zero-conversion public Hugging Face formats **and** an open, cross-vendor next-generation format:

1. **Flagship `KroQ` (`KRQ1`/`KRZ1` + legacy `XEV4`/`XEZ4`, Apache-2.0 clean-room):** rather than chasing 1D scalar entropy alone, `KroQ` attacks the higher-leverage bottlenecks — 2-sided Kronecker-Fisher (`H_in` + `H_out` + `svh` polish), `1/8 bpw` Bresenham layer allocation (`37` rungs), `Lever F`, `Zipf-MCKP` tied vocab (`KRZ1`), `+0 B` Forward-KL healing, `0x3600` zero-SLM `s8×s8` prefill, and `0 B`-pad `4 KiB` MoE NVMe slabs. On `LFM3-1.7B` `sealed6`, `KroQ` cuts KL **`-13.2%` at `4.0 bpw`** (`23.22` vs `26.75 mnat`) and **`-14.26%` at `3.0 bpw`** (`85.57` vs `99.80 mnat`, 6/6 domains) while hitting **`225.9 GB/s` (`75.3%` pin BW)** `M=1` decode and **`61.92 TOPS`** `IMMA.16832.S8.S8` prefill on live `NVIDIA L4` (`SM89`) and `0 B` spill on Intel Xe2 (`bmg_g21`/`bmg_g31`). See [`docs/KROQ-GUIDE.md`](KROQ-GUIDE.md).
2. **Zero format lock-in:** `xe-serve` runs **7 native 0-spill formats** — **`KroQ`**, **`EXL3 (mul1)`**, **`MXFP4`**, **`INT4 QAT (W4A8)`**, **`XeBit4`**, **`FP8 (1×32)`**, and **`BF16`** — so users can run whichever open checkpoint delivers the best quality-per-GiB for their hardware.

---

## 6. Reproducing These Power & Bandwidth Measurements

Any Linux system running the `xe` kernel driver exposes per-card microjoule energy counters via `hwmon` (`energy1_input` = total board `card`, `energy2_input` = GPU die `pkg`):

```bash
# 1. Inspect available hwmon energy channels on card0
ls /sys/class/drm/card0/device/hwmon/hwmon*/energy*
cat /sys/class/drm/card0/device/hwmon/hwmon*/energy1_label  # card (board + GDDR6 + VRMs)
cat /sys/class/drm/card0/device/hwmon/hwmon*/energy2_label  # pkg  (GPU die)

# 2. Launch xe-serve on a 4.0 bpw dense or MoE checkpoint (real sampling, no prefix cache)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --device 0 --port 8000 --no-prefix-cache

# 3. Sample microjoules before and after a 512-token T=0.7 request
python3 - <<'PY'
import glob, json, time, urllib.request
p = sorted(glob.glob("/sys/class/drm/card0/device/hwmon/hwmon*"))[0]
rd = lambda: (int(open(f"{p}/energy1_input").read()), int(open(f"{p}/energy2_input").read()))
body = json.dumps({
    "model": "local",
    "messages": [{"role": "user", "content": "Explain the GPU memory-bandwidth roofline of LLM decoding."}],
    "max_tokens": 512, "temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 42, "stream": False,
}).encode()
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
e0 = rd(); t0 = time.monotonic()
resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
t1 = time.monotonic(); e1 = rd()
dt = t1 - t0; tok = resp["usage"]["completion_tokens"]
cj = (e1[0] - e0[0]) / 1e6; pj = (e1[1] - e0[1]) / 1e6
print(f"decode={resp['timings']['predicted_per_second']:.2f} tok/s | card={cj/dt:.1f}W pkg={pj/dt:.1f}W | {cj/tok:.2f} J/tok (pkg {pj/tok:.2f})")
PY
```

See [`docs/KROQ-GUIDE.md`](KROQ-GUIDE.md), [`docs/QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md), [`docs/EXL3-CONVERSION-GUIDE.md`](EXL3-CONVERSION-GUIDE.md), and [`docs/BENCHMARKS.md`](BENCHMARKS.md) for full KL ladders, conversion guides, and `4K–256K+` context curves.
