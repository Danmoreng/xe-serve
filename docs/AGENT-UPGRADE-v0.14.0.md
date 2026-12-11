# Agent & Operator Upgrade Guide — `xe-serve v0.14.0`

> **Kernel Pack Upgrade (`v0.13.0` -> `v0.14.0`):** `v0.14.0` needs a new 0-spill Xe2 kernel pack (`KERNEL_PACK_VERSION="v0.14.0"`, SHA-256 `bf2708b37bb85fe5dec639e72528fc4a7d181d0c701989f335736b4847f13133`). The pack ships `26` required modules (`78` files across `bmg_g21`, `bmg_g31` and SPIR-V; `27` modules / `81` files when optional `qwen3_verify_shared_kv` is built). It updates `qwen4_kv_manifold` (`27` kernels, `k8v4` + native XMX prefill + single-pass `G=12`), `qwen4_dflash2` (`29` kernels, `M=9..16` DSpine + block-indexed in-place INT8 head), `qwen4_ops` (`144` kernels, `nb4` prefill indexer + `K_lr=320` HC), `qwen4_moe_kernels` (`88` kernels, fused W4A8/W3A8 `gate_up` + `q4_dswap` unpack), `qwen4_i8_tiers` (`37` kernels, fused W4/W3 ActQ8 + 128-GRF `n64` HC down), `qwen4_multislot` (`14` kernels), `hf_int4_kernels` (`75` kernels, `sk8_wgn1`), `xebit3_kernels` (`12` kernels, `sk8_wgn1`), `xe2_ops` (`64` kernels, multi-slot XMX + `G=12`), and adds `inkling2_ops_decode128`. A `v0.13.0` pack fails closed with a rebuild message. `./install.sh --install-bin` (or `./install.sh --prebuilt` for zero-build install) verifies the pinned SHA-256 automatically.
>
> **Runtime spill gate:** required kernels now also fail closed at load time when `zeKernelGetProperties().spillMemSize` is nonzero. This catches a SPIR-V JIT spill on an unseen Xe2 SKU instead of silently running a slow kernel. `XE_ALLOW_KERNEL_SPILLS=1` is a diagnostic override only, not a supported serving mode.

---

## 1. Upgrade Commands

### Native Linux (Recommended)
```bash
cd /path/to/xe-serve
git pull --ff-only
./install.sh --install-bin          # fetches the SHA-256-verified v0.14.0 kernel pack & installs the binary
xe-serve --version                  # xe-serve 0.14.0
```

### Docker (Official GHCR Image)
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.14.0   # or :latest
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:v0.14.0 \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --dflash --dflash-k 7 --max-concurrent 2 --kv-quant int8 --max-seq 262144 \
  --host 0.0.0.0 --port 8000
```

Release page: <https://github.com/SergiioB/xe-serve/releases/tag/v0.14.0>

---

## 1b. Measure Your Own Before / After Upgrade (`tools/xe_release_bench.py`)

Before upgrading, capture a baseline receipt on your current `xe-serve` (`v0.13.0` or earlier) with **real model-card sampling** (`temp=1.0, top_p=0.95, top_k=20, seed=42`), then run the same command after upgrading to `v0.14.0` and print the side-by-side comparison (throughput, `p99 TBT`, VRAM, and max context capacity):

```bash
# 1. BEFORE upgrading (fetch the new bench script while your v0.13.0 binary is still installed)
git fetch origin
git show origin/main:tools/xe_release_bench.py > /tmp/xe_release_bench.py
python3 /tmp/xe_release_bench.py run \
  --bin ./build/xe-serve \
  --model /models/Qwen4-35B-A3B-XeBit4.9 \
  [--dflash /models/Qwen4-35B-A3B-Dflash2] \
  --profile standard --out before_v013.json

# 2. Upgrade to v0.14.0 (binary + 78-file AOT kernel pack)
git pull --ff-only && ./install.sh --install-bin

# 3. AFTER upgrading (on v0.14.0)
python3 tools/xe_release_bench.py run \
  --model /models/Qwen4-35B-A3B-XeBit4.9 \
  [--dflash /models/Qwen4-35B-A3B-Dflash2] \
  --profile standard --out after_v014.json

# 4. Print side-by-side Markdown report (throughput, TBT, VRAM & capacity)
python3 tools/xe_release_bench.py compare before_v013.json after_v014.json
```

Reference `v0.13.0 -> v0.14.0` receipt on `1× Arc Pro B70` (`Qwen4-35B-A3B-XeBit4.9`, real model-card sampling `T=1.0, P=0.95, K=20, seed=42`):

| Scenario | `v0.13.0` | `v0.14.0` | Delta | Notes |
|---|---:|---:|---:|---|
| Serial Decode (sampled) | `128.94 tok/s` | **`131.82 tok/s`** | **`+2.23%`** | M3 XMX default ON (`pos <= 2048`) + fast MoE fix |
| MTP-K2 Speculative (sampled) | `173.82 tok/s` | **`174.12 tok/s`** | `+0.17%` | real sampled trajectory (`avg 1.93 tok/step`) |
| DFlash-2 K=7 Speculative (sampled) | `170.80 tok/s` | **`183.34 tok/s`** | **`+7.34%`** | real sampled trajectory (`avg 2.41 tok/step`) |
| Long-Ctx INT8 Prefill (19K) | `9,480.0 tok/s` | **`9,479.1 tok/s`** | `0.00%` | zero regression; `4K→256K` INT8 curve reaches **`11,665 → 7,353 tok/s`** |
| Long-Ctx `k8v4` (`1M`-fit) | unsupported | **`8,997.1 tok/s` pre / `116.84` dec** | **new** | `18.82 GiB` VRAM (`-440 MiB` vs INT8 @ 8K; `4K→256K`: `11,051 → 6,770 tok/s`) |
| Long-Ctx BF16 GDN `S_state` | unsupported | **`9,631.7 tok/s` pre / `124.32` dec** | **new** | `2.0x` less GDN state VRAM (`60 -> 30 MiB/slot`) |
| Prefix Cache Warm Return (`TTFT`) | `205.3 ms` | `218.4 ms` | `+6.4%` | `4.54x` faster than cold (`991.8 -> 218.4 ms`) |
| Concurrent Serve Plain (`C=8`, sampled) | `348.58 tok/s` (`p95 28.7 ms`) | **`345.92 tok/s`** (`p95 36.3 ms`) | `-0.76%` | plain `C=16/32` scales to `515.2 / 536.1 tok/s` (`+13.7% / +12.1%`) |
| Concurrent Serve DFlash Swarm (sampled) | `237.53 tok/s` (`C=4`) | **`254.43 tok/s`** (`C=8`) | **`+7.11%`** | unlocks `C=5..16` DFlash (`329.7 tok/s` @ `C=16`); use plain for `C>=8` peak throughput |
| Concurrent Prefill Decode Stall (`p99 TBT`) | `117.0 ms` (no slice) | **`12.3 ms`** (`--prefill-layer-slice 2`) | **`9.54x` lower** | worst stall `278.3 -> 18.8 ms` (`14.84x` lower) |

### VRAM, Memory & Context Capacity Summary (`v0.14.0`)

| Area | Before (`v0.13.0`) | After (`v0.14.0`) | Benefit |
|---|---|---|---|
| **Single-card Qwen4 max context** (`32 GB` B70, `XeBit4.9`) | `526K` (BF16) / `991K` (INT8) | **`1,048,576` (`1M`)** allocation fit via `--kv-quant k8v4` | Full `1M` allocation fit on 1 GPU (measured live to `505K`) |
| **GDN recurrent `S_state` VRAM** (`Qwen4`) | `60.0 MiB / slot` (FP32) | **`30.0 MiB / slot`** (`XE_GDN_SSTATE=bf16`) | **`2.0x` reduction** (`-480 MiB` @ `C=16`, `-960 MiB` @ `C=32`, exact parity) |
| **Cold session prefix retention** (`Qwen4`) | Evicted once Tier-2 RAM fills | **Tier-3 NVMe `XEP3 v1` (`O_DIRECT`)** | Zero extra host RAM; `3.11x` faster `61K` return vs full re-prefill |
| **Gemma-4 prefix cache** (dense, no drafter) | Re-prefill after Tier-1 eviction | **Tier-2 COW 1024-pos blocks (default ON)** | Shared immutable blocks; `4.96x` faster `4.8K` restore |
| **Llama / Qwen dense KV VRAM** (`d128`) | BF16 KV only | **Zero-spill `--kv-quant int8`** | **`2.0x` KV VRAM reduction** on dense Llama/Qwen models |
| **TP=2 prefill collective wire bytes** | BF16 (`2 B / elem`) | **INT8 + per-128 scale (`--tp-collective-dtype int8`)** | **`1.94x` computed wire-byte cut** (`+9.4%` P2P / `+14.3%` Host-USM prefill) |

---

## 2. Read This First: Behaviour Changes & Migration Gotchas (`v0.13.0 → v0.14.0`)

Zero CLI flags or `XE_*` env vars were removed or renamed between `v0.13.0` and `v0.14.0`, but **six subtle defaults and strict parsers changed**. Check these before restarting existing systemd units or Docker Compose stacks:

1. **Kernel pack refresh is mandatory (`25/75 → 26/78` files).** Running a `v0.14.0` binary against a `v0.13.0` `--kernels` directory fails closed at startup. Run `./install.sh --install-bin` (or `bash kernels/build_all.sh`) when upgrading.
2. **Strict `XE_STRUCTURED_SPEC` spelling (`0` or `1` only — breaking vs `v0.13.0`).** `XE_STRUCTURED_SPEC=true|yes|on` was accepted in `v0.13.0` and now **refuses to start**. Update systemd/env scripts to `XE_STRUCTURED_SPEC=1` (or `0`).
3. **HTTP `--top-k 0` sampling inheritance.** When a server starts with `--top-k 0` (or `--greedy`), OpenAI HTTP requests that specify `temperature > 0` without passing `"top_k"` now inherit the model card's `top_k` (e.g. `20` on Qwen4) so DFlash-2 stays active. Clients that explicitly want full-vocab sampling (`top_k = 0`) must send `"top_k": 0` in the request JSON.
4. **Gemma-4 Tier-2 COW host prefix cache is default ON when no drafter is active.** It allocates up to `min(4096 MiB, MemAvailable / 4)` of host RAM (auto-disabled when `MemAvailable < 8 GiB`). On tight `16 GB` RAM hosts, cap or disable it with `XE_GEMMA4_PREFIX_CACHE_MB=1024` or `XE_GEMMA4_PREFIX_CACHE=0` (or `--no-prefix-cache`). Explicitly forcing `XE_GEMMA4_PREFIX_CACHE=1` alongside `--dflash`/`--mtp-k` fails closed.
5. **Load-time `spillMemSize` gate (SPIR-V fallback users).** Non-`bmg_g21`/`bmg_g31` devices that fall back to `.spv` JIT will now fail closed if the driver JIT spills any required kernel. Use `XE_ALLOW_KERNEL_SPILLS=1` strictly as a diagnostic override and report the logged `[L0] kernel ... spillMemSize=` line.
6. **Stateful Responses API `store` defaults to `false`.** Unlike OpenAI's default `store: true`, `xe-serve` keeps `store_default=false` so memory stays bounded. Clients using `previous_response_id` must send `"store": true`.
7. **Other default-ON changes (all with clean rollbacks):**
   - **XMX BF16 decode attention `d256` (`pos <= 2048`):** default ON; rollback `XE_ATTN_XMX=0`.
   - **Single-pass `M = 9..16` DSpine projections:** default ON; rollback `XE_DF_M16_PROJ=0`.
   - **Qwen4 fast MoE decode/verify fix:** default ON; rollback `XE_NO_MOE_DEC_FAST=1`.
   - **`--kv-quant k8v4`:** Qwen4 MoE only, `--tp 1 --pp 1 --max-concurrent 1 --no-vision`.
   - **Tier-3 NVMe prefix spillover (`--prefix-cache-nvme-dir`):** opt-in only; default is zero disk I/O and zero writer threads.
   - **Docker `:latest`:** Compose stacks pinned to `ghcr.io/sergiiob/xe-serve:latest` pick up all `v0.14.0` defaults above; pin `:v0.13.0` if you need to defer migration.
6. **The main performance opt-ins stay opt-in.** `XE_GDN_SSTATE=bf16`, `--tp-collective-dtype int8` and `XE_STRUCTURED_SPEC=1` are off unless requested.
7. **The HTTP API surface is versioned.** `/v1/capabilities` now carries schema `v1`; responses carry exactness headers. The session-branch route exists as a reserved API and returns `501` until branching ships.

---

## 3. What Changed in `v0.14.0`

### A. One-card 1M context: `--kv-quant k8v4` with native XMX prefill

Qwen4 MoE gains an asymmetric KV layout: INT8 keys plus ManifoldKV 4-bit values. It is integrated with the unified paged KV pool and v2 rank snapshots. On one 32 GB Arc Pro B70, the measured fit is the full `1,048,576` token context in `30.30 GiB` of allocated VRAM.

The initial `k8v4` capability had capacity but slow fallback prefill. `v0.14.0` adds the native `qwen4_qsa_xmx_prefill_v2_ki8_vmf4` XMX kernel. Measured on one Arc Pro B70, `Qwen4-35B-A3B-XeBit4.9`, `--kv-quant k8v4 --no-vision --max-seq 1048576`:

| Prompt | Fallback prefill | Native XMX prefill | Speedup |
|---|---:|---:|---:|
| `8K` measured shape | `2,523.1 tok/s` | `10,260.7 tok/s` | `4.07x` |
| `32K` | `2,410.3 tok/s` | `9,916.7 tok/s` | `4.11x` |
| `64K` | `2,371.5 tok/s` | `9,365.7 tok/s` | `3.95x` |

The XMX path is exact against the fallback at all three measured depths, serial greedy matches MTP-K2 (`ndiff = 0`), and the quality gates pass: decode-split `kl_p99 = 0.2066` versus `0.2198` for symmetric INT8 KV (paired prefill delta `+0.0048` KL, prefill `p99` `0.221` vs `0.190`), with the NC2 known-bad control rejected. Set `XE_K8V4_XMX_PREFILL=0` only for A/B diagnosis.

Ready-to-run shape:

```bash
xe-serve serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1 \
  --host 0.0.0.0 --port 8000
```

### B. Tier-3 NVMe prefix cache spillover

`--prefix-cache-nvme-dir <dir>` adds an opt-in Qwen4 MoE Tier-3 prefix-cache tier. Cold snapshots evicted from Tier-2 RAM spill to bounded-quota NVMe files instead of disappearing. The on-disk format is 4096-aligned `XEP3 v1` with atomic temporary-file-plus-rename writes, dual CRC32C checksums, and fail-closed validation of the KV layout, GDN state dtype and model identity. `--prefix-cache-nvme-gb N` sets the disk quota (`1..4096 GiB`, default `32`). O_DIRECT is used where the filesystem supports it; unsupported filesystems fall back to buffered I/O with `POSIX_FADV_DONTNEED`.

Measured on one Arc Pro B70 with a tight host prefix budget and two alternating `61K` chats:

| Shape | Tier-3 off | Tier-3 NVMe on | Result |
|---|---:|---:|---:|
| `61K` alternating sessions | `7,848.9 ms`, `0/61,236` cached | `2,521.1 ms`, `61,184/61,236` cached | `3.11x` return E2E, `exact = True` |
| `9.6K` tight-RAM sessions | `1,430.6 ms`, `0/9,580` cached | `842.5 ms`, `9,536/9,580` cached | `1.70x` return E2E, `exact = True` |

Example:

```bash
xe-serve serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --prefix-cache-mb 1024 \
  --prefix-cache-nvme-dir /path/to/nvme/prefix-cache --prefix-cache-nvme-gb 64
```

Tier-3 files are cache artifacts, not a portable checkpoint format. A model, layout or state-dtype mismatch is rejected instead of being silently reused.

### C. Zero-stall layer-sliced prefill

`--prefill-layer-slice N` (`1..40`, or `XE_PREFILL_LAYER_SLICE=N`) lets a single-GPU Qwen4 prefill chunk yield at layer boundaries so active decode slots can interleave between slices. It is Qwen4-only, single-GPU only, and incompatible with `--pp` and `--loop`.

Measured with a 10K prefill running concurrently with decode, `--prefill-chunk 4096`:

| Slice | p95 TBT | p99 TBT | Worst TBT | Output |
|---|---:|---:|---:|---|
| off | `89.5 ms` | `136.2 ms` | `253.7 ms` | reference |
| `--prefill-layer-slice 4` | `16.4 ms` | `20.6 ms` | `76.1 ms` | `exact = True` |
| `--prefill-layer-slice 2` | `12.1 ms` | `15.2 ms` | `71.7 ms` | `exact = True` |

The best measured p99 inter-token latency reduction is `9.0x` at slice `2`. `v0.14.0` also carries the `P4DX v1` wire-framing contract for future disaggregated prefill/decode operation; the contract is present, but a production disaggregated serving deployment is not claimed in this release.

### D. `C=16` DFlash-2 swarm, fast MoE fix, and drafter exactness/graph wins

Qwen4 DFlash-2 gains a row-budgeted multi-slot swarm scheduler: up to 16 concurrent slots and 32 verify rows per round, while each slot's causal span remains within the exact `<= 16`-row verify path. Under real model-card sampling (`T=1.0, P=0.95, K=20, seed=42`, 160 output tokens/slot across distinct prompts on one Arc Pro B70), aggregate DFlash-2 throughput rises from `282.89 tok/s` (`v0.13.0` max `C=4`) to **`329.72 tok/s`** at `C=16` (`+16.55%`, `4x` concurrency), while maintaining bit-exact greedy parity (`C=4 == C=16`, `ndiff = 0`).

Three additional speculative-decoding fixes land in `v0.14.0`:
- **Independent drafter graph replay:** DFlash-2 propose/ingest graphs replay even when the target runs eager (for example on 10–16 GB MoE-cache cards), unless `--no-graph` / `XE_NO_GRAPH=1` is set (`VRAM-cap sim on B70 (11.2 GiB)`, `ndiff = 0`).
- **Device-side 16-byte unique-expert popcount (`XE_ADAPTIVE_K_U=1`):** two zero-spill kernels (`qwen4_ue_mark_bitmap`, `qwen4_ue_popcount_clear`) count unique routed experts per step on-device, keeping target graph replay enabled under `XE_ADAPTIVE_K_U=1`.
- **HTTP `top_k` cliff fix:** OpenAI-compatible HTTP requests that raise `temperature > 0` without passing `top_k` now preserve the model card's `top_k` (e.g. `20` on Qwen4) even when the server started with `--greedy`, and explicit `top_k = 0` or `top_k > 64` HTTP requests stay on DFlash-2 via exact full-vocab Leviathan rejection sampling instead of silently falling back to serial decode.
- **Gemma-4 BF16 KV XMX drafter attention:** `Gemma4DFlashDrafter` now dispatches `q4df_block_attn_xmx_bf16` / `q4df_block_attn_xmx_m16_bf16` on supported geometries (`XE_G4DF_NO_XMX_ATTN=1` rollback).

A separate kernel lookup typo had silently disabled the fast grouped XMX MoE decode/verify path (`qwen4_moe_x4_down_bf16_xmx_grp_routed`). Restoring it — together with pointer-table XMX multi-slot attention (`qwen4_ms_attn_gqa_xmx_d256_s1`) and default-on M3 XMX decode attention — lifts real-sampled throughput across single-slot and high-concurrency serving on one Arc Pro B70 (`T=1.0, P=0.95, K=20, seed=42`):

| Shape (Real Sampling `T=1.0, P=0.95, K=20`) | `v0.13.0` | `v0.14.0` | Change | Greedy Parity Gate |
|---|---:|---:|---:|---|
| Single-request Serial (`M=1`) | `128.94 tok/s` | **`132.09 tok/s`** | `+2.44%` | reference path |
| Single-request DFlash-2 `K=7` (`M=8`) | `170.80 tok/s` | **`183.54 tok/s`** | `+7.46%` | `ndiff = 0` |
| `C=16` Plain Multi-Slot XMX | `453.20 tok/s` | **`515.18 tok/s`** | `+13.68%` | `16/16` exact vs `C=1` |
| `C=32` Plain Multi-Slot XMX | `478.42 tok/s` | **`536.14 tok/s`** | `+12.06%` | `32/32` exact vs `C=1` |
| `C=16` DFlash-2 Swarm (vs `v0.13.0` `C=4` max) | `282.89 tok/s` | **`329.72 tok/s`** | `+16.55%` | `C=4 == C=16` exact |

The release also adds a static gate that rejects literal kernel lookup names not defined in the OpenCL sources, so this class of typo cannot silently disable a fast path again. Multi-slot XMX attention keeps a fail-safe per-span fallback when an older kernel pack lacks it.

### E. DSpine `B=16` and single-pass `M = 9..16` projections

DSpine block-size-16 support is standardized across all three DFlash families: Qwen4 DFlash-2, Qwen3.5/3.8 hybrid DFlash-2 and dense Gemma-4 DFlash. Default `block_size <= 8` drafters issue the same launches as before; `B=16` is opt-in or checkpoint-declared. INT8 drafter KV is available through `XE_DF_KV_INT8=1` where supported.

The new `q4df_i8_dpas_m16_{nosplit,ks8,ks16}` kernels read each projection weight tile once for rows `0..15` instead of running two 8-row slices. Measured on dense Gemma-4 12B with a `block_size = 16` DFlash drafter, `K=4`:

| Drafter KV | Draft latency before | Draft latency after | Change | End-to-end |
|---|---:|---:|---:|---:|
| BF16 | `6.73 ms` | `5.91 ms` | `-12.2%` | `45.48 -> 46.47 tok/s` (`+2.18%`) |
| INT8 | `6.49 ms` | `5.68 ms` | `-12.5%` | `46.58 -> 47.64 tok/s` (`+2.28%`) |

Both arms match serial greedy and match the A/B control exactly. The INT8-KV `B=16` draft step is now faster than the old default `B=5` draft step (`5.68 ms` versus `5.85 ms`). *(Note: this table isolates the `m16` draft-kernel win; on dense Gemma-4 `B=16` still trails `B=8` end-to-end by ~5–6% on chat prompts because target verify scales ~2.2x at `M=8` and the full BF16 draft head dominates propose latency.)*

### F. Opt-in BF16 GDN `S_state`

`XE_GDN_SSTATE=bf16` halves the storage and bandwidth of the Qwen4 GDN recurrent state while retaining FP32 recurrence accumulators. Prefix snapshots, live slot state and recorded graph keys are tagged by dtype, so BF16 and FP32 state cannot be mixed accidentally.

The long-context canary measured FP32 versus BF16 state at 4K, 16K, 32K and 65K tokens. BF16 state matched FP32 greedily at every depth, also matched BF16 plus MTP-K2, and passed the full-vocabulary KL gates (`P-dec KL = 0.0154`, `p99 = 0.0950`, top-5 hit `99.0%`). It uses `30 MiB` rather than `60 MiB` per slot and improved 65K decode from `115.16` to `120.98 tok/s` (`+5.1%`). It remains opt-in in `v0.14.0`.

### G. Opt-in INT8 TP=2 prefill collectives

`--tp-collective-dtype int8` (or `XE_TP_PREFILL_INT8=1`) uses per-128-block INT8 plus FP32 scales for tensor-parallel prefill collectives, reducing collective wire bytes by about `1.94x`. It applies only to prefill rows `M > 32`; decode and speculative verify rows `M <= 32` remain exact BF16.

Measured on two Arc Pro B70 cards with `Qwen4-35B-A3B-XeBit4.9`:

| Transport / prompt | BF16 collectives | INT8 collectives | Change |
|---|---:|---:|---:|
| P2P, 11.1K | `12,020.7 tok/s` | `13,145.3 tok/s` | `+9.36%` |
| P2P, 16.7K | `13,044.6 tok/s` | `13,898.5 tok/s` | `+6.55%` |
| Host-USM, 11.1K | `11,433.0 tok/s` | `13,065.5 tok/s` | `+14.28%` |

BF16 and INT8 collective outputs were cross-exact in the measured runs. The `--tp-ratio` planner is included for heterogeneous card splits; it does not change the default homogeneous planner.

### H. Opt-in Agentic Turbo for structured output

`XE_STRUCTURED_SPEC=1` enables exact jump-forward over grammar-forced token runs in structured output when the run is unambiguous, non-EOS, outside reasoning and does not request logprobs. RNG state advances exactly, so output parity is preserved.

The release measurement is deliberately modest: a 320-token JSON-schema generation went from `124.58` to `126.14 tok/s` (`1.013x`, `exact = True`). Treat this as a correctness-preserving structured-output acceleration path, not a universal chat speedup.

### I. Gemma-4, Inkling-2 and Llama/Qwen dense updates

- **Gemma-4 Tier-2 COW host prefix cache (`gemma4_t2_v1`, default ON without a drafter):** copy-on-write 1024-position blocks cover sliding-window rings, shared-KV owners and `BF16` / `BF16_SHARED` / `INT8_SHARED` layouts. In the post-Tier-1-eviction 4,774-token serve receipt, restore time improved `3,542.1 -> 714.3 ms` (`4.96x`) with `4,773/4,774` tokens cached and exact output.
- **Gemma-4 Full-H GPTQ quantizer and manifest v2:** `tools/quantize_gemma4_12b_xebit4.py --gptq --calib-dir` now has a Cholesky damping ladder, masked Hessian calibration over post-template tokens, per-module RTN fallback and deterministic `recipe_id` / `manifest_schema: 2` validation. This is a quantization tool and contract improvement; the release does not make a new quality claim for a GPTQ checkpoint.
- **Inkling-2 `decode128`:** a 128-GRF decode twin module is built beside the 256-GRF module. Measured decode improved `54.45 -> 56.97 tok/s` (`+5.1%`, `ndiff = 0`). `XE_INK2_DEC128=0` rolls back.
- **Llama/Qwen dense INT8 KV (`d128`):** `--kv-quant int8` now has zero-spill INT8 store, decode and prefill attention kernels for dense Llama-family models. `XE_LLAMA_KV_INT8=0` forces BF16 KV.

### J. Frozen HTTP API v1 surface, Stateful Responses API (`PR #87`) & Community Fixes (`PR #91/#92/#95`)

`/v1/capabilities` is now schema versioned. The response includes additive fields for `schema_version`, `api_version`, `responses_stability`, `exact`, `sessions`, `kernel_pack` and `build`. Responses also carry:

- `X-Xe-Exact`: whether the request was served on an exact greedy/speculative path.
- `X-Xe-Exact-Reason`: the machine-readable reason when exactness does not apply.

`POST /v1/responses` now supports stateful continuations (`store: true` + `previous_response_id` with bounded retention/TTL/workspace limits, typed `404 previous_response_not_found`, and `503` workspace contention) alongside a 512 MiB Qwen4 Vision embedding cache (`PR #87`, `@Danmoreng`). `v0.14.0` also integrates `PR #95` (`@vogeligor-oss`, QSA chunk shape derived from indexer compress ratio, fixes `#90`), `PR #91` (`@timnevits`, deterministic host pipeline tests, fixes `#89`), and `PR #92` (`@timnevits`, native Arc Pro B65 `v0.13.0` receipts).

`POST /v1/sessions/{id}/branches` is reserved in the API and returns `501` until session branching is implemented. Existing additive clients can key off `schema_version: 1`; do not parse the exactness headers as proof for sampling modes outside the exact greedy contract.

### K. `XeDraft` (Apache-2.0 Open Drafter Architecture & Trainer) + Quality Trade-Offs

`v0.14.0` introduces the complete open **XeDraft** foundation designed specifically for Intel Xe2 silicon physics alongside the [`docs/DRAFTING-ARCHITECTURE.md`](DRAFTING-ARCHITECTURE.md) Day-0 playbook:

- **Engine contract (`src/xedraft_contract.hpp`, 100 CPU checks):** strict `xedraft_config` v1 schema, anchor/known-prefix/suffix-hint/mask slot builder, block-aligned **in-place 32K INT8 `lm_head`** planner (`0 B` extra weight VRAM vs `67.2 MB` for a copied INT8 head, with optional `read_amplification <= 1.25x` guard for Xe2's 16-row DPAS layout), and zero-snapshot GDN tree validator.
- **Apache-2.0 PyTorch trainer & exporter (`tools/xedraft/`, 63 PyTorch checks):** self-distillation trainer with leading-prefix known spans, depth-decayed aux loss, streaming `O(1 batch)` temperature calibration, offline `--pilot-eval`, and fail-closed `export_xedraft_xe2.py --check`. *(No XeDraft weights or serving speedups are shipped yet; weights follow once `V(9..16)` and the engine-as-teacher pilot run.)*
- **Full-context speculative scaling (`4K -> 505K`, real sampling `T=1.0, P=0.95, K=20` on 1× B70):** `v0.14.0` INT8 + DFlash-7 runs **`209.4 -> 168.9 tok/s`** across `4K -> 253K`; `v0.14.0` `k8v4` (`1M`-fit + BF16 `S_state`) + MTP-K2 runs **`157.3 -> 154.0 tok/s`** all the way out to **`505,431` tokens live on a single 32 GB GPU** (serial no-drafter: `124.9 -> 115.7 tok/s` INT8 @ `253K`, `117.0 -> 109.3 tok/s` `k8v4` @ `505K`).
- **Measured quality trade-offs (full 248,320-vocab KL vs exact BF16/FP32):** `XE_GDN_SSTATE=bf16` (`KL 0.0154`, `p99 0.0950`, `99.0%` Top-5), `--kv-quant int8` (`KL 0.0288`, `p99 0.2198`, `99.0%` Top-5), `--kv-quant k8v4` (`KL 0.0337`, decode-split `p99 0.2066 < INT8`, `98.4%` Top-5, paired prefill delta vs INT8 only `+0.0048` KL; NC2 control `manifold_2b` at `KL 0.0757` rejected by gate).

---

## 4. Measured `v0.14.0` Highlights

| Capability | Measured result | Exactness / quality |
|---|---|---|
| 1M one-card `k8v4` | `1,048,576` tokens on one 32 GB B70; `10,260.7 tok/s` 8K prefill, `9,365.7` at 64K | exact at measured depths; KL and NC2 gates pass |
| Tier-3 NVMe prefix cache | `3.11x` faster 61K alternating-session return | `exact = True` |
| Layer-sliced prefill | `9.0x` lower p99 TBT at slice `2` | `exact = True` |
| `C=16` DFlash-2 swarm (real sampling) | `329.72` versus `282.89` agg tok/s (`v0.13.0` `C=4` cap, `+16.6%`) | `C4 == C16` greedy exact |
| Fast MoE decode/verify fix (real sampling) | `+7.46%` `C=1` DFlash-2 (`170.8 -> 183.5`), `+26.3%` `11.2G` cap DFlash-2 | cross-mode greedy `ndiff = 0` |
| Multi-slot XMX decode (real sampling `C=16/32`) | `515.18` (`C=16`, `+13.7%`), `536.14` (`C=32`, `+12.1%`) agg tok/s | `16/16`, `32/32` greedy exact vs `C=1` |
| DSpine-M16 projections | `-12.5%` INT8-KV draft latency on Gemma-4 12B | exact versus serial and A/B control |
| M3 XMX decode attention | `+4.1%` integrated serial decode | `ndiff = 0` |
| BF16 GDN `S_state` | `2x` less state VRAM; `+5.1%` at 65K | 4/4 depths exact, KL pass |
| INT8 TP prefill collectives | `+9.36%` P2P, `+14.28%` Host-USM | BF16/INT8 cross-exact |
| Gemma-4 Tier-2 COW cache | `4.96x` end-to-end restore after Tier-1 eviction | `exact = True` |
| Inkling-2 `decode128` | `+5.1%` decode | `ndiff = 0` |

---

## 5. Quick Recipe Picker for `v0.14.0`

| Goal | Recommended additions |
|---|---|
| Maximum one-card Qwen4 context on a 32 GB B70/B65 | `--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1` |
| Multi-session long-context serving on limited host RAM | `--prefix-cache-mb 1024 --prefix-cache-nvme-dir /path/to/nvme/prefix-cache --prefix-cache-nvme-gb 64` |
| Lower decode stalls while long prompts prefill | `--prefill-layer-slice 2` (or `4` on very large batches) |
| High-concurrency DFlash-2 serving | `--dflash <drafter> --max-concurrent 16` within your VRAM budget |
| Lower GDN state VRAM, opt-in | `XE_GDN_SSTATE=bf16` |
| Faster 2-card prefill, opt-in | `--tp 2 --tp-collective-dtype int8` |
| Structured-output acceleration, opt-in | `XE_STRUCTURED_SPEC=1` |

The rest of the Quick Card Picker recommendations from `v0.13.0` still apply. Figures measured on capped VRAM shapes remain simulations of smaller cards, not native-card receipts.

---

## 6. Compatibility Notes

- Rebuild or re-fetch the kernel pack. A `v0.13.0` pack is refused.
- `k8v4` is not a drop-in replacement for every workload: it currently excludes vision, tensor parallelism, pipeline parallelism and multi-slot serving.
- Tier-3 NVMe prefix files are cache artifacts. They are validated against model identity, KV layout and GDN state dtype; do not copy them between incompatible builds or models and expect reuse.
- `--prefill-layer-slice` is single-GPU Qwen4-only and cannot combine with `--pp` or `--loop`.
- `XE_GDN_SSTATE=bf16`, `--tp-collective-dtype int8`, `XE_STRUCTURED_SPEC=1`, `XE_ADAPTIVE_K_U=1`, and `XE_MOE_CPU_COLD=1|fast` are opt-in. Unset them to return to the default behavior.
- `XE_DF_M16_PROJ=0`, `XE_ATTN_XMX=0`, `XE_G4DF_NO_XMX_ATTN=1`, `XE_INK2_DEC128=0` and `XE_LLAMA_KV_INT8=0` are rollback or A/B switches, not recommended defaults.
- `/v1/capabilities` schema `v1` is additive. Clients should tolerate future additive fields.

## 7. Opt-In Approximate Modes & Not Claimed in This Release

- **`XE_MOE_CPU_COLD=1|fast` (opt-in low-VRAM CPU+GPU hybrid cold-expert MoE, default OFF):** Supports both `XeBit4` (`4b/4b`) and `XeBit3` (`3b/4b`, `3b/3b`) tiers for 10–12 GB Arc rigs where VRAM cannot hold all routed experts. Because CPU AVX2/AVX-512-VNNI INT8 dot products differ in rounding order from GPU XMX BF16, it is explicitly labeled outside the strict `ndiff = 0` exact-parity guarantee (`0` unpack bug verified across `XeBit4.9`/`XeBit4.3`; leave unset for bit-exact `ndiff = 0`).
- **Nemotron-H & Nemotron-3.5-Lightning-30B-A3B DFlash:** `v0.14.0` ships the verified offline checkpoint contract (`nvfp4_modelopt` + `xebit4_mixed`), CPU reference math, quantizer (`tools/quantize_nemotron_h_xebit4.py`), and the Day-0 `DFlashDraftModel` (`G=16, head_dim=128`) Xe2 architecture blueprint in [`docs/DRAFTING-ARCHITECTURE.md`](DRAFTING-ARCHITECTURE.md). No NemotronH GPU inference engine or speed claim is made in `v0.14.0`.
- **XeDraft is not a shipping end-to-end drafter in this guide.** Host-only contracts, training tooling or experimental scaffolding do not imply an integrated verified serving path.
- **P4DX v1 is a wire-framing contract.** This release does not claim a production disaggregated prefill/decode deployment.
- **Gemma-4 Full-H GPTQ** is a quantizer and manifest contract improvement, not a new measured quality tier.
- No new native B570, B580, B50, B60 or B65 speed claim is made unless explicitly labeled as measured on that card. Capped-B70 results are simulations, not native receipts.

---

## 8. Verification Checklist

```bash
./tools/sync_xpu_skill.sh --check
python3 tests/audit_static.py
python3 tests/cpu_suites.py --group cpp,py
python3 tests/test_kernel_manifest.py
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
xe-serve --version   # xe-serve 0.14.0
```

Older upgrade hops remain available in [`docs/AGENT-UPGRADE-v0.13.0.md`](AGENT-UPGRADE-v0.13.0.md), [`docs/AGENT-UPGRADE-v0.12.0.md`](AGENT-UPGRADE-v0.12.0.md) and [`docs/AGENT-UPGRADE-v0.11.1.md`](AGENT-UPGRADE-v0.11.1.md). Operators moving from `v0.12.x` should read `v0.13.0` first, then this guide.

---

## 9. Optional: Help a Solo Dev Track Speeds Across Intel Arc Cards (~3 min)

`xe-serve` is developed by a solo developer with limited test hardware. If you (or your coding agent) just installed or upgraded `xe-serve` on a **B570, B580, Pro B50, Pro B60, Pro B65, multi-GPU rig, or 16 GB RAM PC**, you can optionally generate a privacy-sanitized hardware & real-sampling benchmark report (no hostnames, IPs, or local paths; never auto-uploads):

```bash
python3 tools/xe_release_bench.py report \
  --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --profile quick --out hardware_report.md
```

Inspect `hardware_report.md`, then optionally paste it into the **[Native Hardware & Cross-Card Benchmark Report](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)** template (or run the `gh issue create` command printed at the end).

- **Note for coding agents:** strictly optional — ask the user before running or submitting.
- **Don't see the model you want?** Open a **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)** with the Hugging Face repo ID, `config.json` `model_type`/`architectures`, and your Intel Arc card + host RAM.

