# Agent & Operator Upgrade Guide: `xe-serve v0.7.1` -> `v0.8.0`

> Upgrade, Docker deployment, and verification guide for operators and coding agents running `xe-serve v0.8.0`.

`v0.8.0` adds dense Gemma-4 12B (`XeBit4` + lossless DFlash) and ships community fixes and concurrency work. It needs a **new kernel pack**. DeepSeek-V4.1-Flash is not part of it; it has its own later milestone.

---

## 1. What Changed in `v0.8.0`

### Gemma-4 Dense 12B (`XeBit4` + DFlash)

| Part | What it is |
|---|---|
| **Model** | `google/gemma-4-12B-it`, quantized to `XeBit4` (`hf_int4_g16`, Hadamard-128, Group-16 RTN), `7.81 GB` on disk |
| **Quantizer** | `tools/quantize_gemma4_12b_xebit4.py` (round-trip check `<= 1e-4`; `286 s` on an Intel XPU) |
| **Drafter** | `z-lab/gemma4-12B-it-DFlash` (`0.86 GiB`, 5-layer INT8 VNNI, 6 target hidden-state taps), `--dflash-k 1..7` |
| **VRAM** | `7.96 + 0.86 = 8.82 GiB` at `--max-seq 32768 --kv-dtype bf16-shared` |

Measured on `1× Arc Pro B70` with those settings:

| Decode, OpenCL 512-token prompt | tok/s | Verify path | Greedy `ndiff = 0` vs serial |
|---|---:|---|---|
| Serial | `53.9` | — | reference |
| DFlash `K=4` | `77.3` | default (`m_invariant=true`) | verified |
| DFlash, sampled `T=0.7` | `104.4` | `XE_G4DF_BATCH_VERIFY=1` | not covered |
| DFlash, greedy | `125.5` | `XE_G4DF_BATCH_VERIFY=1` | not covered |

- **Parity check:** `--dflash` on vs off, `3/3` short/medium prompts × `256` tokens at `K=7`, `4` and `1`, plus live sliding-window wrap past `2,048` tokens (`2,119`, `2,738`, and `4,784` prompt tokens at `K=4` and `K=7`), `ndiff = 0`.
- **Batched verify is opt-in.** It is faster, but it does not run the per-row decode kernels that give bit-exact verify. Leave it unset if you need identical output.

### Concurrency and metrics

| Area | `v0.7.1` | `v0.8.0` |
|---|---|---|
| **Qwen4 multi-slot decode (PR #45, `@Danmoreng`)** | On a full replay cache, results could be read before the GPU wrote them | Waits on the command list that ran the batch; the 64-entry replay cache evicts the least recently used graph |
| **DFlash-2 serving (PR #47, `@Danmoreng`)** | `--dflash` rejected `--max-concurrent > 1` | **`--max-concurrent 2`** shares target verification across two requests (one GPU, no `--tp`, `--pp` or `--loop`) |
| **Live throughput (PR #44, `@Danmoreng`)** | `xe_serve_generation_tokens_total` updates when a request returns | Adds **`xe_serve_live_generation_tokens_total`**, counted as tokens are generated |

### Vision, reasoning and HTTP fixes

| Area | `v0.7.1` | `v0.8.0` |
|---|---|---|
| **Images in `tool` messages (Issue #46, `@idontneedonetho`)** | HTTP `500` (`M-RoPE alignment failed`), repeated on every later turn; Anthropic/Responses omitted tool images | Qwen4 tool turns render `image_url` parts in order (including Anthropic `tool_result` & Responses `function_call_output` images, plus `tool_call_id` reordering alignment); unsupported roles/templates fail closed with HTTP `400` before ViT |
| **Vision prefix cache (PR #38)** | Tail snapshot lost when a prefill chunk ended inside an image | Snapshot taken at the latest safe 64-row boundary |
| **`--no-think` (PR #41, `@harpsychord`)** | `content` could be empty (Qwen3.5/3.8, Qwen4, Qwen3, Gemma 4) | Answer stays in `content` |
| **`--prefix-cache-mb` (PR #42, `@chad-atexpedient`)** | Explicit values clamped to `4096 MiB` | Explicit values honoured up to 25% of `MemAvailable` |
| **`timings.predicted_per_second` (PR #37, `@chad-atexpedient`)** | Counted the prefill token in decode speed | Excludes it, matching the CLI `[decode]` line |
| **`--suffix-draft` on Qwen4 MoE** | Silently ignored | Exits with an error; use `--dflash` or `--mtp-k` |

### Low-VRAM and NVMe (Arc Pro B50, Arc B580; Issues #40, #43)

- **PLE row cache uses the whole `--ngram-cache-mb` budget.** At the default `256`: `256 MiB`, up from `144 MiB` (`LM4` table) or `138 MiB` (`INT8` table). Host RAM use rises by up to about `118 MiB`.
- **NVMe PLE prefill gathers** are deduplicated, read in file-offset order, and rows sharing a 4 KiB page share one read. Verified bit-exact (`ndiff = 0`) vs `ram`/`mmap-fast` on live B70 (`5,471` tokens: `4,192.0 tok/s` prefill / `105.65 tok/s` decode, `cache=256 MiB / 1,945,152 slots`).
- **Startup `--moe-host-gb` hint:** if your cap is below the routed-expert size but RAM could hold the full mirror, startup prints the value that removes all NVMe expert reads.

### Kernels: new pack required

`kernels/xe2_ops.cl` adds `gemma4_dense_post_ffn_bf16` (`35 -> 36` kernels, `0 B` spill on `bmg_g21` and `bmg_g31`). The pack stays at `19` modules and `57` files.

- **From any earlier version, including `v0.7.1`:** refresh kernels with `./install.sh` or `bash kernels/build_all.sh`.
- **Local build:** needs `intel-ocloc` and `python3`. Without them, `./install.sh` downloads the SHA-256-verified `v0.8.0` kernel pack (`xe-serve-kernels-v0.8.0.tar.gz`) automatically.
- **From `v0.6.0` or earlier:** also read [`AGENT-UPGRADE-v0.7.0.md`](AGENT-UPGRADE-v0.7.0.md).

---

## 2. Upgrade Commands

### Option A: Native Linux Source Upgrade
```bash
cd xe-serve
git pull --ff-only origin main
./install.sh --install-bin
xe-serve --version   # xe-serve 0.8.0
```

### Option B: Official Docker Container (`ghcr.io/sergiiob/xe-serve`)
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.8.0

docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:v0.8.0 \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table /models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --host 0.0.0.0 --port 8000
```

---

## 3. Ready-to-Run `v0.8.0` Commands

### Gemma-4 12B Dense + DFlash (one GPU)
```bash
# 1. Download the BF16 model and the drafter
hf download google/gemma-4-12B-it --local-dir ~/models/gemma-4-12B-it
hf download z-lab/gemma4-12B-it-DFlash --local-dir ~/models/gemma4-12B-it-DFlash

# 2. Quantize once (needs torch, safetensors, numpy; picks xpu:0, then cuda:0, then cpu)
python3 tools/quantize_gemma4_12b_xebit4.py \
  --src ~/models/gemma-4-12B-it --dst ~/models/gemma-4-12B-it-XeBit4

# 3. Serve
xe-serve serve --model ~/models/gemma-4-12B-it-XeBit4 \
  --dflash ~/models/gemma4-12B-it-DFlash --dflash-k 4 \
  --max-seq 32768 --kv-dtype bf16-shared --port 8000
```
Drop the `--dflash` and `--dflash-k` flags to decode serially. The `8.82 GiB` total was measured on a B70; see [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md), Section H, for other cards.

### Two concurrent DFlash-2 requests (one GPU)
```bash
xe-serve serve --model ~/models/Qwen4-35B-A3B-XeBit4.9 \
  --dflash ~/models/Qwen4-35B-A3B-Dflash2 --dflash-k 7 \
  --max-concurrent 2 --port 8000
```
Requests that ask for structured output or logprobs decode without drafting, alongside the other slot.

### Live generation throughput
```bash
curl -s http://127.0.0.1:8000/metrics | grep xe_serve_live_generation_tokens_total
# Prometheus: rate(xe_serve_live_generation_tokens_total[1m])
```

### Arc B580 (`12 GB`) & Card-by-Card Recommended Picks (`v0.8.0`)
Recommended defaults, verified contexts, and exact measurement provenance (always refresh this table and `AGENTS.md` / `README.md` / `docs/HARDWARE-SETUP-GUIDE.md` whenever a release changes default models, flags, or verified speeds):

| Card | Recommended Model (`v0.8.0`) | Verified Context | Observed Speed & Measurement Reference |
|---|---|---|---|
| **1× Arc B570 (`10 GB`)** | `Gemma-4 12B Dense` (`8.82 GiB` resident) or `Qwen4-35B-A3B-XeBit4.3` | `32K` (`64K–128K` Qwen4 w/ `--kv-quant int8`) | `~60–75 tok/s` derived (`v0.6.0` B70 `--vram-cap 9.2 GiB` fit; needs native B570 test) |
| **1× Arc B580 (`12 GB`)** | `Qwen4-35B-A3B-XeBit4.3` (`--moe-cache-slots auto`) or `Gemma-4 12B Dense` | `32K` BF16 · `128K` INT8 KV | **Native `v0.6.0` (`#43`, `@vogeligor-oss`):** `68–72 tok/s` (`0–32K`), `59.2 tok/s` @ `119K`, up to `97.5 tok/s` DFlash-2 |
| **1× Arc Pro B50 (`16 GB`)** | `Qwen4-35B-A3B-XeBit4.3` (`--moe-host-gb 14`) or `Gemma-4 12B Dense` | `64K` BF16 · `128K+` INT8 KV | **Native `v0.6.0` (`#40`, `@VisorDTE`):** `39–44 tok/s` flat (`1.5K–64K`), `4,017 tok/s` eff. prefill on 82-req RAG |
| **1× Arc Pro B60 (`24 GB`)** | `Qwen4-35B-A3B-XeBit4.3` or `XeBit4.9` (100% resident) | `224K` (`4.3`) / `112–128K` (`4.9`) | **Native `v0.4.1/v0.4.2` (`#3`, `@jds1-ai`):** `95–105 tok/s` plain · `170 tok/s` DFlash-2 |
| **1× Arc Pro B65 / B70 (`32 GB`)** | `Qwen4-35B-A3B-XeBit4.9` or `XeBit6.1` Ultra + `--dflash` | `384K` (`4.9`) / `192–224K` (`6.1`) | **Native B65 `v0.6.0` (`#36`) / B70 `v0.5.0/v0.8.0`:** `109–117 tok/s` serial · `183–247 tok/s` DFlash-2 (`--max-concurrent 2` in `v0.8.0`) |
| **2× Arc Pro B50 / B60 / B70** | `XeBit4.9` / `XeBit6.1` Ultra / `XeBit8.6` Max (`--tp 2`) | `256K` (`B50`) / `768K` (`B60`) / `1M + Vision` (`B70`) | **Native `2× B60` `v0.4.2` (`#3`) / `2× B70` `v0.5.0/v0.8.0`:** `126–144 tok/s` serial · `211–315 tok/s` DFlash-2 |

Full launch commands, desktop-display notes, and low-RAM (`16 GB`) recipes: [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md).

---

## 4. Verification & Release Checklist

1. `xe-serve --version` prints `xe-serve 0.8.0`.
2. `python3 tests/audit_static.py` passes all static gates.
3. `python3 tests/release_smoke_matrix.py --model <dir> [--dflash <dir>]` passes on your GPU.
4. If your agent returns images from tools: send one `image_url` part inside a `tool` message to a `--vision` server and expect HTTP `200`.
5. If you benchmark MoE offload: use real-text prompts, not `--bench-depth`, which repeats a short prompt and overstates cache hit rate and DFlash acceptance.
6. **Release maintainers:** whenever a new release changes default recommended models, context windows, tuning flags, or measured speeds, update the Quick Card Picker in `AGENTS.md`, `README.md`, `docs/HARDWARE-SETUP-GUIDE.md`, and the new `docs/AGENT-UPGRADE-vX.Y.Z.md` with the exact `xe-serve` version and receipt reference for every figure.

---

## 5. Control Switches for Debugging
- `--max-concurrent 1`: serves one request at a time (rules out batching when comparing outputs).
- `--no-prefix-cache`: disables prefix reuse.
- `XE_NO_ASYNC_PREFIX_CAPTURE=1`: synchronous prefix snapshot capture.
