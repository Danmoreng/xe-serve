# Agent & Operator Upgrade Guide: `xe-serve v0.7.1` -> `v0.8.0`

> Upgrade, Docker deployment, and verification guide for operators and coding agents running `xe-serve v0.8.0`.

`v0.8.0` is a stability, community-fix and concurrency release. DeepSeek-V4.1-Flash is not part of it; it has its own later milestone.

---

## 1. What Changed in `v0.8.0`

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
- **NVMe PLE prefill gathers** are deduplicated, read in file-offset order, and rows sharing a 4 KiB page share one read. Output is unchanged (CPU-tested). The speed effect on a real drive has not been measured.
- **Startup `--moe-host-gb` hint:** if your cap is below the routed-expert size but RAM could hold the full mirror, startup prints the value that removes all NVMe expert reads.

### Kernels: no ABI change

No OpenCL kernel source changed since `v0.7.1` (`19/19` modules, `0 B` spill on `bmg_g21` and `bmg_g31`, `57` files).

- **From `v0.7.1`:** your existing kernel pack stays compatible.
- **From `v0.6.0` or earlier:** you must rebuild or refresh kernels with `./install.sh` or `bash kernels/build_all.sh`. See [`AGENT-UPGRADE-v0.7.0.md`](AGENT-UPGRADE-v0.7.0.md).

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

### Arc B580 (`12 GB`)
Launch commands and native speeds: [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md), Section B.

---

## 4. Verification Checklist

1. `xe-serve --version` prints `xe-serve 0.8.0`.
2. `python3 tests/audit_static.py` passes all static gates.
3. `python3 tests/release_smoke_matrix.py --model <dir> [--dflash <dir>]` passes on your GPU.
4. If your agent returns images from tools: send one `image_url` part inside a `tool` message to a `--vision` server and expect HTTP `200`.
5. If you benchmark MoE offload: use real-text prompts, not `--bench-depth`, which repeats a short prompt and overstates cache hit rate and DFlash acceptance.

---

## 5. Control Switches for Debugging
- `--max-concurrent 1`: serves one request at a time (rules out batching when comparing outputs).
- `--no-prefix-cache`: disables prefix reuse.
- `XE_NO_ASYNC_PREFIX_CAPTURE=1`: synchronous prefix snapshot capture.
