# Agent & Operator Upgrade Guide: `xe-serve v0.7.0` -> `v0.7.1`

> Deterministic upgrade, Docker container deployment, and feature verification guide for operators and coding agents running `xe-serve v0.7.1`.

---

## 1. What Changed in `v0.7.1`

| Area | `v0.7.0` | `v0.7.1` |
|---|---|---|
| **Vision Attention (PR #33, `@Danmoreng`)** | Scalar OpenCL ViT attention | **Battlemage Xe2 XMX DPAS** (`11/11` `qwen4_vision` kernels `0 B` spill) |
| **Multimodal Long Context (PR #27, `@Danmoreng`)** | QSA sparse indexer used 1D positions | **Full 3D M-RoPE** in QSA sparse indexer (`>2,051`-token vision accuracy fixed) |
| **Vision Prefix Cache (PR #28, `@Danmoreng`)** | Token-ID matching only | **Image content-hash + span keyed** (same-dims different image misses cleanly) |
| **`Qwen3.8-Flash-Next (180B)` Vision** | Fail-closed (`--no-vision` required) | **Native `out_hidden_size=2560` vision works out of the box** (`64.3 tok/s` on `2x B70`) |
| **Thinking Budget (RFC #24)** | Effort tiers only (`--reasoning-effort`) | **`--thinking-token-budget <N>`** across CLI, `/v1/chat/completions`, `/v1/messages`, `/v1/responses` (`Serial == MTP == DFlash`, `ndiff=0`) |
| **Prefix Capture Latency (Issue #34)** | Synchronous `d2h` stall on prefill thread | **Async GPU D2D + cached BCS DMA** (`-44%` at 8K / `-56%` at 15K capture TTFT overhead, bit-exact) |
| **Official Container** | Build from source only | **`ghcr.io/sergiiob/xe-serve:v0.7.1` & `:latest`** (`~116 MB` compressed, Ubuntu 26.04 + Level Zero `26.05`) |

---

## 2. Upgrade Commands

### Option A: Native Linux Source Upgrade
```bash
cd xe-serve
git pull --ff-only origin main
./install.sh --install-bin
xe-serve --version   # xe-serve 0.7.1
```

Kernel pack SHA-256 (`xe-serve-kernels-v0.7.1.tar.gz`, `57` files across `19` modules, `0 B` spill on `bmg_g21` and `bmg_g31` + SPIR-V):
```text
e51ede8161cfae421ef97c84f6d2f834b104772812dc81d273a7fb94ce523a9e
```

### Option B: Official Docker Container (`ghcr.io/sergiiob/xe-serve`)
```bash
docker pull ghcr.io/sergiiob/xe-serve:latest

docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:latest \
  serve --model /models/Qwen4-35B-A3B-XeBit4.9 \
  --ngram-table /models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --host 0.0.0.0 --port 8000
```

---

## 3. Ready-to-Run `v0.7.1` Commands

### `Qwen3.8-Flash-Next (180B)` Multimodal Vision (`2x Arc Pro B70`)
```bash
xe-serve serve \
  --model ~/models/Qwen3.8-Flash-Next-XeBit3 \
  --pp auto --devices all --max-seq 131072 --port 8000
```

### Hard Thinking Token Cap (CLI & HTTP)
```bash
# CLI: cap reasoning to 128 tokens before forcing </think>
xe-serve --model ~/models/Qwen4-35B-A3B-XeBit4.9 --thinking-token-budget 128 --chat "Prove sqrt(2) is irrational."

# OpenAI /v1/chat/completions:
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Prove sqrt(2) is irrational."}],"thinking_token_budget":64}'

# Anthropic /v1/messages:
curl -s http://127.0.0.1:8000/v1/messages -H "Content-Type: application/json" \
  -d '{"model":"qwen4","max_tokens":256,"thinking":{"type":"enabled","budget_tokens":64},"messages":[{"role":"user","content":"Prove sqrt(2) is irrational."}]}'
```

---

## 4. Control Switches for Debugging
- `XE_NO_ASYNC_PREFIX_CAPTURE=1`: falls back to synchronous `d2h` prefix snapshot capture.
- `--no-vision`: disables vision encoder loading (saves `~0.85-1.0 GiB` VRAM for `256K` BF16 KV or tight VRAM caps).
- `--thinking-token-budget 0`: disables thinking output cleanly without modifying system prompts.
