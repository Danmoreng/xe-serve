# Router Mode (`xe-serve router` / `xe-serve serve --profiles`)

Design-C multi-process router mode for serving multiple model profiles behind one stable HTTP endpoint (Issue #525).

## Architecture (Why Process-Per-Model)

- **Clean per-profile config & environment isolation:** each canonical profile runs in its own `xe-serve serve` loopback child process with isolated `argv` and `env` overrides — zero cross-model state or environment leakage.
- **OS-level VRAM & Level-Zero fault isolation:** terminating a child process guarantees 100% VRAM + pinned-host reclamation and isolates unrecoverable GPU/DMA hangs (`ZE_RESULT_ERROR_DEVICE_LOST`) to a single worker slot.
- **No USM/driver paging:** every active worker runs with full native `zeMemAllocDevice` throughput on Intel Arc Battlemage.
- **Router-owned `previous_response_id` continuity:** lightweight turn history lives in the router process (`RouterResponsesStore`), surviving planned worker eviction and reload transparently.

## Quick Start

Create a `profiles.json` catalog:

```json
{
  "version": 1,
  "default_model": "qwen4-fast",
  "activation": "on_demand",
  "max_queue": 64,
  "load_timeout_s": 180,
  "idle_timeout_s": 0,
  "profiles": [
    {
      "id": "qwen4",
      "model": "/path/to/Qwen4-EXL3",
      "devices": [0],
      "args": ["--max-seq", "32768"],
      "preload": true
    },
    {
      "id": "qwen4-fast",
      "alias_of": "qwen4",
      "defaults": { "temperature": 0.2 }
    },
    {
      "id": "muse",
      "model": "/path/to/Muse-Glimmer",
      "devices": [0],
      "args": ["--max-seq", "16384"]
    },
    {
      "id": "embed",
      "model": "/path/to/Model-On-GPU1",
      "devices": [1]
    }
  ]
}
```

Launch the router:

```bash
xe-serve router --profiles profiles.json --host 127.0.0.1 --port 8000 --allow-control
# Equivalent alias:
xe-serve serve --profiles profiles.json --host 127.0.0.1 --port 8000 --allow-control
# Optional: cap router-owned /v1/responses continuation store memory (default 128 MiB; 0 disables storage):
xe-serve router --profiles profiles.json --response-history-mb 128
```

## Placement, Validation & Eviction Rules

- **Pre-eviction validation:** startup, `/v1/router/validate`, `/v1/router/reload`, and every worker load validate profile worker arguments (allowlisted `xe-serve serve` flags) and checkpoint directory existence (`config.json` / `params.json` or `--base-metadata`) **before** draining or evicting any healthy worker.
- **Single-GPU swap (`devices: [0]` vs `[0]`):** requesting `muse` drains active streams on `qwen4`, confirms worker process exit, and launches `muse`. Overlapping GPU transitions are serialized per device so competing model switches queue cleanly instead of deadlocking. If a caller cancels while draining, the healthy worker returns to `ready` without being evicted.
- **Dedicated multi-GPU concurrency (`devices: [0]` vs `[1]`):** profiles on disjoint device sets run concurrently without evicting each other.
- **Aliases (`alias_of`):** aliases share a single canonical worker load and merge per-alias request `defaults` only for fields omitted by the client.

## `/v1/responses` Continuity & Model Pinning

- **Opt-in history (`store: true`):** matching native `xe-serve serve`, `/v1/responses` history storage defaults to `store: false`. Pass `"store": true` to persist full structured turn items (`reasoning`, `function_call`, `custom_tool_call`, `message`, tool call `call_id` and argument key order) in the byte-capped LRU store (`--response-history-mb`).
- **Model pinning:** follow-ups using `previous_response_id` verify both the canonical profile ID and backing checkpoint path (preventing silent swaps if an alias is repointed via hot reload), returning `409 response_model_mismatch` on mismatch.
- **Explicit model handoff (`allow_model_switch`):** pass `"allow_model_switch": true` together with an explicit `"model"` on a `previous_response_id` request to intentionally replay structured history onto another profile. The router strips `allow_model_switch` before forwarding to the worker, binds the new response ID to the target profile, and leaves the prior response ID bound to its original model.

## Endpoints

| Route | Behavior |
|---|---|
| `GET /health`, `GET /v1/health` | Public non-blocking router liveness + per-profile phase summary (never triggers a load). |
| `GET /`, `GET /ui` | Public built-in single-file chat Web UI (never triggers a load). |
| `GET /metrics` | Prometheus text exposition of router counters, queue depth, worker phases, and stored response bytes (subject to `--api-key` if set). |
| `GET /v1/models`, `GET /v1/models/{id}` | Lists all configured profiles and aliases. |
| `GET /v1/capabilities[?model=<id>]` | Reports router capabilities or configured profile metadata. |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/tokenize`, `/tokenize`, `/v1/detokenize`, `/detokenize`, `/v1/frame_ingest` | Routes by `model` (resolving `previous_response_id` first on `/v1/responses`), with transparent HTTP/SSE/chunked streaming and client-disconnect propagation. |
| `POST /v1/sessions/{id}/branches` | Reserved (`501 Not Implemented`, authenticated when `--api-key` is set). |
| `GET /v1/router/status` | Opt-in (`--allow-control`, loopback-only): catalog revision, queue depth, stored response counts/bytes, active workers. |
| `POST /v1/router/validate` | Opt-in: validates candidate catalog JSON and profile configs without applying. |
| `POST /v1/router/reload` | Opt-in: atomically publishes a validated catalog; rejected updates leave the active catalog intact. |
| `POST /v1/router/activate`, `/v1/router/unload` | Opt-in: idempotent manual load/unload (`409` if busy or competing transition, `400` if profile validation fails). |
