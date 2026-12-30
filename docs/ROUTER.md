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
```

## Placement & Eviction Rules

- **Single-GPU swap (`devices: [0]` vs `[0]`):** requesting `muse` drains active streams on `qwen4`, confirms worker process exit, and launches `muse`. Active streams are never killed mid-flight.
- **Dedicated multi-GPU concurrency (`devices: [0]` vs `[1]`):** profiles on disjoint device sets run concurrently without evicting each other.
- **Aliases (`alias_of`):** aliases share a single canonical worker load and merge per-alias request `defaults` only for fields omitted by the client.

## Endpoints

| Route | Behavior |
|---|---|
| `GET /health`, `GET /v1/health` | Non-blocking router liveness + per-profile phase summary (never triggers a load). |
| `GET /v1/models` | Lists all configured profiles and aliases. |
| `GET /v1/capabilities[?model=<id>]` | Reports router capabilities or configured profile metadata. |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/messages` | Routes by `model` (resolving `previous_response_id` first on `/v1/responses`), with transparent HTTP/SSE streaming and client-disconnect propagation. |
| `POST /v1/sessions/{id}/branches` | Reserved (`501 Not Implemented`). |
| `GET /v1/router/status` | Opt-in (`--allow-control`, loopback-only): catalog revision, queue depth, active workers. |
| `POST /v1/router/validate` | Opt-in: validates candidate catalog JSON without applying. |
| `POST /v1/router/reload` | Opt-in: atomically publishes a validated catalog; rejected updates leave the active catalog intact. |
| `POST /v1/router/activate`, `/v1/router/unload` | Opt-in: idempotent manual load/unload (`409` if busy or competing transition). |
