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

## Inspect a specific worker

Ordinary `GET /health`, `/metrics`, `/v1/models` and `/v1/capabilities`
describe the router or its catalog, even when no worker is ready.
`GET /v1/capabilities?model=<id>` still returns configured profile metadata.
For live worker data, supply one URL-encoded profile ID or alias. These
routes require the router inference key when one is configured, including
the worker health route.

| Request | Worker endpoint |
| --- | --- |
| `GET /v1/worker/health?model=<id>` | `/health` |
| `GET /v1/worker/metrics?model=<id>` | `/metrics` |
| `GET /v1/worker/models?model=<id>` | `/v1/models` |
| `GET /v1/worker/capabilities?model=<id>` | `/v1/capabilities` |

A probe pins the selected worker for the request. It cannot load or evict
a model and does not reset the idle timeout. No default is assumed. The
router returns 400 for missing, empty or repeated selectors, malformed
percent escapes or extra parameters, 404 for an unknown profile and 409
when the selected worker is unavailable. The worker's own HTTP status and
response body pass through. Worker capabilities describe its internal
authentication and routes. Use the router API for public endpoints and
access requirements.

## MiniCPM-o 5.5 realtime conversations

Build with `-DXE_SERVE_REALTIME=ON` on Linux. Follow the
[direct worker setup](models/minicpmo/minicpmo55.md) to prepare the voice
and optional caption assets. This example keeps one canonical worker
resident. The alias shares its device, admission limit and session state.
Each accepted WebSocket starts a fresh conversation.

```json
{
  "version": 1,
  "default_model": "live",
  "profiles": [
    {
      "id": "minicpm-o5-5-realtime",
      "model": "/models/minicpm-o-5_5-gptq",
      "devices": [0],
      "preload": true,
      "args": [
        "--minicpm-realtime", "--base-metadata", "/models/minicpm-o-5_5",
        "--minicpm-voice", "/models/voice.safetensors",
        "--minicpm-asr", "/models/transcribe-nano", "--minicpm-vad", "/models/vad.safetensors",
        "--max-seq", "32768", "--prefill-chunk", "192"
      ]
    },
    { "id": "live", "alias_of": "minicpm-o5-5-realtime" }
  ]
}
```

```sh
xe-serve router --profiles live.json --kernels kernels --host 127.0.0.1 --port 8000
curl -fsS 'http://127.0.0.1:8000/v1/realtime/status?model=live'
node tests/check_minicpmo55_realtime.mjs \
    'ws://127.0.0.1:8000/v1/realtime?model=live&mode=omni&ref_audio_lang=en' \
    question.s16le frame.jpg answer.f32
```

Use the `map.realtime` subprotocol. The router resolves the `model` query
or catalog default once and forwards only the validated mode and voice
language. Per-alias text-generation defaults apply only to ordinary HTTP
requests. The canonical model ID is returned by the worker. Use
`session.init` to choose realtime options. The ordinary router API key
applies to both routes. Use a same-origin gateway that supplies it if
needed, as browser WebSockets cannot set arbitrary request headers. Set
`--cors-origin` on the router to the exact trusted browser origin for an
HTTPS gateway. A wildcard does not grant WebSocket access.

Only a ready profile with explicit `--minicpm-realtime` can accept these
requests. Both routes return 404 for an unknown or non-realtime profile
and 409 for a cold, draining or stale worker. They never evict a model or
implicitly start one. Use `preload` or activate a cold profile via the
controller. Status checks leave the idle timestamp unchanged. The parent
checks the configured model type, single-device assignment and presence
of the speech assets before placement. The child validates actual tensors
and module compatibility at load.

A live call counts as an active request until disconnect. Unload returns
409, and replacement or eviction waits for the call to drain. The router
allows room for the worker to return `worker_busy` and WebSocket close
1013 to a second caller. Further concurrent upgrades receive HTTP 503.
The router relays frames in both directions with 32 KiB buffers, a 5 s
worker upgrade deadline, a 10 s write-stall limit and 45 s idle cutoff.
Abandoning an upgrade cancels the worker handshake. After a half-close
or failed write, the reverse direction can drain for up to 3 s so a
terminal frame already in transit can still reach its destination.
The worker still owns the stricter application timeouts and all media
processing. There is no migration or replay of a live conversation after
disconnect. Reconnect and initialize a new session.

## Managing worker lifetimes

Use the same loopback controller for every model family. With
`--allow-control`, `POST /v1/router/activate` with `{"model":"chat"}`
starts the worker. `POST /v1/router/unload` with the same body stops it.
Activating an already ready worker or unloading a stopped one is idempotent.
A later activation starts a new process and reloads the weights.

`GET /v1/router/status` reports each worker's `generation` and `uptime_s`
(seconds since becoming ready, zero outside the ready phase). A controller
can bind an unload to the generation it observed.

```json
{"model":"chat","if_generation":7}
```

Only unload accepts `if_generation`. Use a positive integer from the current
router instance. Read status again after a router restart. A mismatch returns
409 and leaves the replacement worker untouched. A matching generation does
not override busy or competing-transition checks. Omit the field for the
existing unconditional, idle-only unload behavior. Both actions reject
unknown or duplicate fields with HTTP 400 so a misspelled precondition
cannot stop a worker.

## Placement, Validation & Eviction Rules

- **Pre-eviction validation:** startup, `/v1/router/validate`, `/v1/router/reload`, and every worker load validate profile worker arguments (allowlisted `xe-serve serve` flags) and checkpoint directory existence (`config.json` / `params.json` or `--base-metadata`) **before** draining or evicting any healthy worker.
- **Single-GPU swap (`devices: [0]` vs `[0]`):** requesting `muse` drains active streams on `qwen4`, confirms worker process exit, and launches `muse`. Overlapping GPU transitions are serialized per device so competing model switches queue cleanly instead of deadlocking. If a caller cancels while draining, the healthy worker returns to `ready` without being evicted.
- **Dedicated multi-GPU concurrency (`devices: [0]` vs `[1]`):** profiles on disjoint device sets run concurrently without evicting each other.
- **Aliases (`alias_of`):** aliases share a single canonical worker load and merge per-alias request `defaults` only for fields omitted by the client.

## `/v1/responses` Continuity & Model Pinning

- **Opt-in history (`store: true`):** matching native `xe-serve serve`, `/v1/responses` history storage defaults to `store: false`. Pass `"store": true` to persist full structured turn items (`reasoning`, `function_call`, `custom_tool_call`, `message`, tool call `call_id` and argument key order) in the byte-capped LRU store (`--response-history-mb`).
- **Model pinning:** follow-ups using `previous_response_id` verify both the canonical profile ID and backing checkpoint path (preventing silent swaps if an alias is repointed via hot reload), returning `409 response_model_mismatch` on mismatch.
- **Explicit model handoff (`allow_model_switch`):** pass `"allow_model_switch": true` together with an explicit `"model"` on a `previous_response_id` request to intentionally replay structured history onto another profile. The router strips `allow_model_switch` before forwarding to the worker, binds the new response ID to the target profile, and leaves the prior response ID bound to its original model.

## Router credentials

Both `xe-serve router` and `xe-serve serve --profiles` use the following
precedence, from left to right.

| Purpose | CLI | Environment | Fallback |
| --- | --- | --- | --- |
| Inference and protected metadata | `--api-key` | `XE_API_KEY` | `XE_SERVE_API_KEY`, then no authentication |
| Local controller | `--control-api-key` | `XE_ROUTER_CONTROL_API_KEY` | The resolved inference key, if any |

**Upgrade note.** A router now honors existing `XE_API_KEY` and
`XE_SERVE_API_KEY` settings just like standalone `serve`. Check your
launch environment before upgrading. An empty selected key or one
containing whitespace or control characters stops startup. A higher
priority setting masks lower ones, including invalid values.

Use independent keys for clients and management. Setting a key alone
does not enable the controller. It requires `--allow-control` and a
loopback client. Health checks stay public. Workers receive their own
internal tokens. The router filters all three variables out of the
inherited environment and profile overrides.

### Docker and service managers

The launcher loads the environment file. xe-serve never searches the
working directory for `.env`. Keep the file private and outside version
control. Use two different random values in place of the placeholders.
Recreate the container or restart the service after rotating keys.

```dotenv
XE_API_KEY=<inference-token>
XE_ROUTER_CONTROL_API_KEY=<controller-token>
```

Run `docker build -t xe-serve:router-local .` from this checkout.
In a separate directory, save the settings as `router.env` (mode `0600`)
alongside `profiles.json` and `models/`. Use paths under `/models` in the
catalog. Make the catalog and weights readable by the image's `xe` user.
Choose the render node for your GPU.

```bash
export RENDER_GID="$(stat -c %g /dev/dri/renderD128)"
docker run --rm --env-file ./router.env --device /dev/dri --group-add "$RENDER_GID" \
  -p 127.0.0.1:8000:8000 -v "$PWD/profiles.json:/profiles.json:ro" \
  -v "$PWD/models:/models:ro" xe-serve:router-local \
  router --profiles /profiles.json --host 0.0.0.0 --port 8000 --allow-control
```

For Compose, use the same exported `RENDER_GID` and this `compose.yaml`.
The project's default `.env` supplies interpolation values. Use `env_file`
to pass settings to the container.

```yaml
services:
  router:
    image: xe-serve:router-local
    env_file: ./router.env
    devices: ["/dev/dri:/dev/dri"]
    group_add: ["${RENDER_GID:?Set RENDER_GID to the render node group ID}"]
    ports: ["127.0.0.1:8000:8000"]
    volumes: ["./profiles.json:/profiles.json:ro", "./models:/models:ro"]
    command: ["router", "--profiles", "/profiles.json", "--host", "0.0.0.0", "--port", "8000", "--allow-control"]
```

With Docker bridge networking, send controller requests from inside the
container to `127.0.0.1:8000`. Publishing a port does not grant loopback
access. Omit `--allow-control` if you only need inference. With systemd,
set `EnvironmentFile=/etc/xe-serve/router.env` under `[Service]`.

## Endpoints

| Route | Behavior |
|---|---|
| `GET /health`, `GET /v1/health` | Public non-blocking router liveness + per-profile phase summary (never triggers a load). |
| `GET /`, `GET /ui` | Public built-in single-file chat Web UI (never triggers a load). |
| `GET /metrics` | Prometheus text exposition of router counters, queue depth, worker phases, and stored response bytes (uses the resolved inference key). |
| `GET /v1/models`, `GET /v1/models/{id}` | Lists all configured profiles and aliases. |
| `GET /v1/capabilities[?model=<id>]` | Reports router capabilities or configured profile metadata. |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/tokenize`, `/tokenize`, `/v1/detokenize`, `/detokenize`, `/v1/frame_ingest` | Routes by `model` (resolving `previous_response_id` first on `/v1/responses`), with transparent HTTP/SSE/chunked streaming and client-disconnect propagation. |
| `GET /v1/realtime/status[?model=<id>]`, `WS /v1/realtime[?model=<id>]` | Optional Linux build. Routes to an already active MiniCPM realtime worker. |
| `POST /v1/sessions/{id}/branches` | Reserved (`501 Not Implemented`, uses the resolved inference key). |
| `GET /v1/router/status` | Opt-in (`--allow-control`, loopback-only): catalog revision, queue depth, stored response counts/bytes, active workers. |
| `POST /v1/router/validate` | Opt-in: validates candidate catalog JSON and profile configs without applying. |
| `POST /v1/router/reload` | Opt-in: atomically publishes a validated catalog; rejected updates leave the active catalog intact. |
| `POST /v1/router/activate`, `/v1/router/unload` | Opt-in: idempotent manual load/unload (`409` if busy or competing transition, `400` if profile validation fails). |
