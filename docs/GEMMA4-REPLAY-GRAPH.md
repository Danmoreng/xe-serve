# Gemma-4 Replay-Graph Decode Coverage

Status: assessment for the v0.13.0 roadmap. CPU-only shape hygiene is implemented and tested; GPU parity for this branch is **not measured** because a Gemma-4-26B-A4B checkpoint was not available in the test environment. No speedup is claimed here.

## What is already covered

Gemma-4 decode is not an immediate-mode-only path. The engine already records and replays Level-Zero command lists for the decode shapes that matter:

| Path | Replay coverage | Key / invalidation |
|---|---|---|
| Serial decode, `M = 1` | Six pre-recorded graphs, one per split-KV bucket | `(bucket)`; re-recorded when DFlash target taps are enabled |
| Speculative verify, `M = 2..8` | Recorded lazily, then replayed | `(M, bucket, m_invariant)`; destroyed and re-recorded when taps change |
| Model body | Embedding, all decoder layers, final norm, `lm_head`, argmax, token output copy | Dynamic token IDs and positions enter through fixed pinned staging buffers |
| `--no-graph` | Immediate command-list control path | Same kernels and buffer layout, useful as a same-binary control |

The replayed list includes fixed-device-pinned H2D copies for token IDs and positions and a D2H copy for output token IDs. Scalar split counts are frozen into each recording, so the bucket is part of the graph key. Positions must be contiguous and are bounds-checked before either path.

Replay is deliberately bypassed or disabled when the step is not shape-stable:

- prefill-sized batches (`M > 8`), chunks without `lm_head`, and forced W4A8 prefill use the immediate path;
- `--no-graph` disables replay for the control run;
- the non-resident MoE expert cache depends on host routing and copy decisions, so it cannot run inside a recording; when every expert is resident, the normal graph path remains eligible;
- DFlash tap copies are part of the recorded model body, so enabling taps invalidates existing recordings before new ones are made.

## Launch-count estimate for Gemma-4-26B-A4B

For the 30-layer MoE model with resident experts and no per-layer embeddings, a decode-sized layer has 13 fixed non-linear launches plus four dense linear launches on the `M = 1` / `m_invariant` path. Split-KV stage 2 adds one launch per layer outside bucket 0. Counting embedding, final norm, `lm_head`, and argmax gives:

| Decode shape | Bucket 0 (`pos <= 127`) | Buckets 1..5 |
|---|---:|---:|
| `M = 1` or `m_invariant` verify | 514 kernel launches | 544 kernel launches |
| Batched `M = 2..8`, `m_invariant = false` | 635 kernel launches | 665 kernel launches |

The batched count is higher because each of the four dense projections uses an activation quantization kernel plus a DPAS kernel, and the XMX `lm_head` uses a two-stage argmax. These counts are static source counts; they exclude copies and DFlash tap copies.

If those launches were submitted individually, even a rough 1..4 microseconds of host work per launch would amount to about 0.5..2.2 ms per `M = 1` step. That is only an arithmetic upper bound, not a measurement. The important point for this roadmap item is that the eligible Gemma decode and verify steps already place those launches inside replayed command lists. The remaining serial greedy step has zero uncovered model-body kernel launches. GPU top-K sampling adds two small readback kernels after the replayed step; at the published `98.1 tok/s` serial rate (about 10.2 ms per token), hiding only those two launches is expected to be below ordinary run-to-run noise. Expanding graph coverage further is therefore not justified before host-profile evidence shows a steady-state miss.

## Correctness contract

Replay must not change results. The required control is same-binary, same-model, same-prompt greedy output with and without `--no-graph`, compared as token IDs (`ndiff = 0`). This validates command-list capture only; it does not validate the separate `XE_G4DF_BATCH_VERIFY=1` fast path, which is explicitly outside the bit-exact speculative guarantee.

The graph-key rules are:

- the split-KV launch shape is derived from the maximum position in the contiguous batch and is part of the key through `bucket`;
- `M` and `m_invariant` are part of every verify key because they change kernels, grids, and scalar arguments;
- dynamic token IDs and positions must stay in fixed pinned staging memory; output token IDs must be copied back before the host reads them;
- any immediate-list work must be ordered before replay, and any feature that appends copies to the model body (DFlash taps) must invalidate old recordings;
- dynamic expert-cache routing remains outside replay rather than being approximated.

`XE_SERVE_HOST_PROFILE=1` is the production-like host-phase check. It leaves replay enabled. A nonzero `record` count in a steady decode window means a new shape was recorded; repeated nonzero counts for the same shape indicate a key or invalidation bug.

## GPU parity procedure (not run here)

Use one binary and one checkpoint, device 0, greedy decoding, and identical prompts. Run the serial pair and then the speculative pair:

```bash
MODEL=/path/to/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ
PROMPT='Write a Python function that checks balanced brackets.'
COMMON=(--model "$MODEL" --device 0 --max-seq 32768 --max-tokens 128 \
        --greedy --stop-on-eos --print-tokens --prompt "$PROMPT")

XE_SERVE_HOST_PROFILE=1 ./build/xe-serve "${COMMON[@]}" \
  > /tmp/g4-graph.out 2>/tmp/g4-graph.err
./build/xe-serve "${COMMON[@]}" --no-graph \
  > /tmp/g4-nograph.out 2>/tmp/g4-nograph.err

XE_SERVE_HOST_PROFILE=1 ./build/xe-serve "${COMMON[@]}" --suffix-draft 4 \
  > /tmp/g4-spec-graph.out 2>/tmp/g4-spec-graph.err
./build/xe-serve "${COMMON[@]}" --suffix-draft 4 --no-graph \
  > /tmp/g4-spec-nograph.out 2>/tmp/g4-spec-nograph.err

python3 - <<'PY'
import pathlib, re, sys

def tokens(path):
    m = re.search(r'^\[tokens\](.*)$', pathlib.Path(path).read_text(), re.M)
    if not m:
        raise SystemExit(f'missing [tokens] line in {path}')
    return [int(x) for x in m.group(1).split()]

ok = True
for left, right in [
    ('/tmp/g4-graph.out', '/tmp/g4-nograph.out'),
    ('/tmp/g4-spec-graph.out', '/tmp/g4-spec-nograph.out'),
]:
    a, b = tokens(left), tokens(right)
    n = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
    print(f'{left} vs {right}: ndiff={n}/{max(len(a), len(b))}')
    ok &= n == 0 and len(a) >= 32
sys.exit(0 if ok else 1)
PY
```

A performance claim additionally needs repeated interleaved graph/control runs with the same binary, warm cache, fixed clocks as far as the platform allows, and host-profile output. Do not compare a timestamp-profiling run with production replay: GPU timestamp profiling disables replay.

## Decision

Keep the existing replay coverage. The useful v0.13.0 work is validation and hygiene, not another decode graph layer: one shared split-shape table for immediate and recorded paths, host-phase reports for Gemma serial/speculative sessions, and the GPU parity procedure above. Further expansion into GPU top-K readback should wait for measured evidence that its two post-step kernels are visible outside noise.
