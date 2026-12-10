# XeDraft trainer (`tools/xedraft/`)

XeDraft is a `B = 16` single-pass block drafter for `Qwen4-35B-A3B`, built for the Intel Xe2 (Battlemage) verify path of `xe-serve`. This directory holds the PyTorch model, an online self-distillation trainer, and the exporter to the `xe-serve` drafter format. Everything here is Apache-2.0 and written for this repository; no SpecForge or DSpine code is copied.

**Status.**

| Piece | State |
|---|---|
| Model, trainer, exporter | Done. CPU suite `tests/test_xedraft_trainer_cpu.py` (63 checks) passes on a synthetic target. |
| Run on a real Qwen4 target | Not run yet. The F6 pilot below is the first run. |
| Engine loader in `xe-serve` | Not written. The engine does not load XeDraft yet; `export_xedraft_xe2.py` fixes the on-disk contract the loader will implement. |
| Trained weights | None yet. |

## Files

| File | What it does |
|---|---|
| `xedraft_model.py` | `XeDraftConfig`, `XeDraftModel`, `TargetRefs` (frozen target `embed_tokens`, `lm_head`, vocab map), SVD init of the injection. |
| `train_xedraft.py` | Trainer: block sampling, KL + auxiliary loss, `--calibrate-temp`, `--pilot-eval` (F6), `--cpu-smoke`. |
| `export_xedraft_xe2.py` | Export to `model.safetensors` + `config.json` + `dflash_vocab_map.i32`; `--check` validates a directory. |

## Architecture (full Qwen4 geometry)

| Part | Shape | Parameters |
|---|---|---:|
| Context fusion `fc` + RMSNorm | 3 target taps `[3 x 2048 -> 2048]` | 12,584,960 |
| Slot embedding | known: frozen target `embed_tokens` row; hint: same row x gate `[2048]` + `hint_len` embedding `[8, 2048]`; mask: learned `[2048]` | 20,480 |
| 4 layers | `H = 2048`, `Hq = 16`, `Hkv = 2`, `head_dim = 128`, SwiGLU `I = 4096`, RoPE | 138,429,440 |
| DSpine injection | per layer `g_l * U_l(V_l h_in[l][i - 1])`, rank 256, SVD init from the compact head | 4,202,496 |
| Head | RMSNorm + frozen target `lm_head` rows picked by the 32K vocab map (read in place) + one "other" logit | 4,096 |
| Confidence | one temperature per block depth (16) | 16 |
| **Total** | | **155,241,488** |

Attention inside a block: every slot sees all known and hint slots (bidirectional) and the mask slots at or before itself (causal). Every slot sees the context positions `[a - 8192, a)` of its anchor `a`. Slot 0 is the anchor and is always known.

Per-slot inputs mirror the serving struct: `known_tok` (`-1` = none; the anchor and grammar-forced tokens), `hint_tok` (`-1` = none; the suffix matcher's proposal), `hint_len` (match length, `0..7`). A slot that is both known and hinted, a slot 0 that is not known, or a `hint_len` outside `0..7` fails closed.

## Loss

For an anchor at position `a`, slot `i` predicts the token at `a + i`. The target distribution is the target's next-token distribution at row `a + i - 1`, folded onto the compact vocab plus one "other" bucket that holds the mass of every id outside the map.

- Main: `sum_i 0.9^i * KL(p_target || q_i)` over slots `i >= 1` that are not known (leading-prefix-only known spans during training, matching serving).
- Auxiliary: `0.03 * sum_{l < L-1} sum_i 0.9^i * KL(p_target || head(h[l][i]))`, depth-decayed so intermediate layers stay aligned to the head's output space without starving the final layer.
- Calibration (`--calibrate-temp`): streams held-out batches (`O(1 batch)` memory) to fit the 16 per-depth temperatures with cross-entropy to the target argmax (for the future XeDraft engine loader and adaptive-K policy; no XeDraft loader is wired in `v0.14.0`).

## Requirements

Python 3.10+, `torch`, `numpy`, `safetensors`. A real run also needs `transformers` and a GPU that holds the target. The CPU smoke and tests need only the CPU wheel of `torch`.

## 1. CPU smoke (seconds, no GPU)

```bash
python3 tools/xedraft/train_xedraft.py --cpu-smoke
python3 tests/test_xedraft_trainer_cpu.py
```

The smoke runs one train step (forward, backward, optimizer), temperature calibration, a pilot evaluation, a checkpoint save and an export plus validation on a synthetic target. It prints a JSON report; `seconds` is the in-process time (under 5 s).

## 2. Data

The drafter learns to agree with the target's argmax, so train on text the target itself wrote.

1. Pick prompts: about 35% code (agentic edits, refactors, fresh code), 15% code review, 20% math and reasoning with thinking traces, 20% prose and chat, 10% JSON and tool calls.
2. Generate completions with `Qwen4-35B-A3B` in any serving engine: greedy for 80% of the samples, `temperature = 0.7` for 20%.
3. Write one JSON object per line: `{"ids": [prompt + completion token ids]}`. Keep 5% aside as `heldout.jsonl` (greedy samples only: the pilot's acceptance count assumes greedy text).
4. Build the 32K vocab map: `python3 tools/build_dflash_vocab_map.py ... --top-v 32768` (optionally with `--corpus` on the generated text).

Check the license of every prompt set before use. See "Licensing" below.

## 3. F6 pilot (go / no-go, about 3-5 H100-hours, estimate)

Volume: about 50 M tokens of target output. **Hardware note:** full BF16 `Qwen4-35B-A3B` is `113.65 GB` and does not fit on a single 80 GB GPU; real training requires either multi-GPU sharding (`2× 80 GB`), a quantized teacher, or an engine-as-teacher backend (recommended because it also eliminates the BF16-vs-XeBit4.9 top-1 agreement ceiling).

```bash
python3 tools/xedraft/train_xedraft.py --target hf --target-path <Qwen4-35B-A3B dir> \
    --vocab-map map32k.i32 --data pilot.jsonl --seq-len 4096 --blocks-per-seq 32 \
    --steps 12000 --lr 3e-4 --out runs/pilot
python3 tools/xedraft/train_xedraft.py --target hf --target-path <Qwen4-35B-A3B dir> \
    --vocab-map map32k.i32 --heldout heldout.jsonl --resume runs/pilot/xedraft.pt --calibrate-temp --out runs/pilot
python3 tools/xedraft/train_xedraft.py --target hf --target-path <Qwen4-35B-A3B dir> \
    --vocab-map map32k.i32 --heldout heldout.jsonl --resume runs/pilot/xedraft.pt --pilot-eval --out runs/pilot
python3 tools/xedraft/train_xedraft.py ... --pilot-eval --pilot-hints     # F9: the same with suffix hints
```

`--pilot-eval` writes `runs/pilot/pilot_eval.json`: `tau` (mean tokens per verify step, bonus token included), `p_by_depth` (acceptance at depth `i` given depth `i - 1`), `p_geometric` (the `p` with `1 + sum_{j=1..15} p^j = tau`, the number the projection tables use), and the confidence calibration error.

**Taps (F10 blocker before pilot).** The serving path taps `d_mixed_` — the HC-mixed attention input of target layer `L + 1` for `L` in `target_layer_ids` (default `[19, 27, 35]`). `Qwen4` layers have **no `input_layernorm`**, so the placeholder `--tap-module-template` fails closed at startup until pointed at the exact HC-mixed module and verified numerically (cosine + argmax parity) against real engine taps.

**Decision.** Run the DFlash-2 add-on on the same held-out prompts (live, `ndiff = 0`, tokens per step from the engine log). If XeDraft's prose `p` is less than 0.03 above DFlash-2's, stop and do not run the full job.

## 4. Full training (about 65-100 H100-hours, estimate)

Volume: 1.0-1.5 B tokens of target output, about 13 H100-hours of generation and about 25 H100-hours per epoch of training, 2 epochs (order-of-magnitude estimate from FLOP counts at 150 TFLOP/s effective; MoE forwards often run slower). An A100 80 GB takes about 2.5-3x longer; an A100 40 GB cannot hold the target plus training state.

```bash
python3 tools/xedraft/train_xedraft.py --target hf --target-path <Qwen4-35B-A3B dir> \
    --vocab-map map32k.i32 --data train.jsonl --seq-len 4096 --blocks-per-seq 32 \
    --steps <tokens / 4096> --lr 3e-4 --warmup 1000 --save-every 2000 --out runs/full
```

Then `--calibrate-temp` and `--pilot-eval` as in the pilot. Taps must be computed online: caching them offline would take about 12 KB per token (14.7 TB at 1.2 B tokens).

## 5. Export

```bash
python3 tools/xedraft/export_xedraft_xe2.py runs/full/xedraft.pt out/XeDraft-Qwen4-35B-A3B
python3 tools/xedraft/export_xedraft_xe2.py --check out/XeDraft-Qwen4-35B-A3B
```

| File | Contents |
|---|---|
| `model.safetensors` | BF16 weights, `confidence.temperature` in F32. No target tensor: no `embed_tokens`, no `lm_head`. |
| `config.json` | Model fields plus `xedraft_config` (below). |
| `dflash_vocab_map.i32` | The compact map the drafter was trained with, raw little-endian int32. |

`xedraft_config` has exactly these keys; a missing or unknown key, a wrong type, or a value other than the supported one fails closed:

| Key | Value |
|---|---|
| `format_version` | `1` |
| `block_size` | `16` (2..16 accepted) |
| `injection_rank`, `injection_transfer` | `256`, `"low_rank"` |
| `compact_vocab_size`, `target_vocab_size` | `32768`, `248320` |
| `num_target_layers`, `target_layer_ids` | `40`, three ids with `L + 1 < 40` |
| `hint_max_len` | `8` |
| `in_place_lm_head`, `other_bucket` | `true`, `true` |
| `context_window` | `8192` |
| `confidence_temperature` | `"per_depth"` |
| `vocab_map_file`, `vocab_map_sha256` | `"dflash_vocab_map.i32"`, its SHA-256 |

## Licensing

- This code: Apache-2.0, like the rest of `xe-serve`.
- Target: `Qwen/Qwen4-35B-A3B` declares Apache-2.0 on its model card and ships the Apache-2.0 `LICENSE`. Apache-2.0 sets no restriction on training a model on the target's outputs.
- Weights: an exported XeDraft contains no target tensor. The injection is initialized from the target head's singular vectors and the drafter is trained on target outputs, so treat the weights as a derivative of the target: release them under Apache-2.0 with a `NOTICE` that names the base model.
- Prompt datasets: their terms can carry over to the weights. Use prompt sets whose licenses allow redistribution of derived models, and list them in the model card.

## Not covered yet

- DFlash-2 in the same PyTorch harness for the F6 comparison (use the live engine numbers instead).
- Tree drafting (F7) and the `(M, U)` verify cost bins.
- The `xe-serve` loader, the m16 block attention and the hint/known-slot inputs on the engine side.
