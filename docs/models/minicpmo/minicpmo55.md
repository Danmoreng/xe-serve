# OpenBMB MiniCPM-o-5.5 (`minicpmo`) focused playbook

> **Jump:** §1 Architecture invariants · §2 Checkpoint & W4 manifest contract · §3 Current status & components · §4 Kernels & verified B70 receipts

## 1. Architecture invariants

- **Backbone (`llm.model.*` / `qwen3_5_moe_text`, `40L`):** `30` Gated DeltaNet (`linear_attention`, `conv_kernel=4`, `num_k_heads=16`, `num_v_heads=32`, `key_head_dim=128`, `value_head_dim=128`) + `10` Full GQA (`full_attention`, `Hq=16`, `Hkv=2`, `D=256`, `partial_rotary_factor=0.25`, `rope_theta=10000000`, `mrope_section=[11, 11, 10]`, `mrope_interleaved=true`, `mrope_mode="canvas"`), `256` routed experts (`top-8`, `moe_intermediate_size=512`, `norm_topk_prob=true`) + 1 sigmoid-gated shared expert (`512`), `hidden_size=2048`, `vocab_size=248168`, `max_position_embeddings=262144`.
- **Exact `1+w` RMSNorm & QK-norm:** all backbone RMSNorm weights (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, final `norm`) use `qwen3_rmsnorm_1pw_bf16` / `qwen3_add_rmsnorm_1pw_bf16` (`(1 + w) * x / rms(x)`), while GDN output norm (`linear_attn.norm`) uses standard `w` via `qwen3_gdn_norm_gate_bf16`.
- **Canvas 3D M-RoPE (`src/minicpmo55_canvas.hpp`):** each token carries `(T, H, W)` coordinates; text and audio rows advance scalar positions `(p, p, p)`, while unsliced image groups `<image> + grid_h×grid_w + </image>` place `<image>` at `(p, p-1, p-1)`, visual rows at `(p, p+r, p+c)`, and `</image>` at `(p, p+grid_h, p+grid_w)` before advancing the canvas cursor by `max(grid_h, grid_w) + 1`.
- **Media injection:** media row embeddings are scattered into the LLM input embeddings before layer 0 (`mcpo_scatter_media_rows_bf16`). The layer-6 merger (`vit_merger`, `insert_layer_id = 6`) lives inside the SigLIP2 vision encoder, not the LLM backbone.
- **Tool calling:** chat completions support native Qwen-XML tool calling (`supports_tool_calling("minicpmo") == true`, matching upstream `chat_template.jinja`), while the duplex FC controller (`src/minicpmo55_fc.hpp`) implements the separate `minicpm4_xml` attribute syntax (`<function name="..."><param name="...">...</param></function>`).
- **Fail-closed unsupported features:** `--tp`/`--pp`/`--ep`, `--kv-quant`, `--dflash`/`--mtp`, and `--max-concurrent > 1` fail closed at load.

## 2. Checkpoint & W4 manifest contract

- **Dual checkpoint formats (`src/minicpmo55_manifest.hpp`):**
  - `BF16` (`openbmb/MiniCPM-o-5_5`): dense & MoE weights stored in BF16.
  - `compressed-tensors` `pack-quantized` symmetric INT4 `group_size=128` (`openbmb/MiniCPM-o-5_5-GPTQ`, `22.44 GiB` total, `30,720` INT4 g128 expert projections + `1,647` BF16 tensors): `int32` packed `[N, K/8]` (8 unsigned 4-bit nibbles, zero-point `8`, signed `q - 8`) + BF16 per-128-group `weight_scale [N, K/128]` + `I64` logical `weight_shape [2]`. Every entry in `quantization_config.config_groups` is validated fail-closed.
- **Canonical remapping & obsolete tensor hygiene:** validates the full tensor inventory for every present modality (backbone + all 27L vision/merger/resampler + all 24L Whisper/projection + all 20L Talker/projectors), remaps the 20 known GPTQ alias names (`vit_merger.*` → `vpm.vit_merger.*`, `resampler.mlp.0.mlp.{0,2}.*` → `resampler.mlp.0.linear_{1,2}.*`), and explicitly discards the 6 obsolete W4 tensors (`vit_merger.layer_norm2.{weight,bias}`, `vit_merger.mlp.fc1.{weight,bias}`, `vit_merger.mlp.fc2.{weight,bias}`).
- **Base metadata sidecar (`--base-metadata <dir>`):** GPTQ checkpoints may omit `duplex_slot_protocol`, `tokenizer.json` 5.5 added tokens, or `assets/token2wav_causal_vocoder/*`; pass `--base-metadata` pointing to the base `MiniCPM-o-5_5` metadata directory (or auto-discovered sibling). If `tokenizer.json` is absent, `xe-serve inspect` explicitly reports the tokenizer check as incomplete.
- **Inspect:** `xe-serve inspect <model-dir> [--json]` and `tools/xe_check_hf_quant.py <model-dir>` report full layer/MoE/modality counts, tokenizer check status, vocoder asset presence, manifest validity, and VRAM fit across `B50 / B60 / B70 / 2× B70`.

## 3. Current status & components

- **Available via CLI & HTTP (`xe-serve`, `xe-serve serve`):**
  - 40L W4 INT4 g128 / BF16 text + SigLIP2 unsliced-image chat, streaming & non-streaming `/v1/chat/completions`, Qwen-XML tool calling, logprobs, single-recorded history penalties, `repetition_guard` / `max_generation_seconds`, inter-chunk prefill cancellation, and image-aware prefix cache with pre-transfer snapshot byte budget checking (`MiniCPMO55PrefixCache`).
  - **Vision (`src/minicpmo55_vision.{hpp,cpp}`):** SigLIP2-So400m (`27L`, `D=1152`, `16` heads, `D_h=72`, patch `14×14`, PIL-exact bicubic resize + OpenBMB integer-height grid sizing, nearest-bucket 2D position lookup on `70×70`, `vit_merger` after layer 6 with `2×2` window self-attention `mcpo_vit_window2x2_attn_bf16` + `2×2` spatial concat & mean residual `mcpo_vit_concat_2x2_bf16`, `post_layernorm` + Resampler MLP `[4608→4608→2048]`). Live scratch growth is tracked dynamically by `MiniCPMO55Engine::vram_bytes()`.
- **Components present in `src/` (opt-in load / CPU-verified, not yet wired to a live HTTP/WS loop):**
  - **Audio (`src/minicpmo55_audio.{hpp,cpp}`, opt-in `XE_MCPO_AUDIO=1`):** Whisper-medium (`24L`, `D=1024`, `16` heads, `D_h=64`), 2× Conv1d front-end, `MiniCPMO55RollingMel` (`16 kHz`, 16×25 FFT `n_fft=400`, `hop=160`, `80` mel bins), pre-trim capacity reset at `>= 1500` (block 30 only), post-Conv2 trimming to 50 valid CNN frames, floor `AvgPool1d(5, 5)` → 10 LLM rows/s, and MLP projector to `2048`.
  - **Talker (`src/minicpmo55_talker.{hpp,cpp}`, opt-in `XE_MCPO_TALKER=1`):** `20L` Llama-style GQA (`Hq=12, Hkv=12, D=64`, `H=768`, `I=3072`), `emb_text[248144]` + ReLU projector + `normalize_projected_hidden_type` (`l2_norm` default or `layer_norm`), separate plain `emb_text` rows for `text_eos` / `audio_bos`, 26-draw chunk loop keeping the discarded 26th draw out of Talker KV (`KV delta = L + emitted_codes`), and `min_new_tokens` EOS masking.
  - **Duplex controllers & flush policy (`src/minicpmo55_duplex.hpp`, `src/minicpmo55_fc.hpp`):** `MiniCPMO55NoFcController`, `MiniCPMO55FcController` (`minicpm4_xml` attribute parser with schema casting, `AfterPad` / `EosOwed` FSM states, duplicate terminal callback guard, exact 512-row event budget accounting), and `MiniCPMO55Token2WavFlushPolicy` (No-FC early first flush at 3 silence + 7 codes with mel-floor carryover and one-shot tail drain; separate FC policy).
  - **Speech synthesis** in `MiniCPMO55Voice` consumes the above flush batches. See §5.
- **Still to wire up (tracked under open issue `#561`):**
  - Live full-duplex `/v1/realtime` WebSocket session loop driving microphone PCM, camera frames, listen/speak decisions, Talker chunks, and interruptions.
  - MiniCPM-specific `xe-frame://` camera ingest resolver and multi-tile still-image slicing (`max_slice_nums > 1`).

## 4. Kernels & verified B70 receipts

- **Kernels (`kernels/minicpmo55_ops.cl`):** `minicpmo55_ops` (`256`-GRF, `34/34` checked kernels) + `minicpmo55_ops_decode128` (`128`-GRF, `14/14` checked kernels) — `0 B` spill on both `bmg_g21` and `bmg_g31`, zero `OpCapability Float64`. W4 INT4 g128 MoE kernels: `mcpo_int4_g128_moe_gu_swiglu_idx` / `mcpo_int4_g128_moe_down_idx` (decode) and `mcpo_xmx32x64_int4_g128_gu_swiglu_wl` / `mcpo_xmx32x64_int4_g128_down_wl` (worklist XMX prefill).
- **Verified `1× Arc Pro B70` (`0xe223`, `bmg_g31`) live receipts (`MiniCPM-o-5_5-GPTQ` + `--base-metadata`, `max_seq=8192`, 0-spill gated):**
  - Sampled text (`T=0.7, top_p=0.95`, `--no-vision`): **`87.85 tok/s`** decode, `20.60 GiB` VRAM.
  - 3,044-token needle-in-haystack prefill & split-prefill parity (`--prefill-chunk 2048` vs `--prefill-chunk 256`, greedy): **`4,922.0 tok/s`** prefill (`20.62 GiB` VRAM) / **`87.29–87.47 tok/s`** decode, **`ndiff = 0`** across all 128 generated tokens.
  - End-to-end SigLIP2 + Canvas 3D M-RoPE vision (`448×448` PNG, `21.40 GiB` VRAM): accurately identified shapes, colors, and spatial layout (`kv_pos=242, canvas_pos=185`).
- **Tests:** `tests/test_minicpmo55_cpu.cpp` (registered in `tests/cpu_suites.py`) covers config parsing (including multi-group quant & `normalize_projected_hidden_type`), full modality manifest validation & `weight_shape` values, Canvas 3D M-RoPE + OpenBMB `1130×1000` grid parity, 30-block `MiniCPMO55RollingMel` + Whisper trim/reset plan, 26-draw Talker KV accounting, No-FC/FC `MiniCPMO55Token2WavFlushPolicy`, `MiniCPMO55NoFcController`, and `MiniCPMO55FcController` (`minicpm4_xml`, `AfterPad`, `EosOwed`, duplicate callback & 512-row budget). `tests/test_engine_parity_matrix.py` enforces parity coverage with documented narrow waivers.

## 5. Native 24 kHz speech synthesis

Use the five-step example below with local files. The base and W4 revisions are
`360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be` and
`464196aaa4baf49d33b5dd538f2595522d0123b6`. Check the recording and model
licenses and obtain any necessary permission before using a voice. Keep the
resulting file private. It contains voice conditioning and model weights.

```sh
# Offline only. Use a separate environment with numpy, scipy, soundfile and onnxruntime (CPU).
python3 tools/xe_prepare_minicpmo55_voice.py "$BASE/assets/token2wav_causal_vocoder" \
    "$BASE/assets/ref_audio_en.wav" voice.safetensors
ONLY_STEMS=minicpmo55_ops kernels/build_all.sh
cmake --build build --target check_minicpmo55_voice_gpu check_minicpmo55_token2wav_gpu
scripts/xe-exec --gpu-lock 0 --timeout 90 -- build/check_minicpmo55_voice_gpu kernels
scripts/xe-exec --gpu-lock 0 --timeout 90 -- build/check_minicpmo55_token2wav_gpu \
    kernels voice.safetensors --self-test
```

The converter checks all four asset digests before decoding the respective
files, folds weight normalization and stores the prompt codes, 192-element
speaker vector and reference mel in the same safetensors file. It reads at most
4.65 s by default. It requires no PyTorch installation. The C++ worker reads
only the prepared file. No model downloads, subprocesses or Python interpreter
are used at inference time.

Create the worker once per engine. Call `reset()` for each new turn, including
the first one after an interruption. Pass all flush batches for one unit to
`render()` together. The worker applies lookahead, the one-shot seam and mel
floor, keeps the prompt plus up to 100 mel positions of flow history, and
drains the HiFT delay on the final batch. A call may return no samples.
Use the caller's turn boundary to close a response. On a render error,
discard the turn and reset before reuse. Calls are serialized on the runtime
owner thread. The voice path only needs the new kernels when explicitly used.

The FP32 conformer, ten-step conditional/unconditional DiT, F0 predictor,
harmonic projection and HiFT convolutions run on Level Zero. The host performs
phase accumulation in double precision, small 16-point spectral transforms
and stream bookkeeping. F0 precision and the noise generators differ from the
reference. Expect waveform differences. This backend does not claim
sample-identical reproduction. With the default English prompt, the device
arena uses about 1,537 MiB on B70, including the immutable reset snapshot.

For offline comparisons replace `--self-test` with `batches.txt output.f32`.
Each line has decimal fields for final (0/1), remaining floor frames, seam
frame (-1 disables it), half width in ms, left padding (0/1), then the
acoustic IDs with any lookahead. For example, a short padded final turn is
`1 2 6 30 0 4218 4218 4218 1709 719 2573 867 6380`. A new turn starts after
each final batch. Output is raw mono float32 at 24,000 samples per second.
`tests/test_minicpmo55_voice_cpu.cpp` covers the DSP and input contracts.

## 6. Conversation mode

Set `MiniCPMO55LoadOptions::load_audio` for realtime input. For speech also
enable `load_talker` and set `voice_file` to the prepared voice. The engine
loads it into its existing Level Zero runtime and counts its allocations in
`vram_bytes()`. A session owns exclusive use of the engine. Append a unique ID
and at least one of RGB888, 16,000 normalized mono samples or ordinary text.
A session accepts 16,384 unique units including those before a reset. Start
a new session at that bound. The deduplication set does not grow indefinitely.
A text-only append does not fabricate microphone frames. A listen decision
may produce an empty answer. Continue sending units at the microphone cadence.

The implementation reserves the complete unit before advancing streaming
encoders. A full context starts a fresh system prefix and reports
`context_reset`. The language history is lost. The independent microphone
timeline continues through rollover, including Whisper positions and mel
normalization. A nonzero `aborted_turn` identifies a previous open turn to
retire before processing the new result. Epoch and input counters are
preserved. At the Talker limit the turn
finishes with `turn_limit`. Interrupts are idempotent and take effect on a
closed unit boundary. A failed device operation requires a fresh session.
No partial GDN rollback or mid-token audio cancellation is attempted.
The text sampler reads full FP32 logits for the untruncated EOS draw and
uses a separate 512-token repetition window. A turn EOS contributes one
hidden row. Only a chunk terminator may follow it. An unexpected extra
draw is replaced by chunk EOS before it can enter KV, captions, speech or
repetition history. This adds an explicit guard to the reference loop.
Native RNG streams are
deterministic for a given seed and build. They do not reproduce PyTorch RNG.

```sh
cmake --build build --target check_minicpmo55_session_gpu
scripts/xe-exec --gpu-lock 0 --timeout 150 -- build/check_minicpmo55_session_gpu \
    "$MODEL" "$BASE" kernels voice.safetensors question.raw answer.f32
```

Use `--stream-edges` in place of the output path to exercise the 384-row
context and a multi-turn, 32-block replay. The first question should end
before second four, with a response that spans more than one unit. This
mode checks interruption, rollover, Whisper reset and a seeded restart.

Provide a synthetic mono 16 kHz signed 16-bit little-endian fixture asking
about a camera image. The test generates a red circle, checks a caption-only
reset, invalid-input isolation and interruption, then feeds the question with
one frame per second. It runs unpaced, prints generated text locally and
writes mono 24 kHz float32. Inspect the caption and recording for semantic
correctness. The probe checks ordering, sample validity and a final event.
