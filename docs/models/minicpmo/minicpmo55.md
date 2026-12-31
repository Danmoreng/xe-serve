# OpenBMB MiniCPM-o-5.5 (`minicpmo`) focused playbook

> **Jump:** §1 Architecture invariants · §2 Checkpoint & W4 manifest contract · §3 Current status & components · §4 Kernels & verified B70 receipts

For a browser client with microphone, camera, typed messages and optional
client tools, see [MiniCPM Live](../../../examples/minicpm-live/README.md).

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
- **Optional conversation components in `src/` (sections 5–9):**
  - **Audio (`src/minicpmo55_audio.{hpp,cpp}`, opt-in `XE_MCPO_AUDIO=1`):** Whisper-medium (`24L`, `D=1024`, `16` heads, `D_h=64`), 2× Conv1d front-end, `MiniCPMO55RollingMel` (`16 kHz`, 16×25 FFT `n_fft=400`, `hop=160`, `80` mel bins), pre-trim capacity reset at `>= 1500` (block 30 only), post-Conv2 trimming to 50 valid CNN frames, floor `AvgPool1d(5, 5)` → 10 LLM rows/s, and MLP projector to `2048`.
  - **Talker (`src/minicpmo55_talker.{hpp,cpp}`, opt-in `XE_MCPO_TALKER=1`):** `20L` Llama-style GQA (`Hq=12, Hkv=12, D=64`, `H=768`, `I=3072`), `emb_text[248144]` + ReLU projector + `normalize_projected_hidden_type` (`l2_norm` default or `layer_norm`), separate plain `emb_text` rows for `text_eos` / `audio_bos`, 26-draw chunk loop keeping the discarded 26th draw out of Talker KV (`KV delta = L + emitted_codes`), and `min_new_tokens` EOS masking.
  - **Duplex controllers & flush policy (`src/minicpmo55_duplex.hpp`, `src/minicpmo55_fc.hpp`):** `MiniCPMO55NoFcController`, `MiniCPMO55FcController` (`minicpm4_xml` attribute parser with schema casting, `AfterPad` / `EosOwed` FSM states, duplicate terminal callback guard, exact 512-row event budget accounting), and `MiniCPMO55Token2WavFlushPolicy` (No-FC early first flush at 3 silence + 7 codes with mel-floor carryover and one-shot tail drain; separate FC policy).
  - **Speech synthesis** in `MiniCPMO55Voice` consumes the above flush batches. See §5.
  - **Realtime conversation** with microphone, camera, typed input, caption and speech deltas, and interrupts. Build with `XE_SERVE_REALTIME=ON` and see §6–7. Sections 8 and 9 describe microphone captions and duplex function calling.
- **Still to wire up (tracked under open issue `#561`):**
  - Conversation resumption and user-provided reference audio.
  - MiniCPM-specific `xe-frame://` camera ingest resolver and multi-tile still-image slicing (`max_slice_nums > 1`).

## 4. Kernels & verified B70 receipts

- **Kernels (`kernels/minicpmo55_ops.cl`):** `minicpmo55_ops` (`256`-GRF, `44/44` checked kernels) + `minicpmo55_ops_decode128` (`128`-GRF, `14/14` checked kernels) — `0 B` spill on both `bmg_g21` and `bmg_g31`, zero `OpCapability Float64`. W4 INT4 g128 MoE kernels: `mcpo_int4_g128_moe_gu_swiglu_idx` / `mcpo_int4_g128_moe_down_idx` (decode) and `mcpo_xmx32x64_int4_g128_gu_swiglu_wl` / `mcpo_xmx32x64_int4_g128_down_wl` (worklist XMX prefill).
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

## 7. Live WebSocket API (experimental)

Build with Linux, Boost 1.81+ headers, CMake and the normal xe-serve kernel
pack. Rebuild the MiniCPM kernels after adding speech support. The default
build has no Boost dependency. The server requires no Python runtime.
Configure an English voice as in §5 for speech output. Omit the voice flag
and set `generate_audio` to false for captions alone. To skip the camera
encoder, use `--no-vision` and `mode=audio`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DXE_SERVE_REALTIME=ON
cmake --build build --parallel 4
scripts/xe-exec --gpu-lock 0 --timeout 300 -- build/xe-serve serve \
  --host 127.0.0.1 --port 8000 --model "$MODEL" --base-metadata "$BASE" \
  --served-model-name omni --max-seq 32768 --prefill-chunk 192 \
  --minicpm-realtime --minicpm-voice voice.safetensors
```

Connect to `ws://127.0.0.1:8000/v1/realtime?mode=omni&model=omni&ref_audio_lang=en`
with the `map.realtime` subprotocol. All query fields are optional. If present,
`model` must match the served ID. This is a bounded **conversation subset**
of the OpenBMB 2.0.6 protocol. It does not negotiate function calling,
resumption, custom reference audio, arbitrary file paths, variable-duration
PCM, multi-image tiling or video containers. Unsupported options fail closed.
Discover `realtime` via `GET /v1/capabilities` or read `GET /v1/realtime/status`
for readiness and `busy`. Normal API-key checks apply. No credentials in URLs.
Browser origins must match the loopback server or the exact configured
`--cors-origin`. A wildcard does not authorize an arbitrary browser origin.
For remote microphones use HTTPS and a trusted same-origin WebSocket proxy.
Keep the worker on loopback. Preserve Origin and the selected subprotocol.
If upstream authentication is enabled, inject credentials at the proxy.

1. Wait for HTTP 101 and `session.queue_done`. Send a JSON text message
   `{"type":"session.init","payload":{"fc_duplex":false,"generate_audio":true,"xe":{"version":1}}}`.
   Wait for `session.created`. Supported overrides include `system_prompt`
   (up to 1,024 ordinary tokens), `decode_mode` (`sampling` or `greedy`),
   `max_slice_nums:1` and, inside `xe`, `seed` (uint32), `force_listen_count`
   (0–60) and `speak_threshold` (0–1). Omit `xe` for the base event set.
2. Send `{"type":"input.append","input":{"input_id":"u1","text":"Hello"}}`.
   Every message seals one time unit. Use a unique nonempty string ID
   (128 bytes maximum, 16,384 units/session). Include any combination of
   `text` (or `text_list`, up to 256 ordinary tokens in total),
   `audio_base64` (16,000 float32 little-endian mono samples within [-1,1]
   or a one-second mono 16 kHz PCM16 / float32 WAV) and `video_frames`
   (one base64 JPEG or PNG of at most 640 KiB, 32–1,920 pixels/side,
   aspect ratio at most 4:1, up to 2,073,600 pixels). Use standard padded
   base64 without a data URL. Keep sending microphone units, including
   silence, while receiving replies. A listen decision can be silent.
3. Handle `response.output.delta` with `kind` equal to `listen`, `text`
   (append the `text` field verbatim) or `audio` (`audio` is base64 mono
   float32 LE at `sample_rate:24000`). `response.done` ends a turn.
   Version 1 adds `input_id`, `unit_index`, `turn_id` and `epoch`, followed by
   `xe.unit.committed` even for silent or cancelled output. On
   `xe.context_reset` clear conversational assumptions about prior history.
   If a context rollover interrupts an open turn, both modes first send
   `response.done` with `reason:"context_reset"` for the old turn. Only
   version 1 signals a rollover between turns. Its `xe.context_reset`
   identifies the unit and turn after the reset, before new output.
4. To interrupt, stop local playback immediately, discard pending output for
   the current epoch and send e.g.
   `{"type":"xe.interrupt","epoch":1,"turn_id":1,"played_samples":12000}`.
   Provide the last known turn (0 before speech) and played 24 kHz samples.
   Pending inputs still commit. `xe.interrupted` includes the next epoch,
   `last_committed_input_id`, playback receipt and recovery mode. Playback
   counts are diagnostic. The server retains committed context. Use
   `xe.reset` with the same fields for a fresh context. Repeated interrupts
   of a retired epoch are idempotent.
5. Send `{"type":"session.close"}` and wait for `session.closed` and close
   code 1000. Disconnects discard pending work after the in-flight unit.
   Reconnect with a fresh session on `error` or transport failure.

One conversation reserves the model. Ordinary generation gets HTTP 503
during a call. A busy upgrade returns `worker_busy` and closes with 1013.
The socket admits four queued inputs, two additional interrupt or reset
commands (up to 4 KiB each) and a terminal close, up to 1 MiB per
message, and 96 outbound events / 2 MiB. Overload terminates the connection.
The initialization, subsequent input and write deadlines are 10, 35 and
5 seconds. The client must continue reading while sending.

Use Node 22+ on an isolated loopback worker to exercise admission, invalid
requests, interruption, disconnects, cleanup and HTTP/SSE interoperation.
The optional last three arguments exercise a complete camera turn. Use
the same microphone fixture as §6 and a JPEG of the red circle.

```sh
TEST_TIMEOUTS=1 node tests/check_minicpmo55_realtime.mjs \
    'ws://127.0.0.1:8000/v1/realtime?mode=omni&model=omni' question.raw card.jpg answer.f32
```

## 8. Optional microphone captions

This is an independent speech recognizer. The MiniCPM audio encoder still
receives the original microphone signal. No transcript is inserted into
the model context. The same Level Zero worker holds
[Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/d99838e261282b5198596c33d7a106ca66230ff0)
and a [Silero VAD v6 graph distributed with faster-whisper](https://github.com/SYSTRAN/faster-whisper/tree/master/faster_whisper/assets).
Supply these separately under their respective licenses. This feature
requires the `muse_glimmer_ops` module in addition to the MiniCPM kernel
set for its existing D96 XMX bidirectional attention kernel.

* Use the original local Nano BF16 `model.safetensors`, `config.json`,
  `processor_config.json` and `tokenizer.json`. The loader checks dimensions,
  tensor shapes, byte counts and prompt IDs. Alignment and CTC heads are
  unused. This path does not support FP8 or other Cohere architectures.
* Run the offline VAD packer once with NumPy, ONNX and safetensors installed.
  It accepts the 16 kHz `silero_vad_v6.onnx` graph with SHA-256
  `4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`.
  It extracts data without running the graph. The serving binary has no
  dependency on Python, PyTorch or ONNX Runtime.
* Add both flags to the §7 command. Omit both to save approximately
  1 GiB of device memory. A missing file, incomplete pair or incompatible
  checkpoint fails startup.

```sh
python3 tools/xe_prepare_silero_v6.py silero_vad_v6.onnx vad.safetensors
# Append to xe-serve serve --minicpm-realtime ...
# --minicpm-asr "$NANO" --minicpm-vad vad.safetensors
```

Check `realtime.transcription` in capabilities. Opt in per connection via
`"xe":{"version":1,"transcription":"auto"}` in `session.init.payload`.
Use `auto`, `de`, `en` or `off` (default). The hint only affects input
transcription. The worker emits revisions like
`{"type":"xe.transcript","id":1,"input_id":"u2","final":false,"text":"Hello"}`.
Maintain one bubble per session and `id`. Use the first `input_id` to place
it before later assistant replies. Replace the whole string on updates.
An empty draft marks speech onset and an empty final retracts that bubble.
Interrupting output preserves microphone transcription. A fresh-context
reset discards the current draft. Close flushes the last segment before
`session.closed`. For a partial last second, optionally send
`{"type":"session.close","tail":{"input_id":"u9","audio_base64":"..."}}`
with zero-padded one-second PCM. This tail only enters the recognizer.

The native Silero detector operates in 512-sample hops with 64 samples
of history. It starts after three hits and ends after 576 ms of quiet,
a shorter pause beyond 12 s or 17.44 s of continuous input. Drafts are
re-decoded from the current segment. Brief or very quiet sounds may be
dropped. The CPU computes the deterministic dither, pre-emphasis and
normalized 128-bin Slaney log-mel features. The B70 runs the VAD filters
and LSTM, 24-layer FastConformer with 8× subsampling, bridge, four-layer
decoder, cross attention and greedy tied head. This follows the verbatim
prompt with punctuation. Native dither and floating-point reduction order
can give different transcripts from other runtimes.

### Verification

`tests/test_microphone_captions_cpu.cpp` checks the frontend, stable IDs,
silence, resets, tail flush and maximum segment length. Additional probes
take synthetic mono 16 kHz PCM16LE clips. Supply a voiced first clip for
the repeatability check. For the segmentation check pad to whole seconds,
provide either independent float32 VAD probabilities for each complete
512-sample hop or `-`, and specify the expected final utterance count.

```sh
cmake --build build --target check_cohere_asr_gpu check_microphone_captions_gpu
scripts/xe-exec --gpu-lock 0 --timeout 90 -- build/check_cohere_asr_gpu \
    kernels "$NANO" auto english.raw de german.raw
scripts/xe-exec --gpu-lock 0 --timeout 90 -- build/check_microphone_captions_gpu \
    kernels "$NANO" vad.safetensors one.raw one.f32 1 silence.raw - 0
```

With a question that starts with two seconds of uninterrupted speech,
set `TEST_CONTINUOUS_MIC=1` for the WebSocket probe in §7. This exercises
the caption identity across interruption and reset and verifies that the
padded close path emits no extra draft or Talker output. Repeat the smoke
test without the ASR and VAD pair to check refusal of unsupported captions.

## 9. Client-executed tools in full duplex

Check for `realtime.fc_duplex` and `realtime.tool_execution == "client"`
on the status endpoint. The socket in §7 carries all events, including
camera and microphone data while a tool runs. Use `?mode=audio` if no
video is available. In FC `mode=omni`, **every** unit needs one frame
with the same encoder grid. Keep the capture dimensions constant. To
change modes start a new session. Tools in chat completions use another
template and parser.

After `session.queue_done`, send a message like this one.

```json
{
  "type": "session.init",
  "payload": {
    "fc_duplex": true,
    "generate_audio": true,
    "system_prompt": "Use save_note only when asked to write a note.",
    "tools": [{
      "type": "function",
      "function": {
        "name": "save_note",
        "description": "Append a note in the local client.",
        "parameters": {
          "type": "object",
          "properties": {"text": {"type": "string", "maxLength": 1200}},
          "required": ["text"],
          "additionalProperties": false
        }
      }
    }],
    "xe": {"version": 1}
  }
}
```

The supported schema is a flat object with up to 16 named string,
integer, number or boolean properties, optional descriptions, string
`maxLength` and `required`. Names are 1–64 ASCII letters, digits,
underscores or hyphens. Extra arguments are rejected. The server
accepts up to eight definitions in 8,192 serialized bytes and rejects
unsupported constraints. The serialized tools including their surrounding
tags and the caller's system text must each fit 3,072 ordinary tokens.
The combined FC prefix, including the built-in instructions, is limited
to 4,096 tokens plus two framing markers. The configured context must
also leave space for a complete unit. The controller validates the final XML and
casts arguments before publishing a call. Treat every argument and
external result as untrusted. Keep an independent allowlist, input
validation and execution policy in the client. The engine has no shell,
file, networking or credential bridge to the requested tool.

The constrained decoder uses revised TTS padding. `decode_mode` defaults
to `greedy`. `max_spoken_tokens` defaults to 24 (2–64),
`non_spoken_budget_while_listening` to 45 (1–64) and
`non_spoken_budget_while_speaking` to 25 (1–64). They bound a single
unit. The non-spoken track may continue a call across units. A tool call
never enters the Talker queue. A unit returns these events in order.

On rollover, the negotiated `xe.context_reset` event precedes the new
unit. A tool callback alone cannot create a unit. Send real input, such as
the next one-second microphone block, even when a tool result is waiting.

1. `response.unit.started` identifies the zero-based unit and the
   accepted `tool_events` entering this unit. Typed input is reported in
   `standalone_events` with its `input_id` as `event_id`. An automatic
   context reset sets `context_reset` and reports any `aborted_turn`,
   including in base mode. Microphone transcripts
   can arrive separately. Continue sending `input.append` at 1 Hz.
2. Append text in `response.spoken.delta.steps` in order. Play optional
   `audio` as in §7. A silent unit can omit the delta.
   `response.spoken.end` ends the spoken **slot**. Only `turn_eos`
   marks normal completion of an entire spoken turn. Other reasons
   are `listen`, `tts_pad` and `slot_eos`. The engine reports a forced
   Talker capacity stop once as `turn_limit`. A subsequent silent closure
   of the model track after a cutoff or interruption uses `muted_close`
   with both `speak` and `turn_end` false. Every committed unit keeps its
   slot boundary, even when the socket discards stale deltas and the
   optional `full_text` snapshot. Ignore retired epochs for playback.
   The FC renderer uses its own flush schedule without the No-FC early
   flush or short-turn padding. Sampling keeps a separate rolling
   512-token spoken history across unit boundaries.
3. Dispatch each `response.tool_call.done` once, keyed by its opaque
   `tool_call_id`. Read `call.name` and the object `call.arguments`.
   No private reasoning or raw XML is returned. A rejected call may
   emit `response.warning` with code `invalid_tool_call`.
4. `response.non_spoken.end` and `response.unit.committed` close the unit.
   With version 1 use `input_id`, `epoch` and `turn_id` for accounting.

Return the exact ID received from the server. An example result follows.

```json
{"type":"input.tool_result","tool_call_id":"mcpo-<session>-tc_000001","content":{"saved":true}}
```

The server also accepts string content, streamed text
(`input.tool_result.delta` then `input.tool_result.done`) or
`input.tool_result.cancel`. If supplied, `session_id` must match.
Version 1 returns `xe.tool_result.ack` with `accepted` for each packet.
Base clients receive `response.warning` with code `rejected_tool_result`
for a stale, duplicate or invalid submission. An accepted terminal packet
queues the result for a later input unit. If a streamed result is too
large to finalize, cancel the pending ID so it cannot block later work.
Use the `tool_events` IDs to see when it actually entered model context.
A rejected packet does not execute or retry a tool. Clients should
bound and summarize long results before sending. Maximums are 1,600
bytes and 200 content tokens per result, 64 delta packets and eight
outstanding calls. A 30-second timeout becomes a tool error on the next
unit. Pace deltas using acknowledgements. The socket reserves eight
queued result packets (12 KiB each) independently of media and controls.
The frame parser also limits structural punctuation outside strings to 4,096
opening brackets, opening braces, commas and colons in total. Invalid
frames, including non-finite numeric values or malformed JSON escapes, are
protocol errors. A valid frame that exceeds the smaller tool result budget
receives a negative acknowledgement.

An ordinary `xe.interrupt` stops speech and abandons partial tool syntax.
It preserves already committed calls and their results. A fresh
`xe.reset` or new session retires outstanding calls. Never replay a
side effect after a disconnect. Conversation reset cannot undo work
already performed by a client. Stop client jobs and drop late callbacks
when retiring a session. Stop dispatching new calls as soon as the client
requests a reset. Units already decoding may commit before its receipt.

Run the native controller and socket fixtures in the CPU suite. For
optional hardware validation use a 16 kHz mono s16le clip asking for a
short note, optionally referring to the supplied image. The Node test
acknowledges a synthetic result and executes no tool.

```sh
python3 tests/cpu_suites.py --only test_minicpmo55_live_tools_cpu,test_realtime_socket_cpu
node tests/check_minicpmo55_live_tools.mjs ws://127.0.0.1:8000/v1/realtime note.raw
node tests/check_minicpmo55_live_tools.mjs ws://127.0.0.1:8000/v1/realtime describe.raw card.jpg
```
