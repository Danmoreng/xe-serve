# OpenBMB MiniCPM-o-5.5 (`minicpmo`) focused playbook

> **Jump:** §1 Architecture invariants · §2 Checkpoint & W4 manifest contract · §3 Modalities, duplex & verification

## 1. Architecture invariants

- **Backbone (`llm.model.*` / `qwen3_5_moe_text`, `40L`):** `30` Gated DeltaNet (`linear_attention`, `conv_kernel=4`, `num_k_heads=16`, `num_v_heads=32`, `key_head_dim=128`, `value_head_dim=128`) + `10` Full GQA (`full_attention`, `Hq=16`, `Hkv=2`, `D=256`, `partial_rotary_factor=0.25`, `rope_theta=10000000`, `mrope_section=[11, 11, 10]`, `mrope_interleaved=true`, `mrope_mode="canvas"`), `256` routed experts (`top-8`, `moe_intermediate_size=512`, `norm_topk_prob=true`) + 1 sigmoid-gated shared expert (`512`), `hidden_size=2048`, `vocab_size=248168`, `max_position_embeddings=262144`.
- **Exact `1+w` RMSNorm & QK-norm:** all backbone RMSNorm weights (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, final `norm`) use `qwen3_rmsnorm_1pw_bf16` / `qwen3_add_rmsnorm_1pw_bf16` (`(1 + w) * x / rms(x)`), while GDN output norm (`linear_attn.norm`) uses standard `w` via `qwen3_gdn_norm_gate_bf16`.
- **Canvas 3D M-RoPE (`src/minicpmo55_canvas.hpp`):** each token carries `(T, H, W)` coordinates; text advances `T=H=W`, images occupy `grid_h × grid_w` spatial blocks at fixed `T`, and audio blocks advance `T` with `H=W=0`.
- **Early multimodal injection (`insert_layer_id = 6`):** vision/audio embeddings can be injected at layer 0 or at layer 6 residual (`mcpo_scatter_media_rows_bf16`).
- **Fail-closed unsupported features:** `supports_tool_calling("minicpmo") == false` (no native tool-calling prompt syntax in MiniCPM-o-5.5), `--tp`/`--pp`/`--ep`, `--kv-quant`, `--dflash`/`--mtp`, and `--max-concurrent > 1` fail closed at load.

## 2. Checkpoint & W4 manifest contract

- **Dual checkpoint formats (`src/minicpmo55_manifest.hpp`):**
  - `BF16` (`openbmb/MiniCPM-o-5_5`): dense & MoE weights stored in BF16.
  - `compressed-tensors` `pack-quantized` symmetric INT4 `group_size=128` (`openbmb/MiniCPM-o-5_5-GPTQ`, `22.44 GiB` total, `30,720` INT4 g128 expert projections + `1,647` BF16 tensors): `int32` packed `[N, K/8]` (8 unsigned 4-bit nibbles, zero-point `8`, signed `q - 8`) + BF16 per-128-group `weight_scale [N, K/128]`.
- **Canonical remapping & obsolete tensor hygiene:** validates every required tensor fail-closed, remaps the 20 known GPTQ/base alias names (`llm.model.embed_tokens.weight` / `vpm.*` / `apm.*` / `tts.*`), and explicitly discards the 6 obsolete tensors (`llm.lm_head.weight` alias mismatch / unused projection artifacts).
- **Base metadata sidecar (`--base-metadata <dir>`):** GPTQ checkpoints may omit `duplex_slot_protocol` or `assets/token2wav_causal_vocoder/*`; pass `--base-metadata` pointing to the base `MiniCPM-o-5_5` metadata directory (or auto-discovered sibling).
- **Inspect:** `xe-serve inspect <model-dir> [--json]` and `tools/xe_check_hf_quant.py <model-dir>` report full layer/MoE/modality counts, manifest validity, and VRAM fit across `B50 / B60 / B70 / 2× B70`.

## 3. Modalities, duplex & verification

- **Vision (`src/minicpmo55_vision.{hpp,cpp}`):** SigLIP2-So400m (`27L`, `D=1152`, `16` heads, `D_h=72`, patch `14×14`, nearest-bucket 2D position lookup matching `get_vision_nearest_position_ids` on the `70×70` grid, `vit_merger` after layer 6 with `2×2` window self-attention `mcpo_vit_window2x2_attn_bf16` + `2×2` spatial concat & mean residual `mcpo_vit_concat_2x2_bf16`, `post_layernorm` + Resampler MLP to `2048`). Uses `qwen4_vision` 2D-block XMX GEMM + `vis_sdpa_xmx_bf16` (`mcpo_qkv_pack_d72_pad96_bf16` with transposed `V [heads, 96, padded_n]`).
- **Audio (`src/minicpmo55_audio.{hpp,cpp}`):** Whisper-medium (`24L`, `D=1024`, `16` heads, `D_h=64`), 2× Conv1d front-end, `MiniCPMO55RollingMel` streaming mel extractor (`16 kHz`, `n_fft=400`, `hop=160`, `80` mel bins, 1-frame STFT right-reflection guard + 2-frame CNN redundancy, exact 1500-frame Whisper KV cache reset at block 30), `audio_pool_step=5`, MLP projector to `2048`.
- **Talker / TTS & Full-Duplex (`src/minicpmo55_talker.{hpp,cpp}`, `src/minicpmo55_duplex.hpp`, `src/minicpmo55_fc.hpp`):** `MiniCPMO55Talker` (`20L` Qwen2-style GQA `Hq=12, Hkv=2, D=64`, `H=768`, `I=3072`) + `Token2Wav` causal Flow-Matching + HiFi-GAN vocoder + `MiniCPMO55DuplexScheduler` 1-second listen/speak slot state machine + `MiniCPMO55FcCodec` binary WebSocket framing.
- **Kernels (`kernels/minicpmo55_ops.cl`):** `minicpmo55_ops` (`256`-GRF, `21/21` checked kernels) + `minicpmo55_ops_decode128` (`128`-GRF, `14/14` checked kernels) — `0 B` spill on both `bmg_g21` and `bmg_g31`, zero `OpCapability Float64`. Includes fused `mcpo_w4_moe_gu_silu_m1` / `mcpo_w4_moe_down_accum_m1` (decode `M=1`) and `mcpo_w4_moe_gu_silu_m` / `mcpo_w4_moe_down_accum_m` (prefill `M>1`) for `compressed-tensors` INT4 g128 MoE.
- **Verified `1× Arc Pro B70` (`0xe223`, `bmg_g31`) live receipts (`MiniCPM-o-5_5-GPTQ` + `--base-metadata`, `max_seq=8192`, 0-spill gated):**
  - Sampled text (`T=0.7, top_p=0.95`, `--no-vision`): **`87.85 tok/s`** decode, `20.60 GiB` VRAM.
  - 3,044-token needle-in-haystack prefill & split-prefill parity (`--prefill-chunk 2048` vs `--prefill-chunk 256`, greedy): **`4,922.0 tok/s`** prefill (`20.62 GiB` VRAM) / **`87.29–87.47 tok/s`** decode, **`ndiff = 0`** across all 128 generated tokens.
  - End-to-end SigLIP2 + Canvas 3D M-RoPE vision (`448×448` PNG, `21.40 GiB` VRAM): accurately identified shapes, colors, and spatial layout (`kv_pos=242, canvas_pos=185`).
- **Tests:** `tests/test_minicpmo55_cpu.cpp` (registered in `tests/cpu_suites.py`) covers config parsing (flat & nested), manifest remapping/obsolete filtering/fail-closed rejection, Canvas 3D M-RoPE coordinates, `MiniCPMO55RollingMel` streaming window & 1500-frame reset math, duplex slot transitions, and FC framing. `tests/test_engine_parity_matrix.py` enforces parity coverage with documented narrow waivers.
