# Ideogram 4.6 Dev on one Arc Pro B70

The optional `xe-imagegen` executable generates PNGs from UTF-8 prompts and unsigned seeds. C++20 handles tokenization, noise, orchestration, solver state and postprocessing. OpenCL C kernels dispatched through Level Zero run Qwen3-VL, all 34 transformer blocks and the Flux.2 VAE. Euler keeps the complete trajectory on device. Other solvers evaluate the same denoiser and move packed velocities and latent state through host memory. The default text executable and HTTP API are unchanged.

The [engineering study](IMAGE-GENERATION.md) describes the initial proposal. Its resolution estimates cover different residency strategies. Use the actual runtime admission check for this implementation.

## Reproduce the experiment

Use one dedicated B70. Release other GPU workloads through the machine's normal service controls after checking for active work. The native planner checks total capacity and a safety reserve. It cannot reserve the GPU or discover all competing allocations. Keep weights, input packs, captures and renders outside Git. Each output path must be new.

The [INT8 manifest](../tools/imagegen/ideogram46-int8.json) contains the expected relative filenames, byte counts and SHA-256 digests of the diffusion transformer, matching Qwen3-VL-8B and Flux.2 VAE. Use authorized local copies matching the [pinned Ideogram release](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/d93b2476272e07ca999f8931ed950b7d8691c2ac) and review the [model agreement](https://ideogram.ai/legal/ideogram-4-6-non-commercial-model-agreement/). The runner makes no network requests.

### Build and inspect

The optional build needs the normal Level Zero headers and loader, Intel ocloc with Xe2 support, libpng, ICU (uc and i18n) and nlohmann-json development headers. Install libjpeg for JPEG inputs and Magic Prompt references over 1024 pixels. OpenSSL accelerates SHA-256 when available. Run from the repository root in an environment with these dependencies. Copy the manifest to the model root once if needed.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DXE_SERVE_IMAGEGEN=ON
cmake --build build --target xe-imagegen -j4
ONLY_STEMS=qwen4_ops,qwen4_vision,qwen4_i8_tiers,ideogram46 ./kernels/build_all.sh
M=../models/ideogram46-int8.json
test -e "$M" || cp tools/imagegen/ideogram46-int8.json "$M"
build/xe-imagegen plan "$M"
```

The planner hashes the full files and checks headers, ranges, shapes, component markers, ConvRot descriptors, allocation limits and phase budgets. It can inspect BF16 inventories. The tested renderer requires the single-file INT8 ConvRot components and room for the expanded DiT alongside the decoder. Quality uses three AOT modules. Speed and the legacy INT8 QKV experiment also require `qwen4_i8_tiers`. All four modules must pass zero-spill checks on both Battlemage targets. The optional module is outside the required text pack. To return to the default build, configure with `-DXE_SERVE_IMAGEGEN=OFF` and build only `xe-serve`.

### Generate from a prompt

Copy the three Qwen tokenizer files, Ideogram scale and shift, and the Magic Prompt templates once from the [pinned ComfyUI checkout](https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd). The offline preparation script uses the Python standard library, pins each asset by digest and leaves matching files alone. Keep the resulting `tokenizer/` next to the manifest. The native executable does not invoke Python.

```bash
T=tools/imagegen
C=../reference/ComfyUI
R=$(mktemp -d ../runs/ideogram.XXXXXXXX)
python3 "$T/prepare.py" --comfy "$C" --manifest "$M"
build/xe-imagegen options
build/xe-imagegen inspect "$M" --prompt 'A blue ceramic teapot in a sunny kitchen' --seed 114
build/xe-imagegen generate "$M" kernels "$R/tea" \
    --prompt 'A blue ceramic teapot in a sunny kitchen' --seed 114 --width 768 --height 1024
build/xe-imagegen generate "$M" kernels "$R/layout" --structured "$T/poster.json" --seed 1977
build/xe-imagegen generate "$M" kernels "$R/batch" --jobs "$T/workloads.json"
```

`inspect` prints one JSON record per job without opening a device or hashing the weights. It checks prompt assets and input shapes. `generate` additionally validates all checkpoints, checks the session memory budget and creates a new output directory. Each row has an individual JSON record and a PNG. A complete run also has `report.json`. The inputs, captions and seeds are recorded locally. Do not share reports containing private prompts or reference paths.

Use exactly one of `--prompt`, `--prompt-file` (verbatim UTF-8 including newlines), and `--structured`. Text starting with `<|im_start|>` supplies its own chat template. The normal prompt uses the Ideogram user and assistant wrapper with weighting disabled. A structured specification uses [the example schema](../tools/imagegen/poster.json) with boxes in `[ymin,xmin,ymax,xmax]` on a 0–1000 grid. Alternatively supply `boxes` with pixel `x,y,width,height`, the canvas width and height, and per-element descriptions, text and colors. `xe-imagegen structured SPEC.json` prints the exact constructed caption. To use an already formatted model caption, use `--prompt-file`.

Open [the layout editor](../tools/imagegen/layout.html) directly in a modern browser. Draw and resize text and object areas, edit the exact lettering, change their order, and optionally trace a local guide image. Only the JSON scene description, colors and bounds are exported. The guide and graphic placeholders stay in the browser. Use the exported filename with `--structured` and pass the chosen dimensions with `--width` and `--height`. The shortcut shown in the editor assumes a local launcher called `./imagegen`. For a standalone build, replace that prefix with `build/xe-imagegen generate "$M" kernels "$R/custom"`.

| Control | Behavior |
|---|---|
| `--mode` | [Quality and Speed](#quality-and-speed) select BF16 (default) or INT8 projections in the diffusion blocks. Both load the same INT8 checkpoint. |
| `--seed` | Unsigned 64-bit decimal, default 0. Jobs accept numeric literals and quoted decimal strings. Use strings above 2^53 when passing through JavaScript. Initial FP32 noise reproduces PyTorch CPU MT19937 in NCHW order. As in Torch, seeds differing only in the upper 32 bits can give the same initial noise. |
| `--width`, `--height` | Default 1024 × 1024. Multiples of 16, 256–8192 per side, up to 6:1 and 4,194,304 pixels. The device profile can restrict this further. |
| `--sampler`, `--steps` | Euler, 12 steps by default. Choose 1–200 intervals. `options` lists all 46 names in the pinned KSampler menu plus midpoint. Multi-stage solvers can make more calls per step. DPM adaptive recomputes three timesteps per trial and stops after 600 evaluations. |
| `--scheduler` | `ideogram4` uses the 4.6 defaults `--mu 1.25 --std 2.25 --alpha 0.25`. Choose any of the nine BasicScheduler grids, or `--scheduler custom --sigmas '[0.99,0.8,0.35,0]'`. Some solvers need strictly decreasing times or at least two intervals. Invalid grids are rejected. |
| `--cfg`, `--negative` | CFG 1 uses the positive text only. Other values run the negative branch as well. Most CFG++ samplers use both predictions even at 1. At unit guidance `cfgpp_ud10_ab` substitutes the positive prediction for the missing unconditional branch, following the reference history solver. The default negative prompt is empty. |
| `--eta`, `--s-noise` | Both default to 1. Stochastic updates use host FP32 noise. The B70 Philox implementation follows XPU draws. DPM++ SDE uses CPU Brownian increments, with Philox for `*_gpu` variants. Transcendental rounding can differ from Torch. |
| `--encoder-mode` | Quality uses `tiled`. Speed selects `xmx` for positive prompts of 128 or more tokens and `tiled` for shorter prompts. An explicit choice takes precedence. The `tiled` path shares inputs across eight columns while preserving the original FP32 sum order. `reference` runs the original single-column kernel. `xmx` splits each activation into two BF16 terms and uses two FP32 accumulators. It is faster for long prompts and can change image details at the same seed. This option applies to the diffusion text features only. |
| `--jobs FILE` | Ordered JSON array of up to 1024 requests, one image at a time. Use underscore keys such as `prompt_file` and `s_noise`. Paths are relative to the list. Use `reference` for a path or array of paths. `structured` takes an object. `name` is an optional filename label. |

The image encoder accepts 1–2048 real rendered text tokens. Raw padding markers are rejected. The runner independently reuses the most recent matching text and reference projection and matching timestep grid. With sufficient headroom, multi-job runs also retain the 36 INT8 language blocks, independently of the expanded BF16 DiT. Set `XE_IMAGEGEN_STREAM_ENCODER=1` for the lower-memory streaming path. The default memory profile reserves 3 GiB. Allocation counters measure the engine's own device buffers and exclude driver overhead.

Changing `encoder_mode` between jobs invalidates the caption projection. The INT8 weight cache can stay in use. The sampler grid has a separate cache. One VAE input and latent are cached in host memory within a job list, keyed by size and the exact cropped or resized RGB floats. Replacing an input under the same filename cannot reuse an obsolete latent. `vae_cache_hits` records this reuse per row.

### Edit, inpaint and restore pixels

```bash
build/xe-imagegen generate "$M" kernels "$R/edit" --seed 720 \
    --prompt 'Change the orange circle to green. Preserve the rest.' \
    --reference "$R/batch/0-orbit.png" --snapback --save-raw
build/xe-imagegen generate "$M" kernels "$R/texture" --seed 137 \
    --init "$R/batch/0-orbit.png" --steps 6 --denoise 0.45 \
    --prompt 'A navy book cover, ORBIT 42 in white and a copper planet, worn linen texture'
build/xe-imagegen snapback "$R/edit/0-image-raw.png" "$R/batch/0-orbit.png" "$R/restored.png" \
    --change-threshold 15 --blur 8 --feather 60
```

- Repeat `--reference` in order. The first image is the edit target. The VAE center-crops to a multiple of 16, takes the posterior mean, applies Flux.2 batch normalization and the Ideogram affine, then packs /32 reference tokens with circular padding. The model omits the final three assistant tokens for edits. Each reference grid gets its own rotary position range. The runner limits the sum to 20,480 reference tokens and 50 images. Without explicit dimensions it uses the first reference rounded down to a multiple of 32.
- `--init` supplies the starting latent for img2img. With no explicit size, its center crop sets the dimensions. With a different requested size, the image is resized. `--denoise` selects the tail of a longer schedule in (0,1]. `--noise-mask FILE` controls the region to denoise in latent space. The mask is resized to the /16 grid.
- `--snapback` compares the decoded image to the first reference or the initial image. It restores lightly changed pixels before quantization to PNG. `--mask FILE` preserves edited pixels above 0.5. Both mask inputs use `--mask-channel alpha|red|green|blue`, with transparency (1 minus alpha) by default. Use red for a grayscale mask. `--change-threshold` ranges from 0 to 255, `--blur` from 0 to 64 and `--feather` from 0 to 512. Add `--no-shade-match` to disable color adjustment, or `"shade_match": false` in JSON.
- Snapback supports exact source dimensions or the corresponding /32 size. Other output sizes pass through unchanged, as in ComfyUI. The standalone command reads an already quantized image, so it can differ slightly from the integrated path. Inputs are single PNG, BMP or optional JPEG frames without EXIF autorotation.

### Expand prompts with Qwen3-VL

The [optional adapter](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/d93b2476272e07ca999f8931ed950b7d8691c2ac) has SHA-256 `6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0`. Store the authorized file outside the checkout. The adapter applies to the generator only. Magic Prompt uses a separate device lifetime so that the original encoder supplies the 13 taps for diffusion.

```bash
L=../models/loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors
build/xe-imagegen magic "$M" kernels "$L" "$R/brief" \
    --prompt 'An illustrated cover for ORBIT 42' --width 1024 --height 1024 --temperature 0
build/xe-imagegen generate "$M" kernels "$R/from-brief" --prompt-file "$R/brief/caption.json" --seed 42
build/xe-imagegen generate "$M" kernels "$R/auto" --magic-lora "$L" --magic-temperature 0 \
    --prompt 'Change the circle to green' --reference "$R/batch/0-orbit.png" --snapback
```

The standalone command accepts repeated `--image`, optional paired dimensions, `--max-length`, `--temperature`, `--top-k`, `--top-p` and `--seed`. In `generate` prefix the sampling controls with `magic-`. The image seed defaults to 0 and also seeds Magic Prompt unless overridden. The native generator merges the 252 language adapters into BF16 weights. With references it also applies 116 vision adapters and injects three DeepStack features. Text requests run a brief pass and a caption pass. Edits use one instruction pass. The context limit is 32,768 slots including visual patches. A caption must fit the image encoder's 2048 tokens. Unparseable output fails the command and leaves raw replies for inspection.

The implementation uses direct BF16 adapter merging and a native sampling stream. ComfyUI can repack patched weights to INT8. Even greedy output may differ. The exact pinned node is available separately via `tools/imagegen/magic_prompt.py` with `--comfy`, `--manifest`, `--lora`, `--out` and the same prompt and sampling controls. It requires the isolated ComfyUI XPU environment.


### Compare free prompts on one GPU

Use the isolated reference environment described below, including SciPy. First create the fixed capture below as a shared source image, or use another 1024 × 1024 cover. The example uses a previously recorded capture outside the fresh output directory. Both backends must read the exact same jobs file and unchanged PNGs. Run serially. The sampler sweep is much longer than the small mixed workload. To add the advanced workload, pass `--second` with the second seed’s cover to `make_suite.py` and include `advanced` in the loop.

```bash
P=../reference/.venv/bin/python
export ONEAPI_DEVICE_SELECTOR=level_zero:0
python3 "$T/make_suite.py" --out "$R/jobs" --reference ../runs/capture/render_00001_.png
for name in all extended samplers
do
    J="$R/jobs/$name.json"
    "$P" -B "$T/comfy_suite.py" --comfy "$C" --manifest "$M" --jobs "$J" --out "$R/comfy-$name"
    build/xe-imagegen generate "$M" kernels "$R/native-$name" --jobs "$J"
    "$P" -B "$T/compare_suite.py" --jobs "$J" --comfy "$R/comfy-$name" \
        --native "$R/native-$name" --out "$R/comparison-$name"
done
```

Use the English gallery to inspect one or more suites. It requires Python 3.10+ and Pillow. Pass the comparison folder names directly under the run root.

```bash
"$P" -B "$T/gallery.py" "$R" comparison-all comparison-extended comparison-samplers
```

Open `$R/gallery.html` to see the images side by side, move a slider, magnify the same crop in both images or amplify pixel differences. Expand the timing table to compare processing stages. **Save comparison PNG** downloads the pair with settings and single-run timings. The export omits the prompt, file paths and original metadata. Inspect both images and the case name before sharing. A repeated suite also includes medians and ranges. Prompt text is preserved verbatim. Keep the original runs and comparison folders in place. The gallery verifies the source reports and images before writing the page. A browser may restrict canvas reads for local files. For exact difference rendering in that case, serve a reviewed copy over HTTP. Check all prompts, input files and report paths before sharing.

For a single transferable page, add `--standalone` to `compare_suite.py`. The additional `standalone.html` embeds verified RGB images as lossless PNGs, omitting file metadata. It still includes the prompts, seeds and visible image content. Use `--jobs` to include source images. Open the regular `index.html` beside its two original run folders. The viewer links full-size PNGs. The report verifies the model and workload digests, case order, token IDs, initial noise SHA-256, sigma grids and actual solver evaluation times. It accepts a joint or split CFG evaluation. A derivative call and its corrector must both be present. Initial noise agreement alone does not establish agreement on the stochastic draws inside a sampler. The native run now fingerprints image inputs as well. Earlier reports only have image hashes from the ComfyUI run. For controlled Magic Prompt tests, expand once, then use the identical resulting text on both sides.

- `all` includes [11 generation rows](../tools/imagegen/workloads.json) plus [four editing and guidance rows](../tools/imagegen/edits.json). It varies prompt, seed, resolution, script, rendering style and model controls.
- `warm` starts with one cover to load the models. It repeats the same portrait, structured poster, reference edit and Snapback edit three times in that order. Run both engines with `warm.json` as above, then add `--warm-repeats 3` to the comparison. The `repeats` array in `report.json` contains per-case medians, ranges, distinct RGB counts and image metrics for every pair of repetitions within each engine. All parameters must agree between trials, including noise and evaluation grids.
- `extended` includes [12 more cases](../tools/imagegen/variants.json) plus the structured poster. Across both workloads all nine BasicScheduler modes and the model-specific scheduler are covered.
- [`advanced`](../tools/imagegen/advanced.json) adds an unsigned 64-bit seed, a custom sigma grid, two different reference images, two mask uses in the same graph, stochastic replay, a log-SNR boundary and two scheduler controls. Use the same two PNGs on both sides.
- `samplers` fixes the same scene, initial noise and eight-step 384 × 384 grid for 45 KSampler entries. DPM adaptive picks different intervals depending on denoiser outputs, so it is tested independently. Midpoint is a native extension.

For every row record wall time from graph execution through synchronized PNG output. Both sides include tokenization and noise generation. Both retain model state across rows. The first row includes model loading. Both exclude executable or interpreter startup, file verification and setup. The native timer also excludes input validation, tokenizer construction and Level Zero initialization. The reference includes CLIP tokenizer construction, observation hooks and per-node synchronization. Filesystem caches were not purged. Use `session_s` and the separate startup and Magic Prompt fields for process-level estimates. A one-shot CLI invocation can spend longer on preflight than the generation itself. SSIM is averaged across RGB channels using an 11 × 11 Gaussian window with sigma 1.5. MAE is in 8-bit levels. Neither metric checks lettering, counts or instruction following.

#### Quality and Speed

Both modes use the same verified INT8 ConvRot files. **Quality** expands the large diffusion transformer (DiT) matrices into BF16 once when loading. This is the default render path. It cannot recover information lost when the checkpoint was quantized. **Speed** keeps the signed INT8 weights in XMX-friendly VNNI order and also quantizes the input to each large projection. These W8A8 projections change the pixels and sometimes the composition. Use Speed to explore ideas, then run Quality with the same prompt and seed for a fresh render. Save both outputs.

```bash
build/xe-imagegen generate "$M" kernels "$R/ideas" --jobs "$T/workloads.json" --mode speed
build/xe-imagegen generate "$M" kernels "$R/finals" --mode quality --jobs "$T/workloads.json"
build/xe-imagegen generate "$M" kernels "$R/quick" --mode speed \
    --prompt 'A blue ceramic teapot in a sunny kitchen' --seed 114 --steps 8
```

A session holds one set of weights. The CLI accepts `--mode` on either side of `--jobs FILE`. Native JSON jobs can also set `"mode":"speed"` or `"mode":"quality"` consistently across the file. Conflicting modes are rejected. For paired tests, keep the same jobs file for both engines and select the native mode on the command line. An explicit mode overrides the older `XE_IMAGEGEN_QKV_INT8` control. Neither mode changes step count, sampler, guidance or schedule. Fewer steps are a separate tradeoff.

The report records `render_mode`, `precision`, `encoder_mode`, `qkv_int8`, `ffn_int8` and `norm_quant`. The `shared_attention` and `fast_attention` fields refer to the final denoiser call. When guidance runs both branches, their row counts can differ. Check `fast_attention_positive` and `fast_attention_negative` for the individual paths. The `silu_table` field indicates that the GPU built the BF16 SiLU table. The `packed_dit` flag describes the BF16 layout policy. Speed always packs its INT8 codes into VNNI order. The gallery labels each mode and verifies the precision against the native run. The same conservative BF16 memory admission checks apply in both modes.

To export a portable, English three-way comparison, use the standard `warm` and `samplers` suites from `make_suite.py`. Generate both native modes with the same jobs. Compare each to the same saved ComfyUI run for its suite, using `--warm-repeats 3` on the two warm comparisons. Pass the four comparison folders under the common root in this order.

```bash
"$P" -B "$T/compare_modes.py" "$R" quality-warm speed-warm quality-samplers speed-samplers
```

Open `$R/Quality-Speed.html` to compare four repeated scenes and the single lighthouse example with linked zoom. The file embeds the first RGB image from each set, stripped of PNG metadata. Times and similarity scores for repeated cases are medians. Check the images before sharing.

**What changed on the B70**

1. **Precision selection.** Trials kept selected layers or initial denoiser evaluations in BF16. On the 384 × 384 lighthouse with DPM++ SDE GPU, two initial BF16 evaluations raised SSIM against the previous native BF16 output from 0.611 to 0.854. On a portrait, that policy took 9.66 s versus 8.69 s with all large projections in INT8 in the same experiment. Speed uses INT8 in all 34 blocks and all evaluations. Quality retains BF16 throughout those projections.
2. **Feed-forward network (FFN).** Each block expands a token from 4,608 to 12,288 channels, gates the result and projects it back. A fused kernel computes gate, up and SwiGLU from the same input tiles. A second H256 rotation and per-token quantization supplies the down projection. QKV, attention output and FFN down reuse the [Qwen4 W8A8 prefill kernel](../kernels/qwen4_i8_tiers.cl). Increasing the down projection tile from 128 to 256 rows at 4,096 positions saved about 11% of that kernel's time at 4,125 and 5,149 positions.
3. **Attention.** Quality shares key and value tiles in local memory starting at 768 positions. Speed switches at 598 and uses a faster exponential in the online softmax. On the two long shapes this saved about 17% of attention time. Set `XE_IMAGEGEN_NO_FAST_ATTN=1` for the regular softmax in Speed.
4. **Residual and normalization.** Speed combines post-normalization, the residual, the next input normalization and the H256 quantizer. On 4,125 rows the combined stage took 0.465 ms versus 0.614 ms separately. Set `XE_IMAGEGEN_NO_QUANT_FUSION=1` to separate the quantizer. A trial that included the output projection itself took 8.25 ms versus 1.69 ms in the BF16 control, so that projection remains separate.
5. **Startup.** Speed repacks on the GPU by default. For local cache experiments, point `XE_IMAGEGEN_PACKED_CACHE` at a private directory (0700) outside the repository. Treat these 170 files as model weights. The loader still verifies the source files, binds each panel to its checkpoint and layout, checks its digest and records hits and misses on the first row. The cache occupied 8.07 GiB. Populating it took 8.92 s in the DiT load stage. Two full hits took 2.05 and 3.03 s versus a median of 1.13 s across three runs without it. Use a multi-image session to amortize startup.

**Shared optimizations**

The gate has already been rounded to BF16 when SwiGLU applies SiLU. A single GPU kernel evaluates the same expression for every possible 16-bit input once, using the same rounding and division settings. Each fused gate/up projection reads the result using the gate bits as an index. The table costs 128 KiB for the session. A GPU test checks every finite BF16 encoding against the original SwiGLU operation with a unit up projection. No extra host transfer is needed.

At 4,125 and 5,149 positions, the Speed gate/up kernel with cooperative scale loads, vector conversion and table lookup saved 13.2% and 13.4% respectively. The Quality kernel with narrower panels and table lookup saved 5.7% and 5.9%. Quality also uses a 256 × 256 BF16 tile and prefetches weight panels in attention output and FFN down for at least 4,096 positions. This saved 2.2–4.6% on those projections in isolation. These are individual kernel timings. The table below measures complete renders.

**Measurements on one Arc Pro B70 at 180 W**

One warm-up and three interleaved repetitions of each case per mode. The table shows medians through PNG for 1024 × 1024, Euler, 12 steps, CFG 1, `ideogram4`. ComfyUI entries come from the earlier saved reference. The earlier W8A8 prototype quantized QKV and FFN gate/up only. Speed also used the split-BF16 XMX text encoder on the structured poster. The other three prompts used the tiled FP32 encoder in both modes.

| Scene | Quality (s) | Earlier prototype (s) | Speed (s) | ComfyUI (s) | Time saved vs. Quality | Throughput gain vs. Quality | SSIM vs. ComfyUI, Quality / Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Portrait | 12.29 | 9.79 | 8.03 | 22.48 | 34.7% | 53.0% | 0.98216 / 0.98381 |
| Structured poster | 14.03 | 11.38 | 9.00 | 24.22 | 35.8% | 55.9% | 0.97390 / 0.92672 |
| Reference edit | 15.37 | 12.35 | 10.33 | 26.29 | 32.8% | 48.7% | 0.99856 / 0.99840 |
| Snapback edit | 15.30 | 12.28 | 10.22 | 25.89 | 33.2% | 49.7% | 0.99996 / 0.99996 |

For a fixed workload, the time saving is `1 − Speed time / Quality time`. The throughput gain is `Quality time / Speed time − 1`. Against the earlier prototype, Speed increased throughput by 19.5–26.4%. The highest tracked device allocation in the warm suite fell from 24.87 GiB to 16.89 GiB. Each native mode produced the same RGB hash in all three trials of each case.

| Fixed-grid suite | Cases | Quality (s) | Speed (s) | ComfyUI (s) | Speed faster than Quality | Median SSIM vs. ComfyUI, Quality / Speed |
|---|---:|---:|---:|---:|---:|---:|
| Prompts and edits | 15 | 141.22 | 94.89 | 287.64 | 15/15 | 0.98895 / 0.98208 |
| Schedulers and structure | 13 | 37.67 | 25.10 | 127.36 | 13/13 | 0.97867 / 0.97192 |
| Advanced inputs | 9 | 22.64 | 15.54 | 78.45 | 9/9 | 0.99370 / 0.98892 |
| Samplers | 45 | 80.71 | 50.45 | 434.46 | 45/45 | 0.95304 / 0.92885 |

Each suite total includes model loading on the first row. These are single runs per case with the same initial noise, solver evaluation grids and denoiser call counts. DPM adaptive is separate. Quality matched the previous native BF16 RGB hashes in all 82 cases. Speed beat the recorded ComfyUI time in 82 of 82, with 0 exact RGB matches to Quality. SSIM against ComfyUI on the lighthouse print with `dpmpp_sde_gpu` at seed 1965 fell from 0.96924 to 0.61478. Inspect text, object placement and stochastic sampler outputs before choosing a final image.

Compared with the immediately preceding build, the shared optimizations saved 2.9–4.7% in Quality and 1.8–3.1% in Speed on the four warm medians. All 218 native renders in the new build matched their respective pre-optimization RGB digests, including the independent adaptive jobs and the reduced-step previews. The extra table increased tracked peak memory by 128 KiB.

**Optional previews**

The same four scenes were also timed in Speed with `--steps 8` or `--steps 6`. These settings change the sampling grid. The time ratios against Quality at 12 steps were 2.16–2.20× and 2.77–2.82× respectively. They are separate from the 12-step performance comparison.

| Scene | Speed 8 (s) | Speed 6 (s) | SSIM vs. Quality 12 at 8 / 6 steps |
|---|---:|---:|---:|
| Portrait | 5.65 | 4.43 | 0.80582 / 0.75727 |
| Structured poster | 6.37 | 5.00 | 0.75744 / 0.78127 |
| Reference edit | 7.12 | 5.51 | 0.99783 / 0.99741 |
| Snapback edit | 7.06 | 5.44 | 0.99989 / 0.99984 |

#### XMX fusion and input reuse

On BMG-G31 the image path borrows four techniques from the text kernels. The model files, prompt processing, sampler and numerical precision stay the same. The changes are confined to the optional image executable and its kernels.

| Text kernel | Adaptation for images |
|---|---|
| [Qwen4 BF16 XMX v2](../kernels/qwen4_ops.cl) | The DiT keeps the 32-channel BF16 weight layout. The text encoder visits all token rows in a 256-channel panel and moves tail handling out of the inner loop. Its default INT8 projections retain FP32 FMA and reduction order. |
| [Qwen4 fused gate and up](../kernels/qwen4_moe_kernels.cl) | Each subgroup computes 64 rows and 16 channels from both dense matrices. It rounds both projections and SiLU at the original BF16 boundaries. Only the SwiGLU product reaches the QKV workspace. The down projection can then reuse the normalized input buffer. |
| [Qwen3 residual RMSNorm](../kernels/qwen3_gdn.cl) | The post-norm, gated residual update and next pre-norm share the rounded residual in registers. The final block ends at the residual. Each new prediction starts with an independent pre-norm. |
| [Xe2 256-wide attention](../kernels/xe2_ops.cl) | Read and rotate adjacent Q/K heads in blocks. For at least 4,096 positions, issue aligned workgroup-local reads and prefetch K and V two tiles ahead. Each query still attends to the entire sequence. The attention scores and online softmax retain their arithmetic order. |

At 4,125 joint positions the two intermediate projection matrices would each hold 4,125 × 12,288 BF16 values. Removing their separate stores and reads avoids about 405.5 MB of logical memory traffic per block. Actual DRAM traffic depends on cache hits. With 34 blocks and 12 model evaluations the block loop issues 3,276 launches, down from 6,936. This count excludes the rest of the pipeline. A timestamp trace of the original standalone block showed only 0.006 ms of idle gaps in 24.469 ms, so launch count alone explains little of the improvement.

For independent controls, set one of `XE_IMAGEGEN_NO_ENC_PANEL=1`, `XE_IMAGEGEN_NO_FUSED_FFN=1`, `XE_IMAGEGEN_NO_FUSED_NORM=1` or `XE_IMAGEGEN_NO_BLOCK_ROPE=1` and start a fresh process. The JSON fields `encoder_panels`, `fused_ffn`, `fused_norm` and `block_rope` describe the selected paths. A reused caption skips encoder computation. The existing `XE_IMAGEGEN_NO_SLM=1` selects the direct attention kernel. Use the previous revision for a complete packed-build comparison. G21 retains the earlier dispatch and has only been checked by offline compilation for this experiment.

#### Optional INT8 QKV

To use the [Qwen4 W8A8 prefill kernel](../kernels/qwen4_i8_tiers.cl) in the 34 diffusion blocks, build the additional module and enable the switch for one `generate` process. The optional GPU test compares rotation, packing and scaled integer products with an independent CPU calculation. Run it on an idle device.

```bash
ONLY_STEMS=qwen4_i8_tiers ./kernels/build_all.sh
cmake --build build --target test_imagegen_layout_gpu -j4
build/test_imagegen_layout_gpu kernels --qkv-w8a8
XE_IMAGEGEN_QKV_INT8=1 build/xe-imagegen generate "$M" kernels "$R/qkv" --prompt 'A blue ceramic teapot in a sunny kitchen' --seed 114
```

Without an explicit mode, the legacy environment variable selects a QKV-only experiment. By default (unset or `0`), ConvRot QKV weights are expanded once into packed BF16. With `1`, the loader repacks the original signed bytes into VNNI order and retains the output scales. Each layer applies the 256-element Hadamard transform to its input, quantizes each token row, computes integer dot products on XMX and rescales to BF16. Other projections, fixed-input fixtures and text serving remain unchanged. Reports identify this mode by `precision=int8_convrot_qkv_w8a8_other_bf16` and `qkv_int8=true`.

On 4,125 captured input rows, the first QKV projection took 3.18 ms including 0.29 ms of input conversion, down from 5.52 ms with packed BF16. Relative L2 error against BF16 was 0.00664. The peak device allocation counter in the warm suite fell by 1.98 GiB. The planner still checks the full BF16 budget. This experiment makes no claim about larger resolutions.

The following medians use the same B70, warm-up, 12-step 1024 × 1024 workload and saved ComfyUI reference as the fused measurements below. Each mode reproduced its own RGB hashes across three timed renders per scene. Switching precision changes the pixels. Inspect fine text, faces and edit boundaries alongside SSIM.

| Case | Fused (s) | INT8 QKV (s) | ComfyUI (s) | Time saved vs. fused | Time saved vs. ComfyUI | INT8 QKV SSIM vs. ComfyUI |
|---|---:|---:|---:|---:|---:|---:|
| Portrait | 12.81 | 11.80 | 22.48 | 7.9% | 47.5% | 0.98256 |
| Structured poster | 14.42 | 13.32 | 24.22 | 7.7% | 45.0% | 0.97239 |
| Reference edit | 16.05 | 14.74 | 26.29 | 8.2% | 43.9% | 0.99850 |
| Snapback edit | 15.91 | 14.72 | 25.89 | 7.5% | 43.2% | 0.99995 |

Across the 82 fixed-grid cases below, INT8 QKV reduced time by 42.9–83.5% relative to the recorded ComfyUI runs. All 82 beat the fused BF16 time in this single pass. None of their RGB hashes matched BF16. For the 15 mixed prompts and edits, totals were 137.27 s with INT8 QKV, 148.98 s with fused BF16 and 287.64 s with ComfyUI. Median SSIM against ComfyUI decreased from 0.98895 to 0.98107. In the 45 sampler cases it decreased from 0.95304 to 0.94187. The largest drop came from the 384 × 384 lighthouse print with `dpmpp_sde_gpu` at seed 1965. SSIM fell from 0.96924 to 0.65442 as the clouds and waves changed. This measures agreement with a specific render. It does not establish a general quality ranking. Keep the default for regression comparisons.

#### Fused build measurements

Intel Arc Pro B70 at 180 W, INT8 ConvRot, 1024 × 1024, batch 1, CFG 1, 12 Euler steps on the Ideogram schedule. Each entry is a median of three timed runs after one warm-up. Times include PNG output and exclude startup, verification and prompt expansion. Both native builds use the same recorded ComfyUI runs.

| Case | Packed (s) | Fused (s) | ComfyUI (s) | Time saved vs. packed | Time saved vs. ComfyUI | Median SSIM vs. ComfyUI |
|---|---:|---:|---:|---:|---:|---:|
| Portrait | 14.18 | 12.81 | 22.48 | 9.6% | 43.0% | 0.98216 |
| Structured poster | 17.31 | 14.42 | 24.22 | 16.6% | 40.4% | 0.97390 |
| Reference edit | 17.41 | 16.05 | 26.29 | 7.8% | 38.9% | 0.99856 |
| Snapback edit | 17.22 | 15.91 | 25.89 | 7.6% | 38.5% | 0.99996 |

All 12 timed renders retained the previous native RGB hashes. ComfyUI produces different pixels. The poster has 386 text tokens. Its median encoder time fell from 2.33 s to 0.74 s, while denoising fell from 14.32 s to 13.00 s. The edits process additional reference positions in every dense block and attention pass. Snapback restores small changes after decoding.

On the four matched-grid suites, the fused build reproduced all 82 packed RGB hashes, token sequences, noise digests, evaluation grids, peak allocation counters and transfer counts. It saved at least 40% against ComfyUI on 79 of 82 cases. Each case ran once per version and the first case includes model loading. The 45 sampler cases share a scene. DPM Adaptive uses a different evaluation grid and is excluded.

| Suite | Images | Packed (s) | Fused (s) | ComfyUI (s) | Time saved vs. ComfyUI |
|---|---:|---:|---:|---:|---:|
| Prompts and edits | 15 | 162.30 | 148.98 | 287.64 | 48.2% |
| Schedulers | 13 | 44.88 | 39.13 | 127.36 | 69.3% |
| Advanced inputs | 9 | 25.37 | 23.36 | 78.45 | 70.2% |
| Samplers | 45 | 89.37 | 83.79 | 434.46 | 80.7% |

#### Packed weight comparison

The checkpoint stays in the published INT8 ConvRot format. On BMG-G31 the loader reconstructs the same BF16 values and writes them once in `[N/32, K/16, 2, 8, 16, 2]` order. Each subgroup reads adjacent pairs of BF16 weights directly from a 32-channel panel. This removes transposing reads from all five projection matrices in each diffusion block. The encoder, VAE and prompt rewriter retain their separate layouts. The device holds one expanded copy. No files are repacked on disk.

For 4,096 or more joint positions the G31 attention kernel shares two banks of keys and values across 16 subgroups in 32 KiB of workgroup memory. Inactive query lanes still participate in the barriers. Small requests and BMG-G21 use the previous attention path. Softmax, the BF16 matrix product sequence and the FP32 reductions keep their original order.

After SHA-256 verification, the image loader checks whether each large transfer is already in the file cache. A buffered read copies a resident range into the same pinned staging banks used by direct I/O. Cold ranges and unsupported probes follow the existing path. Keep checkpoint files immutable throughout a run. As before, preflight verifies a file at read time and does not lock it against later changes. The text service does not enable this cache path.

For a control run set `XE_IMAGEGEN_ROW_MAJOR=1`, `XE_IMAGEGEN_NO_SLM=1` or `XE_IMAGEGEN_DIRECT_UPLOAD=1` independently. Unset the variables to restore defaults. Each result records `packed_dit`, `shared_attention` for the final denoiser call and `cached_upload_bytes` staged from resident pages. To verify the kernels independently on a free Xe2 device, use the same build and kernel directory as above.

```bash
cmake --build build --target test_imagegen_layout_gpu -j4
build/test_imagegen_layout_gpu kernels
```

The test needs no model files. It compares H256 conversion, matrix products, Q/K rotation, attention, fused SwiGLU, both normalization outputs and text projections against their controls, including partial tiles and two random seeds. For image-level validation, run the `warm` workload above and compare its RGB hashes with the same jobs from the earlier build.

Intel Arc Pro B70, 180 W, INT8 ConvRot, 1024 × 1024, batch 1, Euler, Ideogram scheduler, 12 steps, CFG 1. The table shows medians in seconds for three runs per case in the same order after a warm-up. Both native builds use the same saved ComfyUI reference runs. Times cover processing through PNG output and exclude process startup, preflight and Magic Prompt.

| Case | Previous native | Packed native | ComfyUI | Time saved vs. ComfyUI | Median SSIM vs. ComfyUI |
|---|---:|---:|---:|---:|---:|
| Portrait | 18.04 | 14.18 | 22.48 | 36.9% | 0.98216 |
| Structured poster | 21.56 | 17.31 | 24.22 | 28.6% | 0.97390 |
| Reference edit | 22.55 | 17.41 | 26.29 | 33.8% | 0.99856 |
| Snapback edit | 22.27 | 17.22 | 25.89 | 33.5% | 0.99996 |

All 12 timed images matched their previous native RGB hashes. The native and ComfyUI images differ.

For the four matched-grid suites, the packed build reproduced all 82 previous native RGB hashes, evaluation grids, peak allocation counters and transfer counts. Each case was measured once per version against the saved ComfyUI results. The range was 29.5% to 80.6% less time than ComfyUI. The 45 sampler cases reuse one small scene. Use the mixed suite for a broader estimate.

| Suite | Images | Previous native (s) | Packed native (s) | ComfyUI (s) | Time saved vs. ComfyUI |
|---|---:|---:|---:|---:|---:|
| Prompts and edits | 15 | 211.29 | 162.30 | 287.64 | 43.6% |
| Schedulers and layout | 13 | 61.06 | 44.88 | 127.36 | 64.8% |
| Advanced inputs | 9 | 35.94 | 25.37 | 78.45 | 67.7% |
| Sampler sweep | 45 | 118.04 | 89.37 | 434.46 | 79.4% |

To isolate upload time, launch a fresh process for each trial, after the checkpoint pages are warm. Use the packed build for both paths. Run direct, cached, cached, direct, direct, cached in that order. Reproduce the input with this command using a new output directory each time.

```bash
build/xe-imagegen generate "$M" kernels "$R/upload-1" --prompt Sunflower --width 256 --height 256 --steps 2 --seed 187
```

Prefix the direct trials with `XE_IMAGEGEN_DIRECT_UPLOAD=1`. Median DiT loading went from 2.713 to 0.720 s and text encoding including loading went from 2.217 to 0.596 s. Median session time including preflight went from 10.31 to 6.47 s. All six RGB hashes matched. These results depend on file cache residency. They do not predict cold storage latency.

The measurements below describe the earlier implementations.

#### Timing the optimized kernels

The live runner evaluates each time-dependent scale and gate once per step, block and channel. Recorded fixtures still accept raw modulators. Both paths use the same BF16 rounding points. The denoiser uses 128 × 512 XMX workgroup tiles and 16 attention subgroups. The online softmax skips rescaling only when a subgroup vote confirms that all eight maxima stayed fixed. The previous scaling factor in that case was exactly one. The feed-forward output reuses the expired up-projection buffer. The PNG writer uses Paeth and run-length compression. It trades a small increase in file size for faster lossless output.

To recheck numerical consistency, compare `rgb_sha256` for every job with the corresponding earlier native row. PNG file hashes can differ with compression settings. Use a separate output directory for each run. Include fresh calls to both engines for repeatability tests. Keep the four warm cases in identical order to preserve conditioning reuse. Report medians and ranges for each case separately. An exact pixel count complements SSIM, especially for masked edits and small lettering.

#### Optimized fixed-grid results

On the same B70 at 180 W, the default tiled encoder and the updated denoiser retained every earlier native RGB digest across 82 rows and 32 prompts. The comparison reused the original ComfyUI outputs and graph timings. The same pinned inputs, rendered tokens, seeds, initial noise and evaluation schedules were checked. Each case is timed once per version. Distinct from this comparison, the warm repeat experiment runs both engines again.

| Workload | Rows | Original native (s) | Optimized native (s) | ComfyUI (s) | Time saved vs ComfyUI | Median SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Prompts and edits | 15 | 241.54 | 211.29 | 287.64 | 26.5% | 0.989 |
| Schedulers and typography | 13 | 70.91 | 61.06 | 127.36 | 52.1% | 0.979 |
| 384 × 384 sampler sweep | 45 | 125.48 | 118.04 | 434.46 | 72.8% | 0.953 |
| Advanced controls | 9 | 39.61 | 35.94 | 78.45 | 54.2% | 0.994 |

All 82 native rows were faster by 12.3% to 75.4% on the graph-through-PNG timer. None matched every ComfyUI pixel. More than half the rows use the same short prompt at 384 × 384. For the varied 15-row set, native preflight took another 4.75 s, Level Zero setup 0.023 s, and the total session 216.21 s. Individual launches pay the file checks again. These measurements do not guarantee lower latency under other settings or when starting a fresh process for each image.

Per-call cost changes with geometry. In warm Euler cases, the small watch uses 598 text and image positions. The 1024-square cover has 4,125 and the reference edit 5,149, counting the omitted assistant suffix. Self-attention work grows quadratically with that length. The fixed work of model dispatch and weight conversion matters more at small sizes. The reference reports no direct INT8 compute on this setup. The benchmark includes per-node synchronization on the reference side. It does not isolate a causal percentage for any one source of overhead.

The 386-token layout went from 27.01 to 21.71 s versus 24.74 s for the original reference. Text encoding fell from 5.31 to 2.35 s. A separate split-BF16 XMX experiment on an intermediate denoiser took 0.30 s to encode it, changing RGB values. On the 13 scheduler and layout cases that experiment had median SSIM 0.991 versus 0.979 for tiled. The herons fell from 0.962 to 0.934. The exact FP32 sum order remains the default. The lossless PNG path took about 34 ms versus 303 ms for the previous writer on five 1024-square images with 5.4% more bytes in total.

#### Fresh repetitions with warm models

Both engines ran the same `warm.json` workload. The table excludes the first cold cover and gives the median and range of three runs of each 1024-square case with 12 Euler steps, CFG 1 and the model-specific scheduler. The final two columns give median SSIM for corresponding cross-engine pairs and for the three possible pairs of ComfyUI repetitions per case.

| Case | Native seconds | ComfyUI seconds | Time saved | Native vs ComfyUI | ComfyUI vs itself |
|---|---:|---:|---:|---:|---:|
| Portrait | 18.04 [18.02–18.05] | 22.48 [22.37–22.50] | 19.7% | 0.98216 | 0.97910 |
| Structured poster | 21.56 [21.55–21.56] | 24.22 [24.19–24.36] | 11.0% | 0.97390 | 0.95881 |
| Reference edit | 22.55 [22.53–22.81] | 26.29 [26.28–26.66] | 14.2% | 0.99856 | 0.99916 |
| Edit with Snapback | 22.27 [22.26–22.27] | 25.89 [25.89–26.11] | 14.0% | 0.99996 | 0.99997 |

All three native outputs were byte-identical in RGB for each case. ComfyUI produced three distinct RGB digests per case despite matching seeds, initial noise and evaluation schedules. These are measurements of one pinned setup. They do not identify the cause of the variation. The reference image was freshly encoded for the first native edit. The remaining edits reused its VAE latent after an exact check of the input pixels. Both engines could reuse caption conditioning for the Snapback case.

#### Original mixed workload observations

On the B70 at 180 W the original paired mixed run used the same three INT8 ConvRot release components. The native session retained the INT8 text blocks and the BF16-expanded DiT when memory allowed. One timing per case follows. The median of individual speed ratios was 1.083×.

| Case | ComfyUI (s) | Native (s) |
|---|---:|---:|
| Cold models, ORBIT 42 | 26.54 | 24.82 |
| Warm models, new seed | 20.96 | 19.34 |
| New portrait caption | 22.20 | 20.88 |
| Reference edit | 26.42 | 26.38 |
| Reference edit with Snapback | 25.91 | 25.74 |
| **Total for all 15 rows** | **287.64** | **241.54** |

The 16.0% shorter total is specific to this mix of resolutions and solvers. Both edit timings are effectively ties. The native preflight took 10.27 s plus 0.024 s for device setup. Native peak allocation was 24.76 GiB and ComfyUI reported 19.58 GiB allocated. A second native run streaming the encoder used 18.29 GiB and 265.03 s, with identical RGB bytes for every row. The timings predate independent reuse of caption and time projections.

Median SSIM was 0.989 and median pixel MAE 1.09. The lowest SSIM was 0.827 for a Japanese teahouse with a German prompt. Both signs read お茶, with differences in roof and lantern detail. The plain concert-poster prompt produced a duplicated NACHTZUG heading in the native run. Both backends rendered BERLIN 22:15. Both changed the orange circle to green. The native edit preserved 97.08% of complete source RGB pixels with Snapback, compared with about 0.017% before it. This preservation measure alone would also reward an edit that did nothing, so inspect the target region.

#### Scheduler and layout observations

The 13 extra pairs took 127.36 s in ComfyUI and 70.91 s natively. Twelve of the native cases were faster, with a large share of the difference from the smaller 384 × 384 images. Median SSIM was 0.979 and median MAE was 2.24. At 1024 × 1024, the 386-token structured poster took 27.01 s natively versus 24.74 s in ComfyUI. Both posters displayed NACHTZUG and BERLIN 22:15 once each. The separate ticket also showed NACHTZUG correctly. Both engines produced multiple bicycles in the SGM case. The Karras pocket watch and exponential cat at 384 × 384 and eight Euler steps were unusable in both engines, despite SSIM values above 0.99. Keep them in the comparison. Start with `ideogram4` for general use.

#### Sampler observations

The 45-row fixed-grid sweep took 434.46 s in the reference and 125.48 s natively (3.46×). The small 384 × 384 images, eight intervals and 44 consecutive caption cache hits make this a distinct workload. Extrapolating the ratio to a single 1024 × 1024 request would overstate the improvement. The final native preflight took 4.83 s with the encoder and DiT file hashes verified concurrently. The sweep had median SSIM 0.953 and median MAE 5.46. Euler and Heun both exceeded 0.99 SSIM. On SA Solver PECE the boat moved, and on exponential Heun SDE the wave and sky details changed substantially (SSIM 0.750). DPM++ 2S ancestral CFG++ did not render a recognizable lighthouse in either implementation. DEIS, LMS and IPNDM-V also gave visibly degraded results at this setting.

The first sweep exposed a unit-guidance difference in `cfgpp_ud10_ab`. The pinned history solver allows the reference to skip the negative forward call and uses the positive prediction for the missing branch. After the correction, the native run used eight calls instead of 16 and SSIM rose from 0.771 to 0.990. The other 44 native RGB digests stayed identical across the two sweeps. Use [the separate adaptive job](../tools/imagegen/adaptive.json) to check DPM adaptive. Compare its initial grid, token IDs and noise digest, then inspect the resulting call counts and PNGs independently. The fixed-grid comparator deliberately refuses diverging evaluation grids. On the separate 256 × 256 teacup test both solvers made 30 calls. The initial conditions matched. Intermediate sigmas differed, with 0.998 final RGB SSIM. A cold graph took 10.49 s natively and 27.31 s in the reference.

#### Advanced inputs

The additional nine pairs took 78.45 s in ComfyUI and 39.61 s natively, at median SSIM 0.994. The first generated a non-square 528 × 400 image with seed 18446744073709551615. The two-reference input retained both distinct books (SSIM 0.994). The DDIM test used the red channel of the original cover for both latent masking and the Snapback exception region with shade matching disabled (8.19 s reference, 8.05 s native, SSIM 0.999). Two consecutive invocations of DPM++ 2M SDE GPU reproduced RGB bytes within each implementation. With the Ideogram scheduler and matching seeds, the previously failed pocket watch and cat were recognizable in both outputs. These were nine individual observations, including a deliberate repeat.

#### Prompt expansion and editing

The first hardware test of Magic Prompt repeated a phrase until the token limit. The language model now uses 64 rotary frequency pairs per head in both Qwen paths, with the three visual coordinates interleaved as in Qwen3-VL. A greedy native rerun at 1024 × 1024 produced two 361-token passes in 37.87 s including verification and load. The expanded cover included the unrequested subtitle A NOVEL. The one-image edit produced 248 tokens in 22.76 s and successfully changed the orange circle to green. These times cover expansion only. The reference node measured 435.80 s and 161.91 s for the same two requests after a 440 s external timeout cut the first attempt short during generation. These reference times exclude process and model setup. The node also added A NOVEL and generated a different caption (355 text tokens versus 362). Direct structured prompts are preferable for fixed lettering. Test the final image even if the intermediate caption parsed successfully.

### Fixed regression inputs and capture

Use an isolated Python environment and an unmodified [ComfyUI checkout at 35415aed](https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd). The tested stack used Python 3.12.15, torch 2.15.0+xpu, transformers 5.23.0, comfy-kitchen 0.2.43, safetensors 0.8.0 and Pillow 13.0.0. Install the requirements for that checkout with the XPU torch build. Expose one device. The reference invokes the graph's built-in nodes directly, offline, with custom nodes disabled.

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:0
P=../reference/.venv/bin/python
C=../reference/ComfyUI
R=$(mktemp -d ../runs/ideogram.XXXXXXXX)
T=tools/imagegen
"$P" "$T/comfy_reference.py" inputs --comfy "$C" --precision int8_convrot --out "$R/inputs"
"$P" "$T/comfy_reference.py" capture --comfy "$C" --manifest "$M" --out "$R/capture"
build/xe-imagegen block "$R/capture/block0.safetensors" kernels 10
build/xe-imagegen validate "$M" "$R/inputs" kernels "$R/check" "$R/capture"
```

The CPU input pack is model-free. The capture contains restricted model-derived arrays. It records text features, first-block weights, positions, rotary tables, all timestep modulations, noise, velocities, intermediate latents, decoder input, pre-clamp RGB and PNG. Keep capture overhead out of timing runs.

The block command warms up once, synchronizes each sample and writes JSON on the final line. It requires relative L2 ≤ 0.02 and cosine ≥ 0.9998. Append `--replay` for a recorded list. The standalone `denoise MANIFEST CAPTURE_DIR KERNEL_DIR NEW_DIR` diagnostic imports projected text, rotary values and modulations. Its packed FP32 latent can be decoded with `decode_reference.py`. Those partial runs do not establish end-to-end performance.

The `validate` command runs the native path and compares against the capture. It also decodes the frozen reference latent separately into `decoder-only.png`. Regression limits for this fixture are relative L2 below 0.01 for the tapped encoder tensor and sampled dequantized rows, 0.02 for caption and timestep projections, 0.25 for final latent and 0.05 for the isolated pre-clamp decoder. The final latent limit is a coarse local guard calibrated during bring-up. Inspect lettering and objects separately.

### Historical fixed-input runs

Once the input pack exists, `render` and `bench` use neither Python nor the capture. Use the same models, driver and power profile for both backends. Run the commands sequentially.

```bash
build/xe-imagegen render "$M" "$R/inputs" kernels "$R/one"
"$P" "$T/comfy_reference.py" bench --comfy "$C" --manifest "$M" --out "$R/comfy" --repeats 2 --keep-models
build/xe-imagegen bench "$M" "$R/inputs" kernels "$R/native"
"$P" "$T/compare_runs.py" "$R/comfy" "$R/native" "$R/inputs" > "$R/comparison.json"
```

Both benches use orange 42, orange 43, green 43, green 44 and orange 44 in order. Only the immediately preceding caption qualifies for conditioning reuse. Retaining ComfyUI model handles lets its memory manager choose residency. Without `--keep-models` the reference frees the encoder after each caption and unloads all models on a caption change. That staged mode is useful on smaller hosts and has a substantially different cost.

The reports include individual wall times through PNG and device placements. Cold means no live model handles. Both timers exclude interpreter or device startup, the preflight hashes and OS cache purges. Native input preparation is outside timing. ComfyUI tokenizes when the caption changes and builds noise in the sampler. This is a fixed-input comparison. The free-prompt comparison above includes native tokenization and noise generation.

## Fixed-input execution and memory

- The text-only encoder streams Qwen3-VL matrices through shared scratch. It rotates FP32 activations against H256 INT8 codes and saves 13 unnormalized hidden states in token, hidden, tap order. It reads no vision tower or LM head.
- The caption projection, sinusoidal timestep MLP and all modulation vectors run once on a caption change. The 170 large block matrices are expanded to BF16 at load time. The 34 blocks then stay resident for 12 steps. Noncausal 256-wide attention uses online softmax and XMX. QKV storage doubles as the SwiGLU workspace.
- The decoder uses BF16 convolutions, full-frame GroupNorm statistics, bounded convolution tiles and query batches for the 128² attention. The CPU handles latent layout and inverse normalization, clamps RGB and writes a lossless PNG.
- The runner counts explicit Level Zero transfers. A warm seed must upload exactly 3 MiB, comprising FP32 initial latent and BF16 decoder input. Any host upload in the 12-step loop fails the run. The native peak counts requested device allocation bytes, excluding driver overhead. PyTorch reports its own allocator's allocated and reserved peaks.

## Historical fixed-input measurements

One Arc Pro B70, 180 W profile, driver 1.17.39758, ocloc 26.35.39758. The first paired run used the same INT8 ConvRot storage on both sides. ComfyUI reported FP32 encoder activations, BF16 DiT and decoder outputs, and PyTorch attention on XPU. It reported no INT8 compute support. These results do not compare against an original BF16 checkpoint.

| Through PNG | Cases | ComfyUI, median [range] in seconds | Native, median [range] in seconds | Median reduction |
|---|---:|---:|---:|---:|
| Cold models | 1 | 26.44 | 22.34 | 15.5% |
| Same caption, new seed | 2 | 21.20 [21.02–21.38] | 19.25 [19.09–19.42] | 9.2% |
| Changed caption | 2 | 21.80 [21.72–21.87] | 20.92 [20.71–21.13] | 4.0% |

The cold native case took another 8.85 s for preflight and 0.028 s for Level Zero setup. Native peak allocations were 18.08 GiB. ComfyUI peaked at 19.58 GiB allocated. A staged ComfyUI run took 40.40 s cold and 39.02 s on a caption change, showing how much cache policy can affect this measurement.

All five pairs showed the requested title and circle color. Differences in font weight, edges and texture remain. RGB8 mean absolute error ranged from 0.19 to 1.06 levels and PSNR from 29.57 to 54.18 dB. The native decoder alone scored 56.09 dB on the captured latent. The first block's relative L2 was 0.000581 and the complete native seed-42 latent's was 0.06296 against the instrumented capture. Different ComfyUI runs also gave different RGB hashes for the same graph. The small test set supports a local performance observation only.

### GPU-free regression checks

```bash
tests=$(python3 -c 'from pathlib import Path; print(",".join(p.stem for p in Path("tests").glob("test_imagegen_*") if p.suffix in [".cpp",".py"]))')
python3 tests/cpu_suites.py --only "$tests" --jobs 3
python3 tests/test_kernel_manifest.py
python3 tests/audit_static.py
```
