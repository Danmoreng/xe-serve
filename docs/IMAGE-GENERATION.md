# Image generation on Intel Arc with xe-serve

**Engineering proposal · 12 December 2026**

> The [subsequent B70 experiment](IMAGEGEN-EXPERIMENT.md) documents the optional offline implementation and its tests. The original study below describes the starting revision.

Reviewed [xe-serve 0.14.1](../src/version.hpp) at `7673686f5c70` with kernel pack `v0.14.0`. The proposed xe-serve image commands, routes and kernels are unimplemented. Evidence comes from the source tree, upstream projects and a read-only review of a working single-B70 ComfyUI deployment. No weights were downloaded and no new GPU tests were run.

## Recommendation

**Build Ideogram 4.6 Dev first, with native OpenCL C kernels dispatched through Level Zero.** Encode the prompt once, keep the dense diffusion transformer (DiT) on the GPU through all 12 passes and make room for the decoder only after the final update. Give this optional path its own model manifest, queue and memory budget. Keep the existing chat path unchanged.

**What the B70 data changes.** H3 Image already runs on one card with a pruned INT8 transformer and a separately loaded 4-bit text encoder. At roughly 4 MP, 49 historical jobs spent a median **60.79 seconds loading the two models** and **24 seconds sampling**. Start with phase scheduling, conditioning reuse and keeping the transformer resident across jobs. [See the measured workflow and its limits](#how-h3-image-already-runs-on-one-b70).

| Decision | Recommendation | Reason |
|---|---|---|
| First C++ model | **Ideogram 4.6 Dev**, text-to-image, 1024 × 1024, one image, 12 steps, explicit prompt | Smaller transformer, documented pipeline, real C++ implementation. Editing and prompt expansion can be tested independently. |
| First hardware | One dedicated 32 GB Arc Pro B70 or B65, then a 24 GB B60 | Gives room to isolate implementation errors from offload behavior. Treat every fit as unverified until measured on that card. |
| Execution | Reuse the xe-serve compiler, Level Zero runtime and XMX kernels where shapes match. Use ComfyUI for workflow comparisons and stable-diffusion.cpp for an optional external baseline. | Direct control of weight layout, transfer boundaries, scratch and scheduling is the main reason to build this in xe-serve. Neither Vulkan nor SYCL is a product dependency. |
| Weight choice | BF16 reference on the B70, then group-128 INT8 with BF16 activations. Test XeBit4 on the feed-forward layers only after measuring INT8. | Full precision makes errors easier to isolate. The existing XeBit4.9 recipe depends on routed experts which this denoiser lacks. |
| Open development fixture | Distilled FLUX.2 klein 4B with separately checked Apache-2.0 components | A smaller test case for public examples or CI machines that cannot use gated models. Do not spend a native port on it just to test HTTP. |
| MiniMax-H3-Image | Keep a separate, rights-dependent implementation track | The pruned workflow is demonstrated on one B70. The public license excludes several territories. Confirm model rights and exact encoder compatibility separately. |
| Coexistence with text | Start image-only or on a different physical GPU. Gate same-card operation on explicit admission and latency tests. | A second process isolates crashes. Its VRAM and compute still compete with text on the same GPU. |

**What fits on a B70?** In the [planning model](#how-many-megapixels-fit), a staged BF16 job reaches the model ceiling of **4096 × 4096 (16.78 MP)**. The full-frame decoder would then need 27.16 GiB including reserves. At 2048² it needs only 9.16 GiB, so even the BF16 DiT can stay in memory for another seed. These are engineering estimates. No Ideogram resolution has been qualified here on Arc.

[Model access](#model-access-and-deployment) · [B70 case study](#how-h3-image-already-runs-on-one-b70) · [Upstream choices](#which-implementation-to-follow) · [Native experiment](#first-arc-experiment) · [Model details](#what-the-models-actually-compute) · [Weight lifetimes](#ideogram-weight-lifetimes) · [Megapixels](#how-many-megapixels-fit) · [Formats](#native-weight-formats) · [Integration](#integration-with-xe-serve) · [Native port](#native-level-zero-port) · [Roadmap](#implementation-roadmap) · [Validation](#verification-and-release-criteria)

## Model access and deployment

Treat model rights, runtime source licenses and hardware capability as three separate checks. The following is an engineering reading of the terms reviewed on the research date. Recheck the relevant agreement before use, redistribution or third-party access.

- **Ideogram 4.6 Dev** is the downloadable release from 9 December. The hosted 4.6 Precise Edit product includes additional processing. Its results are unsuitable as exact reference images for Dev. The inference repository uses Apache-2.0. The gated weights have [their own agreement, especially §§1–4](https://ideogram.ai/legal/ideogram-4-6-non-commercial-model-agreement/). It covers non-commercial uses including private non-production evaluation and allows certain commercial uses below US$1 million in annual revenue, with affiliate, employer and client conditions. The small-business grant excludes a commercial third-party model service, including programmatic access, without separate written terms. The [publisher FAQ](https://ideogram.ai/models/4.6-dev/) advises contacting Ideogram for API or hosted offerings. Distinguish an operator's local client from exposing the model to customers. Check redistribution notices, content controls, oversight, preservation of protections and required disclosures.
- **MiniMax-H3-Image** is the six-step still-image checkpoint. The [community agreement, §§I–V and Exhibit A](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) excludes the EU, UK, US and Republic of Korea. This matters for **Germany**. Section V.4 also covers outputs and results. Where the territorial grant does apply, third-party hosting or annualized revenue above US$1 million including applicable affiliates triggers separate prior authorization. Do not plan H3 downloads, validation fixtures, output sharing or deployment in an excluded territory under this grant. Obtain appropriate rights first. A converted or pruned checkpoint does not remove this issue.
- **For portable tests**, the published [distilled FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [FLUX.2 small decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) each list Apache-2.0. Check the actual artifacts and notices. The [C++ model guide](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/models/flux2.md) supports this decoder alternative. Use the four-step distilled preset at guidance 1. The Base and 9B variants have different contracts. Use this fixture to test integration only. Assess Ideogram quality and fit separately.

Distribute code and a validated manifest schema. Leave weights, license acceptance and model selection to the operator. Keep native serving offline. Screening requirements belong in the deployment plan. For example, [Ideogram documents optional Hive screening](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/docs/safety.md). An external moderation service changes the privacy boundary for prompts and images and needs explicit configuration and consent. Do not silently upload inputs, outputs, benchmarks or fixtures.

## How H3 Image already runs on one B70

**The existing single-card deployment is the most useful hardware reference for this project.** A read-only review of the configured workflow, launch settings and historical service journal confirms successful H3 Image inference on one Arc Pro B70. No service was started or reconfigured, and no new images were generated. This case documents the installed workflow and timing evidence. The licensing considerations above still apply.

### What keeps the footprint down

The application constructs its API graph in `makeGraph` in `recipe.mjs`. Its saved starter workflow mentions an older W4 model, and a W4A8 file is present on disk. **The generation code selects INT8.** The logged model load sizes also match that selection. Reading only the template or listing the model directory would have led to the wrong conclusion.

| Stage | Actual artifact selected | File size in GiB | ComfyUI full-load report |
|---|---|---:|---:|
| Text and reference conditioning | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 14.61 | 14,960.20 MB |
| Six denoising steps | `minimax_h3_image_pruned_int8_convrot.safetensors` | 19.54 | 20,000.40 MB |
| Pixel decoding | `minimax_h3_image_vae_fp16.safetensors` | 1.09 | 1,114.23 MB |

These three files total **35.24 GiB**. ComfyUI reports 32,656 MB total device memory and about 29,789 MB usable during these loads. The largest reported model load is about 20,000 MB. The encoder has already been released at that point. Each component can load fully during its phase. The messages describe model residency. Measuring peak VRAM including activations requires additional instrumentation.

The reviewed installation uses ComfyUI 0.45.0 at `dc9ffe6adde2`, PyTorch 2.15.0+xpu, one Level Zero device, PyTorch attention and the normal VRAM mode. The service reserves 2 GB of VRAM and disables pinned memory, asynchronous offload and the normal intermediate node cache. A 24 GiB host memory limit, 22 GiB high watermark and no service swap also constrain staging. These choices favor bounded RAM. They merit a controlled comparison before adopting them as native defaults.

### Trace of one request

1. **Admission.** The launcher refuses to start while the configured text service owns the card. The job controller serializes submissions, checks for an empty ComfyUI queue and monitors available host RAM. Its explicit free-and-restart logic is used around separate prompt expansion work. Ordinary rendering relies on the low-RAM encoder node and ComfyUI model management.
2. **Conditioning.** [MiniMaxH3XImageEncodeLowRAM](https://github.com/Rinne414/ComfyUI-MiniMaxH3-Tools/blob/6fd50255dc08/image_encode.py) owns the encoder for one call. On a miss it frees other loaded models, disables pinning, loads the MiniMax encoder, encodes the prompt and optional pictures, then unloads the encoder and its clones. It clears prefetch and cast buffers and releases cached allocations before the sampler needs the transformer.
3. **Reuse.** The node has its own [disk cache](https://github.com/Rinne414/ComfyUI-MiniMaxH3-Tools/blob/6fd50255dc08/image_cache.py), independent of the disabled node cache. A hit returns conditioning without loading the encoder. Its key covers format, prompt, encoder file identity, VAE identity and ordered reference pixels. A seed change alone can reuse conditioning. The encoder's fixed size placeholder does not select the render size. A separate size node constructs the latent. For a server, strengthen model identity to content digests and add retention and access controls. The existing cache can store prompt metadata.
4. **Denoising.** `UNETLoader` is the generic loader for this DiT. The graph uses six Euler steps, guidance 1, full denoise and the `simple` scheduler. That name is misleading in isolation. [MiniMaxH3ImageModelSampling](https://github.com/Comfy-Org/ComfyUI/blob/dc9ffe6adde2/comfy/ldm/minimax/sampling.py) maps step indices to the model's PDD sigma grid. Reproduce the resulting values and head selection.
5. **Decode and save.** The standard VAE node invokes the [H3 image decoder](https://github.com/Comfy-Org/ComfyUI/blob/dc9ffe6adde2/comfy/ldm/minimax/vae.py), which has internal tiling enabled by default. The application saves the native render, then uses Lanczos for a separate preview. A preview's dimensions would misstate the sampling workload.

**Quantized storage and arithmetic differ here.** The service reports both NVFP4 and tensorwise INT8 among the emulated operations. At this revision, [ComfyUI's device checks](https://github.com/Comfy-Org/ComfyUI/blob/dc9ffe6adde2/comfy/model_management.py) exclude these optimized paths on XPU. [The mixed-precision operator code](https://github.com/Comfy-Org/ComfyUI/blob/dc9ffe6adde2/comfy/ops.py) can dequantize weights for floating-point matrix multiplication. The logs show FP16 encoder compute settings and BF16 transformer casting. Compressed weights save capacity even when the arithmetic uses a wider type. This is GPU execution. It does not establish native NVFP4 or INT8 dot-product throughput.

### Where the time goes

These are **historical application timings**, collected between 15 November and 9 December 2026 on the single B70 configuration above. Of 104 completed records matching the pruned transformer load in the reviewed journal window, 75 had the full encoder → DiT → VAE load sequence, complete stage timings and one matching native PNG timestamp within five seconds. Dimensions came from PNG headers. No prompt or image content was needed. The remaining records include other load orders, jobs without an encoder load and cases without an unambiguous size match.

Times are seconds per graph. A load interval runs from the model request log line to the corresponding full-load line. Sampling uses the completed six-step progress timer, rounded by the logger. Total time is ComfyUI's reported execution time, excluding external queue wait. Values are independent medians, so columns need not sum to the total. Prompt, seed, background activity and page-cache state were uncontrolled. Shape matches are timestamp-based. Use these observations to investigate the application. Controlled benchmarks are still required for comparisons.

| Native pixels | Jobs | Encoder load | DiT load | Six steps | Total median | Total range |
|---|---:|---:|---:|---:|---:|---:|
| 1536 × 1024 | 16 | 41.1 | 83.9 | 14 | 165.9 | 88.2–233.4 |
| 2496 × 1664 | 25 | 18.1 | 43.0 | 24 | 103.3 | 97.2–276.6 |
| 1664 × 2496 | 9 | 16.5 | 42.4 | 24 | 102.1 | 98.0–196.2 |
| 2048 × 2048 | 15 | 17.8 | 46.4 | 24 | 111.2 | 98.7–213.4 |
| 3552 × 2368 | 7 | 16.5 | 43.5 | 42 | 124.7 | 121.7–193.5 |
| 4992 × 3328 | 3 | 16.3 | 42.2 | 91 | 173.0 | 170.5–174.0 |

**The 49 jobs around 4 MP are the most useful starting point.** Median total time was **104.82 s**, with **60.79 s** for the sum of the two model-load intervals and **24 s** for the six sampling steps. The median per-job load share was 60.7%. On the latest day in the sample, eight such jobs had a median total of 181.93 s and median combined load time of 133.73 s, while sampling stayed at 23–24 s. The smaller quick preset can take longer overall because its observed load times were higher. At the largest size the six steps become the dominant cost, based on only three observations.

The checkpoint files reside on a SATA SSD. Loading a 20.98 GB transformer in 42–84 s corresponds to approximately 250–500 MB/s of effective staging throughput. That is consistent with a storage bottleneck. The intervals include other work such as memory reclamation, faults, copying and conversion. They cannot isolate disk bandwidth or establish a PCIe problem. Three additional 2496 × 1664 records without a logged encoder load completed in 55–72 s, consistent with conditioning reuse. They still spent 25–41 s loading the DiT. A cache-hit counter would establish the cause.

### How this changes the implementation priority

1. **Reproduce the memory lifecycle first.** Give the image worker exclusive device ownership and distinct encoder, DiT and decoder lifetimes. Add separate timers for reading, CPU conversion, host-to-device copy, wait, encoder execution, transformer execution, decode and output. Record actual device peak, host RSS, file-backed memory and page faults alongside useful bytes read.
2. **Test repeated seeds before faster kernels.** Compare a cold prompt, the same prompt with a new seed, a changed prompt and a return to the first prompt. Cache the conditioning, keep the DiT resident across hits and keep the small decoder only when the measured budget permits. Check that the selected backend actually retains the transformer after decoding. A persistent process alone does not ensure this.
3. **Measure distinct-prompt throughput.** For queued jobs, encode a bounded group of prompts, release the encoder once, load the DiT once and render the group sequentially. This amortizes staging without multiplying activation memory. Bound queue delay and conditioning bytes. Compare storage placement on faster local media and bounded double-buffered uploads independently. More pinned host memory could increase pressure under the existing RAM limit.
4. **Then evaluate native arithmetic.** Halving a 24 s sampler saves about 12 s on that example. Eliminating a recurring 43 s transformer load would save more. Neither is a measured improvement. At approximately 16 MP the balance changes, so repeat the analysis there before prioritizing kernels.
5. **Preserve an exact workflow baseline.** The [C++ H3 guide](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/models/minimax_h3_image.md) documents a matching H3 encoder, including a GGUF example. Confirm support for the exact NVFP4/AWQ encoder separately. A Q4_K_M encoder changes the comparison. If a local bridge is needed for an authorized deployment, adapt the fixed ComfyUI graph behind the image interface first. Keep it explicitly external and optional while the C++ backend is qualified.

## Which implementation to follow

**Follow the original model for the math, ComfyUI for component lifetimes and stable-diffusion.cpp for C++ interoperability.** Use xe-serve's own submission and memory code for the product.

| Source | What to reuse or study | Where to draw the boundary |
|---|---|---|
| [stable-diffusion.cpp release 626a336](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1223-626a336), [MIT](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/LICENSE) | C API, context lifetime, split component loading, quantized formats, placement, samplers, progress, cancellation. [Ideogram 4.6 landed upstream](https://github.com/leejet/stable-diffusion.cpp/pull/2565) and [H3 Image has its own recipe](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/models/minimax_h3_image.md). | Fastest path to a Python-free prototype. Its ggml backends have their own allocators and kernels. They do not inherit xe-serve's XMX implementation, graph cache, spill checks or memory accounting. |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [model registry](https://github.com/Comfy-Org/ComfyUI/blob/35415ae/comfy/supported_models.py) | Exact component combinations, conditioning, latent packing, edits, memory-saving variants, reproducible workflows. Native model classes exist for both releases. [Arc uses PyTorch XPU](https://docs.comfy.org/installation/system_requirements). | Excellent independent comparison. Embedding the runtime would introduce Python, PyTorch and a node execution environment. Keep GPL-3.0 source outside the Apache-2.0 tree unless licensing is resolved. Reimplement from specifications and compatible sources. |
| [Ideogram reference](https://github.com/ideogram-oss/ideogram4.6/tree/8d4685d), [Diffusers Ideogram](https://huggingface.co/docs/diffusers/main/en/api/pipelines/ideogram4_6), [Diffusers H3 Image](https://huggingface.co/docs/diffusers/main/en/api/pipelines/minimax_h3_image) | Tensor layouts, masks, time conventions, latent statistics and intermediate values. Use offline to produce authorized test vectors. | Freeze revision, weights, precision and scheduler. Even two correct libraries may expose opposite time conventions or different defaults. |
| [Intel's H3 Image implementation notes](https://www.intel.com/content/www/us/en/developer/articles/community/arc-pro-b70-provides-day-0-support-for-minimax-h3.html) and [SGLang cookbook](https://github.com/sgl-project/sglang/blob/ef61589/docs/cookbook/diffusion/MiniMax/MiniMax-H3-Image.mdx) | Evidence for Xe2, phase scheduling, indexed adaptive normalization, gated residual fusion, timestep precomputation and tile parallelism. | Intel's documented run used **eight B70s**, 8-way tensor parallelism for encoder and transformer, tile-parallel VAE, 6272 × 2688, six steps. It establishes feasibility on that stack. The article describes a single-card quantized solution as future work. The separate ComfyUI deployment above already demonstrates a different single-card path. |
| [OpenVINO GenAI](https://openvinotoolkit.github.io/openvino.genai/docs/supported-models/) and [oneDNN Graph SDPA](https://uxlfoundation.github.io/oneDNN/dev_guide_graph_sdpa.html) | OpenVINO offers a C++ alternative for listed image families. oneDNN documents optimized XMX attention for compatible BF16/FP16 graphs with FP32 intermediates. Use it as an operator comparison for head widths 128 and 256. | I found no listed ready-made OpenVINO GenAI pipeline for either exact target. A custom export entails its own weight conversion and validation. Verify graph fusion, copies and fallback on device. Keep these libraries optional. |

### How to use ComfyUI productively

Start with the official [Ideogram workflows](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) and [H3 Image workflows](https://docs.comfy.org/tutorials/image/minimax/minimax-h3-image). Save the exact model hashes, node versions, prompt after any rewrite, seed, sampler, internal dimensions, reference order and decoder settings. Export the graph in API format if automating comparisons. The [ComfyUI server](https://docs.comfy.org/development/comfyui-server/comms_routes) queues a graph through `/prompt`, reports progress on `/ws` and exposes results through history and view routes.

A developer can use that server separately, with a fixed graph, before any engine changes. A future ComfyUI client node could call the xe-serve image endpoint and return an image tensor. That preserves the user's graph editor without requiring the engine to implement arbitrary nodes, custom Python code, workflow storage or a second queue protocol.

## First Arc experiment

Start with a frozen **Ideogram 4.6 Dev 1024²** case. Capture a real prompt's projected rows, positions, one noisy latent, the 13 grid values and expected intermediate tensors offline. Use the existing Level Zero runtime to execute one BF16 block, then a 34-block pass and 12 updates. Compare a CPU reference, the vendor pipeline and the new kernels with identical inputs. Count large weight uploads between the beginning of step 1 and the end of step 12. The target on a B70 is **zero**. This harness can prove both correctness and residency before the native encoder and decoder are ready.

### Why use OpenCL C and Level Zero

| Choice | Where it helps | Decision for this engine |
|---|---|---|
| OpenCL C → ocloc → Level Zero | [The existing build](../kernels/build_all.sh) produces ahead-of-time device modules. [L0Runtime](../src/l0_runtime.hpp) owns allocations, copies, dispatch and synchronization. The [kernel inventory](#kernel-and-runtime-inventory) includes reusable XMX projections. | Production path. Keep one allocator and one submission model. Use XMX for large matrix tiles and ordinary vector kernels for reductions, layout changes and Euler updates. No OpenCL host runtime is required by this design. |
| stable-diffusion.cpp with Vulkan | Short route to an independent C++ image with official ConvRot weights. | Useful external control. The shader kernels, device selection, memory allocator and tuning belong to that stack. Shipping it would require separate memory accounting and compatibility testing. |
| stable-diffusion.cpp with SYCL | Intel compiler and library ecosystem, convenient for running an existing ggml implementation and comparing kernels. | Optional second control if a result changes the decision. Even when SYCL uses Level Zero underneath, its queues, allocations, graph lifetime and tensor layout require explicit integration. |

There is no speed ranking implied by the API names. Compare the same BF16 tensors and dimensions at the operator level. For whole images also report quality, cold and warm latency, bytes moved, CPU fallbacks and peak allocated memory. An efficient external implementation can outperform a first custom kernel. Keep the higher engineering cost of native attention and VAE convolution in the plan.

### Optional external comparison

This comparison can run independently of the native work. Use a dedicated test card, no resident LLM, local authorized files, and separate build directories. The following is an **untested Linux pilot for upstream sd-cli**, based on the [build guide](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/build.md), [backend guide](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/guides/backend.md) and [4.6 recipe](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/models/ideogram4.md). Run it in a separate checkout. Use the compiler environment and Vulkan SDK required by each build.

```bash
git clone https://github.com/leejet/stable-diffusion.cpp.git
cd stable-diffusion.cpp
git checkout --detach 626a3362a5aa873751ce44001e6c683cefe8e01d
git submodule update --init --recursive
git submodule status --recursive

cmake -S . -B build-vk -DCMAKE_BUILD_TYPE=Release -DSD_VULKAN=ON
cmake --build build-vk --target sd-cli --parallel
build-vk/bin/sd-cli --list-devices

# Separate shell with Intel oneAPI enabled
cmake -S . -B build-sycl -DCMAKE_BUILD_TYPE=Release -DSD_SYCL=ON \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
cmake --build build-sycl --target sd-cli --parallel
build-sycl/bin/sd-cli --list-devices
```

Set `ARC` to the verified discrete Vulkan device name from that build. Set `DIT` to the [official 4.6 INT8 ConvRot file](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/main/diffusion_models), `ENC` to the [matching Qwen3-VL-8B-Instruct Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF/tree/main) and `VAE` to the decoder file from the [4.6 Dev repository](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev). Use a fresh output directory.

```bash
build-vk/bin/sd-cli --backend "${ARC:?}" \
  --diffusion-model "${DIT:?}" --llm "${ENC:?}" --vae "${VAE:?}" \
  -p 'A navy book cover with the title "ORBIT 42" in white, one orange circle below' \
  -W 1024 -H 1024 --steps 12 --cfg-scale 1.0 -s 42 -o arc-ideogram.png
```

1. **Use Vulkan for the external ConvRot run.** The [operator contract](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/guides/int8_convrot.md) documents H64/H256 rotations, widths divisible by 64 and integer dot-product support. Some operations fall back to CPU. Use the project's patched ggml. Its upstream-only ggml build rejects these files. The project's OpenCL build instructions target Adreno.
2. **Compare like with like.** Repeat with a [4.6 GGUF](https://huggingface.co/leejet/Ideogram-4.6-dev-GGUF) or supported BF16 transformer on both Vulkan and SYCL, with the same encoder, VAE and placement. Enumerate names separately. Record the runtime and parameter devices for every component and observed CPU work. A SYCL build alone says nothing about an optimized ConvRot kernel.
3. **Repeat with controlled residency.** The backend flag selects execution. The parameter backend controls storage. Auto-fit can move components to a second device. Constrain visibility or use explicit placement and verify logs. Explicit parameter placement disables auto-fit. Run a separately labeled CPU-offload experiment if needed. Measure total device memory independently of the library budget.
4. **Validate the whole pipeline.** Inspect the final pixels, lettering, repeated renders, memory after cancellation and VAE decode. A [historical multi-GPU SYCL issue](https://github.com/leejet/stable-diffusion.cpp/issues/1556) reports a range error on a different FLUX model. It warrants a regression case, without establishing a bug in either target. If both builds fail, isolate encoder, transformer and decoder placement, then compare with ComfyUI XPU or the authorized reference before porting code.

The [upstream server](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/examples/server/api.md) already supports generation, editing and asynchronous jobs. It is useful for a local transport experiment. Its image route accepts native extensions inside prompt text and has its own set of supported fields. Use a typed adapter for product traffic. Never pass an arbitrary workflow, inline backend directives or caller-selected paths through the public API.

## What the models actually compute

Both models use a flow-matching diffusion transformer (DiT). A text encoder supplies hidden states. A random latent image is updated by repeated full-sequence transformer passes. A variational autoencoder (VAE) decoder turns the final latent into pixels. Classifier-free guidance (CFG) would also run an unconditional prediction. Neither reference preset needs that second pass.

```text
prompt → optional rewrite → text encoder → projection ─────────┐
references → optional VAE and model-specific conditioning ─────┼─► packed inputs
seed → reproducible latent noise ──────────────────────────────┘          │
                                                                          ▼
                                                     ┌─────────► joint DiT at t
                                                     │                    │
                                                     │                    ▼
                                                     └── repeat ── Euler update
                                                                          │
                                                                          ▼
                                      unpack and denormalize → VAE → RGB → PNG
```

This changes the unit of scheduling from a token to a phase, a denoising step or a group of transformer blocks. Text features before the joint transformer can be constant. Inside it, text and image tokens attend to each other. A new latent changes both streams. Reusing the previous step's joint keys and values would change the computation.

### Ideogram 4.6 Dev

The [architecture specification](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/docs/model_architecture.md), [pipeline implementation](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/src/ideogram4/pipeline_ideogram4_6.py) and [transformer implementation](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/src/ideogram4/modeling_ideogram4_6.py) give a precise porting order.

1. **Prompt and encoder.** Use Qwen3-VL-8B-Instruct in text-only mode. Encode a user turn, append the assistant generation prefix for text-to-image and omit it for edits. Use the actual tokenizer without extra special tokens. Cap the rendered sequence at 2,048 tokens. Preserve the final caption exactly. The reference CLI normally expands prompts. Disable expansion for the baseline and compare identical strings.
2. **Hidden states.** Capture outputs of zero-based blocks `0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35` before the final model norm. The reference permutation yields `[batch, length, 4096, 13]`. The flat feature index is **13 × hidden index + tap index**. Concatenating 13 contiguous layer vectors corrupts conditioning. [ComfyUI's encoder](https://github.com/Comfy-Org/ComfyUI/blob/35415ae/comfy/text_encoders/ideogram4.py) documents the offset when collecting layer inputs instead of outputs.
3. **Pack and project.** Each output token contains 2 × 2 patches of a 32-channel latent downsampled by 8 on each axis. That is 128 features per 16 × 16 output pixels. Pack text, any reference rows, then noisy output rows. Preserve projection biases, role embeddings including their zero-index entries, segment boundaries and masks. At batch one, use the actual unpadded length. The [position constants](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/src/ideogram4/constants.py) place the output grid at offset 65,536.
4. **Denoise.** Run 34 blocks of width 4,608. Each has 18 heads of width 256, Q/K RMS normalization, interleaved three-axis rotary positions with base 5,000,000 and sections (24,20,20), full attention within each segment, and a 12,288-wide SwiGLU. Preserve the four scale/gate vectors, the `1 + scale` convention, tanh gates and both pre- and post-branch norms. The final adaptive layer uses LayerNorm. Predict velocity on the output rows only.
5. **Integrate.** The [scheduler](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/src/ideogram4/scheduler.py) uses 13 FP32 grid entries for 12 evaluations, traversed in reverse. For each grid value u compute `1 − sigmoid(μ + 2.25 × Φ⁻¹(u))` in FP64 with `μ = 1.25 + 0.25 × ln(W × H / 512²)`. Clamp using the reference log-SNR limits (−15, 18), then cast to FP32. Model time increases toward clean. Update FP32 latents with `z_next = z + (t_next − t) × v`. [ComfyUI's wrapper](https://github.com/Comfy-Org/ComfyUI/blob/35415ae/comfy/ldm/ideogram4/model.py) flips time and negates velocity at its sampler boundary. Applying that conversion twice reverses the trajectory.
6. **Decode.** Apply the reference scale and shift in packed feature order. Reshape `[grid_h, grid_w, 2, 2, 32]` to channel-first spatial latents using the precise axis permutation, then run the KL decoder. Clip, scale and round to RGB8. Compare pixels before PNG compression. Test saturated colors, gradients and tile boundaries.

**A large avoidable allocation.** The reference pipeline constructs a masked FP32 feature array across the packed sequence. At 4,096 image positions, those image rows alone occupy `4096 × 53,248 × 4 = 832 MiB`. At 65,536 they occupy **13 GiB**. Run the causal encoder only on real text positions, apply the feature normalization and projection once, then scatter projected rows. At 256 text tokens the FP32 feature slab is 52 MiB and the projected BF16 rows are 2.25 MiB. Verify against the full masked path before enabling this optimization. Matrix shape changes may change rounding. Retain the joint updates in every block.

**Editing is a second milestone.** Use the VAE encoder's posterior mean, normalize, form 4 × 4 latent patches with 512 channels, and offset the reference position grids after the prompt. Each reference token covers 32 × 32 pixels. Enforce at most 20,480 total reference tokens. The [reference inference guide](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/docs/inference.md) distinguishes explicit output sizes from edits returned at the original first-reference size. Reproduce the resize, restoration and optional Snapback pixel restoration separately. The [pinned C++ release](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/models/ideogram4.md) lacks official Snapback, Magic Prompt and NF4 support. Advertise those omissions.

**An opportunity for the existing LLM.** Offer an optional separate prompt-writing step that produces a structured caption under a validated schema. Expose the resulting caption for replay, with distinct seeds for rewriting and rendering. This can use an existing local LLM. Calling it official Magic Prompt would require the exact [specialized LoRA and prompt procedure](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy), including removing that LoRA before extracting conditioning features. The ordinary chat model cannot replace the required encoder by returning text or generic embeddings.

### MiniMax-H3-Image

Use the [MiniMax model card](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), [Diffusers transformer](https://github.com/huggingface/diffusers/blob/c092882/src/diffusers/models/transformers/transformer_minimax_h3_image.py), [image pipeline](https://huggingface.co/docs/diffusers/main/en/api/pipelines/minimax_h3_image) and [scheduler](https://github.com/huggingface/diffusers/blob/c092882/src/diffusers/schedulers/scheduling_minimax_h3.py) together. The H3 video model, the still-image checkpoint and [Pruna's P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) are different targets. The latter uses a smaller encoder and eight steps.

| Stage | Required behavior | Common implementation error |
|---|---|---|
| Input and encoder | The H3 Qwen3-VL-32B encoder supplies features from its 50th layer, width 5,120. Use the matching processor, up to 4,096 prompt tokens, two text refinement layers and ordered reference handling. Editing sends references through both vision-language and VAE paths. | Swapping in the currently served Qwen model. Smaller encoders require a matching connector and a separate quality assessment. Prompt expansion is another optional model. |
| Transformer | Dense 33.1B, 50 blocks, residual width 5,376, FFN 14,336, **56 × 128 = 7,168** attention width. Rotate the first 96 head channels. Apply per-row timestep and modality indices. Preserve the FP32 patch projection, time embedding and output heads. | Dividing the residual width by the number of heads gives the wrong head dimension. Dropping the unused audio slot changes the indexing of the three-way modulation table. |
| Sampling | Six fixed evaluations, six corresponding PDD output heads, seven supplied sigma endpoints. Use `t = 1 − σ` and FP32 `z_next = z + (σ − σ_next) × v`. Preserve the exact supplied grid and operation order. | Substituting a generic Euler schedule, shifting the grid again, changing step count, or rewriting the update as an algebraically equivalent blend. Rounding can diverge over the six passes. |
| Pixels | 16× spatial compression, 24 latent channels, 2 × 2 patching, 96 features per 32 × 32 pixels. The [H3 image VAE](https://huggingface.co/docs/diffusers/main/en/api/models/autoencoderkl_minimax_h3_image) has a CNN encoder and 24-layer 2D vision-transformer decoder. Preserve per-channel statistics, ImageNet RGB normalization and the reference overlap/blend algorithm. | Using a video VAE, applying ordinary [−1,1] normalization, or calling a full-frame decode identical to the released tiled decode. |

Record **internal canvas and returned size separately**. MiniMax's documented server default uses a minimum internal area of 2048² and may resize back to a smaller request. The [C++ guide](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/models/minimax_h3_image.md) illustrates 1024², a pruned single-file transformer with PDD heads already included, a matching encoder and its own image VAE. Compare effective geometry, grid, reference preprocessing and precision before interpreting either timing or quality. The [publisher file tree](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/main) also contains alternative component layouts. Inventory one coherent representation and avoid counting duplicate exports.

**The strongest H3 memory optimization is architectural.** With fixed weights and times, the large per-block adaptive normalization (AdaLN) projections depend on timestep and modality, independently of the prompt. The full model's projection matrices alone contain `50 × 6 × 5376 × 3 × 2688 = 13,005,619,200` parameters, or 24.22 GiB at BF16. Precomputing the six vectors for every block, modality and step needs about **55.4 MiB** at BF16 for the basic six-step table. These figures exclude biases, the final layer and additional edit-time entries.

Prototype a streamed, one-block-at-a-time precompute, then release the source matrices. Cache separately by model digest, precision, timestep grid, modality layout, task and arithmetic version. Preserve the reference image time for edits and reproduce the reference row shape. [SGLang documents this optimization](https://github.com/sgl-project/sglang/blob/ef61589/docs/cookbook/diffusion/MiniMax/MiniMax-H3-Image.mdx) and a [community conversion](https://huggingface.co/WaveCut/MiniMax-H3-Image-Pruned) discusses numerical differences. Verify all six outputs against the unmodified model where licensed. A pruned model may already encode these savings. Do not subtract them again.

## Memory and compute on Arc

### Start with real file sizes

The table converts rounded decimal GB from file listings to binary GiB. It describes **storage**, before runtime packing, temporary conversions, workspaces, host copies, driver allocations or other applications. A backend can keep fewer components resident than the sum, or expand compressed data during execution.

| Component | Published size | Approx. GiB | Consequence |
|---|---:|---:|---|
| [Ideogram 4.6 Dev transformer](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/main/diffusion_models), BF16 / INT8 ConvRot | 18.6 / 9.59 GB | 17.32 / 8.93 | Keep the transformer resident for the 12 passes when possible. |
| [Qwen3-VL-8B-Instruct Q4_K_M](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF/tree/main) | 5.03 GB | 4.68 | Combined with the INT8 transformer this is about 13.62 GiB before the VAE or scratch. Try phase separation on smaller cards. |
| [Ideogram full distribution](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), BF16 / FP8 / NF4 | 38 / 21 / 14 GB | 35.39 / 19.56 / 13.04 | Includes encoder, VAE and 2.9 GB prompt LoRA. These are alternative bundles. The vendor's quantized 24 GB guidance does not establish an Arc result. |
| [H3 Image full transformer / encoder](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | 66.28 / 66.7 GB | 61.73 / 62.12 | Each exceeds one 32 GB card. The FP32 VAE adds 2.34 GB plus separate PDD assets. |
| [H3 pruned BF16 / INT8 ConvRot transformer](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/diffusion_models) | 40.2 / 21 GB | 37.44 / 19.56 | The B70 ComfyUI workflow uses the INT8 file. Match its phase boundaries when testing a C++ loader. |
| [H3 INT8 encoder](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/text_encoders) and [FP16 image VAE](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/vae) | 27.1 + 1.17 GB | 25.24 + 1.09 | With the 21 GB transformer the files total 45.89 GiB. This particular combination needs staging or more devices. The VAE precision differs from the original. The observed B70 workflow uses the smaller NVFP4/AWQ encoder instead. |

**Match component families.** The vendor BF16 Dev [transformer](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/main/transformer), [text encoder](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/main/text_encoder) and [VAE](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/main/vae) list 18.57, 16.30 and 0.168 decimal GB, approximately 17.29, 15.18 and 0.16 GiB. The optional [Magic Prompt files](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/main/magic_prompt_lora) are separate. The diagram rounds the DiT to 17.3 GiB and uses 17.32 GiB as a slightly higher planning proxy from the Comfy listing. It budgets the entire Dev VAE file even though only its decoder is needed. The Comfy distribution has its own [encoder](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/main/text_encoders) and [VAE](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/main/vae). Validate the chosen set as a unit. The external [GGUF DiT](https://huggingface.co/leejet/Ideogram-4.6-dev-GGUF/tree/main) lists 5.81 GB for Q4_K_M and 10.1 GB for Q8_0. Neither is a native pack.

**A concrete coexistence test.** The [Qwen4 XeBit4.9 tier](QUANTIZATION-TIERS.md) lists 18.74 GiB. Adding the 13.62 GiB Ideogram pair gives 32.36 GiB before image decoding, text KV, scratch or headroom. Even a nominal 32 GiB budget would already be exceeded if both stayed at those sizes. With only the INT8 transformer alongside the LLM the subtotal falls to 27.67 GiB. The remaining 4.33 GiB in that hypothetical budget must cover everything else. Defaulting to co-residency would be a poor trade for long-context users.

### Ideogram weight lifetimes

![Proposed weight residency on one 32 GiB Arc Pro B70, including reload amounts at four output sizes](assets/ideogram-46-residency.svg)

**Make the handoffs small.** A prompt encoded once can survive the entire run in a few MiB. The tensor passed to the decoder is 2 MiB at 1024² or 32 MiB at 4096². The large models can therefore take turns using the same physical memory. The following plan assumes one text-to-image job without references, adapters, prompt expansion or a resident chat model.

| When | Load or reuse | Keep after the phase | Release after the GPU completes |
|---|---|---|---|
| Before admission | Read headers, validate the manifest, count real text tokens and simulate all overlapping allocations. | Approved shape, device budget, tensor ranges, selected layouts and staging plan. | Reject before copying any weights if a phase cannot fit. |
| Prompt miss | Load the Qwen3-VL-8B **language** layers. Gather only the input embedding rows used by the prompt on the host if the format permits. Run causal prefill and collect the 13 taps. | At 256 tokens, hold 52 MiB of FP32 taps until normalization and projection. Then keep 2.25 MiB of projected BF16 rows plus positions and roles. | Discard per-layer K/V and scratch after their last read. Release encoder weights before loading the DiT on the cold path. Skip the vision tower, LM head, generation KV pool and Magic Prompt adapter. |
| Prepare the loop | Load the caption projector if needed, compute invariant prompt rows once, prepare the schedule, timestep parameters and rotary tables. Initialize FP32 noise using the job seed. | Compact conditioning, schedule, position data and the initial latent. | Drop taps and any precomputed-only matrices after verifying the optimized path. Skip the reference projection and VAE encoder for text-only jobs. Preserve the reference indicator's zero entry. |
| Steps 1–12 | Load all 34 dense blocks once. At each step combine projected prompt rows with current latent rows, run joint attention and the feed-forward layers, predict velocity, update the FP32 latent. | Reuse the same weight pointers and scratch arena. Only the evolving latent and step state need to carry the result forward. | Reuse intermediate buffers at last use. Release the arena after step 12. Do not retain block outputs or attention K/V across steps. Text rows also change inside joint attention. |
| Decode | Keep as much DiT as the decoder budget allows. Load only the VAE decoder and its normalization data. Unpack and decode the latent. | Transfer RGB8 to owned host storage and compress a PNG on the CPU. | Release decoder workspaces and latent after their final reads. Retain tiny decoder weights only when included in the next reservation. |
| Same caption, new seed | On a valid opt-in conditioning hit, skip the encoder and projector. Restore any evicted DiT pages once. | Reuse weights, prompt features and schedule-dependent data with matching keys. | Recreate noise and evolving state. On a changed caption, invalidate conditioning. On a size change, rebuild the schedule and position data. |

**There is no sparse expert selection here.** Every step touches every block. The relevant unit for selective loading is a phase, a fixed prompt or a fixed schedule. Repeated host-to-device transfers of dense layers inside the loop are a last resort. Keeping weights in VRAM still entails GPU memory reads on every pass.

#### Remove another GiB before the first step

The [vendor forward pass](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/src/ideogram4/modeling_ideogram4_6.py) and [sampling loop](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/src/ideogram4/pipeline_ideogram4_6.py) expose two useful boundaries.

1. The caption projector has `53,248 × 4,608` weights. Its BF16 matrix occupies **468 MiB** and the prompt is fixed. Apply the caption norm and projection once to real text rows. This works even if the encoder has already been released. Projected rows occupy at most 18 MiB for 2,048 tokens.
2. Model time is a scalar per sample at each of the 12 evaluations. The 34 modulation matrices alone occupy `34 × 512 × 4 × 4,608 × 2` bytes, or **612 MiB** in BF16. Compute the four modulation vectors per block and final scale for all steps in advance. Even storing those outputs in FP32 costs only `12 × (34 × 4 + 1) × 4,608 × 4` bytes, **28.90 MiB**. Preserve the original casts, SiLU, tanh, bias and scale order. Store the rounded results if the reference rounds earlier.

The caption and block modulation matrices total 1,080 MiB. Subtracting the modulation table leaves **about 1.03 GiB** of potential loop savings, with prompt rows budgeted separately. Prepare the tables before the dense blocks occupy their final slots. Compute one layer's table at a time if space is tight. Validate every step against the original per-step computation. Key the table by model, active adapters, exact schedule, shape and precision. This saving assumes BF16 for those matrices and is excluded from the baseline tables below.

#### Keep repeated renders warm

- **One prompt, several seeds.** Encode once. If full-frame decoding would evict large parts of the DiT, run seeds sequentially and park a bounded number of finished latents on the host. Four 4096² latents need **128 MiB** there. Switch to the decoder once. This trades time to first PNG for throughput. Keep interactive single-job latency as the default.
- **Several new prompts.** When permitted, group a bounded number of queued prompts by the same encoder, store compact conditioning per request and then switch phases once. Preserve ordering, tenant isolation, cancellation and deadlines. On a 32 GiB budget, a 15.18 GiB encoder and 9.50 GiB DiT leave **4.32 GiB** for encoder-specific workspace after a 3 GiB reserve. Check the real peak before deciding to keep both. The BF16 pair exceeds 32 GiB even without scratch.
- **Partial retention.** Keep a fixed set of DiT allocations and a second set that can be reused by the encoder or decoder. Evict whole aligned chunks just large enough to cover the deficit. Keep the immutable, already packed bytes in a bounded host cache where allowed. Reload clean pages without a device-to-host writeback. A changed mapping or pointer invalidates recorded commands. When the measured free space permits, overlap prefetch with the end of the prior phase and include both allocations in the peak.
- **Transfer discipline.** Start with the two 16 MiB banks in [H2DStream](../src/safetensors.cpp). Read only selected tensor ranges. Count disk reads, host repacking and PCIe transfers separately. Do not keep both source and packed copies on the GPU. Synchronize before reusing a bank, returning a source vector, freeing a destination or switching ownership. A queued copy is still live.

### Sequence length changes the bottleneck

For internal dimensions W and H aligned to the model grid, output tokens equal `W × H / 256` for Ideogram and `W × H / 1024` for H3. Add real text, reference and padding rows to get the actual sequence length L. For Ideogram, each aligned reference adds `W_ref × H_ref / 1024`. For H3, derive both vision-language and latent row counts from the processor and packed indices.

These **image-only estimates** omit text and references. The score column is the size of one hypothetical BF16 dense attention score array across heads, per block. It shows what a tiled implementation avoids. QKV assumes three full BF16 projections. Multiply score storage by two for FP32.

| Model and internal canvas | Image rows | One residual | QKV | Dense scores | Attention share of modeled FLOPs |
|---|---:|---:|---:|---:|---:|
| Ideogram 1024² | 4,096 | 36 MiB | 108 MiB | 0.56 GiB | 13% |
| Ideogram 2048² | 16,384 | 144 MiB | 432 MiB | 9 GiB | 37% |
| Ideogram 4096² | 65,536 | 576 MiB | 1,728 MiB | 144 GiB | 70% |
| H3 Image 2048² | 4,096 | 42 MiB | 168 MiB | 1.75 GiB | 13% |
| H3 Image 4096² | 16,384 | 168 MiB | 672 MiB | 28 GiB | 38% |

For residual width D, projected attention width A, head count h and FFN width F, use the following rough model per block and evaluation. Count a multiply-add as two operations. Exclude modulation, norms, softmax, positional operations, VAE, encoder and transfers.

```text
residual_bytes   = 2 × L × D                  QKV_bytes = 6 × L × A
score_bytes      = 2 × h × L²
linear_FLOPs     = 2 × L × (4 × D × A + 3 × D × F)
attention_FLOPs  = 4 × L² × A
attention_share  = attention_FLOPs / (attention_FLOPs + linear_FLOPs)
```

At 1 MP on Ideogram, optimize projection throughput and eliminate unnecessary feature materialization first. At 4K square, bounded-memory attention is essential and attention arithmetic dominates this model. Adding one 1024² reference to a 1024² Ideogram render changes image-related rows from 4,096 to 5,120 and raises the quadratic term by **56.25%** before text. Tiling the VAE does nothing to reduce this cost. The FLOP shares estimate arithmetic only. Elapsed time also depends on bandwidth and kernel efficiency.

### How many megapixels fit

**Three numbers matter** for one B70 with a 32 GiB planning budget. Under the assumptions below, the largest square with the full DiT kept through full-frame decode is **2832² (8.02 MP) in BF16** or **3664² (13.42 MP) with group-128 INT8**. If the decoder can reclaim DiT pages, both reach the **4096² (16.78 MP)** model limit on paper. This is a distinction between avoiding a reload and completing a single image. The real out-of-memory boundary remains unmeasured.

Use decimal MP (`width × height / 1,000,000`) and binary GiB. The [inference guide](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/docs/inference.md) limits the area to 4096² pixels. Both sides must be multiples of 16 from 256 to 8192, aspect ratio at most 6:1. Thus 8192 × 2048 has the same nominal area as 4096². Kernel tails, pitch and tile count can change the actual peak. The following calculations exclude edits, batching and concurrent text.

#### A reproducible memory model

The estimates use an explicit proposed allocation plan. They are neither driver measurements nor guarantees about other implementations. Use the actual usable budget in place of the nominal card size.

- **Fixed allowance R = 3 GiB.** Assume 2 GiB for driver, other usage and safety margin plus 1 GiB for staging, small tensors, tiling scratch, graphs, alignment and allocator overhead. These are adjustable planning inputs. Account separately for larger allocations, actual other clients and any reserved chat memory. Avoid subtracting the same usage twice when starting from measured free bytes.
- **Prompt.** Assume 256 real tokens. Test the encoder peak independently, including captures. The 15.18 GiB BF16 file proxy requires a smaller encoder, host encoding or staged layers on smaller cards. The prompt peak is independent of output area with the compact projection. A full padded caption slab invalidates this model.
- **Denoiser.** Assume 48 KiB per packed row with tiled, online attention and no dense mask. Five BF16 vectors of width 4,608 need 45 KiB per row for the residual, Q, K, V and attention result. Reuse normalized input storage for the result, rotate Q/K in place and reclaim QKV before the output projection. Two FP32 latent/velocity rows of 128 values add 1 KiB per image row. The remaining 2 KiB covers row metadata and small tables. Tile the feed-forward part separately in 512-row chunks. Two width-4,608 and three width-12,288 BF16 tiles need 45 MiB, inside the fixed allowance. Avoid full-sequence gate/up buffers. Measure any extra quantized activation storage.
- **Full-frame decoder.** Model three reusable BF16 buffers sized for 256 channels at full resolution, plus 0.16 GiB for weights. These three buffers describe a proposed arena. The reference framework may keep a different set of tensors live. It assumes bounded convolution scratch and online bottleneck attention. One 256-channel feature map alone takes 8 GiB at 4096². Each additional map changes the estimate by another 8 GiB.
- **Bounded decoder alternative.** Target a 2 GiB working set in addition to the 0.16 GiB weights and fixed allowance. This is a design target to test. Tile size alone cannot guarantee it. Include host staging if spilling intermediate feature maps. Qualify this variant separately before using the denoiser ceiling for admission.

For pixel count `P`, packed rows `L`, resident DiT weights `D` in GiB, usable budget `V` and retained DiT weight `K` during decode, estimate

```text
L                 = P / 256 + text_rows
denoise_GiB       = R + D + L × 48 / 1,048,576
decode_GiB        = R + 0.16 + P × 1,536 / 2^30 + K
retainable_GiB    = max(0, V − R − 0.16 − P × 1,536 / 2^30)
minimum_evict_GiB = max(0, D − retainable_GiB)
peak_GiB          = max(encoder_phase_GiB, preparation_phase_GiB, denoise_GiB, decode_GiB)
```

Include the fixed allowance once in each phase. Reject if decode exceeds the budget even with `K = 0`, or switch to a verified bounded decoder. Round evictions up to whole allocations. For a square, bound `P` by each applicable phase and the model limit, take the square root and round down to a multiple of 16. Use actual padded rows and allocation sizes for dispatch.

| Square output | MP | Denoise scratch above R | Max DiT on 32 GiB during steps | Total with 17.32 GiB BF16 / 9.50 GiB INT8 during steps | Full-frame decode with K = 0 | Space for K on 32 GiB |
|---|---:|---:|---:|---:|---:|---:|
| 1024² | 1.05 | 0.20 | 28.80 | 20.52 / 12.70 | 4.66 | 27.34 |
| 2048² | 4.19 | 0.76 | 28.24 | 21.08 / 13.26 | 9.16 | 22.84 |
| 3072² | 9.44 | 1.70 | 27.30 | 22.02 / 14.20 | 16.66 | 15.34 |
| 4096² | 16.78 | 3.01 | 25.99 | 23.33 / 15.51 | 27.16 | 4.84 |

All memory columns are in GiB. For example, with 3072² BF16 the denoiser fits, but retaining all 17.32 GiB through full-frame decode would require 33.98 GiB. Free at least 1.98 GiB after step 12 or reduce decoder scratch. At 4096², the corresponding deficits are **12.48 GiB BF16** and **4.66 GiB INT8**. For the B70, a practical first target is to bring the VAE workspace below **11.52 GiB** at 4096² so the BF16 DiT can remain resident. A verified 2 GiB decoder would need 5.16 GiB including its weights and reserve, leaving 26.84 GiB for retained weights.

#### Square ceilings by weight size

Each cell is the largest modeled **square side in pixels** and **decimal MP** during the 12 steps. The card columns use hypothetical total budgets in GiB. A dash means even 256² misses the chosen reserve. The first, second, fourth and fifth profiles use the [native weight estimates](#native-weight-formats) rounded to two decimals. The 8.93 GiB entry uses file size as a comparison only. All assume the same bounded scratch plan, including for hypothetical low-bit kernels. None represents a test of a particular card or third-party backend.

| DiT weight budget | 10 GiB | 12 GiB | 16 GiB | 24 GiB | 32 GiB |
|---|---:|---:|---:|---:|---:|
| 17.32 GiB · BF16 | — | — | — | 4096 / 16.78 | 4096 / 16.78 |
| 9.50 GiB · group-128 INT8 | — | — | 4096 / 16.78 | 4096 / 16.78 | 4096 / 16.78 |
| 8.93 GiB · ConvRot proxy | — | 560 / 0.31 | 4096 / 16.78 | 4096 / 16.78 | 4096 / 16.78 |
| 6.82 GiB · INT8 attention, XeBit4 FFN | 960 / 0.92 | 3472 / 12.05 | 4096 / 16.78 | 4096 / 16.78 | 4096 / 16.78 |
| 5.48 GiB · XeBit4 core | 2896 / 8.39 | 4096 / 16.78 | 4096 / 16.78 | 4096 / 16.78 | 4096 / 16.78 |
| **Separate full-frame decoder limit, K = 0** | **2176 / 4.73** | **2480 / 6.15** | **2992 / 8.95** | **3808 / 14.50** | **4096 / 16.78** |

**Read down a column.** Take the smaller of the selected weight row and the decoder row, then check the encoder and preparation phases. For example, a 16 GiB card with the 9.50 GiB pack has a modeled full-frame limit of 2992², even if the denoiser could reach 4096². A 24 GiB card with BF16 reaches 3808² by the same calculation. A bounded decoder can change those limits. A 12 GiB budget misses the baseline 9.50 GiB pack, but saving 1.02 GiB through precomputation would put **1680² (2.82 MP)** in range if the other phases fit. The small-card results are especially sensitive to tens of MiB of padding.

**Sensitivity.** Each extra GiB of weights or reserve costs about 5.59 MP of denoiser capacity before the model cap, or 0.70 MP of full-frame decoder capacity when retained through decode. Doubling the per-row budget to 96 KiB raises the 4096² BF16 denoising peak from 23.33 to 26.34 GiB. A dense score matrix would invalidate the entire linear estimate. Even with perfect tiling, 4096² has 16 times as many image rows and roughly 256 times the image-only attention work of 1024². Memory fit does not imply interactive latency.

<details>
<summary>Recalculate square limits with a different memory budget (Python, no dependencies)</summary>

The default assumes full-frame decoding and releases the DiT after step 12. Set `keep=True` to retain it. To explore the bounded decoder target use `decoder_gib=2`. Set `rows` to the actual packed text length and replace the estimates with measured scratch and weight bytes when available.

```python
def square_limit(vram, dit, *, keep=False, reserve=3, rows=256,
                 row_kib=48, decoder_gib=None):
    """GiB inputs. Check encoder and preparation separately."""
    for side in range(4096, 255, -16):
        pixels = side * side
        denoise = reserve + dit + (pixels // 256 + rows) * row_kib / 2**20
        maps = pixels * 1536 / 2**30 if decoder_gib is None else decoder_gib
        decode = reserve + 0.16 + maps + (dit if keep else 0)
        if max(denoise, decode) <= vram:
            return side, round(pixels / 1e6, 2)
    return None

print(square_limit(32, 17.32, keep=True))  # (2832, 8.02)
print(square_limit(32, 9.50, keep=True))   # (3664, 13.42)
print(square_limit(32, 17.32))             # (4096, 16.78)
print(square_limit(16, 9.50))              # (2992, 8.95)
```

</details>

#### Why the decoder needs its own plan

The [vendor autoencoder](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/src/ideogram4/autoencoder.py) upsamples three times. The final upsample produces 256 channels before reduction to 128. Bottleneck attention sees `P/64` spatial positions, so a single dense BF16 score matrix at 4096² would take **128 GiB**. Use online global attention there as well as in the DiT. For convolution, fuse nearest-neighbor sampling with the following convolution where exact, tile with the correct halo and preserve padding. For GroupNorm, aggregate statistics over the entire spatial group and apply them in a second pass. Retain intermediate strips or recompute them within the planned budget. Decoding independent crops changes attention and normalization. Test color drift and seams against a full-frame reference before advertising tiled results.

### What to test on each card

These are proposed **C++ experiments** in the [repository's hardware tiers](HARDWARE-SETUP-GUIDE.md). The single-B70 ComfyUI results establish a baseline for that implementation only. Begin with a single image and no speculative draft, text model or vision tower resident on the image device.

| Arc configuration | First useful experiment | Main limit to measure |
|---|---|---|
| B570 10 GB / B580 12 GB | Compact fixture or a validated low-bit Ideogram DiT, encoder on host, staged decoder. Start at 512² for debugging and attempt 1024². | 8.93 GiB of transformer alone leaves little space. CPU fallback, system RAM and PCIe transfers can dominate. |
| Pro B50 16 GB | 1024² Ideogram INT8 with only one major phase resident. | Peak per component, host bandwidth and repeated eviction. A 13.62 GiB pair leaves little working space. |
| Pro B60 24 GB | 1024² INT8, then 1536 × 1024 and 2048². Test BF16 transformer with encoder offloaded as a comparison. | Actual attention implementation and VAE peak. Check the allocator's maximum single allocation as well as total memory. |
| Pro B65 / B70 32 GB | First validation target. Compare staged BF16 and native INT8 at 1024², then extend the grid. If authorized, evaluate pruned H3 with separated phases. | Backend placement, conversion buffers and high-resolution attention. Do not promise full 4K or shared-card chat. |
| Two cards | Reserve one whole GPU for each service. For dedicated image work, try encoder and decoder on one card, DiT on the other. | Verify that text TP does not already occupy both. Measure feature transfer before attempting a layer split or collectives. |

Prefer loading the text encoder once per prompt and the decoder once per image over streaming the whole DiT each step. Reloading a 9.59 GB transformer for each of 12 passes would move **115 GB** of weights per image. That is a traffic estimate. Measure effective transfer time and host memory, including pinned staging, mapped files and CPU-side weight conversion. A 16 GB host needs its own admission test even with sufficient VRAM.

### Native weight formats

**Start with BF16 for the first image on the B70. Make `int8_g128` with BF16 activations the first compact native target.** A reduction in weight bytes is useful if it avoids reloading the transformer, leaves space for another stage or unlocks a smaller card. A smaller file alone gives no speed guarantee for large matrix multiplies. Activation quantization, unpacking and the cost of full attention all matter.

[Qwen4 XeBit4.9](QUANTIZATION-TIERS.md) reports **4.906 effective bits per decoder weight** for a particular mixed model. It stores dense and shared weights in INT8 and routed experts in XeBit4. Copying that assignment to Ideogram would leave the dense core in INT8. There are no routed experts here. **XeBit4** is a useful candidate for selected matrices. The right comparison is the actual packed byte count and image error per tensor family.

For the repeated core, take only Q, K, V, output, gate, up and down projections. With `D = 4,608` hidden channels and `F = 12,288` FFN channels, there are `34 × (4D² + 3DF) = 8,663,334,912` weights and `34 × (5D + 2F) = 1,618,944` output rows. The last column carries a common **1.1833 GiB** allowance equal to the rounded 17.32 GiB BF16 proxy less the 16.1367 GiB core. This approximates the untouched projector, time path, modulation, biases, norms and other tensors. It excludes any extra packing, copies, encoder, VAE and scratch. Replace it with actual per-tensor bytes before allocation.

| Candidate | Core storage per matrix with N outputs and K inputs | Core GiB | Whole DiT proxy, GiB |
|---|---|---:|---:|
| BF16 | `2NK` bytes | 16.137 | 17.32 |
| `int8_g128` | `NK + 4N(K/128)`, 8.25 bits per weight | 8.320 | 9.50 |
| `int8_had128` | `NK + 4N`, plus shared signs | 8.074 | 9.26 |
| `int8_g128` attention and XeBit4 FFN | First INT8 formula on the four attention matrices, last formula on the three FFN matrices | 5.635 | 6.82 |
| XeBit4 core | `NK/2 + NK/32 + 4N`, before optional corrections | 4.292 | 5.48 |

#### From checkpoint to XMX

1. **Keep a canonical source.** Convert from authorized BF16 safetensors once, on the host. Store a manifest with source digests, tensor roles, logical shapes, input/output order, group sizes, scale type and axis, sign hashes, padding, precision exceptions and layout version. Save a separate local packed cache keyed by those fields, converter revision, target architecture and kernel ABI. Validate byte spans and digests before reuse. Rebuild stale packs from source. Never reinterpret GGUF, ConvRot or FP8 codes as XeBit values or quantize a second time from a lossy input.
2. **Implement a weight-only INT8 pass.** The [INT8 helpers](../src/qwen4_i8_tiers.hpp) supply group quantization, validation and `i8_pack_vnni`. Start from signed `I8[N,K]` with `F32[N,K/128]` scales and no rotation. Pack the repeated weights once into 16-output × 32-input panels, 128 32-bit words each. All seven core shapes satisfy the packing divisibility constraints. Adapt [qwen4_i8_g128_prefill](../kernels/qwen4_i8_tiers.cl), which widens integer codes for BF16 XMX and applies group scales in FP32. Keep BF16 activations. Load only one packed copy. Provide separate image wrappers and size checks. [Qwen4's dispatch](../src/qwen4_model.cpp) has text-specific K and batch bounds. The down projection needs K = 12,288 and the caption projector needs K = 53,248.
3. **Measure actual INT8 execution separately.** For `int8_had128`, transform both operands with the same signed normalized 128-point Hadamard transform and apply one FP32 scale per output row. Compare `qwen4_i8_row_prefill` with the activation-quantized `qwen4_i8_row_w8a8_prefill` path. The latter uses integer dot products with INT32 accumulation and activation scales. Report its added error separately. A W8A16 memory saving does not imply W8A8 arithmetic.
4. **Try the FFN first at four bits.** Use the [XeBit4 packer](../tools/quantize_gemma4_12b_xebit4.py), [dense loader layout](../src/llama_model.cpp), [sign validation](../src/hadamard_signs.hpp) and [INT4 kernels](../kernels/hf_int4_kernels.cl) as references. The group-16 layout stores eight nibbles per `I32 q_pack[K/8,N]` word, four scale codes per `I16 u_pack[K/64,N]` word and `F32 d_row[N]`. Reconstruct `(nibble − 8) × (scale_code + 1) × d_row` in the matching signed rotated basis. Validate weight-only error before invoking large-batch kernels that also quantize activations. Keep Q/K projections at higher precision initially. Promote individual matrices only after measuring the full trajectory.
5. **Calibrate on images.** Collect held-out prompt and image rows from early, middle and late steps at several resolutions, including lettering and multilingual prompts. Compare per-block errors, velocity, final latent, rendered text and color. Measure latency per phase at matched quality. Keep reductions and latent updates in FP32 and retain reference precision for the small sensitive layers. Test text encoder quantization independently by comparing all 13 taps and the resulting conditioning. The decoder has little to gain from reducing weight bits. Its activation buffers deserve priority.

### Other quantized distributions

- **BF16 first for reference math.** Keep critical reductions, latent integration and specified FP32 weights in their reference precision. Test the cost of loading a stage at a time.
- **Official Ideogram FP8.** The [vendor loader](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/src/ideogram4/quantized_loading.py) uses E4M3FN weights with FP32 per-output-row scales and converts operands to the compute dtype before multiplication. A native implementation can dequantize tiles for BF16 XMX. Do not assume FP8 matrix instructions or expand the entire checkpoint in memory. The official NF4 path targets CUDA/ROCm and the selected C++ release excludes it.
- **ConvRot.** Parse the U8 JSON metadata per module, signed weights, scales and normalized rotation groups. Match rotation order, activation scaling, rounding, saturation and output restoration. [The C++ format](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/guides/int8_convrot.md) differs from this repository's [XeBit and INT8 declarations](../src/qwen4_i8_tiers.hpp). A shared bit count is insufficient for compatibility.
- **GGUF and XeBit.** Use GGUF as an external comparison. Convert the original BF16 tensors for native trials. Quantize one subsystem at a time, keeping sensitive modulation, time embeddings and decoder layers in their original precision until measured. Separate errors introduced by the format from implementation errors within that format.

## Integration with xe-serve

### Keep the text path intact

```text
CLI / HTTP  →  authentication, limits, model ID and operation
               ├─ text  → existing request preparation → text scheduler → tokens / SSE
               └─ image → validate → reserve → bounded queue → image worker → PNG
                                                              └─ OpenCL C via Level Zero
               offline comparison → ComfyUI / sd.cpp → reference artifacts
```

A job chooses one backend for its entire lifetime. Each backend consumes a typed request and returns owned image bytes, dimensions, the seed used, backend identity and timings. Keep scheduler state, raw tensors, checkpoint paths and library types inside the worker. Use CPU-only fixtures to exercise the contract without a GPU.

| Current location | What exists | Proposed change |
|---|---|---|
| [CMakeLists.txt](../CMakeLists.txt), [version.hpp](../src/version.hpp) | C++20 executable linked with Level Zero and Threads | Add a default-off image build option, optional worker target and conditional route adapter. Build the ordinary binary without ggml, Vulkan, oneAPI or new model downloads. Record the worker revision and dependencies separately. |
| [main.cpp](../src/main.cpp) · `run_main`, `serve_or_repl`, [cli_config.hpp](../src/cli_config.hpp) | Early subcommands precede text model detection, tokenizer, EOS and generation defaults | Add a proposed `image` subcommand next to `inspect` for one-shot local rendering. Reuse its parser in image-only serving. Attach an optional image service at the shared serve boundary for mixed mode. Keep existing `--image` and `--vision` input semantics unchanged. |
| [checkpoint_inspect.cpp](../src/checkpoint_inspect.cpp), [addons.hpp](../src/addons.hpp) | Text-oriented root config and optional pinned add-ons | Recognize an explicit image manifest before the text checkpoint path. Inspect headers, report component inventory, sizes, declared precision, compatible backends and missing files offline. Keep gated weights out of the automatic add-on path. |
| [http_server.hpp](../src/http_server.hpp), [http_server.cpp](../src/http_server.cpp) | `GenerateFn` emits tokens. `run_openai_http_server` and `build_capabilities_json` require a tokenizer. The model routes use one configured ID. | Add a sibling image callback. Group the existing tokenizer and text callback into an optional text context for image-only HTTP. Run thinking-budget checks only when text is present. Route images before `prepare_openai_request`. Leave `run_generation` and protocol streaming alone. |
| [http_metrics.hpp](../src/http_metrics.hpp), [http_observability.hpp](../src/http_observability.hpp) | Token and request metrics, vision-input cache stats | Add image queue, component timings, memory, cancellation and result counters. Keep image generation distinct from input vision and text exactness headers. |
| [safetensors.cpp](../src/safetensors.cpp), [safetensors.hpp](../src/safetensors.hpp) | `open_dir` assumes `model.safetensors` or its index. `H2DStream` uses two 16 MiB banks. | For native weights, validate explicit component indexes including `diffusion_pytorch_model.safetensors.index.json`, open shards through `open_file` in separate stores, and retain bounded streaming. A recognized dtype size proves nothing about its quantization semantics. |
| [qwen4_vision.cpp](../src/qwen4_vision.cpp), [vision residency planner](../src/qwen4_vision_residency.hpp) | Image input, preprocessing, phased weight staging and bounded attention scratch | Reuse the planning pattern. The vision tower maps pixels to features. Image generation needs a decoder and a PNG writer. Keep output encoding independent of the Qwen engine. Account for new codec licenses in [NOTICE](../NOTICE). |

Use small, top-level files such as `image_request.hpp`, `image_manifest.cpp`, `image_service.cpp`, `image_worker.cpp` and `image_ideogram46.cpp`. Several static checks glob only the top level of `src/` and `kernels/`. If using subdirectories, extend the checks first. Avoid introducing model types, callback wrappers or new virtual interfaces inside [xe-core](../src/xe_core/).

### Manifest and admission contract

Keep three objects separate. The **manifest** declares what the checkpoint means. The **deployment profile** selects a backend, approved model roots, physical device, residency, memory budgets and enabled sizes. The **request** supplies a prompt and a few user controls. A client must never select a library, path, executable, graph, URL, kernel or arbitrary backend option.

- The versioned manifest binds a model family and revision to each component, file length and SHA-256, tokenizer and template, tensor mapping, dtype and quantization metadata, encoder tap layout, latent order and statistics, sampler preset, optional adapters, and required runtime ABI. Reference an immutable, reviewed family specification for fixed constants. Distinguish original, Diffusers, Comfy and GGUF layouts explicitly.
- Reject missing, duplicate, inconsistent or unexpected tensors and shards, unsupported heads, stale digests, unknown fields and mismatched encoder/decoder pairs. Validate dimensions, element counts and byte offsets with checked arithmetic before allocation. For GGUF owned by the worker, require a known package digest and a backend probe. Do not present an unparsed file as fully inspected.
- Use a shape planner that returns validated internal and output dimensions, token counts, tensor sizes, scratch lifetime intervals, peak host/device bytes and largest single allocation. Enforce registry limits before accepting a job. Avoid accepting paths from manifests outside configured roots.
- Keep persistent prompt, feature and reference caches off by default. Prioritize a bounded, opt-in, in-memory conditioning cache for repeated renders. Scope caches per tenant and key them by exact caption bytes, template, tokenizer, precision, adapters, model digest, references, preprocessing and size-dependent conditions. Never route these tensors through the LLM prefix cache.

### Native execution and the optional comparison worker

Start with a single native image session, one submission owner, a validated manifest and three phase-specific allocation plans. A one-shot CLI can call it directly. For serving, keep that session warm in a dedicated C++ worker with a private bounded request channel, or on an image thread owning a dedicated device. Expose cancellation between units of GPU work. A new job must observe completion of the previous job's outstanding copies and commands. Release scratch and unpin every borrowed buffer on all exit paths.

The following adapter is optional if a **persistent sd.cpp comparison** is useful for benchmarking reloads or isolating a backend issue. The native implementation has no dependency on this C API.

Pin the [header](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/include/stable-diffusion.h), [C API guide](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/docs/guides/c_api.md), library and submodules together. Compile the adapter against that header. Older examples use a different API.

1. Launch one local worker per assigned GPU, outside the text process. Use a private socket pair or pipes, a versioned length-delimited protocol, request IDs, bounded frames, a readiness handshake and deadlines. Send the validated fields once. Transfer one PNG back, without per-step tensor traffic or shell command construction.
2. Enumerate devices with `sd_list_devices`. Match the configured physical adapter using a stable identifier such as a PCI address where exposed. A Vulkan index and Level Zero ordinal may differ. Reject an ambiguous assignment. Keep auto-fit away from GPUs reserved for text.
3. Build options with `sd_ctx_opt_create` and checked `sd_opt_set_*` calls. Create the context with `sd_ctx_create`. Register the file access policy and progress callback while idle. Verify the family and support, then run a controlled warm-up. Context construction alone may defer loading until the first generation. Avoid `run_once` when measuring warm residency.
4. Serialize `sd_img_gen_opt_create` and `sd_generate_image` work per context. Verify result kind, image count, data type, layout, byte length and dimensions. `sd_result_get_image` borrows storage. Copy or encode before `sd_result_free`. Wrap options, contexts and results in RAII. Keep generated program text and library metadata out of the reply and default logs.
5. On deadline, shutdown or disconnect, cancel the matching job via `sd_cancel_generation` and wait for completion. Never let a delayed cancel hit the next request. If the worker hangs, isolate and restart it with bounded backoff. Fail the affected job explicitly. Re-enable its capacity only after teardown and a successful probe. Keep the text server available where its device remains healthy.

A dedicated worker isolates ABI and allocator problems and makes per-model dependency updates reversible. Process isolation cannot contain a driver reset on a shared device. If a separate process proves unnecessary later, the same request contract can call a native implementation directly.

### Proposed HTTP subset

Register `POST /v1/images/generations` only when enabled. Use a synchronous, non-streaming response first, following the [common shape used by sd-server](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/examples/server/api.md). This example shows the proposed request. `seed` is a local extension. The model name is an operator-defined alias.

```json
{
  "model": "ideogram-4.6-dev-local",
  "prompt": "A navy book cover with the title \"ORBIT 42\" in white, one orange circle below",
  "size": "1024x1024",
  "n": 1,
  "seed": 42,
  "response_format": "b64_json"
}
```

- Return a Unix `created` timestamp and `data[0].b64_json` containing a PNG. Report the effective seed through an explicitly documented extension. For the CLI, write only the requested local output. HTTP needs no shared file directory. Avoid prompt-bearing PNG metadata unless deliberately enabled and preserve required provenance.
- Authenticate before body buffering as the current server does. Parse the complete JSON document with `JsonParser::parse_document`. Require a known image model and nonempty UTF-8 prompt. Bound bytes, rendered tokens, unsigned 32-bit seed, pixel count and output bytes. Initially allow only 1024², one result and the fixed preset. Reject unsupported fields such as negative prompts, guidance changes, arbitrary samplers, streaming, URL output or text-generation controls. Never silently clip a prompt.
- Return 400 for invalid options or wrong modality, 413 for oversized payloads, 429 for a full queue and 503 for unavailable capacity or a failed worker. Reject known image IDs at text endpoints while preserving existing text aliases. Update both list and detail model routes, startup output and [additive v1 capabilities](../src/version.hpp). Advertise exact sizes, operations and feature gaps. Preserve the existing text contract when disabled.
- Bound output memory too. RGB8 at 4096² is 48 MiB. A PNG of P bytes needs `4 × ceil(P/3)` bytes of base64 plus JSON. The existing `send_http_body` assembles another body copy. Send headers separately and encode in bounded chunks for larger outputs. Budget backpressure and slow readers.
- Add ordered multipart `/v1/images/edits` after generation works. Validate compressed size, decoded dimensions, total pixels, reference count, internal token budget and supported aspect ratios before GPU allocation. Start with one local upload. Defer masks, inpainting, arbitrary URLs, progress streams, multi-image batches and automatic tool calls until each has a tested contract.

### Scheduling alongside an LLM

The existing [HTTP gate](../src/http_server.cpp) serializes selected text requests when concurrency is one. [Qwen4BatchScheduler](../src/main.cpp) handles multiple slots independently. Taking the HTTP gate in an image handler would leave active decode and prefill work uncoordinated. The server also has only `max(8, 4 × max_concurrent)` connection workers. Limit synchronous image waiters, for example to one running and one queued, with explicit deadlines. Introduce asynchronous job IDs and cancellation if queue waits start exhausting HTTP workers.

1. **Dedicated mode first.** Operate image-only on a single card, or place text on GPU A and images on GPU B. Load the image model only when enabled. Keep text auto-sizing unchanged on its own devices. Exclude every GPU used by text TP/PP, including non-primary devices.
2. **Exclusive switching on one card.** As a later option, stop new admissions to the outgoing service, drain active jobs and queues, then release its model and device allocations. Re-check actual free memory before loading the next service. Document cold-start cost and cache loss. Reject or queue work explicitly while draining. Never evict active text slots.
3. **Concurrent residency last.** Add a shared per-device reservation ledger before KV and expert-cache sizing. Account for text weights, draft and vision allocations, maximum committed KV growth, graph buffers, image phase peaks, external allocators, fragmentation and driver reserve. Check physical free memory and largest allocation. Preserve configured text guarantees. If either budget is unknown, refuse mixed operation.
4. **Compute fairness.** A resident image model can still stall decoding. In a native scheduler, bound submissions, yield after a measured block group, and resume with saved latent, position in the step, residual and job state. Include decoder tiles. Separate scheduling from sampling math. A monolithic library call offers no guaranteed block-level preemption. Disable mixed operation if a text latency budget cannot be met.

Size reservations from the maximum over actual overlapping lifetimes. Count retained weights in every phase in which they remain allocated.

```text
image_reservation = max over phases (
    resident_weights + live_conditioning + live_latents
    + operator_scratch + staging + outstanding_copies + retained_graph_memory
)
admit if text_commitment + image_reservation + other_usage + safety_margin
         <= physical_device_budget
```

In [L0Runtime](../src/l0_runtime.cpp), `check_vram_budget` tracks local allocations. Another worker is outside that counter. Virtual KV address reservation is different from physical commitment, and unmapping a range can leave physical pages cached in the pool. Reconcile estimates with driver measurements without double-counting existing allocations. Reserve host memory separately.

## Native Level Zero port

Prove that a native stage buys useful capacity, latency or operational simplicity before taking on permanent kernel maintenance. A good first target is **one Ideogram block**, fed frozen hidden states and timestep data. A full denoising pass becomes measurable before the encoder and decoder exist in C++.

### Kernel and runtime inventory

| Problem | Local starting point | Work still required |
|---|---|---|
| Dense projections | [`vis_gemm_bf16_bias`](../kernels/qwen4_vision.cl) uses 64 × 64 BF16 XMX tiles with FP32 accumulators, K divisible by 8. [`qwen4_bf16_linear_xmx_bf16`](../kernels/qwen4_ops.cl) is biasless with K divisible by 32. | Validate layout, tails, bias, strides and epilogues on the actual matrices. Project QKV together and benchmark fused gate/up. H3 QKV width is 21,504, Ideogram's is 13,824. Test the large 53,248-input caption projection separately. |
| Joint attention | [Qwen4 vision](../src/qwen4_vision.cpp) already computes bidirectional QK, softmax and PV in chunks of 64 queries. [Vision geometry](../src/qwen4_vision_residency.hpp) fixes 16 heads of width 72 padded to 96. [`attn_prefill_gqa_xmx_d128`](../kernels/xe2_ops.cl) demonstrates online softmax in a causal kernel. | Implement noncausal multi-head attention with head width 256 first, then 128. Use the correct scale, rotary layout, valid rows and per-segment bounds. Causal GQA, QSA sparsity, decode KV reads and vision scale constants would change the result. |
| Normalization and position | Existing RMSNorm, residual and activation kernels give arithmetic patterns. | Implement per-model scale/shift/gate order, sinusoidal timestep embedding, role embeddings, Q/K norms and 3D rotary maps. Preserve FP32 position math at large offsets. Test conventional LayerNorm separately. |
| Text conditioning | [LlamaDenseEngine](../src/llama_model.hpp) can omit the LM head. The [loader](../src/llama_model.cpp) requires XeBit layout. [Tokenizer](../src/tokenizer.cpp) has related Qwen machinery. | Add a dedicated encoder path for raw weights or an explicitly qualified conversion. Capture every required token and layer, omit generation state and validate IDs, mask and positions. The existing final residual and last logits cannot supply the taps. |
| Decoder | Image input uses [stb_image](../third_party/stb_image.h). There is no general latent decoder in the tree. | Implement KL-VAE convolution, residual, normalization, upsampling and attention for the chosen Ideogram weights. Derive the exact list from the decoder config. Add shape-aware scratch and a PNG writer. H3 requires a distinct ViT decoder with its own register tokens and tiling rules. |
| Submission | [L0Runtime](../src/l0_runtime.hpp), [command pipeline](../src/xe_core/command_pipeline.hpp), [step graph cache](../src/xe_core/step_graph_cache.hpp) | Start with immediate commands. Add replay after profiling, with stable addresses and a single submission owner. Keep new image policy outside xe-core. |

For a correctness baseline, tile queries and keep the score slab bounded. For production, tile both queries and keys and maintain a running row maximum, exponential sum and weighted-value accumulator in FP32, following the [FlashAttention algorithm](https://arxiv.org/abs/2205.14135). Specify all-masked behavior, tails and mixed-length rows explicitly. One byte per entry in a 65,536 × 65,536 segment mask costs 4 GiB before text. Its element count overflows 32-bit unsigned arithmetic. Use checked 64-bit addressing and compare segment ranges inside the tile. Skip the mask for one unpadded segment. At head width 256, split the output accumulator across lanes or smaller tiles to meet the spill gate. Compare against a scalar reference and optionally a oneDNN graph with the same masks and precision.

Introduce the denoiser behind a **stage boundary**. In the development harness, import projected conditioning and initial noise and export the final latent to the reference decoder. For a hybrid runtime, use an explicit component API such as the functions illustrated in the [sd.cpp component workflow](https://github.com/leejet/stable-diffusion.cpp/blob/626a336/dgl-templates/ideogram4/ideogram4-6-txt2img.dgl) only after confirming that the pinned API can export the required tensors and layouts. The high-level image call returns pixels. If separate access is impractical, use file-backed fixtures in the development harness and compare complete images separately. Avoid maintaining a fork solely to pass pointers between unrelated runtimes.

### Replay and memory lifetime

- Plan segmented weight slabs within `maxMemAllocSize`, reusable per-layer scratch and two FP32 latent buffers. At 1024², one Ideogram latent is 2 MiB. Moving a final latent once for validation is inexpensive in bytes compared with exchanging block activations hundreds of times.
- Bind graph caches to a loaded instance and arena lifetime. Use small shape/control keys for grid, sequence bucket, reference layout, precision, kernel variant and buffer parity. Keep step time, delta, seed and mutable indices in device buffers. Recorded scalar arguments are fixed. If a step changes an output-head pointer, use a stable table and index or an explicit graph variant.
- Submit one step or measured block group at a time. Drain outstanding replay before moving weights, reusing a graph slot or reallocating scratch. The [bounded graph cache](../src/xe_core/step_graph_cache.hpp) tracks retirement. Drop graphs on arena replacement and model reload.
- Respect queue ownership on success, exceptions and cancellation. Immediate `h2d` and `d2h` staging must outlive `sync()`. Recorded queues require completion through their fences or `sync_queue()`. Copy-engine work needs the matching event or `sync_bcs()`. Avoid a host round trip in the denoising loop.

### Packaging and release boundaries

For **native** kernels use a separately versioned optional image pack. Add top-level OpenCL sources and exact kernel counts in [build_all.sh](../kernels/build_all.sh). Require zero spill on both `bmg_g21` and `bmg_g31`, check the SPIR-V path and retain the [load-time spill gate](../src/kernel_spill_gate.hpp). Apply full dispatch coverage. Add a decode-specific twin only when that dispatch actually exists.

Listing an optional stem in [install.sh](../install.sh) alone will not deliver it. Extend selected-pack download, SHA-256 verification, local build, installation, [release bundle](../tools/package_release_bundle.sh), [Docker packaging](../Dockerfile) and [manifest tests](../tests/test_kernel_manifest.py) together. Preserve the 78-file text pack and text-only container footprint. Fail clearly if native image support is selected without a compatible pack. External backend support must be labeled separately from native zero-spill coverage.

## Implementation roadmap

Use the single-B70 ComfyUI case for scheduling lessons. Freeze **Ideogram 4.6 Dev** inputs for all correctness tests. The native denoiser prototype ends at phase 2. The first independent text-to-PNG MVP ends at phase 3. Vulkan and SYCL comparisons can run alongside this work and never block the native build.

| Phase | Deliverable | Exit criterion |
|---|---|---|
| 0 · Establish references | Pin source and model revisions, confirm permitted use, select an Arc and collect an offline case with exact caption, token IDs, schedule, noise, latent and expected RGB. Optionally capture an upstream C++ run. | A reproducible image, per-component placement and peak memory are recorded. If the chosen model cannot be used, prove transport on the open fixture and leave the target unqualified. |
| 1 · Plan memory | Default-off build, CPU manifest inspector, request/result, fake worker, byte-accurate phase lifetimes, aligned placement and peak checks. | Invalid inputs fail before device allocation. A clean text build works without image dependencies. The planner tests near-limit shapes, scratch reuse, retained weights and cancellation. |
| 2 · Native denoiser | One BF16 OpenCL C block on frozen inputs, then 34 blocks and all 12 steps with imported conditioning. Decode the exported latent with the trusted reference. | Compare intermediate results, image and memory with the reference. Both compilation targets pass the spill gate. Verify no weight transfers during the loop. |
| 3 · Local MVP | Add Qwen3-VL text-only conditioning, the exact 13 taps, projection, KL decoder and CPU PNG writer. One native CLI request, one GPU, 1024², explicit prompt, one seed. | Reproduce an Ideogram image on a named Arc without Python. Record precision, cold/warm times, actual peaks and each transfer. Verify encoder release and a second seed. |
| 4 · Increase capacity | Precompute modulation, bound attention and VAE scratch, add conditioning reuse, then test group-128 INT8. Compare FFN-only XeBit4 if needed. Extend the size grid incrementally. | Publish only measured combinations of card, weight pack, prompt bound, decode plan and resolution. Verify quality against BF16, predictable refusal and repeated high-resolution requests. |
| 5 · Integrated service | Add image-only HTTP, authenticated mixed routing on separate devices, discovery, metrics, queue limits, failure recovery and optional packages. Add replay if profiles justify it. | Text behavior is unchanged by default. Overload, worker failure and cancellation release resources. A mixed-service soak demonstrates bounded memory and acceptable chat latency. |
| 6 · Extend deliberately | Single-reference Ideogram edits, Snapback, more sizes, optional prompt writing, then multiple references. Evaluate shared-device scheduling separately. Run authorized H3 as a separate model project with independent evidence. | Each advertised capability has its own fixtures, memory limit and compatibility record. H3 promotion requires six-head parity, correct internal canvas, decoder tiling and deployment rights. |

**Engineering effort, for planning only.** With one experienced GPU engineer, Linux, available hardware and authorized checkpoints, allow days for fixtures and several weeks for a useful denoiser experiment. Budget months for a native end-to-end implementation and validation. Re-estimate after the first width-256 attention kernel and full-resolution VAE prototype. A standalone sd.cpp adapter could be a separate 2–4 week experiment if an earlier C++ demo is valuable. That estimate excludes the native work, vendor agreements and driver fixes.

**Suggested optimization rule.** Before adding a second quantization scheme or replay mode, set a threshold. One reasonable example is at least 20% lower warm end-to-end latency at equal quality, or a full new usable card or resolution tier at comparable latency. At the historical 4 MP median per-job sampling share of 22.9%, even doubling sampler speed yields only `1 / (0.771 + 0.229 / 2) ≈ 1.13×` overall if everything else stays constant. That example is specific to H3. Recalculate it for the native Ideogram run. Profile the encoder, decoder and offload first. A kernel-only win can disappear in the complete request.

## Verification and release criteria

### Separate implementation correctness from model quality

Identical seeds across PyTorch, ComfyUI, ggml and a new native generator do not guarantee identical random tensors. Freeze the initial noise **bytes**, order of any reference-posterior draws, scheduler values and caption. Define a native RNG contract including normal sampling, counter mapping, shape order and version. Keep restricted reference assets local. Use tiny synthetic fixtures in public CPU tests.

| Level | Evidence to collect | Failure condition |
|---|---|---|
| Input and packing | Token IDs, exact prompt bytes, tap order, segment and role IDs, positions, patch round trips, time grid and step-to-head selection | Any structural mismatch, accidental truncation or changed reference order |
| Numeric reference | Selected encoder rows, normalized conditioning, Q/K after rotary encoding, attention output, block 0 and final block, velocity and updated latent at each step, pre-clamp RGB | Non-finite values or error above a predeclared budget. Track max absolute error and relative L2 with a defined zero-norm case. Compare the first deviating stage. |
| Lossy variants | Exact unpacked values and scales against a same-format CPU implementation, then FP32/BF16 comparison and paired images | Packing mismatch, unacceptable drift, or systematic degradation on typography, detail or color. Do not equate lossy output with native precision. |
| Image behavior | RGB checksums for deterministic repeats on the same backend, dimensions, blank-frame detection, OCR on quoted text, color patches, scene layout and blinded review | Regressions hidden by a global similarity score. For edits, check changed areas and unchanged areas separately with Snapback both off and on. |
| Service | Mock backend tests for wrong model, unsupported flags, authentication, short reads, duplicate job IDs, oversized shapes, full queue, client disconnect, timeout, failed warm-up, restart and cancellation in each phase | Unbounded memory, leftover reservations, bad result ownership, text starvation or a request routed to the wrong service |

Derive floating-point budgets from an independent reference and permitted reduction-order variants on a calibration set, freeze them, then evaluate held-out cases. Require exact agreement for deterministic layout operations and unchanged native arithmetic. Mark changed arithmetic explicitly. A matching seed or a visually attractive sample cannot establish tensor parity.

### A repeatable measurement plan

- Record GPU name and count, driver, runtime, power mode, display use, host RAM, source and model revisions, backend and placements, file formats, precision, seed/noise digest, actual token counts, steps, internal canvas and final output size. Record tiling and any fallbacks. Use public-safe identifiers.
- Exercise 512² as a debug shape, then 1024², 1536 × 1024, 2048², 3072² and 4096² where supported. Add a portrait, a long prompt, typography, multiple seeds and a reference edit. For H3 cover its intended working sizes and resize rules. Report unsupported and out-of-memory cells. Separate debug cases from advertised quality.
- Locate the practical limit without exhausting a live server. On a dedicated test card, log bytes by phase and largest single allocation, synchronize at phase boundaries, and sample driver usage alongside the allocator ledger. Sweep sizes from small to large. Stop before breaching the reserved margin. Refine the last interval on the 16-pixel grid, retest neighboring sizes around changes in kernel or tile selection, then repeat with long prompts and successive seeds. Record both the largest validated image and the largest image with zero DiT reloads. Report the first refused shape and the limiting buffer.
- Compare cold startup and warm repeats. A proposed initial protocol uses three fresh starts and ten paired warm runs per shape, alternating backend order. Publish raw counts, median and range. Collect a larger sustained run before estimating tail percentiles. Report seconds per image, images per minute, queue delay, loading, text encoding, reference encoding, per-step time, VAE, PNG/transfer, peak VRAM, host RSS and transferred bytes. Use synchronized wall time outside intrusive profiling.
- Test text-only, image-only, both services idle, and mixed load with a fixed arrival trace. Measure chat time to first token, p99 time between tokens, request failures and available context. Agree on an acceptable regression budget before enabling mixed mode. Use [the existing release benchmark](../tools/xe_release_bench.py) with real model-card sampling and full-context sweeps for text. Reserve greedy runs for token parity. Label every capacity simulation with its actual host GPU.

For implementation PRs, register new CPU tests in [cpu_suites.py](../tests/cpu_suites.py). Build from [the HTTP boundary tests](../tests/test_http_boundary_cpu.cpp) and [vision residency GPU tests](../tests/test_qwen4_vision_residency_gpu.cpp). Add an image-specific smoke matrix to cover the image pipeline independently. Run [the static audit](../tests/audit_static.py), kernel manifest checks, relevant CPU suites and existing [release smoke matrix](../tests/release_smoke_matrix.py). For kernel changes rebuild both AOT targets and test replay on/off. Verify text-only installation, image-enabled installation, absence of the optional worker, and mismatched or missing kernel packs.

**First engineering task.** Capture one authorized 1024² Ideogram case, build a byte-accurate phase planner from its tensor headers and run one BF16 block via Level Zero. Use the same frozen inputs to prove that the second seed needs neither another encoder pass nor another full transformer upload when the decoder fits. Promote a resolution only after measuring the entire path through PNG output.
