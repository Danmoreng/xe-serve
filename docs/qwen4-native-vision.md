# Native Qwen4 vision

The Qwen4-35B-A3B server can accept PNG, JPEG, BMP and GIF image data URLs in
`/v1/chat/completions`. The C++ process decodes and prepares RGB pixels, then
runs the BF16 vision tower on the decoder's Intel GPU through Level Zero.
The server serializes both paths on the same runtime. GIF input uses its first
frame.

Use the XeBit checkpoint as `--model` and a checkpoint with the original
BF16 `model.visual.*` tensors as `--vision-weights`. The latter can be the
vLLM checkpoint. The loader only uploads the vision tensors. Serve with one
GPU, one request slot and no DFlash. Built-in MTP is supported.

## Build and run

The C++ build needs CMake, a C++20 compiler, Level Zero headers and loader,
and OpenSSL development files. The engine needs only the native binary,
runtime libraries, kernels and checkpoints. Build the new vision modules
locally with `ocloc` and Python 3 for the build script. Intel ocloc
26.44.40734.8 with IGC 2.43.9 passes the full Xe2 spill gate.

```bash
./kernels/build_all.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
build/xe-serve serve --model /path/to/xebit4 \
  --vision-weights /path/to/qwen4-with-bf16-vision \
  --kernels kernels --mtp-k 2 --host 127.0.0.1
```

The released v0.4.2 kernel archive predates the two vision modules
`qwen4_vision_encoder` and `qwen4_vision_rope`. To compile just those
modules alongside a verified decoder kernel pack, use
`ONLY_STEMS=qwen4_vision_encoder,qwen4_vision_rope ./kernels/build_all.sh`.

Image requests accept up to 12 MiB per data URL. Smart resizing targets
65,536 to 1,048,576 pixels in multiples of 32. The expanded image rows
count towards the context limit. Vision still uses separate QK, softmax
and PV dispatches. BF16 embeddings are copied to the host before the
decoder's existing input staging.

## Validation tools

Build with `-DXE_SERVE_VISION_TESTS=ON` to enable two standalone tools.

```bash
build/test_qwen4_vision /path/to/xebit4 /path/to/qwen4-with-bf16-vision
build/test_qwen4_vision_gpu kernels /path/to/qwen4-with-bf16-vision \
  /path/to/image.data-url /path/to/embeddings.bf16
python3 tests/test_vision_http.py --base http://127.0.0.1:8000
```

The GPU test reads a text file containing one complete data URL and
writes contiguous little-endian BF16 embeddings of shape
`[image_rows, 2048]`. It accepts repeated input/output pairs in one process
to measure warm runs without loading the tower again.
