# Qwen4-35B-A3B vision

The Qwen4 vision worker runs the original BF16 vision tower on Intel Arc through PyTorch XPU. It sends projected image embeddings to the native xe-serve decoder over a Unix socket. Both processes use the same GPU. The decoder applies three-axis M-RoPE in full attention and the QSA indexer, keeps logical KV slots contiguous, and supports MTP and image-aware prefix caching. Text-only serving retains the original OpenCL kernels.

The vision configuration supports one request slot on one Xe2 GPU. The input is an OpenAI `image_url` part containing a base64 data URL. Use PNG, JPEG, or WebP still images. The worker caps the processed image size at 1,048,576 pixels. Xe-serve supports mixed text and image parts in user and tool messages and returns regular chat-completions responses.

## Run

Build xe-serve and the Xe2 kernels as usual. The additional `qwen4_vision_rope` module is included in `kernels/build_all.sh`. With existing kernel artifacts, set `ONLY_STEMS=qwen4_vision_rope` for an incremental kernel build.

The worker needs [PyTorch with Intel XPU support](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html), Pillow, safetensors and a Transformers checkout with `Qwen4MoeVisionModel`. The branch was tested with PyTorch 2.15.0+XPU and Transformers [e5f7ee3](https://github.com/huggingface/transformers/commit/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda). The checkpoint for the worker must contain the original BF16 `model.visual.*` shards and the index. The published Qwen4 XeBit4 checkpoint provides the decoder weights. Keep the worker's processor settings from the original Qwen4 checkpoint.

```bash
vision_dir=$(mktemp -d)
printf '%s\n' "$vision_dir/encoder.sock"
python tools/qwen4_vision_server.py \
  /path/to/original-qwen4 /path/to/original-qwen4/preprocessor_config.json \
  "$vision_dir/encoder.sock"
```

In another terminal, pass the printed socket path to the decoder.

```bash
XE_QWEN4_VISION_SOCKET=/path/to/encoder.sock ./build/xe-serve serve \
  --model /path/to/qwen4-xebit4 --kernels ./kernels \
  --host 127.0.0.1 --port 8000 --served-model-name Qwen4-35B-A3B-XeBit4 \
  --max-concurrent 1 --max-seq 262144 --prefill-chunk 2048 --mtp-k 2 --ngram-residency nvme
```

The worker reserves GPU space alongside the decoder. On the tested B70, the XeBit4 decoder allocated 24.76 GiB at a 262,144-token context and the vision worker peaked at about 1 GiB with a screenshot. Choose context and prefill sizes within the combined available memory.

## Verify

`tests/test_vision_http.py` generates two images with the same dimensions and swapped shapes. It sends both images through the chat endpoint, checks that the image content affects the answer, and verifies a cache hit on a follow-up. Run it against the configured server.

```bash
python tests/test_vision_http.py --base http://127.0.0.1:8000 --model Qwen4-35B-A3B-XeBit4

c++ -std=c++20 -O2 -Isrc tests/test_qwen4_vision.cpp \
  src/qwen4_vision.cpp src/tokenizer.cpp -o /tmp/test-qwen4-vision
/tmp/test-qwen4-vision /path/to/qwen4-xebit4
```
