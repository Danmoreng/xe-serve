#!/usr/bin/env python3
"""Serve BF16 Qwen4 image embeddings from the Arc GPU over a local Unix socket."""

import argparse
import base64
import hashlib
import io
import json
import os
import signal
import socketserver
import struct
import time
from collections import OrderedDict
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeVisionModel,
    Qwen4MoeVisionRotaryEmbedding,
)

HEADER = struct.Struct('<4i')
LENGTH = struct.Struct('<I')
MAX_URL_BYTES = 12 * 1024 * 1024
MAX_SOURCE_PIXELS = 20 * 1024 * 1024
MAX_CACHE_BYTES = 128 * 1024 * 1024
IMAGE_PIXELS = 1_048_576
XPU = torch.device('xpu:0')


class VisionEncoder:
    def __init__(self, checkpoint, processor_config):
        config = json.loads((checkpoint / 'config.json').read_text())
        if config['image_token_id'] != 248056 or config['text_config']['hidden_size'] != 2048:
            raise ValueError('This encoder requires the supported Qwen4-35B-A3B checkpoint')
        config = Qwen4MoeVisionConfig(**config['vision_config'])
        config._attn_implementation = 'sdpa'
        with torch.device('meta'):
            model = Qwen4MoeVisionModel(config)
        model.rotary_pos_emb = Qwen4MoeVisionRotaryEmbedding(config).to(XPU)

        weights = json.loads((checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
        shards = {}
        for key, shard in weights.items():
            if key.startswith('model.visual.'):
                shards.setdefault(shard, []).append(key)
        state = {}
        for shard, keys in shards.items():
            with safe_open(checkpoint / shard, framework='pt', device='cpu') as src:
                for key in keys:
                    tensor = src.get_tensor(key)
                    if tensor.dtype != torch.bfloat16:
                        raise ValueError(f'Expected BF16 for {key}')
                    state[key.removeprefix('model.visual.')] = tensor.to(XPU)
        model.load_state_dict(state, strict=True, assign=True)
        self.model = model.eval()
        settings = json.loads(processor_config.read_text())
        settings = settings.get('image_processor', settings)
        settings['size']['longest_edge'] = IMAGE_PIXELS
        self.processor = Qwen2VLImageProcessor.from_dict(settings)
        self.cache = OrderedDict()
        self.cache_bytes = 0

    @torch.inference_mode()
    def encode(self, url):
        prefix, separator, encoded = url.partition(b',')
        if not separator or not prefix.startswith(b'data:image/') or not prefix.endswith(b';base64'):
            raise ValueError('Expected an image data URL with base64 payload')
        data = base64.b64decode(encoded, validate=True)
        digest = hashlib.sha256(data).digest()
        if digest in self.cache:
            self.cache.move_to_end(digest)
            return self.cache[digest]

        begin = time.monotonic()
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > MAX_SOURCE_PIXELS:
                raise ValueError('Image exceeds the decoded pixel limit')
            inputs = self.processor(images=image.convert('RGB'), return_tensors='pt')
        grid = inputs.image_grid_thw
        time_axis, height, width = grid.tolist()[0]
        merge = self.model.config.spatial_merge_size
        height, width = height // merge, width // merge
        rows = height * width
        if time_axis != 1 or not 1 <= rows <= 1024:
            raise ValueError('Invalid Qwen4 image grid')
        pixels = inputs.pixel_values.to(XPU, dtype=torch.bfloat16)
        embeddings = self.model(pixels, grid_thw=grid.to(XPU)).pooler_output.contiguous().cpu()
        if embeddings.shape != (rows, 2048) or embeddings.dtype != torch.bfloat16:
            raise RuntimeError('Unexpected Vision encoder shape or dtype')
        if not torch.isfinite(embeddings).all():
            raise RuntimeError('Vision encoder produced invalid values')
        result = HEADER.pack(0, rows, height, width) + digest + embeddings.view(torch.uint16).numpy().tobytes()
        while self.cache_bytes + len(result) > MAX_CACHE_BYTES:
            _, previous = self.cache.popitem(last=False)
            self.cache_bytes -= len(previous)
        self.cache[digest] = result
        self.cache_bytes += len(result)
        print(json.dumps({'grid': [height, width], 'tokens': rows, 'device': str(XPU),
                          'seconds': round(time.monotonic() - begin, 3),
                          'xpu_peak_bytes': torch.xpu.max_memory_allocated(XPU)}), flush=True)
        return result


class VisionConnection(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(30)
        try:
            (size,) = LENGTH.unpack(self.rfile.read(LENGTH.size))
            if not 1 <= size <= MAX_URL_BYTES:
                raise ValueError('Image data URL exceeds the size limit')
            url = self.rfile.read(size)
            if len(url) != size:
                raise ValueError('Incomplete image data URL')
            response = self.server.encoder.encode(url)
        except (ValueError, OSError, struct.error) as error:
            message = str(error).encode('utf-8')[:256] or b'Invalid image'
            response = HEADER.pack(1, len(message), 0, 0) + message
        except Exception as error:
            print(f'Vision encoding failed: {error}', flush=True)
            message = b'GPU vision encoding failed'
            response = HEADER.pack(1, len(message), 0, 0) + message
        try:
            self.wfile.write(response)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('processor_config', type=Path)
    parser.add_argument('socket', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.xpu.is_available():
        raise RuntimeError('The Intel XPU device is required')
    encoder = VisionEncoder(args.checkpoint, args.processor_config)
    os.umask(0o077)
    with socketserver.UnixStreamServer(str(args.socket), VisionConnection) as server:
        server.encoder = encoder
        def terminate(_signal, _frame):
            raise SystemExit(0)
        signal.signal(signal.SIGTERM, terminate)
        print(json.dumps({'ready': True, 'device': torch.xpu.get_device_name(XPU),
                          'xpu_weight_bytes': torch.xpu.memory_allocated(XPU)}), flush=True)
        try:
            server.serve_forever()
        finally:
            args.socket.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
