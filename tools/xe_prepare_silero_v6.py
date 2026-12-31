#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Export a specific, user-supplied faster-whisper Silero VAD v6 graph.

Offline only. Requires numpy, onnx and safetensors. No model download,
execution of graph operators, external tensor files or runtime ONNX dependency.
"""
import argparse
import hashlib
from pathlib import Path


DIGEST = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"


def convert(blob: bytes) -> bytes:
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError("expected the pinned silero_vad_v6.onnx from faster-whisper")
    import numpy as np
    import onnx
    from safetensors.numpy import save

    graph = onnx.load_model_from_string(blob).graph
    data = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}

    def tensor(key, *shape):
        value = data[key]
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"invalid tensor {key}")
        return value

    out = {"basis": tensor("encoder.feature_extractor.forward_basis_buffer", 258, 1, 256)[:, 0]}
    for i, (in_size, out_size) in enumerate(((129, 128), (128, 64), (64, 64), (64, 128))):
        prefix = f"encoder.conv_layers.{i}"
        out[f"conv.{i}.w"] = tensor(prefix + ".weight", out_size, in_size, 3).transpose(0, 2, 1)
        out[f"conv.{i}.b"] = tensor(prefix + ".bias", out_size)

    # Keep ONNX gate order (input, output, forget, cell), with contiguous
    # output channels to feed a single recurrent workgroup.
    out["lstm.w"] = np.concatenate(
        [tensor(f"onnx::LSTM_{j}", 1, 512, 128)[0].T for j in (209, 210)], axis=0
    )
    out["lstm.b"] = tensor("onnx::LSTM_211", 1, 1024).reshape(2, 512).sum(axis=0)
    out["score.w"] = tensor("decoder.conv1d.weight", 1, 128, 1).reshape(128)
    out["score.b"] = tensor("decoder.conv1d.bias", 1)
    return save({name: np.ascontiguousarray(array) for name, array in out.items()},
                metadata={"format": "xe-silero-v6-16k-1"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.graph.open("rb") as source:
        blob = source.read((2 << 20) + 1)
    if len(blob) > (2 << 20):
        raise ValueError("input graph exceeds 2 MiB limit")
    encoded = convert(blob)
    with args.output.open("xb") as target:
        target.write(encoded)


if __name__ == "__main__":
    main()
