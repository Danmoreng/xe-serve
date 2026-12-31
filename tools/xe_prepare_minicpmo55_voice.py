#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Offline, torch-free preparation of the pinned MiniCPM-o 5.5 causal voice.

Input is the public base revision 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be.
Only the offline tool needs NumPy, SciPy, soundfile and ONNX Runtime (CPU).
The runtime reads a single data-only safetensors file. No model repo imports,
network fetches, YAML constructors or arbitrary checkpoint globals.
"""
import argparse
import collections
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import struct
import tempfile
import zipfile

HASHES = {
    "flow.pt": "15ccff24256ff61537c7f8b51e025116b83405f3fb017b54b008fc97da115446",
    "hift.pt": "70997e384cb034fa9a33c875f357e4f3809defb46116fabed8ae31d57e9a02ec",
    "speech_tokenizer_v2_25hz.onnx": "d43342aa12163a80bf07bffb94c9de2e120a8df2f9917cd2f642e7f4219c6f71",
    "campplus.onnx": "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73",
}


def checked_bytes(path):
    if path.stat().st_size > 640_000_000:
        raise ValueError(f"Oversized asset {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[path.name]:
        raise ValueError(f"Unsupported StepAudio2 asset revision for {path.name}")
    return data


class TensorIndex(pickle.Unpickler):
    """Read only the three descriptors used by the hash-checked archives."""
    def find_class(self, module, name):
        return {
            ("collections", "OrderedDict"): collections.OrderedDict,
            ("torch", "FloatStorage"): "F32",
            ("torch._utils", "_rebuild_tensor_v2"): self.tensor,
        }[module, name]

    def persistent_load(self, item):
        tag, kind, key, _, count = item
        if tag != "storage" or kind != "F32" or not key.isdecimal():
            raise ValueError("Invalid storage")
        return key, count

    @staticmethod
    def tensor(storage, offset, shape, strides, *_):
        key, count = storage
        expected = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
        if offset or math.prod(shape) != count or strides != expected:
            raise ValueError("Expected complete contiguous tensor storage")
        return key, shape


def weights(path):
    import numpy as np
    # Check the very same immutable bytes we decode, before reading any pickle.
    with zipfile.ZipFile(io.BytesIO(checked_bytes(path))) as z:
        prefix = z.namelist()[0].split("/")[0]
        index = TensorIndex(io.BytesIO(z.read(prefix + "/data.pkl"))).load()

        def read(name):
            key, shape = index[name]
            return np.frombuffer(z.read(prefix + "/data/" + key), dtype="<f4").reshape(shape)

        for name in index:
            suffix = ".parametrizations.weight.original1"
            if name.endswith(".parametrizations.weight.original0"):
                continue
            x = read(name)
            if name.endswith(suffix):
                g = read(name[:-1] + "0")
                norm = np.linalg.norm(x.astype(np.float64), axis=(1, 2), keepdims=True)
                x = (x * (g / norm)).astype(np.float32)
                name = name[:-len(suffix)] + ".weight"
            # Store linear weights as [K,N] and convolution weights as
            # [tap,C_in,C_out]. Both feed the same row-major Level Zero GEMM.
            if x.ndim == 3:
                x = x.transpose(2, 1, 0)
            elif x.ndim == 2 and name.endswith(".weight") and name != "input_embedding.weight":
                x = x.T
            yield path.stem + "." + name, x


def spectrogram(x, fft, hop, pad, power):
    import numpy as np
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, pad, mode="reflect"), fft)[::hop]
    z = np.fft.rfft(frames * np.hanning(fft + 1)[:-1])
    energy = np.abs(z) ** 2
    return (energy if power else np.sqrt(energy + 1e-9)).astype(np.float32)


def mel_filters(rate, fft, bins, maximum):
    import numpy as np
    # Slaney's linear scale up to 1 kHz, logarithmic above.
    step = math.log(6.4) / 27.0
    m = np.linspace(0, 15 + math.log(maximum / 1000) / step, bins + 2)
    hz = np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * step))
    d = np.diff(hz)
    ramps = hz[:, None] - np.fft.rfftfreq(fft, 1 / rate)
    w = np.maximum(0, np.minimum(-ramps[:-2] / d[:-1, None], ramps[2:] / d[1:, None]))
    return (w * (2 / (hz[2:] - hz[:-2]))[:, None]).astype(np.float32)


def speaker_features(audio):
    import numpy as np
    x = np.lib.stride_tricks.sliding_window_view(audio, 400)[::160]
    x = x - x.mean(axis=1, keepdims=True)
    x = x - 0.97 * np.pad(x, ((0, 0), (1, 0)), mode="edge")[:, :-1]
    power = abs(np.fft.rfft(x * np.hanning(400)**0.85, 512))**2
    axis = np.log1p(np.fft.rfftfreq(512, 1 / 16000) / 700)
    points = np.linspace(math.log1p(20 / 700), math.log1p(8000 / 700), 82)
    w = np.maximum(0, 1 - np.abs(points[1:-1, None] - axis) / (points[1] - points[0]))
    values = np.log(np.maximum(power @ w.T, np.finfo(np.float32).eps))
    return (values - values.mean(0)).astype(np.float32)


def condition(root, prompt, seconds):
    import numpy as np
    import onnxruntime as ort
    from scipy.signal import resample_poly
    import soundfile as sf

    with sf.SoundFile(prompt) as f:
        rate = f.samplerate
        if not 8000 <= rate <= 192000 or not 1 <= f.channels <= 2:
            raise ValueError("Expected mono or stereo reference audio")
        x = f.read(round(seconds * rate), dtype="float32", always_2d=True).mean(1)
    if len(x) < rate or not np.isfinite(x).all() or x.std() < 1e-5:
        raise ValueError("Need at least one second of speech")
    audio = resample_poly(x, 16000, rate)
    spec = spectrogram(audio, 400, 160, 200, True)[:-1]
    features = np.log10(np.maximum(1e-10, mel_filters(16000, 400, 128, 8000) @ spec.T))
    features = (np.maximum(features, features.max() - 8) + 4) / 4
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3

    def infer(name, **inputs):
        model = ort.InferenceSession(checked_bytes(root / name), sess_options=options,
                                     providers=["CPUExecutionProvider"])
        return model.run(None, inputs)[0]

    codes = infer("speech_tokenizer_v2_25hz.onnx", feats=features[None],
                  feats_length=np.array([features.shape[1]], dtype=np.int32)).flatten()
    if not 3 <= codes.size <= 150 or not (0 <= codes.min() and codes.max() < 6561):
        raise ValueError("Unexpected S3 reference codes")
    speaker = infer("campplus.onnx", input=speaker_features(audio)[None]).flatten()
    energy = spectrogram(resample_poly(x, 24000, rate), 1920, 480, 720, False)
    mel = np.log(np.maximum(1e-5, energy @ mel_filters(24000, 1920, 80, 8000).T))
    mel = np.pad(mel, ((0, max(0, 2 * len(codes) - len(mel))), (0, 0)), mode="edge")
    yield "voice.codes", codes.astype("<i4")
    yield "voice.speaker", speaker / np.linalg.norm(speaker)
    yield "voice.mel", mel[:2 * len(codes)]


def write_file(output, tensors):
    import numpy as np
    header = {"__metadata__": {"format": "xe-minicpmo55-token2wav-v1"}}
    size = 0
    with tempfile.TemporaryFile(dir=output.parent) as blob:
        for name, value in tensors:
            x = np.ascontiguousarray(value, dtype="<i4" if name == "voice.codes" else "<f4")
            if name in header or not np.isfinite(x).all():
                raise ValueError(f"Invalid tensor {name}")
            header[name] = dict(dtype="I32" if name == "voice.codes" else "F32",
                                shape=list(x.shape), data_offsets=[size, size + x.nbytes])
            blob.write(x)
            size += x.nbytes
        data = json.dumps(header, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 8)
        blob.seek(0)
        temp = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
        try:
            with temp:
                temp.write(struct.pack("<Q", len(data)))
                temp.write(data)
                while part := blob.read(8 << 20):
                    temp.write(part)
            # Do not silently overwrite an existing voice.
            os.link(temp.name, output)
        finally:
            os.unlink(temp.name)
    print(f"{len(header) - 1} tensors, {size} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Base model assets/token2wav_causal_vocoder")
    parser.add_argument("prompt", type=Path, help="An approved speech reference WAV")
    parser.add_argument("output", type=Path, help="New voice safetensors file")
    parser.add_argument("--seconds", type=float, default=4.65)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 5.9:
        parser.error("--seconds must be between 1 and 5.9")

    def tensors():
        yield from condition(args.assets, args.prompt, args.seconds)
        for file in ("flow.pt", "hift.pt"):
            yield from weights(args.assets / file)
    write_file(args.output, tensors())


if __name__ == "__main__":
    main()
