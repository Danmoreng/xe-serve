# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Exercise the data-only speech import boundaries without model assets or optional packages."""

import io
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


class SpeechAssets(unittest.TestCase):
    def test_voice_descriptors(self):
        voice = runpy.run_path(str(TOOLS / "xe_prepare_minicpmo55_voice.py"))
        read = voice["checked_bytes"]
        with tempfile.TemporaryDirectory() as tmp:
            for filename in voice["HASHES"]:
                path = Path(tmp) / filename
                path.write_bytes(b"not the expected asset")
                with self.assertRaisesRegex(ValueError, "asset revision"):
                    read(path)
        index = voice["TensorIndex"](io.BytesIO(b""))
        with self.assertRaises(KeyError):
            index.find_class("unexpected_module", "unknown")
        storage = index.persistent_load(("storage", "F32", "12", None, 6))
        self.assertEqual(index.tensor(storage, 0, (2, 3), (3, 1)), ("12", (2, 3)))
        with self.assertRaises(ValueError):
            index.persistent_load(("storage", "F32", "missing", None, 6))
        for args in [(1, (2, 3), (3, 1)), (0, (2, 2), (2, 1)), (0, (2, 3), (1, 2))]:
            with self.assertRaises(ValueError):
                index.tensor(storage, *args)

    def test_vad_input(self):
        tool = TOOLS / "xe_prepare_silero_v6.py"
        with tempfile.TemporaryDirectory() as tmp:
            graph = Path(tmp) / "graph.onnx"
            output = Path(tmp) / "vad.safetensors"
            for n, reason in [(0, "pinned"), (2 << 20, "pinned"), ((2 << 20) + 1, "exceeds")]:
                graph.write_bytes(bytes(n))
                result = subprocess.run([sys.executable, "-IS", tool, graph, output],
                                        timeout=20, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
