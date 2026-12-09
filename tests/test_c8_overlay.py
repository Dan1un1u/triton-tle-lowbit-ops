import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PIPELINE = (Path(__file__).resolve().parents[1]
            / "src/lowbit_ops/backends/ascend_910c/c8_pipeline")


class C8OverlayTest(unittest.TestCase):
    def test_clean_checkout_assembles_pinned_worker(self):
        pins = json.loads((PIPELINE / "evidence/overlay-sha256.json").read_text())
        self.assertEqual(len(pins), 64)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "worker"
            subprocess.run([sys.executable, str(PIPELINE / "prepare_overlay.py"), str(output)],
                           cwd=directory, check=True, capture_output=True)
            actual = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in output.iterdir()}
        self.assertEqual(actual, pins)
