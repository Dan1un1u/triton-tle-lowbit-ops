import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import warnings

from lowbit_ops.ops.attention import paged_tuning as tuning


class PagedTuningTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "tiles.json"
        self.workload = {"queries": 8192, "keys": 32768}
        self.target = {"device": "board", "kernel_source": "old"}
        self.launch = dict(block_queries=64, block_keys=128, keys_per_split=None,
                           num_stages=2, num_warps=4, transpose_value_pages=False, query_head_group=1)
        self.path.write_text(json.dumps({
            "version": tuning.PROFILE_VERSION, "target": self.target,
            "profiles": [{"workload": self.workload, "selected": {"launch": self.launch}}],
        }))
        self.addCleanup(tuning._read_profile.cache_clear)
        self.addCleanup(tuning._matches_target.cache_clear)

    def test_source_fingerprint_ignores_line_endings_but_tracks_kernel_edits(self):
        device = SimpleNamespace(type="npu")
        root = self.path.parent
        package = Path(tuning.__file__).resolve().parents[2]
        shutil.copytree(package, root / "source", ignore=shutil.ignore_patterns("__pycache__"))
        source = root / "source"
        kernel = source / "ops/attention/npu.py"
        unix = kernel.read_bytes().replace(b"\r\n", b"\n")
        kernel.write_bytes(unix)
        expected = tuning._source_fingerprint(source, device)
        kernel.write_bytes(unix.replace(b"\n", b"\r\n"))
        self.assertEqual(tuning._source_fingerprint(source, device), expected)
        kernel.write_bytes(unix + b"# changed source\n")
        self.assertNotEqual(tuning._source_fingerprint(source, device), expected)

    def test_stale_source_warns_once_and_keeps_caller_tile(self):
        with patch.object(tuning, "_target", return_value=self.target | {"kernel_source": "new"}), \
             warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(2):
                self.assertIsNone(tuning.tuned_tile(self.path, "device", self.workload))
            self.assertEqual(len(caught), 1)
            self.assertIn("kernel_source", str(caught[0].message))
            self.assertIn("--autotune --graph", str(caught[0].message))

    def test_matching_target_selects_only_the_profiled_shape(self):
        with patch.object(tuning, "_target", return_value=self.target), warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(tuning.tuned_tile(self.path, "device", self.workload),
                             (64, 128, None, 2, 4, False, 1))
            self.assertIsNone(tuning.tuned_tile(self.path, "device", self.workload | {"keys": 1024}))
