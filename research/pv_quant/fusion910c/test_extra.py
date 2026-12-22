"""Unit tests for reserved input selection and arithmetic probes (no accelerator)."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_unseen  # noqa: E402
import campaign  # noqa: E402
import gate_variants  # noqa: E402
import reserved  # noqa: E402
import tasks  # noqa: E402


class Extend(unittest.TestCase):
    def test_no_repeat(self):
        rows = [("c", "C"), ("a", "A"), ("a2", "a"), ("d", "D"), ("e", "d")]
        picked, n = build_unseen.unused(
            rows, [("a", "A")], 2, lambda x: x[0], str.lower
        )
        self.assertEqual((picked, n), ([("c", "C"), ("d", "D")], 2))
        with self.assertRaises(AssertionError):
            build_unseen.unused(rows, rows, 1, lambda x: x[0], str.lower)

    def test_counts(self):
        with patch.dict(campaign.SETS):
            reserved.subset()
            groups = list(campaign.parts())
            self.assertEqual(len(groups), 4)
            indices = [int(s.split(":")[1]) for _, _, g in groups for s in g]
            self.assertEqual(indices, list(range(11)))
            sizes = [sum(int(s.split(":")[-1]) for s in g) for _, _, g in groups]
            self.assertEqual(sizes, [180, 192, 192, 128])
            self.assertEqual(sum(sizes), 692)

    def test_pins(self):
        self.assertEqual(
            [build_unseen.FIRST, build_unseen.SECOND],
            [tasks.MANIFESTS[k][2] for k in ("old", "fresh")],
        )
        self.assertNotIn(tasks.RESERVED, [build_unseen.FIRST, build_unseen.SECOND])
        with patch("tasks.trusted", side_effect=ValueError("test")) as source:
            with self.assertRaisesRegex(ValueError, "test"):
                tasks.select(Path("reserved692"), [("fresh", 1, 0, 1)])
            self.assertEqual(source.call_count, 1)
            self.assertEqual(source.call_args.args[-1], tasks.RESERVED)

    def test_unchanged_epilogue(self):
        source = (
            HERE.parents[2]
            / "backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/kernels/swiglu_band.cce"
        )
        if not source.exists():
            self.skipTest("standalone replay directory without sealed C8 sources")
        raw = source.read_bytes().replace(b"\r\n", b"\n")
        got = dict(gate_variants.render(raw))
        self.assertEqual(tuple(got), gate_variants.NAMES)
        self.assertNotIn("vrec(gate", got["div"])
        self.assertIn("vrec(gate", got["newton"])
        self.assertEqual(got["peak"].count("vrec("), 2)
        for arm, body in got.items():
            self.assertIn("flagos_swiglu_band_" + arm + "(", body)
            self.assertEqual(
                body.split("    vbrcb(")[-1].replace("_band_" + arm + "(", "_band_32("),
                raw.decode().split("    vbrcb(")[-1],
            )
        with self.assertRaises(AssertionError):
            list(gate_variants.render(raw + b" "))


if __name__ == "__main__":
    unittest.main()
