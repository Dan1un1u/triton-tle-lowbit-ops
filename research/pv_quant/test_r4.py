"""Host checks. Run from the checkout with python -m unittest discover -s research/pv_quant."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import handoff
import r4_overlay
from r4_weights import pack, quantize_pair, signs, transform


class TestR4(unittest.TestCase):
    def test_paired_rotation_preserves_dot(self):
        generator = torch.Generator().manual_seed(7)
        x = torch.randn(4, 384, generator=generator)
        w = torch.randn(3, 384, generator=generator)
        for variant in r4_overlay.ROTATIONS:
            for rank in (0, 1):
                result = transform(x, variant, rank) @ transform(w, variant, rank).T
                torch.testing.assert_close(result, x @ w.T, atol=3e-5, rtol=1e-5)
        self.assertFalse(torch.equal(signs("s128", 0), signs("s128", 1)))

    def test_shared_scale_and_zero_channel(self):
        w = torch.zeros(1, 64, 768)
        w[0, 1, 0] = 3.5
        w[0, 1, 384] = -14
        (left, right), scale = quantize_pair(w, "plain")
        self.assertEqual(scale[0, 1].item(), 2)
        self.assertEqual(left[0, 1, 0].item(), 2)
        self.assertEqual(right[0, 1, 0].item(), -7)
        self.assertEqual(left[0, 0].abs().sum().item(), 0)

    def test_interleaved_nibbles(self):
        q = torch.arange(-8, 8, dtype=torch.int8).repeat(64 * 24).view(1, 64, 384)
        p = pack(q).permute(0, 1, 3, 2, 4).reshape(1, 64, 192)
        lo_hi = torch.stack((p & 15, p >> 4), -1).flatten(-2).to(torch.int8)
        self.assertTrue(torch.equal(q, (lo_hi ^ 8) - 8))

    def test_both_ranks_and_every_layer(self):
        def sample():
            return dict(
                workers=[
                    dict(
                        rank=i,
                        r4_down=dict(rotation="h64", calls=192, per_layer=[4] * 48),
                    )
                    for i in (0, 1)
                ]
            )

        requests = dict(warmup=[sample()], samples=[sample()])
        r4_overlay.audit_down(requests, "h64")
        with self.assertRaises(AssertionError):
            r4_overlay.audit_down(requests, None)
        requests["samples"][0]["workers"][1]["r4_down"]["per_layer"][0] = 3
        with self.assertRaises(AssertionError):
            r4_overlay.audit_down(requests, "h64")

    def test_pinned_overlay_is_isolated(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            handoff.stage_eval, "prepare"
        ):
            args = SimpleNamespace(
                only="both",
                mode="compare-r4",
                rotation="h64",
                weights=Path(tmp),
                assets=Path(tmp),
                shard=2,
                samples=3,
            )
            runs = {}
            for arm in ("block", "candidate"):
                job = Path(tmp) / arm
                job.mkdir()
                tree, meta = handoff.build(job, arm, os.environ.copy(), args)
                runs[arm] = meta
                dst = tree / "qwen3_int8"
                self.assertEqual((dst / "r4_runtime.py").exists(), arm == "candidate")
                self.assertEqual(
                    "r4_runtime.project" in (dst / "t150_moe.py").read_text(),
                    arm == "candidate",
                )
                self.assertEqual(
                    "/r4_weights" in (dst / "run_t150_portable.sh").read_text(),
                    arm == "candidate",
                )
            self.assertEqual(runs["block"]["source"], runs["candidate"]["source"])
            self.assertNotEqual(runs["block"]["driver"], runs["candidate"]["driver"])


if __name__ == "__main__":
    unittest.main()
