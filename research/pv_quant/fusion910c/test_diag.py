"""CPU-only tests for restored tiles and row weighting."""

from pathlib import Path
import unittest

import peak_range
import recovered


class Tiles(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires PyTorch")
        self.torch = torch
        torch.set_num_threads(2)

    def test_rows(self):
        torch = self.torch
        recovered.reference.torch = torch
        x = torch.ones(128, 128)
        changed = x.clone()
        changed[0] *= 2
        mass = torch.zeros(128)
        mass[0] = 60
        work = [(x, x, changed, x, mass), (x, x, x, x, mass * 0)]
        result = recovered.summarize(work)
        self.assertEqual(result["rows"], 256)
        self.assertEqual(result["over52"], 1)
        stats = result["comparison"]
        self.assertEqual(stats["torch"]["l2"], 0.0)
        self.assertEqual(stats["floating_shadow"]["high_only"]["l2"], 0.5)
        self.assertEqual(stats["floating_shadow"]["tile_above"], 1)
        self.assertEqual(stats["unrounded"]["row_max"], 0.0)

    def test_lse(self):
        torch = self.torch
        torch.manual_seed(44)
        n = 128
        a = torch.randn(n, 1536).mul(64).round()
        a[0, 0] = 64 * 60
        positions = torch.arange(n) + 1024
        a[:, 1250] = 64 * 99
        values = peak_range.recover(a, torch.full((n,), 128**0.5 / 64), positions, 1536)
        self.assertTrue(torch.isfinite(values).all())
        self.assertTrue(59.9 < values[0, 0] < 60.1)
        self.assertTrue((values[1:, 0] < 11.0).all())
        self.assertTrue((values[:, 0] - values[:, 1]).abs().max() < 0.06)

    def test_no_materialized_prompts(self):
        text = Path(recovered.__file__).read_text()
        self.assertNotIn("torch.save", text)
