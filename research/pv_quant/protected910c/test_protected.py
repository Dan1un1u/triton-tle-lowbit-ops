"""Small CPU-only checks for the research branch. No devices or weights required."""

import importlib.util
import math
import unittest

import audit
import longbench


class Integrity(unittest.TestCase):
    def test_l2_and_threshold(self):
        def example(e, den):
            return {"sq_norm": den, "sq_error": e * e * den, "l2": e}

        values = [((0, 0), example(0.01, 4)), ((0, 2), example(0.005, 1))]
        out = audit.aggregate(values)
        self.assertEqual(out["over_budget"], 1)
        self.assertAlmostEqual(out["global_pct"], 100 * math.sqrt(0.000425 / 5))
        self.assertEqual(out["worst_rank_layer"], [0, 0])
        with self.assertRaises(AssertionError):
            audit.aggregate(values + values)
        with self.assertRaises(AssertionError):
            audit.aggregate([((0, 0), dict(example(0.3, 1), l2=0.001))])

    def test_resample_whole_pairs(self):
        first = [100, 4, 8, 14, 33]
        out = audit.paired(first, [v - 2 for v in first])
        self.assertEqual(out["ci95"], [2, 2])
        self.assertEqual(out["positive"], len(first))
        with self.assertRaises(AssertionError):
            audit.paired([2.0, 3.0], [1.0, float("nan")])

    def test_decoder(self):
        for text in ["The correct answer is (B).", "**The correct answer is B**."]:
            self.assertEqual(longbench.extract(text), "B")
        self.assertIsNone(longbench.extract("A or B"))
        self.assertIsNone(longbench.extract("The correct answer is (E)"))

    def test_counter_measurements_are_isolated(self):
        with self.assertRaises(AssertionError):
            audit.op({"config": {"diagnose": True, "mid": False}})


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch required")
class Arithmetic(unittest.TestCase):
    def test_cube_bias_and_exact_range(self):
        import torch

        gen = torch.Generator().manual_seed(1204)
        v = torch.randint(-127, 128, (512, 128), generator=gen, dtype=torch.int32)
        codes = torch.randint(-128, 128, (8, 512), generator=gen, dtype=torch.int32)
        unsigned = codes + 128
        a = codes @ v + v.sum(0, dtype=torch.int32) * 128
        self.assertTrue(a.equal(unsigned @ v))
        self.assertTrue(a.float().equal(unsigned.float() @ v.float()))
        self.assertLess(512 * 255 * 128, 2**24)
        self.assertLess(512 * 255 * 128 / 512.0, 65504.0)

    def test_guard_and_page_ownership(self):
        import torch

        from contract import reference

        torch.manual_seed(71)
        # ctx = three pages. The query is in the third page. Hidden keys of
        # that page must have no influence, even when their value signs flip.
        n = 1536
        x = torch.randn(3, n)
        idx = torch.tensor([0, 71, 510]) + 8192 - 512
        mask = torch.arange(n)[None, :] > n - 8192 + idx[:, None]
        x.masked_fill_(mask, -torch.inf)
        v = torch.randint(-127, 128, (n, 128)).float()
        sv = torch.full((128,), 0.015625)
        out = reference(x, v, sv, idx)
        for i in range(3):
            changed = v.clone()
            changed[mask[i]] *= -1.0
            check = reference(x[i : i + 1], changed, sv, idx[i : i + 1])
            self.assertTrue(torch.equal(out[i], check[0]))
        protected = reference(x, v, sv, idx, first_pages=3)
        self.assertGreater(float((protected - out).norm()), 0)
        # Two pages should both be on the FP16 path.
        a = reference(x[:, 512:], v[512:], sv, idx)
        b = reference(x[:, 512:], v[512:], sv, idx, first_pages=2)
        self.assertTrue(torch.equal(a, b))

    def test_maximum_uniform_page_does_not_overflow(self):
        import torch

        from contract import reference

        logits = torch.zeros(1, 1536)
        idx = torch.tensor([8191])
        amps = torch.ones(1536, 128) * 127
        sv = torch.full((128,), 0.03125)
        y = reference(logits, amps, sv, idx)
        self.assertTrue(torch.isfinite(y).all())
        self.assertLess(float((y - 127 * sv).norm() / (127 * sv).norm()), 0.01)

    def test_fixpipe_handoff(self):
        import torch

        from contract import score_reference

        dot = (
            torch.tensor(
                [-132, -128, -2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 127.0, 130.0]
            )
            * 1024.0
        )
        step = torch.tensor([128**0.5 / 1024])
        self.assertTrue(
            score_reference(dot, step, False).equal(
                torch.tensor([-128, -128, -2, -2, 0, 0, 0, 2, 2, 127, 127.0])
            )
        )
        self.assertTrue(score_reference(dot, step, True).equal(dot / 1024))


if __name__ == "__main__":
    unittest.main()
