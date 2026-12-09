import importlib.util
from pathlib import Path
import unittest

import torch

path = Path(__file__).resolve().parents[1] / "benchmarks/swiglu.py"
spec = importlib.util.spec_from_file_location("swiglu_benchmark", path)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BenchmarkComparisonTest(unittest.TestCase):
    def test_cross_kernel_rounding_and_explicit_exact_mode(self):
        codes = torch.full((2, 256), 125, dtype=torch.int8)
        codes[0].zero_()
        scales = torch.tensor([0., 1.])
        changed = codes.clone()
        changed[1, 0] -= 1
        outputs = {"candidate": (changed, scales), "previous": (codes, scales)}
        result = bench.compare_outputs(outputs, (codes, scales), "contract")
        self.assertAlmostEqual(result["arms"]["candidate"]["restored_l2"], 0.0005)
        self.assertTrue(result["passed"])
        self.assertFalse(result["frozen_codes_equal"])
        self.assertFalse(bench.compare_outputs(outputs, (codes, scales), "exact")["passed"])
        outputs["candidate"] = outputs["previous"]
        self.assertTrue(bench.compare_outputs(outputs, (codes, scales), "exact")["passed"])

    def test_each_arm_must_pass_even_if_both_match(self):
        codes = torch.tensor([[0], [100]], dtype=torch.int8)
        scales = torch.tensor([0., 1.])
        reference = (codes, scales)
        # Exact 1% is outside the strict acceptance threshold.
        bad = (torch.tensor([[0], [99]], dtype=torch.int8), scales)
        for candidate, previous in ((reference, bad), (bad, reference), (bad, bad)):
            for mode in ("contract", "exact"):
                result = bench.compare_outputs({"candidate": candidate, "previous": previous}, reference, mode)
                self.assertFalse(result["passed"])
