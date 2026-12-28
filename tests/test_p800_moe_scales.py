"""Test the load boundary without importing the XPU driver or allocating a card."""
import ast
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

BACKEND = Path(__file__).resolve().parents[1] / "src/lowbit_ops/backends/kunlun_p800"
steps = runpy.run_path(str(BACKEND / "moe_scales.py"))


class Contiguous:
    """Like a contiguous parameter, detach and contiguous retain the storage."""
    def __init__(self, values):
        self.values = values

    def detach(self):
        return Contiguous(self.values)

    def contiguous(self):
        return self

    def clone(self):
        return Contiguous(self.values.copy())


class TestExpertSteps(unittest.TestCase):
    def test_in_place_conversion_and_parameter_replacement(self):
        for replace in (True, False):
            with self.subTest(replace=replace):
                layer = SimpleNamespace(w13_weight_scale=Contiguous([2, 3]), w2_weight_scale=Contiguous([5]))
                steps["snapshot_expert_steps"](layer)
                for attr in ("w13_weight_scale", "w2_weight_scale"):
                    values = getattr(layer, attr).values
                    maxima = [v * 127 for v in values]
                    if replace:
                        setattr(layer, attr, Contiguous(maxima))
                    else:
                        values[:] = maxima
                self.assertEqual(layer._flagos_gate_scale.values, [2, 3])
                self.assertEqual(layer._flagos_down_scale.values, [5])

    def test_snapshot_precedes_vendor_loader(self):
        tree = ast.parse((BACKEND / "portable_runtime.py").read_text("utf-8"))
        fn, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "publish_moe_scales"]
        calls = {n.func.id: n.lineno for n in ast.walk(fn)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        self.assertLess(calls["snapshot_expert_steps"], calls["load_moe"])
        self.assertLess(calls["load_moe"], calls["audit_expert_steps"])

    def test_real_torch_storage_and_units(self):
        try:
            import torch
        except ImportError:
            self.skipTest("also run in the P800 image with PyTorch")
        for transpose in (True, False):
            original = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
            gate = original.T if transpose else original
            down = original[:, :2].clone()
            layer = SimpleNamespace(w13_weight_scale=torch.nn.Parameter(gate),
                                    w2_weight_scale=torch.nn.Parameter(down))
            steps["snapshot_expert_steps"](layer)
            for vendor, step in ((layer.w13_weight_scale, layer._flagos_gate_scale),
                                 (layer.w2_weight_scale, layer._flagos_down_scale)):
                self.assertFalse(step.requires_grad)
                self.assertTrue(step.is_contiguous())
                self.assertTrue(torch.equal(step, vendor))
                self.assertNotEqual(step.untyped_storage().data_ptr(), vendor.untyped_storage().data_ptr())
                vendor.detach().mul_(127)
            steps["audit_expert_steps"](layer)
            layer._flagos_gate_scale = layer.w13_weight_scale.detach()
            with self.assertRaisesRegex(RuntimeError, "alias"):
                steps["audit_expert_steps"](layer)


if __name__ == "__main__":
    unittest.main()
