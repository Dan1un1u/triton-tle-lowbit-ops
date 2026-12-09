import importlib
import json
from pathlib import Path
import unittest

import torch

from lowbit_ops.ops.gemm.reference import grouped_int8_gemm_reference, indexed_expert_int8_gemm_reference
from lowbit_ops.ops.rmsnorm.reference import qwen3_rmsnorm_quant_reference
from lowbit_ops.ops.softmax.reference import softmax_reference
from lowbit_ops.quantization.tensors import quantize_rows


ROOT = Path(__file__).resolve().parents[1]


class ProjectLayoutTest(unittest.TestCase):
    def test_recipe_references_and_compatibility(self):
        recipe = json.loads((ROOT / "recipes/qwen3_30b_a3b/w8a8.json").read_text())
        self.assertEqual(set(recipe["operators"]), {"gemm", "attention", "softmax", "rmsnorm", "swiglu"})
        for entry in recipe["operators"].values():
            module, name = entry["reference"].split(":")
            self.assertTrue(callable(getattr(importlib.import_module(module), name)))
        from quant_attention.tensors import QuantizedRows as legacy
        from lowbit_ops.quantization.tensors import QuantizedRows
        self.assertIs(legacy, QuantizedRows)

    def test_grouped_and_shared_input_expert_scales(self):
        # Expert 1 has no routed rows. Expert 2 has a separate output-channel scale.
        x = torch.tensor([[1, 2], [3, 4]], dtype=torch.int8)
        w = torch.tensor([[[1, 1]], [[2, -1]], [[1, -1]]], dtype=torch.int8)
        sw = torch.tensor([[1], [2], [4]])
        offsets = (torch.tensor([1, 1, 2]), torch.tensor([1, 1, 2]))
        grouped = grouped_int8_gemm_reference(x, w, torch.tensor([2., 3.]), sw, offsets, output_dtype=torch.float16)
        self.assertEqual(grouped.tolist(), [[6.], [-12.]])
        indexed = indexed_expert_int8_gemm_reference(x[:1], w, torch.tensor([2.]), sw, torch.tensor([2, 0]),
                                                     output_dtype=torch.bfloat16)
        self.assertEqual(indexed.tolist(), [[-8.], [6.]])

    def test_zero_residual_and_empty_softmax_row(self):
        x = torch.ones(2, 2048, dtype=torch.bfloat16)
        codes, scales, residual = qwen3_rmsnorm_quant_reference(x, -x, x[0])
        self.assertEqual(codes.count_nonzero().item(), 0)
        self.assertEqual(scales.count_nonzero().item(), 0)
        self.assertEqual(residual.count_nonzero().item(), 0)
        logits = quantize_rows(torch.zeros(2, 5), 8)
        probabilities = softmax_reference(logits, lengths=torch.tensor([0, 2], dtype=torch.int32))
        self.assertEqual(probabilities.tolist(), [[0.] * 5, [0.5, 0.5, 0., 0., 0.]])
