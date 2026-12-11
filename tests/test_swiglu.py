import os
import subprocess
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import torch

from lowbit_ops.integrations.vllm import bind_swiglu, register_tiangai150_swiglu
from lowbit_ops.ops.swiglu import swiglu_int8
from lowbit_ops.ops.swiglu.reference import swiglu_int8_reference


class SwiGLUTest(unittest.TestCase):
    def test_known_rows_and_zero_point(self):
        for dtype in (torch.float16, torch.bfloat16):
            # Equal gates give equal magnitudes; +/- 127 reconstruct exactly.
            x = torch.tensor([[1, 1, 2, -2], [0, 0, 5, 8]], dtype=dtype)
            codes, scales = swiglu_int8_reference(x)
            self.assertEqual(codes.tolist(), [[127, -127], [0, 0]])
            expected = (2 * torch.sigmoid(torch.ones(1))).to(dtype).float() / 127
            self.assertTrue(torch.equal(scales[:1], expected))
            self.assertEqual(scales[1].item(), 0)
            self.assertEqual(codes.dtype, torch.int8)
            self.assertEqual(scales.dtype, torch.float32)

    def test_invalid_and_empty_inputs(self):
        for invalid in (torch.ones(2, 3).half(), torch.ones(2, 4),
                        torch.ones(2, 4).half().t(), torch.ones(2, 0).half()):
            with self.assertRaises(ValueError):
                swiglu_int8_reference(invalid)
        x = torch.empty(0, 6, dtype=torch.float16)
        outputs = (torch.empty(0, 3, dtype=torch.int8), torch.empty(0))
        actual = swiglu_int8(x, out=outputs)
        self.assertIs(actual[0], outputs[0])
        self.assertIs(actual[1], outputs[1])
        with self.assertRaises(ValueError):
            swiglu_int8(x, out=(torch.empty(0, 3), outputs[1]))
        with self.assertRaises(ValueError):
            swiglu_int8(x, implementation="other")

    def test_compatibility_and_worker_binding(self):
        from portable.swiglu import swiglu_int8 as legacy
        self.assertIs(legacy, swiglu_int8)
        worker = ModuleType("frozen_test_worker")
        with self.assertRaises(ValueError):
            bind_swiglu(worker)
        worker.swiglu_int8 = legacy
        bind_swiglu(worker, implementation="portable")
        codes, _ = worker.swiglu_int8(torch.empty(0, 4, dtype=torch.float16))
        self.assertEqual(codes.shape, (0, 2))
        bind_swiglu(worker)
        self.assertIs(worker.swiglu_int8, swiglu_int8)

    def test_reference_import_has_no_vendor_dependency(self):
        # Isolate imports made by the reference from PyTorch's backend discovery.
        subprocess.run([sys.executable, "-c",
                        "import sys; from lowbit_ops.ops.swiglu.reference import swiglu_int8_reference; "
                        "assert not any(m in sys.modules for m in ('triton', 'vllm', 'torch_npu', 'torch_musa'))"],
                       check=True, env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"})

    def test_vendor_plugin_is_opt_in_and_binds_both_callers(self):
        worker = ModuleType("vllm_t150_portable")
        experts = ModuleType("qwen3_int8.t150_moe")
        model = ModuleType("qwen3_int8")
        model.t150_moe = experts
        def old(x):
            return x

        worker.swiglu_int8 = experts.swiglu_int8 = old
        with patch.dict(sys.modules, {"qwen3_int8": model, "vllm_t150_portable": worker}):
            with patch.dict("os.environ", {"VLLM_PLUGINS": "fl"}):
                register_tiangai150_swiglu()
                self.assertIs(experts.swiglu_int8, old)
            with patch.dict("os.environ", {"VLLM_PLUGINS": "fl,lowbit_ops_t150_swiglu"}):
                register_tiangai150_swiglu()
                register_tiangai150_swiglu()
                self.assertIs(experts.swiglu_int8, swiglu_int8)
                self.assertIs(worker.swiglu_int8, swiglu_int8)


if __name__ == "__main__":
    unittest.main()
