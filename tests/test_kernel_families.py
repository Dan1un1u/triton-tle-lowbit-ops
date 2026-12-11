import importlib.util
from types import SimpleNamespace
import unittest

from lowbit_ops.families import kernel_family


class KernelFamilyTest(unittest.TestCase):
    def test_supported_runtimes(self):
        for runtime, family in (("cuda", "gpu"), ("hip", "gpu"), ("musa", "gpu"), ("npu", "npu")):
            with self.subTest(runtime=runtime):
                self.assertEqual(kernel_family(SimpleNamespace(type=runtime)), family)

    def test_unknown_runtime(self):
        for runtime in ("cpu", "xpu", "privateuseone"):
            with self.subTest(runtime=runtime), self.assertRaises(ValueError):
                kernel_family(SimpleNamespace(type=runtime))

    def test_both_dispatch_modules_are_packaged_for_every_operator(self):
        for operator in ("attention", "gemm", "rmsnorm", "softmax", "swiglu"):
            with self.subTest(operator=operator):
                gpu, npu = [importlib.util.find_spec(f"lowbit_ops.ops.{operator}.{family}").origin
                            for family in ("gpu", "npu")]
                self.assertNotEqual(gpu, npu)
