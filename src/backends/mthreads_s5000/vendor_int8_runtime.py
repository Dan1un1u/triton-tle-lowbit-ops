"""Compatibility import for the frozen Qwen3 interface."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module('lowbit_ops.integrations.vllm.mthreads_s5000.vendor_int8_runtime')
