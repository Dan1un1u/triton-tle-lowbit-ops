"""Compatibility import for the frozen Qwen3 interface."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module('lowbit_ops.backends.mthreads_s5000.native_prefill_experiment')
