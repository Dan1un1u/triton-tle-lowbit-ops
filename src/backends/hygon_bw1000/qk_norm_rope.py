"""Compatibility import for the frozen Qwen3 interface."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module('lowbit_ops.backends.hygon_bw1000.qk_norm_rope')
