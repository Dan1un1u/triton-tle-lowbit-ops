"""Frozen import path for the installed validation tools."""
import sys

from lowbit_ops.validation import compile_evidence as implementation

sys.modules[__name__] = implementation
