"""Frozen import path for the installed validation tools."""
import sys

from lowbit_ops.validation import attention_benchmark as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
