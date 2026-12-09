"""Frozen import path for the installed validation tools."""
import sys

from lowbit_ops.validation import verify_attention as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
