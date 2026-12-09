"""Compatibility with SwiGLU imports in the frozen Qwen3 workers."""

from lowbit_ops.ops.swiglu import swiglu_int8


def __getattr__(name):
    if name in {"_swiglu_codes", "_swiglu_round_codes", "_swiglu_values"}:
        from lowbit_ops.ops.swiglu import kernels
        return getattr(kernels, name)
    raise AttributeError(name)
