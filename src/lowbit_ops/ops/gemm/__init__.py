"""Public gemm operations. Accelerator dependencies load on first use."""

__all__ = ['scaled_int8_gemm', 'grouped_int8_gemm', 'indexed_expert_int8_gemm', 'expert_row_tiles']


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import kernels
    return getattr(kernels, name)
