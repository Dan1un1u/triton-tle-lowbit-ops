"""Public rmsnorm operations. Accelerator dependencies load on first use."""

__all__ = ['qwen3_rmsnorm_quant', 'rmsnorm_bf16', 'rmsnorm_heads_bf16']


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import kernels
    return getattr(kernels, name)
