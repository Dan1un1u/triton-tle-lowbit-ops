"""Public attention operations. Accelerator dependencies load on first use."""

__all__ = ['low_bit_attention', 'low_bit_paged_attention']


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import kernels
    return getattr(kernels, name)
