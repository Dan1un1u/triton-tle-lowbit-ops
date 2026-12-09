"""Public softmax operations. Accelerator dependencies load on first use."""

__all__ = ['low_bit_softmax', 'log2_softmax']


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import kernels
    return getattr(kernels, name)
