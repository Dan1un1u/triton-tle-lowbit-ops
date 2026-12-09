"""W8A8 expert SwiGLU tensor contract."""

import torch


def input_shape(preactivation):
    if (preactivation.ndim != 2 or preactivation.dtype not in (torch.float16, torch.bfloat16)
            or not preactivation.is_contiguous()):
        raise ValueError("SwiGLU expects contiguous FP16/BF16 [M,2H]")
    rows, columns = preactivation.shape
    if columns == 0 or columns % 2:
        raise ValueError("SwiGLU requires two equal nonempty halves")
    return rows, columns // 2
