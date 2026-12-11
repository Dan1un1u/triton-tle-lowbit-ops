"""Fuse Decode Attention writeback and INT8 preparation for O projection on P800."""

from contextvars import ContextVar

import torch
import triton
from triton.experimental import tle

from quant_attention.tensors import QuantizedRows
from . import decode_attention_o_payload as raw


_pending_output = ContextVar("p800_decode_o_activation", default=None)


@triton.jit
def merge_encode_o(partial, out, codes, scale):
    tle.raw.call(raw.merge_and_encode_o, (partial, out, codes, scale))


def publish_decode_o_activation(partial, output):
    codes = torch.empty((1, 4096), device=output.device, dtype=torch.int8)
    scale = torch.empty((1,), device=output.device, dtype=torch.float32)
    merge_encode_o[(1,)](partial, output.view(torch.int32), codes, scale, enable_fp_fusion=False)
    _pending_output.set((output, QuantizedRows(codes, scale, 4096, 8)))


def take_decode_o_activation(value):
    pending = _pending_output.get()
    if pending is None:
        return None
    _pending_output.set(None)
    output, encoding = pending
    if (value.shape == (1, 4096) and value.dtype == output.dtype and value.device == output.device
            and value.is_contiguous() and value.data_ptr() == output.data_ptr()):
        return encoding
    return None
