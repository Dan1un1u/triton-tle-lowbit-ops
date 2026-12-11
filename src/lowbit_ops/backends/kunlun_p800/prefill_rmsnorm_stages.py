"""Specializations for the first and final Norm of an 8K Prefill step."""

from collections import Counter
from functools import cache
import os

import torch
import triton
import triton.language as tl

from portable.rmsnorm import _quantize_packed_norm, _rmsnorm

from .raw_prefill import raw_prefill_available


PREFILL_NORM_STAGE_CALLS = Counter()


@cache
def _prefill_boundary_kernel():
    from triton.experimental import tle
    from . import raw_prefill_payloads

    @triton.jit
    def prefill_boundary_norm(x, r, w, y, residual, q, s, EPS: tl.constexpr,
                              ADD_RESIDUAL: tl.constexpr, QUANTIZE: tl.constexpr):
        args = (
            x, r, w, y, residual, q, s, tl.program_id(0), tl.full((), 8192, tl.int32),
            tl.full((), 64, tl.int32), tl.full((), EPS, tl.float32),
        )
        if QUANTIZE:
            tle.raw.call(raw_prefill_payloads.rmsnorm_int8_no_add, args)
        elif ADD_RESIDUAL:
            tle.raw.call(raw_prefill_payloads.rmsnorm_bf16_add, args)
        else:
            tle.raw.call(raw_prefill_payloads.rmsnorm_bf16_no_add, args)

    return prefill_boundary_norm


def try_prefill_boundary_norm(value, residual, gamma, eps, *, quantize):
    """Use the full-width BF16 path with only the outputs the layer consumes."""
    if (value.shape != (8192, 2048) or value.device.type != "cuda" or gamma.shape != (2048,)
            or os.environ.get("FLAGOS_P800_PREFILL_BOUNDARY_NORM") != "1"):
        return None
    if residual is not None and (quantize or residual.shape != value.shape):
        return None
    inputs = (value, gamma) if residual is None else (value, gamma, residual)
    if (any(t.dtype != torch.bfloat16 or t.device != value.device
            or not t.is_contiguous() or t.data_ptr() % 64 for t in inputs)
            or not raw_prefill_available()):
        return None

    output = torch.empty_like(value)
    next_residual = torch.empty_like(value) if residual is not None else None
    codes = torch.empty_like(value, dtype=torch.int8) if quantize else output.view(torch.int8)
    scales = torch.empty(8192, device=value.device, dtype=torch.float32) if quantize else output.view(torch.float32)
    if quantize:
        _rmsnorm[(8192,)](
            value, None, gamma, codes, scales, None, output,
            2048, eps, False, False, True, EXPLICIT_RNE=True, num_warps=4, enable_fp_fusion=False,
        )
        _quantize_packed_norm[(512,)](
            output, codes, scales, 8192, 16, enable_fp_fusion=False, per_op_decision=False,
        )
    else:
        _prefill_boundary_kernel()[(128,)](
            value, residual if residual is not None else value, gamma, output,
            next_residual if next_residual is not None else output, codes, scales, eps,
            residual is not None, False, enable_fp_fusion=False,
        )
    kind = "int8_no_residual" if quantize else "bf16_residual" if residual is not None else "bf16_no_residual"
    PREFILL_NORM_STAGE_CALLS[kind] += 1
    return output, next_residual, (codes, scales) if quantize else None
