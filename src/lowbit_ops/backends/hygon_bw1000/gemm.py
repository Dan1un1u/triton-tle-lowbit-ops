"""Use aligned HCU MMAC tiles for the measured BW1000 W8A8 Prefill projections."""

import torch
import triton

from lowbit_ops.ops.gemm.kernels import scaled_int8_gemm
from lowbit_ops.ops.gemm.gpu import _scaled_gemm


_PREFILL_SHAPES = {(8192, 2048, 2048), (8192, 5120, 2048), (8192, 2048, 4096)}
_TILE = (128, 128, 128)


def scaled_projection(activation, weight, activation_scale, weight_scale, *, output_dtype, out=None):
    """Share the INT32 accumulation and per-row/per-column scale epilogue."""
    if activation.ndim == weight.ndim == 2:
        m, k = activation.shape
        n, weight_k = weight.shape
        aligned = (
            (m, n, k) in _PREFILL_SHAPES and k == weight_k
            and activation.dtype == weight.dtype == torch.int8
            and output_dtype in (torch.float16, torch.bfloat16)
            and activation_scale.shape in ((m,), (m, 1))
            and weight_scale.shape in ((n,), (n, 1))
            and activation_scale.dtype == weight_scale.dtype == torch.float32
            and activation.device.type == "cuda"
            and all(x.device == activation.device and x.is_contiguous()
                    for x in (activation, weight, activation_scale, weight_scale))
        )
        if aligned and (out is None or (
                out.shape == (m, n) and out.device == activation.device
                and out.dtype == output_dtype and out.is_contiguous())):
            if out is None:
                out = torch.empty((m, n), device=activation.device, dtype=output_dtype)
            bm, bn, bk = _TILE
            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), 1, 1)
            _scaled_gemm[grid](
                activation, weight, activation_scale, weight_scale, out,
                m, n, k, *activation.stride(), *weight.stride(), *out.stride(),
                bm, bn, bk, False, full_tiles=True, group_m=4,
                num_warps=8, num_stages=2, enable_fp_fusion=False,
            )
            return out
    return scaled_int8_gemm(activation, weight, activation_scale, weight_scale,
                           output_dtype=output_dtype, out=out)
