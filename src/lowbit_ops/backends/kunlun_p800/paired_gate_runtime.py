"""Prefill-only paired Gate/Up and SwiGLU for the P800 mixed routing layout."""

from pathlib import Path

import torch

from gate_job_plan import order_jobs
from launch_sdnn import SdnnKernel
from p800_sdnn_swiglu import _activation_resources, swiglu_int8
from quant_monotonic_batches import quantize_batches

from . import resident_gate_runtime

_mode = "stock"
_native = None
_calls = 0
_checks = 0
_rows = []


def configure(mode):
    global _mode, _calls, _checks, _rows
    if mode not in ("stock", "candidate", "verify"):
        raise ValueError(mode)
    _mode = mode
    _calls = 0
    _checks = 0
    _rows = []


def stats():
    return {
        "calls":_calls, "bit_exact_checks":_checks,
        "min_physical_rows":min(_rows, default=0),
        "max_physical_rows":max(_rows, default=0),
    }


def try_pair(activation, weight, row_scale, col_scale, prefix, tails, dtype, *, device_sizes=None):
    global _native, _calls, _checks
    if _mode == "stock" or (tails is None and device_sizes is None) or prefix is None or dtype != torch.bfloat16:
        return None
    rows, hidden = activation.shape
    if (hidden != 2048 or rows < 32768 or rows % 64 or weight.shape != (128,1536,2048)
            or activation.dtype != torch.int8 or weight.dtype != torch.int8
            or row_scale.dtype != torch.float32 or col_scale.dtype != torch.float32
            or row_scale.numel() != rows or col_scale.numel() != 128*1536
            or prefix.shape != (3,128) or prefix.dtype != torch.int32
            or any(x.device != activation.device or not x.is_contiguous() or x.data_ptr()%64
                   for x in (activation,weight,row_scale,col_scale,prefix))):
        return None
    if _native is None:
        symbol = "expert_gate_pair_swiglu"
        _native = SdnnKernel(symbol, Path("/probe")/f"{symbol}.xpubin")
    scale = resident_gate_runtime.scaled_weight(col_scale)
    _, lut = _activation_resources(activation.device)
    order = torch.empty(128*3, dtype=torch.int32, device=activation.device)
    values = torch.empty((rows,768), dtype=torch.float32, device=activation.device)
    clusters = 96
    order_jobs[(1,)](prefix,order,clusters)
    _native(activation,weight,prefix,row_scale.reshape(-1),scale,values,order,lut,
            clusters=clusters,cores=8)
    result = quantize_batches(values,pair_rows=True,device_sizes=device_sizes)
    _rows.append(rows)
    _calls += 1
    if _mode == "verify":
        gate = resident_gate_runtime.try_gate(activation,weight,row_scale,col_scale,prefix,tails,dtype)
        assert gate is not None
        control = swiglu_int8(gate)
        for left,right in zip(result,control,strict=True):
            actual = left.detach().cpu().view(torch.int32) if left.dtype == torch.float32 else left.detach().cpu()
            expected = right.detach().cpu().view(torch.int32) if right.dtype == torch.float32 else right.detach().cpu()
            assert torch.equal(actual,expected),(rows,_calls,left.dtype)
        _checks += 1
    return result
