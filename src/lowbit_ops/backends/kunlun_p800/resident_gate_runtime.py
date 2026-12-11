"""Run the resident native Gate/Up pipeline for mixed Prefill expert tiles."""

from pathlib import Path

import torch

from gate_job_plan import order_jobs
from launch_sdnn import SdnnKernel

_MODE = "stock"
_CALLS = 0
_CHECKS = 0
_ERROR = 0.
_NATIVE = None
_SCALES = {}
_CLUSTERS = 96


def configure(mode):
    global _MODE, _CALLS, _CHECKS, _ERROR
    if mode not in ("stock","resident","verify"):
        raise ValueError(mode)
    _MODE = mode
    _CALLS = 0
    _CHECKS = 0
    _ERROR = 0.


def stats():
    return dict(calls=_CALLS,checks=_CHECKS,max_relative_l2=_ERROR,packed_layers=len(_SCALES))


def scaled_weight(col_scale):
    key=(col_scale.device,col_scale.data_ptr())
    if key not in _SCALES:
        _SCALES[key]=(col_scale,(col_scale.reshape(128,1536)*160000.).contiguous())
    return _SCALES[key][1]


def try_gate(activation, weight, row_scale, col_scale, prefix, tails, dtype):
    global _NATIVE, _CALLS
    if _MODE=="stock" or tails is None or prefix is None or dtype!=torch.bfloat16:
        return None
    assert activation.dtype==weight.dtype==torch.int8
    assert weight.shape==(128,1536,2048) and activation.shape[1]==2048
    assert prefix.shape==(3,128) and prefix.dtype==torch.int32
    assert row_scale.dtype==col_scale.dtype==torch.float32
    assert row_scale.numel()==activation.size(0) and col_scale.numel()==128*1536
    assert all(x.is_contiguous() for x in (activation,weight,row_scale,col_scale,prefix))
    if _NATIVE is None:
        symbol="expert_gate_resident_schedule"
        _NATIVE=SdnnKernel(symbol,Path("/probe")/f"{symbol}.xpubin")
    scaled=scaled_weight(col_scale)
    order=torch.empty(128*3,dtype=torch.int32,device=activation.device)
    result=torch.empty((activation.size(0),1536),dtype=dtype,device=activation.device)
    order_jobs[(1,)](prefix,order,_CLUSTERS)
    _NATIVE(activation,weight,prefix,row_scale.reshape(-1),scaled,result,1,order,clusters=_CLUSTERS,cores=8)
    _CALLS+=1
    return result


def needs_comparison():
    return _MODE=="verify"


def compare(reference, candidate):
    global _CHECKS, _ERROR
    ref=reference.float()
    value=candidate.float()
    denom=torch.linalg.vector_norm(ref)
    delta=torch.linalg.vector_norm(value-ref)
    error=float(delta/denom.clamp_min(1e-30))
    assert error<.01,error
    _ERROR=max(_ERROR,error)
    _CHECKS+=1
