"""P800 SDNN sigmoid and SwiGLU output encoding for Prefill."""
from functools import cache
from pathlib import Path

import torch

from launch_sdnn import SdnnKernel
from quant_monotonic_peak import quantize
from quant_monotonic_batches import quantize_batches

@cache
def _activation_resources(device):
    binary=Path(__file__).with_name("p800_sdnn_swiglu_ring_wide.xpubin")
    run=SdnnKernel("p800_sdnn_swiglu_ring_wide",binary)
    points=torch.arange(512,dtype=torch.float64)*.25-72.
    table=torch.cat((points.sigmoid(),(points+.125).sigmoid())).float().to(device)
    return run,table

count=0
pair_rows=False
pair_calls=0

def swiglu_int8(prefill):
    global count, pair_calls
    rows=prefill.shape[0]
    run,table=_activation_resources(prefill.device)
    active=min(96,(rows+63)//64)
    values=torch.empty((rows,768),device=prefill.device,dtype=torch.float32)
    run(prefill,table,values,rows,active,clusters=active,cores=8)
    if pair_rows:
        result = quantize_batches(values, pair_rows=True)
        pair_calls += 1
    else:
        result = quantize(values, 384)
    count+=1
    return result
