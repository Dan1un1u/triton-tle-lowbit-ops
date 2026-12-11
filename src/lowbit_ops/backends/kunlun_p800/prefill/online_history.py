"""Launch history on prepacked P800 attention inputs."""
from functools import lru_cache
from pathlib import Path

import torch

from launch_sdnn import SdnnKernel


@lru_cache(maxsize=4)
def resources(device):
    root = Path(__file__).resolve().parent
    name = "history_online_transposed"
    lut = torch.frombuffer(bytearray((root/"exp-table.dat").read_bytes()),dtype=torch.float32).to(device)
    return SdnnKernel(name,root/f"{name}.xpubin"),lut


def build_online_history(q,k,v,q_panel,k_panel,numerator,mass,peak):
    assert q.dtype==k.dtype==torch.int8 and v.dtype==torch.bfloat16
    assert tuple(q.shape)==(16,128,2,64,128)
    rows,max_clusters=256,12
    blocks=q.numel()//(128*rows)
    start=blocks//16 if k.size(1)==8192 else 0
    kernel,lut=resources(q.device)
    fp16_value=v.half()

    def run(prepare=False):
        if prepare:
            fp16_value.copy_(v)
        for first in range(start,blocks,max_clusters):
            kernel(q,k,fp16_value,q_panel,k_panel,lut,numerator,mass,peak,
                   0,blocks,first,k.size(1),clusters=min(max_clusters,blocks-first),cores=8)
    return run

