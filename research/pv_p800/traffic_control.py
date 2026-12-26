"""Calibrate per-process XProfiler bandwidth metrics before using any units.

Traffic is a known amount of device-to-device copying. It is NOT a direct
measurement of physical HBM transactions, which may differ due to caching.
"""
from hashlib import sha256
from pathlib import Path
import json
import os
import torch
import vllm_xpu._C  # noqa


def run(out):
    torch.manual_seed(1620)
    host=torch.randint(-32767,32767,(256*1024*1024//4,),dtype=torch.int32)
    a=host.cuda()
    b=torch.empty_like(a)
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                marks={})
    for _ in range(3):
        b.copy_(a)
    torch.cuda.synchronize()
    for rep in range(3):
        for n in ((64,128,256),(128,256,64),(256,64,128))[rep]:
            key=f"PV_CAL_BW_{rep}_{n}"
            b.fill_(-1000000)
            torch.cuda.synchronize()
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            with torch.cuda.nvtx.range(key):
                start.record()
                for _ in range(n):
                    b.copy_(a)
                end.record()
                end.synchronize()
            assert torch.equal(b.cpu(),host)
            result["marks"][key]=dict(request_per_direction_bytes=n*a.numel()*a.element_size(),
                                      device_ms=start.elapsed_time(end))
            print("BW_LIMIT",key,round(start.elapsed_time(end),4),flush=True)
    Path(out).write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    import sys
    run(sys.argv[1])
