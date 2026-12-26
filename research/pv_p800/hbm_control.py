"""Known direction, engine, physical width. Keep data off the host during markers."""
from pathlib import Path
from hashlib import sha256
import os
import json
import torch
import vllm_xpu._C  # noqa
from launch_sdnn import SdnnKernel


def run():
    kernel=SdnnKernel("hbm_control","hbm_control.xpubin")
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                binary=sha256(kernel.blob).hexdigest(),marks={})
    torch.manual_seed(16384)
    # FP16 in the 320-B case, two unmodified bytes when reading as INT8.
    for cols in (160,320):
        t=256
        a=torch.randint(1,30000,(12,t,640*cols//2),dtype=torch.int16)
        source=a.cuda()
        target=torch.empty_like(source)
        for rep,count in enumerate([8,17,25]):
            for flag in ([0,1] if rep!=1 else [1,0]):
                def call():
                    kernel(source,target,t,cols,flag,clusters=12,cores=8)
                call()
                target.fill_(-2)
                torch.cuda.synchronize()
                start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                tag=f"PV_CAL_BW_{cols}_{flag}_{count}"
                with torch.cuda.nvtx.range(tag):
                    start.record()
                    for _ in range(count):
                        call()
                    end.record()
                    end.synchronize()
                actual=target.cpu()
                if flag:
                    assert torch.equal(actual,a[:,:1].expand_as(actual))
                else:
                    assert torch.equal(actual[:,0],a[:,-1]) and (actual[:,1:]==-2).all()
                data=12*cols*640*count
                record=dict(rd=data if flag else data*t,wr=data*t if flag else data,
                            device_ms=start.elapsed_time(end),width=cols,verified=True)
                print("BUS_SDNN",tag,record,flush=True)
                result["marks"][tag]=record
                Path("control_sdnn.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    run()
