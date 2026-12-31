"""A Gate/Up production schedule. Group boundaries use expert ordinals, not row counts."""
from __future__ import annotations

from itertools import accumulate


def boundaries(name,nexperts=128):
    values=[int(x) for x in name.split("+")]
    if any(x<1 for x in values) or sum(values)!=nexperts or "+".join(map(str,values))!=name:
        raise ValueError(f"expected positive band lengths covering {nexperts} experts")
    offsets=list(accumulate(values,initial=0))
    return tuple(zip(offsets,offsets[1:]))


class Partition:
    """Attach the same device binaries and their scales to a different partition.

    No NPU scalar is read. Each kernel derives its row offsets on the device
    from the original prefix tensor. Only grow this object outside timed regions.
    """
    def __init__(self,schedule,pipe):
        import torch
        self.bands=boundaries(schedule)
        self.ready=[torch.npu.Event() for _ in self.bands]
        self.done=torch.npu.Event()
        self.pipe=pipe

    def run(self,x,weight,channels,groups,token_scale):
        import torch
        from c8_pipeline_runtime import CubeBandArguments, VectorBandArguments, enqueue
        p=self.pipe
        assert groups.numel()==self.bands[-1][1] and channels.shape==(groups.numel(),768)
        assert x.shape[1]==2048 and x.shape[0]==token_scale.numel()
        packed,gain=p.serial.packed_scales(x,channels)
        rows=x.size(0)
        home=torch.npu.current_stream()
        hidden=torch.empty((rows,768),device=x.device,dtype=torch.float16)
        codes=torch.empty((rows,384),device=x.device,dtype=torch.int8)
        scales=torch.empty(rows,device=x.device,dtype=torch.float32)
        cube=(x.data_ptr(),weight.data_ptr(),packed.data_ptr(),groups.data_ptr(),hidden.data_ptr())
        tail=(hidden.data_ptr(),token_scale.data_ptr(),codes.data_ptr(),scales.data_ptr(),
              rows,gain,groups.data_ptr())
        for ready,(first,last) in zip(self.ready,self.bands):
            enqueue(p.cube,CubeBandArguments(*cube,first,last),home)
            ready.record(home)
            p.side.wait_event(ready)
            enqueue(p.vector,VectorBandArguments(*tail,first,last),p.side)
        self.done.record(p.side)
        home.wait_event(self.done)
        return hidden,gain,codes,scales
