"""FP16 control for matched-schedule trials and for the seven protected layers."""
import math
import torch
from backends.mthreads_s5000 import native_prefill_experiment as native
if __package__:
    from .runtime import Workspace, entries
else:
    from runtime import Workspace, entries


class FloatWorkspace:
    """Identical dynamic KV pages, packing, history state ABI and FP16 V as the archive."""
    launch = Workspace.launch

    def __init__(self, data, history, tail):
        self.q,self.k,self.v,self.table,self.seq,offsets,ctx,self.scale=data
        assert ctx in (8192,16384,24576,32768)
        assert self.q.codes.shape==(8192,32,128) and self.q.bits==self.k.bits==self.v.bits==8
        assert self.k.codes.stride()[1:]==(128,8192,1) and self.v.codes.stride()[1:]==(1,8192,64)
        assert self.table.is_contiguous() and self.table.size(1)>=ctx//64
        assert self.seq.numel()==1 and offsets.numel()==2
        self.context=ctx
        self.pages=n=ctx//64
        self.parts,count=entries(str(history),str(tail))
        def buf(shape,dtype=torch.float32):
            return torch.empty(shape,device=self.q.codes.device,dtype=dtype)
        self.key=buf((n,64,4,128),torch.int8)
        self.value=self.hist=buf((n,64,4,128),torch.float16)
        self.scales=buf((n,4,64))
        self.state=buf((32,256,count))
        self.lse=buf((32,8192))
        self.linear=torch.arange(n,dtype=torch.int32,device=self.q.codes.device)

    def stage(self):
        k,v=self.k,self.v
        native._musa_prefill_pack_paged_kv[(self.context//4,)](
            k.codes,v.codes,k.scales,v.scales,self.table,self.key,self.value,self.scales,
            self.context*4,k.codes.size(0),4,128,k.codes.stride(0),v.codes.stride(0),
            k.scales.stride(0),v.scales.stride(0),16,
            PACK_TILE=64,LOG2_SCALE=self.scale*math.log2(math.e),K_HEAD_MAJOR=True,num_warps=4)

    def run(self,out):
        self.stage()
        self.launch(0,out)
        self.launch(1,out)
        return out
