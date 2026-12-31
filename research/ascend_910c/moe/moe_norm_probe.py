"""Store a private witness of the residual and inputs immediately upstream of MoE."""
from pathlib import Path
import torch


class Capture:
    def __init__(self,rank,layers):
        self.rank=rank
        self.layers=set(layers)
        self.done=[]
        self.last=None
        self.ops=torch.ops._C_ascend
        self.orig=self.ops.npu_add_rms_norm_bias
        def tap(x1,x2,gamma,beta=None,epsilon=1e-6):
            y=self.orig.default(x1,x2,gamma,beta,epsilon)
            if x1.shape==(32768,2048):
                self.last=(x1,x2,gamma,beta,float(epsilon),y)
            return y
        # Compiled vLLM resolves the default overload, eager callers use the packet.
        tap.default=tap
        self.ops.npu_add_rms_norm_bias=tap

    def link(self,layer,x):
        if layer not in self.layers:
            return
        assert self.last is not None
        source,residual,gamma,bias,eps,(out,rstd,acc)=self.last
        assert bias is None
        assert x.shape==residual.shape==source.shape==out.shape==acc.shape==(32768,2048)
        assert x.dtype==residual.dtype==source.dtype==out.dtype==gamma.dtype==acc.dtype==torch.bfloat16
        assert x.data_ptr()==out.data_ptr() or torch.equal(x,out)
        folder=Path("/result")/"norm"/f"rank{self.rank}"
        folder.mkdir(exist_ok=True,parents=True)
        fields=dict(source=source,residual=residual,gamma=gamma,output=out,acc=acc,rstd=rstd)
        path=folder/f"layer{layer}.pt"
        with path.open("xb") as f:
            torch.save(dict(eps=eps,**{k:t.detach().to(device="cpu",copy=True).contiguous()
                                       for k,t in fields.items()}),f)
        self.last=None
        self.done.append(layer)
        print("NORM_READY",self.rank,layer,eps,list(rstd.shape),path.stat().st_size,flush=True)

    def finish(self):
        self.ops.npu_add_rms_norm_bias=self.orig
        self.last=None
        assert sorted(self.done)==sorted(self.layers)
        return dict(layers=self.done)
