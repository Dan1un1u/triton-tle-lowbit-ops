"""Untimed graph observer for the four layers shared with the Prefill capture."""
from pathlib import Path
import torch
import decode_bridge
import rank_live
import tail_live


LAYERS=(0,12,24,47)


class Ring:
    """Allocate and zero position outside capture. Never change the S296 kernels."""
    def __init__(self,worker):
        self.worker=worker
        self.count=torch.zeros(1,dtype=torch.int64,device="cuda")
        self.slot=torch.zeros_like(self.count)
        self.data={}
        self.meta={}
        self.gamma={}
        for i in LAYERS:
            def new(n,*size,dtype=torch.bfloat16):
                return torch.empty((127,n,*size),device="cuda",dtype=dtype)
            self.data[i]=dict(norm_x=new(2048),residual=new(2048),logits=new(128),
                              x=new(8,2048,dtype=torch.int8),xs=new(8,dtype=torch.float32),
                              ids=new(8,dtype=torch.int32),prob=new(8,dtype=torch.float32),
                              gates=new(8,1536),output=new(2048))
            self.meta[i]={}

    def write(self,i,**items):
        for name,t in items.items():
            dst=self.data[i][name]
            assert dst.dtype==t.dtype
            dst.index_copy_(0,self.slot,t.reshape((1,)+tuple(dst.shape[1:])))

    def install(self):
        old_rank=rank_live.fused
        old_tail=tail_live.launch
        old_norm=decode_bridge.one
        def norm(x,res,weight,*args,**kwargs):
            i=len(self.worker._router_norm.sequence)
            if i in self.data and torch.cuda.is_current_stream_capturing():
                self.write(i,norm_x=x,residual=res)
                self.gamma[i]=weight
            return old_norm(x,res,weight,*args,**kwargs)
        def rank(fn,mode,x,w,xs,ws,logits,ids,prob,y):
            i=self.worker._projections.ranked.count
            old_rank(fn,mode,x,w,xs,ws,logits,ids,prob,y)
            if i in self.data:
                assert mode==7 and len(x) in (1,8)
                self.meta[i]["rows"]=len(x)
                self.write(i,x=x.expand(8,2048),xs=xs.reshape(-1).expand(8),logits=logits,
                           ids=ids,prob=prob,gates=y)
        def tail(fn,data,mode,tree,check=False):
            i=self.worker._tail.calls-1
            y=old_tail(fn,data,mode,tree,check)
            if i in self.data:
                assert mode==31 and tree==2 and not check
                self.write(i,output=y)
                if i==47:
                    self.count.add_(1)
                    self.slot.add_(1).remainder_(127)
            return y
        rank_live.fused=rank
        tail_live.launch=tail
        decode_bridge.one=norm

    def begin(self):
        self.count.zero_()
        self.slot.zero_()

    def save(self,root):
        assert int(self.count.item())==127 and int(self.slot.item())==0
        rows={}
        for i,values in self.data.items():
            row={k:v.detach().cpu().clone() for k,v in values.items()}
            row["gamma"]=self.gamma[i].detach().cpu().clone()
            n=self.meta[i]["rows"]
            if n==1:
                row["x"]=row["x"][:,:1].contiguous().clone()
                row["xs"]=row["xs"][:,:1].contiguous().clone()
            assert torch.isfinite(row["output"]).all()
            ids=torch.argsort(row["logits"].float(),dim=1,descending=True,stable=True)[:,:8]
            assert torch.equal(ids,row["ids"])
            rows[i]=row
        path=Path(root)/"decode.pt"
        torch.save(rows,path)
        return dict(untimed=True,layers=list(rows),steps=127,bytes=path.stat().st_size,meta=self.meta)


class PageWorker(decode_bridge.PageWorker):
    def load_model(self,*args,**kwargs):
        result=super().load_model(*args,**kwargs)
        self._ffn_ring=Ring(self)
        self._ffn_ring.install()
        return result
