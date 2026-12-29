"""Untimed graph observer for the four layers shared with the Prefill capture."""
from pathlib import Path
import hashlib
import json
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
        self.hidden={}
        self.next_args={}
        if json.loads(Path("ffn-plan.json").read_bytes()).get("trace_hidden"):
            for layer in range(1,48):
                self.hidden[layer]={key:torch.empty((127,width),device="cuda",dtype=torch.bfloat16)
                                    for key,width in (("x",2048),("res",2048),("rout",2048),("proj",5120))}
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
        if self.hidden:
            self.install_hidden()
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

    def install_hidden(self):
        import hidden_live
        run=hidden_live.run

        def tap(case,mode,*args,**kwargs):
            result=run(case,mode,*args,**kwargs)
            if torch.cuda.is_current_stream_capturing():
                layer=self.worker._hidden.order[-1]
                assert layer in self.hidden and layer not in self.next_args and mode==hidden_live.MODE
                x,b,g,w,s,_=case
                out,skip=result
                assert w.shape==(5120,2048) and w.dtype==torch.int8 and w.is_contiguous()
                self.next_args[layer]=(g,w,s)
                for key,t in (("x",x),("res",b),("rout",skip),("proj",out)):
                    buf=self.hidden[layer][key]
                    assert t.dtype==buf.dtype and t.shape==(1,buf.size(1))
                    buf.index_copy_(0,self.slot,t)
            return result

        hidden_live.run=tap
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
        info=dict(untimed=True,layers=list(rows),steps=127,bytes=path.stat().st_size,meta=self.meta)
        if self.hidden:
            assert sorted(self.next_args)==list(range(1,48))
            static={}
            for i,(g,w,s) in self.next_args.items():
                item=static[i]={k:t.detach().cpu().clone() for k,t in self.hidden[i].items()}
                assert torch.isfinite(item["proj"]).all()
                assert torch.equal((item["x"].float()+item["res"].float()).bfloat16(),item["rout"])
                if i-1 in rows:
                    assert torch.equal(item["x"],rows[i-1]["output"])
                item.update(gamma=g.detach().cpu().clone(),w=w.detach().cpu().clone(),
                            ws=s.detach().cpu().clone())
            dest=Path(root)/"after-moe.pt"
            torch.save(static,dest)
            with dest.open("rb") as f:
                dg=hashlib.sha256()
                for buf in iter(lambda:f.read(1<<20),b""):
                    dg.update(buf)
            info["hidden"]=dict(layers=47,steps=127,bytes=dest.stat().st_size,sha256=dg.hexdigest(),
                                production=dict(self.worker._hidden.info))
        return info


class PageWorker(decode_bridge.PageWorker):
    def load_model(self,*args,**kwargs):
        result=super().load_model(*args,**kwargs)
        self._ffn_ring=Ring(self)
        self._ffn_ring.install()
        return result
