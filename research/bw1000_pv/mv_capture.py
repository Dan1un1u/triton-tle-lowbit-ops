"""Opt-in untimed final Decode row for three packed GEMVs; device-local data only."""
import json
from pathlib import Path

import torch

LAYERS = (0, 6, 12, 18, 24, 30, 36, 47)


def bind(dense, expert, runtime, capture, encode, project):
    """Patch both aliases the corresponding worker actually resolves."""
    original = dense.packed_decode_gemv
    assert original is expert.packed_decode_gemv
    old_encode = runtime.encode_o_projection

    def quant(x, **kw):
        if capture() and x.shape == (1,4096):
            return encode(old_encode,x,kw)
        return old_encode(x, **kw)

    def wrapped(x,w,xs,ws,**kw):
        if capture() and w.shape[-2:] in [(5120,2048),(2048,4096),(1536,2048)]:
            return project(original,x,w,xs,ws,kw)
        return original(x,w,xs,ws,**kw)

    runtime.encode_o_projection = quant
    dense.packed_decode_gemv = expert.packed_decode_gemv = wrapped


class Projections:
    def __init__(self):
        from backends.hygon_bw1000 import graph_gemv as g
        import bw1000_paired_gate_worker as b
        self.counts = dict(qkv=0, o=0, gate=0, raw=0)
        self.records = {}
        self.raw = {}
        self.warps = set()
        bind(g,b,g.pipeline,lambda: g.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing(),
             self.encode,self.project)

    def encode(self,old,x,kw):
        i=self.counts['raw']
        self.counts['raw']+=1
        if i in LAYERS:
            self.raw[i]=x.clone()
            self.warps.add(kw.get("num_warps",4))
        return old(x,**kw)

    def project(self,old,x,w,xs,ws,kw):
        tag = {5120:"qkv",2048:"o",1536:"gate"}[w.size(-2)]
        layer = self.counts[tag]
        self.counts[tag] += 1
        out=old(x,w,xs,ws,**kw)
        if layer in LAYERS:
            frame = dict(x=x.clone(),xs=xs.clone(),w=w,ws=ws,y=out.clone())
            if tag=="gate":
                frame["ids"]=kw["expert_ids"].clone()
            self.records[tag,layer]=(frame,{key:int(kw[key]) for key in
                ("block_n","word_tile","num_warps","paired_gate_columns") if key in kw})
        return out

    def export(self,logits=None):
        assert set(self.counts.values())=={48},self.counts
        assert len(self.warps)==1 and len(self.records)==3*len(LAYERS)
        folder=Path("/work/gemv-input")
        folder.mkdir(mode=0o700)
        if logits is not None:
            assert logits.shape==(127*48,128) and logits.dtype==torch.bfloat16
            final=logits[-48:][list(LAYERS)].detach().contiguous()
            selected=torch.argsort(final.float(),dim=-1,descending=True,stable=True)[:,:8]
            for idx,layer in enumerate(LAYERS):
                observed=self.records["gate",layer][0]["ids"].reshape(8)
                assert torch.equal(selected[idx],observed.long())
            torch.save(final.cpu(),folder/"selected-logits.pt")
        items=[]
        for (tag,layer),(state,config) in sorted(self.records.items()):
            if tag=="o":
                state["raw"]=self.raw[layer]
            if tag=="gate":
                # Never export unrouted experts. Restore sparse addresses on replay.
                ids=state["ids"].reshape(-1).long()
                assert len(ids)==len(torch.unique(ids))==8
                for k in ("w","ws"):
                    state[k]=state[k].view(128,-1).index_select(0,ids)
            name=f"{tag}-{layer}.pt"
            saved={k:t.detach().to("cpu",copy=True).contiguous() for k,t in state.items()}
            torch.save(saved,folder/name)
            items.append(dict(tag=tag,layer=layer,name=name,config=config,
                              shapes={k:list(t.shape) for k,t in saved.items()},
                              dtypes={k:str(t.dtype) for k,t in saved.items()}))
        return dict(counts=self.counts, layers=LAYERS, warps=self.warps.pop(), items=items)
