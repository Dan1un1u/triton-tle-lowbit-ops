"""Separate V calibration cost from FP8 PV arithmetic. Standalone diagnostic."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

import fp_seal
import seal
from float_path import FloatWorkspace
from graph import read, capture_graph, time_graphs
from runtime import Workspace
from trial import diff
from projected import prepare
from backends.mthreads_s5000.prefill_qkv import quantize_prefill_qkv


@triton.jit
def _fit(V, VS, TABLE, META, STRIDE: tl.constexpr, SS: tl.constexpr,
         MEAN: tl.constexpr, PEAK: tl.constexpr):
    # One program owns a KV head/channel. Never read a future page.
    ch = tl.program_id(0)
    head = ch // 128
    col = ch % 128
    idx = tl.arange(0,8192)
    page = tl.load(TABLE+idx//64)
    slot = idx % 64
    raw = tl.load(V+page*STRIDE+head*8192+col*64+slot)
    scale = tl.load(VS+page*SS+slot*4+head)
    x = tl.where(idx >= 256, raw.to(tl.float32)*scale, 0.)
    if MEAN:
        tl.store(META+ch, tl.sum(x,0)*(1./7936.))
    else:
        tl.store(META+ch, 0.)
    if PEAK:
        tl.store(META+512+ch, tl.maximum(tl.max(tl.abs(x),0),1.e-5)*(1./254.))
    else:
        tl.store(META+512+ch, 1./16.)


class Probe(Workspace):
    def calibrate(self):
        if self.method=="original":
            return super().calibrate()
        v=self.v
        _fit[(512,)](v.codes,v.scales,self.table,self.meta,v.codes.stride(0),v.scales.stride(0),
                     self.method!="zero",self.method!="fixed",num_warps=self.warps)


def measure(a,layer,ctx,flibs,libs):
    data=read(ctx,layer)
    q,k,v,pt,*_=data
    slots=torch.arange(ctx-8192,ctx,device=q.codes.device,dtype=torch.long)
    slots=(pt[0].index_select(0,slots//64).long()*64+slots%64).contiguous()
    query,key,value,*_=prepare(data)(layer)
    ops={}
    items={}
    original=None
    for mode in ("fp16","original","mean4","zero4","mean8","zero8","fixed8"):
        if mode=="fp16":
            w=FloatWorkspace(data,*flibs)
        else:
            w=Probe(data,*libs,a.history.name)
            w.method=mode if mode=="original" else mode[:-1]
            w.warps=None if mode=="original" else int(mode[-1])
        out=torch.empty_like(query)
        def full(ws=w,y=out):
            ws.q=quantize_prefill_qkv(query,key,value,slots,k,v,rows=32,warps=8,head_major_v=True)
            assert ws.q is not None
            return ws.run(y)
        expected=full().cpu()
        if mode=="fp16":
            ref=expected
        item=dict(l2=diff(expected,ref),sha256=hashlib.sha256(expected.view(torch.uint8).numpy()).hexdigest())
        if mode!="fp16":
            meta=w.meta.cpu()
            if mode=="original":
                original=meta
                baseline=expected
            item.update(delta_original=diff(expected,baseline),
                        center_max_difference=float((meta[:512]-original[:512]).abs().max()),
                        step_max_difference=float((meta[512:]-original[512:]).abs().max()))
            assert torch.isfinite(meta).all() and (meta[512:]>0).all()
            if mode.startswith("zero"):
                assert not meta[:512].count_nonzero()
            else:
                torch.testing.assert_close(meta[:512],original[:512],rtol=1e-4,atol=2e-6)
            if mode.startswith("fixed"):
                assert (meta[512:]==1./16.).all()
            else:
                torch.testing.assert_close(meta[512:],original[512:],rtol=1e-5,atol=1e-8)
            ops[mode+".cal"]=w.calibrate
            def reuse(ws=w,y=out,table=w.meta.clone()):
                ws.q=quantize_prefill_qkv(query,key,value,slots,k,v,rows=32,warps=8,head_major_v=True)
                return ws.run(y,table)
            assert torch.equal(reuse().cpu(),expected)
            ops[mode+".reuse"]=reuse
        assert torch.isfinite(expected).all()
        g,_=capture_graph(torch.musa,full)
        for i in range(a.stress):
            w.state.fill_(i-3.)
            out.fill_(float("nan"))
            if mode!="fp16":
                w.meta.fill_(float("nan"))
            g.replay()
            assert torch.equal(expected,out.cpu())
        ops[mode]=full
        items[mode]=item
        print(layer,ctx,mode,item["l2"],flush=True)
    result=time_graphs(ops,a.repeats,4)
    print(ctx,{k:round(v,5) for k,v in result["median_ms"].items()},flush=True)
    return dict(layer=layer,context=ctx,details=items,**result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("history",type=Path)
    p.add_argument("fp",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--stress",type=int,default=12)
    p.add_argument("--repeats",type=int,default=51)
    a=p.parse_args()
    proof=seal.verify(a.history)
    guard=fp_seal.verify(a.fp)
    assert a.history.name.startswith("e4-")
    libs=[p/"candidate.so" for p in seal.paths(a.history)]
    flibs=[p/"candidate.so" for p in fp_seal.paths(a.fp,guard)]
    result=dict(gpu=os.environ["PV_GPU"],proof=proof,guard=guard,stress=a.stress,cases=[])
    for layer,ctx in [(47,32768),(26,16384),(26,32768),(23,32768),(0,32768)]:
        result["cases"].append(measure(a,layer,ctx,flibs,libs))
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
