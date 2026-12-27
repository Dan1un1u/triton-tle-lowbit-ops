"""Decode rank → panel GEMV crossover.

Use eight real activations and expert products. For archived fixtures without
router logits, construct finite BF16 rows that induce the same eight experts.
Those timings are an issue-pressure screen only and never qualify a model.
"""
import ctypes as ct
import json
import os
from pathlib import Path

import torch
from bench_five import paired
from mv_device import load,launch
from route_device import route


def prepare():
    lib=ct.CDLL(str(Path("wave_mv.so").resolve(strict=True)))
    fn=lib.decode_rank_gate
    fn.restype=ct.c_int
    fn.argtypes=[ct.c_void_p]*8+[ct.c_int]*3+[ct.c_void_p]
    return fn


def fused(fn,mode,x,w,xs,ws,logits,ids,prob,y):
    assert x.shape in ((1,2048),(8,2048)) and w.shape==(128,1536,2048)
    assert x.dtype==w.dtype==torch.int8 and xs.dtype==ws.dtype==prob.dtype==torch.float32
    assert xs.numel()==len(x) and ws.numel()==128*1536
    assert y.shape==(8,1536) and y.dtype in (torch.bfloat16,torch.float16)
    assert logits.dtype==torch.bfloat16 and logits.shape==(1,128)
    assert ids.dtype==torch.int32 and ids.numel()==prob.numel()==8
    ts=(x,w,xs,ws,logits,ids,prob,y)
    assert all(a.device==x.device and a.is_cuda and a.is_contiguous() for a in ts)
    status=fn(*(a.data_ptr() for a in ts),len(x),int(y.dtype==torch.float16),mode,
              torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError(f"rank gate status {status}")


def run(read,reference,cases,args):
    import gate_panel
    torch.set_num_threads(4)
    feed=json.loads((cases/"inputs.json").read_bytes())
    assert feed["replays"]==127 and set(feed["counts"].values())=={48}
    items=[a for a in feed["items"] if a["tag"]=="gate"]
    assert [a["layer"] for a in items]==feed["layers"] and len(items)==8
    samples=[read(i) for i in items]
    controls=[reference(a) for a in samples]
    old,sha=load()
    fused_call=prepare()
    spec=gate_panel.LAYOUTS[gate_panel.MV_MODE[53]]
    expected=[]
    real=(cases/"selected-logits.pt").exists()
    if real:
        data=torch.load(cases/"selected-logits.pt",map_location="cuda:0",weights_only=True)
        assert data.shape==(8,128) and torch.isfinite(data).all()
    for j,case in enumerate(samples):
        w=case["w"]
        case["w"]=gate_panel.weight(w,spec)
        ids=case["ids"].long().reshape(1,8)
        if real:
            logits=data[j:j+1]
        else:
            logits=torch.full((1,128),-1.,device=w.device,dtype=torch.bfloat16)
            values=3.-j*.4-torch.arange(8,device=w.device)*.125
            logits.scatter_(1,ids,values.bfloat16().view(1,8))
        case["logits"]=logits
        assert torch.equal(torch.argsort(logits.float(),descending=True,stable=True)[:,:8],ids)
        expected.append((ids,logits.float().gather(1,ids).softmax(1)))
    modes=(0,1,2,3,4,5,6,7)
    outs={m:[(torch.empty_like(c),torch.empty((1,8),dtype=torch.int32,device=c.device),
               torch.empty((1,8),dtype=torch.float32,device=c.device),torch.empty((1,8),dtype=torch.int32,device=c.device))
              for c in controls] for m in modes}

    def evaluate(m):
        for a,(y,i,w,s) in zip(samples,outs[m],strict=True):
            if m==0:
                route(w,i,s,a["logits"],True,"key")
                launch(old,53,a["x"],a["w"],a["xs"],a["ws"],i.view(-1),y)
            else:
                fused(fused_call,m,a["x"],a["w"],a["xs"],a["ws"],a["logits"],i,w,y)
        return tuple(t for rec in outs[m] for t in rec[:3])

    for m in modes:
        evaluate(m)
    timing,_=paired({str(m):lambda m=m:evaluate(m) for m in modes},rounds=args.rounds,burst=args.burst)
    checks={}
    for m in modes:
        errors=[]
        for (y,i,w,_),ref,(ids,prob) in zip(outs[m],controls,expected,strict=True):
            assert torch.equal(i.long(),ids) and torch.equal(y,ref)
            errors.append(float((prob-w).norm()/prob.norm()))
        assert max(errors)<1e-5
        checks[m]=dict(worst_weight=max(errors),changed=0,ids_equal=True,
                       weights_changed=sum(int((a[2]!=b[2]).sum()) for a,b in zip(outs[m],outs[0],strict=True)))
    record=dict(library=sha,board=int(os.environ["BW1000_EXPECTED_PCI_BUS"]),complete=True,
                actual_logits=real,layers=feed["layers"],tests=checks,timing=timing)
    Path("rank-gate.json").write_text(json.dumps(record,allow_nan=False)+"\n")
    print("actual logits",real,"per-layer us",{k:round(v/8,3) for k,v in timing["median_us"].items()},flush=True)
