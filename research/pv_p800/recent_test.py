"""A/B the auxiliary diagonal / local peak predictor, without bypassing guards."""
import argparse
from pathlib import Path
import json
import torch

from boundary import configure
from probe_history import full, cal, SYMBOL, _select_repairs_vectorized
from check_mixed_stripes_k512 import measure
from pv_recent import refine


def verify(q,k,qs,ks):
    order=cal.layout_indices(q.device)[0]
    source=q.flatten(0,1).index_select(0,order)
    steps=qs.flatten().index_select(0,order)*160000.
    prev=torch.empty_like(steps)
    checked={}
    # Thirty-two stripes, spanning all groups and the first/last queries.
    ids=torch.tensor([i*131 for i in range(31)]+[4095]).long()
    index=order.cpu().view(-1,64)[ids]
    held=q.cpu().reshape(-1,128)[index].float()
    row_step=qs.cpu().flatten()[index]
    positions=k.size(1)-8192+index%8192
    kv=index//65536
    real=k.cpu()[kv,positions].float()
    scores=held@real.transpose(1,2)*row_step[:,:,None]*ks.cpu()[kv,positions][:,None,:]
    for mode in (1,2):
        prev.fill_(-1.e10)
        refine(source,k,steps,ks,prev,mode,8.)
        ref=scores.diagonal(dim1=-2,dim2=-1) if mode==1 else scores.masked_fill(
            torch.ones(64,64,dtype=torch.bool).triu(1),-torch.inf).amax(2)
        z=prev.cpu().view(-1,64)[ids]
        err=float((z+8.-ref).abs().max())
        print("LOCAL_PEAK",mode,err,(z+8)[:1,:6].tolist(),ref[:1,:6].tolist(),(z+8.-ref).abs().argmax().item())
        checked[mode]=err
        assert err<.002
        prev.fill_(-1.e10)
        refine(q.transpose(0,1).contiguous(),k,steps,ks,prev,mode,8.,token_major=True)
        assert torch.allclose(prev.cpu().view(-1,64)[ids],z,atol=.002,rtol=0)
    return checked


def replay(source):
    state=torch.load(source,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(state[n].cuda() for n in ("q","k","v","qs","ks"))
    context=k.size(1)
    output=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    name="p800_compact_writeback_bank_anchor" if context<=16384 else SYMBOL
    summary={"peak_error":verify(q,k,qs,ks)}
    ready={}
    for mode,bias in [(0,0),(1,8),(2,4),(2,6),(2,8),(2,10),(2,12)]:
        cal.RECENT,cal.RECENT_BIAS=mode,bias
        task=full.build_compact(q,k,v,qs,ks,output,flags,name,certified_v_gain=True)
        task()
        bits=flags.cpu()
        plan=_select_repairs_vectorized(bits)
        frozen=state["repair_plan"]
        assert context in (8192,16384,24576,32768)
        reference=state["output"].float()
        matched=torch.ones((8192,32),dtype=torch.bool)
        for start,chunk in plan:
            for h,t in chunk: matched[start+128*t:start+128*t+128,h]=False
        err=float((output.cpu().float()[matched]-reference[matched]).norm()/reference[matched].norm().clamp_min(1.e-8))
        label=f"m{mode}_b{bias}"
        summary[label]=dict(tiles=sum(len(t) for _,t in plan), windows=len(plan),
                           low=int((bits&1!=0).sum()),high=int((bits&2!=0).sum()),
                           checked_rows=int(matched.sum()),difference_l2=err,matched_original=frozen==plan)
        print(source.stem,label,summary[label])
        def one(runner=task.stages[0],current=mode,margin=bias):
            cal.RECENT,cal.RECENT_BIAS=current,margin
            return runner(prepare=True)
        if (mode,bias) in [(0,0),(1,8),(2,8)]:
            ready[label]=one
    summary["timing"]=measure(ready)
    print("READY",source.stem,{k:round(v["ms"],4) for k,v in summary["timing"].items()})
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--early",default="/states/mass1f/live-tensors",type=Path)
    p.add_argument("--late",default="/states/fast2/live-tensors",type=Path)
    p.add_argument("--layers",type=int,nargs="+",default=[50,66,95,146,162,191,47])
    p.add_argument("--out",type=Path,default=Path("recent.json"))
    a=p.parse_args()
    configure()
    data={}
    for i in a.layers:
        data[i]=replay((a.early if 48<=i<96 else a.late)/f"tail-layer-{i}.pt")
        a.out.write_text(json.dumps(data,allow_nan=False))
