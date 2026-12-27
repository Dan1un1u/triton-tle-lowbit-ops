"""Address-only interventions on the real BW1000 Decode page reader."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from bench_five import paired
from page_device import issue, merge, storage
from moe_next import binary_id


def place(data, pitch, v_start=0, rotate=False):
    q,k,v,table,length,keys=data
    assert pitch%256==0 and pitch<=65536 and v_start%256==0 and 33792+v_start<=pitch
    def pages(src,start):
        n=len(src.codes)
        raw=torch.empty((n,pitch),dtype=torch.uint8,device="cuda")
        codes=raw[:,start:start+32768].view(torch.int8).view(n,64,4,128)
        scales=raw[:,start+32768:start+33792].view(torch.float32).view(n,64,4)
        codes.copy_(src.codes)
        scales.copy_(src.scales)
        assert codes.stride(0)==pitch and scales.stride(0)*4==pitch
        return SimpleNamespace(codes=codes,scales=scales)
    if rotate:
        indices=table[0,:514].long()
        k,v=(SimpleNamespace(codes=x.codes[indices],scales=x.scales[indices]) for x in (k,v))
        table=torch.arange(514,device="cuda",dtype=torch.int32)[None,:]
    return q,pages(k,0),pages(v,v_start),table,length,keys


def repeat_pages(data,period):
    q,k,v,table,length,keys=data
    # Replace data outside the first period in both arms. One arm reads
    # aliases of the first pages. The other reads byte-identical copies at
    # distinct page addresses. Logical scores and outputs must not change.
    dense=place(data,65536)
    common=table.clone()
    row=torch.arange(514,device="cuda")%period
    common[0,:514]=table[0,:514].index_select(0,row)
    for source,dst in zip((k,v),dense[1:3]):
        for name in ("codes","scales"):
            read=getattr(source,name).index_select(0,common[0,:514].long())
            getattr(dst,name).index_copy_(0,table[0,:514].long(),read)
    return dense,(q,k,v,common,length,keys)


def measure(lib,series,opts):
    n=len(next(iter(series.values())))
    scratch={k:[storage(32896,"cuda") for _ in range(n)] for k in series}
    out={k:[torch.empty((1,32,128),device="cuda",dtype=torch.bfloat16) for _ in range(n)] for k in series}
    def invoke(tag,full=True,identify=False):
        for x,b,y in zip(series[tag],scratch[tag],out[tag],strict=True):
            issue(lib,23,*x,b)
            if full:
                handle=merge(12,b,y)
        if identify:
            return binary_id(handle)
        return tuple(out[tag]) if full else tuple(v for row in scratch[tag] for v in row)
    ref=next(iter(series))
    merge_isa=invoke(ref,identify=True)
    for tag in series:
        assert invoke(tag,identify=True)==merge_isa
        assert all(torch.equal(a,b) for a,b in zip(out[ref],out[tag],strict=True))
        for r,t in zip(scratch[ref],scratch[tag],strict=True):
            assert all(torch.equal(a,b) for a,b in zip(r,t,strict=True))
    result=dict(exact_partials=True,exact_output=True,merge_code=merge_isa)
    for full in (False,True):
        timers,_=paired({k:(lambda k=k:invoke(k,full)) for k in series},
                        rounds=opts.rounds,burst=opts.burst)
        part="full" if full else "partial"
        result[part]=timers
        print(part,{k:round(x/n,3) for k,x in timers["median_us"].items()},flush=True)
    return result


def run(cases,lib,report,opts):
    # Cold elements are one real prefix and a replay suffix. The copies below
    # are prepared before graph capture, never claimed as production speedups.
    rows=[c[0] for c in cases]
    assert all((i.codes.stride(0),i.scales.stride(0))==(65536,16384)
               for r in rows for i in r[1:3])
    report.update(mode=23,merge=12,diagnostic=True,prepared_outside_graph=True)
    choices=dict(stock=rows,clone=[place(c,65536) for c in rows],
                 offset_v=[place(c,65536,4096) for c in rows],
                 compact=[place(c,33792) for c in rows],
                 logical=[place(c,65536,rotate=True) for c in rows])
    report["placement"]=measure(lib,choices,opts)
    del choices
    report["working_set"]={}
    for period in (1,16,64,256):
        print("period",period,flush=True)
        dense,same=zip(*(repeat_pages(c,period) for c in rows),strict=True)
        report["working_set"][period]=measure(lib,dict(dense=dense,alias=same),opts)
    report["complete"]=True
    Path("traffic.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
