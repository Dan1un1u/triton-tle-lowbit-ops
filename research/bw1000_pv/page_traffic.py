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


def compare_order(cases,lib,report,opts):
    """Counterbalance two physical page mappings without changing their bytes."""
    from page_replay import delta
    kinds=({"plain":23,"flip1":41,"flip2":42,"flip8":43,"flip_xor":44} if opts.flip
           else {"plain":23,"stride":38,"quadratic":39,"transpose":40})
    if opts.pipeline:
        kinds=dict(plain=23,flip8=43,duplicate=45,duplicate_lead=46,lead1=47,lead2=48,lead8=49)
    if opts.predication:
        kinds=dict(plain=23,flip8=43,duplicate=45,early_k=50,early_v=51,early_both=52,score_first=53)
    transforms=(lambda b:b,lambda b:b*73,lambda b:b+2*b*b,lambda b:(b%16)*16+b//16)
    for transform in transforms:
        assert {transform(b)%256 for b in range(256)}==set(range(256))
    if opts.flip:
        for i in range(257):
            for b in (i&1,(i>>1)&1,(i>>3)&1,(i^(i>>3))&1):
                assert {2*i+b,2*i+(1-b)}=={2*i,2*i+1}
    assert all(x[0][-1]==32896 for x in cases)
    rows=[c[0] for c in cases]
    def relink(d,step=0):
        seq=place(d,65536,rotate=True)
        if step:
            for page in seq[1:3]:
                for a in (page.codes,page.scales):
                    a.copy_(torch.roll(a,step,0))
            seq[3].copy_((seq[3]+step)%514)
        return seq
    # Three independent allocations. Include a possible vLLM wraparound.
    data=dict(random=rows,sequential=[relink(v) for v in rows],
              wrapped=[relink(v,73) for v in rows])
    work={k:[storage(32896,"cuda") for _ in rows] for k in kinds}
    outs={k:[torch.empty_like(x[1][0]) for x in cases] for k in kinds}
    report.update(merge=12,prepared_outside_graph=True,modes=kinds,orders={})
    def invoke(label,kind,whole=True,identify=False):
        for row,b,y in zip(data[label],work[kind],outs[kind],strict=True):
            issue(lib,kinds[kind],*row,b)
            if whole:
                tag=merge(12,b,y)
        if identify:
            return binary_id(tag)
        return tuple(outs[kind]) if whole else tuple(x for buf in work[kind] for x in buf)
    code=invoke("random","plain",identify=True)
    base=[t.clone() for t in invoke("random","plain")]
    original=[t.clone() for t in invoke("random","plain",False)]
    errors=[delta(t,z[1][0]) for t,z in zip(base,cases,strict=True)]
    assert max(errors)<.01
    for label in data:
        rec=report["orders"][label]=dict(same_l2=errors,merge_code=code)
        for kind in kinds:
            assert invoke(label,kind,identify=True)==code
            assert all(torch.equal(x,y) for x,y in zip(invoke(label,kind),base,strict=True))
            assert all(torch.equal(x,y) for x,y in zip(invoke(label,kind,False),original,strict=True))
        rec.update(exact_partials=True,exact_output=True)
        for whole in (False,True):
            times,_=paired({k:lambda k=k:invoke(label,k,whole) for k in kinds},
                           rounds=opts.rounds,burst=opts.burst)
            part="full" if whole else "partial"
            rec[part]=times
            print(label,part,{k:round(v/len(rows),3) for k,v in times["median_us"].items()},flush=True)
    report["complete"]=True
    Path("order.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")


def footprint(cases,lib,report,opts):
    rows=[item[0] for item in cases]
    def mapped(data,kind,pitch=65536,vpos=0):
        # All mappings use the same 514 physical slots. Retain the final
        # partially valid pair, and preserve each logical dot and merge.
        q,k,v,t,l,n=data
        order=torch.arange(514,device="cuda",dtype=torch.int32)
        j=order[:512]
        if kind=="pairs":
            order[:512]=2*torch.randperm(256,device="cuda",dtype=torch.int32)[j//2]+(j&1)
        if kind=="affine":
            order[:512]=((j>>1) + (j&1)*256)
        if kind=="separated":
            order[1:512:2]=torch.randperm(256,device="cuda",dtype=torch.int32)*2+1
        if kind=="swapped":
            order[:512]=j^1
        if kind=="xor":
            order[:512]=j^((j&1)*254)
        if kind=="scatter":
            order[:512]=torch.randperm(512,device="cuda",dtype=torch.int32)
        assert order.unique().numel()==514
        dest=place(data,pitch,vpos,rotate=True)
        for x,y in zip((k,v),dest[1:3]):
            for attr in ("codes","scales"):
                values=getattr(x,attr).index_select(0,t[0,:514].long())
                getattr(y,attr).index_copy_(0,order.long(),values)
        return q,dest[1],dest[2],order[None,:],l,n
    specs=dict(stock=[],sequential=[],pairs=[],affine=[],separated=[],swapped=[],xor=[],scatter=[],
               v4k=[65536,4096],v16k=[65536,16384],tight=[33792,0],
               gap4k=[61440,0],gap256=[65280,0])
    report.update(diagnostic=True,mode=23,merge=12,prepared_outside_graph=True,specs=specs)
    series={k:rows if k=="stock" else [mapped(x,k,*v) for x in rows] for k,v in specs.items()}
    report["physical"]=measure(lib,series,opts)
    report["complete"]=True
    Path("footprint.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
