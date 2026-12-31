"""Validate the whole routed tensor including band boundaries and row scales."""
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch
import torch_npu

from c8_fixpipe_runtime import NativeKernel, C8Fixpipe
from c8_pipeline_runtime import C8Pipeline, VectorBandArguments, enqueue
from decode_bench import graphify


def run(data,layer,args,rank,measure,collect):
    dev=f"npu:{rank}"
    torch.npu.config.allow_internal_format=True
    def send(k):
        return data[k].to(dev)
    x=send("x")
    w=torch_npu.npu_format_cast(send("gate_w"),29)
    ws=send("gate_ws")
    rows=send("xs")
    ends=send("ends")
    hw=send("hidden")
    gain=float(data["gain"])
    q,sc=send("q"),send("s")
    assert hw.shape==(262144,768) and q.shape==(262144,384)
    half=(hw.float()*(rows.reshape(-1,1)*gain)).half()
    assert torch.isfinite(half).all()
    assert torch.isfinite(hw).all()
    ref=torch_npu.npu_swiglu(half,dim=-1)
    def check(dest,codes,scales):
        for k,y,y0 in (("codes",codes,q),("scales",scales,sc)):
            assert y.shape==y0.shape and y.dtype==y0.dtype
            if not torch.equal(y.view(torch.uint8),y0.view(torch.uint8)):
                changed=int((y!=y0).sum().item())
                err=float((y.float()-y0.float()).norm()/y0.float().norm())
                raise ValueError((layer,rank,dest,k,changed,err))
    def control(label,pipeline,bands,full):
        vector=pipeline.vector
        def once():
            codes,scales=torch.empty_like(q),torch.empty_like(sc)
            step=128//bands
            for e in range(0,128,step):
                params=VectorBandArguments(hw.data_ptr(),rows.data_ptr(),codes.data_ptr(),
                                            scales.data_ptr(),len(hw),gain,ends.data_ptr(),e,e+step)
                enqueue(vector,params,torch.npu.current_stream())
            return codes,scales
        if not full:
            return once
        def chain():
            _,factor,a,b=pipeline.run(x,w,ws,ends,rows)
            assert gain==factor
            return a,b
        return chain
    old=NativeKernel("flagos_swiglu_band_div",Path("/mid-ab/div.o"),"aiv",48)
    pins={k:h for h,k in (s.split() for s in Path("/columns/objects.sha256").read_text().splitlines())}
    funcs={}
    def add(key,fn):
        def verify(y):
            if key=="act:fp16":
                assert torch.equal(y.view(torch.uint8),ref.view(torch.uint8))
            else:
                check(key,*y)
        verify(fn())
        graph=graphify(fn,1)
        verify(graph(None))
        funcs[key]=graph
    add("act:fp16",lambda:torch_npu.npu_swiglu(half,dim=-1))
    kernels={}
    rejected={}
    alternate={}
    keepalive=[]
    import re
    if len(set(args.activation))!=len(args.activation):
        raise ValueError("choose distinct activation suffixes")
    obj=Path("/columns/moe_activation.o").read_bytes()
    for opt in args.activation:
        if not re.fullmatch("[a-z][a-z0-9_]*",opt) or opt=="base" or (
                ("moe_swiglu_"+opt).encode("ascii")+bytes(1)) not in obj:
            raise ValueError(f"activation {opt!r} not available")
    for opt in ("base",*args.activation):
        pipe=C8Pipeline(C8Fixpipe(),8)
        if opt=="base":
            pipe.vector=old
        else:
            pipe.vector=NativeKernel("moe_swiglu_"+opt,Path("/columns/moe_activation.o"),"aiv",48)
            assert sha256(pipe.vector.binary).hexdigest()==pins["moe_activation.o"]
        keepalive.append(pipe)
        kernels[opt]=sha256(pipe.vector.binary).hexdigest()
        if opt=="recprobe":
            # This changes arithmetic and never enters the exact timing table.
            # Check launch segmentation and replay repeatability separately.
            ref_codes,ref_scale=control(opt,pipe,1,False)()
            a,b=control(opt,pipe,8,False)()
            assert torch.equal(ref_codes,a) and torch.equal(ref_scale,b)
            restored=a.float()*b.float().view(-1,1)
            expected=q.float()*sc.float().view(-1,1)
            delta=float((restored-expected).norm()/expected.norm())
            def proof(output):
                y,z=output
                assert torch.equal(y,a) and torch.equal(z,b)
            probes={}
            for label,bands,chain in (("single",1,False),("band",8,False),("chain",8,True)):
                probes[label]=graphify(control(opt,pipe,bands,chain),1)
                proof(probes[label](None))
            diag=measure(probes,args.reps,args.inner)
            for fn in probes.values():
                proof(fn(None))
            alternate[opt]=dict(changed_codes=int((a!=q).sum()),changed_scales=int((b!=sc).sum()),
                restored_vs_division=delta,metrics={key:median(s["ms"]/s["inner"] for s in diag
                if s["name"]==key) for key in probes},timed_separately=True)
            del expected,restored,a,b,ref_codes,ref_scale,probes
            continue
        if opt in ("deq0","deq1","signed","signfifo"):
            # Explicitly record incompatible hardware pack formats and never
            # benchmark or select a candidate rejected by either rank.
            import torch.distributed as dist
            y,z=control(opt,pipe,8,False)()
            wrong=torch.stack([(y!=q).sum(),(z.view(torch.int32)!=sc.view(torch.int32)).sum()])
            dist.all_reduce(wrong)
            counts=wrong.cpu().tolist()
            if any(counts):
                rejected[opt]=dict(code=counts[0],scale=counts[1])
                print("ACTIVATION_REJECT",rank,layer,opt,counts,flush=True)
                continue
        add("act:"+opt,control(opt,pipe,8,False))
        add("single:"+opt,control(opt,pipe,1,False))
        if args.with_chain:
            add("chain:"+opt,control(opt,pipe,8,True))
    rows_out=measure(funcs,args.reps,args.inner)
    if args.trace:
        collect(funcs,layer)
    for key,fn in funcs.items():
        if key!="act:fp16":
            check(key,*fn(None))
    ms={k:round(median(a["ms"]/a["inner"] for a in rows_out if a["name"]==k),6) for k in funcs}
    print("ACTIVATION_MS",rank,layer,ms,flush=True)
    return dict(layer=layer,graph=True,bitwise_timed=True,samples=rows_out,summarized=ms,
                objects=kernels,rejected_both_ranks=rejected,alternate_arithmetic=alternate)
