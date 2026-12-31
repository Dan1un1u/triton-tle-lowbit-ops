"""Time the actual routed producer and layout-aware Down, including the joined path."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import json

from blocked import GROUP,KINDS


def pairings(up,down):
    if not up or not down or up[0]!="skew256" or down[0]!="base":
        raise ValueError("include the original routed layout as control")
    if len(set(up))!=len(up) or len(set(down))!=len(down) or not set(up[1:])<=set(KINDS):
        raise ValueError("unknown or duplicated activation driver")
    keys=[k for k in down if k.startswith("tiles")]
    if len(up)<2 or not keys or not set(keys)<={"tiles","tileskeep"}:
        raise ValueError("blocked consumer and producer must be tested together")
    if not set(down)<=set(keys)|{"base","whole","keep","wholekeep","panel","panelkeep"}:
        raise ValueError("unknown load policy")
    return [(a,b) for a in up for b in down if (a=="skew256")==(b not in keys)]


def unpack(t):
    rows,width=t.shape
    if width!=384 or rows%GROUP or not t.is_contiguous():
        raise ValueError("only complete groups and contiguous bytes")
    return t.view(-1,12,GROUP,32).transpose(1,2).contiguous().view(rows,384)


def run(data,xs,layer,args,rank,measure,collect,same):
    import torch
    import torch_npu
    import torch.distributed as dist
    import moe_bins
    from decode_bench import graphify
    from c8_fixpipe_runtime import C8Fixpipe,NativeKernel
    from c8_pipeline_runtime import C8Pipeline
    from vector_option import resolve
    from moe_nz import replay_nz
    from moe_columns import Stripe,load,prepare
    from panel_down import packed
    if not args.operator_graph or args.inner!=2:
        raise ValueError("use --operator-graph --inner 2")
    up,down=args.layout_up,args.layout_down
    stages=pairings(up,down)
    root=Path("/columns")
    pins={name:h for h,name in (line.split() for line in (root/"objects.sha256").read_text().splitlines())}
    dev=xs[0].device
    torch.npu.config.allow_internal_format=True
    def get(name):
        return data[name].to(dev)
    raw,ids=get("raw"),get("topk_ids")
    inp,order,counts,rows,ends,hist=moe_bins.direct(raw,ids,prefix="match",with_hist=True)
    for name,item in zip(("x","sorted","counts","xs","ends"),(inp,order,counts,rows,ends)):
        same(item,get(name),name)
    assert inp.shape==(262144,2048) and len(inp)%GROUP==0
    del raw,ids
    weight=torch_npu.npu_format_cast(get("gate_w"),29)
    assert torch_npu.get_npu_format(weight)==29
    channel=get("gate_ws")
    nz=replay_nz(xs[1])
    assert xs[0].shape==(len(inp),384)
    expected=packed(get("output"))
    original=get("partial")
    pipeline=C8Pipeline(C8Fixpipe(),8)
    pipe_sha=sha256(pipeline.cube.binary).hexdigest()
    vectors={}
    stripes={}
    checks={}
    funcs={}
    verified={}
    outputs={}
    proof={}
    base_inputs=prepare(xs)[0]
    # Use one copy of the real C8 weights across all schedules. Only the
    # source replay, not the execution loop, needs the old packed tensor.
    for a in up:
        obj="moe_activation.o" if a=="skew256" else "blocked.o"
        symbol=resolve(a,root/obj,pins[obj])
        vectors[a]=NativeKernel(symbol,root/obj,"aiv",48)
        code=sha256(vectors[a].binary).hexdigest()
        if code!=pins[obj]:
            raise ValueError("activation changed")
        proof[a]=[symbol,code]
    for b in down:
        spec=json.loads((root/b/"index.json").read_bytes())["settings"]
        if b!=spec.get("load_mode","base") or spec["weight_layout"]!="nz-bulk":
            raise ValueError("input contract")
        tiled=b.startswith("tiles")
        checks[b]=load(root/b,512,base_inputs,blocked=tiled)[2]
        stripes[b]=Stripe(root/b,[512]*4,dist.group.WORLD,"overlap",packed=True,blocked=tiled)
    del base_inputs

    def gate(a):
        pipeline.vector=vectors[a]
        hidden,gain,codes,scales=pipeline.run(inp,weight,channel,ends,rows)
        assert gain==data["gain"] and codes.is_contiguous() and codes.shape==xs[0].shape
        return hidden,codes,scales
    def verify(a,values,label):
        h,q,s=values
        same(h,get("hidden"),label+" Gate/Up")
        same(q if a=="skew256" else unpack(q),xs[0],label+" codes")
        same(s,xs[2],label+" scales")
        verified[label]=[h.numel(),q.numel(),s.numel()]
    def project(b,values,audit=False):
        _,q,s=values
        params=(q,nz,s,xs[3],counts,xs[5],order,*xs[-2:])
        return stripes[b].run(params,hist=hist,keep=audit)

    # All unpacking and verification happen outside the captured functions.
    for a in up:
        key="gate:"+a
        call=graphify(lambda name=a:gate(name),1)
        outputs[a]=call(None)
        verify(a,outputs[a],key)
        funcs[key]=call
    for b in down:
        a=up[1] if b.startswith("tiles") else up[0]
        key="down:"+b
        local,global_y=project(b,outputs[a],True)
        same(local,original,key+" local")
        same(global_y,expected,key+" TP")
        call=graphify(lambda name=b,buf=outputs[a]:project(name,buf),1)
        same(call(None),expected,key+" graph TP")
        verified[key]=[local.numel(),global_y.numel()]
        funcs[key]=call
    for a,b in stages:
        key="joined:"+a+"+"+b
        # No prepacked activation is captured by the joined graph.
        sample=gate(a)
        verify(a,sample,key)
        local,global_y=project(b,sample,True)
        same(local,original,key+" local")
        same(global_y,expected,key+" TP")
        del sample,local,global_y
        call=graphify(lambda first=a,last=b:project(last,gate(first)),1)
        same(call(None),expected,key+" graph TP")
        funcs[key]=call
    samples=measure(funcs,args.reps,args.inner)
    if args.trace:
        collect(funcs,layer)
    for key,call in funcs.items():
        value=call(None)
        if key.startswith("gate:"):
            verify(key.split(":")[1],value,key)
        else:
            same(value,expected,key+" final TP")
    ms={key:round(median(t["ms"]/t["inner"] for t in samples if t["name"]==key),6) for key in funcs}
    metadata={s:h for (obj,s,_),(_,h) in moe_bins.CACHE.items() if obj in ("moe_expand","moe_fold")}
    print("LAYOUT_TIMING",rank,layer,ms,flush=True)
    return dict(layer=layer,graph=True,bitwise=True,compiled=checks,samples=samples,
                pipeline=pipe_sha,activation=proof,meta=metadata,checked=verified,summarized=ms,
                variants={k:v.summary() for k,v in stripes.items()})
