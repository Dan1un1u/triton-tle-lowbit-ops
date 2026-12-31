"""Matched same-board FP16 GMM/SwiGLU and complete routed MLP comparisons.

FP16 gets the matching unquantized checkpoint shard. These weights exist only
in the isolated replay process. No full expert matrix is copied in the model.
"""
from contextlib import ExitStack
from pathlib import Path
from statistics import median
import json

import torch
import torch.distributed as dist
import torch_npu
import safetensors

from c8_fixpipe_runtime import NativeKernel,C8Fixpipe
from c8_pipeline_runtime import C8Pipeline, CubeBandArguments, VectorBandArguments, enqueue
from moe_bins import direct
import ordered_down


def load_shard(layer,rank,device,layout):
    root = Path("/float")
    meta = json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
    with ExitStack() as stack:
        files = {}
        def part(e,name):
            key = f"model.layers.{layer}.mlp.experts.{e}.{name}_proj.weight"
            filename = meta[key]
            assert Path(filename).name==filename
            if filename not in files:
                files[filename] = stack.enter_context(safetensors.safe_open(root/filename,framework="pt",device="cpu"))
            w = files[filename].get_tensor(key)
            assert w.dtype == torch.bfloat16
            return w.chunk(2,dim=1 if name=="down" else 0)[rank]
        gu = torch.stack([torch.cat((part(e,"gate"),part(e,"up")),0) for e in range(128)])
        dw = torch.stack([part(e,"down") for e in range(128)])
        assert gu.shape==(128,768,2048) and dw.shape==(128,2048,384)
        def fmt(w):
            trans = w.to(device=device,dtype=torch.float16).transpose(1,2)
            if layout == "transposed":
                return trans
            trans = trans.contiguous()
            if layout == "nz":
                trans = torch_npu.npu_format_cast(trans,29)
            return trans
        return fmt(gu),fmt(dw)


def gmm(x,w,ends):
    y, = torch_npu.npu_grouped_matmul([x],[w],group_list=ends,group_type=0,group_list_type=0,
                                      split_item=3,output_dtype=torch.float16)
    return y


def swish(x):
    return torch_npu.npu_swiglu(x,dim=-1)


def routed(x, ids):
    y,order,ends,_ = torch_npu.npu_moe_init_routing_v2(
        x,ids,expert_num=128,active_num=ids.numel(),active_expert_range=[0,128],expert_tokens_num_type=0,
        expert_tokens_num_flag=True,quant_mode=-1,row_idx_type=0)
    return y, order, ends


def local_reduce(projected,order,prob):
    return torch_npu.npu_moe_token_unpermute(projected,order,probs=prob)


def relative(x,y):
    return ((x.float()-y.float()).norm()/y.float().norm().clamp_min(1e-10)).item()


def test_fp(data,gu,dw,ref_ends,expanded,ids,prob,order,hidden,z,out,ans):
    # Same-precision spot check, independent of the integer error ledger.
    assert torch.isfinite(ans).all()
    assert ans.dtype==torch.float16 and ans.shape==(32768,2048)
    tok = torch.arange(0,32768,401,device=ans.device)
    pick = tok.cpu()
    ix = order.cpu().long().view(-1,8)[pick].flatten()
    inp = data["raw"][pick].half().repeat_interleave(8,dim=0)
    sel = ix.to(ans.device)
    assert torch.equal(expanded[sel].cpu(),inp)
    # CPU FP32 dot then FP16, with identical FP16 operands.
    chosen = ids.cpu()[pick].flatten()
    g1 = torch_npu.npu_format_cast(gu,2).cpu() if torch_npu.get_npu_format(gu)==29 else gu.cpu()
    g2 = torch_npu.npu_format_cast(dw,2).cpu() if torch_npu.get_npu_format(dw)==29 else dw.cpu()
    gate = torch.empty((len(sel),768),dtype=torch.float16)
    down = torch.empty((len(sel),2048),dtype=torch.float16)
    tmp = z[sel].cpu()
    for e in chosen.unique().tolist():
        j = chosen==e
        gate[j]=(inp[j].float()@g1[e].float()).half()
        down[j]=(tmp[j].float()@g2[e].float()).half()
    h = hidden[sel].cpu().float()
    a,b = h.chunk(2,dim=1)
    restored = (out[sel].cpu().float().view(-1,8,2048)*prob.cpu()[pick].float()[:,:,None]).sum(1)
    score = dict(gate=relative(hidden[sel].cpu(),gate),silu=relative(tmp,(torch.nn.functional.silu(a)*b).half()),
                 down=relative(out[sel].cpu(),down),merge=relative(ans[tok].cpu(),restored.half()))
    assert max(score.values())<0.01,score
    return score


def run(data,layer,args,rank,measure,collect,bind):
    device=f"npu:{rank}"
    torch.npu.config.allow_internal_format=True
    x=data["raw"].to(device)
    tokens=x.half()
    ids=data["topk_ids"].to(device)
    prob=data["probs"].to(device)
    pf=prob.half()
    gu,dw=load_shard(layer,rank,device,args.vendor)
    a,order,end=routed(tokens,ids)
    # unpermute consumes token->expanded. Orbit's grouped kernel consumes
    # the reverse, i.e. expanded->token. Verify the exact permutation.
    assert torch.equal(torch.argsort(order.cpu().long()).int().flatten(),data["sorted"].flatten())
    assert torch.equal(end.cpu().flatten(),data["ends"].flatten())
    h=gmm(a,gu,end)
    z=swish(h)
    p=gmm(z,dw,end)
    ans=local_reduce(p,order,pf)
    accuracy=test_fp(data,gu,dw,end,a,ids,pf,order,h,z,p,ans)
    print("VENDOR_L2",rank,layer,accuracy,flush=True)
    wt=torch_npu.npu_format_cast(data["gate_w"].to(device),29)
    ch=data["gate_ws"].to(device)
    w=data["down_packed"].to(device)
    ws=data["down_ws"].to(device)
    import replay_options as opt
    strict=opt.validate(args)
    local=overlap=None
    prefix="counts"
    if args.down_stripes:
        from moe_columns import Stripe
        widths=[2048//args.down_stripes]*args.down_stripes
        options=dict(blocked=bool(args.blocked_vector),reuse=args.plane_reuse)
        local=Stripe("/stripes",widths,tail=args.local_restore,**options)
        overlap=Stripe("/stripes",widths,dist.group.WORLD,"overlap",**options)
        prefix="match"
    u,idx,cnt,rs,ends=direct(x,ids,prefix=prefix)
    pipe=C8Pipeline(C8Fixpipe(),8)
    pipe.vector=NativeKernel("flagos_swiglu_band_div",Path("/mid-ab/div.o"),"aiv",48)
    from hashlib import sha256
    from vector_option import for_replay
    pipe.vector=opt.vector(args,for_replay(args.vector,pipe.vector))
    hw,gain,q,sc=pipe.run(u,wt,ch,ends,rs)
    for k,value in (("hidden",hw),("q",opt.logical(args,q)),("s",sc)):
        assert torch.equal(data[k].view(torch.uint8),value.cpu().view(torch.uint8)),(k,layer)
    pack,_=pipe.serial.packed_scales(u,ch)
    rest=(data["bm"],data["clear"])
    bind((q,w,sc,ws,cnt,prob,idx,*rest))
    if local is not None:
        from moe_nz import replay_input
        w=replay_input("/stripes",w)
    def int_gate(mark):
        dst=torch.empty_like(hw)
        for f in range(0,128,16):
            enqueue(pipe.cube,CubeBandArguments(u.data_ptr(),wt.data_ptr(),pack.data_ptr(),
                    ends.data_ptr(),dst.data_ptr(),f,f+16),torch.npu.current_stream())
        return dst
    def int_act(mark,span=16):
        y,s=torch.empty_like(q),torch.empty_like(sc)
        for f in range(0,128,span):
            enqueue(pipe.vector,VectorBandArguments(hw.data_ptr(),rs.data_ptr(),y.data_ptr(),
                    s.data_ptr(),len(hw),gain,ends.data_ptr(),f,f+span),torch.npu.current_stream())
        return y,s
    def down(q,sc,cnt,idx,tp=False,hist=None):
        xs=(q,w,sc,ws,cnt,prob,idx,*rest)
        if local is not None:
            if strict and not tp:
                hist=opt.histogram(ids)
            return (overlap if tp else local).run(xs,hist=hist)
        res=ordered_down.run("scaled",*xs)
        if tp:
            dist.all_reduce(res)
        return res
    def full_int(mark):
        dispatched=direct(x,ids,prefix=prefix,with_hist=args.fold_tp)
        u,idx,cnt,rs,ends=dispatched[:5]
        hidden,gain,y,s=pipe.run(u,wt,ch,ends,rs)
        return down(y,s,cnt,idx,tp=True,hist=dispatched[5] if args.fold_tp else None)
    def full_half(mark):
        a,order,end=routed(tokens,ids)
        g=gmm(a,gu,end)
        out=gmm(swish(g),dw,end)
        res=local_reduce(out,order,pf)
        dist.all_reduce(res)
        return res
    assert torch.equal(int_gate(None).view(torch.int16),hw.view(torch.int16))
    i,j=int_act(None)
    assert torch.equal(i,q) and torch.equal(j,sc)
    assert torch.equal(down(q,sc,cnt,idx).cpu().view(torch.int16),data["partial"].view(torch.int16))
    assert torch.equal(full_int(None).cpu().view(torch.int16),data["output"].view(torch.int16))
    dist.all_reduce(ans)
    assert torch.equal(full_half(None).view(torch.int16),ans.view(torch.int16))
    methods={"gate":(lambda m:gmm(a,gu,end),int_gate),
             "swiglu":(lambda m:swish(h),int_act),
             "chain":(lambda m:swish(gmm(a,gu,end)),lambda m:pipe.run(u,wt,ch,ends,rs)),
             "down_merge":(lambda m:local_reduce(gmm(z,dw,end),order,pf),lambda m:down(q,sc,cnt,idx)),
             "routed_tp":(full_half,full_int)}
    if args.standalone_swiglu:
        one=lambda mark:int_act(mark,128)
        i,j=one(None)
        assert torch.equal(i,q) and torch.equal(j.view(torch.int32),sc.view(torch.int32))
        methods["single"]=(lambda mark:swish(h),one)
    funcs={k+"_"+precision:fn for k,fns in methods.items() for precision,fn in zip(("fp16","int8"),fns)}
    if args.operator_graph:
        from decode_bench import graphify
        def replay(f):
            before=f(None)
            graph=graphify(lambda:f(None),1)
            after=graph(None)
            for a,b in zip(before if isinstance(before,tuple) else (before,),
                           after if isinstance(after,tuple) else (after,),strict=True):
                if not torch.is_tensor(a):
                    assert a==b
                    continue
                assert a.shape==b.shape and a.dtype==b.dtype
                assert torch.equal(a.view(torch.uint8),b.view(torch.uint8))
            return graph
        funcs={key:replay(f) for key,f in funcs.items()}
    rows=measure(funcs,args.reps,args.inner)
    if args.trace:
        collect(funcs,layer)
    summary={key:round(median(r["ms"]/r["inner"] for r in rows if r["name"]==key),6) for key in funcs}
    print("VENDOR_MS",rank,layer,summary,flush=True)
    return dict(layer=layer,layout=args.vendor,graph=args.operator_graph,fp16_l2=accuracy,
                bitwise=True,samples=rows,summarized=summary,
                vector=args.vector,vector_digest=sha256(pipe.vector.binary).hexdigest(),
                stripes=overlap.summary() if overlap else None,
                local=local.summary() if local else None,
                dispatch_histogram_tp=bool(args.fold_tp),dispatch_histogram_local=False,**opt.report(args))
