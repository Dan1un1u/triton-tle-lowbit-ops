"""Real captured residual pairs. Keep prefill and sampled CPU arithmetic separate."""
from pathlib import Path
from statistics import median
import torch
import moe_norm


def compare(x,y):
    x=x.detach().cpu().reshape(-1)
    y=y.detach().cpu().reshape(-1)
    assert x.shape==y.shape and x.dtype==y.dtype and torch.isfinite(x).all()
    view=torch.int16 if y.dtype==torch.bfloat16 else torch.int32
    n=int(torch.count_nonzero(x.view(view)!=y.view(view)))
    error=float((x.float()-y.float()).norm()/y.float().norm().clamp_min(1.e-20))
    return dict(elements=len(x),different=n,l2=error)


def check(out,reference):
    return {k:compare(x,y) for k,x,y in zip(("output","rstd","acc"),out,reference,strict=True)}


def run(rank,layer,args,measure,collect):
    import vllm_ascend.utils as u
    u.bootstrap_custom_op_env(include_vendor_lib=True)
    assert u.enable_custom_op()
    dev=f"npu:{rank}"
    row=torch.load(Path("/norm")/f"rank{rank}/layer{layer}.pt",map_location="cpu",
                   weights_only=True,mmap=True)
    x,r,w=(row[k].to(dev) for k in ("source","residual","gamma"))
    eps=row["eps"]
    original=torch.ops._C_ascend.npu_add_rms_norm_bias.default
    ref=tuple(row[k] for k in ("output","rstd","acc"))
    a=(row["source"][::31].float()+row["residual"][::31].float())
    rms=1.0/torch.sqrt((a*a).mean(dim=-1,keepdim=True)+eps)
    proj=((a*rms).bfloat16().float()*row["gamma"].float()).bfloat16()
    cpu=check((proj,rms,a.bfloat16()),[t[::31] for t in ref])
    print("NORM_TORCH",rank,layer,cpu,flush=True)
    probes={"base":lambda:original(x,r,w,None,eps)}
    # Emulate four contiguous HCCL receive buffers in one allocation. The
    # real column path produces this layout directly, with no reorder kernel.
    panels=x.view(32768,4,512).transpose(0,1).contiguous().view_as(x) if "packed" in args.norm else None
    for name in args.norm:
        probes[name]=lambda n=name:moe_norm.run(n,panels if n=="packed" else x,r,w,eps)
    full={}
    for name,fn in probes.items():
        sample=fn()
        full[name]=check(sample,ref)
        print("NORM_L2",rank,layer,name,full[name],flush=True)
        if name=="base":
            assert all(v["different"]==0 for v in full[name].values())
    funcs={k:(lambda mark,op=f:op()) for k,f in probes.items()}
    if args.operator_graph:
        from decode_bench import graphify
        funcs={k:graphify(f,1) for k,f in probes.items()}
    rows=measure(funcs,args.reps,args.inner)
    if args.trace:
        collect(funcs,layer)
    totals={k:round(median(r["ms"]/r["inner"] for r in rows if r["name"]==k),5)
            for k in probes}
    print("NORM_MS",rank,layer,totals,flush=True)
    for name,f in funcs.items():
        assert check(f(None),ref)==full[name]
    return dict(layer=layer,graph=args.operator_graph,eps=eps,cpu=cpu,full=full,samples=rows,
                summarized=totals)
