"""One-board, two-rank decode microbenchmarks in real ACL graphs."""
from __future__ import annotations
from pathlib import Path
from statistics import median
import torch
import torch_npu
from moe_bins import invoke


def graphify(fn, steps):
    assert steps>0
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(steps):
            output=fn()
    torch.npu.synchronize()
    def run(marker):
        graph.replay()
        return output
    run(None)
    torch.npu.synchronize()
    return run


def measure_graph(methods, args, measure, collect, layer, check, rank, steps):
    funcs={}
    for name,fn in methods.items():
        check(name,fn())
        graph=graphify(fn,steps)
        check(name,graph(None))
        funcs[name]=graph
    rows=measure(funcs,args.reps,args.inner)
    if args.trace:
        collect(funcs,layer)
    for name,fn in funcs.items():
        check(name,fn(None))
    for r in rows:
        r["inner"]*=steps
    us={key:round(median(r["ms"]*1000/r["inner"] for r in rows if r["name"]==key),4) for key in funcs}
    print("GRAPH_US",rank,layer,us,flush=True)
    return dict(layer=layer,steps=steps,samples=rows,summarized=us,unit="us",graph=True)


def dot(method, x, w):
    if method=="base":
        return torch.nn.functional.linear(x,w)
    assert method in ("nd","pack","k1024","k512","k256","k128","v2048","v1024","v512","v256","vsnake","vweave") and x.is_contiguous() and w.is_contiguous()
    assert x.dtype==w.dtype==torch.bfloat16 and x.shape==(1,2048) and w.numel()==128*2048
    y=torch.empty((1,128),device=x.device,dtype=x.dtype)
    invoke("moe_dot","moe_dot_"+method,8,x,w,y)
    return y


def dot_bench(data,layer,args,rank,measure,collect):
    from router_bench import weight
    device=f"npu:{rank}"
    w=weight(layer,device)
    pack=w.view(8,16,128,16).transpose(1,2).contiguous()
    # Same set of real rows, no model weights in the result file.
    if args.dot_samples:
        n=args.dot_samples
        assert 1<=n<=len(data["raw"])
        batch=data["raw"][::len(data["raw"])//n][:n]
    else:
        batch=data["raw"][::29][:1024] if args.dot_orders else data["raw"][::127][:256]
    batch=batch.contiguous().to(device)
    expect=torch.cat([dot("base",x,w) for x in batch.split(1)]).cpu()
    methods={}
    diff={}
    truth=(batch.cpu().double()@w.cpu().double().T).float().bfloat16()
    from router_bench import original
    import vllm_ascend.utils as u
    u.bootstrap_custom_op_env(include_vendor_lib=True)
    assert u.enable_custom_op()
    p0,i0=original(expect.to(device))
    for key in ["base",*args.router_dot]:
        mat=w if key in ("base","nd") or key.startswith("v") else pack
        value=torch.cat([dot(key,x,mat) for x in batch.split(1)]).cpu()
        assert torch.isfinite(value).all()
        delta=dict(n=int((value.view(torch.int16)!=expect.view(torch.int16)).sum()),
                   l2=float((value.float()-expect.float()).norm()/expect.float().norm()),
                   rows=len(expect))
        delta["different_from_fp64_then_fp32"]=int((value!=truth).sum())
        delta["max_abs"]=float((value.float()-expect.float()).abs().max())
        pn,in_=original(value.to(device))
        delta.update(topk_id=int((in_!=i0).sum().item()),
                     topk_prob=int((pn.view(torch.int16)!=p0.view(torch.int16)).sum().item()))
        diff[key]=delta
        print("DOT_REPLAY",rank,layer,key,delta,flush=True)
        methods["dot:"+key]=lambda k=key,m=mat:dot(k,batch[:1],m)
    def verify(name,out):
        assert torch.equal(out.cpu(),methods[name]().cpu())
    result=dict(**measure_graph(methods,args,measure,collect,layer,verify,rank,args.graph_steps),
                differences=diff)
    if args.probe_order:
        import dot_order
        probe=dot_order.diagnose(dot,device)
        print("ORDER_PROBE",rank,layer,probe,flush=True)
        result["probe"]=probe
    if args.dot_orders:
        import dot_order
        info=dot_order.survey("v2048",batch,w,expect,dot)
        print("DOT_ORDER",rank,layer,info["rotation"],flush=True)
        result["permutations"]=info
    return result


def real(layer,rank,device):
    rows=torch.load(Path("/decode")/f"rank{rank}.pt",map_location="cpu",weights_only=True)
    assert len(rows)==48
    return {k:v.to(device) for k,v in rows[layer].items()}


def replay(data,layer,args,rank,measure,collect):
    from router_bench import weight,original
    from decode_single_route import split_route_indexed
    from gate_native_cube_runner import NativeCube
    from native_down_launcher import NativeDown
    from decode_gate_up import epilogue
    from decode_down import tail
    import vllm_ascend.utils as u
    u.bootstrap_custom_op_env(include_vendor_lib=True)
    assert u.enable_custom_op()
    device=f"npu:{rank}"
    torch.npu.config.allow_internal_format=True
    r=real(layer,rank,device)
    w=weight(layer,device)
    gw=torch_npu.npu_format_cast(data["gate_w"].to(device),29)
    gs=data["gate_ws"].to(device)
    # The prefill Down layout [E,8,3,256,128] differs from the decode NZ weights.
    wmat=data["down_packed"].permute(0,2,4,1,3).reshape(128,384,2048).to(device)
    dw=torch_npu.npu_format_cast(wmat,29)
    ds=data["down_ws"].to(device)
    gate=NativeCube("/native-gate")
    down=NativeDown("/native-down/down_native_cube.o")
    def baseline_down():
        return down.raw(512,r["down_input"],dw,r["experts"])
    def tail_fn():
        return tail(r["down_raw"],r["prefix"],r["order"],r["down_scale"],ds,r["weights"],
                    raw=True,expert_ids=r["ids"],tile=256)
    def route_fn():
        (x,order,group,s),experts=split_route_indexed(r["input"],r["ids"])
        return x,order,group,s,experts

    expected={"dot":("logits",),"topk":("prob","ids"),"route":("x","order","prefix","rs","experts"),
              "gate":("gate_raw",),"act":("gate_code","gate_scale"),"down":("down_raw",),
              "merge":("local",)}
    methods={"dot:base":lambda:dot("base",r["input"],w),
             "topk:base":lambda:original(r["logits"]),
             "route:base":route_fn,
             "gate:base":lambda:gate("pipe",r["x"],gw,r["experts"]),
             "act:base":lambda:epilogue(r["gate_raw"],r["prefix"],r["rs"],gs),
             "down:base":baseline_down,"merge:base":tail_fn}
    if args.decode_mlp[0]!="base":
        import moe_decode
        moe_decode.extend(methods,expected,r,w,gw,gs,dw,ds,args.decode_mlp)
    def verify(name,out,refs=r):
        keys=expected[name.partition(":")[0]]
        vals=out if isinstance(out,tuple) else (out,)
        for key,val in zip(keys,vals,strict=True):
            truth=refs[key]
            assert truth.dtype==val.dtype and val.numel()==truth.numel(), (name,key,val.shape,truth.shape)
            a=val.reshape(-1).cpu().view(torch.uint8)
            b=truth.reshape(-1).cpu().view(torch.uint8)
            if not torch.equal(a,b):
                x,y=val.reshape(-1).cpu(),truth.reshape(-1).cpu()
                mark=(x!=y).nonzero().flatten()[:5]
                suffix="" if not len(mark) else f" difference {float((x[mark].double()-y[mark].double()).abs().max()):.4g}"
                raise ValueError(f"{name} differs in {int((a!=b).sum())} bytes for {key}"+suffix)
    checked={}
    if layer==args.layers[0] and any(k.startswith("pick:") for k in methods):
        rows=torch.load(Path("/decode")/f"rank{rank}.pt",map_location="cpu",weights_only=True)
        for name in methods:
            if not name.startswith("pick:"):
                continue
            for i,row in enumerate(rows):
                try:
                    verify(name,moe_decode.pick(name[5:],row["input"].to(device),
                                               row["logits"].to(device)),row)
                except ValueError as exc:
                    raise ValueError(f"decoded layer {i}: {exc}") from exc
            checked[name]=len(rows)
    out=measure_graph(methods,args,measure,collect,layer,verify,rank,args.graph_steps)
    return dict(**out, bitwise=True, from_step=127, checked=checked)
