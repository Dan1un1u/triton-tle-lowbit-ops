"""M68. Last dense projection before the router. Confirm all 65,536
expert selections, not only the L2 of the 128 logits.
"""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl
from bench_five import paired
from moe_next import binary_id
from ffn_isa import inspect
from moe_replay import l2


@triton.jit
def _expert_score(Input,W,Out,B:tl.constexpr,K:tl.constexpr):
    # Expose one entire 128-logit row without a split-K post-pass.
    rows=tl.program_id(0)*B+tl.arange(0,B)
    ids=tl.arange(0,128)
    h=tl.arange(0,K)
    x=Input+rows[:,None]*2048+h[None,:]
    w=W+ids[None,:]*2048+h[:,None]
    a=tl.zeros((B,128),tl.float32)
    for i in range(0,2048,K):
        a=tl.dot(tl.load(x+i),tl.load(w+i),a,out_dtype=tl.float32)
    tl.store(Out+rows[:,None]*128+ids[None,:],a.to(tl.bfloat16))


# 128 rows yield only 64 workgroups on 80 CUs. First isolate the number
# of workgroups, then the pipeline depth, then output residency per wave.
CASES={"base":(), "m128":(128,32,4), "m64":(64,32,4), "m32":(32,32,4),
       "m32k64":(32,64,4),"m32k128":(32,128,4),"m16k64":(16,64,2)}


def score(y,w,mode,proof=None):
    assert y.shape==(8192,2048) and w.shape==(128,2048)
    assert y.dtype==w.dtype==torch.bfloat16 and y.is_contiguous() and w.is_contiguous()
    if mode=="base": return torch.nn.functional.linear(y,w)
    x=y.new_empty((8192,128))
    b,k,n=CASES[mode]
    handle=_expert_score[(8192//b,)](y,w,x,b,k,num_warps=n,num_stages=2,enable_fp_fusion=False)
    if proof is not None: proof["router"]=handle
    return x


def select(logits,*,legacy=False):
    # Production traces contain vllm::rocm_aiter_topk_softmax followed by
    # aiter::topk_softmax. In a lab process the vLLM plug-in flags can differ.
    if legacy:
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import vllm_topk_softmax as kernel
    else:
        from aiter import topk_softmax as kernel
    w=logits.new_empty((8192,8),dtype=torch.float32)
    ids=logits.new_empty((8192,8),dtype=torch.int32)
    kernel(w,ids,torch.empty_like(ids),logits,True)
    return w,ids


def mismatch(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    dtype={2:torch.int16,4:torch.int32,1:torch.int8}[a.element_size()]
    return int((a.view(dtype)!=b.view(dtype)).sum())


def check_route(v,d):
    p,q=select(v)
    diff=dict(logits=mismatch(v,d["logits"]),weights=mismatch(p,d["weights"]),
              experts=mismatch(q,d["ids"]),l2=l2(v,d["logits"]))
    diff["exact"]=not any(diff[k] for k in ("logits","weights","experts"))
    return diff


def study(paths,r,args,load):
    r.update(diagnostic=True,meaning="BF16 production input. Gate across experts, before and including renormalized TopK.")
    for path in paths:
        d=load(path)
        x,w=d["gate_input"],d["router_w"]
        tests={}
        legacy_w,legacy_i=select(d["logits"],legacy=True)
        row=dict(site=d["call"],checks={"legacy_topk":{
            "weights":mismatch(legacy_w,d["weights"]),"experts":mismatch(legacy_i,d["ids"]),
            "weights_l2":l2(legacy_w,d["weights"]),
            "max_abs":float((legacy_w-d["weights"]).abs().max())}})
        r["selector"]="aiter.topk_softmax"
        for mode in CASES:
            k={}
            value=score(x,w,mode,k)
            if k:
                h=k["router"]
                digest=binary_id(h)
                assert r["binaries"].setdefault(mode,digest)==digest
                if digest["sha256"] not in r["isa"]: r["isa"][digest["sha256"]]=inspect(h)
            stats=row["checks"][mode]=check_route(value,d)
            print("router",d["call"],mode,stats,flush=True)
            assert torch.isfinite(value).all()
            if mode=="base": assert stats["exact"],"original GEMM or router did not reproduce the saved route"
            tests[mode]=value
        for chain in (False,True):
            def one(key):
                logits=score(x,w,key)
                return select(logits) if chain else logits
            tr,res=paired({k:lambda key=k:one(key) for k in CASES},rounds=r["rounds"],burst=args.burst)
            for k,z in res.items():
                if chain:
                    assert all(not mismatch(a,b) for a,b in zip(z,select(tests[k]),strict=True))
                else: assert not mismatch(z,tests[k])
            label="router_topk" if chain else "router"
            print("M68",d["call"],label,tr["median_us"],flush=True)
            row[label]=tr
        r["tests"].append(row)
        del d,tests,x,w
    r["verified"]=True
    Path("ffn-prefill-router.json").write_text(json.dumps(r,allow_nan=False)+"\n")
