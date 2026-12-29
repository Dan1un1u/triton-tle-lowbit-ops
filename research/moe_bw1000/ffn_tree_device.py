"""M147. Attribute the numerical differences after a bijective output swizzle.

The same two application kernels first read 8 one-hot rows and then answer
168 cancellation questions. Verify the inferred tree independently on all
16,777,216 real output values. Only use the saved operator for diagnostics.
"""
import json
import collections
from pathlib import Path

import torch

from ffn_isa import inspect
from ffn_output_stripe import logical
from ffn_place import _order_read, finish
from ffn_prefill_router import mismatch
from ffn_tree import infer, values, triples, evaluate
from moe_next import binary_id

CASES={"xor_column":-1, "raw_xor":-5, "hint_xor":-6}


def recover(output):
    assert output.shape==(8192,2048) and output.dtype==torch.bfloat16
    n=len(triples())
    q=output[:n]
    assert torch.all((q==0)|(q==1))
    signatures=collections.defaultdict(list)
    for i,row in enumerate(q.T.to(torch.uint8).cpu().tolist()):
        signatures[bytes(row)].append(i)
    assert len(signatures)<=64,"unexpected column-dependent tree count"
    return [(infer(signature),ids) for signature,ids in signatures.items()]


def probe(d,report):
    assert d["factor"]==1
    # The panel permutation is its own inverse. Do not call either writer.
    packed=logical(d["down"],-1)
    norm="next_gamma" in d
    residual=d.get("skip")
    gamma=d.get("next_gamma")
    y=torch.empty_like(d["out"])
    assert y.shape==(8192,2048) and y.dtype==torch.bfloat16
    c=torch.empty_like(y,dtype=torch.int8) if norm else None
    s=y.new_empty((8192,),dtype=torch.float32) if norm else None
    def run(key,a=packed,p=d["weights"],inv=d["inverse"],skip=residual,check=False):
        h=_order_read[(8192 if norm else 65536,)](a,p,inv,skip,gamma,
            y,c,s,d["factor"],CASES[key],2048,0,norm,num_warps=4 if norm else 1,
            num_stages=1,enable_fp_fusion=False)
        if check:
            ref=binary_id(h)
            label=key+("_next" if norm else "_mix")
            assert report["binaries"].setdefault(label,ref)==ref
            if label not in report["instructions"]: report["instructions"][label]=inspect(h)
        return (y,c,s) if norm else (y,)

    base=finish(d["down"],"tier61",d,norm)
    assert torch.equal(logical(packed,-1),d["down"])
    ref=d["down"].index_select(0,d["inverse"].flatten().long()).view(8192,8,2048)
    one=torch.zeros_like(d["weights"])
    zero=torch.zeros_like(residual) if norm else None
    iv=torch.arange(65536,device=packed.device,dtype=d["inverse"].dtype).reshape_as(d["inverse"])
    signals=torch.zeros_like(packed)
    triple=triples()
    inputs=signals.new_tensor([values(*p) for p in triple])
    signals[:8*len(triple)].copy_(inputs.reshape(-1,1).expand(-1,2048))
    full=torch.ones_like(d["weights"])
    result={}
    for key in CASES:
        # Match every real source value, independently of associativity.
        for r in range(8):
            one.zero_()
            one.view(8192,8)[:,r].fill_(1)
            val=run(key,p=one,skip=zero,check=True)[0]
            assert torch.equal(val,ref[:,r,:]),(key,r)
        codes=run(key,signals,full,iv,zero,True)[0]
        groups=recover(codes)
        actual=run(key,check=True)
        diff=[int(mismatch(a,b)) for a,b in zip(actual,base,strict=True)]
        # Force evaluation of each FP32 product before the first addition.
        leaves=(ref.float()*d["weights"].float().reshape(8192,8,1)).unbind(1)
        total=torch.empty_like(y,dtype=torch.float32)
        for tree,ids in groups:
            col=torch.tensor(ids,dtype=torch.int64,device=y.device)
            z=evaluate(tree,leaves,torch.add)
            total.index_copy_(1,col,z.index_select(1,col))
        out=total.bfloat16()
        if norm: out=(out.float()+residual.float()).bfloat16()
        result[key]=dict(groups=[dict(tree=t,columns=len(ix)) for t,ix in groups],
            outputs_vs_production=diff,slot_values_checked=ref.numel(),
            inferred_vs_kernel=int(mismatch(out,actual[0])),predicted_numel=out.numel())
        print("tree",d["call"],key,result[key],flush=True)
        del actual,leaves,total,out,z
    return dict(site=d["call"],keys=result)


def study(paths,report,args,load):
    report.update(diagnostic=True,scope="reduction order and vector loads only",
                  instructions={},triples=len(triples()))
    for path in paths:
        report["tests"].append(probe(load(path),report))
        Path("ffn-tree.json").write_text(json.dumps(report,allow_nan=False)+"\n")
    report.update(verified=True)
    Path("ffn-tree.json").write_text(json.dumps(report,allow_nan=False)+"\n")
