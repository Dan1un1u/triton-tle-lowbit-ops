"""Measure only the BF16 Attention result -> INT8 O-projection input adapter.

Validate codes and scales after overwriting each result with a sentinel,
with real rows and alternating zero / tie / maximum-code rows.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import torch
import triton
import triton.language as tl
from triton.experimental import tle
from boundary import configure,prepare,capture
from block_times import replay
from backends.kunlun_p800.projection_quant import _prefill_vector_quant
from backends.kunlun_p800 import projection_quant_payloads as base
import row_cache_payload as payload


@triton.jit
def cache_activations(V,Q,S,Tile:tl.constexpr,Order:tl.constexpr):
    b=tl.program_id(0)
    size=tl.full((),Tile,tl.int32)
    rows=tl.full((),8192,tl.int32)
    if Order==0:
        tle.raw.call(base.encode_o_vector_inv,(V,Q,S,b,rows,size))
    elif Order==1:
        tle.raw.call(payload.row_local,(V,Q,S,b,rows,size))
    else:
        tle.raw.call(payload.row_interleaved,(V,Q,S,b,rows,size))


def probe(ctx):
    graphs,check,held,_,_,meta=prepare(ctx,0)
    task=graphs["custom"]
    task.with_host()
    check()
    value=held[-1].view(8192,4096).clone()
    assert value.is_contiguous() and value.dtype==torch.bfloat16
    assert torch.isfinite(value).all()
    q=torch.empty_like(value,dtype=torch.int8)
    s=torch.empty((8192,),dtype=torch.float32,device=value.device)
    baseline=_prefill_vector_quant()
    def ref():
        baseline[(128,)](value,q,s,enable_fp_fusion=False)
    def expected():
        ref()
        return q.clone(),s.clone()
    def compare(graph,ref):
        q.fill_(-128)
        s.fill_(float("nan"))
        graph.replay()
        assert torch.equal(q,ref[0])
        assert torch.equal(s.view(torch.int32),ref[1].view(torch.int32))
    tables={"stock":capture(ref)}
    real=expected()
    for k,ch in enumerate(("ref","cached","interleave")):
        for tile in (32,64,128,256):
            name=ch+"_"+str(tile)
            print("ROW_CAPTURE",ctx,name,flush=True)
            tables[name]=capture(lambda:cache_activations[(8192//tile,)](value,q,s,tile,k,enable_fp_fusion=False))
            compare(tables[name],real)
    timing=replay(tables)
    for t in tables.values():
        compare(t,real)
    print("ROW_GRAPH",ctx,{k:round(x["ms"]*1e3,1) for k,x in timing.items()},flush=True)
    ref_row=torch.tensor([0.,127.,-127.,.5,-.5,1.5,-1.5,2.5,-2.5,126.5,-126.5,64.5,-63.5,62.5,-62.5,0.],
                         dtype=torch.bfloat16)
    cpu=ref_row.repeat(8192,256)
    cpu[::2].zero_()
    value.copy_(cpu)
    exact=expected()
    assert torch.equal(exact[0].cpu(),cpu.float().round().to(torch.int8))
    assert torch.equal(exact[1].cpu(),torch.ones(8192,dtype=torch.float32))
    for t in tables.values():
        compare(t,exact)
    task.with_host()
    check()
    return dict(elements=q.numel(),scales=s.numel(),exact=True,repairs=meta["repairs"],timing=timing)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args()
    assert __debug__ and not opt.out.exists()
    worker=configure()
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             sources={p.stem:sha256(p.read_bytes()).hexdigest() for p in Path(".").glob("row_*.xpu")},
             cached_elements=2048,data={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for ctx in (8192,32768):
            doc["data"][ctx]=probe(ctx)
    opt.out.write_text(json.dumps(doc,allow_nan=False)+"\n")
