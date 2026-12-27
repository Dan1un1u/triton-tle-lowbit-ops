"""Measure exact post-RoPE query packing and scattered normalization on P800.

Use real stage inputs and recheck the original paging-through-output
boundary. Do not infer complete Attention savings from a sum.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
from hashlib import sha256
import torch
import triton
import triton.language as tl
from triton.experimental import tle
from block_times import replay
from boundary import prepare,configure,capture
from prefix_cost import cells
import edge_payload as kernels
import q_pack_vector as pack
import normalize_direct_write as norm


@triton.jit
def encode(X,Q,S,Tile:tl.constexpr,Panel:tl.constexpr):
    tile=tl.full((),Tile,tl.int32)
    if Panel==8:
        tle.raw.call(kernels.stream_q8,(X,Q,S,tl.program_id(0),tile))
    else:
        tle.raw.call(kernels.stream_q4,(X,Q,S,tl.program_id(0),tile))


@triton.jit
def normalize(X,M,Y,F,Rows:tl.constexpr,Tile:tl.constexpr,Panel:tl.constexpr):
    tile=tl.full((),Tile,tl.int32)
    rows=tl.full((),Rows,tl.int32)
    flag=tl.full((),0,tl.int32)
    if Panel==8:
        tle.raw.call(kernels.stream_o8,(X,M,Y,F,tl.program_id(0),tile,rows,flag))
    else:
        tle.raw.call(kernels.stream_o4,(X,M,Y,F,tl.program_id(0),tile,rows,flag))


def probe(ctx):
    q=torch.load(f"/pages/c{ctx}-l0.pt",map_location="cpu",weights_only=True)["q"].cuda().contiguous()
    graphs,check,held,_,_,meta=prepare(ctx,0)
    task=graphs["custom"]
    assert not meta["repairs"],meta
    task.with_host()
    check()
    ready,_,_,_,post=task.known["launch"].stages
    env=cells(post)
    assert env["native_normalize"]
    f=cells(ready)["make"].forward
    x,m=env["aug"],env["dummy"]
    assert x.is_contiguous() and x.dtype==m.dtype==torch.float32 and f.dtype==torch.int64
    rows=8192*32
    assert x.numel()==rows*128 and m.numel()>=rows and f.numel()==rows
    code=torch.empty_like(q,dtype=torch.int8)
    scales=torch.empty(q.shape[:2],dtype=torch.float32,device=q.device)
    dest=torch.empty_like(held[-1])
    def ref_q(group=512):
        pack.quantize_vector[(rows//group,)](q,code,scales,group,enable_fp_fusion=False)
    def ref_o(group=2048):
        norm.normalize_scatter[(rows//group,)](x,m,dest.view(torch.int32),f,rows,group,enable_fp_fusion=False)
    ref_q()
    ref_o()
    ref=code.clone(),scales.clone(),dest.clone()
    assert torch.equal(held[-1],dest)
    assert torch.equal(task.known["keep"][0].transpose(0,1).contiguous(),code)
    def check_one(k,g,name):
        if k=="q":
            code.fill_(-128)
            scales.fill_(float("nan"))
        else:
            dest.fill_(float("nan"))
        g.replay()
        if k=="q":
            assert torch.equal(code,ref[0]) and torch.equal(scales,ref[1])
        else:
            assert torch.equal(dest.view(torch.int32),ref[2].view(torch.int32)),(ctx,name,int(torch.isnan(dest).sum()),int((dest!=ref[2]).sum()))
    times={}
    for k in ("q","o"):
        plans={}
        for panel in ((0,4,8) if k=='q' else (0,4)):
            for tile in (256,512,1024,2048,4096):
                if k=="q":
                    fn=(lambda:ref_q(tile)) if not panel else (
                        lambda:encode[(rows//tile,)](q,code,scales,tile,panel,enable_fp_fusion=False))
                else:
                    fn=(lambda:ref_o(tile)) if not panel else (
                        lambda:normalize[(rows//tile,)](x,m,dest.view(torch.int32),f,rows,tile,panel,enable_fp_fusion=False))
                print('PX_EDGE_CAPTURE',ctx,k,panel,tile,flush=True)
                g=capture(fn)
                check_one(k,g,f"{k}_{panel}_{tile}")
                plans[f"{k}_{panel}_{tile}"]=g
        times[k]=replay(plans)
        for key,g in plans.items():
            check_one(k,g,key)
        print("PX_EDGE",ctx,k,{a:round(1000*v["ms"],1) for a,v in times[k].items()},flush=True)
    task.with_host()
    check()
    return dict(exact=True,at_least=2,elements=rows*128,rows=rows,results=times)


if __name__=="__main__":
    opt=ArgumentParser()
    opt.add_argument("--out",type=Path,required=True)
    args=opt.parse_args()
    assert __debug__ and not args.out.exists()
    worker=configure()
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             source={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(".").glob("stream_?*.xpu")},
             data={},done=False)
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (8192,16384):
            doc["data"][n]=probe(n)
            args.out.write_text(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n")
    doc["done"]=True
    args.out.write_text(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n")
