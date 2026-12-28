"""C273. Can the 8-way expert merge also produce the next INT8 QKV input?

Read the frozen per-expert outputs and the exact routing. The initial screening
uses a stress residual, never a claim of real residual coverage. The unfused
production mixer and 4-wave normalization remain the reference for equality.
"""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl

from portable.rmsnorm import _rmsnorm
from moe_next import binary_id, mix_kernel, chain, routing
from bench_five import paired
from moe_replay import compiled_instructions, l2
import gate_panel


@triton.jit
def _parity_sum(values, W:tl.constexpr):
    # The production 256-column kernel splits even and odd experts across
    # half waves. A dense block owns all eight rows, so express that split
    # in registers before reducing the halves. Keep the order within each.
    group=tl.reshape(values,(4,2,W))
    sides=tl.sum(group,axis=0)
    return tl.sum(sides,axis=0)


@triton.jit
def _merged_norm(Down, Prob, Order, Residual, Gamma, Skip, Codes, Scales,
                 Factor:tl.constexpr, Parts:tl.constexpr, Panel:tl.constexpr=False):
    token=tl.program_id(0)
    route=8*token+tl.arange(0,8)
    row=tl.load(Order+route)
    prob=tl.load(Prob+route).to(tl.float32)
    if Parts==1 or Parts==6:
        cols=tl.arange(0,2048)
        x=tl.load(Down+row[:,None]*2048+cols[None,:]).to(tl.float32)
        if Parts==6:
            mix=_parity_sum(x*prob[:,None],2048)
        else:
            mix=tl.sum(x*prob[:,None],axis=0)
    elif Parts==3 or Parts==5:
        pairs=tl.arange(0,1024)
        ix=row[:,None]*1024+pairs[None,:]
        words=tl.load(Down.to(tl.pointer_type(tl.uint32))+ix)
        lo=(words<<16).to(tl.float32,bitcast=True)
        hi=(words&0xffff0000).to(tl.float32,bitcast=True)
        if Parts==5:
            left=_parity_sum(lo*prob[:,None],1024)
            right=_parity_sum(hi*prob[:,None],1024)
        else:
            left=tl.sum(lo*prob[:,None],axis=0)
            right=tl.sum(hi*prob[:,None],axis=0)
        mix=tl.reshape(tl.join(left,right),(2048,))
    elif Parts==4:
        # Two 1024-wide row views, but assign adjacent columns to a
        # single program so that the join requires no data transpose.
        pairs=tl.arange(0,1024)
        ix=row[:,None]*2048+2*pairs[None,:]
        left=tl.sum(tl.load(Down+ix).to(tl.float32)*prob[:,None],axis=0)
        right=tl.sum(tl.load(Down+ix+1).to(tl.float32)*prob[:,None],axis=0)
        mix=tl.reshape(tl.join(left,right),(2048,))
    else:
        # Same addresses and arithmetic. Trade peak liveness for fewer
        # concurrent loads. The output is restored to [0..2047] order.
        first=tl.arange(0,1024)
        x0=tl.load(Down+row[:,None]*2048+first[None,:]).to(tl.float32)
        left=tl.sum(x0*prob[:,None],axis=0)
        x1=tl.load(Down+row[:,None]*2048+1024+first[None,:]).to(tl.float32)
        right=tl.sum(x1*prob[:,None],axis=0)
        mix=tl.reshape(tl.trans(tl.join(left,right)),(2048,))
    col=tl.arange(0,2048)
    off=token*2048+col
    y=(mix*Factor).to(tl.bfloat16).to(tl.float32)
    total=y+tl.load(Residual+off).to(tl.float32)
    tl.store(Skip+off,total.to(tl.bfloat16))
    inv=tl.rsqrt(tl.sum(total*total,axis=0)*(1./2048.)+1.e-6)
    unit=(total*inv).to(tl.bfloat16).to(tl.float32)
    value=(unit*tl.load(Gamma+col).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    peak=tl.max(tl.abs(value),axis=0)
    ratio=value*(127./tl.where(peak>0.,peak,1.))
    bounded=tl.maximum(-127.,tl.minimum(127.,ratio))
    code=((bounded+12582912.).to(tl.int32,bitcast=True)-0x4B400000).to(tl.int8)
    if Panel:
        # Packed K panel expected by closed_forward, shape [32,32,256,64].
        lo,hi=tl.split(tl.reshape(code.to(tl.uint8,bitcast=True),(1024,2)))
        packed=lo.to(tl.uint16)|(hi.to(tl.uint16)<<8)
        word=tl.arange(0,1024)
        plane=(token//256)*32+word//32
        dest=(plane*256+token%256)*32+word%32
        tl.store(Codes.to(tl.pointer_type(tl.uint16))+dest,packed,cache_modifier=".cs")
    else:
        tl.store(Codes+off,code)
    tl.store(Scales+token,peak*(1./127.))


def end(down,prob,inverse,factor,res,gamma,name,compiled=None):
    def save(label,h):
        if compiled is not None:
            compiled[label]=dict(**binary_id(h),**compiled_instructions(h))
    skip=torch.empty_like(res)
    codes=torch.empty_like(res,dtype=torch.int8)
    scale=torch.empty(8192,device=res.device,dtype=torch.float32)
    if name in ("split","lean"):
        out=torch.empty_like(res)
        save("mix",mix_kernel(down,prob,inverse,out,factor,256))
        y=torch.empty_like(res) if name=="split" else None
        save(name,_rmsnorm[(8192,)](out,res,gamma,codes,scale,skip,y,2048,1.e-6,
                    True,True,y is not None,False,num_warps=4,enable_fp_fusion=False))
    else:
        parts={"half4":2,"word4":3,"even4":4,"parity":5,"rowparity":6,"full4":1,"full8":1}[name]
        waves=8 if name=="full8" else 4
        save(name,_merged_norm[(8192,)](down,prob,inverse,res,gamma,skip,codes,scale,
                    factor,parts,num_warps=waves,num_stages=1,enable_fp_fusion=False))
    return skip,codes,scale


def torch_contract(d,r,g):
    mix=d["down"][d["inverse"].long()].float().reshape(8192,8,2048)
    merged=(mix*d["weights"].reshape(8192,8,1).float()).sum(1)
    t=(merged*d["factor"]).bfloat16().float()+r.float()
    norm=(t*torch.rsqrt(t.square().mean(1,keepdim=True)+1.e-6)).bfloat16()
    x=(norm.float()*g.float()).bfloat16().float()
    peak=x.abs().amax(1)
    step=peak*(1./127.)
    q=x*(127./torch.where(peak>0,peak,1.))[:,None]
    c=q.round().clamp(-127,127).to(torch.int8)
    return t.bfloat16(),c,step


def test(path):
    raw=torch.load(path,map_location="cpu",weights_only=True)
    d={k:t.cuda() if isinstance(t,torch.Tensor) else t for k,t in raw.items()}
    del raw
    assert torch.equal(d["inverse"][d["order"]],torch.arange(65536,dtype=torch.int32,device="cuda"))
    res=torch.randn(8192,2048,dtype=torch.bfloat16,device="cuda")*(.1,1.,3.,10.)[(d["call"]//48)]
    gamma=(1.+torch.randn(2048,device="cuda")*.2).bfloat16()
    names=("split","lean","full4","full8","half4","word4","parity","rowparity")
    ref=torch_contract(d,res,gamma)
    w=gate_panel.weight(d["w"],gate_panel.LAYOUTS["pack4_kn"])
    compiled={}
    def execute(name,full=False,meta=None):
        down,inverse=d["down"],d["inverse"]
        if full:
            inverse=torch.empty_like(inverse)
            routing._invert_routes[(128,)](d["order"],inverse,65536,512,num_warps=4)
            mid,scale,down=chain(d["x"],w,d["xs"],d["ws"],d["counts"],d["order"],
                   d["dw"],d["dws"],d["weights"],d["factor"],"pack4_kn_mix",mix=False)
        return end(down,d["weights"],inverse,d["factor"],res,gamma,name,meta)
    for name in names:
        execute(name,meta=compiled)
    result=dict(layer=d["call"]%48,site=d["call"],compiled=compiled,
                diagnostic_residual=True,values=8192*2048)
    for full in (False,True):
        funcs={k:(lambda k=k:execute(k,full)) for k in names}
        tm,outputs=paired(funcs,rounds=23,burst=2 if full else 5)
        check={}
        for name,row in outputs.items():
            error=[l2(u,v) for u,v in zip(row,ref,strict=True)]
            error.append(l2(row[1].float()*row[2][:,None],ref[1].float()*ref[2][:,None]))
            mismatch=[int((u!=v).sum()) for u,v in zip(row,outputs["split"],strict=True)]
            check[name]=dict(l2=error,changed=mismatch)
        print(d["call"],full,{k:round(v,3) for k,v in tm["median_us"].items()},
              {k:v["changed"] for k,v in check.items()},flush=True)
        result["full" if full else "end"]=dict(timing=tm,checks=check)
        del outputs
    return result


@torch.no_grad()
def main():
    torch.manual_seed(273)
    torch.set_num_threads(3)
    paths=sorted(Path("/cases").glob("block*-layer*.pt"))
    assert len(paths)==4 and torch.cuda.device_count()==1
    assert json.loads(Path("/cases/index.json").read_bytes())["graph_replays"]==127
    study=dict(complete=False,tests=[])
    for path in paths:
        study["tests"].append(test(path))
        study["complete"]=len(study["tests"])==4
        Path("mix-norm.json").write_text(json.dumps(study,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
