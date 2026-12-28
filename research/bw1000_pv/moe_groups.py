"""C287. Share a scale within one Gate/Up producer tile, restore each Down slice.

The 64/128-column contracts are diagnostic, never substituted for row quantization
in a model. Keep identical weights, route order, BF16 round points and mixture.
"""
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

import gate_panel
from bench_five import paired
from moe_next import binary_id, combine, expert, routing
from moe_replay import compiled_instructions, gate_weight_column_order, integer_mm, l2
from backends.hygon_bw1000.prefill_moe import _tile_experts, expert_row_tiles
from portable.swiglu import _swiglu_round_codes


@triton.jit
def _row_index(Ends, TileEnds, Order, e, tile):
    start = tl.load(Ends + e - 1, e > 0, 0)
    stop = tl.load(Ends + e)
    first = tl.load(TileEnds + e - 1, e > 0, 0)
    row = start + (tile-first)*128 + tl.arange(0,128)
    if Order is None:
        safe = tl.where(row < stop, row, start)
    else:
        safe = tl.load(Order + row, row < stop, 0).to(tl.int32)//8
    return row, safe, stop


@triton.jit
def _grouped_gate(X, W, XS, WS, Ends, TileEnds, Owner, Order, Y, S, G:tl.constexpr):
    # pack4_kn. The two halves of a projected panel are 128 columns apart.
    tile, col = tl.program_id(0)//(768//G), tl.program_id(0)%(768//G)
    e = tl.load(Owner + tile)
    if e < 128:
        row, src, stop = _row_index(Ends, TileEnds, Order, e, tile)
        j = tl.arange(0,2*G)
        start = col * G
        c = (start//128)*256 + start%128 + (j//G)*128 + j%G
        lane = tl.arange(0,64)
        px = X + src[:,None]*2048 + lane[None,:]
        pos = (c//16)*(16*2048) + (c%16)*64
        pw = W + e*(1536*2048) + pos[None,:] + lane[:,None]
        acc = tl.zeros((128,2*G),tl.int32)
        for k in range(0,2048,64):
            x = tl.load(px+k)
            w = tl.load(pw+k*16)
            acc = tl.dot(x,w,acc,out_dtype=tl.int32)
        sx, sw = tl.load(XS+src), tl.load(WS+e*1536+c)
        z = (acc.to(tl.float32)*sx[:,None]*sw[None,:]).to(tl.bfloat16).to(tl.float32)
        gate, up = tl.split(tl.trans(tl.reshape(z,(128,2,G)),(0,2,1)))
        bf = (gate*up*(1./(1.+tl.exp(-gate)))).to(tl.bfloat16)
        v = bf.to(tl.float32)
        s = tl.max(tl.abs(v),1)*(1./127.)
        safe = tl.where(s>0.,s,1.)
        inv = 1./safe
        a = v*inv[:,None]
        code = _swiglu_round_codes(tl.fma(tl.fma(-a,safe[:,None],v),inv[:,None],a))
        idx = row[:,None]*768 + start + tl.arange(0,G)[None,:]
        tl.store(Y+idx,code,row[:,None]<stop)
        tl.store(S + col*65536 + row,s,row<stop)


@triton.jit
def _step_down(X, W, S, WS, Ends, TileEnds, Owner, Y, G:tl.constexpr):
    tile, col = tl.program_id(0)//16, tl.program_id(0)%16
    e = tl.load(Owner + tile)
    if e < 128:
        row, safe, stop = _row_index(Ends, TileEnds, None, e, tile)
        out = col*128 + tl.arange(0,128)
        lane = tl.arange(0,G)
        px = X + safe[:,None]*768 + lane[None,:]
        pw = W + (e*2048+out[:,None])*768 + lane[None,:]
        total = tl.zeros((128,128),tl.float32)
        for part in range(0,768//G):
            x = tl.load(px+part*G)
            w = tl.load(pw+part*G)
            scale = tl.load(S+part*65536+safe)
            raw = tl.dot(x,tl.trans(w),out_dtype=tl.int32)
            total = tl.fma(raw.to(tl.float32),scale[:,None],total)
        ws = tl.load(WS+e*2048+out)
        tl.store(Y+row[:,None]*2048+out[None,:],total*ws[None,:],row[:,None]<stop)


def prepare(counts):
    n = 65536//128+127
    ends, index = expert_row_tiles(counts,block_m=128)
    owner = torch.empty(n,dtype=torch.int32,device=counts.device)
    _tile_experts[(triton.cdiv(n,16),)](index,owner,n,128,num_warps=4)
    return ends,index,owner


def gpart(d,w,g,proof=None):
    if g==768:
        c,s,h,_ = gate_panel.apply(d["x"],w,d["xs"],d["ws"],d["counts"],d["order"],"pack4_kn")
    else:
        buffers = prepare(d["counts"])
        c = torch.empty_like(d["mid"])
        s = torch.empty((768//g,65536),device=c.device,dtype=torch.float32)
        h = _grouped_gate[(len(buffers[-1])*(768//g),)](
            d["x"],w,d["xs"],d["ws"],*buffers,d["order"],c,s,g,num_warps=g//16,
            num_stages=2,enable_fp_fusion=False)
    if proof is not None:
        proof["gate"] = {**binary_id(h),**compiled_instructions(h)}
    return c,s


def dpart(d,c,s,g,proof=None):
    if g==768:
        return expert.indexed_down(c,d["dw"],s,d["dws"],d["counts"],tile_m=128,tile_n=128,
                                   tile_k=128,warps=8,stages=2,route_order=None)
    buffers = prepare(d["counts"])
    out = torch.empty_like(d["down"])
    h = _step_down[(len(buffers[-1])*16,)](c,d["dw"],s,d["dws"],*buffers,out,g,
                    num_warps=8,num_stages=2,enable_fp_fusion=False)
    if proof is not None:
        proof["down"] = {**binary_id(h),**compiled_instructions(h)}
    return out


def whole(d,w,g,proof=None):
    inv = torch.empty_like(d["inverse"])
    routing._invert_routes[(128,)](d["order"],inv,65536,512,num_warps=4)
    c,s = gpart(d,w,g,proof)
    down = dpart(d,c,s,g,proof)
    return c,s,down,combine(down,d["weights"],inv,d["factor"],256)


def contracted(d):
    # Use the same reference activations at each granularity. FP32 exact
    # integer dots up to 512 terms, then accumulate the rescaled groups.
    weights = gate_weight_column_order(d["w"],packed=False)
    sw = gate_weight_column_order(d["ws"],packed=False)
    acts = torch.empty_like(d["mid"],dtype=torch.float32)
    dense = torch.empty_like(d["down"])
    sections = []
    start = 0
    for e,n in enumerate(d["counts"].tolist()):
        if not n:
            continue
        rows = slice(start,start+n)
        ix = d["order"][rows]//8
        a = integer_mm(d["x"][ix],weights[e])*d["xs"].flatten()[ix,None]*sw[e].reshape(1,-1)
        gate,up = a.bfloat16().float().chunk(2,dim=1)
        y = (gate*up*torch.reciprocal(1.+torch.exp(-gate))).bfloat16().float()
        acts[rows] = y
        dense[rows] = (y @ d["dw"][e].float().T * d["dws"][e].reshape(1,-1)).bfloat16()
        sections.append((e,rows))
        start += n
    assert start == 65536
    def mix(down):
        y = down[d["inverse"].long()].float().view(8192,8,2048)
        return ((y*d["weights"].float().view(8192,8,1)).sum(1)*d["factor"]).bfloat16()
    def ref(g):
        s = acts.view(65536,-1,g).abs().amax(-1)*(1./127.)
        codes = (acts.view(65536,-1,g)/torch.where(s>0,s,1.)[:,:,None]).round().clamp(-127,127).to(torch.int8)
        down = torch.empty_like(d["down"])
        for e,rows in sections:
            total = None
            for j in range(768//g):
                at = slice(j*g,(j+1)*g)
                u = integer_mm(codes[rows,j],d["dw"][e,:,at])
                total = u*s[rows,j,None] if total is None else torch.addcmul(total,u,s[rows,j,None])
            down[rows] = (total*d["dws"][e].reshape(1,-1)).bfloat16()
        return codes.flatten(1),s.T.contiguous(),down,mix(down)
    return ref,mix(dense)


def trial(path):
    raw = torch.load(path,map_location="cpu",weights_only=True)
    d = {k:x.cuda() if isinstance(x,torch.Tensor) else x for k,x in raw.items()}
    del raw
    assert torch.equal(d["inverse"][d["order"]],torch.arange(65536,dtype=torch.int32,device="cuda"))
    w = gate_panel.weight(d["w"],gate_panel.LAYOUTS["pack4_kn"])
    ref,fp = contracted(d)
    configs = {"row":768,"group64":64,"group128":128}
    details,prepared = {},{}
    for key,g in configs.items():
        proof = {}
        c,s,y,o = whole(d,w,g,proof)
        rc,rs,ry,ro = ref(g)
        prepared[key] = (c,s)
        rec = lambda a,b:a.float().view(65536,-1,g)*b.view(-1,65536).T[:,:,None]
        check = dict(codes=l2(c,rc),scale=l2(s.view_as(rs),rs),active=l2(rec(c,s),rec(rc,rs)),
                     down=l2(y,ry),output=l2(o,ro))
        assert max(check.values())<.01,(key,check)
        if key=="row":
            assert torch.equal(d["mid"],c) and torch.equal(d["down"],y) and torch.equal(d["out"],o)
        details[key]=dict(compiler=proof,check=check,code_delta=int((c!=rc).sum().item()),
                          versus_row=l2(o,d["out"]),versus_product_bf16=l2(o,fp))
        print(d["call"],key,check,flush=True)
    result=dict(site=d["call"],rows=65536,measure=details)
    for phase,action in (("producer",lambda k:gpart(d,w,configs[k])),
                         ("consumer",lambda k:dpart(d,*prepared[k],configs[k])),
                         ("full",lambda k:whole(d,w,configs[k]))):
        timing,_=paired({k:(lambda k=k:action(k)) for k in configs},rounds=29,burst=2)
        result[phase]=timing
        print(d["call"],phase,timing["median_us"],flush=True)
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    paths=sorted(Path("/cases").glob("block*-layer*.pt"))
    assert len(paths)==4 and torch.cuda.device_count()==1
    assert json.loads(Path("/cases/index.json").read_bytes())["graph_replays"]==127
    tmp=Path("groups.json")
    result=dict(complete=False,tests=[])
    for path in paths:
        result["tests"].append(trial(path))
        result["complete"]=len(result["tests"])==4
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
