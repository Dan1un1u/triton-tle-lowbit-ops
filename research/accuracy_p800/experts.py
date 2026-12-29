"""Audit intermediate arithmetic at real routed expert rows, on CPU.

The packed kernel does not store Gate or Up in GM. Read its *actual* input
codes, restored routes and output codes, then reconstruct the two projections
from model weights. Distinguish this numerical replay from an XPU trace.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import math

import torch
from safetensors import safe_open

from components import MODEL
from trajectory import open_trace, read, save


class Matrix:
    def __init__(self, folder,handles,quant):
        self.path = folder
        self.table = read(folder/"model.safetensors.index.json")["weight_map"]
        self.files = {}
        self.quant = quant
        self.stack = handles

    def get(self, key):
        name = self.table[key]
        if name not in self.files:
            self.files[name] = self.stack.enter_context(safe_open(self.path/name,framework="pt",device="cpu"))
        return self.files[name].get_tensor(key)

    def __call__(self, key):
        name = key+"_proj.weight"
        w = self.get(name)
        if not self.quant:
            assert w.dtype==torch.bfloat16
            return w.float()
        s = self.get(name+"_scale").view(1,-1).float()
        assert w.dtype==torch.int8 and w.size(0)==s.numel() and (s>0).all()
        return w,s


def mm8(x,scale,matrix):
    w,step = matrix
    assert x.dtype==w.dtype==torch.int8 and scale.numel()==x.size(0)
    count = x.size(0)
    padded = torch.nn.functional.pad(x.contiguous(),(0,0,0,(-count)%32))
    raw = torch._int_mm(padded,w.T)[:count]
    assert raw.dtype==torch.int32
    return raw.float()*scale.reshape(-1,1).float()*step


def truncate(x):
    return x.contiguous().float().view(torch.int32).bitwise_and(-65536).view(torch.float32)


def nearest(x):
    return x.bfloat16().float()


def q8(x):
    p = x.abs().amax(-1,keepdim=True)
    step = torch.where(p>0,p/127.,1.)
    return (x/step).round().clamp(-127,127).to(torch.int8),step


def swiglu(g,u,table):
    if not table:
        return torch.nn.functional.silu(g)*u
    t = (g+72.).clamp_(0.,55.875+72.)*8.
    i = t.floor()
    frac = t-i
    grid = (torch.arange(1024,dtype=torch.float64)*.125-72.).sigmoid().float()
    a,b = grid[i.long()],grid[(i.long()+1).clamp_max(1023)]
    return g*(u*((1.-frac)*a+frac*b))


def normerr(s,r,t):
    diff = float((t.float()-r.float()).square().sum(dtype=torch.float64))
    energy = float(r.float().square().sum(dtype=torch.float64))
    s[0]+=diff
    s[1]+=energy
    s[2]+=float((t.float()*r.float()).sum(dtype=torch.float64))


def route_compare(full,packed,layer,base,quant,selectors):
    agg = defaultdict(lambda: [0.,0.,0.])
    n = changed = 0
    ref_ids = []
    for item,measured in zip(full,packed):
        iy = torch.tensor(selectors)
        n+=len(iy)
        ids = measured["ids"][iy].long()
        assert ids.shape==(len(iy),8)
        same = (item["ids"][iy].long().sort().values==ids.sort().values).all(1)
        changed += int((~same).sum())
        ref_ids.append(ids)
        assert torch.equal(item["mlp_value"],measured["mlp_value"])
        assert torch.equal(item["mlp_residual"],measured["mlp_residual"])
        assert torch.equal(item["hidden"],measured["hidden"])
        pc = measured["post_code"].reshape(-1,2048).index_select(0,iy)
        ps = measured["post_step"].view(-1).index_select(0,iy)
        mid = measured["gate_codes"].view(-1,8,2048).index_select(0,iy)
        ms = measured["gate_steps"].view(-1,8).index_select(0,iy)
        assert torch.equal(mid,pc[:,None].expand_as(mid)) and torch.equal(ms,ps[:,None].expand_as(ms))
        normerr(agg["input_post_quant"],measured["post_norm"][iy],pc.float()*ps[:,None])
        weight = measured["route_w"].float()[iy]
        combined = (measured["down"].view(-1,8,2048)[iy].float()*weight[...,None]).sum(1)
        normerr(agg["route_sum"],measured["mlp_out"][iy],combined)
        normerr(agg["b_to_custom_out"],item["mlp_out"][iy],measured["mlp_out"][iy])
    tag = f"model.layers.{layer}.mlp.experts."
    ids = torch.cat(ref_ids).flatten()
    def collect(key):
        return torch.cat([r[key][selectors] for r in packed])
    def physical(key):
        return torch.cat([r[key].reshape(len(r["ids"]),8,-1)[selectors] for r in packed]).flatten(0,1)
    x = collect("post_norm").float().repeat_interleave(8,dim=0)
    cx,sx = physical("gate_codes"),physical("gate_steps")
    co,so = physical("swiglu_codes"),physical("swiglu_steps")
    observed = co.float()*so
    down = physical("down").float()
    assert torch.isfinite(x).all() and torch.isfinite(so).all()
    aout = torch.empty_like(down)
    for expert in ids.unique().tolist():
        pos = (ids==expert).nonzero().flatten()
        prefix = tag+str(expert)+"."
        gx,ux,ww = {},{},{}
        for letter,key in (("g","gate"),("u","up")):
            true = base(prefix+key)
            q = quant(prefix+key)
            w,s = q
            gx[letter] = x[pos]@true.T
            ww[letter] = x[pos]@(w.float()*s.T).T
            ux[letter] = mm8(cx[pos],sx[pos],q)
            normerr(agg[key+"_weight_only"],gx[letter],ww[letter])
            normerr(agg[key+"_W8A8"],gx[letter],ux[letter])
            normerr(agg[key+"_A8_given_W8"],ww[letter],ux[letter])
            normerr(agg[key+"_trunc"],ux[letter],truncate(ux[letter]))
        old = swiglu(gx["g"],gx["u"],False)
        continuous = swiglu(ux["g"],ux["u"],False)
        normerr(agg["W8A8_before_encode_vs_float"],old,continuous)
        for name,rounding in (("trunc",truncate),("nearest",nearest)):
            s = swiglu(rounding(ux["g"]),rounding(ux["u"]),True)
            codes,step = q8(s)
            normerr(agg[name+"_act_before_quant"],continuous,s)
            normerr(agg[name+"_act_stored"],observed[pos],codes.float()*step)
            normerr(agg[name+"_act_scale"],so[pos],step)
            normerr(agg[name+"_act_code"],co[pos],codes)
        normerr(agg["SwiGLU_live_vs_float"],old,observed[pos])
        true_dn = base(prefix+"down")
        qdn = quant(prefix+"down")
        y = mm8(co[pos],so[pos],qdn)
        normerr(agg["Down_live_vs_integer_replay"],down[pos],y)
        normerr(agg["Down_live_vs_nearest"],down[pos],nearest(y))
        normerr(agg["Down_live_vs_trunc"],down[pos],truncate(y))
        normerr(agg["Down_W8_only"],observed[pos]@true_dn.T,y)
        aout[pos]=old@true_dn.T
        normerr(agg["Down_live_vs_float_chain"],aout[pos],down[pos])
    blend = (aout.reshape(-1,8,2048)*collect("route_w").float()[:,:,None]).sum(1)
    normerr(agg["mixed_experts_vs_float_fixed_routes"],blend,collect("mlp_out"))
    r=collect("post_residual").float()
    normerr(agg["mixed_experts_after_residual"],r+blend,r+collect("mlp_out").float())
    summary = {k:dict(l2=math.sqrt(d/e),gain=m/e) if e>0 else None for k,(d,e,m) in agg.items()}
    return dict(tokens=n,routes=n*8,experts=ids.unique().numel(),routes_changed=changed,steps=summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","models","anchor","matched"):
        p.add_argument(name,type=Path)
    p.add_argument("--positions",type=int,nargs="+",default=[127,4095,8190,8191])
    args=p.parse_args()
    a,b = (read(i/"results/study.json") for i in (args.anchor,args.matched))
    assert a["completed"] and b["completed"] and a["teacher_forced"] and b["teacher_forced"]
    assert a["device_uuid"]==b["device_uuid"] and a["arm"]=="B"
    assert b["arm"] in ("E","F","R")
    ids = [o for o in b["observations"] if o["matched"] and not o["cascade"]]
    assert ids and all(o["page"]==next(v["page"] for v in a["observations"] if v["case"]==o["case"]) for o in ids)
    chosen = sorted(set.intersection(*(set(o["layers"]) for o in ids)))
    assert chosen
    def rows(folder):
        return [open_trace(folder/"trace-private"/str(i["case"])/"observations.pt") for i in ids]
    full,meas = rows(args.anchor),rows(args.matched)
    selectors = [meas[0]["positions"].index(i) for i in args.positions]
    args.out.mkdir()
    with ExitStack() as files:
        base = Matrix(args.models/MODEL,files,False)
        quant = Matrix(args.models/(MODEL+"-RedHatAI-W8A8"),files,True)
        for layer in chosen:
            z = route_compare(*[[o["rows"][layer,4] for o in src] for src in (full,meas)],layer,base,quant,selectors)
            save(args.out/f"layer-{layer}.json",dict(cases=[o["case"] for o in ids],layer=layer,**z))
            print("EXPERT",layer,z["routes"],{k:round(v["l2"],5) for k,v in z["steps"].items()
                                           if k in ("trunc_act_stored","Down_live_vs_integer_replay","route_sum")},flush=True)


if __name__=="__main__":
    main()
