"""CPU-only PV algorithm study for true K384 rows. No timing claims.

Replay the saved order and half table. The original query and key remain
signed-byte integer operands, both products use a checked INT32 accumulator.
An output protected in the original run is held fixed in the counterfactual.
"""
from argparse import ArgumentParser
from pathlib import Path
import math
import time
import json

TILE=384
INDICES=(0,2,15,18,37,47,48,50,53,59,65,66,85,95)
ROUTES=("p_only","head","center","inside","second","pair","row","row_joint","matched")


def verify(summary,full=False):
    assert summary["backend"]=="cpu_i8_i8_i32" and summary["tiles"]==TILE
    assert summary["banks"] in (1,2,4,8) and summary["done"]
    if full:
        assert summary["banks"]==8
    assert set(summary["layers"])=={str(i) for i in INDICES}
    for k,s in summary["layers"].items():
        assert s["ctx"]==8192*(1+int(k)//48)
        assert s["values"]==summary["banks"]*512*64*128
        assert s["visible"]>s["fractional"]>0
        assert 0<=s["reference_l2"]<.01 and s["restored_rows"]>=0
        assert set(s["variants"])==set(ROUTES)
        for tag,x in s["variants"].items():
            assert 0<=x["exposure"]<=s["fractional"]
            assert 0<=x["nonpositive"]<=s["values"]//128
            assert 0<=x["delta_l2"]<=x["worst_head_l2"]+1.e-10 and math.isfinite(x["worst_head_l2"])
        assert all(s["variants"][v]["exposure"]==s["fractional"] for v in ("head","p_only","center","row","row_joint","matched"))


def i32(a,b):
    assert a.dtype==b.dtype==torch.int8
    out=torch._int_mm(a.contiguous(),b.contiguous())
    assert out.dtype==torch.int32
    return out


def centered(x):
    mu=x.mean(0,keepdim=True)
    step=(x-mu).abs().amax(dim=0,keepdim=True).clamp_min(1.e-5)/127.
    return ((x-mu)/step).round().clamp(-127,127).to(torch.int8),mu,step


def screen(index,root,banks):
    from pv_rounding import fast_weights
    raw=torch.load(root/f"tail-layer-{index}.pt",weights_only=True,map_location="cpu")
    q,k,qs,ks,v=(raw[x].contiguous() for x in ("q","k","qs","ks","v"))
    assert q.dtype==k.dtype==torch.int8 and v.dtype==torch.bfloat16
    assert qs.dtype==ks.dtype==torch.float32
    assert q.shape==(32,8192,128) and ks.shape==k.shape[:2] and qs.shape==q.shape[:2]
    n=k.shape[1]
    assert n in (8192,16384) and n==8192*(index//48+1)
    v=v.half().float()
    # Location of every physical 64-row exponent bank in token/head layout.
    inv=raw["inverse"].long().flatten()
    assert torch.equal(inv.sort().values,torch.arange(32*8192))
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    order=layout[inv.argsort()].view(512,8,64)
    centers=raw["center"].flatten().view(512,8,64)
    assert (centers==centers[:,:,:1]).all()
    repaired=torch.zeros((32,8192),dtype=torch.bool)
    for offset,where in raw["repair_plan"]:
        for head,part in where:
            a=offset+part*128
            repaired[head,a:a+128]=True
    target=raw["output"].view(8192,32,128).transpose(0,1).contiguous().flatten(0,1).float()
    assert torch.isfinite(target).all()
    q=q.view(-1,128)
    qs=qs.flatten()
    denom=torch.zeros(32,dtype=torch.float64)
    errors={key:torch.zeros_like(denom) for key in (*ROUTES,"original")}
    col=torch.arange(n)
    rows=protected=total=0
    counts=dict.fromkeys(ROUTES,0)
    bad=dict.fromkeys(ROUTES,0)
    for h in range(4):
        kv=v[h].contiguous()
        gain=float(raw["factors"][h])
        # Exclude sink tokens. No V from a later tile is used to calibrate a
        # participating query. The initial full 384 keys always stay floating.
        end=8192 if n>8192 else TILE
        vg=max(1,min(127,math.floor(112./max(float(kv[256:end].abs().amax()),1.e-5))))
        vc=(kv*vg).round().clamp(-128.,127.).to(torch.int8)
        block={(i,w):centered(kv[i:i+w]) for w in (TILE,2*TILE) for i in range(TILE,n-w+1,TILE)}
        for t in range(128):
            slot=(t//8*4+h)*8+t%8
            offset=(t*3+h*5+index)%8
            # Stagger a deterministic subset across heads in a quick probe.
            selection=sorted((offset+8*j//banks)%8 for j in range(banks))
            r=order[slot,selection].reshape(-1)
            lo=t*64+n-8192
            pos=r%8192+n-8192
            heads=r//8192
            assert torch.all(heads//8==h) and torch.all((pos>=lo)&(pos<lo+64))
            m=r.numel()
            valid=~repaired.flatten()[r]
            protected+=int((~valid).sum())
            rows+=m
            visible=lo+64
            total+=int((pos+1).sum())
            boundary=lo//TILE*TILE
            causal=col[:visible][None,:]>=boundary
            allowed=col[:visible][None,:]<=pos[:,None]
            dots=i32(q[r],k[h,:visible].T)
            if t%32==0:
                assert torch.equal(dots[:4,:64],q[r[:4]].int()@k[h,:64].T.int())
            p=fast_weights(dots.float(),qs[r,None],ks[h,None,:visible],centers[slot,selection].reshape(-1,1),
                           causal,math.log(gain),allowed)
            p[:,boundary:]*=gain
            assert torch.isfinite(p).all()
            fp_num=p@kv[:visible]
            fp_mass=p.sum(-1,keepdim=True)
            ref=(fp_num*fp_mass.clamp_min(1.e-20).reciprocal()).bfloat16().float()
            ref[~valid]=target[r[~valid]]
            assert torch.isfinite(ref).all()
            denom.index_add_(0,heads,ref.square().sum(-1,dtype=torch.float64))
            def record(name,acc):
                acc[~valid]=ref[~valid]
                diff=(acc-ref).square().sum(-1,dtype=torch.float64)
                errors[name].index_add_(0,heads,diff)
            record("original",target[r])
            if boundary<=TILE:
                continue
            buffers={key:[fp_num.clone(),fp_mass.clone()] for key in ROUTES}
            def replace(name,new,mass,base,old,length):
                buffers[name][0].add_(new-base)
                buffers[name][1].add_(mass-old)
                counts[name]+=m*length
            def codes(pv):
                mx=pv.reshape(banks,64,-1).amax((1,2)).clamp_min(1.e-7)
                scale=(127./mx).repeat_interleave(64).unsqueeze(1)
                code=(pv*scale).round().clamp(0,127).to(torch.int8)
                return code,scale,code.int().sum(-1,keepdim=True).float()
            def project(a,width,code,scale,mass):
                c,mu,step=block[a,width]
                return (i32(code,c).float()*step+mass*mu)/scale
            for a in range(TILE,boundary,TILE):
                b=a+TILE
                pv=p[:,a:b].contiguous()
                ce,mult,sm=codes(pv)
                base=pv@kv[a:b]
                old=pv.sum(-1,keepdim=True)
                am=sm/mult
                replace("p_only",(ce.float()@kv[a:b])/mult,am,base,old,TILE)
                vx=i32(ce,vc[a:b])
                if t==75 and a==TILE:
                    assert torch.equal(vx[:4,:7],ce[:4].int()@vc[a:b,:7].int())
                replace("head",vx.float()/(mult*vg),am,base,old,TILE)
                zm=project(a,TILE,ce,mult,sm)
                replace("center",zm,am,base,old,TILE)
                # Numerical upper-cost controls. Per-row scales require far
                # more elections and per-row DQ than the scalar matrix epilogue.
                rmult=127./pv.amax(-1,keepdim=True).clamp_min(1.e-7)
                rc=(pv*rmult).round().clamp(0.,127.).to(torch.int8)
                rm=rc.int().sum(-1,keepdim=True).float()
                base_row=rc.float()@kv[a:b]
                replace("row",base_row/rmult,rm/rmult,base,old,TILE)
                replace("row_joint",project(a,TILE,rc,rmult,rm),rm/rmult,base,old,TILE)
                # Match the original mass per row where the rounded tile is
                # nonempty. No unquantized numerator is substituted.
                factor=old/rm.clamp_min(1.)
                replace("matched",base_row*factor,rm*factor,base,old,TILE)
                if a>=2*TILE and b<=boundary-2*TILE:
                    replace("inside",zm,am,base,old,TILE)
                if a==TILE:
                    replace("second",zm,am,base,old,TILE)
                if (a//TILE)%2==1 and b+TILE<=boundary:
                    pair=p[:,a:b+TILE].contiguous()
                    cp,mp,sp=codes(pair)
                    joint=project(a,2*TILE,cp,mp,sp)
                    replace("pair",joint,sp/mp,pair@kv[a:b+TILE],pair.sum(-1,keepdim=True),2*TILE)
            for name,(num,mass) in buffers.items():
                # A new zero mass counts as an unprotected failure, never a
                # free repair. Record the zero vector and report such rows.
                bad[name]+=int((mass[valid]<=0).sum())
                out=torch.where(mass>0,num/mass.clamp_min(1.e-20),0.).bfloat16().float()
                record(name,out)
    loss={key:math.sqrt(float(x.sum()/denom.sum())) for key,x in errors.items()}
    assert (denom>0).all() and loss["original"]<.01,(index,loss["original"])
    print("PX_BANK_L2",index,banks,protected,{k:round(100*x,5) for k,x in loss.items()},flush=True)
    return dict(ctx=n,values=rows*128,visible=total,restored_rows=protected,fractional=counts["head"],
                reference_l2=loss["original"],variants={key:dict(exposure=counts[key],delta_l2=loss[key],nonpositive=bad[key],
                    worst_head_l2=math.sqrt(float((errors[key]/denom).max()))) for key in ROUTES})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--root",type=Path,default=Path("/states"))
    p.add_argument("--banks",type=int,default=1,choices=(1,2,4,8))
    p.add_argument("--indices",type=int,nargs="+",default=INDICES)
    args=p.parse_args()
    assert __debug__ and not args.output.exists()
    import torch
    torch.set_num_threads(3)
    end=time.perf_counter()
    doc=dict(backend="cpu_i8_i8_i32",tiles=TILE,banks=args.banks,layers={},done=False)
    for i in args.indices:
        assert i in INDICES
        doc["layers"][str(i)]=screen(i,args.root,args.banks)
        args.output.write_text(json.dumps(doc,allow_nan=False)+"\n")
    doc["done"]=True
    doc["elapsed"]=time.perf_counter()-end
    if tuple(args.indices)==INDICES:
        verify(doc)
    args.output.write_text(json.dumps(doc,allow_nan=False)+"\n")
