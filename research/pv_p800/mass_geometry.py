"""How much PV error can *any* positive scalar restore?

We grant an oracle a separate coefficient for the whole coded prefix of
EACH query row. It even knows the correct FP result. This is a diagnostic
lower bound on the aggregate relative error of less flexible uniform
post-scales. It is NOT a bound for re-encoding or separate per-tile gains.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from pv_rounding import fast_weights

COUNTS=(4,8,16,24)


def project(outside,d_out,fp_sum,fp_mass,code_sum,code_mass):
    """Returns additive squared errors. Numerators are [rows,dim]."""
    outside,d_out,fp_sum,fp_mass,code_sum,code_mass=(
        a.double() for a in (outside,d_out,fp_sum,fp_mass,code_sum,code_mass))
    y=(outside+fp_sum)/(d_out+fp_mass)
    assert torch.isfinite(y).all()
    # If only the integer positions have mass, positive rescaling cancels
    # exactly. If both are zero, any estimator needs protection, so an
    # ordinary or rescaled prediction cannot certify those rows.
    total=d_out+code_mass
    if (total<=0.).any():
        raise ValueError("Singular mass must be reported independently")
    actual=(outside+code_sum)/total
    left=torch.where(d_out>0., outside/d_out.clamp_min(1.e-100),actual)
    right=torch.where(code_mass>0.,code_sum/code_mass.clamp_min(1.e-100),actual)
    vec=right-left
    t=(((y-left)*vec).sum(1,keepdim=True)/vec.square().sum(1,keepdim=True).clamp_min(1.e-100)).clamp(0.,1.)
    best=left+t*vec
    mass_only=(outside+fp_mass*right)/(d_out+fp_mass)
    # Zero integer mass cannot be restored by multiplying it by a scalar.
    mass_only=torch.where(code_mass>0,mass_only,actual)
    def ss(pred):
        return (pred-y).square().sum(1)
    base,bound,mass=ss(actual),ss(best),ss(mass_only)
    assert (bound<=(torch.minimum(base,mass)+1.e-14)).all()
    live=fp_mass.flatten()>0.
    none=(code_mass.flatten()==0)&live
    return torch.stack((y.square().sum(),base.sum(),mass.sum(),bound.sum(),
        base[none].sum(),live.double().sum(),none.double().sum(),fp_mass.sum(),
        fp_mass[none].sum(),ss(left).sum()))


def evaluate(frame,idx,banks,iters=0,span=False):
    q,k,v,qs,ks=(frame[x].cpu() for x in ("q","k","v","qs","ks"))
    ctx=k.size(1)
    assert q.dtype==k.dtype==torch.int8 and ctx==(idx//48+1)*8192 and ctx>=24576
    anchors=frame["center"].reshape(-1,64)
    assert torch.equal(anchors,anchors[:,0:1].expand_as(anchors))
    loc=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    physical=loc[torch.argsort(frame["inverse"].flatten().long())].view(4096,64)
    repaired=torch.zeros((32,64),dtype=torch.bool)
    for w,tiles in frame["repair_plan"]:
        for h,t in tiles:
            repaired[h,w//128+t]=True
    col=torch.arange(ctx)[None,:]
    rows=0
    data=torch.zeros((len(COUNTS),14 if span else 12 if iters else 10),dtype=torch.float64)
    for h in range(4):
        vv=v[h].half().float()
        vg=max(1,min(127,math.floor(112./max(1.e-5,float(vv[256:8192].abs().amax())))))
        code=(vv*vg).round().clamp(-128,127)
        gain=float(frame["factors"][h])
        weight=k[h].float().T.contiguous()
        sampled=set()
        if span:
            means=vv[640:(max(COUNTS)+1)*640].view(-1,640,128).double().mean(1)
        for b in range(banks):
            w=(b*5+h*3+idx)%16
            loc=((w*4+h)*64+(b*19+idx*3+h)%64)
            assert loc not in sampled
            sampled.add(loc)
            pos=physical[loc]
            assert (pos//65536==h).all()
            keep=~repaired[pos//8192,pos%8192//128]
            if not keep.any():
                continue
            rows+=int(keep.sum())
            tail=ctx-8192+w*512
            dot=q.reshape(-1,128)[pos].float()@weight
            p=fast_weights(dot,qs.flatten()[pos,None],ks[h][None,:],anchors[loc,0],
                col>=tail,math.log(gain),col<=ctx-8192+pos[:,None]%8192)
            p[:,tail:]*=gain
            assert torch.isfinite(p[keep]).all() and (p[keep].sum(1)>0).all()
            last=(1+max(COUNTS))*640
            assert last<=tail
            x=p[:,640:last].reshape(64,-1,640).transpose(0,1).contiguous()
            # Compute the physical peak BEFORE removing repaired rows, as
            # their codes participate in the shared gain in the actual MAC.
            g=127./x.amax((1,2),keepdim=True).clamp_min(1.e-7)
            x=x[:,keep]
            qc=(x*g).round().clamp(0.,127.)
            initial_n=p[keep,:640]@vv[:640]+p[keep,last:]@vv[last:]
            initial_d=p[keep,:640].sum(1,keepdim=True)+p[keep,last:].sum(1,keepdim=True)
            exact=(x@vv[640:last].view(-1,640,128)).double()
            sums=x.double().sum(2,keepdim=True)
            qt=((qc@code[640:last].view(-1,640,128))/(g*vg)).double()
            qd=(qc.sum(2,keepdim=True)/g).double()
            sn=qt.cumsum(0)
            sd=qd.cumsum(0)
            for j,n in enumerate(COUNTS):
                outside=initial_n+exact[n:].sum(0)
                s_out=initial_d+sums[n:].sum(0)
                data[j,:10]+=project(outside,s_out,exact[:n].sum(0),sums[:n].sum(0),sn[n-1],sd[n-1])
                if span:
                    from span_bound import unrestricted
                    data[j,10:]+=unrestricted(outside,s_out,exact[:n],sums[:n],qt[:n],qd[:n],means[:n])
                elif iters:
                    from centroid_hull import row_bounds
                    data[j,10:]+=row_bounds(outside,s_out,exact[:n],sums[:n],qt[:n],qd[:n],iters)
    assert rows>0
    return dict(rows=rows,stats=data.tolist())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--banks",type=int,default=12)
    cli.add_argument("--threads",type=int,default=4)
    cli.add_argument("--layers",nargs="+",type=int,default=list(range(96,192)))
    cli.add_argument("--certificate",type=int,default=0)
    cli.add_argument("--span",action="store_true")
    a=cli.parse_args()
    assert not (a.span and a.certificate)
    torch.set_num_threads(a.threads)
    out=dict(iterations=a.certificate,banks=a.banks,counts=COUNTS,items={})
    if a.span:
        from span_bound import RADIUS
        out.update(radius=RADIUS)
    for i in a.layers:
        frame=torch.load(a.input/f"tail-layer-{i}.pt",map_location="cpu",weights_only=True)
        out["items"][i]=evaluate(frame,i,a.banks,a.certificate,a.span)
        a.out.write_text(json.dumps(out,allow_nan=False))
        print("PV_DIRECTION",i,flush=True)
