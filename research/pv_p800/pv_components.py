"""Exact error identity on live K640 operands, keeping the selected repair set.

Read a capture directory as /states: no device work and no new tensors are
recorded outside memory. This is numerical attribution, not the production
timing reference. Pass the observed mixed row decisions to both sides and
use explicit CPU int8 dot -> int32 for every QK and code-product.
"""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import sys

import torch

BASIS=("P_zero","P_retained","V","roundoff")


def energy(x):
    return float(x.square().sum(dtype=torch.float64))


class Contributions:
    def __init__(self):
        self.gram=torch.zeros((4,4),dtype=torch.double)
        self.residual_mass=0.
        self.total_loss=0.
        self.reference=0.
        self.uncoupled=0.
        self.blocks=0
        self.row_count=0
        self.pair_count=0
        self.affected=0
        self.exposed_mass=0.
        self.erased_mass=0.
        self.erased_pairs=0
        self.nonzero=0
        self.max_mass_error=0.

    def begin(self,head,first):
        assert self.blocks==head*128+first//64
        self.blocks+=1
        self.numer=torch.zeros((512,3,128),dtype=torch.float32)
        self.denom=torch.zeros((512,2,1),dtype=torch.float32)
        self.orig_mass=torch.zeros((512,1),dtype=torch.float32)
        self.erased=torch.zeros((512,2),dtype=torch.int64)
        self.length=0

    def panel(self,u,code,scale,v,vc,vg,inverse):
        # u and code are in physical bank order. Undo once after multiplying.
        width=u.size(2)
        self.length+=width
        assert u.shape==(8,64,width) and (code>=0).all()
        p=u.reshape(512,width)
        codes=code.reshape_as(p)
        zero=(codes==0)
        pd=(code/scale).reshape_as(p)
        disappeared=-p.masked_fill(~zero,0.)
        changed=pd-p.masked_fill(zero,0.)
        vdiff=vc/vg-v
        num=torch.stack((disappeared@v,changed@v,pd@vdiff),1)
        dm=torch.stack((disappeared.sum(1),changed.sum(1)),1).unsqueeze(-1)
        self.numer+=num[inverse]
        self.denom+=dm[inverse]
        self.orig_mass+=p.sum(1,keepdim=True)[inverse]
        self.erased+=torch.stack(((p>0).sum(1),((p>0)&zero).sum(1)),1)[inverse]

    def finish(self,y,yq,dq,d,pairs):
        assert torch.isfinite(y).all() and torch.isfinite(yq).all()
        self.row_count+=y.shape[0]
        self.reference+=energy(y)
        self.total_loss+=energy(yq-y)
        keep=pairs>0
        if not keep.any():
            assert torch.equal(y,yq)
            return
        assert (pairs[keep]==self.length).all()
        assert (d[keep]>0).all() and (dq[keep]>0).all()
        assert torch.equal(y[~keep],yq[~keep])
        self.affected+=int(keep.sum())
        self.pair_count+=int(pairs.sum())
        n=self.numer[keep].double()
        dm=self.denom[keep].double()
        base=y[keep,None,:].double()
        den=dq[keep,None,:].double()
        d0=d[keep,None,:].double()
        parts=n.clone()
        parts[:,:2]-=dm*base
        parts/=den
        actual=(yq[keep]-y[keep]).double()
        remainder=actual-parts.sum(1)
        terms=torch.cat((parts,remainder[:,None,:]),1).transpose(0,1).reshape(4,-1)
        self.gram+=terms@terms.T
        # Keeping the original denominator only, without a V-centering term.
        self.uncoupled+=energy(n.sum(1)/d0[:,0])
        dm_err=(dm.sum(1,keepdim=True)-den+d0)/d0
        self.residual_mass+=energy(dm_err)
        self.max_mass_error=max(self.max_mass_error,float(dm_err.abs().max()))
        self.exposed_mass+=float((self.orig_mass[keep]/d[keep]).double().sum())
        self.erased_mass+=float((-dm[:,0]/d0[:,0]).sum())
        self.nonzero+=int(self.erased[keep,0].sum())
        self.erased_pairs+=int(self.erased[keep,1].sum())

    def conclude(self,ref,ctx):
        assert self.blocks==512 and self.row_count==8192*32
        assert math.isclose(float(self.gram.sum()),self.total_loss,abs_tol=1.e-15,rel_tol=1.e-7)
        assert math.isclose(math.sqrt(self.total_loss/self.reference),ref["algorithm_l2"],abs_tol=1.e-8)
        assert ref["l2"]<.01 and ref["max_head_l2"]<.01 and ref["checked_values"]==33554432
        assert math.isclose(self.pair_count/(32*8192*(2*ctx-8192+1)//2),ref["fraction_after_repairs"],abs_tol=1.e-12)
        assert self.nonzero>=self.erased_pairs and self.exposed_mass>=self.erased_mass
        assert self.gram[3,3] <= self.reference*1.e-10
        totals={k:v for k,v in vars(self).items() if isinstance(v,(float,int)) and k!="length"}
        return {**totals,"gram":self.gram.tolist(),"l2":ref["l2"],"max_head_l2":ref["max_head_l2"],
                "algorithm_l2":ref["algorithm_l2"],"checked":ref["checked_values"]}


class CastControl:
    """Conditional on the same accepted/repaired rows, compute all 4 P gains.

    Quantization error is relative to the same floating P and floating PV.
    Project the BF16 perturbation on the FP32 error; using just the sum of
    their energies would double-count cancellation or reinforcement.
    """
    levels=(127,160,192,254)

    def __init__(self):
        self.blocks=0
        self.rows=0
        self.before=0.
        self.after=0.
        self.scores={n:torch.zeros(4,dtype=torch.double)for n in self.levels}

    def begin(self,head,first):
        assert self.blocks==head*128+first//64
        self.blocks+=1

    def seed(self,num,mass):
        self.terms={n:(num.clone(),mass.clone()) for n in self.levels}

    def panel(self,u,code,scale,v,vc,vg,inverse):
        assert u.shape==(8,64,640)
        peak=u.amax((1,2),keepdim=True).clamp_min(1.e-7)
        for level,(a,b) in self.terms.items():
            gain=level/peak
            pc=(u*gain).round().clamp(0.,127.)
            if level==127:
                assert torch.equal(scale,gain) and torch.equal(pc,code)
            inv=(gain*vg).reciprocal()
            raw=torch._int_mm(pc.reshape(512,-1).to(torch.int8),vc.to(torch.int8))
            assert raw.dtype==torch.int32
            n=raw.view(8,64,128).float()*inv
            d=(pc.sum(-1,keepdim=True)*vg)*inv
            a+=n.reshape(512,128).index_select(0,inverse)
            b+=d.reshape(512,1).index_select(0,inverse)

    def finish(self,y,yq,dq,d,pairs):
        bf=y.bfloat16().float()
        self.before+=energy(y)
        self.after+=energy(bf)
        sel=pairs==0
        self.rows+=y.shape[0]
        for k,(a,b) in self.terms.items():
            z=a/b.clamp_min(1.e-20)
            z[sel]=y[sel]
            if k==127:
                assert torch.equal(z,yq)
            exact=(z-y).double()
            cast=(z.bfloat16().float()-bf).double()
            rounding=cast-exact
            self.scores[k]+=torch.stack([exact.square().sum(),cast.square().sum(),
                                         rounding.square().sum(),(2.*rounding*exact).sum()])

    def conclude(self,ref,ctx):
        assert self.blocks==512 and self.rows==8192*32 and ref["checked_values"]==33554432
        assert ref["l2"]<.01 and ref["max_head_l2"]<.01
        for e,b,r,c in self.scores.values():
            assert math.isclose(float(e+r+c),float(b),abs_tol=1.e-15,rel_tol=1.e-8)
        assert math.isclose(math.sqrt(self.scores[127][0].item()/self.before),ref["algorithm_l2"],abs_tol=1.e-8)
        return dict(scores={str(k):x.tolist() for k,x in self.scores.items()},before=self.before,
                    after=self.after,checked=ref["checked_values"],algorithm_l2=ref["algorithm_l2"])


def main():
    p=ArgumentParser()
    p.add_argument("--run",type=Path,default=Path("/states"))
    p.add_argument("--input",required=True,help="Subdirectory of the trial containing the capture")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--softmax",action="store_true")
    p.add_argument("--omit",action="store_true")
    p.add_argument("--cast",action="store_true")
    p.add_argument("--reference",type=Path)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--layers",nargs="+",type=int,default=list(range(96,192)))
    args=p.parse_args()
    assert 0<=args.rank<args.workers
    assert 1<=args.threads and all(96<=i<192 for i in args.layers)
    assert (args.run/args.input).resolve().parent==args.run.resolve()
    sys.path.insert(0,str(args.run.resolve()))
    import pv_features as cfg
    assert cfg.POLICY==29 and cfg.MODE==3 and cfg.FIRST>=1 and cfg.DYNAMIC
    assert sum((args.cast,args.omit,args.softmax))<=1 and __debug__
    if args.cast or args.omit or args.softmax:
        assert getattr(cfg,"P_TARGET",127.)==127.
    src=args.reference or args.run/"pv_mixed_reference.py"
    spec=importlib.util.spec_from_file_location("observer",src)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(args.threads)
    def digest(p):
        return sha256(p.read_bytes()).hexdigest()
    record=dict(basis=BASIS,config=digest(args.run/"p800_pv_config.hpp"),input=args.input,
                reference=digest(src),rank=args.rank,workers=args.workers,rows={})
    if args.cast:
        record.update(basis=("before","after","rounding","interaction"),levels=list(CastControl.levels))
    if args.omit:
        from pv_omission import METHODS, Omission
        record.update(basis=METHODS)
    if args.softmax:
        from pv_softmax import AXES, SoftmaxAudit
        assert cfg.HALF_LUT
        record.update(basis=AXES)
    if args.output.exists():
        old=json.loads(args.output.read_bytes())
        assert {**old,"basis":tuple(old["basis"]),"rows":{}}==record
        record["rows"]=old["rows"]
    for idx in args.layers[args.rank::args.workers]:
        path=args.run/args.input/f"tail-layer-{idx}.pt"
        if str(idx) in record["rows"]:
            assert record["rows"][str(idx)]["source"]==digest(path)
            continue
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["layer"]==idx%48 and state["k"].shape[1]==8192*(1+idx//48)
        cb=Omission() if args.omit else (CastControl() if args.cast else Contributions())
        if args.softmax:
            cb=SoftmaxAudit()
        ref=module.mixed_reference(state,integer_dots=True,observer=cb)
        row=cb.conclude(ref,state["k"].shape[1])
        row.update(source=digest(path))
        record["rows"][idx]=row
        partial=args.output.with_suffix(".tmp")
        partial.write_text(json.dumps(record,allow_nan=False))
        partial.replace(args.output)
        print("COMPONENTS",idx,row.get("l2","cast"),row.get("algorithm_l2","cast"),row.get("max_mass_error","cast"),flush=True)


if __name__=="__main__":
    main()
