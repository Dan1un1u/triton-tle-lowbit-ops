"""Full-output A/B at the stable repair boundary. Never used for benchmark scores."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import torch
import vllm_xpu._C  # noqa
from check_mixed_stripes_k512 import measure
from compact_sparse_repair import copy_repaired
from pv_repair import grouped
from pv_reduction import scatter


def reference(size,ids,tiles,nums,peaks,masses,out):
    p=peaks[:size]
    w=(p-p.amax(1,keepdim=True)).exp()
    w=w/(w*masses[:size]).sum(1,keepdim=True).clamp_min(1.e-20)
    y=(nums[:size]*w[...,None]).sum(1)
    copy_repaired[(2,size)](y,ids,tiles,out,128,0,8192,True,enable_fp_fusion=False)


def run(i,n,full,args):
    q,k,v,qs,ks=full
    assert k.shape[1]==8192*(i//48+1)
    # Warm calibration for the operands, with a deterministic adversarial
    # spread of valid repair locations across 16 different windows.
    assert 1<=n<=128
    pairs=[((j*7+i)%32,(j*17+i*5+j//64)%64) for j in range(n)]
    assert len(set(pairs))==n
    plan=tuple((w*512,tuple((h,slot%4) for h,slot in pairs if slot//4==w)) for w in range(16))
    z=torch.full((8192,32,128),-4.4375,dtype=torch.bfloat16,device=q.device)
    flag=torch.zeros((64,32),dtype=torch.bool)
    for h,s in pairs:
        flag[s,h]=True
    flag=flag.repeat_interleave(128,dim=0)
    expected=z.cpu()
    z0=z.clone()
    record=[]
    def retain(size,*rest):
        if not record:
            record.append((size,*rest))
    base=grouped(q,k,v,qs,ks,plan,z0,bucketed=True,probe=retain)
    base()
    ref=z0.cpu()
    assert torch.equal(expected[~flag],ref[~flag]) and torch.isfinite(ref).all()
    assert not (ref[flag]==-4.4375).all(-1).any()
    data={}
    jobs={"control":base}
    holders={}
    if n<=32 and not n&(n-1):
        batch=record[0]
        jobs["control_merge"]=lambda:reference(*batch,z0)
    for d in ([512] if args.wide else [256] if args.thin else args.cols):
        y=z.clone()
        op=grouped(q,k,v,qs,ks,plan,y,bucketed=True,reduce_cols=0 if (args.wide or args.thin) else d,inline=args.inline,pre=args.pre,
                   key_rows=512 if args.wide else 256,thin=args.thin)
        op()
        host=y.cpu()
        assert torch.equal(host[~flag],expected[~flag]) and torch.isfinite(host).all()
        actual=host[flag].float()
        old=ref[flag].float()
        err=float((actual-old).norm()/old.norm())
        unfilled=int((actual==-4.4375).all(-1).sum())
        assert unfilled==0 and err<(.02 if args.wide or args.thin else .001),(d,n,err,unfilled)
        name="D"+str(d)
        print("REPAIR_MATCH",i,n,name,err,flush=True)
        data[name]=dict(l2=err,different=int((actual!=old).sum()),
                        max_abs=float((actual-old).abs().max()),rows=len(old))
        holders[name]=(y,host)
        jobs[name]=op
        if "control_merge" in jobs and not (args.wide or args.thin):
            jobs[name+"_merge"]=lambda out=y,cols=d:scatter(*batch,out,cols,args.inline,args.pre)
    clock=measure(jobs)
    assert torch.equal(z0.cpu(),ref)
    for name,(y,saved) in holders.items():
        assert torch.equal(y.cpu(),saved)
    print("REPAIR_ABC",i,n,{k:round(v["ms"],4) for k,v in clock.items()},flush=True)
    return dict(differences=data,timing=clock)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--ids",nargs="+",type=int,default=[191,143,95,47])
    p.add_argument("--counts",type=int,nargs="+",default=[1,4,8,31,32,96])
    p.add_argument("--cols",nargs="+",type=int,default=[64,128,32])
    p.add_argument("--input",type=Path,default=Path("/states/prune13/live-tensors"))
    p.add_argument("--pre",type=int,choices=(0,1,2,3),default=1)
    p.add_argument("--wide",action="store_true")
    p.add_argument("--thin",action="store_true")
    p.add_argument("--inline",action="store_true")
    p.add_argument("--out",type=Path,default=Path("merge.json"))
    a=p.parse_args()
    torch.set_num_threads(6)
    d=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
           inline=a.inline,pre=a.pre,wide=a.wide,thin=a.thin,data={})
    for i in a.ids:
        frame=torch.load(a.input/f"tail-layer-{i}.pt",map_location="cpu",weights_only=True)
        tensors=[frame[name].cuda().contiguous() for name in ("q","k","v","qs","ks")]
        if i<96:
            tensors[0]=tensors[0].transpose(0,1).contiguous().transpose(0,1)
        for n in a.counts:
            d["data"][f"{i}-{n}"]=run(i,n,tensors,a)
            a.out.write_bytes((json.dumps(d,allow_nan=False,indent=2)+"\n").encode())
