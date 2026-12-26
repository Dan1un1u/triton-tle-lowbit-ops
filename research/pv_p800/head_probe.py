"""K640 graph test of the Q-head grouping change. Prepared operands only.

All launches use the same binary. Lane order, four budgets and positions
are the only changes. Validate the row permutation, full raw numerator,
denominator, guard mask and output, including the causal edge. The peak
is a maximum across a different set of rows and is not an equality oracle.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from probe_history import setup,full,cal,SYMBOL,NATIVE,STEM,SdnnKernel,_mixed_launch,measure


def test(kernel,source,caps,perm):
    f=torch.load(source,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(f[x].cuda() for x in ("q","k","v","qs","ks"))
    ctx=k.size(1)
    layer=int(source.stem.split("-")[-1])%48
    assert layer not in (2,4,10,14,18,22)
    out=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    old=full._native_kernel
    control=None
    capture={}
    def loader(symbol,device):
        if symbol!=NATIVE:
            return old(symbol,device)
        def run(*args,clusters,cores):
            capture.update(num=args[6],den=args[7],peak=args[9],config=args[-1])
            kernel(*args[:-1],args[-1] if control is None else control,clusters=clusters,cores=cores)
        return _mixed_launch(run,device,ctx,224)
    full._native_kernel=loader
    try:
        fn=full.build_compact(q,k,v,qs,ks,out,flags,SYMBOL,layer=layer,certified_v_gain=True)
    finally:
        full._native_kernel=old
    ready,mat,guard,_,_=fn.stages
    raw=ready(prepare=True)
    mat(raw)
    assert torch.equal(raw[3].cpu().long().flatten(),torch.arange(32*8192))
    assert not (raw[4].cpu().flatten().long()<1).any()
    assert capture["config"].numel()==12
    def indices(perm):
        idx=torch.arange(262144).view(16,4,8,8,64).transpose(2,3).reshape(16,32,8,64)
        assert sorted(perm)==list(range(32)) and all(j//8==p//8 for j,p in enumerate(perm))
        idx=idx[:,perm].reshape(-1)
        back=idx.argsort().int()
        def order(t):
            return t.reshape(262144,-1).index_select(0,idx.cuda()).view_as(t)
        relative=((raw[4].cpu().flatten().long()-1)%64+1).to(raw[4].dtype).cuda()
        return order(raw[0]),order(raw[1]),order(raw[2]),back.cuda(),order(relative)
    plain=indices(list(range(32)))
    sorted_order=indices(perm)
    def get_control(n,cluster):
        values=[]
        for h in range(4):
            if cluster:
                a=[n[perm[8*h+2*i]] for i in range(4)] if isinstance(n,list) else [n]*4
                if isinstance(n,list):
                    assert all(a[i]==n[perm[8*h+2*i+1]] for i in range(4))
                values.append((1<<20)+sum(x<<(5*i) for i,x in enumerate(a)))
            else:
                values.append(n)
        return torch.cat((capture["config"][:8],torch.tensor(values,dtype=torch.float32,device=q.device)))
    calls={}
    check={}
    baseline={}
    probes=[]
    for n in (0,4,16):
        probes.extend([(f"base{n}",raw,n),(f"pair{n}",plain,n),(f"sort{n}",sorted_order,n)])
    probes.append(("risk",sorted_order,caps))
    target=None
    for name,args,n in probes:
        cfg=get_control(n,args is not raw)
        def launch(args=args,ctrl=cfg):
            nonlocal control
            control=ctrl
            mat(args)
        calls[name]=launch
        sentinel=0x7fc13579
        for what in ("num","den","peak"):
            capture[what].view(torch.int32).fill_(sentinel)
        launch()
        guard(args,frozen=True)
        assert all(not bool((capture[w].cpu().view(torch.int32)==sentinel).any()) for w in ("num","den","peak"))
        inv=args[3].long().cpu().flatten()
        num=capture["num"].cpu().view(-1,128).index_select(0,inv)
        mass=capture["den"].cpu().view(-1,1).index_select(0,inv)
        logical=(num/mass).bfloat16()
        if name.startswith("base"):
            baseline=dict(num=num,den=mass,flags=flags.cpu(),output=logical)
            if name=="base0":
                target=logical.float()
        record={k:bool(torch.equal(x,baseline[k])) for k,x in
                [("num",num),("den",mass),("flags",flags.cpu()),("output",logical)]}
        if name!="risk" and not all(record[k] for k in ("num","den","output")):
            for what,x in [("num",num),("den",mass)]:
                d=x.float()-baseline[what].float()
                record[what+"_diff"]=[float(d.abs().max()),int((d!=0).sum()),float(d.norm()/baseline[what].norm())]
        record["bad"]=int((flags.cpu()!=0).sum())
        record["l2_to_fp"]=float((logical.float()-target).norm()/target.norm())
        print("HEAD_TEST",layer,name,record,flush=True)
        check[name]=record
    for name,d in check.items():
        if name!="risk":
            assert d["num"] and d["den"] and d["output"],(layer,name,d)
    timed=measure(calls)
    print("HEAD_SPEED",layer,{k:round(v["ms"],4) for k,v in timed.items()},flush=True)
    return dict(context=ctx,checks=check,timing=timed)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cases",nargs="+",type=int,default=[144,191])
    p.add_argument("--folder",type=Path,default=Path("/input"))
    p.add_argument("--plan",type=Path,default=Path("pair_plan.json"))
    p.add_argument("--out",type=Path,default=Path("group_probe.json"))
    args=p.parse_args()
    setup()
    plan=json.loads(args.plan.read_bytes())
    kernel=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    result=dict(sha=hashlib.sha256(kernel.blob).hexdigest(),rows={})
    for i in args.cases:
        result["rows"][i]=test(kernel,args.folder/f"tail-layer-{i}.pt",plan["caps"][i%48],plan["permutation"][i%48])
        args.out.write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
