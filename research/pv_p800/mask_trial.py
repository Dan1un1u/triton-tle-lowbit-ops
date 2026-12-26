"""Keep tile coordinates, dot and reductions fixed, vary only production row masking.

Run via lab.sh with TRITON_STORE_BINARY_ONLY=0. All inputs are synthetic.
Zero scores with a unit V make valid counts, both partial sums and a second
causal moment exactly representable even in BF16. A non-zero arm checks
shortcuts relying on a degenerate numeric range. No timing in this test.
"""
import json
from hashlib import sha256
from pathlib import Path
import os

import torch
import vllm_xpu._C  # noqa
import triton
import triton.language as tl
from selection_trial import record


@triton.jit
def row_trial(Q,K,V,QS,KS,Heads,Loc,Masks,Out,Mass,Peak,
              MODE:tl.constexpr,STAGE:tl.constexpr,SPLITS:tl.constexpr):
    lane=tl.program_id(1)
    seg=tl.program_id(2)
    h=tl.load(Heads+lane).to(tl.int32)
    r=tl.arange(0,128)
    t=tl.arange(0,256)
    first=seg*256
    base=(lane*SPLITS+seg)*128
    if MODE==0:
        live=tl.load(tl.make_block_ptr(Masks+base*256,(256,128),(128,1),(0,0),(256,128),(1,0)))
    else:
        pos=tl.load(Loc+lane*128+r)
        if MODE==1:
            live=(first+t[:,None] <= (pos//32)[None,:]).to(tl.float32)
        elif MODE==2:
            live=(first+t[:,None] <= (pos>>5)[None,:]).to(tl.float32)
        elif MODE==3:
            live=((first+t[:,None])*32 <= pos[None,:]).to(tl.float32)
        elif MODE==4:
            live=(first+t[:,None] <= pos[None,:]).to(tl.float32)
        elif MODE==5:
            live=((first+t).to(tl.float32)[:,None] <= pos.to(tl.float32)[None,:]).to(tl.float32)
        elif MODE==6:
            live=(((first+t)[:,None] - pos[None,:])<=0).to(tl.float32)
        elif MODE==7:
            live=tl.trans((pos[:,None]>=(first+t)[None,:]).to(tl.float32))
        elif MODE==8:
            live=((first+t)[:,None] <= pos[None,:]).to(tl.float32)
        else:
            gap=pos.to(tl.float32)[None,:]-(first+t).to(tl.float32)[:,None]
            live=tl.minimum(tl.maximum(1.+gap,0.),1.)
    if STAGE==0:
        tl.store(tl.make_block_ptr(Out+base*256,(256,128),(128,1),(0,0),(256,128),(1,0)),live)
    elif STAGE==1:
        tl.store(Mass+base+r,tl.sum(live,axis=0))
    else:
        a=tl.load(tl.make_block_ptr(Q+lane*128*128,(128,128),(128,1),(0,0),(128,128),(1,0)))
        x=tl.load(tl.make_block_ptr(K+h*8192*128,(8192,128),(128,1),(first,0),(256,128),(1,0)))
        qs=tl.load(QS+lane*128+r)
        ks=tl.load(KS+h*8192+first+t)
        raw=tl.dot(x,tl.trans(a),out_dtype=tl.int32)
        scaled=(raw.to(tl.float32)*qs[None,:])*ks[:,None]
        score=scaled+(live-1.)*10000.
        peak=tl.max(score,axis=0)
        p=tl.exp(score-peak[None,:])*live
        tl.store(Peak+base+r,peak)
        tl.store(Mass+base+r,tl.sum(p,axis=0))
        if STAGE==3:
            v=tl.load(tl.make_block_ptr(V+h*8192*128,(8192,128),(128,1),(first,0),(256,128),(1,0)))
            mat=tl.dot(tl.trans(p.to(tl.bfloat16)),v,out_dtype=tl.float32)
            tl.store(tl.make_block_ptr(Out+base*128,(128,128),(128,1),(0,0),(128,128),(1,0)),mat)


def stats(got,want,tolerance=0.):
    good=torch.isfinite(got)
    bad=(torch.abs(got-want)>tolerance)|~good
    return dict(n=got.numel(),written=int(good.sum()),wrong=int(bad.sum()),
                l2=float((got.double()-want.double()).norm()/want.double().norm().clamp_min(1e-10)) if good.all() else None,
                peak=float((got[good]-want[good]).abs().max()) if good.any() else None)


def main():
    lanes=4
    torch.set_num_threads(4)
    torch.manual_seed(807)
    pos=torch.randint(0,8192,(lanes,128),dtype=torch.int32)
    pos[0]=torch.arange(128)*64
    pos[1]=torch.arange(128)*64+63
    pos[2]=torch.arange(128)+4001
    heads=torch.arange(lanes,dtype=torch.int32)
    loc=pos*32+heads[:,None]*8+torch.randint(0,8,pos.shape,dtype=torch.int32)
    mask=(torch.arange(8192)[None,:,None]<=pos[:,None,:]).view(lanes,32,256,128).float()
    report=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],ir={},runs={})
    ks=torch.full((lanes,8192),1/64.)
    qs=torch.full((lanes,128),1/64.)
    v=torch.ones((lanes,8192,128),dtype=torch.bfloat16)
    v[:,:,1::2]=torch.arange(8192)[None,:,None]%2
    random=torch.randint(-4,5,(lanes,128,128),dtype=torch.int8)
    k=torch.randint(-4,5,(lanes,8192,128),dtype=torch.int8)
    sources=[z.cuda() for z in [k,v,qs*160000.,ks,heads]]  # XPU3 dot scaling as in production pv_fetch_rows
    for stochastic in [0,1]:
        q=random*stochastic
        qd=q.cuda()
        ref=(k.float() @ q.float().transpose(1,2)).reshape_as(mask)/(64*64)+(mask-1.)*10000.
        peak=ref.amax(2)
        p=(ref-peak.unsqueeze(2)).exp()*mask
        mat=p.bfloat16().float().transpose(-1,-2)@v.float().view(lanes,32,256,128)
        for stage in ([0,1,2,3] if not stochastic else [3]):
            for mode in range(10):
                name=f"s{stage}m{mode}"
                key=f"{name}r{stochastic}"
                entry=report["runs"][key]={}
                shapes=[(lanes,32,256,128) if not stage else (lanes,32,128,128),peak.shape,peak.shape]
                out,mass,top=[torch.full(s,torch.nan,device="cuda") for s in shapes]
                args=(qd,*sources,(pos if mode>=4 else loc).cuda(),mask.cuda(),out,mass,top,mode,stage,32)
                opts=dict(exp_range="-72:48",isCloseMemoryAsync=True,enable_fp_fusion=False,num_stages=1)
                grid=(1,lanes,32)
                try:
                    if not stochastic:
                        compiled=row_trial.warmup(*args,grid=grid,**opts)
                        report["ir"][name]=record(compiled,name)
                        report["ir"][name]["sdnn"]=compiled.metadata.is_sdnn
                except Exception as exc:
                    entry["error"]=type(exc).__name__
                    print("MASK_FAIL",key,entry["error"],flush=True)
                    continue
                row_trial[grid](*args,**opts)
                first=[x.cpu() for x in (out,mass,top)]
                row_trial[grid](*args,**opts)
                if not stage:
                    entry["mask"]=stats(first[0],mask)
                    entry["counts"]=first[0].sum(2).int()[0,:3,:10].tolist()
                    entry["ones"]=int(first[0].sum())
                    entry["expected"]=int(mask.sum())
                    entry["flat_inner"]=int((first[0].reshape(-1,256,128)==mask.reshape(-1,128,256).transpose(1,2)).sum())
                if stage>0:
                    entry["mass"]=stats(first[1],p.sum(2),stochastic*.02)
                if stage>=2:
                    entry["peak"]=stats(first[2],peak,stochastic*.002)
                if stage==3:
                    entry["pv"]=stats(first[0],mat,stochastic*.08)
                active=[0] if not stage else [1] if stage==1 else [1,2] if stage==2 else [0,1,2]
                entry["nondeterministic"]=[a for a in active if not torch.equal(first[a],args[8+a].cpu())]
                print("MASK",key,[t["wrong"] for t in entry.values() if isinstance(t,dict)],entry["nondeterministic"],flush=True)
                Path("mask.json").write_text(json.dumps(report,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
