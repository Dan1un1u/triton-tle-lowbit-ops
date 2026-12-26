"""Same 12 groups of real K640 operands. No model performance claims."""
import hashlib
import json
from pathlib import Path

import torch
import vllm_xpu._C  # noqa
from launch_sdnn import SdnnKernel
from check_mixed_stripes_k512 import measure
from pv_rounding import fast_weights
from probe_tile import err, N, ROWS, K, C

LABELS=("fused","on_chip","gm","grouped","unit")


def inputs(idx):
    f=torch.load(Path("/states/order2/live-tensors")/f"tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(f[key] for key in ("q","k","v","qs","ks"))
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    rows=layout[torch.argsort(f["inverse"].long().flatten())].view(-1,64)
    q=q.reshape(-1,128).float()
    qs=qs.flatten()
    centers=f["center"].view(-1,64).float()
    pv=[]
    vv=[]
    gains=[]
    for j in range(N):
        h=j%4
        g=(j*31+3)%128
        loc=((g//8)*4+h)*64+(g%8)*8+j%8
        a=rows[loc]
        assert (a//65536==h).all()
        first=(1+j*3)*640
        cols=slice(first,first+4*640)
        assert cols.stop<=24576
        raw=q[a]@k[h,cols].float().T
        p=fast_weights(raw,qs[a,None],ks[h,None,cols],centers[loc,0],
                       torch.tensor(False),0.,torch.tensor(True))
        pv.append(p.T.reshape(4,K,ROWS))
        mult=max(1,min(127,int(112./max(1.e-5,float(v[h,256:8192].half().abs().amax())))))
        w=torch.zeros((4,K,C))
        w[:,:,:128]=v[h,cols].half().float().reshape(4,K,128)
        w[:,:,128]=1.
        vv.append((w*mult).round().clamp(-128,127).to(torch.int8))
        gains.append(mult)
    return torch.stack(pv),torch.stack(vv),torch.tensor(gains).float()


def run(idx,kernel):
    p,v,vg=inputs(idx)
    result={}
    scratch=torch.empty((N,4,ROWS,C),device="cuda",dtype=torch.float32)
    y=torch.empty((N,2,C,32),device="cuda",dtype=torch.float32)
    stats=torch.empty((N,6),device="cuda",dtype=torch.int64)
    for count in (1,2,4):
        mult=(127./p[:,:count].amax((1,2,3)).clamp_min(1.e-7)).view(N,1,1,1)
        code=(p*mult).round().clamp(0.,127.).to(torch.int8)
        scale=((vg*mult.flatten()).reciprocal()[:,None].expand(-1,4).contiguous())
        tensors=[a.cuda() for a in (code,v,scale)]
        dots=(code[:,:count].double().transpose(2,3)@v[:,:count].double())
        checked=dots[:,:,:,:129]
        assert checked.abs().max()<=640*128*127
        target=(checked*scale[:,:count,None,None].double()).sum(1)
        assert target.square().sum()>0
        ref=(p[:,:count].double().transpose(2,3)@v[:,:count,:,:129].double()).sum(1)/vg[:,None,None]
        result[count]=dict(shared_scale_l2=err(target,ref),modes={})
        rep=128//count
        def launch(mode):
            kernel(*tensors,scratch,y,stats,mode,count,rep,clusters=N,cores=8)
        variants=range(5 if count==1 else 4)
        for mode in variants:
            y.fill_(float("nan"))
            launch(mode)
            num=y.cpu().transpose(2,3).reshape(N,ROWS,C)[:,:,:129]
            actual=checked[:,0] if mode==4 else target
            diff=err(num,actual)
            mass=err(num[:,:,128],actual[:,:,128])
            assert num.isfinite().all() and diff["l2"]<.0001 and mass["l2"]<.0001,(count,mode,diff,mass)
            if mode==4:
                assert diff["different"]==0
            if mode==2:
                stored=scratch.cpu()[:,:count].reshape(N,count,2,C,32).transpose(3,4).reshape(N,count,ROWS,C)
                assert torch.equal(stored[:,:,:,:129].double(),checked)
            samples=[]
            for _ in range(6):
                launch(mode)
                t=stats.cpu()
                assert (t[:,4]==count).all() and (t[:,5]==rep).all()
                samples.append(t[:,:4].double()/128.)
            cycles=torch.cat(samples).median(0).values.tolist()
            print("COST_SPLIT",idx,count,LABELS[mode],cycles,diff["l2"],mass["l2"],flush=True)
            result[count]["modes"][LABELS[mode]]=dict(dot=diff,mass=mass,
                  cycles=dict(zip(("mac","gm_roundtrip","restore","whole"),cycles)))
        graph=measure({LABELS[m]:(lambda m=m:launch(m)) for m in variants})
        for key,row in graph.items():
            result[count]["modes"][key]["graph"]=row
    return result


if __name__=="__main__":
    torch.set_num_threads(4)
    op=SdnnKernel("partial_path","partial_path.xpubin")
    report={"kernel":hashlib.sha256(op.blob).hexdigest(),"layers":{}}
    for idx in (144,191):
        report["layers"][idx]=run(idx,op)
        Path("partial.json").write_text(json.dumps(report,allow_nan=False)+"\n")
