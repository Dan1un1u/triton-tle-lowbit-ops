"""M13. The S292 parity-preserving merge, on actual residuals and direct-panel consumers."""
import torch
import mix_norm
import moe_next
import ffn_ops as ops
from ffn_isa import inspect
from bench_five import paired


def trial(d,report,stats,args):
    if d["call"]%48==47:
        assert "next_gamma" not in d
        return
    import bw1000_qkv_closed_worker as closed
    assert d["next_gamma"].shape==(2048,) and d["skip"].shape==d["out"].shape
    handles={}
    def run(cross):
        code=torch.empty_like(d["out"],dtype=torch.int8)
        scale=torch.empty(8192,device=code.device,dtype=torch.float32)
        skip=torch.empty_like(d["out"])
        if cross:
            k=mix_norm._merged_norm[(8192,)](
                d["down"],d["weights"],d["inverse"],d["skip"],d["next_gamma"],skip,code,scale,
                d["factor"],6,True,num_warps=4,num_stages=1,enable_fp_fusion=False)
        else:
            z=ops.merge(d["down"],d["weights"],d["inverse"],d["factor"])
            k=closed._rmsnorm_direct_panel[(8192,)](
                z,d["skip"],d["next_gamma"],code,scale,skip,None,
                8192,2048,64,1.e-6,True,".cs",0,256,num_warps=4,enable_fp_fusion=False)
        assert handles.setdefault(cross,k) is k
        return skip,code,scale

    base=run(False)
    new=run(True)
    assert all(torch.equal(x,y) for x,y in zip(base,new))
    torch.cuda.synchronize()
    for k,name in ((False,"split"),(True,"rowparity")):
        artifact=moe_next.binary_id(handles[k])
        assert report.setdefault("norm",{}).setdefault(name,artifact)==artifact
        report["isa"][artifact["sha256"]]=inspect(handles[k])
    # Same per-channel contract, unpack the actual [32,32,256,64] panels.
    s,c,t=new
    sum32=d["out"].float()+d["skip"].float()
    assert torch.equal(s,sum32.bfloat16())
    unit=(sum32*torch.rsqrt(sum32.square().mean(dim=1,keepdim=True)+1.e-6)).bfloat16()
    value=(unit.float()*d["next_gamma"].float()).bfloat16().float()
    peak=value.abs().amax(dim=1,keepdim=True)
    q=(value*(127./torch.where(peak>0,peak,1.))).round().clamp(-127,127)
    x=c.view(32,32,256,64).transpose(1,2).reshape(8192,2048).float()*t[:,None]
    ref=q*(peak/127.)
    err=float(torch.linalg.vector_norm(x-ref)/torch.linalg.vector_norm(ref))
    assert 0<=err<.01,err
    times,results=paired({"split":lambda:run(False),"rowparity":lambda:run(True)},
                         rounds=report["rounds"],burst=args.burst)
    for got in results.values():
        assert all(torch.equal(x,y) for x,y in zip(base,got))
    stats["norm_boundary"]=dict(time=times,restored_l2=err,exact=True)
    print("norm",d["call"],times["median_us"],err,flush=True)
