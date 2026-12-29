"""M122. Compare physical transfers for Post RMSNorm, encode and cross-layer mix.

All mutable parameters have dedicated device buffers. The DTK graph replays
check the last output of each launch. The original joined path is separately
verified against the live PyTorch tensors, including integer codes.
"""
from bench_five import paired
from ffn_pitch import normalize
from ffn_post import inputs
from ffn_place import finish
from portable.rmsnorm import _rmsnorm
import torch


def prepare(record,d,r):
    assert d["call"]==120
    x,res,gamma,_=inputs(d)
    h=d["out"]
    residual,w=d["skip"],d["next_gamma"]
    assert h.is_contiguous() and d["inverse"].is_contiguous()
    def rms(x,b,g,ptr=None):
        y=torch.empty_like(x)
        v=torch.empty_like(x)
        c=x.new_empty((8192,2048),dtype=torch.int8)
        s=x.new_empty((8192,),dtype=torch.float32)
        k=_rmsnorm[(8192,)](x,b,g,c,s,v,y,2048,1.e-6,True,True,True,False,
                            num_warps=4,enable_fp_fusion=False)
        if ptr is not None: ptr["rms"]=k
        return y,v,(c,s)
    def code(h):
        return h.view(32,32,256,64).transpose(1,2).reshape(8192,2048)
    a,b,tail={},{},{}
    y,v,(c,s)=rms(x,res,gamma,a)
    yy,vv,(cc,ss)=normalize(x,res,gamma,2112,b)
    assert all(torch.equal(k.view(torch.uint8),l.view(torch.uint8)) for k,l in [
      (y,yy),(v,vv),(c,cc[:,:2048]),(s,ss),(c,d["x"]),(s.flatten(),d["xs"].flatten())])
    record("rms",8192,a["rms"],[x,res,gamma,torch.zeros_like(c),torch.ones_like(s),torch.zeros_like(v)],y)
    record("padded",8192,b["rms"],[x,res,gamma,torch.zeros_like(cc),torch.ones_like(s),torch.zeros_like(v)],yy)
    skip,codes,sc=finish(d["down"],"tier61",d,True,tail)
    ref_sk,ref_c,ref_s=finish(d["down"],"tier61",d,True)
    yn,vr,(cn,sn)=rms(h,residual,w)
    assert all(torch.equal(k.view(torch.uint8),l.view(torch.uint8)) for k,l in [
        (skip,ref_sk),(codes,ref_c),(sc,ref_s),(vr,skip),(cn,code(codes)),(sn,sc)])
    record("cross",8192,tail["next"],[d["down"],d["weights"],d["inverse"],residual,w,
                                      torch.zeros_like(skip),torch.ones_like(codes)],sc)
    def flat(items):
        v0,residual0,(c0,s0)=items
        return v0,residual0,c0[:,:2048],s0
    def both():
        z=finish(d["down"],"tier61",d,False)[0]
        return flat(rms(z,residual,w))
    funcs=dict(rms=lambda:flat(rms(x,res,gamma)),padded=lambda:flat(normalize(x,res,gamma,2112)),
               cross=lambda:finish(d["down"],"tier61",d,True),split=both)
    timing,got=paired(funcs,rounds=r["rounds"],burst=3)
    ref_r,ref_c,ref_s=got["cross"]
    assert torch.equal(got["split"][1],ref_r)
    assert torch.equal(got["split"][2],code(ref_c)) and torch.equal(got["split"][3],ref_s)
    assert torch.equal(got["rms"][0],y) and torch.equal(got["padded"][0],yy)
    r["edge_timing"]=dict(median_us=timing["median_us"],exact=True,rounds=r["rounds"])
    print("edge timings",r["edge_timing"],flush=True)
