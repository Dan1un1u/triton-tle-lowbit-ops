"""M50. Device roof controls preserving active workgroups and dot shapes."""
import ctypes as ct
import json
from pathlib import Path
import torch
from bench_five import paired
from ffn_native import library

MODES={"repeat":(0,0),"fence":(1,0),"read":(2,0),"read_fence":(3,0),
       "read_write":(4,0),"hot":(5,0),"stream_x":(5,1),"stream_w":(5,2),"stream":(5,3)}


def host_problem(steps,n):
    # All K slices differ. Distinct CTA panels share data up to a +/- sign.
    gen=torch.Generator().manual_seed(750+n)
    a,b=torch.randint(-12,13,(2,steps,128,64),generator=gen,dtype=torch.int8)
    xa=torch.randint(0,2,(512,),generator=gen,dtype=torch.int8)*2-1
    xb=torch.randint(0,2,(128*n,),generator=gen,dtype=torch.int8)*2-1
    left=a.cuda()[None]*xa.cuda()[:,None,None,None]
    right=b.cuda()[None]*xb.cuda()[:,None,None,None]
    for x,y,h in ((left,a,xa),(right,b,xb)):
        assert x.is_contiguous()
        assert torch.equal(x[:3].cpu(),y[None]*h[:3,None,None,None])
    thread=torch.arange(256)
    row=(thread//64%2*64+thread%16)[:,None]+torch.arange(4)*16
    col=(thread//128*64+thread//16%4*4)[:,None]+(
            torch.arange(4)[:,None]*16+torch.arange(4)).flatten()
    ab0=(a[0].int()@b[0].int().T)*steps
    ab=sum((x.int()@y.int().T) for x,y in zip(a,b))
    def oracle(prod):
        return prod[row[:,:,None],col[:,None,:]].sum((1,2),dtype=torch.int32)
    v,w=map(oracle,[ab0,ab])
    q=torch.arange(512*n)
    i,j=q//n,q//(4*n)*n+q%n
    def result(tag):
        mode,mask=MODES[tag]
        one=xa[i if mask&1 else 0]*xb[j if mask&2 else 0]
        return ((v if mode<5 else w)[None]*one.reshape(-1,1)).cuda().expand(512*n,-1)
    return left,right,result


def study(r,args):
    r.update(diagnostic=True,description="synthetic lane sums, no BF16 epilogue, dense full tiles")
    lib,r["libraries"]["ffn_stages"]=library("ffn_stages")
    func=lib.ffn_stages
    func.restype=ct.c_int
    func.argtypes=[ct.c_void_p,ct.c_int]+[ct.c_void_p]*3+[ct.c_int]*3
    for n,steps in [(12,32),(16,12)]:
        lhs,rhs,truth=host_problem(steps,n)
        out={}
        ncta=512*n
        def launch(k):
            arm,mask=MODES[k]
            z=torch.empty((ncta,256),device=lhs.device,dtype=torch.int32)
            rc=func(torch.cuda.current_stream().cuda_stream,arm,lhs.data_ptr(),rhs.data_ptr(),
                    z.data_ptr(),n,steps,mask)
            if rc: raise RuntimeError((k,rc))
            return z
        for k in MODES:
            sample=launch(k)
            expected=truth(k)
            mismatch=int((sample!=expected).sum())
            print("lanes",n,k,mismatch,flush=True)
            if mismatch:
                print("lane diagnostics",sample[:3,:8].tolist(),expected[:3,:8].tolist(),
                      (sample!=launch(k)).sum().item(),flush=True)
            assert not mismatch,k
        rec,raw=paired({k:lambda a=k:launch(a) for k in MODES},rounds=r["rounds"],burst=args.burst)
        flops=2*128*128*steps*64*ncta
        byte=16384*steps*ncta
        for k,m in MODES.items():
            assert torch.equal(raw[k],truth(k)),k
            i=m[0]
            R=byte*2 if i>=2 else 32768*ncta
            W=byte if i>=4 else 16384*ncta
            us=rec["median_us"][k]
            out[k]=dict(tops=flops/1e6/us,lds_bytes=R+W,lds_TBs=(R+W)/1e6/us,
                        input_bytes=byte if i==5 else 16384*ncta,checksum_bytes=ncta*1024)
        print("M50",n,rec["median_us"],flush=True)
        r["tests"].append(dict(site=n,model_K=steps*64,useful_ops=flops,stats=out,
                             mmac=rec,checks=dict(exact=True,lanes=ncta*256)))
        del raw,lhs,rhs
    r["verified"]=True
    Path("ffn-stages.json").write_text(json.dumps(r,allow_nan=False)+"\n")
