"""A/B test the same 256x128 causal mask with and without the SDNN pipeline.

The marked kernel changes a comment and its Python name only. The explicit
option pair instead shares one unmodified Python function. All data and tensor
dimensions are independent of the production model. No patched compiler.
"""
import hashlib
import inspect
import json
from pathlib import Path
import os

import torch
import triton
import triton.language as tl
import vllm_xpu._C  # noqa



@triton.jit
def simple(Loc,Result):
    q=tl.arange(0,128)
    k=tl.arange(0,256)
    pos=tl.load(Loc+q)
    mask=(k[:,None]<=pos[None,:]).to(tl.float32)
    tl.store(Result+k[:,None]*128+q[None,:],mask)


@triton.jit
def marked(Loc,Result):
    # Used by a subsequent tl.dot
    q=tl.arange(0,128)
    k=tl.arange(0,256)
    pos=tl.load(Loc+q)
    mask=(k[:,None]<=pos[None,:]).to(tl.float32)
    tl.store(Result+k[:,None]*128+q[None,:],mask)


@triton.jit
def points(Keys,Loc,Result,MODE:tl.constexpr):
    q=tl.arange(0,128)
    k=tl.arange(0,256)
    pos=tl.load(Loc+q)
    x=tl.load(Keys+k)
    if MODE==0:
        value=(x[:,None]<=pos[None,:]).to(tl.float32)
    elif MODE==1:
        value=tl.broadcast_to(k[:,None],(256,128)).to(tl.float32)
    elif MODE==2:
        value=tl.broadcast_to(pos[None,:],(256,128)).to(tl.float32)
    elif MODE==3:
        value=(k[:,None]-pos[None,:]).to(tl.float32)
    elif MODE==4:
        value=(x[:,None]-pos[None,:]).to(tl.float32)
    elif MODE==5:
        value=(x[:,None].to(tl.float32)<=pos[None,:].to(tl.float32)).to(tl.float32)
    elif MODE==6:
        value=tl.broadcast_to(x[:,None],(256,128)).to(tl.float32)
    else:
        value=tl.minimum(tl.maximum(1.+pos.to(tl.float32)[None,:]-x.to(tl.float32)[:,None],0.),1.)
    tl.store(Result+k[:,None]*128+q[None,:],value)


def record(compiled,name):
    # Keep this repro standalone. The protected image and device configuration
    # are supplied by the launcher. Archive only lengths and digests in Git.
    info={}
    for k,block in compiled.asm.items():
        if isinstance(block,str):
            block=block.encode()
        if not isinstance(block,bytes) or not block:
            continue
        Path(f"{name}.{k}").write_bytes(block)
        info[k]=[len(block),hashlib.sha256(block).hexdigest()]
        if k!="elf":
            continue
        for f in Path(os.environ["TRITON_CACHE_DIR"]).glob("*/*.elf"):
            a=f.with_suffix(".asm")
            if not a.exists() or f.stat().st_size!=len(block) or f.read_bytes()!=block:
                continue
            asm=a.read_bytes()
            info["s"]=[len(asm),hashlib.sha256(asm).hexdigest()]
            Path(f"{name}.s").write_bytes(asm)
            break
    return info


def run(fn,name,policy,entry,mode=-1):
    opts=dict(enable_fp_fusion=False,num_stages=1)
    if policy is not None:
        opts.update(is_sdnn=policy)
    keys=torch.arange(256,dtype=torch.int32)
    q=torch.arange(128,dtype=torch.int32)
    pos=q.cuda()
    out=torch.full((256,128),torch.nan,device="cuda")
    args=(pos,out) if mode<0 else (keys.cuda(),pos,out,mode)
    grid=(1,)
    def launch():
        out.fill_(torch.nan)
        fn[grid](*args,**opts)
        return out.cpu()
    try:
        compiled=fn.warmup(*args,grid=grid,**opts)
    except Exception as exc:
        print("SELECT_ERROR",name,type(exc).__name__,flush=True)
        entry["error"]=type(exc).__name__
        return
    entry["requested"]=policy
    entry["route"]=compiled.metadata.is_sdnn
    entry["ir"]=record(compiled,"selection-"+name)
    entry["observations"]=[]
    for kind,shape in [("even",q*2),("empty",q*0-1),("full",q*0+255),("odd",255-q*2)]:
        pos.copy_(shape)
        correct=(keys[:,None]<=shape[None,:]).float()
        if mode in (1,6):
            correct=keys[:,None].expand(256,128).float()
        if mode==2:
            correct=shape[None,:].expand(256,128).float()
        if mode in (3,4):
            correct=(keys[:,None]-shape[None,:]).float()
        a=launch()
        item=dict(arm=kind,stable=torch.equal(launch(),a),n=a.numel(),
                  mismatched=int((correct!=a).sum()),written=int(torch.isfinite(a).sum()),
                  expected=hashlib.sha256(correct.numpy().tobytes()).hexdigest(),
                  got=hashlib.sha256(a.numpy().tobytes()).hexdigest())
        if torch.isfinite(a).all():
            item.update(totals=[int(a.sum()),int(correct.sum())],prefix=a[:4,:4].int().tolist())
        entry["observations"].append(item)
    print("SELECT",name,entry["route"],[t["mismatched"] for t in entry["observations"]],flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    import triton.compiler.compiler as cl
    import triton.backends.xpu.compiler as cx
    report=dict(board=hashlib.sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                fingerprint=[hashlib.sha256(Path(inspect.getfile(z)).read_bytes()).hexdigest()
                             for z in (cl,cx)],decision=os.environ["TRITONXPU_PER_OP_DECISION"],cases={})
    for fn,name,policy,mode in [(simple,"default",None,-1),(simple,"off",False,-1),
                                (simple,"on",True,-1),(marked,"comment",None,-1),
                                (marked,"comment_off",False,-1)]+[
            (points,f"mode{m}_{s}",bool(s),m) for m in range(8) for s in (0,1)]:
        run(fn,name,policy,report["cases"].setdefault(name,{}),mode)
        Path("selection.json").write_text(json.dumps(report,allow_nan=False))
