"""D295. Exact dynamic O quantization repeated inside W8A8 output projection.

No new scale contract. Compare the complete graph interval to _o_rows +
the regular GEMV on the same eight captured O inputs. The HIP probes with
a different peak reduction are deliberately excluded from this experiment.
"""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl
from backends.hygon_bw1000.decode_gemv import packed_decode_gemv
from bench_five import paired
from mv_replay import read, reference
from o_rows import encode
from qkv_device import _correct, _encode
from o_replay import fingerprint


@triton.jit
def _o_dots(w,x,a):
    return tl.inline_asm_elementwise("v_dot4_i32_i8 $0, $1, $2, $3",constraints="=v,v,v,v",
        args=[w,x[None,:],a],dtype=tl.int32,is_pure=True,pack=1)


@triton.jit
def _o_direct(X,W,WS,Out,Codes,Scale,N:tl.constexpr,WORDS:tl.constexpr,EARLY:tl.constexpr):
    pid=tl.program_id(0)
    col=pid*N+tl.arange(0,N)
    addr=W.to(tl.pointer_type(tl.int32))+col[:,None]*1024+tl.arange(0,WORDS)[None,:]
    i=tl.arange(0,4096)
    value=tl.load(X+i).to(tl.float32)
    if EARLY:
        first=tl.load(addr)
    peak=tl.max(tl.abs(value),0)
    s=tl.where(peak==0.,1.,peak*(1./127.))
    if (s < 1.504632769052528e-36) | (s > 1.329227995784916e36):
        byte=_encode(value,s,True)
    else:
        inv=tl.inline_asm_elementwise("v_rcp_f32 $0, $1", constraints="=v,v",
                                      args=[s],dtype=tl.float32,is_pure=True,pack=1)
        byte=_correct(value,s,inv)
    if Codes is not None:
        if pid==0:
            tl.store(Codes+i,byte)
            tl.store(Scale,s)
    lo,hi=tl.split(tl.reshape(byte.to(tl.int32),(2048,2)))
    pair=(lo&255)|((hi&255)<<8)
    a,b=tl.split(tl.reshape(pair,(1024,2)))
    word=a|(b<<16)
    x,y=tl.split(tl.trans(tl.reshape(word,(2,512))))
    if not EARLY:
        first=tl.load(addr)
    acc=tl.zeros((N,WORDS),tl.int32)
    if WORDS==256:
        p,q=tl.split(tl.trans(tl.reshape(x,(2,256))))
        r,t=tl.split(tl.trans(tl.reshape(y,(2,256))))
        acc=_o_dots(first,p,acc)
        acc=_o_dots(tl.load(addr+256),q,acc)
        acc=_o_dots(tl.load(addr+512),r,acc)
        acc=_o_dots(tl.load(addr+768),t,acc)
    else:
        acc=_o_dots(first,x,acc)
        acc=_o_dots(tl.load(addr+512),y,acc)
    ws=tl.load(WS+col).to(tl.float32)
    tl.store(Out+col,tl.sum(acc,axis=1).to(tl.float32)*s*ws)


def issue(x,w,ws,config,variant,check=False,meta=None,*,out=None,observe=None):
    assert x.is_contiguous() and x.dtype==torch.bfloat16 and x.shape==(1,4096)
    assert w.is_contiguous() and w.dtype==torch.int8 and w.shape==(2048,4096)
    if variant is None:
        v=encode(x)
        y=packed_decode_gemv(v.codes,w,v.scales,ws,output_dtype=torch.bfloat16,**config)
        return (y,v.codes,v.scales) if check else y
    c=torch.empty_like(x,dtype=torch.int8) if check else None
    s=torch.empty(1,dtype=torch.float32,device=x.device) if check else None
    assert ws.is_contiguous() and ws.numel()==2048
    y=out if out is not None else torch.empty((1,2048),device=x.device,dtype=torch.bfloat16)
    assert y.shape==(1,2048) and y.is_contiguous() and y.dtype==torch.bfloat16 and y.device==x.device
    n,words,early,*options=variant
    waves=options[0] if options else 4
    h=_o_direct[(2048//n,)](x,w,ws,y,c,s,n,words,early,num_warps=waves,enable_fp_fusion=False)
    if observe is not None:
        observe(h)
    if meta is not None:
        meta.update(fingerprint(h))
    return (y,c,s) if check else y


def main():
    index=json.loads(Path("/cases/inputs.json").read_bytes())
    rows=[read(it) for it in index["items"] if it["tag"]=="o"]
    assert len(rows)==len(index["layers"])==8 and index["replays"]==127
    for d in rows:
        reference(d)
    labels={"split":None,"late":[8,256,False],"early":[8,256,True],
            "loads2":[8,512,True],"fewer":[16,256,True],"more":[4,256,True],
            "matched":[16,256,True,8]}
    data=[(it["raw"],it["w"],it["ws"],it["cfg"]) for it in rows]
    compiled,errors={},{}
    for k,v in labels.items():
        info={}
        issue(*data[0],v,meta=info)
        compiled[k]=info
        change=[0,0,0]
        for src,d in zip(data,rows):
            for j,(val,ref) in enumerate(zip(issue(*src,v,True),(d["y"],d["x"],d["xs"]))):
                assert val.numel()==ref.numel()
                change[j]+=int(torch.count_nonzero(val.flatten()!=ref.flatten()))
        errors[k]=change
        print(k,change,flush=True)
    methods={k:(lambda v=v:tuple(issue(*s,v) for s in data)) for k,v in labels.items()}
    times,out=paired(methods,rounds=53,burst=7)
    for k in labels:
        errors[k].append(sum(int((v!=d["y"]).sum()) for v,d in zip(out[k],rows)))
        print(k,times["median_us"][k]/8,errors[k],flush=True)
    record=dict(complete=True,layers=index["layers"],config=rows[0]["cfg"],modes=labels,
                binary_by_mode=compiled,timing=times,changes=errors)
    Path("o-direct.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
