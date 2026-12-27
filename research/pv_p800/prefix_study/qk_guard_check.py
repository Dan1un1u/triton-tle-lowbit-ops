"""P800 INT8 QK control, no PV, no V, no hidden page count kernel.

Give each (page, KV head) rectangle a unique exact FP16 answer. Pre-fill the
*entire* output with -1 between single graph replays. Sentinels, disjoint
output intervals and analytically exact results distinguish missing stores,
unexpected stores and wrong arithmetic. No token IDs or model data required.
"""
from pathlib import Path
from hashlib import sha256
from argparse import ArgumentParser
import os
import json

os.environ["FLAGOS_P800_INT8_SDNN"]="1"
os.environ["XMLIR_MATMUL_FAST_MODE"]="0"

import numpy as np
import torch
import triton
import triton.language as tl
import vllm_xpu._C  # noqa
from portable.int8_dot import use_kunlun_native_int8
from quant_attention.decode_qk_reuse import qk_reuse_query_staged
from decode_live import qk_static,qk_pages
from boundary import capture


@triton.jit
def unguarded(q,k,scores,STRIDE:tl.constexpr,STEP:tl.constexpr):
    u=(tl.program_id(0)*STEP)%260
    head,part=u%4,u//4
    rows=tl.arange(0,8)
    dim=tl.arange(0,128)
    query=tl.load(q+(head*8+rows[:,None])*128+dim[None,:])
    for i in tl.static_range(4):
        pg=part*4+i
        block=tl.make_block_ptr(k+pg*STRIDE+head*128,shape=(128,128),strides=(512,1),
                                offsets=(0,0),block_shape=(128,128),order=(1,0))
        key=tl.load(block)
        acc=tl.dot(query,tl.trans(key),out_dtype=tl.int32)
        logits=acc.to(tl.float32).to(tl.float16)
        dest=tl.make_block_ptr(scores+(pg*32+head*8)*128,shape=(8,128),strides=(128,1),
                               offsets=(0,0),block_shape=(8,128),order=(1,0))
        tl.store(dest,logits)


def make():
    # 0<=K<=82, dot=1250*(1+4*page+head). Normalized SDNN output is
    # dot/160000=(1+4*page+head)/128: a binary fraction representable in FP16.
    t=torch.arange(1,1041,dtype=torch.int32).view(260,4)
    desired=t*10
    values=(desired[:,:,None]//128+(torch.arange(128)<(desired[:,:,None]%128))).to(torch.int8)
    assert torch.equal(values.int().sum(-1),desired)
    k=values.unsqueeze(1).expand(260,128,4,128).contiguous()
    q=torch.full((32,128),125,dtype=torch.int8)
    want=(t.float()/128).half().numpy().reshape(1040,1)
    assert np.array_equal(want.astype(np.float32)*128,np.arange(1,1041).reshape(-1,1))
    return q.cuda(),k.cuda(),want


def masks():
    i=np.arange(65)
    return {"full":i<65,"prefix":i<17,"mid":(i>=32)&(i<65),
            "alternating":i%2==0,"scattered":np.random.default_rng(237).permutation(65)<17,
            "empty":i<0}


def check(actual,expected,keep):
    y=actual.reshape(1040,-1)
    live=np.repeat(keep,16).reshape(-1,1)
    failures=(y!=expected)&live
    extra=(y!=-1)&~live
    lost=failures&(y==-1)
    wrong=failures&~lost
    # Examine all erroneous slots, not just one value sampled in each rectangle.
    z=y[wrong].astype(np.float32)*128
    label=(z>0)&(z<=1040)&(np.floor(z)==z)
    rows=np.flatnonzero(np.any(failures|extra,axis=1))
    return dict(bad=int(failures.sum()),untouched=int(lost.sum()),other_tag=int(label.sum()),
                other_value=int(wrong.sum()-label.sum()),extra=int(extra.sum()),rectangles=len(rows),
                nan=int(np.isnan(y).sum()),first=rows[:4].tolist(),
                digest=sha256(y.tobytes()).hexdigest())


def run(out,rounds):
    assert use_kunlun_native_int8()
    q,k,want=make()
    scores=torch.zeros((260,32,128),dtype=torch.float16,device="cuda")
    flags=torch.ones(99,dtype=torch.float32,device="cuda")
    kw=dict(enable_fp_fusion=False)
    cases={}
    def add(key,fn,guarded=True):
        cases[key]=(capture(fn),guarded)
    add("stock",lambda:qk_reuse_query_staged[(4,65)](q,k,scores,k.stride(0),4,True,True,True,num_stages=2,**kw),False)
    for stride in (1,69):
        add(f"plain_{stride}_2",lambda:unguarded[(260,)](q,k,scores,k.stride(0),stride,num_stages=2,**kw),False)
        for d in (1,2):
            add(f"static_{stride}_{d}",lambda:qk_static[(260,)](q,k,scores,flags,k.stride(0),
                                     stride,num_stages=d,**kw))
            add(f"loop_{stride}_{d}",lambda:qk_pages[(260,)](q,k,scores,flags,k.stride(0),
                                     4,stride,False,num_stages=d,**kw))
    doc=dict(repeats=rounds,board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             unit=160000,shape=[260,32,128],rows={},done=False)
    for name,mask in masks().items():
        flags[:65].copy_(torch.tensor(mask,dtype=torch.float32,device="cuda"))
        values={}
        for key,(graph,guard) in cases.items():
            if not guard and name!="full":
                continue
            trials=[]
            for _ in range(rounds):
                scores.fill_(-1.)
                graph.replay()
                cpu=scores.cpu().numpy()
                trials.append(check(cpu,want,mask))
            values[key]=trials
        doc["rows"][name]=dict(active=np.flatnonzero(mask).tolist(),trials=values)
        print("PX_GUARD",name,{k:max(x["bad"]+x["extra"] for x in arr)
                              for k,arr in values.items()},flush=True)
        out.write_text(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n")
    doc["done"]=True
    out.write_text(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    opt=ArgumentParser()
    opt.add_argument("--out",type=Path,required=True)
    opt.add_argument("--rounds",type=int,default=5)
    args=opt.parse_args()
    assert __debug__ and not args.out.exists()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.out,args.rounds)
