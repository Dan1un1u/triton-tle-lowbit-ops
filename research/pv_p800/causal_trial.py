"""Isolate one Boolean broadcast in the 128x256 production recovery shape.

The host supplies token positions. The output is 1 iff a key does not occur
later than the query. All four issues below are independent experimental
switches. Use only synthetic IDs, no model weights, and no timing.
"""
import json
import os
from hashlib import sha256
from pathlib import Path

import torch
import vllm_xpu._C  # noqa
import triton
import triton.language as tl
from mask_trial import record


@triton.jit
def admit(Locations,Result,FLAT:tl.constexpr,BLOCK:tl.constexpr,
          HEADS:tl.constexpr,TYPE:tl.constexpr):
    if FLAT:
        tile=tl.program_id(0)
        lane=tile//32
        segment=tile%32
    else:
        lane=tl.program_id(1)
        segment=tl.program_id(2)
        tile=lane*32+segment
    row=tl.arange(0,128)
    key=tl.arange(0,256)
    pos=tl.load(Locations+(lane if HEADS else tile)*128+row)
    if TYPE==0:
        mask=(key[:,None]<=pos[None,:]).to(tl.float32)
    elif TYPE==1:
        mask=(segment*256+key[:,None]<=pos[None,:]).to(tl.float32)
    elif TYPE==2:
        mask=((segment*256+key)[:,None]<=pos[None,:]).to(tl.float32)
    elif TYPE==3:
        mask=(key[:,None]<=(pos-segment*256)[None,:]).to(tl.float32)
    elif TYPE==4:
        mask=(key[:,None]+256<=pos[None,:]).to(tl.float32)
    elif TYPE==5:
        mask=((key+256)[:,None]<=pos[None,:]).to(tl.float32)
    elif TYPE==6:
        mask=(key[:,None]-(pos-segment*256)[None,:]).to(tl.float32)
    else:
        mask=((key+segment*256)[:,None]-pos[None,:]).to(tl.float32)
    if BLOCK:
        tl.store(tl.make_block_ptr(Result+tile*32768,(256,128),(128,1),(0,0),(256,128),(1,0)),mask)
    else:
        tl.store(Result+tile*32768+key[:,None]*128+row[None,:],mask)


def verify(source,expected,mode,flags,report):
    flat,block,heads,opt=flags
    label=f"m{mode}-"+"".join(str(int(v)) for v in flags)
    opts=dict(enable_fp_fusion=False,num_stages=1)
    if opt:
        opts.update(exp_range="-72:48",isCloseMemoryAsync=True)
    grid=(128,) if flat else (1,4,32)
    output=torch.full_like(expected,torch.nan,device="cuda")
    inputs=(source if heads else source[:,None,:].expand(-1,32,-1).contiguous()).cuda()
    args=(inputs,output,flat,block,heads,mode)
    item=report[label]={}
    try:
        compiled=admit.warmup(*args,grid=grid,**opts)
    except Exception as exc:
        item["error"]=type(exc).__name__
        print("ADMIT_FAIL",label,item["error"],flush=True)
        return
    item["route"]=compiled.metadata.is_sdnn
    item["ir"]=record(compiled,"admit-"+label)
    admit[grid](*args,**opts)
    x=output.cpu()
    output.fill_(torch.nan)
    admit[grid](*args,**opts)
    item.update(n=x.numel(),stable=torch.equal(x,output.cpu()),
                written=int(torch.isfinite(x).sum()),wrong=int((x!=expected).sum()),
                got=sha256(x.numpy().tobytes()).hexdigest(),
                expected=sha256(expected.numpy().tobytes()).hexdigest())
    if torch.isfinite(x).all():
        item["head"]=x.int()[0,0,:5,:5].tolist()
    print("ADMIT",label,item["wrong"],item["stable"],flush=True)


if __name__=="__main__":
    from itertools import product
    torch.set_num_threads(4)
    torch.manual_seed(807)
    ids=torch.randint(0,8192,(4,128),dtype=torch.int32)
    ids[0]=torch.arange(128)*64
    ids[1]=torch.arange(128)*64+63
    ids[2]=torch.arange(128)+4001
    report=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],cases={})
    for mode in range(8):
        key=torch.arange(256)[None,None,:,None]
        field=ids
        if mode in (1,2,3,6,7):
            key=key+torch.arange(32)[None,:,None,None]*256
        else:
            field=ids%512
            key=key+(256 if mode in (4,5) else 0)
        gap=(key-field[:,None,None,:]).expand(-1,32,-1,-1)
        ref=(gap if mode>=6 else (gap<=0)).float().contiguous()
        flags=product([False,True],repeat=4) if mode<2 else [(False,True,True,True),(True,False,False,False)]
        for combo in flags:
            verify(field,ref,mode,combo,report["cases"])
            Path("causal.json").write_text(json.dumps(report,allow_nan=False))
