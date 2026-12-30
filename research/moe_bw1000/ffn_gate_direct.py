"""M208. Compile paired Gate variants for a real device-graph study only.

The 32/64-row expert tails and the row-quantizer remain unchanged in each
pair. Neither physical weights nor the Decode inputs are repacked.
"""
from copy import copy
from functools import lru_cache
from pathlib import Path
import re
import time

import torch
import triton
import triton.language as tl

from ffn_round import _bf,_inv
from ffn_compiler_ab import code_hash
from ffn_issue_live import GRID,OPTIONS,digest
from ffn_gate_transport import lower


@triton.jit
def _columns(c, mode:tl.constexpr):
    if mode == 0:
        return c
    elif mode == 1:
        return (c//16)*16 + (c%4)*4 + ((c//4)%4)
    elif mode == 2:
        return (c//128)*128 + ((c//16)%4)*32 + (c%4)*8 + ((c//64)%2)*4 + ((c//4)%4)
    else:
        return (c//128)*128 + (c%4)*32 + ((c//16)%4)*8 + ((c//64)%2)*4 + ((c//4)%4)


@triton.jit
def _reorder(y, size:tl.constexpr, mode:tl.constexpr):
    if mode == 0:
        return y
    elif mode == 1:
        return tl.reshape(tl.trans(tl.reshape(y,(size,8,4,4)),(0,1,3,2)),(size,128))
    elif mode == 2:
        return tl.reshape(tl.trans(tl.reshape(y,(size,2,4,4,4)),(0,2,4,1,3)),(size,128))
    else:
        return tl.reshape(tl.trans(tl.reshape(y,(size,2,4,4,4)),(0,4,2,1,3)),(size,128))


@triton.jit
def _full(X,W,S,U,O,Y,t,j,M:tl.constexpr,mode:tl.constexpr):
    i=tl.arange(0,M)
    row=(t&65535)+i
    e=(t>>16)&127
    valid=i<(t>>23)
    idx=tl.load(O+row,valid,0).to(tl.int32)//8
    c=tl.arange(0,256)
    col=j*256+_columns(c,mode)
    k=tl.arange(0,64)
    x=X+idx[:,None]*2112+k[None,:]
    w=W+e*1536*2048+((col//16)*32768+(col%16)*64)[None,:]+k[:,None]
    a=tl.zeros((M,256),tl.int32)
    for offset in range(0,2048,64):
        a=tl.dot(tl.load(x+offset),tl.load(w+offset*16),a,out_dtype=tl.int32)
    sx=tl.load(S+idx)
    scale=tl.load(U+e*1536+col)
    b=_bf(a.to(tl.float32)*sx[:,None]*scale[None,:],True)
    g,h=tl.split(tl.trans(tl.reshape(b,(M,2,128)),(0,2,1)))
    z=g.to(tl.float32)
    y=_bf(z*h.to(tl.float32)*_inv(z,S,8),True)
    t0=_reorder(y,M,mode)
    tl.store(Y+row[:,None]*768+j*128+tl.arange(0,128)[None,:],t0,valid[:,None])


@triton.jit
def _permute(X,W,S,U,O,Packet,Y,mode:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//6)
    j=pid%6
    if (t>>23)>0:
        if (t>>23)>64:
            _full(X,W,S,U,O,Y,t,j,128,mode)
        elif (t>>23)<=32:
            _full(X,W,S,U,O,Y,t,j,32,0)
        else:
            _full(X,W,S,U,O,Y,t,j,64,0)


def counts(asm):
    def lines(op):
        return len(re.findall(r"^\s*"+op,asm,re.M))
    def fixed(key):
        s,=re.findall(r"; "+key+r": (\d+)",asm)
        return int(s)
    return dict(mmac=lines("v_mmac_i32_16x16x32_i8"),reads=lines("ds_read"),
                writes=lines("ds_write"),barriers=lines("s_barrier"),
                stores=lines("buffer_store"),scratch=fixed("ScratchSize"),
                vgpr=fixed("NumVgprs"),occupancy=fixed("Occupancy"))


@lru_cache(maxsize=16)
def compile_pair(k,scheme,down=False):
    from triton.compiler.compiler import make_backend
    assert not torch.cuda.is_current_stream_capturing()
    m=k.metadata
    assert k.name==("_direct_down" if down else "_permute") and (m.target.backend,m.target.arch,m.target.warp_size)==("hip","gfx936",64)
    assert not getattr(m,"global_scratch_size",0)
    flags=dict(OPTIONS,sched_latency="mmac5-ds10") if down else OPTIONS
    assert all(getattr(m,key)==value for key,value in flags.items())
    before=k.asm["hsaco"]
    backend=make_backend(m.target)
    opt=backend.parse_options(flags.copy())
    t=time.perf_counter()
    text,ll,asm,elf,info=lower(k.asm["ttgir"],backend,opt,scheme,256 if down else 128)
    dt=time.perf_counter()-t
    a=counts(k.asm["amdgcn"])
    b=counts(asm)
    assert a["mmac"]==b["mmac"]==112 and a["scratch"]==b["scratch"]==0
    assert a["reads"]-b["reads"]==a["writes"]-b["writes"]==(8 if down else 4)
    assert a["barriers"]>b["barriers"]
    assert b["stores"]==((0,24,16,16) if down else (35,11,7,7))[scheme]
    assert info["shared"]==(32768 if down else 24576)
    alt=copy(k)
    alt.asm=dict(k.asm,ttgir=text,llir=ll,amdgcn=asm,hsaco=elf)
    alt.kernel=elf
    alt.hash=digest(elf)
    target=Path(("down-col-" if down else "col-")+str(scheme)+".hsaco")
    if target.exists(): assert target.read_bytes()==elf
    else:
        with target.open("xb") as fp: fp.write(elf)
    alt.metadata_group={target.name:str(target.resolve())}
    alt.module=alt.function=alt._run=None
    alt.metadata=m._replace(shared=info["shared"])
    alt.packed_metadata=backend.pack_metadata(alt.metadata)
    grid=(639*8,1,1) if down else GRID
    calls=[x[grid] for x in (k,alt)]
    assert k.kernel==k.asm["hsaco"]==before and k.n_spills==alt.n_spills==0
    meta=dict(scheme=scheme,unchanged=digest(before),direct=digest(elf),
              code=[code_hash(e) for e in (before,elf)],compile_s=dt,
              static=[a,b],shared=[m.shared,alt.metadata.shared],
              vgprs=[k.n_regs,alt.n_regs],physical_layout="P16K64",grid=list(grid))
    for h in (k,alt): h.col_receipt=meta
    return ((k,calls[0]),(alt,calls[1]))


def gate(d,packet,scheme,direct,store):
    assert d["x"].stride()==(2112,1)
    out=torch.empty((65536,768),device=d["x"].device,dtype=torch.bfloat16)
    args=(d["x"],d["w"],d["xs"],d["ws"],d["order"],packet,out,scheme)
    base=_permute.warmup(*args,grid=GRID,num_warps=8,num_stages=2,enable_fp_fusion=False)
    obj,call=compile_pair(base,scheme)[int(direct)]
    call(*args)
    if store is not None: store["gate"]=obj
    return out
