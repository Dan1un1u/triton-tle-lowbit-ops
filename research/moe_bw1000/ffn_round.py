"""M22. Prove reciprocal equivalence on the entire finite BF16 activation grid."""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl
from bench_five import paired
from ffn_isa import inspect
import ffn_ops as ops
from moe_next import binary_id
import moe_replay


@triton.jit
def _bf(v,FAST:tl.constexpr):
    if FAST:
        bits=v.to(tl.uint32,bitcast=True)
        upper=(bits+32767+((bits>>16)&1))>>16
        return upper.to(tl.uint16).to(tl.bfloat16,bitcast=True)
    else:
        return v.to(tl.bfloat16)


@triton.jit
def _inv(g,T,STYLE:tl.constexpr):
    if STYLE>=12:
        # M77. The power-of-two offset commutes with the correctly rounded
        # add for finite outputs. The exceptional underflow interval is tested
        # exhaustively, never assumed to satisfy the transformed correction.
        e=tl.exp(-g)
        if STYLE==16:
            factor=0.25
        else:
            factor=5.421010862427522e-20
        den=tl.fma(e,factor,factor)
        raw=tl.inline_asm_elementwise("v_rcp_f32 $0, $1",constraints="=v,v",args=[den],
                                       dtype=tl.float32,is_pure=True,pack=1)
        seed=raw*factor
        if STYLE==12 or STYLE==13:
            # Same correction, issue the original denominator in parallel.
            err=tl.fma(-seed,1.+e,1.)
        else:
            # Independent roundings of the residual and the seed can overlap.
            err=tl.fma(-raw,den,1.)
        z=tl.fma(err,seed,seed)
        if STYLE==13 or STYLE==15:
            return tl.where(seed==0.,0.,z)
        return tl.maximum(z,0.)
    elif STYLE==4:
        index=g.to(tl.uint32,bitcast=True)>>16
        return tl.load(T+index.to(tl.int32))
    else:
        d=1.0+tl.exp(-g)
        if STYLE==0:
            return 1.0/d
        else:
            original=d
            if STYLE==3 or STYLE==8 or STYLE==9:
                # All finite d are >= 1. Keep the reciprocal normal, including
                # for very negative BF16 gates, then undo this exact power of two.
                d=d*5.421010862427522e-20
            a=tl.inline_asm_elementwise("v_rcp_f32 $0, $1",constraints="=v,v",args=[d],
                                        dtype=tl.float32,is_pure=True,pack=1)
            if STYLE==1:
                return a
            else:
                if STYLE==8 or STYLE==9:
                    # Undo the scale on the *seed*. The final FMA then rounds
                    # directly on the result grid, including the subnormal tail.
                    a=a*5.421010862427522e-20
                    d=original
                z=tl.fma(tl.fma(-a,d,1.),a,a)
                if STYLE==3:
                    z=z*5.421010862427522e-20
                if STYLE==9 or STYLE==10:
                    # exp(+large) == inf. maxNum maps its 0*inf NaN to zero.
                    return tl.maximum(z,0.)
                if STYLE==11:
                    # The only exceptional interval on the S296 BF16 domain.
                    # Compare against an exact full-grid inverse, never a model LUT.
                    idx=g.to(tl.uint32,bitcast=True)>>16
                    return tl.load(T+idx.to(tl.int32),mask=g<=-87.,other=tl.maximum(z,0.))
                return tl.where(a==0.,0.,z)


@triton.jit
def _grid(Y,T,STYLE:tl.constexpr):
    i=tl.program_id(0)*256+tl.arange(0,256)
    g=(i<<16).to(tl.float32,bitcast=True)
    tl.store(Y+i,_inv(g,T,STYLE))


@triton.jit
def _test_round(X,A,B):
    i=tl.program_id(0)*256+tl.arange(0,256)
    v=tl.load(X+i)
    tl.store(A+i,_bf(v,False))
    tl.store(B+i,_bf(v,True))


def exhaustive(report,extra=()):
    tab=torch.empty((65536,),device="cuda",dtype=torch.float32)
    x=torch.arange(65536,device="cuda",dtype=torch.int32)
    mask=((x>>7)&255)!=255
    inputs=((x[:,None]<<16)|torch.tensor([0,32767,32768,32769,65535],
                    device="cuda",dtype=torch.int32)).reshape(-1).view(torch.float32)
    a=torch.empty_like(inputs,dtype=torch.bfloat16)
    b=torch.empty_like(a)
    _test_round[(inputs.numel()//256,)](inputs,a,b,num_warps=4,enable_fp_fusion=False)
    valid=mask.repeat_interleave(5)
    err=int(((a.view(torch.int16)!=b.view(torch.int16))&valid).sum())
    report["rounding"]=dict(compared=int(valid.sum()),mismatch=err)
    assert err==0
    configs=report["inverse"]={}
    for mode in (0,1,2,3,4,8,9,10,11,*extra):
        dest=tab if not mode else torch.empty_like(tab)
        # Use distinct input/output storage. For mode zero the input table is unused.
        _grid[(256,)](dest,x if mode==0 else tab,mode,num_warps=4,enable_fp_fusion=False)
        bad=(dest.view(torch.int32)!=tab.view(torch.int32))&mask
        loc=x[bad]
        diff=loc.numel()
        configs[mode]=dict(tested=int(mask.sum()),mismatch=diff,
              first_codes=loc[:24].tolist(),ref_bits=tab[bad][:24].view(torch.int32).tolist())
        print("inverse finite grid",mode,diff,loc[:8].tolist(),flush=True)
    assert configs[4]["mismatch"]==0
    return tab


@triton.jit
def _panel(X,W,XS,WS,Ends,Tiles,Owner,Order,T,Z,FAST:tl.constexpr,INV:tl.constexpr,
           PACKET:tl.constexpr=False):
    pos=tl.program_id(0)
    tile=pos//12
    col=pos%12
    word=tl.load(Owner+tile)
    if PACKET:
        e=tl.where(word>0,(word>>16)&127,128)
    else:
        e=word
    if e<128:
        if PACKET:
            base=word&65535
            stop=base+(word>>23)
        else:
            start=tl.load(Ends+e-1,e>0,0)
            stop=tl.load(Ends+e)
            first=tl.load(Tiles+e-1,e>0,0)
            base=start+(tile-first)*128
        row=base+tl.arange(0,128)
        src=tl.load(Order+row,row<stop,0).to(tl.int32)//8
        j=tl.arange(0,128)
        c=col//2*256+col%2*64+j//64*128+j%64
        k=tl.arange(0,64)
        px=X+src[:,None]*2048+k[None,:]
        pw=W+e*(1536*2048)+((c//16)*(16*2048)+c%16*64)[None,:]+k[:,None]
        a=tl.zeros((128,128),tl.int32)
        for u in range(0,2048,64):
            a=tl.dot(tl.load(px+u),tl.load(pw+u*16),a,out_dtype=tl.int32)
        if INV==6:
            # Traffic diagnostic only. Keep every INT32 accumulator live through
            # one combining instruction and the same half-width global store.
            ia,ib=tl.split(tl.trans(tl.reshape(a,(128,2,64)),(0,2,1)))
            z=(ia^ib).to(tl.uint16).to(tl.bfloat16,bitcast=True)
        else:
            sx=tl.load(XS+src)
            sw=tl.load(WS+e*1536+c)
            y=_bf(a.to(tl.float32)*sx[:,None]*sw[None,:],FAST).to(tl.float32)
            g,h=tl.split(tl.trans(tl.reshape(y,(128,2,64)),(0,2,1)))
            if INV==5:
                z=_bf(g*h,FAST)   # No sigmoid. Never a deployment branch.
            else:
                z=_bf(g*h*_inv(g,T,INV),FAST)
        tl.store(Z+row[:,None]*768+col*64+tl.arange(0,64)[None,:],z,row[:,None]<stop)


def gate(d,meta,table,mode,record=None,packet=False):
    if mode<0: return ops.gate(d,meta,record)
    y=torch.empty((65536,768),device=d["x"].device,dtype=torch.bfloat16)
    k=_panel[(ops.TILES*12,)](d["x"],d["w"],d["xs"],d["ws"],*meta,d["order"],table,y,
                mode!=0,max(mode-1,0),packet,num_warps=4,num_stages=2,enable_fp_fusion=False)
    if record is not None: record["gate"]=k
    return y


def trial(paths,r,args,load,oracle,check):
    r.update(diagnostic=True,meaning="P16N and S296 INT32 dot. Only BF16 epilogue and sigmoid reciprocal vary.")
    def save(): Path("ffn-round.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    table=exhaustive(r)
    modes={"s296":-1,"clone":0,"finite":1,"rcp":2,"newton":3,"guard":4,"table":5}
    if args.repair:
        modes={"s296":-1,"newton":3,"seed":9,"seed_max":10,"max":11,"tail":12}
    save()
    for path in paths:
        d=load(path)
        meta=ops.maps(d["counts"])
        ref=oracle(d)
        stats=dict(site=d["call"],errors={},checks={})
        base=ops.gate(d,meta)
        assert torch.isfinite(base).all()
        valid={}
        def full(v):
            inv=ops.invert(d["order"])
            h=gate(d,ops.maps(d["counts"]),table,v)
            c,s=ops.encode(h)
            y=ops.down(c,s,d["dw"],d["dws"],ops.maps(d["counts"]))
            return c,s,y,ops.merge(y,d["weights"],inv,d["factor"])
        for name,mode in modes.items():
            log={}
            val=gate(d,meta,table,mode,log)
            k=log["gate"]
            code=binary_id(k)
            if mode<0: assert code==r["reference"]["gate"]
            assert r["binaries"].setdefault(name,code)==code
            if code["sha256"] not in r["isa"]: r["isa"][code["sha256"]]=inspect(k)
            err=stats["errors"][name]=dict(diff=int((val!=base).sum()),l2=moe_replay.l2(val,base))
            z=stats["checks"][name]=check(d,ref,full(mode))
            if z["ok"] and err["l2"]<.01: valid[name]=mode
            if name in ("clone","finite","table","s296"): assert not err["diff"] and z["exact"]
            print("round check",d["call"],name,err,z["code_diff"],flush=True)
        del ref,val
        for part in ("gate","chain"):
            def call(mode): return gate(d,meta,table,mode) if part=="gate" else full(mode)[-1]
            tag={k:lambda u=v:call(u) for k,v in valid.items()}
            stats[part],out=paired(tag,rounds=r["rounds"],burst=args.burst)
            for name,v in out.items():
                if not stats["errors"][name]["diff"]:
                    assert torch.equal(v,base if part=="gate" else d["out"])
            print("round",part,d["call"],stats[part]["median_us"],flush=True)
            del out
        r["tests"].append(stats)
        save()
    r.update(verified=True)
    save()
