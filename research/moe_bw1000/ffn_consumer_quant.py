"""M205. Test moving the whole-row quantizer to Down, holding P16/K64 fixed.

This lab has no inference entry. Oracle controls receive a free scale or a
pre-expanded input before the clock. Only the split-peak chain pays for
its reduction and the eight repeated applications of quantization.
"""
from pathlib import Path
import json

import torch
import triton
import triton.language as tl

from bench_five import paired
from portable.swiglu import _swiglu_round_codes
from ffn_scaled import _publish
from ffn_pitch_live import prepare
from ffn_dw_live import pack_checked
from ffn_candidate import project, mapped, restore
from ffn_native import bucket
from ffn_isa import inspect
from moe_next import binary_id
import ffn_ops as ops


@triton.jit
def _row_peak(H, S):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    col = tl.arange(0, 1024)
    val = tl.load(H + row[:, None]*768 + col[None, :], col[None, :] < 768, 0)
    step = tl.max(tl.abs(val.to(tl.float32)), axis=1) * (1.0 / 127.0)
    tl.store(S + row, step)


@triton.jit
def _tile(H, W, S, U, Y, Codes, t, col_tile, M:tl.constexpr, kind:tl.constexpr, audit:tl.constexpr):
    i = tl.arange(0, M)
    row = (t & 65535) + i
    valid = i < (t >> 23)
    read = tl.where(valid, row, t & 65535)
    e = (t >> 16) & 127
    c = col_tile * 256 + tl.arange(0, 256)
    k = tl.arange(0, 64)
    off = read[:, None] * 768 + k[None, :]
    weight = W + e*2048*768 + ((c//16)*(16*768) + (c%16)*64)[None,:] + k[:,None]
    a = tl.zeros((M, 256), tl.int32)
    step = tl.load(S + read)
    if kind == 2:
        scale = tl.where(step > 0., step, 1.)
        inv = 1.0 / scale
    for j in range(0, 768, 64):
        data = tl.load(H + off + j)
        if kind == 2:
            val = data.to(tl.float32)
            est = val * inv[:,None]
            q = tl.fma(tl.fma(-est, scale[:,None], val), inv[:,None], est)
            x = _swiglu_round_codes(q)
        else:
            x = data.to(tl.int8)
        if audit:
            # The diagnostic build is not timed. Every N-split reads the
            # same activation. Only one is allowed to expose the codes.
            tl.store(Codes + off + j, x, valid[:,None] & (col_tile == 0))
        a = tl.dot(x, tl.load(weight + j*16), a, out_dtype=tl.int32)
    w = tl.load(U + e * 2048 + c)
    _publish(Y, a, step, w, row, col_tile * 256, valid, M, 256, 1)


@triton.jit
def _consumer(H, W, S, U, Packet, Y, Codes, kind:tl.constexpr, audit:tl.constexpr):
    pid = tl.program_id(0)
    t = tl.load(Packet + pid // 8)
    if (t >> 23) > 64:
        _tile(H,W,S,U,Y,Codes,t,pid%8,128,kind,audit)
    elif (t >> 23) > 32:
        _tile(H,W,S,U,Y,Codes,t,pid%8,64,kind,audit)
    elif t > 0:
        _tile(H,W,S,U,Y,Codes,t,pid%8,32,kind,audit)


def scale_of(h, handles=None):
    s=h.new_empty((65536,),dtype=torch.float32)
    k=_row_peak[(4096,)](h,s,num_warps=4,num_stages=1,enable_fp_fusion=False)
    if handles is not None:
        handles["peak"]=k
    return s


def consume(h, w, s, u, packet, mode, handles=None, codes=None):
    assert w._ffn_panel_mode==60 and h.shape==(65536,768) and h.is_contiguous()
    assert h.dtype==(torch.int8,torch.int16,torch.bfloat16)[mode]
    out=h.new_empty((65536,2048),dtype=torch.bfloat16)
    if codes is not None:
        out.fill_(float("nan"))
        codes.fill_(-128)
    k=_consumer[(639*8,)](h,w,s,u,packet,out,codes,mode,codes is not None,
                         num_warps=8,num_stages=2,sched_latency="mmac5-ds10",enable_fp_fusion=False)
    if handles is not None:
        assert codes is None
        handles["input_"+str(mode)]=k
    return out


def study(paths, report, args, load, oracle, check):
    recipe="p_u1"  # Identical projection binaries to p_top8, starts after routing.
    report.update(diagnostic=True,stage="M205",oracle_only=["wide_codes","free_scale"],
                  callers_per_row=8,paired_windows=["down","handoff","from_topk"])
    assert args.burst==3
    for path in paths:
        d=load(path)
        a=prepare(d,recipe,{})
        a["dw"]=pack_checked(d["dw"],60)
        ref=oracle(d)
        meta=mapped(ops.maps(a["counts"]),recipe)
        ptr={}
        prod=project(a,meta,recipe,ptr)
        original,scale=ops.encode(prod,ptr)
        assert torch.equal(original,d["mid"]) and torch.equal(scale,d["scale"])
        y=restore(original,scale,a["dw"],a["dws"],meta,recipe,ptr)
        assert torch.equal(y.view(torch.int16),d["down"].view(torch.int16))
        assert torch.equal(scale_of(prod,ptr).view(torch.int32),scale.view(torch.int32))
        wide=original.to(torch.int16)
        data={"mirror":(original,0),"wide_codes":(wide,1),"free_scale":(prod,2)}
        row=dict(site=a["call"],checks={})
        def down_with(inputs,s,packet,kind,handles=None,codes=None):
            return consume(inputs,a["dw"],s,a["dws"],packet,kind,handles,codes)
        def verify(z, c, s):
            mixed=ops.merge(z,d["weights"],d["inverse"],d["factor"])
            result=check(d,ref,(c,s,z,mixed))
            assert result["ok"] and result["exact"],result
            assert torch.equal(z.view(torch.int16),y.view(torch.int16))
            assert torch.equal(mixed.view(torch.int16),d["out"].view(torch.int16))
            return result
        for name,(h,kind) in data.items():
            rec=original.new_empty(original.shape)
            value=down_with(h,scale,meta[2],kind,codes=rec)
            assert torch.equal(rec,original)
            row["checks"][name]=verify(value,rec,scale)
            assert torch.equal(down_with(h,scale,meta[2],kind,ptr).view(torch.int16),y.view(torch.int16))
            del value,rec
        down={key:lambda h=h,k=k:down_with(h,scale,meta[2],k) for key,(h,k) in data.items()}
        down["original"]=lambda:restore(original,scale,a["dw"],a["dws"],meta,recipe)
        def link(h,packet,key):
            if key=="original":
                c,s=ops.encode(h)
                return restore(c,s,a["dw"],a["dws"],(None,None,packet),recipe)
            assert key in ("free_scale","split_peak")
            s=scale if key=="free_scale" else scale_of(h)
            return down_with(h,s,packet,2)
        def chain(key):
            order,_,inv,_,_,packet=bucket(d["ids"],2)
            h=project(dict(a,order=order),(None,None,packet),recipe)
            z=link(h,packet,key)
            return ops.merge(z,d["weights"],inv,d["factor"])
        names=("original","free_scale","split_peak")
        handoff={key:lambda k=key:link(prod,meta[2],k) for key in names}
        whole={key:lambda k=key:chain(k) for key in names}
        for field,methods,want in (("down",down,y),("handoff",handoff,y),("from_topk",whole,d["out"])):
            times,actual=paired(methods,rounds=report["rounds"],burst=args.burst)
            for key,result in actual.items():
                assert torch.equal(result.view(torch.int16),want.view(torch.int16)),(field,key)
            row[field]=times
            print("M205",d["call"],field,times["median_us"],flush=True)
            del actual,result
        assert set(ptr)=={"gate","encode","down","peak","input_0","input_1","input_2"}
        code={name:binary_id(h) for name,h in ptr.items()}
        if not report["tests"]:
            report["binaries"]=code
            report["isa"]={name:inspect(h) for name,h in ptr.items()}
        assert code==report["binaries"]
        row["timed_output_exact"]=True
        report["tests"].append(row)
        del ptr,prod,wide,y,original,scale,ref,meta,methods,want,data,down,h,a,d
    report["verified"]=True
    Path("ffn-consumer.json").write_text(json.dumps(report,allow_nan=False)+"\n")
