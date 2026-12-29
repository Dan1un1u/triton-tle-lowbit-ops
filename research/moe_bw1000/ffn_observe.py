"""M114. Compare measured intervals inside CTA brackets with controlled residency.

Contains two independent diagnostics. The actual compiled code has only its
unused dynamic LDS varied. A recompiled observer uses one device-wide clock
sample per side of the CTA body. Neither is used to time model requests.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl
from bench_five import paired
from ffn_isa import inspect
from ffn_residency import Program,once
from ffn_recipe import PITCH,DW,DOWN_PAIR
from ffn_shared_dw import LAYOUTS
from ffn_dw_live import pack_checked
from ffn_candidate import project,mapped,restore
from ffn_width import _wide
from ffn_quarter_dw import _store4
from ffn_scaled import _store4_pair
from ffn_intervals import population
import ffn_ops as ops
from moe_next import binary_id


@triton.jit
def _clock(pid):
    return tl.inline_asm_elementwise("s_memrealtime $0\ns_waitcnt lgkmcnt(0)",
            constraints="=s,v",args=[pid],dtype=tl.int64,is_pure=False,pack=1)


@triton.jit
def _observe(X,W,S,U,O,T,Y,B,E,P:tl.constexpr,Stride:tl.constexpr,Gate:tl.constexpr,
             Pair:tl.constexpr):
    pid=tl.program_id(0)
    beg=_clock(pid)
    tl.debug_barrier()
    if Gate:
        _wide(X,W,S,U,O,T,Y,True,False,64,True,Stride)
    elif Pair>=0:
        tl.static_assert(P==16)
        _store4_pair(X,W,S,U,T,Y,Pair)
    else:
        _store4(X,W,S,U,T,Y,P,64)
    tl.debug_barrier()
    end=_clock(pid)
    tl.store(B+pid,beg)
    tl.store(E+pid,end)


def sample(kind,d,arm,packet,output,base,inputs,args,r):
    gate=kind=="gate"
    parts=6 if gate else 8
    n=639*parts
    mode=DW[arm]
    observed=[d["x"],d["w"],d["xs"],d["ws"]] if gate else [d["mid"],d["dw"],d["scale"],d["dws"]]
    observed.extend((d["order"],packet))
    survey=once(base,n,inputs,[output],[36],args,r["rounds"])
    begin,end=[packet.new_zeros(n,dtype=torch.int64) for _ in range(2)]
    obs=torch.empty_like(output)
    opts={} if gate else dict(sched_latency="mmac5-ds10")
    h=_observe[(n,)](*observed,obs,begin,end,LAYOUTS[mode][0],int(arm not in PITCH),gate,
                     -1 if gate else DOWN_PAIR.get(arm,-1),
                     num_warps=8,num_stages=2,enable_fp_fusion=False,**opts)
    assert torch.equal(obs.view(torch.int16),output.view(torch.int16))
    assert h.metadata.shared==base.metadata.shared==32768
    k=binary_id(base)
    info=inspect(h)
    real=inspect(base)
    assert info["limit"]==real["limit"]==dict(blocks_per_cu=2,waves_per_cu=16)
    assert info["spills"]==real["spills"]==0 and info["waves"]==real["waves"]==8
    assert h.asm["amdgcn"].count("s_memrealtime")==2
    r.setdefault("objects",{}).setdefault(kind,dict(control=real,observer=info))
    assert r["objects"][kind]==dict(control=real,observer=info)
    mod=Program(h,n,observed,[output,begin,end])
    try:
        trials={str(lds):mod.launch(lds) for lds in (32768,36864)}
        def replay_check(old,new):
            if new.dtype==torch.int64:
                # These two outputs are device timestamps, not activation
                # tensors. A replay must refresh *every* CTA's timestamp.
                return (new.shape==old.shape==(n,) and old.dtype==new.dtype and
                        bool(((old>0)&(new>old)).all()))
            assert new.dtype==old.dtype==output.dtype and new.shape==old.shape==output.shape
            return (torch.equal(old.view(torch.int16),new.view(torch.int16)) and
                    torch.equal(new.view(torch.int16),output.view(torch.int16)))
        compiled,got=paired(trials,rounds=r["rounds"],burst=args.burst,graph_check=replay_check)
        samples={tag:[] for tag in trials}
        for _ in range(7):
            for tag,fn in trials.items():
                value,b,e=got[tag] if not samples[tag] else fn()
                assert torch.equal(value.view(torch.int16),output.view(torch.int16))
                cap=mod.limits[tag]["blocks"]
                samples[tag].append(population(b.tolist(),e.tolist(),packet.tolist(),parts,8,
                                              r["device"]["multi_processor_count"],cap))
        print(kind,k["sha256"][:10],survey["median_us"],compiled["median_us"],
              [q[0].get("mean_equivalent_waves") for q in samples.values()],flush=True)
        return dict(actual=survey,instrumented=compiled,limits=mod.limits,brackets=samples)
    finally:
        mod.close()


def study(paths,r,args,load):
    arm=args.bracket
    assert arm in DW
    r.update(diagnostic=True,arm=arm,meaning="CTA timer and identical-code LDS perturbation")
    for path in paths:
        d=load(path)
        control=ops.gate(d,ops.maps(d["counts"]))
        st={}
        if arm in PITCH:
            from ffn_pitch_live import prepare
            d=prepare(d,arm,st)
        data=dict(d,dw=pack_checked(d["dw"],DW[arm]))
        meta=mapped(ops.maps(d["counts"]),arm)
        pkt=meta[2]
        assert pkt.numel()==639 and pkt.is_contiguous()
        h=project(data,meta,arm,st)
        y=restore(data["mid"],data["scale"],data["dw"],data["dws"],meta,arm,st)
        assert torch.equal(h.view(torch.int16),control.view(torch.int16))
        assert torch.equal(y.view(torch.int16),d["down"].view(torch.int16))
        entry={"site":d["call"]}
        for name,v,fields in (("gate",h,("x","w","xs","ws","order")),("down",y,("mid","dw","scale","dws"))):
            entry[name]=sample(name,data,arm,pkt,v,st[name],[data[k] for k in fields]+[pkt],args,r)
        r["tests"].append(entry)
        Path("ffn-bracket.json").write_text(json.dumps(r,allow_nan=False))
    r.update(verified=True)
    Path("ffn-bracket.json").write_text(json.dumps(r,allow_nan=False))
