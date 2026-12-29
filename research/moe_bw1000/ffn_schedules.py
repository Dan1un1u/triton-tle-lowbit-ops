"""Same Triton source. Perturb the HCU back end, never the expert grid or scale."""
import hashlib
import json
from pathlib import Path

import torch
import triton
from bench_five import paired
import ffn_ops as ops
from ffn_isa import inspect
from moe_next import binary_id

KNOBS={
    "default":{},
    "occupy":{"waves_per_eu":2},
    "latency":{"sched_latency":"mmac5-ds6"},
    "latency_ds":{"sched_latency":"mmac5-ds10"},
    "legacy":{"mmac_layout_force":1},
    "interleave":{"mmac_layout_force":2},
    "transpose":{"mmac_layout_force":3},
    "both":{"mmac_layout_force":4},
    "pack":{"kpack":2},
    "once":{"num_stages":1},
    "untuned":{"sched_latency":"none"},
}


def call(d,label,meta,knobs,store=None):
    if label=="gate":
        return ops.gate(d,meta,store,knobs)
    assert label=="down"
    return ops.down(d["mid"],d["scale"],d["dw"],d["dws"],meta,store,knobs)


def packed(d,label,meta,knobs,store=None):
    """Replay M27 with one back-end change. Production sources remain frozen."""
    from ffn_round import _panel
    from ffn_output import _output
    cfg={"num_stages":2,"enable_fp_fusion":False}
    q=label=="gate"
    if not q: cfg.update(sched_latency="mmac5-ds6")
    cfg.update(knobs)
    y=torch.empty((65536,768 if q else 2048),device=d["x"].device,dtype=torch.bfloat16)
    if q:
        k=_panel[(ops.TILES*12,)](d["x"],d["w"],d["xs"],d["ws"],*meta,d["order"],
                d["xs"],y,True,9,True,num_warps=4,**cfg)
    else:
        k=_output[(ops.TILES*16,)](d["mid"],d["dw"],d["scale"],d["dws"],*meta,y,
                   False,True,False,128,0,True,num_warps=8,**cfg)
    if store is not None: store[label]=k
    return y


def study(paths,report,args,load):
    target=triton.runtime.driver.active.get_current_target()
    packet="px27" in report["arms"]
    run=packed if packet else call
    names=list(dict.fromkeys(["default",*args.compiler]))
    study=dict(complete=False,bus=report["bus"],commit=report["study"],index=report["index"],
               compiler=triton.__version__,target=str(target),knobs={n:KNOBS[n] for n in names},
               control="px27" if packet else "s296",
               binaries={},layout={},isa={},tests=[])
    print("compiler",study["compiler"],target,flush=True)
    def save():
        Path("ffn-compiler.json").write_text(json.dumps(study,allow_nan=False)+"\n")
    for path in paths:
        d=load(path)
        meta=ops.maps(d["counts"])
        ref=meta
        if packet:
            import ffn_candidate
            meta=ffn_candidate.mapped(meta,"px27")
        stats=dict(site=d["call"])
        for label in ("gate","down"):
            fns={}
            obj=study["binaries"].setdefault(label,{})
            layout=study["layout"].setdefault(label,{})
            used={}
            for name in names:
                knobs=KNOBS[name]
                code={}
                print("try",label,name,flush=True)
                y=run(d,label,meta,knobs,code)
                k=code[label]
                stamp=binary_id(k)
                if name=="default":
                    control={}
                    wanted=call(d,label,ref,{},control)
                    assert binary_id(control[label])==report["reference"][label]
                    if packet:
                        if label=="gate":
                            a=ffn_candidate.project(d,meta,"px27",control)
                        else:
                            a=ffn_candidate.restore(d["mid"],d["scale"],d["dw"],d["dws"],meta,"px27",control)
                        assert torch.equal(a.view(torch.int16),wanted.view(torch.int16))
                        del a
                    assert stamp==binary_id(control[label])
                assert torch.equal(y.view(torch.int16),wanted.view(torch.int16)), (label,name)
                digest=stamp["sha256"]
                assert obj.setdefault(name,stamp)==stamp
                if digest not in study["isa"]: study["isa"][digest]=inspect(k)
                ir=k.asm.get("ttgir","")
                layout[name]=dict(ir=hashlib.sha256(ir.encode()).hexdigest(),
                    matrix=[s.strip() for s in ir.splitlines() if s.lstrip().startswith("#") and
                           ("mmac" in s or "mfma" in s)][:5])
                if digest in used: continue
                used[digest]=name
                fns[name]=lambda tune=knobs:run(d,label,meta,tune)
            rec,vals=paired(fns,rounds=report["rounds"],burst=args.burst)
            assert all(torch.equal(v.view(torch.int16),wanted.view(torch.int16)) for v in vals.values())
            rec["identical_executable"]={k:used[v["sha256"]] for k,v in obj.items()}
            rec["bit_exact"]=True
            stats[label]=rec
            del vals,y,wanted
            print("HCU",d["call"],label,rec["median_us"],flush=True)
        study["tests"].append(stats)
        del d
        save()
    study["complete"]=True
    save()
