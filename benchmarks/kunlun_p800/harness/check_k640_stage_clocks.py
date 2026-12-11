"""Collect role-level timings for the current K512 launch on three actual tails."""
import json
from pathlib import Path
import sys

import torch
import vllm_xpu._C

import cohort_plan_position64 as calibration
import compact_full as full
from check_mixed_stripes_k512 import _mixed_launch, _task_order, measure, SYMBOL, NATIVE

PHASES = {
    0: ("k_ready_wait", "score_slot_wait", "qk"),
    1: ("p_ready_wait", "v_ready_wait", "pv"),
    2: ("qk_ready_wait", "scale_exp_and_round", "causal_mask"),
    3: ("exp_ready_wait", "p_slot_wait", "p_shuffle"),
}


def stats(log, tasks):
    result = {}
    for kind, keep in (("paired",tasks<0),("single",tasks>=0)):
        section = log[keep]
        result[kind] = {}
        for role, names in PHASES.items():
            table=section[:,role,:].double()
            span=table[:,6]
            assert bool((span>0).all()) and bool((table[:,7]>0).all()), (kind,role)
            span_sum = float(span.sum())
            phases={phase:dict(
                median_cycles=float(table[:,i].median()),
                cycle_share=float(table[:,i].sum()/span_sum),
                cycles_per_step=float(table[:,i].sum()/table[:,7].sum()),
            ) for i,phase in enumerate(names)}
            assert sum(value["cycle_share"] for value in phases.values()) < 1.01, (kind,role,phases)
            result[kind][role] = dict(
                role_span_cycles=float(span.median()), steps_median=float(table[:,7].median()),
                tasks=int(keep.sum()), phases=phases,
            )
    return result


def main():
    torch.set_num_threads(6)
    calibration.USE_VISIBLE_PREFIX=True
    calibration.USE_VECTOR_BUCKETS=True
    calibration.PREFIX_SAMPLE_KEYS=64
    calibration.HISTORY_SAMPLE_KEYS=192
    calibration.PEAK_ONLY_SAMPLE_BY_CONTEXT={16384:64}
    calibration.PEAK_MASS_MULTIPLIER=4.0
    full.USE_DENSE_DENOMINATOR=True
    full.USE_CONTIGUOUS_GUARD=True
    full.SHORT_LONG_FIRST=True
    full.LONG_EXP_PRESET=True
    full.LONG_TAIL_COST_ORDER=True
    full.PV_NORMALIZE_CONTEXTS=(24576,32768)
    full.LONG_KEY_TILE_CONTEXTS = frozenset((24576, 32768))
    full.COMPACT_PREFILL_K_SCALE=True

    raw_loader=full._native_kernel
    results={}
    for layer in map(int,sys.argv[1:]):
        frame=torch.load(Path("/input")/f"tail-layer-{layer}.pt",map_location="cpu",weights_only=True)
        q,k,v,qs,ks=(frame[key].cuda() for key in ("q","k","v","qs","ks"))
        context=k.shape[1]
        assert full.key_tile(context) == 512
        tasks=_task_order(q.device,context,224)
        clocks=torch.zeros((len(tasks),4,8),device=q.device,dtype=torch.int64)
        output={}
        arms={}
        for kind in ("control","clocked"):
            out=torch.empty((8192,32,128),dtype=torch.bfloat16,device=q.device)
            flags=torch.empty((16,32),dtype=torch.int32,device=q.device)
            def load(symbol,device,kind=kind):
                if symbol!=NATIVE:
                    return raw_loader(symbol,device)
                if kind=="control":
                    handle=raw_loader("p800_history_640_depth3",device)
                    return _mixed_launch(handle,device,context,224)
                handle=raw_loader("p800_k640_stage_clocks",device)
                def call(*args,clusters,cores):
                    handle(*args,clocks,clusters=clusters,cores=cores)
                return _mixed_launch(call,device,context,224)
            full._native_kernel=load
            try:
                runner=full.build_compact(q,k,v,qs,ks,out,flags,SYMBOL)
            finally:
                full._native_kernel=raw_loader
            ready,matrix,*_=runner.stages
            operands=ready(prepare=True)
            runner(prepare=True)
            torch.cuda.synchronize()
            output[kind]=(out.cpu(),flags.cpu())
            arms[kind]=lambda matrix=matrix,operands=operands: matrix(operands)
        equal=dict(out=torch.equal(output["control"][0],output["clocked"][0]),
                   guard=torch.equal(output["control"][1],output["clocked"][1]))
        assert all(equal.values()), (layer,equal)
        measured=measure(arms)
        summary=stats(clocks.cpu(),tasks.cpu())
        results[layer]=dict(context=context,timing=measured,exact=equal,stages=summary)
        Path("k640-stage-counts.json").write_text(json.dumps(results,indent=2)+"\n")
        Path(f"k640-task-cycles-{layer}.json").write_text(json.dumps(clocks.cpu().tolist()))
        print("K512_CLOCKS",layer,context, {k:round(v["ms"],6) for k,v in measured.items()},flush=True)
        for kind,r in summary.items():
            print(kind,{key:{n:round(a["cycle_share"]*100,2) for n,a in values["phases"].items()} for key,values in r.items()},flush=True)


if __name__=="__main__":
    main()
