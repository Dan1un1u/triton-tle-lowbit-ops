"""Replay the long Prefill kernel with unchanged real model operands."""
import argparse
import json
from pathlib import Path
from functools import lru_cache
from statistics import median

import torch
import vllm_xpu._C

import cohort_plan_position64 as calibration
import compact_full as full
from compact_live import _select_repairs_vectorized
from compact_sparse_repair import build as build_repair


SYMBOL="p800_compact_writeback_overlap"
NATIVE="p800_compact_exp_preset"
PROBES={f"key512-mix{count}": "p800_compact_k512_mixed_stripes"
        for count in (0, 128, 192, 224, 256)}


def _key_tiles(task, context):
    visible = context - 8192 + (task // 32) * 512 + (task % 8) * 64
    return visible // 512 + 1


@lru_cache(maxsize=16)
def _task_order(device, context, pair_count):
    # Pair shorter histories first, then place the longest estimated tasks first.
    pair_rank = sorted(range(256), key=lambda p: (_key_tiles(2*p, context), p // 16, p % 4))
    paired = set(pair_rank[:pair_count])
    entries = [(~p, 1.48 * _key_tiles(2*p, context), p) for p in paired]
    entries.extend((task, _key_tiles(task, context), task // 2)
                   for task in range(512) if task // 2 not in paired)
    covered = sorted(task for descriptor, _, _ in entries
                     for task in (range(2*(~descriptor), 2*(~descriptor)+2)
                                  if descriptor < 0 else (descriptor,)))
    assert covered == list(range(512))
    tasks = [desc for desc, _, _ in sorted(entries, key=lambda entry: (entry[1], entry[2]), reverse=True)]
    return torch.tensor(tasks, dtype=torch.int32, device=device)


def _mixed_launch(native, device, context, pair_count):
    order = _task_order(device, context, pair_count)
    tasks = order.numel()

    def launch(*args, clusters, cores):
        first = args[14]
        assert first in (0, 192, 384) and args[13] == 512
        if first >= tasks:
            return
        actual = min(clusters, tasks-first)
        values = (*args[:11], order, args[12], tasks, *args[14:])
        native(*values, clusters=actual, cores=cores)
    return launch


ROLES={
    0:("wait_last_pv","setup","writeback"),
    1:("wait_k_slot","load_k_and_scale","wait_scale_slot"),
    2:("wait_k_and_operand_slot","pack_k","unused"),
    3:("wait_score_slot","qk_issue_and_fence","wait_packed_k"),
    4:("wait_p","pv_issue_and_fence","wait_packed_v"),
    5:("wait_qk","scale_and_exp","mask"),
    6:("wait_v_slot","load_v","pack_v"),
    7:("wait_exp","shuffle_p","wait_p_slot"),
}


def measure(calls):
    graphs={}
    for name,call in calls.items():
        call()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        graph.replay()
        torch.cuda.synchronize()
        graphs[name]=graph
    samples={key:[] for key in graphs}
    order=list(graphs)
    for i in range(9):
        shift=i%len(order)
        for name in order[shift:]+order[:shift]:
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
    return {name:{"ms":median(values),"samples_ms":values} for name,values in samples.items()}


def summary(clocks):
    a=clocks.cpu()
    assert a.shape==(512,8,8) and (a[...,6:]>0).all()
    results={}
    for role,names in ROLES.items():
        counts=a[:,role]
        result={k:float(counts[:,i].double().median()) for i,k in enumerate(names) if k!="unused"}
        result["role_span"]=float(counts[:,6].double().median())
        result["median_tiles"]=float(counts[:,7].double().median())
        results[str(role)]=result
    return dict(median_cycles=results, by_task_cycles=a.tolist())


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("probe", choices=tuple(PROBES))
    cli.add_argument("layers", nargs="+",type=int)
    args=cli.parse_args()
    torch.set_num_threads(6)
    calibration.USE_VISIBLE_PREFIX=True
    calibration.USE_VECTOR_BUCKETS=True
    calibration.PREFIX_SAMPLE_KEYS=64
    calibration.HISTORY_SAMPLE_KEYS=192
    calibration.PEAK_ONLY_SAMPLE_BY_CONTEXT={16384:64}
    calibration.PEAK_MASS_MULTIPLIER=4.
    full.USE_DENSE_DENOMINATOR=True
    full.USE_CONTIGUOUS_GUARD=True
    full.SHORT_LONG_FIRST=True
    full.LONG_EXP_PRESET=True
    full.LONG_TAIL_COST_ORDER=True
    full.PV_NORMALIZE_CONTEXTS=(24576,32768)

    raw_loader=full._native_kernel
    output={}
    for layer in args.layers:
        state=torch.load(Path(f"/input/tail-layer-{layer}.pt"),weights_only=True,map_location="cpu")
        q,k,v,qs,ks=(state[key].cuda() for key in ("q","k","v","qs","ks"))
        ctx=k.size(1)
        assert ctx in (24576,32768) and q.shape==(32,8192,128)
        result={}
        clocks=torch.zeros((512,8,8),device=q.device,dtype=torch.int64)
        probes={}
        captured={}
        for label in ("control",args.probe):
            out=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
            guard=torch.empty((16,32),device=q.device,dtype=torch.int32)
            def load(symbol,device,label=label):
                if label=="control" or symbol!=NATIVE:
                    return raw_loader(symbol,device)
                handle=raw_loader(PROBES[label],device)
                return _mixed_launch(handle, device, ctx, int(label.removeprefix("key512-mix")))
            full.LONG_PROBE_TILE=512 if label != "control" else 384
            full._native_kernel=load
            try:
                compute=full.build_compact(q,k,v,qs,ks,out,guard,SYMBOL)
            finally:
                full._native_kernel=raw_loader
            ready, matrix,*_=compute.stages
            operands=ready(prepare=True)
            print("LONG_PREPARED",layer,ctx,label,flush=True)
            compute(prepare=True)
            flags=guard.cpu()
            plan=_select_repairs_vectorized(flags)
            assert sum(len(pairs) for _,pairs in plan) < 2048,(layer,label,"full fallback")
            repair=build_repair(q.contiguous(),k,v,qs,ks,128,256,512,plan,out,
                                 selected_tiles=True,packed_metadata=True) if plan else None
            def run_all(compute=compute,repair=repair):
                compute(prepare=True)
                if repair is not None:
                    repair()
            if repair is not None: repair()
            assert torch.isfinite(out).all()
            captured[label]=(out.clone(),flags.clone())
            probes[f"{label}_matrix"]=lambda matrix=matrix,operands=operands: matrix(operands)
            probes[f"{label}_prepared_to_output"]=run_all
            result[label]={"repair_tiles":sum(len(pairs) for _,pairs in plan),
                           "repair_windows":len(plan)}
        base=captured["control"]
        candidate=captured[args.probe]
        result["exact"]={"output":bool(torch.equal(base[0],candidate[0])),
                         "guard":bool(torch.equal(base[1],candidate[1]))}
        reference=base[0].float()
        value=candidate[0].float()
        result["relative_l2"] = ((reference-value).norm()/reference.norm()).item()
        assert result["relative_l2"]<.01,(layer,args.probe,result)
        result["context"]=ctx
        result["timing"]=measure(probes)
        if args.probe=="clocked":
            counts=summary(clocks)
            ticks=counts.pop("by_task_cycles")
            result["roles"]=counts
            Path(f"long-matrix-cycles-{layer}.json").write_text(json.dumps(ticks)+"\n")
        output[str(layer)]=result
        Path(f"long-matrix-{args.probe}.json").write_text(json.dumps(output,indent=2)+"\n")
        print("LONG_MATRIX_AB",json.dumps({"layer":layer,"context":ctx,"exact":result["exact"],
             "timing":{n:v["ms"] for n,v in result["timing"].items()},
             "relative_l2":result["relative_l2"],
             "roles":result.get("roles")}),flush=True)


if __name__=="__main__":
    main()

