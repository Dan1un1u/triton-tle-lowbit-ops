"""Summarize raw C8 NPU traces. Do not time an inference with the profiler on."""
import argparse
import collections
import csv
from decimal import Decimal
import json
from pathlib import Path
from statistics import median

SAMPLED = (9,57,105)
CONTEXTS = (16384,24576,32768)


def load_csv(folder):
    path, = folder.rglob("kernel_details.csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    base = min(Decimal(x["Start Time(us)"].strip()) for x in records)
    return sorted((float(Decimal(x["Start Time(us)"].strip())-base),
                   float(x["Duration(us)"]),x["Name"],x["Stream ID"]) for x in records)


def category(n):
    if n.startswith("hcom_"):
        return "TP"
    if n.startswith("FusedInferAttentionScore"):
        return "FIA"
    if n.startswith("flagos_swiglu_band_"):
        return "SwiGLU"
    if n.startswith(("flagos_c8_fixpipe","flagos_gate_nz","gate_up_epilogue")):
        return "GateUp"
    if n.startswith(("grouped_live","prepare_and_clear","_down_tail","flagos_down_native",
                     "route_restore_", "route_scatter_peak", "apply_gain", "shifts")):
        return "Down"
    if n.startswith(("aclnnQuantMatmul","aclnnDynamicQuant")):
        return "QKV_O_quant_matmul"
    if n.startswith(("Moe","_route","aclnnCumsum","aclnnMatmul_MatMulCommon")):
        return "route_and_dense"
    if n.startswith(("flagos_qkv_vector","AddRmsNorm","RmsNorm")):
        return "residual_rms"
    if n.startswith(("flagos_norm_rope","qk_rope","fusion_center","fusion_prefix","fusion_value_","fusion_token_","qkv_to_page","write_c8","update_logical","ReshapeAndCache",
                     "_stage","prepare_epilogue","pack_rejected","prepare_rejected","token_prefill_grouped")):
        return "attention_pre_post"
    return "other"


def breakdown(rows,prefill):
    """Disjoint time on the main stream including visible HCCL and exposed SwiGLU.

    AICPU tasks need not align with the kernels they enqueue. HCCL events and
    AivKernel cover the same work, never add those together. The host can delay
    a profiled Decode replay, so report a distribution separately from events.
    """
    counts=collections.Counter()
    gross=collections.Counter()
    net=collections.Counter()
    ids=[]
    events=[]
    primary, = set(s for _,_,name,s in rows if name.startswith("FusedInferAttentionScore"))
    for start,duration,name,stream in rows:
        if name.startswith("hcom_"):
            priority=1
        elif name.startswith(("AivKernel","allreduceAicpuKernel","allgatherAicpuKernel")):
            continue
        elif stream==primary:
            priority=0
        elif name.startswith("flagos_swiglu_band_"):
            priority=2
        else:
            priority=3
        kind=category(name)
        if name=="token_prefill_carried":
            kind=str(CONTEXTS[len(ids)%3])
            ids.append(duration)
        counts[kind]+=1
        gross[kind]+=duration
        if duration>0:
            events.extend([(start,1,priority,kind),(start+duration,-1,priority,kind)])
    begin=last=min(s for s,*_ in events)
    active=collections.Counter()
    for now,delta,priority,kind in sorted(events):
        if now>last:
            k=min(active)[1] if active else "unattributed"
            net[k]+=now-last
            last=now
        key=(priority,kind)
        active[key]+=delta
        if not active[key]:
            del active[key]
    assert not active and abs(sum(net.values())-last+begin)<1
    assert len(ids)==(144 if prefill else 0)
    assert counts["FIA"]==48 and counts["TP"]==98
    if not prefill:
        assert sum(n.startswith("AivKernel") for _,_,n,_ in rows)==97
    comm=[d for _,d,n,_ in rows if n.startswith("hcom_allReduce")]
    assert len(comm)==97
    return dict(disjoint_us=dict(net),by_op_us=dict(gross),calls=dict(counts),
                visible_span_us=last-begin,allreduce_first_us=comm[0],
                allreduce_median_without_embedding_us=median(comm[1:]),
                prefill_main_us=ids)


def writer_profile(rows, prefill, candidate):
    legacy, new = (("write_c8_prefill_from_qkv","fusion_value_") if prefill
                   else ("update_logical_kv","fusion_token_"))
    selected=[(n,t) for _,t,n,_ in rows if n.startswith((legacy,new))]
    assert len(selected)==48, collections.Counter(n for n,_ in selected)
    expect=new if candidate else legacy
    assert all(name.startswith(expect) for name,_ in selected)
    return dict(names=sorted({n for n,_ in selected}), calls=len(selected),
                total_us=sum(t for _,t in selected), median_us=median(t for _,t in selected))


def report(path):
    evidence=json.loads((path/"c8-result.json").read_bytes())
    assert evidence["completed"] and evidence["pv"]["trace_only"] and not evidence["samples"]
    trace=evidence["device_trace"]
    result={"board":evidence["physical_board"],"ranks":[]}
    if evidence["pv"].get("verified_host"):
        from bridge import check_report, tag
        from quality_matrix import signature
        from score import check_cfg
        from timing import proof
        from hashlib import sha256
        check_cfg(evidence,evidence["physical_board"])
        check_report(evidence)
        assert evidence["profile_host_mode"]=="typed"
        assert evidence["trace_host_proof"]==[[0,127,127],[1,127,127]]
        calls=proof(evidence["warmups"][0],evidence["pv"],"guard",evidence["trajectory_sha256"])
        policy=signature(evidence)
        layers=len(policy["orbit"])
        assert calls==dict(mix16=3*(40-layers),pv16=3*layers,control16=24)
        assert all(len(w["hits"])==144 and len(w["reduction"]["layers"])==48 for w in evidence["trace_proof"])
        result.update(policy=tag(policy),host=evidence["trace_host_proof"],calls=calls,
            source=sha256((path/"c8-result.json").read_bytes()).hexdigest())
    for rank in (0,1):
        p,=(d for d in trace["prefill"] if d["rank"]==rank)
        part,=p["chunks"]
        assert part["tokens"]==32768
        kernels=load_csv(path/"prefill-traces"/f"rank{rank}"/"chunk1")
        item=breakdown(kernels,True)
        if result.get("policy"):
            steps={}
            for name in ("route_scatter_peak","apply_gain","route_restore_4","shifts"):
                times=[elapsed for _,elapsed,fn,_ in kernels if fn.startswith(name)]
                assert len(times)==48,(name,len(times))
                steps[name]=dict(calls=len(times),us=sum(times))
            item["ordered_steps"]=steps
        item["writer"]=writer_profile(kernels,True,evidence["pv"].get("value_writer"))
        item["event_ms"]=part["device_ms"]
        dec,=(d for d in trace["decode"] if d["rank"]==rank)
        assert len(dec["steps"])==127
        obs=[s for s in dec["steps"] if s["step"] not in SAMPLED]
        de={k:median(s[k] for s in obs if s[k] is not None) for k in (
            "device_step_ms","worker_execute_us","worker_sample_us","device_inter_step_ms")}
        de["sampled"]=[]
        for step in SAMPLED:
            kernels=load_csv(path/"traces"/"optimized"/f"rank{rank}"/f"step{step}")
            info=breakdown(kernels,False)
            info["writer"]=writer_profile(kernels,False,evidence["pv"].get("token_writer"))
            de["sampled"].append(info)
        de["median_writer_us"]=median(t["writer"]["total_us"] for t in de["sampled"])
        de["median_op_us"]={k:median(t["by_op_us"][k] for t in de["sampled"])
                            for k in de["sampled"][0]["by_op_us"]}
        result["ranks"].append(dict(rank=rank,prefill=item,decode=de))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--save",required=True,type=Path)
    args=cli.parse_args()
    result=report(args.folder)
    args.save.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    for row in result["ranks"]:
        print(row["rank"],{k:round(v/1000,2) for k,v in row["prefill"]["disjoint_us"].items()})
        print(round(row["decode"]["device_step_ms"],4),
              {k:round(v) for k,v in row["decode"]["median_op_us"].items()})
