"""Replay the last pre-registration BW1000 measurements entirely on CPU.

Keep matched-request interventions, independently timed operator jobs and
hypothetical per-request budgets in separate sections. Never infer a new
end-to-end speedup by adding local savings.
"""
import json
from pathlib import Path
from statistics import mean

from traffic_budget import audited
from ffn_budget import program

HERE=Path(__file__).resolve().parent/"evidence"
ENDPOINT="p_duet+cross"
METRICS=("prefill_s","decode_s","wall_s")


def times(table,entry,sites=4):
    vs=table["entries"][entry]
    assert table["sites"]==sites==len(vs["median_us"])
    assert all(0<t<10000 for t in vs["median_us"])
    value=mean(vs["median_us"])
    assert abs(value-vs["mean_of_medians_us"])<1e-8
    return value


def stage_credit(x,stage):
    assert x["n"]==16 and x["diagnostic"] and x["trace"]["separate_replay"]
    trace=x["trace"]["mean_saved_ms"]
    if "policies" in x:
        assert x["policies"]==[0,4] and x["kind"]=="schedules"
        trace=trace["total"]
    else:
        assert x["timed"]==64
    effects={}
    for metric in METRICS:
        v=x["stats"][metric]
        effect=v["effects"]["total"] if "effects" in v else v
        a,b=([v["means_ms"][str(i)] for i in x["policies"]]
             if "effects" in v else v["means_ms"])
        assert abs((a-b)-effect["saved_ms"])<1e-8
        effects[metric[:-2]]=dict(saved_ms=effect["saved_ms"],ci=effect["ci95_ms"],wins=effect["wins"])
    return dict(stage=stage,independent_trace_saved_ms=trace["prefill"][stage],paired=effects)


def exposure(d):
    base=audited(d,"m235")
    trial=json.loads((d/"m235ab.json").read_bytes())
    assert not trial["natural"] and trial["n"]==16 and trial["graph_replays"]==127
    assert trial["comparisons"][ENDPOINT]["identical_sequences"]==16
    values={key:[row["mean"][k]*1000 for k in METRICS] for key,row in trial["summary"].items()}
    return dict(fixed16_ms=values,clock_ratios=base["share"],
                stage_ms={k:v["ms"] for k,v in base["prefill"]["stage"].items()},
                decode_ms={k:v["ms"] for k,v in base["decode"].items()},
                intermediate_gib={k:z/2**30 for k,z in base["boundaries_bytes"].items()
                                  if k.endswith("_roundtrip")}),base


def endpoint(first,second,base):
    assert first["fixture"]==second["fixture"] and first["study"]==second["study"]
    assert first["bus"]==second["bus"] and first["reference"]==second["reference"]
    a,b=(z["binaries"]["p_duet"] for z in (first,second))
    assert a==base["identity"] and a.keys()==b.keys()
    assert {k for k in a if a[k]!=b[k]}=={"gate","down"}
    for data in (first,second):
        assert set(data["site_checks"])=={"0","60","120","191"}
        for site in data["site_checks"].values():
            assert site["timed_output_exact"] and site["selection_bits"]==[0]*8
            assert site["vendor"]["solution"]=="13001+23001"
            check=site["checks"]["p_duet"]
            assert check["exact"] and check["ok"] and check["gate_bits"]==65536*768
            for key in ("code_diff","scale_diff","down_diff","out_diff"):assert not check[key]
    direct=second["timing"]
    rows={}
    for label,arm in (("gate","wide_padded"),("down","panel16_group"),("moe","p_duet"),
                      ("routed","p_duet"),("scores","p_duet")):
        table=direct["vendor/runs/"+label]
        assert table["rounds"]==[23]*4 and table["control"]=="fp16"
        fp,time=times(table,"fp16"),times(table,arm)
        rows[label]=dict(arm=arm,fp16_us=fp,actual_us=time,ratio=fp/time)
    checks=list(second["site_checks"].values())
    for field in ("gate_wide_padded_l2_to_verified","down_panel16_group_l2_to_verified"):
        assert all(t["vendor"]["l2"][field]==0 for t in checks)
    def worst(metric):
        return max(t["vendor"]["l2"][metric] for t in checks)
    l2=dict(internal=max(t["checks"]["p_duet"]["output_l2"] for t in checks),
            routed=worst("routed_p_duet"),scores=worst("scores_p_duet"))
    assert all(0<=v<.01 for v in l2.values())
    parts={}
    for arm,data in (("M235",first),("M243",second)):
        clock=data["timing"]
        parts[arm]={k:times(clock["parts"],k+"_p_duet") for k in ("gate","down","encode")}
        parts[arm]["routed"]=times(clock["vendor/runs/routed"],"p_duet")
    return dict(operator_only=rows,relative_l2=l2,separate_processes_us=parts)


def launch_contrast(x,base,fixture):
    assert x["exact"] and x["worst_l2"]<.01 and x["index"]==fixture
    for role in ("gate","down","encode"):
        assert x["binaries"][role]==base["identity"][role]
    result={}
    for role,option,count,sites in (("post","four",192,4),("encode","three",192,4),("joint","four",188,3)):
        assert x["binaries"][role]==program(role)
        series=x["timing"][role]
        assert series["rounds"]==[31]*sites
        old=times(series,"normal",sites)
        new=times(series,option,sites)
        cfg=x["limits"][role]
        result[role]=dict(sites=sites,calls=count,us=[old,new],diagnostic_ms=(old-new)*count/1000,
                          static_wave_ceiling=[cfg[k]["waves_per_cu"] for k in ("normal",option)],
                          order_us=series["entries"][option]["order_saved_us"],
                          wins=series["entries"][option]["positive_pairs"])
    return result


def public_boundary(public,op):
    assert op["fixture"]==public["fixture"] and public["bus"]==op["bus"]
    table=public["public_time"]
    name="pair_stream"
    assert table["control"]=="vendor" and name not in public["diagnostic_only"]
    vendor,ours=times(table,"vendor"),times(table,name)
    case=public["public_wave"]
    assert len(case)==4 and all(site["bytes"]==288*2**20 for site in case)
    scores=[site["scores"][name] for site in case]
    assert all(s["l2_from_control"]==0 and not s["elements"] and not s["rows"] for s in scores)
    assert all(0<=s["l2"]<.01 for s in scores)
    # The quantization vs no-quantization delta is on the independently verified
    # control. The fast kernel has already been checked against that control.
    delta=[]
    for key,v in op["site_checks"].items():
        u=public["site_checks"][key]["vendor"]["l2"]
        for field in ("alg_restored","same_restored"):
            assert u[field]==v["vendor"]["l2"][field]
        delta.append(u["alg_restored"])
    assert sorted(s["l2"] for s in scores)==sorted(
        t["vendor"]["l2"]["same_restored"] for t in public["site_checks"].values())
    return dict(entry=name,fp16_us=vendor,actual_us=ours,ratio=vendor/ours,
                worst_l2=max(s["l2"] for s in scores),control_unquantized_l2_range=[min(delta),max(delta)],
                need_for_1_2_us=ours-vendor/1.2,logical_GBs=288*2**20/(1000*ours))


def snapshot(d=HERE):
    def read(key):
        return json.loads((d/(key+".json")).read_bytes())
    values,base=exposure(d)
    op=read("m243op-op")
    return dict(fixed=values,individual_contrasts={k:stage_credit(read(k),role)
        for k,role in (("m197","gate_swiglu"),("m224","down"),("m235","encode"))},
        subgraph=endpoint(read("m243base-op"),op,base),
        separate_swiglu=public_boundary(read("m244-op"),op),
        launch_estimates_only=launch_contrast(read("m246-op"),base,op["fixture"]))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep runtime assertions enabled")
    print(json.dumps(snapshot(),indent=2,allow_nan=False))
