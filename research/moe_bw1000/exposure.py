"""Reduce CTA-bracket measurements without treating them as wave counters."""
import argparse
import json
import hashlib
from pathlib import Path
from statistics import fmean,median

LDS=("32768","36864")


def resources(x):
    assert x["spills"]==0 and x["lds"]==32768 and x["waves"]==8
    assert x["limit"]==dict(blocks_per_cu=2,waves_per_cu=16)
    return {k:x[k] for k in ("sha256","name","vgprs","spills","waves","lds","limit","static")}


def bracket(samples,cap):
    assert len(samples)==7 and cap in (8,16)
    good=all(i["valid"] for i in samples)
    if not good:
        # Never silently filter a broken timer or excessive concurrency.
        return dict(valid=False,invalid=sum(not i["valid"] for i in samples),
                    observations=samples)
    a=samples[0]["ctas_per_tier"]
    count=sum(a)
    assert all(i["ctas_per_tier"]==a for i in samples)
    assert all(0<i["mean_equivalent_waves"]<=cap and i["peak_cta"]<=i["max_allowed_cta"]
               and 0<i["work_equivalent_waves"]<=i["mean_equivalent_waves"]
               and i["p10"]<=i["p50"]<=i["p90"]<=cap for i in samples)
    def tier(entry):
        sums=entry["ticks_per_tier"]
        whole=sum(sums)
        return (sum(sums[1:3])/whole,sums[0]/whole)
    return dict(valid=True,n=len(samples),ctas=count,ctas_per_tier=a,
                mean_waves=[i["mean_equivalent_waves"] for i in samples],
                mean_work_waves=[i["work_equivalent_waves"] for i in samples],
                span_ticks=[i["span_ticks"] for i in samples],
                short_cta_area_fraction=median(tier(i)[0] for i in samples),
                empty_cta_area_fraction=median(tier(i)[1] for i in samples),
                median_within_span={k:median(i[k] for i in samples) for k in ("p10","p50","p90")},
                per_sample_peaks=[i["peak_cta"] for i in samples])


def account(x,op):
    assert x["verified"] and x["diagnostic"] and x["rounds"]>=9
    assert x["index"]==op["fixture"] and x["bus"]==op["bus"]
    assert len(x["tests"])==4 and {t["site"] for t in x["tests"]}=={0,60,120,191}
    arm=x["arm"]
    result=dict(arm=arm,study=x["study"],bus=x["bus"],fixture=x["index"],rounds=x["rounds"],
        scope="Duration-weighted wave equivalents over CTA brackets, not a hardware occupancy counter.",
        reference_op=op["sha256"],components={})
    for kind in ("gate","down"):
        objects={n:resources(x["objects"][kind][n]) for n in ("control","observer")}
        match=objects["control"]["sha256"]==op["binaries"][arm][kind]["sha256"]
        assert match,(arm,kind,"different code object",objects["control"]["sha256"])
        assert objects["observer"]["static"]["s_memrealtime"]==2
        cases=[]
        for row in x["tests"]:
            q=row[kind]
            assert q["actual"]["exact"]
            us={}
            for field in ("actual","instrumented"):
                src=q[field]
                assert src["graph_replay_verified"] and min(src["median_us"].values())>0
                assert set(src["median_us"])==set(LDS)
                us[field]={k:src["median_us"][k] for k in LDS}
            assert q["limits"]==q["actual"]["limits"]=={
                l:dict(blocks=c,waves=c*8) for l,c in zip(LDS,(2,1))}
            frames={l:bracket(q["brackets"][l],cap) for l,cap in zip(LDS,(16,8))}
            cases.append(dict(site=row["site"],us=us,brackets=frames))
        points={k:{} for k in ("actual","instrumented")}
        stats=dict(objects=objects,same_object=match,cases=cases,mean_of_medians_us=points)
        for k,v in points.items():
            v.update({l:fmean(row["us"][k][l] for row in cases) for l in LDS})
        actual,probe=points["actual"],points["instrumented"]
        stats["extra_lds_percent"]=100*(actual["36864"]/actual["32768"]-1)
        stats["observer_delta_percent"]={l:100*(probe[l]/actual[l]-1) for l in LDS}
        stats["bracket_summary"]={}
        for l in LDS:
            table=[row["brackets"][l] for row in cases]
            if not all(t["valid"] for t in table):
                stats["bracket_summary"][l]={"valid":False}
                continue
            stats["bracket_summary"][l]=dict(valid=True,
                waves=fmean(median(t["mean_waves"]) for t in table),
                work_waves=fmean(median(t["mean_work_waves"]) for t in table),
                short_cta_area_fraction=fmean(t["short_cta_area_fraction"] for t in table),
                empty_cta_area_fraction=fmean(t["empty_cta_area_fraction"] for t in table))
        result["components"][kind]=stats
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("input","op","destination"): p.add_argument(name,type=Path)
    a=p.parse_args()
    raw=a.input.read_bytes()
    result=account(json.loads(raw),json.loads(a.op.read_bytes()))
    result.update(sha256=hashlib.sha256(raw).hexdigest())
    a.destination.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    for name,stats in result["components"].items():
        print(name,stats["mean_of_medians_us"],stats["bracket_summary"])
