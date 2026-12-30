"""M200. Match uninstrumented replay against a separate, code-identical PMC run."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as st
from flow import machine


def measured(trials, name, ref):
    runs=[t["samples_us"] for t in trials]
    assert all(t["graph_batch"]==3 and t["graph_replay_verified"] for t in trials)
    def vec(t,key):
        z=t["samples_us"][key]
        assert min(z)>0 and abs(st.median(z)-t["median_us"][key])<1e-3
        return z
    value=[st.median(vec(t,name)) for t in trials]
    def paired(a,b):
        by_site=[[x-y for x,y in zip(vec(t,a),vec(t,b),strict=True)] for t in trials]
        return dict(median_saved_us=list(map(st.median,by_site)),
                    wins=sum(v>0 for row in by_site for v in row),
                    pairs=sum(map(len,by_site)))
    # Round indices are paired within site, not independent model samples.
    z=dict(site_us=value,mean_us=st.fmean(value),from_original=paired("flag",name))
    assert len({len(r[name]) for r in runs})==1
    if ref is not None:
        z["from_two_slot"]=paired(ref,name)
        assert ref.endswith("publish8")
        for suffix in ("delay4","offset5","fold","vacant","mirror","twin","window2","emitter","both2","both4"):
            other=ref.removesuffix("publish8")+suffix
            if other in runs[0]:
                z["from_"+suffix]=paired(other,name)
    return z


def compare(timing, profile):
    lab=json.loads(timing.read_bytes())
    pmc=json.loads(profile.read_bytes())
    assert lab["verified"] and lab["diagnostic"] and lab["compile_arm"]=="p_u1"
    assert lab["control"]=="flag" and pmc["case"]==191
    assert all(pmc[k]==lab[k] for k in ("study","bus","index","device"))
    proof=lab["compilers"]
    assert proof==pmc["map_cert"]
    cases=lab["tests"]
    assert [q["site"] for q in cases]==[0,60,120,191]
    assert all(row["exact"] and row["ok"] for t in cases for row in t["checks"].values())
    worst=max(row["output_l2"] for t in cases for row in t["checks"].values())
    assert worst<.01
    hw=machine(pmc)
    ks={t["name"]:t for t in pmc["kernels"]}
    nodes={}
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    for step in ("gate","down"):
        table=nodes[step]={}
        trials=[item[step] for item in cases]
        full=[item["from_topk"] for item in cases]
        for key in trials[0]["samples_us"]:
            tag=key.removesuffix("_36k").removesuffix("_64k")
            label=step+"_"+key
            if label not in ks:
                # The earlier warp-tiling study collected only natural LDS.
                assert key.endswith("_64k") and "bank_schedule" not in proof
                continue
            node=ks[label]
            r=proof["objects"][step]["original" if tag=="flag" else tag]
            sig=proof["jit"][step]["sha256"] if tag=="flag" else r["binary"]
            assert node["code"]["sha256"]==sig and node["symbol"]==r["name"]
            assert node["threads"]==512 and node["grid"]==639*(6 if step=="gate" else 8)
            reserve=36864 if key.endswith("_36k") else r["shared"]
            assert reserve==node["lds"]==node["reported"]["lds"]
            assert r["stats"]["ScratchSize"]==node["reported"]["scr"]==0
            lim=lab["limits"][key+"_"+step][str(reserve)]
            assert lim["waves"]==lim["blocks"]*8
            base="publish8" if "publish8" in trials[0]["samples_us"] else None
            point=table[key]=dict(standalone=measured(trials,key,base),
                   code=r["code"],binary=sig,lds=reserve,residency_limit=lim,
                   counters=hw["kernels"][label])
            if key==tag:
                arm="flag" if key=="flag" else step+"_"+key
                ref=(step+"_"+base) if base else None
                point["topk_to_merge"]=measured(full,arm,ref)
    extra={}
    if "signed_inverse" in lab:
        inverse=lab["signed_inverse"]
        assert set(inverse)=={"original","guard","negative","pairmul","both"}
        assert all(t["tested"]==65280 and not t["mismatch"] for t in inverse.values())
        from ffn_hcu_signed import CASES as SINGLE
        if list(proof["bank_schedule"])==list(SINGLE):
            assert set(inverse)<=nodes["down"].keys()
            assert len({nodes["down"][k]["code"] for k in inverse if k!="original"})==1
        elif "write_gs" in nodes["gate"]:
            from ffn_hcu_hints import CASES,MODES
            from ffn_issue_live import JOINT
            from ffn_duet_live import OPTIONS_BY_KEY
            assert tuple(proof["bank_schedule"])==CASES
            for label,tab in nodes.items():
                assert tab["both4"]["code"]==(JOINT["both4"] if label=="gate" else OPTIONS_BY_KEY["only64"])[0]
                assert len({tab[k]["code"] for k in ("both4",*MODES)})==len(MODES)+1
                for k in MODES:
                    assert tab[k]["residency_limit"]==tab["both4"]["residency_limit"]
        else:
            from ffn_hcu_blend import CASES
            assert tuple(proof["bank_schedule"])==tuple(CASES)
            assert set(CASES[1:])<=nodes["gate"].keys()
            assert nodes["down"]["both4"]["code"]==nodes["down"]["window2"]["code"]
        extra["signed_inverse"]=inverse
    return dict(verified=True,diagnostic=True,source=lab["study"],bus=lab["bus"],**extra,
                fixture=lab["index"],timing_digest=digest(timing),profile_digest=digest(profile),
                code_and_compiler_equal=True,copy_calibration=hw["raw_per_MiB"],
                pmc_site=191,sites=[s["site"] for s in cases],worst_l2=worst,
                graph_burst=3,rounds=lab["rounds"],projections=nodes)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("timing","profile","output"): p.add_argument(n,type=Path)
    a=p.parse_args()
    d=compare(a.timing/"ffn-compilers.json",a.profile/"ffn-pmc.json")
    with a.output.open("x") as f: json.dump(d,f,sort_keys=True,allow_nan=False)
