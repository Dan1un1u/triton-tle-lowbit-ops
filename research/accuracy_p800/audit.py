"""Offline consistency checks for the redacted P800 study package.

Requires NumPy but no device, checkpoints or private prompts. Results reflect
what the recorded counters and digests establish. They cannot attest to a
remote machine without access to that machine.
"""
from pathlib import Path
import argparse
from collections import Counter
import json
import math
import statistics

import numpy as np

import confirm
import auxiliary
import decision
import resolution
import tables
import hotpot_effect
import lookup_slices
import casebook
import tempfile
import package_results
import upstream_cases
import decompose
from analyse import as_rows
from export import BINARIES
from replay_evidence import aggregate

BASE=Path(__file__).resolve().parent/"evidence"


def load(path):
    return json.loads(path.read_bytes())


def equivalent(a,b):
    if isinstance(b,dict):
        assert isinstance(a,dict) and set(a)==set(b)
        for k in a:
            equivalent(a[k],b[k])
    elif isinstance(b,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            equivalent(x,y)
    elif isinstance(b,(float,np.floating)):
        assert math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-10),(a,b)
    else:
        assert a==b,(a,b)


def verify_initial_subset(src, diag):
    """The earliest EF export is a view of the diagnosis, not another study."""
    package_results.check_files(src)
    first=load(src/"runs.json")
    assert first["same_physical_device"] and set(first["runs"])=={"ef"}
    assert first["runs"]["ef"]==load(diag/"runs.json")["runs"]["ef"]
    requests=as_rows(src/"requests.csv")
    assert len(requests)==896 and requests==[
        r for r in as_rows(diag/"requests.csv") if r["run"]=="ef"]
    forks=as_rows(src/"forks.csv")
    assert len(forks)==640 and forks==[
        row for row in as_rows(diag/"forks.csv") if
        all(row[k].split(".")[0] in ("E","F") for k in ("left","right"))]


def verify_release(folder):
    f,e=[load(folder/(name+".json")) for name in ("fixed","fp16pv")]
    assert f["same_card"] and e["same_card"]
    assert f["vllm"]=="0.20.0" and f["graph"]=="FULL_DECODE_ONLY"
    assert f["custom_loader_checks"]==48 and f["graph_replays_each"]==127
    assert f["long_calls_each"]=={"24576":96,"32768":96}
    assert f["binaries"]==BINARIES and e["program"]==BINARIES["binary"]
    assert int(e["table"])==24
    for model,stats in f["fixed"].items():
        for phase,values in stats["samples_s"].items():
            assert len(values)==9 and all(math.isfinite(x) and x>0 for x in values)
            median=statistics.median(values)
            equivalent(stats["medians_s"][phase],median)
            if model!="portable":
                equivalent(f["speedup"][model][phase],median/f["fixed"]["portable"]["medians_s"][phase])
    for arm,group in (("E",e),("F",f)):
        for q in ("144","191"):
            row=group["tail"][q]
            assert row.get("checked",row.get("elements"))==33554432 and 0<=row["l2"]<.01
            assert (row["int8_fraction"]>0)==(arm=="F")
        for layer,data in group["attention"].items():
            for length,rec in data.items():
                for kind in ("device","host"):
                    item=rec[kind]
                    times=item["ms"]
                    ratio=times["fp16"]/times["custom"]
                    equivalent(item["fp16_speedup"],ratio)
            # The harness times the full chain in a separate pass. It is
            # not an arithmetic sum of medians from four independent timers.
            if layer=="layer0":
                assert set(data)=={"8192","16384","24576","32768","aggregate"}
            else:
                assert layer=="layer47" and set(data)=={"32768","aggregate"}
    print("fixed trajectory",round(f["speedup"]["bf16"]["wall_s"],5),"x")


def verify_updated_lookup(folder,arm):
    base=load(folder/"fixed.json")
    candidate=load(folder/f"fixed_lookup_{arm}.json")
    assert candidate["binaries"]==load(folder/"interpolation_builds.json")[arm]["binaries"]
    for k in ("vllm","graph","graph_replays_each","long_calls_each","same_card",
              "custom_loader_checks","input_sha256","fixed_output_sha256"):
        assert candidate[k]==base[k]
    for ref in ("bf16","w8a8"):
        equivalent(candidate["fixed"][ref],base["fixed"][ref])
    current=candidate["fixed"]["portable"]
    for phase,values in current["samples_s"].items():
        assert len(values)==9 and all(math.isfinite(v) and v>0 for v in values)
        median=statistics.median(values)
        equivalent(current["medians_s"][phase],median)
        for ref in ("bf16","w8a8"):
            equivalent(candidate["speedup"][ref][phase],base["fixed"][ref]["medians_s"][phase]/median)
    assert len(candidate["tail"])==2
    for k,v in candidate["tail"].items():
        assert v["checked"]==33554432 and 0<=v["l2"]<.01
        assert 0<v["int8_fraction"]<1 and 0<=v["pv_algorithm_l2"]<1
    for layer,stats in candidate["attention"].items():
        assert set(stats)==set(base["attention"][layer])
        for length,item in stats.items():
            if length!="aggregate":
                assert 0<=item["l2"]<.01
            for kind in ("host","device"):
                times=item[kind]["ms"]
                equivalent(item[kind]["fp16_speedup"],times["fp16"]/times["custom"])
    print("fixed trajectory",arm,round(candidate["speedup"]["bf16"]["wall_s"],5),"x")


def verify_page_cases(source, folder):
    scans=as_rows(folder/"requests.csv")
    book=load(folder/"observations.json")
    assert book["n"]==32 and len(scans)==320
    assert load(folder/"runs.json")["same_physical_device"]
    data=decompose.load(source)
    chosen=[int(i) for i in book["cases"]]
    assert {i for i in data["E"] if data["E"][i]["correct"]!=data["F"][i]["correct"]}<=set(chosen)
    record={(int(r["case"]),r["phase"],r["arm"]):r for r in scans}
    assert len(record)==len(scans)
    checks=Counter({"correct_changed":0,"ids_changed":0,"reversed":0})
    map_slot={}
    phases=("main","rotate","rot2","rot3")
    diffs=0
    for i in chosen:
        saved=book["cases"][str(i)]
        for arm in "EF":
            old=data[arm][i]
            for off,key in enumerate((*phases,"repeat")):
                row=record[i,key,arm]
                slot=int(row["slot"])
                assert (i-off)%4==slot and row["page"]==map_slot.setdefault(slot,row["page"])
                assert row["input_sha256"]==old["input_sha256"] and int(row["replays"])==127
                assert int(row["correct"])==saved["reruns"][key][arm.lower()]
                if key in ("main","repeat"):
                    assert old["page"]==row["page"]
                    checks["same_slot_runs"]+=1
                    checks["correct_changed"]+=int(row["correct"]!=old["correct"])
                    checks["ids_changed"]+=int(row["output_sha256"]!=old["output_sha256"])
                else:
                    diffs+=int(row["correct"]!=record[i,"main",arm]["correct"])
        signed=int(data["E"][i]["correct"])-int(data["F"][i]["correct"])
        dirs=[int(record[i,k,"E"]["correct"])-int(record[i,k,"F"]["correct"]) for k in phases]
        assert dirs==saved["directions"] and signed==saved["original"]["benefit_E"]
        if signed:
            checks["initial_flips"]+=1
            checks["confirms_all"]+=int(dirs==[signed]*4)
            checks["confirms_most"]+=int(dirs.count(signed)>=3)
            checks["reversed"]+=int(-signed in dirs)
    assert len(set(map_slot.values()))==4
    assert dict(checks)==book["checks"]
    forks=[v for v in as_rows(folder/"forks.csv") if v["left"] in ("E","F")
           and v["right"].startswith(v["left"]+".rot")]
    assert len(forks)==192 and not any(int(v["first"])==0 for v in forks)
    assert all(v["page_equal"]=="False" for v in forks)
    print("rotations",len(forks),sum(int(v["by_eos"]) for v in forks),diffs)


def verify_panel(folder):
    meta=load(folder/"runs.json")
    assert meta["same_physical_device"]
    table=as_rows(folder/"requests.csv")
    assert len(table)==sum(r["n"] for r in meta["runs"].values())
    tasks=Counter()
    hashes={}
    slots={}
    for rec in table:
        trial=meta["runs"][rec["run"]]
        arm=rec["arm"]
        assert trial["vllm"]=="0.20.0" and trial["graph"]=="FULL_DECODE_ONLY"
        assert arm in trial["config"]["arms"]
        if arm in ("h","k"):
            factor=trial["vendor_factor"]
            assert all(factor[n]==v for n,v in load(BASE/"materialized.json").items())
            assert trial["methods"]["dense_probe"]=="UnquantizedLinearMethod"
        if trial["config"]["engine"]=="portable":
            assert trial["audited_layers"]==48
            assert arm not in ("r","R"), "rejected reverse interpolation"
            expected=load(BASE/"interpolation_builds.json")[arm]["binaries"] if arm=="T" else BINARIES
            assert trial["binaries"]==expected
            assert rec["table"]==("29" if arm in "FTU" else "24")
        x,y,z=(float(rec[k+"_s"]) for k in ("prefill","decode","wall"))
        assert 0<x<z and 0<y<z and x+y <= z+.0001 and math.isfinite(z)
        assert int(rec["replays"])==127 and int(rec["correct"]) in (0,1)
        key=int(rec["case"])
        slot=int(rec["slot"])
        assert int(rec["seq"])%4==slot and slot in range(4)
        assert slots.setdefault(slot,rec["page"])==rec["page"] and rec["page"]
        assert hashes.setdefault(key,rec["input_sha256"])==rec["input_sha256"]
        if rec["phase"]=="main":
            assert key%4==slot
            tasks[arm]+=1
    assert len(set(slots.values()))==4 and len(set(hashes.values()))==len(hashes)
    data=decompose.load(folder)
    assert all(tasks[k]==len(v) for k,v in data.items())
    equivalent(load(folder/"decision.json"),decision.describe(folder))
    if (folder/"attribution.json").exists():
        equivalent(load(folder/"attribution.json"),decompose.run(data))
    package_results.check_files(folder)
    equivalent(load(folder/"retrieval.json"),package_results.retrieval_check(load(folder/"fields.json"),data))
    equivalent(load(folder/"hotpot.json"),hotpot_effect.assess(load(folder/"support.json"),data))
    if set("NM") <= set(data):
        ids=load(BASE.parent/"ups.json")
        equivalent(load(folder/"upstream.json"),upstream_cases.summarize(folder,folder,ids))
    with tempfile.TemporaryDirectory() as scratch:
        generated=Path(scratch)/"cases"
        casebook.generate(folder,generated)
        assert {p.name:p.read_bytes() for p in generated.glob("*")}=={
            p.name:p.read_bytes() for p in (folder/"cases").glob("*")}
    print(folder.name,dict(sorted(tasks.items())))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release-only",action="store_true")
    args=p.parse_args()
    verify_release(BASE)
    stable=load(BASE/"stable_full.json")
    import hashlib
    kernel=BASE.parents[2]/"src/lowbit_ops/backends/kunlun_p800/prefill/compact_sparse_repair.py"
    source=kernel.read_text(encoding="utf8").replace("p.to(tl.bfloat16)","p.to(tl.float16)")
    assert stable["kernel"]==hashlib.sha256(source.encode()).hexdigest()
    assert {(v["ctx"],v["layer"]) for v in stable["checks"]}=={(8192,0),(16384,0),(24576,0),(32768,0),(32768,47)}
    assert all(x["elements"]==33554432 and x["finite"] and
               0<=x["implementation_D"]<=x["head_max"]<.01 for x in stable["checks"])
    edge=load(BASE/"endpoint.json")
    variants=load(BASE/"interpolation_builds.json")
    for name in ("R","r"):
        assert edge["oracle"]==variants[name]["files"]["benchmarks/kunlun_p800/harness/pv_rounding.py"]
    for ctx,n in (("8192",115),("16384",0)):
        t=edge["contexts"][ctx]
        c=t["counts"]
        assert t["rows"]==262144 and t["identical_input"] and t["no_repairs"]
        assert c["predicted"]==c["measured"]==c["old_bad_output"]==c["changed_outputs"]==n
        assert not any(c[k] for k in ("false_positive","false_negative","prediction_wrong_output",
                                       "changed_outside_flag","guard_predicted","guard_measured","new_bad_output"))
        assert t["l2_after"]<.01 and t["l2_before_vs_wrap_hypothesis"]<.01
        assert (t["l2_before"]>.01)==(ctx=="8192")
    failure=load(BASE/"reverse-runtime.json")
    assert failure["arm"]=="r" and failure["sample_count"]==0 and failure["status"]==719
    assert failure["binaries"]==variants["r"]["binaries"]
    assert failure["driver_task"]=="p800_critical_early_kv" and failure["pilot_boundary_verified"]
    gates=load(BASE/"interpolation-gate.json")
    assert set(gates)=={"T","r"}
    for info in gates.values():
        assert [(v["ctx"],v["layer"]) for v in info["boundary"]]==[
            (8192,0),(16384,0),(24576,0),(32768,0),(32768,47)]
        assert all(0<=v["l2"]<=v["head_max"]<.01 and v["elements"]==33554432
                   for v in info["boundary"])
    if not args.release_only:
        diag,validation=BASE/"diagnosis",BASE/"confirmation"
        verify_panel(diag)
        verify_initial_subset(BASE/"diagnostic",diag)
        assert not set("Rr")&set(decompose.load(diag))
        for code in ("T",):
            if code in decompose.load(diag):
                verify_updated_lookup(BASE,code)
        verify_page_cases(diag,BASE/"pages")
        if (BASE/"phase_sweep").exists():
            import phase_effect
            phase=phase_effect.summarize(BASE/"phase_sweep",diag)
            equivalent(load(BASE/"phase_sweep/paired.json"),phase)
            print("phase sensitivity",phase["quality"]["interaction"]["change"])
        if (BASE/"quick").exists():
            from screen import screen
            quick=screen(BASE/"quick")
            equivalent(quick,load(BASE/"quick/screen.json"))
            assert quick["count"]==48
            print("Development only",sorted(quick["scores"]))
        folder=BASE/"auxiliary"
        if folder.exists():
            device=load(folder/"devices.json")
            assert device["distinct_cards"]==4 and device["all_tail_checks"]
            for key in auxiliary.GROUPS:
                assert confirm.digest(folder/key/"runs.json")==device["sha256"][key]
            fit,qkv,native=auxiliary.summarize(folder,diag)
            equivalent(load(folder/"effects.json"),fit)
            assert (BASE.parent/"AUXILIARY.md").read_text(encoding="utf8")==auxiliary.render(fit,qkv,native)
            print("extra same-card accuracy checks",sum(x["matched"] for x in fit["bridge"].values()))
        equivalent(load(diag/"resolution.json"),resolution.plan(load(diag/"decision.json")))
        verify_panel(validation)
        equivalent(load(BASE/"lookup_slices.json"),lookup_slices.both())
        for root,fresh,name in ((diag,False,"DIAGNOSIS.md"),(validation,True,"CONFIRMATION.md")):
            assert tables.render(root,fresh)==(BASE.parent/name).read_text(encoding="utf8"),name
        equivalent(load(validation/"confirm.json"),confirm.summarize(diag,validation))
        equivalent(load(BASE/"replay"/"summary.json"),aggregate(BASE/"replay"))
    print("PASS")
