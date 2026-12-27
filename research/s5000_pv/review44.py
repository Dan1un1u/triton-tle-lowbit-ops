"""Offline reproducibility checks. Python 3.10+ and NumPy, no accelerator.

Default requires all final evidence. --available is for work in progress only.
--resample repeats the 20,000 within-domain paired bootstrap replicates.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from contract_suite import validate as validate_suite
from prefix_cpu51 import validate as validate_prefix
from proof_chain import audit
from risk53 import analyze as risk
from stage35 import analyze, validate
from stability44 import study
from steps55 import attach,process
from decode55 import analyze as compare_decode
from joint56 import analyze as common_scan
from score57 import analyze as retrieval_score
from operator56 import compare as operator_ci
from pmcomparison63 import collect as pm_comparison
from rare64 import analyze as rare_changes
from outcomes58 import analyze as prompt_error
from summarize60 import summarize as precision_study
from replicate65 import compare as compare_generations
from transition65 import analyze as decode_transition
from domains72 import study as domain_scores
from witness_summary73 import inspect as check_witness
from stability75 import breakdown as task_stability
from held79 import analyze as held_scores
from retrieval80 import study as template_analysis
from risk81 import analyze as prompt_risk
from isolate82 import analyze as bracket_check
from single83 import archived as single_control
from geometry84 import analyze as coverage_check
from layerstat66 import analyze as layer_timing,inspect as check_layers


HERE=Path(__file__).resolve().parent
DATA=HERE/"evidence"


def load(key):
    return json.loads((DATA/(key+".json")).read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def same(a,b,at="root"):
    if type(b)==dict:
        assert set(a)==set(b),(at,set(a)^set(b))
        for k in b:
            same(a[k],b[k],at+"."+k)
    elif type(b)==list:
        assert len(a)==len(b),at
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            same(x,y,at+"."+str(i))
    elif isinstance(b,float):
        assert np.isfinite(a) and np.isclose(a,b,rtol=1.e-10,atol=1.e-9),(at,a,b)
    else:
        assert a==b,(at,a,b)


def as_json(value):
    # Audit uses int keys for layers, JSON objects have string keys.
    return json.loads(json.dumps(value,allow_nan=False))


def builds(proof):
    return [x["candidate.so"] for x in proof["builds"]]


def base():
    main=load("vab44")
    hist,guard=builds(main["proof"]),builds(main["guard"])
    assert len(set(hist+guard))==4
    for key in ("primary44","sweep44","replica44-op","pbound51","op56","op57"):
        obj=load(key)
        assert builds(obj["proof"])==hist and builds(obj["guard"])==guard
        assert {r["writer_sha256"] for r in obj["measurements"]}=={main["measurements"][0]["writer_sha256"]}
    rebuild=load("rebuild44")
    assert len(rebuild)==15 and all(v["run"]==v["rebuild"] for v in rebuild.values())
    assert set(hist+guard+[main["measurements"][0]["writer_sha256"]])<={v["run"] for v in rebuild.values()}
    assert main["proof"]["runtime"]==sha(HERE/"runtime.py")
    assert main["guard"]["path"]==sha(HERE/"float_path.py")
    for key in ("vab44","replica44-op"):
        out=load("vab44-output" if key=="vab44" else "replica44-reference")
        assert out["timing_sha256"]==sha(DATA/(key+".json"))
        assert len(out["refs"])==3
        for k,rec in out["refs"].items():
            assert rec["hashes"]==(guard if k.startswith("writer/fp-") else hist)
            assert rec["output_sha256"]==load("vab44-output")["refs"][k]["output_sha256"]
            source="post" if "/" not in k else "fp" if k.startswith("writer/fp-") else "raw"
            if key=="vab44":
                ref=load("vab44-"+source)
                assert sha(DATA/(key+"-"+source+".json"))==rec["ref_sha256"]
                assert ref["output_sha256"]==rec["output_sha256"]
                assert ref["elements"]==33554432 and ref["pytorch_l2"]<.01
    routes=load("routes44")
    assert routes["gpu"]==main["gpu"] and builds(routes["proof"])==hist
    assert (routes["layer"],routes["context"])==(47,32768)
    for key,samples in routes["raw_ms"].items():
        assert np.isclose(np.median(samples),routes["median_ms"][key],rtol=1.e-7)
    v=routes["median_ms"]
    same(operator_ci(DATA/"routes44.json"),load("pairedop56"),"operator CI")
    ratio=min(v["fp16_paged"],v["fp16_gather"],v["fp16_paged_no_meta"])/v["pv"]
    assert ratio>=1.2
    maximum=[]
    for key in ("suite44","alltest44"):
        full=load(key)
        assert builds(full["proof"]["pv"])==hist and builds(full["proof"]["fp16"])==guard
        maximum.append(validate_suite(full))
    assert max(maximum)<.01
    assert sum(r["reference"]["elements"] for r in full["cases"])==6442450944
    assert sum(r["kind"]=="pv" for r in full["cases"])==135
    stress=load("stress52")
    assert stress["calls"]==3*sum(r["per_arm"] for r in stress["rows"])==18432
    for r in stress["rows"]:
        for key,pair in (("triple",hist),("matched",guard),("double",builds(load("vab44d")["proof"]))):
            role=r["arms"][key]
            assert role["hashes"][:2]==pair and role["guard_count"]>=14
        assert r["arms"]["triple"]["reference_sha256"]==r["arms"]["double"]["reference_sha256"]
    prior=load("fault52")
    assert not prior["used_in_metrics"]
    fault=load("fault76")
    assert not fault["trial_used"] and fault["board"]==prior["board"]==2
    assert fault["previous"]["registers"]==prior["fault_registers"]
    assert fault["xid"]==prior["xid"] and fault["affected_kernel"] is None
    assert fault["current"]["fault_submissions"]==5 and fault["current"]["firmware_recovered"]
    assert [r["count"] for r in fault["raw"]]==[351,351,352] and not list(DATA.glob("rep64*.gz"))
    third=load("fault83")
    assert third["group"]=="rep76" and third["board"]==7 and third["xid"]==fault["xid"]
    assert not third["trial_used"] and third["affected_kernel"] is None
    assert third["current"]["firmware_recovered"] and third["exit_after_stop"]==137
    assert third["current"]["registers"].get("0x204")==1
    assert [(r["role"],r["count"]) for r in third["raw"]]==[("R51",745),("R44",746),("frozen",746)]
    assert not list(DATA.glob("rep76*.gz"))
    rate=load("rate54")
    assert len(rate["cases"])==4 and rate["diagnostic"]
    for row in rate["cases"]:
        for mode,lib in row["libs"].items():
            assert lib["resources"][:2]==[78,0] and lib["occupancy"]==2
            assert len(row["raw_ms"][mode])==75
            assert row["median_ms"][mode]==np.median(row["raw_ms"][mode])
        assert row["libs"]["triple.1"]["hashes"]==hist
        assert row["libs"]["fp16.1"]["hashes"]==guard
        assert row["libs"]["fp8.1"]["hashes"]==builds(load("vab44d")["proof"])
    for case in load("rep212a")["rows"]:
        r=case["arms"]["r44"]
        ref=load("ref212a-"+str(case["context"]))
        assert ref["output_sha256"]==r["output_sha256"]==case["arms"]["r37"]["output_sha256"]
        assert ref["pytorch_l2"]<.01 and r["unstable"]==0
    same(as_json(risk(DATA)),load("risk53"),"risk")
    a=(HERE/"request_ids.txt").read_text().splitlines()
    b=(HERE/"extended44.txt").read_text().splitlines()
    assert len(a)==384 and len(b)==832 and len(set(a+b))==1216
    print("Independent reference and controls OK",len(full["cases"]),"cases, peak",maximum[-1],"legacy writer L47 vs vendor",ratio)
    return hist,guard


def prefix():
    screen=load("prefix51")
    assert len(screen["cases"])==135
    assert screen["diagnostic"]==sha(HERE/"prefix51.py")==load("pbound51")["budget_calibrator"]
    assert validate_prefix(load("cpup51"),screen)<.01
    last,=[r for r in screen["cases"] if r["layer"]==47 and r["context"]==32768]
    ref=load("boundref51")
    assert ref["output_sha256"]==last["arms"]["bit1"]["digest"]
    assert ref["pytorch_l2"]<.01 and ref["prefix_budget"]
    assert all(r["arms"]["bit1"]["max_in_prefix"]<=224.01 for r in screen["cases"])


def verify_proof(name,op,ir,scan=False):
    obj=load(name)
    paths=[DATA/k for k in obj["logs"]]
    result=audit(DATA/(op+".json"),paths,DATA/(ir+".json"),scan)
    same(as_json(result),obj,name)
    assert obj["hardware_card"]==obj["op_card"],(name,"wrong hardware")
    if name=="proof-boots74":
        assert obj["n"]==6 and len(obj["orders"])==6 and set(obj["orders"].values())=={1}
        assert obj["modes"]==["candidate","previous","matched"]
    if name=="proof-twin61":
        assert obj["hardware_card"]==obj["op_card"] and obj["diagnostic_only"]
        assert obj["fp8_blocks"]==103680 and obj["layer_blocks"]==147456
    if scan:
        assert obj["summary"]["all"]["n"]==obj["n"]*192
        assert obj["summary"]["fp8"]["n"]==obj["n"]*135
        assert obj["summary"]["fp16"]["n"]==obj["n"]*57
    if "budget" in result:
        assert result["budget"]["gpu"]==sha(DATA/"prefix51.json")
        assert result["budget"]["cpu"]==sha(DATA/"cpup51.json")
    print(name,obj["n"],"prompts, board",obj["hardware_card"])


def validate_table(key,resample):
    z=load(key+"-summary")
    meta=z["metadata"]
    files={k:DATA/v["file"] for k,v in meta.items()}
    assert all(p.parent==DATA for p in files.values())
    assert not any(p.name.startswith(("same44","rep64")) for p in files.values())
    assert z["reps"]==20000 and z["seed"]==261227
    assert len({m["gpu"] for m in meta.values()})==1
    assert all(m["vllm"]=="0.28.0" and m["torch"]=="2.11.0.post2+musa5.2.0" for m in meta.values())
    assert all(m["triton"]==("3.2.0" if m["arm"]=="bf16" else "3.6.0") for m in meta.values())
    if key=="solo77":
        assert set(meta)=={"bf16","frozen","candidate"} and z["n"]==384
        assert all(v["crossover"] is None and v["warmup"]==4 for v in meta.values())
        host=load("solo77host")
        for k in host["metadata"]:
            host["metadata"][k]["file"]="solo77-"+host["metadata"][k]["file"]
        same(z,host,"server and local")
    if resample:
        same(analyze(files,z["section"],z["reps"],z["seed"]),z,key)
    else:
        for role,p in files.items():
            record,rows=validate(p,z["section"])
            assert record==meta[role]
            assert len(rows)==z["n"]
            for field,stat in z["arms"][role]["ms"].items():
                same(np.mean([row[field+"_s"]*1000 for row in rows]),stat["mean"])
    print(key,"timing and quality",z["n"],"x",len(meta))

PROOFS={
    "proof-trace44d":("vab44d","ir44d"),
    "proof-trace50":("op61","ir44"),
    "proof-times55":("op56","ir44"),
    "proof-replica44":("replica44-op","replica44-ir"),
    "proof-index52":("op61","ir44"),
    "chain44all":("op57","ir44",True),
    "proof-stage44":("primary44","ir44"),
    "proof-same52":("sweep44","ir44"),
    "proof-paired3":("replica44-op","replica44-ir"),
    "proof-adj44":("primary44","ir44"),
    "chain-extra44":("op57","ir44",True),
    "proof-extra44":("vab44","ir44"),
    "proof-model51":("pbound51","ir44"),
    "proof-twin61":("op61","ir44"),
    "proof-hold64":("op64","ir44"),
    "proof-transition65":("primary44","ir44"),
    "proof-depth65":("op61","ir44"),
    "proof-origin70":("primary44","ir44"),
    "proof-boots74":("op56","ir44"),
    "proof-solo77":("replica44-op","replica44-ir"),
    "proof-same78":("op78","ir44"),
}
TABLES=("trace50","trace44d","stage44","paired3","interim832","adj44","same52","cross44","post44","extra44","model51","hold64","origin70","solo77","same78")
CHECKS={"stable-stage44":"stage44","stable-card2":"same52","stable-post44":"stage44"}


def verify(available=False,resample=False):
    if not __debug__:
        raise RuntimeError("requires assertions")
    base()
    missing=[]
    def ready(k):
        if (DATA/(k+".json")).is_file():
            return True
        assert available,k
        missing.append(k)
        return False
    if ready("cpup51"):
        prefix()
    for name,details in PROOFS.items():
        if ready(name):
            verify_proof(name,*details)
    for name in TABLES:
        if ready(name+"-summary"):
            validate_table(name,resample)
    for name,candidate in CHECKS.items():
        if ready(name):
            expected=load(name)
            same(study(DATA,candidate,list(expected)),expected,name)
    if ready("alltest64"):
        full=load("alltest64")
        assert full["prefix_budget"]==sha(HERE/"prefix51.py")
        assert full["proof"]==load("alltest44")["proof"]
        assert sum(r["reference"]["elements"] for r in full["cases"])==6442450944
        assert len(full["cases"])==192 and validate_suite(full)<.01
        expected={(r["layer"],r["context"]):r["arms"]["bit1"]["digest"] for r in load("prefix51")["cases"]}
        assert len(expected)==135
        for row in full["cases"]:
            if row["kind"]=="pv":
                assert row["output_sha256"]==expected[row["layer"],row["context"]]
    if ready("round68"):
        probe=load("round68")
        post=load("post67")
        assert probe["source"]==sha(HERE/"post_writer68.py")
        assert probe["refined"]["codes_difference"]==probe["refined"]["div_difference"]==0
        assert probe["legacy"]["codes_difference"]==32 and probe["legacy"]["div_difference"]==81198
        assert len(probe["cases"])==len(post["cases"])==192
        assert set(probe["cases"])=={case["key"] for case in post["cases"]}
        for case in post["cases"]:
            for t,h in zip("qkv",(32,4,4)):
                d=probe["cases"][case["key"]][t]
                audit=case["input_delta"][t]
                assert d["n"]==audit["elements"]==h*8192*128
                assert d["legacy"]==audit["changed"] and audit["peak"]<=1
                assert d["native"]==d["native_scale"]==d["refined"]==d["refined_vs_native"]==0
                assert case["input_delta"][t+"_scale"]["changed"]==0
        if ready("div69") and ready("div69-image"):
            base_probe=load("div69")
            for item in (base_probe,load("div69-image")):
                assert item["gpu"]==probe["gpu"] and item["n"]==probe["n"]==278656
                assert item["source"]==sha(HERE/"round69.py")
                assert all(item[k]==base_probe[k] for k in ("values","scales","reference"))
                assert item["ir"]["ttir"]["precise_divf"]==1 and item["ir"]["llir"]["fdiv "]>0
                assert item["triton"]==("3.2.0" if item["image"] else "3.6.0")
                for arm in ("tl_div_rn","torch_musa"):
                    assert item["results"][arm]==base_probe["results"]["mcc_plain"]
            plain=base_probe["results"]["mcc_plain"]
            assert plain["max_ulp"]==2 and plain["codes_difference"]==probe["legacy"]["codes_difference"]
            assert plain["div_difference"]==probe["legacy"]["div_difference"]
            assert base_probe["results"]["mcc_rn"]["digest"]==base_probe["reference"]
    for stage in ("68","66"):
        if not ready("layerstat"+stage):
            continue
        trial=load("layers"+stage)
        assert trial["board"]==load("op56")["gpu"]
        files=["layers"+stage,"alltest44","alltest64","post67"]
        if stage=="66":
            files.append("cpu67")
        summary=load("layerstat"+stage)
        assert summary["matches_production"]==(stage=="68")
        assert load("post67")["writer"]==load("proof-stage44")["identity"]["writer"]
        if resample:
            result=layer_timing(*(DATA/(key+".json") for key in files))
            same(as_json(result),summary,"48-layer replay "+stage)
        else:
            checked=[load(k) for k in files]
            if stage=="68":
                checked.append(None)
            check_layers(*checked)
            assert sha(DATA/("layers"+stage+".json"))==summary["raw"]
    if ready("pairedop71"):
        routes=load("route71")
        same(operator_ci(DATA/"route71.json"),load("pairedop71"),"operator CI with corrected writer")
        assert routes["gpu"]==load("routes44")["gpu"]
        assert routes["post_encoder"]==sha(HERE/"post_writer68.py")
        assert routes["proof"]==load("alltest44")["proof"]["pv"]
        current=load("post67")["cases"][-1]
        assert (current["layer"],current["context"])==(47,32768)
        hashes=routes["digests"]
        assert hashes["pv"]==hashes["pv_reuse"]==current["production"]["r44"]
        assert hashes["pv_legacy"]==hashes["pv_legacy_reuse"]==current["post"]["r44"]
    if ready("counters63"):
        same(pm_comparison(DATA),load("counters63"),"MPC FP8 schedules")
    if ready("moments60"):
        same(as_json(precision_study(DATA)),load("moments60"),"causal scale fit")
    if ready("outcomes58"):
        same(as_json(prompt_error(DATA)),load("outcomes58"),"retrieval by prompt")
    if ready("replicate65"):
        same(compare_generations(DATA),load("replicate65"),"generation identity")
    if ready("times55"):
        paths=[DATA/k for k in ("times55.jsonl.gz","times55-frozen.jsonl.gz")]
        telemetry=attach(DATA/"times55-monitor",paths)
        z=process(paths,telemetry)
        z["telemetry"]=telemetry
        same(z,load("times55"),"times55")
    for trace,summary,suffixes in (
            ("times55","transition55",("","-frozen")),
            ("transition65","transition65",("","-previous","-matched")),
            ("depth65","depth65",("","-previous","-matched"))):
        if ready(summary):
            names=[DATA/f"{trace}{s}.jsonl.gz" for s in suffixes]
            same(as_json(decode_transition(names,DATA/(trace+"-monitor"))),load(summary),summary)
    if ready("decode55"):
        same(compare_decode(DATA),load("decode55"),"decode55")
    if ready("loop56"):
        result=common_scan([DATA/"common56.jsonl.gz"],DATA/"op56.json",DATA/"ir44.json")
        same(as_json(result),load("loop56"),"48-way common scan")
    if ready("rare64"):
        same(rare_changes(DATA),load("rare64"),"rare changes")
    if ready("joint56"):
        j=load("joint56")
        assert j["proof"]["n"]==384
        result=common_scan([DATA/file for file in j["proof"]["logs"]],DATA/"op56.json",DATA/"ir44.json")
        same(as_json(result),j,"joint scan")
    for key in ("ret57","fresh57","query62"):
        if ready(key):
            obj=load(key)
            assert obj["proof"]["n"]==(768 if key=="fresh57" else 192)
            assert bool(obj["proof"].get("query62"))==(key=="query62")
            assert not obj["proof"].get("budget_validation")
            op={"query62":"op56.json"}.get(key,"op57.json")
            result=retrieval_score([DATA/f for f in obj["proof"]["logs"]],DATA/op,DATA/"ir44.json")
            same(as_json(result),obj,key)
    for label,op in (("short73","op61"),("recheck73","op57")):
        if ready(label):
            z=check_witness(DATA/(label+".jsonl.gz"),DATA/(label+"-cpu.json"),
                            DATA/(op+".json"),DATA/"ir44.json",prior=DATA/"rest44.jsonl.gz")
            same(as_json(z),load(label),label)
            assert z["short"]==(label=="short73")
            assert z["proof"]["n"]==(1 if z["short"] else 336)
            assert (z["index"],z["layer"])==(212,16)
    if ready("stability75"):
        same(as_json(task_stability(DATA)),load("stability75"),"task stability")
    if ready("single83"):
        same(as_json(single_control(DATA)),load("single83"),"fresh R51 single process")
    for key in ("fresh57","ret57","single83"):
        if ready("miss80-"+key):
            same(as_json(template_analysis(DATA,key)),load("miss80-"+key),"retrieval errors "+key)
    if ready("geometry84"):
        same(as_json(coverage_check(DATA)),load("geometry84"),"causal work coverage")
    if ready("isolate82"):
        z=bracket_check([DATA/f"cold82-{k}.jsonl.gz" for k in ("start","current","finish")],
                        DATA/"primary44.json",DATA/"ir44.json",DATA/"stage44-previous.jsonl.gz")
        same(as_json(z),load("isolate82"),"three separate-engine runs")
    if ready("risk81"):
        same(as_json(prompt_risk(DATA)),load("risk81"),"error ranking and retrieval switches")
    if ready("held79"):
        same(as_json(held_scores(DATA)),load("held79"),"supplementary scores")
    if ready("domains72"):
        same(as_json(domain_scores(DATA)),load("domains72"),"domain summary")
    if missing:
        print("Incomplete study, skipped",*missing)
    else:
        print("Verified all recorded comparisons.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--available",action="store_true")
    p.add_argument("--resample",action="store_true")
    a=p.parse_args()
    verify(a.available,a.resample)
