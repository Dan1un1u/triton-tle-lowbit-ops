"""Offline, CPU-only checks of binary identity and each numerical boundary."""
import argparse
from pathlib import Path
import json
import math
import statistics
import hashlib

from audit import read, paired

DEFAULT_PROTECT=[0,4,14,22,23,24,25]


def check_graph_samples(record,expected=None):
    raw=record["raw_ms"]
    assert raw.keys()==record["median_ms"].keys()
    assert len({len(x) for x in raw.values()})==1
    for arm,values in raw.items():
        assert expected is None or len(values)==expected
        assert values and all(0<v and math.isfinite(v) for v in values)
        assert record["median_ms"][arm]==statistics.median(values),arm
    if "speed" in record:
        assert record["speed"].keys()==raw.keys()
        for arm,v in record["speed"].items():
            assert math.isclose(v,record["median_ms"][arm]/record["median_ms"]["pv"])


def doc(p):
    return json.loads(p.read_text())


def linked(timed,study,op,post,test_pv,test_fp,cpu_e,cpu_g,postrefs,reference_builds=None):
    header,rows=read(timed)
    assert len(rows)==384 and header["protected"]==DEFAULT_PROTECT
    assert header["arm"]=="portable" and header["dispatch"]["pv"]["guard"]
    pv=header["dispatch"]["pv"]
    guard=pv["guard"]
    assert pv["tail_id"]=="epi14" and guard["tail"]=="fp14-g0x0"
    assert pv["builds"]==study["header"]["dispatch"]["pv"]["builds"]==op["proof"]["builds"]
    assert guard["builds"]==study["header"]["dispatch"]["pv"]["guard"]["builds"]
    assert post["guard"]["builds"]==guard["builds"] and post["proof"]["builds"]==pv["builds"]
    assert test_pv["details"][pv["variant"]]["builds"]==pv["builds"]
    assert all(row["builds"][:2]==guard["builds"] and not row["errors"] for row in test_fp["cases"])
    assert test_pv["runtime"]==pv["runtime"] and test_fp["path"]==guard["path"]
    for cfg,ref in ((pv,cpu_e),(guard,cpu_g)):
        assert cfg["variant"]==ref["name"] and ref["elements"]==33554432
        assert math.isclose(ref["pytorch_l2"],cfg["pytorch_l2"]) and 0<=ref["pytorch_l2"]<.01
        assert cfg["output_sha256"]==ref["output_sha256"]
    if reference_builds:
        for cfg,tail in ((pv,"epi14-g1x0"),(guard,"fp14-g0x0")):
            assert cfg["builds"]==[reference_builds[name] for name in (cfg["variant"],tail)]
    assert all(r["from_projection"]["writer_bit_exact"] for r in post["measurements"])
    assert {(r["layer"],r["context"]) for r in post["measurements"]} >= {(47,32768),(26,16384),(26,24576),(26,32768)}
    assert all(r["speedup_vendor"]>=1.2 and 0<=r["algo_l2"]<.01 and
               0<=r["from_projection"]["algo_l2"]<.01 for r in post["measurements"])
    for ref in postrefs:
        assert ref["elements"]==33554432 and 0<=ref["pytorch_l2"]<.01
    assert {(r["name"],r["qkv_ready"],r["projected"]) for r in postrefs}=={
        (pv["variant"],True,True),(pv["variant"],False,False),(guard["variant"],False,False)}
    return dict(hashes=[b["candidate.so"] for b in pv["builds"]+guard["builds"]],
        requests=len(rows),layers=sum(sum(map(len,r["worker"]["pv"]["used"].values())) for r in rows),
        protected_calls=sum(sum(map(len,r["worker"]["pv"]["fp_used"].values())) for r in rows),
        decode_graph_replays=sum(r["worker"]["graph_replays"] for r in rows))


def study_checks(e,name,selected):
    from inspect_scan import aggregate
    summary=doc(e/f"{name}-summary.json")
    meta=summary["header"]["dispatch"]["pv"]
    assert meta["builds"]==selected["builds"] and meta["guard"]["builds"]==selected["guard"]["builds"]
    assert summary==json.loads(json.dumps(paired(e/f"{name}.jsonl.gz")))
    assert all(t["wall_s"]["n"]==12 for t in summary["modes"].values())
    scan=aggregate(e/f"{name}.jsonl.gz",e/f"{name}-scan.jsonl.gz")
    assert json.loads(json.dumps(scan))==doc(e/f"{name}-scan.json")
    trace=doc(e/f"{name}-trace.json")
    assert trace["diagnostic_only"] and trace["protected"]==summary["header"]["protected"]
    assert trace["hashes"]==[b["candidate.so"] for b in selected["builds"]]
    assert trace["matched_fp_hashes"]==[b["candidate.so"] for b in selected["guard"]["builds"]]
    for k,block in trace["per_chunk"].items():
        n=0 if k=="8192" else 48-len(trace["protected"])
        assert block["write"]["count"]==48
        for key in ("pack","history","tail"):
            assert block[key+"_pv"]["count"]==n and block[key+"_matched"]["count"]==48-n
        for key in ("calibrate_pages","calibrate_reduce"):
            assert block.get(key,{}).get("count",0)==(n if k=="16384" else 0)
    return dict(layer_outputs=scan["samples"]*192,overall_l2=scan["all_overall"],
                peak_l2=max(scan["active_layer_peaks"].values()))


def verify(e,version=26):
    assert version in (17,26)
    tag=str(version)
    meta=e/f"fresh{tag}-meta"
    def first(folder):
        ref,=folder.glob("*.32heads.json")
        return doc(ref)
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    study=doc(e/f"mdl{tag}-summary.json")
    selected=study["header"]["dispatch"]["pv"]
    for entry,key,clean in [(selected,"v"+tag,"pv"),(selected["guard"],"float"+tag,"fp")]:
        assert sha(e/(key+".json"))==entry["trial_sha256"]
        assert sha(next((e/(key+"raw")).glob("*.32heads.json")))==entry["cpu_sha256"]
        other=doc(meta/(clean+".json"))
        for field in ("variant","output_sha256","original","builds","pytorch_l2","elements"):
            assert other[field]==entry[field],(field,clean)
    stamp=doc(e/f"raw{tag}-output.json")
    assert len(stamp["refs"])==3 and sha(e/f"raw{tag}.json")==stamp["timing_sha256"]
    for path,record in stamp["refs"].items():
        ref=e/f"raw{tag}raw"/path
        assert record["ref_sha256"]==sha(ref)
        obj=doc(ref)
        entry=selected["guard"] if obj["name"].startswith("fp-") else selected
        assert obj["output_sha256"]==record["output_sha256"]
        assert record["hashes"]==[v["candidate.so"] for v in entry["builds"]]
    root=e/f"raw{tag}raw"
    timed=e/f"nat{tag}.jsonl.gz"
    info=linked(timed,study,doc(e/f"ab{tag}.json"),
                 doc(e/f"raw{tag}.json"),doc(e/f"v{tag}.json"),doc(e/f"float{tag}.json"),
                 first(e/f"v{tag}raw"),first(e/f"float{tag}raw"),
                 [first(root)]+[doc(x) for x in (root/"writer").glob("*.32heads.json")],
                 doc(meta/"builds.json"))
    if version==26:
        assert sha(Path(__file__).with_name("runtime.py"))==selected["runtime"]
        assert sha(Path(__file__).with_name("float_path.py"))==selected["guard"]["path"]
        # Ensure the new schedule was also measured as a true all-FP16
        # control, with the same projection implementation and model.
        h,requests=read(timed)
        hc,checks=read(e/"natmatched26.jsonl.gz")
        assert len(checks)==len(requests)==384 and hc["matched_only"]
        assert hc["dispatch"]["pv"]==h["dispatch"]["pv"]
        assert all(hc[k]==h[k] for k in ("options","gpu","vllm","torch","triton"))
        assert all(r["mode"]=="matched" and r["input_hash"]==p["input_hash"]
                   for r,p in zip(checks,requests))
        # Recheck counters from the formal records, not just the paired development trace.
        hf,archive=read(e/"natw.jsonl.gz")
        hb,bf=read(e/"natbf.jsonl.gz")
        assert hb["arm"]=="bf16" and hb["dispatch"]["attention_impls"]=={"FlashAttentionImpl":48}
        assert len(archive)==len(bf)==len(requests)
        assert all(hb[k]==hf[k]==h[k] for k in ("gpu","torch","vllm"))
        assert hf["options"]==h["options"] and hf["triton"]==h["triton"]
        for old,ref,new in zip(archive,bf,requests):
            assert old["input_hash"]==ref["input_hash"]==new["input_hash"]
            worker=old["worker"]
            assert worker["attention_sha256"]=={str(n*8192):selected["original"] for n in range(1,5)}
            assert "pv" not in worker
        info["matched_requests"]=len(checks)
        info["matched_fp_calls"]=sum(sum(map(len,r["worker"]["pv"]["fp_used"].values())) for r in checks)
        assert info["matched_fp_calls"]==192*384
        for name in (selected["variant"],selected["guard"]["variant"]):
            ir=doc(e/"ir26"/(name+".json"))
            assert ir["sha256"] in info["hashes"]
            assert any("smma.m32n64k128" in k for k in ir["ir_calls"])
            product="e4m3" if name==selected["variant"] else "fmma"
            assert any(product+".m32n128k64" in k for k in ir["ir_calls"])
        from protection import select
        from layer_audit import analyze,select_indices
        safe=select(doc(e/"mdl17-scan.json"))
        assert safe==doc(e/"protect26.json")
        hs,guarded=read(e/"natguard26.jsonl.gz")
        assert hs["protected"]==safe["protected"] and h["protected"]==safe["base"]
        assert hs["dispatch"]["pv"]==h["dispatch"]["pv"]==selected
        assert hs["options"]==h["options"] and hs["gpu"]==h["gpu"]
        assert all(s["input_hash"]==p["input_hash"] and s["pair_position"]==1-p["pair_position"]
                   for s,p in zip(guarded,requests))
        assert len(guarded)==384
        for arm in (requests,guarded,checks):
            for frozen,live in zip(archive,arm):
                worker=live["worker"]
                assert not worker["attention_sha256"]  # No frozen path in these timed runs.
                assert worker["portable_coverage"]==frozen["worker"]["portable_coverage"]
        info["arm_requests"]={k:len(r) for k,r in
            zip(("bf16","frozen","matched","pv","guarded"),(bf,archive,checks,requests,guarded))}
        info["guarded_fp8_calls"]=sum(sum(map(len,r["worker"]["pv"]["used"].values())) for r in guarded)
        assert info["guarded_fp8_calls"]==safe["fp8_calls"]*384
        for name,arm in (("layers26",h),("layersguard26",hs)):
            header,_=read(e/f"{name}.jsonl.gz")
            assert header["dispatch"]["pv"]==selected and header["protected"]==arm["protected"]
        layers=analyze(e/"layers26.jsonl.gz",e/"layersguard26.jsonl.gz")
        assert layers["indices"]==select_indices([p["domain"] for p in requests])
        assert layers==doc(e/"layers26.json")
        info["heldout_points_per_arm"]=layers["pv"]["all"]["n"]
        from one_compare import compare
        common_path=e/"common26.jsonl.gz"
        joint=read(common_path)[0]
        assert joint["dispatch"]["pv"]==selected and joint["protected"]==h["protected"]
        shared,_=compare(common_path)
        assert shared==doc(e/"common26.json") and shared["indices"]==layers["indices"]
        info["replay_difference"]=shared["repeated"]
        info["same_input_l2"]={k:shared[k]["all"]["global_l2"] for k in ("pv","guarded","matched")}
        info["study"]=study_checks(e,"mdl26",selected)
        info["study_guarded"]=study_checks(e,"mdlguard26",selected)
        from contract_suite import validate
        suite=doc(e/"suite26"/"reference-suite.json")
        assert suite["proof"]["pv"]=={k:v for k,v in selected.items() if k!="guard"}
        assert suite["proof"]["fp16"]==selected["guard"]
        info["suite_max_l2"]=validate(suite)
        info["suite_outputs"]=len(suite["cases"])*33554432
        info["suite_graphs"]=sum(row["replays"] for row in suite["cases"])
        inspection=doc(e/"ir-order26.json")
        for item in (selected,selected["guard"]):
            rec=inspection[item["variant"]]
            assert rec["sha256"]==item["builds"][0]["candidate.so"]
            assert rec["sequence"][:10]==["QK","commit","PV","commit","wait1"]+["exp"]*4+["wait0"]
        for file in ("routes26.json","routes26reuse.json"):
            route=doc(e/file)
            assert route["proof"]["builds"]==selected["builds"]
            assert route["context"]==32768 and route["layer"]==47
            check_graph_samples(route,57 if file=="routes26reuse.json" else None)
            assert route["speed"]["fp16_paged"]>=1.2
        assert route["meta_reuse_checked"] and route["median_ms"]["pv_reuse"]>0
        order=doc(e/"sequence27-47.json")
        check_graph_samples(order,47)
        assert order["context"]==32768 and order["layer"]==47
        name=selected["variant"]
        policies=("longfirst","headsfirst","mirrorq","stripe4","stripe13")
        variants=[name]+[name.replace("-epi-",f"-{policy}-epi-") for policy in policies]
        assert set(order["details"])==set(variants+["frozen"])
        assert order["details"][name]["builds"]==selected["builds"]
        assert len({order["details"][n]["output_sha256"] for n in variants})==1
        for n in variants:
            row=order["details"][n]
            assert row["stress"]==64 and row["replay_verified"] and row["stable"]
            assert row["builds"][1]==selected["builds"][1]
            assert len(order["raw_ms"][n])==47
        info["order_trials"]=len(variants)
        info["unchanged_vs17"]=sum(
            a["output_hash"]==b["output_hash"] for a,b in zip(requests,read(e/"nat17.jsonl.gz")[1]))
        rep=repeat(meta/"control.jsonl.gz",meta/"study.jsonl.gz",safe["base"])
        measured=doc(meta/"replication.json")
        assert rep["gpu"]==measured["gpu"] and rep["trajectory"]==measured["trajectory"]
        for k,v in rep["median_speed"].items():
            assert math.isclose(v,measured["median_speed"][k])
        replay=read(meta/"study.jsonl.gz")[0]["dispatch"]["pv"]
        assert replay["builds"]==selected["builds"]
        assert replay["guard"]["builds"]==selected["guard"]["builds"]
        info["rebuilt_median_speed"]=rep["median_speed"]
        if (meta/"study-guarded.jsonl.gz").is_file():
            guarded=repeat(meta/"control.jsonl.gz",meta/"study-guarded.jsonl.gz",safe["protected"])
            assert guarded==doc(meta/"replication-guarded.json")
            gh=read(meta/"study-guarded.jsonl.gz")[0]["dispatch"]["pv"]
            assert gh==replay
            info["rebuilt_guarded_median_speed"]=guarded["median_speed"]
    return info


def check_summary(e):
    """Check the tables against every unprofiled request, not a copy of its aggregates."""
    from stats import analyze
    from report_tables import render
    def same(x,y):
        if type(x) is dict:
            assert x.keys()==y.keys()
            for key in x:
                same(x[key],y[key])
        elif type(x) is list:
            assert len(x)==len(y)
            for a,b in zip(x,y):
                same(a,b)
        elif type(x) is float:
            assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-11),(x,y)
        else:
            assert x==y,(x,y)
    src={"bf16":e/"natbf.jsonl.gz","frozen":e/"natw.jsonl.gz","matched":e/"natmatched26.jsonl.gz",
         "pv":e/"nat26.jsonl.gz","guarded":e/"natguard26.jsonl.gz"}
    summary=analyze(src)
    same(doc(e/"stage26.json"),summary)
    table=e.parent/"TABLES.md"
    assert table.read_text(encoding="utf-8")==render(summary,doc(e/"mdl26-trace.json"),doc(e/"mdlguard26-trace.json"))
    if (e/"stability26.json").is_file():
        from stability import retest
        src.pop("bf16")
        src["repeat"]=e/"natwrepeat26.jsonl.gz"
        same(doc(e/"stability26.json"),retest(src))
    return summary


def repeat(controls,study,expected=None):
    head,rows=read(controls)
    triple=paired(study)
    hs=triple["header"]
    if expected is not None:
        assert hs["protected"]==expected, "unexpected FP16 protection policy"
    assert hs.get("three_way") and all(t["wall_s"]["n"]==12 for t in triple["modes"].values())
    assert len(rows)==24 and head["arm"]=="bf16" and hs["arm"]=="portable"
    assert all(head[k]==hs[k] for k in ("gpu","vllm","torch"))
    allrows=rows+triple["samples"]
    assert len({r["input_hash"] for r in allrows})==1
    assert len({r["domain"] for r in allrows})==1 and allrows[0]["domain"]=="trajectory"
    import statistics
    times=dict(triple["modes"])
    times["bf16"]={k:dict(median=statistics.median(r[k] for r in rows),
        mean=statistics.mean(r[k] for r in rows),n=len(rows)) for k in ("prefill_s","decode_s","wall_s")}
    return dict(gpu=head["gpu"],modes=times,trajectory=rows[0]["input_hash"],protected=hs["protected"],
                median_speed={k:times["bf16"][k]["median"]/times["candidate"][k]["median"]
                              for k in times["bf16"]})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Evidence verification requires assertions. Do not use -O.")
    p=argparse.ArgumentParser()
    p.add_argument("--evidence",type=Path,default=Path(__file__).with_name("evidence"))
    p.add_argument("--version",choices=(17,26),type=int,default=26)
    p.add_argument("--check-stats",action="store_true",help="also recompute the bootstrap and official tables for version 26")
    p.add_argument("--control",type=Path)
    p.add_argument("--study",type=Path)
    p.add_argument("--expect-protected",type=int,choices=(7,22))
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if bool(a.study)!=bool(a.control) or (a.expect_protected and not a.study):
        p.error("pass --study and --control together when checking an engine replication")
    expected=None
    if a.expect_protected:
        from protection import select
        key="base" if a.expect_protected==7 else "protected"
        expected=select(doc(a.evidence/"mdl17-scan.json"))[key]
    obj=repeat(a.control,a.study,expected) if a.control else verify(a.evidence,a.version)
    if a.check_stats:
        assert a.version==26 and not a.control
        check_summary(a.evidence)
    print(json.dumps(obj,indent=2))
    if a.out:
        a.out.write_bytes((json.dumps(obj,indent=2,allow_nan=False)+"\n").encode())
