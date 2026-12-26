"""Offline, CPU-only checks of binary identity and each numerical boundary."""
import argparse
from pathlib import Path
import json
import math
import hashlib

from audit import read, paired

DEFAULT_PROTECT=[0,4,14,22,23,24,25]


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


def verify(e,version=17):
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
        # Ensure the new schedule was also measured as a true all-FP16
        # control, with the same projection implementation and model.
        h,requests=read(timed)
        hc,checks=read(e/"natmatched26.jsonl.gz")
        assert len(checks)==len(requests)==384 and hc["matched_only"]
        assert hc["dispatch"]["pv"]==h["dispatch"]["pv"]
        assert all(hc[k]==h[k] for k in ("options","gpu","vllm","torch","triton"))
        assert all(r["mode"]=="matched" and r["input_hash"]==p["input_hash"]
                   for r,p in zip(checks,requests))
        info["matched_requests"]=len(checks)
        info["matched_fp_calls"]=sum(sum(map(len,r["worker"]["pv"]["fp_used"].values())) for r in checks)
        assert info["matched_fp_calls"]==192*384
        for name in (selected["variant"],selected["guard"]["variant"]):
            ir=doc(e/"ir26"/(name+".json"))
            assert ir["sha256"] in info["hashes"]
            assert any("smma.m32n64k128" in k for k in ir["ir_calls"])
            product="e4m3" if name==selected["variant"] else "fmma"
            assert any(product+".m32n128k64" in k for k in ir["ir_calls"])
        info["unchanged_vs17"]=sum(
            a["output_hash"]==b["output_hash"] for a,b in zip(requests,read(e/"nat17.jsonl.gz")[1]))
    return info


def repeat(controls,study):
    head,rows=read(controls)
    triple=paired(study)
    hs=triple["header"]
    assert len(rows)==24 and head["arm"]=="bf16" and hs["arm"]=="portable"
    assert all(head[k]==hs[k] for k in ("gpu","vllm","torch"))
    allrows=rows+triple["samples"]
    assert len({r["input_hash"] for r in allrows})==1
    assert len({r["domain"] for r in allrows})==1 and allrows[0]["domain"]=="trajectory"
    import statistics
    times=dict(triple["modes"])
    times["bf16"]={k:dict(median=statistics.median(r[k] for r in rows),
        mean=statistics.mean(r[k] for r in rows),n=len(rows)) for k in ("prefill_s","decode_s","wall_s")}
    return dict(gpu=head["gpu"],modes=times,trajectory=rows[0]["input_hash"],
                median_speed={k:times["bf16"][k]["median"]/times["candidate"][k]["median"]
                              for k in times["bf16"]})


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("--evidence",type=Path,default=Path(__file__).with_name("evidence"))
    p.add_argument("--version",choices=(17,26),type=int,default=17)
    p.add_argument("--control",type=Path)
    p.add_argument("--study",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    obj=repeat(a.control,a.study) if a.control else verify(a.evidence,a.version)
    print(json.dumps(obj,indent=2))
    if a.out:
        a.out.write_bytes((json.dumps(obj,indent=2,allow_nan=False)+"\n").encode())
