"""Audit predictor readiness, physical-scatter probes and K640 timings separately.

The two page snapshots are from a different run. They share a layer and a
permutation with the main probe but cannot produce an end-to-end timing by
addition. Never infer the cost of *computing* the predictor from argsort.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


def timed(d,n):
    samples=d["samples_ms"]
    assert len(samples)==n and min(samples)>0 and all(map(math.isfinite,samples))
    assert d["ms"]==median(samples)
    return d["ms"]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def results(root,evidence):
    def get(p):
        return json.loads(p.read_bytes())
    directory=root/"priorA"
    files={stem:directory/(stem+".json") for stem in ("permute","ranking","joined-permute","prior")}
    a,b,c,d=(get(path) for path in files.values())
    scores=evidence/"temporal.json"
    cfg=get(scores)
    assert d["fit"]==digest(scores)
    assert digest(root/"rowgauge/prev-base.json")==cfg["inputs"]["base"]["sha"]
    source=get(root/"rowgauge/prev-base.json")["rows"]
    assert a["board"]==b["board"]==c["board"]==d["board"]
    assert a["programs"]==c["programs"] and len(set(a["programs"].values()))==3
    assert b["input_ready"] and b["sorting_only"]
    assert set(a["rows"])==set(b["rows"])==set(c["rows"])=={"0","47"}
    assert d["binary"]==get(evidence/"visit.json")["binaries"]["pinned"]
    doc=dict(board=d["board"],sources={k:digest(v) for k,v in files.items()},
             programs=a["programs"],prior_fit=d["fit"],k640=d["binary"],
             input_ready=True,page_checks={},coverage={},estimates={})
    for layer in ("0","47"):
        raw,rank,joint=(record["rows"][layer] for record in (a,b,c))
        assert raw["source"]==joint["source"]
        assert rank["signals"]==2 and raw["check_twice"] and joint["check_twice"]
        for width in ("1","4","32","128"):
            assert joint["permutations"]["sort"+width]==joint["permutations"]["move"+width]==raw["permutations"]["move"+width]
        assert d["rows"][str(144+int(layer))]["marks"]["previous_mean"]==joint["permutations"]["sort1"]
        report=dict(physical=joint["source"],rank_input=rank["source"],permutations=joint["permutations"])
        for k,obj in zip(("precomputed","rank_only","joined"),(raw,rank,joint)):
            report[k]={name:1000*timed(item,11) for name,item in obj["timing"].items()}
        doc["page_checks"][layer]=report
    labels=["float","deployed","original","previous_mean_fp","previous_mean",
            "previous_dense_fp","previous_dense"]
    assert set(d["rows"])==set(map(str,range(144,192)))
    for i,item in d["rows"].items():
        assert item["source"]==source[i]["source"] and item["stable"]
        assert set(item["check"])==set(item["timing"])==set(labels)
        for name in labels:
            if name=="deployed":
                continue
            counts=cfg["fit"][name]["all"]["per_head"][int(i)-144] if name in cfg["fit"] else [0]*4
            assert item["counts"][name]==counts
        for tag,row in item["check"].items():
            assert len(row["digests"])==5 and len(set(row["digests"]))==5
            assert row["repair_tiles"]>=0
            for field in ("versus_float","versus_ordered"):
                assert row[field][0]>=0 and row[field][1]>0
                if tag=="float":
                    assert row[field][0]==0.
                if tag.endswith("_fp"):
                    # The paired FP arm itself was compared to unsorted FP.
                    assert row["versus_float"]==row["versus_ordered"]
    rr=list(d["rows"].values())
    for name in labels:
        checks=[t["check"][name] for t in rr]
        panels=sum(sum(n for _,n in t["deployed"]) if name=="deployed"
                   else sum(t["counts"][name]) for t in rr)
        if name in ("original","previous_mean","previous_dense"):
            assert panels==cfg["fit"][name]["all"]["panels"]
        m=[timed(t["timing"][name],9) for t in rr]
        stat=dict(panels=panels,medians_ms=m,total_ms=sum(m),
                  nonfinite=sum(sum(c["nonfinite"])for c in checks),
                  nonpositive_mass=sum(c["nonpositive_mass"] for c in checks),
                  repair_tiles=sum(c["repair_tiles"] for c in checks))
        for signal in ("versus_float","versus_ordered"):
            x,y=zip(*(rec[signal] for rec in checks))
            errors=[math.sqrt(u/v) for u,v in zip(x,y)]
            stat[signal]=dict(pooled=math.sqrt(sum(x)/sum(y)),worst=max(errors),
                              failing=sum(z>=.01 for z in errors),layer_l2=errors)
        doc["coverage"][name]=stat
    for name in ("previous_mean","previous_dense"):
        x,y=doc["coverage"]["deployed"],doc["coverage"][name]
        doc["estimates"][name]=dict(max_extra_us_mean=(x["total_ms"]-y["total_ms"])*1e3/48,
            main_wins=sum(b<a for a,b in zip(x["medians_ms"],y["medians_ms"])))
    return doc


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("evidence",type=Path)
    o=ap.parse_args()
    res=results(o.root,o.evidence)
    for k,d in res["coverage"].items():
        print(k,d["panels"],round(d["total_ms"],3),d["repair_tiles"],
              *(round(d[s][which]*100,4)for s in ("versus_float","versus_ordered")
                for which in ("pooled","worst")))
    print(res["estimates"])
    (o.evidence/"prior.json").write_bytes((json.dumps(res,separators=(",",":"),allow_nan=False)+"\n").encode())
