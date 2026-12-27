"""Eligibility and estimates for the live-page microbenchmarks.

Synthetic flags and per-layer graph times are only a screen; the comparison to
official W8A8 must come from real graphs at identical context lengths.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

MAPS=("contiguous_8193","rotated_16385","contiguous_24699","contiguous_32895",
      "random_8319","duplicates_32769","one_1","tail_128")


def summary(doc):
    cases=doc["cases"]
    assert set(cases)==set(MAPS)
    for name,c in cases.items():
        assert 1<=c["pages"]<=257 and 1<=c["live4"]<=65 and 1<=c["live8"]<=33
        assert c["flag_errors"]==0,(name,"activation flags")
        assert "base" in c["timing"] and "gen" in c["timing"]
        for timing in c["timing"].values():
            v=timing["samples"]
            assert len(v)==9 and all(x>0 and math.isfinite(x) for x in v)
            assert timing["us"]==median(v)
    ok=set.intersection(*(set(c["timing"]) for c in cases.values()))
    for k,c in cases.items():
        for label,err in c["loop_diffs"].items():
            if isinstance(err,dict):
                # In a stride scan errors contain nonzero differences only.
                assert label not in c["timing"] and err
                ok.discard(label)
            elif any(err):
                ok.discard("joined_"+str(label))
        if any(c.get("differences",[])):
            ok-={"live","end_sparse","end_first"}
    joined=sorted(k for k in ok if k.startswith(("joint_","joined_")))
    estimates={}
    for label in joined:
        estimates[label]={}
        for name,c in cases.items():
            t=c["timing"]
            base=t["base"]["us"]
            elapsed=t[label]["us"]
            cost=t["gen"]["us"]
            # gen produces a single plan shared by the 48 layers of each token.
            estimates[label][name]=dict(base_us=base,live_us=elapsed,shared_us=cost,
                estimate_saving_ms=((base-elapsed)*48-cost)*127/1000)
    return estimates


def pack(paths):
    out=dict(synthetic=True,mode="graph",launches=48*127,tests={})
    boards=set()
    for src in paths:
        t=src.read_bytes()
        data=json.loads(t)
        boards.add(data["board"])
        assert src.stem not in out["tests"]
        out["tests"][src.stem]={"sha256":sha256(t).hexdigest(),"raw":data,
                                "estimates":summary(data)}
    assert len(boards)==1
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("paths",nargs="+",type=Path)
    opt=p.parse_args()
    assert __debug__
    package=pack(opt.paths)
    for label,r in package["tests"].items():
        for n,x in r["estimates"].items():
            print(label,n,*(round(x[m]["estimate_saving_ms"],1) for m in MAPS))
    opt.output.write_bytes((json.dumps(package,allow_nan=False,separators=(",",":"))+"\n").encode())
