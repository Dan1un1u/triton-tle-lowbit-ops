"""Relate controlled-tail profiler deltas to all unchanged replay nodes."""
import collections
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from paired_trace import visits,decode


def read(f):
    return json.loads(f.read_bytes())


def key(name):
    for k in ("controlled_gate","controlled_tail","page_pair","_packet_plus_one",
              "_route_norm_m28","_hidden_linear","_decode_gemv","_produce","_o_rows","_rmsnorm"):
        if k in name:
            return k
    return "other"


def compare(archive,source):
    found={}
    shared=None
    for tag in ("m196","m211"):
        ref=read(archive/(tag+".json"))
        job=source/tag
        data=read(job/"ffn-choice.json")
        by=collections.defaultdict(dict)
        for r in data["traces"]:
            i,z=r["prompt"],r["policy"]
            f=job/r["file"]
            p,= [v for v in ref["trace"]["requests"] if (v["prompt"],v["policy"])==(i,z)]
            assert sha256(f.read_bytes()).hexdigest()==p["sha"]
            gpu,graphs=visits(f,packet_audit={})
            d=decode(graphs,"rgt",device_choice=True)
            assert d["signature"]==p["signature"]
            identity=dict(choice_objects=ref["objects"],signature=d["signature"])
            if shared is None: shared=identity
            assert identity==shared
            v=collections.Counter()
            for g in graphs:
                assert len(g)==436
                for e in g:v[key(e["name"])]+=e["dur"]/1000
            assert abs(v["controlled_tail"]-p["decode"]["tail"])<.001
            assert abs(v["controlled_gate"]-p["decode"]["gate"])<.001
            by[i][z]=v
            del gpu,graphs
        assert len(by)==3
        diffs={k:[by[i][0][k]-by[i][1][k] for i in range(3)] for k in by[0][0]}
        found[tag]=dict(arm0_minus_arm1_ms=diffs,means={k:fmean(x) for k,x in diffs.items()})
    return dict(profiler_only=True,**shared,comparisons=found)


if __name__=="__main__":
    import sys
    a,j,out=map(Path,sys.argv[1:])
    with out.open("x") as f:json.dump(compare(a,j),f,allow_nan=False)
