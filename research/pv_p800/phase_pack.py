"""Produce portable aggregates from private diagnostic run directories."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def read(f):
    return json.loads(f.read_bytes())


def checksum(obj):
    return hashlib.sha256(json.dumps(obj,separators=(",",":"),sort_keys=True).encode()).hexdigest()


def layouts(rows):
    assert len(rows)==9
    order=[x["layers"]["order"] for x in rows]
    assert len({tuple(x) for x in order})==4
    out=[]
    for i,row in enumerate(rows):
        obs=row["layers"]
        assert len(set(order[i]))==len(order[i])==257
        assert order[i]==order[i%4]
        assert not obs.get("different") and row["delta"]["rows"]==128
        if i>0:
            exact=row["delta"]["different_logit_rows"]==0
            assert exact==(order[i]==order[0])
        out.append(dict(arm=row["arm"],verify=row["verify"],page_order=checksum(order[i]),
                         count_changed=sum(a!=b for a,b in zip(order[0],order[i])),
                         different_prefill_checks=obs.get("different"),logits=row["delta"]))
    return dict(per_layer_checks=3,layers=48,chunks=4,all_257_pages=True,entries=out)


def bands(frames):
    assert len(frames)==48
    out={}
    for label in frames["0"][0]["stats"]:
        items=[[sum(t) for t in zip(*(h["stats"][label] for h in layer))] for layer in frames.values()]
        errors=[math.sqrt(m[0]/m[1]) for m in items]
        e,n,hit,total=map(sum,zip(*items))
        out[label]=dict(global_l2=math.sqrt(e/n),max_layer_l2=max(errors),
                        layers_under_1pct=sum(x<.01 for x in errors),fraction=hit/total)
    return dict(source=checksum(frames),metrics=out)


def profile(root):
    trace=read(root/"profile-phases.json")
    assert trace["marks"]==131 and trace["arm"]=="portable"
    stages={}
    for key,p in trace["phases"].items():
        assert p["marked_ms"]>=p["busy_ms"]
        if key in ("P3","P4"):
            main=[x for x in p["kernels"] if x["kernel"]=="p800_history_640_depth3"]
            assert len(main)==1 and main[0]["count"]==96
        stages[key]={k:v for k,v in p.items() if k!="kernels"}
        stages[key]["kernels"]=[x for x in p["kernels"] if x["milliseconds"]>=1]
    return dict(source=checksum(trace),tracing=True,phases=stages,host=read(root/"host-scopes.json"))


def timing(root,tag):
    data=read(root/tag/"drain.json")
    for label,result in data.items():
        assert all(result["equal"].values()) and result["hashes"]["production"]!=result["hashes"]["clocked"]
        assert [result["phases"][k]["qk"]["n"] for k in ("paired","single")]==[224,64]
    return data


def run(root):
    tile=read(root/"width/tile_results.json")
    out={}
    for i in ("144","191"):
        out[i]={}
        for label,t in tile[i].items():
            assert t["dot"]["l2"]<1.e-4
            out[i][label]=dict(iter_cycles=t["per_iter_clocks"],l2=t["dot"]["l2"])
    mix=read(root/"mix2/activity.json")
    wave={k:dict(repeats=r["traced_units"]["0"]["rounds"],**r["traced_units"]["0"]["medians"])
          for k,r in mix.items()}
    denom=read(root/"gate/row-ew.json")
    for entry in denom.values():
        assert all(r["l2"]<.01 for r in entry["errors"].values())
    recent=read(root/"local3/recent.json")
    assert len(recent)==7
    for row in recent.values():
        assert max(row["peak_error"].values())<.002
        row["ms"]={key:v["ms"] for key,v in row.pop("timing").items()}
    return dict(layout=layouts(read(root/"dr1/route-witness.json")),
                bands=bands(read(root/"dr1/bands.json")),
                trace=profile(root/"scopeF"),microbench_clocks=dict(width_ab=out,ew_ab=denom),
                fp_drain=timing(root,"scopeF"),mix2_drain=timing(root,"mix2"),
                mix2_unit0_us=wave,recent=recent)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("target",type=Path)
    a=parser.parse_args()
    a.target.write_text(json.dumps(run(a.root),indent=2,allow_nan=False)+"\n")
