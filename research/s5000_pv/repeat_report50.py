"""Check variation of the frozen-side denominator in paired S5000 scans.

The L2 norm is a fingerprint, not a proof of equality. For equality of the
replayed tensors use fixture50.py digests. All repeats here are diagnostic.
"""
import argparse
import collections
import gzip
import itertools
import json
from pathlib import Path
from audit import read
from layer_audit import records, summary
from adaptive_analysis import check_calls

HERE=Path(__file__).parent


def scans(files):
    out={}
    heads=[]
    for f in files:
        h,rows=read(f)
        assert h["layer_audit"] and h["adaptive"] and h["indices"]==[x["index"] for x in rows]
        heads.append(h)
        for r in rows:
            assert r["index"] not in out
            out[r["index"]]=r
    ids=(HERE/"request_ids.txt").read_text().splitlines()
    assert len(out)==len(ids)==384 and all(out[i]["input_hash"]==u for i,u in enumerate(ids))
    assert all(h["gpu"]==heads[0]["gpu"] for h in heads)
    return heads[0],out


def cross(directory):
    def get(rev):
        return scans([directory/(x+rev+".jsonl.gz") for x in ("audit","rest")])
    h,a=get("37")
    j,b=get("44")
    assert h["gpu"]==j["gpu"]
    assert j["dispatch"]["ingress"]==h["dispatch"]["ingress"]
    def ordered(row):
        return sorted(records([row]),key=lambda y:(y["context"],y["layer"]))
    changes=[]
    diffs=[]
    count=0
    for idx in sorted(a):
        u,v=ordered(a[idx]),ordered(b[idx])
        delta=[(s,t) for s,t in zip(u,v) if s["norm"]!=t["norm"]]
        count+=len(delta)
        diffs.extend(abs(s["l2"]-t["l2"]) for s,t in zip(u,v) if s["norm"]==t["norm"] and s["err"]!=t["err"])
        if delta:
            p,q=delta[0]
            changes.append(dict(index=idx,domain=p["domain"],at=[p["context"],p["layer"]],
                                norms=[p["norm"],q["norm"]],changed=len(delta),
                                different_text=a[idx]["output_hash"]!=b[idx]["output_hash"]))
    fixture=json.loads((directory/"rep212a.json").read_bytes())
    fixed=[]
    for r in fixture["rows"]:
        assert r["layer"]==16
        rows=[]
        for scan in (a,b):
            x,=[z for z in ordered(scan[212]) if z["layer"]==16 and z["context"]==r["context"]]
            rows.append(dict(norm2=x["norm"],l2=x["l2"]))
        arms=r["arms"]
        assert arms["r37"]["output_sha256"]==arms["r44"]["output_sha256"]
        assert not any(t["unstable"] for t in arms.values())
        fixed.append(dict(context=r["context"],scans=rows,replay_norm2=r["norm2"],replay_l2=arms["r44"]["l2"],
                          r37_r44_bit_equal=True,clipped_v=r["exceeded"]))
    return dict(board=h["gpu"],compared=384*192,different_norm=count,requests=changes,
                different_answers=sum(a[i]["output_hash"]!=b[i]["output_hash"] for i in a),
                changed_error_with_same_norm=len(diffs),largest_l2_difference_if_same_norm=max(diffs,default=0),
                fixed_replay=fixed)


def repeated(path):
    with gzip.open(path,"rt") as io:
        header,*rows,tail=map(json.loads,io)
    n=header["cycles"]
    assert header["untimed"] and header["input_hash"]==(HERE/"request_ids.txt").read_text().splitlines()[header["index"]]
    assert len(rows)==tail["completed"]==3*n and n%6==0
    arms=["compare","candidate","frozen"]
    orders=list(itertools.permutations(arms))
    assert [r["mode"] for r in rows]==[m for i in range(n) for m in orders[i%6]]
    stats={}
    for mode in arms:
        part=[x for x in rows if x["mode"]==mode]
        assert [x["i"] for x in part]==list(range(n))
        norms=[]
        for x in part:
            w=x["worker"]
            pv=w["pv"]
            assert w["graph_replays"]==127 and w["rank"]==0 and not w["replaced"]
            assert w["ingress"]["calls"]==(0 if mode=="frozen" else 192)
            assert pv["active"]==(mode!="frozen")
            if mode!="frozen":
                check_calls(pv,[4,14,45])
                for where,fields in (("hashes",header["dispatch"]["pv"]),("fp_hashes",header["dispatch"]["pv"]["guard"])):
                    assert pv[where]==[m["candidate.so"] for m in fields["builds"]]
            z=pv["first_and_target_norm2"]
            assert len(z)==24 and min(z)>0
            norms.append(z)
        vary=[i for i,column in enumerate(zip(*norms)) if len(set(column))>1]
        stat=stats[mode]=dict(distinct_output_digests=len({x["output_hash"] for x in part}),
                         distinct_observed_norm_vectors=len({tuple(z) for z in norms}),
                         first_changed_first_chunk_layer=next((i for i in vary if i<=20),None),
                         selected_layer_max_norm2=[max(col) for col in list(zip(*norms))[-3:]],
                         selected_layer_min_norm2=[min(col) for col in list(zip(*norms))[-3:]])
        if mode=="compare":
            for x in part:
                x["domain"]="diagnostic"
                x["index"]=x["i"]
            stat["all"]=summary(records(part))
            stat["layer"]=summary([r for r in records(part) if r["layer"]==header["layer"]])
            stat["excursions"]=sum(len(x["worker"]["pv"]["excursions"]) for x in part)
    return dict(trials=n,index=header["index"],layer=header["layer"],board=header["gpu"],stats=stats)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--directory",type=Path,default=HERE/"evidence")
    p.add_argument("--fixed",type=Path)
    a=p.parse_args()
    out=dict(compare=cross(a.directory))
    if a.fixed:
        out["fixed"]=repeated(a.fixed)
    a.output.write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    print(len(out["compare"]["requests"]),"requests with changed norm on the reference side")
