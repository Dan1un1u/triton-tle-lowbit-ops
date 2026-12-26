"""Retain only model-independent measurements and numerical quality, no tensors."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import median,mean
from evidence import read,ident
from exposure_evidence import compare_arms


def time_ms(row):
    assert len(row["samples_ms"])==9 and row["ms"]==median(row["samples_ms"])
    return row["ms"]


def pairing(path,scheduled=True):
    report=read(path)
    rows=report["rows"]
    assert report["policy"] in (11,12,14)
    expect=(42 if report["policy"]==11 else 20) if scheduled else 96
    assert len(rows)==expect
    assert {int(j)-48 for j in rows if int(j)>=144}=={int(j) for j in rows if int(j)<144}
    ret=dict(binary=report["sha"],plan=report["policy"],observations=len(rows))
    for start in (96,144):
        segment={int(i):r for i,r in rows.items() if start<=int(i)<start+48}
        by_len=ret[str((1+start//48)*8192)]={}
        for i,r in segment.items():
            if "pairs_int" in r:
                assert r["same_centers"]
                if scheduled:
                    assert r["pairs_fp"]["exact_vs_flat"]
        for mode in ("flat_int","pairs_fp","pairs_int"):
            alt="flat_fp" if mode=="pairs_fp" else "flat_int"
            vals={i:r.get(mode,r[alt]) for i,r in segment.items()}
            ss=[x["flat"] for x in vals.values()]
            err={i:sqrt(x["flat"][0]/x["flat"][1]) for i,x in vals.items()}
            local={i:sqrt(x["local"][0]/x["local"][1]) for i,x in vals.items()}
            by_len[mode]=dict(max_l2=max(err.values()),worst_at=max(err,key=err.get),
                actual_pv_max=max(local.values()),actual_pv_over1=[i for i,v in local.items() if v>=.01],
                total_repairs=sum(v["repairs"] for v in vals.values()),
                extra_repairs=sum(v["repairs"]-segment[i]["flat_fp"]["repairs"] for i,v in vals.items()),
                failures=[i for i,v in err.items() if v>=.01],l2_by_layer=err,
                pooled_l2=sqrt(sum(v[0] for v in ss)/sum(v[1] for v in ss)),
                different_repairs=sum(v["repairs"]!=segment[i]["flat_fp"]["repairs"]
                                      for i,v in vals.items()))
    if scheduled:
        ret["ms"]={}
        for stage in ("main","finish","all"):
            agg={}
            for name in ("flat_fp","flat_int","pairs_fp","pairs_int"):
                agg[name]=[time_ms(rows[i]["timing"][name+"_"+stage]) for i in sorted(rows,key=int)]
            d=[x-y for x,y in zip(agg["flat_int"],agg["pairs_int"])]
            ret["ms"][stage]=dict(total={k:sum(v) for k,v in agg.items()},gain=sum(d),
              wins=sum(t>0 for t in d),delta_ms=d,rows=list(sorted(map(int,rows))))
    return ret


def panel_traffic(root):
    report=read(root/"psep1/partial.json")
    for layer in ("144","191"):
        for n in (1,2,4):
            d=report["layers"][layer][str(n)]
            for name,v in d["modes"].items():
                assert v["mass"]["l2"]<1e-6 and v["dot"]["l2"]<1e-6
                if name=="unit":
                    assert v["dot"]["different"]==0 and v["mass"]["different"]==0
                time_ms(v["graph"])
    return report


def sweep(root):
    data=read(root/"band9/pair-burst.json")
    assert data.pop("binary")["p"]==read(root/"band9/proof.json")["binary"]
    result={}
    for start in [96,144]:
        layers=[r for i,r in data.items() if start<=int(i)<start+48]
        assert len(layers)==4
        ctx=str(layers[0]["context"])
        for k in layers[0]["different"]:
            assert all(all(n==0 for j,n in t["different"][k].items() if j!="peak") for t in layers)
            dt=[time_ms(t["graph"]["p224"])-time_ms(t["graph"][k]) for t in layers]
            result.setdefault(ctx,{})[k]=dict(us_saved=1000*mean(dt),wins=sum(v>0 for v in dt),
                changed_peak_fields=[r["different"][k]["peak"] for r in layers])
    return result


def layout(root):
    out={}
    ids=0
    for file in ["group_calibration","group_probe"]:
        data=read(root/"headCover"/(file+".json"))
        out[file]=dict(sha=data["sha"],ms={})
        for j,row in data["rows"].items():
            ids+=1
            times={}
            for k,v in row["checks"].items():
                if k=="risk": continue
                assert v["bad"]==row["checks"]["base"+k[4:]]["bad"]
                assert all(v[x] for x in ("num","den","flags","output"))
                times[k]=time_ms(row["timing"][k])
            out[file]["ms"][j]=times
    assert ids==14
    fail=read(root/"headProbe/group_probe.json")
    rec=fail["rows"]["144"]["checks"]["pair0"]
    assert not rec["den"]
    out["rejected_short_depth"]=dict(sha=fail["sha"],mass=rec["den_diff"],num=rec["num_diff"])
    return out


def screen(root):
    a=read(root/"dualg/test/history.json")
    out=dict(board=ident(a["uuid"]),sha=a["binary_sha256"])
    for idx in ("144","191"):
        out[idx]={}
        for k,v in a[idx].items():
            assert not any(v["unwritten"].values())
            if v["mass"]["bad"]:
                assert k=="frozen" and idx=="191" and v["fallback_tiles"]>0
            out[idx][k]=dict(ms=time_ms(v),nonfinite_before_guard=v["mass"]["bad"],repairs=v["fallback_tiles"],l2=v["before_fallback_l2"])
    return out


def combine(root):
    simple=pairing(root/"pairs11/pairing.json")
    simd=pairing(root/"pairsR/pairing.json")
    assert simd["binary"]==simple["binary"]==read(root/"pairs11/tail.json")["binary"]
    for n in ("24576","32768"):
        assert simd[n]==simple[n]
    guards=read(root/"pairsR/guard-ab.json")
    assert len(guards)==5
    for row in guards:
        assert row["count"]==512
        assert all(not d["neq"] and not d["unwritten"] for d in row["differences"].values())
        for r in row["times"].values():
            time_ms(r)
    return dict(recovery=panel_traffic(root),dual=compare_arms(root/"shadow/test/history.json"),
                admission=screen(root),transposed=layout(root),peak_sweep=sweep(root),
                raw_guard=guards,reference_guard_ab=simple,vector_guard_ab=simd)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--stress",nargs="*",type=Path)
    a=p.parse_args()
    out=combine(a.root)
    if a.stress:
        out["stress"]={s.stem:pairing(s,False) for s in a.stress}
    a.output.write_bytes((json.dumps(out,allow_nan=False,indent=2)+"\n").encode())
