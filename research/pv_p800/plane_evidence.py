"""Reproduce the grouping and activation tables using aggregate, non-content data."""
import argparse
import json
from math import sqrt
from statistics import mean, median
from pathlib import Path

from evidence import read
from exposure_evidence import compare_arms

ALL=set(range(96,192))


def clocked(root,filename,plans,expect=ALL):
    run=read(root/filename)
    sha=run["binary"]
    proof=read(root/"proof.json")
    assert sha==proof["binary"]
    obs=run["rows"]
    assert set(map(int,obs))==expect
    result=dict(sha=sha,board=proof["board"],source=filename)
    for base in (96,144):
        block={i:obs[str(i)] for i in sorted(expect) if base<=i<base+48}
        if not block:
            continue
        values={}
        for key in ["fp"]+plans:
            tag="tuned_"+key
            rows=[d[tag] for d in block.values()]
            damage={i:sqrt(d[tag]["pivot"][0]/d[tag]["pivot"][1]) for i,d in block.items()}
            worst=max(damage,key=damage.get)
            entry=dict(layers=len(rows),pair_caps_mean=mean(n for d in rows for n in d["caps"]),
              max_error=damage[worst],which=worst,failures=[i for i,r in damage.items() if r>=.01],
              pooled=sqrt(sum(d["pivot"][0] for d in rows)/sum(d["pivot"][1] for d in rows)),
              repairs=sum(d["tiles"] for d in rows),changed_repairs=sum(d[tag]["tiles"]!=d["tuned_fp"]["tiles"] for d in block.values()))
            if all("timing" in d for d in block.values()):
                for q in ("core","repaired"):
                    vectors=[d["timing"][tag+"_"+q] for d in block.values()]
                    assert all(len(t["samples_ms"])==9 and median(t["samples_ms"])==t["ms"] for t in vectors)
                    entry[q+"_ms"]=sum(t["ms"] for t in vectors)
                    entry[q+"_saved_ms"]=sum(d["timing"]["tuned_fp_"+q]["ms"] for d in block.values())-entry[q+"_ms"]
            values[key]=entry
        result[str(8192*(1+base//48))]=values
    return result


def collect(root,key,nested=True):
    out={}
    for f in sorted(root.glob(key+"-*.json")):
        item=read(f)
        if nested:
            assert item["seed"]==3 and item["groups"]==32
            levels=item["limits"]
            item=item["rows"]
        assert not set(out)&set(item)
        out.update(item)
    assert set(map(int,out))==ALL
    return (out,levels) if nested else out


def dynamic(root,key):
    rows,levels=collect(root,key)
    totals={}
    for mode in ("peak","elide"):
        dst=totals[mode]={}
        for e in [-20,-16,-15,-14,-13]:
            i=levels.index(2.**e)
            per={}
            total=0
            for idx,v in rows.items():
                numerator=sum(x["values"][mode][i][0] for x in v)
                total+=sum(x["values"][mode][i][2] for x in v)
                per[int(idx)]=sqrt(numerator/sum(x["energy"] for x in v))
            pos=max(per,key=per.get)
            dst[e]=dict(share=total/sum(x["pairs"] for v in rows.values() for x in v),
                        worst=per[pos],maximum_layer=pos,fail=sorted(k for k,v in per.items() if v>=.01))
    return totals


def coincident(root):
    rows=collect(root,"sharing",False)
    result={}
    for u in ("-16","-15","-14","-13"):
        all_groups=[h[u] for v in rows.values() for h in v]
        def total(name):
            return sum(x[name] for x in all_groups)
        n=total("n")
        full=total("entire_pair")
        assert n==sum(sum(t["dist"]) for t in all_groups)
        assert total("covered")==sum(sum(k*c for k,c in enumerate(t["dist"])) for t in all_groups)
        result[u]=dict(v_panels=n,banks=16*n,eligible=total("covered")/(16*n),
            mixed_panels=total("mixed_v")/n,same_budget=full/n,within_task=total("within")/(2*n),
            same_ordinal=total("same_head")/(2*n),max_reorder=total("oracle_head")/n)
    return result


def performance_report(root):
    phases={}
    for name in ("l3","burst3","band9"):
        path=root/name
        b=read(path/"proof.json")
        p=read(path/"roles-fenced.json")
        waves={}
        for i in ("144","191"):
            f=read(path/f"k640-waves-{i}.json")
            r=read(path/f"waves-{i}.json")
            assert f["sha256"]==p[i]["hashes"]["production"]==b["binary"]
            assert all(p[i]["equal"].values())
            waves[i]={t:dict(jobs=f["waves"][t]["jobs"],medians_us=v["traced_units"]["0"]["medians"],
                  rounds=v["traced_units"]["0"]["rounds"]) for t,v in r.items()}
        phases[name]=dict(board=b["board"],binary=b["binary"],trace=waves,clocks=p,asm=read(path/"assembly.json"))
    return phases


def analyze(root):
    data=root/"saturation"
    fit=read(data/"all-fit.json")
    result={
        "bank_pairs":coincident(data),
        "moving_threshold":{mode:dynamic(data,mode) for mode in ("extra","memo","program","stream","repeat")},
        "head_packing":{**fit,"plans":{k:{u:v for u,v in rec.items() if u not in ("caps","permutation")}
                                       for k,rec in fit["plans"].items()}},
        "main_ab":{t:clocked(root/t,"matched.json",["9" if t=="band9" else "1"]) for t in ("l3","band9")},
        "stress":{t:clocked(root/"band9",t+".json",["8","9","10"]) for t in ("stream","repeat")},
        "mac":compare_arms(root/"issue1/test/history.json"),
        "activity":performance_report(root),
        "full_replay":{}
    }
    for tag in ("burst3","u3fp","burstfp"):
        result.setdefault("device_sweep",{})[tag]=read(root/tag/"proof.json")
    assert result["device_sweep"]["burst3"]["binary"]==result["device_sweep"]["u3fp"]["binary"]
    assert len({a["board"] for a in result["device_sweep"].values()})==1
    for tag in ("qfive","burst3","band9"):
        stack=read(root/tag/"stack.json")
        assert len(stack["rows"])==192
        assert stack["k640"]==read(root/tag/"proof.json")["binary"]
        result["full_replay"][tag]={k:v for k,v in stack.items() if k!="rows"}
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    x=p.parse_args()
    x.output.write_bytes((json.dumps(analyze(x.root),indent=2,allow_nan=False)+"\n").encode())
