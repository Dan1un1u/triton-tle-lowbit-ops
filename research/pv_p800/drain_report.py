"""Tie graph times, trace intervals and local-cycle probes to the same tensors.

Use a paired *input* control, not differences in the number of repairs across
model runs. Counters are an explanation for the graph timing, not a substitute.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

PRIMARY = ("ordinary","alias","stream")
EXTRA = ("ordinary","stream","pipe","split")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def series(path, order, state):
    raw=load(path)
    assert raw["source"]=="p800_history_640_depth3"
    assert tuple(raw["symbols"])==order and len(set(raw["symbols"].values()))==len(order)
    assert raw["symbols"]["ordinary"]==state["k640"]
    assert list(map(int,raw["rows"]))==list(range(96,192))
    rows=[]
    for label,rec in raw["rows"].items():
        a=state["rows"][label]
        assert rec["before_after"] and rec["source"]==a["source"]
        assert rec["tiles"]==a["repairs"]
        i=int(label)%len(order)
        assert tuple(rec["timing"])==order[i:]+order[:i]
        row=dict(index=int(label),input=a["source"],repairs=rec["tiles"],ms={})
        for tag,t in rec["timing"].items():
            assert len(t["samples_ms"])==9 and 0<median(t["samples_ms"])==t["ms"]<100.
            row["ms"][tag]=t["ms"]
        rows.append(row)
    return dict(source=digest(path),board=raw["board"],symbols=raw["symbols"],
                records=rows,summary=summarize(rows,order))


def summarize(rows, order):
    assert [r["index"] for r in rows]==list(range(96,192))
    assert len({r["input"] for r in rows})==96
    assert all(set(r["ms"])==set(order) and all(0<x<100 for x in r["ms"].values())
               for r in rows)
    out={}
    for ctx,samples in (("24576",rows[:48]),("32768",rows[48:]),("all",rows)):
        combined={}
        for tag in order:
            saved=[(r["ms"]["ordinary"]-r["ms"][tag])*1000 for r in samples]
            combined[tag]=dict(total_ms=sum(r["ms"][tag] for r in samples),saved_ms=sum(saved)/1000,
                               median_us=median(saved),min_us=min(saved),max_us=max(saved),
                               faster=sum(z>0 for z in saved))
        out[ctx]=combined
    return out


def analyze(root, archived, extra=False):
    state=load(archived)
    assert state["first"]==0 and state["last"]==192
    baseline=series(root/"ordinary/all.json",PRIMARY,state)
    data=dict(matched_stack=digest(archived),base=baseline,probe={},activity={})
    if extra:
        other=series(root/"ordinary/split-all.json",EXTRA,state)
        for arm in set(EXTRA)&set(PRIMARY):
            assert other["symbols"][arm]==baseline["symbols"][arm]
        assert other["board"]==baseline["board"]
        data["extra"]=other
    descriptors={}
    for arm in PRIMARY:
        run=root/arm
        tick_path=run/"ticks.json"
        timed=load(tick_path)
        assert timed["board"]==baseline["board"]
        data["probe"][arm]=dict(source=digest(tick_path),layers={})
        data["activity"][arm]={}
        for layer in ("144","191"):
            row=timed[layer]
            tensor=state["rows"][layer]["source"]
            assert row["source"]==tensor
            assert set(row["equal"])=={"num","mass","peak","flags","out"} and all(row["equal"].values())
            assert row["hashes"]["production"]==baseline["symbols"][arm]!=row["hashes"]["fenced"]
            assert row["cycles"]["pairs"]==224
            reduced=dict(binary=row["hashes"]["fenced"],cycles=row["cycles"],ms={})
            for key,d in row["timing"].items():
                assert len(d["samples_ms"])==9 and d["ms"]==median(d["samples_ms"])
                reduced["ms"][key]=d["ms"]
            data["probe"][arm]["layers"][layer]=reduced
            raw=run/("k640-waves-"+layer+".json")
            stats=run/("meter-"+layer+".json")
            w,prof=load(raw),load(stats)
            assert w["sha256"]==baseline["symbols"][arm] and w["replay_sha256"]==tensor
            assert sha256(w["uuid"].encode()).hexdigest()[:12]==baseline["board"]
            audit=dict(source=digest(raw),summary=digest(stats))
            for name in ("paired","single"):
                res=w["waves"][name]
                assert len(res["jobs"])==12 and descriptors.setdefault((name,layer),res["jobs"])==res["jobs"]
                assert all((n<0)==(name=="paired") for n in res["jobs"])
                assert len(res["samples_ms"])==5 and res["median_ms"]==median(res["samples_ms"])
                assert prof[name]["launches"]==12
                unit=prof[name]["traced_units"]["0"]
                assert unit["rounds"]==len(unit["samples"]) and unit["rounds"]>=4
                for key,z in unit["medians"].items():
                    assert z==median(s[key] for s in unit["samples"])
                for s in unit["samples"]:
                    assert 0<=s["retire_overlap_mac"]<=min(s["mac"],s["dmao"]+s["rs"])+1.e-6
                audit[name]=dict(event_us=res["median_ms"]*1000,unit0=unit["medians"],rounds=unit["rounds"])
            data["activity"][arm][layer]=audit
    return data


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("sweep",type=Path)
    p.add_argument("stack",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--extra",action="store_true")
    opts=p.parse_args()
    assert __debug__
    result=analyze(opts.sweep,opts.stack,opts.extra)
    for arm in ("base","extra"):
        if arm in result:
            for tag,details in result[arm]["summary"]["all"].items():
                print(tag,details["total_ms"],details["saved_ms"],details["faster"])
    opts.output.write_bytes((json.dumps(result,allow_nan=False,separators=(",",":"))+"\n").encode())
