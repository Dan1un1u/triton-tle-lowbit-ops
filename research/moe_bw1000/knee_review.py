"""A paired within-site audit. Reordered controls always exclude placement."""
from pathlib import Path
import argparse,json
from summary import timing,summarize


def review(job,source):
    def read(p):return json.loads(p.read_bytes())
    x=read(job/"ffn-knee.json")
    plan=read(job/"ffn-plan.json")
    a=read(source/"ffn-norm-exit.json")
    assert a["verified"] and x["verified"] and x["stage"]=="M254" and x["same_output"]
    assert all(a[k]==x[k] for k in ("bus","ref","index","grid"))
    assert plan["study"]["source"]==x["study"] and plan["study"]["verified"]
    assert plan["overlay"]==x["contracts"] and x["ref"]==plan["ref"]["source"]
    out={k:x[k] for k in ("stage","diagnostic","verified","ref","index","study","bus","rounds","isa","grid")}
    out.update(timing={},matched={},preordered_excludes_placement=True)
    for which in ("post","joint"):
        rows=[v for v in x["tests"] if which in v]
        assert [v["site"]for v in rows]==[0,60,120,191][:4-int(which=="joint")]
        keys=x["isa"][which]
        assert len(keys)==(4 if which=="post" else 8)
        for tag,t in keys.items():
            k=which+"_"+tag.split("_")[0]
            assert t["sha256"]==a["binaries"][k]["sha256"]
            assert t["lds"]==(16384 if "_four" in tag else 16)
            assert not t["spills"] and not t["scratch"]
        group=[]
        for v in rows:
            t=timing(v[which])
            assert v["exact"] and v[which]["graph_batch"]==3 and v[which]["graph_replay_verified"]
            assert list(t)==list(keys) and all(len(z)==x["rounds"]>=21 for z in t.values())
            group.append(t)
        out["timing"][which]=summarize(group)
        out["matched"][which]=summarize([{k:g[k] for k in keys if "_four" in k} for g in group])
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("job","reference","out"):parser.add_argument(k,type=Path)
    a=parser.parse_args()
    result=review(a.job,a.reference)
    with a.out.open("x") as f:json.dump(result,f,allow_nan=False)
