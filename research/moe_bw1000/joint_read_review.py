"""Export M259 after checking both producer and consumer in the same run."""
from pathlib import Path
import argparse
import json
from summary import timing,summarize
from ffn_joint_read import MODES
from ffn_budget import program
from ffn_duet_live import OPTIONS_BY_KEY


def review(job,source):
    def read(p):return json.loads(p.read_bytes())
    x=read(job/"ffn-merge-exit.json")
    plan=read(job/"ffn-plan.json")
    a=read(source/"ffn-knee.json")
    assert a["verified"] and x["verified"] and x["stage"]=="M259" and x["diagnostic"]
    assert all(a[k]==x[k] for k in ("bus","ref","index"))
    assert plan["study"]["source"]==x["study"] and plan["study"]["verified"]
    assert plan["overlay"]==x["contracts"] and x["ref"]==plan["ref"]["source"]
    assert x["down"]["code"]==OPTIONS_BY_KEY["write_s"][0]
    assert x["down"]["schedule"]["sites"]==16 and not x["down"]["spills"]
    out={k:x[k] for k in ("stage","diagnostic","verified","ref","index","study","bus","rounds","isa","down")}
    out.update(timing={},exact=True,sites=[v["site"] for v in x["tests"]])
    assert out["sites"]==[0,60,120] and list(x["isa"])==list(MODES)
    assert all(x["isa"]["base"][k]==v for k,v in program("joint").items())
    assert x["isa"]["base"]["sha256"]==a["isa"]["joint"]["original_four"]["sha256"]
    assert len(set(v["code"] for v in x["isa"].values()))==len(MODES)
    for k,v in x["isa"].items():
        assert v["lds"]==16384 and v["limit"]["blocks_per_cu"]==4
        assert v["vgprs"]==(80 if "gamma" in k else 76)
        assert not v["scratch"] and not v["spills"]
    for part in ("joint","down_joint"):
        group=[]
        for v in x["tests"]:
            z=v[part]
            assert v["exact"] and v["activation_checked"] and z["graph_replay_verified"] and z["graph_batch"]==3
            t=timing(z)
            assert tuple(t)==MODES and all(len(b)==x["rounds"]>=21 for b in t.values())
            group.append(t)
        out["timing"][part]=summarize(group)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("job","reference","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    out=review(a.job,a.reference)
    with a.out.open("x") as f:json.dump(out,f,allow_nan=False)
