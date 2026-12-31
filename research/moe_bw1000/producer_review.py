"""Check the full packet path and exclude intentionally incomplete stores."""
from pathlib import Path
import argparse
import json
from summary import timing,summarize
from ffn_word_distance import certify
from ffn_producer_packet import CHOICES


def review(job,source):
    def read(p):return json.loads(p.read_bytes())
    x=read(job/"ffn-producer.json")
    plan=read(job/"ffn-plan.json")
    a=read(source/"ffn-lab.json")
    assert a["verified"] and x["verified"] and x["stage"] in ("M249","M256")
    assert all(a[k]==x[k] for k in ("bus","ref","index"))
    assert plan["study"]["source"]==x["study"] and plan["study"]["verified"]
    assert plan["overlay"]==x["contracts"] and x["ref"]==plan["ref"]["source"]
    assert x["proof"]==certify() and x["no_codes"]==["bytes","bound"]
    assert x["text"]["raw"]==x["text"]["reserve"] and x["text"]["raw"]!=x["text"]["packed"]
    for n,k in [("raw","gate"),("guarded","encode"),("down","down")]:
        assert x["binaries"][n]==a["binaries"]["p_duet"][k]
    modes=["guarded","r4","r8","r16"]
    choices=CHOICES
    if x["stage"]=="M256":
        assert x["text"]["packed"]!=x["text"]["private"]!=x["text"]["raw"]
        choices=(*CHOICES,"private")
        modes=["guarded","r8","lane4","lane8","lane16"]
    out={k:x[k] for k in ("bus","study","index","ref","stage","binaries","isa","text","proof","no_codes","delivery")}
    out.update(timing={},diagnostic=True)
    for which in ("producer","consumer","handoff","from_topk"):
        records=x["tests"]
        assert [v["site"]for v in records]==[0,60,120,191]
        trial=[]
        for v in records:
            assert v["packet_exact"] and v[which]["graph_batch"]==3 and v[which]["graph_replay_verified"]
            assert set(v["checks"])==set(modes)
            assert all(r["exact"] and r["ok"] and r["output_l2"]<.01 for r in v["checks"].values())
            t=timing(v[which])
            assert list(t)==(list(choices) if which=="producer" else modes)
            assert all(len(times)==x["rounds"]>=21 for times in t.values())
            trial.append(t)
        out["timing"][which]=summarize(trial)
    out["worst_l2"]=max(r["output_l2"] for z in x["tests"] for r in z["checks"].values())
    out["exact"]=True
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("job","source","output"):parser.add_argument(k,type=Path)
    args=parser.parse_args()
    result=review(args.job,args.source)
    with args.output.open("x") as f:json.dump(result,f,allow_nan=False)
