"""Supplementary slot-level diagnostics. Keep the official all-eight EM intact."""
import argparse
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer
from components import MODEL
from export import load, dump

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"benchmarks/kunlun_p800/evaluation"))
from lookup import score
from holdout_prepare import digest, fingerprint


def evaluate(tokens,items,r):
    domain,prompt,gold,pos=items[r["case"]]
    assert domain=="lookup" and fingerprint(prompt)==r["input_hash"]
    result=score(tokens,r["ids"],gold,pos)
    assert r["score"]["correct"] == result["exact"]
    assert r["score"]["fields"] == result["correct"]/8
    windows=[int(p)//4096 for p in pos]
    assert sorted(windows)==list(range(8))
    preds=result["predicted"]
    slots={k:[] for k in ("ordered","retrieved","rank")}
    for i in sorted(range(8),key=lambda i:windows[i]):
        slots["ordered"].append(int(result["ordered"][i]))
        slots["retrieved"].append(int(gold[i] in preds))
        slots["rank"].append(i)
    assert sum(slots["retrieved"])==result["retrieved"]
    return dict(case=r["case"],outputs=len(preds),unique=len(set(preds)),
                em=int(result["exact"]),page=r["page"],ordered=slots["ordered"],
                found=slots["retrieved"],response_order=slots["rank"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("models",type=Path)
    p.add_argument("panel",type=Path)
    p.add_argument("runs",nargs="+",type=Path)
    args=p.parse_args()
    assert not args.out.exists()
    with (args.panel/"questions.jsonl").open(encoding="utf-8") as stream:
        data={j:item for j,line in enumerate(stream) if (item:=json.loads(line))[0]=="lookup"}
    tok=AutoTokenizer.from_pretrained(str(args.models/MODEL),local_files_only=True)
    joined={}
    modes={}
    for run in args.runs:
        content=load(run/"results/study.json")
        assert content["completed"] and not content.get("teacher_forced",False)
        assert digest(args.panel/"manifest.json")==content["config"]["dataset"]
        for row in content["samples"]:
            if row["domain"]!="lookup" or row["phase"]!="main":
                continue
            rec=evaluate(tok,data,row)
            existing=joined.setdefault(rec["case"],(rec["page"],rec["response_order"]))
            assert existing == (rec["page"],rec["response_order"])
            modes.setdefault(row["arm"],[]).append(rec)
    for name,items in modes.items():
        assert len({r["case"] for r in items})==len(items)
        ordered=[sum(r["ordered"][i] for r in items) for i in range(8)]
        raw=[sum(r["found"][i] for r in items) for i in range(8)]
        clean=sum(r["outputs"]==8 for r in items)
        print(name,len(items),sum(ordered),sum(raw),clean,ordered,flush=True)
    dump(args.out,modes)


if __name__=="__main__":
    main()
