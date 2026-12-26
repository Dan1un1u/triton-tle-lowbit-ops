"""Compare grouping and intermediate precision for guarded rows only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


def summarize(root):
    details={}
    boards=set()
    cells={f"{i}-{n}" for i in (47,95,143,191) for n in (1,4,8,13,31,32,96)}
    for name in ("group","values"):
        file=root/(name+".json")
        data=json.loads(file.read_bytes())
        flags=(data["pre"],data["wide"],data["thin"],data["query"])
        assert flags==((3,False,False,128) if name=="group" else (1,False,True,128))
        boards.add(data["board"])
        cases=data["data"]
        assert set(cases)==cells
        for key,case in cases.items():
            for arm,t in case["timing"].items():
                vals=t["samples_ms"]
                assert len(vals)==9 and min(vals)>0 and all(map(math.isfinite,vals))
                assert median(vals)==t["ms"]
            for arm,row in case["differences"].items():
                assert row["rows"]==int(key.split("-")[1])*128 and 0<=row["l2"]<.01
            if name=="group":
                assert case["differences"]["D128"]==case["differences"]["D256"]==case["differences"]["D512"]
        statistics={}
        controls=["control","D128"] if name=="group" else ["control"]
        for base in controls:
            for cand in next(iter(cases.values()))["differences"]:
                if cand==base:
                    continue
                diff=[1000*(t["timing"][base]["ms"]-t["timing"][cand]["ms"]) for t in cases.values()]
                statistics[f"{cand}_against_{base}"]=dict(saved_us_median=median(diff),
                   wins=sum(u>0 for u in diff),experiments=len(diff),
                   max_l2=max(t["differences"][cand]["l2"] for t in cases.values()))
        details[name]=dict(source=sha256(file.read_bytes()).hexdigest(),group_pre=flags[0],
                            cases=cases,metrics=statistics)
    assert len(boards)==1
    return dict(board=boards.pop(),trials=details)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    result=summarize(a.root)
    a.out.write_bytes((json.dumps(result,allow_nan=False,separators=(",",":"))+"\n").encode())
