"""Cross-check direct BF16-inlet calibration with and without double encoding."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from evidence import read, verify_options


def summarize(root):
    raw=root/"results/direct.json"
    control=read(raw)
    board=verify_options(control)
    inputs=control["synthetic_diagnostics"]
    assert len(inputs)==3 and [c["name"] for c in inputs]==["memo","bilingual","citations"]
    assert not control["samples"] and len({c["digest"] for c in inputs})==3
    first=inputs[0]
    assert len(set(first["history"].values()))==1
    assert set(first["history"])==set(first["dispatch"])=={"24576","32768"}
    policy=first["dispatch"]["32768"]
    assert policy["policy"]==29 and policy["merge"]==1
    files={}
    result={}
    ids=set()
    for c in inputs:
        assert c["graph_replays"]==127 and c["layers"]==list(range(144,192))
        assert c["history"]==first["history"] and c["dispatch"]==first["dispatch"]
        name=c["name"]
        data={}
        for path in sorted(root.glob(f"basis-{name}-*-of-*.json")):
            doc=read(path)
            assert doc["domain"]==name and doc["banks"]==8
            assert sorted(map(int,doc["layers"]))==list(range(doc["rank"],48,doc["workers"]))
            ids.add((doc["key_table"],doc["value_table"],doc["banks"],doc["source"]))
            assert not (set(data)&set(doc["layers"]))
            files[path.name]=sha256(path.read_bytes()).hexdigest()
            data.update(doc["layers"])
        assert set(map(int,data))==set(range(48)) and len(ids)==1
        n=0
        summaries=[]
        operators=set(data["0"]["sums"])
        for i,d in data.items():
            heads=list(d["heads"].values())
            assert len(heads)==4 and all(h["rows"]==512 for h in heads)
            n+=sum(h["rows"] for h in heads)
            assert operators==set(d["sums"])
            summaries+=heads
        def stat(tag):
            pairs=[data[str(i)]["sums"][tag] for i in range(48)]
            assert all(a>=0 and b>0 and math.isfinite(a+b) for a,b in pairs)
            ratio=[math.sqrt(a/b) for a,b in pairs]
            return dict(energy_l2=math.sqrt(sum(t[0] for t in pairs)/sum(t[1] for t in pairs)),
                        median=median(ratio),peak=max(ratio),layers_over_one_percent=sum(v>=.01 for v in ratio),
                        per_layer=ratio)
        result[name]=dict(stratified_rows=n,prompt_digest=c["digest"],
                checks={k:max(t["checks"][k] for t in summaries) for k in summaries[0]["checks"]},
                clip={k:max(t[k] for t in summaries) for k in ("v_clip","k_clip","center_extra")},
                stats={key:stat(key) for key in sorted(operators)})
    key,value,banks,script=next(iter(ids))
    return dict(board=board,synthetic=True,timed=False,raw=sha256(raw.read_bytes()).hexdigest(),
                k640=first["history"]["32768"],policy=policy["policy"],
                tables=dict(key=key,value=value),cpu=script,banks=banks,parts=files,cases=result,
                definition="CPU FP32 stable softmax. Compare with actual dynamic pages except *_vs_pre_cache, which uses the BF16 inlet before page encoding.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    summary=summarize(args.root)
    args.out.write_bytes((json.dumps(summary,allow_nan=False,separators=(",",":"))+"\n").encode())
    for tag in summary["cases"]["memo"]["stats"]:
        print(tag,*[round(row["stats"][tag]["energy_l2"]*100,4) for row in summary["cases"].values()])
