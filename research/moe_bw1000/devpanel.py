"""Developer gate, never a substitute for an untouched 384-item comparison."""
import argparse
import math
from collections import Counter
from pathlib import Path
import statistics as st
from tally import read,save,sha,split,stage,T


def review(run):
    assert run["complete"] and run["natural"] and run["case_set"]==stage.PRIMARY
    assert run["sampling"]==dict(temperature=0.,min_tokens=0,max_tokens=128,ignore_eos=True)
    assert (run["input_tokens"],run["output_tokens"],run["chunk"])==(32768,128,8192)
    assert run["graph_mode"]==stage.GRAPH and run["dispatch"]["visible_devices"]==1
    assert all(run["options"][k]==v for k,v in stage.CHECKS.items())
    assert 0<len(run["samples"])<384
    for rec in run["samples"]:
        a=rec["audit"]
        assert [n for n in a["scheduled_items"] if n]==[8192]*4+[1]*127
        assert a["graph_replays"]==127 and a["frozen_output_steps"]==0
        assert all(0<rec[k]<600 and math.isfinite(rec[k]) for k in T)
    rows=run["samples"]
    order=[(r["shard"],r["index"],r["domain"],r["input_hash"]) for r in rows]
    assert len(set(v[-1] for v in order))==len(rows)
    counts=Counter(r["domain"] for r in rows)
    result=dict(n=len(rows),domains=dict(counts),correct={
        k:sum(int(r["score"]["correct"]) for r in rows if r["domain"]==k) for k in counts},
        mean_ms={k:st.fmean(r[k] for r in rows)*1e3 for k in T},
        median_ms={k:st.median(r[k] for r in rows)*1e3 for k in T},
        bus=run["dispatch"]["pci_bus_id"])
    if run["arm"]=="bf16":
        stage.verify_dispatch(run)
        assert run["aiter_prefill"]==192 and run["aiter_graph"]=={"1:10005+20000":48}
        assert run["solution"]=={"1":"10005+20000","8192":"13001+23001"}
        result.update({k:run[k] for k in ("solution","aiter_prefill","aiter_graph")})
    return result,order


def summary(path,model=None):
    base=path/"requests.json"
    fp=read(base)
    assert fp["arm"]=="bf16"
    ref,source=review(fp)
    data=dict(development=True,reference=sha(base),arms={"bf16":ref},replays=127)
    if model is None: return data
    m=model/"requests.json"
    arms,plan=split(m)
    data.update(source=sha(m),study=plan["study"]["source"],overrides=plan.get("decode_pair"))
    raw=arms["s296"]["samples"]
    for name,r in arms.items():
        res,case=review(r)
        assert case==source and ref["bus"]==res["bus"]
        res.update(speed_over_bf16={k:ref["mean_ms"][k]/res["mean_ms"][k] for k in T},
                   same_as_s296=sum(x["output_hash"]==y["output_hash"]
                                    for x,y in zip(r["samples"],raw,strict=True)),
                   gap_to_2p10_ms=res["mean_ms"]["wall_s"]-ref["mean_ms"]["wall_s"]/2.1)
        data["arms"][name]=res
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("official",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--model",type=Path)
    a=p.parse_args()
    save(a.dest,summary(a.official,a.model))
