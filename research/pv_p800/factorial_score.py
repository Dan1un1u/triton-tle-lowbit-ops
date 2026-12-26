"""Per-input effects of K640 INT8 and post-guard reduction, with both controls."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from crossover_score import stamp
from evidence import read, verify_options, validate_history, METRICS, dispatch_sample


def audit(path):
    t=read(path)
    board=verify_options(t)
    assert t["factorial"] and t["natural"] and t["switchback"] and not t.get("untimed_pv_shadow")
    rows=t["samples"]
    targeted=t.get("targeted_threshold",0)
    field="experiment_targeted" if targeted else "experiment_merge"
    assert len(rows)==384
    binary=rows[0]["long_history_sha256"]["32768"]
    assert set(t["table_hashes"])=={"24","29"}
    warm=t["switch_preheat"]
    assert len(warm)==8 and Counter((k,p,m) for k,p,s,m in warm)==Counter(
        (k,p,m) for k in ("memo","citations") for p in (24,29) for m in (0,1))
    times=np.zeros([96,4,3])
    records=[]
    for i in range(96):
        four=rows[i*4:i*4+4]
        assert all(row["experiment_index"]==i and (row["shard"],row["index"])==divmod(i,16)
                   for row in four)
        assert len({(row["input_hash"],row["domain"]) for row in four})==1
        rec=dict(input=four[0]["input_hash"],task=four[0]["domain"],arms={})
        for ordinal,row in zip((0,1,3,2),four):
            idx=(i+ordinal)%4
            merge=idx//2
            policy=29 if idx%2 else 24
            assert row["experiment_policy"]==policy and row[field]==merge
            dispatch=dispatch_sample(row)
            assert dispatch["policy"]==policy and dispatch.get("merge",0)==(1 if targeted else merge)
            assert dispatch.get("targeted",0)==targeted*merge
            assert stamp(dispatch["per_layer"])==t["table_hashes"][str(policy)]
            validate_history(row,binary)
            assert row["qk_calls"]==192 and row["graph_replays"]==127
            calls={int(k):v for k,v in row["prefill_repair_copy"]["calls"].items()}
            hits=row.get("repair_merges",{})
            if merge or targeted:
                assert set(hits)=={"8192","16384","24576","32768"}
                assert all(q==calls.get(int(k),0) for k,q in hits.items())
            else:
                assert not hits
            sec=[row[k] for k in METRICS]
            times[i,idx]=sec
            rec["arms"][idx]=dict(times=sec,correct=bool(row["score"]["correct"]),
                      calls=sum(calls.values()),merges=sum(hits.values()),
                      targeted=sum(row.get("repair_targeted",{}).values()),
                      windows=sum(row["prefill_repair_copy"]["windows"].values()))
        tags={r["experiment_policy"]:{} for r in four}
        for row in four:
            tags[row["experiment_policy"]][row[field]]=row["output_token_sha256"]
        rec["equal_tokens"]=[tags[p][0]==tags[p][1] for p in (24,29)]
        records.append(rec)
    assert len(set(r["input"] for r in records))==96 and np.isfinite(times).all() and (times>0.).all()
    out=dict(board=board,binary=binary,source=sha256(path.read_bytes()).hexdigest(),
          columns=METRICS,arms=["fp","int","fp_merge","int_merge"],
          distribution=dict(Counter(r["task"] for r in records)),preheat=warm,records=records,
          equal_tokens=np.asarray([r["equal_tokens"] for r in records]).sum(0).tolist(),
          means=times.mean(0).tolist(),correct=[sum(r["arms"][j]["correct"] for r in records) for j in range(4)])
    if targeted:
        out["arms"]=["fp_full","int_full","fp_rows","int_rows"]
        out["targeted_threshold"]=targeted
        for j in range(4):
            values=[r["arms"][j]["targeted"] for r in records]
            assert (sum(values)>0)==(j>=2)
    return out,times


def summarize(times):
    delta={
        "pv_only": times[:,0]-times[:,1],
        "pv_after_merge": times[:,2]-times[:,3],
        "merge_after_pv": times[:,1]-times[:,3],
        "merge_only": times[:,0]-times[:,2],
        "both": times[:,0]-times[:,3],
    }
    delta["pv_change_after_merge"]=delta["pv_after_merge"]-delta["pv_only"]
    rng=np.random.default_rng(261226)
    # Resample full 4-request Williams blocks, stratified by shard.
    blocks=(rng.integers(4,size=(20000,6,4))+4*np.arange(6)[None,:,None]).reshape(20000,-1)
    out={}
    for tag,v in delta.items():
        out[tag]={}
        for k,y in zip(METRICS,v.T*1000):
            replicates=y.reshape(24,4)[blocks].reshape(len(blocks),96)
            out[tag][k]=dict(mean=float(y.mean()),median=float(np.median(y)),wins=int((y>0).sum()),
                mean_ci95=np.percentile(replicates.mean(1),[2.5,97.5]).tolist(),
                median_ci95=np.percentile(np.median(replicates,axis=1),[2.5,97.5]).tolist(),
                by_shard=y.reshape(6,16).mean(1).tolist(),range=[float(y.min()),float(y.max())])
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    report,times=audit(a.input)
    report["saved_ms"]=summarize(times)
    if "targeted_threshold" in report:
        report["saved_ms"]={k.replace("merge","row_selection"):v for k,v in report["saved_ms"].items()}
    a.output.write_bytes((json.dumps(report,allow_nan=False,separators=(",",":"))+"\n").encode())
    for k,r in report["saved_ms"].items():
        print(k,[(round(a["median"],3),a["wins"]) for a in r.values()])
