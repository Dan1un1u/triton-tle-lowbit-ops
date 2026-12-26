"""Balanced paired diagnostic for the effect of the integer windows only."""
import argparse
from collections import Counter
from pathlib import Path
import json
import math
from hashlib import sha256
import numpy as np
from evidence import read, verify_options, validate_history, METRICS, dispatch_sample


def stamp(rows):
    return sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()


def analyze(path):
    t=read(path)
    assert t["switchback"] and t["natural"] and not t.get("untimed_pv_shadow")
    board=verify_options(t)
    s=t["samples"]
    assert len(s)==192
    binary=s[0]["long_history_sha256"]["32768"]
    pairs=[]
    tags=t["table_hashes"]
    assert len(set(tags.values()))==len(tags)==2
    active,=set(map(int,tags))-{24}
    assert active in (26,29)
    for i in range(96):
        a,b=s[2*i:2*i+2]
        assert (a["shard"],a["index"])==divmod(i,16)
        assert all(a[k]==b[k] for k in ("input_hash","domain","shard","index"))
        assert [a["experiment_policy"],b["experiment_policy"]]==([24,active] if i%4 in (0,3) else [active,24])
        data={}
        for row in (a,b):
            assert row["experiment_index"]==i
            assert row["qk_calls"]==192 and row["graph_replays"]==127
            validate_history(row,binary)
            dispatch=dispatch_sample(row)
            plan=dispatch["policy"]
            assert plan==row["experiment_policy"] and stamp(dispatch["per_layer"])==tags[str(plan)]
            assert bool(np.asarray(dispatch["per_layer"]).any())==(plan==active)
            secs=[row[k] for k in METRICS]
            assert all(math.isfinite(x) and x>0 for x in secs)
            data[plan]=dict(seconds=secs,correct=bool(row["score"]["correct"]),
                fallback=sum(row["prefill_repair_copy"]["windows"].values()))
        pairs.append(dict(sha=a["input_hash"],domain=a["domain"],first=a["experiment_policy"],
                tokens_equal=a["output_token_sha256"]==b["output_token_sha256"],arms=data))
    assert len({r["sha"] for r in pairs})==len(pairs)
    diff=np.array([[(x-y)*1000 for x,y in zip(r["arms"][24]["seconds"],r["arms"][active]["seconds"])]
                   for r in pairs])
    y=np.array([r["first"]==active for r in pairs])
    # Adjacent four-pair blocks contain both orders exactly twice. Sample
    # whole blocks to preserve the deterministic switchback pattern.
    rnd=np.random.default_rng(261226)
    boot=rnd.integers(0,24,(20000,24))
    means=diff.reshape(24,4,3).mean(1)[boot].mean(1)
    summary={}
    preheat=t.get("switch_preheat",[])
    if preheat:
        assert [(k,int(a)) for k,a,s in preheat]==[("memo",active),("memo",24),("citations",24),("citations",active)]
    for i,key in enumerate(METRICS):
        d=diff[:,i]
        # Record the complete distribution, even if a compiler warm-up
        # escaped preheating. Retain every pair in both CIs.
        mids=np.median(d.reshape(24,4)[boot].reshape(len(boot),-1),axis=1)
        summary[key]=dict(mean_ms=float(d.mean()),median_ms=float(np.median(d)),
            median_ci95_ms=np.percentile(mids,[2.5,97.5]).tolist(),
            first_ms=float(d[0]),range_ms=[float(d.min()),float(d.max())],
            ci95_ms=np.percentile(means[:,i],[2.5,97.5]).tolist(),
            wins=int((d>0).sum()),int_first_ms=float(d[y].mean()),int_second_ms=float(d[~y].mean()),
            by_shard_ms=d.reshape(6,16).mean(1).tolist())
    return dict(board=board,k640=binary,source_sha=sha256(path.read_bytes()).hexdigest(),tables=tags,
          same_generation=sum(r["tokens_equal"] for r in pairs),tasks=dict(Counter(r["domain"] for r in pairs)),
          preheat=preheat,saved=summary,pairs=pairs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    summary=analyze(args.run)
    print(summary["saved"])
    args.output.write_bytes((json.dumps(summary,allow_nan=False,separators=(",",":"))+"\n").encode())
