"""Independent paired audit of the two production binaries and both PV tables."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

from crossover_score import stamp
from evidence import read, verify_options, validate_history, METRICS, dispatch_sample
from prepare_cases import ORDERED_INPUTS

EVIDENCE=Path(__file__).resolve().parent/"evidence"
ARMS=["old_fp","old_int","stream_fp","stream_int"]


def analyze(path, provenance=EVIDENCE/"drain.json"):
    d=read(path)
    board=verify_options(d)
    assert not d.get("repeat_writebacks") and d["drain_experiment"] and d["natural"] and not d.get("untimed_pv_shadow")
    labels=read(provenance)["base"]["symbols"]
    waves=[labels[k] for k in ("ordinary","stream")]
    assert waves==d["binaries"] and len(set(waves))==2
    tables=d["table_hashes"]
    assert set(tables)=={"24","29"} and len(set(tables.values()))==2
    items=d["samples"]
    n=len(items)//4
    assert n in (4,96,384) and len(items)==4*n
    per=4 if n==4 else n//6
    ids=[]
    ledger=[]
    for i in range(n):
        group=items[4*i:4*i+4]
        assert len({(r["input_hash"],r["domain"]) for r in group})==1
        ids.append(group[0]["input_hash"])
        rec=dict(input=ids[-1],domain=group[0]["domain"],arms=[None]*4)
        for k,r in zip((0,1,3,2),group):
            j=(i+k)%4
            drain=j//2
            policy=(24,29)[j%2]
            assert (r["shard"],r["index"])==divmod(i,per)
            assert r["experiment_index"]==i and r["experiment_policy"]==policy and r["experiment_drain"]==drain
            cfg=dispatch_sample(r)
            assert cfg["policy"]==policy and stamp(cfg["per_layer"])==tables[str(policy)]
            assert cfg["targeted"]==8 and cfg["merge"]==1 and cfg["bind_rows"]
            assert r["graph_replays"]==127 and r["qk_calls"]==192
            validate_history(r,waves[drain])
            rec["arms"][j]=dict(seconds=[r[t] for t in METRICS],
                 digest=r["output_token_sha256"],correct=r["score"]["correct"],
                 repairs=[r["prefill_repair_copy"]["windows"].get(str(ctx*8192),0) for ctx in range(1,5)],
                 targeted=sum(r.get("repair_targeted",{}).values()))
        ledger.append(rec)
    assert len(set(ids))==n
    suite=sha256("".join(ids).encode()).hexdigest()
    if n==384:
        assert suite==ORDERED_INPUTS
    return dict(board=board,source=sha256(path.read_bytes()).hexdigest(),binaries=waves,
                tables=tables,arm_order=ARMS,suite=suite,records=ledger,summary=compute(ledger))


def compute(records):
    x=np.array([[item["seconds"] for item in row["arms"]] for row in records])*1000.
    n=len(records)
    assert n in (4,96,384) and x.shape==(n,4,3) and np.isfinite(x).all() and x.min()>0
    assert set(ARMS)=={"old_fp","old_int","stream_fp","stream_int"}
    labels=np.array([[item["correct"] for item in row["arms"]]for row in records],dtype=int)
    out=dict(samples=n,means_ms=x.mean(0).tolist(),hits=labels.sum(0).tolist(),
             domain_counts=dict(Counter(row["domain"] for row in records)),matches={},effects={})
    for left,right in [(0,2),(1,3),(0,1),(2,3)]:
        comp=lambda a,b:(int(a["digest"]==b["digest"]),int(a["correct"]==b["correct"]),
                          int(a["repairs"]==b["repairs"] and a["targeted"]==b["targeted"]))
        counts=np.array([comp(r["arms"][left],r["arms"][right]) for r in records]).sum(0)
        out["matches"][f"{ARMS[left]}-{ARMS[right]}"]=dict(zip(
                         ("identical_tokens","equal_correctness","equal_repair_counts"),counts.tolist()))
    if n==4:
        return out
    effects=dict(pv=x[:,0]-x[:,1],pv_after_stream=x[:,2]-x[:,3],
                 stream=x[:,0]-x[:,2],stream_after_pv=x[:,1]-x[:,3],both=x[:,0]-x[:,3])
    effects["interaction"]=effects["both"]-effects["pv"]-effects["stream"]
    rng=np.random.default_rng(261226)
    width=n//24
    # Preserve all four sequence positions together. Do not draw individual arms.
    blocks=rng.integers(width,size=(20000,6,width))+width*np.arange(6)[None,:,None]
    out.update(blocks_per_shard=width,seed=261226,replicates=len(blocks))
    for name,measure in effects.items():
        entries={}
        for key,values in zip(METRICS,measure.T):
            batch=values.reshape(-1,4).mean(1)
            means=batch[blocks].mean((1,2))
            entries[key]=dict(mean_ms=float(values.mean()),median_ms=float(np.median(values)),
                               wins=int((values>0).sum()),mean_ci95_ms=np.percentile(means,[2.5,97.5]).tolist(),
                               by_shard=values.reshape(6,-1).mean(1).tolist(),
                               by_position=values.reshape(-1,4).mean(0).tolist())
        out["effects"][name]=entries
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    trial=analyze(args.path)
    print("Requests",trial["summary"]["samples"],"hits",trial["summary"]["hits"])
    for k,z in trial["summary"]["effects"].items():
        print(k,*(round(r["mean_ms"],3) for r in z.values()))
    args.out.write_bytes((json.dumps(trial,allow_nan=False,separators=(",",":"))+"\n").encode())
