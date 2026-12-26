"""Repeated natural requests for separating writeback effects from run-to-run variation."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from crossover_score import stamp
from evidence import read, verify_options, validate_history, METRICS, dispatch_sample
from prepare_cases import ORDERED_INPUTS

EVD=Path(__file__).resolve().parent/"evidence"
ORDERS=((0,0,1,1),(1,1,0,0),(0,1,0,1),(1,0,1,0),(0,1,1,0),(1,0,0,1))
FIELDS=("first","tokens","correct","repairs")


def expected_inputs(ledger, count):
    observations=ledger["observations"]
    assert len(observations)==384
    ids="".join(r["meta"]["input_hash"] for r in observations)
    assert sha256(ids.encode()).hexdigest()==ORDERED_INPUTS
    return [r["meta"] for r in observations if r["meta"]["index"]<count]


def analyze(raw, folder=EVD):
    d=read(raw)
    board=verify_options(d)
    assert d["drain_experiment"] and d["repeat_writebacks"] and d["natural"]
    assert not d.get("untimed_pv_shadow")
    binary=read(folder/"drain.json")["base"]["symbols"]
    waves=[binary[k] for k in ("ordinary","stream")]
    assert d["binaries"]==waves
    table=d["table_hashes"]["29"]
    ledger=read(folder/"stage_ledger.json")
    assert table==stamp(ledger["sources"]["safe"]["pv_dispatch"]["per_layer"])
    items=d["samples"]
    assert len(items) in (96*4,384*4)
    n=len(items)//4
    records=[]
    for j,meta in enumerate(expected_inputs(ledger,n//6)):
        row=dict(meta=meta,arms=[])
        for index,entry in zip(ORDERS[j%6],items[j*4:j*4+4]):
            assert all(meta[k]==entry[k] for k in meta)
            assert entry["experiment_index"]==j and entry["experiment_policy"]==29
            assert entry["experiment_drain"]==index
            cfg=dispatch_sample(entry)
            assert cfg["policy"]==29 and stamp(cfg["per_layer"])==table
            assert cfg["targeted"]==8 and cfg["merge"]==1 and cfg["bind_rows"]
            assert entry["graph_replays"]==127 and entry["qk_calls"]==192
            validate_history(entry,waves[index])
            row["arms"].append(dict(binary=index,seconds=[entry[t] for t in METRICS],
                first=entry["first_token_hash"],tokens=entry["output_token_sha256"],
                correct=entry["score"]["correct"],
                repairs=[entry["prefill_repair_copy"]["windows"].get(str(k*8192),0) for k in range(1,5)]))
        records.append(row)
    return dict(board=board,source=sha256(raw.read_bytes()).hexdigest(),binaries=waves,
                table=table,records=records,summary=compute(records))


def compute(records):
    n=len(records)
    assert n in (96,384)
    assert len({r["meta"]["input_hash"] for r in records})==n
    # Two positions each, balanced for absolute position and adjacency.
    for j,r in enumerate(records):
        assert tuple(t["binary"] for t in r["arms"])==ORDERS[j%6]
        assert all(len(t["first"])==64 and len(t["tokens"])==64 for t in r["arms"])
        assert all(len(t["repairs"])==4 for t in r["arms"])
    ordered=[sorted(r["arms"],key=lambda a:a["binary"]) for r in records]
    t=np.array([[z["seconds"] for z in arr] for arr in ordered])*1000.
    assert t.shape==(n,4,3) and np.isfinite(t).all() and t.min()>0
    correct=np.array([[z["correct"] for z in arr] for arr in ordered],dtype=int)
    assert np.isin(correct,(0,1)).all()
    strata={}
    for j,row in enumerate(records):
        meta=row["meta"]
        strata.setdefault((meta["domain"],meta["shard"]),[]).append(j)
    rng=np.random.default_rng(261226)
    ids=np.concatenate([rng.choice(v,size=(20000,len(v))) for _,v in sorted(strata.items())],axis=1)
    def estimate(difference):
        samples=difference[ids].mean(1)
        return dict(mean=float(difference.mean()),median=float(np.median(difference)),
                    ci95=np.percentile(samples,[2.5,97.5]).tolist())
    totals={}
    for field in FIELDS:
        def mismatch(a,b):
            return np.array([int(row[a][field]!=row[b][field]) for row in ordered])
        aa=mismatch(0,1)
        bb=mismatch(2,3)
        ab=sum(mismatch(i,j) for i in (0,1) for j in (2,3))
        totals[field]=dict(aa=int(aa.sum()),bb=int(bb.sum()),ab=int(ab.sum()),
                total_same_arm_pairs=2*n,total_cross_pairs=4*n,
                excess=estimate(.25*ab-.5*(aa+bb)))
    baseline=t[:,:2].mean(axis=1)
    candidate=t[:,2:].mean(axis=1)
    noise=np.column_stack([t[:,0,:]-t[:,1,:],t[:,2,:]-t[:,3,:]])
    variation=np.abs(noise.reshape(n*2,3))
    return dict(requests=n,runs=4*n,seed=261226,resamples=len(ids),
            domains=dict(Counter(r["meta"]["domain"] for r in records)),
            correct_by_occurrence=correct.sum(0).tolist(),
            exact_change=estimate(correct[:,2:].mean(1)-correct[:,:2].mean(1)),
            mismatch=totals,means_ms=[baseline.mean(0).tolist(),candidate.mean(0).tolist()],
            ordinary_minus_stream_ms={k:estimate(v) for k,v in zip(METRICS,(baseline-candidate).T)},
            same_binary_median_abs_ms=np.median(variation,axis=0).tolist())


def baseline_repeats(path, label, ledger, binary):
    raw=read(path)
    board=verify_options(raw)
    assert raw["repeat_without_switch"]==4 and raw["completed"] and raw["natural"]
    assert raw["arm"]==("portable" if label=="drain" else label)
    samples=raw["samples"]
    n=len(samples)//4
    assert n in (24,96) and len(samples)==4*n
    rows=[]
    for j,meta in enumerate(expected_inputs(ledger,n//6)):
        group=samples[j*4:j*4+4]
        for k,item in enumerate(group):
            assert all(item[key]==value for key,value in meta.items())
            assert item["graph_replays"]==127
            if label=="drain":
                assert item["qk_calls"]==192
                cfg=dispatch_sample(item)
                assert cfg["policy"]==29 and cfg["merge"] and cfg["bind_rows"] and cfg["targeted"]==8
                validate_history(item,binary)
            assert len(item["common_prefix"])==len(item["same_graded_ids"])==k
            for other,prefix,eq in zip(group[:k],item["common_prefix"],item["same_graded_ids"]):
                assert (prefix==128)==(item["output_token_sha256"]==other["output_token_sha256"])
                assert (prefix>0)==(item["first_token_hash"]==other["first_token_hash"])
                length=item["score"]["response_tokens"]
                assert eq==(length==other["score"]["response_tokens"] and prefix>=length)
                assert not eq or item["score"]["correct"]==other["score"]["correct"]
        rows.append(dict(meta=meta,count=[s["score"]["response_tokens"] for s in group],
                         common=[v for s in group for v in s["common_prefix"]],
                         correct=[s["score"]["correct"] for s in group],
                         repair_counts=[s.get("prefill_repair_copy",{}).get("windows",{}) for s in group]))
    return dict(board=board,source=sha256(path.read_bytes()).hexdigest(),
                binary=binary if label=="drain" else None,rows=rows,summary=repeat_summary(rows))


def repeat_summary(rows):
    n=len(rows)
    assert n in (24,96) and len({q["meta"]["input_hash"] for q in rows})==n
    primaries,complete,scored,answers,repairs=0,0,0,0,0
    for row in rows:
        pairs=[(a,b) for b in range(4) for a in range(b)]
        assert len(row["common"])==len(pairs)
        assert all(0<=k<=128 for k in row["count"]) and len(row["count"])==4
        for common,(a,b) in zip(row["common"],pairs):
            assert 0<=common<=128
            primaries+=int(common>0)
            complete+=int(common==128)
            scored+=int(row["count"][a]==row["count"][b] and common>=row["count"][a])
            answers+=int(row["correct"][a]==row["correct"][b])
            repairs+=int(row["repair_counts"][a]==row["repair_counts"][b])
    return dict(inputs=n,pairs=6*n,first_equal=primaries,tokens128_equal=complete,
        graded_tokens_equal=scored,correctness_equal=answers,
        unanimous=sum(len(set(row["correct"]))==1 for row in rows),
        exact_by_occurrence=[sum(int(row["correct"][j]) for row in rows) for j in range(4)],
        equal_repairs=repairs if any(any(q["repair_counts"]) for q in rows) else None)


def regular_runs(folder,evd=EVD):
    ledger=read(evd/"stage_ledger.json")
    binary=read(evd/"drain.json")["base"]["symbols"]["stream"]
    paired={n:baseline_repeats(folder/n/"run/results/repeats.json",n,ledger,binary)
            for n in ("w8a8","drain")}
    a,b=paired.values()
    assert a["board"]==b["board"]
    assert [r["meta"] for r in a["rows"]]==[r["meta"] for r in b["rows"]]
    return paired


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("raw",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--regular",action="store_true",help="Compare four consecutive unmodified runs per request")
    args=a.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    result=regular_runs(args.raw) if args.regular else analyze(args.raw)
    args.out.write_bytes((json.dumps(result,separators=(",",":"),allow_nan=False)+"\n").encode())
    if args.regular:
        for tag,data in result.items():
            print(tag,data["summary"])
        raise SystemExit(0)
    for name,entry in result["summary"]["mismatch"].items():
        print(name,entry["aa"],entry["bb"],entry["ab"],entry["excess"])
