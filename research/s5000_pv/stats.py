"""S5000 natural generation with an optional FP16 schedule control. Same prompts and bootstrap as T150 5faa5c0."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit import read

STRATA = {"hotpot": 32, "squad": 16, "lookup": 16}
TIMES = ("prefill_s", "decode_s", "wall_s", "tpot_ms")
DRAWS = 20000
SEED = 261226


def validate(filename, arm):
    head, rows = read(filename)
    assert head["first"] == 0 and head["count"] == len(rows) == 384
    assert not head.get("paired") and not head.get("scan")
    assert head["arm"] == ("bf16" if arm == "bf16" else "portable")
    assert ("pv" in head["dispatch"]) == (arm in ("pv","matched","guarded"))
    assert head.get("matched_only",False)==(arm=="matched")
    assert head["options"]["enable_chunked_prefill"] and head["options"]["async_scheduling"]
    assert head["dispatch"]["graph_classes"] == ["MUSAGraph"]
    if arm == "bf16":
        assert head["dispatch"]["attention_impls"]["FlashAttentionImpl"] == 48
    ids = Path(__file__).with_name("request_ids.txt").read_text().splitlines()
    assert len(set(ids)) == len(rows)
    for i, row in enumerate(rows):
        assert row["index"] == i and row["input_hash"] == ids[i]
        assert row.get("mode", "frozen") == {"pv":"candidate","matched":"matched","guarded":"candidate"}.get(arm,"frozen")
        if head.get("guard_pair"):
            assert head["guard_slot"]==int(arm=="guarded")
            assert row["pair_position"]==(head["guard_slot"]^(i%2))
        assert row["domain"] in STRATA and type(row["correct"]) is bool
        key = "fields" if row["domain"] == "lookup" else "token_f1"
        assert 0 <= row[key] <= 1 and 0 <= row["response_tokens"] <= 128
        assert len(row["output_hash"]) == 64
        assert 0 < row["prefill_s"] + row["decode_s"] <= row["wall_s"] + .001
        assert all(row[k] > 0 and np.isfinite(row[k]) for k in TIMES)
    return head, rows


def interval(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def analyze(files):
    arms = {name:validate(path, name) for name,path in files.items()}
    first = next(iter(arms.values()))
    # The locked BF16 arm uses system Triton. The two portable arms share
    # the handoff overlay, and must match each other including Triton.
    for key in ("gpu", "torch", "vllm"):
        assert all(h[key] == first[0][key] for h, _ in arms.values())
    if "repeat" in arms:
        h,rr=arms["repeat"]
        h0,r0=arms["frozen"]
        assert all(h[k]==h0[k] for k in ("options","arm","dispatch","triton","gpu"))
        assert all(a["worker"]==b["worker"] for a,b in zip(rr,r0))
    for arm in ("pv","matched","guarded"):
        if arm in arms:
            assert arms[arm][0]["triton"] == arms["frozen"][0]["triton"]
            assert arms[arm][0]["options"] == arms["frozen"][0]["options"]
    if {"pv","matched"}<=arms.keys():
        guard = lambda k: arms[k][0]["dispatch"]["pv"]["guard"]
        assert guard("pv")["builds"]==guard("matched")["builds"]
        assert guard("pv")["path"]==guard("matched")["path"]
        assert arms["pv"][0]["protected"]==arms["matched"][0]["protected"]
    if "guarded" in arms:
        a,b=arms["pv"][0],arms["guarded"][0]
        assert a["guard_pair"] and b["guard_pair"] and a["dispatch"]["pv"]==b["dispatch"]["pv"]
        assert set(a["protected"])<set(b["protected"])
    domain = np.array([r["domain"] for r in first[1]])
    for h, rows in arms.values():
        assert all(r["domain"] == domain[i] for i,r in enumerate(rows))
    shard = np.arange(384) // 64
    rng = np.random.default_rng(SEED)
    indices = {}
    for d,n in STRATA.items():
        sub = [np.flatnonzero((domain == d) & (shard == i)) for i in range(6)]
        assert all(len(s)==n for s in sub)
        indices[d] = np.hstack([rng.choice(s, (DRAWS,n)) for s in sub])
    indices["all"] = np.hstack(list(indices.values()))
    out = {"requests":384, "gpu":first[0]["gpu"], "bootstrap_draws":DRAWS,
           "bootstrap_seed":SEED, "timing":{}, "quality":{}, "paired":{}}
    out["versions"] = {k:{key:h[key] for key in ("vllm","torch","triton")} for k,(h,_) in arms.items()}
    def series(a,k):
        return np.asarray([r.get(k,np.nan) for r in arms[a][1]],dtype=float)
    for a in arms:
        stats = out["timing"][a] = {}
        for key in TIMES:
            t = series(a,key)
            stats[key] = dict(mean=float(t.mean()),p50=float(np.median(t)),
                              p95=float(np.percentile(t,95)))
        quality = out["quality"][a] = {}
        for d in indices:
            s = domain == d if d != "all" else np.ones(384,bool)
            hits = series(a,"correct")[s]
            q = quality[d] = dict(n=len(hits), hits=int(hits.sum()), em=float(hits.mean()),
                                   no_end=int((series(a,"response_tokens")[s]==128).sum()))
            if d!="all":
                key = "fields" if d == "lookup" else "token_f1"
                q[key]=float(series(a,key)[s].mean())
        quality["macro_em"] = sum(quality[d]["em"] for d in STRATA)/3
    for base,cand in [("bf16","frozen"),("bf16","pv"),("frozen","pv"),
                      ("bf16","matched"),("frozen","matched"),("matched","pv"),
                      ("bf16","guarded"),("frozen","guarded"),("matched","guarded"),("pv","guarded"),
                      ("frozen","repeat"),("repeat","pv"),("repeat","guarded"),("repeat","matched")]:
        if not {base,cand} <= arms.keys():
            continue
        pair = out["paired"][cand+"_vs_"+base] = {"speed":{},"quality":{}}
        pair["identical_outputs"] = sum(x["output_hash"]==y["output_hash"]
                                           for x,y in zip(arms[base][1],arms[cand][1]))
        for key in TIMES[:3]:
            x,y = series(base,key),series(cand,key)
            sample = indices["all"]
            paired_x,paired_y=x[sample].sum(axis=1),y[sample].sum(axis=1)
            ratio = paired_x/paired_y
            pair["speed"][key] = dict(ratio=float(x.sum()/y.sum()),ci=interval(ratio),
                  saved_ms_ci=interval((paired_x-paired_y)*(1e3/len(x))),
                  saved_ms=float((x-y).mean()*1e3),wins=int((x>y).sum()),
                  p50_ratio=float(np.median(x)/np.median(y)),
                  shard_ratios=[float(x[shard==j].sum()/y[shard==j].sum()) for j in range(6)])
        if base=="bf16":
            # Per-request thresholds complement the global ratio of total times.
            direct=series(base,"wall_s")/series(cand,"wall_s")
            pair["wall_by_request"]=dict(
                minimum=float(np.min(direct)), p05=float(np.percentile(direct,5)),
                p50=float(np.median(direct)),p95=float(np.percentile(direct,95)),
                above_150=int((direct>=1.50).sum()),above_160=int((direct>=1.60).sum()))
        diff = series(cand,"correct") - series(base,"correct")
        for d,sub in indices.items():
            s = domain == d if d!="all" else np.ones(384,bool)
            p = pair["quality"][d] = dict(delta=float(diff[s].mean()),ci=interval(diff[sub].mean(axis=1)),
                  won=int((diff[s]>0).sum()),lost=int((diff[s]<0).sum()))
            if d!="all":
                key = "fields" if d=="lookup" else "token_f1"
                delta = series(cand,key)-series(base,key)
                p[key] = dict(delta=float(delta[s].mean()),ci=interval(delta[sub].mean(axis=1)))
        macro = np.mean([diff[indices[d]].mean(axis=1) for d in STRATA],axis=0)
        pair["quality"]["macro_em"] = dict(ci=interval(macro),delta=(
            out["quality"][cand]["macro_em"]-out["quality"][base]["macro_em"]))
    return out


if __name__=="__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--bf16",type=Path,required=True)
    p.add_argument("--frozen",type=Path)
    p.add_argument("--pv",type=Path)
    p.add_argument("--matched",type=Path)
    p.add_argument("--guarded",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    report=analyze({k:v for k,v in vars(a).items() if k!="out" and v})
    a.out.write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    for k,v in report["paired"].items():
        print(k, v["speed"]["wall_s"], v["quality"]["macro_em"])
