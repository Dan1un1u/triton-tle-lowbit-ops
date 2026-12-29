"""Summarize the redacted CSVs. Only primary natural samples enter question-level tests."""
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from stats import DOMAINS, compare, interval, previous


def as_rows(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def times(v):
    x = matrix(v)
    return dict(zip(("prefill", "decode", "wall"), [
        dict(mean=float(c.mean()), median=float(np.median(c)), p95=float(np.percentile(c, 95)))
        for c in x.T]))


def matrix(v):
    return np.asarray([[float(r[t+"_s"]) for t in ("prefill","decode","wall")] for r in v]) * 1000


def speed_delta(left, right, draws=20000, seed=20261229):
    # Positive means right saved time. Preserve adjacent four-request clusters.
    assert len(left) == len(right) and len(left) % 4 == 0 and len(left) > 0
    assert all(a["input_sha256"] == b["input_sha256"] for a,b in zip(left, right))
    x, y = matrix(left), matrix(right)
    q = (x-y).reshape(-1,4,3).mean(axis=1)
    sample = np.random.default_rng(seed).integers(0, len(q), size=(draws,len(q)))
    diff = q[sample].mean(axis=1)
    mean = x[:,2].reshape(-1,4).mean(axis=1)[sample].mean(axis=1)
    return dict(n=len(x), saved_ms=(x-y).mean(axis=0).tolist(),
                median_paired_ms=np.median(x-y,axis=0).tolist(),
                left_overhead=float(x[:,2].mean()/y[:,2].mean()-1),
                left_overhead_ci=interval(diff[:,2]/(mean-diff[:,2])),
                saved_ci=[interval(d) for d in diff.T], saved_fraction=1-float(y[:,2].mean()/x[:,2].mean()),
                saved_fraction_ci=interval(diff[:,2]/mean), left_over_right=float(x[:,2].mean()/y[:,2].mean()),
                n_faster=int((y[:,2]<x[:,2]).sum()))


def scores(rows):
    result = {}
    for d in DOMAINS:
        group = [r for r in rows if r["task"] == d]
        if group:
            result[d] = dict(n=len(group), correct=sum(int(r["correct"]) for r in group),
                             aux=float(np.mean([float(r["aux"]) for r in group])))
    return dict(tasks=result, macro=float(np.mean([r["correct"]/r["n"] for r in result.values()])))


def compare_pair(left, right):
    assert len(left) == len(right) and left
    assert all(a["input_sha256"] == b["input_sha256"] for a,b in zip(left,right))
    domains = [a["task"] for a in left]
    x, y = ([int(r["correct"]) for r in t] for t in (left,right))
    delta = compare(domains, x, y) if len(set(domains)) == 3 else {}
    delta.update(n=len(left), losses=[int(r["case"]) for r,i,j in zip(left,x,y) if i>j],
                 gains=[int(r["case"]) for r,i,j in zip(left,x,y) if i<j],
                 differing_outputs=sum(a["output_sha256"]!=b["output_sha256"] for a,b in zip(left,right)),
                 matched_pages=sum(bool(a["page"]) and a["page"]==b["page"] for a,b in zip(left,right)))
    return delta


def analyse(root):
    info = json.loads((root/"runs.json").read_bytes())
    assert info["same_physical_device"]
    data = defaultdict(dict)
    for v in as_rows(root/"requests.csv"):
        assert int(v["replays"]) == 127
        k = v["arm"] + ("" if v["phase"] == "main" else "."+v["phase"])
        i = int(v["case"])
        assert i not in data[k]
        data[k][i] = v
    out = {"primary":{}, "paired":{}, "checks":{}, "forks":{}}
    for key, by_id in data.items():
        rows = list(by_id.values())
        if len(key) == 1:
            actual = key not in "CMNPDVQGILSWmn"
            out["primary"][key] = dict(n=len(rows), scores=scores(rows), timing_ms=times(rows),
                                       shadow=not actual)
    for a,b in combinations(sorted(data), 2):
        ai,bi = data[a], data[b]
        ids = sorted(set(ai) & set(bi))
        if not ids:
            continue
        left,right = ([v[i] for i in ids] for v in (ai,bi))
        if len(a) == len(b) == 1:
            pair = compare_pair(left,right)
            if len(ids)%4 == 0 and a not in "CMNPDVQGILSWmn" and b not in "CMNPDVQGILSWmn":
                pair["speed"] = speed_delta(left,right)
            if a+b == "EF":
                assert all(r["table"] == "24" for r in left) and all(r["table"] == "29" for r in right)
                if len(ids)>4 and all(r["run"]=="ef" for r in left+right):
                    pair["sensitivity_excluding_first_quartet"] = speed_delta(left[4:],right[4:])
                pair["repair_changes"] = sum(x["fallback_layers"] != y["fallback_layers"] for x,y in zip(left,right))
                for order in (True, False):
                    visits = [(x,y) for x,y in zip(left,right) if (int(x["seq"]) < int(y["seq"])) == order]
                    if visits:
                        pair["E_first" if order else "F_first"] = float((matrix([x for x,y in visits]) -
                                                                         matrix([y for x,y in visits]))[:,2].mean())
            out["paired"][a+b] = pair
        elif a[0] == b[0] or a[1:] == b[1:]:
            out["checks"][a+"/"+b] = compare_pair(left,right)
    if (root/"forks.csv").exists():
        blocks = defaultdict(list)
        for v in as_rows(root/"forks.csv"):
            blocks[v["left"]+"/"+v["right"]].append(v)
        for name, rows in blocks.items():
            fork = [int(v["first"]) for v in rows if v["by_eos"] == "1"]
            out["forks"][name] = dict(n=len(rows), before_or_at_eos=len(fork), at_zero=fork.count(0),
                                      median_first=float(np.median(fork)) if fork else None)
    if all(v["config"]["panel"] == "diagnostic" for v in info["runs"].values()):
        history = previous()
        out["previous"] = history["pairs"]
        for name in "ABF":
            if name in data:
                by = data[name]
                current = [int(by[i]["correct"]) for i in sorted(by)]
                prior = [history["previous"][name][i] for i in sorted(by)]
                out["checks"]["vs_prior_"+name] = dict(n=len(current),
                    lost=sum(i > j for i,j in zip(prior,current)), gained=sum(i < j for i,j in zip(prior,current)))
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = analyse(folder)
    (folder/"analysis.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode("utf-8"))
    for arm, v in result["primary"].items():
        print(arm, v["n"], {d:t["correct"] for d,t in v["scores"]["tasks"].items()},
              round(100*v["scores"]["macro"],2), round(v["timing_ms"]["wall"]["mean"],2))
