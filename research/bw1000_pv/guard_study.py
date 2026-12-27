"""B181: recompute four full-input PV counterfactuals from archived numerical controls.

Retrieves neither prompts nor live tensors. All policies consume the same
captured Q/K/V within a snapshot. This analysis does not change upstream
activations, include timing, or replace a real production-path live check.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from head_report import tails
from next_run import POLICIES
from prefill_rules import KEYS, plan, validated

SEVEN = ("1205/all/0",
         "1213/all/1",
         "1219/all/2,4,6-7,9-15,17-19,21,24-27,29-31,34-39,41-42,44-45",
         "1184/8192/22",
         "1219/16384,24576,32768/22",
         "1184/8192,16384/23,33",
         "1184/24576/23",
         "1219/32768/23",
         "1219/24576,32768/33",
         "1184/16384/43",
         "1219/8192,24576,32768/43",
         "1216/all/46-47")
METHODS = {"uniform": POLICIES["suffix"], "seven": SEVEN,
           "selective": POLICIES["selective"]}


def read(root, name, file):
    folder = root/name
    m = json.loads((folder/"manifest.json").read_bytes())
    raw = (folder/file).read_bytes()
    assert m["files"][file] == hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def evaluate(root, sample):
    original = ("b143" if sample=="live" else "s145")+sample
    base = read(root, original, "checked.json")
    assert base["complete"] and base["verified"] and len(base["tests"])==192
    rows = {}
    for group in (original, "b163"+sample, "b181"+sample, "b181"+sample+"aux"):
        doc = base if group==original else read(root, group, "replay.json")
        assert doc["snapshot"]==base["snapshot"] and doc["complete"]
        if group!=original:
            assert doc["numerical_only"] and not doc["query_set"].get("gain_trigger")
            assert doc["query_set"]["gains"] == [1.] and not doc["query_set"]["extra"]
        for t in doc["tests"]:
            assert len(t["head_pv_l2"])==32 and 0<=t["pv_only_l2"]<math.inf
            key=t["keys"],t["layer"],t["variant"]
            if key in rows:
                # Some local guard rows are repeated in the auxiliary replay.
                for a,b in zip(rows[key]["head_pv_l2"], t["head_pv_l2"], strict=True):
                    assert abs(a-b)<1.e-6
            rows[key]=t
    scores = {}
    for method, rules in METHODS.items():
        policy = plan(rules)[0]
        sites = validated(policy)
        assert len(sites)==192 and set(sites)=={(n,l) for n in KEYS for l in range(48)}
        chosen = [rows[n,l,v] for (n,l),v in sites.items()]
        assert dict(Counter(str(t["variant"]) for t in chosen))==policy["counts"]
        heads,layer=[],[]
        for row in chosen:
            where = {k:row[k] for k in ("keys","layer","variant")}
            layer.append(dict(**where,l2=row["pv_only_l2"]))
            heads.extend(dict(**where,head=h,l2=a) for h,a in enumerate(row["head_pv_l2"]))
        scores[method]=dict(head=tails(heads),layer=tails(layer),policy=policy["sha256"])
    return dict(case=base["case"],source=original,snapshot=base["snapshot"],results=scores)


def analyze(root):
    out=[evaluate(root,t) for t in ("live","live0","live13","live32")]
    assert len(set(o["snapshot"] for o in out))==4
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent/"next_evidence")
    ap.add_argument("--json", action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    docs=analyze(args.root)
    if args.json:
        print(json.dumps(docs,allow_nan=False))
    else:
        print("Case Policy WorstLayer% WorstHead% HeadsAtLeast1% Layer Keys Head")
        for doc in docs:
            for label,stats in doc["results"].items():
                worst=stats["head"]["max"]
                print(doc["case"],label,round(100*stats["layer"]["max"]["l2"],5),
                      round(100*worst["l2"],5),stats["head"]["at_or_above_1pct"],
                      worst["layer"],worst["keys"],worst["head"])
