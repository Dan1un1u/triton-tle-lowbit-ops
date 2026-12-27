"""Where does error live? Counterfactual protection from factorial moments.

This analysis uses FP16-coordinate A and unrounded output, not a deployable
kernel. Energy shares are across heads in one layer/chunk/sample. Pooling
all heads or normalizing each one individually answers different questions.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


def analyze(d):
    heads = d["heads"]
    assert [x["head"] for x in heads] == list(range(32))
    assert d["n"] == 256 and d["phase"] == 0
    def total(key):
        return sum(x[key] for x in heads)
    ref = total("ref")
    err = total("D")
    def rel(a):
        return math.sqrt(max(0., a) / ref)
    for k in ("B", "C", "D", "renorm", "interaction"):
        assert abs(d["l2"][k] - rel(total(k))) < 1e-10
    # Errors across heads are orthogonal after concatenation. Keeping a group
    # in A deletes exactly its squared residual under this simulation.
    order = sorted(range(32), key=lambda i: -heads[i]["D"])
    residual = err
    count = 0
    for i in order:
        if rel(residual) < .01:
            break
        residual -= heads[i]["D"]
        count += 1
    groups = [sum(h["D"] for h in heads[i:i+8]) for i in range(0, 32, 8)]
    top = max(range(4), key=groups.__getitem__)
    return dict(layer=d["layer"], context=d["ctx"], **d["l2"],
                cos_P_V=total("BC_dot")/math.sqrt(total("B")*total("C")),
                f8_mass_drift_rms=d["rms_mass"], lost_mass_rms=d["rms_lost"],
                history_mass_rms=math.sqrt(total("hmass") / (32*d["n"])),
                max_history_probability_rms=math.sqrt(total("concentration") / (32*d["n"])),
                top3=order[:3], top3_share=sum(heads[i]["D"] for i in order[:3])/err,
                top_kv=top, kv_shares=[a/err for a in groups],
                protect_kv3=rel(err-groups[3]), protect_best_kv=rel(err-groups[top]),
                oracle_query_heads_needed=count,
                p8_relative_without_center_term=d["l2"]["B"])


def report(folder):
    out = {}
    for name in ("sens31", "sens131", "typ31"):
        src = folder / (name + ".jsonl.gz")
        with gzip.open(src, "rt") as f:
            rows = [analyze(json.loads(line)) for line in f]
        assert len({(r["layer"],r["context"]) for r in rows}) == len(rows) == 12
        out[name] = dict(sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                         rows=sorted(rows,key=lambda r:(r["layer"],r["context"])))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=Path(__file__).with_name("evidence"))
    opts = p.parse_args()
    opts.out.write_bytes((json.dumps(report(opts.folder), indent=2, allow_nan=False)+"\n").encode())
