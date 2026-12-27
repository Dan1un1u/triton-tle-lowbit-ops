"""Worst-layer, per-head and exception report on actual Prefill calls.

Every sample remains identifiable by the evidence label, case, zero-based
layer and head. Do not pool norms or convert head counts to independent
samples. Only the supplied input trajectories are covered.
"""
import argparse
import collections
import json
import contextlib
import sys
import math
from pathlib import Path

import next_check


def study(paths):
    records = []
    cases = set()
    compiled = set()
    layers = set()
    for directory in paths:
        with contextlib.redirect_stdout(sys.stderr):
            next_check.check(directory)
        data = json.loads((directory/"checked.json").read_bytes())
        assert data["complete"] and data["verified"]
        label = data["case"]
        assert label not in cases
        cases.add(label)
        layers.add(tuple(sorted(data["layers"])))
        receipt = json.loads((directory/"manifest.json").read_bytes())
        compiled.add((receipt["source"],receipt["board"],receipt["notes"]["proofs"]))
        sites = {(layer,n) for layer in data["layers"] for n in (8192,16384,24576,32768)}
        for t in data["tests"]:
            sites.remove((t["layer"],t["keys"]))
            assert t["elements"] == 8192*32*128
            records.append(dict(case=label,**t))
        assert not sites
    assert records and len(compiled)==len(layers)==1
    def metric(field):
        observations = []
        for t in records:
            values = t[field] if field.startswith('head_') else [t[field]]
            assert len(values) == (32 if field.startswith('head_') else 1)
            for i,v in enumerate(values):
                assert math.isfinite(v) and v>=0
                site = {k:t[k] for k in ('case','layer','keys','variant')}
                if len(values)>1:
                    site.update(q=i,kv=i//8)
                observations.append(dict(**site,l2=v))
        observations.sort(key=lambda x:-x["l2"])
        failures = [t for t in observations if t["l2"]>=.01]
        return dict(n=len(observations),max=observations[0],
                    p99=observations[max(0,math.floor(len(observations)*.01))]["l2"],
                    over=len(failures),sites=failures)
    result = {k:metric(k) for k in ("same_l2","pv_only_l2","algorithm_l2","actual_l2",
                                   "head_same_l2","head_pv_l2","head_actual_l2")}
    return dict(source=next(iter(compiled)),cases=sorted(cases),layers=next(iter(layers)),
                calls=len(records),elements=sum(r["elements"] for r in records),
                flags=sum(r["flags"] for r in records),metrics=result,
                variants=collections.Counter(r["variant"] for r in records))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("pattern",help="e.g. s230case*")
    args=parser.parse_args()
    print(json.dumps(study(sorted(args.root.glob(args.pattern))),indent=2,allow_nan=False))
