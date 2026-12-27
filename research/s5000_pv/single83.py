"""Untimed 768-item R51 comparison. No in-engine switching to or from R51.

Only complete independent runs are admissible. Pair the new engine with the
already completed R44 / frozen / matched controls on its own physical board.
No records from aborted long three-way R51 runs are used.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from audit import read
from proof_chain import audit
from score57 import request,contrast,analyze as verify_controls


def analyze(single,calibrated,controls,op,ir):
    q=audit(calibrated,[single],ir)
    p=verify_controls(controls,op,ir)["proof"]
    assert q["retrieval_r51_only"] and q["diagnostic_only"] and q["n"]==768
    assert p["retrieval57"]==q["retrieval57"]=="fresh" and p["n"]==q["n"]
    assert p["modes"]==["candidate","frozen","matched"]
    assert p["hardware_card"]==q["hardware_card"]==p["op_card"]==q["op_card"]
    assert p["identity"]==q["identity"]
    heads,arms=zip(*(read(path) for path in (single,*controls)))
    keyset=("options","gpu","first","count","warmup","adaptive","protected","torch","vllm","triton")
    for h in heads:
        assert h["warmup"]==6 and h["first"]==0 and h["count"]==768
        assert all(h[k]==heads[0][k] for k in keyset)
        assert not h["profiler"] and not h["forced_tokens"] and not h["scan"]
        assert not h.get("step_audit") and not h.get("budget_validation")
        assert "previous" not in h["dispatch"]
        assert h["dispatch"]["pv"]==heads[0]["dispatch"]["pv"]
        assert h["dispatch"]["ingress"]==heads[0]["dispatch"]["ingress"]
    x=arms[:3]
    raw=np.stack([request("fresh",y) for y in x],axis=1)
    for new,old,ref in zip(*x,strict=True):
        assert new["input_hash"]==old["input_hash"]==ref["input_hash"]
        assert new["worker"]["pv"]["budget_limit"]==224
        assert "budget_limit" not in old["worker"]["pv"]
        assert not ref["worker"]["pv"]["active"]
        assert "pair_position" not in new and "pair_position" in old and "pair_position" in ref
    stats=contrast(x,raw,np.ones(len(raw),dtype=bool),122757,("budget","candidate","frozen"))
    return dict(proof=q,controls=p,stats=dict(fresh=stats))


def archived(data):
    return analyze(data/"single83.jsonl.gz",data/"op83.json",
                   [data/(k+".jsonl.gz") for k in ("fresh57","fresh57-frozen","fresh57-matched")],
                   data/"op57.json",data/"ir44.json")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--single",type=Path)
    p.add_argument("--calibrated",type=Path)
    p.add_argument("--controls",type=Path,nargs=3)
    p.add_argument("--op",type=Path)
    p.add_argument("--ir",type=Path)
    a=p.parse_args()
    args=[a.single,a.calibrated,a.controls,a.op,a.ir]
    if any(args):
        assert all(args)
        d=analyze(*args)
    else:
        d=archived(Path(__file__).resolve().parent/"evidence")
    a.output.write_bytes((json.dumps(d,indent=2,allow_nan=False)+"\n").encode())
    print(d["proof"]["hardware_card"],d["proof"]["n"])
    for k,v in d["stats"]["fresh"]["arms"].items():
        print(k,v["exact"]["mean"],v["field"]["mean"])
