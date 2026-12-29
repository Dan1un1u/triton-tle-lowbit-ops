"""Join exact Down message programs across graph timing and DTK replay."""
import argparse
import hashlib
import json
from pathlib import Path

import flow

WIRES={"bf16":"p_u1","64":"lane4_fraction","128":"lane4_pub128",
       "256":"lane4_pub256","bf_even":"bf_even","raw_even":"raw_even"}


def pair_payload(name):
    op,tag=name.split("_",1)
    assert op in ("send","merge")
    wire=WIRES[tag]
    stage="next" if op=="merge" else "down" if tag=="bf16" else "send"
    return wire,wire+"_"+stage,"restore_mix" if op=="merge" else "down"


def measure(counter,graphs,cal):
    assert counter["complete"] and graphs["verified"] and cal["complete"]
    for key in ("bus","index"):
        assert counter[key]==graphs[key]==cal[key]
    assert counter["case"]==counter["transport_validation"]["site"]==120
    case,=[v for v in graphs["tests"] if v["site"]==counter["case"]]
    checks=counter["transport_validation"]["checks"]
    assert all(c["ok"] for c in checks.values())
    reference=flow.machine(cal)
    assert all(0.85*1024<f<1.15*1024 for f in reference["raw_per_MiB"].values())
    assert set(counter["metrics"])==set(cal["metrics"])
    blend={}
    for k,values in counter["metrics"].items():
        assert "copy128" not in values
        blend[k]=dict(values,copy128=cal["metrics"][k]["copy128"])
    physical=flow.machine(dict(counter,metrics=blend))
    obs={}
    for kernel in counter["kernels"]:
        name=kernel["name"]
        label,binary,stage=pair_payload(name)
        # Only compare timing and counters for the common subset. Every
        # required sender must be found, and decoder reuse must be exact.
        if label not in graphs["formats"]: continue
        assert kernel["code"]==graphs["binaries"][binary],binary
        assert case["checks"][label]["ok"] and label in checks
        assert case["checks"][label]["message_bytes"]==checks[label]["message_bytes"]
        assert case[stage]["graph_replay_verified"]
        us=case[stage]["median_us"][label]
        q=physical["kernels"][name]
        assert us>0 and kernel["reported"]["scr"]==0
        repeats={len(v[name]) for v in counter["metrics"].values()}
        assert len(repeats)==1 and min(repeats)>=4
        obs[name]=dict(binary=binary,code=kernel["code"],samples=min(repeats),
                       us=us,grid=kernel["grid"],threads=kernel["threads"],
                       lds=kernel["lds"],effective_GBs=(q["read_MiB"]+q["write_MiB"])*flow.MIB/us/1000,
                       **q)
    names={v:k for k,v in WIRES.items()}
    assert {names[k] for k in graphs["formats"]}=={q[5:] for q in obs if q.startswith("send_")}
    assert "merge_bf16" in obs and "merge_64" in obs
    for fmt in graphs["formats"]:
        if fmt!="p_u1":
            assert graphs["binaries"][fmt+"_next"]==obs["merge_64"]["code"]
    assert case["down_to_next"]["graph_replay_verified"]
    return dict(checked=True,measured=counter["study"],graph=graphs["study"],
                bus=counter["bus"],case=counter["case"],fixture=counter["index"],
                copy_128MiB=reference["copy_128MiB"],observations=obs,
                chain_us=case["down_to_next"]["median_us"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("counters","graphs","calibration","out"):p.add_argument(n,type=Path)
    a=p.parse_args()
    paths={k:v for k,v in vars(a).items() if k!="out"}
    refs={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()}
    result=measure(*(json.loads(p.read_bytes()) for p in paths.values()))
    result.update(receipts=refs)
    with a.out.open("x",encoding="utf-8") as f:
        f.write(json.dumps(result,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
