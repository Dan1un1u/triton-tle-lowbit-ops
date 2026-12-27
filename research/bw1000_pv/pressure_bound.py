"""Reconstruct A194 in the same bounded-exponent family, from linked ISA.

The six added kernels perturb issue pressure, not arithmetic outputs. They
are forbidden in model comparisons. A contrast includes scheduling effects
and is not an attribution of exclusive cycles to a unit.
"""
import json
import math
import re
from pathlib import Path
from statistics import median

PAIRS = {
    "FP16 vs INT8 two-panel": (1232, 1233),
    "same address": (1239, 1233),
    "mirror": (1240, 1233),
    "mirror vs same": (1240, 1239),
    "LDS after mirror": (1241, 1240),
    "extra 64 MMAC": (1242, 1233),
    "mirror and MMAC": (1243, 1233),
    "duplicate V": (1241, 1233),
    "joint pressure": (1244, 1233),
    "mirror x MMAC": (1243, 1240, 1242, 1233),
    "duplicate V x MMAC": (1244, 1241, 1242, 1233),
    "remainder": (1232, 1244),
}


def paired(samples, ids):
    arrays = [samples[f"pv{v}_full"] for v in ids]
    assert all(len(a)==29 for a in arrays)
    values = sorted(sum(x*sign for x,sign in zip(row,(1,-1,-1,1)))
                    for row in zip(*arrays,strict=True))
    # Exact sign-test inversion for independent continuous pairs. Retain
    # order in the source, as no such bound corrects for thermal drift.
    n=len(values)
    k=max(i for i in range(n//2) if 2*sum(math.comb(n,j) for j in range(i))<=.05*2**n)
    return [round(x,3) for x in (median(values),values[k-1],values[-k])]


def study(op, code):
    assert op["verified"] and op["binary"] == code["binary"]
    expected = {1232,1233,1239,1240,1241,1242,1243,1244}
    assert set(op["args"]["variants"]) == expected | {1119,1229}
    base=161|(1<<16)|(4<<17)|(1<<24)
    symbols={base|(4<<20):1232}
    for i,v in enumerate((1239,1240,1241,1233,1242,1243,1244),1):
        symbols[base|(3<<13)|(i<<20)]=v
    by_arm={}
    for name,rec in code["kernels"].items():
        tune,_,lead,pickup=map(int,re.findall(r"Li([0-9]+)E",name)[5:9])
        if lead or tune!=943866578 or pickup not in symbols:
            continue
        v=symbols.pop(pickup)
        assert rec["private_segment_fixed_size"]==rec["vgpr_spill_count"]==0
        assert rec["wavefront_size"]==64
        h=rec["inner"]["histogram"]
        shared=v in (1232,1241,1244)
        assert h["v_mmac_i32_16x16x32_i8"]==(64 if v==1232 else 128+64*(v>=1242))
        assert h.get("v_mmac_f32_16x16x16_f16",0)==128*(v==1232)
        assert h["s_barrier"]==6
        assert h["global_load_dwordx4"]==16+4*(v not in (1233,1242))
        assert h["ds_write_b128"]==8+4*shared and h["ds_read_b128"]==16+16*shared
        by_arm[v]=rec["vgpr_count"]
    assert not symbols and set(by_arm)==expected
    results={}
    for t in op["tests"]:
        dt=t["dtype"]
        assert dt not in results and (t["keys"],t["layer"])==(32768,47)
        timing=t["time"]
        assert timing["graph_replay_verified"] and timing["graph_batch"]==2
        ref=t["accuracy"]["1233"]
        for v in expected:
            a=t["accuracy"][str(v)]
            assert a["same_l2"]<.01 and a["full_matches_ready"]
            if v!=1232:
                for key in ("rescued_waves","pv_only_l2","head_same_l2","same_l2","actual_l2"):
                    assert ref[key]==a[key],(dt,v,key)
        results[dt]={label:paired(timing["samples_us"],vs) for label,vs in PAIRS.items()}
    assert set(results)=={"fp16","bf16"}
    return dict(vgpr=by_arm,paired_us=results)


if __name__=="__main__":
    base=Path(__file__).parent/"next_evidence"/"a194"
    print(json.dumps(study(*(json.loads((base/name).read_bytes())
                              for name in ("both.json","linked.json"))),indent=2))
