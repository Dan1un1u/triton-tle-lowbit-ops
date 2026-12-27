"""Estimate sensitivity to redundant work on the exact 1246 data path.

No intervention is deployable. Marginal paired delays include schedule
changes. Shared pressure and the denominator cannot be added as wall time.
"""
import json
import re
from pathlib import Path

from pressure_bound import paired

# 1 adds scale + round, 2 permute, 4 restore, 8 exchange, 16 local peak.
WORK = {1246:0, 1250:1, 1251:2, 1252:3, 1253:4, 1254:7, 1255:8,
        1256:16, 1257:24, 1258:31}
INTERACTIONS = {
    "encoding x permute":(1252,1251,1250,1246),
    "encoder x restore":(1254,1253,1252,1246),
    "peak x exchange":(1257,1255,1256,1246),
    "peak path x codec":(1258,1257,1254,1246),
}


def inspect(code):
    inverse={f:v for v,f in WORK.items()}
    issue={}
    for symbol,meta in code["kernels"].items():
        fields=list(map(int,re.findall(r"Li([0-9]+)E",symbol)))
        if len(fields)!=10 or fields[7:9]!=[0,24535201]:
            continue
        flag=fields[-1]
        v=inverse.pop(flag)
        assert meta["wavefront_size"]==64
        h=meta["inner"]["histogram"]
        assert h["v_mmac_i32_16x16x32_i8"]==128
        assert h.get("v_mmac_f32_16x16x16_f16",0)==0
        assert h["s_barrier"]==4 and h["global_load_dwordx4"]==16
        issue[v]=dict(vgpr=meta["vgpr_count"],scratch=meta["private_segment_fixed_size"],
                      instructions=meta["inner"]["instructions"],
                      fma=h["v_pk_fma_f32"],permute=h["v_perm_b32"],
                      peak=h["v_max3_u32"],exchange=h["ds_bpermute_b32"])
    assert not inverse and set(issue)==set(WORK)
    baseline=issue[1246]
    for v,f in WORK.items():
        n=issue[v]
        assert n["fma"]-baseline["fma"]==32*((f&1)+((f>>2)&1))
        for k,mask,extra in (("permute",2,48),("peak",16,32),("exchange",8,6)):
            assert n[k]-baseline[k]==(extra if f&mask else 0),(v,k,n)
    return issue


def study(op,code):
    assert op["verified"] and op["binary"]==code["binary"]
    assert set(op["args"]["variants"]) == {1119,1229,*WORK}
    issue=inspect(code)
    results={}
    for row in op["tests"]:
        dt=row["dtype"]
        assert dt not in results and (row["keys"],row["layer"])==(32768,47)
        timing=row["time"]
        assert timing["graph_replay_verified"] and timing["graph_batch"]==2
        ref=row["accuracy"]["1246"]
        for v in WORK:
            a=row["accuracy"][str(v)]
            assert a["same_l2"]<.01 and a["full_matches_ready"]
            for key in ("rescued_waves","pv_only_l2","head_same_l2","same_l2","actual_l2"):
                assert ref[key]==a[key],(dt,v,key)
        pairs={str(v):(v,1246) for v in WORK if v!=1246}
        pairs.update(INTERACTIONS)
        results[dt]={label:paired(timing["samples_us"],ids) for label,ids in pairs.items()}
    assert set(results)=={"fp16","bf16"}
    return dict(issue=issue,paired_us=results)


if __name__=="__main__":
    base=Path(__file__).parent/"next_evidence"/"a206"
    print(json.dumps(study(*(json.loads((base/name).read_bytes())
                             for name in ("both.json","linked.json"))),indent=2))
