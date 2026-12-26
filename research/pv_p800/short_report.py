"""Recheck the per-operation measurements with complete 8K and 16K output."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median


def make(path):
    raw=path.read_bytes()
    src=json.loads(raw)
    assert set(map(int,src["data"]))==set(range(96))
    out=dict(source=sha256(raw).hexdigest(),board=src["board"],short=src["short"],
             scope="warmup inputs, ready tensors through repaired BF16 attention",contexts={})
    for start in (0,48):
        subset=[src["data"][str(i+start)] for i in range(48)]
        table={}
        for mode in ("base","token","heads"):
            values=[r[mode] for r in subset]
            assert all(x["delta_l2"]>=0 for x in values)
            total=[sum(x["center_inverse_output"][i] for x in values) for i in range(3)]
            if mode=="token":
                assert total==[0]*3 and all(x["plan_same"] for x in values)
            rounds={}
            for layer,r in enumerate(subset):
                if "graph" not in r:
                    continue
                times=r["graph"]
                for k in (mode,mode+"_cal"):
                    assert len(times[k]["samples_ms"])==11
                    assert median(times[k]["samples_ms"])==times[k]["ms"]
                rounds[layer]=dict(us=times[mode]["ms"]*1000,
                                  saved_us=(times["base"]["ms"]-times[mode]["ms"])*1000,
                                  calibration_us=times[mode+"_cal"]["ms"]*1000)
            assert rounds
            table[mode]=dict(mean_saved_us=mean(row["saved_us"] for row in rounds.values()),
                tiles=sum(x["tiles"] for x in values),different=total,
                max_l2=max(x["delta_l2"] for x in values),plan_changed=sum(not x["plan_same"] for x in values),
                selected_layers=rounds)
        out["contexts"][str(8192+start//48*8192)]=table
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=make(a.path)
    a.out.write_bytes((json.dumps(r,indent=2,allow_nan=False)+"\n").encode())
