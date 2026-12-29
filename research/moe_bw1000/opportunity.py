"""Flow-level BW1000 sensitivity. Real reference points, not an additive time attribution."""
from pathlib import Path
import argparse
import json


MIB=2**20
D=2048
I=768
M=8192
R=8*M
SITES=192
DECODE=127*48


def budget(trace,lab=None,roof=None,baseline=None):
    p={k:q["ms"] for k,q in trace["prefill"].items()}
    d={k:q["ms"] for k,q in trace["decode"].items()}
    subset={"gate_swiglu":p["gate_swiglu"],"down":p["down"],
            "dynamic_encoding":p["encode"],
            "permute":sum(p[k] for k in ("order","counts","inverse","tile_maps")),
            "mix_norm":p["mix"]+p["next_norm"],
            "encode_plus_gate":p["gate_swiglu"]+p["encode"],
            "both_gemms":p["gate_swiglu"]+p["down"],
            "decode_experts":d["topk_gate"]+d["tail"],
            "router_norm":d["router_norm"],
            "moe":p["moe_union"]+d["router_norm"]+d["topk_gate"]+d["tail"]}
    b=baseline or dict(bf16_ms=6122.981,s296_ms=3051.179,label="archived 384 holdout mean")
    gap=b["s296_ms"]-b["bf16_ms"]/2.1
    out=dict(source=b,required_ms=gap,target_ms=b["bf16_ms"]/2.1,
             note="Sensitivity against one profiled S296 request. Overlapping scopes. No sum of savings.")
    out["isolated"]={k:dict(time_ms=v,required_fraction=gap/v,
                  multiplier=v/(v-gap) if gap<v else None) for k,v in subset.items() if v}
    out["prefill"]={}
    for what,ops in (("gate_swiglu",4*R*D*I),("down",2*R*D*I)):
        t=p[what]
        out["prefill"][what]=dict(GOP_per_call=ops/1e9,device_ms=t,
                         useful_TOPs=ops*SITES/(t*1e9))
    out["decode"]={}
    for key,w in (("topk_gate",8*2*D*I),("tail",8*I*D)):
        t=d[key]
        out["decode"][key]=dict(device_ms=t,weight_only_MiB_per_call=w/MIB,
                              weight_only_GBs=w*DECODE/(t*1e6))
    if lab is None or roof is None: return out
    assert lab["verified"] and roof["verified"]
    assert (lab["index"],lab["bus"])==(roof["index"],roof["bus"])
    assert trace["gate"]==lab["reference"]["gate"]
    v=roof["rates"]
    tops=max(r["TOPs"] for r in v.values() if "TOPs" in r)
    read=v["21"]["GBs"]*8/9
    copy=v["22"]["GBs"]
    util=lab["model_load"]["128"]["util"]
    out.update(padded_row_utilization=util,reference_rates=dict(register_mmac_TOPs=tops,
               stream_8to1_input_GBs=read,stream_copy_GBs=copy))
    for row in out["prefill"].values():
        avg=row["useful_TOPs"]
        row.update(padded_TOPs=avg/util,padded_mmac_fraction=avg/util/tops,
                   if_perfect_mmac_ms=row["GOP_per_call"]*SITES/(util*tops),
                   if_no_pad_same_mmac_rate_ms=row["device_ms"]*util)
    for row in out["decode"].values():
        row["fraction_of_stream_read"]=row["weight_only_GBs"]/read
        row["if_stream_like_ms"]=row["device_ms"]*row["fraction_of_stream_read"]
    out["transition"]={}
    for key,r,w in (("encode",96,48.25),("mix",256.5,32)):
        out["transition"][key]=dict(device_ms=p[key],
                       logical_per_call_MiB=r+w,
                       logical_GBs=(r+w)*MIB*SITES/(p[key]*1e6),
                       if_stream_copy_ms=(r+w)*MIB*SITES/(copy*1e6))
    return out


def read(x):
    return json.loads(x.read_bytes()) if x is not None else None


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("trace",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--lab",type=Path)
    a.add_argument("--roof",type=Path)
    a.add_argument("--baseline",type=Path)
    x=a.parse_args()
    y=budget(read(x.trace),read(x.lab),read(x.roof),read(x.baseline))
    with x.out.open("x") as f: f.write(json.dumps(y,indent=2,allow_nan=False)+"\n")
