"""A fixed-binary, fixed-layout sweep of the fraction of integer PV work.

The extended windows deliberately have no accuracy guarantee. None of these
runtime overrides are accepted by the model or distributed with the defaults.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median

BINARY="0aafa313f2fc7967a8ab4fd2955444754f886aad0511792ddd7fe36fd6397d72"
STEM="p800_history_640_depth3"
ARMS=("zero","127","balanced","concentrated","all")
CONTEXT=(24576,32768)


def sizes(ctx, spans):
    # One public control word per KV head. At most one contiguous
    # interval, always protecting panel zero and partial/causal panels.
    assert ctx in CONTEXT and len(spans)==4
    limit=(ctx-8192)//640-1
    nominal=tuple(n for first,n in spans)
    assert all(1<=first<=limit+1 and 0<=n<=limit+1-first for first,n in spans)
    count=sum(nominal)
    per,rest=divmod(count,4)
    return dict(zero=(0,)*4, **{"127":nominal},
                balanced=tuple(per+int(i<rest) for i in range(4)),
                concentrated=tuple(max(0,min(limit,count-i*limit)) for i in range(4)),
                all=(limit,)*4)


def controls(ctx, spans):
    specs=sizes(ctx,spans)
    return {arm:[n<<(12 if ctx==32768 else 0) for n in specs[arm]] for arm in ARMS[2:]}


def run(root,indices,out):
    import torch
    from saturate_bench import setup, full, measure_layer, SdnnKernel, cfg
    assert not out.exists() and len(set(indices))==len(indices)
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    kernel=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    assert sha256(kernel.blob).hexdigest()==BINARY
    report=dict(repair='safe',board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                binary=BINARY,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in indices:
            assert 96<=idx<192
            ctx=8192*(1+idx//48)
            spans=cfg.intervals(idx%48,ctx)
            control=controls(ctx,spans)
            row=measure_layer(idx,root,{arm:kernel for arm in ARMS[1:]},windows=control,safe_capture=True)
            row.update(intervals=spans,control=control)
            report["rows"][idx]=row
            out.write_text(json.dumps(report,allow_nan=False))


def combine(rows):
    n=len(rows)
    assert n in (48,96)
    power=sum(r["power"] for r in rows)
    possible=sum((8192*(1+r["index"]//48)-4095.5)*4/640 for r in rows)
    summary={}
    for tag in ARMS:
        loss=[r["sse"][tag] for r in rows]
        delta=[r["ms"]["zero"]-r["ms"][tag] for r in rows]
        panels=sum(sum(r["panels"][tag]) for r in rows)
        l2=[math.sqrt(z/r["power"]) for z,r in zip(loss,rows)]
        summary[tag]=dict(ms=sum(r["ms"][tag] for r in rows),saved_ms=sum(delta),
                        median_us=median(delta)*1000,wins=sum(y>0 for y in delta),
                        pooled_l2=math.sqrt(sum(loss)/power),max_l2=max(l2),
                        fail=sum(e>=.01 for e in l2),panels=panels,coverage=panels/possible,
                        repair_tiles=sum(r["repairs"][tag] for r in rows))
    return summary


def grade(path, provenance):
    source=json.loads(path.read_bytes())
    d=json.loads(provenance.read_bytes())["base"]
    assert source["repair"]=="safe"
    assert d["symbols"]["stream"]==source["binary"]==BINARY
    expected={i["index"]:i["input"] for i in d["records"]}
    assert sorted(map(int,source["rows"]))==list(range(96,192))
    reduced=[]
    for idx in range(96,192):
        row=source["rows"][str(idx)]
        assert expected[idx]==row["source"] and row["before_after"]
        ctx=8192*(1+idx//48)
        assert controls(ctx,row["intervals"])==row["control"]
        assert row["arms"]["127"]["vs_capture"]==0 and row["power"]>0
        entry=dict(index=idx,input=row["source"],power=row["power"],panels=sizes(ctx,row["intervals"]),
                   intervals=row["intervals"],alternate_repair=row["arms"]["127"]["alternate_repair"],repairs={},sse={},ms={},nonpositive={},samples={})
        assert len({sum(entry["panels"][k]) for k in ARMS[1:4]})==1
        k=idx%len(ARMS)
        assert tuple(row["timing"])==ARMS[k:]+ARMS[:k]
        for tag in ARMS:
            r=row["zero"] if tag=="zero" else row["arms"][tag]
            t=row["timing"][tag]
            assert len(t["samples_ms"])==9 and 0<median(t["samples_ms"])==t["ms"]<100.
            assert r["invalid"]==[0,0,0]
            assert r["marks"][2]==row["zero"]["marks"][2]
            entry["ms"][tag]=t["ms"]
            entry["samples"][tag]=t["samples_ms"]
            entry["nonpositive"][tag]=r["zeros"]
            entry["sse"][tag]=0. if tag=="zero" else r["error"]
            entry["repairs"][tag]=r["tiles"]
        reduced.append(entry)
    return dict(repair=source["repair"],board=source["board"],binary=BINARY,source=sha256(path.read_bytes()).hexdigest(),
                records=reduced,summary={k:combine(slots) for k,slots in (
                    ("24576",reduced[:48]),("32768",reduced[48:]),("all",reduced))})


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--states",type=Path,default=Path("/states"))
    a.add_argument("--indices",type=int,nargs="+",default=list(range(96,192)))
    a.add_argument("--score",type=Path)
    a.add_argument("--provenance",type=Path,default=Path(__file__).with_name("evidence")/"drain.json",
                   help="Matched writeback comparison from the same 96 physical snapshots")
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    if args.score is None:
        run(args.states,args.indices,args.out)
    else:
        data=grade(args.score,args.provenance)
        args.out.write_bytes((json.dumps(data,allow_nan=False,separators=(",",":"))+"\n").encode())
        for arm,z in data["summary"]["all"].items():
            print(arm,z["panels"],"saved",round(z["saved_ms"],3),"L2",round(100*z["pooled_l2"],5),
                  "over",z["fail"])
