"""Analyze the diagnostic crossover. Always keep the separate runs as primary."""
import argparse
import json
from pathlib import Path
from statistics import median
from math import isfinite
from width_compare import schedule,VARIANTS,MOVES,io_calls
from score_lengths import METRICS,FORCED


def verify(doc,plain,wide):
    assert doc["done"] and doc["rounds"]==8 and doc["mode"]=="FULL_DECODE_ONLY"
    assert doc["tag"]=="diagnostic-3-factor"
    contracts=doc["contracts"]
    moves=contracts.get("trial")=="moves"
    if moves:
        assert contracts["prefix_io_sha256"]==wide["prefix_io_sha256"]
        assert wide["prefix_io"]==[96,96,192]
        assert set(plain["prefill_inputs_sha256"])==set(wide["prefill_inputs_sha256"])
        assert [k for k,v in plain["prefill_inputs_sha256"].items()
                if wide["prefill_inputs_sha256"][k]!=v]==["cohort_buckets.py"]
    else:
        assert "trial" not in contracts
    variants=MOVES if moves else VARIANTS
    for x,k in ((plain,"original"),(wide,"wide")):
        assert x["board"]==contracts["board"] and x["live_decode"]==contracts["decode"]
        for name,c in (("short","early_sha"),("sampler","sampler_sha"),("k640","k640")):
            assert contracts[name]==x[c]
        assert x["prefill_inputs_sha256"]==contracts[k]
    assert contracts["wide"]!=contracts["original"]
    order=list(schedule(doc["rounds"]))
    warm=[(-1,c,m) for c in (8192,32768) for m in (0,7)]
    assert len(doc["rows"])==len(order) and len(doc["warmups"])==4
    seen={}
    groups={}
    for (r,c,m),x in zip(warm+order,doc["warmups"]+doc["rows"]):
        blocks=c//8192
        assert (x["index"],x["ctx"],x["mask"])==(r,c,m)
        assert x["int8_qk"]==x["bounded"]==48*blocks
        assert x["route"]=="candidate" and x["forced"]==128 and x["output_hash"]==FORCED
        assert x["request_ticks"]==blocks+127 and x["graphs"]==127
        assert x["calls"]==({} if blocks==1 else {"24576":96,"32768":96})
        assert all(v==contracts["k640"] for v in x["binaries"].values())
        assert set(x["calls"])==set(x["binaries"])
        assert x["direct_sample"]==x["early"]==dict.fromkeys(("8192","16384")[:blocks],48)
        h=x["calls_in_process"]
        if moves:
            assert h==io_calls(c,m)
            assert x.get("input_moves",[0]*3)==list(io_calls(c,m).values())
            seen[c]=io_calls(c,7)
        else:
            assert set(h)==set(variants) and h["pack"]==48*blocks
            assert all(0<v<=48*blocks for v in h.values())
            assert seen.setdefault(c,h)==h
        assert len(x["events_ms"])==blocks+1
        times=[x[k]*1000 for k in METRICS]+x["events_ms"][:-1]
        assert all(isfinite(t) and t>0 for t in times)
        if r>=0:
            groups[r,c,m]=times
    out={}
    for c in (8192,32768):
        names=["prefill","decode","wall"]+["P"+str(i+1) for i in range(c//8192)]
        def reduce(rows):
            return dict(zip(names,[median(y) for y in zip(*rows)]))
        def diff(r,i,j):
            return [a-b for a,b in zip(groups[r,c,i],groups[r,c,j])]
        def contrast(pairs):
            # First compare within the same round, then describe the spread.
            run=[reduce([diff(r,l,h) for l,h in pairs]) for r in range(8)]
            return dict(medians_ms={k:median(x[k] for x in run) for k in names},
                        faster_rounds={k:sum(x[k]>0 for x in run) for k in names},
                        round_ms=run)
        effects={name:contrast([(j,j^(1<<b)) for j in range(8) if not j&(1<<b)])
                 for b,name in enumerate(variants)}
        effects["all"]=contrast([(0,7)])
        out[str(c)]=dict(calls=seen[c],effects=effects,
                         rows_ms={str(m):reduce([groups[r,c,m] for r in range(8)]) for m in range(8)})
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("data","pair","wide","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    assert __debug__
    def read(f):
        return json.loads(f.read_bytes())
    doc=read(a.data)
    result=verify(doc,read(a.pair)["formal"],read(a.wide)["formal"])
    packed=dict(trace=doc,summary=result)
    data=json.dumps(packed,separators=(",",":"),allow_nan=False)
    assert not any(x in data for x in ("device_uuid","/probe/","/data/","GPU-","natural_token_ids"))
    for ctx,s in result.items():
        print(ctx,s["calls"])
        for k,t in s["effects"].items():
            print(ctx,k,round(t["medians_ms"]["prefill"],2),t["faster_rounds"]["prefill"])
    a.output.write_bytes((data+"\n").encode())
