"""Replay P127/P192 crossed with the old/new window, holding all layer inputs fixed.

Use drain's existing V-to-L1D and asynchronous result schedule in all arms.
Only the P multiplier is compiled. Intervals are four runtime words.
Do not promote this sweep as vLLM results.
"""
from argparse import ArgumentParser
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
import math
import os

ARMS=("zero","127","192","127new","192new")
STEM="p800_history_640_depth3"
DRAIN="0aafa313f2fc7967a8ab4fd2955444754f886aad0511792ddd7fe36fd6397d72"


def read(f):
    return json.loads(f.read_bytes())


def panel_count(v,idx):
    assert len(v)==4 and all(0<=n<2**24 for n in v)
    shift=12 if idx>=144 else 0
    words=[(x>>shift)&4095 for x in v]
    assert all(1+(w//64)+(w%64)<=((idx//48)*8192)//640 for w in words)
    return sum(w%64 for w in words)


def device(path,indexes,source):
    import torch
    from saturate_bench import setup, full, measure_layer, SdnnKernel, cfg
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    assert cfg.POLICY==29
    new=read(Path("refit.json"))["plan"]
    old=[list(cfg.layer_budget(i)) for i in range(48)]
    assert len(new)==len(old)==48
    a=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    b=SdnnKernel(STEM,Path("stream192.xpubin"))
    assert a.function.value!=b.function.value
    binary=[sha256(t.blob).hexdigest() for t in (a,b)]
    assert binary[0]==DRAIN and binary[1]!=DRAIN
    print("K640",*binary,flush=True)
    data=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
              plans=[old,new],binaries=binary,records={})
    modes={"127":a,"192":b,"127new":a,"192new":b}
    assert not path.exists()
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in indexes:
            assert 96<=idx<=191 and idx not in data["records"]
            window={"127new":new[idx%48],"192new":new[idx%48]}
            info=measure_layer(idx,source,modes,windows=window,safe_capture=True)
            data["records"][idx]=info
            path.write_text(json.dumps(data,allow_nan=False,separators=(",",":")))


def audit(data,pressure,new):
    before,after=data["plans"]
    assert len(before)==48 and after==new["plan"] and new["target"]==192
    assert data["binaries"][0]==DRAIN!=data["binaries"][1]
    assert data["board"]==pressure["board"]
    records=data["records"]
    assert len(records)==96
    assert all(r["index"]==i for r,i in zip(records,range(96,192)))
    for j,r in enumerate(records):
        idx=r["index"]
        prv=pressure["records"][j]
        assert idx==prv["index"] and r["source"]==prv["input"]
        assert prv["power"]==r["power"]>0
        assert r["arms"]["127"]["error"]==prv["sse"]["127"]
        assert r["arms"]["127"]["vs_capture"]==0 and r["before_after"]
        shift=12 if idx>=144 else 0
        assert [1+(x>>shift)%4096//64 for x in before[idx%48]]==[a for a,b in prv["intervals"]]
        assert [(x>>shift)%64 for x in before[idx%48]]==prv["panels"]["127"]
        k=idx%len(ARMS)
        assert list(r["timing"])==list(ARMS[k:]+ARMS[:k])
        for key in ARMS:
            t=r["timing"][key]
            assert len(t["samples_ms"])==9 and 0<median(t["samples_ms"])==t["ms"]<100
            m=r["zero"] if key=="zero" else r["arms"][key]
            assert m["invalid"]==[0,0,0] and m["marks"][2]==r["zero"]["marks"][2]
        for x,y in (("127","127new"),("192","192new")):
            if before[idx%48]==after[idx%48]:
                assert r["arms"][x]["marks"]==r["arms"][y]["marks"]
    def group(rows):
        q={}
        power=sum(r["power"] for r in rows)
        total=lambda mode:sum(r["timing"][mode]["ms"] for r in rows)
        for tag in ARMS[1:]:
            w=after if tag.endswith("new") else before
            loss=[r["arms"][tag]["error"] for r in rows]
            q[tag]=dict(panels=sum(panel_count(w[r["index"]%48],r["index"]) for r in rows),
                coverage_saved_ms=total("zero")-total(tag),
                vs_original_ms=total("127")-total(tag),
                pooled_l2=math.sqrt(sum(loss)/power),repairs=sum(r["arms"][tag]["tiles"] for r in rows),
                max_l2=math.sqrt(max(v/r["power"] for v,r in zip(loss,rows))),
                exceeds=sum(v>=r["power"]*.0001 for v,r in zip(loss,rows)))
        return dict(zero_ms=total("zero"),settings=q)
    return dict(all=group(records),ctx24=group(records[:48]),ctx32=group(records[48:]))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--indices",type=int,nargs="+",default=list(range(96,192)))
    p.add_argument("--states",type=Path,default=Path("/states"))
    p.add_argument("--score",type=Path)
    p.add_argument("--evidence",type=Path,default=Path(__file__).resolve().parent/"evidence")
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    if args.score:
        info=read(args.score)
        assert sorted(map(int,info["records"]))==list(range(96,192))
        info["records"]=[dict(index=j,**info["records"][str(j)]) for j in range(96,192)]
        info["source"]=sha256(args.score.read_bytes()).hexdigest()
        results=audit(info,read(args.evidence/"window_pressure.json"),read(args.evidence/"fit192.json"))
        info["summary"]=results
        args.out.write_bytes((json.dumps(info,allow_nan=False,separators=(",",":"))+"\n").encode())
        print(results["all"])
    else:
        device(args.out,args.indices,args.states)
