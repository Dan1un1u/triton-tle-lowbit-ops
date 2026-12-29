"""M144. Charge padding against measured per-layer time on the same fixed request.

Rows come from a separate, unmeasured S296 capture of common.inputs()[0].
No natural test question is used here. Only aggregate timings leave the server.
"""
import argparse
from math import sqrt
from pathlib import Path
from statistics import fmean, median
import pickletools
import struct
import zipfile

from paired_trace import visits, prefill
from tally import sha, read, save, split
from flow import H, R, D


def trace_counts(folder):
    # Single contiguous CPU tensor saved by the pinned capture worker.
    # Inspect metadata without unpickling or importing a GPU runtime.
    path=folder/"moe-input"/"counts.pt"
    assert path.is_file() and not path.is_symlink()
    with zipfile.ZipFile(path) as z:
        assert z.read("counts/byteorder")==b"little"
        assert z.getinfo("counts/data.pkl").file_size<4096
        ops=[(o.name,v) for o,v,_ in pickletools.genops(z.read("counts/data.pkl"))]
        assert [v for o,v in ops if o=="GLOBAL"]==[
            "torch._utils _rebuild_tensor_v2","torch IntStorage","collections OrderedDict"]
        assert [v for o,v in ops if o=="BINUNICODE"]==["storage","0","cpu"]
        assert [v for o,v in ops if o.startswith("BININT")]==[192*128,0,192,128,128,1]
        assert z.getinfo("counts/data/0").file_size==192*128*4
        rows=[list(r) for r in struct.iter_unpack("<128i",z.read("counts/data/0"))]
    return rows,sha(path)


def work(counts):
    assert len(counts)==128 and sum(counts)==R
    assert all(type(i) is int and 0<=i<=8192 for i in counts)
    def jobs(sizes):
        return sum(n//128*128+next(m for m in sizes if m>=n%128) for n in counts)
    full=jobs([0,128])
    live=jobs([0,32,64,128])
    ideal32=jobs([0,32,64,96,128])
    assert R<=ideal32<=live<=full<=639*128
    return dict(active=sum(i>0 for i in counts),small=sum(0<i<=32 for i in counts),
                full=full,live=live,ideal32=ideal32,
                tail96=sum(64<i%128<=96 for i in counts),
                blocks128=full//128,longest=max(counts))


def scalar(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def residual(x,z):
    mu=fmean(x)
    a=[i-mu for i in x]
    if z is not None:
        q=residual(z,None)
        if scalar(q,q):
            slope=scalar(q,a)/scalar(q,q)
            a=[u-slope*v for u,v in zip(a,q)]
    return a


def correlation(x,y,z=None):
    a,b=residual(x,z),residual(y,z)
    n=sqrt(scalar(a,a)*scalar(b,b))
    return None if n==0 else scalar(a,b)/n


def budget(load,positions,padded):
    assert len(load)==len(positions)==192
    fitted=[w[padded] for w in load]
    live=[w["live"] for w in load]
    active=[w["active"] for w in load]
    out={}
    for k,factor in (("gate_swiglu",4),("down",2)):
        t=[p[k] for p in positions]
        total=sum(t)
        assert min(t)>0
        unit=factor*D*H
        out[k]=dict(ms=total/1000,useful_TOPs=unit*R*len(t)/total/1e6,
              issued_model_TOPs=unit*sum(fitted)/total/1e6,
              r_rows=correlation(t,fitted),r_active=correlation(t,active),
              r_rows_given_active=correlation(t,fitted,active),
              r_active_given_rows=correlation(t,active,fitted),
              relative_to_unchanged_rate_ms={name:(
                    sum(fitted)-sum(w[name] if name!="perfect" else R for w in load)
                    )*total/sum(fitted)/1000 for name in ("live","ideal32","perfect")})
        order=sorted(range(len(load)),key=lambda i:active[i])
        out[k]["quartile_by_active"]=[]
        for a in range(0,len(order),48):
            sel=order[a:a+48]
            out[k]["quartile_by_active"].append(dict(n=len(sel),
                active=fmean(active[i] for i in sel),issued_rows=fmean(fitted[i] for i in sel),
                median_us=median(t[i] for i in sel),mean_us=fmean(t[i] for i in sel)))
    return out


def run(cap,ab):
    base=read(cap/"requests.json")
    test=read(ab/"requests.json")
    assert base["capture_only"] and base["complete"] and test["complete"]
    assert not base["natural"] and not test["natural"]
    same=("input_tokens","output_tokens","chunk","graph_mode","dataflow","binary","policy",
          "variant","refinement","pages","stage")
    assert all(base[k]==test[k] for k in same)
    assert base["dispatch"]["pci_bus_id"]==test["dispatch"]["pci_bus_id"]
    runs,plan=split(ab/"requests.json")
    assert len(runs)==2 and plan["profile_pair"]
    profiles=read(ab/"paired-profiles.json")
    assert len(profiles["runs"])==2 and profiles["separate"]
    records=cap/"moe-input/index.json"
    assert read(records)["reference"]==plan["ref"]["source"]
    raw,digest=trace_counts(cap)
    load=[work(x) for x in raw]
    assert all(w["live"]-w["ideal32"]==32*w["tail96"] for w in load)
    result=dict(source=plan["study"]["source"],reference=plan["ref"]["source"],
        capture=sha(records),counts=digest,request_log=sha(ab/"requests.json"),
        fixed=True,scope="same recipe and common.inputs()[0]; unmeasured weights/counters capture",
        routing={k:dict(total=sum(a[k] for a in load),minimum=min(a[k] for a in load),
                         maximum=max(a[k] for a in load)) for k in load[0]},arms={})
    for i,arm in enumerate(runs):
        assert arm in ("s296","pd16+cross","p_u1+cross")
        row=profiles["runs"][i]
        assert row["arm"]==arm and row["file"]==f"ffn-{i}.trace.json"
        assert row["profiled"]["audit"]["graph_replays"]==127
        trace=ab/row["file"]
        gpu,graphs=visits(trace)
        samples=[]
        prefill(gpu,positions=samples)
        kind="full" if arm=="s296" else "live"
        b=result["arms"][arm]=dict(sha256=sha(trace),model=kind,items=budget(load,samples,kind))
        print(arm,b["items"]["gate_swiglu"]["useful_TOPs"],b["items"]["down"]["useful_TOPs"])
        del gpu,graphs
    return result


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    for k in ("capture","pair","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    save(a.output,run(a.capture,a.pair))
