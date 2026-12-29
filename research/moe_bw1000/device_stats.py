"""Local read-only samples from the selected render node. Never change GPU settings."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from collections import Counter
import json
import hashlib
import re
import statistics as st
import threading
import time


def sensors(node):
    node=Path(node).name
    if not re.fullmatch(r"renderD\d+",node): raise ValueError("use the selected render device")
    base=Path("/sys/class/drm")/node/"device"
    found={"busy_percent":(base/"gpu_busy_percent",1),
           "used_MiB":(base/"mem_info_vram_used",1024**2)}
    dirs=sorted((base/"hwmon").glob("hwmon[0-9]*"))
    if dirs:
        h=dirs[0]
        for i in (1,2): found["freq%d_MHz"%i]=(h/("freq%d_input"%i),1e6)
        found["power1_W"]=(h/"power1_average",1e6)
        for name in h.glob("temp*_label"):
            tag=name.read_text().strip()
            if tag in ("edge","junction","mem","core"):
                found[tag+"_C"]=(name.with_name(name.name.replace("_label","_input")),1000)
    return {k:v for k,v in found.items() if v[0].is_file()}


@contextmanager
def sample(node,out,enabled,period=.5):
    if not enabled:
        yield
        return
    # A sibling file does not enter the container or the frozen replay directory.
    f=out.with_name(out.name+".device.json")
    if f.exists(): raise FileExistsError(f)
    metrics=sensors(node)
    done=threading.Event()
    rec=dict(period=period,fields=sorted(metrics),samples=[],complete=False)
    def watch():
        while not done.is_set():
            row={"ns":time.time_ns()}
            for k,(p,den) in metrics.items():
                try: row[k]=int(p.read_text())/den
                except (OSError,ValueError): pass
            rec["samples"].append(row)
            done.wait(period)
    thread=threading.Thread(target=watch,daemon=True)
    thread.start()
    try:
        yield
        rec["complete"]=True
    finally:
        done.set()
        thread.join(timeout=3)
        with f.open("x") as fp:
            json.dump(rec,fp,separators=(",",":"),allow_nan=False)


def stats(samples,fields):
    by={}
    for key in fields:
        vals=[v[key] for v in samples if key in v]
        if not vals: continue
        by[key]=dict(n=len(vals),minimum=min(vals),maximum=max(vals),
                     median=st.median(vals),mean=st.fmean(vals))
    return by


def summary(record,run=None):
    assert record["complete"]
    samples=record["samples"]
    fields=record["fields"]
    assert len(samples)>0
    busy=[v for v in samples if v.get("busy_percent",0)>=90]
    out=dict(samples=len(samples),period=record["period"],observed=stats(samples,fields),
             busy90=stats(busy,fields))
    if run is not None:
        assert run["complete"]
        obs=Counter()
        split={}
        for v in run["samples"]:
            if "ffn_clock" not in v: continue
            a,b=v["ffn_clock"]
            assert a<b
            arm=v["arm"]
            section=[z for z in samples if a<=z["ns"]<=b]
            if section: obs[arm]+=1
            split.setdefault(arm,[]).extend(section)
        if split:
            out["per_arm"]={k:dict(windows=obs[k],samples=len(z),values=stats(z,fields))
                            for k,z in split.items()}
            assert sum(obs.values())==len(run["samples"])
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("job",type=Path)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    raw=args.job.with_name(args.job.name+".device.json").read_bytes()
    src=args.job/"requests.json"
    result=summary(json.loads(raw),json.loads(src.read_bytes()) if src.exists() else None)
    result["sha256"]=hashlib.sha256(raw).hexdigest()
    with args.dest.open("x") as fp: json.dump(result,fp,allow_nan=False)
