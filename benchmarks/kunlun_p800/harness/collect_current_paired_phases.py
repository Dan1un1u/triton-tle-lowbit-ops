"""Read the XPU trace incrementally and keep only marked request intervals."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import re


def read_events(path):
    decoder=json.JSONDecoder(strict=False)
    size=2**21
    with path.open(encoding="utf-8",errors="replace") as stream:
        chunk=stream.read(size)
        position=chunk.index('"traceEvents":[')+len('"traceEvents":[')
        while True:
            if len(chunk)-position<65536:
                chunk=chunk[position:]+stream.read(size)
                position=0
            if not chunk:
                raise ValueError("Trace ended before the event array closed")
            lead=chunk[position]
            if lead in ", \r\n\t":
                position+=1
                continue
            if lead=="]":
                return
            try:
                event,position=decoder.raw_decode(chunk,position)
            except json.JSONDecodeError:
                if len(chunk)-position>32*1024*1024:
                    raise
                new_data=stream.read(size)
                if not new_data:
                    raise
                chunk=chunk[position:]+new_data
                position=0
                continue
            yield event


def union(spans):
    duration=0.0
    covered_end=float("-inf")
    for left,right in sorted(spans):
        duration+=max(0.,right-max(left,covered_end))
        covered_end=max(right,covered_end)
    return duration


def read_prefix(name, arm):
    match=re.match(r"^P800_TIMELINE_"+arm.upper()+r"_(P[1-4]|D\d{3})$",name)
    return match.group(1) if match else None


def is_user_range(event):
    # XProfiler sometimes labels a TaskSystemKernel and its actual SDNN
    # launch with the text of an earlier user range. Only the CPU marker
    # identifies a phase. Anonymous synthetic fixtures omit the category.
    return event.get("cat") in (None, 0, "0") and not str(event.get("pid","")).startswith("XPU")


def is_xpu0_device_event(event):
    # The launcher exposes one card to XProfiler as logical XPU0.
    pid = event.get("pid")
    return (
        isinstance(pid, str) and pid.startswith("XPU0 HW(") and pid.endswith(")")
        and event.get("cat") in {"sdnn", "cluster", "async_dma"}
    )


def single_xpu_track(tracks):
    if len(tracks) != 1:
        raise ValueError(f"Expected one XPU0 hardware track, found {sorted(tracks)}")
    return next(iter(tracks))


def collect(path, arm):
    markers={}
    durations=[]
    selected=Counter()
    tracks=set()
    for e in read_events(path):
        if e.get("ph")!="X":
            continue
        name=e.get("name","")
        phase=read_prefix(name,arm)
        if phase and is_user_range(e):
            assert phase not in markers,phase
            markers[phase]=(e["ts"],e["ts"]+e["dur"])
        cat=e.get("cat")
        if is_xpu0_device_event(e):
            tracks.add(e["pid"])
            if phase or name.startswith("P800_SCOPE_"):
                name="__unresolved_range_alias__"
            durations.append((e["ts"],e["dur"],name,cat))
            selected[cat]+=1
    expected={f"P{i}" for i in range(1,5)}|{f"D{i:03d}" for i in range(1,128)}
    assert set(markers)==expected,(arm,len(markers),sorted(expected-set(markers))[:8])
    hardware_track = single_xpu_track(tracks)
    ordered=sorted((left,right,stage) for stage,(left,right) in markers.items())
    ix=0
    entries={name:[] for name in ("P1","P2","P3","P4","D")}
    for left,duration,name,category in sorted(durations):
        while ix<len(ordered) and ordered[ix][1]<=left:
            ix+=1
        if ix==len(ordered):
            break
        start,end,phase=ordered[ix]
        if left<start or duration<=0:
            continue
        stage=phase if phase.startswith("P") else "D"
        entries[stage].append((left,min(left+duration,end),name,category))
    result={}
    for phase,work in entries.items():
        assert work,(phase,len(durations))
        total=defaultdict(lambda:[0.,0])
        for begin,end,name,cat in work:
            total[name][0]+=(end-begin)/1000
            total[name][1]+=1
        result[phase]=dict(
            marked_ms=sum((r-l)/1000 for s,(l,r) in markers.items() if s.startswith(phase)),
            busy_ms=union((l,r) for l,r,_,_ in work)/1000,
            summed_kernel_ms=sum(x[0] for x in total.values()),
            launched=len(work),
            kernels=sorted((dict(kernel=k,milliseconds=x[0],count=x[1])
                            for k,x in total.items()),key=lambda x:-x["milliseconds"]),
        )
    return dict(arm=arm, source=str(path), hardware_track=hardware_track,
                marks=len(markers), traced_kernel_counts=dict(selected), phases=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=("bf16","w8a8","portable"))
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    report=collect(a.input,a.arm)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    for phase,row in report["phases"].items():
        print(phase,round(row["busy_ms"],2),row["launched"],flush=True)
