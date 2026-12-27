"""Short-context trace. Keep raw XProfiler files and kernel names private."""
import json
import sys
from pathlib import Path
from collections import Counter
from stage_lengths import replace


def stage(work,arm,label):
    script=work/label/"run.sh"
    code=script.read_text()
    if arm!="portable":
        # The official timeline defers event completion by default. That
        # would place the end of host submission inside the ongoing P1.
        # Use the same per-phase start/end fences as the portable trace.
        worker=work/label/"timeline_worker.py"
        body=worker.read_text()
        if "deferred = bool(traced)" in body:
            body=replace(body,"deferred = bool(traced)","deferred = False")
        assert "end.synchronize()" in body
        worker.write_text(body)
        # The stock wrapper only surrounds the portable arm with XProfiler.
        # Reuse that exact invocation on the official arms as well.
        start=code.index("        entry=(--entrypoint /usr/local/xprofiler")
        end=code.index("\n    fi",start)
        code=replace(code,"\nenv=(\n","\ntracing=1\n"+code[start:end]+"\nenv=(\n")
    script.write_text(code)


def collect(work,arm,label):
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"benchmarks/kunlun_p800/harness"))
    from collect_current_paired_phases import (read_events,is_user_range,
                read_prefix,is_xpu0_device_event,single_xpu_track)
    raw=json.loads((work/"results"/(label+".json")).read_bytes())
    assert raw["arm"]==arm and raw["done"] and raw["mode_probe"]=="xprofiler"
    assert len(raw["rows"])==2
    ctx=raw["rows"][-1]["ctx"]
    assert ctx in (8192,16384,24576,32768)
    assert raw["rows"][0]["ctx"]==ctx
    assert all(x["graphs"]==127 and x["forced"]==128 for x in raw["rows"])
    spans={}
    events=[]
    lanes=set()
    for e in read_events(work/"traces"/(label+".device.json")):
        if e.get("ph")!="X":
            continue
        start=e["ts"]
        name=e.get("name","")
        phase=read_prefix(name,arm)
        if phase and is_user_range(e):
            assert phase not in spans
            spans[phase]=(start,start+e["dur"])
        if is_xpu0_device_event(e):
            lanes.add(e["pid"])
            events.append((start,e["dur"],"__alias__" if phase else name,e["cat"]))
    single_xpu_track(lanes)
    assert set(spans)=={f"P{i+1}" for i in range(ctx//8192)}|{f"D{i:03d}" for i in range(1,128)}, (arm,len(spans))
    series={}
    categories=Counter()
    events.sort()
    cursor=0
    for phase,(a,b) in sorted(spans.items(),key=lambda row:row[1][0]):
        while cursor<len(events) and events[cursor][0]<a:
            cursor+=1
        group=[]
        while cursor<len(events) and events[cursor][0]<b:
            t,u,name,category=events[cursor]
            assert t+u<=b+.01 and u>=0,(phase,t-a,u,b-a)
            group.append([t-a,min(b,t+u)-t,name,category])
            categories[category]+=1
            cursor+=1
        assert group
        series[phase]=dict(period_us=b-a,events=group)
    result=dict(windows=series,tracks=categories,metadata=raw)
    out=work/"results"/(label+".raw.json")
    assert not out.exists()
    out.write_text(json.dumps(result,separators=(",",":"),allow_nan=False))
    print("PX_PROFILE",arm,len(series),categories,flush=True)


if __name__=="__main__":
    assert __debug__
    {"stage":stage,"collect":collect}[sys.argv[1]](Path(sys.argv[2]),sys.argv[3],sys.argv[4])
