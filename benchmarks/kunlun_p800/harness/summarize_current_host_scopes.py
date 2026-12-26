from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from collect_current_paired_phases import is_xpu0_device_event, is_user_range, read_events, read_prefix, single_xpu_track

raw=Path(sys.argv[1])
markers, ranges, device = {}, [], []
tracks = set()
for event in read_events(raw):
    if event.get("ph")!="X" or event.get("dur",0)<=0:
        continue
    name=event.get("name","")
    t, dt=event["ts"],event["dur"]
    phase=read_prefix(name,"portable")
    if phase and is_user_range(event):
        assert phase not in markers
        markers[phase]=(t,t+dt)
    elif name.startswith("P800_SCOPE_") and is_user_range(event):
        ranges.append((t,t+dt,name.removeprefix("P800_SCOPE_")))
    elif is_xpu0_device_event(event):
        if phase or name.startswith("P800_SCOPE_"):
            name="__unresolved_range_alias__"
        tracks.add(event["pid"])
        device.append((t,t+dt,name))
assert len(markers)==131
hardware_track = single_xpu_track(tracks)
device.sort()
spans=[]
for a,b,_ in device:
    if spans and a <= spans[-1][1]:
        left,right=spans[-1]
        spans[-1]=(left,max(b,right))
    else:
        spans.append((a,b))
starts=[x[0] for x in spans]
ends=[x[1] for x in spans]
dstart=[x[0] for x in device]
out={}

def seconds(usec):
    return usec/1000.

def totals(groups):
    return {k:dict(n=len(x), host_scope_ms=seconds(sum(p[0] for p in x)),
                   recorded_device_overlap_ms=seconds(sum(p[1] for p in x)),
                   device_uncovered_ms=seconds(sum(p[0]-p[1] for p in x)),
                   median_scope_us=median(p[0] for p in x)) for k,x in sorted(groups.items())}

whole=defaultdict(list)
for tag,(a,b) in sorted(markers.items()):
    if not tag.startswith("P"):
        continue
    by_scope=defaultdict(list)
    lo,hi=bisect_left(dstart,a),bisect_left(dstart,b)
    phase_kernels=defaultdict(lambda:[0.,0])
    for l,r,name in device[lo:hi]:
        phase_kernels[name][0]+=max(0,min(r,b)-l)/1000
        phase_kernels[name][1]+=1
    for left,right,key in ranges:
        if left<a or right>b:
            continue
        first=bisect_right(ends,left)
        last=bisect_left(starts,right)
        overlap=sum(max(0,min(right,y)-max(left,x)) for x,y in spans[first:last])
        by_scope[key].append((right-left,overlap))
        whole[key].append((right-left,overlap))
    out[tag]=dict(window_ms=seconds(b-a), hosts=totals(by_scope),
                  device=sorted([(key,*value) for key,value in phase_kernels.items()],key=lambda d:-d[1]))
m=totals(whole)
assert m["SCALE_CHECK_READ"]["n"]==m["RANGE_FLAGS_READ"]["n"]==m["BOUNDED_ROUTES_SUBMIT"]["n"]==192
assert m["REPAIR_PLAN"]["n"]==192
report = dict(prefill=out, summary=m, graph_replays=127, hardware_track=hardware_track)
Path("scope-phases.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(m,indent=2))

