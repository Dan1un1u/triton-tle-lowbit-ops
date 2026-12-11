from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from collect_current_paired_phases import read_events, read_prefix, union

raw=Path(sys.argv[1])
markers, ranges, device, names = {}, [], [], []
for event in read_events(raw):
    if event.get("ph")!="X" or event.get("dur",0)<=0:
        continue
    name=event.get("name","")
    t, dt=event["ts"],event["dur"]
    phase=read_prefix(name,"portable")
    if phase:
        assert phase not in markers
        markers[phase]=(t,t+dt)
    elif name.startswith("P800_SCOPE_"):
        ranges.append((t,t+dt,name.removeprefix("P800_SCOPE_")))
    elif event.get("pid")=="XPU0 HW(0000:bb:00.0)" and event.get("cat") in {"sdnn","cluster","async_dma"}:
        device.append((t,t+dt,name))
assert len(markers)==131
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
Path("scope-phases.json").write_text(json.dumps(dict(prefill=out,summary=m,graph_replays=127),indent=2)+"\n")
print(json.dumps(m,indent=2))

