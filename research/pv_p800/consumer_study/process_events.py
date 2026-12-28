from pathlib import Path
from hashlib import sha256
import json,sys

def stages(base):
    body=(base/"run/results/split-decode-query-scales-fused.json").read_bytes()
    p=json.loads((base/"fixed.json").read_bytes())["formal"]
    assert sha256(body).hexdigest()==p["source"]
    rows=[x for x in json.loads(body)["samples"] if x["projection_arm"]=="candidate"]
    assert [[r[k] for k in ("prefill_s","decode_s","wall_s")] for r in rows]==p["seconds"]
    events=[]
    for r in rows:
        series=r["phase_event_ms"]
        assert [(k,v) for k,v,_ in series]==[("P1",8192),("P2",8192),("P3",8192),("P4",8192),("D",127)]
        events.append([v for _,_,v in series])
    return events

if __name__=="__main__":
    assert __debug__
    root=Path(sys.argv[1])
    values=[stages(root/str(j)) for j in range(4)]
    with (root/"observed.json").open("x") as f:
        json.dump(values,f,allow_nan=False)
