"""Calibrate the XProfiler C counters on this board, then test a bandwidth hypothesis."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def summarize(folder):
    hashes = {}
    def read(name):
        data = (folder/(name+".json")).read_bytes()
        hashes[name] = sha256(data).hexdigest()
        return json.loads(data)
    copy = read("control")
    directed = read("control_sdnn")
    trace = read("traffic_layers")
    quiet = read("quiet")
    x, y, z = (read(n+"-cache") for n in ("known","direct","widthv"))
    assert len({s["board"] for s in (copy,directed,trace,quiet)})==1
    assert trace["binaries"]==quiet["binaries"] and len(set(trace["binaries"].values()))==2
    assert quiet["tracing"] is False
    def metric(counters,k,d,duration_ms):
        bucket = counters["marks"][k]
        assert abs(bucket["duration_us"]/(1000*duration_ms)-1)<.1
        p=bucket[d]
        assert 0<p["area"] and p["n"]>0
        return p["area"]
    # Fit on paired copies only. Do not fit a separate constant per direction.
    # Retain the first-principles requested amounts. No tuning on PV data.
    scales=[]
    assert set(copy["marks"])==set(x["marks"]) and len(x["marks"])==9
    for k,r in copy["marks"].items():
        assert r["request_per_direction_bytes"] == int(k.split("_")[-1])*256*1024**2
        for d in ("Rd","Wr"):
            scales.append(r["request_per_direction_bytes"]/metric(x,k,d,r["device_ms"]))
    bpu=median(scales)
    worst_copy=max(abs(bpu/t-1) for t in scales)
    assert worst_copy<.01
    control=[]
    assert set(directed["marks"])==set(y["marks"]) and len(y["marks"])==12
    for k,r in directed["marks"].items():
        assert r["verified"] and r["width"] in (160,320)
        large=max(("Rd","Wr"),key=lambda t:r[t.lower()])
        n=r[large.lower()]
        small="Rd" if large=="Wr" else "Wr"
        assert n==256*r[small.lower()]
        obs=metric(y,k,large,r["device_ms"])*bpu
        assert 0 <= y["marks"][k][small]["area"]*bpu < .01*n
        control.append(dict(k=k,direction=large,expected=n,observed=obs,relative=obs/n-1))
    worst_directed=max(abs(c["relative"]) for c in control)
    assert worst_directed<.01
    rep=trace["repeat"]
    assert rep>0 and set(quiet["rows"])==set(trace["rows"])=={"99","147","166"}
    rows={}
    all_tags=set()
    for idx,r in trace["rows"].items():
        a=quiet["rows"][idx]
        assert r["exact_before_after"] and a["exact_before_after"] and r["control"]==a["control"]
        assert r["preconverted"]==a["preconverted"]
        planned=72*640*160*r["preconverted"]
        data={}
        for name,arm in r["timing"].items():
            path=a["timing"][name]
            stats=[s["ms"] for s in path["sets"]]
            assert len(stats)==8 and path["ms"]==median(stats)
            for s in path["sets"]:
                assert len(s["samples_ms"])==9 and s["ms"]==median(s["samples_ms"])
            dct=dict(ms=median(stats),sets=stats,Rd=[],Wr=[])
            for block in range(4):
                tag=f"PV_K640_BW_{idx}_{block}_{name}"
                all_tags.add(tag)
                for d in ("Rd","Wr"):
                    dct[d].append(bpu*metric(z,tag,d,arm["marked_ms"][tag])/rep)
            data[name]=dct
        old,new=data["pinned"],data["packed"]
        savings=lambda key:[p-q for p,q in zip(old[key],new[key])]
        delta=median(savings("Rd"))
        wins=savings("sets")
        assert abs(delta-planned)<.005*median(old["Rd"])
        assert abs(median(savings("Wr")))<.01*median(old["Wr"])
        rows[idx]=dict(arms=data,windows=r["preconverted"],planned=planned,
                       saved_bytes=delta,write_diff=median(savings("Wr")),fraction=delta/median(old["Rd"]),
                       paired_us=1000*median(wins),min_us=1000*min(wins),max_us=1000*max(wins),
                       ratio=old["ms"]/new["ms"],wins=sum(v>0 for v in wins))
    assert all_tags==set(z["marks"])
    return dict(board=quiet["board"],binaries=quiet["binaries"],replays_per_marker=rep,
                disclaimer="Consumer only, prepack excluded. HBM volume estimated using same-board calibration.",
                bytes_per_counter_us=bpu,max_copy_error=worst_copy,max_direction_error=worst_directed,
                directed=control,copy_bytes_per_counter_us=scales,rows=rows,
                reports=hashes,traces={lab:src["trace"] for lab,src in zip(("copy","directed","pv"),(x,y,z))})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    r=summarize(args.folder)
    args.output.write_bytes((json.dumps(r,indent=2,allow_nan=False)+"\n").encode())
    print("fitted",r["bytes_per_counter_us"],r["max_copy_error"],r["max_direction_error"])
    for i,v in r["rows"].items():
        print(i,*[round(median(a["Rd"])/1e6,3) for a in v["arms"].values()],
              *[round(v[k],5) for k in ("fraction","paired_us","min_us","max_us","ratio","wins")])
