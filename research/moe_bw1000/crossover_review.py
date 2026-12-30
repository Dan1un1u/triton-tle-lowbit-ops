"""Verify M196/M197 dev-only crossovers, outside the model container.

All paired uncertainty is conditional on the single captured Decode graph.
Timing excludes the two tagged checks and the independent profiler replays.
Only summaries leave the host. No request or generated text is exported.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean

from ffn_mode import order
from ffn_issue_study import ARMS,DUET

FIELDS=("prefill_s","decode_s","wall_s")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def effects(values,draws,draw_pair):
    def interval(sample,reps):
        data=sorted(fmean(sample[i] for i in indexes) for indexes in reps)
        cut=len(data)//40
        return [data[cut],data[-1-cut]]
    pair=[(x+y)/2 for x,y in zip(values[::2],values[1::2])]
    return dict(saved_ms=fmean(values),wins=sum(x>0 for x in values),
                by_order_ms=[fmean(values[i::2]) for i in (0,1)],
                ci95_ms=interval(values,draws),two_prompt_ci95_ms=interval(pair,draw_pair))


def clocks(data,draws,balanced,check):
    from ffn_replay_clock import sequence
    marked=data["clocked"]
    plain=data["rows"]
    assert data["event_order"]==[[i,z,c] for i in range(16) for z,c in sequence(i)]
    assert len(marked)==len(plain)==64 and len(data["warm_event"])==2
    assert not any("events" in r for r in plain)
    def ledger(row):
        v=row["events"]
        assert v["steps"]==len(v["events_ms"])==len(v["host_api_ms"])==127
        assert len(v["between_ms"])==126
        assert min(v["events_ms"])>0 and min(v["host_api_ms"]+v["between_ms"])>=0
        graph=sum(v["events_ms"])
        gap=sum(v["between_ms"])
        window=v["window_ms"]
        assert abs(graph+gap-window)<.25
        decode=row["decode_s"]*1000
        return dict(graph=graph,gaps=gap,window=window,host_api=sum(v["host_api_ms"]),
                    host_span=v["cpu_span_ms"],decode=decode,outside=decode-window,
                    wall=row["wall_s"]*1000)
    for z,r in enumerate(data["warm_event"]):
        check(r,0,z)
        ledger(r)
    rows=[]
    for n,r in enumerate(marked):
        check(r,n//4,order(n//4)[n%4])
        assert r["policy"]==plain[n]["policy"] and r["prompt"]==plain[n]["prompt"]
        row=ledger(r)
        row["event_effect"]=row["decode"]-plain[n]["decode_s"]*1000
        rows.append(row)
    values={}
    for key in rows[0]:
        by=[[fmean(rows[k][key] for k in range(4*i,4*i+4) if marked[k]["policy"]==z)
             for i in range(16)] for z in (0,1)]
        diff=[a-b for a,b in zip(*by,strict=True)]
        values[key]=dict(means_ms=list(map(fmean,by)),**effects(diff,draws,balanced))
    return dict(warmups=2,paired_marked=64,measured_steps=64*127,
                event_contrast="marked minus plain",stats=values)



def summarize(data,choice,repeat=10000):
    assert data["diagnostic"] and data["verified"]
    g=dict(slot=1,mode="rgt",proof=data["graph_id"])
    rows=data["rows"]
    assert len(rows)==64 and len(data["traces"])==6
    kind="choice" if choice else "issue"
    def verify(row,i,z,trace=False,stamp=False):
        assert row["prompt"]==i and row["policy"]==z
        assert row["graph"]==g and row["replays"]==127
        assert all(0<row[k]<60 for k in FIELDS)
        assert row["wall_s"]>=max(row[t] for t in FIELDS[:2])
        assert row["file"]==(f"ffn-{kind}-{z}-dev{i}.trace.json" if trace else None)
        if choice:
            assert stamp==(z>=2)
            assert row["counts"]==([0,0] if not stamp else [6096,0] if z==2 else [0,6096])
        else:
            assert row["calls"]==192 and row["gate"]==data["gates"][z]["sha256"]
            if "down_issue" in data:
                assert row["down"]==data["downs"][z]["sha256"]
    for i in range(16):
        for n,z in enumerate(order(i)): verify(rows[4*i+n],i,z)
    for n,r in enumerate(data["traces"]):
        i=n//2
        verify(r,i,(i+n)%2,trace=True)
    if choice:
        assert data["matched"]==(140 if "clocked" in data else 74) and data["mode"]==["10/64","13/164"]
        for row,(i,z) in zip(data["stamps"],[(0,2),(0,3),(15,3),(15,2)],strict=True):
            verify(row,i,z,stamp=True)
    else:
        assert data["matched"]==72 and data["arms"]==list(DUET if "down_issue" in data else ARMS)
        for r,z in zip(data["untimed"],[0,1],strict=True): verify(r,0,z)
    rng=Random(196+int(not choice))
    def draw(n):
        return [[rng.randrange(n) for _ in range(n)] for _ in range(repeat)]
    draws,balanced=draw(16),draw(8)
    stats={}
    for k in FIELDS:
        by=[[1000*fmean(x[k] for x in rows[4*i:4*i+4] if x["policy"]==z)
             for i in range(16)] for z in (0,1)]
        delta=[a-b for a,b in zip(*by)]
        stats[k]=dict(means_ms=list(map(fmean,by)),**effects(delta,draws,balanced))
    extra=dict(clock=clocks(data,draws,balanced,verify)) if "clocked" in data else {}
    return dict(kind=kind,graph_id=data["graph_id"],matched=data["matched"],timed=64,**extra,
                unit="development prompt",n=16,replicates=repeat,seed=196+int(not choice),
                stats=stats,diagnostic=True)


def trace(job,data,choice,*,records_only=False):
    from paired_trace import visits,prefill,decode,product_signature
    records=[]
    for r in data["traces"]:
        path=job/r["file"]
        packet_audit={}
        gpu,graphs=visits(path,packet_audit=packet_audit)
        d=decode(graphs,"rgt",device_choice=choice)
        assert d["n"]==127 and d["nodes"]==436
        if not choice: product_signature(graphs,164)
        from ffn_encoder_live import NEW
        guarded=r.get("encoder")==NEW["sha256"]
        p=prefill(gpu,expected=True,encoder="_stored" if guarded else "_encode_product")
        pc,dc=p["components"],d["components"]
        assert pc["gate_swiglu"]["count"]==192
        assert dc["gate"]["count"]==dc["tail"]["count"]==6096
        record=dict(prompt=r["prompt"],policy=r["policy"],sha=digest(path),signature=d["signature"],
                    packet_audit=packet_audit,
                    prefill={k:v["sum_ms"] for k,v in pc.items()},
                    decode={k:v["sum_ms"] for k,v in dc.items()},
                    graph={k:v["sum_ms"] for k,v in d["intervals"].items()})
        records.append(record)
        del gpu,graphs
    assert len({v["signature"] for v in records})==1
    if records_only: return records
    totals={}
    for key in ("prefill","decode","graph"):
        totals[key]={}
        for component in records[0][key]:
            diff=[]
            for i in range(3):
                a,b=sorted(records[2*i:2*i+2],key=lambda r:r["policy"])
                diff.append(a[key][component]-b[key][component])
            totals[key][component]=fmean(diff)
    return dict(separate_replay=True,requests=records,mean_saved_ms=totals)


def report(job):
    p=read(job/"ffn-plan.json")
    q=read(job/"requests.json")
    assert p["study"]["verified"] and not p["study"]["extra_files"]
    assert p["task"]=="natural" and p["audit_dev"] and not p.get("panel")
    assert p["decode_pair"]=="rgt" and p["packed_decode"]==164
    assert bool(p.get("device_crossover"))!=bool(p.get("gate_issue"))
    choice=bool(p.get("device_crossover"))
    assert q["natural"] and q["complete"] and bool(q.get("timing_ineligible"))==choice
    duet="down_issue" in p
    if duet: assert not choice
    controls=DUET if duet else ARMS
    assert len(q["samples"])==32 and p["arms"]==q["arms"]==["s296",controls[int(not choice)]]
    assert read(job/"ffn-receipt.json")==dict(complete=True,sha256=digest(job/"requests.json"))
    assert all(digest(job/k)==h for k,h in p["overlay"].items())
    assert all(digest(job/(k+".so"))==h for k,h in p["proof"]["libraries"].items())
    g=q["ffn_graphs"]
    assert g["capture_slots"]==[0,1] and g["counts"]==dict.fromkeys("rgt",48)
    assert g["product_links"]==48
    tracefile=job/("ffn-choice.json" if choice else "ffn-issue-pairs.json")
    data=read(tracefile)
    assert data["graph_id"]==g["id"]
    assert bool(p.get("event_audit"))==("clocked" in data)
    if p.get("event_audit"): assert choice
    if choice:
        assert g["diagnostic"] and p["device_crossover"]["libraries"]==data["libraries"]
        for k,name in (("gate","controlled_gate"),("tail","controlled_tail")):
            assert g["overrides"][k]["symbol"]==name
            assert g["overrides"][k]["library"]==data["libraries"]["ffn_mode"+k]
    else:
        from ffn_issue_live import validate,IMAGE
        v=read(job/"ffn-issue-loaded.json")
        b={k.removesuffix("+cross"):p["proof"]["binaries"][k] for k in (*ARMS,*controls)}
        assert p["gate_issue"]==data["issue"]
        assert digest(job/IMAGE)==v["after"]==data["issue"]["after"]
        validate(v,b)
        assert [b[k.removesuffix("+cross")]["gate"] for k in controls]==data["gates"]
        assert duet==("down_issue" in data)
        if duet:
            from ffn_duet_live import validate as checked,IMAGE as DOWN_IMAGE
            record=read(job/"ffn-down-loaded.json")
            assert p["down_issue"]==data["down_issue"]
            assert digest(job/DOWN_IMAGE)==record["after"]==data["down_issue"]["after"]
            checked(record,b)
            assert [b[k.removesuffix("+cross")]["down"] for k in controls]==data["downs"]
    ref={}
    for n,r in enumerate(q["samples"]):
        i=n//2
        assert i==r["pair"] and r["arm"]==p["arms"][(i+n)%2]
        a=r["audit"]
        assert a["graph_replays"]==127 and a["pv"]["calls"]==192
        assert a["ffn_graph"]==dict(slot=(i+n)%2,mode="rgt",proof=data["graph_id"])
        sig=(r["domain"],r["input_hash"],r["output_hash"])
        assert ref.setdefault(i,sig)==sig
    assert {ref[i][0] for i in range(3)}=={"lookup","squad","hotpot"}
    out=summarize(data,choice)
    out.update(source=p["study"]["source"],request_sha=digest(job/"requests.json"),
               crossover_sha=digest(tracefile),proof=p["proof"]["sha256"],
               objects=data["libraries"] if choice else data["gates"])
    out["trace"]=trace(job,data,choice)
    if duet: out.update(down_objects=data["downs"],kind="down_issue",arms=list(DUET))
    return out


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("job",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    result=report(args.job)
    with args.out.open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
    print(result["stats"])
