"""Isolate the Prefill QKV producer while reusing one captured Decode graph."""
import json
import math
from pathlib import Path
import statistics

MODES = ("round","q16_vec2","q16_vec2_rcp","q32_vec2_rcp","dpp16")


def reference_layout(method):
    assert method in MODES[1:]
    return "q32_vec2_rcp" if method=="dpp16" else "round"


def validate(data,control,candidate):
    assert data["complete"]
    return paired_records(data,control,candidate)


def paired_records(data,control,candidate):
    """Audit every pair, including raw checkpoints that lack a final summary."""
    # RPC returns integer keys while JSON encodes keys as strings. Compare
    # like for like on the captured audit and both producer dictionaries.
    data,control,candidate = json.loads(json.dumps([data,control,candidate]))
    from schedule_audit import TIMES, TRAJECTORY, ci
    from system_study import sequence, hit_proof, KEYS
    methods=data["layouts"]
    assert len(methods)==2 and methods[0]==reference_layout(methods[1])
    dpp=methods[1]=="dpp16"
    if dpp:
        assert control["out_rows"]==candidate["out_rows"]
        out=control["out_rows"]
        assert out["calls"]==192 and out["captured"]==48 and out["checked"] and not out["shadow"]
        assert set(out["binary"])=={"1","8192"}
    assert data["graph_mode"]=="FULL_DECODE_ONLY" and data["shape"]==[32768,8192,128]
    assert len(data["samples"])==2*data["rounds"]
    assert data["rounds"]>=16 and data["rounds"]%4==0
    assert control["producer"]["1"]==candidate["producer"]["1"]
    assert control["producer"]["8192"]["sha256"]!=candidate["producer"]["8192"]["sha256"]
    for method,doc in zip(methods,(control,candidate)):
        assert doc["prefill_layout"]==method and doc["decode_layout"]=="round"
        assert doc["query_exact"] and doc["page_bytes_exact"] and doc["calls"]==192
        assert [x["index"] for x in doc["records"]]==list(range(192))
        for r in doc["records"]:
            assert r["rows"]==8192 and r["row_binary"]==doc["producer"]["1"]
            for cut in ("prefill","row"):
                assert set(r[cut])==set("qkv") and all(0<=v<.01 for v in r[cut].values())
    seen=[[],[]]
    for n,y in enumerate(data["samples"]):
        r,j=divmod(n,2)
        i=sequence([0,1],r)[j]
        assert y["round"]==r and y["arm"]==i and y["hash"]==TRAJECTORY
        assert all(math.isfinite(y[t]) and 0<y[t]<=y["wall_s"] for t in TIMES)
        a=y["audit"]
        assert a["frozen_output_steps"]==128 and a["graph_replays"]==127
        assert [x for x in a["scheduled_items"] if x]==[8192]*4+[1]*127
        q=a["producer"]
        assert q["calls"]==192 and q["captured"]==48 and not q["checked"]
        assert q["method"]==methods[i] and q["binary"]==(control,candidate)[i]["producer"]
        if dpp:
            assert q["out_rows"]==dict(out,checked=False)
        for key in ("decode_pages","decode_mv","decode_route"):
            assert a[key]==data[key] and not a[key].get("shadow",False)
        hit_proof(a,data["flow"],data["expert"])
        v=a["pv"]
        assert v["variant"]==1153 and v["refinement"]==data["policy"]
        assert v["calls"]==192 and v["by_keys"]==a["attention_kv_lengths"]==dict.fromkeys(map(str,KEYS),48)
        assert v["effective"]==data["policy"]["counts"]
        seen[i].append(y)
    report={}
    for key in TIMES:
        values=[(x[key]-y[key])*1000 for x,y in zip(*seen,strict=True)]
        report[key]=dict(median_ms=[statistics.median(row[key] for row in a)*1000 for a in seen],
                         saved_ms=statistics.median(values),ci95_ms=ci(values),
                         wins=sum(v>0 for v in values))
    return report


def run(engine,report,args):
    from pv_common import inputs, rpc, sampler
    from system_study import sequence
    from bw1000_official_aiter_graph import publish,sample_request
    assert args.solo and args.decode_route=="key" and args.producer=="both"
    assert args.qkv_layout in MODES[1:] and args.prefill_map
    assert not any((args.page_shadow,args.mv_shadow,args.timeline,args.natural))
    candidate=json.loads(Path("joint.json").read_bytes())
    prompt,_=inputs()
    params=sampler()
    old=reference_layout(args.qkv_layout)
    data=dict(layouts=[old,args.qkv_layout],rounds=args.rounds,samples=[],complete=False,
              binary=report["binary"],policy=report["refinement"],flow=args.dataflow,
              expert=report["expert_proof"],graph_mode=report["graph_mode"],
              shape=[len(prompt),report["chunk"],128],board=report["dispatch"]["pci_bus_id"],
              decode_mv=report["capture"]["projection_capture"])
    assert rpc(engine,"select_qkv_layout",old)==old
    assert rpc(engine,"verify_producer",True)
    ref=sample_request(engine,prompt,params,-3)
    assert ref["audit"]["graph_replays"]==127
    control=rpc(engine,"verify_producer",False)
    if args.o_rows:
        control["out_rows"]=ref["audit"]["producer"]["out_rows"]
    publish(Path("qkv-baseline.json"),control)
    for r in range(-2,args.rounds):
        for i in sequence([0,1],r):
            name=data["layouts"][i]
            assert rpc(engine,"select_qkv_layout",name)==name
            y=sample_request(engine,prompt,params,r)
            a=y["audit"]
            for key in ("decode_pages","decode_route","decode_mv"):
                assert data.setdefault(key,a[key])==a[key]
            if r>=0:
                data["samples"].append(dict(round=r,arm=i,hash=y["output_token_sha256"],
                                      audit=a,**{k:y[k] for k in ("prefill_s","decode_s","wall_s")}))
            print("qkv",r,name,round(y["prefill_s"],6),round(y["wall_s"],6),flush=True)
        publish(Path("qkv-cross.json"),data)
    data["complete"]=True
    data["summary"]=validate(data,control,candidate)
    publish(Path("qkv-cross.json"),data)
