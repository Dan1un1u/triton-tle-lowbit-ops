"""Aggregate paired natural runs and the untimed multi-layer scan."""
import argparse
import gzip
import json
import math
import statistics as stat
from pathlib import Path


def read(path):
    with (gzip.open(path, "rt") if path.suffix==".gz" else path.open()) as f:
        header,*rows,end=map(json.loads,f)
    assert end["completed"] and len(rows)==end["count"]+header["warmup"]
    assert header["forced_tokens"]==0 and not header["profiler"]
    opts=header["options"]
    expected=dict(max_num_batched_tokens=8192,max_num_seqs=1,enable_prefix_caching=False,
                  tensor_parallel_size=1,enforce_eager=False,max_model_len=32896,block_size=64)
    assert expected.items()<=opts.items()
    assert opts["compilation_config"]["cudagraph_mode"]=="FULL_DECODE_ONLY"
    for s in rows:
        w=s["worker"]
        assert w["graph_replays"]==127 and not w["replaced"] and w["rank"]==0
        if header["arm"]=="portable":
            assert w["attention_calls"]=={str(n*8192):48 for n in range(1,5)}
            for k in ("qkv","attention_softmax","kv_write","o_proj","gate_up","swiglu","down"):
                assert w["portable_coverage"]["prefill"][k]==192
            if "ingress" in header["dispatch"]:
                using=s["mode"] not in ("previous","frozen") or (s["mode"]=="previous" and header.get("same_writer",False))
                assert w["ingress"]["calls"]==(192 if using else 0)
                assert w["ingress"]["sha256"]==header["dispatch"]["ingress"]["writer" if using else "original"]
            if s["mode"]!="frozen":
                pv=w["pv"]
                source=header["dispatch"]["previous" if s["mode"]=="previous" else "pv"]
                assert pv["hashes"]==[m["candidate.so"] for m in source["builds"]]
                assert pv["active"] and pv["protected"]==sorted(header["protected"])
                matched=s["mode"]=="matched"
                if __package__:
                    from .pv_accuracy import check_window, window
                else:
                    from pv_accuracy import check_window, window
                assert pv["variant"] == source["variant"]
                if not matched and window(source["variant"]):
                    check_window(pv)
                else:
                    expected=[] if matched else [i for i in range(48) if i not in set(pv["protected"])]
                    assert pv["used"]==({str(k*8192):expected for k in (2,3,4)} if expected else {})
                    assert pv["calibrations"]==len(expected)
                if "guard" in source:
                    assert pv["matched"]==matched
                    assert pv["fp_hashes"]==[m["candidate.so"] for m in source["guard"]["builds"]]
                    for k in (1,2,3,4):
                        ctx=str(k*8192)
                        assert sorted(pv["fp_used"].get(ctx,[])+pv["used"].get(ctx,[]))==list(range(48))
                else:
                    assert not matched and "fp_hashes" not in pv
        if header.get("twin61"):
            assert not ({"wall_s","tpot_ms","prefill_s","decode_s"}&s.keys())
            assert s["mode"]==("candidate","previous")[header["crossover_slot"]]
            twin=w["twin61"]
            names=("pv","previous")
            path=header["dispatch"][names[1-header["crossover_slot"]]]
            other=twin["other"]
            assert other["hashes"]==[b["candidate.so"] for b in path["builds"]]
            assert other["variant"]==path["variant"]
            assert other["hashes"][0]!=pv["hashes"][0] and other["hashes"][1]==pv["hashes"][1]
            assert {k:v for k,v in other.items() if k not in ("variant","hashes")}=={
                k:v for k,v in pv.items() if k not in ("variant","hashes")}
            changes=twin["changes"]
            assert set(changes)=={str(k*8192) for k in range(1,5)}
            assert all(len(xs)==48 and all(0<=x<=33554432 for x in xs) for xs in changes.values())
        elif header.get("retrieval57"):
            assert not ({"wall_s","tpot_ms","prefill_s","decode_s"}&s.keys())
            names=("q128","candidate","q8192") if header.get("query62") else ("candidate","frozen","matched")
            if header.get("budget_validation"):
                assert header["budget51"] and header["same_writer"] and header["retrieval57"]=="fresh"
                names=("candidate","previous","frozen")
            assert s["mode"]==names[header["retrieval_slot"]]
            if s["mode"] in ("q128","q8192"):
                assert header["retrieval57"]=="recheck"
                diag=w["query62"]
                assert diag["rows"]==int(s["mode"][1:]) and diag["ctx"]==32768
                assert diag["layers"]==[i for i in range(48) if i not in (4,14,45)]
                assert diag["hashes"]==pv["fp_hashes"]
                assert len(diag["prior_differences"])==45
                assert all(0<=n<=diag["rows"]*32*128 for n in diag["prior_differences"])
                assert sum(diag["prior_differences"])>0
            else:
                assert "query62" not in w
        elif header.get("layer_audit"):
            assert s["mode"]=="compare" and not ({"wall_s","tpot_ms","prefill_s","decode_s","correct"}&s.keys())
        else:
            assert math.isclose(s["tpot_ms"],s["decode_s"]*1000/127)
    return header,rows[header["warmup"]:]


def paired(path):
    head,rows=read(path)
    assert head["paired"] and all(r["domain"]=="trajectory" for r in rows)
    assert len({r["input_hash"] for r in rows})==1
    measurements=[r for r in rows if r["mode"]!="compare"]
    result={"header":head,"layers":[],"samples":[{k:v for k,v in r.items() if k!="worker"} for r in measurements],
            "modes":{}}
    if "guard" in head["dispatch"]["pv"]:
        result["fp_layers"]=[]
    for r in rows:
        if r["mode"]!="compare":
            continue
        for k,pairs in r["worker"]["pv"]["scan"].items():
            ids=r["worker"]["pv"]["used"][k]
            result["layers"].append(dict(context=int(k),input_hash=r["input_hash"],squared_norms=pairs,
                 l2={i:math.sqrt(x/y) for i,(x,y) in zip(ids,pairs)},
                 overall=math.sqrt(sum(x for x,y in pairs)/sum(y for x,y in pairs))))
        for k,pairs in r["worker"]["pv"].get("fp_scan",{}).items():
            ids=r["worker"]["pv"]["fp_used"][k]
            assert len(ids)==len(pairs)
            result["fp_layers"].append(dict(context=int(k),input_hash=r["input_hash"],squared_norms=pairs,
                 l2={i:math.sqrt(x/y) for i,(x,y) in zip(ids,pairs)},
                 overall=math.sqrt(sum(x for x,y in pairs)/sum(y for x,y in pairs))))
    for mode in (("frozen","matched","candidate") if head.get("three_way") else ("frozen","candidate")):
        subset=[r for r in measurements if r["mode"]==mode]
        result[mode+"_example"]=subset[0]["worker"]
        result["modes"][mode]={}
        for key in ("prefill_s","decode_s","wall_s"):
            values=[row[key] for row in subset]
            result["modes"][mode][key]=dict(n=len(values),median=stat.median(values),mean=stat.mean(values))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=paired(a.input)
    print(data["modes"])
    for line in data["layers"]:
        print(line["context"],line["overall"],[(k,round(v,5)) for k,v in line["l2"].items() if v>.01])
    a.output.write_text(json.dumps(data,indent=2,allow_nan=False))
