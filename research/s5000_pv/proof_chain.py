"""Audit the tested library, runtime dispatch and paired validation logs offline.

All arguments refer to compact evidence. No live accelerator or customer
weights are needed for these checks. Output tolerances belong to the specific
comparisons where stated. Algorithm drift is reported even above one percent.
"""
import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

from adaptive_analysis import check_calls
from audit import read
from layer_audit import records,summary,exceedances

HERE=Path(__file__).resolve().parent
CHUNKS=(8192,16384,24576,32768)


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def identities(h,rows,op):
    # The host proof includes hashes for the generated .mu and .hpp files.
    # audit.read verifies both loaded DSOs *on every individual request*.
    a=h["dispatch"]
    assert h["arm"]=="portable"
    fp_only=h.get("fp16_only",False)
    if fp_only:
        assert h["matched_only"] and not h.get("adaptive") and h["protected"]==[]
        assert not h.get("crossover") and not h.get("layer_audit") and "previous" not in a
        assert rows and all(r["mode"]=="matched" for r in rows)
    else:
        assert h["adaptive"] and h["protected"]==[4,14,45]
    assert h["options"]["dtype"]=="bfloat16" and h["options"]["enable_chunked_prefill"]
    assert h.get("budget51",False)==("budget_calibrator" in op)
    if h.get("budget51"):
        assert a["budget"]["calibrator"]==op["budget_calibrator"]
    p=a["pv"]
    if fp_only:
        assert p==dict(variant="fp16-only",builds=[],guard=op["guard"])
    else:
        assert p==dict(op["proof"],guard=op["guard"])
    for k in ("proof","guard"):
        q=op[k]
        assert q["elements"]==33554432 and 0<=q["pytorch_l2"]<.01
    assert [(z["layer"],z["context"]) for z in op["measurements"]]==[
        (47,32768),(26,16384),(26,24576),(26,32768)], "wrong operator inputs"
    w=a["ingress"]
    assert w["cases"]>=48
    for z in op["measurements"]:
        assert z["from_projection"]["writer_bit_exact"] and z["writer_sha256"]==w["writer"]
        if "previous" in a:
            assert h.get("same_writer",False)==op.get("same_writer",False)
            assert a["previous"]["builds"]==z["prior_proof"]["builds"]
    for r in rows:
        pv=r["worker"]["pv"]
        if r["mode"]=="frozen":
            if h.get("budget_validation"):
                assert h["retrieval57"]=="fresh" and h["retrieval_slot"]==2
            else:
                assert h.get("frozen_slot",h.get("retrieval_slot"))==1
            assert not pv["active"] and not pv["used"] and not pv["fp_used"]
            assert not pv["calibrations"] and not r["worker"]["ingress"]["calls"]
        elif r["mode"]=="matched":
            assert pv["matched"] and not pv["used"] and pv["calibrations"]==0
        elif h.get("budget51") and r["mode"]=="candidate":
            if h.get("retrieval_r51_only"):
                assert "previous" not in a and not h.get("same_writer")
                assert h.get("retrieval57")=="fresh" and h["retrieval_slot"]==0
                assert pv["calibrations"]==45 and op["same_writer"]
            else:
                assert h["same_writer"] and a["previous"]==p
            assert pv["budget_limit"]==224 and "v_range16" not in pv
            assert pv["zero_center"]=={str(k):[0] for k in CHUNKS[1:]}
            sig=a["budget"]
            assert sig["calibrator"]==sha(HERE/"prefix51.py")
            assert sig["pytorch_contexts"]==15 and 0<=sig["maximum"]<.01
            assert sig["fp8"]==pv["hashes"] and sig["contexts"]==135
        else:
            assert "budget_limit" not in pv
            check_calls(pv,h["protected"])
    return dict(fp8=[b["candidate.so"] for b in p["builds"]],
                fp16=[b["candidate.so"] for b in p["guard"]["builds"]],writer=w["writer"],
                variant=p["variant"],guard=p["guard"]["variant"])


def aggregate_scan(rows):
    data=records(rows)
    def subset(select):
        part=[r for r in data if select(r)]
        return dict(**summary(part),exceeded=exceedances(part))
    return dict(all=subset(lambda _:True),fp8=subset(lambda z:z["fp8"]),fp16=subset(lambda z:not z["fp8"]),
                by_layer={i:subset(lambda z:z["layer"]==i) for i in range(48)},
                by_context={i:subset(lambda z:z["context"]==i) for i in CHUNKS})


def audit(opfile,logs,ir=None,scan=False):
    op=load(opfile)
    hdr=[]
    groups=[]
    verified=None
    for log in logs:
        h,r=read(log)
        assert h["gpu"]==op["gpu"], "operator and model must run on the same board"
        assert len(r)==h["count"] and bool(h.get("layer_audit"))==scan
        identity=identities(h,r,op)
        if verified:
            assert verified==identity and hdr[0]["gpu"]==h["gpu"]
        verified=identity
        hdr.append(h)
        groups.append(r)
    out=dict(hardware_card=hdr[0]["gpu"],op_card=op["gpu"],identity=verified,
             operation_sha256=sha(opfile),logs={path.name:sha(path) for path in logs})
    if hdr[0].get("budget51"):
        assert not scan
        if hdr[0].get("retrieval_r51_only"):
            h,=hdr
            assert not h.get("budget_validation") and not h.get("crossover")
            assert not h.get("query62") and not h.get("same_writer") and not h.get("step_audit")
            assert h["warmup"]==6 and h["first"]==0 and h["count"]==768
            assert h["retrieval57"]=="fresh" and h["retrieval_slot"]==0
            out["retrieval_r51_only"]=True
        elif hdr[0].get("budget_validation"):
            assert all(h["budget_validation"] and h["same_writer"] and h["warmup"]==6 and h["first"]==0 for h in hdr)
            assert len(hdr)==(2 if hdr[0].get("extended44") else 3)
            out["budget_validation"]=True
        else:
            assert len(hdr)==3
        assert all(h["budget51"] and h["dispatch"]["budget"]==hdr[0]["dispatch"]["budget"] for h in hdr)
        out["budget"]=hdr[0]["dispatch"]["budget"]
    if ir:
        compiled=load(ir)
        for code,typ in (("fp8","e4m3"),("fp16","fmma")):
            if code=="fp8" and verified["variant"]=="fp16-only":
                assert not verified["fp8"] and all(h["fp16_only"] for h in hdr)
                continue
            v=compiled[verified["variant" if code=="fp8" else "guard"]]
            assert v["sha256"]==verified[code][0] and v["pv"]==typ
            assert v["sequence"][:5]==["QK","commit","PV","commit","wait1"]
            assert v["sequence"].count("pack")==int(code=="fp8")*4
        out["ir_sha256"]=sha(ir)
    if scan:
        rows=sorted(itertools.chain.from_iterable(groups),key=lambda r:r["index"])
        extra=hdr[0].get("extended44",False)
        assert all(bool(h.get("extended44"))==extra for h in hdr)
        pinned=(HERE/("extended44.txt" if extra else "request_ids.txt")).read_text().splitlines()
        if extra:
            assert len(rows)==len(pinned)==832 and [r["index"] for r in rows]==list(range(832))
            assert Counter(r["domain"] for r in rows)=={"hotpot":320,"squad":416,"lookup":96}
            out["extended44"]=True
        for h,g in zip(hdr,groups):
            assert h["indices"]==[r["index"] for r in g]
        assert len({r["index"] for r in rows})==len(rows)
        assert all(pinned[r["index"]]==r["input_hash"] for r in rows)
        if len(rows)==384:
            assert [r["index"] for r in rows]==list(range(384))
        out.update(n=len(rows),summary=aggregate_scan(rows))
    else:
        assert all(len(g)==len(groups[0]) for g in groups)
        if hdr[0].get("retrieval57"):
            slots=[0] if out.get("retrieval_r51_only") else [0,1,2]
            assert [h["retrieval_slot"] for h in hdr]==slots
            assert all(h["retrieval57"]==hdr[0]["retrieval57"] for h in hdr)
            out.update(diagnostic_only=True,retrieval57=hdr[0]["retrieval57"])
        if hdr[0].get("step_audit"):
            assert all(h["step_audit"] for h in hdr)
            assert all(len(x["worker"]["step_times"]["replay_ms"])==127 for g in groups for x in g)
            out.update(diagnostic_only=True,step_audit=True)
        if "repeat_input" in hdr[0]:
            prompt=hdr[0]["repeat_input"]
            assert all(h["repeat_input"]==h["first"]==prompt for h in hdr)
            key=(HERE/"request_ids.txt").read_text().splitlines()[prompt]
            assert all(x["input_hash"]==key and x["repeated_index"]==prompt for g in groups for x in g)
            out.update(diagnostic_only=True,repeated_input=prompt)
        out.update(n=len(groups[0]),modes=[r[0]["mode"] for r in groups])
        assert len(set(out["modes"]))==len(groups)
        for x in zip(*groups,strict=True):
            assert len({r["input_hash"] for r in x})==len({r["domain"] for r in x})==1
        if "frozen_slot" in hdr[0]:
            assert [h["frozen_slot"] for h in hdr]==[0,1]
            assert out["modes"]==["candidate","frozen"] and out["n"]%2==0
            for i,(a,b) in enumerate(zip(*groups,strict=True)):
                assert (a["pair_position"],b["pair_position"])==(i%2,1-i%2)
            out["orders"]={"AB":out["n"]//2,"BA":out["n"]//2}
        if out.get("retrieval_r51_only"):
            assert out["modes"]==["candidate"] and out["n"]==768
            assert all("pair_position" not in x for x in groups[0])
        elif hdr[0].get("retrieval57"):
            if hdr[0].get("budget_validation"):
                assert out["modes"]==["candidate","previous","frozen"] and out["n"]==768
                assert hdr[0]["retrieval57"]=="fresh"
            elif hdr[0].get("query62"):
                assert all(h["query62"] and h["retrieval57"]=="recheck" for h in hdr)
                assert out["modes"]==["q128","candidate","q8192"] and out["n"]==192
                out["query62"]=True
            else:
                assert not any(h.get("query62") for h in hdr)
                assert out["modes"]==["candidate","frozen","matched"]
            c=Counter(tuple(a["pair_position"] for a in x) for x in zip(*groups,strict=True))
            assert set(c)==set(itertools.permutations(range(3))) and set(c.values())=={out["n"]//6}
            out["orders"]={str(k):v for k,v in c.items()}
        if hdr[0].get("twin61"):
            assert len(hdr)==2 and out["modes"]==["candidate","previous"]
            assert all(h["twin61"] and h["same_writer"] and h["crossover"]=="pair" and
                       h["crossover_slot"]==j and h["warmup"]==4 for j,h in enumerate(hdr))
            ids=(HERE/"request_ids.txt").read_text().splitlines()
            assert len(ids)==out["n"]==384
            changed=[]
            captures=[]
            for j,g in enumerate(groups):
                for i,x in enumerate(g):
                    assert x["index"]==i and x["input_hash"]==ids[i] and x["pair_position"]==(i+j)%2
                    t=x["worker"]["twin61"]
                    for q,v in t["changes"].items():
                        changed.extend([j,i,int(q),k,n] for k,n in enumerate(v) if n)
                    captures.extend([j,i,*c] for c in t["captures"])
            out.update(diagnostic_only=True,twin61=True,layer_blocks=2*384*192,fp8_blocks=2*384*135,
                       changes=changed,captures=captures,orders={"AB":192,"BA":192})
        elif hdr[0].get("extended44") and hdr[0].get("crossover")=="pair":
            if not hdr[0].get("budget_validation"):
                assert all(h["warmup"]==6 and h["first"]==0 and "previous" in h["dispatch"]
                           and not any(h.get(k) for k in ("same_writer","budget51","budget_validation",
                                                         "step_audit","retrieval57","twin61")) for h in hdr)
            assert all(h["crossover"]=="pair" and h["crossover_slot"]==i and h["extended44"] for i,h in enumerate(hdr))
            assert out["modes"]==["candidate","previous"]
            ids=(HERE/"extended44.txt").read_text().splitlines()
            assert len(ids)==out["n"]==832
            for j,g in enumerate(groups):
                for i,x in enumerate(g):
                    assert x["index"]==i and x["input_hash"]==ids[i] and x["pair_position"]==(i+j)%2
            out.update(orders={"AB":416,"BA":416},extended44=True)
        elif hdr[0].get("crossover"):
            assert hdr[0]["crossover"]=="triple"
            assert {h["crossover_slot"] for h in hdr}=={0,1,2} and len(hdr)==3
            assert set(out["modes"])=={"candidate","previous","matched"}
            c=Counter(tuple(a["pair_position"] for a in x) for x in zip(*groups,strict=True))
            assert set(c)==set(itertools.permutations(range(3)))
            assert set(c.values())=={out["n"]//6}
            out["orders"]={str(k):v for k,v in c.items()}
        out["same_tokens"]={m:sum(a["output_hash"]==b["output_hash"]for a,b in zip(groups[0],g))
                            for m,g in zip(out["modes"][1:],groups[1:])}
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires Python assertions enabled")
    p=argparse.ArgumentParser()
    p.add_argument("op",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("logs",type=Path,nargs="+")
    p.add_argument("--ir",type=Path)
    p.add_argument("--scan",action="store_true")
    a=p.parse_args()
    z=audit(a.op,a.logs,a.ir,a.scan)
    a.out.write_bytes((json.dumps(z,indent=2,allow_nan=False)+"\n").encode())
    print("Verified",z["n"],"requests per arm or combined scans")
    if a.scan:
        print(z["summary"]["all"])
