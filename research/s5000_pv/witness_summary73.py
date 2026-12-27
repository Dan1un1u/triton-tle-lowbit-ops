"""Link the occasional high-error question to same-input CPU and timing-free replays."""
import argparse
import json
import math
from pathlib import Path

from audit import read
from proof_chain import audit,sha
from layer_audit import records


def compare_scans(before,after):
    # These are comparisons of reductions, not proofs of equal hidden states.
    first={str(n):{"same_tokens":0,"different_tokens":0} for n in (8192,16384,24576,32768)}
    count=equal=when_norm_equal=when_norm_equal_and_tokens=0
    for x,y in zip(before,after,strict=True):
        assert (x["index"],x["domain"],x["input_hash"])==(y["index"],y["domain"],y["input_hash"])
        def blocks(r):
            z={(p["context"],p["layer"]):p for p in records([r])}
            assert len(z)==192
            return z
        initial,current=blocks(x),blocks(y)
        assert initial.keys()==current.keys()
        delta=next((k for k in sorted(initial) if initial[k]["norm"]!=current[k]["norm"]),None)
        tokens=x["output_hash"]==y["output_hash"]
        count+=1
        if delta is None:
            equal+=1
            when_norm_equal+=int(all(initial[k]["err"]==current[k]["err"] for k in initial))
            when_norm_equal_and_tokens+=int(tokens)
        else:
            first[str(delta[0])]["same_tokens" if tokens else "different_tokens"]+=1
    return dict(n=count,equal_norms=equal,equal_norms_and_errors=when_norm_equal,
                equal_norms_and_tokens=when_norm_equal_and_tokens,first_norm_difference=first)


def inspect(trace,cpu,op,ir,*,prior=None):
    evidence=audit(op,[trace],ir,True)
    h,rows=read(trace)
    assert h["layer_audit"] and h["warmup"]==2 and h.get("audit_witness")
    proof=json.loads(cpu.read_bytes())
    index,layer=h["audit_witness"]
    assert [proof["index"],proof["layer"]]==[index,layer]
    observed,=[r for r in rows if "witness73" in r["worker"]]
    assert observed["index"]==index
    assert observed["worker"]["witness73"]=={k:v for k,v in proof.items() if k!="metrics"}
    calls=sorted(records([observed]),key=lambda v:(v["context"],v["layer"]))
    group={str(r["context"]):r for r in calls if r["layer"]==layer and r["fp8"]}
    assert set(group)==set(proof["metrics"])==set(proof["observed"])=={"16384","24576","32768"}
    event=dict(proof=evidence,cpu_sha256=sha(cpu),index=index,layer=layer,
               diagnostic_only=True,short=h["witness_only"],observed=group)
    for key,r in group.items():
        row=proof["metrics"][key]
        assert set(row)=={"candidate vs frozen","candidate vs matched","matched vs frozen",
                          "candidate vs reference","matched vs reference"}
        for k,z in row.items():
            assert len(z["heads"])==32 and all(math.isfinite(x) and x>=0 for x in z["heads"])
            assert all(math.isfinite(z[t]) and z[t]>=0 for t in ("err2","norm2","l2"))
            assert min(z["heads"])-1.e-12<=z["l2"]<=max(z["heads"])+1.e-12
            assert z["norm2"]>0 and math.isclose(z["l2"],math.sqrt(z["err2"]/z["norm2"]))
            if k.endswith(" vs reference"):
                assert z["elements"]==33554432 and z["l2"]<.01
                assert z["variant"]==evidence["identity"]["variant" if k.startswith("candidate") else "guard"]
        current=row["candidate vs frozen"]
        assert current["norm2"]==row["matched vs frozen"]["norm2"]
        assert math.isclose(current["norm2"],r["norm"],rel_tol=1e-5)
        assert math.isclose(current["err2"],r["err"],rel_tol=1e-5,abs_tol=1e-9)
    if event["short"]:
        assert len(rows)==1
    if prior is not None:
        b,previous=read(prior)
        assert b["warmup"]==h["warmup"] and b["options"]==h["options"]
        assert b["dispatch"]["pv"]==h["dispatch"]["pv"]
        assert b["dispatch"]["ingress"]==h["dispatch"]["ingress"]
        if not event["short"]:
            assert b["gpu"]==h["gpu"] and b["indices"]==h["indices"] and len(previous)==len(rows)
            assert all(x["input_hash"]==y["input_hash"] for x,y in zip(previous,rows,strict=True))
            event["scan_comparison"]=compare_scans(previous,rows)
            event["paired_sequences"]=sum(x["output_hash"]==y["output_hash"] for x,y in zip(previous,rows,strict=True))
        old,=[x for x in previous if x["index"]==index]
        assert old["input_hash"]==observed["input_hash"]
        before=sorted(records([old]),key=lambda v:(v["context"],v["layer"]))
        event["older"]={str(x["context"]):x for x in before if x["layer"]==layer and x["fp8"]}
        event["prior_sha256"]=sha(prior)
        event["prior_board"]=b["gpu"]
        event["prior_position"]=b["indices"].index(index)
        event["same_tokens"]=old["output_hash"]==observed["output_hash"]
        assert len(before)==len(calls)==192
        different=[]
        for x,y in zip(before,calls,strict=True):
            assert (x["context"],x["layer"])==(y["context"],y["layer"])
            if x["norm"]!=y["norm"]:
                different.append([x["context"],x["layer"],x["norm"],y["norm"]])
        event["different_norms"]=len(different)
        event["first_different_norm"]=different[0] if different else None
    return event


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser()
    for key in ("trace","cpu","op","ir","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--prior",type=Path)
    a=p.parse_args()
    z=inspect(a.trace,a.cpu,a.op,a.ir,prior=a.prior)
    a.out.write_bytes((json.dumps(z,indent=2,allow_nan=False)+"\n").encode())
    print(z["proof"]["n"],"untimed prompts, global maximum",z["proof"]["summary"]["all"]["peak"]["l2"])
    print("observed",[(k,v["l2"]) for k,v in z["observed"].items()])
