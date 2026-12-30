"""Tie the M191 observer run to the untouched timing process, with no prompt export."""
import collections
import hashlib
import json
from pathlib import Path
import sys

from ffn_witness import verify,LENGTHS,ROUTE_ARMS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def identify(job,observer):
    p=read(job/"ffn-plan.json")
    r=read(job/"requests.json")
    assert p["study"]["verified"] and not p["study"]["extra_files"]
    assert p["task"]=="natural" and p["audit_dev"] and not p.get("panel")
    assert p["packed_decode"]==164 and p["decode_pair"]=="rgt"
    assert p["arms"]==r["arms"] and not p["standalone"]
    first,second=p["arms"]
    assert first=="s296" and second in ROUTE_ARMS
    if second in ROUTE_ARMS[1:]:
        from issue_receipt import verify_loaded
        assert bool(p.get("issue_serving"))==bool(not observer)
        assert not (p.get("device_crossover") or p.get("event_audit"))
        verify_loaded(job,p)
    assert r["complete"] and r["natural"] and len(r["samples"])==32
    assert bool(p.get("value_audit"))==bool(r.get("timing_ineligible"))==observer
    assert read(job/"ffn-receipt.json")==dict(complete=True,sha256=digest(job/"requests.json"))
    assert all(digest(job/k)==h for k,h in p["overlay"].items())
    libs=p["proof"]["libraries"]
    assert len(libs)==5 and all(digest(job/(k+".so"))==v for k,v in libs.items())
    g=r["ffn_graphs"]
    assert g["capture_slots"]==[0,1] and g["counts"]==dict.fromkeys("rgt",48) and g["product_links"]==48
    assert g["overrides"]["gate"]["kernel_mode"]==13 and g["overrides"]["tail"]["mode"]==164
    assert g["overrides"]["gate"]["library"]==libs["ffn_product"]
    assert g["overrides"]["tail"]["library"]==libs["ffn_tail"]
    assert g["packing"]["mode"]==60 and g["packing"]["layers"]==48
    matched={}
    for n,row in enumerate(r["samples"]):
        i=n//2
        slot=n%2 ^ i%2
        a=row["audit"]
        assert row["pair"]==i and row["arm"]==p["arms"][slot]
        assert a["ffn_graph"]==dict(mode="rgt",slot=slot,proof=g["id"])
        assert a["graph_replays"]==127 and a["pv"]["calls"]==192
        if slot:
            f=row["ffn"]
            assert f["binaries"]==p["proof"]["binaries"][row["arm"]]
            assert f["selection"]==dict(variant=8,calls=192,checked=0,sha256=libs["ffn_top8"])
        item=(row["domain"],row["input_hash"],row["output_hash"])
        assert matched.setdefault(i,item)==item
    return p,g,matched,r


def check(observed,timed):
    assert (observed/"device.txt").read_bytes()==(timed/"device.txt").read_bytes()
    p,g,x,r=identify(observed,True)
    t,h,y,_=identify(timed,False)
    assert p["arms"]==t["arms"]
    if p["arms"][1] in ROUTE_ARMS[1:]:
        from issue_receipt import verify_loaded
        assert p["study"]==t["study"] and p["overlay"]==t["overlay"]
        assert p["proof"]==t["proof"] and p["decode_checked"]==t["decode_checked"]
        # Timestamps of compilation need not match. Compare the signed
        # schedules, the device images and the actual loaded control ABI.
        assert verify_loaded(observed,p)==verify_loaded(timed,t)
    assert p["study"]["source"]==t["study"]["source"] or t["study"]["source"].startswith("ea4b216dd7e2")
    assert x==y and len(x)==16 and p["ref"]==t["ref"]
    assert p["proof"]["libraries"]==t["proof"]["libraries"]
    assert p["proof"]["binaries"]==t["proof"]["binaries"]
    assert g["overrides"]==h["overrides"] and g["shared_dw"]==h["shared_dw"]
    assert set(p["overlay"])>=set(t["overlay"])
    changed=sorted(k for k,v in p["overlay"].items() if t["overlay"].get(k)!=v)
    assert set(changed)<={"ffn_"+k+".py" for k in ("compiler_ab","driver","factorial","hcu_banks",
                         "hcu_map","hcu_carry","census","lab","rpc","switch","witness")}|{"ffn_witness_kernel.hip"}
    rows=read(observed/"ffn-value-rows.json")
    assert rows==r["value_pairs"]
    assert all(x[item["pair"]][0]==item["domain"] and not item["first_mismatch"] for item in rows)
    v=verify(rows)
    assert v==read(observed/"ffn-value-summary.json")==r["value_summary"]
    assert v["observer"]==digest(observed/"ffn_witness_kernel.so")
    return dict(**v,timing_ineligible=True,development_only=True,
                observer_commit=p["study"]["source"],timed_commit=t["study"]["source"],
                changed_overlay=changed,identical_projection_binaries=True,
                identical_overrides=True,libraries=t["proof"]["libraries"],
                words_per_record=LENGTHS,unequal_words=dict.fromkeys(LENGTHS,0),
                compared_bytes_per_arm=v["comparisons"]*v["bytes_per_record"],
                domains=collections.Counter(x[0] for x in x.values()),
                observed_receipt=digest(observed/"requests.json"),timed_receipt=digest(timed/"requests.json"),
                raw_records=digest(observed/"ffn-value-rows.json"))


if __name__=="__main__":
    witness,timing,destination=map(Path,sys.argv[1:])
    destination.write_text(json.dumps(check(witness,timing),indent=2)+"\n")
