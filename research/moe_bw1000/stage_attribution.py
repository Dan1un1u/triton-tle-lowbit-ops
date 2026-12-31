"""M264. Factor a locked MoE change into Prefill history and Decode graph.

Only the 16 development prompts are eligible, never an evaluation panel.
Within each process, each Prefill feeds both graphs. Between processes, a
change in graph allocation, timing or placement remains observational.
"""
import argparse
import json
from pathlib import Path
from statistics import fmean

from collect_report import clean_write
from crossover import analyze
import issue_receipt
from study_protocol import evidence, stamp
import tally

CANDIDATE = "p_duet+cross"
PHASES = ("prefill_s","decode_s","wall_s")
ORDER = (False,True,True,False)


def collect(job, reference, lock):
    """Check the driver-only overlay against actual loaded objects and responses."""
    registered=tally.read(lock)
    identity,old,prior=evidence(reference)
    assert identity==registered["identity"] and identity["candidate"]==CANDIDATE
    assert prior["source"]==registered["precheck"]["development"]
    assert prior["n"]==16 and prior["natural"] and old["issue_serving"]
    x=tally.screen(job/"requests.json")
    y=tally.read(job/"ffn-plan.json")
    assert not any(y.get(k) for k in ("panel","registration","issue_serving","value_audit","standalone"))
    assert y["dev_crossover"]==dict(proof=prior["source"],commit=identity["source"],
                                    original_driver=old["overlay"]["ffn_driver.py"])
    assert old["overlay"].keys()==y["overlay"].keys()
    changes=[k for k in y["overlay"] if y["overlay"][k]!=old["overlay"][k]]
    assert changes==["ffn_driver.py"]
    for k in ("arms","proof","decode_checked","ref","runner","gate_issue","down_issue","encoding"):
        assert y[k]==old[k],k
    for name,digest in y["overlay"].items():
        assert tally.sha(job/name)==digest
    assert x["n"]==16 and x["natural"] and x["graph_replays"]==127
    assert x["proof"]==identity["op"] and x["bus"]==prior["bus"]
    assert x["comparisons"][CANDIDATE]["identical_sequences"]==16
    assert set(x["development_projections"])=={"squad","lookup","hotpot"}
    for key in ("overrides","counts","decode_validation","product_links","shared_dw"):
        assert x["decode_capture"][key]==prior["decode_capture"][key]
    loads=issue_receipt.ledger(job)
    assert not loads["serving"] and loads["counts"]=={"s296":16,CANDIDATE:16}
    assert loads["components"]==issue_receipt.ledger(reference)["components"]
    before=tally.read(reference/"requests.json")["samples"]
    after=tally.read(job/"requests.json")["samples"]
    assert len(before)==len(after)==32
    for p,q in zip(before,after,strict=True):
        assert all(p[k]==q[k] for k in ("pair","arm","domain","input_hash","output_hash"))
    data=analyze(job)
    assert data["stage"]==loads["evidence"]==x["source"]
    assert data["study"]==x["commit"] and data["diagnostic"]
    return dict(crossover=data,control=stamp(registered),source=identity["source"],
                driver=y["overlay"]["ffn_driver.py"],bus=x["bus"],
                capture_order=x["decode_capture"]["capture_slots"],
                loaded=loads,dispatch=stamp(x["decode_capture"]["overrides"]))


def components(record):
    c=record["crossover"]
    tr=c["traces"]
    assert set(tr)=={"squad","hotpot","lookup"}
    out={}
    for name,t in tr.items():
        assert t["requests"]==c["stage"] and t["study"]==c["study"]
        assert t["edits"]=="rgt" and t["reverse"]==c["candidate_first"]
        a,b=t["arms"]["s296"],t["arms"][CANDIDATE]
        assert a["other_nodes"]==b["other_nodes"]
        reduced = {}
        for part in a["components"]:
            left, right = (v["components"][part] for v in (a,b))
            d=sum(k-j for k,j in zip(left["by_site_ms"],right["by_site_ms"],strict=True))
            assert abs(d-t["trace_saved_ms"][part])<1.e-6
            reduced[part]=d
        edited=sum(reduced.pop(k) for k in ("router","gate","tail"))
        unedited=sum(reduced.values())
        assert abs(edited-t["edited_sum_ms"])<1.e-6 and abs(unedited-t["untouched_sum_ms"])<1.e-6
        out[name]=dict(changed=edited,unchanged=unedited,**t["trace_saved_ms"])
    return {key:fmean(row[key] for row in out.values()) for key in next(iter(out.values()))}


def summarize(records, registered, expected_load):
    assert len(records)==len(ORDER)
    rows=[]
    seen=set()
    for item,reverse in zip(records, ORDER,strict=True):
        raw=item["crossover"]
        assert item["control"]==stamp(registered) and item["source"]==registered["identity"]["source"]
        assert item["bus"]==registered["precheck"]["bus"]
        assert raw["control"]["proof"]==registered["precheck"]["development"]
        assert raw["control"]["commit"]==item["source"]
        assert raw["candidate_first"]==reverse and raw["diagnostic"] and raw["matched"]==64
        assert item["capture_order"]==[int(reverse),int(not reverse)]
        assert item["dispatch"]==registered["identity"]["overrides"]
        loaded=item["loaded"]
        assert loaded["evidence"]==raw["stage"] and loaded["source"]==raw["study"]
        assert loaded["counts"]=={"s296":16,CANDIDATE:16} and not loaded["serving"]
        assert loaded["components"]==expected_load["components"]
        assert loaded["wave_budget"]==expected_load["wave_budget"]
        assert not loaded["standalone"] and not loaded["value_audit"]
        for h in (raw["observations"],raw["stage"]):
            assert len(h)==64 and h not in seen
            seen.add(h)
        row={}
        for k in PHASES:
            v=raw["phase_ms"][k]
            a,b,c,d=v["cells"]
            t=[a-c,b-d,a-b,c-d]
            stored=v["prefill_on_slot_ms"]+v["slot_after_prefill_ms"]
            blocks=v["balanced_means_ms"]
            assert len(blocks)==4 and all(len(w)==4 for w in blocks)
            for i,expected in enumerate(t):
                assert abs(stored[i]-expected)<1.e-6
                assert abs(fmean(w[i] for w in blocks)-expected)<1.e-6
            assert abs(v["prefill_effect"]-fmean(t[:2]))<1.e-6
            assert abs(v["slot_effect"]-fmean(t[2:]))<1.e-6
            assert abs(v["interaction"]-(a-b-c+d))<1.e-6
            assert abs(v["saved"]-(a-d))<1.e-6
            row[k]=[v["prefill_effect"],v["slot_effect"],v["interaction"],v["saved"]]
        row["trace"]=components(item)
        rows.append(row)
    assert len({r["crossover"]["study"] for r in records})==1
    assert len({r["driver"] for r in records})==1
    return dict(diagnostic=True,processes=rows,average_ms={key:list(map(fmean,zip(*(r[key] for r in rows))))
                                     for key in PHASES})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("job","development","registration","destination"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    record=collect(a.job,a.development,a.registration)
    print("separate traces",components(record))
    clean_write(a.destination,record)
