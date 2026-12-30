"""Join the M203 collision certificate to the M191 deployable graphs.

Run beside the original samples without exporting zero masks, channel
permutations, routing assignments, generated responses or prompt digests.
"""
from pathlib import Path
import argparse
import json
from census_review import measure
from witness_check import read,identify,digest,verify
from zero_traffic import SPECS,MIB


def check_aggregate(v,zeros):
    # Each score() emits min(pair_i,row_i) for one layer or expert.
    # The sum of these minima can be strictly smaller than either sum.
    # Each max(pair_i,row_i) is bounded by all zeros in the same unit.
    assert len(v)==7 and min(v)>=0
    a,b,joint,marg,pairs,rows,upper=v
    assert max(a,b,joint,pairs+rows-zeros)<=upper<=min(pairs,rows)
    assert pairs<=marg<=zeros and rows<=zeros


def compare(held,previous):
    plan,g,pairs,r=identify(held,True)
    old,h,exam,t=identify(previous,True)
    assert pairs==exam and g["overrides"]==h["overrides"]
    assert plan["proof"]["libraries"]==old["proof"]["libraries"]
    assert plan["proof"]["binaries"]==old["proof"]["binaries"]
    assert plan["common_zeros"] and plan["value_audit"] and plan["code_census"]
    assert not old.get("common_zeros")
    observed=read(held/"ffn-value-rows.json")
    assert observed==r["value_pairs"]
    proof=verify(observed)
    assert proof==r["value_summary"]==read(held/"ffn-value-summary.json")
    assert proof["observer"]==digest(held/"ffn_witness_kernel.so")
    assert proof["comparisons"]==16*127*48
    summary=measure(observed)
    assert summary==measure(t["value_pairs"])
    assert summary["peak_zero"]==0
    assert all("overlap" not in q["census"] for q in observed[:-1])
    report=observed[-1]["census"]["overlap"]
    assert report["width"]==[4,16,64]
    assert report["fields"]==["native","frequency","joint","marginal","pairs","rows","upper"]
    assert 48*8<=report["examined"]<=48*128
    traffic={}
    for i,width in enumerate(report["width"]):
        m=summary["widths"].index(width)
        for col,name in enumerate(report["fields"]):
            tbytes=0
            for proj,(k,x,fanout) in SPECS.items():
                raw=summary["results"][proj]
                assert raw["values"]==8*127*48*k*x
                v=report["counts"][proj][i]
                assert all(0<=count<=raw["values"] and count%width==0 for count in v)
                assert v[0]==raw["observed"]["counts"][m]
                assert v[1]==raw["sorted"]["counts"][m]
                assert v[3]==raw["optimistic_fixed_bound"]["counts"][m]
                check_aggregate(v,raw["observed"]["counts"][summary["widths"].index(1)])
                tbytes+=v[col]*fanout
            traffic.setdefault(str(width),{})[name]=tbytes/(8*MIB)
    return dict(verified=True,diagnostic=True,source=plan["study"]["source"],
                prior=old["study"]["source"],queries=8,steps=127,layers=48,
                witness=proof,source_sha=digest(held/"ffn-value-rows.json"),
                prior_sha=digest(previous/"ffn-value-rows.json"),near=summary["near_half_step"],
                down_predicted=True,counts=report,skippable_mib=traffic,total_mib=48*127*36)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks required")
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["run","original","output"]:p.add_argument(arg,type=Path)
    a=p.parse_args()
    results=compare(a.run,a.original)
    with a.output.open("x") as f:json.dump(results,f,allow_nan=False)
    print(results["skippable_mib"])
