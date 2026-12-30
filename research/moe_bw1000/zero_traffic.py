"""M202. Translate activation-zero coverage to Decode weight payload, not latency."""
import argparse
import hashlib
import json
from pathlib import Path

# Each Gate activation coordinate multiplies 1536 INT8 columns for 8 experts.
# A Down coordinate is already indexed by selected expert.
SPECS={"gate":(2048,1,1536*8),"down":(768,8,2048)}
MIB=1<<20


def traffic(census):
    assert census["diagnostic"] and census["verified"]
    assert census["protocol"]=="first eight fit, last eight screen"
    assert (census["layers"],census["steps"])==(48,127)
    assert census["counts"]=="values covered" and census["peak_zero"]==0
    prompts=8
    n=prompts*48*127
    widths=census["widths"]
    assert widths==[1,4,8,16,32,64]
    result={"observed":{}, "sorted":{}, "optimistic_fixed_bound":{}}
    all_weight=0
    for kind,(k,experts,fanout) in SPECS.items():
        block=census["results"][kind]
        count=n*k*experts
        assert block["values"]==count
        ambiguous=census["near_half_step"] if kind=="down" else 0
        assert 0<=ambiguous<=count
        all_weight+=count*fanout
        bound=block["optimistic_fixed_bound"]["counts"]
        for layout,table in result.items():
            covered=block[layout]["counts"]
            assert len(covered)==len(widths) and covered[0]==bound[0]
            assert covered==sorted(covered,reverse=True)
            for w,total,limit in zip(widths,covered,bound,strict=True):
                assert 0<=total<=limit<=count and total%w==0
                # A changed threshold decision can affect at most one group
                # under any fixed permutation. Also valid for a maximum over
                # all permutations. This is a sensitivity analysis, not proof
                # that the predicted zeros are the exact codes.
                def mib(num):return num*fanout/prompts/MIB
                fields=table.setdefault(str(w),{})
                fields[kind]=dict(covered=total,percent=100*total/count,
                                  elidable_mib=mib(total),
                                  if_all_near_flip_max_mib=mib(min(count,total+w*ambiguous)))
    total_mib=all_weight/prompts/MIB
    assert total_mib==48*127*(24+12)
    for table in result.values():
        for fields in table.values():
            skip=sum(fields[name]["elidable_mib"] for name in SPECS)
            cap=sum(fields[name]["if_all_near_flip_max_mib"] for name in SPECS)
            fields.update(ideal_skipped_mib=skip,percent=100*skip/total_mib,near_sensitivity_max_mib=cap)
    return dict(verified=True,diagnostic=True,prompts=prompts,layer_steps_per_request=n//prompts,
                down_prediction=True,observer=census["observer"],near=census["near_half_step"],
                logical_mib_per_request=total_mib,layouts=result)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks required")
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("census",type=Path)
    a.add_argument("dest",type=Path)
    opts=a.parse_args()
    b=opts.census.read_bytes()
    result=traffic(json.loads(b))
    result["source"]=hashlib.sha256(b).hexdigest()
    with opts.dest.open("x") as f:json.dump(result,f,indent=1,allow_nan=False)
