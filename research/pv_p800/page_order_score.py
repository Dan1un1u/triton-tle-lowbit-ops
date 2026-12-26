"""Summarize the physical-page-only intervention. No inference throughput here."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from evidence import read
from stage_results import write

PLACEMENTS=("within","groups","shift","random","repeat")


def compute(d):
    n=d["queries"]
    assert n in (2,8,128) and d["untimed"] and len(d["board"])==12
    assert [x["layer"] for x in d["rows"]]==[0,47]
    assert d["flags"]["DECODE_FP16_BRIDGE_VARIANT"]=="group8_stats_shared"
    assert d["flags"]["DECODE_PV_HANDOFF"]=="combined"
    for name in ("NATIVE_DECODE_QK","DECODE_QK_BATCH4","DECODE_PAIR_VECTOR","INT8_SDNN",
                 "DECODE_MERGE_O_QUANT","DECODE_FP16_SCORE_BRIDGE"):
        assert d["flags"][name]=="1"
    by_layer={}
    for row in d["rows"]:
        assert len(row["pages"])==2 and all(len(x)==64 for x in row["pages"]+[row["source"]])
        measurements=row["observations"]
        assert tuple(measurements)==PLACEMENTS
        counts={}
        for name,obs in measurements.items():
            assert len(obs)==n and [q["length"] for q in obs]==list(range(32769-n,32769))
            assert all(o["qk_same"] and o["coeff_same"] for o in obs)
            keys=["weights","bf16","code","scale","freeze_bf16","freeze_code","freeze_scale",
                  "replace_bf16","replace_code","replace_scale"]
            if name in ("within","groups","repeat"):
                keys+=["parts","freeze_parts"]
            for z in obs:
                for key in keys:
                    limit=(32*260 if key=="weights" else 32*33*128 if key.endswith("parts")
                           else 1 if key.endswith("scale") else 4096)
                    assert 0<=z[key+"_neq"]<=limit
                    assert (z[key+"_neq"]==0)==(z[key+"_max"]==0.)
                    if name=="repeat":
                        assert z[key+"_neq"]==0
                if z["weights_neq"]==0:
                    assert not any(z[key+"_neq"] for key in keys if key.startswith("replace_"))
                for prefix in ("","freeze_","replace_"):
                    if z[prefix+"bf16_neq"]==0:
                        assert z[prefix+"code_neq"]==z[prefix+"scale_neq"]==0
                if name in ("groups","repeat"):
                    assert z["freeze_parts_neq"]==0
            counts[name]=dict(n=n,
                affected={key:sum(z[key+"_neq"]>0 for z in obs) for key in keys},
                max_delta={key:max(z[key+"_max"] for z in obs) for key in keys},
                elements={key:sum(z[key+"_neq"] for z in obs) for key in keys},
                max_relative_l2=max(z["bf16_l2"] for z in obs),
                any_o_activation=sum(bool(z["code_neq"] or z["scale_neq"]) for z in obs),
                fixed_o_activation=sum(bool(z["freeze_code_neq"] or z["freeze_scale_neq"]) for z in obs))
        by_layer[str(row["layer"])]=counts
    return by_layer


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    data=read(a.raw)
    result=compute(data)
    write(a.dest,dict(source=sha256(a.raw.read_bytes()).hexdigest(),trial=data,summary=result))
    for layer,values in result.items():
        print(layer,"names, weights, BF16, O, O with fixed weights, largest relative L2")
        for name,x in values.items():
            print(name,x["affected"]["weights"],x["affected"]["bf16"],
                  x["any_o_activation"],x["fixed_o_activation"],x["max_relative_l2"])
