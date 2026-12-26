"""Check and summarize V-sharing constraints under a fixed integer panel count."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import math

COUNTS=[2,4,8,12,16,24]
GROUPS=[1,2,4,8,16]


def verify(record):
    assert record["k"]==COUNTS and record["g"]==GROUPS
    assert list(map(int,record["rows"]))==list(range(96,192))
    groups=record["groups"]
    required={"prefix"}|{f"{f}-{g}" for f in ("mass","contiguous","diagonal","peak") for g in GROUPS}
    for sample in record["rows"].values():
        assert 0<sample["mass"]<=sample["rows"]+1e-6 and sample["energy"]>0.
        estimates=sample["estimates"]
        assert 0<sample["rows"]<=4096*groups and set(estimates)==required
        for item in estimates.values():
            for field,values in item.items():
                assert len(values)==len(COUNTS) and all(math.isfinite(v) and v>=0. for v in values)
                assert math.isclose(values[-1],estimates["prefix"][field][-1],abs_tol=1e-8)
            assert max(item["erased"])<=sample["mass"]+1e-7
            assert max(item["transitions"])<=groups*4*23
        for j,k in enumerate(COUNTS):
            running=0.
            for g in GROUPS:
                def erased(name):
                    return estimates[f"{name}-{g}"]["erased"][j]
                assert running<=erased("mass")+1e-9
                assert all(erased("mass")<=erased(v)+1e-9 for v in ("peak","contiguous","diagonal"))
                assert erased("contiguous")<=estimates["prefix"]["erased"][j]+1e-9
                running=erased("mass")
            if k<24:
                assert estimates["prefix"]["transitions"][j]==4*groups


def summarize(path):
    data=json.loads(path.read_bytes())
    verify(data)
    raw=list(data["rows"].values())
    rows=sum(r["rows"]for r in raw)
    energy=sum(r["energy"]for r in raw)
    mass=sum(r["mass"] for r in raw)
    pairs=96*data["groups"]*4
    result={}
    for scheme in raw[0]["estimates"]:
        records=[r["estimates"][scheme]for r in raw]
        def agg(k):
            return [sum(a[k][i] for a in records) for i in range(len(COUNTS))]
        result[scheme]=dict(pooled_l2=[math.sqrt(t/energy) for t in agg("loss")],
            at_least_1pct=[sum(t["loss"][i]>=s["energy"]*.0001 for t,s in zip(records,raw))
                           for i in range(len(COUNTS))],
            erased_fraction=[t/mass for t in agg("erased")],
            transitions_per_bank=[t/pairs for t in agg("transitions")])
    return dict(source=sha256(path.read_bytes()).hexdigest(),rows=rows,pairs=pairs,
                energy=energy,selected_mass=mass,choices=result)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    data=dict(cpu_only=True,observes_weights_before_selection=True,counts=COUNTS,sharing=GROUPS,inputs={})
    for tag in ("base","repeat","tables"):
        report=summarize(args.root/("shared-"+tag+".json"))
        data["inputs"][tag]=report
        print(tag,report["pairs"],report["rows"])
        for name in ("prefix","mass-1","mass-16","contiguous-16","diagonal-1","diagonal-16"):
            u=report["choices"][name]
            print(name,*[round(100*u[k][2],5) for k in ("erased_fraction","pooled_l2")],
                  u["at_least_1pct"][2],round(u["transitions_per_bank"][2],3))
    args.out.write_bytes((json.dumps(data,allow_nan=False,indent=2)+"\n").encode())
