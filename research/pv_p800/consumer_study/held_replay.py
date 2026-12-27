"""Re-evaluate stored Q/K/V on K640, including actual guards, without timing.

The three stress traces predate policy 29. Reproduce policy 21 on the
current binary FIRST and require agreement with the saved output, then
measure three selected numerical results relative to zero windows.
Do not compare a policy-29 output to the policy-21 fixture as an error.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os

from time_bank import BINARY,STEM,check_words
from row_compensation import CHECK

PREVIOUS="d7022af7b6166cb1ec7d3f99f42dd3ef1e5423756f3beead6dcc2bfd1b925d68"
ARMS=("current","history","union")


def merge(v):
    assert len(v)==96
    for j,w in enumerate(v):
        check_words(j+96,[[0]*4,w] if any(w) else [w])
    return [[x|(y<<12) for x,y in zip(a,b)] for a,b in zip(v[:48],v[48:])]


def run(args):
    import torch
    import confirm_layer as checker
    checker.setup()
    full=checker.full
    cfg=checker.cfg
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    kernel=checker.SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12]
    assert sha256(kernel.blob).hexdigest()==BINARY
    assert cfg.POLICY==29 and cfg.P_TARGET==127. and not cfg.COUNT
    frozen=cfg.budget_matrix
    original=frozen(21)
    tables=json.loads(args.plans.read_bytes())
    assert set(tables)=={*ARMS,"off"} and not any(map(any,tables["off"]))
    schedules={name:merge(tables[name]) for name in ARMS}
    assert schedules["current"]==[list(v) for v in frozen(29)]
    # No timing, just the double audit in measure_layer. The '127' arm
    # retains the fixture's policy. All study arms use explicit table copies.
    def skip(calls):
        assert set(calls)=={*ARMS,"zero","127"}
        return None
    checker.measure=skip
    cfg.budget_matrix=lambda k: original if k==29 else frozen(k)
    full._budgets.cache_clear()
    ref=json.loads((args.root/"results/freshmix.json").read_bytes())
    assert ref["completed"]
    docs={v["name"]:v for v in ref["synthetic_diagnostics"]}
    assert set(docs)==set(CHECK)
    args.out.mkdir()
    with torch.cuda.stream(torch.cuda.Stream()):
        for domain in args.domains:
            desc=docs[domain]
            assert desc["graph_replays"]==127
            assert desc["history"]=={"24576":PREVIOUS,"32768":PREVIOUS}
            assert set(desc["dispatch"])==set(desc["history"])
            for s in desc["dispatch"].values():
                assert s["policy"]==21 and s["per_layer"]==[list(v) for v in original]
            folder=args.root/("calibrate-"+domain)
            for i in args.ids:
                assert i in desc["layers"]
                if args.skip_pilot and domain=="bilingual" and i in (151,183):
                    continue
                ctl={name:rows[i%48] for name,rows in schedules.items()}
                rows=checker.measure_layer(i,folder,{name:kernel for name in ("127",*ARMS)},
                        windows=ctl,safe_capture=True,check_production=True)
                assert rows["timing"] is None and rows["arms"]["127"]["vs_capture"]==0
                item=dict(index=i,domain=domain,board=board,prior=PREVIOUS,binary=BINARY,
                          plans=sha256(args.plans.read_bytes()).hexdigest(),controls=ctl,record=rows)
                with (args.out/f"{domain}-{i}.json").open("x") as h:
                    json.dump(item,h,allow_nan=False,separators=(",",":"))
                print("HELD_OUT",domain,i,flush=True)
    print("HELD_COMPLETE",len(list(args.out.glob("*.json"))),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("/states"))
    p.add_argument("--plans",type=Path,default=Path("common_plans.json"))
    p.add_argument("--domains",nargs="+",choices=CHECK,default=list(CHECK))
    p.add_argument("--ids",nargs="+",type=int,default=list(range(96,192)))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--skip-pilot",action="store_true")
    a=p.parse_args()
    assert __debug__ and len(a.ids)==len(set(a.ids)) and all(96<=i<192 for i in a.ids)
    assert len(a.domains)==len(set(a.domains)) and not a.out.exists() and not a.out.is_symlink()
    run(a)
