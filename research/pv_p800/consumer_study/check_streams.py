"""Recheck a new 4-arm run without replacing the repository's evidence."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

from region_bank import read
from common_engine import KEY,pack
from float_control import read_run,doc,check_boundary,CURRENT,PLANS,C
from engine_stats import summary,document


def control_stream(folder):
    case,result=read_run(folder)
    f=result["formal"]
    check_boundary(result,result)
    assert CURRENT==case["case"] and (case["commit"],case["options"])==PLANS[CURRENT]
    assert case["board"]==f["board"] and f["k640"]==KEY
    assert f["prefix_io"]==[0,96,192] and f["pv_dispatch"]["policy"]==29
    assert f["pv_dispatch"]["per_layer"]==pack(read(C/"region_inputs.json")["active"])
    return case,result


def check_files(trial,path,expected):
    driver=path.stem
    assert driver.startswith("length_") and driver.isidentifier()
    path=path.resolve()
    assert path.parent==(trial/"run/results").resolve()
    row=read(path)
    assert expected["board"]==row["build"]["board"]
    files=row["build"]["files"]
    assert set(files)=={"common_engine.py","consumer_plans.json","length_driver.py",
                        "model_timeline.py","p800_chunk_profile_worker.py"}
    for name,sig in files.items():
        body=(trial/"run"/driver/name).read_bytes()
        assert sha256(body).hexdigest()==sig,name
        if name=="common_engine.py":
            assert body==(C/name).read_bytes()
    return row


def compute(base,fixed,natural,off=None,extra=None):
    case,trial=control_stream(base)
    f=trial["formal"]
    pair=check_files(base,fixed,f)
    queryset=check_files(base,natural,f)
    assert pair["prompt"]==queryset["prompt"]
    groups=dict(fixed=summary(pair,False,f),natural=summary(queryset,True,f))
    table=document(groups)
    if extra:
        import paired_panel
        final=check_files(base,extra,f)
        groups["paired"]=paired_panel.combine(queryset,final,f)
        table+="\n"+paired_panel.table(groups["paired"])
    if off:
        other,full=read_run(off)
        # Board identity is tied to this replication only, not to archive UUIDs.
        table+="\n"+doc([case,other],full,trial)
    return dict(board=f["board"],binary=f["k640"],groups=groups),table


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--base",required=True,type=Path)
    parser.add_argument("--fixed",required=True,type=Path)
    parser.add_argument("--natural",required=True,type=Path)
    parser.add_argument("--off",type=Path)
    parser.add_argument("--extra",type=Path)
    parser.add_argument("--out",type=Path,required=True,help="new directory outside the checkout")
    a=parser.parse_args()
    assert __debug__ and not a.out.exists() and not a.out.is_symlink()
    assert C.parents[2] not in a.out.resolve().parents and a.out.resolve()!=C.parents[2]
    packet,body=compute(a.base,a.fixed,a.natural,a.off,a.extra)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"comparison.json").write_text(json.dumps(packet,allow_nan=False,indent=2),encoding="utf-8")
    # Repo-relative links in the archived report do not apply outside git.
    body="\n".join(line for line in body.splitlines() if not line.startswith("["))
    (a.out/"comparison.md").write_bytes((body.rstrip()+"\n").encode())
    print(a.out/"comparison.md")
