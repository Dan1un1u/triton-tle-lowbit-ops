"""S296. Recheck one direct O projection change against a matching three-fusion graph.

The two job directories point to the same prerequisite proofs. Comparisons
contain only the original panel, never the independent qualification set.
"""
import argparse
from pathlib import Path
from next_stage import extract, comparison, sha
from panel_report import publish, identity, read, bridge_receipt
from o_contract import matched, DIRECT
from unseen import PRIMARY

ARMS=("bf16","v1119","candidate","bridge_natural")


def verify(arms):
    assert set(arms)==set(ARMS)
    assert all(len(q["rows"])==384 and q["config"]["case_set"]==PRIMARY for q in arms.values())
    bf,v,c,t=(arms[k]["config"] for k in ARMS)
    assert bf["arm"]=="bf16" and v["variant"]==1119 and not v.get("dataflow")
    assert v["binary"]==c["binary"]==t["binary"] and v["stage"]==c["stage"]==t["stage"]
    for key in ("dataflow","stage","binary","refinement","expert_next","mixer",
                "decode_mv","decode_pages","decode_route","norm_router","hidden_qkv",
                "wave_tail","checks","quant","n_warmup","case_set","sampling"):
        assert c[key]==t[key],key
    assert "mix_norm" not in c and "mix_norm" not in t
    matched(c["producer"],t["producer"])
    assert t["producer"]["out_rows"]["direct_mode"]==DIRECT


def export(root,ctrl,out):
    stock=ctrl/"bridge-natural"
    new=root/"bridge-natural"
    expected=identity(root/"fixed")
    paths=(root/"bf16",root/"v1119",stock,new)
    arms={}
    for arm,path in zip(ARMS,paths,strict=True):
        assert identity(path)==expected
        q=arms[arm]=extract(path/"requests.json")
        if arm=="bf16":
            continue
        assert sha(path/"proof.json")==sha(root/"op/op.json")
        if arm=="v1119":
            continue
        side=path.parent
        assert identity(side/"bridge-fixed")==expected
        scan=side/"bridge-shadow"
        proof={}
        assert bridge_receipt(side,path,scan,expected,proof,q["config"])=={"hidden","router","tail"}
        assert sha(proof["mvproof"])==sha(path/"mv-checked.json")
        assert sha(proof["pageproof"])==sha(path/"page-checked.json")
        row=read(side/"bridge-fixed/requests.json")["samples"][0]["audit"]
        for key in ("producer","norm_router","wave_tail","hidden_qkv","decode_pages","decode_mv"):
            assert row[key]==q["config"][key],key
    verify(arms)
    publish(out,new,dict(**arms,summary=comparison(arms)),order=list(arms),o_pair=True,
            sequence=["bridge_natural","candidate","v1119","bf16"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","control","output"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    export(a.root,a.control,a.output)
