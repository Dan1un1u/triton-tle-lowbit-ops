"""Admit only public FP16 candidates exact on all four captures. No model mutation."""
import argparse
from pathlib import Path
import json
import summary
from ffn_half_proof import certificate


def main(job,baseline):
    raw=job/"ffn-lab.json"
    base=json.loads((baseline/"ffn-lab.json").read_bytes())
    data=json.loads(raw.read_bytes())
    plan=json.loads((job/"ffn-plan.json").read_bytes())
    assert plan["task"]=="lab" and plan["study"]["verified"] and data["study"]==plan["study"]["source"]
    assert data["ref"]==plan["ref"]["source"]==base["ref"]
    assert all(data[k]==base[k] for k in ("index","bus"))
    assert len(data["tests"])==4 and len({r["site"] for r in data["tests"]})==4
    assert [r["site"] for r in data["tests"]]==[r["site"] for r in base["tests"]]
    result=summary.extract(raw)
    result["public_wave"]=[]
    blocks=[]
    for row in data["tests"]:
        assert row["timed_output_exact"]
        v=row["vendor"]["public_step"]
        d=v["domain"]
        assert d["math"]==certificate() and d["mismatch"]==0 and d["measured"]["positive"]==31743
        assert v["bytes"]==288*1024**2 and v["code"]["source"]==plan["overlay"]["ffn_public_wave.hip"]
        assert result.setdefault("build",v["code"])==v["code"]
        samples=summary.timing(v["timing"])
        assert {"vendor","triton","add_pair","add_wide"}<=samples.keys()
        if "affine" in v:
            sweep=v["affine"]
            assert sweep["codes"]==31743*255+1 and sweep["gates"]==63488
            assert result.setdefault("affine",sweep)==sweep
            for name,tag in (("affine_four","plain_errors"),("affine_mix_four","mix_errors"),
                             ("direct_four","unsafe"),("direct_mix_four","unsafe"),("direct_mix_four","mix_errors")):
                assert sweep[tag]>=0 and name in v["scores"]
                if name in samples:assert sweep[tag]==0
        for k in samples:
            if k=="vendor" or k.startswith("add_"):continue
            r=v["scores"][k]
            assert r["elements"]==r["rows"]==0 and r["l2"]<.01
        blocks.append(samples)
        result["public_wave"].append({k:y for k,y in v.items() if k not in ("timing","code")})
    result["diagnostic_only"]=sorted(k for k in blocks[0] if k.startswith("add_"))
    if "limits" in result["public_wave"][0]:
        first=result["public_wave"][0]["limits"]
        assert all(v["limits"]==first for v in result["public_wave"])
        assert len(first) in (16,25,29)
        assert {k for k,v in first.items() if v["mode"]<=12}<=blocks[0].keys()
        if len(first)>=25:
            modes={4,10,11,12,13,14,15,16,17}
            if len(first)==29:
                assert "affine" in result
                modes.update((18,19,20,21))
            assert {v["mode"] for v in first.values()}==modes
            assert all(a["dynamic"]==16384 for k,a in first.items() if k.endswith("_four"))
        for k,a in first.items():
            assert a["waves"]==4*a["blocks"] and 0<a["waves"]<=40
            assert a["blocks"]*a["dynamic"]<=65536
            assert (a["mode"] in (10,12))==k.startswith("add_")
    common=[k for k in blocks[0] if all(k in t for t in blocks)]
    result["public_time"]=summary.summarize([{k:b[k] for k in common} for b in blocks])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("job","reference","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    r=main(args.job,args.reference)
    with args.out.open("x") as f: json.dump(r,f,allow_nan=False)
