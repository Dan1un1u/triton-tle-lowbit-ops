"""Reduce CPU-only page permutation and exposure certificates."""
from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path

DOMAINS=("base","repeat","tables")


def inspect(root,domain):
    hashes={}
    def data(label):
        f=root/f"{label}{domain}.json"
        hashes[label.rstrip("-") or "control"]=hashlib.sha256(f.read_bytes()).hexdigest()
        rec=json.loads(f.read_bytes())
        assert rec["banks"]==12 and list(map(int,rec["rows"]))==list(range(96,192))
        return rec
    ctrl=data("")
    probe=data("page-")
    bound=data("floor-")
    methods=probe["modes"]
    assert ctrl["counts"]==probe["counts"]==[4,8,16,24]
    assert bound["panels"]==24
    assert methods==["original","k_norm_page","q0_page","q0_token","bank_page","bank_token"]
    ref=ctrl["rows"]
    a=probe["rows"]
    b=bound["rows"]
    for i,v in ref.items():
        assert a[i]["rows"]==b[i]["rows"]==v["rows"]
        assert a[i]["energy"]==v["energy"]>0.
        assert set(a[i]["error"])==set(methods)
        assert 0.<b[i]["total_mass"]<=b[i]["rows"]+1.e-5
        for x,y in zip(a[i]["error"]["original"],v["error"]["normal"]):
            assert math.isclose(x,y,abs_tol=1.e-18,rel_tol=1.e-7)
        last=0.
        for w in ("1","128","640"):
            u=b[i]["widths"][w]
            assert last<=u["erased"]<=u["oracle_erased"]+1.e-8
            assert u["oracle_erased"]<=b[i]["total_mass"]+1.e-8
            assert 0<=u["positive_erased"]<=b[i]["positive"]
            last=u["erased"]
    def summarize(keys):
        def take(field):
            return sum(b[k][field] for k in keys)
        rows=take("rows")
        mass=take("total_mass")
        positive=take("positive")
        energy=sum(a[k]["energy"] for k in keys)
        exposure={}
        for w in ("1","128","640"):
            def count(metric):
                return sum(b[k]["widths"][w][metric]for k in keys)
            exposure[w]=dict(min_mass_fraction=count("erased")/mass,
                             min_fraction_of_all_weights=count("erased")/rows,
                             erased_with_bank_sort=count("oracle_erased")/mass,
                             min_nonzero_fraction_lost=count("positive_erased")/positive,
                             min_rows_over_1pct_mass=count("high_loss"),
                             min_fully_missing_rows=count("entirely_missing"))
        errors={}
        for name in methods:
            rel=[]
            bad=[]
            for j in range(4):
                rel.append(math.sqrt(sum(a[k]["error"][name][j]for k in keys)/energy))
                bad.append(sum(a[k]["error"][name][j]>=.0001*a[k]["energy"] for k in keys))
            errors[name]=dict(pooled=rel,reaching_one_percent=bad)
        return dict(rows=rows,energy=energy,selected_mass=mass,positive_values=positive,erasure=exposure,errors=errors)
    return dict(sha=hashes,all=summarize(list(a)),chunks={
        str(n):summarize([k for k in a if (int(k)//48+1)*8192==n])
        for n in (24576,32768)})


def main():
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    report=dict(cpu_screen_only=True,region=[640,16000],banks_per_kv_group=12,
                counts=[4,8,16,24],results={})
    ref=Path(__file__).resolve().parent/"evidence/row_freedom.json"
    previous=json.loads(ref.read_bytes())
    for tag in DOMAINS:
        entry=inspect(args.root,tag)
        assert entry["sha"]["control"]==previous[tag]["source"]
        report["results"][tag]=entry
        r=entry["all"]
        print(tag,r["rows"],*[f"{100*v['min_mass_fraction']:.3f}%" for v in r["erasure"].values()])
        for k,v in r["errors"].items():
            print(k,*[round(x*100,4) for x in v["pooled"]])
    args.out.write_bytes((json.dumps(report,allow_nan=False,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
