"""Validate each isolated PV reference; summarize lost mass and output error."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from geometry_summary import COUNTS, DOMAINS, read


def collect(root,domain):
    location=root/"rowgauge"/(domain+".json")
    source=read(location)
    check=root/"keyprior"/(domain+".json")
    control=read(check)
    ids=list(map(str,range(96,192)))
    assert source["banks"]==control["banks"]==12 and tuple(source["counts"])==COUNTS
    assert sorted(source["rows"],key=int)==sorted(control["rows"],key=int)==ids
    rows=[source["rows"][k] for k in ids]
    for i,s in zip(ids,rows):
        f=control["rows"][i]
        assert s["rows"]==f["rows"]
        assert np.isclose(s["energy"],f["energy"],rtol=2.e-5)
        assert np.allclose(s["error"]["normal"],f["loss"]["normal"],atol=4.e-9,rtol=5.e-4)
    rowcount=sum(s["rows"] for s in rows)
    bankcount=sum(s["banks"] for s in rows)
    energy=np.array([r["energy"] for r in rows])
    totals=np.array([r["certificate"] for r in rows]).sum(axis=0)
    assert np.isfinite(totals).all() and (energy>0).all() and (totals>=0).all()
    report=dict(source=sha256(location.read_bytes()).hexdigest(),
                independent_control=sha256(check.read_bytes()).hexdigest(),
                banks=bankcount,rows=rowcount,by_panels={})
    for j,n in enumerate(COUNTS):
        cells,guarantee,mass,min_lost,affected=totals[j]
        assert guarantee<=cells and min_lost<=mass<=rowcount+1.e-6
        entry=dict(positive_pairs=int(cells),unavoidable_disappearances=int(guarantee),
                   affected_banks=int(affected),banks_fraction=affected/bankcount,
                   minimum_fraction=guarantee/cells,minimum_absent_mass=min_lost/rowcount,
                   relative_to_coded_mass=min_lost/mass,methods={})
        for key in rows[0]["error"]:
            error=np.array([r["error"][key][j] for r in rows])
            vanished=sum(r["vanished"][key][j] for r in rows)
            missing=sum(r["lost_mass"][key][j] for r in rows)
            if key!="panel_per_row":
                assert vanished>=guarantee and missing>=min_lost-1.e-12
            assert not (error<0).any() and np.isfinite(error).all()
            rel=np.sqrt(error/energy)
            z=entry["methods"][key]=dict(
                energy_l2=float(np.sqrt(error.sum()/energy.sum())),worst=float(rel.max()),
                over1=int((rel>=.01).sum()),vanished=vanished,absent_mass=missing/rowcount)
            assert z["absent_mass"]>=0
        report["by_panels"][n]=entry
    return report


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    table={name:collect(args.root,name) for name in DOMAINS}
    args.out.write_bytes((json.dumps(table,allow_nan=False,indent=2)+"\n").encode())
    for key,rec in table.items():
        last=rec["by_panels"][24]
        print(key,rec["banks"],last["affected_banks"],last["unavoidable_disappearances"],
              f'{last["relative_to_coded_mass"]:.6%}')
        print({m:round(s["energy_l2"]*100,4) for m,s in last["methods"].items()})
