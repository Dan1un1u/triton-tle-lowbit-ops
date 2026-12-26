"""Pool an independent signed P/V error decomposition on actual production inputs.

Requires the completed QA capture audit for the exact same tensors. All energy
computations are summed before division. Only scalar aggregates and digests
leave the private working area.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from qa_summary import validate, TASKS

BASIS = ["P_zero", "P_retained", "V", "roundoff"]
VALUES = 8192*32*128


def close(x, y):
    return math.isclose(x, y, rel_tol=2.e-7, abs_tol=1.e-14)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def pool(rows):
    assert rows
    def total(key):
        return sum(r[key] for r in rows)
    norm = total("reference")
    g = np.sum([r["gram"] for r in rows], axis=0, dtype=np.float64)
    assert g.shape == (4,4) and norm > 0.
    assert np.allclose(g,g.T) and close(float(g.sum()),total("total_loss"))
    assert np.linalg.eigvalsh(g)[0] >= -norm*1.e-14
    gram = g/norm
    assert total("erased_mass") <= total("exposed_mass") <= total("affected") <= total("row_count")
    # Splitting each interaction equally gives the signed projection onto
    # the total error. Norms alone would miss the cross terms.
    return dict(layers=len(rows),checked=total("checked"),
        rows=total("row_count"),affected=total("affected"),integer_pairs=total("pair_count"),
        impl_max=max(r["l2"] for r in rows),head_impl_max=max(r["max_head_l2"] for r in rows),
        peak_pv=max(r["algorithm_l2"] for r in rows),
        zero_of_positive=total("erased_pairs")/total("nonzero"),
        mass_lost_inside=total("erased_mass")/total("exposed_mass"),
        mass_lost_global=total("erased_mass")/total("row_count"),
        normalized_gram=gram.tolist(),relative_norms=np.sqrt(np.diag(gram)).tolist(),
        projection=(gram.sum(axis=1)/gram.sum()).tolist(),
        l2=float(np.sqrt(gram.sum())),exact_den=float(np.sqrt(total("uncoupled")/norm)),
        reference_squared=norm,uncoupled_squared=total("uncoupled"),
        affected_l2_terms=float(np.sqrt(gram[:2,:2].sum())),
        mass_residual_max=max(r["max_mass_error"] for r in rows))


def analyze(root):
    read=lambda file:json.loads(file.read_bytes())
    meta=read(root/"untimed.json")
    runs=validate(root/"run/results/spot.json",meta["binary"],meta["board"])
    folder=root/"run/pv-components"
    ref_hash=digest(folder/"pv_mixed_reference.py")
    report=dict(basis=BASIS,board=meta["board"],binary=meta["binary"],
                source=digest(root/"run/results/spot.json"),reference=ref_hash,domains={})
    configs=set()
    all_rows=[]
    seen=set()
    for name in sorted(TASKS):
        trace=root/("qa-"+name+".json")
        official=read(trace)
        assert official["series"]==name and official["k640"]==meta["binary"]
        assert set(map(int,official["rows"]))==set(range(192))
        files=sorted(folder.glob(name+"-*-of-*.json"))
        assert files
        rows={}
        dx,dy,dh=[],[],[]
        for rank in range(len(files)):
            archive=folder/f"{name}-{rank}-of-{len(files)}.json"
            obs=read(archive)
            assert obs["basis"]==BASIS and obs["reference"]==ref_hash and obs["input"]=="qa-audit-"+name
            assert obs["rank"]==rank and obs["workers"]==len(files)
            assert list(map(int,obs["rows"]))==list(range(96+rank,192,len(files)))
            configs.add(obs["config"])
            for idx,r in obs["rows"].items():
                other=official["rows"][idx]
                assert r["source"]==other["source"] and r["source"] not in seen
                seen.add(r["source"])
                ctx=(1+int(idx)//48)*8192
                pairs=32*8192*(2*ctx-8192+1)//2
                assert close(r["pair_count"]/pairs, other["fraction_after_repairs"])
                assert r["checked"]==other["checked_values"]==VALUES
                assert r["row_count"]==32*8192 and r["blocks"]==512
                assert 0<=r["l2"]<=r["max_head_l2"]<.01 and 0<=other["l2"]<=other["max_head_l2"]<.01
                assert close(sum(map(sum,r["gram"])),r["total_loss"])
                assert abs(math.sqrt(r["total_loss"]/r["reference"])-r["algorithm_l2"])<1.e-8
                assert r["gram"][3][3]<=r["reference"]*1.e-10
                dx.append(abs(r["l2"]-other["l2"]))
                dh.append(abs(r["max_head_l2"]-other["max_head_l2"]))
                dy.append(abs(r["algorithm_l2"]-other["algorithm_l2"]))
                rows[int(idx)]=r
        assert sorted(rows)==list(range(96,192))
        task=next(t for t in runs if t["domain"]==name)
        report["domains"][name]=dict(audit=digest(trace),input_hash=task["input_hash"],
            measurements={f.name:digest(f) for f in files},
            delta_implementation=max(dx),delta_head=max(dh),delta_algorithm=max(dy),
            all=pool(list(rows.values())),
            by_context={str((i//48+1)*8192):pool([rows[j] for j in range(i,i+48)]) for i in (96,144)})
        all_rows.extend(rows.values())
    assert len(configs)==1 and len(seen)==288
    report["config"]=next(iter(configs))
    report["all"]=pool(all_rows)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    result=analyze(args.trial)
    for key,val in result["domains"].items():
        print(key,val["delta_implementation"], val["delta_algorithm"], val["all"]["l2"])
    print("pooled",result["all"]["l2"],result["all"]["relative_norms"],result["all"]["projection"])
    args.out.write_bytes((json.dumps(result,allow_nan=False,separators=(",",":"))+"\n").encode())
