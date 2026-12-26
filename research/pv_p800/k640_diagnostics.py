"""Combine evidence from identical production binaries. Preserve the units."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from evidence import ident


def checktime(row, n=9):
    samples=row["samples_ms"]
    assert len(samples)==n and all(t>0 and math.isfinite(t) for t in samples)
    assert median(samples)==row["ms"]
    return row["ms"]


def matched(raw, board, sha, probe):
    assert raw["board"]==board
    out={}
    for i,r in raw["rows"].items():
        assert r["source"]==sha and r["instrumented"]!=sha and len(r["bitwise_checked"])==5
        m={k:checktime(v) for k,v in r["timing"].items()}
        assert all(abs((v-m["control"])*1.e3-r["added_us"][k])<.00051 for k,v in m.items())
        out[i]=dict(probe=r["instrumented"],equal=r["bitwise_checked"],ms=m,
                    vs_zero_us=r["added_us"],overhead_ms=m["control"]-m["native"])
        if probe:
            for category in ("qk","s8","fp","pv","combined"):
                y=[m["control"]]+[m[category+"_"+str(j)] for j in range(1,4)]
                # Separate first-intervention marginal time from slope in the
                # saturated region. Neither estimates an exclusive wall share.
                out[i][category]=dict(step1_ms=y[1]-y[0],step2_ms=y[2]-y[1],
                                      step3_ms=y[3]-y[2])
    return out


def run(source, proof, pressure=None, held=None):
    raw={}
    def get(name):
        f=source/(name+".json")
        raw[name]=sha256(f.read_bytes()).hexdigest()
        return json.loads(f.read_bytes())
    meta=json.loads(proof.read_bytes())["formal"]
    board,sha=meta["board"],meta["k640"]
    compiler=get("assembly")["main"]
    assert compiler["exact_xpubin_rebuild"] and compiler["binary_sha"]==sha
    assert all(compiler["matrix_sites"][m] for m in ("mm(44)","mm_acc(12)","mm_acc(5)"))
    phases=get("phases")
    assert phases["board"]==board and phases["binary"]==sha
    assert set(map(int,phases["contexts"]))=={8192,16384,24576,32768}
    for stage in phases["contexts"].values():
        assert stage["equal"]
        for section,n in (("joined",11),("same_operands",9)):
            for record in stage[section].values():
                checktime(record,n)
    roles=get("roles-fenced")
    result=dict(board=board,binary=sha,raw=raw,proof_sha256=sha256(proof.read_bytes()).hexdigest(),
                compiler={k:v for k,v in compiler.items() if k not in ("example","disassembler")},
                graph_ms=phases["contexts"],captures={},roles=roles,
                perturbation=matched(get("out-credit"),board,sha,False))
    for tag in ["144","191"]:
        capture=get("k640-waves-"+tag)
        trace=get("waves-"+tag)
        assert ident(capture["uuid"])==board and capture["sha256"]==sha
        rec=roles[tag]
        assert all(rec["equal"].values()) and rec["hashes"]["production"]==sha
        for x in rec["timing"].values():
            checktime(x)
        result["captures"][tag]={}
        for kind in ("paired","single"):
            data=capture["waves"][kind]
            z=trace[kind]["traced_units"]["0"]
            assert z["rounds"]==trace[kind]["launches"]==12
            assert len(data["jobs"])==12 and len(data["samples_ms"])==5
            assert data["median_ms"]==median(data["samples_ms"])
            for v in z["samples"]:
                assert 0<=v["mac_ew_overlap"]<=min(v["mac"],v["ew"])+1.e-5
                assert 0<=v["mac_ds_overlap"]<=min(v["mac"],v["ds"])+1.e-5
                assert v["wall_us"]>=max(v["mac"],v["ds"],v["ew"])
            result["captures"][tag][kind]=dict(events=data,unit0_us=z)
    for f,k in [(pressure,"extra_mac"),(held,"extra_mac_live")]:
        if f:
            raw[k]=sha256(f.read_bytes()).hexdigest()
            result[k]=matched(json.loads(f.read_bytes()),board,sha,True)
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("proof",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pressure",type=Path)
    p.add_argument("--held",type=Path)
    a=p.parse_args()
    d=run(a.root,a.proof,a.pressure,a.held)
    a.out.write_bytes((json.dumps(d,allow_nan=False,separators=(",",":"))+"\n").encode())
    for index in ("144","191"):
        wave=d["captures"][index]["paired"]["unit0_us"]["medians"]
        print(index,"wall/MAC/EW/DS and overlaps",*[round(wave[k],2)
             for k in ("wall_us","mac","ew","ds","mac_ew_overlap","mac_ds_overlap")])
