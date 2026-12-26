"""Reduce the launch-geometry probe. Keep launch, first-use and cached latency separate."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from math import isfinite


def inspect(path):
    record=json.loads(path.read_bytes())
    assert set(record["samples"])=={"24576","32768"}
    report=dict(board=record["board"],live=record.get("live",False),sha=sha256(path.read_bytes()).hexdigest(),contexts={})
    for ctx,cases in record["samples"].items():
        assert set(map(int,cases))==set(range(1,33))
        kernels=set(cases["1"]["hashes"])
        assert kernels=={"gather_native","make_mask","recompute","write_native","merge_weighted"}
        for k,r in cases.items():
            assert r["exact"] and r["steps"]==7 and 0<r["rows"]<=128*int(k)
            assert r["verified"]==["aq","masks","masses","nums","peaks","steps"]
            assert set(r["hashes"])==kernels and all(len(a)==len(b)==64 for a,b in r["hashes"].values())
            for step in ("cold_ms","warm_ms"):
                assert set(r[step])=={"original","bound"} and all(isfinite(t) and t>0 for t in r[step].values())
        series=[cases[str(k)] for k in range(1,33)]
        # Every control launches first. Binding #1 hits that warmed cache entry.
        cold={k:[r["cold_ms"][k] for r in series] for k in ("original","bound")}
        warm={k:[r["warm_ms"][k] for r in series] for k in ("original","bound")}
        report["contexts"][ctx]=dict(exact=32,nrows=sum(r["rows"] for r in series),
                new_shape_ms={k:median(t[1:]) for k,t in cold.items()},
                median_ms={k:median(t) for k,t in warm.items()},
                cold_ms=cold,warm_ms=warm,
                original_payloads={k:len({r["hashes"][k][0] for r in series}) for k in sorted(kernels)})
    return report


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("initial",type=Path)
    p.add_argument("final",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    x=inspect(a.initial)
    y=inspect(a.final)
    assert not x["live"] and y["live"] and x["board"]==y["board"]
    for ctx,u in y["contexts"].items():
        assert u["nrows"]==x["contexts"][ctx]["nrows"]
        print(ctx,u["nrows"],u["new_shape_ms"],u["median_ms"],u["original_payloads"])
    a.out.write_bytes((json.dumps(dict(preliminary=x,live=y),allow_nan=False,indent=2)+"\n").encode())
