"""Count grid-replicated cache entries without publishing code or device IDs.

The marker must be the just-completed result. No cached files are touched.
A common payload SHA does not establish ABI or semantics across other grids.
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

KERNELS=("gather_native","make_mask","recompute","merge_weighted","write_native",
         "grouped_recompute","risk")


def census(trial,tag):
    marker=trial/"results"/(tag+".json")
    report=json.loads(marker.read_bytes())
    assert report["completed"] and report["natural"]
    root=trial/"cache/triton"
    stop=marker.stat().st_mtime_ns
    stats={}
    for kernel in KERNELS:
        variants=defaultdict(list)
        shape=set()
        for p in sorted(root.glob("*/"+kernel+".json")):
            if p.stat().st_mtime_ns>stop:
                continue
            metadata=json.loads(p.read_bytes())
            grid=metadata["grid"]
            shape.add(tuple(grid))
            code=p.with_suffix(".xpubin")
            if not code.is_file() or code.stat().st_mtime_ns>stop:
                raise ValueError(f"Cannot attribute changed executable for {kernel}")
            key=sha256(code.read_bytes()).hexdigest()
            variants[key].append((grid,metadata["cluster_num"],metadata["core_num"]))
        for values in variants.values():
            values.sort()
        stats[kernel]=dict(files=sum(map(len,variants.values())),shapes=len(shape),
                           unique=len(variants),dispatch=dict(variants))
    assert stats["recompute"]["files"] and stats["risk"]["files"]
    return dict(source=sha256(marker.read_bytes()).hexdigest(),table=stats)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("trial",type=Path)
    p.add_argument("tag",choices=("factorial","factorialwarm","natural","shadow"))
    p.add_argument("out",type=Path)
    a=p.parse_args()
    summary=census(a.trial,a.tag)
    with a.out.open("xb") as f:
        f.write((json.dumps(summary,sort_keys=True,separators=(",",":"))+"\n").encode())
    print({k:(v["files"],v["unique"]) for k,v in summary["table"].items()})
