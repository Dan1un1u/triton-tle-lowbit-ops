"""Summarize already completed P scale simulations. No deployment selection."""
import argparse
import gzip
import json
from pathlib import Path


def data(folder):
    results = {}
    for source, layers in (("a", (4,14,45)), ("b", (4,14,45)), ("c", (0,23,26,47))):
        with gzip.open(folder / ("phase44"+source+".jsonl.gz"),"rt") as f:
            records = [json.loads(line) for line in f]
        assert len(records) == len(layers)*18
        for layer in layers:
            for ctx in (16384,32768):
                rows = sorted((r for r in records if r["ctx"]==ctx and r["layer"]==layer),
                              key=lambda r:r["phase"])
                assert [r["phase"] for r in rows]==[i/4 for i in range(-4,5)]
                assert all(r["seed"]==261227 and r["n"]==256 and len(r["heads"])==32 for r in rows)
                # Extremes are oracle bounds within the sampled nine settings.
                # Do not use the best phase per item as a realizable result.
                vals = {}
                for key in ["B","C","D","interaction","renorm"]:
                    scores = [r["l2"][key] for r in rows]
                    vals[key] = dict(low=min(scores), high=max(scores),
                                     default=scores[4], below_1pct=sum(s<.01 for s in scores))
                results[f"{source}/L{layer}/{ctx}"]=vals
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--folder",type=Path,default=Path(__file__).with_name("evidence"))
    a=p.parse_args()
    a.out.write_bytes((json.dumps(data(a.folder),indent=2,allow_nan=False)+"\n").encode())
