"""Collapse two ranks only at the end of each complete device interval."""
from pathlib import Path
import json
from statistics import median
from argparse import ArgumentParser


def load(root):
    results = [json.loads((root / f"micro{r}.json").read_bytes()) for r in (0, 1)]
    assert results[0]["board"] == results[1]["board"]
    assert [i["rank"] for i in results] == [0, 1]
    assert len(results[0]["records"]) == len(results[1]["records"]) > 0
    return results


def combine(root):
    arms = load(root)
    entries = {}
    tag = None
    for a, b in zip(*[r["records"] for r in arms]):
        layer = a["layer"]
        assert b["layer"] == layer and layer not in entries
        evidence = [{k: v for k, v in row.items() if k not in ("samples", "summarized", "layer")}
                    for row in (a, b)]
        assert len(a["samples"]) == len(b["samples"])
        times, orders = {}, []
        for x, y in zip(a["samples"], b["samples"]):
            name, step, inner = [x[k] for k in ("name", "step", "inner")]
            assert (name, step, inner) == (y["name"],y["step"],y["inner"])
            assert min(x["ms"], y["ms"]) > 0 and inner >= 1
            if tag is None:
                tag = inner
            assert tag == inner
            data = times.setdefault(name, [])
            assert len(data) == step
            data.append([round(r["ms"]/inner,6) for r in (x, y)])
            if len(orders) <= step:
                orders.append([])
            orders[step].append(name)
        assert all(len(names) == len(times) == len(set(names)) for names in orders)
        values = {k: [max(r) for r in run] for k, run in times.items()}
        stats = {}
        for key, rows in values.items():
            control = key.rsplit("_",1)[0]+"_fp16" if key.endswith(("_fp16","_int8")) else "base"
            if control not in values and "hccl" in values:
                control = "hccl"
            if control not in values and key.partition(":")[0]+":base" in values:
                control = key.partition(":")[0]+":base"
            stats[key] = dict(ms=median(rows))
            if control in values:
                ref = values[control]
                if len(ref) != len(rows):
                    raise ValueError(f"unpaired timings for {control} and {key}")
                savings = [t-u for t,u in zip(ref,rows)]
                stats[key].update(reference=control, speedup=median(ref)/median(rows),
                                  paired_us=round(1000*median(savings),3), wins=sum(s>0 for s in savings))
        entries[layer] = dict(evidence=evidence, reps=len(orders), stats=stats, per_rank_ms=times,
                              first_order=orders[0])
    return dict(board=arms[0]["board"], inner=tag, records=entries)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    out = combine(args.source)
    args.result.write_text(json.dumps(out,separators=(",",":"))+"\n")
    for layer, record in out["records"].items():
        print(layer, {k:round(v["ms"],4) for k,v in record["stats"].items()})
