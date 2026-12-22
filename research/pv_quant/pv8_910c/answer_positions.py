"""Exploratory distance check on the two fixed 32K short-answer sets.

Extract only hashed pair keys, 8,192-token chunk indices, and manifest hashes.
Read-only analysis, separate first and new questions. No changes to selection,
K/V tables or per-layer dispatch. Only the analysis needs NumPy.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct


HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "diagnostics" / "positions.json"
WIDTH = 8192


def extract(root):
    """Use on the device host where the original input tokens still reside."""
    meta = json.loads((root / "manifest.json").read_bytes())
    assert len(meta["batches"]) == 16
    records = []
    for i, batch in enumerate(meta["batches"]):
        assert batch["file"] == f"block{i:02}.json" and batch["count"] == 64
        data = (root / batch["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == batch["sha256"]
        rows = json.loads(data)
        assert len(rows) == 64
        anonymous = []
        for v in rows:
            assert v["tokens"] == 32768
            seq = struct.pack("<32768I", *v["input"])
            sha = hashlib.sha256(seq).hexdigest()
            assert sha == v["request_sha256"]
            item = hashlib.sha256((v["id"] + "/" + sha).encode()).hexdigest()[:20]
            starts = v["starts"]
            assert len(starts) == v["difficulty"] >= 1 and starts == sorted(set(starts))
            assert all(0 <= s < 32768 for s in starts)
            assert v["domain"] == ("squad" if i < 8 else "hotpot")
            anonymous.append([item, starts[0] // WIDTH, starts[-1] // WIDTH])
        records.append(dict(spec=batch, pairs=anonymous))
    return records


def score(rows):
    out = dict(n=len(rows))
    for i, label in enumerate(("native", "c8", "pv")):
        out[label] = sum(r[i][0] for r in rows)
    if not rows:
        # Empty location bins carry no estimate, even if all counts are zero.
        return dict(out, vs_native=None, vs_c8=None)
    for i, label in enumerate(("native", "c8")):
        diff = [r[2][0] - r[i][0] for r in rows]
        f1 = [r[2][1] - r[i][1] for r in rows]
        assert sum(diff) == out["pv"] - out[label]
        out["vs_" + label] = [diff.count(1), diff.count(-1),
                              round(100*sum(diff)/len(rows), 2),
                              round(100*sum(f1)/len(rows), 2)]
    return out


def join(sets, dataset, first, name):
    import calibrated_audit as a
    import fresh_audit as f

    start = 0 if name == "squad" else 8
    rows = []
    fresh = dataset == "fresh"
    for i in range(start, start+8):
        src = sets[dataset][i]
        if fresh:
            doc = a.load(f.ROOT / f"block{i:02}.json.gz")
            assert doc["block"] == i and doc["spec"] == src["spec"]
        else:
            doc = a.load(a.path("short", i))
            assert doc["number"] == i and doc["pv"]["benchmark"] == src["spec"]
        assert len(src["pairs"]) == len(doc["rows"]) == 64
        for key, r in zip(src["pairs"], doc["rows"], strict=True):
            item, p, q = key
            assert item == r["item"] and 0 <= p <= q < 4 and r["domain"] == name
            if name == "squad":
                assert p == q
            s = r["scores"]
            arms = ([s["native"], s["c8"], s["pv"]] if fresh else
                    [first[item], s["dev_c8"], s["dev_pv"]])
            assert all(m[0] in (0, 1) and 0 <= m[1] <= 1 for m in arms)
            rows.append((p, q, arms))
    assert len(rows) == 512
    result = {"total": score([z for _, _, z in rows])}
    for j, loc in enumerate(("earliest", "latest")):
        if j == 1 and name == "squad":
            break
        bins = [score([r[2] for r in rows if r[j] == x]) for x in range(4)]
        for key in ("n", "native", "c8", "pv"):
            assert sum(b[key] for b in bins) == result["total"][key]
        result[loc] = bins
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", nargs=2, type=Path, metavar=("FIRST", "FRESH"))
    p.add_argument("--input", type=Path, default=DEFAULT)
    p.add_argument("--mode", choices=("squad","hotpot","all"), default="all")
    args = p.parse_args()
    groups = ("original", "fresh")
    if args.extract:
        print(json.dumps({tag:extract(folder) for tag,folder in zip(groups,args.extract)},
                         separators=(",", ":")))
        return

    import native_audit as n
    first = {row["item"]: row["native"] for row in n.read(n.OUT/"short.json")["matches"]}
    assert len(first) == 1024
    sets = json.loads(args.input.read_bytes())
    assert set(sets) == set(groups)
    ids = set()
    for s in groups:
        assert len(sets[s]) == 16
        for batch in sets[s]:
            for item, _, _ in batch["pairs"]:
                assert item not in ids
                ids.add(item)
    assert len(ids) == 2048
    names = ["squad","hotpot"] if args.mode=="all" else [args.mode]
    for name in names:
        for group in groups:
            print(name, group, json.dumps(join(sets, group, first, name), allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep validation enabled")
    main()
