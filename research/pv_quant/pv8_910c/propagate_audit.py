"""Verify unscored candidate-driven requests against the corresponding frozen-state runs."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import re
from hashlib import sha256
from pathlib import Path

import audit
import mixed_depth
import pack_results as pack
import short_audit as qa
from matched_fast import D3_CENTER, PINS

HOME = Path(__file__).resolve().parent
ROOT = HOME / "diagnostics"
OUT = ROOT / "forward"
META = HOME / "evidence" / "run.json"
HEADER = qa.AUDIT[:-1] + ["guard_proof", "pages"]
TOTALS = {"lb": 387, "qa": 1024}


def checksum(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def hex64(value):
    assert re.fullmatch("[0-9a-f]{64}", value)


def reference_folder(kind, directory=None):
    assert kind in ("lb", "qa")
    return directory if directory is not None else ROOT / ("mixed" if kind == "lb" else "layerqa")


def reference_files(kind, directory):
    if kind == "lb":
        return (directory / "downstream.csv", directory / "downstream_layers.csv.gz")
    return (directory / "score.csv", directory / "layers.csv.gz")


def original(kind, directory=None):
    meta = pack.read(META)
    if kind == "lb":
        return meta["benchmark"]["batches"], checksum(HOME / "paired_tasks.py")
    assert kind == "qa"
    man = pack.read(reference_folder(kind, directory) / "protocol.json")["bench"]
    return qa.data_plan(man), qa.adapter_digest()


def tags(kind, item):
    message = item["id"]
    if kind == "qa":
        message += "/" + item["input_sha"]
    return sha256(message.encode("utf8")).hexdigest()[: 16 if kind == "lb" else 20]


def batch(record, kind, plan, adapter):
    meta = pack.read(META)
    policy = mixed_depth.plan()
    qa.selected(record, plan, meta, adapter, policy, forwarded=True)
    assert record["physical_devices"] == meta["dies"]
    assert record["forwarded"] == "candidate"
    cfg = record["pv"]
    assert cfg["three_sha"] == PINS["three"] and cfg["three_center"] == D3_CENTER
    script = cfg["propagate"]
    assert script["source"] == checksum(HOME / "propagate.py")
    hex64(script["host"])
    hex64(script["probe"])
    for idx, task in enumerate(record["tasks"]):
        assert task["index"] == idx and task["replays"] == [127, 127]
        hex64(task["generated"])
        hex64(task["input_sha"])
        key = tags(kind, task)
        missing = set(qa.KEYS)
        guard = task.get("guard_proofs", [])
        proofs = {(r, l, c): v for r, l, c, v in guard}
        assert len(proofs) == len(guard)
        layers = []
        for r, l, c, d, n, y, q, rejects, flags, code, copied in task["audit"]:
            assert copied is True
            assert code == mixed_depth.expected(cfg, l, c)
            page = mixed_depth.depth(l, c, policy)
            missing.remove((r, l, c))
            proof = proofs.pop((r, l, c), None)
            qa.checked_proof(flags, proof)
            layers.append(
                [
                    key,
                    r,
                    l,
                    c,
                    d,
                    n,
                    y,
                    q,
                    rejects,
                    flags,
                    json.dumps(proof, sort_keys=True, allow_nan=False) if proof else "",
                    page,
                ]
            )
        assert not missing and not proofs
        yield layers


def expected(kind, directory=None):
    rows, _ = reference_files(kind, reference_folder(kind, directory))
    with rows.open(
        encoding="utf8", newline=""
    ) as f:
        items = [v["item"] for v in csv.DictReader(f)]
    assert len(items) == len(set(items)) == TOTALS[kind]
    return items


def build(kind, paths, target, directory=None):
    ref = reference_folder(kind, directory)
    setup, adapter = original(kind, ref)
    out = target / (kind + ".csv.gz")
    files = []
    with (
        out.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped,
        io.TextIOWrapper(zipped, encoding="utf8", newline="") as f,
    ):
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        for name, b in zip(paths, setup, strict=True):
            doc = pack.read(name)
            for layers in batch(doc, kind, b, adapter):
                w.writerows(layers)
            files.append(
                dict(
                    input=b,
                    report=checksum(name),
                    adapter=adapter,
                    hits=sum(len(t["audit"]) for t in doc["tasks"]),
                    replays=sum(sum(t["replays"]) for t in doc["tasks"]),
                    **doc["pv"]["propagate"],
                )
            )
    return {
        "files": files, "sha": checksum(out),
        "reference": [checksum(file) for file in reference_files(kind, ref)],
    }


def new():
    return {
        "n": 0,
        "error": 0.0,
        "norm": 0.0,
        "over": 0,
        "peak": 0.0,
        "max_p99": 0.0,
        "rejects": 0,
        "flags": 0,
    }


def consume(v, line):
    d, n, l2, p99 = map(
        float, (line["sq_error"], line["sq_norm"], line["l2"], line["p99"])
    )
    rejects, flags = int(line["rejects"]), int(line["flags"])
    assert math.isfinite(d) and math.isfinite(n) and d >= 0 and n > 0
    assert (
        math.isfinite(p99) and p99 >= 0 and 0 <= rejects <= 1024 and 0 <= flags <= 2048
    )
    assert math.isclose(math.sqrt(d / n), l2, rel_tol=3e-6, abs_tol=1e-11)
    v["n"] += 1
    v["error"] += d
    v["norm"] += n
    v["over"] += int(l2 >= 0.01)
    v["max_p99"] = max(p99, v["max_p99"])
    v["rejects"] += rejects
    v["flags"] += flags
    if l2 > v["peak"]:
        v.update(
            peak=l2,
            where=[line[k] for k in ("item", "layer", "rank", "context", "pages")],
        )


def verify(kind, root, spec, directory=None):
    ref_dir = reference_folder(kind, directory)
    plan, adapter = original(kind, ref_dir)
    out = root / (kind + ".csv.gz")
    assert spec["sha"] == checksum(out)
    for f, b in zip(spec["files"], plan, strict=True):
        assert f["input"] == b and f["adapter"] == adapter
        assert f["hits"] == b["count"] * 288 and f["replays"] == b["count"] * 254
        assert f["source"] == checksum(HOME / "propagate.py")
        for k in ("report", "host", "probe"):
            hex64(f[k])
    items = expected(kind, ref_dir)
    scores, prior = reference_files(kind, ref_dir)
    assert spec["reference"] == [checksum(scores), checksum(prior)]
    policy = mixed_depth.plan()
    groups = {k: new() for k in ("all", 16384, 24576, 32768)}
    n0 = n1 = n2 = n3 = 0
    high = 0.0
    with (
        gzip.open(out, "rt", encoding="utf8", newline="") as f,
        gzip.open(prior, "rt", encoding="utf8", newline="") as a,
    ):
        forward = csv.DictReader(f)
        base = csv.DictReader(a)
        assert forward.fieldnames == HEADER
        for item in items:
            prev = {}
            for _ in range(288):
                row = next(base)
                assert row["item"] == item
                key = tuple(int(row[k]) for k in ("rank", "layer", "context"))
                prev[key] = float(row["l2"])
            assert set(prev) == qa.KEYS
            local = new()
            for _ in range(288):
                row = next(forward)
                assert row["item"] == item
                key = tuple(int(row[k]) for k in ("rank", "layer", "context"))
                _r, l, c = key
                assert int(row["pages"]) == mixed_depth.depth(l, c, policy)
                consume(groups[c], row)
                consume(groups["all"], row)
                consume(local, row)
                if int(row["flags"]) or row["guard_proof"]:
                    audit.audit_proofs([row])
                y = float(row["l2"])
                ref = prev.pop(key)
                n0 += int(y == ref)
                n1 += int(y < ref)
                n2 += int(y > ref)
                if l == 0:
                    n3 += int(y == ref)
            assert not prev
            high = max(high, math.sqrt(local["error"] / local["norm"]))
        assert next(base, None) is None and next(forward, None) is None
    assert n0 + n1 + n2 == groups["all"]["n"] == TOTALS[kind] * 288
    for v in groups.values():
        v["global_l2"] = math.sqrt(v["error"] / v["norm"])
    return {
        "groups": groups,
        "highest_request": high,
        "equal": n0,
        "lower": n1,
        "higher": n2,
        "layer0_equal": n3,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--long", type=Path, nargs=7)
    cli.add_argument("--short", type=Path, nargs=16)
    cli.add_argument("--long-ref", type=Path, help="Fresh mixed-depth LongBench result directory")
    cli.add_argument("--short-ref", type=Path, help="Fresh mixed-depth short-answer directory")
    a = cli.parse_args()
    refs = {"lb": a.long_ref, "qa": a.short_ref}
    if bool(a.long) != bool(a.short):
        cli.error("provide both sets together")
    target = a.root / "source.json"
    if a.long:
        a.root.mkdir(exist_ok=False, parents=True)
        m = {
            name: build(name, work, a.root, refs[name])
            for name, work in (("lb", a.long), ("qa", a.short))
        }
        target.write_bytes((json.dumps(m, indent=2, allow_nan=False) + "\n").encode())
    source = pack.read(target)
    result = {name: verify(name, a.root, source[name], refs[name]) for name in TOTALS}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
