"""Check 96 structured requests and 216 synthetic eight-record lookups.

The first 96 have no score and no BF16 comparison. Do not aggregate their
field counts with the lookup experiment. Dump only numerics and checksums.
"""

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import audit
import mixed_depth as mixed
import pack_results as pack
import propagate_audit as fw
import record_protocol as inputs
import short_audit as qa
import stage_records

BASE = Path(__file__).resolve().parent
MANIFEST = "b5ffa1a4735acfbd288d04fa063a8d5de3496572bb2a6557c3729917044407db"
HERE = BASE / "diagnostics" / "records"
NAMES = ("bf16", "c8", "pv")
DIGEST = "31b97f40d0f6961635d6a225a16507f70d1d251bdc747384a0aba4adbca0cc7d"


def plan(file):
    assert inputs.digest(file) == MANIFEST
    m = pack.read(file)
    assert m["sources"] == inputs.PINS
    for name, pin in inputs.PINS.items():
        assert inputs.digest(BASE / "record_inputs" / name) == pin
    assert m["builder"] == inputs.digest(BASE / "record_protocol.py")
    assert m["tokenizer_sha256"] == inputs.TOKEN_HASH
    assert m["total"] == len(m["rows"]) == 312
    assert len({r["request_sha256"] for r in m["rows"]}) == 312
    assert tuple(t["count"] for t in m["batches"]) == inputs.COUNTS
    with TemporaryDirectory() as d:
        assert stage_records.stage(Path(d) / "check") == DIGEST
    return m


def score(report, has_key):
    assert report["replays"] == [127, 127]
    assert len(report["answer_sha"]) == 64 and 0 <= report["response_tokens"] <= 128
    if not has_key:
        assert report["correct"] is None and "field_mask" not in report
        return None
    marks = report["field_mask"]
    assert type(report["correct"]) is bool
    assert len(marks) == 8 and set(marks) <= {0, 1}
    assert 0 <= sum(marks) <= report["recovered"] <= min(report["numbers"], 8)
    assert report["correct"] == (sum(marks) == 8 and report["numbers"] == 8)
    return [report["correct"], marks, report["recovered"]]


def check(i, rows, ref, manifest, policy="mixed"):
    assert i in range(6)
    b = manifest["batches"][i]
    meta = pack.read(BASE / "evidence" / "run.json")
    assert policy in ("mixed", "six")
    selected = mixed.plan() if policy == "mixed" else None
    qa.selected(rows, b, meta, DIGEST, selected)
    assert (i < 2) == (ref is None)
    if ref is not None:
        qa.original(ref, b, meta)
    result, cells = [], []
    for j, v in enumerate(rows["tasks"]):
        f = ref["tasks"][j] if ref is not None else None
        hint = manifest["rows"][sum(inputs.COUNTS[:i]) + j]
        rid = hint["id"]
        if f:
            assert f["block"] == b["file"]
        for item in ((v, f) if f else (v,)):
            assert item["input_sha"] == hint["request_sha256"] and item["id"] == rid
            assert item["kind"] == hint["domain"] and item["index"] == j
            assert item["tokens"] == hint["tokens"] == 32768
        assert v["suite"] == 0 and v["order"] == ["frozen", "int8"][::1 - 2 * ((j // 4 + j) % 2)]
        assert v["frozen"]["hits"] == [0, 0] and v["int8"]["hits"] == [144, 144]
        record = {
            "item": rid, "domain": hint["domain"],
            "same": v["frozen"]["answer_sha"] == v["int8"]["answer_sha"],
        }
        for k, arm in zip(NAMES, (f, v["frozen"], v["int8"]), strict=True):
            if arm:
                record[k] = score(arm, i >= 2)
        result.append(record)
        proofs = {(r, l, c): p for r, l, c, p in v.get("guard_proofs", [])}
        assert len(proofs) == len(v.get("guard_proofs", []))
        remaining = qa.KEYS.copy()
        for rank, layer, ctx, err, norm, l2, p99, rejects, flags in v["audit"]:
            key = rank, layer, ctx
            remaining.remove(key)
            proof = proofs.pop(key, None)
            qa.checked_proof(flags, proof)
            payload = json.dumps(proof, sort_keys=True, allow_nan=False) if proof else ""
            count = mixed.depth(layer, ctx, selected) if selected else (3 if ctx == 16384 else 6)
            cells.append([rid, *key, err, norm, l2, p99, rejects, flags, payload, count])
        assert not proofs and not remaining
    return result, cells


def build(a):
    template = plan(a.manifest)
    assert len(a.pv) == 6 and len(a.bf16) == 4
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "manifest.json").write_bytes(a.manifest.read_bytes())
    stats = {"inputs": MANIFEST, "adapter": DIGEST, "runs": [], "scores": [], "policy": a.policy}
    with (
        (a.out / "tensors.csv.gz").open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as z,
        io.TextIOWrapper(z, encoding="utf8", newline="") as text,
    ):
        output = csv.writer(text, lineterminator="\n")
        output.writerow(fw.HEADER)
        for i, (pv, bf) in enumerate(zip(a.pv, [None, None, *a.bf16], strict=True)):
            summary, rows = check(i, pack.read(pv), pack.read(bf) if bf else None, template, a.policy)
            stats["runs"].append([inputs.digest(pv), inputs.digest(bf) if bf else None])
            stats["scores"].extend(summary)
            output.writerows(rows)
    stats["table"] = inputs.digest(a.out / "tensors.csv.gz")
    inputs.save(a.out / "study.json", stats)


def numeric(group, item, cells, modes):
    seen = qa.KEYS.copy()
    for _ in range(len(qa.KEYS)):
        row = next(cells)
        assert row["item"] == item
        r, l, ctx = (int(row[k]) for k in ("rank", "layer", "context"))
        seen.remove((r, l, ctx))
        expected = mixed.depth(l, ctx, modes) if modes else (3 if ctx == 16384 else 6)
        assert int(row["pages"]) == expected
        assert bool(int(row["flags"])) == bool(row["guard_proof"])
        if int(row["flags"]):
            audit.audit_proofs([row])
        for data in group:
            fw.consume(data, row)
            if float(row["l2"]) >= 0.01:
                data.setdefault("fail", set()).add(item)
    assert not seen


def compare(rows):
    import numpy as np

    outcomes = {}
    for k in NAMES:
        v = [z[k] for z in rows]
        outcomes[k] = {
            "exact": sum(q[0] for q in v),
            "fields": sum(sum(q[1]) for q in v),
            "recovered": sum(q[2] for q in v),
        }
    # Resample whole prompts with eight fields kept together.
    rng = np.random.default_rng(1963)
    n = len(rows)
    draws = rng.integers(0, n, (10000, n))
    ci = {}
    for k in NAMES[:-1]:
        changes = {}
        for metric, entry in (("exact", lambda x: int(x[0])), ("field", lambda x: sum(x[1]) / 8)):
            diff = np.asarray([entry(z["pv"]) - entry(z[k]) for z in rows], dtype=float)
            changes[metric] = dict(
                n=n, delta=float(diff.mean()),
                bootstrap95=np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                better=int((diff > 0).sum()), worse=int((diff < 0).sum()),
            )
        ci[k] = changes
    return dict(outcomes=outcomes, paired=ci)


def verify(folder):
    template = plan(folder / "manifest.json")
    s = pack.read(folder / "study.json")
    assert s["inputs"] == MANIFEST and s["adapter"] == DIGEST
    assert s["policy"] in ("mixed", "six")
    modes = mixed.plan() if s["policy"] == "mixed" else None
    assert len(s["runs"]) == len(template["batches"]) == 6
    for j, (v, f) in enumerate(s["runs"]):
        assert len(v) == 64 and (f is None if j < 2 else len(f) == 64)
    assert inputs.digest(folder / "tensors.csv.gz") == s["table"]
    groups = {}
    scores = s["scores"]
    assert Counter(r["domain"] for r in scores) == dict(ledger=96, english=72, chinese=72, xml=72)
    with gzip.open(folder / "tensors.csv.gz", "rt", encoding="utf8", newline="") as file:
        cells = csv.DictReader(file)
        assert cells.fieldnames == fw.HEADER
        for hint, t in zip(template["rows"], scores, strict=True):
            key = t["domain"]
            assert t["item"] == hint["id"] and key == hint["domain"]
            assert isinstance(t["same"], bool)
            names = [key, "all"]
            if key == "ledger":
                assert t["c8"] is None and t["pv"] is None and "bf16" not in t
                names.append("width_" + str(hint["width"]))
            else:
                names.append("lookup")
                for k in NAMES:
                    exact, mask, recovered = t[k]
                    assert type(exact) is bool and len(mask) == 8 and set(mask) <= {0, 1}
                    assert sum(mask) <= recovered <= 8 and (not exact or sum(mask) == 8)
                if t["same"]:
                    assert t["c8"] == t["pv"]
            group = [groups.setdefault(n, fw.new()) for n in names]
            numeric(group, hint["id"], cells, modes)
        assert next(cells, None) is None
    for data in groups.values():
        data["global"] = math.sqrt(data["error"] / data["norm"])
        data["affected"] = len(data.pop("fail", []))
    assert groups["all"]["n"] == 312 * 288
    return {
        "layers": groups,
        "score": {
            k: compare([x for x in scores[96:] if k in ("lookup", x["domain"])])
            for k in ("english", "chinese", "xml", "lookup")
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--policy", choices=["mixed", "six"], default="mixed")
    parser.add_argument("--pv", type=Path, nargs=6)
    parser.add_argument("--bf16", type=Path, nargs=4)
    a = parser.parse_args()
    if any([a.pv, a.bf16, a.manifest]):
        if not all([a.pv, a.bf16, a.manifest]):
            parser.error("Pass all three input options to create a study")
        build(a)
    print(json.dumps(verify(a.out), allow_nan=False))
