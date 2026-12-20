"""Check four hybrid C8 prefill ablations on two prespecified SQuAD batches.

Check request IDs and labels again against the original BF16 and native
W8A8 runs. Only differences within the diagnostic engine isolate prefill.
The deliberately redundant diagnostic forwards have no time interpretation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import native_audit
import prefill_isolation as iso
import short_audit as qa
from pack_results import read

BASE = Path(__file__).resolve().parent
OUT = BASE / "diagnostics" / "prefill_isolation.json"
BLOCKS = (0, 7)
ARMS = ("bf16", "native", *iso.ARMS)
CONTRASTS = (
    ("native", "c8"),
    ("c8", "bf"),
    ("bf", "k"),
    ("k", "kv"),
    ("kv", "c8"),
    ("native", "bf"),
    ("bf16", "native"),
)


# Initialized by the four-prompt dry run, before either scored block.
PINS = {
    "hybrid_attention.py": "f4b58477d0cd16e2cacef97c06368180c93283b0a3457672b52ce4e45579dc56",
    "live_fused_rope.py": "28ae5d008eba97fbae0cbfded96a6aa11fe54fc110d844b93f153bcc109bd436",
    "live_probe.py": "006ea54b8b3941a3739a49356363aa6807eb0766c0193275ea9454c397b3c9ab",
    "bench_c8_vllm_32k.py": "ac00fdeacccb36ba2725ad929c734be54ce4ca4a96589ff304f6fbfccd1db2dc",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_attachments(control, n):
    assert control["pins"] == PINS
    assert control["source"] == digest(BASE / "prefill_isolation.py")
    assert control["length"] == n and control["orders"] == iso.ORDERS
    assert set(control["pins"]) == set(iso.HASHES) | {"bench_c8_vllm_32k.py", "live_probe.py"}
    assert all(len(x) == 64 for x in control["pins"].values())


def trace(case, i):
    proof = []
    assert case["order"] == iso.ORDERS[i % 4]
    for arm in iso.ARMS:
        paths = case[arm]["paths"]
        assert case[arm]["replays"] == [127, 127] and len(paths) == 2
        for rank, p in enumerate(paths):
            assert p["rank"] == rank and p["arm"] == arm and p["rows"] == 192
            assert p["output_changes"] == (0 if arm == "c8" else 144)
            want = (
                [(layer, c) for layer in (0, 2, 47) for c in (16384, 24576, 32768)]
                if arm != "c8" and i == 0
                else []
            )
            assert [(layer, c) for layer, c, _ in p["proofs"]] == want
            for layer, context, error in p["proofs"]:
                assert 0 <= error < 0.01
                proof.append([arm, rank, layer, context, error])
    return proof


def example(t):
    assert type(t["correct"]) is bool and 0 <= t["response_tokens"] <= 128
    assert t["replays"] == [127, 127]
    return [int(t["correct"]), t["token_f1"], t["response_tokens"]]


def collect(block, d, bf, native, pilot=False):
    assert block in BLOCKS
    n = 4 if pilot else 64
    m = read(BASE / "evidence" / "run.json")
    assert d["diagnostic_only"] and d["shadow_only"] and d["physical_devices"] == m["dies"]
    assert d["physical_board"] == m["board"] and d["config"]["graph"] == m["graph"]
    assert d["config"]["checkpoint_index_sha256"] == m["checkpoint_index_sha256"]
    assert d["config"]["prefill_chunk"] == 32768 and d["config"]["output_tokens"] == 128
    info = d["pv"]
    spec = info["benchmark"]
    qa.original(bf, spec, m)
    assert spec == native["batches"][block]
    assert spec["file"] == f"block{block:02}.json" and spec["count"] == 64
    assert info["task_sha"] == qa.adapter_digest() and info["natural"]
    assert info["no_expand"] and not info["capture"] and not info.get("depth_policy")
    assert (
        not info.get("teacher")
        and info["layers"] == list(range(48))
        and info["contexts"] == list(qa.CTX)
    )
    assert (
        info["baseline"] == iso.base.C8
        and info["mid_sha"] == iso.base.MID
        and info["sha"] == iso.base.TAIL
    )
    check_attachments(info["isolation"], n)
    native_audit.check_work(native, "short")
    other = [t for t in native["tasks"] if t["block"] == spec["file"]]
    assert len(other) == len(bf["tasks"]) == 64 and len(d["tasks"]) == n
    rows = []
    evidence = []
    for j, case in enumerate(d["tasks"]):
        ref = bf["tasks"][j]
        nat = other[j]
        for k in ("input_sha", "id", "index", "kind"):
            assert case[k] == ref[k] == nat[k], k
        assert case["index"] == j and ref["tokens"] == nat["tokens"] == 32768
        assert ref["length_bin"] == nat["length_bin"] and ref["kind"] == "squad"
        row = {
            "item": native_audit.item_id(ref, "short"),
            "cluster": ref["length_bin"][:16],
            "batch": block,
            "index": j,
            "order": case["order"],
            "bf16": example(ref),
            "native": example(nat),
        }
        evidence.extend(trace(case, j))
        for arm in iso.ARMS:
            row[arm] = example(case[arm])
        rows.append(row)
    assert len(evidence) == 54
    return {"control": info["isolation"], "block": block, "evidence": evidence, "rows": rows}


def stats(rows):
    scores = {}
    n = len(rows)
    for key in ARMS:
        values = np.array([r[key] for r in rows])
        assert values.shape == (n, 3) and set(values[:, 0]) <= {0, 1}
        assert np.all((values[:, 1] >= 0) & (values[:, 1] <= 1))
        assert np.all((values[:, 2] >= 0) & (values[:, 2] <= 128))
        assert np.allclose(values[values[:, 0] == 1, 1], 1.0)
        scores[key] = [
            int(values[:, 0].sum()),
            float(values[:, 1].mean()),
            int((values[:, 2] == 128).sum()),
        ]
    clusters = {}
    for j, r in enumerate(rows):
        clusters.setdefault(r["cluster"], []).append(j)
    rng = np.random.default_rng(122021)
    m = len(clusters)
    draw = rng.integers(0, m, (5000, m))
    contrasts = {}
    for left, right in CONTRASTS:
        delta = np.array([[r[right][k] - r[left][k] for k in (0, 1)] for r in rows])
        per = np.array([[*delta[idx].sum(axis=0), len(idx)] for idx in clusters.values()])
        sample = per[draw].sum(axis=1)
        ci = np.quantile(100 * sample[:, :2] / sample[:, 2:3], [0.025, 0.975], axis=0)
        contrasts[f"{right}-{left}"] = {
            "delta_pp": (100 * delta.mean(axis=0)).tolist(),
            "interval": ci.tolist(),
            "new": int((delta[:, 0] > 0).sum()),
            "lost": int((delta[:, 0] < 0).sum()),
        }
    return {"n": n, "articles": m, "totals": scores, "contrasts": contrasts}


def verify(doc):
    assert len(doc) == 2
    x = []
    peak = 0.0
    for b, d in zip(BLOCKS, doc, strict=True):
        assert d["block"] == b
        check_attachments(d["control"], 64)
        assert len(d["source"]) == 3 and all(len(s) == 64 for s in d["source"])
        assert len(d["rows"]) == 64
        expected = [
            [arm, r, layer, c]
            for arm in iso.ARMS[1:]
            for r in range(2)
            for layer in (0, 2, 47)
            for c in (16384, 24576, 32768)
        ]
        assert [v[:4] for v in d["evidence"]] == expected
        for v in d["evidence"]:
            assert 0 <= v[-1] < 0.01
            peak = max(peak, v[-1])
        for j, t in enumerate(d["rows"]):
            assert (t["batch"], t["index"], t["order"]) == (b, j, iso.ORDERS[j % 4])
            assert len(t["item"]) == 20 and len(t["cluster"]) == 16
        x += d["rows"]
    assert len({r["item"] for r in x}) == len(x) == 128
    return {
        "worst_proof": peak,
        "all": stats(x),
        "separate": [stats(d["rows"])["totals"] for d in doc],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--native", type=Path)
    p.add_argument("--bf16", type=Path, nargs=2)
    p.add_argument("--runs", type=Path, nargs=2)
    a = p.parse_args()
    if a.native:
        rows = []
        for i, x, b in zip(BLOCKS, a.runs, a.bf16, strict=True):
            rec = collect(i, read(x), read(b), read(a.native))
            rec["source"] = [digest(f) for f in (x, b, a.native)]
            rows.append(rec)
        verify(rows)
        a.out.parent.mkdir(exist_ok=True, parents=True)
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(rows, allow_nan=False, separators=(",", ":")) + "\n")
    print(json.dumps(verify(read(a.out)), indent=2, allow_nan=False))
