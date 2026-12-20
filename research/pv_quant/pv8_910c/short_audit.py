"""Audit and export held-out 32K short answers. No passages, traces or answers are retained."""

import argparse
import csv
import gzip
import io
import json
import math
import statistics
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import pack_results as pack

from prepare_short_qa import DATA, PINS, TEMPLATE, VERSION, digest
from stage_short_qa import stage

BASE = Path(__file__).resolve().parent
PATH = BASE / "diagnostics" / "short"
CTX = (16384, 24576, 32768)
KEYS = set(product((0, 1), range(48), CTX))
MODES = ("bf16", "c8", "pv")
FIELDS = ("em", "f1", "tokens")
POS = ["block", "idx", "domain", "order", "item", "cluster"]
OUT = POS + [f"{k}_{s}" for k in MODES for s in FIELDS] + ["same_c8", "same_bf16"]
AUDIT = [
    "item",
    "rank",
    "layer",
    "context",
    "sq_error",
    "sq_norm",
    "l2",
    "p99",
    "rejects",
    "flags",
    "proof",
]


def adapter_digest():
    with TemporaryDirectory() as d:
        return stage(Path(d) / "tmp")


def data_plan(manifest):
    assert manifest["version"] == VERSION
    assert manifest["data_sha256"] == DATA and manifest["assets"] == PINS
    assert manifest["template_sha256"] == TEMPLATE
    assert manifest["builder_sha256"] == digest(BASE / "prepare_short_qa.py")
    assert manifest["total"] == 1024
    assert (
        manifest["tokenizer_sha256"]
        == "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    )
    assert (
        sha256((json.dumps(manifest, indent=2) + "\n").encode()).hexdigest()
        == "3003f4f2990d754d8529595b9eb136f01e23d1280a24d8e903938a163a65b9b1"
    )
    assert len(manifest["batches"]) == 16
    for i, block in enumerate(manifest["batches"]):
        assert block["count"] == 64 and block["file"] == f"block{i:02d}.json"
    return manifest["batches"]


def original(f, b, meta):
    assert f["board"] == meta["board"] and f["completed"] and f["batches"] == [b]
    cfg = f["config"]
    assert cfg["graph"] == meta["graph"] and cfg["prefill_chunk"] == meta["outer"]
    assert cfg["versions"]["vllm"] == meta["vllm"]
    assert cfg["checkpoint_index_sha256"] == meta["bf16"]["checkpoint_index_sha256"]
    assert cfg["input_token_sha256"] == meta["input_sha256"]
    assert f["trajectory_sha256"] == meta["trajectory_sha256"]
    assert (
        cfg["config"]["tensor_parallel_size"] == 2
        and cfg["config"]["model"] == "/models/float"
    )
    assert (
        not cfg["decode_prefix"]
        and cfg["input_tokens"] == 32768
        and cfg["output_tokens"] == 128
    )
    assert len(f["samples"]) == 16 and len(f["tasks"]) == b["count"]
    for ref in f["samples"]:
        assert (
            ref["replays"] == [127, 127]
            and ref["output_token_sha256"] == f["trajectory_sha256"]
        )


def selected(run, b, meta, adapter, policy=None, *, recalibrated=False, forwarded=False):
    status = pack.model(run)
    cfg = run["pv"]
    assert bool(run.get("value_diagnostic_only")) == ("v_calibration" in cfg) == recalibrated
    assert ("propagate" in cfg) == forwarded
    assert not (forwarded and recalibrated)
    assert not any(k in cfg for k in ("repair", "score_control"))
    if policy is not None:
        from matched_fast import D3_CENTER, PINS
        assert cfg["three_sha"] == PINS["three"] and cfg["three_center"] == D3_CENTER
    assert status["physical_board"] == meta["board"]
    assert status["input_sha256"] == meta["input_sha256"]
    assert run["config"]["checkpoint_index_sha256"] == meta["checkpoint_index_sha256"]
    assert (
        status["center_sha256"] == meta["center_sha256"]
        and cfg.get("depth_policy") == policy
    )
    assert status["vllm"] == meta["vllm"] and status["cudagraph_mode"] == meta["graph"]
    assert status["control"] == "frozen" and status["skip_v_expand"] and cfg["natural"]
    assert (
        run["shadow_only"]
        and not cfg.get("teacher")
        and run["config"]["prefill_chunk"] == 32768
    )
    assert cfg["task_sha"] == adapter
    assert (
        cfg["benchmark"] == b and len(run["tasks"]) == cfg["task_count"] == b["count"]
    )
    bins = meta["binaries"]
    assert pack.bins(run) == {
        c: bins["pv8_16" if c == 16384 else "pv8_32"] for c in CTX
    }


def checked_proof(flags, proof):
    assert bool(flags) == bool(proof)
    if flags:
        assert proof["method"] == "forced_union_v1" and proof["both_match"] is True
        assert len(proof["halves"]) == flags


def checked_row(idx, row, ref, b):
    for k in ("id", "kind", "index", "tokens", "input_sha", "length_bin", "difficulty"):
        assert row[k] == ref[k]
    assert row["index"] == idx and row["tokens"] == 32768
    assert ref["block"] == b["file"]
    assert (
        row["suite"] == 0
        and row["order"] == ["frozen", "int8"][:: 1 - 2 * ((idx // 4 + idx) % 2)]
    )
    assert row["frozen"]["hits"] == [0, 0] and row["int8"]["hits"] == [144, 144]
    rid = sha256((row["id"] + "/" + row["input_sha"]).encode()).hexdigest()[:20]
    result = [b["file"], idx, row["kind"], row["order"][0], rid, row["length_bin"][:16]]
    for arm in (ref, row["frozen"], row["int8"]):
        assert arm["replays"] == [127, 127] and len(arm["answer_sha"]) == 64
        assert type(arm["correct"]) is bool
        result.extend([int(arm["correct"]), arm["token_f1"], arm["response_tokens"]])
    for arm in (row["frozen"], ref):
        result.append(int(arm["answer_sha"] == row["int8"]["answer_sha"]))
    audit = []
    seen = set()
    proof = {(r, l, c): p for r, l, c, p in row.get("guard_proofs", [])}
    assert len(proof) == len(row.get("guard_proofs", []))
    for rank, layer, ctx, err, norm, l2, p99, rejects, flags in row["audit"]:
        k = rank, layer, ctx
        assert k not in seen
        seen.add(k)
        pr = proof.pop(k, None)
        checked_proof(flags, pr)
        audit.append(
            [
                rid,
                *k,
                err,
                norm,
                l2,
                p99,
                rejects,
                flags,
                json.dumps(pr, sort_keys=True, allow_nan=False) if pr else "",
            ]
        )
    assert not proof and seen == KEYS
    return result, audit


def pairs(args):
    meta = pack.read(BASE / "evidence" / "run.json")
    manifest = pack.read(args.manifest)
    assert meta["benchmark"]["tokenizer_sha256"] == manifest["tokenizer_sha256"]
    batches = data_plan(manifest)
    assert len(args.pv) == len(args.bf) == 16
    adapter = adapter_digest()
    if args.mixed:
        from mixed_depth import plan

        policy = plan()
    else:
        policy = None
    raw = []
    for fp, vp, b in zip(args.bf, args.pv, batches, strict=True):
        f = pack.read(fp)
        v = pack.read(vp)
        selected(v, b, meta, adapter, policy)
        original(f, b, meta)
        raw.append({"bf": digest(fp), "w8": digest(vp)})
        for i, (ref, row) in enumerate(zip(f["tasks"], v["tasks"], strict=True)):
            yield checked_row(i, row, ref, b)
    (args.out / "protocol.json").write_text(
        json.dumps(
            {
                "adapter": adapter,
                "sources": raw,
                "control": meta["bf16"]["checkpoint_index_sha256"],
                "kernels": meta["binaries"],
                "board": meta["board"],
                "policy": policy,
                "bench": manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def export(args):
    args.out.mkdir(exist_ok=False, parents=True)
    with (
        (args.out / "score.csv").open("w", encoding="utf8", newline="") as p,
        (args.out / "layers.csv.gz").open("wb") as fp,
        gzip.GzipFile(
            fileobj=fp, mode="wb", filename="", mtime=0, compresslevel=5
        ) as f,
        io.TextIOWrapper(f, encoding="utf8", newline="") as q,
    ):
        left = csv.writer(p, lineterminator="\n")
        right = csv.writer(q, lineterminator="\n")
        left.writerow(OUT)
        right.writerow(AUDIT)
        for summary, rows in pairs(args):
            left.writerow(summary)
            right.writerows(rows)


def summary(groups):
    """Two-way paired bootstrap, article clusters for SQuAD, question for Hotpot."""
    import numpy as np

    rng = np.random.default_rng(20261220)
    ds = 5000

    def outcome(g):
        return [float(g[k + "_" + m]) for k in MODES for m in ("em", "f1")]

    n = len(groups)
    scores = np.asarray([outcome(row) for row in groups], dtype=np.float64)
    draws = []
    sizes = {}
    for domain in ("squad", "hotpot"):
        clusters = defaultdict(list)
        for row in groups:
            if row["domain"] == domain:
                clusters[row["cluster"]].append(outcome(row))
        if not clusters:
            continue
        keys = sorted(clusters)
        sizes[domain] = len(keys)
        a = np.asarray([np.sum(clusters[k], axis=0) for k in keys])
        m = np.asarray([len(clusters[k]) for k in keys])
        where = rng.integers(0, len(keys), size=(ds, len(keys)))
        draws.append(a[where].sum(axis=1) / m[where].sum(axis=1)[:, None])
    # Each dataset has exactly 512 pairs; maintain this relative weight.
    d = np.mean(draws, axis=0)
    estimate = scores.mean(axis=0)
    ci = {}
    for baseline, idx in [("bf16", 0), ("c8", 2)]:
        ci[baseline] = {}
        for metric, j in (("em", 0), ("f1", 1)):
            delta = d[:, 4 + j] - d[:, idx + j]
            ci[baseline][metric] = {
                "delta": float(estimate[4 + j] - estimate[idx + j]),
                "bootstrap95": np.quantile(delta, [0.025, 0.975]).tolist(),
                "wins": int((scores[:, 4 + j] > scores[:, idx + j]).sum()),
                "losses": int((scores[:, 4 + j] < scores[:, idx + j]).sum()),
            }
    return {
        "size": n,
        "clusters": sizes,
        "scores": {
            k: {
                "exact": int(scores[:, idx * 2].sum()),
                "em": float(estimate[idx * 2]),
                "f1": float(estimate[idx * 2 + 1]),
                "truncated": sum(int(s[k + "_tokens"]) == 128 for s in groups),
                "median_length": statistics.median(
                    int(s[k + "_tokens"]) for s in groups
                ),
            }
            for idx, k in enumerate(MODES)
        },
        "vs": ci,
        "same": {k: sum(int(s["same_" + k]) for s in groups) for k in ("bf16", "c8")},
    }


def validate(path=PATH, proof=True):
    protocol = pack.read(path / "protocol.json")
    plan = data_plan(protocol["bench"])
    assert len(protocol["sources"]) == 16
    if proof:
        assert protocol["adapter"] == adapter_digest()
        meta = pack.read(BASE / "evidence" / "run.json")
        assert protocol["control"] == meta["bf16"]["checkpoint_index_sha256"]
        assert (
            meta["binaries"] == protocol["kernels"]
            and meta["board"] == protocol["board"]
        )
        if protocol["policy"] is not None:
            from mixed_depth import plan as current_plan

            assert protocol["policy"] == current_plan()
    with (path / "score.csv").open(encoding="utf8", newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == len({r["item"] for r in data}) == 1024 and list(data[0]) == OUT
    for i, row in enumerate(data):
        j = i % 64
        assert row["block"] == plan[i // 64]["file"] and row["idx"] == str(j)
        assert row["order"] == ("int8" if (j + j // 4) % 2 else "frozen")
        assert row["domain"] == ("squad" if i < 512 else "hotpot")
        for k in MODES:
            assert row[k + "_em"] in ("0", "1") and 0 <= int(row[k + "_tokens"]) <= 128
            assert int(row[k + "_em"]) <= float(row[k + "_f1"]) <= 1
        for k in ("bf16", "c8"):
            assert row["same_" + k] in ("0", "1")
            if row["same_" + k] == "1":
                assert row[k + "_em"] == row["pv_em"] and row[k + "_f1"] == row["pv_f1"]
    result = {
        d: summary([r for r in data if d in ("all", r["domain"])])
        for d in ("all", "squad", "hotpot")
    }
    with gzip.open(path / "layers.csv.gz", "rt", encoding="utf8", newline="") as f:
        stream = csv.DictReader(f)
        assert stream.fieldnames == AUDIT
        for d in ("squad", "hotpot", "all"):
            result[d]["tensors"] = {
                "error": 0.0,
                "norm": 0.0,
                "count": 0,
                "over": 0,
                "worst": 0.0,
                "changes": 0,
                "rejects": 0,
            }
        for record in data:
            seen = set()
            for _ in range(len(KEYS)):
                r = next(stream)
                assert record["item"] == r["item"]
                k = tuple(int(r[s]) for s in ("rank", "layer", "context"))
                assert k in KEYS and k not in seen
                seen.add(k)
                e, n, l2, p99 = [
                    float(r[s]) for s in ("sq_error", "sq_norm", "l2", "p99")
                ]
                assert e >= 0 and n > 0 and math.isfinite(n + e + l2 + p99) and p99 >= 0
                assert math.isclose(math.sqrt(e / n), l2, rel_tol=1e-5, abs_tol=1e-8)
                flags = int(r["flags"])
                checked_proof(flags, json.loads(r["proof"]) if r["proof"] else None)
                for domain in ("all", record["domain"]):
                    info = result[domain]["tensors"]
                    info["count"] += 1
                    info["error"] += e
                    info["norm"] += n
                    info["over"] += int(l2 >= 0.01)
                    info["changes"] += flags
                    info["rejects"] += int(r["rejects"])
                    if l2 > info["worst"]:
                        info["worst"] = l2
                        info["location"] = [record["block"], int(record["idx"]), *k]
            assert seen == KEYS
        assert next(stream, None) is None
        for d in ("squad", "hotpot", "all"):
            a = result[d]["tensors"]
            assert a["count"] == result[d]["size"] * len(KEYS)
            a["global_l2"] = math.sqrt(a["error"] / a["norm"])
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=PATH)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--bf", type=Path, nargs=16)
    ap.add_argument("--pv", type=Path, nargs=16)
    ap.add_argument("--mixed", action="store_true")
    a = ap.parse_args()
    if a.manifest:
        assert a.bf and a.pv
        export(a)
    else:
        assert not a.bf and not a.pv and not a.mixed
    print(json.dumps(validate(a.out), indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Disable Python optimization when verifying evidence")
    main()
