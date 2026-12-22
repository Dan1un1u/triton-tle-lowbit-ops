"""Repeat the same writer-enabled candidate on two boards without counting prompts twice.

The third study installed the A table in place on alternate arms. Verify the
installed table by its per-rank digests against the stand-alone timing runs,
not just the nominal table in the initial configuration.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from campaign import SETS, parts
from quality_matrix import collect, signature, squad_clusters
from replication import repeated
from scale_pair import PROJECTED, proof
from score import check_cfg, pointer, read
from seeded import SEEDS
from tables import KEY, VALUE


def verify_policy(installed, original):
    assert original["scales"] == [KEY, VALUE] and installed["scales"] == [
        KEY,
        PROJECTED,
    ]
    assert original["fp16"] and original["token"] and original["value"]
    assert dict(installed, scales=[KEY, VALUE]) == original


def combine(out, rows, arm, known):
    for key in ("native", arm):
        assert not set(out[key]) & set(rows[key])
        assert not set(rows[key]) & known
        out[key].update(rows[key])


def run(args):
    assert args.board != args.other_board
    ds = list(SETS)
    a, ac, pilot, refs = collect(args.root, args.board, ["fused"], ds)
    b, bc, excluded, alt = collect(args.other, args.other_board, ["projected"], ds)
    assert pilot == excluded
    verify_policy(bc["projected"], ac["fused"])
    assert squad_clusters(args.root) == squad_clusters(args.other)
    cluster = squad_clusters(args.root)
    records = {}
    installed = []
    for board, path in (
        (args.board, args.primary_timing),
        (args.other_board, args.other_timing),
    ):
        obj = read(path)
        check_cfg(obj, board)
        assert (
            signature(obj) == ac["fused"]
            and obj["completed"]
            and len(obj["samples"]) == 24
        )
        assert obj["kv_after"] == obj["kv_install"]
        installed.append([w["tables"] for w in obj["kv_install"]])
        records[str(board)] = sha256(path.read_bytes()).hexdigest()
    assert installed[0] == installed[1] and len(installed[0]) == 2
    for task, i, _ in parts():
        doc = read(pointer(args.other, f"projected-{task}{i}"))
        assert proof(doc)["control"] == installed[0]
    study = dict(
        boards=[args.board, args.other_board],
        config=ac["fused"],
        sources=[refs, alt],
        timings=records,
        confirmed=installed[0],
        repeated=repeated(a, b, "a_table", set(), "fused", cluster),
    )
    if pilot:
        study["without_pilot"] = repeated(a, b, "a_table", pilot, "fused", cluster)
    seen = set().union(*(set(q["native"]) for q in a.values()))
    a_records = {"native": {}, "fused": {}}
    b_records = {"native": {}, "a_table": {}}
    extra_sources = {}
    for seed in SEEDS:
        one = args.extra / str(seed)
        two = args.other_extra / str(seed)
        x, xc, p, xx = collect(one, args.board, ["fused"], ["records"])
        y, yc, q, yy = collect(two, args.other_board, ["projected"], ["records"])
        assert not p and not q and xc == ac and yc == bc
        assert (
            proof(read(pointer(two, "projected-records0")))["control"] == installed[0]
        )
        combine(a_records, x["records"], "fused", seen)
        combine(b_records, y["records"], "a_table", seen)
        extra_sources[str(seed)] = [xx, yy]
    assert len(a_records["native"]) == len(SEEDS) * 216
    study["new_only"] = repeated(
        {"records": a_records}, {"records": b_records}, "a_table", set(), "fused"
    )
    study["new_sources"] = extra_sources
    return study


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", type=int, required=True)
    parser.add_argument("--other-board", type=int, required=True)
    for name in (
        "root",
        "other",
        "extra",
        "other-extra",
        "primary-timing",
        "other-timing",
        "save",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    a.save.write_text(
        json.dumps(run(a), allow_nan=False, sort_keys=True, indent=2) + "\n"
    )
