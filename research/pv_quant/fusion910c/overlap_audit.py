"""Post-run audit for deliberate overlap with this study's CPU-only reference.

Use only as a diagnostic. No timing with a reference active is a clean result.
The reference ran at nice 12 in a separate runc sandbox on the same host.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from score import check_cfg, read
from timing import timing, medians, proof

TURNS = ((2, False), (8, True), (14, False), (20, True))
ARMS = ("frozen", "inner16", "orbit8", "guard")


def batches(flags):
    assert [(v["completed"], v["cpu_active"]) for v in flags] == list(TURNS)
    stamps = [f["changed_ns"] for f in flags]
    assert stamps == sorted(set(stamps))
    state = True
    flip = dict(TURNS)
    runs = {"active": [], "quiet": []}
    for i in range(24):
        if i % 3:
            runs["active" if state else "quiet"].append(i)
        state = flip.get(i, state)
    assert state and len(runs["active"]) == len(runs["quiet"]) == 8
    return runs


def report(source, signal, board):
    x = read(source)
    check_cfg(x, board)
    assert x["completed"] and x["kv_install"] == x["kv_after"]
    assert x["host_modes"] == ["arg_cache"] and not x["pv"].get("fia")
    assert x["pv"]["reduction"]["kind"] == "scaled"
    assert not x["pv"].get("gate_math")
    assert len(x["samples"]) == 24
    raw = read(signal)
    indices = batches(raw)
    stats = {}
    for arm in ARMS:
        rows = []
        for batch in x["samples"]:
            assert set(batch["order"]) == set(ARMS)
            r = batch[arm]
            proof(r, x["pv"], arm, x["trajectory_sha256"])
            assert sorted(
                (a["rank"], a["replaced"]) for a in r["fixed_decode_workers"]
            ) == [(0, 128), (1, 128)]
            rows.append(timing(r))
        summaries = {k: medians([rows[i] for i in ids]) for k, ids in indices.items()}
        means = [
            [round(v, 4) for v in medians(rows[i + 1 : i + 3])] for i in range(0, 24, 3)
        ]
        stats[arm] = dict(
            block_medians_ms=means,
            **summaries,
            overhead_ms=[
                a - b for a, b in zip(summaries["active"], summaries["quiet"])
            ],
            ms=rows,
        )
    return dict(
        board=board,
        trajectory=x["trajectory_sha256"],
        inference=sha256(source.read_bytes()).hexdigest(),
        signals=sha256(signal.read_bytes()).hexdigest(),
        active_flags=[True, False, False, True, True, False, False, True],
        indices=indices,
        by_arm=stats,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("signal", type=Path)
    p.add_argument("--board", type=int, required=True)
    p.add_argument("--save", type=Path, required=True)
    a = p.parse_args()
    result = report(a.source, a.signal, a.board)
    with a.save.open("x") as h:
        print(json.dumps(result, indent=2), file=h)
    print({n: v["overhead_ms"] for n, v in result["by_arm"].items()})
