"""Compare both locked policies on the primary and two replicate lookup sets."""

import argparse
import json
from pathlib import Path

import policy_repeat
from quality_check import check_matrix
import quality_matrix as qm
from seeded import SEEDS

LABELS = ("bound", "bound9")
PAIRS = (("bound", "native"), ("bound9", "native"), ("bound9", "bound"))


def add_batch(merged, batch):
    ids = batch["native"].keys()
    assert len(ids) == 216 and set(batch) == set(merged)
    for label, rows in batch.items():
        assert rows.keys() == ids
        assert not merged[label].keys() & ids
    for label, rows in batch.items():
        merged[label].update(rows)


def compare(primary, extra, board):
    reports = {}
    sources = {}
    config = model = None
    merged = {name: {} for name in ("native", *LABELS)}
    for part in ["primary", *map(str, SEEDS)]:
        root = primary if part == "primary" else extra / part
        group, _, policy, pilot, files, version = policy_repeat.load(
            root, board, LABELS, ["records"]
        )
        if part == "primary":
            config, model = policy, version
        else:
            assert not pilot and config == policy and model == version
        add_batch(merged, group["records"])
        sources[part] = files
        reports[part] = qm.tables(group["records"], PAIRS)
    result = qm.analyze(dict(records=merged), PAIRS)
    result.update(board=board, model=model, configs=config, by_set=reports, sources=sources)
    check_matrix(result, dict(records=648))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--primary", type=Path, required=True)
    cli.add_argument("--extra", type=Path, required=True)
    cli.add_argument("--board", type=int, required=True)
    cli.add_argument("--save", type=Path, required=True)
    args = cli.parse_args()
    output = compare(args.primary, args.extra, args.board)
    with args.save.open("x") as f:
        json.dump(output, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")
    print(output["exact"], output["paired"])
