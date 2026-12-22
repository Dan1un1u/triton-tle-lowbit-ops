"""Pair matched inference policies within one board, and repeat division on a second."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from campaign import SETS
from quality_matrix import collect, by_source, analyze, squad_clusters, tables
from quality_check import MAIN, check_matrix
from replication import repeated
from reserved import DEFAULT, DIVISION
from score import read
from scale_pair import PROJECTED
from seeded import SEEDS
from tables import KEY, VALUE


def tag(config):
    return sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def verify_configs(configs, groups):
    assert configs["projected"]["scales"] == [KEY, PROJECTED]
    base = dict(configs["projected"], scales=[KEY, VALUE])
    assert tag(base) == DEFAULT
    direct = dict(configs["precise"])
    assert tag(direct) == DIVISION and direct.pop("swiglu")["variant"] == "div"
    assert direct == base
    keys = {"a_table": DEFAULT, "precise": DIVISION}
    if "ordered" in configs:
        extra = dict(configs["ordered"])
        policy = extra.pop("reduction")
        assert policy[0] == "scaled" and policy[-1] is False and policy[-2]
        assert extra == configs["precise"]
        keys["ordered"] = tag(configs["ordered"])
    for name, k in keys.items():
        assert groups[k]["config"] == (base if name == "a_table" else configs[name])
    return keys


def report(opt):
    labels = ["projected", "precise"]
    if opt.ordered:
        labels.append("ordered")
    main, configs, pilot, sources = collect(opt.root, opt.board, labels, list(SETS))
    assert not pilot
    perf = read(opt.timing)
    assert perf["board"] == opt.board
    keys = verify_configs(configs, perf["groups"])
    assert all(sources["n-" + s] == perf["sources"]["n-" + s] for s in SETS)
    pairs = [(key, "native") for key in ("a_table", *labels)]
    pairs += [("precise", "a_table"), ("projected", "a_table")]
    if opt.ordered:
        pairs += [("ordered", "precise"), ("ordered", "a_table")]
    clusters = squad_clusters(opt.root)
    result = analyze(main, pairs)
    result["by_source"] = by_source(main, pairs, clusters)
    check_matrix(result, MAIN)
    result.update(
        board=opt.board,
        configs=configs,
        groups=keys,
        sources=sources,
        timing=sha256(opt.timing.read_bytes()).hexdigest(),
    )
    seen = set().union(*(set(v["native"]) for v in main.values()))
    assert len(seen) == sum(MAIN.values())
    merged = {k: {} for k in main["records"]}
    extras = {}
    for seed in SEEDS:
        group, sig, ignored, refs = collect(
            opt.extra / str(seed), opt.board, labels, ["records"]
        )
        assert not ignored and sig == configs
        now = group["records"]
        assert set(now) == set(merged)
        assert all(set(v) == set(now["native"]) for v in now.values())
        assert not seen.intersection(now["native"])
        seen.update(now["native"])
        for label, rows in now.items():
            merged[label].update(rows)
        extras[str(seed)] = dict(sources=refs, results=tables(now, pairs))
    assert len(merged["native"]) == len(SEEDS) * 216
    result["seeds"] = extras
    result["new_only"] = tables(merged, pairs)
    second, sc, old, refs = collect(
        opt.second, opt.other_board, ["precise"], list(SETS)
    )
    assert opt.other_board != opt.board and sc["precise"] == configs["precise"]
    assert squad_clusters(opt.second) == clusters
    result["repeat"] = dict(
        board=opt.other_board,
        sources=refs,
        full=repeated(main, second, "precise", set(), "precise", clusters),
    )
    if old:
        assert len(old) == 64 and old <= seen
        result["repeat"]["without_pilot"] = repeated(
            main, second, "precise", old, "precise", clusters
        )
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "timing", "extra", "second", "save"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--board", required=True, type=int)
    cli.add_argument("--other-board", required=True, type=int)
    cli.add_argument("--ordered", action="store_true")
    params = cli.parse_args()
    data = report(params)
    params.save.write_text(
        json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )
